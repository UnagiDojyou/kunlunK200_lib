#include <kunlun/k200.h>
#include <xpu/runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

using namespace kunlun;

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    std::lock_guard<std::recursive_mutex> lock(runtime_mutex());
    select(0);
    std::unique_ptr<Buffer> code;
    auto load = [&](const std::string & kernel) {
        const std::string path = std::string(argv[1]) + "/" + kernel;
        std::ifstream image(path + ".bin", std::ios::binary), symbol(path + ".entry");
        std::vector<char> bin((std::istreambuf_iterator<char>(image)), {});
        std::string name;
        std::getline(symbol, name);
        require(!bin.empty() && !name.empty());
        bin.resize(((bin.size() + 255) & ~size_t(255)) + 256);
        code.reset(new Buffer(0, bin.size()));
        check(copy(code->data(), bin.data(), bin.size(), host_to_device));
        check(wait());
        XPUFunc fn = nullptr;
        check(xpu_create_sd_func(&fn, (uint64_t)code->data(), bin.size(), 0, 0, 0, name.c_str(), true));
        return fn;
    };
    auto fn = load("kunlun-m1-vcache-t128");

    constexpr int block = 128 * 4096;
    Buffer k(0, 32 * block * 2), v(0, k.size()), peaks(0, 512), barrier(0, 512);
    float result[128] = {};
    check(copy(barrier.data(), result, 512, host_to_device));
    check(wait());
    auto launch = [&](int dir, int count, int pos, int start = 0) {
        int off = 0;
        for (void * ptr : {v.data(), k.data(), peaks.data(), barrier.data()}) {
            check(xpu_launch_argument_set(&ptr, 8, off));
            off += 8;
        }
        for (int val : {start, count, dir, pos}) {
            check(xpu_launch_argument_set(&val, 4, off));
            off += 4;
        }
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(fn));
        check(wait());
    };
    for (int rows : {64, 128, 192, 600, 4096}) {
        KVMaxCache kr(0, k.data(), rows * 8192, 4096, rows, "k");
        KVMaxCache vr(0, v.data(), rows * 8192, 4096, rows, "v");
        require(kv_1pd_supported(0, k.data(), v.data(), rows) == (rows % 128 == 0));
        require(!kv_1pd_supported(0, k.data(), v.data(), rows + 128));
    }
    std::vector<uint16_t> ref(block), actual(block);
    for (int i = 0; i < block; ++i) ref[i] = 0x2000 + (i * 37 + i / 4096) % 8191;
    auto compare = [&](int mode) {
        check(copy(actual.data(), v.data(), block * 2, device_to_host));
        check(wait());
        for (int i = 0; i < block; ++i) {
            const int t = i / 16 % 128, d = i % 16, sl = i / 2048 % 32;
            const int j = mode == 1 ? i / 2048 * 2048 + d * 128 + t :
                mode == 2 ? i / 65536 * 65536 + t * 512 + sl * 16 + d : i;
            if (ref[i] != actual[j]) {
                std::fprintf(stderr, "layout=%d i=%d j=%d expected=%x got=%x\n", mode, i, j, ref[i], actual[j]);
                return false;
            }
        }
        return true;
    };
    check(copy(v.data(), ref.data(), block * 2, host_to_device));
    check(copy(k.data(), ref.data(), block * 2, host_to_device));
    check(wait());
    launch(0, 1, 0);
    if (!compare(1)) return 1;
    launch(1, 1, 0);
    if (!compare(0)) return 1;
    for (int dir : {4, 3}) {
        launch(2, 0, 127);
        if (!compare(2)) return 1;
        launch(dir, 1, 0);
        if (dir == 3) {
            if (!compare(1)) return 1;
            launch(1, 1, 0);
        }
        if (!compare(0)) return 1;
    }

    // Unit prefix, negative outliers at the last valid row, larger padding.
    for (int pos : {1, 2, 3, 63, 64, 127, 128, 129, 511, 512, 513, 1024, 2048, 3968, 4095, 4096}) {
        const int n = (pos + 127) / 128 * block;
        std::vector<uint16_t> kh(n, 0x3c00), vh(n, 0x3c00);
        for (int t = pos - 1; t < n / 4096; ++t) {
            const int ki = (t / 64 * 8 + 7) * 32768 + t % 64 * 512 + 511;
            const int vi = (t / 128 * 256 + 255) * 2048 + t % 128 * 16 + 15;
            kh[ki] = t == pos - 1 ? 0xc800 : 0x5400;
            vh[vi] = t == pos - 1 ? 0xcc00 : 0x5400;
        }
        check(copy(k.data(), kh.data(), n * 2, host_to_device));
        check(copy(v.data(), vh.data(), n * 2, host_to_device));
        check(wait());
        launch(2, pos / 128, pos);
        if (pos % 128 == 0) {
            check(copy(result, peaks.data(), 512, device_to_host));
            check(wait());
            if (result[0] != 8 || result[64] != 16) return 1;
            launch(2, pos / 128, pos, pos / 128);
        }
        check(copy(result, peaks.data(), 512, device_to_host));
        check(wait());
        std::printf("pos=%d peaks=%g,%g\n", pos, result[0], result[64]);
        for (int cl = 0; cl < 4; ++cl) {
            if (result[cl * 16] != 8 || result[64 + cl * 16] != 16) return 1;
        }
    }
    // Verify four-row bursts and all three short tails against a CPU layout.
    auto unpack = load("kunlun-pp-kv-unpack");
    constexpr int stride = 144;
    constexpr int elems = stride * 4096;
    Buffer kd(0, elems * 4), vd(0, elems * 4);
    std::vector<uint16_t> kh(2 * block), vh(2 * block);
    std::vector<float> expected(elems), output(elems), zero(elems);
    for (int t = 0; t < 132; ++t) for (int d = 0; d < 4096; ++d) {
        const int g = d / 512, j = d % 512;
        const int ki = (t / 64 * 8 + g) * 32768 + t % 64 * 512 + j;
        const int vi = (t / 128 * 8 + (g & 1) * 4 + g / 2) * 65536 +
                       j / 16 * 2048 + t % 128 * 16 + j % 16;
        const int m = (t * 193 + d * 17 + d / 128 * 7) & 1023;
        kh[ki] = vh[vi] = uint16_t(0x3c00 + m);
    }
    check(copy(k.data(), kh.data(), kh.size() * 2, host_to_device));
    check(copy(v.data(), vh.data(), vh.size() * 2, host_to_device));
    check(wait());
    for (int n : {1, 2, 3, 4, 127, 128, 129, 130, 131, 132}) {
        for (int t = 0; t < n; ++t) for (int d = 0; d < 4096; ++d) {
            const int m = (t * 193 + d * 17 + d / 128 * 7) & 1023;
            expected[(d / 128 * stride + t) * 128 + d % 128] = 1.f + m / 1024.f;
        }
        check(copy(kd.data(), zero.data(), elems * 4, host_to_device));
        check(copy(vd.data(), zero.data(), elems * 4, host_to_device));
        check(wait());
        int off = 0;
        for (void * ptr : {kd.data(), vd.data(), k.data(), v.data()}) {
            check(xpu_launch_argument_set(&ptr, 8, off));
            off += 8;
        }
        for (int val : {n, stride, 0}) {
            check(xpu_launch_argument_set(&val, 4, off));
            off += 4;
        }
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(unpack));
        check(wait());
        for (void * ptr : {kd.data(), vd.data()}) {
            check(copy(output.data(), ptr, elems * 4, device_to_host));
            check(wait());
            if (output != expected) {
                std::fprintf(stderr, "%s unpack mismatch at n=%d\n", ptr == kd.data() ? "K" : "V", n);
                return 1;
            }
        }
    }
    std::puts("KV_LAYOUT_PASS");
}

