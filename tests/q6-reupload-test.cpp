#include <kunlun/k200.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<unsigned char> make_q6(int k, int n, unsigned int seed) {
    const size_t blocks = (size_t)n * (k / 256);
    std::vector<unsigned char> raw(blocks * 210, 0);
    unsigned int state = seed;
    auto next = [&]() { state = state * 1664525u + 1013904223u; return state; };
    for (size_t b = 0; b < blocks; ++b) {
        unsigned char * p = raw.data() + b * 210;
        for (int i = 0; i < 192; ++i) p[i] = (unsigned char)(next() >> 24);
        for (int i = 192; i < 208; ++i) p[i] = (unsigned char)(1 + (next() % 7));
        p[208] = 0x00; p[209] = 0x3c; // FP16 1.0
    }
    return raw;
}

static void run_q6(kunlun::Q6KWorkspace & ws, kunlun::Q6KWeight & w, kunlun::Buffer & dx, kunlun::Buffer & dy,
                   std::vector<float> & out) {
    kunlun::q6_k_matmul(ws, 0, dy.data(), w, dx.data(), 1, kunlun::InputType::f32);
    kunlun::check(kunlun::copy(out.data(), dy.data(), out.size() * sizeof(float), kunlun::device_to_host));
    kunlun::check(kunlun::wait());
}

int main() {
    const int k = 4096, n = 256;
    auto a = make_q6(k, n, 1);
    auto b = make_q6(k, n, 2);
    std::vector<float> x(k), out_a(n), out_b1(n), out_b2(n);
    for (int i = 0; i < k; ++i) x[i] = std::sin(i * 0.017f) * 0.7f;
    kunlun::Buffer dx(0, k * sizeof(float)), dy(0, n * sizeof(float));
    kunlun::check(kunlun::copy(dx.data(), x.data(), x.size() * sizeof(float), kunlun::host_to_device));
    kunlun::check(kunlun::wait());

    kunlun::Q6KWorkspace ws;
    kunlun::Q6KWeight w1(0, k, n);
    w1.upload(a.data(), a.size());
    run_q6(ws, w1, dx, dy, out_a);
    w1.upload(b.data(), b.size());
    if (w1.statistics().uploads != 2) { std::fprintf(stderr, "upload count mismatch\n"); return 2; }
    run_q6(ws, w1, dx, dy, out_b1);

    kunlun::Q6KWeight w2(0, k, n);
    w2.upload(b.data(), b.size());
    run_q6(ws, w2, dx, dy, out_b2);

    if (std::memcmp(out_a.data(), out_b2.data(), n * sizeof(float)) == 0) {
        std::fprintf(stderr, "test inputs produced identical outputs\n"); return 2;
    }
    if (std::memcmp(out_b1.data(), out_b2.data(), n * sizeof(float)) != 0) {
        std::fprintf(stderr, "Q6_REUPLOAD_FAIL stale cache after upload\n"); return 2;
    }
    for (float v : out_b1) if (!std::isfinite(v)) { std::fprintf(stderr, "nonfinite output\n"); return 2; }
    std::printf("Q6_REUPLOAD_PASS refreshed_cache=1 uploads=%zu\n", w1.statistics().uploads);
    return 0;
}
