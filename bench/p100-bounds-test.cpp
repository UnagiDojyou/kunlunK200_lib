#include <kunlun/k200.h>
#include <algorithm>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <vector>

using namespace kunlun;

static void check_kv_row_bounds() {
    constexpr int rows = 8, width = 64, capacity = 16;
    const std::vector<float> source(rows * width, .5f);
    const std::vector<_Float16> zero(capacity * width, 0);
    const size_t source_bytes = source.size() * sizeof(float);
    const size_t dest_bytes = zero.size() * sizeof(_Float16);
    std::array<int64_t, rows> targets;
    std::iota(targets.begin(), targets.end(), 2);
    SetRowsLayout layout{};
    layout.width = width;
    layout.rows = rows;
    layout.dim2 = layout.dim3 = 1;
    layout.source_stride[0] = 4;
    layout.source_stride[1] = layout.source_stride[2] = layout.source_stride[3] = width * 4;
    layout.destination_stride[0] = layout.destination_stride[1] = layout.destination_stride[2] = width * 2;
    layout.index_stride[0] = layout.index_stride[1] = layout.index_stride[2] = sizeof(int64_t);
    layout.index_extent[0] = layout.index_extent[1] = 1;
    layout.source_bytes = 4;
    layout.index_bytes = sizeof(int64_t);
    layout.destination_rows = capacity;
    Kernel kernels[2];
    KVRowUpdate jobs[2]{};
    std::unique_ptr<Buffer> sources[2], destinations[2], indices[2];
    std::unique_ptr<KVMaxCache> owners[2];
    for (int id = 0; id < 2; ++id) {
        sources[id] = std::make_unique<Buffer>(id,source_bytes);
        destinations[id] = std::make_unique<Buffer>(id,dest_bytes);
        indices[id] = std::make_unique<Buffer>(id,sizeof(targets));
        owners[id] = std::make_unique<KVMaxCache>(id,destinations[id]->data(),dest_bytes,width,capacity,"bounds");
        select(id);
        check(copy(sources[id]->data(), source.data(), source_bytes, host_to_device));
        check(copy(destinations[id]->data(), zero.data(), dest_bytes, host_to_device));
        check(copy(indices[id]->data(), targets.data(), sizeof(targets), host_to_device));
        check(wait());
        jobs[id] = {&kernels[id], destinations[id]->data(), dest_bytes, sources[id]->data(),
                    source_bytes, indices[id]->data(), sizeof(targets), layout};
    }
    const auto & j = jobs[0];
    require(!kv_max_set_rows(*j.kernel, 0, j.dst, j.dst_bytes, j.src, j.src_bytes - 4, j.indices,
                             j.index_bytes, j.layout, targets.data(), targets.size()));
    require(!kv_max_set_rows(*j.kernel, 0, j.dst, j.dst_bytes, j.src, j.src_bytes, j.indices,
                             j.index_bytes - 1, j.layout, targets.data(), targets.size()));
    jobs[1].src_bytes -= 4;
    require(!kv_set_rows_pair(jobs, targets.data(), targets.size()));
    for (int id = 0; id < 2; ++id) {
        std::vector<_Float16> actual(zero.size());
        select(id);
        check(copy(actual.data(), destinations[id]->data(), dest_bytes, device_to_host));
        check(wait());
        require(actual == zero);
    }
    jobs[1].src_bytes += 4;
    require(kv_set_rows_pair(jobs, targets.data(), targets.size()));
    for (int id = 0; id < 2; ++id) {
        std::vector<_Float16> actual(zero.size()), expected = zero;
        for (int64_t row : targets) {
            std::fill_n(expected.begin() + row * width, width, (_Float16).5f);
        }
        select(id);
        check(copy(actual.data(), destinations[id]->data(), dest_bytes, device_to_host));
        check(wait());
        require(actual == expected);
    }
    std::puts("KV row bounds and two-PD exact-span update PASS");
}

static void check_swiglu_tight_span() {
    constexpr int width = 64, stride = 192;
    constexpr float expected = 1.0f / (1.0f + std::exp(-1.0f));
    select(0);
    for (int rows : {1, 8, 128}) {
        const size_t length = (size_t)(rows - 1) * stride + width;
        std::vector<float> input(length, 52.f), result((size_t)rows * width, -1.f);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < width; ++j) input[(size_t)i * stride + j] = 1.0f;
        }
        Buffer gate(0, length * 4), up(0, length * 4), output(0, result.size() * 4);
        check(copy(gate.data(), input.data(), gate.size(), host_to_device));
        check(copy(up.data(), input.data(), up.size(), host_to_device));
        check(wait());
        Kernel kernel;
        SwiGLULayout p{width, rows, stride * 4, stride * 4, width * 4, InputType::f32};
        require(swiglu(kernel, 0, output.data(), output.size(), gate.data(), gate.size(), up.data(), up.size(), p));
        check(copy(result.data(), output.data(), output.size(), device_to_host));
        check(wait());
        for (float actual : result) require(std::abs(actual - expected) < 2e-5f);
        std::printf("SwiGLU exact input span rows=%d width=%d stride=%d PASS\n", rows, width, stride);
    }
}

int main() {
    check_kv_row_bounds();
    check_swiglu_tight_span();
}
