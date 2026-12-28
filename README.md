# KunlunK200: KL1 device library (0.8.0)

Fork repository: [UnagiDojyou/kunlunK200_lib](https://github.com/UnagiDojyou/kunlunK200_lib).

An independent C++ userspace device library for Baidu Kunlun K200 (KL1), forked from [sam6321/KunlunK200](https://github.com/sam6321/KunlunK200). It can be built and used without GGML, `llama.cpp`, or model files. See [README.upstream.md](README.upstream.md) for the original upstream guide.

## Responsibilities

- `include/kunlun/`, `src/`: device allocation, H2D/D2H/D2D/P2P transfers, F32/F16/Q4_0/Q6_K/rowwise-INT8 matrix multiplication, V7/W8/PP4 weight layouts, resident Attention / FlashAttention, KV-max cache, and elementwise / RMS / SwiGLU / GET_ROWS / SET_ROWS kernels.
- `kernels/`: native XPU device sources compiled outside the source tree into `<libdir>/kunlunk200/kernels/*.{bin,entry}`.
- `tests/`: standalone correctness validation programs (controlled by `KUNLUN_BUILD_TESTS`, default `ON` for top-level builds).
- `bench/`: performance benchmarks (controlled by `KUNLUN_BUILD_BENCHMARKS`, default `ON`).
- `tools/thermal-guard.py` (installed as `k200-thermal-guard`): bounded execution with die/HBM temperature monitoring and a persistent 80 °C stop latch (`THERMAL_ABORT`).

The kernel driver belongs to the separate `kunlun_k200` fork, and the GGML backend / model loader / split scheduler belong to `kunlunK200_llama.cpp`. This library has no dependency on either repository.

## Dependencies and build

Tested on x86_64 Ubuntu Server 26.04.1, kernel 7.0.0-38-generic, K200 KL1, XRE 4.33.0, matching KL1 XDNN (20220919), and native x86 XTDK 2.7.98.2. Keep vendor SDKs outside this repository; see [THIRD_PARTY.md](THIRD_PARTY.md).

```bash
export XRE=/path/to/xpu-4.33.0
export XDNN=/path/to/xdnn
export XTDK_DIR=/path/to/xtdk-llvm15-ubuntu1604_x86_64
cmake -S . -B ../build/library -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/kunlun"
cmake --build ../build/library -j4
cmake --install ../build/library
```

Alternatively, pass `-DKUNLUN_PREBUILT_KERNELS=/path/to/kernels` to reuse previously compiled `.bin`/`.entry` pairs. At runtime, the library resolves kernels relative to `libkunlunk200.so` (`../lib/kunlunk200/kernels` or `kunlunk200/kernels`), and `KUNLUN_KERNEL_DIR` is the sole runtime environment variable read by the library.

## CMake consumer

```cmake
find_package(KunlunK200 0.8.0 CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE KunlunK200::kunlunk200)
```

Configure consumers with `-DCMAKE_PREFIX_PATH=/path/to/install`. Public headers do not include vendor SDK headers. See [examples/library](examples/library) for a standalone consumer example.

## API and constraints

- **Devices and memory**: PD0 and PD1 are the only supported device indices. Keep individual allocations at or below 1 GiB to stay within KL1 HBM address-region limits. Default per-PD limits are 8064 MiB HBM and 16 MiB L3 (configurable via `kunlun::DeviceConfig` on first initialization).
- **Matrix operations**: Row-major arrays computing `Y[batch, n] = X[batch, k] * transpose(W[n, k])`; `K` must be a multiple of 32 and at most 16384. `matmul()` submits work asynchronously; call `select(pd)` and `check(wait())` before reading outputs or freeing inputs.
- **Weight profiles**: Callers pass `kunlun::WeightConfig` (`v7`, `ref`, `w8`, `gu`, `gud`) to `kunlun::Q4Plan` before allocation so sizing, handle creation, and upload share one frozen decision; data-dependent NMSE checks (`<= 0.02`) determine the effective placement stored on `CommonQ4Weight`. See [DEFAULTS.md](DEFAULTS.md) for full details.
- **Concurrency and safety**: Wrap raw `select` / `copy` / `wait` sequences in `runtime_mutex()`. Never continue launching workloads after `k200-thermal-guard` writes `THERMAL_ABORT` or after a device enters state `E`.

## Benchmarks and validation

```bash
export K200_TEST_LOG_DIR=/path/outside/repos/results
guard="$HOME/.local/kunlun/bin/k200-thermal-guard"
bench="$HOME/.local/kunlun/bin/k200-bench"
"$guard" --name memory --seconds 60 -- "$bench" memory
"$guard" --name gemv --seconds 60 -- "$bench" matmul q4_0 0 4096 4096 1
```

## Documentation

- [DEFAULTS.md](DEFAULTS.md): runtime environment variable (`KUNLUN_KERNEL_DIR`), `DeviceConfig`, `WeightConfig`, NMSE contract, and `K200_TEST_*` convention.
- [CHANGELOG.md](CHANGELOG.md): release history through 0.8.0.
- [PERFORMANCE.md](PERFORMANCE.md): copy, `set_rows_f16`, RMS, and packed FC behavior notes.
- [docs/hardware.md](docs/hardware.md), [docs/setup.md](docs/setup.md), [docs/programming.md](docs/programming.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/performance.md](docs/performance.md), [docs/troubleshooting.md](docs/troubleshooting.md), [docs/glossary.md](docs/glossary.md): reference documentation.
- `docs/reports/`: archived historical evaluation and review reports (each annotated with its target commit SHA).
