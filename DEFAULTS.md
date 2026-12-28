# KunlunK200 configuration (0.8.0)

The only runtime environment variable read by this library is `KUNLUN_KERNEL_DIR`. When unset, the kernel path is `kunlunk200/kernels` relative to the loaded `libkunlunk200.so`. Pass a `kunlun::DeviceConfig` on the first call to `device_config()` to supply the kernel directory, trace level (`0`, `1`, or `2`), or lower memory limits. Defaults are trace `0`, 8064 MiB HBM, and 16 MiB L3 per PD. Level `1` enables summaries and level `2` enables detailed kernel load and timing traces.

## Weight allocation and NMSE contract

The caller supplies a `kunlun::WeightConfig` before size queries. The default profile is `v7`; `ref` uses Micro32Bank, `w8` uses PP W8 for supported full-size projections (`4096x4096`, `4096x11008`, `11008x4096`), and `gu` / `gud` select canonical FFN weights in layers `blk.2..28`. Model, split, and graph validation belong to the caller.

```cpp
kunlun::WeightConfig weights;
weights.profile = kunlun::WeightProfile::gu;
kunlun::Q4Plan plan(weights, 4096, 11008, "blk.2.ffn_gate.weight");
const size_t bytes = plan.bytes();
kunlun::CommonQ4Weight weight(0, plan, storage, bytes);
weight.upload(raw, raw_bytes);
const auto placement = weight.effective();
```

`Q4Plan` freezes the requested layout and storage size before allocation; callers must reserve the full `plan.bytes()` before transfer. Both `gu` and `gud` disable W8 fallback by default (`allow_w8_fallback = false`). Setting `weights.allow_w8_fallback = true` before creating the plan reserves W8 capacity for eligible projections. During `upload()`:

- `NMSE <= 0.02`: effective placement is W4.
- `NMSE > 0.02` with `allow_w8_fallback = true` and reserved W8 capacity: effective placement falls back to W8.
- Otherwise: `upload()` throws an exception with the failure reason without calling `std::abort()` and without publishing an incomplete weight handle.

## Execution defaults and test controls

Grouped TP uses global quantization. The Wave60, Wave102, duplex transport, lookahead, attention, FlashAttention, KV-max, RMS, PP, and hybrid paths retain their validated defaults and shape/capacity guards. The W8 scratch target is 8 MiB, and the reference prefill copy is controlled by the typed `w8_pp` field.

Dedicated numerical comparisons bind individual C++ options via `kunlun::OptionScope::set` inside a thread-local scope; production code never reads test environment variables, and there is no runtime environment adapter for kernel selection.

Test and benchmark environment inputs use the `K200_TEST_` prefix (for example, `K200_TEST_LOG_DIR` for thermal guard logs and the persistent `THERMAL_ABORT` latch). Build inputs `XRE`, `XDNN`, and `XTDK_DIR` (and optional `KUNLUN_PREBUILT_KERNELS`) are build-time only. Match library headers, binaries, and CMake `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)` when upgrading.
