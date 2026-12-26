# KunlunK200 configuration (Step 1b)

The only runtime environment setting read by this library is `KUNLUN_KERNEL_DIR`. When unset, the kernel path is `kunlunk200/kernels` relative to the loaded library. Pass a `kunlun::DeviceConfig` on the first call to `device_config` to supply the directory, trace level or lower memory limits. Defaults are trace 0, 8064 MiB HBM and 16 MiB L3 per PD. Level 1 enables summaries and level 2 enables detailed profiling.

## Weight allocation

The caller supplies a `WeightConfig`. The default profile is `v7`. `ref` uses Micro32Bank, `w8` uses the supported full-size projections and `gu` / `gud` select canonical FFN names in layers 2–28. Model, split and graph validation belong to the caller.

```cpp
kunlun::WeightConfig weights;
weights.profile = kunlun::WeightProfile::gu;
kunlun::Q4Plan plan(weights, 4096, 11008, "blk.2.ffn_gate.weight");
const size_t bytes = plan.bytes();
kunlun::CommonQ4Weight weight(0, plan, storage, bytes);
weight.upload(raw, raw_bytes);
const auto placement = weight.effective();
```

A plan owns its layout and size decisions. Reserve the full storage before transfer. Both selective W4 profiles disable W8 fallback by default. Setting `weights.allow_w8_fallback = true` **before creating the plan** reserves W8 capacity for eligible projections. NMSE up to and including 0.02 yields W4. Above the limit the upload uses the reserved W8 layout or throws an exception describing the failure. Only publish an uploaded weight after success.

## Execution and experiments

Grouped TP uses global quantization. The Wave60, duplex transport, lookahead, attention, RMS, PP and hybrid paths retain their tested defaults and their shape and capacity checks. The W8 scratch target is 8 MiB. The reference prefill copy is controlled by the typed `w8_pp` field. Numerical tests bind individual C++ values with OptionScope::set inside a thread-local scope. The optional callback supplies the diagnostic phase alone. There is no environment adapter for kernel selection. Flash decoding uses automatic chunking and head layout. KV prefill follows the TP shape check. Q4 address and sum paths follow their shape checks.

Benchmark environment inputs use the `K200_TEST_` prefix. For example, `K200_TEST_LOG_DIR` is the directory for thermal samples and the persistent abort latch. Build inputs `XRE`, `XDNN` and `XTDK_DIR` are unchanged. Use matching headers and binaries when upgrading.
