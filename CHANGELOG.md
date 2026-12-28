# Changelog

## 0.8.0 (2026-12-28)

Cleanup and consolidation release completing the Kunlun K200 reorganization plan (Steps 0–3):

- **Configuration and weight profiles**: Introduced `kunlun::DeviceConfig`, `kunlun::WeightConfig`, and `kunlun::Q4Plan` with five unified weight profiles (`v7`, `ref`, `w8`, `gu`, `gud`). Storage requirements are frozen before allocation and effective placement is tracked separately after upload.
- **NMSE error handling**: Replaced `std::abort()` on W4 NMSE > 0.02 with bounded W8 fallback (only when `allow_w8_fallback` is requested and reserved before planning) or a structured exception without publishing an incomplete handle.
- **Environment variable cleanup**: Removed all `GGML_KUNLUN_*` references and retired legacy runtime switches from the library. `KUNLUN_KERNEL_DIR` is now the sole runtime environment variable read by `libkunlunk200.so`; test/benchmark inputs are isolated under `K200_TEST_*` and numerical comparisons use thread-local C++ `kunlun::OptionScope`.
- **Modular translation units and test separation**: Split all 16 production `.inc` files under `src/` into 18 independent `.cpp` translation units and internal headers, isolating Llama 2 7B single-PD fast paths into `llama7b-*`. Separated correctness validation programs into `tests/` behind `KUNLUN_BUILD_TESTS`.
- **Fast M=1 KV peak restoration**: Reseeded fast M=1 KV peaks after generic `kv_max_set_rows` writes and reset single-PD peaks at position zero.
- **Mainline Wave60 and TP prefill optimizations**: Integrated the four mainline performance commits (`79c83b7`, `0ccca69`, `f8d47b6`, `0601873`) into the split `.cpp` translation units and kernels (Wave60 `out_seq` completion signaling, attention/FFN prefetch and residual refinements, source-PD selection in direct peer copies, and 2PD V7 PP512 dequant/RMS/RoPE/CDNN split tuning), and added a reusable per-PD 14 MiB HBM workspace fallback in TP prefill (`ab4e06e`) when decode leaves too little contiguous L3.
- **Documentation refresh**: Consolidated `README.md`, `DEFAULTS.md`, and `PERFORMANCE.md`, archived historical reports under `docs/reports/` with target commit SHAs, and aligned CMake package version and `kunlun::version()` to `0.8.0`.

## 0.7.0 – 0.7.24 (2026-10 – 2026-12)

- Added FlashAttention, online softmax, KQ reuse, Flash-Decoding, KV-max caching, and grouped K/V DMA (0.7.0–0.7.6).
- Added Common Q4 activation snapshots, MAC/DMA stream GEMV, N-major GEMV, M128 owners, Q6_K SDNN output, Q4/F32 GET_ROWS, and Gate/Up pair kernels (0.7.7–0.7.15).
- Added single-PD PP W8 / PP4 W4 / V7 Wave60 & Wave102 prefill/decode kernels and 2PD Tensor Split V7 fast paths (0.7.16–0.7.24).

## 0.1.0 – 0.6.3 (2026-10)

- Initial independent C++ KL1 library, native/common Q4_0, indexed F16 `set_rows`, fused SwiGLU, and resident F16 Attention primitives.
