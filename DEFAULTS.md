# Recommended defaults

The table lists the values used when these environment variables are unset.

| Setting | Default |
|---|---|
| GGML_KUNLUN_COMMON_Q4 | 1 |
| GGML_KUNLUN_SWIGLU | 1 |
| KUNLUN_LARGE_PP | 1 |
| KUNLUN_Q6_K_SDNN | 1 |
| KUNLUN_Q6_K_LEGACY | 0 |
| GGML_KUNLUN_GET_ROWS | 1 |
| GGML_KUNLUN_GET_ROWS_F32 | 1 |
| GGML_KUNLUN_PRUNE_INACTIVE_MIXED | 1 |
| KUNLUN_W8_PP | 1 |
| KUNLUN_W8_PT | 1 |
| KUNLUN_W8_QUANT_SDNN | 1 |
| KUNLUN_W8_SCRATCH_MB | 8 |
| KUNLUN_W8_SCRATCH_HBM | 0 |
| KUNLUN_V7_GEMV | 1 |
| KUNLUN_V7_WAVE60 | 1 |
| KUNLUN_V7_WAVE102 | 1 |
| KUNLUN_PP_W8 | 0 (opt-in) |
| KUNLUN_PP_W4 | 0 (opt-in) |
| KUNLUN_PP_FA | 1 |
| KUNLUN_PP_CDNN_DQ | 1 |
| KUNLUN_PP_CDNN_KC | 1 |
| KUNLUN_PP_CDNN_WV | automatic (0..35) |
| KUNLUN_PP_M512 | 1 |
| KUNLUN_PP_STEP_PROFILE | 0 |
| KUNLUN_PP_FAST (llama.cpp backend) | 1 |
| KUNLUN_PP_DEBUG (llama.cpp backend) | 0 |
| KUNLUN_QKV1 | 1 |
| KUNLUN_M1_FA_1024 | 0 (opt-in) |
| KUNLUN_WO_PT | 1 |
| KUNLUN_W60_CHAIN | 1 |
| KUNLUN_L3_RES | 1 |
| KUNLUN_LMHEAD_Q4 | 0 (opt-in) |
| KUNLUN_1PD_PROFILE | 0 |
| KUNLUN_M1_FAST (llama.cpp backend) | 1 |
| KUNLUN_1PD_M1_DEBUG (llama.cpp backend) | 0 |
| KUNLUN_XDNN_SWIGLU | 1 |
| KUNLUN_FAST_KV_CAST | 1 |

Set `KUNLUN_LARGE_PP=0` to disable the library's large-prompt dispatch. Legacy Q6 remains explicitly selectable with KUNLUN_Q6_K_LEGACY=1 while SDNN is enabled; KUNLUN_Q6_K_SDNN=0 restores CPU Q6 fallback. COMMON_Q4=0 restores the previous Q4 selection priority. GET_ROWS=0 and GET_ROWS_F32=0 independently restore CPU gathers. PRUNE_INACTIVE_MIXED=0 restores the original graph builder.

SwiGLU, common-Q4 activation quantization and SDNN Q6 can change numerical output relative to older CPU/CDNN configurations. The previous reports document these differences. GET_ROWS and graph pruning matched their prior paths bitwise in the tested models. Tiny TG measurements for graph pruning were variable and had a lower mean; this requested default policy is not a claim of universal speedup. The dated reports describe the earlier kernels and settings.

Set W8 and V7 flags before uploading model weights. Eligible V7 Q4 weights
expand to INT8 tiles during prefill. The library requests L3 scratch and
uses HBM when L3 allocation is unavailable or forced with
`KUNLUN_W8_SCRATCH_HBM=1`. Other W8 paths can still hold INT8 weights in HBM.
Single-row F32 decode uses V7 packing on eligible shapes. The legacy layout
is reconstructed on first use. Set `KUNLUN_V7_GEMV=0` before loading weights
to select the legacy layout at upload. See the
[W8 Slim review](docs/w8-slim-integration-review.ja.md) for measured
performance, memory use and numerical limits.

These defaults supersede historical opt-in/default-OFF descriptions in dated reports. See the source and latest configuration table for current behavior.

The seven Q4 acceleration flags now default to ON; see docs/RUNTIME_DEFAULTS.md for scope and rollback.

Wave60/wave102 layout selection and the common-Q4 allocation size are fixed when a
`CommonQ4Weight` is constructed. Set the V7/wave flags before model creation; changing
them later does not reinterpret an existing handle. `KUNLUN_LMHEAD_Q4` is opt-in and
re-quantizes the Q6_K output weight to Q4 wave60. With `KUNLUN_V7_WAVE60=1`, the generic
common-Q4 M=1 path uses the W8 prefill path; the single-PD M=1 fast path uses the wave60
kernels. `KUNLUN_M1_FAST` and `KUNLUN_1PD_M1_DEBUG` are read by the llama.cpp backend.

The single-PD prefill/decode default is the V7 wave60 common-Q4 layout with
on-demand PPW8 conversion inside the prefill fast path. This keeps the decode
M=1 fast path and avoids storing a separate prefill layout. PP W8 and PP W4 are
opt-in: set `KUNLUN_PP_W8=1` and/or `KUNLUN_PP_W4=1` before loading weights.
PP W4 selects name-based subsets (`KUNLUN_PP_W4_MODE`, `KUNLUN_PP_W4_PROJS`,
`KUNLUN_PP_W4_MIN_L`, `KUNLUN_PP_W4_MAX_L`, `KUNLUN_PP_W4_MAX_NMSE`) and can
fall back to an extra W8 buffer per matrix. PP W8/W4 weights have no diagnostic
activation view and are rejected by the pair and row-gather paths.
`KUNLUN_PP_FA=0` disables Flash-Attention for the PP path. V7 layers at
`pos0 == 0` use a stateless per-layer scratch FA (no persistent 256 MB shadow);
V7 at `pos0 > 0` uses the non-persistent fallback. The persistent 256 MB FP16
KV shadow is allocated and used only for PP W8/W4 layers. `KUNLUN_PP_FAST` and
`KUNLUN_PP_DEBUG` are read by the llama.cpp backend.
The PP W8/W4 layout is selected by shape and tensor name, not by whether the
single-PD prefill fast path will actually be used.

For V7 prefill, `KUNLUN_PP_CDNN_DQ` enables the CDNN dequantizer on the
dedicated prefetch stream, `KUNLUN_PP_CDNN_KC` converts K cache from K_hsd, and
`KUNLUN_PP_CDNN_WV` overrides the number of V waves prefetched (0..35).
With flash attention, chunks of up to 256 tokens prefetch 30 K waves.
After W4 Gate/Up the prefetch covers 12 K waves, or zero if Down is W4 too.
Without flash attention it covers all 35 K waves.

For full V7 stacks with CDNN prefetch enabled, chunks of 128 or more
tokens prefetch the next Q during QKV GEMM. At 256 or more they also
prefetch the next WO after RoPE. The additional slots are allocated on
first use and retained for workspace reuse (16 MiB each, at most 32 MiB).
The paired lookup table adds 9 KiB and requires a matching CDNN binary.
For 128, 192, 256, 320, 384, 448 and 512 tokens the default V counts
are 30, 32, 10, 12, 16, 20 and 24, respectively. A 512-token fallback
chunk without flash attention uses all 35. Shorter chunks and mixed
stacks use the prior schedule (no V prefetch when K is split, otherwise
7 or 17 for initial or subsequent 512-token chunks and 11 elsewhere).
SDNN handles the remaining waves. Both streams synchronize before QKV.

On Linux with the KL1 driver the empty prefetch stream can be recreated
up to twice if its queue overlaps an existing session. This check handles
two or three ordered sessions in this process, including a retiring
context. Unreadable or ambiguous lists leave stream selection unchanged.
The stream is created even when CDNN prefetch is disabled.

The optional W4 modes `gu_2_28` and `gud_2_28` use W4 for both Gate and Up
in blocks 2 through 28, with Down included only in the second mode.
Keep W8 disabled for the remaining V7 weights. With the matching single-PD
llama.cpp adapter, both modes support fused decode on Llama 2 7B. W4 weights
are stored in K-tile pairs per port for both prefill and decode. Rebuild the
host library and kernels together. The Down kernel keeps all four activation
scales. TP and attention weight validation still use the V7 layout.
Set `KUNLUN_M1_FA_1024=1` to reuse K storage for V after the KQ product at
positions 512 through 1023. Use `KUNLUN_QKV1=0` to consume the three V7
matrices directly and avoid creating a separate packed QKV copy on first use.
With the default QKV1 setting, both QKV and the W8 LM head are repacked
on the device when first needed.

## Two-PD runtime additions in 0.7.13

The validated Row and Tensor dispatches are selected when called through their
corresponding backend modes and guards. The library recognizes explicit `0`
for the newly enabled boolean switches. Tensor H=16 group4 uses the existing
M=1, F16, stride, and KV-length restrictions. Tensor KV row metadata, overwrite
handling, writer descriptor reuse and the M=128 Prefill writer maintain the
existing revision and completion checks.

GLOBAL Q4 projection preparation, the tuned WO GEMV and direct Down staging
are selected for the existing eligible Tensor shapes. The library also
exports the fixed 4096-element FP32 SUM kernel and the guarded synchronous
P2P helper. The backend selects them for the matching WO or Down collective.
WO quantization argument packing and its synchronous-copy shortcut are optional
through `GGML_KUNLUN_TP_WO_PACK_ARGS=1` and `GGML_KUNLUN_TP_WO_SYNC_COPY=1`.

All installed kernel entries may be compiled with XTDK or supplied through
`KUNLUN_PREBUILT_KERNELS`. The latter must come from a matching library build.

## Two-PD TP fast path (0.7.23)

For the validated 2PD Tensor Split V7 fast path, set all of the following to 1:
`KUNLUN_TP_DUPLEX`, `KUNLUN_TP_LOOKAHEAD`, `KUNLUN_TP_FA`, `KUNLUN_TP_RMS`,
`KUNLUN_TP_W60`, `KUNLUN_TP_PP`, and `KUNLUN_TP_HYBRID` (the combination used by
`results/tp-v7-opt/fast`). Additional TP tuning variables are read internally
by the library and llama.cpp backend. With these flags unset, 2PD tensor-split
M=1 generation hung in validation with kernel timeouts on both devices; do not
assume the single-PD defaults are a safe 2PD fallback until that is fixed.
