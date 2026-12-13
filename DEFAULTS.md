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
| KUNLUN_V7_GEMV | 1 |
| KUNLUN_XDNN_SWIGLU | 1 |
| KUNLUN_FAST_KV_CAST | 1 |

Set `KUNLUN_LARGE_PP=0` to disable the library's large-prompt dispatch. Legacy Q6 remains explicitly selectable with KUNLUN_Q6_K_LEGACY=1 while SDNN is enabled; KUNLUN_Q6_K_SDNN=0 restores CPU Q6 fallback. COMMON_Q4=0 restores the previous Q4 selection priority. GET_ROWS=0 and GET_ROWS_F32=0 independently restore CPU gathers. PRUNE_INACTIVE_MIXED=0 restores the original graph builder.

SwiGLU, common-Q4 activation quantization and SDNN Q6 can change numerical output relative to older CPU/CDNN configurations. The previous reports document these differences. GET_ROWS and graph pruning matched their prior paths bitwise in the tested models. Tiny TG measurements for graph pruning were variable and had a lower mean; this requested default policy is not a claim of universal speedup. The dated reports describe the earlier kernels and settings.

Set W8 and V7 flags before uploading model weights. W8 stores an extra INT8
representation for prompt processing and is also used by the Q6 output path.
V7 changes the packed Q4 bytes used by single-row F32 decode for eligible
shapes. A fallback that needs the legacy Q4 layout reconstructs and caches
it on first use. Set `KUNLUN_V7_GEMV=0` before loading weights to select the
legacy layout at upload. See the
[P100 integration review](docs/p100-integration-review.ja.md) for measured
performance, memory requirements and API limitations.

These defaults supersede historical opt-in/default-OFF descriptions in dated reports. See the source and latest configuration table for current behavior.

The seven Q4 acceleration flags now default to ON; see docs/RUNTIME_DEFAULTS.md for scope and rollback.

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
