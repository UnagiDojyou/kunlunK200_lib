# Common Q4_0 GEMV/GEMM (opt-in)

> 対象コミット SHA: `0746cbe32082f9ef762154817887af8efdabe6bb`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

The backend can retain one versioned common-F Q4 weight region per tensor and owning PD, use GEMM for prompt matrices and GEMV for one-token matrices. Existing settings and defaults are preserved. This requires KunlunK200 >=0.4.0 (the pinned vendor submodule or an installed package).

## Settings and priority

| Mode | GGML_KUNLUN_COMMON_Q4 | GGML_KUNLUN_NATIVE_Q4 | GGML_KUNLUN_REQUANT_I8 |
|---|---|---|---|
| Common-F GEMV + GEMM | 1 | 0 | 1 |
| Legacy native GEMV / legacy CL matrices | 0 | 1 | 1 |
| CDNN INT8 | 0 | 0 | 1 |
| Original direct Q4 | 0 | 0 | 0 |
| CPU | 0 | 0 | 0; additionally -ngl 0 |

For eligible tensors: common > legacy native > requant I8. If common is unsupported, the remaining settings choose the previous storage/compute path. Requant I8 retains its existing nonzero-string semantics. COMMON_Q4 accepts exactly 1; invalid values are logged and disabled. Storage is selected during model allocation. Forward dispatch follows the stored handle, so changing environment variables after loading cannot reinterpret its bytes. Reload the model to switch modes.

KUNLUN_BROADCAST_VECTOR=1 is a separate library opt-in for contiguous row-broadcast ADD/MUL. It is not implied by COMMON_Q4 and does not alter defaults. Set it identically for CDNN and common-F in PP performance comparisons.

## Tensor and ownership contract

Common weights must be contiguous, non-view, 2D Q4_0 matrices, K divisible by 32, K<=16384, N<=32000. MUL_MAT uses W[N,K], X[M,K] and F32 Y[M,N]. F32 contiguous matrix activation is accepted by this GGML connection. F16 activations, noncontiguous activation views, weight views and batched higher-dimensional tensors follow existing backend placement/CPU fallback. Contiguous F32 activation views may run when matrix layout and element alignment hold. The standalone library also accepts finite F16 activation and partial K32.

The backend retains the original GGML Q4 host shadow for tensor reads, partial updates and CPU scheduling. A normal load packs/uploads once. A partial weight update deliberately rebuilds the affected resident PD region; it is not a forward operation. Ordinary tensors borrow a backend-owned pooled HBM region; Row Split has one region for each nonempty owning PD. Handle destruction precedes pool release. A region counter counts logical tensor suballocations, not xpu_malloc calls.

The typed library handle checks ABI version, quant_type=2, layout, scale order, padded dimensions, payload size, initialization and PD. Legacy pointers cannot be passed as common handles. GGML additionally checks K/N/type/device and the stored region pointer. There are no separate PP and TG weight copies. Workspaces belong to backend contexts/PDs; the synchronous library call and shared runtime mutex keep weights, scratch and shared SDK L3 live through completion.

## PP W8/W4 weight storage (0.7.18)

The default is the V7 wave60 layout for both prefill and decode. The single-PD
prefill fast path converts V7 weights to PPW8 on demand and keeps the K cache in
decode order, so no separate prefill layout is stored.

PP W8 (`KUNLUN_PP_W8=1`) and PP W4 (`KUNLUN_PP_W4=1`) are opt-in. With PP W8,
eligible Q4_0 weights for the 7B prefill shapes are stored as rowwise INT8 data
with one FP32 row scale. `pp_w8_ready()` and `pp_w8_neox()` report the layout;
Q/K weights can be permuted for the NeoX RoPE path. PP W4 uses name-based
selection and a rowwise 4-bit layout; `pp_w4_ready()` reports it. `common_q4_size()`
and `CommonQ4Info.payload_bytes` include the selected layout. PP W8/W4 have no
diagnostic activation view (`quantization().components=0`) and are rejected by
`common_q4_matmul_pair()` and `common_q4_get_rows()`. The layout is selected by
shape and tensor name, not by whether the single-PD prefill fast path will be
used. Set both flags to `0` (default) before constructing weights for V7.

## V7 weight storage (0.7.16)

When `KUNLUN_V7_GEMV` is enabled, eligible weights are stored in an internal V7 layout, including the wave60 and wave102 layouts for the 7B Q4_0 shapes. `v7_wave60()`, `v7_wave102()` and `v7_super96()` report the selected layout. `common_q4_size()` and `CommonQ4Info.payload_bytes` give the required allocation size; the ABI `layout=1` metadata describes the legacy Micro32Bank format, not the internal V7 bytes. Legacy kernels, including row gather, reconstruct Micro32Bank on first use and cache it. `CommonQ4Weight::generation()` changes on construction and upload; device caches that copy weights must compare it. Set the V7/wave flags before constructing weights; changing them later does not reinterpret an existing handle.

## Dispatch

M=1 uses two-component A8 common-F GEMV. M>1 uses Row A8 SD GEMM, chunks <=128 and physical rows 8/32/64/128. Padding, cropping and one-row tails of matrix requests remain on XPU. Combined512/256, Wide, Rows64/128, Combo2/4 retain the tested kernel variants and L1D capacity checks; see vendor/KunlunK200/docs/common-q4.md.

Row Split pads each local N independently to 256, then crops before existing gather. It therefore handles local rows such as 5504 without sending an invalid N to GEMV. Single PD and Layer Split use the same API. Existing peer copies/gather and synchronization are preserved.

Known GEMV L3 capacity/OOM/not-supported conditions choose an exact common-layout CL implementation with a reason and counter. Other XPU errors abort immediately. The old native CL path is never used to decode common-F bytes.

## Diagnostics

COMMON_Q4 enables common totals at exit. GGML_KUNLUN_DIAGNOSTICS=1 also enables existing path totals. Logs show first use of each M/PD, GEMV/GEMM counts, exact fallback, per-PD payload/regions/uploads and CPU pack/H2D time. Optional K200_PROFILE_PHASE tags phase counters. Smoke tests set pp/tg/warmup/cleanup; library clients need not set it. Workspace logs distinguish HBM scratch, shared L3 capacity and Combo slice scratch.

Successful PP-to-TG validation requires uploads==regions and upload_bytes==payload_bytes after a normal single model load, native_cl=0 and exact_cl=0 for supported main shapes. Report the PP M=1 work left by final-logits graph pruning separately from M>1 GEMM. Counters are cumulative for a process, so model reload tests legitimately increment regions and uploads again.

## Build and run

~~~bash
source /path/to/workspace/env.sh
cmake -S . -B build-k200 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-k200 -j4 --target llama-app llama-bench kunlun-llm-smoke kunlun-gemv-bench

export GGML_KUNLUN_COMMON_Q4=1 GGML_KUNLUN_NATIVE_Q4=0 GGML_KUNLUN_REQUANT_I8=1
export KUNLUN_BROADCAST_VECTOR=1 GGML_KUNLUN_DIAGNOSTICS=1
# Wrap every hardware invocation with the existing thermal guard and PD fail-stop monitor.
build-k200/bin/llama completion -m /models/model-q4_0.gguf \
  -ngl 99 -dev KUNLUN0 -sm none -c 2048 -b 128 -ub 128 -t 6 \
  -fa off -n 32 --temp 0 --seed 1 --ignore-eos --simple-io -no-cnv \
  -p "Explain why the sky is blue."
# Layer / Row: -dev KUNLUN0,KUNLUN1 -sm layer|row -ts 1,1
# CPU: -ngl 0 (and disable COMMON_Q4/NATIVE_Q4/REQUANT_I8 as in the table).
~~~

For an installed package, use KUNLUN_USE_SYSTEM_LIBRARY=ON, CMAKE_PREFIX_PATH pointing to its prefix, GGML_BACKEND_DL=ON and GGML_NATIVE=OFF. GGML_KUNLUN=OFF requires no SDK discovery.

## Numerical and performance limits

Common-F preserves original W4 values and FP16 block scales. GEMM Row A8 changes activation values; CPU-logit or CDNN quality equivalence is not claimed. With V7 enabled, the legacy path reconstructs weights from the W8-normalized V7 pack; at K=N=4096 the implementation NMSE is about 4e-5 for F16 and about 1.7e-4 for W8 prefill. `k200-common-q4-bench` uses 1e-4 for V7 legacy and 3e-4 for W8 prefill; the exact legacy profile remains 1e-10. Set `KUNLUN_V7_GEMV=0` and `KUNLUN_W8_PP=0` before upload for exact legacy Q4 behavior. The historical 7B Row A8 PPL 6.0438 to 6.1421 is a prior CPU experiment, not a PPL measurement of this integrated mixed PP/TG path. Current evidence separates implementation error from quantization error and measures teacher-forced logits/KL plus independent generation.

Formal legacy compact-2d, standalone dual16 and common-F are different baselines. Common-F GEMV has a known up-to-about-6% SD-body regression against standalone dual16; full LLM TG can differ more because launch, synchronization, CPU attention and F16 KV transfers remain. Common Q4 forward does not read activation back for quantization; other model operations still transfer data. See the Japanese integration report and its raw timing/memory/counter tables before choosing a mode. No default or remote branch is updated by this integration.

## Quantization diagnostic view (0.4)

The diagnostic buffers are device pointers, not activation readbacks. For components=1 at M=1 (V7 path), values are kp signed INT8 codes and scales are one FP32 per 32-value block (kp/32 values), so `qa[j] = values[j] * scales[j/32]`. For components=1 at M>1 (legacy common GEMM), values are rows of kp INT8 codes and `scales[row*16]` is the row scale. Only the last logical chunk is represented by rows; padding rows are not part of that logical count.

For components=2 at M=1 (legacy common GEMV), logical K index j maps to `i=(j/32)*64+j%32`. The main code is `values[i]`, the residual is `values[2*kp+i]`, and `scales[0]`/`scales[1]` reconstruct their sum. The buffer reserves 4*kp+1024 bytes. components=0 denotes exact CL and has no quantized activation view. These are diagnostic execution formats; they must not be mistaken for the persistent weight ABI.

For components=2 with W8 prefill (M>=2 or wave60 M=1, F32), values hold the primary codes in `values[row*k+j]` and the residual in `values[(m+row)*k+j]`; `scales[row]` is the row maximum. Reconstruct with `primary*(rmax/127) + residual*(rmax/(254*127))`.

GPU-to-CPU copies used by validation tools occur after timed execution. Steady transfer claims refer to observed memcpy API calls, excluding launch-argument command traffic and internal HBM/L3 DMA.
