# KunlunK200: KL1 device library and benchmarks

Fork repository: [kunlunK200_lib](https://github.com/UnagiDojyou/kunlunK200_lib).

A fork of [sam6321/KunlunK200](https://github.com/sam6321/KunlunK200), extended with an independent C++ library. It can be used without GGML, llama.cpp, or model files. The original guide is [README.upstream.md](README.upstream.md).

## Responsibilities

* `include/kunlun/k200.h`, `src/`: allocation, transfers, P2P, F32/F16/Q4_0 matrix multiplication, rowwise INT8 multiplication with two-pass activation correction, and elementwise operations.
* `kernels/`: device source for SIMD matrix and elementwise operations. Compiled device code is generated outside the source tree.
* `bench/library-bench.cpp`: library-only CPU-reference checks and timings for GEMV/GEMM, memory transfers, ADD, MUL, SILU, RMS normalization and scaling.
* `bench/k200_*`, `bench/kernels/`: original SDK/CDNN INT4/INT8/INT16 GEMM and pipeline experiments. These benchmark targets access the SDK directly; they are separate from the library API.
* `tools/thermal-guard.py`: bounded execution, die/HBM temperature monitoring, persistent stop latch at 80 C.

The kernel driver belongs to the separate `kunlun_k200` fork. The GGML adapter, KV-cache policy, model loading and layer/row splitting belong to the separate `llama.cpp` fork. This library has no dependency on either source tree.

## Dependencies and build

Tested on x86_64 Ubuntu Server 26.04.1, kernel 7.0.0-38-generic, K200 KL1, XRE 4.33.0, matching KL1 XDNN (20220919), and native x86 XTDK 2.7.98.2. Use the XDNN version identified in [THIRD_PARTY.md](THIRD_PARTY.md); newer XDNN packages can have incompatible APIs.

Keep SDK installations outside this repository. `XRE` contains `include/` and `lib64/`, `XDNN` contains `include/` and `so/`, and `XTDK_DIR` contains `bin/clang-10` and the XPU builtins. The validated native package is [XTDK 2.7.98.2](https://klx-sdk-release-public.su.bcebos.com/xtdk_llvm15/release_paddle/2.7.98.2/xtdk-llvm15-ubuntu1604_x86_64.tar.gz).

```bash
export XRE=/path/to/xpu-4.33.0
export XDNN=/path/to/xdnn
export XTDK_DIR=/path/to/xtdk-llvm15-ubuntu1604_x86_64
cmake -S . -B ../build/library -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/kunlun"
cmake --build ../build/library -j4
cmake --install ../build/library
```

Alternatively, set `KUNLUN_PREBUILT_KERNELS` to an external directory containing the two validated `.bin`/`.entry` pairs. The loader resolves installed kernels relative to `libkunlunk200.so`; `KUNLUN_KERNEL_DIR` is an optional runtime override. Moving the install prefix does not require recompilation. XRE and XDNN remain external shared-library dependencies.

## CMake consumer

```cmake
find_package(KunlunK200 0.1 CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE KunlunK200::kunlunk200)
```

Configure with `-DCMAKE_PREFIX_PATH=/path/to/install`. Public headers do not include vendor SDK headers. See [examples/library](examples/library) for a separate consumer project.

The API accepts device pointers and row-major arrays. Matrix multiplication computes `Y[batch,n] = X[batch,k] * transpose(W[n,k])`; a batch of one is GEMV. K must be a multiple of 32 and no greater than 16384. Each `Kernel` is bound to the first PD on which it is used. `matmul()` submits work; call `select(pd)` followed by `check(wait())` before reading results or freeing inputs. `elementwise()` completes before returning. Use `runtime_mutex()` around sequences of raw `select`, `copy` and `wait`, because device selection and launch arguments are process global. Allocation and high-level operations already take that recursive lock.

`allocate()` returns null on allocation failure. `Buffer` and checked operations print an error and abort on failure; this is currently a fail-fast API, not a recoverable status API. PD0 and PD1 are the only supported device indices. Individual allocations should stay at or below 1 GiB to avoid KL1 HBM address-region limits.

Q4_0 uses 18-byte blocks (F16 scale plus 16 low/high nibble pairs for 32 values). It is distinct from the vendor CDNN INT4 format. `rowwise_i8` adds weight quantization and stages activation quantization on the CPU; it changes results and uses more device memory than Q4_0. Compare accuracy as well as speed. `upload_i8_rows()` takes F32 host weights and builds the packed allocation used by this path.

## Benchmarks

```bash
export KUNLUN_LOG_DIR=/path/outside/repos/results
guard="$HOME/.local/kunlun/bin/k200-thermal-guard"
bench="$HOME/.local/kunlun/bin/k200-bench"
"$guard" --name memory --seconds 60 -- "$bench" memory
"$guard" --name gemv --seconds 60 -- "$bench" matmul q4_0 0 4096 4096 1
"$guard" --name gemm --seconds 60 -- "$bench" matmul i8 1 1024 512 4
"$guard" --name rms --seconds 60 -- "$bench" rms
```

`k200-bench OP FORMAT PD K N BATCH` checks every output against a CPU reference. Formats are `f32`, `f16`, `q4_0`, `i8`; operations also include `pipeline`, `memory`, `add`, `multiply`, `silu`, `rms`, `scale`. `pipeline` alternates matrix multiplication and in-place SILU with the same Kernel instance and checks the combined output. Default dimensions are 256, 65, 4, including an output-row tail. The memory test checks H2D, D2D, P2P and D2H. Original benchmarks are built as `k200-gemm-bench`, `k200-int4-bench`, `k200-pipe-bench`, `k200-smoke` and `k200-vvadd`. Their native kernel experiments retain their original documented command-line options; they are not part of the public ABI.

Never continue running after the temperature guard creates `THERMAL_ABORT`. Kernel errors also require stopping clients and checking both PD states. The driver fork documents the card-wide reset procedure. No reset is performed automatically by this library.

## Source and binary policy

New source is covered by the existing MIT license. Vendor components retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md). SDKs, model files, logs and builds are external. This fork removes the formerly tracked XDNN payload from its current tree; upstream Git history still contains those files. The upstream ancestry is intentionally preserved.

## Native Q4_0 (opt-in)

Version 0.3 adds a standalone native Q4_0 API without changing existing matmul defaults. See [native Q4 API, constraints, benchmarks and source provenance](docs/native-q4.md). Native preserves Q4 weights at approximately 4.5 bpw; CDNN remains faster in the measured B1 cases.

## Optional common Q4_0 matrices

Version 0.4 adds a typed, versioned common-F weight handle for GEMV and SD GEMM. Existing APIs and defaults are preserved. See [the ABI, ownership and dispatch guide](docs/common-q4.md) for build commands, limitations, diagnostics and the independent broadcast opt-in.

See [F16 indexed cache updates](docs/set-rows.md).

See [Fused SwiGLU](docs/swiglu.md).

Native resident F16 Attention is available as an explicit opt-in; see [Attention implementation, constraints and measurement notes](docs/attention.md).

Version 0.6.1 adds direct SDNN Attention matrix multiplication with half KV inputs and F32 visible accumulation/output. The CL reference remains selectable; see [precision, layout and dispatch details](docs/attention.md#sdnn-matrix-multiplication-061).

Version 0.6.2 adds the local-memory CL Softmax path for rows up to 3072 elements, independent F16/F32 I/O, and `KUNLUN_ATTENTION_SOFTMAX=legacy` for comparison/fallback. Native exp and the previous SDNN matrix path are retained; see [Softmax details](docs/attention.md#softmax).

Version 0.6.3 adds a dedicated SDNN DMA range pass and a shared preprocessing completion wait. MAC arithmetic and fast CL Softmax are retained. `KUNLUN_ATTENTION_PREP=legacy` selects the previous preprocessing. See [SDNN preprocessing](docs/attention.md#sdnn-preprocessing-063).

## Experimental FlashAttention (0.7.0)

The opt-in SDNN/CL block Attention path uses shared L3 for scores, probabilities and FP32 online state. See [configuration, contracts and comparison controls](docs/flash-attention.md). The separate Attention path remains the default.

### 0.7.4: exact KV maximum reuse

`KUNLUN_FLASH_KV_MAX=auto` (default) reuses GPU maxima only for backend-owned,
tracked finite F16 storage and proven-zero append slots. `legacy` retains SDK
findmax; `verify` independently compares cache hits with SDK results. Unknown
writes/restore, alias and unsupported layouts safely fall back. KQ/PV, Online
Softmax and quantization arithmetic are unchanged.

Auto starts at S512 for D*HK >= 1024, and S8192 for 256 <= D*HK < 1024.
Smaller features are opt-in only. Capacity below the threshold also retains the
original writer. See [Japanese evaluation](docs/reports/kv-max-0.7.4.ja.md) and
[reproduction](docs/reports/kv-max-0.7.4-reproduce.ja.md).

### 0.7.5: SDNN/CL pipeline

Version 0.7.5 overlaps next-block KQ with ordered online softmax using two Score/P slots and separate streams. Automatic selection is limited to the measured D128 and long-context D64 TG families; PP and other shapes remain sequential. See [pipeline controls, ownership and benchmarks](docs/flash-pipeline.md).

Additional bit-preserving KL1 Online Softmax is available explicitly with `KUNLUN_FLASH_ONLINE=simd8`; defaults are unchanged. See [docs/flash-online-extra.md](docs/flash-online-extra.md).

<!-- KV_DMA_076 -->

## FlashAttention K/V DMA 0.7.6

`KUNLUN_FLASH_KV_DMA=auto/legacy/coalesced` selects the validated TG path or the retained transfer kernels. Small-KV-head decoding experiments use explicit `decode2/decode4`. Online auto remains Ordered. See [evaluation](docs/flash-kv-dma.md) and [reproduction](docs/flash-kv-dma.md#build-and-comparison).

## Common Q4 Activation snapshots (0.7.7)

The optional prepared-activation API reuses identical quantization results across QKV and FFN gate/up projections. It keeps common weight ABI v1 and the validated 0.7.6 kernels unchanged. See [ownership, limits and benchmarks](docs/q4-activation-sharing.md). Existing matmul APIs remain available.

## Q4 GEMV MAC/DMA stream (0.7.8)

Set `KUNLUN_Q4_MAC_DMA=1` to opt into the validated common-Q4 GEMV stream; the default remains disabled. Quantization, weight ABI v1, Activation sharing and existing GEMM dispatch are unchanged. See [selection, ownership and memory limits](docs/q4-mac-dma.md). The standalone `k200-q4-mac-bench` compares stable/stream and ordinary/prepared API paths with bitwise checks and raw samples.

Optional N-major GEMV (0.7.9, default off): [configuration and limits](docs/q4-gemv-nmajor.md).

Optional PP optimization: [M128 Q4 GEMM controllers (0.7.10)](docs/q4-gemm-owners.md).

Optional PP512 offload: [large-query Flash/RoPE and tracked KV writes](docs/large-pp.md).

## 0.7.12 optimization defaults

See [selection, shape guards and disabling options](docs/optimization-defaults.md). Activation sharing, GEMV stream/N-major and M128 Owners are automatic only within the existing common-Q4 profile and validated shapes. Common-Q4/Attention profiles, Large PP and SwiGLU remain opt-in. Explicit 0 retains the preceding path.

## 0.7.12 quality assessment

See [SwiGLU and Large PP quality results](docs/quality-20261030.md). Both remain opt-in. Standalone Large PP is promising on the two evaluated model configurations, while SwiGLU interaction and unverified profile coverage require caution. The existing four automatic Q4 optimizations are unchanged.

## Experimental Q6_K SDNN output GEMV

The opt-in typed Q6 API preserves signed-six-bit weights through a load-time W8 pack and K16 FP32 scales. It remains opt-in. EW/L1E aggregation removes HBM partials and the CL join; the tested 7B GEMV is faster than CPU, while Tiny host-output latency is approximately equal. See [Q6 SDNN](docs/q6-k-sdnn/README.md) and [on-chip results](docs/q6-onchip/REPORT.ja.md).

## Q4 embedding GET_ROWS

The typed common-Q4 row-gather API decodes directly on XPU without another weight layout. GGML integration remains opt-in and preserves CPU fallback. See [contracts](docs/get-rows/GET_ROWS.md) and [evaluation](docs/get-rows/REPORT.ja.md).

## F32 activation GET_ROWS

The validated F32 row-gather API copies selected rows directly on XPU. GGML integration is independently opt-in. See [contracts](docs/get-rows-f32/GET_ROWS_F32.md) and [evaluation](docs/get-rows-f32/REPORT.ja.md).

Runtime defaults updated 2026-11-04: see docs/RUNTIME_DEFAULTS.md.
## Current recommended defaults

See [DEFAULTS.md](DEFAULTS.md). Common Q4, new SDNN Q6, Q4/F32 GET_ROWS and pure-token graph specialization are enabled when unset. The library enables Large PP when unset and accepts `KUNLUN_LARGE_PP=0` to disable it. The [P100 integration review](docs/p100-integration-review.ja.md) records the measured configuration and dispatch limitations.

### 0.7.15

Adds `q6_k_matmul_pair()` for a terminal, single-row 4096 x 32000
Q6_K output on two PDs. The existing packed ABI and kernel binaries are
unchanged. Both devices complete before PD1's logits are copied into
the final PD0 buffer.

### 0.7.16

Adds single-PD M=1 fused decode APIs and V7 wave60/wave102 common-Q4 weight
layouts. Fixes Q6_K re-upload cache invalidation, row-gather conversion of V7
weights, quantization diagnostic views, async row-gather validation, and the
M1 API contract. Use `common_q4_size()` for storage and
`CommonQ4Weight::generation()` for cache invalidation. See the
[integration review](docs/tg1pd-35-integration-review.ja.md) and
[fix report](docs/tg1pd-35-fix-report.ja.md).

### 0.7.17

Adds the single-PD prefill W8 fusion API and kernels. Frees PP workspace kernel
code, ties fallback workspaces to `CommonQ4Workspace`, rejects PP W8 weights in
the pair and row-gather paths, restores the 2-argument `upload()` symbol as an
overload, and updates the ABI/defaults documentation. The library version is
0.7.17. See the [PP integration review](docs/pp1pd-1500-integration-review.ja.md)
and [fix report](docs/pp1pd-1500-fix-report.ja.md).

### 0.7.18

Makes the V7 unified prefill/decode layout the default (`KUNLUN_PP_W4=0`,
`KUNLUN_PP_W8=0`) and keeps PP W8/W4 opt-in. Disables the persistent FA KV shadow
for V7-converted layers, rejects mixed W4/W8 gate/up layouts, makes the NeoX K/Q
scale cache generation-aware, waits for previous device work, and adds missing
wait/check pairs around pos/kv-slot host reads. The library version is 0.7.18.
See the [PP layout review](docs/pp1pd-1500-layout-review.ja.md) and
[fix report](docs/pp1pd-1500-layout-fix-report.ja.md).

### 0.7.19

Adds stateless scratch Flash-Attention for V7 prefill at `pos == 0` (no
persistent KV shadow; restores PP512 to about 1188 tok/s) and adds `sm2lm_off`
backoff to the Q6 lm_head and PP W8/W4 GEMM/GU kernels to reduce K200 SDNN SM
crossbar livelock. The library version is 0.7.19. Known issue: a 50-repetition
generation stress still hit a PD0 kernel timeout at TG run 36/50 and TG-only
run 41/50; the backoff is not yet applied to all M1/PP SM2LM polling sites. See
the [PP/TG stability review](docs/pp1pd-1500-pptg-stability-review.ja.md).

### 0.7.20

Adds a CDNN V7 dequantizer on a dedicated stream that prefetches the next
layer's Q/K and WV head waves, and converts K cache directly from K_hsd. The
SDNN dequantizer is single-port/nb=16 with wave-range support, RMS padding has
a fast path, and RoPE cos/sin tables are cached. Default V7 PP512 improves from
about 1188 to about 1470 tok/s with unchanged PPL/logits. The library version
is 0.7.20. Known issue: the random TG timeout from 0.7.19 remains; see the
[V7 prefill review](docs/pp1pd-1500-v7-prefill-review.ja.md).

### 0.7.21

Adds a single-division SM2LM backoff to the wave60 Q4 GEMV and GU kernels used
by the default single-PD M=1 decode path. TG-only 50-repetition, PG 50-repetition
and TG-only 100-repetition stress complete without a timeout; PPL/logits and
verify results are unchanged. The library version is 0.7.21. Other M1/FFN and
PP kernels still lack the backoff; see the
[TG timeout fix report](docs/pp1pd-1500-tg-timeout-fix-report.ja.md).

### 0.7.22

Adds V7 prefill speedups: paired CDNN dequantization with early next-Q and
next-WO prefetch, optional PP4 W4 K-tile pairing for prefill and M=1 decode,
device-side QKV1 and Q6 LF packing, lazy score/KV allocation, and KL1 stream
queue-collision retry. Independent measurements on Llama 2 7B Q4_0: PP512
1670 tok/s (from 1470), PP1024 1201 tok/s, PPL 4.4925 unchanged, and
512+128 decode logits bitwise equal with `KUNLUN_M1_FA_1024=1`. The library
version is 0.7.22. Known limitations: the default without
`KUNLUN_M1_FA_1024=1` has slower PG and different long-context decode logits;
PP4 W4 modes change quality (gud PPL 4.6246); 64-token prefill retains the old
V7 first-run variability; see the
[PP4/prefill review](docs/pp1pd-1500-pp-bit-review.ja.md).

### 0.7.23

Adds two-PD (Tensor Split) V7 optimization: TP prefill/decode fast paths, V7
attention and wave60 kernels, duplex/lookahead scheduling, peer P2P buffers,
and TP M1 decode. With the 2PD tensor split and the TP fast environment
(`KUNLUN_TP_DUPLEX`, `LOOKAHEAD`, `FA`, `RMS`, `W60`, `PP`, `HYBRID` all 1),
independent Llama 2 7B Q4_0 measurements improve PP512 from 804.7 to 3031
tok/s, TG128 from 52.0 to 79.6 tok/s, and PG512+128 from 192.3 to 308.2 tok/s.
The library version is 0.7.23. Critical caveat: without those TP flags the
2PD tensor-split M=1 generation path hung in validation (PD0/PD1 kernel
timeouts); see the [TP V7 review](docs/pp1pd-1500-tp-v7-review.ja.md).

### 0.7.24

Makes the 2PD Tensor Split V7 fast path the default. The seven TP switches
(`KUNLUN_TP_DUPLEX`, `LOOKAHEAD`, `FA`, `RMS`, `W60`, `PP`, `HYBRID`) are
enabled when unset and can be disabled with an explicit 0. 2PD without any TP
environment now completes; independent 50-repetition results are PP512 3020,
TG128 79.3 and PG512+128 305.8 tok/s, with single-PD performance unchanged.
The library version is 0.7.24. Known issue: repeated TP runs can produce
different logits (also with the flags explicitly set); see the
[TP V7 review](docs/pp1pd-1500-tp-v7-review.ja.md).
