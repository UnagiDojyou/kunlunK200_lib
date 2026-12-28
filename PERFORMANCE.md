# Device copies and in-place elementwise operations

`copy_rows` copies contiguous F32 rows to a strided F32 destination on one PD. Stride and column offset are measured in F32 elements. Source and destination storage must not overlap. The caller owns storage and must wait for completion before reusing it. A kernel handle belongs to one PD.

The kernel uses bounded aligned local tiles. It does not allocate device memory per call and does not invoke the runtime D2D API for each output row.

In-place elementwise operations preserve any aliased input before launching the arithmetic kernel. Repeated multi-row in-place MUL previously left some output elements unchanged without staging; staging the input with the device copy kernel removes the observed error. Dedicated numerical comparisons can override staging via C++ `kunlun::OptionScope` (`ExecutionOption::alias_copy`).

## Indexed F16 cache updates

`set_rows_f16` writes indexed F32/F16 source values directly into strided F16 storage. Byte strides, I32/I64 indices, independent broadcast dimensions, and IEEE round-to-nearest conversion are explicit in `SetRowsLayout`. All index ranges are checked on device before writing their elements. The GGML adapter validates indices and handles duplicates with the CPU reference. A validated contiguous transposed-cache pattern permits an eight-feature tile and token-run writes; the generic stride kernel remains available.

## Parallel RMS normalization

The FP32 RMS reduction uses 32 CL cores for partial sums, followed by a second kernel for normalization. Exact in-place inputs are preserved with the shared device copy kernel. Normal dispatch selects the parallel implementation for widths 512..16384 in multiples of 32 and at most 16 rows, where measured reduction savings exceed launch costs. Other shapes keep the existing implementation. Dedicated numerical tests can override dispatch via `kunlun::OptionScope` (`ExecutionOption::rms_norm`).

Device RMS normalization requires finite positive epsilon. The GGML adapter leaves zero, negative, and nonfinite epsilon to CPU evaluation; the direct low-level API rejects these parameters before launching a kernel.

## Packed primary/residual FC

Through batch 8, rowwise INT8 activation rows are submitted as a single doubled batch. One FC produces raw integer dot products, and a CL kernel applies each component scale and the row weight scale. Larger batches use two FCs automatically. Dedicated numerical tests can override this selection via `kunlun::OptionScope` (`ExecutionOption::gemv`).
