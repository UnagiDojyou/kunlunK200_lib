#pragma once

#include "execution-options.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

namespace kunlun {

// Immutable after the first initialization. Limits are per PD, in bytes.
struct DeviceConfig {
    std::string kernel_dir;
    int trace = 0;
    size_t hbm_limit = 8064ULL << 20;
    size_t l3_limit = 16ULL << 20;
};
const DeviceConfig & device_config(const DeviceConfig * initial = nullptr);

enum class WeightProfile { v7, ref, w8, gu, gud };
struct WeightConfig {
    WeightProfile profile = WeightProfile::v7;
    bool wave60 = true, wave102 = true, tp_wave60 = true;
    bool w8_pp = true; // Secondary copy for Micro32Bank, independent of the W8 profile.
    bool allow_w8_fallback = false; // GU/GUD never grow an allocation during upload.
    bool v7() const { return profile != WeightProfile::ref; }
    bool pp_w4() const { return profile == WeightProfile::gu || profile == WeightProfile::gud; }
    bool pp_w8() const { return profile == WeightProfile::w8; }
};
const WeightConfig & default_weights();

// Bind activation preparation and Q6 allocation to the same model as Q4.
class WeightScope {
    const WeightConfig * previous_;
    WeightConfig frozen_;
public:
    explicit WeightScope(const WeightConfig & config);
    ~WeightScope();
    WeightScope(const WeightScope &) = delete;
    WeightScope & operator=(const WeightScope &) = delete;
};
const WeightConfig & current_weights();


enum class Q4Layout { pending, micro32, v7, wave60, wave102, pp4, pp8 };
class Q4Plan {
public:
    Q4Plan(const WeightConfig & config, int k, int n, const char * name);
    size_t bytes() const { return size_; }
    Q4Layout requested() const { return layout_; }
    Q4Layout resolve(double nmse) const;
private:
    friend class CommonQ4Weight;
    int k_, n_;
    size_t size_ = 0;
    Q4Layout layout_ = Q4Layout::micro32;
    bool w8_pp_, allow_w8_;
    static constexpr double threshold_ = 0.02;
};


// The runtime device selection and launch arguments are process global.
std::recursive_mutex & runtime_mutex();
void check(int status);
// Optional borrowed tensor name; dimensions are copied. Clear after graph execution.
void diagnostic_tensor(const char * name, const int64_t * dimensions = nullptr);
void require(bool condition);
int device_count(int * count);
void select(int device);
int wait();
enum CopyKind { host_to_device, device_to_host, device_to_device };
int copy(void * dst, const void * src, size_t bytes, CopyKind kind);
void peer(int dst_device, void * dst, int src_device, const void * src, size_t bytes);
// The caller has completed all writes to src. Destination completion is retained.
void peer_completed(int dst_device, void * dst, int src_device, const void * src, size_t bytes);
void * allocate(int device, size_t bytes);
void release(int device, void * ptr, size_t bytes);
size_t allocated_bytes(int device);

class Buffer {
public:
    Buffer(int device, size_t bytes);
    ~Buffer();
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;
    void * data() const { return ptr_; }
    size_t size() const { return bytes_; }
private:
    int device_;
    size_t bytes_;
    void * ptr_;
};

// q6_k requires Q6KWeight + q6_k_matmul; legacy raw matmul does not accept it.
enum class WeightType { f32 = 0, f16 = 1, q4_0 = 2, rowwise_i8 = 3, q6_k = 4 };
enum class ElementwiseOp { add = 0, multiply = 1, silu = 2, rms_norm = 3, scale = 4 , rms_norm_mul = 5 };

struct ElementwiseSubmitOptions {
    bool exact_alias = false;
    bool ordered_rms = false;
};

struct SetRowsLayout {
    int width, rows, dim2, dim3;
    int source_stride[4];
    int destination_stride[3];
    int index_stride[3];
    int index_extent[2];
    int source_bytes, index_bytes, destination_rows;
    // Optional contiguous cache mapping; all zero selects generic indices.
    // Features are a multiple of 8; 1 <= tokens <= stride (since 0.4.1).
    // Device validation checks index[token*features+f] == f*stride+start+token.
    int cache_features, cache_tokens, cache_stride;
};

struct Flash4Layout;struct FlashStatistics;struct FlashInspection;
struct SwiGLULayout;
struct Matmul4Layout;struct Softmax4Layout;struct Tensor4Layout;struct Rope4Layout;struct AttentionStatistics;

class CommonQ4Weight;

class Kernel {
public:
    Kernel();
    ~Kernel();
    Kernel(const Kernel &) = delete;
    Kernel & operator=(const Kernel &) = delete;
    struct Impl;
private:
    Impl * impl_;
    friend bool get_rows_f32(Kernel &,int,void *,size_t,const void *,size_t,const int32_t *,size_t,int,int,int);
    friend bool common_q4_get_rows(Kernel &,int,void *,size_t,const CommonQ4Weight &,const int32_t *,size_t,int);
    friend bool common_q4_get_rows_async(Kernel &,int,void *,size_t,const CommonQ4Weight &,const int32_t *,size_t,int,void *);
    friend FlashStatistics flash_statistics(const Kernel &);
    friend FlashInspection flash_inspection(const Kernel &);
    friend bool flash_attention_impl(Kernel &kernel,int id,void *y,size_t yb,const void *q,size_t qb,const void *k,size_t kb,const void *v,size_t vb,const void *mask,size_t mb,const Flash4Layout &p,bool,int);
    friend bool attention_rope_impl(Kernel &kernel,int id,void *y,size_t yb,const void *x,size_t xb,const int32_t *positions,size_t pb,const Rope4Layout &p,bool,const float *,size_t);
    friend void flash_attention_complete(Kernel &,int);
    friend bool flash_attention_resume(Kernel &,int);
    friend bool flash_attention_prepare(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const Flash4Layout &);
    friend bool flash_attention_share_maxima(Kernel &,Kernel &,int);

    friend void attention_rope_complete(Kernel &,int);
    friend bool flash_attention(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const Flash4Layout &);
    friend bool attention_matmul(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const Matmul4Layout &);
    friend bool attention_softmax(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const Softmax4Layout &);
    friend bool attention_contiguous(Kernel &,int,void *,size_t,const void *,size_t,const Tensor4Layout &);
    friend bool attention_rope(Kernel &,int,void *,size_t,const void *,size_t,const int32_t *,size_t,const Rope4Layout &,const float *,size_t);
    friend AttentionStatistics attention_statistics(const Kernel &);
    friend void matmul(Kernel &, int, void *, const void *, const void *, int, int, int,
                       WeightType, const float *, const float *, int);
    friend void elementwise(Kernel &, int, void *, const void *, const void *, int, int,
                            int, ElementwiseOp, float);
    friend void copy_rows(Kernel &, int, void *, const void *, int, int, int, int);
    friend void row_pair_join(Kernel &,int,void *,void *,const void *,const void *,int,int,int,int,int);
    friend bool set_rows_f16(Kernel &, int, void *, size_t, const void *, size_t, const void *, size_t, const SetRowsLayout &);
    friend int elementwise_impl(Kernel &, int, void *, const void *, const void *, int, int, int, ElementwiseOp, float, bool, ElementwiseSubmitOptions);
    friend void tp_sum_inplace(Kernel &, int, void *, const void *, int, int);
    friend int tp_wo_sum_submit(Kernel &, void *, const void *);
    friend bool set_rows_f16_impl(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,
                                  const SetRowsLayout &,struct KVRowsPending *);
    friend int rms_norm_impl(Kernel &, int, void *, const void *, int, int, float, bool, ElementwiseSubmitOptions);
    friend bool swiglu(Kernel &, int, void *, size_t, const void *, size_t, const void *, size_t, const SwiGLULayout &);
    friend bool swiglu_submit(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const SwiGLULayout &);
};

size_t aligned(size_t bytes);
size_t packed_i8_size(int k, int rows);
float * packed_i8_scales(void * weights, int k, int rows);
float * packed_i8_maxima(void * weights, int k, int rows);
// Upload F32 rows to a caller-owned packed_i8_size(k, rows) device allocation.
void upload_i8_rows(int device, void * weights, int k, int rows,
                    int first_row, int count, const float * input);

// W: [n,k], X: [batch,k], Y: [batch,n]. All pointers refer to device memory.
// Q4_0: 18-byte blocks (little-endian F16 scale + 16 paired 4-bit values).
// rowwise_i8 requires scales[n] and maxima[6], also in device memory.
// matmul submits work; select(device) + check(wait()) completes it.
// elementwise completes before returning. K must be divisible by 32, K <= 16384.
void matmul(Kernel &, int device, void * y, const void * w, const void * x,
            int k, int n, int batch, WeightType type,
            const float * scales = nullptr, const float * maxima = nullptr, int tile = 16);
void elementwise(Kernel &, int device, void * y, const void * a, const void * b,
                 int count, int width, int b_count, ElementwiseOp op, float parameter = 0);

// Copy contiguous F32 rows into a strided device output. Pointers must not overlap.
// Stride and offset are in F32 elements. Submits work; wait() completes it.
void copy_rows(Kernel &, int device, void * dst, const void * src,
               int width, int rows, int dst_stride, int dst_offset);

// Indexed F16 updates. Strides are bytes; source/index elements are 2/4 and 4/8 bytes.
// Requires element-aligned strides and non-overlapping destination rows/head regions.
// Source/index storage must not overlap the destination.
// Returns false for an invalid index; valid updates may already have completed.
bool set_rows_f16(Kernel &, int device, void * dst, size_t dst_bytes,
                  const void * src, size_t src_bytes, const void * indices, size_t index_bytes,
                  const SetRowsLayout &);

// FP32 two-stage reduction, width 256..16384 in multiples of 32, up to 32 rows.
// Requires finite positive epsilon. Identical input/output pointers are supported.
// Completes before returning.
// Add a disjoint contiguous F32 peer partial to a contiguous F32 destination.
// This exact-alias ADD completes before returning.
void tp_sum_inplace(Kernel &, int device, void * dst, const void * peer_partial, int elements, int width);
// Submit the fixed 4096-element WO SUM on PD0. The caller must wait.
int tp_wo_sum_submit(Kernel &, void * dst, const void * peer_partial);
bool tp_wo_sum_sync_available();
void tp_wo_sum_sync_peer(int dst, void * dp, int src, const void * sp, size_t bytes);

// Wait on the selected device before reusing its kernel workspace or consuming the result.
int elementwise_submit(Kernel &, int device, void * y, const void * a, const void * b,
                       int elements, int width, int broadcast_elements, ElementwiseOp, float parameter);
// The ordered path uses the device's default CL stream. The caller drains it on error.
// Partial overlaps and broadcast aliases are unsupported by the direct alias path.
int elementwise_submit_ex(Kernel &, int device, void * y, const void * a, const void * b,
                          int elements, int width, int broadcast_elements, ElementwiseOp, float parameter,
                          ElementwiseSubmitOptions);
void rms_norm(Kernel &, int device, void * y, const void * x, int width, int rows, float epsilon);

// Native layout keeps the original Q4_0 values and FP16 block scales. N is padded to 32.
bool native_q4_layout_supported(int k, int n);
size_t native_q4_size(int k, int n);
bool pack_native_q4(void * destination, size_t bytes, const void * q4, int k, int n);
void upload_native_q4(int device, void * weights, const void * q4, int k, int n);
enum class InputType { f32, f16 };

// Lossless Q6_K signed-W8 pack v1. K16 groups remain independent.
struct Q6KInfo { uint32_t abi_version; int device,k,n; size_t scale_offset,payload_bytes; };
struct Q6KStatistics { size_t calls,uploads,upload_bytes,workspace_bytes; double pack_ms,upload_ms; };
bool q6_k_supported(int k,int n);
size_t q6_k_size(int k,int n);
struct Q6KPairTiming {
 uint64_t prepared_ns, submit_ns[2], complete_ns[2], peer_begin_ns, peer_end_ns;
 uint64_t begin_ns, quant_enqueue_ns[2], sdnn_enqueue_ns[2], wait_ns[2];
};
class Q6KWorkspace;
class Q6KWeight;
// 0: outside the supported contract, 1: complete, -1: SDK failure after draining.
// Both weights are the full mirrored 4096x32000 Q6_K pack. Both inputs are local F32.
// The complete 32000-element result belongs exclusively to PD0.
int q6_k_matmul_pair(Q6KWorkspace & ws0, Q6KWorkspace & ws1, void * y,
        const Q6KWeight & w0, const Q6KWeight & w1, const void * x0, const void * x1,
        Q6KPairTiming * timing = nullptr);
class Q6KWeight {
public:
 Q6KWeight(int device,int k,int n,void*storage=nullptr,size_t bytes=0);
 ~Q6KWeight();
 Q6KWeight(const Q6KWeight&)=delete;Q6KWeight&operator=(const Q6KWeight&)=delete;
 void upload(const void*q6,size_t bytes);
 Q6KInfo info() const;Q6KStatistics statistics() const;void*data() const;
 struct Impl;
private:
 friend int q6_k_matmul_pair(Q6KWorkspace &,Q6KWorkspace &,void *,const Q6KWeight &,const Q6KWeight &,
                             const void *,const void *,Q6KPairTiming *);
 Impl*impl_;friend void q6_k_matmul(class Q6KWorkspace&,int,void*,const Q6KWeight&,const void*,int,InputType);
 friend void m1_prepare_tp_lmhead(class M1DecodeWorkspace &, int, const Q6KWeight &);
 friend void m1_submit_tp_final_lmhead(class M1DecodeWorkspace &, int, void *, const void *, const void *, const void *, float, const Q6KWeight &, int, int, const void *, uint32_t);
 friend void m1_submit_1pd_final_lmhead(class M1DecodeWorkspace&,int,void*,void*,const void*,const void*,const void*,float,void*,const Q6KWeight&);
};
class Q6KWorkspace {
public:
 Q6KWorkspace();~Q6KWorkspace();
 Q6KWorkspace(const Q6KWorkspace&)=delete;Q6KWorkspace&operator=(const Q6KWorkspace&)=delete;
 Q6KStatistics statistics() const;
 // Number of completed GEMV rows using the diagnostic HBM partial path.
 size_t legacy_calls() const;
 struct Impl;
private:
 friend int q6_k_matmul_pair(Q6KWorkspace &,Q6KWorkspace &,void *,const Q6KWeight &,const Q6KWeight &,
                             const void *,const void *,Q6KPairTiming *);
 Impl*impl_;friend void q6_k_matmul(Q6KWorkspace&,int,void*,const Q6KWeight&,const void*,int,InputType);
};
// Contiguous X[M,K], Y[M,N]. M=1..512 uses sequential SDNN GEMV per row.
// Chunk256 symmetric A8; no host activation readback. Completes under runtime_mutex.
// EW/L1E aggregation is the default. The reference test can select HBM partials.
// Dedicated typed weight handle prevents interpreting Q4 or raw Q6 bytes as W8.
void q6_k_matmul(Q6KWorkspace&,int device,void*y,const Q6KWeight&,const void*x,int m=1,InputType type=InputType::f32);

// Byte strides describe a non-overlapping four-dimensional device view.
struct Tensor4Layout { int ne[4],nb[4];InputType type; };
// SDNN uses half inputs, symmetric INT16 DMA conversion and visible F32 accumulation/output.
// Attention chooses the implementation by shape and layout.
struct Matmul4Layout { Tensor4Layout a,b,y;bool round_b_to_f16=true; };
struct Softmax4Layout { Tensor4Layout x,y,mask;bool has_mask=false;float scale=1,max_bias=0; };
struct Rope4Layout { Tensor4Layout x,y;int n_dims,mode,n_offs;float freq_base,freq_scale,attn_factor; };
struct AttentionStatistics { size_t matmuls,softmax,copies,rope,hbm_workspace_bytes,l3_workspace_bytes,rope_host_trig,pack_calls; };
const char *tensor4_reason(const Tensor4Layout &);
const char *attention_matmul_reason(const Matmul4Layout &);
const char *attention_softmax_reason(const Softmax4Layout &);
const char *attention_rope_reason(const Rope4Layout &);
// All calls validate contracts before submission, serialize on runtime_mutex and complete before returning.
bool attention_matmul(Kernel &,int device,void *y,size_t y_bytes,const void *a,size_t a_bytes,const void *b,size_t b_bytes,const Matmul4Layout &);
bool attention_softmax(Kernel &,int device,void *y,size_t y_bytes,const void *x,size_t x_bytes,const void *mask,size_t mask_bytes,const Softmax4Layout &);
bool attention_contiguous(Kernel &,int device,void *y,size_t y_bytes,const void *x,size_t x_bytes,const Tensor4Layout &);
bool attention_rope(Kernel &,int device,void *y,size_t y_bytes,const void *x,size_t x_bytes,const int32_t *positions,size_t position_bytes,const Rope4Layout &,const float *freq_factors=nullptr,size_t freq_bytes=0);
AttentionStatistics attention_statistics(const Kernel &);

struct SwiGLULayout {
    int width, rows;
    int gate_stride, up_stride, output_stride; // Bytes between rows.
    InputType type;
};
// Empty reason means supported. Inner elements must be contiguous F32 or F16.
const char * swiglu_reason(const SwiGLULayout &);
// Computes SiLU(gate)*up with F32 intermediates and one final output rounding.
// Completes before returning. No HBM workspace or host activation transfer.
// Exact input/output alias is supported with equal row strides; partial alias is not.
// False means an unsupported layout or pointer contract; no work was submitted.
bool swiglu(Kernel &, int device, void * y, size_t y_bytes,
            const void * gate, size_t gate_bytes, const void * up, size_t up_bytes,
            const SwiGLULayout &);

// Empty string means the accelerated SD path is supported. The CL fallback accepts
// all valid native layouts, batch >= 1, and F32/F16 input. No CPU activation copy.
const char * native_q4_reason(int k, int n, int batch, InputType type);
struct NativeQ4Statistics {
    size_t accelerated, fallback;
    size_t hbm_workspace_bytes, l3_workspace_bytes;
};
class NativeQ4Workspace {
public:
    NativeQ4Workspace();
    ~NativeQ4Workspace();
    NativeQ4Workspace(const NativeQ4Workspace &) = delete;
    NativeQ4Workspace & operator=(const NativeQ4Workspace &) = delete;
    NativeQ4Statistics statistics() const;
    struct Impl;
private:
    Impl * impl_;
    friend bool native_q4_matmul(NativeQ4Workspace &, int, void *, const void *, const void *, int, int, int, InputType);
};
// Completes before returning under runtime_mutex; the workspace is bound to one PD.
// Returns true for SD, false for exact CL fallback. Device errors remain fail-fast.
// weights/input/output must not overlap. SD requires 64-byte-aligned pointers.
bool native_q4_matmul(NativeQ4Workspace &, int device, void * y, const void * weights,
                      const void * input, int k, int n, int batch = 1, InputType type = InputType::f32);

// Common Q4 ABI v1. Separate type prevents legacy native layout dispatch.
struct CommonQ4Info {
    uint32_t abi_version, quant_type, layout, scale_order;
    int k, n, kp, np, device;
    size_t scale_offset, payload_bytes;
};
bool common_q4_supported(int k, int n);
size_t common_q4_size(int k, int n);
size_t common_q4_size(int k, int n, const char * tensor_name);

struct CommonQ4ActivationStatistics {
    size_t prepare_calls, quantized_chunks, quant_kernel_launches;
    size_t prepared_matmuls, prepared_chunks, invalidations, rejected_calls;
    size_t hbm_activation_bytes;
    uint64_t quantization_ns, preparation_ns;
};
struct CommonQ4ActivationChunk {
    const void * values; const void * scales;
    int first, rows, padded_rows, kp, components;
    size_t values_bytes, scales_bytes;
};
class CommonQ4ActivationLease;
class CommonQ4Workspace;

struct CommonQ4WeightStatistics { size_t uploads, upload_bytes; double pack_ms, upload_ms; };
class CommonQ4Weight {
public:
    // Borrowed storage must be 256-byte aligned and outlive this handle and calls.
    // Null storage allocates an owned Buffer. No upload occurs in a forward call.
    CommonQ4Weight(int device, int k, int n, void * storage = nullptr, size_t bytes = 0);
    CommonQ4Weight(int device, int k, int n, void * storage, size_t bytes, const char * tensor_name);
    CommonQ4Weight(int device, const Q4Plan & plan, void * storage = nullptr, size_t bytes = 0);
    Q4Layout effective() const;
    ~CommonQ4Weight();
    CommonQ4Weight(const CommonQ4Weight &) = delete;
    CommonQ4Weight & operator=(const CommonQ4Weight &) = delete;
    CommonQ4Info info() const;
    CommonQ4WeightStatistics statistics() const;
    // Changes on construction and after every upload. Use to invalidate caches
    // that hold a device copy of this weight.
    uint64_t generation() const;
    bool v7_ready() const;
    bool v7_super96() const;
    bool v7_wave102() const;
    bool v7_wave60() const;
    const void * v7_ws_cl_data() const;
    const void * w8_scales_data() const;
    bool pp_w8_ready() const;
    bool pp_w4_ready() const;
    const void * pp_weight_data() const;
    bool pp_w8_neox() const;
    int pp_w8_k_tile() const;
    int pp_w8_k_pad() const;
    void * data() const;
    void upload(const void * q4, size_t bytes);
    void upload(const void * q4, size_t bytes, bool neox_rope_perm);
    struct Impl;
private:
    Impl * impl_;
    friend bool common_q4_matmul_pair(CommonQ4Workspace &, int, void *, void *, const CommonQ4Weight &, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
    friend bool common_q4_get_rows(Kernel &,int,void *,size_t,const CommonQ4Weight &,const int32_t *,size_t,int);
    friend bool common_q4_get_rows_async(Kernel &,int,void *,size_t,const CommonQ4Weight &,const int32_t *,size_t,int,void *);
    friend void common_q4_matmul(class CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const void *, int, InputType);
    friend bool common_q4_matmul_shared(class CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);

};
struct CommonQ4Statistics {
    // GEMV, Combined, Wide, Rows64, Rows128, Combo2, Combo4, exact CL.
    size_t paths[8], calls, chunks;
    size_t hbm_workspace_bytes, l3_workspace_bytes, slice_bytes;
};
struct CommonQ4MacStatistics {
    size_t baseline_sd_calls, stream_sd_calls, shape_fallbacks, resident_l1d_bytes;
};
struct CommonQ4TPStatistics { uint64_t prepares=0,prepare_ns=0,max_collectives=0,max_ns=0,wait_ns=0,peer_copies=0,peer_bytes=0; };
struct CommonQ4Quantization { const void * values; const void * scales; int rows, kp, components; };
struct CommonQ4PairStatistics { size_t calls, declined, l3_partial_bytes; };
enum class CommonQ4PairStatus { NotAttempted, Success, Disabled, InvalidInput, Configuration, WeightAbi, Lease, Alias, Workspace, PostFailed };
class CommonQ4Workspace {
public:
    CommonQ4Workspace();
    ~CommonQ4Workspace();
    CommonQ4Workspace(const CommonQ4Workspace &) = delete;
    CommonQ4Workspace & operator=(const CommonQ4Workspace &) = delete;
    CommonQ4TPStatistics tp_statistics() const;
    CommonQ4Statistics statistics() const;
    CommonQ4ActivationStatistics activation_statistics() const;
    CommonQ4MacStatistics mac_statistics() const;
    // Borrowed device buffers, valid until the next call or workspace destruction.
    CommonQ4Quantization quantization() const;
    struct Impl;
private:
    Impl * impl_;
    friend bool common_q4_tp_submit_pair(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
    friend bool common_q4_tp_prepare_global(CommonQ4Workspace &,CommonQ4Workspace &,const void *,const void *,int,int,uint64_t,CommonQ4ActivationLease &,CommonQ4ActivationLease &,bool);
    friend CommonQ4PairStatistics common_q4_pair_statistics(const CommonQ4Workspace &);
    friend CommonQ4PairStatus common_q4_pair_last_status(const CommonQ4Workspace &);
    friend bool common_q4_matmul_pair(CommonQ4Workspace &, int, void *, void *, const CommonQ4Weight &, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
    friend void common_q4_matmul(CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const void *, int, InputType);
    friend bool common_q4_prepare(CommonQ4Workspace &, int, const void *, int, int, InputType, uint64_t, CommonQ4ActivationLease &);
    friend bool common_q4_matmul_shared(class CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);

    friend bool common_q4_submit_shared(CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
    friend bool common_q4_tp_submit(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
    friend bool common_q4_tp_submit_padded(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
    friend bool common_q4_tp_submit_pair_padded(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
    friend bool common_q4_tp_submit_pair_glu(CommonQ4Workspace &,int,void *,size_t,bool,
        const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);

    friend void common_q4_complete(CommonQ4Workspace &);
    friend bool common_q4_prepare_submit(CommonQ4Workspace &,int,const void *,int,int,uint64_t,CommonQ4ActivationLease &);
    friend void common_q4_prepare_complete(CommonQ4Workspace &);
    friend void common_q4_finish_submit(CommonQ4Workspace &);
    friend void common_q4_crop_submit(CommonQ4Workspace &);
    friend bool common_q4_submit_pair_shared(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
};
// Contiguous X[M,K], Y[M,N]. Synchronous under runtime_mutex, one workspace/PD.
// M>1 uses Row A8, M=1 uses two-component A8. Original weight scales are exact.
// Invalid type, PD ownership, overlap or element alignment is rejected before launch.
void common_q4_matmul(CommonQ4Workspace &, int device, void * y, const CommonQ4Weight &,
                       const void * input, int m, InputType type = InputType::f32);

// A synchronous snapshot, not a pointer-keyed cache. The owner supplies a new
// nonzero generation after writes or buffer reuse. One live snapshot/workspace.
class CommonQ4ActivationLease {
public:
    CommonQ4ActivationLease();
    ~CommonQ4ActivationLease();
    CommonQ4ActivationLease(const CommonQ4ActivationLease &) = delete;
    CommonQ4ActivationLease & operator=(const CommonQ4ActivationLease &) = delete;
    void reset();
    bool matches(int device, int k, int rows, InputType, uint64_t generation) const;
    size_t chunks() const;
    CommonQ4ActivationChunk chunk(size_t index) const;
    struct Impl;
private:
    Impl * impl_;
    friend bool common_q4_tp_submit_pair(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
    friend bool common_q4_tp_prepare_global(CommonQ4Workspace &,CommonQ4Workspace &,const void *,const void *,int,int,uint64_t,CommonQ4ActivationLease &,CommonQ4ActivationLease &,bool);
    friend bool common_q4_matmul_pair(CommonQ4Workspace &, int, void *, void *, const CommonQ4Weight &, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
    friend bool common_q4_prepare(CommonQ4Workspace &, int, const void *, int, int, InputType, uint64_t, CommonQ4ActivationLease &);
    friend bool common_q4_matmul_shared(CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
};
// Unsupported descriptors return false before launch. No CPU readback occurs.
bool common_q4_prepare(CommonQ4Workspace &, int device, const void * input, int k, int rows,
                       InputType, uint64_t generation, CommonQ4ActivationLease &);
// False means no output was written. Fallback requires a raw input that meets
// the ordinary API type/shape/non-overlap contract.
bool common_q4_matmul_shared(CommonQ4Workspace &, int device, void * y, const CommonQ4Weight &,
                             const CommonQ4ActivationLease &, uint64_t generation);

// Contiguous F32 matrix to contiguous F32 rows, I32 indices, no overlapping ranges.
// K%16=0, K<=1048576, M=1..512. Completes before return; invalid IDs write no output.
bool get_rows_f32(Kernel &,int device,void *output,size_t output_bytes,const void *input,size_t input_bytes,const int32_t *indices,size_t index_bytes,int k,int n,int rows);

// Common ABI v1 only. Contiguous I32 indices and F32 output. M=1..512, K%64=0.
// Completes before returning. Invalid IDs return false without writing output.
bool common_q4_get_rows(Kernel &,int device,void *output,size_t output_bytes,const CommonQ4Weight &,const int32_t *indices,size_t index_bytes,int rows);
// Asynchronous variant. Descriptors, overlap and IDs are validated before
// launch; the gather itself completes asynchronously. Caller must synchronize
// the device before reading output or reusing the indices/weight.
bool common_q4_get_rows_async(Kernel &,int device,void *output,size_t output_bytes,const CommonQ4Weight &,const int32_t *indices,size_t index_bytes,int rows, void * stream = nullptr);

struct Statistics {
    size_t matmuls[2];
    size_t peer_copies, peer_bytes;
};
Statistics statistics();
const char * version();

// Backend-owned, exclusively tracked F16 storage. Register only when every write
// goes through tracked backend operations/copy APIs. Raw SDK writes must call
// kv_max_invalidate; unregistered/public raw FlashAttention inputs use SDK max.
class KVMaxCache {
public:
 struct Impl;
 KVMaxCache(int device,void *data,size_t bytes,int features,int rows,const char *name);
 ~KVMaxCache();
 KVMaxCache(const KVMaxCache &)=delete;
 KVMaxCache &operator=(const KVMaxCache &)=delete;
private:
 Impl *impl_;
};
void kv_max_invalidate(int device,void *data,size_t bytes);
void kv_max_zero(int device,void *data,size_t bytes);
void kv_max_mark_rows(int device,void *data,const int64_t *rows,size_t count);
// Returns true only when the write was fully handled. Input indices have already
// been copied/validated by the backend. The host target set must match the device
// indices exactly and contain no duplicates; the kernel independently checks bounds.
bool kv_max_set_rows(Kernel &,int device,void *dst,size_t dst_bytes,const void *src,size_t src_bytes,const void *indices,size_t index_bytes,const SetRowsLayout &,const int64_t *targets,size_t count);
// Only certify order when the device indices match targets element by element.
bool kv_max_set_rows(Kernel &,int device,void *dst,size_t dst_bytes,const void *src,size_t src_bytes,const void *indices,size_t index_bytes,const SetRowsLayout &,const int64_t *targets,size_t count,bool indices_in_order);
struct KVRowUpdate {
    Kernel * kernel;
    void * dst;
    size_t dst_bytes;
    const void * src;
    size_t src_bytes;
    const void * indices;
    size_t index_bytes;
    SetRowsLayout layout;
};
// Jobs are PD0 and PD1. Device indices must mirror the same immutable logical input.
// targets is the sorted set of those indices. Both PDs are complete on success.
bool kv_set_rows_pair(const KVRowUpdate (&jobs)[2],const int64_t * targets,size_t count);
// Only certify order when the device indices match targets element by element.
bool kv_set_rows_pair(const KVRowUpdate (&jobs)[2],const int64_t * targets,size_t count,bool indices_in_order);
struct KVMaxStatistics {
 size_t seeds=0,fallback_unverified=0;
 size_t lookups=0,hits=0,full_calls=0,verify_calls=0,rebuilds=0,rebuild_rows=0,writer_calls=0,writer_rows=0,invalidations=0,retired=0,metadata_bytes=0,zero_bytes=0,scan_bytes=0,meta_read_bytes=0,verify_mismatches=0;
 size_t fallback_legacy=0,fallback_pp=0,fallback_short=0,fallback_unowned=0,fallback_poison=0;
};
KVMaxStatistics kv_max_statistics(int device);
void kv_max_log_statistics();

// Synchronous pair (default Auto); false writes no output. Prepared F32 M1 only.
bool common_q4_matmul_pair(CommonQ4Workspace &, int, void *, void *, const CommonQ4Weight &, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
CommonQ4PairStatistics common_q4_pair_statistics(const CommonQ4Workspace &);
CommonQ4PairStatus common_q4_pair_last_status(const CommonQ4Workspace &);

} // namespace kunlun

namespace kunlun {
// Experimental opt-in fused Attention; Q/K/V bases must be 32-byte aligned.
struct FlashStatistics { size_t calls,hbm_workspace_bytes,l3_workspace_bytes; int block,query_tile; };
FlashStatistics flash_statistics(const Kernel &);
struct Flash4Layout { Tensor4Layout q,k,v,y,mask; bool has_mask=false; float scale=1,max_bias=0; };
const char *flash_attention_reason(const Flash4Layout &);
bool flash_attention(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const Flash4Layout &);
}

namespace kunlun {
// Submit one K-aligned M=1/8/32/64/128 chunk. Output cropping is retained.
// False means no work is pending.
// Hold the runtime mutex and retain input, output, weight and lease until complete.
// SDK calls stay on one host thread; each workspace belongs to one PD.
// Do not reuse a submitted PD or its shared L3 until complete is called.
bool common_q4_submit_shared(CommonQ4Workspace &, int, void *, const CommonQ4Weight &, const CommonQ4ActivationLease &, uint64_t);
void common_q4_complete(CommonQ4Workspace &);
}

namespace kunlun {
bool common_q4_submit_pair_shared(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
void row_pair_join(Kernel &,int,void *,void *,const void *,const void *,int,int,int,int,int);
}

namespace kunlun {
// Retain input and lease until prepare_complete; the lease is not ready before it.
// Retain all PD resources and the runtime mutex across all submitted phases.
bool common_q4_prepare_submit(CommonQ4Workspace &,int,const void *,int,int,uint64_t,CommonQ4ActivationLease &);
void common_q4_prepare_complete(CommonQ4Workspace &);
// Wait for this PD's SD, enqueue its sum/join, then use complete to drain and crop.
void common_q4_finish_submit(CommonQ4Workspace &);
}

namespace kunlun {
// Same math and pointer contract as swiglu. Retain buffers until select(id)+wait.
bool swiglu_submit(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const SwiGLULayout &);
}

namespace kunlun {
// Complete this PD's sum/join and enqueue its crop. Complete before reuse.
void common_q4_crop_submit(CommonQ4Workspace &);
}

namespace kunlun {
// TP-only logical K/padded K adapter. Existing submit contract stays unchanged.
bool common_q4_tp_submit(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
}

namespace kunlun {
// GLOBAL scale for equal 5504-element shards; completes and rejects nonfinite maxima.
bool common_q4_tp_prepare_global(CommonQ4Workspace &,CommonQ4Workspace &,const void *,const void *,int,int,uint64_t,CommonQ4ActivationLease &,CommonQ4ActivationLease &,bool parallel=true);
}

namespace kunlun {
bool common_q4_tp_submit_pair(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
// TP Gate/Up only. Outputs must be disjoint, aligned, PD-local F32 buffers of 5632 * rows elements each.
// Retain them through common_q4_complete() and any following SwiGLU. No logical output or crop is produced.
bool common_q4_tp_submit_padded(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
bool common_q4_tp_submit_pair_padded(CommonQ4Workspace &,int,void *,void *,const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
// Submits the existing Pair SDNN, then writes the fused SUM and SwiGLU to a normal HBM F32 row.
// Complete the workspace and check common_q4_pair_last_status before consuming the output.
bool common_q4_tp_submit_pair_glu(CommonQ4Workspace &,int,void *,size_t,bool,
        const CommonQ4Weight &,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
}

namespace kunlun {
// TP only. Keep source, output, kernel, L3 and runtime mutex until complete.
bool flash_attention_submit(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const Flash4Layout &);
void flash_attention_complete(Kernel &,int);
bool attention_rope_submit(Kernel &,int,void *,size_t,const void *,size_t,const int32_t *,size_t,const Rope4Layout &);
void attention_rope_complete(Kernel &,int);
}

namespace kunlun {
struct FlashInspection { const void *peaks=nullptr,*ranges=nullptr; };
FlashInspection flash_inspection(const Kernel &);
}

namespace kunlun {
// Prepare completes cast/local maxima; resume submits the existing FA kernels.
// Retain buffers, both kernels and the runtime mutex through complete/cancel.
bool flash_attention_prepare(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const void *,size_t,const Flash4Layout &);
bool flash_attention_resume(Kernel &,int);
// components: 3=K+V, 1/2 are diagnostic ablations. No tensor payload is gathered.
bool flash_attention_share_maxima(Kernel &,Kernel &,int components=3);
}

namespace kunlun {
class M1DecodeWorkspace {
public:
    M1DecodeWorkspace();
    ~M1DecodeWorkspace();
    M1DecodeWorkspace(const M1DecodeWorkspace &) = delete;
    M1DecodeWorkspace & operator=(const M1DecodeWorkspace &) = delete;
    struct Impl;
    Impl * impl_;
};
bool m1_1pd_ffn_ready(const CommonQ4Weight & g, const CommonQ4Weight & u, const CommonQ4Weight & d);
bool m1_v7_weight_ready(const CommonQ4Weight & w, bool * super96 = nullptr);
void * m1_peer_recv_buffer(M1DecodeWorkspace & ws, int id);
void * m1_gate_buf(M1DecodeWorkspace & ws, int id, int which);
void * m1_partial_buf(M1DecodeWorkspace & ws, int id);
void m1_peer_copy_direct(int dst, void * dp, int src, const void * sp, size_t bytes);
void m1_wait_device(int id);
void m1_prepare_qkv1_tp(M1DecodeWorkspace & ws, int id, int layer_idx,
                        const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv);
void m1_submit_attn_group(M1DecodeWorkspace & ws, int id, int layer_idx,
                          void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                          const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                          void * k_cache, void * v_cache, const void * pos_ptr, int pos_host, int kv_stride_elems,
                          float scale, float freq_base, float freq_scale,
                          void * wo_out, const CommonQ4Weight * wwo,
                          const void * peer_override = nullptr, uint32_t expect_seq = 0, uint32_t out_seq = 0);
bool m1_submit_attn_qkv_fast(M1DecodeWorkspace & ws, int id, int layer_idx,
                             void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                             const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                             int pos_host, float freq_base, float freq_scale,
                             const void * peer_override, uint32_t expect_seq);
void m1_submit_attn_rfw_fast(M1DecodeWorkspace & ws, int id, int layer_idx,
                             void * k_cache, void * v_cache, int pos_host, int kv_stride_elems,
                             float scale, void * wo_out, const CommonQ4Weight * wwo, uint32_t out_seq);
void m1_submit_ffn_group(M1DecodeWorkspace & ws, int id,
                         void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                         const CommonQ4Weight * wg, const CommonQ4Weight * wu, bool swap_glu,
                         void * down_out, const CommonQ4Weight * wd, int layer_idx = -1,
                         const void * peer_override = nullptr, uint32_t expect_seq = 0, uint32_t out_seq = 0);
void * m1_lm_peer_buf(M1DecodeWorkspace & ws, int id);
void * m1_l3_res_buf(M1DecodeWorkspace & ws, int id, int slot);
const void * m1_cache_norm_w(M1DecodeWorkspace & ws, int id, int slot, const void * hbm_norm_w);
void m1_prepare_tp_lmhead(M1DecodeWorkspace & ws, int id, const Q6KWeight & w_out);
void m1_submit_tp_final_lmhead(M1DecodeWorkspace & ws, int id,
                               void * logits_out, const void * partial, const void * residual,
                               const void * norm_w, float eps, const Q6KWeight & w_out,
                               int tile_start, int my_tiles,
                               const void * peer_override = nullptr, uint32_t expect_seq = 0);
void m1_quant_q8_submit(M1DecodeWorkspace & ws, int id, const void * x, int n, int slot = 0);
void m1_gemv_submit(M1DecodeWorkspace & ws, int id, void * y0, void * y1, void * y2,
                    const CommonQ4Weight * w0, const CommonQ4Weight * w1, const CommonQ4Weight * w2,
                    int n_mats, int act_slot = 0);
void m1_sum_res_rms_mul_q8_submit(M1DecodeWorkspace & ws, int id,
                                  void * res_out, void * norm_out,
                                  const void * partial, const void * peer,
                                  const void * residual, const void * norm_w,
                                  float eps, bool write_q8 = true, int act_slot = 0);
void m1_swiglu_q8_submit(M1DecodeWorkspace & ws, int id, const void * gate, const void * up, int n, int act_slot = 0);
void m1_attn_submit(M1DecodeWorkspace & ws, int id, int layer_idx,
                    void * attn_out, void * k_cache, void * v_cache,
                    const void * q_in, const void * k_in, const void * v_in,
                    const void * pos_ptr, int pos_host, int kv_stride_elems,
                    float scale, float freq_base, float freq_scale,
                    bool write_wo_q8 = true, int wo_slot = 0);
// Single-PD M=1 fused decode for the validated Llama 7B Q4_0 layout.
// The caller must hold runtime_mutex() across the submit calls and call
// m1_wait_device(id) before reading outputs or reusing buffers. Weights must
// be uploaded V7 CommonQ4 weights (4096x4096 attention, 4096x11008 gate/up,
// 11008x4096 down). norm_w holds 4096 F32 values. F32 activations and caches
// must be 64-byte aligned; logits must be 256-byte aligned. Submission is
// asynchronous and fail-fast on invalid arguments. The workspace caches
// combined QKV packs; CommonQ4Weight::generation() invalidates them on upload.
void m1_submit_1pd_attn(M1DecodeWorkspace & ws, int id, int layer_idx,
                        void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                        const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                        void * k_cache, void * v_cache, const void * pos_ptr, int pos_host, int kv_stride_elems,
                        float scale, float freq_base, float freq_scale,
                        void * wo_out, const CommonQ4Weight * wwo);
void m1_submit_1pd_ffn(M1DecodeWorkspace & ws, int id, int layer_idx,
                       void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                       const CommonQ4Weight * wg, const CommonQ4Weight * wu, bool swap_glu,
                       void * down_out, const CommonQ4Weight * wd);
void m1_submit_1pd_final_lmhead(M1DecodeWorkspace & ws, int id,
                                void * res_out, void * norm_out,
                                const void * partial, const void * residual, const void * norm_w, float eps,
                                void * logits_out, const Q6KWeight & w_out);

// Single-PD prefill workspace. It is bound to one PD, completes before returning,
// and requires 14 MB of L3 scratch plus the PP W8/W4 or V7 weights described by
// the layer specs. PP W8/W4 layers may allocate a
// persistent FP16 KV shadow of up to 256 MB; V7-converted layers use the
// non-persistent attention path. Buffers referenced by the run spec must stay
// valid until return.
struct PPPrefillLayerSpec {
    const void * attn_norm_w = nullptr;
    float attn_eps = 1e-5f;
    const CommonQ4Weight * wq = nullptr;
    const CommonQ4Weight * wk = nullptr;
    const CommonQ4Weight * wv = nullptr;
    const CommonQ4Weight * wwo = nullptr;
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    const void * ffn_norm_w = nullptr;
    float ffn_eps = 1e-5f;
    const CommonQ4Weight * wg = nullptr;
    const CommonQ4Weight * wu = nullptr;
    const CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
    bool attn_only = false;
    void * wo_out_f32 = nullptr;
};

struct PPPrefillRunSpec {
    int device = 0;
    int M = 0;
    int pos0 = 0;
    int slot0 = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float attn_scale = 0.0883883476f;
    const void * embd_f32 = nullptr;
    const PPPrefillLayerSpec * layers = nullptr;
    int n_layers = 0;
    const void * final_norm_w = nullptr;
    float final_eps = 1e-5f;
    void * final_norm_out = nullptr;
    void * last_res_out = nullptr;
};

struct TPPPrefillRunSpec {
    int M = 0;
    int pos0 = 0;
    int slot0 = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float attn_scale = 0.0883883476f;
    const void * embd_f32[2] = {};
    Kernel * embd_kern[2] = {};
    const CommonQ4Weight * embd_w[2] = {};
    const int32_t * embd_ids[2] = {};
    size_t embd_bytes = 0;
    size_t embd_ids_bytes = 0;
    const PPPrefillLayerSpec * layers[2] = {};
    int n_layers = 0;
    const void * final_norm_w[2] = {};
    float final_eps = 1e-5f;
    void * final_norm_out[2] = {};
    void * last_res_out[2] = {};
    void * tail_wo_local[2] = {};
    void * tail_wo_peer[2] = {};
    void * tail_res[2] = {};
};

class TPV7Prefill {
    struct Impl;
    Impl *impl_;
    friend void tp_pp_prefill_execute(TPV7Prefill & pp0, TPV7Prefill & pp1, TPPPrefillRunSpec & spec);
public:
    TPV7Prefill();
    ~TPV7Prefill();
    TPV7Prefill(const TPV7Prefill&)=delete;
    TPV7Prefill& operator=(const TPV7Prefill&)=delete;
    void prepare(int device);
    void attention(int device,void *out,const void *x,int rows,const CommonQ4Weight **weights,
                   void *k_cache,void *v_cache,float scale,const CommonQ4Weight *wo);
    void *receive(int device);
    void run(int device,void *y,const void *x,int rows,const CommonQ4Weight &weight,const CommonQ4Weight *up=nullptr);
};

void tp_pp_prefill_execute(TPV7Prefill & pp0, TPV7Prefill & pp1, TPPPrefillRunSpec & spec);

class PPPrefillWorkspace {
public:
    PPPrefillWorkspace();
    ~PPPrefillWorkspace();
    PPPrefillWorkspace(const PPPrefillWorkspace &) = delete;
    PPPrefillWorkspace & operator=(const PPPrefillWorkspace &) = delete;
    struct Impl;
private:
    Impl * impl_;
    friend void pp_prefill_execute(PPPrefillWorkspace & ws, const PPPrefillRunSpec & spec);
};

void pp_prefill_execute(PPPrefillWorkspace & ws, const PPPrefillRunSpec & spec);

struct GenericM1LayerSpec {
    const void * attn_norm_w = nullptr;
    float attn_eps = 1e-5f;
    const CommonQ4Weight * wq = nullptr;
    const CommonQ4Weight * wk = nullptr;
    const CommonQ4Weight * wv = nullptr;
    const CommonQ4Weight * wwo = nullptr;
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    const void * ffn_norm_w = nullptr;
    float ffn_eps = 1e-5f;
    const CommonQ4Weight * wg = nullptr;
    const CommonQ4Weight * wu = nullptr;
    const CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
};

struct GenericM1RunSpec {
    int device = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 32;
    int n_head_kv = 32;
    int head_dim = 128;
    int pos_host = 0;
    const void * pos_ptr = nullptr;
    float attn_scale = 0.0883883476f;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    bool rope_neox = false;
    const float * rope_freq_factors = nullptr;
    const void * embd_f32 = nullptr;
    const GenericM1LayerSpec * layers = nullptr;
    int n_layers = 0;
    const void * final_norm_w = nullptr;
    float final_eps = 1e-5f;
    void * final_norm_f32 = nullptr;
    void * final_add_out = nullptr;
};

class GenericM1Workspace {
public:
    GenericM1Workspace();
    ~GenericM1Workspace();
    GenericM1Workspace(const GenericM1Workspace &) = delete;
    GenericM1Workspace & operator=(const GenericM1Workspace &) = delete;
    struct Impl;
private:
    Impl * impl_;
    friend void generic_m1_execute(GenericM1Workspace & ws, const GenericM1RunSpec & spec);
};

void generic_m1_execute(GenericM1Workspace & ws, const GenericM1RunSpec & spec);

struct GenericPPLayerSpec {
    const void * attn_norm_w = nullptr;
    float attn_eps = 1e-5f;
    const CommonQ4Weight * wq = nullptr;
    const CommonQ4Weight * wk = nullptr;
    const CommonQ4Weight * wv = nullptr;
    const CommonQ4Weight * wwo = nullptr;
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    const void * ffn_norm_w = nullptr;
    float ffn_eps = 1e-5f;
    const CommonQ4Weight * wg = nullptr;
    const CommonQ4Weight * wu = nullptr;
    const CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
    bool attn_only = false;
    void * wo_out_f32 = nullptr;
};

struct GenericPPRunSpec {
    int device = 0;
    int M = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 32;
    int n_head_kv = 32;
    int head_dim = 128;
    int pos0 = 0;
    int slot0 = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    bool rope_neox = false;
    const float * rope_freq_factors = nullptr;
    float attn_scale = 0.0883883476f;
    const void * embd_f32 = nullptr;
    const GenericPPLayerSpec * layers = nullptr;
    int n_layers = 0;
    const void * final_norm_w = nullptr;
    float final_eps = 1e-5f;
    void * final_norm_out = nullptr;
    void * last_res_out = nullptr;
};

class GenericPPWorkspace {
public:
    GenericPPWorkspace();
    ~GenericPPWorkspace();
    GenericPPWorkspace(const GenericPPWorkspace &) = delete;
    GenericPPWorkspace & operator=(const GenericPPWorkspace &) = delete;
    struct Impl;
private:
    Impl * impl_;
    friend void generic_pp_prefill_execute(GenericPPWorkspace & ws, const GenericPPRunSpec & spec);
};

void generic_pp_prefill_execute(GenericPPWorkspace & ws, const GenericPPRunSpec & spec);
}
