#pragma once

#include <thread>
#if defined(__linux__)
#include <unistd.h>
#endif
#include <kunlun/k200.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <limits.h>
#include <memory>
#include <chrono>
#include <map>
#include <deque>
#include <stdexcept>
#include <functional>

namespace kunlun {
namespace xdnn = baidu::xpu::api;
namespace detail {}
using namespace detail;

#include "../kernels/attention-config.h"
}

namespace kunlun {

const char * execution_option(ExecutionOption key);

namespace detail __attribute__((visibility("hidden"))) {

void m1_note_sdnn_clobber(int id);
void m1_note_kv_invalidation(int id);
struct KVLayout {
    int blocks = 0;  // Number of blocked 128-row units. The rest is flat.
    int transposed = 0;
    int contig = -1;
    bool value = false;
    uint64_t version = 0;
};
uint64_t kv_next_version();
KVLayout & kv_1pd_layout(int id, void * data, int end);
void kv_1pd_prepare(int id, void * data, KVLayout & layout, int past, int end, bool value);
extern std::recursive_mutex mutex;
extern std::atomic<size_t> matmuls[2];
extern std::atomic<size_t> peer_copies;
extern std::atomic<size_t> peer_bytes;
std::string kernel_directory();

} // namespace detail
inline void check_at(int status,const char *file,int line,const char *api) {
    if(status){std::fprintf(stderr,"Kunlun failure: api=%s file=%s line=%d status=%d\n",api,file,line,status);check(status);}
}
#define check(...) check_at((__VA_ARGS__),__FILE__,__LINE__,#__VA_ARGS__)
struct Kernel::Impl {
    bool tp_rope_pending=false;
    std::shared_ptr<void> flash;
    bool submit_glu=false;
    Impl * elementwise = nullptr;
    Impl * tp_sum = nullptr;
    Impl * tp_wo_sum = nullptr;
    Impl * broadcast = nullptr;
    Impl * swiglu = nullptr;
    Impl * attention_pack_a=nullptr,*attention_pack_b=nullptr;
    Impl * attention_range_dma=nullptr;
    Impl * attention_range=nullptr,*attention_sd=nullptr;
    Impl * attention_sm_fast=nullptr,*attention_sm_typed=nullptr;
    Impl * attention_mm=nullptr,*attention_sm=nullptr,*attention_cp=nullptr,*attention_phase=nullptr,*attention_rope=nullptr;
    std::vector<int32_t> rope_pos_cache;
    int rope_dims_cache = 0;
    float rope_fb_cache = 0.0f, rope_fs_cache = 0.0f, rope_af_cache = 0.0f;
    size_t attention_calls[4]={};
    size_t attention_host_trig=0,attention_pack_calls=0;
    std::vector<unsigned char> attention_config_cache;
    Impl * get_rows = nullptr;
    Impl * get_rows_f32 = nullptr;
    Impl * copy_rows = nullptr;
    Impl * row_join = nullptr;
    Impl * set_rows = nullptr;
    Impl * flash_set_rows = nullptr;
    Impl * rms_partial = nullptr;
    Impl * rms_output = nullptr;
    Impl * combine = nullptr;
    void * scratch = nullptr;
    size_t scratch_size = 0;
    int id = -1;
    void * alias_input = nullptr;
    size_t alias_input_size = 0;
    void * code = nullptr;
    XPUFunc fn = nullptr;
    std::string symbol;
    xdnn::Context * vendor = nullptr;
    void * quant = nullptr, * correction = nullptr, * input_max = nullptr;
    size_t quant_size = 0, correction_size = 0;
};
void load_kernel(Kernel::Impl & k, const char * name, int id, bool sd = false);
struct KVRowsPending {
    void * status = nullptr;
    size_t status_bytes = sizeof(int);
    int launch_error = 0;
    std::function<void(bool)> commit;
    bool wait_only = false;
};

namespace detail __attribute__((visibility("hidden"))) {

extern size_t l3_used[2];
bool reserve_l3(int id, void ** ptr, size_t bytes);
struct NativeL3 {
    int id;
    void * pointer = nullptr;
    size_t bytes = 0;
    explicit NativeL3(int device): id(device) {}
    ~NativeL3() {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (pointer) { select(id); check(xpu_wait()); check(xpu_free(pointer)); l3_used[id] -= bytes; }
    }
    bool reserve(size_t size) {
        if (bytes >= size) return true;
        select(id); check(xpu_wait());
        if (pointer) { check(xpu_free(pointer)); l3_used[id] -= bytes; pointer=nullptr; bytes=0; }
        if (!reserve_l3(id, &pointer, size)) return false;
        require(pointer && ((uintptr_t)pointer&255) == 0); bytes=size; return true;
    }
};
extern std::weak_ptr<NativeL3> native_l3[2];
struct NativeArgument { const void * value; size_t size; };
template<class T> NativeArgument native_arg(const T & value) { return {&value,sizeof(T)}; }
int native_launch_status(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores);
void native_launch(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores);
void native_launch_stream(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores, XPUStream stream, const void *timeline=nullptr, int slot=0);
void native_reserve(std::unique_ptr<Buffer> & buffer, int id, size_t size);

} // namespace detail
struct Q6KWeight::Impl {
    Q6KInfo info;
    Q6KStatistics stats{};
    std::unique_ptr<Buffer> owned;
    void *storage;
    bool ready=false;
    std::unique_ptr<Buffer> w8_data, w8_scales, w8_sdnn_shard;
    mutable std::unique_ptr<Buffer> w8_sdnn_full;
    mutable std::unique_ptr<Buffer> w8_sdnn_lf;
    mutable std::unique_ptr<Buffer> q4_w60_data, q4_w60_ws_cl;
    mutable std::unique_ptr<Buffer> q4_w60_tp_data, q4_w60_tp_ws_cl;
    bool w8_ready=false;
    bool w8_sdnn_ready=false;
    mutable bool w8_sdnn_full_ready=false;
    mutable bool w8_sdnn_lf_ready=false;
    mutable bool q4_w60_ready=false;
    mutable int  q4_w60_tp_t0=-1, q4_w60_tp_nt=0;
};
__attribute__((visibility("hidden"))) const void * q6_ensure_w8_sdnn_full(const Q6KWeight::Impl & w);
__attribute__((visibility("hidden"))) const void * q6_ensure_w8_sdnn_lf(const Q6KWeight::Impl & w, Kernel::Impl & kernel);
__attribute__((visibility("hidden"))) bool q6_ensure_q4_wave60(const Q6KWeight::Impl & w);
__attribute__((visibility("hidden"))) bool q6_ensure_q4_wave60_tp(const Q6KWeight::Impl & w, int tile_start, int my_tiles);

namespace detail __attribute__((visibility("hidden"))) {

int tensor4_bytes(const Tensor4Layout &p);
size_t tensor4_span(const Tensor4Layout &p);
size_t tensor4_count(const Tensor4Layout &p);
bool tensor4_pointer(const void *ptr,size_t bytes,const Tensor4Layout &p);
bool tensor4_overlap(const void *a,const Tensor4Layout &pa,const void *b,const Tensor4Layout &pb);
KunlunAttentionConfig attention_config(const Tensor4Layout &y,const Tensor4Layout &a);
void attention_launch(Kernel::Impl &state,int id,const char *name,const KunlunAttentionConfig &p,
                      std::initializer_list<const void*> pointers,bool sd=false);
using KVKey=std::pair<int,uintptr_t>;
bool kv_tracking_any();
bool kv_tracked_rows();
void kv_retire(int id,void *ptr,size_t bytes);
void kv_copy_notice(void *dst,size_t n);
bool kv_max_prepare(int id,const void *k,const Tensor4Layout &pk,const void *v,const Tensor4Layout &pv,int queries,void *peaks,xdnn::Context *vendor,bool tensor_parallel);
void kv_max_finish(int id,const void *k,const Tensor4Layout &pk,const void *v,const Tensor4Layout &pv,void *peaks);

} // namespace detail

} // namespace kunlun
