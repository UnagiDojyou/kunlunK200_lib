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

extern char ** environ;
namespace kunlun {

// Share the legacy option snapshot with the front end. Keep phase markers live.
const char * process_option(const char * name) {
    static const auto options = [] {
        std::map<std::string, std::string, std::less<>> values;
        for (char ** it = environ; it && *it; ++it) {
            if (std::strncmp(*it, "KUNLUN_", 7) && std::strncmp(*it, "GGML_KUNLUN_", 12) &&
                std::strncmp(*it, "TP_", 3)) continue;
            const char * eq = std::strchr(*it, '=');
            if (eq) values.emplace(std::string(*it, eq - *it), eq + 1);
        }
        return values;
    }();
    auto it = options.find(name);
    return it == options.end() ? nullptr : it->second.c_str();
}

const DeviceConfig & device_config(const DeviceConfig * initial) {
    static const DeviceConfig config = [initial] {
        DeviceConfig c;
        if (initial) c = *initial;
        else {
            if (auto dir = process_option("KUNLUN_KERNEL_DIR")) c.kernel_dir = dir;
            c.trace = process_option("GGML_KUNLUN_DIAGNOSTICS") ? 1 : 0;
        }
        if (c.hbm_limit > (8064ULL << 20) || c.l3_limit > (16ULL << 20))
            throw std::invalid_argument("Kunlun device capacity exceeded");
        return c;
    }();
    return config;
}

WeightConfig WeightConfig::parse(const char * (*read)(const char *)) {
    WeightConfig c;
    auto value = [read](const char * key) {
        const char * s = read(key);
        return std::string(s ? s : "");
    };
    auto enabled = [&](const char * key) {
        auto s = value(key);
        return !s.empty() && s != "0";
    };
    c.v7 = value("KUNLUN_V7_GEMV") != "0";
    c.wave60 = value("KUNLUN_V7_WAVE60") != "0";
    c.wave102 = value("KUNLUN_V7_WAVE102") != "0";
    c.tp_wave60 = value("KUNLUN_TP_W60") != "0";
    c.w8_pp = value("KUNLUN_W8_PP") != "0";
    c.pp_w8 = enabled("KUNLUN_PP_W8");
    c.pp_w4 = enabled("KUNLUN_PP_W4");
    c.ffn_only = value("KUNLUN_PP_W4_FFN_ONLY") == "1";
    c.mode = value("KUNLUN_PP_W4_MODE");
    c.projections = value("KUNLUN_PP_W4_PROJS");
    auto lo = value("KUNLUN_PP_W4_MIN_L"), hi = value("KUNLUN_PP_W4_MAX_L");
    if (!lo.empty()) c.min_layer = std::atoi(lo.c_str());
    if (!hi.empty()) c.max_layer = std::atoi(hi.c_str());
    auto threshold = value("KUNLUN_PP_W4_MAX_NMSE");
    if (!threshold.empty()) c.max_nmse = std::strtod(threshold.c_str(), nullptr);
    return c;
}

const WeightConfig & default_weights() {
    static const WeightConfig config = WeightConfig::parse(process_option);
    return config;
}

static thread_local OptionReader option_reader = nullptr;
OptionScope::OptionScope(OptionReader read) : previous_(option_reader) { option_reader = read; }
OptionScope::~OptionScope() { option_reader = previous_; }
const char * execution_option(const char * name) {
    return option_reader ? option_reader(name) : process_option(name);
}

static thread_local const WeightConfig * active_weights = nullptr;
WeightScope::WeightScope(const WeightConfig & config) : previous_(active_weights), frozen_(config) {
    active_weights = &frozen_;
}
WeightScope::~WeightScope() { active_weights = previous_; }
const WeightConfig & current_weights() { return active_weights ? *active_weights : default_weights(); }

namespace xdnn = baidu::xpu::api;
namespace {
std::recursive_mutex mutex;
bool kv_tracking_any();bool kv_tracked_rows();void kv_copy_notice(void *,size_t);void kv_retire(int,void *,size_t);
std::atomic<size_t> allocated[2];
std::atomic<size_t> matmuls[2], peer_copies, peer_bytes;
thread_local int diagnostic_device=-1;
thread_local const char * diagnostic_name=nullptr;
thread_local int64_t diagnostic_shape[4]={};
void diagnostic_print() {
    std::fprintf(stderr,"Kunlun context: pd=%d tensor=%s shape=[%lld,%lld,%lld,%lld]\n",diagnostic_device,diagnostic_name?diagnostic_name:"<outside graph>",
        (long long)diagnostic_shape[0],(long long)diagnostic_shape[1],(long long)diagnostic_shape[2],(long long)diagnostic_shape[3]);
    std::fflush(stderr);
}
void library_anchor() {}
std::string kernel_directory() {
    if (!device_config().kernel_dir.empty()) return device_config().kernel_dir;
    Dl_info info{};
    require(dladdr(reinterpret_cast<void *>(&library_anchor), &info) != 0);
    char resolved[PATH_MAX];
    require(realpath(info.dli_fname, resolved) != nullptr);
    std::string path(resolved);
    return path.substr(0, path.find_last_of('/')) + "/kunlunk200/kernels";
}
}
std::recursive_mutex & runtime_mutex() { return mutex; }
void diagnostic_tensor(const char * name, const int64_t * dimensions) {
    diagnostic_name=name;for(int i=0;i<4;++i)diagnostic_shape[i]=dimensions?dimensions[i]:0;
}

void check(int rc) {
    if (rc) { diagnostic_print(); std::fprintf(stderr, "Kunlun runtime error %d\n", rc); std::fflush(stderr); std::abort(); }
}
void require(bool ok) {
    if (!ok) { diagnostic_print(); std::fprintf(stderr, "Kunlun invalid argument or unavailable resource\n"); std::fflush(stderr); std::abort(); }
}
static inline void check_at(int status,const char *file,int line,const char *api) {
    if(status){std::fprintf(stderr,"Kunlun failure: api=%s file=%s line=%d status=%d\n",api,file,line,status);check(status);}
}
#define check(...) check_at((__VA_ARGS__),__FILE__,__LINE__,#__VA_ARGS__)
int device_count(int * n) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return xpu_device_count(n);
}
void select(int id) { diagnostic_device=id; require(id >= 0 && id < 2); check(xpu_set_device(id)); }
int wait() { return xpu_wait(); }
int copy(void * dst, const void * src, size_t bytes, CopyKind kind) {
    require(kind == host_to_device || kind == device_to_host || kind == device_to_device);
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(kind!=device_to_host)kv_copy_notice(dst,bytes);
    auto direction = kind == host_to_device ? XPU_HOST_TO_DEVICE : kind == device_to_host ? XPU_DEVICE_TO_HOST : XPU_DEVICE_TO_DEVICE;
    return xpu_memcpy(dst, src, bytes, direction);
}
void * allocate(int id, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(id);
    void * ptr = nullptr;
    const size_t limit = device_config().hbm_limit;
    if (allocated[id] > limit || std::max<size_t>(bytes, 256) > limit - allocated[id]) return nullptr;
    if (xpu_malloc(&ptr, std::max<size_t>(bytes, 256)) != 0) return nullptr;
    allocated[id] += std::max<size_t>(bytes, 256);
    return ptr;
}
void release(int id, void * ptr, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (ptr) { select(id); kv_retire(id,ptr,std::max<size_t>(bytes,256)); check(xpu_free(ptr)); allocated[id] -= std::max<size_t>(bytes, 256); }
}
size_t allocated_bytes(int id) { require(id >= 0 && id < 2); return allocated[id].load(); }
void peer(int dst, void * dp, int src, const void * sp, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(src); check(xpu_wait()); select(dst);
    kv_max_invalidate(dst,dp,bytes);
    check(xpu_memcpy_peer(dst, dp, src, const_cast<void *>(sp), bytes));
    check(xpu_wait()); ++peer_copies; peer_bytes += bytes;
}
void peer_completed(int dst,void * dp,int src,const void * sp,size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(dst);kv_max_invalidate(dst,dp,bytes);
    check(xpu_memcpy_peer(dst,dp,src,const_cast<void *>(sp),bytes));
    check(xpu_wait());++peer_copies;peer_bytes+=bytes;
}
bool tp_wo_sum_sync_available() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    uint32_t rmajor=0,rminor=0,dmajor=0,dminor=0;
    uint64_t models[2]{};
    return xpu_get_runtime_version(&rmajor,&rminor)==0 && rmajor==4 && rminor==33 &&
        xpu_get_driver_version(&dmajor,&dminor)==0 && dmajor==4 && dminor==33 &&
        xpu_device_get_attr(&models[0],XPUATTR_MODEL,0)==0 && models[0]==K200 &&
        xpu_device_get_attr(&models[1],XPUATTR_MODEL,1)==0 && models[1]==K200;
}
void tp_wo_sum_sync_peer(int dst,void * dp,int src,const void * sp,size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(dst);
    kv_max_invalidate(dst,dp,bytes);
    // XRE 4.33 on KL1 reports success after the P2P transfer has completed.
    check(xpu_memcpy_peer(dst,dp,src,sp,bytes));
    ++peer_copies;
    peer_bytes+=bytes;
}
Buffer::Buffer(int id, size_t bytes): device_(id), bytes_(bytes), ptr_(allocate(id, bytes)) { if (!ptr_) throw std::runtime_error("Kunlun insufficient HBM"); }
Buffer::~Buffer() { release(device_, ptr_, bytes_); }
size_t aligned(size_t n) { require(n <= SIZE_MAX - 255); return (n + 255) & ~size_t(255); }
size_t packed_i8_size(int k, int n) { require(k > 0 && n >= 0); return aligned((size_t)k*n) + aligned((size_t)n*4) + 256; }
float * packed_i8_scales(void * p, int k, int n) { return (float *)((char *)p + aligned((size_t)k*n)); }
float * packed_i8_maxima(void * p, int k, int n) { return (float *)((char *)packed_i8_scales(p,k,n) + aligned((size_t)n*4)); }
void upload_i8_rows(int id, void * weights, int k, int n, int first, int count, const float * input) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(weights && input && k > 0 && n > 0 && first >= 0 && count >= 0 && first <= n && count <= n-first);
    std::vector<int8_t> quant((size_t)count*k);
    std::vector<float> scales(count);
    for (int r = 0; r < count; ++r) {
        float maximum = 0;
        for (int j=0;j<k;++j) { float v=input[(size_t)r*k+j]; require(std::isfinite(v)); maximum=std::max(maximum,std::abs(v)); }
        scales[r]=maximum > 0 ? maximum/127 : 1;
        float inv=maximum > 0 ? 127/maximum : 0;
        for (int j=0;j<k;++j) {
            float value=input[(size_t)r*k+j]*inv;
            quant[(size_t)r*k+j]=(int8_t)std::max(-127,std::min(127,(int)(value+(value >= 0 ? .5f : -.5f))));
        }
    }
    float maximum[6]={127,127,127,127,127,127};
    select(id);
    check(xpu_memcpy((char *)weights+(size_t)first*k,quant.data(),quant.size(),XPU_HOST_TO_DEVICE));
    check(xpu_memcpy(packed_i8_scales(weights,k,n)+first,scales.data(),scales.size()*4,XPU_HOST_TO_DEVICE));
    check(xpu_memcpy(packed_i8_maxima(weights,k,n),maximum,sizeof(maximum),XPU_HOST_TO_DEVICE));
    check(xpu_wait());
}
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
void load_kernel(Kernel::Impl & k, const char * name, int id, bool sd = false) {
    if (k.fn) return;
    select(id); k.id = id;
    std::string path = kernel_directory() + "/" + name;
    std::ifstream bin(path + ".bin", std::ios::binary), entry(path + ".entry");
    std::vector<char> bytes((std::istreambuf_iterator<char>(bin)), std::istreambuf_iterator<char>());
    std::getline(entry, k.symbol);
    require(!bytes.empty() && !k.symbol.empty());
    // Keep the final return away from the instruction fetch boundary.
    bytes.resize(((bytes.size() + 255) & ~size_t(255)) + 256, 0);
    require(bytes.size() <= 16384);
    check(xpu_malloc(&k.code, bytes.size()));
    check(xpu_memcpy(k.code, bytes.data(), bytes.size(), XPU_HOST_TO_DEVICE)); check(xpu_wait());
    if (sd) check(xpu_create_sd_func(&k.fn, (uint64_t)(uintptr_t)k.code, bytes.size(), 0, 0, 0, k.symbol.c_str(), true));
    else check(xpu_create_cl_func(&k.fn, (uint64_t)(uintptr_t)k.code, bytes.size(), 0, 0, 0, k.symbol.c_str(), true));
}
void combine_mv(Kernel::Impl & parent, int id, void * y, const void * products,
                 const float * scales, int n, int batch) {
    auto & fn=*parent.combine;
    select(id);
    const void * maximum0=parent.input_max;
    const void * maximum1=(char *)parent.input_max+256;
    size_t offset=0;
    for (const void * arg : {(const void *)&y,(const void *)&products,(const void *)&scales,(const void *)&maximum0,(const void *)&maximum1}) {
        check(xpu_launch_argument_set(arg,8,offset)); offset+=8;
    }
    for (const int * arg : {&n,&batch}) { check(xpu_launch_argument_set(arg,4,offset)); offset+=4; }
    check(xpu_launch_config(4,8)); check(xpu_launch_async(fn.fn));
}

void launch_mv(Kernel::Impl & fn, int id, void * y, const void * w, const void * x, int k, int n, int batch, int type, const float * row_scales, const float * weight_max, int tile) {
    select(id); fn.id = id;
    if (type == 3) {
        const char * mode=execution_option("KUNLUN_GEMV");
        bool packed=(!mode || std::strcmp(mode,"auto") == 0) ? batch <= 8 : std::strcmp(mode,"fused") == 0;
        bool fused=packed && n <= INT_MAX/8/batch;
        if (fused) {
            if (!fn.combine) fn.combine=new Kernel::Impl{};
            load_kernel(*fn.combine,"kunlun-combine",id);
        }
        if (!fn.vendor) { fn.vendor=xdnn::create_context(); require(fn.vendor); fn.vendor->set_ncluster(4); }
        {
            size_t count = (size_t)k*batch, stride = aligned(count), qs = 2*stride, ys = (size_t)n*batch*4;
            size_t cs=fused ? 2*ys : ys, correction_offset=fused ? count : stride;
            if (fn.quant_size < qs) { release(id,fn.quant,fn.quant_size); fn.quant=allocate(id,qs); fn.quant_size=qs; }
            if (fn.correction_size < cs) { release(id,fn.correction,fn.correction_size); fn.correction=allocate(id,cs); fn.correction_size=cs; }
            if (!fn.input_max) {
                fn.input_max=allocate(id,1024); require(fn.input_max);
                float raw[6]={127,127,127,127,127,127};
                check(xpu_memcpy((char *)fn.input_max+512,raw,sizeof(raw),XPU_HOST_TO_DEVICE)); check(xpu_wait());
            }
            require(fn.quant && fn.correction && fn.input_max);
            std::vector<float> input(count), residual(count);
            std::vector<int8_t> quant(qs);
            check(xpu_memcpy(input.data(),x,count*4,XPU_DEVICE_TO_HOST)); check(xpu_wait());
            float max0=0,max1=0;
            for (float value : input) { require(std::isfinite(value)); max0=std::max(max0,std::abs(value)); }
            if (max0 == 0) max0=1;
            for (size_t j=0;j<count;++j) {
                float value=input[j]*(127/max0);
                quant[j]=(int8_t)std::max(-127,std::min(127,(int)(value+(value >= 0 ? .5f : -.5f))));
                residual[j]=input[j]-quant[j]*(max0/127);
                max1=std::max(max1,std::abs(residual[j]));
            }
            if (max1 == 0) max1=1;
            for (size_t j=0;j<count;++j) {
                float value=residual[j]*(127/max1);
                quant[correction_offset+j]=(int8_t)std::max(-127,std::min(127,(int)(value+(value >= 0 ? .5f : -.5f))));
            }
            float m0[6],m1[6]; std::fill_n(m0,6,max0); std::fill_n(m1,6,max1);
            check(xpu_memcpy(fn.quant,quant.data(),qs,XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(fn.input_max,m0,sizeof(m0),XPU_HOST_TO_DEVICE));
            check(xpu_memcpy((char *)fn.input_max+256,m1,sizeof(m1),XPU_HOST_TO_DEVICE)); check(xpu_wait());
            if (fused) {
                check(xdnn::fc<int8_t,int8_t,float,int8_t>(fn.vendor,(const int8_t *)fn.quant,(const int8_t *)w,(float *)fn.correction,2*batch,n,k,false,true,(const float *)((char *)fn.input_max+512),weight_max,nullptr));
                combine_mv(fn,id,y,fn.correction,row_scales,n,batch);
            } else {
            check(xdnn::fc<int8_t,int8_t,float,int8_t>(fn.vendor,(const int8_t *)fn.quant,(const int8_t *)w,(float *)y,batch,n,k,false,true,(const float *)fn.input_max,weight_max,nullptr));
            check(xdnn::fc<int8_t,int8_t,float,int8_t>(fn.vendor,(const int8_t *)fn.quant+stride,(const int8_t *)w,(float *)fn.correction,batch,n,k,false,true,(const float *)((char *)fn.input_max+256),weight_max,nullptr));
            check(xdnn::add<float>(fn.vendor,(const float *)y,(const float *)fn.correction,(float *)y,n*batch));
            }
        }
        if (!fused) check(xdnn::broadcast_mul<float>(fn.vendor,(const float *)y,row_scales,(float *)y,{batch,n},{1,n}));
        ++matmuls[id]; return;
    }
    load_kernel(fn, "kunlun-matvec", id);
    size_t offset = 0;
    for (const void * arg : { (const void *)&y, (const void *)&w, (const void *)&x }) { check(xpu_launch_argument_set(arg, 8, offset)); offset += 8; }
    for (const int * arg : { &k, &n, &batch, &type, &tile }) { check(xpu_launch_argument_set(arg, 4, offset)); offset += 4; }
    check(xpu_launch_config(4, 8)); check(xpu_launch_async(fn.fn)); ++matmuls[id];
}

Kernel::Kernel(): impl_(new Impl{}) {}
Kernel::~Kernel() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (auto * state : {impl_->elementwise,impl_->tp_sum,impl_->tp_wo_sum,impl_->broadcast,impl_->swiglu,impl_->attention_pack_a,impl_->attention_pack_b,impl_->attention_range,impl_->attention_range_dma,impl_->attention_sd,impl_->attention_sm_fast,impl_->attention_sm_typed,impl_->attention_mm,impl_->attention_sm,impl_->attention_cp,impl_->attention_phase,impl_->attention_rope,impl_->get_rows,impl_->get_rows_f32,impl_->copy_rows,impl_->row_join,impl_->set_rows,impl_->flash_set_rows,impl_->rms_partial,impl_->rms_output,impl_->combine,impl_}) {
        if (!state) continue;
        auto & p=*state;
        if (p.id >= 0) {
            select(p.id); check(xpu_wait());
            if (p.vendor) xdnn::destroy_context(p.vendor);
            release(p.id,p.quant,p.quant_size);
            release(p.id,p.correction,p.correction_size);
            release(p.id,p.input_max,1024);
            release(p.id,p.alias_input,p.alias_input_size);
            release(p.id,p.scratch,p.scratch_size);
            if (p.code) check(xpu_free(p.code));
        }
        delete state;
    }
}
void matmul(Kernel & kernel, int id, void * y, const void * w, const void * x,
            int k, int n, int batch, WeightType type, const float * scales, const float * maximum, int tile) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(type == WeightType::f32 || type == WeightType::f16 || type == WeightType::q4_0 || type == WeightType::rowwise_i8);
    require(k > 0 && k <= 16384 && k%32 == 0 && n > 0 && batch > 0 && n <= INT_MAX/batch && k <= INT_MAX/batch);
    require((size_t)n*batch <= INT_MAX/4 && (size_t)k*batch <= INT_MAX/4);
    size_t row_bytes=type == WeightType::f32 ? (size_t)k*4 : type == WeightType::f16 ? (size_t)k*2 : type == WeightType::q4_0 ? (size_t)k/32*18 : (size_t)k;
    require(y && w && x && (size_t)n <= INT_MAX/row_bytes && (tile == 1 || tile == 16));
    require(kernel.impl_->id == -1 || kernel.impl_->id == id);
    require(type != WeightType::rowwise_i8 || (scales && maximum));
    launch_mv(*kernel.impl_,id,y,w,x,k,n,batch,(int)type,scales,maximum,tile);
}
int rms_norm_impl(Kernel &, int, void *, const void *, int, int, float, bool, ElementwiseSubmitOptions);

namespace {
bool ew_exact_or_disjoint(const void * y, size_t y_bytes, const void * x, size_t x_bytes) {
    const uintptr_t dst = (uintptr_t)y, src = (uintptr_t)x;
    if (dst == src) return y_bytes == x_bytes;
    return dst < src ? y_bytes <= src - dst : x_bytes <= dst - src;
}
}

int elementwise_impl(Kernel & kernel, int id, void * y, const void * a, const void * b,
                     int n, int width, int bn, ElementwiseOp operation, float parameter, bool defer, ElementwiseSubmitOptions options) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    int op=(int)operation;
    require(y && a && b && n > 0 && n <= INT_MAX/4 && width > 0 && width <= 16384 && n%width == 0);
    require(op >= 0 && op <= 5 && (bn == n || bn == width));
    if (op == 3 || op == 5) require(std::isfinite(parameter) && parameter > 0);
    require(kernel.impl_->id == -1 || kernel.impl_->id == id);
    kernel.impl_->id=id;
    const char * rms_mode=execution_option("KUNLUN_RMS_NORM");
    if (op == 3 && width >= 256 && width <= 16384 && width%32 == 0 && n%width == 0 && n/width <= 32 && std::isfinite(parameter) && parameter > 0 &&
        !(rms_mode && std::strcmp(rms_mode,"legacy") == 0) &&
        ((width >= 512 && n/width <= 16) || (rms_mode && std::strcmp(rms_mode,"parallel") == 0))) {
        return rms_norm_impl(kernel,id,y,a,width,n/width,parameter,defer,options);
    }
    const char * broadcast_mode=execution_option("KUNLUN_BROADCAST_VECTOR");
    bool vector_broadcast=(op == 0 || op == 1) && bn != n && bn%256 == 0 && (!broadcast_mode || std::strcmp(broadcast_mode,"1") == 0);
    auto * & program=vector_broadcast ? kernel.impl_->broadcast : kernel.impl_->elementwise;
    if (!program) program=new Kernel::Impl{};
    auto & fn=*program;
    select(id); load_kernel(fn,vector_broadcast ? "kunlun-elementwise-broadcast" : "kunlun-elementwise",id);
    // Each core reads both operands of its tile before writing that same tile.
    const size_t bytes_a = (size_t)n*sizeof(float), bytes_b = (size_t)bn*sizeof(float);
    const bool direct = (operation == ElementwiseOp::add || operation == ElementwiseOp::multiply || operation == ElementwiseOp::scale || operation == ElementwiseOp::silu) &&
        ((uintptr_t)y | (uintptr_t)a | (uintptr_t)b) % 64 == 0 &&
        ew_exact_or_disjoint(y,bytes_a,a,bytes_a) && (bn == n ? ew_exact_or_disjoint(y,bytes_a,b,bytes_b) : (y != b && ew_exact_or_disjoint(y,bytes_a,b,bytes_b)));
    if (!direct && (y == a || y == b)) {
        size_t bytes=(size_t)(y == a ? n : bn)*4;
        if (fn.alias_input_size < bytes) {
            release(id,fn.alias_input,fn.alias_input_size);
            fn.alias_input=allocate(id,bytes); fn.alias_input_size=bytes;
        }
        require(fn.alias_input);
        const char * mode=execution_option("KUNLUN_ALIAS_COPY");
        if (mode && std::string(mode) == "legacy") {
            check(xpu_memcpy(fn.alias_input,y,bytes,XPU_DEVICE_TO_DEVICE));
        } else {
            copy_rows(kernel,id,fn.alias_input,y,bytes/4,1,bytes/4,0);
        }
        check(xpu_wait());
        if (b == y) b=fn.alias_input;
        if (a == y) a=fn.alias_input;
    }
    size_t offset=0;
    for (const void * arg : {(const void *)&y,(const void *)&a,(const void *)&b}) { check(xpu_launch_argument_set(arg,8,offset)); offset+=8; }
    for (const int * arg : {&n,&width,&bn,&op}) { check(xpu_launch_argument_set(arg,4,offset)); offset+=4; }
    check(xpu_launch_argument_set(&parameter,4,offset));
    check(xpu_launch_config(4,16));
    const int status = xpu_launch_async(fn.fn);
    if (!defer) { check(status); check(xpu_wait()); }
    return status;
}

void elementwise(Kernel & kernel, int id, void * y, const void * a, const void * b,
                 int n, int width, int bn, ElementwiseOp operation, float parameter) {
    elementwise_impl(kernel,id,y,a,b,n,width,bn,operation,parameter,false,{});
}

int elementwise_submit(Kernel & kernel, int id, void * y, const void * a, const void * b,
                       int n, int width, int bn, ElementwiseOp operation, float parameter) {
    return elementwise_impl(kernel,id,y,a,b,n,width,bn,operation,parameter,true,{});
}

int elementwise_submit_ex(Kernel & kernel, int id, void * y, const void * a, const void * b,
                          int n, int width, int bn, ElementwiseOp operation, float parameter,
                          ElementwiseSubmitOptions options) {
    if (y != a && !ew_exact_or_disjoint(y,(size_t)n*sizeof(float),a,(size_t)n*sizeof(float))) return -1;
    if (y != b && !ew_exact_or_disjoint(y,(size_t)n*sizeof(float),b,(size_t)bn*sizeof(float))) return -1;
    return elementwise_impl(kernel,id,y,a,b,n,width,bn,operation,parameter,true,options);
}

void tp_sum_inplace(Kernel & kernel, int id, void * dst, const void * peer_partial, int n, int width) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    const uintptr_t a=(uintptr_t)dst,b=(uintptr_t)peer_partial;
    const size_t bytes=(size_t)n*sizeof(float);
    require(dst && peer_partial && width==4096 && n==4096 &&
            a%64==0 && b%64==0 && a!=b && bytes<=(a<b?b-a:a-b));
    require(kernel.impl_->id == -1 || kernel.impl_->id == id);
    kernel.impl_->id=id;
    auto * & program=kernel.impl_->tp_sum;
    if (!program) program=new Kernel::Impl{};
    select(id);
    load_kernel(*program,"kunlun-tp-sum-inplace",id);
    check(xpu_launch_argument_set(&dst,sizeof(dst),0));
    check(xpu_launch_argument_set(&peer_partial,sizeof(peer_partial),sizeof(dst)));
    check(xpu_launch_argument_set(&n,sizeof(n),sizeof(dst)+sizeof(peer_partial)));
    check(xpu_launch_config(4,8));
    check(xpu_launch_async(program->fn));
    check(xpu_wait());
}

int tp_wo_sum_submit(Kernel & kernel, void * dst, const void * peer_partial) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    const uintptr_t a = (uintptr_t)dst, b = (uintptr_t)peer_partial;
    constexpr size_t bytes = 4096*sizeof(float);
    if (!a || !b || ((a | b) & 63) || bytes > (a < b ? b-a : a-b) ||
        (kernel.impl_->id != -1 && kernel.impl_->id != 0)) {
        return -XPUERR_INVALID_PARAM;
    }
    kernel.impl_->id = 0;
    auto * & program = kernel.impl_->tp_wo_sum;
    if (!program) program = new Kernel::Impl{};
    select(0);
    load_kernel(*program, "kunlun-tp-wo-sum", 0);
    const void * const args[] = {dst, peer_partial};
    if (const int rc = xpu_launch_argument_set(args, sizeof(args), 0)) {
        return rc;
    }
    if (const int rc = xpu_launch_config(4, 16)) {
        return rc;
    }
    return xpu_launch_async(program->fn);
}

const char * swiglu_reason(const SwiGLULayout &p) {
    if(p.type!=InputType::f32 && p.type!=InputType::f16)return "type";
    int bytes=p.type==InputType::f32?4:2;
    if(p.width<=0 || p.width>65536 || p.rows<=0 || p.rows>INT_MAX/p.width/bytes)return "shape";
    for(int stride:{p.gate_stride,p.up_stride,p.output_stride}) {
        if(stride<p.width*bytes || stride%bytes)return "stride";
        if((size_t)(p.rows-1)*stride+(size_t)p.width*bytes>INT_MAX)return "byte extent";
    }
    return "";
}
bool swiglu(Kernel &kernel,int id,void *y,size_t y_bytes,const void *gate,size_t gate_bytes,
            const void *up,size_t up_bytes,const SwiGLULayout &p) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(*swiglu_reason(p) || id<0 || id>1 || !y || !gate || !up)return false;
    const int type=p.type==InputType::f32?0:1,bytes=type==0?4:2;
    uintptr_t yp=(uintptr_t)y,gp=(uintptr_t)gate,uptr=(uintptr_t)up;
    size_t ys=(size_t)(p.rows-1)*p.output_stride+(size_t)p.width*bytes;
    size_t gs=(size_t)(p.rows-1)*p.gate_stride+(size_t)p.width*bytes;
    size_t us=(size_t)(p.rows-1)*p.up_stride+(size_t)p.width*bytes;
    if(ys>y_bytes || gs>gate_bytes || us>up_bytes || yp%bytes || gp%bytes || uptr%bytes)return false;
    if(yp+ys<yp || gp+gs<gp || uptr+us<uptr)return false;
    bool ga=yp==gp && p.output_stride==p.gate_stride;
    bool ua=yp==uptr && p.output_stride==p.up_stride;
    // Packed gate/up rows can have overlapping spans but disjoint elements.
    auto row_disjoint=[&](uintptr_t input,int stride) {
        size_t delta=yp>input?yp-input:input-yp;
        return (ga||ua) && stride==p.output_stride && delta>=(size_t)p.width*bytes &&
            delta<=(size_t)stride-(size_t)p.width*bytes;
    };
    if((!ga && yp<gp+gs && gp<yp+ys && !row_disjoint(gp,p.gate_stride)) ||
       (!ua && yp<uptr+us && uptr<yp+ys && !row_disjoint(uptr,p.up_stride)))return false;
    if(kernel.impl_->id!=-1 && kernel.impl_->id!=id)return false;
    kernel.impl_->id=id;
    const bool xdnn_sg_ok = (p.type == InputType::f32) &&
        p.gate_stride == p.up_stride && (p.gate_stride % 4 == 0) &&
        p.gate_stride >= p.width * 4 && p.output_stride == p.width * 4 &&
        (!execution_option("KUNLUN_XDNN_SWIGLU") || std::strcmp(execution_option("KUNLUN_XDNN_SWIGLU"), "0") != 0);
    if (xdnn_sg_ok) {
        if ((p.gate_stride == p.width * 4 || p.rows == 1) && !ua && (yp >= uptr + us || uptr >= yp + ys)) {
            select(id);
            if (!kernel.impl_->vendor) {
                kernel.impl_->vendor = xdnn::create_context();
                require(kernel.impl_->vendor);
                kernel.impl_->vendor->set_ncluster(4);
            }
            int total = p.width * p.rows;
            check(xdnn::swish<float>(kernel.impl_->vendor, (const float *)gate, (float *)y, total));
            check(xdnn::mul<float>(kernel.impl_->vendor, (const float *)y, (const float *)up, (float *)y, total));
            if (!kernel.impl_->submit_glu) check(xpu_wait());
            return true;
        }
        if (p.gate_stride > p.width * 4) {
            select(id);
            if (!kernel.impl_->vendor) {
                kernel.impl_->vendor = xdnn::create_context();
                require(kernel.impl_->vendor);
                kernel.impl_->vendor->set_ncluster(4);
            }
            const int stride_elems = p.gate_stride / 4;
            // Use the full tile only when both inputs contain its padding.
            // XDNN slice still needs a rectangular private scratch buffer.
            const size_t rectangle = (size_t)p.rows * p.gate_stride;
            const size_t input_span = gate_bytes >= rectangle && up_bytes >= rectangle ? rectangle : gs;
            const int total = (int)(input_span / sizeof(float));
            const size_t need = aligned(rectangle);
            if (kernel.impl_->scratch_size < need) {
                release(id, kernel.impl_->scratch, kernel.impl_->scratch_size);
                kernel.impl_->scratch = allocate(id, need);
                kernel.impl_->scratch_size = need;
                require(kernel.impl_->scratch);
            }
            float * tmp = (float *)kernel.impl_->scratch;
            check(xdnn::swish<float>(kernel.impl_->vendor, (const float *)gate, tmp, total));
            check(xdnn::mul<float>(kernel.impl_->vendor, tmp, (const float *)up, tmp, total));
            check(xdnn::slice<float>(kernel.impl_->vendor, tmp, (float *)y, {p.rows, stride_elems}, {0, 0}, {p.rows, p.width}));
            if (!kernel.impl_->submit_glu) check(xpu_wait());
            return true;
        }
    }
    if(!kernel.impl_->swiglu)kernel.impl_->swiglu=new Kernel::Impl{};
    auto &fn=*kernel.impl_->swiglu;select(id);load_kernel(fn,"kunlun-swiglu",id);
    const int tile=256;
    size_t offset=0;
    for(const void *arg:{(const void*)&y,(const void*)&gate,(const void*)&up}) {
        check(xpu_launch_argument_set(arg,8,offset));offset+=8;
    }
    for(const int *arg:{&p.width,&p.rows,&p.gate_stride,&p.up_stride,&p.output_stride,&type,&tile}) {
        check(xpu_launch_argument_set(arg,4,offset));offset+=4;
    }
    check(xpu_launch_config(4,16));check(xpu_launch_async(fn.fn));
    if(!kernel.impl_->submit_glu)check(xpu_wait());return true;
}
bool swiglu_submit(Kernel & kernel,int id,void * y,size_t y_bytes,const void * gate,size_t gate_bytes,
                   const void * up,size_t up_bytes,const SwiGLULayout & p) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    kernel.impl_->submit_glu=true;bool ok=swiglu(kernel,id,y,y_bytes,gate,gate_bytes,up,up_bytes,p);kernel.impl_->submit_glu=false;return ok;
}
void copy_rows(Kernel & kernel, int id, void * dst, const void * src,
               int width, int rows, int stride, int column) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(dst && src && dst != src && width > 0 && rows > 0 && stride >= width);
    require(column >= 0 && column <= stride-width && rows <= INT_MAX/4/stride);
    uintptr_t d=(uintptr_t)dst, s=(uintptr_t)src;
    size_t db=((size_t)(rows-1)*stride+column+width)*4, sb=(size_t)rows*width*4;
    require(d+db >= d && s+sb >= s && (d+db <= s || s+sb <= d));
    require(kernel.impl_->id == -1 || kernel.impl_->id == id);
    kernel.impl_->id=id;
    if (!kernel.impl_->copy_rows) kernel.impl_->copy_rows=new Kernel::Impl{};
    auto & fn=*kernel.impl_->copy_rows;
    select(id); load_kernel(fn,"kunlun-copy-rows",id);
    size_t offset=0;
    for (const void * arg : {(const void *)&dst,(const void *)&src}) {
        check(xpu_launch_argument_set(arg,8,offset)); offset+=8;
    }
    for (const int * arg : {&width,&rows,&stride,&column}) {
        check(xpu_launch_argument_set(arg,4,offset)); offset+=4;
    }
    check(xpu_launch_config(4,8)); check(xpu_launch_async(fn.fn));
}
struct KVRowsPending {
    void * status = nullptr;
    size_t status_bytes = sizeof(int);
    int launch_error = 0;
    std::function<void(bool)> commit;
    bool wait_only = false;
};

bool set_rows_f16_impl(Kernel & kernel, int id, void * dst, size_t dst_bytes,
                       const void * src, size_t src_bytes, const void * indices, size_t index_bytes,
                       const SetRowsLayout & p, KVRowsPending * pending) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(!kv_tracked_rows())kv_max_invalidate(id,dst,dst_bytes);
    require(dst && src && indices && dst != src && p.width > 0 && p.rows > 0 && p.dim2 > 0 && p.dim3 > 0);
    require(p.destination_rows > 0 && (p.source_bytes == 2 || p.source_bytes == 4) && (p.index_bytes == 4 || p.index_bytes == 8));
    require(p.index_extent[0] > 0 && p.index_extent[1] > 0 && p.dim2%p.index_extent[0] == 0 && p.dim3%p.index_extent[1] == 0);
    for (int stride : p.source_stride) require(stride > 0);
    for (int stride : p.destination_stride) require(stride > 0);
    for (int stride : p.index_stride) require(stride > 0);
    size_t ss=(size_t)(p.width-1)*p.source_stride[0]+(size_t)(p.rows-1)*p.source_stride[1]+(size_t)(p.dim2-1)*p.source_stride[2]+(size_t)(p.dim3-1)*p.source_stride[3]+p.source_bytes;
    size_t ds=(size_t)p.width*2+(size_t)(p.destination_rows-1)*p.destination_stride[0]+(size_t)(p.dim2-1)*p.destination_stride[1]+(size_t)(p.dim3-1)*p.destination_stride[2];
    size_t is=(size_t)(p.rows-1)*p.index_stride[0]+(size_t)(p.index_extent[0]-1)*p.index_stride[1]+(size_t)(p.index_extent[1]-1)*p.index_stride[2]+p.index_bytes;
    require(ss <= src_bytes && ds <= dst_bytes && is <= index_bytes && ss <= INT_MAX && ds <= INT_MAX && is <= INT_MAX);
    for (int stride : p.source_stride) require(stride%p.source_bytes == 0);
    for (int stride : p.index_stride) require(stride%p.index_bytes == 0);
    for (int stride : p.destination_stride) require(stride%2 == 0);
    size_t row_span=(size_t)(p.destination_rows-1)*p.destination_stride[0]+(size_t)p.width*2;
    size_t head_span=(size_t)(p.dim2-1)*p.destination_stride[1]+row_span;
    require((size_t)p.destination_stride[0] >= (size_t)p.width*2);
    require(p.dim2 == 1 || (size_t)p.destination_stride[1] >= row_span);
    require(p.dim3 == 1 || (size_t)p.destination_stride[2] >= head_span);
    uintptr_t da=(uintptr_t)dst,sa=(uintptr_t)src,ia=(uintptr_t)indices;
    require(da%2 == 0 && sa%p.source_bytes == 0 && ia%p.index_bytes == 0);
    require(da+ds >= da && sa+ss >= sa && ia+is >= ia);
    require((da+ds <= sa || sa+ss <= da) && (da+ds <= ia || ia+is <= da));
    if (p.cache_features) {
        require(p.width == 1 && p.dim2 == 1 && p.dim3 == 1 && p.cache_features > 0 && p.cache_features%8 == 0);
        require(p.cache_tokens > 0 && p.cache_tokens <= p.cache_stride && p.cache_stride > 0);
        require((int64_t)p.cache_features*p.cache_tokens == p.rows && (int64_t)p.cache_features*p.cache_stride == p.destination_rows);
        require(p.source_stride[1] == p.source_bytes && p.index_stride[0] == p.index_bytes && p.destination_stride[0] == 2);
    } else require(p.cache_tokens == 0 && p.cache_stride == 0);
    require(kernel.impl_->id == -1 || kernel.impl_->id == id); kernel.impl_->id=id;
    const char *flash_kv=execution_option("KUNLUN_FLASH_KV");
    bool parallel=(!flash_kv||!std::strcmp(flash_kv,"1"))&&p.width>1&&p.rows>1&&p.rows<=256&&p.dim2==1&&p.dim3==1&&p.index_extent[0]==1&&p.index_extent[1]==1&&p.index_stride[0]==p.index_bytes&&!p.cache_features;
    auto &slot=parallel?kernel.impl_->flash_set_rows:kernel.impl_->set_rows;
    if(!slot)slot=new Kernel::Impl{};
    auto & fn=*slot;
    select(id);load_kernel(fn,parallel?"kunlun-flash-set-rows":"kunlun-set-rows",id);
    if (!fn.scratch) { fn.scratch=allocate(id,512); fn.scratch_size=512; }
    require(fn.scratch);
    static_assert(sizeof(SetRowsLayout)==22*4,"SetRowsLayout layout");
    int config[128]={}; std::memcpy(config,&p,sizeof(p));
    check(xpu_memcpy(fn.scratch,config,sizeof(config),XPU_HOST_TO_DEVICE)); check(xpu_wait());
    void * descriptor=fn.scratch;
    void * status=(char *)fn.scratch+256;
    size_t offset=0;
    for (const void * arg : {(const void *)&dst,(const void *)&src,(const void *)&indices,(const void *)&descriptor,(const void *)&status}) {
        check(xpu_launch_argument_set(arg,8,offset)); offset+=8;
    }
    check(xpu_launch_config(4,8));
    const int launch_error=xpu_launch_async(fn.fn);
    if (pending) {
        pending->status=status;
        pending->launch_error=launch_error;
        return true;
    }
    check(launch_error); check(xpu_wait());
    int invalid=0;
    check(xpu_memcpy(&invalid,status,4,XPU_DEVICE_TO_HOST)); check(xpu_wait());
    return invalid == 0;
}

bool set_rows_f16(Kernel & kernel, int id, void * dst, size_t dst_bytes,
                  const void * src, size_t src_bytes, const void * indices, size_t index_bytes,
                  const SetRowsLayout & p) {
    return set_rows_f16_impl(kernel,id,dst,dst_bytes,src,src_bytes,indices,index_bytes,p,nullptr);
}

int rms_norm_impl(Kernel & kernel, int id, void * y, const void * input, int width, int rows, float epsilon, bool defer, ElementwiseSubmitOptions options) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(y && input && width >= 256 && width <= 16384 && width%32 == 0 && rows > 0 && rows <= 32);
    require(std::isfinite(epsilon) && epsilon > 0);
    require(kernel.impl_->id == -1 || kernel.impl_->id == id); kernel.impl_->id=id;
    if (!kernel.impl_->rms_partial) kernel.impl_->rms_partial=new Kernel::Impl{};
    if (!kernel.impl_->rms_output) kernel.impl_->rms_output=new Kernel::Impl{};
    auto & first=*kernel.impl_->rms_partial; auto & second=*kernel.impl_->rms_output;
    select(id); load_kernel(first,"kunlun-rms-partial",id); load_kernel(second,"kunlun-rms-output",id);
    size_t bytes=(size_t)width*rows*4, ps=(size_t)rows*64*4;
    if (first.scratch_size < ps) { release(id,first.scratch,first.scratch_size); first.scratch=allocate(id,ps); first.scratch_size=ps; }
    require(first.scratch);
    const bool ordered = options.ordered_rms && width == 4096 && rows == 1 &&
        ((uintptr_t)y | (uintptr_t)input) % 64 == 0;
    const void * x=input;
    if (y == input && !(ordered && options.exact_alias)) {
        if (first.alias_input_size < bytes) { release(id,first.alias_input,first.alias_input_size); first.alias_input=allocate(id,bytes); first.alias_input_size=bytes; }
        require(first.alias_input);
        copy_rows(kernel,id,first.alias_input,input,width*rows,1,width*rows,0); check(xpu_wait()); x=first.alias_input;
    }
    void * partials=first.scratch;
    size_t offset=0;
    for (const void * arg : {(const void *)&x,(const void *)&partials}) { check(xpu_launch_argument_set(arg,8,offset)); offset+=8; }
    for (const int * arg : {&width,&rows}) { check(xpu_launch_argument_set(arg,4,offset)); offset+=4; }
    check(xpu_launch_config(4,16));
    int status = xpu_launch_async(first.fn);
    // Both stages use the same ordered CL stream. Keep the final drain.
    if (!status && !ordered) status = xpu_wait();
    if (defer && status) return status;
    check(status);
    offset=0;
    for (const void * arg : {(const void *)&y,(const void *)&x,(const void *)&partials}) { check(xpu_launch_argument_set(arg,8,offset)); offset+=8; }
    for (const int * arg : {&width,&rows}) { check(xpu_launch_argument_set(arg,4,offset)); offset+=4; }
    check(xpu_launch_argument_set(&epsilon,4,offset));
    check(xpu_launch_config(4,16));
    status = xpu_launch_async(second.fn);
    if (!defer) { check(status); check(xpu_wait()); }
    return status;
}

void rms_norm(Kernel & kernel, int id, void * y, const void * input, int width, int rows, float epsilon) {
    rms_norm_impl(kernel,id,y,input,width,rows,epsilon,false,{});
}

namespace {
size_t l3_used[2] = {};
bool reserve_l3(int id, void ** ptr, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (bytes > device_config().l3_limit - l3_used[id]) return false;
    int status = xpu_malloc(ptr, bytes, XPU_MEM_L3);
    if (status) {
        *ptr = nullptr;
        if (status != XPUERR_NOMEM && status != -XPUERR_NOMEM &&
            status != XPUERR_NOSUPPORT && status != -XPUERR_NOSUPPORT) check(status);
        return false;
    }
    l3_used[id] += bytes;
    return true;
}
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
std::weak_ptr<NativeL3> native_l3[2];
struct NativeArgument { const void * value; size_t size; };
template<class T> NativeArgument native_arg(const T & value) { return {&value,sizeof(T)}; }
int native_launch_status(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores) {
    size_t offset=0;
    for (auto arg : args) { check(xpu_launch_argument_set(arg.value,arg.size,offset)); offset+=arg.size; }
    check(xpu_launch_config(4,cores)); return xpu_launch_async(program.fn);
}
void native_launch(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores) {
    check(native_launch_status(program,args,cores));
}
void native_launch_stream(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores, XPUStream stream, const void *timeline=nullptr, int slot=0) {
    size_t offset=0;
    for (auto arg : args) { check(xpu_launch_argument_set(arg.value,arg.size,offset)); offset+=arg.size; }
    if(timeline){check(xpu_launch_argument_set(&timeline,8,offset));offset+=8;check(xpu_launch_argument_set(&slot,4,offset));}
    check(xpu_launch_config(4,cores,stream)); check(xpu_launch_async(program.fn));
}
void native_reserve(std::unique_ptr<Buffer> & buffer, int id, size_t size) {
    if (!buffer || buffer->size() < size) { check(xpu_wait()); buffer.reset(new Buffer(id,size)); }
}
}
struct NativeQ4Workspace::Impl {
    int id = -1;
    Kernel::Impl maximum, main, residual, compute, compute_n32, sum, fallback;
    std::unique_ptr<Buffer> quant, rest, peaks0, peaks1, parameters, hbm_partial;
    std::shared_ptr<NativeL3> l3;
    size_t accelerated = 0, fallbacks = 0;
    bool l3_unavailable = false;
};
NativeQ4Workspace::NativeQ4Workspace(): impl_(new Impl{}) {}
NativeQ4Workspace::~NativeQ4Workspace() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*impl_;
    if (s.id >= 0) {
        select(s.id); check(xpu_wait());
        for (auto * program : {&s.maximum,&s.main,&s.residual,&s.compute,&s.compute_n32,&s.sum,&s.fallback}) {
            if (program->code) check(xpu_free(program->code));
        }
    }
    delete impl_;
}
NativeQ4Statistics NativeQ4Workspace::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*impl_; size_t hbm=0;
    for (auto * b : {s.quant.get(),s.rest.get(),s.peaks0.get(),s.peaks1.get(),s.parameters.get(),s.hbm_partial.get()})
        if (b) hbm+=b->size();
    return {s.accelerated,s.fallbacks,hbm,s.l3 ? s.l3->bytes : 0};
}
const char * native_q4_reason(int k, int n, int batch, InputType type) {
    if (!native_q4_layout_supported(k,n)) return "K/N/layout capacity";
    if (type != InputType::f32 && type != InputType::f16) return "input type";
    if (batch != 1) return "batch != 1";
    if (n%128) return "rows not divisible by 128 (N64 requires 256)";
    if ((size_t)n*(k/32)*4 > 16*1024*1024) return "partial capacity";
    return "";
}
bool native_q4_matmul(NativeQ4Workspace & workspace, int id, void * y, const void * weights,
                      const void * input, int k, int n, int batch, InputType type) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(id >= 0 && id < 2 && native_q4_layout_supported(k,n));
    require(type == InputType::f32 || type == InputType::f16);
    require(batch > 0 && (size_t)n*batch <= INT_MAX/4 && (size_t)k*batch <= INT_MAX/4);
    require(y && weights && input);
    uintptr_t yp=(uintptr_t)y, wp=(uintptr_t)weights, xp=(uintptr_t)input;
    size_t ys=(size_t)n*batch*4, ws=native_q4_size(k,n), xs=(size_t)k*batch*(type == InputType::f16 ? 2 : 4);
    require(yp%4 == 0 && wp%256 == 0 && xp%(type == InputType::f16 ? 2 : 4) == 0);
    require(yp+ys >= yp && wp+ws >= wp && xp+xs >= xp);
    require((yp+ys <= wp || wp+ws <= yp) && (yp+ys <= xp || xp+xs <= yp) && (wp+ws <= xp || xp+xs <= wp));
    auto & s=*workspace.impl_; require(s.id == -1 || s.id == id); s.id=id;
    select(id);
    size_t payload=aligned((((size_t)n+31)&~size_t(31))*k/2);
    const void * scales=(const char *)weights+payload;
    int dtype=type == InputType::f16 ? 1 : 0;
    if (*native_q4_reason(k,n,batch,type) || (yp|xp)&63) {
        load_kernel(s.fallback,"kunlun-native-q4-fallback",id);
        native_launch(s.fallback,{native_arg(y),native_arg(weights),native_arg(scales),native_arg(input),
            native_arg(k),native_arg(n),native_arg(batch),native_arg(dtype)},8);
        check(xpu_wait()); ++s.fallbacks; ++matmuls[id]; return false;
    }
    // All five launches finish before releasing runtime_mutex. SDK L3 allocations
    // own disjoint ranges; shared native scratch is never live across another call.
    load_kernel(s.maximum,"kunlun-native-q4-max",id);
    load_kernel(s.main,"kunlun-native-q4-main",id);
    load_kernel(s.residual,"kunlun-native-q4-residual",id);
    auto & compute=n%256 ? s.compute_n32 : s.compute;
    load_kernel(compute,n%256 ? "kunlun-native-q4-n32" : "kunlun-native-q4",id,true);
    load_kernel(s.sum,"kunlun-native-q4-sum",id);
    size_t quant_size=(size_t)4*k+1024, partial_size=(size_t)n*(k/32)*4;
    if (!s.quant || s.quant->size() < quant_size) {
        native_reserve(s.quant,id,quant_size);
        std::vector<char> zero(quant_size,0);
        check(xpu_memcpy(s.quant->data(),zero.data(),zero.size(),XPU_HOST_TO_DEVICE)); check(xpu_wait());
    }
    native_reserve(s.rest,id,(size_t)k*4);
    native_reserve(s.peaks0,id,2048); native_reserve(s.peaks1,id,2048); native_reserve(s.parameters,id,64);
    if (!s.l3) {
        s.l3=native_l3[id].lock();
        if (!s.l3) { s.l3=std::make_shared<NativeL3>(id); native_l3[id]=s.l3; }
    }
    void * partial=nullptr;
    if (!s.l3_unavailable && s.l3->reserve(partial_size)) partial=s.l3->pointer;
    else {
        if (!s.l3_unavailable) std::fprintf(stderr,"Kunlun native Q4 PD%d: L3 unavailable; using HBM partials (%zu bytes)\n",id,partial_size);
        s.l3_unavailable=true;
        native_reserve(s.hbm_partial,id,partial_size); partial=s.hbm_partial->data();
    }
    void * q=s.quant->data(), * rest=s.rest->data(), * p0=s.peaks0->data(), * p1=s.peaks1->data(), * params=s.parameters->data();
    native_launch(s.maximum,{native_arg(p0),native_arg(input),native_arg(k),native_arg(dtype)},16);
    native_launch(s.main,{native_arg(q),native_arg(rest),native_arg(p1),native_arg(input),native_arg(p0),native_arg(k),native_arg(dtype)},16);
    native_launch(s.residual,{native_arg(q),native_arg(params),native_arg(rest),native_arg(p0),native_arg(p1),native_arg(k)},16);
    check(xpu_wait());
    int first=0, components=2, bits=8, pipelined=1, fold=0, mode=1; float a0=1,a1=1,a2=1;
    native_launch(compute,{native_arg(partial),native_arg(weights),native_arg(q),native_arg(k),native_arg(n),
        native_arg(batch),native_arg(first),native_arg(n),native_arg(components),native_arg(bits),native_arg(a0),
        native_arg(a1),native_arg(a2),native_arg(pipelined),native_arg(scales),native_arg(fold),native_arg(params)},8);
    check(xpu_wait());
    native_launch(s.sum,{native_arg(y),native_arg(partial),native_arg(scales),native_arg(k),native_arg(n),
        native_arg(batch),native_arg(first),native_arg(n),native_arg(mode)},16);
    check(xpu_wait()); ++s.accelerated; ++matmuls[id]; return true;
}

namespace {
bool large_pp_enabled() {
    const char *mode=execution_option("KUNLUN_LARGE_PP");
    return !mode || std::strcmp(mode,"0") != 0;
}
}
void row_pair_join(Kernel & kernel,int id,void * y0,void * y1,const void * local,const void * remote,
                   int nl,int nr,int pl,int pr,int main) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(y0 && y1 && y0!=y1 && local && remote && nl>0 && nr>0 && nl+nr<=32000 && pl>=nl && pr>=nr && (main==0 || main==1));
    require(kernel.impl_->id==-1 || kernel.impl_->id==id);kernel.impl_->id=id;
    select(id);if(!kernel.impl_->row_join)kernel.impl_->row_join=new Kernel::Impl{};
    auto & fn=*kernel.impl_->row_join;load_kernel(fn,"kunlun-row-pair-join",id);
    native_launch(fn,{native_arg(y0),native_arg(y1),native_arg(local),native_arg(remote),native_arg(nl),native_arg(nr),native_arg(pl),native_arg(pr),native_arg(main)},8);
    check(xpu_wait());
}
// Keep explicit overrides, including 0, and apply the production default when unset.
static const char * kunlun_default_on(const char * name) {
    const char * setting = execution_option(name);
    return setting ? setting : "1";
}

namespace { void m1_note_kv_invalidation(int id);
void m1_note_sdnn_clobber(int id); }
#include "q4-common.inc"
#include "get-rows.inc"
#include "get-rows-f32.inc"
#include "q6-k.inc"
#include "attention.inc"
#include "kv-max.inc"
#include "flash.inc"
#include "m1-decode.inc"
#include "pp-prefill.inc"

Statistics statistics() { return {{matmuls[0].load(),matmuls[1].load()},peer_copies.load(),peer_bytes.load()}; }
const char * version() { return "0.7.24"; }
} // namespace kunlun
