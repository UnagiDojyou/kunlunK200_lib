#pragma once

#include "k200-internal.h"

namespace kunlun {
#include "../kernels/flash-config.h"
#include "../kernels/flash-decode-config.h"
}

namespace kunlun {

namespace detail __attribute__((visibility("hidden"))) {

struct FlashPrepared {
    void *y=nullptr;const void *q=nullptr,*k=nullptr,*v=nullptr,*mask=nullptr;
    size_t yb=0,qb=0,kb=0,vb=0,mb=0;
    Flash4Layout layout{};Tensor4Layout pq{},pk{},pv{};
    const void *half_q=nullptr,*half_k=nullptr,*half_v=nullptr;
};
struct FlashState {
    int id;
    Kernel::Impl kv_dma_kq,kv_dma_pv,kv_dma_decode_kq,kv_dma_decode_pv,kv_dma_decode_pv_head,pipeline_profile_kq,pipeline_profile_online,pipeline_profile_pv,kq,kq1024,pv,pv_wide,online,online_ordered,online_unroll16,online_simd8,decode_online_simd8,decode_online_head_simd8,decode_kq,decode_kq_head,decode_pv,decode_online,decode_reduce,decode_pv_head,decode_pv_head_affinity,decode_online_head,decode_reduce_head,profile_kq,profile_pv,profile_online,profile_decode_kq,profile_decode_kq_head,profile_decode_pv,profile_decode_pv_head,profile_decode_online,profile_decode_reduce,qpack,kpack,vpack,range;
    std::shared_ptr<NativeL3> l3;
    std::unique_ptr<Buffer> config,peaks,ranges,hbm,pipeline_score,pipeline_timeline;
    XPUStream pipeline_sd=nullptr,pipeline_cl=nullptr;
    std::vector<unsigned char> config_cache;
    xdnn::Context *vendor=nullptr;
    size_t workspace=0,calls=0,decode_calls=0,pipeline_calls=0,pipeline_blocks=0;
    size_t query_batches=0,query_chunks=0;
    bool tp_prepared=false,tp_pending=false;
    FlashPrepared prepared;
    Kernel::Impl tp_max;
    std::unique_ptr<Buffer> tp_receive,tp_status;

    bool last_l3=false;
    int last_block=0,last_qt=0;
    explicit FlashState(int pd):id(pd){}
    ~FlashState(){
        std::lock_guard<std::recursive_mutex> lock(mutex);select(id);check(xpu_wait());
        if(pipeline_sd){check(xpu_wait(pipeline_sd));check(xpu_stream_destroy(pipeline_sd));}
        if(pipeline_cl){check(xpu_wait(pipeline_cl));check(xpu_stream_destroy(pipeline_cl));}
        if((kunlun::device_config().trace >= 2)&&calls)std::fprintf(stderr,"FLASH_PIPELINE_STATS pd=%d calls=%zu pipeline_calls=%zu blocks=%zu\n",id,calls,pipeline_calls,pipeline_blocks);
        if(query_batches && (kunlun::device_config().trace >= 2))std::fprintf(stderr,"LARGE_PP pd=%d flash_batches=%zu query_chunks=%zu\n",id,query_batches,query_chunks);
        if(vendor)xdnn::destroy_context(vendor);
        for(auto *s:{&tp_max,&kv_dma_kq,&kv_dma_pv,&kv_dma_decode_kq,&kv_dma_decode_pv,&kv_dma_decode_pv_head,&pipeline_profile_kq,&pipeline_profile_online,&pipeline_profile_pv,&kq,&kq1024,&pv,&pv_wide,&online,&online_ordered,&online_unroll16,&online_simd8,&decode_online_simd8,&decode_online_head_simd8,&decode_kq,&decode_kq_head,&decode_pv,&decode_online,&decode_reduce,&decode_pv_head,&decode_pv_head_affinity,&decode_online_head,&decode_reduce_head,&profile_kq,&profile_pv,&profile_online,&profile_decode_kq,&profile_decode_kq_head,&profile_decode_pv,&profile_decode_pv_head,&profile_decode_online,&profile_decode_reduce,&qpack,&kpack,&vpack,&range}){
            if(s->vendor)xdnn::destroy_context(s->vendor);
            release(id,s->quant,s->quant_size);release(id,s->scratch,s->scratch_size);release(id,s->alias_input,s->alias_input_size);
            if(s->code)check(xpu_free(s->code));
        }
    }
};
bool flash_kv_load(Kernel::Impl &program,const char *name,int id);
void flash_kv_launch(Kernel::Impl &program,std::initializer_list<NativeArgument> args,int group,XPUStream stream=nullptr,const void *timeline=nullptr,int slot=0);
int flash_kv_group(const KunlunFlashConfig &p,const int *stride,int chunks=1,bool decoding=false,bool tensor_parallel=false);
void flash_profile_report(const char *stage,const FlashState &s,const void *stats=nullptr);
bool flash_decode(FlashState &s,int id,void *y,const void *q,const void *k,const void *v,const void *mask,const KunlunFlashConfig &base);

} // namespace detail

} // namespace kunlun
