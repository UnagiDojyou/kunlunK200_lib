#pragma once

#include "k200-internal.h"

namespace kunlun {
#include "q4-common-pack.h"
}

namespace kunlun {

__attribute__((visibility("hidden"))) bool w8_pp_enabled();
constexpr bool w8_pt_enabled() { return true; }
constexpr bool w8_needs_perrow(int) { return true; }
__attribute__((visibility("hidden"))) bool v7_gemv_enabled();
template<typename Visit>
static void visit_v7_chunks(int nt, int kb, bool super96, Visit visit) {
    int t_arr[96], k_arr[96];
    if (super96) {
        for (int pair = 0; pair < nt / 2; ++pair) {
            int tA = pair * 2, tB = tA + 1;
            size_t base_blk = (size_t)tA * 128;
            for (int b = 0; b < 96; ++b) { t_arr[b] = tA; k_arr[b] = b; }
            for (int port = 0; port < 2; ++port) visit(port, base_blk + 0, 96, t_arr, k_arr);
            for (int b = 0; b < 32; ++b) { t_arr[b] = tA; k_arr[b] = 96 + b; }
            for (int b = 0; b < 64; ++b) { t_arr[32 + b] = tB; k_arr[32 + b] = b; }
            for (int port = 0; port < 2; ++port) visit(port, base_blk + 96, 96, t_arr, k_arr);
            for (int b = 0; b < 64; ++b) { t_arr[b] = tB; k_arr[b] = 64 + b; }
            for (int port = 0; port < 2; ++port) visit(port, base_blk + 192, 64, t_arr, k_arr);
        }
    } else {
        int cb = (kb <= 96) ? kb : ((kb + 1) / 2);
        if (cb > 96) cb = 96;
        for (int gtile = 0; gtile < nt; ++gtile) {
            for (int kb0 = 0; kb0 < kb; kb0 += cb) {
                int cnt = std::min(cb, kb - kb0);
                for (int b = 0; b < cnt; ++b) { t_arr[b] = gtile; k_arr[b] = kb0 + b; }
                size_t blk_off = (size_t)gtile * kb + kb0;
                for (int port = 0; port < 2; ++port) visit(port, blk_off, cnt, t_arr, k_arr);
            }
        }
    }
}
struct CommonQ4Weight::Impl {
    std::unique_ptr<CommonQ4Weight> split_pp4;
    CommonQ4Info info;
    std::unique_ptr<Buffer> owned;
    void * storage;
    bool ready = false;
    std::unique_ptr<Buffer> w8_data, w8_scales;
    bool w8_ready = false, w8_on_the_fly = false;
    bool pp_w8_ready = false, pp_w4_ready = false, pp_w8_neox = false;
    int pp_w8_k_tile = 0, pp_w8_k_pad = 0;
    bool v7_ready = false;
    bool v7_super96 = false;
    bool v7_wave102 = false;
    bool v7_wave60 = false;
    bool v7_wave60_contig_cl = false;
    explicit Impl(const Q4Plan & p) : plan(p) {}
    const Q4Plan plan;
    uint64_t generation = 0;
    std::unique_ptr<Buffer> v7_ws_cl;
    bool v7_scales_prescaled = false;
    mutable std::unique_ptr<Buffer> legacy_layout;
    CommonQ4WeightStatistics stats{};
};
__attribute__((visibility("hidden"))) const void * common_legacy_storage(const CommonQ4Weight::Impl & w);

namespace detail __attribute__((visibility("hidden"))) {

struct CommonActivationStorage {
    std::unique_ptr<Buffer> quant, scale;
    uint64_t epoch=0;
    bool valid=false, profile=false, w8_pp=false, v7_m1=false;
    int w8_quant_mode=1;
    CommonQ4ActivationStatistics stats{};
    CommonActivationStorage() {
        profile = kunlun::device_config().trace >= 2;
    }
};
void common_invalidate(CommonActivationStorage & s);
uint64_t common_tick(bool enabled);

} // namespace detail
struct __attribute__((visibility("hidden"))) CommonQ4ActivationLease::Impl {
    std::shared_ptr<CommonActivationStorage> storage;
    uint64_t epoch=0, generation=0;
    int id=-1, k=0, m=0;
    InputType type=InputType::f32;
    const void * input=nullptr;
    size_t input_bytes=0;
    std::vector<CommonQ4ActivationChunk> chunks;
};
struct __attribute__((visibility("hidden"))) CommonQ4Workspace::Impl {
    int id=-1;
    bool tp_mode=false, tp_padded_output=false;
    bool submit_only=false,prepare_only=false,preparing=false,post_only=false,post_pending=false;
    std::function<void()> crop_pending;
    bool crop_only=false,crop_running=false;
    std::function<void()> pending;
    int tp_pair_glu_gate=-1;
    Kernel::Impl programs[68];
    xdnn::Context * w8_vendor = nullptr;
    std::unique_ptr<Buffer> w8_tmp, w8_d127, w8_d1, w8_q16, w8_dmax, w8_abs, w8_inv, w8_norm, w8_i32, w8_hbm_scratch;
    CommonQ4TPStatistics tp_stats{};
    std::unique_ptr<Buffer> tp_peer,tp_status;
    CommonQ4PairStatistics pair_stats{};
    CommonQ4PairStatus pair_status=CommonQ4PairStatus::NotAttempted;
    std::unique_ptr<Buffer> input, output, peaks, rest, peak1, slice, ticks;
    std::shared_ptr<CommonActivationStorage> activation=std::make_shared<CommonActivationStorage>();
    const void * last_values=nullptr, * last_scales=nullptr;
    std::shared_ptr<NativeL3> l3;
    bool l3_unavailable=false;
    CommonQ4Statistics stats{};
    CommonQ4MacStatistics mac_stats{};
    bool mac_invalid_logged=false, mac_shape_logged=false, nmajor_invalid_logged=false, nmajor_shape_logged=false;
    bool gemm_owners_invalid_logged=false, gemm_owners_shape_logged=false;
    int last_rows=0, last_kp=0, last_components=0;
    void * pp_fallback = nullptr;
};

namespace detail __attribute__((visibility("hidden"))) {

Kernel::Impl & common_program(CommonQ4Workspace::Impl & s, int index, const char * name, bool sd=false);
void common_rows(CommonQ4Workspace::Impl & s, void * dst, const void * src, int width, int rows, int src_stride, int dst_stride, int dst_rows, int bytes, bool enqueue=false);
void common_quant_gemv(CommonQ4Workspace::Impl & s, const void * x, int k, int dtype, void * q, void * params);
void common_quant_gemm(CommonQ4Workspace::Impl & s, const void * x, int m, int k, int dtype, void * q, void * scale);
int launch_w8_quant(CommonQ4Workspace::Impl & s, int id, void * q, void * sc_rmax, const void * input, int m, int k, bool per_row);
bool common_execute(CommonQ4Workspace::Impl & s, int id, void * y, const CommonQ4Info & a, const CommonQ4Weight::Impl & w,
                    const void * input, int m, InputType type, const CommonQ4ActivationLease::Impl * prepared=nullptr);
bool tp_merge_absmax(Kernel::Impl &program,std::unique_ptr<Buffer> &receive,std::unique_ptr<Buffer> &flags,
        void *p0,void *p1,int rows,int chunks,int stride,const std::function<void()> &wait);

} // namespace detail

} // namespace kunlun
