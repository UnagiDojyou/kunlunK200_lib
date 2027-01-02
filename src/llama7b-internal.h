#pragma once

#include "k200-internal.h"

namespace kunlun {

namespace detail __attribute__((visibility("hidden"))) {

struct M1RopeKvCfgDevice {
    unsigned long long q_f16;
    unsigned long long q_ranges;
    unsigned long long k_cache;
    unsigned long long v_cache;
    unsigned long long peaks;
    unsigned long long q_in;
    unsigned long long k_in;
    unsigned long long v_in;
    unsigned long long cos_sin_tab;
    unsigned long long pos_ptr;
    int pos_arg;
    int kv_stride_elems;
    int reset_peaks;
    int pad;
};
struct M1L3Buf {
    int id = -1;
    void * ptr = nullptr;
    size_t sz = 0;
    bool l3 = false;
    M1L3Buf(int dev, size_t bytes) : id(dev), sz(aligned(bytes)) {
        select(id);
        l3 = reserve_l3(id, &ptr, sz);
        if (!l3) {
            check(xpu_malloc(&ptr, sz, XPU_MEM_MAIN));
        }
    }
    ~M1L3Buf() {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (ptr) { select(id); xpu_free(ptr); if (l3) l3_used[id] -= sz; }
    }
    void * data() const { return ptr; }
};
struct M1Wave60CfgDev {
    uint64_t y[3], w[3], ws[3];
    uint64_t act_q, act_s4, i16_ident, tags;
    uint64_t res_out, partial, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_per_mat, k_val, nmat, act_s_groups, rms_enable;
};
struct M1GuWave60CfgDev {
    uint64_t act_q_out, act_s_out;
    uint64_t w_gate, w_up, ws_gate, ws_up;
    uint64_t act_q_in, act_s_in;
    uint64_t sig_ktbl, sig_btbl;
    uint64_t i16_ident, tags;
    uint64_t res_out, partial, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_per_mat, k_val, rms_enable, pad;
};
struct M1GuDownWave60CfgDev {
    uint64_t down_out;
    uint64_t act_q_tmp, act_s_tmp;
    uint64_t w_gate, w_up, ws_gate, ws_up;
    uint64_t w_down, ws_down;
    uint64_t sig_ktbl, sig_btbl;
    uint64_t i16_ident, tags;
    uint64_t res_out, partial, peer, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_gu, k_gu, n_down, k_down, global_scale, n_gu_real;
};
struct M1Qkv1RmsCfgDev {
    uint64_t y_qkv;
    uint64_t w_qkv, ws_qkv;
    uint64_t i16_ident, tags;
    uint64_t res_out, partial, peer, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_val, k_val, pad0, pad1;
};
struct M1RopeFaWoCfgDev {
    uint64_t act_q, q_f32, q_in, k_in, v_in;
    uint64_t k_cache, v_cache, peaks, cos_sin_tab, mask_row, scratch;
    uint64_t sig_ktbl, sig_btbl, pos_ptr;
    uint64_t wo_out, w_wo, ws_wo, i16_ident, tags;
    int32_t  kv_stride_elems;
    float    scale;
};
struct M1FusedRopeFaCfgDev {
    uint64_t act_q, act_s, q_f32, q_in, k_in, v_in;
    uint64_t k_cache, v_cache, peaks, cos_sin_tab, mask_row, scratch;
    uint64_t sig_ktbl, sig_btbl, pos_ptr;
    int32_t  pos_arg, s_aligned, kv_stride_elems, reset_peaks;
    float    scale;
    int32_t  out_f16, pad0, pad1;
    uint64_t tags;
};
static_assert(sizeof(M1FusedRopeFaCfgDev) == 160, "M1FusedRopeFaCfgDev layout mismatch");
struct M1LmHeadW8LfCfgDev {
    uint64_t y, w, ws, act_q, act_s, tags;
    int32_t  my_tiles, pad;
    uint64_t partial, peer, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  pad2;
};
struct M1LayerState {
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    uint64_t seeded_epoch = 0;
    bool block_ffn = false;
    bool seeded = false;
    M1RopeKvCfgDevice last_cfg{};     bool cfg_valid = false;
    M1Wave60CfgDev last_qkv_cfg{};    bool qkv_valid = false;
    M1Wave60CfgDev last_wo_cfg{};     bool wo_valid = false;
    M1FusedRopeFaCfgDev last_rfa_cfg{}; bool rfa_valid = false;
    M1GuWave60CfgDev last_gu_cfg{};   bool gu_valid = false;
    M1Wave60CfgDev last_down_cfg{};   bool down_valid = false;
    M1Qkv1RmsCfgDev last_qkv1_cfg{};  bool qkv1_cfg_valid = false;
    M1RopeFaWoCfgDev last_rfw_cfg{};  bool rfw_cfg_valid = false;
    M1GuDownWave60CfgDev last_gd_cfg{}; bool gd_cfg_valid = false;
    std::unique_ptr<Buffer> qkv1_w;
    std::unique_ptr<Buffer> qkv1_ws_cl;
    uint64_t qkv1_generation[3] = {0, 0, 0};
};

} // namespace detail
struct __attribute__((visibility("hidden"))) M1DecodeWorkspace::Impl {
    int id = -1;
    Kernel::Impl k_gemv_s96;
    Kernel::Impl k_gemv_gen;
    Kernel::Impl k_sum_rms;
    Kernel::Impl k_sum_rms_4cl;
    Kernel::Impl k_swiglu;
    Kernel::Impl k_gu_swiglu;
    Kernel::Impl k_quant;
    Kernel::Impl k_rope_kv;
    Kernel::Impl k_softmax;
    Kernel::Impl k_flash_kq;
    Kernel::Impl k_flash_pv;
    Kernel::Impl k_flash_attn_fused;
    Kernel::Impl k_gemv_down_u86;
    Kernel::Impl k_gemv_wo_u64;
    Kernel::Impl k_rope_kv_h32;
    Kernel::Impl k_flash_attn_fused_h32;
    Kernel::Impl k_vcache_t128;
    Kernel::Impl k_gemv_down_k11008;
    Kernel::Impl k_lmhead_w8;
    Kernel::Impl k_gemv_wave102;
    Kernel::Impl k_gu_swiglu_wave102;
    Kernel::Impl k_rope_flash_attn_h32;
    Kernel::Impl k_gemv_wave60, k_tp_gemv, k_tp_gu;
    std::unique_ptr<M1L3Buf> tp_cfgs;
    struct TpCfg { unsigned char bytes[256]; };
    std::vector<TpCfg> tp_host;
    template<class T> void *tp_desc(const T &cfg) {
        static_assert(sizeof(T)<=256,"TP descriptor overflow");
        size_t i=0;
        for (;i<tp_host.size();i++) if (!std::memcmp(tp_host[i].bytes,&cfg,sizeof(cfg))) break;
        if (i==tp_host.size()) {
            if (i==320) { check(xpu_wait()); tp_host.clear(); i=0; }
            tp_host.emplace_back();
            std::memcpy(tp_host.back().bytes,&cfg,sizeof(cfg));
            check(xpu_memcpy((char*)tp_cfgs->data()+i*256,&cfg,sizeof(cfg),XPU_HOST_TO_DEVICE));
        }
        return (char*)tp_cfgs->data()+i*256;
    }
    Kernel::Impl k_gu_swiglu_wave60, k_gu_down_wave60, k_tp_gu4, k_tp_gud4, k_gu_pp4, k_down_pp4;
    Kernel::Impl k_qkv1_rms_wave60, k_rope_fa_wo_h16;
    Kernel::Impl k_fused_rope_fa_h32;
    Kernel::Impl k_fused_rope_fa_h16;
    Kernel::Impl k_pack_qkv1_tp;
    Kernel::Impl k_sdnn_rms_pt;
    Kernel::Impl k_lmhead_w8_lf, k_pack_lf, k_pack_qkv1;
    xdnn::Context * vendor = nullptr;
    std::unique_ptr<M1L3Buf> act_q[2];
    std::unique_ptr<M1L3Buf> act_s[2];
    std::unique_ptr<Buffer> peer_recv;
    std::unique_ptr<Buffer> partial_buf;
    std::unique_ptr<Buffer> lm_peer_buf;
    std::unique_ptr<M1L3Buf> sig_ktbl, sig_btbl, i16_ident;
    std::unique_ptr<M1L3Buf> attn_mask_tab;
    uint64_t sig_loaded_epoch = 0;
    bool sig_loaded = false;
    std::unique_ptr<M1L3Buf> gate_buf[2];
    std::unique_ptr<M1L3Buf> q_f16;
    std::unique_ptr<M1L3Buf> q_ranges;
    std::unique_ptr<M1L3Buf> attn_scores;
    std::unique_ptr<M1L3Buf> rope_cfgs;   // 64 * 128 B
    std::unique_ptr<M1L3Buf> kv_peaks;    // 64 * 512 B
    std::unique_ptr<M1L3Buf> cos_sin_tab; // 4096 * 128 * 4 B = 2 MiB
    std::unique_ptr<M1L3Buf> cos_sin_split; // 128 * 128 * 4 B = 64 KiB ([cos64, sin64] for vec RoPE)
    std::unique_ptr<Buffer>  w60_tags;    // HBM (proven -2ms vs L3!)
    std::unique_ptr<M1L3Buf> rms_scratch; // 256 + 4 * 4096 B
    std::unique_ptr<M1L3Buf> w60_cfgs;    // 328 * 256 B
    std::unique_ptr<M1L3Buf> w60_bar;     // 256 B (4 clusters x 64 B)
    std::unique_ptr<M1L3Buf> rfa_bar;
    std::unique_ptr<M1L3Buf> gu_bar;     // 512 B (256 B bar + 256 B max)
    std::unique_ptr<M1L3Buf> l3_partial;  // 16384 B (4096 fp32)
    std::unique_ptr<M1L3Buf> l3_res[2];   // 2 x 16384 B residual ping-pong
    std::unique_ptr<M1L3Buf> l3_norm_w;   // 65 x 16384 B norm_w cache in L3!
    const void * l3_norm_w_src[65] = {};
    const void * l3_res_hbm[2] = {nullptr, nullptr};
    int l3_res_next = 0;
    bool l3_partial_live = false;
    void * pending_w60_cfg = nullptr;
    M1LmHeadW8LfCfgDev last_lmw8_cfg{}; bool lmw8_valid = false;
    M1Wave60CfgDev last_lmq4_cfg{};     bool lmq4_valid = false;
    M1Qkv1RmsCfgDev last_lmq4_tp_cfg{}; bool lmq4_tp_valid = false;
    float cos_sin_freq_base = 0.0f;
    float cos_sin_freq_scale = 0.0f;
    int cos_sin_max_s = 0;
    M1LayerState layers[64];

    ~Impl() {
        if (vendor) xdnn::destroy_context(vendor);
        for (auto * k : {&k_gemv_s96, &k_gemv_gen, &k_sum_rms, &k_sum_rms_4cl, &k_swiglu, &k_gu_swiglu, &k_quant,
                         &k_rope_kv, &k_softmax, &k_flash_kq, &k_flash_pv, &k_flash_attn_fused, &k_gemv_down_u86, &k_gemv_wo_u64, &k_rope_kv_h32, &k_flash_attn_fused_h32, &k_vcache_t128, &k_gemv_down_k11008, &k_lmhead_w8, &k_gemv_wave102, &k_gu_swiglu_wave102, &k_rope_flash_attn_h32, &k_gemv_wave60, &k_tp_gemv, &k_tp_gu, &k_gu_swiglu_wave60, &k_gu_down_wave60, &k_tp_gu4, &k_tp_gud4, &k_qkv1_rms_wave60, &k_rope_fa_wo_h16, &k_gu_pp4, &k_down_pp4, &k_fused_rope_fa_h32, &k_fused_rope_fa_h16, &k_sdnn_rms_pt, &k_lmhead_w8_lf, &k_pack_lf, &k_pack_qkv1, &k_pack_qkv1_tp}) {
            if (k->code) xpu_free(k->code);
        }
    }
};

namespace detail __attribute__((visibility("hidden"))) {

struct M1Prof1PD {
    bool enabled = false;
    double t_attn_rms = 0, t_qkv = 0, t_rope = 0, t_fa = 0, t_wo = 0;
    double t_ffn_rms = 0, t_gu = 0, t_down = 0, t_final_rms = 0, t_lmhead = 0;
    long long tokens = 0;
    M1Prof1PD() {
        enabled = kunlun::device_config().trace >= 2;
    }
    ~M1Prof1PD() {
        if (!enabled || tokens == 0) return;
        double d = (double)tokens;
        double tot = (t_attn_rms + t_qkv + t_rope + t_fa + t_wo + t_ffn_rms + t_gu + t_down + t_final_rms + t_lmhead) / d;
        std::fprintf(stderr,
            "=== 1PD M1 PROFILE (%lld tokens, avg ms/tok) ===\n"
            "  attn_rms (x32)  : %6.3f ms\n"
            "  qkv      (x32)  : %6.3f ms (%6.2f GB/s)\n"
            "  rope_kv  (x32)  : %6.3f ms\n"
            "  flash_a  (x32)  : %6.3f ms\n"
            "  wo       (x32)  : %6.3f ms (%6.2f GB/s)\n"
            "  ffn_rms  (x32)  : %6.3f ms\n"
            "  gu_glu   (x32)  : %6.3f ms (%6.2f GB/s)\n"
            "  down     (x32)  : %6.3f ms (%6.2f GB/s)\n"
            "  fin_rms  (x1)   : %6.3f ms\n"
            "  lm_head  (x1)   : %6.3f ms (%6.2f GB/s)\n"
            "  SUM             : %6.3f ms (%.2f tok/s)\n",
            tokens,
            t_attn_rms/d,
            t_qkv/d, (32.0*3.0*4096*4096*0.5625)/(t_qkv/d)/1e6,
            t_rope/d, t_fa/d,
            t_wo/d, (32.0*4096*4096*0.5625)/(t_wo/d)/1e6,
            t_ffn_rms/d,
            t_gu/d, (32.0*2.0*11008*4096*0.5625)/(t_gu/d)/1e6,
            t_down/d, (32.0*4096*11008*0.5625)/(t_down/d)/1e6,
            t_final_rms/d,
            t_lmhead/d, (32000.0*4096.0)/(t_lmhead/d)/1e6,
            tot, 1000.0/tot);
    }
};
bool pp_same_queue(int device);
struct W8PPGemmDescHost {
    uint64_t Y[3];
    uint64_t X;
    uint64_t W[3];
    uint64_t act_s;
    uint64_t ws[3];
    uint64_t tags;
    int32_t  M;
    int32_t  N;
    int32_t  K_sub;
    int32_t  k_tile;
    int32_t  k_off;
    int32_t  k_stride_x;
    int32_t  kt_start;
    int32_t  w_tile_stride_kt;
    int32_t  ldy;
    int32_t  nmat;
};
struct W8PPGuDescHost {
    uint64_t Y;
    uint64_t X;
    uint64_t W_g;
    uint64_t W_u;
    uint64_t act_s;
    uint64_t ws_g;
    uint64_t ws_u;
    uint64_t sig_ktbl;
    uint64_t sig_btbl;
    uint64_t tags;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    int32_t  ldy;
    int32_t  load_lut;
};
struct PPRopeKVDescHost {
    uint64_t Q_in, K_in, V_in, cos_tab, sin_tab;
    uint64_t Q_hmd, K_hsd, V_hsd, K_cache, V_cache;
    int32_t  M, S, pos0, slot0, ld_qkv;
};
struct PPChunkSMDescHost {
    uint64_t S[4];
    uint64_t exp_ktbl;
    uint64_t exp_btbl;
    uint64_t diag_mask;
    int32_t  H;
    int32_t  M;
    int32_t  nc;
    float    scale;
};
struct PPRopeKVF16DescHost {
    uint64_t Q_in, K_in, V_in, cos_tab, sin_tab;
    uint64_t Q_hmd, K_hsd, V_htd, K_cache, V_cache;
    int32_t  M, S_cap, pos0, slot0, ld_qkv;
};
struct PPFlashAttnDescHost {
    uint64_t Q_hmd, K_hsd, V_htd, O_out, P_scratch, exp_ktbl, exp_btbl, diag_mask, ones_i16;
    int32_t  H, M, pos0, S_cap;
    float    attn_scale;
};

} // namespace detail
struct __attribute__((visibility("hidden"))) PPPrefillWorkspace::Impl {
    int id = -1;
    bool initialized = false;
    Kernel::Impl k_gemm{}, k_gu{}, k_gemm_w4{}, k_gu_w4{}, k_rms{}, k_rope{}, k_unpk{}, k_mask{}, k_aout{}, k_chunk_sm{}, k_fa{}, k_rope_f16{};
    Kernel::Impl k_dq_ppw8{}, k_dq_ppw8_cdnn{}, k_dq_pair{}, k_deint_qk{}, k_neox2norm{}, k_vcache_t128{};
    XPUStream stream_cdnn = nullptr;
    int cos_cache_mc = -1, cos_cache_pos0 = -1;
    float cos_cache_base = 0.0f, cos_cache_scale = 0.0f;
    xdnn::Context * vendor = nullptr;
    std::shared_ptr<NativeL3> l3;
    std::unique_ptr<Buffer> q_hmd, attn_out_hmd, res_buf, ffn_q8_gm, m512_scratch;
    std::unique_ptr<Buffer> w8_scr_0, w8_scr_1, w8_scr_cd_q, w8_scr_cd_k, w8_q_alt, w8_wo_alt, w8_i32, w8_cdnn_lut, w8_pair_lut;
    struct NeoxScaleEntry { const void * src; uint64_t generation; std::unique_ptr<Buffer> buf; };
    std::vector<NeoxScaleEntry> neox_scales_cache;
    std::unique_ptr<Buffer> cos_tab, sin_tab, tags, sig_ktbl, sig_btbl, exp_ktbl, exp_btbl, diag_mask, diag_mask_16, ones_i16, desc_ring;
    std::unique_ptr<Buffer> k_hsd, v_hsd, scores, mask_tab;
    std::unique_ptr<Buffer> fallback_x_f32;
    int s_cap = 0;

    // Persistent FP16 Flash-Attention KV shadow [32 layers][32 heads][512 tokens][128 dims] (128 MiB K + 128 MiB V = 256 MiB!)
    static constexpr int kPersistMaxLayers = 32;
    static constexpr int kPersistSCap = 512;
    static constexpr size_t kFaLayerBytes = 32ULL * kPersistSCap * 128ULL * 2ULL; // 4 MiB per layer
    void * persist_k_raw = nullptr;
    void * persist_v_raw = nullptr;
    bool persist_tried = false;
    bool persist_ready = false;
    const void * persist_kc_ptr[kPersistMaxLayers] = {};
    int persist_valid_end[kPersistMaxLayers] = {};

    ~Impl() {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (id >= 0) {
            select(id); xpu_wait();
            if (stream_cdnn) { xpu_wait(stream_cdnn); xpu_stream_destroy(stream_cdnn); stream_cdnn = nullptr; }
            for (auto * k : {&k_gemm, &k_gu, &k_gemm_w4, &k_gu_w4, &k_rms, &k_rope, &k_unpk, &k_mask, &k_aout, &k_chunk_sm, &k_fa, &k_rope_f16, &k_dq_ppw8, &k_dq_ppw8_cdnn, &k_dq_pair, &k_deint_qk, &k_neox2norm, &k_vcache_t128}) {
                if (k->code) { xpu_free(k->code); k->code = nullptr; }
            }
            if (persist_k_raw) { xpu_free(persist_k_raw); persist_k_raw = nullptr; }
            if (persist_v_raw) { xpu_free(persist_v_raw); persist_v_raw = nullptr; }
        }
        if (vendor) { xdnn::destroy_context(vendor); vendor = nullptr; }
    }

    void try_init_persist(int n_layers) {
        if (persist_tried) return;
        persist_tried = true;
        if (n_layers > kPersistMaxLayers) return;
        select(id);
        const size_t total_bytes = (size_t)kPersistMaxLayers * kFaLayerBytes;
        void * pk = nullptr, * pv = nullptr;
        if (xpu_malloc(&pk, total_bytes) == 0 && pk != nullptr) {
            if (xpu_malloc(&pv, total_bytes) == 0 && pv != nullptr) {
                persist_k_raw = pk;
                persist_v_raw = pv;
                persist_ready = true;
                return;
            }
            xpu_free(pk);
        }
    }

    void * fa_k_layer(int l) const { return (char *)persist_k_raw + (size_t)l * kFaLayerBytes; }
    void * fa_v_layer(int l) const { return (char *)persist_v_raw + (size_t)l * kFaLayerBytes; }

    std::unique_ptr<Buffer> prefill_hbm;
    char * scratch() {
        constexpr size_t bytes = 14ULL << 20;
        if (l3->reserve(bytes)) return static_cast<char *>(l3->pointer);
        // Decode buffers can already own part of L3 when the context is reused.
        native_reserve(prefill_hbm, id, bytes);
        return static_cast<char *>(prefill_hbm->data());
    }

    void init(int device) {
        require(id == -1 || id == device);
        if (initialized) return;
        select(device);
        id = device;
        load_kernel(k_gemm, "kunlun-w8-pp-gemm",        device, true);
        load_kernel(k_gu,   "kunlun-w8-pp-gu-swiglu",   device, true);
        load_kernel(k_gemm_w4, "kunlun-w4-pp-gemm",     device, true);
        load_kernel(k_gu_w4,   "kunlun-w4-pp-gu-swiglu",device, true);
        load_kernel(k_rms,  "kunlun-pp-rms-quant",      device, true);
        load_kernel(k_rope, "kunlun-pp-rope-kv",        device, true);
        load_kernel(k_unpk, "kunlun-pp-kv-unpack",      device, true);
        load_kernel(k_mask, "kunlun-pp-causal-mask",    device, true);
        load_kernel(k_aout, "kunlun-pp-attn-out-quant", device, true);
        load_kernel(k_chunk_sm, "kunlun-pp-chunk-softmax", device, true);
        load_kernel(k_fa,       "kunlun-pp-flash-attn",    device, true);
        load_kernel(k_rope_f16, "kunlun-pp-rope-kv-f16",   device, true);
        load_kernel(k_dq_ppw8,  "kunlun-v7-wave60-dequant-ppw8", device, true);
        load_kernel(k_dq_ppw8_cdnn, "kunlun-v7-wave60-dequant-ppw8-cdnn", device, false);
        load_kernel(k_deint_qk, "kunlun-pp-deinterleave-qk",     device, false);
        load_kernel(k_neox2norm,"kunlun-pp-neox-to-norm-f16",    device, false);
        load_kernel(k_vcache_t128, "kunlun-m1-vcache-t128",       device, true);
        check(xpu_stream_create(&stream_cdnn));
        for (int retry = 0; retry < 2 && pp_same_queue(device); ++retry) {
            check(xpu_stream_destroy(stream_cdnn));
            stream_cdnn = nullptr;
            check(xpu_stream_create(&stream_cdnn));
        }
        if (!vendor) {
            vendor = xdnn::create_context();
            require(vendor);
            vendor->set_ncluster(4);
        }
        l3 = native_l3[device].lock();
        if (!l3) {
            l3 = std::make_shared<NativeL3>(device);
            native_l3[device] = l3;
        }


        q_hmd.reset(new Buffer(device, 32ULL * 512 * 128 * 4));
        attn_out_hmd.reset(new Buffer(device, 32ULL * 512 * 128 * 4));
        res_buf.reset(new Buffer(device, 512ULL * 4096 * 4));
        ffn_q8_gm.reset(new Buffer(device, 256ULL * 11136));
        cos_tab.reset(new Buffer(device, 512ULL * 64 * 4));
        sin_tab.reset(new Buffer(device, 512ULL * 64 * 4));
        tags.reset(new Buffer(device, 2048ULL * 16 * 4));
        sig_ktbl.reset(new Buffer(device, 512ULL * 16 * 4));
        sig_btbl.reset(new Buffer(device, 512ULL * 16 * 4));
        exp_ktbl.reset(new Buffer(device, 512ULL * 16 * 4));
        exp_btbl.reset(new Buffer(device, 512ULL * 16 * 4));
        diag_mask.reset(new Buffer(device, 8ULL * 128 * 16 * 4));
        diag_mask_16.reset(new Buffer(device, 16ULL * 16 * 4));
        ones_i16.reset(new Buffer(device, 512ULL * 16 * 2));
        desc_ring.reset(new Buffer(device, 64ULL * 9 * 256));

        std::vector<float> htags(2048 * 16);
        for (int i = 0; i < 2048; ++i)
            for (int j = 0; j < 16; ++j) htags[i * 16 + j] = (float)i;
        check(xpu_memcpy(tags->data(), htags.data(), htags.size() * 4, XPU_HOST_TO_DEVICE));

        std::vector<float> hkt(512 * 16), hbt(512 * 16);
        for (int i = 0; i < 512; ++i) {
            double x0 = (double)i * (16.0 / 512.0), x1 = (double)(i + 1) * (16.0 / 512.0);
            double y0 = std::tanh(x0), y1 = std::tanh(x1);
            float k = (float)((y1 - y0) / (x1 - x0)), b = (float)(y0 - k * x0);
            for (int j = 0; j < 16; ++j) { hkt[i * 16 + j] = k; hbt[i * 16 + j] = b; }
        }
        check(xpu_memcpy(sig_ktbl->data(), hkt.data(), 32768, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(sig_btbl->data(), hbt.data(), 32768, XPU_HOST_TO_DEVICE));

        // Build EW_TABLE_NEGATIVE_SIDE exp(x) LUT (accuracy 1/32, i=0..510 -> [-(i+1)/32, -i/32], i=511 -> 0)
        std::vector<float> hekt(512 * 16, 0.0f), hebt(512 * 16, 0.0f);
        for (int i = 0; i < 511; ++i) {
            double x0 = -(double)i / 32.0, x1 = -(double)(i + 1) / 32.0;
            double y0 = std::exp(x0), y1 = std::exp(x1);
            float k = (float)((y1 - y0) / (x1 - x0)), b = (float)(y0 - k * x0);
            for (int j = 0; j < 16; ++j) { hekt[i * 16 + j] = k; hebt[i * 16 + j] = b; }
        }
        std::vector<float> hdmask(8 * 128 * 16);
        for (int rb = 0; rb < 8; ++rb)
            for (int col = 0; col < 128; ++col)
                for (int ri = 0; ri < 16; ++ri)
                    hdmask[(rb * 128 + col) * 16 + ri] = (col <= rb * 16 + ri) ? 0.0f : -1e9f;
        check(xpu_memcpy(exp_ktbl->data(), hekt.data(), 32768, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(exp_btbl->data(), hebt.data(), 32768, XPU_HOST_TO_DEVICE));
        std::vector<float> hdmask16(16 * 16);
        for (int col = 0; col < 16; ++col)
            for (int row = 0; row < 16; ++row)
                hdmask16[col * 16 + row] = (col <= row) ? 0.0f : -1e9f;
        check(xpu_memcpy(diag_mask->data(), hdmask.data(), 65536, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(diag_mask_16->data(), hdmask16.data(), 1024, XPU_HOST_TO_DEVICE));
        std::vector<int16_t> hones(512 * 16, 32767);
        check(xpu_memcpy(ones_i16->data(), hones.data(), hones.size() * 2, XPU_HOST_TO_DEVICE));
        check(xpu_wait());

        initialized = true;
    }

    void ensure_v7_dq() {
        if (w8_scr_0 && w8_scr_1 && w8_scr_cd_q && w8_scr_cd_k && w8_i32 && w8_cdnn_lut) return;
        select(id);
        // Reusable on-the-fly pp_w8 dequant scratch: 43.5 MiB + 43.0 MiB + 2x16 MiB (CDNN async Q/K)
        constexpr size_t kScr0Bytes = 4096ULL * 11136ULL; // 45,613,056 B (covers wd, wg, or wq+wk)
        constexpr size_t kScr1Bytes = 11008ULL * 4096ULL; // 45,088,768 B (covers wu or wv)
        constexpr size_t kScr4kBytes = 4096ULL * 4096ULL; // 16,777,216 B (dedicated CDNN async Q/K)
        w8_scr_0.reset(new Buffer(id, kScr0Bytes));
        w8_scr_1.reset(new Buffer(id, kScr1Bytes));
        w8_scr_cd_q.reset(new Buffer(id, kScr4kBytes));
        w8_scr_cd_k.reset(new Buffer(id, kScr4kBytes));
        w8_i32.reset(new Buffer(id, 17408));
        w8_cdnn_lut.reset(new Buffer(id, 4096));
        // Zero-init scr_0 once so K=11008..11135 tail for wd is always zero.
        std::vector<int8_t> zeros(kScr0Bytes, 0);
        check(xpu_memcpy(w8_scr_0->data(), zeros.data(), kScr0Bytes, XPU_HOST_TO_DEVICE));
        std::vector<int8_t> eye(17408, 0);
        for (int i = 0; i < 32; ++i) eye[i * 32 + i] = 1;
        for (int bk = 0; bk < 32; ++bk)
            for (int r = 0; r < 16; ++r)
                eye[1024 + bk * 512 + r * 32 + bk] = 1;
        check(xpu_memcpy(w8_i32->data(), eye.data(), eye.size(), XPU_HOST_TO_DEVICE));
        std::vector<uint32_t> tbl32(256 * 4);
        for (int idx = 0; idx < 256; ++idx) {
            const int si = (idx < 128) ? idx : (idx - 256);
            const int sm = si >> 31;
            const int as = (si ^ sm) - sm;
            uint32_t v[16];
            v[0] = 0;
            int ns = -si;
            if (ns > 127) ns = 127;
            v[8] = (uint32_t)(uint8_t)(int8_t)ns;
            int a = as;
            for (int q = 1; q < 8; ++q) {
                int r = (a + 3 + ((a >> 3) & 1)) >> 3;
                int sv = (r ^ sm) - sm;
                v[q] = (uint32_t)(uint8_t)(int8_t)sv;
                v[16 - q] = (uint32_t)(uint8_t)(int8_t)(-sv);
                a += as;
            }
            tbl32[idx * 4 + 0] = v[0]  | (v[1]  << 8) | (v[2]  << 16) | (v[3]  << 24);
            tbl32[idx * 4 + 1] = v[4]  | (v[5]  << 8) | (v[6]  << 16) | (v[7]  << 24);
            tbl32[idx * 4 + 2] = v[8]  | (v[9]  << 8) | (v[10] << 16) | (v[11] << 24);
            tbl32[idx * 4 + 3] = v[12] | (v[13] << 8) | (v[14] << 16) | (v[15] << 24);
        }
        check(xpu_memcpy(w8_cdnn_lut->data(), tbl32.data(), 4096, XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }

    void ensure_pair_dq() {
        if (w8_pair_lut) return;
        if (!k_dq_pair.code) load_kernel(k_dq_pair, "kunlun-v7-wave60-dequant-ppw8-pair", id, false);
        std::unique_ptr<Buffer> lut(new Buffer(id, 9 * 256 * sizeof(uint32_t)));
        // Signed Q4 pairs. Each entry contains the two slopes (upper
        // halfword) and the rounded intercepts with a low-byte bias.
        std::vector<uint32_t> table(9 * 256);
        for (int row = 0; row < 9; ++row) {
            const int r = row == 8 ? 12 : row;
            auto rounded = [r](int q) {
                const int a = std::abs(q * r);
                const int v = (a + 3 + ((a >> 3) & 1)) >> 3;
                return q < 0 ? -v : v;
            };
            for (int x = 0; x < 256; ++x) {
                const int lo = ((x & 15) ^ 8) - 8, hi = ((x >> 4) ^ 8) - 8;
                const uint32_t slope = uint32_t(lo + hi * 256);
                const uint32_t bias = uint32_t(128 + rounded(lo) + 256 * rounded(hi));
                table[row * 256 + x] = (slope << 16) | (bias & 65535u);
            }
        }
        check(xpu_memcpy(lut->data(), table.data(), table.size() * sizeof(uint32_t), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        w8_pair_lut = std::move(lut);
    }

    const void * get_neox_scales(const CommonQ4Weight * w) {
        const void * src = w->w8_scales_data();
        require(src);
        const uint64_t generation = w->generation();
        NeoxScaleEntry * entry = nullptr;
        for (auto & e : neox_scales_cache) {
            if (e.src == src) { entry = &e; break; }
        }
        if (entry && entry->generation == generation) return entry->buf->data();
        select(id);
        check(xpu_wait());
        std::vector<float> h(4096), p(4096);
        check(xpu_memcpy(h.data(), src, 4096 * sizeof(float), XPU_DEVICE_TO_HOST));
        for (int head = 0; head < 32; ++head) {
            const int off = head * 128;
            for (int j = 0; j < 64; ++j) {
                p[off + j]      = h[off + 2 * j];
                p[off + 64 + j] = h[off + 2 * j + 1];
            }
        }
        if (entry) {
            check(xpu_memcpy(entry->buf->data(), p.data(), 4096 * sizeof(float), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            entry->generation = generation;
            return entry->buf->data();
        }
        std::unique_ptr<Buffer> buf(new Buffer(id, 4096 * sizeof(float)));
        check(xpu_memcpy(buf->data(), p.data(), 4096 * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        const void * ret = buf->data();
        neox_scales_cache.push_back({src, generation, std::move(buf)});
        return ret;
    }

    static constexpr int kFallbackAttnHeads = 8;

    void ensure_s(int S) {
        int need_stride = ((S & 255) == 0) ? (S + 16) : S;
        if (need_stride <= s_cap) return;
        int new_cap = std::max(528, ((need_stride + 255) & ~255) + 16);
        select(id);
        check(xpu_wait());
        // Release prior buffers first to avoid doubling peak HBM while growing.
        k_hsd.reset();
        v_hsd.reset();
        scores.reset();
        mask_tab.reset();
        s_cap = 0;
        k_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        v_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        scores.reset(new Buffer(id, (size_t)kFallbackAttnHeads * 512ULL * new_cap * 4));
        mask_tab.reset(new Buffer(id, 512ULL * new_cap * 4));
        s_cap = new_cap;
    }
};
__attribute__((visibility("hidden"))) void common_q4_release_pp(CommonQ4Workspace::Impl & s);
__attribute__((visibility("hidden"))) void pp_w8_matmul_single(CommonQ4Workspace::Impl & s, int id, void * y, const CommonQ4Weight::Impl & w, const void * input, int m, InputType type);

} // namespace kunlun
