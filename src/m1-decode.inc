// Fast M=1 Decode workspace and async submit API for Kunlun K200 (KL1)
namespace {

static std::atomic<uint64_t> m1_kv_inval_epoch[2]{};
static std::atomic<uint64_t> m1_sig_epoch[2]{1, 1};
void m1_note_sdnn_clobber(int id) { if (id >= 0 && id < 2) m1_sig_epoch[id].fetch_add(1, std::memory_order_relaxed); }



void m1_note_kv_invalidation(int id) {
    if (id >= 0 && id < 2) m1_kv_inval_epoch[id].fetch_add(1, std::memory_order_relaxed);
}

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
    M1L3Buf(int dev, size_t bytes) : id(dev), sz(aligned(bytes)) {
        select(id);
        if (xpu_malloc(&ptr, sz, XPU_MEM_L3) != 0 || !ptr) {
            check(xpu_malloc(&ptr, sz, XPU_MEM_MAIN));
        }
    }
    ~M1L3Buf() { if (ptr) { select(id); xpu_free(ptr); } }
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
    int32_t  out_f16, pad0;
};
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

} // anonymous namespace

struct M1DecodeWorkspace::Impl {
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
    Kernel::Impl k_gu_swiglu_wave60, k_gu_down_wave60, k_gu_pp4, k_down_pp4;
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
                         &k_rope_kv, &k_softmax, &k_flash_kq, &k_flash_pv, &k_flash_attn_fused, &k_gemv_down_u86, &k_gemv_wo_u64, &k_rope_kv_h32, &k_flash_attn_fused_h32, &k_gemv_down_k11008, &k_lmhead_w8, &k_gemv_wave102, &k_gu_swiglu_wave102, &k_rope_flash_attn_h32, &k_gemv_wave60, &k_tp_gemv, &k_tp_gu, &k_gu_swiglu_wave60, &k_gu_down_wave60, &k_qkv1_rms_wave60, &k_rope_fa_wo_h16, &k_gu_pp4, &k_down_pp4, &k_fused_rope_fa_h32, &k_fused_rope_fa_h16, &k_sdnn_rms_pt, &k_lmhead_w8_lf, &k_pack_lf, &k_pack_qkv1, &k_pack_qkv1_tp}) {
            if (k->code) xpu_free(k->code);
        }
    }
};

M1DecodeWorkspace::M1DecodeWorkspace() : impl_(new Impl{}) {}
M1DecodeWorkspace::~M1DecodeWorkspace() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (impl_->id >= 0) { select(impl_->id); xpu_wait(); }
    delete impl_;
}

static void m1_ensure_init(M1DecodeWorkspace::Impl & s, int id) {
    require(id == 0 || id == 1);
    require(s.id == -1 || s.id == id);
    select(id);
    if (s.id == id) return;
    s.id = id;
    load_kernel(s.k_gemv_s96, "kunlun-q4-q8-gemv-super96", id, true);
    load_kernel(s.k_gemv_gen, "kunlun-q4-q8-gemv-gen", id, true);
    load_kernel(s.k_sum_rms,  "kunlun-m1-sum-res-rms-mul-q8", id, false);
    load_kernel(s.k_sum_rms_4cl, "kunlun-m1-sum-res-rms-mul-q8-4cl", id, false);
    load_kernel(s.k_swiglu,   "kunlun-m1-swiglu-q8", id, false);
    load_kernel(s.k_gu_swiglu, "kunlun-gu-swiglu-q8", id, true);
    load_kernel(s.k_quant,    "kunlun-m1-quant-q8", id, false);
    load_kernel(s.k_rope_kv,  "kunlun-m1-rope-kv-qpeak", id, false);
    load_kernel(s.k_softmax,  "kunlun-m1-attn-softmax", id, false);
    load_kernel(s.k_flash_kq, "kunlun-m1-flash-kq", id, true);
    load_kernel(s.k_flash_pv, "kunlun-m1-flash-pv", id, true);
    const char *tp = std::getenv("KUNLUN_TP_W60");
    const bool tp_w60 = !tp || std::strcmp(tp, "0") != 0;
    load_kernel(s.k_flash_attn_fused, tp_w60 ? "kunlun-tp-wave60-fa" : "kunlun-m1-flash-attn-fused", id, true);
    load_kernel(s.k_gemv_down_u86, "kunlun-q4-q8-gemv-down-u86", id, true);
    load_kernel(s.k_gemv_wo_u64, "kunlun-q4-q8-gemv-wo-u64", id, true);
    load_kernel(s.k_rope_kv_h32, "kunlun-m1-rope-kv-qpeak-h32", id, false);
    load_kernel(s.k_flash_attn_fused_h32, "kunlun-m1-flash-attn-fused-h32", id, true);
    load_kernel(s.k_gemv_down_k11008, "kunlun-q4-q8-gemv-down-k11008", id, true);
    load_kernel(s.k_lmhead_w8, "kunlun-lmhead-w8-m1", id, true);
    load_kernel(s.k_gemv_wave102, "kunlun-q4-q8-gemv-wave102", id, true);
    load_kernel(s.k_gu_swiglu_wave102, "kunlun-gu-swiglu-q8-wave102", id, true);
    load_kernel(s.k_rope_flash_attn_h32, "kunlun-m1-rope-flash-attn-h32", id, true);
    if (tp_w60) {
        load_kernel(s.k_tp_gemv,"kunlun-tp-wave60-gemv",id,true);
        load_kernel(s.k_tp_gu,"kunlun-tp-wave60-gu",id,true);
        s.tp_cfgs.reset(new M1L3Buf(id,320*256));
    }
    load_kernel(s.k_gemv_wave60, "kunlun-q4-q8-gemv-wave60", id, true);
    load_kernel(s.k_down_pp4, "kunlun-down-q8-pp4", id, true);
    load_kernel(s.k_gu_pp4, "kunlun-gu-swiglu-q8-pp4", id, true);
    load_kernel(s.k_gu_swiglu_wave60, "kunlun-gu-swiglu-q8-wave60", id, true);
    load_kernel(s.k_gu_down_wave60, "kunlun-gu-down-wave60", id, true);
    load_kernel(s.k_qkv1_rms_wave60, "kunlun-qkv1-rms-wave60", id, true);
    load_kernel(s.k_rope_fa_wo_h16, "kunlun-rope-fa-wo-h16", id, true);
    load_kernel(s.k_pack_qkv1_tp, "kunlun-m1-pack-qkv1-tp", id, false);
    load_kernel(s.k_fused_rope_fa_h32, "kunlun-m1-fused-rope-fa-h32", id, true);
    load_kernel(s.k_fused_rope_fa_h16, "kunlun-m1-fused-rope-fa-h16", id, true);
    load_kernel(s.k_sdnn_rms_pt, "kunlun-sdnn-rms-pt", id, true);
    load_kernel(s.k_lmhead_w8_lf, "kunlun-lmhead-w8-lf", id, true);
    for (int i = 0; i < 2; ++i) {
        s.act_q[i].reset(new M1L3Buf(id, aligned(16384)));
        s.act_s[i].reset(new M1L3Buf(id, aligned(2048)));
        s.gate_buf[i].reset(new M1L3Buf(id, aligned(16384 * 4)));
    }
    s.peer_recv.reset(new Buffer(id, aligned(16384 * 4)));
    s.partial_buf.reset(new Buffer(id, aligned(16384 * 4)));
    s.lm_peer_buf.reset(new Buffer(id, aligned(16384 * 4)));
    s.q_f16.reset(new M1L3Buf(id, aligned(32 * 128 * 4)));
    s.q_ranges.reset(new M1L3Buf(id, aligned(32 * 8 * 4)));
    s.attn_scores.reset(new M1L3Buf(id, aligned(32 * 1024 * 4)));
    s.rope_cfgs.reset(new M1L3Buf(id, aligned(64 * 128)));
    s.kv_peaks.reset(new M1L3Buf(id, aligned(64 * 512)));
    s.rms_scratch.reset(new M1L3Buf(id, aligned(256 + 4 * 4096)));
    s.w60_cfgs.reset(new M1L3Buf(id, aligned(328 * 256)));
    s.w60_bar.reset(new M1L3Buf(id, 256));
    s.rfa_bar.reset(new M1L3Buf(id, 512));
    s.gu_bar.reset(new M1L3Buf(id, 512));
    s.l3_partial.reset(new M1L3Buf(id, aligned(4096 * 4)));
    s.l3_res[0].reset(new M1L3Buf(id, aligned(4096 * 4)));
    s.l3_res[1].reset(new M1L3Buf(id, aligned(4096 * 4)));
    s.l3_norm_w.reset(new M1L3Buf(id, aligned(65 * 4096 * 4)));
    {
        uint32_t z128[128] = {};
        check(xpu_memcpy(s.w60_bar->data(), z128, 256, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.rfa_bar->data(), z128, 512, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.gu_bar->data(), z128, 512, XPU_HOST_TO_DEVICE));
    }
    s.w60_tags.reset(new Buffer(id, aligned(2048 * 16 * 4)));
    {
        std::vector<float> tags(2048 * 16, 0.0f);
        for (int i = 0; i < 2048; ++i) for (int j = 0; j < 4; ++j) tags[i * 16 + j] = (float)i;
        check(xpu_memcpy(s.w60_tags->data(), tags.data(), tags.size() * 4, XPU_HOST_TO_DEVICE));
    }
    { std::vector<float> z(64 * 128, 0.0f); check(xpu_memcpy(s.kv_peaks->data(), z.data(), z.size() * 4, XPU_HOST_TO_DEVICE)); check(xpu_wait()); }
    {
        std::vector<float> kt(512 * 16), bt(512 * 16);
        for (int i = 0; i < 512; ++i) {
            double x0 = i / 32.0, x1 = (i + 1) / 32.0;
            double y0 = std::tanh(x0), y1 = std::tanh(x1);
            double kv = (y1 - y0) / (x1 - x0), bv = y0 - kv * x0;
            for (int l = 0; l < 16; ++l) { kt[i * 16 + l] = (float)kv; bt[i * 16 + l] = (float)bv; }
        }
        s.i16_ident.reset(new M1L3Buf(id, 1024));
        {
            std::vector<int8_t> eye(1024, 0);
            for (int r = 0; r < 16; ++r) {
                eye[r * 32 + r] = 1;
                eye[512 + r * 32 + 16 + r] = 1;
            }
            check(xpu_memcpy(s.i16_ident->data(), eye.data(), 1024, XPU_HOST_TO_DEVICE));
        }
        s.sig_ktbl.reset(new M1L3Buf(id, 32768));
        s.sig_btbl.reset(new M1L3Buf(id, 32768));
        check(xpu_memcpy(s.sig_ktbl->data(), kt.data(), 32768, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.sig_btbl->data(), bt.data(), 32768, XPU_HOST_TO_DEVICE));
        std::vector<float> mt(32 * 32, 0.0f);
        for (int r = 0; r < 32; ++r) {
            int vr = (r == 0) ? 32 : r;
            for (int j = vr; j < 32; ++j) mt[r * 32 + j] = -1000.0f;
        }
        s.attn_mask_tab.reset(new M1L3Buf(id, 4096));
        check(xpu_memcpy(s.attn_mask_tab->data(), mt.data(), 4096, XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }
}

static void m1_ensure_cos_sin(M1DecodeWorkspace::Impl & s, int id, int min_s, float freq_base, float freq_scale) {
    int need_s = std::max(4096, min_s);
    if (s.cos_sin_tab && s.cos_sin_max_s >= need_s &&
        s.cos_sin_freq_base == freq_base && s.cos_sin_freq_scale == freq_scale) return;
    std::vector<float> host((size_t)need_s * 128);
    const double fb = (double)freq_base;
    const double fs = (double)freq_scale;
    for (int t = 0; t < need_s; ++t) {
        double p = (double)t * fs;
        for (int j = 0; j < 64; ++j) {
            double theta = p * std::pow(fb, -2.0 * (double)j / 128.0);
            host[(size_t)t * 128 + j * 2 + 0] = (float)std::cos(theta);
            host[(size_t)t * 128 + j * 2 + 1] = (float)std::sin(theta);
        }
    }
    std::vector<float> host_split(128 * 128);
    for (int t = 0; t < 128 && t < need_s; ++t) {
        for (int j = 0; j < 64; ++j) {
            host_split[(size_t)t * 128 + j]      = host[(size_t)t * 128 + j * 2 + 0];
            host_split[(size_t)t * 128 + 64 + j] = host[(size_t)t * 128 + j * 2 + 1];
        }
    }
    select(id);
    s.cos_sin_tab.reset(new M1L3Buf(id, aligned(host.size() * sizeof(float))));
    check(xpu_memcpy(s.cos_sin_tab->data(), host.data(), host.size() * sizeof(float), XPU_HOST_TO_DEVICE));
    s.cos_sin_split.reset(new M1L3Buf(id, aligned(host_split.size() * sizeof(float))));
    check(xpu_memcpy(s.cos_sin_split->data(), host_split.data(), host_split.size() * sizeof(float), XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    s.cos_sin_max_s = need_s;
    s.cos_sin_freq_base = freq_base;
    s.cos_sin_freq_scale = freq_scale;
}

bool m1_v7_weight_ready(const CommonQ4Weight & w, bool * super96) {
    if (!w.v7_ready()) return false;
    if (super96) *super96 = w.v7_super96();
    return true;
}

// Single-device FFN only. The TP and attention callers still require V7.
bool m1_1pd_ffn_ready(const CommonQ4Weight & g, const CommonQ4Weight & u, const CommonQ4Weight & d) {
    if (g.info().k != 4096 || g.info().n != 11008 || u.info().k != 4096 || u.info().n != 11008 ||
        d.info().k != 11008 || d.info().n != 4096) return false;
    if (g.v7_ready() && u.v7_ready() && d.v7_ready()) return true;
    const bool gu = (g.pp_w4_ready() && u.pp_w4_ready()) || (g.v7_wave60() && u.v7_wave60());
    return gu && (d.pp_w4_ready() || d.v7_wave60());
}

void * m1_peer_recv_buffer(M1DecodeWorkspace & ws, int id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    m1_ensure_init(*ws.impl_, id);
    return ws.impl_->peer_recv->data();
}

void * m1_gate_buf(M1DecodeWorkspace & ws, int id, int which) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    m1_ensure_init(*ws.impl_, id);
    return ws.impl_->gate_buf[which & 1]->data();
}

void m1_quant_q8_submit(M1DecodeWorkspace & ws, int id, const void * x, int n, int slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    select(id);
    void * aq = s.act_q[slot & 1]->data();
    void * as = s.act_s[slot & 1]->data();
    size_t off = 0;
    for (const void * p : {(const void *)&aq, (const void *)&as, (const void *)&x}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&n, 4, off));
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(s.k_quant.fn));
}

// TP inputs normally carry one scale per 32 elements. The fused gate/up
// writes four scales for the four padded 1408-column partitions instead.
static void m1_tp_wave(M1DecodeWorkspace::Impl &s, void *y0,void *y1,void *y2,
        const CommonQ4Weight *w0,const CommonQ4Weight *w1,const CommonQ4Weight *w2,
        int count,int slot,bool grouped=false,const M1Wave60CfgDev *rms=nullptr) {
    M1Wave60CfgDev c{};
    void *y[]={y0,y1,y2};
    const CommonQ4Weight *w[]={w0,w1,w2};
    for(int i=0;i<count;++i) {
        require(w[i] && w[i]->v7_wave60());
        c.y[i]=(uintptr_t)y[i]; c.w[i]=(uintptr_t)w[i]->data(); c.ws[i]=(uintptr_t)w[i]->v7_ws_cl_data();
    }
    c.nmat=count; c.k_val=w0->info().k; c.n_per_mat=w0->info().n;
    c.act_q=(uintptr_t)s.act_q[slot&1]->data(); c.act_s4=(uintptr_t)s.act_s[slot&1]->data();
    c.i16_ident=(uintptr_t)s.i16_ident->data(); c.tags=(uintptr_t)s.w60_tags->data();
    c.act_s_groups=grouped?4:0;
    if (rms) {
        c.res_out=rms->res_out; c.partial=rms->partial; c.residual=rms->residual;
        c.norm_w=rms->norm_w; c.eps=rms->eps; c.rms_scratch=(uintptr_t)s.rms_scratch->data();
        c.act_s4=(uintptr_t)s.peer_recv->data(); c.rms_enable=3;
    }
    void *cfg=s.tp_desc(c), *nil=nullptr, *bar=s.w60_bar->data();
    uint32_t zero_seq=0;
    check(xpu_launch_argument_set(&cfg,8,0));
    check(xpu_launch_argument_set(&nil,8,8));
    check(xpu_launch_argument_set(&bar,8,16));
    check(xpu_launch_argument_set(&zero_seq,4,24));
    check(xpu_launch_config(4,8));
    check(xpu_launch_async((grouped||rms)?s.k_gemv_wave60.fn:s.k_tp_gemv.fn));
}

void m1_gemv_submit(M1DecodeWorkspace & ws, int id, void * y0, void * y1, void * y2,
                    const CommonQ4Weight * w0, const CommonQ4Weight * w1, const CommonQ4Weight * w2,
                    int n_mats, int act_slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    require(n_mats >= 1 && n_mats <= 3 && w0 && w0->v7_ready());
    const auto a = w0->info();
    if (w0->v7_wave60() && s.tp_cfgs && (a.k==2048 || a.k==5504 || a.n==2048 || a.n==5504)) {
        check(xpu_set_device(s.id));
        m1_tp_wave(s,y0,y1,y2,w0,w1,w2,n_mats,act_slot);
        return;
    }
    if (w0->v7_wave102()) {
        select(id);
        const void * W0 = w0->data(), * W1 = (n_mats >= 2 && w1) ? w1->data() : nullptr, * W2 = (n_mats >= 3 && w2) ? w2->data() : nullptr;
        const void * ws0 = w0->w8_scales_data(), * ws1 = (n_mats >= 2 && w1) ? w1->w8_scales_data() : nullptr, * ws2 = (n_mats >= 3 && w2) ? w2->w8_scales_data() : nullptr;
        const void * aq = s.act_q[act_slot & 1]->data(), * as = s.act_s[act_slot & 1]->data();
        int n_val = a.n, k_val = a.k;
        size_t off = 0;
        const void * eye = s.i16_ident->data();
        for (const void * p : {(const void *)&y0, (const void *)&y1, (const void *)&y2,
                               (const void *)&W0, (const void *)&W1, (const void *)&W2,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&ws0, (const void *)&ws1, (const void *)&ws2, (const void *)&eye}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_val, 4, off)); off += 4;
        check(xpu_launch_argument_set(&k_val, 4, off)); off += 4;
        check(xpu_launch_argument_set(&n_mats, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gemv_wave102.fn));
        return;
    }
    const bool use_s96 = w0->v7_super96();
    const void * W0 = w0->data();
    const void * ws0 = w0->w8_scales_data();
    if (n_mats == 1 && !use_s96 && a.n == 4096 && (a.k == 5504 || a.k == 2048)) {
        const void * aq = s.act_q[act_slot & 1]->data();
        const void * as = s.act_s[act_slot & 1]->data();
        int n_val = a.n;
        select(id);
        size_t off = 0;
        for (const void * p : {(const void *)&y0, (const void *)&W0, (const void *)&aq, (const void *)&as, (const void *)&ws0}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_val, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(a.k == 5504 ? s.k_gemv_down_u86.fn : s.k_gemv_wo_u64.fn));
        matmuls[id] += 1;
        return;
    }
    const void * W1 = (n_mats >= 2 && w1) ? w1->data() : nullptr;
    const void * W2 = (n_mats >= 3 && w2) ? w2->data() : nullptr;
    const void * ws1 = (n_mats >= 2 && w1) ? w1->w8_scales_data() : nullptr;
    const void * ws2 = (n_mats >= 3 && w2) ? w2->w8_scales_data() : nullptr;
    const void * aq = s.act_q[act_slot & 1]->data();
    const void * as = s.act_s[act_slot & 1]->data();
    select(id);
    size_t off = 0;
    for (const void * p : {(const void *)&y0, (const void *)&y1, (const void *)&y2,
                           (const void *)&W0, (const void *)&W1, (const void *)&W2,
                           (const void *)&aq, (const void *)&as,
                           (const void *)&ws0, (const void *)&ws1, (const void *)&ws2}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    int n_val = a.n, k_val = a.k;
    check(xpu_launch_argument_set(&n_mats, 4, off)); off += 4;
    check(xpu_launch_argument_set(&n_val, 4, off)); off += 4;
    if (!use_s96) {
        check(xpu_launch_argument_set(&k_val, 4, off)); off += 4;
    }
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(use_s96 ? s.k_gemv_s96.fn : s.k_gemv_gen.fn));
    matmuls[id] += n_mats;
}

void m1_sum_res_rms_mul_q8_submit(M1DecodeWorkspace & ws, int id,
                                  void * res_out, void * norm_out,
                                  const void * partial, const void * peer,
                                  const void * residual, const void * norm_w,
                                  float eps, bool write_q8, int act_slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    select(id);
    if (s.pending_w60_cfg) {
        void * cfg1 = s.pending_w60_cfg;
        s.pending_w60_cfg = nullptr;
        void * cfg2 = nullptr;
        void * bar = s.w60_bar->data();
        uint32_t zero_seq = 0;
        check(xpu_launch_argument_set(&cfg1, 8, 0));
        check(xpu_launch_argument_set(&cfg2, 8, 8));
        check(xpu_launch_argument_set(&bar,  8, 16));
        check(xpu_launch_argument_set(&zero_seq, 4, 24));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gemv_wave60.fn));
    }
    if (s.l3_partial_live && s.partial_buf && partial == s.partial_buf->data()) partial = s.l3_partial->data();
    if (residual) {
        if (residual == s.l3_res_hbm[0]) residual = s.l3_res[0]->data();
        else if (residual == s.l3_res_hbm[1]) residual = s.l3_res[1]->data();
    }
    void * aq = write_q8 ? s.act_q[act_slot & 1]->data() : nullptr;
    void * as = write_q8 ? s.act_s[act_slot & 1]->data() : nullptr;
    size_t off = 0;
    for (const void * p : {(const void *)&res_out, (const void *)&norm_out,
                           (const void *)&aq, (const void *)&as,
                           (const void *)&partial, (const void *)&peer,
                           (const void *)&residual, (const void *)&norm_w}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&eps, 4, off));
    const bool safe_4cl = !res_out || (res_out != partial && res_out != peer && res_out != residual);
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
}

void m1_swiglu_q8_submit(M1DecodeWorkspace & ws, int id, const void * gate, const void * up, int n, int act_slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    select(id);
    void * aq = s.act_q[act_slot & 1]->data();
    void * as = s.act_s[act_slot & 1]->data();
    size_t off = 0;
    for (const void * p : {(const void *)&aq, (const void *)&as, (const void *)&gate, (const void *)&up}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&n, 4, off));
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(s.k_swiglu.fn));
    if(s.tp_cfgs) s.sig_loaded=false;
}

void m1_attn_submit(M1DecodeWorkspace & ws, int id, int layer_idx,
                    void * attn_out, void * k_cache, void * v_cache,
                    const void * q_in, const void * k_in, const void * v_in,
                    const void * pos_ptr, int pos_host, int kv_stride_elems,
                    float scale, float freq_base, float freq_scale,
                    bool write_wo_q8, int wo_slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    require(layer_idx >= 0 && layer_idx < 64 && pos_host >= 0 && pos_host < 1024);
    m1_ensure_cos_sin(s, id, pos_host + 16, freq_base, freq_scale);
    select(id);

    auto & ls = s.layers[layer_idx];
    void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
    void * v_peaks_ptr = (char *)peaks_ptr + 256;
    const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
    int reset_peaks = 0;

    if (pos_host == 0) {
        reset_peaks = 1;
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
        // Seed KV peaks ONCE from existing prefix [0 .. pos_host-1] (e.g. first decode token after PP!)
        if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
        const int prefix_elems = pos_host * kv_stride_elems;
        { float z128[128] = {}; check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE)); }
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
        m1_note_sdnn_clobber(id);
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    }

    M1RopeKvCfgDevice cfg{};
    cfg.q_f16 = (unsigned long long)(uintptr_t)s.q_f16->data();
    cfg.q_ranges = (unsigned long long)(uintptr_t)s.q_ranges->data();
    cfg.k_cache = (unsigned long long)(uintptr_t)k_cache;
    cfg.v_cache = (unsigned long long)(uintptr_t)v_cache;
    cfg.peaks = (unsigned long long)(uintptr_t)peaks_ptr;
    cfg.q_in = (unsigned long long)(uintptr_t)q_in;
    cfg.k_in = (unsigned long long)(uintptr_t)k_in;
    cfg.v_in = (unsigned long long)(uintptr_t)v_in;
    cfg.cos_sin_tab = (unsigned long long)(uintptr_t)s.cos_sin_tab->data();
    cfg.pos_ptr = (unsigned long long)(uintptr_t)pos_ptr;
    cfg.pos_arg = (pos_ptr != nullptr) ? 0 : pos_host;
    cfg.kv_stride_elems = kv_stride_elems;
    cfg.reset_peaks = reset_peaks;
    cfg.pad = 0;

    void * d_cfg = (char *)s.rope_cfgs->data() + (size_t)layer_idx * 128;
    if (!ls.cfg_valid || std::memcmp(&ls.last_cfg, &cfg, sizeof(cfg)) != 0) {
        check(xpu_memcpy(d_cfg, &cfg, sizeof(cfg), XPU_HOST_TO_DEVICE));
        ls.last_cfg = cfg;
        ls.cfg_valid = true;
    }

    // 1. RoPE Q/K + Q->F16 + q_ranges + KV write + incremental peak update
    check(xpu_launch_argument_set(&d_cfg, 8, 0));
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(s.k_rope_kv.fn));

    if (attn_out == nullptr && write_wo_q8) {
        const int s_aligned = ((pos_host + 1 + 31) / 32) * 32;
        const int kv_stride_bytes = kv_stride_elems * 2;
        const int rem = (pos_host + 1) & 31;
        void * aq_out = s.act_q[wo_slot & 1]->data();
        void * as_out = s.act_s[wo_slot & 1]->data();
        const void * qf = s.q_f16->data();
        const void * qr = s.q_ranges->data();
        const void * mrow = (const char *)s.attn_mask_tab->data() + (size_t)rem * 128;
        void * scr = s.attn_scores->data();
        const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
        const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
        const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
        if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
        size_t off = 0;
        for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                               (const void *)&k_cache, (const void *)&v_cache,
                               (const void *)&qf, (const void *)&peaks_ptr, (const void *)&v_peaks_ptr,
                               (const void *)&qr, (const void *)&mrow, (const void *)&scr,
                               (const void *)&kt_ptr, (const void *)&bt_ptr}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
        check(xpu_launch_argument_set(&kv_stride_bytes, 4, off)); off += 4;
        check(xpu_launch_argument_set(&scale, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_flash_attn_fused.fn));
        return;
    }
    const int s_aligned = ((pos_host + 1 + 31) / 32) * 32;
    const int kv_stride_bytes = kv_stride_elems * 2;
    void * sc = s.attn_scores->data();
    void * qf = s.q_f16->data();
    void * qr = s.q_ranges->data();

    // 2. SDNN KQ
    size_t off = 0;
    for (const void * p : {(const void *)&sc, (const void *)&k_cache, (const void *)&qf,
                           (const void *)&peaks_ptr, (const void *)&qr}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
    check(xpu_launch_argument_set(&kv_stride_bytes, 4, off));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_flash_kq.fn));

    // 3. Causal FP32 Softmax (in-place on sc)
    off = 0;
    for (const void * p : {(const void *)&sc, (const void *)&sc, (const void *)&pos_ptr}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&pos_host, 4, off)); off += 4;
    check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
    check(xpu_launch_argument_set(&scale, 4, off));
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(s.k_softmax.fn));

    // 4. SDNN PV (4-head contiguous 1024B DMA + fused hardware Q8_0 output for WO!)
    void * wo_aq = write_wo_q8 ? s.act_q[wo_slot & 1]->data() : nullptr;
    void * wo_as = write_wo_q8 ? s.act_s[wo_slot & 1]->data() : nullptr;
    off = 0;
    for (const void * p : {(const void *)&attn_out, (const void *)&wo_aq, (const void *)&wo_as,
                           (const void *)&v_cache, (const void *)&sc, (const void *)&v_peaks_ptr}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
    check(xpu_launch_argument_set(&kv_stride_bytes, 4, off));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_flash_pv.fn));
}

void * m1_partial_buf(M1DecodeWorkspace & ws, int id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    m1_ensure_init(*ws.impl_, id);
    return ws.impl_->partial_buf->data();
}

void m1_peer_copy_direct(int dst, void * dp, int src, const void * sp, size_t bytes) {
    // Thread-safe lock-free direct P2P copy into non-KV scratch (e.g. m1_peer_recv_buffer)!
    // Push runs on the producer thread. Keep its PD selected for the next
    // launch/wait. The peer API takes both endpoints explicitly.
    check(xpu_set_device(src));
    check(xpu_memcpy_peer(dst, dp, src, sp, bytes));
}

void m1_wait_device(int id) {
    check(xpu_set_device(id));
    check(xpu_wait());
}

// Lock-free helper to launch a single GEMV on an already-selected device/workspace
static inline void m1_gemv_launch_unlocked(
    M1DecodeWorkspace::Impl & s, void * y0, void * y1, void * y2,
    const CommonQ4Weight * w0, const CommonQ4Weight * w1, const CommonQ4Weight * w2,
    int n_mats, int act_slot)
{
    const auto a = w0->info();
    if (w0->v7_wave60() && s.tp_cfgs && (a.k==2048 || a.k==5504 || a.n==2048 || a.n==5504)) {
        check(xpu_set_device(s.id));
        m1_tp_wave(s,y0,y1,y2,w0,w1,w2,n_mats,act_slot);
        return;
    }
    if (w0->v7_wave102()) {
        const void * W0 = w0->data(), * W1 = (n_mats >= 2 && w1) ? w1->data() : nullptr, * W2 = (n_mats >= 3 && w2) ? w2->data() : nullptr;
        const void * ws0 = w0->w8_scales_data(), * ws1 = (n_mats >= 2 && w1) ? w1->w8_scales_data() : nullptr, * ws2 = (n_mats >= 3 && w2) ? w2->w8_scales_data() : nullptr;
        const void * aq = s.act_q[act_slot & 1]->data(), * as = s.act_s[act_slot & 1]->data();
        int n_val = a.n, k_val = a.k;
        size_t off = 0;
        const void * eye = s.i16_ident->data();
        for (const void * p : {(const void *)&y0, (const void *)&y1, (const void *)&y2,
                               (const void *)&W0, (const void *)&W1, (const void *)&W2,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&ws0, (const void *)&ws1, (const void *)&ws2, (const void *)&eye}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_val, 4, off)); off += 4;
        check(xpu_launch_argument_set(&k_val, 4, off)); off += 4;
        check(xpu_launch_argument_set(&n_mats, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gemv_wave102.fn));
        return;
    }
    const bool use_s96 = w0->v7_super96();
    const void * W0 = w0->data();
    const void * ws0 = w0->w8_scales_data();
    if (n_mats == 1 && !use_s96 && a.n == 4096 && (a.k == 5504 || a.k == 2048)) {
        const void * aq = s.act_q[act_slot & 1]->data();
        const void * as = s.act_s[act_slot & 1]->data();
        int n_val = a.n;
        size_t off = 0;
        for (const void * p : {(const void *)&y0, (const void *)&W0, (const void *)&aq, (const void *)&as, (const void *)&ws0}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_val, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(a.k == 5504 ? s.k_gemv_down_u86.fn : s.k_gemv_wo_u64.fn));
        return;
    }
    const void * W1 = (n_mats >= 2 && w1) ? w1->data() : nullptr;
    const void * W2 = (n_mats >= 3 && w2) ? w2->data() : nullptr;
    const void * ws1 = (n_mats >= 2 && w1) ? w1->w8_scales_data() : nullptr;
    const void * ws2 = (n_mats >= 3 && w2) ? w2->w8_scales_data() : nullptr;
    const void * aq = s.act_q[act_slot & 1]->data();
    const void * as = s.act_s[act_slot & 1]->data();
    size_t off = 0;
    for (const void * p : {(const void *)&y0, (const void *)&y1, (const void *)&y2,
                           (const void *)&W0, (const void *)&W1, (const void *)&W2,
                           (const void *)&aq, (const void *)&as,
                           (const void *)&ws0, (const void *)&ws1, (const void *)&ws2}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    int n_val = a.n, k_val = a.k;
    check(xpu_launch_argument_set(&n_mats, 4, off)); off += 4;
    check(xpu_launch_argument_set(&n_val, 4, off)); off += 4;
    if (!use_s96) {
        check(xpu_launch_argument_set(&k_val, 4, off)); off += 4;
    }
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(use_s96 ? s.k_gemv_s96.fn : s.k_gemv_gen.fn));
}


static void m1_ensure_qkv1_tp_wave60(
    Kernel::Impl & kernel, M1LayerState & ls, int id,
    const CommonQ4Weight & wq, const CommonQ4Weight & wk, const CommonQ4Weight & wv)
{
    const uint64_t g0 = wq.generation();
    const uint64_t g1 = wk.generation();
    const uint64_t g2 = wv.generation();
    if (ls.qkv1_w && ls.qkv1_ws_cl &&
        ls.qkv1_generation[0] == g0 && ls.qkv1_generation[1] == g1 && ls.qkv1_generation[2] == g2) return;
    select(id);
    load_kernel(kernel, "kunlun-m1-pack-qkv1-tp", id);
    ls.qkv1_w.reset(new Buffer(id, 52ULL * 8 * 32768));
    ls.qkv1_ws_cl.reset(new Buffer(id, 6144 * sizeof(float)));
    native_launch(kernel, {native_arg(ls.qkv1_w->data()), native_arg(ls.qkv1_ws_cl->data()),
                           native_arg(wq.data()), native_arg(wk.data()), native_arg(wv.data()),
                           native_arg(wq.v7_ws_cl_data()), native_arg(wk.v7_ws_cl_data()),
                           native_arg(wv.v7_ws_cl_data())}, 16);
    check(xpu_wait());
    ls.qkv1_generation[0] = g0; ls.qkv1_generation[1] = g1; ls.qkv1_generation[2] = g2;
    ls.qkv_valid = false;
}


void m1_prepare_qkv1_tp(M1DecodeWorkspace & ws, int id, int layer_idx,
                        const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv) {
    if (!wq || !wk || !wv || !wq->v7_wave60() || !wk->v7_wave60() || !wv->v7_wave60()) return;
    if (wq->info().n != 2048 || wq->info().k != 4096 || wk->info().n != 2048 || wv->info().n != 2048) return;
    if (layer_idx < 0 || layer_idx >= 64) return;
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    m1_ensure_qkv1_tp_wave60(s.k_pack_qkv1_tp, s.layers[layer_idx], id, *wq, *wk, *wv);
    m1_note_sdnn_clobber(id);
}

void m1_submit_attn_group(M1DecodeWorkspace & ws, int id, int layer_idx,
                          void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                          const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                          void * k_cache, void * v_cache, const void * pos_ptr, int pos_host, int kv_stride_elems,
                          float scale, float freq_base, float freq_scale,
                          void * wo_out, const CommonQ4Weight * wwo,
                          const void * peer_override, uint32_t expect_seq, uint32_t out_seq)
{
    auto & s = *ws.impl_;
    if (s.id != id || !s.cos_sin_tab || s.cos_sin_max_s < pos_host + 16 ||
        s.cos_sin_freq_base != freq_base || s.cos_sin_freq_scale != freq_scale) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
        m1_ensure_cos_sin(s, id, pos_host + 16, freq_base, freq_scale);
    }
    check(xpu_set_device(id));

    // 1. SUM + RES + RMS + MUL + Q8_0 (norm_out = nullptr; skip unused F32 norm write!)
    const void * peer = peer_override ? peer_override : s.peer_recv->data();
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    static const bool env_rms = []() { const char * e = std::getenv("KUNLUN_TP_RMS"); return !e || std::strcmp(e, "0") != 0; }();
    const void * peer_eff = (partial != nullptr) ? peer : nullptr;
    const bool safe_res = (res_out == nullptr) || (res_out != residual && res_out != partial && res_out != peer_eff);
    const bool fused = wq->v7_wave60() && safe_res && env_rms;
    if (!fused) {
        size_t off = 0;
        for (const void * p : {(const void *)&res_out, (const void *)&nullp,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&partial, (const void *)&peer,
                               (const void *)&residual, (const void *)&norm_w}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&eps, 4, off));
        const bool safe_4cl = !res_out || (res_out != partial && res_out != peer && res_out != residual);
        check(xpu_launch_config(4, 16));
        check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
    }

    static const bool env_pk = (std::getenv("TP_PROF_KERN") != nullptr);
    const bool pk = (id == 0 && env_pk);
    static double pk_t[10]{}; static int pk_n[10]{};
    struct PkDump { ~PkDump(){ if(env_pk) for(int i=0;i<10;++i) if(pk_n[i]) std::fprintf(stderr,"[M1_KERN %d] cnt=%d avg=%.1fus tot=%.2fms\n",i,pk_n[i],pk_t[i]/pk_n[i],pk_t[i]/1000.0); } };
    static PkDump pkd; (void)pkd;
    auto pk_mark = [&](int slot, std::chrono::steady_clock::time_point &t0){
        if(!pk) return; check(xpu_wait()); auto t1=std::chrono::steady_clock::now();
        pk_t[slot] += std::chrono::duration<double,std::micro>(t1-t0).count(); pk_n[slot]++; t0=t1;
    };
    auto pk_t0 = pk ? (check(xpu_wait()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
    // 2. QKV + RoPE+FA + WO fast path (QKV1 1x6144 + fused-rope-fa-h16 + WO grp=1)
    char * qkv_tmp = (char *)s.gate_buf[0]->data();
    void * q_tmp = qkv_tmp + 0;
    void * k_tmp = qkv_tmp + 8192;
    void * v_tmp = qkv_tmp + 16384;
    auto & ls = s.layers[layer_idx];
    const int s_aligned_fast = ((pos_host + 1 + 31) / 32) * 32;
    static const bool env_f16 = []() { const char * e = std::getenv("KUNLUN_TP_FUSED_H16"); return !e || std::strcmp(e, "0") != 0; }();
    static const bool env_qkv1 = []() { const char * e = std::getenv("KUNLUN_TP_QKV1"); return !e || std::strcmp(e, "0") != 0; }();
    static const bool env_qkv1_ded = []() { const char * e = std::getenv("KUNLUN_TP_QKV1_DED"); return !e || std::strcmp(e, "0") != 0; }();
    static const bool env_rfw = []() { const char * e = std::getenv("KUNLUN_TP_RFW"); return !e || std::strcmp(e, "0") != 0; }();
    const bool use_fused_h16 = fused && wwo->v7_wave60() &&
        wq->info().n == 2048 && wq->info().k == 4096 && wk->info().n == 2048 && wv->info().n == 2048 &&
        s_aligned_fast <= 2048 && env_f16;

    if (use_fused_h16) {
        const bool use_qkv1 = env_qkv1 &&
            ls.qkv1_w && ls.qkv1_ws_cl &&
            ls.qkv1_generation[0] == wq->generation() && ls.qkv1_generation[1] == wk->generation() && ls.qkv1_generation[2] == wv->generation();
        const bool use_qkv1_ded = use_qkv1 && env_qkv1_ded;
        const bool use_rfw = use_qkv1_ded && s_aligned_fast <= 128 &&
            wwo->info().n == 4096 && wwo->info().k == 2048 && env_rfw;
        void * qcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 0) * 256ULL;
        if (use_qkv1_ded) {
            M1Qkv1RmsCfgDev qcfg{};
            qcfg.y_qkv = (uint64_t)(uintptr_t)q_tmp;
            qcfg.w_qkv = (uint64_t)(uintptr_t)ls.qkv1_w->data();
            qcfg.ws_qkv = (uint64_t)(uintptr_t)ls.qkv1_ws_cl->data();
            qcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            qcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            qcfg.res_out = (uint64_t)(uintptr_t)res_out;
            qcfg.partial = (uint64_t)(uintptr_t)partial;
            qcfg.peer = (uint64_t)(uintptr_t)peer_eff;
            qcfg.residual = (uint64_t)(uintptr_t)residual;
            qcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
            qcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
            qcfg.eps = eps;
            qcfg.n_val = 6144;
            qcfg.k_val = 4096;
            qcfg.pad0 = use_rfw ? 1 : 0;
            if (!ls.qkv1_cfg_valid || std::memcmp(&ls.last_qkv1_cfg, &qcfg, sizeof(qcfg)) != 0) {
                check(xpu_memcpy(qcfg_dev, &qcfg, sizeof(qcfg), XPU_HOST_TO_DEVICE));
                ls.last_qkv1_cfg = qcfg; ls.qkv1_cfg_valid = true; ls.qkv_valid = false;
            }
            check(xpu_launch_argument_set(&qcfg_dev, 8, 0));
            check(xpu_launch_argument_set(&expect_seq, 4, 8));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_qkv1_rms_wave60.fn));
        } else {
            M1Wave60CfgDev qcfg{};
            if (use_qkv1) {
                qcfg.y[0] = (uint64_t)(uintptr_t)q_tmp;
                qcfg.w[0] = (uint64_t)(uintptr_t)ls.qkv1_w->data();
                qcfg.ws[0] = (uint64_t)(uintptr_t)ls.qkv1_ws_cl->data();
                qcfg.n_per_mat = 6144;
                qcfg.nmat = 1;
            } else {
                qcfg.y[0] = (uint64_t)(uintptr_t)q_tmp; qcfg.y[1] = (uint64_t)(uintptr_t)k_tmp; qcfg.y[2] = (uint64_t)(uintptr_t)v_tmp;
                qcfg.w[0] = (uint64_t)(uintptr_t)wq->data(); qcfg.w[1] = (uint64_t)(uintptr_t)wk->data(); qcfg.w[2] = (uint64_t)(uintptr_t)wv->data();
                qcfg.ws[0] = (uint64_t)(uintptr_t)wq->v7_ws_cl_data(); qcfg.ws[1] = (uint64_t)(uintptr_t)wk->v7_ws_cl_data(); qcfg.ws[2] = (uint64_t)(uintptr_t)wv->v7_ws_cl_data();
                qcfg.n_per_mat = 2048;
                qcfg.nmat = 3;
            }
            qcfg.act_q = (uint64_t)(uintptr_t)aq;
            qcfg.act_s4 = (uint64_t)(uintptr_t)peer_eff;
            qcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            qcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            qcfg.res_out = (uint64_t)(uintptr_t)res_out;
            qcfg.partial = (uint64_t)(uintptr_t)partial;
            qcfg.residual = (uint64_t)(uintptr_t)residual;
            qcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
            qcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
            qcfg.eps = eps;
            qcfg.k_val = 4096;
            qcfg.act_s_groups = 1;
            qcfg.rms_enable = (partial != nullptr) ? 3 : 1;
            if (!ls.qkv_valid || std::memcmp(&ls.last_qkv_cfg, &qcfg, sizeof(qcfg)) != 0) {
                check(xpu_memcpy(qcfg_dev, &qcfg, sizeof(qcfg), XPU_HOST_TO_DEVICE));
                ls.last_qkv_cfg = qcfg; ls.qkv_valid = true; ls.qkv1_cfg_valid = false;
            }
            void * nil = nullptr;
            void * bar = s.w60_bar->data();
            uint32_t zero_seq = 0;
            check(xpu_launch_argument_set(&qcfg_dev, 8, 0));
            check(xpu_launch_argument_set(&nil, 8, 8));
            check(xpu_launch_argument_set(&bar, 8, 16));
            check(xpu_launch_argument_set(&zero_seq, 4, 24));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_gemv_wave60.fn));
        }
        pk_mark(0, pk_t0); // 0=QKV+RMS

        // 3. Fused SDNN RoPE + KV write + FA (H=16, 4 heads/cl) -> Per-Tensor INT8 (global max via rfa_bar)
        void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
        void * v_peaks_ptr = (char *)peaks_ptr + 256;
        const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
        int reset_peaks = 0;
        if (pos_host == 0) {
            reset_peaks = 1;
            ls.k_cache = k_cache; ls.v_cache = v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_epoch;
        } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
            std::lock_guard<std::recursive_mutex> lock(mutex);
            check(xpu_set_device(id));
            if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
            const int prefix_elems = pos_host * kv_stride_elems;
            float z128[128] = {};
            check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE));
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
            check(xpu_wait());
            float km0 = 0.f, vm0 = 0.f;
            check(xpu_memcpy(&km0, peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            check(xpu_memcpy(&vm0, v_peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            float km64[64] = {}, vm64[64] = {};
            for (int c = 0; c < 4; ++c) { km64[c * 16] = km0; vm64[c * 16] = vm0; km64[c] = km0; vm64[c] = vm0; }
            check(xpu_memcpy(peaks_ptr, km64, 256, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(v_peaks_ptr, vm64, 256, XPU_HOST_TO_DEVICE));
            m1_note_sdnn_clobber(id);
            ls.k_cache = k_cache; ls.v_cache = v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_epoch;
        }

        const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
        const int load_sig = (!s.sig_loaded || s.sig_loaded_epoch != se) ? 1 : 0;
        if (load_sig) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
        const int rem = (pos_host + 1) & 31;
        const int pos_arg_dyn = (pos_ptr != nullptr) ? 0 : pos_host;
        int pack_pos_sa = (pos_arg_dyn << 16) | (s_aligned_fast & 0xFFFF);
        int pack_flags  = ((rem & 31) << 8) | (reset_peaks << 2) | (1 << 1) | load_sig;
        void * rcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 1) * 256ULL;
        void * rbar = s.rfa_bar->data();
        if (use_rfw) {
            M1RopeFaWoCfgDev fcfg{};
            fcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
            fcfg.q_f32 = (uint64_t)(uintptr_t)s.q_f16->data();
            fcfg.q_in = (uint64_t)(uintptr_t)q_tmp;
            fcfg.k_in = (uint64_t)(uintptr_t)k_tmp;
            fcfg.v_in = (uint64_t)(uintptr_t)v_tmp;
            fcfg.k_cache = (uint64_t)(uintptr_t)k_cache;
            fcfg.v_cache = (uint64_t)(uintptr_t)v_cache;
            fcfg.peaks = (uint64_t)(uintptr_t)peaks_ptr;
            fcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_split->data();
            fcfg.mask_row = (uint64_t)(uintptr_t)s.attn_mask_tab->data();
            fcfg.scratch = (uint64_t)(uintptr_t)s.attn_scores->data();
            fcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
            fcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
            fcfg.pos_ptr = 0;
            fcfg.wo_out = (uint64_t)(uintptr_t)wo_out;
            fcfg.w_wo = (uint64_t)(uintptr_t)wwo->data();
            fcfg.ws_wo = (uint64_t)(uintptr_t)wwo->v7_ws_cl_data();
            fcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            fcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            fcfg.kv_stride_elems = kv_stride_elems;
            fcfg.scale = scale;
            if (!ls.rfw_cfg_valid || std::memcmp(&ls.last_rfw_cfg, &fcfg, sizeof(fcfg)) != 0) {
                check(xpu_memcpy(rcfg_dev, &fcfg, sizeof(fcfg), XPU_HOST_TO_DEVICE));
                ls.last_rfw_cfg = fcfg; ls.rfw_cfg_valid = true; ls.rfa_valid = false;
            }
            int pack_pos_sa_rfw = (pos_host << 16) | (s_aligned_fast & 0xFFFF);
            check(xpu_launch_argument_set(&rcfg_dev, 8, 0));
            check(xpu_launch_argument_set(&rbar, 8, 8));
            check(xpu_launch_argument_set(&pack_pos_sa_rfw, 4, 16));
            check(xpu_launch_argument_set(&pack_flags, 4, 20));
            check(xpu_launch_argument_set(&out_seq, 4, 24));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_rope_fa_wo_h16.fn));
            pk_mark(2, pk_t0); // 2=FUSED_ROPE_FA_WO
            return;
        }
        M1FusedRopeFaCfgDev rcfg{};
        rcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
        rcfg.act_s = (uint64_t)(uintptr_t)s.act_s[0]->data();
        rcfg.q_f32 = (uint64_t)(uintptr_t)s.q_f16->data();
        rcfg.q_in = (uint64_t)(uintptr_t)q_tmp;
        rcfg.k_in = (uint64_t)(uintptr_t)k_tmp;
        rcfg.v_in = (uint64_t)(uintptr_t)v_tmp;
        rcfg.k_cache = (uint64_t)(uintptr_t)k_cache;
        rcfg.v_cache = (uint64_t)(uintptr_t)v_cache;
        rcfg.peaks = (uint64_t)(uintptr_t)peaks_ptr;
        rcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_tab->data();
        rcfg.mask_row = (uint64_t)(uintptr_t)s.attn_mask_tab->data();
        rcfg.scratch = (uint64_t)(uintptr_t)s.attn_scores->data();
        rcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
        rcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
        rcfg.pos_ptr = (uint64_t)(uintptr_t)pos_ptr;
        rcfg.kv_stride_elems = kv_stride_elems;
        rcfg.scale = scale;
        if (!ls.rfa_valid || std::memcmp(&ls.last_rfa_cfg, &rcfg, sizeof(rcfg)) != 0) {
            check(xpu_memcpy(rcfg_dev, &rcfg, sizeof(rcfg), XPU_HOST_TO_DEVICE));
            ls.last_rfa_cfg = rcfg; ls.rfa_valid = true; ls.rfw_cfg_valid = false;
        }
        check(xpu_launch_argument_set(&rcfg_dev, 8, 0));
        check(xpu_launch_argument_set(&rbar, 8, 8));
        check(xpu_launch_argument_set(&pack_pos_sa, 4, 16));
        check(xpu_launch_argument_set(&pack_flags, 4, 20));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_fused_rope_fa_h16.fn));
        pk_mark(2, pk_t0); // 2=FUSED_ROPE_FA

        // 4. WO GEMV (4096x2048) with Per-Tensor INT8 (act_s_groups=1 -> fast k_gemv_wave60!)
        M1Wave60CfgDev wcfg{};
        wcfg.y[0] = (uint64_t)(uintptr_t)wo_out;
        wcfg.w[0] = (uint64_t)(uintptr_t)wwo->data();
        wcfg.ws[0] = (uint64_t)(uintptr_t)wwo->v7_ws_cl_data();
        wcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
        wcfg.act_s4 = (uint64_t)(uintptr_t)s.act_s[0]->data();
        wcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
        wcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        wcfg.n_per_mat = wwo->info().n;
        wcfg.k_val = wwo->info().k;
        wcfg.nmat = 1;
        wcfg.act_s_groups = 1;
        wcfg.rms_enable = 0;
        void * wcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 2) * 256ULL;
        if (!ls.wo_valid || std::memcmp(&ls.last_wo_cfg, &wcfg, sizeof(wcfg)) != 0) {
            check(xpu_memcpy(wcfg_dev, &wcfg, sizeof(wcfg), XPU_HOST_TO_DEVICE));
            ls.last_wo_cfg = wcfg; ls.wo_valid = true;
        }
        void * nil = nullptr;
        void * bar = s.w60_bar->data();
        check(xpu_launch_argument_set(&wcfg_dev, 8, 0));
        check(xpu_launch_argument_set(&nil, 8, 8));
        check(xpu_launch_argument_set(&bar, 8, 16));
        check(xpu_launch_argument_set(&out_seq, 4, 24));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gemv_wave60.fn));
        pk_mark(3, pk_t0); // 3=WO
        return;
    }

    // 2. Fallback QKV fused 3-matrix GEMV
    if (fused) {
        M1Wave60CfgDev c{};
        c.res_out=(uintptr_t)res_out; c.partial=(uintptr_t)partial; c.residual=(uintptr_t)residual;
        c.norm_w=(uintptr_t)norm_w; c.eps=eps;
        m1_tp_wave(s,q_tmp,k_tmp,v_tmp,wq,wk,wv,3,0,false,&c);
    } else m1_gemv_launch_unlocked(s, q_tmp, k_tmp, v_tmp, wq, wk, wv, 3, 0);

    pk_mark(0, pk_t0); // 0=QKV+RMS
    // 3. RoPE + KV write + incremental peaks + KQ + Softmax + PV (fused Q8 output, skip F32 attn_out!)
    void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
    void * v_peaks_ptr = (char *)peaks_ptr + 256;
    const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
    int reset_peaks = 0;
    if (pos_host == 0) {
        reset_peaks = 1;
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        check(xpu_set_device(id));
        if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
        const int prefix_elems = pos_host * kv_stride_elems;
        float z128[128] = {};
        check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
        m1_note_sdnn_clobber(id);
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    }

    M1RopeKvCfgDevice cfg{};
    cfg.q_f16 = (unsigned long long)(uintptr_t)s.q_f16->data();
    cfg.q_ranges = (unsigned long long)(uintptr_t)s.q_ranges->data();
    cfg.k_cache = (unsigned long long)(uintptr_t)k_cache;
    cfg.v_cache = (unsigned long long)(uintptr_t)v_cache;
    cfg.peaks = (unsigned long long)(uintptr_t)peaks_ptr;
    cfg.q_in = (unsigned long long)(uintptr_t)q_tmp;
    cfg.k_in = (unsigned long long)(uintptr_t)k_tmp;
    cfg.v_in = (unsigned long long)(uintptr_t)v_tmp;
    cfg.cos_sin_tab = (unsigned long long)(uintptr_t)s.cos_sin_tab->data();
    cfg.pos_ptr = (unsigned long long)(uintptr_t)pos_ptr;
    cfg.pos_arg = (pos_ptr != nullptr) ? 0 : pos_host;
    cfg.kv_stride_elems = kv_stride_elems;
    cfg.reset_peaks = reset_peaks;
    cfg.pad = 0;

    void * d_cfg = (char *)s.rope_cfgs->data() + (size_t)layer_idx * 128;
    if (!ls.cfg_valid || std::memcmp(&ls.last_cfg, &cfg, sizeof(cfg)) != 0) {
        check(xpu_memcpy(d_cfg, &cfg, sizeof(cfg), XPU_HOST_TO_DEVICE));
        ls.last_cfg = cfg;
        ls.cfg_valid = true;
    }

    check(xpu_launch_argument_set(&d_cfg, 8, 0));
    check(xpu_launch_config(4, 16));
    check(xpu_launch_async(s.k_rope_kv.fn));

    pk_mark(1, pk_t0); // 1=ROPE_KV
    // 3b. Fused 1-kernel SDNN Attention: KQ + Hardware EW Softmax + Overlapped V + PV + Q8_0!
    {
        const int s_aligned = ((pos_host + 1 + 31) / 32) * 32;
        const int kv_stride_bytes = kv_stride_elems * 2;
        const int rem = (pos_host + 1) & 31;
        void * aq_out = s.act_q[0]->data();
        void * as_out = s.act_s[0]->data();
        const void * qf = s.q_f16->data();
        const void * qr = s.q_ranges->data();
        const void * mrow = (const char *)s.attn_mask_tab->data() + (size_t)rem * 128;
        void * scr = s.attn_scores->data(); // 65536 B = 4 * 16384 B
        const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
        const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
        const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
        if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
        size_t off = 0;
        for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                               (const void *)&k_cache, (const void *)&v_cache,
                               (const void *)&qf, (const void *)&peaks_ptr, (const void *)&v_peaks_ptr,
                               (const void *)&qr, (const void *)&mrow, (const void *)&scr,
                               (const void *)&kt_ptr, (const void *)&bt_ptr}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
        check(xpu_launch_argument_set(&kv_stride_bytes, 4, off)); off += 4;
        check(xpu_launch_argument_set(&scale, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_flash_attn_fused.fn));
    }

    pk_mark(2, pk_t0); // 2=FA
    // 4. WO GEMV -> wo_out (typically partial_buf!)
    m1_gemv_launch_unlocked(s, wo_out, nullptr, nullptr, wwo, nullptr, nullptr, 1, 0);
    pk_mark(3, pk_t0); // 3=WO
}

bool m1_submit_attn_qkv_fast(M1DecodeWorkspace & ws, int id, int layer_idx,
                             void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                             const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                             int pos_host, float freq_base, float freq_scale,
                             const void * peer_override, uint32_t expect_seq)
{
    auto & s = *ws.impl_;
    if (s.id != id || !s.cos_sin_tab || s.cos_sin_max_s < pos_host + 16 ||
        s.cos_sin_freq_base != freq_base || s.cos_sin_freq_scale != freq_scale) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
        m1_ensure_cos_sin(s, id, pos_host + 16, freq_base, freq_scale);
    }
    auto & ls = s.layers[layer_idx];
    if (!ls.qkv1_w || !ls.qkv1_ws_cl ||
        ls.qkv1_generation[0] != wq->generation() || ls.qkv1_generation[1] != wk->generation() || ls.qkv1_generation[2] != wv->generation()) {
        return false;
    }
    check(xpu_set_device(id));
    const void * peer = peer_override ? peer_override : s.peer_recv->data();
    const void * peer_eff = (partial != nullptr) ? peer : nullptr;
    void * q_tmp = s.gate_buf[0]->data();
    void * qcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 0) * 256ULL;
    const uint64_t u_ro = (uint64_t)(uintptr_t)res_out;
    const uint64_t u_pt = (uint64_t)(uintptr_t)partial;
    const uint64_t u_pe = (uint64_t)(uintptr_t)peer_eff;
    const uint64_t u_rs = (uint64_t)(uintptr_t)residual;
    const uint64_t u_nw = (uint64_t)(uintptr_t)norm_w;
    const int need_pad0 = (pos_host < 128) ? 1 : 0;
    if (!(ls.qkv1_cfg_valid &&
          ls.last_qkv1_cfg.res_out == u_ro && ls.last_qkv1_cfg.partial == u_pt &&
          ls.last_qkv1_cfg.peer == u_pe && ls.last_qkv1_cfg.residual == u_rs &&
          ls.last_qkv1_cfg.norm_w == u_nw && ls.last_qkv1_cfg.w_qkv == (uint64_t)(uintptr_t)ls.qkv1_w->data() &&
          ls.last_qkv1_cfg.pad0 == need_pad0)) {
        M1Qkv1RmsCfgDev qcfg{};
        qcfg.y_qkv = (uint64_t)(uintptr_t)q_tmp;
        qcfg.w_qkv = (uint64_t)(uintptr_t)ls.qkv1_w->data();
        qcfg.ws_qkv = (uint64_t)(uintptr_t)ls.qkv1_ws_cl->data();
        qcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
        qcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        qcfg.res_out = u_ro;
        qcfg.partial = u_pt;
        qcfg.peer = u_pe;
        qcfg.residual = u_rs;
        qcfg.norm_w = u_nw;
        qcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
        qcfg.eps = eps;
        qcfg.n_val = 6144;
        qcfg.k_val = 4096;
        qcfg.pad0 = need_pad0;
        check(xpu_memcpy(qcfg_dev, &qcfg, sizeof(qcfg), XPU_HOST_TO_DEVICE));
        ls.last_qkv1_cfg = qcfg; ls.qkv1_cfg_valid = true; ls.qkv_valid = false;
    }
    check(xpu_launch_argument_set(&qcfg_dev, 8, 0));
    check(xpu_launch_argument_set(&expect_seq, 4, 8));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_qkv1_rms_wave60.fn));
    return true;
}

void m1_submit_attn_rfw_fast(M1DecodeWorkspace & ws, int id, int layer_idx,
                             void * k_cache, void * v_cache, int pos_host, int kv_stride_elems,
                             float scale, void * wo_out, const CommonQ4Weight * wwo, uint32_t out_seq)
{
    auto & s = *ws.impl_;
    check(xpu_set_device(id));
    auto & ls = s.layers[layer_idx];
    char * qkv_tmp = (char *)s.gate_buf[0]->data();
    void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
    void * v_peaks_ptr = (char *)peaks_ptr + 256;
    const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
    int reset_peaks = 0;
    if (pos_host == 0) {
        reset_peaks = 1;
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        check(xpu_set_device(id));
        if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
        const int prefix_elems = pos_host * kv_stride_elems;
        float z128[128] = {};
        check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
        check(xpu_wait());
        float km0 = 0.f, vm0 = 0.f;
        check(xpu_memcpy(&km0, peaks_ptr, 4, XPU_DEVICE_TO_HOST));
        check(xpu_memcpy(&vm0, v_peaks_ptr, 4, XPU_DEVICE_TO_HOST));
        float km64[64] = {}, vm64[64] = {};
        for (int c = 0; c < 4; ++c) { km64[c * 16] = km0; vm64[c * 16] = vm0; km64[c] = km0; vm64[c] = vm0; }
        check(xpu_memcpy(peaks_ptr, km64, 256, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(v_peaks_ptr, vm64, 256, XPU_HOST_TO_DEVICE));
        m1_note_sdnn_clobber(id);
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    }
    const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
    const int load_sig = (!s.sig_loaded || s.sig_loaded_epoch != se) ? 1 : 0;
    if (load_sig) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
    const int s_aligned_fast = ((pos_host + 1 + 31) / 32) * 32;
    const int rem = (pos_host + 1) & 31;
    int pack_pos_sa_rfw = (pos_host << 16) | (s_aligned_fast & 0xFFFF);
    int pack_flags      = ((rem & 31) << 8) | (reset_peaks << 2) | (1 << 1) | load_sig;
    void * rcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 1) * 256ULL;
    void * rbar = s.rfa_bar->data();
    const uint64_t u_kc = (uint64_t)(uintptr_t)k_cache;
    const uint64_t u_vc = (uint64_t)(uintptr_t)v_cache;
    const uint64_t u_wo = (uint64_t)(uintptr_t)wo_out;
    const uint64_t u_ww = (uint64_t)(uintptr_t)wwo->data();
    if (s_aligned_fast <= 128) {
        if (!(ls.rfw_cfg_valid &&
              ls.last_rfw_cfg.k_cache == u_kc && ls.last_rfw_cfg.v_cache == u_vc &&
              ls.last_rfw_cfg.wo_out == u_wo && ls.last_rfw_cfg.w_wo == u_ww &&
              ls.last_rfw_cfg.kv_stride_elems == kv_stride_elems)) {
            M1RopeFaWoCfgDev fcfg{};
            fcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
            fcfg.q_f32 = (uint64_t)(uintptr_t)s.q_f16->data();
            fcfg.q_in = (uint64_t)(uintptr_t)(qkv_tmp + 0);
            fcfg.k_in = (uint64_t)(uintptr_t)(qkv_tmp + 8192);
            fcfg.v_in = (uint64_t)(uintptr_t)(qkv_tmp + 16384);
            fcfg.k_cache = u_kc;
            fcfg.v_cache = u_vc;
            fcfg.peaks = (uint64_t)(uintptr_t)peaks_ptr;
            fcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_split->data();
            fcfg.mask_row = (uint64_t)(uintptr_t)s.attn_mask_tab->data();
            fcfg.scratch = (uint64_t)(uintptr_t)s.attn_scores->data();
            fcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
            fcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
            fcfg.pos_ptr = 0;
            fcfg.wo_out = u_wo;
            fcfg.w_wo = u_ww;
            fcfg.ws_wo = (uint64_t)(uintptr_t)wwo->v7_ws_cl_data();
            fcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            fcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            fcfg.kv_stride_elems = kv_stride_elems;
            fcfg.scale = scale;
            check(xpu_memcpy(rcfg_dev, &fcfg, sizeof(fcfg), XPU_HOST_TO_DEVICE));
            ls.last_rfw_cfg = fcfg; ls.rfw_cfg_valid = true; ls.rfa_valid = false;
        }
        check(xpu_launch_argument_set(&rcfg_dev, 8, 0));
        check(xpu_launch_argument_set(&rbar, 8, 8));
        check(xpu_launch_argument_set(&pack_pos_sa_rfw, 4, 16));
        check(xpu_launch_argument_set(&pack_flags, 4, 20));
        check(xpu_launch_argument_set(&out_seq, 4, 24));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_rope_fa_wo_h16.fn));
        return;
    }

    // s_aligned_fast > 128 (up to 2048): full-speed k_fused_rope_fa_h16 + k_gemv_wave60 with out_seq
    if (!(ls.rfa_valid &&
          ls.last_rfa_cfg.k_cache == u_kc && ls.last_rfa_cfg.v_cache == u_vc &&
          ls.last_rfa_cfg.kv_stride_elems == kv_stride_elems && ls.last_rfa_cfg.pos_ptr == 0)) {
        M1FusedRopeFaCfgDev rcfg{};
        rcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
        rcfg.act_s = (uint64_t)(uintptr_t)s.act_s[0]->data();
        rcfg.q_f32 = (uint64_t)(uintptr_t)s.q_f16->data();
        rcfg.q_in = (uint64_t)(uintptr_t)(qkv_tmp + 0);
        rcfg.k_in = (uint64_t)(uintptr_t)(qkv_tmp + 8192);
        rcfg.v_in = (uint64_t)(uintptr_t)(qkv_tmp + 16384);
        rcfg.k_cache = u_kc;
        rcfg.v_cache = u_vc;
        rcfg.peaks = (uint64_t)(uintptr_t)peaks_ptr;
        rcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_tab->data();
        rcfg.mask_row = (uint64_t)(uintptr_t)s.attn_mask_tab->data();
        rcfg.scratch = (uint64_t)(uintptr_t)s.attn_scores->data();
        rcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
        rcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
        rcfg.pos_ptr = 0;
        rcfg.kv_stride_elems = kv_stride_elems;
        rcfg.scale = scale;
        check(xpu_memcpy(rcfg_dev, &rcfg, sizeof(rcfg), XPU_HOST_TO_DEVICE));
        ls.last_rfa_cfg = rcfg; ls.rfa_valid = true; ls.rfw_cfg_valid = false;
    }
    check(xpu_launch_argument_set(&rcfg_dev, 8, 0));
    check(xpu_launch_argument_set(&rbar, 8, 8));
    check(xpu_launch_argument_set(&pack_pos_sa_rfw, 4, 16));
    check(xpu_launch_argument_set(&pack_flags, 4, 20));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_fused_rope_fa_h16.fn));

    void * wcfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 2) * 256ULL;
    if (!(ls.wo_valid && ls.last_wo_cfg.y[0] == u_wo && ls.last_wo_cfg.w[0] == u_ww)) {
        M1Wave60CfgDev wcfg{};
        wcfg.y[0] = u_wo;
        wcfg.w[0] = u_ww;
        wcfg.ws[0] = (uint64_t)(uintptr_t)wwo->v7_ws_cl_data();
        wcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
        wcfg.act_s4 = (uint64_t)(uintptr_t)s.act_s[0]->data();
        wcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
        wcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        wcfg.n_per_mat = wwo->info().n;
        wcfg.k_val = wwo->info().k;
        wcfg.nmat = 1;
        wcfg.act_s_groups = 1;
        wcfg.rms_enable = 0;
        check(xpu_memcpy(wcfg_dev, &wcfg, sizeof(wcfg), XPU_HOST_TO_DEVICE));
        ls.last_wo_cfg = wcfg; ls.wo_valid = true;
    }
    void * nil = nullptr;
    void * bar = s.w60_bar->data();
    check(xpu_launch_argument_set(&wcfg_dev, 8, 0));
    check(xpu_launch_argument_set(&nil, 8, 8));
    check(xpu_launch_argument_set(&bar, 8, 16));
    check(xpu_launch_argument_set(&out_seq, 4, 24));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_gemv_wave60.fn));
}

void m1_submit_ffn_group(M1DecodeWorkspace & ws, int id,
                         void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                         const CommonQ4Weight * wg, const CommonQ4Weight * wu, bool swap_glu,
                         void * down_out, const CommonQ4Weight * wd, int layer_idx,
                         const void * peer_override, uint32_t expect_seq, uint32_t out_seq)
{
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    check(xpu_set_device(id));

    // 1. SUM + RES + RMS + MUL + Q8_0 (norm_out = nullptr)
    const void * peer = peer_override ? peer_override : s.peer_recv->data();
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    static const bool env_ffn_rms = []() { const char * e = std::getenv("KUNLUN_TP_RMS"); return !e || std::strcmp(e, "0") != 0; }();
    const bool fused = wg->v7_wave60() && env_ffn_rms &&
        (!res_out || (res_out != residual && res_out != partial && res_out != peer));
    if (!fused) {
        size_t off = 0;
        for (const void * p : {(const void *)&res_out, (const void *)&nullp,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&partial, (const void *)&peer,
                               (const void *)&residual, (const void *)&norm_w}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&eps, 4, off));
        const bool safe_4cl = !res_out || (res_out != partial && res_out != peer && res_out != residual);
        check(xpu_launch_config(4, 16));
        check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
    }

    // 2+3. Fused Gate + Up + hardware EW_SIGMOID SwiGLU + Q8_0 in ONE single SDNN kernel!
    // Use act_q[1]/act_s[1] as output so act_q[0]/act_s[0] (input) is never overwritten during execution!
    const CommonQ4Weight * w_gate = swap_glu ? wu : wg;
    const CommonQ4Weight * w_up   = swap_glu ? wg : wu;
    void * aq_out = s.act_q[1]->data();
    void * as_out = s.act_s[1]->data();
    const void * Wg_ptr = w_gate->data();
    const void * Wu_ptr = w_up->data();
    const void * wsg_ptr = w_gate->w8_scales_data();
    const void * wsu_ptr = w_up->w8_scales_data();
    const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
    const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
    const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
    if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
    static const bool env_pkf = (std::getenv("TP_PROF_KERN") != nullptr);
    const bool pkf = (id == 0 && env_pkf);
    static double pkf_t[2]{}; static int pkf_n[2]{};
    struct PkfDump { ~PkfDump(){ if(env_pkf) for(int i=0;i<2;++i) if(pkf_n[i]) std::fprintf(stderr,"[M1_FFN %d] cnt=%d avg=%.1fus tot=%.2fms\n",i,pkf_n[i],pkf_t[i]/pkf_n[i],pkf_t[i]/1000.0); } };
    static PkfDump pkfd; (void)pkfd;
    auto pkf_t0 = pkf ? (check(xpu_wait()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
    if (w_gate->v7_wave60()) {
        require(w_up->v7_wave60() && wd->v7_wave60());
        static const bool env_ffn_chain = []() { const char * e = std::getenv("KUNLUN_TP_FFN_CHAIN"); return !e || std::strcmp(e, "0") != 0; }();
        static const bool env_down_g1 = []() { const char * e = std::getenv("KUNLUN_TP_DOWN_G1"); return !e || std::strcmp(e, "0") != 0; }();
        if (fused && env_ffn_chain && env_down_g1 &&
            w_gate->info().n == 5504 && w_gate->info().k == 4096 && wd->info().n == 4096 && wd->info().k == 5504) {
            void * cfg = nullptr;
            const uint64_t u_do = (uint64_t)(uintptr_t)down_out;
            const uint64_t u_ro = (uint64_t)(uintptr_t)res_out;
            const uint64_t u_pt = (uint64_t)(uintptr_t)partial;
            const uint64_t u_pe = (uint64_t)(uintptr_t)peer;
            const uint64_t u_rs = (uint64_t)(uintptr_t)residual;
            const uint64_t u_nw = (uint64_t)(uintptr_t)norm_w;
            const uint64_t u_kt = (uint64_t)(uintptr_t)kt_ptr;
            if (layer_idx >= 0 && layer_idx < 64) {
                auto & ls = s.layers[layer_idx];
                cfg = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 3) * 256ULL;
                if (!(ls.gd_cfg_valid &&
                      ls.last_gd_cfg.down_out == u_do && ls.last_gd_cfg.res_out == u_ro &&
                      ls.last_gd_cfg.partial == u_pt && ls.last_gd_cfg.peer == u_pe &&
                      ls.last_gd_cfg.residual == u_rs && ls.last_gd_cfg.norm_w == u_nw &&
                      ls.last_gd_cfg.sig_ktbl == u_kt && ls.last_gd_cfg.w_gate == (uint64_t)(uintptr_t)Wg_ptr)) {
                    M1GuDownWave60CfgDev gd{};
                    gd.down_out = u_do;
                    gd.act_q_tmp = (uint64_t)(uintptr_t)aq_out;
                    gd.act_s_tmp = (uint64_t)(uintptr_t)as_out;
                    gd.w_gate = (uint64_t)(uintptr_t)Wg_ptr;
                    gd.w_up   = (uint64_t)(uintptr_t)Wu_ptr;
                    gd.ws_gate = (uint64_t)(uintptr_t)w_gate->v7_ws_cl_data();
                    gd.ws_up   = (uint64_t)(uintptr_t)w_up->v7_ws_cl_data();
                    gd.w_down  = (uint64_t)(uintptr_t)wd->data();
                    gd.ws_down = (uint64_t)(uintptr_t)wd->v7_ws_cl_data();
                    gd.sig_ktbl = u_kt;
                    gd.sig_btbl = (uint64_t)(uintptr_t)bt_ptr;
                    gd.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
                    gd.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
                    gd.res_out = u_ro;
                    gd.partial = u_pt;
                    gd.peer    = u_pe;
                    gd.residual = u_rs;
                    gd.norm_w  = u_nw;
                    gd.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
                    gd.eps = eps;
                    gd.n_gu = 5632; gd.k_gu = 4096;
                    gd.n_down = 4096; gd.k_down = 5504;
                    gd.global_scale = 1;
                    gd.n_gu_real = 5504;
                    check(xpu_memcpy(cfg, &gd, sizeof(gd), XPU_HOST_TO_DEVICE));
                    ls.last_gd_cfg = gd; ls.gd_cfg_valid = true;
                }
            } else {
                M1GuDownWave60CfgDev gd{};
                gd.down_out = u_do;
                gd.act_q_tmp = (uint64_t)(uintptr_t)aq_out;
                gd.act_s_tmp = (uint64_t)(uintptr_t)as_out;
                gd.w_gate = (uint64_t)(uintptr_t)Wg_ptr;
                gd.w_up   = (uint64_t)(uintptr_t)Wu_ptr;
                gd.ws_gate = (uint64_t)(uintptr_t)w_gate->v7_ws_cl_data();
                gd.ws_up   = (uint64_t)(uintptr_t)w_up->v7_ws_cl_data();
                gd.w_down  = (uint64_t)(uintptr_t)wd->data();
                gd.ws_down = (uint64_t)(uintptr_t)wd->v7_ws_cl_data();
                gd.sig_ktbl = u_kt;
                gd.sig_btbl = (uint64_t)(uintptr_t)bt_ptr;
                gd.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
                gd.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
                gd.res_out = u_ro;
                gd.partial = u_pt;
                gd.peer    = u_pe;
                gd.residual = u_rs;
                gd.norm_w  = u_nw;
                gd.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
                gd.eps = eps;
                gd.n_gu = 5632; gd.k_gu = 4096;
                gd.n_down = 4096; gd.k_down = 5504;
                gd.global_scale = 1;
                gd.n_gu_real = 5504;
                cfg = s.tp_desc(gd);
            }
            void * bar = s.gu_bar->data();
            check(xpu_launch_argument_set(&cfg, 8, 0));
            check(xpu_launch_argument_set(&bar, 8, 8));
            check(xpu_launch_argument_set(&expect_seq, 4, 16));
            check(xpu_launch_argument_set(&out_seq, 4, 20));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_gu_down_wave60.fn));
            if(pkf){ check(xpu_wait()); auto t1=std::chrono::steady_clock::now(); pkf_t[0]+=std::chrono::duration<double,std::micro>(t1-pkf_t0).count(); pkf_n[0]++; }
            return;
        }
        M1GuWave60CfgDev c{};
        c.act_q_out=(uintptr_t)aq_out; c.act_s_out=(uintptr_t)as_out;
        c.w_gate=(uintptr_t)Wg_ptr; c.w_up=(uintptr_t)Wu_ptr;
        c.ws_gate=(uintptr_t)w_gate->v7_ws_cl_data(); c.ws_up=(uintptr_t)w_up->v7_ws_cl_data();
        c.act_q_in=(uintptr_t)aq; c.act_s_in=(uintptr_t)as;
        c.sig_ktbl=(uintptr_t)kt_ptr; c.sig_btbl=(uintptr_t)bt_ptr;
        c.i16_ident=(uintptr_t)s.i16_ident->data(); c.tags=(uintptr_t)s.w60_tags->data();
        c.n_per_mat=5632; c.k_val=4096; c.pad=1;
        if (fused) {
            c.res_out=(uintptr_t)res_out; c.partial=(uintptr_t)partial; c.residual=(uintptr_t)residual;
            c.norm_w=(uintptr_t)norm_w; c.eps=eps; c.rms_scratch=(uintptr_t)s.rms_scratch->data();
            c.act_s_in=(uintptr_t)peer; c.rms_enable=3;
        }
        void *cfg=s.tp_desc(c);
        check(xpu_launch_argument_set(&cfg,8,0));
        check(xpu_launch_config(4,8));
        check(xpu_launch_async(fused?s.k_gu_swiglu_wave60.fn:s.k_tp_gu.fn));
        if(pkf){ check(xpu_wait()); auto t1=std::chrono::steady_clock::now(); pkf_t[0]+=std::chrono::duration<double,std::micro>(t1-pkf_t0).count(); pkf_n[0]++; pkf_t0=t1; }
        m1_tp_wave(s,down_out,nullptr,nullptr,wd,nullptr,nullptr,1,1,true);
        if(pkf){ check(xpu_wait()); auto t1=std::chrono::steady_clock::now(); pkf_t[1]+=std::chrono::duration<double,std::micro>(t1-pkf_t0).count(); pkf_n[1]++; }
        return;
    }
    int n5504 = 5504;
    {
        size_t off = 0;
        for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                               (const void *)&Wg_ptr, (const void *)&Wu_ptr,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&kt_ptr, (const void *)&bt_ptr,
                               (const void *)&wsg_ptr, (const void *)&wsu_ptr}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n5504, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gu_swiglu.fn));
    }

    // 4. Down GEMV -> down_out (reads act_slot=1 from fused gu_swiglu_q8!)
    m1_gemv_launch_unlocked(s, down_out, nullptr, nullptr, wd, nullptr, nullptr, 1, 1);
}


namespace {
struct M1Prof1PD {
    bool enabled = false;
    double t_attn_rms = 0, t_qkv = 0, t_rope = 0, t_fa = 0, t_wo = 0;
    double t_ffn_rms = 0, t_gu = 0, t_down = 0, t_final_rms = 0, t_lmhead = 0;
    long long tokens = 0;
    M1Prof1PD() {
        const char * e = std::getenv("KUNLUN_1PD_PROFILE");
        enabled = e && std::strcmp(e, "0") != 0;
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
static M1Prof1PD g_m1_prof1pd;
static inline double m1_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}
static inline bool m1_wo_pt_enabled() {
    const char * e = std::getenv("KUNLUN_WO_PT");
    return !e || std::strcmp(e, "0") != 0;
}
static inline bool m1_qkv1_enabled() {
    const char * e = std::getenv("KUNLUN_QKV1");
    return !e || std::strcmp(e, "0") != 0;
}
static inline bool m1_lmhead_q4_enabled() {
    const char * e = std::getenv("KUNLUN_LMHEAD_Q4");
    return e && std::strcmp(e, "0") != 0;
}
static inline bool m1_w60_chain_enabled() {
    const char * e = std::getenv("KUNLUN_W60_CHAIN");
    return !e || std::strcmp(e, "0") != 0;
}
static inline bool m1_l3_res_enabled() {
    const char * e = std::getenv("KUNLUN_L3_RES");
    return !e || std::strcmp(e, "0") != 0;
}
static inline void m1_launch_w60_pair(M1DecodeWorkspace::Impl & s, void * cfg1, void * cfg2) {
    void * bar = s.w60_bar->data();
    uint32_t zero_seq = 0;
    check(xpu_launch_argument_set(&cfg1, 8, 0));
    check(xpu_launch_argument_set(&cfg2, 8, 8));
    check(xpu_launch_argument_set(&bar,  8, 16));
    check(xpu_launch_argument_set(&zero_seq, 4, 24));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_gemv_wave60.fn));
}
static inline void m1_flush_pending_w60(M1DecodeWorkspace::Impl & s) {
    if (s.pending_w60_cfg != nullptr) {
        void * cfg1 = s.pending_w60_cfg;
        s.pending_w60_cfg = nullptr;
        m1_launch_w60_pair(s, cfg1, nullptr);
    }
}
static inline void m1_launch_w60_or_chain(M1DecodeWorkspace::Impl & s, void * cfg_dev) {
    if (s.pending_w60_cfg != nullptr) {
        void * cfg1 = s.pending_w60_cfg;
        s.pending_w60_cfg = nullptr;
        m1_launch_w60_pair(s, cfg1, cfg_dev);
    } else {
        m1_launch_w60_pair(s, cfg_dev, nullptr);
    }
}
static inline void m1_reset_l3_track(M1DecodeWorkspace::Impl & s) {
    s.l3_res_hbm[0] = nullptr;
    s.l3_res_hbm[1] = nullptr;
    s.l3_res_next = 0;
    s.l3_partial_live = false;
}
static inline const void * m1_resolve_l3_in(const M1DecodeWorkspace::Impl & s, const void * ptr) {
    if (!ptr) return nullptr;
    if (s.l3_partial_live && s.partial_buf && ptr == s.partial_buf->data()) return s.l3_partial->data();
    if (ptr == s.l3_res_hbm[0]) return s.l3_res[0]->data();
    if (ptr == s.l3_res_hbm[1]) return s.l3_res[1]->data();
    return ptr;
}
static inline void * m1_alloc_l3_res_out(M1DecodeWorkspace::Impl & s, void * hbm_out) {
    if (!hbm_out) return nullptr;
    int slot = s.l3_res_next;
    s.l3_res_next ^= 1;
    if (s.l3_res_hbm[slot ^ 1] == hbm_out) s.l3_res_hbm[slot ^ 1] = nullptr;
    s.l3_res_hbm[slot] = hbm_out;
    return s.l3_res[slot]->data();
}
static inline void m1_launch_sdnn_rms_pt(
    M1DecodeWorkspace::Impl & s, void * res_out, void * aq, void * as,
    const void * partial, const void * residual, const void * norm_w, float eps,
    const void * peer = nullptr)
{
    void * scr = s.rms_scratch->data();
    size_t off = 0;
    for (const void * p : {(const void *)&res_out, (const void *)&aq, (const void *)&as,
                           (const void *)&partial, (const void *)&peer, (const void *)&residual,
                           (const void *)&norm_w, (const void *)&scr}) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&eps, 4, off));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_sdnn_rms_pt.fn));
}

static void m1_ensure_qkv1_wave60(
    Kernel::Impl & kernel, M1LayerState & ls, int id,
    const CommonQ4Weight & wq, const CommonQ4Weight & wk, const CommonQ4Weight & wv)
{
    const uint64_t g0 = wq.generation();
    const uint64_t g1 = wk.generation();
    const uint64_t g2 = wv.generation();
    if (ls.qkv1_w && ls.qkv1_ws_cl &&
        ls.qkv1_generation[0] == g0 && ls.qkv1_generation[1] == g1 && ls.qkv1_generation[2] == g2) return;
    // Keep the combined layout across tokens. Build it on the device to
    // avoid the host round trip and the extra host buffers on first use.
    select(id);
    load_kernel(kernel, "kunlun-m1-pack-qkv1", id);
    ls.qkv1_w.reset(new Buffer(id, 103ULL * 8 * 32768));
    ls.qkv1_ws_cl.reset(new Buffer(id, 12288 * sizeof(float)));
    native_launch(kernel, {native_arg(ls.qkv1_w->data()), native_arg(ls.qkv1_ws_cl->data()),
                           native_arg(wq.data()), native_arg(wk.data()), native_arg(wv.data()),
                           native_arg(wq.v7_ws_cl_data()), native_arg(wk.v7_ws_cl_data()),
                           native_arg(wv.v7_ws_cl_data())}, 16);
    check(xpu_wait());
    ls.qkv1_generation[0] = g0; ls.qkv1_generation[1] = g1; ls.qkv1_generation[2] = g2;
    ls.qkv_valid = false;
}

static void m1_require_q4_weight(const CommonQ4Weight * w, int id, int k, int n) {
    require(w && w->info().device == id && w->info().k == k && w->info().n == n && w->v7_ready());
}
static void m1_require_f32_ptr(const void * p) {
    require(p && (uintptr_t)p % 64 == 0);
}
static void m1_require_opt_f32_ptr(const void * p) {
    require(!p || (uintptr_t)p % 64 == 0);
}
static void m1_require_eps(float eps) {
    require(std::isfinite(eps) && eps > 0.0f);
}
static void m1_require_attn_scale(float scale, float freq_base, float freq_scale) {
    require(std::isfinite(scale) && scale > 0.0f && std::isfinite(freq_base) && freq_base > 0.0f &&
            std::isfinite(freq_scale) && freq_scale > 0.0f);
}

void m1_submit_1pd_attn(M1DecodeWorkspace & ws, int id, int layer_idx,
                        void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                        const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                        void * k_cache, void * v_cache, const void * pos_ptr, int pos_host, int kv_stride_elems,
                        float scale, float freq_base, float freq_scale,
                        void * wo_out, const CommonQ4Weight * wwo)
{
    auto & s = *ws.impl_;
    require(id == 0 || id == 1);
    require(layer_idx >= 0 && layer_idx < 64);
    m1_require_q4_weight(wq, id, 4096, 4096);
    m1_require_q4_weight(wk, id, 4096, 4096);
    m1_require_q4_weight(wv, id, 4096, 4096);
    m1_require_q4_weight(wwo, id, 4096, 4096);
    m1_require_opt_f32_ptr(res_out);
    m1_require_opt_f32_ptr(partial);
    m1_require_f32_ptr(residual);
    m1_require_f32_ptr(norm_w);
    m1_require_f32_ptr(k_cache);
    m1_require_f32_ptr(v_cache);
    m1_require_f32_ptr(wo_out);
    require(pos_ptr && (uintptr_t)pos_ptr % 4 == 0);
    require(pos_host >= 0 && kv_stride_elems > 0);
    m1_require_eps(eps);
    m1_require_attn_scale(scale, freq_base, freq_scale);
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    if (!s.cos_sin_tab || s.cos_sin_max_s < pos_host + 16 ||
        s.cos_sin_freq_base != freq_base || s.cos_sin_freq_scale != freq_scale) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_cos_sin(s, id, pos_host + 16, freq_base, freq_scale);
    }
    check(xpu_set_device(id));

    double _tp = g_m1_prof1pd.enabled ? (xpu_wait(), m1_now_ms()) : 0.0;
    const bool use_w60 = wq && wk && wv && wwo && wq->v7_wave60() && wk->v7_wave60() && wv->v7_wave60() && wwo->v7_wave60();
    if (use_w60) {
        if (layer_idx == 0) {
            m1_flush_pending_w60(s);
            m1_reset_l3_track(s);
        }
        const bool use_l3_res = m1_l3_res_enabled() && (wq->info().k <= 4096) && (wwo->info().n <= 4096);
        const void * partial_eff  = use_l3_res ? m1_resolve_l3_in(s, partial)  : partial;
        const void * residual_eff = use_l3_res ? m1_resolve_l3_in(s, residual) : residual;
        void * res_out_eff = use_l3_res ? m1_alloc_l3_res_out(s, res_out) : res_out;
        void * wo_out_eff = wo_out;
        if (use_l3_res && s.partial_buf && wo_out == s.partial_buf->data()) {
            wo_out_eff = s.l3_partial->data();
        }
        const bool safe_4cl = !res_out_eff || (res_out_eff != partial_eff && res_out_eff != residual_eff);
        void * q_buf = s.gate_buf[0]->data();
        void * k_buf = (char *)q_buf + 4096 * 4;
        void * v_buf = (char *)q_buf + 8192 * 4;
        auto & ls = s.layers[layer_idx];

        if (!safe_4cl) {
            m1_flush_pending_w60(s);
            m1_launch_sdnn_rms_pt(s, res_out_eff, s.act_q[0]->data(), s.act_s[0]->data(), partial_eff, residual_eff, norm_w, eps);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_attn_rms += _t - _tp; _tp = _t; }

        {
            const bool use_qkv1 = m1_qkv1_enabled() && wq->info().n == 4096 && wq->info().k == 4096 && wk->info().n == 4096 && wv->info().n == 4096;
            if (use_qkv1) {
                if (!ls.qkv1_w || !ls.qkv1_ws_cl ||
                    ls.qkv1_generation[0] != wq->generation() || ls.qkv1_generation[1] != wk->generation() || ls.qkv1_generation[2] != wv->generation()) {
                    m1_flush_pending_w60(s);
                    m1_ensure_qkv1_wave60(s.k_pack_qkv1, ls, id, *wq, *wk, *wv);
                }
            }
            M1Wave60CfgDev cfg{};
            if (use_qkv1) {
                cfg.y[0] = (uint64_t)(uintptr_t)q_buf;
                cfg.w[0] = (uint64_t)(uintptr_t)ls.qkv1_w->data();
                cfg.ws[0] = (uint64_t)(uintptr_t)ls.qkv1_ws_cl->data();
                cfg.n_per_mat = 12288;
                cfg.nmat = 1;
            } else {
                cfg.y[0] = (uint64_t)(uintptr_t)q_buf;
                cfg.y[1] = (uint64_t)(uintptr_t)k_buf;
                cfg.y[2] = (uint64_t)(uintptr_t)v_buf;
                cfg.w[0] = (uint64_t)(uintptr_t)wq->data();
                cfg.w[1] = (uint64_t)(uintptr_t)wk->data();
                cfg.w[2] = (uint64_t)(uintptr_t)wv->data();
                cfg.ws[0] = (uint64_t)(uintptr_t)wq->v7_ws_cl_data();
                cfg.ws[1] = (uint64_t)(uintptr_t)wk->v7_ws_cl_data();
                cfg.ws[2] = (uint64_t)(uintptr_t)wv->v7_ws_cl_data();
                cfg.n_per_mat = wq->info().n;
                cfg.nmat = 3;
            }
            cfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
            cfg.act_s4 = (uint64_t)(uintptr_t)s.act_s[0]->data();
            cfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            cfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            cfg.res_out = (uint64_t)(uintptr_t)res_out_eff;
            cfg.partial = (uint64_t)(uintptr_t)partial_eff;
            cfg.residual = (uint64_t)(uintptr_t)residual_eff;
            cfg.norm_w = (uint64_t)(uintptr_t)norm_w;
            cfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
            cfg.eps = eps;
            cfg.k_val = wq->info().k;
            cfg.act_s_groups = 1;
            cfg.rms_enable = safe_4cl ? 1 : 0;
            void * cfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 0) * 256ULL;
            if (!ls.qkv_valid || std::memcmp(&ls.last_qkv_cfg, &cfg, sizeof(cfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &cfg, sizeof(cfg), XPU_HOST_TO_DEVICE));
                ls.last_qkv_cfg = cfg; ls.qkv_valid = true;
            }
            m1_launch_w60_or_chain(s, cfg_dev);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_qkv += _t - _tp; _tp = _t; }

        void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
        void * v_peaks_ptr = (char *)peaks_ptr + 256;
        const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
        int reset_peaks = 0;
        if (pos_host == 0) {
            reset_peaks = 1;
            ls.k_cache = k_cache; ls.v_cache = v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_epoch;
        } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
            std::lock_guard<std::recursive_mutex> lock(mutex);
            if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
            const int prefix_elems = pos_host * kv_stride_elems;
            { float z128[128] = {}; check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE)); }
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
            check(xpu_wait());
            float km0 = 0.f, vm0 = 0.f;
            check(xpu_memcpy(&km0, peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            check(xpu_memcpy(&vm0, v_peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            float km64[64] = {}, vm64[64] = {};
            for (int c = 0; c < 4; ++c) { km64[c * 16] = km0; vm64[c * 16] = vm0; km64[c] = km0; vm64[c] = vm0; }
            check(xpu_memcpy(peaks_ptr, km64, 256, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(v_peaks_ptr, vm64, 256, XPU_HOST_TO_DEVICE));
            m1_note_sdnn_clobber(id);
            ls.k_cache = k_cache; ls.v_cache = v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_epoch;
        }

        const int s_aligned = ((pos_host + 1 + 31) / 32) * 32;
        const int kv_stride_bytes = kv_stride_elems * 2;
        const int rem = (pos_host + 1) & 31;
        const bool wo_pt = m1_wo_pt_enabled() || (s_aligned > 512);
        const void * mrow = (const char *)s.attn_mask_tab->data() + (size_t)rem * 128;

        const char * long_fa = std::getenv("KUNLUN_M1_FA_1024");
        const bool fused_fa = s_aligned <= 512 || (s_aligned <= 1024 && long_fa && *long_fa == '1');
        if (fused_fa) {
            const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
            const int load_sig = (!s.sig_loaded || s.sig_loaded_epoch != se) ? 1 : 0;
            if (load_sig) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
            M1FusedRopeFaCfgDev rcfg{};
            rcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
            rcfg.act_s = (uint64_t)(uintptr_t)s.act_s[0]->data();
            rcfg.q_f32 = (uint64_t)(uintptr_t)s.q_f16->data();
            rcfg.q_in = (uint64_t)(uintptr_t)q_buf;
            rcfg.k_in = (uint64_t)(uintptr_t)k_buf;
            rcfg.v_in = (uint64_t)(uintptr_t)v_buf;
            rcfg.k_cache = (uint64_t)(uintptr_t)k_cache;
            rcfg.v_cache = (uint64_t)(uintptr_t)v_cache;
            rcfg.peaks = (uint64_t)(uintptr_t)peaks_ptr;
            rcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_tab->data();
            rcfg.mask_row = (uint64_t)(uintptr_t)s.attn_mask_tab->data();
            rcfg.scratch = (uint64_t)(uintptr_t)s.attn_scores->data();
            rcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
            rcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
            rcfg.pos_ptr = (uint64_t)(uintptr_t)pos_ptr;
            rcfg.kv_stride_elems = kv_stride_elems;
            rcfg.scale = scale;
            void * cfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 1) * 256ULL;
            if (!ls.rfa_valid || std::memcmp(&ls.last_rfa_cfg, &rcfg, sizeof(rcfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &rcfg, sizeof(rcfg), XPU_HOST_TO_DEVICE));
                ls.last_rfa_cfg = rcfg; ls.rfa_valid = true;
            }
            const int pos_arg_dyn = (pos_ptr != nullptr) ? 0 : pos_host;
            const int rp_dyn = (pos_ptr != nullptr) ? 0 : reset_peaks;
            int pack_pos_sa = (pos_arg_dyn << 16) | (s_aligned & 0xFFFF);
            int pack_flags  = ((rem & 31) << 8) | (rp_dyn << 2) | ((wo_pt ? 1 : 0) << 1) | load_sig;
            void * rbar = wo_pt ? s.rfa_bar->data() : nullptr;
            check(xpu_launch_argument_set(&cfg_dev, 8, 0));
            check(xpu_launch_argument_set(&rbar, 8, 8));
            check(xpu_launch_argument_set(&pack_pos_sa, 4, 16));
            check(xpu_launch_argument_set(&pack_flags, 4, 20));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_fused_rope_fa_h32.fn));
        } else {
            M1RopeKvCfgDevice cfg{};
            cfg.q_f16 = (unsigned long long)(uintptr_t)s.q_f16->data();
            cfg.q_ranges = (unsigned long long)(uintptr_t)s.q_ranges->data();
            cfg.k_cache = (unsigned long long)(uintptr_t)k_cache;
            cfg.v_cache = (unsigned long long)(uintptr_t)v_cache;
            cfg.peaks = (unsigned long long)(uintptr_t)peaks_ptr;
            cfg.q_in = (unsigned long long)(uintptr_t)q_buf;
            cfg.k_in = (unsigned long long)(uintptr_t)k_buf;
            cfg.v_in = (unsigned long long)(uintptr_t)v_buf;
            cfg.cos_sin_tab = (unsigned long long)(uintptr_t)s.cos_sin_tab->data();
            cfg.pos_ptr = (unsigned long long)(uintptr_t)pos_ptr;
            cfg.pos_arg = (pos_ptr != nullptr) ? 0 : pos_host;
            cfg.kv_stride_elems = kv_stride_elems;
            cfg.reset_peaks = (pos_ptr != nullptr) ? 0 : reset_peaks;
            void * cfg_dev = (char *)s.rope_cfgs->data() + (size_t)layer_idx * 128;
            if (!ls.cfg_valid || std::memcmp(&ls.last_cfg, &cfg, sizeof(cfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &cfg, sizeof(cfg), XPU_HOST_TO_DEVICE));
                ls.last_cfg = cfg; ls.cfg_valid = true;
            }
            check(xpu_launch_argument_set(&cfg_dev, 8, 0));
            check(xpu_launch_config(4, 16));
            check(xpu_launch_async(s.k_rope_kv_h32.fn));

            void * aq_out = s.act_q[0]->data();
            void * as_out = s.act_s[0]->data();
            const void * qf = s.q_f16->data();
            const void * qr = s.q_ranges->data();
            void * scr = s.attn_scores->data();
            const void * kt_ptr = s.sig_ktbl->data();
            const void * bt_ptr = s.sig_btbl->data();
            size_t off = 0;
            for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                                   (const void *)&k_cache, (const void *)&v_cache,
                                   (const void *)&qf, (const void *)&peaks_ptr, (const void *)&v_peaks_ptr,
                                   (const void *)&qr, (const void *)&mrow, (const void *)&scr,
                                   (const void *)&kt_ptr, (const void *)&bt_ptr}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
            check(xpu_launch_argument_set(&kv_stride_bytes, 4, off)); off += 4;
            check(xpu_launch_argument_set(&scale, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_flash_attn_fused_h32.fn));
            m1_note_sdnn_clobber(id);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_fa += _t - _tp; _tp = _t; }

        {
            M1Wave60CfgDev wcfg{};
            wcfg.y[0] = (uint64_t)(uintptr_t)wo_out_eff;
            wcfg.w[0] = (uint64_t)(uintptr_t)wwo->data();
            wcfg.ws[0] = (uint64_t)(uintptr_t)wwo->v7_ws_cl_data();
            wcfg.act_q = (uint64_t)(uintptr_t)s.act_q[0]->data();
            wcfg.act_s4 = (uint64_t)(uintptr_t)s.act_s[0]->data();
            wcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            wcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            wcfg.residual = (uint64_t)(uintptr_t)s.act_q[0]->data();
            wcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
            wcfg.n_per_mat = wwo->info().n;
            wcfg.k_val = wwo->info().k;
            wcfg.nmat = 1;
            wcfg.act_s_groups = wo_pt ? 1 : 4;
            wcfg.rms_enable = fused_fa ? 0 : 2;
            void * cfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 2) * 256ULL;
            if (!ls.wo_valid || std::memcmp(&ls.last_wo_cfg, &wcfg, sizeof(wcfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &wcfg, sizeof(wcfg), XPU_HOST_TO_DEVICE));
                ls.last_wo_cfg = wcfg; ls.wo_valid = true;
            }
            if (use_l3_res && s.partial_buf && wo_out == s.partial_buf->data()) s.l3_partial_live = true;
            m1_launch_w60_pair(s, cfg_dev, nullptr);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); g_m1_prof1pd.t_wo += m1_now_ms() - _tp; }
        return;
    }
    // 1. Optional Residual ADD (peer = nullptr!) + RMSNorm + Mul + Q8_0 -> act_q[0]/act_s[0]
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    {
        size_t off = 0;
        for (const void * p : {(const void *)&res_out, (const void *)&nullp,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&partial, (const void *)&nullp,
                               (const void *)&residual, (const void *)&norm_w}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&eps, 4, off));
        const bool safe_4cl = !res_out || (res_out != partial && res_out != residual);
        check(xpu_launch_config(4, 16));
        check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
    }

    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_attn_rms += _t - _tp; _tp = _t; }
    // 2. Fused QKV GEMV (3 x 4096 x 4096) -> gate_buf[0] (+0, +16KB, +32KB)
    void * q_buf = s.gate_buf[0]->data();
    void * k_buf = (char *)q_buf + 4096 * 4;
    void * v_buf = (char *)q_buf + 8192 * 4;
    m1_gemv_launch_unlocked(s, q_buf, k_buf, v_buf, wq, wk, wv, 3, 0);

    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_qkv += _t - _tp; _tp = _t; }
    // 3a. RoPE + KV write + Q/K/V peaks (H=32, kv_stride_elems=4096)
    auto & ls = s.layers[layer_idx];
    void * peaks_ptr = (char *)s.kv_peaks->data() + (size_t)layer_idx * 512;
    void * v_peaks_ptr = (char *)peaks_ptr + 256;
    const uint64_t cur_epoch = m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
    int reset_peaks = 0;
    if (pos_host == 0) {
        reset_peaks = 1;
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    } else if (!ls.seeded || ls.k_cache != k_cache || ls.v_cache != v_cache || ls.seeded_epoch != cur_epoch) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
        const int prefix_elems = pos_host * kv_stride_elems;
        { float z128[128] = {}; check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE)); }
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)k_cache, (float *)peaks_ptr, prefix_elems));
        check(xdnn::findmax<float16>(s.vendor, (const float16 *)v_cache, (float *)v_peaks_ptr, prefix_elems));
        check(xpu_wait());
        float km0 = 0.f, vm0 = 0.f;
        check(xpu_memcpy(&km0, peaks_ptr, 4, XPU_DEVICE_TO_HOST));
        check(xpu_memcpy(&vm0, v_peaks_ptr, 4, XPU_DEVICE_TO_HOST));
        float km4[4] = {km0, km0, km0, km0}, vm4[4] = {vm0, vm0, vm0, vm0};
        check(xpu_memcpy(peaks_ptr, km4, 16, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(v_peaks_ptr, vm4, 16, XPU_HOST_TO_DEVICE));
        m1_note_sdnn_clobber(id);
        ls.k_cache = k_cache; ls.v_cache = v_cache;
        ls.seeded = true; ls.seeded_epoch = cur_epoch;
    }

    const int s_aligned = ((pos_host + 1 + 31) / 32) * 32;
    const int kv_stride_bytes = kv_stride_elems * 2;
    const int rem = (pos_host + 1) & 31;
    {
        M1RopeKvCfgDevice cfg{};
        cfg.q_f16 = (unsigned long long)(uintptr_t)s.q_f16->data();
        cfg.q_ranges = (unsigned long long)(uintptr_t)s.q_ranges->data();
        cfg.k_cache = (unsigned long long)(uintptr_t)k_cache;
        cfg.v_cache = (unsigned long long)(uintptr_t)v_cache;
        cfg.peaks = (unsigned long long)(uintptr_t)peaks_ptr;
        cfg.q_in = (unsigned long long)(uintptr_t)q_buf;
        cfg.k_in = (unsigned long long)(uintptr_t)k_buf;
        cfg.v_in = (unsigned long long)(uintptr_t)v_buf;
        cfg.cos_sin_tab = (unsigned long long)(uintptr_t)s.cos_sin_tab->data();
        cfg.pos_ptr = (unsigned long long)(uintptr_t)pos_ptr;
        cfg.pos_arg = (pos_ptr != nullptr) ? 0 : pos_host;
        cfg.kv_stride_elems = kv_stride_elems;
        cfg.reset_peaks = (pos_ptr != nullptr) ? 0 : reset_peaks;
        void * cfg_dev = (char *)s.rope_cfgs->data() + (size_t)layer_idx * 128;
        if (!ls.cfg_valid || std::memcmp(&ls.last_cfg, &cfg, sizeof(cfg)) != 0) {
            check(xpu_memcpy(cfg_dev, &cfg, sizeof(cfg), XPU_HOST_TO_DEVICE));
            ls.last_cfg = cfg;
            ls.cfg_valid = true;
        }
        {
            size_t off = 0;
            check(xpu_launch_argument_set(&cfg_dev, 8, off));
            check(xpu_launch_config(4, 16));
            check(xpu_launch_async(s.k_rope_kv_h32.fn));
        }
    }
    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_rope += _t - _tp; _tp = _t; }
    {
        void * aq_out = s.act_q[0]->data();
        void * as_out = s.act_s[0]->data();
        const void * qf = s.q_f16->data();
        const void * qr = s.q_ranges->data();
        const void * mrow = (const char *)s.attn_mask_tab->data() + (size_t)rem * 128;
        void * scr = s.attn_scores->data();
        const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
        const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
        const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
        if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
        size_t off = 0;
        if (s_aligned <= 512) {
            for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                                   (const void *)&qf,
                                   (const void *)&k_cache, (const void *)&v_cache,
                                   (const void *)&qr, (const void *)&peaks_ptr,
                                   (const void *)&mrow, (const void *)&scr,
                                   (const void *)&kt_ptr, (const void *)&bt_ptr}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
            check(xpu_launch_argument_set(&kv_stride_bytes, 4, off)); off += 4;
            check(xpu_launch_argument_set(&scale, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_rope_flash_attn_h32.fn));
        } else {
            for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                                   (const void *)&k_cache, (const void *)&v_cache,
                                   (const void *)&qf, (const void *)&peaks_ptr, (const void *)&v_peaks_ptr,
                                   (const void *)&qr, (const void *)&mrow, (const void *)&scr,
                                   (const void *)&kt_ptr, (const void *)&bt_ptr}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&s_aligned, 4, off)); off += 4;
            check(xpu_launch_argument_set(&kv_stride_bytes, 4, off)); off += 4;
            check(xpu_launch_argument_set(&scale, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_flash_attn_fused_h32.fn));
        }
    }

    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_fa += _t - _tp; _tp = _t; }
    // 4. WO GEMV (4096 x 4096) -> wo_out
    m1_gemv_launch_unlocked(s, wo_out, nullptr, nullptr, wwo, nullptr, nullptr, 1, 0);
    if (g_m1_prof1pd.enabled) { xpu_wait(); g_m1_prof1pd.t_wo += m1_now_ms() - _tp; }
}

void m1_submit_1pd_ffn(M1DecodeWorkspace & ws, int id, int layer_idx,
                       void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                       const CommonQ4Weight * wg, const CommonQ4Weight * wu, bool swap_glu,
                       void * down_out, const CommonQ4Weight * wd)
{
    auto & s = *ws.impl_;
    require(id == 0 || id == 1);
    require(layer_idx >= 0 && layer_idx < 64);
    require(wg && wu && wd && wg->info().device == id && wu->info().device == id && wd->info().device == id);
    require(m1_1pd_ffn_ready(*wg, *wu, *wd));
    m1_require_f32_ptr(res_out);
    m1_require_f32_ptr(partial);
    m1_require_f32_ptr(residual);
    m1_require_f32_ptr(norm_w);
    m1_require_f32_ptr(down_out);
    m1_require_eps(eps);
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    check(xpu_set_device(id));

    double _tp = g_m1_prof1pd.enabled ? (xpu_wait(), m1_now_ms()) : 0.0;
    const CommonQ4Weight * w_gate_c = swap_glu ? wu : wg;
    const CommonQ4Weight * w_up_c   = swap_glu ? wg : wu;
    const bool gu4 = w_gate_c->pp_w4_ready() && w_up_c->pp_w4_ready();
    const bool down4 = wd->pp_w4_ready();
    if ((gu4 || (w_gate_c->v7_wave60() && w_up_c->v7_wave60())) && (down4 || wd->v7_wave60())) {
        auto & ls = s.layers[layer_idx];
        m1_flush_pending_w60(s);
        const bool use_l3_res = m1_l3_res_enabled() && (w_gate_c->info().k <= 4096) && (wd->info().n <= 4096);
        const void * partial_eff  = use_l3_res ? m1_resolve_l3_in(s, partial)  : partial;
        const void * residual_eff = use_l3_res ? m1_resolve_l3_in(s, residual) : residual;
        void * res_out_eff = use_l3_res ? m1_alloc_l3_res_out(s, res_out) : res_out;
        void * down_out_eff = down_out;
        if (use_l3_res && s.partial_buf && down_out == s.partial_buf->data()) {
            down_out_eff = s.l3_partial->data();
        }
        const bool safe_4cl = !res_out_eff || (res_out_eff != partial_eff && res_out_eff != residual_eff);
        if (!safe_4cl) {
            m1_launch_sdnn_rms_pt(s, res_out_eff, s.act_q[0]->data(), s.act_s[0]->data(), partial_eff, residual_eff, norm_w, eps);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_ffn_rms += _t - _tp; _tp = _t; }

        {
            const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
            const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
            const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
            if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
            M1GuWave60CfgDev gcfg{};
            gcfg.act_q_out = (uint64_t)(uintptr_t)s.act_q[1]->data();
            gcfg.act_s_out = (uint64_t)(uintptr_t)s.act_s[1]->data();
            gcfg.w_gate = (uint64_t)(uintptr_t)w_gate_c->data();
            gcfg.w_up   = (uint64_t)(uintptr_t)w_up_c->data();
            gcfg.ws_gate = (uint64_t)(uintptr_t)(gu4 ? w_gate_c->w8_scales_data() : w_gate_c->v7_ws_cl_data());
            gcfg.ws_up   = (uint64_t)(uintptr_t)(gu4 ? w_up_c->w8_scales_data() : w_up_c->v7_ws_cl_data());
            gcfg.act_q_in = (uint64_t)(uintptr_t)s.act_q[0]->data();
            gcfg.act_s_in = (uint64_t)(uintptr_t)s.act_s[0]->data();
            gcfg.sig_ktbl = (uint64_t)(uintptr_t)kt_ptr;
            gcfg.sig_btbl = (uint64_t)(uintptr_t)bt_ptr;
            gcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            gcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            gcfg.res_out = (uint64_t)(uintptr_t)res_out_eff;
            gcfg.partial = (uint64_t)(uintptr_t)partial_eff;
            gcfg.residual = (uint64_t)(uintptr_t)residual_eff;
            gcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
            gcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
            gcfg.eps = eps;
            gcfg.n_per_mat = w_gate_c->info().n;
            gcfg.k_val = w_gate_c->info().k;
            gcfg.rms_enable = safe_4cl ? 1 : 0;
            void * cfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 3) * 256ULL;
            if (!ls.gu_valid || std::memcmp(&ls.last_gu_cfg, &gcfg, sizeof(gcfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &gcfg, sizeof(gcfg), XPU_HOST_TO_DEVICE));
                ls.last_gu_cfg = gcfg; ls.gu_valid = true;
            }
            check(xpu_launch_argument_set(&cfg_dev, 8, 0));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(gu4 ? s.k_gu_pp4.fn : s.k_gu_swiglu_wave60.fn));
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_gu += _t - _tp; _tp = _t; }

        {
            M1Wave60CfgDev dcfg{};
            dcfg.y[0] = (uint64_t)(uintptr_t)down_out_eff;
            dcfg.w[0] = (uint64_t)(uintptr_t)wd->data();
            dcfg.ws[0] = (uint64_t)(uintptr_t)(down4 ? wd->w8_scales_data() : wd->v7_ws_cl_data());
            dcfg.act_q = (uint64_t)(uintptr_t)s.act_q[1]->data();
            dcfg.act_s4 = (uint64_t)(uintptr_t)s.act_s[1]->data();
            dcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
            dcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
            dcfg.n_per_mat = wd->info().n;
            dcfg.k_val = wd->info().k;
            dcfg.nmat = 1;
            dcfg.act_s_groups = 4;
            dcfg.rms_enable = 0;
            void * cfg_dev = (char *)s.w60_cfgs->data() + (size_t)(layer_idx * 5 + 4) * 256ULL;
            if (!ls.down_valid || std::memcmp(&ls.last_down_cfg, &dcfg, sizeof(dcfg)) != 0) {
                check(xpu_memcpy(cfg_dev, &dcfg, sizeof(dcfg), XPU_HOST_TO_DEVICE));
                ls.last_down_cfg = dcfg; ls.down_valid = true;
            }
            if (use_l3_res && s.partial_buf && down_out == s.partial_buf->data()) s.l3_partial_live = true;
            if (down4) {
                check(xpu_launch_argument_set(&cfg_dev, 8, 0));
                check(xpu_launch_config(4, 8));
                check(xpu_launch_async(s.k_down_pp4.fn));
            } else if (m1_w60_chain_enabled() && !g_m1_prof1pd.enabled) {
                s.pending_w60_cfg = cfg_dev;
            } else {
                m1_launch_w60_pair(s, cfg_dev, nullptr);
            }
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); g_m1_prof1pd.t_down += m1_now_ms() - _tp; }
        return;
    }
    // 1. Residual ADD (peer = nullptr!) + RMSNorm + Mul + Q8_0 -> act_q[0]/act_s[0]
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    {
        size_t off = 0;
        for (const void * p : {(const void *)&res_out, (const void *)&nullp,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&partial, (const void *)&nullp,
                               (const void *)&residual, (const void *)&norm_w}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&eps, 4, off));
        const bool safe_4cl = !res_out || (res_out != partial && res_out != residual);
        check(xpu_launch_config(4, 16));
        check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
    }

    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_ffn_rms += _t - _tp; _tp = _t; }
    // 2. Fused Gate + Up + SwiGLU + Q8_0 (n = 11008) -> act_q[1]/act_s[1]
    const CommonQ4Weight * w_gate = swap_glu ? wu : wg;
    const CommonQ4Weight * w_up   = swap_glu ? wg : wu;
    void * aq_out = s.act_q[1]->data();
    void * as_out = s.act_s[1]->data();
    const void * Wg_ptr = w_gate->data();
    const void * Wu_ptr = w_up->data();
    const void * wsg_ptr = w_gate->w8_scales_data();
    const void * wsu_ptr = w_up->w8_scales_data();
    const uint64_t se = m1_sig_epoch[id].load(std::memory_order_relaxed);
    const void * kt_ptr = (!s.sig_loaded || s.sig_loaded_epoch != se) ? s.sig_ktbl->data() : nullptr;
    const void * bt_ptr = kt_ptr ? s.sig_btbl->data() : nullptr;
    if (kt_ptr) { s.sig_loaded = true; s.sig_loaded_epoch = se; }
    int n_ffn = w_gate->info().n;
    {
        size_t off = 0;
        const bool gu_wave = w_gate->v7_wave102() && w_up->v7_wave102();
        const void * eye = s.i16_ident->data();
        for (const void * p : {(const void *)&aq_out, (const void *)&as_out,
                               (const void *)&Wg_ptr, (const void *)&Wu_ptr,
                               (const void *)&aq, (const void *)&as,
                               (const void *)&kt_ptr, (const void *)&bt_ptr,
                               (const void *)&wsg_ptr, (const void *)&wsu_ptr}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        if (gu_wave) {
            check(xpu_launch_argument_set(&eye, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_ffn, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(gu_wave ? s.k_gu_swiglu_wave102.fn : s.k_gu_swiglu.fn));
    }

    if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_gu += _t - _tp; _tp = _t; }
    // 3. Down GEMV (4096 x 11008) -> down_out
    if (wd->v7_wave102()) {
        m1_gemv_launch_unlocked(s, down_out, nullptr, nullptr, wd, nullptr, nullptr, 1, 1);
    } else {
        const void * Wd = wd->data();
        const void * wsd = wd->w8_scales_data();
        int n_val = wd->info().n;
        size_t off = 0;
        for (const void * p : {(const void *)&down_out, (const void *)&Wd,
                               (const void *)&aq_out, (const void *)&as_out, (const void *)&wsd}) {
            check(xpu_launch_argument_set(p, 8, off)); off += 8;
        }
        check(xpu_launch_argument_set(&n_val, 4, off));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_gemv_down_k11008.fn));
    }
    if (g_m1_prof1pd.enabled) { xpu_wait(); g_m1_prof1pd.t_down += m1_now_ms() - _tp; }
}

void m1_submit_1pd_final_lmhead(M1DecodeWorkspace & ws, int id,
                                void * res_out, void * norm_out,
                                const void * partial, const void * residual, const void * norm_w, float eps,
                                void * logits_out, const Q6KWeight & w_out)
{
    auto & s = *ws.impl_;
    require(id == 0 || id == 1);
    require(w_out.info().device == id && w_out.info().k == 4096 && w_out.info().n >= 256 &&
            w_out.info().n <= 32000 && (w_out.info().n % 64) == 0 && w_out.impl_->ready);
    m1_require_opt_f32_ptr(res_out);
    m1_require_opt_f32_ptr(norm_out);
    m1_require_f32_ptr(partial);
    m1_require_f32_ptr(residual);
    m1_require_f32_ptr(norm_w);
    require(logits_out && (uintptr_t)logits_out % 256 == 0);
    m1_require_eps(eps);
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    const int n_vocab = w_out.info().n;
    const bool use_q4_lm = m1_lmhead_q4_enabled() && (w_out.info().k == 4096) && ((n_vocab % 256) == 0);
    const bool use_lf_w8 = !use_q4_lm && (w_out.info().k == 4096) && ((n_vocab % 256) == 0);
    const void * wp_lf = use_lf_w8 ? q6_ensure_w8_sdnn_lf(*w_out.impl_, s.k_pack_lf) : nullptr;
    const bool ok_q4_lm = use_q4_lm && q6_ensure_q4_wave60(*w_out.impl_);
    check(xpu_set_device(id));

    double _tp = g_m1_prof1pd.enabled ? (xpu_wait(), m1_now_ms()) : 0.0;
    const void * partial_eff  = m1_resolve_l3_in(s, partial);
    const void * residual_eff = m1_resolve_l3_in(s, residual);
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();

    if (ok_q4_lm && norm_out == nullptr) {
        const bool safe_4cl = !res_out || (res_out != partial_eff && res_out != residual_eff);
        if (!safe_4cl) {
            m1_flush_pending_w60(s);
            m1_launch_sdnn_rms_pt(s, res_out, aq, as, partial_eff, residual_eff, norm_w, eps);
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_final_rms += _t - _tp; _tp = _t; }
        M1Wave60CfgDev lcfg{};
        lcfg.y[0] = (uint64_t)(uintptr_t)logits_out;
        lcfg.w[0] = (uint64_t)(uintptr_t)w_out.impl_->q4_w60_data->data();
        lcfg.ws[0] = (uint64_t)(uintptr_t)w_out.impl_->q4_w60_ws_cl->data();
        lcfg.act_q = (uint64_t)(uintptr_t)aq;
        lcfg.act_s4 = (uint64_t)(uintptr_t)as;
        lcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
        lcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        lcfg.res_out = (uint64_t)(uintptr_t)res_out;
        lcfg.partial = (uint64_t)(uintptr_t)partial_eff;
        lcfg.residual = (uint64_t)(uintptr_t)residual_eff;
        lcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
        lcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
        lcfg.eps = eps;
        lcfg.n_per_mat = n_vocab; lcfg.k_val = w_out.info().k;
        lcfg.nmat = 1; lcfg.act_s_groups = 1; lcfg.rms_enable = safe_4cl ? 1 : 0;
        void * cfg_dev = (char *)s.w60_cfgs->data() + 320ULL * 256ULL;
        if (!s.lmq4_valid || std::memcmp(&s.last_lmq4_cfg, &lcfg, sizeof(lcfg)) != 0) {
            check(xpu_memcpy(cfg_dev, &lcfg, sizeof(lcfg), XPU_HOST_TO_DEVICE));
            s.last_lmq4_cfg = lcfg; s.lmq4_valid = true;
        }
        m1_launch_w60_or_chain(s, cfg_dev);
    } else if (wp_lf != nullptr && norm_out == nullptr) {
        m1_flush_pending_w60(s);
        m1_launch_sdnn_rms_pt(s, res_out, aq, as, partial_eff, residual_eff, norm_w, eps);
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_final_rms += _t - _tp; _tp = _t; }
        M1LmHeadW8LfCfgDev lcfg{};
        lcfg.y = (uint64_t)(uintptr_t)logits_out;
        lcfg.w = (uint64_t)(uintptr_t)wp_lf;
        lcfg.ws = (uint64_t)(uintptr_t)w_out.impl_->w8_scales->data();
        lcfg.act_q = (uint64_t)(uintptr_t)aq;
        lcfg.act_s = (uint64_t)(uintptr_t)as;
        lcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        lcfg.my_tiles = (n_vocab / 64) / 4;
        void * cfg_dev = (char *)s.w60_cfgs->data() + 321ULL * 256ULL;
        if (!s.lmw8_valid || std::memcmp(&s.last_lmw8_cfg, &lcfg, sizeof(lcfg)) != 0) {
            check(xpu_memcpy(cfg_dev, &lcfg, sizeof(lcfg), XPU_HOST_TO_DEVICE));
            s.last_lmw8_cfg = lcfg; s.lmw8_valid = true;
        }
        uint32_t zero_seq = 0u;
        check(xpu_launch_argument_set(&cfg_dev, 8, 0));
        check(xpu_launch_argument_set(&zero_seq, 4, 8));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_lmhead_w8_lf.fn));
    } else {
        m1_flush_pending_w60(s);
        partial = partial_eff; residual = residual_eff;
        const void * wp_sdnn = q6_ensure_w8_sdnn_full(*w_out.impl_);
        require(wp_sdnn != nullptr);
        const void * ws_ptr = w_out.impl_->w8_scales->data();
        void * nullp = nullptr;
        {
            size_t off = 0;
            for (const void * p : {(const void *)&res_out, (const void *)&norm_out,
                                   (const void *)&aq, (const void *)&as,
                                   (const void *)&partial, (const void *)&nullp,
                                   (const void *)&residual, (const void *)&norm_w}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&eps, 4, off));
            const bool safe_4cl = !res_out || (res_out != partial && res_out != residual);
            check(xpu_launch_config(4, 16));
            check(xpu_launch_async(safe_4cl ? s.k_sum_rms_4cl.fn : s.k_sum_rms.fn));
        }
        if (g_m1_prof1pd.enabled) { xpu_wait(); double _t = m1_now_ms(); g_m1_prof1pd.t_final_rms += _t - _tp; _tp = _t; }
        {
            size_t off = 0;
            for (const void * p : {(const void *)&logits_out, (const void *)&wp_sdnn, (const void *)&ws_ptr,
                                   (const void *)&aq, (const void *)&as}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&n_vocab, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_lmhead_w8.fn));
        }
    }
    if (g_m1_prof1pd.enabled) { xpu_wait(); g_m1_prof1pd.t_lmhead += m1_now_ms() - _tp; g_m1_prof1pd.tokens++; }
}

void * m1_lm_peer_buf(M1DecodeWorkspace & ws, int id) {
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    return s.lm_peer_buf->data();
}

void m1_prepare_tp_lmhead(M1DecodeWorkspace & ws, int id, const Q6KWeight & w_out) {
    auto & s = *ws.impl_;
    std::lock_guard<std::recursive_mutex> lock(mutex);
    m1_ensure_init(s, id);
    if (w_out.info().k == 4096 && (w_out.info().n % 256) == 0) {
        static const bool use_q4_lm = []() { const char * e = std::getenv("KUNLUN_TP_LMHEAD_Q4"); return e && std::strcmp(e, "0") != 0; }();
        if (use_q4_lm) {
            const int t0 = (id == 0) ? 0 : 63;
            const int nt = (id == 0) ? 63 : 62;
            q6_ensure_q4_wave60_tp(*w_out.impl_, t0, nt);
        } else {
            q6_ensure_w8_sdnn_lf(*w_out.impl_, s.k_pack_lf);
        }
        m1_note_sdnn_clobber(id);
    }
}

void m1_submit_tp_final_lmhead(M1DecodeWorkspace & ws, int id,
                               void * logits_out, const void * partial, const void * residual,
                               const void * norm_w, float eps, const Q6KWeight & w_out,
                               int tile_start, int my_tiles,
                               const void * peer_override, uint32_t expect_seq)
{
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    check(xpu_set_device(id));
    const void * peer = peer_override ? peer_override : s.peer_recv->data();
    static const bool use_q4_lm = []() { const char * e = std::getenv("KUNLUN_TP_LMHEAD_Q4"); return e && std::strcmp(e, "0") != 0; }();
    if (use_q4_lm && w_out.impl_->q4_w60_tp_data && w_out.impl_->q4_w60_tp_ws_cl &&
        w_out.impl_->q4_w60_tp_t0 == tile_start && w_out.impl_->q4_w60_tp_nt == my_tiles) {
        M1Qkv1RmsCfgDev qcfg{};
        qcfg.y_qkv = (uint64_t)(uintptr_t)logits_out;
        qcfg.w_qkv = (uint64_t)(uintptr_t)w_out.impl_->q4_w60_tp_data->data();
        qcfg.ws_qkv = (uint64_t)(uintptr_t)w_out.impl_->q4_w60_tp_ws_cl->data();
        qcfg.i16_ident = (uint64_t)(uintptr_t)s.i16_ident->data();
        qcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
        qcfg.res_out = 0;
        qcfg.partial = (uint64_t)(uintptr_t)partial;
        qcfg.peer = (uint64_t)(uintptr_t)peer;
        qcfg.residual = (uint64_t)(uintptr_t)residual;
        qcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
        qcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
        qcfg.eps = eps;
        qcfg.n_val = my_tiles * 256;
        qcfg.k_val = 4096;
        qcfg.pad0 = 0;
        void * cfg_dev = (char *)s.w60_cfgs->data() + 322ULL * 256ULL;
        if (!s.lmq4_tp_valid || std::memcmp(&s.last_lmq4_tp_cfg, &qcfg, sizeof(qcfg)) != 0) {
            check(xpu_memcpy(cfg_dev, &qcfg, sizeof(qcfg), XPU_HOST_TO_DEVICE));
            s.last_lmq4_tp_cfg = qcfg; s.lmq4_tp_valid = true;
        }
        check(xpu_launch_argument_set(&cfg_dev, 8, 0));
        check(xpu_launch_argument_set(&expect_seq, 4, 8));
        check(xpu_launch_config(4, 8));
        check(xpu_launch_async(s.k_qkv1_rms_wave60.fn));
        return;
    }

    const void * wp_lf = w_out.impl_->w8_sdnn_lf_ready ? w_out.impl_->w8_sdnn_lf->data() : nullptr;
    require(wp_lf != nullptr);
    M1LmHeadW8LfCfgDev lcfg{};
    lcfg.y = (uint64_t)(uintptr_t)logits_out;
    lcfg.w = (uint64_t)(uintptr_t)((const char *)wp_lf + (size_t)tile_start * 4ULL * 8ULL * 32768ULL);
    lcfg.ws = (uint64_t)(uintptr_t)((const float *)w_out.impl_->w8_scales->data() + (size_t)tile_start * 256ULL);
    lcfg.act_q = 0;
    lcfg.act_s = 0;
    lcfg.tags = (uint64_t)(uintptr_t)s.w60_tags->data();
    lcfg.my_tiles = my_tiles;
    lcfg.partial = (uint64_t)(uintptr_t)partial;
    lcfg.peer = (uint64_t)(uintptr_t)peer;
    lcfg.residual = (uint64_t)(uintptr_t)residual;
    lcfg.norm_w = (uint64_t)(uintptr_t)norm_w;
    lcfg.rms_scratch = (uint64_t)(uintptr_t)s.rms_scratch->data();
    lcfg.eps = eps;
    lcfg.pad2 = 0;
    void * cfg_dev = (char *)s.w60_cfgs->data() + 321ULL * 256ULL;
    if (!s.lmw8_valid || std::memcmp(&s.last_lmw8_cfg, &lcfg, sizeof(lcfg)) != 0) {
        check(xpu_memcpy(cfg_dev, &lcfg, sizeof(lcfg), XPU_HOST_TO_DEVICE));
        s.last_lmw8_cfg = lcfg; s.lmw8_valid = true;
    }
    check(xpu_launch_argument_set(&cfg_dev, 8, 0));
    check(xpu_launch_argument_set(&expect_seq, 4, 8));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(s.k_lmhead_w8_lf.fn));
}

void * m1_l3_res_buf(M1DecodeWorkspace & ws, int id, int slot) {
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    return s.l3_res[slot & 1]->data();
}

const void * m1_cache_norm_w(M1DecodeWorkspace & ws, int id, int slot, const void * hbm_norm_w) {
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    if (slot < 0 || slot >= 65 || !s.l3_norm_w) return hbm_norm_w;
    void * dst = (char *)s.l3_norm_w->data() + (size_t)slot * 4096ULL * 4ULL;
    if (s.l3_norm_w_src[slot] != hbm_norm_w) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        select(id);
        check(xpu_memcpy(dst, hbm_norm_w, 4096 * 4, XPU_DEVICE_TO_DEVICE));
        check(xpu_wait());
        s.l3_norm_w_src[slot] = hbm_norm_w;
    }
    return dst;
}
