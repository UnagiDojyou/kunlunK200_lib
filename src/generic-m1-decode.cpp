#include "llama7b-internal.h"
#include "q4-internal.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace kunlun {

namespace detail __attribute__((visibility("hidden"))) {

struct GenM1Wave60CfgDev {
    uint64_t y[3], w[3], ws[3];
    uint64_t act_q, act_s, i16_ident, tags;
    uint64_t res_out, partial, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_mat[3];
    int32_t  k_val;
    int32_t  nmat;
    int32_t  as_mode;
    int32_t  rms_enable;
    int32_t  pad0;
};

struct GenM1RopeFaCfgDev {
    uint64_t act_q;
    uint64_t act_s;
    uint64_t q_i16;
    uint64_t q_in;
    uint64_t k_in;
    uint64_t v_in;
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t peaks;
    uint64_t cos_sin_tab;
    uint64_t mask_row;
    uint64_t scratch;
    uint64_t sig_ktbl;
    uint64_t sig_btbl;
    uint64_t pos_ptr;
    int32_t  H_kv;
    int32_t  D;
    int32_t  kv_stride_elems;
    int32_t  rope_neox;
    float    scale;
    int32_t  pad0;
};

struct GenGuWave60CfgDev {
    uint64_t act_q_out, act_s_out;
    uint64_t w_gate, w_up, ws_gate, ws_up;
    uint64_t act_q_in, act_s_in;
    uint64_t sig_ktbl, sig_btbl;
    uint64_t i16_ident, tags;
    uint64_t res_out, partial, residual, norm_w, rms_scratch;
    float    eps;
    int32_t  n_per_mat, k_val, rms_enable, pad1;
};

struct GenM1LayerState {
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    uint64_t seeded_epoch = 0;
    bool seeded = false;
    GenM1Wave60CfgDev last_qkv{}; bool qkv_valid = false;
    GenM1RopeFaCfgDev last_rfa{}; bool rfa_valid = false;
    GenM1Wave60CfgDev last_wo{};  bool wo_valid  = false;
    GenGuWave60CfgDev last_gu{};  bool gu_valid  = false;
    GenM1Wave60CfgDev last_dn{};  bool dn_valid  = false;
};

} // namespace detail

struct __attribute__((visibility("hidden"))) GenericM1Workspace::Impl {
    int id = -1;
    Kernel::Impl k_rms;
    Kernel::Impl k_w60;
    Kernel::Impl k_rfa;
    Kernel::Impl k_gu;
    xdnn::Context * vendor = nullptr;

    std::unique_ptr<detail::M1L3Buf> l3_res[2];
    std::unique_ptr<detail::M1L3Buf> l3_partial;
    std::unique_ptr<detail::M1L3Buf> l3_qkv;
    std::unique_ptr<detail::M1L3Buf> l3_act_q[2];
    std::unique_ptr<detail::M1L3Buf> l3_act_s[2];
    std::unique_ptr<detail::M1L3Buf> l3_q_i16;
    std::unique_ptr<detail::M1L3Buf> l3_fa_scratch;
    std::unique_ptr<detail::M1L3Buf> l3_peaks;
    std::unique_ptr<detail::M1L3Buf> l3_rms_scratch;
    size_t l3_embd_cap = 0;
    size_t l3_ff_cap = 0;

    std::unique_ptr<Buffer> sig_ktbl;
    std::unique_ptr<Buffer> sig_btbl;
    std::unique_ptr<Buffer> mask_tab;
    std::unique_ptr<Buffer> i16_ident;
    std::unique_ptr<Buffer> w60_tags;
    std::unique_ptr<Buffer> cfgs;
    std::unique_ptr<Buffer> cos_sin_tab;
    int cos_sin_max_s = 0;
    int cos_sin_d = 0;
    float cos_sin_fb = 0.0f;
    float cos_sin_fs = 0.0f;
    std::vector<float> cos_sin_ff;

    bool sig_loaded = false;
    uint64_t sig_loaded_epoch = 0;
    detail::GenM1LayerState layers[64];

    ~Impl() {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (id >= 0) {
            select(id);
            check(xpu_wait());
            for (auto * k : {&k_rms, &k_w60, &k_rfa, &k_gu}) {
                if (k->code) check(xpu_free(k->code));
            }
            if (vendor) { xdnn::destroy_context(vendor); vendor = nullptr; }
        }
    }
};

GenericM1Workspace::GenericM1Workspace() : impl_(new Impl{}) {}
GenericM1Workspace::~GenericM1Workspace() { delete impl_; }

static void gen_m1_ensure_init(GenericM1Workspace::Impl & s, int id, int n_embd, int n_ff) {
    select(id);
    if (s.id != id) {
        s.id = id;
        load_kernel(s.k_rms, "kunlun-gen-m1-rms-pt", id, true);
        load_kernel(s.k_w60, "kunlun-gen-m1-wave60", id, true);
        load_kernel(s.k_rfa, "kunlun-gen-m1-rope-fa", id, true);
        load_kernel(s.k_gu,  "kunlun-gen-gu-swiglu-wave60", id, true);

        s.l3_fa_scratch.reset(new detail::M1L3Buf(id, aligned(4ULL * 32768ULL)));
        s.l3_peaks.reset(new detail::M1L3Buf(id, aligned(64ULL * 512ULL)));
        s.l3_act_s[0].reset(new detail::M1L3Buf(id, aligned(256ULL)));
        s.l3_act_s[1].reset(new detail::M1L3Buf(id, aligned(256ULL)));
        s.l3_rms_scratch.reset(new detail::M1L3Buf(id, aligned(256ULL + 4ULL * 4096ULL)));
        {
            std::vector<float> z(64 * 128, 0.0f);
            check(xpu_memcpy(s.l3_peaks->data(), z.data(), z.size() * 4, XPU_HOST_TO_DEVICE));
        }
        s.sig_ktbl.reset(new Buffer(id, aligned(512 * 16 * 4)));
        s.sig_btbl.reset(new Buffer(id, aligned(512 * 16 * 4)));
        {
            std::vector<float> kt(512 * 16), bt(512 * 16);
            for (int i = 0; i < 512; ++i) {
                double x0 = i / 32.0, x1 = (i + 1) / 32.0;
                double y0 = std::tanh(x0), y1 = std::tanh(x1);
                double kv = (y1 - y0) / (x1 - x0), bv = y0 - kv * x0;
                for (int b = 0; b < 16; ++b) {
                    kt[i * 16 + b] = (float)kv;
                    bt[i * 16 + b] = (float)bv;
                }
            }
            check(xpu_memcpy(s.sig_ktbl->data(), kt.data(), kt.size() * 4, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(s.sig_btbl->data(), bt.data(), bt.size() * 4, XPU_HOST_TO_DEVICE));
        }
        s.mask_tab.reset(new Buffer(id, aligned(32 * 32 * 4)));
        {
            std::vector<float> mt(32 * 32, 0.0f);
            for (int rem = 0; rem < 32; ++rem) {
                const int valid = (rem == 0) ? 32 : rem;
                for (int j = valid; j < 32; ++j) mt[rem * 32 + j] = -500.0f;
            }
            check(xpu_memcpy(s.mask_tab->data(), mt.data(), mt.size() * 4, XPU_HOST_TO_DEVICE));
        }
        s.i16_ident.reset(new Buffer(id, aligned(1024)));
        {
            std::vector<int8_t> eye(1024, 0);
            for (int i = 0; i < 32; ++i) eye[i * 32 + i] = 1;
            check(xpu_memcpy(s.i16_ident->data(), eye.data(), eye.size(), XPU_HOST_TO_DEVICE));
        }
        s.w60_tags.reset(new Buffer(id, aligned(2048 * 16 * 4)));
        {
            std::vector<float> tags(2048 * 16, 0.0f);
            for (int i = 0; i < 2048; ++i) for (int j = 0; j < 4; ++j) tags[i * 16 + j] = (float)i;
            check(xpu_memcpy(s.w60_tags->data(), tags.data(), tags.size() * 4, XPU_HOST_TO_DEVICE));
        }
        // Per-layer device config slots: 5 slots x 256B per layer x 64 layers = 80 KiB
        s.cfgs.reset(new Buffer(id, aligned(64ULL * 5ULL * 256ULL)));
        check(xpu_wait());
    }
    if ((size_t)n_embd > s.l3_embd_cap) {
        const size_t ebytes = aligned((size_t)n_embd * 4ULL);
        s.l3_res[0].reset(new detail::M1L3Buf(id, ebytes));
        s.l3_res[1].reset(new detail::M1L3Buf(id, ebytes));
        s.l3_partial.reset(new detail::M1L3Buf(id, ebytes));
        s.l3_qkv.reset(new detail::M1L3Buf(id, aligned((size_t)n_embd * 3ULL * 4ULL)));
        s.l3_q_i16.reset(new detail::M1L3Buf(id, aligned((size_t)n_embd * 2ULL)));
        s.l3_embd_cap = (size_t)n_embd;
    }
    const size_t max_act = std::max<size_t>((size_t)n_embd, (size_t)n_ff);
    if (max_act > s.l3_ff_cap) {
        s.l3_act_q[0].reset(new detail::M1L3Buf(id, aligned(max_act + 256ULL)));
        s.l3_act_q[1].reset(new detail::M1L3Buf(id, aligned(max_act + 256ULL)));
        s.l3_ff_cap = max_act;
    }
}

static void gen_m1_ensure_cos_sin(
    GenericM1Workspace::Impl & s, int id, int min_s, int D,
    float freq_base, float freq_scale, const float * freq_factors)
{
    const int d_half = D / 2;
    bool ff_match = (freq_factors == nullptr) ? s.cos_sin_ff.empty()
        : ((int)s.cos_sin_ff.size() == d_half && std::memcmp(s.cos_sin_ff.data(), freq_factors, (size_t)d_half * 4) == 0);
    if (s.cos_sin_tab && s.cos_sin_max_s >= min_s && s.cos_sin_d == D &&
        s.cos_sin_fb == freq_base && s.cos_sin_fs == freq_scale && ff_match) {
        return;
    }
    int cap = std::max(min_s, 1024);
    std::vector<float> tab((size_t)cap * (size_t)D);
    const float theta_scale = std::pow(freq_base, -2.0f / (float)D);
    for (int t = 0; t < cap; ++t) {
        float theta = (float)t;
        for (int j = 0; j < d_half; ++j) {
            float angle = (freq_factors ? (theta / freq_factors[j]) : theta) * freq_scale;
            tab[(size_t)t * (size_t)D + 2 * j]     = std::cos(angle);
            tab[(size_t)t * (size_t)D + 2 * j + 1] = std::sin(angle);
            theta *= theta_scale;
        }
    }
    select(id);
    s.cos_sin_tab.reset(new Buffer(id, aligned(tab.size() * sizeof(float))));
    check(xpu_memcpy(s.cos_sin_tab->data(), tab.data(), tab.size() * sizeof(float), XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    s.cos_sin_max_s = cap;
    s.cos_sin_d = D;
    s.cos_sin_fb = freq_base;
    s.cos_sin_fs = freq_scale;
    if (freq_factors) s.cos_sin_ff.assign(freq_factors, freq_factors + d_half);
    else s.cos_sin_ff.clear();
}

static inline void launch_gen_rms(
    Kernel::Impl & k_rms, void * res_out, void * act_q, void * act_s, void * norm_f32_out,
    const void * partial, const void * residual, const void * norm_w, void * scratch, int K, float eps)
{
    size_t off = 0;
    for (const void * p : { (const void *)&res_out, (const void *)&act_q, (const void *)&act_s,
                            (const void *)&norm_f32_out, (const void *)&partial, (const void *)&residual,
                            (const void *)&norm_w, (const void *)&scratch }) {
        check(xpu_launch_argument_set(p, 8, off)); off += 8;
    }
    check(xpu_launch_argument_set(&K, 4, off)); off += 4;
    check(xpu_launch_argument_set(&eps, 4, off));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(k_rms.fn));
}

static inline void launch_cfg_kernel(Kernel::Impl & k, void * cfg_dev) {
    check(xpu_launch_argument_set(&cfg_dev, 8, 0));
    check(xpu_launch_config(4, 8));
    check(xpu_launch_async(k.fn));
}

void generic_m1_execute(GenericM1Workspace & ws, const GenericM1RunSpec & spec) {
    auto & s = *ws.impl_;
    const int id = spec.device;
    require(id == 0 || id == 1);
    require(spec.n_layers > 0 && spec.n_layers <= 64);
    require(spec.n_embd >= 1920 && spec.n_embd <= 4096 && (spec.n_embd % 256) == 0);
    require(spec.n_ff >= 256 && spec.n_ff <= 15872 && (spec.n_ff % 256) == 0);
    require(spec.n_head == 32 && (spec.n_head_kv == 4 || spec.n_head_kv == 8 || spec.n_head_kv == 16 || spec.n_head_kv == 32));
    require(spec.head_dim == 64 || spec.head_dim == 128);
    require(spec.pos_host >= 0 && spec.pos_host < 1024);
    require(spec.embd_f32 && spec.layers && spec.final_norm_w && spec.final_norm_f32);

    {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        gen_m1_ensure_init(s, id, spec.n_embd, spec.n_ff);
        gen_m1_ensure_cos_sin(s, id, spec.pos_host + 16, spec.head_dim,
                              spec.rope_freq_base, spec.rope_freq_scale, spec.rope_freq_factors);
    }
    check(xpu_set_device(id));

    const int n_embd = spec.n_embd;
    const int n_ff   = spec.n_ff;
    const int kv_dim = spec.n_head_kv * spec.head_dim;
    const int s_aligned = ((spec.pos_host + 1 + 31) / 32) * 32;
    const int rem = (spec.pos_host + 1) & 31;

    void * l3_res0    = s.l3_res[0]->data();
    void * l3_res1    = s.l3_res[1]->data();
    void * l3_partial = s.l3_partial->data();
    void * q_buf      = s.l3_qkv->data();
    void * k_buf      = (char *)q_buf + (size_t)n_embd * 4ULL;
    void * v_buf      = (char *)k_buf + (size_t)n_embd * 4ULL;
    void * act_q      = s.l3_act_q[0]->data();
    void * act_s      = s.l3_act_s[0]->data();
    void * act_q_out  = s.l3_act_q[1]->data();
    void * act_s_out  = s.l3_act_s[1]->data();
    void * rms_scr    = s.l3_rms_scratch->data();
    const void * eye  = s.i16_ident->data();
    const void * tags = s.w60_tags->data();

    const uint64_t cur_kv_epoch = detail::m1_kv_inval_epoch[id].load(std::memory_order_relaxed);
    const void * cur_res = spec.embd_f32;

    for (int l = 0; l < spec.n_layers; ++l) {
        const auto & L = spec.layers[l];
        auto & ls = s.layers[l];
        char * lcfg_base = (char *)s.cfgs->data() + (size_t)l * 5ULL * 256ULL;

        // 1. Fused Attn ResAdd + RMSNorm + Unified Q+K+V Wave60 GEMV (1 single launch!)
        {
            detail::GenM1Wave60CfgDev qcfg{};
            qcfg.y[0] = (uint64_t)(uintptr_t)q_buf;
            qcfg.y[1] = (uint64_t)(uintptr_t)k_buf;
            qcfg.y[2] = (uint64_t)(uintptr_t)v_buf;
            qcfg.w[0] = (uint64_t)(uintptr_t)L.wq->data();
            qcfg.w[1] = (uint64_t)(uintptr_t)L.wk->data();
            qcfg.w[2] = (uint64_t)(uintptr_t)L.wv->data();
            qcfg.ws[0] = (uint64_t)(uintptr_t)L.wq->v7_ws_cl_data();
            qcfg.ws[1] = (uint64_t)(uintptr_t)L.wk->v7_ws_cl_data();
            qcfg.ws[2] = (uint64_t)(uintptr_t)L.wv->v7_ws_cl_data();
            qcfg.i16_ident = (uint64_t)(uintptr_t)eye;
            qcfg.tags      = (uint64_t)(uintptr_t)tags;
            qcfg.res_out   = (uint64_t)(uintptr_t)((l == 0) ? nullptr : l3_res0);
            qcfg.partial   = (uint64_t)(uintptr_t)((l == 0) ? nullptr : l3_partial);
            qcfg.residual  = (uint64_t)(uintptr_t)cur_res;
            qcfg.norm_w    = (uint64_t)(uintptr_t)L.attn_norm_w;
            qcfg.rms_scratch = (uint64_t)(uintptr_t)rms_scr;
            qcfg.eps       = L.attn_eps;
            qcfg.n_mat[0]  = n_embd;
            qcfg.n_mat[1]  = kv_dim;
            qcfg.n_mat[2]  = kv_dim;
            qcfg.k_val     = n_embd;
            qcfg.nmat      = 3;
            qcfg.as_mode   = 1;
            qcfg.rms_enable = 1;

            void * dev_p = lcfg_base + 0 * 256;
            if (!ls.qkv_valid || std::memcmp(&ls.last_qkv, &qcfg, sizeof(qcfg)) != 0) {
                check(xpu_memcpy(dev_p, &qcfg, sizeof(qcfg), XPU_HOST_TO_DEVICE));
                ls.last_qkv = qcfg; ls.qkv_valid = true;
            }
            launch_cfg_kernel(s.k_w60, dev_p);
            if (l > 0) cur_res = l3_res0;
        }

        // 2. Seed KV peaks if needed
        void * peaks_ptr = (char *)s.l3_peaks->data() + (size_t)l * 512ULL;
        void * v_peaks_ptr = (char *)peaks_ptr + 256ULL;
        int reset_peaks = 0;
        if (spec.pos_host == 0) {
            reset_peaks = 1;
            ls.k_cache = L.k_cache; ls.v_cache = L.v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_kv_epoch;
        } else if (!ls.seeded || ls.k_cache != L.k_cache || ls.v_cache != L.v_cache || ls.seeded_epoch != cur_kv_epoch) {
            std::lock_guard<std::recursive_mutex> lock(mutex);
            if (!s.vendor) { s.vendor = xdnn::create_context(); require(s.vendor); s.vendor->set_ncluster(4); }
            const int prefix_elems = spec.pos_host * kv_dim;
            float z128[128] = {};
            check(xpu_memcpy(peaks_ptr, z128, 512, XPU_HOST_TO_DEVICE));
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)L.k_cache, (float *)peaks_ptr, prefix_elems));
            check(xdnn::findmax<float16>(s.vendor, (const float16 *)L.v_cache, (float *)v_peaks_ptr, prefix_elems));
            check(xpu_wait());
            float km0 = 0.f, vm0 = 0.f;
            check(xpu_memcpy(&km0, peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            check(xpu_memcpy(&vm0, v_peaks_ptr, 4, XPU_DEVICE_TO_HOST));
            float km64[64] = {}, vm64[64] = {};
            for (int c = 0; c < 4; ++c) { km64[c * 16] = km0; vm64[c * 16] = vm0; km64[c] = km0; vm64[c] = vm0; }
            check(xpu_memcpy(peaks_ptr, km64, 256, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(v_peaks_ptr, vm64, 256, XPU_HOST_TO_DEVICE));
            detail::m1_note_sdnn_clobber(id);
            ls.k_cache = L.k_cache; ls.v_cache = L.v_cache;
            ls.seeded = true; ls.seeded_epoch = cur_kv_epoch;
        }

        // 3. Fused RoPE + KV Cache Write + FlashAttention + 4-cluster Q8 Quant
        {
            const uint64_t se = detail::m1_sig_epoch[id].load(std::memory_order_relaxed);
            const int load_sig = (!s.sig_loaded || s.sig_loaded_epoch != se) ? 1 : 0;
            if (load_sig) { s.sig_loaded = true; s.sig_loaded_epoch = se; }

            detail::GenM1RopeFaCfgDev rcfg{};
            rcfg.act_q = (uint64_t)(uintptr_t)act_q;
            rcfg.act_s = (uint64_t)(uintptr_t)act_s;
            rcfg.q_i16 = (uint64_t)(uintptr_t)s.l3_q_i16->data();
            rcfg.q_in  = (uint64_t)(uintptr_t)q_buf;
            rcfg.k_in  = (uint64_t)(uintptr_t)k_buf;
            rcfg.v_in  = (uint64_t)(uintptr_t)v_buf;
            rcfg.k_cache = (uint64_t)(uintptr_t)L.k_cache;
            rcfg.v_cache = (uint64_t)(uintptr_t)L.v_cache;
            rcfg.peaks   = (uint64_t)(uintptr_t)peaks_ptr;
            rcfg.cos_sin_tab = (uint64_t)(uintptr_t)s.cos_sin_tab->data();
            rcfg.mask_row = (uint64_t)(uintptr_t)s.mask_tab->data();
            rcfg.scratch  = (uint64_t)(uintptr_t)s.l3_fa_scratch->data();
            rcfg.sig_ktbl = (uint64_t)(uintptr_t)s.sig_ktbl->data();
            rcfg.sig_btbl = (uint64_t)(uintptr_t)s.sig_btbl->data();
            rcfg.pos_ptr  = (uint64_t)(uintptr_t)spec.pos_ptr;
            rcfg.H_kv = spec.n_head_kv;
            rcfg.D    = spec.head_dim;
            rcfg.kv_stride_elems = kv_dim;
            rcfg.rope_neox = spec.rope_neox ? 1 : 0;
            rcfg.scale = spec.attn_scale;

            void * dev_p = lcfg_base + 1 * 256;
            if (!ls.rfa_valid || std::memcmp(&ls.last_rfa, &rcfg, sizeof(rcfg)) != 0) {
                check(xpu_memcpy(dev_p, &rcfg, sizeof(rcfg), XPU_HOST_TO_DEVICE));
                ls.last_rfa = rcfg; ls.rfa_valid = true;
            }
            const int pos_arg_dyn = (spec.pos_ptr != nullptr) ? 0 : spec.pos_host;
            int pack_pos_sa = (pos_arg_dyn << 16) | (s_aligned & 0xFFFF);
            int pack_flags  = ((rem & 31) << 8) | (reset_peaks << 2) | load_sig;
            check(xpu_launch_argument_set(&dev_p, 8, 0));
            check(xpu_launch_argument_set(&pack_pos_sa, 4, 8));
            check(xpu_launch_argument_set(&pack_flags, 4, 12));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.k_rfa.fn));
        }

        // 4. WO Wave60 GEMV (4-cluster group scales: as_mode=2)
        {
            detail::GenM1Wave60CfgDev wcfg{};
            wcfg.y[0] = (uint64_t)(uintptr_t)l3_partial;
            wcfg.w[0] = (uint64_t)(uintptr_t)L.wwo->data();
            wcfg.ws[0] = (uint64_t)(uintptr_t)L.wwo->v7_ws_cl_data();
            wcfg.act_q = (uint64_t)(uintptr_t)act_q;
            wcfg.act_s = (uint64_t)(uintptr_t)act_s;
            wcfg.i16_ident = (uint64_t)(uintptr_t)eye;
            wcfg.tags      = (uint64_t)(uintptr_t)tags;
            wcfg.n_mat[0]  = n_embd;
            wcfg.k_val     = n_embd;
            wcfg.nmat      = 1;
            wcfg.as_mode   = 2;
            wcfg.rms_enable = 0;

            void * dev_p = lcfg_base + 2 * 256;
            if (!ls.wo_valid || std::memcmp(&ls.last_wo, &wcfg, sizeof(wcfg)) != 0) {
                check(xpu_memcpy(dev_p, &wcfg, sizeof(wcfg), XPU_HOST_TO_DEVICE));
                ls.last_wo = wcfg; ls.wo_valid = true;
            }
            launch_cfg_kernel(s.k_w60, dev_p);
        }

        // 5. Fused FFN ResAdd + RMSNorm + Wave60 Gate + Up + SwiGLU + 4-cluster Q8 Quant (1 single launch!)
        {
            const CommonQ4Weight * w_gate = L.swap_glu ? L.wu : L.wg;
            const CommonQ4Weight * w_up   = L.swap_glu ? L.wg : L.wu;
            detail::GenGuWave60CfgDev gcfg{};
            gcfg.act_q_out = (uint64_t)(uintptr_t)act_q_out;
            gcfg.act_s_out = (uint64_t)(uintptr_t)act_s_out;
            gcfg.w_gate    = (uint64_t)(uintptr_t)w_gate->data();
            gcfg.w_up      = (uint64_t)(uintptr_t)w_up->data();
            gcfg.ws_gate   = (uint64_t)(uintptr_t)w_gate->v7_ws_cl_data();
            gcfg.ws_up     = (uint64_t)(uintptr_t)w_up->v7_ws_cl_data();
            gcfg.i16_ident = (uint64_t)(uintptr_t)eye;
            gcfg.tags      = (uint64_t)(uintptr_t)tags;
            gcfg.res_out   = (uint64_t)(uintptr_t)l3_res1;
            gcfg.partial   = (uint64_t)(uintptr_t)l3_partial;
            gcfg.residual  = (uint64_t)(uintptr_t)cur_res;
            gcfg.norm_w    = (uint64_t)(uintptr_t)L.ffn_norm_w;
            gcfg.rms_scratch = (uint64_t)(uintptr_t)rms_scr;
            gcfg.eps       = L.ffn_eps;
            gcfg.n_per_mat = n_ff;
            gcfg.k_val     = n_embd;
            gcfg.rms_enable = 1;

            void * dev_p = lcfg_base + 3 * 256;
            if (!ls.gu_valid || std::memcmp(&ls.last_gu, &gcfg, sizeof(gcfg)) != 0) {
                check(xpu_memcpy(dev_p, &gcfg, sizeof(gcfg), XPU_HOST_TO_DEVICE));
                ls.last_gu = gcfg; ls.gu_valid = true;
            }
            launch_cfg_kernel(s.k_gu, dev_p);
            cur_res = l3_res1;
        }

        // 6. Down Wave60 GEMV (4-cluster group scales: as_mode=2)
        {
            detail::GenM1Wave60CfgDev dcfg{};
            dcfg.y[0] = (uint64_t)(uintptr_t)l3_partial;
            dcfg.w[0] = (uint64_t)(uintptr_t)L.wd->data();
            dcfg.ws[0] = (uint64_t)(uintptr_t)L.wd->v7_ws_cl_data();
            dcfg.act_q = (uint64_t)(uintptr_t)act_q_out;
            dcfg.act_s = (uint64_t)(uintptr_t)act_s_out;
            dcfg.i16_ident = (uint64_t)(uintptr_t)eye;
            dcfg.tags      = (uint64_t)(uintptr_t)tags;
            dcfg.n_mat[0]  = n_embd;
            dcfg.k_val     = n_ff;
            dcfg.nmat      = 1;
            dcfg.as_mode   = 2;
            dcfg.rms_enable = 0;

            void * dev_p = lcfg_base + 4 * 256;
            if (!ls.dn_valid || std::memcmp(&ls.last_dn, &dcfg, sizeof(dcfg)) != 0) {
                check(xpu_memcpy(dev_p, &dcfg, sizeof(dcfg), XPU_HOST_TO_DEVICE));
                ls.last_dn = dcfg; ls.dn_valid = true;
            }
            launch_cfg_kernel(s.k_w60, dev_p);
        }
    }

    // 7. Final Residual Add + RMSNorm + Mul -> F32 norm output for lm_head
    launch_gen_rms(s.k_rms, spec.final_add_out, nullptr, nullptr, spec.final_norm_f32,
                   l3_partial, cur_res, spec.final_norm_w, rms_scr, n_embd, spec.final_eps);
}

} // namespace kunlun

