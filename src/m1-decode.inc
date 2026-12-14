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

struct M1LayerState {
    void * k_cache = nullptr;
    void * v_cache = nullptr;
    uint64_t seeded_epoch = 0;
    bool seeded = false;
    M1RopeKvCfgDevice last_cfg{};
    bool cfg_valid = false;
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
    xdnn::Context * vendor = nullptr;
    std::unique_ptr<Buffer> act_q[2];
    std::unique_ptr<Buffer> act_s[2];
    std::unique_ptr<Buffer> peer_recv;
    std::unique_ptr<Buffer> partial_buf;
    std::unique_ptr<Buffer> sig_ktbl, sig_btbl;
    std::unique_ptr<Buffer> attn_mask_tab;
    uint64_t sig_loaded_epoch = 0;
    bool sig_loaded = false;
    std::unique_ptr<Buffer> gate_buf[2];
    std::unique_ptr<Buffer> q_f16;
    std::unique_ptr<Buffer> q_ranges;
    std::unique_ptr<Buffer> attn_scores;
    std::unique_ptr<Buffer> rope_cfgs;   // 64 * 128 B
    std::unique_ptr<Buffer> kv_peaks;    // 64 * 512 B
    std::unique_ptr<Buffer> cos_sin_tab; // 4096 * 128 * 4 B = 2 MiB
    float cos_sin_freq_base = 0.0f;
    float cos_sin_freq_scale = 0.0f;
    int cos_sin_max_s = 0;
    M1LayerState layers[64];

    ~Impl() {
        if (vendor) xdnn::destroy_context(vendor);
        for (auto * k : {&k_gemv_s96, &k_gemv_gen, &k_sum_rms, &k_sum_rms_4cl, &k_swiglu, &k_gu_swiglu, &k_quant,
                         &k_rope_kv, &k_softmax, &k_flash_kq, &k_flash_pv, &k_flash_attn_fused, &k_gemv_down_u86, &k_gemv_wo_u64}) {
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
    load_kernel(s.k_flash_attn_fused, "kunlun-m1-flash-attn-fused", id, true);
    load_kernel(s.k_gemv_down_u86, "kunlun-q4-q8-gemv-down-u86", id, true);
    load_kernel(s.k_gemv_wo_u64, "kunlun-q4-q8-gemv-wo-u64", id, true);
    for (int i = 0; i < 2; ++i) {
        s.act_q[i].reset(new Buffer(id, aligned(16384)));
        s.act_s[i].reset(new Buffer(id, aligned(2048)));
        s.gate_buf[i].reset(new Buffer(id, aligned(16384 * 4)));
    }
    s.peer_recv.reset(new Buffer(id, aligned(16384 * 4)));
    s.partial_buf.reset(new Buffer(id, aligned(16384 * 4)));
    s.q_f16.reset(new Buffer(id, aligned(16 * 128 * 4)));
    s.q_ranges.reset(new Buffer(id, aligned(16 * 8 * 4)));
    s.attn_scores.reset(new Buffer(id, aligned(16 * 1024 * 4)));
    s.rope_cfgs.reset(new Buffer(id, aligned(64 * 128)));
    s.kv_peaks.reset(new Buffer(id, aligned(64 * 512)));
    { std::vector<float> z(64 * 128, 0.0f); check(xpu_memcpy(s.kv_peaks->data(), z.data(), z.size() * 4, XPU_HOST_TO_DEVICE)); check(xpu_wait()); }
    {
        std::vector<float> kt(512 * 16), bt(512 * 16);
        for (int i = 0; i < 512; ++i) {
            double x0 = i / 32.0, x1 = (i + 1) / 32.0;
            double y0 = std::tanh(x0), y1 = std::tanh(x1);
            double kv = (y1 - y0) / (x1 - x0), bv = y0 - kv * x0;
            for (int l = 0; l < 16; ++l) { kt[i * 16 + l] = (float)kv; bt[i * 16 + l] = (float)bv; }
        }
        s.sig_ktbl.reset(new Buffer(id, 32768));
        s.sig_btbl.reset(new Buffer(id, 32768));
        check(xpu_memcpy(s.sig_ktbl->data(), kt.data(), 32768, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.sig_btbl->data(), bt.data(), 32768, XPU_HOST_TO_DEVICE));
        std::vector<float> mt(32 * 32, 0.0f);
        for (int r = 0; r < 32; ++r) {
            int vr = (r == 0) ? 32 : r;
            for (int j = vr; j < 32; ++j) mt[r * 32 + j] = -1000.0f;
        }
        s.attn_mask_tab.reset(new Buffer(id, 4096));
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
    select(id);
    s.cos_sin_tab.reset(new Buffer(id, aligned(host.size() * sizeof(float))));
    check(xpu_memcpy(s.cos_sin_tab->data(), host.data(), host.size() * sizeof(float), XPU_HOST_TO_DEVICE));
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

void m1_gemv_submit(M1DecodeWorkspace & ws, int id, void * y0, void * y1, void * y2,
                    const CommonQ4Weight * w0, const CommonQ4Weight * w1, const CommonQ4Weight * w2,
                    int n_mats, int act_slot) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s = *ws.impl_;
    m1_ensure_init(s, id);
    require(n_mats >= 1 && n_mats <= 3 && w0 && w0->v7_ready());
    const auto a = w0->info();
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
    check(xpu_set_device(dst));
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

void m1_submit_attn_group(M1DecodeWorkspace & ws, int id, int layer_idx,
                          void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                          const CommonQ4Weight * wq, const CommonQ4Weight * wk, const CommonQ4Weight * wv,
                          void * k_cache, void * v_cache, const void * pos_ptr, int pos_host, int kv_stride_elems,
                          float scale, float freq_base, float freq_scale,
                          void * wo_out, const CommonQ4Weight * wwo)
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
    void * peer = s.peer_recv->data();
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    {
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

    // 2. QKV fused 3-matrix GEMV into disjoint 8KB slots of gate_buf[0]
    char * qkv_tmp = (char *)s.gate_buf[0]->data();
    void * q_tmp = qkv_tmp + 0;
    void * k_tmp = qkv_tmp + 8192;
    void * v_tmp = qkv_tmp + 16384;
    m1_gemv_launch_unlocked(s, q_tmp, k_tmp, v_tmp, wq, wk, wv, 3, 0);

    // 3. RoPE + KV write + incremental peaks + KQ + Softmax + PV (fused Q8 output, skip F32 attn_out!)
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

    // 4. WO GEMV -> wo_out (typically partial_buf!)
    m1_gemv_launch_unlocked(s, wo_out, nullptr, nullptr, wwo, nullptr, nullptr, 1, 0);
}

void m1_submit_ffn_group(M1DecodeWorkspace & ws, int id,
                         void * res_out, const void * partial, const void * residual, const void * norm_w, float eps,
                         const CommonQ4Weight * wg, const CommonQ4Weight * wu, bool swap_glu,
                         void * down_out, const CommonQ4Weight * wd)
{
    auto & s = *ws.impl_;
    if (s.id != id) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        m1_ensure_init(s, id);
    }
    check(xpu_set_device(id));

    // 1. SUM + RES + RMS + MUL + Q8_0 (norm_out = nullptr)
    void * peer = s.peer_recv->data();
    void * aq = s.act_q[0]->data();
    void * as = s.act_s[0]->data();
    void * nullp = nullptr;
    {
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
