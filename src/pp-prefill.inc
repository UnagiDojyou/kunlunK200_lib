namespace {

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
    int32_t  M, S, pos0, slot0;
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

} // namespace

struct PPPrefillWorkspace::Impl {
    int id = -1;
    bool initialized = false;
    Kernel::Impl k_gemm{}, k_gu{}, k_rms{}, k_rope{}, k_unpk{}, k_mask{}, k_aout{}, k_chunk_sm{}, k_fa{}, k_rope_f16{};
    xdnn::Context * vendor = nullptr;
    std::shared_ptr<NativeL3> l3;
    std::unique_ptr<Buffer> q_hmd, attn_out_hmd, res_buf, ffn_q8_gm, m512_scratch;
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
            for (auto * k : {&k_gemm, &k_gu, &k_rms, &k_rope, &k_unpk, &k_mask, &k_aout, &k_chunk_sm, &k_fa, &k_rope_f16}) {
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
        const char * env = std::getenv("KUNLUN_PP_FA");
        if (env && std::strcmp(env, "0") == 0) return;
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

    void init(int device) {
        require(id == -1 || id == device);
        if (initialized) return;
        select(device);
        id = device;
        load_kernel(k_gemm, "kunlun-w8-pp-gemm",        device, true);
        load_kernel(k_gu,   "kunlun-w8-pp-gu-swiglu",   device, true);
        load_kernel(k_rms,  "kunlun-pp-rms-quant",      device, true);
        load_kernel(k_rope, "kunlun-pp-rope-kv",        device, true);
        load_kernel(k_unpk, "kunlun-pp-kv-unpack",      device, true);
        load_kernel(k_mask, "kunlun-pp-causal-mask",    device, true);
        load_kernel(k_aout, "kunlun-pp-attn-out-quant", device, true);
        load_kernel(k_chunk_sm, "kunlun-pp-chunk-softmax", device, true);
        load_kernel(k_fa,       "kunlun-pp-flash-attn",    device, true);
        load_kernel(k_rope_f16, "kunlun-pp-rope-kv-f16",   device, true);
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
        require(l3->reserve(14ULL * 1024ULL * 1024ULL));

        q_hmd.reset(new Buffer(device, 32ULL * 512 * 128 * 4));
        attn_out_hmd.reset(new Buffer(device, 32ULL * 256 * 128 * 4));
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
        desc_ring.reset(new Buffer(device, 64ULL * 8 * 256));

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

        ensure_s(512);
        initialized = true;
    }

    void ensure_s(int S) {
        int need_stride = ((S & 255) == 0) ? (S + 16) : S;
        if (need_stride <= s_cap) return;
        int new_cap = std::max(528, ((need_stride + 255) & ~255) + 16);
        select(id);
        check(xpu_wait());
        k_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        v_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        scores.reset(new Buffer(id, 32ULL * 256 * new_cap * 4));
        mask_tab.reset(new Buffer(id, 256ULL * new_cap * 4));
        s_cap = new_cap;
    }
};

PPPrefillWorkspace::PPPrefillWorkspace() : impl_(new Impl{}) {}
PPPrefillWorkspace::~PPPrefillWorkspace() { delete impl_; }

static void common_q4_release_pp(CommonQ4Workspace::Impl & s) {
    if (!s.pp_fallback) return;
    delete static_cast<PPPrefillWorkspace::Impl *>(s.pp_fallback);
    s.pp_fallback = nullptr;
}

static void pp_w8_matmul_single(CommonQ4Workspace::Impl & s, int id, void * y, const CommonQ4Weight::Impl & w, const void * input, int m, InputType type) {
    auto * ws = static_cast<PPPrefillWorkspace::Impl *>(s.pp_fallback);
    if (!ws) { ws = new PPPrefillWorkspace::Impl{}; s.pp_fallback = ws; }
    ws->init(id);
    select(id);
    require(ws->l3->reserve(14ULL * 1024ULL * 1024ULL));
    const int K = w.info.k, N = w.info.n;
    const int k_tile = w.pp_w8_k_tile, k_pad = w.pp_w8_k_pad;
    const int n_k = k_pad / k_tile;
    const void * x_f32 = input;
    if (type == InputType::f16) {
        size_t need = (size_t)m * K * 4;
        if (!ws->fallback_x_f32 || ws->fallback_x_f32->size() < need) {
            ws->fallback_x_f32.reset(new Buffer(id, need));
        }
        check(xdnn::cast<float16, float>(ws->vendor, (const float16 *)input, (float *)ws->fallback_x_f32->data(), m * K));
        x_f32 = ws->fallback_x_f32->data();
    }

    char * l3c = (char *)ws->l3->pointer;
    void * x_q8  = l3c + 12ULL * 1024 * 1024;
    void * act_s = l3c + 13ULL * 1024 * 1024 + 768ULL * 1024;
    void * ss_sc = (char *)act_s + 2048;

    for (int off = 0; off < m; off += 128) {
        const int mc = std::min(128, m - off);
        const float * x_ptr = (const float *)x_f32 + (size_t)off * K;
        float * y_ptr = (float *)y + (size_t)off * N;
        const void * nullp = nullptr;
        float zero_eps = 0.0f;
        int mode0 = 0;
        int ld_in0 = K, ld_p20 = K;
        native_launch(ws->k_rms, {
            native_arg(x_q8), native_arg(act_s), native_arg(nullp), native_arg(nullp),
            native_arg(x_ptr), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
            native_arg(ss_sc), native_arg(mc), native_arg(K), native_arg(k_pad), native_arg(ld_in0), native_arg(ld_p20), native_arg(zero_eps), native_arg(mode0)
        }, 8);

        W8PPGemmDescHost hd{};
        hd.Y[0] = (uint64_t)(uintptr_t)y_ptr;
        hd.X = (uint64_t)(uintptr_t)x_q8;
        hd.W[0] = (uint64_t)(uintptr_t)w.storage;
        hd.act_s = (uint64_t)(uintptr_t)act_s;
        hd.ws[0] = (uint64_t)(uintptr_t)w.w8_scales->data();
        hd.tags = (uint64_t)(uintptr_t)ws->tags->data();
        hd.M = mc; hd.N = N; hd.K_sub = k_pad; hd.k_tile = k_tile;
        hd.k_off = 0; hd.k_stride_x = k_pad;
        hd.kt_start = 0; hd.w_tile_stride_kt = n_k;
        hd.ldy = N; hd.nmat = 1;
        void * d_desc = ws->desc_ring->data();
        check(xpu_memcpy(d_desc, &hd, sizeof(hd), XPU_HOST_TO_DEVICE));
        native_launch(ws->k_gemm, {native_arg(d_desc), native_arg(mc)}, 8);
        check(xpu_wait());
    }
    m1_note_sdnn_clobber(id);
}

void pp_prefill_execute(PPPrefillWorkspace & workspace, const PPPrefillRunSpec & spec) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(spec.device >= 0 && spec.device < 2 && spec.M > 0 && spec.n_layers > 0 && spec.n_layers <= 64);
    require(spec.embd_f32 && spec.layers);
    auto & ws = *workspace.impl_;
    ws.init(spec.device);
    ws.try_init_persist(spec.n_layers);
    select(spec.device);
    require(ws.l3->reserve(14ULL * 1024ULL * 1024ULL));

    const bool prof = (std::getenv("KUNLUN_PP_STEP_PROFILE") && std::strcmp(std::getenv("KUNLUN_PP_STEP_PROFILE"), "0") != 0);
    double t_rms=0, t_qkv=0, t_rope=0, t_unpk=0, t_kq=0, t_mask=0, t_sm=0, t_pv=0, t_aout=0, t_wo=0, t_gu=0, t_q11=0, t_dn=0;
    auto mark = [&](double & acc) {
        if (!prof) return;
        check(xpu_wait());
        static auto prev = std::chrono::steady_clock::now();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };
    auto reset_mark = [&]() {
        if (!prof) return;
        check(xpu_wait());
        double dummy = 0;
        mark(dummy);
    };

    char * l3c = (char *)ws.l3->pointer;
    void * l3_as  = l3c + 13ULL * 1024 * 1024 + 768ULL * 1024;
    void * l3_ss  = (char *)l3_as + 2048;
    const bool allow_m512 = !(std::getenv("KUNLUN_PP_M512") && std::strcmp(std::getenv("KUNLUN_PP_M512"), "0") == 0);

    for (int m_off = 0; m_off < spec.M; ) {
        const int pos0 = spec.pos0 + m_off;
        const int slot0 = spec.slot0 + m_off;
        const int rem = spec.M - m_off;
        int mc = std::min(256, rem);
        if (allow_m512 && ws.persist_ready && rem > 256 && ((pos0 & 63) == 0) &&
            (slot0 == pos0) && (spec.n_layers <= PPPrefillWorkspace::Impl::kPersistMaxLayers)) {
            const int mc512 = std::min(512, rem);
            if (((mc512 & 63) == 0) && (pos0 + mc512 <= PPPrefillWorkspace::Impl::kPersistSCap)) {
                bool ok512 = true;
                if (pos0 > 0) {
                    for (int l = 0; l < spec.n_layers; ++l) {
                        if (ws.persist_kc_ptr[l] != spec.layers[l].k_cache || ws.persist_valid_end[l] != pos0) {
                            ok512 = false;
                            break;
                        }
                    }
                }
                if (ok512) mc = mc512;
            }
        }
        const int S = pos0 + mc;
        ws.ensure_s(S);

        const bool big_m   = (mc > 256);
        const bool small_m = (mc <= 128);
        if (big_m && !ws.m512_scratch) {
            // Single 22.6 MiB aliased GM scratch for M=512: GU(512x11040) / K+V(2x512x4128) / DN1+DN2(2x512x4128)
            ws.m512_scratch.reset(new Buffer(spec.device, 512ULL * 11040ULL * 4ULL));
        }
        char * m512_base = big_m ? (char *)ws.m512_scratch->data() : nullptr;
        void * m512_buf0 = big_m ? (void *)(m512_base + 0ULL) : nullptr;
        void * m512_buf1 = big_m ? (void *)(m512_base + 8519680ULL) : nullptr; // 8.125 MiB (> 512*4128*4 = 8,454,144)

        void * l3_xq8 = big_m ? (void *)l3c : (void *)(l3c + 12ULL * 1024 * 1024);
        void * l3_q   = big_m ? (void *)(l3c + 2ULL * 1024 * 1024) : (void *)l3c;
        void * l3_k   = big_m ? m512_buf0 : (small_m ? (void *)(l3c + 2ULL * 1024 * 1024) : (void *)(l3c + 4ULL * 1024 * 1024));
        void * l3_v   = big_m ? m512_buf1 : (small_m ? (void *)(l3c + 4ULL * 1024 * 1024) : (void *)(l3c + 8ULL * 1024 * 1024));
        const int qkv_ldy = big_m ? 4128 : 4096;
        void * l3_y0  = big_m ? (void *)(l3c + 2ULL * 1024 * 1024) : (void *)l3c;
        void * l3_y1  = l3c + 4ULL * 1024 * 1024;
        void * dn0_ptr = big_m ? (void *)(l3c + 5767168ULL) : l3_y0; // 5.5 MiB..13.5 MiB in L3 (ZERO overlap with ffn_q8 [0..5.44M) and l3_xq8 [0..2M)!)
        void * dn1_ptr = big_m ? m512_buf0 : l3_y1;
        void * dn2_ptr = big_m ? m512_buf1 : nullptr;
        const int dn_ldp2 = big_m ? 4128 : 4096;
        void * gu_out_ptr = big_m ? m512_buf0 : l3_y0;
        const int gu_ldy  = big_m ? 11040 : 11008;
        void * q_hmd_ptr = ws.q_hmd->data();
        void * aout_hmd_ptr = ws.attn_out_hmd->data();
        void * scores_ptr = ws.scores->data();

        // Check On-Chip SDNN Flash-Attention eligibility for this chunk!
        bool use_fa = ws.persist_ready && ((mc & 63) == 0) && ((pos0 & 63) == 0) &&
                      (S <= PPPrefillWorkspace::Impl::kPersistSCap) &&
                      (slot0 == pos0) && (spec.n_layers <= PPPrefillWorkspace::Impl::kPersistMaxLayers);
        if (use_fa && pos0 > 0) {
            for (int l = 0; l < spec.n_layers; ++l) {
                if (ws.persist_kc_ptr[l] != spec.layers[l].k_cache || ws.persist_valid_end[l] != pos0) {
                    use_fa = false;
                    break;
                }
            }
        }
        const int non_persist_s_stride = S;
        // For mc <= 128, Q_hmd FP16 (1 MB) fits in L3 at l3c+6MB; for mc>=256, use ws.q_hmd GM!
        void * fa_q_hmd_ptr = small_m ? (void *)(l3c + 6ULL * 1024 * 1024) : q_hmd_ptr;
        void * fa_o_l3_ptr  = big_m ? (void *)(l3c + 2ULL * 1024 * 1024) : (void *)l3c;
        void * fa_pscr_ptr  = big_m ? (void *)(l3c + 10ULL * 1024 * 1024 + 512ULL * 1024) : (void *)(l3c + 8ULL * 1024 * 1024);

        std::vector<float> hcos(mc * 64), hsin(mc * 64);
        float inv_freqs[64];
        for (int j = 0; j < 64; ++j) {
            inv_freqs[j] = std::pow(spec.rope_freq_base, -2.0f * (float)j / 128.0f) * spec.rope_freq_scale;
        }
        for (int r = 0; r < mc; ++r) {
            float p = (float)(pos0 + r);
            for (int j = 0; j < 64; ++j) {
                float a = p * inv_freqs[j];
                hcos[r * 64 + j] = std::cos(a);
                hsin[r * 64 + j] = std::sin(a);
            }
        }
        check(xpu_memcpy(ws.cos_tab->data(), hcos.data(), hcos.size() * 4, XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(ws.sin_tab->data(), hsin.data(), hsin.size() * 4, XPU_HOST_TO_DEVICE));
        if (!use_fa) {
            std::vector<float> hmask((size_t)mc * S);
            for (int r = 0; r < mc; ++r) {
                const int valid = pos0 + r + 1;
                float * mr = hmask.data() + (size_t)r * S;
                for (int c = 0; c < valid && c < S; ++c) mr[c] = 0.0f;
                for (int c = valid; c < S; ++c) mr[c] = -1e30f;
            }
            check(xpu_memcpy(ws.mask_tab->data(), hmask.data(), hmask.size() * 4, XPU_HOST_TO_DEVICE));
        }

        const int dn_splits = big_m ? 3 : ((mc > 128) ? 2 : 1);
        void * ffn_q8_ptr = big_m ? (void *)l3c : ((dn_splits > 1) ? ws.ffn_q8_gm->data() : l3_xq8);
        std::vector<unsigned char> hdescs((size_t)spec.n_layers * 8 * 256, 0);
        std::vector<int> layer_kv_stride(spec.n_layers);
        std::vector<void *> layer_kh(spec.n_layers), layer_vh(spec.n_layers);
        std::vector<bool> layer_need_unpk(spec.n_layers, false);

        for (int l = 0; l < spec.n_layers; ++l) {
            const auto & L = spec.layers[l];
            require(L.wq && L.wk && L.wv && L.wwo);
            require(L.wq->pp_w8_ready() && L.wk->pp_w8_ready() && L.wv->pp_w8_ready() && L.wwo->pp_w8_ready());
            if (!L.attn_only) {
                require(L.wg && L.wu && L.wd);
                require(L.wg->pp_w8_ready() && L.wu->pp_w8_ready() && L.wd->pp_w8_ready());
            }

            if (use_fa) {
                layer_kh[l] = ws.fa_k_layer(l);
                layer_vh[l] = ws.fa_v_layer(l);
                layer_kv_stride[l] = PPPrefillWorkspace::Impl::kPersistSCap;
                layer_need_unpk[l] = false;
            } else {
                layer_kh[l] = ws.k_hsd->data();
                layer_vh[l] = ws.v_hsd->data();
                layer_kv_stride[l] = non_persist_s_stride;
                layer_need_unpk[l] = (pos0 > 0);
            }

            unsigned char * base = hdescs.data() + (size_t)l * 8 * 256;

            W8PPGemmDescHost qkv{};
            qkv.Y[0] = (uint64_t)(uintptr_t)l3_q;
            qkv.Y[1] = (uint64_t)(uintptr_t)l3_k;
            qkv.Y[2] = (uint64_t)(uintptr_t)l3_v;
            qkv.X = (uint64_t)(uintptr_t)l3_xq8;
            qkv.W[0] = (uint64_t)(uintptr_t)L.wq->data();
            qkv.W[1] = (uint64_t)(uintptr_t)L.wk->data();
            qkv.W[2] = (uint64_t)(uintptr_t)L.wv->data();
            qkv.act_s = (uint64_t)(uintptr_t)l3_as;
            qkv.ws[0] = (uint64_t)(uintptr_t)L.wq->w8_scales_data();
            qkv.ws[1] = (uint64_t)(uintptr_t)L.wk->w8_scales_data();
            qkv.ws[2] = (uint64_t)(uintptr_t)L.wv->w8_scales_data();
            qkv.tags = (uint64_t)(uintptr_t)ws.tags->data();
            qkv.M = mc; qkv.N = 4096; qkv.K_sub = 4096; qkv.k_tile = 2048;
            qkv.k_off = 0; qkv.k_stride_x = 4096; qkv.kt_start = 0; qkv.w_tile_stride_kt = 2;
            qkv.ldy = qkv_ldy; qkv.nmat = 3;
            std::memcpy(base + 0 * 256, &qkv, sizeof(qkv));

            if (use_fa) {
                PPRopeKVF16DescHost rp16{};
                rp16.Q_in = (uint64_t)(uintptr_t)l3_q;
                rp16.K_in = (uint64_t)(uintptr_t)l3_k;
                rp16.V_in = (uint64_t)(uintptr_t)l3_v;
                rp16.cos_tab = (uint64_t)(uintptr_t)ws.cos_tab->data();
                rp16.sin_tab = (uint64_t)(uintptr_t)ws.sin_tab->data();
                rp16.Q_hmd = (uint64_t)(uintptr_t)fa_q_hmd_ptr;
                rp16.K_hsd = (uint64_t)(uintptr_t)layer_kh[l];
                rp16.V_htd = (uint64_t)(uintptr_t)layer_vh[l];
                rp16.K_cache = (uint64_t)(uintptr_t)L.k_cache;
                rp16.V_cache = (uint64_t)(uintptr_t)L.v_cache;
                rp16.M = mc; rp16.S_cap = PPPrefillWorkspace::Impl::kPersistSCap; rp16.pos0 = pos0; rp16.slot0 = slot0; rp16.ld_qkv = qkv_ldy;
                std::memcpy(base + 1 * 256, &rp16, sizeof(rp16));

                PPFlashAttnDescHost fa{};
                fa.Q_hmd = (uint64_t)(uintptr_t)fa_q_hmd_ptr;
                fa.K_hsd = (uint64_t)(uintptr_t)layer_kh[l];
                fa.V_htd = (uint64_t)(uintptr_t)layer_vh[l];
                fa.O_out = (uint64_t)(uintptr_t)fa_o_l3_ptr;
                fa.P_scratch = (uint64_t)(uintptr_t)fa_pscr_ptr;
                fa.exp_ktbl  = (uint64_t)(uintptr_t)ws.exp_ktbl->data();
                fa.exp_btbl  = (uint64_t)(uintptr_t)ws.exp_btbl->data();
                fa.diag_mask = (uint64_t)(uintptr_t)ws.diag_mask_16->data();
                fa.ones_i16  = (uint64_t)(uintptr_t)ws.ones_i16->data();
                fa.H = 32; fa.M = mc; fa.pos0 = pos0; fa.S_cap = PPPrefillWorkspace::Impl::kPersistSCap;
                fa.attn_scale = spec.attn_scale;
                std::memcpy(base + 6 * 256, &fa, sizeof(fa));
            } else {
                PPRopeKVDescHost rp{};
                rp.Q_in = (uint64_t)(uintptr_t)l3_q;
                rp.K_in = (uint64_t)(uintptr_t)l3_k;
                rp.V_in = (uint64_t)(uintptr_t)l3_v;
                rp.cos_tab = (uint64_t)(uintptr_t)ws.cos_tab->data();
                rp.sin_tab = (uint64_t)(uintptr_t)ws.sin_tab->data();
                rp.Q_hmd = (uint64_t)(uintptr_t)q_hmd_ptr;
                rp.K_hsd = (uint64_t)(uintptr_t)layer_kh[l];
                rp.V_hsd = (uint64_t)(uintptr_t)layer_vh[l];
                rp.K_cache = (uint64_t)(uintptr_t)L.k_cache;
                rp.V_cache = (uint64_t)(uintptr_t)L.v_cache;
                rp.M = mc; rp.S = layer_kv_stride[l]; rp.pos0 = pos0; rp.slot0 = slot0;
                std::memcpy(base + 1 * 256, &rp, sizeof(rp));
            }

            void * wo_dst = (L.attn_only && L.wo_out_f32)
                ? (void *)((float *)L.wo_out_f32 + (size_t)m_off * 4096)
                : l3_y0;
            W8PPGemmDescHost wo{};
            wo.Y[0] = (uint64_t)(uintptr_t)wo_dst;
            wo.X = (uint64_t)(uintptr_t)l3_xq8;
            wo.W[0] = (uint64_t)(uintptr_t)L.wwo->data();
            wo.act_s = (uint64_t)(uintptr_t)l3_as;
            wo.ws[0] = (uint64_t)(uintptr_t)L.wwo->w8_scales_data();
            wo.tags = (uint64_t)(uintptr_t)ws.tags->data();
            wo.M = mc; wo.N = 4096; wo.K_sub = 4096; wo.k_tile = 2048;
            wo.k_off = 0; wo.k_stride_x = 4096; wo.kt_start = 0; wo.w_tile_stride_kt = 2;
            wo.ldy = 4096; wo.nmat = 1;
            std::memcpy(base + 2 * 256, &wo, sizeof(wo));

            if (!L.attn_only) {
                const CommonQ4Weight * w_gate = L.swap_glu ? L.wu : L.wg;
                const CommonQ4Weight * w_up   = L.swap_glu ? L.wg : L.wu;
                W8PPGuDescHost gu{};
                gu.Y = (uint64_t)(uintptr_t)gu_out_ptr;
                gu.X = (uint64_t)(uintptr_t)l3_xq8;
                gu.W_g = (uint64_t)(uintptr_t)w_gate->data();
                gu.W_u = (uint64_t)(uintptr_t)w_up->data();
                gu.act_s = (uint64_t)(uintptr_t)l3_as;
                gu.ws_g = (uint64_t)(uintptr_t)w_gate->w8_scales_data();
                gu.ws_u = (uint64_t)(uintptr_t)w_up->w8_scales_data();
                gu.sig_ktbl = (uint64_t)(uintptr_t)ws.sig_ktbl->data();
                gu.sig_btbl = (uint64_t)(uintptr_t)ws.sig_btbl->data();
                gu.tags = (uint64_t)(uintptr_t)ws.tags->data();
                gu.M = mc; gu.N = 11008; gu.K = 4096; gu.ldy = gu_ldy; gu.load_lut = 1;
                std::memcpy(base + 3 * 256, &gu, sizeof(gu));

                const int dk_tile = L.wd->pp_w8_k_tile();
                const int dk_pad  = L.wd->pp_w8_k_pad();
                const int dn_k    = dk_pad / dk_tile;
                if (dn_splits == 1) {
                    W8PPGemmDescHost dn{};
                    dn.Y[0] = (uint64_t)(uintptr_t)dn0_ptr;
                    dn.X = (uint64_t)(uintptr_t)ffn_q8_ptr;
                    dn.W[0] = (uint64_t)(uintptr_t)L.wd->data();
                    dn.act_s = (uint64_t)(uintptr_t)l3_as;
                    dn.ws[0] = (uint64_t)(uintptr_t)L.wd->w8_scales_data();
                    dn.tags = (uint64_t)(uintptr_t)ws.tags->data();
                    dn.M = mc; dn.N = 4096; dn.K_sub = dk_pad; dn.k_tile = dk_tile;
                    dn.k_off = 0; dn.k_stride_x = dk_pad; dn.kt_start = 0; dn.w_tile_stride_kt = dn_k;
                    dn.ldy = 4096; dn.nmat = 1;
                    std::memcpy(base + 4 * 256, &dn, sizeof(dn));
                } else if (dn_splits == 2) {
                    W8PPGemmDescHost dn0{}, dn1{};
                    dn0.Y[0] = (uint64_t)(uintptr_t)dn0_ptr;
                    dn0.X = (uint64_t)(uintptr_t)ffn_q8_ptr;
                    dn0.W[0] = (uint64_t)(uintptr_t)L.wd->data();
                    dn0.act_s = (uint64_t)(uintptr_t)l3_as;
                    dn0.ws[0] = (uint64_t)(uintptr_t)L.wd->w8_scales_data();
                    dn0.tags = (uint64_t)(uintptr_t)ws.tags->data();
                    dn0.M = mc; dn0.N = 4096; dn0.K_sub = dk_pad / 2; dn0.k_tile = dk_tile;
                    dn0.k_off = 0; dn0.k_stride_x = dk_pad; dn0.kt_start = 0; dn0.w_tile_stride_kt = dn_k;
                    dn0.ldy = 4096; dn0.nmat = 1;
                    dn1 = dn0;
                    dn1.Y[0] = (uint64_t)(uintptr_t)dn1_ptr;
                    dn1.k_off = dk_pad / 2; dn1.kt_start = dn_k / 2;
                    std::memcpy(base + 4 * 256, &dn0, sizeof(dn0));
                    std::memcpy(base + 5 * 256, &dn1, sizeof(dn1));
                } else {
                    // 3 splits of 2 k_tiles each (dn_k == 6, dk_tile == 1856, dk_pad == 11136)
                    const int k_sub3 = dk_pad / 3;
                    const int kt3 = dn_k / 3;
                    W8PPGemmDescHost dn0{}, dn1{}, dn2{};
                    dn0.Y[0] = (uint64_t)(uintptr_t)dn0_ptr;
                    dn0.X = (uint64_t)(uintptr_t)ffn_q8_ptr;
                    dn0.W[0] = (uint64_t)(uintptr_t)L.wd->data();
                    dn0.act_s = (uint64_t)(uintptr_t)l3_as;
                    dn0.ws[0] = (uint64_t)(uintptr_t)L.wd->w8_scales_data();
                    dn0.tags = (uint64_t)(uintptr_t)ws.tags->data();
                    dn0.M = mc; dn0.N = 4096; dn0.K_sub = k_sub3; dn0.k_tile = dk_tile;
                    dn0.k_off = 0; dn0.k_stride_x = dk_pad; dn0.kt_start = 0; dn0.w_tile_stride_kt = dn_k;
                    dn0.ldy = 4096; dn0.nmat = 1;
                    dn1 = dn0; dn1.Y[0] = (uint64_t)(uintptr_t)dn1_ptr; dn1.k_off = k_sub3;     dn1.kt_start = kt3;     dn1.ldy = dn_ldp2;
                    dn2 = dn0; dn2.Y[0] = (uint64_t)(uintptr_t)dn2_ptr; dn2.k_off = k_sub3 * 2; dn2.kt_start = kt3 * 2; dn2.ldy = dn_ldp2;
                    std::memcpy(base + 4 * 256, &dn0, sizeof(dn0));
                    std::memcpy(base + 5 * 256, &dn1, sizeof(dn1));
                    std::memcpy(base + 7 * 256, &dn2, sizeof(dn2));
                }
            }
        }
        check(xpu_memcpy(ws.desc_ring->data(), hdescs.data(), hdescs.size(), XPU_HOST_TO_DEVICE));

        const float * embd_chunk = (const float *)spec.embd_f32 + (size_t)m_off * 4096;
        const void * nullp = nullptr;
        const int K4k = 4096, K11k = 11008, K11k_pad = 11136, H32 = 32;
        const int mode0 = 0, mode1 = 1, mode2 = 2;
        float zero_eps = 0.0f;

        reset_mark();
        for (int l = 0; l < spec.n_layers; ++l) {
            const auto & L = spec.layers[l];
            char * dbase = (char *)ws.desc_ring->data() + (size_t)l * 8 * 256;
            void * d_qkv = dbase + 0 * 256;
            void * d_rp  = dbase + 1 * 256;
            void * d_wo  = dbase + 2 * 256;
            void * d_gu  = dbase + 3 * 256;
            void * d_dn0 = dbase + 4 * 256;
            void * d_dn1 = dbase + 5 * 256;
            void * d_fa  = dbase + 6 * 256;
            void * d_dn2 = dbase + 7 * 256;

            // 1. Attn Add + RMSNorm + Quant(4k)
            {
                const void * res_in = (l == 0) ? (const void *)embd_chunk : ws.res_buf->data();
                const void * p1_in  = (l == 0) ? nullptr : dn0_ptr;
                const void * p2_in  = (l == 0 || dn_splits < 2) ? nullptr : dn1_ptr;
                const void * p3_in  = (l == 0 || dn_splits < 3) ? nullptr : dn2_ptr;
                void * r_out = (l == 0) ? nullptr :
                    ((L.attn_only && spec.last_res_out)
                        ? (void *)((float *)spec.last_res_out + (size_t)m_off * 4096)
                        : ws.res_buf->data());
                native_launch(ws.k_rms, {
                    native_arg(l3_xq8), native_arg(l3_as), native_arg(r_out), native_arg(nullp),
                    native_arg(res_in), native_arg(p1_in), native_arg(p2_in), native_arg(p3_in), native_arg(L.attn_norm_w),
                    native_arg(l3_ss), native_arg(mc), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(dn_ldp2), native_arg(L.attn_eps), native_arg(mode1)
                }, 8);
                mark(t_rms);
            }

            // 2. Fused QKV GEMM
            native_launch(ws.k_gemm, {native_arg(d_qkv), native_arg(mc)}, 8);
            mark(t_qkv);

            if (use_fa) {
                // 3. 4-token-batched FP16 RoPE + KV Cache + V_htd
                native_launch(ws.k_rope_f16, {native_arg(d_rp)}, 8);
                mark(t_rope);

                ws.persist_kc_ptr[l] = L.k_cache;
                ws.persist_valid_end[l] = S;

                // 4+5. On-Chip SDNN Flash-Attention (KQ + Causal Mask + Softmax + PV -> L3 row-major [mc, 4096]!)
                native_launch(ws.k_fa, {native_arg(d_fa)}, 8);
                mark(t_kq);

                // 6. Fast 1-pass L3 INT8 Quantization (O_out [mc, 4096] -> l3_xq8, l3_as)
                native_launch(ws.k_rms, {
                    native_arg(l3_xq8), native_arg(l3_as), native_arg(nullp), native_arg(nullp),
                    native_arg(fa_o_l3_ptr), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
                    native_arg(l3_ss), native_arg(mc), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(zero_eps), native_arg(mode0)
                }, 8);
                mark(t_aout);
            } else {
                if (l < PPPrefillWorkspace::Impl::kPersistMaxLayers) {
                    ws.persist_valid_end[l] = 0;
                }
                // 3. SDNN RoPE + KV Cache write + head-major transpose
                native_launch(ws.k_rope, {native_arg(d_rp)}, 8);
                mark(t_rope);

                // 4. Unpack past KV cache
                if (layer_need_unpk[l]) {
                    void * kh = layer_kh[l], * vh = layer_vh[l];
                    const void * kc = L.k_cache, * vc = L.v_cache;
                    int kvs = layer_kv_stride[l];
                    native_launch(ws.k_unpk, {
                        native_arg(kh), native_arg(vh), native_arg(kc), native_arg(vc),
                        native_arg(pos0), native_arg(kvs)
                    }, 8);
                    mark(t_unpk);
                }

                // 5. Fallback Attention
                const int kvs = layer_kv_stride[l];
                ws.vendor->_l3_mgr.set(l3c, 14ULL * 1024 * 1024);
                check(xdnn::fc_batched<float, float, float, int16_t>(
                    ws.vendor, 32, false, true, mc, S, 128, 1.0f,
                    (const float *)q_hmd_ptr, mc * 128,
                    (const float *)layer_kh[l], kvs * 128,
                    0.0f, (float *)scores_ptr, mc * S, nullptr, nullptr));
                mark(t_kq);
                {
                    const void * mk = ws.mask_tab->data();
                    native_launch(ws.k_mask, {
                        native_arg(scores_ptr), native_arg(mk), native_arg(H32), native_arg(mc), native_arg(S), native_arg(spec.attn_scale)
                    }, 8);
                    mark(t_mask);
                }
                check(xdnn::softmax<float>(ws.vendor, (const float *)scores_ptr, (float *)scores_ptr, {32 * mc, S}, 1));
                mark(t_sm);
                check(xdnn::fc_batched<float, float, float, int16_t>(
                    ws.vendor, 32, false, false, mc, 128, S, 1.0f,
                    (const float *)scores_ptr, mc * S,
                    (const float *)layer_vh[l], kvs * 128,
                    0.0f, (float *)aout_hmd_ptr, mc * 128, nullptr, nullptr));
                ws.vendor->_l3_mgr.set(nullptr, 0);
                mark(t_pv);

                // 6. Attn Out Transpose + Quant -> l3_xq8, l3_as
                native_launch(ws.k_aout, {native_arg(l3_xq8), native_arg(l3_as), native_arg(aout_hmd_ptr), native_arg(mc)}, 8);
                mark(t_aout);
            }

            // 7. WO GEMM
            native_launch(ws.k_gemm, {native_arg(d_wo), native_arg(mc)}, 8);
            mark(t_wo);

            if (L.attn_only) break;

            // 8. FFN Add + RMSNorm + Quant(4k) -> res_buf, l3_xq8, l3_as
            {
                const void * res_in = (l == 0) ? (const void *)embd_chunk : ws.res_buf->data();
                void * r_out = ws.res_buf->data();
                native_launch(ws.k_rms, {
                    native_arg(l3_xq8), native_arg(l3_as), native_arg(r_out), native_arg(nullp),
                    native_arg(res_in), native_arg(l3_y0), native_arg(nullp), native_arg(nullp), native_arg(L.ffn_norm_w),
                    native_arg(l3_ss), native_arg(mc), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(L.ffn_eps), native_arg(mode1)
                }, 8);
                mark(t_rms);
            }

            // 9. Fused Gate + Up + SwiGLU -> gu_out_ptr (ldy = gu_ldy)
            native_launch(ws.k_gu, {native_arg(d_gu), native_arg(mc)}, 8);
            mark(t_gu);

            // 10. 1-Pass Per-Row INT8 Quant(11008 -> ld_q=11136)
            native_launch(ws.k_rms, {
                native_arg(ffn_q8_ptr), native_arg(l3_as), native_arg(nullp), native_arg(nullp),
                native_arg(gu_out_ptr), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
                native_arg(l3_ss), native_arg(mc), native_arg(K11k), native_arg(K11k_pad), native_arg(gu_ldy), native_arg(K4k), native_arg(zero_eps), native_arg(mode0)
            }, 8);
            mark(t_q11);

            // 11. Down GEMM -> dn0 (+ dn1, + dn2 for M>256)
            native_launch(ws.k_gemm, {native_arg(d_dn0), native_arg(mc)}, 8);
            if (dn_splits >= 2) {
                native_launch(ws.k_gemm, {native_arg(d_dn1), native_arg(mc)}, 8);
            }
            if (dn_splits >= 3) {
                native_launch(ws.k_gemm, {native_arg(d_dn2), native_arg(mc)}, 8);
            }
            mark(t_dn);
        }

        // Epilogue (only when last layer was NOT attn_only!)
        if (!spec.layers[spec.n_layers - 1].attn_only) {
            if (spec.final_norm_w && spec.final_norm_out) {
                void * r_out = spec.last_res_out ? ((float *)spec.last_res_out + (size_t)m_off * 4096) : nullptr;
                void * y_out = (float *)spec.final_norm_out + (size_t)m_off * 4096;
                const void * res_in = ws.res_buf->data();
                const void * p2_in = (dn_splits >= 2) ? dn1_ptr : nullptr;
                const void * p3_in = (dn_splits >= 3) ? dn2_ptr : nullptr;
                native_launch(ws.k_rms, {
                    native_arg(nullp), native_arg(nullp), native_arg(r_out), native_arg(y_out),
                    native_arg(res_in), native_arg(dn0_ptr), native_arg(p2_in), native_arg(p3_in), native_arg(spec.final_norm_w),
                    native_arg(l3_ss), native_arg(mc), native_arg(K4k), native_arg(K4k), native_arg(K4k), native_arg(dn_ldp2), native_arg(spec.final_eps), native_arg(mode2)
                }, 8);
            } else if (spec.last_res_out) {
                float * dst = (float *)spec.last_res_out + (size_t)m_off * 4096;
                check(xdnn::add<float>(ws.vendor, (const float *)ws.res_buf->data(), (const float *)dn0_ptr, dst, mc * 4096));
                if (dn_splits >= 2) {
                    check(xdnn::add<float>(ws.vendor, dst, (const float *)dn1_ptr, dst, mc * 4096));
                }
            }
        }
        check(xpu_wait());
        m_off += mc;
    }

    if (prof) {
        double tot = t_rms+t_qkv+t_rope+t_unpk+t_kq+t_mask+t_sm+t_pv+t_aout+t_wo+t_gu+t_q11+t_dn;
        std::fprintf(stderr,
            "[PP_STEP M=%d pos0=%d L=%d] tot=%.1fms | rms=%.1f qkv=%.1f rope=%.1f unpk=%.1f kq=%.1f mask=%.1f sm=%.1f pv=%.1f aout=%.1f wo=%.1f gu=%.1f q11=%.1f dn=%.1f\n",
            spec.M, spec.pos0, spec.n_layers, tot,
            t_rms, t_qkv, t_rope, t_unpk, t_kq, t_mask, t_sm, t_pv, t_aout, t_wo, t_gu, t_q11, t_dn);
    }

    m1_note_kv_invalidation(spec.device);
    m1_note_sdnn_clobber(spec.device);
}
