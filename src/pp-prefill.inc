namespace {

// KL1 xpu_sched_bind_sess maps unbound session IDs modulo eight. Other
// clients (even device monitors) may open sessions between model load
// and prefill. If both streams land on one queue, all overlap is lost.
// The previous context may still own a retiring stream when llama-bench
// starts the next shape. Compare the newly created session with both
// existing ones in that case. Never change a stream after submission.
static bool pp_same_queue(int device) {
#if defined(__linux__)
    std::ifstream sessions("/proc/xpu/dev" + std::to_string(device) + "/sessions");
    std::string line;
    while (std::getline(sessions, line)) {
        int pid;
        if (std::sscanf(line.c_str(), "pid= %d", &pid) != 1 || pid != ::getpid()) continue;
        const auto pos = line.rfind(" sess_cnt= ");
        unsigned count = 0;
        if (pos == std::string::npos || std::sscanf(line.c_str() + pos, " sess_cnt= %u", &count) != 1 ||
            count < 2 || count > 3) return false;
        unsigned ids[3];
        for (unsigned i = 0; i < count; ++i) {
            if (!std::getline(sessions, line) || std::sscanf(line.c_str(), " sess%u", &ids[i]) != 1 ||
                (i && ids[i] <= ids[i - 1])) return false;
        }
        for (unsigned i = 0; i + 1 < count; ++i)
            if (ids[i] % 8 == ids[count - 1] % 8) return true;
        return false;
    }
#else
    (void)device;
#endif
    return false;
}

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

} // namespace

struct PPPrefillWorkspace::Impl {
    int id = -1;
    bool initialized = false;
    Kernel::Impl k_gemm{}, k_gu{}, k_gemm_w4{}, k_gu_w4{}, k_rms{}, k_rope{}, k_unpk{}, k_mask{}, k_aout{}, k_chunk_sm{}, k_fa{}, k_rope_f16{};
    Kernel::Impl k_dq_ppw8{}, k_dq_ppw8_cdnn{}, k_dq_pair{}, k_deint_qk{}, k_neox2norm{};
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
            for (auto * k : {&k_gemm, &k_gu, &k_gemm_w4, &k_gu_w4, &k_rms, &k_rope, &k_unpk, &k_mask, &k_aout, &k_chunk_sm, &k_fa, &k_rope_f16, &k_dq_ppw8, &k_dq_ppw8_cdnn, &k_dq_pair, &k_deint_qk, &k_neox2norm}) {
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
        const char * env = execution_option("KUNLUN_PP_FA");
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
        require(l3->reserve(14ULL * 1024ULL * 1024ULL));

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

    void ensure_s(int S) {
        int need_stride = ((S & 255) == 0) ? (S + 16) : S;
        if (need_stride <= s_cap) return;
        int new_cap = std::max(528, ((need_stride + 255) & ~255) + 16);
        select(id);
        check(xpu_wait());
        k_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        v_hsd.reset(new Buffer(id, 32ULL * new_cap * 128 * 4));
        scores.reset(new Buffer(id, 32ULL * 512 * new_cap * 4));
        mask_tab.reset(new Buffer(id, 512ULL * new_cap * 4));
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
        hd.W[0] = (uint64_t)(uintptr_t)(w.w8_data ? w.w8_data->data() : w.storage);
        hd.act_s = (uint64_t)(uintptr_t)act_s;
        hd.ws[0] = (uint64_t)(uintptr_t)w.w8_scales->data();
        hd.tags = (uint64_t)(uintptr_t)ws->tags->data();
        hd.M = mc; hd.N = N; hd.K_sub = k_pad; hd.k_tile = k_tile;
        hd.k_off = 0; hd.k_stride_x = k_pad;
        hd.kt_start = 0; hd.w_tile_stride_kt = n_k;
        hd.ldy = N; hd.nmat = 1;
        void * d_desc = ws->desc_ring->data();
        check(xpu_memcpy(d_desc, &hd, sizeof(hd), XPU_HOST_TO_DEVICE));
        native_launch(w.pp_w4_ready ? ws->k_gemm_w4 : ws->k_gemm, {native_arg(d_desc), native_arg(mc)}, 8);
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
    select(spec.device);
    check(xpu_wait());
    auto is_v7_weight = [](const CommonQ4Weight * w) { return w && !w->pp_w8_ready() && w->v7_wave60(); };
    bool any_v7 = false;
    bool all_v7 = spec.n_layers > 1;
    for (int l = 0; l < spec.n_layers; ++l) {
        const auto & L = spec.layers[l];
        const bool q = is_v7_weight(L.wq), k = is_v7_weight(L.wk);
        const bool v = is_v7_weight(L.wv), o = is_v7_weight(L.wwo);
        const bool g = !L.attn_only && is_v7_weight(L.wg);
        const bool u = !L.attn_only && is_v7_weight(L.wu);
        const bool d = !L.attn_only && is_v7_weight(L.wd);
        any_v7 |= q || k || v || o || g || u || d;
        all_v7 &= q && k && v && o && (L.attn_only ? l == spec.n_layers - 1 : g && u && d);
    }
    if (!any_v7) ws.try_init_persist(spec.n_layers);
    require(ws.l3->reserve(14ULL * 1024ULL * 1024ULL));

    const bool prof = (execution_option("KUNLUN_PP_STEP_PROFILE") && std::strcmp(execution_option("KUNLUN_PP_STEP_PROFILE"), "0") != 0);
    double t_setup=0, t_epi=0, t_rms=0, t_dq=0, t_qkv=0, t_norm=0, t_rope=0, t_unpk=0, t_kq=0, t_mask=0, t_sm=0, t_pv=0, t_aout=0, t_wo=0, t_gu=0, t_q11=0, t_dn=0;
    auto t_prof_prev = std::chrono::steady_clock::now();
    auto mark = [&](double & acc) {
        if (!prof) return;
        check(xpu_wait());
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prof_prev).count();
        t_prof_prev = now;
    };
    [[maybe_unused]] auto reset_mark = [&]() {
        if (!prof) return;
        check(xpu_wait());
        t_prof_prev = std::chrono::steady_clock::now();
    };

    char * l3c = (char *)ws.l3->pointer;
    void * l3_as  = l3c + 13ULL * 1024 * 1024 + 768ULL * 1024;
    void * l3_ss  = (char *)l3_as + 2048;
    const bool allow_m512 = !(execution_option("KUNLUN_PP_M512") && std::strcmp(execution_option("KUNLUN_PP_M512"), "0") == 0);

    reset_mark();
    for (int m_off = 0; m_off < spec.M; ) {
        const int pos0 = spec.pos0 + m_off;
        const int slot0 = spec.slot0 + m_off;
        const int rem = spec.M - m_off;
        int mc = std::min(256, rem);
        if (allow_m512 && rem > 256) {
            const int mc512 = std::min(512, rem);
            if ((mc512 & 63) == 0) {
                mc = mc512;
            }
        }
        const int S = pos0 + mc;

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

        // Check On-Chip SDNN Flash-Attention eligibility for this chunk!
        const char * fa_env = execution_option("KUNLUN_PP_FA");
        const bool fa_enabled = !(fa_env && std::strcmp(fa_env, "0") == 0);
        bool use_persist_fa = !any_v7 && ws.persist_ready && ((mc & 63) == 0) && ((pos0 & 63) == 0) &&
                              (S <= PPPrefillWorkspace::Impl::kPersistSCap) &&
                              (slot0 == pos0) && (spec.n_layers <= PPPrefillWorkspace::Impl::kPersistMaxLayers);
        if (use_persist_fa && pos0 > 0) {
            for (int l = 0; l < spec.n_layers; ++l) {
                if (ws.persist_kc_ptr[l] != spec.layers[l].k_cache || ws.persist_valid_end[l] != pos0) {
                    use_persist_fa = false;
                    break;
                }
            }
        }
        // Stateless single-layer scratch FA for pos0 == 0: reuses ws.k_hsd/v_hsd with zero cross-call state
        // and zero extra HBM, keeping KV lifecycle safety intact for V7 and non-persistent paths.
        const bool use_scratch_fa = !use_persist_fa && fa_enabled && (pos0 == 0) && (slot0 == 0) &&
                                    ((mc & 63) == 0) && (mc <= PPPrefillWorkspace::Impl::kPersistSCap);
        const bool use_fa = use_persist_fa || use_scratch_fa;
        // Flash attention only needs the two half-precision KV tiles.
        // Reserve full FP32 scores and mask lazily on the first fallback
        // chunk. Standalone M=1 matrix workspaces need neither allocation.
        if (use_scratch_fa) {
            native_reserve(ws.k_hsd, spec.device, PPPrefillWorkspace::Impl::kFaLayerBytes);
            native_reserve(ws.v_hsd, spec.device, PPPrefillWorkspace::Impl::kFaLayerBytes);
        } else if (!use_fa) {
            ws.ensure_s(S);
        }
        const int non_persist_s_stride = S;
        // For mc <= 128, Q_hmd FP16 (1 MB) fits in L3 at l3c+6MB; for mc>=256, use ws.q_hmd GM!
        void * fa_q_hmd_ptr = small_m ? (void *)(l3c + 6ULL * 1024 * 1024) : q_hmd_ptr;
        void * fa_o_l3_ptr  = big_m ? (void *)(l3c + 2ULL * 1024 * 1024) : (void *)l3c;
        void * fa_pscr_ptr  = big_m ? (void *)(l3c + 10ULL * 1024 * 1024 + 512ULL * 1024) : (void *)(l3c + 8ULL * 1024 * 1024);

        if (ws.cos_cache_mc != mc || ws.cos_cache_pos0 != pos0 ||
            ws.cos_cache_base != spec.rope_freq_base || ws.cos_cache_scale != spec.rope_freq_scale) {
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
            ws.cos_cache_mc = mc; ws.cos_cache_pos0 = pos0;
            ws.cos_cache_base = spec.rope_freq_base; ws.cos_cache_scale = spec.rope_freq_scale;
        }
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
        std::vector<unsigned char> hdescs((size_t)spec.n_layers * 9 * 256, 0);
        std::vector<int> layer_kv_stride(spec.n_layers);
        std::vector<void *> layer_kh(spec.n_layers), layer_vh(spec.n_layers);
        std::vector<bool> layer_need_unpk(spec.n_layers, false);

        if (any_v7) ws.ensure_v7_dq();
        void * scr0_base = any_v7 ? ws.w8_scr_0->data() : nullptr;
        void * scr0_hi   = any_v7 ? (void *)((char *)ws.w8_scr_0->data() + 16ULL * 1024 * 1024) : nullptr;
        void * scr1_base = any_v7 ? ws.w8_scr_1->data() : nullptr;
        void * scr_cd_q  = any_v7 ? ws.w8_scr_cd_q->data() : nullptr;
        void * scr_cd_k  = any_v7 ? ws.w8_scr_cd_k->data() : nullptr;
        const char * cd_dq_env = execution_option("KUNLUN_PP_CDNN_DQ");
        const bool use_cdnn_dq = any_v7 && (ws.stream_cdnn != nullptr) && !(cd_dq_env && std::strcmp(cd_dq_env, "0") == 0);
        // Q for layer l+1 overlaps the QKV GEMM for l. With WO prefetch,
        // the three live matrices during this GEMM are Q[l], Q[l+1] and
        // WO[l]. After RoPE fences the main stream, Q[l] can hold WO[l+1].
        // The first layer uses scr0_base, so no previous prefetch is assumed.
        const bool early_q = use_cdnn_dq && all_v7 && mc >= 128;
        const bool early_wo = early_q && mc >= 256;
        if (early_q) ws.ensure_pair_dq();
        if (early_q && !ws.w8_q_alt) ws.w8_q_alt.reset(new Buffer(ws.id, 16ULL << 20));
        if (early_wo && !ws.w8_wo_alt) ws.w8_wo_alt.reset(new Buffer(ws.id, 16ULL << 20));
        auto q_slot = [&](int layer) -> void * {
            if (!early_q) return scr_cd_q;
            const int slot = layer % (early_wo ? 3 : 2);
            if (slot == 0) return scr_cd_q;
            return slot == 1 ? ws.w8_q_alt->data() : ws.w8_wo_alt->data();
        };
        auto wo_slot = [&](int layer) { return early_wo && layer > 0 ? q_slot(layer + 2) : scr0_base; };
        const char * cd_kc_env = execution_option("KUNLUN_PP_CDNN_KC");
        const bool use_cdnn_kc = (ws.stream_cdnn != nullptr) && !(cd_kc_env && std::strcmp(cd_kc_env, "0") == 0);
        const char * cd_wv_env = execution_option("KUNLUN_PP_CDNN_WV");
        // K and V each have ceil(16 * 128 / 60) = 35 waves. W4 FFN
        // skips two large dequantizations, shortening the prefetch window.
        // Split K as well, using disjoint prefix/suffix ranges in scr_cd_k.
        auto cd_k_count = [&](int prev) {
            const auto & P = spec.layers[prev];
            if (!use_fa) return 35;
            if (!P.wg || !P.wg->pp_w4_ready()) return mc <= 256 ? 30 : 35;
            return P.wd && P.wd->pp_w4_ready() ? 0 : 12;
        };
        auto cd_v_count = [&](int prev) {
            if (cd_wv_env) return std::max(0, std::min(35, std::atoi(cd_wv_env)));
            if (early_q) {
                if (!use_fa && mc >= 512) return 35;
                if (!early_wo) return mc <= 128 ? 30 : 32;
                return mc == 256 ? 10 : std::min(24, (mc - 128) / 16);
            }
            if (cd_k_count(prev) < 35) return 0;
            return mc == 512 ? (pos0 == 0 ? 7 : 17) : 11;
        };
        auto is_v7_dq = [](const CommonQ4Weight * w) { return w && !w->pp_w8_ready() && w->v7_wave60(); };
        auto dq_launch = [&](void * dst_ppw8, const CommonQ4Weight * w, bool neox_perm = false, int w_start = 0, int w_end = 0) {
            const auto info = w->info();
            const int nt = info.n / 64, kb = info.k / 32;
            const int contig_cl = (info.n == 11008) ? 1 : 0;
            const int k_tile = (info.k == 11008) ? 1856 : 2048;
            const int k_pad  = (info.k == 11008) ? 11136 : 4096;
            const int k_tile_blks = k_tile / 32;
            const int n_k = k_pad / k_tile;
            const int pack_nk = (nt << 16) | (kb << 1) | contig_cl;
            const int pack_kt = (neox_perm ? (int)(1u << 31) : 0) | (k_tile_blks << 16) | n_k;
            const int pack_wr = (w_start << 16) | w_end;
            const void * w_v7 = w->data();
            const void * eye  = ws.w8_i32->data();
            native_launch(ws.k_dq_ppw8, {
                native_arg(dst_ppw8), native_arg(w_v7), native_arg(eye),
                native_arg(pack_nk), native_arg(pack_kt), native_arg(pack_wr)
            }, 8);
        };
        auto dq_launch_cdnn = [&](void * dst_ppw8, const CommonQ4Weight * w, bool neox_perm = false, int w_start = 0, int w_end = 0) {
            const auto info = w->info();
            const int nt = info.n / 64, kb = info.k / 32;
            const int contig_cl = (info.n == 11008) ? 1 : 0;
            const int k_tile = (info.k == 11008) ? 1856 : 2048;
            const int k_pad  = (info.k == 11008) ? 11136 : 4096;
            const int k_tile_blks = k_tile / 32;
            const int n_k = k_pad / k_tile;
            const int pack_nk = (nt << 16) | (kb << 1) | contig_cl;
            const int pack_kt = (neox_perm ? (int)(1u << 31) : 0) | (k_tile_blks << 16) | n_k;
            const int pack_wr = (w_start << 16) | w_end;
            const void * w_v7 = w->data();
            const void * lut = early_q ? ws.w8_pair_lut->data() : ws.w8_cdnn_lut->data();
            native_launch_stream(early_q ? ws.k_dq_pair : ws.k_dq_ppw8_cdnn, {
                native_arg(dst_ppw8), native_arg(w_v7), native_arg(lut),
                native_arg(pack_nk), native_arg(pack_kt), native_arg(pack_wr)
            }, 16, ws.stream_cdnn);
        };

        for (int l = 0; l < spec.n_layers; ++l) {
            const auto & L = spec.layers[l];
            require(L.wq && L.wk && L.wv && L.wwo);
            require((L.wq->pp_w8_ready() || L.wq->v7_wave60()) &&
                    (L.wk->pp_w8_ready() || L.wk->v7_wave60()) &&
                    (L.wv->pp_w8_ready() || L.wv->v7_wave60()) &&
                    (L.wwo->pp_w8_ready() || L.wwo->v7_wave60()));
            if (!L.attn_only) {
                require(L.wg && L.wu && L.wd);
                require((L.wg->pp_w8_ready() || L.wg->v7_wave60()) &&
                        (L.wu->pp_w8_ready() || L.wu->v7_wave60()) &&
                        (L.wd->pp_w8_ready() || L.wd->v7_wave60()));
                require(L.wg->pp_w4_ready() == L.wu->pp_w4_ready());
            }

            if (use_fa) {
                layer_kh[l] = use_persist_fa ? ws.fa_k_layer(l) : ws.k_hsd->data();
                layer_vh[l] = use_persist_fa ? ws.fa_v_layer(l) : ws.v_hsd->data();
                layer_kv_stride[l] = PPPrefillWorkspace::Impl::kPersistSCap;
                layer_need_unpk[l] = false;
            } else {
                layer_kh[l] = ws.k_hsd->data();
                layer_vh[l] = ws.v_hsd->data();
                layer_kv_stride[l] = non_persist_s_stride;
                layer_need_unpk[l] = (pos0 > 0);
            }

            unsigned char * base = hdescs.data() + (size_t)l * 9 * 256;

            {
                const CommonQ4Weight * qkv_w[3] = {L.wq, L.wk, L.wv};
                void * qkv_y[3] = {l3_q, l3_k, l3_v};
                W8PPGemmDescHost qkv_w8{}, qkv_w4{};
                auto init_qkv = [&](W8PPGemmDescHost & d) {
                    d.X = (uint64_t)(uintptr_t)l3_xq8;
                    d.act_s = (uint64_t)(uintptr_t)l3_as;
                    d.tags = (uint64_t)(uintptr_t)ws.tags->data();
                    d.M = mc; d.N = 4096; d.K_sub = 4096; d.k_tile = 2048;
                    d.k_off = 0; d.k_stride_x = 4096; d.kt_start = 0; d.w_tile_stride_kt = 2;
                    d.ldy = qkv_ldy; d.nmat = 0;
                };
                init_qkv(qkv_w8);
                init_qkv(qkv_w4);
                const bool layer_cd_qk = use_cdnn_dq && (l > 0);
                void * qkv_scr[3] = {layer_cd_qk ? q_slot(l) : scr0_base, layer_cd_qk ? scr_cd_k : scr0_hi, scr1_base};
                bool qkv_w8_all_dq = true;
                for (int qi = 0; qi < 3; ++qi) {
                    W8PPGemmDescHost & dst = qkv_w[qi]->pp_w4_ready() ? qkv_w4 : qkv_w8;
                    if (!qkv_w[qi]->pp_w4_ready() && !is_v7_dq(qkv_w[qi])) qkv_w8_all_dq = false;
                    const int idx = dst.nmat++;
                    dst.Y[idx]  = (uint64_t)(uintptr_t)qkv_y[qi];
                    dst.W[idx]  = (uint64_t)(uintptr_t)(is_v7_dq(qkv_w[qi]) ? qkv_scr[qi] : qkv_w[qi]->pp_weight_data());
                    const bool use_neox_dq = (qi < 2) && is_v7_dq(qkv_w[qi]) && !qkv_w[qi]->pp_w8_neox();
                    dst.ws[idx] = (uint64_t)(uintptr_t)(use_neox_dq ? ws.get_neox_scales(qkv_w[qi]) : qkv_w[qi]->w8_scales_data());
                }
                if (qkv_w8.nmat > 0) {
                    std::memcpy(base + 0 * 256, &qkv_w8, sizeof(qkv_w8));
                }
                if (qkv_w4.nmat > 0) std::memcpy(base + ((qkv_w8.nmat & 0xFF) > 0 ? 8 : 0) * 256, &qkv_w4, sizeof(qkv_w4));
            }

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
                rp16.K_cache = use_cdnn_kc ? 0ULL : (uint64_t)(uintptr_t)L.k_cache;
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
                rp.M = mc; rp.S = layer_kv_stride[l]; rp.pos0 = pos0; rp.slot0 = slot0; rp.ld_qkv = qkv_ldy;
                std::memcpy(base + 1 * 256, &rp, sizeof(rp));
            }

            void * wo_dst = (L.attn_only && L.wo_out_f32)
                ? (void *)((float *)L.wo_out_f32 + (size_t)m_off * 4096)
                : l3_y0;
            W8PPGemmDescHost wo{};
            wo.Y[0] = (uint64_t)(uintptr_t)wo_dst;
            wo.X = (uint64_t)(uintptr_t)l3_xq8;
            wo.W[0] = (uint64_t)(uintptr_t)(is_v7_dq(L.wwo) ? wo_slot(l) : L.wwo->pp_weight_data());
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
                gu.W_g = (uint64_t)(uintptr_t)(is_v7_dq(w_gate) ? scr0_base : w_gate->pp_weight_data());
                gu.W_u = (uint64_t)(uintptr_t)(is_v7_dq(w_up)   ? scr1_base : w_up->pp_weight_data());
                gu.act_s = (uint64_t)(uintptr_t)l3_as;
                gu.ws_g = (uint64_t)(uintptr_t)w_gate->w8_scales_data();
                gu.ws_u = (uint64_t)(uintptr_t)w_up->w8_scales_data();
                gu.sig_ktbl = (uint64_t)(uintptr_t)ws.sig_ktbl->data();
                gu.sig_btbl = (uint64_t)(uintptr_t)ws.sig_btbl->data();
                gu.tags = (uint64_t)(uintptr_t)ws.tags->data();
                gu.M = mc; gu.N = 11008; gu.K = 4096; gu.ldy = gu_ldy;
                gu.load_lut = 1;
                std::memcpy(base + 3 * 256, &gu, sizeof(gu));

                const int dk_tile = is_v7_dq(L.wd) ? 1856 : L.wd->pp_w8_k_tile();
                const int dk_pad  = is_v7_dq(L.wd) ? 11136 : L.wd->pp_w8_k_pad();
                const void * wd_ptr = is_v7_dq(L.wd) ? scr0_base : L.wd->pp_weight_data();
                const int dn_k    = dk_pad / dk_tile;
                if (dn_splits == 1) {
                    W8PPGemmDescHost dn{};
                    dn.Y[0] = (uint64_t)(uintptr_t)dn0_ptr;
                    dn.X = (uint64_t)(uintptr_t)ffn_q8_ptr;
                    dn.W[0] = (uint64_t)(uintptr_t)wd_ptr;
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
                    dn0.W[0] = (uint64_t)(uintptr_t)wd_ptr;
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
                    dn0.W[0] = (uint64_t)(uintptr_t)wd_ptr;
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

        mark(t_setup);
        for (int l = 0; l < spec.n_layers; ++l) {
            const auto & L = spec.layers[l];
            char * dbase = (char *)ws.desc_ring->data() + (size_t)l * 9 * 256;
            void * d_qkv  = dbase + 0 * 256;
            void * d_rp   = dbase + 1 * 256;
            void * d_wo   = dbase + 2 * 256;
            void * d_gu   = dbase + 3 * 256;
            void * d_dn0  = dbase + 4 * 256;
            void * d_dn1  = dbase + 5 * 256;
            void * d_fa   = dbase + 6 * 256;
            void * d_dn2  = dbase + 7 * 256;
            void * d_qkv2 = dbase + 8 * 256;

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

            const bool launch_next_cd_qk = use_cdnn_dq && !L.attn_only && (l + 1 < spec.n_layers) &&
                (is_v7_dq(spec.layers[l + 1].wq) || is_v7_dq(spec.layers[l + 1].wk));

            // 2. Fused QKV GEMM (on-the-fly v7_wave60 -> pp_w8 dequant when needed; permute Wq/Wk to NeoX on-the-fly!)
            const bool norm_rope = !L.wq->pp_w8_neox();
            const bool cur_cd_qk = use_cdnn_dq && (l > 0);
            const int cd_wv_waves = cur_cd_qk && (is_v7_dq(L.wq) || is_v7_dq(L.wk)) ? cd_v_count(l - 1) : 0;
            const bool cur_cd_wv = cd_wv_waves > 0 && is_v7_dq(L.wv);
            if (is_v7_dq(L.wq) || is_v7_dq(L.wk) || is_v7_dq(L.wv)) {
                if (!cur_cd_qk) {
                    if (is_v7_dq(L.wq)) dq_launch(scr0_base, L.wq, norm_rope);
                    if (is_v7_dq(L.wk)) dq_launch(scr0_hi,   L.wk, norm_rope);
                } else if (is_v7_dq(L.wk) && cd_k_count(l - 1) < 35) {
                    dq_launch(scr_cd_k, L.wk, norm_rope, cd_k_count(l - 1), 0);
                }
                if (is_v7_dq(L.wv)) {
                    if (cur_cd_wv) {
                        if (cd_wv_waves < 35) dq_launch(scr1_base, L.wv, false, cd_wv_waves, 0);
                    } else {
                        dq_launch(scr1_base, L.wv, false);
                    }
                }
                if (cur_cd_qk && (is_v7_dq(L.wq) || is_v7_dq(L.wk) || cur_cd_wv)) {
                    check(xpu_wait(ws.stream_cdnn));
                }
                mark(t_dq);
            }
            if (early_q && launch_next_cd_qk) {
                const auto & next = spec.layers[l + 1];
                dq_launch_cdnn(q_slot(l + 1), next.wq, !next.wq->pp_w8_neox());
            }
            if (L.wq->pp_w4_ready() == L.wk->pp_w4_ready() && L.wq->pp_w4_ready() == L.wv->pp_w4_ready()) {
                native_launch(L.wq->pp_w4_ready() ? ws.k_gemm_w4 : ws.k_gemm, {native_arg(d_qkv), native_arg(mc)}, 8);
            } else {
                native_launch(ws.k_gemm,    {native_arg(d_qkv),  native_arg(mc)}, 8);
                native_launch(ws.k_gemm_w4, {native_arg(d_qkv2), native_arg(mc)}, 8);
            }
            mark(t_qkv);

            if (norm_rope && (!is_v7_dq(L.wq) || !is_v7_dq(L.wk))) {
                native_launch(ws.k_deint_qk, {native_arg(l3_q), native_arg(l3_k), native_arg(mc), native_arg(qkv_ldy)}, 16);
                mark(t_norm);
            }

            auto prefetch_after_rope = [&]() {
                if (!launch_next_cd_qk) return;
                const auto & next = spec.layers[l + 1];
                const bool permute = !next.wq->pp_w8_neox();
                if (!early_q && is_v7_dq(next.wq)) dq_launch_cdnn(scr_cd_q, next.wq, permute);
                if (is_v7_dq(next.wk) && cd_k_count(l) > 0)
                    dq_launch_cdnn(scr_cd_k, next.wk, permute, 0, cd_k_count(l));
                if (early_wo) dq_launch_cdnn(wo_slot(l + 1), next.wwo);
            };

            if (use_fa) {
                if (l > 0 && ws.stream_cdnn && (!cur_cd_qk || (!is_v7_dq(L.wq) && !is_v7_dq(L.wk)))) {
                    check(xpu_wait(ws.stream_cdnn));
                }
                // 3. 4-token-batched FP16 RoPE + KV Cache + V_htd
                native_launch(ws.k_rope_f16, {native_arg(d_rp)}, 8);
                mark(t_rope);

                if (ws.stream_cdnn) {
                    check(xpu_wait());
                    if (use_cdnn_kc || norm_rope) {
                        const int do_perm = norm_rope ? 1 : 0;
                        const void * k_src = use_cdnn_kc ? layer_kh[l] : nullptr;
                        native_launch_stream(ws.k_neox2norm, {
                            native_arg(L.k_cache), native_arg(k_src),
                            native_arg(slot0), native_arg(pos0), native_arg(mc), native_arg(do_perm)
                        }, 16, ws.stream_cdnn);
                    }
                    prefetch_after_rope();
                    mark(t_norm);
                } else if (norm_rope) {
                    const int do_perm = 1;
                    native_launch(ws.k_neox2norm, {
                        native_arg(L.k_cache), native_arg(nullp),
                        native_arg(slot0), native_arg(pos0), native_arg(mc), native_arg(do_perm)
                    }, 16);
                    mark(t_norm);
                }

                if (use_persist_fa) {
                    ws.persist_kc_ptr[l] = L.k_cache;
                    ws.persist_valid_end[l] = S;
                } else if (l < PPPrefillWorkspace::Impl::kPersistMaxLayers) {
                    ws.persist_valid_end[l] = 0;
                }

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

                if (ws.stream_cdnn && (norm_rope || launch_next_cd_qk)) {
                    check(xpu_wait());
                    if (norm_rope) {
                        const int do_perm = 1;
                        native_launch_stream(ws.k_neox2norm, {
                            native_arg(L.k_cache), native_arg(nullp),
                            native_arg(slot0), native_arg(pos0), native_arg(mc), native_arg(do_perm)
                        }, 16, ws.stream_cdnn);
                    }
                    prefetch_after_rope();
                    mark(t_norm);
                } else if (norm_rope) {
                    const int do_perm = 1;
                    native_launch(ws.k_neox2norm, {
                        native_arg(L.k_cache), native_arg(nullp),
                        native_arg(slot0), native_arg(pos0), native_arg(mc), native_arg(do_perm)
                    }, 16);
                    mark(t_norm);
                }

                // 4. Unpack past KV cache
                if (layer_need_unpk[l]) {
                    void * kh = layer_kh[l], * vh = layer_vh[l];
                    const void * kc = L.k_cache, * vc = L.v_cache;
                    int kvs = layer_kv_stride[l];
                    int deint_k = norm_rope ? 1 : 0;
                    native_launch(ws.k_unpk, {
                        native_arg(kh), native_arg(vh), native_arg(kc), native_arg(vc),
                        native_arg(pos0), native_arg(kvs), native_arg(deint_k)
                    }, 8);
                    mark(t_unpk);
                }

                void * scores_ptr = ws.scores->data();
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
            if (is_v7_dq(L.wwo) && !(early_wo && l > 0)) {
                dq_launch(scr0_base, L.wwo);
                mark(t_dq);
            }
            native_launch(L.wwo->pp_w4_ready() ? ws.k_gemm_w4 : ws.k_gemm, {native_arg(d_wo), native_arg(mc)}, 8);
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
            {
                const CommonQ4Weight * w_gate = L.swap_glu ? L.wu : L.wg;
                const CommonQ4Weight * w_up   = L.swap_glu ? L.wg : L.wu;
                if (is_v7_dq(w_gate) || is_v7_dq(w_up)) {
                    if (is_v7_dq(w_gate)) dq_launch(scr0_base, w_gate);
                    if (is_v7_dq(w_up))   dq_launch(scr1_base, w_up);
                    mark(t_dq);
                }
            }
            native_launch(L.wg->pp_w4_ready() ? ws.k_gu_w4 : ws.k_gu, {native_arg(d_gu), native_arg(mc)}, 8);
            if (launch_next_cd_qk && cd_v_count(l) > 0 && is_v7_dq(spec.layers[l + 1].wv)) {
                check(xpu_wait());
                dq_launch_cdnn(scr1_base, spec.layers[l + 1].wv, false, 0, cd_v_count(l));
            }
            mark(t_gu);

            // 10. 1-Pass Per-Row INT8 Quant(11008 -> ld_q=11136)
            native_launch(ws.k_rms, {
                native_arg(ffn_q8_ptr), native_arg(l3_as), native_arg(nullp), native_arg(nullp),
                native_arg(gu_out_ptr), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
                native_arg(l3_ss), native_arg(mc), native_arg(K11k), native_arg(K11k_pad), native_arg(gu_ldy), native_arg(K4k), native_arg(zero_eps), native_arg(mode0)
            }, 8);
            mark(t_q11);

            // 11. Down GEMM -> dn0 (+ dn1, + dn2 for M>256)
            if (is_v7_dq(L.wd)) {
                dq_launch(scr0_base, L.wd);
                mark(t_dq);
            }
            auto & k_dn = L.wd->pp_w4_ready() ? ws.k_gemm_w4 : ws.k_gemm;
            native_launch(k_dn, {native_arg(d_dn0), native_arg(mc)}, 8);
            if (dn_splits >= 2) {
                native_launch(k_dn, {native_arg(d_dn1), native_arg(mc)}, 8);
            }
            if (dn_splits >= 3) {
                native_launch(k_dn, {native_arg(d_dn2), native_arg(mc)}, 8);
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
        if (ws.stream_cdnn) check(xpu_wait(ws.stream_cdnn));
        mark(t_epi);
        m_off += mc;
    }

    if (prof) {
        double tot = t_setup+t_epi+t_rms+t_dq+t_qkv+t_norm+t_rope+t_unpk+t_kq+t_mask+t_sm+t_pv+t_aout+t_wo+t_gu+t_q11+t_dn;
        std::fprintf(stderr,
            "[PP_STEP M=%d pos0=%d L=%d] tot=%.1fms | setup=%.1f epi=%.1f rms=%.1f dq=%.1f qkv=%.1f norm=%.1f rope=%.1f unpk=%.1f kq=%.1f mask=%.1f sm=%.1f pv=%.1f aout=%.1f wo=%.1f gu=%.1f q11=%.1f dn=%.1f\n",
            spec.M, spec.pos0, spec.n_layers, tot,
            t_setup, t_epi, t_rms, t_dq, t_qkv, t_norm, t_rope, t_unpk, t_kq, t_mask, t_sm, t_pv, t_aout, t_wo, t_gu, t_q11, t_dn);
    }

    m1_note_kv_invalidation(spec.device);
    m1_note_sdnn_clobber(spec.device);
}

#include "tp-pp.inc"
