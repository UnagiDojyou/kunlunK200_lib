#include "q4-internal.h"
#include "llama7b-internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace kunlun {

namespace detail __attribute__((visibility("hidden"))) {
bool pp_same_queue(int device);

struct GenPPRopeKVF16DescHost {
    uint64_t Q_in, K_in, V_in, cos_tab, sin_tab;
    uint64_t Q_hmd, K_hsd, V_htd, V_cache;
    int32_t  M, S_cap, pos0, slot0, ld_q, ld_kv, H_kv, D;
};

struct GenPPFlashAttnDescHost {
    uint64_t Q_hmd, K_hsd, V_htd, O_out, P_scratch;
    uint64_t exp_ktbl, exp_btbl, diag_mask, ones_i16;
    int32_t  H, H_kv, D, M, pos0, S_cap;
    float    attn_scale;
    int32_t  pad0;
};

struct GenPPNeoxScaleEntry {
    const void * src;
    uint64_t generation;
    int n_rows;
    int head_dim;
    std::unique_ptr<Buffer> buf;
};

// Choose exact-divisor or minimal-padding (k_tile, n_k, k_pad) with k_tile <= 2048 and k_tile % 64 == 0.
static void choose_pp_k_tile(int K, int & k_tile_out, int & n_k_out, int & k_pad_out) {
    const int kb = K / 32;
    if (K <= 2048 && (K % 64) == 0) {
        k_tile_out = K; n_k_out = 1; k_pad_out = K;
        return;
    }
    const int min_nk = (K + 2047) / 2048;
    // Prefer an exact divisor of kb with even k_tile_blks <= 64
    for (int nk = min_nk; nk <= min_nk + 2 && nk <= 8; ++nk) {
        if ((kb % nk) == 0) {
            int ktb = kb / nk;
            if (ktb <= 64 && (ktb % 2) == 0) {
                k_tile_out = ktb * 32;
                n_k_out = nk;
                k_pad_out = K;
                return;
            }
        }
    }
    // Minimal padding: pick nk >= min_nk minimizing pad
    int best_nk = min_nk, best_ktb = 64, best_pad = 1 << 30;
    for (int nk = min_nk; nk <= min_nk + 2 && nk <= 8; ++nk) {
        int ktb = (kb + nk - 1) / nk;
        if (ktb & 1) ++ktb;
        if (ktb > 64) continue;
        int pad = nk * ktb * 32 - K;
        if (pad < best_pad) {
            best_pad = pad;
            best_nk = nk;
            best_ktb = ktb;
        }
    }
    k_tile_out = best_ktb * 32;
    n_k_out = best_nk;
    k_pad_out = best_nk * best_ktb * 32;
}

} // namespace detail

struct __attribute__((visibility("hidden"))) GenericPPWorkspace::Impl {
    int id = -1;
    bool initialized = false;
    Kernel::Impl k_gemm{}, k_gu{}, k_rms{}, k_swiglu_q8{};
    Kernel::Impl k_rope_f16{}, k_fa{}, k_neox2norm{};
    Kernel::Impl k_dq_ppw8{}, k_dq_pair{};
    XPUStream stream_cdnn = nullptr;
    xdnn::Context * vendor = nullptr;
    std::shared_ptr<NativeL3> l3;

    // Constant small LUTs
    std::unique_ptr<Buffer> tags, sig_ktbl, sig_btbl, exp_ktbl, exp_btbl, diag_mask_16, ones_i16;
    std::unique_ptr<Buffer> w8_i32, w8_pair_lut, desc_ring;

    // Dynamic shape-sized scratch buffers
    std::unique_ptr<Buffer> cos_tab, sin_tab;
    int cos_mc = -1, cos_pos0 = -1, cos_d = 0;
    float cos_fb = 0.0f, cos_fs = 0.0f;
    std::vector<float> cos_ff;

    std::unique_ptr<Buffer> res_buf, q_hmd, k_hsd, v_htd, ffn_q8_gm, m512_scratch;
    std::unique_ptr<Buffer> w8_scr_0, w8_scr_1, w8_scr_2;
    size_t scr0_cap = 0, scr1_cap = 0, scr2_cap = 0;
    size_t res_cap = 0, q_hmd_cap = 0, kv_hsd_cap = 0, ffn_q8_cap = 0, m512_cap = 0;
    std::vector<detail::GenPPNeoxScaleEntry> neox_scales_cache;

    ~Impl() {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (id >= 0) {
            select(id);
            xpu_wait();
            if (stream_cdnn) { xpu_wait(stream_cdnn); xpu_stream_destroy(stream_cdnn); stream_cdnn = nullptr; }
            for (auto * k : {&k_gemm, &k_gu, &k_rms, &k_swiglu_q8, &k_rope_f16, &k_fa, &k_neox2norm, &k_dq_ppw8, &k_dq_pair}) {
                if (k->code) { xpu_free(k->code); k->code = nullptr; }
            }
        }
        if (vendor) { xdnn::destroy_context(vendor); vendor = nullptr; }
    }

    void init(int device) {
        require(id == -1 || id == device);
        if (initialized) return;
        select(device);
        id = device;
        load_kernel(k_gemm,      "kunlun-w8-pp-gemm",              device, true);
        load_kernel(k_gu,        "kunlun-w8-pp-gu-swiglu",         device, true);
        load_kernel(k_rms,       "kunlun-pp-rms-quant",            device, true);
        load_kernel(k_swiglu_q8, "kunlun-gen-pp-swiglu-q8",        device, true);
        load_kernel(k_rope_f16,  "kunlun-gen-pp-rope-kv-f16",      device, true);
        load_kernel(k_fa,        "kunlun-gen-pp-flash-attn",       device, true);
        load_kernel(k_neox2norm, "kunlun-gen-pp-neox-to-norm-f16", device, false);
        load_kernel(k_dq_ppw8,   "kunlun-v7-wave60-dequant-ppw8",  device, true);
        load_kernel(k_dq_pair,   "kunlun-v7-wave60-dequant-ppw8-pair", device, false);

        vendor = xdnn::create_context();
        require(vendor);
        vendor->set_ncluster(4);
        l3 = native_l3[device].lock();
        if (!l3) { l3.reset(new NativeL3{device}); native_l3[device] = l3; }

        tags.reset(new Buffer(device, 2048ULL * 16 * 4));
        sig_ktbl.reset(new Buffer(device, 512ULL * 16 * 4));
        sig_btbl.reset(new Buffer(device, 512ULL * 16 * 4));
        exp_ktbl.reset(new Buffer(device, 512ULL * 16 * 4));
        exp_btbl.reset(new Buffer(device, 512ULL * 16 * 4));
        diag_mask_16.reset(new Buffer(device, 16ULL * 16 * 4));
        ones_i16.reset(new Buffer(device, 512ULL * 16 * 2));
        desc_ring.reset(new Buffer(device, 64ULL * 10 * 256));
        w8_i32.reset(new Buffer(device, 17408));
        w8_pair_lut.reset(new Buffer(device, 9ULL * 256 * sizeof(uint32_t)));

        {
            std::vector<float> htags(2048 * 16);
            for (int i = 0; i < 2048; ++i)
                for (int j = 0; j < 16; ++j) htags[i * 16 + j] = (float)i;
            check(xpu_memcpy(tags->data(), htags.data(), htags.size() * 4, XPU_HOST_TO_DEVICE));
        }
        {
            std::vector<float> hkt(512 * 16), hbt(512 * 16);
            for (int i = 0; i < 512; ++i) {
                double x0 = (double)i * (16.0 / 512.0), x1 = (double)(i + 1) * (16.0 / 512.0);
                double y0 = std::tanh(x0), y1 = std::tanh(x1);
                float k = (float)((y1 - y0) / (x1 - x0)), b = (float)(y0 - k * x0);
                for (int j = 0; j < 16; ++j) { hkt[i * 16 + j] = k; hbt[i * 16 + j] = b; }
            }
            check(xpu_memcpy(sig_ktbl->data(), hkt.data(), 32768, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(sig_btbl->data(), hbt.data(), 32768, XPU_HOST_TO_DEVICE));
        }
        {
            std::vector<float> hekt(512 * 16, 0.0f), hebt(512 * 16, 0.0f);
            for (int i = 0; i < 511; ++i) {
                double x0 = -(double)i / 32.0, x1 = -(double)(i + 1) / 32.0;
                double y0 = std::exp(x0), y1 = std::exp(x1);
                float k = (float)((y1 - y0) / (x1 - x0)), b = (float)(y0 - k * x0);
                for (int j = 0; j < 16; ++j) { hekt[i * 16 + j] = k; hebt[i * 16 + j] = b; }
            }
            check(xpu_memcpy(exp_ktbl->data(), hekt.data(), 32768, XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(exp_btbl->data(), hebt.data(), 32768, XPU_HOST_TO_DEVICE));
        }
        {
            std::vector<float> hdmask16(16 * 16);
            for (int col = 0; col < 16; ++col)
                for (int row = 0; row < 16; ++row)
                    hdmask16[col * 16 + row] = (col <= row) ? 0.0f : -1e9f;
            check(xpu_memcpy(diag_mask_16->data(), hdmask16.data(), 1024, XPU_HOST_TO_DEVICE));
        }
        {
            std::vector<int16_t> hones(512 * 16, 32767);
            check(xpu_memcpy(ones_i16->data(), hones.data(), hones.size() * 2, XPU_HOST_TO_DEVICE));
        }
        {
            std::vector<int8_t> eye(17408, 0);
            for (int i = 0; i < 32; ++i) eye[i * 32 + i] = 1;
            for (int bk = 0; bk < 32; ++bk)
                for (int r = 0; r < 16; ++r)
                    eye[1024 + bk * 512 + r * 32 + bk] = 1;
            check(xpu_memcpy(w8_i32->data(), eye.data(), eye.size(), XPU_HOST_TO_DEVICE));
        }
        {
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
            check(xpu_memcpy(w8_pair_lut->data(), table.data(), table.size() * sizeof(uint32_t), XPU_HOST_TO_DEVICE));
        }
        check(xpu_wait());
        initialized = true;
    }

    void ensure_bufs(int mc, int n_embd, int n_ff, int dk_pad, int kv_dim) {
        select(id);
        const size_t need_scr0 = std::max<size_t>(
            (size_t)n_ff * (size_t)n_embd,
            aligned((size_t)n_embd * (size_t)n_embd) + (size_t)kv_dim * (size_t)n_embd);
        const size_t need_scr1 = std::max<size_t>((size_t)n_ff * (size_t)n_embd, (size_t)kv_dim * (size_t)n_embd);
        const size_t need_scr2 = std::max<size_t>((size_t)n_embd * (size_t)dk_pad, (size_t)n_embd * (size_t)n_embd);

        if (need_scr0 > scr0_cap) {
            w8_scr_0.reset(new Buffer(id, aligned(need_scr0)));
            scr0_cap = aligned(need_scr0);
        }
        if (need_scr1 > scr1_cap) {
            w8_scr_1.reset(new Buffer(id, aligned(need_scr1)));
            scr1_cap = aligned(need_scr1);
        }
        if (need_scr2 > scr2_cap) {
            w8_scr_2.reset(new Buffer(id, aligned(need_scr2)));
            std::vector<int8_t> zeros(aligned(need_scr2), 0);
            check(xpu_memcpy(w8_scr_2->data(), zeros.data(), zeros.size(), XPU_HOST_TO_DEVICE));
            scr2_cap = aligned(need_scr2);
        }

        const size_t need_res = aligned((size_t)mc * (size_t)n_embd * 4ULL);
        if (need_res > res_cap) { res_buf.reset(new Buffer(id, need_res)); res_cap = need_res; }

        const size_t need_qhmd = aligned(512ULL * (size_t)n_embd * 2ULL);
        if (need_qhmd > q_hmd_cap) { q_hmd.reset(new Buffer(id, need_qhmd)); q_hmd_cap = need_qhmd; }

        const size_t need_kv = aligned(512ULL * (size_t)kv_dim * 2ULL);
        if (need_kv > kv_hsd_cap) {
            k_hsd.reset(new Buffer(id, need_kv));
            v_htd.reset(new Buffer(id, need_kv));
            kv_hsd_cap = need_kv;
        }

        const size_t need_fq8 = aligned((size_t)mc * (size_t)dk_pad);
        if (need_fq8 > ffn_q8_cap) { ffn_q8_gm.reset(new Buffer(id, need_fq8)); ffn_q8_cap = need_fq8; }

        // m512_scratch must hold max(gu_out = mc * n_ff * 4, 2 * mc * n_ff * 4 if K!=4096, 3 * mc * n_embd * 4 for dn1+dn2+dn3)
        const size_t need_m512_ffn = (n_embd == 4096)
            ? aligned((size_t)mc * (size_t)(n_ff + 32) * 4ULL)
            : aligned(2ULL * (size_t)mc * (size_t)n_ff * 4ULL);
        const size_t need_m512_dn = aligned(3ULL * (size_t)mc * (size_t)(n_embd + 32) * 4ULL);
        const size_t need_m512 = std::max(need_m512_ffn, need_m512_dn);
        if (need_m512 > m512_cap) { m512_scratch.reset(new Buffer(id, need_m512)); m512_cap = need_m512; }
    }

    const void * get_neox_scales(const CommonQ4Weight * w, int head_dim) {
        const void * src = w->w8_scales_data();
        require(src);
        const int n_rows = w->info().n;
        const uint64_t generation = w->generation();
        detail::GenPPNeoxScaleEntry * entry = nullptr;
        for (auto & e : neox_scales_cache) {
            if (e.src == src && e.n_rows == n_rows && e.head_dim == head_dim) { entry = &e; break; }
        }
        if (entry && entry->generation == generation) return entry->buf->data();
        select(id);
        check(xpu_wait());
        std::vector<float> h(n_rows), p(n_rows);
        check(xpu_memcpy(h.data(), src, (size_t)n_rows * sizeof(float), XPU_DEVICE_TO_HOST));
        const int n_heads = n_rows / head_dim;
        const int d_half = head_dim / 2;
        for (int head = 0; head < n_heads; ++head) {
            const int off = head * head_dim;
            for (int j = 0; j < d_half; ++j) {
                p[off + j]          = h[off + 2 * j];
                p[off + d_half + j] = h[off + 2 * j + 1];
            }
        }
        if (entry) {
            check(xpu_memcpy(entry->buf->data(), p.data(), (size_t)n_rows * sizeof(float), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            entry->generation = generation;
            return entry->buf->data();
        }
        std::unique_ptr<Buffer> buf(new Buffer(id, aligned((size_t)n_rows * sizeof(float))));
        check(xpu_memcpy(buf->data(), p.data(), (size_t)n_rows * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        const void * ret = buf->data();
        neox_scales_cache.push_back({src, generation, n_rows, head_dim, std::move(buf)});
        return ret;
    }

    void ensure_cos_sin(int mc, int pos0, int D, float freq_base, float freq_scale, const float * freq_factors) {
        const int d_half = D / 2;
        bool ff_match = (freq_factors == nullptr) ? cos_ff.empty()
            : ((int)cos_ff.size() == d_half && std::memcmp(cos_ff.data(), freq_factors, (size_t)d_half * 4) == 0);
        if (cos_tab && cos_mc == mc && cos_pos0 == pos0 && cos_d == D &&
            cos_fb == freq_base && cos_fs == freq_scale && ff_match) {
            return;
        }
        std::vector<float> hcos((size_t)mc * d_half), hsin((size_t)mc * d_half);
        const float theta_scale = std::pow(freq_base, -2.0f / (float)D);
        for (int r = 0; r < mc; ++r) {
            float theta = (float)(pos0 + r);
            for (int j = 0; j < d_half; ++j) {
                float angle = (freq_factors ? (theta / freq_factors[j]) : theta) * freq_scale;
                hcos[(size_t)r * d_half + j] = std::cos(angle);
                hsin[(size_t)r * d_half + j] = std::sin(angle);
                theta *= theta_scale;
            }
        }
        select(id);
        const size_t bytes = aligned(hcos.size() * sizeof(float));
        if (!cos_tab || cos_tab->size() < bytes) {
            cos_tab.reset(new Buffer(id, bytes));
            sin_tab.reset(new Buffer(id, bytes));
        }
        check(xpu_memcpy(cos_tab->data(), hcos.data(), hcos.size() * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(sin_tab->data(), hsin.data(), hsin.size() * sizeof(float), XPU_HOST_TO_DEVICE));
        cos_mc = mc; cos_pos0 = pos0; cos_d = D; cos_fb = freq_base; cos_fs = freq_scale;
        if (freq_factors) cos_ff.assign(freq_factors, freq_factors + d_half);
        else cos_ff.clear();
    }
};

GenericPPWorkspace::GenericPPWorkspace() : impl_(new Impl{}) {}
GenericPPWorkspace::~GenericPPWorkspace() { delete impl_; }

void generic_pp_prefill_execute(GenericPPWorkspace & workspace, const GenericPPRunSpec & spec) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(spec.device >= 0 && spec.device < 2);
    require(spec.M >= 64 && spec.M <= 512 && (spec.M % 4) == 0);
    require(spec.pos0 == 0 && spec.slot0 == 0);
    require(spec.n_layers > 0 && spec.n_layers <= 64);
    require(spec.n_embd >= 1920 && spec.n_embd <= 4096 && (spec.n_embd % 256) == 0);
    require(spec.n_ff >= 256 && spec.n_ff <= 16384 && (spec.n_ff % 256) == 0);
    require(spec.n_head == 32 && (spec.n_head_kv == 4 || spec.n_head_kv == 8 || spec.n_head_kv == 16 || spec.n_head_kv == 32));
    require(spec.head_dim == 64 || spec.head_dim == 128);
    require(spec.n_head * spec.head_dim == spec.n_embd);
    require(spec.embd_f32 && spec.layers);

    auto & ws = *workspace.impl_;
    ws.init(spec.device);
    select(spec.device);
    require(ws.l3->reserve(14ULL * 1024ULL * 1024ULL));

    const int mc      = spec.M;
    const int n_embd  = spec.n_embd;
    const int n_ff    = spec.n_ff;
    const int H_kv    = spec.n_head_kv;
    const int D       = spec.head_dim;
    const int kv_dim  = H_kv * D;
    const bool big_m  = (mc > 256);
    const bool use_fused_gu = (n_embd == 4096); // kunlun-w8-pp-gu-swiglu specializes K=4096 (k_tile=2048, n_k=2)

    // Choose k_tile / n_k / k_pad for E (attn + gu) and FF (down)
    int ek_tile = 0, en_k = 0, ek_pad = 0;
    detail::choose_pp_k_tile(n_embd, ek_tile, en_k, ek_pad);
    require(ek_pad == n_embd); // 2048 -> (2048,1,2048), 4096 -> (2048,2,4096)

    int dk_tile = 0, dn_k = 0, dk_pad = 0;
    detail::choose_pp_k_tile(n_ff, dk_tile, dn_k, dk_pad);

    // Split dn_k across <= 4 GEMM calls so each call satisfies m_strips * K_sub <= 65536 (L1W 2 MiB)
    const int m_strips = ((mc + 31) & ~31) / 32;
    const int max_k_sub = 65536 / m_strips; // 4096 for M=512, 8192 for M=256
    const int max_kt_per_split = std::max(1, max_k_sub / dk_tile);
    int dn_kt_start[4] = {}, dn_kt_cnt[4] = {};
    int dn_splits = 0;
    {
        int rem = dn_k, cur = 0;
        while (rem > 0) {
            require(dn_splits < 4);
            int take = std::min(rem, max_kt_per_split);
            dn_kt_start[dn_splits] = cur;
            dn_kt_cnt[dn_splits]   = take;
            cur += take;
            rem -= take;
            ++dn_splits;
        }
    }

    ws.ensure_bufs(mc, n_embd, n_ff, dk_pad, kv_dim);
    ws.ensure_cos_sin(mc, spec.pos0, D, spec.rope_freq_base, spec.rope_freq_scale, spec.rope_freq_factors);

    // Create secondary CDNN stream if not yet created (guarded by pp_same_queue)
    if (!ws.stream_cdnn) {
        XPUStream cand = nullptr;
        if (xpu_stream_create(&cand) == 0 && cand != nullptr) {
            if (detail::pp_same_queue(spec.device)) {
                xpu_stream_destroy(cand);
            } else {
                ws.stream_cdnn = cand;
            }
        }
    }
    const bool use_cdnn = (ws.stream_cdnn != nullptr);

    // L3 (14 MiB) + GM scratch layout (strictly non-overlapping!)
    char * l3c = (char *)ws.l3->pointer;
    char * m512_base = (char *)ws.m512_scratch->data();
    const int q_ldy  = n_embd;
    const int kv_ldy = kv_dim;
    const int gu_ldy = use_fused_gu ? (big_m ? (n_ff + 32) : n_ff) : n_ff;
    const size_t e_mat_bytes = aligned((size_t)mc * (size_t)n_embd * 4ULL); // <= 8 MiB (E=4096, M=512)

    void * l3_xq8   = (void *)(l3c + 0ULL);                       // [0 .. 2 MiB)
    void * l3_y0    = (void *)(l3c + 2ULL * 1024 * 1024);         // [2 MiB .. 10 MiB): Q, FA_O, WO, dn0
    void * fa_pscr  = (void *)(l3c + 10ULL * 1024 * 1024 + 512ULL * 1024); // [10.5 MiB .. 10.625 MiB)
    void * l3_as    = (void *)(l3c + 13ULL * 1024 * 1024 + 768ULL * 1024); // 2 KiB
    void * l3_ss    = (char *)l3_as + 2048ULL;                             // 2 KiB

    void * q_buf    = l3_y0;
    void * k_buf    = (void *)(m512_base + 0ULL);
    void * v_buf    = (void *)(m512_base + e_mat_bytes);
    void * dn0_ptr  = l3_y0;
    void * dn1_ptr  = (void *)(m512_base + 0ULL);
    void * dn2_ptr  = (void *)(m512_base + e_mat_bytes);
    void * dn3_ptr  = (void *)(m512_base + 2ULL * e_mat_bytes);
    void * gu_out0  = (void *)(m512_base + 0ULL);
    void * gu_out1  = (void *)(m512_base + aligned((size_t)mc * (size_t)n_ff * 4ULL));
    void * ffn_q8   = ws.ffn_q8_gm->data();

    void * scr0_base = ws.w8_scr_0->data();
    void * scr0_hi   = (char *)scr0_base + aligned((size_t)n_embd * (size_t)n_embd);
    void * scr1_base = ws.w8_scr_1->data();
    void * scr2_base = ws.w8_scr_2->data();

    const int neox_bit_flag = spec.rope_neox ? 0 : ((D == 128) ? (1 << 31) : (1 << 30));

    auto weight_waves = [](const CommonQ4Weight * w) -> int {
        const auto wi = w->info();
        const int my_tiles = (wi.n / 64) >> 2;
        const int kb = wi.k / 32;
        return (my_tiles * kb + 59) / 60;
    };

    auto dq_launch = [&](void * dst, const CommonQ4Weight * w, int neox_flag, int kt_val, int nk_val, int w_start = 0, int w_end = 0) {
        const auto wi = w->info();
        const int nt_total = wi.n / 64;
        const int kb = wi.k / 32;
        const int contig_cl = (wi.n == 11008 || wi.n == 5504 || wi.n > wi.k) ? 1 : 0;
        const int pack_nk = (nt_total << 16) | (kb << 1) | contig_cl;
        const int pack_kt = neox_flag | ((kt_val / 32) << 16) | nk_val;
        const int pack_wr = (w_start << 16) | (w_end & 0xFFFF);
        const void * src_w = w->data();
        const void * eye = ws.w8_i32->data();
        native_launch(ws.k_dq_ppw8, {
            native_arg(dst), native_arg(src_w), native_arg(eye),
            native_arg(pack_nk), native_arg(pack_kt), native_arg(pack_wr)
        }, 8);
    };

    auto dq_launch_cdnn = [&](void * dst, const CommonQ4Weight * w, int neox_flag, int kt_val, int nk_val, int w_start = 0, int w_end = 0) {
        const auto wi = w->info();
        const int nt_total = wi.n / 64;
        const int kb = wi.k / 32;
        const int contig_cl = (wi.n == 11008 || wi.n == 5504 || wi.n > wi.k) ? 1 : 0;
        const int pack_nk = (nt_total << 16) | (kb << 1) | contig_cl;
        const int pack_kt = neox_flag | ((kt_val / 32) << 16) | nk_val;
        const int pack_wr = (w_start << 16) | (w_end & 0xFFFF);
        const void * src_w = w->data();
        const void * lut = ws.w8_pair_lut->data();
        native_launch_stream(ws.k_dq_pair, {
            native_arg(dst), native_arg(src_w), native_arg(lut),
            native_arg(pack_nk), native_arg(pack_kt), native_arg(pack_wr)
        }, 16, ws.stream_cdnn);
    };

    // Build all per-layer device descriptors once in host memory and upload in one H2D memcpy!
    // Slots per layer (10 x 256B):
    // 0=Q (or QKV when kv_dim==E), 1=KV (when kv_dim!=E), 2=RoPE, 3=FA, 4=WO, 5=GU, 6=DN0, 7=DN1, 8=DN2, 9=DN3
    std::vector<unsigned char> hdescs((size_t)spec.n_layers * 10 * 256, 0);
    for (int l = 0; l < spec.n_layers; ++l) {
        const auto & L = spec.layers[l];
        require(L.wq && L.wk && L.wv && L.wwo);
        require(L.wq->v7_wave60() && L.wk->v7_wave60() && L.wv->v7_wave60() && L.wwo->v7_wave60());
        unsigned char * base = hdescs.data() + (size_t)l * 10 * 256;

        void * wq_ptr = scr0_base;
        void * wk_ptr = scr0_hi;
        void * wv_ptr = scr1_base;
        const void * wq_s = spec.rope_neox ? L.wq->w8_scales_data() : ws.get_neox_scales(L.wq, D);
        const void * wk_s = spec.rope_neox ? L.wk->w8_scales_data() : ws.get_neox_scales(L.wk, D);
        const void * wv_s = L.wv->w8_scales_data();

        if (kv_dim == n_embd) {
            W8PPGemmDescHost qkv{};
            qkv.Y[0] = (uint64_t)(uintptr_t)q_buf;
            qkv.Y[1] = (uint64_t)(uintptr_t)k_buf;
            qkv.Y[2] = (uint64_t)(uintptr_t)v_buf;
            qkv.X    = (uint64_t)(uintptr_t)l3_xq8;
            qkv.W[0] = (uint64_t)(uintptr_t)wq_ptr;
            qkv.W[1] = (uint64_t)(uintptr_t)wk_ptr;
            qkv.W[2] = (uint64_t)(uintptr_t)wv_ptr;
            qkv.act_s = (uint64_t)(uintptr_t)l3_as;
            qkv.ws[0] = (uint64_t)(uintptr_t)wq_s;
            qkv.ws[1] = (uint64_t)(uintptr_t)wk_s;
            qkv.ws[2] = (uint64_t)(uintptr_t)wv_s;
            qkv.tags  = (uint64_t)(uintptr_t)ws.tags->data();
            qkv.M = mc; qkv.N = n_embd; qkv.K_sub = n_embd; qkv.k_tile = ek_tile;
            qkv.k_off = 0; qkv.k_stride_x = n_embd; qkv.kt_start = 0; qkv.w_tile_stride_kt = en_k;
            qkv.ldy = q_ldy; qkv.nmat = 3;
            std::memcpy(base + 0 * 256, &qkv, sizeof(qkv));
        } else {
            W8PPGemmDescHost dq{};
            dq.Y[0] = (uint64_t)(uintptr_t)q_buf;
            dq.X    = (uint64_t)(uintptr_t)l3_xq8;
            dq.W[0] = (uint64_t)(uintptr_t)wq_ptr;
            dq.act_s = (uint64_t)(uintptr_t)l3_as;
            dq.ws[0] = (uint64_t)(uintptr_t)wq_s;
            dq.tags  = (uint64_t)(uintptr_t)ws.tags->data();
            dq.M = mc; dq.N = n_embd; dq.K_sub = n_embd; dq.k_tile = ek_tile;
            dq.k_off = 0; dq.k_stride_x = n_embd; dq.kt_start = 0; dq.w_tile_stride_kt = en_k;
            dq.ldy = q_ldy; dq.nmat = 1;
            std::memcpy(base + 0 * 256, &dq, sizeof(dq));

            W8PPGemmDescHost dkv{};
            dkv.Y[0] = (uint64_t)(uintptr_t)k_buf;
            dkv.Y[1] = (uint64_t)(uintptr_t)v_buf;
            dkv.X    = (uint64_t)(uintptr_t)l3_xq8;
            dkv.W[0] = (uint64_t)(uintptr_t)wk_ptr;
            dkv.W[1] = (uint64_t)(uintptr_t)wv_ptr;
            dkv.act_s = (uint64_t)(uintptr_t)l3_as;
            dkv.ws[0] = (uint64_t)(uintptr_t)wk_s;
            dkv.ws[1] = (uint64_t)(uintptr_t)wv_s;
            dkv.tags  = (uint64_t)(uintptr_t)ws.tags->data();
            dkv.M = mc; dkv.N = kv_dim; dkv.K_sub = n_embd; dkv.k_tile = ek_tile;
            dkv.k_off = 0; dkv.k_stride_x = n_embd; dkv.kt_start = 0; dkv.w_tile_stride_kt = en_k;
            dkv.ldy = kv_ldy; dkv.nmat = 2;
            std::memcpy(base + 1 * 256, &dkv, sizeof(dkv));
        }

        detail::GenPPRopeKVF16DescHost rp{};
        rp.Q_in = (uint64_t)(uintptr_t)q_buf;
        rp.K_in = (uint64_t)(uintptr_t)k_buf;
        rp.V_in = (uint64_t)(uintptr_t)v_buf;
        rp.cos_tab = (uint64_t)(uintptr_t)ws.cos_tab->data();
        rp.sin_tab = (uint64_t)(uintptr_t)ws.sin_tab->data();
        rp.Q_hmd = (uint64_t)(uintptr_t)ws.q_hmd->data();
        rp.K_hsd = (uint64_t)(uintptr_t)ws.k_hsd->data();
        rp.V_htd = (uint64_t)(uintptr_t)ws.v_htd->data();
        rp.V_cache = (uint64_t)(uintptr_t)L.v_cache;
        rp.M = mc; rp.S_cap = 512; rp.pos0 = spec.pos0; rp.slot0 = spec.slot0;
        rp.ld_q = q_ldy; rp.ld_kv = kv_ldy; rp.H_kv = H_kv; rp.D = D;
        std::memcpy(base + 2 * 256, &rp, sizeof(rp));

        detail::GenPPFlashAttnDescHost fa{};
        fa.Q_hmd = (uint64_t)(uintptr_t)ws.q_hmd->data();
        fa.K_hsd = (uint64_t)(uintptr_t)ws.k_hsd->data();
        fa.V_htd = (uint64_t)(uintptr_t)ws.v_htd->data();
        fa.O_out = (uint64_t)(uintptr_t)l3_y0;
        fa.P_scratch = (uint64_t)(uintptr_t)fa_pscr;
        fa.exp_ktbl  = (uint64_t)(uintptr_t)ws.exp_ktbl->data();
        fa.exp_btbl  = (uint64_t)(uintptr_t)ws.exp_btbl->data();
        fa.diag_mask = (uint64_t)(uintptr_t)ws.diag_mask_16->data();
        fa.ones_i16  = (uint64_t)(uintptr_t)ws.ones_i16->data();
        fa.H = 32; fa.H_kv = H_kv; fa.D = D; fa.M = mc; fa.pos0 = spec.pos0; fa.S_cap = 512;
        fa.attn_scale = spec.attn_scale;
        std::memcpy(base + 3 * 256, &fa, sizeof(fa));

        W8PPGemmDescHost wo{};
        wo.Y[0] = (uint64_t)(uintptr_t)(L.attn_only && L.wo_out_f32 ? L.wo_out_f32 : l3_y0);
        wo.X    = (uint64_t)(uintptr_t)l3_xq8;
        wo.W[0] = (uint64_t)(uintptr_t)scr2_base;
        wo.act_s = (uint64_t)(uintptr_t)l3_as;
        wo.ws[0] = (uint64_t)(uintptr_t)L.wwo->w8_scales_data();
        wo.tags  = (uint64_t)(uintptr_t)ws.tags->data();
        wo.M = mc; wo.N = n_embd; wo.K_sub = n_embd; wo.k_tile = ek_tile;
        wo.k_off = 0; wo.k_stride_x = n_embd; wo.kt_start = 0; wo.w_tile_stride_kt = en_k;
        wo.ldy = n_embd; wo.nmat = 1;
        std::memcpy(base + 4 * 256, &wo, sizeof(wo));

        if (!L.attn_only) {
            require(L.wg && L.wu && L.wd);
            require(L.wg->v7_wave60() && L.wu->v7_wave60() && L.wd->v7_wave60());
            const CommonQ4Weight * w_gate = L.swap_glu ? L.wu : L.wg;
            const CommonQ4Weight * w_up   = L.swap_glu ? L.wg : L.wu;
            if (use_fused_gu) {
                W8PPGuDescHost gu{};
                gu.Y = (uint64_t)(uintptr_t)gu_out0;
                gu.X = (uint64_t)(uintptr_t)l3_xq8;
                gu.W_g = (uint64_t)(uintptr_t)scr0_base;
                gu.W_u = (uint64_t)(uintptr_t)scr1_base;
                gu.act_s = (uint64_t)(uintptr_t)l3_as;
                gu.ws_g = (uint64_t)(uintptr_t)w_gate->w8_scales_data();
                gu.ws_u = (uint64_t)(uintptr_t)w_up->w8_scales_data();
                gu.sig_ktbl = (uint64_t)(uintptr_t)ws.sig_ktbl->data();
                gu.sig_btbl = (uint64_t)(uintptr_t)ws.sig_btbl->data();
                gu.tags = (uint64_t)(uintptr_t)ws.tags->data();
                gu.M = mc; gu.N = n_ff; gu.K = n_embd; gu.ldy = gu_ldy; gu.load_lut = 1;
                std::memcpy(base + 5 * 256, &gu, sizeof(gu));
            } else {
                W8PPGemmDescHost gu{};
                gu.Y[0] = (uint64_t)(uintptr_t)gu_out0;
                gu.Y[1] = (uint64_t)(uintptr_t)gu_out1;
                gu.X    = (uint64_t)(uintptr_t)l3_xq8;
                gu.W[0] = (uint64_t)(uintptr_t)scr0_base;
                gu.W[1] = (uint64_t)(uintptr_t)scr1_base;
                gu.act_s = (uint64_t)(uintptr_t)l3_as;
                gu.ws[0] = (uint64_t)(uintptr_t)w_gate->w8_scales_data();
                gu.ws[1] = (uint64_t)(uintptr_t)w_up->w8_scales_data();
                gu.tags  = (uint64_t)(uintptr_t)ws.tags->data();
                gu.M = mc; gu.N = n_ff; gu.K_sub = n_embd; gu.k_tile = ek_tile;
                gu.k_off = 0; gu.k_stride_x = n_embd; gu.kt_start = 0; gu.w_tile_stride_kt = en_k;
                gu.ldy = n_ff; gu.nmat = 2;
                std::memcpy(base + 5 * 256, &gu, sizeof(gu));
            }

            void * dn_ptrs[4] = {dn0_ptr, dn1_ptr, dn2_ptr, dn3_ptr};
            for (int sp = 0; sp < dn_splits; ++sp) {
                W8PPGemmDescHost dn{};
                dn.Y[0] = (uint64_t)(uintptr_t)dn_ptrs[sp];
                dn.X    = (uint64_t)(uintptr_t)ffn_q8;
                dn.W[0] = (uint64_t)(uintptr_t)scr2_base;
                dn.act_s = (uint64_t)(uintptr_t)l3_as;
                dn.ws[0] = (uint64_t)(uintptr_t)L.wd->w8_scales_data();
                dn.tags  = (uint64_t)(uintptr_t)ws.tags->data();
                dn.M = mc; dn.N = n_embd;
                dn.K_sub = dn_kt_cnt[sp] * dk_tile;
                dn.k_tile = dk_tile;
                dn.k_off = dn_kt_start[sp] * dk_tile;
                dn.k_stride_x = dk_pad;
                dn.kt_start = dn_kt_start[sp];
                dn.w_tile_stride_kt = dn_k;
                dn.ldy = n_embd; dn.nmat = 1;
                std::memcpy(base + (6 + sp) * 256, &dn, sizeof(dn));
            }
        }
    }
    check(xpu_memcpy(ws.desc_ring->data(), hdescs.data(), hdescs.size(), XPU_HOST_TO_DEVICE));

    const void * nullp = nullptr;
    const int mode0 = 0, mode1 = 1, mode2 = 2, mode5 = 5, mode6 = 6;
    const float zero_eps = 0.0f;
    const int do_k_perm = spec.rope_neox ? 0 : 1;

    // Analytical CDNN/SDNN wave-split estimator (CDNN ~38 us/wave, SDNN ~11.6 us/wave)
    // Balances both engines so CDNN finishes just before SDNN needs each weight (zero stall!).
    const double m_scale = (double)mc / 512.0;
    const double e_scale = (double)n_embd / 4096.0;
    const double ff_scale = (double)n_ff / 14336.0;
    const double cd_us_per_wave = (n_embd <= 2048) ? 42.0 : 48.0;
    auto calc_cd_waves = [cd_us_per_wave](int total_w, double head_us) -> int {
        int cd = (int)((head_us + (double)total_w * 11.6) * 0.92 / (cd_us_per_wave + 11.6));
        if (cd < 0) cd = 0;
        if (cd > total_w) cd = total_w;
        return cd;
    };

    const int wq_waves  = weight_waves(spec.layers[0].wq);
    const int wk_waves  = weight_waves(spec.layers[0].wk);
    const int wv_waves  = weight_waves(spec.layers[0].wv);
    const int wwo_waves = weight_waves(spec.layers[0].wwo);
    const int gu_waves  = (!spec.layers[0].attn_only) ? weight_waves(spec.layers[0].wg) : 0;
    const int wd_waves  = (!spec.layers[0].attn_only) ? weight_waves(spec.layers[0].wd) : 0;

    const double fa_win_us   = (330.0 * e_scale + 620.0 * (D == 128 ? 1.0 : 0.78) + 260.0 * e_scale) * m_scale;
    const double wo_win_us   = (270.0 * e_scale * e_scale + 260.0 * e_scale) * m_scale - 55.0;
    const double gu_win_us   = (1380.0 * e_scale * ff_scale + 260.0 * ff_scale) * m_scale;
    const double dn_win_us   = (1100.0 * e_scale * ff_scale + 260.0 * e_scale) * m_scale;

    const int wo_cd = use_cdnn ? calc_cd_waves(wwo_waves, fa_win_us) : 0;
    const int gu_cd_tot = use_cdnn ? calc_cd_waves(2 * gu_waves, wo_win_us) : 0;
    const int gu_cd = gu_cd_tot / 2;
    const int wd_cd = use_cdnn ? calc_cd_waves(wd_waves, gu_win_us) : 0;
    const int qkv_cd_tot = use_cdnn ? calc_cd_waves(wq_waves + wk_waves + wv_waves, dn_win_us) : 0;
    const int q_cd = std::min(wq_waves, qkv_cd_tot);
    const int k_cd = std::min(wk_waves, std::max(0, qkv_cd_tot - q_cd));
    const int v_cd = std::min(wv_waves, std::max(0, qkv_cd_tot - q_cd - k_cd));

    for (int l = 0; l < spec.n_layers; ++l) {
        const auto & L = spec.layers[l];
        char * dbase = (char *)ws.desc_ring->data() + (size_t)l * 10 * 256;
        void * d_q    = dbase + 0 * 256;
        void * d_kv   = dbase + 1 * 256;
        void * d_rp   = dbase + 2 * 256;
        void * d_fa   = dbase + 3 * 256;
        void * d_wo   = dbase + 4 * 256;
        void * d_gu   = dbase + 5 * 256;
        void * d_dn0  = dbase + 6 * 256;
        void * d_dn1  = dbase + 7 * 256;
        void * d_dn2  = dbase + 8 * 256;
        void * d_dn3  = dbase + 9 * 256;

        // 1. Attention Residual Add + RMSNorm + Per-Row INT8 Quant (overlaps with CDNN next-QKV!)
        {
            const void * res_in = (l == 0) ? spec.embd_f32 : ws.res_buf->data();
            const void * p1_in  = (l == 0) ? nullptr : dn0_ptr;
            const void * p2_in  = (l == 0 || dn_splits < 2) ? nullptr : dn1_ptr;
            const void * p3_in  = (l == 0 || dn_splits < 3) ? nullptr : dn2_ptr;
            void * r_out = (l == 0) ? nullptr :
                ((L.attn_only && spec.last_res_out) ? spec.last_res_out : ws.res_buf->data());
            const int attn_mode = (l > 0 && dn_splits >= 4) ? mode5 : mode1;
            native_launch(ws.k_rms, {
                native_arg(l3_xq8), native_arg(l3_as), native_arg(r_out), native_arg(nullp),
                native_arg(res_in), native_arg(p1_in), native_arg(p2_in), native_arg(p3_in), native_arg(L.attn_norm_w),
                native_arg(l3_ss), native_arg(mc), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd),
                native_arg(L.attn_eps), native_arg(attn_mode)
            }, 8);
        }

        // 2. Finish any remaining Q/K/V dequant waves on SDNN, then wait for CDNN Q/K/V!
        if (!use_cdnn || l == 0) {
            dq_launch(scr0_base, L.wq, neox_bit_flag, ek_tile, en_k);
            dq_launch(scr0_hi,   L.wk, neox_bit_flag, ek_tile, en_k);
            dq_launch(scr1_base, L.wv, 0, ek_tile, en_k);
        } else {
            if (q_cd < wq_waves) dq_launch(scr0_base, L.wq, neox_bit_flag, ek_tile, en_k, q_cd, wq_waves);
            if (k_cd < wk_waves) dq_launch(scr0_hi,   L.wk, neox_bit_flag, ek_tile, en_k, k_cd, wk_waves);
            if (v_cd < wv_waves) dq_launch(scr1_base, L.wv, 0, ek_tile, en_k, v_cd, wv_waves);
            check(xpu_wait(ws.stream_cdnn));
        }

        native_launch(ws.k_gemm, {native_arg(d_q), native_arg(mc)}, 8);
        if (kv_dim != n_embd) {
            native_launch(ws.k_gemm, {native_arg(d_kv), native_arg(mc)}, 8);
        }

        // 3. Overlap CDNN WO[0..wo_cd) with SDNN (RoPE + FlashAttn + aout quant + WO[wo_cd..))!
        if (use_cdnn) {
            check(xpu_wait()); // Previous Down + current QKV GEMM done -> scr2/scr0/scr1 free!
            if (wo_cd > 0) dq_launch_cdnn(scr2_base, L.wwo, 0, ek_tile, en_k, 0, wo_cd);
        }

        // 4. RoPE + FP16 Q/K/V layout + V_cache, then FlashAttn + aout quant
        native_launch(ws.k_rope_f16, {native_arg(d_rp)}, 8);
        if (!use_cdnn) {
            void * kc_dst = L.k_cache;
            const void * khsd_src = ws.k_hsd->data();
            native_launch(ws.k_neox2norm, {
                native_arg(kc_dst), native_arg(khsd_src),
                native_arg(spec.slot0), native_arg(spec.pos0), native_arg(mc),
                native_arg(H_kv), native_arg(D), native_arg(do_k_perm)
            }, 16);
        }
        native_launch(ws.k_fa, {native_arg(d_fa)}, 8);

        // 5. Quantize FA output -> l3_xq8
        native_launch(ws.k_rms, {
            native_arg(l3_xq8), native_arg(l3_as), native_arg(nullp), native_arg(nullp),
            native_arg(l3_y0), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
            native_arg(l3_ss), native_arg(mc), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd),
            native_arg(zero_eps), native_arg(mode0)
        }, 8);

        // 6. Finish WO dequant tail on SDNN, sync streams (WO ready & RoPE->K_hsd done),
        //    then launch CDNN (K_hsd->K_cache + Gate/Up head start) while SDNN runs WO+FFN_RMS!
        const CommonQ4Weight * w_gate = (!L.attn_only) ? (L.swap_glu ? L.wu : L.wg) : nullptr;
        const CommonQ4Weight * w_up   = (!L.attn_only) ? (L.swap_glu ? L.wg : L.wu) : nullptr;
        if (use_cdnn) {
            if (wo_cd < wwo_waves) dq_launch(scr2_base, L.wwo, 0, ek_tile, en_k, wo_cd, wwo_waves);
            check(xpu_wait(ws.stream_cdnn));
            check(xpu_wait());
            void * kc_dst = L.k_cache;
            const void * khsd_src = ws.k_hsd->data();
            native_launch_stream(ws.k_neox2norm, {
                native_arg(kc_dst), native_arg(khsd_src),
                native_arg(spec.slot0), native_arg(spec.pos0), native_arg(mc),
                native_arg(H_kv), native_arg(D), native_arg(do_k_perm)
            }, 16, ws.stream_cdnn);
            if (!L.attn_only && gu_cd > 0) {
                dq_launch_cdnn(scr0_base, w_gate, 0, ek_tile, en_k, 0, gu_cd);
                dq_launch_cdnn(scr1_base, w_up,   0, ek_tile, en_k, 0, gu_cd);
            }
        } else {
            dq_launch(scr2_base, L.wwo, 0, ek_tile, en_k);
        }

        native_launch(ws.k_gemm, {native_arg(d_wo), native_arg(mc)}, 8);

        if (L.attn_only) break;

        // 7. FFN Residual Add + RMSNorm + Quant
        {
            const void * res_in = (l == 0) ? spec.embd_f32 : ws.res_buf->data();
            void * r_out = ws.res_buf->data();
            native_launch(ws.k_rms, {
                native_arg(l3_xq8), native_arg(l3_as), native_arg(r_out), native_arg(nullp),
                native_arg(res_in), native_arg(l3_y0), native_arg(nullp), native_arg(nullp), native_arg(L.ffn_norm_w),
                native_arg(l3_ss), native_arg(mc), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd),
                native_arg(L.ffn_eps), native_arg(mode1)
            }, 8);
        }

        // 8. Finish Gate/Up dequant tail on SDNN, sync both streams, then overlap CDNN Down with SDNN GU+q_ff!
        if (use_cdnn) {
            if (gu_cd < gu_waves) {
                dq_launch(scr0_base, w_gate, 0, ek_tile, en_k, gu_cd, gu_waves);
                dq_launch(scr1_base, w_up,   0, ek_tile, en_k, gu_cd, gu_waves);
            }
            check(xpu_wait(ws.stream_cdnn));
            check(xpu_wait()); // WO done (scr2 free) AND Gate/Up done (scr0/scr1 ready)!
            if (wd_cd > 0) dq_launch_cdnn(scr2_base, L.wd, 0, dk_tile, dn_k, 0, wd_cd);
        } else {
            dq_launch(scr0_base, w_gate, 0, ek_tile, en_k);
            dq_launch(scr1_base, w_up,   0, ek_tile, en_k);
        }

        if (use_fused_gu) {
            native_launch(ws.k_gu, {native_arg(d_gu), native_arg(mc)}, 8);
            native_launch(ws.k_rms, {
                native_arg(ffn_q8), native_arg(l3_as), native_arg(nullp), native_arg(nullp),
                native_arg(gu_out0), native_arg(nullp), native_arg(nullp), native_arg(nullp), native_arg(nullp),
                native_arg(l3_ss), native_arg(mc), native_arg(n_ff), native_arg(dk_pad), native_arg(gu_ldy), native_arg(n_embd),
                native_arg(zero_eps), native_arg(mode0)
            }, 8);
        } else {
            native_launch(ws.k_gemm, {native_arg(d_gu), native_arg(mc)}, 8);
            const void * sk = ws.sig_ktbl->data();
            const void * sb = ws.sig_btbl->data();
            native_launch(ws.k_swiglu_q8, {
                native_arg(ffn_q8), native_arg(l3_as), native_arg(gu_out0), native_arg(gu_out1),
                native_arg(sk), native_arg(sb),
                native_arg(mc), native_arg(n_ff), native_arg(n_ff), native_arg(dk_pad)
            }, 8);
        }

        // 9. Finish Down dequant tail on SDNN, sync both streams, then overlap CDNN next-QKV with SDNN Down!
        if (use_cdnn) {
            if (wd_cd < wd_waves) dq_launch(scr2_base, L.wd, 0, dk_tile, dn_k, wd_cd, wd_waves);
            check(xpu_wait(ws.stream_cdnn));
            check(xpu_wait()); // GU done (scr0/scr1 free) AND Down done (scr2 ready)!
            if (l + 1 < spec.n_layers) {
                const auto & next = spec.layers[l + 1];
                if (q_cd > 0) dq_launch_cdnn(scr0_base, next.wq, neox_bit_flag, ek_tile, en_k, 0, q_cd);
                if (k_cd > 0) dq_launch_cdnn(scr0_hi,   next.wk, neox_bit_flag, ek_tile, en_k, 0, k_cd);
                if (v_cd > 0) dq_launch_cdnn(scr1_base, next.wv, 0, ek_tile, en_k, 0, v_cd);
            }
        } else {
            dq_launch(scr2_base, L.wd, 0, dk_tile, dn_k);
        }

        native_launch(ws.k_gemm, {native_arg(d_dn0), native_arg(mc)}, 8);
        if (dn_splits >= 2) native_launch(ws.k_gemm, {native_arg(d_dn1), native_arg(mc)}, 8);
        if (dn_splits >= 3) native_launch(ws.k_gemm, {native_arg(d_dn2), native_arg(mc)}, 8);
        if (dn_splits >= 4) {
            native_launch(ws.k_gemm, {native_arg(d_dn3), native_arg(mc)}, 8);
        }
    }

    // Epilogue (when last layer was NOT attn_only)
    if (!spec.layers[spec.n_layers - 1].attn_only) {
        if (spec.final_norm_w && spec.final_norm_out) {
            const void * res_in = ws.res_buf->data();
            const void * p2_in = (dn_splits >= 2) ? dn1_ptr : nullptr;
            const void * p3_in = (dn_splits >= 3) ? dn2_ptr : nullptr;
            const int epi_mode = (dn_splits >= 4) ? mode6 : mode2;
            native_launch(ws.k_rms, {
                native_arg(nullp), native_arg(nullp), native_arg(spec.last_res_out), native_arg(spec.final_norm_out),
                native_arg(res_in), native_arg(dn0_ptr), native_arg(p2_in), native_arg(p3_in), native_arg(spec.final_norm_w),
                native_arg(l3_ss), native_arg(mc), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd), native_arg(n_embd),
                native_arg(spec.final_eps), native_arg(epi_mode)
            }, 8);
        } else if (spec.last_res_out) {
            check(xdnn::add<float>(ws.vendor, (const float *)ws.res_buf->data(), (const float *)dn0_ptr, (float *)spec.last_res_out, mc * n_embd));
            if (dn_splits >= 2) check(xdnn::add<float>(ws.vendor, (const float *)spec.last_res_out, (const float *)dn1_ptr, (float *)spec.last_res_out, mc * n_embd));
            if (dn_splits >= 3) check(xdnn::add<float>(ws.vendor, (const float *)spec.last_res_out, (const float *)dn2_ptr, (float *)spec.last_res_out, mc * n_embd));
            if (dn_splits >= 4) check(xdnn::add<float>(ws.vendor, (const float *)spec.last_res_out, (const float *)dn3_ptr, (float *)spec.last_res_out, mc * n_embd));
        }
    }

    check(xpu_wait());
    if (ws.stream_cdnn) check(xpu_wait(ws.stream_cdnn));

    detail::m1_note_kv_invalidation(spec.device);
    detail::m1_note_sdnn_clobber(spec.device);
}

} // namespace kunlun
