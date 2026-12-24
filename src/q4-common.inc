// Private implementation shares the existing Program, allocation and L3 runtime.
#include "q4-common-pack.h"

bool common_q4_supported(int k, int n) { return k > 0 && k <= 16384 && n > 0 && n <= 32000; }
static std::atomic<uint64_t> common_q4_generation_counter{0};
static bool v7_wave60_enabled() {
    const char * s = std::getenv("KUNLUN_V7_WAVE60");
    return !s || std::strcmp(s, "0") != 0;
}
static bool v7_wave60_eligible(int k, int n) {
    const char * vg = std::getenv("KUNLUN_V7_GEMV");
    if (vg && std::strcmp(vg, "0") == 0) return false;
    const char *tp = std::getenv("KUNLUN_TP_W60");
    if ((!tp || std::strcmp(tp, "0") != 0) && v7_wave60_enabled() &&
        ((k == 4096 && (n == 5504 || n == 2048)) ||
         ((k == 5504 || k == 2048) && n == 4096))) return true;
    return v7_wave60_enabled() && (k == 4096 || k == 11008) && n >= 4096 && n <= 16384 && (n % 256) == 0;
}
static size_t v7_wave60_bytes(int k, int n) {
    const size_t my_tiles = (size_t)((n + 255) / 256);
    const size_t kb = (size_t)(k / 32);
    const size_t waves = (my_tiles * kb + 59) / 60;
    return waves * 8ULL * 32768ULL;
}
static bool v7_wave102_enabled() {
    const char * s = std::getenv("KUNLUN_V7_WAVE102");
    return !s || std::strcmp(s, "0") != 0;
}
static bool v7_wave102_eligible(int k, int n) {
    const char * vg = std::getenv("KUNLUN_V7_GEMV");
    if (vg && std::strcmp(vg, "0") == 0) return false;
    if (v7_wave60_eligible(k, n)) return false;
    return v7_wave102_enabled() && n <= 16384 && n >= 256 && (n % 256) == 0 && k >= 4096 && (k % 32) == 0;
}
static size_t v7_wave102_bytes(int k, int n) {
    const size_t my_tiles = (size_t)(n / 64) / 4;
    const size_t kb = (size_t)(k / 32);
    const size_t waves = (my_tiles * kb + 119) / 120;
    return waves * 8ULL * 65536ULL;
}
static bool pp_w8_enabled() {
    const char * s = std::getenv("KUNLUN_PP_W8");
    return s && *s && std::strcmp(s, "0") != 0;
}
static bool pp_w8_shape(int k, int n) {
    return (k == 4096 && (n == 4096 || n == 11008)) || (k == 11008 && n == 4096);
}
static bool pp_w8_eligible(int k, int n) {
    return pp_w8_enabled() && pp_w8_shape(k, n);
}
static int pp_w8_k_tile_for(int k) {
    return (k == 11008) ? 1856 : 2048;
}
static int pp_w8_k_pad_for(int k) {
    return (k == 11008) ? 11136 : k;
}
static bool pp_w4_enabled() {
    const char * s = std::getenv("KUNLUN_PP_W4");
    return s && *s && std::strcmp(s, "0") != 0;
}
static bool pp_w4_ffn_only() {
    const char * s = std::getenv("KUNLUN_PP_W4_FFN_ONLY");
    return s && std::strcmp(s, "1") == 0;
}
static double pp_w4_max_nmse() {
    const char * s = std::getenv("KUNLUN_PP_W4_MAX_NMSE");
    if (s && *s) return std::strtod(s, nullptr);
    return 0.02;
}
static int parse_blk_layer(const char * name) {
    if (!name) return -1;
    const char * p = std::strstr(name, "blk.");
    if (!p) return -1;
    p += 4;
    if (*p < '0' || *p > '9') return -1;
    int l = 0;
    while (*p >= '0' && *p <= '9') { l = l * 10 + (*p - '0'); ++p; }
    return (*p == '.') ? l : -1;
}
static bool is_outlier_blk_layer(int l) {
    return l == 0 || l == 1 || l == 29 || l == 30 || l == 31;
}
static bool is_gu_safe_layer(int l) {
    return l >= 2 && l <= 28;
}
static bool is_down_low_sens_layer(int l) {
    return (l >= 4 && l <= 11) || (l >= 24 && l <= 28);
}
static bool pp_w4_layer_in_range(int layer) {
    const char * s_min = std::getenv("KUNLUN_PP_W4_MIN_L");
    const char * s_max = std::getenv("KUNLUN_PP_W4_MAX_L");
    if (s_min && *s_min && layer >= 0 && layer < std::atoi(s_min)) return false;
    if (s_max && *s_max && layer >= 0 && layer > std::atoi(s_max)) return false;
    return true;
}
static char parse_proj_tag(const char * name) {
    if (!name) return 0;
    if (std::strstr(name, "attn_q"))      return 'q';
    if (std::strstr(name, "attn_k"))      return 'k';
    if (std::strstr(name, "attn_v"))      return 'v';
    if (std::strstr(name, "attn_output")) return 'o';
    if (std::strstr(name, "ffn_gate"))    return 'g';
    if (std::strstr(name, "ffn_up"))      return 'u';
    if (std::strstr(name, "ffn_down"))    return 'd';
    return 0;
}
static bool pp_w4_eligible(int k, int n, const char * name = nullptr) {
    if (!pp_w8_shape(k, n) || !pp_w4_enabled()) return false;
    const int layer = parse_blk_layer(name);
    if (!pp_w4_layer_in_range(layer)) return false;
    const char * projs = std::getenv("KUNLUN_PP_W4_PROJS");
    if (projs && *projs) {
        char tag = parse_proj_tag(name);
        return tag != 0 && std::strchr(projs, tag) != nullptr;
    }
    const char * m = std::getenv("KUNLUN_PP_W4_MODE");
    if (m && *m) {
        if (std::strcmp(m, "all") == 0)      return true;
        if (std::strcmp(m, "all_mid") == 0)  return !is_outlier_blk_layer(layer);
        if (std::strcmp(m, "attn") == 0)     return (k == 4096 && n == 4096);
        if (std::strcmp(m, "ffn") == 0)      return !(k == 4096 && n == 4096);
        if (std::strcmp(m, "gu") == 0)       return (k == 4096 && n == 11008);
        if (std::strcmp(m, "gu_mid") == 0)   return (k == 4096 && n == 11008) && (layer >= 2 && layer <= 27);
        if (std::strcmp(m, "gu_2_28") == 0)  return (k == 4096 && n == 11008) && is_gu_safe_layer(layer);
        if (std::strcmp(m, "guo_2_28") == 0) {
            char tag = parse_proj_tag(name);
            return (tag == 'g' || tag == 'u' || tag == 'o') && is_gu_safe_layer(layer);
        }
        if (std::strcmp(m, "smart") == 0) {
            char tag = parse_proj_tag(name);
            if ((tag == 'g' || tag == 'u' || tag == 'o') && is_gu_safe_layer(layer)) return true;
            if (tag == 'd' && is_down_low_sens_layer(layer)) return true;
            return false;
        }
        if (std::strcmp(m, "guvo_2_28") == 0) {
            char tag = parse_proj_tag(name);
            return (tag == 'g' || tag == 'u' || tag == 'v' || tag == 'o') && is_gu_safe_layer(layer);
        }
        if (std::strcmp(m, "gud_2_28") == 0) {
            char tag = parse_proj_tag(name);
            return (tag == 'g' || tag == 'u' || tag == 'd') && is_gu_safe_layer(layer);
        }
        if (std::strcmp(m, "down") == 0)     return (k == 11008 && n == 4096);
        if (std::strcmp(m, "down_no1") == 0) return (k == 11008 && n == 4096) && !is_outlier_blk_layer(layer);
        if (std::strcmp(m, "no_down") == 0)  return !(k == 11008 && n == 4096);
        if (std::strcmp(m, "ffn_mid") == 0 || std::strcmp(m, "ffn_all_mid") == 0) {
            if (k == 4096 && n == 4096) return false;
            return !is_outlier_blk_layer(layer);
        }
    }
    if (pp_w4_ffn_only() && k == 4096 && n == 4096) return false;
    // Default (smart): sensitivity-aware W4 with coarse-to-fine + iterative LS scale refit:
    //   - W4 on ffn_gate, ffn_up, attn_output for blk.2..28, plus ffn_down on low-sensitivity blk.4..11,24..28
    //   - W8 on attn_q/k/v, sensitive ffn_down (blk.12..23), and boundary layers (blk.0,1,29..31)
    // Saves ~1.74 GB weight HBM vs W8 while keeping PP512 >= W8 speed and PPL within +2.6% of W8.
    char tag = parse_proj_tag(name);
    if ((tag == 'g' || tag == 'u' || tag == 'o') && is_gu_safe_layer(layer)) return true;
    if (tag == 'd' && is_down_low_sens_layer(layer)) return true;
    return false;
}
static size_t pp_w8_bytes(int k, int n) {
    return (size_t)n * (size_t)pp_w8_k_pad_for(k);
}
static size_t pp_w4_bytes(int k, int n) {
    return (size_t)n * (size_t)(pp_w8_k_pad_for(k) / 2);
}
static void pp_w8_matmul_single(CommonQ4Workspace::Impl & s, int id, void * y, const CommonQ4Weight::Impl & w, const void * input, int m, InputType type);

size_t common_q4_size(int k, int n) {
    return common_q4_size(k, n, nullptr);
}
size_t common_q4_size(int k, int n, const char * tensor_name) {
    if (!common_q4_supported(k,n)) return 0;
    if (pp_w4_eligible(k, n, tensor_name)) {
        return pp_w4_bytes(k, n);
    }
    size_t base = common_q4::describe(k,n,common_q4::Layout::Micro32Bank,common_q4::ScaleOrder::KMajor).payload_bytes;
    if (v7_wave60_eligible(k, n)) {
        size_t wb = v7_wave60_bytes(k, n);
        if (wb > base) base = wb;
    } else if (v7_wave102_eligible(k, n)) {
        size_t wb = v7_wave102_bytes(k, n);
        if (wb > base) base = wb;
    }
    if (pp_w8_eligible(k, n)) {
        size_t pb = pp_w8_bytes(k, n);
        if (pb > base) base = pb;
    }
    return base;
}
static bool w8_pp_enabled() {
    const char * s = std::getenv("KUNLUN_W8_PP");
    return !s || std::strcmp(s, "0") != 0;
}
static bool w8_pt_enabled() {
    const char * s = std::getenv("KUNLUN_W8_PT");
    return !s || std::strcmp(s, "0") != 0;
}
static bool w8_needs_perrow(int k) {
    const char * s = std::getenv("KUNLUN_W8_PERROW");
    if (s && std::strcmp(s, "down") == 0) return k == 5504;
    if (s && std::strcmp(s, "none") == 0) return false;
    return true;
}
static bool w8_quant_sdnn_enabled() {
    const char * s = std::getenv("KUNLUN_W8_QUANT_SDNN");
    return !s || std::strcmp(s, "0") != 0;
}
static inline float q4_h2f(uint16_t h) {
    int exp = (h >> 10) & 31;
    uint32_t mant = h & 1023u;
    float v = (exp == 0 && mant == 0) ? 0.0f :
        std::ldexp(float(mant + (exp ? 1024u : 0u)), exp ? exp - 25 : -24);
    return (h & 0x8000u) ? -v : v;
}
static inline uint16_t q4_f2h(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int sh = 14 - exp;
        uint32_t r = (mant + (1u << (sh - 1)) - 1u + ((mant >> sh) & 1u)) >> sh;
        return (uint16_t)(sign | r);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) { r = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}
static size_t w8_scratch_target_bytes() {
    const char * s = std::getenv("KUNLUN_W8_SCRATCH_MB");
    if (s) {
        long mb = std::strtol(s, nullptr, 10);
        if (mb >= 1 && mb <= 64) return (size_t)mb * 1024 * 1024;
    }
    return 8u * 1024u * 1024u; // 8 MiB fits in L3 alongside FlashAttention (6.06 MiB)
}
static bool w8_scratch_force_hbm() {
    const char * s = std::getenv("KUNLUN_W8_SCRATCH_HBM");
    return s && std::strcmp(s, "1") == 0;
}
static bool v7_gemv_enabled() {
    const char * s = std::getenv("KUNLUN_V7_GEMV");
    return !s || std::strcmp(s, "0") != 0;
}
static bool v7_weight_eligible(int k, int n) {
    return v7_gemv_enabled() && n <= 16384 && n >= 64 && (n % 64) == 0 && k >= 32 && (k % 32) == 0;
}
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
    bool wave60_selected = false;
    bool wave102_selected = false;
    bool pp_w4_selected = false;
    uint64_t generation = 0;
    std::unique_ptr<Buffer> v7_ws_cl;
    bool v7_scales_prescaled = false;
    mutable std::unique_ptr<Buffer> legacy_layout;
    CommonQ4WeightStatistics stats{};
};
CommonQ4Weight::CommonQ4Weight(int id, int k, int n, void * storage, size_t bytes)
    : CommonQ4Weight(id, k, n, storage, bytes, nullptr) {}
CommonQ4Weight::CommonQ4Weight(int id, int k, int n, void * storage, size_t bytes, const char * tensor_name): impl_(new Impl{}) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(id >= 0 && id < 2 && common_q4_supported(k,n));
    auto a=common_q4::describe(k,n,common_q4::Layout::Micro32Bank,common_q4::ScaleOrder::KMajor);
    impl_->generation=++common_q4_generation_counter;
    impl_->wave60_selected=v7_wave60_eligible(k,n);
    impl_->wave102_selected=!impl_->wave60_selected && v7_wave102_eligible(k,n);
    impl_->pp_w4_selected=pp_w4_eligible(k, n, tensor_name);
    size_t pay = impl_->pp_w4_selected ? pp_w4_bytes(k, n) : a.payload_bytes;
    if (!impl_->pp_w4_selected) {
        if(impl_->wave60_selected)pay=std::max(pay,v7_wave60_bytes(k,n));
        else if(impl_->wave102_selected)pay=std::max(pay,v7_wave102_bytes(k,n));
        if(pp_w8_eligible(k,n))pay=std::max(pay,pp_w8_bytes(k,n));
    }
    impl_->info={1,2,1,1,k,n,a.kp,a.np,id,a.scale_offset,pay};
    if (!storage) { impl_->owned.reset(new Buffer(id,pay)); storage=impl_->owned->data(); bytes=pay; }
    require((uintptr_t)storage%256 == 0 && bytes >= pay);
    impl_->storage=storage;
}
CommonQ4Weight::~CommonQ4Weight() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(impl_->info.device); check(xpu_wait()); delete impl_;
}
CommonQ4Info CommonQ4Weight::info() const { return impl_->info; }
void * CommonQ4Weight::data() const { return impl_->storage; }
CommonQ4WeightStatistics CommonQ4Weight::statistics() const { std::lock_guard<std::recursive_mutex> lock(mutex); return impl_->stats; }
uint64_t CommonQ4Weight::generation() const { return impl_ ? impl_->generation : 0; }
bool CommonQ4Weight::v7_ready() const { return impl_ && impl_->ready && impl_->v7_ready; }
bool CommonQ4Weight::v7_super96() const { return impl_ && impl_->v7_super96; }
bool CommonQ4Weight::v7_wave102() const { return impl_ && impl_->ready && impl_->v7_wave102; }
bool CommonQ4Weight::v7_wave60() const { return impl_ && impl_->ready && impl_->v7_wave60; }
const void * CommonQ4Weight::v7_ws_cl_data() const { return (impl_ && impl_->v7_ws_cl) ? impl_->v7_ws_cl->data() : nullptr; }
const void * CommonQ4Weight::w8_scales_data() const {
    return (impl_ && impl_->ready && (impl_->v7_scales_prescaled || impl_->pp_w8_ready) && impl_->w8_scales) ? impl_->w8_scales->data() : nullptr;
}
bool CommonQ4Weight::pp_w8_ready() const { return impl_ && impl_->ready && impl_->pp_w8_ready; }
bool CommonQ4Weight::pp_w4_ready() const { return impl_ && impl_->ready && impl_->pp_w4_ready; }
const void * CommonQ4Weight::pp_weight_data() const {
    if (!impl_) return nullptr;
    return impl_->w8_data ? impl_->w8_data->data() : impl_->storage;
}
bool CommonQ4Weight::pp_w8_neox() const { return impl_ && impl_->ready && impl_->pp_w8_neox; }
int CommonQ4Weight::pp_w8_k_tile() const { return impl_ ? impl_->pp_w8_k_tile : 0; }
int CommonQ4Weight::pp_w8_k_pad() const { return impl_ ? impl_->pp_w8_k_pad : 0; }
// The fast path retains one W4 payload. Recover the original GGUF bytes
// and cache the common layout only when an older kernel needs it.
static const void * common_legacy_storage(const CommonQ4Weight::Impl & w) {
    if (!w.v7_ready) return w.storage;
    if (w.legacy_layout) return w.legacy_layout->data();

    const CommonQ4Info & a = w.info;
    const int nt = a.n / 64, kb = a.k / 32;
    std::vector<float> ws_host;
    select(a.device);
    if (w.v7_scales_prescaled && w.w8_scales) {
        ws_host.resize(a.n, 1.0f);
        check(xpu_memcpy(ws_host.data(), w.w8_scales->data(), (size_t)a.n * sizeof(float), XPU_DEVICE_TO_HOST));
        check(xpu_wait());
    }
    std::vector<unsigned char> raw((size_t)a.n * kb * 18);
    if (w.v7_wave60 || w.v7_wave102) {
        const int wblk = w.v7_wave60 ? 60 : 120;
        const size_t slot_sz = w.v7_wave60 ? 32768ULL : 65536ULL;
        const int my_tiles = (nt + 3) / 4;
        const int total_blks = my_tiles * kb;
        const int n_waves = (total_blks + wblk - 1) / wblk;
        std::vector<unsigned char> v7((size_t)n_waves * 8ULL * slot_sz);
        check(xpu_memcpy(v7.data(), w.storage, v7.size(), XPU_DEVICE_TO_HOST));
        check(xpu_wait());
        for (int cl = 0; cl < 4; ++cl) {
            for (int wv = 0; wv < n_waves; ++wv) {
                const int blk0 = wv * wblk;
                const int cnt = std::min(wblk, total_blks - blk0);
                const int n_sgrp = (cnt + 31) / 32;
                for (int port = 0; port < 2; ++port) {
                    const unsigned char * slot = v7.data() + ((size_t)wv * 8ULL + (size_t)(cl * 2 + port)) * slot_sz;
                    const unsigned char * values = slot;
                    const int8_t * scales = (const int8_t *)(slot + (size_t)cnt * 512);
                    for (int b = 0; b < cnt; ++b) {
                        const int lt = (blk0 + b) / kb;
                        const int bi = (blk0 + b) % kb;
                        const int gtile = (w.v7_wave60 && w.v7_wave60_contig_cl) ? (cl * my_tiles + lt) : (lt * 4 + cl);
                        const int g = b >> 5, bk = b & 31, half = bk >> 4, k16 = bk & 15;
                        for (int c = 0; c < 32; ++c) {
                            const int col = gtile * 64 + port * 32 + c;
                            const int bank = c & 15, hi16 = c >> 4;
                            if (col >= a.n) continue;
                            unsigned char * dst = raw.data() + ((size_t)col * kb + bi) * 18;
                            const int8_t * sb = scales + (size_t)bank * ((size_t)n_sgrp * 64) + (size_t)g * 64;
                            float df = (float)sb[half * 32 + hi16 * 16 + k16] * (ws_host[col] * (1.0f / 8.0f));
                            uint16_t dh = q4_f2h(df);
                            dst[0] = (unsigned char)(dh & 0xffu); dst[1] = (unsigned char)(dh >> 8);
                            const unsigned char * row_src = values + (size_t)bank * (cnt * 32) + b * 32;
                            int qv[32];
                            for (int p = 0; p < 16; ++p) {
                                unsigned char byte = row_src[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)];
                                qv[p * 2]     = (int)(int8_t)((byte & 15u) << 4) >> 4;
                                qv[p * 2 + 1] = (int)(int8_t)(byte & 0xf0u) >> 4;
                            }
                            for (int j = 0; j < 16; ++j) {
                                dst[2 + j] = (unsigned char)(((qv[j] + 8) & 15) | (((qv[j + 16] + 8) & 15) << 4));
                            }
                        }
                    }
                }
            }
        }
        common_q4::Pack packed(raw.data(), raw.size(), a.k, a.n, common_q4::Layout::Micro32Bank, common_q4::ScaleOrder::KMajor, false);
        w.legacy_layout.reset(new Buffer(a.device, aligned(packed.bytes.size())));
        check(xpu_memcpy(w.legacy_layout->data(), packed.bytes.data(), packed.bytes.size(), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        return w.legacy_layout->data();
    }
    const size_t weight_half = (size_t)nt * kb * 512;
    const size_t scale_half = (size_t)nt * kb * 64;
    std::vector<unsigned char> v7(2 * (weight_half + scale_half));
    check(xpu_memcpy(v7.data(), w.storage, v7.size(), XPU_DEVICE_TO_HOST));
    check(xpu_wait());
    visit_v7_chunks(nt, kb, w.v7_super96, [&](int port, size_t block, int count, const int * tiles, const int * k_blocks) {
        const auto * base = v7.data() + port * (weight_half + scale_half);
        const auto * values = base + block * 512;
        const auto * scales = base + weight_half + block * 64;
        for (int b = 0; b < count; ++b) {
            for (int c = 0; c < 32; ++c) {
                const int col = tiles[b] * 64 + port * 32 + c;
                auto * gguf = raw.data() + ((size_t)col * kb + k_blocks[b]) * 18;
                if (!ws_host.empty()) {
                    uint16_t dh = 0;
                    std::memcpy(&dh, scales + b * 64 + c * 2, 2);
                    uint16_t orig_h = q4_f2h(q4_h2f(dh) * ws_host[col]);
                    std::memcpy(gguf, &orig_h, 2);
                } else {
                    std::memcpy(gguf, scales + b * 64 + c * 2, 2);
                }
                const auto * packed = values + (c & 15) * count * 32 + b * 32 + (c >> 4) * 16;
                // V7 uses adjacent signed nibbles. GGUF pairs K and K+16
                // with a zero point of 8.
                for (int j = 0; j < 16; ++j) {
                    const int shift = (j & 1) * 4;
                    const unsigned lo = ((packed[j / 2] >> shift) & 15) ^ 8;
                    const unsigned hi = ((packed[8 + j / 2] >> shift) & 15) ^ 8;
                    gguf[2 + j] = lo | (hi << 4);
                }
            }
        }
    });

    common_q4::Pack packed(raw.data(), raw.size(), a.k, a.n,
                          common_q4::Layout::Micro32Bank, common_q4::ScaleOrder::KMajor, false);
    auto storage = std::make_unique<Buffer>(a.device, a.payload_bytes);
    check(xpu_memcpy(storage->data(), packed.bytes.data(), a.payload_bytes, XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    w.legacy_layout = std::move(storage);
    return w.legacy_layout->data();
}

void CommonQ4Weight::upload(const void * raw, size_t bytes) { upload(raw, bytes, false); }
void CommonQ4Weight::upload(const void * raw, size_t bytes, bool neox_rope_perm) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*impl_; auto a=s.info;
    require(raw && bytes == (size_t)a.n*((a.k+31)/32)*18);
    auto begin=std::chrono::steady_clock::now();
    s.generation=++common_q4_generation_counter;
    s.v7_ready = false; s.v7_super96 = false; s.v7_wave102 = false; s.v7_wave60 = false; s.v7_wave60_contig_cl = false; s.v7_ws_cl.reset(); s.v7_scales_prescaled = false;
    s.legacy_layout.reset();
    s.w8_ready = false; s.w8_on_the_fly = false;
    s.pp_w8_ready = false; s.pp_w4_ready = false; s.pp_w8_neox = false; s.pp_w8_k_tile = 0; s.pp_w8_k_pad = 0;
    s.w8_data.reset(); s.w8_scales.reset();
    if (s.pp_w4_selected) {
        const int K = a.k, N = a.n;
        const int kb = K / 32;
        const int k_tile = pp_w8_k_tile_for(K);
        const int k_pad = pp_w8_k_pad_for(K);
        const int w_k_bytes = k_tile / 2;
        const int n_k = k_pad / k_tile;
        const int N_cl = N / 4;
        const size_t total_w4 = pp_w4_bytes(K, N);
        require(total_w4 <= a.payload_bytes);
        const auto * src_raw = (const unsigned char *)raw;
        const bool do_neox = neox_rope_perm && (K == 4096) && (N == 4096);
        std::vector<int8_t> packed(total_w4, 0);
        std::vector<float> ws(N, 0.0f);
        const int n_thr = std::max(1, std::min(6, (int)std::thread::hardware_concurrency()));
        std::vector<double> thr_err(n_thr, 0.0), thr_sum2(n_thr, 0.0);
        auto run_range = [&](int ti, int r0, int r1) {
            std::vector<float> row_f(K);
            static const float kCoarseRms[7] = {2.0f, 2.6f, 3.2f, 3.8f, 4.6f, 5.6f, 6.8f};
            static const float kCoarseMax[3] = {0.55f, 0.80f, 1.00f};
            static const float kRefineMul[4] = {0.92f, 0.96f, 1.04f, 1.08f};
            double loc_err = 0.0, loc_sum2 = 0.0;
            for (int nr = r0; nr < r1; ++nr) {
                int src_nr = nr;
                if (do_neox) {
                    const int h = nr >> 7;
                    const int d = nr & 127;
                    src_nr = (h << 7) + (d < 64 ? (2 * d) : (2 * (d - 64) + 1));
                }
                float rmax = 0.0f;
                double sum2 = 0.0;
                for (int b = 0; b < kb; ++b) {
                    const auto * blk = src_raw + ((size_t)src_nr * kb + b) * 18;
                    uint16_t h16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = q4_h2f(h16);
                    for (int j = 0; j < 16; ++j) {
                        float v0 = ((int)(blk[2 + j] & 15) - 8) * d;
                        float v1 = ((int)(blk[2 + j] >> 4) - 8) * d;
                        row_f[b * 32 + j]      = v0;
                        row_f[b * 32 + 16 + j] = v1;
                        sum2 += (double)v0 * v0 + (double)v1 * v1;
                        float a0 = std::fabs(v0), a1 = std::fabs(v1);
                        if (a0 > rmax) rmax = a0;
                        if (a1 > rmax) rmax = a1;
                    }
                }
                float best_scale = 0.0f;
                double best_err = 0.0;
                if (rmax > 0.0f) {
                    const float rms = (float)std::sqrt(sum2 / (double)K);
                    auto eval_scale = [&](float sc, int step) -> float {
                        const float inv_sc = 1.0f / sc;
                        float err = 0.0f;
                        const float * rp = row_f.data();
                        for (int kk = 0; kk < K; kk += step) {
                            float v = rp[kk];
                            float q = std::floor(v * inv_sc + 0.5f);
                            if (q > 7.0f) q = 7.0f; else if (q < -8.0f) q = -8.0f;
                            float diff = q * sc - v;
                            err += diff * diff;
                        }
                        return err;
                    };
                    float cands[10];
                    int nc = 0;
                    for (int gi = 0; gi < 7; ++gi) {
                        float a_c = kCoarseRms[gi] * rms;
                        if (a_c > 0.0f && a_c < rmax) cands[nc++] = a_c / 7.5f;
                    }
                    for (int gi = 0; gi < 3; ++gi) {
                        cands[nc++] = (kCoarseMax[gi] * rmax) / 7.5f;
                    }
                    float best_err_f = 1e30f;
                    for (int ci = 0; ci < nc; ++ci) {
                        const float sc = cands[ci];
                        if (sc <= 0.0f) continue;
                        float err = eval_scale(sc, 2);
                        if (err < best_err_f) { best_err_f = err; best_scale = sc; }
                    }
                    // Full-row baseline + local refinement around the coarse winner
                    if (best_scale > 0.0f) {
                        const float base_sc = best_scale;
                        best_err_f = eval_scale(base_sc, 1);
                        for (int ri = 0; ri < 4; ++ri) {
                            const float sc = base_sc * kRefineMul[ri];
                            if (sc <= 0.0f) continue;
                            float err = eval_scale(sc, 1);
                            if (err < best_err_f) { best_err_f = err; best_scale = sc; }
                        }
                    }
                    // Iterative full-row least-squares scale refit: s* = (w . q) / (q . q)
                    for (int it = 0; it < 3 && best_scale > 0.0f; ++it) {
                        const float inv_sc = 1.0f / best_scale;
                        float num = 0.0f, den = 0.0f;
                        const float * rp = row_f.data();
                        for (int kk = 0; kk < K; ++kk) {
                            float v = rp[kk];
                            float q = std::floor(v * inv_sc + 0.5f);
                            if (q > 7.0f) q = 7.0f; else if (q < -8.0f) q = -8.0f;
                            num += v * q;
                            den += q * q;
                        }
                        if (den <= 0.0f || num <= 0.0f) break;
                        const float s_ls = num / den;
                        const float err_ls = eval_scale(s_ls, 1);
                        if (err_ls < best_err_f) {
                            const bool converged = std::fabs(s_ls - best_scale) <= 1e-4f * best_scale;
                            best_err_f = err_ls;
                            best_scale = s_ls;
                            if (converged) break;
                        } else {
                            break;
                        }
                    }
                    best_err = (double)best_err_f;
                }
                loc_err += best_err;
                loc_sum2 += sum2;
                const float scale = best_scale;
                const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                ws[nr] = scale;
                const int cl = nr / N_cl;
                const int rem_cl = nr - cl * N_cl;
                const int tile = rem_cl >> 5;
                const int tr = rem_cl & 31;
                const int port = tr >> 4;
                const int pr = tr & 15;
                for (int kt = 0; kt < n_k; ++kt) {
                    const size_t sub_idx = (size_t)tile * (size_t)n_k + (size_t)kt;
                    // Adjacent K tiles share a single DMA per port in M=1.
                    const size_t paired = (sub_idx / 2 * 8 + cl * 2 + port) * 2 + (sub_idx & 1);
                    const size_t base_off = paired * (size_t)(16 * w_k_bytes) + (size_t)pr * (size_t)w_k_bytes;
                    const int k0 = kt * k_tile;
                    const int kend = std::min(k0 + k_tile, K);
                    for (int kk = k0; kk < kend; kk += 2) {
                        int q0 = (int)std::lrintf(row_f[kk] * inv_s);
                        if (q0 > 7) q0 = 7; else if (q0 < -8) q0 = -8;
                        int q1 = 0;
                        if (kk + 1 < kend) {
                            q1 = (int)std::lrintf(row_f[kk + 1] * inv_s);
                            if (q1 > 7) q1 = 7; else if (q1 < -8) q1 = -8;
                        }
                        packed[base_off + (size_t)((kk - k0) >> 1)] = (int8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                    }
                }
            }
            thr_err[ti] = loc_err;
            thr_sum2[ti] = loc_sum2;
        };
        std::vector<std::thread> thrs;
        thrs.reserve(n_thr);
        for (int t = 0; t < n_thr; ++t) {
            int r0 = (N * t) / n_thr, r1 = (N * (t + 1)) / n_thr;
            thrs.emplace_back(run_range, t, r0, r1);
        }
        for (auto & th : thrs) th.join();
        double tot_err = 0.0, tot_sum2 = 0.0;
        for (int t = 0; t < n_thr; ++t) { tot_err += thr_err[t]; tot_sum2 += thr_sum2[t]; }
        const double mat_nmse = (tot_sum2 > 0.0) ? (tot_err / tot_sum2) : 0.0;
        if (mat_nmse <= pp_w4_max_nmse()) {
            auto mid = std::chrono::steady_clock::now();
            select(a.device);
            check(xpu_memcpy(s.storage, packed.data(), total_w4, XPU_HOST_TO_DEVICE));
            s.w8_scales.reset(new Buffer(a.device, (size_t)N * sizeof(float)));
            check(xpu_memcpy(s.w8_scales->data(), ws.data(), (size_t)N * sizeof(float), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            auto end = std::chrono::steady_clock::now();
            s.pp_w8_ready = true;
            s.pp_w4_ready = true;
            s.pp_w8_neox = do_neox;
            s.pp_w8_k_tile = k_tile;
            s.pp_w8_k_pad = k_pad;
            s.ready = true;
            ++s.stats.uploads; s.stats.upload_bytes += total_w4;
            s.stats.pack_ms += std::chrono::duration<double,std::milli>(mid-begin).count();
            s.stats.upload_ms += std::chrono::duration<double,std::milli>(end-mid).count();
            return;
        }
        // Outlier matrix (mat_nmse > threshold): fall back to W8 in a dedicated buffer
        // while keeping s.storage intact so CommonQ4Weight::data() matches GGML's buffer pointer.
        const size_t total_w8_fb = pp_w8_bytes(K, N);
        s.w8_data.reset(new Buffer(a.device, total_w8_fb));
        s.pp_w4_ready = false;
    }
    if (pp_w8_eligible(a.k, a.n)) {
        const int K = a.k, N = a.n;
        const int kb = K / 32;
        const int k_tile = pp_w8_k_tile_for(K);
        const int k_pad = pp_w8_k_pad_for(K);
        const int n_k = k_pad / k_tile;
        const int N_cl = N / 4;
        const size_t total_w8 = (size_t)N * (size_t)k_pad;
        require(s.w8_data ? (total_w8 <= s.w8_data->size()) : (total_w8 <= s.info.payload_bytes));
        const auto * src_raw = (const unsigned char *)raw;
        const bool do_neox = neox_rope_perm && (K == 4096) && (N == 4096);
        std::vector<int8_t> packed(total_w8, 0);
        std::vector<float> ws(N, 0.0f);
        auto run_range = [&](int r0, int r1) {
            std::vector<float> row_f(K);
            for (int nr = r0; nr < r1; ++nr) {
                int src_nr = nr;
                if (do_neox) {
                    const int h = nr >> 7;
                    const int d = nr & 127;
                    src_nr = (h << 7) + (d < 64 ? (2 * d) : (2 * (d - 64) + 1));
                }
                float rmax = 0.0f;
                for (int b = 0; b < kb; ++b) {
                    const auto * blk = src_raw + ((size_t)src_nr * kb + b) * 18;
                    uint16_t h16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = q4_h2f(h16);
                    for (int j = 0; j < 16; ++j) {
                        float v0 = ((int)(blk[2 + j] & 15) - 8) * d;
                        float v1 = ((int)(blk[2 + j] >> 4) - 8) * d;
                        row_f[b * 32 + j]      = v0;
                        row_f[b * 32 + 16 + j] = v1;
                        float a0 = std::fabs(v0), a1 = std::fabs(v1);
                        if (a0 > rmax) rmax = a0;
                        if (a1 > rmax) rmax = a1;
                    }
                }
                const float scale = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
                const float inv_s = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
                ws[nr] = scale;
                const int cl = nr / N_cl;
                const int rem_cl = nr - cl * N_cl;
                const int tile = rem_cl >> 5;
                const int tr = rem_cl & 31;
                const int port = tr >> 4;
                const int pr = tr & 15;
                for (int kt = 0; kt < n_k; ++kt) {
                    const size_t sub_idx = (size_t)tile * (size_t)n_k + (size_t)kt;
                    const size_t base_off = (sub_idx * 8ULL + (size_t)(cl * 2 + port)) * (size_t)(16 * k_tile) + (size_t)pr * (size_t)k_tile;
                    const int k0 = kt * k_tile;
                    const int kend = std::min(k0 + k_tile, K);
                    for (int kk = k0; kk < kend; ++kk) {
                        int q = (int)std::lrintf(row_f[kk] * inv_s);
                        if (q > 127) q = 127; else if (q < -127) q = -127;
                        packed[base_off + (size_t)(kk - k0)] = (int8_t)q;
                    }
                }
            }
        };
        const int n_thr = std::max(1, std::min(6, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> thrs;
        thrs.reserve(n_thr);
        for (int t = 0; t < n_thr; ++t) {
            int r0 = (N * t) / n_thr, r1 = (N * (t + 1)) / n_thr;
            thrs.emplace_back(run_range, r0, r1);
        }
        for (auto & th : thrs) th.join();
        auto mid = std::chrono::steady_clock::now();
        select(a.device);
        void * w8_dst = s.w8_data ? s.w8_data->data() : s.storage;
        check(xpu_memcpy(w8_dst, packed.data(), total_w8, XPU_HOST_TO_DEVICE));
        s.w8_scales.reset(new Buffer(a.device, (size_t)N * sizeof(float)));
        check(xpu_memcpy(s.w8_scales->data(), ws.data(), (size_t)N * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        auto end = std::chrono::steady_clock::now();
        s.pp_w8_ready = true;
        s.pp_w8_neox = do_neox;
        s.pp_w8_k_tile = k_tile;
        s.pp_w8_k_pad = k_pad;
        s.ready = true;
        ++s.stats.uploads; s.stats.upload_bytes += total_w8;
        s.stats.pack_ms += std::chrono::duration<double,std::milli>(mid-begin).count();
        s.stats.upload_ms += std::chrono::duration<double,std::milli>(end-mid).count();
        return;
    }
    const bool use_w8 = w8_pp_enabled() && (a.k % 32 == 0);
    if (v7_weight_eligible(a.k, a.n)) {
        const int nt = a.n / 64, kb = a.k / 32;
        const bool super96 = (a.k == 4096 && (nt % 2) == 0);
        const size_t w_half = (size_t)nt * kb * 512;
        const size_t s_half = (size_t)nt * kb * 64;
        const size_t total_v7 = 2 * w_half + 2 * s_half;
        require(total_v7 <= a.payload_bytes);
        const auto * src_raw = (const unsigned char *)raw;
        std::vector<float> ws, inv_ws;
        if (use_w8) {
            ws.assign(a.n, 0.0f);
            inv_ws.assign(a.n, 0.0f);
            for (int r = 0; r < a.n; ++r) {
                float rmax = 0.0f;
                for (int b = 0; b < kb; ++b) {
                    const auto * blk = src_raw + ((size_t)r * kb + b) * 18;
                    uint16_t h = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float ad = std::fabs(q4_h2f(h));
                    int qmax = 0;
                    for (int j = 0; j < 16; ++j) {
                        int lo = (int)(blk[2 + j] & 15) - 8;
                        int hi = (int)(blk[2 + j] >> 4) - 8;
                        int alo = lo < 0 ? -lo : lo;
                        int ahi = hi < 0 ? -hi : hi;
                        if (alo > qmax) qmax = alo;
                        if (ahi > qmax) qmax = ahi;
                    }
                    float bm = ad * (float)qmax;
                    if (bm > rmax) rmax = bm;
                }
                ws[r] = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
                inv_ws[r] = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            }
        }
        const bool use_wave60  = s.wave60_selected;
        const bool use_wave102 = s.wave102_selected;
        const size_t upload_sz = use_wave60 ? v7_wave60_bytes(a.k, a.n) : (use_wave102 ? v7_wave102_bytes(a.k, a.n) : total_v7);
        require(upload_sz <= a.payload_bytes);
        std::vector<int8_t> v7buf(upload_sz, 0);
        std::vector<float> ws_cl;
        const bool w60_contig_cl = use_wave60 && (a.n == 11008 || a.n == 5504);
        if (use_wave60) {
            std::vector<float> d_rmax(a.n, 0.0f);
            ws.assign(a.n, 0.0f);
            for (int r = 0; r < a.n; ++r) {
                float dm = 0.0f;
                for (int b = 0; b < kb; ++b) {
                    const unsigned char * blk = src_raw + ((size_t)r * kb + b) * 18;
                    float ad = std::fabs(q4_h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
                    if (ad > dm) dm = ad;
                }
                d_rmax[r] = dm;
                ws[r] = dm * (8.0f / 127.0f);
            }
            const int my_tiles = (nt + 3) / 4;
            const int total_blks = my_tiles * kb;
            const int n_waves = (total_blks + 59) / 60;
            ws_cl.assign(my_tiles * 256, 0.0f);
            for (int cl = 0; cl < 4; ++cl) {
                for (int lt = 0; lt < my_tiles; ++lt) {
                    const int gtile = w60_contig_cl ? (cl * my_tiles + lt) : (lt * 4 + cl);
                    if (gtile >= nt) continue;
                    std::memcpy(&ws_cl[(cl * my_tiles + lt) * 64], &ws[gtile * 64], 64 * sizeof(float));
                }
            }
            int8_t qv[32];
            for (int cl = 0; cl < 4; ++cl) {
                for (int wv = 0; wv < n_waves; ++wv) {
                    const int blk0 = wv * 60;
                    const int cnt = std::min(60, total_blks - blk0);
                    const int n_sgrp = (cnt + 31) / 32;
                    for (int port = 0; port < 2; ++port) {
                        int8_t * slot = v7buf.data() + ((size_t)wv * 8ULL + (size_t)(cl * 2 + port)) * 32768ULL;
                        int8_t * wdst = slot;
                        int8_t * sdst = slot + (size_t)cnt * 512;
                        for (int b = 0; b < cnt; ++b) {
                            const int lt = (blk0 + b) / kb;
                            const int bi = (blk0 + b) % kb;
                            const int gtile = w60_contig_cl ? (cl * my_tiles + lt) : (lt * 4 + cl);
                            const int g = b >> 5, bk = b & 31, half = bk >> 4, k16 = bk & 15;
                            for (int c = 0; c < 32; ++c) {
                                const int col = gtile * 64 + port * 32 + c;
                                if (col >= a.n) continue;
                                const int bank = c & 15, hi16 = c >> 4;
                                const unsigned char * blk = src_raw + ((size_t)col * kb + bi) * 18;
                                float df = q4_h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                                int si = (d_rmax[col] > 0.0f) ? (int)std::lround(df / d_rmax[col] * 127.0f) : 0;
                                if (si > 127) si = 127;
                                if (si < -127) si = -127;
                                int8_t * sb = sdst + (size_t)bank * ((size_t)n_sgrp * 64) + (size_t)g * 64;
                                sb[half * 32 + hi16 * 16 + k16] = (int8_t)si;
                                for (int j = 0; j < 16; ++j) {
                                    qv[j]      = (int8_t)((blk[2 + j] & 15) - 8);
                                    qv[j + 16] = (int8_t)((blk[2 + j] >> 4) - 8);
                                }
                                int8_t * row_dst = wdst + (size_t)bank * (cnt * 32) + b * 32;
                                for (int p = 0; p < 16; ++p) {
                                    row_dst[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)] =
                                        (int8_t)((qv[p * 2] & 15) | ((qv[p * 2 + 1] & 15) << 4));
                                }
                            }
                        }
                    }
                }
            }
        } else if (use_wave102) {
            std::vector<float> d_rmax(a.n, 0.0f);
            ws.assign(a.n, 0.0f);
            for (int r = 0; r < a.n; ++r) {
                float dm = 0.0f;
                for (int b = 0; b < kb; ++b) {
                    const unsigned char * blk = src_raw + ((size_t)r * kb + b) * 18;
                    float ad = std::fabs(q4_h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
                    if (ad > dm) dm = ad;
                }
                d_rmax[r] = dm;
                ws[r] = dm * (8.0f / 127.0f);
            }
            const int my_tiles = nt / 4;
            const int total_blks = my_tiles * kb;
            const int n_waves = (total_blks + 119) / 120;
            int8_t qv[32];
            for (int cl = 0; cl < 4; ++cl) {
                for (int wv = 0; wv < n_waves; ++wv) {
                    const int blk0 = wv * 120;
                    const int cnt = std::min(120, total_blks - blk0);
                    const int n_sgrp = (cnt + 31) / 32;
                    for (int port = 0; port < 2; ++port) {
                        int8_t * slot = v7buf.data() + ((size_t)wv * 8ULL + (size_t)(cl * 2 + port)) * 65536ULL;
                        int8_t * wdst = slot;
                        int8_t * sdst = slot + (size_t)cnt * 512;
                        for (int b = 0; b < cnt; ++b) {
                            const int lt = (blk0 + b) / kb;
                            const int bi = (blk0 + b) % kb;
                            const int gtile = lt * 4 + cl;
                            const int g = b >> 5, bk = b & 31, half = bk >> 4, k16 = bk & 15;
                            for (int c = 0; c < 32; ++c) {
                                const int col = gtile * 64 + port * 32 + c;
                                const int bank = c & 15, hi16 = c >> 4;
                                const unsigned char * blk = src_raw + ((size_t)col * kb + bi) * 18;
                                float df = q4_h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                                int si = (d_rmax[col] > 0.0f) ? (int)std::lround(df / d_rmax[col] * 127.0f) : 0;
                                if (si > 127) si = 127;
                                if (si < -127) si = -127;
                                int8_t * sb = sdst + (size_t)bank * ((size_t)n_sgrp * 64) + (size_t)g * 64;
                                sb[half * 32 + hi16 * 16 + k16] = (int8_t)si;
                                for (int j = 0; j < 16; ++j) {
                                    qv[j]      = (int8_t)((blk[2 + j] & 15) - 8);
                                    qv[j + 16] = (int8_t)((blk[2 + j] >> 4) - 8);
                                }
                                int8_t * row_dst = wdst + (size_t)bank * (cnt * 32) + b * 32;
                                for (int p = 0; p < 16; ++p) {
                                    row_dst[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)] =
                                        (int8_t)((qv[p * 2] & 15) | ((qv[p * 2 + 1] & 15) << 4));
                                }
                            }
                        }
                    }
                }
            }
        } else {
            int8_t * w_base[2] = { v7buf.data(), v7buf.data() + w_half + s_half };
            uint16_t * s_base[2] = { (uint16_t *)(v7buf.data() + w_half), (uint16_t *)(v7buf.data() + 2 * w_half + s_half) };
            auto pack_chunk = [&](int port, size_t blk_off, int cnt, const int * tiles, const int * kbs) {
                int8_t * wdst = w_base[port] + blk_off * 512;
                uint16_t * sdst = s_base[port] + blk_off * 32;
                int8_t qv[32];
                for (int b = 0; b < cnt; ++b) {
                    int gtile = tiles[b], bi = kbs[b];
                    for (int c = 0; c < 32; ++c) {
                        int col = gtile * 64 + port * 32 + c;
                        int bank = c & 15, hi16 = c >> 4;
                        const unsigned char * blk = src_raw + ((size_t)col * kb + bi) * 18;
                        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                        if (use_w8) {
                            dh = q4_f2h(q4_h2f(dh) * inv_ws[col]);
                        }
                        sdst[(size_t)b * 32 + c] = dh;
                        for (int j = 0; j < 16; ++j) {
                            qv[j]      = (int8_t)((blk[2 + j] & 15) - 8);
                            qv[j + 16] = (int8_t)((blk[2 + j] >> 4) - 8);
                        }
                        int8_t * row_dst = wdst + (size_t)bank * (cnt * 32) + b * 32;
                        for (int p = 0; p < 16; ++p) {
                            row_dst[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)] =
                                (int8_t)((qv[p * 2] & 15) | ((qv[p * 2 + 1] & 15) << 4));
                        }
                    }
                }
            };
            visit_v7_chunks(nt, kb, super96, pack_chunk);
        }
        s.stats.pack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        select(a.device); check(xpu_wait()); begin=std::chrono::steady_clock::now();
        check(xpu_memcpy(s.storage,v7buf.data(),upload_sz,XPU_HOST_TO_DEVICE));
        if (use_w8 || use_wave102 || use_wave60) {
            s.w8_scales.reset(new Buffer(a.device, aligned(ws.size() * sizeof(float))));
            check(xpu_memcpy(s.w8_scales->data(), ws.data(), ws.size() * sizeof(float), XPU_HOST_TO_DEVICE));
            if (use_wave60) {
                s.v7_ws_cl.reset(new Buffer(a.device, aligned(ws_cl.size() * sizeof(float))));
                check(xpu_memcpy(s.v7_ws_cl->data(), ws_cl.data(), ws_cl.size() * sizeof(float), XPU_HOST_TO_DEVICE));
            }
            s.v7_scales_prescaled = true;
            if (use_w8) {
                s.w8_on_the_fly = true;
                s.w8_ready = true;
            }
        }
        check(xpu_wait());
        s.stats.upload_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        ++s.stats.uploads; s.stats.upload_bytes+=upload_sz; s.ready=true;
        s.v7_ready = true; s.v7_wave60 = use_wave60; s.v7_wave60_contig_cl = w60_contig_cl;
        s.v7_wave102 = use_wave102; s.v7_super96 = (use_wave102 || use_wave60) ? false : super96;
    } else {
        common_q4::Pack packed((const unsigned char *)raw,bytes,a.k,a.n,common_q4::Layout::Micro32Bank,common_q4::ScaleOrder::KMajor,false);
        s.stats.pack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        select(a.device); check(xpu_wait()); begin=std::chrono::steady_clock::now();
        check(xpu_memcpy(s.storage,packed.bytes.data(),a.payload_bytes,XPU_HOST_TO_DEVICE)); check(xpu_wait());
        s.stats.upload_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        ++s.stats.uploads; s.stats.upload_bytes+=a.payload_bytes; s.ready=true;
        if (use_w8) {
            const int blocks = a.k / 32;
            const auto * src_raw = (const unsigned char *)raw;
            std::vector<float> ws(a.n, 0.0f);
            std::vector<int8_t> w8((size_t)a.n * a.k);
            std::vector<float> row_f(a.k);
            for (int r = 0; r < a.n; ++r) {
                float rmax = 0.0f;
                for (int b = 0; b < blocks; ++b) {
                    const auto * blk = src_raw + ((size_t)r * blocks + b) * 18;
                    unsigned h = blk[0] | ((unsigned)blk[1] << 8);
                    int exp = (h >> 10) & 31;
                    float d = (exp == 0 && (h & 1023) == 0) ? 0.0f :
                        std::ldexp(float((h & 1023) + (exp ? 1024 : 0)), exp ? exp - 25 : -24);
                    if (h & 32768) d = -d;
                    float * dst_f = row_f.data() + b * 32;
                    for (int j = 0; j < 16; ++j) {
                        int lo = (blk[2 + j] & 15) - 8;
                        int hi = (blk[2 + j] >> 4) - 8;
                        float v0 = lo * d, v1 = hi * d;
                        dst_f[j] = v0; dst_f[j + 16] = v1;
                        float a0 = v0 < 0 ? -v0 : v0, a1 = v1 < 0 ? -v1 : v1;
                        if (a0 > rmax) rmax = a0;
                        if (a1 > rmax) rmax = a1;
                    }
                }
                float sc = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
                float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
                ws[r] = sc;
                int8_t * dst_q = w8.data() + (size_t)r * a.k;
                for (int j = 0; j < a.k; ++j) {
                    float v = row_f[j] * inv;
                    int qv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    dst_q[j] = (int8_t)qv;
                }
            }
            select(a.device);
            s.w8_data.reset(new Buffer(a.device, aligned(w8.size())));
            s.w8_scales.reset(new Buffer(a.device, aligned(ws.size() * sizeof(float))));
            check(xpu_memcpy(s.w8_data->data(), w8.data(), w8.size(), XPU_HOST_TO_DEVICE));
            check(xpu_memcpy(s.w8_scales->data(), ws.data(), ws.size() * sizeof(float), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            s.w8_ready = true;
        }
    }
}

namespace {
struct CommonActivationStorage {
    std::unique_ptr<Buffer> quant, scale;
    uint64_t epoch=0;
    bool valid=false, profile=false, w8_pp=false, v7_m1=false;
    int w8_quant_mode=1;
    CommonQ4ActivationStatistics stats{};
    CommonActivationStorage() {
        const char * p=std::getenv("KUNLUN_Q4_ACT_PROFILE"); profile=p && !std::strcmp(p,"1");
    }
};
void common_invalidate(CommonActivationStorage & s) {
    if (s.valid) ++s.stats.invalidations;
    s.valid=false; require(++s.epoch!=0);
}
uint64_t common_tick(bool enabled) {
    return enabled ? std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
}
}
struct CommonQ4ActivationLease::Impl {
    std::shared_ptr<CommonActivationStorage> storage;
    uint64_t epoch=0, generation=0;
    int id=-1, k=0, m=0;
    InputType type=InputType::f32;
    const void * input=nullptr;
    size_t input_bytes=0;
    std::vector<CommonQ4ActivationChunk> chunks;
};

struct CommonQ4Workspace::Impl {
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
CommonQ4Workspace::CommonQ4Workspace(): impl_(new Impl{}) {}
static void common_q4_release_pp(CommonQ4Workspace::Impl & s);
CommonQ4Workspace::~CommonQ4Workspace() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    common_q4_complete(*this);
    common_invalidate(*impl_->activation);
    common_q4_release_pp(*impl_);
    if (impl_->id >= 0) {
        select(impl_->id); check(xpu_wait());
        for (auto & p : impl_->programs) if (p.code) check(xpu_free(p.code));
    }
    if (impl_->w8_vendor) { select(impl_->id); xdnn::destroy_context(impl_->w8_vendor); impl_->w8_vendor = nullptr; }
    delete impl_;
}
CommonQ4Quantization CommonQ4Workspace::quantization() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*impl_; return {s.last_components ? s.last_values : nullptr,s.last_components ? s.last_scales : nullptr,s.last_rows,s.last_kp,s.last_components};
}
CommonQ4Statistics CommonQ4Workspace::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*impl_; auto a=s.stats; a.hbm_workspace_bytes=0;
    for (auto * b : {s.input.get(),s.output.get(),s.activation->quant.get(),s.activation->scale.get(),s.peaks.get(),s.rest.get(),s.peak1.get(),s.slice.get(),s.ticks.get(),s.tp_peer.get(),s.tp_status.get()})
        if (b) a.hbm_workspace_bytes+=std::max<size_t>(b->size(),256);
    a.l3_workspace_bytes=s.l3 ? s.l3->bytes : 0; a.slice_bytes=s.slice ? s.slice->size() : 0; return a;
}
CommonQ4MacStatistics CommonQ4Workspace::mac_statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return impl_->mac_stats;
}
namespace {
// This shape is the M=1 attention output projection in the TP backend.
bool common_tp_wo_m1(const CommonQ4Workspace::Impl & s, const CommonQ4Info & a) {
    return s.tp_mode && s.submit_only && a.k==2048 && a.kp==2048 && a.n==4096 && a.np==4096;
}
bool common_wo_option(const char * name, bool default_value=false) {
    const char * value=std::getenv(name);
    return value ? !std::strcmp(value,"1") : default_value;
}
bool common_tp_wo_gemv_enabled() {
    return common_wo_option("GGML_KUNLUN_TP_WO_GEMV",true) &&
        common_wo_option("KUNLUN_Q4_MAC_DMA",true) &&
        common_wo_option("KUNLUN_Q4_NMAJOR",true) &&
        common_wo_option("KUNLUN_Q4_DMA_ADDR32",true);
}
bool common_tp_fast(const CommonQ4Workspace::Impl & s,const CommonQ4Info & a) {
    const char * mode=kunlun_default_on("GGML_KUNLUN_TP_FAST");
    return s.tp_mode && mode && !std::strcmp(mode,"1") && a.k==5504 && a.kp==5632 && a.n==4096 && a.np==4096;
}
bool common_row_dispatch(const CommonQ4Workspace::Impl & s,const CommonQ4Info & a) {
    if(s.submit_only && common_tp_fast(s,a))return true;
    const char * mode=kunlun_default_on("GGML_KUNLUN_ROW_DISPATCH");
    if(!s.submit_only || (!s.tp_mode && (!mode || std::strcmp(mode,"1"))) || a.k!=a.kp)return false;
    return (a.k==2048 && (a.np==256 || a.np==1024 || a.np==2816)) ||
           (a.k==4096 && (a.np==2048 || a.np==5632)) ||
           (a.k==5632 && a.np==1024) || (a.k==11008 && a.np==2048);
}
bool common_stream_shape(const CommonQ4Info & a) {
    if(a.k!=a.kp)return false;
    static const int shapes[][2]={
        {2048,256},{2048,1024},{2048,2048},{2048,2816},{2048,5632},
        {4096,256},{4096,2048},{4096,4096},{4096,5632},{4096,11008},
        {5632,1024},{5632,2048},{11008,2048},{11008,4096}
    };
    for(const auto & shape:shapes)if(a.kp==shape[0] && a.np==shape[1])return true;
    return false;
}
bool common_stream_enabled(CommonQ4Workspace::Impl & s,const CommonQ4Info & a) {
    const char * mode=std::getenv("KUNLUN_Q4_MAC_DMA");
    if(mode && !std::strcmp(mode,"0"))return false;
    if(mode && std::strcmp(mode,"1")) {
        if(!s.mac_invalid_logged)std::fprintf(stderr,"Kunlun Q4 MAC/DMA: invalid KUNLUN_Q4_MAC_DMA=%s; using stable path\n",mode);
        s.mac_invalid_logged=true;return false;
    }
    if(common_stream_shape(a) || common_row_dispatch(s,a))return true;
    ++s.mac_stats.shape_fallbacks;
    if(!s.mac_shape_logged)std::fprintf(stderr,"Kunlun Q4 MAC/DMA PD%d: unvalidated shape K=%d N=%d Kp=%d Np=%d; using stable GEMV\n",a.device,a.k,a.n,a.kp,a.np);
    s.mac_shape_logged=true;return false;
}
bool common_addr32_enabled(const CommonQ4Info & a, bool row=false) {
    const char * mode=kunlun_default_on("KUNLUN_Q4_DMA_ADDR32");
    if(!mode || std::strcmp(mode,"1"))return false;
    if(row)return true;
    if(a.k!=a.kp || a.n!=a.np)return false;
    return (a.k==4096 && (a.n==4096 || a.n==11008)) ||
           (a.k==11008 && a.n==4096) ||
           (a.k==2048 && (a.n==256 || a.n==2048 || a.n==5632)) ||
           (a.k==5632 && a.n==2048);
}
bool common_fast_sum_enabled(const CommonQ4Info & a, bool row=false) {
    const char * mode=std::getenv("KUNLUN_Q4_GEMV_SUM_FAST");
    if(mode && std::strcmp(mode,"1"))return false;
    if(row)return true;
    if(a.k!=a.kp || a.n!=a.np)return false;
    return (a.k==4096 && (a.n==4096 || a.n==11008)) || (a.k==11008 && a.n==4096) ||
           (a.k==2048 && (a.n==256 || a.n==2048 || a.n==5632)) || (a.k==5632 && a.n==2048);
}
bool common_nmajor_enabled(CommonQ4Workspace::Impl & s,const CommonQ4Info & a) {
    const char * mode=std::getenv("KUNLUN_Q4_NMAJOR");
    if(mode && !std::strcmp(mode,"0"))return false;
    if(!mode || !std::strcmp(mode,"1")) {
        if(common_tp_fast(s,a) || (common_row_dispatch(s,a) && (a.k==4096 || a.k==11008)))return true;
        if((a.kp==4096 && (a.np==4096 || a.np==11008)) || (a.kp==11008 && a.np==4096))return true;
        if(!s.nmajor_shape_logged)std::fprintf(stderr,"Kunlun Q4 N-major PD%d: unvalidated shape K=%d Np=%d; using 0.7.8 stream order\n",s.id,a.kp,a.np);
        s.nmajor_shape_logged=true;return false;
    }
    if(!s.nmajor_invalid_logged)std::fprintf(stderr,"Kunlun Q4 N-major: invalid setting; using 0.7.8 stream order\n");
    s.nmajor_invalid_logged=true;return false;
}
Kernel::Impl & common_program(CommonQ4Workspace::Impl & s, int index, const char * name, bool sd=false) {
    auto & p=s.programs[index]; load_kernel(p,name,s.id,sd); return p;
}
void common_rows(CommonQ4Workspace::Impl & s, void * dst, const void * src, int width, int rows, int src_stride, int dst_stride, int dst_rows, int bytes, bool enqueue=false) {
    auto & p=common_program(s,15,"kunlun-common-io");
    native_launch(p,{native_arg(dst),native_arg(src),native_arg(width),native_arg(rows),native_arg(src_stride),native_arg(dst_stride),native_arg(dst_rows),native_arg(bytes)},16);
    if(!enqueue)check(xpu_wait());
}
void common_quant_gemv(CommonQ4Workspace::Impl & s, const void * x, int k, int dtype, void * q, void * params) {
    uint64_t begin=common_tick(s.activation->profile);
    native_reserve(s.rest,s.id,(size_t)k*4);native_reserve(s.peaks,s.id,2048);native_reserve(s.peak1,s.id,2048);
    void * r=s.rest->data(), * p0=s.peaks->data(), * p1=s.peak1->data();
    const char *exact_mode=std::getenv("KUNLUN_Q4_QUANT_EXACT");
    const bool exact=(!exact_mode || !std::strcmp(exact_mode,"1")) && dtype==0 &&
        (k==2048 || k==4096 || k==5632 || k==11008);
    const char *pack_mode=std::getenv("KUNLUN_Q4_QUANT_PACK");
    const char *ext_mode=std::getenv("KUNLUN_Q4_QUANT_PACK_EXT");
    const bool extended=(k==5632 || k==11008) && (!ext_mode || !std::strcmp(ext_mode,"1") ||
        (k==5632 && !std::strcmp(ext_mode,"5632")) || (k==11008 && !std::strcmp(ext_mode,"11008")));
    const bool pack=exact && (k==2048 || extended) && (!pack_mode || !std::strcmp(pack_mode,"1"));
    native_launch(common_program(s,exact?34:0,exact?"kunlun-common-max-exact":"kunlun-common-max"),{native_arg(p0),native_arg(x),native_arg(k),native_arg(dtype)},16);
    native_launch(common_program(s,pack?37:(exact?35:1),pack?"kunlun-common-main-pack":(exact?"kunlun-common-main-exact":"kunlun-common-main")),{native_arg(q),native_arg(r),native_arg(p1),native_arg(x),native_arg(p0),native_arg(k),native_arg(dtype)},16);
    native_launch(common_program(s,pack?38:(exact?36:2),pack?"kunlun-common-residual-pack":(exact?"kunlun-common-residual-exact":"kunlun-common-residual")),{native_arg(q),native_arg(params),native_arg(r),native_arg(p0),native_arg(p1),native_arg(k)},16);
    if(!s.prepare_only)check(xpu_wait());
    ++s.activation->stats.quantized_chunks; s.activation->stats.quant_kernel_launches+=3;
    if (s.activation->profile) s.activation->stats.quantization_ns+=common_tick(true)-begin;
}
void common_quant_gemm(CommonQ4Workspace::Impl & s, const void * x, int m, int k, int dtype, void * q, void * scale) {
    uint64_t begin=common_tick(s.activation->profile);
    if (m >= 64) native_launch(common_program(s,7,"kunlun-common-quant-row-serial-fused"),{native_arg(q),native_arg(scale),native_arg(x),native_arg(m),native_arg(k),native_arg(dtype)},16);
    else {
        native_reserve(s.peaks,s.id,(size_t)m*((k/64+15)/16*16)*4);
        void * peaks=s.peaks->data();int mode=1;
        native_launch(common_program(s,5,"kunlun-common-quant-partial"),{native_arg(peaks),native_arg(x),native_arg(m),native_arg(k),native_arg(dtype)},16);
        native_launch(common_program(s,6,"kunlun-common-quant-row-fused"),{native_arg(q),native_arg(scale),native_arg(x),native_arg(peaks),native_arg(m),native_arg(k),native_arg(dtype),native_arg(mode)},16);
    }
    if(!s.prepare_only)check(xpu_wait());
    ++s.activation->stats.quantized_chunks; s.activation->stats.quant_kernel_launches+=m>=64 ? 1 : 2;
    if (s.activation->profile) s.activation->stats.quantization_ns+=common_tick(true)-begin;
}
bool common_gemv(CommonQ4Workspace::Impl & s, void * y, const CommonQ4Info & a, const void * w, const void * x, int dtype, const CommonQ4ActivationChunk * prepared=nullptr) {
    int k=a.kp,n=a.np,batch=1,first=0,components=2,bits=8,pipelined=1,fold=0,mode=1;
    const void * scales=(const char *)w+a.scale_offset;
    size_t partial_bytes=(size_t)n*(k/32)*4;
    if (!s.l3) { s.l3=native_l3[s.id].lock(); if (!s.l3) { s.l3=std::make_shared<NativeL3>(s.id); native_l3[s.id]=s.l3; } }
    if (partial_bytes > 16*1024*1024 || s.l3_unavailable || !s.l3->reserve(partial_bytes)) {
        s.l3_unavailable=true;s.last_components=0;
        if (prepared) return false;
        auto & p=common_program(s,16,"kunlun-common-fallback");
        std::fprintf(stderr,"Kunlun common Q4 PD%d exact CL fallback: L3 capacity/allocation K=%d N=%d\n",s.id,k,n);
        native_launch(p,{native_arg(y),native_arg(w),native_arg(scales),native_arg(x),native_arg(k),native_arg(n),native_arg(batch),native_arg(dtype)},8);
        check(xpu_wait()); ++s.stats.paths[7]; return true;
    }
    if (!prepared) { native_reserve(s.activation->quant,s.id,(size_t)4*k+1024); native_reserve(s.activation->scale,s.id,64); }
    void * q=prepared ? const_cast<void *>(prepared->values) : s.activation->quant->data();
    void * params=prepared ? const_cast<void *>(prepared->scales) : s.activation->scale->data(), * partial=s.l3->pointer;
    if (!prepared) common_quant_gemv(s,x,k,dtype,q,params);
    s.last_values=q;s.last_scales=params;float zero=0,one=1;
    const bool wo=common_tp_wo_m1(s,a);
    const bool wo_gemv=wo && common_tp_wo_gemv_enabled();
    const bool stream=wo_gemv || common_stream_enabled(s,a);
    const bool nmajor=wo_gemv || (stream && common_nmajor_enabled(s,a));
    const bool addr32=wo_gemv || (stream && common_addr32_enabled(a,common_row_dispatch(s,a)));
    int gemv_program=addr32?(nmajor?22:21):nmajor?18:stream?17:3;
    const char * gemv_name=addr32?(nmajor?"kunlun-common-gemv-addr32-nmajor":"kunlun-common-gemv-addr32-stream"):nmajor?"kunlun-common-gemv-nmajor":stream?"kunlun-common-gemv-stream":"kunlun-common-gemv";
    if(wo_gemv) {
        gemv_program=47;
        gemv_name="kunlun-tp-wo-gemv";
    }
    if(addr32 && !s.programs[gemv_program].fn)std::fprintf(stderr,"Kunlun Q4 DMA address32 PD%d: %s K=%d N=%d ABI=1 fence/order unchanged\n",s.id,gemv_name,a.k,a.n);
    if(nmajor && !s.programs[gemv_program].fn)std::fprintf(stderr,"Kunlun Q4 N-major PD%d: shape-selected, ABI=1, unchanged partial order\n",s.id);
    if(stream && !nmajor && !s.programs[gemv_program].fn)std::fprintf(stderr,"Kunlun Q4 MAC/DMA stream PD%d: ABI=1 K=%d N=%d resident_L1D<=524288; original MAC order\n",s.id,a.k,a.n);
    const bool wo_fast_sum=wo && common_wo_option("GGML_KUNLUN_TP_WO_SUM_FAST",true) &&
        common_wo_option("KUNLUN_Q4_GEMV_SUM_FAST",true);
    const bool fast_sum=wo_fast_sum || (stream && common_fast_sum_enabled(a,common_row_dispatch(s,a)));
    auto & sum=common_program(s,fast_sum?23:4,fast_sum?"kunlun-common-sum-fast":"kunlun-common-sum");
    auto finish=[&,y,partial,scales,k,n,batch,first,mode]() {
        select(s.id);check(xpu_wait());
        native_launch(sum,{native_arg(y),native_arg(partial),native_arg(scales),native_arg(k),native_arg(n),native_arg(batch),native_arg(first),native_arg(n),native_arg(mode)},16);
        if(s.post_only)s.post_pending=true;else check(xpu_wait());
    };
    native_launch(common_program(s,gemv_program,gemv_name,true),{native_arg(partial),native_arg(w),native_arg(q),native_arg(k),native_arg(n),native_arg(batch),native_arg(first),native_arg(n),native_arg(components),native_arg(bits),native_arg(zero),native_arg(zero),native_arg(one),native_arg(pipelined),native_arg(scales),native_arg(fold),native_arg(params)},8);
    if(s.submit_only)s.pending=finish;else finish();
    s.last_components=2; ++s.stats.paths[0];
    if(stream){++s.mac_stats.stream_sd_calls;s.mac_stats.resident_l1d_bytes=std::max(s.mac_stats.resident_l1d_bytes,(size_t)std::min(k/32,128)*4096);}
    else ++s.mac_stats.baseline_sd_calls;
    return true;
}
bool common_gemm_owners_enabled(CommonQ4Workspace::Impl & s,int m,int mt,int k,int n,bool tiny_eligible) {
    const char * mode=std::getenv("KUNLUN_Q4_GEMM_OWNERS");
    if(mode && !std::strcmp(mode,"0"))return false;
    if(mode && std::strcmp(mode,"1")) {
        if(!s.gemm_owners_invalid_logged)std::fprintf(stderr,"Kunlun Q4 GEMM owners: invalid setting; existing GEMM selected\n");
        s.gemm_owners_invalid_logged=true;return false;
    }
    const char * row=kunlun_default_on("GGML_KUNLUN_ROW_DISPATCH");
    const char * fast=kunlun_default_on("GGML_KUNLUN_TP_FAST");
    if(s.tp_mode && fast && !std::strcmp(fast,"1") && m==128 && mt==128 && k==5632 && n==4096)return true;
    if(s.submit_only && (s.tp_mode || (row && !std::strcmp(row,"1"))) && m==128 && mt==128 &&
       ((k==2048 && (n==256 || n==1024 || n==2816)) || (k==4096 && (n==2048 || n==5632)) ||
        (k==5632 && n==1024) || (k==11008 && n==2048)))return true;
    if(m==128 && mt==128 && ((k==4096 && (n==4096 || n==11008)) || (k==11008 && n==4096)))return true;
    if(tiny_eligible && m==128 && mt==128) {
        const char * tiny=kunlun_default_on("KUNLUN_Q4_GEMM_TINY_OWNERS");
        if(tiny && !std::strcmp(tiny,"1") &&
           ((k==2048 && (n==256 || n==2048 || n==5632)) || (k==5632 && n==2048)))return true;
    }
    if(!s.gemm_owners_shape_logged)std::fprintf(stderr,"Kunlun Q4 GEMM owners: M=%d tileM=%d Kp=%d Np=%d; existing GEMM selected\n",m,mt,k,n);
    s.gemm_owners_shape_logged=true;return false;
}
void common_gemm(CommonQ4Workspace::Impl & s, void * y, const CommonQ4Info & a, const void * w, const void * x, int m, int dtype, const CommonQ4ActivationChunk * prepared=nullptr,bool tiny_eligible=false) {
    const int k=a.kp,n=a.np;
    int path,nt,kt,parts=1;
    const char * name;
    if (m == 8) { path=1;name="kunlun-common-combined";nt=n%512?256:512;kt=n%512?128:64; }
    else if (m == 32) { path=2;name="kunlun-common-wide";nt=64;kt=256; }
    else if (m == 64) { path=k>8192?5:3;name=k>8192?"kunlun-common-combo2":"kunlun-common-rows64";nt=64;kt=128;parts=k>8192?2:1; }
    else { require(m == 128);path=k>4096?6:4;name=k>4096?"kunlun-common-combo4":"kunlun-common-rows128";nt=32;kt=128;parts=k>4096?4:1; }
    // K partitions and capacity are the same as the validated Rows/Combo schedules.
    int max_groups=((k/kt)+parts-1)/parts,mt=m <= 32 ? 32 : m;
    while (mt>32 && mt*max_groups*kt>524288) mt/=2;
    require(mt*max_groups*kt<=524288 && n%nt==0 && k%kt==0 && nt*kt<=32768);
    if (!prepared) { native_reserve(s.activation->quant,s.id,(size_t)128*k+1024);native_reserve(s.activation->scale,s.id,128*64); }
    native_reserve(s.ticks,s.id,8192);
    void * q=prepared ? const_cast<void *>(prepared->values) : s.activation->quant->data();
    void * scale=prepared ? const_cast<void *>(prepared->scales) : s.activation->scale->data(), * ticks=s.ticks->data();
    if (!prepared) common_quant_gemm(s,x,m,k,dtype,q,scale);
    s.last_values=q;s.last_scales=scale;
    void * target=y;
    if (parts>1) { native_reserve(s.slice,s.id,(size_t)parts*m*n*4); target=s.slice->data(); }
    const void * scales=(const char *)w+a.scale_offset;
    // One typed argument sequence for all SD families; ABI is validated at entry.
    const bool owners=common_gemm_owners_enabled(s,m,mt,k,n,tiny_eligible);
    const int program=owners?(parts==4?20:19):8+path-1;
    if(owners) {
        name=parts==4?"kunlun-common-combo4-owners":"kunlun-common-rows128-owners";
        if(!s.programs[program].fn)std::fprintf(stderr,"Kunlun Q4 GEMM owners PD%d: %s, M128, original FP32 order\n",s.id,name);
    }
    if(parts>1)common_program(s,14,"kunlun-common-join-slices");
    auto finish=[&,y,target,scale,m,n,parts,ticks]() {
        select(s.id);check(xpu_wait());
        if(parts>1) {
            native_launch(s.programs[14],{native_arg(y),native_arg(target),native_arg(scale),native_arg(m),native_arg(n),native_arg(parts),native_arg(ticks)},16);
            if(s.post_only)s.post_pending=true;else check(xpu_wait());
        }
    };
    native_launch(common_program(s,program,name,true),{native_arg(target),native_arg(q),native_arg(w),native_arg(scales),native_arg(scale),native_arg(m),native_arg(n),native_arg(k),native_arg(nt),native_arg(kt),native_arg(ticks)},8);
    if(s.submit_only)s.pending=finish;else finish();
    ++s.stats.paths[path];
}
}

namespace {
void ensure_w8_vendor(CommonQ4Workspace::Impl & s, int id) {
    select(id);
    if (!s.w8_vendor) {
        s.w8_vendor = xdnn::create_context();
        require(s.w8_vendor);
        s.w8_vendor->set_ncluster(4);
    }
    if (!s.w8_d127) {
        s.w8_d127.reset(new Buffer(id, 256));
        float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 127.0f;
        check(xpu_memcpy(s.w8_d127->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }
    if (!s.w8_d1) {
        s.w8_d1.reset(new Buffer(id, 256));
        float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 1.0f;
        check(xpu_memcpy(s.w8_d1->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }
    if (!s.w8_i32) {
        s.w8_i32.reset(new Buffer(id, 17408));
        std::vector<int8_t> eye(17408, 0);
        for (int i = 0; i < 32; ++i) eye[i * 32 + i] = 1;
        for (int bk = 0; bk < 32; ++bk)
            for (int r = 0; r < 16; ++r)
                eye[1024 + bk * 512 + r * 32 + bk] = 1;
        check(xpu_memcpy(s.w8_i32->data(), eye.data(), eye.size(), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }
}
void * acquire_w8_scratch(CommonQ4Workspace::Impl & s, int id, size_t min_bytes, size_t & out_bytes) {
    size_t target = std::max(w8_scratch_target_bytes(), aligned(min_bytes));
    if (!w8_scratch_force_hbm() && !s.l3_unavailable && target <= 12u * 1024u * 1024u) {
        if (!s.l3) {
            s.l3 = native_l3[id].lock();
            if (!s.l3) { s.l3 = std::make_shared<NativeL3>(id); native_l3[id] = s.l3; }
        }
        if (s.l3->reserve(target)) {
            out_bytes = s.l3->bytes;
            return s.l3->pointer;
        }
        s.l3_unavailable = true;
    }
    native_reserve(s.w8_hbm_scratch, id, aligned(target));
    out_bytes = s.w8_hbm_scratch->size();
    return s.w8_hbm_scratch->data();
}
int launch_w8_quant(CommonQ4Workspace::Impl & s, int id, void * q, void * sc_rmax, const void * input, int m, int k, bool per_row) {
    if (per_row && w8_quant_sdnn_enabled() && k <= 12288 && (k % 32) == 0) {
        m1_note_sdnn_clobber(id);
        native_launch(common_program(s, 62, "kunlun-quant-perrow-sdnn", true),
            {native_arg(q), native_arg(sc_rmax), native_arg(input), native_arg(m), native_arg(k)}, 8);
        return 2;
    }
    ensure_w8_vendor(s, id);
    int total = m * k;
    void * d1 = s.w8_d1->data();
    native_reserve(s.w8_q16, id, aligned((size_t)total * 2));
    void * q16 = s.w8_q16->data();
    void * q_hi = q;
    void * q_lo = (char *)q + total;
    if (per_row) {
        native_reserve(s.w8_abs, id, aligned((size_t)total * 4));
        native_reserve(s.w8_norm, id, aligned((size_t)total * 4));
        native_reserve(s.w8_inv, id, aligned((size_t)m * 4 + 64));
        void * x_abs = s.w8_abs->data();
        void * x_norm = s.w8_norm->data();
        void * inv = s.w8_inv->data();
        check(xdnn::abs<float>(s.w8_vendor, (const float *)input, (float *)x_abs, total));
        check(xdnn::reduce_max<float>(s.w8_vendor, (const float *)x_abs, (float *)sc_rmax, {m, k}, {1}));
        check(xdnn::scale<float>(s.w8_vendor, (const float *)sc_rmax, (float *)sc_rmax, m, false, 1.0f, 1e-12f));
        check(xdnn::reciprocal<float>(s.w8_vendor, (const float *)sc_rmax, (float *)inv, m));
        check(xdnn::broadcast_mul<float>(s.w8_vendor, (const float *)input, (const float *)inv, (float *)x_norm, {m, k}, {m, 1}));
        check(xdnn::quantization<float, short>(s.w8_vendor, (const float *)x_norm, (short *)q16, total, (const float *)d1));
    } else {
        check(xdnn::findmax<float>(s.w8_vendor, (const float *)input, (float *)sc_rmax, total));
        check(xdnn::quantization<float, short>(s.w8_vendor, (const float *)input, (short *)q16, total, (const float *)sc_rmax));
    }
    native_launch(common_program(s, 54, "kunlun-split-i16-to-2xi8"),
        {native_arg(q_hi), native_arg(q_lo), native_arg(sc_rmax), native_arg(q16), native_arg(d1), native_arg(total)}, 16);
    return per_row ? 1 : 0;
}
bool common_execute(CommonQ4Workspace::Impl & s, int id, void * y, const CommonQ4Info & a, const CommonQ4Weight::Impl & w,
                    const void * input, int m, InputType type, const CommonQ4ActivationLease::Impl * prepared=nullptr) {
    if (m == 1 && w.v7_ready && !w.v7_wave60 && type == InputType::f32 &&
        (!prepared || (prepared->storage && prepared->storage->v7_m1))) {
        select(id);
        void * aq = nullptr, * as = nullptr;
        int k_val = a.k, n_val = a.n, one = 1;
        if (prepared) {
            aq = const_cast<void *>(prepared->chunks[0].values);
            as = const_cast<void *>(prepared->chunks[0].scales);
        } else {
            native_reserve(s.activation->quant, id, aligned((size_t)a.k + 256));
            native_reserve(s.activation->scale, id, aligned((size_t)(a.k / 32) * 4 + 256));
            aq = s.activation->quant->data();
            as = s.activation->scale->data();
            native_launch(common_program(s, 57, "kunlun-m1-quant-q8"),
                {native_arg(aq), native_arg(as), native_arg(input), native_arg(k_val)}, 16);
        }
        void * z = nullptr; const void * W0 = w.storage;
        const void * ws0 = (w.v7_scales_prescaled && w.w8_scales) ? w.w8_scales->data() : nullptr;
        if (w.v7_wave102) {
            ensure_w8_vendor(s, id);
            const void * eye = s.w8_i32->data();
            native_launch(common_program(s, 64, "kunlun-q4-q8-gemv-wave102", true),
                {native_arg(y), native_arg(z), native_arg(z), native_arg(W0), native_arg(z), native_arg(z),
                 native_arg(aq), native_arg(as), native_arg(ws0), native_arg(z), native_arg(z), native_arg(eye),
                 native_arg(n_val), native_arg(k_val), native_arg(one)}, 8);
        } else if (w.v7_super96) {
            native_launch(common_program(s, 58, "kunlun-q4-q8-gemv-super96", true),
                {native_arg(y), native_arg(z), native_arg(z), native_arg(W0), native_arg(z), native_arg(z),
                 native_arg(aq), native_arg(as), native_arg(ws0), native_arg(z), native_arg(z),
                 native_arg(one), native_arg(n_val)}, 8);
        } else {
            native_launch(common_program(s, 59, "kunlun-q4-q8-gemv-gen", true),
                {native_arg(y), native_arg(z), native_arg(z), native_arg(W0), native_arg(z), native_arg(z),
                 native_arg(aq), native_arg(as), native_arg(ws0), native_arg(z), native_arg(z),
                 native_arg(one), native_arg(n_val), native_arg(k_val)}, 8);
        }
        if (s.submit_only) {
            s.pending = [&s, id]() {
                if (s.post_only) { s.post_pending = true; return; }
                select(id); check(xpu_wait());
            };
        } else {
            check(xpu_wait());
        }
        s.last_values = aq; s.last_scales = as;
        s.last_rows = 1; s.last_kp = a.k; s.last_components = 1;
        ++s.stats.calls; ++matmuls[id];
        return true;
    }
    if (w8_pp_enabled() && (m >= 2 || w.v7_wave60) && type == InputType::f32 && w.w8_ready &&
        (!prepared || (prepared->storage && prepared->storage->w8_pp))) {
        select(id);
        ensure_w8_vendor(s, id);
        void * q = nullptr;
        void * sc = nullptr;
        bool use_pt = w8_pt_enabled() && ((m * a.k) % 4 == 0);
        int quant_mode = w8_needs_perrow(a.k) ? 1 : 0;
        if (prepared) {
            q = const_cast<void *>(prepared->chunks[0].values);
            sc = const_cast<void *>(prepared->chunks[0].scales);
            quant_mode = prepared->storage->w8_quant_mode;
        } else {
            size_t qbytes = aligned((size_t)2 * m * a.k);
            native_reserve(s.activation->quant, id, qbytes);
            native_reserve(s.activation->scale, id, aligned((size_t)2 * m * 4 + 64));
            q = s.activation->quant->data();
            sc = s.activation->scale->data();
            if (use_pt) {
                quant_mode = launch_w8_quant(s, id, q, sc, input, m, a.k, quant_mode != 0);
            } else {
                native_launch(common_program(s, 52, "kunlun-quant-2pass-i8"),
                    {native_arg(q), native_arg(sc), native_arg(input), native_arg(m), native_arg(a.k)}, 16);
                quant_mode = 1;
            }
        }
        int ldy = s.tp_padded_output ? a.np : a.n;
        const float * d127 = (const float *)s.w8_d127->data();
        const void * ws = w.w8_scales->data();
        const int fc_m = 2 * m;
        m1_note_sdnn_clobber(s.id);
        if (w.w8_on_the_fly) {
            const int nt = a.n / 64, kb = a.k / 32;
            const int min_tiles = (w.v7_wave60 || w.v7_wave102) ? 4 : (w.v7_super96 ? 2 : 1);
            const bool full_contig_dq = w.v7_wave60 && w.v7_wave60_contig_cl;
            const size_t min_bytes = full_contig_dq ? ((size_t)a.n * a.k) : ((size_t)min_tiles * 64 * a.k);
            size_t scratch_bytes = 0;
            void * w8_buf = acquire_w8_scratch(s, id, min_bytes, scratch_bytes);
            int max_tiles = full_contig_dq ? std::min(nt, 64) : (int)(scratch_bytes / ((size_t)64 * a.k));
            if (!full_contig_dq) {
                if (w.v7_wave60 || w.v7_wave102) max_tiles &= ~3;
                else if (w.v7_super96) max_tiles &= ~1;
                if (max_tiles < min_tiles) max_tiles = min_tiles;
                if (max_tiles > nt) max_tiles = nt;
            }
            const int max_n_chunk = max_tiles * 64;
            native_reserve(s.w8_tmp, id, aligned((size_t)fc_m * max_n_chunk * 4));
            void * tmp = s.w8_tmp->data();
            const void * w_v7 = w.storage;
            const void * eye = s.w8_i32->data();
            int pack_nk = ((w.v7_wave60 ? ((nt + 3) & ~3) : nt) << 16) | (kb << 1) | ((w.v7_wave60 ? w.v7_wave60_contig_cl : w.v7_super96) ? 1 : 0);
            if (full_contig_dq) {
                int pack_all = nt; // tile0=0, n_tiles=nt -> all 4 clusters run 100% in parallel!
                native_launch(common_program(s, 66, "kunlun-v7-wave60-dequant-w8", true),
                    {native_arg(w8_buf), native_arg(w_v7), native_arg(eye),
                     native_arg(pack_nk), native_arg(pack_all)}, 8);
            }
            for (int t0 = 0; t0 < nt; t0 += max_tiles) {
                int n_t = std::min(max_tiles, nt - t0);
                int n_chunk = n_t * 64;
                int n_off = t0 * 64;
                int pack_t = (t0 << 16) | n_t;
                const void * w8_chunk = full_contig_dq ? (const char *)w8_buf + (size_t)n_off * a.k : w8_buf;
                if (!full_contig_dq) {
                    native_launch(w.v7_wave60  ? common_program(s, 66, "kunlun-v7-wave60-dequant-w8", true)
                                : w.v7_wave102 ? common_program(s, 65, "kunlun-v7-wave102-dequant-w8", true)
                                               : common_program(s, 60, "kunlun-v7-dequant-w8", true),
                        {native_arg(w8_buf), native_arg(w_v7), native_arg(eye),
                         native_arg(pack_nk), native_arg(pack_t)}, 8);
                }
                check(xdnn::fc<int8_t, int8_t, float, int8_t>(
                    s.w8_vendor, (const int8_t *)q, (const int8_t *)w8_chunk, (float *)tmp,
                    fc_m, n_chunk, a.k, false, true, d127, d127, nullptr));
                if (n_chunk <= 4096 && (n_chunk % 16) == 0 && !(n_off + n_chunk == a.n && ldy > a.n)) {
                    native_launch(common_program(s, 63, "kunlun-combine-2pass-sdnn", true),
                        {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws),
                         native_arg(m), native_arg(n_chunk), native_arg(n_off),
                         native_arg(ldy), native_arg(quant_mode)}, 8);
                } else {
                    native_launch(common_program(s, 61, "kunlun-combine-2pass-pt-tile"),
                        {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws),
                         native_arg(m), native_arg(n_chunk), native_arg(n_off), native_arg(a.n),
                         native_arg(ldy), native_arg(quant_mode)}, 16);
                }
            }
        } else {
            native_reserve(s.w8_tmp, id, aligned((size_t)fc_m * a.n * 4));
            void * tmp = s.w8_tmp->data();
            check(xdnn::fc<int8_t, int8_t, float, int8_t>(
                s.w8_vendor, (const int8_t *)q, (const int8_t *)w.w8_data->data(), (float *)tmp,
                fc_m, a.n, a.k, false, true, d127, d127, nullptr));
            if (use_pt) {
                int z0 = 0;
                native_launch(common_program(s, 61, "kunlun-combine-2pass-pt-tile"),
                    {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws),
                     native_arg(m), native_arg(a.n), native_arg(z0), native_arg(a.n),
                     native_arg(ldy), native_arg(quant_mode)}, 16);
            } else {
                native_launch(common_program(s, 53, "kunlun-combine-2pass"),
                    {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws),
                     native_arg(m), native_arg(a.n), native_arg(ldy)}, 16);
            }
        }
        if (s.submit_only) {
            s.pending = [&s, id]() {
                if (s.post_only) { s.post_pending = true; return; }
                select(id); check(xpu_wait());
            };
        } else {
            check(xpu_wait());
        }
        s.last_values = q; s.last_scales = sc;
        s.last_rows = m; s.last_kp = a.k; s.last_components = 2;
        ++s.stats.calls; ++matmuls[id];
        return true;
    }
    if (prepared && (prepared->storage->v7_m1 || prepared->storage->w8_pp)) return false;
    const void * legacy_weights = common_legacy_storage(w);
    int bytes=type==InputType::f16?2:4,dtype=bytes==2;
    size_t chunk_index=0;
    for (int first=0;first<m;) {
        int rows=std::min(128,m-first),padded=m==1?1:rows<=8?8:rows<=32?32:rows<=64?64:128;
        const void * x=(const char *)input+(size_t)first*a.k*bytes;
        void * out=(float *)y+(size_t)first*a.n;
        if (!prepared && (a.k!=a.kp || rows!=padded || (uintptr_t)x%64)) {
            native_reserve(s.input,id,(size_t)padded*a.kp*bytes);
            common_rows(s,s.input->data(),x,a.k,rows,a.k,a.kp,padded,bytes); x=s.input->data();
        }
        bool crop=!s.tp_padded_output && (a.n!=a.np || rows!=padded || (uintptr_t)out%64);
        if (crop) { native_reserve(s.output,id,(size_t)padded*a.np*4); out=s.output->data(); }
        const auto * chunk=prepared ? &prepared->chunks[chunk_index++] : nullptr;
        if (m == 1) { if (!common_gemv(s,out,a,legacy_weights,x,dtype,chunk)) return false; }
        else common_gemm(s,out,a,legacy_weights,x,padded,dtype,chunk,m==128 && rows==128 && a.k==a.kp && a.n==a.np);
        if(crop && s.submit_only) {
            auto finish=s.pending;
            s.pending=[&,finish,y,first,a,out,rows]() {
                finish();
                auto crop=[&,y,first,a,out,rows]() { common_rows(s,(float *)y+(size_t)first*a.n,out,a.n,rows,a.np,a.n,rows,4,s.crop_only);if(s.crop_only)s.crop_running=true; };
                if(s.post_only)s.crop_pending=crop;else crop();
            };
        } else if(crop)common_rows(s,(float *)y+(size_t)first*a.n,out,a.n,rows,a.np,a.n,rows,4);
        s.last_rows=rows;s.last_kp=a.kp;if(m!=1)s.last_components=1;
        first+=rows;++s.stats.chunks;
    }
    if(!s.submit_only)check(xpu_wait());
    ++s.stats.calls;++matmuls[id];return true;
}
}
void common_q4_matmul(CommonQ4Workspace & workspace, int id, void * y, const CommonQ4Weight & weight, const void * input, int m, InputType type) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & w=*weight.impl_; auto a=w.info;auto & s=*workspace.impl_;
    require(!s.pending && !s.preparing && !s.post_pending && !s.crop_pending && !s.crop_running);
    require(w.ready && id == a.device && common_q4_supported(a.k,a.n));
    auto expected=common_q4::describe(a.k,a.n,common_q4::Layout::Micro32Bank,common_q4::ScaleOrder::KMajor);
    require(a.abi_version==1 && a.quant_type==2 && a.layout==1 && a.scale_order==1 && a.kp==expected.kp && a.np==expected.np && a.scale_offset==expected.scale_offset && (w.pp_w8_ready ? (a.payload_bytes>=pp_w4_bytes(a.k,a.n)) : (a.payload_bytes>=expected.payload_bytes)));
    require(m>0 && (size_t)m*a.k<=INT_MAX/4 && (size_t)m*a.n<=INT_MAX/4 && input && y && (type==InputType::f32 || type==InputType::f16));
    int bytes=type==InputType::f16?2:4;
    uintptr_t yp=(uintptr_t)y,xp=(uintptr_t)input,wp=(uintptr_t)w.storage;
    size_t ys=(size_t)m*a.n*4,xs=(size_t)m*a.k*bytes,ws=a.payload_bytes;
    require(yp%4==0 && xp%bytes==0 && wp%256==0 && yp+ys>=yp && xp+xs>=xp && wp+ws>=wp);
    require((yp+ys<=xp || xp+xs<=yp) && (yp+ys<=wp || wp+ws<=yp) && (xp+xs<=wp || wp+ws<=xp));
    require(s.id == -1 || s.id == id);s.id=id;select(id);
    common_invalidate(*s.activation);s.last_components=0;
    if (w.pp_w8_ready) {
        pp_w8_matmul_single(s, id, y, w, input, m, type);
        ++s.stats.calls; ++matmuls[id];
        return;
    }
    require(common_execute(s,id,y,a,w,input,m,type));
}

#include "q4-activation.inc"

#include "q4-pair.inc"

bool common_q4_submit_shared(CommonQ4Workspace & work,int id,void * y,const CommonQ4Weight & weight,
                             const CommonQ4ActivationLease & lease,uint64_t generation) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*work.impl_;auto a=weight.info();
    if(s.pending || s.preparing || s.post_pending || s.crop_pending || s.crop_running || lease.chunks()!=1 || (a.k!=a.kp && !(s.tp_mode && a.k==5504 && a.kp==5632 && a.n==4096)))return false;
    auto c=lease.chunk(0);
    if(c.rows!=c.padded_rows || (c.rows!=1 && c.rows!=8 && c.rows!=32 && c.rows!=64 && c.rows!=128 && !(w8_pp_enabled() && c.rows>=2)))return false;
    s.submit_only=true;
    bool ok=common_q4_matmul_shared(work,id,y,weight,lease,generation);
    s.submit_only=false;
    require(!ok || bool(s.pending));return ok;
}
void common_q4_complete(CommonQ4Workspace & work) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*work.impl_;
    if(s.preparing) { select(s.id);check(xpu_wait());s.preparing=false; }
    if(s.post_pending) { select(s.id);check(xpu_wait());s.post_pending=false; }
    if(s.crop_running) { select(s.id);check(xpu_wait());s.crop_running=false; }
    if(s.crop_pending) { select(s.id);auto crop=s.crop_pending;s.crop_pending={};crop(); }
    if(s.pending) { s.pending();s.pending={}; }
}

bool common_q4_prepare_submit(CommonQ4Workspace & work,int id,const void * input,int k,int m,
                              uint64_t generation,CommonQ4ActivationLease & lease) {
    std::lock_guard<std::recursive_mutex> lock(mutex);auto & s=*work.impl_;
    if(s.pending || s.preparing || s.post_pending || s.crop_pending || s.crop_running || s.activation->profile ||
       (m!=1 && m!=8 && m!=32 && m!=64 && m!=128 && !(w8_pp_enabled() && m>=2)) || !common_q4_supported(k,1) || (k%256 && !(w8_pp_enabled() && m>=2 && k%32==0)) ||
       (uintptr_t)input%64)return false;
    s.prepare_only=true;bool ok=common_q4_prepare(work,id,input,k,m,InputType::f32,generation,lease);s.prepare_only=false;
    s.preparing=ok;return ok;
}
void common_q4_prepare_complete(CommonQ4Workspace & work) {
    std::lock_guard<std::recursive_mutex> lock(mutex);auto & s=*work.impl_;
    if(s.preparing) { select(s.id);check(xpu_wait());s.preparing=false; }
}
void common_q4_finish_submit(CommonQ4Workspace & work) {
    std::lock_guard<std::recursive_mutex> lock(mutex);auto & s=*work.impl_;
    require(!s.preparing && !s.post_pending && !s.crop_pending && !s.crop_running);
    if(!s.pending)return;
    s.post_only=true;s.pending();s.pending={};s.post_only=false;
}

void common_q4_crop_submit(CommonQ4Workspace & work) {
    std::lock_guard<std::recursive_mutex> lock(mutex);auto & s=*work.impl_;
    require(!s.pending && !s.preparing && !s.crop_running);
    if(s.post_pending) { select(s.id);check(xpu_wait());s.post_pending=false; }
    if(s.crop_pending) {
        select(s.id);auto crop=s.crop_pending;s.crop_pending={};s.crop_only=true;crop();s.crop_only=false;
    }
}

bool common_q4_tp_submit(CommonQ4Workspace & work,int id,void * y,const CommonQ4Weight & weight,
                         const CommonQ4ActivationLease & lease,uint64_t generation) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*work.impl_;auto a=weight.info();
    const char * attn=kunlun_default_on("GGML_KUNLUN_TP_ATTENTION");
    bool attention=attn && !std::strcmp(attn,"1") && ((a.k==4096 && a.n==2048) || (a.k==2048 && a.n==4096));
    if (!attention && !((a.k==4096 && a.n==5504) || (a.k==5504 && a.n==4096))) return false;
    s.tp_mode=true;bool ok=common_q4_submit_shared(work,id,y,weight,lease,generation);s.tp_mode=false;return ok;
}

bool common_q4_tp_submit_padded(CommonQ4Workspace & work,int id,void * y,const CommonQ4Weight & weight,
        const CommonQ4ActivationLease & lease,uint64_t generation) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto & s=*work.impl_;
    const auto a=weight.info();
    const auto chunk=lease.chunk(0);
    if (a.k!=4096 || a.n!=5504 || a.np!=5632 || !y || (uintptr_t)y%64 ||
        lease.chunks()!=1 || (chunk.rows!=1 && chunk.rows!=128 && !(w8_pp_enabled() && chunk.rows>=2))) return false;
    s.tp_padded_output=true;
    const bool ok=common_q4_tp_submit(work,id,y,weight,lease,generation);
    s.tp_padded_output=false;
    return ok;
}

#include "q4-tp.inc"

#include "q4-tp-pair.inc"
