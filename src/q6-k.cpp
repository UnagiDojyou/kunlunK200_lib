#include "q4-internal.h"
#include "k200-internal.h"

namespace kunlun {

// Dedicated Q6_K implementation. Q4 kernels, ABI and activation leases are unchanged.
namespace detail __attribute__((visibility("hidden"))) {
bool q6_overlap(const void *a, size_t as, const void *b, size_t bs) {
    auto aa=(uintptr_t)a, bb=(uintptr_t)b;
    require(aa<=UINTPTR_MAX-as && bb<=UINTPTR_MAX-bs);
    return aa<bb+bs && bb<aa+as;
}
std::vector<unsigned char> q6_pack(const void *raw, size_t bytes, const Q6KInfo &a) {
    require(raw && bytes==(size_t)a.n*(a.k/256)*210);
    std::vector<unsigned char> pack(a.payload_bytes,0);
    const int groups=a.k/16;
    for (int row=0;row<a.n;++row) {
        for (int block=0;block<a.k/256;++block) {
            auto *b=(const unsigned char*)raw+((size_t)row*(a.k/256)+block)*210;
            unsigned h=b[208]|b[209]<<8;
            int exponent=(h>>10)&31;
            require(exponent!=31);
            float d=std::ldexp(float((h&1023)+(exponent?1024:0)),exponent?exponent-25:-24);
            if(h&32768)d=-d;
            for (int subgroup=0;subgroup<16;++subgroup) {
                int g=block*16+subgroup;
                // A product of an FP16 value and signed INT8 is exact in FP32.
                float scale=d*(int8_t)b[192+subgroup];
                size_t ix=((size_t)(row/32)*groups+g)*32+row%32;
                std::memcpy(pack.data()+a.scale_offset+ix*4,&scale,4);
                for (int j=0;j<16;++j) {
                    int p=subgroup*16+j, half=p/128, l=p%32, lane=p%128/32;
                    int lo=half*64+l+(lane%2)*32;
                    int q=((lane<2?b[lo]&15:b[lo]>>4)|(((b[128+half*32+l]>>(lane*2))&3)<<4))-32;
                    pack[((size_t)(row/32)*groups+g)*512+j*32+row%32]=(unsigned char)(int8_t)q;
                }
            }
        }
    }
    return pack;
}
}
bool q6_k_supported(int k, int n) {
    return k>=256 && k<=4096 && k%256==0 && n>=32 && n<=32000 && n%32==0;
}
size_t q6_k_size(int k, int n) {
    return q6_k_supported(k,n)?aligned((size_t)k*n)+(size_t)(k/16)*n*4:0;
}

const void * q6_ensure_w8_sdnn_full(const Q6KWeight::Impl & w) {
    if (w.w8_sdnn_full_ready && w.w8_sdnn_full) return w.w8_sdnn_full->data();
    if (!w.w8_ready || !w.w8_data || w.info.k != 4096 || w.info.n < 256 || (w.info.n % 64) != 0) return nullptr;
    const int id = w.info.device, n = w.info.n, k = w.info.k;
    const int nt = n / 64;
    const int max_lt = (nt + 3) / 4;
    std::vector<int8_t> w8((size_t)n * k);
    select(id);
    check(xpu_memcpy(w8.data(), w.w8_data->data(), w8.size(), XPU_DEVICE_TO_HOST));
    check(xpu_wait());
    std::vector<int8_t> pack((size_t)max_lt * 2ULL * 8ULL * 65536ULL, 0);
    for (int t = 0; t < nt; ++t) {
        const int cl = t & 3, ltile = t >> 2;
        for (int ch = 0; ch < 2; ++ch) {
            const size_t wave = (size_t)ltile * 2 + ch;
            for (int h = 0; h < 2; ++h) {
                int8_t * dst_ch = pack.data() + (wave * 8ULL + (size_t)(cl * 2 + h)) * 65536ULL;
                for (int b = 0; b < 64; ++b) {
                    const int kb = ch * 64 + b;
                    for (int bank = 0; bank < 16; ++bank) {
                        const int r0 = t * 64 + h * 32 + bank;
                        const int r1 = r0 + 16;
                        const int8_t * sr0 = w8.data() + (size_t)r0 * k + kb * 32;
                        const int8_t * sr1 = w8.data() + (size_t)r1 * k + kb * 32;
                        int8_t * db = dst_ch + (size_t)bank * 4096 + (size_t)b * 64;
                        std::memcpy(db + 0,  sr0 + 0,  16);
                        std::memcpy(db + 16, sr1 + 0,  16);
                        std::memcpy(db + 32, sr0 + 16, 16);
                        std::memcpy(db + 48, sr1 + 16, 16);
                    }
                }
            }
        }
    }
    w.w8_sdnn_full.reset(new Buffer(id, aligned(pack.size())));
    check(xpu_memcpy(w.w8_sdnn_full->data(), pack.data(), pack.size(), XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    w.w8_sdnn_full_ready = true;
    return w.w8_sdnn_full->data();
}

const void * q6_ensure_w8_sdnn_lf(const Q6KWeight::Impl & w, Kernel::Impl & kernel) {
    if (w.w8_sdnn_lf_ready && w.w8_sdnn_lf) return w.w8_sdnn_lf->data();
    if (!w.w8_ready || !w.w8_data || w.info.k != 4096 || (w.info.n % 256) != 0) return nullptr;
    const int id = w.info.device, n = w.info.n, k = w.info.k;
    select(id);
    load_kernel(kernel, "kunlun-q6-pack-lf", id);
    w.w8_sdnn_lf.reset(new Buffer(id, aligned((size_t)n * k)));
    void * dst = w.w8_sdnn_lf->data();
    const void * src = w.w8_data->data();
    native_launch(kernel, {native_arg(dst), native_arg(src), native_arg(n)}, 16);
    check(xpu_wait());
    w.w8_sdnn_lf_ready = true;
    return w.w8_sdnn_lf->data();
}

bool q6_ensure_q4_wave60(const Q6KWeight::Impl & w) {
    if (w.q4_w60_ready && w.q4_w60_data && w.q4_w60_ws_cl) return true;
    if (!w.w8_ready || !w.w8_data || !w.w8_scales || w.info.k != 4096 || (w.info.n % 256) != 0) return false;
    const int id = w.info.device, n = w.info.n, k = w.info.k;
    const int nt = n / 64, my_tiles = nt / 4, kb = k / 32;
    const int total_blks = my_tiles * kb;
    const int n_waves = (total_blks + 59) / 60;
    std::vector<int8_t> w8((size_t)n * k);
    std::vector<float> w8s(n);
    select(id);
    check(xpu_memcpy(w8.data(), w.w8_data->data(), w8.size(), XPU_DEVICE_TO_HOST));
    check(xpu_memcpy(w8s.data(), w.w8_scales->data(), (size_t)n * 4, XPU_DEVICE_TO_HOST));
    check(xpu_wait());
    std::vector<float> ws_cl(n, 0.0f);
    std::vector<float> d_blk((size_t)n * kb, 0.0f);
    std::vector<float> d_rmax(n, 0.0f);
    for (int r = 0; r < n; ++r) {
        float dm = 0.0f;
        const int8_t * row = w8.data() + (size_t)r * k;
        const float rs = w8s[r];
        for (int b = 0; b < kb; ++b) {
            int amax = 0;
            for (int j = 0; j < 32; ++j) {
                int av = std::abs((int)row[b * 32 + j]);
                if (av > amax) amax = av;
            }
            float d = ((float)amax * rs) / 7.5f;
            d_blk[(size_t)r * kb + b] = d;
            if (d > dm) dm = d;
        }
        d_rmax[r] = dm;
    }
    for (int cl = 0; cl < 4; ++cl) {
        for (int lt = 0; lt < my_tiles; ++lt) {
            int gtile = lt * 4 + cl;
            for (int c = 0; c < 64; ++c)
                ws_cl[(cl * my_tiles + lt) * 64 + c] = d_rmax[gtile * 64 + c] * (8.0f / 127.0f);
        }
    }
    std::vector<int8_t> pack((size_t)n_waves * 8ULL * 32768ULL, 0);
    int8_t qv[32];
    for (int cl = 0; cl < 4; ++cl) {
        for (int wv = 0; wv < n_waves; ++wv) {
            int blk0 = wv * 60, cnt = std::min(60, total_blks - blk0), n_sgrp = (cnt + 31) / 32;
            for (int port = 0; port < 2; ++port) {
                int8_t * slot = pack.data() + ((size_t)wv * 8ULL + (size_t)(cl * 2 + port)) * 32768ULL;
                int8_t * wdst = slot, * sdst = slot + (size_t)cnt * 512;
                for (int b = 0; b < cnt; ++b) {
                    int lt = (blk0 + b) / kb, bi = (blk0 + b) % kb, gtile = lt * 4 + cl;
                    int g = b >> 5, bk = b & 31, half = bk >> 4, k16 = bk & 15;
                    for (int c = 0; c < 32; ++c) {
                        int col = gtile * 64 + port * 32 + c, bank = c & 15, hi16 = c >> 4;
                        float df = d_blk[(size_t)col * kb + bi];
                        int si = (d_rmax[col] > 0.0f) ? (int)std::lround(df / d_rmax[col] * 127.0f) : 0;
                        if (si > 127) si = 127;
                        if (si < -127) si = -127;
                        float dq_s = (si != 0) ? ((float)si * d_rmax[col] / 127.0f) : 0.0f;
                        float inv_d = (dq_s > 1e-12f) ? (w8s[col] / dq_s) : 0.0f;
                        sdst[(size_t)bank * ((size_t)n_sgrp * 64) + (size_t)g * 64 + half * 32 + hi16 * 16 + k16] = (int8_t)si;
                        const int8_t * src = w8.data() + (size_t)col * k + bi * 32;
                        for (int j = 0; j < 32; ++j) {
                            int q = (int)std::lround((float)src[j] * inv_d);
                            if (q > 7) q = 7;
                            if (q < -8) q = -8;
                            qv[j] = (int8_t)q;
                        }
                        int8_t * row_dst = wdst + (size_t)bank * (cnt * 32) + b * 32;
                        for (int p = 0; p < 16; ++p)
                            row_dst[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)] = (int8_t)((qv[p * 2] & 15) | ((qv[p * 2 + 1] & 15) << 4));
                    }
                }
            }
        }
    }
    w.q4_w60_data.reset(new Buffer(id, aligned(pack.size())));
    w.q4_w60_ws_cl.reset(new Buffer(id, aligned(ws_cl.size() * 4)));
    check(xpu_memcpy(w.q4_w60_data->data(), pack.data(), pack.size(), XPU_HOST_TO_DEVICE));
    check(xpu_memcpy(w.q4_w60_ws_cl->data(), ws_cl.data(), ws_cl.size() * 4, XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    w.q4_w60_ready = true;
    return true;
}

bool q6_ensure_q4_wave60_tp(const Q6KWeight::Impl & w, int tile_start, int my_tiles) {
    if (w.q4_w60_tp_data && w.q4_w60_tp_ws_cl && w.q4_w60_tp_t0 == tile_start && w.q4_w60_tp_nt == my_tiles) return true;
    if (!w.w8_ready || !w.w8_data || !w.w8_scales || w.info.k != 4096 || tile_start < 0 || my_tiles <= 0 ||
        (tile_start + my_tiles) * 256 > w.info.n) return false;
    const int id = w.info.device, k = w.info.k, row0 = tile_start * 256, n_sub = my_tiles * 256;
    const int kb = k / 32, total_blks = my_tiles * kb, n_waves = (total_blks + 59) / 60;
    std::vector<int8_t> w8((size_t)n_sub * k);
    std::vector<float> w8s(n_sub);
    select(id);
    check(xpu_memcpy(w8.data(), (const char *)w.w8_data->data() + (size_t)row0 * k, w8.size(), XPU_DEVICE_TO_HOST));
    check(xpu_memcpy(w8s.data(), (const float *)w.w8_scales->data() + row0, (size_t)n_sub * 4, XPU_DEVICE_TO_HOST));
    check(xpu_wait());
    std::vector<float> ws_cl(n_sub, 0.0f), d_blk((size_t)n_sub * kb, 0.0f), d_rmax(n_sub, 0.0f);
    for (int r = 0; r < n_sub; ++r) {
        float dm = 0.0f;
        const int8_t * row = w8.data() + (size_t)r * k;
        const float rs = w8s[r];
        for (int b = 0; b < kb; ++b) {
            int amax = 0;
            for (int j = 0; j < 32; ++j) { int av = std::abs((int)row[b * 32 + j]); if (av > amax) amax = av; }
            float d = ((float)amax * rs) / 7.5f;
            d_blk[(size_t)r * kb + b] = d;
            if (d > dm) dm = d;
        }
        d_rmax[r] = dm;
    }
    for (int cl = 0; cl < 4; ++cl)
        for (int lt = 0; lt < my_tiles; ++lt) {
            int gtile = lt * 4 + cl;
            for (int c = 0; c < 64; ++c)
                ws_cl[(cl * my_tiles + lt) * 64 + c] = d_rmax[gtile * 64 + c] * (8.0f / 127.0f);
        }
    std::vector<int8_t> pack((size_t)n_waves * 8ULL * 32768ULL, 0);
    int8_t qv[32];
    for (int cl = 0; cl < 4; ++cl) {
        for (int wv = 0; wv < n_waves; ++wv) {
            int blk0 = wv * 60, cnt = std::min(60, total_blks - blk0), n_sgrp = (cnt + 31) / 32;
            for (int port = 0; port < 2; ++port) {
                int8_t * slot = pack.data() + ((size_t)wv * 8ULL + (size_t)(cl * 2 + port)) * 32768ULL;
                int8_t * wdst = slot, * sdst = slot + (size_t)cnt * 512;
                for (int b = 0; b < cnt; ++b) {
                    int lt = (blk0 + b) / kb, bi = (blk0 + b) % kb, gtile = lt * 4 + cl;
                    int g = b >> 5, bk = b & 31, half = bk >> 4, k16 = bk & 15;
                    for (int c = 0; c < 32; ++c) {
                        int col = gtile * 64 + port * 32 + c, bank = c & 15, hi16 = c >> 4;
                        float df = d_blk[(size_t)col * kb + bi];
                        int si = (d_rmax[col] > 0.0f) ? (int)std::lround(df / d_rmax[col] * 127.0f) : 0;
                        if (si > 127) si = 127;
                        if (si < -127) si = -127;
                        float dq_s = (si != 0) ? ((float)si * d_rmax[col] / 127.0f) : 0.0f;
                        float inv_d = (dq_s > 1e-12f) ? (w8s[col] / dq_s) : 0.0f;
                        sdst[(size_t)bank * ((size_t)n_sgrp * 64) + (size_t)g * 64 + half * 32 + hi16 * 16 + k16] = (int8_t)si;
                        const int8_t * src = w8.data() + (size_t)col * k + bi * 32;
                        for (int j = 0; j < 32; ++j) {
                            int q = (int)std::lround((float)src[j] * inv_d);
                            if (q > 7) q = 7;
                            if (q < -8) q = -8;
                            qv[j] = (int8_t)q;
                        }
                        int8_t * row_dst = wdst + (size_t)bank * (cnt * 32) + b * 32;
                        for (int p = 0; p < 16; ++p)
                            row_dst[(hi16 * 8 + (p >> 1)) * 2 + (p & 1)] = (int8_t)((qv[p * 2] & 15) | ((qv[p * 2 + 1] & 15) << 4));
                    }
                }
            }
        }
    }
    w.q4_w60_tp_data.reset(new Buffer(id, aligned(pack.size())));
    w.q4_w60_tp_ws_cl.reset(new Buffer(id, aligned(ws_cl.size() * 4)));
    check(xpu_memcpy(w.q4_w60_tp_data->data(), pack.data(), pack.size(), XPU_HOST_TO_DEVICE));
    check(xpu_memcpy(w.q4_w60_tp_ws_cl->data(), ws_cl.data(), ws_cl.size() * 4, XPU_HOST_TO_DEVICE));
    check(xpu_wait());
    w.q4_w60_tp_t0 = tile_start;
    w.q4_w60_tp_nt = my_tiles;
    return true;
}
Q6KWeight::Q6KWeight(int id, int k, int n, void *storage, size_t bytes): impl_(nullptr) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (id<0 || id>=2 || !q6_k_supported(k,n) ||
        (storage && ((uintptr_t)storage%256 || bytes<q6_k_size(k,n))))
        throw std::invalid_argument("Kunlun invalid Q6 storage or shape");
    std::unique_ptr<Impl> w(new Impl{});
    w->info={1,id,k,n,aligned((size_t)k*n),q6_k_size(k,n)};
    if (!storage) {
        w->owned.reset(new Buffer(id,w->info.payload_bytes));
        storage=w->owned->data();
    }
    w->storage=storage;
    if (w8_pp_enabled() && k % 256 == 0) {
        w->w8_data.reset(new Buffer(id, aligned(size_t(n)*k)));
        w->w8_scales.reset(new Buffer(id, aligned(size_t(n)*sizeof(float))));
        if (k == 4096 && n % 128 == 0)
            w->w8_sdnn_shard.reset(new Buffer(id, size_t((n/128+3)/4)*2*8*65536));
    }
    impl_=w.release();
}
Q6KWeight::~Q6KWeight() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(impl_->info.device);check(xpu_wait());delete impl_;
}
Q6KInfo Q6KWeight::info() const { return impl_->info; }
void *Q6KWeight::data() const { return impl_->storage; }
Q6KStatistics Q6KWeight::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);return impl_->stats;
}
void Q6KWeight::upload(const void *raw, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto &s=*impl_;s.ready=false;
    s.w8_ready=false; s.w8_sdnn_ready=false;
    s.w8_sdnn_full.reset(); s.w8_sdnn_full_ready=false;
    s.w8_sdnn_lf.reset(); s.w8_sdnn_lf_ready=false;
    s.q4_w60_data.reset(); s.q4_w60_ws_cl.reset(); s.q4_w60_ready=false;
    s.q4_w60_tp_data.reset(); s.q4_w60_tp_ws_cl.reset(); s.q4_w60_tp_t0=-1; s.q4_w60_tp_nt=0;
    auto begin=std::chrono::steady_clock::now();
    auto pack=q6_pack(raw,bytes,s.info);
    s.stats.pack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    select(s.info.device);check(xpu_wait());begin=std::chrono::steady_clock::now();
    check(xpu_memcpy(s.storage,pack.data(),pack.size(),XPU_HOST_TO_DEVICE));check(xpu_wait());
    s.stats.upload_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    ++s.stats.uploads;s.stats.upload_bytes+=pack.size();s.ready=true;
    s.w8_ready = false;
    if (s.w8_data) {
        const int n = s.info.n, k = s.info.k, blocks = k / 256;
        std::vector<int8_t> w8((size_t)n * k);
        std::vector<float> ws(n, 0.0f);
        std::vector<float> row_f(k);
        for (int row = 0; row < n; ++row) {
            float rmax = 0.0f;
            for (int block = 0; block < blocks; ++block) {
                const auto * b = (const unsigned char *)raw + ((size_t)row * blocks + block) * 210;
                unsigned h = b[208] | ((unsigned)b[209] << 8);
                int exponent = (h >> 10) & 31;
                float d = (exponent == 0 && (h & 1023) == 0) ? 0.0f :
                    std::ldexp(float((h & 1023) + (exponent ? 1024 : 0)), exponent ? exponent - 25 : -24);
                if (h & 32768) d = -d;
                for (int subgroup = 0; subgroup < 16; ++subgroup) {
                    float scale = d * (int8_t)b[192 + subgroup];
                    for (int j = 0; j < 16; ++j) {
                        int p = subgroup * 16 + j, half = p / 128, l = p % 32, lane = (p % 128) / 32;
                        int lo = half * 64 + l + (lane % 2) * 32;
                        int q = ((lane < 2 ? (b[lo] & 15) : (b[lo] >> 4)) | (((b[128 + half * 32 + l] >> (lane * 2)) & 3) << 4)) - 32;
                        float v = q * scale;
                        row_f[block * 256 + p] = v;
                        float av = v < 0 ? -v : v;
                        if (av > rmax) rmax = av;
                    }
                }
            }
            float sc = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
            float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            ws[row] = sc;
            int8_t * dst_q = w8.data() + (size_t)row * k;
            for (int j = 0; j < k; ++j) {
                float v = row_f[j] * inv;
                int qv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst_q[j] = (int8_t)qv;
            }
        }
        select(s.info.device);
        check(xpu_memcpy(s.w8_data->data(), w8.data(), w8.size(), XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.w8_scales->data(), ws.data(), ws.size() * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        s.w8_ready = true;
        s.w8_sdnn_ready = false;
        if (k == 4096 && (n % 128) == 0 && (s.info.device == 0 || s.info.device == 1)) {
            const int half = n / 2;
            const int nt = half / 64;
            const int max_lt = (nt + 3) / 4;
            const int row0 = s.info.device * half;
            std::vector<int8_t> pack_sdnn((size_t)max_lt * 2ULL * 8ULL * 65536ULL, 0);
            for (int t = 0; t < nt; ++t) {
                const int cl = t & 3, ltile = t >> 2;
                for (int ch = 0; ch < 2; ++ch) {
                    const size_t wave = (size_t)ltile * 2 + ch;
                    for (int h = 0; h < 2; ++h) {
                        int8_t * dst_ch = pack_sdnn.data() + (wave * 8ULL + (size_t)(cl * 2 + h)) * 65536ULL;
                        for (int b = 0; b < 64; ++b) {
                            const int kb = ch * 64 + b;
                            for (int bank = 0; bank < 16; ++bank) {
                                const int r0 = row0 + t * 64 + h * 32 + bank;
                                const int r1 = r0 + 16;
                                const int8_t * sr0 = w8.data() + (size_t)r0 * k + kb * 32;
                                const int8_t * sr1 = w8.data() + (size_t)r1 * k + kb * 32;
                                int8_t * db = dst_ch + (size_t)bank * 4096 + (size_t)b * 64;
                                std::memcpy(db + 0,  sr0 + 0,  16);
                                std::memcpy(db + 16, sr1 + 0,  16);
                                std::memcpy(db + 32, sr0 + 16, 16);
                                std::memcpy(db + 48, sr1 + 16, 16);
                            }
                        }
                    }
                }
            }
            check(xpu_memcpy(s.w8_sdnn_shard->data(), pack_sdnn.data(), pack_sdnn.size(), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            s.w8_sdnn_ready = true;
        }
    }
}
struct Q6KWorkspace::Impl {
    int id=-1;
    Kernel::Impl programs[10];
    xdnn::Context * w8_vendor = nullptr;
    std::unique_ptr<Buffer> quant,scales,partial,shard_output,w8_tmp,w8_d127;
    Q6KStatistics stats{};
    size_t legacy_calls=0;
};
Q6KWorkspace::Q6KWorkspace(): impl_(new Impl{}) {}
Q6KWorkspace::~Q6KWorkspace() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (impl_->id>=0) {
        select(impl_->id);check(xpu_wait());
        for(auto &p:impl_->programs)if(p.code)check(xpu_free(p.code));
    }
    if (impl_->w8_vendor) { select(impl_->id); xdnn::destroy_context(impl_->w8_vendor); impl_->w8_vendor = nullptr; }
    delete impl_;
}
Q6KStatistics Q6KWorkspace::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto stats=impl_->stats;
    for(auto *b:{impl_->quant.get(),impl_->scales.get(),impl_->partial.get(),impl_->shard_output.get()})if(b)stats.workspace_bytes+=b->size();
    return stats;
}
size_t Q6KWorkspace::legacy_calls() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return impl_->legacy_calls;
}
void q6_k_matmul(Q6KWorkspace &workspace, int id, void *y, const Q6KWeight &weight,
                 const void *x, int m, InputType type) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto &s=*workspace.impl_;auto a=weight.info();
    require(a.abi_version==1 && weight.impl_->ready && a.device==id && q6_k_supported(a.k,a.n));
    require(m>0 && m<=512 && (type==InputType::f32 || type==InputType::f16));
    // q6_k_matmul_w8_fast
    if (m == 1 && weight.impl_->w8_ready && type == InputType::f32 &&
        a.k == 4096 && a.n >= 256 && (a.n % 64) == 0 && (uintptr_t)y % 256 == 0) {
        const void * wp_sdnn = q6_ensure_w8_sdnn_full(*weight.impl_);
        if (wp_sdnn) {
            s.id = id;
            select(id);
            native_reserve(s.quant, id, aligned((size_t)a.k + 256));
            native_reserve(s.scales, id, aligned((size_t)(a.k / 32) * 4 + 256));
            load_kernel(s.programs[6], "kunlun-m1-quant-q8", id, false);
            load_kernel(s.programs[7], "kunlun-lmhead-w8-m1", id, true);
            void * aq = s.quant->data(), * as = s.scales->data();
            const void * ws_ptr = weight.impl_->w8_scales->data();
            int k_val = a.k, n_val = a.n;
            native_launch(s.programs[6], {native_arg(aq), native_arg(as), native_arg(x), native_arg(k_val)}, 16);
            native_launch(s.programs[7], {native_arg(y), native_arg(wp_sdnn), native_arg(ws_ptr), native_arg(aq), native_arg(as), native_arg(n_val)}, 8);
            check(xpu_wait());
            ++s.stats.calls; ++matmuls[id];
            return;
        }
    }
    if (weight.impl_->w8_ready && type == InputType::f32 && m <= 512) {
        s.id = id;
        select(id);
        if (!s.w8_vendor) { s.w8_vendor = xdnn::create_context(); require(s.w8_vendor); s.w8_vendor->set_ncluster(4); }
        if (!s.w8_d127) {
            s.w8_d127.reset(new Buffer(id, 256));
            float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 127.0f;
            check(xpu_memcpy(s.w8_d127->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
        }
        native_reserve(s.quant, id, aligned((size_t)2 * m * a.k));
        native_reserve(s.scales, id, aligned((size_t)2 * m * 4 + 256));
        native_reserve(s.w8_tmp, id, aligned((size_t)2 * m * a.n * 4));
        void * q = s.quant->data(), * sc = s.scales->data(), * tmp = s.w8_tmp->data();
        const int8_t * wp = (const int8_t *)weight.impl_->w8_data->data();
        const void * ws = (const float *)weight.impl_->w8_scales->data();
        const float * d127 = (const float *)s.w8_d127->data();
        int m_val = m, n_val = a.n, k_val = a.k;
        if (a.k <= 16384 && (a.k % 32) == 0) {
            m1_note_sdnn_clobber(id);
            load_kernel(s.programs[8], "kunlun-quant-perrow-sdnn", id, true);
            load_kernel(s.programs[9], "kunlun-combine-2pass-pt-tile", id, false);
            native_launch(s.programs[8], {native_arg(q), native_arg(sc), native_arg(x), native_arg(m_val), native_arg(k_val)}, 8);
            check(xdnn::fc<int8_t, int8_t, float, int8_t>(s.w8_vendor, (const int8_t *)q, wp, (float *)tmp, 2 * m, a.n, a.k, false, true, d127, d127, nullptr));
            int z0 = 0, qmode = 2;
            native_launch(s.programs[9], {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws),
                                          native_arg(m_val), native_arg(n_val), native_arg(z0), native_arg(n_val),
                                          native_arg(n_val), native_arg(qmode)}, 16);
        } else {
            load_kernel(s.programs[4], "kunlun-quant-2pass-i8", id, false);
            load_kernel(s.programs[5], "kunlun-combine-2pass", id, false);
            native_launch(s.programs[4], {native_arg(q), native_arg(sc), native_arg(x), native_arg(m_val), native_arg(k_val)}, 16);
            check(xdnn::fc<int8_t, int8_t, float, int8_t>(s.w8_vendor, (const int8_t *)q, wp, (float *)tmp, 2 * m, a.n, a.k, false, true, d127, d127, nullptr));
            native_launch(s.programs[5], {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws), native_arg(m_val), native_arg(n_val), native_arg(n_val)}, 16);
        }
        check(xpu_wait());
        ++s.stats.calls; ++matmuls[id];
        return;
    }
    int dtype=type==InputType::f16;
    require(id>=0 && id<2 && y && x && (uintptr_t)y%64==0 && (uintptr_t)x%(dtype?2:4)==0);
    size_t xb=(size_t)a.k*m*(dtype?2:4),yb=(size_t)a.n*m*4;
    require(!q6_overlap(x,xb,y,yb) && !q6_overlap(x,xb,weight.data(),a.payload_bytes) && !q6_overlap(y,yb,weight.data(),a.payload_bytes));
    if(s.id<0)s.id=id;
    require(s.id==id);select(id);
    native_reserve(s.quant,id,(size_t)(a.k/16)*1024);
    native_reserve(s.scales,id,(a.k/16)*4);
    const char *legacy_flag=kunlun::execution_option(kunlun::ExecutionOption::q6_k_legacy);
    bool legacy=legacy_flag && std::strcmp(legacy_flag,"1")==0;
    if(legacy)native_reserve(s.partial,id,(size_t)(a.k/16)*a.n*4);
    else s.partial.reset();
    load_kernel(s.programs[0],"kunlun-q6-quant",id,false);
    if(legacy){load_kernel(s.programs[1],"kunlun-q6-sdnn",id,true);load_kernel(s.programs[2],"kunlun-q6-join",id,false);}
    else load_kernel(s.programs[3],"kunlun-q6-onchip",id,true);
    void *q=s.quant->data(),*scales=s.scales->data();
    const void *w=weight.data(),*ws=(const char*)w+a.scale_offset;
    for (int row=0;row<m;++row) {
        const void *input=(const char*)x+(size_t)row*a.k*(dtype?2:4);
        void *output=(char*)y+(size_t)row*a.n*4;
        native_launch(s.programs[0],{native_arg(q),native_arg(scales),native_arg(input),native_arg(a.k),native_arg(dtype)},16);
        void *target=legacy?s.partial->data():output;
        native_launch(s.programs[legacy?1:3],{native_arg(target),native_arg(w),native_arg(q),native_arg(a.k),native_arg(a.n),native_arg(ws),native_arg(scales)},8);
        if(legacy)native_launch(s.programs[2],{native_arg(output),native_arg(target),native_arg(a.k),native_arg(a.n)},16);
        // Default-stream order completes every consumer before buffer reuse/free.
        check(xpu_wait());++s.stats.calls;if(legacy)++s.legacy_calls;
    }
}

namespace detail __attribute__((visibility("hidden"))) {
int q6_pair_launch(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores) {
    size_t offset = 0;
    for (const auto & arg : args) {
        const int status = xpu_launch_argument_set(arg.value, arg.size, offset);
        if (status) return status;
        offset += arg.size;
    }
    const int status = xpu_launch_config(4, cores);
    return status ? status : xpu_launch_async(program.fn);
}
}

int q6_k_matmul_pair(Q6KWorkspace & ws0, Q6KWorkspace & ws1, void * y,
        const Q6KWeight & w0, const Q6KWeight & w1, const void * x0, const void * x1,
        Q6KPairTiming * timing) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    constexpr int k = 4096;
    constexpr int n = 32000;
    constexpr int half = n/2;
    constexpr int dtype = 0;
    constexpr size_t bytes = half*sizeof(float);
    constexpr size_t xb = k*sizeof(float);
    const char * legacy = kunlun::execution_option(kunlun::ExecutionOption::q6_k_legacy);
    if (&ws0 == &ws1 || !y || !x0 || !x1 || (uintptr_t)y%256 ||
            (uintptr_t)x0%4 || (uintptr_t)x1%4 || (legacy && std::strcmp(legacy,"1") == 0)) return 0;
    Q6KWorkspace::Impl * work[2] = {ws0.impl_, ws1.impl_};
    const Q6KWeight * weights[2] = {&w0, &w1};
    const void * inputs[2] = {x0,x1};
    for (int pd=0; pd<2; ++pd) {
        const auto & w = *weights[pd];
        const auto a = w.info();
        if (!w.impl_->ready || a.abi_version != 1 || a.device != pd || a.k != k || a.n != n ||
                (work[pd]->id >= 0 && work[pd]->id != pd) ||
                q6_overlap(inputs[pd],xb,w.data(),a.payload_bytes)) return 0;
    }
    if (q6_overlap(y,2*bytes,w0.data(),w0.info().payload_bytes) || q6_overlap(y,2*bytes,x0,xb)) return 0;

    const auto timestamp = [&]() -> uint64_t {
        if (!timing) return 0;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    if (timing) { *timing = {}; timing->begin_ns = timestamp(); }
    if (w0.impl_->w8_sdnn_ready && w1.impl_->w8_sdnn_ready && dtype == 0 && k == 4096) {
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            s.id = pd;
            select(pd);
            native_reserve(s.quant, pd, aligned((size_t)k + 256));
            native_reserve(s.scales, pd, aligned((size_t)(k / 32) * 4 + 256));
            if (pd == 1) native_reserve(s.shard_output, pd, bytes);
            load_kernel(s.programs[6], "kunlun-m1-quant-q8", pd, false);
            load_kernel(s.programs[7], "kunlun-lmhead-w8-m1", pd, true);
        }
        if (timing) timing->prepared_ns = timestamp();
        void * remote_output = work[1]->shard_output->data();
        int k_val = k, n_half = half;
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            const auto & w = *weights[pd]->impl_;
            select(pd);
            void * aq = s.quant->data(), * as = s.scales->data();
            void * out = pd == 0 ? y : remote_output;
            const void * x = inputs[pd];
            const void * wp = w.w8_sdnn_shard->data();
            const void * ws = (const float *)w.w8_scales->data() + (size_t)pd * half;
            // 1. 64-core Q8_0 quant (6.5 us)
            size_t off = 0;
            for (const void * p : {(const void *)&aq, (const void *)&as, (const void *)&x}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&k_val, 4, off));
            check(xpu_launch_config(4, 16));
            check(xpu_launch_async(s.programs[6].fn));
            // 2. 4-SDNN W8xQ8_0 lm_head GEMV (0.425 ms!)
            off = 0;
            for (const void * p : {(const void *)&out, (const void *)&wp, (const void *)&ws,
                                   (const void *)&aq, (const void *)&as}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&n_half, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.programs[7].fn));
        }
        for (int pd = 0; pd < 2; ++pd) { select(pd); check(xpu_wait()); }
        select(0);
        void * target = (char *)y + bytes;
        kv_max_invalidate(0, target, bytes);
        check(xpu_memcpy_peer(0, target, 1, remote_output, bytes));
        check(xpu_wait());
        ++work[0]->stats.calls; ++work[1]->stats.calls;
        return 1;
    }
    if (w0.impl_->w8_ready && w1.impl_->w8_ready) {
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            s.id = pd;
            select(pd);
            if (!s.w8_vendor) { s.w8_vendor = xdnn::create_context(); require(s.w8_vendor); s.w8_vendor->set_ncluster(4); }
            if (!s.w8_d127) {
                s.w8_d127.reset(new Buffer(pd, 256));
                float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 127.0f;
                check(xpu_memcpy(s.w8_d127->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
                check(xpu_wait());
            }
            native_reserve(s.quant, pd, aligned((size_t)2 * k));
            native_reserve(s.scales, pd, 256);
            native_reserve(s.w8_tmp, pd, aligned((size_t)2 * half * 4));
            if (pd == 1) native_reserve(s.shard_output, pd, bytes);
            load_kernel(s.programs[4], "kunlun-quant-2pass-i8", pd, false);
            load_kernel(s.programs[5], "kunlun-combine-2pass", pd, false);
        }
        if (timing) timing->prepared_ns = timestamp();
        void * remote_output = work[1]->shard_output->data();
        int m_one = 1, n_half = half, k_val = k;
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            const auto & w = *weights[pd]->impl_;
            select(pd);
            void * q = s.quant->data(), * sc = s.scales->data(), * tmp = s.w8_tmp->data();
            void * out = pd == 0 ? y : remote_output;
            const void * x = inputs[pd];
            const int8_t * wp = (const int8_t *)w.w8_data->data() + (size_t)pd * half * k;
            const void * ws = (const float *)w.w8_scales->data() + (size_t)pd * half;
            const float * d127 = (const float *)s.w8_d127->data();
            check(q6_pair_launch(s.programs[4], {native_arg(q), native_arg(sc), native_arg(x), native_arg(m_one), native_arg(k_val)}, 16));
            check(xdnn::fc<int8_t, int8_t, float, int8_t>(s.w8_vendor, (const int8_t *)q, wp, (float *)tmp, 2, half, k, false, true, d127, d127, nullptr));
            check(q6_pair_launch(s.programs[5], {native_arg(out), native_arg(tmp), native_arg(sc), native_arg(ws), native_arg(m_one), native_arg(n_half), native_arg(n_half)}, 16));
        }
        for (int pd = 0; pd < 2; ++pd) { select(pd); check(xpu_wait()); }
        select(0);
        void * target = (char *)y + bytes;
        kv_max_invalidate(0, target, bytes);
        check(xpu_memcpy_peer(0, target, 1, remote_output, bytes));
        check(xpu_wait());
        ++work[0]->stats.calls; ++work[1]->stats.calls;
        return 1;
    }
    for (int pd=0; pd<2; ++pd) {
        auto & s = *work[pd];
        s.id = pd;
        select(pd);
        native_reserve(s.quant,pd,(size_t)(k/16)*1024);
        native_reserve(s.scales,pd,(k/16)*4);
        if (pd == 1) native_reserve(s.shard_output,pd,bytes);
        load_kernel(s.programs[0],"kunlun-q6-quant",pd,false);
        load_kernel(s.programs[3],"kunlun-q6-onchip",pd,true);
    }
    if (timing) timing->prepared_ns = timestamp();
    void * remote_output = work[1]->shard_output->data();
    int error = 0;
    for (int pd=0; pd<2; ++pd) {
        auto & s = *work[pd];
        const auto & w = *weights[pd];
        const auto * weight = (const char *) w.data() + (size_t) pd*half*k;
        const auto * scale = (const char *) w.data() + w.info().scale_offset + (size_t) pd*half*(k/16)*sizeof(float);
        const void * x = inputs[pd];
        void * out = pd == 0 ? y : remote_output;
        void * q = s.quant->data();
        void * as = s.scales->data();
        select(pd);
        const uint64_t quant_begin = timestamp();
        error = q6_pair_launch(s.programs[0],{native_arg(q),native_arg(as),native_arg(x),native_arg(k),native_arg(dtype)},16);
        if (timing) timing->quant_enqueue_ns[pd] = timestamp() - quant_begin;
        if (error) break;
        const uint64_t sdnn_begin = timestamp();
        error = q6_pair_launch(s.programs[3],{native_arg(out),native_arg(weight),native_arg(q),native_arg(k),
                                            native_arg(half),native_arg(scale),native_arg(as)},8);
        if (timing) { timing->submit_ns[pd] = timestamp(); timing->sdnn_enqueue_ns[pd] = timing->submit_ns[pd] - sdnn_begin; }
        if (error) break;
    }
    // Drain both devices even if one of the two launches returns an error.
    int drain_error = 0;
    for (int pd=0; pd<2; ++pd) {
        select(pd);
        const uint64_t begin = timestamp();
        const int status = xpu_wait();
        if (timing) { timing->complete_ns[pd] = timestamp(); timing->wait_ns[pd] = timing->complete_ns[pd] - begin; }
        if (status) drain_error = status;
    }
    // A failed wait leaves ownership unknown. Use the existing fatal runtime contract.
    check(drain_error);
    if (error) return -1;

    select(0);
    void * target = (char *) y + bytes;
    kv_max_invalidate(0,target,bytes);
    if (timing) timing->peer_begin_ns = timestamp();
    const int copy_status = xpu_memcpy_peer(0,target,1,remote_output,bytes);
    const int wait_status = xpu_wait();
    if (timing) timing->peer_end_ns = timestamp();
    if (copy_status || wait_status) {
        select(1);
        const int source_wait = xpu_wait();
        check(wait_status);
        check(source_wait);
        return -1;
    }
    ++peer_copies;
    peer_bytes += bytes;
    ++work[0]->stats.calls;
    ++work[1]->stats.calls;
    return 1;
}

} // namespace kunlun
