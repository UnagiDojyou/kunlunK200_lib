#pragma once
#include "xpu/kernel/sdcdnn_header.h"

static inline __device__ _global_ptr_ const int8_t *gptr_i8(_global_ptr_ const int8_t *p, long long off) {
    return (_global_ptr_ const int8_t *)((unsigned long long)p + (unsigned long long)off);
}
static inline __device__ _global_ptr_ const unsigned short *gptr_u16(_global_ptr_ const int8_t *p, long long byte_off) {
    return (_global_ptr_ const unsigned short *)((unsigned long long)p + (unsigned long long)byte_off);
}
static inline __device__ _global_ptr_ float *gptr_f32(_global_ptr_ float *p, long long off) {
    return (_global_ptr_ float *)((unsigned long long)p + (unsigned long long)off * 4ULL);
}
static inline __device__ _global_ptr_ const float *gptr_cf32(_global_ptr_ const float *p, long long off) {
    return (_global_ptr_ const float *)((unsigned long long)p + (unsigned long long)off * 4ULL);
}

struct MatDesc {
    _global_ptr_ float *y;
    _global_ptr_ const int8_t *w0;
    _global_ptr_ const int8_t *w1;
    _global_ptr_ const int8_t *s0;
    _global_ptr_ const int8_t *s1;
    _global_ptr_ const float *ws;
};

static inline __device__ void ew_reduce_pair_scaled_accum(
    v16f32 *dst0, v16f32 *dst1, v16f32 *acc0, v16f32 *acc1, int live,
    v16f32 *ws_l1e, v16f32 *tmp_l1e, int has_ws, v16f32 *prev_l1e)
{
    while (live > 2) {
        int half = live >> 1, odd = live & 1;
        ew_cfg_stream_size(half * 2);
        ew_dsmadd(acc0, acc0, &acc0[(half + odd) * 2], EW_L1E);
        ew_dsmadd(acc1, acc1, &acc1[(half + odd) * 2], EW_L1E);
        xfence();
        live = half + odd;
    }
    if (live == 2) {
        if (has_ws || prev_l1e != nullptr) {
            ew_cfg_stream_size(2);
            ew_dsmadd(tmp_l1e + 0, acc0, &acc0[2], EW_L1E);
            ew_dsmadd(tmp_l1e + 2, acc1, &acc1[2], EW_L1E);
            xfence();
        } else {
            ew_cfg_stream_size(2);
            ew_dsmadd(dst0, acc0, &acc0[2], EW_L2E);
            ew_dsmadd(dst1, acc1, &acc1[2], EW_L2E);
            return;
        }
    } else {
        ew_cfg_coeff_scalar(1.f, 0.f, 0.f);
        ew_cfg_stream_size(2);
        if (has_ws || prev_l1e != nullptr) {
            ew_dsmadd(tmp_l1e + 0, acc0, acc0, EW_L1E);
            ew_dsmadd(tmp_l1e + 2, acc1, acc1, EW_L1E);
            xfence();
        } else {
            ew_dsmadd(dst0, acc0, acc0, EW_L2E);
            ew_dsmadd(dst1, acc1, acc1, EW_L2E);
            return;
        }
    }
    if (has_ws) {
        ew_cfg_coeff_scalar(0.f, 0.f, 1.f);
        ew_cfg_stream_size(4);
        if (prev_l1e != nullptr) {
            ew_dsmul(tmp_l1e, tmp_l1e, ws_l1e, EW_L1E);
            xfence();
        } else {
            ew_dsmul(dst0, tmp_l1e, ws_l1e, EW_L2E);
            return;
        }
    }
    if (prev_l1e != nullptr) {
        ew_cfg_coeff_scalar(1.f, 1.f, 0.f);
        ew_cfg_stream_size(4);
        ew_dsmadd(dst0, tmp_l1e, prev_l1e, EW_L2E);
    }
}

static inline __device__ void ew_reduce_pair_scaled(
    v16f32 *dst0, v16f32 *dst1, v16f32 *acc0, v16f32 *acc1, int live,
    v16f32 *ws_l1e, v16f32 *tmp_l1e, int has_ws)
{
    ew_reduce_pair_scaled_accum(dst0, dst1, acc0, acc1, live, ws_l1e, tmp_l1e, has_ws, nullptr);
}

static inline __device__ void load_act_to_l1d(
    int cid, _global_ptr_ const int8_t *act_q, _global_ptr_ const float *act_s,
    float *lm_act_s, int k_blocks)
{
    if (cid == 2) GM2LM(act_s, lm_act_s, k_blocks * 4);
    int half_b = (k_blocks + 1) / 2;
    if (cid == 0) {
        auto ap = gptr_i8(act_q, 0);
        xfence_lock(DMAIN_0);
        dma_cfg(DMA_L2_0 | DMA_INT8, DMA_GM | DMA_INT8 | highptr(ap), 0.f);
        dma_cfg_2d(half_b, 512, 32); dma_i_2d((int8_t *)0, lowptr(ap), 32);
        xfence_unlock(DMAIN_0);
    } else if (cid == 1 && k_blocks > half_b) {
        auto ap = gptr_i8(act_q, (long long)half_b * 32LL);
        xfence_lock(DMAIN_1);
        dma_cfg(DMA_L2_1 | DMA_INT8, DMA_GM | DMA_INT8 | highptr(ap), 0.f);
        dma_cfg_2d(k_blocks - half_b, 512, 32); dma_i_2d((int8_t *)0, lowptr(ap), 32);
        xfence_unlock(DMAIN_1);
    }
    sync();
    if (cid == 3) {
        xfence_lock(DS_0); ds_shuffle_cfg_datatype(DS_INT8); ds_shuffle_cfg_blkx(32); ds_cfg_output_bank(NBANKS);
        for (int b = 0; b < half_b; ++b) ds_shuffle_batch(&((v32i8 *)0)[b * 32][0], (int8_t *)(b * 512), 32, DS_L1D);
        xfence_unlock(DS_0);
    } else if (cid == 4 && k_blocks > half_b) {
        xfence_lock(DS_1); ds_shuffle_cfg_datatype(DS_INT8); ds_shuffle_cfg_blkx(32); ds_cfg_output_bank(NBANKS);
        for (int b = 0; b < k_blocks - half_b; ++b) ds_shuffle_batch(&((v32i8 *)0)[(half_b + b) * 32][0], (int8_t *)(b * 512), 32, DS_L1D);
        xfence_unlock(DS_1);
    }
    sync();
}
