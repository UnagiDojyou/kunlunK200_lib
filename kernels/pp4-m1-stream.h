#include "q4-q8-common.h"

static inline __device__ void lm2sm_off(const void* srcptr, unsigned int sm_off, int size) {
    __asm__ volatile("s_lm2sm %0, %1, 0(%2) \t\n mfence" :: "r"(size), "r"(srcptr), "r"(sm_off) : "memory");
}
static inline __device__ void sm2lm_off(unsigned int sm_off, void* dstptr, int size) {
    // Dependent int div backoff (~12-15 cycles, branchless) prevents K200 SDNN SM crossbar livelock under multi-core polling.
    int _t;
    __asm__ __volatile__("addi %0, zero, 12345\n\tdiv %0, %0, %0\n\tadd %0, %0, zero" : "=&r"(_t) :: "memory");
    __asm__ volatile("l_sm2lm %0, %1, 0(%2) \t\n mfence" :: "r"(size), "r"(dstptr), "r"(sm_off) : "memory");
}


// Two DMA ports each fetch 16 rows. L2 has four slots per port, L1W
// has sixteen shared slots. Release each slot only after the consumer fences.
template<bool down>
static __device__ __attribute__((noinline)) void pp4_dma(int cid, int cl,
        _global_ptr_ const int8_t *w_gate, _global_ptr_ const int8_t *w_up,
        _global_ptr_ const float *tags) {
        const int wpm = down ? 96 : 86;
        const int total_steps = down ? 96 : 172;
        const int bytes = down ? 14848 : 16384;
        const int dev = (cid == 0) ? DMAIN_0 : DMAIN_1;
        const int dst_sram = (cid == 0) ? DMA_L2_0 : DMA_L2_1;
        const int port = cid;
        const unsigned int dm_off = (unsigned int)(cid * 128 + 0);
        const unsigned int ds_off = (unsigned int)(cid * 128 + 64);
        __local__ __attribute__((aligned(64))) int32_t dm_v[16], ds_v[16];
        xfence_lock(dev);
        // use highptr(tp) directly!

        float cur0 = 0.0f;
        __asm__ __volatile__("" ::: "memory");
        if (cid == 0) dma0_ldmax(cur0); else dma1_ldmax(cur0);
        __asm__ __volatile__("" ::: "memory");
        int base_tag = (cur0 >= 0.0f && cur0 < 1400.0f) ? (int)cur0 : -1;
        if (base_tag < 0 || base_tag + total_steps + 4 >= 1900) {
            dma_cfg(DMA_FP32 | dst_sram, DMA_FP32 | DMA_GM | highptr(tags), 0.0f);
            dma_findmax(lowptr(tags), 16);
            xfence();
            base_tag = 0;
        }

        int em = 0, ew = 0;
        auto enq_slot = [&](int ns) {
            _global_ptr_ const int8_t *wbase = (em == 0) ? w_gate : w_up;

            auto slot = gptr_i8(wbase, ((long long)ew * 16 + cl * 4 + port * 2) * bytes);
            dma_cfg(DMA_INT8 | dst_sram, DMA_INT8 | DMA_GM | highptr(slot), 0.f);
            dma_i((int8_t *)((ns & 3) * 32768), lowptr(slot), 2 * bytes);
            auto tp = gptr_cf32(tags, (long long)(base_tag + ns + 1) * 16LL);
            dma_cfg(DMA_FP32 | dst_sram, DMA_FP32 | DMA_GM | highptr(tp), 0.0f);
            dma_findmax(lowptr(tp), 16);
            if (++ew == wpm) { ew = 0; ++em; }
        };

        int next_enq = 0;
        for (; next_enq < 3 && next_enq < total_steps; ++next_enq) enq_slot(next_enq);
        int ds_seen = -2;
        while (ds_seen < -1) { sm2lm_off(ds_off, ds_v, 32); ds_seen = ds_v[0]; }
        for (; next_enq < 4 && next_enq < total_steps; ++next_enq) enq_slot(next_enq);

        for (int s = 0; s < total_steps; ++s) {
            if (s + 1 < total_steps) {
                float expect = (float)(base_tag + s + 2);
                while (1) {
                    float cur = 0.0f;
                    __asm__ __volatile__("" ::: "memory");
                    if (cid == 0) dma0_ldmax(cur); else dma1_ldmax(cur);
                    __asm__ __volatile__("" ::: "memory");
                    if (cur >= expect) break;
                }
            } else {
                xfence();
            }
            dm_v[0] = s;
            lm2sm_off(dm_v, dm_off, 32);
            if (next_enq < total_steps) {
                if (next_enq > ds_seen + 4) { sm2lm_off(ds_off, ds_v, 32); ds_seen = ds_v[0]; }
                while (next_enq < total_steps && next_enq <= ds_seen + 4) enq_slot(next_enq++);
                while (next_enq < total_steps && next_enq <= s + 2) {
                    sm2lm_off(ds_off, ds_v, 32); ds_seen = ds_v[0];
                    if (next_enq <= ds_seen + 4) enq_slot(next_enq++);
                }
            }
        }
        xfence_unlock(dev);

}

template<bool down>
static __device__ __attribute__((noinline)) void pp4_shuffle(int cid, int my_tiles, int kb, int has_ws) {
        const int total_steps = down ? 96 : 172;
        const int chunk = down ? 928 : 1024;
        const int my = cid - 3, dev = (my == 0) ? DS_0 : DS_1;
        const unsigned int dm_off = (unsigned int)(my * 128 + 0);
        const unsigned int ds_off = (unsigned int)(my * 128 + 64);
        __local__ __attribute__((aligned(64))) int32_t dm_v[16], ds_v[16], mac_v[16];
        xfence_lock(dev);
        const int half_b = (kb + 1) / 2;
        const int l2_base = 98304;
        const int aux_off = 98304 + ((half_b * 32 + 63) & ~63);
        ds_shuffle_cfg_datatype(DS_INT8); ds_shuffle_cfg_blkx(0); ds_cfg_output_bank(NBANKS);
        if (my == 0) {
            int rem_bytes = half_b * 32, off_b = 0;
            while (rem_bytes > 0) {
                int ch = (rem_bytes > 1024) ? 1024 : rem_bytes;
                ds_shuffle_batch(&((v32i8 *)0)[off_b][0], (int8_t *)(l2_base + off_b), ch, DS_L1D);
                off_b += ch; rem_bytes -= ch;
            }
            if (has_ws) {
                ds_shuffle_cfg_datatype(DS_FP32); ds_shuffle_cfg_blkx(16);
                ds_shuffle_coa(down ? 64 : 2 * my_tiles * 4, &((v16f32 *)0)[2496][0], (float *)aux_off, DS_L1E);
            }
        } else {
            int rem_bytes = (kb - half_b) * 32, off_b = 0;
            while (rem_bytes > 0) {
                int ch = (rem_bytes > 1024) ? 1024 : rem_bytes;
                ds_shuffle_batch(&((v32i8 *)0)[half_b * 32 + off_b][0], (int8_t *)(l2_base + off_b), ch, DS_L1D);
                off_b += ch; rem_bytes -= ch;
            }
        }
        xfence();
        ds_v[0] = -1; lm2sm_off(ds_v, ds_off, 32);


        ds_shuffle_cfg_datatype(DS_INT8); ds_shuffle_cfg_blkx(chunk); ds_cfg_output_bank(NBANKS);
        int dm_seen = -1, mac_seen = -1;
        for (int s = 0; s < total_steps; ++s) {
            while (dm_seen < s) { sm2lm_off(dm_off, dm_v, 32); dm_seen = dm_v[0]; }
            while (s >= 16 && mac_seen < s - 16) { sm2lm_off(256u, mac_v, 32); mac_seen = mac_v[0]; }
            const int l2_off = (s & 3) * 32768, l1_base = (s & 15) * 2048;

            ds_shuffle_batch(&((v32i8 *)0)[l1_base][my], (int8_t *)l2_off, chunk, DS_L1W);
            ds_shuffle_batch(&((v32i8 *)0)[l1_base + chunk][my], (int8_t *)(l2_off + 16 * chunk), chunk, DS_L1W);
            xfence();
            ds_v[0] = s; lm2sm_off(ds_v, ds_off, 32);
        }
        xfence_unlock(dev);

}

static inline __device__ void pp4_wait_mac(int last) {
    __local__ __attribute__((aligned(64))) int32_t seen[16];
    do { sm2lm_off(256u, seen, 32); } while (seen[0] < last);
}
