#pragma once

// H16 uses the 144-byte prefix. H32 reads the full descriptor.
// Position, aligned length and flags are launch arguments.
struct FusedRopeFaCfg {
    uint64_t act_q, act_s, q_f32, q_in, k_in, v_in;
    uint64_t k_cache, v_cache, peaks, cos_sin_tab, mask_row, scratch;
    uint64_t sig_ktbl, sig_btbl, pos_ptr;
    int32_t  reserved0[2], kv_stride_elems, reserved1;
    float    scale;
    int32_t  reserved2[3];
    uint64_t tags;
};
static_assert(sizeof(FusedRopeFaCfg) == 160, "FusedRopeFaCfg layout mismatch");
