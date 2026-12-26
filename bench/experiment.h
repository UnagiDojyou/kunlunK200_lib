#pragma once
#include <kunlun/k200.h>
#include <cstdlib>

// Bench-only adapter. The library sees typed selectors, never environment keys.
inline const char * k200_experiment(kunlun::ExecutionOption key) {
    using E = kunlun::ExecutionOption;
    switch (key) {
        case E::q4_gate_up_pair: return std::getenv("K200_TEST_Q4_GATE_UP_PAIR");
        case E::profile_phase: return std::getenv("K200_TEST_PROFILE_PHASE");
        case E::attention_prep: return std::getenv("K200_TEST_ATTENTION_PREP");
        case E::attention_softmax: return std::getenv("K200_TEST_ATTENTION_SOFTMAX");
        case E::broadcast_vector: return std::getenv("K200_TEST_BROADCAST_VECTOR");
        case E::flash_decoding: return std::getenv("K200_TEST_FLASH_DECODING");
        case E::flash_decoding_fixed_keys: return std::getenv("K200_TEST_FLASH_DECODING_FIXED_KEYS");
        case E::flash_decoding_layout: return std::getenv("K200_TEST_FLASH_DECODING_LAYOUT");
        case E::flash_decoding_work: return std::getenv("K200_TEST_FLASH_DECODING_WORK");
        case E::flash_kq: return std::getenv("K200_TEST_FLASH_KQ");
        case E::flash_kv: return std::getenv("K200_TEST_FLASH_KV");
        case E::flash_kv_dma: return std::getenv("K200_TEST_FLASH_KV_DMA");
        case E::flash_kv_max: return std::getenv("K200_TEST_FLASH_KV_MAX");
        case E::flash_kv_max_prefill: return std::getenv("K200_TEST_FLASH_KV_MAX_PREFILL");
        case E::flash_online: return std::getenv("K200_TEST_FLASH_ONLINE");
        case E::flash_pipeline: return std::getenv("K200_TEST_FLASH_PIPELINE");
        case E::flash_pipeline_buffer: return std::getenv("K200_TEST_FLASH_PIPELINE_BUFFER");
        case E::gemv: return std::getenv("K200_TEST_GEMV");
        case E::large_pp: return std::getenv("K200_TEST_LARGE_PP");
        case E::q4_dma_addr32: return std::getenv("K200_TEST_Q4_DMA_ADDR32");
        case E::q4_gemm_owners: return std::getenv("K200_TEST_Q4_GEMM_OWNERS");
        case E::q4_mac_dma: return std::getenv("K200_TEST_Q4_MAC_DMA");
        case E::q4_nmajor: return std::getenv("K200_TEST_Q4_NMAJOR");
        case E::q6_k_legacy: return std::getenv("K200_TEST_Q6_K_LEGACY");
        default: return nullptr;
    }
}
