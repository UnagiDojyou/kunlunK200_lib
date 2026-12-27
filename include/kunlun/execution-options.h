#pragma once

#include <map>
#include <string>

namespace kunlun {

// Numerical tests explicitly bind values in the calling thread. The only
// callback supplies diagnostic phase names. It cannot select a kernel.
enum class ExecutionOption {
    attention_prep,
    attention_softmax,
    broadcast_vector,
    flash_decoding,
    flash_kq,
    flash_kv_dma,
    flash_kv_max,
    flash_online,
    flash_pipeline,
    gemv,
    get_rows,
    get_rows_f32,
    profile_phase,
    prune_inactive_mixed,
    q4_act_share,
    q4_gemm_owners,
    q4_mac_dma,
    q4_nmajor,
    q6_k_legacy,
    q6_k_sdnn,
    xdnn_swiglu,
};
class OptionScope {
    friend const char * execution_option(ExecutionOption);
    OptionScope * previous_;
    std::map<ExecutionOption, std::string> values_;
    const char * (*phase_)();
public:
    explicit OptionScope(const char * (*phase)() = nullptr);
    ~OptionScope();
    OptionScope(const OptionScope &) = delete;
    OptionScope & operator=(const OptionScope &) = delete;
    static void set(ExecutionOption key, const char * value);
};
const char * execution_option(ExecutionOption key);

} // namespace kunlun
