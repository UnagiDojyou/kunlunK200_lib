// Optional scoped overrides for numerical experiments. A normal caller
// never installs a reader. No device or model layout decision uses it.
enum class ExecutionOption {
    attention_prep,
    attention_softmax,
    broadcast_vector,
    flash_decoding,
    flash_decoding_chunks,
    flash_decoding_fixed_keys,
    flash_decoding_layout,
    flash_decoding_work,
    flash_kq,
    flash_kv,
    flash_kv_dma,
    flash_kv_max,
    flash_kv_max_prefill,
    flash_online,
    flash_pipeline,
    flash_pipeline_buffer,
    gemv,
    get_rows,
    get_rows_f32,
    large_pp,
    profile_phase,
    prune_inactive_mixed,
    q4_act_share,
    q4_dma_addr32,
    q4_gate_up_pair,
    q4_gemm_owners,
    q4_gemv_sum_fast,
    q4_mac_dma,
    q4_nmajor,
    q6_k_legacy,
    q6_k_sdnn,
    rms_norm,
    xdnn_swiglu,
};
using OptionReader = const char * (*)(ExecutionOption);
class OptionScope {
    OptionReader previous_;
public:
    explicit OptionScope(OptionReader read);
    ~OptionScope();
    OptionScope(const OptionScope &) = delete;
    OptionScope & operator=(const OptionScope &) = delete;
};
const char * execution_option(ExecutionOption key);
