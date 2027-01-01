#include <stddef.h>
#include <stdint.h>
extern "C" uint64_t ink_cuda_top(const float *, size_t, uint64_t, float *,
                                 size_t) {
  return UINT32_MAX;
}
extern "C" uint64_t ink_cuda_delta(float *, size_t, const float *, size_t,
                                   float *, size_t, uint64_t, float *, size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_embed(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_embed_dev() { return 0; }
extern "C" uint64_t ink_gpu_combine(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_write_back(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_write_back_add(uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_wb_combine(uint64_t, uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_wb_combine2(uint64_t, uint64_t, uint64_t,
                                        uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_wb_add_combine(uint64_t, uint64_t, uint64_t,
                                           uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mv(uint64_t, uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mv_act(uint64_t, uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_mv_rec(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_mv_attn(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_mv_moe_in(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_conv_norm(uint64_t, uint64_t, uint64_t, uint64_t,
                                      uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_conv_norm_qkv(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_delta_step(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_gated_norm(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_attention_dsa(uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_attention_dsa_dev(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_act_ffn(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_route_step(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_moe_experts(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_shared_ffn_async(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_aux_join() { return 0; }
extern "C" uint64_t ink_gpu_add_bf(uint64_t, uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_argmax() { return UINT32_MAX; }
extern "C" uint64_t ink_gpu_argmax_masked(uint64_t) { return UINT32_MAX; }
extern "C" uint64_t ink_gpu_select_dev() { return 0; }
extern "C" uint64_t ink_gpu_sync() { return 0; }

extern "C" uint64_t ink_gpu_graphs_enabled() { return 0; }
extern "C" uint64_t ink_gpu_has_graph(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_capture_begin(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_capture_end(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_replay_step(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_replay_step_select(uint64_t, uint64_t, uint64_t,
                                               uint64_t) {
  return UINT32_MAX;
}

extern "C" uint64_t ink_gpu_batch_cap() { return 0; }
extern "C" uint64_t ink_gpu_batch_begin(uint64_t, const uint32_t *, size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_combine(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_combine_last(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_write_back(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_write_back_add(uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_wb_combine(uint64_t, uint64_t, uint64_t,
                                         uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_wb_combine2(uint64_t, uint64_t, uint64_t,
                                          uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_wb_add_combine(uint64_t, uint64_t, uint64_t,
                                             uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_mm(uint64_t, uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_mm_rec(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_mm_attn(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_conv_norm(uint64_t, uint64_t, uint64_t, uint64_t,
                                        uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_b_conv_norm_qkv(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_delta(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_gated_norm(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_attention_dsa(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_act_ffn(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_route(uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_moe_experts(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_b_shared_ffn_async(uint64_t) { return 0; }

extern "C" uint64_t ink_gpu_mtp_enabled() { return 0; }
extern "C" uint64_t ink_gpu_mtp_loaded() { return 0; }
extern "C" uint64_t ink_gpu_mtp_prefill_sync(uint64_t, const uint32_t *,
                                             size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mtp_step_sync(uint64_t, uint64_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mtp_draft(uint64_t, uint64_t, const uint32_t *,
                                      size_t, uint64_t, uint64_t, uint64_t,
                                      uint64_t, uint64_t, uint32_t *, size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_verify_select(uint64_t, const uint32_t *, size_t,
                                          const uint64_t *, size_t,
                                          const uint64_t *, size_t, uint64_t *,
                                          size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_verify_commit(uint64_t, uint64_t, uint64_t,
                                          uint64_t, uint64_t, const uint32_t *,
                                          size_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mtp_record_round(uint64_t, uint64_t) { return 0; }
extern "C" uint64_t ink_gpu_mtp_q_reset() { return 1; }
extern "C" uint64_t ink_gpu_mtp_q_has() { return 0; }
extern "C" uint64_t ink_gpu_mtp_q_pop() { return UINT32_MAX; }
extern "C" uint64_t ink_gpu_mtp_q_set(const uint64_t *, size_t, uint64_t,
                                      const uint32_t *, size_t, uint64_t) {
  return 0;
}
extern "C" uint64_t ink_gpu_mtp_q_get_sync(uint64_t *, size_t, uint32_t *,
                                           size_t) {
  return 0;
}
