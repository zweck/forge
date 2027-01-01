// GPU-resident CUDA backend for the Blood NemoChonk inference engine.
// Owns device weight slabs, activation buffers, batched prefill buffers,
// recurrent/KV state, device prefix snapshots, 2-stream CUDA Graph DAGs,
// cuBLASLt fixed-K-order BF16 GEMM, coalesced BF16/MXFP4 WMMA Tensor Core MoE,
// vectorized GDP3 recurrence, and fast FP32 DSA attention. Blood drives the
// 40-block graph, batched prefill chunking, CUDA Graph capture/replay,
// reasoning budget policy, bare-code automaton, and exact prefix reuse checks.
#include "expert_host.h"
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdlib>
#include <set>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <unordered_map>
#include <vector>

using namespace nvcuda;

namespace {

constexpr size_t kSlots = 151552; // 74 * 2048 (0..71 main + TAIL + 73 MTP)
constexpr size_t kTail = 147456;
constexpr size_t kMtpBase = 73 * 2048; // 149504 (mtp_layers.0 + mtp_norm* + mtp_linear)
constexpr uint32_t kMaxMtpDepth = 4;
constexpr uint32_t kVerifyMax = 5; // 1 + kMaxMtpDepth
constexpr size_t kDim = 3072;
constexpr size_t kVocab = 262144;
constexpr size_t kMaxContext = 65536;
constexpr uint32_t kDsaTopK = 2048;
constexpr uint32_t kIxHeads = 4;
constexpr uint32_t kIxDim = 128;
constexpr size_t kIxMaxScoresBytes = 32ULL * 1024 * 1024;
constexpr float kIxWScale = 0.04419417382415922f; // 1 / sqrt(4 * 128)
constexpr size_t kRecLayers = 32;
constexpr size_t kKvLayers = 8;
constexpr size_t kHistory = 50688;
[[maybe_unused]] constexpr size_t kMatrix = 196608; // 24 * 128 * 64
constexpr size_t kStride = 247296;                  // 50688 + 196608
constexpr size_t kKvBase = kRecLayers * kStride;    // 7913472
constexpr size_t kAlign = 256;
constexpr size_t kSlabBytes = 2ULL * 1024 * 1024 * 1024; // 2 GiB slabs
constexpr size_t kStageBytes = 32ULL * 1024 * 1024;      // 32 MiB pinned staging
constexpr size_t kMaxPrefillCap = 4096;
constexpr uint32_t kMoeTileToks = 64; // PTX mma BN=64 tokens per expert tile
constexpr uint32_t kRecInCols = 18528; // Q(3072)+K(9216)+V(4608)+G(1536)+B(72)+D(24)
constexpr uint32_t kAttnInCols = 4608; // Q(4096)+K(256)+V(256)
constexpr uint32_t kAttnSplits = 32;   // FlashDecoding split-K partitions (16 heads x 32 = 512 CTAs)
constexpr uint32_t kKindBf16 = 0;
constexpr uint32_t kKindF32 = 1;
constexpr uint32_t kKindMxfp4 = 2;
constexpr uint32_t kKindFp8 = 3; // On-upload per-row FP8 E4M3FN dense weights
constexpr size_t kFp8DeqMainBytes =
    static_cast<size_t>(kRecInCols) * kDim * sizeof(uint16_t);
constexpr size_t kFp8DeqAuxBytes = 4096ULL * kDim * sizeof(uint16_t);

constexpr uint64_t kBufX = 0;
constexpr uint64_t kBufY = 1;
constexpr uint64_t kBufUpdate = 2;
constexpr uint64_t kBufShortcut = 3;
[[maybe_unused]] constexpr uint64_t kBufRouted = 4;
constexpr uint64_t kBufQ = 5;
constexpr uint64_t kBufK = 6;
constexpr uint64_t kBufV = 7;
constexpr uint64_t kBufAttnY = 8;
constexpr uint64_t kBufBeta = 9;
constexpr uint64_t kBufDecay = 10;
constexpr uint64_t kBufGate = 11;
constexpr uint64_t kBufFfnH = 12;
constexpr uint64_t kBufRouterZ = 13;
constexpr uint64_t kBufLow = 14;
constexpr uint64_t kBufAccum = 15;
constexpr uint64_t kBufHidden = 16;
constexpr uint64_t kBufLogits = 17;
constexpr size_t kNumBufs = 18;
constexpr size_t kNumPrefillBufs = 16; // 0..15 (BUF_X .. BUF_ACCUM)

constexpr size_t kBufElems[kNumBufs] = {
    9216,   // 0  BUF_X (3 * 3072)
    3072,   // 1  BUF_Y
    3072,   // 2  BUF_UPDATE
    3072,   // 3  BUF_SHORTCUT
    3072,   // 4  BUF_ROUTED
    4096,   // 5  BUF_Q
    9216,   // 6  BUF_K
    4608,   // 7  BUF_V
    4096,   // 8  BUF_ATTN_Y
    72,     // 9  BUF_BETA
    24,     // 10 BUF_DECAY
    1536,   // 11 BUF_GATE
    12288,  // 12 BUF_FFN_H
    512,    // 13 BUF_ROUTER_Z
    768,    // 14 BUF_LOW
    768,    // 15 BUF_ACCUM
    3072,   // 16 BUF_HIDDEN
    262144, // 17 BUF_LOGITS
};

// (BF16 mirrors for batched prefill are managed directly via persistent & phase-aliased arenas)

struct HostView {
  const uint8_t *data;
  const uint8_t *scale;
  size_t rows;
  size_t cols;
  unsigned kind; // 0 BF16, 1 FP32, 2 MXFP4
};

struct DevView {
  const uint8_t *data;
  const uint8_t *scale;
  uint32_t rows;
  uint32_t cols;
  uint32_t kind;
  uint32_t pad;
};

struct Pick {
  float score;
  uint32_t token;
};

struct MaskedPick {
  Pick masked;
  Pick raw;
  uint32_t bad;
  uint32_t pad;
};

struct DevStepParams {
  uint32_t token;
  uint32_t pos;
  uint32_t ban_mask;
  uint32_t use_masked;
};

struct UniqueExpert {
  uint32_t eid;
  uint32_t count;
  uint8_t tok[kVerifyMax];
  uint8_t pair[kVerifyMax];
};

struct DevMtpParams {
  uint32_t sync_pos;
  uint32_t n_sync;
  uint32_t depth;
  uint32_t ban_mask0;
  uint32_t ban_mask_next;
  uint32_t use_masked;
  uint32_t h_from_last;
  uint32_t sync_toks[kVerifyMax];
};

struct DevVerifyParams {
  uint32_t pos;
  uint32_t width;
  uint32_t tokens[kVerifyMax];
  uint32_t ban_mask[kVerifyMax];
  uint32_t use_masked[kVerifyMax];
};

struct WorkTile {
  uint32_t eid;
  uint32_t start;
  uint32_t len;
};

struct LtAlgoEntry {
  bool valid = false;
  cublasLtMatmulAlgo_t algo{};
};

struct GpuSnap {
  uint8_t *base = nullptr; // single allocation: [rec_f32 | kv_bf16 | ix_bf16 | (opt mtp_kv | mtp_ix | mtp_h_last)]
  float *d_rec = nullptr;
  uint16_t *d_kv = nullptr;
  uint16_t *d_ix = nullptr;
  uint16_t *d_mtp_kv = nullptr;
  uint16_t *d_mtp_ix = nullptr;
  uint16_t *d_mtp_h_last = nullptr;
  bool has_mtp = false;
  size_t prefix_len = 0;
  size_t total_bytes = 0;
};

struct EngineState {
  HostView h_bank[kSlots];
  DevView h_dev_bank[kSlots];
  DevView *d_bank = nullptr;

  std::vector<uint8_t *> slabs;

  // Single-token decode buffers & BF16 mirrors (0..16; 17=logits has no mirror)
  float *d_bufs[kNumBufs] = {};
  uint16_t *d_buf_bf16[kNumBufs] = {};
  float *d_buf_arena = nullptr;
  uint16_t *d_buf_bf16_arena = nullptr;
  uint32_t *d_expert_ids = nullptr;
  float *d_expert_mass = nullptr;
  uint16_t *d_moe_h_bf16 = nullptr; // 10 * 4096
  float *d_moe_tmp = nullptr;       // 10 * 768
  Pick *d_top_parts = nullptr;      // 257
  Pick *h_winner = nullptr;         // pinned 8B
  uint32_t *d_vocab_meta = nullptr; // kVocab u32 bare-code flags
  MaskedPick *d_mtop_parts = nullptr; // 257
  MaskedPick *h_mwinner = nullptr;    // pinned 24B
  DevStepParams *d_step_params = nullptr;
  bool vocab_meta_loaded = false;

  // Batched prefill buffers (T <= prefill_cap; persistent BF16 + phase-aliased work arena)
  size_t prefill_cap = 0;
  uint32_t batch_t = 0;
  uint32_t batch_pos = 0;
  uint32_t *d_batch_tokens = nullptr;
  uint16_t *d_pb_persist_arena = nullptr;
  uint16_t *d_pb_x = nullptr;        // cap * 9216
  uint16_t *d_pb_y = nullptr;        // cap * 3072
  uint16_t *d_pb_shortcut = nullptr; // cap * 3072
  uint16_t *d_pb_update = nullptr;   // cap * 3072
  uint16_t *d_pb_routed = nullptr;   // cap * 3072

  uint8_t *d_pwork_arena = nullptr;
  size_t pwork_arena_bytes = 0;

  // Recurrent overlay (inside d_pwork_arena)
  uint16_t *d_prec_in_bf16 = nullptr;   // cap * 18528
  float *d_pconv_dq = nullptr;          // 24 * cap * 128 (head-major)
  float *d_pconv_dk = nullptr;          // 24 * cap * 3 * 128 (head-major)
  float *d_pconv_dv = nullptr;          // 24 * cap * 3 * 64 (head-major)
  float4 *d_pdelta_db = nullptr;        // 24 * cap (d_val, b0, b1, b2)
  float *d_pattny_rec_f32 = nullptr;    // cap * 1536
  uint16_t *d_pattny_rec_bf16 = nullptr;// cap * 1536

  // Attention + DSA overlay (inside d_pwork_arena)
  uint16_t *d_pattn_qkv_bf16 = nullptr;  // cap * 4608
  uint16_t *d_pattny_attn_bf16 = nullptr;// cap * 4096
  float *d_pix_k_raw = nullptr;          // cap * 128
  uint16_t *d_pix_qn_bf16 = nullptr;     // cap * 3072
  uint16_t *d_pix_q_bf16 = nullptr;      // cap * 512
  float *d_pix_w = nullptr;              // cap * 4
  uint32_t *d_ptopk_idx = nullptr;       // cap * kDsaTopK
  float *d_pix_scores = nullptr;         // ix_chunk_cap * context_size

  // MoE + FFN overlay (inside d_pwork_arena; shared FFN + routed MoE disjoint)
  uint16_t *d_pffnh_bf16 = nullptr;      // cap * 12288
  float *d_prouter_z = nullptr;          // cap * 512
  uint16_t *d_plow_bf16 = nullptr;       // cap * 768
  uint16_t *d_paccum_bf16 = nullptr;     // cap * 768
  uint32_t *d_pexpert_ids = nullptr;     // max_pairs
  float *d_pexpert_mass = nullptr;       // max_pairs
  uint16_t *d_pmoe_h_bf16 = nullptr;     // max_pairs * 4096
  uint16_t *d_pmoe_tmp_bf16 = nullptr;   // max_pairs * 768
  uint32_t *d_sorted_tok = nullptr;      // max_pairs
  uint32_t *d_sorted_pair = nullptr;     // max_pairs
  WorkTile *d_tiles = nullptr;           // max_tiles
  uint32_t *d_num_tiles = nullptr;       // 1
  size_t max_tiles_cap = 0;

  uint16_t *d_pb_attny_active = nullptr;

  // cuBLASLt handle, workspaces & fixed-K-order algorithm cache
  cublasLtHandle_t lt_handle = nullptr;
  cublasLtMatmulDesc_t lt_op_desc = nullptr;
  void *d_lt_ws_main = nullptr;
  void *d_lt_ws_aux = nullptr;
  size_t lt_ws_bytes = 0;
  std::unordered_map<uint64_t, LtAlgoEntry> lt_algos;

  // Streams, events & CUDA Graphs (0 = step, 1 = step + lm_head + select_dev)
  cudaStream_t stream = nullptr;
  cudaStream_t aux_stream = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
  bool graphs_enabled = true;
  bool capturing = false;
  cudaGraphExec_t graph_exec[2] = {nullptr, nullptr};

  // Recurrent + BF16 KV + BF16 DSA Indexer state & compact prefix snapshots
  float *d_rec_state = nullptr;
  uint16_t *d_kv_cache = nullptr; // kKvLayers * context_size * kv_words
  uint16_t *d_ix_cache = nullptr; // kKvLayers * context_size * 128 BF16
  size_t context_size = 0;
  size_t state_elems = 0; // exported FP32 layout: kKvBase + 8 * context_size * 512
  size_t ix_chunk_cap = 0;

  // DSA Lightning Indexer & FlashDecoding split-K scratch (single-token decode)
  float *d_ix_k_raw = nullptr;     // 128
  float *d_ix_w = nullptr;         // 4
  uint16_t *d_ix_qn_bf16 = nullptr;// 3072
  float *d_ix_q = nullptr;         // 512
  float *d_ix_scores = nullptr;    // context_size
  uint32_t *d_topk_idx = nullptr;  // kDsaTopK (2048)
  float *d_attn_split_out = nullptr;   // 16 * kAttnSplits * 256
  float2 *d_attn_split_ml = nullptr;   // 16 * kAttnSplits (max, sum)

  // Optional on-upload FP8 dense weights mode (BF16 dequant scratch for prefill)
  bool dense_fp8_requested = false;
  bool dense_fp8_active = false;
  uint16_t *d_fp8_deq_main = nullptr;
  uint16_t *d_fp8_deq_aux = nullptr;
  size_t fp8_deq_main_bytes = 0;
  size_t fp8_deq_aux_bytes = 0;

  // Optional native MTP speculative decoding & W=2..5 verify engine
  int mtp_depth_requested = 0;
  int mtp_depth_active = 0;
  bool mtp_weights_loaded = false;
  uint32_t mtp_pos = 0;
  uint16_t *d_mtp_kv_cache = nullptr; // context_size * kv_words
  uint16_t *d_mtp_ix_cache = nullptr; // context_size * 128 BF16
  uint16_t *d_mtp_h_last = nullptr;   // kDim BF16
  uint8_t *d_verify_arena = nullptr;
  size_t verify_arena_bytes = 0;

  // Sub-pointers inside d_verify_arena (allocated only when mtp_weights_loaded)
  uint16_t *d_mtp_cat_bf16 = nullptr;   // kVerifyMax * 6144
  float *d_mtp_res_f32 = nullptr;       // kVerifyMax * 3072
  uint16_t *d_mtp_res_bf16 = nullptr;   // kVerifyMax * 3072
  uint16_t *d_mtp_h_ping = nullptr;     // 3072
  uint16_t *d_mtp_h_pong = nullptr;     // 3072
  uint16_t *d_mtp_sync_h = nullptr;     // kVerifyMax * 3072
  uint32_t *d_mtp_draft_ids = nullptr;  // kMaxMtpDepth
  DevMtpParams *d_mtp_params = nullptr;
  DevVerifyParams *d_verify_params = nullptr;

  float *d_v_x = nullptr;               // kVerifyMax * 9216
  float *d_v_y = nullptr;               // kVerifyMax * 3072
  uint16_t *d_v_y_bf16 = nullptr;       // kVerifyMax * 3072
  float *d_v_update = nullptr;          // kVerifyMax * 3072
  float *d_v_shortcut = nullptr;        // kVerifyMax * 3072
  uint16_t *d_v_shortcut_bf16 = nullptr;// kVerifyMax * 3072
  float *d_v_routed = nullptr;          // kVerifyMax * 3072
  float *d_v_q = nullptr;               // kVerifyMax * 4096
  float *d_v_k = nullptr;               // kVerifyMax * 9216
  float *d_v_v = nullptr;               // kVerifyMax * 4608
  float *d_v_attny = nullptr;           // kVerifyMax * 4096
  uint16_t *d_v_attny_bf16 = nullptr;   // kVerifyMax * 4096
  float *d_v_beta = nullptr;            // kVerifyMax * 72
  float *d_v_decay = nullptr;           // kVerifyMax * 24
  float *d_v_gate = nullptr;            // kVerifyMax * 1536
  float *d_v_ffnh = nullptr;            // kVerifyMax * 12288
  uint16_t *d_v_ffnh_bf16 = nullptr;    // kVerifyMax * 12288
  float *d_v_router_z = nullptr;        // kVerifyMax * 512
  float *d_v_low = nullptr;             // kVerifyMax * 768
  uint16_t *d_v_low_bf16 = nullptr;     // kVerifyMax * 768
  float *d_v_accum = nullptr;           // kVerifyMax * 768
  uint16_t *d_v_accum_bf16 = nullptr;   // kVerifyMax * 768
  float *d_v_hidden = nullptr;          // kVerifyMax * 3072
  uint16_t *d_v_hidden_bf16 = nullptr;  // kVerifyMax * 3072
  float *d_v_ix_k_raw = nullptr;        // kVerifyMax * 128
  float *d_v_ix_w = nullptr;            // kVerifyMax * 4
  uint16_t *d_v_ix_qn_bf16 = nullptr;   // kVerifyMax * 3072
  float *d_v_ix_q = nullptr;            // kVerifyMax * 512
  float *d_v_ix_scores = nullptr;       // kVerifyMax * context_size
  uint32_t *d_v_topk_idx = nullptr;     // kVerifyMax * kDsaTopK
  float *d_v_attn_split_out = nullptr;  // kVerifyMax * 16 * kAttnSplits * 256
  float2 *d_v_attn_split_ml = nullptr;  // kVerifyMax * 16 * kAttnSplits
  uint32_t *d_v_expert_ids = nullptr;   // kVerifyMax * 10
  float *d_v_expert_mass = nullptr;     // kVerifyMax * 10
  uint16_t *d_v_moe_h_bf16 = nullptr;   // kVerifyMax * 10 * 4096
  float *d_v_moe_tmp = nullptr;         // kVerifyMax * 10 * 768
  UniqueExpert *d_v_unique_experts = nullptr; // kVerifyMax * 10
  uint32_t *d_v_num_unique = nullptr;   // 1
  MaskedPick *d_v_mtop_parts = nullptr; // kVerifyMax * 256
  MaskedPick *d_v_mtop_out = nullptr;   // kVerifyMax
  float *d_v_rec_k = nullptr;           // 32 * kVerifyMax * 9216
  float *d_v_rec_v = nullptr;           // 32 * kVerifyMax * 4608
  float *d_v_rec_beta = nullptr;        // 32 * kVerifyMax * 72
  float *d_v_rec_decay = nullptr;       // 32 * kVerifyMax * 24
  uint16_t *d_v_conv_raw = nullptr;     // 32 * kVerifyMax * 16896

  uint32_t *h_mtp_draft_ids = nullptr;  // pinned kMaxMtpDepth
  MaskedPick *h_v_mwinner = nullptr;    // pinned kVerifyMax
  uint8_t *d_draft_lm_w = nullptr;      // optional FP8 shortlist [draft_vocab, 3072]
  float *d_draft_lm_s = nullptr;        // [draft_vocab]
  uint32_t *d_draft_lut = nullptr;      // [draft_vocab]
  uint32_t draft_vocab = 0;

  cudaGraphExec_t mtp_draft_graph[kMaxMtpDepth + 1] = {};
  cudaGraphExec_t verify_graph[kVerifyMax + 1] = {};
  uint64_t mtp_stat_rounds = 0;
  uint64_t mtp_stat_drafted = 0;
  uint64_t mtp_stat_accepted = 0;
  uint64_t mtp_stat_verify_calls = 0;

  uint32_t mtp_q_len = 0;
  uint32_t mtp_q_idx = 0;
  uint32_t mtp_q_nsync = 0;
  uint32_t mtp_q_sync_pos = 0;
  uint64_t mtp_q_packed[kVerifyMax] = {};
  uint32_t mtp_q_sync_toks[kVerifyMax] = {};
  bool mtp_q_from_verify = false;

  std::unordered_map<uint64_t, GpuSnap> snapshots;
  uint64_t next_snap_id = 1;

  bool uploaded = false;
  bool error_sticky = false;

  // Telemetry
  uint64_t vram_weights_bytes = 0;
  uint64_t vram_state_bytes = 0;
  uint64_t vram_scratch_bytes = 0;
  uint64_t vram_snapshots_bytes = 0;
  uint64_t free_before_bytes = 0;
  uint64_t free_after_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t unique_buffers = 0;
  uint64_t bound_slots = 0;
};

static EngineState g;

static inline size_t align_up(size_t n, size_t a) {
  return (n + a - 1) & ~(a - 1);
}

static inline size_t data_nbytes(const HostView &v) {
  if (v.kind == 0)
    return v.rows * v.cols * 2;
  if (v.kind == 1)
    return v.rows * v.cols * 4;
  return v.rows * (v.cols / 2);
}

static inline size_t scale_nbytes(const HostView &v) {
  return v.kind == 2 ? v.rows * (v.cols / 32) : 0;
}

static inline bool check_cuda(cudaError_t rc, const char *where) {
  if (rc != cudaSuccess) {
    fprintf(stderr, "ink_gpu: %s failed: %s\n", where, cudaGetErrorString(rc));
    g.error_sticky = true;
    return false;
  }
  return true;
}

#include "expert_cache.cuh"

static void destroy_graphs() {
  for (int k = 0; k < 2; ++k) {
    if (g.graph_exec[k]) {
      cudaGraphExecDestroy(g.graph_exec[k]);
      g.graph_exec[k] = nullptr;
    }
  }
  for (uint32_t d = 0; d <= kMaxMtpDepth; ++d) {
    if (g.mtp_draft_graph[d]) {
      cudaGraphExecDestroy(g.mtp_draft_graph[d]);
      g.mtp_draft_graph[d] = nullptr;
    }
  }
  for (uint32_t w = 0; w <= kVerifyMax; ++w) {
    if (g.verify_graph[w]) {
      cudaGraphExecDestroy(g.verify_graph[w]);
      g.verify_graph[w] = nullptr;
    }
  }
}

// ---------------- Device math helpers ----------------

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7fffffffu) > 0x7f800000u)
    return 0x7fc0u;
  return static_cast<uint16_t>((b + 32767u + ((b >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_round(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7fffffffu) > 0x7f800000u)
    return __uint_as_float(0x7fc00000u);
  return __uint_as_float((b + 32767u + ((b >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float d_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float mxfp4_decode_f32(uint8_t nib,
                                                  uint8_t scale_byte) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  if (scale_byte == 255)
    return __uint_as_float(0x7fc00000u);
  float m = kMag[nib & 7];
  if (nib & 8)
    m = -m;
  float s = (scale_byte == 0)
                ? ldexpf(1.0f, -127)
                : __uint_as_float(static_cast<uint32_t>(scale_byte) << 23);
  return bf16_round(m * s);
}

// Pure-register MXFP4 -> FP32 nibble decode (zero smem, zero bank conflicts, bit-exact for sb in 2..252).
__device__ __forceinline__ float mxfp4_nib_f32_fast(uint32_t nib,
                                                    uint32_t base_exp_f32) {
  uint32_t m = nib & 7u;
  uint32_t sign = (nib & 8u) << 28;
  uint32_t adj = (m >= 2u) ? (m << 22) : 0u;
  return __uint_as_float((m != 0u) ? (sign | (base_exp_f32 + adj)) : sign);
}

__device__ __forceinline__ float mxfp4_reg_dot8(uint32_t p, uint8_t sb,
                                                uint4 xv, float acc) {
  float x0 = __uint_as_float((xv.x & 0xffffu) << 16);
  float x1 = __uint_as_float(xv.x & 0xffff0000u);
  float x2 = __uint_as_float((xv.y & 0xffffu) << 16);
  float x3 = __uint_as_float(xv.y & 0xffff0000u);
  float x4 = __uint_as_float((xv.z & 0xffffu) << 16);
  float x5 = __uint_as_float(xv.z & 0xffff0000u);
  float x6 = __uint_as_float((xv.w & 0xffffu) << 16);
  float x7 = __uint_as_float(xv.w & 0xffff0000u);
  if (__builtin_expect((uint32_t)(sb - 2) <= 250u, 1)) {
    uint32_t be = static_cast<uint32_t>(sb - 1u) << 23;
    acc = fmaf(mxfp4_nib_f32_fast(p & 15u, be), x0, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 4) & 15u, be), x1, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 8) & 15u, be), x2, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 12) & 15u, be), x3, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 16) & 15u, be), x4, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 20) & 15u, be), x5, acc);
    acc = fmaf(mxfp4_nib_f32_fast((p >> 24) & 15u, be), x6, acc);
    acc = fmaf(mxfp4_nib_f32_fast(p >> 28, be), x7, acc);
    return acc;
  }
  acc = fmaf(mxfp4_decode_f32(p & 15u, sb), x0, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 4) & 15u, sb), x1, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 8) & 15u, sb), x2, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 12) & 15u, sb), x3, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 16) & 15u, sb), x4, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 20) & 15u, sb), x5, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 24) & 15u, sb), x6, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 28) & 15u, sb), x7, acc);
  return acc;
}

__device__ __forceinline__ float mxfp4_row_dot_reg(const uint8_t *w_row,
                                                   const uint8_t *s_row,
                                                   const uint16_t *x_bf16,
                                                   uint32_t n, int lane) {
  float acc = 0.0f;
  if ((n & 255u) == 0) {
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w_row);
    const uint4 *x8 = reinterpret_cast<const uint4 *>(x_bf16);
    uint32_t nb = n >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
      uint32_t p = __ldg(w32 + b * 32 + lane);
      uint8_t sb = __ldg(s_row + b * 8 + (lane >> 2));
      uint4 xv = __ldg(x8 + b * 32 + lane);
      acc = mxfp4_reg_dot8(p, sb, xv, acc);
    }
    return warp_sum_f32(acc);
  }
  for (uint32_t j = 0; j < n; j += 32) {
    uint8_t sb = __ldg(s_row + (j >> 5));
    uint8_t byte = __ldg(w_row + (j >> 1) + (lane >> 1));
    uint8_t nib = (byte >> ((lane & 1) * 4)) & 15u;
    float xv = bf16_to_f32(__ldg(x_bf16 + j + lane));
    acc = fmaf(mxfp4_decode_f32(nib, sb), xv, acc);
  }
  return warp_sum_f32(acc);
}

__device__ __forceinline__ float mxfp4_lut_lane(int lane) {
  constexpr float kSigned[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kSigned[lane & 15];
}

__device__ __forceinline__ float mxfp4_shfl_dot8(uint32_t p, uint8_t sb,
                                                 float lut, uint4 xv,
                                                 float acc) {
  float m0 = __shfl_sync(0xffffffffu, lut, static_cast<int>(p & 15u));
  float m1 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 4) & 15u));
  float m2 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 8) & 15u));
  float m3 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 12) & 15u));
  float m4 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 16) & 15u));
  float m5 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 20) & 15u));
  float m6 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 24) & 15u));
  float m7 = __shfl_sync(0xffffffffu, lut, static_cast<int>(p >> 28));
  float x0 = __uint_as_float((xv.x & 0xffffu) << 16);
  float x1 = __uint_as_float(xv.x & 0xffff0000u);
  float x2 = __uint_as_float((xv.y & 0xffffu) << 16);
  float x3 = __uint_as_float(xv.y & 0xffff0000u);
  float x4 = __uint_as_float((xv.z & 0xffffu) << 16);
  float x5 = __uint_as_float(xv.z & 0xffff0000u);
  float x6 = __uint_as_float((xv.w & 0xffffu) << 16);
  float x7 = __uint_as_float(xv.w & 0xffff0000u);
  if (__builtin_expect((uint32_t)(sb - 2) <= 250u, 1)) {
    float sc = __uint_as_float(static_cast<uint32_t>(sb) << 23);
    acc = fmaf(m0 * sc, x0, acc);
    acc = fmaf(m1 * sc, x1, acc);
    acc = fmaf(m2 * sc, x2, acc);
    acc = fmaf(m3 * sc, x3, acc);
    acc = fmaf(m4 * sc, x4, acc);
    acc = fmaf(m5 * sc, x5, acc);
    acc = fmaf(m6 * sc, x6, acc);
    acc = fmaf(m7 * sc, x7, acc);
    return acc;
  }
  acc = fmaf(mxfp4_decode_f32(p & 15u, sb), x0, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 4) & 15u, sb), x1, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 8) & 15u, sb), x2, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 12) & 15u, sb), x3, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 16) & 15u, sb), x4, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 20) & 15u, sb), x5, acc);
  acc = fmaf(mxfp4_decode_f32((p >> 24) & 15u, sb), x6, acc);
  acc = fmaf(mxfp4_decode_f32(p >> 28, sb), x7, acc);
  return acc;
}

__device__ __forceinline__ void
mxfp4_row_dot2_reg(const uint8_t *w_row0, const uint8_t *s_row0,
                   const uint8_t *w_row1, const uint8_t *s_row1,
                   const uint16_t *x_bf16, uint32_t n, int lane, float &acc0,
                   float &acc1) {
  float a0 = 0.0f, a1 = 0.0f;
  float lut = mxfp4_lut_lane(lane);
  const uint32_t *w0_32 = reinterpret_cast<const uint32_t *>(w_row0);
  const uint32_t *w1_32 = reinterpret_cast<const uint32_t *>(w_row1);
  const uint4 *x8 = reinterpret_cast<const uint4 *>(x_bf16);
  uint32_t nb = n >> 8;
  for (uint32_t b = 0; b < nb; ++b) {
    uint32_t p0 = __ldg(w0_32 + b * 32 + lane);
    uint8_t sb0 = __ldg(s_row0 + b * 8 + (lane >> 2));
    uint32_t p1 = __ldg(w1_32 + b * 32 + lane);
    uint8_t sb1 = __ldg(s_row1 + b * 8 + (lane >> 2));
    uint4 xv = __ldg(x8 + b * 32 + lane);
    a0 = mxfp4_shfl_dot8(p0, sb0, lut, xv, a0);
    a1 = mxfp4_shfl_dot8(p1, sb1, lut, xv, a1);
  }
  acc0 = warp_sum_f32(a0);
  acc1 = warp_sum_f32(a1);
}

// ---------------- FP8 E4M3FN Device Helpers (hardware sm_89+, exact SW sm_86) ----------------

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __nv_half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half *>(&h));
#else
  uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
  uint32_t em = static_cast<uint32_t>(b) & 0x7fu;
  if (__builtin_expect(em == 0x7fu, 0))
    return __uint_as_float(0x7fc00000u);
  if (__builtin_expect(em >= 8u, 1))
    return __uint_as_float(s | ((em << 20) + 0x3c000000u));
  float v = static_cast<float>(em) * 0.001953125f;
  return __uint_as_float(s | __float_as_uint(v));
#endif
}

__device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __nv_half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h2));
#else
  return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 & 0xffu)),
                     fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 >> 8)));
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float fp8_dot8_f32(uint32_t w0, uint32_t w1,
                                              float x0, float x1, float x2,
                                              float x3, float x4, float x5,
                                              float x6, float x7, float acc) {
  float2 f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w0 & 0xffffu));
  float2 f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w0 >> 16));
  float2 f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w1 & 0xffffu));
  float2 f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w1 >> 16));
  acc = fmaf(f0.x, x0, acc);
  acc = fmaf(f0.y, x1, acc);
  acc = fmaf(f1.x, x2, acc);
  acc = fmaf(f1.y, x3, acc);
  acc = fmaf(f2.x, x4, acc);
  acc = fmaf(f2.y, x5, acc);
  acc = fmaf(f3.x, x6, acc);
  acc = fmaf(f3.y, x7, acc);
  return acc;
}

__device__ __forceinline__ float fp8_row_dot(const uint8_t *w_row,
                                             float row_scale,
                                             const uint16_t *x_bf16, uint32_t n,
                                             int lane) {
  float acc = 0.0f;
  uint32_t j = 0;
  for (; j + 512u <= n; j += 512u) {
    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(w_row + j) + lane);
    const uint4 *xp =
        reinterpret_cast<const uint4 *>(x_bf16 + j) + (lane << 1);
    uint4 xlo = __ldg(xp + 0);
    acc = fp8_dot8_f32(wv.x, wv.y,
                       __uint_as_float((xlo.x & 0xffffu) << 16),
                       __uint_as_float(xlo.x & 0xffff0000u),
                       __uint_as_float((xlo.y & 0xffffu) << 16),
                       __uint_as_float(xlo.y & 0xffff0000u),
                       __uint_as_float((xlo.z & 0xffffu) << 16),
                       __uint_as_float(xlo.z & 0xffff0000u),
                       __uint_as_float((xlo.w & 0xffffu) << 16),
                       __uint_as_float(xlo.w & 0xffff0000u), acc);
    uint4 xhi = __ldg(xp + 1);
    acc = fp8_dot8_f32(wv.z, wv.w,
                       __uint_as_float((xhi.x & 0xffffu) << 16),
                       __uint_as_float(xhi.x & 0xffff0000u),
                       __uint_as_float((xhi.y & 0xffffu) << 16),
                       __uint_as_float(xhi.y & 0xffff0000u),
                       __uint_as_float((xhi.z & 0xffffu) << 16),
                       __uint_as_float(xhi.z & 0xffff0000u),
                       __uint_as_float((xhi.w & 0xffffu) << 16),
                       __uint_as_float(xhi.w & 0xffff0000u), acc);
  }
  for (; j + 256u <= n; j += 256u) {
    uint2 wv = __ldg(reinterpret_cast<const uint2 *>(w_row + j) + lane);
    uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x_bf16 + j) + lane);
    acc = fp8_dot8_f32(wv.x, wv.y,
                       __uint_as_float((xv.x & 0xffffu) << 16),
                       __uint_as_float(xv.x & 0xffff0000u),
                       __uint_as_float((xv.y & 0xffffu) << 16),
                       __uint_as_float(xv.y & 0xffff0000u),
                       __uint_as_float((xv.z & 0xffffu) << 16),
                       __uint_as_float(xv.z & 0xffff0000u),
                       __uint_as_float((xv.w & 0xffffu) << 16),
                       __uint_as_float(xv.w & 0xffff0000u), acc);
  }
  for (; j < n; j += 32u) {
    float wv = fp8_e4m3_to_f32(__ldg(w_row + j + lane));
    float xv = bf16_to_f32(__ldg(x_bf16 + j + lane));
    acc = fmaf(wv, xv, acc);
  }
  return warp_sum_f32(acc) * row_scale;
}

__device__ __forceinline__ void
fp8_row_dot2(const uint8_t *w_row0, float scale0, const uint8_t *w_row1,
             float scale1, const uint16_t *x_bf16, uint32_t n, int lane,
             float &out0, float &out1) {
  float a0 = 0.0f, a1 = 0.0f;
  uint32_t j = 0;
  for (; j + 512u <= n; j += 512u) {
    uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(w_row0 + j) + lane);
    uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(w_row1 + j) + lane);
    const uint4 *xp =
        reinterpret_cast<const uint4 *>(x_bf16 + j) + (lane << 1);
    uint4 xlo = __ldg(xp + 0);
    float f0 = __uint_as_float((xlo.x & 0xffffu) << 16);
    float f1 = __uint_as_float(xlo.x & 0xffff0000u);
    float f2 = __uint_as_float((xlo.y & 0xffffu) << 16);
    float f3 = __uint_as_float(xlo.y & 0xffff0000u);
    float f4 = __uint_as_float((xlo.z & 0xffffu) << 16);
    float f5 = __uint_as_float(xlo.z & 0xffff0000u);
    float f6 = __uint_as_float((xlo.w & 0xffffu) << 16);
    float f7 = __uint_as_float(xlo.w & 0xffff0000u);
    a0 = fp8_dot8_f32(w0.x, w0.y, f0, f1, f2, f3, f4, f5, f6, f7, a0);
    a1 = fp8_dot8_f32(w1.x, w1.y, f0, f1, f2, f3, f4, f5, f6, f7, a1);
    uint4 xhi = __ldg(xp + 1);
    f0 = __uint_as_float((xhi.x & 0xffffu) << 16);
    f1 = __uint_as_float(xhi.x & 0xffff0000u);
    f2 = __uint_as_float((xhi.y & 0xffffu) << 16);
    f3 = __uint_as_float(xhi.y & 0xffff0000u);
    f4 = __uint_as_float((xhi.z & 0xffffu) << 16);
    f5 = __uint_as_float(xhi.z & 0xffff0000u);
    f6 = __uint_as_float((xhi.w & 0xffffu) << 16);
    f7 = __uint_as_float(xhi.w & 0xffff0000u);
    a0 = fp8_dot8_f32(w0.z, w0.w, f0, f1, f2, f3, f4, f5, f6, f7, a0);
    a1 = fp8_dot8_f32(w1.z, w1.w, f0, f1, f2, f3, f4, f5, f6, f7, a1);
  }
  for (; j + 256u <= n; j += 256u) {
    uint2 w0 = __ldg(reinterpret_cast<const uint2 *>(w_row0 + j) + lane);
    uint2 w1 = __ldg(reinterpret_cast<const uint2 *>(w_row1 + j) + lane);
    uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x_bf16 + j) + lane);
    float f0 = __uint_as_float((xv.x & 0xffffu) << 16);
    float f1 = __uint_as_float(xv.x & 0xffff0000u);
    float f2 = __uint_as_float((xv.y & 0xffffu) << 16);
    float f3 = __uint_as_float(xv.y & 0xffff0000u);
    float f4 = __uint_as_float((xv.z & 0xffffu) << 16);
    float f5 = __uint_as_float(xv.z & 0xffff0000u);
    float f6 = __uint_as_float((xv.w & 0xffffu) << 16);
    float f7 = __uint_as_float(xv.w & 0xffff0000u);
    a0 = fp8_dot8_f32(w0.x, w0.y, f0, f1, f2, f3, f4, f5, f6, f7, a0);
    a1 = fp8_dot8_f32(w1.x, w1.y, f0, f1, f2, f3, f4, f5, f6, f7, a1);
  }
  for (; j < n; j += 32u) {
    float xv = bf16_to_f32(__ldg(x_bf16 + j + lane));
    a0 = fmaf(fp8_e4m3_to_f32(__ldg(w_row0 + j + lane)), xv, a0);
    a1 = fmaf(fp8_e4m3_to_f32(__ldg(w_row1 + j + lane)), xv, a1);
  }
  out0 = warp_sum_f32(a0) * scale0;
  out1 = warp_sum_f32(a1) * scale1;
}

__device__ __forceinline__ float bf16_row_dot(const uint16_t *w_row,
                                              const uint16_t *x_bf16,
                                              uint32_t n, int lane) {
  float acc = 0.0f;
  uint32_t j = 0;
  for (; j + 256 <= n; j += 256) {
    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(w_row + j) + lane);
    uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x_bf16 + j) + lane);
#define ACC_PAIR(wp, xp)                                                       \
  do {                                                                         \
    float w0 = __uint_as_float(((wp) & 0xffffu) << 16);                        \
    float x0 = __uint_as_float(((xp) & 0xffffu) << 16);                        \
    float w1 = __uint_as_float((wp) & 0xffff0000u);                            \
    float x1 = __uint_as_float((xp) & 0xffff0000u);                            \
    acc = fmaf(w0, x0, acc);                                                   \
    acc = fmaf(w1, x1, acc);                                                   \
  } while (0)
    ACC_PAIR(wv.x, xv.x);
    ACC_PAIR(wv.y, xv.y);
    ACC_PAIR(wv.z, xv.z);
    ACC_PAIR(wv.w, xv.w);
#undef ACC_PAIR
  }
  for (; j < n; j += 32) {
    float wv = bf16_to_f32(__ldg(w_row + j + lane));
    float xv = bf16_to_f32(__ldg(x_bf16 + j + lane));
    acc = fmaf(wv, xv, acc);
  }
  return warp_sum_f32(acc);
}

// PTX BF16 Tensor Core helpers (sm_80+, both RTX 3090 sm_86 and Blackwell sm_120)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                            uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &r0, uint32_t &r1,
                                            const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t &r0, uint32_t &r1,
                                                  const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
}

// Helper: 256-thread block RMSNorm of 12 register values per thread (3072 dim)
__device__ __forceinline__ void
block_rmsnorm_3072(const float vals[12], const uint16_t *norm_w, float *y,
                   uint16_t *y_bf16, float s_warp[8]) {
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k)
    ss = fmaf(vals[k], vals[k], ss);
  ss = warp_sum_f32(ss);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total_ss = (lane < 8) ? s_warp[lane] : 0.0f;
  total_ss = warp_sum_f32(total_ss);
  if (threadIdx.x == 0)
    s_warp[0] = 1.0f / sqrtf(total_ss / static_cast<float>(kDim) + 1e-5f);
  __syncthreads();
  float inv = s_warp[0];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float out = bf16_round(vals[k] * inv * bf16_to_f32(__ldg(norm_w + i)));
    if (y)
      y[i] = out;
    if (y_bf16)
      y_bf16[i] = f32_to_bf16_bits(out);
  }
}

// ---------------- Single-token & CUDA-Graph Kernels ----------------

__global__ void k_set_step_params(DevStepParams *p, uint32_t token,
                                  uint32_t pos, uint32_t ban_mask,
                                  uint32_t use_masked) {
  p->token = token;
  p->pos = pos;
  p->ban_mask = ban_mask;
  p->use_masked = use_masked;
}

__global__ void k_embed_replicate(const uint16_t *emb, uint64_t token,
                                  float *x) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kDim) {
    float v = bf16_to_f32(__ldg(emb + token * kDim + i));
    x[i] = v;
    x[kDim + i] = v;
    x[2 * kDim + i] = v;
  }
}

__global__ void k_embed_replicate_dev(const uint16_t *emb,
                                      const DevStepParams *params, float *x) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kDim) {
    uint64_t token = params->token;
    float v = bf16_to_f32(__ldg(emb + token * kDim + i));
    x[i] = v;
    x[kDim + i] = v;
    x[2 * kDim + i] = v;
  }
}

__global__ void k_combine(const float *x, const uint16_t *read_logit,
                          const uint16_t *norm_w, float *y, uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));
  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    vals[k] = bf16_round(x[i] * c0 + x[kDim + i] * c1 + x[2 * kDim + i] * c2);
  }
  block_rmsnorm_3072(vals, norm_w, y, y_bf16, s_warp);
}

__global__ void k_write_back(float *x, const uint16_t *rate_w,
                             const uint16_t *keep_w, const float *update) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kDim)
    return;
  float u = update[i];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float a = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + r))));
    float b =
        bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + r))));
    x[r * kDim + i] = bf16_round(b * x[r * kDim + i] + a * u);
  }
}

__global__ void k_write_back_add(float *x, const uint16_t *rate_w,
                                 const uint16_t *keep_w, const float *upd_a,
                                 const float *upd_b) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kDim)
    return;
  float u = bf16_round(upd_a[i] + upd_b[i]);
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float a = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + r))));
    float b =
        bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + r))));
    x[r * kDim + i] = bf16_round(b * x[r * kDim + i] + a * u);
  }
}

// Helper: 256-thread block RMSNorm of 3 float4 (12 elements) per thread (3072 dim, vectorized writes)
__device__ __forceinline__ void
block_rmsnorm_3072_vec4(const float4 vals[3], const uint16_t *norm_w, float *y,
                        uint16_t *y_bf16, float s_warp[8]) {
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    ss = fmaf(vals[k].x, vals[k].x, ss);
    ss = fmaf(vals[k].y, vals[k].y, ss);
    ss = fmaf(vals[k].z, vals[k].z, ss);
    ss = fmaf(vals[k].w, vals[k].w, ss);
  }
  ss = warp_sum_f32(ss);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total_ss = (lane < 8) ? s_warp[lane] : 0.0f;
  total_ss = warp_sum_f32(total_ss);
  float inv = 1.0f / sqrtf(total_ss / static_cast<float>(kDim) + 1e-5f);
  const uint2 *nw4 = reinterpret_cast<const uint2 *>(norm_w);
  float4 *y4 = reinterpret_cast<float4 *>(y);
  uint2 *yb4 = reinterpret_cast<uint2 *>(y_bf16);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t idx4 = threadIdx.x + k * 256u;
    uint2 nw = __ldg(nw4 + idx4);
    float o0 = bf16_round(vals[k].x * inv * __uint_as_float((nw.x & 0xffffu) << 16));
    float o1 = bf16_round(vals[k].y * inv * __uint_as_float(nw.x & 0xffff0000u));
    float o2 = bf16_round(vals[k].z * inv * __uint_as_float((nw.y & 0xffffu) << 16));
    float o3 = bf16_round(vals[k].w * inv * __uint_as_float(nw.y & 0xffff0000u));
    if (y4)
      y4[idx4] = make_float4(o0, o1, o2, o3);
    if (yb4) {
      uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_bits(o0)) |
                    (static_cast<uint32_t>(f32_to_bf16_bits(o1)) << 16);
      uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_bits(o2)) |
                    (static_cast<uint32_t>(f32_to_bf16_bits(o3)) << 16);
      yb4[idx4] = make_uint2(p0, p1);
    }
  }
}

// Fused write_back(X, update) + combine(X -> y, y_bf16) in 1 block of 256 threads (float4 vectorized)
__global__ void k_wb_combine(float *x, const uint16_t *rate_w,
                             const uint16_t *keep_w, const float *update,
                             const uint16_t *read_logit, const uint16_t *norm_w,
                             float *y, uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[9];
  if (threadIdx.x < 9u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + k))));
    else if (k < 6u)
      s_c[k] = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 3u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + (k - 6u)))));
  }
  __syncthreads();
  float a0 = s_c[0], a1 = s_c[1], a2 = s_c[2];
  float b0 = s_c[3], b1 = s_c[4], b2 = s_c[5];
  float c0 = s_c[6], c1 = s_c[7], c2 = s_c[8];

  float4 *x0_4 = reinterpret_cast<float4 *>(x);
  float4 *x1_4 = reinterpret_cast<float4 *>(x + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(x + 2 * kDim);
  const float4 *u4 = reinterpret_cast<const float4 *>(update);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 u = u4[i4];
    float4 p0 = x0_4[i4];
    float4 p1 = x1_4[i4];
    float4 p2 = x2_4[i4];
    float4 n0 = make_float4(bf16_round(b0 * p0.x + a0 * u.x), bf16_round(b0 * p0.y + a0 * u.y),
                            bf16_round(b0 * p0.z + a0 * u.z), bf16_round(b0 * p0.w + a0 * u.w));
    float4 n1 = make_float4(bf16_round(b1 * p1.x + a1 * u.x), bf16_round(b1 * p1.y + a1 * u.y),
                            bf16_round(b1 * p1.z + a1 * u.z), bf16_round(b1 * p1.w + a1 * u.w));
    float4 n2 = make_float4(bf16_round(b2 * p2.x + a2 * u.x), bf16_round(b2 * p2.y + a2 * u.y),
                            bf16_round(b2 * p2.z + a2 * u.z), bf16_round(b2 * p2.w + a2 * u.w));
    x0_4[i4] = n0;
    x1_4[i4] = n1;
    x2_4[i4] = n2;
    vals[k] = make_float4(bf16_round(n0.x * c0 + n1.x * c1 + n2.x * c2),
                          bf16_round(n0.y * c0 + n1.y * c1 + n2.y * c2),
                          bf16_round(n0.z * c0 + n1.z * c1 + n2.z * c2),
                          bf16_round(n0.w * c0 + n1.w * c1 + n2.w * c2));
  }
  block_rmsnorm_3072_vec4(vals, norm_w, y, y_bf16, s_warp);
}

// Fused add_bf(upd_a, upd_b) + write_back(X) + combine(X -> y, y_bf16) in 1 block (float4 vectorized)
__global__ void k_wb_add_combine(float *x, const uint16_t *rate_w,
                                 const uint16_t *keep_w, const float *upd_a,
                                 const float *upd_b, const uint16_t *read_logit,
                                 const uint16_t *norm_w, float *y,
                                 uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[9];
  if (threadIdx.x < 9u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + k))));
    else if (k < 6u)
      s_c[k] = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 3u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + (k - 6u)))));
  }
  __syncthreads();
  float a0 = s_c[0], a1 = s_c[1], a2 = s_c[2];
  float b0 = s_c[3], b1 = s_c[4], b2 = s_c[5];
  float c0 = s_c[6], c1 = s_c[7], c2 = s_c[8];

  float4 *x0_4 = reinterpret_cast<float4 *>(x);
  float4 *x1_4 = reinterpret_cast<float4 *>(x + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(x + 2 * kDim);
  const float4 *ua4 = reinterpret_cast<const float4 *>(upd_a);
  const float4 *ub4 = reinterpret_cast<const float4 *>(upd_b);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 ua = ua4[i4];
    float4 ub = ub4[i4];
    float4 u = make_float4(bf16_round(ua.x + ub.x), bf16_round(ua.y + ub.y),
                           bf16_round(ua.z + ub.z), bf16_round(ua.w + ub.w));
    float4 p0 = x0_4[i4];
    float4 p1 = x1_4[i4];
    float4 p2 = x2_4[i4];
    float4 n0 = make_float4(bf16_round(b0 * p0.x + a0 * u.x), bf16_round(b0 * p0.y + a0 * u.y),
                            bf16_round(b0 * p0.z + a0 * u.z), bf16_round(b0 * p0.w + a0 * u.w));
    float4 n1 = make_float4(bf16_round(b1 * p1.x + a1 * u.x), bf16_round(b1 * p1.y + a1 * u.y),
                            bf16_round(b1 * p1.z + a1 * u.z), bf16_round(b1 * p1.w + a1 * u.w));
    float4 n2 = make_float4(bf16_round(b2 * p2.x + a2 * u.x), bf16_round(b2 * p2.y + a2 * u.y),
                            bf16_round(b2 * p2.z + a2 * u.z), bf16_round(b2 * p2.w + a2 * u.w));
    x0_4[i4] = n0;
    x1_4[i4] = n1;
    x2_4[i4] = n2;
    vals[k] = make_float4(bf16_round(n0.x * c0 + n1.x * c1 + n2.x * c2),
                          bf16_round(n0.y * c0 + n1.y * c1 + n2.y * c2),
                          bf16_round(n0.z * c0 + n1.z * c1 + n2.z * c2),
                          bf16_round(n0.w * c0 + n1.w * c1 + n2.w * c2));
  }
  block_rmsnorm_3072_vec4(vals, norm_w, y, y_bf16, s_warp);
}

// Fused MoE mid-block: combine(old X -> shortcut) + write_back(X, upd) + combine(new X -> Y) (float4)
__global__ void k_wb_combine2(float *x, const uint16_t *sc_rl,
                              const uint16_t *sc_nw, float *sc_out,
                              uint16_t *sc_bf16, const uint16_t *rate_w,
                              const uint16_t *keep_w, const float *update,
                              const uint16_t *y_rl, const uint16_t *y_nw,
                              float *y_out, uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[12];
  if (threadIdx.x < 12u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(sc_rl + k))));
    else if (k < 6u)
      s_c[k] = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + (k - 3u)))));
    else if (k < 9u)
      s_c[k] = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 6u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(y_rl + (k - 9u)))));
  }
  __syncthreads();
  float s0 = s_c[0], s1 = s_c[1], s2 = s_c[2];
  float a0 = s_c[3], a1 = s_c[4], a2 = s_c[5];
  float b0 = s_c[6], b1 = s_c[7], b2 = s_c[8];
  float c0 = s_c[9], c1 = s_c[10], c2 = s_c[11];

  float4 *x0_4 = reinterpret_cast<float4 *>(x);
  float4 *x1_4 = reinterpret_cast<float4 *>(x + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(x + 2 * kDim);
  const float4 *u4 = reinterpret_cast<const float4 *>(update);
  float4 sc_vals[3];
  float4 y_vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 ox0 = x0_4[i4];
    float4 ox1 = x1_4[i4];
    float4 ox2 = x2_4[i4];
    sc_vals[k] = make_float4(bf16_round(ox0.x * s0 + ox1.x * s1 + ox2.x * s2),
                             bf16_round(ox0.y * s0 + ox1.y * s1 + ox2.y * s2),
                             bf16_round(ox0.z * s0 + ox1.z * s1 + ox2.z * s2),
                             bf16_round(ox0.w * s0 + ox1.w * s1 + ox2.w * s2));
    float4 u = u4[i4];
    float4 nx0 = make_float4(bf16_round(b0 * ox0.x + a0 * u.x), bf16_round(b0 * ox0.y + a0 * u.y),
                             bf16_round(b0 * ox0.z + a0 * u.z), bf16_round(b0 * ox0.w + a0 * u.w));
    float4 nx1 = make_float4(bf16_round(b1 * ox1.x + a1 * u.x), bf16_round(b1 * ox1.y + a1 * u.y),
                             bf16_round(b1 * ox1.z + a1 * u.z), bf16_round(b1 * ox1.w + a1 * u.w));
    float4 nx2 = make_float4(bf16_round(b2 * ox2.x + a2 * u.x), bf16_round(b2 * ox2.y + a2 * u.y),
                             bf16_round(b2 * ox2.z + a2 * u.z), bf16_round(b2 * ox2.w + a2 * u.w));
    x0_4[i4] = nx0;
    x1_4[i4] = nx1;
    x2_4[i4] = nx2;
    y_vals[k] = make_float4(bf16_round(nx0.x * c0 + nx1.x * c1 + nx2.x * c2),
                            bf16_round(nx0.y * c0 + nx1.y * c1 + nx2.y * c2),
                            bf16_round(nx0.z * c0 + nx1.z * c1 + nx2.z * c2),
                            bf16_round(nx0.w * c0 + nx1.w * c1 + nx2.w * c2));
  }
  block_rmsnorm_3072_vec4(sc_vals, sc_nw, sc_out, sc_bf16, s_warp);
  __syncthreads();
  block_rmsnorm_3072_vec4(y_vals, y_nw, y_out, y_bf16, s_warp);
}

__global__ void k_quant_bf16(const float *x, uint16_t *out, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = f32_to_bf16_bits(x[i]);
}

__global__ void k_bf16_to_f32_copy(const uint16_t *src, float *dst_f32,
                                   uint16_t *dst_bf16, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint16_t u = src[i];
    if (dst_f32)
      dst_f32[i] = bf16_to_f32(u);
    if (dst_bf16)
      dst_bf16[i] = u;
  }
}

template <bool RoundOut>
__global__ void k_mv_bf16(const uint16_t *w, const uint16_t *x_bf16, float *y,
                          uint16_t *y_bf16, uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w + static_cast<size_t>(row) * n, x_bf16, n, lane);
  if (lane == 0) {
    float out = RoundOut ? bf16_round(acc) : acc;
    y[row] = out;
    if (y_bf16)
      y_bf16[row] = f32_to_bf16_bits(out);
  }
}

// Fused BF16 GEMV + sq-tanh FFN activation -> writes both FP32 and BF16 mirror
__global__ void k_mv_bf16_act(const uint16_t *w, const uint16_t *x_bf16,
                              float *y, uint16_t *y_bf16, uint32_t m,
                              uint32_t n) {
  uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w + static_cast<size_t>(row) * n, x_bf16, n, lane);
  if (lane == 0) {
    float h = bf16_round(acc);
    float act = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
    float out = bf16_round(act * act);
    y[row] = out;
    if (y_bf16)
      y_bf16[row] = f32_to_bf16_bits(out);
  }
}

// Fused 6-output recurrent input GEMV (Q:3072, K:9216, V:4608, G:1536, B:72, D:24)
__global__ void k_mv_bf16_rec6(const uint16_t *wq, const uint16_t *wk,
                               const uint16_t *wv, const uint16_t *wb,
                               const uint16_t *wd, const uint16_t *wg,
                               const uint16_t *x_bf16, float *yq, float *yk,
                               float *yv, float *yb, float *yd, float *yg) {
  uint32_t g_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (g_row >= 18528u)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *w_row;
  float *dst;
  uint32_t l_row;
  if (g_row < 3072u) {
    l_row = g_row;
    w_row = wq + static_cast<size_t>(l_row) * kDim;
    dst = yq;
  } else if (g_row < 12288u) {
    l_row = g_row - 3072u;
    w_row = wk + static_cast<size_t>(l_row) * kDim;
    dst = yk;
  } else if (g_row < 16896u) {
    l_row = g_row - 12288u;
    w_row = wv + static_cast<size_t>(l_row) * kDim;
    dst = yv;
  } else if (g_row < 18432u) {
    l_row = g_row - 16896u;
    w_row = wg + static_cast<size_t>(l_row) * kDim;
    dst = yg;
  } else if (g_row < 18504u) {
    l_row = g_row - 18432u;
    w_row = wb + static_cast<size_t>(l_row) * kDim;
    dst = yb;
  } else {
    l_row = g_row - 18504u;
    w_row = wd + static_cast<size_t>(l_row) * kDim;
    dst = yd;
  }
  float acc = bf16_row_dot(w_row, x_bf16, kDim, lane);
  if (lane == 0)
    dst[l_row] = acc;
}

__global__ void k_mv_bf16_attn3(const uint16_t *wq, const uint16_t *wk,
                                const uint16_t *wv, const uint16_t *x_bf16,
                                float *yq, float *yk, float *yv) {
  uint32_t g_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (g_row >= 4608u)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *w_row;
  float *dst;
  uint32_t l_row;
  if (g_row < 4096u) {
    l_row = g_row;
    w_row = wq + static_cast<size_t>(l_row) * kDim;
    dst = yq;
  } else if (g_row < 4352u) {
    l_row = g_row - 4096u;
    w_row = wk + static_cast<size_t>(l_row) * kDim;
    dst = yk;
  } else {
    l_row = g_row - 4352u;
    w_row = wv + static_cast<size_t>(l_row) * kDim;
    dst = yv;
  }
  float acc = bf16_row_dot(w_row, x_bf16, kDim, lane);
  if (lane == 0)
    dst[l_row] = bf16_round(acc);
}

// Fused 5-output DSA attention input GEMV: Q(4096), K(256), V(256), k_ix(128), w_ix(4)
__global__ void k_mv_bf16_attn_ix5(const uint16_t *wq, const uint16_t *wk,
                                   const uint16_t *wv, const uint16_t *wk_ix,
                                   const uint16_t *ww_ix,
                                   const uint16_t *x_bf16, float *yq, float *yk,
                                   float *yv, float *yk_ix, float *yw_ix) {
  uint32_t g_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (g_row >= 4740u)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *w_row;
  float *dst;
  uint32_t l_row;
  bool round_out = true;
  if (g_row < 4096u) {
    l_row = g_row;
    w_row = wq + static_cast<size_t>(l_row) * kDim;
    dst = yq;
  } else if (g_row < 4352u) {
    l_row = g_row - 4096u;
    w_row = wk + static_cast<size_t>(l_row) * kDim;
    dst = yk;
  } else if (g_row < 4608u) {
    l_row = g_row - 4352u;
    w_row = wv + static_cast<size_t>(l_row) * kDim;
    dst = yv;
  } else if (g_row < 4736u) {
    l_row = g_row - 4608u;
    w_row = wk_ix + static_cast<size_t>(l_row) * kDim;
    dst = yk_ix;
    round_out = false;
  } else {
    l_row = g_row - 4736u;
    w_row = ww_ix + static_cast<size_t>(l_row) * kDim;
    dst = yw_ix;
  }
  float acc = bf16_row_dot(w_row, x_bf16, kDim, lane);
  if (lane == 0)
    dst[l_row] = round_out ? bf16_round(acc) : acc;
}

__global__ void k_mv_bf16_moe2(const uint16_t *w_gate, const uint16_t *w_down,
                               const uint16_t *x_bf16, float *y_gate,
                               float *y_low, uint16_t *y_low_bf16) {
  uint32_t g_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (g_row >= 1280u)
    return;
  int lane = threadIdx.x & 31;
  if (g_row < 512u) {
    float acc = bf16_row_dot(w_gate + static_cast<size_t>(g_row) * kDim, x_bf16,
                             kDim, lane);
    if (lane == 0)
      y_gate[g_row] = acc;
  } else {
    uint32_t l_row = g_row - 512u;
    float acc = bf16_row_dot(w_down + static_cast<size_t>(l_row) * kDim, x_bf16,
                             kDim, lane);
    if (lane == 0) {
      y_low[l_row] = acc;
      y_low_bf16[l_row] = f32_to_bf16_bits(acc);
    }
  }
}

template <bool RoundOut>
__global__ void k_mv_mxfp4(const uint8_t *w, const uint8_t *scale,
                           const uint16_t *x_bf16, float *y, uint16_t *y_bf16,
                           uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  const uint8_t *w_row = w + static_cast<size_t>(row) * (n >> 1);
  const uint8_t *s_row = scale + static_cast<size_t>(row) * (n >> 5);
  float acc = mxfp4_row_dot_reg(w_row, s_row, x_bf16, n, lane);
  if (lane == 0) {
    float out = RoundOut ? bf16_round(acc) : acc;
    y[row] = out;
    if (y_bf16)
      y_bf16[row] = f32_to_bf16_bits(out);
  }
}

// ---------------- On-Upload FP8 Quantize / Dequantize & Decode GEMV Kernels ----------------

// Per-row BF16 -> FP8 E4M3FN quantization on GPU during upload (1 CTA = 1 row, block = 256).
__global__ void k_quantize_bf16_to_fp8_rows(const uint16_t *src_bf16,
                                            uint8_t *dst_fp8, float *dst_scales,
                                            uint32_t rows, uint32_t cols) {
  __shared__ float s_red[8];
  __shared__ float s_inv;
  uint32_t r = blockIdx.x;
  if (r >= rows)
    return;
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  const uint16_t *row_in = src_bf16 + static_cast<size_t>(r) * cols;
  uint8_t *row_out = dst_fp8 + static_cast<size_t>(r) * cols;

  float amax = 0.0f;
  uint32_t n8 = cols >> 3;
  const uint4 *in4 = reinterpret_cast<const uint4 *>(row_in);
  for (uint32_t i = tid; i < n8; i += 256u) {
    uint4 v = __ldg(in4 + i);
    amax = fmaxf(amax, fabsf(__uint_as_float((v.x & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(v.x & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((v.y & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(v.y & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((v.z & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(v.z & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((v.w & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(v.w & 0xffff0000u)));
  }
  amax = warp_max_f32(amax);
  if (lane == 0)
    s_red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float gmax = (lane < 8) ? s_red[lane] : 0.0f;
    gmax = warp_max_f32(gmax);
    if (lane == 0) {
      float scale = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
      float inv = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
      dst_scales[r] = scale;
      s_inv = inv;
    }
  }
  __syncthreads();
  float inv = s_inv;

  uint2 *out2 = reinterpret_cast<uint2 *>(row_out);
  for (uint32_t i = tid; i < n8; i += 256u) {
    uint4 v = __ldg(in4 + i);
    uint32_t b0 = f32_to_fp8_e4m3(__uint_as_float((v.x & 0xffffu) << 16) * inv);
    uint32_t b1 = f32_to_fp8_e4m3(__uint_as_float(v.x & 0xffff0000u) * inv);
    uint32_t b2 = f32_to_fp8_e4m3(__uint_as_float((v.y & 0xffffu) << 16) * inv);
    uint32_t b3 = f32_to_fp8_e4m3(__uint_as_float(v.y & 0xffff0000u) * inv);
    uint32_t b4 = f32_to_fp8_e4m3(__uint_as_float((v.z & 0xffffu) << 16) * inv);
    uint32_t b5 = f32_to_fp8_e4m3(__uint_as_float(v.z & 0xffff0000u) * inv);
    uint32_t b6 = f32_to_fp8_e4m3(__uint_as_float((v.w & 0xffffu) << 16) * inv);
    uint32_t b7 = f32_to_fp8_e4m3(__uint_as_float(v.w & 0xffff0000u) * inv);
    out2[i] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                         b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
  }
}

// Fast coalesced FP8 E4M3FN -> BF16 dequantize for prefill cuBLASLt GEMM (1 CTA = 1 row, block = 128).
__global__ void k_dequant_fp8_to_bf16(const uint8_t *w_fp8, const float *scales,
                                      uint16_t *dst_bf16, uint32_t rows,
                                      uint32_t cols) {
  uint32_t r = blockIdx.x;
  if (r >= rows)
    return;
  float sc = __ldg(scales + r);
  uint32_t k16 = cols >> 4;
  const uint4 *src =
      reinterpret_cast<const uint4 *>(w_fp8 + static_cast<size_t>(r) * cols);
  uint4 *dst =
      reinterpret_cast<uint4 *>(dst_bf16 + static_cast<size_t>(r) * cols);
  for (uint32_t g = threadIdx.x; g < k16; g += 128u) {
    uint4 w = __ldg(src + g);
    auto pack_word = [&](uint32_t u) -> uint2 {
      float2 a = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(u & 0xffffu));
      float2 b = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(u >> 16));
      uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_bits(a.x * sc)) |
                    (static_cast<uint32_t>(f32_to_bf16_bits(a.y * sc)) << 16);
      uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_bits(b.x * sc)) |
                    (static_cast<uint32_t>(f32_to_bf16_bits(b.y * sc)) << 16);
      return make_uint2(p0, p1);
    };
    uint2 d0 = pack_word(w.x);
    uint2 d1 = pack_word(w.y);
    uint2 d2 = pack_word(w.z);
    uint2 d3 = pack_word(w.w);
    dst[2u * g + 0u] = make_uint4(d0.x, d0.y, d1.x, d1.y);
    dst[2u * g + 1u] = make_uint4(d2.x, d2.y, d3.x, d3.y);
  }
}

template <bool RoundOut>
__global__ void k_mv_fp8(const uint8_t *w, const float *scales,
                         const uint16_t *x_bf16, float *y, uint16_t *y_bf16,
                         uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = fp8_row_dot(w + static_cast<size_t>(row) * n, __ldg(scales + row),
                          x_bf16, n, lane);
  if (lane == 0) {
    float out = RoundOut ? bf16_round(acc) : acc;
    y[row] = out;
    if (y_bf16)
      y_bf16[row] = f32_to_bf16_bits(out);
  }
}

template <bool RoundOut>
__global__ void k_mv_fp8_2row(const uint8_t *w, const float *scales,
                              const uint16_t *x_bf16, float *y,
                              uint16_t *y_bf16, uint32_t m, uint32_t n) {
  uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc0, acc1;
  fp8_row_dot2(w + static_cast<size_t>(row0) * n, __ldg(scales + row0),
               w + static_cast<size_t>(row0 + 1u) * n, __ldg(scales + row0 + 1u),
               x_bf16, n, lane, acc0, acc1);
  if (lane == 0) {
    float o0 = RoundOut ? bf16_round(acc0) : acc0;
    float o1 = RoundOut ? bf16_round(acc1) : acc1;
    y[row0] = o0;
    y[row0 + 1u] = o1;
    if (y_bf16) {
      y_bf16[row0] = f32_to_bf16_bits(o0);
      y_bf16[row0 + 1u] = f32_to_bf16_bits(o1);
    }
  }
}

__global__ void k_mv_fp8_act(const uint8_t *w, const float *scales,
                             const uint16_t *x_bf16, float *y, uint16_t *y_bf16,
                             uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = fp8_row_dot(w + static_cast<size_t>(row) * n, __ldg(scales + row),
                          x_bf16, n, lane);
  if (lane == 0) {
    float h = bf16_round(acc);
    float act = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
    float out = bf16_round(act * act);
    y[row] = out;
    if (y_bf16)
      y_bf16[row] = f32_to_bf16_bits(out);
  }
}

__global__ void k_mv_fp8_act_2row(const uint8_t *w, const float *scales,
                                  const uint16_t *x_bf16, float *y,
                                  uint16_t *y_bf16, uint32_t m, uint32_t n) {
  uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc0, acc1;
  fp8_row_dot2(w + static_cast<size_t>(row0) * n, __ldg(scales + row0),
               w + static_cast<size_t>(row0 + 1u) * n, __ldg(scales + row0 + 1u),
               x_bf16, n, lane, acc0, acc1);
  if (lane == 0) {
    float h0 = bf16_round(acc0);
    float a0 = (h0 > 0.0f) ? bf16_round(16.0f * tanhf(h0 / 16.0f)) : 0.0f;
    float o0 = bf16_round(a0 * a0);
    float h1 = bf16_round(acc1);
    float a1 = (h1 > 0.0f) ? bf16_round(16.0f * tanhf(h1 / 16.0f)) : 0.0f;
    float o1 = bf16_round(a1 * a1);
    y[row0] = o0;
    y[row0 + 1u] = o1;
    if (y_bf16) {
      y_bf16[row0] = f32_to_bf16_bits(o0);
      y_bf16[row0 + 1u] = f32_to_bf16_bits(o1);
    }
  }
}

// Fused 6-output FP8 recurrent input GEMV (2 rows/warp; all 6 row counts are even).
__global__ void k_mv_fp8_rec6(const uint8_t *wq, const float *sq,
                              const uint8_t *wk, const float *sk,
                              const uint8_t *wv, const float *sv,
                              const uint8_t *wb, const float *sb,
                              const uint8_t *wd, const float *sd,
                              const uint8_t *wg, const float *sg,
                              const uint16_t *x_bf16, float *yq, float *yk,
                              float *yv, float *yb, float *yd, float *yg) {
  uint32_t g_row = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (g_row >= 18528u)
    return;
  int lane = threadIdx.x & 31;
  const uint8_t *w_base;
  const float *s_base;
  float *dst;
  uint32_t l_row;
  if (g_row < 3072u) {
    l_row = g_row;
    w_base = wq;
    s_base = sq;
    dst = yq;
  } else if (g_row < 12288u) {
    l_row = g_row - 3072u;
    w_base = wk;
    s_base = sk;
    dst = yk;
  } else if (g_row < 16896u) {
    l_row = g_row - 12288u;
    w_base = wv;
    s_base = sv;
    dst = yv;
  } else if (g_row < 18432u) {
    l_row = g_row - 16896u;
    w_base = wg;
    s_base = sg;
    dst = yg;
  } else if (g_row < 18504u) {
    l_row = g_row - 18432u;
    w_base = wb;
    s_base = sb;
    dst = yb;
  } else {
    l_row = g_row - 18504u;
    w_base = wd;
    s_base = sd;
    dst = yd;
  }
  float acc0, acc1;
  fp8_row_dot2(w_base + static_cast<size_t>(l_row) * kDim,
               __ldg(s_base + l_row),
               w_base + static_cast<size_t>(l_row + 1u) * kDim,
               __ldg(s_base + l_row + 1u), x_bf16, kDim, lane, acc0, acc1);
  if (lane == 0) {
    dst[l_row] = acc0;
    dst[l_row + 1u] = acc1;
  }
}

__global__ void k_mv_fp8_attn3(const uint8_t *wq, const float *sq,
                               const uint8_t *wk, const float *sk,
                               const uint8_t *wv, const float *sv,
                               const uint16_t *x_bf16, float *yq, float *yk,
                               float *yv) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 4608u)
    return;
  int lane = threadIdx.x & 31;
  const uint8_t *w_row;
  float sc;
  float *dst;
  uint32_t l_row;
  if (g_row < 4096u) {
    l_row = g_row;
    w_row = wq + static_cast<size_t>(l_row) * kDim;
    sc = __ldg(sq + l_row);
    dst = yq;
  } else if (g_row < 4352u) {
    l_row = g_row - 4096u;
    w_row = wk + static_cast<size_t>(l_row) * kDim;
    sc = __ldg(sk + l_row);
    dst = yk;
  } else {
    l_row = g_row - 4352u;
    w_row = wv + static_cast<size_t>(l_row) * kDim;
    sc = __ldg(sv + l_row);
    dst = yv;
  }
  float acc = fp8_row_dot(w_row, sc, x_bf16, kDim, lane);
  if (lane == 0)
    dst[l_row] = bf16_round(acc);
}

// Fused 5-output DSA attention input GEMV: Q/K/V in FP8, indexer wk_ix & ww_ix in lossless BF16.
__global__ void k_mv_fp8_attn_ix5(const uint8_t *wq, const float *sq,
                                  const uint8_t *wk, const float *sk,
                                  const uint8_t *wv, const float *sv,
                                  const uint16_t *wk_ix, const uint16_t *ww_ix,
                                  const uint16_t *x_bf16, float *yq, float *yk,
                                  float *yv, float *yk_ix, float *yw_ix) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 4740u)
    return;
  int lane = threadIdx.x & 31;
  if (g_row < 4608u) {
    const uint8_t *w_row;
    float sc;
    float *dst;
    uint32_t l_row;
    if (g_row < 4096u) {
      l_row = g_row;
      w_row = wq + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sq + l_row);
      dst = yq;
    } else if (g_row < 4352u) {
      l_row = g_row - 4096u;
      w_row = wk + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sk + l_row);
      dst = yk;
    } else {
      l_row = g_row - 4352u;
      w_row = wv + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sv + l_row);
      dst = yv;
    }
    float acc = fp8_row_dot(w_row, sc, x_bf16, kDim, lane);
    if (lane == 0)
      dst[l_row] = bf16_round(acc);
  } else if (g_row < 4736u) {
    uint32_t l_row = g_row - 4608u;
    float acc = bf16_row_dot(wk_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                             kDim, lane);
    if (lane == 0)
      yk_ix[l_row] = acc;
  } else {
    uint32_t l_row = g_row - 4736u;
    float acc = bf16_row_dot(ww_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                             kDim, lane);
    if (lane == 0)
      yw_ix[l_row] = bf16_round(acc);
  }
}

// Fused MoE input GEMV: router gate (512) in lossless BF16, down_proj (768) in FP8.
__global__ void k_mv_mixed_moe2(const uint16_t *w_gate, const uint8_t *w_down,
                                const float *s_down, const uint16_t *x_bf16,
                                float *y_gate, float *y_low,
                                uint16_t *y_low_bf16) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 1280u)
    return;
  int lane = threadIdx.x & 31;
  if (g_row < 512u) {
    float acc = bf16_row_dot(w_gate + static_cast<size_t>(g_row) * kDim, x_bf16,
                             kDim, lane);
    if (lane == 0)
      y_gate[g_row] = acc;
  } else {
    uint32_t l_row = g_row - 512u;
    float acc = fp8_row_dot(w_down + static_cast<size_t>(l_row) * kDim,
                            __ldg(s_down + l_row), x_bf16, kDim, lane);
    if (lane == 0) {
      y_low[l_row] = acc;
      y_low_bf16[l_row] = f32_to_bf16_bits(acc);
    }
  }
}

__device__ __forceinline__ void conv_norm_128(float *history, const uint16_t *w,
                                              float *x, uint32_t n, uint32_t i,
                                              uint32_t norm_mode) {
  __shared__ float s_warp[4];
  uint32_t tid = threadIdx.x;
  float h0 = history[i];
  float h1 = history[n + i];
  float h2 = history[2 * n + i];
  float now = bf16_round(x[i]);
  float w0 = bf16_to_f32(__ldg(w + 4 * i + 0));
  float w1 = bf16_to_f32(__ldg(w + 4 * i + 1));
  float w2 = bf16_to_f32(__ldg(w + 4 * i + 2));
  float w3 = bf16_to_f32(__ldg(w + 4 * i + 3));
  float z = h0 * w0 + h1 * w1 + h2 * w2 + now * w3;
  history[i] = h1;
  history[n + i] = h2;
  history[2 * n + i] = now;
  float val = bf16_round(z * d_sigmoid(z));
  if (norm_mode == 0) {
    x[i] = val;
    return;
  }
  float ss = warp_sum_f32(val * val);
  int lane = tid & 31;
  int wid = tid >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total = (lane < 4) ? s_warp[lane] : 0.0f;
  total = warp_sum_f32(total);
  if (tid == 0) {
    float scale = (norm_mode == 1) ? (1.0f / sqrtf(128.0f)) : 1.0f;
    s_warp[0] = scale / sqrtf(1e-6f + total);
  }
  __syncthreads();
  x[i] = val * s_warp[0];
}

__global__ void k_conv_norm(float *history, const uint16_t *w, float *x,
                            uint32_t n, uint32_t norm_mode) {
  uint32_t i = blockIdx.x * 128 + threadIdx.x;
  conv_norm_128(history, w, x, n, i, norm_mode);
}

// Fused Q(24 blks) + K(72 blks) + V(36 blks) = 132 blocks in ONE launch!
__global__ void k_conv_norm_qkv(float *rec_hist, const uint16_t *wq,
                                const uint16_t *wk, const uint16_t *wv,
                                float *xq, float *xk, float *xv) {
  uint32_t b = blockIdx.x;
  if (b < 24u) {
    conv_norm_128(rec_hist, wq, xq, 3072u, b * 128u + threadIdx.x, 1u);
  } else if (b < 96u) {
    conv_norm_128(rec_hist + 9216, wk, xk, 9216u, (b - 24u) * 128u + threadIdx.x,
                  2u);
  } else {
    conv_norm_128(rec_hist + 36864, wv, xv, 4608u,
                  (b - 96u) * 128u + threadIdx.x, 0u);
  }
}

// Vectorized float4 GDP3 single-token step (identical layout & FMA order to k_delta_batch!)
__global__ void k_delta_step(float *state, const float *q, const float *k,
                             const float *v, const float *beta_in,
                             const float *decay_in, const uint16_t *a_log_w,
                             const uint16_t *dt_bias_w, float *y) {
  int lane = threadIdx.x & 31;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int h = col >> 6;
  int vc = col & 63;

  float a_log = bf16_to_f32(__ldg(a_log_w + h));
  float dt_bias = bf16_to_f32(__ldg(dt_bias_w + h));
  float d_val =
      expf(-expf(a_log) * d_softplus(bf16_round(decay_in[h]) + dt_bias));

  float4 *st4 = reinterpret_cast<float4 *>(state + col * 128);
  float4 a = st4[lane];
  a.x *= d_val;
  a.y *= d_val;
  a.z *= d_val;
  a.w *= d_val;

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    int m = h * 3 + r;
    float beta = d_sigmoid(bf16_round(beta_in[m]));
    float4 key = __ldg(reinterpret_cast<const float4 *>(k + m * 128) + lane);
    float pred = fmaf(key.x, a.x, fmaf(key.y, a.y, fmaf(key.z, a.z, key.w * a.w)));
    float delta = beta * (v[m * 64 + vc] - warp_sum_f32(pred));
    a.x = fmaf(key.x, delta, a.x);
    a.y = fmaf(key.y, delta, a.y);
    a.z = fmaf(key.z, delta, a.z);
    a.w = fmaf(key.w, delta, a.w);
  }

  st4[lane] = a;
  float4 qv = __ldg(reinterpret_cast<const float4 *>(q + h * 128) + lane);
  float z = fmaf(qv.x, a.x, fmaf(qv.y, a.y, fmaf(qv.z, a.z, qv.w * a.w)));
  z = warp_sum_f32(z);
  if (lane == 0)
    y[col] = z;
}

__global__ void k_gated_head_norm(float *y, uint16_t *y_bf16, const float *gate,
                                  const uint16_t *w) {
  __shared__ float s_warp[2];
  uint32_t tid = threadIdx.x;
  uint32_t idx = blockIdx.x * 64 + tid;
  float gz = bf16_round(gate[idx]);
  float val = bf16_round(y[idx]) * (gz * d_sigmoid(gz));
  float ss = warp_sum_f32(val * val);
  int lane = tid & 31;
  int wid = tid >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  if (tid == 0)
    s_warp[0] = 1.0f / sqrtf((s_warp[0] + s_warp[1]) / 64.0f + 1e-5f);
  __syncthreads();
  float out = bf16_round(val * s_warp[0] * bf16_to_f32(__ldg(w + idx)));
  y[idx] = out;
  y_bf16[idx] = f32_to_bf16_bits(out);
}

#include "kv_pack.cuh"

__device__ __forceinline__ uint32_t f32_to_radix_ord(float v) {
  if (isnan(v))
    v = -CUDART_INF_F;
  if (v == 0.0f)
    v = 0.0f;
  uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

__device__ __forceinline__ void
kv_ix_write_row(uint16_t *kv_dst, const float *k, const float *v,
                const float *ix_k_raw, const uint16_t *ln_w,
                const uint16_t *ln_b, uint16_t *ix_dst) {
  __shared__ float s_sum[4];
  __shared__ float s_var[4];
  uint32_t tid = threadIdx.x;
  kv_store(kv_dst, tid, f32_to_bf16_bits(k[tid]));
  kv_store(kv_dst, 256u+tid, f32_to_bf16_bits(v[tid]));

  if (ix_dst) {
    int lane = tid & 31;
    int wid = tid >> 5;
    float x = 0.0f;
    if (tid < kIxDim) {
      x = ix_k_raw[tid];
      float s = warp_sum_f32(x);
      if (lane == 0)
        s_sum[wid] = s;
    }
    __syncthreads();
    float diff = 0.0f;
    if (tid < kIxDim) {
      float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
      diff = x - mean;
      float vv = warp_sum_f32(diff * diff);
      if (lane == 0)
        s_var[wid] = vv;
    }
    __syncthreads();
    if (tid < kIxDim) {
      float var = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) * (1.0f / 128.0f);
      float normed = bf16_round(fmaf(diff * rsqrtf(var + 1e-6f),
                                     bf16_to_f32(__ldg(ln_w + tid)),
                                     bf16_to_f32(__ldg(ln_b + tid))));
      ix_dst[tid] = f32_to_bf16_bits(normed);
    }
  }
}

__global__ void k_kv_ix_write(uint16_t *kv_cache, uint32_t pos, const float *k,
                              const float *v, const float *ix_k_raw,
                              const uint16_t *ln_w, const uint16_t *ln_b,
                              uint16_t *ix_cache) {
  uint16_t *kv_dst = kv_cache + static_cast<size_t>(pos) * d_kv_words;
  uint16_t *ix_dst =
      ix_cache ? (ix_cache + static_cast<size_t>(pos) * kIxDim) : nullptr;
  kv_ix_write_row(kv_dst, k, v, ix_k_raw, ln_w, ln_b, ix_dst);
}

__global__ void k_kv_ix_write_dev(uint16_t *kv_cache,
                                  const DevStepParams *params, const float *k,
                                  const float *v, const float *ix_k_raw,
                                  const uint16_t *ln_w, const uint16_t *ln_b,
                                  uint16_t *ix_cache) {
  uint32_t pos = params->pos;
  uint16_t *kv_dst = kv_cache + static_cast<size_t>(pos) * d_kv_words;
  uint16_t *ix_dst =
      ix_cache ? (ix_cache + static_cast<size_t>(pos) * kIxDim) : nullptr;
  kv_ix_write_row(kv_dst, k, v, ix_k_raw, ln_w, ln_b, ix_dst);
}

__device__ __forceinline__ void
layernorm_3072_bf16(const float *x, const uint16_t *ln_w, const uint16_t *ln_b,
                    uint16_t *out_bf16, float s_red[8]) {
  float vals[12];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    vals[k] = x[threadIdx.x + k * 256];
    sum += vals[k];
  }
  sum = warp_sum_f32(sum);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_red[wid] = sum;
  __syncthreads();
  float total_sum = warp_sum_f32((lane < 8) ? s_red[lane] : 0.0f);
  if (threadIdx.x == 0)
    s_red[0] = total_sum * (1.0f / static_cast<float>(kDim));
  __syncthreads();
  float mean = s_red[0];

  float vs = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    vals[k] -= mean;
    vs = fmaf(vals[k], vals[k], vs);
  }
  vs = warp_sum_f32(vs);
  if (lane == 0)
    s_red[wid] = vs;
  __syncthreads();
  float total_var = warp_sum_f32((lane < 8) ? s_red[lane] : 0.0f);
  if (threadIdx.x == 0)
    s_red[0] = rsqrtf(total_var * (1.0f / static_cast<float>(kDim)) + 1e-6f);
  __syncthreads();
  float inv = s_red[0];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float out = bf16_round(fmaf(vals[k] * inv, bf16_to_f32(__ldg(ln_w + i)),
                                bf16_to_f32(__ldg(ln_b + i))));
    out_bf16[i] = f32_to_bf16_bits(out);
  }
}

__global__ void k_ix_q_norm_dev(const float *y, const DevStepParams *params,
                                const uint16_t *ln_w, const uint16_t *ln_b,
                                uint16_t *qn_bf16) {
  if (params->pos < kDsaTopK)
    return;
  __shared__ float s_red[8];
  layernorm_3072_bf16(y, ln_w, ln_b, qn_bf16, s_red);
}

__device__ __forceinline__ void
layernorm_3072_bf16_in(const uint16_t *x_bf16, const uint16_t *ln_w,
                       const uint16_t *ln_b, uint16_t *out_bf16,
                       float s_red[8]) {
  float vals[12];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    vals[k] = bf16_to_f32(x_bf16[threadIdx.x + k * 256]);
    sum += vals[k];
  }
  sum = warp_sum_f32(sum);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_red[wid] = sum;
  __syncthreads();
  float total_sum = warp_sum_f32((lane < 8) ? s_red[lane] : 0.0f);
  if (threadIdx.x == 0)
    s_red[0] = total_sum * (1.0f / static_cast<float>(kDim));
  __syncthreads();
  float mean = s_red[0];

  float vs = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    vals[k] -= mean;
    vs = fmaf(vals[k], vals[k], vs);
  }
  vs = warp_sum_f32(vs);
  if (lane == 0)
    s_red[wid] = vs;
  __syncthreads();
  float total_var = warp_sum_f32((lane < 8) ? s_red[lane] : 0.0f);
  if (threadIdx.x == 0)
    s_red[0] = rsqrtf(total_var * (1.0f / static_cast<float>(kDim)) + 1e-6f);
  __syncthreads();
  float inv = s_red[0];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float out = bf16_round(fmaf(vals[k] * inv, bf16_to_f32(__ldg(ln_w + i)),
                                bf16_to_f32(__ldg(ln_b + i))));
    out_bf16[i] = f32_to_bf16_bits(out);
  }
}

__global__ void k_ix_q_norm_batch(const uint16_t *y_bf16, const uint16_t *ln_w,
                                  const uint16_t *ln_b, uint16_t *qn_bf16) {
  __shared__ float s_red[8];
  uint32_t b = blockIdx.x;
  layernorm_3072_bf16_in(y_bf16 + static_cast<size_t>(b) * kDim, ln_w, ln_b,
                         qn_bf16 + static_cast<size_t>(b) * kDim, s_red);
}

// Fast batched weights_proj (M=4, K=3072): 1 block = 1 token, 4 warps = 4 heads.
__global__ void k_mm_bf16_ix_w_batch(const uint16_t *w_proj,
                                     const uint16_t *y_bf16, float *w_out) {
  uint32_t r = blockIdx.x;
  uint32_t h = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w_proj + static_cast<size_t>(h) * kDim,
                           y_bf16 + static_cast<size_t>(r) * kDim, kDim, lane);
  if (lane == 0)
    w_out[static_cast<size_t>(r) * kIxHeads + h] = bf16_round(acc);
}

__global__ void k_mv_bf16_ix_q_dev(const uint16_t *wq_b,
                                   const uint16_t *qn_bf16,
                                   const DevStepParams *params, float *q_ix) {
  if (params->pos < kDsaTopK)
    return;
  uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= kIxHeads * kIxDim)
    return;
  int lane = threadIdx.x & 31;
  float acc =
      bf16_row_dot(wq_b + static_cast<size_t>(row) * kDim, qn_bf16, kDim, lane);
  if (lane == 0)
    q_ix[row] = bf16_round(acc);
}

__device__ __forceinline__ float
ix_score_warp(const float *s_q, const float *s_w, const uint16_t *kp,
              int lane) {
  uint2 kv2 = __ldg(reinterpret_cast<const uint2 *>(kp) + lane);
  float k0 = __uint_as_float((kv2.x & 0xffffu) << 16);
  float k1 = __uint_as_float(kv2.x & 0xffff0000u);
  float k2 = __uint_as_float((kv2.y & 0xffffu) << 16);
  float k3 = __uint_as_float(kv2.y & 0xffff0000u);
  float total = 0.0f;
#pragma unroll
  for (uint32_t h = 0; h < kIxHeads; ++h) {
    const float *qp = s_q + h * kIxDim + lane * 4;
    float d = fmaf(qp[0], k0, fmaf(qp[1], k1, fmaf(qp[2], k2, qp[3] * k3)));
    d = warp_sum_f32(d);
    if (d > 0.0f)
      total = fmaf(s_w[h], d, total);
  }
  return total;
}

__global__ void k_ix_scores_dev(const float *q_ix, const float *w_ix,
                                const uint16_t *ix_cache,
                                const DevStepParams *params, float *scores) {
  uint32_t pos = params->pos;
  if (pos < kDsaTopK)
    return;
  __shared__ float s_q[kIxHeads * kIxDim];
  __shared__ float s_w[kIxHeads];
  uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < kIxHeads * kIxDim; i += 128u)
    s_q[i] = q_ix[i];
  if (tid < kIxHeads)
    s_w[tid] = w_ix[tid] * kIxWScale;
  __syncthreads();

  uint32_t c_end = pos + 1u;
  int lane = tid & 31;
  uint32_t gwid = blockIdx.x * 4u + (tid >> 5);
  uint32_t stride = gridDim.x * 4u;
  for (uint32_t j = gwid; j < c_end; j += stride) {
    float sc =
        ix_score_warp(s_q, s_w, ix_cache + static_cast<size_t>(j) * kIxDim, lane);
    if (lane == 0)
      scores[j] = sc;
  }
}

// Tensor Core BF16->FP32 DSA Lightning Indexer scoring (BM=64 queries x BN=64 keys, all 4 heads).
// Reuses each 64x128 ix_cache tile across all 4 heads x 64 queries (256x reuse) in fixed K-order.
// grid = ((max_c_end + 63)/64, (rows + 63)/64), block = 256 (8 warps: 4M x 2N).
__global__ __launch_bounds__(256, 2) void k_ix_scores_wmma_batch(
    const uint16_t *q_ix_bf16, const float *w_ix, const uint16_t *ix_cache,
    uint32_t sp_base_pos, uint32_t row_off, uint32_t rows, uint32_t row_stride,
    float *scores) {
  uint32_t r_block = blockIdx.y * 64u;
  if (r_block >= rows)
    return;
  uint32_t j_base = blockIdx.x * 64u;
  uint32_t max_r_loc = min(rows, r_block + 64u) - 1u;
  uint32_t max_pos = sp_base_pos + row_off + max_r_loc;
  if (j_base > max_pos)
    return;

  constexpr uint32_t LD = 136u;
  alignas(16) __shared__ uint16_t s_k[64u * LD];
  alignas(16) __shared__ uint16_t s_q[64u * LD];
  __shared__ float s_w[64u * kIxHeads];

  uint32_t tid = threadIdx.x;
  // Load weights_proj * scale for the 64 queries in this block
  {
    uint32_t qr = tid >> 2;
    uint32_t qh = tid & 3u;
    uint32_t rl = r_block + qr;
    s_w[tid] = (rl < rows)
                   ? (w_ix[static_cast<size_t>(row_off + rl) * kIxHeads + qh] *
                      kIxWScale)
                   : 0.0f;
  }
  // Load K_ix[j_base..j_base+63, 0..127] ONCE into s_k (256 threads = 64 rows x 4 groups of 32 BF16)
  {
    uint32_t kr = tid >> 2;
    uint32_t kc = tid & 3u;
    uint32_t j = j_base + kr;
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_k + kr * LD + kc * 32u);
    if (j <= max_pos) {
      const uint4 *src4 = reinterpret_cast<const uint4 *>(
          ix_cache + static_cast<size_t>(j) * kIxDim + kc * 32u);
      dst4[0] = __ldg(src4 + 0);
      dst4[1] = __ldg(src4 + 1);
      dst4[2] = __ldg(src4 + 2);
      dst4[3] = __ldg(src4 + 3);
    } else {
      dst4[0] = make_uint4(0, 0, 0, 0);
      dst4[1] = make_uint4(0, 0, 0, 0);
      dst4[2] = make_uint4(0, 0, 0, 0);
      dst4[3] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t wm = wid >> 1; // 0..3 (16 rows/warp)
  uint32_t wn = wid & 1u; // 0..1 (32 cols/warp = 4 m16n8 tiles)
  uint32_t grp = lane >> 2;
  uint32_t tid_g = lane & 3u;

  float tot[4][4] = {};

  for (uint32_t h = 0u; h < kIxHeads; ++h) {
    // Load Q_ix[r_block..r_block+63, h, 0..127] into s_q
    uint32_t qr = tid >> 2;
    uint32_t qc = tid & 3u;
    uint32_t rl = r_block + qr;
    uint4 *qdst4 = reinterpret_cast<uint4 *>(s_q + qr * LD + qc * 32u);
    if (rl < rows) {
      const uint4 *qsrc4 = reinterpret_cast<const uint4 *>(
          q_ix_bf16 +
          static_cast<size_t>(row_off + rl) * (kIxHeads * kIxDim) +
          h * kIxDim + qc * 32u);
      qdst4[0] = __ldg(qsrc4 + 0);
      qdst4[1] = __ldg(qsrc4 + 1);
      qdst4[2] = __ldg(qsrc4 + 2);
      qdst4[3] = __ldg(qsrc4 + 3);
    } else {
      qdst4[0] = make_uint4(0, 0, 0, 0);
      qdst4[1] = make_uint4(0, 0, 0, 0);
      qdst4[2] = make_uint4(0, 0, 0, 0);
      qdst4[3] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float dot[4][4] = {};
#pragma unroll
    for (uint32_t kk = 0u; kk < kIxDim; kk += 16u) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3,
                  s_q + (wm * 16u + (lane & 15u)) * LD + kk +
                      ((lane >> 4) * 8u));
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t b0, b1;
        uint32_t k_row = wn * 32u + nt * 8u + (lane & 7u);
        ldmatrix_x2(b0, b1,
                    s_k + k_row * LD + kk + (((lane >> 3) & 1u) * 8u));
        mma_m16n8k16_bf16(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3], a0,
                          a1, a2, a3, b0, b1);
      }
    }

    uint32_t r0_loc = wm * 16u + grp;
    uint32_t r1_loc = r0_loc + 8u;
    float w0 = s_w[r0_loc * kIxHeads + h];
    float w1 = s_w[r1_loc * kIxHeads + h];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      tot[nt][0] = fmaf(w0, fmaxf(dot[nt][0], 0.0f), tot[nt][0]);
      tot[nt][1] = fmaf(w0, fmaxf(dot[nt][1], 0.0f), tot[nt][1]);
      tot[nt][2] = fmaf(w1, fmaxf(dot[nt][2], 0.0f), tot[nt][2]);
      tot[nt][3] = fmaf(w1, fmaxf(dot[nt][3], 0.0f), tot[nt][3]);
    }
    __syncthreads();
  }

  uint32_t rl0 = r_block + wm * 16u + grp;
  uint32_t rl1 = rl0 + 8u;
  uint32_t pos0 = sp_base_pos + row_off + rl0;
  uint32_t pos1 = sp_base_pos + row_off + rl1;
#pragma unroll
  for (uint32_t nt = 0u; nt < 4u; ++nt) {
    uint32_t j0 = j_base + wn * 32u + nt * 8u + tid_g * 2u;
    if (rl0 < rows) {
      size_t base0 = static_cast<size_t>(rl0) * row_stride;
      if (j0 <= pos0)
        scores[base0 + j0] = tot[nt][0];
      if (j0 + 1u <= pos0)
        scores[base0 + j0 + 1u] = tot[nt][1];
    }
    if (rl1 < rows) {
      size_t base1 = static_cast<size_t>(rl1) * row_stride;
      if (j0 <= pos1)
        scores[base1 + j0] = tot[nt][2];
      if (j0 + 1u <= pos1)
        scores[base1 + j0 + 1u] = tot[nt][3];
    }
  }
}

// Exact 3-pass (11+11+10-bit) warp-aggregated radix top-2048 with ascending tie-break.
__device__ __forceinline__ void ix_topk_2048_body(const float *sr,
                                                  uint32_t c_end,
                                                  uint32_t *dst) {
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_wcnt[8];
  __shared__ uint32_t s_thresh;
  __shared__ uint32_t s_target;
  __shared__ uint32_t s_next_target;
  __shared__ uint32_t s_exact_done;

  uint32_t t = threadIdx.x;
  uint32_t sg = t >> 5;
  uint32_t lane = t & 31u;
  if (t == 0u) {
    s_thresh = 0u;
    s_target = kDsaTopK;
    s_next_target = kDsaTopK;
    s_exact_done = 0u;
  }
  __syncthreads();

  constexpr int kShifts[3] = {21, 10, 0};
  constexpr uint32_t kNbins[3] = {2048u, 2048u, 1024u};
  constexpr uint32_t kMasks[3] = {0x7ffu, 0x7ffu, 0x3ffu};

  uint32_t matched_prefix = 0u;
  uint32_t matched_mask = 0u;
  for (int p = 0; p < 3; ++p) {
    uint32_t shift = static_cast<uint32_t>(kShifts[p]);
    uint32_t nbins = kNbins[p];
    uint32_t bmask = kMasks[p];
    for (uint32_t b = t; b < nbins; b += 256u)
      s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t j0 = 0u; j0 < c_end; j0 += 256u) {
      uint32_t j = j0 + t;
      bool valid = (j < c_end);
      uint32_t ord = valid ? f32_to_radix_ord(__ldg(sr + j)) : 0u;
      bool match = valid && ((ord & matched_mask) == matched_prefix);
      uint32_t active = __ballot_sync(0xffffffffu, match);
      if (match) {
        uint32_t bin = (ord >> shift) & bmask;
        uint32_t peers = __match_any_sync(active, bin);
        if (lane == static_cast<uint32_t>(__ffs(peers) - 1))
          atomicAdd(&s_hist[bin], __popc(peers));
      }
    }
    __syncthreads();

    // Parallel descending scan of s_hist[nbins-1 .. 0] across all 256 threads
    uint32_t chunk_sz = nbins >> 8; // 8 for 2048, 4 for 1024
    uint32_t b_start = (nbins - 1u) - t * chunk_sz;
    uint32_t my_sum = 0u;
    for (uint32_t u = 0u; u < chunk_sz; ++u)
      my_sum += s_hist[b_start - u];

    uint32_t x = my_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= static_cast<uint32_t>(d))
        x += n;
    }
    if (lane == 31u)
      s_wcnt[sg] = x;
    __syncthreads();
    if (sg == 0u) {
      uint32_t w = (lane < 8u) ? s_wcnt[lane] : 0u;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
        if (lane >= static_cast<uint32_t>(d))
          w += n;
      }
      if (lane < 8u)
        s_wcnt[lane] = w;
    }
    __syncthreads();
    uint32_t my_pre = ((sg > 0u) ? s_wcnt[sg - 1u] : 0u) + x - my_sum;
    uint32_t rem = s_target;
    if (my_pre < rem && my_pre + my_sum >= rem) {
      uint32_t acc = my_pre;
      for (uint32_t u = 0u; u < chunk_sz; ++u) {
        uint32_t b = b_start - u;
        uint32_t cnt = s_hist[b];
        if (acc + cnt >= rem) {
          s_thresh = b;
          if (acc + cnt == rem) {
            s_exact_done = 1u;
            s_next_target = kDsaTopK;
          } else {
            s_next_target = rem - acc;
          }
          break;
        }
        acc += cnt;
      }
    }
    __syncthreads();
    if (t == 0u)
      s_target = s_next_target;
    __syncthreads();
    matched_prefix |= (s_thresh << shift);
    matched_mask |= (bmask << shift);
    if (s_exact_done != 0u)
      break;
  }

  uint32_t kth = matched_prefix;
  uint32_t eq_quota = s_target;
  bool exact_done = (s_exact_done != 0u);
  uint32_t lmask = (1u << lane) - 1u;
  uint32_t out_em = 0u;
  uint32_t eq_em = 0u;
  for (uint32_t j0 = 0u; j0 < c_end && out_em < kDsaTopK; j0 += 256u) {
    uint32_t j = j0 + t;
    bool is_gt = false;
    bool is_eq = false;
    if (j < c_end) {
      uint32_t ord = f32_to_radix_ord(__ldg(sr + j));
      if (exact_done) {
        is_gt = (ord >= kth);
      } else {
        is_gt = (ord > kth);
        is_eq = (ord == kth);
      }
    }
    bool take = is_gt;
    uint32_t eq_tot = 0u;
    if (!exact_done) {
      uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
      if (lane == 0u)
        s_wcnt[sg] = __popc(eq_m);
      __syncthreads();
      uint32_t eq_pre = 0u;
#pragma unroll
      for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < sg)
          eq_pre += s_wcnt[w];
        eq_tot += s_wcnt[w];
      }
      take = is_gt ||
             (is_eq && (eq_em + eq_pre + __popc(eq_m & lmask)) < eq_quota);
      __syncthreads();
    }
    uint32_t tk_m = __ballot_sync(0xffffffffu, take);
    if (lane == 0u)
      s_wcnt[sg] = __popc(tk_m);
    __syncthreads();
    uint32_t tk_pre = 0u, tk_tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
      if (w < sg)
        tk_pre += s_wcnt[w];
      tk_tot += s_wcnt[w];
    }
    uint32_t out_pos = out_em + tk_pre + __popc(tk_m & lmask);
    if (take && out_pos < kDsaTopK)
      dst[out_pos] = j;
    out_em += tk_tot;
    eq_em += eq_tot;
    __syncthreads();
  }
}

// Fast 1024-thread (32-warp) exact 3-pass radix top-2048 helper (ascending tie-break).
__device__ __forceinline__ void ix_topk_2048_1024t(const float *scores,
                                                   uint32_t c_end,
                                                   uint32_t *topk_idx) {
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_wcnt[32];
  __shared__ uint32_t s_thresh;
  __shared__ uint32_t s_target;
  __shared__ uint32_t s_next_target;
  __shared__ uint32_t s_exact_done;

  uint32_t t = threadIdx.x;
  uint32_t sg = t >> 5;
  uint32_t lane = t & 31u;
  if (t == 0u) {
    s_thresh = 0u;
    s_target = kDsaTopK;
    s_next_target = kDsaTopK;
    s_exact_done = 0u;
  }
  __syncthreads();

  constexpr int kShifts[3] = {21, 10, 0};
  constexpr uint32_t kNbins[3] = {2048u, 2048u, 1024u};
  constexpr uint32_t kMasks[3] = {0x7ffu, 0x7ffu, 0x3ffu};

  uint32_t matched_prefix = 0u;
  uint32_t matched_mask = 0u;
  for (int p = 0; p < 3; ++p) {
    uint32_t shift = static_cast<uint32_t>(kShifts[p]);
    uint32_t nbins = kNbins[p];
    uint32_t bmask = kMasks[p];
    for (uint32_t b = t; b < nbins; b += 1024u)
      s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t j0 = 0u; j0 < c_end; j0 += 1024u) {
      uint32_t j = j0 + t;
      bool valid = (j < c_end);
      uint32_t ord = valid ? f32_to_radix_ord(__ldg(scores + j)) : 0u;
      bool match = valid && ((ord & matched_mask) == matched_prefix);
      uint32_t active = __ballot_sync(0xffffffffu, match);
      if (match) {
        uint32_t bin = (ord >> shift) & bmask;
        uint32_t peers = __match_any_sync(active, bin);
        if (lane == static_cast<uint32_t>(__ffs(peers) - 1))
          atomicAdd(&s_hist[bin], __popc(peers));
      }
    }
    __syncthreads();

    uint32_t chunk_sz = nbins >> 10; // 2 for 2048, 1 for 1024
    uint32_t b_start = (nbins - 1u) - t * chunk_sz;
    uint32_t my_sum = 0u;
    for (uint32_t u = 0u; u < chunk_sz; ++u)
      my_sum += s_hist[b_start - u];

    uint32_t x = my_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= static_cast<uint32_t>(d))
        x += n;
    }
    if (lane == 31u)
      s_wcnt[sg] = x;
    __syncthreads();
    if (sg == 0u) {
      uint32_t w = s_wcnt[lane];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
        if (lane >= static_cast<uint32_t>(d))
          w += n;
      }
      s_wcnt[lane] = w;
    }
    __syncthreads();
    uint32_t my_pre = ((sg > 0u) ? s_wcnt[sg - 1u] : 0u) + x - my_sum;
    uint32_t rem = s_target;
    if (my_pre < rem && my_pre + my_sum >= rem) {
      uint32_t acc = my_pre;
      for (uint32_t u = 0u; u < chunk_sz; ++u) {
        uint32_t b = b_start - u;
        uint32_t cnt = s_hist[b];
        if (acc + cnt >= rem) {
          s_thresh = b;
          if (acc + cnt == rem) {
            s_exact_done = 1u;
            s_next_target = kDsaTopK;
          } else {
            s_next_target = rem - acc;
          }
          break;
        }
        acc += cnt;
      }
    }
    __syncthreads();
    if (t == 0u)
      s_target = s_next_target;
    __syncthreads();
    matched_prefix |= (s_thresh << shift);
    matched_mask |= (bmask << shift);
    if (s_exact_done != 0u)
      break;
  }

  uint32_t kth = matched_prefix;
  uint32_t eq_quota = s_target;
  bool exact_done = (s_exact_done != 0u);
  uint32_t lmask = (1u << lane) - 1u;
  uint32_t out_em = 0u;
  uint32_t eq_em = 0u;
  for (uint32_t j0 = 0u; j0 < c_end && out_em < kDsaTopK; j0 += 1024u) {
    uint32_t j = j0 + t;
    bool is_gt = false;
    bool is_eq = false;
    if (j < c_end) {
      uint32_t ord = f32_to_radix_ord(__ldg(scores + j));
      if (exact_done) {
        is_gt = (ord >= kth);
      } else {
        is_gt = (ord > kth);
        is_eq = (ord == kth);
      }
    }
    bool take = is_gt;
    uint32_t eq_tot = 0u;
    if (!exact_done) {
      uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
      if (lane == 0u)
        s_wcnt[sg] = __popc(eq_m);
      __syncthreads();
      if (sg == 0u) {
        uint32_t w = s_wcnt[lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
          if (lane >= static_cast<uint32_t>(d))
            w += n;
        }
        s_wcnt[lane] = w;
      }
      __syncthreads();
      uint32_t eq_pre = (sg > 0u) ? s_wcnt[sg - 1u] : 0u;
      eq_tot = s_wcnt[31];
      take = is_gt ||
             (is_eq && (eq_em + eq_pre + __popc(eq_m & lmask)) < eq_quota);
      __syncthreads();
    }
    uint32_t tk_m = __ballot_sync(0xffffffffu, take);
    if (lane == 0u)
      s_wcnt[sg] = __popc(tk_m);
    __syncthreads();
    if (sg == 0u) {
      uint32_t w = s_wcnt[lane];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
        if (lane >= static_cast<uint32_t>(d))
          w += n;
      }
      s_wcnt[lane] = w;
    }
    __syncthreads();
    uint32_t tk_pre = (sg > 0u) ? s_wcnt[sg - 1u] : 0u;
    uint32_t tk_tot = s_wcnt[31];
    uint32_t out_pos = out_em + tk_pre + __popc(tk_m & lmask);
    if (take && out_pos < kDsaTopK)
      topk_idx[out_pos] = j;
    out_em += tk_tot;
    eq_em += eq_tot;
    __syncthreads();
  }
}

__global__ void k_ix_topk_dev(const float *scores, const DevStepParams *params,
                              uint32_t *topk_idx) {
  uint32_t pos = params->pos;
  if (pos < kDsaTopK)
    return;
  ix_topk_2048_1024t(scores, pos + 1u, topk_idx);
}

__global__ void k_ix_topk_batch(const float *scores, uint32_t sp_base_pos,
                                uint32_t first_sp, uint32_t row_off,
                                uint32_t row_stride, uint32_t *topk_idx) {
  uint32_t r_loc = blockIdx.x;
  uint32_t sp_r = row_off + r_loc;
  uint32_t pos = sp_base_pos + sp_r;
  uint32_t b = first_sp + sp_r;
  ix_topk_2048_body(scores + static_cast<size_t>(r_loc) * row_stride, pos + 1u,
                    topk_idx + static_cast<size_t>(b) * kDsaTopK);
}

// FlashDecoding Split-K BF16-KV causal MQA single-token decode attention.
// Handles dense (pos < 2048), DSA sparse top-2048 (pos >= 2048 && use_sparse),
// and unbounded online-softmax dense fallback (pos >= 2048 && !use_sparse)
// with 512 CTAs (16 heads x 32 splits) saturating Blackwell's 188 SMs.
__device__ __forceinline__ void attn_decode_split_body(
    const uint16_t *kv_cache, uint32_t pos, const uint32_t *topk_idx,
    bool use_sparse, const float *q, float *split_out, float2 *split_ml) {
  uint32_t h = blockIdx.x;
  uint32_t s = blockIdx.y;
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;

  bool sparse = use_sparse && (pos >= kDsaTopK);
  uint32_t n_keys = sparse ? kDsaTopK : (pos + 1u);
  uint32_t per_split = (n_keys + kAttnSplits - 1u) / kAttnSplits;
  uint32_t m_start = s * per_split;
  uint32_t m_end = min(n_keys, m_start + per_split);
  uint32_t slot = h * kAttnSplits + s;
  if (m_start >= m_end) {
    if (tid == 0u)
      split_ml[slot] = make_float2(-CUDART_INF_F, 0.0f);
    return;
  }

  __shared__ float s_q[256];
  __shared__ float s_w[64];
  __shared__ uint32_t s_idx[64];
  __shared__ float s_red_max[2];
  __shared__ float s_red_sum[2];

  s_q[tid] = q[h * 256u + tid];
  __syncthreads();

  const float4 *sq4 = reinterpret_cast<const float4 *>(s_q);
  float4 q0 = sq4[lane * 2];
  float4 q1 = sq4[lane * 2 + 1];

  float run_max = -CUDART_INF_F;
  float run_sum = 0.0f;
  float acc_v = 0.0f;

  for (uint32_t base = m_start; base < m_end; base += 64u) {
    uint32_t tn = min(64u, m_end - base);
    if (tid < tn)
      s_idx[tid] = sparse ? __ldg(topk_idx + base + tid) : (base + tid);
    __syncthreads();

    for (uint32_t i = wid; i < tn; i += 8u) {
      uint32_t t_idx = s_idx[i];
      uint4 kv = kv_read8(kv_cache,t_idx,lane*8u);
      float k0 = __uint_as_float((kv.x & 0xffffu) << 16);
      float k1 = __uint_as_float(kv.x & 0xffff0000u);
      float k2 = __uint_as_float((kv.y & 0xffffu) << 16);
      float k3 = __uint_as_float(kv.y & 0xffff0000u);
      float k4 = __uint_as_float((kv.z & 0xffffu) << 16);
      float k5 = __uint_as_float(kv.z & 0xffff0000u);
      float k6 = __uint_as_float((kv.w & 0xffffu) << 16);
      float k7 = __uint_as_float(kv.w & 0xffff0000u);
      float dot = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
      dot = fmaf(q1.x, k4, fmaf(q1.y, k5, fmaf(q1.z, k6, fmaf(q1.w, k7, dot))));
      float sc = warp_sum_f32(dot) * 0.0625f;
      if (lane == 0)
        s_w[i] = sc;
    }
    __syncthreads();

    if (wid < 2) {
      float lv = (tid < tn) ? s_w[tid] : -CUDART_INF_F;
      float wm = warp_max_f32(lv);
      if (lane == 0)
        s_red_max[wid] = wm;
    }
    __syncthreads();
    float tile_max = fmaxf(s_red_max[0], s_red_max[1]);
    float new_max = fmaxf(run_max, tile_max);
    float old_scale = (run_sum == 0.0f) ? 0.0f : expf(run_max - new_max);

    if (wid < 2) {
      float e = (tid < tn) ? expf(s_w[tid] - new_max) : 0.0f;
      if (tid < tn)
        s_w[tid] = e;
      float ws = warp_sum_f32(e);
      if (lane == 0)
        s_red_sum[wid] = ws;
    }
    __syncthreads();
    float tile_sum = s_red_sum[0] + s_red_sum[1];

    acc_v *= old_scale;
    uint32_t i = 0u;
    for (; i + 4u <= tn; i += 4u) {
      uint32_t t0 = s_idx[i + 0u];
      uint32_t t1 = s_idx[i + 1u];
      uint32_t t2 = s_idx[i + 2u];
      uint32_t t3 = s_idx[i + 3u];
      float v0 = bf16_to_f32(
          kv_read(kv_cache,t0,256u+tid));
      float v1 = bf16_to_f32(
          kv_read(kv_cache,t1,256u+tid));
      float v2 = bf16_to_f32(
          kv_read(kv_cache,t2,256u+tid));
      float v3 = bf16_to_f32(
          kv_read(kv_cache,t3,256u+tid));
      acc_v = fmaf(s_w[i + 0u], v0, acc_v);
      acc_v = fmaf(s_w[i + 1u], v1, acc_v);
      acc_v = fmaf(s_w[i + 2u], v2, acc_v);
      acc_v = fmaf(s_w[i + 3u], v3, acc_v);
    }
    for (; i < tn; ++i) {
      float vv = bf16_to_f32(
          kv_read(kv_cache,s_idx[i],256u+tid));
      acc_v = fmaf(s_w[i], vv, acc_v);
    }

    run_sum = run_sum * old_scale + tile_sum;
    run_max = new_max;
    __syncthreads();
  }

  split_out[static_cast<size_t>(slot) * 256u + tid] = acc_v;
  if (tid == 0u)
    split_ml[slot] = make_float2(run_max, run_sum);
}

__global__ void k_attn_decode_split(const uint16_t *kv_cache, uint32_t pos,
                                    const uint32_t *topk_idx,
                                    uint32_t use_sparse, const float *q,
                                    float *split_out, float2 *split_ml) {
  attn_decode_split_body(kv_cache, pos, topk_idx, use_sparse != 0u, q,
                         split_out, split_ml);
}

__global__ void k_attn_decode_split_dev(const uint16_t *kv_cache,
                                        const DevStepParams *params,
                                        const uint32_t *topk_idx,
                                        uint32_t use_sparse, const float *q,
                                        float *split_out, float2 *split_ml) {
  attn_decode_split_body(kv_cache, params->pos, topk_idx, use_sparse != 0u, q,
                         split_out, split_ml);
}

__global__ void k_attn_decode_reduce(const float *split_out,
                                     const float2 *split_ml, float *y,
                                     uint16_t *y_bf16) {
  __shared__ float s_scale[kAttnSplits];
  __shared__ float s_inv_denom;
  uint32_t h = blockIdx.x;
  uint32_t tid = threadIdx.x;

  if (tid < kAttnSplits) {
    float2 ml = split_ml[h * kAttnSplits + tid];
    float gmax = warp_max_f32(ml.x);
    float sc = (ml.y > 0.0f) ? expf(ml.x - gmax) : 0.0f;
    float denom = warp_sum_f32(ml.y * sc);
    s_scale[tid] = sc;
    if (tid == 0u)
      s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  const float *head_out =
      split_out + static_cast<size_t>(h * kAttnSplits) * 256u + tid;
#pragma unroll
  for (uint32_t s = 0u; s < kAttnSplits; ++s) {
    float sc = s_scale[s];
    if (sc != 0.0f)
      acc = fmaf(sc, head_out[static_cast<size_t>(s) * 256u], acc);
  }
  float out = acc * s_inv_denom;
  y[h * 256u + tid] = out;
  if (y_bf16)
    y_bf16[h * 256u + tid] = f32_to_bf16_bits(out);
}

__global__ void k_act_ffn(float *buf, uint16_t *buf_bf16, uint32_t width) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width) {
    float h = bf16_round(buf[i]);
    float act = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
    float out = bf16_round(act * act);
    buf[i] = out;
    if (buf_bf16)
      buf_bf16[i] = f32_to_bf16_bits(out);
  }
}

__global__ void k_route_topk10_batch(const float *logits, const float *bias,
                                     uint32_t *ids_out, float *mass_out) {
  __shared__ float s_prob[512];
  __shared__ float s_score[512];
  __shared__ float s_wval[8];
  __shared__ uint32_t s_widx[8];
  __shared__ float s_total;

  uint32_t t = blockIdx.x;
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  const float *lt = logits + static_cast<size_t>(t) * 512;
  uint32_t *idst = ids_out + static_cast<size_t>(t) * 10;
  float *mdst = mass_out + static_cast<size_t>(t) * 10;

  for (uint32_t i = tid; i < 512; i += 256) {
    float p = d_sigmoid(lt[i]);
    s_prob[i] = p;
    s_score[i] = p + bias[i];
  }
  if (tid == 0)
    s_total = 0.0f;
  __syncthreads();

  for (int k = 0; k < 10; ++k) {
    float v0 = s_score[tid];
    float v1 = s_score[tid + 256];
    float bv = v0;
    uint32_t bi = tid;
    if (v1 > bv) {
      bv = v1;
      bi = tid + 256;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_wval[wid] = bv;
      s_widx[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_wval[lane] : -CUDART_INF_F;
      uint32_t ri = (lane < 8) ? s_widx[lane] : 512u;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, rv, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
        if (ov > rv || (ov == rv && oi < ri)) {
          rv = ov;
          ri = oi;
        }
      }
      if (lane == 0) {
        idst[k] = ri;
        float mp = s_prob[ri];
        mdst[k] = mp;
        s_total += mp;
        s_score[ri] = -CUDART_INF_F;
      }
    }
    __syncthreads();
  }
  if (tid < 10)
    mdst[tid] *= 3.16f / s_total;
}

// Fast 4-warp (128-thread, 4 reg elems/thread) top-10 MoE router for single-token decode.
// Only 1 __syncthreads() per selection (exact ascending tie-break).
__global__ void k_route_topk10_step(const float *logits, const float *bias,
                                    uint32_t *ids_out, float *mass_out) {
  __shared__ float s_wval[4];
  __shared__ uint32_t s_widx[4];
  __shared__ float s_wp[4];
  __shared__ uint32_t s_win_id;

  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  float prob[4];
  float score[4];
#pragma unroll
  for (uint32_t k = 0u; k < 4u; ++k) {
    uint32_t i = tid + k * 128u;
    float p = d_sigmoid(__ldg(logits + i));
    prob[k] = p;
    score[k] = p + __ldg(bias + i);
  }

  float total = 0.0f;
  uint32_t my_win_id = 0u;
  float my_win_p = 0.0f;

  for (uint32_t sel = 0u; sel < 10u; ++sel) {
    float bv = score[0];
    uint32_t bi = tid;
    float bp = prob[0];
#pragma unroll
    for (uint32_t k = 1u; k < 4u; ++k) {
      if (score[k] > bv) {
        bv = score[k];
        bi = tid + k * 128u;
        bp = prob[k];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      float op = __shfl_xor_sync(0xffffffffu, bp, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
      }
    }
    if (lane == 0) {
      s_wval[wid] = bv;
      s_widx[wid] = bi;
      s_wp[wid] = bp;
    }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 4) ? s_wval[lane] : -CUDART_INF_F;
      uint32_t ri = (lane < 4) ? s_widx[lane] : 512u;
      float rp = (lane < 4) ? s_wp[lane] : 0.0f;
#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, rv, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
        float op = __shfl_xor_sync(0xffffffffu, rp, off);
        if (ov > rv || (ov == rv && oi < ri)) {
          rv = ov;
          ri = oi;
          rp = op;
        }
      }
      if (lane == 0)
        s_win_id = ri;
      ri = __shfl_sync(0xffffffffu, ri, 0);
      rp = __shfl_sync(0xffffffffu, rp, 0);
      if (lane == static_cast<int>(sel)) {
        my_win_id = ri;
        my_win_p = rp;
      }
      total += rp;
    }
    __syncthreads();
    uint32_t win = s_win_id;
    if ((win & 127u) == tid) {
      uint32_t wk = win >> 7;
      if (wk == 0u) score[0] = -CUDART_INF_F;
      else if (wk == 1u) score[1] = -CUDART_INF_F;
      else if (wk == 2u) score[2] = -CUDART_INF_F;
      else score[3] = -CUDART_INF_F;
    }
  }
  if (wid == 0 && lane < 10) {
    float inv_tot = 3.16f / total;
    ids_out[lane] = my_win_id;
    mass_out[lane] = my_win_p * inv_tot;
  }
}

// Pure-register decode MXFP4 MoE W1 + sq-tanh (zero smem, zero barriers, 2 rows/warp, 4 warps/CTA).
__global__ void k_moe_w1_act(const DevView *bank, uint32_t layer_base,
                             const uint32_t *expert_ids,
                             const uint16_t *low_bf16, uint16_t *h_bf16_out) {
  uint32_t e = blockIdx.y;
  uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= 4096u)
    return;
  int lane = threadIdx.x & 31;
  uint32_t eid = expert_ids[e];
  const DevView &w = bank[layer_base + 32 + 2 * eid];
  const uint8_t *w_row0 = w.data + static_cast<size_t>(row0) * 384u;
  const uint8_t *s_row0 = w.scale + static_cast<size_t>(row0) * 24u;
  float sum0, sum1;
  mxfp4_row_dot2_reg(w_row0, s_row0, w_row0 + 384u, s_row0 + 24u, low_bf16,
                     768u, lane, sum0, sum1);
  if (lane == 0) {
    float h0 = bf16_round(sum0);
    float a0 = (h0 > 0.0f) ? bf16_round(16.0f * tanhf(h0 / 16.0f)) : 0.0f;
    float h1 = bf16_round(sum1);
    float a1 = (h1 > 0.0f) ? bf16_round(16.0f * tanhf(h1 / 16.0f)) : 0.0f;
    h_bf16_out[e * 4096u + row0] = f32_to_bf16_bits(bf16_round(a0 * a0));
    h_bf16_out[e * 4096u + row0 + 1u] = f32_to_bf16_bits(bf16_round(a1 * a1));
  }
}

// Pure-register decode MXFP4 MoE W2 (zero smem, zero barriers, 2 rows/warp, 4 warps/CTA -> 960 CTAs).
__global__ void k_moe_w2(const DevView *bank, uint32_t layer_base,
                         const uint32_t *expert_ids,
                         const uint16_t *h_bf16_in, float *tmp_out) {
  uint32_t e = blockIdx.y;
  uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= 768u)
    return;
  int lane = threadIdx.x & 31;
  uint32_t eid = expert_ids[e];
  const DevView &w = bank[layer_base + 33 + 2 * eid];
  const uint8_t *w_row0 = w.data + static_cast<size_t>(row0) * 2048u;
  const uint8_t *s_row0 = w.scale + static_cast<size_t>(row0) * 128u;
  float sum0, sum1;
  mxfp4_row_dot2_reg(w_row0, s_row0, w_row0 + 2048u, s_row0 + 128u,
                     h_bf16_in + e * 4096u, 4096u, lane, sum0, sum1);
  if (lane == 0) {
    tmp_out[e * 768u + row0] = bf16_round(sum0);
    tmp_out[e * 768u + row0 + 1u] = bf16_round(sum1);
  }
}

__global__ void k_moe_accum_norm_batch(const float *tmp, const float *mass,
                                       const uint16_t *norm_w, float *accum_out,
                                       uint16_t *accum_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = blockIdx.x;
  const float *tmpt = tmp + static_cast<size_t>(t) * 10 * 768;
  const float *masst = mass + static_cast<size_t>(t) * 10;
  float *outt = accum_out + static_cast<size_t>(t) * 768;
  uint16_t *outb = accum_bf16 ? (accum_bf16 + static_cast<size_t>(t) * 768)
                              : nullptr;

  float m[10];
#pragma unroll
  for (int e = 0; e < 10; ++e)
    m[e] = masst[e];

  float vals[3];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t j = threadIdx.x + k * 256;
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 10; ++e)
      acc += m[e] * tmpt[e * 768 + j];
    vals[k] = acc;
    ss = fmaf(acc, acc, ss);
  }
  ss = warp_sum_f32(ss);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total_ss = (lane < 8) ? s_warp[lane] : 0.0f;
  total_ss = warp_sum_f32(total_ss);
  if (threadIdx.x == 0)
    s_warp[0] = 1.0f / sqrtf(total_ss / 768.0f + 1e-5f);
  __syncthreads();
  float inv = s_warp[0];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t j = threadIdx.x + k * 256;
    float out = bf16_round(vals[k] * inv * bf16_to_f32(__ldg(norm_w + j)));
    outt[j] = out;
    if (outb)
      outb[j] = f32_to_bf16_bits(out);
  }
}

__global__ void k_moe_accum_norm_bf16_batch(const uint16_t *tmp_bf16,
                                            const float *mass,
                                            const uint16_t *norm_w,
                                            uint16_t *accum_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = blockIdx.x;
  const uint16_t *tmpt = tmp_bf16 + static_cast<size_t>(t) * 10 * 768;
  const float *masst = mass + static_cast<size_t>(t) * 10;
  uint16_t *outb = accum_bf16 + static_cast<size_t>(t) * 768;

  float m[10];
#pragma unroll
  for (int e = 0; e < 10; ++e)
    m[e] = masst[e];

  float vals[3];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t j = threadIdx.x + k * 256;
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 10; ++e)
      acc += m[e] * bf16_to_f32(__ldg(tmpt + e * 768 + j));
    vals[k] = acc;
    ss = fmaf(acc, acc, ss);
  }
  ss = warp_sum_f32(ss);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total_ss = (lane < 8) ? s_warp[lane] : 0.0f;
  total_ss = warp_sum_f32(total_ss);
  if (threadIdx.x == 0)
    s_warp[0] = 1.0f / sqrtf(total_ss / 768.0f + 1e-5f);
  __syncthreads();
  float inv = s_warp[0];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t j = threadIdx.x + k * 256;
    float out = bf16_round(vals[k] * inv * bf16_to_f32(__ldg(norm_w + j)));
    outb[j] = f32_to_bf16_bits(out);
  }
}

__global__ void k_add_bf(float *dst, const float *rhs, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = bf16_round(dst[i] + rhs[i]);
}

// ---------------- Batched Prefill Kernels ----------------

__global__ void k_embed_batch(const uint16_t *emb, const uint32_t *tokens,
                              uint16_t *x_bf16) {
  uint32_t t = blockIdx.y;
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kDim) {
    uint64_t tok = tokens ? tokens[t] : t;
    uint16_t v = __ldg(emb + tok * kDim + i);
    uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
    xt[i] = v;
    xt[kDim + i] = v;
    xt[2 * kDim + i] = v;
  }
}

__global__ void k_combine_batch(const uint16_t *x_bf16,
                                const uint16_t *read_logit,
                                const uint16_t *norm_w, uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = blockIdx.x;
  const uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  uint16_t *yb = y_bf16 + static_cast<size_t>(t) * kDim;
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));
  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    vals[k] = bf16_round(bf16_to_f32(xt[i]) * c0 +
                         bf16_to_f32(xt[kDim + i]) * c1 +
                         bf16_to_f32(xt[2 * kDim + i]) * c2);
  }
  block_rmsnorm_3072(vals, norm_w, nullptr, yb, s_warp);
}

__global__ void k_combine_last_bf16(const uint16_t *x_bf16, uint32_t last_t,
                                    const uint16_t *read_logit,
                                    const uint16_t *norm_w, float *y_f32,
                                    uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  const uint16_t *xt = x_bf16 + static_cast<size_t>(last_t) * 9216u;
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));
  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    vals[k] = bf16_round(bf16_to_f32(xt[i]) * c0 +
                         bf16_to_f32(xt[kDim + i]) * c1 +
                         bf16_to_f32(xt[2 * kDim + i]) * c2);
  }
  block_rmsnorm_3072(vals, norm_w, y_f32, y_bf16, s_warp);
}

__global__ void k_write_back_batch(uint16_t *x_bf16, const uint16_t *rate_w,
                                   const uint16_t *keep_w,
                                   const uint16_t *update_bf16) {
  uint32_t t = blockIdx.y;
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kDim)
    return;
  uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  float u = bf16_to_f32(update_bf16[static_cast<size_t>(t) * kDim + i]);
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float a = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + r))));
    float b =
        bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + r))));
    xt[r * kDim + i] =
        f32_to_bf16_bits(bf16_round(b * bf16_to_f32(xt[r * kDim + i]) + a * u));
  }
}

__global__ void k_write_back_add_batch(uint16_t *x_bf16, const uint16_t *rate_w,
                                       const uint16_t *keep_w,
                                       const uint16_t *upd_a,
                                       const uint16_t *upd_b) {
  uint32_t t = blockIdx.y;
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kDim)
    return;
  uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  size_t off = static_cast<size_t>(t) * kDim + i;
  float u = bf16_round(bf16_to_f32(upd_a[off]) + bf16_to_f32(upd_b[off]));
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float a = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + r))));
    float b =
        bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + r))));
    xt[r * kDim + i] =
        f32_to_bf16_bits(bf16_round(b * bf16_to_f32(xt[r * kDim + i]) + a * u));
  }
}

// Fused batched write_back(X, update) + combine(X -> y_bf16) in 1 block per token
__global__ void k_wb_combine_batch(uint16_t *x_bf16, uint32_t t_base,
                                   const uint16_t *rate_w,
                                   const uint16_t *keep_w,
                                   const uint16_t *update_bf16,
                                   const uint16_t *read_logit,
                                   const uint16_t *norm_w, float *y_f32,
                                   uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = t_base + blockIdx.x;
  uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  const uint16_t *ut = update_bf16 + static_cast<size_t>(t) * kDim;
  float *yf = y_f32 ? (y_f32 + static_cast<size_t>(blockIdx.x) * kDim) : nullptr;
  uint16_t *yb =
      y_bf16 ? (y_bf16 + static_cast<size_t>(blockIdx.x) * kDim) : nullptr;

  float a0 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 0))));
  float a1 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 1))));
  float a2 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 2))));
  float b0 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 0))));
  float b1 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 1))));
  float b2 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 2))));
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));

  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float u = bf16_to_f32(ut[i]);
    float x0 = bf16_round(b0 * bf16_to_f32(xt[i]) + a0 * u);
    float x1 = bf16_round(b1 * bf16_to_f32(xt[kDim + i]) + a1 * u);
    float x2 = bf16_round(b2 * bf16_to_f32(xt[2 * kDim + i]) + a2 * u);
    xt[i] = f32_to_bf16_bits(x0);
    xt[kDim + i] = f32_to_bf16_bits(x1);
    xt[2 * kDim + i] = f32_to_bf16_bits(x2);
    vals[k] = bf16_round(x0 * c0 + x1 * c1 + x2 * c2);
  }
  block_rmsnorm_3072(vals, norm_w, yf, yb, s_warp);
}

// Fused batched add_bf(upd_a, upd_b) + write_back(X) + combine(X -> y)
__global__ void k_wb_add_combine_batch(
    uint16_t *x_bf16, uint32_t t_base, const uint16_t *rate_w,
    const uint16_t *keep_w, const uint16_t *upd_a, const uint16_t *upd_b,
    const uint16_t *read_logit, const uint16_t *norm_w, float *y_f32,
    uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = t_base + blockIdx.x;
  uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  const uint16_t *ua = upd_a + static_cast<size_t>(t) * kDim;
  const uint16_t *ub = upd_b + static_cast<size_t>(t) * kDim;
  float *yf = y_f32 ? (y_f32 + static_cast<size_t>(blockIdx.x) * kDim) : nullptr;
  uint16_t *yb =
      y_bf16 ? (y_bf16 + static_cast<size_t>(blockIdx.x) * kDim) : nullptr;

  float a0 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 0))));
  float a1 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 1))));
  float a2 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 2))));
  float b0 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 0))));
  float b1 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 1))));
  float b2 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 2))));
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));

  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float u = bf16_round(bf16_to_f32(ua[i]) + bf16_to_f32(ub[i]));
    float x0 = bf16_round(b0 * bf16_to_f32(xt[i]) + a0 * u);
    float x1 = bf16_round(b1 * bf16_to_f32(xt[kDim + i]) + a1 * u);
    float x2 = bf16_round(b2 * bf16_to_f32(xt[2 * kDim + i]) + a2 * u);
    xt[i] = f32_to_bf16_bits(x0);
    xt[kDim + i] = f32_to_bf16_bits(x1);
    xt[2 * kDim + i] = f32_to_bf16_bits(x2);
    vals[k] = bf16_round(x0 * c0 + x1 * c1 + x2 * c2);
  }
  block_rmsnorm_3072(vals, norm_w, yf, yb, s_warp);
}

// Fused batched MoE mid-block: combine(old X -> shortcut) + write_back(X, upd) + combine(new X -> Y)
__global__ void k_wb_combine2_batch(
    uint16_t *x_bf16, const uint16_t *sc_rl, const uint16_t *sc_nw,
    uint16_t *sc_bf16, const uint16_t *rate_w, const uint16_t *keep_w,
    const uint16_t *update_bf16, const uint16_t *y_rl, const uint16_t *y_nw,
    uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  uint32_t t = blockIdx.x;
  uint16_t *xt = x_bf16 + static_cast<size_t>(t) * 9216u;
  const uint16_t *ut = update_bf16 + static_cast<size_t>(t) * kDim;
  uint16_t *scb = sc_bf16 + static_cast<size_t>(t) * kDim;
  uint16_t *yb = y_bf16 + static_cast<size_t>(t) * kDim;

  float s0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(sc_rl + 0))));
  float s1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(sc_rl + 1))));
  float s2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(sc_rl + 2))));
  float a0 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 0))));
  float a1 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 1))));
  float a2 = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + 2))));
  float b0 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 0))));
  float b1 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 1))));
  float b2 = bf16_round(1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + 2))));
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(y_rl + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(y_rl + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(y_rl + 2))));

  float sc_vals[12];
  float y_vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256;
    float ox0 = bf16_to_f32(xt[i]);
    float ox1 = bf16_to_f32(xt[kDim + i]);
    float ox2 = bf16_to_f32(xt[2 * kDim + i]);
    sc_vals[k] = bf16_round(ox0 * s0 + ox1 * s1 + ox2 * s2);
    float u = bf16_to_f32(ut[i]);
    float nx0 = bf16_round(b0 * ox0 + a0 * u);
    float nx1 = bf16_round(b1 * ox1 + a1 * u);
    float nx2 = bf16_round(b2 * ox2 + a2 * u);
    xt[i] = f32_to_bf16_bits(nx0);
    xt[kDim + i] = f32_to_bf16_bits(nx1);
    xt[2 * kDim + i] = f32_to_bf16_bits(nx2);
    y_vals[k] = bf16_round(nx0 * c0 + nx1 * c1 + nx2 * c2);
  }
  block_rmsnorm_3072(sc_vals, sc_nw, nullptr, scb, s_warp);
  __syncthreads();
  block_rmsnorm_3072(y_vals, y_nw, nullptr, yb, s_warp);
}

__global__ void k_act_ffn_bf16(uint16_t *buf_bf16, uint32_t width) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width) {
    float h = bf16_to_f32(buf_bf16[i]);
    float act = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
    buf_bf16[i] = f32_to_bf16_bits(bf16_round(act * act));
  }
}

__global__ void k_mm_bf16_fallback_f32(const uint16_t *w,
                                       const uint16_t *x_bf16, float *y,
                                       uint32_t m, uint32_t n, uint32_t T,
                                       uint32_t ldc) {
  uint32_t t = blockIdx.y;
  uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m || t >= T)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w + static_cast<size_t>(row) * n,
                           x_bf16 + static_cast<size_t>(t) * n, n, lane);
  if (lane == 0)
    y[static_cast<size_t>(t) * ldc + row] = acc;
}

__global__ void k_mm_bf16_fallback_bf16(const uint16_t *w,
                                        const uint16_t *x_bf16,
                                        uint16_t *y_bf16, uint32_t m,
                                        uint32_t n, uint32_t T, uint32_t ldc) {
  uint32_t t = blockIdx.y;
  uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m || t >= T)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w + static_cast<size_t>(row) * n,
                           x_bf16 + static_cast<size_t>(t) * n, n, lane);
  if (lane == 0)
    y_bf16[static_cast<size_t>(t) * ldc + row] =
        f32_to_bf16_bits(bf16_round(acc));
}

__device__ __forceinline__ float conv_tap_bf16(const float *history,
                                               const uint16_t *src, int b,
                                               uint32_t n, uint32_t src_stride,
                                               uint32_t i) {
  if (b < 0)
    return history[static_cast<size_t>(b + 3) * n + i];
  return bf16_to_f32(__ldg(src + static_cast<size_t>(b) * src_stride + i));
}

// Sliding-window head-major Q+K+V batched conv1d: grid = (132, ceil(T/16)), block = 128.
// Loads conv weights ONCE per 16 tokens, reads each token ONCE, and writes head-major dq/dk/dv
// directly (zero copy-back!).
__global__ void k_conv_norm_qkv_head_batch(const float *rec_hist,
                                           const uint16_t *wq,
                                           const uint16_t *wk,
                                           const uint16_t *wv,
                                           const uint16_t *prec_in_bf16,
                                           float *dq, float *dk, float *dv,
                                           uint32_t T) {
  __shared__ float s_warp[4];
  uint32_t b = blockIdx.x;
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  uint32_t t_start = blockIdx.y * 16u;
  if (t_start >= T)
    return;
  uint32_t t_end = min(T, t_start + 16u);

  const float *hist;
  const uint16_t *w;
  const uint16_t *src;
  uint32_t n, i, norm_mode;
  if (b < 24u) {
    hist = rec_hist;
    w = wq;
    src = prec_in_bf16;
    n = 3072u;
    i = b * 128u + tid;
    norm_mode = 1u;
  } else if (b < 96u) {
    hist = rec_hist + 9216u;
    w = wk;
    src = prec_in_bf16 + 3072u;
    n = 9216u;
    i = (b - 24u) * 128u + tid;
    norm_mode = 2u;
  } else {
    hist = rec_hist + 36864u;
    w = wv;
    src = prec_in_bf16 + 12288u;
    n = 4608u;
    i = (b - 96u) * 128u + tid;
    norm_mode = 0u;
  }

  float w0 = bf16_to_f32(__ldg(w + 4u * i + 0u));
  float w1 = bf16_to_f32(__ldg(w + 4u * i + 1u));
  float w2 = bf16_to_f32(__ldg(w + 4u * i + 2u));
  float w3 = bf16_to_f32(__ldg(w + 4u * i + 3u));

  int ts = static_cast<int>(t_start);
  float h0 = conv_tap_bf16(hist, src, ts - 3, n, kRecInCols, i);
  float h1 = conv_tap_bf16(hist, src, ts - 2, n, kRecInCols, i);
  float h2 = conv_tap_bf16(hist, src, ts - 1, n, kRecInCols, i);

  for (uint32_t t = t_start; t < t_end; ++t) {
    float now = bf16_to_f32(
        __ldg(src + static_cast<size_t>(t) * kRecInCols + i));
    float z = h0 * w0 + h1 * w1 + h2 * w2 + now * w3;
    h0 = h1;
    h1 = h2;
    h2 = now;
    float val = bf16_round(z * d_sigmoid(z));
    if (norm_mode == 0u) {
      uint32_t v_blk = b - 96u;
      uint32_t m = v_blk * 2u + (tid >> 6);
      uint32_t h = m / 3u;
      uint32_t r = m - h * 3u;
      uint32_t vc = tid & 63u;
      dv[(static_cast<size_t>(h) * T + t) * 192u + r * 64u + vc] = val;
    } else {
      float ss = warp_sum_f32(val * val);
      if (lane == 0)
        s_warp[wid] = ss;
      __syncthreads();
      float total = (lane < 4) ? s_warp[lane] : 0.0f;
      total = warp_sum_f32(total);
      if (tid == 0u) {
        float scale = (norm_mode == 1u) ? (1.0f / sqrtf(128.0f)) : 1.0f;
        s_warp[0] = scale / sqrtf(1e-6f + total);
      }
      __syncthreads();
      float out = val * s_warp[0];
      if (norm_mode == 1u) {
        dq[(static_cast<size_t>(b) * T + t) * 128u + tid] = out;
      } else {
        uint32_t m = b - 24u;
        uint32_t h = m / 3u;
        uint32_t r = m - h * 3u;
        dk[(static_cast<size_t>(h) * T + t) * 384u + r * 128u + tid] = out;
      }
    }
  }
}

// Tiny history-only shift (50K floats = 200 KB, zero copy-back!): grid = 132, block = 128.
__global__ void k_conv_shift_qkv_hist(float *rec_hist,
                                      const uint16_t *prec_in_bf16,
                                      uint32_t T) {
  uint32_t b = blockIdx.x;
  float *hist;
  const uint16_t *src;
  uint32_t n, i;
  if (b < 24u) {
    hist = rec_hist;
    src = prec_in_bf16;
    n = 3072u;
    i = b * 128u + threadIdx.x;
  } else if (b < 96u) {
    hist = rec_hist + 9216u;
    src = prec_in_bf16 + 3072u;
    n = 9216u;
    i = (b - 24u) * 128u + threadIdx.x;
  } else {
    hist = rec_hist + 36864u;
    src = prec_in_bf16 + 12288u;
    n = 4608u;
    i = (b - 96u) * 128u + threadIdx.x;
  }
  int ti = static_cast<int>(T);
  float nh0 = conv_tap_bf16(hist, src, ti - 3, n, kRecInCols, i);
  float nh1 = conv_tap_bf16(hist, src, ti - 2, n, kRecInCols, i);
  float nh2 = conv_tap_bf16(hist, src, ti - 1, n, kRecInCols, i);
  hist[i] = nh0;
  hist[n + i] = nh1;
  hist[2 * n + i] = nh2;
}

// Precompute per-(head, token) decay + 3 betas ONCE (eliminates 64x*32x redundant SFU expf/log1pf!)
__global__ void k_delta_prep(const uint16_t *prec_in_bf16,
                             const uint16_t *a_log_w,
                             const uint16_t *dt_bias_w, float4 *db_out,
                             uint32_t T) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t total = 24u * T;
  if (idx >= total)
    return;
  uint32_t h = idx / T;
  uint32_t t = idx - h * T;
  float a_log = bf16_to_f32(__ldg(a_log_w + h));
  float dt_bias = bf16_to_f32(__ldg(dt_bias_w + h));
  size_t base = static_cast<size_t>(t) * kRecInCols;
  float d_in = bf16_to_f32(__ldg(prec_in_bf16 + base + 18504u + h));
  float d_val = expf(-expf(a_log) * d_softplus(d_in + dt_bias));
  const uint16_t *bp = prec_in_bf16 + base + 18432u + h * 3u;
  float b0 = d_sigmoid(bf16_to_f32(__ldg(bp + 0u)));
  float b1 = d_sigmoid(bf16_to_f32(__ldg(bp + 1u)));
  float b2 = d_sigmoid(bf16_to_f32(__ldg(bp + 2u)));
  db_out[idx] = make_float4(d_val, b0, b1, b2);
}

// Single-wave shared-memory prefetched (KT=16), zero-SFU, 1-vc/warp head-major GDP3 recurrence.
// grid = 24 * 7 = 168 blocks (<= 188 SMs on Blackwell -> 1 wave, zero tail), block = 320 (10 warps).
// Per head: block 0 handles vc 0..9 (10 warps), blocks 1..6 handle 9 vc each (10 + 6*9 = 64).
// 100% bit-identical FMA order to k_delta_step.
__global__ void k_delta_batch_hm(float *state, const float *dq, const float *dk,
                                 const float *dv, const float4 *db_in, float *y,
                                 uint32_t T) {
  constexpr uint32_t KT = 16u;
  __shared__ float4 s_db[KT];
  __shared__ float s_k[KT * 384u];
  __shared__ float s_q[KT * 128u];
  __shared__ float s_v[KT * 30u]; // 16 tokens x 3 r x up to 10 vc cols

  uint32_t tid = threadIdx.x;
  uint32_t wid = tid >> 5;
  int lane = tid & 31;
  uint32_t h = blockIdx.x / 7u;
  uint32_t blk = blockIdx.x - h * 7u;
  uint32_t vc_start = (blk == 0u) ? 0u : (10u + (blk - 1u) * 9u);
  uint32_t vc_cnt = (blk == 0u) ? 10u : 9u;
  uint32_t vc = vc_start + wid;

  float4 *st4 = nullptr;
  float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (wid < vc_cnt) {
    st4 = reinterpret_cast<float4 *>(state + (h * 64u + vc) * 128u);
    a = st4[lane];
  }

  const float *dq_h = dq + static_cast<size_t>(h) * T * 128u;
  const float *dk_h = dk + static_cast<size_t>(h) * T * 384u;
  const float *dv_h = dv + static_cast<size_t>(h) * T * 192u;
  const float4 *db_h = db_in + static_cast<size_t>(h) * T;

  for (uint32_t t0 = 0u; t0 < T; t0 += KT) {
    uint32_t tk = min(KT, T - t0);
    if (tid < tk)
      s_db[tid] = __ldg(db_h + t0 + tid);
    uint32_t k_f4 = tk * 96u;
    const float4 *dk4 = reinterpret_cast<const float4 *>(
        dk_h + static_cast<size_t>(t0) * 384u);
    float4 *sk4 = reinterpret_cast<float4 *>(s_k);
    for (uint32_t i = tid; i < k_f4; i += 320u)
      sk4[i] = __ldg(dk4 + i);
    uint32_t q_f4 = tk * 32u;
    const float4 *dq4 = reinterpret_cast<const float4 *>(
        dq_h + static_cast<size_t>(t0) * 128u);
    float4 *sq4 = reinterpret_cast<float4 *>(s_q);
    for (uint32_t i = tid; i < q_f4; i += 320u)
      sq4[i] = __ldg(dq4 + i);
    uint32_t v_tot = tk * 3u * vc_cnt;
    for (uint32_t i = tid; i < v_tot; i += 320u) {
      uint32_t ur = i / vc_cnt;
      uint32_t vc_loc = i - ur * vc_cnt;
      uint32_t u = ur / 3u;
      uint32_t r = ur - u * 3u;
      s_v[u * 30u + r * 10u + vc_loc] =
          __ldg(dv_h + static_cast<size_t>(t0 + u) * 192u + r * 64u +
                vc_start + vc_loc);
    }
    __syncthreads();

    if (wid < vc_cnt) {
      for (uint32_t u = 0u; u < tk; ++u) {
        float4 db = s_db[u];
        const float4 *ku4 =
            reinterpret_cast<const float4 *>(s_k + u * 384u) + lane;
        float4 k0 = ku4[0];
        float4 k1 = ku4[32];
        float4 k2 = ku4[64];
        float4 qv = reinterpret_cast<const float4 *>(s_q + u * 128u)[lane];
        const float *vu = s_v + u * 30u + wid;

        a.x *= db.x;
        a.y *= db.x;
        a.z *= db.x;
        a.w *= db.x;

        float d0 =
            db.y * (vu[0] - warp_sum_f32(fmaf(
                                k0.x, a.x,
                                fmaf(k0.y, a.y, fmaf(k0.z, a.z, k0.w * a.w)))));
        a.x = fmaf(k0.x, d0, a.x);
        a.y = fmaf(k0.y, d0, a.y);
        a.z = fmaf(k0.z, d0, a.z);
        a.w = fmaf(k0.w, d0, a.w);

        float d1 =
            db.z * (vu[10] - warp_sum_f32(fmaf(
                                 k1.x, a.x,
                                 fmaf(k1.y, a.y, fmaf(k1.z, a.z, k1.w * a.w)))));
        a.x = fmaf(k1.x, d1, a.x);
        a.y = fmaf(k1.y, d1, a.y);
        a.z = fmaf(k1.z, d1, a.z);
        a.w = fmaf(k1.w, d1, a.w);

        float d2 =
            db.w * (vu[20] - warp_sum_f32(fmaf(
                                 k2.x, a.x,
                                 fmaf(k2.y, a.y, fmaf(k2.z, a.z, k2.w * a.w)))));
        a.x = fmaf(k2.x, d2, a.x);
        a.y = fmaf(k2.y, d2, a.y);
        a.z = fmaf(k2.z, d2, a.z);
        a.w = fmaf(k2.w, d2, a.w);

        float z = warp_sum_f32(
            fmaf(qv.x, a.x, fmaf(qv.y, a.y, fmaf(qv.z, a.z, qv.w * a.w))));
        if (lane == 0)
          y[static_cast<size_t>(t0 + u) * 1536u + h * 64u + vc] = z;
      }
    }
    __syncthreads();
  }

  if (wid < vc_cnt)
    st4[lane] = a;
}

__global__ void k_gated_head_norm_batch(const float *y, uint16_t *y_bf16,
                                        const uint16_t *prec_in_bf16,
                                        const uint16_t *w) {
  __shared__ float s_warp[2];
  uint32_t t = blockIdx.y;
  uint32_t tid = threadIdx.x;
  uint32_t idx = blockIdx.x * 64u + tid;
  size_t off = static_cast<size_t>(t) * 1536u + idx;
  float gz = bf16_to_f32(
      __ldg(prec_in_bf16 + static_cast<size_t>(t) * kRecInCols + 16896u + idx));
  float val = bf16_round(y[off]) * (gz * d_sigmoid(gz));
  float ss = warp_sum_f32(val * val);
  int lane = tid & 31;
  int wid = tid >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  if (tid == 0)
    s_warp[0] = 1.0f / sqrtf((s_warp[0] + s_warp[1]) / 64.0f + 1e-5f);
  __syncthreads();
  float out = bf16_round(val * s_warp[0] * bf16_to_f32(__ldg(w + idx)));
  y_bf16[off] = f32_to_bf16_bits(out);
}

__global__ void k_kv_ix_scatter_bf16_batch(uint16_t *kv_cache,
                                           uint32_t base_pos,
                                           const uint16_t *attn_qkv_bf16,
                                           const float *ix_k_raw,
                                           const uint16_t *ln_w,
                                           const uint16_t *ln_b,
                                           uint16_t *ix_cache) {
  __shared__ float s_sum[4];
  __shared__ float s_var[4];
  uint32_t b = blockIdx.x;
  uint32_t tid = threadIdx.x;
  size_t pos = static_cast<size_t>(base_pos) + b;
  uint16_t *kv_dst = kv_cache + pos * d_kv_words;
  const uint16_t *row_qkv =
      attn_qkv_bf16 + static_cast<size_t>(b) * kAttnInCols;
  kv_store(kv_dst, tid, __ldg(row_qkv+4096u+tid));
  kv_store(kv_dst, 256u+tid, __ldg(row_qkv+4352u+tid));

  if (ix_cache && ix_k_raw) {
    uint16_t *ix_dst = ix_cache + pos * kIxDim;
    const float *ix_in = ix_k_raw + static_cast<size_t>(b) * kIxDim;
    int lane = tid & 31;
    int wid = tid >> 5;
    float x = 0.0f;
    if (tid < kIxDim) {
      x = ix_in[tid];
      float s = warp_sum_f32(x);
      if (lane == 0)
        s_sum[wid] = s;
    }
    __syncthreads();
    float diff = 0.0f;
    if (tid < kIxDim) {
      float mean =
          (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
      diff = x - mean;
      float vv = warp_sum_f32(diff * diff);
      if (lane == 0)
        s_var[wid] = vv;
    }
    __syncthreads();
    if (tid < kIxDim) {
      float var = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) * (1.0f / 128.0f);
      float normed = bf16_round(fmaf(diff * rsqrtf(var + 1e-6f),
                                     bf16_to_f32(__ldg(ln_w + tid)),
                                     bf16_to_f32(__ldg(ln_b + tid))));
      ix_dst[tid] = f32_to_bf16_bits(normed);
    }
  }
}

// Tensor Core 16-head Flash-MQA batched causal attention (dense <=2048, DSA sparse top-2048 >2048,
// and unbounded online-softmax dense fallback). 1 CTA = 1 token x ALL 16 Q heads (16x KV reuse!).
// Uses P_hi + P_lo BF16 split for <2e-6 FP32-grade PV accuracy and 100% split-invariance.
// grid = batch_t, block = 256 (8 warps), 31 KiB smem -> 3 blocks/SM.
__global__ __launch_bounds__(256, 3) void k_attention_mqa_wmma_batch(
    const uint16_t *kv_cache, uint32_t base_pos, const uint32_t *topk_idx,
    uint32_t use_sparse, const uint16_t *attn_qkv_bf16, uint16_t *y_bf16) {
  constexpr uint32_t Q_LD = 264u;
  constexpr uint32_t KV_LD = 136u;
  constexpr uint32_t P_LD = 72u;

  alignas(16) __shared__ uint16_t s_q[16u * Q_LD];
  alignas(16) __shared__ union {
    uint16_t kv[64u * KV_LD];
    float scores[2u * 16u * 64u];
  } sm;
  alignas(16) __shared__ uint16_t s_p_hi[16u * P_LD];
  alignas(16) __shared__ uint16_t s_p_lo[16u * P_LD];
  __shared__ uint32_t s_idx[64];
  __shared__ float s_run_max[16];
  __shared__ float s_run_denom[16];
  __shared__ float s_alpha[16];

  uint32_t b = blockIdx.x;
  uint32_t pos = base_pos + b;
  uint32_t tid = threadIdx.x;
  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t grp = lane >> 2;
  uint32_t tid_g = lane & 3u;

  // Load Q[b, 0..15, 0..255] BF16 into s_q (256 threads = 16 heads x 16 groups of 16 BF16)
  {
    const uint16_t *qb =
        attn_qkv_bf16 + static_cast<size_t>(b) * kAttnInCols;
    uint32_t qr = tid >> 4;
    uint32_t qc = tid & 15u;
    const uint4 *src4 =
        reinterpret_cast<const uint4 *>(qb + qr * 256u + qc * 16u);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_q + qr * Q_LD + qc * 16u);
    dst4[0] = __ldg(src4 + 0);
    dst4[1] = __ldg(src4 + 1);
  }
  if (tid < 16u) {
    s_run_max[tid] = -CUDART_INF_F;
    s_run_denom[tid] = 0.0f;
  }
  __syncthreads();

  bool sparse = (use_sparse != 0u) && (pos >= kDsaTopK);
  uint32_t n_keys = sparse ? kDsaTopK : (pos + 1u);
  const uint32_t *b_topk =
      sparse ? (topk_idx + static_cast<size_t>(b) * kDsaTopK) : nullptr;

  float o0[2][4] = {};
  float o1[2][4] = {};

  uint32_t wn = wid & 3u; // 0..3 (16 keys/warp in QK^T)
  uint32_t wk = wid >> 2; // 0..1 (half of D in QK^T)
  uint32_t kr = tid >> 2; // 0..63
  uint32_t kc = tid & 3u; // 0..3 (32 BF16/thread)

  for (uint32_t m0 = 0u; m0 < n_keys; m0 += 64u) {
    uint32_t tile_n = min(64u, n_keys - m0);
    if (tid < tile_n)
      s_idx[tid] = sparse ? __ldg(b_topk + m0 + tid) : (m0 + tid);
    __syncthreads();

    float s_acc[2][4] = {};

    // ---- Q @ K^T: D half 0 (0..127) and D half 1 (128..255) ----
#pragma unroll 1
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
      uint32_t d_off = dh * 128u;
      uint4 *kdst4 = reinterpret_cast<uint4 *>(sm.kv + kr * KV_LD + kc * 32u);
      if (kr < tile_n) {
#pragma unroll
        for (unsigned vec=0;vec<4;++vec)
          kdst4[vec] = kv_read8(kv_cache,s_idx[kr],0u+d_off+kc*32u+vec*8u);
      } else {
        kdst4[0] = make_uint4(0, 0, 0, 0);
        kdst4[1] = make_uint4(0, 0, 0, 0);
        kdst4[2] = make_uint4(0, 0, 0, 0);
        kdst4[3] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

#pragma unroll
      for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
        uint32_t k_in_half = wk * 64u + kk;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3,
                    s_q + (lane & 15u) * Q_LD + d_off + k_in_half +
                        ((lane >> 4) * 8u));
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
          uint32_t b0, b1;
          uint32_t k_row = wn * 16u + nt * 8u + (lane & 7u);
          ldmatrix_x2(b0, b1,
                      sm.kv + k_row * KV_LD + k_in_half +
                          (((lane >> 3) & 1u) * 8u));
          mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2],
                            s_acc[nt][3], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }

    // Store partial scores [2][16][64] into sm.scores
    uint32_t sr0 = grp;
    uint32_t sr1 = grp + 8u;
    uint32_t s_wk_off = wk * 1024u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
      uint32_t sc = wn * 16u + nt * 8u + tid_g * 2u;
      sm.scores[s_wk_off + sr0 * 64u + sc] = s_acc[nt][0];
      sm.scores[s_wk_off + sr0 * 64u + sc + 1u] = s_acc[nt][1];
      sm.scores[s_wk_off + sr1 * 64u + sc] = s_acc[nt][2];
      sm.scores[s_wk_off + sr1 * 64u + sc + 1u] = s_acc[nt][3];
    }
    __syncthreads();

    // Online softmax across all 16 heads (each of 8 warps handles 2 heads)
#pragma unroll 1
    for (uint32_t hp = 0u; hp < 2u; ++hp) {
      uint32_t h = wid * 2u + hp;
      float v0 =
          (lane < tile_n)
              ? ((sm.scores[h * 64u + lane] + sm.scores[1024u + h * 64u + lane]) *
                 0.0625f)
              : -CUDART_INF_F;
      float v1 = (lane + 32u < tile_n)
                     ? ((sm.scores[h * 64u + lane + 32u] +
                         sm.scores[1024u + h * 64u + lane + 32u]) *
                        0.0625f)
                     : -CUDART_INF_F;
      float tmax = fmaxf(v0, v1);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
      float old_max = s_run_max[h];
      float old_denom = s_run_denom[h];
      float new_max = fmaxf(old_max, tmax);
      float alpha = (old_denom == 0.0f) ? 0.0f : expf(old_max - new_max);
      float p0 = (lane < tile_n) ? expf(v0 - new_max) : 0.0f;
      float p1 = (lane + 32u < tile_n) ? expf(v1 - new_max) : 0.0f;
      float tsum = warp_sum_f32(p0 + p1);
      if (lane == 0u) {
        s_alpha[h] = alpha;
        s_run_max[h] = new_max;
        s_run_denom[h] = old_denom * alpha + tsum;
      }
      uint16_t hi0 = f32_to_bf16_bits(p0);
      uint16_t lo0 = f32_to_bf16_bits(p0 - bf16_to_f32(hi0));
      uint16_t hi1 = f32_to_bf16_bits(p1);
      uint16_t lo1 = f32_to_bf16_bits(p1 - bf16_to_f32(hi1));
      s_p_hi[h * P_LD + lane] = hi0;
      s_p_lo[h * P_LD + lane] = lo0;
      s_p_hi[h * P_LD + lane + 32u] = hi1;
      s_p_lo[h * P_LD + lane + 32u] = lo1;
    }
    __syncthreads();

    // Rescale register-resident O accumulators for online softmax
    float al0 = s_alpha[grp];
    float al1 = s_alpha[grp + 8u];
#pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
      o0[nt][0] *= al0;
      o0[nt][1] *= al0;
      o0[nt][2] *= al1;
      o0[nt][3] *= al1;
      o1[nt][0] *= al0;
      o1[nt][1] *= al0;
      o1[nt][2] *= al1;
      o1[nt][3] *= al1;
    }

    // ---- P @ V: D half 0 (o0) and D half 1 (o1), using P_hi + P_lo BF16 split ----
#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
      uint32_t d_off = dh * 128u;
      uint4 *vdst4 = reinterpret_cast<uint4 *>(sm.kv + kr * KV_LD + kc * 32u);
      if (kr < tile_n) {
#pragma unroll
        for (unsigned vec=0;vec<4;++vec)
          vdst4[vec] = kv_read8(kv_cache,s_idx[kr],256u+d_off+kc*32u+vec*8u);
      } else {
        vdst4[0] = make_uint4(0, 0, 0, 0);
        vdst4[1] = make_uint4(0, 0, 0, 0);
        vdst4[2] = make_uint4(0, 0, 0, 0);
        vdst4[3] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

#pragma unroll
      for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
        uint32_t ah0, ah1, ah2, ah3;
        uint32_t al_0, al_1, al_2, al_3;
        ldmatrix_x4(ah0, ah1, ah2, ah3,
                    s_p_hi + (lane & 15u) * P_LD + kk + ((lane >> 4) * 8u));
        ldmatrix_x4(al_0, al_1, al_2, al_3,
                    s_p_lo + (lane & 15u) * P_LD + kk + ((lane >> 4) * 8u));
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2_trans(b0, b1,
                            sm.kv + (kk + (lane & 15u)) * KV_LD + wid * 16u +
                                nt * 8u);
          if (dh == 0u) {
            mma_m16n8k16_bf16(o0[nt][0], o0[nt][1], o0[nt][2], o0[nt][3], ah0,
                              ah1, ah2, ah3, b0, b1);
            mma_m16n8k16_bf16(o0[nt][0], o0[nt][1], o0[nt][2], o0[nt][3], al_0,
                              al_1, al_2, al_3, b0, b1);
          } else {
            mma_m16n8k16_bf16(o1[nt][0], o1[nt][1], o1[nt][2], o1[nt][3], ah0,
                              ah1, ah2, ah3, b0, b1);
            mma_m16n8k16_bf16(o1[nt][0], o1[nt][1], o1[nt][2], o1[nt][3], al_0,
                              al_1, al_2, al_3, b0, b1);
          }
        }
      }
      __syncthreads();
    }
  }

  // Final normalization and direct BF16 store
  uint32_t r0 = grp;
  uint32_t r1 = grp + 8u;
  float inv0 = 1.0f / s_run_denom[r0];
  float inv1 = 1.0f / s_run_denom[r1];
  uint16_t *yb = y_bf16 + static_cast<size_t>(b) * 4096u;
#pragma unroll
  for (uint32_t nt = 0u; nt < 2u; ++nt) {
    uint32_t c0 = wid * 16u + nt * 8u + tid_g * 2u;
    uint32_t c1 = 128u + c0;
    yb[r0 * 256u + c0] = f32_to_bf16_bits(o0[nt][0] * inv0);
    yb[r0 * 256u + c0 + 1u] = f32_to_bf16_bits(o0[nt][1] * inv0);
    yb[r1 * 256u + c0] = f32_to_bf16_bits(o0[nt][2] * inv1);
    yb[r1 * 256u + c0 + 1u] = f32_to_bf16_bits(o0[nt][3] * inv1);
    yb[r0 * 256u + c1] = f32_to_bf16_bits(o1[nt][0] * inv0);
    yb[r0 * 256u + c1 + 1u] = f32_to_bf16_bits(o1[nt][1] * inv0);
    yb[r1 * 256u + c1] = f32_to_bf16_bits(o1[nt][2] * inv1);
    yb[r1 * 256u + c1 + 1u] = f32_to_bf16_bits(o1[nt][3] * inv1);
  }
}

// ---------------- Grouped MXFP4 Tensor Core WMMA MoE Prefill ----------------

__device__ __forceinline__ uint32_t
block_excl_scan_512(uint32_t val, uint32_t *s_warp_totals,
                    uint32_t &total_out) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  uint32_t x = val;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t n = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d)
      x += n;
  }
  if (lane == 31)
    s_warp_totals[wid] = x;
  __syncthreads();
  if (wid == 0) {
    uint32_t w = (lane < 16) ? s_warp_totals[lane] : 0u;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
      if (lane >= d)
        w += n;
    }
    if (lane < 16)
      s_warp_totals[lane] = w;
  }
  __syncthreads();
  total_out = s_warp_totals[15];
  uint32_t warp_base = (wid > 0) ? s_warp_totals[wid - 1] : 0u;
  return warp_base + x - val;
}

__global__ void k_moe_group_build(const uint32_t *expert_ids, uint32_t P,
                                  uint32_t *sorted_tok, uint32_t *sorted_pair,
                                  WorkTile *tiles, uint32_t *num_tiles) {
  __shared__ uint32_t s_cnt[512];
  __shared__ uint32_t s_cur[512];
  __shared__ uint32_t s_w1[16];
  __shared__ uint32_t s_w2[16];

  uint32_t tid = threadIdx.x;
  s_cnt[tid] = 0;
  __syncthreads();

  for (uint32_t p = tid; p < P; p += 512)
    atomicAdd(&s_cnt[expert_ids[p]], 1u);
  __syncthreads();

  uint32_t cnt = s_cnt[tid];
  uint32_t total_pairs = 0;
  uint32_t off = block_excl_scan_512(cnt, s_w1, total_pairs);
  s_cur[tid] = off;

  uint32_t nt = (cnt + kMoeTileToks - 1u) / kMoeTileToks;
  uint32_t total_tiles = 0;
  uint32_t tile_off = block_excl_scan_512(nt, s_w2, total_tiles);
  if (tid == 0)
    *num_tiles = total_tiles;

  for (uint32_t k = 0; k < nt; ++k) {
    uint32_t st = off + k * kMoeTileToks;
    uint32_t rem = cnt - k * kMoeTileToks;
    uint32_t ln = rem < kMoeTileToks ? rem : kMoeTileToks;
    tiles[tile_off + k] = {tid, st, ln};
  }
  __syncthreads();

  for (uint32_t p = tid; p < P; p += 512) {
    uint32_t eid = expert_ids[p];
    uint32_t dst = atomicAdd(&s_cur[eid], 1u);
    sorted_tok[dst] = p / 10u;
    sorted_pair[dst] = p;
  }
}

__device__ __forceinline__ uint32_t mxfp4_nib_bf16_fast(uint32_t nib,
                                                        uint32_t base_exp) {
  uint32_t m = nib & 7u;
  uint32_t sign = (nib & 8u) << 12;
  uint32_t adj = (m >= 2u) ? (m << 6) : 0u;
  return (m != 0u) ? (sign | (base_exp + adj)) : sign;
}

__device__ __forceinline__ uint4 decode_mxfp4_u32_bf16_reg(uint32_t p,
                                                           uint8_t sb) {
  uint4 out4;
  if (__builtin_expect((uint32_t)(sb - 2) <= 250u, 1)) {
    uint32_t base_exp = static_cast<uint32_t>(sb - 1u) << 7;
    uint32_t b0 = mxfp4_nib_bf16_fast(p & 15u, base_exp);
    uint32_t b1 = mxfp4_nib_bf16_fast((p >> 4) & 15u, base_exp);
    uint32_t b2 = mxfp4_nib_bf16_fast((p >> 8) & 15u, base_exp);
    uint32_t b3 = mxfp4_nib_bf16_fast((p >> 12) & 15u, base_exp);
    uint32_t b4 = mxfp4_nib_bf16_fast((p >> 16) & 15u, base_exp);
    uint32_t b5 = mxfp4_nib_bf16_fast((p >> 20) & 15u, base_exp);
    uint32_t b6 = mxfp4_nib_bf16_fast((p >> 24) & 15u, base_exp);
    uint32_t b7 = mxfp4_nib_bf16_fast(p >> 28, base_exp);
    out4.x = b0 | (b1 << 16);
    out4.y = b2 | (b3 << 16);
    out4.z = b4 | (b5 << 16);
    out4.w = b6 | (b7 << 16);
    return out4;
  }
  uint16_t b0 = f32_to_bf16_bits(mxfp4_decode_f32(p & 15u, sb));
  uint16_t b1 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 4) & 15u, sb));
  uint16_t b2 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 8) & 15u, sb));
  uint16_t b3 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 12) & 15u, sb));
  uint16_t b4 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 16) & 15u, sb));
  uint16_t b5 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 20) & 15u, sb));
  uint16_t b6 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 24) & 15u, sb));
  uint16_t b7 = f32_to_bf16_bits(mxfp4_decode_f32((p >> 28) & 15u, sb));
  out4.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  out4.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
  out4.z = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16);
  out4.w = static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16);
  return out4;
}

// Fused register-decoded MXFP4 -> BF16 -> PTX mma.sync.m16n8k16 W1 (4096 x 768) + sq-tanh.
// Software-pipelined HBM weight/activation prefetch overlapped with Tensor Core MMA + ldmatrix_x4.
// BM=128, BN=64 (8-token N granularity), BK=64, 8 warps along M, 0 stack, 0 spills.
// grid = (32, max_tiles), block = 256.
__global__ __launch_bounds__(256, 3) void k_moe_wmma_w1_act(
    const DevView *bank, uint32_t layer_base, const WorkTile *tiles,
    const uint32_t *num_tiles, const uint32_t *sorted_tok,
    const uint16_t *low_bf16, uint16_t *h_bf16_out) {
  uint32_t tidx = blockIdx.y;
  if (tidx >= *num_tiles)
    return;
  constexpr uint32_t SW_LD = 72u;
  alignas(16) __shared__ uint16_t s_w[128u * SW_LD];
  alignas(16) __shared__ uint16_t s_x[64u * SW_LD];
  __shared__ uint32_t s_tok[64];

  uint32_t tid = threadIdx.x;
  WorkTile tile = tiles[tidx];
  if (tid < tile.len)
    s_tok[tid] = sorted_tok[tile.start + tid];
  __syncthreads();

  uint32_t row_base = blockIdx.x * 128u;
  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t grp = lane >> 2;
  uint32_t tid_g = lane & 3u;
  uint32_t nc8 = (tile.len + 7u) >> 3; // 1..8
  const DevView &w = bank[layer_base + 32 + 2 * tile.eid];
  const uint8_t *w_exp = w.data;
  const uint8_t *s_exp = w.scale;

  float c0[4] = {}, c1[4] = {}, c2[4] = {}, c3[4] = {};
  float c4[4] = {}, c5[4] = {}, c6[4] = {}, c7[4] = {};

  uint32_t r_pair = tid >> 2;    // 0..63
  uint32_t c_grp = tid & 3u;     // 0..3 (16 elems = 8 bytes = uint2)
  uint32_t blk_off = c_grp >> 1; // 0..1 (32-elem MXFP4 scale block)

  uint32_t grow0 = row_base + r_pair;
  uint32_t grow1 = grow0 + 64u;
  const uint2 *wp0 =
      reinterpret_cast<const uint2 *>(w_exp + static_cast<size_t>(grow0) * 384u) +
      c_grp;
  const uint2 *wp1 =
      reinterpret_cast<const uint2 *>(w_exp + static_cast<size_t>(grow1) * 384u) +
      c_grp;
  const uint8_t *sp0 = s_exp + static_cast<size_t>(grow0) * 24u + blk_off;
  const uint8_t *sp1 = s_exp + static_cast<size_t>(grow1) * 24u + blk_off;

  const uint4 *xp =
      (r_pair < tile.len)
          ? reinterpret_cast<const uint4 *>(
                low_bf16 + static_cast<size_t>(s_tok[r_pair]) * 768u +
                c_grp * 16u)
          : nullptr;

  uint2 p2_0 = __ldg(wp0);
  uint8_t sb_0 = __ldg(sp0);
  uint2 p2_1 = __ldg(wp1);
  uint8_t sb_1 = __ldg(sp1);
  uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
  if (xp) {
    x0 = __ldg(xp + 0);
    x1 = __ldg(xp + 1);
  }

  uint4 *wdst0 = reinterpret_cast<uint4 *>(s_w + r_pair * SW_LD + c_grp * 16u);
  uint4 *wdst1 =
      reinterpret_cast<uint4 *>(s_w + (r_pair + 64u) * SW_LD + c_grp * 16u);
  uint4 *xdst = reinterpret_cast<uint4 *>(s_x + r_pair * SW_LD + c_grp * 16u);

  uint32_t b_m = lane >> 3;
  uint32_t b_r = ((b_m >> 1) * 8u) + (lane & 7u);
  uint32_t b_c = (b_m & 1u) * 8u;

  for (uint32_t k0 = 0u; k0 < 768u; k0 += 64u) {
    wdst0[0] = decode_mxfp4_u32_bf16_reg(p2_0.x, sb_0);
    wdst0[1] = decode_mxfp4_u32_bf16_reg(p2_0.y, sb_0);
    wdst1[0] = decode_mxfp4_u32_bf16_reg(p2_1.x, sb_1);
    wdst1[1] = decode_mxfp4_u32_bf16_reg(p2_1.y, sb_1);
    if (r_pair < nc8 * 8u) {
      xdst[0] = x0;
      xdst[1] = x1;
    }
    __syncthreads();

    if (k0 + 64u < 768u) {
      wp0 += 4;
      wp1 += 4;
      sp0 += 2;
      sp1 += 2;
      p2_0 = __ldg(wp0);
      sb_0 = __ldg(sp0);
      p2_1 = __ldg(wp1);
      sb_1 = __ldg(sp1);
      if (xp) {
        xp += 8;
        x0 = __ldg(xp + 0);
        x1 = __ldg(xp + 1);
      }
    }

#pragma unroll
    for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3,
                  s_w + (wid * 16u + (lane & 15u)) * SW_LD + kk +
                      ((lane >> 4) * 8u));
      uint32_t b0, b1, b2, b3;
#define W1_PAIR_N16(IDX, CA, CB)                                               \
  do {                                                                         \
    if (nc8 >= (IDX) + 2u) {                                                   \
      ldmatrix_x4(b0, b1, b2, b3,                                              \
                  s_x + ((IDX) * 8u + b_r) * SW_LD + kk + b_c);                \
      mma_m16n8k16_bf16((CA)[0], (CA)[1], (CA)[2], (CA)[3], a0, a1, a2, a3,    \
                        b0, b1);                                               \
      mma_m16n8k16_bf16((CB)[0], (CB)[1], (CB)[2], (CB)[3], a0, a1, a2, a3,    \
                        b2, b3);                                               \
    } else if (nc8 == (IDX) + 1u) {                                            \
      ldmatrix_x2(b0, b1,                                                      \
                  s_x + ((IDX) * 8u + (lane & 7u)) * SW_LD + kk +              \
                      (((lane >> 3) & 1u) * 8u));                              \
      mma_m16n8k16_bf16((CA)[0], (CA)[1], (CA)[2], (CA)[3], a0, a1, a2, a3,    \
                        b0, b1);                                               \
    }                                                                          \
  } while (0)
      W1_PAIR_N16(0u, c0, c1);
      if (nc8 >= 3u) W1_PAIR_N16(2u, c2, c3);
      if (nc8 >= 5u) W1_PAIR_N16(4u, c4, c5);
      if (nc8 >= 7u) W1_PAIR_N16(6u, c6, c7);
#undef W1_PAIR_N16
    }
    __syncthreads();
  }

  float *s_out = reinterpret_cast<float *>(s_w);
  uint32_t mr0 = wid * 16u + grp;
  uint32_t mr1 = mr0 + 8u;
  uint32_t mc = tid_g * 2u;

#define STORE_W1_N8(CARR, OFF)                                                 \
  do {                                                                         \
    s_out[mr0 * 32u + (OFF) + mc] = (CARR)[0];                                 \
    s_out[mr0 * 32u + (OFF) + mc + 1u] = (CARR)[1];                            \
    s_out[mr1 * 32u + (OFF) + mc] = (CARR)[2];                                 \
    s_out[mr1 * 32u + (OFF) + mc + 1u] = (CARR)[3];                            \
  } while (0)

#define FLUSH_W1_32(COL_BASE)                                                  \
  do {                                                                         \
    __syncthreads();                                                           \
    uint32_t sub_len = min(32u, tile.len - (COL_BASE));                        \
    uint32_t total = 128u * sub_len;                                           \
    for (uint32_t i = tid; i < total; i += 256u) {                             \
      uint32_t k = i >> 7;                                                     \
      uint32_t r = i & 127u;                                                   \
      float h = bf16_round(s_out[r * 32u + k]);                                \
      float act = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;    \
      h_bf16_out[static_cast<size_t>(tile.start + (COL_BASE) + k) * 4096u +    \
                 row_base + r] = f32_to_bf16_bits(bf16_round(act * act));      \
    }                                                                          \
    __syncthreads();                                                           \
  } while (0)

  STORE_W1_N8(c0, 0u);
  if (nc8 >= 2u) STORE_W1_N8(c1, 8u);
  if (nc8 >= 3u) STORE_W1_N8(c2, 16u);
  if (nc8 >= 4u) STORE_W1_N8(c3, 24u);
  FLUSH_W1_32(0u);

  if (nc8 >= 5u) {
    STORE_W1_N8(c4, 0u);
    if (nc8 >= 6u) STORE_W1_N8(c5, 8u);
    if (nc8 >= 7u) STORE_W1_N8(c6, 16u);
    if (nc8 >= 8u) STORE_W1_N8(c7, 24u);
    FLUSH_W1_32(32u);
  }
#undef STORE_W1_N8
#undef FLUSH_W1_32
}

// Fused register-decoded MXFP4 -> BF16 -> PTX mma.sync.m16n8k16 W2 (768 x 4096) + BF16 scatter.
// Software-pipelined HBM weight/activation prefetch overlapped with Tensor Core MMA + ldmatrix_x4.
// BM=128, BN=64 (8-token N granularity), BK=64, 8 warps along M, 0 stack, 0 spills.
// grid = (6, max_tiles), block = 256.
__global__ __launch_bounds__(256, 3) void k_moe_wmma_w2(
    const DevView *bank, uint32_t layer_base, const WorkTile *tiles,
    const uint32_t *num_tiles, const uint32_t *sorted_pair,
    const uint16_t *h_bf16_in, uint16_t *tmp_bf16_out) {
  uint32_t tidx = blockIdx.y;
  if (tidx >= *num_tiles)
    return;
  constexpr uint32_t SW_LD = 72u;
  alignas(16) __shared__ uint16_t s_w[128u * SW_LD];
  alignas(16) __shared__ uint16_t s_x[64u * SW_LD];
  __shared__ uint32_t s_pair[64];

  uint32_t tid = threadIdx.x;
  WorkTile tile = tiles[tidx];
  if (tid < tile.len)
    s_pair[tid] = sorted_pair[tile.start + tid];
  __syncthreads();

  uint32_t row_base = blockIdx.x * 128u;
  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t grp = lane >> 2;
  uint32_t tid_g = lane & 3u;
  uint32_t nc8 = (tile.len + 7u) >> 3;
  const DevView &w = bank[layer_base + 33 + 2 * tile.eid];
  const uint8_t *w_exp = w.data;
  const uint8_t *s_exp = w.scale;

  float c0[4] = {}, c1[4] = {}, c2[4] = {}, c3[4] = {};
  float c4[4] = {}, c5[4] = {}, c6[4] = {}, c7[4] = {};

  uint32_t r_pair = tid >> 2;
  uint32_t c_grp = tid & 3u;
  uint32_t blk_off = c_grp >> 1;

  uint32_t grow0 = row_base + r_pair;
  uint32_t grow1 = grow0 + 64u;
  const uint2 *wp0 =
      reinterpret_cast<const uint2 *>(w_exp + static_cast<size_t>(grow0) * 2048u) +
      c_grp;
  const uint2 *wp1 =
      reinterpret_cast<const uint2 *>(w_exp + static_cast<size_t>(grow1) * 2048u) +
      c_grp;
  const uint8_t *sp0 = s_exp + static_cast<size_t>(grow0) * 128u + blk_off;
  const uint8_t *sp1 = s_exp + static_cast<size_t>(grow1) * 128u + blk_off;

  const uint4 *xp =
      (r_pair < tile.len)
          ? reinterpret_cast<const uint4 *>(
                h_bf16_in + static_cast<size_t>(tile.start + r_pair) * 4096u +
                c_grp * 16u)
          : nullptr;

  uint2 p2_0 = __ldg(wp0);
  uint8_t sb_0 = __ldg(sp0);
  uint2 p2_1 = __ldg(wp1);
  uint8_t sb_1 = __ldg(sp1);
  uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
  if (xp) {
    x0 = __ldg(xp + 0);
    x1 = __ldg(xp + 1);
  }

  uint4 *wdst0 = reinterpret_cast<uint4 *>(s_w + r_pair * SW_LD + c_grp * 16u);
  uint4 *wdst1 =
      reinterpret_cast<uint4 *>(s_w + (r_pair + 64u) * SW_LD + c_grp * 16u);
  uint4 *xdst = reinterpret_cast<uint4 *>(s_x + r_pair * SW_LD + c_grp * 16u);

  uint32_t b_m = lane >> 3;
  uint32_t b_r = ((b_m >> 1) * 8u) + (lane & 7u);
  uint32_t b_c = (b_m & 1u) * 8u;

  for (uint32_t k0 = 0u; k0 < 4096u; k0 += 64u) {
    wdst0[0] = decode_mxfp4_u32_bf16_reg(p2_0.x, sb_0);
    wdst0[1] = decode_mxfp4_u32_bf16_reg(p2_0.y, sb_0);
    wdst1[0] = decode_mxfp4_u32_bf16_reg(p2_1.x, sb_1);
    wdst1[1] = decode_mxfp4_u32_bf16_reg(p2_1.y, sb_1);
    if (r_pair < nc8 * 8u) {
      xdst[0] = x0;
      xdst[1] = x1;
    }
    __syncthreads();

    if (k0 + 64u < 4096u) {
      wp0 += 4;
      wp1 += 4;
      sp0 += 2;
      sp1 += 2;
      p2_0 = __ldg(wp0);
      sb_0 = __ldg(sp0);
      p2_1 = __ldg(wp1);
      sb_1 = __ldg(sp1);
      if (xp) {
        xp += 8;
        x0 = __ldg(xp + 0);
        x1 = __ldg(xp + 1);
      }
    }

#pragma unroll
    for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3,
                  s_w + (wid * 16u + (lane & 15u)) * SW_LD + kk +
                      ((lane >> 4) * 8u));
      uint32_t b0, b1, b2, b3;
#define W2_PAIR_N16(IDX, CA, CB)                                               \
  do {                                                                         \
    if (nc8 >= (IDX) + 2u) {                                                   \
      ldmatrix_x4(b0, b1, b2, b3,                                              \
                  s_x + ((IDX) * 8u + b_r) * SW_LD + kk + b_c);                \
      mma_m16n8k16_bf16((CA)[0], (CA)[1], (CA)[2], (CA)[3], a0, a1, a2, a3,    \
                        b0, b1);                                               \
      mma_m16n8k16_bf16((CB)[0], (CB)[1], (CB)[2], (CB)[3], a0, a1, a2, a3,    \
                        b2, b3);                                               \
    } else if (nc8 == (IDX) + 1u) {                                            \
      ldmatrix_x2(b0, b1,                                                      \
                  s_x + ((IDX) * 8u + (lane & 7u)) * SW_LD + kk +              \
                      (((lane >> 3) & 1u) * 8u));                              \
      mma_m16n8k16_bf16((CA)[0], (CA)[1], (CA)[2], (CA)[3], a0, a1, a2, a3,    \
                        b0, b1);                                               \
    }                                                                          \
  } while (0)
      W2_PAIR_N16(0u, c0, c1);
      if (nc8 >= 3u) W2_PAIR_N16(2u, c2, c3);
      if (nc8 >= 5u) W2_PAIR_N16(4u, c4, c5);
      if (nc8 >= 7u) W2_PAIR_N16(6u, c6, c7);
#undef W2_PAIR_N16
    }
    __syncthreads();
  }

  float *s_out = reinterpret_cast<float *>(s_w);
  uint32_t mr0 = wid * 16u + grp;
  uint32_t mr1 = mr0 + 8u;
  uint32_t mc = tid_g * 2u;

#define STORE_W2_N8(CARR, OFF)                                                 \
  do {                                                                         \
    s_out[mr0 * 32u + (OFF) + mc] = (CARR)[0];                                 \
    s_out[mr0 * 32u + (OFF) + mc + 1u] = (CARR)[1];                            \
    s_out[mr1 * 32u + (OFF) + mc] = (CARR)[2];                                 \
    s_out[mr1 * 32u + (OFF) + mc + 1u] = (CARR)[3];                            \
  } while (0)

#define FLUSH_W2_32(COL_BASE)                                                  \
  do {                                                                         \
    __syncthreads();                                                           \
    uint32_t sub_len = min(32u, tile.len - (COL_BASE));                        \
    uint32_t total = 128u * sub_len;                                           \
    for (uint32_t i = tid; i < total; i += 256u) {                             \
      uint32_t k = i >> 7;                                                     \
      uint32_t r = i & 127u;                                                   \
      tmp_bf16_out[static_cast<size_t>(s_pair[(COL_BASE) + k]) * 768u +        \
                   row_base + r] = f32_to_bf16_bits(s_out[r * 32u + k]);       \
    }                                                                          \
    __syncthreads();                                                           \
  } while (0)

  STORE_W2_N8(c0, 0u);
  if (nc8 >= 2u) STORE_W2_N8(c1, 8u);
  if (nc8 >= 3u) STORE_W2_N8(c2, 16u);
  if (nc8 >= 4u) STORE_W2_N8(c3, 24u);
  FLUSH_W2_32(0u);

  if (nc8 >= 5u) {
    STORE_W2_N8(c4, 0u);
    if (nc8 >= 6u) STORE_W2_N8(c5, 8u);
    if (nc8 >= 7u) STORE_W2_N8(c6, 16u);
    if (nc8 >= 8u) STORE_W2_N8(c7, 24u);
    FLUSH_W2_32(32u);
  }
#undef STORE_W2_N8
#undef FLUSH_W2_32
}

// ---------------- Token Selection Kernels ----------------

__device__ __forceinline__ Pick pick_better(Pick a, Pick b) {
  return (b.score > a.score || (b.score == a.score && b.token < a.token)) ? b
                                                                          : a;
}

template <bool Final>
__global__ void k_select_top(const float *x, const Pick *partial, Pick *out,
                             uint32_t vocab) {
  __shared__ Pick buf[256];
  unsigned lane = threadIdx.x;
  Pick v = {-CUDART_INF_F, UINT32_MAX};
  if constexpr (Final) {
    v = partial[lane];
  } else {
    for (unsigned i = blockIdx.x * 256 + lane; i < vocab; i += 65536) {
      Pick p = {x[i], i};
      if (!isfinite(p.score))
        p = {CUDART_INF_F, UINT32_MAX};
      v = pick_better(v, p);
    }
  }
  buf[lane] = v;
  for (int s = 128; s; s >>= 1) {
    __syncthreads();
    if (lane < s)
      buf[lane] = pick_better(buf[lane], buf[lane + s]);
  }
  if (!lane)
    out[blockIdx.x] = buf[0];
}

__device__ __forceinline__ MaskedPick merge_masked(MaskedPick a, MaskedPick b) {
  MaskedPick out;
  out.bad = a.bad | b.bad;
  out.pad = 0;
  out.raw = pick_better(a.raw, b.raw);
  if (a.masked.token == UINT32_MAX) {
    out.masked = b.masked;
  } else if (b.masked.token == UINT32_MAX) {
    out.masked = a.masked;
  } else {
    out.masked = pick_better(a.masked, b.masked);
  }
  return out;
}

template <bool Final>
__global__ void k_select_top_masked(const float *x, const uint32_t *meta,
                                    uint32_t ban_mask,
                                    const MaskedPick *partial, MaskedPick *out,
                                    uint32_t vocab) {
  __shared__ MaskedPick buf[256];
  unsigned lane = threadIdx.x;
  MaskedPick v = {{-CUDART_INF_F, UINT32_MAX}, {-CUDART_INF_F, UINT32_MAX}, 0, 0};
  if constexpr (Final) {
    v = partial[lane];
  } else {
    for (unsigned i = blockIdx.x * 256 + lane; i < vocab; i += 65536) {
      float s = x[i];
      if (!isfinite(s)) {
        v.bad = 1;
        continue;
      }
      Pick p = {s, i};
      v.raw = pick_better(v.raw, p);
      if ((meta[i] & ban_mask) == 0u) {
        if (v.masked.token == UINT32_MAX)
          v.masked = p;
        else
          v.masked = pick_better(v.masked, p);
      }
    }
  }
  buf[lane] = v;
  for (int s = 128; s; s >>= 1) {
    __syncthreads();
    if (lane < s)
      buf[lane] = merge_masked(buf[lane], buf[lane + s]);
  }
  if (!lane)
    out[blockIdx.x] = buf[0];
}

template <bool Final>
__global__ void k_select_top_dev(const float *x, const uint32_t *meta,
                                 const DevStepParams *params,
                                 const MaskedPick *partial, MaskedPick *out,
                                 uint32_t vocab) {
  __shared__ MaskedPick buf[256];
  unsigned lane = threadIdx.x;
  MaskedPick v = {{-CUDART_INF_F, UINT32_MAX}, {-CUDART_INF_F, UINT32_MAX}, 0, 0};
  if constexpr (Final) {
    v = partial[lane];
  } else {
    uint32_t bm = params->use_masked ? params->ban_mask : 0u;
    if (bm == 0u) {
      for (unsigned i = blockIdx.x * 256 + lane; i < vocab; i += 65536) {
        float s = x[i];
        if (!isfinite(s)) {
          v.bad = 1;
          continue;
        }
        Pick p = {s, i};
        v.raw = pick_better(v.raw, p);
        v.masked = v.raw;
      }
    } else {
      for (unsigned i = blockIdx.x * 256 + lane; i < vocab; i += 65536) {
        float s = x[i];
        if (!isfinite(s)) {
          v.bad = 1;
          continue;
        }
        Pick p = {s, i};
        v.raw = pick_better(v.raw, p);
        if ((meta[i] & bm) == 0u) {
          if (v.masked.token == UINT32_MAX)
            v.masked = p;
          else
            v.masked = pick_better(v.masked, p);
        }
      }
    }
  }
  buf[lane] = v;
  for (int s = 128; s; s >>= 1) {
    __syncthreads();
    if (lane < s)
      buf[lane] = merge_masked(buf[lane], buf[lane + s]);
  }
  if (!lane)
    out[blockIdx.x] = buf[0];
}

__global__ void k_mxfp4_lut_test(uint16_t *out) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 4096) {
    uint8_t sb = static_cast<uint8_t>(idx >> 4);
    uint8_t nib = static_cast<uint8_t>(idx & 15);
    out[idx] = f32_to_bf16_bits(mxfp4_decode_f32(nib, sb));
  }
}

__global__ void k_fp8_lut_test(float *out) {
  uint32_t idx = threadIdx.x;
  if (idx < 256u) {
    out[idx] = fp8_e4m3_to_f32(static_cast<uint8_t>(idx));
  }
}

// ---------------- cuBLASLt fixed-K-order algorithm selection ----------------

static const LtAlgoEntry &get_lt_algo(uint32_t M, uint32_t K, bool out_bf16) {
  uint64_t key = (static_cast<uint64_t>(M) << 33) |
                 (static_cast<uint64_t>(K) << 1) |
                 (out_bf16 ? 1ULL : 0ULL);
  auto it = g.lt_algos.find(key);
  if (it != g.lt_algos.end())
    return it->second;

  LtAlgoEntry entry;
  if (g.lt_handle && g.lt_op_desc) {
    cudaDataType_t c_type = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    uint32_t n_ref =
        static_cast<uint32_t>(std::min<size_t>(kMaxPrefillCap, g.prefill_cap));
    if (n_ref < 1)
      n_ref = 1;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, M, K) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, n_ref, K) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&lc, c_type, M, n_ref, M) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      size_t max_ws = g.lt_ws_bytes;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
          sizeof(max_ws));
      cublasLtMatmulHeuristicResult_t heur[32];
      int found = 0;
      if (cublasLtMatmulAlgoGetHeuristic(g.lt_handle, g.lt_op_desc, la, lb, lc,
                                         lc, pref, 32, heur, &found) ==
          CUBLAS_STATUS_SUCCESS) {
        uint32_t check_ns[4] = {
            1u, static_cast<uint32_t>(std::min<size_t>(17, g.prefill_cap)),
            static_cast<uint32_t>(std::min<size_t>(128, g.prefill_cap)),
            static_cast<uint32_t>(g.prefill_cap)};
        for (int i = 0; i < found; ++i) {
          if (heur[i].state != CUBLAS_STATUS_SUCCESS ||
              heur[i].workspaceSize > g.lt_ws_bytes)
            continue;
          int splitk = 1;
          size_t written = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(
                  &heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk,
                  sizeof(splitk), &written) == CUBLAS_STATUS_SUCCESS &&
              splitk != 1)
            continue;
          int red_scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
          if (cublasLtMatmulAlgoConfigGetAttribute(
                  &heur[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                  &red_scheme, sizeof(red_scheme), &written) ==
                  CUBLAS_STATUS_SUCCESS &&
              red_scheme != CUBLASLT_REDUCTION_SCHEME_NONE)
            continue;
          bool ok_all = true;
          for (uint32_t cn : check_ns) {
            cublasLtMatrixLayout_t lb_c = nullptr, lc_c = nullptr;
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatrixLayoutCreate(&lb_c, CUDA_R_16BF, K, cn, K) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&lc_c, c_type, M, cn, M) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoCheck(g.lt_handle, g.lt_op_desc, la, lb_c,
                                        lc_c, lc_c, &heur[i].algo, &chk) !=
                    CUBLAS_STATUS_SUCCESS ||
                chk.workspaceSize > g.lt_ws_bytes) {
              ok_all = false;
            }
            if (lb_c)
              cublasLtMatrixLayoutDestroy(lb_c);
            if (lc_c)
              cublasLtMatrixLayoutDestroy(lc_c);
            if (!ok_all)
              break;
          }
          if (ok_all) {
            entry.valid = true;
            entry.algo = heur[i].algo;
            break;
          }
        }
      }
    }
    if (pref)
      cublasLtMatmulPreferenceDestroy(pref);
    if (la)
      cublasLtMatrixLayoutDestroy(la);
    if (lb)
      cublasLtMatrixLayoutDestroy(lb);
    if (lc)
      cublasLtMatrixLayoutDestroy(lc);
  }
  auto res = g.lt_algos.emplace(key, entry);
  return res.first->second;
}

static bool launch_b_mm_raw(const uint8_t *w_data, uint32_t M, uint32_t K,
                            uint32_t T, const uint16_t *d_x_bf16, void *d_y,
                            uint32_t ldc, bool out_bf16, cudaStream_t strm) {
  if (!g.uploaded || g.error_sticky || T == 0 || !w_data || !d_x_bf16 || !d_y ||
      (K & 31u))
    return false;

  if (ldc == M) {
    const LtAlgoEntry &entry = get_lt_algo(M, K, out_bf16);
    if (entry.valid) {
      cudaDataType_t c_type = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
      void *ws = (strm == g.aux_stream) ? g.d_lt_ws_aux : g.d_lt_ws_main;
      size_t ws_sz = ws ? g.lt_ws_bytes : 0;
      cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
      float alpha = 1.0f, beta = 0.0f;
      cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
      if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, M, K) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, T, K) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&lc, c_type, M, T, M) ==
              CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmul(g.lt_handle, g.lt_op_desc, &alpha, w_data, la,
                            d_x_bf16, lb, &beta, d_y, lc, d_y, lc, &entry.algo,
                            ws, ws_sz, strm);
      } else {
        st = CUBLAS_STATUS_INTERNAL_ERROR;
      }
      if (la)
        cublasLtMatrixLayoutDestroy(la);
      if (lb)
        cublasLtMatrixLayoutDestroy(lb);
      if (lc)
        cublasLtMatrixLayoutDestroy(lc);
      if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "ink_gpu_b_mm: cublasLtMatmul failed (%d)\n", (int)st);
        g.error_sticky = true;
        return false;
      }
      return true;
    }
  }

  dim3 grid((M + 3u) / 4u, T);
  if (out_bf16) {
    k_mm_bf16_fallback_bf16<<<grid, 128, 0, strm>>>(
        reinterpret_cast<const uint16_t *>(w_data), d_x_bf16,
        reinterpret_cast<uint16_t *>(d_y), M, K, T, ldc);
  } else {
    k_mm_bf16_fallback_f32<<<grid, 128, 0, strm>>>(
        reinterpret_cast<const uint16_t *>(w_data), d_x_bf16,
        reinterpret_cast<float *>(d_y), M, K, T, ldc);
  }
  return true;
}

static bool launch_b_mm_fp8(const uint8_t *w_fp8, const float *w_scale,
                            uint32_t M, uint32_t K, uint32_t T,
                            const uint16_t *d_x_bf16, void *d_y, uint32_t ldc,
                            bool out_bf16, cudaStream_t strm) {
  if (!g.uploaded || g.error_sticky || T == 0 || !w_fp8 || !w_scale ||
      !d_x_bf16 || !d_y || (K & 31u))
    return false;
  uint16_t *d_deq =
      (strm == g.aux_stream) ? g.d_fp8_deq_aux : g.d_fp8_deq_main;
  size_t deq_cap =
      (strm == g.aux_stream) ? g.fp8_deq_aux_bytes : g.fp8_deq_main_bytes;
  size_t need = static_cast<size_t>(M) * K * sizeof(uint16_t);
  if (!d_deq || need > deq_cap) {
    fprintf(stderr, "ink_gpu_b_mm_fp8: dequant scratch too small (%zu > %zu)\n",
            need, deq_cap);
    g.error_sticky = true;
    return false;
  }
  k_dequant_fp8_to_bf16<<<M, 128, 0, strm>>>(w_fp8, w_scale, d_deq, M, K);
  return launch_b_mm_raw(reinterpret_cast<const uint8_t *>(d_deq), M, K, T,
                         d_x_bf16, d_y, ldc, out_bf16, strm);
}

static uint16_t *pbuf_bf16_ptr(uint64_t buf) {
  switch (buf) {
  case kBufX:
    return g.d_pb_x;
  case kBufY:
    return g.d_pb_y;
  case kBufUpdate:
    return g.d_pb_update;
  case kBufShortcut:
    return g.d_pb_shortcut;
  case kBufRouted:
    return g.d_pb_routed;
  case kBufAttnY:
    return g.d_pb_attny_active;
  case kBufFfnH:
    return g.d_pffnh_bf16;
  case kBufLow:
    return g.d_plow_bf16;
  case kBufAccum:
    return g.d_paccum_bf16;
  default:
    return nullptr;
  }
}

static bool launch_b_mm_on(uint64_t id, uint64_t src, uint64_t dst,
                           uint64_t round_out, cudaStream_t strm) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id >= kSlots ||
      src >= kNumPrefillBufs || dst >= kNumPrefillBufs)
    return false;
  const uint16_t *x_bf16 = pbuf_bf16_ptr(src);
  if (!x_bf16)
    return false;
  const auto &w = g.h_dev_bank[id];
  if (!w.data || (w.kind != kKindBf16 && w.kind != kKindFp8) ||
      w.cols > kBufElems[src] || w.rows > kBufElems[dst] || (w.cols & 31u))
    return false;
  void *y_ptr = nullptr;
  bool out_bf16 = true;
  if (dst == kBufRouterZ) {
    y_ptr = g.d_prouter_z;
    out_bf16 = false;
  } else {
    y_ptr = pbuf_bf16_ptr(dst);
    if (!y_ptr)
      return false;
  }
  (void)round_out;
  if (w.kind == kKindFp8) {
    return launch_b_mm_fp8(w.data, reinterpret_cast<const float *>(w.scale),
                           w.rows, w.cols, g.batch_t, x_bf16, y_ptr, w.rows,
                           out_bf16, strm);
  }
  return launch_b_mm_raw(w.data, w.rows, w.cols, g.batch_t, x_bf16, y_ptr,
                         w.rows, out_bf16, strm);
}

static inline bool layer_has_indexer(uint64_t id) {
  if (id + 14 >= kSlots)
    return false;
  const auto &wk = g.h_dev_bank[id + 8];
  const auto &knw = g.h_dev_bank[id + 9];
  const auto &knb = g.h_dev_bank[id + 10];
  const auto &qnw = g.h_dev_bank[id + 11];
  const auto &qnb = g.h_dev_bank[id + 12];
  const auto &wqb = g.h_dev_bank[id + 13];
  const auto &wp = g.h_dev_bank[id + 14];
  return wk.data && knw.data && knb.data && qnw.data && qnb.data && wqb.data &&
         wp.data && wk.kind == 0 && knw.kind == 0 && knb.kind == 0 &&
         qnw.kind == 0 && qnb.kind == 0 && wqb.kind == 0 && wp.kind == 0 &&
         wk.rows == kIxDim && wk.cols == kDim && knw.cols == kIxDim &&
         knb.cols == kIxDim && qnw.cols == kDim && qnb.cols == kDim &&
         wqb.rows == kIxHeads * kIxDim && wqb.cols == kDim &&
         wp.rows == kIxHeads && wp.cols == kDim;
}

static void free_device_resources() {
  if (g.stream)
    cudaStreamSynchronize(g.stream);
  if (g.aux_stream)
    cudaStreamSynchronize(g.aux_stream);
  destroy_graphs();
  expert_store.clear();
  g.capturing = false;
  g.lt_algos.clear();
  if (g.lt_op_desc) {
    cublasLtMatmulDescDestroy(g.lt_op_desc);
    g.lt_op_desc = nullptr;
  }
  if (g.lt_handle) {
    cublasLtDestroy(g.lt_handle);
    g.lt_handle = nullptr;
  }

  for (auto &kv : g.snapshots) {
    if (kv.second.base)
      cudaFree(kv.second.base);
  }
  g.snapshots.clear();
  g.vram_snapshots_bytes = 0;

  auto cfree = [](auto *&p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  auto hfree = [](auto *&p) {
    if (p) {
      cudaFreeHost(p);
      p = nullptr;
    }
  };

  cfree(g.d_rec_state);
  cfree(g.d_kv_cache);
  cfree(g.d_ix_cache);
  cfree(g.d_ix_k_raw);
  cfree(g.d_ix_w);
  cfree(g.d_ix_qn_bf16);
  cfree(g.d_ix_q);
  cfree(g.d_ix_scores);
  cfree(g.d_topk_idx);
  cfree(g.d_attn_split_out);
  cfree(g.d_attn_split_ml);
  cfree(g.d_fp8_deq_main);
  cfree(g.d_fp8_deq_aux);
  g.fp8_deq_main_bytes = 0;
  g.fp8_deq_aux_bytes = 0;
  g.dense_fp8_active = false;
  cfree(g.d_mtp_kv_cache);
  cfree(g.d_mtp_ix_cache);
  cfree(g.d_mtp_h_last);
  cfree(g.d_verify_arena);
  g.verify_arena_bytes = 0;
  g.d_mtp_cat_bf16 = nullptr;
  g.d_mtp_res_f32 = nullptr;
  g.d_mtp_res_bf16 = nullptr;
  g.d_mtp_h_ping = nullptr;
  g.d_mtp_h_pong = nullptr;
  g.d_mtp_sync_h = nullptr;
  g.d_mtp_draft_ids = nullptr;
  g.d_mtp_params = nullptr;
  g.d_verify_params = nullptr;
  g.d_v_x = nullptr;
  g.d_v_y = nullptr;
  g.d_v_y_bf16 = nullptr;
  g.d_v_update = nullptr;
  g.d_v_shortcut = nullptr;
  g.d_v_shortcut_bf16 = nullptr;
  g.d_v_routed = nullptr;
  g.d_v_q = nullptr;
  g.d_v_k = nullptr;
  g.d_v_v = nullptr;
  g.d_v_attny = nullptr;
  g.d_v_attny_bf16 = nullptr;
  g.d_v_beta = nullptr;
  g.d_v_decay = nullptr;
  g.d_v_gate = nullptr;
  g.d_v_ffnh = nullptr;
  g.d_v_ffnh_bf16 = nullptr;
  g.d_v_router_z = nullptr;
  g.d_v_low = nullptr;
  g.d_v_low_bf16 = nullptr;
  g.d_v_accum = nullptr;
  g.d_v_accum_bf16 = nullptr;
  g.d_v_hidden = nullptr;
  g.d_v_hidden_bf16 = nullptr;
  g.d_v_ix_k_raw = nullptr;
  g.d_v_ix_w = nullptr;
  g.d_v_ix_qn_bf16 = nullptr;
  g.d_v_ix_q = nullptr;
  g.d_v_ix_scores = nullptr;
  g.d_v_topk_idx = nullptr;
  g.d_v_attn_split_out = nullptr;
  g.d_v_attn_split_ml = nullptr;
  g.d_v_expert_ids = nullptr;
  g.d_v_expert_mass = nullptr;
  g.d_v_moe_h_bf16 = nullptr;
  g.d_v_moe_tmp = nullptr;
  g.d_v_unique_experts = nullptr;
  g.d_v_num_unique = nullptr;
  g.d_v_mtop_parts = nullptr;
  g.d_v_mtop_out = nullptr;
  g.d_v_rec_k = nullptr;
  g.d_v_rec_v = nullptr;
  g.d_v_rec_beta = nullptr;
  g.d_v_rec_decay = nullptr;
  g.d_v_conv_raw = nullptr;
  hfree(g.h_mtp_draft_ids);
  hfree(g.h_v_mwinner);
  cfree(g.d_draft_lm_w);
  cfree(g.d_draft_lm_s);
  cfree(g.d_draft_lut);
  g.draft_vocab = 0;
  g.mtp_weights_loaded = false;
  g.mtp_depth_active = 0;
  g.mtp_pos = 0;
  g.mtp_stat_rounds = 0;
  g.mtp_stat_drafted = 0;
  g.mtp_stat_accepted = 0;
  g.mtp_stat_verify_calls = 0;
  g.mtp_q_len = 0;
  g.mtp_q_idx = 0;
  g.mtp_q_nsync = 0;
  g.mtp_q_sync_pos = 0;
  g.mtp_q_from_verify = false;
  g.ix_chunk_cap = 0;
  cfree(g.d_buf_arena);
  cfree(g.d_buf_bf16_arena);
  for (size_t i = 0; i < kNumBufs; ++i) {
    g.d_bufs[i] = nullptr;
    g.d_buf_bf16[i] = nullptr;
  }
  cfree(g.d_expert_ids);
  cfree(g.d_expert_mass);
  cfree(g.d_moe_h_bf16);
  cfree(g.d_moe_tmp);
  cfree(g.d_top_parts);
  hfree(g.h_winner);
  cfree(g.d_vocab_meta);
  cfree(g.d_mtop_parts);
  hfree(g.h_mwinner);
  cfree(g.d_step_params);
  g.vocab_meta_loaded = false;

  cfree(g.d_batch_tokens);
  cfree(g.d_pb_persist_arena);
  g.d_pb_x = nullptr;
  g.d_pb_y = nullptr;
  g.d_pb_shortcut = nullptr;
  g.d_pb_update = nullptr;
  g.d_pb_routed = nullptr;
  cfree(g.d_pwork_arena);
  g.pwork_arena_bytes = 0;
  g.d_prec_in_bf16 = nullptr;
  g.d_pconv_dq = nullptr;
  g.d_pconv_dk = nullptr;
  g.d_pconv_dv = nullptr;
  g.d_pdelta_db = nullptr;
  g.d_pattny_rec_f32 = nullptr;
  g.d_pattny_rec_bf16 = nullptr;
  g.d_pattn_qkv_bf16 = nullptr;
  g.d_pattny_attn_bf16 = nullptr;
  g.d_pix_k_raw = nullptr;
  g.d_pix_qn_bf16 = nullptr;
  g.d_pix_q_bf16 = nullptr;
  g.d_pix_w = nullptr;
  g.d_ptopk_idx = nullptr;
  g.d_pix_scores = nullptr;
  g.d_pffnh_bf16 = nullptr;
  g.d_prouter_z = nullptr;
  g.d_plow_bf16 = nullptr;
  g.d_paccum_bf16 = nullptr;
  g.d_pexpert_ids = nullptr;
  g.d_pexpert_mass = nullptr;
  g.d_pmoe_h_bf16 = nullptr;
  g.d_pmoe_tmp_bf16 = nullptr;
  g.d_sorted_tok = nullptr;
  g.d_sorted_pair = nullptr;
  g.d_tiles = nullptr;
  g.d_num_tiles = nullptr;
  g.d_pb_attny_active = nullptr;
  cfree(g.d_lt_ws_main);
  cfree(g.d_lt_ws_aux);
  g.lt_ws_bytes = 0;
  g.prefill_cap = 0;
  g.batch_t = 0;
  g.batch_pos = 0;
  g.max_tiles_cap = 0;

  cfree(g.d_bank);
  for (uint8_t *p : g.slabs) {
    if (p)
      cudaFree(p);
  }
  g.slabs.clear();
  if (g.ev_fork) {
    cudaEventDestroy(g.ev_fork);
    g.ev_fork = nullptr;
  }
  if (g.ev_join) {
    cudaEventDestroy(g.ev_join);
    g.ev_join = nullptr;
  }
  if (g.aux_stream) {
    cudaStreamDestroy(g.aux_stream);
    g.aux_stream = nullptr;
  }
  if (g.stream) {
    cudaStreamDestroy(g.stream);
    g.stream = nullptr;
  }
  g.uploaded = false;
  g.error_sticky = false;
  g.context_size = 0;
  g.state_elems = 0;
  g.vram_weights_bytes = 0;
  g.vram_state_bytes = 0;
  g.vram_scratch_bytes = 0;
  g.unique_buffers = 0;
}

} // namespace

// ---------------- Host lifecycle & telemetry API ----------------

extern "C" void ink_gpu_free() {
  free_device_resources();
  std::fill_n(g.h_bank, kSlots, HostView{});
  std::fill_n(g.h_dev_bank, kSlots, DevView{});
  g.bound_slots = 0;
  expert_store.requested_bytes=0;
  expert_store.cpu_layers=0;
  kv_words=512;
  g.graphs_enabled=true;
  g.dense_fp8_requested = false;
  g.mtp_depth_requested = 0;
}

extern "C" void ink_gpu_reset() { ink_gpu_free(); }

extern "C" int ink_gpu_set_kv_bits(unsigned bits) {
  if (g.uploaded || (bits!=4 && bits!=8 && bits!=16)) return 0;
  kv_words=bits==16?512:(bits==8?272:144);
  return 1;
}
extern "C" int ink_gpu_set_offload(uint64_t cache_bytes, uint32_t cpu_layers) {
  if (g.uploaded || cpu_layers>29 || cache_bytes>(64ULL<<30)) return 0;
  expert_store.requested_bytes=cache_bytes;
  expert_store.cpu_layers=cpu_layers;
  g.graphs_enabled=!expert_store.enabled();
  return 1;
}
extern "C" int ink_gpu_set_expert_io(uint32_t workers, uint32_t rank, uint64_t host_budget, uint32_t host_embeddings, uint32_t duplex) {
  auto &c=expert_store;
  if (g.uploaded || workers>8 || rank>1 || host_budget>(64ULL<<30) || ((workers || rank || host_budget) && !c.requested_bytes)) return 0;
  if (host_embeddings>1 || (host_embeddings && !c.requested_bytes)) return 0;
  if (duplex>1 || (duplex && host_budget<5*kPairBytes)) return 0;
  c.duplex = duplex;
  c.host_embeddings = host_embeddings;
  c.host_budget=host_budget;
  c.workers=workers;
  c.rank_prefill=rank;
  return 1;
}
extern "C" int ink_gpu_map_experts(const void *start, size_t len, int fd) {
  auto &c=expert_store;
  if (g.uploaded || !c.workers || !start || !len || fd<0) return 0;
  int owned=fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (owned<0) return 0;
  c.regions.push_back({reinterpret_cast<uintptr_t>(start),len,owned});
  return 1;
}
extern "C" int ink_gpu_expert_stats(uint64_t *out, size_t n) {
  if (!g.uploaded || !out || n<8) return 0;
  auto &c=expert_store;
  out[0]=c.count; out[1]=c.count*kPairBytes; out[2]=c.offloaded*kPairBytes;
  out[3]=c.hits; out[4]=c.misses; out[5]=c.evictions; out[6]=c.misses*kPairBytes;
  out[7]=c.cpu_pairs;
  if (n>=16) { out[14]=c.draft_filtered; out[15]=c.draft_skipped; }
  if (n>=14) out[13]=c.concurrent;
  if (n>=13) { out[11]=c.cold.size(); out[12]=c.demotions; }
  if (n>=11) {
    out[8]=c.direct_reads; out[9]=c.fallback_reads; out[10]=c.host_hits;
  }
  return 1;
}

extern "C" int ink_gpu_set_dense_fp8(int enabled) {
  g.dense_fp8_requested = (enabled != 0);
  return 1;
}

extern "C" uint64_t ink_gpu_dense_fp8_enabled() {
  return (g.uploaded ? g.dense_fp8_active : g.dense_fp8_requested) ? 1ULL
                                                                   : 0ULL;
}

extern "C" int ink_gpu_set_graphs(int enabled) {
  if (expert_store.enabled() && enabled) return 0;
  g.graphs_enabled = (enabled != 0);
  return 1;
}

extern "C" uint64_t ink_gpu_graphs_enabled() {
  return g.graphs_enabled ? 1ULL : 0ULL;
}

extern "C" uint64_t ink_gpu_batch_cap() {
  // Limit scheduling only. Preserve the reference width used by cuBLASLt
  // so cache capacity cannot silently change floating-point reduction order.
  size_t cap=g.prefill_cap;
  if (expert_store.count && expert_store.count<512)
    cap=std::min(cap,expert_store.count/10);
  if (expert_store.cpu_layers) cap=std::min<size_t>(cap,64);
  return static_cast<uint64_t>(cap);
}

extern "C" int ink_gpu_bind(size_t id, const uint8_t *data,
                            const uint8_t *scale, size_t rows, size_t cols,
                            unsigned kind) {
  if (id >= kSlots || !data || !rows || !cols || g.h_bank[id].data ||
      kind > 2 || rows > kVocab || cols > 131072 ||
      (kind == 2 && (!scale || (cols % 32) != 0))) {
    return 0;
  }
  g.h_bank[id] = {data, scale, rows, cols, kind};
  g.bound_slots++;
  return 1;
}

extern "C" int ink_gpu_upload(size_t context_size,
                              uint64_t min_free_headroom_bytes) {
  if (context_size < 4 || context_size > kMaxContext)
    return 0;
  // Upload resets device state but retains the current host checkpoint bindings.
  std::vector<ExpertStore::Mapping> files;
  files.swap(expert_store.regions);
  const bool host_embeddings = expert_store.host_embeddings;
  const bool duplex = expert_store.duplex;
  const auto budget = expert_store.host_budget;
  const auto workers = expert_store.workers;
  const auto rank = expert_store.rank_prefill;
  free_device_resources();
  files.swap(expert_store.regions);
  expert_store.host_embeddings = host_embeddings;
  expert_store.duplex = duplex;
  expert_store.host_budget = budget;
  expert_store.workers = workers;
  expert_store.rank_prefill = rank;

  if (!expert_store.plan()) {
    fprintf(stderr,"Invalid expert layout or insufficient cache for routed group\n");
    return 0;
  }
  const bool use_fp8 = g.dense_fp8_requested;
  auto should_quantize_fp8 = [&](size_t slot, const HostView &v) -> bool {
    if (!use_fp8 || v.kind != kKindBf16)
      return false;
    if (slot == kTail)
      return false; // Keep tok_embeddings lossless BF16 (only 1 row read/tok).
    if (v.rows < 24 || v.cols < 256 || (v.cols & 31u) != 0)
      return false;
    if (slot < kTail || slot >= kMtpBase) {
      size_t off = slot % 2048;
      // Keep DSA Lightning Indexer projections (8, 13, 14) & MoE router gate (25) lossless BF16.
      if (off == 8 || off == 13 || off == 14 || off == 25)
        return false;
    }
    return true;
  };

  struct BlobKey {
    const uint8_t *ptr;
    size_t len;
    bool is_fp8;
    bool operator==(const BlobKey &o) const {
      return ptr == o.ptr && len == o.len && is_fp8 == o.is_fp8;
    }
  };
  struct BlobHash {
    size_t operator()(const BlobKey &k) const {
      return std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.ptr)) ^
             (std::hash<size_t>{}(k.len) << 1) ^
             (k.is_fp8 ? 0x9e3779b97f4a7c15ULL : 0ULL);
    }
  };
  struct BlobPlacement {
    const uint8_t *host_ptr;
    size_t len;
    size_t slab_idx;
    size_t offset;
    bool quant_fp8;
    uint32_t rows;
    uint32_t cols;
    size_t scale_slab_idx;
    size_t scale_offset;
  };

  std::unordered_map<BlobKey, size_t, BlobHash> seen;
  std::vector<BlobPlacement> blobs;
  std::vector<size_t> slab_sizes;

  auto alloc_in_slab = [&](size_t nbytes, size_t &out_slab, size_t &out_off) {
    size_t aligned = align_up(nbytes, kAlign);
    if (!slab_sizes.empty() && slab_sizes.back() + aligned <= kSlabBytes) {
      out_slab = slab_sizes.size() - 1;
      out_off = slab_sizes.back();
      slab_sizes.back() += aligned;
    } else {
      out_slab = slab_sizes.size();
      out_off = 0;
      slab_sizes.push_back(aligned);
    }
  };

  auto plan_blob = [&](const uint8_t *ptr, size_t len) -> size_t {
    BlobKey key{ptr, len, false};
    auto it = seen.find(key);
    if (it != seen.end())
      return it->second;
    size_t slab_idx = 0, off = 0;
    alloc_in_slab(len, slab_idx, off);
    size_t idx = blobs.size();
    blobs.push_back({ptr, len, slab_idx, off, false, 0, 0, 0, 0});
    seen.emplace(key, idx);
    return idx;
  };

  auto plan_fp8_blob = [&](const uint8_t *ptr, size_t rows,
                           size_t cols) -> size_t {
    size_t src_bytes = rows * cols * sizeof(uint16_t);
    BlobKey key{ptr, src_bytes, true};
    auto it = seen.find(key);
    if (it != seen.end())
      return it->second;
    size_t d_slab = 0, d_off = 0, s_slab = 0, s_off = 0;
    alloc_in_slab(rows * cols, d_slab, d_off);
    alloc_in_slab(rows * sizeof(float), s_slab, s_off);
    size_t idx = blobs.size();
    blobs.push_back({ptr, rows * cols, d_slab, d_off, true,
                     static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                     s_slab, s_off});
    seen.emplace(key, idx);
    return idx;
  };

  struct SlotRefs {
    size_t data_blob;
    size_t scale_blob;
    bool valid;
    bool is_fp8;
  };
  std::vector<SlotRefs> refs(kSlots, {0, 0, false, false});

  // Pack contiguous input projection groups (zero extra bytes, exact 256B alignment)
  // so batched prefill fuses recurrent (6->1 GEMM: M=18528) and attention (3->1 GEMM: M=4608).
  // In FP8 mode, both FP8 weight rows and FP32 row scales are packed contiguously.
  auto plan_contiguous_group = [&](const size_t *slot_ids, size_t n_slots,
                                   const size_t *exp_rows) {
    bool grp_fp8 = use_fp8;
    size_t group_data_bytes = 0;
    size_t group_scale_bytes = 0;
    for (size_t i = 0; i < n_slots; ++i) {
      size_t id = slot_ids[i];
      if (id >= kSlots || refs[id].valid)
        return;
      const auto &v = g.h_bank[id];
      if (!v.data || v.kind != kKindBf16 || v.rows != exp_rows[i] ||
          v.cols != kDim)
        return;
      if (grp_fp8 && !should_quantize_fp8(id, v))
        return;
      size_t src_nb = data_nbytes(v);
      size_t dst_nb = grp_fp8 ? (v.rows * v.cols) : src_nb;
      if (dst_nb % kAlign != 0)
        return;
      if (seen.find(BlobKey{v.data, src_nb, grp_fp8}) != seen.end())
        return;
      group_data_bytes += dst_nb;
      if (grp_fp8)
        group_scale_bytes += v.rows * sizeof(float);
    }
    if (slab_sizes.empty() || slab_sizes.back() + group_data_bytes > kSlabBytes)
      slab_sizes.push_back(0);
    size_t d_slab = slab_sizes.size() - 1;
    size_t s_slab = 0, s_cur = 0;
    if (grp_fp8)
      alloc_in_slab(group_scale_bytes, s_slab, s_cur);
    for (size_t i = 0; i < n_slots; ++i) {
      size_t id = slot_ids[i];
      const auto &v = g.h_bank[id];
      size_t src_nb = data_nbytes(v);
      size_t dst_nb = grp_fp8 ? (v.rows * v.cols) : src_nb;
      size_t d_off = slab_sizes[d_slab];
      slab_sizes[d_slab] += dst_nb;
      size_t sc_off = s_cur;
      if (grp_fp8)
        s_cur += v.rows * sizeof(float);
      size_t idx = blobs.size();
      blobs.push_back({v.data, dst_nb, d_slab, d_off, grp_fp8,
                       static_cast<uint32_t>(v.rows),
                       static_cast<uint32_t>(v.cols), s_slab, sc_off});
      seen.emplace(BlobKey{v.data, src_nb, grp_fp8}, idx);
      refs[id].valid = true;
      refs[id].is_fp8 = grp_fp8;
      refs[id].data_blob = idx;
    }
  };

  for (size_t layer = 0; layer < 72; ++layer) {
    size_t base = layer * 2048;
    const size_t rec_slots[6] = {base + 4,  base + 5,  base + 6,
                                 base + 15, base + 11, base + 12};
    const size_t rec_rows[6] = {3072, 9216, 4608, 1536, 72, 24};
    plan_contiguous_group(rec_slots, 6, rec_rows);
    const size_t attn_slots[3] = {base + 4, base + 5, base + 6};
    const size_t attn_rows[3] = {4096, 256, 256};
    plan_contiguous_group(attn_slots, 3, attn_rows);
  }
  {
    const size_t mtp_attn_slots[3] = {kMtpBase + 4, kMtpBase + 5, kMtpBase + 6};
    const size_t mtp_attn_rows[3] = {4096, 256, 256};
    plan_contiguous_group(mtp_attn_slots, 3, mtp_attn_rows);
  }

  bool any_fp8 = false;
  size_t fp8_deq_main_bytes = 0;
  size_t fp8_deq_aux_bytes = 0;
  for (size_t id = 0; id < kSlots; ++id) {
    if (refs[id].valid) {
      if (refs[id].is_fp8) {
        any_fp8 = true;
        fp8_deq_main_bytes = std::max(fp8_deq_main_bytes, kFp8DeqMainBytes);
      }
      continue;
    }
    const auto &v = g.h_bank[id];
    if (!v.data)
      continue;
    if (id == kTail && host_embeddings) continue;
    if (v.kind==kKindMxfp4 && (expert_store.on_cpu(id) || expert_store.count)) continue;
    refs[id].valid = true;
    if (should_quantize_fp8(id, v)) {
      refs[id].is_fp8 = true;
      refs[id].data_blob = plan_fp8_blob(v.data, v.rows, v.cols);
      any_fp8 = true;
      if (id != kTail + 3) {
        size_t bf16_nb = v.rows * v.cols * sizeof(uint16_t);
        fp8_deq_main_bytes = std::max(fp8_deq_main_bytes, bf16_nb);
        if (id < kTail && ((id % 2048) == 21 || (id % 2048) == 22) &&
            bf16_nb <= kFp8DeqAuxBytes) {
          fp8_deq_aux_bytes = std::max(fp8_deq_aux_bytes, bf16_nb);
        }
      }
    } else {
      refs[id].is_fp8 = false;
      refs[id].data_blob = plan_blob(v.data, data_nbytes(v));
      if (v.kind == kKindMxfp4)
        refs[id].scale_blob = plan_blob(v.scale, scale_nbytes(v));
    }
  }
  if (fp8_deq_main_bytes > 0)
    fp8_deq_main_bytes = align_up(fp8_deq_main_bytes, kAlign);
  if (fp8_deq_aux_bytes > 0)
    fp8_deq_aux_bytes = align_up(fp8_deq_aux_bytes, kAlign);

  size_t weights_bytes = expert_store.arena_bytes();
  for (size_t s : slab_sizes)
    weights_bytes += s;

  bool has_mtp =
      (refs[kMtpBase + 0].valid && refs[kMtpBase + 1].valid &&
       refs[kMtpBase + 2].valid && refs[kMtpBase + 3].valid &&
       refs[kMtpBase + 4].valid && refs[kMtpBase + 5].valid &&
       refs[kMtpBase + 6].valid && refs[kMtpBase + 7].valid &&
       refs[kMtpBase + 16].valid && refs[kMtpBase + 18].valid &&
       refs[kMtpBase + 21].valid && refs[kMtpBase + 22].valid &&
       refs[kMtpBase + 24].valid && refs[kMtpBase + 25].valid &&
       refs[kMtpBase + 26].valid && refs[kMtpBase + 27].valid &&
       refs[kMtpBase + 28].valid && refs[kMtpBase + 29].valid);

  size_t state_elems = kKvBase + kKvLayers * context_size * 512;
  size_t rec_state_bytes = kKvBase * sizeof(float);
  size_t kv_cache_bytes = kKvLayers * context_size * kv_words * sizeof(uint16_t);
  size_t ix_cache_bytes = kKvLayers * context_size * kIxDim * sizeof(uint16_t);
  size_t mtp_kv_bytes = has_mtp ? (context_size * kv_words * sizeof(uint16_t)) : 0;
  size_t mtp_ix_bytes = has_mtp ? (context_size * kIxDim * sizeof(uint16_t)) : 0;
  size_t mtp_h_last_bytes = has_mtp ? (kDim * sizeof(uint16_t)) : 0;
  size_t state_bytes = rec_state_bytes + kv_cache_bytes + ix_cache_bytes +
                       mtp_kv_bytes + mtp_ix_bytes + mtp_h_last_bytes;

  size_t verify_arena_bytes = 0;
  if (has_mtp) {
    auto add_v = [&](size_t nb) { verify_arena_bytes = align_up(verify_arena_bytes + nb, kAlign); };
    add_v(kVerifyMax * 2 * kDim * sizeof(uint16_t));         // d_mtp_cat_bf16
    add_v(kVerifyMax * kDim * sizeof(float));                // d_mtp_res_f32
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_mtp_res_bf16
    add_v(kDim * sizeof(uint16_t));                          // d_mtp_h_ping
    add_v(kDim * sizeof(uint16_t));                          // d_mtp_h_pong
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_mtp_sync_h
    add_v(kMaxMtpDepth * sizeof(uint32_t));                  // d_mtp_draft_ids
    add_v(sizeof(DevMtpParams));                             // d_mtp_params
    add_v(sizeof(DevVerifyParams));                          // d_verify_params
    add_v(kVerifyMax * 9216 * sizeof(float));                // d_v_x
    add_v(kVerifyMax * kDim * sizeof(float));                // d_v_y
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_v_y_bf16
    add_v(kVerifyMax * kDim * sizeof(float));                // d_v_update
    add_v(kVerifyMax * kDim * sizeof(float));                // d_v_shortcut
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_v_shortcut_bf16
    add_v(kVerifyMax * kDim * sizeof(float));                // d_v_routed
    add_v(kVerifyMax * 4096 * sizeof(float));                // d_v_q
    add_v(kVerifyMax * 9216 * sizeof(float));                // d_v_k
    add_v(kVerifyMax * 4608 * sizeof(float));                // d_v_v
    add_v(kVerifyMax * 4096 * sizeof(float));                // d_v_attny
    add_v(kVerifyMax * 4096 * sizeof(uint16_t));             // d_v_attny_bf16
    add_v(kVerifyMax * 72 * sizeof(float));                  // d_v_beta
    add_v(kVerifyMax * 24 * sizeof(float));                  // d_v_decay
    add_v(kVerifyMax * 1536 * sizeof(float));                // d_v_gate
    add_v(kVerifyMax * 12288 * sizeof(float));               // d_v_ffnh
    add_v(kVerifyMax * 12288 * sizeof(uint16_t));            // d_v_ffnh_bf16
    add_v(kVerifyMax * 512 * sizeof(float));                 // d_v_router_z
    add_v(kVerifyMax * 768 * sizeof(float));                 // d_v_low
    add_v(kVerifyMax * 768 * sizeof(uint16_t));              // d_v_low_bf16
    add_v(kVerifyMax * 768 * sizeof(float));                 // d_v_accum
    add_v(kVerifyMax * 768 * sizeof(uint16_t));              // d_v_accum_bf16
    add_v(kVerifyMax * kDim * sizeof(float));                // d_v_hidden
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_v_hidden_bf16
    add_v(kVerifyMax * kIxDim * sizeof(float));              // d_v_ix_k_raw
    add_v(kVerifyMax * kIxHeads * sizeof(float));            // d_v_ix_w
    add_v(kVerifyMax * kDim * sizeof(uint16_t));             // d_v_ix_qn_bf16
    add_v(kVerifyMax * kIxHeads * kIxDim * sizeof(float));   // d_v_ix_q
    add_v(kVerifyMax * context_size * sizeof(float));        // d_v_ix_scores
    add_v(kVerifyMax * kDsaTopK * sizeof(uint32_t));         // d_v_topk_idx
    add_v(kVerifyMax * 16ULL * kAttnSplits * 256ULL * sizeof(float)); // d_v_attn_split_out
    add_v(kVerifyMax * 16ULL * kAttnSplits * sizeof(float2));         // d_v_attn_split_ml
    add_v(kVerifyMax * 10 * sizeof(uint32_t));               // d_v_expert_ids
    add_v(kVerifyMax * 10 * sizeof(float));                  // d_v_expert_mass
    add_v(kVerifyMax * 10 * 4096 * sizeof(uint16_t));        // d_v_moe_h_bf16
    add_v(kVerifyMax * 10 * 768 * sizeof(float));            // d_v_moe_tmp
    add_v(kVerifyMax * 10 * sizeof(UniqueExpert));           // d_v_unique_experts
    add_v(sizeof(uint32_t));                                 // d_v_num_unique
    add_v(kVerifyMax * 1024 * sizeof(MaskedPick));           // d_v_mtop_parts
    add_v(kVerifyMax * sizeof(MaskedPick));                  // d_v_mtop_out
    add_v(kRecLayers * kVerifyMax * 9216 * sizeof(float));   // d_v_rec_k
    add_v(kRecLayers * kVerifyMax * 4608 * sizeof(float));   // d_v_rec_v
    add_v(kRecLayers * kVerifyMax * 72 * sizeof(float));     // d_v_rec_beta
    add_v(kRecLayers * kVerifyMax * 24 * sizeof(float));     // d_v_rec_decay
    add_v(kRecLayers * kVerifyMax * 16896 * sizeof(uint16_t)); // d_v_conv_raw
  }

  size_t buf_total_elems = 0;
  size_t buf_bf16_total_elems = 0;
  for (size_t i = 0; i < kNumBufs; ++i) {
    buf_total_elems += align_up(kBufElems[i], 64);
    if (i < kBufLogits)
      buf_bf16_total_elems += align_up(kBufElems[i], 64);
  }

  size_t bank_bytes = kSlots * sizeof(DevView);
  size_t attn_split_bytes = 16ULL * kAttnSplits * 256ULL * sizeof(float) +
                            16ULL * kAttnSplits * sizeof(float2);
  size_t dsa_decode_scratch =
      kIxDim * sizeof(float) + kIxHeads * sizeof(float) +
      kDim * sizeof(uint16_t) + kIxHeads * kIxDim * sizeof(float) +
      context_size * sizeof(float) + kDsaTopK * sizeof(uint32_t) +
      attn_split_bytes;
  size_t decode_scratch = expert_store.embedding_bytes(context_size) +
                          buf_total_elems * sizeof(float) +
                          buf_bf16_total_elems * sizeof(uint16_t) + bank_bytes +
                          10 * sizeof(uint32_t) + 10 * sizeof(float) +
                          10 * 4096 * sizeof(uint16_t) +
                          10 * 768 * sizeof(float) + 513 * sizeof(Pick) +
                          kVocab * sizeof(uint32_t) +
                          257 * sizeof(MaskedPick) + sizeof(DevStepParams) +
                          dsa_decode_scratch + verify_arena_bytes;

  size_t free_b = 0, total_b = 0;
  if (!check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo"))
    return 0;
  g.free_before_bytes = free_b;
  g.total_vram_bytes = total_b;

  auto calc_work_arena = [&](size_t cap, size_t &out_ix_chunk,
                             size_t &out_max_tiles,
                             size_t &out_persist_elems) -> size_t {
    out_ix_chunk = std::min<size_t>(
        cap, std::min<size_t>(
                 512, std::max<size_t>(
                          64, (kIxMaxScoresBytes / sizeof(float)) /
                                  std::max<size_t>(1, context_size))));
    if (out_ix_chunk > cap)
      out_ix_chunk = cap;
    size_t mp = cap * 10;
    out_max_tiles = std::min<size_t>(mp, 512 + mp / kMoeTileToks);
    out_persist_elems = align_up(cap * 9216, 128) +
                        4 * align_up(cap * kDim, 128);
    // Recurrent overlay
    size_t rec_b = 0;
    rec_b = align_up(rec_b + cap * kRecInCols * sizeof(uint16_t), kAlign);
    rec_b = align_up(rec_b + 24 * cap * 128 * sizeof(float), kAlign);
    rec_b = align_up(rec_b + 24 * cap * 3 * 128 * sizeof(float), kAlign);
    rec_b = align_up(rec_b + 24 * cap * 3 * 64 * sizeof(float), kAlign);
    rec_b = align_up(rec_b + 24 * cap * sizeof(float4), kAlign);
    rec_b = align_up(rec_b + cap * 1536 * sizeof(float), kAlign);
    rec_b = align_up(rec_b + cap * 1536 * sizeof(uint16_t), kAlign);
    // Attention + DSA overlay
    size_t attn_b = 0;
    attn_b = align_up(attn_b + cap * kAttnInCols * sizeof(uint16_t), kAlign);
    attn_b = align_up(attn_b + cap * 4096 * sizeof(uint16_t), kAlign);
    attn_b = align_up(attn_b + cap * kIxDim * sizeof(float), kAlign);
    attn_b = align_up(attn_b + cap * kDim * sizeof(uint16_t), kAlign);
    attn_b = align_up(attn_b + cap * kIxHeads * kIxDim * sizeof(uint16_t), kAlign);
    attn_b = align_up(attn_b + cap * kIxHeads * sizeof(float), kAlign);
    attn_b = align_up(attn_b + cap * kDsaTopK * sizeof(uint32_t), kAlign);
    attn_b = align_up(attn_b + out_ix_chunk * context_size * sizeof(float), kAlign);
    // MoE + Shared/Dense FFN overlay
    size_t moe_b = 0;
    moe_b = align_up(moe_b + cap * 12288 * sizeof(uint16_t), kAlign);
    moe_b = align_up(moe_b + cap * 512 * sizeof(float), kAlign);
    moe_b = align_up(moe_b + cap * 768 * sizeof(uint16_t), kAlign);
    moe_b = align_up(moe_b + cap * 768 * sizeof(uint16_t), kAlign);
    moe_b = align_up(moe_b + mp * sizeof(uint32_t), kAlign);
    moe_b = align_up(moe_b + mp * sizeof(float), kAlign);
    moe_b = align_up(moe_b + mp * 4096 * sizeof(uint16_t), kAlign);
    moe_b = align_up(moe_b + mp * 768 * sizeof(uint16_t), kAlign);
    moe_b = align_up(moe_b + mp * sizeof(uint32_t), kAlign);
    moe_b = align_up(moe_b + mp * sizeof(uint32_t), kAlign);
    moe_b = align_up(moe_b + out_max_tiles * sizeof(WorkTile), kAlign);
    moe_b = align_up(moe_b + sizeof(uint32_t), kAlign);
    return std::max({rec_b, attn_b, moe_b});
  };

  // Adaptively select widest prefill_cap (up to 4096) & cuBLASLt workspace within VRAM headroom
  size_t prefill_cap = 0, ix_chunk_cap = 0, max_tiles = 0, persist_elems = 0;
  size_t work_arena_bytes = 0, lt_ws_bytes = 0, scratch_bytes = 0, total_needed = 0;
  const size_t cap_cands[] = {4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 4};
  const size_t ws_cands[] = {
      (free_b >= (8ULL << 30)) ? (32ULL << 20) : (8ULL << 20),
      8ULL << 20,
      0ULL};
  bool found_plan = false;
  for (size_t ws_try : ws_cands) {
    for (size_t cap_try : cap_cands) {
      size_t c_eff = std::min<size_t>(context_size, cap_try);
      if (c_eff == 0)
        continue;
      size_t ixc = 0, mt = 0, pe = 0;
      size_t wa = calc_work_arena(c_eff, ixc, mt, pe);
      size_t pf_sc = c_eff * sizeof(uint32_t) + pe * sizeof(uint16_t) + wa +
                     2 * ws_try + fp8_deq_main_bytes + fp8_deq_aux_bytes;
      size_t tot = weights_bytes + state_bytes + decode_scratch + pf_sc;
      if (tot + min_free_headroom_bytes <= free_b) {
        prefill_cap = c_eff;
        ix_chunk_cap = ixc;
        max_tiles = mt;
        persist_elems = pe;
        work_arena_bytes = wa;
        lt_ws_bytes = ws_try;
        scratch_bytes = decode_scratch + pf_sc;
        total_needed = tot;
        found_plan = true;
        break;
      }
    }
    if (found_plan)
      break;
  }

  if (!found_plan) {
    size_t c_min = std::min<size_t>(context_size, 256);
    size_t ixc = 0, mt = 0, pe = 0;
    size_t wa = calc_work_arena(c_min, ixc, mt, pe);
    total_needed = weights_bytes + state_bytes + decode_scratch +
                   c_min * sizeof(uint32_t) + pe * sizeof(uint16_t) + wa;
    fprintf(stderr,
            "ink_gpu_upload: insufficient VRAM: free=%zu MiB, needed=%zu MiB, "
            "headroom=%zu MiB\n",
            free_b >> 20, total_needed >> 20,
            static_cast<size_t>(min_free_headroom_bytes >> 20));
    return 0;
  }

  if (!check_cuda(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags(main)") ||
      !check_cuda(
          cudaStreamCreateWithFlags(&g.aux_stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags(aux)") ||
      !check_cuda(cudaEventCreateWithFlags(&g.ev_fork, cudaEventDisableTiming),
                  "cudaEventCreate(fork)") ||
      !check_cuda(cudaEventCreateWithFlags(&g.ev_join, cudaEventDisableTiming),
                  "cudaEventCreate(join)")) {
    free_device_resources();
    return 0;
  }

  if (cublasLtCreate(&g.lt_handle) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescCreate(&g.lt_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ink_gpu_upload: cublasLtCreate failed\n");
    free_device_resources();
    return 0;
  }
  cublasOperation_t transA = CUBLAS_OP_T;
  cublasOperation_t transB = CUBLAS_OP_N;
  if (cublasLtMatmulDescSetAttribute(g.lt_op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                     &transA, sizeof(transA)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(g.lt_op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                     &transB, sizeof(transB)) !=
          CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ink_gpu_upload: cublasLtMatmulDescSetAttribute failed\n");
    free_device_resources();
    return 0;
  }

  if (!check_cuda(cudaMemcpyToSymbol(d_kv_words,&kv_words,sizeof(kv_words)), "KV stride") ||
      !expert_store.alloc()) { free_device_resources(); return 0; }
  g.slabs.resize(slab_sizes.size(), nullptr);
  for (size_t s = 0; s < slab_sizes.size(); ++s) {
    if (!check_cuda(cudaMalloc(&g.slabs[s], slab_sizes[s]),
                    "cudaMalloc(slab)")) {
      free_device_resources();
      return 0;
    }
  }

  uint8_t *stage = nullptr;
  if (!check_cuda(cudaMallocHost(&stage, kStageBytes), "cudaMallocHost")) {
    free_device_resources();
    return 0;
  }
  uint16_t *d_quant_stage = nullptr;
  if (any_fp8 &&
      !check_cuda(cudaMalloc(&d_quant_stage, kStageBytes),
                  "cudaMalloc(d_quant_stage)")) {
    cudaFreeHost(stage);
    free_device_resources();
    return 0;
  }
  for (const auto &b : blobs) {
    uint8_t *dst_base = g.slabs[b.slab_idx] + b.offset;
    if (!b.quant_fp8) {
      size_t done = 0;
      while (done < b.len) {
        size_t chunk = std::min(kStageBytes, b.len - done);
        memcpy(stage, b.host_ptr + done, chunk);
        if (!check_cuda(cudaMemcpyAsync(dst_base + done, stage, chunk,
                                        cudaMemcpyHostToDevice, g.stream),
                        "cudaMemcpyAsync(weight)") ||
            !check_cuda(cudaStreamSynchronize(g.stream),
                        "cudaStreamSynchronize(upload)")) {
          if (d_quant_stage)
            cudaFree(d_quant_stage);
          cudaFreeHost(stage);
          free_device_resources();
          return 0;
        }
        done += chunk;
      }
    } else {
      size_t row_bf16_bytes = static_cast<size_t>(b.cols) * sizeof(uint16_t);
      size_t max_rows = std::max<size_t>(1, kStageBytes / row_bf16_bytes);
      float *dst_scales = reinterpret_cast<float *>(
          g.slabs[b.scale_slab_idx] + b.scale_offset);
      size_t r0 = 0;
      while (r0 < b.rows) {
        size_t r_cnt = std::min(max_rows, static_cast<size_t>(b.rows) - r0);
        size_t chunk_bytes = r_cnt * row_bf16_bytes;
        memcpy(stage, b.host_ptr + r0 * row_bf16_bytes, chunk_bytes);
        if (!check_cuda(cudaMemcpyAsync(d_quant_stage, stage, chunk_bytes,
                                        cudaMemcpyHostToDevice, g.stream),
                        "cudaMemcpyAsync(fp8_stage)")) {
          cudaFree(d_quant_stage);
          cudaFreeHost(stage);
          free_device_resources();
          return 0;
        }
        k_quantize_bf16_to_fp8_rows<<<static_cast<uint32_t>(r_cnt), 256, 0,
                                      g.stream>>>(
            d_quant_stage, dst_base + r0 * b.cols, dst_scales + r0,
            static_cast<uint32_t>(r_cnt), b.cols);
        if (!check_cuda(cudaPeekAtLastError(), "k_quantize_bf16_to_fp8_rows") ||
            !check_cuda(cudaStreamSynchronize(g.stream),
                        "cudaStreamSynchronize(fp8_quant)")) {
          cudaFree(d_quant_stage);
          cudaFreeHost(stage);
          free_device_resources();
          return 0;
        }
        r0 += r_cnt;
      }
    }
  }
  if (d_quant_stage)
    cudaFree(d_quant_stage);
  cudaFreeHost(stage);

  std::fill_n(g.h_dev_bank, kSlots, DevView{});
  for (size_t id = 0; id < kSlots; ++id) {
    if (!refs[id].valid)
      continue;
    const auto &hv = g.h_bank[id];
    const auto &db = blobs[refs[id].data_blob];
    const uint8_t *d_scale = nullptr;
    uint32_t dev_kind = hv.kind;
    if (refs[id].is_fp8) {
      d_scale = g.slabs[db.scale_slab_idx] + db.scale_offset;
      dev_kind = kKindFp8;
    } else if (hv.kind == kKindMxfp4) {
      const auto &sb = blobs[refs[id].scale_blob];
      d_scale = g.slabs[sb.slab_idx] + sb.offset;
    }
    g.h_dev_bank[id] = {g.slabs[db.slab_idx] + db.offset, d_scale,
                        static_cast<uint32_t>(hv.rows),
                        static_cast<uint32_t>(hv.cols), dev_kind, 0};
  }

  if (host_embeddings) {
    const auto &host = g.h_bank[kTail];
    g.h_dev_bank[kTail] = {reinterpret_cast<uint8_t *>(expert_store.embedding_rows), nullptr,
                          static_cast<uint32_t>(host.rows), kDim, kKindBf16, 0};
  }
  if (!check_cuda(cudaMalloc(&g.d_bank, bank_bytes), "cudaMalloc(d_bank)") ||
      !check_cuda(cudaMemcpyAsync(g.d_bank, g.h_dev_bank, bank_bytes,
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(d_bank)") ||
      !check_cuda(cudaMalloc(&g.d_buf_arena, buf_total_elems * sizeof(float)),
                  "cudaMalloc(d_buf_arena)") ||
      !check_cuda(cudaMemsetAsync(g.d_buf_arena, 0,
                                  buf_total_elems * sizeof(float), g.stream),
                  "cudaMemsetAsync(d_buf_arena)") ||
      !check_cuda(cudaMalloc(&g.d_buf_bf16_arena,
                             buf_bf16_total_elems * sizeof(uint16_t)),
                  "cudaMalloc(d_buf_bf16_arena)") ||
      !check_cuda(cudaMemsetAsync(g.d_buf_bf16_arena, 0,
                                  buf_bf16_total_elems * sizeof(uint16_t),
                                  g.stream),
                  "cudaMemsetAsync(d_buf_bf16_arena)") ||
      !check_cuda(cudaMalloc(&g.d_expert_ids, 10 * sizeof(uint32_t)),
                  "cudaMalloc(d_expert_ids)") ||
      !check_cuda(cudaMalloc(&g.d_expert_mass, 10 * sizeof(float)),
                  "cudaMalloc(d_expert_mass)") ||
      !check_cuda(cudaMalloc(&g.d_moe_h_bf16, 10 * 4096 * sizeof(uint16_t)),
                  "cudaMalloc(d_moe_h_bf16)") ||
      !check_cuda(cudaMalloc(&g.d_moe_tmp, 10 * 768 * sizeof(float)),
                  "cudaMalloc(d_moe_tmp)") ||
      !check_cuda(cudaMalloc(&g.d_top_parts, 513 * sizeof(Pick)),
                  "cudaMalloc(d_top_parts)") ||
      !check_cuda(cudaMallocHost(&g.h_winner, sizeof(Pick)),
                  "cudaMallocHost(h_winner)") ||
      !check_cuda(cudaMalloc(&g.d_vocab_meta, kVocab * sizeof(uint32_t)),
                  "cudaMalloc(d_vocab_meta)") ||
      !check_cuda(cudaMemsetAsync(g.d_vocab_meta, 0, kVocab * sizeof(uint32_t),
                                  g.stream),
                  "cudaMemsetAsync(d_vocab_meta)") ||
      !check_cuda(cudaMalloc(&g.d_mtop_parts, 257 * sizeof(MaskedPick)),
                  "cudaMalloc(d_mtop_parts)") ||
      !check_cuda(cudaMallocHost(&g.h_mwinner, sizeof(MaskedPick)),
                  "cudaMallocHost(h_mwinner)") ||
      !check_cuda(cudaMalloc(&g.d_step_params, sizeof(DevStepParams)),
                  "cudaMalloc(d_step_params)") ||
      !check_cuda(cudaMemsetAsync(g.d_step_params, 0, sizeof(DevStepParams),
                                  g.stream),
                  "cudaMemsetAsync(d_step_params)") ||
      !check_cuda(cudaMalloc(&g.d_batch_tokens, prefill_cap * sizeof(uint32_t)),
                  "cudaMalloc(d_batch_tokens)") ||
      !check_cuda(cudaMalloc(&g.d_pb_persist_arena,
                             persist_elems * sizeof(uint16_t)),
                  "cudaMalloc(d_pb_persist_arena)") ||
      !check_cuda(cudaMalloc(&g.d_pwork_arena, work_arena_bytes),
                  "cudaMalloc(d_pwork_arena)") ||
      (lt_ws_bytes > 0 &&
       (!check_cuda(cudaMalloc(&g.d_lt_ws_main, lt_ws_bytes),
                    "cudaMalloc(d_lt_ws_main)") ||
        !check_cuda(cudaMalloc(&g.d_lt_ws_aux, lt_ws_bytes),
                    "cudaMalloc(d_lt_ws_aux)"))) ||
      !check_cuda(cudaMalloc(&g.d_ix_k_raw, kIxDim * sizeof(float)),
                  "cudaMalloc(d_ix_k_raw)") ||
      !check_cuda(cudaMalloc(&g.d_ix_w, kIxHeads * sizeof(float)),
                  "cudaMalloc(d_ix_w)") ||
      !check_cuda(cudaMalloc(&g.d_ix_qn_bf16, kDim * sizeof(uint16_t)),
                  "cudaMalloc(d_ix_qn_bf16)") ||
      !check_cuda(cudaMalloc(&g.d_ix_q, kIxHeads * kIxDim * sizeof(float)),
                  "cudaMalloc(d_ix_q)") ||
      !check_cuda(cudaMalloc(&g.d_ix_scores, context_size * sizeof(float)),
                  "cudaMalloc(d_ix_scores)") ||
      !check_cuda(cudaMalloc(&g.d_topk_idx, kDsaTopK * sizeof(uint32_t)),
                  "cudaMalloc(d_topk_idx)") ||
      !check_cuda(cudaMalloc(&g.d_attn_split_out,
                             16ULL * kAttnSplits * 256ULL * sizeof(float)),
                  "cudaMalloc(d_attn_split_out)") ||
      !check_cuda(cudaMalloc(&g.d_attn_split_ml,
                             16ULL * kAttnSplits * sizeof(float2)),
                  "cudaMalloc(d_attn_split_ml)") ||
      (fp8_deq_main_bytes > 0 &&
       !check_cuda(cudaMalloc(&g.d_fp8_deq_main, fp8_deq_main_bytes),
                   "cudaMalloc(d_fp8_deq_main)")) ||
      (fp8_deq_aux_bytes > 0 &&
       !check_cuda(cudaMalloc(&g.d_fp8_deq_aux, fp8_deq_aux_bytes),
                   "cudaMalloc(d_fp8_deq_aux)")) ||
      !check_cuda(cudaMalloc(&g.d_rec_state, rec_state_bytes),
                  "cudaMalloc(d_rec_state)") ||
      !check_cuda(cudaMemsetAsync(g.d_rec_state, 0, rec_state_bytes, g.stream),
                  "cudaMemsetAsync(d_rec_state)") ||
      !check_cuda(cudaMalloc(&g.d_kv_cache, kv_cache_bytes),
                  "cudaMalloc(d_kv_cache)") ||
      !check_cuda(cudaMemsetAsync(g.d_kv_cache, 0, kv_cache_bytes, g.stream),
                  "cudaMemsetAsync(d_kv_cache)") ||
      !check_cuda(cudaMalloc(&g.d_ix_cache, ix_cache_bytes),
                  "cudaMalloc(d_ix_cache)") ||
      !check_cuda(cudaMemsetAsync(g.d_ix_cache, 0, ix_cache_bytes, g.stream),
                  "cudaMemsetAsync(d_ix_cache)") ||
      (has_mtp &&
       (!check_cuda(cudaMalloc(&g.d_mtp_kv_cache, mtp_kv_bytes),
                    "cudaMalloc(d_mtp_kv_cache)") ||
        !check_cuda(cudaMemsetAsync(g.d_mtp_kv_cache, 0, mtp_kv_bytes, g.stream),
                    "cudaMemsetAsync(d_mtp_kv_cache)") ||
        !check_cuda(cudaMalloc(&g.d_mtp_ix_cache, mtp_ix_bytes),
                    "cudaMalloc(d_mtp_ix_cache)") ||
        !check_cuda(cudaMemsetAsync(g.d_mtp_ix_cache, 0, mtp_ix_bytes, g.stream),
                    "cudaMemsetAsync(d_mtp_ix_cache)") ||
        !check_cuda(cudaMalloc(&g.d_mtp_h_last, mtp_h_last_bytes),
                    "cudaMalloc(d_mtp_h_last)") ||
        !check_cuda(cudaMemsetAsync(g.d_mtp_h_last, 0, mtp_h_last_bytes, g.stream),
                    "cudaMemsetAsync(d_mtp_h_last)") ||
        !check_cuda(cudaMalloc(&g.d_verify_arena, verify_arena_bytes),
                    "cudaMalloc(d_verify_arena)") ||
        !check_cuda(cudaMemsetAsync(g.d_verify_arena, 0, verify_arena_bytes, g.stream),
                    "cudaMemsetAsync(d_verify_arena)") ||
        !check_cuda(cudaMallocHost(&g.h_mtp_draft_ids,
                                   kMaxMtpDepth * sizeof(uint32_t)),
                    "cudaMallocHost(h_mtp_draft_ids)") ||
        !check_cuda(cudaMallocHost(&g.h_v_mwinner,
                                   kVerifyMax * sizeof(MaskedPick)),
                    "cudaMallocHost(h_v_mwinner)"))) ||
      !check_cuda(cudaStreamSynchronize(g.stream), "cudaStreamSynchronize")) {
    free_device_resources();
    return 0;
  }

  size_t off = 0, boff = 0;
  for (size_t i = 0; i < kNumBufs; ++i) {
    g.d_bufs[i] = g.d_buf_arena + off;
    off += align_up(kBufElems[i], 64);
    if (i < kBufLogits) {
      g.d_buf_bf16[i] = g.d_buf_bf16_arena + boff;
      boff += align_up(kBufElems[i], 64);
    } else {
      g.d_buf_bf16[i] = nullptr;
    }
  }

  // Persistent BF16 prefill buffers
  size_t poff = 0;
  g.d_pb_x = g.d_pb_persist_arena + poff;
  poff += align_up(prefill_cap * 9216, 128);
  g.d_pb_y = g.d_pb_persist_arena + poff;
  poff += align_up(prefill_cap * kDim, 128);
  g.d_pb_shortcut = g.d_pb_persist_arena + poff;
  poff += align_up(prefill_cap * kDim, 128);
  g.d_pb_update = g.d_pb_persist_arena + poff;
  poff += align_up(prefill_cap * kDim, 128);
  g.d_pb_routed = g.d_pb_persist_arena + poff;

  // Phase-aliased work arena sub-overlays (recurrent, attention+DSA, MoE+FFN)
  auto place = [&](size_t &cur, size_t nbytes) -> void * {
    void *p = g.d_pwork_arena + cur;
    cur = align_up(cur + nbytes, kAlign);
    return p;
  };
  {
    size_t cur = 0;
    g.d_prec_in_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * kRecInCols * sizeof(uint16_t)));
    g.d_pconv_dq =
        reinterpret_cast<float *>(place(cur, 24 * prefill_cap * 128 * sizeof(float)));
    g.d_pconv_dk = reinterpret_cast<float *>(
        place(cur, 24 * prefill_cap * 3 * 128 * sizeof(float)));
    g.d_pconv_dv = reinterpret_cast<float *>(
        place(cur, 24 * prefill_cap * 3 * 64 * sizeof(float)));
    g.d_pdelta_db =
        reinterpret_cast<float4 *>(place(cur, 24 * prefill_cap * sizeof(float4)));
    g.d_pattny_rec_f32 =
        reinterpret_cast<float *>(place(cur, prefill_cap * 1536 * sizeof(float)));
    g.d_pattny_rec_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * 1536 * sizeof(uint16_t)));
  }
  {
    size_t cur = 0;
    g.d_pattn_qkv_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * kAttnInCols * sizeof(uint16_t)));
    g.d_pattny_attn_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * 4096 * sizeof(uint16_t)));
    g.d_pix_k_raw = reinterpret_cast<float *>(
        place(cur, prefill_cap * kIxDim * sizeof(float)));
    g.d_pix_qn_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * kDim * sizeof(uint16_t)));
    g.d_pix_q_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * kIxHeads * kIxDim * sizeof(uint16_t)));
    g.d_pix_w = reinterpret_cast<float *>(
        place(cur, prefill_cap * kIxHeads * sizeof(float)));
    g.d_ptopk_idx = reinterpret_cast<uint32_t *>(
        place(cur, prefill_cap * kDsaTopK * sizeof(uint32_t)));
    g.d_pix_scores = reinterpret_cast<float *>(
        place(cur, ix_chunk_cap * context_size * sizeof(float)));
  }
  {
    size_t cur = 0;
    size_t max_pairs = prefill_cap * 10;
    g.d_pffnh_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * 12288 * sizeof(uint16_t)));
    g.d_prouter_z =
        reinterpret_cast<float *>(place(cur, prefill_cap * 512 * sizeof(float)));
    g.d_plow_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * 768 * sizeof(uint16_t)));
    g.d_paccum_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, prefill_cap * 768 * sizeof(uint16_t)));
    g.d_pexpert_ids =
        reinterpret_cast<uint32_t *>(place(cur, max_pairs * sizeof(uint32_t)));
    g.d_pexpert_mass =
        reinterpret_cast<float *>(place(cur, max_pairs * sizeof(float)));
    g.d_pmoe_h_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, max_pairs * 4096 * sizeof(uint16_t)));
    g.d_pmoe_tmp_bf16 = reinterpret_cast<uint16_t *>(
        place(cur, max_pairs * 768 * sizeof(uint16_t)));
    g.d_sorted_tok =
        reinterpret_cast<uint32_t *>(place(cur, max_pairs * sizeof(uint32_t)));
    g.d_sorted_pair =
        reinterpret_cast<uint32_t *>(place(cur, max_pairs * sizeof(uint32_t)));
    g.d_tiles =
        reinterpret_cast<WorkTile *>(place(cur, max_tiles * sizeof(WorkTile)));
    g.d_num_tiles = reinterpret_cast<uint32_t *>(place(cur, sizeof(uint32_t)));
  }

  if (has_mtp) {
    size_t vcur = 0;
    auto vplace = [&](size_t nb) -> void * {
      void *p = g.d_verify_arena + vcur;
      vcur = align_up(vcur + nb, kAlign);
      return p;
    };
    g.d_mtp_cat_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 2 * kDim * sizeof(uint16_t)));
    g.d_mtp_res_f32 = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_mtp_res_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_mtp_h_ping = reinterpret_cast<uint16_t *>(vplace(kDim * sizeof(uint16_t)));
    g.d_mtp_h_pong = reinterpret_cast<uint16_t *>(vplace(kDim * sizeof(uint16_t)));
    g.d_mtp_sync_h = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_mtp_draft_ids = reinterpret_cast<uint32_t *>(vplace(kMaxMtpDepth * sizeof(uint32_t)));
    g.d_mtp_params = reinterpret_cast<DevMtpParams *>(vplace(sizeof(DevMtpParams)));
    g.d_verify_params = reinterpret_cast<DevVerifyParams *>(vplace(sizeof(DevVerifyParams)));
    g.d_v_x = reinterpret_cast<float *>(vplace(kVerifyMax * 9216 * sizeof(float)));
    g.d_v_y = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_v_y_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_v_update = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_v_shortcut = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_v_shortcut_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_v_routed = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_v_q = reinterpret_cast<float *>(vplace(kVerifyMax * 4096 * sizeof(float)));
    g.d_v_k = reinterpret_cast<float *>(vplace(kVerifyMax * 9216 * sizeof(float)));
    g.d_v_v = reinterpret_cast<float *>(vplace(kVerifyMax * 4608 * sizeof(float)));
    g.d_v_attny = reinterpret_cast<float *>(vplace(kVerifyMax * 4096 * sizeof(float)));
    g.d_v_attny_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 4096 * sizeof(uint16_t)));
    g.d_v_beta = reinterpret_cast<float *>(vplace(kVerifyMax * 72 * sizeof(float)));
    g.d_v_decay = reinterpret_cast<float *>(vplace(kVerifyMax * 24 * sizeof(float)));
    g.d_v_gate = reinterpret_cast<float *>(vplace(kVerifyMax * 1536 * sizeof(float)));
    g.d_v_ffnh = reinterpret_cast<float *>(vplace(kVerifyMax * 12288 * sizeof(float)));
    g.d_v_ffnh_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 12288 * sizeof(uint16_t)));
    g.d_v_router_z = reinterpret_cast<float *>(vplace(kVerifyMax * 512 * sizeof(float)));
    g.d_v_low = reinterpret_cast<float *>(vplace(kVerifyMax * 768 * sizeof(float)));
    g.d_v_low_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 768 * sizeof(uint16_t)));
    g.d_v_accum = reinterpret_cast<float *>(vplace(kVerifyMax * 768 * sizeof(float)));
    g.d_v_accum_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 768 * sizeof(uint16_t)));
    g.d_v_hidden = reinterpret_cast<float *>(vplace(kVerifyMax * kDim * sizeof(float)));
    g.d_v_hidden_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_v_ix_k_raw = reinterpret_cast<float *>(vplace(kVerifyMax * kIxDim * sizeof(float)));
    g.d_v_ix_w = reinterpret_cast<float *>(vplace(kVerifyMax * kIxHeads * sizeof(float)));
    g.d_v_ix_qn_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * kDim * sizeof(uint16_t)));
    g.d_v_ix_q = reinterpret_cast<float *>(vplace(kVerifyMax * kIxHeads * kIxDim * sizeof(float)));
    g.d_v_ix_scores = reinterpret_cast<float *>(vplace(kVerifyMax * context_size * sizeof(float)));
    g.d_v_topk_idx = reinterpret_cast<uint32_t *>(vplace(kVerifyMax * kDsaTopK * sizeof(uint32_t)));
    g.d_v_attn_split_out = reinterpret_cast<float *>(vplace(kVerifyMax * 16ULL * kAttnSplits * 256ULL * sizeof(float)));
    g.d_v_attn_split_ml = reinterpret_cast<float2 *>(vplace(kVerifyMax * 16ULL * kAttnSplits * sizeof(float2)));
    g.d_v_expert_ids = reinterpret_cast<uint32_t *>(vplace(kVerifyMax * 10 * sizeof(uint32_t)));
    g.d_v_expert_mass = reinterpret_cast<float *>(vplace(kVerifyMax * 10 * sizeof(float)));
    g.d_v_moe_h_bf16 = reinterpret_cast<uint16_t *>(vplace(kVerifyMax * 10 * 4096 * sizeof(uint16_t)));
    g.d_v_moe_tmp = reinterpret_cast<float *>(vplace(kVerifyMax * 10 * 768 * sizeof(float)));
    g.d_v_unique_experts = reinterpret_cast<UniqueExpert *>(vplace(kVerifyMax * 10 * sizeof(UniqueExpert)));
    g.d_v_num_unique = reinterpret_cast<uint32_t *>(vplace(sizeof(uint32_t)));
    g.d_v_mtop_parts = reinterpret_cast<MaskedPick *>(vplace(kVerifyMax * 1024 * sizeof(MaskedPick)));
    g.d_v_mtop_out = reinterpret_cast<MaskedPick *>(vplace(kVerifyMax * sizeof(MaskedPick)));
    g.d_v_rec_k = reinterpret_cast<float *>(vplace(kRecLayers * kVerifyMax * 9216 * sizeof(float)));
    g.d_v_rec_v = reinterpret_cast<float *>(vplace(kRecLayers * kVerifyMax * 4608 * sizeof(float)));
    g.d_v_rec_beta = reinterpret_cast<float *>(vplace(kRecLayers * kVerifyMax * 72 * sizeof(float)));
    g.d_v_rec_decay = reinterpret_cast<float *>(vplace(kRecLayers * kVerifyMax * 24 * sizeof(float)));
    g.d_v_conv_raw = reinterpret_cast<uint16_t *>(vplace(kRecLayers * kVerifyMax * 16896 * sizeof(uint16_t)));
    g.verify_arena_bytes = verify_arena_bytes;
  }

  // Delay pinning the host cache until after dense upload. This keeps the
  // staging and quantization passes from competing with it for file cache.
  if (!expert_store.alloc_host()) {
    free_device_resources();
    return 0;
  }
  g.mtp_weights_loaded = has_mtp;
  g.mtp_depth_active = has_mtp ? g.mtp_depth_requested : 0;
  g.mtp_pos = 0;

  g.context_size = context_size;
  g.state_elems = state_elems;
  g.prefill_cap = prefill_cap;
  g.ix_chunk_cap = ix_chunk_cap;
  g.max_tiles_cap = max_tiles;
  g.pwork_arena_bytes = work_arena_bytes;
  g.lt_ws_bytes = lt_ws_bytes;
  g.fp8_deq_main_bytes = fp8_deq_main_bytes;
  g.fp8_deq_aux_bytes = fp8_deq_aux_bytes;
  g.dense_fp8_active = any_fp8;
  g.vram_weights_bytes = weights_bytes;
  g.vram_state_bytes = state_bytes;
  g.vram_scratch_bytes = scratch_bytes;
  g.unique_buffers = blobs.size();
  g.uploaded = true;
  g.error_sticky = false;

  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
    g.free_after_bytes = free_b;
  return 1;
}

extern "C" int ink_gpu_stats(uint64_t *out, size_t n) {
  if (!out || n < 9)
    return 0;
  size_t cur_free = 0, cur_total = 0;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    g.free_after_bytes = cur_free;
    g.total_vram_bytes = cur_total;
  }
  out[0] = g.vram_weights_bytes;
  out[1] = g.vram_state_bytes;
  out[2] = g.vram_scratch_bytes;
  out[3] = g.vram_snapshots_bytes;
  out[4] = g.free_before_bytes;
  out[5] = g.free_after_bytes;
  out[6] = g.total_vram_bytes;
  out[7] = g.unique_buffers;
  out[8] = g.bound_slots;
  return 1;
}

// ---------------- State & GPU snapshot management ----------------

extern "C" int ink_gpu_state_clear() {
  if (!g.uploaded || g.error_sticky)
    return 0;
  size_t rec_bytes = kKvBase * sizeof(float);
  size_t kv_bytes = kKvLayers * g.context_size * kv_words * sizeof(uint16_t);
  size_t ix_bytes = kKvLayers * g.context_size * kIxDim * sizeof(uint16_t);
  if (!check_cuda(cudaMemsetAsync(g.d_rec_state, 0, rec_bytes, g.stream),
                  "cudaMemsetAsync(rec_clear)") ||
      !check_cuda(cudaMemsetAsync(g.d_kv_cache, 0, kv_bytes, g.stream),
                  "cudaMemsetAsync(kv_clear)") ||
      !check_cuda(cudaMemsetAsync(g.d_ix_cache, 0, ix_bytes, g.stream),
                  "cudaMemsetAsync(ix_clear)") ||
      (g.mtp_weights_loaded &&
       (!check_cuda(cudaMemsetAsync(g.d_mtp_kv_cache, 0,
                                    g.context_size * kv_words * sizeof(uint16_t),
                                    g.stream),
                    "cudaMemsetAsync(mtp_kv_clear)") ||
        !check_cuda(cudaMemsetAsync(g.d_mtp_ix_cache, 0,
                                    g.context_size * kIxDim * sizeof(uint16_t),
                                    g.stream),
                    "cudaMemsetAsync(mtp_ix_clear)") ||
        !check_cuda(cudaMemsetAsync(g.d_mtp_h_last, 0, kDim * sizeof(uint16_t),
                                    g.stream),
                    "cudaMemsetAsync(mtp_h_last_clear)"))) ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(state_clear)"))
    return 0;
  g.mtp_pos = 0;
  return 1;
}

extern "C" uint64_t ink_gpu_snapshot_create_len(uint64_t prefix_len) {
  if (!g.uploaded || g.error_sticky || prefix_len == 0 ||
      prefix_len > g.context_size)
    return 0;
  size_t plen = static_cast<size_t>(prefix_len);
  size_t rec_bytes = kKvBase * sizeof(float);
  size_t kv_bytes = kKvLayers * plen * kv_words * sizeof(uint16_t);
  size_t ix_bytes = kKvLayers * plen * kIxDim * sizeof(uint16_t);
  bool save_mtp = g.mtp_weights_loaded;
  size_t mtp_rows = (save_mtp && plen > 0) ? (plen - 1) : 0;
  size_t mtp_kv_bytes = mtp_rows * kv_words * sizeof(uint16_t);
  size_t mtp_ix_bytes = mtp_rows * kIxDim * sizeof(uint16_t);
  size_t mtp_hl_bytes = save_mtp ? (kDim * sizeof(uint16_t)) : 0;
  size_t off_kv = align_up(rec_bytes, kAlign);
  size_t off_ix = align_up(off_kv + kv_bytes, kAlign);
  size_t off_mtp_kv = align_up(off_ix + ix_bytes, kAlign);
  size_t off_mtp_ix = align_up(off_mtp_kv + mtp_kv_bytes, kAlign);
  size_t off_mtp_hl = align_up(off_mtp_ix + mtp_ix_bytes, kAlign);
  size_t total_bytes =
      save_mtp ? align_up(off_mtp_hl + mtp_hl_bytes, kAlign) : off_mtp_kv;

  size_t free_b = 0, total_b = 0;
  if (!check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo(snap)") ||
      free_b < total_bytes + 256ULL * 1024 * 1024)
    return 0;

  uint8_t *base = nullptr;
  if (!check_cuda(cudaMalloc(&base, total_bytes), "cudaMalloc(snapshot)"))
    return 0;

  GpuSnap sp;
  sp.base = base;
  sp.d_rec = reinterpret_cast<float *>(base);
  sp.d_kv = reinterpret_cast<uint16_t *>(base + off_kv);
  sp.d_ix = reinterpret_cast<uint16_t *>(base + off_ix);
  sp.has_mtp = save_mtp;
  if (save_mtp) {
    sp.d_mtp_kv = reinterpret_cast<uint16_t *>(base + off_mtp_kv);
    sp.d_mtp_ix = reinterpret_cast<uint16_t *>(base + off_mtp_ix);
    sp.d_mtp_h_last = reinterpret_cast<uint16_t *>(base + off_mtp_hl);
  }
  sp.prefix_len = plen;
  sp.total_bytes = total_bytes;

  size_t kv_row_copy = plen * kv_words * sizeof(uint16_t);
  size_t kv_row_full = g.context_size * kv_words * sizeof(uint16_t);
  size_t ix_row_copy = plen * kIxDim * sizeof(uint16_t);
  size_t ix_row_full = g.context_size * kIxDim * sizeof(uint16_t);

  if (!check_cuda(cudaMemcpyAsync(sp.d_rec, g.d_rec_state, rec_bytes,
                                  cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpyAsync(snap_rec)") ||
      !check_cuda(cudaMemcpy2DAsync(sp.d_kv, kv_row_copy, g.d_kv_cache,
                                    kv_row_full, kv_row_copy, kKvLayers,
                                    cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpy2DAsync(snap_kv)") ||
      !check_cuda(cudaMemcpy2DAsync(sp.d_ix, ix_row_copy, g.d_ix_cache,
                                    ix_row_full, ix_row_copy, kKvLayers,
                                    cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpy2DAsync(snap_ix)") ||
      (save_mtp && mtp_rows > 0 &&
       (!check_cuda(cudaMemcpyAsync(sp.d_mtp_kv, g.d_mtp_kv_cache, mtp_kv_bytes,
                                    cudaMemcpyDeviceToDevice, g.stream),
                    "cudaMemcpyAsync(snap_mtp_kv)") ||
        !check_cuda(cudaMemcpyAsync(sp.d_mtp_ix, g.d_mtp_ix_cache, mtp_ix_bytes,
                                    cudaMemcpyDeviceToDevice, g.stream),
                    "cudaMemcpyAsync(snap_mtp_ix)"))) ||
      (save_mtp &&
       !check_cuda(cudaMemcpyAsync(sp.d_mtp_h_last, g.d_mtp_h_last,
                                   mtp_hl_bytes, cudaMemcpyDeviceToDevice,
                                   g.stream),
                   "cudaMemcpyAsync(snap_mtp_hl)")) ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(snapshot_create)")) {
    cudaFree(base);
    return 0;
  }
  uint64_t sid = g.next_snap_id++;
  g.snapshots.emplace(sid, sp);
  g.vram_snapshots_bytes += total_bytes;
  return sid;
}

extern "C" uint64_t ink_gpu_snapshot_create() {
  return ink_gpu_snapshot_create_len(g.context_size);
}

extern "C" uint64_t ink_gpu_snapshot_bytes(uint64_t snap_id) {
  auto it = g.snapshots.find(snap_id);
  if (it == g.snapshots.end())
    return 0;
  return static_cast<uint64_t>(it->second.total_bytes);
}

extern "C" int ink_gpu_snapshot_restore(uint64_t snap_id) {
  if (!g.uploaded || g.error_sticky)
    return 0;
  auto it = g.snapshots.find(snap_id);
  if (it == g.snapshots.end())
    return 0;
  const GpuSnap &sp = it->second;
  size_t rec_bytes = kKvBase * sizeof(float);
  size_t kv_row_copy = sp.prefix_len * kv_words * sizeof(uint16_t);
  size_t kv_row_full = g.context_size * kv_words * sizeof(uint16_t);
  size_t ix_row_copy = sp.prefix_len * kIxDim * sizeof(uint16_t);
  size_t ix_row_full = g.context_size * kIxDim * sizeof(uint16_t);

  if (!check_cuda(cudaMemcpyAsync(g.d_rec_state, sp.d_rec, rec_bytes,
                                  cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpyAsync(restore_rec)") ||
      !check_cuda(cudaMemcpy2DAsync(g.d_kv_cache, kv_row_full, sp.d_kv,
                                    kv_row_copy, kv_row_copy, kKvLayers,
                                    cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpy2DAsync(restore_kv)") ||
      !check_cuda(cudaMemcpy2DAsync(g.d_ix_cache, ix_row_full, sp.d_ix,
                                    ix_row_copy, ix_row_copy, kKvLayers,
                                    cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpy2DAsync(restore_ix)"))
    return 0;

  if (sp.prefix_len < g.context_size) {
    size_t kv_tail = (g.context_size - sp.prefix_len) * kv_words * sizeof(uint16_t);
    size_t ix_tail =
        (g.context_size - sp.prefix_len) * kIxDim * sizeof(uint16_t);
    if (!check_cuda(cudaMemset2DAsync(g.d_kv_cache + sp.prefix_len * kv_words,
                                      kv_row_full, 0, kv_tail, kKvLayers,
                                      g.stream),
                    "cudaMemset2DAsync(restore_kv_tail)") ||
        !check_cuda(cudaMemset2DAsync(g.d_ix_cache + sp.prefix_len * kIxDim,
                                      ix_row_full, 0, ix_tail, kKvLayers,
                                      g.stream),
                    "cudaMemset2DAsync(restore_ix_tail)"))
      return 0;
  }
  if (sp.has_mtp && g.mtp_weights_loaded) {
    size_t mtp_rows = (sp.prefix_len > 0) ? (sp.prefix_len - 1) : 0;
    size_t mtp_kv_copy = mtp_rows * kv_words * sizeof(uint16_t);
    size_t mtp_ix_copy = mtp_rows * kIxDim * sizeof(uint16_t);
    if ((mtp_rows > 0 &&
         (!check_cuda(cudaMemcpyAsync(g.d_mtp_kv_cache, sp.d_mtp_kv,
                                      mtp_kv_copy, cudaMemcpyDeviceToDevice,
                                      g.stream),
                      "cudaMemcpyAsync(restore_mtp_kv)") ||
          !check_cuda(cudaMemcpyAsync(g.d_mtp_ix_cache, sp.d_mtp_ix,
                                      mtp_ix_copy, cudaMemcpyDeviceToDevice,
                                      g.stream),
                      "cudaMemcpyAsync(restore_mtp_ix)"))) ||
        !check_cuda(cudaMemcpyAsync(g.d_mtp_h_last, sp.d_mtp_h_last,
                                    kDim * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, g.stream),
                    "cudaMemcpyAsync(restore_mtp_hl)"))
      return 0;
    if (mtp_rows < g.context_size) {
      if (!check_cuda(cudaMemsetAsync(
                          g.d_mtp_kv_cache + mtp_rows * kv_words, 0,
                          (g.context_size - mtp_rows) * kv_words * sizeof(uint16_t),
                          g.stream),
                      "cudaMemsetAsync(restore_mtp_kv_tail)") ||
          !check_cuda(cudaMemsetAsync(
                          g.d_mtp_ix_cache + mtp_rows * kIxDim, 0,
                          (g.context_size - mtp_rows) * kIxDim * sizeof(uint16_t),
                          g.stream),
                      "cudaMemsetAsync(restore_mtp_ix_tail)"))
        return 0;
    }
    g.mtp_pos = static_cast<uint32_t>(mtp_rows);
  }
  if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(snapshot_restore)"))
    return 0;
  return 1;
}

extern "C" int ink_gpu_snapshot_free(uint64_t snap_id) {
  auto it = g.snapshots.find(snap_id);
  if (it == g.snapshots.end())
    return 0;
  if (g.stream)
    cudaStreamSynchronize(g.stream);
  size_t bytes = it->second.total_bytes;
  cudaFree(it->second.base);
  g.snapshots.erase(it);
  if (g.vram_snapshots_bytes >= bytes)
    g.vram_snapshots_bytes -= bytes;
  return 1;
}

static inline float host_bf16_to_f32(uint16_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline uint16_t host_f32_to_bf16(float x) {
  uint32_t b;
  memcpy(&b, &x, sizeof(b));
  if ((b & 0x7fffffffu) > 0x7f800000u)
    return 0x7fc0u;
  return static_cast<uint16_t>((b + 32767u + ((b >> 16) & 1u)) >> 16);
}

static float host_kv_read(const uint16_t *buf, size_t i) {
  if (kv_words==512) return host_bf16_to_f32(buf[i]);
  const auto *row=buf+(i/512)*kv_words;
  unsigned c=i%512, bits=kv_words==144 ? 4 : 8, pack=16/bits;
  int mask=1<<(bits-1);
  int code=(row[c/pack]>>((c%pack)*bits)) & (2*mask-1);
  float v=((code^mask)-mask)*host_bf16_to_f32(row[kv_words-16+c/32]);
  return host_bf16_to_f32(host_f32_to_bf16(v));
}
static void host_kv_write(uint16_t *row, const float *src) {
  if (kv_words==512) {
    for (int i=0;i<512;++i) row[i]=host_f32_to_bf16(src[i]);
    return;
  }
  int bits=kv_words==144 ? 4 : 8, pack=16/bits, limit=(1<<(bits-1))-1;
  for (int j=0;j<512;j+=32) {
    float x[32], peak=0;
    for (int i=0;i<32;++i) {
      x[i]=host_bf16_to_f32(host_f32_to_bf16(src[j+i]));
      peak=std::max(peak,fabsf(x[i]));
    }
    uint16_t scale=host_f32_to_bf16(peak/limit);
    row[kv_words-16+j/32]=scale;
    float step=host_bf16_to_f32(scale);
    for(int i=0;i<32;++i) {
      int q=step>0 && std::isfinite(x[i]) ? std::clamp(int(nearbyintf(x[i]/step)),-limit,limit):0;
      row[(j+i)/pack]|=uint16_t((q&((1<<bits)-1))<<((i%pack)*bits));
    }
  }
}

static int export_state_raw(const float *d_rec, const uint16_t *d_kv,
                            size_t kv_len, float *host_out, size_t n) {
  if (!g.uploaded || g.error_sticky || !host_out || n != g.state_elems)
    return 0;
  std::vector<float> raw_rec(kKvBase);
  std::vector<uint16_t> raw_kv(kKvLayers * kv_len * kv_words);
  if (!check_cuda(cudaMemcpyAsync(raw_rec.data(), d_rec,
                                  kKvBase * sizeof(float),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(rec_export)") ||
      !check_cuda(cudaMemcpyAsync(raw_kv.data(), d_kv,
                                  raw_kv.size() * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(kv_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(state_export)"))
    return 0;

  for (size_t r = 0; r < kRecLayers; ++r) {
    const float *src_blk = raw_rec.data() + r * kStride;
    float *dst_blk = host_out + r * kStride;
    memcpy(dst_blk, src_blk, kHistory * sizeof(float));
    const float *src_m = src_blk + kHistory;
    float *dst_m = dst_blk + kHistory;
    for (size_t h = 0; h < 24; ++h) {
      const float *sh = src_m + h * 64 * 128;
      float *dh = dst_m + h * 128 * 64;
      for (size_t v = 0; v < 64; ++v) {
        const float *row = sh + v * 128;
        for (size_t k = 0; k < 128; ++k)
          dh[k * 64 + v] = row[k];
      }
    }
  }
  for (size_t l = 0; l < kKvLayers; ++l) {
    const uint16_t *src_l = raw_kv.data() + l * kv_len * kv_words;
    float *dst_l = host_out + kKvBase + l * g.context_size * 512;
    size_t active = kv_len * 512;
    for (size_t i = 0; i < active; ++i)
      dst_l[i] = host_kv_read(src_l,i);
    if (kv_len < g.context_size) {
      memset(dst_l + active, 0,
             (g.context_size - kv_len) * 512 * sizeof(float));
    }
  }
  return 1;
}

extern "C" int ink_gpu_state_export(float *host_out, size_t n) {
  return export_state_raw(g.d_rec_state, g.d_kv_cache, g.context_size, host_out,
                          n);
}

extern "C" int ink_gpu_ix_export(float *host_out, size_t n) {
  size_t expected = kKvLayers * g.context_size * kIxDim;
  if (!g.uploaded || g.error_sticky || !host_out || n != expected)
    return 0;
  std::vector<uint16_t> raw(expected);
  if (!check_cuda(cudaMemcpyAsync(raw.data(), g.d_ix_cache,
                                  expected * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(ix_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(ix_export)"))
    return 0;
  for (size_t i = 0; i < expected; ++i)
    host_out[i] = host_bf16_to_f32(raw[i]);
  return 1;
}

extern "C" int ink_gpu_snapshot_export(uint64_t snap_id, float *host_out,
                                       size_t n) {
  auto it = g.snapshots.find(snap_id);
  if (it == g.snapshots.end())
    return 0;
  const GpuSnap &sp = it->second;
  return export_state_raw(sp.d_rec, sp.d_kv, sp.prefix_len, host_out, n);
}

extern "C" int ink_gpu_state_import(const float *host_in, size_t n) {
  if (!g.uploaded || g.error_sticky || !host_in || n != g.state_elems)
    return 0;
  std::vector<float> raw_rec(kKvBase);
  for (size_t r = 0; r < kRecLayers; ++r) {
    const float *src_blk = host_in + r * kStride;
    float *dst_blk = raw_rec.data() + r * kStride;
    memcpy(dst_blk, src_blk, kHistory * sizeof(float));
    const float *src_m = src_blk + kHistory;
    float *dst_m = dst_blk + kHistory;
    for (size_t h = 0; h < 24; ++h) {
      const float *sh = src_m + h * 128 * 64;
      float *dh = dst_m + h * 64 * 128;
      for (size_t k = 0; k < 128; ++k) {
        const float *row = sh + k * 64;
        for (size_t v = 0; v < 64; ++v)
          dh[v * 128 + k] = row[v];
      }
    }
  }
  size_t kv_elems = kKvLayers * g.context_size * kv_words;
  std::vector<uint16_t> raw_kv(kv_elems);
  const float *kv_in = host_in + kKvBase;
  for (size_t i=0;i<kKvLayers*g.context_size;++i)
    host_kv_write(raw_kv.data()+i*kv_words,kv_in+i*512);
  if (!check_cuda(cudaMemcpyAsync(g.d_rec_state, raw_rec.data(),
                                  kKvBase * sizeof(float),
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(rec_import)") ||
      !check_cuda(cudaMemcpyAsync(g.d_kv_cache, raw_kv.data(),
                                  kv_elems * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(kv_import)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(state_import)"))
    return 0;
  return 1;
}

extern "C" int ink_gpu_hidden_export(float *host_out, size_t n) {
  if (!g.uploaded || g.error_sticky || !host_out || n != kDim)
    return 0;
  return check_cuda(cudaMemcpyAsync(host_out, g.d_bufs[kBufHidden],
                                    n * sizeof(float), cudaMemcpyDeviceToHost,
                                    g.stream),
                    "cudaMemcpyAsync(hidden_export)") &&
         check_cuda(cudaStreamSynchronize(g.stream), "sync(hidden_export)");
}

extern "C" int ink_gpu_logits_export(float *host_out, size_t n) {
  if (!g.uploaded || g.error_sticky || !host_out || n != kVocab)
    return 0;
  return check_cuda(cudaMemcpyAsync(host_out, g.d_bufs[kBufLogits],
                                    n * sizeof(float), cudaMemcpyDeviceToHost,
                                    g.stream),
                    "cudaMemcpyAsync(logits_export)") &&
         check_cuda(cudaStreamSynchronize(g.stream), "sync(logits_export)");
}

extern "C" int ink_gpu_buf_write(uint64_t buf_id, const float *host_in,
                                 size_t n) {
  if (!g.uploaded || g.error_sticky || buf_id >= kNumBufs || !host_in ||
      n > kBufElems[buf_id])
    return 0;
  if (!check_cuda(cudaMemcpyAsync(g.d_bufs[buf_id], host_in, n * sizeof(float),
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(buf_write)"))
    return 0;
  if (g.d_buf_bf16[buf_id]) {
    uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    k_quant_bf16<<<blocks, 256, 0, g.stream>>>(
        g.d_bufs[buf_id], g.d_buf_bf16[buf_id], static_cast<uint32_t>(n));
  }
  return check_cuda(cudaStreamSynchronize(g.stream), "sync(buf_write)");
}

extern "C" int ink_gpu_buf_read(uint64_t buf_id, float *host_out, size_t n) {
  if (!g.uploaded || g.error_sticky || buf_id >= kNumBufs || !host_out ||
      n > kBufElems[buf_id])
    return 0;
  return check_cuda(cudaMemcpyAsync(host_out, g.d_bufs[buf_id],
                                    n * sizeof(float), cudaMemcpyDeviceToHost,
                                    g.stream),
                    "cudaMemcpyAsync(buf_read)") &&
         check_cuda(cudaStreamSynchronize(g.stream), "sync(buf_read)");
}

extern "C" int ink_gpu_test_mxfp4_lut(uint16_t *host_out, size_t n) {
  if (!host_out || n != 4096)
    return 0;
  uint16_t *d_out = nullptr;
  if (cudaMalloc(&d_out, 4096 * sizeof(uint16_t)) != cudaSuccess)
    return 0;
  k_mxfp4_lut_test<<<16, 256>>>(d_out);
  bool ok = (cudaGetLastError() == cudaSuccess) &&
            (cudaMemcpy(host_out, d_out, 4096 * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost) == cudaSuccess);
  cudaFree(d_out);
  return ok ? 1 : 0;
}

extern "C" int ink_gpu_test_fp8_lut(float *host_out, size_t n) {
  if (!host_out || n != 256)
    return 0;
  float *d_out = nullptr;
  if (cudaMalloc(&d_out, 256 * sizeof(float)) != cudaSuccess)
    return 0;
  k_fp8_lut_test<<<1, 256>>>(d_out);
  bool ok = (cudaGetLastError() == cudaSuccess) &&
            (cudaMemcpy(host_out, d_out, 256 * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess);
  cudaFree(d_out);
  return ok ? 1 : 0;
}

extern "C" int ink_gpu_test_route_read(uint32_t *ids_out, float *mass_out) {
  if (!g.uploaded || g.error_sticky || !ids_out || !mass_out)
    return 0;
  return check_cuda(cudaMemcpyAsync(ids_out, g.d_expert_ids,
                                    10 * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, g.stream),
                    "copy(ids)") &&
         check_cuda(cudaMemcpyAsync(mass_out, g.d_expert_mass,
                                    10 * sizeof(float), cudaMemcpyDeviceToHost,
                                    g.stream),
                    "copy(mass)") &&
         check_cuda(cudaStreamSynchronize(g.stream), "sync(route_read)");
}

extern "C" int ink_gpu_test_dsa_read(float *scores_out, size_t n_scores,
                                     uint32_t *topk_out, size_t n_topk) {
  if (!g.uploaded || g.error_sticky)
    return 0;
  if (scores_out) {
    if (n_scores > g.context_size)
      return 0;
    if (!check_cuda(cudaMemcpyAsync(scores_out, g.d_ix_scores,
                                    n_scores * sizeof(float),
                                    cudaMemcpyDeviceToHost, g.stream),
                    "copy(ix_scores)"))
      return 0;
  }
  if (topk_out) {
    if (n_topk > kDsaTopK)
      return 0;
    if (!check_cuda(cudaMemcpyAsync(topk_out, g.d_topk_idx,
                                    n_topk * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, g.stream),
                    "copy(topk_idx)"))
      return 0;
  }
  return check_cuda(cudaStreamSynchronize(g.stream), "sync(dsa_read)") ? 1 : 0;
}

extern "C" int ink_gpu_set_vocab_meta(const uint32_t *host_meta, size_t n) {
  if (!g.uploaded || g.error_sticky || !host_meta || n != kVocab)
    return 0;
  if (!check_cuda(cudaMemcpyAsync(g.d_vocab_meta, host_meta,
                                  kVocab * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(vocab_meta)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(vocab_meta)"))
    return 0;
  g.vocab_meta_loaded = true;
  return 1;
}

// ---------------- CUDA Graph capture & replay callbacks ----------------

extern "C" uint64_t ink_gpu_has_graph(uint64_t kind) {
  if (kind > 1)
    return 0;
  return g.graph_exec[kind] != nullptr ? 1ULL : 0ULL;
}

extern "C" uint64_t ink_gpu_capture_begin(uint64_t kind) {
  if (expert_store.enabled()) return 0;
  if (!g.uploaded || g.error_sticky || kind > 1 || g.capturing)
    return 0;
  if (g.graph_exec[kind]) {
    cudaGraphExecDestroy(g.graph_exec[kind]);
    g.graph_exec[kind] = nullptr;
  }
  if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(capture_begin)") ||
      !check_cuda(cudaStreamSynchronize(g.aux_stream),
                  "sync_aux(capture_begin)") ||
      !check_cuda(
          cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal),
          "cudaStreamBeginCapture")) {
    return 0;
  }
  g.capturing = true;
  return 1;
}

extern "C" uint64_t ink_gpu_capture_end(uint64_t kind) {
  if (!g.uploaded || kind > 1 || !g.capturing)
    return 0;
  g.capturing = false;
  cudaGraph_t graph = nullptr;
  if (!check_cuda(cudaStreamEndCapture(g.stream, &graph),
                  "cudaStreamEndCapture")) {
    return 0;
  }
  cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
  cudaError_t rc = cudaGraphInstantiate(&exec, graph, 0);
#else
  cudaError_t rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
  cudaGraphDestroy(graph);
  if (!check_cuda(rc, "cudaGraphInstantiate"))
    return 0;
  g.graph_exec[kind] = exec;
  return 1;
}

extern "C" uint64_t ink_gpu_replay_step(uint64_t pos, uint64_t token) {
  if (!g.uploaded || g.error_sticky || !g.graph_exec[0] ||
      pos >= g.context_size)
    return 0;
  const auto &emb = g.h_dev_bank[kTail];
  if (!emb.data || token >= emb.rows)
    return 0;
  k_set_step_params<<<1, 1, 0, g.stream>>>(
      g.d_step_params, static_cast<uint32_t>(token), static_cast<uint32_t>(pos),
      0u, 0u);
  if (!check_cuda(cudaGraphLaunch(g.graph_exec[0], g.stream),
                  "cudaGraphLaunch(step)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_replay_step_select(uint64_t pos, uint64_t token,
                                               uint64_t ban_mask,
                                               uint64_t use_masked) {
  if (!g.uploaded || g.error_sticky || !g.graph_exec[1] ||
      pos >= g.context_size)
    return UINT32_MAX;
  const auto &emb = g.h_dev_bank[kTail];
  if (!emb.data || token >= emb.rows)
    return UINT32_MAX;
  if (use_masked && ban_mask != 0 && !g.vocab_meta_loaded)
    return UINT32_MAX;
  k_set_step_params<<<1, 1, 0, g.stream>>>(
      g.d_step_params, static_cast<uint32_t>(token), static_cast<uint32_t>(pos),
      static_cast<uint32_t>(ban_mask), static_cast<uint32_t>(use_masked != 0));
  if (!check_cuda(cudaGraphLaunch(g.graph_exec[1], g.stream),
                  "cudaGraphLaunch(step_select)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(step_select)")) {
    return UINT32_MAX;
  }
  if (g.h_mwinner->bad || g.h_mwinner->masked.token == UINT32_MAX)
    return UINT32_MAX;
  uint64_t tok = g.h_mwinner->masked.token;
  uint64_t intervened =
      (use_masked && ban_mask != 0 &&
       g.h_mwinner->masked.token != g.h_mwinner->raw.token)
          ? 1ULL
          : 0ULL;
  return tok | (intervened << 32);
}

// ---------------- Single-token Blood GpuGraph callbacks ----------------

extern "C" uint64_t ink_gpu_embed(uint64_t token) {
  if (!g.uploaded || g.error_sticky)
    return 0;
  if (expert_store.host_embeddings) {
    const uint32_t id = static_cast<uint32_t>(token);
    if (id != token || !expert_store.gather(&id,1)) return 0;
    token = 0;
  }
  const auto &w = g.h_dev_bank[kTail];
  if (!w.data || w.kind != 0 || token >= w.rows || w.cols != kDim)
    return 0;
  k_embed_replicate<<<12, 256, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(w.data), token, g.d_bufs[kBufX]);
  return 1;
}

extern "C" uint64_t ink_gpu_embed_dev() {
  if (expert_store.host_embeddings || !g.uploaded || g.error_sticky)
    return 0;
  const auto &w = g.h_dev_bank[kTail];
  if (!w.data || w.kind != 0 || w.cols != kDim)
    return 0;
  k_embed_replicate_dev<<<12, 256, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(w.data), g.d_step_params,
      g.d_bufs[kBufX]);
  return 1;
}

extern "C" uint64_t ink_gpu_combine(uint64_t id, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || id + 1 >= kSlots || dst >= kNumBufs ||
      kBufElems[dst] < kDim)
    return 0;
  const auto &rl = g.h_dev_bank[id];
  const auto &nw = g.h_dev_bank[id + 1];
  if (!rl.data || !nw.data || rl.kind != 0 || nw.kind != 0 || rl.cols != 3 ||
      nw.cols != kDim)
    return 0;
  k_combine<<<1, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[dst],
      g.d_buf_bf16[dst]);
  return 1;
}

extern "C" uint64_t ink_gpu_write_back(uint64_t id, uint64_t src) {
  if (!g.uploaded || g.error_sticky || id + 1 >= kSlots || src >= kNumBufs ||
      kBufElems[src] < kDim)
    return 0;
  const auto &rw = g.h_dev_bank[id];
  const auto &kw = g.h_dev_bank[id + 1];
  if (!rw.data || !kw.data || rw.kind != 0 || kw.kind != 0 || rw.cols != 3 ||
      kw.cols != 3)
    return 0;
  k_write_back<<<12, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), g.d_bufs[src]);
  return 1;
}

extern "C" uint64_t ink_gpu_write_back_add(uint64_t id, uint64_t src_a,
                                           uint64_t src_b) {
  if (!g.uploaded || g.error_sticky || id + 1 >= kSlots || src_a >= kNumBufs ||
      src_b >= kNumBufs || kBufElems[src_a] < kDim || kBufElems[src_b] < kDim)
    return 0;
  const auto &rw = g.h_dev_bank[id];
  const auto &kw = g.h_dev_bank[id + 1];
  if (!rw.data || !kw.data || rw.kind != 0 || kw.kind != 0 || rw.cols != 3 ||
      kw.cols != 3)
    return 0;
  k_write_back_add<<<12, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), g.d_bufs[src_a],
      g.d_bufs[src_b]);
  return 1;
}

extern "C" uint64_t ink_gpu_wb_combine(uint64_t wb_id, uint64_t src,
                                       uint64_t comb_id, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || wb_id + 1 >= kSlots ||
      comb_id + 1 >= kSlots || src >= kNumBufs || dst >= kNumBufs ||
      kBufElems[src] < kDim || kBufElems[dst] < kDim)
    return 0;
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &rl = g.h_dev_bank[comb_id];
  const auto &nw = g.h_dev_bank[comb_id + 1];
  if (!rw.data || !kw.data || !rl.data || !nw.data || rw.kind != 0 ||
      kw.kind != 0 || rl.kind != 0 || nw.kind != 0)
    return 0;
  k_wb_combine<<<1, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), g.d_bufs[src],
      reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[dst],
      g.d_buf_bf16[dst]);
  return 1;
}

extern "C" uint64_t ink_gpu_wb_combine2(uint64_t sc_id, uint64_t wb_id,
                                        uint64_t src, uint64_t y_id) {
  if (!g.uploaded || g.error_sticky || sc_id + 1 >= kSlots ||
      wb_id + 1 >= kSlots || y_id + 1 >= kSlots || src >= kNumBufs ||
      kBufElems[src] < kDim)
    return 0;
  const auto &srl = g.h_dev_bank[sc_id];
  const auto &snw = g.h_dev_bank[sc_id + 1];
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &yrl = g.h_dev_bank[y_id];
  const auto &ynw = g.h_dev_bank[y_id + 1];
  if (!srl.data || !snw.data || !rw.data || !kw.data || !yrl.data || !ynw.data)
    return 0;
  k_wb_combine2<<<1, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(srl.data),
      reinterpret_cast<const uint16_t *>(snw.data), g.d_bufs[kBufShortcut],
      g.d_buf_bf16[kBufShortcut], reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), g.d_bufs[src],
      reinterpret_cast<const uint16_t *>(yrl.data),
      reinterpret_cast<const uint16_t *>(ynw.data), g.d_bufs[kBufY],
      g.d_buf_bf16[kBufY]);
  return 1;
}

extern "C" uint64_t ink_gpu_wb_add_combine(uint64_t wb_id, uint64_t src_a,
                                           uint64_t src_b, uint64_t comb_id,
                                           uint64_t dst) {
  if (!g.uploaded || g.error_sticky || wb_id + 1 >= kSlots ||
      comb_id + 1 >= kSlots || src_a >= kNumBufs || src_b >= kNumBufs ||
      dst >= kNumBufs || kBufElems[src_a] < kDim || kBufElems[src_b] < kDim ||
      kBufElems[dst] < kDim)
    return 0;
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &rl = g.h_dev_bank[comb_id];
  const auto &nw = g.h_dev_bank[comb_id + 1];
  if (!rw.data || !kw.data || !rl.data || !nw.data)
    return 0;
  k_wb_add_combine<<<1, 256, 0, g.stream>>>(
      g.d_bufs[kBufX], reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), g.d_bufs[src_a],
      g.d_bufs[src_b], reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[dst],
      g.d_buf_bf16[dst]);
  return 1;
}

extern "C" uint64_t ink_gpu_mv(uint64_t id, uint64_t src, uint64_t dst,
                               uint64_t round_out) {
  if (!g.uploaded || g.error_sticky || id >= kSlots || src >= kBufLogits ||
      dst >= kNumBufs)
    return 0;
  const auto &w = g.h_dev_bank[id];
  if (!w.data || w.kind == kKindF32 || w.cols > kBufElems[src] ||
      w.rows > kBufElems[dst] || (w.cols & 31u))
    return 0;
  const uint16_t *x_bf16 = g.d_buf_bf16[src];
  if (w.kind == kKindBf16) {
    uint32_t blocks = (w.rows + 3) / 4;
    if (round_out)
      k_mv_bf16<true><<<blocks, 128, 0, g.stream>>>(
          reinterpret_cast<const uint16_t *>(w.data), x_bf16, g.d_bufs[dst],
          g.d_buf_bf16[dst], w.rows, w.cols);
    else
      k_mv_bf16<false><<<blocks, 128, 0, g.stream>>>(
          reinterpret_cast<const uint16_t *>(w.data), x_bf16, g.d_bufs[dst],
          g.d_buf_bf16[dst], w.rows, w.cols);
  } else if (w.kind == kKindFp8) {
    const float *sc = reinterpret_cast<const float *>(w.scale);
    if (w.rows >= 2048u && (w.rows & 1u) == 0u) {
      uint32_t blocks = (w.rows + 7u) / 8u;
      if (round_out)
        k_mv_fp8_2row<true><<<blocks, 128, 0, g.stream>>>(
            w.data, sc, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
            w.cols);
      else
        k_mv_fp8_2row<false><<<blocks, 128, 0, g.stream>>>(
            w.data, sc, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
            w.cols);
    } else {
      uint32_t blocks = (w.rows + 3u) / 4u;
      if (round_out)
        k_mv_fp8<true><<<blocks, 128, 0, g.stream>>>(
            w.data, sc, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
            w.cols);
      else
        k_mv_fp8<false><<<blocks, 128, 0, g.stream>>>(
            w.data, sc, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
            w.cols);
    }
  } else {
    uint32_t blocks = (w.rows + 3u) / 4u;
    if (round_out)
      k_mv_mxfp4<true><<<blocks, 128, 0, g.stream>>>(
          w.data, w.scale, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
          w.cols);
    else
      k_mv_mxfp4<false><<<blocks, 128, 0, g.stream>>>(
          w.data, w.scale, x_bf16, g.d_bufs[dst], g.d_buf_bf16[dst], w.rows,
          w.cols);
  }
  return 1;
}

extern "C" uint64_t ink_gpu_mv_act(uint64_t id, uint64_t src, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || id >= kSlots || src >= kBufLogits ||
      dst >= kBufLogits)
    return 0;
  const auto &w = g.h_dev_bank[id];
  if (!w.data || (w.kind != kKindBf16 && w.kind != kKindFp8) ||
      w.cols > kBufElems[src] || w.rows > kBufElems[dst] || (w.cols & 31u))
    return 0;
  if (w.kind == kKindFp8) {
    const float *sc = reinterpret_cast<const float *>(w.scale);
    if (w.rows >= 2048u && (w.rows & 1u) == 0u) {
      k_mv_fp8_act_2row<<<(w.rows + 7u) / 8u, 128, 0, g.stream>>>(
          w.data, sc, g.d_buf_bf16[src], g.d_bufs[dst], g.d_buf_bf16[dst],
          w.rows, w.cols);
    } else {
      k_mv_fp8_act<<<(w.rows + 3u) / 4u, 128, 0, g.stream>>>(
          w.data, sc, g.d_buf_bf16[src], g.d_bufs[dst], g.d_buf_bf16[dst],
          w.rows, w.cols);
    }
    return 1;
  }
  uint32_t blocks = (w.rows + 3) / 4;
  k_mv_bf16_act<<<blocks, 128, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(w.data), g.d_buf_bf16[src],
      g.d_bufs[dst], g.d_buf_bf16[dst], w.rows, w.cols);
  return 1;
}

// Launch Shared FFN (w1_act + w2) concurrently on g.aux_stream (CUDA Graph DAG!)
extern "C" uint64_t ink_gpu_shared_ffn_async(uint64_t id_w1) {
  if (!g.uploaded || g.error_sticky || id_w1 + 1 >= kSlots)
    return 0;
  const auto &w1 = g.h_dev_bank[id_w1];
  const auto &w2 = g.h_dev_bank[id_w1 + 1];
  if (!w1.data || !w2.data ||
      (w1.kind != kKindBf16 && w1.kind != kKindFp8) ||
      (w2.kind != kKindBf16 && w2.kind != kKindFp8) || w1.rows != 4096 ||
      w1.cols != kDim || w2.rows != kDim || w2.cols != 4096)
    return 0;
  if (!check_cuda(cudaEventRecord(g.ev_fork, g.stream), "eventRecord(fork)") ||
      !check_cuda(cudaStreamWaitEvent(g.aux_stream, g.ev_fork, 0),
                  "streamWait(fork)"))
    return 0;
  if (w1.kind == kKindFp8) {
    k_mv_fp8_act_2row<<<512, 128, 0, g.aux_stream>>>(
        w1.data, reinterpret_cast<const float *>(w1.scale), g.d_buf_bf16[kBufY],
        g.d_bufs[kBufFfnH], g.d_buf_bf16[kBufFfnH], 4096u, kDim);
  } else {
    k_mv_bf16_act<<<1024, 128, 0, g.aux_stream>>>(
        reinterpret_cast<const uint16_t *>(w1.data), g.d_buf_bf16[kBufY],
        g.d_bufs[kBufFfnH], g.d_buf_bf16[kBufFfnH], 4096u, kDim);
  }
  if (w2.kind == kKindFp8) {
    k_mv_fp8_2row<true><<<384, 128, 0, g.aux_stream>>>(
        w2.data, reinterpret_cast<const float *>(w2.scale),
        g.d_buf_bf16[kBufFfnH], g.d_bufs[kBufUpdate], g.d_buf_bf16[kBufUpdate],
        kDim, 4096u);
  } else {
    k_mv_bf16<true><<<768, 128, 0, g.aux_stream>>>(
        reinterpret_cast<const uint16_t *>(w2.data), g.d_buf_bf16[kBufFfnH],
        g.d_bufs[kBufUpdate], g.d_buf_bf16[kBufUpdate], kDim, 4096u);
  }
  if (!check_cuda(cudaEventRecord(g.ev_join, g.aux_stream),
                  "eventRecord(join)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_aux_join() {
  if (!g.uploaded || g.error_sticky)
    return 0;
  if (!check_cuda(cudaStreamWaitEvent(g.stream, g.ev_join, 0),
                  "streamWait(join)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_mv_rec(uint64_t id) {
  if (!g.uploaded || g.error_sticky || id + 15 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 4];
  const auto &wk = g.h_dev_bank[id + 5];
  const auto &wv = g.h_dev_bank[id + 6];
  const auto &wb = g.h_dev_bank[id + 11];
  const auto &wd = g.h_dev_bank[id + 12];
  const auto &wg = g.h_dev_bank[id + 15];
  if (!wq.data || !wk.data || !wv.data || !wb.data || !wd.data || !wg.data ||
      wq.rows != 3072 || wk.rows != 9216 || wv.rows != 4608 || wb.rows != 72 ||
      wd.rows != 24 || wg.rows != 1536)
    return 0;
  if (wq.kind == kKindFp8 && wk.kind == kKindFp8 && wv.kind == kKindFp8 &&
      wb.kind == kKindFp8 && wd.kind == kKindFp8 && wg.kind == kKindFp8) {
    k_mv_fp8_rec6<<<2316, 128, 0, g.stream>>>(
        wq.data, reinterpret_cast<const float *>(wq.scale), wk.data,
        reinterpret_cast<const float *>(wk.scale), wv.data,
        reinterpret_cast<const float *>(wv.scale), wb.data,
        reinterpret_cast<const float *>(wb.scale), wd.data,
        reinterpret_cast<const float *>(wd.scale), wg.data,
        reinterpret_cast<const float *>(wg.scale), g.d_buf_bf16[kBufY],
        g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_bufs[kBufBeta],
        g.d_bufs[kBufDecay], g.d_bufs[kBufGate]);
    return 1;
  }
  if (wq.kind != kKindBf16 || wk.kind != kKindBf16 || wv.kind != kKindBf16 ||
      wb.kind != kKindBf16 || wd.kind != kKindBf16 || wg.kind != kKindBf16)
    return 0;
  k_mv_bf16_rec6<<<4632, 128, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(wq.data),
      reinterpret_cast<const uint16_t *>(wk.data),
      reinterpret_cast<const uint16_t *>(wv.data),
      reinterpret_cast<const uint16_t *>(wb.data),
      reinterpret_cast<const uint16_t *>(wd.data),
      reinterpret_cast<const uint16_t *>(wg.data), g.d_buf_bf16[kBufY],
      g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_bufs[kBufBeta],
      g.d_bufs[kBufDecay], g.d_bufs[kBufGate]);
  return 1;
}

extern "C" uint64_t ink_gpu_mv_attn(uint64_t id) {
  if (!g.uploaded || g.error_sticky || id + 6 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 4];
  const auto &wk = g.h_dev_bank[id + 5];
  const auto &wv = g.h_dev_bank[id + 6];
  if (!wq.data || !wk.data || !wv.data || wq.rows != 4096 || wk.rows != 256 ||
      wv.rows != 256)
    return 0;
  if (wq.kind == kKindFp8 && wk.kind == kKindFp8 && wv.kind == kKindFp8) {
    if (layer_has_indexer(id)) {
      const auto &wk_ix = g.h_dev_bank[id + 8];
      const auto &ww_ix = g.h_dev_bank[id + 14];
      k_mv_fp8_attn_ix5<<<1185, 128, 0, g.stream>>>(
          wq.data, reinterpret_cast<const float *>(wq.scale), wk.data,
          reinterpret_cast<const float *>(wk.scale), wv.data,
          reinterpret_cast<const float *>(wv.scale),
          reinterpret_cast<const uint16_t *>(wk_ix.data),
          reinterpret_cast<const uint16_t *>(ww_ix.data), g.d_buf_bf16[kBufY],
          g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_ix_k_raw,
          g.d_ix_w);
    } else {
      k_mv_fp8_attn3<<<1152, 128, 0, g.stream>>>(
          wq.data, reinterpret_cast<const float *>(wq.scale), wk.data,
          reinterpret_cast<const float *>(wk.scale), wv.data,
          reinterpret_cast<const float *>(wv.scale), g.d_buf_bf16[kBufY],
          g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV]);
    }
    return 1;
  }
  if (wq.kind != kKindBf16 || wk.kind != kKindBf16 || wv.kind != kKindBf16)
    return 0;
  if (layer_has_indexer(id)) {
    const auto &wk_ix = g.h_dev_bank[id + 8];
    const auto &ww_ix = g.h_dev_bank[id + 14];
    k_mv_bf16_attn_ix5<<<1185, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wq.data),
        reinterpret_cast<const uint16_t *>(wk.data),
        reinterpret_cast<const uint16_t *>(wv.data),
        reinterpret_cast<const uint16_t *>(wk_ix.data),
        reinterpret_cast<const uint16_t *>(ww_ix.data), g.d_buf_bf16[kBufY],
        g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_ix_k_raw,
        g.d_ix_w);
  } else {
    k_mv_bf16_attn3<<<1152, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wq.data),
        reinterpret_cast<const uint16_t *>(wk.data),
        reinterpret_cast<const uint16_t *>(wv.data), g.d_buf_bf16[kBufY],
        g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV]);
  }
  return 1;
}

extern "C" uint64_t ink_gpu_mv_moe_in(uint64_t id) {
  if (!g.uploaded || g.error_sticky || id + 27 >= kSlots)
    return 0;
  const auto &wg = g.h_dev_bank[id + 25];
  const auto &wd = g.h_dev_bank[id + 27];
  if (!wg.data || !wd.data || wg.kind != kKindBf16 || wg.rows != 512 ||
      wd.rows != 768)
    return 0;
  if (wd.kind == kKindFp8) {
    k_mv_mixed_moe2<<<320, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wg.data), wd.data,
        reinterpret_cast<const float *>(wd.scale), g.d_buf_bf16[kBufShortcut],
        g.d_bufs[kBufRouterZ], g.d_bufs[kBufLow], g.d_buf_bf16[kBufLow]);
    return 1;
  }
  if (wd.kind != kKindBf16)
    return 0;
  k_mv_bf16_moe2<<<320, 128, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(wg.data),
      reinterpret_cast<const uint16_t *>(wd.data), g.d_buf_bf16[kBufShortcut],
      g.d_bufs[kBufRouterZ], g.d_bufs[kBufLow], g.d_buf_bf16[kBufLow]);
  return 1;
}

extern "C" uint64_t ink_gpu_conv_norm(uint64_t rec_idx, uint64_t part,
                                      uint64_t id, uint64_t buf, uint64_t n,
                                      uint64_t norm_mode) {
  if (!g.uploaded || g.error_sticky || rec_idx >= kRecLayers || part > 2 ||
      id >= kSlots || buf >= kNumBufs || n > kBufElems[buf] || (n & 127u) ||
      norm_mode > 2)
    return 0;
  const auto &w = g.h_dev_bank[id];
  if (!w.data || w.kind != 0 || w.cols != 4 * n)
    return 0;
  static constexpr size_t kHistOff[3] = {0, 9216, 36864};
  float *hist = g.d_rec_state + rec_idx * kStride + kHistOff[part];
  k_conv_norm<<<static_cast<uint32_t>(n / 128), 128, 0, g.stream>>>(
      hist, reinterpret_cast<const uint16_t *>(w.data), g.d_bufs[buf],
      static_cast<uint32_t>(n), static_cast<uint32_t>(norm_mode));
  return 1;
}

extern "C" uint64_t ink_gpu_conv_norm_qkv(uint64_t rec_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || rec_idx >= kRecLayers ||
      id + 10 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 8];
  const auto &wk = g.h_dev_bank[id + 9];
  const auto &wv = g.h_dev_bank[id + 10];
  if (!wq.data || !wk.data || !wv.data || wq.kind != 0 || wk.kind != 0 ||
      wv.kind != 0 || wq.cols != 4 * 3072 || wk.cols != 4 * 9216 ||
      wv.cols != 4 * 4608)
    return 0;
  float *rec_hist = g.d_rec_state + rec_idx * kStride;
  k_conv_norm_qkv<<<132, 128, 0, g.stream>>>(
      rec_hist, reinterpret_cast<const uint16_t *>(wq.data),
      reinterpret_cast<const uint16_t *>(wk.data),
      reinterpret_cast<const uint16_t *>(wv.data), g.d_bufs[kBufQ],
      g.d_bufs[kBufK], g.d_bufs[kBufV]);
  return 1;
}

extern "C" uint64_t ink_gpu_delta_step(uint64_t rec_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || rec_idx >= kRecLayers ||
      id + 14 >= kSlots)
    return 0;
  const auto &al = g.h_dev_bank[id + 13];
  const auto &db = g.h_dev_bank[id + 14];
  if (!al.data || !db.data || al.kind != 0 || db.kind != 0 || al.cols != 24 ||
      db.cols != 24)
    return 0;
  float *st = g.d_rec_state + rec_idx * kStride + kHistory;
  k_delta_step<<<384, 128, 0, g.stream>>>(
      st, g.d_bufs[kBufQ], g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_bufs[kBufBeta],
      g.d_bufs[kBufDecay], reinterpret_cast<const uint16_t *>(al.data),
      reinterpret_cast<const uint16_t *>(db.data), g.d_bufs[kBufAttnY]);
  return 1;
}

extern "C" uint64_t ink_gpu_gated_norm(uint64_t id_norm) {
  if (!g.uploaded || g.error_sticky || id_norm >= kSlots)
    return 0;
  const auto &w = g.h_dev_bank[id_norm];
  if (!w.data || w.kind != 0 || w.cols != 1536)
    return 0;
  k_gated_head_norm<<<24, 64, 0, g.stream>>>(
      g.d_bufs[kBufAttnY], g.d_buf_bf16[kBufAttnY], g.d_bufs[kBufGate],
      reinterpret_cast<const uint16_t *>(w.data));
  return 1;
}

extern "C" uint64_t ink_gpu_attention_step(uint64_t kv_idx, uint64_t pos) {
  if (!g.uploaded || g.error_sticky || kv_idx >= kKvLayers ||
      pos >= g.context_size)
    return 0;
  uint16_t *kv = g.d_kv_cache + kv_idx * g.context_size * kv_words;
  k_kv_ix_write<<<1, 256, 0, g.stream>>>(kv, static_cast<uint32_t>(pos),
                                         g.d_bufs[kBufK], g.d_bufs[kBufV],
                                         nullptr, nullptr, nullptr, nullptr);
  dim3 agrid(16, kAttnSplits);
  k_attn_decode_split<<<agrid, 256, 0, g.stream>>>(
      kv, static_cast<uint32_t>(pos), nullptr, 0u, g.d_bufs[kBufQ],
      g.d_attn_split_out, g.d_attn_split_ml);
  k_attn_decode_reduce<<<16, 256, 0, g.stream>>>(
      g.d_attn_split_out, g.d_attn_split_ml, g.d_bufs[kBufAttnY],
      g.d_buf_bf16[kBufAttnY]);
  return 1;
}

extern "C" uint64_t ink_gpu_attention_dsa_dev(uint64_t kv_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || kv_idx >= kKvLayers)
    return 0;
  uint16_t *kv = g.d_kv_cache + kv_idx * g.context_size * kv_words;
  bool has_ix = layer_has_indexer(id);
  dim3 agrid(16, kAttnSplits);
  if (has_ix) {
    uint16_t *ix = g.d_ix_cache + kv_idx * g.context_size * kIxDim;
    const auto &knw = g.h_dev_bank[id + 9];
    const auto &knb = g.h_dev_bank[id + 10];
    const auto &qnw = g.h_dev_bank[id + 11];
    const auto &qnb = g.h_dev_bank[id + 12];
    const auto &wqb = g.h_dev_bank[id + 13];
    k_kv_ix_write_dev<<<1, 256, 0, g.stream>>>(
        kv, g.d_step_params, g.d_bufs[kBufK], g.d_bufs[kBufV], g.d_ix_k_raw,
        reinterpret_cast<const uint16_t *>(knw.data),
        reinterpret_cast<const uint16_t *>(knb.data), ix);
    k_ix_q_norm_dev<<<1, 256, 0, g.stream>>>(
        g.d_bufs[kBufY], g.d_step_params,
        reinterpret_cast<const uint16_t *>(qnw.data),
        reinterpret_cast<const uint16_t *>(qnb.data), g.d_ix_qn_bf16);
    k_mv_bf16_ix_q_dev<<<128, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wqb.data), g.d_ix_qn_bf16,
        g.d_step_params, g.d_ix_q);
    k_ix_scores_dev<<<256, 128, 0, g.stream>>>(g.d_ix_q, g.d_ix_w, ix,
                                               g.d_step_params, g.d_ix_scores);
    k_ix_topk_dev<<<1, 1024, 0, g.stream>>>(g.d_ix_scores, g.d_step_params,
                                            g.d_topk_idx);
    k_attn_decode_split_dev<<<agrid, 256, 0, g.stream>>>(
        kv, g.d_step_params, g.d_topk_idx, 1u, g.d_bufs[kBufQ],
        g.d_attn_split_out, g.d_attn_split_ml);
    k_attn_decode_reduce<<<16, 256, 0, g.stream>>>(
        g.d_attn_split_out, g.d_attn_split_ml, g.d_bufs[kBufAttnY],
        g.d_buf_bf16[kBufAttnY]);
  } else {
    k_kv_ix_write_dev<<<1, 256, 0, g.stream>>>(
        kv, g.d_step_params, g.d_bufs[kBufK], g.d_bufs[kBufV], nullptr, nullptr,
        nullptr, nullptr);
    k_attn_decode_split_dev<<<agrid, 256, 0, g.stream>>>(
        kv, g.d_step_params, nullptr, 0u, g.d_bufs[kBufQ], g.d_attn_split_out,
        g.d_attn_split_ml);
    k_attn_decode_reduce<<<16, 256, 0, g.stream>>>(
        g.d_attn_split_out, g.d_attn_split_ml, g.d_bufs[kBufAttnY],
        g.d_buf_bf16[kBufAttnY]);
  }
  return 1;
}

extern "C" uint64_t ink_gpu_attention_dsa(uint64_t kv_idx, uint64_t pos,
                                          uint64_t id) {
  if (!g.uploaded || g.error_sticky || kv_idx >= kKvLayers ||
      pos >= g.context_size)
    return 0;
  k_set_step_params<<<1, 1, 0, g.stream>>>(g.d_step_params, 0u,
                                           static_cast<uint32_t>(pos), 0u, 0u);
  return ink_gpu_attention_dsa_dev(kv_idx, id);
}

extern "C" uint64_t ink_gpu_act_ffn(uint64_t buf, uint64_t width) {
  if (!g.uploaded || g.error_sticky || buf >= kBufLogits ||
      width > kBufElems[buf])
    return 0;
  uint32_t blocks = static_cast<uint32_t>((width + 255) / 256);
  k_act_ffn<<<blocks, 256, 0, g.stream>>>(g.d_bufs[buf], g.d_buf_bf16[buf],
                                          static_cast<uint32_t>(width));
  return 1;
}

extern "C" uint64_t ink_gpu_route_step(uint64_t id_bias) {
  if (!g.uploaded || g.error_sticky || id_bias >= kSlots)
    return 0;
  const auto &b = g.h_dev_bank[id_bias];
  if (!b.data || b.kind != 1 || b.cols != 512)
    return 0;
  k_route_topk10_step<<<1, 128, 0, g.stream>>>(
      g.d_bufs[kBufRouterZ], reinterpret_cast<const float *>(b.data),
      g.d_expert_ids, g.d_expert_mass);
  return 1;
}

extern "C" uint64_t ink_gpu_moe_experts(uint64_t layer_base, uint64_t id_norm) {
  if (!g.uploaded || g.error_sticky || layer_base + 1055 >= kSlots ||
      id_norm >= kSlots)
    return 0;
  const auto &nw = g.h_dev_bank[id_norm];
  if (!nw.data || nw.kind != 0 || nw.cols != 768)
    return 0;
  if (!expert_store.prepare(layer_base, 1, g.d_expert_ids, g.d_buf_bf16[kBufLow], g.d_moe_tmp, nullptr)) return 0;
  if (!expert_store.on_cpu(layer_base)) {
    dim3 g1(512, 10);
    k_moe_w1_act<<<g1, 128, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(layer_base), g.d_expert_ids,
        g.d_buf_bf16[kBufLow], g.d_moe_h_bf16);
    dim3 g2(96, 10);
    k_moe_w2<<<g2, 128, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(layer_base), g.d_expert_ids,
        g.d_moe_h_bf16, g.d_moe_tmp);
  }
  k_moe_accum_norm_batch<<<1, 256, 0, g.stream>>>(
      g.d_moe_tmp, g.d_expert_mass,
      reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[kBufAccum],
      g.d_buf_bf16[kBufAccum]);
  return 1;
}

extern "C" uint64_t ink_gpu_add_bf(uint64_t dst, uint64_t rhs, uint64_t n) {
  if (!g.uploaded || g.error_sticky || dst >= kNumBufs || rhs >= kNumBufs ||
      n > kBufElems[dst] || n > kBufElems[rhs])
    return 0;
  uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
  k_add_bf<<<blocks, 256, 0, g.stream>>>(g.d_bufs[dst], g.d_bufs[rhs],
                                         static_cast<uint32_t>(n));
  return 1;
}

extern "C" uint64_t ink_gpu_select_dev() {
  if (!g.uploaded || g.error_sticky)
    return 0;
  uint32_t vocab = g.h_dev_bank[kTail + 3].rows;
  if (!vocab || vocab > kVocab)
    vocab = kVocab;
  k_select_top_dev<false><<<256, 256, 0, g.stream>>>(
      g.d_bufs[kBufLogits], g.d_vocab_meta, g.d_step_params, nullptr,
      g.d_mtop_parts, vocab);
  k_select_top_dev<true><<<1, 256, 0, g.stream>>>(
      nullptr, nullptr, g.d_step_params, g.d_mtop_parts, g.d_mtop_parts + 256,
      vocab);
  if (!check_cuda(cudaMemcpyAsync(g.h_mwinner, g.d_mtop_parts + 256,
                                  sizeof(MaskedPick), cudaMemcpyDeviceToHost,
                                  g.stream),
                  "cudaMemcpyAsync(select_dev)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_argmax() {
  if (!g.uploaded || g.error_sticky)
    return UINT32_MAX;
  uint32_t vocab = g.h_dev_bank[kTail + 3].rows;
  if (!vocab || vocab > kVocab)
    vocab = kVocab;
  k_select_top<false><<<256, 256, 0, g.stream>>>(g.d_bufs[kBufLogits], nullptr,
                                                 g.d_top_parts, vocab);
  k_select_top<true><<<1, 256, 0, g.stream>>>(nullptr, g.d_top_parts,
                                              g.d_top_parts + 256, vocab);
  if (!check_cuda(cudaPeekAtLastError(), "k_select_top") ||
      !check_cuda(cudaMemcpyAsync(g.h_winner, g.d_top_parts + 256, sizeof(Pick),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(winner)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(argmax)")) {
    return UINT32_MAX;
  }
  return g.h_winner->token;
}

extern "C" uint64_t ink_gpu_argmax_masked(uint64_t ban_mask) {
  if (!g.uploaded || g.error_sticky)
    return UINT32_MAX;
  if (ban_mask == 0)
    return ink_gpu_argmax();
  if (!g.vocab_meta_loaded)
    return UINT32_MAX;
  uint32_t vocab = g.h_dev_bank[kTail + 3].rows;
  if (!vocab || vocab > kVocab)
    vocab = kVocab;
  uint32_t bm = static_cast<uint32_t>(ban_mask);
  k_select_top_masked<false><<<256, 256, 0, g.stream>>>(
      g.d_bufs[kBufLogits], g.d_vocab_meta, bm, nullptr, g.d_mtop_parts, vocab);
  k_select_top_masked<true><<<1, 256, 0, g.stream>>>(
      nullptr, nullptr, bm, g.d_mtop_parts, g.d_mtop_parts + 256, vocab);
  if (!check_cuda(cudaPeekAtLastError(), "k_select_top_masked") ||
      !check_cuda(cudaMemcpyAsync(g.h_mwinner, g.d_mtop_parts + 256,
                                  sizeof(MaskedPick), cudaMemcpyDeviceToHost,
                                  g.stream),
                  "cudaMemcpyAsync(mwinner)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(argmax_masked)")) {
    return UINT32_MAX;
  }
  if (g.h_mwinner->bad || g.h_mwinner->masked.token == UINT32_MAX)
    return UINT32_MAX;
  uint64_t tok = g.h_mwinner->masked.token;
  uint64_t intervened =
      (g.h_mwinner->masked.token != g.h_mwinner->raw.token) ? 1ULL : 0ULL;
  return tok | (intervened << 32);
}

extern "C" uint64_t ink_gpu_sync() {
  if (!g.uploaded || g.error_sticky)
    return 0;
  if (!check_cuda(cudaPeekAtLastError(), "kernel_launch") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "cudaStreamSynchronize")) {
    return 0;
  }
  return 1;
}

// ---------------- Batched Prefill Blood GpuGraph callbacks ----------------

extern "C" uint64_t ink_gpu_batch_begin(uint64_t pos, const uint32_t *tokens,
                                        size_t len) {
  if (!g.uploaded || g.error_sticky || !tokens || len == 0 ||
      len > ink_gpu_batch_cap() || pos + len > g.context_size)
    return 0;
  if (expert_store.host_embeddings) {
    if (!expert_store.gather(tokens,len)) return 0;
    g.batch_t = static_cast<uint32_t>(len);
    g.batch_pos = static_cast<uint32_t>(pos);
    k_embed_batch<<<dim3(12, g.batch_t), 256, 0, g.stream>>>(
        expert_store.embedding_rows, nullptr, g.d_pb_x);
    return 1;
  }
  const auto &emb = g.h_dev_bank[kTail];
  if (!emb.data || emb.kind != 0 || emb.cols != kDim)
    return 0;
  for (size_t i = 0; i < len; ++i) {
    if (tokens[i] >= emb.rows)
      return 0;
  }
  if (!check_cuda(cudaMemcpyAsync(g.d_batch_tokens, tokens,
                                  len * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(batch_tokens)"))
    return 0;
  g.batch_t = static_cast<uint32_t>(len);
  g.batch_pos = static_cast<uint32_t>(pos);
  dim3 grid(12, g.batch_t);
  k_embed_batch<<<grid, 256, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(emb.data), g.d_batch_tokens, g.d_pb_x);
  return 1;
}

extern "C" uint64_t ink_gpu_b_combine(uint64_t id, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 1 >= kSlots ||
      dst >= kNumPrefillBufs || kBufElems[dst] < kDim)
    return 0;
  uint16_t *dst_bf16 = pbuf_bf16_ptr(dst);
  if (!dst_bf16)
    return 0;
  const auto &rl = g.h_dev_bank[id];
  const auto &nw = g.h_dev_bank[id + 1];
  if (!rl.data || !nw.data || rl.kind != 0 || nw.kind != 0 || rl.cols != 3 ||
      nw.cols != kDim)
    return 0;
  k_combine_batch<<<g.batch_t, 256, 0, g.stream>>>(
      g.d_pb_x, reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), dst_bf16);
  return 1;
}

extern "C" uint64_t ink_gpu_b_combine_last(uint64_t id, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 1 >= kSlots ||
      dst >= kNumBufs || kBufElems[dst] < kDim)
    return 0;
  const auto &rl = g.h_dev_bank[id];
  const auto &nw = g.h_dev_bank[id + 1];
  if (!rl.data || !nw.data || rl.kind != 0 || nw.kind != 0 || rl.cols != 3 ||
      nw.cols != kDim)
    return 0;
  k_combine_last_bf16<<<1, 256, 0, g.stream>>>(
      g.d_pb_x, g.batch_t - 1u, reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[dst],
      g.d_buf_bf16[dst]);
  return 1;
}

extern "C" uint64_t ink_gpu_b_write_back(uint64_t id, uint64_t src) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 1 >= kSlots ||
      src >= kNumPrefillBufs || kBufElems[src] < kDim)
    return 0;
  uint16_t *src_bf16 = pbuf_bf16_ptr(src);
  if (!src_bf16)
    return 0;
  const auto &rw = g.h_dev_bank[id];
  const auto &kw = g.h_dev_bank[id + 1];
  if (!rw.data || !kw.data || rw.kind != 0 || kw.kind != 0 || rw.cols != 3 ||
      kw.cols != 3)
    return 0;
  dim3 grid(12, g.batch_t);
  k_write_back_batch<<<grid, 256, 0, g.stream>>>(
      g.d_pb_x, reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), src_bf16);
  return 1;
}

extern "C" uint64_t ink_gpu_b_write_back_add(uint64_t id, uint64_t src_a,
                                             uint64_t src_b) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 1 >= kSlots ||
      src_a >= kNumPrefillBufs || src_b >= kNumPrefillBufs ||
      kBufElems[src_a] < kDim || kBufElems[src_b] < kDim)
    return 0;
  uint16_t *sa = pbuf_bf16_ptr(src_a);
  uint16_t *sb = pbuf_bf16_ptr(src_b);
  if (!sa || !sb)
    return 0;
  const auto &rw = g.h_dev_bank[id];
  const auto &kw = g.h_dev_bank[id + 1];
  if (!rw.data || !kw.data || rw.kind != 0 || kw.kind != 0 || rw.cols != 3 ||
      kw.cols != 3)
    return 0;
  dim3 grid(12, g.batch_t);
  k_write_back_add_batch<<<grid, 256, 0, g.stream>>>(
      g.d_pb_x, reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), sa, sb);
  return 1;
}

extern "C" uint64_t ink_gpu_b_wb_combine(uint64_t wb_id, uint64_t src,
                                         uint64_t comb_id, uint64_t dst) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || wb_id + 1 >= kSlots ||
      comb_id + 1 >= kSlots || src >= kNumPrefillBufs || kBufElems[src] < kDim)
    return 0;
  if (dst == 0 && !(comb_id == kTail + 1 && g.mtp_weights_loaded))
    return 1; // End of non-final chunk (layer 39): BUF_X is never read again.
  uint16_t *src_bf16 = pbuf_bf16_ptr(src);
  if (!src_bf16)
    return 0;
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &rl = g.h_dev_bank[comb_id];
  const auto &nw = g.h_dev_bank[comb_id + 1];
  if (!rw.data || !kw.data || !rl.data || !nw.data || rw.kind != 0 ||
      kw.kind != 0 || rl.kind != 0 || nw.kind != 0)
    return 0;
  if (comb_id == kTail + 1 && g.mtp_weights_loaded) {
    // Emit all T final hidden states into d_pb_y so MTP prefill sync can populate
    // MTP's KV & indexer caches; copy final row to BUF_HIDDEN when requested.
    k_wb_combine_batch<<<g.batch_t, 256, 0, g.stream>>>(
        g.d_pb_x, 0u, reinterpret_cast<const uint16_t *>(rw.data),
        reinterpret_cast<const uint16_t *>(kw.data), src_bf16,
        reinterpret_cast<const uint16_t *>(rl.data),
        reinterpret_cast<const uint16_t *>(nw.data), nullptr, g.d_pb_y);
    if (dst == kBufHidden) {
      k_bf16_to_f32_copy<<<12, 256, 0, g.stream>>>(
          g.d_pb_y + static_cast<size_t>(g.batch_t - 1u) * kDim,
          g.d_bufs[kBufHidden], g.d_buf_bf16[kBufHidden], kDim);
    }
    return 1;
  }
  if (dst == kBufHidden) {
    k_wb_combine_batch<<<1, 256, 0, g.stream>>>(
        g.d_pb_x, g.batch_t - 1u, reinterpret_cast<const uint16_t *>(rw.data),
        reinterpret_cast<const uint16_t *>(kw.data), src_bf16,
        reinterpret_cast<const uint16_t *>(rl.data),
        reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[kBufHidden],
        g.d_buf_bf16[kBufHidden]);
    return 1;
  }
  uint16_t *dst_bf16 = pbuf_bf16_ptr(dst);
  if (!dst_bf16)
    return 0;
  k_wb_combine_batch<<<g.batch_t, 256, 0, g.stream>>>(
      g.d_pb_x, 0u, reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), src_bf16,
      reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), nullptr, dst_bf16);
  return 1;
}

extern "C" uint64_t ink_gpu_b_wb_combine2(uint64_t sc_id, uint64_t wb_id,
                                          uint64_t src, uint64_t y_id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || sc_id + 1 >= kSlots ||
      wb_id + 1 >= kSlots || y_id + 1 >= kSlots || src >= kNumPrefillBufs ||
      kBufElems[src] < kDim)
    return 0;
  uint16_t *src_bf16 = pbuf_bf16_ptr(src);
  if (!src_bf16)
    return 0;
  const auto &srl = g.h_dev_bank[sc_id];
  const auto &snw = g.h_dev_bank[sc_id + 1];
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &yrl = g.h_dev_bank[y_id];
  const auto &ynw = g.h_dev_bank[y_id + 1];
  if (!srl.data || !snw.data || !rw.data || !kw.data || !yrl.data || !ynw.data)
    return 0;
  k_wb_combine2_batch<<<g.batch_t, 256, 0, g.stream>>>(
      g.d_pb_x, reinterpret_cast<const uint16_t *>(srl.data),
      reinterpret_cast<const uint16_t *>(snw.data), g.d_pb_shortcut,
      reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), src_bf16,
      reinterpret_cast<const uint16_t *>(yrl.data),
      reinterpret_cast<const uint16_t *>(ynw.data), g.d_pb_y);
  return 1;
}

extern "C" uint64_t ink_gpu_b_wb_add_combine(uint64_t wb_id, uint64_t src_a,
                                             uint64_t src_b, uint64_t comb_id,
                                             uint64_t dst) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || wb_id + 1 >= kSlots ||
      comb_id + 1 >= kSlots || src_a >= kNumPrefillBufs ||
      src_b >= kNumPrefillBufs || kBufElems[src_a] < kDim ||
      kBufElems[src_b] < kDim)
    return 0;
  if (dst == 0)
    return 1;
  uint16_t *sa = pbuf_bf16_ptr(src_a);
  uint16_t *sb = pbuf_bf16_ptr(src_b);
  if (!sa || !sb)
    return 0;
  const auto &rw = g.h_dev_bank[wb_id];
  const auto &kw = g.h_dev_bank[wb_id + 1];
  const auto &rl = g.h_dev_bank[comb_id];
  const auto &nw = g.h_dev_bank[comb_id + 1];
  if (!rw.data || !kw.data || !rl.data || !nw.data)
    return 0;
  if (dst == kBufHidden) {
    k_wb_add_combine_batch<<<1, 256, 0, g.stream>>>(
        g.d_pb_x, g.batch_t - 1u, reinterpret_cast<const uint16_t *>(rw.data),
        reinterpret_cast<const uint16_t *>(kw.data), sa, sb,
        reinterpret_cast<const uint16_t *>(rl.data),
        reinterpret_cast<const uint16_t *>(nw.data), g.d_bufs[kBufHidden],
        g.d_buf_bf16[kBufHidden]);
    return 1;
  }
  uint16_t *dst_bf16 = pbuf_bf16_ptr(dst);
  if (!dst_bf16)
    return 0;
  k_wb_add_combine_batch<<<g.batch_t, 256, 0, g.stream>>>(
      g.d_pb_x, 0u, reinterpret_cast<const uint16_t *>(rw.data),
      reinterpret_cast<const uint16_t *>(kw.data), sa, sb,
      reinterpret_cast<const uint16_t *>(rl.data),
      reinterpret_cast<const uint16_t *>(nw.data), nullptr, dst_bf16);
  return 1;
}

extern "C" uint64_t ink_gpu_b_mm(uint64_t id, uint64_t src, uint64_t dst,
                                 uint64_t round_out) {
  return launch_b_mm_on(id, src, dst, round_out, g.stream) ? 1ULL : 0ULL;
}

// Fused 6->1 recurrent input GEMM (M=18528, K=3072 -> BF16 [T, 18528])
extern "C" uint64_t ink_gpu_b_mm_rec(uint64_t id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 15 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 4];
  const auto &wk = g.h_dev_bank[id + 5];
  const auto &wv = g.h_dev_bank[id + 6];
  const auto &wg = g.h_dev_bank[id + 15];
  const auto &wb = g.h_dev_bank[id + 11];
  const auto &wd = g.h_dev_bank[id + 12];
  if (!wq.data || !wk.data || !wv.data || !wg.data || !wb.data || !wd.data ||
      wq.rows != 3072 || wk.rows != 9216 || wv.rows != 4608 ||
      wg.rows != 1536 || wb.rows != 72 || wd.rows != 24 || wq.cols != kDim ||
      wk.cols != kDim || wv.cols != kDim || wg.cols != kDim ||
      wb.cols != kDim || wd.cols != kDim)
    return 0;
  if (wq.kind == kKindFp8 && wk.kind == kKindFp8 && wv.kind == kKindFp8 &&
      wg.kind == kKindFp8 && wb.kind == kKindFp8 && wd.kind == kKindFp8) {
    const size_t rb = kDim;
    const size_t sb = sizeof(float);
    bool contiguous = (wk.data == wq.data + 3072 * rb) &&
                      (wv.data == wk.data + 9216 * rb) &&
                      (wg.data == wv.data + 4608 * rb) &&
                      (wb.data == wg.data + 1536 * rb) &&
                      (wd.data == wb.data + 72 * rb) &&
                      (wk.scale == wq.scale + 3072 * sb) &&
                      (wv.scale == wk.scale + 9216 * sb) &&
                      (wg.scale == wv.scale + 4608 * sb) &&
                      (wb.scale == wg.scale + 1536 * sb) &&
                      (wd.scale == wb.scale + 72 * sb);
    if (contiguous) {
      return launch_b_mm_fp8(wq.data, reinterpret_cast<const float *>(wq.scale),
                             kRecInCols, kDim, g.batch_t, g.d_pb_y,
                             g.d_prec_in_bf16, kRecInCols, true, g.stream)
                 ? 1ULL
                 : 0ULL;
    }
    const DevView *ws[6] = {&wq, &wk, &wv, &wg, &wb, &wd};
    const uint32_t offs[6] = {0u, 3072u, 12288u, 16896u, 18432u, 18504u};
    for (int i = 0; i < 6; ++i) {
      if (!launch_b_mm_fp8(ws[i]->data,
                           reinterpret_cast<const float *>(ws[i]->scale),
                           ws[i]->rows, kDim, g.batch_t, g.d_pb_y,
                           g.d_prec_in_bf16 + offs[i], kRecInCols, true,
                           g.stream))
        return 0;
    }
    return 1;
  }
  if (wq.kind != kKindBf16 || wk.kind != kKindBf16 || wv.kind != kKindBf16 ||
      wg.kind != kKindBf16 || wb.kind != kKindBf16 || wd.kind != kKindBf16)
    return 0;
  const size_t rb = kDim * sizeof(uint16_t);
  bool contiguous = (wk.data == wq.data + 3072 * rb) &&
                    (wv.data == wk.data + 9216 * rb) &&
                    (wg.data == wv.data + 4608 * rb) &&
                    (wb.data == wg.data + 1536 * rb) &&
                    (wd.data == wb.data + 72 * rb);
  if (contiguous) {
    return launch_b_mm_raw(wq.data, kRecInCols, kDim, g.batch_t, g.d_pb_y,
                           g.d_prec_in_bf16, kRecInCols, true, g.stream)
               ? 1ULL
               : 0ULL;
  }
  const DevView *ws[6] = {&wq, &wk, &wv, &wg, &wb, &wd};
  const uint32_t offs[6] = {0u, 3072u, 12288u, 16896u, 18432u, 18504u};
  for (int i = 0; i < 6; ++i) {
    if (!launch_b_mm_raw(ws[i]->data, ws[i]->rows, kDim, g.batch_t, g.d_pb_y,
                         g.d_prec_in_bf16 + offs[i], kRecInCols, true,
                         g.stream))
      return 0;
  }
  return 1;
}

// Fused 3->1 attention input GEMM (M=4608, K=3072 -> BF16 [T, 4608])
extern "C" uint64_t ink_gpu_b_mm_attn(uint64_t id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id + 6 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 4];
  const auto &wk = g.h_dev_bank[id + 5];
  const auto &wv = g.h_dev_bank[id + 6];
  if (!wq.data || !wk.data || !wv.data || wq.rows != 4096 || wk.rows != 256 ||
      wv.rows != 256 || wq.cols != kDim || wk.cols != kDim || wv.cols != kDim)
    return 0;
  if (wq.kind == kKindFp8 && wk.kind == kKindFp8 && wv.kind == kKindFp8) {
    const size_t rb = kDim;
    const size_t sb = sizeof(float);
    bool contiguous = (wk.data == wq.data + 4096 * rb) &&
                      (wv.data == wk.data + 256 * rb) &&
                      (wk.scale == wq.scale + 4096 * sb) &&
                      (wv.scale == wk.scale + 256 * sb);
    if (contiguous) {
      return launch_b_mm_fp8(wq.data, reinterpret_cast<const float *>(wq.scale),
                             kAttnInCols, kDim, g.batch_t, g.d_pb_y,
                             g.d_pattn_qkv_bf16, kAttnInCols, true, g.stream)
                 ? 1ULL
                 : 0ULL;
    }
    const DevView *ws[3] = {&wq, &wk, &wv};
    const uint32_t offs[3] = {0u, 4096u, 4352u};
    for (int i = 0; i < 3; ++i) {
      if (!launch_b_mm_fp8(ws[i]->data,
                           reinterpret_cast<const float *>(ws[i]->scale),
                           ws[i]->rows, kDim, g.batch_t, g.d_pb_y,
                           g.d_pattn_qkv_bf16 + offs[i], kAttnInCols, true,
                           g.stream))
        return 0;
    }
    return 1;
  }
  if (wq.kind != kKindBf16 || wk.kind != kKindBf16 || wv.kind != kKindBf16)
    return 0;
  const size_t rb = kDim * sizeof(uint16_t);
  bool contiguous =
      (wk.data == wq.data + 4096 * rb) && (wv.data == wk.data + 256 * rb);
  if (contiguous) {
    return launch_b_mm_raw(wq.data, kAttnInCols, kDim, g.batch_t, g.d_pb_y,
                           g.d_pattn_qkv_bf16, kAttnInCols, true, g.stream)
               ? 1ULL
               : 0ULL;
  }
  const DevView *ws[3] = {&wq, &wk, &wv};
  const uint32_t offs[3] = {0u, 4096u, 4352u};
  for (int i = 0; i < 3; ++i) {
    if (!launch_b_mm_raw(ws[i]->data, ws[i]->rows, kDim, g.batch_t, g.d_pb_y,
                         g.d_pattn_qkv_bf16 + offs[i], kAttnInCols, true,
                         g.stream))
      return 0;
  }
  return 1;
}

extern "C" uint64_t ink_gpu_b_shared_ffn_async(uint64_t id_w1) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id_w1 + 1 >= kSlots)
    return 0;
  if (!check_cuda(cudaEventRecord(g.ev_fork, g.stream), "b_eventRecord(fork)") ||
      !check_cuda(cudaStreamWaitEvent(g.aux_stream, g.ev_fork, 0),
                  "b_streamWait(fork)"))
    return 0;
  if (!launch_b_mm_on(id_w1, kBufY, kBufFfnH, 1, g.aux_stream))
    return 0;
  uint32_t total = g.batch_t * 4096u;
  k_act_ffn_bf16<<<(total + 255u) / 256u, 256, 0, g.aux_stream>>>(
      g.d_pffnh_bf16, total);
  if (!launch_b_mm_on(id_w1 + 1, kBufFfnH, kBufUpdate, 1, g.aux_stream))
    return 0;
  if (!check_cuda(cudaEventRecord(g.ev_join, g.aux_stream),
                  "b_eventRecord(join)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_b_conv_norm(uint64_t rec_idx, uint64_t part,
                                        uint64_t id, uint64_t buf, uint64_t n,
                                        uint64_t norm_mode) {
  (void)rec_idx;
  (void)part;
  (void)id;
  (void)buf;
  (void)n;
  (void)norm_mode;
  return 0; // Superseded by fused ink_gpu_b_conv_norm_qkv
}

extern "C" uint64_t ink_gpu_b_conv_norm_qkv(uint64_t rec_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 ||
      rec_idx >= kRecLayers || id + 10 >= kSlots)
    return 0;
  const auto &wq = g.h_dev_bank[id + 8];
  const auto &wk = g.h_dev_bank[id + 9];
  const auto &wv = g.h_dev_bank[id + 10];
  if (!wq.data || !wk.data || !wv.data || wq.kind != 0 || wk.kind != 0 ||
      wv.kind != 0 || wq.cols != 4 * 3072 || wk.cols != 4 * 9216 ||
      wv.cols != 4 * 4608)
    return 0;
  float *rec_hist = g.d_rec_state + rec_idx * kStride;
  dim3 grid(132, (g.batch_t + 15u) / 16u);
  k_conv_norm_qkv_head_batch<<<grid, 128, 0, g.stream>>>(
      rec_hist, reinterpret_cast<const uint16_t *>(wq.data),
      reinterpret_cast<const uint16_t *>(wk.data),
      reinterpret_cast<const uint16_t *>(wv.data), g.d_prec_in_bf16,
      g.d_pconv_dq, g.d_pconv_dk, g.d_pconv_dv, g.batch_t);
  k_conv_shift_qkv_hist<<<132, 128, 0, g.stream>>>(rec_hist, g.d_prec_in_bf16,
                                                   g.batch_t);
  return 1;
}

extern "C" uint64_t ink_gpu_b_delta(uint64_t rec_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 ||
      rec_idx >= kRecLayers || id + 14 >= kSlots)
    return 0;
  const auto &al = g.h_dev_bank[id + 13];
  const auto &db = g.h_dev_bank[id + 14];
  if (!al.data || !db.data || al.kind != 0 || db.kind != 0 || al.cols != 24 ||
      db.cols != 24)
    return 0;
  uint32_t prep_blocks = (24u * g.batch_t + 255u) / 256u;
  k_delta_prep<<<prep_blocks, 256, 0, g.stream>>>(
      g.d_prec_in_bf16, reinterpret_cast<const uint16_t *>(al.data),
      reinterpret_cast<const uint16_t *>(db.data), g.d_pdelta_db, g.batch_t);
  float *st = g.d_rec_state + rec_idx * kStride + kHistory;
  k_delta_batch_hm<<<168, 320, 0, g.stream>>>(
      st, g.d_pconv_dq, g.d_pconv_dk, g.d_pconv_dv, g.d_pdelta_db,
      g.d_pattny_rec_f32, g.batch_t);
  return 1;
}

extern "C" uint64_t ink_gpu_b_gated_norm(uint64_t id_norm) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id_norm >= kSlots)
    return 0;
  const auto &w = g.h_dev_bank[id_norm];
  if (!w.data || w.kind != 0 || w.cols != 1536)
    return 0;
  dim3 grid(24, g.batch_t);
  k_gated_head_norm_batch<<<grid, 64, 0, g.stream>>>(
      g.d_pattny_rec_f32, g.d_pattny_rec_bf16, g.d_prec_in_bf16,
      reinterpret_cast<const uint16_t *>(w.data));
  g.d_pb_attny_active = g.d_pattny_rec_bf16;
  return 1;
}

extern "C" uint64_t ink_gpu_b_attention_dsa(uint64_t kv_idx, uint64_t id) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 ||
      kv_idx >= kKvLayers || g.batch_pos + g.batch_t > g.context_size)
    return 0;
  uint16_t *kv = g.d_kv_cache + kv_idx * g.context_size * kv_words;
  bool has_ix = layer_has_indexer(id);
  if (has_ix) {
    uint16_t *ix = g.d_ix_cache + kv_idx * g.context_size * kIxDim;
    const auto &wk_ix = g.h_dev_bank[id + 8];
    const auto &knw = g.h_dev_bank[id + 9];
    const auto &knb = g.h_dev_bank[id + 10];
    if (!launch_b_mm_raw(wk_ix.data, kIxDim, kDim, g.batch_t, g.d_pb_y,
                         g.d_pix_k_raw, kIxDim, false, g.stream))
      return 0;
    k_kv_ix_scatter_bf16_batch<<<g.batch_t, 256, 0, g.stream>>>(
        kv, g.batch_pos, g.d_pattn_qkv_bf16, g.d_pix_k_raw,
        reinterpret_cast<const uint16_t *>(knw.data),
        reinterpret_cast<const uint16_t *>(knb.data), ix);
    if (g.batch_pos + g.batch_t > kDsaTopK) {
      uint32_t first_sp =
          (g.batch_pos >= kDsaTopK) ? 0u : (kDsaTopK - g.batch_pos);
      uint32_t sp_rows = g.batch_t - first_sp;
      uint32_t sp_base_pos = g.batch_pos + first_sp;
      const auto &qnw = g.h_dev_bank[id + 11];
      const auto &qnb = g.h_dev_bank[id + 12];
      const auto &wqb = g.h_dev_bank[id + 13];
      const auto &ww_ix = g.h_dev_bank[id + 14];
      const uint16_t *y_sp = g.d_pb_y + static_cast<size_t>(first_sp) * kDim;
      k_ix_q_norm_batch<<<sp_rows, 256, 0, g.stream>>>(
          y_sp, reinterpret_cast<const uint16_t *>(qnw.data),
          reinterpret_cast<const uint16_t *>(qnb.data), g.d_pix_qn_bf16);
      if (!launch_b_mm_raw(wqb.data, kIxHeads * kIxDim, kDim, sp_rows,
                           g.d_pix_qn_bf16, g.d_pix_q_bf16, kIxHeads * kIxDim,
                           true, g.stream))
        return 0;
      k_mm_bf16_ix_w_batch<<<sp_rows, 128, 0, g.stream>>>(
          reinterpret_cast<const uint16_t *>(ww_ix.data), y_sp, g.d_pix_w);

      uint32_t chunk = static_cast<uint32_t>(g.ix_chunk_cap);
      for (uint32_t r0 = 0u; r0 < sp_rows; r0 += chunk) {
        uint32_t rows = std::min(chunk, sp_rows - r0);
        uint32_t max_c_end = sp_base_pos + r0 + rows;
        uint32_t row_stride = std::min<uint32_t>(
            static_cast<uint32_t>(g.context_size),
            static_cast<uint32_t>(align_up(max_c_end, 64u)));
        dim3 sgrid((max_c_end + 63u) / 64u, (rows + 63u) / 64u);
        k_ix_scores_wmma_batch<<<sgrid, 256, 0, g.stream>>>(
            g.d_pix_q_bf16, g.d_pix_w, ix, sp_base_pos, r0, rows, row_stride,
            g.d_pix_scores);
        k_ix_topk_batch<<<rows, 256, 0, g.stream>>>(
            g.d_pix_scores, sp_base_pos, first_sp, r0, row_stride,
            g.d_ptopk_idx);
      }
    }
    k_attention_mqa_wmma_batch<<<g.batch_t, 256, 0, g.stream>>>(
        kv, g.batch_pos, g.d_ptopk_idx, 1u, g.d_pattn_qkv_bf16,
        g.d_pattny_attn_bf16);
  } else {
    k_kv_ix_scatter_bf16_batch<<<g.batch_t, 256, 0, g.stream>>>(
        kv, g.batch_pos, g.d_pattn_qkv_bf16, nullptr, nullptr, nullptr,
        nullptr);
    k_attention_mqa_wmma_batch<<<g.batch_t, 256, 0, g.stream>>>(
        kv, g.batch_pos, nullptr, 0u, g.d_pattn_qkv_bf16,
        g.d_pattny_attn_bf16);
  }
  g.d_pb_attny_active = g.d_pattny_attn_bf16;
  return 1;
}

extern "C" uint64_t ink_gpu_b_act_ffn(uint64_t buf, uint64_t width) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || buf != kBufFfnH ||
      width > kBufElems[buf])
    return 0;
  uint32_t total = g.batch_t * static_cast<uint32_t>(width);
  uint32_t blocks = (total + 255u) / 256u;
  k_act_ffn_bf16<<<blocks, 256, 0, g.stream>>>(g.d_pffnh_bf16, total);
  return 1;
}

extern "C" uint64_t ink_gpu_b_route(uint64_t id_bias) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 || id_bias >= kSlots)
    return 0;
  const auto &b = g.h_dev_bank[id_bias];
  if (!b.data || b.kind != 1 || b.cols != 512)
    return 0;
  k_route_topk10_batch<<<g.batch_t, 256, 0, g.stream>>>(
      g.d_prouter_z, reinterpret_cast<const float *>(b.data), g.d_pexpert_ids,
      g.d_pexpert_mass);
  return 1;
}

extern "C" uint64_t ink_gpu_b_moe_experts(uint64_t layer_base,
                                          uint64_t id_norm) {
  if (!g.uploaded || g.error_sticky || g.batch_t == 0 ||
      layer_base + 1055 >= kSlots || id_norm >= kSlots)
    return 0;
  const auto &nw = g.h_dev_bank[id_norm];
  if (!nw.data || nw.kind != 0 || nw.cols != 768)
    return 0;
  uint32_t T = g.batch_t;
  if (!expert_store.prepare(layer_base, T, g.d_pexpert_ids, g.d_plow_bf16, nullptr, g.d_pmoe_tmp_bf16)) return 0;
  if (!expert_store.on_cpu(layer_base)) {
    uint32_t P = T * 10u;
    uint32_t max_tiles = std::min<uint32_t>(P, 512u + P / kMoeTileToks);
    k_moe_group_build<<<1, 512, 0, g.stream>>>(
        g.d_pexpert_ids, P, g.d_sorted_tok, g.d_sorted_pair, g.d_tiles,
        g.d_num_tiles);
    dim3 g1(32, max_tiles);
    k_moe_wmma_w1_act<<<g1, 256, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(layer_base), g.d_tiles, g.d_num_tiles,
        g.d_sorted_tok, g.d_plow_bf16, g.d_pmoe_h_bf16);
    dim3 g2(6, max_tiles);
    k_moe_wmma_w2<<<g2, 256, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(layer_base), g.d_tiles, g.d_num_tiles,
        g.d_sorted_pair, g.d_pmoe_h_bf16, g.d_pmoe_tmp_bf16);
  }
  k_moe_accum_norm_bf16_batch<<<T, 256, 0, g.stream>>>(
      g.d_pmoe_tmp_bf16, g.d_pexpert_mass,
      reinterpret_cast<const uint16_t *>(nw.data), g.d_paccum_bf16);
  return 1;
}

#include "gpu_mtp.cuh"
