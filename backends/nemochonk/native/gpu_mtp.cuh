// Native Multi-Token Prediction (MTP) drafter & 0-ULP multi-token verify engine
// for Blood NemoChonk v3.4 (included directly into native/gpu_engine.cu).
//
// Architecture (pinned NemoChonk Nano 95B Preview):
//   mtp_layers.0: 1-layer NoPE MQA (16Q/1KV, d=256) + 4-head 128-dim DSA (top-2048)
//                 + Shortcut MoE (1 shared 4096 FFN + 512 MXFP4 routed experts, top-10)
//   Entry:  cat = [rms_norm(tok_emb(id), mtp_norm_e), rms_norm(h_in, mtp_norm_h)]
//           mtp_res = mtp_linear(cat)
//   Block:  x_mixer = rms_norm(mtp_res, attention_norm)
//           x_shortcut = rms_norm(mtp_res, shortcut_moe_pre_norm)
//           mtp_res = bf16(mtp_res + attention(x_mixer))
//           x_ffn = rms_norm(mtp_res, ffn_norm)
//           mtp_res = bf16(mtp_res + shared_ffn(x_ffn) + routed_moe(x_shortcut))
//           h_out = rms_norm(mtp_res, mtp_norm)
//   Head:   shared output.weight (or compact FP8 ASCII+ctrl shortlist for fast drafting)
//
// Prefill & sync-prefix optimization:
//   Because n_layers == 1 and MTP has no recurrent state, non-final MTP rows only
//   populate MTP's KV & DSA indexer K caches (mtp_prep -> mtp_linear -> attention_norm
//   -> wk/wv/wk_ix -> kv_ix_write), skipping attention/wo/MoE completely (~15x faster,
//   0-ULP bit-identical).
//
// Verification & rollback:
//   Main-model multi-token verify (W = 2..5) uses register-tiled multi-row GEMVs,
//   grouped register-only MXFP4 MoE, read-only GDP3 verify + parallel 32-layer commit,
//   and fused multi-row LMHead+MaskedArgmax — preserving exact 32-lane reduction order
//   so MTP output is 0-ULP bit-identical to single-token decode (both BF16 and FP8).

namespace {

constexpr uint32_t kRecLayerIds[kRecLayers] = {
    0,  2,  4,  7,  9,  11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34,
    36, 38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70};

constexpr uint32_t kMainBlocks[40] = {
    0,  2,  4,  5,  7,  9,  11, 12, 14, 16, 18, 20, 21, 23,
    25, 27, 29, 30, 32, 34, 36, 38, 39, 41, 43, 45, 47, 48,
    50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 70};

// ---------------- Parameter Setting Kernels ----------------

__global__ void k_set_mtp_params(DevMtpParams *p, uint32_t sync_pos,
                                 uint32_t n_sync, uint32_t depth,
                                 uint32_t ban_mask0, uint32_t ban_mask_next,
                                 uint32_t use_masked, uint32_t h_from_last,
                                 uint32_t t0, uint32_t t1, uint32_t t2,
                                 uint32_t t3, uint32_t t4) {
  p->sync_pos = sync_pos;
  p->n_sync = n_sync;
  p->depth = depth;
  p->ban_mask0 = ban_mask0;
  p->ban_mask_next = ban_mask_next;
  p->use_masked = use_masked;
  p->h_from_last = h_from_last;
  p->sync_toks[0] = t0;
  p->sync_toks[1] = t1;
  p->sync_toks[2] = t2;
  p->sync_toks[3] = t3;
  p->sync_toks[4] = t4;
}

__global__ void k_set_verify_params(DevVerifyParams *p, uint32_t pos,
                                    uint32_t width, uint32_t t0, uint32_t t1,
                                    uint32_t t2, uint32_t t3, uint32_t t4,
                                    uint32_t b0, uint32_t b1, uint32_t b2,
                                    uint32_t b3, uint32_t b4, uint32_t m0,
                                    uint32_t m1, uint32_t m2, uint32_t m3,
                                    uint32_t m4) {
  p->pos = pos;
  p->width = width;
  p->tokens[0] = t0;
  p->tokens[1] = t1;
  p->tokens[2] = t2;
  p->tokens[3] = t3;
  p->tokens[4] = t4;
  p->ban_mask[0] = b0;
  p->ban_mask[1] = b1;
  p->ban_mask[2] = b2;
  p->ban_mask[3] = b3;
  p->ban_mask[4] = b4;
  p->use_masked[0] = m0;
  p->use_masked[1] = m1;
  p->use_masked[2] = m2;
  p->use_masked[3] = m3;
  p->use_masked[4] = m4;
}

__global__ void k_mtp_set_step_pos(DevStepParams *sp, const DevMtpParams *mp,
                                   uint32_t step_s) {
  sp->pos = mp->sync_pos + (mp->n_sync - 1u) + step_s;
  sp->token = 0u;
  sp->ban_mask = (step_s == 0u) ? mp->ban_mask0 : mp->ban_mask_next;
  sp->use_masked = mp->use_masked;
}

// Gather compact FP8 draft LM-head shortlist directly on GPU from output.weight
// (works whether output.weight is BF16 or FP8).
__global__ void k_gather_shortlist_from_fp8(const uint8_t *src_w,
                                            const float *src_s,
                                            const uint32_t *lut,
                                            uint32_t draft_vocab,
                                            uint8_t *dst_w, float *dst_s) {
  uint32_t r = blockIdx.x;
  if (r >= draft_vocab)
    return;
  uint32_t real_row = lut[r];
  if (threadIdx.x == 0u)
    dst_s[r] = src_s[real_row];
  const uint4 *sp =
      reinterpret_cast<const uint4 *>(src_w + static_cast<size_t>(real_row) * kDim);
  uint4 *dp = reinterpret_cast<uint4 *>(dst_w + static_cast<size_t>(r) * kDim);
  for (uint32_t i = threadIdx.x; i < kDim / 16u; i += blockDim.x)
    dp[i] = sp[i];
}

__global__ void k_gather_shortlist_from_bf16(const uint16_t *src_bf16,
                                             const uint32_t *lut,
                                             uint32_t draft_vocab,
                                             uint8_t *dst_fp8, float *dst_s) {
  __shared__ float s_max[8];
  uint32_t r = blockIdx.x;
  if (r >= draft_vocab)
    return;
  uint32_t real_row = lut[r];
  const uint16_t *srow = src_bf16 + static_cast<size_t>(real_row) * kDim;
  uint8_t *drow = dst_fp8 + static_cast<size_t>(r) * kDim;
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  float mx = 0.0f;
  for (uint32_t j = tid; j < kDim; j += 256u)
    mx = fmaxf(mx, fabsf(bf16_to_f32(srow[j])));
  mx = warp_max_f32(mx);
  if (lane == 0)
    s_max[wid] = mx;
  __syncthreads();
  float rmax = (lane < 8) ? s_max[lane] : 0.0f;
  rmax = warp_max_f32(rmax);
  if (tid == 0u) {
    float sc = (rmax > 0.0f) ? (rmax * (1.0f / 448.0f)) : 1.0f;
    s_max[0] = sc;
    dst_s[r] = sc;
  }
  __syncthreads();
  float inv_sc = 1.0f / s_max[0];
  for (uint32_t j = tid; j < kDim; j += 256u)
    drow[j] = f32_to_fp8_e4m3(bf16_to_f32(srow[j]) * inv_sc);
}

// ---------------- MTP Input Prep & Residual Norm Kernels ----------------

__device__ __forceinline__ void
mtp_prep_row_body(const uint16_t *e_row, const uint16_t *h_row,
                  const uint16_t *norm_e, const uint16_t *norm_h,
                  uint16_t *cat_row) {
  __shared__ float s_we[8];
  __shared__ float s_wh[8];
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;

  const uint2 *e4p = reinterpret_cast<const uint2 *>(e_row);
  const uint2 *h4p = reinterpret_cast<const uint2 *>(h_row);
  float4 ev[3];
  float4 hv[3];
  float sse = 0.0f, ssh = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = tid + k * 256u;
    uint2 eu = __ldg(e4p + i4);
    uint2 hu = __ldg(h4p + i4);
    ev[k] = make_float4(__uint_as_float((eu.x & 0xffffu) << 16),
                        __uint_as_float(eu.x & 0xffff0000u),
                        __uint_as_float((eu.y & 0xffffu) << 16),
                        __uint_as_float(eu.y & 0xffff0000u));
    hv[k] = make_float4(__uint_as_float((hu.x & 0xffffu) << 16),
                        __uint_as_float(hu.x & 0xffff0000u),
                        __uint_as_float((hu.y & 0xffffu) << 16),
                        __uint_as_float(hu.y & 0xffff0000u));
    sse = fmaf(ev[k].x, ev[k].x,
               fmaf(ev[k].y, ev[k].y, fmaf(ev[k].z, ev[k].z, fmaf(ev[k].w, ev[k].w, sse))));
    ssh = fmaf(hv[k].x, hv[k].x,
               fmaf(hv[k].y, hv[k].y, fmaf(hv[k].z, hv[k].z, fmaf(hv[k].w, hv[k].w, ssh))));
  }
  sse = warp_sum_f32(sse);
  ssh = warp_sum_f32(ssh);
  if (lane == 0) {
    s_we[wid] = sse;
    s_wh[wid] = ssh;
  }
  __syncthreads();
  float tote = warp_sum_f32((lane < 8) ? s_we[lane] : 0.0f);
  float toth = warp_sum_f32((lane < 8) ? s_wh[lane] : 0.0f);
  float rstde = rsqrtf(tote / static_cast<float>(kDim) + 1e-5f);
  float rstdh = rsqrtf(toth / static_cast<float>(kDim) + 1e-5f);

  const uint2 *nwe4 = reinterpret_cast<const uint2 *>(norm_e);
  const uint2 *nwh4 = reinterpret_cast<const uint2 *>(norm_h);
  uint2 *dst_e = reinterpret_cast<uint2 *>(cat_row);
  uint2 *dst_h = reinterpret_cast<uint2 *>(cat_row + kDim);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = tid + k * 256u;
    uint2 we = __ldg(nwe4 + i4);
    uint2 wh = __ldg(nwh4 + i4);
    uint32_t pe0 =
        static_cast<uint32_t>(f32_to_bf16_bits(
            ev[k].x * rstde * __uint_as_float((we.x & 0xffffu) << 16))) |
        (static_cast<uint32_t>(f32_to_bf16_bits(
             ev[k].y * rstde * __uint_as_float(we.x & 0xffff0000u)))
         << 16);
    uint32_t pe1 =
        static_cast<uint32_t>(f32_to_bf16_bits(
            ev[k].z * rstde * __uint_as_float((we.y & 0xffffu) << 16))) |
        (static_cast<uint32_t>(f32_to_bf16_bits(
             ev[k].w * rstde * __uint_as_float(we.y & 0xffff0000u)))
         << 16);
    dst_e[i4] = make_uint2(pe0, pe1);

    uint32_t ph0 =
        static_cast<uint32_t>(f32_to_bf16_bits(
            hv[k].x * rstdh * __uint_as_float((wh.x & 0xffffu) << 16))) |
        (static_cast<uint32_t>(f32_to_bf16_bits(
             hv[k].y * rstdh * __uint_as_float(wh.x & 0xffff0000u)))
         << 16);
    uint32_t ph1 =
        static_cast<uint32_t>(f32_to_bf16_bits(
            hv[k].z * rstdh * __uint_as_float((wh.y & 0xffffu) << 16))) |
        (static_cast<uint32_t>(f32_to_bf16_bits(
             hv[k].w * rstdh * __uint_as_float(wh.y & 0xffff0000u)))
         << 16);
    dst_h[i4] = make_uint2(ph0, ph1);
  }
}

__global__ void k_mtp_prep_prefill(const uint32_t *tokens, uint32_t tok_off,
                                   const uint16_t *emb,
                                   const uint16_t *h_first,
                                   const uint16_t *h_rest, uint32_t use_h_first,
                                   const uint16_t *norm_e,
                                   const uint16_t *norm_h, uint16_t *cat_out) {
  uint32_t r = blockIdx.x;
  uint64_t tok = tokens ? tokens[tok_off + r] : tok_off + r;
  const uint16_t *e_row = emb + tok * kDim;
  const uint16_t *h_row =
      (use_h_first && r == 0u)
          ? h_first
          : (h_rest + static_cast<size_t>(use_h_first ? (r - 1u) : r) * kDim);
  mtp_prep_row_body(e_row, h_row, norm_e, norm_h,
                    cat_out + static_cast<size_t>(r) * (2u * kDim));
}

__global__ void k_mtp_prep_sync_dev(const DevMtpParams *p, const uint16_t *emb,
                                    const uint16_t *h_sync,
                                    const uint16_t *norm_e,
                                    const uint16_t *norm_h, uint16_t *cat_out) {
  uint32_t r = blockIdx.x;
  if (r + 1u >= p->n_sync)
    return;
  uint64_t tok = p->sync_toks[r];
  mtp_prep_row_body(emb + tok * kDim, h_sync + static_cast<size_t>(r) * kDim,
                    norm_e, norm_h,
                    cat_out + static_cast<size_t>(r) * (2u * kDim));
}

__global__ void k_mtp_prep_step_dev(const DevMtpParams *p, uint32_t step_s,
                                    const uint32_t *draft_ids,
                                    const uint16_t *emb, const uint16_t *h_sync,
                                    const uint16_t *h_last,
                                    const uint16_t *h_prev_mtp,
                                    const uint16_t *norm_e,
                                    const uint16_t *norm_h, uint16_t *cat_out) {
  uint64_t tok = (step_s == 0u) ? p->sync_toks[p->n_sync - 1u]
                                : (draft_ids ? draft_ids[step_s - 1u] : 0u);
  const uint16_t *h_row =
      (step_s == 0u)
          ? (p->h_from_last
                 ? h_last
                 : (h_sync + static_cast<size_t>(p->n_sync - 1u) * kDim))
          : h_prev_mtp;
  mtp_prep_row_body(emb + tok * kDim, h_row, norm_e, norm_h, cat_out);
}

__global__ void k_rmsnorm_batch_bf16(const uint16_t *x_bf16,
                                     const uint16_t *norm_w, uint16_t *y_bf16) {
  __shared__ float s_warp[8];
  uint32_t r = blockIdx.x;
  const uint2 *x4 =
      reinterpret_cast<const uint2 *>(x_bf16 + static_cast<size_t>(r) * kDim);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint2 u = x4[threadIdx.x + k * 256u];
    vals[k] = make_float4(__uint_as_float((u.x & 0xffffu) << 16),
                          __uint_as_float(u.x & 0xffff0000u),
                          __uint_as_float((u.y & 0xffffu) << 16),
                          __uint_as_float(u.y & 0xffff0000u));
  }
  block_rmsnorm_3072_vec4(vals, norm_w, nullptr,
                          y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

__global__ void k_rmsnorm_sync_dev(const DevMtpParams *p, const float *x_f32,
                                   const uint16_t *norm_w, uint16_t *y_bf16) {
  uint32_t r = blockIdx.x;
  if (r + 1u >= p->n_sync)
    return;
  __shared__ float s_warp[8];
  const float4 *x4 =
      reinterpret_cast<const float4 *>(x_f32 + static_cast<size_t>(r) * kDim);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k)
    vals[k] = x4[threadIdx.x + k * 256u];
  block_rmsnorm_3072_vec4(vals, norm_w, nullptr,
                          y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

__global__ void k_mtp_dual_rmsnorm(const float *res_f32,
                                   const uint16_t *attn_nw, float *x_mix_f32,
                                   uint16_t *x_mix_bf16, const uint16_t *sc_nw,
                                   float *x_sc_f32, uint16_t *x_sc_bf16) {
  __shared__ float s_warp[8];
  const float4 *r4 = reinterpret_cast<const float4 *>(res_f32);
  float4 vals[3];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    vals[k] = r4[threadIdx.x + k * 256u];
    ss = fmaf(vals[k].x, vals[k].x,
              fmaf(vals[k].y, vals[k].y,
                   fmaf(vals[k].z, vals[k].z, fmaf(vals[k].w, vals[k].w, ss))));
  }
  ss = warp_sum_f32(ss);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  float total_ss = warp_sum_f32((lane < 8) ? s_warp[lane] : 0.0f);
  float inv = 1.0f / sqrtf(total_ss / static_cast<float>(kDim) + 1e-5f);

  const uint2 *anw4 = reinterpret_cast<const uint2 *>(attn_nw);
  const uint2 *snw4 = reinterpret_cast<const uint2 *>(sc_nw);
  float4 *mf4 = reinterpret_cast<float4 *>(x_mix_f32);
  uint2 *mb4 = reinterpret_cast<uint2 *>(x_mix_bf16);
  float4 *sf4 = reinterpret_cast<float4 *>(x_sc_f32);
  uint2 *sb4 = reinterpret_cast<uint2 *>(x_sc_bf16);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    uint2 aw = __ldg(anw4 + i4);
    float m0 = bf16_round(vals[k].x * inv * __uint_as_float((aw.x & 0xffffu) << 16));
    float m1 = bf16_round(vals[k].y * inv * __uint_as_float(aw.x & 0xffff0000u));
    float m2 = bf16_round(vals[k].z * inv * __uint_as_float((aw.y & 0xffffu) << 16));
    float m3 = bf16_round(vals[k].w * inv * __uint_as_float(aw.y & 0xffff0000u));
    mf4[i4] = make_float4(m0, m1, m2, m3);
    mb4[i4] = make_uint2(
        static_cast<uint32_t>(f32_to_bf16_bits(m0)) |
            (static_cast<uint32_t>(f32_to_bf16_bits(m1)) << 16),
        static_cast<uint32_t>(f32_to_bf16_bits(m2)) |
            (static_cast<uint32_t>(f32_to_bf16_bits(m3)) << 16));

    uint2 sw = __ldg(snw4 + i4);
    float s0 = bf16_round(vals[k].x * inv * __uint_as_float((sw.x & 0xffffu) << 16));
    float s1 = bf16_round(vals[k].y * inv * __uint_as_float(sw.x & 0xffff0000u));
    float s2 = bf16_round(vals[k].z * inv * __uint_as_float((sw.y & 0xffffu) << 16));
    float s3 = bf16_round(vals[k].w * inv * __uint_as_float(sw.y & 0xffff0000u));
    sf4[i4] = make_float4(s0, s1, s2, s3);
    sb4[i4] = make_uint2(
        static_cast<uint32_t>(f32_to_bf16_bits(s0)) |
            (static_cast<uint32_t>(f32_to_bf16_bits(s1)) << 16),
        static_cast<uint32_t>(f32_to_bf16_bits(s2)) |
            (static_cast<uint32_t>(f32_to_bf16_bits(s3)) << 16));
  }
}

__global__ void k_mtp_add_rmsnorm(float *res_f32, const float *add_a,
                                  const float *add_b, const uint16_t *nw,
                                  float *out_f32, uint16_t *out_bf16) {
  __shared__ float s_warp[8];
  float4 *r4 = reinterpret_cast<float4 *>(res_f32);
  const float4 *a4 = reinterpret_cast<const float4 *>(add_a);
  const float4 *b4 = reinterpret_cast<const float4 *>(add_b);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 rv = r4[i4];
    float4 av = a4[i4];
    if (b4) {
      float4 bv = b4[i4];
      rv = make_float4(bf16_round(rv.x + av.x + bv.x),
                       bf16_round(rv.y + av.y + bv.y),
                       bf16_round(rv.z + av.z + bv.z),
                       bf16_round(rv.w + av.w + bv.w));
    } else {
      rv = make_float4(bf16_round(rv.x + av.x), bf16_round(rv.y + av.y),
                       bf16_round(rv.z + av.z), bf16_round(rv.w + av.w));
    }
    r4[i4] = rv;
    vals[k] = rv;
  }
  block_rmsnorm_3072_vec4(vals, nw, out_f32, out_bf16, s_warp);
}

// MTP KV-only sync prefix kernels (reads DevMtpParams->n_sync; skips if n_sync <= 1)
__global__ void k_mv_fp8_sync_dev(const DevMtpParams *p, const uint8_t *w,
                                  const float *scales, const uint16_t *x_bf16,
                                  float *y_f32, uint32_t m, uint32_t n) {
  uint32_t r = blockIdx.y;
  if (r + 1u >= p->n_sync)
    return;
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = fp8_row_dot(w + static_cast<size_t>(row) * n, __ldg(scales + row),
                          x_bf16 + static_cast<size_t>(r) * n, n, lane);
  if (lane == 0)
    y_f32[static_cast<size_t>(r) * m + row] = bf16_round(acc);
}

__global__ void k_mv_bf16_sync_dev(const DevMtpParams *p, const uint16_t *w,
                                   const uint16_t *x_bf16, float *y_f32,
                                   uint32_t m, uint32_t n) {
  uint32_t r = blockIdx.y;
  if (r + 1u >= p->n_sync)
    return;
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(w + static_cast<size_t>(row) * n,
                           x_bf16 + static_cast<size_t>(r) * n, n, lane);
  if (lane == 0)
    y_f32[static_cast<size_t>(r) * m + row] = bf16_round(acc);
}

// Fused wk(256) + wv(256) + wk_ix(128) = 640 rows for MTP sync prefix
__global__ void k_mv_fp8_mtp_kvix3_sync_dev(
    const DevMtpParams *p, const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv, const uint16_t *wk_ix,
    const uint16_t *x_bf16, float *yk, float *yv, float *yk_ix) {
  uint32_t r = blockIdx.y;
  if (r + 1u >= p->n_sync)
    return;
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t max_rows = wk_ix ? 640u : 512u;
  if (g_row >= max_rows)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *xr = x_bf16 + static_cast<size_t>(r) * kDim;
  if (g_row < 256u) {
    float acc = fp8_row_dot(wk + static_cast<size_t>(g_row) * kDim,
                            __ldg(sk + g_row), xr, kDim, lane);
    if (lane == 0)
      yk[static_cast<size_t>(r) * 256u + g_row] = bf16_round(acc);
  } else if (g_row < 512u) {
    uint32_t lr = g_row - 256u;
    float acc = fp8_row_dot(wv + static_cast<size_t>(lr) * kDim, __ldg(sv + lr),
                            xr, kDim, lane);
    if (lane == 0)
      yv[static_cast<size_t>(r) * 256u + lr] = bf16_round(acc);
  } else {
    uint32_t lr = g_row - 512u;
    float acc = bf16_row_dot(wk_ix + static_cast<size_t>(lr) * kDim, xr, kDim,
                             lane);
    if (lane == 0)
      yk_ix[static_cast<size_t>(r) * kIxDim + lr] = acc;
  }
}

__global__ void k_mv_bf16_mtp_kvix3_sync_dev(
    const DevMtpParams *p, const uint16_t *wk, const uint16_t *wv,
    const uint16_t *wk_ix, const uint16_t *x_bf16, float *yk, float *yv,
    float *yk_ix) {
  uint32_t r = blockIdx.y;
  if (r + 1u >= p->n_sync)
    return;
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t max_rows = wk_ix ? 640u : 512u;
  if (g_row >= max_rows)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *xr = x_bf16 + static_cast<size_t>(r) * kDim;
  if (g_row < 256u) {
    float acc = bf16_row_dot(wk + static_cast<size_t>(g_row) * kDim, xr, kDim,
                             lane);
    if (lane == 0)
      yk[static_cast<size_t>(r) * 256u + g_row] = bf16_round(acc);
  } else if (g_row < 512u) {
    uint32_t lr = g_row - 256u;
    float acc = bf16_row_dot(wv + static_cast<size_t>(lr) * kDim, xr, kDim,
                             lane);
    if (lane == 0)
      yv[static_cast<size_t>(r) * 256u + lr] = bf16_round(acc);
  } else {
    uint32_t lr = g_row - 512u;
    float acc = bf16_row_dot(wk_ix + static_cast<size_t>(lr) * kDim, xr, kDim,
                             lane);
    if (lane == 0)
      yk_ix[static_cast<size_t>(r) * kIxDim + lr] = acc;
  }
}

__global__ void k_kv_ix_write_mtp_sync_dev(const DevMtpParams *p,
                                           uint16_t *kv_cache, const float *k,
                                           const float *v,
                                           const float *ix_k_raw,
                                           const uint16_t *ln_w,
                                           const uint16_t *ln_b,
                                           uint16_t *ix_cache) {
  uint32_t r = blockIdx.x;
  if (r + 1u >= p->n_sync)
    return;
  uint32_t pos = p->sync_pos + r;
  uint16_t *kv_dst = kv_cache + static_cast<size_t>(pos) * d_kv_words;
  uint16_t *ix_dst =
      ix_cache ? (ix_cache + static_cast<size_t>(pos) * kIxDim) : nullptr;
  kv_ix_write_row(kv_dst, k + static_cast<size_t>(r) * 256u,
                  v + static_cast<size_t>(r) * 256u,
                  ix_k_raw ? (ix_k_raw + static_cast<size_t>(r) * kIxDim)
                           : nullptr,
                  ln_w, ln_b, ix_dst);
}

__global__ void k_kv_ix_write_mtp_prefill(uint16_t *kv_cache, uint32_t base_pos,
                                          const uint16_t *k_bf16,
                                          const uint16_t *v_bf16,
                                          const float *ix_k_raw,
                                          const uint16_t *ln_w,
                                          const uint16_t *ln_b,
                                          uint16_t *ix_cache) {
  __shared__ float s_sum[4];
  __shared__ float s_var[4];
  uint32_t r = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t pos = base_pos + r;
  uint16_t *kv_dst = kv_cache + static_cast<size_t>(pos) * d_kv_words;
  kv_store(kv_dst,tid,k_bf16[static_cast<size_t>(r) * 256u + tid]);
  kv_store(kv_dst,256u+tid,v_bf16[static_cast<size_t>(r) * 256u + tid]);
  if (ix_cache && ix_k_raw) {
    uint16_t *ix_dst = ix_cache + static_cast<size_t>(pos) * kIxDim;
    int lane = tid & 31;
    int wid = tid >> 5;
    float x = 0.0f;
    if (tid < kIxDim) {
      x = ix_k_raw[static_cast<size_t>(r) * kIxDim + tid];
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

// ---------------- Fused MTP Draft LMHead + Argmax ----------------

__global__ void k_mtp_lmhead_argmax_fp8(const uint8_t *w, const float *scales,
                                        const uint32_t *lut,
                                        const uint16_t *h_bf16,
                                        const uint32_t *meta,
                                        const DevStepParams *sp,
                                        uint32_t n_rows, Pick *partial) {
  __shared__ Pick s_warp[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  uint32_t gwid = blockIdx.x * 8u + static_cast<uint32_t>(wid);
  uint32_t stride = gridDim.x * 8u;
  uint32_t bm = sp->use_masked ? sp->ban_mask : 0u;

  Pick best = {-CUDART_INF_F, UINT32_MAX};
  for (uint32_t r = gwid; r < n_rows; r += stride) {
    float acc = fp8_row_dot(w + static_cast<size_t>(r) * kDim,
                            __ldg(scales + r), h_bf16, kDim, lane);
    if (lane == 0) {
      uint32_t real_tok = lut ? __ldg(lut + r) : r;
      if (isfinite(acc)) {
        if (bm == 0u || !meta || (__ldg(meta + real_tok) & bm) == 0u) {
          Pick p = {acc, real_tok};
          best = pick_better(best, p);
        }
      }
    }
  }
  if (lane == 0)
    s_warp[wid] = best;
  __syncthreads();
  if (threadIdx.x == 0u) {
    Pick b = s_warp[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      b = pick_better(b, s_warp[i]);
    partial[blockIdx.x] = b;
  }
}

__global__ void k_mtp_lmhead_argmax_bf16(const uint16_t *w, const uint32_t *lut,
                                         const uint16_t *h_bf16,
                                         const uint32_t *meta,
                                         const DevStepParams *sp,
                                         uint32_t n_rows, Pick *partial) {
  __shared__ Pick s_warp[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  uint32_t gwid = blockIdx.x * 8u + static_cast<uint32_t>(wid);
  uint32_t stride = gridDim.x * 8u;
  uint32_t bm = sp->use_masked ? sp->ban_mask : 0u;

  Pick best = {-CUDART_INF_F, UINT32_MAX};
  for (uint32_t r = gwid; r < n_rows; r += stride) {
    float acc = bf16_row_dot(w + static_cast<size_t>(r) * kDim, h_bf16, kDim,
                             lane);
    if (lane == 0) {
      uint32_t real_tok = lut ? __ldg(lut + r) : r;
      if (isfinite(acc)) {
        if (bm == 0u || !meta || (__ldg(meta + real_tok) & bm) == 0u) {
          Pick p = {acc, real_tok};
          best = pick_better(best, p);
        }
      }
    }
  }
  if (lane == 0)
    s_warp[wid] = best;
  __syncthreads();
  if (threadIdx.x == 0u) {
    Pick b = s_warp[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      b = pick_better(b, s_warp[i]);
    partial[blockIdx.x] = b;
  }
}

__global__ void k_mtp_lmhead_reduce_to_slot(const Pick *partial,
                                            uint32_t *draft_ids,
                                            uint32_t step_s) {
  __shared__ Pick buf[256];
  uint32_t tid = threadIdx.x;
  buf[tid] = pick_better(partial[tid], partial[tid + 256u]);
  for (int s = 128; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < static_cast<uint32_t>(s))
      buf[tid] = pick_better(buf[tid], buf[tid + s]);
  }
  if (tid == 0u) {
    uint32_t tok = buf[0].token;
    draft_ids[step_s] = (tok == UINT32_MAX) ? 0u : tok;
  }
}

// ---------------- Multi-Row Register-Tiled GEMV Helpers (0-ULP to W=1) ----------------

__device__ __forceinline__ float dot8_regs_bf16x4(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6,
    float w7, uint4 xv, float acc) {
  acc = fmaf(w0, __uint_as_float((xv.x & 0xffffu) << 16), acc);
  acc = fmaf(w1, __uint_as_float(xv.x & 0xffff0000u), acc);
  acc = fmaf(w2, __uint_as_float((xv.y & 0xffffu) << 16), acc);
  acc = fmaf(w3, __uint_as_float(xv.y & 0xffff0000u), acc);
  acc = fmaf(w4, __uint_as_float((xv.z & 0xffffu) << 16), acc);
  acc = fmaf(w5, __uint_as_float(xv.z & 0xffff0000u), acc);
  acc = fmaf(w6, __uint_as_float((xv.w & 0xffffu) << 16), acc);
  acc = fmaf(w7, __uint_as_float(xv.w & 0xffff0000u), acc);
  return acc;
}

template <int R>
__device__ __forceinline__ void
fp8_row_dot_multi(const uint8_t *w_row, float row_scale, const uint16_t *x_bf16,
                  uint32_t x_stride, uint32_t n, int lane, float out[R]) {
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.0f;

  uint32_t j = 0;
  for (; j + 512u <= n; j += 512u) {
    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(w_row + j) + lane);
    float2 f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x & 0xffffu));
    float2 f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x >> 16));
    float2 f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y & 0xffffu));
    float2 f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y >> 16));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 *xp = reinterpret_cast<const uint4 *>(
                            x_bf16 + static_cast<size_t>(r) * x_stride + j) +
                        (lane << 1);
      acc[r] = dot8_regs_bf16x4(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                __ldg(xp + 0), acc[r]);
    }
    f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z & 0xffffu));
    f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z >> 16));
    f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w & 0xffffu));
    f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w >> 16));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 *xp = reinterpret_cast<const uint4 *>(
                            x_bf16 + static_cast<size_t>(r) * x_stride + j) +
                        (lane << 1);
      acc[r] = dot8_regs_bf16x4(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                __ldg(xp + 1), acc[r]);
    }
  }
  for (; j + 256u <= n; j += 256u) {
    uint2 wv = __ldg(reinterpret_cast<const uint2 *>(w_row + j) + lane);
    float2 f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x & 0xffffu));
    float2 f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x >> 16));
    float2 f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y & 0xffffu));
    float2 f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y >> 16));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4 *>(
                           x_bf16 + static_cast<size_t>(r) * x_stride + j) +
                       lane);
      acc[r] = dot8_regs_bf16x4(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                xv, acc[r]);
    }
  }
  for (; j < n; j += 32u) {
    float wv = fp8_e4m3_to_f32(__ldg(w_row + j + lane));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float xv = bf16_to_f32(
          __ldg(x_bf16 + static_cast<size_t>(r) * x_stride + j + lane));
      acc[r] = fmaf(wv, xv, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
    out[r] = warp_sum_f32(acc[r]) * row_scale;
}

template <int R>
__device__ __forceinline__ void
bf16_row_dot_multi(const uint16_t *w_row, const uint16_t *x_bf16,
                   uint32_t x_stride, uint32_t n, int lane, float out[R]) {
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.0f;

  uint32_t j = 0;
  for (; j + 256u <= n; j += 256u) {
    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(w_row + j) + lane);
    float w0 = __uint_as_float((wv.x & 0xffffu) << 16);
    float w1 = __uint_as_float(wv.x & 0xffff0000u);
    float w2 = __uint_as_float((wv.y & 0xffffu) << 16);
    float w3 = __uint_as_float(wv.y & 0xffff0000u);
    float w4 = __uint_as_float((wv.z & 0xffffu) << 16);
    float w5 = __uint_as_float(wv.z & 0xffff0000u);
    float w6 = __uint_as_float((wv.w & 0xffffu) << 16);
    float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4 *>(
                           x_bf16 + static_cast<size_t>(r) * x_stride + j) +
                       lane);
      acc[r] = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv, acc[r]);
    }
  }
  for (; j < n; j += 32u) {
    float wv = bf16_to_f32(__ldg(w_row + j + lane));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float xv = bf16_to_f32(
          __ldg(x_bf16 + static_cast<size_t>(r) * x_stride + j + lane));
      acc[r] = fmaf(wv, xv, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
    out[r] = warp_sum_f32(acc[r]);
}

// ---------------- Multi-Token Main-Model Verify Kernels ----------------

__global__ void k_embed_verify(const uint16_t *emb, const DevVerifyParams *p,
                               float *v_x) {
  uint32_t r = blockIdx.y;
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kDim) {
    uint64_t tok = p->tokens[r];
    float v = bf16_to_f32(__ldg(emb + tok * kDim + i));
    float *xr = v_x + static_cast<size_t>(r) * 9216u;
    xr[i] = v;
    xr[kDim + i] = v;
    xr[2u * kDim + i] = v;
  }
}

__global__ void k_combine_verify(const float *v_x, const uint16_t *read_logit,
                                 const uint16_t *norm_w, float *v_y,
                                 uint16_t *v_y_bf16) {
  __shared__ float s_warp[8];
  uint32_t r = blockIdx.x;
  const float *xr = v_x + static_cast<size_t>(r) * 9216u;
  float c0 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 0))));
  float c1 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 1))));
  float c2 = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + 2))));
  float vals[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    uint32_t i = threadIdx.x + k * 256u;
    vals[k] = bf16_round(xr[i] * c0 + xr[kDim + i] * c1 + xr[2u * kDim + i] * c2);
  }
  block_rmsnorm_3072(vals, norm_w, v_y + static_cast<size_t>(r) * kDim,
                     v_y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

__global__ void k_wb_combine_verify(float *v_x, const uint16_t *rate_w,
                                    const uint16_t *keep_w, const float *v_upd,
                                    const uint16_t *read_logit,
                                    const uint16_t *norm_w, float *v_y,
                                    uint16_t *v_y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[9];
  uint32_t r = blockIdx.x;
  if (threadIdx.x < 9u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + k))));
    else if (k < 6u)
      s_c[k] = bf16_round(
          1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 3u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + (k - 6u)))));
  }
  __syncthreads();
  float a0 = s_c[0], a1 = s_c[1], a2 = s_c[2];
  float b0 = s_c[3], b1 = s_c[4], b2 = s_c[5];
  float c0 = s_c[6], c1 = s_c[7], c2 = s_c[8];

  float *xr = v_x + static_cast<size_t>(r) * 9216u;
  float4 *x0_4 = reinterpret_cast<float4 *>(xr);
  float4 *x1_4 = reinterpret_cast<float4 *>(xr + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(xr + 2u * kDim);
  const float4 *u4 =
      reinterpret_cast<const float4 *>(v_upd + static_cast<size_t>(r) * kDim);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 u = u4[i4];
    float4 p0 = x0_4[i4], p1 = x1_4[i4], p2 = x2_4[i4];
    float4 n0 = make_float4(
        bf16_round(b0 * p0.x + a0 * u.x), bf16_round(b0 * p0.y + a0 * u.y),
        bf16_round(b0 * p0.z + a0 * u.z), bf16_round(b0 * p0.w + a0 * u.w));
    float4 n1 = make_float4(
        bf16_round(b1 * p1.x + a1 * u.x), bf16_round(b1 * p1.y + a1 * u.y),
        bf16_round(b1 * p1.z + a1 * u.z), bf16_round(b1 * p1.w + a1 * u.w));
    float4 n2 = make_float4(
        bf16_round(b2 * p2.x + a2 * u.x), bf16_round(b2 * p2.y + a2 * u.y),
        bf16_round(b2 * p2.z + a2 * u.z), bf16_round(b2 * p2.w + a2 * u.w));
    x0_4[i4] = n0;
    x1_4[i4] = n1;
    x2_4[i4] = n2;
    vals[k] = make_float4(bf16_round(n0.x * c0 + n1.x * c1 + n2.x * c2),
                          bf16_round(n0.y * c0 + n1.y * c1 + n2.y * c2),
                          bf16_round(n0.z * c0 + n1.z * c1 + n2.z * c2),
                          bf16_round(n0.w * c0 + n1.w * c1 + n2.w * c2));
  }
  block_rmsnorm_3072_vec4(vals, norm_w,
                          v_y ? (v_y + static_cast<size_t>(r) * kDim) : nullptr,
                          v_y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

__global__ void k_wb_add_combine_verify(float *v_x, const uint16_t *rate_w,
                                        const uint16_t *keep_w,
                                        const float *v_ua, const float *v_ub,
                                        const uint16_t *read_logit,
                                        const uint16_t *norm_w, float *v_y,
                                        uint16_t *v_y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[9];
  uint32_t r = blockIdx.x;
  if (threadIdx.x < 9u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + k))));
    else if (k < 6u)
      s_c[k] = bf16_round(
          1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 3u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(read_logit + (k - 6u)))));
  }
  __syncthreads();
  float a0 = s_c[0], a1 = s_c[1], a2 = s_c[2];
  float b0 = s_c[3], b1 = s_c[4], b2 = s_c[5];
  float c0 = s_c[6], c1 = s_c[7], c2 = s_c[8];

  float *xr = v_x + static_cast<size_t>(r) * 9216u;
  float4 *x0_4 = reinterpret_cast<float4 *>(xr);
  float4 *x1_4 = reinterpret_cast<float4 *>(xr + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(xr + 2u * kDim);
  const float4 *ua4 =
      reinterpret_cast<const float4 *>(v_ua + static_cast<size_t>(r) * kDim);
  const float4 *ub4 =
      reinterpret_cast<const float4 *>(v_ub + static_cast<size_t>(r) * kDim);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 ua = ua4[i4], ub = ub4[i4];
    float4 u = make_float4(bf16_round(ua.x + ub.x), bf16_round(ua.y + ub.y),
                           bf16_round(ua.z + ub.z), bf16_round(ua.w + ub.w));
    float4 p0 = x0_4[i4], p1 = x1_4[i4], p2 = x2_4[i4];
    float4 n0 = make_float4(
        bf16_round(b0 * p0.x + a0 * u.x), bf16_round(b0 * p0.y + a0 * u.y),
        bf16_round(b0 * p0.z + a0 * u.z), bf16_round(b0 * p0.w + a0 * u.w));
    float4 n1 = make_float4(
        bf16_round(b1 * p1.x + a1 * u.x), bf16_round(b1 * p1.y + a1 * u.y),
        bf16_round(b1 * p1.z + a1 * u.z), bf16_round(b1 * p1.w + a1 * u.w));
    float4 n2 = make_float4(
        bf16_round(b2 * p2.x + a2 * u.x), bf16_round(b2 * p2.y + a2 * u.y),
        bf16_round(b2 * p2.z + a2 * u.z), bf16_round(b2 * p2.w + a2 * u.w));
    x0_4[i4] = n0;
    x1_4[i4] = n1;
    x2_4[i4] = n2;
    vals[k] = make_float4(bf16_round(n0.x * c0 + n1.x * c1 + n2.x * c2),
                          bf16_round(n0.y * c0 + n1.y * c1 + n2.y * c2),
                          bf16_round(n0.z * c0 + n1.z * c1 + n2.z * c2),
                          bf16_round(n0.w * c0 + n1.w * c1 + n2.w * c2));
  }
  block_rmsnorm_3072_vec4(vals, norm_w,
                          v_y ? (v_y + static_cast<size_t>(r) * kDim) : nullptr,
                          v_y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

__global__ void k_wb_combine2_verify(
    float *v_x, const uint16_t *sc_rl, const uint16_t *sc_nw, float *v_sc,
    uint16_t *v_sc_bf16, const uint16_t *rate_w, const uint16_t *keep_w,
    const float *v_upd, const uint16_t *y_rl, const uint16_t *y_nw, float *v_y,
    uint16_t *v_y_bf16) {
  __shared__ float s_warp[8];
  __shared__ float s_c[12];
  uint32_t r = blockIdx.x;
  if (threadIdx.x < 12u) {
    uint32_t k = threadIdx.x;
    if (k < 3u)
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(sc_rl + k))));
    else if (k < 6u)
      s_c[k] =
          bf16_round(2.0f * d_sigmoid(bf16_to_f32(__ldg(rate_w + (k - 3u)))));
    else if (k < 9u)
      s_c[k] = bf16_round(
          1.0f - 0.1f * d_sigmoid(-bf16_to_f32(__ldg(keep_w + (k - 6u)))));
    else
      s_c[k] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(y_rl + (k - 9u)))));
  }
  __syncthreads();
  float s0 = s_c[0], s1 = s_c[1], s2 = s_c[2];
  float a0 = s_c[3], a1 = s_c[4], a2 = s_c[5];
  float b0 = s_c[6], b1 = s_c[7], b2 = s_c[8];
  float c0 = s_c[9], c1 = s_c[10], c2 = s_c[11];

  float *xr = v_x + static_cast<size_t>(r) * 9216u;
  float4 *x0_4 = reinterpret_cast<float4 *>(xr);
  float4 *x1_4 = reinterpret_cast<float4 *>(xr + kDim);
  float4 *x2_4 = reinterpret_cast<float4 *>(xr + 2u * kDim);
  const float4 *u4 =
      reinterpret_cast<const float4 *>(v_upd + static_cast<size_t>(r) * kDim);
  float4 sc_vals[3], y_vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    uint32_t i4 = threadIdx.x + k * 256u;
    float4 ox0 = x0_4[i4], ox1 = x1_4[i4], ox2 = x2_4[i4];
    sc_vals[k] = make_float4(bf16_round(ox0.x * s0 + ox1.x * s1 + ox2.x * s2),
                             bf16_round(ox0.y * s0 + ox1.y * s1 + ox2.y * s2),
                             bf16_round(ox0.z * s0 + ox1.z * s1 + ox2.z * s2),
                             bf16_round(ox0.w * s0 + ox1.w * s1 + ox2.w * s2));
    float4 u = u4[i4];
    float4 nx0 = make_float4(
        bf16_round(b0 * ox0.x + a0 * u.x), bf16_round(b0 * ox0.y + a0 * u.y),
        bf16_round(b0 * ox0.z + a0 * u.z), bf16_round(b0 * ox0.w + a0 * u.w));
    float4 nx1 = make_float4(
        bf16_round(b1 * ox1.x + a1 * u.x), bf16_round(b1 * ox1.y + a1 * u.y),
        bf16_round(b1 * ox1.z + a1 * u.z), bf16_round(b1 * ox1.w + a1 * u.w));
    float4 nx2 = make_float4(
        bf16_round(b2 * ox2.x + a2 * u.x), bf16_round(b2 * ox2.y + a2 * u.y),
        bf16_round(b2 * ox2.z + a2 * u.z), bf16_round(b2 * ox2.w + a2 * u.w));
    x0_4[i4] = nx0;
    x1_4[i4] = nx1;
    x2_4[i4] = nx2;
    y_vals[k] = make_float4(bf16_round(nx0.x * c0 + nx1.x * c1 + nx2.x * c2),
                            bf16_round(nx0.y * c0 + nx1.y * c1 + nx2.y * c2),
                            bf16_round(nx0.z * c0 + nx1.z * c1 + nx2.z * c2),
                            bf16_round(nx0.w * c0 + nx1.w * c1 + nx2.w * c2));
  }
  block_rmsnorm_3072_vec4(sc_vals, sc_nw, v_sc + static_cast<size_t>(r) * kDim,
                          v_sc_bf16 + static_cast<size_t>(r) * kDim, s_warp);
  __syncthreads();
  block_rmsnorm_3072_vec4(y_vals, y_nw, v_y + static_cast<size_t>(r) * kDim,
                          v_y_bf16 + static_cast<size_t>(r) * kDim, s_warp);
}

// Multi-token dense GEMVs (FP8 & BF16, templated on R in 2..5)
template <int R, bool RoundOut>
__global__ void k_mv_fp8_multi(const uint8_t *w, const float *scales,
                               const uint16_t *x_bf16, float *y,
                               uint16_t *y_bf16, uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  fp8_row_dot_multi<R>(w + static_cast<size_t>(row) * n, __ldg(scales + row),
                       x_bf16, n, n, lane, out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float o = RoundOut ? bf16_round(out[r]) : out[r];
      y[static_cast<size_t>(r) * m + row] = o;
      if (y_bf16)
        y_bf16[static_cast<size_t>(r) * m + row] = f32_to_bf16_bits(o);
    }
  }
}

template <int R, bool RoundOut>
__global__ void k_mv_bf16_multi(const uint16_t *w, const uint16_t *x_bf16,
                                float *y, uint16_t *y_bf16, uint32_t m,
                                uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  bf16_row_dot_multi<R>(w + static_cast<size_t>(row) * n, x_bf16, n, n, lane,
                        out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float o = RoundOut ? bf16_round(out[r]) : out[r];
      y[static_cast<size_t>(r) * m + row] = o;
      if (y_bf16)
        y_bf16[static_cast<size_t>(r) * m + row] = f32_to_bf16_bits(o);
    }
  }
}

template <int R>
__global__ void k_mv_fp8_act_multi(const uint8_t *w, const float *scales,
                                   const uint16_t *x_bf16, float *y,
                                   uint16_t *y_bf16, uint32_t m, uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  fp8_row_dot_multi<R>(w + static_cast<size_t>(row) * n, __ldg(scales + row),
                       x_bf16, n, n, lane, out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float h = bf16_round(out[r]);
      float a = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
      float o = bf16_round(a * a);
      y[static_cast<size_t>(r) * m + row] = o;
      if (y_bf16)
        y_bf16[static_cast<size_t>(r) * m + row] = f32_to_bf16_bits(o);
    }
  }
}

template <int R>
__global__ void k_mv_bf16_act_multi(const uint16_t *w, const uint16_t *x_bf16,
                                    float *y, uint16_t *y_bf16, uint32_t m,
                                    uint32_t n) {
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= m)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  bf16_row_dot_multi<R>(w + static_cast<size_t>(row) * n, x_bf16, n, n, lane,
                        out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float h = bf16_round(out[r]);
      float a = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
      float o = bf16_round(a * a);
      y[static_cast<size_t>(r) * m + row] = o;
      if (y_bf16)
        y_bf16[static_cast<size_t>(r) * m + row] = f32_to_bf16_bits(o);
    }
  }
}

template <int R>
__global__ void k_mv_fp8_rec6_multi(
    const uint8_t *wq, const float *sq, const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv, const uint8_t *wb, const float *sb,
    const uint8_t *wd, const float *sd, const uint8_t *wg, const float *sg,
    const uint16_t *x_bf16, float *yq, float *yk, float *yv, float *yb,
    float *yd, float *yg) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 18528u)
    return;
  int lane = threadIdx.x & 31;
  const uint8_t *w_base;
  const float *s_base;
  float *dst;
  uint32_t l_row, d_stride;
  if (g_row < 3072u) {
    l_row = g_row; w_base = wq; s_base = sq; dst = yq; d_stride = 3072u;
  } else if (g_row < 12288u) {
    l_row = g_row - 3072u; w_base = wk; s_base = sk; dst = yk; d_stride = 9216u;
  } else if (g_row < 16896u) {
    l_row = g_row - 12288u; w_base = wv; s_base = sv; dst = yv; d_stride = 4608u;
  } else if (g_row < 18432u) {
    l_row = g_row - 16896u; w_base = wg; s_base = sg; dst = yg; d_stride = 1536u;
  } else if (g_row < 18504u) {
    l_row = g_row - 18432u; w_base = wb; s_base = sb; dst = yb; d_stride = 72u;
  } else {
    l_row = g_row - 18504u; w_base = wd; s_base = sd; dst = yd; d_stride = 24u;
  }
  float out[R];
  fp8_row_dot_multi<R>(w_base + static_cast<size_t>(l_row) * kDim,
                       __ldg(s_base + l_row), x_bf16, kDim, kDim, lane, out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r)
      dst[static_cast<size_t>(r) * d_stride + l_row] = out[r];
  }
}

template <int R>
__global__ void k_mv_bf16_rec6_multi(
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv,
    const uint16_t *wb, const uint16_t *wd, const uint16_t *wg,
    const uint16_t *x_bf16, float *yq, float *yk, float *yv, float *yb,
    float *yd, float *yg) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 18528u)
    return;
  int lane = threadIdx.x & 31;
  const uint16_t *w_base;
  float *dst;
  uint32_t l_row, d_stride;
  if (g_row < 3072u) {
    l_row = g_row; w_base = wq; dst = yq; d_stride = 3072u;
  } else if (g_row < 12288u) {
    l_row = g_row - 3072u; w_base = wk; dst = yk; d_stride = 9216u;
  } else if (g_row < 16896u) {
    l_row = g_row - 12288u; w_base = wv; dst = yv; d_stride = 4608u;
  } else if (g_row < 18432u) {
    l_row = g_row - 16896u; w_base = wg; dst = yg; d_stride = 1536u;
  } else if (g_row < 18504u) {
    l_row = g_row - 18432u; w_base = wb; dst = yb; d_stride = 72u;
  } else {
    l_row = g_row - 18504u; w_base = wd; dst = yd; d_stride = 24u;
  }
  float out[R];
  bf16_row_dot_multi<R>(w_base + static_cast<size_t>(l_row) * kDim, x_bf16,
                        kDim, kDim, lane, out);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r)
      dst[static_cast<size_t>(r) * d_stride + l_row] = out[r];
  }
}

template <int R>
__global__ void k_mv_fp8_attn_ix5_multi(
    const uint8_t *wq, const float *sq, const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv, const uint16_t *wk_ix,
    const uint16_t *ww_ix, const uint16_t *x_bf16, float *yq, float *yk,
    float *yv, float *yk_ix, float *yw_ix) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t max_rows = wk_ix ? 4740u : 4608u;
  if (g_row >= max_rows)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  if (g_row < 4608u) {
    const uint8_t *w_row;
    float sc;
    float *dst;
    uint32_t l_row, d_stride;
    if (g_row < 4096u) {
      l_row = g_row; w_row = wq + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sq + l_row); dst = yq; d_stride = 4096u;
    } else if (g_row < 4352u) {
      l_row = g_row - 4096u; w_row = wk + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sk + l_row); dst = yk; d_stride = 256u;
    } else {
      l_row = g_row - 4352u; w_row = wv + static_cast<size_t>(l_row) * kDim;
      sc = __ldg(sv + l_row); dst = yv; d_stride = 256u;
    }
    fp8_row_dot_multi<R>(w_row, sc, x_bf16, kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        dst[static_cast<size_t>(r) * d_stride + l_row] = bf16_round(out[r]);
    }
  } else if (g_row < 4736u) {
    uint32_t l_row = g_row - 4608u;
    bf16_row_dot_multi<R>(wk_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        yk_ix[static_cast<size_t>(r) * kIxDim + l_row] = out[r];
    }
  } else {
    uint32_t l_row = g_row - 4736u;
    bf16_row_dot_multi<R>(ww_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        yw_ix[static_cast<size_t>(r) * kIxHeads + l_row] = bf16_round(out[r]);
    }
  }
}

template <int R>
__global__ void k_mv_bf16_attn_ix5_multi(
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv,
    const uint16_t *wk_ix, const uint16_t *ww_ix, const uint16_t *x_bf16,
    float *yq, float *yk, float *yv, float *yk_ix, float *yw_ix) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t max_rows = wk_ix ? 4740u : 4608u;
  if (g_row >= max_rows)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  if (g_row < 4608u) {
    const uint16_t *w_row;
    float *dst;
    uint32_t l_row, d_stride;
    if (g_row < 4096u) {
      l_row = g_row; w_row = wq + static_cast<size_t>(l_row) * kDim;
      dst = yq; d_stride = 4096u;
    } else if (g_row < 4352u) {
      l_row = g_row - 4096u; w_row = wk + static_cast<size_t>(l_row) * kDim;
      dst = yk; d_stride = 256u;
    } else {
      l_row = g_row - 4352u; w_row = wv + static_cast<size_t>(l_row) * kDim;
      dst = yv; d_stride = 256u;
    }
    bf16_row_dot_multi<R>(w_row, x_bf16, kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        dst[static_cast<size_t>(r) * d_stride + l_row] = bf16_round(out[r]);
    }
  } else if (g_row < 4736u) {
    uint32_t l_row = g_row - 4608u;
    bf16_row_dot_multi<R>(wk_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        yk_ix[static_cast<size_t>(r) * kIxDim + l_row] = out[r];
    }
  } else {
    uint32_t l_row = g_row - 4736u;
    bf16_row_dot_multi<R>(ww_ix + static_cast<size_t>(l_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        yw_ix[static_cast<size_t>(r) * kIxHeads + l_row] = bf16_round(out[r]);
    }
  }
}

template <int R>
__global__ void k_mv_mixed_moe2_multi(const uint16_t *w_gate,
                                      const uint8_t *w_down,
                                      const float *s_down,
                                      const uint16_t *x_bf16, float *y_gate,
                                      float *y_low, uint16_t *y_low_bf16) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 1280u)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  if (g_row < 512u) {
    bf16_row_dot_multi<R>(w_gate + static_cast<size_t>(g_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        y_gate[static_cast<size_t>(r) * 512u + g_row] = out[r];
    }
  } else {
    uint32_t l_row = g_row - 512u;
    fp8_row_dot_multi<R>(w_down + static_cast<size_t>(l_row) * kDim,
                         __ldg(s_down + l_row), x_bf16, kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        y_low[static_cast<size_t>(r) * 768u + l_row] = out[r];
        y_low_bf16[static_cast<size_t>(r) * 768u + l_row] =
            f32_to_bf16_bits(out[r]);
      }
    }
  }
}

template <int R>
__global__ void k_mv_bf16_moe2_multi(const uint16_t *w_gate,
                                     const uint16_t *w_down,
                                     const uint16_t *x_bf16, float *y_gate,
                                     float *y_low, uint16_t *y_low_bf16) {
  uint32_t g_row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (g_row >= 1280u)
    return;
  int lane = threadIdx.x & 31;
  float out[R];
  if (g_row < 512u) {
    bf16_row_dot_multi<R>(w_gate + static_cast<size_t>(g_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        y_gate[static_cast<size_t>(r) * 512u + g_row] = out[r];
    }
  } else {
    uint32_t l_row = g_row - 512u;
    bf16_row_dot_multi<R>(w_down + static_cast<size_t>(l_row) * kDim, x_bf16,
                          kDim, kDim, lane, out);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        y_low[static_cast<size_t>(r) * 768u + l_row] = out[r];
        y_low_bf16[static_cast<size_t>(r) * 768u + l_row] =
            f32_to_bf16_bits(out[r]);
      }
    }
  }
}

// ---------------- GDP3 Read-Only Verify & 32-Layer Parallel Commit ----------------

__device__ __forceinline__ void
conv_norm_128_verify(const float *history, const uint16_t *w, float *x_multi,
                     uint16_t *raw_save, float *kv_save, uint32_t n, uint32_t i,
                     uint32_t norm_mode, uint32_t R) {
  __shared__ float s_warp[4];
  uint32_t tid = threadIdx.x;
  int lane = tid & 31;
  int wid = tid >> 5;
  float h0 = history[i];
  float h1 = history[n + i];
  float h2 = history[2u * n + i];
  float w0 = bf16_to_f32(__ldg(w + 4u * i + 0u));
  float w1 = bf16_to_f32(__ldg(w + 4u * i + 1u));
  float w2 = bf16_to_f32(__ldg(w + 4u * i + 2u));
  float w3 = bf16_to_f32(__ldg(w + 4u * i + 3u));

  for (uint32_t r = 0; r < R; ++r) {
    float now = bf16_round(x_multi[static_cast<size_t>(r) * n + i]);
    raw_save[static_cast<size_t>(r) * n + i] = f32_to_bf16_bits(now);
    float z = h0 * w0 + h1 * w1 + h2 * w2 + now * w3;
    h0 = h1;
    h1 = h2;
    h2 = now;
    float val = bf16_round(z * d_sigmoid(z));
    if (norm_mode == 0u) {
      x_multi[static_cast<size_t>(r) * n + i] = val;
      if (kv_save)
        kv_save[static_cast<size_t>(r) * n + i] = val;
    } else {
      float ss = warp_sum_f32(val * val);
      if (lane == 0)
        s_warp[wid] = ss;
      __syncthreads();
      float total = warp_sum_f32((lane < 4) ? s_warp[lane] : 0.0f);
      if (tid == 0u) {
        float scale = (norm_mode == 1u) ? (1.0f / sqrtf(128.0f)) : 1.0f;
        s_warp[0] = scale / sqrtf(1e-6f + total);
      }
      __syncthreads();
      float out = val * s_warp[0];
      x_multi[static_cast<size_t>(r) * n + i] = out;
      if (kv_save)
        kv_save[static_cast<size_t>(r) * n + i] = out;
      __syncthreads();
    }
  }
}

__global__ void k_conv_norm_qkv_verify(const float *rec_hist,
                                       const uint16_t *wq, const uint16_t *wk,
                                       const uint16_t *wv, float *xq, float *xk,
                                       float *xv, uint16_t *raw_qkv,
                                       float *save_k, float *save_v,
                                       uint32_t R) {
  uint32_t b = blockIdx.x;
  if (b < 24u) {
    conv_norm_128_verify(rec_hist, wq, xq, raw_qkv, nullptr, 3072u,
                         b * 128u + threadIdx.x, 1u, R);
  } else if (b < 96u) {
    conv_norm_128_verify(rec_hist + 9216u, wk, xk,
                         raw_qkv + static_cast<size_t>(kVerifyMax) * 3072u,
                         save_k, 9216u, (b - 24u) * 128u + threadIdx.x, 2u, R);
  } else {
    conv_norm_128_verify(
        rec_hist + 36864u, wv, xv,
        raw_qkv + static_cast<size_t>(kVerifyMax) * 12288u, save_v, 4608u,
        (b - 96u) * 128u + threadIdx.x, 0u, R);
  }
}

__global__ void k_delta_verify(const float *state, const float *q,
                               const float *k, const float *v,
                               const float *beta_in, const float *decay_in,
                               const uint16_t *a_log_w,
                               const uint16_t *dt_bias_w, float *y,
                               float *save_beta, float *save_decay,
                               uint32_t R) {
  int lane = threadIdx.x & 31;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int h = col >> 6;
  int vc = col & 63;

  float a_log = bf16_to_f32(__ldg(a_log_w + h));
  float dt_bias = bf16_to_f32(__ldg(dt_bias_w + h));
  const float4 *st4 = reinterpret_cast<const float4 *>(state + col * 128);
  float4 a = st4[lane];

  for (uint32_t t = 0; t < R; ++t) {
    float dec_raw = decay_in[t * 24u + h];
    float d_val = expf(-expf(a_log) * d_softplus(bf16_round(dec_raw) + dt_bias));
    if (vc == 0 && lane == 0)
      save_decay[t * 24u + h] = d_val;
    a.x *= d_val;
    a.y *= d_val;
    a.z *= d_val;
    a.w *= d_val;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      int m = h * 3 + r;
      float beta = d_sigmoid(bf16_round(beta_in[t * 72u + m]));
      if (vc == 0 && lane == 0)
        save_beta[t * 72u + m] = beta;
      float4 key = __ldg(reinterpret_cast<const float4 *>(
                             k + static_cast<size_t>(t) * 9216u + m * 128) +
                         lane);
      float pred =
          fmaf(key.x, a.x, fmaf(key.y, a.y, fmaf(key.z, a.z, key.w * a.w)));
      float delta =
          beta * (v[static_cast<size_t>(t) * 4608u + m * 64 + vc] -
                  warp_sum_f32(pred));
      a.x = fmaf(key.x, delta, a.x);
      a.y = fmaf(key.y, delta, a.y);
      a.z = fmaf(key.z, delta, a.z);
      a.w = fmaf(key.w, delta, a.w);
    }
    float4 qv = __ldg(reinterpret_cast<const float4 *>(
                          q + static_cast<size_t>(t) * 3072u + h * 128) +
                      lane);
    float z = fmaf(qv.x, a.x, fmaf(qv.y, a.y, fmaf(qv.z, a.z, qv.w * a.w)));
    z = warp_sum_f32(z);
    if (lane == 0)
      y[static_cast<size_t>(t) * 1536u + col] = z;
  }
}

__global__ void k_gated_head_norm_verify(float *y, uint16_t *y_bf16,
                                         const float *gate, const uint16_t *w) {
  __shared__ float s_warp[2];
  uint32_t r = blockIdx.y;
  uint32_t tid = threadIdx.x;
  uint32_t idx = blockIdx.x * 64u + tid;
  float *yr = y + static_cast<size_t>(r) * 1536u;
  uint16_t *ybr = y_bf16 + static_cast<size_t>(r) * 1536u;
  const float *gr = gate + static_cast<size_t>(r) * 1536u;
  float gz = bf16_round(gr[idx]);
  float val = bf16_round(yr[idx]) * (gz * d_sigmoid(gz));
  float ss = warp_sum_f32(val * val);
  int lane = tid & 31;
  int wid = tid >> 5;
  if (lane == 0)
    s_warp[wid] = ss;
  __syncthreads();
  if (tid == 0u)
    s_warp[0] = 1.0f / sqrtf((s_warp[0] + s_warp[1]) / 64.0f + 1e-5f);
  __syncthreads();
  float out = bf16_round(val * s_warp[0] * bf16_to_f32(__ldg(w + idx)));
  yr[idx] = out;
  ybr[idx] = f32_to_bf16_bits(out);
}

// Parallel 32-layer GDP3 state commit for accept_n in 1..kVerifyMax
__global__ void k_gdp_commit_all(float *d_rec_state, const float *v_rec_k,
                                 const float *v_rec_v, const float *v_rec_beta,
                                 const float *v_rec_decay, uint32_t accept_n) {
  uint32_t rec_idx = blockIdx.y;
  int lane = threadIdx.x & 31;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int h = col >> 6;
  int vc = col & 63;

  float *st = d_rec_state + static_cast<size_t>(rec_idx) * kStride + kHistory;
  const float *kl = v_rec_k + static_cast<size_t>(rec_idx) * kVerifyMax * 9216u;
  const float *vl = v_rec_v + static_cast<size_t>(rec_idx) * kVerifyMax * 4608u;
  const float *bl =
      v_rec_beta + static_cast<size_t>(rec_idx) * kVerifyMax * 72u;
  const float *dl =
      v_rec_decay + static_cast<size_t>(rec_idx) * kVerifyMax * 24u;

  float4 *st4 = reinterpret_cast<float4 *>(st + col * 128);
  float4 a = st4[lane];
  for (uint32_t t = 0; t < accept_n; ++t) {
    float d_val = dl[t * 24u + h];
    a.x *= d_val;
    a.y *= d_val;
    a.z *= d_val;
    a.w *= d_val;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      int m = h * 3 + r;
      float beta = bl[t * 72u + m];
      float4 key = __ldg(reinterpret_cast<const float4 *>(
                             kl + static_cast<size_t>(t) * 9216u + m * 128) +
                         lane);
      float pred =
          fmaf(key.x, a.x, fmaf(key.y, a.y, fmaf(key.z, a.z, key.w * a.w)));
      float delta =
          beta * (vl[static_cast<size_t>(t) * 4608u + m * 64 + vc] -
                  warp_sum_f32(pred));
      a.x = fmaf(key.x, delta, a.x);
      a.y = fmaf(key.y, delta, a.y);
      a.z = fmaf(key.z, delta, a.z);
      a.w = fmaf(key.w, delta, a.w);
    }
  }
  st4[lane] = a;
}

__global__ void k_conv_commit_all(float *d_rec_state, const uint16_t *v_conv_raw,
                                  uint32_t accept_n) {
  uint32_t rec_idx = blockIdx.y;
  uint32_t b = blockIdx.x;
  float *rec_hist = d_rec_state + static_cast<size_t>(rec_idx) * kStride;
  const uint16_t *raw_l =
      v_conv_raw + static_cast<size_t>(rec_idx) * kVerifyMax * 16896u;

  float *hist;
  const uint16_t *raw_p;
  uint32_t n, i;
  if (b < 24u) {
    hist = rec_hist;
    raw_p = raw_l;
    n = 3072u;
    i = b * 128u + threadIdx.x;
  } else if (b < 96u) {
    hist = rec_hist + 9216u;
    raw_p = raw_l + static_cast<size_t>(kVerifyMax) * 3072u;
    n = 9216u;
    i = (b - 24u) * 128u + threadIdx.x;
  } else {
    hist = rec_hist + 36864u;
    raw_p = raw_l + static_cast<size_t>(kVerifyMax) * 12288u;
    n = 4608u;
    i = (b - 96u) * 128u + threadIdx.x;
  }
  float h0 = hist[i];
  float h1 = hist[n + i];
  float h2 = hist[2u * n + i];
  for (uint32_t t = 0; t < accept_n; ++t) {
    float now = bf16_to_f32(raw_p[static_cast<size_t>(t) * n + i]);
    h0 = h1;
    h1 = h2;
    h2 = now;
  }
  hist[i] = h0;
  hist[n + i] = h1;
  hist[2u * n + i] = h2;
}

// ---------------- Multi-Token Attention + DSA Verify Kernels ----------------

__global__ void k_kv_ix_write_verify(uint16_t *kv_cache,
                                     const DevVerifyParams *p, const float *k,
                                     const float *v, const float *ix_k_raw,
                                     const uint16_t *ln_w, const uint16_t *ln_b,
                                     uint16_t *ix_cache) {
  uint32_t r = blockIdx.x;
  uint32_t pos = p->pos + r;
  uint16_t *kv_dst = kv_cache + static_cast<size_t>(pos) * d_kv_words;
  uint16_t *ix_dst =
      ix_cache ? (ix_cache + static_cast<size_t>(pos) * kIxDim) : nullptr;
  kv_ix_write_row(kv_dst, k + static_cast<size_t>(r) * 256u,
                  v + static_cast<size_t>(r) * 256u,
                  ix_k_raw ? (ix_k_raw + static_cast<size_t>(r) * kIxDim)
                           : nullptr,
                  ln_w, ln_b, ix_dst);
}

__global__ void k_ix_q_norm_verify(const float *y, const DevVerifyParams *p,
                                   const uint16_t *ln_w, const uint16_t *ln_b,
                                   uint16_t *qn_bf16) {
  uint32_t r = blockIdx.x;
  if (p->pos + r < kDsaTopK)
    return;
  __shared__ float s_red[8];
  layernorm_3072_bf16(y + static_cast<size_t>(r) * kDim, ln_w, ln_b,
                      qn_bf16 + static_cast<size_t>(r) * kDim, s_red);
}

__global__ void k_mv_bf16_ix_q_verify(const uint16_t *wq_b,
                                      const uint16_t *qn_bf16,
                                      const DevVerifyParams *p, float *q_ix) {
  uint32_t r = blockIdx.y;
  if (p->pos + r < kDsaTopK)
    return;
  uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= kIxHeads * kIxDim)
    return;
  int lane = threadIdx.x & 31;
  float acc = bf16_row_dot(wq_b + static_cast<size_t>(row) * kDim,
                           qn_bf16 + static_cast<size_t>(r) * kDim, kDim, lane);
  if (lane == 0)
    q_ix[static_cast<size_t>(r) * (kIxHeads * kIxDim) + row] = bf16_round(acc);
}

__global__ void k_ix_scores_verify(const float *q_ix, const float *w_ix,
                                   const uint16_t *ix_cache,
                                   const DevVerifyParams *p, float *scores,
                                   uint32_t score_stride) {
  uint32_t r = blockIdx.y;
  uint32_t pos = p->pos + r;
  if (pos < kDsaTopK)
    return;
  __shared__ float s_q[kIxHeads * kIxDim];
  __shared__ float s_w[kIxHeads];
  uint32_t tid = threadIdx.x;
  const float *qr = q_ix + static_cast<size_t>(r) * (kIxHeads * kIxDim);
  const float *wr = w_ix + static_cast<size_t>(r) * kIxHeads;
  float *sr = scores + static_cast<size_t>(r) * score_stride;
  for (uint32_t i = tid; i < kIxHeads * kIxDim; i += 128u)
    s_q[i] = qr[i];
  if (tid < kIxHeads)
    s_w[tid] = wr[tid] * kIxWScale;
  __syncthreads();

  uint32_t c_end = pos + 1u;
  int lane = tid & 31;
  uint32_t gwid = blockIdx.x * 4u + (tid >> 5);
  uint32_t stride = gridDim.x * 4u;
  for (uint32_t j = gwid; j < c_end; j += stride) {
    float sc =
        ix_score_warp(s_q, s_w, ix_cache + static_cast<size_t>(j) * kIxDim, lane);
    if (lane == 0)
      sr[j] = sc;
  }
}

__global__ void k_ix_topk_verify(const float *scores, uint32_t score_stride,
                                 const DevVerifyParams *p, uint32_t *topk_idx) {
  uint32_t r = blockIdx.x;
  uint32_t pos = p->pos + r;
  if (pos < kDsaTopK)
    return;
  ix_topk_2048_1024t(scores + static_cast<size_t>(r) * score_stride, pos + 1u,
                     topk_idx + static_cast<size_t>(r) * kDsaTopK);
}

__global__ void k_attn_verify_split(const uint16_t *kv_cache,
                                    const DevVerifyParams *p,
                                    const uint32_t *topk_idx,
                                    uint32_t use_sparse, const float *q,
                                    float *split_out, float2 *split_ml) {
  uint32_t r = blockIdx.z;
  uint32_t pos = p->pos + r;
  const uint32_t *tr =
      topk_idx ? (topk_idx + static_cast<size_t>(r) * kDsaTopK) : nullptr;
  attn_decode_split_body(
      kv_cache, pos, tr, use_sparse != 0u, q + static_cast<size_t>(r) * 4096u,
      split_out + static_cast<size_t>(r) * 16u * kAttnSplits * 256u,
      split_ml + static_cast<size_t>(r) * 16u * kAttnSplits);
}

__global__ void k_attn_verify_reduce(const float *split_out,
                                     const float2 *split_ml, float *y,
                                     uint16_t *y_bf16) {
  __shared__ float s_scale[kAttnSplits];
  __shared__ float s_inv_denom;
  uint32_t h = blockIdx.x;
  uint32_t r = blockIdx.y;
  uint32_t tid = threadIdx.x;
  const float2 *ml_r = split_ml + static_cast<size_t>(r) * 16u * kAttnSplits;
  const float *so_r =
      split_out + static_cast<size_t>(r) * 16u * kAttnSplits * 256u;

  if (tid < kAttnSplits) {
    float2 ml = ml_r[h * kAttnSplits + tid];
    float gmax = warp_max_f32(ml.x);
    float sc = (ml.y > 0.0f) ? expf(ml.x - gmax) : 0.0f;
    float denom = warp_sum_f32(ml.y * sc);
    s_scale[tid] = sc;
    if (tid == 0u)
      s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  const float *head_out = so_r + static_cast<size_t>(h * kAttnSplits) * 256u + tid;
#pragma unroll
  for (uint32_t s = 0u; s < kAttnSplits; ++s) {
    float sc = s_scale[s];
    if (sc != 0.0f)
      acc = fmaf(sc, head_out[static_cast<size_t>(s) * 256u], acc);
  }
  float out = acc * s_inv_denom;
  y[static_cast<size_t>(r) * 4096u + h * 256u + tid] = out;
  y_bf16[static_cast<size_t>(r) * 4096u + h * 256u + tid] =
      f32_to_bf16_bits(out);
}

// ---------------- Grouped Register-Only MXFP4 MoE Verify (0-ULP to W=1) ----------------

// Fast 4-warp register top-10 router for multi-token verify (1 CTA of 128 threads per token).
__global__ void k_route_topk10_verify(const float *logits_batch,
                                      const float *bias,
                                      uint32_t *ids_batch,
                                      float *mass_batch) {
  __shared__ float s_wval[4];
  __shared__ uint32_t s_widx[4];
  __shared__ float s_wp[4];
  __shared__ uint32_t s_win_id;
  uint32_t t = blockIdx.x;
  const float *logits = logits_batch + static_cast<size_t>(t) * 512u;
  uint32_t *ids_out = ids_batch + static_cast<size_t>(t) * 10u;
  float *mass_out = mass_batch + static_cast<size_t>(t) * 10u;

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

// Parallel 512-thread CTA expert grouping (1 thread per expert ID 0..511, 0 bank conflicts).
__global__ void k_moe_verify_group(const uint32_t *expert_ids, uint32_t P,
                                   UniqueExpert *unique_out,
                                   uint32_t *num_unique_out) {
  __shared__ uint16_t s_eids[kVerifyMax * 10];
  __shared__ uint32_t s_wcnt[16];
  uint32_t eid = threadIdx.x; // 0..511
  if (eid < P)
    s_eids[eid] = static_cast<uint16_t>(expert_ids[eid]);
  __syncthreads();

  uint64_t toks_p = 0ULL;
  uint64_t pairs_p = 0ULL;
  uint32_t c = 0u;
  for (uint32_t p = 0u; p < P; ++p) {
    if (static_cast<uint32_t>(s_eids[p]) == eid && c < kVerifyMax) {
      toks_p |= (static_cast<uint64_t>(p / 10u) << (c * 8u));
      pairs_p |= (static_cast<uint64_t>(p) << (c * 8u));
      ++c;
    }
  }
  int lane = static_cast<int>(eid & 31u);
  uint32_t wid = eid >> 5;
  uint32_t mask = __ballot_sync(0xffffffffu, c > 0u);
  if (lane == 0)
    s_wcnt[wid] = __popc(mask);
  __syncthreads();
  if (wid == 0u) {
    uint32_t w = (lane < 16) ? s_wcnt[lane] : 0u;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, w, d);
      if (lane >= d)
        w += n;
    }
    if (lane < 16)
      s_wcnt[lane] = w;
  }
  __syncthreads();
  if (eid == 0u)
    *num_unique_out = s_wcnt[15];
  if (c > 0u) {
    uint32_t pre = (wid > 0u) ? s_wcnt[wid - 1u] : 0u;
    uint32_t lmask = (1u << lane) - 1u;
    uint32_t slot = pre + __popc(mask & lmask);
    UniqueExpert ue;
    ue.eid = eid;
    ue.count = c;
#pragma unroll
    for (uint32_t k = 0u; k < kVerifyMax; ++k) {
      ue.tok[k] = static_cast<uint8_t>((toks_p >> (k * 8u)) & 0xffu);
      ue.pair[k] = static_cast<uint8_t>((pairs_p >> (k * 8u)) & 0xffu);
    }
    unique_out[slot] = ue;
  }
}

__device__ __forceinline__ void mxfp4_decode8_shfl(
    uint32_t p, uint8_t sb, float lut, float &w0, float &w1, float &w2,
    float &w3, float &w4, float &w5, float &w6, float &w7) {
  float m0 = __shfl_sync(0xffffffffu, lut, static_cast<int>(p & 15u));
  float m1 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 4) & 15u));
  float m2 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 8) & 15u));
  float m3 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 12) & 15u));
  float m4 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 16) & 15u));
  float m5 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 20) & 15u));
  float m6 = __shfl_sync(0xffffffffu, lut, static_cast<int>((p >> 24) & 15u));
  float m7 = __shfl_sync(0xffffffffu, lut, static_cast<int>(p >> 28));
  if (__builtin_expect((uint32_t)(sb - 2) <= 250u, 1)) {
    float sc = __uint_as_float(static_cast<uint32_t>(sb) << 23);
    w0 = m0 * sc; w1 = m1 * sc; w2 = m2 * sc; w3 = m3 * sc;
    w4 = m4 * sc; w5 = m5 * sc; w6 = m6 * sc; w7 = m7 * sc;
  } else {
    w0 = mxfp4_decode_f32(p & 15u, sb);
    w1 = mxfp4_decode_f32((p >> 4) & 15u, sb);
    w2 = mxfp4_decode_f32((p >> 8) & 15u, sb);
    w3 = mxfp4_decode_f32((p >> 12) & 15u, sb);
    w4 = mxfp4_decode_f32((p >> 16) & 15u, sb);
    w5 = mxfp4_decode_f32((p >> 20) & 15u, sb);
    w6 = mxfp4_decode_f32((p >> 24) & 15u, sb);
    w7 = mxfp4_decode_f32(p >> 28, sb);
  }
}

template <int C>
__device__ __forceinline__ void mxfp4_row_dot_multi_cnt(
    const uint32_t *w32, const uint8_t *s_row, const uint4 *const xs[C],
    uint32_t nb, int lane, float lut, float out[C]) {
  float a[C];
#pragma unroll
  for (int c = 0; c < C; ++c)
    a[c] = 0.0f;
  for (uint32_t b = 0u; b < nb; ++b) {
    uint32_t p = __ldg(w32 + b * 32u + lane);
    uint8_t sb = __ldg(s_row + b * 8u + (lane >> 2));
    float w0, w1, w2, w3, w4, w5, w6, w7;
    mxfp4_decode8_shfl(p, sb, lut, w0, w1, w2, w3, w4, w5, w6, w7);
#pragma unroll
    for (int c = 0; c < C; ++c)
      a[c] = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7,
                              __ldg(xs[c] + b * 32u + lane), a[c]);
  }
#pragma unroll
  for (int c = 0; c < C; ++c)
    out[c] = warp_sum_f32(a[c]);
}

// 2 rows/warp, 8 warps/CTA (256 threads), specialized cnt==1/2/3/4/5, zero branches in K-loop.
__global__ void k_moe_w1_act_verify(const DevView *bank, uint32_t layer_base,
                                    const UniqueExpert *unique_ex,
                                    const uint32_t *num_unique,
                                    const uint16_t *low_bf16,
                                    uint16_t *h_bf16_out) {
  uint32_t u = blockIdx.y;
  if (u >= *num_unique)
    return;
  uint32_t row0 = (blockIdx.x * 8u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= 4096u)
    return;
  int lane = threadIdx.x & 31;
  const UniqueExpert ue = unique_ex[u];
  uint32_t cnt = ue.count;
  const DevView &w = bank[layer_base + 32u + 2u * ue.eid];
  const uint8_t *w_row0 = w.data + static_cast<size_t>(row0) * 384u;
  const uint8_t *s_row0 = w.scale + static_cast<size_t>(row0) * 24u;

  auto act = [](float s) -> uint16_t {
    float h = bf16_round(s);
    float y = (h > 0.0f) ? bf16_round(16.0f * tanhf(h / 16.0f)) : 0.0f;
    return f32_to_bf16_bits(bf16_round(y * y));
  };

  if (cnt == 1u) {
    const uint16_t *x0 = low_bf16 + static_cast<size_t>(ue.tok[0]) * 768u;
    float s0, s1;
    mxfp4_row_dot2_reg(w_row0, s_row0, w_row0 + 384u, s_row0 + 24u, x0, 768u,
                       lane, s0, s1);
    if (lane == 0) {
      size_t base = static_cast<size_t>(ue.pair[0]) * 4096u + row0;
      h_bf16_out[base] = act(s0);
      h_bf16_out[base + 1u] = act(s1);
    }
    return;
  }

  float lut = mxfp4_lut_lane(lane);
  const uint32_t *w0_32 = reinterpret_cast<const uint32_t *>(w_row0);
  const uint32_t *w1_32 = reinterpret_cast<const uint32_t *>(w_row0 + 384u);
  const uint8_t *s1_row = s_row0 + 24u;
  if (cnt == 2u) {
    const uint4 *x0 = reinterpret_cast<const uint4 *>(
        low_bf16 + static_cast<size_t>(ue.tok[0]) * 768u);
    const uint4 *x1 = reinterpret_cast<const uint4 *>(
        low_bf16 + static_cast<size_t>(ue.tok[1]) * 768u);
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (uint32_t b = 0u; b < 3u; ++b) {
      uint32_t p0 = __ldg(w0_32 + b * 32u + lane);
      uint8_t sb0 = __ldg(s_row0 + b * 8u + (lane >> 2));
      uint32_t p1 = __ldg(w1_32 + b * 32u + lane);
      uint8_t sb1 = __ldg(s1_row + b * 8u + (lane >> 2));
      uint4 xv0 = __ldg(x0 + b * 32u + lane);
      uint4 xv1 = __ldg(x1 + b * 32u + lane);
      float w0, w1, w2, w3, w4, w5, w6, w7;
      mxfp4_decode8_shfl(p0, sb0, lut, w0, w1, w2, w3, w4, w5, w6, w7);
      a00 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, a00);
      a01 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, a01);
      mxfp4_decode8_shfl(p1, sb1, lut, w0, w1, w2, w3, w4, w5, w6, w7);
      a10 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, a10);
      a11 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, a11);
    }
    a00 = warp_sum_f32(a00); a01 = warp_sum_f32(a01);
    a10 = warp_sum_f32(a10); a11 = warp_sum_f32(a11);
    if (lane == 0) {
      size_t b0 = static_cast<size_t>(ue.pair[0]) * 4096u + row0;
      size_t b1 = static_cast<size_t>(ue.pair[1]) * 4096u + row0;
      h_bf16_out[b0] = act(a00); h_bf16_out[b0 + 1u] = act(a10);
      h_bf16_out[b1] = act(a01); h_bf16_out[b1 + 1u] = act(a11);
    }
    return;
  }

  for (uint32_t dr = 0u; dr < 2u; ++dr) {
    const uint32_t *wr = dr ? w1_32 : w0_32;
    const uint8_t *sr = dr ? s1_row : s_row0;
    if (cnt == 3u) {
      const uint4 *xs[3] = {
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[0]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[1]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[2]) * 768u)};
      float o[3];
      mxfp4_row_dot_multi_cnt<3>(wr, sr, xs, 3u, lane, lut, o);
      if (lane == 0) {
        h_bf16_out[static_cast<size_t>(ue.pair[0]) * 4096u + row0 + dr] = act(o[0]);
        h_bf16_out[static_cast<size_t>(ue.pair[1]) * 4096u + row0 + dr] = act(o[1]);
        h_bf16_out[static_cast<size_t>(ue.pair[2]) * 4096u + row0 + dr] = act(o[2]);
      }
    } else if (cnt == 4u) {
      const uint4 *xs[4] = {
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[0]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[1]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[2]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[3]) * 768u)};
      float o[4];
      mxfp4_row_dot_multi_cnt<4>(wr, sr, xs, 3u, lane, lut, o);
      if (lane == 0) {
        h_bf16_out[static_cast<size_t>(ue.pair[0]) * 4096u + row0 + dr] = act(o[0]);
        h_bf16_out[static_cast<size_t>(ue.pair[1]) * 4096u + row0 + dr] = act(o[1]);
        h_bf16_out[static_cast<size_t>(ue.pair[2]) * 4096u + row0 + dr] = act(o[2]);
        h_bf16_out[static_cast<size_t>(ue.pair[3]) * 4096u + row0 + dr] = act(o[3]);
      }
    } else {
      const uint4 *xs[5] = {
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[0]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[1]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[2]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[3]) * 768u),
          reinterpret_cast<const uint4 *>(low_bf16 + static_cast<size_t>(ue.tok[4]) * 768u)};
      float o[5];
      mxfp4_row_dot_multi_cnt<5>(wr, sr, xs, 3u, lane, lut, o);
      if (lane == 0) {
        h_bf16_out[static_cast<size_t>(ue.pair[0]) * 4096u + row0 + dr] = act(o[0]);
        h_bf16_out[static_cast<size_t>(ue.pair[1]) * 4096u + row0 + dr] = act(o[1]);
        h_bf16_out[static_cast<size_t>(ue.pair[2]) * 4096u + row0 + dr] = act(o[2]);
        h_bf16_out[static_cast<size_t>(ue.pair[3]) * 4096u + row0 + dr] = act(o[3]);
        h_bf16_out[static_cast<size_t>(ue.pair[4]) * 4096u + row0 + dr] = act(o[4]);
      }
    }
  }
}

// 2 rows/warp, 4 warps/CTA (128 threads), specialized cnt==1/2/3/4/5, zero branches in K-loop.
__global__ void k_moe_w2_verify(const DevView *bank, uint32_t layer_base,
                                const UniqueExpert *unique_ex,
                                const uint32_t *num_unique,
                                const uint16_t *h_bf16_in, float *tmp_out) {
  uint32_t u = blockIdx.y;
  if (u >= *num_unique)
    return;
  uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (row0 >= 768u)
    return;
  int lane = threadIdx.x & 31;
  const UniqueExpert ue = unique_ex[u];
  uint32_t cnt = ue.count;
  const DevView &w = bank[layer_base + 33u + 2u * ue.eid];
  const uint8_t *w_row0 = w.data + static_cast<size_t>(row0) * 2048u;
  const uint8_t *s_row0 = w.scale + static_cast<size_t>(row0) * 128u;

  if (cnt == 1u) {
    const uint16_t *x0 = h_bf16_in + static_cast<size_t>(ue.pair[0]) * 4096u;
    float s0, s1;
    mxfp4_row_dot2_reg(w_row0, s_row0, w_row0 + 2048u, s_row0 + 128u, x0, 4096u,
                       lane, s0, s1);
    if (lane == 0) {
      size_t base = static_cast<size_t>(ue.pair[0]) * 768u + row0;
      tmp_out[base] = bf16_round(s0);
      tmp_out[base + 1u] = bf16_round(s1);
    }
    return;
  }

  float lut = mxfp4_lut_lane(lane);
  const uint32_t *w0_32 = reinterpret_cast<const uint32_t *>(w_row0);
  const uint32_t *w1_32 = reinterpret_cast<const uint32_t *>(w_row0 + 2048u);
  const uint8_t *s1_row = s_row0 + 128u;
  if (cnt == 2u) {
    const uint4 *x0 = reinterpret_cast<const uint4 *>(
        h_bf16_in + static_cast<size_t>(ue.pair[0]) * 4096u);
    const uint4 *x1 = reinterpret_cast<const uint4 *>(
        h_bf16_in + static_cast<size_t>(ue.pair[1]) * 4096u);
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (uint32_t b = 0u; b < 16u; ++b) {
      uint32_t p0 = __ldg(w0_32 + b * 32u + lane);
      uint8_t sb0 = __ldg(s_row0 + b * 8u + (lane >> 2));
      uint32_t p1 = __ldg(w1_32 + b * 32u + lane);
      uint8_t sb1 = __ldg(s1_row + b * 8u + (lane >> 2));
      uint4 xv0 = __ldg(x0 + b * 32u + lane);
      uint4 xv1 = __ldg(x1 + b * 32u + lane);
      float w0, w1, w2, w3, w4, w5, w6, w7;
      mxfp4_decode8_shfl(p0, sb0, lut, w0, w1, w2, w3, w4, w5, w6, w7);
      a00 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, a00);
      a01 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, a01);
      mxfp4_decode8_shfl(p1, sb1, lut, w0, w1, w2, w3, w4, w5, w6, w7);
      a10 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, a10);
      a11 = dot8_regs_bf16x4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, a11);
    }
    a00 = warp_sum_f32(a00); a01 = warp_sum_f32(a01);
    a10 = warp_sum_f32(a10); a11 = warp_sum_f32(a11);
    if (lane == 0) {
      size_t b0 = static_cast<size_t>(ue.pair[0]) * 768u + row0;
      size_t b1 = static_cast<size_t>(ue.pair[1]) * 768u + row0;
      tmp_out[b0] = bf16_round(a00); tmp_out[b0 + 1u] = bf16_round(a10);
      tmp_out[b1] = bf16_round(a01); tmp_out[b1 + 1u] = bf16_round(a11);
    }
    return;
  }

  for (uint32_t dr = 0u; dr < 2u; ++dr) {
    const uint32_t *wr = dr ? w1_32 : w0_32;
    const uint8_t *sr = dr ? s1_row : s_row0;
    if (cnt == 3u) {
      const uint4 *xs[3] = {
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[0]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[1]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[2]) * 4096u)};
      float o[3];
      mxfp4_row_dot_multi_cnt<3>(wr, sr, xs, 16u, lane, lut, o);
      if (lane == 0) {
        tmp_out[static_cast<size_t>(ue.pair[0]) * 768u + row0 + dr] = bf16_round(o[0]);
        tmp_out[static_cast<size_t>(ue.pair[1]) * 768u + row0 + dr] = bf16_round(o[1]);
        tmp_out[static_cast<size_t>(ue.pair[2]) * 768u + row0 + dr] = bf16_round(o[2]);
      }
    } else if (cnt == 4u) {
      const uint4 *xs[4] = {
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[0]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[1]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[2]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[3]) * 4096u)};
      float o[4];
      mxfp4_row_dot_multi_cnt<4>(wr, sr, xs, 16u, lane, lut, o);
      if (lane == 0) {
        tmp_out[static_cast<size_t>(ue.pair[0]) * 768u + row0 + dr] = bf16_round(o[0]);
        tmp_out[static_cast<size_t>(ue.pair[1]) * 768u + row0 + dr] = bf16_round(o[1]);
        tmp_out[static_cast<size_t>(ue.pair[2]) * 768u + row0 + dr] = bf16_round(o[2]);
        tmp_out[static_cast<size_t>(ue.pair[3]) * 768u + row0 + dr] = bf16_round(o[3]);
      }
    } else {
      const uint4 *xs[5] = {
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[0]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[1]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[2]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[3]) * 4096u),
          reinterpret_cast<const uint4 *>(h_bf16_in + static_cast<size_t>(ue.pair[4]) * 4096u)};
      float o[5];
      mxfp4_row_dot_multi_cnt<5>(wr, sr, xs, 16u, lane, lut, o);
      if (lane == 0) {
        tmp_out[static_cast<size_t>(ue.pair[0]) * 768u + row0 + dr] = bf16_round(o[0]);
        tmp_out[static_cast<size_t>(ue.pair[1]) * 768u + row0 + dr] = bf16_round(o[1]);
        tmp_out[static_cast<size_t>(ue.pair[2]) * 768u + row0 + dr] = bf16_round(o[2]);
        tmp_out[static_cast<size_t>(ue.pair[3]) * 768u + row0 + dr] = bf16_round(o[3]);
        tmp_out[static_cast<size_t>(ue.pair[4]) * 768u + row0 + dr] = bf16_round(o[4]);
      }
    }
  }
}

// ---------------- Fused Multi-Row LMHead + MaskedArgmax (0-ULP to W=1) ----------------

template <int R>
__global__ void k_lmhead_select_fp8_multi(
    const uint8_t *w, const float *scales, const uint16_t *h_bf16,
    const uint32_t *meta, const DevVerifyParams *vp, uint32_t vocab,
    MaskedPick *partial) {
  __shared__ MaskedPick s_best[8][R];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      s_best[wid][r] = {{-CUDART_INF_F, UINT32_MAX},
                        {-CUDART_INF_F, UINT32_MAX},
                        0u,
                        0u};
    }
  }
  uint32_t gwid = blockIdx.x * 8u + static_cast<uint32_t>(wid);
  uint32_t stride = gridDim.x * 8u;

  for (uint32_t row = gwid; row < vocab; row += stride) {
    float out[R];
    fp8_row_dot_multi<R>(w + static_cast<size_t>(row) * kDim,
                         __ldg(scales + row), h_bf16, kDim, kDim, lane, out);
    if (lane == 0) {
      uint32_t mval = meta ? __ldg(meta + row) : 0u;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s = out[r];
        if (!isfinite(s)) {
          s_best[wid][r].bad = 1u;
        } else {
          Pick pk = {s, row};
          s_best[wid][r].raw = pick_better(s_best[wid][r].raw, pk);
          uint32_t bm = vp->use_masked[r] ? vp->ban_mask[r] : 0u;
          if (bm == 0u || (mval & bm) == 0u) {
            if (s_best[wid][r].masked.token == UINT32_MAX)
              s_best[wid][r].masked = pk;
            else
              s_best[wid][r].masked = pick_better(s_best[wid][r].masked, pk);
          }
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < static_cast<uint32_t>(R)) {
    uint32_t r = threadIdx.x;
    MaskedPick b = s_best[0][r];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      b = merge_masked(b, s_best[i][r]);
    partial[r * 1024u + blockIdx.x] = b;
  }
}

template <int R>
__global__ void k_lmhead_select_bf16_multi(
    const uint16_t *w, const uint16_t *h_bf16, const uint32_t *meta,
    const DevVerifyParams *vp, uint32_t vocab, MaskedPick *partial) {
  __shared__ MaskedPick s_best[8][R];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      s_best[wid][r] = {{-CUDART_INF_F, UINT32_MAX},
                        {-CUDART_INF_F, UINT32_MAX},
                        0u,
                        0u};
    }
  }
  uint32_t gwid = blockIdx.x * 8u + static_cast<uint32_t>(wid);
  uint32_t stride = gridDim.x * 8u;

  for (uint32_t row = gwid; row < vocab; row += stride) {
    float out[R];
    bf16_row_dot_multi<R>(w + static_cast<size_t>(row) * kDim, h_bf16, kDim,
                          kDim, lane, out);
    if (lane == 0) {
      uint32_t mval = meta ? __ldg(meta + row) : 0u;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s = out[r];
        if (!isfinite(s)) {
          s_best[wid][r].bad = 1u;
        } else {
          Pick pk = {s, row};
          s_best[wid][r].raw = pick_better(s_best[wid][r].raw, pk);
          uint32_t bm = vp->use_masked[r] ? vp->ban_mask[r] : 0u;
          if (bm == 0u || (mval & bm) == 0u) {
            if (s_best[wid][r].masked.token == UINT32_MAX)
              s_best[wid][r].masked = pk;
            else
              s_best[wid][r].masked = pick_better(s_best[wid][r].masked, pk);
          }
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < static_cast<uint32_t>(R)) {
    uint32_t r = threadIdx.x;
    MaskedPick b = s_best[0][r];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      b = merge_masked(b, s_best[i][r]);
    partial[r * 1024u + blockIdx.x] = b;
  }
}

__global__ void k_select_top_verify_final(const MaskedPick *partial,
                                          MaskedPick *out) {
  __shared__ MaskedPick buf[256];
  uint32_t r = blockIdx.x;
  uint32_t tid = threadIdx.x;
  const MaskedPick *pr = partial + r * 1024u;
  MaskedPick v = merge_masked(pr[tid], pr[tid + 256u]);
  v = merge_masked(v, pr[tid + 512u]);
  v = merge_masked(v, pr[tid + 768u]);
  buf[tid] = v;
  for (int s = 128; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < static_cast<uint32_t>(s))
      buf[tid] = merge_masked(buf[tid], buf[tid + s]);
  }
  if (tid == 0u)
    out[r] = buf[0];
}

// ---------------- Host-Side Dispatch Helpers for MTP & Verify ----------------

static void destroy_mtp_graphs() {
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

static bool launch_mtp_kv_only_sync_dev(uint32_t max_prefix) {
  if (max_prefix == 0)
    return true;
  const auto &emb = g.h_dev_bank[kTail];
  const auto &ne = g.h_dev_bank[kMtpBase + 0];
  const auto &nh = g.h_dev_bank[kMtpBase + 2];
  const auto &lin = g.h_dev_bank[kMtpBase + 16];
  const auto &anw = g.h_dev_bank[kMtpBase + 1];
  const auto &wk = g.h_dev_bank[kMtpBase + 5];
  const auto &wv = g.h_dev_bank[kMtpBase + 6];
  bool has_ix = layer_has_indexer(kMtpBase);

  k_mtp_prep_sync_dev<<<max_prefix, 256, 0, g.stream>>>(
      g.d_mtp_params, reinterpret_cast<const uint16_t *>(emb.data),
      g.d_mtp_sync_h, reinterpret_cast<const uint16_t *>(ne.data),
      reinterpret_cast<const uint16_t *>(nh.data), g.d_mtp_cat_bf16);

  dim3 lg((kDim + 3u) / 4u, max_prefix);
  if (lin.kind == kKindFp8) {
    k_mv_fp8_sync_dev<<<lg, 128, 0, g.stream>>>(
        g.d_mtp_params, lin.data, reinterpret_cast<const float *>(lin.scale),
        g.d_mtp_cat_bf16, g.d_mtp_res_f32, kDim, 2u * kDim);
  } else {
    k_mv_bf16_sync_dev<<<lg, 128, 0, g.stream>>>(
        g.d_mtp_params, reinterpret_cast<const uint16_t *>(lin.data),
        g.d_mtp_cat_bf16, g.d_mtp_res_f32, kDim, 2u * kDim);
  }

  k_rmsnorm_sync_dev<<<max_prefix, 256, 0, g.stream>>>(
      g.d_mtp_params, g.d_mtp_res_f32,
      reinterpret_cast<const uint16_t *>(anw.data), g.d_mtp_res_bf16);

  uint32_t kv_rows = has_ix ? 640u : 512u;
  dim3 kvg((kv_rows + 3u) / 4u, max_prefix);
  const uint16_t *wk_ix =
      has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[kMtpBase + 8].data)
             : nullptr;
  if (wk.kind == kKindFp8 && wv.kind == kKindFp8) {
    k_mv_fp8_mtp_kvix3_sync_dev<<<kvg, 128, 0, g.stream>>>(
        g.d_mtp_params, wk.data, reinterpret_cast<const float *>(wk.scale),
        wv.data, reinterpret_cast<const float *>(wv.scale), wk_ix,
        g.d_mtp_res_bf16, g.d_v_k, g.d_v_v, has_ix ? g.d_v_ix_k_raw : nullptr);
  } else {
    k_mv_bf16_mtp_kvix3_sync_dev<<<kvg, 128, 0, g.stream>>>(
        g.d_mtp_params, reinterpret_cast<const uint16_t *>(wk.data),
        reinterpret_cast<const uint16_t *>(wv.data), wk_ix, g.d_mtp_res_bf16,
        g.d_v_k, g.d_v_v, has_ix ? g.d_v_ix_k_raw : nullptr);
  }

  k_kv_ix_write_mtp_sync_dev<<<max_prefix, 256, 0, g.stream>>>(
      g.d_mtp_params, g.d_mtp_kv_cache, g.d_v_k, g.d_v_v,
      has_ix ? g.d_v_ix_k_raw : nullptr,
      has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[kMtpBase + 9].data)
             : nullptr,
      has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[kMtpBase + 10].data)
             : nullptr,
      has_ix ? g.d_mtp_ix_cache : nullptr);
  return true;
}

static bool launch_mtp_one_step_dev(uint32_t step_s, const uint16_t *h_in_mtp,
                                    uint16_t *h_out_mtp, bool emit_draft) {
  const auto &emb = g.h_dev_bank[kTail];
  const auto &ne = g.h_dev_bank[kMtpBase + 0];
  const auto &nh = g.h_dev_bank[kMtpBase + 2];
  const auto &mn = g.h_dev_bank[kMtpBase + 3];
  const auto &lin = g.h_dev_bank[kMtpBase + 16];
  const auto &anw = g.h_dev_bank[kMtpBase + 1];
  const auto &scnw = g.h_dev_bank[kMtpBase + 24];
  const auto &fnw = g.h_dev_bank[kMtpBase + 18];
  const auto &wo = g.h_dev_bank[kMtpBase + 7];
  const auto &wup = g.h_dev_bank[kMtpBase + 29];
  const auto &rbias = g.h_dev_bank[kMtpBase + 26];
  const auto &rnorm = g.h_dev_bank[kMtpBase + 28];

  // 1. Update d_step_params with this MTP step's position and ban mask
  k_mtp_set_step_pos<<<1, 1, 0, g.stream>>>(g.d_step_params, g.d_mtp_params,
                                            step_s);

  // 2. Fused [norm_e(emb), norm_h(h_in)] -> mtp_linear -> mtp_res
  // The first step already has the sync rows. Later draft IDs are known
  // only after the previous GPU step finishes. Reuse row zero for each.
  if (expert_store.host_embeddings && step_s > 0) {
    uint32_t id;
    if (!check_cuda(cudaMemcpyAsync(&id, g.d_mtp_draft_ids + step_s - 1, sizeof(id),
                                    cudaMemcpyDeviceToHost, g.stream), "draft embedding ID") ||
        !check_cuda(cudaStreamSynchronize(g.stream), "draft ID ready") ||
        !expert_store.gather(&id,1)) return false;
  }
  k_mtp_prep_step_dev<<<1, 256, 0, g.stream>>>(
      g.d_mtp_params, step_s, expert_store.host_embeddings ? nullptr : g.d_mtp_draft_ids,
      reinterpret_cast<const uint16_t *>(emb.data), g.d_mtp_sync_h,
      g.d_mtp_h_last, h_in_mtp, reinterpret_cast<const uint16_t *>(ne.data),
      reinterpret_cast<const uint16_t *>(nh.data), g.d_mtp_cat_bf16);

  if (lin.kind == kKindFp8) {
    k_mv_fp8_2row<true><<<384, 128, 0, g.stream>>>(
        lin.data, reinterpret_cast<const float *>(lin.scale), g.d_mtp_cat_bf16,
        g.d_mtp_res_f32, nullptr, kDim, 2u * kDim);
  } else {
    k_mv_bf16<true><<<768, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(lin.data), g.d_mtp_cat_bf16,
        g.d_mtp_res_f32, nullptr, kDim, 2u * kDim);
  }

  // 3. Dual RMSNorm: x_mixer -> BUF_Y, x_shortcut -> BUF_SHORTCUT
  k_mtp_dual_rmsnorm<<<1, 256, 0, g.stream>>>(
      g.d_mtp_res_f32, reinterpret_cast<const uint16_t *>(anw.data),
      g.d_bufs[kBufY], g.d_buf_bf16[kBufY],
      reinterpret_cast<const uint16_t *>(scnw.data), g.d_bufs[kBufShortcut],
      g.d_buf_bf16[kBufShortcut]);

  // 4. MTP Attention + DSA (using MTP's own KV & indexer caches)
  if (!ink_gpu_mv_attn(kMtpBase))
    return false;
  bool has_ix = layer_has_indexer(kMtpBase);
  dim3 agrid(16, kAttnSplits);
  if (has_ix) {
    const auto &knw = g.h_dev_bank[kMtpBase + 9];
    const auto &knb = g.h_dev_bank[kMtpBase + 10];
    const auto &qnw = g.h_dev_bank[kMtpBase + 11];
    const auto &qnb = g.h_dev_bank[kMtpBase + 12];
    const auto &wqb = g.h_dev_bank[kMtpBase + 13];
    k_kv_ix_write_dev<<<1, 256, 0, g.stream>>>(
        g.d_mtp_kv_cache, g.d_step_params, g.d_bufs[kBufK], g.d_bufs[kBufV],
        g.d_ix_k_raw, reinterpret_cast<const uint16_t *>(knw.data),
        reinterpret_cast<const uint16_t *>(knb.data), g.d_mtp_ix_cache);
    k_ix_q_norm_dev<<<1, 256, 0, g.stream>>>(
        g.d_bufs[kBufY], g.d_step_params,
        reinterpret_cast<const uint16_t *>(qnw.data),
        reinterpret_cast<const uint16_t *>(qnb.data), g.d_ix_qn_bf16);
    k_mv_bf16_ix_q_dev<<<128, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wqb.data), g.d_ix_qn_bf16,
        g.d_step_params, g.d_ix_q);
    k_ix_scores_dev<<<256, 128, 0, g.stream>>>(
        g.d_ix_q, g.d_ix_w, g.d_mtp_ix_cache, g.d_step_params, g.d_ix_scores);
    k_ix_topk_dev<<<1, 1024, 0, g.stream>>>(g.d_ix_scores, g.d_step_params,
                                            g.d_topk_idx);
    k_attn_decode_split_dev<<<agrid, 256, 0, g.stream>>>(
        g.d_mtp_kv_cache, g.d_step_params, g.d_topk_idx, 1u, g.d_bufs[kBufQ],
        g.d_attn_split_out, g.d_attn_split_ml);
  } else {
    k_kv_ix_write_dev<<<1, 256, 0, g.stream>>>(
        g.d_mtp_kv_cache, g.d_step_params, g.d_bufs[kBufK], g.d_bufs[kBufV],
        nullptr, nullptr, nullptr, nullptr);
    k_attn_decode_split_dev<<<agrid, 256, 0, g.stream>>>(
        g.d_mtp_kv_cache, g.d_step_params, nullptr, 0u, g.d_bufs[kBufQ],
        g.d_attn_split_out, g.d_attn_split_ml);
  }
  k_attn_decode_reduce<<<16, 256, 0, g.stream>>>(
      g.d_attn_split_out, g.d_attn_split_ml, g.d_bufs[kBufAttnY],
      g.d_buf_bf16[kBufAttnY]);

  if (wo.kind == kKindFp8) {
    k_mv_fp8_2row<true><<<384, 128, 0, g.stream>>>(
        wo.data, reinterpret_cast<const float *>(wo.scale),
        g.d_buf_bf16[kBufAttnY], g.d_bufs[kBufUpdate], g.d_buf_bf16[kBufUpdate],
        kDim, 4096u);
  } else {
    k_mv_bf16<true><<<768, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wo.data), g.d_buf_bf16[kBufAttnY],
        g.d_bufs[kBufUpdate], g.d_buf_bf16[kBufUpdate], kDim, 4096u);
  }

  // 5. Residual add (mtp_res += m_out) + ffn_norm -> BUF_Y
  k_mtp_add_rmsnorm<<<1, 256, 0, g.stream>>>(
      g.d_mtp_res_f32, g.d_bufs[kBufUpdate], nullptr,
      reinterpret_cast<const uint16_t *>(fnw.data), g.d_bufs[kBufY],
      g.d_buf_bf16[kBufY]);

  // 6. Concurrent Shared FFN (aux_stream) + Shortcut Routed MoE (main stream)
  if (!ink_gpu_shared_ffn_async(kMtpBase + 21))
    return false;
  if (!ink_gpu_mv_moe_in(kMtpBase))
    return false;
  k_route_topk10_step<<<1, 128, 0, g.stream>>>(
      g.d_bufs[kBufRouterZ], reinterpret_cast<const float *>(rbias.data),
      g.d_expert_ids, g.d_expert_mass);
  if (!expert_store.prepare(kMtpBase, 1, g.d_expert_ids, g.d_buf_bf16[kBufLow], g.d_moe_tmp, nullptr)) return false;
  if (!expert_store.on_cpu(kMtpBase)) {
    dim3 g1(512, 10);
    k_moe_w1_act<<<g1, 128, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(kMtpBase), g.d_expert_ids,
        g.d_buf_bf16[kBufLow], g.d_moe_h_bf16);
    dim3 g2(96, 10);
    k_moe_w2<<<g2, 128, 0, g.stream>>>(
        g.d_bank, static_cast<uint32_t>(kMtpBase), g.d_expert_ids,
        g.d_moe_h_bf16, g.d_moe_tmp);
  }
  k_moe_accum_norm_batch<<<1, 256, 0, g.stream>>>(
      g.d_moe_tmp, g.d_expert_mass,
      reinterpret_cast<const uint16_t *>(rnorm.data), g.d_bufs[kBufAccum],
      g.d_buf_bf16[kBufAccum]);
  if (wup.kind == kKindFp8) {
    k_mv_fp8_2row<true><<<384, 128, 0, g.stream>>>(
        wup.data, reinterpret_cast<const float *>(wup.scale),
        g.d_buf_bf16[kBufAccum], g.d_bufs[kBufRouted], g.d_buf_bf16[kBufRouted],
        kDim, 768u);
  } else {
    k_mv_bf16<true><<<768, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wup.data), g.d_buf_bf16[kBufAccum],
        g.d_bufs[kBufRouted], g.d_buf_bf16[kBufRouted], kDim, 768u);
  }
  if (!ink_gpu_aux_join())
    return false;

  // 7. Residual add (mtp_res += f_out + s_out) + mtp_norm -> h_out_mtp
  k_mtp_add_rmsnorm<<<1, 256, 0, g.stream>>>(
      g.d_mtp_res_f32, g.d_bufs[kBufUpdate], g.d_bufs[kBufRouted],
      reinterpret_cast<const uint16_t *>(mn.data), nullptr, h_out_mtp);

  // 8. Fused Draft LMHead + Argmax -> d_mtp_draft_ids[step_s]
  if (emit_draft) {
    const uint32_t *meta = g.vocab_meta_loaded ? g.d_vocab_meta : nullptr;
    if (g.draft_vocab > 0 && g.d_draft_lm_w && g.d_draft_lm_s && g.d_draft_lut) {
      k_mtp_lmhead_argmax_fp8<<<512, 256, 0, g.stream>>>(
          g.d_draft_lm_w, g.d_draft_lm_s, g.d_draft_lut, h_out_mtp, meta,
          g.d_step_params, g.draft_vocab, g.d_top_parts);
    } else {
      const auto &lm = g.h_dev_bank[kTail + 3];
      uint32_t vocab = lm.rows ? lm.rows : static_cast<uint32_t>(kVocab);
      if (lm.kind == kKindFp8) {
        k_mtp_lmhead_argmax_fp8<<<512, 256, 0, g.stream>>>(
            lm.data, reinterpret_cast<const float *>(lm.scale), nullptr,
            h_out_mtp, meta, g.d_step_params, vocab, g.d_top_parts);
      } else {
        k_mtp_lmhead_argmax_bf16<<<512, 256, 0, g.stream>>>(
            reinterpret_cast<const uint16_t *>(lm.data), nullptr, h_out_mtp,
            meta, g.d_step_params, vocab, g.d_top_parts);
      }
    }
    k_mtp_lmhead_reduce_to_slot<<<1, 256, 0, g.stream>>>(
        g.d_top_parts, g.d_mtp_draft_ids, step_s);
  }
  return true;
}

static bool run_mtp_draft_body(uint32_t depth, uint32_t max_prefix) {
  if (!launch_mtp_kv_only_sync_dev(max_prefix))
    return false;
  for (uint32_t s = 0; s < depth; ++s) {
    const uint16_t *h_in = (s == 0u) ? nullptr
                                     : (((s & 1u) == 1u) ? g.d_mtp_h_ping
                                                         : g.d_mtp_h_pong);
    uint16_t *h_out = ((s & 1u) == 0u) ? g.d_mtp_h_ping : g.d_mtp_h_pong;
    if (!launch_mtp_one_step_dev(s, h_in, h_out, true))
      return false;
  }
  if (!check_cuda(cudaMemcpyAsync(g.h_mtp_draft_ids, g.d_mtp_draft_ids,
                                  depth * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(mtp_draft_ids)"))
    return false;
  return true;
}

// The routed shortcut uses the residual before the mixer writeback.
// Match k_wb_combine2_verify's four-lane layout and reduction order. After
// this read, the mixer can update x independently of routing and exchange.
__global__ void k_shortcut_verify(const float *x, const uint16_t *logits,
                                  const uint16_t *norm, float *dst, uint16_t *bf) {
  __shared__ float warp[8], c[3];
  if (threadIdx.x < 3)
    c[threadIdx.x] = bf16_round(d_sigmoid(bf16_to_f32(__ldg(logits + threadIdx.x))));
  __syncthreads();
  size_t row = blockIdx.x;
  const float4 *v = reinterpret_cast<const float4 *>(x + row * 9216);
  float4 vals[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    int i = threadIdx.x + k * 256;
    auto a = v[i], b = v[i+768], d = v[i+1536];
    vals[k] = make_float4(bf16_round(a.x*c[0] + b.x*c[1] + d.x*c[2]),
                          bf16_round(a.y*c[0] + b.y*c[1] + d.y*c[2]),
                          bf16_round(a.z*c[0] + b.z*c[1] + d.z*c[2]),
                          bf16_round(a.w*c[0] + b.w*c[1] + d.w*c[2]));
  }
  block_rmsnorm_3072_vec4(vals, norm, dst + row*kDim, bf + row*kDim, warp);
}

template <int R> static void route_verify(size_t id) {
  const auto &wg = g.h_dev_bank[id + 25];
  const auto &wd = g.h_dev_bank[id + 27];
  if (wd.kind == kKindFp8) {
    k_mv_mixed_moe2_multi<R><<<320, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wg.data), wd.data,
        reinterpret_cast<const float *>(wd.scale), g.d_v_shortcut_bf16,
        g.d_v_router_z, g.d_v_low, g.d_v_low_bf16);
  } else {
    k_mv_bf16_moe2_multi<R><<<320, 128, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(wg.data),
        reinterpret_cast<const uint16_t *>(wd.data), g.d_v_shortcut_bf16,
        g.d_v_router_z, g.d_v_low, g.d_v_low_bf16);
  }
  k_route_topk10_verify<<<R, 128, 0, g.stream>>>(
      g.d_v_router_z,
      reinterpret_cast<const float *>(g.h_dev_bank[id + 26].data),
      g.d_v_expert_ids, g.d_v_expert_mass);
}

// Templated multi-token verify forward pass (R in 2..5)
template <int R>
static bool run_verify_body_t() {
  const auto &emb = g.h_dev_bank[kTail];
  k_embed_verify<<<dim3(12, R), 256, 0, g.stream>>>(
      reinterpret_cast<const uint16_t *>(emb.data), g.d_verify_params, g.d_v_x);

  {
    uint64_t id0 = 2048ULL * kMainBlocks[0];
    k_combine_verify<<<R, 256, 0, g.stream>>>(
        g.d_v_x, reinterpret_cast<const uint16_t *>(g.h_dev_bank[id0].data),
        reinterpret_cast<const uint16_t *>(g.h_dev_bank[id0 + 1].data), g.d_v_y,
        g.d_v_y_bf16);
  }

  uint32_t rec_idx = 0, kv_idx = 0;
  for (uint32_t bi = 0; bi < 40u; ++bi) {
    uint32_t layer = kMainBlocks[bi];
    uint64_t id = 2048ULL * layer;
    bool is_kv = (layer == 5 || layer == 12 || layer == 21 || layer == 30 ||
                  layer == 39 || layer == 48 || layer == 57 || layer == 64);
    uint64_t next_comb_id =
        (bi + 1u < 40u) ? (2048ULL * kMainBlocks[bi + 1u]) : (kTail + 1u);
    bool is_last = (bi + 1u == 40u);
    float *next_f32 = is_last ? g.d_v_hidden : g.d_v_y;
    uint16_t *next_bf16 = is_last ? g.d_v_hidden_bf16 : g.d_v_y_bf16;

    bool dense = (layer == 0 || layer == 2 || layer == 68 || layer == 70);
    bool standalone =
        (layer == 4 || layer == 11 || layer == 20 || layer == 29 ||
         layer == 38 || layer == 47 || layer == 56 || layer == 63);
    const bool early = !dense && !standalone && expert_store.early_ids && !expert_store.on_cpu(id);
    const auto mixer = early ? g.aux_stream : g.stream;
    if (early) {
      k_shortcut_verify<<<R, 256, 0, g.stream>>>(
          g.d_v_x, reinterpret_cast<const uint16_t *>(g.h_dev_bank[id+23].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id+24].data),
          g.d_v_shortcut, g.d_v_shortcut_bf16);
      if (!check_cuda(cudaEventRecord(g.ev_fork, g.stream), "early fork") ||
          !check_cuda(cudaStreamWaitEvent(mixer, g.ev_fork, 0), "early wait"))
        return false;
      route_verify<R>(id);
      if (!check_cuda(cudaMemcpyAsync(expert_store.early_ids, g.d_v_expert_ids,
                                      10 * R * sizeof(uint32_t), cudaMemcpyDeviceToHost, g.stream),
                      "early route D2H"))
        return false;
    }
    if (is_kv) {
      const auto &wq = g.h_dev_bank[id + 4];
      const auto &wk = g.h_dev_bank[id + 5];
      const auto &wv = g.h_dev_bank[id + 6];
      const auto &wo = g.h_dev_bank[id + 7];
      bool has_ix = layer_has_indexer(id);
      const uint16_t *wk_ix =
          has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 8].data)
                 : nullptr;
      const uint16_t *ww_ix =
          has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 14].data)
                 : nullptr;
      uint32_t a_blocks = has_ix ? 1185u : 1152u;
      if (wq.kind == kKindFp8) {
        k_mv_fp8_attn_ix5_multi<R><<<a_blocks, 128, 0, mixer>>>(
            wq.data, reinterpret_cast<const float *>(wq.scale), wk.data,
            reinterpret_cast<const float *>(wk.scale), wv.data,
            reinterpret_cast<const float *>(wv.scale), wk_ix, ww_ix,
            g.d_v_y_bf16, g.d_v_q, g.d_v_k, g.d_v_v, g.d_v_ix_k_raw,
            g.d_v_ix_w);
      } else {
        k_mv_bf16_attn_ix5_multi<R><<<a_blocks, 128, 0, mixer>>>(
            reinterpret_cast<const uint16_t *>(wq.data),
            reinterpret_cast<const uint16_t *>(wk.data),
            reinterpret_cast<const uint16_t *>(wv.data), wk_ix, ww_ix,
            g.d_v_y_bf16, g.d_v_q, g.d_v_k, g.d_v_v, g.d_v_ix_k_raw,
            g.d_v_ix_w);
      }
      uint16_t *kv = g.d_kv_cache + static_cast<size_t>(kv_idx) * g.context_size * kv_words;
      dim3 agrid(16, kAttnSplits, R);
      if (has_ix) {
        uint16_t *ix =
            g.d_ix_cache + static_cast<size_t>(kv_idx) * g.context_size * kIxDim;
        k_kv_ix_write_verify<<<R, 256, 0, mixer>>>(
            kv, g.d_verify_params, g.d_v_k, g.d_v_v, g.d_v_ix_k_raw,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 9].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 10].data), ix);
        k_ix_q_norm_verify<<<R, 256, 0, mixer>>>(
            g.d_v_y, g.d_verify_params,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 11].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 12].data),
            g.d_v_ix_qn_bf16);
        k_mv_bf16_ix_q_verify<<<dim3(128, R), 128, 0, mixer>>>(
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 13].data),
            g.d_v_ix_qn_bf16, g.d_verify_params, g.d_v_ix_q);
        k_ix_scores_verify<<<dim3(256, R), 128, 0, mixer>>>(
            g.d_v_ix_q, g.d_v_ix_w, ix, g.d_verify_params, g.d_v_ix_scores,
            static_cast<uint32_t>(g.context_size));
        k_ix_topk_verify<<<R, 1024, 0, mixer>>>(
            g.d_v_ix_scores, static_cast<uint32_t>(g.context_size),
            g.d_verify_params, g.d_v_topk_idx);
        k_attn_verify_split<<<agrid, 256, 0, mixer>>>(
            kv, g.d_verify_params, g.d_v_topk_idx, 1u, g.d_v_q,
            g.d_v_attn_split_out, g.d_v_attn_split_ml);
      } else {
        k_kv_ix_write_verify<<<R, 256, 0, mixer>>>(
            kv, g.d_verify_params, g.d_v_k, g.d_v_v, nullptr, nullptr, nullptr,
            nullptr);
        k_attn_verify_split<<<agrid, 256, 0, mixer>>>(
            kv, g.d_verify_params, nullptr, 0u, g.d_v_q, g.d_v_attn_split_out,
            g.d_v_attn_split_ml);
      }
      k_attn_verify_reduce<<<dim3(16, R), 256, 0, mixer>>>(
          g.d_v_attn_split_out, g.d_v_attn_split_ml, g.d_v_attny,
          g.d_v_attny_bf16);

      if (wo.kind == kKindFp8) {
        k_mv_fp8_multi<R, true><<<768, 128, 0, mixer>>>(
            wo.data, reinterpret_cast<const float *>(wo.scale),
            g.d_v_attny_bf16, g.d_v_update, nullptr, kDim, 4096u);
      } else {
        k_mv_bf16_multi<R, true><<<768, 128, 0, mixer>>>(
            reinterpret_cast<const uint16_t *>(wo.data), g.d_v_attny_bf16,
            g.d_v_update, nullptr, kDim, 4096u);
      }
      kv_idx++;
    } else {
      const auto &wq = g.h_dev_bank[id + 4];
      const auto &wk = g.h_dev_bank[id + 5];
      const auto &wv = g.h_dev_bank[id + 6];
      const auto &wo = g.h_dev_bank[id + 7];
      const auto &wb = g.h_dev_bank[id + 11];
      const auto &wd = g.h_dev_bank[id + 12];
      const auto &wg = g.h_dev_bank[id + 15];
      if (wq.kind == kKindFp8) {
        k_mv_fp8_rec6_multi<R><<<4632, 128, 0, mixer>>>(
            wq.data, reinterpret_cast<const float *>(wq.scale), wk.data,
            reinterpret_cast<const float *>(wk.scale), wv.data,
            reinterpret_cast<const float *>(wv.scale), wb.data,
            reinterpret_cast<const float *>(wb.scale), wd.data,
            reinterpret_cast<const float *>(wd.scale), wg.data,
            reinterpret_cast<const float *>(wg.scale), g.d_v_y_bf16, g.d_v_q,
            g.d_v_k, g.d_v_v, g.d_v_beta, g.d_v_decay, g.d_v_gate);
      } else {
        k_mv_bf16_rec6_multi<R><<<4632, 128, 0, mixer>>>(
            reinterpret_cast<const uint16_t *>(wq.data),
            reinterpret_cast<const uint16_t *>(wk.data),
            reinterpret_cast<const uint16_t *>(wv.data),
            reinterpret_cast<const uint16_t *>(wb.data),
            reinterpret_cast<const uint16_t *>(wd.data),
            reinterpret_cast<const uint16_t *>(wg.data), g.d_v_y_bf16, g.d_v_q,
            g.d_v_k, g.d_v_v, g.d_v_beta, g.d_v_decay, g.d_v_gate);
      }
      const float *rec_hist =
          g.d_rec_state + static_cast<size_t>(rec_idx) * kStride;
      uint16_t *raw_l =
          g.d_v_conv_raw + static_cast<size_t>(rec_idx) * kVerifyMax * 16896u;
      float *save_k =
          g.d_v_rec_k + static_cast<size_t>(rec_idx) * kVerifyMax * 9216u;
      float *save_v =
          g.d_v_rec_v + static_cast<size_t>(rec_idx) * kVerifyMax * 4608u;
      float *save_b =
          g.d_v_rec_beta + static_cast<size_t>(rec_idx) * kVerifyMax * 72u;
      float *save_d =
          g.d_v_rec_decay + static_cast<size_t>(rec_idx) * kVerifyMax * 24u;
      k_conv_norm_qkv_verify<<<132, 128, 0, mixer>>>(
          rec_hist,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 8].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 9].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 10].data),
          g.d_v_q, g.d_v_k, g.d_v_v, raw_l, save_k, save_v, R);
      k_delta_verify<<<384, 128, 0, mixer>>>(
          rec_hist + kHistory, g.d_v_q, g.d_v_k, g.d_v_v, g.d_v_beta,
          g.d_v_decay,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 13].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 14].data),
          g.d_v_attny, save_b, save_d, R);
      k_gated_head_norm_verify<<<dim3(24, R), 64, 0, mixer>>>(
          g.d_v_attny, g.d_v_attny_bf16, g.d_v_gate,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 16].data));
      if (wo.kind == kKindFp8) {
        k_mv_fp8_multi<R, true><<<768, 128, 0, mixer>>>(
            wo.data, reinterpret_cast<const float *>(wo.scale),
            g.d_v_attny_bf16, g.d_v_update, nullptr, kDim, 1536u);
      } else {
        k_mv_bf16_multi<R, true><<<768, 128, 0, mixer>>>(
            reinterpret_cast<const uint16_t *>(wo.data), g.d_v_attny_bf16,
            g.d_v_update, nullptr, kDim, 1536u);
      }
      rec_idx++;
    }

    if (standalone) {
      k_wb_combine_verify<<<R, 256, 0, g.stream>>>(
          g.d_v_x,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 2].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 3].data),
          g.d_v_update,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id + 1].data),
          next_f32, next_bf16);
    } else if (dense) {
      k_wb_combine_verify<<<R, 256, 0, g.stream>>>(
          g.d_v_x,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 2].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 3].data),
          g.d_v_update,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 17].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 18].data),
          g.d_v_y, g.d_v_y_bf16);
      const auto &w1 = g.h_dev_bank[id + 21];
      const auto &w2 = g.h_dev_bank[id + 22];
      if (w1.kind == kKindFp8) {
        k_mv_fp8_act_multi<R><<<3072, 128, 0, g.stream>>>(
            w1.data, reinterpret_cast<const float *>(w1.scale), g.d_v_y_bf16,
            g.d_v_ffnh, g.d_v_ffnh_bf16, 12288u, kDim);
      } else {
        k_mv_bf16_act_multi<R><<<3072, 128, 0, g.stream>>>(
            reinterpret_cast<const uint16_t *>(w1.data), g.d_v_y_bf16,
            g.d_v_ffnh, g.d_v_ffnh_bf16, 12288u, kDim);
      }
      if (w2.kind == kKindFp8) {
        k_mv_fp8_multi<R, true><<<768, 128, 0, g.stream>>>(
            w2.data, reinterpret_cast<const float *>(w2.scale), g.d_v_ffnh_bf16,
            g.d_v_update, nullptr, kDim, 12288u);
      } else {
        k_mv_bf16_multi<R, true><<<768, 128, 0, g.stream>>>(
            reinterpret_cast<const uint16_t *>(w2.data), g.d_v_ffnh_bf16,
            g.d_v_update, nullptr, kDim, 12288u);
      }
      k_wb_combine_verify<<<R, 256, 0, g.stream>>>(
          g.d_v_x,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 19].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 20].data),
          g.d_v_update,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id + 1].data),
          next_f32, next_bf16);
    } else {
      if (early) {
        k_wb_combine_verify<<<R, 256, 0, mixer>>>(
            g.d_v_x,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 2].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 3].data),
            g.d_v_update,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 17].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 18].data),
            g.d_v_y, g.d_v_y_bf16);
      } else {
        k_wb_combine2_verify<<<R, 256, 0, g.stream>>>(
            g.d_v_x,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 23].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 24].data),
            g.d_v_shortcut, g.d_v_shortcut_bf16,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 2].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 3].data),
            g.d_v_update,
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 17].data),
            reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 18].data),
            g.d_v_y, g.d_v_y_bf16);

        // Fork Shared FFN onto aux_stream concurrently with Routed MoE on main stream
        if (!check_cuda(cudaEventRecord(g.ev_fork, g.stream), "eventRecord(v_fork)") ||
            !check_cuda(cudaStreamWaitEvent(g.aux_stream, g.ev_fork, 0),
                        "streamWait(v_fork)"))
          return false;
      }
      const auto &sw1 = g.h_dev_bank[id + 21];
      const auto &sw2 = g.h_dev_bank[id + 22];
      if (sw1.kind == kKindFp8) {
        k_mv_fp8_act_multi<R><<<1024, 128, 0, g.aux_stream>>>(
            sw1.data, reinterpret_cast<const float *>(sw1.scale), g.d_v_y_bf16,
            g.d_v_ffnh, g.d_v_ffnh_bf16, 4096u, kDim);
      } else {
        k_mv_bf16_act_multi<R><<<1024, 128, 0, g.aux_stream>>>(
            reinterpret_cast<const uint16_t *>(sw1.data), g.d_v_y_bf16,
            g.d_v_ffnh, g.d_v_ffnh_bf16, 4096u, kDim);
      }
      if (sw2.kind == kKindFp8) {
        k_mv_fp8_multi<R, true><<<768, 128, 0, g.aux_stream>>>(
            sw2.data, reinterpret_cast<const float *>(sw2.scale),
            g.d_v_ffnh_bf16, g.d_v_update, nullptr, kDim, 4096u);
      } else {
        k_mv_bf16_multi<R, true><<<768, 128, 0, g.aux_stream>>>(
            reinterpret_cast<const uint16_t *>(sw2.data), g.d_v_ffnh_bf16,
            g.d_v_update, nullptr, kDim, 4096u);
      }
      if (!check_cuda(cudaEventRecord(g.ev_join, g.aux_stream),
                      "eventRecord(v_join)"))
        return false;

      // Routed MoE on main stream
      const auto &wup = g.h_dev_bank[id + 29];
      if (!early)
        route_verify<R>(id);
      if (!expert_store.prepare(id, R, g.d_v_expert_ids, g.d_v_low_bf16, g.d_v_moe_tmp, nullptr, early)) return false;
      if (!expert_store.on_cpu(id)) {
        k_moe_verify_group<<<1, 512, 0, g.stream>>>(
            g.d_v_expert_ids, static_cast<uint32_t>(10 * R), g.d_v_unique_experts,
            g.d_v_num_unique);
        k_moe_w1_act_verify<<<dim3(256, 10 * R), 256, 0, g.stream>>>(
            g.d_bank, static_cast<uint32_t>(id), g.d_v_unique_experts,
            g.d_v_num_unique, g.d_v_low_bf16, g.d_v_moe_h_bf16);
        k_moe_w2_verify<<<dim3(96, 10 * R), 128, 0, g.stream>>>(
            g.d_bank, static_cast<uint32_t>(id), g.d_v_unique_experts,
            g.d_v_num_unique, g.d_v_moe_h_bf16, g.d_v_moe_tmp);
      }
      k_moe_accum_norm_batch<<<R, 256, 0, g.stream>>>(
          g.d_v_moe_tmp, g.d_v_expert_mass,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 28].data),
          g.d_v_accum, g.d_v_accum_bf16);
      if (wup.kind == kKindFp8) {
        k_mv_fp8_multi<R, true><<<768, 128, 0, g.stream>>>(
            wup.data, reinterpret_cast<const float *>(wup.scale),
            g.d_v_accum_bf16, g.d_v_routed, nullptr, kDim, 768u);
      } else {
        k_mv_bf16_multi<R, true><<<768, 128, 0, g.stream>>>(
            reinterpret_cast<const uint16_t *>(wup.data), g.d_v_accum_bf16,
            g.d_v_routed, nullptr, kDim, 768u);
      }
      if (!check_cuda(cudaStreamWaitEvent(g.stream, g.ev_join, 0),
                      "streamWait(v_join)"))
        return false;
      k_wb_add_combine_verify<<<R, 256, 0, g.stream>>>(
          g.d_v_x,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 19].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[id + 20].data),
          g.d_v_update, g.d_v_routed,
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id].data),
          reinterpret_cast<const uint16_t *>(g.h_dev_bank[next_comb_id + 1].data),
          next_f32, next_bf16);
    }
  }

  // Fused Multi-Row Full-Vocab LMHead + MaskedArgmax
  const auto &lm = g.h_dev_bank[kTail + 3];
  uint32_t vocab = lm.rows ? lm.rows : static_cast<uint32_t>(kVocab);
  const uint32_t *meta = g.vocab_meta_loaded ? g.d_vocab_meta : nullptr;
  if (lm.kind == kKindFp8) {
    k_lmhead_select_fp8_multi<R><<<1024, 256, 0, g.stream>>>(
        lm.data, reinterpret_cast<const float *>(lm.scale), g.d_v_hidden_bf16,
        meta, g.d_verify_params, vocab, g.d_v_mtop_parts);
  } else {
    k_lmhead_select_bf16_multi<R><<<1024, 256, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(lm.data), g.d_v_hidden_bf16, meta,
        g.d_verify_params, vocab, g.d_v_mtop_parts);
  }
  k_select_top_verify_final<<<R, 256, 0, g.stream>>>(g.d_v_mtop_parts,
                                                     g.d_v_mtop_out);
  if (!check_cuda(cudaMemcpyAsync(g.h_v_mwinner, g.d_v_mtop_out,
                                  R * sizeof(MaskedPick),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "cudaMemcpyAsync(v_mwinner)"))
    return false;
  return true;
}

static bool run_verify_body(uint32_t W) {
  switch (W) {
  case 2: return run_verify_body_t<2>();
  case 3: return run_verify_body_t<3>();
  case 4: return run_verify_body_t<4>();
  case 5: return run_verify_body_t<5>();
  default: return false;
  }
}

} // namespace

// ---------------- Exported MTP & Multi-Token Verify C API ----------------

extern "C" int ink_gpu_set_mtp(int depth) {
  if (depth < 0 || depth > static_cast<int>(kMaxMtpDepth))
    return 0;
  g.mtp_depth_requested = depth;
  if (g.uploaded) {
    if (depth > 0 && !g.mtp_weights_loaded)
      return 0;
    g.mtp_depth_active = g.mtp_weights_loaded ? depth : 0;
  }
  return 1;
}

extern "C" uint64_t ink_gpu_mtp_enabled() {
  return (g.uploaded && g.mtp_weights_loaded && g.mtp_depth_active > 0)
             ? static_cast<uint64_t>(g.mtp_depth_active)
             : 0ULL;
}

extern "C" uint64_t ink_gpu_mtp_loaded() {
  return (g.uploaded && g.mtp_weights_loaded) ? 1ULL : 0ULL;
}

extern "C" int ink_gpu_set_draft_shortlist(const uint32_t *host_lut, size_t n) {
  if (!g.uploaded || g.error_sticky)
    return 0;
  if (g.stream)
    cudaStreamSynchronize(g.stream);
  destroy_mtp_graphs();
  if (g.d_draft_lm_w) { cudaFree(g.d_draft_lm_w); g.d_draft_lm_w = nullptr; }
  if (g.d_draft_lm_s) { cudaFree(g.d_draft_lm_s); g.d_draft_lm_s = nullptr; }
  if (g.d_draft_lut)  { cudaFree(g.d_draft_lut);  g.d_draft_lut = nullptr; }
  g.draft_vocab = 0;
  if (n == 0 || !host_lut)
    return 1;

  const auto &lm = g.h_dev_bank[kTail + 3];
  if (!lm.data || lm.cols != kDim || (lm.kind != kKindBf16 && lm.kind != kKindFp8))
    return 0;
  if (n > lm.rows)
    return 0;
  for (size_t i = 0; i < n; ++i) {
    if (host_lut[i] >= lm.rows)
      return 0;
  }

  size_t w_bytes = n * kDim;
  size_t s_bytes = n * sizeof(float);
  size_t l_bytes = n * sizeof(uint32_t);
  if (!check_cuda(cudaMalloc(&g.d_draft_lm_w, w_bytes), "cudaMalloc(draft_lm_w)") ||
      !check_cuda(cudaMalloc(&g.d_draft_lm_s, s_bytes), "cudaMalloc(draft_lm_s)") ||
      !check_cuda(cudaMalloc(&g.d_draft_lut, l_bytes), "cudaMalloc(draft_lut)") ||
      !check_cuda(cudaMemcpyAsync(g.d_draft_lut, host_lut, l_bytes,
                                  cudaMemcpyHostToDevice, g.stream),
                  "cudaMemcpyAsync(draft_lut)")) {
    if (g.d_draft_lm_w) { cudaFree(g.d_draft_lm_w); g.d_draft_lm_w = nullptr; }
    if (g.d_draft_lm_s) { cudaFree(g.d_draft_lm_s); g.d_draft_lm_s = nullptr; }
    if (g.d_draft_lut)  { cudaFree(g.d_draft_lut);  g.d_draft_lut = nullptr; }
    return 0;
  }
  uint32_t nv = static_cast<uint32_t>(n);
  if (lm.kind == kKindFp8) {
    k_gather_shortlist_from_fp8<<<nv, 256, 0, g.stream>>>(
        lm.data, reinterpret_cast<const float *>(lm.scale), g.d_draft_lut, nv,
        g.d_draft_lm_w, g.d_draft_lm_s);
  } else {
    k_gather_shortlist_from_bf16<<<nv, 256, 0, g.stream>>>(
        reinterpret_cast<const uint16_t *>(lm.data), g.d_draft_lut, nv,
        g.d_draft_lm_w, g.d_draft_lm_s);
  }
  if (!check_cuda(cudaPeekAtLastError(), "k_gather_shortlist") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(draft_shortlist)")) {
    if (g.d_draft_lm_w) { cudaFree(g.d_draft_lm_w); g.d_draft_lm_w = nullptr; }
    if (g.d_draft_lm_s) { cudaFree(g.d_draft_lm_s); g.d_draft_lm_s = nullptr; }
    if (g.d_draft_lut)  { cudaFree(g.d_draft_lut);  g.d_draft_lut = nullptr; }
    return 0;
  }
  g.draft_vocab = nv;
  return 1;
}

extern "C" void ink_gpu_mtp_stats_reset() {
  g.mtp_stat_rounds = 0;
  g.mtp_stat_drafted = 0;
  g.mtp_stat_accepted = 0;
  g.mtp_stat_verify_calls = 0;
}

extern "C" int ink_gpu_mtp_stats(uint64_t *out, size_t n) {
  if (!out || n < 6)
    return 0;
  out[0] = g.mtp_stat_rounds;
  out[1] = g.mtp_stat_drafted;
  out[2] = g.mtp_stat_accepted;
  out[3] = g.mtp_stat_verify_calls;
  out[4] = static_cast<uint64_t>(g.draft_vocab);
  out[5] = static_cast<uint64_t>(g.mtp_depth_active);
  return 1;
}

// Fast KV-only MTP prefill sync after a main-model prefill chunk of length T
// at `pos`. Main model already wrote all T final hidden states into g.d_pb_y.
extern "C" uint64_t ink_gpu_mtp_prefill_sync(uint64_t pos,
                                             const uint32_t *tokens,
                                             size_t len) {
  if (!g.uploaded || g.error_sticky || !g.mtp_weights_loaded)
    return 1; // No-op when MTP weights are not loaded
  if (!tokens || len == 0 || len != g.batch_t || pos != g.batch_pos)
    return 0;
  uint32_t T = g.batch_t;
  uint32_t use_h_first = (pos > 0 && g.mtp_pos == pos - 1u) ? 1u : 0u;
  uint32_t n_mtp = use_h_first ? T : (T > 1u ? (T - 1u) : 0u);
  uint32_t mtp_start = use_h_first ? static_cast<uint32_t>(pos - 1u)
                                   : static_cast<uint32_t>(pos);
  uint32_t tok_off = use_h_first ? 0u : 1u;

  if (n_mtp > 0u) {
    const auto &emb = g.h_dev_bank[kTail];
    const auto &ne = g.h_dev_bank[kMtpBase + 0];
    const auto &nh = g.h_dev_bank[kMtpBase + 2];
    const auto &lin = g.h_dev_bank[kMtpBase + 16];
    const auto &anw = g.h_dev_bank[kMtpBase + 1];
    const auto &wk = g.h_dev_bank[kMtpBase + 5];
    const auto &wv = g.h_dev_bank[kMtpBase + 6];
    bool has_ix = layer_has_indexer(kMtpBase);

    // Phase 1: cat_bf16 [n_mtp, 6144] inside d_pffnh_bf16 (d_pwork_arena)
    uint16_t *cat_buf = g.d_pffnh_bf16;
    k_mtp_prep_prefill<<<n_mtp, 256, 0, g.stream>>>(
        expert_store.host_embeddings ? nullptr : g.d_batch_tokens, tok_off,
        reinterpret_cast<const uint16_t *>(emb.data),
        g.d_mtp_h_last, g.d_pb_y, use_h_first,
        reinterpret_cast<const uint16_t *>(ne.data),
        reinterpret_cast<const uint16_t *>(nh.data), cat_buf);

    // Phase 2: mtp_linear [3072, 6144] -> d_pb_shortcut [n_mtp, 3072] (persistent arena)
    bool ok = false;
    if (lin.kind == kKindFp8) {
      ok = launch_b_mm_fp8(lin.data, reinterpret_cast<const float *>(lin.scale),
                           kDim, 2u * kDim, n_mtp, cat_buf, g.d_pb_shortcut,
                           kDim, true, g.stream);
    } else {
      ok = launch_b_mm_raw(lin.data, kDim, 2u * kDim, n_mtp, cat_buf,
                           g.d_pb_shortcut, kDim, true, g.stream);
    }
    if (!ok)
      return 0;

    // Phase 3: attention_norm -> d_pb_update [n_mtp, 3072] (persistent arena)
    k_rmsnorm_batch_bf16<<<n_mtp, 256, 0, g.stream>>>(
        g.d_pb_shortcut, reinterpret_cast<const uint16_t *>(anw.data),
        g.d_pb_update);

    // Phase 4: wk(256), wv(256), wk_ix(128) -> Attention overlay (disjoint inside d_pwork_arena)
    uint16_t *k_dst = g.d_pattn_qkv_bf16;
    uint16_t *v_dst = g.d_pattn_qkv_bf16 + static_cast<size_t>(n_mtp) * 256u;
    auto run_mm = [&](const DevView &w, void *dst, bool out_bf16) -> bool {
      if (w.kind == kKindFp8) {
        return launch_b_mm_fp8(w.data, reinterpret_cast<const float *>(w.scale),
                               w.rows, w.cols, n_mtp, g.d_pb_update, dst,
                               w.rows, out_bf16, g.stream);
      }
      return launch_b_mm_raw(w.data, w.rows, w.cols, n_mtp, g.d_pb_update, dst,
                             w.rows, out_bf16, g.stream);
    };
    if (!run_mm(wk, k_dst, true) || !run_mm(wv, v_dst, true))
      return 0;
    if (has_ix && !run_mm(g.h_dev_bank[kMtpBase + 8], g.d_pix_k_raw, false))
      return 0;

    // Phase 5: Write K, V, and LayerNorm(ix_k) to MTP caches
    k_kv_ix_write_mtp_prefill<<<n_mtp, 256, 0, g.stream>>>(
        g.d_mtp_kv_cache, mtp_start, k_dst, v_dst,
        has_ix ? g.d_pix_k_raw : nullptr,
        has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[kMtpBase + 9].data)
               : nullptr,
        has_ix ? reinterpret_cast<const uint16_t *>(g.h_dev_bank[kMtpBase + 10].data)
               : nullptr,
        has_ix ? g.d_mtp_ix_cache : nullptr);
  }

  // Save final chunk hidden state into d_mtp_h_last and advance mtp_pos
  if (!check_cuda(cudaMemcpyAsync(
                      g.d_mtp_h_last,
                      g.d_pb_y + static_cast<size_t>(T - 1u) * kDim,
                      kDim * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                      g.stream),
                  "cudaMemcpyAsync(mtp_h_last)"))
    return 0;
  g.mtp_pos = static_cast<uint32_t>(pos + T - 1u);
  return 1;
}

// Keep MTP synchronized during single-token steps (forced OPEN/CLOSE, post-EOS snapshot)
extern "C" uint64_t ink_gpu_mtp_step_sync(uint64_t pos, uint64_t token,
                                          uint64_t phase) {
  if (!g.uploaded || g.error_sticky || !g.mtp_weights_loaded)
    return 1;
  if (phase == 0) {
    // Before main step at `pos` on `token`: write MTP KV/ix row `pos - 1` = (token, d_mtp_h_last)
    if (pos > 0 && g.mtp_pos == pos - 1u) {
      // Reuse sync-prefix KV-only kernels with n_sync = 2 (writes 1 prefix row at sync_pos = pos - 1)
      if (!check_cuda(cudaMemcpyAsync(g.d_mtp_sync_h, g.d_mtp_h_last,
                                      kDim * sizeof(uint16_t),
                                      cudaMemcpyDeviceToDevice, g.stream),
                      "cudaMemcpyAsync(step_sync_h)"))
        return 0;
      // This call precedes the main step, so the staged row can still
      // belong to an earlier prompt token. Stage the new sync input first.
      if (token >= g.h_dev_bank[kTail].rows)
        return 0;
      uint32_t lookup = static_cast<uint32_t>(token);
      if (expert_store.host_embeddings) {
        if (!expert_store.gather(&lookup, 1)) return 0;
        lookup = 0;
      }
      k_set_mtp_params<<<1, 1, 0, g.stream>>>(
          g.d_mtp_params, static_cast<uint32_t>(pos - 1u), 2u, 0u, 0u, 0u, 0u,
          0u, lookup, 0u, 0u, 0u, 0u);
      if (!launch_mtp_kv_only_sync_dev(1u))
        return 0;
      g.mtp_pos = static_cast<uint32_t>(pos);
    }
    return 1;
  }
  // Phase 1 (after main step at `pos`): save main hidden state into d_mtp_h_last
  if (!check_cuda(cudaMemcpyAsync(g.d_mtp_h_last, g.d_buf_bf16[kBufHidden],
                                  kDim * sizeof(uint16_t),
                                  cudaMemcpyDeviceToDevice, g.stream),
                  "cudaMemcpyAsync(step_h_last)"))
    return 0;
  return 1;
}

extern "C" uint64_t ink_gpu_mtp_draft(
    uint64_t sync_pos, uint64_t n_sync, const uint32_t *sync_toks,
    size_t sync_len, uint64_t from_verify, uint64_t depth, uint64_t ban_mask0,
    uint64_t ban_mask_next, uint64_t use_masked, uint32_t *drafts_out,
    size_t drafts_len) {
  if (!g.uploaded || g.error_sticky || !g.mtp_weights_loaded)
    return 0;
  if (depth == 0 || depth > kMaxMtpDepth || n_sync == 0 || n_sync > kVerifyMax ||
      !sync_toks || sync_len < n_sync || !drafts_out || drafts_len < depth)
    return 0;
  if (sync_pos + n_sync - 1u + depth > g.context_size)
    return 0;
  const auto &emb = g.h_dev_bank[kTail];
  uint32_t st[kVerifyMax] = {0, 0, 0, 0, 0};
  for (size_t i = 0; i < n_sync; ++i) {
    if (sync_toks[i] >= emb.rows)
      return 0;
    st[i] = expert_store.host_embeddings ? static_cast<uint32_t>(i) : sync_toks[i];
  }
  if (expert_store.host_embeddings && !expert_store.gather(sync_toks,n_sync)) return 0;

  // Always copy verify h_final rows (if from_verify) into d_mtp_sync_h so
  // draft graph addresses are fixed and never alias with main verify!
  if (from_verify) {
    if (!check_cuda(cudaMemcpyAsync(g.d_mtp_sync_h, g.d_v_hidden_bf16,
                                    n_sync * kDim * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, g.stream),
                    "cudaMemcpyAsync(mtp_sync_h)"))
      return 0;
  }

  k_set_mtp_params<<<1, 1, 0, g.stream>>>(
      g.d_mtp_params, static_cast<uint32_t>(sync_pos),
      static_cast<uint32_t>(n_sync), static_cast<uint32_t>(depth),
      static_cast<uint32_t>(ban_mask0), static_cast<uint32_t>(ban_mask_next),
      static_cast<uint32_t>(use_masked != 0),
      static_cast<uint32_t>(from_verify == 0), st[0], st[1], st[2], st[3],
      st[4]);

  uint32_t d = static_cast<uint32_t>(depth);
  if (g.graphs_enabled) {
    if (!g.mtp_draft_graph[d]) {
      if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(mtp_cap_pre)") ||
          !check_cuda(cudaStreamSynchronize(g.aux_stream),
                      "sync_aux(mtp_cap_pre)") ||
          !check_cuda(cudaStreamBeginCapture(g.stream,
                                             cudaStreamCaptureModeThreadLocal),
                      "beginCapture(mtp_draft)"))
        return 0;
      bool ok = run_mtp_draft_body(d, kMaxMtpDepth);
      cudaGraph_t graph = nullptr;
      cudaError_t end_rc = cudaStreamEndCapture(g.stream, &graph);
      if (!ok || !check_cuda(end_rc, "endCapture(mtp_draft)")) {
        if (graph)
          cudaGraphDestroy(graph);
        return 0;
      }
      cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
      cudaError_t inst_rc = cudaGraphInstantiate(&exec, graph, 0);
#else
      cudaError_t inst_rc =
          cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
      cudaGraphDestroy(graph);
      if (!check_cuda(inst_rc, "instantiate(mtp_draft)"))
        return 0;
      g.mtp_draft_graph[d] = exec;
    }
    if (!check_cuda(cudaGraphLaunch(g.mtp_draft_graph[d], g.stream),
                    "cudaGraphLaunch(mtp_draft)"))
      return 0;
  } else {
    uint32_t pref = (n_sync > 1u) ? static_cast<uint32_t>(n_sync - 1u) : 0u;
    if (!run_mtp_draft_body(d, pref))
      return 0;
  }

  if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(mtp_draft)"))
    return 0;
  for (uint32_t i = 0; i < d; ++i)
    drafts_out[i] = g.h_mtp_draft_ids[i];
  g.mtp_pos = static_cast<uint32_t>(sync_pos + n_sync);
  return 1;
}

extern "C" uint64_t ink_gpu_verify_select(
    uint64_t pos, const uint32_t *toks, size_t n_toks, const uint64_t *bms,
    size_t n_bms, const uint64_t *masked, size_t n_masked, uint64_t *packed_out,
    size_t n_out) {
  if (!g.uploaded || g.error_sticky || !g.mtp_weights_loaded)
    return 0;
  if (n_toks < 2 || n_toks > kVerifyMax || !toks || !bms || !masked ||
      !packed_out || n_bms < n_toks || n_masked < n_toks || n_out < n_toks ||
      pos + n_toks > g.context_size)
    return 0;
  const auto &emb = g.h_dev_bank[kTail];
  uint32_t tk[kVerifyMax] = {0, 0, 0, 0, 0};
  uint32_t bm[kVerifyMax] = {0, 0, 0, 0, 0};
  uint32_t um[kVerifyMax] = {0, 0, 0, 0, 0};
  for (size_t i = 0; i < n_toks; ++i) {
    if (toks[i] >= emb.rows)
      return 0;
    if (masked[i] && bms[i] != 0 && !g.vocab_meta_loaded)
      return 0;
    tk[i] = expert_store.host_embeddings ? static_cast<uint32_t>(i) : toks[i];
    bm[i] = static_cast<uint32_t>(bms[i]);
    um[i] = (masked[i] != 0) ? 1u : 0u;
  }

  if (expert_store.host_embeddings && !expert_store.gather(toks,n_toks)) return 0;
  uint32_t W = static_cast<uint32_t>(n_toks);
  k_set_verify_params<<<1, 1, 0, g.stream>>>(
      g.d_verify_params, static_cast<uint32_t>(pos), W, tk[0], tk[1], tk[2],
      tk[3], tk[4], bm[0], bm[1], bm[2], bm[3], bm[4], um[0], um[1], um[2],
      um[3], um[4]);

  if (g.graphs_enabled) {
    if (!g.verify_graph[W]) {
      if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(ver_cap_pre)") ||
          !check_cuda(cudaStreamSynchronize(g.aux_stream),
                      "sync_aux(ver_cap_pre)") ||
          !check_cuda(cudaStreamBeginCapture(g.stream,
                                             cudaStreamCaptureModeThreadLocal),
                      "beginCapture(verify)"))
        return 0;
      bool ok = run_verify_body(W);
      cudaGraph_t graph = nullptr;
      cudaError_t end_rc = cudaStreamEndCapture(g.stream, &graph);
      if (!ok || !check_cuda(end_rc, "endCapture(verify)")) {
        if (graph)
          cudaGraphDestroy(graph);
        return 0;
      }
      cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
      cudaError_t inst_rc = cudaGraphInstantiate(&exec, graph, 0);
#else
      cudaError_t inst_rc =
          cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
      cudaGraphDestroy(graph);
      if (!check_cuda(inst_rc, "instantiate(verify)"))
        return 0;
      g.verify_graph[W] = exec;
    }
    if (!check_cuda(cudaGraphLaunch(g.verify_graph[W], g.stream),
                    "cudaGraphLaunch(verify)"))
      return 0;
  } else {
    if (!run_verify_body(W))
      return 0;
  }

  if (!check_cuda(cudaStreamSynchronize(g.stream), "sync(verify)"))
    return 0;
  g.mtp_stat_verify_calls++;
  for (uint32_t r = 0; r < W; ++r) {
    const MaskedPick &mp = g.h_v_mwinner[r];
    if (mp.bad || mp.masked.token == UINT32_MAX) {
      packed_out[r] = UINT32_MAX;
    } else {
      uint64_t tok = mp.masked.token;
      uint64_t interv =
          (um[r] && bm[r] != 0u && mp.masked.token != mp.raw.token) ? 1ULL : 0ULL;
      packed_out[r] = tok | (interv << 32);
    }
  }
  return 1;
}

extern "C" uint64_t ink_gpu_verify_commit(uint64_t pos, uint64_t width,
                                          uint64_t accept_n,
                                          uint64_t flush_mtp,
                                          uint64_t mtp_sync_pos,
                                          const uint32_t *sync_toks,
                                          size_t sync_len) {
  if (!g.uploaded || g.error_sticky || !g.mtp_weights_loaded)
    return 0;
  if (accept_n == 0 || accept_n > width || width > kVerifyMax ||
      pos + width > g.context_size)
    return 0;

  // 1. Commit exact GDP3 state & conv1d history for all 32 recurrent layers in parallel
  uint32_t an = static_cast<uint32_t>(accept_n);
  k_gdp_commit_all<<<dim3(384, kRecLayers), 128, 0, g.stream>>>(
      g.d_rec_state, g.d_v_rec_k, g.d_v_rec_v, g.d_v_rec_beta, g.d_v_rec_decay,
      an);
  k_conv_commit_all<<<dim3(132, kRecLayers), 128, 0, g.stream>>>(
      g.d_rec_state, g.d_v_conv_raw, an);

  // 2. If exiting speculative loop (EOS / cap / forced boundary), clear any rejected KV/ix
  //    tail rows (guarantees 100% bit-identical state_sha256!), flush MTP KV/ix rows,
  //    and mirror final hidden state into d_mtp_h_last & d_buf[kBufHidden].
  if (flush_mtp) {
    if (width > accept_n) {
      size_t rej = static_cast<size_t>(width - accept_n);
      size_t kv_off = static_cast<size_t>(pos + accept_n) * kv_words;
      size_t ix_off = static_cast<size_t>(pos + accept_n) * kIxDim;
      size_t kv_pitch = g.context_size * kv_words * sizeof(uint16_t);
      size_t ix_pitch = g.context_size * kIxDim * sizeof(uint16_t);
      if (!check_cuda(cudaMemset2DAsync(g.d_kv_cache + kv_off, kv_pitch, 0,
                                        rej * kv_words * sizeof(uint16_t),
                                        kKvLayers, g.stream),
                      "memset2D(rej_kv)") ||
          !check_cuda(cudaMemset2DAsync(g.d_ix_cache + ix_off, ix_pitch, 0,
                                        rej * kIxDim * sizeof(uint16_t),
                                        kKvLayers, g.stream),
                      "memset2D(rej_ix)"))
        return 0;
    }
    if (accept_n > 1u && sync_toks && sync_len >= accept_n - 1u) {
      uint32_t pref = an - 1u;
      if (!check_cuda(cudaMemcpyAsync(g.d_mtp_sync_h, g.d_v_hidden_bf16,
                                      pref * kDim * sizeof(uint16_t),
                                      cudaMemcpyDeviceToDevice, g.stream),
                      "cudaMemcpyAsync(flush_mtp_h)"))
        return 0;
      uint32_t st[kVerifyMax] = {0, 0, 0, 0, 0};
      // These are accepted output IDs, not the previous verify inputs.
      // Refill the compact embedding buffer and pass its row indices.
      for (uint32_t i = 0; i < pref; ++i) {
        if (sync_toks[i] >= g.h_dev_bank[kTail].rows) return 0;
        st[i] = expert_store.host_embeddings ? i : sync_toks[i];
      }
      if (expert_store.host_embeddings && !expert_store.gather(sync_toks, pref))
        return 0;
      k_set_mtp_params<<<1, 1, 0, g.stream>>>(
          g.d_mtp_params, static_cast<uint32_t>(mtp_sync_pos), an, 0u, 0u, 0u,
          0u, 0u, st[0], st[1], st[2], st[3], st[4]);
      if (!launch_mtp_kv_only_sync_dev(pref))
        return 0;
      g.mtp_pos = static_cast<uint32_t>(mtp_sync_pos + pref);
    } else {
      g.mtp_pos = static_cast<uint32_t>(mtp_sync_pos);
    }
    const uint16_t *last_h = g.d_v_hidden_bf16 + static_cast<size_t>(an - 1u) * kDim;
    k_bf16_to_f32_copy<<<12, 256, 0, g.stream>>>(
        last_h, g.d_bufs[kBufHidden], g.d_buf_bf16[kBufHidden], kDim);
    if (!check_cuda(cudaMemcpyAsync(g.d_mtp_h_last, last_h,
                                    kDim * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, g.stream),
                    "cudaMemcpyAsync(flush_h_last)"))
      return 0;
  }
  return 1;
}

extern "C" uint64_t ink_gpu_mtp_record_round(uint64_t drafted,
                                             uint64_t accepted) {
  g.mtp_stat_rounds += 1;
  g.mtp_stat_drafted += drafted;
  g.mtp_stat_accepted += accepted;
  return 1;
}

// Per-stream speculative queue helpers (keeps Blood's 17-element ctx API unchanged!)
extern "C" uint64_t ink_gpu_mtp_q_reset() {
  g.mtp_q_len = 0;
  g.mtp_q_idx = 0;
  g.mtp_q_nsync = 0;
  g.mtp_q_sync_pos = 0;
  g.mtp_q_from_verify = false;
  return 1;
}

extern "C" uint64_t ink_gpu_mtp_q_has() {
  return (g.mtp_q_idx < g.mtp_q_len) ? 1ULL : 0ULL;
}

extern "C" uint64_t ink_gpu_mtp_q_pop() {
  if (g.mtp_q_idx >= g.mtp_q_len)
    return UINT32_MAX;
  return g.mtp_q_packed[g.mtp_q_idx++];
}

extern "C" uint64_t ink_gpu_mtp_q_set(const uint64_t *packed, size_t n_packed,
                                      uint64_t sync_pos,
                                      const uint32_t *sync_toks, size_t n_sync,
                                      uint64_t from_verify) {
  if (n_packed > kVerifyMax || n_sync > kVerifyMax)
    return 0;
  g.mtp_q_len = static_cast<uint32_t>(n_packed);
  g.mtp_q_idx = 0;
  for (size_t i = 0; i < n_packed; ++i)
    g.mtp_q_packed[i] = packed[i];
  g.mtp_q_sync_pos = static_cast<uint32_t>(sync_pos);
  g.mtp_q_nsync = static_cast<uint32_t>(n_sync);
  for (size_t i = 0; i < n_sync; ++i)
    g.mtp_q_sync_toks[i] = sync_toks[i];
  g.mtp_q_from_verify = (from_verify != 0);
  return 1;
}

extern "C" uint64_t ink_gpu_mtp_q_get_sync(uint64_t *meta_out, size_t n_meta,
                                           uint32_t *toks_out, size_t n_toks) {
  if (!meta_out || n_meta < 3 || !toks_out || n_toks < kVerifyMax)
    return 0;
  meta_out[0] = g.mtp_q_sync_pos;
  meta_out[1] = g.mtp_q_nsync;
  meta_out[2] = g.mtp_q_from_verify ? 1ULL : 0ULL;
  for (uint32_t i = 0; i < kVerifyMax; ++i)
    toks_out[i] = g.mtp_q_sync_toks[i];
  return 1;
}

// Diagnostic export hooks for offline NumPy reference parity verification
extern "C" int ink_gpu_mtp_kv_export(float *host_out, size_t n) {
  if (!g.uploaded || !g.mtp_weights_loaded || !host_out)
    return 0;
  size_t need = g.context_size * 512u;
  if (n < need)
    return 0;
  std::vector<uint16_t> tmp(g.context_size*kv_words);
  if (!check_cuda(cudaMemcpyAsync(tmp.data(), g.d_mtp_kv_cache,
                                  tmp.size() * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "memcpy(mtp_kv_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(mtp_kv_export)"))
    return 0;
  for (size_t i = 0; i < need; ++i)
    host_out[i] = host_kv_read(tmp.data(),i);
  return 1;
}

extern "C" int ink_gpu_mtp_ix_export(float *host_out, size_t n) {
  if (!g.uploaded || !g.mtp_weights_loaded || !host_out)
    return 0;
  size_t need = g.context_size * kIxDim;
  if (n < need)
    return 0;
  std::vector<uint16_t> tmp(need);
  if (!check_cuda(cudaMemcpyAsync(tmp.data(), g.d_mtp_ix_cache,
                                  need * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "memcpy(mtp_ix_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(mtp_ix_export)"))
    return 0;
  for (size_t i = 0; i < need; ++i)
    host_out[i] = host_bf16_to_f32(tmp[i]);
  return 1;
}

extern "C" int ink_gpu_mtp_hidden_export(float *host_out, size_t n) {
  if (!g.uploaded || !g.mtp_weights_loaded || !host_out || n < kDim)
    return 0;
  std::vector<uint16_t> tmp(kDim);
  if (!check_cuda(cudaMemcpyAsync(tmp.data(), g.d_mtp_h_ping,
                                  kDim * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, g.stream),
                  "memcpy(mtp_hidden_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream), "sync(mtp_hidden_export)"))
    return 0;
  for (size_t i = 0; i < kDim; ++i)
    host_out[i] = host_bf16_to_f32(tmp[i]);
  return 1;
}

extern "C" int ink_gpu_verify_hidden_export(uint64_t row, float *host_out,
                                            size_t n) {
  if (!g.uploaded || !g.mtp_weights_loaded || !host_out || row >= kVerifyMax ||
      n < kDim)
    return 0;
  std::vector<uint16_t> tmp(kDim);
  if (!check_cuda(cudaMemcpyAsync(
                      tmp.data(),
                      g.d_v_hidden_bf16 + static_cast<size_t>(row) * kDim,
                      kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                      g.stream),
                  "memcpy(verify_hidden_export)") ||
      !check_cuda(cudaStreamSynchronize(g.stream),
                  "sync(verify_hidden_export)"))
    return 0;
  for (size_t i = 0; i < kDim; ++i)
    host_out[i] = host_bf16_to_f32(tmp[i]);
  return 1;
}
