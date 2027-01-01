// Matrix/vector backend for one read-only mapped checkpoint. The caller keeps
// every registered contiguous view alive until reset. No model graph here.
#include "expert_host.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __AVX512BF16__
#include <immintrin.h>
#endif

struct View {
  const uint8_t *data;
  const uint8_t *scale;
  size_t rows, cols;
  unsigned kind; // 0 BF16, 1 FP32, 2 MXFP4
};
static constexpr size_t slots = 147460;
static View bank[slots];
static uint16_t lut[256][16];

static inline uint16_t bf(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return (b + 32767u + ((b >> 16) & 1)) >> 16;
}
static inline float fp(uint16_t u) {
  uint32_t b = uint32_t(u) << 16;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
extern "C" void ink_reset() {
  std::fill_n(bank, slots, View{});
  ink_init_expert_lut();
}
extern "C" void ink_init_expert_lut() {
  const float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int i = 0; i < 256; i++)
    for (int j = 0; j < 16; j++)
      lut[i][j] = bf(
          i == 255 ? NAN : std::ldexp(mag[j & 7] * (j < 8 ? 1 : -1), i - 127));
}
extern "C" int ink_bind(size_t id, const uint8_t *data, const uint8_t *scale,
                        size_t rows, size_t cols, unsigned kind) {
  if (id >= slots || !data || !rows || !cols || bank[id].data || kind > 2 ||
      rows > 262144 || cols > 131072 || (kind == 2 && (!scale || cols % 32)))
    return 0;
  bank[id] = {data, scale, rows, cols, kind};
  return 1;
}
extern "C" uint64_t ink_read(size_t id, size_t row, float *out, size_t n) {
  if (id >= slots)
    return 0;
  const auto &w = bank[id];
  if (!w.data || w.kind == 2 || row >= w.rows || w.cols != n)
    return 0;
  if (w.kind == 1)
    memcpy(out, w.data + 4 * row * n, n * 4);
  else {
    auto p = reinterpret_cast<const uint16_t *>(w.data) + row * n;
    for (size_t j = 0; j < n; j++)
      out[j] = fp(p[j]);
  }
  return 1;
}

template <bool packed>
static float dot(const uint8_t *src, const uint8_t *scale, const uint16_t *x,
                 size_t n) {
#ifdef __AVX512BF16__
  __m512 v = _mm512_setzero_ps();
  for (size_t j = 0; j < n; j += 32) {
    __m512i a;
    if constexpr (packed) {
      // Each low nibble precedes its high nibble in the inner dimension.
      auto b =
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + j / 2)));
      auto idx = _mm256_or_si256(
          _mm256_and_si256(b, _mm256_set1_epi16(15)),
          _mm256_slli_epi16(_mm256_and_si256(b, _mm256_set1_epi16(240)), 4));
      auto table = _mm512_broadcast_i64x4(
          _mm256_loadu_si256((const __m256i *)lut[scale[j / 32]]));
      a = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(idx), table);
    } else
      a = _mm512_loadu_si512(src + j * 2);
    v = _mm512_dpbf16_ps(v, (__m512bh)a, (__m512bh)_mm512_loadu_si512(x + j));
  }
  return _mm512_reduce_add_ps(v);
#else
  float total = 0;
  for (size_t j = 0; j < n; j++) {
    uint16_t a = packed ? lut[scale[j / 32]][(src[j / 2] >> (4 * (j % 2))) & 15]
                        : reinterpret_cast<const uint16_t *>(src)[j];
    total += fp(x[j]) * fp(a);
  }
  return total;
#endif
}
extern "C" uint64_t ink_mv(size_t id, const float *x, size_t n, float *y,
                           size_t m) {
  if (id >= slots || n > 12288 || n % 32)
    return 0;
  const auto &w = bank[id];
  if (!w.data || w.cols != n || w.rows != m || w.kind == 1)
    return 0;
  alignas(64) uint16_t input[12288];
  for (size_t j = 0; j < n; j++)
    input[j] = bf(x[j]);
#pragma omp parallel for schedule(static) if (m * n >= 1200000)
  for (size_t i = 0; i < m; i++) {
    y[i] = w.kind == 2
               ? dot<true>(w.data + i * n / 2, w.scale + i * n / 32, input, n)
               : dot<false>(w.data + i * n * 2, nullptr, input, n);
  }
  return 1;
}

// Keep the final weighting and normalization on the GPU. The same CPU rows
// run for single decode and speculative verification, independent of cache hits.
extern "C" void ink_host_experts(const ExpertPair *weights, const uint16_t *low,
                                 unsigned pairs, float *out, uint16_t *out_bf) {
  constexpr int tile = 64;
  alignas(64) uint16_t hidden[tile][4096];
  for (unsigned base = 0; base < pairs; base += tile) {
    int n = static_cast<int>(std::min<unsigned>(tile, pairs - base));
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (int i = 0; i < n * 4096; ++i) {
        int p = i / 4096, row = i % 4096;
        const auto &w = weights[base+p];
        float z = fp(bf(dot<true>(w.w1 + row * 384, w.s1 + row * 24,
                                  low + ((base+p) / 10) * 768, 768)));
        float a = z > 0 ? fp(bf(16.f * std::tanh(z / 16.f))) : 0.f;
        hidden[p][row] = bf(a*a);
      }
#pragma omp for schedule(static)
      for (int i = 0; i < n * 768; ++i) {
        int p = i / 768, row = i % 768;
        const auto &w = weights[base+p];
        uint16_t z = bf(dot<true>(w.w2 + row * 2048, w.s2 + row * 128,
                                  hidden[p], 4096));
        if (out_bf) out_bf[base * 768 + i] = z;
        else out[base * 768 + i] = fp(z);
      }
    }
  }
}
