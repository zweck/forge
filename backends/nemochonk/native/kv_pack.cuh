// Per-row, 32-element groups. 512 BF16 words, or 128/256 payload words
// followed by 16 BF16 scales. The DSA index and recurrent state stay intact.
// The backend admits a single model at a time. Stride is fixed at upload.
static uint32_t kv_words = 512;
__device__ __constant__ uint32_t d_kv_words;

__device__ __forceinline__ void kv_store(uint16_t *row, unsigned c, uint16_t src) {
    if (d_kv_words == 512) {
        row[c] = src;
        return;
    }
    const bool four = d_kv_words == 144;
    int limit = four ? 7 : 127;
    float x = bf16_to_f32(src);
    float maxabs = warp_max_f32(fabsf(x));
    uint16_t scale = f32_to_bf16_bits(maxabs / limit);
    if (!(c & 31u))
        row[d_kv_words - 16 + (c >> 5)] = scale;
    float step = bf16_to_f32(scale);
    int q = step > 0 ? max(-limit, min(limit, __float2int_rn(x / step))) : 0;
    unsigned bits = four ? 4u : 8u;
    unsigned code = static_cast<unsigned>(q) & ((1u << bits) - 1u);
    code |= __shfl_down_sync(0xffffffffu, code, 1) << bits;
    if (four)
        code |= __shfl_down_sync(0xffffffffu, code, 2) << 8;
    unsigned shift = four ? 2u : 1u;
    if (!(c & ((1u << shift) - 1)))
        row[c >> shift] = static_cast<uint16_t>(code);
}

__device__ __forceinline__ uint16_t kv_read(const uint16_t *buf, unsigned pos, unsigned c) {
    const uint16_t *row = buf + static_cast<size_t>(pos) * d_kv_words;
    if (d_kv_words == 512)
        return __ldg(row + c);
    const bool four = d_kv_words == 144;
    unsigned code = __ldg(row + (c >> (four ? 2u : 1u)));
    int q = four ? static_cast<int>(code << (28 - 4 * (c & 3u))) >> 28
                 : static_cast<int>(code << (24 - 8 * (c & 1u))) >> 24;
    return f32_to_bf16_bits(q * bf16_to_f32(__ldg(row + d_kv_words - 16 + (c >> 5))));
}

__device__ __forceinline__ uint4 kv_read8(const uint16_t *buf, unsigned pos, unsigned c) {
    if (d_kv_words == 512)
        return __ldg(reinterpret_cast<const uint4 *>(buf + static_cast<size_t>(pos) * 512 + c));
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = kv_read(buf, pos, c + 2 * i) | (uint32_t(kv_read(buf, pos, c + 2 * i + 1)) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}
