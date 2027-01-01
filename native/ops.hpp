#pragma once
#include "model.hpp"
#include <functional>

namespace bv {
// Scratch slots used by engine/dense.blood. All activations and KV rows
// are float32 even when projection weights are stored in 16 bits.
enum Buffer { X, Norm, Q, K, V, Attention, Delta, Gate, Up, BufferCount };
struct Ops {
    virtual ~Ops() = default;
    // Allocate a persistent arena and, if needed, upload each unique weight.
    virtual float *prepare(Weights &, size_t floats, const std::vector<float> &rotations) = 0;
    virtual void embed(Tensor, const uint32_t *ids, int n, float *dst) = 0;
    virtual void rms(Tensor, const float *x, float *y, int n, float epsilon) = 0;
    virtual void linear(Tensor, const float *x, float *y, int n) = 0;
    virtual void moe(const Plan &, const MoeLayer &, const float *x, float *y, int n,
                     float *scratch) = 0;
    virtual void rope(float *x, int n, int heads, int dim, int pos) = 0;
    virtual void attend(const Plan &, int pos, int n, const float *q, const float *k, const float *v,
                        float *cache_k, float *cache_v, float *scores, float *y) = 0;
    virtual void add(float *x, const float *increment, int size) = 0;
    virtual void swiglu(float *gate, const float *up, int size) = 0;
    virtual void read(float *out, const float *x, int size) = 0;
};
std::unique_ptr<Ops> cpu_ops();
std::unique_ptr<Ops> cuda_ops(bool cpu_experts);
// Router logits, (expert id, weight) pairs, fused SwiGLU and per-expert outputs.
inline size_t moe_stride(const Plan &p) {
    return p.experts + size_t(p.top_k) * (2 + p.moe_ff + p.hidden);
}
inline size_t cpu_moe_stride(const Plan &p) {
    return p.experts ? p.experts + 2 * p.moe_ff + p.hidden : 0;
}

struct Result {
    Ids tokens;
    uint64_t reused = 0;
    bool stopped = false;
    double first_ms = 0, decode_ms = 0;
    Json::Value json() const;
};
struct Session {
    Plan plan;
    Weights weights;
    std::unique_ptr<Ops> device;
    int context, chunk, pos = 0, n = 0;
    std::array<int, BufferCount> width;
    std::array<float *, BufferCount> buf;
    float *kv, *scores, *logits, *moe_scratch;
    std::vector<float> host_logits;
    Ids history;
    std::function<void(uint32_t, bool)> on_emit;
    string error;
    size_t workspace_bytes;

    Session(const fs::path &, const Plan &, bool use_cuda, int context, int chunk,
            bool cpu_experts = false);
    Result generate(const Ids &, int limit, bool reuse = true,
                    std::function<void(uint32_t, bool)> callback = {});
};
} // namespace bv
