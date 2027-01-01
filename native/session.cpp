#include "bloodv4.h"
#include "ops.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace bv {
Session::Session(const fs::path &root, const Plan &p, bool use_cuda, int ctx, int batch,
                 bool cpu_experts)
    : plan(p), weights(root, p), device(use_cuda ? cuda_ops(cpu_experts) : cpu_ops()), context(ctx),
      chunk(batch), width{p.hidden, p.hidden, p.q(), p.kv(), p.kv(), p.q(), p.hidden, p.ff, p.ff},
      host_logits(p.vocab) {
    require(ctx > 0 && ctx <= p.limit && batch > 0 && batch <= 8, "invalid context or prefill chunk");
    const size_t cache = 2ull * p.layers * ctx * p.kv();
    const size_t score_count = size_t(batch) * p.heads * ctx;
    const size_t moe_size = cpu_experts ? 0 : batch * (use_cuda ? moe_stride(p) : cpu_moe_stride(p));
    size_t count = cache + score_count + p.vocab + moe_size;
    for (int w : width)
        count += size_t(w) * batch;
    workspace_bytes = (count + size_t(ctx) * p.dim) * sizeof(float);
    require(workspace_bytes <= size_t(64) << 30, "workspace larger than 64 GiB");
    // Build the rotary table once per session, shared by every layer and head.
    std::vector<float> rotations(size_t(ctx) * p.dim);
    for (int j = 0; j < p.dim / 2; j++) {
        float inv = 1.f / std::pow(p.theta, float(j * 2) / p.dim);
        for (int t = 0; t < ctx; t++) {
            auto row = rotations.data() + size_t(t) * p.dim;
            row[j] = std::cos(t * inv);
            row[p.dim / 2 + j] = std::sin(t * inv);
        }
    }
    auto *next = device->prepare(weights, count, rotations);
    kv = next;
    next += cache;
    scores = next;
    next += score_count;
    logits = next;
    next += p.vocab;
    moe_scratch = next;
    next += moe_size;
    for (int i = 0; i < BufferCount; i++) {
        buf[i] = next;
        next += width[i] * batch;
    }
}

Result Session::generate(const Ids &ids, int limit, bool reuse,
                         std::function<void(uint32_t, bool)> callback) {
    require(!ids.empty() && ids.size() <= size_t(context) && limit > 0 &&
                size_t(limit - 1) <= size_t(context) - ids.size(),
            "prompt plus decode steps exceed context, or empty request");
    for (auto t : ids)
        require(t < unsigned(plan.vocab), "token outside vocabulary");
    Result result;
    result.tokens.resize(limit);
    error.clear();
    uint64_t info[3]{};
    uint32_t dummy = 0;
    auto start = std::chrono::steady_clock::now(), first = start;
    bool received = false;
    on_emit = [&](uint32_t id, bool stopped) {
        if (!received) {
            first = std::chrono::steady_clock::now();
            received = true;
        }
        if (callback)
            callback(id, stopped);
    };
    auto ok = bv_run(reinterpret_cast<uintptr_t>(this), plan.layers, context, chunk,
                     history.empty() ? &dummy : history.data(), reuse ? history.size() : 0, ids.data(),
                     ids.size(), plan.stops.empty() ? &dummy : plan.stops.data(), plan.stops.size(),
                     result.tokens.data(), limit, info, 3, host_logits.data(), host_logits.size());
    auto end = std::chrono::steady_clock::now();
    on_emit = {};
    history.clear();
    require(ok == 1 && received && info[1] <= uint64_t(limit),
            error.empty() ? "Blood rejected the request or non-finite logits" : error);
    result.tokens.resize(info[1]);
    result.reused = info[0];
    result.stopped = info[2];
    result.first_ms = std::chrono::duration<double, std::milli>(first - start).count();
    result.decode_ms = std::chrono::duration<double, std::milli>(end - first).count();
    // The final emitted token has never been forwarded.
    history.reserve(ids.size() + result.tokens.size());
    history.assign(ids.begin(), ids.end());
    history.insert(history.end(), result.tokens.begin(), result.tokens.end() - 1);
    return result;
}
Json::Value Result::json() const {
    Json::Value j;
    for (auto t : tokens)
        j["tokens"].append(t);
    j["reused"] = Json::UInt64(reused);
    j["finish_reason"] = stopped ? "stop" : "length";
    j["ttft_ms"] = first_ms;
    j["decode_ms"] = decode_ms;
    if (tokens.size() > 1 && decode_ms > 0)
        j["decode_tok_s"] = (tokens.size() - 1) * 1000. / decode_ms;
    return j;
}

// Exceptions may not unwind across the Blood ABI.
template <class F> static uint64_t invoke(uint64_t s, F fn) noexcept {
    auto &a = *reinterpret_cast<Session *>(s);
    try {
        fn(a);
        return 1;
    } catch (const std::exception &ex) {
        a.error = ex.what();
        return 0;
    }
}
extern "C" uint64_t bv_embed(uint64_t s, uint64_t pos, const uint32_t *ids, size_t n) {
    return invoke(s, [&](Session &a) {
        require(n > 0 && n <= unsigned(a.chunk) && pos + n <= unsigned(a.context), "invalid KV range");
        a.pos = pos;
        a.n = n;
        a.device->embed(a.weights.embedding, ids, n, a.buf[X]);
    });
}
extern "C" uint64_t bv_rms(uint64_t s, uint64_t layer, uint64_t w, uint64_t src, uint64_t dst) {
    return invoke(s, [&](Session &a) {
        auto t = a.weights.blocks.at(layer).at(w);
        int width = a.width.at(src);
        require(t.rows == 1 && width == a.width.at(dst) && width % t.cols == 0, "RMS shape mismatch");
        a.device->rms(t, a.buf[src], a.buf[dst], a.n * (width / t.cols), a.plan.epsilon);
    });
}
extern "C" uint64_t bv_linear(uint64_t s, uint64_t layer, uint64_t w, uint64_t src, uint64_t dst) {
    return invoke(s, [&](Session &a) {
        auto t = a.weights.blocks.at(layer).at(w);
        require(a.width.at(src) == t.cols && a.width.at(dst) == t.rows, "linear shape mismatch");
        a.device->linear(t, a.buf[src], a.buf[dst], a.n);
    });
}
extern "C" uint64_t bv_rope(uint64_t s, uint64_t b) {
    return invoke(s, [&](Session &a) {
        require(b == Q || b == K, "invalid RoPE buffer");
        a.device->rope(a.buf[b], a.n, a.width[b] / a.plan.dim, a.plan.dim, a.pos);
    });
}
extern "C" uint64_t bv_attend(uint64_t s, uint64_t l) {
    return invoke(s, [&](Session &a) {
        require(l < unsigned(a.plan.layers), "invalid layer");
        const size_t stride = size_t(a.context) * a.plan.kv();
        auto k = a.kv + 2 * l * stride;
        a.device->attend(a.plan, a.pos, a.n, a.buf[Q], a.buf[K], a.buf[V], k, k + stride, a.scores,
                         a.buf[Attention]);
    });
}
extern "C" uint64_t bv_add(uint64_t s, uint64_t dst, uint64_t src) {
    return invoke(s, [&](Session &a) {
        require(a.width.at(dst) == a.width.at(src), "residual mismatch");
        a.device->add(a.buf[dst], a.buf[src], a.n * a.width[dst]);
    });
}
extern "C" uint64_t bv_swiglu(uint64_t s, uint64_t gate, uint64_t up) {
    return invoke(s, [&](Session &a) {
        require(a.width.at(gate) == a.width.at(up), "SwiGLU mismatch");
        a.device->swiglu(a.buf[gate], a.buf[up], a.n * a.width[up]);
    });
}
extern "C" uint64_t bv_sparse(uint64_t s, uint64_t layer) {
    auto &p = reinterpret_cast<Session *>(s)->plan;
    return layer < p.sparse.size() && p.sparse[layer];
}
extern "C" uint64_t bv_moe(uint64_t s, uint64_t layer) {
    return invoke(s, [&](Session &a) {
        a.device->moe(a.plan, a.weights.moe.at(layer), a.buf[Norm], a.buf[Delta], a.n, a.moe_scratch);
    });
}
extern "C" uint64_t bv_head(uint64_t s, float *out, size_t n) {
    return invoke(s, [&](Session &a) {
        require(n == unsigned(a.plan.vocab), "invalid logits size");
        a.device->rms(a.weights.norm, a.buf[X] + (a.n - 1) * a.plan.hidden, a.buf[Norm], 1,
                      a.plan.epsilon);
        a.device->linear(a.weights.head, a.buf[Norm], a.logits, 1);
        a.device->read(out, a.logits, n);
    });
}
extern "C" uint64_t bv_emit(uint64_t s, uint64_t id, uint64_t stop) {
    return invoke(s, [&](Session &a) { a.on_emit(id, stop != 0); });
}
#ifndef BV_CUDA
std::unique_ptr<Ops> cuda_ops(bool) {
    throw std::runtime_error("rebuild with ./build.sh --cuda");
}
#endif
} // namespace bv
