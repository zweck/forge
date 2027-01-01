#pragma once
#include "ops.hpp"

namespace bv {
struct GgufOptions {
    int gpu_layers = 0;
    bool cpu_experts = false;
    int cache_mib = 0;
    int kv_bits = 16;
    int prefill_batch = 128;
};

// Built as a plugin so native inference can run without llama.cpp libraries.
struct GgufBackend {
    virtual ~GgufBackend() = default;
    virtual Json::Value inspect(const fs::path &file) = 0;
    virtual int load(bool vocab_only, int context, const GgufOptions &options) = 0;
    virtual Ids encode(const Json::Value &request, bool prewarm) = 0;
    virtual string piece(uint32_t id) const = 0;
    virtual Json::Value prewarm(const Ids &) = 0;
    virtual Result generate(const Ids &, int cap, bool reuse,
                            const std::function<void(uint32_t, bool)> &emit) = 0;
    virtual const float *logits() const = 0;
};
} // namespace bv
