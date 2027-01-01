#pragma once
#include "ops.hpp"

namespace bv {
// Built as a plugin so native inference can run without llama.cpp libraries.
struct GgufBackend {
    virtual ~GgufBackend() = default;
    virtual Json::Value inspect(const fs::path &file) = 0;
    virtual int load(bool vocab_only, int context, int gpu_layers, bool cpu_experts, int cache_mib) = 0;
    virtual Ids encode(const Json::Value &request) = 0;
    virtual string piece(uint32_t id) const = 0;
    virtual Result generate(const Ids &, int cap, const std::function<void(uint32_t, bool)> &emit) = 0;
    virtual const float *logits() const = 0;
};
} // namespace bv
