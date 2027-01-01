#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <json/json.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bv {
namespace fs = std::filesystem;
using Ids = std::vector<uint32_t>;
using std::string;
inline void require(bool ok, const string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
Json::Value parse(const char *bytes, size_t count);
Json::Value json_file(const fs::path &path);
string json_line(const Json::Value &value);
int positive(const Json::Value &v, const string &name, int cap = 1048576);

enum class Family { Qwen3, NemoChonk, GGUF };
struct Plan {
    Family family;
    int hidden, ff, heads, kv_heads, dim, layers, vocab, limit;
    float epsilon, theta;
    bool tied;
    Ids stops;
    int experts = 0, top_k = 0, moe_ff = 0;
    bool normalize = false;
    std::vector<bool> sparse{};
    int q() const { return heads * dim; }
    int kv() const { return kv_heads * dim; }
    Json::Value describe() const;
};
Plan identify(const fs::path &path);

enum class DType { BF16, F16, F32 };
struct Tensor {
    const void *data = nullptr;
    int rows = 0, cols = 0;
    DType type = DType::F32;
    int planes = 0;
    size_t bytes() const {
        return size_t(planes ? planes : 1) * rows * cols * (type == DType::F32 ? 4 : 2);
    }
};
// Positional interface between the shape binder and the dense Blood graph.
enum Weight {
    InputNorm,
    Query,
    Key,
    Value,
    QueryNorm,
    KeyNorm,
    Output,
    PostNorm,
    GateProj,
    UpProj,
    DownProj,
    WeightCount
};
struct Expert {
    Tensor gate, up, down;
};
struct MoeLayer {
    Tensor router;
    std::vector<Expert> experts;
    const Expert *gpu = nullptr;
};
struct Mapping;
struct Weights {
    std::vector<std::shared_ptr<Mapping>> files;
    std::vector<std::array<Tensor, WeightCount>> blocks;
    std::vector<MoeLayer> moe;
    size_t expert_bytes = 0;
    Tensor embedding, norm, head;
    size_t bytes = 0;
    explicit Weights(const fs::path &path, const Plan &plan);
};
} // namespace bv
