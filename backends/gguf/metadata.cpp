#include "model.hpp"
#include <fstream>
#include <gguf.h>
#include <set>

namespace bv {
namespace {
using Header = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

Header header(const fs::path &file) {
    require(fs::is_regular_file(file), "missing or invalid GGUF file: " + file.string());
    std::ifstream in(file, std::ios::binary);
    char magic[4];
    require(in.read(magic, 4) && string(magic, 4) == "GGUF",
            "missing or invalid GGUF file: " + file.string());
    Header h(gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
    require(bool(h), "invalid GGUF metadata: " + file.string());
    return h;
}
int integer(gguf_context *h, const string &name, int fallback = 0) {
    auto k = gguf_find_key(h, name.c_str());
    if (k < 0)
        return fallback;
    switch (gguf_get_kv_type(h, k)) {
    case GGUF_TYPE_UINT16:
        return gguf_get_val_u16(h, k);
    case GGUF_TYPE_INT32:
        return gguf_get_val_i32(h, k);
    case GGUF_TYPE_UINT32: {
        auto n = gguf_get_val_u32(h, k);
        require(n <= INT32_MAX, "integer out of range: " + name);
        return n;
    }
    default:
        throw std::runtime_error("wrong GGUF integer type: " + name);
    }
}
string field(gguf_context *h, const char *name) {
    auto k = gguf_find_key(h, name);
    if (k < 0)
        return {};
    require(gguf_get_kv_type(h, k) == GGUF_TYPE_STRING, string("invalid GGUF string: ") + name);
    return gguf_get_val_str(h, k);
}
string padded(int n) {
    auto s = std::to_string(n);
    return string(5 - s.size(), '0') + s;
}
} // namespace

// Read only metadata and tensor ranges. Verify the complete set before
// handing the first shard to libllama so inspect also catches missing data.
Json::Value inspect_gguf(const fs::path &file) {
    auto first = header(file);
    auto h = first.get();
    int count = integer(h, "split.count", 1);
    require(integer(h, "split.no") == 0, "select the first GGUF shard (-00001-of-...)");
    require(count >= 1 && count <= 99999, "invalid GGUF shard count");
    auto arch = field(h, "general.architecture");
    auto type = field(h, "general.type");
    require(!arch.empty() && (type.empty() || type == "model"),
            "expected a GGUF model with general.architecture");
    Json::Value meta;
    meta["engine"] = "zweck-forge";
    meta["family"] = arch;
    meta["backend"] = "llama.cpp";
    meta["format"] = "GGUF";
    meta["version"] = gguf_get_version(h);
    meta["name"] = field(h, "general.name");
    meta["shards"] = count;
    meta["max_context"] = integer(h, arch + ".context_length");
    meta["layers"] = integer(h, arch + ".block_count");
    meta["hidden"] = integer(h, arch + ".embedding_length");
    meta["experts"] = integer(h, arch + ".expert_count");
    auto used = arch + ".expert_used_count";
    auto key = gguf_find_key(h, used.c_str());
    if (key >= 0 && gguf_get_kv_type(h, key) == GGUF_TYPE_ARRAY) {
        // Some families choose a different number of experts per layer.
        auto n = gguf_get_arr_n(h, key);
        require(gguf_get_arr_type(h, key) == GGUF_TYPE_UINT32 && n <= 65536, "invalid per-layer top-k");
        auto counts = static_cast<const uint32_t *>(gguf_get_arr_data(h, key));
        for (size_t i = 0; i < n; ++i)
            meta["experts_per_token"].append(counts[i]);
    } else
        meta["experts_per_token"] = integer(h, used);
    meta["chat_template"] = gguf_find_key(h, "tokenizer.chat_template") >= 0;
    auto suffix = "-00001-of-" + padded(count) + ".gguf";
    auto path = file.string();
    if (count > 1)
        require(path.size() > suffix.size() &&
                    path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0,
                "expected first standard GGUF split filename ending with " + suffix);
    uint64_t bytes = 0;
    std::set<string> tensors;
    for (int i = 0; i < count; ++i) {
        fs::path part = file;
        Header other(nullptr, gguf_free);
        if (i) {
            part = path.substr(0, path.size() - suffix.size()) + "-" + padded(i + 1) + "-of-" +
                   padded(count) + ".gguf";
            other = header(part);
        }
        auto g = i ? other.get() : h;
        require(integer(g, "split.no", 0) == i && integer(g, "split.count", 1) == count &&
                    integer(g, "split.tensors.count") == integer(h, "split.tensors.count"),
                "inconsistent GGUF shard metadata: " + part.string());
        auto size = fs::file_size(part);
        bytes += size;
        auto start = gguf_get_data_offset(g);
        require(size >= start, "truncated GGUF header: " + part.string());
        for (int64_t j = 0; j < gguf_get_n_tensors(g); ++j) {
            auto offset = gguf_get_tensor_offset(g, j);
            require(offset <= size - start && gguf_get_tensor_size(g, j) <= size - start - offset,
                    "truncated GGUF tensor in " + part.string());
            require(tensors.insert(gguf_get_tensor_name(g, j)).second, "duplicate GGUF tensor");
            auto key = ggml_type_name(gguf_get_tensor_type(g, j));
            auto &types = meta["tensor_types"];
            types[key] = types.get(key, 0).asInt() + 1;
        }
    }
    require(!tensors.empty() && (count == 1 || integer(h, "split.tensors.count") == int(tensors.size())),
            "empty or incomplete GGUF model");
    meta["tensors"] = Json::UInt64(tensors.size());
    meta["file_bytes"] = Json::UInt64(bytes);
    return meta;
}
} // namespace bv
