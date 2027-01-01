#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bv {
Json::Value parse(const char *bytes, size_t count) {
    Json::CharReaderBuilder builder;
    Json::CharReaderBuilder::strictMode(&builder.settings_);
    builder["strictRoot"] = false;
    builder["stackLimit"] = 128;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value obj;
    string err;
    if (!reader->parse(bytes, bytes + count, &obj, &err))
        throw std::runtime_error("malformed or duplicate JSON field: " + err);
    return obj;
}
Json::Value json_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto n = file.tellg();
    require(n > 0 && n <= 128 * 1024 * 1024, "missing or invalid " + path.string());
    string s(size_t(n), '\0');
    file.seekg(0);
    require(bool(file.read(s.data(), n)), "short read: " + path.string());
    return parse(s.data(), s.size());
}
string json_line(const Json::Value &value) {
    Json::StreamWriterBuilder w;
    w["indentation"] = "";
    w["emitUTF8"] = true;
    return Json::writeString(w, value);
}
int positive(const Json::Value &v, const string &name, int cap) {
    require(v.type() == Json::intValue && v.isInt() && v.asInt() > 0 && v.asInt() <= cap,
            "invalid " + name);
    return v.asInt();
}
static float scalar(const Json::Value &v, const string &name) {
    require(v.isNumeric() && std::isfinite(v.asFloat()) && v.asFloat() > 0, "invalid " + name);
    return v.asFloat();
}
static bool flag(const Json::Value &v, const string &name) {
    require(v.isNull() || v.isBool(), "invalid " + name);
    return v.isBool() && v.asBool();
}
static void stops(Plan &p, Json::Value ids) {
    if (ids.isNull())
        return;
    if (!ids.isArray()) {
        auto single = ids;
        ids = Json::Value(Json::arrayValue);
        ids.append(single);
    }
    for (const auto &id : ids) {
        require(id.type() == Json::intValue && id.isUInt() && id.asUInt() < unsigned(p.vocab),
                "bad EOS id");
        if (std::find(p.stops.begin(), p.stops.end(), id.asUInt()) == p.stops.end())
            p.stops.push_back(id.asUInt());
    }
}
Plan identify(const fs::path &root) {
    if (fs::exists(root / "params.json")) {
        const auto c = json_file(root / "params.json");
        require(c["hybrid_layer_pattern"] ==
                        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" &&
                    c["dim"] == 3072 && c["vocab_size"] == 262144 && c["n_layers"] == 72 &&
                    c["n_heads"] == 16 && c["n_kv_heads"] == 1 && c["head_dim"] == 256 &&
                    c["moe"]["num_experts"] == 512,
                "unsupported params.json");
        // The pinned backend additionally validates the exact params.json hash.
        return {Family::NemoChonk, 3072, 12288, 16, 1, 256, 72, 262144, 65536, 1e-5f, 0, false, {2}};
    }
    const auto c = json_file(root / "config.json");
    const bool moe = c["model_type"] == "qwen3_moe";
    require(moe || c["model_type"] == "qwen3",
            "unsupported native model_type (expected qwen3, qwen3_moe or NemoChonk). For other families "
            "use a supported GGUF file.");
    const auto &arch = c["architectures"];
    require(arch.isNull() || (arch.isArray() && arch.size() == 1 &&
                              arch[0] == (moe ? "Qwen3MoeForCausalLM" : "Qwen3ForCausalLM")),
            "unsupported Qwen3 architecture");
    Plan p{};
    p.family = Family::Qwen3;
    p.hidden = positive(c["hidden_size"], "hidden_size");
    p.ff = positive(c["intermediate_size"], "intermediate_size");
    p.layers = positive(c["num_hidden_layers"], "num_hidden_layers", 1024);
    p.heads = positive(c["num_attention_heads"], "num_attention_heads", 2048);
    p.kv_heads = c["num_key_value_heads"].isNull()
                     ? p.heads
                     : positive(c["num_key_value_heads"], "num_key_value_heads", p.heads);
    p.dim = positive(c.get("head_dim", moe ? p.hidden / p.heads : 128), "head_dim", 512);
    p.sparse.assign(p.layers, false);
    if (moe) {
        require(!c.isMember("num_experts") || !c.isMember("num_local_experts") ||
                    c["num_experts"] == c["num_local_experts"],
                "conflicting expert counts");
        p.experts = positive(c.get("num_experts", c["num_local_experts"]), "num_experts", 1024);
        p.top_k = positive(c["num_experts_per_tok"], "num_experts_per_tok", p.experts);
        p.moe_ff = positive(c["moe_intermediate_size"], "moe_intermediate_size");
        p.normalize = flag(c["norm_topk_prob"], "norm_topk_prob");
        int step = positive(c.get("decoder_sparse_step", 1), "decoder_sparse_step");
        for (int l = 0; l < p.layers; ++l)
            p.sparse[l] = (l + 1) % step == 0;
        auto &dense = c["mlp_only_layers"];
        require(dense.isNull() || dense.isArray(), "invalid mlp_only_layers");
        for (const auto &l : dense) {
            require(l.type() == Json::intValue && l.isUInt() && l.asUInt() < unsigned(p.layers),
                    "invalid dense layer");
            p.sparse[l.asUInt()] = false;
        }
        require(std::count(p.sparse.begin(), p.sparse.end(), true) * p.experts <= 131072,
                "too many expert matrices");
    }
    p.vocab = positive(c["vocab_size"], "vocab_size", 4194304);
    p.limit = positive(c["max_position_embeddings"], "max_position_embeddings", 16777216);
    p.epsilon = scalar(c.get("rms_norm_eps", 1e-6), "rms_norm_eps");
    p.tied = flag(c["tie_word_embeddings"], "tie_word_embeddings");
    require(p.heads % p.kv_heads == 0 && p.dim % 2 == 0,
            "invalid grouped-query heads or odd rotary dimension");
    require(c.get("hidden_act", "silu") == "silu" && !flag(c["attention_bias"], "attention_bias") &&
                !flag(c["mlp_bias"], "mlp_bias") &&
                !flag(c["use_sliding_window"], "use_sliding_window") &&
                c["quantization_config"].isNull() &&
                (moe || (c["num_experts"].isNull() && c["num_local_experts"].isNull())),
            "unsupported activation, bias, sliding window, quantization or expert configuration");
    if (!c["layer_types"].isNull()) {
        require(c["layer_types"].isArray() && int(c["layer_types"].size()) == p.layers,
                "invalid layer_types");
        for (const auto &kind : c["layer_types"])
            require(kind == "full_attention", "only full_attention is supported");
    }
    const auto &rope = c["rope_parameters"];
    require((rope.isNull() || rope.isObject()) && rope.get("rope_type", "default") == "default" &&
                rope.get("type", "default") == "default" && rope["factor"].isNull() &&
                c["rope_scaling"].isNull() && c.get("partial_rotary_factor", 1.).asDouble() == 1. &&
                rope.get("partial_rotary_factor", 1.).asDouble() == 1.,
            "scaled or partial RoPE unsupported");
    p.theta = scalar(rope.get("rope_theta", c.get("rope_theta", 10000.)), "rope_theta");
    stops(p, c["eos_token_id"]);
    if (fs::exists(root / "generation_config.json"))
        stops(p, json_file(root / "generation_config.json")["eos_token_id"]);
    return p;
}
Json::Value Plan::describe() const {
    Json::Value v;
    v["engine"] = "zweck-forge";
    v["runtime"] = "blood-v4";
    v["family"] = family == Family::Qwen3 ? "qwen3" : "nemochonk";
    if (family == Family::NemoChonk) {
        v["expert_pair_bytes"] = 3342336;
        v["expert_offload"] = true;
        for (int bits : {16, 8, 4})
            v["cuda_kv_bits"].append(bits);
    }
    v["backend"] = family == Family::Qwen3 ? "dense" : "v3.4";
    if (experts) {
        v["family"] = "qwen3_moe";
        v["backend"] = "blood-moe";
        v["experts"] = experts;
        v["experts_per_token"] = top_k;
        v["expert_intermediate"] = moe_ff;
        v["norm_topk_prob"] = normalize;
        v["sparse_layers"] = int(std::count(sparse.begin(), sparse.end(), true));
    }
    v["vocab"] = vocab;
    v["hidden"] = hidden;
    v["layers"] = layers;
    v["head_dim"] = dim;
    v["attention_heads"] = heads;
    v["kv_heads"] = kv_heads;
    v["max_context"] = limit;
    v["intermediate"] = ff;
    v["tied"] = tied;
    if (family == Family::Qwen3) {
        v["rope_theta"] = theta;
        v["kv_bytes_per_token"] = Json::UInt64(2ull * layers * kv() * sizeof(float));
    }
    for (auto t : stops)
        v["eos"].append(t);
    return v;
}

struct Mapping {
    size_t size;
    const char *data;
    explicit Mapping(const fs::path &path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        require(fd >= 0, "cannot open " + path.string());
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 10) {
            close(fd);
            throw std::runtime_error("invalid safetensors file");
        }
        size = st.st_size;
        data = static_cast<const char *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        require(data != MAP_FAILED, "mmap failed");
    }
    ~Mapping() { munmap(const_cast<char *>(data), size); }
    Mapping(const Mapping &) = delete;
};

Weights::Weights(const fs::path &root, const Plan &p) {
    require(p.family == Family::Qwen3, "wrong weight layout");
    std::map<string, Tensor> expected;
    auto want = [&](string key, int rows, int cols) {
        expected.emplace(key, Tensor{nullptr, rows, cols});
    };
    want("model.embed_tokens.weight", p.vocab, p.hidden);
    want("lm_head.weight", p.vocab, p.hidden);
    want("model.norm.weight", 0, p.hidden);
    const std::array<string, WeightCount> keys = {
        "input_layernorm",  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj", "post_attention_layernorm",
        "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj"};
    const int rows[] = {0, p.q(), p.kv(), p.kv(), 0, 0, p.hidden, 0, p.ff, p.ff, p.hidden};
    const int cols[] = {p.hidden, p.hidden, p.hidden, p.hidden, p.dim, p.dim,
                        p.q(),    p.hidden, p.hidden, p.hidden, p.ff};
    auto name = [&](int layer, int w) {
        return "model.layers." + std::to_string(layer) + "." + keys[w] + ".weight";
    };
    // Both Hugging Face layouts bind to the same per-expert views. Packed
    // tensors are split by pointer arithmetic and never duplicated on the host.
    auto prefix = [](int l) { return "model.layers." + std::to_string(l) + ".mlp."; };
    auto expert = [&](int l, int e, int w) {
        return prefix(l) + "experts." + std::to_string(e) + "." + keys[w].substr(4) + ".weight";
    };
    for (int l = 0; l < p.layers; l++) {
        for (int w = 0; w < (p.sparse[l] ? GateProj : WeightCount); w++)
            want(name(l, w), rows[w], cols[w]);
        if (!p.sparse[l])
            continue;
        auto key = prefix(l);
        want(key + "gate.weight", p.experts, p.hidden);
        expected[key + "experts.gate_up_proj"] =
            Tensor{nullptr, 2 * p.moe_ff, p.hidden, DType::F32, p.experts};
        expected[key + "experts.down_proj"] = Tensor{nullptr, p.hidden, p.moe_ff, DType::F32, p.experts};
        for (int e = 0; e < p.experts; ++e) {
            want(expert(l, e, GateProj), p.moe_ff, p.hidden);
            want(expert(l, e, UpProj), p.moe_ff, p.hidden);
            want(expert(l, e, DownProj), p.hidden, p.moe_ff);
        }
    }
    const auto index_path = root / "model.safetensors.index.json";
    const bool indexed = fs::exists(index_path);
    std::set<string> shards;
    Json::Value index;
    if (indexed) {
        index = json_file(index_path)["weight_map"];
        require(index.isObject() && !index.empty(), "missing weight_map");
        for (auto it = index.begin(); it != index.end(); ++it) {
            require(expected.count(it.name()) && it->isString(), "bad shard entry " + it.name());
            auto file = it->asString();
            require(fs::path(file).filename() == file && fs::path(file).extension() == ".safetensors" &&
                        file.find('\0') == string::npos,
                    "unsafe shard path");
            shards.insert(file);
        }
    } else
        shards.insert("model.safetensors");
    size_t seen = 0;
    for (const auto &file : shards) {
        auto m = std::make_shared<Mapping>(root / file);
        files.push_back(m);
        uint64_t n;
        memcpy(&n, m->data, 8);
        require(n <= m->size - 8 && n <= 100 * 1024 * 1024 && n % 8 == 0,
                "invalid safetensors header length");
        const auto header = parse(m->data + 8, n);
        require(header.isObject(), "invalid safetensors header");
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        for (auto it = header.begin(); it != header.end(); ++it) {
            string key = it.name();
            if (key == "__metadata__")
                continue;
            require(expected.count(key) && (!indexed || index[key] == file),
                    "unexpected or misplaced tensor " + key);
            auto &t = expected.at(key);
            require(!t.data, "duplicate tensor " + key);
            const auto &shape = (*it)["shape"];
            Json::Value dims(Json::arrayValue);
            if (t.planes)
                dims.append(t.planes);
            if (t.rows)
                dims.append(t.rows);
            dims.append(t.cols);
            require(shape == dims, "wrong shape for " + key);
            if (!t.rows)
                t.rows = 1;
            const auto &dtype = (*it)["dtype"];
            require(dtype == "BF16" || dtype == "F16" || dtype == "F32", "unsupported dtype for " + key);
            t.type = dtype == "BF16" ? DType::BF16 : (dtype == "F16" ? DType::F16 : DType::F32);
            const auto &offsets = (*it)["data_offsets"];
            require(offsets.isArray() && offsets.size() == 2 && offsets[0].isUInt64() &&
                        offsets[1].isUInt64(),
                    "invalid offsets for " + key);
            require(offsets[0].type() != Json::realValue && offsets[1].type() != Json::realValue,
                    "fractional tensor offset");
            auto start = offsets[0].asUInt64(), end = offsets[1].asUInt64();
            require(start < end && end <= m->size - 8 - n && end - start == t.bytes() &&
                        start % (t.type == DType::F32 ? 4 : 2) == 0,
                    "incorrect tensor extent " + key);
            intervals.emplace_back(start, end);
            t.data = m->data + 8 + n + start;
            bytes += t.bytes();
            ++seen;
        }
        std::sort(intervals.begin(), intervals.end());
        uint64_t cursor = 0;
        for (auto span : intervals) {
            require(span.first == cursor, "gap or overlap in " + file);
            cursor = span.second;
        }
        require(cursor == m->size - 8 - n, "trailing tensor data");
    }
    require(!indexed || seen == index.size(), "shard index and files disagree");
    for (const auto &[key, t] : expected)
        require(t.data || (key == "lm_head.weight" && p.tied) ||
                    key.find(".mlp.experts.") != string::npos,
                "missing " + key);
    embedding = expected.at("model.embed_tokens.weight");
    norm = expected.at("model.norm.weight");
    head = expected.at("lm_head.weight");
    if (p.tied) {
        if (head.data) {
            require(head.type == embedding.type && memcmp(head.data, embedding.data, head.bytes()) == 0,
                    "tie_word_embeddings conflicts with stored lm_head");
            bytes -= head.bytes();
        }
        head = embedding;
    }
    blocks.resize(p.layers);
    moe.resize(p.layers);
    auto slice = [](Tensor t, int rows, int i) {
        t.planes = 0;
        t.rows = rows;
        t.data = static_cast<const char *>(t.data) + size_t(i) * t.bytes();
        return t;
    };
    for (int l = 0; l < p.layers; l++) {
        for (int w = 0; w < (p.sparse[l] ? GateProj : WeightCount); w++)
            blocks[l][w] = expected.at(name(l, w));
        if (!p.sparse[l])
            continue;
        auto key = prefix(l);
        auto &layer = moe[l];
        layer.router = expected.at(key + "gate.weight");
        expert_bytes += layer.router.bytes();
        auto gu = expected.at(key + "experts.gate_up_proj");
        auto down = expected.at(key + "experts.down_proj");
        require(bool(gu.data) == bool(down.data), "incomplete packed experts in " + key);
        for (int e = 0; e < p.experts; ++e) {
            Expert view{expected.at(expert(l, e, GateProj)), expected.at(expert(l, e, UpProj)),
                        expected.at(expert(l, e, DownProj))};
            if (gu.data) {
                require(!view.gate.data && !view.up.data && !view.down.data,
                        "mixed expert layouts in " + key);
                view = {slice(gu, p.moe_ff, 2 * e), slice(gu, p.moe_ff, 2 * e + 1),
                        slice(down, p.hidden, e)};
            }
            require(view.gate.data && view.up.data && view.down.data,
                    "missing expert " + std::to_string(e) + " in " + key);
            layer.experts.push_back(view);
            expert_bytes += view.gate.bytes() + view.up.bytes() + view.down.bytes();
        }
    }
}
} // namespace bv
