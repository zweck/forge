#include "gguf_backend.hpp"
#include "tokenizer.hpp"
#include <charconv>
#include <dlfcn.h>
#include <iostream>
#include <regex>
#include <unicode/unistr.h>
#include <unistd.h>

namespace bv {
static void usage() {
    std::cout << R"(zweck/forge | Blood v4 + optional llama.cpp GGUF
  forge --logo                      print the ASCII wordmark
  forge inspect MODEL
  forge tokenize MODEL (--prompt TEXT | --chat TEXT)
  forge generate MODEL (--prompt TEXT | --chat TEXT | --ids '[1,2]') [options]
  forge batch MODEL [options]       one JSON request per line
  forge serve MODEL [options]       local Python HTTP adapter

MODEL is a native model directory, GGUF file, first shard or unambiguous GGUF directory.
Qwen3 / GGUF:  --cuda (default CPU) --context N --max-tokens N --json --logits
               --cuda --cpu-experts (MoE only)
               --no-cache (disable prefix reuse)
Native Qwen3:  --chunk 1..8
GGUF:          --gpu-layers N (positive, implies CUDA)
               --expert-cache-mib N (with --cpu-experts)
               --kv-bits 16|8|4 (default 16) --prefill-batch N (default 128)
               batch: {"prewarm":true,"chat":"document..."} or serve: POST /v1/prewarm
NemoChonk:     inspect, tokenize, generate or serve (Python), e.g. --cuda --mtp --dense-fp8
               --expert-cache-mib N --cpu-expert-layers N --kv-bits 16|8|4
               --expert-io N --host-cache-mib N --rank-prefill --host-embeddings --duplex
)";
}
static void adapter(const Plan &plan, int argc, char **argv) {
    const auto root = fs::canonical("/proc/self/exe").parent_path().parent_path();
    auto script = plan.family == Family::NemoChonk ? root / "backends/nemochonk/tools/server.py"
                                                   : root / "tools/serve.py";
    bool nemo_cli = string(argv[1]) != "serve";
    if (nemo_cli)
        script = root / "tools/nemo.py";
    const char *py = getenv("PY");
    std::vector<string> args = {py ? py : "python3", "-Bu", script.string()};
    for (int i = nemo_cli ? 1 : 2; i < argc; i++)
        args.emplace_back(argv[i]);
    std::vector<char *> raw;
    for (auto &value : args)
        raw.push_back(value.data());
    raw.push_back(nullptr);
    execvp(raw[0], raw.data());
    throw std::runtime_error("cannot start Python adapter, check PY");
}
static int number(const string &s, const string &name) {
    int n;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    require(r.ec == std::errc() && r.ptr == s.data() + s.size() && n > 0, "invalid " + name);
    return n;
}
static void emit(const Json::Value &v) {
    std::cout << json_line(v) << std::endl;
}

static fs::path model_path(const fs::path &input) {
    if (!fs::is_directory(input) || fs::exists(input / "config.json") ||
        fs::exists(input / "params.json"))
        return input;
    fs::path found;
    const std::regex shard(R"(.*-([0-9]{5})-of-[0-9]{5}\.gguf)");
    for (auto &entry : fs::directory_iterator(input)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".gguf")
            continue;
        std::smatch match;
        string name = entry.path().filename().string();
        if (std::regex_match(name, match, shard) && match[1] != "00001")
            continue;
        require(found.empty(), "multiple GGUF models here. Specify one file explicitly");
        found = entry.path();
    }
    require(!found.empty(), "missing native config or first GGUF shard");
    return found;
}
static std::unique_ptr<GgufBackend> load_plugin() {
    auto path = fs::canonical("/proc/self/exe").parent_path() / "forge-gguf.so";
    // The plugin and its runtime remain loaded for the life of this process.
    auto handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle)
        throw std::runtime_error(string("GGUF unavailable. Run backends/gguf/build.sh. ") + dlerror());
    auto factory = reinterpret_cast<GgufBackend *(*)()>(dlsym(handle, "forge_gguf_v3"));
    require(factory, "incompatible GGUF plugin. Rebuild Forge and the plugin together");
    return std::unique_ptr<GgufBackend>(factory());
}

int cli(int argc, char **argv) {
    if (argc == 1 || string(argv[1]) == "--help") {
        usage();
        return 0;
    }
    require(argc >= 3, "missing model path");
    string cmd = argv[1];
    fs::path root = model_path(argv[2]);
    std::unique_ptr<GgufBackend> gguf;
    Plan plan{};
    Json::Value meta;
    if (!fs::is_directory(root) && (root.extension() == ".gguf" || fs::is_regular_file(root))) {
        gguf = load_plugin();
        meta = gguf->inspect(root);
        plan.family = Family::GGUF;
        plan.limit = meta["max_context"].asInt();
        plan.experts = meta["experts"].asInt();
    } else {
        plan = identify(root);
        meta = plan.describe();
    }
    if (cmd == "inspect") {
        require(argc == 3, "inspect takes one model path");
        emit(meta);
        return 0;
    }
    if (cmd == "serve" || (plan.family == Family::NemoChonk && (cmd == "generate" || cmd == "tokenize")))
        adapter(plan, argc, argv);
    require(plan.family != Family::NemoChonk, "batch is available for native Qwen3 and GGUF");
    require(plan.limit > 0, "model lacks a valid context length");
    GgufOptions options;
    auto &gpu_layers = options.gpu_layers;
    auto &cpu_experts = options.cpu_experts;
    auto &cache_mib = options.cache_mib;
    bool batch = cmd == "batch", cuda = false, format_json = batch, cache = true;
    require(batch || cmd == "tokenize" || cmd == "generate", "invalid command, see --help");
    int context = std::min(plan.limit, 512), chunk = 8, limit = 32;
    Json::Value initial(Json::objectValue);
    for (int i = 3; i < argc; i++) {
        string opt = argv[i];
        auto next = [&]() {
            require(i + 1 < argc, "missing value for " + opt);
            return string(argv[++i]);
        };
        if (opt == "--cuda")
            cuda = true;
        else if (opt == "--cpu-experts")
            cpu_experts = true;
        else if (gguf && opt == "--gpu-layers") {
            gpu_layers = number(next(), opt);
            cuda = true;
        } else if (gguf && opt == "--expert-cache-mib")
            cache_mib = number(next(), opt);
        else if (gguf && cmd != "tokenize" && opt == "--kv-bits") {
            options.kv_bits = number(next(), opt);
            require(options.kv_bits == 4 || options.kv_bits == 8 || options.kv_bits == 16,
                    "--kv-bits must be 4, 8 or 16");
        } else if (gguf && cmd != "tokenize" && opt == "--prefill-batch")
            options.prefill_batch = number(next(), opt);
        else if (opt == "--no-cache")
            cache = false;
        else if (opt == "--json")
            format_json = true;
        else if (opt == "--max-tokens")
            limit = number(next(), opt);
        else if (opt == "--context")
            context = number(next(), opt);
        else if (!gguf && opt == "--chunk")
            chunk = number(next(), opt);
        else if (!batch && opt == "--logits") {
            initial["logits"] = true;
            format_json = true;
        } else if (!batch && (opt == "--prompt" || opt == "--chat"))
            initial[opt.substr(2)] = next();
        else if (!batch && opt == "--ids") {
            auto raw = next();
            initial["ids"] = parse(raw.data(), raw.size());
            format_json = true;
        } else
            throw std::runtime_error("unknown option " + opt);
    }
    require(!cpu_experts || (plan.experts && cuda), "--cpu-experts requires MoE and CUDA");
    require(!cache_mib || cpu_experts, "--expert-cache-mib requires --cpu-experts on GGUF");
    if (cuda && !gpu_layers)
        gpu_layers = -1;
    require(context <= plan.limit && chunk <= 8, "invalid context or chunk");
    std::unique_ptr<Tokenizer> codec;
    std::unique_ptr<Session> session;
    if (gguf)
        plan.vocab = gguf->load(cmd == "tokenize", context, options);
    else if (cmd != "tokenize")
        session = std::make_unique<Session>(root, plan, cuda, context, chunk, cpu_experts);
    auto piece = [&](uint32_t id) { return gguf ? gguf->piece(id) : codec->piece(id); };
    auto decode = [&](const Ids &ids) {
        if (!gguf)
            return codec->decode(ids);
        string text;
        for (auto id : ids)
            text += piece(id);
        // A token cap may split a UTF-8 sequence. Keep emitted JSON valid.
        string cleaned;
        return icu::UnicodeString::fromUTF8(text).toUTF8String(cleaned);
    };
    auto run = [&](const Json::Value &req) {
        require(req.isObject() &&
                    int(req.isMember("ids")) + req.isMember("prompt") + req.isMember("chat") +
                            req.isMember("messages") ==
                        1 &&
                    (gguf || !req.isMember("messages")),
                gguf ? "supply exactly one of prompt, chat, messages or ids"
                     : "supply exactly one of prompt, chat or ids");
        require(req.get("prewarm", false).isBool(), "prewarm must be a boolean");
        const bool prewarm = req.get("prewarm", false).asBool();
        if (gguf)
            require(req.get("cache", true).isBool(), "cache must be a boolean");
        if (prewarm) {
            require(gguf && batch, "prewarm requires a persistent GGUF worker");
            require(cache && req.get("cache", true).asBool(), "prewarm requires caching");
            for (const auto &key : req.getMemberNames())
                require(key == "prewarm" || key == "prompt" || key == "chat" || key == "messages" ||
                            key == "ids" || key == "cache",
                        "unsupported prewarm field: " + key);
        }
        Ids ids;
        bool text = !req.isMember("ids");
        if (text && gguf) {
            ids = gguf->encode(req, prewarm);
        } else if (text) {
            bool chat = req.isMember("chat");
            const auto &prompt = req[chat ? "chat" : "prompt"];
            require(prompt.isString(), "text input must be a string");
            if (!codec)
                codec = std::make_unique<Tokenizer>(root, plan.vocab);
            auto s = prompt.asString();
            if (chat)
                s = "<|im_start|>user\n" + s +
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            ids = codec->encode(s);
        } else {
            require(req["ids"].isArray(), "expected an array of token IDs");
            for (const auto &t : req["ids"]) {
                require(t.type() == Json::intValue && t.isUInt() && t.asUInt() < unsigned(plan.vocab),
                        "invalid token ID");
                ids.push_back(t.asUInt());
            }
        }
        if (prewarm) {
            auto j = gguf->prewarm(ids);
            j["device"] = cuda ? "cuda" : "cpu";
            j["backend"] = meta["backend"];
            j["family"] = meta["family"];
            emit(j);
            return;
        }
        if (cmd == "tokenize" || req.get("tokenize", false).asBool()) {
            Json::Value obj;
            obj["ids"] = Json::Value(Json::arrayValue);
            for (auto t : ids)
                obj["ids"].append(t);
            if (text)
                obj["text"] = decode(ids);
            emit(obj);
            return;
        }
        int cap = positive(req.get("max_tokens", limit), "max_tokens", context);
        bool stream = batch && req.get("stream", false).asBool();
        auto callback = [&](uint32_t id, bool stop) {
            if (stream) {
                Json::Value event;
                event["token"] = id;
                event["bytes"] = Json::Value(Json::arrayValue);
                if (text && !stop)
                    for (unsigned char c : piece(id))
                        event["bytes"].append(int(c));
                emit(event);
            } else if (text && !format_json && !stop)
                std::cout << piece(id) << std::flush;
        };
        const bool reuse = cache && req.get("cache", true).asBool();
        auto result = gguf ? gguf->generate(ids, cap, reuse, callback)
                           : session->generate(ids, cap, reuse, callback);
        if (!format_json) {
            std::cout << std::endl;
            return;
        }
        auto j = result.json();
        j["device"] = cuda ? "cuda" : "cpu";
        j["prompt_tokens"] = int(ids.size());
        j["backend"] = meta["backend"];
        j["family"] = meta["family"];
        if (gguf) {
            j["file_bytes"] = meta["file_bytes"];
            j["gpu_layers_requested"] = gpu_layers;
            j["cpu_experts"] = cpu_experts;
            j["expert_cache_mib_requested"] = cache_mib;
            j["kv_bits_requested"] = options.kv_bits;
            j["prefill_batch"] = std::min(context, options.prefill_batch);
        } else {
            if (plan.experts) {
                j["expert_device"] = cuda && !cpu_experts ? "cuda" : "cpu";
                j["expert_bytes"] = Json::UInt64(session->weights.expert_bytes);
            }
            j["weight_bytes"] = Json::UInt64(session->weights.bytes);
            j["workspace_bytes"] = Json::UInt64(session->workspace_bytes);
        }
        if (text) {
            auto answer = result.tokens;
            if (result.stopped)
                answer.pop_back();
            j["text"] = decode(answer);
        }
        if (req.get("logits", false).asBool()) {
            auto row = gguf ? gguf->logits() : session->host_logits.data();
            for (int i = 0; i < plan.vocab; ++i)
                j["logits"].append(row[i]);
        }
        emit(j);
    };
    if (batch) {
        string line;
        while (std::getline(std::cin, line)) {
            try {
                run(parse(line.data(), line.size()));
            } catch (const std::exception &e) {
                Json::Value failure;
                failure["error"] = e.what();
                emit(failure);
            }
        }
    } else
        run(initial);
    return 0;
}
} // namespace bv
int main(int argc, char **argv) {
    try {
        return bv::cli(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << bv::fs::path(argv[0]).filename().string() << ": " << e.what() << '\n';
        return 1;
    }
}
