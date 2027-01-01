#include "gguf_backend.hpp"
#include <algorithm>
#include <chat.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <llama.h>

namespace bv {
Json::Value inspect_gguf(const fs::path &file);
namespace {
using Clock = std::chrono::steady_clock;
struct Runtime {
    Runtime() {
        llama_log_set(
            [](ggml_log_level level, const char *msg, void *) {
                static const bool verbose = std::getenv("FORGE_GGUF_VERBOSE") != nullptr;
                if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN ||
                    (verbose && level == GGML_LOG_LEVEL_INFO))
                    std::fputs(msg, stderr);
            },
            nullptr);
        llama_backend_init();
    }
    ~Runtime() { llama_backend_free(); }
};

class Llama final : public GgufBackend {
    fs::path path;
    std::unique_ptr<Runtime> runtime;
    std::vector<ggml_backend_dev_t> devices;
    llama_model_tensor_buft_override overrides[2]{};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr,
                                                                            llama_batch_ext_free};
    common_chat_templates_ptr templates;
    const llama_vocab *vocab = nullptr;
    int context = 0;
    int size = 0;

    void forward(const uint32_t *ids, int count, int pos) {
        const int tile = llama_n_batch(ctx.get());
        while (count > 0) {
            llama_batch_ext_clear(batch.get());
            int n = std::min(tile, count);
            for (int j = 0; j < n; ++j, ++pos) {
                int idx = llama_batch_ext_add_token(batch.get(), 0, *ids++);
                require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos),
                        "GGUF batch rejected input");
            }
            if (n == count)
                require(llama_batch_ext_set_output_logits(batch.get(), n - 1, true),
                        "cannot select GGUF logits");
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "GGUF decode failed");
            count -= n;
        }
    }

  public:
    Json::Value inspect(const fs::path &file) override {
        path = file;
        return inspect_gguf(path);
    }

    int load(bool vocab_only, int limit, const GgufOptions &options) override {
        runtime = std::make_unique<Runtime>();
        auto mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts = false; // preserve mmap on CPU under tight RAM limits
        mp.vocab_only = vocab_only;
        mp.n_gpu_layers = vocab_only ? 0 : options.gpu_layers;
        if (mp.n_gpu_layers) {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto dev = ggml_backend_dev_get(i);
                if (string(ggml_backend_dev_name(dev)).rfind("CUDA", 0) == 0)
                    devices.push_back(dev);
            }
            require(!devices.empty(), "no CUDA device in this llama.cpp build");
        }
        devices.push_back(nullptr);
        mp.devices = devices.data();
        if (options.cpu_experts) {
            overrides[0] = llm_ffn_exps_cpu_override();
            mp.tensor_buft_overrides = overrides;
        }
        model.reset(llama_model_load_from_file(path.c_str(), mp));
        require(bool(model), "llama.cpp could not load this GGUF architecture or quantization");
        vocab = llama_model_get_vocab(model.get());
        size = llama_vocab_n_tokens(vocab);
        require(size > 0, "GGUF has no vocabulary");
        if (!vocab_only) {
            require(llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()),
                    "GGUF generation requires a decoder-only text model");
            context = limit;
            auto cp = llama_context_default_params();
            cp.n_ctx = limit;
            cp.n_batch = cp.n_ubatch = std::min(limit, options.prefill_batch);
            cp.type_k = cp.type_v = options.kv_bits == 4   ? GGML_TYPE_Q4_0
                                    : options.kv_bits == 8 ? GGML_TYPE_Q8_0
                                                           : GGML_TYPE_F16;
            cp.n_threads = cp.n_threads_batch = std::max(1, std::min(8, cp.n_threads));
            cp.offload_kqv = cp.op_offload = options.gpu_layers != 0;
            cp.moe_cache_size = size_t(options.cache_mib) << 20;
            ctx.reset(llama_init_from_model(model.get(), cp));
            require(bool(ctx), "cannot allocate GGUF context. Check --kv-bits or reduce "
                               "--prefill-batch, --context or --gpu-layers");
            batch.reset(llama_batch_ext_init(ctx.get()));
            require(bool(batch) && llama_get_memory(ctx.get()), "GGUF backend requires causal memory");
        }
        return size;
    }

    Ids encode(const Json::Value &req) override {
        Ids ids;
        auto append = [&](const string &text, bool parse_special) {
            auto tokens = common_tokenize(vocab, text, false, parse_special);
            ids.insert(ids.end(), tokens.begin(), tokens.end());
        };
        if (req.isMember("prompt")) {
            require(req["prompt"].isString(), "expected a prompt string");
            auto tokens = common_tokenize(vocab, req["prompt"].asString(), true, true);
            return Ids(tokens.begin(), tokens.end());
        }
        require(llama_model_chat_template(model.get(), nullptr),
                "GGUF lacks a chat template. Use --prompt");
        if (!templates)
            templates = common_chat_templates_init(model.get(), "");
        require(bool(templates), "cannot initialise GGUF chat template");
        common_chat_templates_inputs input;
        input.enable_thinking = false;
        input.add_bos = llama_vocab_get_add_bos(vocab);
        if (req.isMember("chat")) {
            require(req["chat"].isString(), "expected a chat string");
            common_chat_msg m;
            m.role = "user";
            m.content = req["chat"].asString();
            input.messages.push_back(m);
        } else {
            const auto &msgs = req["messages"];
            require(msgs.isArray() && !msgs.empty(), "expected nonempty messages");
            for (const auto &item : msgs) {
                require(item.isObject() && item["role"].isString() && item["content"].isString(),
                        "invalid message");
                common_chat_msg m;
                m.role = item["role"].asString();
                require(m.role == "user" || m.role == "assistant" || m.role == "system",
                        "invalid message role");
                m.content = item["content"].asString();
                input.messages.push_back(m);
            }
        }
        auto rendered = common_chat_templates_apply(templates.get(), input);
        if (input.add_bos)
            ids.push_back(llama_vocab_bos(vocab));
        for (const auto &part : rendered.prompt.parts)
            append(part.text, !part.is_input);
        return ids;
    }

    string piece(uint32_t id) const override { return common_token_to_piece(vocab, id, true); }
    const float *logits() const override {
        auto row = llama_get_logits_ith(ctx.get(), -1);
        require(row, "missing GGUF output logits");
        return row;
    }
    Result generate(const Ids &ids, int cap, const std::function<void(uint32_t, bool)> &emit) override {
        require(!ids.empty() && ids.size() + cap - 1 <= size_t(context),
                "empty input or context exceeded");
        Result result;
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        auto start = Clock::now(), first = start;
        forward(ids.data(), int(ids.size()), 0);
        for (int i = 0; i < cap; ++i) {
            auto row = logits();
            auto next = std::max_element(row, row + size);
            require(std::isfinite(*next), "invalid GGUF logits");
            uint32_t id = next - row;
            result.tokens.push_back(id);
            result.stopped = llama_vocab_is_eog(vocab, id);
            if (i == 0)
                first = Clock::now();
            emit(id, result.stopped);
            if (result.stopped || i + 1 == cap)
                break;
            forward(&id, 1, int(ids.size()) + i);
        }
        result.first_ms = std::chrono::duration<double, std::milli>(first - start).count();
        result.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - first).count();
        return result;
    }
};
} // namespace
extern "C" GgufBackend *forge_gguf_v2() {
    return new Llama;
}
} // namespace bv
