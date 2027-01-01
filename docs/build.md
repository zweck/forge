# Building Forge

Start from the repository root on Linux x86-64. Build on the target machine because the CPU kernels use `-march=native`. The default build compiles the Blood graph to a static library, generates a C header and links the C++ driver with OpenMP, JsonCpp and ICU.

## Native Qwen

Install a recent GCC with `_Float16` support, OpenMP, pkg-config, ICU and JsonCpp development files. On recent Debian and Ubuntu systems the development packages include `g++`, `pkg-config`, `libicu-dev` and `libjsoncpp-dev`. On Arch Linux use `gcc`, `pkgconf`, `icu` and `jsoncpp`.

```bash
./tools/get-blood.sh
./build.sh
./forge --help
python3 tests/validation.py
```

The [compiler helper](../tools/get-blood.sh) requires curl, tar and sha256sum. It downloads the [Blood 0.0.23 Linux x86-64 archive](https://github.com/anomalyco/blood/releases/tag/v0.0.23), verifies its SHA-256 and extracts it under `.toolchain/`. Alternatively set `BLOOD` to the path of an existing compiler. Keep its standard library next to the executable.

CUDA builds need nvcc and a matching CUDA toolkit. The example targets Ampere SM 8.6. Set the architecture for your GPU. Avoid copying a compiled binary across machines.

```bash
export CUDA_HOME=/opt/cuda
export CUDA_ARCH=sm_86
./build.sh --cuda
./forge generate "$HOME/models/Qwen3-0.6B" --cuda --prompt 'def square(x):' --max-tokens 32
```

Native Qwen expects a standard Qwen3 tokenizer, full attention, unscaled RoPE and SwiGLU. Indexed safetensors shards are supported. MoE loading handles individual expert matrices and packed gate/up and down tensors. With `--cuda --cpu-experts` the CPU runs memory-mapped experts and sends the mixed result back to the GPU.

## GGUF

The plugin uses the extended llama.cpp batch interface, chat templates and MoE cache fields. Use the same source revision for headers and shared libraries. The tested source corresponds to [ggml-org/llama.cpp at a4e5552](https://github.com/ggml-org/llama.cpp/commit/a4e5552dbbb8128d5a3335b7dafba40a45a24eac).

This example builds the shared libraries for CPU with CMake, a C++ toolchain and OpenSSL development headers. For CUDA, add `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` to the CMake configuration, adjusting the architecture for your device. Include `--cuda` on the Forge build for native GPU kernels.

```bash
export LLAMA_SRC="$PWD/.toolchain/llama.cpp"
export LLAMA_BIN="$LLAMA_SRC/build/bin"
mkdir -p .toolchain
git init "$LLAMA_SRC"
git -C "$LLAMA_SRC" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git \
    a4e5552dbbb8128d5a3335b7dafba40a45a24eac
git -C "$LLAMA_SRC" checkout --detach FETCH_HEAD
cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$LLAMA_SRC/build" --target llama-common -j 4
./build.sh --with-gguf
./forge inspect "$HOME/models/model.gguf"
```

For a prebuilt native binary run `backends/gguf/build.sh` with `LLAMA_SRC` and `LLAMA_BIN` set. The plugin embeds the library directory as a runtime search path. Rebuild it when the libraries change or move.

`--cuda` requests full layer offload. A positive `--gpu-layers N` requests partial placement. Some inputs, including Qwen4 per-layer embeddings, may stay in host memory. For MoE, `--cpu-experts` keeps experts on the host and `--expert-cache-mib N` requests llama.cpp's experimental cache. Model inspection checks metadata and shard boundaries. Generation also needs a supported decoder, quantization and vocabulary. Use text-only models.

### Qwen4 long context on CUDA

The optional [Q4 CUDA patch](../backends/gguf/q4-sparse.patch) targets the pinned llama.cpp source above. It lets a warp skip all 32 cache positions when their attention mask entries are all negative infinity. The fast path uses the existing Q4_0 vector kernel for a single query, 256-wide heads and at least 8,192 cache positions. It keeps the full attention window and the model's sparse selection. The second optimization combines pooled key lookup and scoring for the four-head, 128-wide Qwen4 indexer during single-token generation. It avoids writing and rereading a full FP32 array of pooled keys. The original path handles other layouts and requests for intermediate outputs. No trained weights change.

Use a separate llama.cpp checkout at the revision above. Apply the patch before compiling the CUDA library. Replace the architecture number for other GPUs.

```bash
# From the Forge root, with LLAMA_SRC set as above
patch_file="$PWD/backends/gguf/q4-sparse.patch"
git -C "$LLAMA_SRC" apply --check "$patch_file"
git -C "$LLAMA_SRC" apply "$patch_file"
export LLAMA_BIN="$LLAMA_SRC/build-q4/bin"
cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build-q4" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$LLAMA_SRC/build-q4" --target llama-common -j 4
./build.sh --cuda --with-gguf
```

Rebuild the CLI and plugin together when upgrading. The v3 plugin interface adds prewarming. Prewarming and both tuning options also work with the stock pinned dependency. Only the patched CUDA library skips masked groups.

* `--kv-bits 16|8|4` selects FP16 (default), Q8_0 or Q4_0 for both keys and values. The Qwen4 index cache follows that selection. Quantized caches need Flash Attention support and can change generation.
* `--prefill-batch N` sets the maximum number of prompt tokens processed together, capped at the context length. The default is 128. Larger batches trade extra workspace for faster prompt ingestion and can change floating-point results.
* Set `FORGE_GGUF_VERBOSE=1` for llama.cpp allocation and placement logs on stderr.

For the Qwen4 35B A3B UD-Q4_K_S checkpoint on an idle 24 GiB RTX 3090, start with the 128-token batch. Check free memory before increasing it. The scripts leave other services alone.

```bash
export MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_S
./forge serve "$MODEL" --cuda --context 262144 --kv-bits 4 --prefill-batch 128
# After stopping the server, reproduce short and filled-window tests separately
python3 tools/bench_gguf.py "$MODEL" --cuda --context 262144 --kv-bits 4 --prefill-batch 128
python3 tools/bench_qwen4_long.py "$MODEL" --prefill-batch 128
```

The ledger test checks the complete token ID hashes before timing 8,192 and 262,016 input tokens. It requests 128 output tokens and checks the first three six-digit numbers against the expected sequence. The output includes time to first token, 127-step decode speed and a digest of each generated sequence. It measures retrieval on one synthetic document.

To compare all 24 attention cases and 12 indexer cases against a stock CUDA build at the same commit, set `STOCK_BIN` to its library directory. Use the same GPU and compiler settings for both builds.

```bash
g++ -O3 -std=c++17 -isystem "$LLAMA_SRC/ggml/include" tests/sparse_q4.cpp \
    -L"$LLAMA_BIN" -Wl,-rpath,"$LLAMA_BIN" -lggml-cuda -lggml-base -lggml -o build/test-sparse
LD_LIBRARY_PATH="${STOCK_BIN:?}" build/test-sparse > build/stock.dat
LD_LIBRARY_PATH="$LLAMA_BIN" build/test-sparse > build/patched.dat
cmp build/stock.dat build/patched.dat
```

### Prewarm a GGUF document

Use a persistent `batch` or `serve` process. The first request evaluates the shared prefix without generating a reply. It takes roughly the cost of reading the document once. The worker processes requests serially, so wait for the prewarm response before timing a follow-up.

```bash
./forge serve "$MODEL" --context 16384 --port 8088
```

In another terminal, send a UTF-8 document and two questions. This example uses the same chat template on all three requests.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

def post(path, text, **options):
    body = {"messages": [{"role": "user", "content": text}], **options}
    req = Request("http://127.0.0.1:8088/v1/" + path, json.dumps(body, ensure_ascii=False).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req) as response:
        return json.load(response)

doc = Path("ledger.txt").read_text(encoding="utf-8")
print(post("prewarm", doc))
for name in ("Cedar", "Orchid"):
    result = post("chat/completions", doc + f"\nWhat is the reference for {name}?", max_tokens=32)
    print(result["choices"][0]["message"]["content"], result["blood"])
```

* For raw text, use `prompt` with `/v1/prewarm` and `/v1/completions`. The prewarm endpoint accepts exactly one of `messages` and `prompt`, plus an optional `model`. In [batch mode](../README.md#prewarm-a-gguf-document), set `"prewarm":true` with `chat`, `messages`, `prompt` or `ids`. Use batch for bodies over the server's 1 MiB limit.
* For chat, Forge omits trailing template delimiters after the last input. It leaves at least one token for retokenization and fresh logits. Long prefixes end on a full `--prefill-batch` boundary. Shorter prefixes can change the grouping of floating-point operations and therefore the output. The entire prompt and reply must still fit the context.
* The prewarm response reports `prompt_tokens` through the end of the document, `cached_tokens`, `reused`, `prefill_ms` and `checkpoint_bytes`. The byte count covers the separate recurrent snapshot in host RAM. The original attention and index caches stay in place. On Qwen4 the snapshot includes per-layer embedding convolution history.
* Completions report `reused` and `ttft_ms` in batch JSON or in `blood` on the HTTP response or final streaming event. Usage counts the full prompt. Engine timings include cache preparation and exclude tokenization, model load and transport. An exact continuation can also reuse evaluated reply tokens. A different question with the same document restores the saved state and discards the old suffix.
* Each worker keeps one prefix in memory. Resend the full input on each request. A mismatch inside the cached prefix or a completion with `"cache":false` clears it and starts fresh. `--no-cache` disables prewarming. Tokenization leaves the prefix alone. Prewarming requires full attention history and a template with identifiable input for chat. Keep the worker private to one user.

To compare cold and prewarmed Qwen4 answers, run the [ledger benchmark](../tools/bench_prewarm.py). It checks the input hash, asks two questions, repeats the first and verifies every generated token against fresh runs. It also checks the reference numbers. The default uses CPU and 8,192 prompt tokens. The optional GPU command needs enough free VRAM for the model and context.

```bash
python3 tools/bench_prewarm.py "$MODEL"
python3 tools/bench_prewarm.py "$MODEL" --tokens 262016 --cuda --prefill-batch 384
```

## NemoChonk

This backend expects the native four-shard Nano 95B A7B Preview checkpoint at revision `001e8a39`, including its original `params.json` and Tekken v15 `tekken.json`. The loader verifies the metadata. NumPy and tiktoken are required. CUDA builds also link cuBLASLt. Select the Python interpreter with `PY` if needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy tiktoken
./build.sh --cuda --with-nemo
export MODEL="$HOME/models/NemoChonk"
./forge inspect "$MODEL"
./forge generate "$MODEL" --help
```

On an **idle 24 GiB RTX 3090** with fast local storage and enough free host RAM, try the short-context profile below. It reserves 18,752 MiB of VRAM for experts, 9,216 MiB of pinned RAM and additional space for dense layers, buffers and state. Measured additional VRAM use was about 23 GiB. The context is limited to 1,024 positions. Use a smaller cache for longer contexts or a shared machine.

```bash
tools/sprint_3090.sh quick2 generate --chat 'Write a Python binary search.' --max-tokens 128
```

The profile does not manage other GPU processes. Use `./forge serve "$MODEL" --help` to see the separate NemoChonk server flags. Combine `--cuda --with-gguf --with-nemo` on one build to enable all backends.
