![zweck/forge — red ASCII wordmark and anvil. Local inference beyond VRAM.](brand/banner.svg)

# Forge

Forge runs language models on Linux from the command line or a local HTTP server. Its native NemoChonk backend can run a **95B mixture-of-experts model on a 24 GiB GPU** by moving selected experts between NVMe, pinned system RAM and VRAM. The same CLI runs Qwen3 natively and loads GGUF models with an optional llama.cpp plugin.

[Build options](docs/build.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md) · [ASCII artwork](brand/README.md) · [MITNC-1.1](LICENSE)

## Quick start

The CPU build needs Linux x86-64, a recent GCC with C++17, OpenMP and `_Float16`, JsonCpp, ICU development headers and pkg-config. The optional download below installs the pinned Blood compiler inside this checkout. Skip it if you already have Blood 0.0.23 on your PATH.

```bash
git clone https://github.com/zweck/forge.git
cd forge
./tools/get-blood.sh
./build.sh
./forge --help
python3 tests/validation.py
```

The validation test creates a tiny checkpoint and needs only Python's standard library. For real inference, provide your own local weights. Try an unquantized [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) directory containing safetensors, configuration and tokenizer files.

```bash
model="$HOME/models/Qwen3-0.6B"
./forge inspect "$model"
./forge generate "$model" --chat 'What is the capital of France?' --max-tokens 24
```

For native CUDA on an RTX 3090, build with `CUDA_ARCH=sm_86 ./build.sh --cuda` and add `--cuda` to the generation command. Set `CUDA_HOME` if the toolkit lives outside `/opt/cuda`. See the [GGUF](docs/build.md#gguf) and [NemoChonk](docs/build.md#nemochonk) instructions to enable those backends.

## Choose a backend

| Checkpoint | Engine | Placement and limits |
| --- | --- | --- |
| Qwen3 dense | Blood and C++ | CPU or CUDA. FP32, FP16 and BF16 safetensors |
| Qwen3 MoE | Native top-k routing | CPU, CUDA or `--cuda --cpu-experts`. Tested on generated models |
| Qwen4, Llama and other text GGUFs | In-process llama.cpp | CPU, partial or full GPU layers. Support depends on the linked revision |
| NemoChonk Nano 95B A7B Preview | Native Blood and CUDA | Expert offload, speculative decoding and 4, 8 or 16-bit KV cache |

Forge looks at the checkpoint format to select the backend. Pass a single GGUF, the first shard of a split GGUF or a directory containing one model. The GGUF plugin uses llama.cpp's own kernels and chat templates. NemoChonk's expert cache and speculative decoder apply only to that backend.

## Run a model

After [building the GGUF plugin](docs/build.md#gguf), use `--gpu-layers` to start with a partial offload. For a model without a chat template, use `--prompt` instead of `--chat`.

```bash
gguf="$HOME/models/model.gguf"
./forge inspect "$gguf"
./forge generate "$gguf" --gpu-layers 8 --context 2048 \
    --chat 'Write a Python binary search.' --max-tokens 128 --json
```

Qwen3 and GGUF default to greedy generation on CPU, a context of up to 512 positions and 32 output tokens. Use `batch` to keep the model loaded. Native Qwen can reuse the preceding prompt prefix. GGUF starts fresh until you [prewarm a document](docs/build.md#prewarm-a-gguf-document) in the same batch or server process.

```bash
./forge batch "$model" <<'JSON'
{"chat":"Name two oceans.","max_tokens":16}
{"prompt":"def square(x):","max_tokens":12}
JSON
```

To serve Qwen3 or GGUF on loopback, run `./forge serve "$model" --port 8088`. The Python adapter handles one request at a time and supports streaming. In another terminal, try this request.

```bash
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name two oceans."}],"temperature":0,"max_tokens":24}'
```

Use trusted local checkpoints. This experimental single-user server has no authentication. Keep it on loopback. See [security guidance](SECURITY.md) before running a service.

### Prewarm a GGUF document

Send the document once with `"prewarm":true` to process its prefix without generating an answer. Include the same document at the start of each question. Forge checks the actual token IDs and reports the number it skipped in `reused`.

```bash
./forge batch "$gguf" --context 2048 <<'JSON'
{"prewarm":true,"chat":"Dispatch notes. Cedar has reference 461928. Orchid has reference 783205."}
{"chat":"Dispatch notes. Cedar has reference 461928. Orchid has reference 783205.\nWhat is Cedar's reference?"}
{"chat":"Dispatch notes. Cedar has reference 461928. Orchid has reference 783205.\nWhat is Orchid's reference?"}
JSON
```

The local server supports [`POST /v1/prewarm`](docs/build.md#prewarm-a-gguf-document) with `messages` or `prompt`. Each worker holds one document in memory. A different prefix, `"cache":false` on a completion, or a restart discards it.

## Measured decode speed

| Model and profile | GPU | Context allocation | Median tok/s | Pooled tok/s |
| --- | --- | ---: | ---: | ---: |
| NemoChonk 95B, two drafts, offloaded, repeat run | RTX 3090 | 1,024 | 99.06 | 95.81 |
| NemoChonk 95B, same offload profile | RTX PRO 6000 Max-Q | 1,024 | 218.21 | 217.09 |
| NemoChonk 95B, three drafts, resident | RTX PRO 6000 Max-Q | 1,024 | 401.45 | 403.04 |
| Qwen4 35B A3B, IQ2_XXS GGUF | RTX 3090 | 512 | 118.60 | 118.60 |

These are historical single-stream results on short coding prompts. They exclude loading and prompt processing. NemoChonk used ten distinct tasks. Qwen4 used three tasks repeated three times after warm-up. [See the run order, initial results and reproduction commands](docs/benchmarks.md).

## Project

The native execution graph lives in [engine](engine/) and the CPU and CUDA implementations in [native](native/). [backends](backends/) contains the optional model runtimes. The original `./zweck-forge` launcher still works. Run `./forge --logo` for the red ASCII wordmark, even before building.

## License

Forge is source-available under the [MIT + No Capture License (MITNC-1.1)](LICENSE). Section 2 defines which parties the license excludes. Model weights, tokenizers and [third-party libraries](NOTICE) have their own terms.
