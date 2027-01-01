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
