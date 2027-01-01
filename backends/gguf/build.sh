#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p build
: "${LLAMA_SRC:?Set LLAMA_SRC to the matching llama.cpp source tree}"
: "${LLAMA_BIN:?Set LLAMA_BIN to the matching llama.cpp build/bin directory}"
includes=()
if command -v pkg-config >/dev/null && pkg-config --exists jsoncpp; then
    read -r -a includes <<< "$(pkg-config --cflags jsoncpp)"
fi
for dir in include ggml/include common vendor; do
    includes+=(-isystem "$LLAMA_SRC/$dir")
done
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared -Inative "${includes[@]}" \
    backends/gguf/*.cpp -L"$LLAMA_BIN" -Wl,-rpath,"$(realpath "$LLAMA_BIN")" -Wl,-z,defs \
    -lllama-common -lllama -lggml -lggml-base -lggml-cpu -ljsoncpp -o build/forge-gguf.so
