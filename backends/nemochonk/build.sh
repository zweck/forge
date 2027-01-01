#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
mkdir -p build
BLOOD=${BLOOD:-blood}
link_only=0
want_cuda=0
for arg in "$@"; do
    case "$arg" in
        --link-only) link_only=1 ;;
        --cuda) want_cuda=1 ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done
if [[ $link_only -eq 0 ]]; then
    if ! command -v "$BLOOD" >/dev/null; then
        echo "Install Blood 0.0.23 or set BLOOD to its executable. See README.md." >&2
        exit 1
    fi
    BLOOD=$(realpath "$(command -v "$BLOOD")")
    (cd engine
    "$BLOOD" --version
    "$BLOOD" check
    "$BLOOD" test --release
    "$BLOOD" build ink --release --emit staticlib --emit-header ../build/ink.h -o ../build/libink.a)
fi
flags=(-O3 -Wall -Wextra -Werror -std=c++17 -march=native -fopenmp -fPIC -shared)
libs=("-Wl,--whole-archive" build/libink.a "-Wl,--no-whole-archive" -lm -ldl -lpthread)
host=(native/matrix.cpp)
g++ "${flags[@]}" "${host[@]}" native/nogpu.cpp "${libs[@]}" -o build/ink.so
if [[ $want_cuda -eq 1 ]]; then
    NVCC=${NVCC:-${CUDA_HOME:-/opt/cuda}/bin/nvcc}
    "$NVCC" -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC -O3 -c native/top.cu -o build/top.o
    "$NVCC" -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC,-fopenmp -O3 -c native/gpu_engine.cu -o build/gpu_engine.o
    g++ "${flags[@]}" "${host[@]}" build/top.o build/gpu_engine.o "${libs[@]}" -L"${CUDA_HOME:-/opt/cuda}"/lib64 -Wl,-rpath,"${CUDA_HOME:-/opt/cuda}"/lib64 -lcudart -lcublasLt -o build/gpu.so
fi
