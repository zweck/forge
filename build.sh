#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
mkdir -p build
if [[ -z "${BLOOD:-}" && -x .toolchain/blood-0.0.23/blood ]]; then
    BLOOD=.toolchain/blood-0.0.23/blood
fi
BLOOD=${BLOOD:-blood}
if ! command -v "$BLOOD" >/dev/null; then
    echo "Install Blood 0.0.23 or set BLOOD to its executable. See README.md." >&2
    exit 1
fi
BLOOD=$(realpath "$(command -v "$BLOOD")")
export BLOOD
cuda=()
nemo=false
gguf=false
for arg in "$@"; do
    case "$arg" in
        --cuda) cuda=(--cuda) ;;
        --with-nemo) nemo=true ;;
        --with-gguf) gguf=true ;;
        *) echo "usage: ./build.sh [--cuda] [--with-nemo] [--with-gguf]" >&2; exit 2 ;;
    esac
done
(
    cd engine
    "$BLOOD" --version
    "$BLOOD" check
    "$BLOOD" test --release
    "$BLOOD" build bloodv4 --release --emit staticlib --emit-header ../build/bloodv4.h -o ../build/libbloodv4.a
)
flags=(-Ibuild -std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp)
json_flags=()
if command -v pkg-config >/dev/null && pkg-config --exists jsoncpp; then
    read -r -a json_flags <<< "$(pkg-config --cflags jsoncpp)"
    flags+=("${json_flags[@]}")
fi
libs=(-ljsoncpp -licui18n -licuuc -ldl -lm -pthread)
if [[ ${#cuda[@]} -gt 0 ]]; then
    home=${CUDA_HOME:-/opt/cuda}
    "${NVCC:-$home/bin/nvcc}" "${json_flags[@]}" -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -O3 -Xptxas=-v -c native/cuda.cu -o build/cuda.o
    flags+=(-DBV_CUDA)
    libs+=(build/cuda.o -L"$home/lib64" "-Wl,-rpath,$home/lib64" -lcudart)
fi
"${CXX:-g++}" "${flags[@]}" native/*.cpp build/libbloodv4.a "${libs[@]}" -o build/blood
ln -sf blood build/zweck-forge
if "$gguf"; then backends/gguf/build.sh; fi
if "$nemo"; then
    (cd backends/nemochonk && sha256sum -c --quiet SOURCE.sha256 && ./build.sh "${cuda[@]}")
fi
