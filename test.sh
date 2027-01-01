#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export PY=${PY:-python3}
if [[ ! -x "$PY" ]]; then PY=$(command -v "$PY"); fi
cuda=()
nemo=false
gguf=false
model=${MODEL:-fixtures/Qwen3-0.6B}
for arg in "$@"; do
    case "$arg" in
        --cuda) cuda=(--cuda) ;;
        --with-nemo) nemo=true ;;
        --with-gguf) gguf=true ;;
        *) echo "usage: ./test.sh [--cuda] [--with-nemo] [--with-gguf]" >&2; exit 2 ;;
    esac
done
if "$nemo"; then
    : "${TEKKEN:?Set TEKKEN to the NemoChonk tekken.json path}"
fi
./build.sh "$@"
"$PY" -B tests/validation.py
"$PY" -B tests/qwen_moe.py "${cuda[@]}"
if "$gguf"; then
    "$PY" -B tests/gguf_backend.py "${cuda[@]}"
    if [[ -n "${QWEN_GGUF:-}" ]]; then
        "$PY" -B tests/http_verify.py "$QWEN_GGUF" "${cuda[@]}"
    fi
fi
if [[ -d "$model" ]]; then
    "$PY" -B tests/reference.py "${cuda[@]}" --model "$model"
    "$PY" -B tests/http_verify.py "$model" "${cuda[@]}"
else
    echo "No real checkpoint at $model. Running generated checkpoint tests only." >&2
    "$PY" -B tests/reference.py "${cuda[@]}"
fi
if "$nemo"; then
    tekken=$(realpath "$TEKKEN")
    (
        cd backends/nemochonk
        g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared tests/fixture.cpp native/nogpu.cpp \
            -Wl,--whole-archive build/libink.a -Wl,--no-whole-archive -lm -ldl -lpthread -o build/fixture.so
        if [[ ${#cuda[@]} -gt 0 ]]; then
            "$PY" -B tests/gpu_verify.py
            "$PY" -B tests/mtp_verify.py "$tekken"
            "$PY" -B tests/server_verify.py "$tekken"
        else
            "$PY" -B tests/server_verify.py "$tekken" --no-gpu
        fi
    )
    "$PY" -B tests/nemo_dispatch.py "$tekken"
fi
