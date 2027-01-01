#!/bin/bash
# Use a free GPU. Does not change the active inference service.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=6 PYTHONNOUSERSITE=1
model=${MODEL:?Set MODEL to the native NemoChonk checkpoint directory}
case "${1:-}" in
    normal) mode=(--expert-cache-mib 18688) ;;
    mtp1|mtp2|mtp3|mtp4) mode=(--expert-cache-mib 18432 --mtp --mtp-depth "${1#mtp}") ;;
    *) echo "Usage: $0 normal|mtp1|mtp2|mtp3|mtp4 --chat 'Your prompt' [--max-tokens N]" >&2; exit 2 ;;
esac
shift
exec ./build/blood generate "$model" --cuda --dense-fp8 --kv-bits 16 --context 1024 \
  --headroom-gib 0.65 --expert-io 8 --rank-prefill --host-cache-mib 8192 \
  --host-embeddings --duplex "${mode[@]}" "$@"
