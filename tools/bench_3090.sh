#!/bin/bash
# Benchmark only. No downloads, power changes or service management.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=6 PYTHONNOUSERSITE=1
model=${MODEL:?Set MODEL to the native NemoChonk checkpoint directory}
case "${1:-normal}" in
    normal) mode=(--expert-cache-mib 18688) ;;
    mtp1|mtp2|mtp3|mtp4) mode=(--expert-cache-mib 18432 --mtp-first --mtp-depth "${1#mtp}") ;;
    *) echo "Usage: $0 [normal|mtp1|mtp2|mtp3|mtp4] [--tasks ...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
tasks=(py_rate_allow rs_align_up js_format_badge py_rate_retry py_merge_intervals
       py_parse_ranges rs_split_header rs_norm_header js_deep_merge js_semver_cmp)
args=(--context 1024 --cap 514 --dense-fp8 --kv-bits 16 --headroom-gib 0.65
      --expert-io 8 --rank-prefill --host-cache-mib 8192 --host-embeddings
      --duplex --repeats 0)
ref=${NEMO_REFERENCES:-}
if [[ -f "$ref" ]]; then args+=(--references "$ref"); fi
exec "$PY" -Bu tools/bench_nemo.py "$model" "${args[@]}" "${mode[@]}" --tasks "${tasks[@]}" "$@"
