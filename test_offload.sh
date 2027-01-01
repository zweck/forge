#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
TEKKEN=$(realpath "${TEKKEN:?Set TEKKEN to the NemoChonk tekken.json path}")
dest=$(realpath "${1:-results/offload}")
mkdir -p "$dest"
cd backends/nemochonk
for test in cache_unit offload_verify offload_server; do
    echo "$test"
    "$PY" -Bu "tests/$test.py" "$TEKKEN" > "$dest/$test.log" 2>&1
done
for bits in 4 8 16; do
    echo "DSA and MTP, KV bits $bits"
    "$PY" -Bu tests/mtp_verify.py "$TEKKEN" --kv-bits "$bits" > "$dest/mtp-$bits.log" 2>&1
done
echo "PASS"
