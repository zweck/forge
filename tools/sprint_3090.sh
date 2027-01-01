#!/bin/bash
# Single request or ten fresh prompts. Expects an idle 3090. No service control.
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_HISTORY=16 BLOOD_MIXED_DUPLEX=1 BLOOD_EARLY_ROUTE=1
unset BLOOD_TRACE_ROUTES BLOOD_DRAFT_MIN_HITS
cache=18688
host=8960
headroom=0.375
mode=mtp1
case "${1:-}" in
  full) ;;
  fixed|fixed2)
    export BLOOD_DRAFT_MIN_HITS=6
    if [[ "$1" = fixed2 ]]; then mode=mtp2; fi ;;
  quick|quick2)
    cache=18752
    host=9216
    headroom=0.50
    export BLOOD_DRAFT_MIN_HITS=4
    if [[ "$1" = quick2 ]]; then mode=mtp2; fi ;;
  *) echo "Usage: $0 {full|fixed|fixed2|quick|quick2} {bench|generate} [arguments]" >&2; exit 2 ;;
esac
command=${2:-bench}
shift
if (( $# )); then shift; fi
args=(--expert-cache-mib "$cache" --host-cache-mib "$host" --headroom-gib "$headroom")
case "$command" in
  bench) exec tools/bench_3090.sh "$mode" "${args[@]}" "$@" ;;
  generate) exec tools/generate_3090.sh "$mode" "${args[@]}" "$@" ;;
  *) echo 'Expected bench or generate' >&2; exit 2 ;;
esac
