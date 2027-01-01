"""Measure one persistent model, greedy single-stream, fixed workload."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PROMPT = '''from typing import Iterable


def moving_average(values: Iterable[float], window: int) -> list[float]:
    """Compute one average for each complete rolling window."""
'''


def run(path, cuda, repeats):
    meta = json.loads(subprocess.check_output([ROOT / "build/blood", "inspect", path]))
    prefix = meta.get("format") != "GGUF"
    commands = []
    for _ in range(repeats + 1):
        for cached in ((False, True) if prefix else (False,)):
            commands.append(dict(prompt=PROMPT, max_tokens=64, cache=cached))
    cmd = [ROOT / "build/blood", "batch", path, "--context", "512"]
    if cuda:
        cmd.append("--cuda")
    buf = "".join(json.dumps(c) + "\n" for c in commands)
    result = subprocess.check_output(cmd, input=buf, text=True, timeout=300)
    rows = [json.loads(line) for line in result.splitlines()]
    assert len(rows) == len(commands)
    base = rows[0]
    assert not any("error" in row for row in rows), rows[:1]
    assert len(base["tokens"]) >= 2 and all(r["tokens"] == base["tokens"] for r in rows)
    assert all(r["reused"] == (base["prompt_tokens"]-1 if prefix and i % 2 else 0) for i, r in enumerate(rows))
    metrics = {"prompt_tokens": base["prompt_tokens"], "generated_tokens": len(base["tokens"]),
               "backend": meta["backend"], "family": meta["family"], "prefix_reuse": prefix,
               "identical_tokens": True, "decoded_text": base["text"]}
    metrics.update({k:base[k] for k in ("weight_bytes", "workspace_bytes", "file_bytes") if k in base})
    runs = [("cold", rows[2::2]), ("cached", rows[3::2])] if prefix else [("cold", rows[1:])]
    for name, selected in runs:
        samples = [{k: r[k] for k in ("ttft_ms", "decode_tok_s", "decode_ms", "reused")} for r in selected]
        metrics[name] = dict(samples=samples, median_ttft_ms=statistics.median(r["ttft_ms"] for r in samples),
                             median_decode_tok_s=statistics.median(r["decode_tok_s"] for r in samples))
    return metrics, base["tokens"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    report = dict(context=512, omp_threads=os.environ["OMP_NUM_THREADS"], prompt=PROMPT,
                  warmups_per_mode=1, measured_per_mode=args.repeats)
    report["cpu"], tokens = run(args.model, False, args.repeats)
    if args.cuda:
        report["cuda"], gpu_tokens = run(args.model, True, args.repeats)
        report["same_cpu_cuda_tokens"] = gpu_tokens == tokens
    print(json.dumps(report, indent=2, ensure_ascii=False))
