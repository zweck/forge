"""Compare fresh and prewarmed Qwen4 GGUF answers on the shipping ledger."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from bench_qwen4_long import CASES, REFERENCES, ROOT, call, digest, ledger


def benchmark(proc, size):
    count, padding, expected = CASES[size]
    first = ledger(count, padding)
    doc = first.split("\nEnd of ledger.")[0]
    second = doc + ("\nWhat is the six-digit reference number of the Orchid dispatch? "
                    "Output just the six digits.")
    ids = call(proc, chat=first, tokenize=True)["ids"]
    if len(ids) != size or digest(ids) != expected:
        raise RuntimeError("Unexpected tokenizer or chat template for the reference ledger")

    def ask(label, prompt, cap, **kwargs):
        row = call(proc, chat=prompt, max_tokens=cap, **kwargs)
        if row["family"] != "qwen4exp":
            raise RuntimeError("Expected Qwen4 GGUF")
        print(json.dumps(dict(label=label, device=row["device"], prompt_tokens=row["prompt_tokens"],
                              reused=row["reused"], ttft_ms=row["ttft_ms"],
                              output_tokens=len(row["tokens"]), output_sha256=digest(row["tokens"]),
                              references=re.findall(r"\b\d{6}\b", row["text"])[:3])), flush=True)
        return row

    ask("warmup", "Name the capital of France in one word.", 4)
    # Leave room for formatted tables before all three numbers appear.
    a = ask("cold_a", first, 96)
    warm = call(proc, chat=doc, prewarm=True)
    print(json.dumps(warm), flush=True)
    hit_a = ask("warm_a", first, 96)
    hit_b = ask("warm_b", second, 16)
    again = ask("warm_a_again", first, 96)
    b = ask("cold_b", second, 16, cache=False)
    tile = a["prefill_batch"]
    available = warm["prompt_tokens"] - 1
    boundary = available if available < tile else available // tile * tile
    if (a["prompt_tokens"] != size or a["reused"] or b["reused"] or warm["reused"] or
            warm["cached_tokens"] != boundary or not warm["checkpoint_bytes"] or
            any(row["reused"] != warm["cached_tokens"] for row in (hit_a, hit_b, again))):
        raise RuntimeError("Unexpected prefix reuse")
    if a["tokens"] != hit_a["tokens"] or a["tokens"] != again["tokens"] or b["tokens"] != hit_b["tokens"]:
        raise RuntimeError("Prewarmed output differs from the fresh token sequence")
    if (re.findall(r"\b\d{6}\b", a["text"])[:3] != list(REFERENCES.values()) or
            REFERENCES["Orchid"] not in b["text"]):
        raise RuntimeError("Ledger retrieval failed")
    print(json.dumps(dict(exact_tokens=True, references_correct=True, prefill_batch=tile,
                          kv_bits=a["kv_bits_requested"], weight_bytes=a["file_bytes"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokens", type=int, choices=CASES, default=8192)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--prefill-batch", type=int, default=128)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=4)
    args = parser.parse_args()
    cmd = [ROOT / "forge", "batch", args.model, "--context", str(args.tokens + 128),
           "--kv-bits", str(args.kv_bits), "--prefill-batch", str(args.prefill_batch)]
    if args.cuda:
        cmd.append("--cuda")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        benchmark(proc, args.tokens)


if __name__ == "__main__":
    main()
