"""Run the two fixed Qwen4 35B shipping ledger tests on an available GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Row and padding counts include the Qwen4 chat template with thinking disabled.
CASES = {
    8192: (298, 3, "2614f4df126c9c9dc805a9f408e6128744664f109161a9be753a7786831d92d0"),
    262016: (9698, 27, "f1fc280d2247425d867ad0874dea6c17c351a76b53aaf8ce7e6a7ae7d59e4155"),
}
REFERENCES = {"Cedar": "461928", "Orchid": "783205", "Quartz": "295174"}


def ledger(count, padding):
    positions = dict(zip((count // 10, count // 2, 9 * count // 10), REFERENCES))
    lines = ["Below is a shipping ledger with numbered entries and three special dispatches.\n"]
    for i in range(count):
        if i in positions:
            key = positions[i]
            lines.append(f"SPECIAL DISPATCH {key} has reference number {REFERENCES[key]}.\n")
        lines.append(f"Entry {i:05d}: warehouse {i*37%821:03d} shipped {i*17%331:03d} "
                     f"boxes to depot {i*13%617:03d}.\n")
    return "".join(lines) + " blank" * padding + (
        "\nEnd of ledger. First give the exact six-digit reference numbers for the three SPECIAL "
        "DISPATCH entries Cedar, Orchid and Quartz in that order. Then write a Python script that "
        "extracts the dispatches from the ledger, includes example unit tests and explains how the "
        "script works in detail.")


def call(proc, **kwargs):
    proc.stdin.write(json.dumps(kwargs) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Forge exited during the benchmark")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def digest(ids):
    return sha256(json.dumps(ids).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prefill-batch", type=int, default=128)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=4)
    args = parser.parse_args()
    cmd = [ROOT / "forge", "batch", args.model, "--cuda", "--context", "262144",
           "--kv-bits", str(args.kv_bits), "--prefill-batch", str(args.prefill_batch)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        # Run the same three warm-ups and nine rotating short requests as bench_gguf.py.
        prompts = list(json.loads((ROOT / "tools/coding-prompts.json").read_text()).values())
        rates = []
        for i, offset in enumerate((0, 0, 1, 2)):
            for prompt in prompts[offset:] + prompts[:offset]:
                row = call(proc, chat=prompt, max_tokens=128)
                if row.get("family") != "qwen4exp" or row["device"] != "cuda":
                    raise RuntimeError("Expected Qwen4 GGUF with CUDA offloading")
                if row["reused"] or len(row["tokens"]) != 128 or row["decode_ms"] <= 0:
                    raise RuntimeError("Invalid short prompt timing")
                if i:
                    rates.append(127000 / row["decode_ms"])
        print(json.dumps(dict(short_median_tps=median(rates), replies=len(rates))), flush=True)
        for size, (count, padding, expected) in CASES.items():
            prompt = ledger(count, padding)
            ids = call(proc, chat=prompt, tokenize=True)["ids"]
            if len(ids) != size or digest(ids) != expected:
                raise RuntimeError("Unexpected tokenizer or chat template for the reference ledger")
            row = call(proc, chat=prompt, max_tokens=128)
            steps = len(row["tokens"]) - 1
            if row["reused"] or row["prompt_tokens"] != size or steps < 1 or row["decode_ms"] <= 0:
                raise RuntimeError("Invalid prompt length, prefix reuse or insufficient decode steps")
            found = re.findall(r"\b\d{6}\b", row["text"])[:3]
            correct = sum(a == b for a, b in zip(found, REFERENCES.values()))
            print(json.dumps(dict(prompt_tokens=size, output_tokens=steps + 1,
                                  kv_bits=row["kv_bits_requested"], prefill_batch=row["prefill_batch"],
                                  ttft_s=row["ttft_ms"] / 1000, decode_ms=row["decode_ms"],
                                  decode_tps=steps * 1000 / row["decode_ms"], references_correct=correct,
                                  output_sha256=digest(row["tokens"]))), flush=True)
            if correct != 3 or steps != 127:
                raise RuntimeError("Reference lookup failed or reply ended early")
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Forge exited with an error")


if __name__ == "__main__":
    main()
