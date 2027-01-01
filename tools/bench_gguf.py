"""Time three short coding tasks in one Forge process. Outputs timings only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument("--prefill-batch", type=int, default=128)
    args = parser.parse_args()
    prompts = json.loads((HERE / "coding-prompts.json").read_text())
    names = list(prompts)
    rounds = [names, names, names[1:] + names[:1], names[2:] + names[:2]]
    cases = [(i, key) for i, order in enumerate(rounds) for key in order]
    requests = "".join(json.dumps(dict(chat=prompts[key], max_tokens=128)) + "\n"
                       for _, key in cases)
    cmd = [HERE.parent / "forge", "batch", args.model, "--context", str(args.context),
           "--kv-bits", str(args.kv_bits), "--prefill-batch", str(args.prefill_batch)]
    if args.cuda:
        cmd.append("--cuda")
    output = subprocess.check_output(cmd, input=requests, text=True)
    samples = []
    for (i, key), line in zip(cases, output.splitlines(), strict=True):
        row = json.loads(line)
        if "error" in row:
            raise RuntimeError(row["error"])
        if row["backend"] != "llama.cpp" or row["reused"] != 0:
            raise RuntimeError("Expected a GGUF model with a fresh sequence per request")
        n = len(row["tokens"]) - 1
        if n < 1 or row["decode_ms"] <= 0:
            raise RuntimeError(f"Too few tokens to time {key}")
        sample = dict(task=key, warmup=i == 0, prompt=row["prompt_tokens"],
                      output=n+1, decode_ms=row["decode_ms"], tps=1000*n/row["decode_ms"])
        print(json.dumps(sample))
        if i:
            samples.append(sample)
    timed = sum(r["output"] - 1 for r in samples)
    print(json.dumps(dict(samples=len(samples), context=args.context,
                          kv_bits=args.kv_bits, prefill_batch=min(args.prefill_batch, args.context),
                          all_reached_cap=all(r["output"] == 128 for r in samples),
                          median_tps=median(r["tps"] for r in samples),
                          pooled_tps=1000*timed/sum(r["decode_ms"] for r in samples))))


if __name__ == "__main__":
    main()
