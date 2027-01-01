"""Smoke checks for the local Qwen GGUF checkpoints. No downloads or service changes."""
import argparse
import json
from pathlib import Path
import subprocess

BIN = Path(__file__).resolve().parents[1] / "zweck-forge"


def run(model, flags, prompts):
    data = "".join(json.dumps(dict(chat=prompt, max_tokens=20)) + "\n" for prompt in prompts)
    out = subprocess.check_output([BIN, "batch", model, "--context", "128", *flags],
                                  input=data, text=True, timeout=300)
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == len(prompts) and all("error" not in row for row in rows), rows
    assert all(row["backend"] == "llama.cpp" and row["reused"] == 0 for row in rows)
    assert all(row["device"] == ("cuda" if flags else "cpu") for row in rows)
    assert "Paris" in rows[0]["text"] and rows[0]["finish_reason"] == "stop"
    assert len(rows[1]["tokens"]) > 3 and "5" in rows[1]["text"]
    assert rows[0]["tokens"] == rows[2]["tokens"]
    return rows


def verify(model, large, cuda):
    metadata = json.loads(subprocess.check_output([BIN, "inspect", model]))
    assert metadata["family"] == ("qwen4exp" if large else "qwen3")
    prompts = ["Name the capital of France. Answer with one word.",
               "Count from 1 to 5. Use only digits and commas."]
    modes = {"cpu": []}
    if cuda:
        if large:
            modes["hybrid"] = ["--gpu-layers", "3", "--cpu-experts"]
        else:
            modes["partial"] = ["--gpu-layers", "4"]
            modes["cuda"] = ["--cuda"]
    results = {name: run(model, flags, [*prompts, prompts[0]]) for name, flags in modes.items()}
    ids = lambda samples: [r["tokens"] for r in samples]
    exact = all(ids(rows) == ids(results["cpu"]) for rows in results.values())
    return dict(model=metadata, prompts=prompts, repeated_first=True,
                identical_tokens_across_modes=exact, results=results)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("model")
    args.add_argument("--qwen4", action="store_true")
    args.add_argument("--cuda", action="store_true")
    opts = args.parse_args()
    print(json.dumps(verify(opts.model, opts.qwen4, opts.cuda), ensure_ascii=False, indent=2))
