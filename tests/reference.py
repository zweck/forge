"""Independent eager Transformers reference. Only tests import ML frameworks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", CUDA_VISIBLE_DEVICES="")
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM, Qwen3Config
import transformers
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/blood"
torch.set_num_threads(4)
torch.manual_seed(213)
torch.set_grad_enabled(False)


def run(root, rows, cuda=False, chunk=8, context=256, cpu_experts=False):
    env = os.environ.copy()
    if cuda:
        if VISIBLE is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = VISIBLE
    cmd = [BIN, "batch", root, "--chunk", str(chunk), "--context", str(context)]
    if cuda:
        cmd.append("--cuda")
    if cpu_experts:
        cmd.append("--cpu-experts")
    buf = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    out = subprocess.check_output(cmd, input=buf, text=True, env=env, timeout=180)
    results = [json.loads(line) for line in out.splitlines()]
    assert len(results) == len(rows), len(results)
    for r in results:
        assert "error" not in r, r.get("error")
    return results


def oracle(model, ids, limit, stops):
    # Compare logits from the very last prediction, including any EOS decision.
    generated, past = [], None
    inputs = torch.tensor([ids])
    for _ in range(limit):
        r = model(input_ids=inputs, use_cache=True, past_key_values=past, logits_to_keep=1)
        logits = r.logits[0, -1].float()
        token = int(logits.argmax())
        generated.append(token)
        if token in stops:
            break
        past = r.past_key_values
        inputs = torch.tensor([[token]])
    return generated, logits.numpy().copy()


def compare(ref, row, atol):
    assert ref[0] == row["tokens"], (ref[0], row["tokens"])
    x = np.array(row["logits"], dtype=np.float32)
    assert x.shape == ref[1].shape
    diff = x - ref[1]
    rel = float(np.linalg.norm(diff) / np.linalg.norm(ref[1]))
    peak = float(np.max(np.abs(diff)))
    assert peak < atol and rel < 0.0001, (peak, rel)
    return dict(max_abs=peak, relative_l2=rel, generated=len(ref[0]))


def small(path, devices):
    cases = []
    # Cover MQA, MHA, GQA, odd-width matrices, tied + untied heads,
    # indexed shards, all storage formats and more than one prefill tile.
    for dtype, tied, heads, kv, dim, hidden, ff, layers in [
        (torch.float32, False, 3, 1, 10, 29, 51, 2),
        (torch.float16, True, 4, 4, 8, 32, 63, 1),
        (torch.bfloat16, False, 6, 2, 16, 48, 57, 3),
    ]:
        root = path / str(dtype)
        root.mkdir()
        config = Qwen3Config(vocab_size=103, hidden_size=hidden, intermediate_size=ff,
                             num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv,
                             head_dim=dim, max_position_embeddings=384, tie_word_embeddings=tied,
                             rope_parameters={"rope_type": "default", "rope_theta": 125000.0},
                             rms_norm_eps=1e-5, eos_token_id=None, bos_token_id=None)
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).eval().to(dtype)
        model.config.to_json_file(root / "config.json", use_diff=False)
        weights = dict(model.state_dict())
        if tied:
            weights.pop("lm_head.weight")
        index = {}
        for i in range(2):
            name = f"weights-{i}.safetensors"
            data = dict(list(weights.items())[i::2])
            save_file(data, root / name)
            index.update(dict.fromkeys(data, name))
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        # Recreate nonpersistent RoPE frequencies in FP32 after rounding only weights.
        rounded = model.state_dict()
        model = Qwen3ForCausalLM(config).eval().float()
        model.load_state_dict(rounded)
        prompts = [([i % 101 for i in range(257)], 4), ([4, 7, 8, 90, 33, 0], 5), ([3], 1)]
        refs = [oracle(model, ids, cap, ()) for ids, cap in prompts]
        rows = [dict(ids=ids, max_tokens=cap, logits=True) for ids, cap in prompts]
        for cuda in devices:
            got = run(root, rows, cuda, context=384)
            single = run(root, rows, cuda, chunk=1, context=384)
            errors = [compare(ref, row, 0.0001) for ref, row in zip(refs, got)]
            assert [r["logits"] for r in single] == [r["logits"] for r in got], "split mismatch"
            cases.append(dict(dtype=str(dtype), device=got[0]["device"], q_heads=heads, kv_heads=kv,
                              tied=tied, split_exact=True, tests=errors))
    return cases


def real(root, devices):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = Qwen3ForCausalLM.from_pretrained(
        root, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    prompts = [
        ("chat", "What is the capital of France?", 16),
        ("chat", "What is the capital of Japan?", 16),
        ("chat", "Reply only with 7 plus 5 as a number.", 12),
        ("prompt", "def fibonacci(n):\n    if n <= 1:\n        return n\n    ", 24),
        ("chat", "用中文说你好。", 16),
        ("prompt", "The quick brown fox jumps over the lazy dog.\n" * 50, 12),
    ]
    def format_input(kind, text):
        if kind == "prompt":
            return text
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    input_ids = [tokenizer.encode(format_input(k, s)).ids for k, s, n in prompts]
    stops = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    refs = [oracle(model, ids, n, stops) for ids, (_, _, n) in zip(input_ids, prompts)]
    del model
    rows = [{k: s, "max_tokens": n, "logits": True, "cache": False} for k, s, n in prompts]
    samples = [dict(prompt=s) for s in [
        "😄 C++::std::vector<std::string> \t  \n", "Cafe\u0301 12345 🎉\r\n   ",
        "中文 / こんにちは / مرحبا / русский / ελληνικά", "we're I'VE he’d can't\n don't",
        "a" * 1049, "<|im_end|><think></think>" * 50, " <|im_end|><|im_start|><think></think>", "", "\x00\n\u00a0 ",
    ]]
    token_rows = [dict(**{k: s}, tokenize=True) for k, s, _ in prompts] + [dict(**s, tokenize=True) for s in samples]
    encoded = run(root, token_rows)
    for row, response in zip(token_rows, encoded):
        kind = next(iter(row))
        ids = tokenizer.encode(format_input(kind, row[kind])).ids
        assert ids == response["ids"], (row, ids, response)
        assert tokenizer.decode(ids, skip_special_tokens=False) == response["text"]
    report = dict(tokenizer_checks=len(encoded), torch=torch.__version__, transformers=transformers.__version__)
    for cuda in devices:
        # Check cold, complete hits, divergent same-prefix hits and history truncation.
        checks = [dict(rows[i], cache=True) for i in (0, 0, 1)]
        results = run(root, rows + checks, cuda, context=512)
        data = []
        for (k, s, n), ids, ref, got in zip(prompts, input_ids, refs, results):
            assert got["prompt_tokens"] == len(ids) and not got["reused"]
            assert got["text"] == tokenizer.decode(ref[0], skip_special_tokens=True)
            assert (got["finish_reason"] == "stop") == (ref[0][-1] in stops)
            data.append(dict(input_tokens=len(ids), tokens=got["tokens"], text=got["text"],
                             **compare(ref, got, 0.0005)))
        for i, hit in zip((0, 0, 1), results[-3:]):
            assert results[i]["tokens"] == hit["tokens"] and results[i]["logits"] == hit["logits"]
        assert results[-2]["reused"] == len(input_ids[0]) - 1 and results[-1]["reused"] > 0
        report[results[0]["device"]] = dict(cases=data, cache_exact=True,
            repeated_reuse=results[-2]["reused"], divergent_reuse=results[-1]["reused"],
            matching_tokens=sum(len(t[0]) for t in refs), logits_per_case=int(refs[0][1].size))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    devices = [False, True] if args.cuda else [False]
    with tempfile.TemporaryDirectory() as tmp:
        report = {"small": small(Path(tmp), devices)}
    if args.model:
        report["real"] = real(args.model, devices)
    print(json.dumps(report, ensure_ascii=False, indent=2))
