"""Compare native Qwen3 MoE loading, routing, cache and decode against eager Transformers."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from reference import BIN, compare, oracle, run, save_file, torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM


def split_experts(weights):
    out = {}
    for name, value in weights.items():
        prefix, sep, proj = name.partition(".experts.")
        if not sep:
            out[name] = value
            continue
        for i, expert in enumerate(value):
            key = f"{prefix}.experts.{i}."
            if proj == "gate_up_proj":
                out[key+"gate_proj.weight"], out[key+"up_proj.weight"] = expert.chunk(2)
            else:
                assert proj == "down_proj"
                out[key+"down_proj.weight"] = expert
    return out


def check(root, cuda, packed, norm, dtype, k, experts=9):
    config = Qwen3MoeConfig(vocab_size=101, hidden_size=48, intermediate_size=71,
        num_hidden_layers=4, num_attention_heads=6, num_key_value_heads=2, num_experts=experts,
        num_experts_per_tok=k, moe_intermediate_size=53, norm_topk_prob=norm,
        decoder_sparse_step=2 if packed else 1, mlp_only_layers=[] if packed else [1],
        max_position_embeddings=256, eos_token_id=None, bos_token_id=None,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.})
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = Qwen3MoeForCausalLM(config).eval()
    model.config.to_json_file(root / "config.json", use_diff=False)
    if not packed:
        data = json.loads((root / "config.json").read_text())
        data["num_experts"] = data.pop("num_local_experts", experts)
        data["architectures"] = ["Qwen3MoeForCausalLM"]
        (root / "config.json").write_text(json.dumps(data))
    weights = {name: t.to(dtype) for name, t in model.state_dict().items()}
    model.load_state_dict(weights)
    if not packed:
        weights = split_experts(weights)
    index = {}
    for i in range(2):
        name = f"part-{i}.safetensors"
        part = dict(list(weights.items())[i::2])
        save_file(part, root / name)
        index.update(dict.fromkeys(part, name))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    desc = json.loads(subprocess.check_output([BIN, "inspect", root]))
    assert desc["family"] == "qwen3_moe" and desc["sparse_layers"] == (2 if packed else 3)
    prompts = [list(range(19)), [1, 3, 4, 5, 6, 0, 1, 2, 3], [7]]
    refs = [oracle(model, ids, 5, ()) for ids in prompts]
    rows = [dict(ids=ids, max_tokens=5, logits=True) for ids in prompts]
    rows.insert(1, rows[0])
    cases = []
    for gpu, hybrid in ([(False, False), (True, False), (True, True)] if cuda else [(False, False)]):
        got = run(root, rows, gpu, cpu_experts=hybrid)
        single = run(root, rows, gpu, chunk=1, cpu_experts=hybrid)
        assert got[1]["reused"] == 18 and got[1]["logits"] == got[0]["logits"]
        assert [r["logits"] for r in single] == [r["logits"] for r in got]
        assert got[0]["expert_device"] == ("cuda" if gpu and not hybrid else "cpu")
        got.pop(1)
        errors = [compare(ref, row, 0.0001) for ref, row in zip(refs, got)]
        cases.append(dict(device=got[0]["device"], expert_device=got[0]["expert_device"],
                          peak_error=max(e["max_abs"] for e in errors), tokens=sum(len(r["tokens"]) for r in got)))
    # Missing tensors and impossible top-k must fail before any forward pass.
    cfg = root / "config.json"
    original = json.loads(cfg.read_text())
    for key, value in (("num_experts_per_tok", experts+1), ("moe_intermediate_size", 54),
                       ("mlp_only_layers", [4]), ("decoder_sparse_step", 0)):
        cfg.write_text(json.dumps({**original, key: value}))
        result = subprocess.run([BIN, "generate", root, "--ids", "[1]"], capture_output=True)
        assert result.returncode == 1, (key, result)
    cfg.write_text(json.dumps(original))
    save_file({n:t for n,t in part.items() if ".experts." not in n}, root/name)
    result = subprocess.run([BIN, "generate", root, "--ids", "[1]"], capture_output=True)
    assert result.returncode == 1
    return dict(layout="packed" if packed else "split", dtype=str(dtype), experts=experts, top_k=k,
                normalized=norm, results=cases, invalid_rejected=5)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--cuda", action="store_true")
    cuda = args.parse_args().cuda
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps([check(Path(tmp), cuda, *case) for case in [
            (True, True, torch.float32, 3), (False, False, torch.bfloat16, 2),
            (False, True, torch.float16, 1), (True, False, torch.float16, 9),
            (True, True, torch.bfloat16, 8, 128)]], indent=2))
