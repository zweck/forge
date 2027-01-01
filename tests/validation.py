"""Stdlib-only format, request-boundary and session tests, with generated weights."""
import copy
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/blood"
CONFIG = dict(model_type="qwen3", hidden_size=4, num_attention_heads=2, num_key_value_heads=1,
              vocab_size=8, head_dim=4, num_hidden_layers=1, intermediate_size=8,
              max_position_embeddings=16, tie_word_embeddings=True, eos_token_id=[7, 0])
SHAPES = {"model.embed_tokens.weight": [8, 4], "model.norm.weight": [4]}
for name, shape in {
    "input_layernorm": [4], "post_attention_layernorm": [4],
    "self_attn.q_norm": [4], "self_attn.k_norm": [4],
    "self_attn.q_proj": [8, 4], "self_attn.k_proj": [4, 4], "self_attn.v_proj": [4, 4],
    "self_attn.o_proj": [4, 8], "mlp.gate_proj": [8, 4], "mlp.up_proj": [8, 4],
    "mlp.down_proj": [4, 8],
}.items():
    SHAPES[f"model.layers.0.{name}.weight"] = shape


def blank():
    header = {}
    offset = 0
    for key, shape in SHAPES.items():
        end = offset + 4 * math.prod(shape)
        header[key] = dict(dtype="F32", shape=shape, data_offsets=[offset, end])
        offset = end
    return header, bytes(offset)


def pack(header, data):
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def controls(path):
    cfg = path / "config.json"
    weights = path / "model.safetensors"
    header, data = blank()
    rejected = []

    def reject(label):
        cmd = [BIN, "generate", path, "--ids", "[1]", "--max-tokens", "1"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        assert r.returncode == 1 and r.stderr.startswith("blood: "), (label, r)
        rejected.append(label)

    weights.write_bytes(pack(header, data))
    for key, value in dict(model_type="qwen3_moe", head_dim=3, num_attention_heads=0,
                           num_key_value_heads=3, vocab_size=-1, attention_bias=True, hidden_act="gelu",
                           rope_scaling={"type": "linear"}, use_sliding_window=True,
                           quantization_config={}, tie_word_embeddings=False,
                           layer_types=["sliding_attention"], eos_token_id=[0, 8]).items():
        cfg.write_text(json.dumps({**CONFIG, key: value}))
        reject(key)
    cfg.write_text('{"model_type":"qwen3",' + json.dumps(CONFIG)[1:])
    reject("duplicate key")
    cfg.write_text(json.dumps(CONFIG))
    for key, value in dict(dtype="F8", shape=[8], data_offsets=[0, 16]).items():
        fixture = copy.deepcopy(header)
        fixture["model.norm.weight"][key] = value
        weights.write_bytes(pack(fixture, data))
        reject(key)
    weights.write_bytes(pack(header, data[:-1]))
    reject("truncated")
    weights.write_bytes(pack(header, data + b"x"))
    reject("extra data")
    weights.write_bytes(pack(header, struct.pack("<f", math.nan) + data[4:]))
    reject("NaN logits")
    weights.write_bytes(pack(header, data))
    index = path / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map={"model.norm.weight": "../outside.safetensors"})))
    reject("shard traversal")
    index.unlink()
    rows = [
        dict(ids=[3, 4], max_tokens=2), dict(ids=[3, 4, 5], max_tokens=2),
        dict(ids=[3, 4], max_tokens=1), dict(ids=[3, 4], cache=False, max_tokens=1),
        dict(ids=[3] * 16, max_tokens=1), dict(ids=[3] * 16, max_tokens=2),
        dict(ids=[], max_tokens=1), dict(ids=[8], max_tokens=1), dict(ids=[-1], max_tokens=1),
        dict(ids=[1.0], max_tokens=1), dict(ids=[1], max_tokens=0), dict(ids=[1], max_tokens=1),
    ]
    out = subprocess.check_output([BIN, "batch", path], input="".join(json.dumps(r)+"\n" for r in rows),
                                  text=True, timeout=15)
    values = [json.loads(line) for line in out.splitlines()]
    assert len(values) == len(rows)
    assert [row["reused"] for row in values[:4]] == [0, 2, 1, 0]
    for row in values[:5] + values[-1:]:
        assert row["tokens"] == [0] and row["finish_reason"] == "stop", row
    assert all("error" in row for row in values[5:-1])
    return dict(rejected=rejected, batch_requests=len(rows), exact_context=True, secondary_stop=True,
                prefix_reuse=True, recovery=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(controls(Path(tmp)), indent=2))
