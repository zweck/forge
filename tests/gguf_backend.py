"""No downloads. Generate a tiny deterministic Llama GGUF, including a split version."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np

BIN = Path(__file__).resolve().parents[1] / "zweck-forge"


def fixture(path, split, attention=False):
    # With zero attention and MLP weights, the residual is a one-hot token.
    # A shifted output head makes each greedy step increment the input ID.
    w = gguf.GGUFWriter(path, "llama", split_max_tensors=6 if split else 0)
    w.add_name("Forge Llama fixture")
    w.add_context_length(256)
    w.add_embedding_length(64)
    w.add_feed_forward_length(64)
    w.add_block_count(1)
    w.add_head_count(2)
    w.add_head_count_kv(2)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [chr(65+i) for i in range(26)] + ["▁", "0", "1"])
    w.add_token_scores([0.] * 32)
    w.add_token_types([2, 3, 3] + [1] * 29)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(True)
    embed = np.eye(32, 64, dtype=np.float32)
    w.add_tensor("token_embd.weight", embed)
    w.add_tensor("output.weight", np.roll(embed, 1, axis=0))
    for key in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        w.add_tensor(key + ".weight", np.ones(64, dtype=np.float32))
    for key in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        matrix = np.zeros((64, 64), dtype=np.float32)
        if attention and key in ("attn_v", "attn_output"):
            # Uniform attention lets us detect stale history in the output logits.
            np.fill_diagonal(matrix, 0.25)
        w.add_tensor("blk.0." + key + ".weight", matrix)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def invoke(*args, data=None, error=None):
    result = subprocess.run([BIN, *args], text=True, capture_output=True, input=data, timeout=60)
    if error:
        assert result.returncode == 1 and error in result.stderr, (args, result)
        return
    assert result.returncode == 0, (args, result.stderr)
    return json.loads(result.stdout) if data is None else [json.loads(s) for s in result.stdout.splitlines()]


def check_prewarm(model, flags):
    def run(*rows, extra=()):
        return invoke("batch", model, "--context", "256", "--prefill-batch", "64", *flags, *extra,
                      data="".join(json.dumps(r) + "\n" for r in rows))

    doc = [3, 4] * 68
    pre = dict(ids=doc, prewarm=True)
    a = dict(ids=doc + [9], max_tokens=3, logits=True)
    b = dict(a, ids=doc + [15] * 45)
    edited = dict(a, ids=[6] * 128 + a["ids"][128:])
    cold_a, cold_b, cold_edit = run(a, b, edited)
    assert cold_a["logits"] != cold_edit["logits"]
    append = dict(a, ids=a["ids"] + cold_a["tokens"] + [8])
    rows = run(pre, pre, a, append, b, a, edited, a, pre, dict(a, cache=False), a)
    assert rows[0]["prewarmed"] and rows[0]["cached_tokens"] == 128 and "tokens" not in rows[0]
    evaluated = len(a["ids"]) + len(cold_a["tokens"]) - 1
    assert [row["reused"] for row in rows] == [0, 128, 128, evaluated, 128, 128, 0, 0, 0, 0, 0]
    for index, expected in [(2, cold_a), (4, cold_b), (5, cold_a), (6, cold_edit),
                            (7, cold_a), (9, cold_a), (10, cold_a)]:
        assert rows[index]["tokens"] == expected["tokens"]
        np.testing.assert_allclose(rows[index]["logits"], expected["logits"], rtol=1e-5, atol=1e-5)
    invalid = [dict(pre, **x) for x in (dict(ids=[]), dict(ids=[3] * 257), dict(cache=False),
                                         dict(stream=True), dict(tokenize=True), dict(prewarm="yes"),
                                         dict(ids=[32]), dict(logits=True), dict(max_tokens=1))]
    rows = run(pre, *invalid, dict(a, max_tokens=256), dict(prompt="ABC", tokenize=True), a)
    assert all("error" in row for row in rows[1:-2]) and rows[-1]["reused"] == 128
    disabled, fresh = run(pre, a, extra=["--no-cache"])
    assert "error" in disabled and fresh["reused"] == 0
    short, exact, full, shorter = run(dict(ids=[3, 4], prewarm=True), dict(ids=[3, 4], max_tokens=1),
                                      dict(ids=[3] * 256, max_tokens=1), dict(ids=[3], max_tokens=1))
    assert short["cached_tokens"] == exact["reused"] == full["reused"] == 1
    assert shorter["reused"] == 0
    longer = dict(pre, ids=doc + [7] * 60)
    replacement = dict(pre, ids=edited["ids"])
    rows = run(pre, longer, dict(a, ids=longer["ids"]), replacement, edited)
    assert [row["reused"] for row in rows] == [0, 128, 192, 0, 128]
    assert rows[-1]["tokens"] == cold_edit["tokens"]


def check(path, cuda):
    fixture(path / "fixture.gguf", True)
    first, second = sorted(path.glob("*.gguf"))
    meta = invoke("inspect", path)
    assert meta["family"] == "llama" and meta["shards"] == 2 and meta["tensors"] == 12
    assert meta["file_bytes"] == first.stat().st_size + second.stat().st_size
    invoke("inspect", second, error="first GGUF shard")
    invoke("generate", first, "--chat", "Hello", error="lacks a chat template")
    invoke("generate", first, "--prompt", "ABC", "--cpu-experts", "--cuda", error="requires MoE")
    invoke("generate", first, "--ids", "[3]", "--kv-bits", "5", error="--kv-bits must be")
    invoke("batch", path, "--prefill-batch", "0", error="invalid --prefill-batch")
    invoke("tokenize", first, "--prompt", "ABC", "--kv-bits", "4", error="unknown option")
    requests = [dict(ids=[3, 4], max_tokens=4, logits=True), dict(ids=[3] * 256, max_tokens=2),
                dict(ids=[32]), dict(ids=[]), dict(ids=[3] * 151, max_tokens=3), dict(ids=[1], max_tokens=2)]
    modes = []
    for flags in ([[], ["--cuda"]] if cuda else [[]]):
        rows = invoke("batch", path, "--context", "256", *flags,
                      data="".join(json.dumps(r)+"\n" for r in requests))
        assert len(rows) == len(requests) and rows[0]["tokens"] == [5, 6, 7, 8]
        assert int(np.argmax(rows[0]["logits"])) == 8
        assert all("error" in row for row in rows[1:4])
        assert rows[-2]["tokens"] == [4, 5, 6] and rows[-1]["tokens"] == [2]
        assert rows[-1]["finish_reason"] == "stop"
        assert rows[0]["kv_bits_requested"] == 16 and rows[0]["prefill_batch"] == 128
        for bits in (4, 8):
            # Multiple tiles, a partial last tile, and a fresh second sequence.
            data = "".join(json.dumps(r) + "\n" for r in requests[-2:])
            tuned = invoke("batch", path, "--context", "256", *flags, "--kv-bits", str(bits),
                           "--prefill-batch", "64", data=data)
            assert [r["tokens"] for r in tuned] == [[4, 5, 6], [2]]
            assert all(r["kv_bits_requested"] == bits and r["prefill_batch"] == 64 for r in tuned)
        modes.append(rows[0]["device"])
    saved = second.read_bytes()
    second.unlink()
    invoke("inspect", first, error="missing or invalid GGUF")
    second.write_bytes(saved[:-100])
    invoke("inspect", first, error="truncated GGUF")
    second.write_bytes(saved)
    fixture(path / "single.gguf", False)
    invoke("inspect", path, error="multiple GGUF")
    answer = invoke("generate", path / "single.gguf", "--prompt", "ABC", "--max-tokens", "3", "--json")
    assert answer["tokens"] == [6, 7, 8] and answer["text"] == "DEF", answer
    fixture(path / "attention.gguf", False, attention=True)
    for flags in ([[], ["--cuda"]] if cuda else [[]]):
        check_prewarm(path / "attention.gguf", flags)
    (path / "bad.gguf").write_bytes(b"broken")
    invoke("inspect", path / "bad.gguf", error="invalid GGUF")
    return dict(family=meta["family"], devices=modes, split=meta["shards"], single=answer["text"],
                malformed_input_and_recovery=True, tiled_prefill=True, eos=True, prewarm=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp), parser.parse_args().cuda), indent=2))
