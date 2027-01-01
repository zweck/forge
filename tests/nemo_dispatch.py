"""Check v4 family dispatch and one-shot decoder against the frozen procedural backend."""
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nemo

tekken = Path(sys.argv[1]).resolve()
# Only the user's metadata is read. Generation below uses a procedural fixture.
model = tekken.parent
if not (model / "params.json").is_file():
    raise SystemExit("Expected the native params.json beside tekken.json")
exe = ROOT / "build/blood"
meta = json.loads(subprocess.check_output([exe, "inspect", model]))
assert meta["family"] == "nemochonk" and meta["backend"] == "v3.4"
assert meta["expert_offload"] and meta["cuda_kv_bits"] == [16,8,4]
env = dict(os.environ, PY=sys.executable)
assert b"--mtp" in subprocess.check_output([exe, "serve", model, "--help"], env=env)
assert b"--mtp" in subprocess.check_output([exe, "generate", model, "--help"], env=env)
for mode in ('generate', 'serve'):
    help_text = subprocess.check_output([exe, mode, model, "--help"], env=env)
    for arg in (b'--expert-io', b'--rank-prefill', b'--host-cache-mib', b'--host-embeddings', b'--duplex'):
        assert arg in help_text
ids = json.loads(subprocess.check_output([exe, "tokenize", model, "--tekken", tekken,
                                         "--chat", "Hello world"], env=env))["ids"]
codec = nemo.TekkenCodec(tekken)
assert ids == codec.format_chat([dict(role="user", content="Hello world")])[0]
with nemo.Runtime(None, 32, fixture=True) as rt:
    sequence = codec.encode_text("hello") + [2]
    script = (c.c_uint * len(sequence))(*sequence)
    rt.lib.ink_script(script, c.c_uint(len(sequence)))
    result = nemo.generate(rt, codec, [1, 3, 1024, 4], 8)
    assert result["text"] == "hello" and result["finish_reason"] == "stop"
    assert result["tokens"] == [34, 35, *sequence]
print(json.dumps(dict(architecture=meta, chat_templating=True, procedural_decoder=True,
                      server_dispatch=True, full_95b_weights=False), indent=2))
