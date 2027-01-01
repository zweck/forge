"""One-shot interface to the pinned NemoChonk Blood backend."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/nemochonk/tools"))
from chat_template import TekkenCodec
from runtime import Runtime
from memory_options import add_memory_options, MemoryPolicy


def generate(rt, codec, ids, cap, bare_code=False):
    sequence, answer, reasoning = [], [], []
    start = time.perf_counter()
    # v3.4's direct mode reserves the answer after two reasoning markers.
    for token, thinking, stop, _, _ in rt.stream_decode(ids, cap, cap - 2, bare_code=bare_code):
        if not sequence:
            first = time.perf_counter()
        sequence.append(token)
        (reasoning if thinking else answer).append(token)
        if stop == 3:
            raise ValueError("NemoChonk invalid logits or control token")
    end = time.perf_counter()
    result = dict(device="cuda" if rt.gpu else "cpu", tokens=sequence, prompt_tokens=len(ids),
                  text=codec.decode_tokens(answer), reasoning=codec.decode_tokens(reasoning),
                  finish_reason="stop" if stop == 1 else "length", ttft_ms=(first-start)*1000)
    if rt.gpu:
        result["gpu"]=rt.gpu_stats()
        result["decode_tok_s"] = (len(sequence)-1)/(end-first)
        if rt.mtp_depth:
            result["mtp"] = rt.mtp_stats()
    else:
        # The CPU stream adapter returns after a synchronous decode.
        result.pop("ttft_ms")
    result["wall_ms"] = (end-start)*1000
    return result


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["generate", "tokenize"])
    ap.add_argument("model", type=Path)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--chat")
    inputs.add_argument("--prompt")
    inputs.add_argument("--ids", type=json.loads)
    ap.add_argument("--tekken", type=Path)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--headroom-gib", type=float, default=4.0,
                    help="minimum free GPU memory in the allocation plan, in GiB")
    add_memory_options(ap)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--dense-fp8", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-depth", type=int, default=3, choices=range(1, 5))
    ap.add_argument("--bare-code", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not math.isfinite(args.headroom_gib) or not 0 <= args.headroom_gib <= 65536:
        ap.error("expected nonnegative finite headroom in GiB")
    tekken = args.tekken or args.model / "tekken.json"
    codec = TekkenCodec(tekken)
    if args.chat is not None:
        ids, _ = codec.format_chat([dict(role="user", content=args.chat)])
    elif args.prompt is not None:
        ids = codec.encode_text(args.prompt)
    else:
        ids = args.ids
    if not isinstance(ids, list) or not all(type(t) is int and 0 <= t < 262144 for t in ids):
        ap.error("invalid token IDs")
    if args.command == "tokenize":
        print(json.dumps(dict(ids=ids, text=codec.decode_tokens(ids)), ensure_ascii=False))
        return
    if not ids or args.max_tokens < 3 or len(ids) + args.max_tokens > args.context:
        ap.error("expected prompt and at least 3 generated positions within context")
    with Runtime(args.model, args.context, gpu=args.cuda, tekken=tekken,
                 headroom_bytes=int(args.headroom_gib * 2**30),
                 dense_fp8=args.dense_fp8, mtp_depth=args.mtp_depth if args.mtp else 0,
                 memory=MemoryPolicy.from_args(args)) as rt:
        result = generate(rt, codec, ids, args.max_tokens, args.bare_code)
    if args.json or args.ids is not None:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["text"])


if __name__ == "__main__":
    main()
