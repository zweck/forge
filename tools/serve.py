"""Optional local HTTP adapter. A persistent native child owns all model state."""
import argparse
import codecs
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

BIN = Path(__file__).resolve().parents[1] / "build/blood"


def format_chat(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected nonempty messages")
    parts = []
    for m in messages:
        if (not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                or not isinstance(m.get("content"), str)):
            raise ValueError("expected system, user or assistant text messages")
        content = m["content"]
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise ValueError("unexpected message delimiters")
        parts.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>\n")
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Worker:
    def __init__(self, args):
        cmd = [BIN, "batch", args.model, "--context", str(args.context)]
        for name in ("chunk", "gpu_layers", "expert_cache_mib", "kv_bits", "prefill_batch"):
            value = getattr(args, name)
            if value is not None:
                cmd += ["--" + name.replace("_", "-"), str(value)]
        if args.cpu_experts:
            cmd.append("--cpu-experts")
        if args.cuda:
            cmd.append("--cuda")
        if args.no_cache:
            cmd.append("--no-cache")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", bufsize=1)
        try:
            list(self.request(dict(prompt="ready", tokenize=True)))
        except BaseException:
            self.close()
            raise

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def request(self, row):
        self.proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError("native inference worker exited")
            event = json.loads(raw)
            if "error" in event:
                raise ValueError(event["error"])
            yield event
            if "token" not in event:
                return


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send_json(self, body, code=200):
        encoded = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/health":
            live = self.server.worker.proc.poll() is None
            self.send_json(dict(status="ok" if live else "failed", model=self.server.name,
                                engine="zweck-forge", family=self.server.meta["family"],
                                backend=self.server.meta["backend"], context=self.server.context),
                           200 if live else 503)
        elif self.path == "/v1/models":
            self.send_json(dict(object="list", data=[dict(id=self.server.name, object="model",
                                                           owned_by="local")]))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/v1/tokenize", "/v1/prewarm"):
            self.send_error(404)
            return
        self.started = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 1_048_576:
                raise ValueError("expected a 1 to 1048576 byte JSON body")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or body.get("model", self.server.name) != self.server.name:
                raise ValueError("invalid request or model name")
            gguf = self.server.meta.get("format") == "GGUF"
            if self.path == "/v1/prewarm":
                if not gguf:
                    raise ValueError("prewarm requires a GGUF model")
                if set(body) - {"model", "prompt", "messages"} or ("prompt" in body) == ("messages" in body):
                    raise ValueError("prewarm expects only a prompt or messages and optional model")
                key = "messages" if "messages" in body else "prompt"
                result, = self.server.worker.request({"prewarm": True, key: body[key]})
                self.send_json(result)
                return
            chat = self.path == "/v1/chat/completions"
            if chat and gguf:
                inputs = dict(messages=body.get("messages"))
            else:
                prompt = format_chat(body.get("messages")) if chat else body.get("prompt", body.get("text"))
                if not isinstance(prompt, str):
                    raise ValueError("expected a text prompt")
                inputs = dict(prompt=prompt)
            if self.path == "/v1/tokenize":
                encoded, = self.server.worker.request(dict(**inputs, tokenize=True))
                self.send_json(dict(tokens=encoded["ids"], count=len(encoded["ids"])))
                return
            known = {"model", "stream", "temperature", "top_p", "n", "max_tokens",
                     "max_completion_tokens", "messages" if chat else "prompt"}
            if gguf and "cache" in body:
                known.add("cache")
                inputs["cache"] = body["cache"]
            if set(body) - known:
                raise ValueError("unsupported fields: " + ", ".join(sorted(set(body) - known)))
            if body.get("temperature", 0) != 0 or body.get("top_p", 1) != 1 or body.get("n", 1) != 1:
                raise ValueError("only greedy generation with n=1 is available")
            stream = body.get("stream", False)
            cap = body.get("max_completion_tokens", body.get("max_tokens", 32))
            if not isinstance(stream, bool) or type(cap) is not int or cap <= 0:
                raise ValueError("invalid stream flag or token budget")
            self.complete(dict(**inputs, max_tokens=cap, stream=stream), chat)
        except (ValueError, UnicodeError) as exc:
            if not self.started:
                self.send_json(dict(error=dict(message=str(exc), type="invalid_request_error")), 400)
        except RuntimeError as exc:
            if not self.started:
                self.send_json(dict(error=dict(message=str(exc))), 503)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass

    def complete(self, request, chat):
        stream = request["stream"]
        meta = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex, model=self.server.name,
                    created=int(time.time()), object=("chat.completion.chunk" if stream else "chat.completion")
                    if chat else "text_completion")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def packet(text, finish=None, **extra):
            choice = dict(index=0, finish_reason=finish)
            if chat:
                if stream:
                    choice["delta"] = {"content": text} if text else {}
                    if not self.started:
                        choice["delta"]["role"] = "assistant"
                else:
                    choice["message"] = dict(role="assistant", content=text)
            else:
                choice["text"] = text
            body = dict(**meta, choices=[choice], **extra)
            if not stream:
                self.send_json(body)
                return
            if not self.started:
                self.started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
            self.wfile.flush()

        events = self.server.worker.request(request)
        try:
            for event in events:
                if "token" in event:
                    text = decoder.decode(bytes(event["bytes"]))
                    if text:
                        packet(text)
                    continue
                n = event["prompt_tokens"]
                generated = len(event["tokens"])
                usage = dict(prompt_tokens=n, completion_tokens=generated, total_tokens=n + generated)
                stats = {k: event[k] for k in ("reused", "ttft_ms", "decode_tok_s", "device", "backend", "family") if k in event}
                text = decoder.decode(b"", final=True) if stream else event["text"]
                packet(text, event["finish_reason"], usage=usage, blood=stats)
                if stream:
                    self.wfile.write(b"data: [DONE]\n\n")
        finally:
            # Keep the child protocol aligned if a client disconnects mid-stream.
            for _ in events:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--gpu-layers", type=int)
    parser.add_argument("--cpu-experts", action="store_true")
    parser.add_argument("--expert-cache-mib", type=int)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16))
    parser.add_argument("--prefill-batch", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.meta = json.loads(subprocess.check_output([BIN, "inspect", args.model]))
        default = server.meta.get("name") or ("blood-" + server.meta["family"])
        server.name, server.context = args.model_name or default, args.context
        server.worker = Worker(args)
        try:
            print(json.dumps(dict(port=server.server_port, model=server.name, pid=os.getpid())), flush=True)
            server.serve_forever()
        finally:
            server.worker.close()


if __name__ == "__main__":
    main()
