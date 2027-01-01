"""Exercise the public executable and loopback adapter in a short-lived process."""
import argparse
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(model, cuda):
    cmd = [ROOT / "build/blood", "serve", model, "--port", "0", "--context", "128"]
    if cuda:
        cmd.append("--cuda")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=dict(os.environ, PY=sys.executable))
    try:
        ready = json.loads(proc.stdout.readline())
        def request(path, body=None, expected=200):
            conn = http.client.HTTPConnection("127.0.0.1", ready["port"], timeout=30)
            try:
                conn.request("GET" if body is None else "POST", path,
                             json.dumps(body) if body is not None else None,
                             {"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read().decode()
                assert resp.status == expected, (resp.status, data)
                if expected != 200 or not body or not body.get("stream"):
                    return json.loads(data)
                assert data.endswith("data: [DONE]\n\n")
                return [json.loads(line[6:]) for line in data.splitlines()
                        if line.startswith("data: {")]
            finally:
                conn.close()

        health = request("/health")
        meta = json.loads(subprocess.check_output([ROOT / "build/blood", "inspect", model]))
        assert health["status"] == "ok" and health["family"] == meta["family"]
        assert health["backend"] == meta["backend"]
        name = request("/v1/models")["data"][0]["id"]
        assert request("/v1/tokenize", {"text": "hello"})["count"] == 1
        messages = [dict(role="user", content="用中文说你好。")]
        body = dict(model=name, messages=messages, max_tokens=14, temperature=0)
        text = request("/v1/chat/completions", body)
        events = request("/v1/chat/completions", dict(body, stream=True))
        output = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in events)
        assert output and text["choices"][0]["message"]["content"] == output
        assert events[0]["choices"][0]["delta"]["role"] == "assistant"
        assert text["usage"] == events[-1]["usage"]
        expected_reuse = 0 if meta.get("format") == "GGUF" else text["usage"]["prompt_tokens"] - 1
        assert events[-1]["blood"]["reused"] == expected_reuse
        assert text["blood"]["backend"] == meta["backend"]
        completion = dict(prompt="def add(a, b):\n    return", max_tokens=9)
        plain = request("/v1/completions", completion)
        chunks = request("/v1/completions", dict(completion, stream=True))
        assert "".join(e["choices"][0]["text"] for e in chunks) == plain["choices"][0]["text"]
        for extra in [dict(temperature=1), dict(max_tokens=-1), dict(max_tokens=300, stream=True),
                      dict(model="unknown"), dict(stop=["abc"])]:
            assert request("/v1/chat/completions", dict(body, **extra), 400)["error"]
        assert request("/v1/chat/completions", body)["choices"] == text["choices"]
        prewarm = "/v1/prewarm"
        assert request(prewarm, {}, 400)["error"]
        if meta.get("format") == "GGUF":
            assert request(prewarm, dict(prompt="abc", messages=messages), 400)["error"]
            assert request(prewarm, dict(messages=messages, stream=True), 400)["error"]
            warm = request(prewarm, dict(model=name, messages=messages))
            assert warm["prewarmed"] and 0 < warm["cached_tokens"] < text["usage"]["prompt_tokens"]
            hits = request("/v1/chat/completions", dict(body, stream=True))
            assert hits[-1]["blood"]["reused"] == warm["cached_tokens"]
            assert "".join(e["choices"][0]["delta"].get("content", "") for e in hits) == output
            assert hits[-1]["usage"] == text["usage"]
            warm = request(prewarm, dict(prompt=completion["prompt"]))
            hit = request("/v1/completions", completion)
            assert hit["blood"]["reused"] == warm["cached_tokens"] > 0
            assert hit["choices"] == plain["choices"]
            assert request("/v1/completions", dict(completion, cache=False))["blood"]["reused"] == 0
            assert request("/v1/completions", completion)["blood"]["reused"] == 0
        else:
            assert request(prewarm, dict(prompt="abc"), 400)["error"]
        return dict(device=plain["blood"]["device"], chat_sse_exact=True, completion_sse_exact=True,
                    reused=events[-1]["blood"]["reused"], prewarm=meta.get("format") == "GGUF",
                    invalid_requests=8 if meta.get("format") == "GGUF" else 7, recovery=True)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        proc.stdout.close()
        assert proc.returncode == 0, proc.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    print(json.dumps([check(args.model, cuda) for cuda in ([False, True] if args.cuda else [False])], indent=2))
