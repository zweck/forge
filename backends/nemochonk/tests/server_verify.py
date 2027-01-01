"""End-to-end verification of Blood's OpenAI-compatible HTTP/UDS server, chat template, and LRU prefix cache."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from chat_template import IncrementalTokenDecoder, StopSequenceFilter, TekkenCodec
from prefix_cache import PrefixCache


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float = 120.0):
        super().__init__('localhost', timeout=timeout)
        self._sock_path = sock_path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._sock_path)
        self.sock = sock


def _http_req(conn_factory, method: str, path: str, body=None, headers=None, stream=False):
    conn = conn_factory()
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        hdrs['Content-Type'] = 'application/json'
        hdrs['Content-Length'] = str(len(data))
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    if not stream:
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw.decode('utf-8')) if raw else {}
    events = []
    if resp.status != 200:
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw.decode('utf-8')) if raw else {}
    while True:
        line = resp.fp.readline()
        if not line:
            break
        s = line.decode('utf-8').strip()
        if not s or not s.startswith('data:'):
            continue
        payload = s[5:].strip()
        if payload == '[DONE]':
            events.append('[DONE]')
            break
        events.append(json.loads(payload))
    conn.close()
    return resp.status, events


def _wait_ready(conn_factory, proc, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
            raise RuntimeError(f'server exited early ({proc.returncode}):\n{out}')
        try:
            code, data = _http_req(conn_factory, 'GET', '/health')
            if code == 200 and data.get('status') == 'ok':
                return data
        except Exception:
            time.sleep(0.15)
    raise TimeoutError('server startup timeout')


def _stop_server(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return proc.returncode


def verify_unit_components(root: Path, tekken_path: Path):
    codec = TekkenCodec(tekken_path)

    # 1. Exact Tekken v15 alignment against frozen 10-task & 3-task benchmark prompts
    bench = json.loads((root / 'tests/prompts/bench_prompts.json').read_bytes())
    smoke = json.loads((root / 'tests/prompts/prompts.json').read_bytes())
    for tid, spec in list(bench.items()) + list(smoke.items()):
        toks, bounds = codec.format_chat(
            [{'role': 'system', 'content': spec['system']}, {'role': 'user', 'content': spec['user']}],
            reasoning_effort='high',
            enable_thinking=True,
        )
        assert toks == spec['tokens'], f'Tokenization mismatch on {tid}'
        assert len(bounds) == 2 and bounds[0] < bounds[1] < len(toks)

    # 2. Multi-turn chat formatting + boundaries
    mt_toks, mt_bounds = codec.format_chat(
        [
            {'role': 'system', 'content': 'You are a coder.'},
            {'role': 'user', 'content': 'Write add(a, b).'},
            {'role': 'assistant', 'content': 'def add(a, b): return a + b', 'reasoning_content': 'Simple sum.'},
            {'role': 'user', 'content': 'Add type hints.'},
        ],
        reasoning_effort='high',
        enable_thinking=True,
    )
    assert mt_toks[0] == 1 and mt_toks[-1] == 4
    assert 34 in mt_toks and 35 in mt_toks and 2 in mt_toks
    assert len(mt_bounds) >= 4

    # 3. UTF-8 multi-byte incremental detokenizer across split byte tokens (emoji 🚀 + em-dash —)
    test_str = 'Hello 🚀 — café'
    ids_u = codec.encode_text(test_str)
    dec = IncrementalTokenDecoder(codec)
    out = ''.join(dec.push(t) for t in ids_u) + dec.flush()
    assert out == test_str and '\ufffd' not in out, (out, test_str)

    # 4. StopSequenceFilter across arbitrary chunk splits
    flt = StopSequenceFilter(['\n```', 'END'])
    pieces = ['def f():\n', '    return 1\n', '`', '``\n', 'extra']
    emitted = ''.join(flt.push(p) for p in pieces) + flt.flush()
    assert flt.stopped and flt.matched_stop == '\n```'
    assert emitted == 'def f():\n    return 1', repr(emitted)

    # 5. Semantic-boundary prioritization in PrefixCache.select_checkpoints
    pc = PrefixCache(max_bytes=2048 * 2**20, stride=1024, min_tokens=64, max_checkpoints_per_request=6)
    ck_6k = pc.select_checkpoints(0, 6482, boundaries=[6364, 6376])
    assert 6364 in ck_6k and 6376 in ck_6k and 6481 in ck_6k and len(ck_6k) <= 6, ck_6k
    ck_11k = pc.select_checkpoints(0, 11813, boundaries=[11695, 11707])
    assert 11695 in ck_11k and 11707 in ck_11k and 11812 in ck_11k and len(ck_11k) <= 6, ck_11k
    # Deep multi-turn (>6 boundaries): keeps system boundary (boundaries[0]), latest turns, and plen-1.
    mt_b = [2000, 2012, 2400, 2800, 3200, 3600, 4000, 4400]
    ck_mt = pc.select_checkpoints(0, 4500, boundaries=mt_b)
    assert len(ck_mt) == 6 and 2000 in ck_mt and 4400 in ck_mt and 4499 in ck_mt, ck_mt
    # Tight budget fit filter: drops too-large end_pt without starving shorter semantic boundaries.
    ck_tight = pc.select_checkpoints(0, 11813, boundaries=[6376, 11707], fits=lambda c: c <= 7000)
    assert 6376 in ck_tight and all(c <= 7000 for c in ck_tight), ck_tight

    return dict(
        frozen_prompt_matches=len(bench) + len(smoke),
        multiturn_boundaries=len(mt_bounds),
        utf8_incremental_ok=True,
        stop_filter_split_ok=True,
        semantic_checkpoint_priority_ok=True,
    )


def verify_tcp_fixture_server(root: Path, tekken_path: Path):
    # Pick an ephemeral free localhost port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]

    api_key = 'blood-test-key-123'
    cmd = [
        sys.executable, '-Bu', str(root / 'tools/server.py'),
        '--fixture', '--tekken', str(tekken_path),
        '--host', '127.0.0.1', '--port', str(port),
        '--model-name', 'blood-fixture-test',
        '--context', '512',
        '--prefix-cache-mib', '64',
        '--cache-min-tokens', '8',
        '--api-key', api_key,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    conn_fn = lambda: http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    auth = {'Authorization': f'Bearer {api_key}'}
    try:
        health = _wait_ready(conn_fn, proc)
        assert health['backend'] == 'fixture' and health['context_size'] == 512 and health['dsa_topk'] == 2048

        # Auth checks
        code, _ = _http_req(conn_fn, 'GET', '/v1/models')
        assert code == 401
        code, models = _http_req(conn_fn, 'GET', '/v1/models', headers=auth)
        assert code == 200 and models['data'][0]['id'] == 'blood-fixture-test'

        # /v1/tokenize check against frozen prompt
        smoke = json.loads((root / 'tests/prompts/prompts.json').read_bytes())['floor']
        code, tok_res = _http_req(conn_fn, 'POST', '/v1/tokenize', headers=auth, body={
            'messages': [{'role': 'system', 'content': smoke['system']}, {'role': 'user', 'content': smoke['user']}],
            'reasoning_effort': 'high',
        })
        assert code == 200 and tok_res['tokens'] == smoke['tokens']

        # Non-streaming vs Streaming exact equivalence + bare_code fence suppression!
        req_fenced = {
            'model': 'blood-fixture-test',
            'messages': [{'role': 'system', 'content': 'Return code.'}, {'role': 'user', 'content': 'Write f(x).'}],
            'max_tokens': 8,
            'enable_thinking': False,
            'bare_code': False,
            'return_token_ids': True,
            'stream': False,
        }
        code, r_fenced = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body=req_fenced)
        assert code == 200 and r_fenced['choices'][0]['message']['content'].startswith('```'), r_fenced
        assert r_fenced['blood']['interventions'] == 0

        req_body = dict(req_fenced, bare_code=True)
        code, r_sync = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body=req_body)
        assert code == 200, r_sync
        assert r_sync['blood']['bare_code'] is True
        assert r_sync['blood']['interventions'] == 1, r_sync['blood']
        assert r_sync['choices'][0]['message']['content'] == 'def f(): return 1', r_sync['choices']
        assert r_sync['blood']['reserve'] == r_sync['blood']['cap'] - 2

        req_stream = dict(req_body, stream=True, stream_options={'include_usage': True})
        code, evs = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body=req_stream, stream=True)
        assert code == 200 and evs[-1] == '[DONE]'
        s_content = ''.join(e['choices'][0]['delta'].get('content', '') for e in evs[:-1] if e.get('choices'))
        s_final = evs[-2]
        assert s_content == r_sync['choices'][0]['message']['content']
        assert s_final['blood']['token_ids'] == r_sync['blood']['token_ids']
        assert s_final['usage']['prompt_tokens'] == r_sync['usage']['prompt_tokens']
        assert s_final['blood']['cache_hit'] is True and s_final['blood']['reused_tokens'] > 0

        # Stop sequence trimming over SSE stream
        code, stop_evs = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body={
            'model': 'blood-fixture-test',
            'messages': [{'role': 'system', 'content': 'Return code.'}, {'role': 'user', 'content': 'Write f(x).'}],
            'max_tokens': 8, 'enable_thinking': False, 'bare_code': True, 'stop': [' return'], 'stream': True,
        }, stream=True)
        assert code == 200 and stop_evs[-1] == '[DONE]'
        stop_text = ''.join(e['choices'][0]['delta'].get('content', '') for e in stop_evs[:-1] if e.get('choices'))
        assert stop_text == 'def f():' and stop_evs[-2]['choices'][0]['finish_reason'] == 'stop', (stop_text, stop_evs[-2])

        # Reasoning budget control + separate reasoning_content SSE delta check
        code, r_bud_evs = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body={
            'model': 'blood-fixture-test',
            'messages': [{'role': 'user', 'content': 'Think briefly.'}],
            'max_tokens': 16,
            'enable_thinking': True,
            'reasoning_budget': 4,
            'bare_code': True,
            'stream': True,
        }, stream=True)
        assert code == 200 and r_bud_evs[-1] == '[DONE]'
        bud_reason = ''.join(e['choices'][0]['delta'].get('reasoning_content', '') for e in r_bud_evs[:-1] if e.get('choices'))
        bud_ans = ''.join(e['choices'][0]['delta'].get('content', '') for e in r_bud_evs[:-1] if e.get('choices'))
        assert bud_reason == 'planplan' and bud_ans == 'def f(): return 1', (bud_reason, bud_ans)
        assert r_bud_evs[-2]['blood']['reserve'] == 10 and r_bud_evs[-2]['blood']['interventions'] == 1, r_bud_evs[-2]['blood']

        # Legacy /v1/completions streaming + non-streaming
        code, c_sync = _http_req(conn_fn, 'POST', '/v1/completions', headers=auth, body={
            'model': 'blood-fixture-test', 'prompt': 'def add(a, b):', 'max_tokens': 6,
            'return_token_ids': True, 'stream': False,
        })
        assert code == 200
        code, c_evs = _http_req(conn_fn, 'POST', '/v1/completions', headers=auth, body={
            'model': 'blood-fixture-test', 'prompt': 'def add(a, b):', 'max_tokens': 6,
            'return_token_ids': True, 'stream': True,
        }, stream=True)
        assert code == 200 and c_evs[-1] == '[DONE]'
        c_text = ''.join(e['choices'][0].get('text', '') for e in c_evs[:-1] if e.get('choices'))
        assert c_text == c_sync['choices'][0]['text']

        # Error handling: context exceeded & bad body
        code, err = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body={'messages': []})
        assert code == 400 and 'error' in err
        code, err2 = _http_req(conn_fn, 'POST', '/v1/chat/completions', headers=auth, body={
            'messages': [{'role': 'user', 'content': 'x ' * 600}], 'max_tokens': 16,
        })
        assert code == 400 and 'error' in err2
    finally:
        rc = _stop_server(proc)
    assert rc == 0, f'fixture server exit code {rc}'
    return dict(
        tcp_auth_ok=True,
        tokenize_exact=True,
        stream_equals_sync=True,
        reasoning_budget_ok=True,
        completions_ok=True,
        error_400_ok=True,
        clean_shutdown=True,
    )


def verify_uds_gpu_long_context_server(root: Path, tekken_path: Path, dense_fp8: bool = False, mtp_depth: int = 0):
    """Run live Unix-socket GPU server on RTX 3090 with ctx=4096 (>2048 DSA!), LRU cache, streaming & sampling."""
    with tempfile.TemporaryDirectory() as tmpd:
        sock = Path(tmpd) / 'blood.sock'
        cmd = [
            sys.executable, '-Bu', str(root / 'tools/server.py'),
            '--synthetic-gpu', '--synthetic-vocab', '4096',
            '--tekken', str(tekken_path),
            '--unix-socket', str(sock),
            '--model-name', 'blood-gpu-4k-test',
            '--context', '4096',
            '--headroom-gib', '0.25',
            '--prefix-cache-mib', '160',
            '--cache-stride', '256',
            '--cache-min-tokens', '64',
        ] + (['--dense-fp8'] if dense_fp8 else []) + (
            ['--mtp', '--mtp-depth', str(mtp_depth), '--mtp-draft-vocab', '0'] if mtp_depth > 0 else []
        )
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        conn_fn = lambda: UnixHTTPConnection(str(sock), timeout=120)
        try:
            health = _wait_ready(conn_fn, proc, timeout=90)
            assert health['backend'] == 'gpu-synthetic' and health['context_size'] == 4096
            assert health['dense_fp8'] is dense_fp8, health
            assert health['weight_mode'] == ('fp8_dense+mxfp4' if dense_fp8 else 'bf16_dense+mxfp4'), health
            assert health['mtp_enabled'] is (mtp_depth > 0), health
            assert health['mtp_depth'] == mtp_depth, health

            # Build a >2,048-token shared repository prefix using Tekken IDs < 4096 (for synthetic-vocab=4096 on RTX 3090).
            repo_ctx = ''.join(
                f'def f(x, y):\n    return x + y + {i % 9}\n'
                for i in range(150)
            )
            msgs_a = [
                {'role': 'system', 'content': repo_ctx},
                {'role': 'user', 'content': 'def f(x, y):\n    return x + y\n'},
            ]
            msgs_b = [
                {'role': 'system', 'content': repo_ctx},
                {'role': 'user', 'content': 'def f(x, y):\n    return x * y\n'},
            ]

            code, tok_a = _http_req(conn_fn, 'POST', '/v1/tokenize', body={
                'messages': msgs_a, 'reasoning_effort': 'none',
            })
            assert code == 200 and tok_a['count'] > 2100 and max(tok_a['tokens']) < 4096, (tok_a['count'], max(tok_a['tokens']))

            # 1. Cold long-context request (>2,048 -> DSA active!) with prefix_cache=True (populates system boundary!)
            code, ra_cold = _http_req(conn_fn, 'POST', '/v1/chat/completions', body={
                'messages': msgs_a, 'max_tokens': 12, 'enable_thinking': False, 'reasoning_effort': 'none',
                'bare_code': True, 'prefix_cache': True, 'return_token_ids': True,
            })
            assert code == 200, ra_cold
            assert ra_cold['blood']['dsa_active'] is True
            assert ra_cold['blood']['cache_hit'] is False
            assert ra_cold['usage']['prompt_tokens'] == tok_a['count']

            # 2. Second task sharing the >2,048-token system repo prefix -> streaming SSE cache HIT!
            code, rb_evs = _http_req(conn_fn, 'POST', '/v1/chat/completions', body={
                'messages': msgs_b, 'max_tokens': 12, 'enable_thinking': False, 'reasoning_effort': 'none',
                'bare_code': True, 'prefix_cache': True, 'return_token_ids': True,
                'stream': True, 'stream_options': {'include_usage': True},
            }, stream=True)
            assert code == 200 and rb_evs[-1] == '[DONE]'
            rb_final = rb_evs[-2]
            rb_content = ''.join(e['choices'][0]['delta'].get('content', '') for e in rb_evs[:-1] if e.get('choices'))
            assert rb_final['blood']['dsa_active'] is True
            assert rb_final['blood']['cache_hit'] is True
            # Even with stride=256 (>8 stride points), semantic boundary must be prioritized and hit immediately!
            expected_sem = tok_a['boundaries'][-1]
            assert rb_final['blood']['reused_tokens'] == expected_sem, (rb_final['blood'], expected_sem)

            # 3. Compare cached Task B against cold (prefix_cache=False) Task B -> 100% BIT-IDENTICAL!
            code, rb_cold = _http_req(conn_fn, 'POST', '/v1/chat/completions', body={
                'messages': msgs_b, 'max_tokens': 12, 'enable_thinking': False, 'reasoning_effort': 'none',
                'bare_code': True, 'prefix_cache': False, 'return_token_ids': True,
            })
            assert code == 200
            assert rb_final['blood']['token_ids'] == rb_cold['blood']['token_ids']
            assert rb_content == rb_cold['choices'][0]['message']['content']
            if mtp_depth > 0:
                assert rb_final['blood'].get('mtp', {}).get('rounds', 0) >= 1, rb_final['blood']
                assert rb_cold['blood'].get('mtp', {}).get('rounds', 0) >= 1, rb_cold['blood']

            # 4. Stochastic sampling determinism (temperature=0.7, top_p=0.9, top_k=40, seed=42)
            s_req = {
                'messages': [{'role': 'user', 'content': 'def f(x, y):\n    return x + y\n' * 4}],
                'max_tokens': 8, 'enable_thinking': False, 'reasoning_effort': 'none', 'bare_code': True,
                'temperature': 0.7, 'top_p': 0.9, 'top_k': 40, 'seed': 42,
                'prefix_cache': False, 'return_token_ids': True,
            }
            code, s1 = _http_req(conn_fn, 'POST', '/v1/chat/completions', body=s_req)
            code2, s2 = _http_req(conn_fn, 'POST', '/v1/chat/completions', body=s_req)
            assert code == 200 and code2 == 200, (s1, s2)
            assert s1['blood']['token_ids'] == s2['blood']['token_ids']

            # 5. LRU eviction & /v1/cache/stats + /v1/cache/clear
            for k in range(5):
                unique_sys = ''.join(f'def f(x, y):\n    return x + {k} + {j % 9}\n' for j in range(10))
                code, ev_r = _http_req(conn_fn, 'POST', '/v1/chat/completions', body={
                    'messages': [{'role': 'system', 'content': unique_sys}, {'role': 'user', 'content': f'return {k}'}],
                    'max_tokens': 6, 'enable_thinking': False, 'reasoning_effort': 'none', 'prefix_cache': True,
                })
                assert code == 200, ev_r
            code, cstats = _http_req(conn_fn, 'GET', '/v1/cache/stats')
            assert code == 200 and cstats['used_bytes'] <= cstats['max_bytes'] and cstats['evictions'] >= 1, cstats

            code, cleared = _http_req(conn_fn, 'POST', '/v1/cache/clear', body={})
            assert code == 200 and cleared['cache']['entries'] == 0 and cleared['cache']['used_bytes'] == 0
            code, h_after = _http_req(conn_fn, 'GET', '/health')
            assert code == 200 and h_after['gpu']['snapshots_bytes'] == 0
        finally:
            rc = _stop_server(proc)
        assert rc == 0, f'gpu server exit code {rc}'
        assert not sock.exists(), 'unix socket not cleaned up on exit'

        return dict(
            dense_fp8=dense_fp8,
            mtp_depth=mtp_depth,
            weight_mode=health['weight_mode'],
            prompt_tokens_task_a=tok_a['count'],
            dsa_active_past_2048=True,
            cached_reused_tokens=rb_final['blood']['reused_tokens'],
            cached_snapshot_ms=rb_final['blood']['snapshot_ms'],
            cached_matches_cold_bit_identical=True,
            seeded_sampling_deterministic=True,
            lru_evictions=cstats['evictions'],
            cache_clear_zero_vram_snaps=True,
            clean_uds_shutdown=True,
            task_a_tokens=ra_cold['blood']['token_ids'],
            task_b_tokens=rb_cold['blood']['token_ids'],
            mtp_cold=rb_cold['blood'].get('mtp'),
            mtp_cached=rb_final['blood'].get('mtp'),
        )


def main():
    root = Path(__file__).resolve().parents[1]
    if len(sys.argv) < 2:
        raise SystemExit("Usage: server_verify.py path/to/tekken.json [--no-gpu]")
    tekken = Path(sys.argv[1])
    u = verify_unit_components(root, tekken)
    tcp = verify_tcp_fixture_server(root, tekken)
    gpu = None
    gpu_fp8 = None
    gpu_mtp = None
    gpu_fp8_mtp = None
    if (root / 'build/gpu.so').exists() and '--no-gpu' not in sys.argv:
        gpu = verify_uds_gpu_long_context_server(root, tekken, dense_fp8=False, mtp_depth=0)
        gpu_fp8 = verify_uds_gpu_long_context_server(root, tekken, dense_fp8=True, mtp_depth=0)
        gpu_mtp = verify_uds_gpu_long_context_server(root, tekken, dense_fp8=False, mtp_depth=3)
        gpu_fp8_mtp = verify_uds_gpu_long_context_server(root, tekken, dense_fp8=True, mtp_depth=3)
        assert gpu_mtp['task_a_tokens'] == gpu['task_a_tokens'], (gpu_mtp['task_a_tokens'], gpu['task_a_tokens'])
        assert gpu_mtp['task_b_tokens'] == gpu['task_b_tokens'], (gpu_mtp['task_b_tokens'], gpu['task_b_tokens'])
        assert gpu_fp8_mtp['task_a_tokens'] == gpu_fp8['task_a_tokens'], (gpu_fp8_mtp['task_a_tokens'], gpu_fp8['task_a_tokens'])
        assert gpu_fp8_mtp['task_b_tokens'] == gpu_fp8['task_b_tokens'], (gpu_fp8_mtp['task_b_tokens'], gpu_fp8['task_b_tokens'])
    print(json.dumps(dict(
        unit=u, tcp_fixture=tcp,
        uds_gpu_4k=gpu, uds_gpu_4k_fp8=gpu_fp8,
        uds_gpu_4k_mtp=gpu_mtp, uds_gpu_4k_fp8_mtp=gpu_fp8_mtp,
    ), indent=2))


if __name__ == '__main__':
    main()
