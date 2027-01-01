"""OpenAI-compatible local HTTP / Unix-socket server for the Blood NemoChonk GPU engine.

Supports:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/cache/stats
  - POST /v1/cache/clear
  - POST /v1/tokenize
  - POST /v1/chat/completions  (streaming SSE + non-streaming, bare_code, reasoning budget, prefix cache)
  - POST /v1/completions       (streaming SSE + non-streaming, bare_code, prefix cache)
"""
from __future__ import annotations

import argparse
import ctypes as c
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import socketserver
import sys
import threading
import time
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from barecode import FENCE_ONLY_WS, build_draft_shortlist, build_vocab_meta
from chat_template import (
    IncrementalTokenDecoder,
    StopSequenceFilter,
    TOK_EOS,
    TOK_THINK,
    TOK_THINK_END,
    TekkenCodec,
)
from checkpoint import MTP_BASE, TAIL, VOCAB, layout, mtp_layout
from prefix_cache import PrefixCache
from runtime import Runtime, ids
from memory_options import MemoryPolicy, add_memory_options


def _bf_u16(a):
    high = np.asarray(a, 'f').view('uint32')
    return ((high + 32767 + ((high >> 16) & 1)) >> 16).astype('uint16')


def _make_synthetic_gpu_runtime(size: int, headroom_bytes: int, tekken_path: Path, vocab: int = 4096, dense_fp8: bool = False, mtp_depth: int = 0, memory=MemoryPolicy()) -> Runtime:
    """Create a synthetic 40-block (+ optional MTP) GPU Runtime for local RTX 3090 server testing."""
    rt = Runtime(None, size=size, fixture=False, gpu=True, skip_upload=True, tekken=None, dense_fp8=dense_fp8, mtp_depth=mtp_depth, draft_vocab=0, memory=memory)
    rt.lib.ink_gpu_reset()
    memory.configure(rt.lib)
    if rt.lib.ink_gpu_set_dense_fp8(1 if dense_fp8 else 0) != 1:
        raise RuntimeError('ink_gpu_set_dense_fp8 failed')
    if rt.lib.ink_gpu_set_mtp(mtp_depth) != 1:
        raise RuntimeError('ink_gpu_set_mtp failed')
    rng = np.random.default_rng(7070)
    storage = {}
    entries = list(layout())
    if mtp_depth > 0:
        entries.extend(mtp_layout())
    for slot, name, m, n, kind in entries:
        actual_m = vocab if slot in (TAIL, TAIL + 3) else m
        if slot >= MTP_BASE:
            off = slot - MTP_BASE
            key = ('mtp', actual_m, n, kind, off if off < 32 else ('e', off % 2, (off - 32) // 2 % 4))
        else:
            key = (
                actual_m, n, kind,
                slot if slot >= TAIL else (slot % 2048 if slot % 2048 < 32 else ('e', slot % 2, (slot - 32) // 2 % 4)),
            )
        if key not in storage:
            scale = None
            if kind == 2:
                w = rng.integers(0, 256, (actual_m, n // 2), dtype='uint8')
                scale = rng.integers(118, 121, (actual_m, n // 32), dtype='uint8')
            elif kind == 1:
                w = np.zeros(n, dtype='f')
                w[:10] = 5.0 + np.linspace(0.5, 0.0, 10, dtype='f')
            else:
                if slot == TAIL:
                    w = _bf_u16(rng.normal(scale=0.25, size=(actual_m, n)))
                elif slot == TAIL + 3:
                    w = _bf_u16(rng.normal(scale=0.02, size=(actual_m, n)))
                elif actual_m == 1:
                    if n in (3, 24) or name.endswith('.bias'):
                        w = _bf_u16(rng.normal(scale=0.05, size=(1, n)))
                    elif '_conv1d' in name:
                        w = _bf_u16(rng.normal(scale=0.25, size=(1, n)))
                    else:
                        w = _bf_u16(1.0 + rng.normal(scale=0.05, size=(1, n)))
                else:
                    w = _bf_u16(rng.normal(scale=1.0 / np.sqrt(n) * 0.3, size=(actual_m, n)))
            storage[key] = (w, scale)
        w, scale = storage[key]
        ok = rt.lib.ink_gpu_bind(
            slot, c.c_void_p(w.ctypes.data),
            None if scale is None else c.c_void_p(scale.ctypes.data),
            actual_m, n, kind,
        )
        if ok != 1:
            raise RuntimeError(f'synthetic bind failed: {name}')
    if rt.lib.ink_gpu_upload(size, headroom_bytes) != 1:
        raise RuntimeError('synthetic ink_gpu_upload failed')
    rt.checkpoint = type('SyntheticCheckpoint', (), {'count': len(entries)})()
    if memory.mapped: rt.checkpoint.storage = storage
    rt.set_vocab_meta(build_vocab_meta(tekken_path))
    return rt


def _blood_forced(used: int, cap: int, reserve: int, thinking: bool) -> int:
    if reserve == 0:
        return 0xffffffff
    if used == 0:
        return TOK_THINK
    if thinking and used + 1 >= cap - reserve:
        return TOK_THINK_END
    return 0xffffffff


def _fence_next(started: bool, bt_run: int, tilde_run: int, meta_bits: int) -> tuple[bool, int, int]:
    if not started:
        started = (meta_bits & FENCE_ONLY_WS) == 0
    tail_bt = (meta_bits >> 8) & 3
    all_bt = (meta_bits >> 12) & 1
    bt_run = min(2, bt_run + tail_bt) if all_bt else min(2, tail_bt)
    tail_tl = (meta_bits >> 10) & 3
    all_tl = (meta_bits >> 13) & 1
    tilde_run = min(2, tilde_run + tail_tl) if all_tl else min(2, tail_tl)
    return started, bt_run, tilde_run


def _sample_from_logits(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: np.random.Generator,
    vocab_meta: np.ndarray | None,
    ban_mask: int,
) -> tuple[int, int]:
    """Fail-closed stochastic sampling honoring Blood's exact bare-code ban_mask."""
    if not np.isfinite(logits).all():
        return 0xffffffff, 0
    raw_top = int(np.argmax(logits))
    scores = logits.astype('float64', copy=True)
    if ban_mask and vocab_meta is not None:
        banned = (vocab_meta & np.uint32(ban_mask)) != 0
        scores[banned] = -np.inf
        if not np.isfinite(scores).any():
            return 0xffffffff, 0
    if top_k > 0 and top_k < scores.size:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        mask = np.ones(scores.size, dtype=bool)
        mask[idx] = False
        scores[mask] = -np.inf
    scaled = scores / float(temperature)
    peak = np.max(scaled)
    if not np.isfinite(peak):
        return 0xffffffff, 0
    probs = np.exp(scaled - peak)
    probs[~np.isfinite(scores)] = 0.0
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0xffffffff, 0
    probs /= total
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs, kind='stable')
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        keep = int(np.searchsorted(csum, top_p, side='left')) + 1
        keep = max(1, min(keep, order.size))
        cand = order[:keep]
        p = sorted_p[:keep]
        p /= p.sum()
        tok = int(rng.choice(cand, p=p))
    else:
        tok = int(rng.choice(scores.size, p=probs))
    intervened = 1 if (ban_mask and vocab_meta is not None and (int(vocab_meta[raw_top]) & ban_mask) != 0) else 0
    return tok, intervened


class BloodServerEngine:
    """Thread-safe inference engine coordinator wrapping Blood Runtime + PrefixCache + TekkenCodec."""

    def __init__(
        self,
        rt: Runtime,
        codec: TekkenCodec,
        cache: PrefixCache,
        *,
        model_name: str,
        backend_label: str,
        default_bare_code: bool = False,
        default_reasoning_effort: str | None = 'high',
        load_seconds: float = 0.0,
    ):
        self.rt = rt
        self.codec = codec
        self.cache = cache
        self.model_name = model_name
        self.backend_label = backend_label
        self.default_bare_code = default_bare_code
        self.default_reasoning_effort = default_reasoning_effort
        self.load_seconds = load_seconds
        self.started_at = int(time.time())
        self.lock = threading.Lock()
        self.requests_total = 0

    def warmup(self) -> float:
        t0 = time.perf_counter()
        with self.lock:
            if self.backend_label == 'fixture':
                return 0.0
            toks = [1, 3, 1024, 1025, 4]
            if self.rt.size >= 16:
                if self.rt.gpu:
                    for _ in self.rt.stream_decode(toks, cap=6, reserve=2, bare_code=True):
                        pass
                else:
                    self.rt.decode(toks, cap=4, reserve=2, bare_code=True)
        return time.perf_counter() - t0

    def health(self) -> dict:
        with self.lock:
            gpu_info = self.rt.gpu_stats() if self.rt.gpu else None
            cache_stats = self.cache.stats()
        return dict(
            status='ok',
            model=self.model_name,
            backend=self.backend_label,
            dense_fp8=bool(self.rt.dense_fp8),
            weight_mode=('fp8_dense+mxfp4' if self.rt.dense_fp8 else 'bf16_dense+mxfp4') if self.rt.gpu else self.backend_label,
            mtp_enabled=bool(self.rt.gpu and self.rt.mtp_depth > 0),
            mtp_depth=int(self.rt.mtp_depth) if self.rt.gpu else 0,
            mtp_draft_vocab=int(self.rt.draft_vocab) if (self.rt.gpu and self.rt.mtp_depth > 0) else 0,
            context_size=self.rt.size,
            dsa_topk=2048,
            default_bare_code=self.default_bare_code,
            default_reasoning_effort=self.default_reasoning_effort,
            load_seconds=round(self.load_seconds, 4),
            requests_total=self.requests_total,
            cache=cache_stats,
            gpu=gpu_info,
        )

    def resolve_params(self, body: dict, is_chat: bool) -> dict:
        ctk = body.get('chat_template_kwargs') or {}
        if not isinstance(ctk, dict):
            raise ValueError('chat_template_kwargs must be an object')
        blood_ext = body.get('blood') or {}
        if not isinstance(blood_ext, dict):
            raise ValueError('blood extension must be an object')

        # Thinking enablement
        enable_thinking = True
        if 'enable_thinking' in ctk:
            enable_thinking = bool(ctk['enable_thinking'])
        elif 'enable_thinking' in body:
            enable_thinking = bool(body['enable_thinking'])
        elif 'thinking' in body:
            enable_thinking = bool(body['thinking'])

        eff = body.get('reasoning_effort', ctk.get('reasoning_effort', self.default_reasoning_effort))
        if isinstance(eff, str) and eff.strip().lower() in ('none', 'off', 'false', ''):
            enable_thinking = False
            eff = None
        if not is_chat:
            enable_thinking = False
            eff = None

        bare_code = self.default_bare_code
        for src in (blood_ext, ctk, body):
            if 'bare_code' in src:
                bare_code = bool(src['bare_code'])

        prefix_cache = bool(body.get('prefix_cache', blood_ext.get('prefix_cache', True)))
        return_token_ids = bool(body.get('return_token_ids', blood_ext.get('return_token_ids', False)))

        raw_max = body.get('max_completion_tokens')
        if raw_max is None:
            raw_max = body.get('max_tokens')
        max_tokens = 512 if raw_max is None else int(raw_max)
        if max_tokens < 1:
            raise ValueError('max_tokens must be >= 1')

        reasoning_reserve = body.get('reasoning_reserve', blood_ext.get('reasoning_reserve'))
        reasoning_budget = body.get('reasoning_budget', blood_ext.get('reasoning_budget'))

        temperature = float(body.get('temperature', 0.0) or 0.0)
        if temperature < 0.0:
            raise ValueError('temperature must be >= 0')
        top_p = float(body.get('top_p', 1.0) if body.get('top_p') is not None else 1.0)
        top_k = int(body.get('top_k', 0) if body.get('top_k') is not None else 0)
        seed = body.get('seed')
        if seed is not None:
            seed = int(seed)

        stop_raw = body.get('stop')
        if stop_raw is None:
            stops: list[str] = []
        elif isinstance(stop_raw, str):
            stops = [stop_raw]
        elif isinstance(stop_raw, list):
            stops = [str(x) for x in stop_raw if x]
        else:
            raise ValueError('stop must be a string or list of strings')

        stream = bool(body.get('stream', False))
        stream_opts = body.get('stream_options') or {}
        include_usage = bool(stream_opts.get('include_usage', False)) if isinstance(stream_opts, dict) else False

        return dict(
            enable_thinking=enable_thinking,
            reasoning_effort=eff,
            bare_code=bare_code,
            prefix_cache=prefix_cache,
            return_token_ids=return_token_ids,
            max_tokens=max_tokens,
            reasoning_reserve=None if reasoning_reserve is None else int(reasoning_reserve),
            reasoning_budget=None if reasoning_budget is None else int(reasoning_budget),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stops=stops,
            stream=stream,
            include_usage=include_usage,
        )

    def _compute_budget(self, prompt_len: int, p: dict, is_chat: bool) -> tuple[int, int, int]:
        """Compute Blood `(cap, reserve, answer_limit)` from OpenAI request parameters."""
        avail = self.rt.size - prompt_len
        if avail < 3:
            raise ValueError(
                f'Prompt length ({prompt_len}) leaves only {avail} tokens in context ({self.rt.size}); need >= 3'
            )
        req_max = p['max_tokens']
        if not is_chat:
            # Raw /v1/completions: no forced thinking tags.
            cap = min(avail, max(3, req_max))
            return cap, 0, min(req_max, cap)
        if not p['enable_thinking']:
            # Direct mode: reserve = cap - 2 forces [THINK], [/THINK] at positions 0, 1.
            cap = min(avail, max(3, req_max + 2))
            return cap, cap - 2, min(req_max, cap - 2)
        if p['reasoning_reserve'] is not None:
            cap = min(avail, max(3, req_max))
            resv = max(0, min(p['reasoning_reserve'], cap - 2))
            return cap, resv, cap
        if p['reasoning_budget'] is not None:
            cap = min(avail, max(3, req_max))
            rb = max(0, p['reasoning_budget'])
            resv = max(1, min(cap - 2, cap - 2 - rb))
            return cap, resv, cap
        cap = min(avail, max(3, req_max))
        return cap, 0, cap

    def _stochastic_stream(
        self,
        prompt_arr: np.ndarray,
        ready_pos: int,
        cap: int,
        reserve: int,
        bare_code: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int | None,
    ):
        """Token-by-token stochastic sampler using Blood's GPU step/prefill + exact bare-code FSA."""
        rng = np.random.default_rng(seed)
        suffix = np.ascontiguousarray(prompt_arr[ready_pos:], dtype='uint32')
        if self.rt.gpu:
            self.rt.call('gpu_prefill', ready_pos, suffix, self.rt.size)
        else:
            raise ValueError('temperature > 0 sampling requires GPU backend')
        pos_base = ready_pos + int(suffix.size)
        thinking = False
        started = False
        bt_run = 0
        tilde_run = 0
        prev_tok = 0xffffffff
        info = np.zeros(8, 'uint64')
        info[4] = int(suffix.size)

        for i in range(cap):
            if i > 0:
                self.rt.call('gpu_step', pos_base + i - 1, int(prev_tok), self.rt.size)
                info[4] += 1
            f = _blood_forced(i, cap, reserve, thinking)
            intervened = 0
            if f == 0xffffffff:
                self.rt.call('gpu_logits')
                logits = self.rt.export_logits()
                bm = 0
                if bare_code and not thinking:
                    bm = int(self.rt.call(
                        'fence_mask',
                        1 if started else 0, bt_run, tilde_run,
                        1 if (i == 0 and reserve == 0) else 0,
                    ))
                tok, intervened = _sample_from_logits(
                    logits, temperature=temperature, top_p=top_p, top_k=top_k,
                    rng=rng, vocab_meta=self.rt.vocab_meta, ban_mask=bm,
                )
                info[5] += 1
                info[7] += intervened
            else:
                tok = f
                info[3] += 1

            if tok == 0xffffffff:
                info[6] = 3
                yield (tok, False, 3, 0, info.copy())
                return
            info[0] = i + 1
            if tok == TOK_EOS:
                info[2] = 1
                sc = 3 if thinking else 1
                info[6] = sc
                yield (tok, False, sc, intervened, info.copy())
                return
            if i == 0 and tok == TOK_THINK:
                thinking = True
                is_think = True
            elif thinking and tok == TOK_THINK_END:
                thinking = False
                is_think = True
            elif tok < 1000:
                info[6] = 3
                yield (tok, False, 3, intervened, info.copy())
                return
            else:
                is_think = thinking
                if bare_code and not thinking:
                    started, bt_run, tilde_run = _fence_next(
                        started, bt_run, tilde_run, int(self.rt.vocab_meta[tok]),
                    )
            if thinking or tok == TOK_THINK_END:
                info[1] = i + 1
            prev_tok = tok
            if i + 1 >= cap:
                info[6] = 2
                yield (tok, is_think, 2, intervened, info.copy())
                return
            yield (tok, is_think, 0, intervened, info.copy())

    def generate(
        self,
        prompt_tokens: list[int],
        boundaries: list[int],
        params: dict,
        *,
        is_chat: bool,
        on_delta=None,
        check_cancelled=None,
    ) -> dict:
        """Run one full generation (streaming via `on_delta` if provided) under the engine lock."""
        prompt_arr = ids(prompt_tokens)
        plen = int(prompt_arr.size)
        cap, reserve, answer_limit = self._compute_budget(plen, params, is_chat=is_chat)
        bare_code = params['bare_code']
        if bare_code and self.rt.vocab_meta is None:
            raise ValueError('bare_code requires vocab_meta')

        t_req0 = time.perf_counter()
        with self.lock:
            self.requests_total += 1
            if self.backend_label == 'fixture':
                # Prime deterministic fixture logits so HTTP tests exercise real fence suppression,
                # reasoning_content splitting, and stop-sequence filtering.
                t_bt3 = self.codec.encode_text('```')[0]
                code_toks = self.codec.encode_text('def f(): return 1')
                t_thk = self.codec.encode_text('plan')[0]
                if is_chat and params['enable_thinking']:
                    prim = [t_thk, t_thk, TOK_THINK_END, t_bt3] + code_toks[1:] + [TOK_EOS]
                    alt = [t_thk, t_thk, TOK_THINK_END] + code_toks + [TOK_EOS]
                else:
                    prim = [t_bt3] + code_toks[1:] + [TOK_EOS]
                    alt = code_toks + [TOK_EOS]
                p_arr = ids(prim)
                f_arr = ids(alt)
                self.rt.lib.ink_script_pair(c.c_void_p(p_arr.ctypes.data), c.c_void_p(f_arr.ctypes.data), c.c_uint(len(prim)))
            prep = self.cache.prepare_prompt(
                self.rt, prompt_arr, boundaries=boundaries, enable_cache=params['prefix_cache'],
            )
            ready_pos = prep['ready_pos']
            reused = prep['reused']
            snap_ms = prep['snapshot_ms']

            t_stream0 = time.perf_counter()
            if self.rt.gpu:
                self.rt.mtp_stats_reset()
            if params['temperature'] > 0.0:
                gen = self._stochastic_stream(
                    prompt_arr, ready_pos, cap, reserve, bare_code,
                    params['temperature'], params['top_p'], params['top_k'], params['seed'],
                )
            else:
                gen = self.rt.stream_decode(
                    prompt_arr, cap, reserve,
                    snapshot=prep['matched_snap'],
                    bare_code=bare_code,
                    state_ready_pos=ready_pos if self.rt.gpu else None,
                )

            reason_dec = IncrementalTokenDecoder(self.codec)
            ans_dec = IncrementalTokenDecoder(self.codec)
            stop_flt = StopSequenceFilter(params['stops'])

            content_parts: list[str] = []
            reason_parts: list[str] = []
            all_toks: list[int] = []
            reason_tok_count = 0
            answer_tok_count = 0
            interventions = 0
            finish_reason = 'length'
            stop_code = 2
            last_info = np.zeros(8, 'uint64')
            first_token_s: float | None = None
            cancelled = False

            for tok, is_think, sc, interv, info in gen:
                last_info = info
                interventions += interv
                if first_token_s is None:
                    first_token_s = time.perf_counter() - t_req0
                if tok != 0xffffffff:
                    all_toks.append(tok)
                if tok == TOK_EOS:
                    stop_code = sc
                    finish_reason = 'stop' if sc == 1 else 'length'
                    break
                if tok == TOK_THINK or tok == TOK_THINK_END:
                    reason_tok_count += 1
                    if sc != 0:
                        stop_code = sc
                        finish_reason = 'length'
                        break
                    continue
                if tok < 1000 or tok == 0xffffffff:
                    stop_code = sc if sc != 0 else 3
                    finish_reason = 'stop' if sc == 1 else 'length'
                    break

                if is_think:
                    reason_tok_count += 1
                    piece = reason_dec.push(tok)
                    if piece:
                        reason_parts.append(piece)
                        if on_delta is not None:
                            on_delta('reasoning', piece)
                else:
                    answer_tok_count += 1
                    piece = ans_dec.push(tok)
                    if piece:
                        emitted = stop_flt.push(piece)
                        if emitted:
                            content_parts.append(emitted)
                            if on_delta is not None:
                                on_delta('content', emitted)
                        if stop_flt.stopped:
                            finish_reason = 'stop'
                            stop_code = 1
                            break
                    if answer_tok_count >= answer_limit:
                        finish_reason = 'length'
                        stop_code = 2
                        break

                if check_cancelled is not None and check_cancelled():
                    cancelled = True
                    finish_reason = 'stop'
                    break
                if sc != 0:
                    stop_code = sc
                    finish_reason = 'stop' if sc == 1 else 'length'
                    break

            # Flush incremental UTF-8 and stop-filter tail buffers.
            rem_r = reason_dec.flush()
            if rem_r:
                reason_parts.append(rem_r)
                if on_delta is not None:
                    on_delta('reasoning', rem_r)
            rem_a = ans_dec.flush()
            if rem_a and not stop_flt.stopped:
                emitted = stop_flt.push(rem_a)
                if emitted:
                    content_parts.append(emitted)
                    if on_delta is not None:
                        on_delta('content', emitted)
            tail = stop_flt.flush()
            if tail:
                content_parts.append(tail)
                if on_delta is not None:
                    on_delta('content', tail)

            t_done = time.perf_counter()
            total_s = t_done - t_req0
            # Separate prefill time (prep prefill + suffix prefill inside stream_start) from decode time.
            # Note: first_token_s includes snapshot restore + full prefill + token 0 lm_head.
            ttft_s = first_token_s if first_token_s is not None else total_s
            decode_s = max(1e-6, total_s - ttft_s) if len(all_toks) > 1 else max(1e-6, t_done - t_stream0)
            prefill_toks = plen - reused
            # Effective prefill time excludes snapshot restore
            prefill_s = max(1e-6, ttft_s - snap_ms / 1000.0) if prefill_toks > 0 else 0.0
            decode_toks = max(0, len(all_toks) - 1) if len(all_toks) > 1 else len(all_toks)

            # Optional multi-turn post-EOS turn snapshot for natural/budgeted chat turns.
            if (
                self.rt.gpu
                and params['prefix_cache']
                and is_chat
                and params['enable_thinking']
                and not cancelled
                and not stop_flt.stopped
                and stop_code == 1
                and len(all_toks) > 0
                and all_toks[-1] == TOK_EOS
                and plen + len(all_toks) < self.rt.size
            ):
                full_seq = np.concatenate((prompt_arr, ids(all_toks)))
                if full_seq.size >= self.cache.min_tokens:
                    est = self.cache._estimate_snap_bytes(self.rt, int(full_seq.size))
                    if est <= self.cache.max_bytes:
                        try:
                            # Advance GPU state over final EOS token so next turn hits 100% of Turn 1!
                            eos_pos = plen + len(all_toks) - 1
                            self.rt.call('gpu_step', eos_pos, TOK_EOS, self.rt.size)
                            snap = self.rt.snapshot_current(full_seq)
                            self.cache.put_snapshot(full_seq, snap)
                        except Exception:
                            pass

            return dict(
                content=''.join(content_parts),
                reasoning=''.join(reason_parts),
                finish_reason=finish_reason,
                matched_stop=stop_flt.matched_stop,
                prompt_tokens=plen,
                cached_tokens=reused,
                completion_tokens=len(all_toks),
                reasoning_tokens=reason_tok_count,
                answer_tokens=answer_tok_count,
                token_ids=all_toks if params['return_token_ids'] else None,
                blood=dict(
                    bare_code=bare_code,
                    interventions=int(interventions),
                    reserve=reserve,
                    cap=cap,
                    cache_hit=bool(prep['cache_hit']),
                    reused_tokens=reused,
                    prefill_tokens=prefill_toks,
                    snapshot_ms=round(snap_ms, 3),
                    ttft_ms=round(ttft_s * 1000.0, 3),
                    total_ms=round(total_s * 1000.0, 3),
                    prefill_tok_s=round(prefill_toks / prefill_s, 1) if prefill_toks > 0 and prefill_s > 0 else 0.0,
                    decode_tok_s=round(decode_toks / decode_s, 1) if decode_toks > 0 else 0.0,
                    forward_calls=int(last_info[4]),
                    projections=int(last_info[5]),
                    forced=int(last_info[3]),
                    dsa_active=(plen + len(all_toks)) > 2048,
                    dense_fp8=bool(self.rt.dense_fp8),
                    mtp=self.rt.mtp_stats() if (self.rt.gpu and self.rt.mtp_depth > 0) else None,
                    stop_code=stop_code,
                ),
            )


def _make_handler(engine: BloodServerEngine, api_key: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            # Compact stderr logging without crashing on UDS client_address.
            sys.stderr.write(f'[blood-server] {fmt % args}\n')
            sys.stderr.flush()

        def setup(self):
            super().setup()
            try:
                if self.connection.family in (socket.AF_INET, socket.AF_INET6):
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get('Authorization', '')
            if hdr == f'Bearer {api_key}':
                return True
            self._send_json(401, {'error': {'message': 'Invalid API key', 'type': 'authentication_error'}})
            return False

        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload, separators=(',', ':')).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_json(self) -> dict:
            cl = self.headers.get('Content-Length')
            if not cl:
                return {}
            n = int(cl)
            if n > 64 * 1024 * 1024:
                raise ValueError('Request body too large')
            raw = self.rfile.read(n)
            if not raw:
                return {}
            data = json.loads(raw.decode('utf-8'))
            if not isinstance(data, dict):
                raise ValueError('JSON body must be an object')
            return data

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/health':
                self._send_json(200, engine.health())
                return
            if not self._check_auth():
                return
            if path == '/v1/models':
                self._send_json(200, {
                    'object': 'list',
                    'data': [{
                        'id': engine.model_name,
                        'object': 'model',
                        'created': engine.started_at,
                        'owned_by': 'blood-nemochonk',
                        'context_window': engine.rt.size,
                        'dsa_topk': 2048,
                    }],
                })
                return
            if path == '/v1/cache/stats':
                with engine.lock:
                    st = engine.cache.stats()
                self._send_json(200, st)
                return
            self._send_json(404, {'error': {'message': f'Unknown path: {path}', 'type': 'not_found'}})

        def do_POST(self):
            if not self._check_auth():
                return
            path = self.path.split('?', 1)[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {'error': {'message': f'Invalid JSON: {exc}', 'type': 'invalid_request_error'}})
                return

            if path == '/v1/cache/clear':
                with engine.lock:
                    freed = engine.cache.clear()
                    st = engine.cache.stats()
                self._send_json(200, {'cleared': freed, 'cache': st})
                return

            if path == '/v1/tokenize':
                try:
                    if 'messages' in body:
                        p = engine.resolve_params(body, is_chat=True)
                        toks, bounds = engine.codec.format_chat(
                            body['messages'],
                            reasoning_effort=p['reasoning_effort'],
                            enable_thinking=p['enable_thinking'],
                        )
                        self._send_json(200, {'tokens': toks, 'count': len(toks), 'boundaries': bounds})
                    elif 'prompt' in body:
                        toks = engine.codec.encode_text(str(body['prompt']))
                        self._send_json(200, {'tokens': toks, 'count': len(toks)})
                    else:
                        raise ValueError('Expected messages or prompt')
                except Exception as exc:
                    self._send_json(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
                return

            if path == '/v1/chat/completions':
                self._handle_completions(body, is_chat=True)
                return

            if path == '/v1/completions':
                self._handle_completions(body, is_chat=False)
                return

            self._send_json(404, {'error': {'message': f'Unknown path: {path}', 'type': 'not_found'}})

        def _handle_completions(self, body: dict, *, is_chat: bool):
            try:
                params = engine.resolve_params(body, is_chat=is_chat)
                if is_chat:
                    messages = body.get('messages')
                    if not isinstance(messages, list) or not messages:
                        raise ValueError('messages must be a non-empty list')
                    prompt_tokens, boundaries = engine.codec.format_chat(
                        messages,
                        reasoning_effort=params['reasoning_effort'],
                        enable_thinking=params['enable_thinking'],
                    )
                else:
                    raw_prompt = body.get('prompt')
                    if isinstance(raw_prompt, list) and all(isinstance(x, int) for x in raw_prompt):
                        prompt_tokens = [int(x) for x in raw_prompt]
                    elif isinstance(raw_prompt, str):
                        prompt_tokens = [1] + engine.codec.encode_text(raw_prompt)
                    else:
                        raise ValueError('prompt must be a string or list of token IDs')
                    boundaries = []
                # Pre-validate context length before committing HTTP 200 streaming headers.
                engine._compute_budget(len(prompt_tokens), params, is_chat=is_chat)
            except Exception as exc:
                self._send_json(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
                return

            req_id = f'chatcmpl-{uuid.uuid4().hex[:24]}' if is_chat else f'cmpl-{uuid.uuid4().hex[:24]}'
            created = int(time.time())
            model_id = str(body.get('model') or engine.model_name)

            if not params['stream']:
                try:
                    res = engine.generate(prompt_tokens, boundaries, params, is_chat=is_chat)
                except Exception as exc:
                    self._send_json(500, {'error': {'message': str(exc), 'type': 'server_error'}})
                    return
                usage = {
                    'prompt_tokens': res['prompt_tokens'],
                    'completion_tokens': res['completion_tokens'],
                    'total_tokens': res['prompt_tokens'] + res['completion_tokens'],
                    'prompt_tokens_details': {'cached_tokens': res['cached_tokens']},
                    'completion_tokens_details': {'reasoning_tokens': res['reasoning_tokens']},
                }
                if is_chat:
                    msg = {'role': 'assistant', 'content': res['content']}
                    if res['reasoning']:
                        msg['reasoning_content'] = res['reasoning']
                    resp = {
                        'id': req_id,
                        'object': 'chat.completion',
                        'created': created,
                        'model': model_id,
                        'choices': [{
                            'index': 0,
                            'message': msg,
                            'finish_reason': res['finish_reason'],
                        }],
                        'usage': usage,
                        'blood': res['blood'],
                    }
                else:
                    resp = {
                        'id': req_id,
                        'object': 'text_completion',
                        'created': created,
                        'model': model_id,
                        'choices': [{
                            'index': 0,
                            'text': res['content'],
                            'finish_reason': res['finish_reason'],
                        }],
                        'usage': usage,
                        'blood': res['blood'],
                    }
                if res['token_ids'] is not None:
                    resp['blood']['token_ids'] = res['token_ids']
                self._send_json(200, resp)
                return

            # Streaming SSE (chunked transfer encoding for HTTP/1.1 compatibility)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.close_connection = True

            disconnected = False

            def write_sse(payload: str):
                nonlocal disconnected
                if disconnected:
                    return
                try:
                    self.wfile.write(f'data: {payload}\n\n'.encode('utf-8'))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected = True

            # Initial role chunk for chat completions
            if is_chat:
                write_sse(json.dumps({
                    'id': req_id,
                    'object': 'chat.completion.chunk',
                    'created': created,
                    'model': model_id,
                    'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}],
                }, separators=(',', ':')))

            def on_delta(kind: str, text: str):
                if is_chat:
                    delta = {'reasoning_content': text} if kind == 'reasoning' else {'content': text}
                    chunk = {
                        'id': req_id,
                        'object': 'chat.completion.chunk',
                        'created': created,
                        'model': model_id,
                        'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}],
                    }
                else:
                    chunk = {
                        'id': req_id,
                        'object': 'text_completion',
                        'created': created,
                        'model': model_id,
                        'choices': [{'index': 0, 'text': text, 'finish_reason': None}],
                    }
                write_sse(json.dumps(chunk, separators=(',', ':')))

            try:
                res = engine.generate(
                    prompt_tokens, boundaries, params,
                    is_chat=is_chat,
                    on_delta=on_delta,
                    check_cancelled=lambda: disconnected,
                )
            except Exception as exc:
                write_sse(json.dumps({'error': {'message': str(exc), 'type': 'server_error'}}))
                write_sse('[DONE]')
                return

            if not disconnected:
                final_chunk = {
                    'id': req_id,
                    'object': 'chat.completion.chunk' if is_chat else 'text_completion',
                    'created': created,
                    'model': model_id,
                    'choices': [{
                        'index': 0,
                        **({'delta': {}} if is_chat else {'text': ''}),
                        'finish_reason': res['finish_reason'],
                    }],
                    'blood': res['blood'],
                }
                if res['token_ids'] is not None:
                    final_chunk['blood']['token_ids'] = res['token_ids']
                if params['include_usage']:
                    final_chunk['usage'] = {
                        'prompt_tokens': res['prompt_tokens'],
                        'completion_tokens': res['completion_tokens'],
                        'total_tokens': res['prompt_tokens'] + res['completion_tokens'],
                        'prompt_tokens_details': {'cached_tokens': res['cached_tokens']},
                        'completion_tokens_details': {'reasoning_tokens': res['reasoning_tokens']},
                    }
                write_sse(json.dumps(final_chunk, separators=(',', ':')))
                write_sse('[DONE]')

    return Handler


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class BloodThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description='Blood NemoChonk OpenAI-compatible local server')
    ap.add_argument('model', nargs='?', default=None, help='Path to native safetensors checkpoint directory')
    ap.add_argument('--tekken', type=Path, default=None, help='Path to pinned Tekken v15 tekken.json')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--unix-socket', type=Path, default=None)
    ap.add_argument('--model-name', default='blood-nemochonk-95b')
    ap.add_argument('--context', type=int, default=16384)
    ap.add_argument('--headroom-gib', type=float, default=8.0)
    ap.add_argument('--prefix-cache-mib', type=float, default=2048.0)
    ap.add_argument('--cache-stride', type=int, default=512)
    ap.add_argument('--cache-min-tokens', type=int, default=64)
    ap.add_argument('--default-bare-code', action='store_true')
    ap.add_argument('--default-reasoning-effort', default='high')
    ap.add_argument('--api-key', default=None)
    ap.add_argument('--dense-fp8', action='store_true', help='Quantize dense BF16 linear weights to per-row FP8 E4M3 on GPU upload (stock safetensors untouched on disk)')
    ap.add_argument('--mtp', action='store_true', help='Enable native NemoChonk Multi-Token Prediction (MTP) speculative decoding')
    ap.add_argument('--mtp-depth', type=int, default=3, help='MTP speculative draft depth (1..4, default 3 when --mtp is set)')
    ap.add_argument('--mtp-draft-vocab', type=int, default=65536, help='Compact FP8 ASCII+control shortlist size for MTP draft LM head (0 = full 262K vocab)')
    add_memory_options(ap)
    ap.add_argument('--cpu', action='store_true', help='Run CPU Blood backend (ink.so)')
    ap.add_argument('--fixture', action='store_true', help='Run CPU procedural fixture backend (for tests)')
    ap.add_argument('--synthetic-gpu', action='store_true', help='Run synthetic 40-block GPU backend (for tests)')
    ap.add_argument('--synthetic-vocab', type=int, default=4096)
    ap.add_argument('--no-warmup', action='store_true')
    args = ap.parse_args()

    tekken_path = args.tekken
    if tekken_path is None:
        if args.model is not None and (Path(args.model) / 'tekken.json').is_file():
            tekken_path = Path(args.model) / 'tekken.json'
        else:
            raise SystemExit('error: --tekken is required when model directory has no tekken.json')

    t0 = time.perf_counter()
    codec = TekkenCodec(tekken_path)
    # Reserve both the safety headroom floor and the configured VRAM prefix-cache budget
    # so ink_gpu_upload's adaptive prefill_cap never starves the LRU prefix cache.
    headroom_bytes = int(args.headroom_gib * 2**30) + (int(args.prefix_cache_mib * 2**20) if args.prefix_cache_mib > 0 else 0)

    mtp_depth = args.mtp_depth if args.mtp else 0
    memory = MemoryPolicy.from_args(args)
    memory.validate(not (args.fixture or args.cpu),mtp_depth)
    if args.fixture:
        if args.dense_fp8 or mtp_depth > 0:
            raise SystemExit('error: --dense-fp8 / --mtp require GPU backend')
        rt = Runtime(None, size=args.context, fixture=True, gpu=False, tekken=tekken_path)
        backend_label = 'fixture'
    elif args.synthetic_gpu:
        rt = _make_synthetic_gpu_runtime(args.context, headroom_bytes, tekken_path, vocab=args.synthetic_vocab, dense_fp8=args.dense_fp8, mtp_depth=mtp_depth, memory=memory)
        backend_label = 'gpu-synthetic'
    else:
        if not args.model:
            raise SystemExit('error: model directory path is required (unless --fixture or --synthetic-gpu)')
        if args.cpu and (args.dense_fp8 or mtp_depth > 0):
            raise SystemExit('error: --dense-fp8 / --mtp require GPU backend')
        rt = Runtime(args.model, size=args.context, fixture=False, gpu=not args.cpu,
                     headroom_bytes=headroom_bytes, tekken=tekken_path, dense_fp8=args.dense_fp8,
                     mtp_depth=mtp_depth, draft_vocab=args.mtp_draft_vocab, memory=memory)
        backend_label = 'cpu' if args.cpu else 'gpu'

    load_s = time.perf_counter() - t0
    cache = PrefixCache(
        max_bytes=int(args.prefix_cache_mib * 2**20),
        stride=args.cache_stride,
        min_tokens=args.cache_min_tokens,
    )
    eff = None if args.default_reasoning_effort.lower() in ('none', 'off', '') else args.default_reasoning_effort
    engine = BloodServerEngine(
        rt, codec, cache,
        model_name=args.model_name,
        backend_label=backend_label,
        default_bare_code=args.default_bare_code,
        default_reasoning_effort=eff,
        load_seconds=load_s,
    )

    if not args.no_warmup:
        warm_s = engine.warmup()
        sys.stderr.write(f'[blood-server] loaded ({backend_label}, dense_fp8={args.dense_fp8}, mtp_depth={mtp_depth}, draft_vocab={rt.draft_vocab if mtp_depth else 0}) in {load_s:.2f}s, warmed up in {warm_s:.2f}s\n')
    else:
        sys.stderr.write(f'[blood-server] loaded ({backend_label}, dense_fp8={args.dense_fp8}, mtp_depth={mtp_depth}, draft_vocab={rt.draft_vocab if mtp_depth else 0}) in {load_s:.2f}s\n')
    sys.stderr.flush()

    handler_cls = _make_handler(engine, api_key=args.api_key)
    sock_path = args.unix_socket
    if sock_path is not None:
        if sock_path.exists():
            sock_path.unlink()
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        srv = ThreadingUnixHTTPServer(str(sock_path), handler_cls)
        os.chmod(sock_path, 0o600)
        listen_desc = f'unix://{sock_path}'
    else:
        srv = BloodThreadingHTTPServer((args.host, args.port), handler_cls)
        listen_desc = f'http://{args.host}:{args.port}'

    stop_event = threading.Event()

    def _on_signal(signum, _frame):
        if not stop_event.is_set():
            stop_event.set()
            threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    sys.stderr.write(
        f'[blood-server] listening on {listen_desc} model={args.model_name} '
        f'context={args.context} prefix_cache_mib={args.prefix_cache_mib:.0f}\n'
    )
    sys.stderr.flush()
    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        srv.server_close()
        if sock_path is not None and sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass
        with engine.lock:
            cache.clear()
            rt.close()
        sys.stderr.write('[blood-server] shutdown complete, device resources freed.\n')
        sys.stderr.flush()


if __name__ == '__main__':
    main()
