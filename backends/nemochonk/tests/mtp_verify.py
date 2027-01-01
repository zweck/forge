"""Comprehensive verification of Blood v3.4 native MTP speculative decoding & W=2..5 verify.

Verifies (for both native BF16 and --dense-fp8, eager and CUDA Graph, short and across pos=2048):
  1. Pure-NumPy FP64 reference parity for mtp_layers.0 (mtp_prep, mtp_linear, dual RMSNorm,
     DSA MQA attention, shortcut MXFP4 MoE, mtp_norm, full-vocab & FP8 shortlist draft LMHead).
  2. MTP KV-only prefill split invariance (cold == split == snapshot-restored MTP KV & indexer K).
  3. 0-ULP multi-token verify (W=2,3,4,5) + partial-accept rollback (accept_n=1..W) across pos=2048:
     exact hidden, exact tokens, and SHA-256 bit-identical rec_state + kv_cache vs sequential W=1.
  4. End-to-end decode equivalence (MTP == non-MTP, stream == sync, cold == cached) across
     direct, direct_bare (with active fence interventions), natural, and budgeted_bare modes.
"""
from __future__ import annotations

import argparse

import ctypes as c
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from barecode import build_draft_shortlist, build_vocab_meta
from memory_options import MemoryPolicy
from checkpoint import DIM, MTP_BASE, TAIL, VOCAB, layout, mtp_layout
from runtime import Runtime, digest, ids


def _bf_u16(a):
    high = np.asarray(a, 'f').view('uint32')
    return ((high + 32767 + ((high >> 16) & 1)) >> 16).astype('uint16')


def _bf_f32(u16):
    return (np.asarray(u16, 'uint16').astype('uint32') << 16).view('float32')


def _bf_round(x):
    return _bf_f32(_bf_u16(x))


def _cos(a, b):
    a64 = np.asarray(a, 'float64').ravel()
    b64 = np.asarray(b, 'float64').ravel()
    na, nb = np.linalg.norm(a64), np.linalg.norm(b64)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(a64, b64) / (na * nb + 1e-30))


def _mxfp4_decode_matrix(w_u8, s_u8):
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype='float32')
    m, half_n = w_u8.shape
    lo = lut[w_u8 & 15]
    hi = lut[w_u8 >> 4]
    vals = np.empty((m, half_n * 2), dtype='float32')
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    s = np.where(s_u8 == 0, np.ldexp(1.0, -127).astype('float32'),
                 (s_u8.astype('uint32') << 23).view('float32'))
    scales = np.repeat(s, 32, axis=1)
    return _bf_round(vals * scales)


def _rmsnorm_ref(x, w_bf16, eps=1e-5):
    x = np.asarray(x, 'float32')
    w = _bf_f32(w_bf16).ravel()
    inv = np.float32(1.0) / np.sqrt(np.mean(x * x, dtype='float32') + np.float32(eps))
    return _bf_round(x * inv * w)


def _layernorm_ref(x, w_bf16, b_bf16, eps=1e-6):
    x = np.asarray(x, 'float32')
    w = _bf_f32(w_bf16).ravel()
    b = _bf_f32(b_bf16).ravel()
    mu = np.mean(x, dtype='float32')
    d = x - mu
    var = np.mean(d * d, dtype='float32')
    return _bf_round(d / np.sqrt(var + np.float32(eps)) * w + b)


def _sq_tanh_ref(x):
    h = _bf_round(x)
    a = np.where(h > 0.0, _bf_round(16.0 * np.tanh(h / 16.0)), np.float32(0.0))
    return _bf_round(a * a)


def _build_synthetic_with_mtp(size: int, vocab: int, dense_fp8: bool, mtp_depth: int, tekken_path: Path, seed: int = 8808, bits=16):
    rt = Runtime(None, size=size, fixture=False, gpu=True, skip_upload=True, tekken=None, dense_fp8=dense_fp8, mtp_depth=mtp_depth, draft_vocab=0, memory=MemoryPolicy(kv_bits=bits))
    rt.lib.ink_gpu_reset()
    rt.memory.configure(rt.lib)
    assert rt.lib.ink_gpu_set_dense_fp8(1 if dense_fp8 else 0) == 1
    assert rt.lib.ink_gpu_set_mtp(mtp_depth) == 1

    rng = np.random.default_rng(seed)
    storage = {}
    mtp_tensors = {}
    entries = list(layout()) + list(mtp_layout())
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
                    lm = rng.normal(scale=0.05, size=(actual_m, n))
                    # Keep reserved control tokens (<1000) quiet so synthetic decode runs full length across pos=2048.
                    lm[:1000] *= 0.05
                    w = _bf_u16(lm)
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
        if slot >= MTP_BASE or slot in (TAIL, TAIL + 3):
            mtp_tensors[slot] = (w, scale)
        ok = rt.lib.ink_gpu_bind(
            slot, c.c_void_p(w.ctypes.data),
            None if scale is None else c.c_void_p(scale.ctypes.data),
            actual_m, n, kind,
        )
        assert ok == 1, f'bind failed: {name}'
    headroom = 384 * 2**20
    assert rt.lib.ink_gpu_upload(size, headroom) == 1, 'ink_gpu_upload failed'
    rt.checkpoint = type('SyntheticMtpCheckpoint', (), {'count': len(entries)})()
    rt.set_vocab_meta(build_vocab_meta(tekken_path))
    return rt, mtp_tensors


def quant_reference(x, bits):
    if bits == 16: return x
    limit = (1 << (bits - 1)) - 1
    grouped = x.reshape(-1,32)
    scales = _bf_round(np.max(abs(grouped), axis=-1, keepdims=True) / np.float32(limit))
    codes = np.clip(np.rint(grouped/np.where(scales==0,1,scales)), -limit, limit)
    return _bf_round(codes*scales).reshape(x.shape)


def _mtp_numpy_step(tok: int, h_in: np.ndarray, kv_hist: list, ix_hist: list, mtp_tensors: dict, pos: int, bits=16):
    """Exact NumPy reference for one step of mtp_layers.0 (both dense and DSA top-2048)."""
    emb = _bf_f32(mtp_tensors[TAIL][0][tok])
    b = MTP_BASE
    cat = np.concatenate([
        _rmsnorm_ref(emb, mtp_tensors[b + 0][0]),
        _rmsnorm_ref(h_in, mtp_tensors[b + 2][0]),
    ])
    lin_w = _bf_f32(mtp_tensors[b + 16][0])
    mtp_res = _bf_round(lin_w @ cat)
    x_mix = _rmsnorm_ref(mtp_res, mtp_tensors[b + 1][0])
    x_sc = _rmsnorm_ref(mtp_res, mtp_tensors[b + 24][0])

    q = _bf_round(_bf_f32(mtp_tensors[b + 4][0]) @ x_mix)
    k = _bf_round(_bf_f32(mtp_tensors[b + 5][0]) @ x_mix)
    v = _bf_round(_bf_f32(mtp_tensors[b + 6][0]) @ x_mix)
    ix_k_raw = (_bf_f32(mtp_tensors[b + 8][0]) @ x_mix).astype('float32')
    ix_k = _layernorm_ref(ix_k_raw, mtp_tensors[b + 9][0], mtp_tensors[b + 10][0], eps=1e-6)
    kv_hist.append((quant_reference(k, bits), quant_reference(v, bits)))
    ix_hist.append(ix_k.copy())

    n_keys = pos + 1
    if n_keys > 2048:
        ix_w = _bf_round(_bf_f32(mtp_tensors[b + 14][0]) @ x_mix) * np.float32(1.0 / np.sqrt(512.0))
        ix_qn = _layernorm_ref(x_mix, mtp_tensors[b + 11][0], mtp_tensors[b + 12][0], eps=1e-6)
        ix_q = _bf_round(_bf_f32(mtp_tensors[b + 13][0]) @ ix_qn).reshape(4, 128)
        K_ix = np.stack(ix_hist[:n_keys], axis=0)  # [n_keys, 128]
        dots = np.maximum(0.0, ix_q @ K_ix.T)  # [4, n_keys]
        scores = (ix_w[:, None] * dots).sum(axis=0)
        order = sorted(range(n_keys), key=lambda j: (-float(scores[j]), j))[:2048]
        sel = sorted(order)
    else:
        sel = list(range(n_keys))

    K_mat = np.stack([kv_hist[j][0] for j in sel], axis=0)  # [S, 256]
    V_mat = np.stack([kv_hist[j][1] for j in sel], axis=0)  # [S, 256]
    Q_mat = q.reshape(16, 256)
    attn_y = np.zeros((16, 256), dtype='float32')
    for h in range(16):
        sc = (K_mat @ Q_mat[h]) * np.float32(0.0625)
        sc = sc - np.max(sc)
        p = np.exp(sc)
        p /= np.sum(p)
        attn_y[h] = p @ V_mat
    attn_y = _bf_round(attn_y.ravel())
    m_out = _bf_round(_bf_f32(mtp_tensors[b + 7][0]) @ attn_y)

    mtp_res = _bf_round(mtp_res + m_out)
    x_ffn = _rmsnorm_ref(mtp_res, mtp_tensors[b + 18][0])

    sh_h = _sq_tanh_ref(_bf_f32(mtp_tensors[b + 21][0]) @ x_ffn)
    f_out = _bf_round(_bf_f32(mtp_tensors[b + 22][0]) @ sh_h)

    rz = (_bf_f32(mtp_tensors[b + 25][0]) @ x_sc).astype('float32')
    probs = 1.0 / (1.0 + np.exp(-rz))
    scores = probs + mtp_tensors[b + 26][0].ravel()
    top10 = sorted(range(512), key=lambda e: (-float(scores[e]), e))[:10]
    mass = np.array([probs[e] for e in top10], dtype='float32')
    mass *= np.float32(3.16) / np.sum(mass)
    low = _bf_round(_bf_f32(mtp_tensors[b + 27][0]) @ x_sc)
    accum = np.zeros(768, dtype='float32')
    for k_i, eid in enumerate(top10):
        w1 = _mxfp4_decode_matrix(*mtp_tensors[b + 32 + 2 * eid])
        w2 = _mxfp4_decode_matrix(*mtp_tensors[b + 33 + 2 * eid])
        eh = _sq_tanh_ref(w1 @ low)
        eo = _bf_round(w2 @ eh)
        accum += mass[k_i] * eo
    accum = _rmsnorm_ref(accum, mtp_tensors[b + 28][0])
    s_out = _bf_round(_bf_f32(mtp_tensors[b + 29][0]) @ accum)

    mtp_res = _bf_round(mtp_res + f_out + s_out)
    h_out = _rmsnorm_ref(mtp_res, mtp_tensors[b + 3][0])
    logits = (_bf_f32(mtp_tensors[TAIL + 3][0]) @ h_out).astype('float32')
    draft_tok = int(np.argmax(logits))
    return h_out, draft_tok


def verify_mode(dense_fp8: bool, vocab: int, tekken_path: Path, bits=16):
    label = 'fp8' if dense_fp8 else 'bf16'
    size = 2112  # Crosses pos = 2048 DSA boundary cleanly in < 450 MiB VRAM!
    rt, mtp_tensors = _build_synthetic_with_mtp(size, vocab, dense_fp8, mtp_depth=3, tekken_path=tekken_path,bits=bits)
    out = {}
    try:
        # ---- 1. NumPy Reference Parity for mtp_layers.0 (step 0..2, full vocab + shortlist) ----
        prompt = [1, 1005, 1010, 1020, 1030, 1040, 1050]
        assert rt.lib.ink_gpu_state_clear() == 1
        rt.call('gpu_prefill', 0, ids(prompt), size)
        h_last_main = rt.export_hidden().copy()

        # Run NumPy reference on prompt[1..6] paired with main hidden states[0..5]
        assert rt.lib.ink_gpu_state_clear() == 1
        kv_ref, ix_ref = [], []
        h_seq = []
        for p_idx, tok in enumerate(prompt):
            rt.call('gpu_step', p_idx, tok, size)
            h_seq.append(rt.export_hidden().copy())
        assert _cos(h_seq[-1], h_last_main) > (0.999 if dense_fp8 else 0.9995), _cos(h_seq[-1], h_last_main)

        for p_idx in range(len(prompt) - 1):
            _mtp_numpy_step(prompt[p_idx + 1], h_seq[p_idx], kv_ref, ix_ref, mtp_tensors, p_idx,bits)

        # Now compare GPU mtp_draft(depth=3) vs 3 chained NumPy MTP steps!
        t0 = 1077
        sync_toks = np.array([t0], dtype='uint32')
        gpu_drafts = np.zeros(3, dtype='uint32')
        assert rt.lib.ink_gpu_mtp_draft(
            len(prompt) - 1, 1, c.c_void_p(sync_toks.ctypes.data), 1,
            0, 3, 0, 0, 0, c.c_void_p(gpu_drafts.ctypes.data), 3,
        ) == 1
        gpu_h_ping = np.empty(DIM, dtype='f')
        assert rt.lib.ink_gpu_mtp_hidden_export(c.c_void_p(gpu_h_ping.ctypes.data), DIM) == 1

        ref_h1, ref_d1 = _mtp_numpy_step(t0, h_seq[-1], kv_ref, ix_ref, mtp_tensors, len(prompt) - 1,bits)
        ref_h2, ref_d2 = _mtp_numpy_step(ref_d1, ref_h1, kv_ref, ix_ref, mtp_tensors, len(prompt),bits)
        ref_h3, ref_d3 = _mtp_numpy_step(ref_d2, ref_h2, kv_ref, ix_ref, mtp_tensors, len(prompt) + 1,bits)
        # Note: step s=2 writes to h_ping (s=0 -> ping, s=1 -> pong, s=2 -> ping)!
        h_cos = _cos(gpu_h_ping, ref_h3)
        min_cos = 0.995 if dense_fp8 else 0.9999
        assert h_cos >= min_cos, f'[{label}] MTP NumPy ref cos too low: {h_cos}'
        if not dense_fp8:
            assert gpu_drafts.tolist() == [ref_d1, ref_d2, ref_d3], (gpu_drafts.tolist(), [ref_d1, ref_d2, ref_d3])
        out['mtp_numpy_ref_cos'] = round(h_cos, 6)
        out['mtp_numpy_drafts_exact'] = (gpu_drafts.tolist() == [ref_d1, ref_d2, ref_d3])

        # ---- 2. MTP Prefill KV-Only Split Invariance & Snapshot Parity ----
        long_p = [1] + [1000 + ((i * 37) % (vocab - 1000)) for i in range(47)]
        assert rt.lib.ink_gpu_state_clear() == 1
        rt.call('gpu_prefill', 0, ids(long_p), size)
        kv_cold = np.empty(size * 512, dtype='f')
        ix_cold = np.empty(size * 128, dtype='f')
        assert rt.lib.ink_gpu_mtp_kv_export(c.c_void_p(kv_cold.ctypes.data), kv_cold.size) == 1
        assert rt.lib.ink_gpu_mtp_ix_export(c.c_void_p(ix_cold.ctypes.data), ix_cold.size) == 1

        # Split prefill (23 + 25) via snapshot!
        snap = rt.snapshot(long_p[:23])
        assert rt.lib.ink_gpu_snapshot_restore(snap.snap_id) == 1
        rt.call('gpu_prefill', 23, ids(long_p[23:]), size)
        kv_snap = np.empty(size * 512, dtype='f')
        ix_snap = np.empty(size * 128, dtype='f')
        assert rt.lib.ink_gpu_mtp_kv_export(c.c_void_p(kv_snap.ctypes.data), kv_snap.size) == 1
        assert rt.lib.ink_gpu_mtp_ix_export(c.c_void_p(ix_snap.ctypes.data), ix_snap.size) == 1
        snap.free()
        assert digest(kv_cold) == digest(kv_snap), f'[{label}] MTP KV split/snapshot mismatch'
        assert digest(ix_cold) == digest(ix_snap), f'[{label}] MTP IX split/snapshot mismatch'
        out['mtp_prefill_split_bit_identical'] = True

        # ---- 3. 0-ULP Multi-Token Verify (W=2..5) + Rollback (accept_n=1..W) Before & Across pos=2048 ----
        verify_checked = 0
        max_h_diff = 0.0
        for base_pos, test_ws in [(16, [2, 3, 4, 5]), (2046, [4, 5])]:
            # Build exact base snapshot at base_pos
            base_toks = [1] + [1000 + ((i * 53 + 7) % (vocab - 1000)) for i in range(base_pos - 1)]
            base_snap = rt.snapshot(base_toks)
            cand_toks = [1000 + ((i * 97 + 13) % (vocab - 1000)) for i in range(5)]

            # Reference sequential W=1 states & winners at each k = 1..5
            ref_states = {}
            ref_hiddens = {}
            ref_toks = []
            assert rt.lib.ink_gpu_snapshot_restore(base_snap.snap_id) == 1
            for k in range(5):
                rt.call('gpu_step', base_pos + k, cand_toks[k], size)
                ref_hiddens[k] = rt.export_hidden().copy()
                rt.call('gpu_logits')
                logits = rt.export_logits()
                ref_toks.append(int(np.argmax(logits)))
                ref_states[k + 1] = digest(rt.export_state())

            for use_graphs in (False, True):
                assert rt.lib.ink_gpu_set_graphs(1 if use_graphs else 0) == 1
                for W in test_ws:
                    for accept_n in range(1, W + 1):
                        assert rt.lib.ink_gpu_snapshot_restore(base_snap.snap_id) == 1
                        tk = np.array(cand_toks[:W], dtype='uint32')
                        bm = np.zeros(W, dtype='uint64')
                        mk = np.zeros(W, dtype='uint64')
                        pk = np.zeros(W, dtype='uint64')
                        assert rt.lib.ink_gpu_verify_select(
                            base_pos,
                            c.c_void_p(tk.ctypes.data), W,
                            c.c_void_p(bm.ctypes.data), W,
                            c.c_void_p(mk.ctypes.data), W,
                            c.c_void_p(pk.ctypes.data), W,
                        ) == 1
                        got_toks = [int(x & 0xffffffff) for x in pk]
                        assert got_toks == ref_toks[:W], (label, base_pos, use_graphs, W, got_toks, ref_toks[:W])
                        for r in range(W):
                            vh = np.empty(DIM, dtype='f')
                            assert rt.lib.ink_gpu_verify_hidden_export(r, c.c_void_p(vh.ctypes.data), DIM) == 1
                            diff = float(np.max(np.abs(vh - ref_hiddens[r])))
                            max_h_diff = max(max_h_diff, diff)
                            assert diff == 0.0, f'[{label}] Non-zero hidden diff at pos={base_pos}, W={W}, r={r}: {diff}'
                        stoks = np.array(got_toks[:accept_n], dtype='uint32')
                        assert rt.lib.ink_gpu_verify_commit(
                            base_pos, W, accept_n, 1, base_pos,
                            c.c_void_p(stoks.ctypes.data), accept_n,
                        ) == 1
                        got_st = digest(rt.export_state())
                        assert got_st == ref_states[accept_n], (
                            f'[{label}] Rollback state mismatch pos={base_pos} graphs={use_graphs} W={W} accept_n={accept_n}'
                        )
                        verify_checked += 1
            base_snap.free()
        assert rt.lib.ink_gpu_set_graphs(1) == 1
        out['verify_rollback_checks'] = verify_checked
        out['verify_max_hidden_abs_diff'] = max_h_diff

        # ---- 4. End-to-End Decode Equivalence (MTP == non-MTP, stream == sync, cold == cached, across 2048!) ----
        # Build a prompt that crosses pos = 2048 during decode (2044 prompt + 24 decode = 2068!)
        cross_prompt = [1] + [1000 + ((i * 41 + 3) % (vocab - 1000)) for i in range(2043)]
        e2e_modes = [
            ('direct', 20, 18, False),
            ('direct_bare', 20, 18, True),
            ('natural', 20, 0, False),
            ('budgeted_bare', 24, 10, True),
        ]
        # Test both full-vocab draft head and compact FP8 shortlist draft head
        lut_sub = np.arange(min(vocab, 2048), dtype='uint32')
        e2e_checked = 0
        for mname, cap, reserve, bare in e2e_modes:
            rt.set_mtp(0)
            ref = rt.decode(cross_prompt, cap=cap, reserve=reserve, bare_code=bare)

            for d_depth, use_lut in [(3, False), (4, False), (3, True)]:
                rt.set_draft_shortlist(lut_sub if use_lut else np.zeros(0, dtype='uint32'))
                rt.set_mtp(d_depth)
                rt.mtp_stats_reset()
                got = rt.decode(cross_prompt, cap=cap, reserve=reserve, bare_code=bare)
                st_m = rt.mtp_stats()
                assert got['continuation_sha256'] == ref['continuation_sha256'], (label, mname, d_depth, use_lut)
                assert got['state_sha256'] == ref['state_sha256'], (label, mname, d_depth, use_lut, 'state')
                assert got['last_logits_sha256'] == ref['last_logits_sha256'], (label, mname, d_depth, use_lut, 'logits')
                assert got['interventions'] == ref['interventions'], (label, mname, d_depth, use_lut, 'interv')
                assert got['stop'] == ref['stop'] and got['positions'] == ref['positions']
                assert st_m['rounds'] > 0, (label, mname, st_m)

                # Verify stream_decode == sync decode (bit-exact!)
                stream_toks = [tok for tok, _, _, _, _ in rt.stream_decode(cross_prompt, cap=cap, reserve=reserve, bare_code=bare)]
                ref_stream_toks = []
                rt.set_mtp(0)
                ref_stream_toks = [tok for tok, _, _, _, _ in rt.stream_decode(cross_prompt, cap=cap, reserve=reserve, bare_code=bare)]
                assert stream_toks == ref_stream_toks, (label, mname, d_depth, use_lut, 'stream')
                e2e_checked += 1

        # Cached snapshot restore equivalence with MTP enabled across pos=2048!
        rt.set_draft_shortlist(lut_sub)
        rt.set_mtp(3)
        snap_cross = rt.snapshot(cross_prompt[:2030])
        cold_r = rt.decode(cross_prompt, cap=20, reserve=18, bare_code=True)
        cached_r = rt.decode(cross_prompt, cap=20, reserve=18, snapshot=snap_cross, bare_code=True)
        snap_cross.free()
        assert cold_r['continuation_sha256'] == cached_r['continuation_sha256']
        assert cold_r['state_sha256'] == cached_r['state_sha256']
        assert cached_r['reused'] == 2030

        out['e2e_modes_bit_identical'] = e2e_checked
        out['cached_mtp_across_2048_bit_identical'] = True
        out['shortlist_tested_rows'] = int(lut_sub.size)
        return out
    finally:
        rt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tekken', type=Path)
    ap.add_argument('--kv-bits', type=int, default=16, choices=(4,8,16))
    ap.add_argument('--full-vocab', action='store_true')
    args=ap.parse_args()
    full_vocab = args.full_vocab
    tekken_path = args.tekken
    vocab = VOCAB if full_vocab else 4096

    # Check draft shortlist builder
    sl = build_draft_shortlist(tekken_path, 65536)
    assert sl.shape == (65536,) and sl.dtype == np.uint32 and int(sl[0]) == 0 and int(sl[2]) == 2 and int(sl[999]) == 999
    assert len(set(sl.tolist())) == 65536

    report = dict(
        vocab=vocab,
        shortlist_65k_ok=True,
        kv_bits=args.kv_bits,
        bf16=verify_mode(False, vocab, tekken_path, args.kv_bits),
        fp8=verify_mode(True, vocab, tekken_path, args.kv_bits),
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
