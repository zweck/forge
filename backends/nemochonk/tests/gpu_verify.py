"""Comprehensive local GPU verification: kernels, LUT, routing, isolated blocks, and full 40-block parity vs CPU Blood."""
from pathlib import Path
import ctypes as c, json, sys, time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from checkpoint import ROOT, TAIL, DIM, load_library, layout
from runtime import digest, ids

def bf_u16(a):
    high = np.asarray(a, 'f').view('uint32')
    return ((high + 32767 + ((high >> 16) & 1)) >> 16).astype('uint16')

def bf(v):
    return (bf_u16(v).astype('uint32') << 16).view('f')

def fp_f32(u):
    return (np.asarray(u, 'uint16').astype('uint32') << 16).view('f')

def ptr(a): return c.c_void_p(a.ctypes.data)

def metrics(a, b):
    a, b = np.asarray(a, 'd').ravel(), np.asarray(b, 'd').ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    rel = float(np.linalg.norm(a - b) / (nb if nb > 0 else 1.0))
    cos = float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 1.0
    return dict(rel_l2=rel, cosine=cos, max_abs=float(np.max(np.abs(a - b))))

def main():
    full_vocab = '--full-vocab' in sys.argv
    vocab = 262144 if full_vocab else 4096
    headroom = 256 * 2**20
    report = dict(full_vocab=full_vocab, vocab=vocab)

    cpu_lib = load_library(ROOT / 'build/ink.so', gpu=False)
    gpu_lib = load_library(ROOT / 'build/gpu.so', gpu=True)
    cpu_lib.ink_mv.argtypes = [c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
    cpu_lib.ink_mv.restype = c.c_uint64
    cpu_lib.ink_route.argtypes = [c.c_void_p, c.c_size_t] * 4
    cpu_lib.ink_route.restype = c.c_uint64
    cpu_lib.ink_attention.restype = c.c_uint64
    gpu_lib.ink_gpu_mv.argtypes = [c.c_uint64] * 4
    gpu_lib.ink_gpu_mv.restype = c.c_uint64
    gpu_lib.ink_gpu_route_step.argtypes = [c.c_uint64]
    gpu_lib.ink_gpu_route_step.restype = c.c_uint64
    gpu_lib.ink_gpu_conv_norm.restype = c.c_uint64
    gpu_lib.ink_gpu_attention_step.restype = c.c_uint64
    gpu_lib.ink_gpu_moe_experts.restype = c.c_uint64
    gpu_lib.ink_gpu_sync.restype = c.c_uint64

    # 1. Exact bit-for-bit verification of all 4,096 MXFP4 (scale, nibble) entries.
    dev_lut = np.zeros(4096, 'uint16')
    assert gpu_lib.ink_gpu_test_mxfp4_lut(ptr(dev_lut), 4096) == 1
    mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], 'f')
    with np.errstate(over='ignore'):
        cpu_lut = np.zeros(4096, 'uint16')
        for e in range(256):
            for j in range(16):
                val = np.float32(np.nan) if e == 255 else np.ldexp(np.float32(mag[j & 7] * (1.0 if j < 8 else -1.0)), e - 127)
                cpu_lut[e * 16 + j] = bf_u16(val)
    for idx in range(4096):
        if idx // 16 == 255:
            assert np.isnan(fp_f32(dev_lut[idx])) and np.isnan(fp_f32(cpu_lut[idx]))
        else:
            assert dev_lut[idx] == cpu_lut[idx], f'LUT mismatch at e={idx//16}, j={idx&15}'
    report['mxfp4_lut_exact_4096'] = True

    # 1b. Exact bit-for-bit verification of all 256 FP8 E4M3FN entries.
    fp8_lut = np.zeros(256, 'f')
    assert gpu_lib.ink_gpu_test_fp8_lut(ptr(fp8_lut), 256) == 1
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xf
        mant = b & 0x7
        if exp == 0xf and mant == 0x7:
            assert np.isnan(fp8_lut[b]), f'FP8 NaN mismatch at b={b}'
        else:
            if exp == 0:
                ref = sign * (mant / 8.0) * (2.0 ** -6)
            else:
                ref = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            assert float(fp8_lut[b]) == ref, f'FP8 LUT mismatch at b={b}: got {fp8_lut[b]} expected {ref}'
    report['fp8_lut_exact_256'] = True

    # 2. BF16 and MXFP4 GEMV parity against double-precision NumPy and CPU ink_mv.
    rng = np.random.default_rng(7711)
    cpu_lib.ink_reset()
    gpu_lib.ink_gpu_reset()
    mv_cases = [(512, 3072, 0), (4096, 768, 2), (768, 4096, 2), (128, 96, 2), (256, 3072, 0)]
    mv_refs = []
    mv_report = {}
    for slot, (m, n, kind) in enumerate(mv_cases):
        if kind == 0:
            w = bf_u16(rng.normal(size=(m, n)) * 0.05)
            scale = None
            w_f64 = fp_f32(w).astype('d')
        else:
            w = rng.integers(0, 256, (m, n // 2), dtype='uint8')
            scale = rng.integers(116, 124, (m, n // 32), dtype='uint8')
            codes = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
            w_f64 = codes[np.stack([w % 16, w // 16], axis=2).reshape(m, n)] * np.exp2(np.repeat(scale.astype('d') - 127, 32, 1))
        mv_refs.append((w, scale, w_f64))
        assert cpu_lib.ink_bind(slot, ptr(w), None if scale is None else ptr(scale), m, n, kind) == 1
        assert gpu_lib.ink_gpu_bind(slot, ptr(w), None if scale is None else ptr(scale), m, n, kind) == 1

    route_cases = []
    for i in range(128):
        z, bias = rng.normal(size=(2, 512)).astype('f')
        bias *= 0.05
        if i == 0:
            z.fill(0.0); bias.fill(0.0)
        if i == 1:
            bias[-1] = 10.0
        route_cases.append((z, bias))
        assert gpu_lib.ink_gpu_bind(100 + i, ptr(bias), None, 1, 512, 1) == 1

    assert gpu_lib.ink_gpu_upload(32, headroom) == 1
    for slot, ((m, n, kind), (_, _, w_f64)) in enumerate(zip(mv_cases, mv_refs)):
        x = rng.normal(size=n).astype('f')
        y_cpu = np.empty(m, 'f')
        y_gpu = np.empty(m, 'f')
        assert cpu_lib.ink_mv(slot, ptr(x), n, ptr(y_cpu), m) == 1
        assert gpu_lib.ink_gpu_buf_write(12, ptr(x), n) == 1
        assert gpu_lib.ink_gpu_mv(slot, 12, 8, 0) == 1
        assert gpu_lib.ink_gpu_sync() == 1
        assert gpu_lib.ink_gpu_buf_read(8, ptr(y_gpu), m) == 1
        gold = w_f64 @ fp_f32(bf_u16(x)).astype('d')
        err_gold = float(np.max(np.abs(y_gpu - gold)))
        err_cpu = float(np.max(np.abs(y_gpu - y_cpu)))
        assert err_gold < 2e-5 and err_cpu < 2e-5, (slot, m, n, kind, err_gold, err_cpu)
        mv_report[f'{kind}_{m}x{n}'] = dict(max_abs_gold=err_gold, max_abs_cpu=err_cpu)
    report['gemv'] = mv_report

    # 3. Router top-10 parity (128 cases including all-zero ties and extreme bias).
    max_mass_err = 0.0
    for i, (z, bias) in enumerate(route_cases):
        cpu_ids = np.zeros(10, 'uint32')
        cpu_mass = np.zeros(10, 'f')
        gpu_ids = np.zeros(10, 'uint32')
        gpu_mass = np.zeros(10, 'f')
        assert cpu_lib.ink_route(ptr(z), 512, ptr(bias), 512, ptr(cpu_ids), 10, ptr(cpu_mass), 10) == 1
        assert gpu_lib.ink_gpu_buf_write(13, ptr(z), 512) == 1
        assert gpu_lib.ink_gpu_route_step(100 + i) == 1
        assert gpu_lib.ink_gpu_test_route_read(ptr(gpu_ids), ptr(gpu_mass)) == 1
        np.testing.assert_array_equal(gpu_ids, cpu_ids)
        err = float(np.max(np.abs(gpu_mass - cpu_mass)))
        assert err < 2e-6, (i, err)
        max_mass_err = max(max_mass_err, err)
    report['route_128'] = dict(ids_exact=True, max_abs_mass=max_mass_err)
    gpu_lib.ink_gpu_free()

    # 3b. On-upload FP8 E4M3FN GEMV parity (1-row/warp + 2-row/warp + K=768 tail).
    gpu_lib.ink_gpu_reset()
    assert gpu_lib.ink_gpu_set_dense_fp8(1) == 1
    fp8_cases = [(512, 3072), (3072, 3072), (4096, 768), (768, 3072)]
    fp8_refs = []
    for slot, (m, n) in enumerate(fp8_cases):
        w = bf_u16(rng.normal(size=(m, n)) * 0.05)
        fp8_refs.append((w, fp_f32(w).astype('d')))
        assert gpu_lib.ink_gpu_bind(slot, ptr(w), None, m, n, 0) == 1
    assert gpu_lib.ink_gpu_upload(32, headroom) == 1
    assert gpu_lib.ink_gpu_dense_fp8_enabled() == 1
    fp8_mv_report = {}
    for slot, ((m, n), (_, w_f64)) in enumerate(zip(fp8_cases, fp8_refs)):
        x = rng.normal(size=n).astype('f')
        y_gpu = np.empty(m, 'f')
        assert gpu_lib.ink_gpu_buf_write(12, ptr(x), n) == 1
        assert gpu_lib.ink_gpu_mv(slot, 12, 8, 0) == 1
        assert gpu_lib.ink_gpu_sync() == 1
        assert gpu_lib.ink_gpu_buf_read(8, ptr(y_gpu), m) == 1
        gold = w_f64 @ fp_f32(bf_u16(x)).astype('d')
        m_fp8 = metrics(y_gpu, gold)
        assert m_fp8['rel_l2'] < 0.04 and m_fp8['cosine'] > 0.999, (slot, m, n, m_fp8)
        fp8_mv_report[f'fp8_{m}x{n}'] = dict(rel_l2=round(m_fp8['rel_l2'], 6), cosine=round(m_fp8['cosine'], 6))
    report['fp8_gemv'] = fp8_mv_report
    gpu_lib.ink_gpu_free()

    # 4. Full 40-block GPU-Blood vs CPU-Blood parity + isolated block kernel checks.
    cpu_lib.ink_reset()
    gpu_lib.ink_gpu_reset()
    rng2 = np.random.default_rng(2026)
    storage = {}
    bound = 0
    for slot, name, m, n, kind in layout():
        actual_m = vocab if slot in (TAIL, TAIL + 3) else m
        key = (actual_m, n, kind, slot if slot >= TAIL else (slot % 2048 if slot % 2048 < 32 else ('expert', slot % 2, (slot - 32) // 2 % 8)))
        if key not in storage:
            scale = None
            if kind == 2:
                w = rng2.integers(0, 256, (actual_m, n // 2), dtype='uint8')
                scale = rng2.integers(118, 122, (actual_m, n // 32), dtype='uint8')
            elif kind == 1:
                w = np.zeros(n, dtype='f')
                w[:10] = 5.0 + np.linspace(0.5, 0.0, 10, dtype='f')
            else:
                if slot == TAIL:
                    w = bf_u16(rng2.normal(scale=0.25, size=(actual_m, n)))
                elif slot == TAIL + 3:
                    w = bf_u16(rng2.normal(scale=0.02, size=(actual_m, n)))
                elif actual_m == 1:
                    if n in (3, 24):
                        w = bf_u16(rng2.normal(scale=0.2, size=(1, n)))
                    elif '_conv1d' in name:
                        w = bf_u16(rng2.normal(scale=0.25, size=(1, n)))
                    elif name.endswith('.bias'):
                        w = bf_u16(rng2.normal(scale=0.05, size=(1, n)))
                    else:
                        w = bf_u16(1.0 + rng2.normal(scale=0.05, size=(1, n)))
                else:
                    w = bf_u16(rng2.normal(scale=1.0 / np.sqrt(n) * 0.3, size=(actual_m, n)))
            storage[key] = (w, scale)
        w, scale = storage[key]
        assert cpu_lib.ink_bind(slot, ptr(w), None if scale is None else ptr(scale), actual_m, n, kind) == 1
        assert gpu_lib.ink_gpu_bind(slot, ptr(w), None if scale is None else ptr(scale), actual_m, n, kind) == 1
        bound += 1

    ctx = 32
    assert gpu_lib.ink_gpu_upload(ctx, headroom) == 1
    stats_raw = np.zeros(9, 'uint64')
    assert gpu_lib.ink_gpu_stats(ptr(stats_raw), 9) == 1

    # Isolated attention, conv_norm, and MoE expert checks against CPU/exact math.
    assert gpu_lib.ink_gpu_state_clear() == 1
    kv_cpu = np.zeros(ctx * 512, 'f')
    attn_max = 0.0
    for pos in range(5):
        q = bf(rng2.normal(size=4096).astype('f'))
        k = bf(rng2.normal(size=256).astype('f'))
        v = bf(rng2.normal(size=256).astype('f'))
        if pos == 3:
            q = bf(q * np.float32(200.0))
        y_cpu = np.zeros(4096, 'f'); y_gpu = np.zeros(4096, 'f')
        assert cpu_lib.ink_attention(ptr(kv_cpu), c.c_size_t(kv_cpu.size), c.c_uint64(pos), ptr(q), c.c_size_t(4096), ptr(k), c.c_size_t(256), ptr(v), c.c_size_t(256), ptr(y_cpu), c.c_size_t(4096)) == 1
        assert gpu_lib.ink_gpu_buf_write(5, ptr(q), 4096) == 1
        assert gpu_lib.ink_gpu_buf_write(6, ptr(k), 256) == 1
        assert gpu_lib.ink_gpu_buf_write(7, ptr(v), 256) == 1
        assert gpu_lib.ink_gpu_attention_step(c.c_uint64(0), c.c_uint64(pos)) == 1
        assert gpu_lib.ink_gpu_sync() == 1
        assert gpu_lib.ink_gpu_buf_read(8, ptr(y_gpu), 4096) == 1
        attn_max = max(attn_max, float(np.max(np.abs(y_gpu - y_cpu))))
    assert attn_max < 2e-5, attn_max

    assert gpu_lib.ink_gpu_state_clear() == 1
    hist_ref = np.zeros((3, 3072), 'f')
    w_conv = fp_f32(storage[(1, 4 * 3072, 0, 8)][0]).reshape(3072, 4)
    conv_max = 0.0
    for _ in range(4):
        xq = rng2.normal(size=3072).astype('f')
        assert gpu_lib.ink_gpu_buf_write(5, ptr(xq), 3072) == 1
        assert gpu_lib.ink_gpu_conv_norm(c.c_uint64(0), c.c_uint64(0), c.c_uint64(8), c.c_uint64(5), c.c_uint64(3072), c.c_uint64(1)) == 1
        assert gpu_lib.ink_gpu_sync() == 1
        yq = np.empty(3072, 'f')
        assert gpu_lib.ink_gpu_buf_read(5, ptr(yq), 3072) == 1
        now = bf(xq)
        z = hist_ref[0] * w_conv[:, 0] + hist_ref[1] * w_conv[:, 1] + hist_ref[2] * w_conv[:, 2] + now * w_conv[:, 3]
        hist_ref[0], hist_ref[1], hist_ref[2] = hist_ref[1].copy(), hist_ref[2].copy(), now
        val = bf(z / (1.0 + np.exp(-z))).reshape(24, 128)
        val = val * (1.0 / np.sqrt(np.float32(128.0))) / np.sqrt(1e-6 + (val * val).sum(axis=1, keepdims=True))
        conv_max = max(conv_max, float(np.max(np.abs(yq - val.ravel()))))
    assert conv_max < 1e-4, conv_max

    base = 5 * 2048
    rz = rng2.normal(size=512).astype('f')
    low = rng2.normal(size=768).astype('f')
    assert gpu_lib.ink_gpu_buf_write(13, ptr(rz), 512) == 1
    assert gpu_lib.ink_gpu_route_step(c.c_uint64(base + 26)) == 1
    eids = np.zeros(10, 'uint32'); emass = np.zeros(10, 'f')
    assert gpu_lib.ink_gpu_test_route_read(ptr(eids), ptr(emass)) == 1
    assert gpu_lib.ink_gpu_buf_write(14, ptr(low), 768) == 1
    assert gpu_lib.ink_gpu_moe_experts(c.c_uint64(base), c.c_uint64(base + 28)) == 1
    assert gpu_lib.ink_gpu_sync() == 1
    g_acc = np.empty(768, 'f')
    assert gpu_lib.ink_gpu_buf_read(15, ptr(g_acc), 768) == 1
    acc_ref = np.zeros(768, 'f')
    for e in range(10):
        eid = int(eids[e])
        h = np.empty(4096, 'f'); tmp = np.empty(768, 'f')
        assert cpu_lib.ink_mv(base + 32 + 2 * eid, ptr(low), 768, ptr(h), 4096) == 1
        hb = bf(h)
        act = np.where(hb > 0, bf(16.0 * np.tanh(hb / 16.0)), np.float32(0.0))
        h2 = bf(act * act)
        assert cpu_lib.ink_mv(base + 33 + 2 * eid, ptr(h2), 4096, ptr(tmp), 768) == 1
        acc_ref += emass[e] * bf(tmp)
    nw_moe = fp_f32(storage[(1, 768, 0, 28)][0]).ravel()
    inv_m = np.float32(1.0 / np.sqrt(np.float32(np.sum(acc_ref * acc_ref)) / np.float32(768.0) + np.float32(1e-5)))
    acc_ref = bf(acc_ref * inv_m * nw_moe)
    moe_max = float(np.max(np.abs(g_acc - acc_ref)))
    assert moe_max < 1e-5, moe_max
    report['isolated_kernels'] = dict(attention_max_abs=attn_max, conv_norm_max_abs=conv_max, moe_experts_max_abs=moe_max)

    # Full 40-block parity over 5 tokens
    nstate = 32 * 247296 + 8 * ctx * 512
    cpu_state = np.zeros(nstate, 'f'); cpu_hidden = np.zeros(DIM, 'f'); cpu_logits = np.zeros(vocab, 'f')
    cpu_lib.ink_step.restype = c.c_uint64
    gpu_lib.ink_gpu_step.restype = c.c_uint64
    gpu_lib.ink_gpu_prefill.restype = c.c_uint64
    gpu_lib.ink_gpu_logits.restype = c.c_uint64
    gpu_lib.ink_gpu_decode.restype = c.c_uint64
    gpu_lib.ink_reuse.restype = c.c_uint64

    tokens = [1, 3, 1024, 4, 1500]
    assert gpu_lib.ink_gpu_state_clear() == 1
    for pos, tok in enumerate(tokens):
        assert cpu_lib.ink_step(ptr(cpu_state), c.c_size_t(nstate), c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx), ptr(cpu_hidden), c.c_size_t(DIM)) == 1
        assert cpu_lib.blood_last_trap_code() == 0
        assert gpu_lib.ink_gpu_step(c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx)) == 1
        assert gpu_lib.blood_last_trap_code() == 0

    gpu_state = np.empty(nstate, 'f'); gpu_hidden = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(gpu_state), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(gpu_hidden), DIM) == 1

    # Batched prefill (cuBLASLt Tensor Core GEMM + register GDP3 + grouped MXFP4 MoE):
    # 1) Must match single-token CUDA-graphed step closely in L2/cosine and exact argmax.
    # 2) Must be 100% BIT-IDENTICAL across arbitrary split boundaries (prefix reuse!).
    assert gpu_lib.ink_gpu_state_clear() == 1
    tok_arr = ids(tokens)
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(tok_arr), c.c_size_t(len(tok_arr)), c.c_uint64(ctx)) == 1
    gpu_state_pf = np.empty(nstate, 'f'); gpu_hidden_pf = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(gpu_state_pf), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(gpu_hidden_pf), DIM) == 1
    m_pf_state = metrics(gpu_state_pf, gpu_state)
    m_pf_hid = metrics(gpu_hidden_pf, gpu_hidden)
    assert np.isfinite(gpu_state_pf).all() and np.isfinite(gpu_hidden_pf).all()
    assert m_pf_state['rel_l2'] < 0.02 and m_pf_state['cosine'] > 0.9995, m_pf_state
    assert m_pf_hid['rel_l2'] < 0.02 and m_pf_hid['cosine'] > 0.9995, m_pf_hid

    # Split-boundary bit-identical check: prefill(5) === prefill(3)+prefill(2) === prefill(4)+prefill(1)
    for split in (1, 2, 3, 4):
        assert gpu_lib.ink_gpu_state_clear() == 1
        part_a = np.ascontiguousarray(tok_arr[:split])
        part_b = np.ascontiguousarray(tok_arr[split:])
        assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(part_a), c.c_size_t(len(part_a)), c.c_uint64(ctx)) == 1
        assert gpu_lib.ink_gpu_prefill(c.c_uint64(split), ptr(part_b), c.c_size_t(len(part_b)), c.c_uint64(ctx)) == 1
        st_sp = np.empty(nstate, 'f'); hid_sp = np.empty(DIM, 'f')
        assert gpu_lib.ink_gpu_state_export(ptr(st_sp), nstate) == 1
        assert gpu_lib.ink_gpu_hidden_export(ptr(hid_sp), DIM) == 1
        assert digest(st_sp) == digest(gpu_state_pf) and digest(hid_sp) == digest(gpu_hidden_pf), f'split={split}'

    # CUDA Graph vs Eager bit-identical check on single-token step
    assert gpu_lib.ink_gpu_set_graphs(0) == 1
    assert gpu_lib.ink_gpu_state_clear() == 1
    for pos, tok in enumerate(tokens):
        assert gpu_lib.ink_gpu_step(c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx)) == 1
    gpu_state_eager = np.empty(nstate, 'f'); gpu_hidden_eager = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(gpu_state_eager), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(gpu_hidden_eager), DIM) == 1
    assert digest(gpu_state_eager) == digest(gpu_state) and digest(gpu_hidden_eager) == digest(gpu_hidden)
    assert gpu_lib.ink_gpu_set_graphs(1) == 1

    # Restore gpu_hidden for logits check against CPU
    assert gpu_lib.ink_gpu_state_clear() == 1
    for pos, tok in enumerate(tokens):
        assert gpu_lib.ink_gpu_step(c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx)) == 1

    assert cpu_lib.ink_mv(TAIL + 3, ptr(cpu_hidden), DIM, ptr(cpu_logits), vocab) == 1
    assert gpu_lib.ink_gpu_logits() == 1
    gpu_logits_full = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_logits_export(ptr(gpu_logits_full), 262144) == 1
    gpu_logits = gpu_logits_full[:vocab]

    # Also check logits from batched prefill match GPU step & CPU closely
    assert gpu_lib.ink_gpu_state_clear() == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(tok_arr), c.c_size_t(len(tok_arr)), c.c_uint64(ctx)) == 1
    assert gpu_lib.ink_gpu_logits() == 1
    gpu_logits_pf_full = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_logits_export(ptr(gpu_logits_pf_full), 262144) == 1
    gpu_logits_pf = gpu_logits_pf_full[:vocab]
    m_pf_log = metrics(gpu_logits_pf, gpu_logits)
    assert np.isfinite(gpu_logits_pf).all() and m_pf_log['rel_l2'] < 0.02 and m_pf_log['cosine'] > 0.9995, m_pf_log

    rec_n = 32 * 247296
    m_state = metrics(gpu_state, cpu_state)
    m_rec = metrics(gpu_state[:rec_n], cpu_state[:rec_n])
    m_kv = metrics(gpu_state[rec_n:], cpu_state[rec_n:])
    m_hid = metrics(gpu_hidden, cpu_hidden)
    m_log = metrics(gpu_logits, cpu_logits)
    assert np.isfinite(gpu_state).all() and np.isfinite(gpu_hidden).all() and np.isfinite(gpu_logits).all()
    for m in (m_state, m_rec, m_kv, m_hid, m_log):
        assert m['rel_l2'] < 0.02 and m['cosine'] > 0.9995, m
    if full_vocab:
        assert int(np.argmax(gpu_logits)) in set(np.argsort(cpu_logits)[-5:])
        assert int(np.argmax(gpu_logits_pf)) in set(np.argsort(cpu_logits)[-5:])
    else:
        assert int(np.argmax(gpu_logits)) == int(np.argmax(cpu_logits))
        assert int(np.argmax(gpu_logits_pf)) == int(np.argmax(cpu_logits))

    # 5. GPU decode + GPU snapshot bit-identical prefix reuse + mismatch rejection.
    assert gpu_lib.ink_gpu_state_clear() == 1
    prefix = ids([1, 3, 1024])
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(prefix), c.c_size_t(len(prefix)), c.c_uint64(ctx)) == 1
    sid = int(gpu_lib.ink_gpu_snapshot_create())
    assert sid > 0
    snap_before = np.empty(nstate, 'f')
    assert gpu_lib.ink_gpu_snapshot_export(sid, ptr(snap_before), nstate) == 1
    snap_hash = digest(snap_before)

    prompt = ids([1, 3, 1024, 4, 1500])
    cap = 6; reserve = cap - 2
    assert gpu_lib.ink_gpu_state_clear() == 1
    out_cold = np.zeros(cap, 'uint32'); info_cold = np.zeros(7, 'uint64')
    assert gpu_lib.ink_gpu_decode(c.c_uint64(0), ptr(prompt), c.c_size_t(len(prompt)), c.c_uint64(ctx), c.c_uint64(reserve), ptr(out_cold), c.c_size_t(cap), ptr(info_cold), c.c_size_t(7)) == 1
    st_cold = np.empty(nstate, 'f'); lg_cold = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_cold), nstate) == 1
    assert gpu_lib.ink_gpu_logits_export(ptr(lg_cold), 262144) == 1

    reused = int(gpu_lib.ink_reuse(ptr(prefix), c.c_size_t(len(prefix)), ptr(prompt), c.c_size_t(len(prompt))))
    assert reused == 3
    t_r0 = time.perf_counter_ns()
    assert gpu_lib.ink_gpu_snapshot_restore(sid) == 1
    restore_us = (time.perf_counter_ns() - t_r0) / 1000.0
    out_hot = np.zeros(cap, 'uint32'); info_hot = np.zeros(7, 'uint64')
    suffix = np.ascontiguousarray(prompt[reused:])
    assert gpu_lib.ink_gpu_decode(c.c_uint64(reused), ptr(suffix), c.c_size_t(len(suffix)), c.c_uint64(ctx), c.c_uint64(reserve), ptr(out_hot), c.c_size_t(cap), ptr(info_hot), c.c_size_t(7)) == 1
    st_hot = np.empty(nstate, 'f'); lg_hot = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_hot), nstate) == 1
    assert gpu_lib.ink_gpu_logits_export(ptr(lg_hot), 262144) == 1

    assert np.array_equal(out_hot, out_cold)
    assert digest(st_hot) == digest(st_cold)
    assert digest(lg_hot[:vocab]) == digest(lg_cold[:vocab])
    assert int(info_cold[4]) - int(info_hot[4]) == 3 and int(info_hot[3]) == 2

    # 6. CUDA Graph vs Eager decode bit-identical parity check!
    assert gpu_lib.ink_gpu_set_graphs(0) == 1
    assert gpu_lib.ink_gpu_state_clear() == 1
    out_eager = np.zeros(cap, 'uint32'); info_eager = np.zeros(7, 'uint64')
    assert gpu_lib.ink_gpu_decode(c.c_uint64(0), ptr(prompt), c.c_size_t(len(prompt)), c.c_uint64(ctx), c.c_uint64(reserve), ptr(out_eager), c.c_size_t(cap), ptr(info_eager), c.c_size_t(7)) == 1
    st_eager = np.empty(nstate, 'f'); lg_eager = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_eager), nstate) == 1
    assert gpu_lib.ink_gpu_logits_export(ptr(lg_eager), 262144) == 1
    assert np.array_equal(out_eager, out_cold) and np.array_equal(info_eager, info_cold)
    assert digest(st_eager) == digest(st_cold) and digest(lg_eager[:vocab]) == digest(lg_cold[:vocab])
    assert gpu_lib.ink_gpu_set_graphs(1) == 1

    # 7. Longer batched prefill (T=20 > 16, multiple tokens/expert in grouped MoE) split-invariance check!
    long_toks = ids([1, 3, 1024, 4, 1500, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039])
    assert gpu_lib.ink_gpu_state_clear() == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(long_toks), c.c_size_t(len(long_toks)), c.c_uint64(ctx)) == 1
    st_l1 = np.empty(nstate, 'f'); hid_l1 = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_l1), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(hid_l1), DIM) == 1
    assert gpu_lib.ink_gpu_state_clear() == 1
    pa = np.ascontiguousarray(long_toks[:13]); pb = np.ascontiguousarray(long_toks[13:])
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(pa), c.c_size_t(len(pa)), c.c_uint64(ctx)) == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(13), ptr(pb), c.c_size_t(len(pb)), c.c_uint64(ctx)) == 1
    st_l2 = np.empty(nstate, 'f'); hid_l2 = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_l2), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(hid_l2), DIM) == 1
    assert digest(st_l1) == digest(st_l2) and digest(hid_l1) == digest(hid_l2)

    # 8. Multi-tile WMMA MoE check (T=32 repeated tokens -> hot experts span multiple 16-token tiles).
    hot_toks = ids([1024] * 32)
    assert gpu_lib.ink_gpu_state_clear() == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(hot_toks), c.c_size_t(32), c.c_uint64(ctx)) == 1
    st_h1 = np.empty(nstate, 'f'); hid_h1 = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_h1), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(hid_h1), DIM) == 1
    assert gpu_lib.ink_gpu_state_clear() == 1
    ha = np.ascontiguousarray(hot_toks[:19]); hb = np.ascontiguousarray(hot_toks[19:])
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(ha), c.c_size_t(19), c.c_uint64(ctx)) == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(19), ptr(hb), c.c_size_t(13), c.c_uint64(ctx)) == 1
    st_h2 = np.empty(nstate, 'f'); hid_h2 = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(st_h2), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(hid_h2), DIM) == 1
    assert digest(st_h1) == digest(st_h2) and digest(hid_h1) == digest(hid_h2)
    snap_after = np.empty(nstate, 'f')
    assert gpu_lib.ink_gpu_snapshot_export(sid, ptr(snap_after), nstate) == 1
    assert digest(snap_after) == snap_hash
    bad_prompt = ids([1, 4, 1024, 4, 1500])
    assert int(gpu_lib.ink_reuse(ptr(prefix), c.c_size_t(len(prefix)), ptr(bad_prompt), c.c_size_t(len(bad_prompt)))) == 0

    assert gpu_lib.ink_gpu_snapshot_free(sid) == 1
    gpu_lib.ink_gpu_free()

    # 9. Full 40-block on-upload FP8 dense-weights verification (split invariance, CUDA Graph parity, VRAM savings).
    gpu_lib.ink_gpu_reset()
    assert gpu_lib.ink_gpu_set_dense_fp8(1) == 1
    for slot, name, m, n, kind in layout():
        actual_m = vocab if slot in (TAIL, TAIL + 3) else m
        key = (actual_m, n, kind, slot if slot >= TAIL else (slot % 2048 if slot % 2048 < 32 else ('expert', slot % 2, (slot - 32) // 2 % 8)))
        w, scale = storage[key]
        assert gpu_lib.ink_gpu_bind(slot, ptr(w), None if scale is None else ptr(scale), actual_m, n, kind) == 1
    assert gpu_lib.ink_gpu_upload(ctx, headroom) == 1
    assert gpu_lib.ink_gpu_dense_fp8_enabled() == 1
    fp8_stats = np.zeros(9, 'uint64')
    assert gpu_lib.ink_gpu_stats(ptr(fp8_stats), 9) == 1
    assert int(fp8_stats[0]) < int(stats_raw[0]), (int(fp8_stats[0]), int(stats_raw[0]))

    assert gpu_lib.ink_gpu_state_clear() == 1
    for pos, tok in enumerate(tokens):
        assert gpu_lib.ink_gpu_step(c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx)) == 1
    fp8_st = np.empty(nstate, 'f'); fp8_hid = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(fp8_st), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(fp8_hid), DIM) == 1
    assert gpu_lib.ink_gpu_logits() == 1
    fp8_lg_full = np.empty(262144, 'f')
    assert gpu_lib.ink_gpu_logits_export(ptr(fp8_lg_full), 262144) == 1
    fp8_lg = fp8_lg_full[:vocab]
    assert np.isfinite(fp8_st).all() and np.isfinite(fp8_hid).all() and np.isfinite(fp8_lg).all()
    m_fp8_vs_bf16_st = metrics(fp8_st, gpu_state)
    m_fp8_vs_bf16_hid = metrics(fp8_hid, gpu_hidden)
    m_fp8_vs_bf16_lg = metrics(fp8_lg, gpu_logits)
    assert m_fp8_vs_bf16_st['cosine'] > 0.98 and m_fp8_vs_bf16_hid['cosine'] > 0.98 and m_fp8_vs_bf16_lg['cosine'] > 0.98, (
        m_fp8_vs_bf16_st, m_fp8_vs_bf16_hid, m_fp8_vs_bf16_lg
    )

    # FP8 CUDA Graph vs Eager bit-identical check
    assert gpu_lib.ink_gpu_set_graphs(0) == 1
    assert gpu_lib.ink_gpu_state_clear() == 1
    for pos, tok in enumerate(tokens):
        assert gpu_lib.ink_gpu_step(c.c_uint64(pos), c.c_uint64(tok), c.c_uint64(ctx)) == 1
    fp8_st_eg = np.empty(nstate, 'f'); fp8_hid_eg = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(fp8_st_eg), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(fp8_hid_eg), DIM) == 1
    assert digest(fp8_st_eg) == digest(fp8_st) and digest(fp8_hid_eg) == digest(fp8_hid)
    assert gpu_lib.ink_gpu_set_graphs(1) == 1

    # FP8 batched prefill vs step parity + 100% bit-identical split invariance!
    assert gpu_lib.ink_gpu_state_clear() == 1
    assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(tok_arr), c.c_size_t(len(tok_arr)), c.c_uint64(ctx)) == 1
    fp8_st_pf = np.empty(nstate, 'f'); fp8_hid_pf = np.empty(DIM, 'f')
    assert gpu_lib.ink_gpu_state_export(ptr(fp8_st_pf), nstate) == 1
    assert gpu_lib.ink_gpu_hidden_export(ptr(fp8_hid_pf), DIM) == 1
    m_fp8_pf_st = metrics(fp8_st_pf, fp8_st)
    m_fp8_pf_hid = metrics(fp8_hid_pf, fp8_hid)
    assert m_fp8_pf_st['rel_l2'] < 0.02 and m_fp8_pf_st['cosine'] > 0.9995, m_fp8_pf_st
    assert m_fp8_pf_hid['rel_l2'] < 0.02 and m_fp8_pf_hid['cosine'] > 0.9995, m_fp8_pf_hid
    for split in (1, 2, 3, 4):
        assert gpu_lib.ink_gpu_state_clear() == 1
        pa = np.ascontiguousarray(tok_arr[:split]); pb = np.ascontiguousarray(tok_arr[split:])
        assert gpu_lib.ink_gpu_prefill(c.c_uint64(0), ptr(pa), c.c_size_t(len(pa)), c.c_uint64(ctx)) == 1
        assert gpu_lib.ink_gpu_prefill(c.c_uint64(split), ptr(pb), c.c_size_t(len(pb)), c.c_uint64(ctx)) == 1
        st_sp = np.empty(nstate, 'f'); hid_sp = np.empty(DIM, 'f')
        assert gpu_lib.ink_gpu_state_export(ptr(st_sp), nstate) == 1
        assert gpu_lib.ink_gpu_hidden_export(ptr(hid_sp), DIM) == 1
        assert digest(st_sp) == digest(fp8_st_pf) and digest(hid_sp) == digest(fp8_hid_pf), f'fp8 split={split}'
    gpu_lib.ink_gpu_free()

    report['graph_40_block_fp8'] = dict(
        vram_weights_bf16_mib=round(int(stats_raw[0]) / 2**20, 2),
        vram_weights_fp8_mib=round(int(fp8_stats[0]) / 2**20, 2),
        fp8_vs_bf16_state_cosine=round(m_fp8_vs_bf16_st['cosine'], 6),
        fp8_vs_bf16_hidden_cosine=round(m_fp8_vs_bf16_hid['cosine'], 6),
        fp8_vs_bf16_logits_cosine=round(m_fp8_vs_bf16_lg['cosine'], 6),
        fp8_prefill_vs_step_state=m_fp8_pf_st,
        fp8_prefill_vs_step_hidden=m_fp8_pf_hid,
        fp8_split_bit_identical_all_4=True,
        fp8_cuda_graph_vs_eager_bit_identical=True,
    )

    report['graph_40_block'] = dict(
        bound_slots=bound,
        unique_buffers=int(stats_raw[7]),
        vram_weights_mib=round(int(stats_raw[0]) / 2**20, 2),
        vram_state_mib=round(int(stats_raw[1]) / 2**20, 2),
        state=m_state,
        recurrent=m_rec,
        kv=m_kv,
        hidden=m_hid,
        logits=m_log,
        argmax_match=True,
        prefill_vs_step_state=m_pf_state,
        prefill_vs_step_hidden=m_pf_hid,
        prefill_split_bit_identical_all_4=True,
        prefill_long20_split13_7_bit_identical=True,
        prefill_hot32_multitile_bit_identical=True,
        cuda_graph_vs_eager_step_bit_identical=True,
        cuda_graph_vs_eager_decode_bit_identical=True,
        restored_matches_fresh_bit_identical=True,
        snapshot_restore_us=round(restore_us, 1),
        snapshot_unchanged=True,
    )
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
