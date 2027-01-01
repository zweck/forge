"""Synthetic GPU integration. No real weights, network, or external services."""
from pathlib import Path
import json,sys,hashlib,ctypes as c,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from server import _make_synthetic_gpu_runtime
from memory_options import MemoryPolicy
from runtime import ids

tekken=Path(sys.argv[1])
prompt=[1,3,1124,1031,4]
def run(cache,layers,bits,depth,context=128,tuned=False):
    policy=MemoryPolicy(cache, layers, bits, expert_io=4 if tuned else 0,
                        rank_prefill=tuned, host_cache_mib=48 if tuned else 0,
                        host_embeddings=tuned, duplex=tuned)
    with _make_synthetic_gpu_runtime(context, 200<<20, tekken, vocab=4096,
                                     dense_fp8=True,mtp_depth=depth,memory=policy) as rt:
        lib=rt.lib
        assert lib.ink_gpu_set_offload(0,0)==0
        assert lib.ink_gpu_set_kv_bits(16)==0
        if policy.mapped: assert lib.ink_gpu_set_graphs(1)==0
        def once(snap=None):
            tok=[int(r[0]) for r in rt.stream_decode(prompt,8,6,snapshot=snap)]
            state=rt.export_state()
            assert len(tok)>2 and np.isfinite(state).all()
            return tok,hashlib.sha256(state).hexdigest(),rt.export_hidden().copy()
        a=once()
        b=once()
        assert a[:2]==b[:2] and np.array_equal(a[2],b[2])
        snap=rt.snapshot(prompt[:3])
        snapshot_state=snap.state
        assert lib.ink_gpu_state_clear()==1
        assert lib.ink_gpu_snapshot_restore(snap.snap_id)==1
        assert np.array_equal(snapshot_state,rt.export_state())
        d=once(snap)
        f=once(snap)
        assert d[:2]==f[:2] and np.array_equal(d[2],f[2])
        used=snap.vram_bytes
        snap.free()
        stats=rt.gpu_stats()
        assert stats['snapshots_bytes']==0
        if cache:
            ex=stats['experts']
            assert 0<ex['capacity_bytes']<=cache*2**20 and ex['misses']>0
            assert ex['upload_bytes']==ex['misses']*3342336
            assert ex['evictions']>0 or ex['hits']>0
        if layers: assert stats['experts']['cpu_pairs']>0
        assert stats['graphs']==(not policy.mapped)
        print(json.dumps(dict(cache=cache,cpu=layers,bits=bits,depth=depth,snapshot=used,tokens=a[0],
                              state_sha256=a[1],cached_sha256=d[1],gpu=stats,mtp=rt.mtp_stats())),flush=True)
        return a[:2],d[:2],stats['state_bytes'],used

if __name__=='__main__':
    cases=[(31,0,16,0),(159,0,4,3),(32,29,4,0),(-1,0,8,0),(32,28,4,0),(0,0,7,0)]
    for cache,layers,bits,depth in cases:
        try: MemoryPolicy(cache,layers,bits).validate(True,depth)
        except ValueError: continue
        raise AssertionError('accepted bad policy')
    for bad in [MemoryPolicy(32,expert_io=9), MemoryPolicy(32,host_cache_mib=6),
                MemoryPolicy(host_embeddings=True), MemoryPolicy(rank_prefill=True),
                MemoryPolicy(32,duplex=True,host_cache_mib=16),MemoryPolicy(45,duplex=True)]:
        try: bad.validate(True,0)
        except ValueError: continue
        raise AssertionError(f'accepted invalid memory policy {bad}')
    ref=run(0,0,16,0)
    # Equal prefill chunk widths ensure a fair resident versus offloaded comparison.
    cached=run(160,0,16,0)
    assert cached==ref
    assert run(173,0,16,0,tuned=True)==ref
    mix=run(160,1,16,0)
    assert mix==run(0,1,16,0)
    mref=run(0,0,16,3)
    assert mref==run(160,0,16,3)
    assert mref==run(173,0,16,3,tuned=True)
    for bits in [8,4]:
        quant=run(0,0,bits,3)
        assert quant==run(160,0,bits,3)
        assert quant[2]<mref[2] and quant[3]<mref[3]
        assert quant[0][1]!=mref[0][1]
    print('PASS')
