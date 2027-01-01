"""Isolated forced routes, evictions, CPU placement and numerical KV checks."""
from pathlib import Path
import ctypes as c
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from checkpoint import ROOT, load_library
from memory_options import MemoryPolicy
from mtp_verify import _bf_u16, _bf_round, quant_reference

def ptr(x): return c.c_void_p(x.ctypes.data)
lib=load_library(ROOT/'build/gpu.so',gpu=True)
for name,arity in [('ink_gpu_moe_experts',2),('ink_gpu_route_step',1),('ink_gpu_attention_step',2)]:
    f=getattr(lib,name)
    f.argtypes=[c.c_uint64]*arity
    f.restype=c.c_uint64
def bind(slot,data,n,m,kind=0,scale=None):
    assert lib.ink_gpu_bind(slot,ptr(data),None if scale is None else ptr(scale),n,m,kind)==1
def put(buf,x):
    assert x.flags.c_contiguous and x.dtype==np.float32
    assert lib.ink_gpu_buf_write(buf,ptr(x),x.size)==1
def read(buf,n):
    out=np.empty(n,'f')
    assert lib.ink_gpu_sync()==1 and lib.ink_gpu_buf_read(buf,ptr(out),n)==1
    return out
def cache(mib,cpu,host=0,duplex=False,shift=1):
    rng=np.random.default_rng(451)
    lib.ink_gpu_reset()
    policy=MemoryPolicy(mib,cpu,16,host_cache_mib=host,duplex=duplex)
    policy.validate(True,0)
    policy.configure(lib)
    bias=np.zeros(512,'f')
    norm=_bf_u16(np.ones(768,'f'))
    data=[]
    for i in range(24):
        data.append((rng.integers(0,256,1572864,dtype=np.uint8),rng.integers(118,121,98304,dtype=np.uint8)))
    base=5*2048
    bind(base+26,bias,1,512,1)
    bind(base+28,norm,1,768)
    for i in range(1024):
        w,s=data[i%24]
        bind(base+32+i,w,768 if i%2 else 4096,4096 if i%2 else 768,2,s)
    assert lib.ink_gpu_upload(16,256<<20)==1
    low=rng.normal(size=768).astype('f')
    out=[]
    for lo in (0,0,shift,2*shift,shift,0):
        logits=np.full(512,-10,'f')
        logits[lo:lo+10]=np.linspace(2,3,10,dtype='f')
        # New expert has the highest score when the window moves right.
        put(13,logits)
        assert lib.ink_gpu_route_step(base+26)==1
        put(14,low)
        assert lib.ink_gpu_moe_experts(base,base+28)==1
        out.append(read(15,768))
    assert np.array_equal(out[0],out[1]) and np.array_equal(out[0],out[5])
    assert not np.array_equal(out[0],out[2])
    stats=np.zeros(14,'uint64')
    assert lib.ink_gpu_expert_stats(ptr(stats),14)==1
    if mib:
        misses = 10 + 4*shift
        assert stats.tolist()[:7]==[10,33423360,512*3342336,60-misses,misses,4*shift,misses*3342336],stats
    if cpu: assert int(stats[7])==60
    if host:
        assert int(stats[10])==2*shift and int(stats[12])==4*shift,stats
        assert int(stats[8]+stats[9]+stats[10])==int(stats[4]),stats
        assert stats[13] == (2*shift if duplex else 0),stats
        print('Host cache recovered evicted pairs',stats.tolist())
    lib.ink_gpu_free()
    return np.stack(out)

def kv(bits):
    lib.ink_gpu_reset()
    rng=np.random.default_rng(96)
    size=35
    MemoryPolicy(kv_bits=bits).configure(lib)
    assert lib.ink_gpu_upload(size,256<<20)==1
    assert lib.ink_gpu_state_clear()==1
    k_data=[]; v_data=[]
    worst=0
    for i in range(size):
        q=_bf_round(rng.normal(size=(16,256)).astype('f'))
        k=_bf_round(rng.normal(size=256).astype('f'))
        v=_bf_round(rng.normal(size=256).astype('f'))
        k[:32]=0
        if i%3==0: v[5]=-13
        if i%5==0: k[41]=10
        k_data.append(quant_reference(k,bits)); v_data.append(quant_reference(v,bits))
        put(5,q); put(6,k); put(7,v)
        assert lib.ink_gpu_attention_step(0,i)==1
        scores=q@np.array(k_data).T/16
        p=np.exp(scores-np.max(scores,axis=1,keepdims=True))
        ref=(p/np.sum(p,axis=1,keepdims=True))@np.array(v_data)
        y=read(8,4096).reshape(16,256)
        worst=max(worst,float(abs(y-ref).max()))
        assert np.allclose(y,ref,atol=2e-5,rtol=2e-5), (i,worst,y[0,:6],ref[0,:6])
    state=np.empty(7913472+8*size*512,'f')
    assert lib.ink_gpu_state_export(ptr(state),state.size)==1
    saved=state[7913472:].reshape(8,size,512)
    assert np.array_equal(saved[0],np.concatenate((k_data,v_data),axis=1))
    assert (saved[1:]==0).all()
    lib.ink_gpu_free()
    return worst
resident=cache(0,0)
assert np.array_equal(resident,cache(32,0))
assert np.array_equal(resident,cache(32,0,16))
assert np.array_equal(resident,cache(45,0,32,True))
assert np.array_equal(cache(0,0,shift=4),cache(45,0,48,True,shift=4))
cpu=cache(0,1)
cos=float(np.dot(cpu.ravel(),resident.ravel())/np.linalg.norm(cpu)/np.linalg.norm(resident))
assert cos>0.9999,cos
print(json.dumps(dict(cpu_cosine=cos,hits=46,misses=14,evictions=4,exact_gpu=True)),flush=True)
for bits in (16,8,4):
    print(json.dumps(dict(kv_bits=bits,max_attention_abs_diff=kv(bits),stored_KV_vs_numpy='exact')),flush=True)
