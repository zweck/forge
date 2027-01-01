"""Compare resident and staged embeddings on step and speculative-flush sync."""
import ctypes as c
import hashlib
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backends/nemochonk/tools'))
from server import _make_synthetic_gpu_runtime
from memory_options import MemoryPolicy

def ptr(a): return c.c_void_p(a.ctypes.data)

def check(memory):
    size = 128
    tokens = [1, 3589, 2901]
    output = {}
    with _make_synthetic_gpu_runtime(size, 200 << 20, Path(sys.argv[1]), 4096, True, 3, memory) as rt:
        lib=rt.lib
        def record(label,n):
            for name,width in [('kv',512), ('ix',128)]:
                buf=np.empty((size,width),dtype=np.float32)
                assert getattr(lib,'ink_gpu_mtp_'+name+'_export')(ptr(buf),buf.size)==1
                assert np.isfinite(buf[n-2:n]).all() and np.any(buf[n-1]!=0)
                output[label+'-'+name]=hashlib.sha256(buf[n-2:n].tobytes()).hexdigest()
        assert lib.ink_gpu_state_clear()==1
        for pos,tok in enumerate(tokens):
            rt.call('gpu_step',pos,tok,size)
        record('step',2)
        # Both IDs are valid in the vocabulary and far beyond the 128-row stage.
        # A forced commit exercises two prefix writes, independent of draft quality.
        ids=np.array([3123, 4007, 2111],dtype=np.uint32)
        masks=np.zeros(3,dtype=np.uint64)
        picks=np.empty(3,dtype=np.uint64)
        assert lib.ink_gpu_verify_select(3,ptr(ids),3,ptr(masks),3,ptr(masks),3,ptr(picks),3)==1
        sync=np.array([4007,2111,2],dtype=np.uint32)
        assert lib.ink_gpu_verify_commit(3,3,3,1,3,ptr(sync),3)==1
        record('commit',5)
        output['picks']=picks.tolist()
        output['state']=hashlib.sha256(rt.export_state().tobytes()).hexdigest()
    return output

assert __debug__
resident=check(MemoryPolicy())
staged=check(MemoryPolicy(173,0,16,4,True,48,True,True))
print('resident',resident)
print('staged',staged)
assert staged==resident
print("PASS")
