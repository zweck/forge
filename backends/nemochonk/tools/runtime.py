"""Single-model host supporting both CPU and GPU-resident Blood backends."""
import atexit, ctypes as c, hashlib, time, weakref
from dataclasses import dataclass
from memory_options import MemoryPolicy
import numpy as np
from checkpoint import Checkpoint, DIM, VOCAB, ROOT, load_library
from barecode import build_draft_shortlist, build_vocab_meta

def digest(x): return hashlib.sha256(memoryview(x)).hexdigest()
def ids(tokens):
    if any(not isinstance(t,(int,np.integer)) or not 0<=t<VOCAB for t in tokens):
        raise ValueError('invalid Tekken token')
    return np.array(tokens,dtype='uint32',order='C')

@dataclass(frozen=True)
class Snapshot:
    owner: object
    prefix: np.ndarray
    state: np.ndarray

class GpuSnapshot:
    def __init__(self, owner, lib, prefix, snap_id, nstate, vram_bytes=0):
        self.owner = owner
        self._lib = lib
        self.prefix = prefix
        self.snap_id = snap_id
        self._nstate = nstate
        self.vram_bytes = int(vram_bytes)
        self._freed = False
    @property
    def state(self):
        if self._freed: raise RuntimeError('snapshot freed')
        arr = np.empty(self._nstate, 'f')
        if self._lib.ink_gpu_snapshot_export(self.snap_id, c.c_void_p(arr.ctypes.data), self._nstate) != 1:
            raise RuntimeError('ink_gpu_snapshot_export failed')
        arr.setflags(write=False)
        return arr
    def free(self):
        if not self._freed:
            self._lib.ink_gpu_snapshot_free(self.snap_id)
            self._freed = True
    def __del__(self):
        try: self.free()
        except Exception: pass

class Runtime:
    _active = None
    def __init__(self,folder,size=256,fixture=False,gpu=False,headroom_bytes=4*2**30,skip_upload=False,tekken=None,dense_fp8=False,mtp_depth=0,draft_vocab=65536,memory=MemoryPolicy()):
        memory.validate(gpu, mtp_depth)
        self.memory=memory
        if Runtime._active is not None and Runtime._active() is not None:
            raise RuntimeError('only one live model binding per process')
        Runtime._active=weakref.ref(self)
        if not 4<=size<=65536: raise ValueError('size must be 4..65536')
        if gpu and fixture: raise ValueError('fixture mode is CPU-only')
        if dense_fp8 and not gpu: raise ValueError('dense_fp8 requires gpu=True')
        if mtp_depth < 0 or mtp_depth > 4: raise ValueError('mtp_depth must be 0..4')
        if mtp_depth > 0 and not gpu: raise ValueError('mtp_depth requires gpu=True')
        self.size=size
        self.gpu=gpu
        self.dense_fp8=bool(dense_fp8)
        self.mtp_depth=int(mtp_depth)
        self.draft_vocab=int(draft_vocab)
        libname = 'gpu.so' if gpu else ('fixture.so' if fixture else 'ink.so')
        self.lib=load_library(ROOT/'build'/libname, gpu=gpu)
        self.owner=object()
        self.hidden=np.zeros(DIM,'f')
        self.logits=np.zeros(VOCAB,'f')
        self.nstate=32*(24*128*64+3*(3072+9216+4608))+8*size*512
        self._closed=False
        self.vocab_meta=None
        ops = ['gpu_step','gpu_prefill','gpu_decode','gpu_decode_bare','gpu_stream_start','gpu_stream_next','gpu_logits','reuse','argmax_masked','fence_mask'] if gpu else ['step','decode','decode_bare','reuse','logits','argmax_masked','fence_mask']
        for op in ops:
            getattr(self.lib,'ink_'+op).restype=c.c_uint64
        if fixture or skip_upload:
            self.checkpoint = None
        elif gpu:
            self.checkpoint = Checkpoint(folder, self.lib, gpu=True, context_size=size, headroom_bytes=headroom_bytes, dense_fp8=self.dense_fp8, mtp_depth=self.mtp_depth, memory=memory)
        else:
            self.checkpoint = Checkpoint(folder, self.lib, gpu=False)
        tpath = None
        if tekken is not None:
            tpath = tekken
            self.set_vocab_meta(build_vocab_meta(tekken))
        elif folder is not None and not fixture and not skip_upload:
            from pathlib import Path
            cand = Path(folder) / 'tekken.json'
            if cand.is_file():
                tpath = cand
                self.set_vocab_meta(build_vocab_meta(cand))
        if gpu and self.mtp_depth > 0 and self.checkpoint is not None and tpath is not None and self.draft_vocab > 0:
            self.set_draft_shortlist(build_draft_shortlist(tpath, self.draft_vocab))
        if gpu:
            atexit.register(self.close)
    def set_draft_shortlist(self, lut):
        if not self.gpu:
            return
        arr = np.ascontiguousarray(lut, dtype='uint32')
        if arr.size == 0:
            if self.lib.ink_gpu_set_draft_shortlist(None, 0) != 1:
                raise RuntimeError('ink_gpu_set_draft_shortlist(0) failed')
            self.draft_vocab = 0
            return
        if self.lib.ink_gpu_set_draft_shortlist(c.c_void_p(arr.ctypes.data), int(arr.size)) != 1:
            raise RuntimeError('ink_gpu_set_draft_shortlist failed')
        self.draft_vocab = int(arr.size)
    def set_mtp(self, depth):
        if not self.gpu:
            raise ValueError('MTP requires GPU backend')
        if self.lib.ink_gpu_set_mtp(int(depth)) != 1:
            raise RuntimeError(f'ink_gpu_set_mtp({depth}) failed')
        self.mtp_depth = int(self.lib.ink_gpu_mtp_enabled())
    def mtp_stats_reset(self):
        if self.gpu:
            self.lib.ink_gpu_mtp_stats_reset()
    def mtp_stats(self):
        if not self.gpu:
            return None
        raw = np.zeros(6, 'uint64')
        assert self.lib.ink_gpu_mtp_stats(c.c_void_p(raw.ctypes.data), 6) == 1
        rounds, drafted, accepted, verify_calls, dvocab, depth = [int(x) for x in raw]
        return dict(
            rounds=rounds,
            drafted=drafted,
            accepted=accepted,
            verify_calls=verify_calls,
            draft_vocab=dvocab,
            depth=depth,
            accept_rate=round(accepted / drafted, 4) if drafted > 0 else 0.0,
            tok_per_round=round((rounds + accepted) / rounds, 3) if rounds > 0 else 0.0,
        )
    def set_vocab_meta(self, meta):
        arr = np.ascontiguousarray(meta, dtype='uint32')
        if arr.shape != (VOCAB,):
            raise ValueError(f'vocab_meta must have shape ({VOCAB},)')
        arr.setflags(write=False)
        self.vocab_meta = arr
        if self.gpu and self.checkpoint is not None:
            if self.lib.ink_gpu_set_vocab_meta(c.c_void_p(arr.ctypes.data), VOCAB) != 1:
                raise RuntimeError('ink_gpu_set_vocab_meta failed')
    def close(self):
        if self.gpu and not self._closed:
            self._closed = True
            try: atexit.unregister(self.close)
            except Exception: pass
            try: self.lib.ink_gpu_free()
            except Exception: pass
            self.checkpoint=None
            if Runtime._active is not None and Runtime._active() is self:
                Runtime._active = None
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def gpu_stats(self):
        if not self.gpu: return None
        raw = np.zeros(9, 'uint64')
        assert self.lib.ink_gpu_stats(c.c_void_p(raw.ctypes.data), 9) == 1
        keys = ['weights_bytes','state_bytes','scratch_bytes','snapshots_bytes',
                'free_before_bytes','free_after_bytes','total_bytes','unique_buffers','bound_slots']
        out = {k: int(v) for k, v in zip(keys, raw)}
        out['dense_fp8'] = bool(self.lib.ink_gpu_dense_fp8_enabled())
        counters = np.zeros(16,'uint64')
        if self.lib.ink_gpu_expert_stats(c.c_void_p(counters.ctypes.data),16)!=1:
            raise RuntimeError('expert stats unavailable')
        names = ('capacity','capacity_bytes','mapped_bytes','hits','misses','evictions','upload_bytes','cpu_pairs','direct_reads','fallback_reads','host_hits','host_slots','demotions','concurrent','draft_filtered','draft_skipped')
        out['experts'] = dict(zip(names, map(int,counters)))
        out['experts']['cpu_layers'] = self.memory.cpu_expert_layers
        out['kv_bits'] = self.memory.kv_bits
        out['graphs'] = bool(self.lib.ink_gpu_graphs_enabled())
        out['mtp_loaded'] = bool(self.lib.ink_gpu_mtp_loaded())
        out['mtp_depth'] = int(self.lib.ink_gpu_mtp_enabled())
        rows=(8+int(out['mtp_loaded']))*self.size
        out['kv_bytes']=rows*{16:1024,8:544,4:288}[self.memory.kv_bits]
        out['index_bytes']=rows*256
        return out
    def call(self,op,*args):
        aa=[]
        for x in args:
            if isinstance(x,int): aa.append(c.c_uint64(x))
            else:
                assert x.flags.c_contiguous and x.dtype in ('f','uint32','uint64')
                aa.extend((c.c_void_p(x.ctypes.data),c.c_size_t(x.size)))
        result=getattr(self.lib,'ink_'+op)(*aa)
        trap=self.lib.blood_last_trap_code()
        if trap: raise RuntimeError((op,trap,self.lib.blood_last_trap_msg()))
        if not result and op!='reuse': raise ValueError('refused '+op)
        return result
    def export_state(self):
        assert self.gpu
        st = np.empty(self.nstate, 'f')
        assert self.lib.ink_gpu_state_export(c.c_void_p(st.ctypes.data), self.nstate) == 1
        return st
    def export_hidden(self):
        assert self.gpu
        assert self.lib.ink_gpu_hidden_export(c.c_void_p(self.hidden.ctypes.data), DIM) == 1
        return self.hidden
    def export_logits(self):
        assert self.gpu
        assert self.lib.ink_gpu_logits_export(c.c_void_p(self.logits.ctypes.data), VOCAB) == 1
        return self.logits
    def snapshot(self,tokens):
        if not 0<len(tokens)<self.size: raise ValueError('prefix length')
        prefix=ids(tokens)
        prefix.setflags(write=False)
        if self.gpu:
            assert self.lib.ink_gpu_state_clear() == 1
            self.call('gpu_prefill', 0, prefix, self.size)
            sid = int(self.lib.ink_gpu_snapshot_create_len(c.c_uint64(len(prefix))))
            if sid == 0: raise RuntimeError('ink_gpu_snapshot_create_len failed')
            vbytes = int(self.lib.ink_gpu_snapshot_bytes(c.c_uint64(sid)))
            self.export_hidden()
            return GpuSnapshot(self.owner, self.lib, prefix, sid, self.nstate, vbytes)
        state=np.zeros(self.nstate,'f')
        for pos,t in enumerate(prefix):
            self.call('step',state,pos,int(t),self.size,self.hidden)
        state.setflags(write=False)
        return Snapshot(self.owner,prefix,state)
    def snapshot_current(self, prefix_arr):
        """Capture a compact snapshot of the current GPU state after prefilling prefix_arr."""
        assert self.gpu
        prefix = np.ascontiguousarray(prefix_arr, dtype='uint32')
        prefix.setflags(write=False)
        if not 0 < len(prefix) < self.size:
            raise ValueError('prefix length')
        sid = int(self.lib.ink_gpu_snapshot_create_len(c.c_uint64(len(prefix))))
        if sid == 0:
            raise RuntimeError('ink_gpu_snapshot_create_len failed')
        vbytes = int(self.lib.ink_gpu_snapshot_bytes(c.c_uint64(sid)))
        return GpuSnapshot(self.owner, self.lib, prefix, sid, self.nstate, vbytes)
    def stream_decode(self, tokens, cap, reserve, snapshot=None, bare_code=False, state_ready_pos=None):
        """Generator yielding (token_id, is_thinking, stop_code, intervened, ctx_info) step-by-step via Blood."""
        if len(tokens)==0 or cap<3 or len(tokens)+cap>self.size or not 0<=reserve<=cap-2:
            raise ValueError('invalid budget or context')
        if bare_code and self.vocab_meta is None:
            raise ValueError('bare_code requires vocab_meta')
        prompt = ids(tokens)
        pos = 0
        if state_ready_pos is not None:
            pos = int(state_ready_pos)
        elif snapshot is not None:
            if snapshot.owner is not self.owner: raise ValueError('foreign checkpoint')
            pos = int(self.call('reuse', snapshot.prefix, prompt))
            if self.gpu:
                if pos:
                    assert self.lib.ink_gpu_snapshot_restore(snapshot.snap_id) == 1
                else:
                    assert self.lib.ink_gpu_state_clear() == 1
        elif self.gpu:
            assert self.lib.ink_gpu_state_clear() == 1
        if not self.gpu:
            # CPU / fixture fallback: run decode and emit tokens uniformly.
            state = snapshot.state.copy() if (snapshot is not None and pos) else np.zeros(self.nstate, 'f')
            out = np.zeros(cap, 'uint32')
            if bare_code:
                info = np.zeros(8, 'uint64')
                self.call('decode_bare', state, pos, prompt[pos:], self.size, reserve, 1, self.vocab_meta, out, info, self.logits)
            else:
                info = np.zeros(8, 'uint64')
                self.call('decode', state, pos, prompt[pos:], self.size, reserve, out, info[:7], self.logits)
            used, start, eos, forced, steps, projects, code, interv = map(int, info)
            thinking = False
            for idx in range(used):
                tok = int(out[idx])
                is_think = False
                if tok == 2:
                    yield (tok, False, code, interv, info)
                    return
                if idx == 0 and tok == 34:
                    thinking = True
                    is_think = True
                elif thinking and tok == 35:
                    thinking = False
                    is_think = True
                elif tok < 1000:
                    yield (tok, False, 3, interv, info)
                    return
                else:
                    is_think = thinking
                sc = code if idx + 1 == used else 0
                yield (tok, is_think, sc, interv if idx + 1 == used else 0, info)
            return
        ctx = np.zeros(17, 'uint64')
        out = np.zeros(4, 'uint64')
        suffix = np.ascontiguousarray(prompt[pos:])
        self.call('gpu_stream_start', pos, suffix, self.size, cap, reserve, 1 if bare_code else 0, ctx)
        meta_arg = self.vocab_meta if bare_code else np.zeros(1, 'uint32')
        while True:
            self.call('gpu_stream_next', meta_arg, ctx, out)
            tok, is_think, stop_code, interv = int(out[0]), bool(out[1]), int(out[2]), int(out[3])
            yield (tok, is_think, stop_code, interv, ctx[9:17].copy())
            if stop_code != 0:
                break
    def decode(self,tokens,cap,reserve,snapshot=None,bare_code=False):
        if len(tokens)==0 or cap<3 or len(tokens)+cap>self.size or not 0<=reserve<=cap-2:
            raise ValueError('invalid budget or context')
        if bare_code and self.vocab_meta is None:
            raise ValueError('bare_code requires vocab_meta (pass tekken= or call set_vocab_meta)')
        prompt=ids(tokens)
        t0=time.perf_counter()
        pos=0
        if snapshot is not None:
            if snapshot.owner is not self.owner: raise ValueError('foreign checkpoint')
            pos=int(self.call('reuse',snapshot.prefix,prompt))
        interventions=0
        if self.gpu:
            if pos:
                assert self.lib.ink_gpu_snapshot_restore(snapshot.snap_id) == 1
            else:
                assert self.lib.ink_gpu_state_clear() == 1
            t1=time.perf_counter()
            out=np.zeros(cap,'uint32')
            if bare_code:
                info=np.zeros(8,'uint64')
                self.call('gpu_decode_bare',pos,prompt[pos:],self.size,reserve,1,self.vocab_meta,out,info)
                interventions=int(info[7])
            else:
                info=np.zeros(7,'uint64')
                self.call('gpu_decode',pos,prompt[pos:],self.size,reserve,out,info)
            t2=time.perf_counter()
            state=self.export_state()
            self.export_logits()
        else:
            state=snapshot.state.copy() if pos else np.zeros(self.nstate,'f')
            t1=time.perf_counter()
            out=np.zeros(cap,'uint32')
            if bare_code:
                info=np.zeros(8,'uint64')
                self.call('decode_bare',state,pos,prompt[pos:],self.size,reserve,1,self.vocab_meta,out,info,self.logits)
                interventions=int(info[7])
            else:
                info=np.zeros(7,'uint64')
                self.call('decode',state,pos,prompt[pos:],self.size,reserve,out,info,self.logits)
            t2=time.perf_counter()
        used,start,eos,forced,steps,projects,code=map(int,info[:7])
        attempts = projects + forced
        assert 0<=start<=used<=attempts<=cap and steps==len(tokens)-pos+attempts-1
        assert code in (1,2,3) and (attempts==used or (code==3 and attempts==used+1))
        assert code!=1 or (eos and out[used-1]==2)
        result=dict(prompt=len(tokens),cap=cap,reserve=reserve,bare_code=bool(bare_code),
                    interventions=interventions,reused=pos,
                    positions=used,answer_start=start,forced=forced,forward_calls=steps,
                    projections=projects,stop=['','eos','length','invalid'][code],
                    snapshot_ms=round(1000*(t1-t0),3),seconds=round(t2-t0,6),
                    forward_per_sec=round(steps/(t2-t1),3),
                    continuation_sha256=digest(out[:used]),state_sha256=digest(state),
                    last_logits_sha256=digest(self.logits),
                    answer=out[start:used-1].tolist() if code==1 else [])
        return result
