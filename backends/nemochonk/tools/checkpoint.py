"""Read-only native checkpoint loader (CPU and GPU-resident). No inference framework imported."""
from pathlib import Path
import ctypes as c
import hashlib
import json
import struct
import os
import errno
import warnings
from memory_options import MemoryPolicy

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
VOCAB, DIM, TAIL, MTP_BASE = 262144, 3072, 72*2048, 73*2048
def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def layout():
    """Yield slot, file key, rows, logical columns and storage type."""
    yield TAIL,'tok_embeddings.weight',VOCAB,DIM,0
    yield TAIL+1,'wide_residual_readout.read_logit',1,3,0
    yield TAIL+2,'norm.weight',1,DIM,0
    yield TAIL+3,'output.weight',VOCAB,DIM,0
    for l,code in enumerate(PATTERN):
        if code not in 'M*':
            continue
        base = l*2048
        def tensor(i,name,rows,cols,kind=0,layer=l):
            return base+i,f'layers.{layer}.{name}',rows,cols,kind
        def connection(i,name,layer):
            yield tensor(i,name+'_connection.reader.read_logit',1,3,layer=layer)
            yield tensor(i+1,name+'_norm.weight',1,DIM,layer=layer)
            yield tensor(i+2,name+'_connection.writer.write_logit',1,3,layer=layer)
            yield tensor(i+3,name+'_connection.writer.discount.retention_logit',1,3,layer=layer)
        yield from connection(0,'attention',l)
        dims = (3072,9216,4608,1536) if code=='M' else (4096,256,256,4096)
        for j,name in enumerate('qkv'):
            yield tensor(4+j,'attention.w'+name+'.weight',dims[j],DIM)
            if code=='M':
                yield tensor(8+j,'attention.'+name+'_conv1d.weight',1,4*dims[j])
        yield tensor(7,'attention.wo.weight',DIM,dims[-1])
        if code=='M':
            yield tensor(11,'attention.w_beta.weight',72,DIM)
            yield tensor(12,'attention.w_decay.weight',24,DIM)
            yield tensor(13,'attention.decay.A_log',1,24)
            yield tensor(14,'attention.decay.dt_bias',1,24)
            yield tensor(15,'attention.wo_gate.weight',1536,DIM)
            yield tensor(16,'attention.o_norm.weight',1,1536)
        else:
            # Checkpoint-native DSA Lightning Indexer weights (active when pos >= 2048).
            yield tensor(8,'attention.indexer.wk.weight',128,DIM)
            yield tensor(9,'attention.indexer.k_norm.weight',1,128)
            yield tensor(10,'attention.indexer.k_norm.bias',1,128)
            yield tensor(11,'attention.indexer.q_input_norm.weight',1,DIM)
            yield tensor(12,'attention.indexer.q_input_norm.bias',1,DIM)
            yield tensor(13,'attention.indexer.wq_b.weight',512,DIM)
            yield tensor(14,'attention.indexer.weights_proj.weight',4,DIM)
        post = PATTERN[l+1]
        if post=='-':
            yield from connection(17,'ffn',l+1)
            yield tensor(21,'ffn.ffn.w1.weight',12288,DIM,layer=l+1)
            yield tensor(22,'ffn.ffn.w2.weight',DIM,12288,layer=l+1)
        if post=='E':
            yield from connection(17,'ffn',l)
            yield tensor(21,'shared_experts.w1.weight',4096,DIM)
            yield tensor(22,'shared_experts.w2.weight',DIM,4096)
            yield tensor(23,'shortcut_moe_reader.read_logit',1,3)
            yield tensor(24,'shortcut_moe_pre_norm.weight',1,DIM)
            yield tensor(25,'gate.weight',512,DIM)
            yield tensor(26,'router_biases',1,512,1)
            yield tensor(27,'routed_expert_down_proj.weight',768,DIM)
            yield tensor(28,'routed_expert_norm.weight',1,768)
            yield tensor(29,'routed_expert_up_proj.weight',DIM,768)
            for j in range(512):
                yield tensor(32+2*j,f'experts.{j}.w1.weight',4096,768,2)
                yield tensor(33+2*j,f'experts.{j}.w2.weight',768,4096,2)

def mtp_layout():
    """Yield slot, file key, rows, logical columns and storage type for native mtp_layers.0."""
    b = MTP_BASE
    yield b+0, 'mtp_norm_e.weight', 1, DIM, 0
    yield b+1, 'mtp_layers.0.attention_norm.weight', 1, DIM, 0
    yield b+2, 'mtp_norm_h.weight', 1, DIM, 0
    yield b+3, 'mtp_norm.weight', 1, DIM, 0
    yield b+4, 'mtp_layers.0.attention.wq.weight', 4096, DIM, 0
    yield b+5, 'mtp_layers.0.attention.wk.weight', 256, DIM, 0
    yield b+6, 'mtp_layers.0.attention.wv.weight', 256, DIM, 0
    yield b+7, 'mtp_layers.0.attention.wo.weight', DIM, 4096, 0
    yield b+8, 'mtp_layers.0.attention.indexer.wk.weight', 128, DIM, 0
    yield b+9, 'mtp_layers.0.attention.indexer.k_norm.weight', 1, 128, 0
    yield b+10, 'mtp_layers.0.attention.indexer.k_norm.bias', 1, 128, 0
    yield b+11, 'mtp_layers.0.attention.indexer.q_input_norm.weight', 1, DIM, 0
    yield b+12, 'mtp_layers.0.attention.indexer.q_input_norm.bias', 1, DIM, 0
    yield b+13, 'mtp_layers.0.attention.indexer.wq_b.weight', 512, DIM, 0
    yield b+14, 'mtp_layers.0.attention.indexer.weights_proj.weight', 4, DIM, 0
    yield b+16, 'mtp_linear.weight', DIM, 2*DIM, 0
    yield b+18, 'mtp_layers.0.ffn_norm.weight', 1, DIM, 0
    yield b+21, 'mtp_layers.0.shared_experts.w1.weight', 4096, DIM, 0
    yield b+22, 'mtp_layers.0.shared_experts.w2.weight', DIM, 4096, 0
    yield b+24, 'mtp_layers.0.shortcut_moe_pre_norm.weight', 1, DIM, 0
    yield b+25, 'mtp_layers.0.gate.weight', 512, DIM, 0
    yield b+26, 'mtp_layers.0.router_biases', 1, 512, 1
    yield b+27, 'mtp_layers.0.routed_expert_down_proj.weight', 768, DIM, 0
    yield b+28, 'mtp_layers.0.routed_expert_norm.weight', 1, 768, 0
    yield b+29, 'mtp_layers.0.routed_expert_up_proj.weight', DIM, 768, 0
    for j in range(512):
        yield b+32+2*j, f'mtp_layers.0.experts.{j}.w1.weight', 4096, 768, 2
        yield b+33+2*j, f'mtp_layers.0.experts.{j}.w2.weight', 768, 4096, 2

def load_library(path, gpu=False):
    lib = c.CDLL(str(path))
    lib.ink_reset.restype = None
    lib.ink_bind.argtypes = [c.c_size_t,c.c_void_p,c.c_void_p,c.c_size_t,c.c_size_t,c.c_uint]
    lib.blood_last_trap_msg.restype = c.c_char_p
    lib.blood_last_trap_code.restype = c.c_int32
    if gpu:
        lib.ink_gpu_set_offload.argtypes = [c.c_uint64,c.c_uint32]
        lib.ink_gpu_set_expert_io.argtypes = [c.c_uint32,c.c_uint32,c.c_uint64,c.c_uint32,c.c_uint32]
        lib.ink_gpu_map_experts.argtypes = [c.c_void_p,c.c_size_t,c.c_int]
        lib.ink_gpu_expert_stats.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_set_kv_bits.argtypes = [c.c_uint32]
        lib.ink_gpu_reset.restype = None
        lib.ink_gpu_free.restype = None
        lib.ink_gpu_bind.argtypes = [c.c_size_t,c.c_void_p,c.c_void_p,c.c_size_t,c.c_size_t,c.c_uint]
        lib.ink_gpu_bind.restype = c.c_int
        lib.ink_gpu_upload.argtypes = [c.c_size_t,c.c_uint64]
        lib.ink_gpu_upload.restype = c.c_int
        lib.ink_gpu_stats.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_stats.restype = c.c_int
        lib.ink_gpu_state_clear.restype = c.c_int
        lib.ink_gpu_snapshot_create.restype = c.c_uint64
        lib.ink_gpu_snapshot_create_len.argtypes = [c.c_uint64]
        lib.ink_gpu_snapshot_create_len.restype = c.c_uint64
        lib.ink_gpu_snapshot_bytes.argtypes = [c.c_uint64]
        lib.ink_gpu_snapshot_bytes.restype = c.c_uint64
        lib.ink_gpu_snapshot_restore.argtypes = [c.c_uint64]
        lib.ink_gpu_snapshot_restore.restype = c.c_int
        lib.ink_gpu_snapshot_free.argtypes = [c.c_uint64]
        lib.ink_gpu_snapshot_free.restype = c.c_int
        lib.ink_gpu_state_export.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_state_export.restype = c.c_int
        lib.ink_gpu_ix_export.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_ix_export.restype = c.c_int
        lib.ink_gpu_snapshot_export.argtypes = [c.c_uint64,c.c_void_p,c.c_size_t]
        lib.ink_gpu_snapshot_export.restype = c.c_int
        lib.ink_gpu_state_import.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_state_import.restype = c.c_int
        lib.ink_gpu_hidden_export.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_hidden_export.restype = c.c_int
        lib.ink_gpu_logits_export.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_logits_export.restype = c.c_int
        lib.ink_gpu_buf_write.argtypes = [c.c_uint64,c.c_void_p,c.c_size_t]
        lib.ink_gpu_buf_write.restype = c.c_int
        lib.ink_gpu_buf_read.argtypes = [c.c_uint64,c.c_void_p,c.c_size_t]
        lib.ink_gpu_buf_read.restype = c.c_int
        lib.ink_gpu_test_mxfp4_lut.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_test_mxfp4_lut.restype = c.c_int
        lib.ink_gpu_test_fp8_lut.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_test_fp8_lut.restype = c.c_int
        lib.ink_gpu_test_route_read.argtypes = [c.c_void_p,c.c_void_p]
        lib.ink_gpu_test_route_read.restype = c.c_int
        lib.ink_gpu_test_dsa_read.argtypes = [c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
        lib.ink_gpu_test_dsa_read.restype = c.c_int
        lib.ink_gpu_set_vocab_meta.argtypes = [c.c_void_p,c.c_size_t]
        lib.ink_gpu_set_vocab_meta.restype = c.c_int
        lib.ink_gpu_argmax_masked.argtypes = [c.c_uint64]
        lib.ink_gpu_argmax_masked.restype = c.c_uint64
        lib.ink_gpu_set_graphs.argtypes = [c.c_int]
        lib.ink_gpu_set_graphs.restype = c.c_int
        lib.ink_gpu_graphs_enabled.restype = c.c_uint64
        lib.ink_gpu_set_dense_fp8.argtypes = [c.c_int]
        lib.ink_gpu_set_dense_fp8.restype = c.c_int
        lib.ink_gpu_dense_fp8_enabled.restype = c.c_uint64
        lib.ink_gpu_batch_cap.restype = c.c_uint64
        lib.ink_gpu_set_mtp.argtypes = [c.c_int]
        lib.ink_gpu_set_mtp.restype = c.c_int
        lib.ink_gpu_mtp_enabled.restype = c.c_uint64
        lib.ink_gpu_mtp_loaded.restype = c.c_uint64
        lib.ink_gpu_set_draft_shortlist.argtypes = [c.c_void_p, c.c_size_t]
        lib.ink_gpu_set_draft_shortlist.restype = c.c_int
        lib.ink_gpu_mtp_stats_reset.restype = None
        lib.ink_gpu_mtp_stats.argtypes = [c.c_void_p, c.c_size_t]
        lib.ink_gpu_mtp_stats.restype = c.c_int
        lib.ink_gpu_mtp_kv_export.argtypes = [c.c_void_p, c.c_size_t]
        lib.ink_gpu_mtp_kv_export.restype = c.c_int
        lib.ink_gpu_mtp_ix_export.argtypes = [c.c_void_p, c.c_size_t]
        lib.ink_gpu_mtp_ix_export.restype = c.c_int
        lib.ink_gpu_mtp_hidden_export.argtypes = [c.c_void_p, c.c_size_t]
        lib.ink_gpu_mtp_hidden_export.restype = c.c_int
        lib.ink_gpu_verify_hidden_export.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t]
        lib.ink_gpu_verify_hidden_export.restype = c.c_int
        lib.ink_gpu_mtp_draft.argtypes = [c.c_uint64, c.c_uint64, c.c_void_p, c.c_size_t, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64, c.c_void_p, c.c_size_t]
        lib.ink_gpu_mtp_draft.restype = c.c_uint64
        lib.ink_gpu_verify_select.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
        lib.ink_gpu_verify_select.restype = c.c_uint64
        lib.ink_gpu_verify_commit.argtypes = [c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64, c.c_void_p, c.c_size_t]
        lib.ink_gpu_verify_commit.restype = c.c_uint64
    return lib

class Checkpoint:
    def __init__(self, folder, lib, gpu=False, context_size=256, headroom_bytes=4*2**30, dense_fp8=False, mtp_depth=0, memory=MemoryPolicy()):
        memory.validate(gpu, mtp_depth)
        folder = Path(folder)
        self.lib = lib
        self.gpu = gpu
        self.dense_fp8 = bool(dense_fp8)
        self.mtp_depth = int(mtp_depth)
        if self.dense_fp8 and not gpu:
            raise ValueError('dense_fp8 requires gpu=True')
        if self.mtp_depth < 0 or self.mtp_depth > 4:
            raise ValueError('mtp_depth must be 0..4')
        if self.mtp_depth > 0 and not gpu:
            raise ValueError('mtp_depth requires gpu=True')
        if fingerprint(folder/'params.json')!='71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297':
            raise ValueError('expected the pinned NemoChonk Nano 95B Preview parameters')
        assert json.loads((folder/'params.json').read_bytes())['hybrid_layer_pattern']==PATTERN
        self.maps = []
        self.tensors = {}
        files = [folder/f'consolidated-{i:05}-of-00004.safetensors' for i in range(1,5)]
        if gpu:
            lib.ink_gpu_reset()
            memory.configure(lib)
        for path in files:
            with path.open('rb') as f:
                mm = np.memmap(f,dtype=np.uint8,mode='r')
                if memory.expert_io:
                    # The native store duplicates this descriptor and owns the duplicate.
                    try:
                        fd = os.open(f'/proc/self/fd/{f.fileno()}', os.O_RDONLY | os.O_DIRECT)
                    except OSError as exc:
                        if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                            raise
                        warnings.warn(f'{path.name} does not support direct reads, using mmap')
                    else:
                        try:
                            if lib.ink_gpu_map_experts(mm.ctypes.data, mm.size, fd) != 1:
                                raise RuntimeError('failed to register direct I/O mapping')
                        finally:
                            os.close(fd)
            self.maps.append(mm)
            n = struct.unpack('<Q',mm[:8])[0]
            if not 2 <= n <= min(mm.size-8,100_000_000):
                raise ValueError(path)
            for name,spec in json.loads(mm[8:8+n].tobytes()).items():
                if name=='__metadata__': continue
                if name in self.tensors: raise ValueError(name)
                left,right=spec['data_offsets']
                if not 0 <= left < right <= mm.size-8-n:
                    raise ValueError(name)
                self.tensors[name]=(mm.ctypes.data+8+n+left,spec['dtype'],spec['shape'],right-left)
        def ptr(name,dtype,shape,unit):
            p,dt,dims,count=self.tensors[name]
            expected=list(shape)
            if len(expected)==2 and expected[0]==1:
                expected = [expected[1]//4,4] if '_conv1d.' in name else [expected[1]]
            if dt!=dtype or dims!=expected or count!=unit*shape[0]*shape[1] or p%unit:
                raise ValueError((name,dt,dims,count,dtype,expected))
            return p
        if gpu:
            if lib.ink_gpu_set_dense_fp8(1 if self.dense_fp8 else 0)!=1:
                raise RuntimeError('ink_gpu_set_dense_fp8 failed')
            if lib.ink_gpu_set_mtp(self.mtp_depth)!=1:
                raise RuntimeError('ink_gpu_set_mtp failed')
        else:
            lib.ink_reset()
        self.count=0
        bind_fn = lib.ink_gpu_bind if gpu else lib.ink_bind
        entries = list(layout())
        if gpu and self.mtp_depth > 0:
            entries.extend(mtp_layout())
        for slot,name,m,n,kind in entries:
            if kind==2:
                w = ptr(name,'U8',(m,n//2),1)
                scale = ptr(name+'_scale','U8',(m,n//32),1)
            else:
                w = ptr(name,('BF16','F32')[kind],(m,n),(2,4)[kind])
                scale = None
            if bind_fn(slot,w,scale,m,n,kind)!=1: raise ValueError(name)
            self.count+=1
        if gpu:
            if lib.ink_gpu_upload(context_size, headroom_bytes)!=1:
                raise RuntimeError('ink_gpu_upload failed (check VRAM headroom and CUDA status)')
            if memory.host_embeddings:
                import mmap
                addr,_,_,length = self.tensors['tok_embeddings.weight']
                for mapping in self.maps:
                    offset = addr - mapping.ctypes.data
                    if 0 <= offset <= mapping.size - length:
                        start = offset - offset % mmap.PAGESIZE
                        mapping._mmap.madvise(mmap.MADV_RANDOM,start,offset+length-start)
                        break
            # Only evict host mappings if no CPU/cache slot needs their pointers.
            if not memory.mapped:
                self.maps.clear()
            self.tensors.clear()
