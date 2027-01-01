"""Memory policy shared by one-shot, persistent and synthetic NemoChonk sessions."""
from dataclasses import dataclass

@dataclass(frozen=True)
class MemoryPolicy:
    expert_cache_mib: int = 0
    cpu_expert_layers: int = 0
    kv_bits: int = 16
    expert_io: int = 0
    rank_prefill: bool = False
    host_cache_mib: int = 0
    host_embeddings: bool = False
    duplex: bool = False

    @property
    def mapped(self):
        return bool(self.expert_cache_mib or self.cpu_expert_layers)

    def validate(self, gpu, mtp):
        if not gpu and (self.mapped or self.kv_bits != 16):
            raise ValueError('expert offload and KV quantization require CUDA')
        layers = 28 + int(bool(mtp))
        if type(self.cpu_expert_layers) is not int or not 0 <= self.cpu_expert_layers <= layers:
            raise ValueError(f'expected 0..{layers} CPU expert layers')
        if type(self.expert_cache_mib) is not int or not 0 <= self.expert_cache_mib <= 65536:
            raise ValueError('invalid expert cache size in MiB')
        if type(self.expert_io) is not int or not 0 <= self.expert_io <= 8:
            raise ValueError('expected 0..8 expert I/O workers')
        if type(self.host_cache_mib) is not int or (self.host_cache_mib != 0 and not 7 <= self.host_cache_mib <= 65536):
            raise ValueError('host expert cache requires at least 7 MiB or 0 to disable')
        if (self.expert_io or self.rank_prefill or self.host_cache_mib) and not self.expert_cache_mib:
            raise ValueError('expert I/O and ranking require an expert cache')
        if self.host_embeddings and not self.expert_cache_mib:
            raise ValueError('host embeddings require a GPU expert cache')
        minimum = 160 if mtp else 32
        if self.duplex:
            if self.host_cache_mib < 16:
                raise ValueError('duplex copies require at least 16 MiB host cache')
            minimum += 13
        if self.expert_cache_mib and self.expert_cache_mib < minimum:
            raise ValueError(f'cache must hold a full routed group, minimum {minimum} MiB')
        if self.expert_cache_mib and self.cpu_expert_layers == layers:
            raise ValueError('cannot cache experts when all routed layers run on CPU')
        if self.kv_bits not in (4, 8, 16):
            raise ValueError('KV width must be 4, 8 or 16')

    def configure(self, lib):
        if lib.ink_gpu_set_offload(self.expert_cache_mib << 20, self.cpu_expert_layers) != 1:
            raise RuntimeError('could not set expert placement')
        if lib.ink_gpu_set_expert_io(self.expert_io, int(self.rank_prefill),
                                     self.host_cache_mib << 20, int(self.host_embeddings),
                                     int(self.duplex)) != 1:
            raise RuntimeError('could not configure expert I/O')
        if lib.ink_gpu_set_kv_bits(self.kv_bits) != 1:
            raise RuntimeError('could not set KV width')

    @classmethod
    def from_args(cls, args):
        return cls(args.expert_cache_mib, args.cpu_expert_layers, args.kv_bits,
                   args.expert_io, args.rank_prefill, args.host_cache_mib,
                   args.host_embeddings, args.duplex)

def add_memory_options(ap):
    ap.add_argument('--expert-cache-mib', type=int, default=0,
                    help='limit routed GPU experts to an LRU backed by the mapped checkpoint, 0 for resident')
    ap.add_argument('--expert-io', type=int, default=0,
                    help='parallel direct SSD reads per expert group (1..8), 0 uses mmap')
    ap.add_argument('--duplex', action='store_true',
                    help='overlap both directions of host cache swaps')
    ap.add_argument('--host-embeddings', action='store_true',
                    help='stream exact BF16 input rows from host')
    ap.add_argument('--host-cache-mib', type=int, default=0,
                    help='pinned host memory for GPU evictions, 0 disables')
    ap.add_argument('--rank-prefill', action='store_true',
                    help='keep frequent prompt experts across layers')
    ap.add_argument('--cpu-expert-layers', type=int, default=0,
                    help='compute routed experts for the first N MoE layers on CPU (MTP is layer 29)')
    ap.add_argument('--kv-bits', type=int, choices=[16, 8, 4], default=16,
                    help='BF16 (16) or experimental lossy groupwise INT8/INT4 key/value storage')
