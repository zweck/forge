"""VRAM-budgeted LRU exact prefix snapshot cache backed by Blood's ink_reuse."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import time
from typing import Sequence

import numpy as np


def _prefix_key(arr: np.ndarray) -> tuple[int, bytes]:
    return (int(arr.size), hashlib.blake2b(memoryview(arr), digest_size=16).digest())


@dataclass
class _CacheEntry:
    key: tuple[int, bytes]
    prefix_len: int
    vram_bytes: int
    snap: object
    hits: int = 0


class PrefixCache:
    """Exact LRU prefix cache for Blood GPU (or CPU) snapshots.

    Every cache hit is verified through Blood's `ink_reuse(saved, request)`,
    guaranteeing 100% bit-identical recurrent, KV, and DSA indexer state.
    """

    def __init__(
        self,
        max_bytes: int = 2048 * 2**20,
        stride: int = 512,
        min_tokens: int = 64,
        max_entries: int = 64,
        max_checkpoints_per_request: int = 6,
    ):
        self.max_bytes = max(0, int(max_bytes))
        self.stride = max(0, int(stride))
        self.min_tokens = max(1, int(min_tokens))
        self.max_entries = max(1, int(max_entries))
        self.max_checkpoints_per_request = max(1, int(max_checkpoints_per_request))
        self._entries: OrderedDict[tuple[int, bytes], _CacheEntry] = OrderedDict()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.saved_prefill_tokens = 0

    def _entry_bytes(self, snap) -> int:
        vb = getattr(snap, 'vram_bytes', 0)
        if vb > 0:
            return int(vb)
        st = getattr(snap, 'state', None)
        return int(st.nbytes) if st is not None else 0

    def _free_snap(self, snap) -> None:
        fn = getattr(snap, 'free', None)
        if callable(fn):
            fn()

    def clear(self) -> int:
        n = len(self._entries)
        for entry in self._entries.values():
            self._free_snap(entry.snap)
        self._entries.clear()
        self._total_bytes = 0
        return n

    def _evict_for(self, needed_bytes: int, protect_key: tuple[int, bytes] | None = None) -> bool:
        if self.max_bytes <= 0 or needed_bytes > self.max_bytes:
            return False
        while (
            self._total_bytes + needed_bytes > self.max_bytes
            or len(self._entries) >= self.max_entries
        ):
            victim_key = None
            for k in self._entries.keys():
                if k != protect_key:
                    victim_key = k
                    break
            if victim_key is None:
                return False
            victim = self._entries.pop(victim_key)
            self._total_bytes = max(0, self._total_bytes - victim.vram_bytes)
            self._free_snap(victim.snap)
            self.evictions += 1
        return True

    def put_snapshot(self, prefix_arr: np.ndarray, snap, protect_key: tuple[int, bytes] | None = None) -> bool:
        nbytes = self._entry_bytes(snap)
        key = _prefix_key(prefix_arr)
        if key in self._entries:
            self._free_snap(snap)
            self._entries.move_to_end(key)
            return True
        if not self._evict_for(nbytes, protect_key=protect_key):
            self._free_snap(snap)
            return False
        self._entries[key] = _CacheEntry(
            key=key,
            prefix_len=int(prefix_arr.size),
            vram_bytes=nbytes,
            snap=snap,
        )
        self._total_bytes += nbytes
        return True

    def find_longest(self, rt, prompt_arr: np.ndarray) -> tuple[_CacheEntry | None, int]:
        """Find longest cached entry strictly shorter than `prompt_arr`, verified by Blood `ink_reuse`."""
        plen = int(prompt_arr.size)
        if plen <= 1 or not self._entries:
            return None, 0
        # Sort distinct candidate lengths descending, probe O(1) hash before Blood exact check.
        lens = sorted({e.prefix_len for e in self._entries.values() if e.prefix_len < plen}, reverse=True)
        for cand_len in lens:
            key = _prefix_key(prompt_arr[:cand_len])
            entry = self._entries.get(key)
            if entry is None:
                continue
            if getattr(entry.snap, 'owner', None) is not rt.owner:
                continue
            reused = int(rt.call('reuse', entry.snap.prefix, prompt_arr))
            if reused == cand_len:
                self._entries.move_to_end(key)
                entry.hits += 1
                return entry, reused
        return None, 0

    def _estimate_snap_bytes(self, rt, prefix_len: int) -> int:
        if rt.gpu:
            # 30.19 MiB recurrent + 8 * prefix_len * (512 + 128) * 2 B (+ optional MTP layer)
            base = 32 * 247296 * 4 + 8 * prefix_len * 640 * 2 + 4096
            if getattr(rt, 'mtp_depth', 0) > 0 or (hasattr(rt, 'lib') and rt.lib.ink_gpu_mtp_loaded()):
                base += max(0, prefix_len - 1) * 640 * 2 + 3072 * 2 + 4096
            return base
        return rt.nstate * 4

    def select_checkpoints(
        self,
        reused: int,
        plen: int,
        boundaries: Sequence[int] = (),
        *,
        max_points: int | None = None,
        fits=None,
    ) -> list[int]:
        """Select up to `max_points` sorted prefill checkpoints in `(reused, plen - 1]`.

        Priority order:
          1. End-of-prompt (`plen - 1`) for exact prompt replays.
          2. Semantic message/settings boundaries (`boundaries`), preserving the system-prompt
             boundary (`sem_bounds[0]`) and the latest turn boundaries so follow-up requests
             sharing a repository system prompt or multi-turn history hit on the very first reuse.
          3. Evenly spaced stride checkpoints filling remaining slots, skipping stride points
             redundant with already-selected semantic or end-of-prompt checkpoints.
        """
        limit = self.max_checkpoints_per_request if max_points is None else max(1, int(max_points))
        allow = (lambda _c: True) if fits is None else fits
        chosen: set[int] = set()

        end_pt = plen - 1
        if end_pt > reused and end_pt >= self.min_tokens and allow(end_pt):
            chosen.add(end_pt)

        sem_bounds = sorted({
            int(b) for b in boundaries
            if reused < int(b) < plen and int(b) >= self.min_tokens and int(b) not in chosen and allow(int(b))
        })
        sem_slots = max(0, limit - len(chosen))
        if sem_slots > 0 and sem_bounds:
            if len(sem_bounds) <= sem_slots:
                chosen.update(sem_bounds)
            elif sem_slots == 1:
                chosen.add(sem_bounds[-1])
            else:
                # Keep earliest semantic boundary (system prompt end) + latest (sem_slots - 1) boundaries.
                chosen.add(sem_bounds[0])
                chosen.update(sem_bounds[-(sem_slots - 1):])

        rem = limit - len(chosen)
        if rem > 0 and self.stride > 0:
            near_gap = min(256, max(1, self.stride // 4))
            stride_pts: list[int] = []
            first_s = ((max(reused, self.min_tokens - 1) // self.stride) + 1) * self.stride
            s = first_s
            while s < end_pt:
                if s not in chosen and allow(s) and all(abs(s - c) >= near_gap for c in chosen):
                    stride_pts.append(s)
                s += self.stride
            if len(stride_pts) <= rem:
                chosen.update(stride_pts)
            elif rem == 1:
                chosen.add(stride_pts[len(stride_pts) // 2])
            else:
                n = len(stride_pts)
                for i in range(rem):
                    idx = round(i * (n - 1) / (rem - 1))
                    chosen.add(stride_pts[idx])

        return sorted(chosen)

    def prepare_prompt(
        self,
        rt,
        prompt_arr: np.ndarray,
        boundaries: Sequence[int] = (),
        enable_cache: bool = True,
    ) -> dict:
        """Restore longest matching snapshot and incrementally prefill while saving checkpoints.

        Leaves at least the final prompt token un-prefilled (`ready_pos <= len(prompt) - 1`)
        so Blood's `stream_start` / `decode` receives a non-empty suffix and produces the
        exact final hidden state for token 0.
        """
        plen = int(prompt_arr.size)
        if plen == 0:
            raise ValueError('empty prompt')

        if not enable_cache or self.max_bytes <= 0:
            if rt.gpu:
                assert rt.lib.ink_gpu_state_clear() == 1
            return dict(
                ready_pos=0,
                reused=0,
                snapshot_ms=0.0,
                prefill_s=0.0,
                prefilled=0,
                cache_hit=False,
                matched_snap=None,
            )

        t0 = time.perf_counter()
        entry, reused = self.find_longest(rt, prompt_arr)
        matched_key = entry.key if entry is not None else None
        if entry is not None and reused > 0:
            self.hits += 1
            self.saved_prefill_tokens += reused
            if rt.gpu:
                assert rt.lib.ink_gpu_snapshot_restore(entry.snap.snap_id) == 1
            snap_ms = 1000.0 * (time.perf_counter() - t0)
        else:
            self.misses += 1
            reused = 0
            if rt.gpu:
                assert rt.lib.ink_gpu_state_clear() == 1
            snap_ms = 1000.0 * (time.perf_counter() - t0)

        if not rt.gpu:
            # For CPU/fixture mode, return matched snapshot directly; optionally cache prompt[:-1].
            if reused == 0 and plen - 1 >= self.min_tokens:
                est = self._estimate_snap_bytes(rt, plen - 1)
                if est <= self.max_bytes:
                    t_pf = time.perf_counter()
                    snap = rt.snapshot(prompt_arr[:-1].tolist())
                    pf_s = time.perf_counter() - t_pf
                    if self.put_snapshot(prompt_arr[:-1], snap, protect_key=matched_key):
                        return dict(
                            ready_pos=plen - 1,
                            reused=0,
                            snapshot_ms=round(snap_ms, 3),
                            prefill_s=pf_s,
                            prefilled=plen - 1,
                            cache_hit=False,
                            matched_snap=snap,
                        )
            return dict(
                ready_pos=reused,
                reused=reused,
                snapshot_ms=round(snap_ms, 3),
                prefill_s=0.0,
                prefilled=0,
                cache_hit=reused > 0,
                matched_snap=entry.snap if entry is not None else None,
            )

        # GPU incremental split-invariant prefill prioritizing semantic boundaries over stride points.
        ckpts = self.select_checkpoints(
            reused,
            plen,
            boundaries=boundaries,
            fits=lambda c: self._estimate_snap_bytes(rt, c) <= self.max_bytes,
        )

        cur = reused
        prefilled = 0
        t_pf0 = time.perf_counter()
        for ckpt in ckpts:
            seg = np.ascontiguousarray(prompt_arr[cur:ckpt], dtype='uint32')
            if seg.size > 0:
                rt.call('gpu_prefill', cur, seg, rt.size)
                prefilled += int(seg.size)
                cur = ckpt
            key = _prefix_key(prompt_arr[:ckpt])
            if key in self._entries:
                self._entries.move_to_end(key)
                continue
            est = self._estimate_snap_bytes(rt, ckpt)
            if self._evict_for(est, protect_key=matched_key):
                try:
                    snap = rt.snapshot_current(prompt_arr[:ckpt])
                    self.put_snapshot(prompt_arr[:ckpt], snap, protect_key=matched_key)
                except RuntimeError:
                    # Out of VRAM headroom -> skip caching gracefully without failing the request.
                    break
        pf_s = time.perf_counter() - t_pf0
        return dict(
            ready_pos=cur,
            reused=reused,
            snapshot_ms=round(snap_ms, 3),
            prefill_s=pf_s,
            prefilled=prefilled,
            cache_hit=reused > 0,
            matched_snap=None,
        )

    def stats(self) -> dict:
        return dict(
            entries=len(self._entries),
            max_entries=self.max_entries,
            used_bytes=self._total_bytes,
            used_mib=round(self._total_bytes / 2**20, 2),
            max_bytes=self.max_bytes,
            max_mib=round(self.max_bytes / 2**20, 2),
            stride=self.stride,
            min_tokens=self.min_tokens,
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            saved_prefill_tokens=self.saved_prefill_tokens,
            cached_lengths=sorted(e.prefix_len for e in self._entries.values()),
        )
