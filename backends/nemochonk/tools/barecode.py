"""Build Tekken v15 fence-suppression token metadata table for Blood bare-code decoding."""
import base64, json
from pathlib import Path
import numpy as np
from checkpoint import VOCAB, fingerprint

FENCE_HAS_TRIPLE = 1
FENCE_LEAD_CHAR = 2
FENCE_STARTS_BT1 = 4
FENCE_STARTS_BT2 = 8
FENCE_STARTS_TL1 = 16
FENCE_STARTS_TL2 = 32
FENCE_ONLY_WS = 64
FENCE_BAD_CTRL = 128
FENCE_ALL_BT = 1 << 12
FENCE_ALL_TL = 1 << 13
FENCE_CTRL_OPEN = 1 << 14
FENCE_LEAD_WRAPPER = 1 << 15

WS_BYTES = b' \t\r\n'
# Valid bare-code first non-whitespace byte: lowercase language keywords/identifiers
# (def, pub, fn, function, async, const, let, import, class, ...) plus comments/attributes/decorators/IIFE/'use strict'.
# Blocks Markdown fences (` ~), JSON ({ [ "), XML (<), Markdown bullets/quotes (- * >),
# and capitalized English prose openers ("Here...", "I ...", "Sure...") before code starts.
VALID_CODE_START_BYTES = frozenset(
    list(range(0x61, 0x7B))  # a-z
    + [ord('_'), ord('#'), ord('/'), ord('@'), ord('('), ord("'")]
)
TEKKEN_SHA256 = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'

def token_meta_bits(raw: bytes) -> int:
    if not raw:
        return 0
    bits = 0
    if b'```' in raw or b'~~~' in raw:
        bits |= FENCE_HAS_TRIPLE
    stripped = raw.lstrip(WS_BYTES)
    if not stripped:
        bits |= FENCE_ONLY_WS
    elif stripped[0] in (0x60, 0x7e):  # '`' or '~'
        bits |= FENCE_LEAD_CHAR
    elif stripped[0] not in VALID_CODE_START_BYTES:
        bits |= FENCE_LEAD_WRAPPER
    if raw.startswith(b'`'):
        bits |= FENCE_STARTS_BT1
    if raw.startswith(b'``'):
        bits |= FENCE_STARTS_BT2
    if raw.startswith(b'~'):
        bits |= FENCE_STARTS_TL1
    if raw.startswith(b'~~'):
        bits |= FENCE_STARTS_TL2
    end_bt = 0
    i = len(raw) - 1
    while i >= 0 and raw[i] == 0x60 and end_bt < 2:
        end_bt += 1
        i -= 1
    end_tl = 0
    i = len(raw) - 1
    while i >= 0 and raw[i] == 0x7e and end_tl < 2:
        end_tl += 1
        i -= 1
    bits |= (end_bt & 3) << 8
    bits |= (end_tl & 3) << 10
    if all(b == 0x60 for b in raw):
        bits |= FENCE_ALL_BT
    if all(b == 0x7e for b in raw):
        bits |= FENCE_ALL_TL
    return bits

def build_vocab_meta(tekken_path) -> np.ndarray:
    path = Path(tekken_path)
    if fingerprint(path) != TEKKEN_SHA256:
        raise ValueError(f'Unexpected Tekken tokenizer: {path}')
    data = json.loads(path.read_bytes())
    table = np.zeros(VOCAB, dtype='uint32')
    # Control/special tokens < 1000: allow EOS (2) always; allow OPEN (34) only
    # when entering thinking at position 0 in natural mode; mask all others in answer.
    for tid in range(1000):
        if tid == 2:
            table[tid] = 0
        elif tid == 34:
            table[tid] = FENCE_CTRL_OPEN
        else:
            table[tid] = FENCE_BAD_CTRL
    for entry in data['vocab']:
        tid = int(entry['rank']) + 1000
        if not (1000 <= tid < VOCAB):
            raise ValueError(f'Token ID out of range: {tid}')
        raw = base64.b64decode(entry['token_bytes'])
        table[tid] = token_meta_bits(raw)
    table.setflags(write=False)
    return table

def build_draft_shortlist(tekken_path, max_vocab: int = 65536) -> np.ndarray:
    """Build a frequency-ordered control + pure-ASCII Tekken v15 shortlist for fast MTP drafting.

    Speculative decoding stays 100% mathematically lossless because the main model always
    verifies against the full 262,144-token vocabulary and Blood's exact bare-code FSA.
    """
    path = Path(tekken_path)
    if fingerprint(path) != TEKKEN_SHA256:
        raise ValueError(f'Unexpected Tekken tokenizer: {path}')
    if max_vocab <= 0:
        return np.zeros(0, dtype='uint32')
    data = json.loads(path.read_bytes())
    chosen = list(range(min(1000, max_vocab)))
    if len(chosen) < max_vocab:
        # Sort by rank (BPE merge priority = frequency order) and select pure-ASCII tokens.
        for entry in sorted(data['vocab'], key=lambda e: int(e['rank'])):
            tid = int(entry['rank']) + 1000
            raw = base64.b64decode(entry['token_bytes'])
            if raw and all(9 <= b <= 126 for b in raw):
                chosen.append(tid)
                if len(chosen) >= max_vocab:
                    break
    arr = np.array(chosen, dtype='uint32', order='C')
    arr.setflags(write=False)
    return arr

def meta_summary(table: np.ndarray) -> dict:
    return {
        'vocab': int(table.size),
        'has_triple': int(np.count_nonzero(table & FENCE_HAS_TRIPLE)),
        'lead_char': int(np.count_nonzero(table & FENCE_LEAD_CHAR)),
        'lead_wrapper': int(np.count_nonzero(table & FENCE_LEAD_WRAPPER)),
        'bad_ctrl': int(np.count_nonzero(table & FENCE_BAD_CTRL)),
        'ctrl_open': int(np.count_nonzero(table & FENCE_CTRL_OPEN)),
        'starts_bt1': int(np.count_nonzero(table & FENCE_STARTS_BT1)),
        'starts_bt2': int(np.count_nonzero(table & FENCE_STARTS_BT2)),
        'starts_tl1': int(np.count_nonzero(table & FENCE_STARTS_TL1)),
        'starts_tl2': int(np.count_nonzero(table & FENCE_STARTS_TL2)),
        'only_ws': int(np.count_nonzero(table & FENCE_ONLY_WS)),
        'all_bt': int(np.count_nonzero(table & FENCE_ALL_BT)),
        'all_tl': int(np.count_nonzero(table & FENCE_ALL_TL)),
    }
