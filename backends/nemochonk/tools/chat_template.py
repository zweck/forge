"""Tekken v15 multi-turn chat templating, incremental UTF-8 detokenization, and stop filtering."""
from __future__ import annotations

import base64
import codecs
import json
from pathlib import Path
from typing import Iterable, Sequence

import tiktoken

from checkpoint import VOCAB, fingerprint

TEKKEN_SHA256 = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'

# Tekken v15 control token IDs
TOK_BOS = 1
TOK_EOS = 2
TOK_INST = 3
TOK_INST_END = 4
TOK_SYS = 17
TOK_SYS_END = 18
TOK_THINK = 34
TOK_THINK_END = 35
TOK_SETTINGS = 36
TOK_SETTINGS_END = 37


class TekkenCodec:
    """Pinned Tekken v15 encoder/decoder matching TensorFold /v1/tokenize bit-for-bit."""

    def __init__(self, tekken_path: str | Path):
        path = Path(tekken_path)
        if fingerprint(path) != TEKKEN_SHA256:
            raise ValueError(f'Unexpected Tekken v15 tokenizer: {path}')
        data = json.loads(path.read_bytes())
        ranks: dict[bytes, int] = {}
        id_to_bytes: list[bytes] = [b''] * VOCAB
        for entry in data['vocab']:
            rank = int(entry['rank'])
            raw = base64.b64decode(entry['token_bytes'])
            ranks[raw] = rank
            id_to_bytes[rank + 1000] = raw
        self.enc = tiktoken.Encoding(
            'v15',
            pat_str=data['config']['pattern'],
            mergeable_ranks=ranks,
            special_tokens={},
        )
        self.id_to_bytes = id_to_bytes
        self.path = path

    def encode_text(self, text: str) -> list[int]:
        if not text:
            return []
        return [t + 1000 for t in self.enc.encode_ordinary(text)]

    def decode_tokens(self, tokens: Iterable[int]) -> str:
        buf = bytearray()
        for tid in tokens:
            t = int(tid)
            if 1000 <= t < VOCAB:
                buf.extend(self.id_to_bytes[t])
        return buf.decode('utf-8', errors='replace')

    def token_bytes(self, tid: int) -> bytes:
        if 1000 <= tid < VOCAB:
            return self.id_to_bytes[tid]
        return b''

    def format_chat(
        self,
        messages: Sequence[dict],
        *,
        reasoning_effort: str | None = 'high',
        enable_thinking: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Format OpenAI-style chat messages into Tekken v15 token IDs and semantic prefix boundaries.

        Returns `(tokens, boundaries)` where `boundaries` are sorted token offsets strictly inside
        `(0, len(tokens))` corresponding to system-prompt and turn-end prefix-cache breakpoints.
        """
        if not messages:
            raise ValueError('messages must be non-empty')

        def extract_text(content) -> str:
            if content is None:
                return ''
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict) and item.get('type') == 'text':
                        parts.append(str(item.get('text', '')))
                return ''.join(parts)
            raise ValueError(f'Unsupported message content type: {type(content).__name__}')

        sys_parts: list[str] = []
        turns: list[tuple[str, str, str]] = []  # (role, content, reasoning)
        for msg in messages:
            role = str(msg.get('role', '')).strip().lower()
            content = extract_text(msg.get('content'))
            reasoning = extract_text(msg.get('reasoning_content'))
            if role in ('system', 'developer'):
                if content:
                    sys_parts.append(content)
            elif role in ('user', 'assistant', 'tool'):
                turns.append((role, content, reasoning))
            else:
                raise ValueError(f'Unsupported message role: {role!r}')

        if not turns:
            raise ValueError('messages must contain at least one user turn')

        tokens: list[int] = [TOK_BOS]
        boundaries: list[int] = []

        if sys_parts:
            sys_text = '\n\n'.join(sys_parts)
            tokens.append(TOK_SYS)
            tokens.extend(self.encode_text(sys_text))
            tokens.append(TOK_SYS_END)
            boundaries.append(len(tokens))

        eff = None if reasoning_effort is None else str(reasoning_effort).strip().lower()
        if eff in ('low', 'medium', 'high'):
            settings_json = json.dumps({'reasoning_effort': eff})
            tokens.append(TOK_SETTINGS)
            tokens.extend(self.encode_text(settings_json))
            tokens.append(TOK_SETTINGS_END)
            boundaries.append(len(tokens))
        elif eff not in (None, '', 'none', 'off', 'false'):
            raise ValueError(f'Unsupported reasoning_effort: {reasoning_effort!r}')

        for idx, (role, content, reasoning) in enumerate(turns):
            if role in ('user', 'tool'):
                tokens.append(TOK_INST)
                tokens.extend(self.encode_text(content))
                tokens.append(TOK_INST_END)
                if idx + 1 < len(turns):
                    boundaries.append(len(tokens))
            elif role == 'assistant':
                if reasoning and enable_thinking:
                    tokens.append(TOK_THINK)
                    tokens.extend(self.encode_text(reasoning))
                    tokens.append(TOK_THINK_END)
                tokens.extend(self.encode_text(content))
                tokens.append(TOK_EOS)
                if idx + 1 < len(turns):
                    boundaries.append(len(tokens))

        # Deduplicate and keep strictly inside (0, len(tokens)).
        clean_bounds = sorted({b for b in boundaries if 0 < b < len(tokens)})
        return tokens, clean_bounds


class IncrementalTokenDecoder:
    """UTF-8-safe incremental detokenizer for streaming Tekken v15 tokens."""

    def __init__(self, codec: TekkenCodec):
        self._codec = codec
        self._dec = codecs.getincrementaldecoder('utf-8')('replace')

    def push(self, tid: int) -> str:
        raw = self._codec.token_bytes(tid)
        if not raw:
            return ''
        return self._dec.decode(raw, final=False)

    def flush(self) -> str:
        return self._dec.decode(b'', final=True)


class StopSequenceFilter:
    """Streaming stop-sequence detector with minimal tail lookahead."""

    def __init__(self, stops: Sequence[str] | None):
        clean = [s for s in (stops or []) if isinstance(s, str) and len(s) > 0]
        self.stops = clean
        self._max_len = max((len(s) for s in clean), default=0)
        self._buf = ''
        self.stopped = False
        self.matched_stop: str | None = None

    def push(self, text: str) -> str:
        if self.stopped or not text:
            return ''
        if not self.stops:
            return text
        self._buf += text
        # Find earliest stop match in buffered text.
        best_pos = -1
        best_stop = None
        for s in self.stops:
            pos = self._buf.find(s)
            if pos != -1 and (best_pos == -1 or pos < best_pos):
                best_pos = pos
                best_stop = s
        if best_pos != -1:
            emit = self._buf[:best_pos]
            self._buf = ''
            self.stopped = True
            self.matched_stop = best_stop
            return emit
        keep = self._max_len - 1
        if keep <= 0 or len(self._buf) <= keep:
            return ''
        emit = self._buf[:-keep]
        self._buf = self._buf[-keep:]
        return emit

    def flush(self) -> str:
        if self.stopped:
            self._buf = ''
            return ''
        emit = self._buf
        self._buf = ''
        return emit
