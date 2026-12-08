"""Deterministic Byte-Level Byte-Pair Encoding (BPE) tokenizer from scratch.

Starts from all 256 raw byte values (0x00..0xFF) so any valid UTF-8 text
encodes and decodes losslessly with zero unknown-token failures. Supports
Unicode-aware pre-tokenization without third-party dependencies, trainable
merges with deterministic tie-breaking, special tokens, and JSON persistence.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>")

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'VE", "'M", "'LL", "'D")


def pretokenize_text(text: str) -> list[str]:
    """Split text into lossless chunks preventing cross-category BPE merges.

    Invariant: ``"".join(pretokenize_text(text)) == text`` for every string.
    """
    if not text:
        return []

    chunks: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]

        # Keep English contractions together (e.g., "don't" -> "don", "'t").
        matched_contraction = False
        for c in _CONTRACTIONS:
            if text.startswith(c, i):
                chunks.append(c)
                i += len(c)
                matched_contraction = True
                break
        if matched_contraction:
            continue

        # Newlines stay grouped separately from horizontal spaces.
        if ch in ("\r", "\n"):
            j = i + 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Attach a single leading space to an adjacent word or number, GPT-style,
        # while grouping multi-space indentation runs together.
        if ch == " ":
            if i + 1 < n and text[i + 1].isalpha():
                j = i + 2
                while j < n and text[j].isalpha():
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            if i + 1 < n and text[i + 1].isdigit():
                j = i + 2
                while j < n and text[j].isdigit():
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        if ch.isspace():
            j = i + 1
            while j < n and text[j].isspace() and text[j] not in ("\r", "\n", " "):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        if ch.isalpha():
            j = i + 1
            while j < n and text[j].isalpha():
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        if ch.isdigit():
            j = i + 1
            while j < n and text[j].isdigit():
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Punctuation / symbol / emoji run (single char or repeated punctuation).
        j = i + 1
        while (
            j < n
            and not text[j].isspace()
            and not text[j].isalpha()
            and not text[j].isdigit()
            and not text.startswith(_CONTRACTIONS, j)
        ):
            j += 1
        chunks.append(text[i:j])
        i = j

    return chunks


def _count_pairs(chunk_counts: list[tuple[list[int], int]]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for ids, freq in chunk_counts:
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += freq
    return counts


def _merge_pair_in_ids(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    if len(ids) < 2:
        return ids
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteLevelBPETokenizer:
    """Lossless UTF-8 Byte-Level BPE tokenizer with special token support."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        pretokenize: bool = True,
    ) -> None:
        self.pretokenize = pretokenize
        self.merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges.keys())
        }

        # 256 byte base tokens: IDs 0..255 map identically to byte values 0x00..0xFF.
        self._id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            if new_id != len(self._id_to_bytes):
                raise ValueError(
                    f"Merge token IDs must be contiguous starting at 256; got {new_id}"
                )
            self._id_to_bytes[new_id] = self._id_to_bytes[a] + self._id_to_bytes[b]

        self.special_tokens: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        next_id = 256 + len(self.merges)
        for tok in special_tokens:
            if not tok:
                raise ValueError("Special token string must be non-empty")
            if tok in self.special_tokens:
                raise ValueError(f"Duplicate special token: {tok!r}")
            self.special_tokens[tok] = next_id
            self.id_to_special[next_id] = tok
            next_id += 1

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def pad_token_id(self) -> int | None:
        return self.special_tokens.get("<|pad|>")

    @property
    def bos_token_id(self) -> int | None:
        return self.special_tokens.get("<|bos|>")

    @property
    def eos_token_id(self) -> int | None:
        return self.special_tokens.get("<|eos|>")

    @classmethod
    def train(
        cls,
        corpus: str | Iterable[str],
        vocab_size: int = 512,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        pretokenize: bool = True,
        min_pair_frequency: int = 2,
    ) -> ByteLevelBPETokenizer:
        """Train deterministic BPE merges on ``corpus`` up to ``vocab_size``."""
        min_vocab = 256 + len(special_tokens)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= 256 + len(special_tokens) ({min_vocab})"
            )

        texts = [corpus] if isinstance(corpus, str) else list(corpus)
        # Strip registered special tokens before counting merges so they are never merged.
        special_pattern = (
            re.compile("|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)))
            if special_tokens
            else None
        )

        chunk_freq: Counter[bytes] = Counter()
        for text in texts:
            segments = special_pattern.split(text) if special_pattern is not None else [text]
            for seg in segments:
                if not seg:
                    continue
                pieces = pretokenize_text(seg) if pretokenize else [seg]
                for piece in pieces:
                    chunk_freq[piece.encode("utf-8")] += 1

        chunk_counts: list[tuple[list[int], int]] = [
            (list(raw_bytes), freq) for raw_bytes, freq in sorted(chunk_freq.items())
        ]

        target_merges = vocab_size - min_vocab
        merges: dict[tuple[int, int], int] = {}

        for step in range(target_merges):
            pair_counts = _count_pairs(chunk_counts)
            if not pair_counts:
                break
            # Deterministic tie-breaking: highest frequency first, then lowest (a, b) tuple.
            best_pair, best_freq = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if best_freq < min_pair_frequency:
                break

            new_id = 256 + step
            merges[best_pair] = new_id
            chunk_counts = [
                (_merge_pair_in_ids(ids, best_pair, new_id), freq)
                for ids, freq in chunk_counts
            ]

        return cls(merges=merges, special_tokens=special_tokens, pretokenize=pretokenize)

    def _encode_chunk_bytes(self, raw: bytes) -> list[int]:
        ids = list(raw)
        if not self.merge_ranks or len(ids) < 2:
            return ids

        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank: int | None = None
            for pair in zip(ids, ids[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair_in_ids(ids, best_pair, self.merges[best_pair])
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        pieces = pretokenize_text(text) if self.pretokenize else [text]
        out: list[int] = []
        for piece in pieces:
            out.extend(self._encode_chunk_bytes(piece.encode("utf-8")))
        return out

    def encode(
        self,
        text: str,
        allowed_special: Sequence[str] | Literal["all", "none"] = "none",
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode ``text`` into integer token IDs."""
        ids: list[int] = []
        if add_bos:
            if self.bos_token_id is None:
                raise ValueError("add_bos=True requires '<|bos|>' in special_tokens")
            ids.append(self.bos_token_id)

        if allowed_special == "all":
            special_set = set(self.special_tokens.keys())
        elif allowed_special == "none":
            special_set = set()
        else:
            special_set = set(allowed_special)
            unknown = special_set - set(self.special_tokens.keys())
            if unknown:
                raise ValueError(f"Unregistered special tokens in allowed_special: {sorted(unknown)}")

        if not special_set:
            ids.extend(self._encode_ordinary(text))
        else:
            pattern = re.compile(
                "(" + "|".join(re.escape(t) for t in sorted(special_set, key=len, reverse=True)) + ")"
            )
            for part in pattern.split(text):
                if not part:
                    continue
                if part in special_set:
                    ids.append(self.special_tokens[part])
                else:
                    ids.extend(self._encode_ordinary(part))

        if add_eos:
            if self.eos_token_id is None:
                raise ValueError("add_eos=True requires '<|eos|>' in special_tokens")
            ids.append(self.eos_token_id)

        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode integer token IDs back into a UTF-8 string."""
        chunks: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                chunks.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tok_id in ids:
            if tok_id in self.id_to_special:
                flush_bytes()
                if not skip_special_tokens:
                    chunks.append(self.id_to_special[tok_id])
            elif tok_id in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tok_id])
            else:
                raise KeyError(f"Unknown token ID: {tok_id}")

        flush_bytes()
        return "".join(chunks)

    def token_to_display(self, tok_id: int) -> str:
        """Render a single token ID cleanly for Architecture Mode visualizations."""
        if tok_id in self.id_to_special:
            return self.id_to_special[tok_id]
        if tok_id in self._id_to_bytes:
            raw = self._id_to_bytes[tok_id]
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return "".join(f"\\x{b:02x}" for b in raw)
        raise KeyError(f"Unknown token ID: {tok_id}")

    def save(self, path: str | Path) -> Path:
        """Persist merges, special tokens, and settings as deterministic JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "type": "byte_level_bpe",
            "pretokenize": self.pretokenize,
            "merges": [
                [a, b, new_id] for (a, b), new_id in self.merges.items()
            ],
            "special_tokens": [
                tok for tok, _ in sorted(self.special_tokens.items(), key=lambda x: x[1])
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ByteLevelBPETokenizer:
        """Reload a saved tokenizer JSON file."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if payload.get("type") != "byte_level_bpe":
            raise ValueError(f"Unexpected tokenizer type: {payload.get('type')!r}")
        merges = {(int(a), int(b)): int(new_id) for a, b, new_id in payload["merges"]}
        return cls(
            merges=merges,
            special_tokens=payload["special_tokens"],
            pretokenize=bool(payload.get("pretokenize", True)),
        )
