"""Leak-free document dataset handling, deterministic splitting, and statistics."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from genesis.tokenizer.bpe import ByteLevelBPETokenizer


class DataLeakageError(ValueError):
    """Raised when overlap or leakage is detected across train/val/test splits."""


def sha256_text(text: str) -> str:
    """Return deterministic SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_ids(ids: Sequence[int] | np.ndarray) -> str:
    """Return deterministic SHA-256 hex digest of an integer token sequence."""
    arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _normalize_doc(doc: str) -> str:
    return " ".join(doc.strip().lower().split())


def deduplicate_documents(
    docs: Sequence[str],
    normalize: bool = True,
) -> list[str]:
    """Return unique non-empty documents preserving first-seen deterministic order."""
    seen: set[str] = set()
    unique: list[str] = []
    for doc in docs:
        stripped = doc.strip()
        if not stripped:
            continue
        key = _normalize_doc(stripped) if normalize else stripped
        if key not in seen:
            seen.add(key)
            unique.append(stripped)
    return unique


def assert_no_data_leakage(
    train_docs: Sequence[str],
    val_docs: Sequence[str],
    test_docs: Sequence[str] = (),
    check_normalized: bool = True,
) -> None:
    """Verify strictly zero shared documents between training, validation, and test splits."""
    norm_fn = _normalize_doc if check_normalized else (lambda s: s.strip())
    train_keys = {norm_fn(d) for d in train_docs if d.strip()}
    val_keys = {norm_fn(d) for d in val_docs if d.strip()}
    test_keys = {norm_fn(d) for d in test_docs if d.strip()}

    tv_overlap = train_keys & val_keys
    if tv_overlap:
        sample = sorted(tv_overlap)[0][:80]
        raise DataLeakageError(
            f"Train/validation data leakage detected ({len(tv_overlap)} overlapping doc(s), e.g. {sample!r})"
        )

    tt_overlap = train_keys & test_keys
    if tt_overlap:
        sample = sorted(tt_overlap)[0][:80]
        raise DataLeakageError(
            f"Train/test data leakage detected ({len(tt_overlap)} overlapping doc(s), e.g. {sample!r})"
        )

    vt_overlap = val_keys & test_keys
    if vt_overlap:
        sample = sorted(vt_overlap)[0][:80]
        raise DataLeakageError(
            f"Validation/test data leakage detected ({len(vt_overlap)} overlapping doc(s), e.g. {sample!r})"
        )


@dataclass(frozen=True)
class DatasetSplit:
    """Immutable, hash-tracked, leak-checked document dataset split."""

    dataset_id: str
    train_docs: tuple[str, ...]
    val_docs: tuple[str, ...]
    test_docs: tuple[str, ...]
    seed: int
    split_ratios: tuple[float, float, float]
    dataset_hash: str
    train_hash: str
    val_hash: str
    test_hash: str
    probe_prompt: str = "<|bos|>the"

    @property
    def train_text(self) -> str:
        return "\n".join(self.train_docs) + ("\n" if self.train_docs else "")

    @property
    def val_text(self) -> str:
        return "\n".join(self.val_docs) + ("\n" if self.val_docs else "")

    @property
    def test_text(self) -> str:
        return "\n".join(self.test_docs) + ("\n" if self.test_docs else "")

    def assert_no_leakage(self, check_normalized: bool = True) -> None:
        assert_no_data_leakage(
            self.train_docs,
            self.val_docs,
            self.test_docs,
            check_normalized=check_normalized,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "seed": self.seed,
            "split_ratios": list(self.split_ratios),
            "counts": {
                "train_docs": len(self.train_docs),
                "val_docs": len(self.val_docs),
                "test_docs": len(self.test_docs),
            },
            "hashes": {
                "dataset_sha256": self.dataset_hash,
                "train_sha256": self.train_hash,
                "val_sha256": self.val_hash,
                "test_sha256": self.test_hash,
            },
            "probe_prompt": self.probe_prompt,
        }


def _make_split(
    dataset_id: str,
    train_docs: Sequence[str],
    val_docs: Sequence[str],
    test_docs: Sequence[str],
    seed: int,
    split_ratios: tuple[float, float, float],
    probe_prompt: str = "<|bos|>the",
    check_normalized: bool = True,
) -> DatasetSplit:
    tr = tuple(d.strip() for d in train_docs if d.strip())
    va = tuple(d.strip() for d in val_docs if d.strip())
    te = tuple(d.strip() for d in test_docs if d.strip())
    assert_no_data_leakage(tr, va, te, check_normalized=check_normalized)

    tr_hash = sha256_text("\n".join(tr))
    va_hash = sha256_text("\n".join(va))
    te_hash = sha256_text("\n".join(te))
    combined_hash = sha256_text(f"{dataset_id}|{seed}|{tr_hash}|{va_hash}|{te_hash}")
    return DatasetSplit(
        dataset_id=dataset_id,
        train_docs=tr,
        val_docs=va,
        test_docs=te,
        seed=seed,
        split_ratios=split_ratios,
        dataset_hash=combined_hash,
        train_hash=tr_hash,
        val_hash=va_hash,
        test_hash=te_hash,
        probe_prompt=probe_prompt,
    )


def split_documents(
    docs: Sequence[str],
    dataset_id: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    deduplicate: bool = True,
    probe_prompt: str = "<|bos|>the",
) -> DatasetSplit:
    """Deterministically shuffle, deduplicate, and split documents before tokenization/windowing."""
    total_frac = train_frac + val_frac + test_frac
    if abs(total_frac - 1.0) > 1e-6 or min(train_frac, val_frac, test_frac) <= 0.0:
        raise ValueError(
            f"Split fractions must be > 0 and sum to 1.0, got {(train_frac, val_frac, test_frac)}"
        )

    cleaned = deduplicate_documents(docs, normalize=True) if deduplicate else [
        d.strip() for d in docs if d.strip()
    ]
    if len(cleaned) < 3:
        raise ValueError(f"Need at least 3 non-empty documents to split cleanly, got {len(cleaned)}")

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(cleaned))
    shuffled = [cleaned[int(idx)] for idx in perm]

    n = len(shuffled)
    n_val = max(1, int(round(n * val_frac)))
    n_test = max(1, int(round(n * test_frac)))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test

    train_docs = shuffled[:n_train]
    val_docs = shuffled[n_train : n_train + n_val]
    test_docs = shuffled[n_train + n_val :]

    return _make_split(
        dataset_id=dataset_id,
        train_docs=train_docs,
        val_docs=val_docs,
        test_docs=test_docs,
        seed=seed,
        split_ratios=(round(n_train / n, 4), round(n_val / n, 4), round(n_test / n, 4)),
        probe_prompt=probe_prompt,
        check_normalized=deduplicate,
    )


def encode_split_documents(
    docs: Sequence[str],
    tokenizer: ByteLevelBPETokenizer,
    allowed_special: str = "all",
    add_bos: bool = False,
    add_eos: bool = False,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Encode documents separately (no cross-document sequence bleeding) plus flat stream."""
    doc_arrays: list[np.ndarray] = []
    for doc in docs:
        ids = tokenizer.encode(
            doc,
            allowed_special=allowed_special,
            add_bos=add_bos,
            add_eos=add_eos,
        )
        if len(ids) >= 2:
            doc_arrays.append(np.asarray(ids, dtype=np.int64))
    flat = np.concatenate(doc_arrays) if doc_arrays else np.empty((0,), dtype=np.int64)
    return doc_arrays, flat


@dataclass(frozen=True)
class DatasetStats:
    """Quantitative statistics and leakage/coverage audit for a DatasetSplit."""

    dataset_id: str
    vocab_size: int
    train_docs_total: int
    train_docs_unique: int
    val_docs_total: int
    val_docs_unique: int
    test_docs_total: int
    test_docs_unique: int
    train_tokens: int
    val_tokens: int
    test_tokens: int
    train_unique_tokens: int
    active_vocab_ratio: float
    val_unseen_tokens: tuple[int, ...]
    test_unseen_tokens: tuple[int, ...]
    val_unseen_bigram_rate: float
    test_unseen_bigram_rate: float
    mean_train_doc_tokens: float
    min_train_doc_tokens: int
    max_train_doc_tokens: int
    leak_free: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unseen_bigram_rate(
    eval_docs: Sequence[np.ndarray],
    train_bigrams: set[tuple[int, int]],
) -> float:
    total = 0
    unseen = 0
    for arr in eval_docs:
        ids = arr.tolist()
        for pair in zip(ids, ids[1:]):
            total += 1
            if pair not in train_bigrams:
                unseen += 1
    return round(float(unseen) / total, 6) if total > 0 else 0.0


def compute_dataset_statistics(
    split: DatasetSplit,
    tokenizer: ByteLevelBPETokenizer,
) -> DatasetStats:
    """Compute token counts, duplication factor, unseen n-gram rates, and leakage check."""
    leak_free = True
    try:
        split.assert_no_leakage(check_normalized=True)
    except DataLeakageError:
        leak_free = False

    tr_docs, tr_flat = encode_split_documents(split.train_docs, tokenizer)
    va_docs, va_flat = encode_split_documents(split.val_docs, tokenizer)
    te_docs, te_flat = encode_split_documents(split.test_docs, tokenizer)

    tr_vocab = set(int(x) for x in tr_flat.tolist())
    va_vocab = set(int(x) for x in va_flat.tolist())
    te_vocab = set(int(x) for x in te_flat.tolist())

    train_bigrams: set[tuple[int, int]] = set()
    for arr in tr_docs:
        ids = arr.tolist()
        train_bigrams.update(zip(ids, ids[1:]))

    doc_lens = [len(arr) for arr in tr_docs]
    mean_len = float(np.mean(doc_lens)) if doc_lens else 0.0
    min_len = int(min(doc_lens)) if doc_lens else 0
    max_len = int(max(doc_lens)) if doc_lens else 0

    return DatasetStats(
        dataset_id=split.dataset_id,
        vocab_size=tokenizer.vocab_size,
        train_docs_total=len(split.train_docs),
        train_docs_unique=len(deduplicate_documents(split.train_docs, normalize=True)),
        val_docs_total=len(split.val_docs),
        val_docs_unique=len(deduplicate_documents(split.val_docs, normalize=True)),
        test_docs_total=len(split.test_docs),
        test_docs_unique=len(deduplicate_documents(split.test_docs, normalize=True)),
        train_tokens=int(len(tr_flat)),
        val_tokens=int(len(va_flat)),
        test_tokens=int(len(te_flat)),
        train_unique_tokens=len(tr_vocab),
        active_vocab_ratio=round(len(tr_vocab) / max(1, tokenizer.vocab_size), 6),
        val_unseen_tokens=tuple(sorted(va_vocab - tr_vocab)),
        test_unseen_tokens=tuple(sorted(te_vocab - tr_vocab)),
        val_unseen_bigram_rate=_unseen_bigram_rate(va_docs, train_bigrams),
        test_unseen_bigram_rate=_unseen_bigram_rate(te_docs, train_bigrams),
        mean_train_doc_tokens=round(mean_len, 2),
        min_train_doc_tokens=min_len,
        max_train_doc_tokens=max_len,
        leak_free=leak_free,
    )


def build_compositional_stories_split(
    seed: int = 42,
    n_docs: int = 360,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> DatasetSplit:
    """Build a diverse, zero-duplication compositional English corpus for Phase 3 tests.

    All lexical tokens appear naturally in diverse combinations, while full documents are
    deduplicated and split BEFORE tokenization or sliding-window sequence creation.
    """
    subjects = [
        ("cat", "stepped", "softly"),
        ("dog", "dashed", "quickly"),
        ("fox", "leaped", "briskly"),
        ("owl", "glided", "silently"),
        ("bear", "walked", "steadily"),
        ("deer", "paused", "quietly"),
        ("hare", "turned", "sharply"),
        ("wren", "fluttered", "lightly"),
    ]
    adjectives = ["small", "warm", "bright", "calm", "young", "swift"]
    locations = [
        "over the mossy log near the clear stream",
        "beside the tall oak tree under the dark sky",
        "along the stony path toward the warm cabin",
        "across the green hill before the mist cleared",
        "around the quiet pond behind the stone wall",
        "past the cedar gate beside the silver river",
    ]
    outcomes = [
        "and watched the silver moon rise above the pines.",
        "while bright birds sang a gentle song at dawn.",
        "as soft wind carried cool rain across the grass.",
        "before golden daylight warmed the sleepy forest.",
        "and found fresh water shining beside the reeds.",
        "while tiny stars faded slowly into morning light.",
    ]

    rng = np.random.Generator(np.random.PCG64(seed))
    candidates: list[str] = []
    seen: set[str] = set()
    all_combos = [
        f"<|bos|>the {adj} {subj} {verb} {manner} {loc} {out}<|eos|>"
        for subj, verb, manner in subjects
        for adj in adjectives
        for loc in locations
        for out in outcomes
    ]
    perm = rng.permutation(len(all_combos))
    target = min(n_docs, len(all_combos))
    for idx in perm[:target]:
        doc = all_combos[int(idx)]
        key = _normalize_doc(doc)
        if key not in seen:
            seen.add(key)
            candidates.append(doc)

    return split_documents(
        candidates,
        dataset_id=f"compositional_stories_n{target}",
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        deduplicate=True,
        probe_prompt="<|bos|>the small cat",
    )
