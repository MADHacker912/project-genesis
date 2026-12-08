"""Comprehensive tests for Project Genesis's from-scratch Byte-Level BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from genesis.tokenizer.bpe import ByteLevelBPETokenizer, pretokenize_text


def test_pretokenize_is_lossless_across_unicode_and_whitespace() -> None:
    samples = [
        "",
        "Hello, world! It's 2026.",
        "   indented\n\nmultiple   spaces\tand\ttabs",
        "café naïve résumé — 🚀🧠✨ 日本語",
        "def f(x): return x + 1  # don't break",
    ]
    for sample in samples:
        chunks = pretokenize_text(sample)
        assert "".join(chunks) == sample


def test_base_256_bytes_and_lossless_utf8_round_trip() -> None:
    # Untrained tokenizer still has exact 256 byte base tokens + 3 defaults.
    tok = ByteLevelBPETokenizer()
    assert tok.vocab_size == 259

    test_strings = [
        "",
        "Hello world!",
        "Line 1\nLine 2\r\n\tTabbed   spaces",
        "Accents: café, naïve, Zürich, piñata",
        "Non-Latin: 東京, Москва, القاهرة, 한국어",
        "Emojis & symbols: 🤖🧠🔥 ∫∑≠≤≥",
    ]
    for s in test_strings:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        # Ensure strict UTF-8 round-trip works byte-for-byte.
        assert tok.decode(ids).encode("utf-8") == s.encode("utf-8")


def test_deterministic_bpe_training_and_compression() -> None:
    corpus = (
        "the cat sat on the mat. "
        "the cat saw the rat on the mat. "
        "the rat ran from the cat on the mat. "
    ) * 4

    tok_a = ByteLevelBPETokenizer.train(corpus, vocab_size=300)
    tok_b = ByteLevelBPETokenizer.train(corpus, vocab_size=300)

    assert tok_a.merges == tok_b.merges
    assert tok_a.special_tokens == tok_b.special_tokens
    assert tok_a.vocab_size == tok_b.vocab_size
    assert tok_a.vocab_size <= 300

    sample = "the cat sat on the mat with a rat!"
    raw_bytes_len = len(sample.encode("utf-8"))
    ids_a = tok_a.encode(sample)
    ids_b = tok_b.encode(sample)
    assert ids_a == ids_b
    assert len(ids_a) < raw_bytes_len  # Merges genuinely compress frequent subwords.
    assert tok_a.decode(ids_a) == sample


def test_special_tokens_encoding_decoding_and_boundary_safety() -> None:
    corpus = "alpha beta gamma alpha beta gamma <|eos|> " * 3
    tok = ByteLevelBPETokenizer.train(
        corpus,
        vocab_size=280,
        special_tokens=("<|pad|>", "<|bos|>", "<|eos|>"),
    )

    text = "<|bos|>alpha beta<|eos|>"
    # When allowed_special="all", special tokens map directly to single reserved IDs.
    ids_special = tok.encode(text, allowed_special="all")
    assert ids_special[0] == tok.bos_token_id
    assert ids_special[-1] == tok.eos_token_id
    assert tok.decode(ids_special) == text
    assert tok.decode(ids_special, skip_special_tokens=True) == "alpha beta"

    # When allowed_special="none", special token text is encoded safely as ordinary bytes.
    ids_literal = tok.encode(text, allowed_special="none")
    assert tok.bos_token_id not in ids_literal
    assert tok.eos_token_id not in ids_literal
    assert tok.decode(ids_literal) == text

    # Explicit add_bos / add_eos flags.
    ids_wrapped = tok.encode("alpha", add_bos=True, add_eos=True)
    assert ids_wrapped[0] == tok.bos_token_id
    assert ids_wrapped[-1] == tok.eos_token_id
    assert tok.decode(ids_wrapped, skip_special_tokens=True) == "alpha"


def test_save_and_reload_exact_parity(tmp_path: Path) -> None:
    corpus = "Genesis learns patterns step by step. Step by step, Genesis learns. " * 3
    tok = ByteLevelBPETokenizer.train(corpus, vocab_size=295)
    save_file = tmp_path / "tokenizer.json"
    tok.save(save_file)

    reloaded = ByteLevelBPETokenizer.load(save_file)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.merges == tok.merges
    assert reloaded.special_tokens == tok.special_tokens

    probe = "<|bos|>Genesis learns patterns step by step 🚀!<|eos|>"
    assert reloaded.encode(probe, allowed_special="all") == tok.encode(
        probe, allowed_special="all"
    )
    assert reloaded.decode(reloaded.encode(probe, allowed_special="all")) == probe


def test_vocab_size_validation() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        ByteLevelBPETokenizer.train("hello", vocab_size=200)
