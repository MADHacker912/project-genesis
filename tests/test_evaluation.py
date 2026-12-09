"""Independent unit and integration tests for Phase 3 evaluation engine and leakage prevention."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from genesis.autograd.tensor import Tensor, is_grad_enabled, no_grad
from genesis.evaluation import (
    DataLeakageError,
    assert_no_data_leakage,
    build_compositional_stories_split,
    compute_dataset_statistics,
    cross_entropy_from_logits,
    deduplicate_documents,
    encode_split_documents,
    evaluate_documents,
    evaluate_model_on_split,
    evaluate_token_stream,
    analyze_sequence_lengths,
    perplexity_from_loss,
    split_documents,
    token_accuracy,
    top_k_accuracy,
)
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def test_metrics_mathematical_correctness_and_numerical_stability() -> None:
    # Exact hand-computed logits for 3 examples, 4 classes:
    logits = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],  # target 0 -> top-1 correct
            [0.0, 3.0, 1.0, 0.0],  # target 2 -> top-5 correct, top-1 miss
            [1000.0, 999.0, 998.0, 997.0],  # target 0 -> extreme magnitude stability check
        ],
        dtype=np.float32,
    )
    targets = np.array([0, 2, 0], dtype=np.int64)

    ce = cross_entropy_from_logits(logits, targets)
    # Row 0: -ln(e^2 / (e^2 + 3))
    e0 = -math.log(math.exp(2.0) / (math.exp(2.0) + 3.0))
    # Row 1: -ln(e^1 / (e^3 + e^1 + 2))
    e1 = -math.log(math.exp(1.0) / (math.exp(3.0) + math.exp(1.0) + 2.0))
    # Row 2: shifted by 1000 -> -ln(1 / (1 + e^-1 + e^-2 + e^-3))
    e2 = -math.log(1.0 / (1.0 + math.exp(-1.0) + math.exp(-2.0) + math.exp(-3.0)))
    expected = (e0 + e1 + e2) / 3.0

    assert math.isclose(ce, expected, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(perplexity_from_loss(ce), math.exp(expected), rel_tol=1e-6)
    assert math.isclose(perplexity_from_loss(math.log(7.5)), 7.5, rel_tol=1e-9)
    assert math.isclose(token_accuracy(logits, targets), 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(top_k_accuracy(logits, targets, k=2), 1.0, rel_tol=1e-9)

    # Ignore-index masking excludes padded position completely.
    logits_pad = np.vstack([logits, np.array([[0.0, 0.0, 0.0, 50.0]], dtype=np.float32)])
    targets_pad = np.array([0, 2, 0, -100], dtype=np.int64)
    assert math.isclose(cross_entropy_from_logits(logits_pad, targets_pad, ignore_index=-100), expected, rel_tol=1e-6)


def test_dataset_splitting_before_windowing_and_leakage_detection() -> None:
    docs = [f"<|bos|>story number {i} in forest valley.<|eos|>" for i in range(40)]
    # Add whitespace/case duplicate that deduplication must collapse:
    docs_with_dup = docs + ["  <|bos|>Story Number 0 IN Forest Valley.<|eos|>  "]
    deduped = deduplicate_documents(docs_with_dup, normalize=True)
    assert len(deduped) == 40

    split1 = split_documents(docs_with_dup, dataset_id="forest_v1", seed=123)
    split2 = split_documents(docs_with_dup, dataset_id="forest_v1", seed=123)
    assert split1.dataset_hash == split2.dataset_hash
    assert len(split1.train_docs) + len(split1.val_docs) + len(split1.test_docs) == 40
    split1.assert_no_leakage()

    # Deliberately injecting overlap (even with altered whitespace/case) MUST raise DataLeakageError.
    leaked_doc = "   " + split1.train_docs[0].upper() + "  "
    with pytest.raises(DataLeakageError):
        assert_no_data_leakage(split1.train_docs, [leaked_doc], split1.test_docs)
    with pytest.raises(DataLeakageError):
        assert_no_data_leakage(split1.train_docs, split1.val_docs, [split1.val_docs[0]])


def test_no_grad_context_and_exact_document_evaluation_parity() -> None:
    split = build_compositional_stories_split(seed=7, n_docs=48)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=320)
    cfg = TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=80, d_model=32, n_layers=1, n_heads=2, seed=19)
    model = DecoderOnlyTransformer(cfg)

    val_docs, val_flat = encode_split_documents(split.val_docs, tok)
    assert is_grad_enabled() is True
    with no_grad():
        assert is_grad_enabled() is False
        sample_x = val_docs[0][: min(len(val_docs[0]) - 1, 24)][None, :]
        out_ng = model.forward(sample_x)
        assert out_ng.requires_grad is False
        assert out_ng.grad is None
    assert is_grad_enabled() is True

    # Autograd still works normally outside no_grad:
    x = Tensor(np.array([[1.0, 2.0]], dtype=np.float32), requires_grad=True)
    (x * 3.0).sum().backward()
    assert x.grad is not None and np.allclose(x.grad, 3.0)

    # Compare evaluate_documents against manual single-document loop (no cross-document mixing):
    manual_nll = 0.0
    manual_toks = 0
    manual_corr = 0
    for doc in val_docs:
        assert len(doc) <= cfg.max_seq_len + 1
        logits = model.forward(doc[:-1][None, :]).data[0].astype(np.float64)
        tgt = doc[1:]
        manual_toks += len(tgt)
        manual_corr += int(np.sum(np.argmax(logits, axis=-1) == tgt))
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_p = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        manual_nll += float(-np.sum(log_p[np.arange(len(tgt)), tgt]))

    eval_res = evaluate_documents(model, val_docs, batch_size=3, split_name="val")
    assert eval_res.num_documents == len(val_docs)
    assert eval_res.num_tokens == manual_toks
    assert math.isclose(eval_res.loss, manual_nll / manual_toks, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(eval_res.token_accuracy, manual_corr / manual_toks, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(eval_res.perplexity, math.exp(eval_res.loss), rel_tol=1e-4)

    # Chunked document evaluation with smaller seq_len still covers every document token once:
    chunked_res = evaluate_documents(model, val_docs, seq_len=24, stride=24, batch_size=4, split_name="val_chunked")
    assert chunked_res.num_tokens == manual_toks

    # Non-overlapping token stream evaluation covers exact len(val_flat) - 1 targets without skipping tails:
    stream_res = evaluate_token_stream(model, val_flat, seq_len=17, batch_size=4)
    assert stream_res.num_tokens == len(val_flat) - 1


def test_full_evaluation_report_and_sequence_length_analysis(tmp_path: Path) -> None:
    split = build_compositional_stories_split(seed=11, n_docs=60)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=320)
    model = DecoderOnlyTransformer(
        TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=32, d_model=32, n_layers=1, n_heads=2, seed=11)
    )
    stats = compute_dataset_statistics(split, tok)
    assert stats.leak_free is True
    assert stats.train_docs_unique == stats.train_docs_total

    report = evaluate_model_on_split(
        model=model,
        tokenizer=tok,
        split=split,
        run_id="eval_unit_test",
        checkpoint_dir=tmp_path,
        context_lengths=(4, 8, 16, 32),
        seed=11,
    )
    assert report.train_val_gap == round(report.val_metrics.loss - report.train_metrics.loss, 6)
    assert [row["context_length"] for row in report.sequence_length_analysis] == [4, 8, 16, 32]

    seq_rows = analyze_sequence_lengths(model, encode_split_documents(split.test_docs, tok)[0], lengths=(8, 16, 32))
    assert len(seq_rows) == 3

    json_path = tmp_path / "eval_report.json"
    md_path = tmp_path / "eval_report.md"
    report.save(json_path, markdown_path=md_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["splits"]["test"]["num_tokens"] == report.test_metrics.num_tokens
    assert "Evaluation Report" in md_path.read_text(encoding="utf-8")


def test_cli_evaluate_command_writes_report(tmp_path: Path) -> None:
    from genesis.cli import main as cli_main

    split = build_compositional_stories_split(seed=5, n_docs=36)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=320)
    run_ckpt = tmp_path / "ckpt_run"
    tok_path = run_ckpt / "tokenizer.json"
    latest_dir = run_ckpt / "latest"
    tok.save(tok_path)
    model = DecoderOnlyTransformer(
        TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=32, d_model=32, n_layers=1, n_heads=2, seed=5)
    )
    model.save_checkpoint(latest_dir, metadata={"run_id": "cli_eval_test", "step": 0})

    out_json = tmp_path / "cli_eval.json"
    out_md = tmp_path / "cli_eval.md"
    rc = cli_main(
        [
            "evaluate",
            "--checkpoint-dir",
            str(latest_dir),
            "--corpus",
            "compositional",
            "--n-docs",
            "36",
            "--seed",
            "5",
            "--output",
            str(out_json),
            "--md-output",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dataset_stats"]["leak_free"] is True
    assert data["splits"]["test"]["perplexity"] > 0.0
