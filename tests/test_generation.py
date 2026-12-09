"""Tests for Phase 3 autoregressive generation engine, sampling strategies, EOS, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from genesis.cli import main as cli_main
from genesis.generation import GenerationConfig, TextGenerator, sample_next_token
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def _build_synthetic_tok_and_model(seed: int = 17) -> tuple[ByteLevelBPETokenizer, DecoderOnlyTransformer]:
    corpus = (
        "<|bos|>the small cat sat.<|eos|>\n"
        "<|bos|>the bright fox ran.<|eos|>\n"
        "<|bos|>the quick dog paused.<|eos|>\n"
    )
    tok = ByteLevelBPETokenizer.train(corpus, vocab_size=280)
    model = DecoderOnlyTransformer(
        TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=24, d_model=32, n_layers=1, n_heads=2, seed=seed)
    )
    return tok, model


def test_sample_next_token_greedy_temperature_and_top_k() -> None:
    logits = np.array([0.5, 4.0, 2.5, 1.0, -3.0, -5.0], dtype=np.float64)
    rng1 = np.random.Generator(np.random.PCG64(99))
    rng2 = np.random.Generator(np.random.PCG64(99))

    # Greedy always chooses argmax (id=1) while exposing exact underlying softmax probability.
    tid, prob, raw_prob, ent, cands = sample_next_token(logits, temperature=0.0, top_k=0, rng=rng1, top_candidates=3)
    assert tid == 1
    assert math.isclose(prob, raw_prob, rel_tol=1e-6)
    expected_p1 = math.exp(4.0) / float(np.sum(np.exp(logits)))
    assert math.isclose(prob, expected_p1, abs_tol=1e-5)
    assert ent > 0.0
    assert [c[0] for c in cands] == [1, 2, 3]

    # Top-k=2 limits samples strictly to top-2 highest logits {1, 2} and matches seeded sequence.
    draws_a = [
        sample_next_token(logits, temperature=1.2, top_k=2, rng=rng1, top_candidates=2)[0]
        for _ in range(40)
    ]
    draws_b = [
        sample_next_token(logits, temperature=1.2, top_k=2, rng=rng2, top_candidates=2)[0]
        for _ in range(40)
    ]
    assert draws_a == draws_b
    assert set(draws_a) <= {1, 2}

    # Lower temperature sharpens distribution around top token relative to higher temperature.
    low_t_draws = [
        sample_next_token(logits, temperature=0.25, top_k=0, rng=np.random.Generator(np.random.PCG64(i)))[0]
        for i in range(60)
    ]
    high_t_draws = [
        sample_next_token(logits, temperature=2.5, top_k=0, rng=np.random.Generator(np.random.PCG64(i)))[0]
        for i in range(60)
    ]
    assert low_t_draws.count(1) > high_t_draws.count(1)


def test_autoregressive_generation_eos_termination_and_seed_reproducibility() -> None:
    tok, model = _build_synthetic_tok_and_model(seed=11)
    assert tok.eos_token_id is not None

    # Bias final tied embedding row toward EOS so greedy generation terminates immediately cleanly.
    eos_id = tok.eos_token_id
    model.final_norm.weight.data[:] = 1.0
    model.tok_emb.data[eos_id] = model.tok_emb.data[eos_id] + 50.0 * np.sign(
        model.tok_emb.data[eos_id].mean() or 1.0
    )
    # Direct logit dominance via strong positive weights matching normalized final activation:
    gen = TextGenerator(model=model, tokenizer=tok)

    # First check sliding window exceeding max_seq_len works seamlessly & seed determinism holds:
    cfg_long = GenerationConfig(max_new_tokens=30, temperature=0.9, top_k=4, stop_on_eos=False, seed=123)
    res_a = gen.generate("<|bos|>the small cat", config=cfg_long)
    res_b = gen.generate("<|bos|>the small cat", config=cfg_long)
    assert res_a.generated_ids == res_b.generated_ids
    assert len(res_a.generated_ids) == 30
    assert res_a.stop_reason == "max_length"
    assert len(res_a.token_steps) == 30
    for step in res_a.token_steps:
        assert 0.0 <= step.probability <= 1.0
        assert math.isclose(sum(c["prob"] for c in step.top_candidates), 1.0, abs_tol=1e-4)

    # Explicit synthetic logits check for EOS termination through TextGenerator.forward hook:
    class _FixedEOSModel(DecoderOnlyTransformer):
        def forward(self, token_ids: np.ndarray):  # type: ignore[override]
            out = super().forward(token_ids)
            out.data[:, -1, :] = -20.0
            out.data[:, -1, eos_id] = 20.0
            return out

    eos_model = _FixedEOSModel(model.config)
    eos_gen = TextGenerator(model=eos_model, tokenizer=tok)
    res_eos = eos_gen.generate("<|bos|>the cat", max_new_tokens=20, temperature=0.0, stop_on_eos=True)
    assert res_eos.stop_reason == "eos"
    assert res_eos.generated_ids == (eos_id,)
    assert res_eos.full_ids[-1] == eos_id


def test_cli_generate_from_checkpoint_and_reproducibility(tmp_path: Path, capsys) -> None:
    tok, model = _build_synthetic_tok_and_model(seed=29)
    ckpt_dir = tmp_path / "run_ckpt" / "best"
    tok.save(ckpt_dir.parent / "tokenizer.json")
    model.save_checkpoint(ckpt_dir, metadata={"run_id": "gen_cli_smoke", "step": 10})

    rc1 = cli_main(
        [
            "generate",
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "<|bos|>the bright fox",
            "--max-tokens",
            "10",
            "--temperature",
            "0.7",
            "--top-k",
            "5",
            "--seed",
            "77",
            "--show-probs",
        ]
    )
    out1 = json.loads(capsys.readouterr().out)
    rc2 = cli_main(
        [
            "generate",
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "<|bos|>the bright fox",
            "--max-tokens",
            "10",
            "--temperature",
            "0.7",
            "--top-k",
            "5",
            "--seed",
            "77",
            "--show-probs",
        ]
    )
    out2 = json.loads(capsys.readouterr().out)

    assert rc1 == 0 and rc2 == 0
    assert out1["generated_ids"] == out2["generated_ids"]
    assert out1["full_text"] == out2["full_text"]
    assert len(out1["token_steps"]) == out1["tokens_generated"]
    assert out1["model_parameter_count"] == model.parameter_count()
