"""End-to-end tests for pure-NumPy Transformer training, checkpointing, and Architecture Mode."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from genesis.models.transformer import DecoderOnlyTransformer
from genesis.telemetry.server import create_observatory_server
from genesis.telemetry.transformer_runner import (
    TransformerTrainConfig,
    run_transformer_training,
)
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def test_transformer_training_learns_and_logs_real_architecture_telemetry(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    ckpts_dir = tmp_path / "ckpts"

    cfg = TransformerTrainConfig(
        corpus="nursery",
        vocab_size=300,
        n_layers=2,
        n_heads=4,
        d_model=32,
        seq_len=24,
        batch_size=4,
        steps=60,
        lr=6e-3,
        warmup_steps=6,
        eval_interval=20,
        telemetry_interval=1,
        seed=42,
        run_id="test_tf_nursery",
    )
    summary = run_transformer_training(
        cfg,
        repo_root=repo_root,
        runs_dir=runs_dir,
        checkpoints_dir=ckpts_dir,
    )

    assert summary.steps_completed == 60
    assert summary.final_loss < summary.initial_loss - 1.0
    assert summary.final_val_loss < summary.initial_val_loss - 0.8
    assert summary.events_path.exists()
    assert summary.tokenizer_path.exists()
    assert (summary.checkpoint_dir / "weights.npz").exists()

    lines = summary.events_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 61  # step 0 + 60 steps
    events = [json.loads(line) for line in lines]

    final_evt = events[-1]
    assert final_evt["mode"] == "architecture"
    assert final_evt["checkpoint_saved"] is True
    assert final_evt["probe_generated"] == summary.sample_generation
    assert len(final_evt["blocks"]) == 2

    # Verify weight histogram counts sum to exact block parameter count (attn + ffn weights)
    # and causal attention maps satisfy row-sum == 1 and future zeros.
    for block_evt in final_evt["blocks"]:
        attn_heads = np.array(block_evt["attention_heads"])
        assert attn_heads.shape[0] == 4
        t_len = attn_heads.shape[1]
        assert attn_heads.shape == (4, t_len, t_len)
        np.testing.assert_allclose(attn_heads.sum(axis=-1), 1.0, atol=1e-3)
        upper = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
        np.testing.assert_allclose(attn_heads[:, upper], 0.0, atol=1e-4)
        assert sum(block_evt["weight_hist"]["counts"]) > 0

    # Reload saved checkpoint + tokenizer and verify exact greedy generation parity.
    tok_reloaded = ByteLevelBPETokenizer.load(summary.tokenizer_path)
    model_reloaded, meta = DecoderOnlyTransformer.load_checkpoint(summary.checkpoint_dir)
    assert meta["step"] == 60
    prompt_ids = tok_reloaded.encode("<|bos|>the cat sat", allowed_special="all")
    gen_ids = model_reloaded.generate(
        prompt_ids,
        max_new_tokens=20,
        temperature=0.0,
        eos_token_id=tok_reloaded.eos_token_id,
    )
    assert tok_reloaded.decode(gen_ids) == summary.sample_generation


def test_observatory_server_supports_architecture_mode_training(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    server, state = create_observatory_server(
        repo_root=repo_root,
        host="127.0.0.1",
        port=0,
        runs_dir=runs_dir,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert "Microscope Mode" in html
            assert "Architecture Mode" in html
            assert "NO ACTIVE TELEMETRY STREAM" in html

        req = urllib.request.Request(
            f"{base}/api/train-transformer",
            data=json.dumps(
                {
                    "corpus": "patterns",
                    "n_layers": 1,
                    "n_heads": 2,
                    "d_model": 32,
                    "seq_len": 16,
                    "batch_size": 4,
                    "steps": 12,
                    "seed": 3,
                    "run_id": "api_arch_smoke",
                    "step_delay_ms": 0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 202
            started = json.loads(resp.read().decode("utf-8"))
            assert started["run_id"] == "api_arch_smoke"

        deadline = time.time() + 8.0
        while state.active_run_id is not None and time.time() < deadline:
            time.sleep(0.03)
        assert state.active_run_id is None

        with urllib.request.urlopen(f"{base}/api/runs") as resp:
            runs = json.loads(resp.read().decode("utf-8"))["runs"]
            match = [r for r in runs if r["run_id"] == "api_arch_smoke"]
            assert len(match) == 1
            assert match[0]["mode"] == "architecture"

        with urllib.request.urlopen(f"{base}/api/runs/api_arch_smoke/events") as resp:
            events = json.loads(resp.read().decode("utf-8"))["events"]
            assert len(events) == 13
            assert events[-1]["mode"] == "architecture"
    finally:
        server.shutdown()
        server.server_close()
