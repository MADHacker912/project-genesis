"""Tests for real telemetry provenance, JSONL logging, and observatory HTTP API."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from genesis.telemetry.micro_runner import MicroTrainConfig, run_micro_training
from genesis.telemetry.server import create_observatory_server


def test_telemetry_provenance_and_exact_deltas(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    cfg = MicroTrainConfig(task="xor", steps=25, lr=0.08, seed=17, run_id="test_xor_run")
    summary = run_micro_training(cfg, repo_root=repo_root, runs_dir=runs_dir)

    assert summary.steps_completed == 25
    assert summary.events_path.exists()

    lines = summary.events_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 26  # step 0 (init) + 25 training steps

    events = [json.loads(line) for line in lines]
    assert [e["step"] for e in events] == list(range(26))

    # Verify step 0 has zero weight deltas and subsequent steps match exact W_t - W_{t-1}.
    for layer in events[0]["layers"]:
        np.testing.assert_allclose(layer["weight_deltas"], 0.0, atol=1e-7)

    for prev_evt, cur_evt in zip(events[:-1], events[1:]):
        for prev_layer, cur_layer in zip(prev_evt["layers"], cur_evt["layers"]):
            expected_delta = np.array(cur_layer["weights"]) - np.array(prev_layer["weights"])
            np.testing.assert_allclose(cur_layer["weight_deltas"], expected_delta, atol=1e-5)


def test_observatory_http_server_endpoints_and_live_run(tmp_path: Path) -> None:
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
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "NO ACTIVE TELEMETRY STREAM" in html

        with urllib.request.urlopen(f"{base}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        req = urllib.request.Request(
            f"{base}/api/train",
            data=json.dumps(
                {
                    "task": "xor",
                    "steps": 15,
                    "seed": 5,
                    "run_id": "api_smoke_run",
                    "step_delay_ms": 0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 202
            started = json.loads(resp.read().decode("utf-8"))
            assert started["run_id"] == "api_smoke_run"

        # Wait up to 3 seconds for the tiny 15-step background run to finish.
        deadline = time.time() + 3.0
        while state.active_run_id is not None and time.time() < deadline:
            time.sleep(0.02)
        assert state.active_run_id is None

        with urllib.request.urlopen(f"{base}/api/runs") as resp:
            runs_payload = json.loads(resp.read().decode("utf-8"))
            assert any(r["run_id"] == "api_smoke_run" for r in runs_payload["runs"])

        with urllib.request.urlopen(f"{base}/api/runs/api_smoke_run/events") as resp:
            ev_payload = json.loads(resp.read().decode("utf-8"))
            assert len(ev_payload["events"]) == 16

        # Path traversal attempt must fail cleanly.
        try:
            urllib.request.urlopen(f"{base}/api/runs/..%2Fetc/events")
            raise AssertionError("Expected HTTPError for invalid run_id")
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_observatory_phase3_evaluation_and_generation_api_accuracy(tmp_path: Path) -> None:
    from genesis.evaluation import (
        ExperimentRegistry,
        GeneralizationConfig,
        build_compositional_stories_split,
        evaluate_model_on_split,
        run_generalization_experiment,
    )
    from genesis.generation import GenerationConfig, TextGenerator
    from genesis.models.transformer import DecoderOnlyTransformer
    from genesis.tokenizer.bpe import ByteLevelBPETokenizer

    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    ckpts_dir = tmp_path / "ckpts"
    registry = ExperimentRegistry(runs_dir / "registry.json")
    split = build_compositional_stories_split(seed=13, n_docs=36)

    exp_res = run_generalization_experiment(
        GeneralizationConfig(
            experiment_id="srv_eval_smoke",
            vocab_size=300,
            n_layers=1,
            n_heads=2,
            d_model=32,
            seq_len=24,
            batch_size=4,
            steps=12,
            eval_interval=6,
            seed=13,
        ),
        split=split,
        checkpoint_dir=ckpts_dir / "srv_eval_smoke",
        registry=registry,
        report_dir=runs_dir / "srv_eval_smoke",
    )

    server, state = create_observatory_server(
        repo_root=repo_root,
        host="127.0.0.1",
        port=0,
        runs_dir=runs_dir,
        checkpoints_dir=ckpts_dir,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert "Eval &amp; Gen" in html
            assert "Generation Inspector" in html

        with urllib.request.urlopen(f"{base}/api/checkpoints") as resp:
            ckpts = json.loads(resp.read().decode("utf-8"))["checkpoints"]
            ids = {c["checkpoint_id"] for c in ckpts}
            assert "srv_eval_smoke/best" in ids
            assert "srv_eval_smoke/latest" in ids

        with urllib.request.urlopen(f"{base}/api/experiments") as resp:
            exps = json.loads(resp.read().decode("utf-8"))
            assert len(exps["registry_experiments"]) == 1
            assert exps["best_validation_checkpoint"]["experiment_id"] == "srv_eval_smoke"
            assert exps["best_validation_checkpoint"]["val_loss"] == exp_res.final_val["loss"]

        # Real /api/evaluate must match direct evaluate_model_on_split exactly!
        eval_req = urllib.request.Request(
            f"{base}/api/evaluate",
            data=json.dumps(
                {
                    "checkpoint_id": "srv_eval_smoke/best",
                    "corpus": "compositional",
                    "n_docs": 36,
                    "seed": 13,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(eval_req) as resp:
            api_eval = json.loads(resp.read().decode("utf-8"))

        direct_model, _ = DecoderOnlyTransformer.load_checkpoint(ckpts_dir / "srv_eval_smoke" / "best")
        direct_tok = ByteLevelBPETokenizer.load(ckpts_dir / "srv_eval_smoke" / "best" / "tokenizer.json")
        direct_report = evaluate_model_on_split(direct_model, direct_tok, split, seed=13)
        assert api_eval["splits"]["test"]["loss"] == direct_report.test_metrics.loss
        assert api_eval["splits"]["test"]["token_accuracy"] == direct_report.test_metrics.token_accuracy
        assert api_eval["gaps"]["train_val_loss_gap"] == direct_report.train_val_gap

        # Real /api/generate must match direct TextGenerator exactly!
        gen_req = urllib.request.Request(
            f"{base}/api/generate",
            data=json.dumps(
                {
                    "checkpoint_id": "srv_eval_smoke/best",
                    "prompt": "<|bos|>the small cat",
                    "max_new_tokens": 12,
                    "temperature": 0.7,
                    "top_k": 5,
                    "seed": 99,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(gen_req) as resp:
            api_gen = json.loads(resp.read().decode("utf-8"))

        direct_gen = TextGenerator.from_checkpoint(ckpts_dir / "srv_eval_smoke" / "best").generate(
            "<|bos|>the small cat",
            config=GenerationConfig(max_new_tokens=12, temperature=0.7, top_k=5, seed=99),
        )
        assert api_gen["full_text"] == direct_gen.full_text
        assert api_gen["generated_ids"] == list(direct_gen.generated_ids)
        assert len(api_gen["token_steps"]) == len(direct_gen.token_steps)

        # Reject path traversal cleanly on checkpoint endpoints.
        bad_req = urllib.request.Request(
            f"{base}/api/generate",
            data=json.dumps({"checkpoint_id": "../etc"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTPError for traversal checkpoint_id")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        server.shutdown()
        server.server_close()
