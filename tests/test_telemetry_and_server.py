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
