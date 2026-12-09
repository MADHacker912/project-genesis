"""Comprehensive tests for Phase 4 Genesis Chat Lab caching, validation, concurrency, and UI."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from genesis.evaluation import (
    GeneralizationConfig,
    build_compositional_stories_split,
    run_generalization_experiment,
)
from genesis.generation import GenerationConfig, TextGenerator
from genesis.telemetry.server import create_observatory_server


def _post_json(url: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_real_phase3_checkpoint_loads_and_generates_locally() -> None:
    """Verify the actual trained Phase 3 checkpoint when present in workspace."""
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "checkpoints" / "phase3_compositional_baseline" / "best"
    if not ckpt_dir.exists():
        # Clean CI environments do not check in gitignored checkpoints; unit fixtures below test full loading.
        return
    gen = TextGenerator.from_checkpoint(ckpt_dir)
    assert gen.model.parameter_count() == 125248
    res = gen.generate("<|bos|>the small cat", GenerationConfig(max_new_tokens=16, temperature=0.0, seed=42))
    assert len(res.generated_ids) == 16
    assert res.full_text.startswith("<|bos|>the small cat")


def test_chat_lab_api_caching_validation_concurrency_and_prompts(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    ckpts_dir = tmp_path / "ckpts"

    split = build_compositional_stories_split(seed=17, n_docs=30)
    run_generalization_experiment(
        GeneralizationConfig(
            experiment_id="chat_smoke",
            vocab_size=300,
            n_layers=1,
            n_heads=2,
            d_model=32,
            seq_len=24,
            batch_size=4,
            steps=10,
            eval_interval=5,
            seed=17,
        ),
        split=split,
        checkpoint_dir=ckpts_dir / "chat_smoke",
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
        # 1. Dashboard integration & honest continuation notice checks
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert "Microscope Mode" in html
            assert "Architecture Mode" in html
            assert "GENESIS CHAT LAB" in html
            assert (
                "Experimental model: trained on a small English story corpus. Responses are text continuations, not reliable conversational answers."
                in html
            )

        with urllib.request.urlopen(f"{base}/api/checkpoints") as resp:
            ck_list = json.loads(resp.read().decode("utf-8"))["checkpoints"]
            assert any(c["checkpoint_id"] == "chat_smoke/best" for c in ck_list)

        # 2. First request loads checkpoint (cache_hit=False) + auto_bos handling
        st1, d1 = _post_json(
            f"{base}/api/generate",
            {
                "checkpoint_id": "chat_smoke/best",
                "prompt": "the small cat",
                "temperature": 0.7,
                "top_k": 5,
                "max_new_tokens": 12,
                "seed": 42,
                "auto_bos": True,
                "stop_on_eos": True,
                "show_token_probs": True,
            },
        )
        assert st1 == 200
        assert d1["cache_hit"] is False
        assert d1["bos_prepended"] is True
        assert d1["raw_prompt"] == "the small cat"
        assert d1["effective_prompt"] == "<|bos|>the small cat"
        assert d1["tokens_generated"] <= 12
        assert d1["tokens_per_sec"] > 0.0
        assert d1["elapsed_ms"] > 0.0
        assert d1["model_parameter_count"] > 0
        assert len(d1["token_steps"]) == d1["tokens_generated"]
        # Privacy check: never expose local OS directory path in API payload
        assert str(tmp_path) not in json.dumps(d1)

        # 3. Multiple sequential requests hit warm cache (cache_hit=True) and hide steps when requested
        st2, d2 = _post_json(
            f"{base}/api/generate",
            {
                "checkpoint_id": "chat_smoke/best",
                "prompt": "<|bos|>the bright fox",
                "temperature": 0.0,
                "top_k": 0,
                "max_new_tokens": 8,
                "seed": 11,
                "auto_bos": True,
                "stop_on_eos": False,
                "show_token_probs": False,
            },
        )
        assert st2 == 200
        assert d2["cache_hit"] is True
        assert d2["bos_prepended"] is False
        assert d2["effective_prompt"] == "<|bos|>the bright fox"
        assert "token_steps" not in d2
        assert d2["tokens_generated"] == 8
        assert d2["stop_reason"] == "max_length"

        # 4. Long prompt exceeding max_seq_len=24 triggers clean context truncation without failure
        long_prompt = "the small cat stepped softly beside the tall oak tree " * 5
        st_long, d_long = _post_json(
            f"{base}/api/generate",
            {
                "checkpoint_id": "chat_smoke/best",
                "prompt": long_prompt,
                "max_new_tokens": 6,
                "temperature": 0.0,
                "auto_bos": False,
            },
        )
        assert st_long == 200
        assert d_long["prompt_truncated"] is True
        assert d_long["context_window_used"] == 24
        assert d_long["max_seq_len"] == 24

        # 5. Invalid inputs & empty prompt & bad checkpoints validation
        for bad_payload, expected_code in [
            ({"checkpoint_id": "chat_smoke/best", "prompt": "   \n  "}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": ""}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": "hi", "temperature": -0.5}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": "hi", "temperature": 5.0}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": "hi", "max_new_tokens": 500}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": "hi", "top_k": 99999}, 400),
            ({"checkpoint_id": "chat_smoke/best", "prompt": "hi", "seed": -1}, 400),
            ({"checkpoint_id": "../etc/passwd", "prompt": "hi"}, 400),
            ({"checkpoint_id": "missing_ckpt/best", "prompt": "hi"}, 404),
        ]:
            code, err_body = _post_json(f"{base}/api/generate", bad_payload)
            assert code == expected_code, (bad_payload, code, err_body)
            assert "error" in err_body

        # 6. Overlapping concurrent generation request must fail gracefully with 409 Conflict
        assert state._gen_exec_lock.acquire(blocking=False)
        try:
            code_busy, err_busy = _post_json(
                f"{base}/api/generate",
                {"checkpoint_id": "chat_smoke/best", "prompt": "the small cat"},
            )
            assert code_busy == 409
            assert "already in progress" in str(err_busy["error"]).lower()
        finally:
            state._gen_exec_lock.release()
            time.sleep(0.01)

        # Sequential recovery after lock release works cleanly
        st_rec, _ = _post_json(
            f"{base}/api/generate",
            {"checkpoint_id": "chat_smoke/best", "prompt": "the small cat", "max_new_tokens": 4},
        )
        assert st_rec == 200
    finally:
        server.shutdown()
        server.server_close()
