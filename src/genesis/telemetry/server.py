"""Lightweight pure-stdlib HTTP + SSE server for Microscope Mode v1."""

from __future__ import annotations

import json
import math
import mimetypes
import queue
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from genesis.evaluation.datasets import build_compositional_stories_split, split_documents
from genesis.evaluation.evaluator import evaluate_model_on_split
from genesis.evaluation.experiments import (
    GeneralizationConfig,
    run_generalization_experiment,
)
from genesis.evaluation.registry import ExperimentRegistry
from genesis.generation.engine import GenerationConfig, TextGenerator, resolve_tokenizer_path
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.telemetry.emitter import TelemetryBroker, validate_run_id
from genesis.telemetry.micro_runner import MicroTrainConfig, run_micro_training
from genesis.telemetry.transformer_runner import (
    TransformerTrainConfig,
    build_tiny_language_corpus,
    run_transformer_training,
)
from genesis.tokenizer.bpe import ByteLevelBPETokenizer

_DASHBOARD_ALLOWED_FILES = {"index.html", "styles.css", "app.js"}


class ObservatoryState:
    """Shared state across HTTP handlers for run discovery and live training."""

    def __init__(
        self,
        repo_root: Path,
        runs_dir: Path | None = None,
        checkpoints_dir: Path | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.dashboard_dir = repo_root / "dashboard"
        self.runs_dir = runs_dir if runs_dir is not None else (repo_root / "experiments" / "runs")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = (
            checkpoints_dir if checkpoints_dir is not None else (repo_root / "checkpoints")
        )
        self.registry = ExperimentRegistry(self.runs_dir / "registry.json")
        self.broker = TelemetryBroker()
        self._train_lock = threading.Lock()
        self.active_run_id: str | None = None
        self._gen_cache_lock = threading.Lock()
        self._gen_exec_lock = threading.Lock()
        self._generator_cache: OrderedDict[str, tuple[tuple[int, int], TextGenerator]] = OrderedDict()
        self._max_cached_generators = 4

    def _sanitize_rel_path(self, raw_ref: Any) -> str:
        if not raw_ref:
            return ""
        text = str(raw_ref)
        try:
            rel = Path(text).resolve().relative_to(self.checkpoints_dir.resolve()).as_posix()
            return rel
        except ValueError:
            return Path(text).name if "/" in text or "\\" in text else text

    def _get_cached_generator(self, ckpt_id: str) -> tuple[TextGenerator, bool]:
        ckpt_dir = self._resolve_checkpoint_path(ckpt_id)
        tok_path = resolve_tokenizer_path(ckpt_dir)
        sig = (
            (ckpt_dir / "weights.npz").stat().st_mtime_ns,
            tok_path.stat().st_mtime_ns,
        )
        with self._gen_cache_lock:
            entry = self._generator_cache.get(ckpt_id)
            if entry is not None and entry[0] == sig:
                self._generator_cache.move_to_end(ckpt_id)
                return entry[1], True

        # Load outside lock or update cleanly so corrupt files do not poison cache.
        loaded_gen = TextGenerator.from_checkpoint(ckpt_dir, tokenizer_path=tok_path)
        with self._gen_cache_lock:
            existing = self._generator_cache.get(ckpt_id)
            if existing is not None and existing[0] == sig:
                self._generator_cache.move_to_end(ckpt_id)
                return existing[1], True
            self._generator_cache[ckpt_id] = (sig, loaded_gen)
            self._generator_cache.move_to_end(ckpt_id)
            while len(self._generator_cache) > self._max_cached_generators:
                self._generator_cache.popitem(last=False)
        return loaded_gen, False

    def _resolve_checkpoint_path(self, checkpoint_id: str) -> Path:
        clean = checkpoint_id.strip().strip("/")
        if not clean or ".." in clean.split("/") or clean.startswith("~"):
            raise ValueError(f"Invalid checkpoint identifier: {checkpoint_id!r}")
        base = self.checkpoints_dir.resolve()
        candidate = (base / clean).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise ValueError(f"Checkpoint path escapes checkpoints directory: {checkpoint_id!r}") from exc
        if not (candidate / "weights.npz").exists() or not (candidate / "config.json").exists():
            raise FileNotFoundError(f"Checkpoint {checkpoint_id!r} not found")
        return candidate

    def list_checkpoints(self) -> list[dict[str, Any]]:
        if not self.checkpoints_dir.exists():
            return []
        found: list[dict[str, Any]] = []
        base = self.checkpoints_dir.resolve()
        for weights_file in sorted(self.checkpoints_dir.rglob("weights.npz")):
            ckpt_dir = weights_file.parent.resolve()
            if not (ckpt_dir / "config.json").exists():
                continue
            rel_id = ckpt_dir.relative_to(base).as_posix()
            manifest_path = ckpt_dir / "checkpoint_manifest.json"
            meta_path = ckpt_dir / "meta.json"
            cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
            meta: dict[str, Any] = {}
            if manifest_path.exists():
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            elif meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            extra = meta.get("extra", {}) if isinstance(meta.get("extra"), dict) else {}
            tok_ok = (ckpt_dir / "tokenizer.json").exists() or (
                ckpt_dir.parent / "tokenizer.json"
            ).exists()
            if not tok_ok:
                continue
            found.append(
                {
                    "checkpoint_id": rel_id,
                    "step": meta.get("step", 0),
                    "seed": meta.get("seed", cfg.get("seed", 42)),
                    "dataset_id": meta.get("dataset_id", cfg.get("dataset_id", "unknown")),
                    "dataset_hash": meta.get("dataset_hash", ""),
                    "parameter_count": meta.get("parameter_count"),
                    "vocab_size": cfg.get("vocab_size"),
                    "d_model": cfg.get("d_model"),
                    "n_layers": cfg.get("n_layers"),
                    "max_seq_len": cfg.get("max_seq_len"),
                    "val_loss": extra.get("val_loss", meta.get("val_loss")),
                    "test_loss": extra.get("test_loss", meta.get("test_loss")),
                    "is_best_val": bool(extra.get("is_best_val", rel_id.endswith("/best"))),
                    "has_optimizer_state": (ckpt_dir / "optimizer_state.npz").exists(),
                    "has_full_manifest": manifest_path.exists(),
                }
            )
        return found

    def list_experiments(self) -> dict[str, Any]:
        records = []
        for rec in self.registry.load_all():
            clean_rec = dict(rec)
            clean_rec["checkpoint_ref"] = self._sanitize_rel_path(clean_rec.get("checkpoint_ref", ""))
            records.append(clean_rec)
        best_reg = self.registry.best_by_val_loss()
        if best_reg is not None:
            best_reg = dict(best_reg)
            best_reg["checkpoint_ref"] = self._sanitize_rel_path(best_reg.get("checkpoint_ref", ""))
        bench_path = self.repo_root / "experiments" / "phase3_generalization_benchmark.json"
        benchmark_runs: list[dict[str, Any]] = []
        if bench_path.exists():
            try:
                bench = json.loads(bench_path.read_text(encoding="utf-8"))
                benchmark_runs = list(bench.get("experiments", [])) + list(
                    bench.get("overfitting_stress_experiments", [])
                )
            except json.JSONDecodeError:
                benchmark_runs = []
        return {
            "registry_experiments": records,
            "best_validation_checkpoint": best_reg,
            "documented_benchmark_runs": benchmark_runs,
        }

    def evaluate_checkpoint_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        ckpt_id = str(payload.get("checkpoint_id", "")).strip()
        if not ckpt_id:
            raise ValueError("checkpoint_id is required")
        ckpt_dir = self._resolve_checkpoint_path(ckpt_id)
        tok_path = (
            ckpt_dir / "tokenizer.json"
            if (ckpt_dir / "tokenizer.json").exists()
            else ckpt_dir.parent / "tokenizer.json"
        )
        tokenizer = ByteLevelBPETokenizer.load(tok_path)
        model, meta = DecoderOnlyTransformer.load_checkpoint(ckpt_dir)

        corpus = str(payload.get("corpus", "compositional"))
        seed = int(payload.get("seed", 42))
        n_docs = max(12, min(int(payload.get("n_docs", 450)), 600))
        if corpus == "compositional":
            split = build_compositional_stories_split(seed=seed, n_docs=n_docs)
        elif corpus in ("nursery", "patterns"):
            legacy = build_tiny_language_corpus(corpus)
            unseen_extra = [
                "<|bos|>a small fox saw the bright moon above a dark river.<|eos|>",
                "<|bos|>the little bird jumped over the warm oak log at dawn.<|eos|>",
            ]
            all_unique = list(
                dict.fromkeys(
                    [line.strip() for line in legacy.train_text.splitlines() if line.strip()]
                    + [line.strip() for line in legacy.val_text.splitlines() if line.strip()]
                    + unseen_extra
                )
            )
            split = split_documents(all_unique, dataset_id=f"{corpus}_disjoint", seed=seed)
        else:
            raise ValueError(f"Unsupported evaluation corpus {corpus!r}")

        report = evaluate_model_on_split(
            model=model,
            tokenizer=tokenizer,
            split=split,
            run_id=str(meta.get("experiment_id", meta.get("run_id", ckpt_id))),
            checkpoint_dir=ckpt_id,
            batch_size=8,
            seed=seed,
        )
        out = report.to_dict()
        out["checkpoint_id"] = ckpt_id
        out["checkpoint_meta"] = meta
        return out

    @staticmethod
    def _parse_int_bound(val: Any, name: str, lo: int, hi: int) -> int:
        if isinstance(val, bool):
            raise ValueError(f"{name} must be an integer, got boolean")
        try:
            num = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if not (lo <= num <= hi):
            raise ValueError(f"{name} must be between {lo} and {hi}, got {num}")
        return num

    @staticmethod
    def _parse_float_bound(val: Any, name: str, lo: float, hi: float) -> float:
        if isinstance(val, bool):
            raise ValueError(f"{name} must be a number, got boolean")
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not math.isfinite(num) or not (lo <= num <= hi):
            raise ValueError(f"{name} must be finite and between {lo} and {hi}, got {num}")
        return num

    def generate_text_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        ckpt_id = str(payload.get("checkpoint_id", "")).strip()
        if not ckpt_id:
            raise ValueError("checkpoint_id is required")

        if "prompt" not in payload or not isinstance(payload["prompt"], str):
            raise ValueError("prompt must be a string")
        raw_prompt = payload["prompt"]
        if not raw_prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if len(raw_prompt) > 8192:
            raise ValueError("Prompt exceeds maximum length of 8192 characters.")

        max_tokens = self._parse_int_bound(payload.get("max_new_tokens", 36), "max_new_tokens", 1, 96)
        temperature = self._parse_float_bound(payload.get("temperature", 0.7), "temperature", 0.0, 2.5)
        seed = self._parse_int_bound(payload.get("seed", 42), "seed", 0, 2_147_483_647)

        raw_stop_eos = payload.get("stop_on_eos", True)
        raw_auto_bos = payload.get("auto_bos", False)
        raw_show_probs = payload.get("show_token_probs", True)
        if not all(isinstance(flag, bool) for flag in (raw_stop_eos, raw_auto_bos, raw_show_probs)):
            raise ValueError("stop_on_eos, auto_bos, and show_token_probs must be booleans")

        if not self._gen_exec_lock.acquire(blocking=False):
            raise RuntimeError("Generation request already in progress; please wait for completion.")

        try:
            generator, cache_hit = self._get_cached_generator(ckpt_id)
            vocab_sz = generator.tokenizer.vocab_size
            top_k = self._parse_int_bound(payload.get("top_k", 0), "top_k", 0, vocab_sz)

            bos_tok = (
                generator.tokenizer.id_to_special.get(generator.tokenizer.bos_token_id)
                if generator.tokenizer.bos_token_id is not None
                else None
            )
            if raw_auto_bos and bos_tok and not raw_prompt.startswith(bos_tok):
                effective_prompt = f"{bos_tok}{raw_prompt}"
                bos_prepended = True
            else:
                effective_prompt = raw_prompt
                bos_prepended = False

            gen_cfg = GenerationConfig(
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                stop_on_eos=raw_stop_eos,
                seed=seed,
                top_candidates=5,
            )
            result = generator.generate(effective_prompt, config=gen_cfg)
            max_seq = generator.model.config.max_seq_len
            prompt_len = len(result.prompt_ids)

            out = result.to_dict(include_steps=raw_show_probs)
            out["checkpoint_id"] = ckpt_id
            out["checkpoint_dir"] = ckpt_id
            out["raw_prompt"] = raw_prompt
            out["effective_prompt"] = effective_prompt
            out["bos_prepended"] = bos_prepended
            out["show_token_probs"] = raw_show_probs
            out["cache_hit"] = cache_hit
            out["max_seq_len"] = max_seq
            out["prompt_token_count"] = prompt_len
            out["context_window_used"] = min(prompt_len, max_seq)
            out["prompt_truncated"] = prompt_len > max_seq
            out["special_tokens"] = sorted(generator.tokenizer.special_tokens.keys())
            return out
        finally:
            self._gen_exec_lock.release()

    def start_generalization_run(self, payload: dict[str, Any]) -> str:
        with self._train_lock:
            if self.active_run_id is not None:
                raise RuntimeError(f"Training run {self.active_run_id!r} is already active")
            steps = max(10, min(int(payload.get("steps", 120)), 300))
            n_layers = max(1, min(int(payload.get("n_layers", 2)), 3))
            n_heads = max(1, min(int(payload.get("n_heads", 4)), 8))
            d_model = max(16, min(int(payload.get("d_model", 64)), 96))
            seq_len = max(8, min(int(payload.get("seq_len", 32)), 48))
            batch_size = max(2, min(int(payload.get("batch_size", 8)), 16))
            lr = max(1e-5, min(float(payload.get("lr", 3e-3)), 5e-2))
            weight_decay = max(0.0, min(float(payload.get("weight_decay", 0.01)), 1.0))
            dropout = max(0.0, min(float(payload.get("dropout", 0.0)), 0.5))
            patience = max(0, min(int(payload.get("early_stopping_patience", 2)), 10))
            max_train_docs_raw = payload.get("max_train_docs")
            max_train_docs = int(max_train_docs_raw) if max_train_docs_raw else None
            seed = int(payload.get("seed", 42))
            raw_id = payload.get("experiment_id")
            exp_id = (
                validate_run_id(str(raw_id))
                if raw_id
                else f"gen-seed{seed}-{int(time.time())}"
            )
            self.active_run_id = exp_id

        split = build_compositional_stories_split(seed=seed, n_docs=450)
        cfg = GeneralizationConfig(
            experiment_id=exp_id,
            vocab_size=384,
            n_layers=n_layers,
            n_heads=n_heads,
            d_model=d_model,
            seq_len=seq_len,
            batch_size=batch_size,
            steps=steps,
            lr=lr,
            min_lr=lr * 0.1,
            warmup_steps=max(2, steps // 10),
            weight_decay=weight_decay,
            dropout=dropout,
            eval_interval=max(10, steps // 6),
            early_stopping_patience=patience,
            seed=seed,
            max_train_docs=max_train_docs,
        )

        def _worker() -> None:
            try:
                run_generalization_experiment(
                    cfg,
                    split=split,
                    checkpoint_dir=self.checkpoints_dir / exp_id,
                    registry=self.registry,
                    report_dir=self.runs_dir / exp_id,
                )
            finally:
                with self._train_lock:
                    self.active_run_id = None

        thread = threading.Thread(target=_worker, daemon=True, name=f"eval-{exp_id}")
        thread.start()
        return exp_id

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return runs
        for entry in sorted(self.runs_dir.iterdir(), reverse=True):
            if not entry.is_dir():
                continue
            manifest_file = entry / "manifest.json"
            events_file = entry / "events.jsonl"
            if not manifest_file.exists():
                continue
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                manifest["has_events"] = events_file.exists()
                runs.append(manifest)
            except json.JSONDecodeError:
                continue
        return runs

    def read_events(self, run_id: str) -> list[dict[str, Any]]:
        clean_id = validate_run_id(run_id)
        events_file = self.runs_dir / clean_id / "events.jsonl"
        if not events_file.exists():
            raise FileNotFoundError(f"Run {clean_id!r} not found")
        events: list[dict[str, Any]] = []
        with events_file.open("r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events

    def start_training_run(self, payload: dict[str, Any]) -> str:
        with self._train_lock:
            if self.active_run_id is not None:
                raise RuntimeError(f"Training run {self.active_run_id!r} is already active")

            task = str(payload.get("task", "xor"))
            steps = max(1, min(int(payload.get("steps", 120)), 2000))
            lr = float(payload.get("lr", 0.08))
            optimizer = str(payload.get("optimizer", "adamw"))
            activation = str(payload.get("hidden_activation", "tanh"))
            seed = int(payload.get("seed", 42))
            step_delay_ms = max(0, min(int(payload.get("step_delay_ms", 35)), 500))
            raw_run_id = payload.get("run_id")
            run_id = (
                validate_run_id(str(raw_run_id))
                if raw_run_id
                else f"{task}-seed{seed}-{int(time.time())}"
            )
            self.active_run_id = run_id

        config = MicroTrainConfig(
            task=task,
            steps=steps,
            lr=lr,
            optimizer=optimizer,
            hidden_activation=activation,
            seed=seed,
            run_id=run_id,
            step_delay_ms=step_delay_ms,
        )

        def _worker() -> None:
            try:
                run_micro_training(
                    config=config,
                    repo_root=self.repo_root,
                    runs_dir=self.runs_dir,
                    broker=self.broker,
                )
            finally:
                with self._train_lock:
                    self.active_run_id = None

        thread = threading.Thread(target=_worker, daemon=True, name=f"train-{run_id}")
        thread.start()
        return run_id

    def start_transformer_run(self, payload: dict[str, Any]) -> str:
        with self._train_lock:
            if self.active_run_id is not None:
                raise RuntimeError(f"Training run {self.active_run_id!r} is already active")

            corpus = str(payload.get("corpus", "nursery"))
            n_layers = max(1, min(int(payload.get("n_layers", 2)), 4))
            n_heads = max(1, min(int(payload.get("n_heads", 4)), 8))
            d_model = max(16, min(int(payload.get("d_model", 64)), 128))
            seq_len = max(8, min(int(payload.get("seq_len", 32)), 64))
            batch_size = max(2, min(int(payload.get("batch_size", 8)), 16))
            steps = max(5, min(int(payload.get("steps", 100)), 500))
            seed = int(payload.get("seed", 42))
            step_delay_ms = max(0, min(int(payload.get("step_delay_ms", 15)), 500))
            raw_run_id = payload.get("run_id")
            run_id = (
                validate_run_id(str(raw_run_id))
                if raw_run_id
                else f"tf-{corpus}-seed{seed}-{int(time.time())}"
            )
            self.active_run_id = run_id

        config = TransformerTrainConfig(
            corpus=corpus,
            n_layers=n_layers,
            n_heads=n_heads,
            d_model=d_model,
            seq_len=seq_len,
            batch_size=batch_size,
            steps=steps,
            seed=seed,
            run_id=run_id,
            step_delay_ms=step_delay_ms,
        )

        def _worker() -> None:
            try:
                run_transformer_training(
                    config=config,
                    repo_root=self.repo_root,
                    runs_dir=self.runs_dir,
                    broker=self.broker,
                )
            finally:
                with self._train_lock:
                    self.active_run_id = None

        thread = threading.Thread(target=_worker, daemon=True, name=f"tf-{run_id}")
        thread.start()
        return run_id


def make_handler(state: ObservatoryState) -> type[BaseHTTPRequestHandler]:
    """Bind ObservatoryState into a standard-library HTTP request handler."""

    class ObservatoryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: HTTPStatus, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, filename: str) -> None:
            if filename not in _DASHBOARD_ALLOWED_FILES:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            file_path = state.dashboard_dir / filename
            if not file_path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"{filename} missing"})
                return
            content_type, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type", f"{content_type or 'application/octet-stream'}; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path in ("/styles.css", "/app.js"):
                self._serve_static(path.lstrip("/"))
                return
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "active_run_id": state.active_run_id,
                    },
                )
                return
            if path == "/api/runs":
                self._send_json(HTTPStatus.OK, {"runs": state.list_runs()})
                return
            if path == "/api/checkpoints":
                self._send_json(HTTPStatus.OK, {"checkpoints": state.list_checkpoints()})
                return
            if path == "/api/experiments":
                self._send_json(HTTPStatus.OK, state.list_experiments())
                return
            if path.startswith("/api/runs/") and path.endswith("/events"):
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "events":
                    try:
                        events = state.read_events(parts[2])
                        self._send_json(HTTPStatus.OK, {"run_id": parts[2], "events": events})
                    except (ValueError, FileNotFoundError) as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
            if path == "/api/stream":
                self._handle_sse()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in (
                "/api/train",
                "/api/train-transformer",
                "/api/train-generalization",
                "/api/evaluate",
                "/api/generate",
            ):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown POST endpoint"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
                if parsed.path == "/api/evaluate":
                    result = state.evaluate_checkpoint_payload(payload)
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/generate":
                    result = state.generate_text_payload(payload)
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/train":
                    run_id = state.start_training_run(payload)
                elif parsed.path == "/api/train-transformer":
                    run_id = state.start_transformer_run(payload)
                else:
                    run_id = state.start_generalization_run(payload)
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.ACCEPTED, {"run_id": run_id, "status": "started"})

        def _handle_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            sub = state.broker.subscribe()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        event = sub.get(timeout=5.0)
                        frame = f"event: step\ndata: {json.dumps(event)}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                state.broker.unsubscribe(sub)

    return ObservatoryHandler


def create_observatory_server(
    repo_root: Path,
    host: str = "127.0.0.1",
    port: int = 8420,
    runs_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, ObservatoryState]:
    """Create a configured HTTP/SSE server bound to ``host:port``."""
    state = ObservatoryState(repo_root=repo_root, runs_dir=runs_dir, checkpoints_dir=checkpoints_dir)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server, state
