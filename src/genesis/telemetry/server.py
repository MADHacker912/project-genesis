"""Lightweight pure-stdlib HTTP + SSE server for Microscope Mode v1."""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from genesis.telemetry.emitter import TelemetryBroker, validate_run_id
from genesis.telemetry.micro_runner import MicroTrainConfig, run_micro_training
from genesis.telemetry.transformer_runner import (
    TransformerTrainConfig,
    run_transformer_training,
)

_DASHBOARD_ALLOWED_FILES = {"index.html", "styles.css", "app.js"}


class ObservatoryState:
    """Shared state across HTTP handlers for run discovery and live training."""

    def __init__(self, repo_root: Path, runs_dir: Path | None = None) -> None:
        self.repo_root = repo_root
        self.dashboard_dir = repo_root / "dashboard"
        self.runs_dir = runs_dir if runs_dir is not None else (repo_root / "experiments" / "runs")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.broker = TelemetryBroker()
        self._train_lock = threading.Lock()
        self.active_run_id: str | None = None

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
            if parsed.path not in ("/api/train", "/api/train-transformer"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown POST endpoint"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
                if parsed.path == "/api/train":
                    run_id = state.start_training_run(payload)
                else:
                    run_id = state.start_transformer_run(payload)
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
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
) -> tuple[ThreadingHTTPServer, ObservatoryState]:
    """Create a configured HTTP/SSE server bound to ``host:port``."""
    state = ObservatoryState(repo_root=repo_root, runs_dir=runs_dir)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server, state
