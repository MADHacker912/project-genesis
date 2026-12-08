"""Append-only JSONL telemetry writer with optional live pub-sub streaming."""

from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

_VALID_RUN_ID = re.compile(r"^[a-zA-Z0-9_-]+$")


def validate_run_id(run_id: str) -> str:
    """Reject malformed run IDs to prevent path traversal."""
    if not _VALID_RUN_ID.match(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}; use only alphanumeric characters, '-' or '_'."
        )
    return run_id


def resolve_git_sha(repo_root: Path) -> str:
    """Return current git short SHA or an explicit uncommitted/unknown marker."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return "uncommitted-head"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class TelemetryBroker:
    """Thread-safe fan-out queue for live SSE dashboard subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=512)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                # Drop oldest buffered frame rather than stalling the training loop.
                try:
                    _ = q.get_nowait()
                    q.put_nowait(event)
                except queue.Empty:
                    pass


class TelemetryEmitter:
    """Writes immutable run manifests and step telemetry events to disk."""

    def __init__(
        self,
        run_id: str,
        runs_dir: Path,
        manifest: dict[str, Any],
        broker: TelemetryBroker | None = None,
    ) -> None:
        self.run_id = validate_run_id(run_id)
        self.run_dir = runs_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "manifest.json"
        self.events_path = self.run_dir / "events.jsonl"
        self.broker = broker

        self.manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        self._fp = self.events_path.open("w", encoding="utf-8")

    def emit(self, event: dict[str, Any]) -> None:
        self._fp.write(json.dumps(event) + "\n")
        self._fp.flush()
        if self.broker is not None:
            self.broker.publish(event)

    def update_manifest(self, updates: dict[str, Any]) -> None:
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        data.update(updates)
        self.manifest_path.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
        )

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()
