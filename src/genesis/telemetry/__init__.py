"""Real-time telemetry schemas, JSONL persistence, and observatory server."""

from genesis.telemetry.emitter import TelemetryEmitter, resolve_git_sha
from genesis.telemetry.micro_runner import MicroTrainConfig, MicroTrainSummary, run_micro_training
from genesis.telemetry.schemas import build_microscope_event, build_run_manifest

__all__ = [
    "MicroTrainConfig",
    "MicroTrainSummary",
    "TelemetryEmitter",
    "build_microscope_event",
    "build_run_manifest",
    "resolve_git_sha",
    "run_micro_training",
]
