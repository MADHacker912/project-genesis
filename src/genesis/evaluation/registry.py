"""Reproducible Phase 3 experiment registry persisting machine-readable JSON reports."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentRecord:
    """Immutable metadata and evaluation summary for one reproducible experiment."""

    experiment_id: str
    created_at_unix: float
    model_config: dict[str, Any]
    dataset_id: str
    dataset_hash: str
    tokenizer_version: str
    seed: int
    training_steps: int
    training_duration_sec: float
    train_loss: float
    val_loss: float
    best_val_step: int
    best_val_loss: float
    early_stopped: bool
    evaluation_metrics: dict[str, Any]
    checkpoint_ref: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_generalization_result(
        cls,
        result: Any,
        *,
        tokenizer_version: str,
        checkpoint_ref: str = "",
        notes: str = "",
    ) -> ExperimentRecord:
        cfg = result.config
        ds = result.dataset
        return cls(
            experiment_id=str(cfg["experiment_id"]),
            created_at_unix=round(time.time(), 3),
            model_config={
                "vocab_size": result.dataset_stats["vocab_size"],
                "n_layers": int(cfg["n_layers"]),
                "n_heads": int(cfg["n_heads"]),
                "d_model": int(cfg["d_model"]),
                "max_seq_len": int(cfg["seq_len"]),
                "dropout": float(cfg.get("dropout", 0.0)),
                "parameter_count": int(result.parameter_count),
            },
            dataset_id=str(ds["dataset_id"]),
            dataset_hash=str(ds["hashes"]["dataset_sha256"]),
            tokenizer_version=tokenizer_version,
            seed=int(cfg["seed"]),
            training_steps=int(result.steps_completed),
            training_duration_sec=float(result.elapsed_sec),
            train_loss=float(result.final_train["loss"]),
            val_loss=float(result.final_val["loss"]),
            best_val_step=int(result.best_val_step),
            best_val_loss=float(result.best_val_loss),
            early_stopped=bool(result.early_stopped),
            evaluation_metrics={
                "final_train": result.final_train,
                "final_validation": result.final_val,
                "final_test": result.final_test,
                "best_checkpoint_validation": result.best_ckpt_val,
                "best_checkpoint_test": result.best_ckpt_test,
                "gaps": {
                    "train_val_gap_final": result.train_val_gap_final,
                    "train_test_gap_final": result.train_test_gap_final,
                    "train_test_gap_best_ckpt": result.train_test_gap_best_ckpt,
                },
                "sequence_length_analysis": result.sequence_length_analysis,
                "eval_curve": result.eval_curve,
                "peak_traced_mib": result.peak_traced_mib,
                "avg_tokens_per_sec": result.avg_tokens_per_sec,
            },
            checkpoint_ref=checkpoint_ref,
            notes=notes,
        )


class ExperimentRegistry:
    """Atomic JSON-backed registry of Phase 3 training and evaluation experiments."""

    def __init__(self, registry_path: str | Path) -> None:
        self.registry_path = Path(registry_path)

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_name(f".{self.registry_path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.registry_path)

    def load_all(self) -> list[dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return list(raw.get("experiments", []))

    def register(
        self,
        record: ExperimentRecord,
        report_dir: str | Path | None = None,
    ) -> Path:
        """Upsert an experiment record atomically and optionally write an individual report JSON."""
        records = [r for r in self.load_all() if r.get("experiment_id") != record.experiment_id]
        rec_dict = record.to_dict()
        records.append(rec_dict)
        records.sort(key=lambda r: float(r.get("created_at_unix", 0.0)), reverse=True)

        self._atomic_write(
            {
                "schema_version": "1.0",
                "updated_at_unix": round(time.time(), 3),
                "experiment_count": len(records),
                "experiments": records,
            }
        )

        if report_dir is not None:
            rdir = Path(report_dir)
            rdir.mkdir(parents=True, exist_ok=True)
            report_path = rdir / "experiment_report.json"
            tmp = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(rec_dict, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, report_path)
            return report_path
        return self.registry_path

    def get(self, experiment_id: str) -> dict[str, Any]:
        for rec in self.load_all():
            if rec.get("experiment_id") == experiment_id:
                return rec
        raise KeyError(f"Experiment {experiment_id!r} not found in registry {self.registry_path}")

    def best_by_val_loss(self) -> dict[str, Any] | None:
        records = self.load_all()
        if not records:
            return None
        return min(records, key=lambda r: float(r.get("best_val_loss", r.get("val_loss", float("inf")))))
