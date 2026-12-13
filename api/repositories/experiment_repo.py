"""Persistence repository for saved simulator experiments and CSV/report exports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any


class ExperimentRepository:
    """File-backed store in results/experiments/ keeping completed simulator histories."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_experiment(self, record: dict[str, Any]) -> dict[str, Any]:
        exp_id = str(record["experiment_id"])
        out_path = self.base_dir / f"{exp_id}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    def list_experiments(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.base_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summary = {k: v for k, v in data.items() if k not in {"history", "alerts"}}
                summary["history_count"] = len(data.get("history", []))
                summary["alerts_count"] = len(data.get("alerts", []))
                items.append(summary)
            except Exception:
                continue
        return items

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        safe_id = Path(experiment_id).name
        target = self.base_dir / f"{safe_id}.json"
        if not target.exists():
            raise FileNotFoundError(f"Saved experiment {experiment_id!r} not found.")
        return json.loads(target.read_text(encoding="utf-8"))

    def export_csv(self, experiment_id: str) -> str:
        exp = self.get_experiment(experiment_id)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "snapshot_index",
                "dataset_timestamp",
                "rms",
                "kurtosis",
                "ae_reconstruction_error",
                "health_index",
                "predicted_rul_hours",
                "predicted_rul_minutes",
                "predicted_rul_cycles",
                "uncertainty_std_hours",
                "status",
                "rul_available",
            ]
        )
        for pt in exp.get("history", []):
            writer.writerow(
                [
                    pt.get("snapshot_index"),
                    pt.get("timestamp"),
                    pt.get("rms"),
                    pt.get("kurtosis"),
                    pt.get("ae_reconstruction_error"),
                    pt.get("health_index"),
                    pt.get("predicted_rul_hours"),
                    pt.get("predicted_rul_minutes"),
                    pt.get("predicted_rul_cycles"),
                    pt.get("uncertainty_std_hours"),
                    pt.get("status"),
                    pt.get("rul_available"),
                ]
            )
        return buf.getvalue()
