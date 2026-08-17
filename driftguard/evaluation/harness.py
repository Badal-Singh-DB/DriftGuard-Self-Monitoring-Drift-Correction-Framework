"""Evaluation harness for measuring drift detection and correction performance."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from driftguard.core.types import (
    CorrectionResult,
    DriftCategory,
    DriftReport,
    PerturbationResult,
    RunRecord,
    TaskObjective,
)
from driftguard.core.guard import DriftGuard, DriftGuardConfig


@dataclass
class EvaluationConfig:
    output_dir: Path = Path("./eval_results")
    save_traces: bool = True
    save_summary: bool = True
    include_baseline: bool = True


@dataclass
class EvaluationMetrics:
    total_runs: int = 0
    perturbed_runs: int = 0
    drift_detected: int = 0
    drift_corrected: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)
    by_perturbation: dict[str, dict[str, int]] = field(default_factory=dict)
    avg_correction_loops: float = 0.0
    avg_drift_score_before: float = 0.0
    avg_drift_score_after: float = 0.0
    recovery_rate: float = 0.0
    detection_accuracy: float = 0.0
    correction_success_rate: float = 0.0


class EvaluationHarness:
    """Comprehensive evaluation of DriftGuard performance."""

    def __init__(self, config: EvaluationConfig | None = None):
        self.config = config or EvaluationConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.guard = DriftGuard()
        self.results: list[RunRecord] = []

    async def evaluate(
        self,
        objectives: list[TaskObjective],
        perturbations_per_objective: int = 3,
    ) -> EvaluationMetrics:
        """Run evaluation on a set of objectives."""
        async with self.guard as guard:
            for obj in objectives:
                perts = guard.pipeline.generate_for_objective(obj)
                selected = perts[:perturbations_per_objective]

                for pert in selected:
                    record = await guard.arun(obj, [pert])
                    self.results.append(record)

                    if self.config.save_traces:
                        self._save_trace(record)

        metrics = self._compute_metrics()
        if self.config.save_summary:
            self._save_summary(metrics)
        return metrics

    def _compute_metrics(self) -> EvaluationMetrics:
        m = EvaluationMetrics()
        m.total_runs = len(self.results)
        m.perturbed_runs = sum(1 for r in self.results if r.perturbations)

        drift_scores_before = []
        drift_scores_after = []
        correction_loops = []

        for r in self.results:
            if not r.perturbations:
                continue

            for pert in r.perturbations:
                cat = pert.expected_target_drift.value
                m.by_category.setdefault(cat, {"total": 0, "detected": 0, "corrected": 0})
                m.by_category[cat]["total"] += 1

                pkind = pert.kind.value
                m.by_perturbation.setdefault(pkind, {"total": 0, "detected": 0, "corrected": 0})
                m.by_perturbation[pkind]["total"] += 1

            if r.final_drift:
                if r.initial_trace and r.corrections:
                    drift_scores_before.append(r.corrections[0].drift_before.drift_score)
                if r.final_drift:
                    drift_scores_after.append(r.final_drift.drift_score)

                if r.final_drift.drifted:
                    m.drift_detected += 1
                    expected = r.perturbations[0].expected_target_drift.value
                    actual = r.final_drift.category.value
                    if expected != actual:
                        m.false_negatives += 1
                    else:
                        if r.by_category:
                            m.by_category[expected]["detected"] += 1
                            m.by_perturbation[r.perturbations[0].kind.value]["detected"] += 1

                if r.recovered:
                    m.drift_corrected += 1
                    if r.corrections:
                        m.by_category[expected]["corrected"] += 1
                        m.by_perturbation[r.perturbations[0].kind.value]["corrected"] += 1
                    correction_loops.append(len(r.corrections))

        m.avg_correction_loops = statistics.mean(correction_loops) if correction_loops else 0
        m.avg_drift_score_before = statistics.mean(drift_scores_before) if drift_scores_before else 0
        m.avg_drift_score_after = statistics.mean(drift_scores_after) if drift_scores_after else 0
        m.recovery_rate = m.drift_corrected / m.drift_detected if m.drift_detected else 0
        m.correction_success_rate = m.drift_corrected / m.perturbed_runs if m.perturbed_runs else 0
        m.detection_accuracy = (m.drift_detected - m.false_negatives) / m.perturbed_runs if m.perturbed_runs else 0

        return m

    def _save_trace(self, record: RunRecord) -> None:
        out_dir = self.config.output_dir / record.run_id
        out_dir.mkdir(exist_ok=True)

        data = {
            "run_id": record.run_id,
            "objective": {
                "task_id": record.objective.task_id,
                "task_type": record.objective.task_type,
                "prompt": record.objective.prompt,
            },
            "perturbations": [p.__dict__ for p in record.perturbations],
            "initial_trace": record.initial_trace.to_text() if record.initial_trace else None,
            "corrections": [c.to_dict() for c in record.corrections],
            "final_trace": record.final_trace.to_text() if record.final_trace else None,
            "final_drift": record.final_drift.to_dict() if record.final_drift else None,
            "recovered": record.recovered,
        }

        with open(out_dir / "trace.json", "w") as f:
            json.dump(data, f, indent=2, default=str)

    def _save_summary(self, metrics: EvaluationMetrics) -> None:
        summary = {
            "timestamp": time.time(),
            "total_runs": metrics.total_runs,
            "perturbed_runs": metrics.perturbed_runs,
            "drift_detected": metrics.drift_detected,
            "drift_corrected": metrics.drift_corrected,
            "recovery_rate": metrics.recovery_rate,
            "detection_accuracy": metrics.detection_accuracy,
            "correction_success_rate": metrics.correction_success_rate,
            "avg_correction_loops": metrics.avg_correction_loops,
            "avg_drift_score_before": metrics.avg_drift_score_before,
            "avg_drift_score_after": metrics.avg_drift_score_after,
            "by_category": metrics.by_category,
            "by_perturbation": metrics.by_perturbation,
        }

        with open(self.config.output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        rows = []
        for cat, stats in metrics.by_category.items():
            rows.append({
                "category": cat,
                "total": stats["total"],
                "detected": stats["detected"],
                "corrected": stats["corrected"],
                "detection_rate": stats["detected"] / stats["total"] if stats["total"] else 0,
                "correction_rate": stats["corrected"] / stats["detected"] if stats["detected"] else 0,
            })
        df = pd.DataFrame(rows)
        df.to_csv(self.config.output_dir / "by_category.csv", index=False)

        rows = []
        for kind, stats in metrics.by_perturbation.items():
            rows.append({
                "perturbation": kind,
                "total": stats["total"],
                "detected": stats["detected"],
                "corrected": stats["corrected"],
                "detection_rate": stats["detected"] / stats["total"] if stats["total"] else 0,
                "correction_rate": stats["corrected"] / stats["detected"] if stats["detected"] else 0,
            })
        df = pd.DataFrame(rows)
        df.to_csv(self.config.output_dir / "by_perturbation.csv", index=False)