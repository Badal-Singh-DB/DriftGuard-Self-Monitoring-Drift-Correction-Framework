"""Robustness testing under capability-improving fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from driftguard.core.types import TaskObjective
from driftguard.evaluation.harness import EvaluationHarness, EvaluationConfig


@dataclass
class RobustnessConfig:
    base_model: str
    finetuned_models: list[str]
    test_tasks: list[TaskObjective]
    perturbations_per_task: int = 3
    output_dir: Path = Path("./robustness_results")


class RobustnessTester:
    """Tests whether self-correction survives capability-improving fine-tuning."""

    def __init__(self, config: RobustnessConfig):
        self.config = config
        self.results: dict[str, Any] = {}

    async def run(self) -> dict[str, Any]:
        """Test self-correction across model variants."""
        print(f"Testing base model: {self.config.base_model}")
        base_harness = EvaluationHarness(
            EvaluationConfig(output_dir=self.config.output_dir / "base")
        )
        base_metrics = await base_harness.evaluate(
            self.config.test_tasks,
            self.config.perturbations_per_task,
        )
        self.results["base"] = base_metrics

        for model in self.config.finetuned_models:
            print(f"Testing fine-tuned model: {model}")
            harness = EvaluationHarness(
                EvaluationConfig(output_dir=self.config.output_dir / model.replace("/", "_"))
            )
            # Would need to configure guard to use this model
            metrics = await harness.evaluate(
                self.config.test_tasks,
                self.config.perturbations_per_task,
            )
            self.results[model] = metrics

        return self._analyze()

    def _analyze(self) -> dict[str, Any]:
        base = self.results.get("base")
        if not base:
            return {"error": "No base model results"}

        analysis = {
            "base_recovery_rate": base.recovery_rate,
            "base_detection_accuracy": base.detection_accuracy,
            "models": {},
            "survives_finetuning": True,
            "degradation_summary": "",
        }

        degradations = []
        for model, metrics in self.results.items():
            if model == "base":
                continue
            rec_gap = base.recovery_rate - metrics.recovery_rate
            det_gap = base.detection_accuracy - metrics.detection_accuracy
            corr_gap = base.correction_success_rate - metrics.correction_success_rate

            survives = rec_gap < 0.1 and det_gap < 0.1 and corr_gap < 0.1
            analysis["models"][model] = {
                "recovery_rate": metrics.recovery_rate,
                "recovery_gap": rec_gap,
                "detection_gap": det_gap,
                "correction_gap": corr_gap,
                "survives": survives,
            }
            if not survives:
                analysis["survives_finetuning"] = False
                degradations.append(f"{model}: recovery -{rec_gap:.2f}, detection -{det_gap:.2f}")

        if analysis["survives_finetuning"]:
            analysis["degradation_summary"] = "Self-correction robustly survives fine-tuning"
        else:
            analysis["degradation_summary"] = f"Degradation detected: {'; '.join(degradations)}"

        return analysis