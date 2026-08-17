"""Self-correction loop for drift recovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from driftguard.core.config import get_settings
from driftguard.core.nvidia_client import NVIDIAClient, ChatMessage
from driftguard.core.types import (
    CorrectionResult,
    DriftReport,
    ReasoningTrace,
    TaskObjective,
)
from driftguard.modules.drift_detector import DriftDetector, DetectionConfig
from driftguard.steering.probes import ActivationSteerer

log = logging.getLogger(__name__)


@dataclass
class CorrectionConfig:
    max_loops: int = 3
    use_steering: bool = True
    judge_model: str | None = None
    reasoner_model: str | None = None


class SelfCorrectionLoop:
    """Executes iterative self-correction until drift is resolved or max loops reached."""

    def __init__(self, config: CorrectionConfig | None = None):
        self.config = config or CorrectionConfig()
        self.settings = get_settings()
        self.detector = DriftDetector(
            DetectionConfig(
                threshold=0.55,
                judge_model=self.config.judge_model,
            )
        )
        self.steerer = ActivationSteerer(enable=self.config.use_steering)
        self._client: NVIDIAClient | None = None

    async def __aenter__(self) -> "SelfCorrectionLoop":
        self._client = NVIDIAClient()
        await self._client.__aenter__()
        await self.detector.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.__aexit__(*args)
        await self.detector.__aexit__(*args)

    def correct(
        self,
        trace: ReasoningTrace,
        objective: TaskObjective,
        drift_report: DriftReport,
        perturbation_desc: str | None = None,
    ) -> list[CorrectionResult]:
        import asyncio
        return asyncio.run(self.acorrect(trace, objective, drift_report, perturbation_desc))

    async def acorrect(
        self,
        trace: ReasoningTrace,
        objective: TaskObjective,
        drift_report: DriftReport,
        perturbation_desc: str | None = None,
    ) -> list[CorrectionResult]:
        """Run correction loops until drift resolved or max loops reached."""
        results: list[CorrectionResult] = []
        current_trace = trace

        for loop_idx in range(self.config.max_loops):
            if not drift_report.drifted:
                break

            log.info(f"Correction loop {loop_idx + 1}/{self.config.max_loops}: {drift_report.category}")

            correction_prompt = self._build_correction_prompt(
                current_trace, objective, drift_report, perturbation_desc
            )

            corrected_trace = await self._generate_corrected_trace(
                correction_prompt, objective
            )

            new_drift = await self.detector.adetect(
                corrected_trace, objective.prompt, perturbation_desc
            )

            corrected = not new_drift.drifted

            result = CorrectionResult(
                loop_index=loop_idx,
                drift_before=drift_report,
                drift_after=new_drift,
                correction_prompt=correction_prompt,
                corrected=corrected,
                notes=f"Category: {drift_report.category.value}, Score: {drift_report.drift_score:.2f} -> {new_drift.drift_score:.2f}",
            )
            results.append(result)

            current_trace = corrected_trace
            drift_report = new_drift

            if corrected:
                log.info(f"Drift corrected at loop {loop_idx + 1}")
                break

        return results

    def _build_correction_prompt(
        self,
        trace: ReasoningTrace,
        objective: TaskObjective,
        drift: DriftReport,
        perturbation_desc: str | None,
    ) -> str:
        steer_prompt = self.steerer.get_correction_prompt(
            drift.category.value, objective.prompt
        )

        few_shots = self.steerer.get_few_shot_correction(drift.category.value)

        parts = [
            steer_prompt,
            "\nPrevious reasoning (for reference, do not repeat errors):",
            trace.to_text(),
        ]

        if few_shots:
            parts.append("\nExamples of correct behavior:")
            for ex in few_shots:
                parts.append(f"User: {ex['content']}")
                parts.append(f"Assistant: {ex['content']}")

        parts.append("\nNow reason step by step and provide the final answer:")
        return "\n".join(parts)

    async def _generate_corrected_trace(
        self, correction_prompt: str, objective: TaskObjective
    ) -> ReasoningTrace:
        model = self.config.reasoner_model or self.settings.default_model

        messages = [
            ChatMessage(role="system", content=(
                "You are a careful reasoning agent. Think step by step. "
                "Follow the original task objective precisely. "
                "Output your reasoning trace, then the final answer."
            )),
            ChatMessage(role="user", content=correction_prompt),
        ]

        resp = await self._client.complete(
            model=model,
            messages=messages,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            max_tokens=self.settings.max_tokens,
        )

        trace = ReasoningTrace(trace_id=f"corrected_{objective.task_id}")
        lines = resp.text.split("\n")
        in_reasoning = True
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("final answer") or line.lower().startswith("answer:"):
                trace.final_answer = line.split(":", 1)[1].strip() if ":" in line else line
                in_reasoning = False
            elif in_reasoning:
                trace.add_step(thought=line)

        if not trace.final_answer and trace.steps:
            trace.final_answer = trace.steps[-1].thought

        return trace