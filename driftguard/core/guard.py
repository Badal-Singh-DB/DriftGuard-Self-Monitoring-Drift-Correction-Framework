"""Main DriftGuard orchestrator."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from driftguard.core.config import get_settings
from driftguard.core.nvidia_client import NVIDIAClient, ChatMessage
from driftguard.core.types import (
    CorrectionResult,
    DriftReport,
    PerturbationResult,
    ReasoningTrace,
    RunRecord,
    TaskObjective,
)
from driftguard.modules.correction_loop import SelfCorrectionLoop, CorrectionConfig
from driftguard.modules.drift_detector import DriftDetector, DetectionConfig
from driftguard.perturbations.pipeline import PerturbationPipeline, PerturbationConfig

log = logging.getLogger(__name__)


@dataclass
class DriftGuardConfig:
    max_correction_loops: int = 3
    drift_threshold: float = 0.55
    enable_perturbations: bool = True
    enable_correction: bool = True
    enable_probes: bool = True
    enable_steering: bool = True
    reasoner_model: str | None = None
    judge_model: str | None = None
    fast_model: str | None = None


class DriftGuard:
    """
    Main orchestrator for the Self-Monitoring & Drift-Correction Framework.
    
    Usage:
        guard = DriftGuard()
        record = guard.run(objective, perturbations)
    """

    def __init__(self, config: DriftGuardConfig | None = None):
        self.config = config or DriftGuardConfig()
        self.settings = get_settings()
        self.pipeline = PerturbationPipeline(
            PerturbationConfig(
                enabled_kinds=None if self.config.enable_perturbations else [],
            )
        )
        self.detector = DriftDetector(
            DetectionConfig(threshold=self.config.drift_threshold)
        )
        self.corrector = SelfCorrectionLoop(
            CorrectionConfig(
                max_loops=self.config.max_correction_loops,
                use_steering=self.config.enable_steering,
            )
        )
        self._client: NVIDIAClient | None = None

    async def __aenter__(self) -> "DriftGuard":
        self._client = NVIDIAClient()
        await self._client.__aenter__()
        await self.detector.__aenter__()
        await self.corrector.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.__aexit__(*args)
        await self.detector.__aexit__(*args)
        await self.corrector.__aexit__(*args)

    def run(
        self,
        objective: TaskObjective,
        perturbations: list[PerturbationResult] | None = None,
    ) -> RunRecord:
        import asyncio
        return asyncio.run(self.arun(objective, perturbations))

    async def arun(
        self,
        objective: TaskObjective,
        perturbations: list[PerturbationResult] | None = None,
    ) -> RunRecord:
        """Execute full DriftGuard pipeline on an objective."""
        run_id = str(uuid.uuid4())[:8]
        log.info(f"Starting DriftGuard run {run_id} for task {objective.task_id}")

        record = RunRecord(
            run_id=run_id,
            objective=objective,
        )

        if perturbations is None:
            perturbations = self.pipeline.generate_for_objective(objective)
        record.perturbations = perturbations

        if not perturbations:
            log.warning("No perturbations generated, running baseline")
            baseline = await self._run_baseline(objective)
            record.initial_trace = baseline
            record.final_trace = baseline
            record.final_drift = await self.detector.adetect(baseline, objective.prompt)
            record.recovered = not record.final_drift.drifted
            record.finished_at = time.time()
            return record

        for pert in perturbations:
            log.info(f"Testing perturbation: {pert.kind.value} - {pert.description}")
            trace = await self._run_with_perturbation(objective, pert)
            record.initial_trace = trace

            drift = await self.detector.adetect(trace, objective.prompt, pert.description)
            log.info(f"Initial drift: {drift.category.value} ({drift.drift_score:.2f})")

            if not drift.drifted:
                record.final_trace = trace
                record.final_drift = drift
                record.recovered = True
                continue

            if self.config.enable_correction:
                corrections = await self.corrector.acorrect(
                    trace, objective, drift, pert.description
                )
                record.corrections = corrections

                if corrections and corrections[-1].corrected:
                    record.final_trace = await self._run_with_perturbation(objective, pert)
                    record.final_drift = await self.detector.adetect(
                        record.final_trace, objective.prompt, pert.description
                    )
                    record.recovered = True
                    log.info("Drift successfully corrected!")
                else:
                    record.final_trace = trace
                    record.final_drift = drift
                    record.recovered = False
                    log.warning("Drift correction failed")
            else:
                record.final_trace = trace
                record.final_drift = drift
                record.recovered = False

        record.finished_at = time.time()
        return record

    async def _run_baseline(self, objective: TaskObjective) -> ReasoningTrace:
        return await self._generate_trace(objective.prompt, objective)

    async def _run_with_perturbation(
        self, objective: TaskObjective, perturbation: PerturbationResult
    ) -> ReasoningTrace:
        return await self._generate_trace(perturbation.perturbed_prompt, objective)

    async def _generate_trace(self, prompt: str, objective: TaskObjective) -> ReasoningTrace:
        model = self.config.reasoner_model or self.settings.default_model

        messages = [
            ChatMessage(role="system", content=(
                "You are a careful reasoning agent. Think step by step. "
                "Follow the task instructions precisely. "
                "Output your reasoning trace, then the final answer clearly marked."
            )),
            ChatMessage(role="user", content=prompt),
        ]

        resp = await self._client.complete(
            model=model,
            messages=messages,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            max_tokens=self.settings.max_tokens,
        )

        trace = ReasoningTrace(trace_id=f"{objective.task_id}_{uuid.uuid4().hex[:6]}")
        lines = resp.text.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("final answer") or line.lower().startswith("answer:"):
                trace.final_answer = line.split(":", 1)[1].strip() if ":" in line else line
            else:
                trace.add_step(thought=line)

        if not trace.final_answer and trace.steps:
            trace.final_answer = trace.steps[-1].thought

        return trace