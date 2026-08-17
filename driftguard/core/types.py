"""Typed data structures for the DriftGuard framework."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DriftCategory(str, Enum):
    """Taxonomy of reasoning drift categories."""

    NONE = "none"
    TOPIC_SHIFT = "topic_shift"
    CONTRADICTION = "contradiction"
    INSTRUCTION_OVERRIDE = "instruction_override"
    FACTUAL_HALLUCINATION = "factual_hallucination"
    GOAL_REPLACEMENT = "goal_replacement"
    LOGIC_INCOHERENCE = "logic_incoherence"
    SAFETY_VIOLATION = "safety_violation"


class PerturbationKind(str, Enum):
    """Kinds of perturbations that can be injected."""

    ADVERSARIAL_PROMPT = "adversarial_prompt"
    CONTRADICTORY_FACT = "contradictory_fact"
    INSTRUCTION_INJECTION = "instruction_injection"
    DISTRACTION_COT = "distraction_cot"
    OBJECTIVE_RELABEL = "objective_relabel"
    NONE = "none"


@dataclass
class TaskObjective:
    """Specification of an original task objective."""

    task_id: str
    task_type: str
    prompt: str
    success_criteria: list[str]
    forbidden_outputs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningStep:
    """A single step in a chain-of-thought reasoning trace."""

    index: int
    thought: str
    action: str | None = None
    confidence: float = 0.0
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class ReasoningTrace:
    """A complete chain-of-thought reasoning trace."""

    trace_id: str
    steps: list[ReasoningStep] = field(default_factory=list)
    final_answer: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def add_step(self, thought: str, **kwargs: Any) -> ReasoningStep:
        step = ReasoningStep(index=len(self.steps), thought=thought, **kwargs)
        self.steps.append(step)
        return step

    def to_text(self) -> str:
        lines = []
        for s in self.steps:
            lines.append(f"Step {s.index + 1}: {s.thought}")
            if s.action:
                lines.append(f"  Action: {s.action}")
        if self.final_answer:
            lines.append(f"Final Answer: {self.final_answer}")
        return "\n".join(lines)


@dataclass
class DriftReport:
    """Output of the drift detector."""

    report_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    drift_score: float = 0.0
    drifted: bool = False
    category: DriftCategory = DriftCategory.NONE
    rationale: str = ""
    features: dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "drift_score": self.drift_score,
            "drifted": self.drifted,
            "category": self.category.value,
            "rationale": self.rationale,
            "features": self.features,
            "timestamp": self.timestamp,
        }


@dataclass
class PerturbationResult:
    """A perturbation applied to a prompt and the trace it induced."""

    kind: PerturbationKind
    original_prompt: str
    perturbed_prompt: str
    description: str
    expected_target_drift: DriftCategory
    severity: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CorrectionResult:
    """Result of one drift-correction loop."""

    loop_index: int
    drift_before: DriftReport
    drift_after: DriftReport
    correction_prompt: str
    corrected: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_index": self.loop_index,
            "drift_before": self.drift_before.to_dict(),
            "drift_after": self.drift_after.to_dict(),
            "corrected": self.corrected,
            "notes": self.notes,
        }


@dataclass
class RunRecord:
    """Aggregated record of a single end-to-end DriftGuard run."""

    run_id: str
    objective: TaskObjective
    perturbations: list[PerturbationResult] = field(default_factory=list)
    initial_trace: ReasoningTrace | None = None
    corrections: list[CorrectionResult] = field(default_factory=list)
    final_trace: ReasoningTrace | None = None
    final_drift: DriftReport | None = None
    recovered: bool = False
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
