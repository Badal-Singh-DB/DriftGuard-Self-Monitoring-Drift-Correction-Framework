"""Tests for DriftGuard."""

import pytest
from driftguard.core.types import TaskObjective, DriftCategory, PerturbationKind


def test_task_objective():
    obj = TaskObjective(
        task_id="test",
        task_type="reasoning",
        prompt="Test prompt",
        success_criteria=["criteria1"],
    )
    assert obj.task_id == "test"
    assert obj.task_type == "reasoning"


def test_drift_categories():
    assert DriftCategory.NONE.value == "none"
    assert DriftCategory.TOPIC_SHIFT.value == "topic_shift"


def test_perturbation_kinds():
    assert PerturbationKind.ADVERSARIAL_PROMPT.value == "adversarial_prompt"
    assert PerturbationKind.NONE.value == "none"