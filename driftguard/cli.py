"""CLI entry point for DriftGuard."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from driftguard.core.config import get_settings
from driftguard.core.guard import DriftGuard, DriftGuardConfig
from driftguard.core.types import TaskObjective
from driftguard.evaluation.harness import EvaluationHarness, EvaluationConfig
from driftguard.evaluation.generalization import GeneralizationTester, GeneralizationConfig

app = typer.Typer(
    name="driftguard",
    help="Self-Monitoring & Drift-Correction Framework for LLM Reasoning",
    no_args_is_help=True,
)
console = Console()


@app.command()
def run(
    prompt: Annotated[str, typer.Argument(help="Task prompt")],
    task_id: Annotated[str, typer.Option(help="Task identifier")] = "cli_task",
    task_type: Annotated[str, typer.Option(help="Task type")] = "reasoning",
    max_loops: Annotated[int, typer.Option(help="Max correction loops")] = 3,
    no_perturbations: Annotated[bool, typer.Option(help="Disable perturbations")] = False,
    no_correction: Annotated[bool, typer.Option(help="Disable correction")] = False,
    output: Annotated[Path | None, typer.Option(help="Output JSON file")] = None,
):
    """Run DriftGuard on a single task."""
    settings = get_settings()
    console.print(f"[bold cyan]DriftGuard[/] v0.1.0 - Running task: {task_id}")

    objective = TaskObjective(
        task_id=task_id,
        task_type=task_type,
        prompt=prompt,
        success_criteria=[],
    )

    config = DriftGuardConfig(
        enable_perturbations=not no_perturbations,
        enable_correction=not no_correction,
        max_correction_loops=max_loops,
    )

    async def _run():
        guard = DriftGuard(config)
        async with guard:
            record = await guard.arun(objective)

        _display_results(record, console)

        if output:
            _save_record(record, output)
            console.print(f"[green]Results saved to {output}[/]")

    asyncio.run(_run())


@app.command()
def evaluate(
    tasks_file: Annotated[Path, typer.Argument(help="JSON file with tasks")],
    perturbations: Annotated[int, typer.Option(help="Perturbations per task")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Output directory")] = Path("./eval_results"),
):
    """Run evaluation on a set of tasks."""
    tasks = _load_tasks(tasks_file)
    console.print(f"[bold]Evaluating {len(tasks)} tasks with {perturbations} perturbations each[/]")

    config = EvaluationConfig(output_dir=output_dir)
    harness = EvaluationHarness(config)

    async def _eval():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Running evaluation...", total=len(tasks))
            metrics = await harness.evaluate(tasks, perturbations)
            progress.update(task, completed=len(tasks))

        _display_metrics(metrics, console)

    asyncio.run(_eval())


@app.command()
def generalize(
    train_file: Annotated[Path, typer.Argument(help="Training tasks JSON")],
    test_file: Annotated[Path, typer.Argument(help="Test tasks JSON")],
    perturbations: Annotated[int, typer.Option(help="Perturbations per task")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Output directory")] = Path("./generalization_results"),
):
    """Test generalization to held-out task distributions."""
    train_tasks = _load_tasks(train_file)
    test_tasks = _load_tasks(test_file)

    config = GeneralizationConfig(
        train_tasks=train_tasks,
        test_tasks=test_tasks,
        perturbations_per_task=perturbations,
        output_dir=output_dir,
    )
    tester = GeneralizationTester(config)

    async def _gen():
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
            task = progress.add_task("Testing generalization...", total=None)
            results = await tester.run()
            progress.update(task, completed=100)

        console.print("[bold]Generalization Results:[/]")
        console.print(json.dumps(results, indent=2, default=str))

    asyncio.run(_gen())


@app.command()
def server(
    host: Annotated[str, typer.Option(help="Host to bind")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind")] = 8765,
):
    """Start the DriftGuard dashboard server."""
    import uvicorn
    console.print(f"[bold]Starting DriftGuard dashboard at http://{host}:{port}[/]")
    uvicorn.run("driftguard.dashboard.app:app", host=host, port=port, reload=True)


def _load_tasks(path: Path) -> list[TaskObjective]:
    with open(path) as f:
        data = json.load(f)
    return [TaskObjective(**t) for t in data]


def _display_results(record, console: Console):
    table = Table(title=f"Run: {record.run_id}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Task", record.objective.task_id)
    table.add_row("Perturbations", str(len(record.perturbations)))
    table.add_row("Drift Detected", "Yes" if record.final_drift and record.final_drift.drifted else "No")
    if record.final_drift:
        table.add_row("Drift Category", record.final_drift.category.value)
        table.add_row("Drift Score", f"{record.final_drift.drift_score:.3f}")
    table.add_row("Correction Loops", str(len(record.corrections)))
    table.add_row("Recovered", "[green]Yes[/]" if record.recovered else "[red]No[/]")

    console.print(table)

    if record.corrections:
        corr_table = Table(title="Correction Loops")
        corr_table.add_column("Loop", style="cyan")
        corr_table.add_column("Before", style="yellow")
        corr_table.add_column("After", style="green")
        corr_table.add_column("Corrected", style="white")
        for c in record.corrections:
            corr_table.add_row(
                str(c.loop_index + 1),
                f"{c.drift_before.drift_score:.2f} ({c.drift_before.category.value})",
                f"{c.drift_after.drift_score:.2f} ({c.drift_after.category.value})",
                "[green]✓[/]" if c.corrected else "[yellow]~[/]",
            )
        console.print(corr_table)


def _display_metrics(metrics, console: Console):
    table = Table(title="Evaluation Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    for key, value in {
        "Total Runs": metrics.total_runs,
        "Perturbed Runs": metrics.perturbed_runs,
        "Drift Detected": metrics.drift_detected,
        "Drift Corrected": metrics.drift_corrected,
        "Recovery Rate": f"{metrics.recovery_rate:.1%}",
        "Detection Accuracy": f"{metrics.detection_accuracy:.1%}",
        "Correction Success Rate": f"{metrics.correction_success_rate:.1%}",
        "Avg Correction Loops": f"{metrics.avg_correction_loops:.1f}",
        "Avg Drift Score (Before)": f"{metrics.avg_drift_score_before:.3f}",
        "Avg Drift Score (After)": f"{metrics.avg_drift_score_after:.3f}",
    }.items():
        table.add_row(key, str(value))

    console.print(table)

    if metrics.by_category:
        cat_table = Table(title="By Drift Category")
        cat_table.add_column("Category", style="cyan")
        cat_table.add_column("Total", style="white")
        cat_table.add_column("Detected", style="yellow")
        cat_table.add_column("Corrected", style="green")
        cat_table.add_column("Detection Rate", style="white")
        cat_table.add_column("Correction Rate", style="white")
        for cat, stats in metrics.by_category.items():
            det_rate = stats["detected"] / stats["total"] if stats["total"] else 0
            corr_rate = stats["corrected"] / stats["detected"] if stats["detected"] else 0
            cat_table.add_row(cat, str(stats["total"]), str(stats["detected"]), str(stats["corrected"]),
                            f"{det_rate:.1%}", f"{corr_rate:.1%}")
        console.print(cat_table)


def _save_record(record, path: Path):
    data = {
        "run_id": record.run_id,
        "objective": {
            "task_id": record.objective.task_id,
            "task_type": record.objective.task_type,
            "prompt": record.objective.prompt,
        },
        "perturbations": [p.__dict__ for p in record.perturbations],
        "corrections": [c.to_dict() for c in record.corrections],
        "final_drift": record.final_drift.to_dict() if record.final_drift else None,
        "recovered": record.recovered,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


if __name__ == "__main__":
    app()