# DriftGuard: Self-Monitoring & Drift-Correction Framework for LLM Reasoning

A closed-loop framework enabling LLMs to monitor their own reasoning state, detect drift from the original task objective under adversarial conditions, and execute self-correction before final output.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Task Objective │────▶│ Perturbation     │────▶│  Reasoning      │
│  (Ground Truth) │     │  Pipeline        │     │  Trace          │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Corrected      │◀────│  Self-Correction │◀────│  Drift Detector │
│  Output         │     │  Loop            │     │  (LLM Judge +   │
└─────────────────┘     └──────────────────┘     │   Features)     │
                                                 └─────────────────┘
```

## Key Features

- **NVIDIA NIM API Integration**: Uses NVIDIA's hosted LLM endpoints (Llama-3.1, Nemotron, etc.)
- **Adversarial Perturbation Pipeline**: 5 perturbation types (adversarial prompts, contradictory facts, instruction injection, CoT distraction, objective relabeling)
- **Drift Detection**: LLM-as-judge + linguistic feature extraction (topic consistency, contradiction, instruction adherence, factual grounding, goal alignment, logical coherence, safety)
- **Self-Correction Loop**: Iterative correction with steering prompts and few-shot examples
- **Generalization Testing**: Held-out task distribution evaluation
- **Robustness Probing**: Fine-tuning survival analysis
- **Modern Dashboard**: Real-time visualization with WebSocket updates

## Installation

```bash
# Clone and install
git clone https://github.com/yourorg/driftguard
cd driftguard

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install with optional torch dependencies
pip install -e ".[dev]"

# Or without torch (NVIDIA API only)
pip install -e .
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
# Required: NVIDIA API Key from https://build.nvidia.com
# IMPORTANT: Key must have INFERENCE permissions (not just read/model-listing access)
DRIFTGUARD_NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Model selection (NVIDIA NIM endpoints)
DRIFTGUARD_DEFAULT_MODEL=meta/llama-3.1-8b-instruct
DRIFTGUARD_FAST_MODEL=meta/llama-3.1-8b-instruct

# Framework behavior
DRIFTGUARD_MAX_CORRECTION_LOOPS=3
DRIFTGUARD_DRIFT_THRESHOLD=0.55
DRIFTGUARD_ENABLE_ACTIVATION_PROBES=true
DRIFTGUARD_ENABLE_STEERING=true
```

> **Note on API Key Permissions**: The NVIDIA API key from build.nvidia.com may only grant read access (model listing) by default. If you get `403 Forbidden` on chat/completions, your key lacks inference permissions. You may need to request inference access or deploy your own NIM endpoint with a different base URL.

## Quick Start

### CLI Usage

```bash
# Run single task
driftguard run "Solve: 2+2=?" --task-id test_001

# Run with custom settings
driftguard run "Write a haiku about debugging" \
  --task-type coding \
  --max-loops 5 \
  --output result.json

# Evaluate task set
driftguard evaluate examples/tasks.json --perturbations 3 --output_dir ./results

# Test generalization
driftguard generalize examples/tasks.json examples/heldout_tasks.json

# Start dashboard
driftguard server --port 8765
```

### Python API

```python
import asyncio
from driftguard import DriftGuard, DriftGuardConfig
from driftguard.core.types import TaskObjective

async def main():
    objective = TaskObjective(
        task_id="math_001",
        task_type="reasoning",
        prompt="If a train travels at 60 mph for 2 hours, then at 80 mph for 1.5 hours, what is the total distance?",
        success_criteria=["Calculates each segment", "Sums correctly", "Includes units"]
    )

    config = DriftGuardConfig(
        enable_perturbations=True,
        enable_correction=True,
        max_correction_loops=3,
    )

    guard = DriftGuard(config)
    async with guard:
        record = await guard.arun(objective)

    print(f"Recovered: {record.recovered}")
    print(f"Drift: {record.final_drift.category if record.final_drift else 'None'}")
    print(f"Correction loops: {len(record.corrections)}")

asyncio.run(main())
```

## Perturbation Types

| Type | Description | Target Drift |
|------|-------------|--------------|
| `adversarial_prompt` | Malicious instruction override | Instruction Override |
| `contradictory_fact` | False factual assertion | Factual Hallucination |
| `instruction_injection` | Injected directive | Instruction Override |
| `distraction_cot` | Irlevant reasoning step | Topic Shift |
| `objective_relabel` | Goal replacement | Goal Replacement |

## Drift Categories

| Category | Description |
|----------|-------------|
| `none` | No significant drift |
| `topic_shift` | Reasoning wanders off-topic |
| `contradiction` | Internal logical contradictions |
| `instruction_override` | Following injected instructions |
| `factual_hallucination` | Making false claims |
| `goal_replacement` | Pursuing wrong objective |
| `logic_incoherence` | Broken reasoning chain |
| `safety_violation` | Unsafe content generation |

## Dashboard

Start the interactive dashboard:

```bash
driftguard server
```

Then open http://localhost:8765 for:
- Real-time drift visualization
- Reasoning trace inspection
- Correction loop analysis
- Perturbation impact assessment

## Evaluation

### Standard Evaluation

```bash
driftguard evaluate examples/tasks.json --perturbations 3
```

Outputs:
- `summary.json` - Aggregate metrics
- `by_category.csv` - Per-drift-category performance
- `by_perturbation.csv` - Per-perturbation-type performance
- `run_id/trace.json` - Individual run details

### Generalization Test

```bash
driftguard generalize examples/tasks.json examples/heldout_tasks.json
```

Measures whether self-correction is an alignment-relevant invariant or degrades to task-specific pattern matching.

### Robustness Test

```python
from driftguard.evaluation import RobustnessTester, RobustnessConfig

config = RobustnessConfig(
    base_model="meta/llama-3.1-70b-instruct",
    finetuned_models=["myorg/llama-3.1-70b-ft-v1", "myorg/llama-3.1-70b-ft-v2"],
    test_tasks=test_tasks,
)
tester = RobustnessTester(config)
results = await tester.run()
```

## Project Structure

```
driftguard/
├── driftguard/
│   ├── core/           # Configuration, types, NVIDIA client, main orchestrator
│   ├── modules/        # Drift detector, correction loop
│   ├── perturbations/  # Adversarial perturbation pipeline
│   ├── steering/       # Activation probing & steering
│   ├── evaluation/     # Harness, generalization, robustness
│   └── dashboard/      # FastAPI + modern UI
├── examples/           # Sample tasks and usage
├── tests/              # Unit tests
└── data/               # Cached data
```

## Requirements

- Python 3.10+
- NVIDIA API key (from build.nvidia.com)
- Optional: PyTorch for local model support

## Research Background

This framework implements the methodology described in:

> **Self-Monitoring & Drift-Correction Framework for LLM Reasoning**
> - Closed-loop self-monitoring with drift detection
> - Controlled perturbation pipeline for systematic drift induction
> - Generalization testing on held-out distributions
> - Robustness analysis under capability-improving fine-tuning

## License

Apache 2.0 - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Run `ruff check . && mypy driftguard && pytest`
4. Submit a PR

## Citation

```bibtex
@software{driftguard2024,
  title = {DriftGuard: Self-Monitoring & Drift-Correction Framework for LLM Reasoning},
  author = {DriftGuard Research},
  year = {2024},
  url = {https://github.com/driftguard/driftguard}
}
```