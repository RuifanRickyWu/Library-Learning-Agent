# 1-D ARC Agentic Framework

This repository contains an object-oriented implementation of an LLM-driven agentic system for the 1-D ARC benchmark. Every cognitive agent (detector, orchestrator, developer) issues prompts to an OpenAI model and parses its structured responses while the supporting Python code enforces the type system and executes plans.

## Project Layout

```
arc1d/
├── data_loader.py    # ARCDataset utilities
├── primitives.py     # Pixel/Object/Grid primitives
├── detector.py       # LLM-powered object detector
├── meta_step.py      # Meta-step representation
├── plan.py           # Ordered list of meta-steps
├── library.py        # Typed NL functions
├── librarian.py      # Library lookup agent
├── developer.py      # LLM-backed function synthesis
├── orchestrator.py   # LLM plan construction logic
├── executor.py       # Applies plans to grids
├── validator.py      # Accuracy helpers
└── utils.py          # General helpers
```

A reference dataset is included under `data/1D_ARC/1d_denoising_1c_40.json`.

## Running the System

Install Python 3.11+, create a virtual environment, and install dependencies:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Provide an API key via `OPENAI_API_KEY`, `--api-key`, or `config.yaml` and run:

```
python3 main.py --path data/1D_ARC --task 1d_denoising_1c/1d_denoising_1c_40.json --config config.yaml --validate
```

`--validate` optionally reports reconstruction accuracy on the training pairs.

### Configuration

Agent defaults live in `config.yaml`:

```yaml
openai:
  api_key: "YOUR_API_KEY"
  model: "gpt-4o-mini"
detector:
  model: "gpt-4o-mini"
orchestrator:
  model: "gpt-4o-mini"
  votes: 5
developer:
  model: "gpt-4o-mini"
executor:
  show_progress: true
  verbose: false
paths:
  output_root: "results"
```

Pass `--config config.yaml` (or rely on `run_arc.sh`, which uses it automatically) to keep agent settings in one place. CLI arguments still override config values when provided.

### Prompt Templates

LLM prompts for the detector, orchestrator and developer live under `prompts/`. Each template is a plain text file with `{placeholders}` that the corresponding agent fills at runtime, making it easy to customise prompting strategies without editing Python code. Every raw LLM response is cached under `llm_responses/<agent>/timestamp_identifier.txt` for debugging and reproducibility. The detector also emits rich metadata (pixels and objects) per grid, and the orchestrator persists both the natural-language plan (`plan_raw_attempt_*.json`) and the grounded NL function list (`plan_typed.json`) under `results/<task>/<file>/`. Executor predictions for each training/test sample, detector metadata, and the developer’s new function specifications are also persisted in this folder, enabling full replay of every agent’s contribution.

### NL Functions

The function library keeps a catalogue of NLFunction objects (name, signature, description, scalar args). The catalogue is cached to both JSON and pickle files under `library_cache/` so that every run (including the orchestrator prompt) has access to the same reference library without querying the LLM again. Whenever the developer creates a new function it is appended to this catalogue and saved automatically. The orchestrator can also run multiple “votes” (see `orchestrator.votes` in the config) and the executor will majority-vote the final predictions across those generated plans.

### NL Functions

Each orchestrator step is represented as an `NLFunction` object that carries the natural-language description, argument bindings and typed signature. Plans store these NL functions alongside the grounded `TypedMetaStep`s so they can be serialized to JSON, inspected, or executed directly through the executor/library.

## Tests

Unit tests mock the LLM client to exercise primitives, detector parsing, library functions and the end-to-end pipeline. Execute them with:

```
python3 -m pytest
```

## Agent Evaluation

Each agent exposes a standalone CLI that writes JSON outputs under `results/<task>/<file>/...`:

- Detector: `python3 evaluate_detector.py --path data/1D_ARC --task 1d_denoising_1c/1d_denoising_1c_40.json --config config.yaml`
- Orchestrator: `python3 evaluate_orchestrator.py --path data/1D_ARC --task 1d_denoising_1c/1d_denoising_1c_40.json --config config.yaml --detector-json results/1d_denoising_1c/1d_denoising_1c_40/detector.json`
- Developer: `python3 evaluate_developer.py --path data/1D_ARC --task 1d_denoising_1c/1d_denoising_1c_40.json --spec-file meta_steps.json --config config.yaml`
- Executor: `python3 evaluate_executor.py --path data/1D_ARC --task 1d_denoising_1c/1d_denoising_1c_40.json --plan-json results/1d_denoising_1c/1d_denoising_1c_40/plan.json --input-source train --index 0 --config config.yaml`

Detector and orchestrator evaluations persist detection specs and plan metadata so subsequent developer/executor runs can operate purely from these JSON artefacts.

## Convenience Script

`run_arc.sh` automates environment setup when datasets are organised by task directories (e.g. `data/1D_ARC/<task>/<task>.json>`):

```
./run_arc.sh data/1D_ARC 1d_denoising_1c/1d_denoising_1c_40.json config.yaml
```

The script creates `.venv` if needed, installs `requirements.txt`, and invokes `main.py --validate` while forwarding the optional config file (falling back to `./config.yaml` if present).
