"""
CLI for evaluating the OrchestratorAgent and persisting generated plans.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from arc1d.config import default_output_root, get_config_value, load_config
from arc1d.data_loader import load_dataset
from arc1d.detector import ObjectDetector1D, RuleSpec
from arc1d.library import FunctionLibrary
from arc1d.orchestrator import OrchestratorAgent
from arc1d.plan import Plan
from arc1d.primitives import Grid1D, Object1D
from arc1d.utils import (
    build_openai_client,
    deserialize_objects,
    resolve_dataset_path,
    results_file_path,
    grid_key,
)
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the orchestrator to produce a plan JSON.")
    parser.add_argument("--path", required=True, help="Dataset JSON or directory.")
    parser.add_argument("--task", help="Relative JSON path when --path is a directory.")
    parser.add_argument("--model", default=None, help="OpenAI model for LLM calls.")
    parser.add_argument("--api-key", default=None, help="OpenAI API key.")
    parser.add_argument("--output-root", default=None, help="Directory to store evaluation outputs.")
    parser.add_argument("--detector-json", help="Optional detector evaluation JSON to bypass LLM detection.")
    parser.add_argument("--config", help="Optional YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_path = resolve_dataset_path(Path(args.path), args.task)
    dataset = load_dataset(str(dataset_path))
    model_name = args.model or get_config_value(config, ("orchestrator", "model")) or get_config_value(
        config, ("openai", "model")
    ) or "gpt-4o-mini"
    detector_model = get_config_value(config, ("detector", "model"), model_name)
    developer_model = get_config_value(config, ("developer", "model"), model_name)
    api_key = args.api_key or get_config_value(config, ("openai", "api_key"))
    output_root = Path(args.output_root or default_output_root(config))

    client = build_openai_client(api_key)

    print("Preparing detector and orchestrator...")
    detector = _detector_from_inputs(args.detector_json, client, detector_model)
    library = FunctionLibrary()
    orchestrator = OrchestratorAgent(
        detector,
        library,
        openai_client=client,
        model_name=model_name,
        developer_model=developer_model,
        output_root=output_root,
    )
    baseline_functions = set(library.functions.keys())

    print("Generating plan with orchestrator...")
    plan = orchestrator.train(dataset)
    developer_records = orchestrator.developer.get_function_records()
    new_functions = [name for name in library.functions.keys() if name not in baseline_functions]

    payload = {
        "dataset": dataset.uuid,
        "plan": plan.to_json(),
        "functions": _functions_payload(new_functions, library, developer_records, detector.rule_spec),
    }

    output_path = results_file_path(dataset_path, output_root, "plan.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Plan written to {output_path}")


def _detector_from_inputs(detector_json: str | None, client: Any, model: str) -> ObjectDetector1D:
    if not detector_json:
        return ObjectDetector1D(openai_client=client, model_name=model)

    data = json.loads(Path(detector_json).read_text(encoding="utf-8"))
    objects_by_grid = data.get("objects_by_grid", {})
    rule_spec = data.get("rule_spec")
    return _StaticDetector(objects_by_grid, rule_spec)


def _functions_payload(
    new_functions: List[str],
    library: FunctionLibrary,
    developer_records: Dict[str, Dict[str, Any]],
    rule_spec: RuleSpec | None,
) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for name in new_functions:
        record = developer_records.get(name)
        if record:
            payload.append({"name": name, "source": "developer", **record})
        else:
            payload.append({"name": name, "source": "detector", "rule_spec": rule_spec})
    return payload


class _StaticDetector(ObjectDetector1D):
    """
    Simple detector that replays serialized object detections instead of calling the LLM.
    """

    def __init__(self, objects_by_grid: Dict[str, List[Dict[str, Any]]], rule_spec: RuleSpec | None) -> None:
        super().__init__(openai_client=None)
        self._objects_by_grid = objects_by_grid
        self._rule_spec = rule_spec

    def learn_from_pairs(self, pairs: List) -> None:  # type: ignore[override]
        # Nothing to learn; detections are precomputed.
        return

    def detect(self, grid: Grid1D) -> List[Object1D]:
        key = grid_key(grid.to_colors())
        serialized = self._objects_by_grid.get(key)
        if serialized is None:
            raise ValueError("No precomputed detections available for the supplied grid.")
        return deserialize_objects(serialized)
