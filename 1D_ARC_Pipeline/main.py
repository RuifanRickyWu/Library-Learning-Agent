"""
Command-line entry point for the 1-D ARC agentic framework.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from arc1d.config import default_output_root, get_config_value, load_config
from arc1d.data_loader import load_dataset
from arc1d.detector import ObjectDetector1D
from arc1d.executor import Executor
from arc1d.library import FunctionLibrary
from arc1d.orchestrator import OrchestratorAgent
from arc1d.primitives import Grid1D
from arc1d.validator import Validator
from arc1d.utils import build_openai_client, resolve_dataset_path, results_file_path, dataset_identifiers
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 1-D ARC agentic framework on a dataset file.")
    parser.add_argument(
        "--path",
        required=True,
        help="Path to a dataset JSON file or a directory containing ARC task folders.",
    )
    parser.add_argument(
        "--task",
        help="Relative path to the desired task JSON inside --path when --path points to a directory "
        "(e.g. 1d_denoising_1c/1d_denoising_1c_40.json).",
    )
    parser.add_argument("--model", default=None, help="OpenAI model to use for all LLM calls.")
    parser.add_argument("--api-key", default=None, help="OpenAI API key (defaults to config or OPENAI_API_KEY).")
    parser.add_argument("--validate", action="store_true", help="Validate training reconstruction accuracy.")
    parser.add_argument("--config", help="Optional YAML config file describing agent defaults.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_path = resolve_dataset_path(Path(args.path), args.task)
    print("Loading dataset...")
    dataset = load_dataset(str(dataset_path))
    model_name = (
        args.model
        or get_config_value(config, ("orchestrator", "model"))
        or get_config_value(config, ("openai", "model"))
        or "gpt-4o-mini"
    )
    detector_model = get_config_value(config, ("detector", "model"), model_name)
    developer_model = get_config_value(config, ("developer", "model"), model_name)
    executor_model = get_config_value(config, ("executor", "model"), model_name)
    votes = int(get_config_value(config, ("orchestrator", "votes"), 1))
    api_key = args.api_key or get_config_value(config, ("openai", "api_key"))

    client = build_openai_client(api_key)
    output_root = Path(default_output_root(config))

    test_inputs = dataset.get_test_inputs()
    vote_predictions: List[List[List[int]]] = [[] for _ in test_inputs]

    for vote_idx in range(votes):
        vote_root = output_root / f"vote_{vote_idx + 1}" if votes > 1 else output_root
        vote_root.mkdir(parents=True, exist_ok=True)

        print(f"Initialising agents for vote {vote_idx + 1}/{votes}...")
        detector = ObjectDetector1D(openai_client=client, model_name=detector_model)
        library = FunctionLibrary()
        orchestrator = OrchestratorAgent(
            detector,
            library,
            openai_client=client,
            model_name=model_name,
            developer_model=developer_model,
            output_root=vote_root,
        )
        print("Training detector and orchestrator plan...")
        plan = orchestrator.train(dataset)
        plan_path = results_file_path(
            dataset_path,
            vote_root,
            f"executor_plan_vote_{vote_idx + 1}.json",
        )
        plan_path.write_text(json.dumps({"steps": plan.to_json()}, indent=2), encoding="utf-8")
        validator = Validator()
        executor = Executor(
            library,
            validator=validator,
            openai_client=client,
            model_name=executor_model,
            show_progress=bool(get_config_value(config, ("executor", "show_progress"), True)),
            verbose=bool(get_config_value(config, ("executor", "verbose"), False)),
        )

        if args.validate:
            print("Validating on training pairs...")
            training_data = dataset.get_training_data()
            for idx, (input_colors, output_colors) in enumerate(
                tqdm(training_data, desc=f"Validation vote {vote_idx + 1}", unit="pair")
            ):
                trace_path = results_file_path(
                    dataset_path,
                    vote_root,
                    f"executor_trace_train_{idx}.json",
                )
                input_grid = Grid1D(input_colors)
                truth = Grid1D(output_colors)
                metadata = _load_objects_metadata(dataset_path, vote_root, "train", idx)
                if metadata is None:
                    metadata = _build_detector_metadata(detector, input_grid, truth)
                prediction = executor.execute(plan, input_grid, trace_path=trace_path, metadata=metadata)
                status = "OK" if validator.validate_pair(prediction, truth) else "FAIL"
                print(f"[Vote {vote_idx + 1}] Pair {idx}: {status}")
                _store_executor_output(
                    dataset_path,
                    vote_root,
                    split="train",
                    index=idx,
                    input_colors=input_colors,
                    prediction=prediction.to_colors(),
                    target=output_colors,
                )

        print("Running on test inputs...")
        for idx, test_colors in enumerate(tqdm(test_inputs, desc=f"Testing vote {vote_idx + 1}", unit="grid")):
            orchestrator.generate_test_plan(dataset, plan, idx, test_colors)
            trace_path = results_file_path(
                dataset_path,
                vote_root,
                f"executor_trace_test_{idx}.json",
            )
            test_grid = Grid1D(test_colors)
            metadata = _load_objects_metadata(dataset_path, vote_root, "test", idx)
            if metadata is None:
                metadata = _build_detector_metadata(detector, test_grid)
            prediction = executor.execute(plan, test_grid, trace_path=trace_path, metadata=metadata)
            pred_colors = prediction.to_colors()
            print(f"[Vote {vote_idx + 1}] Test {idx}: {pred_colors}")
            vote_predictions[idx].append(pred_colors)
            _store_executor_output(
                dataset_path,
                vote_root,
                split="test",
                index=idx,
                input_colors=test_colors,
                prediction=pred_colors,
                target=None,
            )

    if votes > 1:
        print("Computing majority vote across executor outputs...")
        majority_payload = []
        for idx, predictions in enumerate(vote_predictions):
            if not predictions:
                continue
            tuples = [tuple(pred) for pred in predictions]
            winner_tuple, count = Counter(tuples).most_common(1)[0]
            winner = list(winner_tuple)
            majority_payload.append({"index": idx, "prediction": winner, "votes": count})
            print(f"Majority Test {idx}: {winner} ({count}/{votes} votes)")

        output_path = results_file_path(dataset_path, output_root, "executor_test_majority.json")
        output_path.write_text(json.dumps(majority_payload, indent=2), encoding="utf-8")


def _store_executor_output(
    dataset_path: Path,
    output_root: Path,
    split: str,
    index: int,
    input_colors: List[int],
    prediction: List[int],
    target: List[int] | None,
) -> None:
    payload = {
        "split": split,
        "index": index,
        "input": input_colors,
        "prediction": prediction,
        "target": target,
    }
    path = results_file_path(dataset_path, output_root, f"executor_{split}_{index}.json")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_objects_metadata(
    dataset_path: Path,
    vote_root: Path,
    split: str,
    index: int,
) -> Dict[str, Any] | None:
    task_name, file_stem = dataset_identifiers(dataset_path)
    target = vote_root / task_name / file_stem / f"objects_{split}_{index}.json"
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _build_detector_metadata(
    detector: ObjectDetector1D | None,
    input_grid: Grid1D,
    output_grid: Grid1D | None = None,
) -> Dict[str, Any] | None:
    if detector is None:
        return None
    payload: Dict[str, Any] = {}
    try:
        _, input_meta = detector.detect_with_metadata(input_grid)
        payload["input"] = input_meta
        if output_grid is not None:
            _, output_meta = detector.detect_with_metadata(output_grid)
            payload["output"] = output_meta
    except Exception:
        return payload or None
    return payload


if __name__ == "__main__":
    main()
