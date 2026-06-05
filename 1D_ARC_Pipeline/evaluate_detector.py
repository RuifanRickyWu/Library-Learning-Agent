"""
Standalone CLI for evaluating the ObjectDetector1D agent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arc1d.config import default_output_root, get_config_value, load_config
from arc1d.data_loader import load_dataset
from arc1d.detector import ObjectDetector1D
from arc1d.primitives import Grid1D
from arc1d.utils import (
    build_openai_client,
    grid_key,
    resolve_dataset_path,
    results_file_path,
    serialize_object,
)
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the detector on a specific dataset.")
    parser.add_argument("--path", required=True, help="Dataset JSON or directory.")
    parser.add_argument("--task", help="Relative JSON path when --path is a directory.")
    parser.add_argument("--model", default=None, help="OpenAI model for the detector.")
    parser.add_argument("--api-key", default=None, help="OpenAI API key.")
    parser.add_argument("--output-root", default=None, help="Directory to store evaluation outputs.")
    parser.add_argument("--config", help="Optional YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_path = resolve_dataset_path(Path(args.path), args.task)
    dataset = load_dataset(str(dataset_path))
    model_name = args.model or get_config_value(config, ("detector", "model")) or get_config_value(
        config, ("openai", "model")
    ) or "gpt-4o-mini"
    api_key = args.api_key or get_config_value(config, ("openai", "api_key"))
    output_root = Path(args.output_root or default_output_root(config))

    client = build_openai_client(api_key)
    print("Learning detector rule...")
    detector = ObjectDetector1D(openai_client=client, model_name=model_name)
    detector.learn_from_pairs(dataset.get_training_data())

    objects_by_grid: dict[str, list[dict]] = {}
    training_summary = []

    for idx, (input_colors, output_colors) in enumerate(
        tqdm(dataset.get_training_data(), desc="Training detections", unit="pair")
    ):
        training_summary.append(
            {
                "index": idx,
                "input": _record_objects(detector, input_colors, objects_by_grid),
                "output": _record_objects(detector, output_colors, objects_by_grid),
            }
        )

    test_summary = []
    for idx, colors in enumerate(tqdm(dataset.get_test_inputs(), desc="Test detections", unit="grid")):
        test_summary.append({"index": idx, "input": _record_objects(detector, colors, objects_by_grid)})

    payload = {
        "dataset": dataset.uuid,
        "rule_description": detector.rule_description,
        "rule_spec": detector.rule_spec,
        "training": training_summary,
        "test": test_summary,
        "objects_by_grid": objects_by_grid,
    }

    output_path = results_file_path(dataset_path, output_root, "detector.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Detector evaluation saved to {output_path}")


def _record_objects(detector: ObjectDetector1D, colors: list[int], store: dict[str, list[dict]]) -> dict:
    grid = Grid1D(colors)
    objects = detector.detect(grid)
    serialized = [serialize_object(obj) for obj in objects]
    store[grid_key(colors)] = serialized
    return {"colors": colors, "objects": serialized}


if __name__ == "__main__":
    main()
