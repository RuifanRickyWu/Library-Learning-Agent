"""
CLI that exercises the DeveloperAgent on provided meta-step specifications.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arc1d.config import default_output_root, get_config_value, load_config
from arc1d.data_loader import load_dataset
from arc1d.library import FunctionLibrary
from arc1d.developer import DeveloperAgent
from arc1d.meta_step import TypedMetaStep
from arc1d.utils import build_openai_client, resolve_dataset_path, results_file_path
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the developer on a list of meta-step specifications.")
    parser.add_argument("--path", required=True, help="Dataset JSON or directory (for result structuring).")
    parser.add_argument("--task", help="Relative JSON path when --path is a directory.")
    parser.add_argument("--spec-file", required=True, help="Path to a JSON file with meta-step definitions.")
    parser.add_argument("--model", default=None, help="OpenAI model for the developer.")
    parser.add_argument("--api-key", default=None, help="OpenAI API key.")
    parser.add_argument("--output-root", default=None, help="Directory to store evaluation outputs.")
    parser.add_argument("--config", help="Optional YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_path = resolve_dataset_path(Path(args.path), args.task)
    # Load dataset purely to validate path exists and to reuse uuid if needed later.
    dataset = load_dataset(str(dataset_path))

    model_name = args.model or get_config_value(config, ("developer", "model")) or get_config_value(
        config, ("openai", "model")
    ) or "gpt-4o-mini"
    api_key = args.api_key or get_config_value(config, ("openai", "api_key"))
    output_root = Path(args.output_root or default_output_root(config))

    client = build_openai_client(api_key)
    library = FunctionLibrary()
    developer = DeveloperAgent(library, openai_client=client, model_name=model_name)

    specs = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
    if isinstance(specs, dict):
        specs = [specs]

    functions_output = []
    print("Developing requested functions...")
    for entry in tqdm(specs, desc="Meta-steps", unit="step"):
        meta_step = TypedMetaStep(
            function_name=entry["function_name"],
            arg_values=entry.get("arg_values", {}),
            input_types=entry["input_types"],
            output_type=entry["output_type"],
        )
        developer.develop(meta_step)
        record = developer.get_function_records().get(meta_step.function_name)
        functions_output.append({"function": meta_step.function_name, "record": record})

    payload = {
        "dataset": dataset.uuid,
        "functions": functions_output,
    }
    output_path = results_file_path(dataset_path, output_root, "developer.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Developer evaluation saved to {output_path}")


if __name__ == "__main__":
    main()
