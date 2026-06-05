"""
CLI for evaluating the Executor on a provided plan and optional function specs.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

from arc1d.config import default_output_root, get_config_value, load_config
from arc1d.data_loader import load_dataset
from arc1d.detector import ObjectDetector1D
from arc1d.executor import Executor
from arc1d.library import FunctionLibrary, TypedFunction
from arc1d.nl_function import NLFunction
from arc1d.plan import Plan
from arc1d.primitives import Grid1D, Object1D
from arc1d.utils import build_openai_client, resolve_dataset_path, results_file_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the executor using a plan JSON.")
    parser.add_argument("--path", required=True, help="Dataset JSON or directory.")
    parser.add_argument("--task", help="Relative JSON path when --path is a directory.")
    parser.add_argument("--plan-json", required=True, help="JSON produced by evaluate_orchestrator.py.")
    parser.add_argument(
        "--input-source",
        choices=["train", "test"],
        default="train",
        help="Which dataset split to use as executor input.",
    )
    parser.add_argument("--index", type=int, default=0, help="Index within the selected split.")
    parser.add_argument("--output-root", default=None, help="Directory to store evaluation outputs.")
    parser.add_argument("--model", default=None, help="OpenAI model for executor LLM steps.")
    parser.add_argument("--api-key", default=None, help="OpenAI API key.")
    parser.add_argument(
        "--objects-json",
        help="Optional path to detector metadata JSON for the selected input (mirrors orchestrator context).",
    )
    parser.add_argument("--config", help="Optional YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_path = resolve_dataset_path(Path(args.path), args.task)
    dataset = load_dataset(str(dataset_path))

    plan_data = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
    library = FunctionLibrary()
    _register_custom_functions(plan_data.get("functions", []), library)

    plan = Plan()
    step_entries = plan_data.get("steps") or plan_data.get("plan") or []
    for entry in step_entries:
        arguments = entry.get("arguments", [])
        if isinstance(arguments, dict):
            ordered_args = OrderedDict(arguments.items())
        else:
            ordered_args = OrderedDict(
                (arg.get("name") or f"arg{idx}", arg.get("value"))
                for idx, arg in enumerate(arguments)
                if isinstance(arg, dict)
            )
        nl_function = NLFunction(
            name=entry.get("function"),
            input_types=entry.get("input_types", []),
            output_type=entry.get("output_type", "object"),
            description=entry.get("description", ""),
            arg_values=ordered_args,
        )
        plan.add_nl_function(nl_function)

    input_colors = _select_input_colors(dataset, args.input_source, args.index)
    model_name = (
        args.model
        or get_config_value(config, ("executor", "model"))
        or get_config_value(config, ("openai", "model"))
        or "gpt-4o-mini"
    )
    api_key = args.api_key or get_config_value(config, ("openai", "api_key"))
    client = build_openai_client(api_key) if api_key else None
    print("Executing plan via executor...")
    executor = Executor(
        library,
        openai_client=client,
        model_name=model_name,
        show_progress=bool(config.get("executor", {}).get("show_progress", True)),
        verbose=bool(config.get("executor", {}).get("verbose", False)),
    )
    output_root = Path(args.output_root or default_output_root(config))
    trace_filename = f"executor_trace_{args.input_source}_{args.index}.json"
    trace_path = results_file_path(dataset_path, output_root, trace_filename)
    metadata = None
    if args.objects_json:
        objects_path = Path(args.objects_json)
        if not objects_path.exists():
            raise FileNotFoundError(f"Objects metadata file '{objects_path}' not found.")
        metadata = json.loads(objects_path.read_text(encoding="utf-8"))
    prediction = executor.execute(plan, Grid1D(input_colors), trace_path=trace_path, metadata=metadata)

    payload = {
        "input_source": args.input_source,
        "index": args.index,
        "input": input_colors,
        "prediction": prediction.to_colors(),
    }
    output_path = results_file_path(dataset_path, output_root, "executor.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Executor output stored at {output_path}")


def _register_custom_functions(functions: List[Dict[str, Any]], library: FunctionLibrary) -> None:
    for entry in functions:
        name = entry["name"]
        if name in library.functions:
            continue
        source = entry.get("source")
        if source == "detector":
            spec = entry.get("rule_spec")
            if spec is None:
                raise ValueError(f"No rule_spec provided for detector function '{name}'.")

            rule = ObjectDetector1D.build_rule_from_spec(spec)

            def detection_impl(grid: Grid1D, rule=rule) -> Object1D:
                objects = rule(grid)
                return objects[0] if objects else Object1D([])

            library.add_function(TypedFunction(name, ["grid"], "object", detection_impl))
        elif source == "developer":
            nl_blob = entry.get("nl_function")
            if nl_blob:
                arg_values = OrderedDict(
                    (arg.get("name"), arg.get("value")) for arg in nl_blob.get("arguments", []) if isinstance(arg, dict)
                )
                nl_function = NLFunction(
                    name=nl_blob.get("function", name),
                    input_types=nl_blob.get("input_types", []),
                    output_type=nl_blob.get("output_type", "object"),
                    description=nl_blob.get("description", ""),
                    arg_values=arg_values,
                )
                library.register_nl_function(nl_function)
                continue

            record = entry.get("meta_step") or {}
            spec = entry.get("spec") or {}
            arg_values = OrderedDict((k, v) for k, v in (record.get("arg_values") or {}).items())
            description = str(spec.get("description") or "").strip()
            instructions = spec.get("instructions")
            if isinstance(instructions, list) and instructions:
                bullet = "\n".join(f"- {str(item).strip()}" for item in instructions if str(item).strip())
                description = f"{description}\n{bullet}" if description else bullet
            nl_function = NLFunction(
                name=record.get("function_name", name),
                input_types=record.get("input_types", []),
                output_type=record.get("output_type", "object"),
                description=description,
                arg_values=arg_values,
            )
            library.register_nl_function(nl_function)


def _select_input_colors(dataset, source: str, index: int) -> List[int]:
    if source == "train":
        training = dataset.get_training_data()
        if index >= len(training):
            raise IndexError("Training index out of range.")
        return training[index][0]
    test_inputs = dataset.get_test_inputs()
    if index >= len(test_inputs):
        raise IndexError("Test index out of range.")
    return test_inputs[index]


if __name__ == "__main__":
    main()
