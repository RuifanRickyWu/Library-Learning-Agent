"""
Orchestrator agent coordinating LLM-driven planning for ARC tasks.
"""

from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .data_loader import ARCDataset
from .detector import ObjectDetector1D
from .developer import DeveloperAgent
from .library import FunctionLibrary, TypedFunction
from .nl_function import NLFunction
from .librarian import LibrarianAgent
from .merger import MergerAgent
from .meta_step import TypedMetaStep
from .plan import Plan
from .llm_cache import save_response
from .prompt_loader import render_prompt
from .primitives import Grid1D, Object1D
from .utils import call_llm, strip_code_fence, results_file_path


class OrchestratorAgent:
    """
    Coordinates the detector, librarian and developer to build a typed plan via the LLM.
    """

    def __init__(
        self,
        detector: ObjectDetector1D,
        library: FunctionLibrary,
        openai_client: Any | None = None,
        model_name: str = "gpt-4o-mini",
        developer_model: str | None = None,
        output_root: Path | None = None,
        max_attempts: int = 3,
    ) -> None:
        self.detector = detector
        self.library = library
        self.openai_client = openai_client
        self.model_name = model_name
        self.librarian = LibrarianAgent(library)
        dev_model = developer_model or model_name
        self.developer = DeveloperAgent(
            library,
            openai_client=openai_client,
            model_name=dev_model,
            log_dir="llm_responses/developer_logs",
        )
        self.librarian_agent = LibrarianAgent(library, openai_client=openai_client, model_name=model_name)
        self.merger = MergerAgent(openai_client=openai_client, model_name=model_name)
        self.output_root = Path(output_root) if output_root else Path("results")
        self.max_attempts = max(1, max_attempts)
        self.training_metadata_records: List[Dict[str, Any]] = []

    def train(self, dataset: ARCDataset) -> Plan:
        """
        Learn an executable plan from the dataset's training pairs using the LLM.
        """
        pairs = dataset.get_training_data()
        if not pairs:
            raise ValueError("Dataset must contain at least one training pair.")

        self.detector.learn_from_pairs(pairs)
        dataset_name = dataset.filepath.stem if hasattr(dataset, "filepath") else dataset.uuid
        detection_fn_name = f"detect_primary_object_{dataset_name}"
        self._register_detection_function(detection_fn_name)

        metadata_records = self._collect_metadata(dataset, pairs)
        self.training_metadata_records = metadata_records
        metadata_text = json.dumps(metadata_records, indent=2)

        feedback: str | None = None
        baseline_records = set(self.developer.get_function_records().keys())
        for attempt in range(1, 2):
            prompt = self._build_prompt(metadata_text, detection_fn_name, feedback)
            response_text = self._invoke_llm(prompt)
            save_response("orchestrator", response_text, f"{dataset.uuid}_attempt{attempt}")
            try:
                plan_spec = self._parse_plan_response(response_text)
                resolved_steps, librarian_log = self._resolve_steps(plan_spec, pairs[0][0])
                self._save_json(dataset, f"librarian_steps_attempt_{attempt}.json", librarian_log)
                print('Merging grounded steps with detected objects...')
                merged_steps = self.merger.merge(metadata_text, resolved_steps)
                print(f"Saving merger steps...")
                self._save_json(dataset, f"merger_steps_attempt_{attempt}.json", merged_steps)
                print('Constructing typed plan...')
                plan = self._construct_plan(merged_steps, baseline_records)
                self._save_raw_plan(dataset, plan_spec, attempt)
                self._save_typed_plan(dataset, plan)
                self._save_function_records(dataset, baseline_records)
                return plan
            except Exception as exc:
                feedback = f"Previous plan was invalid because: {exc}. Please correct the JSON plan."
                print(f"[Orchestrator] Plan attempt {attempt} failed: {exc}")
        raise ValueError("Failed to generate a valid plan after multiple attempts.")

    def _build_prompt(self, metadata_text: str, detection_fn_name: str, feedback: str | None = None) -> str:
        """
        Craft the planning prompt summarising the task and available functions.
        """
        function_catalog = json.dumps(self.librarian.list_functions_json(), indent=2)
        return render_prompt(
            "orchestrator",
            functions_description=function_catalog,
            detection_fn_name=detection_fn_name,
            training_pairs=metadata_text,
            feedback=feedback or "",
        )

    def _invoke_llm(self, prompt: str) -> str:
        if self.openai_client is None:
            raise RuntimeError("OpenAI client is not configured for OrchestratorAgent.")
        return call_llm(self.openai_client, self.model_name, prompt)

    def _parse_plan_response(self, response_text: str) -> List[Dict[str, Any]]:
        cleaned = strip_code_fence(response_text)
        print(cleaned)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM plan response is not valid JSON.") from exc
        steps = payload.get("steps") or payload.get("plan")
        if not isinstance(steps, list):
            raise ValueError("LLM plan response must contain a list of steps.")
        return steps

    def _resolve_steps(
        self,
        plan_spec: List[Dict[str, Any]],
        grid_template: List[int],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        resolved: List[Dict[str, Any]] = []
        log: List[Dict[str, Any]] = []
        grid_length = len(grid_template)

        for idx, step_spec in enumerate(plan_spec, start=1):
            if isinstance(step_spec, str):
                try:
                    step_spec = json.loads(step_spec)
                except json.JSONDecodeError:
                    continue
            if not isinstance(step_spec, dict):
                continue
            description = step_spec.get("description", "")
            function_name = step_spec.get("function")
            input_types = step_spec.get("input_types") or []
            output_type = step_spec.get("output_type") or "object"

            canonical = self.library.functions.get(function_name or "")
            if canonical:
                input_types = list(canonical.input_types)
                output_type = canonical.output_type

            arg_values = self._structured_args(step_spec.get("arguments", []), input_types)
            if function_name == "to_grid" and "length" not in arg_values:
                arg_values["length"] = grid_length

            match_info = self.librarian_agent.match(description, input_types, output_type)
            matched_name = match_info.get("function") or function_name
            needs_dev = match_info.get("needs_developer", False) or matched_name is None

            if matched_name:
                try:
                    canonical = self.library.get_function(matched_name)
                    input_types = list(canonical.input_types)
                    output_type = canonical.output_type
                except KeyError:
                    pass

            static_inputs = [t for t in input_types if t not in {"grid", "object"}]
            if len(arg_values) > len(static_inputs):
                trimmed_items = list(arg_values.items())
                keep = trimmed_items[-len(static_inputs):] if static_inputs else []
                arg_values = OrderedDict(keep)

            meta_step = TypedMetaStep(
                function_name=matched_name or f"nl_step_{idx}",
                arg_values=arg_values,
                input_types=input_types,
                output_type=output_type,
                description=description,
            )

            if needs_dev:
                self.developer.develop(meta_step)
                matched_name = meta_step.function_name

            resolved_entry = {
                "index": idx,
                "description": description,
                "function": matched_name,
                "input_types": input_types,
                "output_type": output_type,
                "arguments": [{"name": name, "value": value} for name, value in arg_values.items()],
            }
            resolved.append(resolved_entry)
            log.append({"index": idx, "description": description, "match": matched_name, "raw": match_info})

        return resolved, log

    def _construct_plan(self, steps_json: List[Dict[str, Any]], baseline_records: set[str]) -> Plan:
        plan = Plan()
        for entry in steps_json:
            arg_values = OrderedDict(
                (arg.get("name") or f"arg{idx}", arg.get("value"))
                for idx, arg in enumerate(entry.get("arguments", []))
            )
            fn_name = entry.get("function")
            canonical = self.library.functions.get(fn_name) if fn_name else None
            input_types = list(canonical.input_types) if canonical else entry.get("input_types", [])
            output_type = canonical.output_type if canonical else entry.get("output_type", "object")

            static_inputs = [t for t in input_types if t not in {"grid", "object"}]
            if len(arg_values) > len(static_inputs):
                trimmed_items = list(arg_values.items())
                keep = trimmed_items[-len(static_inputs):] if static_inputs else []
                arg_values = OrderedDict(keep)

            nl_function = NLFunction(
                name=fn_name,
                input_types=input_types,
                output_type=output_type,
                description=entry.get("description", ""),
                arg_values=arg_values,
            )
            meta_step = nl_function.to_meta_step()
            if self.librarian_agent.lookup(meta_step) is None:
                self.developer.develop(meta_step)
            plan.add_nl_function(nl_function)
        return plan

    def _infer_function(self, description: str, index: int) -> str:
        lowered = description.lower()
        for nl_fn in self.library.get_nl_functions():
            if nl_fn.name.lower() in lowered:
                return nl_fn.name
        for function in self.library.functions.keys():
            if function.lower() in lowered:
                return function
        slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_") or f"step_{index}"
        return f"nl_{slug}"

    def _structured_args(self, arguments: Any, input_types: List[str]) -> "OrderedDict[str, Any]":
        """
        Convert the LLM argument format into a deterministic ordered dict.
        """
        dynamic_types = {"grid", "object"}
        arg_values: "OrderedDict[str, Any]" = OrderedDict()

        if isinstance(arguments, dict):
            for name, value in arguments.items():
                arg_values[name] = value
            return arg_values

        if isinstance(arguments, list):
            for entry in arguments:
                if not isinstance(entry, dict):
                    continue
                type_name = entry.get("type")
                if type_name in dynamic_types:
                    continue
                name = entry.get("name", type_name or f"arg{len(arg_values)}")
                arg_values[name] = entry.get("value")
            return arg_values

        # No arguments provided; ensure meta-step validation passes for zero scalar parameters.
        return arg_values

    def _collect_metadata(self, dataset: ARCDataset, pairs: List[Tuple[List[int], List[int]]]) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for idx, (input_colors, output_colors) in enumerate(pairs):
            input_grid = Grid1D(input_colors)
            output_grid = Grid1D(output_colors)
            _, input_meta = self.detector.detect_with_metadata(input_grid)
            _, output_meta = self.detector.detect_with_metadata(output_grid)
            self._persist_metadata(dataset, idx, input_meta, output_meta)
            records.append(
                {
                    "index": idx,
                    "input_colors": input_colors,
                    "output_colors": output_colors,
                    "input_metadata": input_meta,
                    "output_metadata": output_meta,
                }
            )
        return records

    def _persist_metadata(self, dataset: ARCDataset, index: int, input_meta: Dict[str, Any], output_meta: Dict[str, Any]) -> None:
        payload = {"input": input_meta, "output": output_meta}
        path = results_file_path(dataset.filepath, self.output_root, f"objects_train_{index}.json")
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _save_raw_plan(self, dataset: ARCDataset, steps: List[Dict[str, Any]], attempt: int) -> None:
        path = results_file_path(dataset.filepath, self.output_root, f"plan_raw_attempt_{attempt}.json")
        path.write_text(json.dumps({"steps": steps}, indent=2), encoding="utf-8")

    def _save_typed_plan(self, dataset: ARCDataset, plan: Plan) -> None:
        path = results_file_path(dataset.filepath, self.output_root, "plan_typed.json")
        path.write_text(json.dumps({"steps": plan.to_json()}, indent=2), encoding="utf-8")

    def _save_function_records(self, dataset: ARCDataset, baseline_records: set[str]) -> None:
        records = {
            name: record
            for name, record in self.developer.get_function_records().items()
            if name not in baseline_records
        }
        if not records:
            return
        path = results_file_path(dataset.filepath, self.output_root, "functions.json")
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def _save_json(self, dataset: ARCDataset, filename: str, payload: Any) -> None:
        path = results_file_path(dataset.filepath, self.output_root, filename)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _register_detection_function(self, name: str) -> None:
        """
        Add a typed function that wraps the detector's learned rule.
        """
        if name in self.library.functions:
            return

        def detection_impl(grid: Grid1D) -> Object1D:
            objects = self.detector.detect(grid)
            return objects[0] if objects else Object1D([])

        self.library.add_function(TypedFunction(name, ["grid"], "object", detection_impl))

    def generate_test_plan(
        self,
        dataset: ARCDataset,
        plan: Plan,
        test_index: int,
        test_colors: List[int],
    ) -> List[Dict[str, Any]]:
        """
        Ground the learned training plan for a specific test input using training metadata as few-shot context.
        """

        if not self.training_metadata_records:
            raise RuntimeError("Training metadata is not available; run 'train' before generating test plans.")

        test_grid = Grid1D(test_colors)
        _, test_metadata = self.detector.detect_with_metadata(test_grid)
        metadata_payload = {
            "mode": "few_shot_test_plan",
            "training_examples": self.training_metadata_records,
            "test_example": {
                "index": test_index,
                "input_colors": test_colors,
                "input_metadata": test_metadata,
            },
        }
        metadata_text = json.dumps(metadata_payload, indent=2)
        steps_payload = plan.to_json()
        grounded_steps = self.merger.merge(metadata_text, steps_payload)
        self._save_json(dataset, f"test_plan_{test_index}.json", grounded_steps)
        return grounded_steps
