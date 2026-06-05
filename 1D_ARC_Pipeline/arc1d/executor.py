"""
Executor for running typed plans on grids.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Optional, List

try:  # pragma: no cover - optional dependency
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

from collections import OrderedDict

from .library import FunctionLibrary
from .meta_step import TypedMetaStep
from .nl_function import NLFunction
from pathlib import Path
from .plan import Plan
from .primitives import Grid1D, Object1D, Pixel1D
from .prompt_loader import render_prompt
from .llm_cache import save_response
from .validator import Validator
from .utils import call_llm, serialize_object, strip_code_fence


class Executor:
    """
    Executes meta-step plans while ensuring type consistency, delegating to the LLM when
    a Python callable is not available in the function library.
    """

    def __init__(
        self,
        library: FunctionLibrary,
        validator: Optional[Validator] = None,
        openai_client: Any | None = None,
        model_name: str = "gpt-4o-mini",
        max_llm_retries: int = 2,
        show_progress: bool = False,
        verbose: bool = False,
    ) -> None:
        self.library = library
        self.validator = validator
        self.openai_client = openai_client
        self.model_name = model_name
        self.max_llm_retries = max(0, max_llm_retries)
        self.show_progress = show_progress
        self.verbose = verbose

    def execute(
        self,
        plan: Plan,
        input_grid: Grid1D,
        trace_path: Path | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> Grid1D:
        """
        Run ``plan`` starting from ``input_grid`` and return the resulting grid.
        """
        try:
            return self._run_nl_sequence(plan, input_grid, trace_path, metadata)
        except (TypeError, ValueError) as exc:
            if self.verbose:
                print(f"[Executor] NL sequence failed ({exc}); falling back to typed plan.")
            if not plan.steps:
                raise
            return self._run_typed_sequence(plan, input_grid, trace_path, metadata)

    def _run_nl_sequence(
        self,
        plan: Plan,
        input_grid: Grid1D,
        trace_path: Path | None,
        metadata: Dict[str, Any] | None,
    ) -> Grid1D:
        sequence = plan.nl_functions or self._fallback_nl_sequence(plan)
        return self._execute_sequence(
            sequence,
            input_grid,
            trace_path,
            label="Executor",
            include_descriptions=True,
            metadata=metadata,
        )

    def _run_typed_sequence(
        self,
        plan: Plan,
        input_grid: Grid1D,
        trace_path: Path | None,
        metadata: Dict[str, Any] | None,
    ) -> Grid1D:
        sequence = [self._nl_from_step(step) for step in plan.steps]
        return self._execute_sequence(
            sequence,
            input_grid,
            trace_path,
            label="ExecutorFallback",
            include_descriptions=False,
            metadata=metadata,
        )

    def _execute_sequence(
        self,
        sequence: List[NLFunction],
        input_grid: Grid1D,
        trace_path: Path | None,
        label: str,
        include_descriptions: bool,
        metadata: Dict[str, Any] | None,
    ) -> Grid1D:
        current_value: Grid1D | Object1D | int = input_grid
        flow: List[Dict[str, Any]] = [
            {
                "type": "input",
                "label": "input grid",
                "value": self._grid_repr(input_grid),
            }
        ]
        llm_context: Dict[int, Dict[str, Any]] = {}
        total = len(sequence)
        grid_state: Grid1D | None = input_grid
        last_grid_index: int | None = 0
        last_grid_name: str | None = "input"
        index_iter: Iterable[int] = range(1, total + 1)
        if self.show_progress:
            index_iter = tqdm(index_iter, desc=label, unit="step")

        for idx in index_iter:
            nl_function = sequence[idx - 1]
            meta_step = nl_function.to_meta_step()
            if self.verbose:
                print(f"[{label}] Step {idx}/{total} -> {meta_step.function_name}")
            function_entry: Dict[str, Any] = {
                "type": "function",
                "index": idx,
                "name": meta_step.function_name,
                "input": self._value_repr(current_value),
            }
            if include_descriptions and meta_step.description:
                function_entry["description"] = meta_step.description
            flow.append(function_entry)
            current_value, grid_state, last_grid_index, last_grid_name = self._execute_step(
                idx,
                nl_function,
                meta_step,
                current_value,
                llm_context,
                flow,
                metadata,
                grid_state,
                last_grid_index,
                last_grid_name,
            )
            flow.append(
                {
                    "type": "output",
                    "index": idx,
                    "name": meta_step.function_name,
                    "value": self._value_repr(current_value),
                }
            )
        if not isinstance(current_value, Grid1D):
            final_error = (
                f"[{label}] Plan must end with grid output "
                f"(final_type={type(current_value).__name__})"
            )
            retried = False
            if total > 0:
                retried = self._retry_final_step(sequence[-1], llm_context, flow, final_error, metadata)
                if retried:
                    current_value = llm_context[max(llm_context)]["result"]
            if not isinstance(current_value, Grid1D):
                if grid_state is not None:
                    self._record_grid_fallback(flow, grid_state, last_grid_index, last_grid_name, final_error)
                    current_value = grid_state
                else:
                    raise TypeError(final_error)
        if trace_path:
            trace_path.write_text(json.dumps(flow, indent=2), encoding="utf-8")
        return current_value

    def _execute_step(
        self,
        step_index: int,
        nl_function: NLFunction,
        meta_step: TypedMetaStep,
        current_value: Grid1D | Object1D | int,
        llm_context: Dict[int, Dict[str, Any]],
        flow: List[Dict[str, Any]],
        metadata: Dict[str, Any] | None,
        grid_state: Grid1D | None,
        last_grid_index: int | None,
        last_grid_name: str | None,
    ) -> tuple[Grid1D | Object1D | int, Grid1D | None, int | None, str | None]:
        while True:
            input_snapshot = current_value
            try:
                result, used_llm = self._dispatch_step(
                    step_index,
                    nl_function,
                    meta_step,
                    current_value,
                    metadata,
                    grid_state,
                    last_grid_index,
                    last_grid_name,
                )
            except TypeError as exc:
                if self._retry_previous_llm_step(step_index - 1, llm_context, flow, str(exc), metadata):
                    current_value = llm_context[step_index - 1]["result"]
                    continue
                raise

            context = None
            if used_llm:
                context = self._ensure_llm_context(
                    step_index,
                    nl_function,
                    input_snapshot,
                    llm_context,
                    grid_state,
                    last_grid_index,
                    last_grid_name,
                )

            try:
                self._validate_output(meta_step, result)
            except TypeError as exc:
                if not used_llm:
                    context = self._ensure_llm_context(
                        step_index,
                        nl_function,
                        input_snapshot,
                        llm_context,
                        grid_state,
                        last_grid_index,
                        last_grid_name,
                    )
                    result = self._execute_with_llm(
                        step_index,
                        nl_function,
                        current_value,
                        metadata,
                        grid_state,
                        last_grid_index,
                        last_grid_name,
                    )
                    context["result"] = result
                    used_llm = True
                    try:
                        self._validate_output(meta_step, result)
                    except TypeError as second_exc:
                        if self._retry_current_llm_step(step_index, llm_context, flow, str(second_exc), metadata):
                            result = llm_context[step_index]["result"]
                            context = llm_context.get(step_index)
                        else:
                            raise
                elif self._retry_current_llm_step(step_index, llm_context, flow, str(exc), metadata):
                    result = llm_context[step_index]["result"]
                    context = llm_context.get(step_index)
                else:
                    raise

            if used_llm:
                if context is None:
                    context = self._ensure_llm_context(
                        step_index,
                        nl_function,
                        input_snapshot,
                        llm_context,
                        grid_state,
                        last_grid_index,
                        last_grid_name,
                    )
                context["result"] = result
            if isinstance(result, Grid1D):
                grid_state = result
                last_grid_index = step_index
                last_grid_name = meta_step.function_name
            return result, grid_state, last_grid_index, last_grid_name

    def _dispatch_step(
        self,
        step_index: int,
        nl_function: NLFunction,
        meta_step: TypedMetaStep,
        current_value: Grid1D | Object1D | int,
        metadata: Dict[str, Any] | None,
        grid_state: Grid1D | None,
        last_grid_index: int | None,
        last_grid_name: str | None,
    ) -> tuple[Grid1D | Object1D | int, bool]:
        try:
            function = self.library.get_function(meta_step.function_name)
        except KeyError:
            function = None
        if function is not None:
            args = self._prepare_arguments(meta_step, current_value)
            return function(*args), False
        return (
            self._execute_with_llm(
                step_index,
                nl_function,
                current_value,
                metadata,
                grid_state,
                last_grid_index,
                last_grid_name,
            ),
            True,
        )

    def _ensure_llm_context(
        self,
        step_index: int,
        nl_function: NLFunction,
        input_snapshot: Grid1D | Object1D | int,
        llm_context: Dict[int, Dict[str, Any]],
        grid_state: Grid1D | None,
        last_grid_index: int | None,
        last_grid_name: str | None,
    ) -> Dict[str, Any]:
        context = llm_context.setdefault(
            step_index,
            {
                "nl_function": nl_function,
                "input_value": input_snapshot,
                "retries": 0,
                "grid_state": grid_state,
                "last_grid_index": last_grid_index,
                "last_grid_name": last_grid_name,
                "result": None,
            },
        )
        context["nl_function"] = nl_function
        context["input_value"] = input_snapshot
        context["grid_state"] = grid_state
        context["last_grid_index"] = last_grid_index
        context["last_grid_name"] = last_grid_name
        return context

    def _nl_from_step(self, meta_step: TypedMetaStep) -> NLFunction:
        """
        Retrieve the stored NL function metadata for ``meta_step`` if present.
        """

        try:
            stored = self.library.get_nl_function(meta_step.function_name)
            description = stored.description
        except KeyError:
            description = meta_step.description or ""
        return NLFunction(
            name=meta_step.function_name,
            input_types=meta_step.input_types,
            output_type=meta_step.output_type,
            description=description,
            arg_values=OrderedDict(meta_step.arg_values.items()),
        )

    def _execute_with_llm(
        self,
        step_index: int,
        nl_function: NLFunction,
        input_value: Grid1D | Object1D | int,
        metadata: Dict[str, Any] | None,
        grid_state: Grid1D | None,
        last_grid_index: int | None,
        last_grid_name: str | None,
    ) -> Grid1D | Object1D | int:
        if self.openai_client is None:
            raise RuntimeError(
                "Executor requires an OpenAI-compatible client to run NL-only functions "
                f"(missing callable for '{nl_function.name}')."
            )
        prompt = self._build_llm_prompt(
            step_index,
            nl_function,
            input_value,
            metadata,
            grid_state,
            last_grid_index,
            last_grid_name,
        )
        response = call_llm(self.openai_client, self.model_name, prompt)
        save_response("executor", response, f"{step_index}_{nl_function.name}")
        payload = self._parse_executor_response(response, nl_function)
        return self._materialize_result(payload, nl_function)

    def _build_llm_prompt(
        self,
        step_index: int,
        nl_function: NLFunction,
        current_value: Grid1D | Object1D | int,
        metadata: Dict[str, Any] | None,
        grid_state: Grid1D | None,
        last_grid_index: int | None,
        last_grid_name: str | None,
    ) -> str:
        arguments = self._format_arguments(nl_function)
        current_repr = self._value_repr(current_value)
        context = {
            "step_index": step_index,
            "function_name": nl_function.name,
            "input_types": ", ".join(nl_function.input_types) or "∅",
            "output_type": nl_function.output_type,
            "arguments_json": json.dumps(arguments, indent=2),
            "description": nl_function.description or "No additional description provided.",
            "current_value_type": current_repr["type"],
            "current_value_json": json.dumps(current_repr, indent=2),
            "object_metadata": self._metadata_repr(metadata),
            "grid_context": self._grid_context(metadata),
            "latest_grid_state": self._grid_state_repr(grid_state),
            "grid_update_note": self._grid_update_note(last_grid_index, last_grid_name, step_index),
        }
        return render_prompt("executor", **context)

    def _format_arguments(self, nl_function: NLFunction) -> List[Dict[str, Any]]:
        return [{"name": name, "value": value} for name, value in nl_function.arg_values.items()]

    def _metadata_repr(self, metadata: Dict[str, Any] | None) -> str:
        if metadata is None:
            return "Not provided."
        try:
            return json.dumps(metadata, indent=2)
        except (TypeError, ValueError):
            return str(metadata)

    def _grid_context(self, metadata: Dict[str, Any] | None) -> str:
        if not metadata:
            return "Grid1D represents the entire 1-D ARC grid as an ordered list of integer colours."

        context: Dict[str, Any] = {}
        for key in ("input", "output"):
            section = metadata.get(key)
            if not isinstance(section, dict):
                continue
            pixels = section.get("pixels")
            colors = self._colors_from_pixels(pixels)
            if colors is not None:
                context[f"{key}_colors"] = colors
        if context:
            return json.dumps(context, indent=2)
        return "Grid1D represents the entire 1-D ARC grid as an ordered list of integer colours."

    @staticmethod
    def _colors_from_pixels(pixels: Any) -> List[int] | None:
        if not isinstance(pixels, dict):
            return None
        try:
            ordered = sorted(((int(idx), data.get("color", 0)) for idx, data in pixels.items()), key=lambda x: x[0])
        except (TypeError, ValueError):
            return None
        return [int(color) for _, color in ordered]

    def _grid_state_repr(self, grid_state: Grid1D | None) -> str:
        if grid_state is None:
            return "Grid state has not been updated yet."
        payload = {"length": grid_state.length, "colors": grid_state.to_colors()}
        return json.dumps(payload, indent=2)

    def _grid_update_note(
        self,
        last_grid_index: int | None,
        last_grid_name: str | None,
        current_step: int,
    ) -> str:
        if last_grid_index is None or last_grid_name is None:
            return "No prior grid updates recorded."
        if last_grid_index == 0:
            return "Using the original input grid as the current context."
        if last_grid_index == current_step - 1:
            return f"Grid was updated by step {last_grid_index} ({last_grid_name})."
        return (
            f"Grid remains unchanged since step {last_grid_index} ({last_grid_name}); "
            f"ensure operations respect that state."
        )

    def _record_grid_fallback(
        self,
        flow: List[Dict[str, Any]],
        snapshot: Grid1D,
        index: int | None,
        name: str | None,
        reason: str,
    ) -> None:
        flow.append(
            {
                "type": "fallback",
                "index": index,
                "name": name,
                "reason": reason,
                "value": self._value_repr(snapshot),
            }
        )

    def _grid_repr(self, grid: Grid1D) -> List[int]:
        return grid.to_colors()

    def _value_repr(self, value: Grid1D | Object1D | int) -> Dict[str, Any]:
        if isinstance(value, Grid1D):
            return {"type": "grid", "length": value.length, "colors": value.to_colors()}
        if isinstance(value, int):
            return {"type": "int", "value": value}
        serialized = serialize_object(value)
        serialized["type"] = "object"
        return serialized

    def _prepare_arguments(self, meta_step: TypedMetaStep, current_value: Grid1D | Object1D | int) -> list:
        args = []
        static_iter = iter(meta_step.iter_args())
        for input_type in meta_step.input_types:
            if input_type == "grid":
                if not isinstance(current_value, Grid1D):
                    raise TypeError(
                        f"[Executor] {meta_step.function_name} expected grid input "
                        f"(got type={type(current_value).__name__})"
                    )
                args.append(current_value)
            elif input_type == "object":
                if not isinstance(current_value, Object1D):
                    raise TypeError(
                        f"[Executor] {meta_step.function_name} expected object input "
                        f"(got type={type(current_value).__name__})"
                    )
                args.append(current_value)
            elif input_type == "int":
                if not isinstance(current_value, int):
                    raise TypeError(
                        f"[Executor] {meta_step.function_name} expected int input "
                        f"(got type={type(current_value).__name__})"
                    )
                args.append(current_value)
            else:
                try:
                    args.append(next(static_iter))
                except StopIteration as exc:
                    raise ValueError(
                        f"[Executor] Missing static argument '{input_type}' for {meta_step.function_name} "
                        f"(arg_values={meta_step.arg_values})"
                    ) from exc
        return args

    def _fallback_nl_sequence(self, plan: Plan) -> List[NLFunction]:
        sequence: List[NLFunction] = []
        for step in plan.steps:
            nl_function = NLFunction(
                name=step.function_name,
                input_types=step.input_types,
                output_type=step.output_type,
                description=step.description or "",
                arg_values=OrderedDict(step.arg_values.items()),
            )
            sequence.append(nl_function)
        plan.nl_functions = sequence
        return sequence

    def _parse_executor_response(self, response_text: str, nl_function: NLFunction) -> Dict[str, Any] | int:
        cleaned = strip_code_fence(response_text)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"[Executor] Invalid JSON response for {nl_function.name}.") from exc
        
        # If output_type is int, allow direct integer return or JSON object format
        if nl_function.output_type == "int":
            if isinstance(payload, int):
                return payload
            if isinstance(payload, list) and payload and isinstance(payload[0], int):
                return payload[0]
            if isinstance(payload, dict):
                # Check if it's already in the right format with type: "int" and value
                if payload.get("type") == "int" and "value" in payload:
                    try:
                        return int(payload["value"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"[Executor] Invalid integer value for {nl_function.name}.") from exc
                # If it's a dict with just "value", assume it's an int result
                if "value" in payload and "type" not in payload:
                    try:
                        return int(payload["value"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"[Executor] Invalid integer value for {nl_function.name}.") from exc
                # Return the dict as-is, will be handled by _materialize_result
                return payload
        
        # For non-int types, expect dict format
        if isinstance(payload, list):
            payload = payload[0] if payload else {}
        if not isinstance(payload, dict):
            raise ValueError(f"[Executor] Expected JSON object for {nl_function.name}, got {type(payload).__name__}.")
        return payload

    def _materialize_result(self, payload: Dict[str, Any] | int, nl_function: NLFunction) -> Grid1D | Object1D | int:
        # Handle direct integer return
        if isinstance(payload, int):
            if nl_function.output_type == "int":
                return payload
            raise ValueError(f"[Executor] Got integer but {nl_function.name} expects {nl_function.output_type}.")
        
        # Handle JSON object format
        result_type = str(payload.get("type") or payload.get("result_type") or nl_function.output_type).lower()
        if result_type == "grid":
            return self._grid_from_payload(payload, nl_function)
        if result_type == "object":
            return self._object_from_payload(payload, nl_function)
        if result_type == "int":
            # Extract integer value from payload
            if "value" in payload:
                try:
                    return int(payload["value"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"[Executor] Invalid integer value for {nl_function.name}.") from exc
            # If payload itself represents an int (unlikely but handle it)
            raise ValueError(f"[Executor] Integer result for {nl_function.name} must include a 'value' field.")
        raise ValueError(f"[Executor] Unsupported result type '{result_type}' for {nl_function.name}.")

    def _grid_from_payload(self, payload: Dict[str, Any], nl_function: NLFunction) -> Grid1D:
        colors = payload.get("colors") or payload.get("values")
        if not isinstance(colors, list) or not colors:
            raise ValueError(f"[Executor] Grid result for {nl_function.name} must include a non-empty 'colors' list.")
        try:
            normalized = [int(value) for value in colors]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[Executor] Grid colours must be integers for {nl_function.name}.") from exc
        return Grid1D(normalized)

    def _object_from_payload(self, payload: Dict[str, Any], nl_function: NLFunction) -> Object1D:
        pixels = payload.get("pixels")
        indices = payload.get("indices")
        color = payload.get("color")

        if isinstance(pixels, list) and pixels:
            constructed = []
            for entry in pixels:
                if not isinstance(entry, dict):
                    continue
                constructed.append(Pixel1D(int(entry.get("index", 0)), int(entry.get("color", color or 0))))
            return Object1D(constructed)

        if isinstance(indices, list) and color is not None:
            try:
                constructed = [Pixel1D(int(idx), int(color)) for idx in indices]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"[Executor] Invalid indices for object result in {nl_function.name}.") from exc
            return Object1D(constructed)

        return Object1D([])

    def _retry_current_llm_step(
        self,
        step_index: int,
        llm_context: Dict[int, Dict[str, Any]],
        flow: List[Dict[str, Any]],
        error_message: str,
        metadata: Dict[str, Any] | None,
    ) -> bool:
        context = llm_context.get(step_index)
        if not context:
            return False
        input_value = context.get("input_value")
        nl_function = context.get("nl_function")
        if input_value is None or nl_function is None:
            return False
        retries = context.get("retries", 0)
        if retries >= self.max_llm_retries:
            return False
        attempt = retries + 1
        context["retries"] = attempt
        context["result"] = self._execute_with_llm(
            step_index,
            nl_function,
            input_value,
            metadata,
            context.get("grid_state"),
            context.get("last_grid_index"),
            context.get("last_grid_name"),
        )
        self._log_retry(flow, "output", step_index, error_message, attempt)
        return True

    def _retry_previous_llm_step(
        self,
        step_index: int,
        llm_context: Dict[int, Dict[str, Any]],
        flow: List[Dict[str, Any]],
        error_message: str,
        metadata: Dict[str, Any] | None,
    ) -> bool:
        if step_index <= 0:
            return False
        context = llm_context.get(step_index)
        if not context:
            return False
        input_value = context.get("input_value")
        nl_function = context.get("nl_function")
        if input_value is None or nl_function is None:
            return False
        retries = context.get("retries", 0)
        if retries >= self.max_llm_retries:
            return False
        attempt = retries + 1
        context["retries"] = attempt
        context["result"] = self._execute_with_llm(
            step_index,
            nl_function,
            input_value,
            metadata,
            context.get("grid_state"),
            context.get("last_grid_index"),
            context.get("last_grid_name"),
        )
        self._log_retry(flow, "input", step_index, error_message, attempt)
        return True

    def _retry_final_step(
        self,
        nl_function: NLFunction,
        llm_context: Dict[int, Dict[str, Any]],
        flow: List[Dict[str, Any]],
        error_message: str,
        metadata: Dict[str, Any] | None,
    ) -> bool:
        if not llm_context:
            return False
        last_index = max(llm_context)
        context = llm_context.get(last_index)
        if not context:
            return False
        retries = context.get("retries", 0)
        if retries >= self.max_llm_retries:
            return False
        attempt = retries + 1
        context["retries"] = attempt
        input_value = context.get("input_value")
        if input_value is None:
            return False
        context["result"] = self._execute_with_llm(
            last_index,
            nl_function,
            input_value,
            metadata,
            context.get("grid_state"),
            context.get("last_grid_index"),
            context.get("last_grid_name"),
        )
        flow.append(
            {
                "type": "retry",
                "reason": "final_output",
                "target_step": last_index,
                "attempt": attempt,
                "error": error_message,
                "warning": True,
            }
        )
        flow.append(
            {
                "type": "output",
                "index": last_index,
                "name": nl_function.name,
                "value": self._value_repr(context["result"]),
                "note": "Final output retry",
            }
        )
        return True

    @staticmethod
    def _log_retry(
        flow: List[Dict[str, Any]],
        reason: str,
        target_step: int,
        error_message: str,
        attempt: int,
    ) -> None:
        flow.append(
            {
                "type": "retry",
                "reason": reason,
                "target_step": target_step,
                "attempt": attempt,
                "error": error_message,
                "warning": True,
            }
        )

    @staticmethod
    def _validate_output(meta_step: TypedMetaStep, result: Grid1D | Object1D | int) -> None:
        if meta_step.output_type == "grid":
            if not isinstance(result, Grid1D):
                raise TypeError(
                    f"[Executor] {meta_step.function_name} must return Grid1D "
                    f"(got type={type(result).__name__})"
                )
        elif meta_step.output_type == "object":
            if not isinstance(result, Object1D):
                raise TypeError(
                    f"[Executor] {meta_step.function_name} must return Object1D "
                    f"(got type={type(result).__name__})"
                )
        elif meta_step.output_type == "int":
            if not isinstance(result, int):
                raise TypeError(
                    f"[Executor] {meta_step.function_name} must return int "
                    f"(got type={type(result).__name__})"
                )