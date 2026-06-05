"""
Developer agent that materialises new typed functions by prompting an LLM.
"""

from __future__ import annotations

import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from collections import OrderedDict

from .nl_function import NLFunction
from .library import FunctionLibrary
from .meta_step import TypedMetaStep
from .prompt_loader import render_prompt
from .llm_cache import save_response
from .utils import call_llm, strip_code_fence


class DeveloperAgent:
    """
    Generates new typed NL functions on demand using a large language model.
    """

    def __init__(
        self,
        library: FunctionLibrary,
        openai_client: Any | None = None,
        model_name: str = "gpt-4o-mini",
        log_dir: Path | None = None,
    ) -> None:
        self.library = library
        self.openai_client = openai_client
        self.model_name = model_name
        self.function_records: Dict[str, Dict[str, Any]] = {}
        default_log = Path("llm_responses") / "developer"
        self.log_dir = Path(log_dir) if log_dir else default_log
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def develop(self, meta_step: TypedMetaStep) -> NLFunction:
        """
        Create a new function matching ``meta_step``'s signature via an LLM description.
        """
        prompt = self._build_prompt(meta_step)
        response_text = self._invoke_llm(prompt)
        save_response("developer", response_text, meta_step.function_name)
        self._persist_raw_response(meta_step.function_name, response_text)
        spec = self._parse_response(response_text)
        description = self._compose_description(meta_step, spec)
        nl_function = NLFunction(
            name=meta_step.function_name,
            input_types=meta_step.input_types,
            output_type=meta_step.output_type,
            description=description,
            arg_values=OrderedDict(meta_step.arg_values.items()),
        )
        self.library.register_nl_function(nl_function)
        self.function_records[nl_function.name] = {
            "meta_step": {
                "function_name": meta_step.function_name,
                "input_types": meta_step.input_types,
                "output_type": meta_step.output_type,
                "arg_values": meta_step.arg_values,
            },
            "spec": spec,
            "nl_function": nl_function.to_json(),
        }
        return nl_function

    def _build_prompt(self, meta_step: TypedMetaStep) -> str:
        """
        Describe the desired function for the LLM.
        """
        context = {
            "function_name": meta_step.function_name,
            "input_types": meta_step.input_types,
            "output_type": meta_step.output_type,
            "functions_catalog": json.dumps([fn.to_json() for fn in self.library.get_nl_functions()], indent=2),
        }
        return render_prompt("developer", **context)

    def _invoke_llm(self, prompt: str) -> str:
        if self.openai_client is None:
            raise RuntimeError("OpenAI client is not configured for DeveloperAgent.")
        return call_llm(self.openai_client, self.model_name, prompt)

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        cleaned = strip_code_fence(response_text)
        try:
            result = json.loads(cleaned)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        return {"description": "", "instructions": [], "argument_notes": []}

    def _compose_description(self, meta_step: TypedMetaStep, spec: Dict[str, Any]) -> str:
        """
        Merge the structured response into a free-form description for downstream use.
        """

        summary = str(spec.get("description") or "").strip()
        instructions = spec.get("instructions", [])
        if isinstance(instructions, list):
            clean_steps = [textwrap.dedent(str(step)).strip() for step in instructions if str(step).strip()]
            if clean_steps:
                bullet_list = "\n".join(f"- {line}" for line in clean_steps)
                summary = f"{summary}\n{bullet_list}" if summary else bullet_list
        if summary:
            return summary.strip()
        input_sig = ", ".join(meta_step.input_types) or "∅"
        return f"{meta_step.function_name} maps ({input_sig}) to {meta_step.output_type}."

    def get_function_records(self) -> Dict[str, Dict[str, Any]]:
        """
        Return a shallow copy of the generated function specifications.
        """

        return {name: record.copy() for name, record in self.function_records.items()}

    def _persist_raw_response(self, function_name: str, response_text: str) -> None:
        if not self.log_dir:
            return
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
        path = self.log_dir / f"developer_{function_name}_{timestamp}.txt"
        path.write_text(response_text, encoding="utf-8")
