"""
LLM-powered librarian that matches NL descriptions to existing functions.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .library import FunctionLibrary, TypedFunction
from .meta_step import TypedMetaStep
from .nl_function import NLFunction
from .prompt_loader import render_prompt
from .utils import call_llm, strip_code_fence


class LibrarianAgent:
    """
    Uses an LLM to retrieve NL functions that satisfy the requested step.
    """

    def __init__(self, library: FunctionLibrary, openai_client: Any | None = None, model_name: str = "gpt-4o-mini") -> None:
        self.library = library
        self.openai_client = openai_client
        self.model_name = model_name

    def match(
        self,
        description: str,
        input_types: List[str],
        output_type: str,
    ) -> Dict[str, Any]:
        """
        Return metadata describing the best function for the NL description.
        """
        functions_catalog = json.dumps([fn.to_json() for fn in self.library.get_nl_functions()], indent=2)

        if self.openai_client is None:
            fallback = self._fallback_match(description, input_types, output_type)
            return {"function": fallback, "needs_developer": fallback is None, "notes": "fallback lookup"}

        prompt = render_prompt(
            "librarian",
            functions_catalog=functions_catalog,
            step_description=description,
            input_types=input_types,
            output_type=output_type,
        )
        response = call_llm(self.openai_client, self.model_name, prompt)
        cleaned = strip_code_fence(response)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("function", None)
        data.setdefault("needs_developer", data.get("function") is None)
        return data

    def lookup(self, meta_step: TypedMetaStep) -> Optional[Any]:  # type: ignore[name-defined]
        """
        Backwards-compatible direct lookup by name and signature.
        """
        try:
            function = self.library.get_function(meta_step.function_name)
        except KeyError:
            function = None
        if function and function.input_types == meta_step.input_types and function.output_type == meta_step.output_type:
            return function
        nl_function = self.library.nl_functions.get(meta_step.function_name)
        if (
            nl_function
            and nl_function.input_types == meta_step.input_types
            and nl_function.output_type == meta_step.output_type
        ):
            return nl_function
        return None

    def list_functions(self) -> List[str]:
        return [fn.signature() for fn in self.library.functions.values()]

    def list_functions_json(self) -> List[Dict[str, Any]]:
        return [fn.to_json() for fn in self.library.get_nl_functions()]

    def _fallback_match(self, description: str, input_types: List[str], output_type: str) -> Optional[str]:
        lowered = description.lower()
        for nl_function in self.library.get_nl_functions():
            if nl_function.name.lower() in lowered:
                return nl_function.name
        for function in self.library.functions.values():
            if function.input_types == input_types and function.output_type == output_type:
                return function.name
        return None
