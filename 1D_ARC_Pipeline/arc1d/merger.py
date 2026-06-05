"""
LLM merger that grounds NL plan steps using detector metadata.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .prompt_loader import render_prompt
from .utils import call_llm, strip_code_fence


class MergerAgent:
    """
    Uses an LLM to bind NL steps to concrete arguments.
    """

    def __init__(self, openai_client: Any | None = None, model_name: str = "gpt-4o-mini") -> None:
        self.openai_client = openai_client
        self.model_name = model_name

    def merge(self, metadata_text: str, steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.openai_client is None:
            return steps
        print("Invoking Merger LLM...=================================")
        prompt = render_prompt(
            "merger",
            metadata=metadata_text,
            steps_json=json.dumps(steps, indent=2),
        )
        response = call_llm(self.openai_client, self.model_name, prompt)
        cleaned = strip_code_fence(response)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            raise ValueError("[Merger] Warning: MergerAgent received invalid JSON from LLM.")
        if isinstance(data, list):
            return data
        return steps
