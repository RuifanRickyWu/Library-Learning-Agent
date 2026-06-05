"""
LLM-driven object detection heuristics for 1-D ARC tasks.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Dict, List, Tuple

from .prompt_loader import render_prompt
from .llm_cache import save_response
from .primitives import Grid1D, Object1D, Pixel1D
from .utils import call_llm, strip_code_fence

RuleSpec = Dict[str, Any]


class ObjectDetector1D:
    """
    Learns object segmentation rules by prompting a large language model (LLM).
    """

    def __init__(self, openai_client: Any | None = None, model_name: str = "gpt-4o-mini") -> None:
        self.openai_client = openai_client
        self.model_name = model_name
        self.detection_rules: Callable[[Grid1D], List[Object1D]] | None = None
        self._rule_description: str | None = None
        self._rule_spec: RuleSpec | None = None

    def learn_from_pairs(self, pairs: List[Tuple[List[int], List[int]]]) -> None:
        """
        Prompt the LLM with training pairs to derive a detection rule closure.
        """
        if not pairs:
            raise ValueError("At least one training pair is required to learn detection rules.")

        prompt = self._build_prompt(pairs)
        response_text = self._invoke_llm(prompt)
        save_response("detector", response_text, "rule")
        spec = self._parse_response(response_text) or self._fallback_spec(pairs)
        self._rule_spec = spec
        self._rule_description = spec.get("description", "LLM-derived detector")
        self.detection_rules = self.build_rule_from_spec(spec)

    def detect(self, grid: Grid1D) -> List[Object1D]:
        """
        Apply the learned detection rule to a grid.
        """
        if self.detection_rules is None:
            raise RuntimeError("Detection rules have not been learned yet.")
        return self.detection_rules(grid)

    def detect_with_metadata(self, grid: Grid1D) -> Tuple[List[Object1D], Dict[str, Any]]:
        """
        Detect objects and return both Object1D instances and JSON metadata.
        """

        objects = self.detect(grid)
        metadata = self._build_metadata(grid, objects)
        return objects, metadata

    def detect_pairwise(self, input_grid: Grid1D, output_grid: Grid1D) -> Tuple[List[Object1D], List[Object1D]]:
        """
        Helper to detect objects in both the input and output grids using the learned rule.
        """
        return self.detect(input_grid), self.detect(output_grid)

    @property
    def rule_description(self) -> str | None:
        """
        Human-readable interpretation returned by the LLM.
        """
        return self._rule_description

    @property
    def rule_spec(self) -> RuleSpec | None:
        """
        Structured rule specification returned by the LLM.
        """
        return self._rule_spec

    def _build_prompt(self, pairs: List[Tuple[List[int], List[int]]]) -> str:
        """
        Craft the prompt describing the object detection task.
        """
        formatted_pairs = []
        for idx, (inp, out) in enumerate(pairs, start=1):
            formatted_pairs.append(f"{idx}. Input: {inp}\n   Output: {out}")
        pairs_text = "\n".join(formatted_pairs)
        return render_prompt("detector", training_pairs=pairs_text)

    def _invoke_llm(self, prompt: str) -> str:
        """
        Dispatch the prompt to the configured LLM client.
        """
        if self.openai_client is None:
            raise RuntimeError("OpenAI client is not configured for ObjectDetector1D.")
        return call_llm(self.openai_client, self.model_name, prompt)

    def _parse_response(self, response_text: str) -> RuleSpec | None:
        """
        Parse the JSON response into an actionable specification.
        """
        cleaned = strip_code_fence(response_text)
        try:
            spec = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if not isinstance(spec, dict):
            return None
        return spec

    def _fallback_spec(self, pairs: List[Tuple[List[int], List[int]]]) -> RuleSpec:
        """
        Use a deterministic rule if the LLM response is malformed.
        """
        color_counter: Counter[int] = Counter()
        for _, out_colors in pairs:
            for color in out_colors:
                if color != 0:
                    color_counter[color] += 1
        dominant_color = color_counter.most_common(1)[0][0] if color_counter else 0
        return {
            "rule_type": "dominant_color",
            "description": "Fallback rule selecting the most frequent non-zero colour.",
            "details": {"color": dominant_color},
        }

    @staticmethod
    def build_rule_from_spec(spec: RuleSpec) -> Callable[[Grid1D], List[Object1D]]:
        """
        Convert the structured specification into an executable closure.
        """
        rule_type = spec.get("rule_type", "dominant_color")
        details = spec.get("details", {})

        if rule_type == "dominant_color":
            color = int(details.get("color", 0))

            def detect_dominant(grid: Grid1D) -> List[Object1D]:
                pixels = [pixel for pixel in grid if pixel.color == color]
                if pixels:
                    return [Object1D(pixels)]
                return grid.objects()

            return detect_dominant

        if rule_type == "nonzero_connected":

            def detect_connected(grid: Grid1D) -> List[Object1D]:
                return grid.objects()

            return detect_connected

        if rule_type == "explicit_indices":
            templates = details.get("objects", [])

            def detect_explicit(grid: Grid1D) -> List[Object1D]:
                if not templates:
                    return grid.objects()
                objects: List[Object1D] = []
                for template in templates:
                    indices = template.get("indices", [])
                    color = template.get("color", 0)
                    pixels = [Pixel1D(idx, color) for idx in indices if 0 <= idx < grid.length]
                    if pixels:
                        objects.append(Object1D(pixels))
                return objects or grid.objects()

            return detect_explicit

        # Unknown rule type: fall back to connected components.
        return lambda grid: grid.objects()

    def _build_metadata(self, grid: Grid1D, objects: List[Object1D]) -> Dict[str, Any]:
        pixels: Dict[str, Dict[str, Any]] = {}
        for pixel in grid:
            pixel_id = str(pixel.index)
            pixels[pixel_id] = {
                "pixel_id": pixel.index,
                "x": pixel.index,
                "y": 0,
                "color": pixel.color,
            }

        objects_payload: Dict[str, Dict[str, Any]] = {}
        for obj_id, obj in enumerate(objects, start=1):
            pixel_ids = [str(pixel.index) for pixel in obj.pixels]
            objects_payload[str(obj_id)] = {
                "object_id": obj_id,
                "pixels": pixel_ids,
            }

        return {"pixels": pixels, "objects": objects_payload}
