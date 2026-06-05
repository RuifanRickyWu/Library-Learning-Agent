"""
Miscellaneous helper functions shared across modules.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Type, TypeVar

from .primitives import Grid1D, Object1D, Pixel1D

try:  # pragma: no cover - optional dependency
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[misc]

T = TypeVar("T")


def ensure_type(value: object, expected_type: Type[T], name: str) -> T:
    """
    Validate and return ``value`` ensuring it matches ``expected_type``.
    """
    if not isinstance(value, expected_type):
        raise TypeError(f"{name} must be of type {expected_type.__name__}, got {type(value).__name__}")
    return value


def colors_to_grid(colors: Sequence[int]) -> Grid1D:
    """
    Convenience helper for constructing :class:`Grid1D` from a colour sequence.
    """
    return Grid1D(list(colors))


def call_llm(client: Any, model_name: str, prompt: str) -> str:
    """
    Normalise access to OpenAI-like clients ensuring a plain string response is returned.

    The helper supports:
    * New-style ``client.responses.create`` calls (OpenAI 1.0+)
    * Legacy ``client.chat.completions.create`` calls (OpenAI 0.x)
    * Custom testing stubs exposing a ``complete(prompt=..., model=...)`` method.
    """

    if client is None:
        raise RuntimeError("An OpenAI-compatible client must be provided to issue prompts.")

    if hasattr(client, "complete"):
        return client.complete(model=model_name, prompt=prompt)

    if hasattr(client, "responses"):
        response = client.responses.create(
            model=model_name,
            input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        )
        return _extract_response_text(response)

    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        response = client.chat.completions.create(model=model_name, messages=[{"role": "user", "content": prompt}])
        message = response.choices[0].message
        if isinstance(message, dict):
            return message.get("content", "")
        return getattr(message, "content", "")

    raise TypeError("Unsupported client instance; expected OpenAI client or testing stub.")


def _extract_response_text(response: Any) -> str:
    """
    Extract the first textual segment from a new responses API result.
    """

    output = getattr(response, "output", None)
    if output:
        segment = output[0]
        content = getattr(segment, "content", None)
        if content:
            text_block = content[0]
            return getattr(text_block, "text", "")

    choices = getattr(response, "choices", None)
    if choices:
        message = choices[0].message
        if isinstance(message, dict):
            return message.get("content", "")
        return getattr(message, "content", "")

    raise ValueError("Unable to extract text from LLM response.")


def resolve_dataset_path(path_arg: Path, task: str | None) -> Path:
    """
    Determine the dataset JSON path from a file or directory argument.
    """

    if path_arg.is_file():
        return path_arg

    if not path_arg.exists():
        raise FileNotFoundError(f"Dataset path '{path_arg}' does not exist.")

    if not path_arg.is_dir():
        raise ValueError(f"Dataset path '{path_arg}' must be a file or directory.")

    if not task:
        raise ValueError("When --path is a directory you must supply --task with the relative JSON path.")

    task_path = (path_arg / task).resolve()
    if task_path.is_dir():
        default_file = task_path / f"{task_path.name}.json"
        if default_file.exists():
            return default_file
        json_files = list(task_path.glob("*.json"))
        if len(json_files) == 1:
            return json_files[0]
        raise FileNotFoundError(f"No unique JSON file found under task directory '{task_path}'.")

    if task_path.suffix != ".json":
        task_path = task_path.with_suffix(".json")

    if not task_path.exists():
        raise FileNotFoundError(f"Dataset file '{task_path}' not found.")
    return task_path


def dataset_identifiers(dataset_path: Path) -> Tuple[str, str]:
    """
    Return (task_name, file_stem) derived from the dataset path.
    """

    task_name = dataset_path.parent.name
    file_stem = dataset_path.stem
    return task_name, file_stem


def results_file_path(dataset_path: Path, output_root: Path, filename: str) -> Path:
    """
    Construct ``results/<task>/<file>/<filename>`` and ensure the directory exists.
    """

    task_name, file_stem = dataset_identifiers(dataset_path)
    target_dir = output_root / task_name / file_stem
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename


def grid_key(colors: Sequence[int]) -> str:
    """
    Stable textual key for a grid of colours.
    """

    return " ".join(str(value) for value in colors)


def serialize_object(obj: Object1D) -> Dict[str, Any]:
    """
    Convert an Object1D into a serializable dictionary.
    """

    return {"indices": obj.indices(), "color": obj.color(), "length": obj.length()}


def deserialize_objects(serialized: List[Dict[str, Any]]) -> List[Object1D]:
    """
    Reconstruct Object1D instances from serialized dictionaries.
    """

    objects: List[Object1D] = []
    for entry in serialized:
        color = int(entry.get("color", 0))
        pixels = [Pixel1D(idx, color) for idx in entry.get("indices", [])]
        if pixels:
            objects.append(Object1D(pixels))
    return objects


def build_openai_client(api_key: str | None) -> Any:
    """
    Instantiate an OpenAI client using the provided API key.
    """

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Provide an OpenAI API key via --api-key or the OPENAI_API_KEY environment variable.")
    if OpenAI is None:
        raise RuntimeError("The 'openai' package is required. Install it with 'pip install openai'.")
    return OpenAI(api_key=key)


def strip_code_fence(text: str) -> str:
    """
    Extract the JSON payload from ``text`` if it is wrapped within Markdown code fences.
    """

    if not text:
        return ""

    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()
