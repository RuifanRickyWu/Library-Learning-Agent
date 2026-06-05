"""
Centralised loader for prompt templates stored under ../prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


_PROMPT_ROOT = Path(__file__).resolve().parent.parent / "prompts"


def render_prompt(template_name: str, **kwargs: Any) -> str:
    """
    Load ``prompts/<template_name>.txt`` and format it using ``kwargs``.
    """

    template_path = _PROMPT_ROOT / f"{template_name}.txt"
    if not template_path.exists():
        raise FileNotFoundError(f"Prompt template '{template_name}' not found at {template_path}")
    template = template_path.read_text(encoding="utf-8")
    return template.format(**kwargs)
