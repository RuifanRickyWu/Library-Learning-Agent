"""
Helpers for caching LLM responses for debugging and reproducibility.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional


_CACHE_ROOT = Path(__file__).resolve().parent.parent / "llm_responses"


def _sanitize(component: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in component.strip())
    return safe or "response"


def save_response(agent: str, content: str, identifier: Optional[str] = None) -> Path:
    """
    Persist an LLM response under ``llm_responses/<agent>/timestamp_identifier.txt``.
    """

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
    agent_dir = _CACHE_ROOT / _sanitize(agent.lower())
    agent_dir.mkdir(parents=True, exist_ok=True)
    suffix = _sanitize(identifier or "response")
    path = agent_dir / f"{timestamp}_{suffix}.txt"
    path.write_text(content, encoding="utf-8")
    return path


__all__ = ["save_response"]
