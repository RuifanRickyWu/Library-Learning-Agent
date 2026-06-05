"""
Representation of typed meta-steps used when planning ARC transformations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .primitives import Grid1D, Object1D


TYPE_VALIDATORS = {
    "grid": lambda value: isinstance(value, Grid1D),
    "object": lambda value: isinstance(value, Object1D),
    "int": lambda value: isinstance(value, int),
    "direction": lambda value: isinstance(value, str) and value in {"left", "right"},
}


@dataclass
class TypedMetaStep:
    """
    Represents a typed transformation referencing a function in the library.
    """

    function_name: str
    arg_values: Dict[str, Any]
    input_types: List[str]
    output_type: str
    description: str | None = None
    _ordered_args: List[Any] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        dynamic_inputs = {"grid", "object"}
        expected_static = [typ for typ in self.input_types if typ not in dynamic_inputs]
        if len(self.arg_values) != len(expected_static):
            raise ValueError(
                "[TypedMetaStep] Mismatch between static arguments and input_types "
                f"(function={self.function_name}, input_types={self.input_types}, arg_values={self.arg_values})"
            )

        self._ordered_args = []
        for (name, value), expected_type in zip(self.arg_values.items(), expected_static):
            validator = TYPE_VALIDATORS.get(expected_type)
            if validator and not validator(value):
                raise TypeError(
                    f"[TypedMetaStep] Argument '{name}' failed validation for {self.function_name}: "
                    f"expected {expected_type}, got {type(value).__name__} (value={value})"
                )
            self._ordered_args.append(value)

    def iter_args(self) -> List[Any]:
        """
        Return the ordered argument values for execution.
        """
        return list(self._ordered_args)

    def __repr__(self) -> str:
        args_repr = ", ".join(f"{k}={v}" for k, v in self.arg_values.items())
        return f"MetaStep({self.function_name}, args={{ {args_repr} }})"
