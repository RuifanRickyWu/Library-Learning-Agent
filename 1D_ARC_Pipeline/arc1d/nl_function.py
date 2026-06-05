"""
Representation of a natural-language function that can be grounded to a typed step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, TYPE_CHECKING
from collections import OrderedDict

if TYPE_CHECKING:  # pragma: no cover
    from .library import FunctionLibrary

from .meta_step import TypedMetaStep
from .primitives import Grid1D, Object1D


@dataclass
class NLFunction:
    """
    Natural language description of a typed function invocation.
    """

    name: str
    input_types: List[str]
    output_type: str
    description: str = ""
    arg_values: OrderedDict[str, Any] = field(default_factory=OrderedDict)

    def to_meta_step(self) -> TypedMetaStep:
        """
        Convert the NL function into a TypedMetaStep.
        """
        return TypedMetaStep(
            function_name=self.name,
            arg_values=self.arg_values,
            input_types=self.input_types,
            output_type=self.output_type,
            description=self.description,
        )

    def run(self, library: FunctionLibrary, current_value: Grid1D | Object1D) -> Grid1D | Object1D:
        """
        Execute the function directly using the library implementation.
        """
        function = library.get_function(self.name)
        args = []
        static_iter = iter(self.arg_values.values())
        for input_type in self.input_types:
            if input_type == "grid":
                if not isinstance(current_value, Grid1D):
                    raise TypeError(f"{self.name} expected grid input.")
                args.append(current_value)
            elif input_type == "object":
                if not isinstance(current_value, Object1D):
                    raise TypeError(f"{self.name} expected object input.")
                args.append(current_value)
            else:
                try:
                    args.append(next(static_iter))
                except StopIteration as exc:
                    raise ValueError(f"Missing static argument for {self.name}.") from exc
        return function(*args)

    def to_json(self) -> Dict[str, object]:
        """
        JSON-serialisable representation of the NL function.
        """
        return {
            "function": self.name,
            "description": self.description,
            "input_types": self.input_types,
            "output_type": self.output_type,
            "arguments": [
                {"name": name, "value": value}
                for name, value in self.arg_values.items()
            ],
        }
