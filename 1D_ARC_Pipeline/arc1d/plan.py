"""
Container for ordered meta-steps forming a program.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Union
from collections import OrderedDict

from .meta_step import TypedMetaStep
from .nl_function import NLFunction


@dataclass
class Plan:
    """
    Represents a sequence of NL functions and their grounded typed meta-steps.
    """

    steps: List[TypedMetaStep] = field(default_factory=list)
    nl_functions: List[NLFunction] = field(default_factory=list)

    def append(self, step: Union[TypedMetaStep, NLFunction]) -> None:
        """
        Append a new NL function or typed step to the plan.
        """
        if isinstance(step, NLFunction):
            self.add_nl_function(step)
        elif isinstance(step, TypedMetaStep):
            self.steps.append(step)
        else:
            raise TypeError("Plan can only contain TypedMetaStep or NLFunction instances.")

    def add_nl_function(self, nl_function: NLFunction) -> None:
        """
        Add an NL function and automatically ground it to a typed step.
        """
        self.nl_functions.append(nl_function)
        self.steps.append(nl_function.to_meta_step())

    def __iter__(self) -> Iterator[TypedMetaStep]:
        return iter(self.steps)

    def __repr__(self) -> str:
        names = [step.function_name for step in self.steps]
        return f"Plan(steps={names})"

    def to_json(self) -> List[dict]:
        if not self.nl_functions and self.steps:
            for step in self.steps:
                bound = NLFunction(
                    name=step.function_name,
                    input_types=step.input_types,
                    output_type=step.output_type,
                    description=step.description or "",
                    arg_values=OrderedDict(step.arg_values.items()),
                )
                self.nl_functions.append(bound)
        return [nl_function.to_json() for nl_function in self.nl_functions]
