"""
Typed NL function infrastructure and built-in functions.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from collections import OrderedDict

from .nl_function import NLFunction
from .primitives import Grid1D, Object1D, Pixel1D


class TypedFunction:
    """
    Encapsulates a callable along with its input/output type signature.
    """

    def __init__(self, name: str, input_types: List[str], output_type: str, implementation: Callable[..., Any]) -> None:
        self.name = name
        self.input_types = input_types
        self.output_type = output_type
        self.implementation = implementation

    def __call__(self, *args: Any) -> Any:
        return self.implementation(*args)

    def signature(self) -> str:
        inputs = " → ".join(self.input_types) if self.input_types else "∅"
        return f"{self.name}: {inputs} → {self.output_type}"


class FunctionLibrary:
    """
    Registry of typed NL functions with NLFunction metadata cached to disk.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else Path("library_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_json = self.cache_dir / "nl_functions.json"
        self.catalog_pkl = self.cache_dir / "nl_functions.pkl"
        self.functions: Dict[str, TypedFunction] = {}
        self.nl_functions: Dict[str, NLFunction] = {}
        self._load_nl_functions()

    def add_function(self, function: TypedFunction, nl_function: NLFunction | None = None) -> None:
        """
        Register a new typed function in the library.
        """
        if function.name in self.functions:
            raise ValueError(f"Function '{function.name}' already exists.")
        self.functions[function.name] = function
        if nl_function is not None:
            self.register_nl_function(nl_function)

    def register_nl_function(self, nl_function: NLFunction) -> None:
        self.nl_functions[nl_function.name] = nl_function
        self._persist_nl_functions()

    def get_nl_functions(self) -> List[NLFunction]:
        return list(self.nl_functions.values())

    def get_nl_function(self, name: str) -> NLFunction:
        """
        Retrieve the stored NL metadata for ``name``.
        """
        if name not in self.nl_functions:
            raise KeyError(f"NL function '{name}' not found in library.")
        return self.nl_functions[name]

    def get_function(self, name: str) -> TypedFunction:
        """
        Retrieve a function by name.
        """
        if name not in self.functions:
            raise KeyError(f"Function '{name}' not found in library.")
        return self.functions[name]

    def find_matching(self, input_types: List[str], output_type: str) -> Optional[TypedFunction]:
        """
        Return a function whose signature matches the provided types.
        """
        for function in self.functions.values():
            if function.input_types == input_types and function.output_type == output_type:
                return function
        return None

    def _load_nl_functions(self) -> None:
        if self.catalog_json.exists():
            try:
                data = json.loads(self.catalog_json.read_text(encoding="utf-8"))
                for entry in data:
                    name = entry.get("function")
                    if not name:
                        continue
                    nl_function = NLFunction(
                        name=name,
                        input_types=entry.get("input_types", []),
                        output_type=entry.get("output_type", "object"),
                        description=entry.get("description", ""),
                        arg_values=OrderedDict(
                            (arg.get("name"), arg.get("value")) for arg in entry.get("arguments", [])
                        ),
                    )
                    self.nl_functions[name] = nl_function
            except json.JSONDecodeError:
                pass
        elif self.catalog_pkl.exists():
            try:
                data = pickle.loads(self.catalog_pkl.read_bytes())
                if isinstance(data, list):
                    for entry in data:
                        if isinstance(entry, dict) and "function" in entry:
                            nl_function = NLFunction(
                                name=entry.get("function"),
                                input_types=entry.get("input_types", []),
                                output_type=entry.get("output_type", "object"),
                                description=entry.get("description", ""),
                                arg_values=OrderedDict(
                                    (arg.get("name"), arg.get("value")) for arg in entry.get("arguments", [])
                                ),
                            )
                            self.nl_functions[nl_function.name] = nl_function
            except Exception:
                pass

    def _persist_nl_functions(self) -> None:
        data = [fn.to_json() for fn in self.nl_functions.values()]
        self.catalog_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.catalog_pkl.write_bytes(pickle.dumps(data))

    @staticmethod
    def _move(obj: Object1D, distance: int, direction: str) -> Object1D:
        """
        Shift an object left/right by ``distance`` pixels.
        """
        if direction not in {"left", "right"}:
            raise ValueError("Direction must be 'left' or 'right'.")
        shift = distance if direction == "right" else -distance
        return obj.shift(shift)

    @staticmethod
    def _recolor(obj: Object1D, new_color: int) -> Object1D:
        """
        Recolour the object to ``new_color``.
        """
        return obj.recolor(new_color)

    @staticmethod
    def _combine(first: Object1D, second: Object1D) -> Object1D:
        """
        Merge two objects of the same colour.
        """
        first_color = first.color()
        second_color = second.color()
        if first_color != second_color:
            raise ValueError("Cannot combine objects of different colours.")
        merged_pixels = {pixel.index: pixel for pixel in first.pixels}
        for pixel in second.pixels:
            merged_pixels[pixel.index] = pixel
        return Object1D(merged_pixels.values())

    @staticmethod
    def _compact(obj: Object1D, start_index: int) -> Object1D:
        """
        Reindex an object's pixels so they form a contiguous block starting at ``start_index``.
        """
        sorted_pixels = sorted(obj.pixels, key=lambda p: p.index)
        color = obj.color()
        new_pixels = [Pixel1D(start_index + offset, color) for offset, _ in enumerate(sorted_pixels)]
        return Object1D(new_pixels) if new_pixels else Object1D([])

    @staticmethod
    def _objects_to_grid(obj: Object1D | List[Object1D], grid_length: int) -> Grid1D:
        """
        Write an object or list of objects into a blank grid of ``grid_length``.
        """
        if grid_length <= 0:
            raise ValueError("Grid length must be positive.")
        blank = Grid1D([0] * grid_length)
        objects = obj if isinstance(obj, list) else [obj]
        return blank.replace_objects(objects)
