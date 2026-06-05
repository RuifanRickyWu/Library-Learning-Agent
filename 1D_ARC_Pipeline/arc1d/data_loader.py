"""
Utilities for loading ARC 1-D datasets from JSON files.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, List, Tuple


class DatasetFormatError(ValueError):
    """Raised when the JSON file does not follow the expected ARC format."""


@dataclass
class ARCDataset:
    """
    Represents a single ARC 1-D task loaded from disk.

    Parameters
    ----------
    filepath:
        Path to the JSON file to load.
    """

    filepath: Path
    train_pairs: List[Tuple[List[int], List[int]]]
    test_inputs: List[List[int]]
    uuid: str

    def __init__(self, filepath: str) -> None:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        with path.open("r", encoding="utf-8") as f:
            try:
                payload = json.load(f)
            except json.JSONDecodeError as exc:
                raise DatasetFormatError(f"Invalid JSON in {filepath}: {exc}") from exc

        train_raw = payload.get("train")
        test_raw = payload.get("test")
        if not isinstance(train_raw, list) or not isinstance(test_raw, list):
            raise DatasetFormatError("Dataset JSON must contain 'train' and 'test' lists.")

        self.train_pairs = []
        for idx, pair in enumerate(train_raw):
            if not isinstance(pair, dict):
                raise DatasetFormatError(f"Training pair {idx} must be an object.")
            in_grid = pair.get("input")
            out_grid = pair.get("output")
            validated_in = self._validate_grid(in_grid, f"train[{idx}].input")
            validated_out = self._validate_grid(out_grid, f"train[{idx}].output")
            if len(validated_in) != len(validated_out):
                raise DatasetFormatError(
                    f"Training pair {idx} input/output lengths differ: "
                    f"{len(validated_in)} vs {len(validated_out)}"
                )
            self.train_pairs.append((validated_in, validated_out))

        # Use the length of the first training example to validate test inputs.
        grid_length = len(self.train_pairs[0][0]) if self.train_pairs else None
        self.test_inputs = []
        for idx, entry in enumerate(test_raw):
            grid = entry.get("input") if isinstance(entry, dict) else entry
            validated = self._validate_grid(grid, f"test[{idx}]")
            if grid_length is not None and len(validated) != grid_length:
                raise DatasetFormatError(
                    f"Test grid {idx} length {len(validated)} does not match training length {grid_length}."
                )
            self.test_inputs.append(validated)

        self.uuid = payload.get("uuid") or path.stem
        self.filepath = path

    @staticmethod
    def _validate_grid(grid: Iterable[int], context: str) -> List[int]:
        """
        Validate that the provided grid is a list of integers and return a new copy.
        """
        if not isinstance(grid, list):
            raise DatasetFormatError(f"{context} must be a list.")
        validated: List[int] = []
        if grid and isinstance(grid[0], list):
            for row_idx, row in enumerate(grid):
                if not isinstance(row, list):
                    raise DatasetFormatError(f"{context}[{row_idx}] must be a list of integers.")
                for col_idx, value in enumerate(row):
                    if not isinstance(value, int):
                        raise DatasetFormatError(f"{context}[{row_idx}][{col_idx}] must be an integer colour value.")
                    if value < 0:
                        raise DatasetFormatError(f"{context}[{row_idx}][{col_idx}] must be non-negative.")
                    validated.append(value)
            return validated
        for idx, value in enumerate(grid):
            if not isinstance(value, int):
                raise DatasetFormatError(f"{context}[{idx}] must be an integer colour value.")
            if value < 0:
                raise DatasetFormatError(f"{context}[{idx}] must be non-negative.")
            validated.append(value)
        return validated

    def get_training_data(self) -> List[Tuple[List[int], List[int]]]:
        """
        Return a defensive copy of the training input/output pairs.
        """
        return [(inp.copy(), out.copy()) for inp, out in self.train_pairs]

    def get_test_inputs(self) -> List[List[int]]:
        """
        Return a defensive copy of the test grids.
        """
        return [grid.copy() for grid in self.test_inputs]

    def save_prediction(self, prediction: List[int], out_path: str) -> None:
        """
        Write a predicted grid to JSON for downstream evaluation or submissions.
        """
        validated = self._validate_grid(prediction, "prediction")
        payload = {
            "uuid": self.uuid,
            "prediction": validated,
        }
        with Path(out_path).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def load_dataset(path: str) -> ARCDataset:
    """
    Convenience helper returning an :class:`ARCDataset` for the specified file.
    """
    return ARCDataset(path)
