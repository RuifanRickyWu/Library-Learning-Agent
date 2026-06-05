"""
Validation utilities for comparing predicted and expected grids.
"""

from __future__ import annotations

from typing import List

from .primitives import Grid1D


class Validator:
    """
    Provides helper methods for comparing predictions against ground truth.
    """

    @staticmethod
    def validate_pair(predicted: Grid1D, ground_truth: Grid1D) -> bool:
        """
        Return True if ``predicted`` matches ``ground_truth`` exactly.
        """
        if isinstance(predicted, Grid1D) and isinstance(ground_truth, Grid1D):
            return predicted.to_colors() == ground_truth.to_colors()
        return False

    @staticmethod
    def accuracy(predictions: List[Grid1D], ground_truths: List[Grid1D]) -> float:
        """
        Compute average accuracy across multiple predictions.
        """
        if not predictions:
            return 0.0
        correct = sum(
            1 for pred, truth in zip(predictions, ground_truths) if pred.to_colors() == truth.to_colors()
        )
        return correct / len(predictions)
