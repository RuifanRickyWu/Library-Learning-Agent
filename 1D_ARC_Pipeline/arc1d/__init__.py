"""
arc1d package exposing the key building blocks of the 1-D ARC agentic framework.
"""

from .data_loader import ARCDataset, load_dataset
from .primitives import Pixel1D, Object1D, Grid1D
from .detector import ObjectDetector1D
from .meta_step import TypedMetaStep
from .plan import Plan
from .library import TypedFunction, FunctionLibrary
from .librarian import LibrarianAgent
from .developer import DeveloperAgent
from .executor import Executor
from .validator import Validator

__all__ = [
    "ARCDataset",
    "load_dataset",
    "Pixel1D",
    "Object1D",
    "Grid1D",
    "ObjectDetector1D",
    "TypedMetaStep",
    "Plan",
    "TypedFunction",
    "FunctionLibrary",
    "LibrarianAgent",
    "DeveloperAgent",
    "Executor",
    "Validator",
]
