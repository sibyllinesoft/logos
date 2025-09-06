"""
ARC (Abstraction and Reasoning Corpus) Module

This module implements a Domain-Specific Language (DSL) for solving ARC tasks
through compositional program synthesis. The architecture follows the plan
outlined in TODO.md with three main components:

1. DSL - Grid manipulation primitives and typed grammar
2. Segmenter - Object detection and feature extraction  
3. Evaluator - Program execution and validation

The approach uses Minimum Description Length (MDL) principles to find
compact programs that generalize from input-output examples.
"""

from typing import List, Dict, Any, Tuple
import numpy as np

# Type aliases for ARC grids and objects
Grid = np.ndarray  # 2D array of integers (0-9 colors)
Object = Dict[str, Any]  # Segmented object with properties
Program = List[str]  # Sequence of DSL operations

# Re-export main components
from .dsl import primitives, grammar, cost_model, generator
from .segmenter import components, features  
from .evaluator import runner, validator
from .solver import ARCSolver, ARCTask, create_simple_arc_solver, load_arc_task_from_json
from .datasets import ARCDatasetLoader, TaskHarness, create_evaluation_harness

__version__ = "0.1.0"
__all__ = [
    "Grid", 
    "Object", 
    "Program",
    "primitives",
    "grammar", 
    "cost_model",
    "generator",
    "components",
    "features",
    "runner", 
    "validator",
    "ARCSolver",
    "ARCTask", 
    "create_simple_arc_solver",
    "load_arc_task_from_json",
    "ARCDatasetLoader",
    "TaskHarness", 
    "create_evaluation_harness"
]