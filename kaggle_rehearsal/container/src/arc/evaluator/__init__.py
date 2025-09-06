"""
Program Evaluation and Validation for ARC DSL

This package provides execution and validation capabilities for ARC programs,
enabling testing of candidate solutions against training examples and
validation of program correctness.

Key components:
- runner: Program execution engine for DSL operations
- validator: Output validation and correctness checking
"""

from . import runner
from . import validator

__all__ = ["runner", "validator"]