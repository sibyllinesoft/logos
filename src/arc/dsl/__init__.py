"""
Domain-Specific Language for ARC Grid Manipulation

This package implements a typed DSL for composing grid transformation programs.
The DSL provides primitives for object segmentation, geometric transformations,
and spatial reasoning operations commonly needed for ARC tasks.

Key components:
- primitives: Core grid manipulation functions
- grammar: Typed program syntax and composition rules
- cost_model: MDL-based cost estimation for program search
"""

from . import primitives
from . import grammar
from . import cost_model
from . import generator

__all__ = ["primitives", "grammar", "cost_model", "generator"]