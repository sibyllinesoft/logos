"""
LRM (Large Reasoning Model) package.

This package provides the core LRM model implementation with comprehensive
shape invariant validation and runtime safety checks.
"""

from .shape_invariants import (
    ShapeValidator,
    ShapeViolationError,
    ShapeSpec,
    get_validator,
    set_validator_strict,
    validate_lrm_forward,
    validate_shapes,
    shape_validation_disabled,
    log_training_step_shapes,
    create_shape_summary,
)

__all__ = [
    "ShapeValidator",
    "ShapeViolationError",
    "ShapeSpec",
    "get_validator",
    "set_validator_strict",
    "validate_lrm_forward",
    "validate_shapes",
    "shape_validation_disabled",
    "log_training_step_shapes",
    "create_shape_summary",
]
