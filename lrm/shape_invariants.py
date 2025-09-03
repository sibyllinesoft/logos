#!/usr/bin/env python3
"""
Comprehensive shape invariant system for LRM training pipeline.

This module provides runtime shape assertions, validation context managers,
and decorators to prevent "flatten T" bugs and ensure consistent tensor shapes
throughout the LRM training pipeline.

Key invariants enforced:
- Input sequences: [B,T,D] (batch, time, dimensions)  
- Attention masks: [B,T] (batch, time)
- Sequence lengths: [B] (batch)
- NO flattened shapes: [B·T,D] will cause immediate abort

Features:
- Runtime shape validation with detailed error messages
- Context managers for scoped validation
- Decorators for automatic function validation
- Comprehensive logging of shape violations
- Integration with existing LRM model architecture
"""

import torch
import logging
import functools
import traceback
from typing import Dict, Any, Optional, Tuple, Union, List, Callable
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ShapeSpec:
    """Specification for expected tensor shape."""
    name: str
    expected_shape: Tuple[str, ...]  # Symbolic shape like ("B", "T", "D")
    actual_shape: Tuple[int, ...]
    tensor_type: str = "torch.Tensor"
    
    def __str__(self) -> str:
        return f"{self.name}: expected {self.expected_shape}, got {self.actual_shape}"


class ShapeViolationError(Exception):
    """Exception raised when tensor shapes violate invariants."""
    
    def __init__(self, message: str, violations: List[ShapeSpec], context: str = ""):
        super().__init__(message)
        self.violations = violations
        self.context = context
        self.message = message
    
    def __str__(self) -> str:
        lines = [self.message]
        if self.context:
            lines.append(f"Context: {self.context}")
        lines.append("Shape violations:")
        for violation in self.violations:
            lines.append(f"  - {violation}")
        return "\n".join(lines)


class ShapeValidator:
    """Runtime shape validation for LRM tensors."""
    
    def __init__(self, strict: bool = True, log_violations: bool = True):
        """
        Initialize shape validator.
        
        Args:
            strict: If True, raise exceptions on violations. If False, log warnings.
            log_violations: Whether to log shape violations for debugging.
        """
        self.strict = strict
        self.log_violations = log_violations
        self.violation_count = 0
        self._context_stack = []
    
    def _log_violation(self, violation: ShapeSpec, context: str = ""):
        """Log a shape violation with full context."""
        self.violation_count += 1
        
        if self.log_violations:
            logger.error(
                f"SHAPE VIOLATION #{self.violation_count}: {violation}"
                f"{' in ' + context if context else ''}"
            )
            
            # Log stack trace for debugging
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Stack trace for shape violation:")
                for line in traceback.format_stack()[:-2]:  # Exclude this function
                    logger.debug(line.strip())
    
    def validate_lrm_batch(self, 
                          state_ir: torch.Tensor,
                          mask: torch.Tensor,
                          lengths: torch.Tensor,
                          context: str = "LRM batch") -> None:
        """
        Validate core LRM batch tensors against shape invariants.
        
        Enforces:
        - state_ir: [B,T,D] - input sequences  
        - mask: [B,T] - attention masks
        - lengths: [B] - sequence lengths
        
        Args:
            state_ir: Input sequence tensor
            mask: Attention mask tensor  
            lengths: Sequence length tensor
            context: Description of validation context
            
        Raises:
            ShapeViolationError: If shapes violate invariants and strict=True
        """
        violations = []
        
        # Check for critical flattened tensor bug first
        if state_ir.dim() == 2:
            # This could be a flattened [B*T, D] tensor
            # Check if it looks like flattened data by comparing with expected mask/lengths
            if mask.dim() == 2 and lengths.dim() == 1:
                expected_B = mask.shape[0]
                expected_T = mask.shape[1] 
                expected_BT = expected_B * expected_T
                
                if state_ir.shape[0] == expected_BT:
                    # This is definitely a flattened tensor [B*T, D]
                    violations.append(ShapeSpec(
                        "state_ir [FLATTENED TENSOR DETECTED]", ("B", "T", "D"), state_ir.shape, "CRITICAL BUG"
                    ))
            
            # Also flag as wrong dimensions
            violations.append(ShapeSpec(
                "state_ir", ("B", "T", "D"), state_ir.shape, "sequence tensor"
            ))
        elif state_ir.dim() != 3:
            violations.append(ShapeSpec(
                "state_ir", ("B", "T", "D"), state_ir.shape, "sequence tensor"
            ))
        else:
            B, T, D = state_ir.shape
            
            # Validate mask shape
            if mask.shape != (B, T):
                violations.append(ShapeSpec(
                    "mask", ("B", "T"), mask.shape, "attention mask"
                ))
            
            # Validate lengths shape
            if lengths.shape != (B,):
                violations.append(ShapeSpec(
                    "lengths", ("B",), lengths.shape, "sequence lengths"
                ))
        
        if violations:
            for violation in violations:
                self._log_violation(violation, context)
            
            if self.strict:
                raise ShapeViolationError(
                    f"Shape invariant violations in {context}",
                    violations,
                    context
                )
    
    def validate_pooled_output(self,
                              pooled: torch.Tensor,
                              batch_size: int,
                              hidden_dim: int,
                              context: str = "pooled output") -> None:
        """
        Validate pooled output has correct shape [B, hidden_dim].
        
        Args:
            pooled: Pooled tensor to validate
            batch_size: Expected batch size
            hidden_dim: Expected hidden dimension
            context: Description of validation context
            
        Raises:
            ShapeViolationError: If shape is incorrect and strict=True
        """
        expected_shape = (batch_size, hidden_dim)
        
        if pooled.shape != expected_shape:
            violation = ShapeSpec(
                "pooled", ("B", "H"), pooled.shape, "pooled output"
            )
            self._log_violation(violation, context)
            
            if self.strict:
                raise ShapeViolationError(
                    f"Pooled output shape violation in {context}",
                    [violation],
                    context
                )
    
    def validate_model_outputs(self,
                              outputs: Dict[str, torch.Tensor],
                              batch_size: int,
                              vocab_size: int,
                              context: str = "model outputs") -> None:
        """
        Validate LRM model output shapes.
        
        Args:
            outputs: Model output dictionary
            batch_size: Expected batch size
            vocab_size: Expected vocabulary size
            context: Description of validation context
            
        Raises:
            ShapeViolationError: If output shapes are incorrect and strict=True
        """
        violations = []
        
        # Validate action logits
        if 'action_logits' in outputs:
            action_logits = outputs['action_logits']
            expected_shape = (batch_size, vocab_size)
            if action_logits.shape != expected_shape:
                violations.append(ShapeSpec(
                    "action_logits", ("B", "V"), action_logits.shape, "action predictions"
                ))
        
        # Validate risk predictions
        if 'risk_pred' in outputs:
            risk_pred = outputs['risk_pred']
            expected_shape = (batch_size,)
            if risk_pred.shape != expected_shape:
                violations.append(ShapeSpec(
                    "risk_pred", ("B",), risk_pred.shape, "risk predictions"
                ))
        
        if violations:
            for violation in violations:
                self._log_violation(violation, context)
            
            if self.strict:
                raise ShapeViolationError(
                    f"Model output shape violations in {context}",
                    violations,
                    context
                )
    
    def check_for_nan_inf(self,
                         tensor: torch.Tensor,
                         name: str,
                         context: str = "") -> bool:
        """
        Check tensor for NaN or infinite values.
        
        Args:
            tensor: Tensor to check
            name: Name of tensor for logging
            context: Description of context
            
        Returns:
            True if tensor contains NaN/inf, False otherwise
        """
        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()
        
        if has_nan or has_inf:
            logger.error(
                f"NUMERICAL VIOLATION in {name}: "
                f"has_nan={has_nan}, has_inf={has_inf}"
                f"{' in ' + context if context else ''}"
            )
            
            if self.strict:
                raise ValueError(
                    f"NaN/Inf detected in {name} in {context}"
                )
            
            return True
        
        return False
    
    @contextmanager
    def validation_context(self, context_name: str):
        """
        Context manager for scoped shape validation.
        
        Args:
            context_name: Name of validation context
            
        Example:
            with validator.validation_context("forward_pass"):
                outputs = model(inputs)
        """
        self._context_stack.append(context_name)
        try:
            yield self
        finally:
            self._context_stack.pop()
    
    def get_current_context(self) -> str:
        """Get current validation context from stack."""
        return " -> ".join(self._context_stack) if self._context_stack else "global"


# Global validator instance
_global_validator = ShapeValidator(strict=True, log_violations=True)


def get_validator() -> ShapeValidator:
    """Get global shape validator instance."""
    return _global_validator


def set_validator_strict(strict: bool) -> None:
    """Set global validator strict mode."""
    _global_validator.strict = strict


def validate_lrm_forward(func: Callable) -> Callable:
    """
    Decorator for automatic LRM forward pass validation.
    
    Validates input tensors and output shapes automatically.
    
    Example:
        @validate_lrm_forward
        def forward(self, state_ir, mask, lengths):
            # Function body
            return outputs
    """
    @functools.wraps(func)
    def wrapper(self, state_ir: torch.Tensor, mask: torch.Tensor, 
                lengths: torch.Tensor, *args, **kwargs):
        
        validator = get_validator()
        
        with validator.validation_context(f"{self.__class__.__name__}.{func.__name__}"):
            # Pre-validation
            validator.validate_lrm_batch(state_ir, mask, lengths, "forward input")
            
            # Check for NaN/inf in inputs
            validator.check_for_nan_inf(state_ir, "state_ir", "forward input")
            validator.check_for_nan_inf(mask.float(), "mask", "forward input")
            
            # Call original function
            outputs = func(self, state_ir, mask, lengths, *args, **kwargs)
            
            # Post-validation
            if isinstance(outputs, dict):
                batch_size = state_ir.shape[0]
                vocab_size = getattr(self, 'vocab_size', None) or getattr(self.grammar, 'vocab_size', None)
                
                if vocab_size is not None:
                    validator.validate_model_outputs(outputs, batch_size, vocab_size, "forward output")
                
                # Check outputs for NaN/inf
                for name, tensor in outputs.items():
                    if isinstance(tensor, torch.Tensor):
                        validator.check_for_nan_inf(tensor, f"outputs.{name}", "forward output")
            
            return outputs
    
    return wrapper


def validate_shapes(*shape_specs) -> Callable:
    """
    Decorator for general purpose shape validation.
    
    Args:
        shape_specs: Tuples of (param_name, expected_symbolic_shape)
        
    Example:
        @validate_shapes(("x", ("B", "T", "D")), ("mask", ("B", "T")))
        def process_batch(x, mask):
            pass
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            validator = get_validator()
            
            # Get function signature to map args to param names
            import inspect
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            violations = []
            
            for param_name, expected_symbolic_shape in shape_specs:
                if param_name in bound_args.arguments:
                    tensor = bound_args.arguments[param_name]
                    if isinstance(tensor, torch.Tensor):
                        if len(expected_symbolic_shape) != tensor.dim():
                            violations.append(ShapeSpec(
                                param_name, expected_symbolic_shape, tensor.shape
                            ))
            
            if violations and validator.strict:
                raise ShapeViolationError(
                    f"Shape violations in {func.__name__}",
                    violations,
                    func.__name__
                )
            
            return func(*args, **kwargs)
        
        return wrapper
    
    return decorator


@contextmanager
def shape_validation_disabled():
    """Temporarily disable strict shape validation."""
    validator = get_validator()
    old_strict = validator.strict
    validator.strict = False
    try:
        yield
    finally:
        validator.strict = old_strict


def log_training_step_shapes(step: int, 
                           batch: Dict[str, torch.Tensor],
                           outputs: Dict[str, torch.Tensor],
                           loss: torch.Tensor,
                           target_steps: int = 10) -> None:
    """
    Log shape and numerical health for first N training steps.
    
    Args:
        step: Current training step (0-indexed)
        batch: Input batch tensors
        outputs: Model output tensors
        loss: Training loss
        target_steps: Number of initial steps to log
    """
    if step >= target_steps:
        return
    
    validator = get_validator()
    
    # Check shape and numerical health - temporarily disable strict mode for logging
    shape_ok = True
    nan_detected = False
    old_strict = validator.strict
    validator.strict = False  # Don't raise exceptions during logging
    
    try:
        # Check shapes
        if 'state_ir' in batch and 'mask' in batch and 'lengths' in batch:
            initial_count = validator.violation_count
            validator.validate_lrm_batch(
                batch['state_ir'], batch['mask'], batch['lengths'], 
                f"training_step_{step}"
            )
            if validator.violation_count > initial_count:
                shape_ok = False
        
        if isinstance(outputs, dict) and 'action_logits' in outputs:
            batch_size = batch['state_ir'].shape[0] if 'state_ir' in batch else None
            if batch_size:
                vocab_size = outputs['action_logits'].shape[1]
                initial_count = validator.violation_count
                validator.validate_model_outputs(
                    outputs, batch_size, vocab_size, f"training_step_{step}"
                )
                if validator.violation_count > initial_count:
                    shape_ok = False
        
        # Check numerical health
        for name, tensor in {**batch, **outputs, 'loss': loss}.items():
            if isinstance(tensor, torch.Tensor):
                if validator.check_for_nan_inf(tensor, name, f"training_step_{step}"):
                    nan_detected = True
                    
    except Exception:
        shape_ok = False
    finally:
        validator.strict = old_strict  # Restore strict mode
    
    # Log training health status
    logger.info(
        f"TRAINING_STEP_{step:02d}: "
        f"shape_ok={str(shape_ok).lower()}, "
        f"nan={str(nan_detected).lower()}, "
        f"loss={loss.item():.6f}"
    )


def create_shape_summary(tensors: Dict[str, torch.Tensor]) -> str:
    """
    Create a compact shape summary for logging.
    
    Args:
        tensors: Dictionary of tensors to summarize
        
    Returns:
        Formatted string with tensor shapes
    """
    shapes = []
    for name, tensor in tensors.items():
        if isinstance(tensor, torch.Tensor):
            shapes.append(f"{name}:{list(tensor.shape)}")
    
    return "{" + ", ".join(shapes) + "}"


# Backward compatibility aliases
validate_batch_shapes = lambda state_ir, mask, lengths, context="": get_validator().validate_lrm_batch(
    state_ir, mask, lengths, context
)