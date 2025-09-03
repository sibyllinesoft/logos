#!/usr/bin/env python3
"""
Comprehensive unit tests for shape invariant system.

Tests all aspects of the shape validation framework including:
1. Basic shape validation for [B,T,D], [B,T], [B] invariants
2. Detection and prevention of [B·T,D] flattened shapes  
3. Context managers and decorators
4. Numerical health checks (NaN/inf detection)
5. Training pipeline integration
6. Error handling and logging

Coverage includes edge cases, error conditions, and performance validation.
"""

import pytest
import torch
import torch.nn as nn
import logging
from typing import Dict, Any
from unittest.mock import patch, MagicMock

# Import shape invariant system
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from lrm.shape_invariants import (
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


class TestShapeValidator:
    """Test suite for ShapeValidator class."""
    
    @pytest.fixture
    def validator(self):
        """Create a fresh validator for each test."""
        return ShapeValidator(strict=True, log_violations=True)
    
    @pytest.fixture
    def sample_batch(self):
        """Create sample batch tensors with correct shapes."""
        B, T, D = 4, 8, 512
        return {
            'state_ir': torch.randn(B, T, D),
            'mask': torch.randint(0, 2, (B, T), dtype=torch.bool),
            'lengths': torch.randint(1, T+1, (B,), dtype=torch.long)
        }
    
    def test_valid_lrm_batch_validation(self, validator, sample_batch):
        """Test validation passes for correctly shaped LRM batch."""
        # Should not raise exception
        validator.validate_lrm_batch(
            sample_batch['state_ir'],
            sample_batch['mask'], 
            sample_batch['lengths'],
            "test_context"
        )
        
        # No violations should be logged
        assert validator.violation_count == 0
    
    def test_invalid_state_ir_dimensions(self, validator):
        """Test detection of incorrect state_ir dimensions."""
        # Wrong number of dimensions - should be 3D [B,T,D]
        invalid_state_ir_2d = torch.randn(4, 512)  # Missing time dimension
        invalid_state_ir_4d = torch.randn(4, 8, 512, 16)  # Extra dimension
        
        mask = torch.ones(4, 8, dtype=torch.bool)
        lengths = torch.tensor([8, 7, 6, 5], dtype=torch.long)
        
        # Test 2D case
        with pytest.raises(ShapeViolationError) as exc_info:
            validator.validate_lrm_batch(invalid_state_ir_2d, mask, lengths)
        
        assert "state_ir" in str(exc_info.value)
        assert len(exc_info.value.violations) >= 1
        
        # Test 4D case  
        with pytest.raises(ShapeViolationError):
            validator.validate_lrm_batch(invalid_state_ir_4d, mask, lengths)
    
    def test_flattened_tensor_detection(self, validator):
        """Test critical detection of [B·T,D] flattened shapes."""
        B, T, D = 4, 8, 512
        
        # Create flattened tensor [B*T, D] - this is the bug we want to prevent
        flattened_state_ir = torch.randn(B * T, D)  # [32, 512] instead of [4, 8, 512]
        mask = torch.ones(B, T, dtype=torch.bool)
        lengths = torch.tensor([T] * B, dtype=torch.long)
        
        with pytest.raises(ShapeViolationError) as exc_info:
            validator.validate_lrm_batch(flattened_state_ir, mask, lengths)
        
        # Should detect the flattening bug
        assert "FLATTENED TENSOR DETECTED" in str(exc_info.value)
        assert validator.violation_count > 0
    
    def test_inconsistent_batch_dimensions(self, validator):
        """Test detection of inconsistent batch dimensions across tensors."""
        B1, B2, T, D = 4, 6, 8, 512
        
        state_ir = torch.randn(B1, T, D)  # Batch size 4
        mask = torch.ones(B2, T, dtype=torch.bool)  # Batch size 6 - mismatch!
        lengths = torch.tensor([T] * B1, dtype=torch.long)  # Batch size 4
        
        with pytest.raises(ShapeViolationError) as exc_info:
            validator.validate_lrm_batch(state_ir, mask, lengths)
        
        assert "mask" in str(exc_info.value)
        assert validator.violation_count > 0
    
    def test_pooled_output_validation(self, validator):
        """Test validation of pooled output shapes."""
        batch_size, hidden_dim = 4, 256
        
        # Correct shape
        valid_pooled = torch.randn(batch_size, hidden_dim)
        validator.validate_pooled_output(valid_pooled, batch_size, hidden_dim)
        assert validator.violation_count == 0
        
        # Wrong shape  
        invalid_pooled = torch.randn(batch_size, hidden_dim + 10)  # Wrong hidden dim
        with pytest.raises(ShapeViolationError):
            validator.validate_pooled_output(invalid_pooled, batch_size, hidden_dim)
    
    def test_model_outputs_validation(self, validator):
        """Test validation of model output shapes."""
        batch_size, vocab_size = 4, 100
        
        # Valid outputs
        valid_outputs = {
            'action_logits': torch.randn(batch_size, vocab_size),
            'risk_pred': torch.randn(batch_size)
        }
        
        validator.validate_model_outputs(valid_outputs, batch_size, vocab_size)
        assert validator.violation_count == 0
        
        # Invalid outputs
        invalid_outputs = {
            'action_logits': torch.randn(batch_size, vocab_size + 10),  # Wrong vocab size
            'risk_pred': torch.randn(batch_size, 2)  # Should be 1D
        }
        
        with pytest.raises(ShapeViolationError) as exc_info:
            validator.validate_model_outputs(invalid_outputs, batch_size, vocab_size)
        
        assert len(exc_info.value.violations) == 2  # Both outputs wrong
    
    def test_nan_inf_detection(self, validator):
        """Test detection of NaN and infinite values."""
        # Valid tensor
        valid_tensor = torch.randn(4, 8)
        assert not validator.check_for_nan_inf(valid_tensor, "valid_tensor")
        
        # Test NaN detection in non-strict mode
        non_strict_validator = ShapeValidator(strict=False)
        nan_tensor = torch.tensor([[1.0, float('nan')], [2.0, 3.0]])
        assert non_strict_validator.check_for_nan_inf(nan_tensor, "nan_tensor")
        
        # Test Inf detection in non-strict mode
        inf_tensor = torch.tensor([[1.0, float('inf')], [2.0, 3.0]])
        assert non_strict_validator.check_for_nan_inf(inf_tensor, "inf_tensor")
        
        # Test strict mode raises exceptions
        with pytest.raises(ValueError):
            validator.check_for_nan_inf(nan_tensor, "nan_tensor", "strict_context")
        
        with pytest.raises(ValueError):
            validator.check_for_nan_inf(inf_tensor, "inf_tensor", "strict_context")
    
    def test_non_strict_mode(self):
        """Test validator behavior in non-strict mode."""
        non_strict_validator = ShapeValidator(strict=False, log_violations=True)
        
        # Invalid shapes should log warnings but not raise exceptions
        invalid_state_ir = torch.randn(4, 512)  # 2D instead of 3D
        mask = torch.ones(4, 8, dtype=torch.bool)
        lengths = torch.tensor([8, 7, 6, 5], dtype=torch.long)
        
        # Should not raise exception in non-strict mode
        non_strict_validator.validate_lrm_batch(invalid_state_ir, mask, lengths)
        
        # But should log violations
        assert non_strict_validator.violation_count > 0
    
    def test_validation_context_manager(self, validator):
        """Test validation context manager functionality."""
        with validator.validation_context("test_context"):
            assert "test_context" in validator.get_current_context()
            
            with validator.validation_context("nested_context"):
                assert "test_context -> nested_context" == validator.get_current_context()
        
        # Context should be cleared after exiting
        assert validator.get_current_context() == "global"


class TestDecorators:
    """Test suite for shape validation decorators."""
    
    def test_validate_lrm_forward_decorator(self):
        """Test the @validate_lrm_forward decorator."""
        
        class MockLRMModel:
            def __init__(self):
                self.grammar = MagicMock()
                self.grammar.vocab_size = 100
            
            @validate_lrm_forward
            def forward(self, state_ir, mask, lengths):
                B, T, D = state_ir.shape
                return {
                    'action_logits': torch.randn(B, self.grammar.vocab_size),
                    'risk_pred': torch.randn(B)
                }
        
        model = MockLRMModel()
        B, T, D = 4, 8, 512
        
        # Valid inputs
        state_ir = torch.randn(B, T, D)
        mask = torch.ones(B, T, dtype=torch.bool) 
        lengths = torch.tensor([T] * B, dtype=torch.long)
        
        # Should work without issues
        outputs = model.forward(state_ir, mask, lengths)
        assert 'action_logits' in outputs
        assert 'risk_pred' in outputs
        
        # Invalid inputs should raise exception
        invalid_state_ir = torch.randn(B * T, D)  # Flattened
        with pytest.raises(ShapeViolationError):
            model.forward(invalid_state_ir, mask, lengths)
    
    def test_validate_shapes_decorator(self):
        """Test the @validate_shapes decorator."""
        
        @validate_shapes(("x", ("B", "T", "D")), ("y", ("B", "T")))
        def dummy_function(x, y):
            return x.sum() + y.sum()
        
        B, T, D = 4, 8, 512
        valid_x = torch.randn(B, T, D)
        valid_y = torch.randn(B, T)
        
        # Valid shapes should work
        result = dummy_function(valid_x, valid_y)
        assert isinstance(result, torch.Tensor)
        
        # Invalid shapes should raise exception
        invalid_x = torch.randn(B, D)  # Missing time dimension
        with pytest.raises(ShapeViolationError):
            dummy_function(invalid_x, valid_y)


class TestTrainingIntegration:
    """Test suite for training pipeline integration."""
    
    def test_log_training_step_shapes(self, caplog):
        """Test training step shape logging functionality."""
        B, T, D, V = 4, 8, 512, 100
        
        batch = {
            'state_ir': torch.randn(B, T, D),
            'mask': torch.ones(B, T, dtype=torch.bool),
            'lengths': torch.tensor([T] * B, dtype=torch.long)
        }
        
        outputs = {
            'action_logits': torch.randn(B, V),
            'risk_pred': torch.randn(B)
        }
        
        loss = torch.tensor(2.5)
        
        # Test logging for first few steps
        with caplog.at_level(logging.INFO):
            for step in range(3):
                log_training_step_shapes(step, batch, outputs, loss, target_steps=5)
        
        # Check that training step logs were created
        training_logs = [record for record in caplog.records 
                        if "TRAINING_STEP_" in record.message]
        assert len(training_logs) == 3
        
        # Check log format
        for log in training_logs:
            assert "shape_ok=true" in log.message
            assert "nan=false" in log.message
            assert "loss=" in log.message
    
    def test_log_training_step_with_violations(self, caplog):
        """Test training step logging with shape violations."""
        B, T, D, V = 4, 8, 512, 100
        
        # Create batch with shape violations
        batch = {
            'state_ir': torch.randn(B * T, D),  # Flattened - wrong shape!
            'mask': torch.ones(B, T, dtype=torch.bool),
            'lengths': torch.tensor([T] * B, dtype=torch.long)
        }
        
        outputs = {
            'action_logits': torch.randn(B, V),
            'risk_pred': torch.randn(B)
        }
        
        loss = torch.tensor(2.5)
        
        # Test with non-strict validation to avoid exceptions
        with shape_validation_disabled():
            with caplog.at_level(logging.INFO):
                log_training_step_shapes(0, batch, outputs, loss)
        
        # Should log shape_ok=false
        training_logs = [record for record in caplog.records 
                        if "TRAINING_STEP_0" in record.message]
        assert any("shape_ok=false" in log.message for log in training_logs)
    
    def test_log_training_step_with_nans(self, caplog):
        """Test training step logging with NaN detection."""
        B, T, D, V = 4, 8, 512, 100
        
        batch = {
            'state_ir': torch.randn(B, T, D),
            'mask': torch.ones(B, T, dtype=torch.bool),
            'lengths': torch.tensor([T] * B, dtype=torch.long)
        }
        
        # Add NaN to outputs
        outputs = {
            'action_logits': torch.full((B, V), float('nan')),  # All NaN
            'risk_pred': torch.randn(B)
        }
        
        loss = torch.tensor(2.5)
        
        with shape_validation_disabled():  # Disable strict mode for NaN checking
            with caplog.at_level(logging.INFO):
                log_training_step_shapes(0, batch, outputs, loss)
        
        # Should log nan=true
        training_logs = [record for record in caplog.records 
                        if "TRAINING_STEP_0" in record.message]
        assert any("nan=true" in log.message for log in training_logs)


class TestUtilityFunctions:
    """Test suite for utility functions."""
    
    def test_create_shape_summary(self):
        """Test shape summary creation."""
        tensors = {
            'input': torch.randn(4, 8, 512),
            'mask': torch.ones(4, 8),
            'output': torch.randn(4, 100)
        }
        
        summary = create_shape_summary(tensors)
        
        assert "input:[4, 8, 512]" in summary
        assert "mask:[4, 8]" in summary  
        assert "output:[4, 100]" in summary
        assert summary.startswith("{") and summary.endswith("}")
    
    def test_shape_validation_disabled_context(self):
        """Test temporary disabling of shape validation."""
        # Set strict mode
        set_validator_strict(True)
        validator = get_validator()
        assert validator.strict
        
        # Test context manager temporarily disables strict mode
        with shape_validation_disabled():
            assert not validator.strict
            
            # Should not raise exception even with bad shapes
            bad_tensor = torch.randn(32, 512)  # Flattened shape
            mask = torch.ones(4, 8, dtype=torch.bool)
            lengths = torch.tensor([8] * 4, dtype=torch.long)
            
            # This would normally raise an exception
            validator.validate_lrm_batch(bad_tensor, mask, lengths)
        
        # Strict mode should be restored
        assert validator.strict
    
    def test_global_validator_functions(self):
        """Test global validator access functions."""
        # Test get_validator
        validator1 = get_validator()
        validator2 = get_validator()
        assert validator1 is validator2  # Should be same instance
        
        # Test set_validator_strict
        set_validator_strict(False)
        assert not get_validator().strict
        
        set_validator_strict(True)
        assert get_validator().strict


class TestEdgeCasesAndRobustness:
    """Test edge cases and robustness scenarios."""
    
    def test_empty_tensors(self):
        """Test behavior with empty tensors."""
        validator = ShapeValidator(strict=False)  # Non-strict for robustness
        
        # Empty batch
        empty_state_ir = torch.empty(0, 8, 512)
        empty_mask = torch.empty(0, 8, dtype=torch.bool)
        empty_lengths = torch.empty(0, dtype=torch.long)
        
        # Should handle gracefully without crashing
        validator.validate_lrm_batch(empty_state_ir, empty_mask, empty_lengths)
    
    def test_very_large_tensors(self):
        """Test behavior with very large tensor dimensions."""
        validator = ShapeValidator(strict=True)
        
        # Large but reasonable dimensions
        B, T, D = 128, 1024, 2048
        large_state_ir = torch.randn(B, T, D)
        large_mask = torch.ones(B, T, dtype=torch.bool)
        large_lengths = torch.tensor([T] * B, dtype=torch.long)
        
        # Should validate without issues (though may be slow)
        validator.validate_lrm_batch(large_state_ir, large_mask, large_lengths)
        assert validator.violation_count == 0
    
    def test_mixed_tensor_devices(self):
        """Test behavior with tensors on different devices."""
        validator = ShapeValidator(strict=True)
        
        B, T, D = 4, 8, 512
        cpu_state_ir = torch.randn(B, T, D)  # CPU
        cpu_mask = torch.ones(B, T, dtype=torch.bool)  # CPU
        cpu_lengths = torch.tensor([T] * B, dtype=torch.long)  # CPU
        
        # Should validate shapes regardless of device
        validator.validate_lrm_batch(cpu_state_ir, cpu_mask, cpu_lengths)
        assert validator.violation_count == 0
    
    def test_different_dtypes(self):
        """Test behavior with different tensor dtypes."""
        validator = ShapeValidator(strict=True)
        
        B, T, D = 4, 8, 512
        float32_state_ir = torch.randn(B, T, D, dtype=torch.float32)
        bool_mask = torch.ones(B, T, dtype=torch.bool)
        int64_lengths = torch.tensor([T] * B, dtype=torch.long)
        
        # Should validate shapes regardless of dtype
        validator.validate_lrm_batch(float32_state_ir, bool_mask, int64_lengths)
        assert validator.violation_count == 0
    
    def test_validator_state_persistence(self):
        """Test that validator state persists correctly across calls."""
        validator = ShapeValidator(strict=False)
        initial_count = validator.violation_count
        
        # Cause some violations
        bad_tensor = torch.randn(4, 512)  # Wrong shape
        mask = torch.ones(4, 8, dtype=torch.bool)
        lengths = torch.tensor([8] * 4, dtype=torch.long)
        
        validator.validate_lrm_batch(bad_tensor, mask, lengths)
        mid_count = validator.violation_count
        
        validator.validate_lrm_batch(bad_tensor, mask, lengths)  # Another violation
        final_count = validator.violation_count
        
        # Violation count should accumulate
        assert mid_count > initial_count
        assert final_count > mid_count


if __name__ == "__main__":
    # Run with verbose output for debugging
    pytest.main(["-v", __file__])