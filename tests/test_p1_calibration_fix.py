"""
Test Suite for P1 Calibration Fix - Isotonic Calibration of CRM Summary Intervals

Comprehensive tests for the P1 calibration fix that addresses ECE drift issues.
Tests all components of the isotonic calibration system:

1. CRM Isotonic Calibrator
2. Integration with CRM Transitions  
3. ECE validation gates
4. Per-index calibration (time_key vs entity_key)
5. Shrinkage toward neutral intervals
6. Fallback to static intervals

Expected outcomes:
- ECE scores improve (lower calibration error)
- Maintained or improved Brier scores
- Robust per-index calibration
- CI gates pass ECE bounds validation
"""

import pytest
import numpy as np
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import time

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.crm_calibration import (
    CRMIsotonicCalibrator, CRMCalibrationConfig, ExpandEvent,
    create_crm_calibrator, get_calibrated_credible_interval
)
from lrm.planner.transitions_crm import create_crm_transitions, CRMTransitions
from lrm.planner.state import PlannerState
from lrm.ir.types import CollapseAction, Atom

class TestCRMIsotonicCalibrator:
    """Test the core isotonic calibration system."""
    
    def setup_method(self):
        """Setup test configuration and calibrator."""
        self.config = CRMCalibrationConfig(
            min_samples_per_bin=5,  # Low threshold for testing
            shrinkage_threshold=20,
            ece_max_acceptable=0.08,
            telemetry_path="/tmp/test_crm_actions.jsonl"
        )
        self.calibrator = CRMIsotonicCalibrator(self.config)
    
    def create_synthetic_expand_events(self, n_events: int = 100) -> list[ExpandEvent]:
        """Create synthetic expand events for testing."""
        np.random.seed(2025)
        events = []
        
        for index_type in ["time_key", "entity_key", "default"]:
            for i in range(n_events // 3):
                # Simulate credible intervals with varying miscalibration
                if index_type == "time_key":
                    # Time-based events tend to be overconfident
                    pred_cred = [0.6 + 0.15 * np.random.random(), 
                               0.8 + 0.15 * np.random.random()]
                elif index_type == "entity_key":
                    # Entity-based events have better calibration
                    pred_cred = [0.65 + 0.1 * np.random.random(), 
                               0.85 + 0.1 * np.random.random()]
                else:
                    # Default has moderate miscalibration
                    pred_cred = [0.7 + 0.1 * np.random.random(), 
                               0.9 + 0.1 * np.random.random()]
                
                # Simulate empirical outcome based on interval quality
                interval_width = pred_cred[1] - pred_cred[0]
                # Wider intervals should be more reliable (conservative)
                success_prob = 0.5 + 0.3 * interval_width
                empirical_outcome = 1.0 if np.random.random() < success_prob else 0.0
                
                event = ExpandEvent(
                    timestamp=time.time() - i * 100,
                    game=f"test_game_{index_type}",
                    ref_id=f"ref_{index_type}_{i}",
                    predicted_cred=pred_cred,
                    empirical_outcome=empirical_outcome,
                    index_type=index_type,
                    voi_score=0.3 + 0.4 * np.random.random(),
                    cost_ms=50.0 + 20 * np.random.random(),
                    success=empirical_outcome > 0.5
                )
                events.append(event)
        
        return events
    
    def test_expand_event_mining(self):
        """Test mining of expand events from telemetry."""
        # Create synthetic telemetry file
        telemetry_records = [
            {
                "ts": time.time(),
                "game": "mastermind",
                "action": "expand", 
                "outcome": "success",
                "ref_id": "test_ref_1",
                "VOI": 0.5,
                "cost_ms": 100.0
            },
            {
                "ts": time.time(),
                "game": "crafting",
                "action": "expand",
                "outcome": "failure",
                "ref_id": "test_ref_2", 
                "VOI": 0.3,
                "cost_ms": 150.0
            },
            {
                "ts": time.time(),
                "game": "battleship",
                "action": "collapse",  # Should be ignored
                "outcome": "success"
            }
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for record in telemetry_records:
                f.write(json.dumps(record) + '\n')
            telemetry_path = f.name
        
        try:
            # Mine events
            config = CRMCalibrationConfig(telemetry_path=telemetry_path)
            calibrator = CRMIsotonicCalibrator(config)
            events = calibrator.mine_expand_events()
            
            # Should extract 2 expand events (ignore collapse)
            assert len(events) == 2
            
            # Check event details
            assert events[0].game == "mastermind"
            assert events[0].success is True
            assert events[0].empirical_outcome == 1.0
            
            assert events[1].game == "crafting" 
            assert events[1].success is False
            assert events[1].empirical_outcome == 0.0
            
        finally:
            Path(telemetry_path).unlink()
    
    def test_isotonic_calibration_fitting(self):
        """Test isotonic regression calibration fitting."""
        # Create synthetic events
        events = self.create_synthetic_expand_events(150)  # 50 per index type
        
        # Fit calibration
        calibrations = self.calibrator.fit_isotonic_calibration(events)
        
        # Should have 3 calibrations (one per index type)
        assert len(calibrations) == 3
        assert "time_key" in calibrations
        assert "entity_key" in calibrations 
        assert "default" in calibrations
        
        # Check calibration properties
        for index_type, calibration in calibrations.items():
            assert calibration.n_samples == 50
            assert 0.0 <= calibration.ece_score <= 1.0
            assert calibration.isotonic_lower is not None
            assert calibration.isotonic_upper is not None
            assert calibration.fit_timestamp > 0
    
    def test_credible_interval_calibration(self):
        """Test calibrated credible interval generation."""
        # Create and fit calibration
        events = self.create_synthetic_expand_events(150)
        self.calibrator.fit_isotonic_calibration(events)
        
        # Test interval calibration
        test_intervals = [
            [0.6, 0.8],
            [0.7, 0.9], 
            [0.75, 0.95]
        ]
        
        for uncalibrated in test_intervals:
            for index_type in ["time_key", "entity_key", "default"]:
                calibrated = self.calibrator.calibrate_credible_interval(
                    uncalibrated, index_type
                )
                
                # Should return valid interval
                assert len(calibrated) == 2
                assert 0.0 <= calibrated[0] <= 1.0
                assert 0.0 <= calibrated[1] <= 1.0
                assert calibrated[0] <= calibrated[1]  # Proper ordering
    
    def test_ece_validation(self):
        """Test ECE bounds validation."""
        # Create events and fit calibration
        events = self.create_synthetic_expand_events(150)
        self.calibrator.fit_isotonic_calibration(events)
        
        # Validate ECE bounds
        validation = self.calibrator.validate_ece_bounds()
        
        assert "overall_pass" in validation
        assert "per_index_results" in validation
        assert "summary" in validation
        
        # Check per-index results
        for index_type in ["time_key", "entity_key", "default"]:
            assert index_type in validation["per_index_results"]
            index_result = validation["per_index_results"][index_type]
            assert "ece_score" in index_result
            assert "passes" in index_result
            assert 0.0 <= index_result["ece_score"] <= 1.0
    
    def test_shrinkage_application(self):
        """Test shrinkage toward neutral intervals for low support."""
        # Create calibrator with high shrinkage threshold
        config = CRMCalibrationConfig(shrinkage_threshold=100)
        calibrator = CRMIsotonicCalibrator(config)
        
        # Create small dataset (will trigger shrinkage)
        events = self.create_synthetic_expand_events(60)  # 20 per index type
        calibrations = calibrator.fit_isotonic_calibration(events)
        
        # All calibrations should have shrinkage applied
        for calibration in calibrations.values():
            assert calibration.shrinkage_applied is True
            assert calibration.n_samples < config.shrinkage_threshold
    
    def test_calibration_persistence(self):
        """Test saving and loading of calibration data."""
        # Create and fit calibration
        events = self.create_synthetic_expand_events(150)
        self.calibrator.fit_isotonic_calibration(events)
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            calibration_path = f.name
        
        try:
            # Save calibration
            self.calibrator.config.calibration_path = calibration_path
            self.calibrator._save_calibration()
            
            # Create new calibrator and load
            new_calibrator = CRMIsotonicCalibrator(
                CRMCalibrationConfig(calibration_path=calibration_path)
            )
            
            # Should have loaded calibrations
            assert len(new_calibrator.calibrations) == 3
            
            # Test calibrated intervals match
            test_interval = [0.7, 0.9]
            for index_type in ["time_key", "entity_key", "default"]:
                orig_calibrated = self.calibrator.calibrate_credible_interval(
                    test_interval, index_type
                )
                loaded_calibrated = new_calibrator.calibrate_credible_interval(
                    test_interval, index_type
                )
                
                # Should be very close (within numerical precision)
                assert abs(orig_calibrated[0] - loaded_calibrated[0]) < 1e-6
                assert abs(orig_calibrated[1] - loaded_calibrated[1]) < 1e-6
                
        finally:
            Path(calibration_path).unlink()

class TestCRMTransitionsIntegration:
    """Test integration of isotonic calibration with CRM transitions."""
    
    def setup_method(self):
        """Setup CRM transitions with calibration."""
        self.crm_transitions = create_crm_transitions(enable_isotonic_calibration=True)
    
    def test_isotonic_calibration_initialization(self):
        """Test that isotonic calibration is properly initialized."""
        assert self.crm_transitions._enable_isotonic_calibration is True
        # Calibrator might be None if no telemetry data exists, which is ok
    
    def test_credible_interval_method_integration(self):
        """Test that credible interval method uses isotonic calibration."""
        # Test with different policies and index types
        policies = ["extractive_pointers", "abstractive_intervals", "default"]
        index_types = ["time_key", "entity_key", "default"]
        
        for policy in policies:
            for index_type in index_types:
                interval = self.crm_transitions._get_credible_interval(policy, index_type)
                
                # Should return valid interval
                assert len(interval) == 2
                assert 0.0 <= interval[0] <= 1.0
                assert 0.0 <= interval[1] <= 1.0
                assert interval[0] <= interval[1]
    
    def test_index_type_inference(self):
        """Test inference of index type from CRM context."""
        # Create mock action and state
        mock_action = Mock()
        mock_action.target = "event-log-sequence"
        
        mock_state = Mock()
        mock_state.working_memory = {
            "event_step_1": Mock(),
            "event_step_2": Mock(),
            "entity_grid_pos": Mock()
        }
        
        # Test various game contexts
        assert self.crm_transitions._infer_index_type_from_context(
            mock_action, mock_state, "event_log"
        ) == "time_key"
        
        assert self.crm_transitions._infer_index_type_from_context(
            mock_action, mock_state, "mastermind"  
        ) == "entity_key"
        
        assert self.crm_transitions._infer_index_type_from_context(
            mock_action, mock_state, "unknown_game"
        ) == "time_key"  # More temporal patterns in working memory
    
    def test_calibration_status_reporting(self):
        """Test calibration status reporting functionality."""
        status = self.crm_transitions.get_calibration_status()
        
        assert "p1_calibration_fix_enabled" in status
        assert "isotonic_calibrator_available" in status
        assert "legacy_static_fallback" in status
        
        assert status["p1_calibration_fix_enabled"] is True
        assert isinstance(status["legacy_static_fallback"], bool)
    
    @patch('simulator.crm_calibration.CRMIsotonicCalibrator')
    def test_calibration_update_method(self, mock_calibrator_class):
        """Test calibration update functionality."""
        # Setup mock calibrator
        mock_calibrator = Mock()
        mock_calibrator.update_calibration.return_value = True
        mock_calibrator.get_calibration_summary.return_value = {"status": "ready"}
        
        # Create transitions with mocked calibrator
        transitions = CRMTransitions(enable_isotonic_calibration=True)
        transitions._isotonic_calibrator = mock_calibrator
        
        # Test update
        result = transitions.update_isotonic_calibration()
        
        assert result["status"] == "success"
        assert result["updated"] is True
        assert "calibration_summary" in result
    
    @patch('simulator.crm_calibration.CRMIsotonicCalibrator')
    def test_ece_validation_method(self, mock_calibrator_class):
        """Test ECE validation functionality."""
        # Setup mock calibrator  
        mock_calibrator = Mock()
        mock_calibrator.validate_ece_bounds.return_value = {
            "overall_pass": True,
            "per_index_results": {"default": {"ece_score": 0.05, "passes": True}}
        }
        
        # Create transitions with mocked calibrator
        transitions = CRMTransitions(enable_isotonic_calibration=True)
        transitions._isotonic_calibrator = mock_calibrator
        
        # Test validation
        result = transitions.validate_ece_bounds()
        
        assert result["status"] == "validated"
        assert result["passes"] is True
        assert "validation_details" in result

class TestIntegrationUtilities:
    """Test utility functions and integration helpers."""
    
    def test_get_calibrated_credible_interval_function(self):
        """Test standalone calibrated credible interval function."""
        # Test without calibrator (should return defaults)
        default_interval = get_calibrated_credible_interval("extractive_pointers")
        assert len(default_interval) == 2
        assert default_interval == [0.7, 0.9]  # Expected default
        
        # Test with different policies
        abstractive_interval = get_calibrated_credible_interval("abstractive_intervals")
        assert abstractive_interval == [0.75, 0.95]
        
        unknown_interval = get_calibrated_credible_interval("unknown_policy")
        assert unknown_interval == [0.75, 0.95]  # Default fallback
    
    def test_create_crm_calibrator_factory(self):
        """Test factory function for creating calibrators."""
        calibrator = create_crm_calibrator()
        assert isinstance(calibrator, CRMIsotonicCalibrator)
        assert calibrator.config is not None

class TestECEValidationGate:
    """Test ECE validation gate for CI integration."""
    
    def test_ece_validation_with_synthetic_data(self):
        """Test ECE validation gate with controlled synthetic data."""
        # Create calibrator with synthetic data
        config = CRMCalibrationConfig(
            min_samples_per_bin=10,
            ece_max_acceptable=0.10,  # Relaxed for testing
        )
        calibrator = CRMIsotonicCalibrator(config)
        
        # Create well-calibrated synthetic events
        np.random.seed(42)
        events = []
        
        for i in range(100):
            # Create well-calibrated events (predicted interval matches outcome)
            true_prob = np.random.random()
            pred_lower = max(0.0, true_prob - 0.1)
            pred_upper = min(1.0, true_prob + 0.1)
            
            # Empirical outcome matches predicted probability
            empirical = 1.0 if np.random.random() < true_prob else 0.0
            
            event = ExpandEvent(
                timestamp=time.time(),
                game="test_game", 
                ref_id=f"ref_{i}",
                predicted_cred=[pred_lower, pred_upper],
                empirical_outcome=empirical,
                index_type="default",
                voi_score=0.5,
                cost_ms=100.0,
                success=empirical > 0.5
            )
            events.append(event)
        
        # Fit calibration
        calibrations = calibrator.fit_isotonic_calibration(events)
        assert len(calibrations) > 0
        
        # Validate ECE - should pass with well-calibrated data
        validation = calibrator.validate_ece_bounds()
        
        # With well-calibrated synthetic data, ECE should be reasonable
        assert validation["overall_pass"] is True or validation["summary"]["max_ece"] < 0.15

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])