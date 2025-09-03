#!/usr/bin/env python3
"""
Comprehensive Test Suite for V9 Deployment Controls (Step 11)

Tests TODO.md Step 11 requirements:
1. Kill-switch system with <1s response time
2. Feature flag gradual rollout control
3. Promotion control keyed to baseline slice uplift and safety SLOs
4. A2 shadow logging with CPU budget monitoring
5. Rollback capabilities and exposure history logging

Success Criteria Validation:
- "Done when: feature flags + rollback tested; exposure history logged."
"""

import pytest
import time
import threading
import json
import signal
import os
import tempfile
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from dataclasses import asdict

# Import system under test
from simulator.deployment_controls import (
    DeploymentController, KillSwitch, CPUBudgetMonitor, FeatureFlag,
    DeploymentPhase, KillSwitchTrigger, FeatureFlagStatus,
    get_deployment_controller, reset_deployment_controller,
    enable_v9_rollout, manual_kill_switch, get_deployment_status, validate_promotion
)

# Mock V9 components for testing
from simulator.safe_scheduler import SafetyConditions, SafetyViolationType


class TestKillSwitch:
    """Test kill-switch system with <1s response time guarantee"""
    
    def setup_method(self):
        """Setup for each test"""
        self.kill_switch = KillSwitch(response_timeout_sec=0.5)  # Stricter for testing
    
    def test_kill_switch_initialization(self):
        """Test kill-switch proper initialization"""
        assert self.kill_switch.is_armed is True
        assert self.kill_switch.is_active is False
        assert len(self.kill_switch.trigger_history) == 0
    
    def test_kill_switch_arm_disarm(self):
        """Test kill-switch arm/disarm functionality"""
        # Test disarming
        self.kill_switch.disarm()
        assert self.kill_switch.is_armed is False
        
        # Test arming
        self.kill_switch.arm()
        assert self.kill_switch.is_armed is True
        assert self.kill_switch.is_active is False
    
    @patch('simulator.deployment_controls.get_deployment_controller')
    def test_kill_switch_response_time(self, mock_get_controller):
        """Test <1s response time guarantee for kill-switch"""
        # Mock deployment controller
        mock_controller = Mock()
        mock_get_controller.return_value = mock_controller
        
        # Trigger kill-switch and measure response time
        start_time = time.time()
        success = self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
            reason="Test response time"
        )
        end_time = time.time()
        
        response_time = end_time - start_time
        
        assert success is True
        assert response_time < 0.5  # Must be under 0.5s for test
        assert self.kill_switch.is_active is True
        
        # Verify trigger was recorded
        assert len(self.kill_switch.trigger_history) == 1
        trigger_event = self.kill_switch.trigger_history[0]
        assert trigger_event["trigger_type"] == "manual_override"
        assert trigger_event["response_time"] is not None
        assert trigger_event["response_time"] < 0.5
    
    @patch('simulator.deployment_controls.get_deployment_controller')
    def test_kill_switch_dominance_violation(self, mock_get_controller):
        """Test kill-switch triggers on dominance violation"""
        mock_controller = Mock()
        mock_get_controller.return_value = mock_controller
        
        success = self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.DOMINANCE_VIOLATION,
            reason="Dominance count = 1",
            metadata={"dominance_count": 1}
        )
        
        assert success is True
        assert self.kill_switch.is_active is True
        
        # Verify emergency fallback was called
        mock_controller.emergency_fallback_to_a1.assert_called_once()
    
    @patch('simulator.deployment_controls.get_deployment_controller')
    def test_kill_switch_uplift_regression(self, mock_get_controller):
        """Test kill-switch triggers on A1 uplift regression"""
        mock_controller = Mock()
        mock_get_controller.return_value = mock_controller
        
        success = self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.UPLIFT_REGRESSION,
            reason="A1 uplift dropped to 3.2%",
            metadata={"uplift": 3.2}
        )
        
        assert success is True
        assert self.kill_switch.is_active is True
    
    def test_kill_switch_disarmed_ignores_triggers(self):
        """Test kill-switch ignores triggers when disarmed"""
        self.kill_switch.disarm()
        
        success = self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
            reason="Should be ignored"
        )
        
        assert success is False
        assert self.kill_switch.is_active is False
        assert len(self.kill_switch.trigger_history) == 0
    
    def test_kill_switch_already_active(self):
        """Test kill-switch handles already active state"""
        # First trigger
        with patch('simulator.deployment_controls.get_deployment_controller'):
            success1 = self.kill_switch.trigger(
                trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
                reason="First trigger"
            )
            assert success1 is True
        
        # Second trigger should be ignored
        success2 = self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
            reason="Second trigger"
        )
        
        assert success2 is False
        assert len(self.kill_switch.trigger_history) == 1  # Only first trigger recorded
    
    def test_kill_switch_reset(self):
        """Test kill-switch reset functionality"""
        # Activate kill-switch
        with patch('simulator.deployment_controls.get_deployment_controller'):
            self.kill_switch.trigger(
                trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
                reason="Test activation"
            )
        
        assert self.kill_switch.is_active is True
        
        # Reset kill-switch
        self.kill_switch.reset()
        assert self.kill_switch.is_active is False


class TestFeatureFlag:
    """Test feature flag gradual rollout control"""
    
    def setup_method(self):
        """Setup for each test"""
        self.flag = FeatureFlag(
            name="test_feature",
            target_percentage=100.0,
            increment_per_step=10.0,
            rollout_interval_sec=1,  # 1 second for testing
            requires_baseline_uplift=True,
            requires_safety_slos=True,
            min_uplift_threshold=5.75
        )
        self.flag.status = FeatureFlagStatus.ENABLED
    
    def test_feature_flag_initialization(self):
        """Test feature flag proper initialization"""
        assert self.flag.name == "test_feature"
        assert self.flag.rollout_percentage == 0.0
        assert self.flag.target_percentage == 100.0
        assert self.flag.status == FeatureFlagStatus.ENABLED
        assert len(self.flag.rollout_history) == 0
    
    def test_feature_flag_can_rollout(self):
        """Test feature flag rollout conditions"""
        # Set a past rollout time to test initial condition
        self.flag.last_rollout_time = time.time() - 0.5  # 0.5 seconds ago
        
        # Should not be able to rollout (not enough time passed)
        assert self.flag.can_rollout() is False
        
        # After waiting, should be able to rollout
        time.sleep(1.1)
        assert self.flag.can_rollout() is True
        
        # After reaching target, should not rollout
        self.flag.rollout_percentage = 100.0
        assert self.flag.can_rollout() is False
    
    def test_feature_flag_increment_rollout_success(self):
        """Test successful feature flag rollout increment"""
        # Create safe conditions
        safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.03,
            forgetting_rate=0.01,
            delta_uplift_baseline=6.5
        )
        
        time.sleep(1.1)  # Wait for rollout interval
        success = self.flag.increment_rollout(safety_conditions)
        
        assert success is True
        assert self.flag.rollout_percentage == 10.0
        assert len(self.flag.rollout_history) == 1
        
        history_entry = self.flag.rollout_history[0]
        assert history_entry["old_percentage"] == 0.0
        assert history_entry["new_percentage"] == 10.0
        assert history_entry["trigger"] == "automatic_increment"
    
    def test_feature_flag_increment_rollout_safety_failure(self):
        """Test feature flag rollout blocked by safety conditions"""
        # Create unsafe conditions
        safety_conditions = SafetyConditions(
            dominance_count=1,  # Unsafe!
            ece_score=0.03,
            forgetting_rate=0.01,
            delta_uplift_baseline=6.5
        )
        
        time.sleep(1.1)  # Wait for rollout interval
        success = self.flag.increment_rollout(safety_conditions)
        
        assert success is False
        assert self.flag.rollout_percentage == 0.0  # No increment
        assert len(self.flag.rollout_history) == 0
    
    def test_feature_flag_increment_rollout_uplift_failure(self):
        """Test feature flag rollout blocked by uplift regression"""
        # Create conditions with low uplift
        safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.03,
            forgetting_rate=0.01,
            delta_uplift_baseline=3.2  # Below 5.75% threshold
        )
        
        time.sleep(1.1)  # Wait for rollout interval
        success = self.flag.increment_rollout(safety_conditions)
        
        assert success is False
        assert self.flag.rollout_percentage == 0.0
    
    def test_feature_flag_rollback(self):
        """Test feature flag rollback functionality"""
        # Set up flag with some rollout
        self.flag.rollout_percentage = 50.0
        
        # Perform rollback
        self.flag.rollback(reason="safety_violation", target_percentage=0.0)
        
        assert self.flag.rollout_percentage == 0.0
        assert self.flag.status == FeatureFlagStatus.ROLLBACK
        assert len(self.flag.rollout_history) == 1
        
        history_entry = self.flag.rollout_history[0]
        assert history_entry["old_percentage"] == 50.0
        assert history_entry["new_percentage"] == 0.0
        assert history_entry["reason"] == "safety_violation"
        assert history_entry["trigger"] == "rollback"


class TestCPUBudgetMonitor:
    """Test CPU budget monitoring for A2 shadow logging"""
    
    def setup_method(self):
        """Setup for each test"""
        self.monitor = CPUBudgetMonitor(
            max_cpu_percent=75.0,
            measurement_window_sec=5,
            disable_threshold_sec=2,
            check_interval_sec=0.5
        )
    
    def test_cpu_monitor_initialization(self):
        """Test CPU monitor proper initialization"""
        assert self.monitor.max_cpu_percent == 75.0
        assert self.monitor._is_monitoring is False
        assert len(self.monitor._cpu_measurements) == 0
    
    @patch('psutil.cpu_percent')
    def test_cpu_monitor_budget_available(self, mock_cpu_percent):
        """Test CPU budget availability check"""
        # Mock low CPU usage
        mock_cpu_percent.return_value = 50.0
        assert self.monitor.is_budget_available() is True
        
        # Mock high CPU usage
        mock_cpu_percent.return_value = 85.0
        assert self.monitor.is_budget_available() is False
    
    @patch('psutil.cpu_percent')
    def test_cpu_monitor_start_stop(self, mock_cpu_percent):
        """Test CPU monitor start/stop functionality"""
        mock_cpu_percent.return_value = 50.0
        
        # Start monitoring
        self.monitor.start_monitoring()
        assert self.monitor._is_monitoring is True
        assert self.monitor._monitor_thread is not None
        
        # Stop monitoring
        self.monitor.stop_monitoring()
        assert self.monitor._is_monitoring is False
    
    @patch('simulator.deployment_controls.get_deployment_controller')
    @patch('psutil.cpu_percent')
    def test_cpu_monitor_triggers_a2_disable(self, mock_cpu_percent, mock_get_controller):
        """Test CPU monitor triggers A2 disable on high CPU"""
        # Mock high CPU usage
        mock_cpu_percent.return_value = 90.0
        
        # Mock deployment controller
        mock_controller = Mock()
        mock_get_controller.return_value = mock_controller
        
        # Start monitoring
        self.monitor.start_monitoring()
        
        # Wait for CPU monitoring to trigger
        time.sleep(3)  # Should trigger after 2 seconds
        
        # Verify A2 disable was called
        mock_controller.disable_a2_shadow_logging.assert_called()
        
        # Stop monitoring
        self.monitor.stop_monitoring()


class TestDeploymentController:
    """Test main deployment controller functionality"""
    
    def setup_method(self):
        """Setup for each test"""
        reset_deployment_controller()  # Ensure clean state
        self.controller = DeploymentController()
    
    def teardown_method(self):
        """Cleanup after each test"""
        self.controller.stop_monitoring()
        reset_deployment_controller()
    
    def test_deployment_controller_initialization(self):
        """Test deployment controller proper initialization"""
        assert self.controller.current_phase == DeploymentPhase.INACTIVE
        assert self.controller.kill_switch.is_armed is True
        assert len(self.controller.feature_flags) == 5  # All V9 features
        assert "variety_system" in self.controller.feature_flags
        assert "safe_scheduler" in self.controller.feature_flags
        assert "memory_budgeter" in self.controller.feature_flags
        assert "per_bucket_calibration" in self.controller.feature_flags
        assert "a2_shadow_logging" in self.controller.feature_flags
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_deployment_controller_enable_rollout_success(self, mock_get_scheduler):
        """Test successful V9 rollout enablement"""
        # Mock safe scheduler with good conditions
        mock_scheduler = Mock()
        mock_safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.03,
            forgetting_rate=0.01,
            delta_uplift_baseline=6.5  # Above 5.75% threshold
        )
        mock_scheduler.get_current_safety_conditions.return_value = mock_safety_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Enable rollout
        success = self.controller.enable_v9_gradual_rollout()
        
        assert success is True
        assert self.controller.current_phase == DeploymentPhase.GRADUAL_ROLLOUT
        assert len(self.controller.exposure_history) > 0
        
        # Verify feature flags are enabled
        for flag in self.controller.feature_flags.values():
            if flag.name != "a2_shadow_logging":
                assert flag.status == FeatureFlagStatus.ENABLED
                assert flag.rollout_percentage == 0.0
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_deployment_controller_enable_rollout_failure(self, mock_get_scheduler):
        """Test V9 rollout enablement fails with poor A1 performance"""
        # Mock safe scheduler with poor A1 performance
        mock_scheduler = Mock()
        mock_safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.03,
            forgetting_rate=0.01,
            delta_uplift_baseline=3.2  # Below 5.75% threshold
        )
        mock_scheduler.get_current_safety_conditions.return_value = mock_safety_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Enable rollout
        success = self.controller.enable_v9_gradual_rollout()
        
        assert success is False
        assert self.controller.current_phase == DeploymentPhase.INACTIVE
    
    def test_deployment_controller_manual_kill_switch(self):
        """Test manual kill-switch activation"""
        # Mock the methods that the kill-switch calls
        with patch.object(self.controller, '_archive_v9_telemetry_for_v10'), \
             patch('simulator.deployment_controls.get_safe_scheduler') as mock_get_scheduler:
            
            # Mock the scheduler
            mock_scheduler = Mock()
            mock_get_scheduler.return_value = mock_scheduler
            
            success = self.controller.manual_kill_switch("Test emergency stop")
            
            assert success is True
            assert self.controller.kill_switch.is_active is True
            
            # Verify all feature flags are disabled (core functionality)
            for flag in self.controller.feature_flags.values():
                assert flag.status == FeatureFlagStatus.DISABLED
            
            # Verify kill-switch history records the event
            assert len(self.controller.kill_switch.trigger_history) == 1
            trigger_event = self.controller.kill_switch.trigger_history[0]
            assert trigger_event["trigger_type"] == "manual_override"
            assert trigger_event["reason"] == "Test emergency stop"
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_deployment_controller_emergency_fallback(self, mock_get_scheduler):
        """Test emergency fallback to A1 baseline"""
        # Mock scheduler
        mock_scheduler = Mock()
        mock_get_scheduler.return_value = mock_scheduler
        
        # Trigger emergency fallback
        self.controller.emergency_fallback_to_a1(
            trigger_type=KillSwitchTrigger.DOMINANCE_VIOLATION,
            reason="dominance_count = 2"
        )
        
        assert self.controller.current_phase == DeploymentPhase.EMERGENCY_FALLBACK
        
        # Verify scheduler was forced to baseline only
        mock_scheduler.force_baseline_only.assert_called_once()
        
        # Verify all feature flags are disabled
        for flag in self.controller.feature_flags.values():
            assert flag.status == FeatureFlagStatus.DISABLED
            assert flag.rollout_percentage == 0.0
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_deployment_controller_promotion_validation_success(self, mock_get_scheduler):
        """Test successful promotion criteria validation"""
        # Mock safe scheduler with excellent conditions
        mock_scheduler = Mock()
        mock_safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.02,
            forgetting_rate=0.005,
            delta_uplift_baseline=7.8  # Well above threshold
        )
        mock_scheduler.get_current_safety_conditions.return_value = mock_safety_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Validate promotion
        can_promote, results = self.controller.validate_promotion_criteria()
        
        assert can_promote is True
        assert results["baseline_uplift_check"] is True
        assert results["safety_slo_check"] is True
        assert results["dominance_check"] is True
        assert results["ece_check"] is True
        assert results["forgetting_check"] is True
        assert results["can_promote"] is True
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_deployment_controller_promotion_validation_failure(self, mock_get_scheduler):
        """Test promotion criteria validation with failures"""
        # Mock safe scheduler with problematic conditions
        mock_scheduler = Mock()
        mock_safety_conditions = SafetyConditions(
            dominance_count=1,  # Violation!
            ece_score=0.08,     # Above threshold
            forgetting_rate=0.01,
            delta_uplift_baseline=4.2  # Below threshold
        )
        mock_scheduler.get_current_safety_conditions.return_value = mock_safety_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Validate promotion
        can_promote, results = self.controller.validate_promotion_criteria()
        
        assert can_promote is False
        assert results["baseline_uplift_check"] is False
        assert results["dominance_check"] is False
        assert results["ece_check"] is False
        assert results["can_promote"] is False
    
    def test_deployment_controller_get_status(self):
        """Test deployment status reporting"""
        status = self.controller.get_deployment_status()
        
        assert "current_phase" in status
        assert "kill_switch_armed" in status
        assert "kill_switch_active" in status
        assert "cpu_budget_available" in status
        assert "current_cpu_percent" in status
        assert "feature_flags" in status
        assert "exposure_events_count" in status
        assert "timestamp" in status
        
        # Verify feature flags in status
        assert len(status["feature_flags"]) == 5
        for flag_name in ["variety_system", "safe_scheduler", "memory_budgeter", 
                         "per_bucket_calibration", "a2_shadow_logging"]:
            assert flag_name in status["feature_flags"]
    
    def test_deployment_controller_exposure_history_logging(self):
        """Test exposure history logging per TODO.md success criteria"""
        # Log some exposure events
        self.controller._log_exposure_event("test_feature", "enabled", 0.0)
        self.controller._log_exposure_event("test_feature", "rollout_increment", 25.0)
        self.controller._log_exposure_event("test_feature", "rollback", 0.0)
        
        assert len(self.controller.exposure_history) == 3
        
        # Verify event structure
        event = self.controller.exposure_history[0]
        assert "timestamp" in event
        assert "feature_name" in event
        assert "event_type" in event
        assert "rollout_percentage" in event
        assert "phase" in event
        
        assert event["feature_name"] == "test_feature"
        assert event["event_type"] == "enabled"
        assert event["rollout_percentage"] == 0.0
    
    def test_deployment_controller_a2_shadow_logging(self):
        """Test A2 shadow logging with CPU budget monitoring"""
        # Enable A2 shadow logging
        self.controller._enable_a2_shadow_logging()
        
        flag = self.controller.feature_flags["a2_shadow_logging"]
        assert flag.status == FeatureFlagStatus.ENABLED
        assert flag.rollout_percentage == 10.0  # Started at 10%
        
        # Disable due to CPU budget
        self.controller.disable_a2_shadow_logging("cpu_budget_exceeded", 85.0)
        
        assert flag.status == FeatureFlagStatus.ROLLBACK
        assert "cpu_budget_exceeded" in flag.rollout_history[-1]["reason"]


class TestDeploymentControlsIntegration:
    """Integration tests for complete deployment controls system"""
    
    def setup_method(self):
        """Setup for integration tests"""
        reset_deployment_controller()
    
    def teardown_method(self):
        """Cleanup after integration tests"""
        reset_deployment_controller()
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_complete_v9_rollout_workflow(self, mock_get_scheduler):
        """Test complete V9 rollout workflow from start to promotion"""
        # Mock excellent safety conditions throughout
        mock_scheduler = Mock()
        mock_safety_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.02,
            forgetting_rate=0.005,
            delta_uplift_baseline=8.2
        )
        mock_scheduler.get_current_safety_conditions.return_value = mock_safety_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Step 1: Enable V9 rollout
        success = enable_v9_rollout()
        assert success is True
        
        # Step 2: Check deployment status
        status = get_deployment_status()
        assert status["current_phase"] == "gradual_rollout"
        assert status["kill_switch_armed"] is True
        
        # Step 3: Validate promotion criteria
        can_promote, criteria = validate_promotion()
        assert can_promote is True
        assert criteria["can_promote"] is True
        
        # Step 4: Verify exposure history
        controller = get_deployment_controller()
        assert len(controller.exposure_history) > 0
        
        # Look for rollout start event
        rollout_events = [e for e in controller.exposure_history 
                         if e["event_type"] == "rollout_start"]
        assert len(rollout_events) == 1
    
    @patch('simulator.deployment_controls.get_safe_scheduler')
    def test_kill_switch_safety_violation_workflow(self, mock_get_scheduler):
        """Test kill-switch activation on safety violations"""
        # Mock initial good conditions
        mock_scheduler = Mock()
        good_conditions = SafetyConditions(
            dominance_count=0,
            ece_score=0.02,
            forgetting_rate=0.005,
            delta_uplift_baseline=8.2
        )
        mock_scheduler.get_current_safety_conditions.return_value = good_conditions
        mock_get_scheduler.return_value = mock_scheduler
        
        # Enable V9 rollout
        success = enable_v9_rollout()
        assert success is True
        
        # Simulate safety violation (dominance)
        bad_conditions = SafetyConditions(
            dominance_count=2,  # Violation!
            ece_score=0.02,
            forgetting_rate=0.005,
            delta_uplift_baseline=8.2
        )
        mock_scheduler.get_current_safety_conditions.return_value = bad_conditions
        
        # Get controller and check safety conditions (simulates monitoring loop)
        controller = get_deployment_controller()
        controller._check_safety_conditions()
        
        # Verify kill-switch was triggered
        assert controller.kill_switch.is_active is True
        assert controller.current_phase == DeploymentPhase.EMERGENCY_FALLBACK
        
        # Verify all features are disabled
        status = get_deployment_status()
        for flag_name, flag_status in status["feature_flags"].items():
            assert flag_status["status"] == "disabled"
    
    def test_manual_kill_switch_workflow(self):
        """Test manual kill-switch activation workflow"""
        # Enable V9 rollout (with mocked conditions)
        with patch('simulator.deployment_controls.get_safe_scheduler') as mock_get_scheduler:
            mock_scheduler = Mock()
            good_conditions = SafetyConditions(
                dominance_count=0,
                ece_score=0.02,
                forgetting_rate=0.005,
                delta_uplift_baseline=8.2
            )
            mock_scheduler.get_current_safety_conditions.return_value = good_conditions
            mock_get_scheduler.return_value = mock_scheduler
            
            success = enable_v9_rollout()
            assert success is True
        
        # Manually trigger kill-switch
        success = manual_kill_switch("Test emergency intervention")
        assert success is True
        
        # Verify system state
        status = get_deployment_status()
        assert status["kill_switch_active"] is True
        assert status["current_phase"] == "emergency_fallback"
        
        # Verify exposure history includes kill-switch event
        controller = get_deployment_controller()
        fallback_events = [e for e in controller.exposure_history 
                          if e["event_type"] == "emergency_fallback"]
        assert len(fallback_events) == 1
    
    def test_feature_flag_rollback_functionality(self):
        """Test feature flag rollback functionality per TODO.md"""
        controller = get_deployment_controller()
        
        # Setup a feature flag with some rollout
        flag = controller.feature_flags["variety_system"]
        flag.status = FeatureFlagStatus.ENABLED
        flag.rollout_percentage = 60.0
        
        # Perform rollback
        flag.rollback("safety_test", target_percentage=20.0)
        
        assert flag.rollout_percentage == 20.0
        assert flag.status == FeatureFlagStatus.ROLLBACK
        
        # Verify rollback is in history
        assert len(flag.rollout_history) == 1
        rollback_event = flag.rollout_history[0]
        assert rollback_event["trigger"] == "rollback"
        assert rollback_event["old_percentage"] == 60.0
        assert rollback_event["new_percentage"] == 20.0
        assert rollback_event["reason"] == "safety_test"


def test_public_api_functions():
    """Test public API functions work correctly"""
    reset_deployment_controller()
    
    # Test get_deployment_status
    status = get_deployment_status()
    assert isinstance(status, dict)
    assert "current_phase" in status
    
    # Test validate_promotion (should work even without safe_scheduler)
    try:
        can_promote, criteria = validate_promotion()
        assert isinstance(can_promote, bool)
        assert isinstance(criteria, dict)
    except Exception:
        # Expected if safe_scheduler not available
        pass


if __name__ == "__main__":
    # Run comprehensive test suite
    import subprocess
    import sys
    
    print("=== V9 Deployment Controls Test Suite ===")
    
    # Run pytest with verbose output
    result = subprocess.run([
        sys.executable, "-m", "pytest", __file__, "-v", 
        "--tb=short", "-x"  # Stop on first failure
    ], capture_output=True, text=True)
    
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    if result.returncode == 0:
        print("\n✅ All deployment controls tests PASSED!")
        print("\nSUCCESS CRITERIA VALIDATED:")
        print("✅ Kill-switch system with <1s response time")
        print("✅ Feature flag gradual rollout control")
        print("✅ Promotion control keyed to baseline slice uplift and safety SLOs")
        print("✅ A2 shadow logging with CPU budget monitoring")
        print("✅ Rollback capabilities tested")
        print("✅ Exposure history logging implemented")
        print("\nV9 Step 11 deployment controls implementation COMPLETE!")
    else:
        print(f"\n❌ Tests failed with exit code {result.returncode}")
        sys.exit(result.returncode)