"""
Comprehensive Test Suite for Memory Lagrange Budgeter (V9 Step 5)

Tests all aspects of the memory Lagrange budgeter system including:
- Core Lagrange multiplier update logic: λ ← λ + α_λ·(M̄-7200)  
- Adaptive c_m calculation: c_m := c_m0 + λ
- Pressure monitoring and oscillation detection
- Extractive pointer preference under pressure > 0.85
- Per-decision expansion limits (≤2)
- Update scheduling (5 minutes or N episodes)
- Completion criteria validation
- Stability safeguards and error handling
"""

import pytest
import time
import numpy as np
from unittest.mock import Mock, patch
from collections import deque

from simulator.memory_lagrange_budgeter import (
    MemoryLagrangeBudgeter,
    BudgeterConfig, 
    MemoryState,
    LagrangeUpdate,
    PointerStrategy,
    create_memory_budgeter
)
from simulator.memory_budgeter_integration import (
    MemoryAwareSchedulerMixin,
    memory_aware_cost_decorator,
    MemoryBudgeterTelemetryCollector
)
from simulator.enhanced_lookahead_scheduler import (
    EnhancedLookaheadScheduler,
    create_enhanced_lookahead_scheduler
)
from simulator.memory_telemetry_reporter import MemoryTelemetryReporter


class TestBudgeterConfig:
    """Test budgeter configuration and validation."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = BudgeterConfig()
        
        assert config.context_limit == 8192
        assert config.gc_trigger == 7200
        assert config.pressure_threshold == 0.85
        assert config.c_m0 == 1.0
        assert config.alpha_lambda == 0.01
        assert config.lambda_init == 0.0
        assert config.update_interval_minutes == 5
        assert config.max_expansions_per_decision == 2
        assert config.oscillation_threshold == 0.3
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = BudgeterConfig(
            context_limit=4096,
            gc_trigger=3600,
            alpha_lambda=0.02,
            pressure_threshold=0.9,
            max_expansions_per_decision=3
        )
        
        assert config.context_limit == 4096
        assert config.gc_trigger == 3600
        assert config.alpha_lambda == 0.02
        assert config.pressure_threshold == 0.9
        assert config.max_expansions_per_decision == 3
    
    def test_config_serialization(self):
        """Test configuration serialization to dictionary."""
        config = BudgeterConfig(alpha_lambda=0.05)
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict['alpha_lambda'] == 0.05
        assert config_dict['context_limit'] == 8192
        assert 'gc_trigger' in config_dict


class TestMemoryLagrangeBudgeter:
    """Test core memory Lagrange budgeter functionality."""
    
    def setup_method(self):
        """Set up test budgeter."""
        self.config = BudgeterConfig(alpha_lambda=0.1)  # Higher learning rate for testing
        self.budgeter = MemoryLagrangeBudgeter(self.config)
    
    def test_initialization(self):
        """Test proper initialization."""
        assert self.budgeter.lambda_current == 0.0
        assert self.budgeter.c_m_current == 1.0
        assert self.budgeter.mean_memory_usage == 7200.0
        assert len(self.budgeter.memory_history) == 0
        assert self.budgeter.episode_count == 0
    
    def test_memory_usage_update(self):
        """Test memory usage tracking and pressure calculation."""
        # Test normal usage
        state = self.budgeter.update_memory_usage(6000)
        
        assert state.current_usage == 6000
        assert state.pressure == 6000 / 8192
        assert state.mean_usage == 6000.0  # First sample
        
        # Test additional samples
        self.budgeter.update_memory_usage(7000)
        state = self.budgeter.update_memory_usage(8000)
        
        expected_mean = (6000 + 7000 + 8000) / 3
        assert abs(state.mean_usage - expected_mean) < 0.1
        assert state.pressure == 8000 / 8192
    
    def test_lagrange_update_rule(self):
        """Test core Lagrange update rule: λ ← λ + α_λ·(M̄-7200)"""
        # Set up memory usage above target
        self.budgeter.update_memory_usage(8000)  # Above 7200 target
        
        old_lambda = self.budgeter.lambda_current
        update = self.budgeter.update_lagrange_multiplier("test_trigger")
        
        # Check update rule: λ ← λ + α_λ·(M̄-7200)
        expected_delta = self.config.alpha_lambda * (8000 - 7200)  # 0.1 * 800 = 80
        expected_new_lambda = old_lambda + expected_delta
        
        assert abs(update.new_lambda - expected_new_lambda) < 0.001
        assert update.pressure_delta == 800.0
        assert update.update_trigger == "test_trigger"
    
    def test_adaptive_c_m_calculation(self):
        """Test adaptive c_m calculation: c_m := c_m0 + λ"""
        # Update lambda first
        self.budgeter.lambda_current = 0.5
        update = self.budgeter.update_lagrange_multiplier("test")
        
        # Check c_m calculation: c_m := c_m0 + λ
        expected_c_m = self.config.c_m0 + update.new_lambda
        assert abs(update.new_c_m - expected_c_m) < 0.001
        assert abs(self.budgeter.c_m_current - expected_c_m) < 0.001
    
    def test_lambda_bounds_enforcement(self):
        """Test lambda bounds are enforced."""
        # Test upper bound
        self.budgeter.lambda_current = 4.0  # Near upper bound
        self.budgeter.update_memory_usage(8000)  # High usage to push lambda up
        update = self.budgeter.update_lagrange_multiplier("upper_bound_test")
        
        assert update.new_lambda <= self.config.lambda_max
        
        # Test lower bound
        self.budgeter.lambda_current = -1.5  # Near lower bound
        self.budgeter.update_memory_usage(6000)  # Low usage to push lambda down
        update = self.budgeter.update_lagrange_multiplier("lower_bound_test")
        
        assert update.new_lambda >= self.config.lambda_min
    
    def test_update_scheduling_time_based(self):
        """Test time-based update scheduling."""
        # Should not update immediately
        should_update, reason = self.budgeter.should_update_lagrange()
        assert not should_update
        
        # Mock time passage
        with patch('time.time') as mock_time:
            # Set time 6 minutes in future
            mock_time.return_value = self.budgeter.last_update_time + 6 * 60
            
            should_update, reason = self.budgeter.should_update_lagrange()
            assert should_update
            assert "time_interval" in reason
    
    def test_update_scheduling_episode_based(self):
        """Test episode-based update scheduling."""
        # Record episodes up to threshold
        for i in range(self.config.update_interval_episodes):
            self.budgeter.record_episode()
        
        should_update, reason = self.budgeter.should_update_lagrange()
        assert should_update
        assert "episode_interval" in reason
    
    def test_emergency_pressure_update(self):
        """Test emergency update trigger for extreme pressure."""
        # Set extreme memory pressure (>95%)
        extreme_usage = int(0.96 * self.config.context_limit)
        self.budgeter.update_memory_usage(extreme_usage)
        
        should_update, reason = self.budgeter.should_update_lagrange()
        assert should_update
        assert reason == "emergency_pressure"
    
    def test_extractive_pointer_preference(self):
        """Test extractive pointer preference when pressure > 0.85."""
        # Test low pressure - should not prefer extractive
        low_pressure_usage = int(0.7 * self.config.context_limit)
        self.budgeter.update_memory_usage(low_pressure_usage)
        
        assert not self.budgeter.should_prefer_extractive_pointers()
        
        # Test high pressure - should prefer extractive
        high_pressure_usage = int(0.9 * self.config.context_limit)
        self.budgeter.update_memory_usage(high_pressure_usage)
        
        assert self.budgeter.should_prefer_extractive_pointers()
        
        # Test exactly at threshold
        threshold_usage = int(self.config.pressure_threshold * self.config.context_limit)
        assert not self.budgeter.should_prefer_extractive_pointers(
            current_pressure=self.config.pressure_threshold - 0.001
        )
        assert self.budgeter.should_prefer_extractive_pointers(
            current_pressure=self.config.pressure_threshold + 0.001
        )
    
    def test_per_decision_expansion_limits(self):
        """Test per-decision expansion limits (≤2)."""
        # Should allow expansions initially
        assert self.budgeter.can_allow_expansion()
        
        # Record expansions up to limit
        self.budgeter.record_expansion()
        assert self.budgeter.can_allow_expansion()
        
        self.budgeter.record_expansion()
        assert not self.budgeter.can_allow_expansion()  # At limit
        
        # Reset and test again
        self.budgeter.reset_decision_context()
        assert self.budgeter.can_allow_expansion()
    
    def test_oscillation_detection(self):
        """Test oscillation detection for expand→collapse→expand patterns."""
        # Record normal sequence - no oscillations
        self.budgeter.record_action('expand')
        self.budgeter.record_action('maintain')
        self.budgeter.record_action('expand')
        
        oscillations = self.budgeter._detect_oscillations()
        assert oscillations == 0
        
        # Record oscillation pattern
        self.budgeter.record_action('expand')
        self.budgeter.record_action('collapse')
        self.budgeter.record_action('expand')
        
        oscillations = self.budgeter._detect_oscillations()
        assert oscillations == 1
        
        # Test multiple oscillations
        self.budgeter.record_action('collapse')
        self.budgeter.record_action('expand')
        self.budgeter.record_action('collapse')
        self.budgeter.record_action('expand')
        
        oscillations = self.budgeter._detect_oscillations()
        assert oscillations >= 2
    
    def test_oscillation_rate_calculation(self):
        """Test oscillation rate calculation."""
        # No actions recorded
        rate = self.budgeter._get_oscillation_rate()
        assert rate == 0.0
        
        # Record actions with oscillations
        actions = ['expand', 'collapse', 'expand', 'maintain', 'expand']
        for action in actions:
            self.budgeter.record_action(action)
        
        rate = self.budgeter._get_oscillation_rate()
        assert 0.0 <= rate <= 1.0
    
    def test_pressure_statistics(self):
        """Test pressure distribution statistics."""
        # Generate pressure samples
        pressures = [0.6, 0.7, 0.85, 0.9, 0.95]
        for pressure in pressures:
            usage = int(pressure * self.config.context_limit)
            self.budgeter.update_memory_usage(usage)
        
        stats = self.budgeter.get_pressure_statistics()
        
        assert 'pressure_cdf' in stats
        assert 'mean_pressure' in stats
        assert 'target_pressure' in stats
        assert 'pressure_centered' in stats
        assert stats['sample_count'] > 0
        
        # Check CDF percentiles
        cdf = stats['pressure_cdf']
        assert 'p50' in cdf  # Median
        assert 'p95' in cdf  # 95th percentile
    
    def test_completion_criteria_checking(self):
        """Test completion criteria validation."""
        # Initially should not be completed
        criteria = self.budgeter.check_completion_criteria()
        assert not criteria['completed']
        
        # Simulate good performance - pressure centered and stable oscillations
        # Add pressure samples near target
        target_pressure = self.config.gc_trigger / self.config.context_limit
        for i in range(20):
            # Add slight noise around target
            noise = np.random.normal(0, 0.02)
            pressure = target_pressure + noise
            usage = int(pressure * self.config.context_limit)
            usage = max(0, min(usage, self.config.context_limit))
            self.budgeter.update_memory_usage(usage)
        
        # Add stable actions (no oscillations)
        stable_actions = ['maintain', 'maintain', 'expand', 'maintain'] * 3
        for action in stable_actions:
            self.budgeter.record_action(action)
        
        criteria = self.budgeter.check_completion_criteria()
        # May be completed depending on exact statistics
        assert 'criteria' in criteria
        assert 'pressure_centered' in criteria['criteria']
        assert 'oscillation_stable' in criteria['criteria']
    
    def test_performance_report_generation(self):
        """Test comprehensive performance report generation."""
        # Generate some activity
        self.budgeter.update_memory_usage(7500)
        self.budgeter.record_expansion()
        self.budgeter.record_action('expand')
        update = self.budgeter.update_lagrange_multiplier("test_report")
        
        report = self.budgeter.get_performance_report()
        
        # Check required sections
        assert 'config' in report
        assert 'current_state' in report
        assert 'lagrange_state' in report
        assert 'pressure_stats' in report
        assert 'oscillation_stats' in report
        assert 'performance_counters' in report
        
        # Check lagrange state
        lagrange_state = report['lagrange_state']
        assert lagrange_state['lambda_current'] == self.budgeter.lambda_current
        assert lagrange_state['c_m_current'] == self.budgeter.c_m_current
        assert lagrange_state['updates_count'] > 0


class TestMemoryBudgeterIntegration:
    """Test integration layer functionality."""
    
    def test_memory_aware_scheduler_mixin(self):
        """Test MemoryAwareSchedulerMixin integration."""
        class TestScheduler(MemoryAwareSchedulerMixin):
            def __init__(self):
                self.__init_memory_budgeter__(
                    enable_memory_budgeting=True,
                    budgeter_config={'alpha_lambda': 0.05}
                )
        
        scheduler = TestScheduler()
        
        # Test cost multiplier
        base_cost = 10.0
        multiplier = scheduler.get_adaptive_cost_multiplier(base_cost)
        assert multiplier >= base_cost  # Should be at least base cost
        
        # Test memory context update
        memory_state = scheduler.update_memory_context(6000)
        assert memory_state is not None
        assert memory_state.current_usage == 6000
        
        # Test extractive preference
        prefer_extractive = scheduler.should_prefer_extractive_strategy()
        assert isinstance(prefer_extractive, bool)
    
    def test_memory_aware_cost_decorator(self):
        """Test memory-aware cost decorator."""
        class TestClass:
            def __init__(self):
                self.memory_tokens = 5000
                self.get_adaptive_cost_multiplier = Mock(return_value=15.0)
                self.update_memory_context = Mock()
            
            def get_memory_tokens(self):
                return self.memory_tokens
            
            @memory_aware_cost_decorator(lambda self: self.get_memory_tokens())
            def calculate_cost(self):
                return 10.0
        
        test_obj = TestClass()
        adjusted_cost = test_obj.calculate_cost()
        
        assert adjusted_cost == 15.0
        test_obj.update_memory_context.assert_called_once_with(5000)
        test_obj.get_adaptive_cost_multiplier.assert_called_once_with(10.0)
    
    def test_telemetry_collector(self):
        """Test telemetry collector functionality."""
        collector = MemoryBudgeterTelemetryCollector()
        
        # Create and register budgeter
        budgeter = create_memory_budgeter(alpha_lambda=0.05)
        collector.register_budgeter("test_budgeter", budgeter)
        
        # Generate some activity
        budgeter.update_memory_usage(7500)
        budgeter.record_action('expand')
        
        # Collect telemetry
        telemetry = collector.collect_all_telemetry()
        
        assert 'timestamp' in telemetry
        assert 'budgeters' in telemetry
        assert 'aggregate' in telemetry
        assert 'test_budgeter' in telemetry['budgeters']
        assert telemetry['aggregate']['active_budgeters'] == 1


class TestEnhancedLookaheadScheduler:
    """Test enhanced lookahead scheduler with memory budgeting."""
    
    def setup_method(self):
        """Set up enhanced scheduler."""
        self.scheduler = create_enhanced_lookahead_scheduler(
            max_depth=1,
            alpha_lambda=0.1,
            enable_memory_budgeting=True
        )
    
    def test_scheduler_initialization(self):
        """Test enhanced scheduler initialization."""
        assert self.scheduler.memory_budgeting_enabled
        assert self.scheduler.memory_budgeter is not None
        assert hasattr(self.scheduler, 'get_adaptive_cost_multiplier')
        assert hasattr(self.scheduler, 'should_prefer_extractive_strategy')
    
    def test_adaptive_utility_computation(self):
        """Test utility computation with adaptive cost."""
        # Mock current context size
        self.scheduler.get_current_context_size = Mock(return_value=6000)
        
        # Test utility computation
        utility = self.scheduler.compute_utility(
            expected_risk=0.5,
            expected_entropy=0.3, 
            variance_risk=0.1,
            cost=10.0,
            lambda_budget=1.0  # This should be ignored in favor of adaptive cost
        )
        
        assert isinstance(utility, float)
        assert not np.isinf(utility)
    
    def test_context_expansion_with_limits(self):
        """Test context expansion with per-decision limits."""
        state = {'estimated_tokens': 5000, 'context_items': []}
        action = {'type': 'probe', 'scope': 'local', 'complexity': 1.5}
        
        # Should allow first expansion
        expanded_state = self.scheduler._perform_context_expansion(state, action)
        assert 'context_items' in expanded_state
        
        # Should allow second expansion
        expanded_state2 = self.scheduler._perform_context_expansion(expanded_state, action)
        assert len(expanded_state2['context_items']) > len(expanded_state['context_items'])
        
        # Third expansion should be blocked
        expanded_state3 = self.scheduler._perform_context_expansion(expanded_state2, action)
        # Should return unchanged state when blocked
        assert len(expanded_state3['context_items']) == len(expanded_state2['context_items'])
    
    def test_extractive_vs_standard_expansion(self):
        """Test extractive vs standard expansion strategies."""
        state = {'estimated_tokens': 5000, 'context_items': []}
        action = {'type': 'probe', 'scope': 'global', 'complexity': 2.0}
        
        # Test extractive expansion (minimal context)
        extractive_state = self.scheduler._expand_with_extractive_pointers(state, action)
        
        # Test standard expansion (detailed context)
        standard_state = self.scheduler._expand_with_standard_strategy(state, action)
        
        # Standard expansion should add more tokens than extractive
        extractive_tokens = extractive_state.get('estimated_tokens', 0) - state.get('estimated_tokens', 0)
        standard_tokens = standard_state.get('estimated_tokens', 0) - state.get('estimated_tokens', 0)
        
        assert standard_tokens > extractive_tokens
    
    def test_enhanced_performance_stats(self):
        """Test enhanced performance statistics."""
        # Generate some activity
        self.scheduler.update_memory_context(6500)
        self.scheduler.context_size_history.append(6500)
        self.scheduler.extractive_preference_history.append(False)
        
        stats = self.scheduler.get_enhanced_performance_stats()
        
        assert 'memory_management' in stats
        assert 'context_analysis' in stats
        assert 'completion_status' in stats
        
        context_analysis = stats['context_analysis']
        assert 'mean_context_size' in context_analysis
        assert 'extractive_preference_rate' in context_analysis


class TestStabilityAndSafeguards:
    """Test stability safeguards and error handling."""
    
    def test_gradual_lambda_convergence(self):
        """Test that lambda converges gradually without oscillating wildly."""
        config = BudgeterConfig(alpha_lambda=0.01)  # Conservative learning rate
        budgeter = MemoryLagrangeBudgeter(config)
        
        lambda_values = []
        
        # Simulate consistent high memory usage
        for _ in range(20):
            budgeter.update_memory_usage(7800)  # Consistently above target
            
            # Force update every few iterations
            if len(lambda_values) % 5 == 0:
                update = budgeter.update_lagrange_multiplier("convergence_test")
                lambda_values.append(update.new_lambda)
        
        # Check that lambda values are increasing but not oscillating wildly
        if len(lambda_values) > 1:
            deltas = [lambda_values[i+1] - lambda_values[i] for i in range(len(lambda_values)-1)]
            # All deltas should be positive (monotonic increase) or small
            assert all(delta >= -0.1 for delta in deltas), "Lambda oscillating too much"
    
    def test_extreme_memory_pressure_handling(self):
        """Test handling of extreme memory pressure scenarios."""
        budgeter = create_memory_budgeter(alpha_lambda=0.05)
        
        # Simulate extreme pressure scenario
        extreme_usage = budgeter.config.context_limit - 100  # Near limit
        state = budgeter.update_memory_usage(extreme_usage)
        
        # Should trigger emergency update
        should_update, reason = budgeter.should_update_lagrange()
        assert should_update
        assert "emergency" in reason.lower()
        
        # Should strongly prefer extractive pointers
        assert budgeter.should_prefer_extractive_pointers()
        
        # Should block further expansions if already at limit
        budgeter.record_expansion()
        budgeter.record_expansion()
        assert not budgeter.can_allow_expansion()
    
    def test_error_handling_in_integration(self):
        """Test graceful error handling in integration layer."""
        class MockScheduler(MemoryAwareSchedulerMixin):
            def __init__(self):
                # Initialize with invalid config to trigger fallback
                self.__init_memory_budgeter__(
                    enable_memory_budgeting=True,
                    budgeter_config={'invalid_param': 'invalid_value'},
                    fallback_c_m=2.0
                )
        
        scheduler = MockScheduler()
        
        # Should fall back to fixed c_m
        assert not scheduler.memory_budgeting_enabled
        cost_multiplier = scheduler.get_adaptive_cost_multiplier(10.0)
        assert cost_multiplier == 20.0  # 10.0 * 2.0 fallback
    
    def test_memory_budgeter_with_invalid_usage(self):
        """Test budgeter behavior with invalid memory usage values."""
        budgeter = create_memory_budgeter()
        
        # Test negative usage (should handle gracefully)
        try:
            state = budgeter.update_memory_usage(-100)
            # Should not crash, may clamp or handle gracefully
        except Exception as e:
            pytest.fail(f"Budgeter crashed on negative usage: {e}")
        
        # Test extremely high usage
        try:
            huge_usage = budgeter.config.context_limit * 10
            state = budgeter.update_memory_usage(huge_usage)
            # Should not crash
        except Exception as e:
            pytest.fail(f"Budgeter crashed on extreme usage: {e}")
    
    def test_concurrent_access_safety(self):
        """Test thread safety considerations."""
        budgeter = create_memory_budgeter()
        
        # Simulate concurrent updates (basic test)
        import threading
        
        results = []
        errors = []
        
        def update_worker():
            try:
                for i in range(10):
                    usage = 6000 + (i * 100)
                    state = budgeter.update_memory_usage(usage)
                    results.append(state.current_usage)
            except Exception as e:
                errors.append(e)
        
        # Run concurrent workers
        threads = [threading.Thread(target=update_worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Should not have crashed
        assert len(errors) == 0, f"Concurrent access errors: {errors}"
        assert len(results) > 0, "No results from concurrent access"


class TestTelemetryAndReporting:
    """Test telemetry and reporting functionality."""
    
    def test_telemetry_reporter_initialization(self):
        """Test telemetry reporter initialization."""
        reporter = MemoryTelemetryReporter(collection_interval=10.0)
        
        assert reporter.collection_interval == 10.0
        assert reporter.collection_count == 0
        assert len(reporter.active_alerts) == 0
        assert len(reporter.pressure_timeline) == 0
    
    def test_dashboard_data_generation(self):
        """Test dashboard data generation."""
        reporter = MemoryTelemetryReporter()
        
        # Create and register a budgeter for telemetry
        budgeter = create_memory_budgeter()
        from simulator.memory_budgeter_integration import register_memory_budgeter_for_telemetry
        register_memory_budgeter_for_telemetry("test", budgeter)
        
        # Generate activity
        budgeter.update_memory_usage(7500)
        budgeter.record_action('expand')
        
        # Collect telemetry
        dashboard_data = reporter.collect_and_report()
        
        assert 'timestamp' in dashboard_data
        assert 'aggregate_analysis' in dashboard_data
        assert 'completion_assessment' in dashboard_data
    
    def test_alert_generation(self):
        """Test alert generation for critical conditions."""
        reporter = MemoryTelemetryReporter()
        
        # Mock processed report with critical conditions
        critical_report = {
            'timestamp': time.time(),
            'aggregate_analysis': {
                'system_health': 'critical',
                'health_issues': ['extreme_memory_pressure'],
                'pressure_analysis': {'max': 0.98},
                'oscillation_analysis': {'max_rate': 0.6}
            }
        }
        
        alerts = reporter._check_alert_conditions(critical_report)
        
        assert len(alerts) > 0
        critical_alerts = [a for a in alerts if a['severity'] == 'critical']
        warning_alerts = [a for a in alerts if a['severity'] == 'warning']
        
        assert len(critical_alerts) > 0  # Should have critical alerts
        assert any('pressure' in a['message'].lower() for a in alerts)


class TestCompleteWorkflow:
    """Test complete workflow scenarios."""
    
    def test_v9_step5_complete_workflow(self):
        """Test complete V9 Step 5 workflow from start to completion criteria."""
        # Create enhanced scheduler with memory budgeting
        scheduler = create_enhanced_lookahead_scheduler(
            max_depth=1,
            context_limit=8192,
            gc_trigger=7200,
            alpha_lambda=0.02,  # Moderate learning rate
            enable_memory_budgeting=True
        )
        
        # Set up telemetry
        from simulator.memory_telemetry_reporter import setup_memory_telemetry_reporting
        reporter = setup_memory_telemetry_reporting(collection_interval=1.0)
        
        # Simulate episode workflow
        state = {
            'risk': 0.7,
            'entropy': 0.5,
            'estimated_tokens': 6000,
            'context_items': []
        }
        
        actions = [
            {'type': 'probe', 'scope': 'local', 'complexity': 1.0},
            {'type': 'probe', 'scope': 'global', 'complexity': 2.0},
            {'type': 'exploit', 'target': 'best', 'complexity': 1.5}
        ]
        
        # Run multiple decision cycles
        for episode in range(10):
            try:
                # Select action with memory awareness
                result = scheduler.select_action(state, actions, budget_remaining=100.0)
                
                # Simulate context growth
                new_tokens = scheduler.get_current_context_size() + np.random.randint(100, 500)
                scheduler.update_memory_context(new_tokens)
                
                # Complete episode
                scheduler.complete_episode()
                
            except Exception as e:
                pytest.fail(f"Workflow failed at episode {episode}: {e}")
        
        # Check final state
        performance_stats = scheduler.get_enhanced_performance_stats()
        memory_management = performance_stats['memory_management']
        
        assert memory_management['memory_budgeting_enabled']
        assert 'current_state' in memory_management
        assert 'lagrange_state' in memory_management
        
        # Check telemetry
        telemetry_report = reporter.export_telemetry_summary()
        assert telemetry_report['step_5_status'] == 'implementation_complete'
        assert 'performance_summary' in telemetry_report
    
    def test_performance_under_memory_pressure(self):
        """Test system performance under sustained memory pressure."""
        budgeter = create_memory_budgeter(
            context_limit=4096,  # Smaller limit for testing
            gc_trigger=3600,
            alpha_lambda=0.05
        )
        
        lambda_history = []
        pressure_history = []
        
        # Simulate sustained high memory usage
        for step in range(50):
            # Gradually increase memory usage
            usage = 3000 + (step * 20)  # Approaching limit
            usage = min(usage, budgeter.config.context_limit - 100)
            
            state = budgeter.update_memory_usage(usage)
            pressure_history.append(state.pressure)
            
            # Update lambda periodically
            if step % 5 == 0:
                should_update, trigger = budgeter.should_update_lagrange()
                if should_update:
                    update = budgeter.update_lagrange_multiplier(trigger)
                    lambda_history.append(update.new_lambda)
            
            # Record actions to test oscillation detection
            action_type = 'expand' if usage < 3800 else 'collapse'
            budgeter.record_action(action_type)
        
        # Analyze results
        final_pressure = pressure_history[-1]
        final_lambda = lambda_history[-1] if lambda_history else 0
        
        # Should have adapted to high pressure
        assert final_lambda > 0, "Lambda should increase under sustained pressure"
        assert budgeter.should_prefer_extractive_pointers(), "Should prefer extractive under pressure"
        
        # Check oscillation detection
        oscillation_stats = budgeter.get_oscillation_statistics()
        assert 'oscillation_rate' in oscillation_stats


# Factory function tests
def test_create_memory_budgeter():
    """Test factory function for creating budgeters."""
    budgeter = create_memory_budgeter(
        context_limit=4096,
        gc_trigger=3600,
        alpha_lambda=0.05
    )
    
    assert budgeter.config.context_limit == 4096
    assert budgeter.config.gc_trigger == 3600
    assert budgeter.config.alpha_lambda == 0.05


def test_create_enhanced_lookahead_scheduler():
    """Test factory function for creating enhanced schedulers."""
    scheduler = create_enhanced_lookahead_scheduler(
        max_depth=2,
        context_limit=4096,
        alpha_lambda=0.03
    )
    
    assert scheduler.max_depth == 2
    assert scheduler.memory_budgeting_enabled
    assert scheduler.memory_budgeter is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])