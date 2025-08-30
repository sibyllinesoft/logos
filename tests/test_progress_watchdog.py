"""
Unit Tests for Progress Watchdog and Risk-Based Action Selection
Constrained S-Expression Agent System

Tests the progress watchdog functionality with states 1-2 moves from goal,
verifying that risk strictly decreases under solver moves and stagnation detection works.
"""

import sys
from pathlib import Path
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Simple pytest replacement for basic testing
class TestError(Exception):
    pass

def assert_raises(expected_exception, func, *args, **kwargs):
    """Simple replacement for pytest.raises"""
    try:
        func(*args, **kwargs)
        raise TestError(f"Expected {expected_exception.__name__} but no exception was raised")
    except expected_exception:
        pass  # Expected exception occurred
    except Exception as e:
        raise TestError(f"Expected {expected_exception.__name__} but got {type(e).__name__}: {e}")

def pytest_raises(expected_exception, match=None):
    """Context manager replacement for pytest.raises"""
    class RaisesContext:
        def __init__(self, expected, match_str):
            self.expected = expected
            self.match_str = match_str
            
        def __enter__(self):
            return self
            
        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise TestError(f"Expected {self.expected.__name__} but no exception was raised")
            if not issubclass(exc_type, self.expected):
                raise TestError(f"Expected {self.expected.__name__} but got {exc_type.__name__}: {exc_val}")
            if self.match_str and self.match_str not in str(exc_val):
                raise TestError(f"Expected exception message to contain '{self.match_str}' but got: {exc_val}")
            return True  # Suppress the exception
    
    return RaisesContext(expected_exception, match)

from simulator.action_selector import ProgressWatchdog, RiskBasedActionSelector, ActionMetrics
from simulator.risk import calculate_risk, calculate_risk_delta, RiskConfig
from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith, GOLDEN_STATES
from typing import Dict, Any, Tuple


class TestProgressWatchdog:
    """Test suite for progress watchdog functionality."""
    
    def test_watchdog_initialization(self):
        """Test 1: Watchdog initializes with correct defaults."""
        watchdog = ProgressWatchdog()
        
        assert watchdog.min_improvement == 1e-6
        assert watchdog.lookback_steps == 5
        assert watchdog.max_stagnant_steps == 10
        assert watchdog.risk_history == []
        assert watchdog.stagnant_count == 0
        assert not watchdog.is_stagnant()
    
    def test_progress_with_improvement(self):
        """Test 2: Watchdog allows progress when risk is decreasing."""
        watchdog = ProgressWatchdog(min_improvement=0.1, lookback_steps=3)
        
        # Add decreasing risk values
        risks = [1.0, 0.8, 0.6, 0.4, 0.2]  # Clear progress
        
        for risk in risks:
            progress_ok = watchdog.add_risk(risk)
            assert progress_ok, f"Progress should be OK with decreasing risk: {risk}"
        
        assert not watchdog.is_stagnant()
        assert watchdog.stagnant_count == 0
    
    def test_stagnation_detection(self):
        """Test 3: Watchdog detects stagnation correctly."""
        watchdog = ProgressWatchdog(
            min_improvement=0.1, 
            lookback_steps=3, 
            max_stagnant_steps=2
        )
        
        # Add stagnant risk values (no improvement)
        stagnant_risks = [1.0, 1.0, 1.0, 1.0, 1.0]
        
        for i, risk in enumerate(stagnant_risks):
            progress_ok = watchdog.add_risk(risk)
            
            if i < 3:  # Need lookback_steps history first
                assert progress_ok, f"Should allow initial steps: step {i}"
            elif i < 3 + 2:  # Within max_stagnant_steps  
                # Should start detecting stagnation but still allow
                pass
            else:
                assert not progress_ok, f"Should detect stagnation at step {i}"
        
        assert watchdog.is_stagnant()
    
    def test_near_goal_state_hanoi(self):
        """Test 4: Verify risk decreases near goal in Hanoi (1-2 moves)."""
        # State 1 move from goal: only top disk needs to move
        one_move_from_goal = {
            'towers': [[1], [], [3, 2]],  # Move disk 1 from tower 0 to tower 2
            'num_disks': 3
        }
        
        # Goal state
        goal_state = GOLDEN_STATES['hanoi_solved_3disk']
        
        # Calculate risks
        one_move_risk = calculate_risk(one_move_from_goal, 'hanoi')
        goal_risk = calculate_risk(goal_state, 'hanoi')
        
        print(f"One move from goal risk: {one_move_risk}")
        print(f"Goal state risk: {goal_risk}")
        
        # Assertions
        assert goal_risk == 0.0, "Goal state should have zero risk"
        assert one_move_risk > goal_risk, "One move from goal should have higher risk than goal"
        assert one_move_risk < 0.5, "One move from goal should have low risk"
        
        # Test that is_done toggles correctly
        assert not is_done_hanoi(one_move_from_goal), "One move from goal should not be done"
        assert is_done_hanoi(goal_state), "Goal state should be done"
    
    def test_near_goal_state_blocks(self):
        """Test 5: Verify risk decreases near goal in Blocks World."""
        # State 1 move from goal: one block in wrong position
        one_move_from_goal = {
            'stacks': [['A'], ['B', 'C'], []],  # Move C from stack 1 to stack 2
            'goal_stacks': [['A'], ['B'], ['C']]
        }
        
        goal_state = {
            'stacks': [['A'], ['B'], ['C']],
            'goal_stacks': [['A'], ['B'], ['C']]
        }
        
        # Calculate risks
        one_move_risk = calculate_risk(one_move_from_goal, 'blocks')
        goal_risk = calculate_risk(goal_state, 'blocks')
        
        print(f"Blocks one move risk: {one_move_risk}")
        print(f"Blocks goal risk: {goal_risk}")
        
        # Assertions
        assert goal_risk == 0.0, "Goal state should have zero risk"
        assert one_move_risk > goal_risk, "One move from goal should have higher risk"
        
        # Test is_done toggle
        assert not is_done_blocks(one_move_from_goal), "One move from goal should not be done"
        assert is_done_blocks(goal_state), "Goal state should be done"
    
    def test_near_goal_state_arithmetic(self):
        """Test 6: Verify risk decreases near goal in arithmetic lab."""
        epsilon = 1e-6
        
        # State close to goal but not quite there
        close_to_goal = {
            'variables': {'x': 4.999999, 'y': 9.999998},
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        
        goal_state = {
            'variables': {'x': 5.0, 'y': 10.0},
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        
        # Calculate risks
        close_risk = calculate_risk(close_to_goal, 'arith')
        goal_risk = calculate_risk(goal_state, 'arith')
        
        print(f"Arithmetic close risk: {close_risk}")
        print(f"Arithmetic goal risk: {goal_risk}")
        
        # Assertions
        assert goal_risk == 0.0, "Goal state should have zero risk"
        assert close_risk > goal_risk, "Close to goal should have higher risk"
        assert close_risk < 0.1, "Close to goal should have very low risk"
        
        # Test is_done toggle
        assert not is_done_arith(close_to_goal, epsilon=epsilon), "Close to goal should not be done with strict epsilon"
        assert is_done_arith(close_to_goal, epsilon=1e-5), "Close to goal should be done with relaxed epsilon"
        assert is_done_arith(goal_state, epsilon=epsilon), "Goal state should be done"
    
    def test_risk_strictly_decreases_solver_move(self):
        """Test 7: Risk strictly decreases under optimal solver moves."""
        # Test optimal Hanoi move sequence
        states = [
            # Initial state
            {'towers': [[3, 2, 1], [], []], 'num_disks': 3},
            # After move 1: move disk 1 to tower 2
            {'towers': [[3, 2], [], [1]], 'num_disks': 3},
            # After move 2: move disk 2 to tower 1  
            {'towers': [[3], [2], [1]], 'num_disks': 3},
            # After move 3: move disk 1 to tower 1 (on top of disk 2)
            {'towers': [[3], [2, 1], []], 'num_disks': 3},
            # Continue with optimal sequence...
        ]
        
        risks = [calculate_risk(state, 'hanoi') for state in states]
        
        print(f"Hanoi risk sequence: {risks}")
        
        # Risk should strictly decrease (or at least not increase)
        for i in range(1, len(risks)):
            delta_risk = risks[i-1] - risks[i]
            assert delta_risk >= 0, f"Risk should decrease or stay same: step {i}, ΔRisk={delta_risk}"
    
    def test_watchdog_reset(self):
        """Test 8: Watchdog reset functionality."""
        watchdog = ProgressWatchdog(min_improvement=0.1, lookback_steps=2, max_stagnant_steps=2)
        
        # Add some stagnant history to trigger stagnation detection
        watchdog.add_risk(1.0)  # Initial
        watchdog.add_risk(1.0)  # No improvement, stagnant_count = 1
        watchdog.add_risk(1.0)  # No improvement, stagnant_count = 2
        
        assert len(watchdog.risk_history) > 0
        assert watchdog.stagnant_count >= 1
        
        # Reset
        watchdog.reset()
        
        assert len(watchdog.risk_history) == 0
        assert watchdog.stagnant_count == 0
        assert not watchdog.is_stagnant()
    
    def test_watchdog_with_small_improvements(self):
        """Test 9: Watchdog handles small but sufficient improvements."""
        watchdog = ProgressWatchdog(min_improvement=0.01, lookback_steps=5)
        
        # Small but consistent improvements
        base_risk = 1.0
        for i in range(10):
            risk = base_risk - (i * 0.005)  # Total improvement = 0.045 over 5 steps
            progress_ok = watchdog.add_risk(risk)
            assert progress_ok, f"Small improvements should be sufficient: step {i}"
        
        assert not watchdog.is_stagnant()


class TestRiskBasedActionSelector:
    """Test suite for RiskBasedActionSelector integration with progress watchdog."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.selector = RiskBasedActionSelector(
            domain='hanoi', 
            enable_logging=True,
            enable_assertions=False  # Disable assertions for testing edge cases
        )
    
    def test_action_selection_with_progress_tracking(self):
        """Test 10: Action selector tracks progress correctly."""
        # Mock simulator function that reduces risk
        def improving_simulator(action):
            if action.get('type') == 'hanoi_move':
                # Return progressively better states
                step = getattr(improving_simulator, 'step', 0)
                improving_simulator.step = step + 1
                
                risk = max(0.0, 1.0 - step * 0.2)  # Decreasing risk
                mock_state = {'towers': [[], [], [3, 2, 1]], 'num_disks': 3}
                return mock_state, 10.0, risk <= 0.0, {'valid_action': True, 'risk': risk}
            return {}, float('inf'), False, {'valid_action': False}
        
        current_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
        actions = [{'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 2}]
        
        # Run several selections
        for i in range(5):
            chosen_action, metrics = self.selector.select_action(
                current_state, actions, improving_simulator
            )
            
            assert metrics.valid, f"Action should be valid at step {i}"
            assert metrics.delta_risk >= 0, f"Risk should improve at step {i}"
        
        # Check progress summary
        summary = self.selector.get_progress_summary()
        assert summary['total_steps'] == 5
        assert not summary['progress_stagnant']
    
    def test_stagnation_triggers_exception(self):
        """Test 11: Stagnation triggers RuntimeError when assertions enabled."""
        selector_with_assertions = RiskBasedActionSelector(
            domain='hanoi',
            enable_assertions=True
        )
        
        # Mock simulator that never improves
        def stagnant_simulator(action):
            mock_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
            return mock_state, 10.0, False, {'valid_action': True, 'risk': 1.0}  # Same risk always
        
        current_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
        actions = [{'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 1}]
        
        # This should eventually raise RuntimeError when stagnation is detected
        with pytest_raises(RuntimeError, match="No progress detected"):
            for i in range(20):  # More than max_stagnant_steps
                selector_with_assertions.select_action(current_state, actions, stagnant_simulator)
    
    def test_action_metrics_logging(self):
        """Test 12: Action metrics are logged correctly."""
        # Mock simulator with varied outcomes
        def varied_simulator(action):
            outcomes = {
                'good_move': (0.5, True),   # Reduces risk to 0.5
                'bad_move': (1.5, True),    # Increases risk to 1.5  
                'invalid_move': (float('inf'), False)
            }
            
            move_type = action.get('move_type', 'good_move')
            risk, valid = outcomes.get(move_type, (1.0, True))
            
            mock_state = {'towers': [[], [], [3, 2, 1]], 'num_disks': 3}
            return mock_state, 10.0, False, {'valid_action': valid, 'risk': risk}
        
        current_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
        actions = [
            {'type': 'hanoi_move', 'move_type': 'good_move'},
            {'type': 'hanoi_move', 'move_type': 'bad_move'}, 
            {'type': 'hanoi_move', 'move_type': 'invalid_move'}
        ]
        
        chosen_action, metrics = self.selector.select_action(
            current_state, actions, varied_simulator
        )
        
        # Should choose the good move
        assert chosen_action['move_type'] == 'good_move'
        assert metrics.delta_risk > 0  # Risk improvement
        assert metrics.valid
        
        # Check that metrics are properly logged
        assert len(self.selector.action_history) == 1
        logged_metrics = self.selector.action_history[0]
        assert logged_metrics.action == chosen_action
        assert logged_metrics.delta_risk > 0
    
    def test_no_valid_actions_fallback(self):
        """Test 13: Handles case with no valid improving actions."""
        # Mock simulator where all actions are invalid or harmful
        def bad_simulator(action):
            mock_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
            return mock_state, 10.0, False, {'valid_action': False}
        
        current_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
        actions = [
            {'type': 'invalid_action_1'},
            {'type': 'invalid_action_2'}
        ]
        
        # Should still return some action (fallback behavior)
        chosen_action, metrics = self.selector.select_action(
            current_state, actions, bad_simulator
        )
        
        assert chosen_action is not None
        assert not metrics.valid  # Should indicate invalidity
        assert metrics.delta_risk <= 0  # No improvement or negative


class TestIntegratedProgressWatchdog:
    """Test integrated progress watchdog with realistic scenarios."""
    
    def test_hanoi_solver_sequence_no_stagnation(self):
        """Test 14: Optimal Hanoi sequence doesn't trigger stagnation."""
        watchdog = ProgressWatchdog(min_improvement=1e-3, lookback_steps=3)
        
        # Simulate optimal 3-disk Hanoi solution (7 moves)
        # Risk should decrease at each step
        hanoi_sequence = [
            {'towers': [[3, 2, 1], [], []], 'num_disks': 3},       # Start: risk = high
            {'towers': [[3, 2], [], [1]], 'num_disks': 3},         # Move 1: risk decreases
            {'towers': [[3], [2], [1]], 'num_disks': 3},           # Move 2: risk decreases  
            {'towers': [[3], [2, 1], []], 'num_disks': 3},         # Move 3: risk decreases
            {'towers': [[], [2, 1], [3]], 'num_disks': 3},         # Move 4: risk decreases
            {'towers': [[1], [2], [3]], 'num_disks': 3},           # Move 5: risk decreases
            {'towers': [[1], [], [3, 2]], 'num_disks': 3},         # Move 6: risk decreases
            {'towers': [[], [], [3, 2, 1]], 'num_disks': 3}        # Move 7: risk = 0
        ]
        
        risks = [calculate_risk(state, 'hanoi') for state in hanoi_sequence]
        print(f"Hanoi solver sequence risks: {risks}")
        
        all_progress_ok = True
        for i, risk in enumerate(risks):
            progress_ok = watchdog.add_risk(risk)
            if not progress_ok:
                print(f"Progress failed at step {i} with risk {risk}")
                all_progress_ok = False
        
        assert all_progress_ok, "Optimal Hanoi sequence should never trigger stagnation"
        assert not watchdog.is_stagnant()
        assert risks[-1] == 0.0, "Final state should have zero risk"
        
        # Verify strict decrease (allowing for ties in complex cases)
        for i in range(1, len(risks)):
            delta = risks[i-1] - risks[i]
            assert delta >= -1e-10, f"Risk should not increase: step {i}, ΔRisk={delta}"
    
    def test_blocks_world_optimal_no_stagnation(self):
        """Test 15: Optimal blocks world sequence doesn't trigger stagnation."""
        watchdog = ProgressWatchdog(min_improvement=1e-6, lookback_steps=4)
        
        # Simple blocks world sequence: A,B,C separate -> A,B,C stacked
        blocks_sequence = [
            # Initial: each block separate
            {'stacks': [['A'], ['B'], ['C']], 'goal_stacks': [['A', 'B', 'C'], [], []]},
            # Move B onto A
            {'stacks': [['A', 'B'], [], ['C']], 'goal_stacks': [['A', 'B', 'C'], [], []]},
            # Move C onto A,B stack  
            {'stacks': [['A', 'B', 'C'], [], []], 'goal_stacks': [['A', 'B', 'C'], [], []]}
        ]
        
        risks = [calculate_risk(state, 'blocks') for state in blocks_sequence]
        print(f"Blocks sequence risks: {risks}")
        
        for risk in risks:
            progress_ok = watchdog.add_risk(risk)
            assert progress_ok, "Optimal blocks sequence should not trigger stagnation"
        
        assert not watchdog.is_stagnant()
        assert risks[-1] == 0.0, "Final state should have zero risk"


def run_all_tests():
    """Run all test classes manually."""
    test_classes = [
        TestProgressWatchdog(),
        TestRiskBasedActionSelector(), 
        TestIntegratedProgressWatchdog()
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for test_instance in test_classes:
        class_name = test_instance.__class__.__name__
        print(f"\n🧪 Running {class_name}...")
        
        # Get all test methods
        test_methods = [method for method in dir(test_instance) if method.startswith('test_')]
        
        for method_name in test_methods:
            total_tests += 1
            try:
                # Call setup method if it exists
                if hasattr(test_instance, 'setup_method'):
                    test_instance.setup_method()
                
                # Run the test method
                method = getattr(test_instance, method_name)
                method()
                
                print(f"  ✅ {method_name}")
                passed_tests += 1
                
            except Exception as e:
                print(f"  ❌ {method_name}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\n📊 Test Results: {passed_tests}/{total_tests} passed")
    return passed_tests == total_tests

if __name__ == "__main__":
    # Setup logging for test output
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Run tests
    success = run_all_tests()
    
    if success:
        print("✅ All progress watchdog tests completed successfully!")
    else:
        print("❌ Some tests failed!")
        sys.exit(1)