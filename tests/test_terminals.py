"""
Unit Tests for Terminal Condition Checkers
Constrained S-Expression Agent System

Comprehensive test suite for all domain terminal conditions with 30+ test cases
covering edge cases, invalid inputs, and golden states.
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.terminals import (
    is_done_hanoi, 
    is_done_blocks, 
    is_done_arith, 
    is_done_combined,
    GOLDEN_STATES
)


class TestHanoiTerminals:
    """Test suite for Hanoi terminal conditions."""
    
    def test_hanoi_solved_3_disks(self):
        """Test 1: Hanoi with 3 disks correctly solved."""
        state = GOLDEN_STATES['hanoi_solved_3disk']
        assert is_done_hanoi(state) == True
    
    def test_hanoi_solved_4_disks(self):
        """Test 2: Hanoi with 4 disks correctly solved.""" 
        state = GOLDEN_STATES['hanoi_solved_4disk']
        assert is_done_hanoi(state) == True
    
    def test_hanoi_unsolved_initial_state(self):
        """Test 3: Hanoi in initial state (all disks on first peg)."""
        state = GOLDEN_STATES['hanoi_unsolved_3disk']
        assert is_done_hanoi(state) == False
    
    def test_hanoi_partial_solution(self):
        """Test 4: Hanoi with disks partially moved."""
        state = GOLDEN_STATES['hanoi_partial_3disk']
        assert is_done_hanoi(state) == False
    
    def test_hanoi_wrong_peg(self):
        """Test 5: All disks on wrong peg (peg 1 instead of 2)."""
        state = {
            'towers': [[], [3, 2, 1], []],
            'num_disks': 3
        }
        assert is_done_hanoi(state, target_peg=2) == False
        assert is_done_hanoi(state, target_peg=1) == True
    
    def test_hanoi_wrong_order(self):
        """Test 6: Disks on target peg but in wrong order."""
        state = {
            'towers': [[], [], [1, 2, 3]],  # Wrong order
            'num_disks': 3
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_missing_disks(self):
        """Test 7: Some disks missing from the puzzle."""
        state = {
            'towers': [[], [], [3, 2]],  # Missing disk 1
            'num_disks': 3
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_extra_disks(self):
        """Test 8: Extra disks present."""
        state = {
            'towers': [[], [], [4, 3, 2, 1]],  
            'num_disks': 3  # Claims 3 but has 4
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_empty_towers(self):
        """Test 9: No towers defined."""
        state = {
            'towers': [],
            'num_disks': 3
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_invalid_state_format(self):
        """Test 10: Invalid state format."""
        invalid_states = [
            {},  # Empty state
            {'towers': None},  # None towers
            {'num_disks': 3},  # Missing towers
            {'towers': [[1, 2, 3]]},  # Missing num_disks
            {'towers': 'invalid', 'num_disks': 3},  # Invalid towers type
        ]
        for state in invalid_states:
            assert is_done_hanoi(state) == False
    
    def test_hanoi_single_disk(self):
        """Test 11: Single disk puzzle."""
        solved_state = {
            'towers': [[], [], [1]],
            'num_disks': 1
        }
        unsolved_state = {
            'towers': [[1], [], []],
            'num_disks': 1
        }
        assert is_done_hanoi(solved_state) == True
        assert is_done_hanoi(unsolved_state) == False


class TestBlocksWorldTerminals:
    """Test suite for Blocks World terminal conditions."""
    
    def test_blocks_simple_solved(self):
        """Test 12: Simple blocks world solved."""
        state = GOLDEN_STATES['blocks_solved_simple']
        assert is_done_blocks(state) == True
    
    def test_blocks_stack_solved(self):
        """Test 13: Blocks world with stacking solved."""
        state = GOLDEN_STATES['blocks_solved_stack']
        assert is_done_blocks(state) == True
    
    def test_blocks_unsolved(self):
        """Test 14: Blocks world not solved."""
        state = GOLDEN_STATES['blocks_unsolved']
        assert is_done_blocks(state) == False
    
    def test_blocks_wrong_order_in_stack(self):
        """Test 15: Stack has right blocks but wrong order."""
        state = {
            'stacks': [['C', 'B', 'A'], [], []],  # Wrong order
            'goal_stacks': [['A', 'B', 'C'], [], []]
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_wrong_stack_position(self):
        """Test 16: Right blocks but in wrong stacks."""
        state = {
            'stacks': [[], ['A', 'B', 'C'], []],  # Stack in wrong position
            'goal_stacks': [['A', 'B', 'C'], [], []]
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_partial_solution(self):
        """Test 17: Some stacks correct, others not."""
        state = {
            'stacks': [['A', 'B'], ['C'], []],
            'goal_stacks': [['A', 'B', 'C'], [], []]
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_empty_goal(self):
        """Test 18: Empty goal state."""
        state = {
            'stacks': [[], [], []],
            'goal_stacks': [[], [], []]
        }
        assert is_done_blocks(state) == True
    
    def test_blocks_mismatched_stack_count(self):
        """Test 19: Different number of stacks vs goals."""
        state = {
            'stacks': [['A'], ['B']],  # 2 stacks
            'goal_stacks': [['A'], ['B'], ['C']]  # 3 goals
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_invalid_format(self):
        """Test 20: Invalid state format."""
        invalid_states = [
            {},  # Empty
            {'stacks': None},  # None stacks
            {'goal_stacks': [['A']]},  # Missing stacks
            {'stacks': [['A']]},  # Missing goal_stacks
            {'stacks': 'invalid', 'goal_stacks': []},  # Invalid type
        ]
        for state in invalid_states:
            assert is_done_blocks(state) == False


class TestArithmeticTerminals:
    """Test suite for Arithmetic Lab terminal conditions."""
    
    def test_arith_exact_solution(self):
        """Test 21: Exact arithmetic solution."""
        state = GOLDEN_STATES['arith_solved_basic']
        assert is_done_arith(state) == True
    
    def test_arith_within_tolerance(self):
        """Test 22: Solution within tolerance."""
        state = GOLDEN_STATES['arith_solved_with_tolerance']
        assert is_done_arith(state) == True
    
    def test_arith_outside_tolerance(self):
        """Test 23: Solution outside tolerance."""
        state = {
            'variables': {'x': 4.9, 'y': 10.1},  # 0.1 error, > default 1e-6
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == False
    
    def test_arith_custom_tolerance(self):
        """Test 24: Custom tolerance."""
        state = {
            'variables': {'x': 4.9, 'y': 10.1},
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state, epsilon=0.05) == False  # 0.1 > 0.05
        assert is_done_arith(state, epsilon=0.2) == True   # 0.1 < 0.2
    
    def test_arith_missing_variable(self):
        """Test 25: Missing target variable."""
        state = {
            'variables': {'x': 5.0},  # Missing y
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == False
    
    def test_arith_extra_variable(self):
        """Test 26: Extra variable (should be ignored)."""
        state = {
            'variables': {'x': 5.0, 'y': 10.0, 'z': 999.0},  # Extra z
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == True
    
    def test_arith_with_preconditions_met(self):
        """Test 27: Preconditions satisfied."""
        state = GOLDEN_STATES['arith_with_preconditions_met']
        assert is_done_arith(state) == True
    
    def test_arith_with_preconditions_failed(self):
        """Test 28: Preconditions not satisfied."""
        state = GOLDEN_STATES['arith_with_preconditions_failed']
        assert is_done_arith(state) == False
    
    def test_arith_invalid_precondition(self):
        """Test 29: Invalid precondition syntax."""
        state = {
            'variables': {'x': 5.0, 'y': 10.0},
            'target_values': {'x': 5.0, 'y': 10.0},
            'preconditions': ['invalid syntax here']
        }
        # Should still pass because targets are met, precondition fails gracefully
        assert is_done_arith(state) == False
    
    def test_arith_empty_state(self):
        """Test 30: Empty arithmetic state."""
        state = {
            'variables': {},
            'target_values': {}
        }
        assert is_done_arith(state) == True  # Vacuously true
    
    def test_arith_invalid_format(self):
        """Test 31: Invalid state format."""
        invalid_states = [
            {},  # Empty
            {'variables': None},  # None variables
            {'target_values': {}},  # Missing variables
            {'variables': {}},  # Missing target_values
            {'variables': 'invalid', 'target_values': {}},  # Invalid type
        ]
        for state in invalid_states:
            assert is_done_arith(state) == False


class TestCombinedTerminals:
    """Test suite for combined multi-domain terminal conditions."""
    
    def test_all_domains_solved(self):
        """Test 32: All domains solved."""
        hanoi_state = GOLDEN_STATES['hanoi_solved_3disk']
        blocks_state = GOLDEN_STATES['blocks_solved_simple']
        arith_state = GOLDEN_STATES['arith_solved_basic']
        
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == True
    
    def test_one_domain_unsolved(self):
        """Test 33: One domain unsolved."""
        hanoi_state = GOLDEN_STATES['hanoi_solved_3disk']  # Solved
        blocks_state = GOLDEN_STATES['blocks_solved_simple']  # Solved
        arith_state = GOLDEN_STATES['arith_unsolved']  # Unsolved
        
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == False
    
    def test_all_domains_unsolved(self):
        """Test 34: All domains unsolved."""
        hanoi_state = GOLDEN_STATES['hanoi_unsolved_3disk']
        blocks_state = GOLDEN_STATES['blocks_unsolved'] 
        arith_state = GOLDEN_STATES['arith_unsolved']
        
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == False


class TestEdgeCasesAndRobustness:
    """Test suite for edge cases and robustness."""
    
    def test_none_inputs(self):
        """Test 35: None inputs."""
        assert is_done_hanoi(None) == False
        assert is_done_blocks(None) == False
        assert is_done_arith(None) == False
    
    def test_malformed_data_types(self):
        """Test 36: Malformed data types."""
        bad_states = [
            "string_instead_of_dict",
            123,
            [],
            True,
            float('nan')
        ]
        for bad_state in bad_states:
            assert is_done_hanoi(bad_state) == False
            assert is_done_blocks(bad_state) == False
            assert is_done_arith(bad_state) == False


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__, "-v"])
    print(f"All {36} terminal condition tests completed!")