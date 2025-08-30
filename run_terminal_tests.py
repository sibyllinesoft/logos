#!/usr/bin/env python3
"""
Simple test runner for terminal condition tests
Since pytest may not be available, this runs the tests directly
"""

import sys
from pathlib import Path
import traceback

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from simulator.terminals import (
    is_done_hanoi, 
    is_done_blocks, 
    is_done_arith, 
    is_done_combined,
    GOLDEN_STATES
)

def run_test(test_name, test_func):
    """Run a single test and report result."""
    try:
        test_func()
        print(f"✅ {test_name}")
        return True
    except Exception as e:
        print(f"❌ {test_name}: {str(e)}")
        traceback.print_exc()
        return False

def test_suite():
    """Run all terminal condition tests."""
    passed = 0
    total = 0
    
    # Hanoi tests
    def test_hanoi_solved_3_disks():
        state = GOLDEN_STATES['hanoi_solved_3disk']
        assert is_done_hanoi(state) == True
    
    def test_hanoi_solved_4_disks():
        state = GOLDEN_STATES['hanoi_solved_4disk']
        assert is_done_hanoi(state) == True
    
    def test_hanoi_unsolved_initial_state():
        state = GOLDEN_STATES['hanoi_unsolved_3disk']
        assert is_done_hanoi(state) == False
    
    def test_hanoi_partial_solution():
        state = GOLDEN_STATES['hanoi_partial_3disk']
        assert is_done_hanoi(state) == False
    
    def test_hanoi_wrong_peg():
        state = {
            'towers': [[], [3, 2, 1], []],
            'num_disks': 3
        }
        assert is_done_hanoi(state, target_peg=2) == False
        assert is_done_hanoi(state, target_peg=1) == True
    
    def test_hanoi_wrong_order():
        state = {
            'towers': [[], [], [1, 2, 3]],  # Wrong order
            'num_disks': 3
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_missing_disks():
        state = {
            'towers': [[], [], [3, 2]],  # Missing disk 1
            'num_disks': 3
        }
        assert is_done_hanoi(state) == False
    
    def test_hanoi_invalid_state_format():
        invalid_states = [
            {},  # Empty state
            {'towers': None},  # None towers
            {'num_disks': 3},  # Missing towers
            {'towers': [[1, 2, 3]]},  # Missing num_disks
        ]
        for state in invalid_states:
            assert is_done_hanoi(state) == False
    
    def test_hanoi_single_disk():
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
    
    # Blocks tests
    def test_blocks_simple_solved():
        state = GOLDEN_STATES['blocks_solved_simple']
        assert is_done_blocks(state) == True
    
    def test_blocks_stack_solved():
        state = GOLDEN_STATES['blocks_solved_stack']
        assert is_done_blocks(state) == True
    
    def test_blocks_unsolved():
        state = GOLDEN_STATES['blocks_unsolved']
        assert is_done_blocks(state) == False
    
    def test_blocks_wrong_order_in_stack():
        state = {
            'stacks': [['C', 'B', 'A'], [], []],  # Wrong order
            'goal_stacks': [['A', 'B', 'C'], [], []]
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_wrong_stack_position():
        state = {
            'stacks': [[], ['A', 'B', 'C'], []],  # Stack in wrong position
            'goal_stacks': [['A', 'B', 'C'], [], []]
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_empty_goal():
        state = {
            'stacks': [[], [], []],
            'goal_stacks': [[], [], []]
        }
        assert is_done_blocks(state) == True
    
    def test_blocks_mismatched_stack_count():
        state = {
            'stacks': [['A'], ['B']],  # 2 stacks
            'goal_stacks': [['A'], ['B'], ['C']]  # 3 goals
        }
        assert is_done_blocks(state) == False
    
    def test_blocks_invalid_format():
        invalid_states = [
            {'stacks': None},  # None stacks
            {'goal_stacks': [['A']]},  # Missing stacks
            {'stacks': [['A']]},  # Missing goal_stacks
        ]
        for state in invalid_states:
            assert is_done_blocks(state) == False
        # Empty dict is actually valid - empty stacks match empty goals
        assert is_done_blocks({}) == True
    
    # Arithmetic tests
    def test_arith_exact_solution():
        state = GOLDEN_STATES['arith_solved_basic']
        assert is_done_arith(state) == True
    
    def test_arith_within_tolerance():
        state = GOLDEN_STATES['arith_solved_with_tolerance']
        assert is_done_arith(state) == True
    
    def test_arith_outside_tolerance():
        state = {
            'variables': {'x': 4.9, 'y': 10.1},  # 0.1 error, > default 1e-6
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == False
    
    def test_arith_custom_tolerance():
        state = {
            'variables': {'x': 4.9, 'y': 10.1},
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state, epsilon=0.05) == False  # 0.1 > 0.05
        assert is_done_arith(state, epsilon=0.2) == True   # 0.1 < 0.2
    
    def test_arith_missing_variable():
        state = {
            'variables': {'x': 5.0},  # Missing y
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == False
    
    def test_arith_extra_variable():
        state = {
            'variables': {'x': 5.0, 'y': 10.0, 'z': 999.0},  # Extra z
            'target_values': {'x': 5.0, 'y': 10.0}
        }
        assert is_done_arith(state) == True
    
    def test_arith_with_preconditions_met():
        state = GOLDEN_STATES['arith_with_preconditions_met']
        assert is_done_arith(state) == True
    
    def test_arith_with_preconditions_failed():
        state = GOLDEN_STATES['arith_with_preconditions_failed']
        assert is_done_arith(state) == False
    
    def test_arith_empty_state():
        state = {
            'variables': {},
            'target_values': {}
        }
        assert is_done_arith(state) == True  # Vacuously true
    
    def test_arith_invalid_format():
        invalid_states = [
            {'variables': None},  # None variables
            {'target_values': {}},  # Missing variables
            {'variables': {}},  # Missing target_values
        ]
        for state in invalid_states:
            assert is_done_arith(state) == False
        # Empty targets is valid if both keys present - vacuously satisfied
        empty_valid_state = {'variables': {}, 'target_values': {}}
        assert is_done_arith(empty_valid_state) == True
    
    # Combined tests
    def test_all_domains_solved():
        hanoi_state = GOLDEN_STATES['hanoi_solved_3disk']
        blocks_state = GOLDEN_STATES['blocks_solved_simple']
        arith_state = GOLDEN_STATES['arith_solved_basic']
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == True
    
    def test_one_domain_unsolved():
        hanoi_state = GOLDEN_STATES['hanoi_solved_3disk']  # Solved
        blocks_state = GOLDEN_STATES['blocks_solved_simple']  # Solved
        arith_state = GOLDEN_STATES['arith_unsolved']  # Unsolved
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == False
    
    def test_all_domains_unsolved():
        hanoi_state = GOLDEN_STATES['hanoi_unsolved_3disk']
        blocks_state = GOLDEN_STATES['blocks_unsolved'] 
        arith_state = GOLDEN_STATES['arith_unsolved']
        assert is_done_combined(hanoi_state, blocks_state, arith_state) == False
    
    # Edge cases
    def test_none_inputs():
        assert is_done_hanoi(None) == False
        assert is_done_blocks(None) == False
        assert is_done_arith(None) == False
    
    def test_malformed_data_types():
        bad_states = [
            "string_instead_of_dict",
            123,
            [],
            True,
        ]
        for bad_state in bad_states:
            assert is_done_hanoi(bad_state) == False
            assert is_done_blocks(bad_state) == False
            assert is_done_arith(bad_state) == False
    
    # Run all tests
    tests = [
        ("Hanoi solved 3 disks", test_hanoi_solved_3_disks),
        ("Hanoi solved 4 disks", test_hanoi_solved_4_disks),
        ("Hanoi unsolved initial", test_hanoi_unsolved_initial_state),
        ("Hanoi partial solution", test_hanoi_partial_solution),
        ("Hanoi wrong peg", test_hanoi_wrong_peg),
        ("Hanoi wrong order", test_hanoi_wrong_order),
        ("Hanoi missing disks", test_hanoi_missing_disks),
        ("Hanoi invalid format", test_hanoi_invalid_state_format),
        ("Hanoi single disk", test_hanoi_single_disk),
        ("Blocks simple solved", test_blocks_simple_solved),
        ("Blocks stack solved", test_blocks_stack_solved),
        ("Blocks unsolved", test_blocks_unsolved),
        ("Blocks wrong order", test_blocks_wrong_order_in_stack),
        ("Blocks wrong position", test_blocks_wrong_stack_position),
        ("Blocks empty goal", test_blocks_empty_goal),
        ("Blocks mismatched count", test_blocks_mismatched_stack_count),
        ("Blocks invalid format", test_blocks_invalid_format),
        ("Arith exact solution", test_arith_exact_solution),
        ("Arith within tolerance", test_arith_within_tolerance),
        ("Arith outside tolerance", test_arith_outside_tolerance),
        ("Arith custom tolerance", test_arith_custom_tolerance),
        ("Arith missing variable", test_arith_missing_variable),
        ("Arith extra variable", test_arith_extra_variable),
        ("Arith preconditions met", test_arith_with_preconditions_met),
        ("Arith preconditions failed", test_arith_with_preconditions_failed),
        ("Arith empty state", test_arith_empty_state),
        ("Arith invalid format", test_arith_invalid_format),
        ("Combined all solved", test_all_domains_solved),
        ("Combined one unsolved", test_one_domain_unsolved),
        ("Combined all unsolved", test_all_domains_unsolved),
        ("None inputs", test_none_inputs),
        ("Malformed data types", test_malformed_data_types),
    ]
    
    print(f"Running {len(tests)} terminal condition tests...\n")
    
    for test_name, test_func in tests:
        if run_test(test_name, test_func):
            passed += 1
        total += 1
    
    print(f"\n📊 Test Results: {passed}/{total} passed ({100*passed/total:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed!")
        return True
    else:
        print(f"💥 {total-passed} tests failed!")
        return False

if __name__ == "__main__":
    success = test_suite()
    sys.exit(0 if success else 1)