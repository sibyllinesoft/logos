"""
Terminal Condition Checkers for All Domains
Constrained S-Expression Agent System

Implements explicit `is_done` functions per domain with no side effects.
All functions are pure, fast, and unit-tested with golden states.
"""

from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BlocksWorldState:
    """State representation for Blocks World domain."""
    stacks: List[List[str]]  # Each stack is a list of blocks (bottom to top)
    goal_stacks: List[List[str]]  # Target configuration
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'stacks': self.stacks,
            'goal_stacks': self.goal_stacks
        }


def is_done_hanoi(state: Dict[str, Any], target_peg: int = 2) -> bool:
    """
    Check if Towers of Hanoi puzzle is solved.
    
    Args:
        state: Hanoi state with 'towers' field
        target_peg: Target peg index (default: 2, the rightmost peg)
        
    Returns:
        True if all disks are on target peg in correct order
    """
    try:
        # Handle None or non-dict states
        if not isinstance(state, dict):
            return False
            
        towers = state.get('towers', [])
        num_disks = state.get('num_disks', 0)
        
        if not towers or len(towers) <= target_peg:
            return False
            
        # All disks must be on target peg
        target_tower = towers[target_peg]
        if len(target_tower) != num_disks:
            return False
            
        # All other towers must be empty
        for i, tower in enumerate(towers):
            if i != target_peg and len(tower) > 0:
                return False
                
        # Target tower must have disks in correct order (largest to smallest, bottom to top)
        expected_disks = list(range(num_disks, 0, -1))  # [n, n-1, ..., 2, 1]
        if target_tower != expected_disks:
            return False
            
        return True
        
    except (KeyError, TypeError, IndexError) as e:
        logger.warning(f"Invalid hanoi state format: {e}")
        return False


def is_done_blocks(state: Dict[str, Any]) -> bool:
    """
    Check if Blocks World puzzle is solved.
    
    Args:
        state: Blocks world state with 'stacks' and 'goal_stacks' fields
        
    Returns:
        True if all goal stacks are satisfied
    """
    try:
        # Handle None or non-dict states
        if not isinstance(state, dict):
            return False
            
        current_stacks = state.get('stacks', [])
        goal_stacks = state.get('goal_stacks', [])
        
        # Check for None values
        if current_stacks is None or goal_stacks is None:
            return False
            
        if len(current_stacks) != len(goal_stacks):
            return False
            
        # Each stack must match its corresponding goal stack exactly
        for i, (current_stack, goal_stack) in enumerate(zip(current_stacks, goal_stacks)):
            if current_stack != goal_stack:
                return False
                
        return True
        
    except (KeyError, TypeError, IndexError) as e:
        logger.warning(f"Invalid blocks world state format: {e}")
        return False


def is_done_arith(state: Dict[str, Any], epsilon: float = 1e-6) -> bool:
    """
    Check if arithmetic lab is solved.
    
    Args:
        state: Arithmetic state with 'variables' and 'target_values' fields
        epsilon: Tolerance for floating point comparison
        
    Returns:
        True if |value - target| <= ε for all variables and all preconditions met
    """
    try:
        # Handle None or non-dict states
        if not isinstance(state, dict):
            return False
            
        variables = state.get('variables', {})
        targets = state.get('target_values', {})
        
        # Check for None values and missing required keys
        if variables is None or targets is None:
            return False
            
        # Both variables and target_values must be present for a valid state
        if 'variables' not in state or 'target_values' not in state:
            return False
        
        # All target variables must exist in current variables
        for var_name, target_val in targets.items():
            if var_name not in variables:
                return False
                
            current_val = variables[var_name]
            if abs(current_val - target_val) > epsilon:
                return False
                
        # Check if any preconditions are specified and met
        # (This is domain-specific and could be extended)
        preconditions = state.get('preconditions', [])
        for condition in preconditions:
            if not _check_arithmetic_condition(condition, variables):
                return False
                
        return True
        
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f"Invalid arithmetic state format: {e}")
        return False


def _check_arithmetic_condition(condition: str, variables: Dict[str, float]) -> bool:
    """
    Check if arithmetic condition is satisfied.
    
    Args:
        condition: Condition string like "x > 0" or "y == x * 2"
        variables: Current variable values
        
    Returns:
        True if condition is satisfied
    """
    try:
        # Simple condition parsing (this could be extended)
        # Replace variable names with values
        eval_condition = condition
        for var_name, var_value in variables.items():
            eval_condition = eval_condition.replace(var_name, str(var_value))
        
        # Evaluate condition (unsafe but simple for demo)
        # In production, use a proper expression parser
        return bool(eval(eval_condition))
        
    except Exception as e:
        logger.warning(f"Failed to evaluate condition '{condition}': {e}")
        return False


def is_done_combined(hanoi_state: Dict[str, Any], 
                    blocks_state: Dict[str, Any],
                    arith_state: Dict[str, Any]) -> bool:
    """
    Check if combined multi-domain puzzle is solved.
    
    Args:
        hanoi_state: Hanoi domain state
        blocks_state: Blocks world domain state  
        arith_state: Arithmetic lab domain state
        
    Returns:
        True if ALL domains are solved
    """
    return (is_done_hanoi(hanoi_state) and 
            is_done_blocks(blocks_state) and
            is_done_arith(arith_state))


# Golden test states for validation
GOLDEN_STATES = {
    'hanoi_solved_3disk': {
        'towers': [[], [], [3, 2, 1]],
        'num_disks': 3
    },
    'hanoi_solved_4disk': {
        'towers': [[], [], [4, 3, 2, 1]],
        'num_disks': 4
    },
    'hanoi_unsolved_3disk': {
        'towers': [[3, 2, 1], [], []],
        'num_disks': 3
    },
    'hanoi_partial_3disk': {
        'towers': [[3], [2], [1]],
        'num_disks': 3
    },
    'blocks_solved_simple': {
        'stacks': [['A'], ['B'], ['C']],
        'goal_stacks': [['A'], ['B'], ['C']]
    },
    'blocks_solved_stack': {
        'stacks': [['A', 'B', 'C'], [], []],
        'goal_stacks': [['A', 'B', 'C'], [], []]
    },
    'blocks_unsolved': {
        'stacks': [['A'], ['B'], ['C']],
        'goal_stacks': [['A', 'B', 'C'], [], []]
    },
    'arith_solved_basic': {
        'variables': {'x': 5.0, 'y': 10.0},
        'target_values': {'x': 5.0, 'y': 10.0}
    },
    'arith_solved_with_tolerance': {
        'variables': {'x': 4.9999995, 'y': 10.0000005},
        'target_values': {'x': 5.0, 'y': 10.0}
    },
    'arith_unsolved': {
        'variables': {'x': 1.0, 'y': 2.0},
        'target_values': {'x': 5.0, 'y': 10.0}
    },
    'arith_with_preconditions_met': {
        'variables': {'x': 5.0, 'y': 10.0},
        'target_values': {'x': 5.0, 'y': 10.0},
        'preconditions': ['x > 0', 'y > x']
    },
    'arith_with_preconditions_failed': {
        'variables': {'x': 5.0, 'y': 3.0},
        'target_values': {'x': 5.0, 'y': 3.0},
        'preconditions': ['x > 0', 'y > x']
    }
}


if __name__ == "__main__":
    # Quick validation of golden states
    print("Validating golden states...")
    
    # Test Hanoi states
    assert is_done_hanoi(GOLDEN_STATES['hanoi_solved_3disk']) == True
    assert is_done_hanoi(GOLDEN_STATES['hanoi_solved_4disk']) == True
    assert is_done_hanoi(GOLDEN_STATES['hanoi_unsolved_3disk']) == False
    assert is_done_hanoi(GOLDEN_STATES['hanoi_partial_3disk']) == False
    
    # Test Blocks states  
    assert is_done_blocks(GOLDEN_STATES['blocks_solved_simple']) == True
    assert is_done_blocks(GOLDEN_STATES['blocks_solved_stack']) == True
    assert is_done_blocks(GOLDEN_STATES['blocks_unsolved']) == False
    
    # Test Arithmetic states
    assert is_done_arith(GOLDEN_STATES['arith_solved_basic']) == True
    assert is_done_arith(GOLDEN_STATES['arith_solved_with_tolerance']) == True
    assert is_done_arith(GOLDEN_STATES['arith_unsolved']) == False
    assert is_done_arith(GOLDEN_STATES['arith_with_preconditions_met']) == True
    assert is_done_arith(GOLDEN_STATES['arith_with_preconditions_failed']) == False
    
    print("✅ All golden states validated successfully!")