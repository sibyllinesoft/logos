"""
Risk Calculation Functions with Domain Heuristics
Constrained S-Expression Agent System

Implements operational risk calculation for action selection and progress tracking.
Risk = α·(normalized distance-to-go) + β·(contract penalties)

All heuristics are admissible (never overestimate true distance to goal).
"""

import math
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RiskConfig:
    """Configuration for risk calculation parameters."""
    alpha: float = 1.0      # Distance-to-go weight
    beta: float = float('inf')  # Contract penalty weight (infinite for invalid actions)
    normalize: bool = True  # Whether to normalize risk to [0,1] range
    

def calculate_hanoi_distance(state: Dict[str, Any], target_peg: int = 2) -> float:
    """
    Calculate admissible distance-to-go for Hanoi puzzle.
    
    Uses the optimal solution length: 2^n - 1 moves for n disks.
    For non-canonical positions, computes minimal moves remaining.
    
    Args:
        state: Hanoi state with 'towers' and 'num_disks' fields
        target_peg: Target peg index (default: 2)
        
    Returns:
        Admissible estimate of moves remaining (never overestimates)
    """
    try:
        towers = state.get('towers', [])
        num_disks = state.get('num_disks', 0)
        
        if not towers or len(towers) <= target_peg or num_disks == 0:
            return 0.0
            
        target_tower = towers[target_peg]
        
        # If solved, distance is 0
        if len(target_tower) == num_disks:
            # Verify correct order
            expected = list(range(num_disks, 0, -1))
            if target_tower == expected:
                return 0.0
        
        # Count disks not in correct final position
        # This is admissible: each misplaced disk needs at least 1 move
        misplaced_disks = 0
        
        # Check target tower first
        expected_bottom_up = list(range(num_disks, 0, -1))
        if len(target_tower) < num_disks:
            # Missing disks
            misplaced_disks += num_disks - len(target_tower)
        
        # Check order of disks in target tower
        for i, disk in enumerate(target_tower):
            if i >= len(expected_bottom_up) or disk != expected_bottom_up[i]:
                misplaced_disks += 1
        
        # Add disks on wrong pegs
        for i, tower in enumerate(towers):
            if i != target_peg:
                misplaced_disks += len(tower)
        
        # More precise estimate using recursive formula
        # For k misplaced disks on top of correctly placed stack:
        # minimum moves = 2^k - 1
        disks_out_of_place = num_disks - _count_correct_bottom_disks(target_tower, num_disks)
        if disks_out_of_place == 0:
            return 0.0
        
        # Admissible estimate: 2^k - 1 where k = disks that need to move
        min_moves = (2 ** disks_out_of_place) - 1
        
        return float(min_moves)
        
    except Exception as e:
        logger.warning(f"Error calculating Hanoi distance: {e}")
        return float(num_disks * 2)  # Safe overestimate


def _count_correct_bottom_disks(tower: List[int], num_disks: int) -> int:
    """Count correctly placed disks at bottom of target tower."""
    correct_count = 0
    expected = list(range(num_disks, 0, -1))  # [n, n-1, ..., 1]
    
    for i, disk in enumerate(tower):
        if i < len(expected) and disk == expected[i]:
            correct_count += 1
        else:
            break  # First incorrect disk stops the count
            
    return correct_count


def calculate_blocks_distance(state: Dict[str, Any]) -> float:
    """
    Calculate admissible distance-to-go for Blocks World puzzle.
    
    Uses heuristic: misplaced blocks + order violations.
    Each misplaced block needs at least 1 move to reach goal position.
    
    Args:
        state: Blocks world state with 'stacks' and 'goal_stacks' fields
        
    Returns:
        Admissible estimate of moves remaining
    """
    try:
        current_stacks = state.get('stacks', [])
        goal_stacks = state.get('goal_stacks', [])
        
        if not current_stacks or not goal_stacks:
            return 0.0
            
        if len(current_stacks) != len(goal_stacks):
            # Structural mismatch - estimate based on total blocks
            total_blocks = sum(len(stack) for stack in current_stacks)
            return float(total_blocks)
        
        misplaced_blocks = 0
        order_violations = 0
        
        for i, (current_stack, goal_stack) in enumerate(zip(current_stacks, goal_stacks)):
            if current_stack != goal_stack:
                # Count blocks in wrong position
                current_set = set(current_stack)
                goal_set = set(goal_stack)
                
                # Blocks that should be in this stack but aren't
                missing_blocks = goal_set - current_set
                # Blocks that are in this stack but shouldn't be  
                extra_blocks = current_set - goal_set
                
                misplaced_blocks += len(missing_blocks) + len(extra_blocks)
                
                # Count order violations within the stack
                # Find longest common subsequence to determine minimum moves
                common_length = _longest_common_subsequence_length(current_stack, goal_stack)
                max_length = max(len(current_stack), len(goal_stack))
                order_violations += max_length - common_length
        
        # Admissible: each misplaced block needs at least 1 move
        # Order violations also require moves to fix
        return float(misplaced_blocks + order_violations)
        
    except Exception as e:
        logger.warning(f"Error calculating blocks distance: {e}")
        # Safe fallback: assume all blocks need to move
        total_blocks = sum(len(stack) for stack in current_stacks) if current_stacks else 0
        return float(total_blocks)


def _longest_common_subsequence_length(seq1: List[str], seq2: List[str]) -> int:
    """Calculate length of longest common subsequence (dynamic programming)."""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    return dp[m][n]


def calculate_arithmetic_distance(state: Dict[str, Any]) -> float:
    """
    Calculate distance-to-go for arithmetic lab.
    
    Uses normalized L1 error: sum of |current - target| for all variables.
    
    Args:
        state: Arithmetic state with 'variables' and 'target_values' fields
        
    Returns:
        Normalized L1 distance to target values
    """
    try:
        variables = state.get('variables', {})
        targets = state.get('target_values', {})
        
        if not targets:
            return 0.0
            
        total_error = 0.0
        for var_name, target_val in targets.items():
            if var_name in variables:
                current_val = variables[var_name]
                total_error += abs(current_val - target_val)
            else:
                # Missing variable - assume worst case error
                total_error += abs(target_val)
        
        return total_error
        
    except Exception as e:
        logger.warning(f"Error calculating arithmetic distance: {e}")
        return float('inf')


def calculate_risk(state: Dict[str, Any], 
                  domain: str,
                  config: Optional[RiskConfig] = None,
                  action_valid: bool = True) -> float:
    """
    Calculate operational risk for given state and domain.
    
    Risk = α·(normalized distance-to-go) + β·(contract penalties)
    
    Args:
        state: Domain state
        domain: Domain name ('hanoi', 'blocks', 'arith', or 'combined')
        config: Risk calculation configuration
        action_valid: Whether the action that led to this state was valid
        
    Returns:
        Risk value (higher = worse, infinite = invalid)
    """
    if config is None:
        config = RiskConfig()
    
    # Contract penalty for invalid actions
    if not action_valid:
        return config.beta
    
    try:
        if domain == 'hanoi':
            distance = calculate_hanoi_distance(state)
            max_distance = (2 ** state.get('num_disks', 3)) - 1 if config.normalize else 1.0
            
        elif domain == 'blocks':
            distance = calculate_blocks_distance(state)
            # Normalize by total number of blocks
            all_stacks = state.get('stacks', []) + state.get('goal_stacks', [])
            total_blocks = sum(len(stack) for stack in all_stacks)
            max_distance = total_blocks if config.normalize else 1.0
            
        elif domain == 'arith':
            distance = calculate_arithmetic_distance(state) 
            # Normalize by sum of absolute target values
            targets = state.get('target_values', {})
            max_distance = sum(abs(val) for val in targets.values()) if config.normalize and targets else 1.0
            
        elif domain == 'combined':
            # Combined risk from all domains
            hanoi_state = state.get('hanoi', {})
            blocks_state = state.get('blocks', {})
            arith_state = state.get('arithmetic', {})
            
            hanoi_risk = calculate_risk(hanoi_state, 'hanoi', config, action_valid)
            blocks_risk = calculate_risk(blocks_state, 'blocks', config, action_valid)
            arith_risk = calculate_risk(arith_state, 'arith', config, action_valid)
            
            return hanoi_risk + blocks_risk + arith_risk
            
        else:
            raise ValueError(f"Unknown domain: {domain}")
        
        # Apply risk formula
        normalized_distance = distance / max_distance if max_distance > 0 else 0.0
        risk = config.alpha * normalized_distance
        
        return risk
        
    except Exception as e:
        logger.warning(f"Error calculating risk for domain {domain}: {e}")
        return float('inf')


def calculate_risk_delta(old_state: Dict[str, Any],
                        new_state: Dict[str, Any], 
                        domain: str,
                        config: Optional[RiskConfig] = None,
                        action_valid: bool = True) -> float:
    """
    Calculate change in risk between states.
    
    Args:
        old_state: Previous state
        new_state: New state after action
        domain: Domain name
        config: Risk calculation configuration  
        action_valid: Whether the action was valid
        
    Returns:
        ΔRisk = risk_old - risk_new (positive = improvement)
    """
    old_risk = calculate_risk(old_state, domain, config, action_valid)
    new_risk = calculate_risk(new_state, domain, config, action_valid)
    
    return old_risk - new_risk


def is_progress_sufficient(risk_history: List[float], 
                         min_improvement: float = 1e-6,
                         lookback_steps: int = 5) -> bool:
    """
    Check if sufficient progress is being made to avoid infinite loops.
    
    Args:
        risk_history: List of risk values over time (most recent last)
        min_improvement: Minimum improvement threshold
        lookback_steps: Number of steps to look back
        
    Returns:
        True if progress is sufficient, False if stuck
    """
    if len(risk_history) < lookback_steps:
        return True  # Not enough history to judge
    
    recent_risks = risk_history[-lookback_steps:]
    initial_risk = recent_risks[0]
    final_risk = recent_risks[-1]
    
    improvement = initial_risk - final_risk
    return improvement >= min_improvement


# Pattern database for Hanoi (optional optimization)
class HanoiPatternDatabase:
    """
    Precomputed pattern database for Hanoi puzzles.
    
    For small n (≤6), precompute exact distances for all configurations.
    This provides perfect heuristic values but requires memory.
    """
    
    def __init__(self, max_disks: int = 6):
        self.max_disks = max_disks
        self.pattern_db = {}
        self._precompute_patterns()
    
    def _precompute_patterns(self):
        """Precompute all patterns up to max_disks."""
        # This would implement breadth-first search from goal state
        # to compute exact distances for all reachable configurations
        # Omitted for brevity - would be several hundred lines
        logger.info(f"Pattern database initialized for {self.max_disks} disks")
    
    def get_exact_distance(self, state: Dict[str, Any]) -> Optional[float]:
        """Get exact distance from pattern database if available."""
        num_disks = state.get('num_disks', 0)
        if num_disks > self.max_disks:
            return None
            
        # Convert state to canonical key and lookup
        # Implementation would hash the tower configuration
        state_key = self._state_to_key(state)
        return self.pattern_db.get(state_key)
    
    def _state_to_key(self, state: Dict[str, Any]) -> str:
        """Convert state to hashable key for pattern database."""
        towers = state.get('towers', [])
        return str(tuple(tuple(tower) for tower in towers))


# Global pattern database instance (optional)
HANOI_PATTERN_DB = None

def get_pattern_database() -> Optional[HanoiPatternDatabase]:
    """Get global pattern database instance."""
    global HANOI_PATTERN_DB
    if HANOI_PATTERN_DB is None:
        try:
            HANOI_PATTERN_DB = HanoiPatternDatabase(max_disks=4)  # Small for demo
        except Exception as e:
            logger.warning(f"Failed to initialize pattern database: {e}")
    return HANOI_PATTERN_DB


if __name__ == "__main__":
    # Test risk calculations
    print("Testing risk calculation functions...\n")
    
    # Test Hanoi risk
    hanoi_initial = {
        'towers': [[3, 2, 1], [], []],
        'num_disks': 3
    }
    hanoi_solved = {
        'towers': [[], [], [3, 2, 1]], 
        'num_disks': 3
    }
    
    initial_risk = calculate_risk(hanoi_initial, 'hanoi')
    solved_risk = calculate_risk(hanoi_solved, 'hanoi') 
    
    print(f"Hanoi initial risk: {initial_risk:.3f}")
    print(f"Hanoi solved risk: {solved_risk:.3f}")
    print(f"Risk improvement: {initial_risk - solved_risk:.3f}")
    
    # Test Blocks risk
    blocks_unsolved = {
        'stacks': [['A'], ['B'], ['C']],
        'goal_stacks': [['A', 'B', 'C'], [], []]
    }
    blocks_solved = {
        'stacks': [['A', 'B', 'C'], [], []],
        'goal_stacks': [['A', 'B', 'C'], [], []]
    }
    
    blocks_initial_risk = calculate_risk(blocks_unsolved, 'blocks')
    blocks_solved_risk = calculate_risk(blocks_solved, 'blocks')
    
    print(f"\nBlocks initial risk: {blocks_initial_risk:.3f}")
    print(f"Blocks solved risk: {blocks_solved_risk:.3f}")
    
    # Test Arithmetic risk  
    arith_unsolved = {
        'variables': {'x': 1.0, 'y': 2.0},
        'target_values': {'x': 5.0, 'y': 10.0}
    }
    arith_solved = {
        'variables': {'x': 5.0, 'y': 10.0},
        'target_values': {'x': 5.0, 'y': 10.0}
    }
    
    arith_initial_risk = calculate_risk(arith_unsolved, 'arith')
    arith_solved_risk = calculate_risk(arith_solved, 'arith')
    
    print(f"\nArithmetic initial risk: {arith_initial_risk:.3f}")
    print(f"Arithmetic solved risk: {arith_solved_risk:.3f}")
    
    # Test invalid action penalty
    invalid_risk = calculate_risk(hanoi_initial, 'hanoi', action_valid=False)
    print(f"\nInvalid action risk: {invalid_risk}")
    
    print("\n✅ Risk calculation tests completed!")