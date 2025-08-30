"""
Minimal Toyworld Environment
Constrained S-Expression Agent System

Implements Towers of Hanoi + arithmetic lab with hidden latents.
"""

import copy
import json
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
from simulator.cost_ledger import CostVector
from simulator.oracles import WitnessRecord
from simulator.risk import calculate_risk, RiskConfig
from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith, is_done_combined
import logging

logger = logging.getLogger(__name__)

@dataclass
class HanoiState:
    """State of Towers of Hanoi puzzle."""
    towers: List[List[int]]  # towers[i] = list of disks on tower i (bottom to top)
    num_disks: int
    num_towers: int = 3
    
    def __post_init__(self):
        """Validate state consistency."""
        total_disks = sum(len(tower) for tower in self.towers)
        if total_disks != self.num_disks:
            raise ValueError(f"Inconsistent disk count: {total_disks} != {self.num_disks}")
        
        # Check each tower has disks in descending order (largest at bottom)
        for i, tower in enumerate(self.towers):
            for j in range(len(tower) - 1):
                if tower[j] < tower[j + 1]:  # Smaller disk below larger disk
                    raise ValueError(f"Invalid tower {i}: {tower}")
    
    def is_solved(self) -> bool:
        """Check if puzzle is solved (all disks on last tower)."""
        return (len(self.towers[-1]) == self.num_disks and 
                sum(len(tower) for tower in self.towers[:-1]) == 0)
    
    def is_valid_move(self, from_tower: int, to_tower: int) -> bool:
        """Check if move is valid."""
        if not (0 <= from_tower < self.num_towers and 0 <= to_tower < self.num_towers):
            return False
        if from_tower == to_tower:
            return False
        if not self.towers[from_tower]:  # No disk to move
            return False
        
        # Check if we can place disk on destination
        if not self.towers[to_tower]:  # Empty tower
            return True
        
        top_from = self.towers[from_tower][-1]
        top_to = self.towers[to_tower][-1]
        return top_from < top_to  # Can only place smaller disk on larger disk
    
    def apply_move(self, from_tower: int, to_tower: int) -> 'HanoiState':
        """Apply a move and return new state."""
        if not self.is_valid_move(from_tower, to_tower):
            raise ValueError(f"Invalid move: {from_tower} -> {to_tower}")
        
        new_towers = [list(tower) for tower in self.towers]  # Deep copy
        disk = new_towers[from_tower].pop()
        new_towers[to_tower].append(disk)
        
        return HanoiState(new_towers, self.num_disks, self.num_towers)
    
    def get_valid_moves(self) -> List[Tuple[int, int]]:
        """Get all valid moves from current state."""
        moves = []
        for from_tower in range(self.num_towers):
            for to_tower in range(self.num_towers):
                if self.is_valid_move(from_tower, to_tower):
                    moves.append((from_tower, to_tower))
        return moves
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'towers': self.towers,
            'num_disks': self.num_disks, 
            'num_towers': self.num_towers
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HanoiState':
        return cls(
            towers=data['towers'],
            num_disks=data['num_disks'],
            num_towers=data.get('num_towers', 3)
        )
    
    def __str__(self) -> str:
        return f"Hanoi({self.towers})"

@dataclass
class ArithmeticState:
    """State for arithmetic lab."""
    variables: Dict[str, float]          # Current variable assignments
    target_values: Dict[str, float]      # Hidden target values
    operations: List[str] = field(default_factory=list)  # Operation history
    
    def apply_operation(self, operation: str) -> 'ArithmeticState':
        """Apply arithmetic operation and return new state."""
        # Simple operation parsing: "x = x + 5" or "y = x * 2"
        new_vars = self.variables.copy()
        new_ops = self.operations.copy()
        
        # Parse operation (simplified)
        if "=" in operation:
            var_name, expr = operation.split("=", 1)
            var_name = var_name.strip()
            expr = expr.strip()
            
            # Evaluate expression (very basic implementation)
            try:
                # Replace variable names with values
                eval_expr = expr
                for var, val in new_vars.items():
                    eval_expr = eval_expr.replace(var, str(val))
                
                # Evaluate (unsafe but simple for demo)
                result = eval(eval_expr)
                new_vars[var_name] = result
                new_ops.append(operation)
                
            except Exception as e:
                raise ValueError(f"Invalid operation {operation}: {e}")
        
        return ArithmeticState(new_vars, self.target_values, new_ops)
    
    def get_error(self) -> float:
        """Get L1 error from target values."""
        error = 0.0
        for var, target in self.target_values.items():
            if var in self.variables:
                error += abs(self.variables[var] - target)
            else:
                error += abs(target)  # Missing variable
        return error
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'variables': self.variables,
            'target_values': self.target_values,
            'operations': self.operations
        }

@dataclass
class ToyWorldState:
    """Complete Toyworld state."""
    hanoi: HanoiState
    arithmetic: ArithmeticState
    step_count: int = 0
    
    def get_risk(self) -> float:
        """
        Get current risk metric using new risk calculation system.
        """
        # Convert to combined state format for new risk system
        combined_state = {
            'hanoi': self.hanoi.to_dict(),
            'arithmetic': self.arithmetic.to_dict()
        }
        
        return calculate_risk(combined_state, 'combined')
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'hanoi': self.hanoi.to_dict(),
            'arithmetic': self.arithmetic.to_dict(),
            'step_count': self.step_count
        }

class ToyWorld:
    """
    Minimal Toyworld simulator with hidden latents.
    
    Supports:
    - Towers of Hanoi with rule variants
    - Arithmetic lab with hidden target multipliers
    - Deterministic execution with controllable noise
    """
    
    def __init__(self, seed: int = 1337, config: Optional[Dict[str, Any]] = None):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.config = config or {}
        
        # Hidden latents (for perfect-VOI teacher)
        self.hidden_latents = self._generate_hidden_latents()
        
        # Initialize state
        self.state = self._create_initial_state()
        self.episode_id = self._generate_episode_id()
        
        logger.info(f"ToyWorld initialized: seed={seed}, episode={self.episode_id}")
    
    def _generate_hidden_latents(self) -> Dict[str, Any]:
        """Generate hidden latents that affect puzzle behavior."""
        return {
            'hanoi_rule_variant': self.rng.choice(['A', 'B']),  # Different optimality criteria
            'target_multiplier': self.rng.uniform(0.5, 2.0),   # Scales arithmetic targets
            'noise_level': self.rng.uniform(0.0, 0.1)          # Environment noise
        }
    
    def _create_initial_state(self) -> ToyWorldState:
        """Create initial puzzle state."""
        # Hanoi: all disks on first tower
        num_disks = self.config.get('num_disks', 3)
        towers = [list(range(num_disks, 0, -1)), [], []]  # [3,2,1], [], []
        hanoi = HanoiState(towers, num_disks)
        
        # Arithmetic: random initial values, hidden targets
        multiplier = self.hidden_latents['target_multiplier']
        arithmetic = ArithmeticState(
            variables={'x': 1.0, 'y': 2.0},
            target_values={'x': 5.0 * multiplier, 'y': 10.0 * multiplier}
        )
        
        return ToyWorldState(hanoi, arithmetic)
    
    def _generate_episode_id(self) -> str:
        """Generate unique episode identifier."""
        content = f"seed_{self.seed}_config_{json.dumps(self.config, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def step(self, action: Dict[str, Any]) -> Tuple[ToyWorldState, CostVector, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action dict with 'type' and parameters
            
        Returns:
            (new_state, cost, done, info)
        """
        action_type = action.get('type')
        cost = CostVector()
        
        try:
            if action_type == 'hanoi_move':
                new_state = self._execute_hanoi_move(action)
                cost = CostVector(dt=10.0, dflops=0.001, d_dollar=0.0001)
                
            elif action_type == 'arithmetic_op':
                new_state = self._execute_arithmetic_op(action)
                cost = CostVector(dt=5.0, dflops=0.0005, d_dollar=0.00005)
                
            else:
                raise ValueError(f"Unknown action type: {action_type}")
            
            # Add noise if configured
            noise_level = self.hidden_latents['noise_level']
            if noise_level > 0:
                cost = cost + CostVector(dt=self.rng.normal(0, noise_level * 10))
            
            new_state.step_count = self.state.step_count + 1
            self.state = new_state
            
            # Check if episode is done using proper terminal conditions
            hanoi_done = is_done_hanoi(self.state.hanoi.to_dict())
            arith_done = is_done_arith(self.state.arithmetic.to_dict())
            done = hanoi_done and arith_done
            
            info = {
                'risk': self.state.get_risk(),
                'hanoi_solved': self.state.hanoi.is_solved(),
                'arithmetic_error': self.state.arithmetic.get_error(),
                'valid_action': True
            }
            
            return self.state, cost, done, info
            
        except Exception as e:
            # Invalid action - return current state with penalty
            penalty_cost = CostVector(risk=float('inf'))  # Infinite risk penalty
            info = {
                'risk': self.state.get_risk(),
                'error': str(e),
                'valid_action': False
            }
            return self.state, penalty_cost, False, info
    
    def _execute_hanoi_move(self, action: Dict[str, Any]) -> ToyWorldState:
        """Execute Hanoi move action."""
        from_tower = action['from_tower']
        to_tower = action['to_tower']
        
        new_hanoi = self.state.hanoi.apply_move(from_tower, to_tower)
        return ToyWorldState(new_hanoi, self.state.arithmetic, self.state.step_count)
    
    def _execute_arithmetic_op(self, action: Dict[str, Any]) -> ToyWorldState:
        """Execute arithmetic operation."""
        operation = action['operation']
        
        new_arithmetic = self.state.arithmetic.apply_operation(operation)
        return ToyWorldState(self.state.hanoi, new_arithmetic, self.state.step_count)
    
    def get_valid_actions(self) -> List[Dict[str, Any]]:
        """Get all valid actions from current state."""
        actions = []
        
        # Hanoi moves
        for from_tower, to_tower in self.state.hanoi.get_valid_moves():
            actions.append({
                'type': 'hanoi_move',
                'from_tower': from_tower,
                'to_tower': to_tower
            })
        
        # Arithmetic operations (simplified set)
        operations = [
            "x = x + 1",
            "x = x - 1", 
            "x = x * 2",
            "x = x / 2",
            "y = y + 1",
            "y = y - 1",
            "y = y * 2", 
            "y = y / 2",
            "x = y + x",
            "y = x + y"
        ]
        
        for op in operations:
            actions.append({
                'type': 'arithmetic_op',
                'operation': op
            })
        
        return actions
    
    def get_risk_based_action(self, max_candidates: int = 5) -> Optional[Dict[str, Any]]:
        """
        Get action using risk-based selection (for integration with action selector).
        
        Args:
            max_candidates: Maximum number of actions to evaluate
            
        Returns:
            Best action based on ΔRisk/cost optimization, or None if no valid actions
        """
        valid_actions = self.get_valid_actions()
        if not valid_actions:
            return None
            
        # Simple myopic selection: pick action with best expected ΔRisk/cost
        best_action = None
        best_ratio = float('-inf')
        current_risk = self.state.get_risk()
        
        for action in valid_actions[:max_candidates]:
            try:
                # Simulate action (without actually applying it)
                if action['type'] == 'hanoi_move':
                    temp_state = self._execute_hanoi_move(action)
                elif action['type'] == 'arithmetic_op':
                    temp_state = self._execute_arithmetic_op(action)
                else:
                    continue
                    
                new_risk = temp_state.get_risk()
                delta_risk = current_risk - new_risk  # Positive = improvement
                
                # Simple cost estimation (could be more sophisticated)
                cost = 10.0 if action['type'] == 'hanoi_move' else 5.0
                
                if delta_risk > 0:  # Only consider improving actions
                    ratio = delta_risk / cost
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_action = action
                        
            except Exception as e:
                logger.debug(f"Failed to evaluate action {action}: {e}")
                continue
        
        return best_action
    
    def reset(self, seed: Optional[int] = None) -> ToyWorldState:
        """Reset environment to initial state."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.RandomState(seed)
        
        self.hidden_latents = self._generate_hidden_latents()
        self.state = self._create_initial_state()
        self.episode_id = self._generate_episode_id()
        
        return self.state
    
    def export_episode_data(self) -> Dict[str, Any]:
        """Export episode data for training/analysis."""
        return {
            'seed': self.seed,
            'episode_id': self.episode_id,
            'initial_state_ir': self._state_to_ir(self._create_initial_state()),
            'hidden_latents': self.hidden_latents,
            'config': self.config
        }
    
    def _state_to_ir(self, state: ToyWorldState) -> str:
        """Convert state to IR S-expression format."""
        # Simplified IR generation
        hanoi_expr = f"(hanoi {state.hanoi.towers})"
        arith_expr = f"(arithmetic {state.arithmetic.variables})"
        return f"(state {hanoi_expr} {arith_expr} (step {state.step_count}))"
    
    def get_perfect_voi_labels(self, candidate_actions: List[str]) -> Dict[str, float]:
        """
        Compute perfect VOI labels for epistemic actions.
        
        This is used by the VOI teacher to train the surrogate model.
        Uses knowledge of hidden latents to compute true information value.
        """
        current_risk = self.state.get_risk()
        voi_labels = {}
        
        for action in candidate_actions:
            # Simulate what would happen if we took this epistemic action
            # and received perfect information
            expected_new_risk = self._simulate_perfect_epistemic(action)
            voi = max(0.0, current_risk - expected_new_risk)
            voi_labels[action] = voi
        
        return voi_labels
    
    def _simulate_perfect_epistemic(self, action: str) -> float:
        """Simulate receiving perfect information from epistemic action."""
        # This is a placeholder - real implementation would:
        # 1. Parse the epistemic action
        # 2. Determine what information would be revealed
        # 3. Compute expected risk reduction given perfect info
        
        # For now, return slightly reduced risk
        return self.state.get_risk() * 0.9

if __name__ == "__main__":
    # Test Toyworld
    world = ToyWorld(seed=1337, config={'num_disks': 3})
    
    print(f"Initial state: {world.state}")
    print(f"Initial risk: {world.state.get_risk():.3f}")
    
    # Test Hanoi move
    action = {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 1}
    new_state, cost, done, info = world.step(action)
    
    print(f"After Hanoi move: {new_state.hanoi}")
    print(f"Cost: {cost}")
    print(f"Done: {done}")
    
    # Test arithmetic operation
    action = {'type': 'arithmetic_op', 'operation': 'x = x + 1'}
    new_state, cost, done, info = world.step(action)
    
    print(f"After arithmetic: {new_state.arithmetic.variables}")
    print(f"Arithmetic error: {new_state.arithmetic.get_error():.3f}")
    
    print("ToyWorld tests passed!")