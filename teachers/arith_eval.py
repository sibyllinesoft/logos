"""
Arithmetic Lab Evaluator
Constrained S-Expression Agent System

Direct evaluator / shortest program synthesis for arithmetic lab.
Finds optimal sequence of operations to reach target values.
"""

import logging
import math
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
from simulator.terminals import is_done_arith

logger = logging.getLogger(__name__)


@dataclass
class ArithmeticMove:
    """Represents a single arithmetic operation."""
    operation: str
    step_number: int
    expected_result: Optional[Dict[str, float]] = None
    
    def to_action(self) -> Dict[str, Any]:
        """Convert to action format."""
        return {
            'type': 'arithmetic_op',
            'operation': self.operation
        }
    
    def __str__(self) -> str:
        return f"Execute: {self.operation}"


class ArithmeticEvaluator:
    """
    Direct evaluator for arithmetic lab problems.
    
    Uses bounded search over operation sequences to find shortest path
    to target values. Includes basic program synthesis capabilities.
    """
    
    def __init__(self, max_operations: int = 20, max_depth: int = 10):
        self.max_operations = max_operations
        self.max_depth = max_depth
        
        # Basic operation templates
        self.operation_templates = [
            # Basic arithmetic
            "{var} = {var} + {const}",
            "{var} = {var} - {const}", 
            "{var} = {var} * {const}",
            "{var} = {var} / {const}",
            
            # Variable operations
            "{var1} = {var1} + {var2}",
            "{var1} = {var1} - {var2}",
            "{var1} = {var1} * {var2}",
            "{var1} = {var1} / {var2}",
            
            # Assignment operations
            "{var1} = {var2}",
            "{var1} = {var2} + {const}",
            "{var1} = {var2} - {const}",
            "{var1} = {var2} * {const}",
            "{var1} = {var2} / {const}",
        ]
        
        # Common constants to try
        self.constants = [0, 1, 2, 3, 4, 5, 10, 0.5, -1, -2]
        
    def solve(self, 
              initial_variables: Dict[str, float],
              target_variables: Dict[str, float],
              epsilon: float = 1e-6) -> List[ArithmeticMove]:
        """
        Find optimal sequence of operations to reach targets.
        
        Args:
            initial_variables: Starting variable values
            target_variables: Target variable values  
            epsilon: Tolerance for reaching targets
            
        Returns:
            List of operations to reach targets
        """
        if not target_variables:
            return []
            
        # Check if already solved
        state_dict = {
            'variables': initial_variables,
            'target_values': target_variables
        }
        if is_done_arith(state_dict, epsilon):
            return []
        
        logger.info(f"Solving arithmetic problem: {initial_variables} -> {target_variables}")
        
        # Try direct solutions first
        direct_solution = self._try_direct_solutions(initial_variables, target_variables, epsilon)
        if direct_solution:
            logger.info(f"Found direct solution with {len(direct_solution)} operations")
            return direct_solution
        
        # Use bounded search for more complex problems
        search_solution = self._bounded_search(initial_variables, target_variables, epsilon)
        if search_solution:
            logger.info(f"Found search solution with {len(search_solution)} operations")
            return search_solution
        
        logger.warning("No solution found within operation limits")
        return []
    
    def _try_direct_solutions(self, 
                             initial_vars: Dict[str, float],
                             target_vars: Dict[str, float], 
                             epsilon: float) -> List[ArithmeticMove]:
        """Try simple direct transformations for each variable."""
        moves = []
        current_vars = initial_vars.copy()
        
        for var_name, target_value in target_vars.items():
            if var_name not in current_vars:
                # Variable doesn't exist - try to create it
                move = self._create_variable(var_name, target_value, current_vars)
                if move:
                    current_vars = self._apply_operation(move.operation, current_vars)
                    moves.append(move)
                continue
            
            current_value = current_vars[var_name]
            
            # Skip if already close enough
            if abs(current_value - target_value) <= epsilon:
                continue
                
            # Try direct transformations
            direct_move = self._find_direct_transformation(
                var_name, current_value, target_value, current_vars
            )
            
            if direct_move:
                current_vars = self._apply_operation(direct_move.operation, current_vars)
                moves.append(direct_move)
            else:
                # Direct transformation failed - will need search
                return []
        
        # Check if all targets reached
        final_state = {
            'variables': current_vars,
            'target_values': target_vars
        }
        
        if is_done_arith(final_state, epsilon):
            # Update step numbers
            for i, move in enumerate(moves):
                move.step_number = i
            return moves
        
        return []
    
    def _find_direct_transformation(self, 
                                   var_name: str, 
                                   current: float, 
                                   target: float,
                                   context_vars: Dict[str, float]) -> Optional[ArithmeticMove]:
        """Find direct transformation from current to target value."""
        
        # Try simple arithmetic operations
        candidates = []
        
        # Addition/subtraction
        diff = target - current
        if abs(diff) < 1000:  # Reasonable difference
            if diff > 0:
                candidates.append(f"{var_name} = {var_name} + {diff}")
            else:
                candidates.append(f"{var_name} = {var_name} - {abs(diff)}")
        
        # Multiplication
        if current != 0:
            ratio = target / current
            if 0.001 < ratio < 1000 and ratio != 1:  # Reasonable ratio
                candidates.append(f"{var_name} = {var_name} * {ratio}")
        
        # Division
        if current != 0 and target != 0:
            divisor = current / target
            if 0.001 < divisor < 1000 and divisor != 1:
                candidates.append(f"{var_name} = {var_name} / {divisor}")
        
        # Assignment from another variable
        for other_var, other_value in context_vars.items():
            if other_var != var_name and abs(other_value - target) < 1e-6:
                candidates.append(f"{var_name} = {other_var}")
        
        # Try first valid candidate
        for operation in candidates:
            try:
                # Test the operation
                test_vars = context_vars.copy()
                new_vars = self._apply_operation(operation, test_vars)
                
                if var_name in new_vars and abs(new_vars[var_name] - target) < 1e-6:
                    return ArithmeticMove(operation, 0)
                    
            except Exception as e:
                logger.debug(f"Operation {operation} failed: {e}")
                continue
        
        return None
    
    def _create_variable(self, 
                        var_name: str, 
                        target_value: float,
                        context_vars: Dict[str, float]) -> Optional[ArithmeticMove]:
        """Create new variable with target value."""
        
        # Try assignment from existing variable
        for other_var, other_value in context_vars.items():
            if abs(other_value - target_value) < 1e-6:
                return ArithmeticMove(f"{var_name} = {other_var}", 0)
        
        # Try creating from constant
        operation = f"{var_name} = {target_value}"
        try:
            # Test the operation
            test_vars = context_vars.copy()
            new_vars = self._apply_operation(operation, test_vars)
            
            if var_name in new_vars and abs(new_vars[var_name] - target_value) < 1e-6:
                return ArithmeticMove(operation, 0)
                
        except Exception as e:
            logger.debug(f"Variable creation {operation} failed: {e}")
        
        return None
    
    def _bounded_search(self, 
                       initial_vars: Dict[str, float],
                       target_vars: Dict[str, float],
                       epsilon: float) -> List[ArithmeticMove]:
        """Use bounded breadth-first search to find solution."""
        
        from collections import deque
        
        # State: (variables_dict, operations_list)
        queue = deque([(initial_vars, [])])
        visited: Set[str] = set()
        
        max_iterations = 10000
        iterations = 0
        
        while queue and iterations < max_iterations:
            current_vars, operations = queue.popleft()
            iterations += 1
            
            # Create state key for duplicate detection
            state_key = self._state_key(current_vars)
            if state_key in visited:
                continue
            visited.add(state_key)
            
            # Check if solved
            state_dict = {
                'variables': current_vars,
                'target_values': target_vars
            }
            if is_done_arith(state_dict, epsilon):
                # Convert to ArithmeticMove objects
                moves = []
                for i, op in enumerate(operations):
                    moves.append(ArithmeticMove(op, i))
                return moves
            
            # Don't expand if too deep
            if len(operations) >= self.max_depth:
                continue
            
            # Generate successor states
            for operation in self._generate_operations(current_vars):
                try:
                    new_vars = self._apply_operation(operation, current_vars)
                    new_operations = operations + [operation]
                    
                    # Add to queue if promising
                    if self._is_promising(new_vars, target_vars, current_vars):
                        queue.append((new_vars, new_operations))
                        
                except Exception:
                    continue
        
        logger.warning(f"Search terminated after {iterations} iterations without solution")
        return []
    
    def _generate_operations(self, variables: Dict[str, float]) -> List[str]:
        """Generate candidate operations from current state."""
        operations = []
        var_names = list(variables.keys())
        
        for var in var_names:
            # Arithmetic with constants
            for const in self.constants:
                if const != 0:
                    operations.extend([
                        f"{var} = {var} + {const}",
                        f"{var} = {var} - {const}",
                        f"{var} = {var} * {const}",
                    ])
                    if const != 0:
                        operations.append(f"{var} = {var} / {const}")
            
            # Operations with other variables
            for other_var in var_names:
                if var != other_var:
                    operations.extend([
                        f"{var} = {var} + {other_var}",
                        f"{var} = {var} - {other_var}",
                        f"{var} = {var} * {other_var}",
                        f"{var} = {other_var}",  # Assignment
                    ])
                    if variables[other_var] != 0:
                        operations.append(f"{var} = {var} / {other_var}")
        
        return operations[:50]  # Limit to prevent explosion
    
    def _apply_operation(self, operation: str, variables: Dict[str, float]) -> Dict[str, float]:
        """Apply an operation and return new variable state."""
        new_vars = variables.copy()
        
        try:
            # Simple operation parsing: "var = expression"
            if "=" in operation:
                var_name, expr = operation.split("=", 1)
                var_name = var_name.strip()
                expr = expr.strip()
                
                # Replace variable names with values
                eval_expr = expr
                for var, val in new_vars.items():
                    eval_expr = eval_expr.replace(var, str(val))
                
                # Evaluate expression
                result = eval(eval_expr)
                new_vars[var_name] = float(result)
                
        except Exception as e:
            raise ValueError(f"Failed to apply operation '{operation}': {e}")
        
        return new_vars
    
    def _state_key(self, variables: Dict[str, float]) -> str:
        """Generate key for state deduplication."""
        # Round to avoid floating point precision issues
        rounded = {k: round(v, 6) for k, v in sorted(variables.items())}
        return str(rounded)
    
    def _is_promising(self, 
                     new_vars: Dict[str, float], 
                     targets: Dict[str, float],
                     old_vars: Dict[str, float]) -> bool:
        """Check if new state is promising (basic pruning)."""
        
        # Calculate distance to targets
        new_distance = 0.0
        old_distance = 0.0
        
        for var, target in targets.items():
            if var in new_vars:
                new_distance += abs(new_vars[var] - target)
            else:
                new_distance += abs(target)  # Missing variable
                
            if var in old_vars:
                old_distance += abs(old_vars[var] - target)
            else:
                old_distance += abs(target)
        
        # Prefer states that get closer to targets
        return new_distance <= old_distance * 1.1  # Allow small increases


def solve_arithmetic_optimal(state_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Convenience function to solve arithmetic lab optimally.
    
    Args:
        state_dict: State with 'variables' and 'target_values' fields
        
    Returns:
        List of operations as action dictionaries
    """
    try:
        variables = state_dict.get('variables', {})
        targets = state_dict.get('target_values', {})
        
        if not targets:
            return []
            
        evaluator = ArithmeticEvaluator()
        moves = evaluator.solve(variables, targets)
        
        # Convert to action format
        actions = [move.to_action() for move in moves]
        
        logger.info(f"Generated {len(actions)} operations for arithmetic problem")
        return actions
        
    except Exception as e:
        logger.error(f"Failed to solve arithmetic problem: {e}")
        return []


if __name__ == "__main__":
    # Test arithmetic evaluator
    print("Testing ArithmeticEvaluator...")
    
    # Test case: simple transformations
    initial_vars = {'x': 1.0, 'y': 2.0}
    target_vars = {'x': 5.0, 'y': 10.0}
    
    evaluator = ArithmeticEvaluator()
    moves = evaluator.solve(initial_vars, target_vars)
    
    print(f"Solution for arithmetic problem: {len(moves)} operations")
    
    # Trace solution
    current_vars = initial_vars.copy()
    print(f"Initial: {current_vars}")
    
    for i, move in enumerate(moves):
        # Apply operation
        try:
            current_vars = evaluator._apply_operation(move.operation, current_vars)
            
            # Check progress
            distance = sum(abs(current_vars.get(var, 0) - target) 
                          for var, target in target_vars.items())
            
            print(f"Step {i+1}: {move} -> {current_vars} (distance: {distance:.6f})")
            
        except Exception as e:
            print(f"Error applying {move}: {e}")
            break
    
    # Check final state
    final_state = {
        'variables': current_vars,
        'target_values': target_vars
    }
    final_solved = is_done_arith(final_state)
    
    print(f"Final state solved: {final_solved}")
    
    if final_solved:
        print("✅ Arithmetic evaluator working correctly!")
    else:
        print("❌ Did not reach target values")
        
    # Test convenience function
    state_dict = {'variables': initial_vars, 'target_values': target_vars}
    actions = solve_arithmetic_optimal(state_dict)
    print(f"Convenience function returned {len(actions)} actions")
    
    print("✅ ArithmeticEvaluator test completed!")