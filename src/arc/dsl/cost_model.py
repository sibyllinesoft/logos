"""
Minimum Description Length (MDL) Cost Model for ARC Programs

This module implements cost estimation based on MDL principles to guide
program search towards compact, generalizable solutions. The cost model
balances program complexity with fit to training examples.
"""

from typing import List, Dict, Any, Optional
import math
import numpy as np
from .grammar import Operation, DSLType


class MDLCostModel:
    """
    Cost model based on Minimum Description Length principle.
    
    Total cost = Description length cost + Data cost
    - Description length: Cost of encoding the program
    - Data cost: Cost of encoding residual errors
    """
    
    def __init__(self, 
                 operation_costs: Optional[Dict[str, float]] = None,
                 type_costs: Optional[Dict[DSLType, float]] = None):
        """
        Initialize cost model with operation and type costs.
        
        Args:
            operation_costs: Cost per operation type
            type_costs: Cost per data type
        """
        # Default operation costs based on complexity
        self.operation_costs = operation_costs or {
            # Basic segmentation - low cost
            'segment': 1.0,
            'components': 1.0,
            
            # Property extraction - very low cost  
            'bbox': 0.5,
            'centroid': 0.5,
            'size': 0.5,
            
            # Selection operations - medium cost
            'argmax': 1.5,
            
            # Color operations - low cost
            'map_colors': 1.0,
            
            # Geometric transforms - medium cost
            'mirror': 1.5,
            'rotate': 1.5,
            'translate': 2.0,
            
            # Morphological operations - higher cost
            'grow': 2.5,
            'fill': 2.0,
            
            # Complex operations - high cost
            'compose': 3.0,
            'rle_encode': 2.0,
            'contour': 2.5,
        }
        
        # Type costs for encoding data
        self.type_costs = type_costs or {
            DSLType.GRID: 2.0,        # Grids are expensive to encode
            DSLType.OBJECT: 1.5,      # Objects moderately expensive
            DSLType.OBJECT_LIST: 2.5, # Lists of objects very expensive
            DSLType.COLOR: 0.5,       # Colors are cheap (3-4 bits)
            DSLType.BOOLEAN: 0.25,    # Booleans very cheap
            DSLType.INTEGER: 1.0,     # Integers moderate cost
            DSLType.COORDINATE: 1.0,  # Coordinates moderate cost
            DSLType.DIRECTION: 0.5,   # Directions cheap (few options)
            DSLType.PROGRAM: 5.0,     # Programs expensive to encode
        }
    
    def program_description_cost(self, operations: List[Operation]) -> float:
        """
        Calculate cost of encoding the program structure.
        
        Args:
            operations: List of operations in program
            
        Returns:
            Description cost in bits
        """
        if not operations:
            return 0.0
        
        total_cost = 0.0
        
        # Base cost for program structure
        total_cost += math.log2(len(operations) + 1)  # Length encoding
        
        # Cost for each operation
        for op in operations:
            # Operation type cost
            op_cost = self.operation_costs.get(op.name, 2.0)
            total_cost += op_cost
            
            # Parameter costs (for operations with parameters)
            total_cost += self._parameter_cost(op)
        
        # Composition complexity penalty
        if len(operations) > 1:
            total_cost += 0.5 * (len(operations) - 1)
        
        return total_cost
    
    def _parameter_cost(self, operation: Operation) -> float:
        """Calculate cost of encoding operation parameters."""
        cost = 0.0
        
        # Simple heuristic based on operation type
        if operation.name in ['rotate']:
            cost += 0.5  # Small cost for angle parameter
        elif operation.name in ['translate', 'grow']:
            cost += 1.0  # Medium cost for coordinate/count parameters  
        elif operation.name in ['map_colors']:
            cost += 2.0  # Higher cost for color mapping
        elif operation.name in ['compose']:
            cost += 1.5  # Cost for composition structure
        
        return cost
    
    def data_cost(self, predictions: List[np.ndarray], 
                  targets: List[np.ndarray]) -> float:
        """
        Calculate cost of encoding prediction errors.
        
        Args:
            predictions: Program outputs for training examples
            targets: Expected outputs
            
        Returns:
            Data cost in bits
        """
        if len(predictions) != len(targets):
            return float('inf')  # Mismatched lengths
        
        total_cost = 0.0
        
        for pred, target in zip(predictions, targets):
            total_cost += self._single_example_cost(pred, target)
        
        return total_cost
    
    def _single_example_cost(self, prediction: np.ndarray, 
                           target: np.ndarray) -> float:
        """Calculate cost for single training example."""
        if prediction.shape != target.shape:
            # Shape mismatch - very high cost
            return 100.0
        
        # Count incorrect pixels
        errors = np.sum(prediction != target)
        total_pixels = prediction.size
        
        if errors == 0:
            return 0.0  # Perfect match
        
        # Cost based on error rate and information content
        error_rate = errors / total_pixels
        
        # Higher cost for more errors, with information-theoretic basis
        if error_rate < 1.0:
            cost = -total_pixels * (
                error_rate * math.log2(error_rate + 1e-10) +
                (1 - error_rate) * math.log2(1 - error_rate + 1e-10)
            )
        else:
            cost = total_pixels * 10.0  # Very high cost for total mismatch
        
        return cost
    
    def total_cost(self, operations: List[Operation],
                   predictions: List[np.ndarray],
                   targets: List[np.ndarray],
                   alpha: float = 1.0) -> float:
        """
        Calculate total MDL cost combining description and data costs.
        
        Args:
            operations: Program operations
            predictions: Program outputs 
            targets: Expected outputs
            alpha: Balance between description and data costs
            
        Returns:
            Total MDL cost
        """
        desc_cost = self.program_description_cost(operations)
        data_cost = self.data_cost(predictions, targets)
        
        return alpha * desc_cost + data_cost
    
    def complexity_penalty(self, operations: List[Operation]) -> float:
        """
        Calculate complexity penalty to prefer simpler programs.
        
        Args:
            operations: Program operations
            
        Returns:
            Complexity penalty cost
        """
        if not operations:
            return 0.0
        
        # Length penalty
        length_penalty = 0.1 * len(operations) ** 2
        
        # Nesting penalty for composed operations
        nesting_penalty = 0.0
        for op in operations:
            if op.name == 'compose':
                nesting_penalty += 1.0
        
        # Diversity penalty - prefer programs using fewer unique operations
        unique_ops = len(set(op.name for op in operations))
        diversity_penalty = 0.2 * (len(operations) - unique_ops)
        
        return length_penalty + nesting_penalty + diversity_penalty
    
    def generalization_bonus(self, operations: List[Operation],
                           train_accuracy: float,
                           validation_accuracy: float) -> float:
        """
        Bonus for programs that generalize well.
        
        Args:
            operations: Program operations
            train_accuracy: Training accuracy (0-1)
            validation_accuracy: Validation accuracy (0-1) 
            
        Returns:
            Generalization bonus (negative cost)
        """
        if validation_accuracy <= 0:
            return 0.0
        
        # Bonus for consistent performance across train/validation
        consistency = 1.0 - abs(train_accuracy - validation_accuracy)
        generalization_bonus = -2.0 * consistency * validation_accuracy
        
        # Extra bonus for high validation accuracy
        if validation_accuracy > 0.8:
            generalization_bonus -= 1.0
        
        return generalization_bonus
    
    def compare_programs(self, prog1: List[Operation], prog2: List[Operation],
                        pred1: List[np.ndarray], pred2: List[np.ndarray],
                        targets: List[np.ndarray]) -> int:
        """
        Compare two programs by MDL cost.
        
        Args:
            prog1, prog2: Programs to compare
            pred1, pred2: Predictions from each program
            targets: Target outputs
            
        Returns:
            -1 if prog1 is better, 1 if prog2 is better, 0 if equal
        """
        cost1 = self.total_cost(prog1, pred1, targets)
        cost2 = self.total_cost(prog2, pred2, targets)
        
        if cost1 < cost2:
            return -1
        elif cost1 > cost2:
            return 1
        else:
            return 0


# Default global cost model instance
default_cost_model = MDLCostModel()


def estimate_program_cost(operations: List[Operation]) -> float:
    """
    Quick cost estimation for program using default model.
    
    Args:
        operations: Program operations
        
    Returns:
        Estimated cost
    """
    return default_cost_model.program_description_cost(operations)


def rank_programs_by_cost(programs: List[List[Operation]],
                         predictions: List[List[np.ndarray]], 
                         targets: List[np.ndarray]) -> List[int]:
    """
    Rank programs by MDL cost (lower is better).
    
    Args:
        programs: List of programs
        predictions: Predictions for each program
        targets: Target outputs
        
    Returns:
        List of program indices sorted by cost (best first)
    """
    costs = []
    for i, (prog, pred) in enumerate(zip(programs, predictions)):
        cost = default_cost_model.total_cost(prog, pred, targets)
        costs.append((cost, i))
    
    # Sort by cost (ascending)
    costs.sort()
    return [idx for _, idx in costs]


__all__ = [
    'MDLCostModel', 'default_cost_model', 'estimate_program_cost',
    'rank_programs_by_cost'
]