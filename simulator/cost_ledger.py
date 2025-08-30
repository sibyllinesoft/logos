"""
Cost Ledger and Budget Enforcement System
Constrained S-Expression Agent System
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)

@dataclass
class CostVector:
    """Multi-dimensional cost representation."""
    dt: float = 0.0        # Time cost in milliseconds
    dflops: float = 0.0    # Computational cost in GFLOP
    d_dollar: float = 0.0  # Economic cost in USD
    risk: float = 0.0      # Safety penalty (dimensionless)
    
    def __add__(self, other: 'CostVector') -> 'CostVector':
        return CostVector(
            dt=self.dt + other.dt,
            dflops=self.dflops + other.dflops,
            d_dollar=self.d_dollar + other.d_dollar,
            risk=self.risk + other.risk
        )
    
    def __sub__(self, other: 'CostVector') -> 'CostVector':
        return CostVector(
            dt=self.dt - other.dt,
            dflops=self.dflops - other.dflops,
            d_dollar=self.d_dollar - other.d_dollar,
            risk=self.risk - other.risk
        )
    
    def __le__(self, other: 'CostVector') -> bool:
        """Component-wise less-than-or-equal comparison."""
        return (self.dt <= other.dt and 
                self.dflops <= other.dflops and
                self.d_dollar <= other.d_dollar and
                self.risk <= other.risk)
    
    def __ge__(self, other: 'CostVector') -> bool:
        """Component-wise greater-than-or-equal comparison."""
        return (self.dt >= other.dt and 
                self.dflops >= other.dflops and
                self.d_dollar >= other.d_dollar and
                self.risk >= other.risk)
    
    def is_finite(self) -> bool:
        """Check if all cost components are finite."""
        return all(np.isfinite([self.dt, self.dflops, self.d_dollar, self.risk]))
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'dt': self.dt,
            'dflops': self.dflops, 
            'd$': self.d_dollar,
            'risk': self.risk
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> 'CostVector':
        return cls(
            dt=data.get('dt', 0.0),
            dflops=data.get('dflops', 0.0),
            d_dollar=data.get('d$', 0.0),
            risk=data.get('risk', 0.0)
        )
    
    def __str__(self) -> str:
        return f"Cost(dt={self.dt:.3f}ms, dflops={self.dflops:.3f}, d$=${self.d_dollar:.6f}, risk={self.risk:.1f})"

@dataclass
class CostEntry:
    """Single cost transaction record."""
    action_type: str                    # "world" | "epistemic" | "meta"
    action_name: str                    # Specific action identifier
    cost: CostVector                    # Actual cost incurred
    timestamp: float                    # When cost was incurred
    metadata: Dict[str, Any] = field(default_factory=dict)  # Additional context
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'action_type': self.action_type,
            'action_name': self.action_name,
            'cost': self.cost.to_dict(),
            'timestamp': self.timestamp,
            'metadata': self.metadata
        }

class BudgetViolationError(Exception):
    """Raised when an operation would exceed budget constraints."""
    def __init__(self, required: CostVector, available: CostVector, action: str):
        self.required = required
        self.available = available
        self.action = action
        super().__init__(
            f"Budget violation for {action}: requires {required}, "
            f"but only {available} available"
        )

class CostLedger:
    """
    Manages cost tracking and budget enforcement.
    
    Enforces hard budget constraints and maintains detailed cost history
    for analysis and Lagrangian optimization.
    """
    
    def __init__(self, initial_budget: Union[CostVector, Dict[str, float]]):
        if isinstance(initial_budget, dict):
            initial_budget = CostVector.from_dict(initial_budget)
        
        self.initial_budget = initial_budget
        self.remaining_budget = CostVector(
            dt=initial_budget.dt,
            dflops=initial_budget.dflops, 
            d_dollar=initial_budget.d_dollar,
            risk=initial_budget.risk
        )
        self.spent_costs: List[CostEntry] = []
        self.total_spent = CostVector()
    
    def can_afford(self, cost: CostVector) -> bool:
        """Check if the ledger can afford a given cost."""
        return cost <= self.remaining_budget
    
    def charge(self, action_type: str, action_name: str, cost: CostVector, 
              metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Charge a cost to the ledger.
        
        Args:
            action_type: Type of action ("world", "epistemic", "meta")  
            action_name: Specific name/identifier for the action
            cost: Cost to charge
            metadata: Optional additional context
            
        Raises:
            BudgetViolationError: If cost would exceed remaining budget
        """
        if not self.can_afford(cost):
            raise BudgetViolationError(cost, self.remaining_budget, action_name)
        
        # Record the transaction
        entry = CostEntry(
            action_type=action_type,
            action_name=action_name,
            cost=cost,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        
        self.spent_costs.append(entry)
        self.remaining_budget = self.remaining_budget - cost
        self.total_spent = self.total_spent + cost
        
        logger.debug(f"Charged {cost} for {action_name}, remaining: {self.remaining_budget}")
    
    def get_utilization(self) -> Dict[str, float]:
        """Get budget utilization as fraction of initial budget."""
        if self.initial_budget.dt == 0:
            dt_util = 0.0
        else:
            dt_util = self.total_spent.dt / self.initial_budget.dt
            
        if self.initial_budget.dflops == 0:
            dflops_util = 0.0
        else:
            dflops_util = self.total_spent.dflops / self.initial_budget.dflops
            
        if self.initial_budget.d_dollar == 0:
            dollar_util = 0.0
        else:
            dollar_util = self.total_spent.d_dollar / self.initial_budget.d_dollar
        
        return {
            'dt': dt_util,
            'dflops': dflops_util,
            'd$': dollar_util,
            'risk': self.total_spent.risk  # Risk is additive, not fractional
        }
    
    def get_cost_breakdown(self) -> Dict[str, CostVector]:
        """Get costs broken down by action type."""
        breakdown = {
            'world': CostVector(),
            'epistemic': CostVector(), 
            'meta': CostVector()
        }
        
        for entry in self.spent_costs:
            if entry.action_type in breakdown:
                breakdown[entry.action_type] = breakdown[entry.action_type] + entry.cost
        
        return breakdown
    
    def validate_conservation(self) -> bool:
        """Validate that remaining + spent = initial (conservation law)."""
        reconstructed = self.remaining_budget + self.total_spent
        tolerance = 1e-10
        
        return (abs(reconstructed.dt - self.initial_budget.dt) < tolerance and
                abs(reconstructed.dflops - self.initial_budget.dflops) < tolerance and
                abs(reconstructed.d_dollar - self.initial_budget.d_dollar) < tolerance and
                abs(reconstructed.risk - self.initial_budget.risk) < tolerance)
    
    def to_summary_dict(self) -> Dict[str, Any]:
        """Export ledger state for logging/analysis."""
        return {
            'initial_budget': self.initial_budget.to_dict(),
            'remaining_budget': self.remaining_budget.to_dict(),
            'total_spent': self.total_spent.to_dict(),
            'utilization': self.get_utilization(),
            'cost_breakdown': {k: v.to_dict() for k, v in self.get_cost_breakdown().items()},
            'transaction_count': len(self.spent_costs),
            'conservation_valid': self.validate_conservation()
        }
    
    def export_transactions(self) -> List[Dict[str, Any]]:
        """Export all cost transactions for detailed analysis."""
        return [entry.to_dict() for entry in self.spent_costs]

class LagrangianOptimizer:
    """
    Manages Lagrange multiplier updates for cost-constrained optimization.
    
    Implements the update rule:
    λ_{k+1} = max(0, λ_k + α (E_batch[Cost] - B))
    """
    
    def __init__(self, learning_rate: float = 1e-3, 
                 stability_window: int = 1000):
        self.lambda_multipliers = CostVector()  # Current λ values
        self.learning_rate = learning_rate
        self.stability_window = stability_window
        self.lambda_history: List[CostVector] = []
    
    def update(self, batch_cost: CostVector, budget: CostVector) -> None:
        """
        Update Lagrange multipliers based on batch cost vs budget.
        
        Args:
            batch_cost: Observed average cost in batch
            budget: Budget constraint
        """
        # Compute constraint violation
        violation = batch_cost - budget
        
        # Update each component
        new_dt = max(0.0, self.lambda_multipliers.dt + self.learning_rate * violation.dt)
        new_dflops = max(0.0, self.lambda_multipliers.dflops + self.learning_rate * violation.dflops)
        new_dollar = max(0.0, self.lambda_multipliers.d_dollar + self.learning_rate * violation.d_dollar)
        new_risk = max(0.0, self.lambda_multipliers.risk + self.learning_rate * violation.risk)
        
        self.lambda_multipliers = CostVector(new_dt, new_dflops, new_dollar, new_risk)
        self.lambda_history.append(self.lambda_multipliers)
        
        # Maintain history window
        if len(self.lambda_history) > self.stability_window:
            self.lambda_history.pop(0)
    
    def is_stable(self) -> bool:
        """
        Check if λ has stabilized (coefficient of variation < 0.2).
        
        Returns:
            True if stable over the recent history window
        """
        if len(self.lambda_history) < self.stability_window:
            return False
        
        recent = self.lambda_history[-self.stability_window:]
        
        # Compute coefficient of variation for each component
        dt_values = [entry.dt for entry in recent]
        dflops_values = [entry.dflops for entry in recent]
        dollar_values = [entry.d_dollar for entry in recent]
        
        def coeff_of_variation(values):
            if not values or np.mean(values) == 0:
                return 0.0
            return np.std(values) / np.mean(values)
        
        dt_cov = coeff_of_variation(dt_values)
        dflops_cov = coeff_of_variation(dflops_values)
        dollar_cov = coeff_of_variation(dollar_values)
        
        # All components must be stable
        return dt_cov < 0.2 and dflops_cov < 0.2 and dollar_cov < 0.2

if __name__ == "__main__":
    # Basic test
    budget = CostVector(dt=1000, dflops=5.0, d_dollar=0.01, risk=0)
    ledger = CostLedger(budget)
    
    # Test normal operation
    cost1 = CostVector(dt=100, dflops=1.0, d_dollar=0.001, risk=0)
    ledger.charge("world", "move_disk", cost1)
    
    print(f"After charge: {ledger.remaining_budget}")
    print(f"Conservation valid: {ledger.validate_conservation()}")
    
    # Test budget violation
    try:
        huge_cost = CostVector(dt=2000, dflops=10.0, d_dollar=0.02, risk=0)
        ledger.charge("epistemic", "ask_oracle", huge_cost)
    except BudgetViolationError as e:
        print(f"Budget violation caught: {e}")
    
    print("Cost ledger tests passed!")