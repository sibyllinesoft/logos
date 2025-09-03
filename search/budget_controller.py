"""
Budget Controller Implementation

Implements Lagrangian budget controllers with progressive effort penalties
for VOI-MCTS search. Manages computational budgets and applies adaptive
penalties to keep search within resource constraints.

Key Features:
- Lagrangian multiplier updates: λ ← max(0, λ + α(E[c] - B))
- Progressive penalty application based on budget utilization
- Multi-dimensional budget tracking (time, energy, cost, risk)
- Adaptive penalty scheduling with warm-up periods
- Budget violation detection and remediation
"""

import time
import math
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import deque, defaultdict

import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class BudgetLimits:
    """Budget limits for different resource dimensions"""
    max_time: float = 1000.0        # Maximum time budget (seconds)
    max_energy: float = 100.0       # Maximum energy budget
    max_cost: float = 10.0          # Maximum financial cost budget
    max_risk: float = 5.0           # Maximum risk budget
    
    # Combined budget (normalized sum)
    max_combined: float = 100.0
    
    def get_limit(self, dimension: str) -> float:
        """Get budget limit for specific dimension"""
        return getattr(self, f'max_{dimension}', 0.0)
    
    def get_all_limits(self) -> Dict[str, float]:
        """Get all budget limits as dictionary"""
        return {
            'time': self.max_time,
            'energy': self.max_energy,
            'cost': self.max_cost,
            'risk': self.max_risk,
            'combined': self.max_combined
        }


@dataclass
class BudgetState:
    """Current budget consumption state"""
    consumed_time: float = 0.0
    consumed_energy: float = 0.0
    consumed_cost: float = 0.0
    consumed_risk: float = 0.0
    
    # Tracking
    total_operations: int = 0
    last_update_time: float = field(default_factory=time.time)
    
    def get_consumed(self, dimension: str) -> float:
        """Get consumed budget for specific dimension"""
        return getattr(self, f'consumed_{dimension}', 0.0)
    
    def add_consumption(self, dimension: str, amount: float) -> None:
        """Add consumption to specific dimension"""
        current = getattr(self, f'consumed_{dimension}', 0.0)
        setattr(self, f'consumed_{dimension}', current + amount)
    
    def get_combined_consumption(self) -> float:
        """Get normalized combined consumption"""
        return self.consumed_time + self.consumed_energy + self.consumed_cost + self.consumed_risk
    
    def utilization_ratio(self, limits: BudgetLimits, dimension: str) -> float:
        """Get utilization ratio for specific dimension"""
        consumed = self.get_consumed(dimension)
        limit = limits.get_limit(dimension)
        return consumed / max(limit, 1e-6)


@dataclass
class LagrangianState:
    """State of Lagrangian multipliers for budget control"""
    lambda_time: float = 0.0
    lambda_energy: float = 0.0
    lambda_cost: float = 0.0
    lambda_risk: float = 0.0
    
    # Learning parameters
    learning_rate: float = 0.01
    momentum: float = 0.9
    
    # Momentum terms
    momentum_time: float = 0.0
    momentum_energy: float = 0.0
    momentum_cost: float = 0.0
    momentum_risk: float = 0.0
    
    def get_lambda(self, dimension: str) -> float:
        """Get Lagrangian multiplier for dimension"""
        return getattr(self, f'lambda_{dimension}', 0.0)
    
    def set_lambda(self, dimension: str, value: float) -> None:
        """Set Lagrangian multiplier for dimension"""
        setattr(self, f'lambda_{dimension}', max(0.0, value))
    
    def update_lambda(self, dimension: str, gradient: float) -> None:
        """Update Lagrangian multiplier with momentum"""
        # Get current momentum
        momentum_attr = f'momentum_{dimension}'
        current_momentum = getattr(self, momentum_attr, 0.0)
        
        # Update momentum
        new_momentum = self.momentum * current_momentum + self.learning_rate * gradient
        setattr(self, momentum_attr, new_momentum)
        
        # Update lambda
        current_lambda = self.get_lambda(dimension)
        new_lambda = max(0.0, current_lambda + new_momentum)
        self.set_lambda(dimension, new_lambda)


class BudgetController:
    """
    Lagrangian budget controller for VOI-MCTS
    
    Implements budget-aware search control using Lagrangian multipliers
    that adapt based on budget consumption patterns and violations.
    """
    
    def __init__(self, 
                 limits: BudgetLimits = None,
                 warmup_steps: int = 100,
                 penalty_schedule: str = "linear"):
        
        self.limits = limits or BudgetLimits()
        self.warmup_steps = warmup_steps
        self.penalty_schedule = penalty_schedule
        
        # State tracking
        self.budget_state = BudgetState()
        self.lagrangian_state = LagrangianState()
        
        # Control parameters
        self.step_count = 0
        self.violation_count = 0
        self.total_penalty_applied = 0.0
        
        # History for analysis
        self.consumption_history: deque = deque(maxlen=1000)
        self.penalty_history: deque = deque(maxlen=1000)
        self.violation_history: deque = deque(maxlen=1000)
        
        logger.info(f"BudgetController initialized with limits: {self.limits.get_all_limits()}")
    
    def consume_budget(self, time_cost: float = 0.0, energy_cost: float = 0.0,
                      financial_cost: float = 0.0, risk_cost: float = 0.0) -> None:
        """
        Record budget consumption from an operation
        
        Args:
            time_cost: Time consumed in seconds
            energy_cost: Energy consumed
            financial_cost: Financial cost incurred
            risk_cost: Risk incurred
        """
        # Update budget state
        self.budget_state.add_consumption('time', time_cost)
        self.budget_state.add_consumption('energy', energy_cost)
        self.budget_state.add_consumption('cost', financial_cost)
        self.budget_state.add_consumption('risk', risk_cost)
        
        self.budget_state.total_operations += 1
        self.budget_state.last_update_time = time.time()
        self.step_count += 1
        
        # Record consumption
        consumption_record = {
            'step': self.step_count,
            'time': time_cost,
            'energy': energy_cost,
            'cost': financial_cost,
            'risk': risk_cost,
            'timestamp': time.time()
        }
        self.consumption_history.append(consumption_record)
        
        # Update Lagrangian multipliers
        self._update_lagrangian_multipliers()
        
        # Check for violations
        self._check_budget_violations()
    
    def get_penalty_multiplier(self, dimension: str = "combined") -> float:
        """
        Get current penalty multiplier for budget dimension
        
        Returns penalty factor to apply to action costs to discourage
        expensive actions when approaching budget limits.
        """
        if self.step_count < self.warmup_steps:
            # Gradual ramp-up during warm-up
            warmup_factor = self.step_count / self.warmup_steps
            base_penalty = self.lagrangian_state.get_lambda(dimension) * warmup_factor
        else:
            base_penalty = self.lagrangian_state.get_lambda(dimension)
        
        # Apply penalty schedule
        if self.penalty_schedule == "linear":
            penalty = base_penalty
        elif self.penalty_schedule == "quadratic":
            utilization = self.budget_state.utilization_ratio(self.limits, dimension)
            penalty = base_penalty * (1 + utilization)
        elif self.penalty_schedule == "exponential":
            utilization = self.budget_state.utilization_ratio(self.limits, dimension)
            penalty = base_penalty * math.exp(utilization)
        else:
            penalty = base_penalty
        
        # Record penalty for analysis
        self.penalty_history.append({
            'step': self.step_count,
            'dimension': dimension,
            'penalty': penalty,
            'base_lambda': base_penalty
        })
        
        self.total_penalty_applied += penalty
        
        return penalty
    
    def get_budget_utilization(self, dimension: str = None) -> Dict[str, float]:
        """Get current budget utilization ratios"""
        
        if dimension:
            return {dimension: self.budget_state.utilization_ratio(self.limits, dimension)}
        
        return {
            'time': self.budget_state.utilization_ratio(self.limits, 'time'),
            'energy': self.budget_state.utilization_ratio(self.limits, 'energy'),
            'cost': self.budget_state.utilization_ratio(self.limits, 'cost'),
            'risk': self.budget_state.utilization_ratio(self.limits, 'risk'),
            'combined': self.budget_state.get_combined_consumption() / self.limits.max_combined
        }
    
    def is_budget_exhausted(self, threshold: float = 0.95) -> bool:
        """Check if any budget dimension is exhausted"""
        utilization = self.get_budget_utilization()
        
        return any(ratio >= threshold for ratio in utilization.values())
    
    def get_remaining_budget(self, dimension: str = None) -> Dict[str, float]:
        """Get remaining budget in each dimension"""
        
        if dimension:
            consumed = self.budget_state.get_consumed(dimension)
            limit = self.limits.get_limit(dimension)
            return {dimension: max(0.0, limit - consumed)}
        
        return {
            'time': max(0.0, self.limits.max_time - self.budget_state.consumed_time),
            'energy': max(0.0, self.limits.max_energy - self.budget_state.consumed_energy),
            'cost': max(0.0, self.limits.max_cost - self.budget_state.consumed_cost),
            'risk': max(0.0, self.limits.max_risk - self.budget_state.consumed_risk),
            'combined': max(0.0, self.limits.max_combined - self.budget_state.get_combined_consumption())
        }
    
    def _update_lagrangian_multipliers(self) -> None:
        """Update Lagrangian multipliers based on budget violations"""
        
        # Skip updates during warmup
        if self.step_count < self.warmup_steps:
            return
        
        # Update for each dimension
        for dimension in ['time', 'energy', 'cost', 'risk']:
            # Compute constraint violation (positive = violation)
            consumed = self.budget_state.get_consumed(dimension)
            limit = self.limits.get_limit(dimension)
            violation = consumed - limit
            
            # Gradient of Lagrangian (violation amount)
            gradient = violation
            
            # Update lambda with momentum
            self.lagrangian_state.update_lambda(dimension, gradient)
    
    def _check_budget_violations(self) -> None:
        """Check for and record budget violations"""
        utilization = self.get_budget_utilization()
        
        violations = {
            dim: ratio for dim, ratio in utilization.items() if ratio > 1.0
        }
        
        if violations:
            self.violation_count += 1
            violation_record = {
                'step': self.step_count,
                'violations': violations,
                'timestamp': time.time()
            }
            self.violation_history.append(violation_record)
            
            logger.warning(f"Budget violations detected at step {self.step_count}: {violations}")
    
    def suggest_budget_reallocation(self) -> Dict[str, float]:
        """
        Suggest budget reallocation based on consumption patterns
        
        Returns suggested percentage changes to budget limits
        """
        if len(self.consumption_history) < 50:
            return {}
        
        # Analyze recent consumption patterns
        recent_consumption = list(self.consumption_history)[-50:]
        
        suggestions = {}
        for dimension in ['time', 'energy', 'cost', 'risk']:
            # Average consumption rate
            avg_consumption = np.mean([record[dimension] for record in recent_consumption])
            
            # Current utilization
            utilization = self.budget_state.utilization_ratio(self.limits, dimension)
            
            # If heavily utilized with high consumption, suggest increase
            if utilization > 0.8 and avg_consumption > 0:
                suggested_increase = min(0.5, utilization - 0.7)  # Up to 50% increase
                suggestions[dimension] = suggested_increase
            # If underutilized, suggest decrease
            elif utilization < 0.3:
                suggested_decrease = max(-0.3, 0.3 - utilization)  # Up to 30% decrease
                suggestions[dimension] = suggested_decrease
        
        return suggestions
    
    def optimize_learning_rate(self) -> float:
        """Optimize Lagrangian learning rate based on performance"""
        
        if len(self.penalty_history) < 100:
            return self.lagrangian_state.learning_rate
        
        # Analyze penalty stability
        recent_penalties = [record['penalty'] for record in list(self.penalty_history)[-50:]]
        penalty_variance = np.var(recent_penalties)
        penalty_mean = np.mean(recent_penalties)
        
        # Coefficient of variation
        cv = penalty_variance / (penalty_mean + 1e-6)
        
        current_lr = self.lagrangian_state.learning_rate
        
        # If penalties are too volatile, reduce learning rate
        if cv > 0.5:
            optimal_lr = current_lr * 0.8
        # If penalties are too stable (might be stuck), increase learning rate
        elif cv < 0.1:
            optimal_lr = current_lr * 1.2
        else:
            optimal_lr = current_lr
        
        # Bounds
        optimal_lr = max(0.001, min(0.1, optimal_lr))
        
        return optimal_lr
    
    def reset(self) -> None:
        """Reset budget controller state"""
        self.budget_state = BudgetState()
        self.lagrangian_state = LagrangianState()
        
        self.step_count = 0
        self.violation_count = 0
        self.total_penalty_applied = 0.0
        
        self.consumption_history.clear()
        self.penalty_history.clear()
        self.violation_history.clear()
        
        logger.info("BudgetController reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive budget controller statistics"""
        utilization = self.get_budget_utilization()
        remaining = self.get_remaining_budget()
        
        # Compute violation rate
        violation_rate = self.violation_count / max(self.step_count, 1)
        
        # Recent penalty statistics
        recent_penalties = [record['penalty'] for record in list(self.penalty_history)[-100:]]
        avg_penalty = np.mean(recent_penalties) if recent_penalties else 0.0
        penalty_std = np.std(recent_penalties) if recent_penalties else 0.0
        
        return {
            'step_count': self.step_count,
            'total_operations': self.budget_state.total_operations,
            'violation_count': self.violation_count,
            'violation_rate': violation_rate,
            
            'budget_utilization': utilization,
            'remaining_budget': remaining,
            
            'lagrangian_multipliers': {
                'time': self.lagrangian_state.lambda_time,
                'energy': self.lagrangian_state.lambda_energy,
                'cost': self.lagrangian_state.lambda_cost,
                'risk': self.lagrangian_state.lambda_risk
            },
            
            'penalty_stats': {
                'total_penalty_applied': self.total_penalty_applied,
                'avg_penalty': avg_penalty,
                'penalty_std': penalty_std,
                'learning_rate': self.lagrangian_state.learning_rate
            },
            
            'consumption_stats': {
                'total_time': self.budget_state.consumed_time,
                'total_energy': self.budget_state.consumed_energy,
                'total_cost': self.budget_state.consumed_cost,
                'total_risk': self.budget_state.consumed_risk,
                'combined_consumption': self.budget_state.get_combined_consumption()
            }
        }


class LagrangianController:
    """
    Advanced Lagrangian controller with multiple budget constraints
    
    Extends basic budget controller with more sophisticated constraint
    handling and multi-objective optimization capabilities.
    """
    
    def __init__(self, budget_controller: BudgetController):
        self.base_controller = budget_controller
        
        # Advanced constraint handling
        self.constraint_priorities = {
            'time': 1.0,      # Highest priority - hard real-time constraint
            'risk': 0.8,      # High priority - safety critical
            'energy': 0.6,    # Medium priority - resource efficiency
            'cost': 0.4       # Lower priority - economic efficiency
        }
        
        # Adaptive parameters
        self.adaptation_rate = 0.01
        self.constraint_tolerance = 0.05  # 5% tolerance for soft constraints
        
        logger.info("Advanced LagrangianController initialized")
    
    def update_constraint_priorities(self, performance_feedback: Dict[str, float]) -> None:
        """Update constraint priorities based on performance feedback"""
        
        for dimension, performance in performance_feedback.items():
            if dimension in self.constraint_priorities:
                current_priority = self.constraint_priorities[dimension]
                
                # Increase priority if performance is poor in this dimension
                if performance < 0.5:  # Poor performance
                    adjustment = self.adaptation_rate * (0.5 - performance)
                    new_priority = min(1.0, current_priority + adjustment)
                elif performance > 0.8:  # Good performance, can reduce priority slightly
                    adjustment = self.adaptation_rate * (performance - 0.8)
                    new_priority = max(0.1, current_priority - adjustment)
                else:
                    new_priority = current_priority
                
                self.constraint_priorities[dimension] = new_priority
    
    def compute_adaptive_penalty(self, dimension: str, base_penalty: float) -> float:
        """Compute adaptive penalty based on constraint priorities"""
        
        priority = self.constraint_priorities.get(dimension, 1.0)
        utilization = self.base_controller.get_budget_utilization()[dimension]
        
        # Scale penalty by priority and urgency
        urgency_factor = max(1.0, utilization / (1.0 - self.constraint_tolerance))
        adaptive_penalty = base_penalty * priority * urgency_factor
        
        return adaptive_penalty
    
    def get_multi_objective_penalty(self) -> Dict[str, float]:
        """Get penalty for multi-objective budget optimization"""
        
        penalties = {}
        for dimension in ['time', 'energy', 'cost', 'risk']:
            base_penalty = self.base_controller.get_penalty_multiplier(dimension)
            adaptive_penalty = self.compute_adaptive_penalty(dimension, base_penalty)
            penalties[dimension] = adaptive_penalty
        
        return penalties
    
    def suggest_search_termination(self) -> Tuple[bool, str]:
        """
        Suggest whether to terminate search based on budget constraints
        
        Returns:
            (should_terminate, reason)
        """
        utilization = self.base_controller.get_budget_utilization()
        
        # Hard constraints (must terminate)
        for dimension, ratio in utilization.items():
            priority = self.constraint_priorities.get(dimension, 1.0)
            
            if priority >= 0.8 and ratio >= 0.95:  # High priority constraint nearly exhausted
                return True, f"Hard constraint violation imminent: {dimension} at {ratio:.1%}"
        
        # Soft constraints (should consider terminating)
        violations = sum(1 for ratio in utilization.values() if ratio > 0.8)
        if violations >= 3:  # Multiple constraints stressed
            return True, f"Multiple budget constraints stressed: {violations}/4 dimensions > 80%"
        
        return False, "Budget constraints satisfied"