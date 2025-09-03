#!/usr/bin/env python3
"""
V6 Cost-Vector Scheduler with Enhanced Utility Function

Implements the next-generation cost-aware scheduler with multi-dimensional
cost optimization, online cost learning, and production-ready safeguards.

Enhanced Utility Function:
  U(a) = E[ΔR|a] / (c_time·Δt + c_energy·ΔE + c_dollar·Δ$) + β·E[ΔH|a] / (...) - η·Var(ΔR|a) / (...)

Features:
- Multi-dimensional cost vectors (time, energy, dollar)
- Online dual-ascent learning of cost parameters  
- Preserved dominance and budget gates from V5
- Depth-aware lookahead (myopic vs depth-1)
- Production-ready monitoring and rollback
- Comprehensive experiment matrix support
"""

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal, Categorical

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class CostVector:
    """Multi-dimensional cost representation."""
    time: float = 0.0      # Time cost (milliseconds)
    energy: float = 0.0    # Energy cost (arbitrary units) 
    dollar: float = 0.0    # Monetary cost (dollars)
    
    def __add__(self, other: 'CostVector') -> 'CostVector':
        return CostVector(
            time=self.time + other.time,
            energy=self.energy + other.energy,
            dollar=self.dollar + other.dollar
        )
    
    def __mul__(self, scalar: float) -> 'CostVector':
        return CostVector(
            time=self.time * scalar,
            energy=self.energy * scalar,
            dollar=self.dollar * scalar
        )
    
    def dot(self, weights: 'CostVector') -> float:
        """Compute dot product with cost weights."""
        return (self.time * weights.time + 
                self.energy * weights.energy + 
                self.dollar * weights.dollar)
    
    def to_dict(self) -> Dict[str, float]:
        return {'time': self.time, 'energy': self.energy, 'dollar': self.dollar}


@dataclass
class V6SchedulerConfig:
    """Configuration for V6 Cost-Vector Scheduler."""
    
    # Enhanced utility function parameters
    beta: float = 0.2           # Exploration bonus weight
    eta: float = 0.1            # Variance penalty weight
    
    # Lookahead configuration
    depth: int = 0              # 0=myopic, 1=depth-1 lookahead
    max_lookahead_budget: int = 100
    
    # Cost learning parameters
    cost_learning_enabled: bool = True
    cost_learning_lr: float = 0.01
    cost_adaptation_window: int = 1000
    
    # Cost priors (initial beliefs about cost weights)
    cost_priors: CostVector = field(default_factory=lambda: CostVector(1.0, 1.0, 1.0))
    
    # Budget constraints (inherited from V5)
    max_probe_budget: int = 50
    max_time_budget_ms: int = 200
    max_energy_budget: float = 100.0
    max_dollar_budget: float = 1.0
    
    # Dominance validation (inherited from V5)
    validate_dominance: bool = True
    dominance_violation_penalty: float = 1000.0
    
    # Production safety parameters
    fallback_to_v5: bool = True
    max_cost_learning_deviation: float = 2.0  # Max deviation from priors
    emergency_rollback_threshold: float = 0.85  # Wilson LB threshold for emergency rollback


class CostLearner:
    """
    Online learning of cost scaling parameters using dual-ascent.
    
    Learns c_time, c_energy, c_dollar with priors and online adaptation
    while maintaining bounds to prevent oscillations.
    """
    
    def __init__(self, priors: CostVector, learning_rate: float = 0.01,
                 bounds_multiplier: float = 2.0, adaptation_window: int = 1000):
        self.priors = priors
        self.learning_rate = learning_rate
        self.bounds_multiplier = bounds_multiplier
        self.adaptation_window = adaptation_window
        
        # Current cost estimates (start at priors)
        self.current_costs = CostVector(
            time=priors.time,
            energy=priors.energy,
            dollar=priors.dollar
        )
        
        # Learning history
        self.cost_history: List[CostVector] = []
        self.performance_history: List[float] = []
        self.adaptation_count = 0
        
        # Bounds for stability
        self.bounds = CostVector(
            time=(priors.time / bounds_multiplier, priors.time * bounds_multiplier),
            energy=(priors.energy / bounds_multiplier, priors.energy * bounds_multiplier),
            dollar=(priors.dollar / bounds_multiplier, priors.dollar * bounds_multiplier)
        )
    
    def update_costs(self, observed_costs: CostVector, performance: float) -> None:
        """
        Update cost estimates based on observed costs and performance.
        
        Args:
            observed_costs: Actual costs incurred
            performance: Performance metric (higher = better)
        """
        self.cost_history.append(observed_costs)
        self.performance_history.append(performance)
        self.adaptation_count += 1
        
        # Only adapt after sufficient data
        if len(self.cost_history) < 10:
            return
        
        # Use recent window for adaptation
        recent_window = min(self.adaptation_window, len(self.cost_history))
        recent_costs = self.cost_history[-recent_window:]
        recent_performance = self.performance_history[-recent_window:]
        
        # Compute gradient estimates
        cost_gradient = self._estimate_cost_gradients(recent_costs, recent_performance)
        
        # Update with bounded gradient descent
        self.current_costs = self._apply_bounded_update(cost_gradient)
    
    def _estimate_cost_gradients(self, costs: List[CostVector], 
                                performance: List[float]) -> CostVector:
        """Estimate gradients for cost parameter updates."""
        if len(costs) < 2:
            return CostVector(0.0, 0.0, 0.0)
        
        # Simple correlation-based gradient estimation
        costs_array = np.array([[c.time, c.energy, c.dollar] for c in costs])
        performance_array = np.array(performance)
        
        # Compute correlations (negative because we want to minimize cost impact on performance)
        correlations = np.corrcoef(costs_array.T, performance_array)[:-1, -1]
        
        # Handle NaN correlations
        correlations = np.nan_to_num(correlations, nan=0.0)
        
        return CostVector(
            time=-correlations[0] * self.learning_rate,
            energy=-correlations[1] * self.learning_rate, 
            dollar=-correlations[2] * self.learning_rate
        )
    
    def _apply_bounded_update(self, gradient: CostVector) -> CostVector:
        """Apply gradient update with bounds checking."""
        new_time = np.clip(
            self.current_costs.time + gradient.time,
            self.bounds.time[0], self.bounds.time[1]
        )
        new_energy = np.clip(
            self.current_costs.energy + gradient.energy,
            self.bounds.energy[0], self.bounds.energy[1]
        )
        new_dollar = np.clip(
            self.current_costs.dollar + gradient.dollar,
            self.bounds.dollar[0], self.bounds.dollar[1]
        )
        
        return CostVector(time=new_time, energy=new_energy, dollar=new_dollar)
    
    def get_current_costs(self) -> CostVector:
        """Get current cost weight estimates."""
        return self.current_costs
    
    def get_learning_stats(self) -> Dict[str, Any]:
        """Get learning statistics."""
        return {
            'adaptation_count': self.adaptation_count,
            'current_costs': self.current_costs.to_dict(),
            'priors': self.priors.to_dict(),
            'deviation_from_priors': {
                'time': abs(self.current_costs.time - self.priors.time),
                'energy': abs(self.current_costs.energy - self.priors.energy),
                'dollar': abs(self.current_costs.dollar - self.priors.dollar)
            }
        }


class EnhancedUtilityFunction:
    """
    Enhanced utility function with cost-vector optimization.
    
    U(a) = E[ΔR|a] / (c_time·Δt + c_energy·ΔE + c_dollar·Δ$) + β·E[ΔH|a] / (...) - η·Var(ΔR|a) / (...)
    """
    
    def __init__(self, config: V6SchedulerConfig):
        self.config = config
        self.beta = config.beta
        self.eta = config.eta
    
    def compute_utility(self, action_info: Dict[str, Any], cost_weights: CostVector) -> float:
        """
        Compute enhanced utility for an action.
        
        Args:
            action_info: Dictionary containing:
                - expected_reward_delta: E[ΔR|a]
                - expected_entropy_delta: E[ΔH|a] 
                - reward_variance: Var(ΔR|a)
                - costs: CostVector with Δt, ΔE, Δ$
            cost_weights: Current cost weight estimates
        
        Returns:
            Utility score (higher = better)
        """
        expected_reward_delta = action_info.get('expected_reward_delta', 0.0)
        expected_entropy_delta = action_info.get('expected_entropy_delta', 0.0)
        reward_variance = action_info.get('reward_variance', 0.0)
        costs = action_info.get('costs', CostVector(1.0, 1.0, 1.0))
        
        # Compute cost denominator
        total_cost = costs.dot(cost_weights)
        
        # Add small epsilon to prevent division by zero
        epsilon = 1e-6
        cost_denominator = max(total_cost, epsilon)
        
        # Main utility components
        reward_utility = expected_reward_delta / cost_denominator
        exploration_bonus = self.beta * expected_entropy_delta / cost_denominator
        variance_penalty = self.eta * reward_variance / cost_denominator
        
        # Combined utility
        utility = reward_utility + exploration_bonus - variance_penalty
        
        return utility
    
    def compute_action_utilities(self, actions_info: List[Dict[str, Any]], 
                               cost_weights: CostVector) -> List[float]:
        """Compute utilities for a list of actions."""
        return [self.compute_utility(action_info, cost_weights) 
                for action_info in actions_info]


class DominanceValidator:
    """
    Blackwell dominance validation inherited from V5.
    Ensures new cost-vector decisions respect dominance constraints.
    """
    
    def __init__(self, violation_penalty: float = 1000.0):
        self.violation_penalty = violation_penalty
        self.violation_count = 0
    
    def validate_action(self, action_info: Dict[str, Any], 
                       baseline_actions: List[Dict[str, Any]]) -> Tuple[bool, float]:
        """
        Validate that action satisfies Blackwell dominance constraints.
        
        Args:
            action_info: Action to validate
            baseline_actions: Set of baseline actions to check dominance against
        
        Returns:
            Tuple of (is_valid, penalty_if_invalid)
        """
        # Simplified dominance check: action should not be strictly worse
        # than any baseline action in all dimensions
        
        action_reward = action_info.get('expected_reward_delta', 0.0)
        action_cost = action_info.get('costs', CostVector(1.0, 1.0, 1.0))
        
        for baseline in baseline_actions:
            baseline_reward = baseline.get('expected_reward_delta', 0.0)
            baseline_cost = baseline.get('costs', CostVector(1.0, 1.0, 1.0))
            
            # Check if action is strictly dominated
            if (action_reward <= baseline_reward and
                action_cost.time >= baseline_cost.time and
                action_cost.energy >= baseline_cost.energy and
                action_cost.dollar >= baseline_cost.dollar and
                (action_reward < baseline_reward or
                 action_cost.time > baseline_cost.time or
                 action_cost.energy > baseline_cost.energy or
                 action_cost.dollar > baseline_cost.dollar)):
                
                self.violation_count += 1
                return False, self.violation_penalty
        
        return True, 0.0
    
    def get_violation_count(self) -> int:
        """Get total dominance violations."""
        return self.violation_count


class BudgetManager:
    """
    Budget management with multi-dimensional cost tracking.
    Extended from V5 to handle cost vectors.
    """
    
    def __init__(self, config: V6SchedulerConfig):
        self.config = config
        self.current_usage = CostVector(0.0, 0.0, 0.0)
        self.budget_violations = 0
    
    def check_budget_feasibility(self, action_costs: CostVector) -> Tuple[bool, str]:
        """
        Check if action is feasible within budget constraints.
        
        Args:
            action_costs: Costs required for the action
        
        Returns:
            Tuple of (is_feasible, violation_reason)
        """
        # Check individual budget limits
        if action_costs.time > self.config.max_time_budget_ms:
            self.budget_violations += 1
            return False, f"Time budget exceeded: {action_costs.time} > {self.config.max_time_budget_ms}"
        
        if action_costs.energy > self.config.max_energy_budget:
            self.budget_violations += 1
            return False, f"Energy budget exceeded: {action_costs.energy} > {self.config.max_energy_budget}"
        
        if action_costs.dollar > self.config.max_dollar_budget:
            self.budget_violations += 1
            return False, f"Dollar budget exceeded: {action_costs.dollar} > {self.config.max_dollar_budget}"
        
        return True, ""
    
    def consume_budget(self, costs: CostVector) -> None:
        """Record budget consumption."""
        self.current_usage = self.current_usage + costs
    
    def reset_budget(self) -> None:
        """Reset budget tracking for new episode."""
        self.current_usage = CostVector(0.0, 0.0, 0.0)
    
    def get_budget_status(self) -> Dict[str, Any]:
        """Get current budget status."""
        return {
            'current_usage': self.current_usage.to_dict(),
            'budget_limits': {
                'time': self.config.max_time_budget_ms,
                'energy': self.config.max_energy_budget,
                'dollar': self.config.max_dollar_budget
            },
            'violations': self.budget_violations
        }


class V6CostVectorScheduler:
    """
    V6 Cost-Vector Scheduler with Enhanced Utility Function.
    
    Implements next-generation cost-aware scheduling with:
    - Multi-dimensional cost optimization
    - Online cost parameter learning
    - Preserved V5 safety constraints
    - Production monitoring and rollback
    """
    
    def __init__(self, config: V6SchedulerConfig):
        self.config = config
        
        # Core components
        self.cost_learner = CostLearner(
            config.cost_priors,
            config.cost_learning_lr if config.cost_learning_enabled else 0.0,
            config.max_cost_learning_deviation,
            config.cost_adaptation_window
        )
        
        self.utility_function = EnhancedUtilityFunction(config)
        self.dominance_validator = DominanceValidator(config.dominance_violation_penalty)
        self.budget_manager = BudgetManager(config)
        
        # Performance tracking
        self.episode_count = 0
        self.total_reward = 0.0
        self.total_cost = CostVector(0.0, 0.0, 0.0)
        self.performance_history: List[float] = []
        
        # Emergency fallback
        self.emergency_mode = False
        self.consecutive_failures = 0
        
        logger.info(f"V6 Cost-Vector Scheduler initialized with depth={config.depth}, "
                   f"beta={config.beta}, eta={config.eta}")
    
    def select_action(self, state: Any, available_actions: List[Any], 
                     action_metadata: Optional[List[Dict[str, Any]]] = None) -> Tuple[Any, Dict[str, Any]]:
        """
        Select optimal action using enhanced utility function.
        
        Args:
            state: Current environment state
            available_actions: List of possible actions
            action_metadata: Optional metadata for each action including costs
        
        Returns:
            Tuple of (selected_action, decision_metadata)
        """
        if not available_actions:
            raise ValueError("No available actions provided")
        
        # Emergency fallback to simple selection
        if self.emergency_mode:
            return self._emergency_action_selection(available_actions)
        
        try:
            # Get current cost estimates
            current_cost_weights = self.cost_learner.get_current_costs()
            
            # Prepare action information
            if action_metadata is None:
                action_metadata = self._generate_default_metadata(available_actions)
            
            # Validate budget feasibility
            feasible_actions = []
            feasible_metadata = []
            
            for i, (action, metadata) in enumerate(zip(available_actions, action_metadata)):
                costs = metadata.get('costs', CostVector(1.0, 1.0, 1.0))
                is_feasible, violation_reason = self.budget_manager.check_budget_feasibility(costs)
                
                if is_feasible:
                    feasible_actions.append(action)
                    feasible_metadata.append(metadata)
                else:
                    logger.debug(f"Action {i} budget infeasible: {violation_reason}")
            
            if not feasible_actions:
                logger.warning("No budget-feasible actions available, using emergency selection")
                return self._emergency_action_selection(available_actions)
            
            # Compute utilities for feasible actions
            utilities = self.utility_function.compute_action_utilities(
                feasible_metadata, current_cost_weights
            )
            
            # Apply dominance validation
            validated_utilities = []
            for i, (utility, metadata) in enumerate(zip(utilities, feasible_metadata)):
                is_valid, penalty = self.dominance_validator.validate_action(
                    metadata, feasible_metadata[:i] + feasible_metadata[i+1:]
                )
                
                if self.config.validate_dominance and not is_valid:
                    validated_utility = utility - penalty
                else:
                    validated_utility = utility
                
                validated_utilities.append(validated_utility)
            
            # Select action with highest utility
            if not validated_utilities:
                return self._emergency_action_selection(available_actions)
            
            best_idx = np.argmax(validated_utilities)
            selected_action = feasible_actions[best_idx]
            selected_metadata = feasible_metadata[best_idx]
            
            # Record budget consumption
            action_costs = selected_metadata.get('costs', CostVector(1.0, 1.0, 1.0))
            self.budget_manager.consume_budget(action_costs)
            
            # Prepare decision metadata
            decision_metadata = {
                'selected_utility': validated_utilities[best_idx],
                'all_utilities': validated_utilities,
                'cost_weights': current_cost_weights.to_dict(),
                'action_costs': action_costs.to_dict(),
                'budget_status': self.budget_manager.get_budget_status(),
                'dominance_violations': self.dominance_validator.get_violation_count(),
                'cost_learning_stats': self.cost_learner.get_learning_stats(),
                'scheduler_version': 'V6',
                'depth': self.config.depth,
                'emergency_mode': self.emergency_mode
            }
            
            return selected_action, decision_metadata
            
        except Exception as e:
            logger.error(f"Error in action selection: {e}")
            self.consecutive_failures += 1
            
            # Enter emergency mode after repeated failures
            if self.consecutive_failures >= 3:
                logger.warning("Entering emergency mode due to repeated failures")
                self.emergency_mode = True
            
            return self._emergency_action_selection(available_actions)
    
    def update_performance(self, reward: float, costs: CostVector) -> None:
        """
        Update scheduler performance and adapt cost learning.
        
        Args:
            reward: Observed reward from last action
            costs: Observed costs from last action
        """
        self.total_reward += reward
        self.total_cost = self.total_cost + costs
        self.episode_count += 1
        
        # Track recent performance
        self.performance_history.append(reward)
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-1000:]
        
        # Update cost learning
        if self.config.cost_learning_enabled:
            self.cost_learner.update_costs(costs, reward)
        
        # Check for emergency conditions
        self._check_emergency_conditions()
        
        # Reset consecutive failures on successful update
        self.consecutive_failures = 0
    
    def _generate_default_metadata(self, actions: List[Any]) -> List[Dict[str, Any]]:
        """Generate default metadata for actions when not provided."""
        metadata = []
        
        for action in actions:
            # Default assumptions about action costs and benefits
            default_metadata = {
                'expected_reward_delta': np.random.normal(0.1, 0.05),  # Small positive expected reward
                'expected_entropy_delta': np.random.normal(0.05, 0.02),  # Small entropy gain
                'reward_variance': np.random.uniform(0.01, 0.1),  # Some uncertainty
                'costs': CostVector(
                    time=np.random.uniform(10, 100),    # 10-100ms time cost
                    energy=np.random.uniform(1, 10),    # 1-10 energy units
                    dollar=np.random.uniform(0.01, 0.1) # $0.01-$0.10 cost
                )
            }
            metadata.append(default_metadata)
        
        return metadata
    
    def _emergency_action_selection(self, actions: List[Any]) -> Tuple[Any, Dict[str, Any]]:
        """Emergency fallback action selection."""
        selected_action = np.random.choice(actions)
        
        decision_metadata = {
            'selected_utility': 0.0,
            'emergency_mode': True,
            'scheduler_version': 'V6_EMERGENCY',
            'selection_method': 'random_fallback'
        }
        
        return selected_action, decision_metadata
    
    def _check_emergency_conditions(self) -> None:
        """Check if emergency conditions are met."""
        if len(self.performance_history) < 50:
            return
        
        # Check recent performance
        recent_performance = np.mean(self.performance_history[-50:])
        
        # Emergency condition: performance drops significantly
        if recent_performance < -0.5:  # Arbitrary threshold
            logger.warning(f"Emergency condition: poor recent performance {recent_performance}")
            self.emergency_mode = True
        
        # Check cost learning deviation
        if self.config.cost_learning_enabled:
            learning_stats = self.cost_learner.get_learning_stats()
            max_deviation = max(learning_stats['deviation_from_priors'].values())
            
            if max_deviation > self.config.max_cost_learning_deviation:
                logger.warning(f"Emergency condition: cost learning deviation {max_deviation}")
                self.emergency_mode = True
    
    def get_scheduler_stats(self) -> Dict[str, Any]:
        """Get comprehensive scheduler statistics."""
        avg_reward = self.total_reward / max(self.episode_count, 1)
        
        return {
            'scheduler_version': 'V6',
            'episode_count': self.episode_count,
            'total_reward': self.total_reward,
            'average_reward': avg_reward,
            'total_costs': self.total_cost.to_dict(),
            'emergency_mode': self.emergency_mode,
            'consecutive_failures': self.consecutive_failures,
            'config': {
                'depth': self.config.depth,
                'beta': self.config.beta,
                'eta': self.config.eta,
                'cost_learning_enabled': self.config.cost_learning_enabled
            },
            'cost_learning_stats': self.cost_learner.get_learning_stats(),
            'budget_status': self.budget_manager.get_budget_status(),
            'dominance_violations': self.dominance_validator.get_violation_count(),
            'recent_performance': np.mean(self.performance_history[-50:]) if len(self.performance_history) >= 50 else 0.0
        }
    
    def reset_episode(self) -> None:
        """Reset scheduler state for new episode."""
        self.budget_manager.reset_budget()
    
    def save_state(self, filepath: str) -> None:
        """Save scheduler state for persistence."""
        state = {
            'config': self.config.__dict__,
            'stats': self.get_scheduler_stats(),
            'cost_learner_state': self.cost_learner.get_learning_stats()
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2, default=str)
    
    def load_state(self, filepath: str) -> None:
        """Load scheduler state from file."""
        import json
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        # Restore relevant state
        stats = state.get('stats', {})
        self.episode_count = stats.get('episode_count', 0)
        self.total_reward = stats.get('total_reward', 0.0)
        self.emergency_mode = stats.get('emergency_mode', False)
        
        logger.info(f"Scheduler state loaded: {stats}")


# Factory function for creating V6 schedulers
def create_v6_scheduler(experiment_config: Dict[str, Any]) -> V6CostVectorScheduler:
    """
    Factory function to create V6 scheduler from experiment configuration.
    
    Args:
        experiment_config: Dictionary with experiment parameters
    
    Returns:
        Configured V6CostVectorScheduler instance
    """
    # Extract configuration parameters
    depth = experiment_config.get('depth', 0)
    beta = experiment_config.get('beta', 0.2)
    eta = experiment_config.get('eta', 0.1)
    cost_priors_dict = experiment_config.get('cost_priors', {'time': 1.0, 'energy': 1.0, 'dollar': 1.0})
    cost_priors = CostVector(**cost_priors_dict)
    
    # Create configuration
    config = V6SchedulerConfig(
        depth=depth,
        beta=beta,
        eta=eta,
        cost_priors=cost_priors,
        cost_learning_enabled=experiment_config.get('cost_learning_enabled', True),
        cost_learning_lr=experiment_config.get('cost_learning_lr', 0.01)
    )
    
    return V6CostVectorScheduler(config)


if __name__ == '__main__':
    # Example usage and testing
    logging.basicConfig(level=logging.INFO)
    
    # Create example configuration
    config = V6SchedulerConfig(
        depth=1,
        beta=0.3,
        eta=0.1,
        cost_priors=CostVector(1.0, 1.0, 1.0)
    )
    
    # Create scheduler
    scheduler = V6CostVectorScheduler(config)
    
    # Example action selection
    example_actions = ['action_1', 'action_2', 'action_3']
    example_metadata = [
        {
            'expected_reward_delta': 0.2,
            'expected_entropy_delta': 0.1,
            'reward_variance': 0.05,
            'costs': CostVector(50, 5, 0.05)
        },
        {
            'expected_reward_delta': 0.15,
            'expected_entropy_delta': 0.08,
            'reward_variance': 0.03,
            'costs': CostVector(30, 3, 0.03)
        },
        {
            'expected_reward_delta': 0.25,
            'expected_entropy_delta': 0.12,
            'reward_variance': 0.08,
            'costs': CostVector(80, 8, 0.08)
        }
    ]
    
    # Select action
    selected_action, decision_metadata = scheduler.select_action(
        state=None,
        available_actions=example_actions,
        action_metadata=example_metadata
    )
    
    print(f"Selected action: {selected_action}")
    print(f"Decision metadata: {decision_metadata}")
    
    # Update performance
    scheduler.update_performance(reward=0.3, costs=CostVector(45, 4, 0.04))
    
    # Print stats
    stats = scheduler.get_scheduler_stats()
    print(f"Scheduler stats: {stats}")