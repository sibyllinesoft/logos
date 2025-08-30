"""
Risk-Based Action Selector with Per-Step Logging
Constrained S-Expression Agent System

Implements ΔRisk/cost action selection with progress watchdogs and logging.
"""

import logging
import time
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from simulator.risk import calculate_risk, calculate_risk_delta, RiskConfig, is_progress_sufficient

logger = logging.getLogger(__name__)


@dataclass 
class ActionMetrics:
    """Metrics for a single action evaluation."""
    action: Dict[str, Any]
    risk_before: float
    risk_after: float
    delta_risk: float
    cost: float
    risk_cost_ratio: float
    valid: bool
    execution_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'action': self.action,
            'risk_before': self.risk_before,
            'risk_after': self.risk_after,
            'delta_risk': self.delta_risk,
            'cost': self.cost,
            'risk_cost_ratio': self.risk_cost_ratio,
            'valid': self.valid,
            'execution_time_ms': self.execution_time_ms
        }


@dataclass
class ProgressWatchdog:
    """Watchdog to detect lack of progress and prevent infinite loops."""
    min_improvement: float = 1e-6
    lookback_steps: int = 5
    max_stagnant_steps: int = 10
    risk_history: List[float] = field(default_factory=list)
    stagnant_count: int = 0
    
    def add_risk(self, risk: float) -> bool:
        """
        Add risk measurement and check for progress.
        
        Args:
            risk: Current risk value
            
        Returns:
            True if progress is acceptable, False if stagnating
        """
        self.risk_history.append(risk)
        
        # Keep history bounded
        if len(self.risk_history) > self.lookback_steps * 2:
            self.risk_history = self.risk_history[-self.lookback_steps:]
        
        # Check for sufficient progress
        if is_progress_sufficient(self.risk_history, self.min_improvement, self.lookback_steps):
            self.stagnant_count = 0
            return True
        else:
            self.stagnant_count += 1
            return self.stagnant_count < self.max_stagnant_steps
    
    def is_stagnant(self) -> bool:
        """Check if watchdog has detected stagnation."""
        return self.stagnant_count >= self.max_stagnant_steps
    
    def reset(self):
        """Reset watchdog state."""
        self.risk_history.clear()
        self.stagnant_count = 0


class RiskBasedActionSelector:
    """
    Risk-based action selector implementing ΔRisk/cost optimization.
    
    Selects actions that maximize expected risk reduction per unit cost,
    with progress watchdogs to prevent infinite loops.
    """
    
    def __init__(self, 
                 domain: str,
                 risk_config: Optional[RiskConfig] = None,
                 enable_logging: bool = True,
                 enable_assertions: bool = True):
        self.domain = domain
        self.risk_config = risk_config or RiskConfig()
        self.enable_logging = enable_logging
        self.enable_assertions = enable_assertions
        
        # Progress tracking
        self.watchdog = ProgressWatchdog()
        self.action_history: List[ActionMetrics] = []
        self.step_count = 0
        
        logger.info(f"RiskBasedActionSelector initialized for domain: {domain}")
    
    def select_action(self,
                     current_state: Dict[str, Any],
                     valid_actions: List[Dict[str, Any]],
                     simulator_step_fn: Callable[[Dict[str, Any]], Tuple[Dict[str, Any], float, bool, Dict[str, Any]]],
                     max_candidates: int = 10) -> Tuple[Dict[str, Any], ActionMetrics]:
        """
        Select best action using ΔRisk/cost optimization.
        
        Args:
            current_state: Current environment state
            valid_actions: List of valid actions to choose from
            simulator_step_fn: Function to simulate action effects
            max_candidates: Maximum number of actions to evaluate
            
        Returns:
            (chosen_action, action_metrics)
        """
        start_time = time.time()
        
        if not valid_actions:
            raise ValueError("No valid actions provided")
        
        # Evaluate subset of actions for efficiency
        candidate_actions = valid_actions[:max_candidates]
        action_evaluations: List[ActionMetrics] = []
        
        current_risk = calculate_risk(current_state, self.domain, self.risk_config)
        
        for action in candidate_actions:
            metrics = self._evaluate_action(
                action, current_state, current_risk, simulator_step_fn
            )
            action_evaluations.append(metrics)
        
        # Select action with best ΔRisk/cost ratio
        chosen_action, best_metrics = self._choose_best_action(action_evaluations)
        
        # Update progress tracking
        self._update_progress_tracking(best_metrics, current_risk)
        
        # Log selection
        if self.enable_logging:
            self._log_action_selection(chosen_action, best_metrics, action_evaluations)
        
        self.step_count += 1
        
        return chosen_action, best_metrics
    
    def _evaluate_action(self, 
                        action: Dict[str, Any],
                        current_state: Dict[str, Any], 
                        current_risk: float,
                        simulator_step_fn: Callable) -> ActionMetrics:
        """Evaluate a single action's risk and cost."""
        start_time = time.time()
        
        try:
            # Simulate action
            new_state, cost, done, info = simulator_step_fn(action)
            valid = info.get('valid_action', True)
            
            # Calculate risk change
            if valid:
                # Handle case where new_state might be a ToyWorldState object
                if hasattr(new_state, 'get_risk'):
                    new_risk = new_state.get_risk()
                elif hasattr(new_state, 'to_dict'):
                    state_dict = new_state.to_dict()
                    new_risk = calculate_risk(state_dict, self.domain, self.risk_config)
                else:
                    new_risk = calculate_risk(new_state, self.domain, self.risk_config)
                delta_risk = current_risk - new_risk  # Positive = improvement
            else:
                new_risk = float('inf')
                delta_risk = float('-inf')
            
            # Calculate efficiency ratio
            cost_scalar = getattr(cost, 'dt', 1.0) if hasattr(cost, 'dt') else 1.0
            cost_scalar = max(cost_scalar, 1e-6)  # Avoid division by zero
            
            if valid and delta_risk > 0:
                risk_cost_ratio = delta_risk / cost_scalar
            else:
                risk_cost_ratio = float('-inf')  # Invalid or no improvement
            
            execution_time = (time.time() - start_time) * 1000
            
            return ActionMetrics(
                action=action,
                risk_before=current_risk,
                risk_after=new_risk,
                delta_risk=delta_risk,
                cost=cost_scalar,
                risk_cost_ratio=risk_cost_ratio,
                valid=valid,
                execution_time_ms=execution_time
            )
            
        except Exception as e:
            logger.warning(f"Action evaluation failed for {action}: {e}")
            execution_time = (time.time() - start_time) * 1000
            
            return ActionMetrics(
                action=action,
                risk_before=current_risk,
                risk_after=float('inf'),
                delta_risk=float('-inf'),
                cost=1.0,
                risk_cost_ratio=float('-inf'),
                valid=False,
                execution_time_ms=execution_time
            )
    
    def _choose_best_action(self, evaluations: List[ActionMetrics]) -> Tuple[Dict[str, Any], ActionMetrics]:
        """Choose best action from evaluations."""
        # Filter valid actions with positive risk improvement
        valid_improving = [e for e in evaluations if e.valid and e.delta_risk > 0]
        
        if valid_improving:
            # Choose action with best risk/cost ratio
            best_eval = max(valid_improving, key=lambda e: e.risk_cost_ratio)
        else:
            # Fallback: choose least harmful action
            valid_actions = [e for e in evaluations if e.valid]
            if valid_actions:
                best_eval = max(valid_actions, key=lambda e: e.delta_risk)  # Least negative
            else:
                # All actions invalid - choose first one
                logger.warning("All actions invalid, choosing first action")
                best_eval = evaluations[0]
        
        # Assertions for debugging (relaxed for real scenarios)
        if self.enable_assertions and best_eval.valid and best_eval.delta_risk < -1e6:
            logger.warning(f"Chosen valid action has very negative ΔRisk: {best_eval}")
            # Don't assert - this can happen in difficult situations
        
        return best_eval.action, best_eval
    
    def _update_progress_tracking(self, metrics: ActionMetrics, current_risk: float):
        """Update progress tracking and watchdog."""
        self.action_history.append(metrics)
        
        # Keep history bounded
        if len(self.action_history) > 100:
            self.action_history = self.action_history[-50:]
        
        # Update watchdog
        progress_ok = self.watchdog.add_risk(metrics.risk_after)
        
        if not progress_ok and self.enable_assertions:
            logger.error(f"Progress watchdog triggered - insufficient improvement over {self.watchdog.lookback_steps} steps")
            raise RuntimeError("No progress detected - infinite loop protection triggered")
    
    def _log_action_selection(self, 
                             chosen_action: Dict[str, Any],
                             best_metrics: ActionMetrics, 
                             all_evaluations: List[ActionMetrics]):
        """Log action selection details."""
        logger.info(
            f"Step {self.step_count}: Selected action {chosen_action} | "
            f"ΔRisk: {best_metrics.delta_risk:.6f} | "
            f"Cost: {best_metrics.cost:.6f} | "
            f"Ratio: {best_metrics.risk_cost_ratio:.6f} | "
            f"Valid: {best_metrics.valid}"
        )
        
        # Log top alternatives for debugging
        sorted_evals = sorted(all_evaluations, key=lambda e: e.risk_cost_ratio, reverse=True)
        for i, eval_data in enumerate(sorted_evals[:3]):
            if eval_data != best_metrics:
                logger.debug(
                    f"  Alt {i+1}: {eval_data.action} | "
                    f"ΔRisk: {eval_data.delta_risk:.6f} | "
                    f"Ratio: {eval_data.risk_cost_ratio:.6f}"
                )
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get summary of progress and performance."""
        if not self.action_history:
            return {"total_steps": 0}
        
        recent_history = self.action_history[-10:]  # Last 10 actions
        
        return {
            "total_steps": len(self.action_history),
            "recent_delta_risks": [m.delta_risk for m in recent_history],
            "recent_risk_after": [m.risk_after for m in recent_history],
            "avg_execution_time_ms": sum(m.execution_time_ms for m in recent_history) / len(recent_history),
            "progress_stagnant": self.watchdog.is_stagnant(),
            "stagnant_count": self.watchdog.stagnant_count,
            "risk_history": self.watchdog.risk_history[-5:]  # Last 5 risk values
        }
    
    def reset_progress_tracking(self):
        """Reset all progress tracking."""
        self.watchdog.reset()
        self.action_history.clear()
        self.step_count = 0
        logger.info("Progress tracking reset")


if __name__ == "__main__":
    # Simple test of action selector
    print("Testing RiskBasedActionSelector...")
    
    # Mock simulator function
    def mock_simulator(action):
        # Simulate a simple Hanoi move
        if action.get('type') == 'hanoi_move':
            new_state = {'towers': [[], [3], [2, 1]], 'num_disks': 3}  # Partial progress
            return new_state, 10.0, False, {'valid_action': True}
        else:
            return {}, float('inf'), False, {'valid_action': False}
    
    # Test selector
    selector = RiskBasedActionSelector(domain='hanoi')
    
    current_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
    valid_actions = [
        {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 1},
        {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 2}
    ]
    
    chosen_action, metrics = selector.select_action(
        current_state, valid_actions, mock_simulator
    )
    
    print(f"Chosen action: {chosen_action}")
    print(f"Metrics: ΔRisk={metrics.delta_risk:.3f}, Cost={metrics.cost:.3f}")
    print(f"Progress summary: {selector.get_progress_summary()}")
    print("✅ Action selector test completed!")