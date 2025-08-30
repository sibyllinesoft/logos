"""
1-Ply Lookahead Search for Inference-Time Optimization
Constrained S-Expression Agent System

Implements 1-ply lookahead search as specified in TODO.md section "NEXT WORK".
At each step:
1. Enumerate legal actions (world actions only for V2; no epistemics)
2. For each action, simulate one step in Toyworld; compute risk_after
3. Choose action that maximizes delta_risk / cost
4. Enforce branch_cap and time_cap_ms from config
"""

import copy
import time
import logging
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field

from simulator.toyworld import ToyWorld, ToyWorldState
from simulator.risk import calculate_risk, RiskConfig
from simulator.cost_ledger import CostVector

logger = logging.getLogger(__name__)


@dataclass
class LookaheadConfig:
    """Configuration for 1-ply lookahead search."""
    enabled: bool = True
    depth: int = 1  # Currently only supports 1-ply
    branch_cap: int = 16  # Max actions simulated per step
    time_cap_ms: int = 5  # Time limit per decision in milliseconds


@dataclass
class BranchEvaluation:
    """Result of evaluating one branch in lookahead search."""
    action: Dict[str, Any]
    risk_before: float
    risk_after: float
    delta_risk: float
    cost: float
    delta_risk_cost_ratio: float
    valid: bool
    error_msg: Optional[str] = None
    simulation_time_ms: float = 0.0


@dataclass
class LookaheadTelemetry:
    """Telemetry data for lookahead search performance."""
    total_decisions: int = 0
    total_simulated_branches: int = 0
    successful_branches: int = 0
    failed_branches: int = 0
    grammar_errors: int = 0
    type_errors: int = 0  
    dominance_errors: int = 0
    other_errors: int = 0
    total_search_time_ms: float = 0.0
    avg_branches_per_decision: float = 0.0
    avg_search_time_per_decision_ms: float = 0.0


class OnePlyLookahead:
    """
    1-ply lookahead search implementation.
    
    Simulates each legal action one step ahead, computes risk_after,
    and chooses the action that maximizes delta_risk / cost ratio.
    """
    
    def __init__(self, config: Optional[LookaheadConfig] = None):
        self.config = config or LookaheadConfig()
        self.telemetry = LookaheadTelemetry()
        self.risk_config = RiskConfig()
        
        logger.info(f"OnePlyLookahead initialized: enabled={self.config.enabled}, "
                   f"branch_cap={self.config.branch_cap}, time_cap={self.config.time_cap_ms}ms")
    
    def select_action(self, 
                     toyworld: ToyWorld,
                     valid_actions: Optional[List[Dict[str, Any]]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Select the best action using 1-ply lookahead search.
        
        Args:
            toyworld: ToyWorld instance to simulate actions on
            valid_actions: Optional list of valid actions. If None, gets from toyworld
            
        Returns:
            Tuple of (chosen_action, decision_info) where decision_info contains
            telemetry and details about the search process
        """
        if not self.config.enabled:
            # Fallback to simple risk-based selection without lookahead
            return self._fallback_selection(toyworld, valid_actions)
        
        decision_start_time = time.time()
        
        # Get valid actions
        if valid_actions is None:
            valid_actions = toyworld.get_valid_actions()
        
        if not valid_actions:
            raise ValueError("No valid actions available")
        
        # Limit actions based on branch_cap
        actions_to_evaluate = valid_actions[:self.config.branch_cap]
        
        # Evaluate each action
        branch_evaluations = []
        simulated_branches = 0
        
        for action in actions_to_evaluate:
            # Check time limit
            elapsed_ms = (time.time() - decision_start_time) * 1000
            if elapsed_ms >= self.config.time_cap_ms:
                logger.debug(f"Time limit reached ({self.config.time_cap_ms}ms), "
                           f"stopping evaluation after {simulated_branches} branches")
                break
            
            evaluation = self._evaluate_branch(toyworld, action)
            branch_evaluations.append(evaluation)
            simulated_branches += 1
            
            # Update telemetry for this branch
            self._update_branch_telemetry(evaluation)
        
        # Choose best action
        chosen_action, best_evaluation = self._choose_best_action(branch_evaluations)
        
        # Update decision-level telemetry
        decision_time_ms = (time.time() - decision_start_time) * 1000
        self._update_decision_telemetry(simulated_branches, decision_time_ms)
        
        # Prepare decision info
        decision_info = {
            'simulated_branches': simulated_branches,
            'total_candidates': len(valid_actions),
            'decision_time_ms': decision_time_ms,
            'chosen_evaluation': best_evaluation,
            'all_evaluations': branch_evaluations,
            'time_limited': elapsed_ms >= self.config.time_cap_ms,
            'branch_limited': len(valid_actions) > self.config.branch_cap
        }
        
        logger.debug(f"Lookahead decision: {simulated_branches} branches simulated, "
                    f"chose action with Δrisk/cost={best_evaluation.delta_risk_cost_ratio:.6f}")
        
        return chosen_action, decision_info
    
    def _evaluate_branch(self, toyworld: ToyWorld, action: Dict[str, Any]) -> BranchEvaluation:
        """
        Evaluate a single action branch through simulation.
        
        Args:
            toyworld: ToyWorld instance
            action: Action to simulate
            
        Returns:
            BranchEvaluation with simulation results
        """
        simulation_start = time.time()
        
        # Get current state and risk
        current_state = toyworld.state
        current_risk = current_state.get_risk()
        
        try:
            # Create a deep copy of the toyworld for simulation
            # Note: We need to be careful about state consistency
            sim_world = self._create_simulation_copy(toyworld)
            
            # Simulate the action
            new_state, cost, done, info = sim_world.step(action)
            
            # Calculate risk after action
            risk_after = new_state.get_risk() if hasattr(new_state, 'get_risk') else float('inf')
            
            # Validate action was successful
            valid = info.get('valid_action', True)
            
            if not valid:
                return BranchEvaluation(
                    action=action,
                    risk_before=current_risk,
                    risk_after=float('inf'),
                    delta_risk=float('-inf'),
                    cost=float('inf'),
                    delta_risk_cost_ratio=float('-inf'),
                    valid=False,
                    error_msg="Invalid action",
                    simulation_time_ms=(time.time() - simulation_start) * 1000
                )
            
            # Calculate delta risk and cost
            delta_risk = current_risk - risk_after  # Positive = improvement
            
            # Extract cost scalar (use dt field from CostVector)
            if hasattr(cost, 'dt'):
                cost_scalar = max(cost.dt, 1e-6)  # Avoid division by zero
            else:
                cost_scalar = 1.0
            
            # Calculate efficiency ratio
            if delta_risk > 0 and cost_scalar > 0:
                delta_risk_cost_ratio = delta_risk / cost_scalar
            else:
                delta_risk_cost_ratio = float('-inf')  # No improvement or invalid
            
            return BranchEvaluation(
                action=action,
                risk_before=current_risk,
                risk_after=risk_after,
                delta_risk=delta_risk,
                cost=cost_scalar,
                delta_risk_cost_ratio=delta_risk_cost_ratio,
                valid=True,
                simulation_time_ms=(time.time() - simulation_start) * 1000
            )
            
        except Exception as e:
            # Handle simulation errors gracefully by discarding this branch
            error_msg = str(e)
            logger.debug(f"Branch simulation failed for action {action}: {error_msg}")
            
            return BranchEvaluation(
                action=action,
                risk_before=current_risk,
                risk_after=float('inf'),
                delta_risk=float('-inf'),
                cost=float('inf'),
                delta_risk_cost_ratio=float('-inf'),
                valid=False,
                error_msg=error_msg,
                simulation_time_ms=(time.time() - simulation_start) * 1000
            )
    
    def _create_simulation_copy(self, toyworld: ToyWorld) -> ToyWorld:
        """
        Create a deep copy of ToyWorld for simulation.
        
        This is tricky because we need to preserve all state while avoiding
        side effects. We create a new ToyWorld with the same configuration
        and then set its state to match the original.
        """
        # Create new world with same configuration
        sim_world = ToyWorld(seed=toyworld.seed, config=toyworld.config.copy())
        
        # Copy the current state
        sim_world.state = copy.deepcopy(toyworld.state)
        sim_world.hidden_latents = copy.deepcopy(toyworld.hidden_latents)
        sim_world.episode_id = toyworld.episode_id
        
        return sim_world
    
    def _choose_best_action(self, evaluations: List[BranchEvaluation]) -> Tuple[Dict[str, Any], BranchEvaluation]:
        """
        Choose the best action from branch evaluations.
        
        Selection priority:
        1. Valid actions with positive delta_risk, highest delta_risk/cost ratio
        2. Valid actions with delta_risk >= 0, highest delta_risk  
        3. Valid actions, least negative delta_risk
        4. Any action (fallback)
        """
        if not evaluations:
            raise ValueError("No branch evaluations provided")
        
        # Filter valid actions
        valid_evaluations = [e for e in evaluations if e.valid]
        
        if valid_evaluations:
            # Priority 1: Valid actions with positive improvement
            improving_actions = [e for e in valid_evaluations if e.delta_risk > 0]
            if improving_actions:
                # Choose best delta_risk/cost ratio
                best_eval = max(improving_actions, key=lambda e: e.delta_risk_cost_ratio)
                return best_eval.action, best_eval
            
            # Priority 2: Valid actions with non-negative delta_risk
            non_negative_actions = [e for e in valid_evaluations if e.delta_risk >= 0]
            if non_negative_actions:
                # Choose highest delta_risk
                best_eval = max(non_negative_actions, key=lambda e: e.delta_risk)
                return best_eval.action, best_eval
            
            # Priority 3: Valid actions, least harmful
            best_eval = max(valid_evaluations, key=lambda e: e.delta_risk)
            return best_eval.action, best_eval
        
        # Fallback: Choose first action (all actions failed simulation)
        logger.warning("All branch simulations failed, choosing first action as fallback")
        return evaluations[0].action, evaluations[0]
    
    def _fallback_selection(self, toyworld: ToyWorld, 
                          valid_actions: Optional[List[Dict[str, Any]]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Fallback selection when lookahead is disabled.
        Uses the existing risk-based action selection from ToyWorld.
        """
        if valid_actions is None:
            valid_actions = toyworld.get_valid_actions()
        
        if not valid_actions:
            raise ValueError("No valid actions available")
        
        # Use ToyWorld's built-in risk-based selection
        chosen_action = toyworld.get_risk_based_action(max_candidates=len(valid_actions))
        
        if chosen_action is None:
            chosen_action = valid_actions[0]  # Fallback to first action
        
        decision_info = {
            'simulated_branches': 0,
            'total_candidates': len(valid_actions),
            'decision_time_ms': 0.0,
            'lookahead_disabled': True
        }
        
        return chosen_action, decision_info
    
    def _update_branch_telemetry(self, evaluation: BranchEvaluation):
        """Update telemetry for a single branch evaluation."""
        self.telemetry.total_simulated_branches += 1
        
        if evaluation.valid:
            self.telemetry.successful_branches += 1
        else:
            self.telemetry.failed_branches += 1
            
            # Categorize error types for better debugging
            if evaluation.error_msg:
                error_lower = evaluation.error_msg.lower()
                if 'grammar' in error_lower or 'parse' in error_lower:
                    self.telemetry.grammar_errors += 1
                elif 'type' in error_lower:
                    self.telemetry.type_errors += 1
                elif 'dominance' in error_lower:
                    self.telemetry.dominance_errors += 1
                else:
                    self.telemetry.other_errors += 1
    
    def _update_decision_telemetry(self, branches_simulated: int, decision_time_ms: float):
        """Update telemetry for a complete decision."""
        self.telemetry.total_decisions += 1
        self.telemetry.total_search_time_ms += decision_time_ms
        
        # Update averages
        self.telemetry.avg_branches_per_decision = (
            self.telemetry.total_simulated_branches / self.telemetry.total_decisions
        )
        self.telemetry.avg_search_time_per_decision_ms = (
            self.telemetry.total_search_time_ms / self.telemetry.total_decisions
        )
    
    def get_telemetry(self) -> Dict[str, Any]:
        """Get current telemetry data."""
        return {
            'total_decisions': self.telemetry.total_decisions,
            'total_simulated_branches': self.telemetry.total_simulated_branches,
            'successful_branches': self.telemetry.successful_branches,
            'failed_branches': self.telemetry.failed_branches,
            'success_rate': (
                self.telemetry.successful_branches / max(1, self.telemetry.total_simulated_branches)
            ),
            'error_breakdown': {
                'grammar_errors': self.telemetry.grammar_errors,
                'type_errors': self.telemetry.type_errors,
                'dominance_errors': self.telemetry.dominance_errors,
                'other_errors': self.telemetry.other_errors
            },
            'avg_branches_per_decision': self.telemetry.avg_branches_per_decision,
            'avg_search_time_per_decision_ms': self.telemetry.avg_search_time_per_decision_ms,
            'total_search_time_ms': self.telemetry.total_search_time_ms
        }
    
    def reset_telemetry(self):
        """Reset all telemetry data."""
        self.telemetry = LookaheadTelemetry()
        logger.info("Lookahead telemetry reset")
    
    def log_telemetry_summary(self):
        """Log a summary of current telemetry."""
        telem = self.get_telemetry()
        
        logger.info(f"Lookahead Telemetry Summary:")
        logger.info(f"  Decisions: {telem['total_decisions']}")
        logger.info(f"  Branches simulated: {telem['total_simulated_branches']}")
        logger.info(f"  Success rate: {telem['success_rate']:.2%}")
        logger.info(f"  Avg branches/decision: {telem['avg_branches_per_decision']:.1f}")
        logger.info(f"  Avg search time: {telem['avg_search_time_per_decision_ms']:.1f}ms")
        
        if telem['failed_branches'] > 0:
            errors = telem['error_breakdown']
            logger.info(f"  Error breakdown: Grammar={errors['grammar_errors']}, "
                       f"Type={errors['type_errors']}, Dominance={errors['dominance_errors']}, "
                       f"Other={errors['other_errors']}")


def create_lookahead_from_config(config_dict: Dict[str, Any]) -> OnePlyLookahead:
    """
    Create a OnePlyLookahead instance from a configuration dictionary.
    
    Expected config format:
    {
        "policy": {
            "lookahead": {
                "enabled": true,
                "depth": 1,
                "branch_cap": 16,
                "time_cap_ms": 5
            }
        }
    }
    """
    lookahead_config = config_dict.get('policy', {}).get('lookahead', {})
    
    config = LookaheadConfig(
        enabled=lookahead_config.get('enabled', True),
        depth=lookahead_config.get('depth', 1),
        branch_cap=lookahead_config.get('branch_cap', 16),
        time_cap_ms=lookahead_config.get('time_cap_ms', 5)
    )
    
    return OnePlyLookahead(config)


if __name__ == "__main__":
    # Test the lookahead search
    from simulator.toyworld import ToyWorld
    
    print("Testing 1-ply lookahead search...")
    
    # Create test world
    world = ToyWorld(seed=1337, config={'num_disks': 3})
    
    # Create lookahead with test config
    test_config = LookaheadConfig(enabled=True, branch_cap=8, time_cap_ms=10)
    lookahead = OnePlyLookahead(test_config)
    
    print(f"Initial state: {world.state}")
    print(f"Initial risk: {world.state.get_risk():.3f}")
    
    # Get valid actions
    valid_actions = world.get_valid_actions()
    print(f"Valid actions: {len(valid_actions)}")
    
    # Select action with lookahead
    chosen_action, decision_info = lookahead.select_action(world, valid_actions)
    
    print(f"\nChosen action: {chosen_action}")
    print(f"Simulated branches: {decision_info['simulated_branches']}")
    print(f"Decision time: {decision_info['decision_time_ms']:.1f}ms")
    print(f"Best evaluation: Δrisk={decision_info['chosen_evaluation'].delta_risk:.6f}")
    
    # Execute the chosen action
    new_state, cost, done, info = world.step(chosen_action)
    print(f"New risk after action: {new_state.get_risk():.3f}")
    
    # Show telemetry
    lookahead.log_telemetry_summary()
    
    print("✅ 1-ply lookahead test completed!")