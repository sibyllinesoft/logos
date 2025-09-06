"""VOI chooser component for hypothesis refinement.

Implements the main VOI loop that selects which hypothesis refinements
to attempt based on PUCT-style scoring and information value estimates.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
import logging
from enum import Enum

from .sub_goals import SubGoal, SubGoalType, SubGoalManager
from .puct_scorer import PUCTScorer, PUCTNode
from .information_gain import InformationGainEstimator, InformationMetrics

logger = logging.getLogger(__name__)


class RefinementOutcome(Enum):
    """Possible outcomes of hypothesis refinement."""
    
    SUCCESS = "success"  # Refinement improved hypothesis
    FAILURE = "failure"  # Refinement failed or made things worse
    PARTIAL = "partial"  # Some improvement but not fully successful
    NO_CHANGE = "no_change"  # No significant change observed
    ERROR = "error"  # Error during refinement process


@dataclass
class RefinementResult:
    """Result of a hypothesis refinement attempt."""
    
    outcome: RefinementOutcome
    information_gained: float
    cost_incurred: float
    new_predictions: Dict[str, Any]
    confidence_change: float
    error_description: Optional[str] = None
    
    @property
    def success_value(self) -> float:
        """Numeric value representing success (0-1 scale)."""
        value_map = {
            RefinementOutcome.SUCCESS: 1.0,
            RefinementOutcome.PARTIAL: 0.6,
            RefinementOutcome.NO_CHANGE: 0.2,
            RefinementOutcome.FAILURE: 0.0,
            RefinementOutcome.ERROR: 0.0
        }
        return value_map.get(self.outcome, 0.0)
    
    @property
    def information_efficiency(self) -> float:
        """Information gained per unit cost."""
        if self.cost_incurred == 0:
            return self.information_gained
        return self.information_gained / self.cost_incurred


class VOIChooser:
    """Value of Information chooser for hypothesis refinement.
    
    Implements the VOI loop that picks sub-hypotheses whose refinement
    maximizes expected error reduction using PUCT-style scoring.
    """
    
    def __init__(self, 
                 exploration_constant: float = 1.4,
                 max_iterations: int = 100,
                 convergence_threshold: float = 0.01,
                 cost_budget: float = 100.0):
        
        self.puct_scorer = PUCTScorer(exploration_constant=exploration_constant)
        self.info_gain_estimator = InformationGainEstimator()
        self.sub_goal_manager = SubGoalManager()
        
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.cost_budget = cost_budget
        self.cost_spent = 0.0
        
        # VOI loop state
        self.current_hypotheses: Dict[str, Any] = {}
        self.refinement_history: List[RefinementResult] = []
        self.iteration_count = 0
        
        logger.info(f"Initialized VOI chooser with budget={cost_budget}, "
                   f"max_iterations={max_iterations}")
    
    def select_best_refinement(self, hypotheses: Dict[str, Any], 
                              sub_goals: List[SubGoal]) -> Optional[Tuple[str, SubGoal]]:
        """Select the best hypothesis-subgoal pair for refinement.
        
        Args:
            hypotheses: Dict mapping hypothesis IDs to hypothesis objects
            sub_goals: List of available refinement sub-goals
            
        Returns:
            Tuple of (hypothesis_id, sub_goal) or None if no good refinement found
        """
        try:
            if not hypotheses or not sub_goals:
                logger.warning("No hypotheses or sub-goals provided")
                return None
            
            # Update current hypotheses
            self.current_hypotheses = hypotheses.copy()
            
            # Initialize PUCT tree if needed
            root = self.puct_scorer.get_root_node(create_if_missing=True)
            
            # Add sub-goals to manager
            for i, sub_goal in enumerate(sub_goals):
                goal_id = f"goal_{i}"
                self.sub_goal_manager.add_sub_goal(goal_id, sub_goal)
            
            # Expand root node with hypothesis-subgoal combinations
            self._expand_refinement_options(root, hypotheses, sub_goals)
            
            # Run PUCT selection to find best option
            best_option = self._run_puct_selection()
            
            if best_option:
                hyp_id, sub_goal = best_option
                logger.info(f"Selected refinement: hypothesis={hyp_id}, "
                           f"sub_goal={sub_goal.description}")
                return best_option
            
            logger.warning("No suitable refinement option found")
            return None
            
        except Exception as e:
            logger.error(f"Error in refinement selection: {e}")
            return None
    
    def estimate_information_value(self, hypothesis: Any, sub_goal: SubGoal) -> float:
        """Estimate information value of refining hypothesis with sub_goal.
        
        Args:
            hypothesis: Hypothesis object to refine
            sub_goal: Sub-goal defining the refinement operation
            
        Returns:
            Estimated information value (higher is better)
        """
        try:
            # Get current predictions from hypothesis
            current_predictions = self._extract_predictions(hypothesis)
            
            # Simulate refined predictions
            refined_predictions = self._simulate_refined_predictions(
                hypothesis, sub_goal, current_predictions
            )
            
            # Estimate information gain
            info_metrics = self.info_gain_estimator.estimate_comprehensive_gain(
                current_predictions, refined_predictions
            )
            
            # Adjust by success probability and cost
            success_prob = self.info_gain_estimator.estimate_refinement_success_probability(
                hypothesis, sub_goal
            )
            
            expected_value = (
                success_prob * info_metrics.total_information_gain - 
                sub_goal.expected_cost * 0.1  # Small cost penalty
            )
            
            logger.debug(f"Estimated information value: {expected_value:.3f} "
                        f"(gain={info_metrics.total_information_gain:.3f}, "
                        f"success_prob={success_prob:.3f}, cost={sub_goal.expected_cost:.3f})")
            
            return max(0.0, expected_value)
            
        except Exception as e:
            logger.error(f"Error estimating information value: {e}")
            return 0.0
    
    def execute_refinement(self, hypothesis: Any, sub_goal: SubGoal) -> RefinementResult:
        """Execute a hypothesis refinement operation.
        
        Args:
            hypothesis: Hypothesis to refine
            sub_goal: Refinement operation to perform
            
        Returns:
            Result of the refinement attempt
        """
        try:
            # Check cost budget
            if self.cost_spent + sub_goal.expected_cost > self.cost_budget:
                return RefinementResult(
                    outcome=RefinementOutcome.ERROR,
                    information_gained=0.0,
                    cost_incurred=0.0,
                    new_predictions={},
                    confidence_change=0.0,
                    error_description="Budget exceeded"
                )
            
            # Record cost
            self.cost_spent += sub_goal.expected_cost
            
            # Get baseline predictions
            current_predictions = self._extract_predictions(hypothesis)
            
            # Perform refinement based on sub-goal type
            result = self._perform_refinement_operation(hypothesis, sub_goal, current_predictions)
            
            # Record result
            self.refinement_history.append(result)
            self.iteration_count += 1
            
            # Update PUCT scorer with outcome
            if hasattr(sub_goal, 'node_id'):
                self.puct_scorer.update_node_value(
                    sub_goal.node_id, result.success_value, result.information_gained
                )
            
            logger.info(f"Refinement executed: outcome={result.outcome.value}, "
                       f"info_gained={result.information_gained:.3f}, "
                       f"cost={result.cost_incurred:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error executing refinement: {e}")
            return RefinementResult(
                outcome=RefinementOutcome.ERROR,
                information_gained=0.0,
                cost_incurred=sub_goal.expected_cost,
                new_predictions={},
                confidence_change=0.0,
                error_description=str(e)
            )
    
    def run_voi_loop(self, initial_hypotheses: Dict[str, Any],
                    available_sub_goals: List[SubGoal]) -> Dict[str, Any]:
        """Run the complete VOI refinement loop.
        
        Iteratively selects and executes refinements until convergence
        or resource limits are reached.
        
        Args:
            initial_hypotheses: Starting hypotheses to refine
            available_sub_goals: Available refinement operations
            
        Returns:
            Dict with final hypotheses and refinement statistics
        """
        try:
            hypotheses = initial_hypotheses.copy()
            iteration = 0
            
            logger.info(f"Starting VOI loop with {len(hypotheses)} hypotheses, "
                       f"{len(available_sub_goals)} sub-goals")
            
            while iteration < self.max_iterations and self.cost_spent < self.cost_budget:
                # Select best refinement
                refinement_option = self.select_best_refinement(hypotheses, available_sub_goals)
                
                if refinement_option is None:
                    logger.info("No more beneficial refinements found")
                    break
                
                hyp_id, sub_goal = refinement_option
                hypothesis = hypotheses[hyp_id]
                
                # Execute refinement
                result = self.execute_refinement(hypothesis, sub_goal)
                
                # Update hypothesis based on result
                if result.outcome in [RefinementOutcome.SUCCESS, RefinementOutcome.PARTIAL]:
                    # Apply refinement to hypothesis (placeholder)
                    hypotheses[hyp_id] = self._apply_refinement_result(hypothesis, result)
                
                # Check for convergence
                if self._check_convergence():
                    logger.info(f"Converged after {iteration + 1} iterations")
                    break
                
                iteration += 1
            
            # Compile final results
            results = {
                "final_hypotheses": hypotheses,
                "iterations_completed": iteration,
                "total_cost_spent": self.cost_spent,
                "refinement_history": self.refinement_history,
                "convergence_achieved": self._check_convergence(),
                "final_statistics": self._compile_final_statistics()
            }
            
            logger.info(f"VOI loop completed: {iteration} iterations, "
                       f"cost={self.cost_spent:.2f}/{self.cost_budget:.2f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in VOI loop: {e}")
            return {
                "final_hypotheses": initial_hypotheses,
                "error": str(e),
                "iterations_completed": iteration,
                "total_cost_spent": self.cost_spent
            }
    
    def _expand_refinement_options(self, root_node: PUCTNode, 
                                 hypotheses: Dict[str, Any],
                                 sub_goals: List[SubGoal]) -> None:
        """Expand root node with all hypothesis-subgoal combinations."""
        option_count = 0
        
        for hyp_id, hypothesis in hypotheses.items():
            for i, sub_goal in enumerate(sub_goals):
                # Create combined node ID
                node_id = f"{hyp_id}_goal_{i}"
                
                # Estimate information value for this combination
                info_value = self.estimate_information_value(hypothesis, sub_goal)
                
                # Create PUCT node
                node = self.puct_scorer.create_node(
                    node_id=node_id,
                    sub_goal=sub_goal,
                    parent=root_node
                )
                
                # Store combination info in node
                node.expected_information_gain = info_value
                node.prior_probability = sub_goal.success_probability
                
                # Store mapping for retrieval
                setattr(sub_goal, 'node_id', node_id)
                setattr(sub_goal, 'hypothesis_id', hyp_id)
                
                option_count += 1
        
        root_node.is_expanded = True
        logger.debug(f"Expanded root with {option_count} refinement options")
    
    def _run_puct_selection(self) -> Optional[Tuple[str, SubGoal]]:
        """Run PUCT tree search to select best refinement option."""
        # Run several PUCT simulations
        num_simulations = min(50, len(self.puct_scorer.root_node.children) * 5)
        
        for _ in range(num_simulations):
            # Select path using PUCT scores
            path = self.puct_scorer.select_path()
            
            if not path:
                continue
            
            leaf = path[-1]
            
            # Evaluate leaf node (simulate refinement outcome)
            value = self._evaluate_refinement_option(leaf)
            
            # Backup value
            self.puct_scorer.backup_value(path, value)
        
        # Select best option based on final scores
        best_node_id = self.puct_scorer.get_best_action()
        
        if best_node_id and best_node_id in self.puct_scorer.node_cache:
            best_node = self.puct_scorer.node_cache[best_node_id]
            
            # Find corresponding hypothesis and sub-goal
            for goal_id, sub_goal in self.sub_goal_manager.sub_goals.items():
                if hasattr(sub_goal, 'node_id') and sub_goal.node_id == best_node_id:
                    hyp_id = getattr(sub_goal, 'hypothesis_id', None)
                    if hyp_id:
                        return hyp_id, sub_goal
        
        return None
    
    def _evaluate_refinement_option(self, node: PUCTNode) -> float:
        """Evaluate a refinement option for PUCT simulation."""
        # Use expected information gain adjusted by success probability
        base_value = node.expected_information_gain * node.success_probability
        
        # Add some noise for exploration
        noise = np.random.normal(0, 0.1)
        return max(0.0, base_value + noise)
    
    def _extract_predictions(self, hypothesis: Any) -> Dict[str, Any]:
        """Extract predictions from a hypothesis object."""
        # Placeholder - extract predictions based on hypothesis structure
        if hasattr(hypothesis, 'predictions'):
            return hypothesis.predictions
        elif hasattr(hypothesis, 'predict'):
            # Try to get predictions via method call
            try:
                return hypothesis.predict()
            except Exception:
                pass
        
        # Default fallback
        return {"default_prediction": 0.5}
    
    def _simulate_refined_predictions(self, hypothesis: Any, sub_goal: SubGoal,
                                    current_predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate what predictions would look like after refinement."""
        # Placeholder simulation based on sub-goal type
        refined = current_predictions.copy()
        
        if sub_goal.goal_type == SubGoalType.EXPAND_OPERATION:
            # Assume expansion improves confidence
            for key in refined:
                if isinstance(refined[key], dict) and 'confidence' in refined[key]:
                    refined[key]['confidence'] = min(1.0, refined[key]['confidence'] * 1.1)
        
        elif sub_goal.goal_type == SubGoalType.TEST_SPECIFIC_CASE:
            # Assume testing adds new prediction
            refined['new_case_prediction'] = {'value': 0.7, 'confidence': 0.8}
        
        # Add small random variation
        for key, value in refined.items():
            if isinstance(value, (int, float)):
                refined[key] = value + np.random.normal(0, 0.05)
        
        return refined
    
    def _perform_refinement_operation(self, hypothesis: Any, sub_goal: SubGoal,
                                    current_predictions: Dict[str, Any]) -> RefinementResult:
        """Perform the actual refinement operation."""
        # Placeholder implementation - would integrate with actual refinement system
        
        # Simulate success based on sub-goal success probability
        success = np.random.random() < sub_goal.success_probability
        
        if success:
            outcome = RefinementOutcome.SUCCESS
            info_gained = sub_goal.information_potential * np.random.uniform(0.8, 1.2)
            confidence_change = 0.1
        else:
            outcome = RefinementOutcome.FAILURE
            info_gained = 0.0
            confidence_change = -0.05
        
        # Generate refined predictions
        refined_predictions = self._simulate_refined_predictions(
            hypothesis, sub_goal, current_predictions
        )
        
        return RefinementResult(
            outcome=outcome,
            information_gained=info_gained,
            cost_incurred=sub_goal.expected_cost,
            new_predictions=refined_predictions,
            confidence_change=confidence_change
        )
    
    def _apply_refinement_result(self, hypothesis: Any, result: RefinementResult) -> Any:
        """Apply refinement result to update hypothesis."""
        # Placeholder - would update hypothesis based on result
        # For now, just return the original hypothesis
        return hypothesis
    
    def _check_convergence(self) -> bool:
        """Check if refinement process has converged."""
        if len(self.refinement_history) < 3:
            return False
        
        # Check if recent information gains are below threshold
        recent_gains = [r.information_gained for r in self.refinement_history[-3:]]
        avg_recent_gain = np.mean(recent_gains)
        
        return avg_recent_gain < self.convergence_threshold
    
    def _compile_final_statistics(self) -> Dict[str, Any]:
        """Compile final statistics about the refinement process."""
        if not self.refinement_history:
            return {}
        
        outcomes = [r.outcome.value for r in self.refinement_history]
        info_gains = [r.information_gained for r in self.refinement_history]
        costs = [r.cost_incurred for r in self.refinement_history]
        
        return {
            "total_refinements": len(self.refinement_history),
            "success_rate": sum(1 for o in outcomes if o == "success") / len(outcomes),
            "average_information_gain": np.mean(info_gains),
            "total_information_gained": sum(info_gains),
            "average_cost_per_refinement": np.mean(costs),
            "information_efficiency": sum(info_gains) / max(sum(costs), 1e-6),
            "puct_statistics": self.puct_scorer.get_statistics(),
            "subgoal_statistics": self.sub_goal_manager.get_refinement_statistics()
        }
    
    def reset(self) -> None:
        """Reset the VOI chooser state for a new refinement session."""
        self.puct_scorer.reset()
        self.sub_goal_manager = SubGoalManager()
        self.refinement_history.clear()
        self.current_hypotheses.clear()
        self.cost_spent = 0.0
        self.iteration_count = 0
        
        logger.info("VOI chooser state reset")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status of the VOI chooser."""
        return {
            "iteration_count": self.iteration_count,
            "cost_spent": self.cost_spent,
            "cost_budget": self.cost_budget,
            "budget_remaining": self.cost_budget - self.cost_spent,
            "refinements_completed": len(self.refinement_history),
            "convergence_status": self._check_convergence(),
            "active_hypotheses": len(self.current_hypotheses),
            "active_subgoals": len(self.sub_goal_manager.sub_goals)
        }