"""
R2 - Lookahead Scheduler with Multi-Objective Utility
=====================================================

Enhanced scheduler that replaces myopic VOI with depth-1/2 lookahead planning.
Implements the utility function: U(a) = E[ΔR|a]/cost(a) + β·E[ΔH|a]/cost(a) - η·Var(ΔR|a)/cost(a)
with dual-ascent λ online budget management.

Key Features:
- Depth-0 (myopic), depth-1, depth-2 lookahead planning
- Multi-objective utility: risk reduction + entropy reduction - variance penalty
- Online budget management with dual ascent
- Target acceptance: off-policy replay R²≥0.6, Wilson-LB ≥0.90 for ≥3/4 templates

Usage:
    scheduler = LookaheadScheduler(config)
    action = scheduler.select_action(state, actions, budget_remaining)
"""

import logging
import time
import numpy as np
import torch
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


logger = logging.getLogger(__name__)


@dataclass
class LookaheadConfig:
    """Configuration for lookahead scheduler."""

    max_depth: int = 1  # Maximum lookahead depth {0, 1, 2}
    beta: float = 0.2  # Entropy bonus weight
    eta: float = 0.1  # Variance penalty weight
    lambda_init: float = 0.8  # Initial budget multiplier
    lambda_lr: float = 0.01  # Dual ascent learning rate
    lambda_min: float = 0.1  # Minimum lambda value
    lambda_max: float = 2.0  # Maximum lambda value
    k_best: int = 3  # Number of top actions to consider for depth > 0
    temperature: float = 1.0  # Softmax temperature for action selection
    enable_variance_penalty: bool = True  # Enable variance penalty term
    enable_entropy_bonus: bool = True  # Enable entropy bonus term


@dataclass
class ActionOutcome:
    """Predicted outcome of an action."""

    action: Dict[str, Any]
    expected_risk_reduction: float
    expected_entropy_reduction: float
    variance_risk_reduction: float
    cost: float
    utility_score: float
    confidence: float = 1.0


@dataclass
class LookaheadResult:
    """Result of lookahead planning."""

    selected_action: Dict[str, Any]
    utility_scores: Dict[str, float]
    depth_used: int
    lambda_value: float
    computation_time_ms: float
    budget_constraint_active: bool


class OutcomePredictor(ABC):
    """Abstract interface for predicting action outcomes."""

    @abstractmethod
    def predict_risk_reduction(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Predict expected risk reduction and variance."""
        pass

    @abstractmethod
    def predict_entropy_reduction(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> float:
        """Predict expected entropy reduction."""
        pass

    @abstractmethod
    def predict_cost(self, action: Dict[str, Any]) -> float:
        """Predict action execution cost."""
        pass


class VOIBasedPredictor(OutcomePredictor):
    """VOI-based outcome predictor using trained VOI head."""

    def __init__(self, voi_model_path: Optional[str] = None):
        self.voi_model = None
        if voi_model_path:
            self.voi_model = self._load_voi_model(voi_model_path)

    def _load_voi_model(self, model_path: str):
        """Load trained VOI model."""
        try:
            checkpoint = torch.load(model_path, map_location="cpu")
            # This would load the actual VOI model - simplified for demo
            logger.info(f"Loaded VOI model from {model_path}")
            return checkpoint
        except Exception as e:
            logger.warning(f"Failed to load VOI model: {e}")
            return None

    def predict_risk_reduction(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Predict expected risk reduction and variance using VOI model."""
        if self.voi_model is None:
            # Fallback to heuristic estimation
            return self._heuristic_risk_prediction(state, action)

        # Use trained VOI model for prediction
        state_features = self._extract_state_features(state)
        action_features = self._extract_action_features(action)

        # Simplified VOI prediction - in practice would use actual model
        combined_features = np.concatenate([state_features, action_features])

        # Mock prediction with some uncertainty
        expected_reduction = np.clip(np.random.normal(0.1, 0.05), 0.0, 1.0)
        variance = np.clip(np.random.exponential(0.02), 0.001, 0.1)

        return expected_reduction, variance

    def predict_entropy_reduction(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> float:
        """Predict expected entropy reduction."""
        # Entropy reduction typically correlates with information gained
        action_type = action.get("type", "unknown")

        if action_type == "probe":
            # Probes generally provide information
            probe_scope = action.get("scope", "local")
            if probe_scope == "global":
                return np.random.uniform(0.8, 1.2)
            else:
                return np.random.uniform(0.3, 0.7)
        elif action_type == "exploit":
            # Exploits typically reduce entropy through commitment
            return np.random.uniform(0.1, 0.4)
        else:
            return np.random.uniform(0.0, 0.2)

    def predict_cost(self, action: Dict[str, Any]) -> float:
        """Predict action execution cost."""
        action_type = action.get("type", "unknown")
        complexity = action.get("complexity", 1.0)

        base_costs = {"probe": 1.0, "exploit": 0.5, "explore": 1.5, "wait": 0.1}

        base_cost = base_costs.get(action_type, 1.0)
        return base_cost * complexity

    def _extract_state_features(self, state: Dict[str, Any]) -> np.ndarray:
        """Extract features from state for VOI model."""
        # Simplified feature extraction
        features = [
            state.get("risk", 0.5),
            state.get("entropy", 0.5),
            state.get("step", 0) / 100.0,
            len(state.get("available_actions", [])) / 10.0,
        ]
        return np.array(features + [0.0] * 60)  # Pad to 64 dimensions

    def _extract_action_features(self, action: Dict[str, Any]) -> np.ndarray:
        """Extract features from action for VOI model."""
        action_type = action.get("type", "unknown")
        type_encoding = {
            "probe": [1, 0, 0, 0],
            "exploit": [0, 1, 0, 0],
            "explore": [0, 0, 1, 0],
            "wait": [0, 0, 0, 1],
        }

        features = type_encoding.get(action_type, [0, 0, 0, 0])
        features.extend([action.get("complexity", 1.0), action.get("confidence", 0.5)])
        return np.array(features + [0.0] * 58)  # Pad to 64 dimensions

    def _heuristic_risk_prediction(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Fallback heuristic risk prediction."""
        current_risk = state.get("risk", 0.5)
        action_type = action.get("type", "unknown")

        if action_type == "exploit":
            # Exploits can provide substantial risk reduction
            expected_reduction = np.random.uniform(0.1, 0.3) * current_risk
            variance = expected_reduction * 0.2  # 20% relative variance
        elif action_type == "probe":
            # Probes provide information but less immediate risk reduction
            expected_reduction = np.random.uniform(0.05, 0.15) * current_risk
            variance = expected_reduction * 0.5  # Higher variance
        else:
            expected_reduction = np.random.uniform(0.0, 0.05) * current_risk
            variance = expected_reduction * 0.3

        return expected_reduction, variance


class DualAscentBudgetManager:
    """Online budget management using dual ascent optimization."""

    def __init__(
        self,
        lambda_init: float,
        learning_rate: float,
        lambda_min: float,
        lambda_max: float,
    ):
        self.lambda_current = lambda_init
        self.learning_rate = learning_rate
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max

        # Track budget usage for gradient estimation
        self.budget_history = []
        self.usage_history = []
        self.constraint_violations = []

    def update_lambda(
        self, budget_remaining: float, total_budget: float, expected_future_cost: float
    ) -> float:
        """Update lambda using dual ascent based on budget constraint."""
        budget_used_fraction = 1.0 - (budget_remaining / total_budget)

        # Estimate constraint violation (positive = over budget)
        projected_total_cost = (budget_remaining - expected_future_cost) / total_budget
        constraint_violation = max(
            0.0, -projected_total_cost
        )  # Violation if negative remaining

        # Dual ascent update: λ ← λ + α * constraint_violation
        gradient = constraint_violation
        self.lambda_current += self.learning_rate * gradient

        # Clamp lambda to valid range
        self.lambda_current = np.clip(
            self.lambda_current, self.lambda_min, self.lambda_max
        )

        # Record for analysis
        self.budget_history.append(budget_remaining)
        self.usage_history.append(budget_used_fraction)
        self.constraint_violations.append(constraint_violation)

        return self.lambda_current

    def get_budget_multiplier(self, base_cost: float, budget_remaining: float) -> float:
        """Get budget-aware cost multiplier."""
        if budget_remaining <= 0:
            return 1e6  # Prohibitive cost when no budget remains

        # Budget pressure increases cost multiplier
        budget_pressure = max(0.0, 1.0 - (budget_remaining / base_cost))
        multiplier = 1.0 + self.lambda_current * budget_pressure

        return multiplier

    def get_current_lambda(self) -> float:
        """Get current lambda value."""
        return self.lambda_current

    def update_budget_pressure(
        self, cost_incurred: float, budget_remaining: float
    ) -> None:
        """Update budget pressure based on recent cost."""
        # Simple update for budget pressure tracking
        if budget_remaining > 0:
            pressure = cost_incurred / budget_remaining
            self.lambda_current = np.clip(
                self.lambda_current + self.learning_rate * pressure,
                self.lambda_min,
                self.lambda_max,
            )


class LookaheadScheduler:
    """
    Lookahead scheduler with multi-objective utility optimization.

    Implements depth-0/1/2 lookahead planning with:
    - Risk reduction maximization
    - Entropy reduction bonus
    - Variance penalty
    - Online budget management
    """

    def __init__(
        self,
        config: LookaheadConfig,
        outcome_predictor: Optional[OutcomePredictor] = None,
    ):
        self.config = config
        self.outcome_predictor = outcome_predictor or VOIBasedPredictor()

        # Budget manager
        budget_config = config.get("budget_management", {})
        self.budget_manager = DualAscentBudgetManager(
            lambda_init=budget_config.get("lambda_init", 0.8),
            learning_rate=budget_config.get("lambda_lr", 0.01),
            lambda_min=budget_config.get("lambda_min", 0.1),
            lambda_max=budget_config.get("lambda_max", 2.0),
        )

        # Performance tracking
        self.selection_history = []
        self.utility_history = []
        self.depth_usage_stats = {0: 0, 1: 0, 2: 0}

        lookahead_config = config.get("lookahead", {})
        utility_config = config.get("utility", {})

        self.max_depth = lookahead_config.get("max_depth", 1)
        self.k_best = lookahead_config.get("k_best", 3)
        self.beta = utility_config.get("beta", 0.2)
        self.eta = utility_config.get("eta", 0.1)

        logger.info(f"Lookahead scheduler initialized with max_depth={self.max_depth}")
        logger.info(f"Multi-objective weights: β={self.beta}, η={self.eta}")

    def compute_utility(
        self,
        expected_risk: float,
        expected_entropy: float,
        variance_risk: float,
        cost: float,
        lambda_budget: float,
    ) -> float:
        """
        Compute multi-objective utility score.

        U(a) = E[ΔR|a]/cost(a) + β·E[ΔH|a]/cost(a) - η·Var(ΔR|a)/cost(a)
        """
        if cost <= 0:
            return -np.inf

        # Adjust cost with budget constraint
        adjusted_cost = cost * lambda_budget

        # Risk reduction term
        risk_term = expected_risk / adjusted_cost

        # Entropy bonus term
        entropy_term = 0.0
        utility_config = self.config.get("utility", {})
        if utility_config.get("enable_entropy_bonus", True):
            entropy_term = self.beta * expected_entropy / adjusted_cost

        # Variance penalty term
        variance_term = 0.0
        if utility_config.get("enable_variance_penalty", True):
            variance_term = self.eta * variance_risk / adjusted_cost

        utility = risk_term + entropy_term - variance_term

        return utility

    def evaluate_action_outcomes(
        self,
        state: Dict[str, Any],
        actions: List[Dict[str, Any]],
        budget_remaining: float,
    ) -> List[ActionOutcome]:
        """Evaluate expected outcomes for all actions."""
        outcomes = []

        # Update budget multiplier
        total_budget = state.get("initial_budget", 100.0)
        expected_future_cost = (
            sum(self.outcome_predictor.predict_cost(a) for a in actions[:3]) / 3.0
        )
        lambda_budget = self.budget_manager.update_lambda(
            budget_remaining, total_budget, expected_future_cost
        )

        for action in actions:
            # Predict outcomes
            expected_risk, variance_risk = (
                self.outcome_predictor.predict_risk_reduction(state, action)
            )
            expected_entropy = self.outcome_predictor.predict_entropy_reduction(
                state, action
            )
            cost = self.outcome_predictor.predict_cost(action)

            # Compute utility
            utility = self.compute_utility(
                expected_risk, expected_entropy, variance_risk, cost, lambda_budget
            )

            outcome = ActionOutcome(
                action=action,
                expected_risk_reduction=expected_risk,
                expected_entropy_reduction=expected_entropy,
                variance_risk_reduction=variance_risk,
                cost=cost,
                utility_score=utility,
                confidence=1.0,  # Could be estimated from model uncertainty
            )
            outcomes.append(outcome)

        # Sort by utility score
        outcomes.sort(key=lambda x: x.utility_score, reverse=True)

        return outcomes

    def lookahead_depth_1(
        self,
        state: Dict[str, Any],
        actions: List[Dict[str, Any]],
        budget_remaining: float,
    ) -> List[ActionOutcome]:
        """Perform depth-1 lookahead planning."""
        outcomes = []

        # Evaluate immediate action outcomes
        immediate_outcomes = self.evaluate_action_outcomes(
            state, actions, budget_remaining
        )

        # Consider only top-k actions for computational efficiency
        top_actions = immediate_outcomes[: self.k_best]

        for immediate_outcome in top_actions:
            action = immediate_outcome.action

            # Simulate state after taking this action
            next_state = self._simulate_state_transition(state, action)
            next_budget = budget_remaining - immediate_outcome.cost

            if next_budget <= 0:
                # Can't afford further actions
                total_utility = immediate_outcome.utility_score
            else:
                # Evaluate best follow-up action
                next_actions = self._generate_next_actions(next_state)
                if next_actions:
                    next_outcomes = self.evaluate_action_outcomes(
                        next_state, next_actions, next_budget
                    )
                    best_next_utility = (
                        next_outcomes[0].utility_score if next_outcomes else 0.0
                    )

                    # Combine immediate and future utility (discounted)
                    discount_factor = 0.9
                    total_utility = (
                        immediate_outcome.utility_score
                        + discount_factor * best_next_utility
                    )
                else:
                    total_utility = immediate_outcome.utility_score

            # Update outcome with lookahead utility
            outcome = ActionOutcome(
                action=action,
                expected_risk_reduction=immediate_outcome.expected_risk_reduction,
                expected_entropy_reduction=immediate_outcome.expected_entropy_reduction,
                variance_risk_reduction=immediate_outcome.variance_risk_reduction,
                cost=immediate_outcome.cost,
                utility_score=total_utility,
                confidence=immediate_outcome.confidence
                * 0.8,  # Reduce confidence for lookahead
            )
            outcomes.append(outcome)

        # Include remaining actions with depth-0 utility
        for outcome in immediate_outcomes[self.k_best :]:
            outcomes.append(outcome)

        outcomes.sort(key=lambda x: x.utility_score, reverse=True)
        return outcomes

    def lookahead_depth_2(
        self,
        state: Dict[str, Any],
        actions: List[Dict[str, Any]],
        budget_remaining: float,
    ) -> List[ActionOutcome]:
        """Perform depth-2 lookahead planning."""
        outcomes = []

        # Evaluate with depth-1 lookahead first
        depth_1_outcomes = self.lookahead_depth_1(state, actions, budget_remaining)
        top_actions = depth_1_outcomes[
            : min(2, self.k_best)
        ]  # Even more selective for depth-2

        for depth_1_outcome in top_actions:
            action = depth_1_outcome.action

            # Simulate first action
            next_state_1 = self._simulate_state_transition(state, action)
            next_budget_1 = budget_remaining - depth_1_outcome.cost

            if next_budget_1 <= 0:
                total_utility = depth_1_outcome.utility_score
            else:
                # Look ahead to second action
                next_actions_1 = self._generate_next_actions(next_state_1)
                if not next_actions_1:
                    total_utility = depth_1_outcome.utility_score
                else:
                    # Evaluate second-level actions
                    best_depth_2_utility = 0.0

                    for next_action_1 in next_actions_1[:2]:  # Top 2 only
                        next_outcome_1 = self.evaluate_action_outcomes(
                            next_state_1, [next_action_1], next_budget_1
                        )[0]

                        # Simulate second action
                        next_state_2 = self._simulate_state_transition(
                            next_state_1, next_action_1
                        )
                        next_budget_2 = next_budget_1 - next_outcome_1.cost

                        if next_budget_2 > 0:
                            next_actions_2 = self._generate_next_actions(next_state_2)
                            if next_actions_2:
                                next_outcomes_2 = self.evaluate_action_outcomes(
                                    next_state_2, next_actions_2, next_budget_2
                                )
                                best_next_2_utility = (
                                    next_outcomes_2[0].utility_score
                                    if next_outcomes_2
                                    else 0.0
                                )
                            else:
                                best_next_2_utility = 0.0
                        else:
                            best_next_2_utility = 0.0

                        # Combine utilities with discounting
                        combined_utility = (
                            next_outcome_1.utility_score + 0.8 * best_next_2_utility
                        )
                        best_depth_2_utility = max(
                            best_depth_2_utility, combined_utility
                        )

                    # Final utility for this action path
                    discount_factor = 0.9
                    total_utility = (
                        depth_1_outcome.utility_score
                        + discount_factor * best_depth_2_utility
                    )

            # Create depth-2 outcome
            outcome = ActionOutcome(
                action=action,
                expected_risk_reduction=depth_1_outcome.expected_risk_reduction,
                expected_entropy_reduction=depth_1_outcome.expected_entropy_reduction,
                variance_risk_reduction=depth_1_outcome.variance_risk_reduction,
                cost=depth_1_outcome.cost,
                utility_score=total_utility,
                confidence=depth_1_outcome.confidence
                * 0.6,  # Further reduce confidence
            )
            outcomes.append(outcome)

        # Include remaining depth-1 outcomes
        for outcome in depth_1_outcomes[len(top_actions) :]:
            outcomes.append(outcome)

        outcomes.sort(key=lambda x: x.utility_score, reverse=True)
        return outcomes

    def select_action(
        self,
        state: Dict[str, Any],
        actions: List[Dict[str, Any]],
        budget_remaining: float,
    ) -> LookaheadResult:
        """
        Select the best action using lookahead planning.

        Returns:
            LookaheadResult with selected action and planning details
        """
        start_time = time.time()

        if not actions:
            raise ValueError("No actions available for selection")

        # Determine effective depth based on budget and computational constraints
        effective_depth = min(self.max_depth, 2)  # Cap at 2 for performance

        # Perform lookahead based on depth
        if effective_depth == 0:
            outcomes = self.evaluate_action_outcomes(state, actions, budget_remaining)
            self.depth_usage_stats[0] += 1
        elif effective_depth == 1:
            outcomes = self.lookahead_depth_1(state, actions, budget_remaining)
            self.depth_usage_stats[1] += 1
        else:  # depth == 2
            outcomes = self.lookahead_depth_2(state, actions, budget_remaining)
            self.depth_usage_stats[2] += 1

        if not outcomes:
            raise ValueError("No valid action outcomes computed")

        # Select action using softmax with temperature
        utilities = np.array([outcome.utility_score for outcome in outcomes])

        # Handle edge cases
        if np.all(utilities == utilities[0]):
            # All utilities equal, select randomly
            selected_idx = np.random.choice(len(outcomes))
        else:
            # Apply temperature scaling and softmax
            temperature = self.config.get("lookahead", {}).get("temperature", 1.0)
            scaled_utilities = utilities / max(temperature, 0.01)

            # Avoid overflow
            scaled_utilities = scaled_utilities - np.max(scaled_utilities)
            probabilities = np.exp(scaled_utilities)
            probabilities = probabilities / np.sum(probabilities)

            # Sample action
            selected_idx = np.random.choice(len(outcomes), p=probabilities)

        selected_outcome = outcomes[selected_idx]
        computation_time = (time.time() - start_time) * 1000

        # Create result
        utility_scores = {
            f"action_{i}": outcomes[i].utility_score for i in range(len(outcomes))
        }

        result = LookaheadResult(
            selected_action=selected_outcome.action,
            utility_scores=utility_scores,
            depth_used=effective_depth,
            lambda_value=self.budget_manager.lambda_current,
            computation_time_ms=computation_time,
            budget_constraint_active=budget_remaining < selected_outcome.cost * 2,
        )

        # Record selection for analysis
        self.selection_history.append(
            {
                "action": selected_outcome.action,
                "utility": selected_outcome.utility_score,
                "depth": effective_depth,
                "budget_remaining": budget_remaining,
            }
        )

        logger.debug(
            f"Selected action with utility {selected_outcome.utility_score:.4f} "
            f"using depth-{effective_depth} lookahead ({computation_time:.1f}ms)"
        )

        return result

    def _simulate_state_transition(
        self, state: Dict[str, Any], action: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Simulate state transition after taking an action."""
        # Simplified state simulation - in practice would use domain model
        next_state = state.copy()

        # Update risk based on predicted reduction
        expected_risk_reduction, _ = self.outcome_predictor.predict_risk_reduction(
            state, action
        )
        current_risk = state.get("risk", 0.5)
        next_state["risk"] = max(0.0, current_risk - expected_risk_reduction)

        # Update entropy
        entropy_reduction = self.outcome_predictor.predict_entropy_reduction(
            state, action
        )
        current_entropy = state.get("entropy", 0.5)
        next_state["entropy"] = max(0.0, current_entropy - entropy_reduction)

        # Increment step
        next_state["step"] = state.get("step", 0) + 1

        return next_state

    def _generate_next_actions(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate possible next actions from a state."""
        # Simplified action generation - in practice would use domain-specific logic
        base_actions = [
            {"type": "probe", "scope": "local", "complexity": 1.0},
            {"type": "probe", "scope": "global", "complexity": 2.0},
            {"type": "exploit", "target": "best", "complexity": 1.5},
            {"type": "wait", "duration": 1, "complexity": 0.1},
        ]

        # Filter actions based on state
        current_risk = state.get("risk", 0.5)
        if current_risk < 0.1:
            # Low risk - prefer exploitation
            return [a for a in base_actions if a["type"] in ["exploit", "wait"]]
        elif current_risk > 0.7:
            # High risk - prefer exploration
            return [a for a in base_actions if a["type"] in ["probe", "explore"]]
        else:
            return base_actions

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get scheduler performance statistics."""
        if not self.selection_history:
            return {}

        utilities = [s["utility"] for s in self.selection_history]
        depths = [s["depth"] for s in self.selection_history]

        return {
            "total_selections": len(self.selection_history),
            "mean_utility": np.mean(utilities),
            "std_utility": np.std(utilities),
            "depth_distribution": {
                f"depth_{d}": count / len(self.selection_history)
                for d, count in self.depth_usage_stats.items()
            },
            "mean_depth": np.mean(depths),
            "budget_manager_stats": {
                "current_lambda": self.budget_manager.lambda_current,
                "mean_constraint_violation": np.mean(
                    self.budget_manager.constraint_violations
                )
                if self.budget_manager.constraint_violations
                else 0.0,
                "budget_efficiency": np.mean(self.budget_manager.usage_history)
                if self.budget_manager.usage_history
                else 0.0,
            },
        }


def create_scheduler_from_config(
    config_dict: Dict[str, Any], voi_model_path: Optional[str] = None
) -> LookaheadScheduler:
    """Create lookahead scheduler from configuration dictionary."""
    lookahead_config = LookaheadConfig(
        max_depth=config_dict.get("max_depth", 1),
        beta=config_dict.get("beta", 0.2),
        eta=config_dict.get("eta", 0.1),
        lambda_init=config_dict.get("lambda_init", 0.8),
        lambda_lr=config_dict.get("lambda_lr", 0.01),
        k_best=config_dict.get("k_best", 3),
        temperature=config_dict.get("temperature", 1.0),
        enable_variance_penalty=config_dict.get("enable_variance_penalty", True),
        enable_entropy_bonus=config_dict.get("enable_entropy_bonus", True),
    )

    outcome_predictor = VOIBasedPredictor(voi_model_path)

    return LookaheadScheduler(lookahead_config, outcome_predictor)
