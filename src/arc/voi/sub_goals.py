"""Sub-goal definition and management for hypothesis refinement.

Defines different types of refinement operations and their associated costs.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class SubGoalType(Enum):
    """Types of refinement operations available."""
    
    EXPAND_OPERATION = "expand_operation"  # ref ... expansions
    TEST_SPECIFIC_CASE = "test_specific_case"  # Test on specific input
    EXPLORE_PARAMETER = "explore_parameter"  # Vary parameter values
    REFINE_LOGIC = "refine_logic"  # Improve logical structure
    VALIDATE_ASSUMPTION = "validate_assumption"  # Check underlying assumptions


@dataclass
class SubGoal:
    """Represents a specific refinement target for a hypothesis.
    
    Each sub-goal represents an epistemic act that could provide
    information to improve hypothesis quality.
    """
    
    goal_type: SubGoalType
    description: str
    target_component: str  # Which part of hypothesis to refine
    expected_cost: float  # Cost c_m for refinement operation
    success_probability: float  # P(refinement succeeds)
    information_potential: float  # Expected information gain
    
    # Additional context for specific goal types
    context: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.context is None:
            self.context = {}
            
        # Validate probability bounds
        if not 0.0 <= self.success_probability <= 1.0:
            raise ValueError(f"Success probability must be in [0,1], got {self.success_probability}")
            
        if self.expected_cost < 0:
            raise ValueError(f"Expected cost must be non-negative, got {self.expected_cost}")
            
        logger.debug(f"Created sub-goal: {self.goal_type.value} for {self.target_component}")
    
    @property
    def expected_value(self) -> float:
        """Expected value considering success probability and information gain."""
        return self.success_probability * self.information_potential
    
    @property
    def cost_benefit_ratio(self) -> float:
        """Ratio of expected value to cost."""
        if self.expected_cost == 0:
            return float('inf') if self.expected_value > 0 else 0.0
        return self.expected_value / self.expected_cost
    
    def update_estimates(self, new_success_prob: Optional[float] = None,
                        new_info_potential: Optional[float] = None,
                        new_cost: Optional[float] = None) -> None:
        """Update estimates based on new information."""
        if new_success_prob is not None:
            if not 0.0 <= new_success_prob <= 1.0:
                raise ValueError(f"Success probability must be in [0,1], got {new_success_prob}")
            self.success_probability = new_success_prob
            
        if new_info_potential is not None:
            self.information_potential = new_info_potential
            
        if new_cost is not None:
            if new_cost < 0:
                raise ValueError(f"Cost must be non-negative, got {new_cost}")
            self.expected_cost = new_cost
            
        logger.debug(f"Updated estimates for {self.goal_type.value}: "
                    f"success_prob={self.success_probability}, "
                    f"info_potential={self.information_potential}, "
                    f"cost={self.expected_cost}")


class SubGoalManager:
    """Manages collection of sub-goals for hypothesis refinement."""
    
    def __init__(self):
        self.sub_goals: Dict[str, SubGoal] = {}
        self.goal_history: Dict[str, list] = {}  # Track refinement history
        
    def add_sub_goal(self, goal_id: str, sub_goal: SubGoal) -> None:
        """Add a new sub-goal to the collection."""
        self.sub_goals[goal_id] = sub_goal
        if goal_id not in self.goal_history:
            self.goal_history[goal_id] = []
        
        logger.info(f"Added sub-goal {goal_id}: {sub_goal.description}")
    
    def get_sub_goal(self, goal_id: str) -> Optional[SubGoal]:
        """Retrieve a sub-goal by ID."""
        return self.sub_goals.get(goal_id)
    
    def remove_sub_goal(self, goal_id: str) -> bool:
        """Remove a sub-goal from the collection."""
        if goal_id in self.sub_goals:
            del self.sub_goals[goal_id]
            logger.info(f"Removed sub-goal {goal_id}")
            return True
        return False
    
    def get_goals_by_type(self, goal_type: SubGoalType) -> Dict[str, SubGoal]:
        """Get all sub-goals of a specific type."""
        return {gid: goal for gid, goal in self.sub_goals.items() 
                if goal.goal_type == goal_type}
    
    def get_top_goals_by_value(self, k: int = 5) -> list:
        """Get top k sub-goals by expected value."""
        sorted_goals = sorted(self.sub_goals.items(), 
                            key=lambda x: x[1].expected_value, 
                            reverse=True)
        return sorted_goals[:k]
    
    def update_goal_history(self, goal_id: str, outcome: Dict[str, Any]) -> None:
        """Record outcome of attempting a sub-goal refinement."""
        if goal_id not in self.goal_history:
            self.goal_history[goal_id] = []
        
        self.goal_history[goal_id].append(outcome)
        logger.debug(f"Updated history for {goal_id}: {outcome}")
    
    def get_refinement_statistics(self) -> Dict[str, Any]:
        """Get statistics about refinement attempts."""
        total_goals = len(self.sub_goals)
        total_attempts = sum(len(history) for history in self.goal_history.values())
        
        type_distribution = {}
        for goal in self.sub_goals.values():
            goal_type = goal.goal_type.value
            type_distribution[goal_type] = type_distribution.get(goal_type, 0) + 1
        
        return {
            "total_goals": total_goals,
            "total_attempts": total_attempts,
            "type_distribution": type_distribution,
            "average_success_probability": sum(g.success_probability for g in self.sub_goals.values()) / max(total_goals, 1)
        }