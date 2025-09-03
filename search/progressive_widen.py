"""
Progressive Widening Implementation

Implements progressive widening for VOI-MCTS to prevent search blow-up in large
action spaces. The key idea is to gradually expand the number of children
considered based on visit count.

Formula: k(n) = ⌊n^α⌋ where:
- n = visit count of parent node
- α = widening parameter (typically 0.3-0.8)
- k(n) = maximum number of children to consider

This prevents the search from immediately expanding all possible actions,
focusing computational resources on the most promising branches first.
"""

import math
import logging
from dataclasses import dataclass
from typing import List, Set, Any, Optional, Callable, Tuple, Dict
from collections import defaultdict

from lrm.ir.types import Action


logger = logging.getLogger(__name__)


@dataclass
class WideningConfig:
    """Configuration for progressive widening"""
    alpha: float = 0.5              # Widening exponent {0.3, 0.5, 0.8}
    min_children: int = 1            # Minimum children per node
    max_children: int = 20           # Maximum children per node
    initial_expansion: int = 2       # Initial children to expand
    visit_threshold: int = 3         # Minimum visits before next expansion
    
    # Action selection strategies
    action_selection: str = "random" # "random", "heuristic", "learned"
    
    # Statistics tracking
    enable_stats: bool = True


class ActionPrioritizer:
    """Prioritizes actions for progressive expansion"""
    
    def __init__(self, strategy: str = "random"):
        self.strategy = strategy
        
    def prioritize_actions(self, available_actions: List[Action], 
                          expanded_actions: Set[Action],
                          state_context: Any) -> List[Action]:
        """
        Return actions sorted by priority for expansion
        
        Args:
            available_actions: All possible actions from this state
            expanded_actions: Actions already expanded
            state_context: Current game state for context-aware prioritization
            
        Returns:
            Actions sorted by expansion priority (highest first)
        """
        unexpanded = [a for a in available_actions if a not in expanded_actions]
        
        if self.strategy == "random":
            return self._random_priority(unexpanded)
        elif self.strategy == "heuristic":
            return self._heuristic_priority(unexpanded, state_context)
        elif self.strategy == "learned":
            return self._learned_priority(unexpanded, state_context)
        else:
            return unexpanded
    
    def _random_priority(self, actions: List[Action]) -> List[Action]:
        """Random prioritization - uniform exploration"""
        import random
        result = actions.copy()
        random.shuffle(result)
        return result
    
    def _heuristic_priority(self, actions: List[Action], state_context: Any) -> List[Action]:
        """Heuristic-based prioritization using action type preferences"""
        
        # Define action type priorities (higher = more preferred)
        type_priorities = {
            'expand': 3,      # High value, should be explored early
            'query': 2,       # Medium value, targeted information gathering
            'collapse': 1,    # Lower priority, summarization
            'create': 2,      # Medium priority for indexing
            'gc': 0           # Lowest priority, cleanup actions
        }
        
        def get_action_priority(action: Action) -> float:
            """Compute priority score for action"""
            action_type = str(type(action).__name__).lower()
            
            # Base priority from type
            base_priority = 1
            for type_key, priority in type_priorities.items():
                if type_key in action_type:
                    base_priority = priority
                    break
            
            # Add some randomness to break ties
            import random
            action_hash = hash(str(action)) % 2**16
            random.seed(action_hash)
            noise = random.uniform(-0.1, 0.1)
            
            return base_priority + noise
        
        return sorted(actions, key=get_action_priority, reverse=True)
    
    def _learned_priority(self, actions: List[Action], state_context: Any) -> List[Action]:
        """Learned prioritization using value function estimates"""
        # Placeholder for learned policy - would integrate with trained models
        # For now, fall back to heuristic
        logger.debug("Learned prioritization not implemented, using heuristic")
        return self._heuristic_priority(actions, state_context)


class ProgressiveWidener:
    """
    Progressive widening controller for MCTS
    
    Manages the gradual expansion of children based on visit counts,
    preventing search explosion while ensuring thorough exploration
    of promising regions.
    """
    
    def __init__(self, config: WideningConfig = None):
        self.config = config or WideningConfig()
        self.prioritizer = ActionPrioritizer(self.config.action_selection)
        
        # Statistics tracking
        self.expansions_by_visit_count: defaultdict = defaultdict(int)
        self.total_expansions = 0
        self.widening_decisions = 0
        
        logger.info(f"ProgressiveWidener initialized with α={self.config.alpha}")
    
    def max_children(self, visit_count: int) -> int:
        """
        Compute maximum number of children for given visit count
        
        Formula: k(n) = max(min_children, min(⌊n^α⌋, max_children))
        """
        if visit_count <= 0:
            return self.config.min_children
        
        # Progressive widening formula
        raw_max = math.floor(visit_count ** self.config.alpha)
        
        # Apply bounds
        bounded_max = max(self.config.min_children, 
                         min(raw_max, self.config.max_children))
        
        return bounded_max
    
    def should_expand_next_child(self, visit_count: int, current_children: int,
                                available_actions: int) -> bool:
        """
        Determine if we should expand the next child
        
        Args:
            visit_count: Number of times parent node has been visited
            current_children: Number of children currently expanded
            available_actions: Total number of available actions
            
        Returns:
            True if next child should be expanded
        """
        self.widening_decisions += 1
        
        # Check if we've reached maximum children allowed
        max_allowed = self.max_children(visit_count)
        
        # Can't expand if no more actions available
        if current_children >= available_actions:
            return False
        
        # Can't expand if we've reached the progressive widening limit
        if current_children >= max_allowed:
            return False
        
        # Always expand initial children
        if current_children < self.config.initial_expansion:
            return True
        
        # For subsequent expansions, require sufficient visits
        visits_per_child = visit_count / max(current_children, 1)
        return visits_per_child >= self.config.visit_threshold
    
    def select_next_action_to_expand(self, available_actions: List[Action],
                                   expanded_actions: Set[Action],
                                   state_context: Any) -> Optional[Action]:
        """
        Select the next action to expand using prioritization strategy
        
        Returns:
            Next action to expand, or None if no more actions available
        """
        unexpanded = [a for a in available_actions if a not in expanded_actions]
        
        if not unexpanded:
            return None
        
        # Get prioritized list of actions
        prioritized = self.prioritizer.prioritize_actions(
            available_actions, expanded_actions, state_context
        )
        
        if prioritized:
            self.total_expansions += 1
            return prioritized[0]
        
        return None
    
    def get_expansion_schedule(self, max_visits: int, num_actions: int) -> List[Tuple[int, int]]:
        """
        Get expansion schedule showing when new children will be added
        
        Returns:
            List of (visit_count, max_children) tuples showing expansion points
        """
        schedule = []
        
        for visits in range(1, max_visits + 1):
            max_children = self.max_children(visits)
            
            # Only record when max_children increases
            if not schedule or max_children > schedule[-1][1]:
                schedule.append((visits, min(max_children, num_actions)))
        
        return schedule
    
    def analyze_widening_efficiency(self, visit_counts: List[int], 
                                  action_counts: List[int]) -> Dict[str, float]:
        """
        Analyze efficiency of widening strategy on historical data
        
        Args:
            visit_counts: List of visit counts for nodes
            action_counts: List of available action counts for nodes
            
        Returns:
            Analysis metrics
        """
        if not visit_counts or not action_counts:
            return {}
        
        total_possible_expansions = sum(action_counts)
        total_actual_expansions = sum(self.max_children(v) for v in visit_counts)
        
        expansion_efficiency = total_actual_expansions / max(total_possible_expansions, 1)
        
        # Average expansion ratio across different visit count ranges
        ranges = [(1, 10), (11, 50), (51, 200), (201, float('inf'))]
        range_efficiencies = {}
        
        for min_v, max_v in ranges:
            range_visits = [v for v in visit_counts if min_v <= v <= max_v]
            range_actions = [a for v, a in zip(visit_counts, action_counts) if min_v <= v <= max_v]
            
            if range_visits:
                range_possible = sum(range_actions)
                range_actual = sum(self.max_children(v) for v in range_visits)
                range_efficiency = range_actual / max(range_possible, 1)
                range_efficiencies[f"visits_{min_v}_{max_v}"] = range_efficiency
        
        return {
            'overall_expansion_efficiency': expansion_efficiency,
            'total_possible_expansions': total_possible_expansions,
            'total_actual_expansions': total_actual_expansions,
            'average_widening_factor': self.config.alpha,
            **range_efficiencies
        }
    
    def compute_optimal_alpha(self, search_data: List[Dict]) -> float:
        """
        Compute optimal alpha parameter based on search performance data
        
        Args:
            search_data: List of search result dictionaries containing:
                - visit_counts: node visit counts
                - rewards: final rewards achieved
                - search_times: time taken
                
        Returns:
            Recommended alpha value
        """
        if not search_data:
            return self.config.alpha
        
        # Test different alpha values
        alpha_candidates = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        alpha_scores = {}
        
        for alpha in alpha_candidates:
            total_score = 0
            
            for data in search_data:
                visit_counts = data.get('visit_counts', [])
                rewards = data.get('rewards', [])
                search_time = data.get('search_time', 1.0)
                
                if not visit_counts or not rewards:
                    continue
                
                # Simulate expansion efficiency with this alpha
                avg_visits = sum(visit_counts) / len(visit_counts)
                simulated_max_children = math.floor(avg_visits ** alpha)
                
                # Score based on reward achieved and search efficiency
                avg_reward = sum(rewards) / len(rewards)
                efficiency = avg_reward / search_time
                
                # Penalize extreme values
                if simulated_max_children < 1:
                    efficiency *= 0.5
                elif simulated_max_children > 50:
                    efficiency *= 0.8
                
                total_score += efficiency
            
            alpha_scores[alpha] = total_score / len(search_data)
        
        # Return alpha with highest score
        if alpha_scores:
            optimal_alpha = max(alpha_scores, key=alpha_scores.get)
            logger.info(f"Optimal alpha computed: {optimal_alpha} (scores: {alpha_scores})")
            return optimal_alpha
        
        return self.config.alpha
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        avg_expansions_per_decision = (self.total_expansions / 
                                     max(self.widening_decisions, 1))
        
        return {
            'total_expansions': self.total_expansions,
            'widening_decisions': self.widening_decisions,
            'avg_expansions_per_decision': avg_expansions_per_decision,
            'alpha': self.config.alpha,
            'min_children': self.config.min_children,
            'max_children': self.config.max_children,
            'expansion_strategy': self.config.action_selection,
            'expansions_by_visit_count': dict(self.expansions_by_visit_count)
        }
    
    def reset_stats(self) -> None:
        """Reset all statistics"""
        self.expansions_by_visit_count.clear()
        self.total_expansions = 0
        self.widening_decisions = 0
    
    def update_config(self, **kwargs) -> None:
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                logger.info(f"Updated widening config: {key} = {value}")
            else:
                logger.warning(f"Unknown config parameter: {key}")
        
        # Update prioritizer if selection strategy changed
        if 'action_selection' in kwargs:
            self.prioritizer = ActionPrioritizer(self.config.action_selection)