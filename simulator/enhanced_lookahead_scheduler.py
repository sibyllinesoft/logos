"""
Enhanced Lookahead Scheduler with Memory Lagrange Budgeter Integration

Extends the existing LookaheadScheduler to integrate the new MemoryLagrangeBudgeter
for adaptive c_m management while maintaining backward compatibility.

This demonstrates the V9 Step 5 implementation with:
- Adaptive c_m based on memory pressure
- Extractive pointer preference under high pressure  
- Per-decision expansion limits
- Oscillation detection and prevention
- Full telemetry integration
"""

import logging
import time
from typing import Dict, List, Any, Optional
import numpy as np

from simulator.lookahead_scheduler import (
    LookaheadScheduler, 
    LookaheadConfig, 
    ActionOutcome, 
    LookaheadResult
)
from simulator.memory_budgeter_integration import (
    MemoryAwareSchedulerMixin,
    memory_aware_cost_decorator,
    memory_aware_action_decorator,
    register_memory_budgeter_for_telemetry
)
from simulator.memory_lagrange_budgeter import MemoryState

logger = logging.getLogger(__name__)


class EnhancedLookaheadScheduler(LookaheadScheduler, MemoryAwareSchedulerMixin):
    """
    Enhanced lookahead scheduler with memory Lagrange budgeter integration.
    
    Extends LookaheadScheduler with:
    - Adaptive memory cost management using λ updates
    - Pressure-aware pointer strategy selection
    - Per-decision expansion limits (≤2 expansions)
    - Oscillation detection and prevention
    - Full integration with telemetry systems
    """
    
    def __init__(
        self, 
        config: LookaheadConfig, 
        outcome_predictor: Optional[Any] = None,
        enable_memory_budgeting: bool = True,
        memory_budgeter_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize enhanced scheduler with memory budgeting.
        
        Args:
            config: Lookahead scheduler configuration
            outcome_predictor: Outcome predictor instance
            enable_memory_budgeting: Enable adaptive memory management
            memory_budgeter_config: Memory budgeter configuration
        """
        # Initialize base scheduler
        super().__init__(config, outcome_predictor)
        
        # Initialize memory budgeter integration
        fallback_c_m = config.get('budget_management', {}).get('lambda_init', 0.8)
        self.__init_memory_budgeter__(
            enable_memory_budgeting=enable_memory_budgeting,
            budgeter_config=memory_budgeter_config,
            fallback_c_m=fallback_c_m
        )
        
        # Enhanced tracking
        self.context_size_history: List[int] = []
        self.extractive_preference_history: List[bool] = []
        self.expansion_history: List[int] = []
        
        # Register for telemetry if memory budgeting enabled
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            register_memory_budgeter_for_telemetry("enhanced_lookahead", self.memory_budgeter)
        
        logger.info(f"EnhancedLookaheadScheduler initialized with memory_budgeting={enable_memory_budgeting}")
    
    @memory_aware_cost_decorator(lambda self: self.get_current_context_size())
    def compute_utility(
        self, 
        expected_risk: float, 
        expected_entropy: float,
        variance_risk: float, 
        cost: float, 
        lambda_budget: float
    ) -> float:
        """
        Enhanced utility computation with adaptive memory cost.
        
        Overrides base compute_utility to use adaptive c_m from memory budgeter
        instead of fixed lambda_budget parameter.
        """
        if cost <= 0:
            return -np.inf
        
        # Use adaptive cost multiplier instead of fixed lambda_budget
        adaptive_cost = self.get_adaptive_cost_multiplier(cost)
        
        # Risk reduction term
        risk_term = expected_risk / adaptive_cost
        
        # Entropy bonus term
        entropy_term = 0.0
        utility_config = self.config.get('utility', {})
        if utility_config.get('enable_entropy_bonus', True):
            entropy_term = self.beta * expected_entropy / adaptive_cost
        
        # Variance penalty term  
        variance_term = 0.0
        if utility_config.get('enable_variance_penalty', True):
            variance_term = self.eta * variance_risk / adaptive_cost
        
        utility = risk_term + entropy_term - variance_term
        
        return utility
    
    @memory_aware_action_decorator('expand')
    def _perform_context_expansion(self, state: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform context expansion with memory-aware limits.
        
        Args:
            state: Current decision state
            action: Action requiring expansion
            
        Returns:
            Updated state after expansion
        """
        # Check if expansion is allowed within per-decision limits
        if not self.can_expand_context():
            logger.debug("Context expansion blocked by per-decision limit")
            return state  # No expansion, return unchanged state
        
        # Check memory pressure and prefer extractive if needed
        prefer_extractive = self.should_prefer_extractive_strategy()
        
        if prefer_extractive:
            logger.debug("High memory pressure detected, preferring extractive pointers")
            # Use extractive pointer strategy
            expanded_state = self._expand_with_extractive_pointers(state, action)
        else:
            # Use standard expansion (potentially abstractive)
            expanded_state = self._expand_with_standard_strategy(state, action)
        
        # Record expansion for tracking
        self.expansion_history.append(1)
        
        return expanded_state
    
    def _expand_with_extractive_pointers(self, state: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Expand context using extractive pointer strategy to minimize memory usage.
        
        Args:
            state: Current state
            action: Action to expand for
            
        Returns:
            State with extractive expansion applied
        """
        # Simplified extractive expansion - extract key facts without elaboration
        expanded_state = state.copy()
        
        # Add minimal context expansion with extractive pointers
        current_context = expanded_state.get('context_items', [])
        
        # Extract only essential information for this action
        essential_context = self._extract_essential_context(action)
        expanded_state['context_items'] = current_context + essential_context
        
        # Update context size estimate (conservative)
        current_size = expanded_state.get('estimated_tokens', 0)
        expansion_cost = len(essential_context) * 50  # Conservative token estimate
        expanded_state['estimated_tokens'] = current_size + expansion_cost
        
        logger.debug(f"Extractive expansion: +{expansion_cost} tokens, "
                    f"total ~{expanded_state['estimated_tokens']}")
        
        return expanded_state
    
    def _expand_with_standard_strategy(self, state: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Expand context using standard (potentially abstractive) strategy.
        
        Args:
            state: Current state  
            action: Action to expand for
            
        Returns:
            State with standard expansion applied
        """
        # Standard expansion with more detailed context
        expanded_state = state.copy()
        
        # Add comprehensive context expansion
        current_context = expanded_state.get('context_items', [])
        detailed_context = self._generate_detailed_context(action)
        expanded_state['context_items'] = current_context + detailed_context
        
        # Update context size estimate (higher for detailed expansion)
        current_size = expanded_state.get('estimated_tokens', 0)
        expansion_cost = len(detailed_context) * 120  # Higher token cost for detailed context
        expanded_state['estimated_tokens'] = current_size + expansion_cost
        
        logger.debug(f"Standard expansion: +{expansion_cost} tokens, "
                    f"total ~{expanded_state['estimated_tokens']}")
        
        return expanded_state
    
    def _extract_essential_context(self, action: Dict[str, Any]) -> List[str]:
        """Extract only essential context items for an action."""
        # Simplified essential context extraction
        action_type = action.get('type', 'unknown')
        
        essential_items = [
            f"action_type:{action_type}",
            f"complexity:{action.get('complexity', 1.0)}"
        ]
        
        if action_type == 'probe':
            essential_items.append(f"scope:{action.get('scope', 'local')}")
        elif action_type == 'exploit':
            essential_items.append(f"target:{action.get('target', 'best')}")
        
        return essential_items
    
    def _generate_detailed_context(self, action: Dict[str, Any]) -> List[str]:
        """Generate detailed context for an action."""
        # More comprehensive context generation
        action_type = action.get('type', 'unknown')
        
        detailed_items = [
            f"action_type:{action_type}",
            f"complexity:{action.get('complexity', 1.0)}",
            f"expected_duration:{action.get('complexity', 1.0) * 2}",
            f"resource_requirements:memory,cpu",
            f"risk_level:{action.get('complexity', 1.0) * 0.3}"
        ]
        
        if action_type == 'probe':
            detailed_items.extend([
                f"scope:{action.get('scope', 'local')}",
                f"probe_depth:standard",
                f"information_gathering:true"
            ])
        elif action_type == 'exploit':
            detailed_items.extend([
                f"target:{action.get('target', 'best')}",
                f"exploitation_confidence:high",
                f"expected_reward:{action.get('complexity', 1.0) * 1.5}"
            ])
        
        return detailed_items
    
    def get_current_context_size(self) -> int:
        """
        Estimate current context size in tokens.
        
        Returns:
            Estimated token count for current context
        """
        # This would typically come from the actual context manager
        # For now, use a simple estimation based on recent selections
        
        base_context = 1000  # Base context size
        
        # Add contribution from recent selections
        if self.selection_history:
            recent_selections = self.selection_history[-5:]  # Last 5 decisions
            selection_tokens = sum(len(str(s.get('action', {}))) * 10 for s in recent_selections)
            return base_context + selection_tokens
        
        return base_context
    
    def select_action(
        self, 
        state: Dict[str, Any], 
        actions: List[Dict[str, Any]], 
        budget_remaining: float
    ) -> LookaheadResult:
        """
        Enhanced action selection with memory budgeting integration.
        
        Overrides base select_action to add memory management hooks.
        """
        # Start new decision context
        self.start_new_decision()
        
        # Update memory context with current usage
        current_tokens = self.get_current_context_size()
        memory_state = self.update_memory_context(current_tokens)
        
        # Record context size and preference for analysis
        self.context_size_history.append(current_tokens)
        prefer_extractive = self.should_prefer_extractive_strategy()
        self.extractive_preference_history.append(prefer_extractive)
        
        # Update Lagrange multiplier if needed
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            should_update, trigger = self.memory_budgeter.should_update_lagrange()
            if should_update:
                update = self.memory_budgeter.update_lagrange_multiplier(trigger)
                logger.info(f"Lagrange multiplier updated: {update.update_trigger}")
        
        # Call base action selection with enhanced context
        try:
            result = super().select_action(state, actions, budget_remaining)
            
            # Enhance result with memory information
            if memory_state:
                result.memory_state = memory_state
                result.prefer_extractive = prefer_extractive
                result.expansion_count = getattr(memory_state, 'expansion_count', 0)
            
            return result
            
        except Exception as e:
            logger.error(f"Enhanced action selection failed: {e}")
            # Fallback to simple selection
            if actions:
                return LookaheadResult(
                    selected_action=actions[0],
                    utility_scores={'fallback': 0.0},
                    depth_used=0,
                    lambda_value=self.get_adaptive_cost_multiplier(1.0),
                    computation_time_ms=0.0,
                    budget_constraint_active=True
                )
            else:
                raise
    
    def complete_episode(self) -> None:
        """
        Signal episode completion to memory budgeter.
        
        Calls parent implementation and notifies memory budgeter.
        """
        super().complete_episode()
        
        # Record expansion count for this episode
        total_expansions = sum(self.expansion_history)
        self.expansion_history.clear()
        
        logger.debug(f"Episode completed with {total_expansions} total expansions")
    
    def get_enhanced_performance_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive performance statistics including memory metrics.
        
        Returns:
            Enhanced performance statistics
        """
        # Get base stats
        base_stats = self.get_performance_stats()
        
        # Add memory-specific stats
        enhanced_stats = {
            **base_stats,
            'memory_management': self.get_memory_performance_report(),
            'context_analysis': {
                'mean_context_size': float(np.mean(self.context_size_history)) if self.context_size_history else 0,
                'max_context_size': max(self.context_size_history) if self.context_size_history else 0,
                'extractive_preference_rate': float(np.mean(self.extractive_preference_history)) if self.extractive_preference_history else 0,
                'total_decisions': len(self.context_size_history)
            }
        }
        
        # Add completion criteria check
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            try:
                completion_status = self.memory_budgeter.check_completion_criteria()
                enhanced_stats['completion_status'] = completion_status
            except Exception as e:
                logger.warning(f"Failed to check completion criteria: {e}")
                enhanced_stats['completion_status'] = {'error': str(e)}
        
        return enhanced_stats


def create_enhanced_lookahead_scheduler(
    max_depth: int = 1,
    context_limit: int = 8192,
    gc_trigger: int = 7200,
    alpha_lambda: float = 0.01,
    enable_memory_budgeting: bool = True,
    **kwargs
) -> EnhancedLookaheadScheduler:
    """
    Factory function to create an enhanced lookahead scheduler with memory budgeting.
    
    Args:
        max_depth: Maximum lookahead depth
        context_limit: Maximum context size (default: 8192)  
        gc_trigger: Memory pressure trigger point (default: 7200)
        alpha_lambda: Learning rate for λ updates (default: 0.01)
        enable_memory_budgeting: Enable adaptive memory management
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured EnhancedLookaheadScheduler instance
    """
    # Base lookahead config
    lookahead_config = {
        'lookahead': {
            'max_depth': max_depth,
            'k_best': 3,
            'temperature': 1.0
        },
        'utility': {
            'beta': 0.2,
            'eta': 0.1,
            'enable_entropy_bonus': True,
            'enable_variance_penalty': True
        },
        'budget_management': {
            'lambda_init': alpha_lambda,  # Will be used as fallback c_m
            'lambda_lr': 0.01,
            'lambda_min': 0.1,
            'lambda_max': 2.0
        }
    }
    
    # Memory budgeter config
    memory_config = {
        'context_limit': context_limit,
        'gc_trigger': gc_trigger,
        'alpha_lambda': alpha_lambda,
        'pressure_threshold': 0.85,
        'max_expansions_per_decision': 2,
        **kwargs
    }
    
    return EnhancedLookaheadScheduler(
        config=lookahead_config,
        enable_memory_budgeting=enable_memory_budgeting,
        memory_budgeter_config=memory_config
    )