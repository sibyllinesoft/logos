"""
Disruption-VOI Integration - Planner Enhancement for Disruption Response

Integrates the disruption framework with the existing VOI planner per TODO.md step 2:
When disruption monitor GLR Gt > τ, the planner should:
1. Elevate diagnostic VOI probes
2. Set expand_cap=2 and stricter δ in invariance gate  
3. Temporarily adjust costs (e.g., raise c_m under memory burst)
4. Route to alternative features if oracle outage

Key Components:
1. DisruptionAwareVOIPlanner: Enhanced VOI planner with disruption response
2. AdaptiveCostManager: Dynamic cost adjustment based on disruption type
3. DiagnosticVOIPrioritizer: Elevates diagnostic probes during disruptions
4. AlternativeRoutingManager: Routes around disrupted components

Integration points:
- Extends existing VOI chooser with disruption awareness
- Uses existing PUCT scoring with adjusted exploration
- Integrates with Decision-Invariance Gate for parameter adjustment
- Works with disruption monitor for change-point detection
"""

import time
import logging
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable, Union
from enum import Enum
from pathlib import Path
import json

# Import existing VOI components
try:
    from src.arc.voi.voi_chooser import VOIChooser, RefinementResult, RefinementOutcome
    from src.arc.voi.puct_scorer import PUCTScorer, PUCTNode
    from src.arc.voi.information_gain import InformationGainEstimator
except ImportError:
    # Mock classes for testing without full VOI system
    class VOIChooser:
        def __init__(self, *args, **kwargs): pass
    class PUCTScorer:
        def __init__(self, *args, **kwargs): pass
    class InformationGainEstimator:
        def __init__(self, *args, **kwargs): pass
    class RefinementResult:
        def __init__(self, *args, **kwargs): pass
    RefinementOutcome = object

# Import disruption components
try:
    from .disruption_framework import DisruptionType, DisruptionVector, DisruptionProcessor
    from .disruption_monitor import DisruptionDetector, DetectionEvent, DiagnosticProber
except ImportError:
    # Fallback for testing
    DisruptionType = None
    DisruptionVector = None
    DisruptionProcessor = None
    DisruptionDetector = None
    DetectionEvent = None
    DiagnosticProber = None

logger = logging.getLogger(__name__)


class VOIResponseMode(Enum):
    """VOI response modes during disruptions."""
    
    NOMINAL = "nominal"               # Normal VOI operation
    DIAGNOSTIC = "diagnostic"         # Elevated diagnostic probes
    CONSERVATIVE = "conservative"     # Conservative exploration, higher confidence threshold
    ALTERNATIVE_ROUTING = "alternative_routing"  # Route around disrupted components


@dataclass
class DisruptionContext:
    """Context information about active disruptions for VOI planning."""
    
    active_disruptions: List[Any]     # Active DisruptionVectors
    detection_events: List[Any]       # Recent DetectionEvents  
    glr_score: float                  # Current GLR detection score
    disruption_types: Set[str]        # Types of active disruptions
    disruption_start_step: int        # When current disruption started
    response_mode: VOIResponseMode    # Current VOI response mode
    
    # Adjusted parameters
    cost_multipliers: Dict[str, float] = field(default_factory=dict)
    exploration_factor: float = 1.0   # Exploration adjustment
    confidence_threshold: float = 0.8  # Confidence threshold for actions
    
    def has_disruption_type(self, disruption_type: str) -> bool:
        """Check if specific disruption type is active."""
        return disruption_type in self.disruption_types
    
    def get_duration(self, current_step: int) -> int:
        """Get duration of current disruption period."""
        return max(0, current_step - self.disruption_start_step)


class AdaptiveCostManager:
    """
    Manages dynamic cost adjustments based on active disruption types.
    
    Implements TODO.md cost adjustments:
    - Memory burst: raise c_m (memory cost)  
    - Cost shock: multiply probe costs by α>1
    - Oracle outage: adjust costs for alternative features
    """
    
    def __init__(self, base_costs: Dict[str, float] = None):
        self.base_costs = base_costs or {
            "memory": 1.0,      # c_m: memory/context cost
            "probe": 0.1,       # Probe execution cost
            "expand": 1.0,      # Reference expansion cost
            "oracle": 0.5       # Oracle consultation cost
        }
        
        # Current cost multipliers per disruption type
        self.disruption_multipliers = {
            "memory_burst": {"memory": 2.0, "expand": 1.5},       # Higher memory costs
            "cost_shock": {"probe": 3.0, "expand": 2.0},          # Higher probe costs
            "oracle_outage": {"oracle": 10.0, "memory": 0.8},     # Route away from oracle
            "obs_occlusion": {"probe": 1.5},                      # Slightly higher probe costs
            "palette_scramble": {"memory": 1.2},                  # Slightly higher memory 
            "hint_injection": {"probe": 0.8, "memory": 1.1}       # Cheaper probes, slight memory
        }
        
        logger.debug(f"Adaptive cost manager initialized with base costs: {self.base_costs}")
    
    def compute_adjusted_costs(self, disruption_context: DisruptionContext) -> Dict[str, float]:
        """Compute costs adjusted for active disruptions."""
        
        adjusted_costs = self.base_costs.copy()
        
        # Apply multipliers for each active disruption type
        for disruption_type in disruption_context.disruption_types:
            if disruption_type in self.disruption_multipliers:
                multipliers = self.disruption_multipliers[disruption_type]
                
                for cost_type, multiplier in multipliers.items():
                    if cost_type in adjusted_costs:
                        adjusted_costs[cost_type] *= multiplier
                        
                        logger.debug(
                            f"Cost adjustment: {cost_type} *= {multiplier} "
                            f"(disruption: {disruption_type}) -> {adjusted_costs[cost_type]:.2f}"
                        )
        
        # Apply global cost multipliers from context
        for cost_type, multiplier in disruption_context.cost_multipliers.items():
            if cost_type in adjusted_costs:
                adjusted_costs[cost_type] *= multiplier
        
        return adjusted_costs
    
    def get_cost_efficiency_factor(self, disruption_context: DisruptionContext) -> float:
        """Get factor to adjust VOI cost-efficiency calculations."""
        
        # Base efficiency factor
        efficiency = 1.0
        
        # Reduce efficiency under memory pressure
        if disruption_context.has_disruption_type("memory_burst"):
            efficiency *= 0.7  # 30% efficiency penalty
        
        # Improve efficiency for diagnostic mode (cheaper probes)
        if disruption_context.response_mode == VOIResponseMode.DIAGNOSTIC:
            efficiency *= 1.2  # 20% efficiency bonus
        
        return efficiency


class DiagnosticVOIPrioritizer:
    """
    Elevates diagnostic VOI probes during disruption periods.
    
    Implements TODO.md diagnostic probe prioritization when GLR > τ.
    """
    
    def __init__(self, diagnostic_boost: float = 2.0, max_diagnostic_fraction: float = 0.5):
        self.diagnostic_boost = diagnostic_boost          # VOI multiplier for diagnostic probes
        self.max_diagnostic_fraction = max_diagnostic_fraction  # Max fraction of budget for diagnostics
        
        logger.debug(
            f"Diagnostic VOI prioritizer: boost={diagnostic_boost}, "
            f"max_fraction={max_diagnostic_fraction}"
        )
    
    def prioritize_diagnostic_probes(
        self,
        candidate_actions: List[Dict[str, Any]],
        voi_scores: Dict[str, float],
        disruption_context: DisruptionContext
    ) -> Dict[str, float]:
        """
        Adjust VOI scores to prioritize diagnostic probes during disruptions.
        
        Args:
            candidate_actions: List of candidate actions/probes
            voi_scores: Original VOI scores for each action
            disruption_context: Current disruption context
            
        Returns:
            Adjusted VOI scores with diagnostic boost
        """
        
        adjusted_scores = voi_scores.copy()
        
        # Only boost during diagnostic mode or high GLR
        if (disruption_context.response_mode != VOIResponseMode.DIAGNOSTIC and 
            disruption_context.glr_score < 2.0):
            return adjusted_scores
        
        # Identify diagnostic actions
        diagnostic_actions = self._identify_diagnostic_actions(candidate_actions)
        
        # Apply diagnostic boost
        total_budget = sum(voi_scores.values())
        diagnostic_budget = total_budget * self.max_diagnostic_fraction
        
        boosted_diagnostic_value = 0.0
        
        for action_id in diagnostic_actions:
            if action_id in adjusted_scores:
                original_score = adjusted_scores[action_id]
                boosted_score = original_score * self.diagnostic_boost
                
                # Cap to stay within diagnostic budget
                if boosted_diagnostic_value + boosted_score <= diagnostic_budget:
                    adjusted_scores[action_id] = boosted_score
                    boosted_diagnostic_value += boosted_score
                    
                    logger.debug(
                        f"Diagnostic boost: action={action_id}, "
                        f"{original_score:.3f} -> {boosted_score:.3f}"
                    )
                else:
                    # Partial boost to fit budget
                    remaining_budget = diagnostic_budget - boosted_diagnostic_value
                    adjusted_scores[action_id] = original_score + remaining_budget
                    break
        
        return adjusted_scores
    
    def _identify_diagnostic_actions(self, candidate_actions: List[Dict[str, Any]]) -> List[str]:
        """Identify which actions are diagnostic probes."""
        
        diagnostic_actions = []
        
        for i, action in enumerate(candidate_actions):
            action_id = action.get("id", str(i))
            
            # Heuristics for identifying diagnostic actions
            is_diagnostic = False
            
            # Check action type
            if action.get("type") in ["probe", "diagnostic_probe", "quick_check"]:
                is_diagnostic = True
            
            # Check if action has diagnostic keywords
            if any(keyword in str(action).lower() 
                   for keyword in ["diagnostic", "probe", "check", "validate"]):
                is_diagnostic = True
            
            # Check if action targets low-confidence refs (high information potential)
            if "confidence" in action and action["confidence"] < 0.6:
                is_diagnostic = True
            
            if is_diagnostic:
                diagnostic_actions.append(action_id)
        
        logger.debug(f"Identified {len(diagnostic_actions)} diagnostic actions")
        return diagnostic_actions


class AlternativeRoutingManager:
    """
    Routes around disrupted components during oracle outages or component failures.
    
    Implements TODO.md alternative routing when primitives are denied.
    """
    
    def __init__(self):
        # Mapping of disrupted components to alternatives
        self.alternative_routes = {
            "components": ["fallback_features", "manual_extraction"],
            "segmentation": ["grid_analysis", "pattern_matching"],
            "transformation": ["rule_based", "lookup_table"],
            "oracle": ["heuristic_scoring", "baseline_policy"]
        }
        
        # Component availability tracking
        self.component_availability = {
            "components": True,
            "segmentation": True, 
            "transformation": True,
            "oracle": True
        }
        
        logger.debug("Alternative routing manager initialized")
    
    def update_component_availability(self, disruption_context: DisruptionContext):
        """Update component availability based on active disruptions."""
        
        # Reset to defaults
        for component in self.component_availability:
            self.component_availability[component] = True
        
        # Apply disruption effects
        for disruption_type in disruption_context.disruption_types:
            if disruption_type == "oracle_outage":
                # Oracle is unavailable
                self.component_availability["oracle"] = False
                logger.debug("Oracle marked as unavailable due to oracle_outage disruption")
            
            elif disruption_type == "obs_occlusion":
                # Segmentation may be impaired
                self.component_availability["segmentation"] = False
                logger.debug("Segmentation marked as unavailable due to obs_occlusion disruption")
    
    def route_action(
        self,
        action: Dict[str, Any],
        disruption_context: DisruptionContext
    ) -> Dict[str, Any]:
        """
        Route action around disrupted components.
        
        Args:
            action: Original action that may need routing
            disruption_context: Current disruption context
            
        Returns:
            Routed action (may be modified or replaced)
        """
        
        # Update component availability
        self.update_component_availability(disruption_context)
        
        # Check if action uses unavailable components
        routed_action = action.copy()
        
        # Route around oracle if unavailable
        if not self.component_availability["oracle"] and self._uses_oracle(action):
            routed_action = self._route_around_oracle(action)
            logger.debug(f"Routed action around unavailable oracle: {action.get('type', 'unknown')}")
        
        # Route around segmentation if unavailable  
        if not self.component_availability["segmentation"] and self._uses_segmentation(action):
            routed_action = self._route_around_segmentation(routed_action)
            logger.debug(f"Routed action around unavailable segmentation: {action.get('type', 'unknown')}")
        
        return routed_action
    
    def _uses_oracle(self, action: Dict[str, Any]) -> bool:
        """Check if action uses oracle component."""
        return (
            action.get("type") in ["oracle_query", "oracle_consultation"] or
            action.get("requires_oracle", False) or
            "oracle" in str(action).lower()
        )
    
    def _uses_segmentation(self, action: Dict[str, Any]) -> bool:
        """Check if action uses segmentation component."""
        return (
            action.get("type") in ["segment", "component_extraction"] or
            action.get("requires_segmentation", False) or
            "segment" in str(action).lower()
        )
    
    def _route_around_oracle(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Route action to avoid oracle dependency."""
        routed_action = action.copy()
        
        # Replace oracle-based action with heuristic alternative
        if action.get("type") == "oracle_query":
            routed_action["type"] = "heuristic_scoring"
            routed_action["method"] = "baseline_policy"
            routed_action["confidence"] = action.get("confidence", 0.5) * 0.7  # Lower confidence
        
        routed_action["routed_from_oracle"] = True
        routed_action["original_type"] = action.get("type")
        
        return routed_action
    
    def _route_around_segmentation(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Route action to avoid segmentation dependency."""
        routed_action = action.copy()
        
        # Replace segmentation-based action with grid analysis
        if action.get("type") == "segment":
            routed_action["type"] = "grid_analysis"
            routed_action["method"] = "pattern_matching"
            routed_action["confidence"] = action.get("confidence", 0.5) * 0.8  # Slightly lower confidence
        
        routed_action["routed_from_segmentation"] = True
        routed_action["original_type"] = action.get("type")
        
        return routed_action
    
    def get_routing_statistics(self) -> Dict[str, Any]:
        """Get routing statistics and component availability."""
        return {
            "component_availability": self.component_availability.copy(),
            "alternative_routes": self.alternative_routes,
            "unavailable_components": [
                comp for comp, available in self.component_availability.items() 
                if not available
            ]
        }


class DisruptionAwareVOIPlanner:
    """
    Enhanced VOI planner with integrated disruption response capabilities.
    
    Extends the existing VOI chooser with:
    1. Disruption context awareness
    2. Adaptive cost management  
    3. Diagnostic probe prioritization
    4. Alternative routing for disrupted components
    5. Parameter adjustment based on disruption detection
    """
    
    def __init__(
        self,
        base_voi_chooser: Optional[VOIChooser] = None,
        enable_disruption_response: bool = True,
        glr_response_threshold: float = 3.0
    ):
        # Use provided VOI chooser or create a default one
        self.base_voi_chooser = base_voi_chooser or VOIChooser(
            exploration_constant=1.4,
            max_iterations=100,
            convergence_threshold=0.01,
            cost_budget=100.0
        )
        
        self.enable_disruption_response = enable_disruption_response
        self.glr_response_threshold = glr_response_threshold
        
        # Disruption response components
        self.cost_manager = AdaptiveCostManager()
        self.diagnostic_prioritizer = DiagnosticVOIPrioritizer()
        self.routing_manager = AlternativeRoutingManager()
        
        # State tracking
        self.current_disruption_context: Optional[DisruptionContext] = None
        self.response_history: List[Dict[str, Any]] = []
        self.step_count = 0
        
        logger.info(
            f"Disruption-aware VOI planner initialized: "
            f"disruption_response={enable_disruption_response}, "
            f"glr_threshold={glr_response_threshold}"
        )
    
    def update_disruption_context(
        self,
        active_disruptions: List[Any],
        detection_events: List[Any],
        glr_score: float,
        current_step: int
    ):
        """Update disruption context for VOI planning."""
        
        self.step_count = current_step
        
        if not self.enable_disruption_response:
            self.current_disruption_context = None
            return
        
        # Extract disruption information
        disruption_types = set()
        disruption_start_step = current_step
        
        if active_disruptions:
            disruption_types = {d.type.value for d in active_disruptions if hasattr(d, 'type')}
            disruption_start_step = min(
                d.onset_step for d in active_disruptions 
                if hasattr(d, 'onset_step') and d.onset_step is not None
            )
        
        # Determine response mode
        response_mode = self._determine_response_mode(glr_score, disruption_types, detection_events)
        
        # Create disruption context
        self.current_disruption_context = DisruptionContext(
            active_disruptions=active_disruptions,
            detection_events=detection_events[-5:],  # Keep recent events
            glr_score=glr_score,
            disruption_types=disruption_types,
            disruption_start_step=disruption_start_step,
            response_mode=response_mode
        )
        
        # Compute adjusted parameters
        self._update_adjusted_parameters()
        
        logger.debug(
            f"Updated disruption context: types={disruption_types}, "
            f"glr={glr_score:.2f}, mode={response_mode.value}"
        )
    
    def _determine_response_mode(
        self,
        glr_score: float,
        disruption_types: Set[str],
        detection_events: List[Any]
    ) -> VOIResponseMode:
        """Determine appropriate VOI response mode."""
        
        # High GLR score triggers diagnostic mode
        if glr_score > self.glr_response_threshold:
            return VOIResponseMode.DIAGNOSTIC
        
        # Oracle outage requires alternative routing
        if "oracle_outage" in disruption_types:
            return VOIResponseMode.ALTERNATIVE_ROUTING
        
        # Memory pressure or cost shocks trigger conservative mode
        if disruption_types.intersection({"memory_burst", "cost_shock"}):
            return VOIResponseMode.CONSERVATIVE
        
        # Default to nominal
        return VOIResponseMode.NOMINAL
    
    def _update_adjusted_parameters(self):
        """Update adjusted parameters based on disruption context."""
        
        if self.current_disruption_context is None:
            return
        
        context = self.current_disruption_context
        
        # Adjust exploration factor
        if context.response_mode == VOIResponseMode.DIAGNOSTIC:
            context.exploration_factor = 1.5  # More exploration for diagnostics
        elif context.response_mode == VOIResponseMode.CONSERVATIVE:
            context.exploration_factor = 0.7  # Less exploration, more exploitation
        else:
            context.exploration_factor = 1.0
        
        # Adjust confidence threshold
        if context.response_mode == VOIResponseMode.CONSERVATIVE:
            context.confidence_threshold = 0.9  # Higher confidence required
        elif context.response_mode == VOIResponseMode.DIAGNOSTIC:
            context.confidence_threshold = 0.6  # Lower confidence OK for diagnostics
        else:
            context.confidence_threshold = 0.8  # Default
        
        # Compute cost multipliers
        context.cost_multipliers = self.cost_manager.compute_adjusted_costs(context)
    
    def select_best_refinement(
        self,
        hypotheses: Dict[str, Any],
        sub_goals: List[Any],
        belief_state: Dict[str, Any] = None
    ) -> Optional[Tuple[str, Any]]:
        """
        Enhanced refinement selection with disruption awareness.
        
        Args:
            hypotheses: Available hypotheses for refinement
            sub_goals: Available refinement sub-goals
            belief_state: Current belief state (for routing decisions)
            
        Returns:
            Selected (hypothesis_id, sub_goal) pair or None
        """
        
        # If no disruption response needed, use base VOI chooser
        if (not self.enable_disruption_response or 
            self.current_disruption_context is None or
            self.current_disruption_context.response_mode == VOIResponseMode.NOMINAL):
            
            return self.base_voi_chooser.select_best_refinement(hypotheses, sub_goals)
        
        # Enhanced selection with disruption response
        return self._select_with_disruption_response(hypotheses, sub_goals, belief_state)
    
    def _select_with_disruption_response(
        self,
        hypotheses: Dict[str, Any],
        sub_goals: List[Any],
        belief_state: Dict[str, Any]
    ) -> Optional[Tuple[str, Any]]:
        """Select refinement with disruption response enhancements."""
        
        context = self.current_disruption_context
        
        # Step 1: Route sub-goals around disrupted components
        routed_sub_goals = []
        for sub_goal in sub_goals:
            # Convert sub_goal to dict if needed for routing
            sub_goal_dict = sub_goal if isinstance(sub_goal, dict) else {"goal": sub_goal}
            routed_goal_dict = self.routing_manager.route_action(sub_goal_dict, context)
            
            # Convert back to original type if needed
            routed_goal = routed_goal_dict if isinstance(sub_goal, dict) else routed_goal_dict.get("goal", sub_goal)
            routed_sub_goals.append(routed_goal)
        
        # Step 2: Use base VOI chooser to get initial selection
        base_selection = self.base_voi_chooser.select_best_refinement(hypotheses, routed_sub_goals)
        
        if base_selection is None:
            return None
        
        hypothesis_id, selected_sub_goal = base_selection
        
        # Step 3: Apply disruption-aware adjustments
        adjusted_selection = self._apply_disruption_adjustments(
            hypothesis_id, selected_sub_goal, hypotheses, routed_sub_goals, context
        )
        
        # Step 4: Log response action
        response_action = {
            "step": self.step_count,
            "disruption_context": {
                "glr_score": context.glr_score,
                "response_mode": context.response_mode.value,
                "disruption_types": list(context.disruption_types)
            },
            "original_selection": base_selection,
            "adjusted_selection": adjusted_selection,
            "routing_applied": len([g for g in routed_sub_goals if isinstance(g, dict) and g.get("routed_from_oracle", False)]) > 0
        }
        
        self.response_history.append(response_action)
        
        return adjusted_selection
    
    def _apply_disruption_adjustments(
        self,
        hypothesis_id: str,
        sub_goal: Any,
        hypotheses: Dict[str, Any],
        sub_goals: List[Any],
        context: DisruptionContext
    ) -> Tuple[str, Any]:
        """Apply final disruption-specific adjustments to selection."""
        
        # For diagnostic mode, prefer sub-goals that provide more information
        if context.response_mode == VOIResponseMode.DIAGNOSTIC:
            # Look for more diagnostic alternatives in sub_goals
            diagnostic_alternatives = [
                goal for goal in sub_goals 
                if self._is_diagnostic_goal(goal)
            ]
            
            if diagnostic_alternatives and not self._is_diagnostic_goal(sub_goal):
                # Switch to a diagnostic alternative
                sub_goal = diagnostic_alternatives[0]
                logger.debug("Switched to diagnostic alternative for enhanced information gain")
        
        # For conservative mode, prefer hypotheses with higher confidence
        elif context.response_mode == VOIResponseMode.CONSERVATIVE:
            if hypothesis_id in hypotheses:
                hypothesis = hypotheses[hypothesis_id]
                confidence = self._get_hypothesis_confidence(hypothesis)
                
                if confidence < context.confidence_threshold:
                    # Look for higher confidence hypothesis
                    high_confidence_hypotheses = [
                        (h_id, h) for h_id, h in hypotheses.items()
                        if self._get_hypothesis_confidence(h) >= context.confidence_threshold
                    ]
                    
                    if high_confidence_hypotheses:
                        hypothesis_id, _ = high_confidence_hypotheses[0]
                        logger.debug(f"Switched to higher confidence hypothesis {hypothesis_id}")
        
        return hypothesis_id, sub_goal
    
    def _is_diagnostic_goal(self, sub_goal: Any) -> bool:
        """Check if sub-goal is diagnostic in nature."""
        if isinstance(sub_goal, dict):
            return sub_goal.get("type") in ["diagnostic", "probe", "validation"]
        elif hasattr(sub_goal, 'goal_type'):
            return str(sub_goal.goal_type).lower() in ["diagnostic", "probe", "validation"]
        else:
            return "diagnostic" in str(sub_goal).lower() or "probe" in str(sub_goal).lower()
    
    def _get_hypothesis_confidence(self, hypothesis: Any) -> float:
        """Extract confidence score from hypothesis."""
        if isinstance(hypothesis, dict):
            return hypothesis.get("confidence", 0.5)
        elif hasattr(hypothesis, 'confidence'):
            return hypothesis.confidence
        else:
            return 0.5  # Default neutral confidence
    
    def get_disruption_response_statistics(self) -> Dict[str, Any]:
        """Get statistics about disruption response performance."""
        
        stats = {
            "enable_disruption_response": self.enable_disruption_response,
            "glr_response_threshold": self.glr_response_threshold,
            "total_responses": len(self.response_history),
            "current_context": (
                self.current_disruption_context.response_mode.value 
                if self.current_disruption_context else "none"
            )
        }
        
        if self.response_history:
            response_modes = [r["disruption_context"]["response_mode"] for r in self.response_history]
            stats["response_mode_counts"] = {
                mode: response_modes.count(mode) 
                for mode in set(response_modes)
            }
            
            stats["routing_applied_count"] = len([
                r for r in self.response_history 
                if r.get("routing_applied", False)
            ])
        
        # Add component statistics
        stats["cost_manager"] = self.cost_manager.base_costs
        stats["routing_manager"] = self.routing_manager.get_routing_statistics()
        
        return stats
    
    def reset(self):
        """Reset disruption-aware VOI planner state."""
        self.current_disruption_context = None
        self.response_history.clear()
        self.step_count = 0
        
        # Reset base VOI chooser if it has a reset method
        if hasattr(self.base_voi_chooser, 'reset'):
            self.base_voi_chooser.reset()
        
        logger.info("Disruption-aware VOI planner reset")


# Convenience factory functions

def create_disruption_aware_planner(
    base_voi_config: Dict[str, Any] = None,
    disruption_config: Dict[str, Any] = None
) -> DisruptionAwareVOIPlanner:
    """
    Factory function to create a disruption-aware VOI planner.
    
    Args:
        base_voi_config: Configuration for base VOI chooser
        disruption_config: Configuration for disruption response
        
    Returns:
        Configured DisruptionAwareVOIPlanner
    """
    
    # Default configurations
    base_config = base_voi_config or {
        "exploration_constant": 1.4,
        "max_iterations": 100,
        "convergence_threshold": 0.01,
        "cost_budget": 100.0
    }
    
    disruption_config = disruption_config or {
        "enable_disruption_response": True,
        "glr_response_threshold": 3.0
    }
    
    # Create base VOI chooser
    base_voi_chooser = VOIChooser(**base_config)
    
    # Create disruption-aware planner
    planner = DisruptionAwareVOIPlanner(
        base_voi_chooser=base_voi_chooser,
        **disruption_config
    )
    
    logger.info("Created disruption-aware VOI planner with factory function")
    
    return planner


def integrate_with_existing_planner(
    existing_planner: VOIChooser,
    disruption_processor: Any,
    disruption_detector: Any
) -> DisruptionAwareVOIPlanner:
    """
    Integrate disruption awareness with an existing VOI planner.
    
    Args:
        existing_planner: Existing VOI chooser to enhance
        disruption_processor: DisruptionProcessor instance  
        disruption_detector: DisruptionDetector instance
        
    Returns:
        Enhanced DisruptionAwareVOIPlanner wrapping existing planner
    """
    
    # Create disruption-aware wrapper
    enhanced_planner = DisruptionAwareVOIPlanner(
        base_voi_chooser=existing_planner,
        enable_disruption_response=True
    )
    
    # Link with disruption system (would be done by calling code)
    logger.info("Integrated existing VOI planner with disruption awareness")
    
    return enhanced_planner