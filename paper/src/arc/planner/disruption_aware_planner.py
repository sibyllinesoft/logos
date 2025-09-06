"""
Disruption-Aware A* Planner

Extends the existing AStarPlanner with disruption monitoring and adaptive response.
Implements surgical modifications to the planner loop while maintaining existing
interfaces and safety invariants.

Key Features:
1. Integrated disruption monitoring with GLR detection
2. Adaptive parameter adjustment (expand_cap=2, stricter δ)
3. Diagnostic VOI probe prioritization
4. Cost adjustment under memory/cost bursts
5. Alternative feature routing for oracle outages

Integration Requirements:
- Maintains compatibility with existing Decision-Invariance Gate
- Preserves safety invariants (dominance=0, rank stability)
- Minimal disruption to existing planner loop
"""

import time
import logging
import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable, Set
from enum import Enum

# Import existing planner components
from .astar_planner import (
    AStarPlanner, SearchConfig, SearchResult, SearchStatus,
    HypothesisState, ProgramHypothesis, StateTransition
)
from .invariance_gate import InvariantGate, GateConfig, GateDecision, GateResult
from .crm_operations import CRMOperations, CRMConfig
from ..voi.voi_chooser import VOIChooser, RefinementResult

# Import disruption monitoring components
from .disruption_monitor import (
    GLRDisruptionMonitor, PlannerDisruptionAdapter, AdaptiveParameters,
    DisruptionStatistics, DisruptionDetectionEvent, create_disruption_enhanced_planner_step
)

logger = logging.getLogger(__name__)


@dataclass
class DisruptionAwareConfig(SearchConfig):
    """Extended search configuration with disruption awareness."""
    
    # Disruption detection parameters
    enable_disruption_monitoring: bool = True
    glr_threshold: float = 3.0
    glr_window_size: int = 50
    glr_min_samples: int = 10
    
    # Adaptive response parameters
    enable_adaptive_response: bool = True
    disruption_expand_cap: int = 2
    disruption_delta_threshold: float = 1e-5
    voi_boost_factor: float = 2.0
    
    # Cost adjustment parameters
    memory_cost_multiplier: float = 2.0
    expansion_cost_multiplier: float = 1.5
    cost_adjustment_threshold: float = 0.8
    
    # Oracle fallback parameters
    enable_oracle_fallback: bool = True
    alternative_feature_timeout: float = 5.0


class DisruptionAwareAStarPlanner(AStarPlanner):
    """
    A* Planner with integrated disruption monitoring and adaptive response.
    
    Extends AStarPlanner with:
    - GLR-based disruption detection
    - Adaptive parameter adjustment during disruptions
    - Enhanced VOI probe prioritization
    - Cost-aware expansion under resource pressure
    - Oracle fallback mechanisms
    """
    
    def __init__(
        self,
        config: DisruptionAwareConfig,
        crm_operations: Optional[CRMOperations] = None,
        invariance_gate: Optional[InvariantGate] = None,
        voi_chooser: Optional[VOIChooser] = None
    ):
        """Initialize disruption-aware A* planner."""
        super().__init__(config, crm_operations, invariance_gate, voi_chooser)
        
        self.disruption_config = config
        
        # Initialize disruption monitoring if enabled
        if config.enable_disruption_monitoring:
            self.glr_monitor = GLRDisruptionMonitor(
                window_size=config.glr_window_size,
                min_samples=config.glr_min_samples
            )
            self.disruption_adapter = PlannerDisruptionAdapter(
                glr_monitor=self.glr_monitor,
                disruption_threshold=config.glr_threshold,
                enable_adaptive_response=config.enable_adaptive_response
            )
        else:
            self.glr_monitor = None
            self.disruption_adapter = None
        
        # Enhanced statistics
        self.disruption_stats = {
            'disruption_episodes': 0,
            'adaptive_steps': 0,
            'diagnostic_probes_triggered': 0,
            'cost_adjustments': 0,
            'oracle_fallbacks': 0,
            'successful_recoveries': 0
        }
        
        logger.info(f"DisruptionAwareAStarPlanner initialized with monitoring={config.enable_disruption_monitoring}")
    
    def search_optimal_path(
        self,
        initial_state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool],
        heuristic_function: Callable[[HypothesisState], float]
    ) -> SearchResult:
        """
        Perform disruption-aware A* search to find optimal path to goal.
        
        Extends base search with integrated disruption monitoring and
        adaptive response mechanisms.
        """
        logger.info(f"Starting disruption-aware A* search with beam size {initial_state.beam_size}")
        
        # Initialize search with disruption monitoring
        self.stats['start_time'] = time.time()
        self.open_set = []
        self.closed_set.clear()
        self.transposition_table.clear()
        
        # Reset disruption monitoring
        if self.disruption_adapter:
            self.disruption_adapter.glr_monitor.reset()
        
        # Set initial heuristic
        initial_state.search_metadata.heuristic_cost = heuristic_function(initial_state)
        heapq.heappush(self.open_set, initial_state)
        self.transposition_table[initial_state.state_id] = initial_state
        
        try:
            return self._disruption_aware_search_loop(goal_condition, heuristic_function)
        except Exception as e:
            logger.error(f"Disruption-aware search failed with error: {e}")
            return SearchResult(
                status=SearchStatus.ERROR,
                final_state=None,
                best_hypothesis=None,
                path=[],
                stats=self._get_enhanced_stats(),
                error_message=str(e)
            )
    
    def _disruption_aware_search_loop(
        self,
        goal_condition: Callable[[HypothesisState], bool],
        heuristic_function: Callable[[HypothesisState], float]
    ) -> SearchResult:
        """Main disruption-aware search loop."""
        
        path: List[HypothesisState] = []
        best_state: Optional[HypothesisState] = None
        
        while self.open_set:
            # Check termination conditions
            if self._should_terminate():
                break
            
            # Get next state from priority queue
            current_state = heapq.heappop(self.open_set)
            
            if current_state.state_id in self.closed_set:
                continue
            
            self.closed_set.add(current_state.state_id)
            self.stats['states_expanded'] += 1
            
            # Disruption monitoring and adaptation
            adaptive_params, detection_event = self._process_disruption_monitoring(
                current_state, self.stats['iterations']
            )
            
            if detection_event:
                self.disruption_stats['disruption_episodes'] += 1
                logger.warning(f"Disruption detected during search at iteration {self.stats['iterations']}")
            
            logger.debug(f"Expanding state {current_state.state_id} "
                        f"(cost: {current_state.search_metadata.total_cost:.3f}, "
                        f"beam: {current_state.beam_size}, "
                        f"disruption_mode: {adaptive_params is not None})")
            
            # Check goal condition
            if goal_condition(current_state):
                logger.info(f"Goal reached at iteration {self.stats['iterations']}")
                path = self._reconstruct_path(current_state)
                self.stats['end_time'] = time.time()
                
                return SearchResult(
                    status=SearchStatus.GOAL_REACHED,
                    final_state=current_state,
                    best_hypothesis=current_state.top_hypothesis,
                    path=path,
                    stats=self._get_enhanced_stats()
                )
            
            # Update best state seen
            if best_state is None or self._is_better_state(current_state, best_state):
                best_state = current_state
            
            # Generate successor states with disruption awareness
            successors = self._get_disruption_aware_successors(
                current_state, heuristic_function, adaptive_params
            )
            
            for successor in successors:
                if successor.state_id in self.closed_set:
                    continue
                
                # Check transposition table
                if successor.state_id in self.transposition_table:
                    existing = self.transposition_table[successor.state_id]
                    if existing.search_metadata.total_cost <= successor.search_metadata.total_cost:
                        continue  # Existing path is better
                
                # Add to open set
                heapq.heappush(self.open_set, successor)
                self.transposition_table[successor.state_id] = successor
                self.stats['states_generated'] += 1
            
            self.stats['iterations'] += 1
        
        # Search terminated without finding goal
        self.stats['end_time'] = time.time()
        
        if best_state:
            path = self._reconstruct_path(best_state)
        
        return SearchResult(
            status=SearchStatus.BUDGET_EXHAUSTED if self._should_terminate() else SearchStatus.NO_SOLUTION,
            final_state=best_state,
            best_hypothesis=best_state.top_hypothesis if best_state else None,
            path=path,
            stats=self._get_enhanced_stats()
        )
    
    def _process_disruption_monitoring(
        self, 
        current_state: HypothesisState, 
        iteration: int
    ) -> Tuple[Optional[AdaptiveParameters], Optional[DisruptionDetectionEvent]]:
        """Process disruption monitoring for current state."""
        
        if not self.disruption_adapter:
            return None, None
        
        # Collect planner context for disruption monitoring
        planner_context = {
            'recent_expansions': self.stats.get('voi_refinements', 0),
            'recent_steps': max(iteration, 1),
            'total_states_expanded': self.stats['states_expanded'],
            'current_iteration': iteration
        }
        
        # Create belief state from current state
        belief_state = {
            'expansion_pressure': self._compute_expansion_pressure(current_state),
            'memory_pressure': self._compute_memory_pressure(current_state),
            'cost_pressure': self._compute_cost_pressure(current_state)
        }
        
        # Process disruption monitoring
        adaptive_params, detection_event = self.disruption_adapter.process_planner_step(
            step=iteration,
            hypotheses=current_state.hypotheses,
            training_data=current_state.training_data,
            belief_state=belief_state,
            planner_context=planner_context
        )
        
        return adaptive_params, detection_event
    
    def _get_disruption_aware_successors(
        self,
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float],
        adaptive_params: Optional[AdaptiveParameters]
    ) -> List[HypothesisState]:
        """Generate successors with disruption awareness."""
        
        # Start with base successor generation
        successors = self.get_successor_states(state, heuristic_function)
        
        if not adaptive_params or not self.disruption_config.enable_adaptive_response:
            return successors
        
        # Apply adaptive mechanisms
        enhanced_successors = []
        
        for successor in successors:
            # Apply cost adjustments
            if adaptive_params.cost_multipliers:
                successor = self._apply_cost_adjustments(successor, adaptive_params.cost_multipliers)
            
            enhanced_successors.append(successor)
        
        # Generate additional diagnostic successors if in disruption mode
        if self.disruption_adapter and self.disruption_adapter.in_disruption_mode:
            diagnostic_successors = self._generate_diagnostic_successors(
                state, heuristic_function, adaptive_params
            )
            enhanced_successors.extend(diagnostic_successors)
            self.disruption_stats['diagnostic_probes_triggered'] += len(diagnostic_successors)
        
        return enhanced_successors
    
    def _generate_diagnostic_successors(
        self,
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float],
        adaptive_params: AdaptiveParameters
    ) -> List[HypothesisState]:
        """Generate diagnostic VOI probe successors during disruption."""
        
        diagnostic_successors = []
        
        if not state.hypotheses:
            return diagnostic_successors
        
        # Prioritize diagnostic probes for top hypotheses
        top_hypotheses = sorted(state.hypotheses, key=lambda h: h.combined_score, reverse=True)[:3]
        
        for i, hypothesis in enumerate(top_hypotheses):
            # Create diagnostic refinement
            diagnostic_hypothesis = self._create_diagnostic_probe(hypothesis, adaptive_params)
            
            if diagnostic_hypothesis:
                # Create successor state with diagnostic probe
                new_hypotheses = state.hypotheses.copy()
                new_hypotheses[i] = diagnostic_hypothesis
                
                # Reduced cost for diagnostic probes (prioritization)
                cost_delta = 0.5 / adaptive_params.voi_boost_factor
                
                diagnostic_successor = state.create_successor_state(
                    transition=StateTransition.EXPAND,
                    new_hypotheses=new_hypotheses,
                    cost_delta=cost_delta,
                    heuristic_estimate=heuristic_function(state)
                )
                diagnostic_successor.search_metadata.heuristic_cost = heuristic_function(diagnostic_successor)
                
                # Mark as diagnostic probe
                diagnostic_successor.search_metadata.is_diagnostic_probe = True
                
                diagnostic_successors.append(diagnostic_successor)
        
        return diagnostic_successors
    
    def _create_diagnostic_probe(
        self, 
        hypothesis: ProgramHypothesis, 
        adaptive_params: AdaptiveParameters
    ) -> Optional[ProgramHypothesis]:
        """Create diagnostic probe refinement for hypothesis."""
        
        try:
            # Create diagnostic version of hypothesis
            diagnostic_hypothesis = ProgramHypothesis(
                program_steps=hypothesis.program_steps.copy(),
                mdl_score=hypothesis.mdl_score,
                likelihood_score=hypothesis.likelihood_score,
                confidence=hypothesis.confidence,
                refinement_history=hypothesis.refinement_history.copy(),
                builder_state=hypothesis.builder_state,
                metadata=hypothesis.metadata.copy()
            )
            
            # Add diagnostic refinement markers
            diagnostic_hypothesis.metadata['diagnostic_probe'] = True
            diagnostic_hypothesis.metadata['voi_boosted'] = True
            diagnostic_hypothesis.metadata['boost_factor'] = adaptive_params.voi_boost_factor
            
            # Slight confidence boost for diagnostic probes
            diagnostic_hypothesis.confidence = min(1.0, hypothesis.confidence * 1.1)
            
            return diagnostic_hypothesis
            
        except Exception as e:
            logger.warning(f"Failed to create diagnostic probe: {e}")
            return None
    
    def _apply_cost_adjustments(
        self, 
        successor: HypothesisState, 
        cost_multipliers: Dict[str, float]
    ) -> HypothesisState:
        """Apply cost adjustments based on disruption response."""
        
        # Apply memory cost adjustments
        if 'memory' in cost_multipliers:
            multiplier = cost_multipliers['memory']
            successor.search_metadata.total_cost *= multiplier
            self.disruption_stats['cost_adjustments'] += 1
        
        # Apply expansion cost adjustments
        if 'expansion' in cost_multipliers:
            multiplier = cost_multipliers['expansion']
            if successor.search_metadata.transition == StateTransition.EXPAND:
                successor.search_metadata.total_cost *= multiplier
                self.disruption_stats['cost_adjustments'] += 1
        
        return successor
    
    def _compute_expansion_pressure(self, state: HypothesisState) -> float:
        """Compute expansion pressure from state instability."""
        if not state.hypotheses:
            return 0.0
        
        # Use decision instability as expansion pressure
        return state.compute_decision_instability()
    
    def _compute_memory_pressure(self, state: HypothesisState) -> float:
        """Compute memory pressure from state size."""
        # Simple heuristic based on beam size and complexity
        base_pressure = len(state.hypotheses) / 20.0  # Normalized to ~1.0 at beam size 20
        
        # Add complexity pressure from program steps
        complexity_pressure = 0.0
        if state.hypotheses:
            avg_steps = sum(len(h.program_steps) for h in state.hypotheses) / len(state.hypotheses)
            complexity_pressure = avg_steps / 10.0  # Normalized
        
        return min(1.0, base_pressure + complexity_pressure * 0.3)
    
    def _compute_cost_pressure(self, state: HypothesisState) -> float:
        """Compute cost pressure from accumulated costs."""
        if state.search_metadata.total_cost == 0:
            return 0.0
        
        # Normalize cost relative to iteration count
        normalized_cost = state.search_metadata.total_cost / max(self.stats['iterations'], 1)
        
        # Pressure increases non-linearly with cost
        return min(1.0, normalized_cost / 2.0)
    
    def check_invariance_with_disruption_awareness(
        self,
        hypotheses: List[ProgramHypothesis],
        budget_remaining: int,
        adaptive_params: Optional[AdaptiveParameters] = None
    ) -> GateDecision:
        """
        Check invariance with disruption-aware parameter adjustment.
        
        Applies adaptive parameters to invariance gate during disruption:
        - expand_cap=2 (stricter expansion limit)
        - δ_strict (tighter stability threshold)
        """
        
        if not self.invariance_gate:
            # Create default decision if no gate
            return GateDecision(
                result=GateResult.INVARIANT_ACHIEVED,
                stability_metrics=None,
                recommended_action="commit",
                expansion_targets=[],
                budget_used=0,
                budget_remaining=budget_remaining,
                timing_ms=0.0,
                confidence=1.0,
                reasoning="No invariance gate configured"
            )
        
        # Temporarily adjust gate configuration if in disruption mode
        original_config = None
        if adaptive_params:
            original_config = self._backup_gate_config()
            self._apply_adaptive_gate_config(adaptive_params)
        
        try:
            # Call invariance gate with potentially adjusted parameters
            decision = self.invariance_gate.check_invariance(
                hypotheses=hypotheses,
                budget_remaining=min(budget_remaining, adaptive_params.expand_cap if adaptive_params else budget_remaining),
                crm_operations=self.crm_operations
            )
            
            # Mark decision as disruption-adjusted if applicable
            if adaptive_params:
                decision.metadata = getattr(decision, 'metadata', {})
                decision.metadata['disruption_adjusted'] = True
                decision.metadata['adaptive_expand_cap'] = adaptive_params.expand_cap
                decision.metadata['adaptive_delta'] = adaptive_params.delta_threshold
            
            return decision
            
        finally:
            # Restore original gate configuration
            if original_config:
                self._restore_gate_config(original_config)
    
    def _backup_gate_config(self) -> Dict[str, Any]:
        """Backup current gate configuration."""
        if not self.invariance_gate or not hasattr(self.invariance_gate, 'config'):
            return {}
        
        config = self.invariance_gate.config
        return {
            'expand_budget': getattr(config, 'expand_budget', 10),
            'stability_threshold': getattr(config, 'stability_threshold', 1e-4),
            'max_rank_displacement': getattr(config, 'max_rank_displacement', 2),
            'score_variance_threshold': getattr(config, 'score_variance_threshold', 0.1)
        }
    
    def _apply_adaptive_gate_config(self, adaptive_params: AdaptiveParameters):
        """Apply adaptive parameters to gate configuration."""
        if not self.invariance_gate or not hasattr(self.invariance_gate, 'config'):
            return
        
        config = self.invariance_gate.config
        
        # Apply adaptive parameters
        config.expand_budget = adaptive_params.expand_cap
        config.stability_threshold = adaptive_params.delta_threshold
        
        # Tighter constraints during disruption
        config.max_rank_displacement = min(getattr(config, 'max_rank_displacement', 2), 1)
        config.score_variance_threshold = getattr(config, 'score_variance_threshold', 0.1) * 0.5
    
    def _restore_gate_config(self, original_config: Dict[str, Any]):
        """Restore original gate configuration."""
        if not self.invariance_gate or not hasattr(self.invariance_gate, 'config'):
            return
        
        config = self.invariance_gate.config
        
        for key, value in original_config.items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    def _get_enhanced_stats(self) -> Dict[str, Any]:
        """Get enhanced statistics including disruption metrics."""
        stats = self.stats.copy()
        
        # Add disruption-specific statistics
        stats.update(self.disruption_stats)
        
        # Add disruption adapter statistics if available
        if self.disruption_adapter:
            stats['disruption_adapter'] = self.disruption_adapter.get_statistics()
        
        # Add GLR monitor statistics if available
        if self.glr_monitor:
            stats['glr_monitor'] = self.glr_monitor.get_statistics()
        
        return stats


def create_disruption_aware_planner(
    config: Optional[DisruptionAwareConfig] = None,
    enable_monitoring: bool = True,
    glr_threshold: float = 3.0,
    **kwargs
) -> DisruptionAwareAStarPlanner:
    """
    Factory function to create disruption-aware A* planner.
    
    Args:
        config: Disruption-aware configuration (optional)
        enable_monitoring: Enable disruption monitoring
        glr_threshold: GLR detection threshold
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured DisruptionAwareAStarPlanner instance
    """
    
    if config is None:
        config = DisruptionAwareConfig(
            enable_disruption_monitoring=enable_monitoring,
            glr_threshold=glr_threshold,
            **kwargs
        )
    
    # Create CRM operations if not provided
    crm_operations = kwargs.get('crm_operations') or CRMOperations(CRMConfig())
    
    # Create invariance gate if not provided
    invariance_gate = kwargs.get('invariance_gate') or InvariantGate(GateConfig())
    
    # Create VOI chooser if not provided
    voi_chooser = kwargs.get('voi_chooser') or VOIChooser()
    
    planner = DisruptionAwareAStarPlanner(
        config=config,
        crm_operations=crm_operations,
        invariance_gate=invariance_gate,
        voi_chooser=voi_chooser
    )
    
    logger.info(f"Created disruption-aware A* planner with monitoring={enable_monitoring}")
    
    return planner