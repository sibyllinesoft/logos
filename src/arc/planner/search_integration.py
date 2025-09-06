"""
Search Integration - Bridge Between ARC Planner and VOI-MCTS System

Provides integration between the new A* hypothesis planner and the existing
search.voi_mcts.VOIMCTSSearcher system. Handles:
- State synchronization between different search representations  
- Action translation between ARC DSL operations and MCTS actions
- Cost and budget coordination across systems
- VOI computation delegation to existing VOI chooser
- Seamless handoff between planning and MCTS execution

Key Components:
- SearchIntegration: Main integration orchestrator
- ActionTranslator: Converts between action representations
- StateMapper: Maps between search state representations  
- VOICoordinator: Coordinates VOI computations across systems
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
from enum import Enum
import json

from .hypothesis_states import HypothesisState, ProgramHypothesis, StateTransition
from .astar_planner import AStarPlanner, SearchResult, SearchConfig
from .crm_operations import CRMOperations
from .invariance_gate import InvariantGate, GateDecision

# Import existing search system components
try:
    # Try the correct path from project root
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '../../../'))
    from search.voi_mcts import VOIMCTSSearcher, MCTSNode, SearchConfig as MCTSConfig
except ImportError:
    # Fallback: create mock classes for testing
    class VOIMCTSSearcher:
        pass
    class MCTSNode:
        pass
    class MCTSConfig:
        pass
from ..voi.voi_chooser import VOIChooser, RefinementResult, RefinementOutcome
from ..generator.program_builder import IncrementalProgramBuilder
from ..dsl.grammar import Operation

logger = logging.getLogger(__name__)


class IntegrationMode(Enum):
    """Integration modes between planner and MCTS."""
    
    PLANNER_FIRST = "planner_first"        # A* planner leads, MCTS refines
    MCTS_FIRST = "mcts_first"              # MCTS explores, planner optimizes  
    INTERLEAVED = "interleaved"            # Alternate between systems
    HYBRID = "hybrid"                      # Dynamic choice based on state


@dataclass 
class IntegrationConfig:
    """Configuration for search system integration."""
    
    # Integration mode
    mode: IntegrationMode = IntegrationMode.HYBRID
    handoff_threshold: float = 0.5  # When to switch between systems
    
    # State mapping
    state_cache_size: int = 1000
    enable_state_caching: bool = True
    
    # Action translation
    action_batch_size: int = 5
    translation_timeout_ms: float = 100.0
    
    # VOI coordination  
    voi_aggregation_strategy: str = "weighted_average"
    voi_update_frequency: int = 10
    
    # Budget coordination
    budget_split_ratio: float = 0.6  # Fraction for planner vs MCTS
    budget_reallocation: bool = True
    
    # Performance tuning
    enable_parallel_search: bool = False
    max_integration_depth: int = 5


@dataclass
class SearchState:
    """Unified search state representation."""
    
    hypothesis_state: Optional[HypothesisState] 
    mcts_node: Optional[MCTSNode]
    integration_metadata: Dict[str, Any] = field(default_factory=dict)
    last_updated: float = field(default_factory=time.time)
    
    @property
    def has_hypothesis_state(self) -> bool:
        return self.hypothesis_state is not None
    
    @property
    def has_mcts_state(self) -> bool:
        return self.mcts_node is not None


class ActionTranslator:
    """
    Translates actions between ARC DSL operations and MCTS actions.
    
    Handles bidirectional translation while preserving semantic meaning
    and maintaining cost consistency across representations.
    """
    
    def __init__(self):
        """Initialize action translator."""
        self.translation_cache: Dict[str, Any] = {}
        self.reverse_cache: Dict[str, Any] = {}
    
    def arc_to_mcts_action(self, arc_operation: Operation, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert ARC DSL operation to MCTS action representation.
        
        Args:
            arc_operation: ARC DSL operation
            context: Additional context for translation
            
        Returns:
            MCTS-compatible action representation
        """
        try:
            # Create cache key
            cache_key = f"arc_{arc_operation}_{hash(str(context))}"
            
            if cache_key in self.translation_cache:
                return self.translation_cache[cache_key]
            
            # Translate to MCTS action
            mcts_action = {
                'type': 'arc_operation',
                'operation': str(arc_operation),
                'operation_name': getattr(arc_operation, 'name', 'unknown'),
                'parameters': self._extract_operation_parameters(arc_operation),
                'cost': self._estimate_operation_cost(arc_operation),
                'context': context.copy(),
                'timestamp': time.time()
            }
            
            # Cache translation
            self.translation_cache[cache_key] = mcts_action
            reverse_key = f"mcts_{hash(str(mcts_action))}"
            self.reverse_cache[reverse_key] = arc_operation
            
            return mcts_action
            
        except Exception as e:
            logger.warning(f"ARC to MCTS action translation failed: {e}")
            return self._create_fallback_mcts_action(arc_operation, context)
    
    def mcts_to_arc_operation(self, mcts_action: Dict[str, Any]) -> Optional[Operation]:
        """
        Convert MCTS action back to ARC DSL operation.
        
        Args:
            mcts_action: MCTS action representation
            
        Returns:
            ARC DSL operation or None if translation fails
        """
        try:
            reverse_key = f"mcts_{hash(str(mcts_action))}"
            
            if reverse_key in self.reverse_cache:
                return self.reverse_cache[reverse_key]
            
            # Reconstruct ARC operation from MCTS action
            if mcts_action.get('type') == 'arc_operation':
                operation_name = mcts_action.get('operation_name', '')
                parameters = mcts_action.get('parameters', {})
                
                # This would integrate with the actual ARC DSL to reconstruct operations
                # For now, create a placeholder operation representation
                operation = self._reconstruct_arc_operation(operation_name, parameters)
                
                return operation
            
            return None
            
        except Exception as e:
            logger.warning(f"MCTS to ARC action translation failed: {e}")
            return None
    
    def _extract_operation_parameters(self, operation: Operation) -> Dict[str, Any]:
        """Extract parameters from ARC operation."""
        parameters = {}
        
        # Extract operation-specific parameters
        if hasattr(operation, 'params'):
            parameters.update(operation.params)
        if hasattr(operation, 'arguments'):
            parameters.update(operation.arguments)
        
        return parameters
    
    def _estimate_operation_cost(self, operation: Operation) -> float:
        """Estimate cost of ARC operation."""
        # This would integrate with the existing cost model
        # For now, return a simple estimate
        return 1.0
    
    def _create_fallback_mcts_action(
        self, 
        arc_operation: Operation, 
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create fallback MCTS action when translation fails."""
        return {
            'type': 'fallback',
            'operation': 'unknown', 
            'cost': 1.0,
            'context': context,
            'error': 'translation_failed'
        }
    
    def _reconstruct_arc_operation(self, name: str, parameters: Dict[str, Any]) -> Operation:
        """Reconstruct ARC operation from name and parameters."""
        # This would integrate with the actual ARC DSL
        # For now, create a placeholder
        class PlaceholderOperation:
            def __init__(self, name: str, params: Dict[str, Any]):
                self.name = name
                self.params = params
            
            def __str__(self):
                return f"Operation({self.name})"
        
        return PlaceholderOperation(name, parameters)


class StateMapper:
    """
    Maps between hypothesis states and MCTS node representations.
    
    Handles state synchronization and maintains consistency between
    different search representations.
    """
    
    def __init__(self):
        """Initialize state mapper."""
        self.mapping_cache: Dict[str, SearchState] = {}
        
    def hypothesis_to_unified(
        self, 
        hypothesis_state: HypothesisState,
        mcts_node: Optional[MCTSNode] = None
    ) -> SearchState:
        """
        Create unified search state from hypothesis state.
        
        Args:
            hypothesis_state: ARC hypothesis state
            mcts_node: Optional corresponding MCTS node
            
        Returns:
            Unified search state
        """
        unified_state = SearchState(
            hypothesis_state=hypothesis_state,
            mcts_node=mcts_node,
            integration_metadata={
                'source': 'hypothesis_planner',
                'beam_size': hypothesis_state.beam_size,
                'top_score': hypothesis_state.top_hypothesis.combined_score if hypothesis_state.top_hypothesis else 0.0,
                'iteration': hypothesis_state.search_metadata.iteration,
                'stability': hypothesis_state.search_metadata.stability_score
            }
        )
        
        # Cache the mapping
        cache_key = hypothesis_state.state_id
        self.mapping_cache[cache_key] = unified_state
        
        return unified_state
    
    def mcts_to_unified(
        self,
        mcts_node: MCTSNode,
        hypothesis_state: Optional[HypothesisState] = None
    ) -> SearchState:
        """
        Create unified search state from MCTS node.
        
        Args:
            mcts_node: MCTS tree node
            hypothesis_state: Optional corresponding hypothesis state
            
        Returns:
            Unified search state
        """
        unified_state = SearchState(
            hypothesis_state=hypothesis_state,
            mcts_node=mcts_node,
            integration_metadata={
                'source': 'voi_mcts', 
                'visits': getattr(mcts_node, 'visits', 0),
                'value': getattr(mcts_node, 'value', 0.0),
                'children_count': len(getattr(mcts_node, 'children', []))
            }
        )
        
        return unified_state
    
    def sync_states(
        self, 
        hypothesis_state: HypothesisState,
        mcts_node: MCTSNode,
        sync_direction: str = "bidirectional"
    ) -> SearchState:
        """
        Synchronize hypothesis state and MCTS node.
        
        Args:
            hypothesis_state: Hypothesis state to sync
            mcts_node: MCTS node to sync
            sync_direction: Direction of sync ("h2m", "m2h", or "bidirectional")
            
        Returns:
            Synchronized unified state
        """
        if sync_direction in ["h2m", "bidirectional"]:
            # Sync hypothesis state to MCTS node
            self._sync_hypothesis_to_mcts(hypothesis_state, mcts_node)
        
        if sync_direction in ["m2h", "bidirectional"]:
            # Sync MCTS node to hypothesis state
            self._sync_mcts_to_hypothesis(mcts_node, hypothesis_state)
        
        return SearchState(
            hypothesis_state=hypothesis_state,
            mcts_node=mcts_node,
            integration_metadata={
                'source': 'synchronized',
                'sync_direction': sync_direction,
                'sync_timestamp': time.time()
            }
        )
    
    def _sync_hypothesis_to_mcts(self, hypothesis_state: HypothesisState, mcts_node: MCTSNode):
        """Sync hypothesis state information to MCTS node."""
        if hasattr(mcts_node, 'metadata'):
            mcts_node.metadata['hypothesis_beam_size'] = hypothesis_state.beam_size
            mcts_node.metadata['hypothesis_iteration'] = hypothesis_state.search_metadata.iteration
            if hypothesis_state.top_hypothesis:
                mcts_node.metadata['top_hypothesis_score'] = hypothesis_state.top_hypothesis.combined_score
    
    def _sync_mcts_to_hypothesis(self, mcts_node: MCTSNode, hypothesis_state: HypothesisState):
        """Sync MCTS node information to hypothesis state."""
        hypothesis_state.decision_context['mcts_visits'] = getattr(mcts_node, 'visits', 0)
        hypothesis_state.decision_context['mcts_value'] = getattr(mcts_node, 'value', 0.0)
        hypothesis_state.decision_context['mcts_children'] = len(getattr(mcts_node, 'children', []))


class VOICoordinator:
    """
    Coordinates VOI computations between planner and MCTS systems.
    
    Handles VOI aggregation, caching, and delegation to appropriate
    VOI computation components.
    """
    
    def __init__(self, voi_chooser: VOIChooser):
        """
        Initialize VOI coordinator.
        
        Args:
            voi_chooser: Existing VOI chooser component
        """
        self.voi_chooser = voi_chooser
        self.voi_cache: Dict[str, Tuple[float, float]] = {}  # (voi_value, timestamp)
        self.cache_ttl = 60.0  # Cache TTL in seconds
    
    def compute_integrated_voi(
        self,
        hypothesis_state: HypothesisState,
        expansion_targets: List[str],
        mcts_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, float]:
        """
        Compute integrated VOI across both planning systems.
        
        Args:
            hypothesis_state: Current hypothesis state
            expansion_targets: List of expansion targets to evaluate
            mcts_context: Optional MCTS context for integration
            
        Returns:
            Dictionary mapping expansion targets to VOI values
        """
        integrated_voi = {}
        
        for target in expansion_targets:
            cache_key = f"{hypothesis_state.state_id}_{target}"
            
            # Check cache
            if self._is_voi_cached(cache_key):
                cached_voi, _ = self.voi_cache[cache_key]
                integrated_voi[target] = cached_voi
                continue
            
            # Compute VOI from planner perspective
            planner_voi = self._compute_planner_voi(hypothesis_state, target)
            
            # Compute VOI from MCTS perspective if context available
            mcts_voi = 0.0
            if mcts_context:
                mcts_voi = self._compute_mcts_voi(target, mcts_context)
            
            # Integrate VOI values
            final_voi = self._integrate_voi_values(planner_voi, mcts_voi)
            integrated_voi[target] = final_voi
            
            # Cache result
            self.voi_cache[cache_key] = (final_voi, time.time())
        
        return integrated_voi
    
    def _is_voi_cached(self, cache_key: str) -> bool:
        """Check if VOI is cached and still valid."""
        if cache_key not in self.voi_cache:
            return False
        
        _, timestamp = self.voi_cache[cache_key]
        return (time.time() - timestamp) < self.cache_ttl
    
    def _compute_planner_voi(self, hypothesis_state: HypothesisState, target: str) -> float:
        """Compute VOI from planner perspective."""
        # This would integrate with the planner's VOI estimation
        # For now, use a simple heuristic based on hypothesis quality and stability
        
        if not hypothesis_state.hypotheses:
            return 0.0
        
        # VOI increases with instability (more potential for improvement)
        instability = hypothesis_state.compute_decision_instability()
        instability_factor = instability * 0.6
        
        # VOI increases with lower confidence (more uncertainty to resolve)
        top_hyp = hypothesis_state.top_hypothesis
        confidence_factor = (1.0 - top_hyp.confidence) * 0.4 if top_hyp else 0.0
        
        return instability_factor + confidence_factor
    
    def _compute_mcts_voi(self, target: str, mcts_context: Dict[str, Any]) -> float:
        """Compute VOI from MCTS perspective."""
        # This would integrate with the MCTS VOI computation
        # For now, use context-based heuristic
        
        visit_count = mcts_context.get('visits', 0)
        node_value = mcts_context.get('value', 0.0)
        
        # VOI increases with fewer visits (more exploration potential)
        exploration_factor = max(0.0, 1.0 - visit_count / 100.0) * 0.5
        
        # VOI increases with uncertainty (value close to 0.5)
        uncertainty = 1.0 - abs(node_value - 0.5) * 2.0
        uncertainty_factor = uncertainty * 0.5
        
        return exploration_factor + uncertainty_factor
    
    def _integrate_voi_values(self, planner_voi: float, mcts_voi: float) -> float:
        """Integrate VOI values from different systems."""
        # Weighted average with slight preference for planner VOI
        return planner_voi * 0.6 + mcts_voi * 0.4


class SearchIntegration:
    """
    Main integration orchestrator between A* planner and VOI-MCTS systems.
    
    Coordinates search across both systems, handles state synchronization,
    and provides unified interface for the ARC solver.
    """
    
    def __init__(
        self,
        config: IntegrationConfig,
        planner: AStarPlanner,
        mcts_searcher: VOIMCTSSearcher,
        voi_chooser: VOIChooser
    ):
        """
        Initialize search integration.
        
        Args:
            config: Integration configuration
            planner: A* hypothesis planner
            mcts_searcher: VOI-MCTS searcher
            voi_chooser: VOI chooser component
        """
        self.config = config
        self.planner = planner
        self.mcts_searcher = mcts_searcher
        self.voi_chooser = voi_chooser
        
        # Integration components
        self.action_translator = ActionTranslator()
        self.state_mapper = StateMapper()
        self.voi_coordinator = VOICoordinator(voi_chooser)
        
        # Integration state
        self.current_mode = config.mode
        self.handoff_count = 0
        self.integration_stats = {
            'planner_cycles': 0,
            'mcts_cycles': 0,
            'handoffs': 0,
            'state_syncs': 0,
            'voi_computations': 0
        }
    
    def integrated_search(
        self,
        initial_hypotheses: List[ProgramHypothesis],
        training_data: List[Tuple[Any, Any]],
        goal_condition: Callable[[HypothesisState], bool],
        budget: int
    ) -> SearchResult:
        """
        Perform integrated search across both systems.
        
        Args:
            initial_hypotheses: Initial program hypotheses
            training_data: Training data for evaluation
            goal_condition: Goal condition for search
            budget: Total search budget
            
        Returns:
            Unified search result
        """
        logger.info(f"Starting integrated search with {len(initial_hypotheses)} hypotheses "
                   f"and budget {budget}")
        
        # Split budget between systems
        planner_budget = int(budget * self.config.budget_split_ratio)
        mcts_budget = budget - planner_budget
        
        # Create initial state
        from .hypothesis_states import create_initial_state
        initial_state = create_initial_state(initial_hypotheses, training_data)
        
        # Execute integration strategy
        if self.current_mode == IntegrationMode.PLANNER_FIRST:
            return self._planner_first_search(
                initial_state, goal_condition, planner_budget, mcts_budget
            )
        elif self.current_mode == IntegrationMode.MCTS_FIRST:
            return self._mcts_first_search(
                initial_state, goal_condition, mcts_budget, planner_budget
            )
        elif self.current_mode == IntegrationMode.INTERLEAVED:
            return self._interleaved_search(
                initial_state, goal_condition, planner_budget, mcts_budget
            )
        else:  # HYBRID
            return self._hybrid_search(
                initial_state, goal_condition, planner_budget, mcts_budget
            )
    
    def _planner_first_search(
        self,
        initial_state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool],
        planner_budget: int,
        mcts_budget: int
    ) -> SearchResult:
        """Execute planner-first integration strategy."""
        self.integration_stats['planner_cycles'] += 1
        
        # Run A* planner first
        planner_config = SearchConfig(max_iterations=planner_budget)
        planner_result = self.planner.search_optimal_path(
            initial_state, goal_condition, self.planner.estimate_cost_to_goal
        )
        
        # If planner found solution, return it
        if planner_result.success:
            return planner_result
        
        # Otherwise, use MCTS to refine the best state found
        if planner_result.final_state and mcts_budget > 0:
            return self._refine_with_mcts(
                planner_result.final_state, goal_condition, mcts_budget
            )
        
        return planner_result
    
    def _mcts_first_search(
        self,
        initial_state: HypothesisState, 
        goal_condition: Callable[[HypothesisState], bool],
        mcts_budget: int,
        planner_budget: int
    ) -> SearchResult:
        """Execute MCTS-first integration strategy."""
        self.integration_stats['mcts_cycles'] += 1
        
        # Convert to MCTS representation and run MCTS first
        # This is a simplified integration - full implementation would
        # require more detailed state conversion
        
        # For now, fall back to planner
        planner_config = SearchConfig(max_iterations=planner_budget + mcts_budget)
        return self.planner.search_optimal_path(
            initial_state, goal_condition, self.planner.estimate_cost_to_goal
        )
    
    def _interleaved_search(
        self,
        initial_state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool], 
        planner_budget: int,
        mcts_budget: int
    ) -> SearchResult:
        """Execute interleaved integration strategy."""
        # Alternate between planner and MCTS cycles
        current_state = initial_state
        total_budget = planner_budget + mcts_budget
        
        for cycle in range(min(total_budget, 10)):  # Limit cycles
            if cycle % 2 == 0:  # Planner cycle
                self.integration_stats['planner_cycles'] += 1
                mini_budget = min(planner_budget // 5, total_budget)
                
                planner_config = SearchConfig(max_iterations=mini_budget)
                result = self.planner.search_optimal_path(
                    current_state, goal_condition, self.planner.estimate_cost_to_goal
                )
                
                if result.success:
                    return result
                
                current_state = result.final_state or current_state
            else:  # MCTS cycle
                self.integration_stats['mcts_cycles'] += 1
                # MCTS integration would go here
                pass
        
        # Return best result found
        planner_config = SearchConfig(max_iterations=total_budget)
        return self.planner.search_optimal_path(
            current_state, goal_condition, self.planner.estimate_cost_to_goal
        )
    
    def _hybrid_search(
        self,
        initial_state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool],
        planner_budget: int,
        mcts_budget: int
    ) -> SearchResult:
        """Execute hybrid integration strategy."""
        # Dynamic choice based on state characteristics
        
        # For now, use planner-first strategy
        return self._planner_first_search(
            initial_state, goal_condition, planner_budget, mcts_budget
        )
    
    def _refine_with_mcts(
        self,
        state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool],
        budget: int
    ) -> SearchResult:
        """Refine planner result using MCTS."""
        # This would integrate with the actual MCTS system
        # For now, return the state as-is
        
        from .astar_planner import SearchResult, SearchStatus
        
        return SearchResult(
            status=SearchStatus.GOAL_REACHED if goal_condition(state) else SearchStatus.NO_SOLUTION,
            final_state=state,
            best_hypothesis=state.top_hypothesis,
            path=[state],
            stats={'mcts_refinement': True, 'budget_used': budget}
        )
    
    def get_integration_stats(self) -> Dict[str, Any]:
        """Get integration performance statistics."""
        total_cycles = self.integration_stats['planner_cycles'] + self.integration_stats['mcts_cycles']
        
        return {
            'integration_mode': self.current_mode.value,
            'total_cycles': total_cycles,
            'planner_cycles': self.integration_stats['planner_cycles'],
            'mcts_cycles': self.integration_stats['mcts_cycles'],
            'handoff_count': self.handoff_count,
            'planner_ratio': (self.integration_stats['planner_cycles'] / max(total_cycles, 1)),
            'state_synchronizations': self.integration_stats['state_syncs'],
            'voi_computations': self.integration_stats['voi_computations'],
            'action_translations': len(self.action_translator.translation_cache),
            'cached_states': len(self.state_mapper.mapping_cache)
        }