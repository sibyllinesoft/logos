"""
A* Planner for Hypothesis Search

Implements A* search over hypothesis states with integration to CRM operations
and the Decision-Invariance Gate. The planner follows the skeleton loop from
TODO.md with explicit state space search over program hypothesis beams.

Key Features:
- A* search with admissible heuristics over hypothesis states
- Integration with CRM operations for memory management
- Decision-Invariance Gate checking before commits
- VOI-guided expansion selection
- Transposition table for cycle detection and efficiency
- Progressive beam pruning to manage search complexity
"""

import heapq
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable, Union
from enum import Enum
import math

from .hypothesis_states import (
    HypothesisState, 
    ProgramHypothesis, 
    StateTransition,
    SearchMetadata,
    create_initial_state
)
from .crm_operations import CRMOperations, CRMConfig
from .invariance_gate import InvariantGate, GateConfig, GateDecision
from ..voi.voi_chooser import VOIChooser, RefinementResult

logger = logging.getLogger(__name__)


class SearchStatus(Enum):
    """Status of the A* search."""
    
    RUNNING = "running"
    GOAL_REACHED = "goal_reached"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_SOLUTION = "no_solution"
    ERROR = "error"


@dataclass
class SearchConfig:
    """Configuration for A* planner."""
    
    # Search limits
    max_iterations: int = 1000
    max_time_seconds: float = 300.0
    max_memory_mb: int = 1024
    
    # Beam management
    max_beam_size: int = 10
    beam_pruning_threshold: float = 0.1
    
    # A* parameters
    heuristic_weight: float = 1.0  # Weight for heuristic (h) vs cost (g)
    tie_breaking_epsilon: float = 1e-6
    
    # Decision parameters
    decision_instability_threshold: float = 0.3
    top_k_for_stability: int = 3
    
    # Budget parameters  
    expand_budget: int = 10
    collapse_budget: int = 5
    
    # Integration parameters
    enable_crm: bool = True
    enable_invariance_gate: bool = True
    enable_voi_guidance: bool = True


@dataclass 
class SearchResult:
    """Result of A* search over hypothesis states."""
    
    status: SearchStatus
    final_state: Optional[HypothesisState]
    best_hypothesis: Optional[ProgramHypothesis] 
    path: List[HypothesisState]
    stats: Dict[str, Any]
    error_message: Optional[str] = None
    
    @property
    def success(self) -> bool:
        """Whether search found a solution."""
        return self.status == SearchStatus.GOAL_REACHED
    
    @property
    def total_cost(self) -> float:
        """Total cost of the solution path."""
        if self.final_state:
            return self.final_state.search_metadata.total_cost
        return float('inf')


class AStarPlanner:
    """
    A* Planner for hypothesis search with CRM operations and Decision-Invariance Gate.
    
    Implements the core planning loop from TODO.md with A* search over beams of
    program hypotheses, incorporating memory management and stability checking.
    """
    
    def __init__(
        self, 
        config: SearchConfig,
        crm_operations: Optional[CRMOperations] = None,
        invariance_gate: Optional[InvariantGate] = None,
        voi_chooser: Optional[VOIChooser] = None
    ):
        """
        Initialize the A* planner.
        
        Args:
            config: Search configuration
            crm_operations: CRM operations handler (optional)
            invariance_gate: Decision invariance gate (optional) 
            voi_chooser: VOI chooser for refinement selection (optional)
        """
        self.config = config
        self.crm_operations = crm_operations or CRMOperations(CRMConfig())
        self.invariance_gate = invariance_gate or InvariantGate(GateConfig())
        self.voi_chooser = voi_chooser or VOIChooser()
        
        # Search state
        self.open_set: List[HypothesisState] = []  # Priority queue 
        self.closed_set: Set[str] = set()  # Visited states
        self.transposition_table: Dict[str, HypothesisState] = {}
        
        # Search statistics
        self.stats = {
            'iterations': 0,
            'states_expanded': 0,
            'states_generated': 0,
            'crm_collapses': 0,
            'crm_expansions': 0,
            'gate_checks': 0,
            'gate_passes': 0,
            'voi_refinements': 0,
            'start_time': 0.0,
            'end_time': 0.0
        }
    
    def search_optimal_path(
        self,
        initial_state: HypothesisState,
        goal_condition: Callable[[HypothesisState], bool],
        heuristic_function: Callable[[HypothesisState], float]
    ) -> SearchResult:
        """
        Perform A* search to find optimal path to goal.
        
        Args:
            initial_state: Starting state for search
            goal_condition: Function to test if state satisfies goal
            heuristic_function: Admissible heuristic function
            
        Returns:
            SearchResult containing solution path and statistics
        """
        logger.info(f"Starting A* search with beam size {initial_state.beam_size}")
        
        # Initialize search
        self.stats['start_time'] = time.time()
        self.open_set = []
        self.closed_set.clear()
        self.transposition_table.clear()
        
        # Set initial heuristic
        initial_state.search_metadata.heuristic_cost = heuristic_function(initial_state)
        heapq.heappush(self.open_set, initial_state)
        self.transposition_table[initial_state.state_id] = initial_state
        
        try:
            return self._search_loop(goal_condition, heuristic_function)
        except Exception as e:
            logger.error(f"Search failed with error: {e}")
            return SearchResult(
                status=SearchStatus.ERROR,
                final_state=None,
                best_hypothesis=None,
                path=[],
                stats=self.stats,
                error_message=str(e)
            )
    
    def _search_loop(
        self,
        goal_condition: Callable[[HypothesisState], bool], 
        heuristic_function: Callable[[HypothesisState], float]
    ) -> SearchResult:
        """Main A* search loop."""
        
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
            
            logger.debug(f"Expanding state {current_state.state_id} "
                        f"(cost: {current_state.search_metadata.total_cost:.3f}, "
                        f"beam: {current_state.beam_size})")
            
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
                    stats=self.stats.copy()
                )
            
            # Update best state seen
            if best_state is None or self._is_better_state(current_state, best_state):
                best_state = current_state
            
            # Generate successor states
            successors = self.get_successor_states(current_state, heuristic_function)
            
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
            stats=self.stats.copy()
        )
    
    def get_successor_states(
        self,
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float]
    ) -> List[HypothesisState]:
        """
        Generate successor states from current state.
        
        Follows the TODO.md skeleton loop:
        1. Score hypotheses by MDL + likelihood
        2. Check decision instability 
        3. If unstable: expand highest VOI hypothesis
        4. If stable: check invariance gate before commit
        
        Args:
            state: Current state
            heuristic_function: Heuristic function for new states
            
        Returns:
            List of successor states
        """
        successors = []
        
        # Step 1: Score hypotheses (already done in state representation)
        top_k = state.top_k_hypotheses(self.config.top_k_for_stability)
        
        if not top_k:
            return successors
        
        # Step 2: Check decision instability
        instability = state.compute_decision_instability(k=self.config.top_k_for_stability)
        logger.debug(f"Decision instability: {instability:.3f}")
        
        # Step 3: Handle instability with VOI-guided expansion
        if instability > self.config.decision_instability_threshold and self.config.enable_voi_guidance:
            successors.extend(self._generate_expansion_successors(state, heuristic_function))
        
        # Step 4: Generate evaluation and commit successors
        successors.extend(self._generate_evaluation_successors(state, heuristic_function))
        
        # Apply CRM operations if enabled
        if self.config.enable_crm:
            successors.extend(self._generate_crm_successors(state, heuristic_function))
        
        return successors
    
    def _generate_expansion_successors(
        self, 
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float]
    ) -> List[HypothesisState]:
        """Generate successors via VOI-guided hypothesis expansion."""
        successors = []
        
        if not self.config.enable_voi_guidance:
            return successors
        
        # Get expansion candidates
        candidates = state.get_expansion_candidates()
        
        if not candidates:
            return successors
        
        # Use VOI chooser to select best expansion
        try:
            # Note: This is a simplified integration - full integration would 
            # require more detailed VOI computation
            for hyp_idx, refinement_target in candidates[:self.config.expand_budget]:
                hypothesis = state.hypotheses[hyp_idx]
                
                # Create expanded hypothesis (simplified)
                new_hypothesis = self._expand_hypothesis(hypothesis, refinement_target)
                if new_hypothesis:
                    # Create new beam with expanded hypothesis
                    new_hypotheses = state.hypotheses.copy()
                    new_hypotheses[hyp_idx] = new_hypothesis
                    
                    # Create successor state
                    cost_delta = 1.0  # Expansion cost
                    successor = state.create_successor_state(
                        transition=StateTransition.EXPAND,
                        new_hypotheses=new_hypotheses,
                        cost_delta=cost_delta,
                        heuristic_estimate=heuristic_function(state)  # Will be recomputed
                    )
                    successor.search_metadata.heuristic_cost = heuristic_function(successor)
                    
                    successors.append(successor)
                    self.stats['voi_refinements'] += 1
        
        except Exception as e:
            logger.warning(f"VOI expansion failed: {e}")
        
        return successors
    
    def _generate_evaluation_successors(
        self,
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float]
    ) -> List[HypothesisState]:
        """Generate successors for hypothesis evaluation and commitment."""
        successors = []
        
        # Create evaluation successor (re-score on training data)
        eval_successor = state.create_successor_state(
            transition=StateTransition.EVALUATE,
            new_hypotheses=self._rescore_hypotheses(state.hypotheses, state.training_data),
            cost_delta=0.1,  # Small evaluation cost
            heuristic_estimate=0.0  # Will be recomputed
        )
        eval_successor.search_metadata.heuristic_cost = heuristic_function(eval_successor)
        successors.append(eval_successor)
        
        # If decision invariance gate is enabled, create gated commit successor
        if self.config.enable_invariance_gate and state.top_hypothesis:
            gate_decision = self.invariance_gate.check_invariance(
                state.hypotheses,
                budget_remaining=self.config.expand_budget
            )
            self.stats['gate_checks'] += 1
            
            if gate_decision.passed:
                self.stats['gate_passes'] += 1
                commit_successor = state.create_successor_state(
                    transition=StateTransition.COMMIT,
                    new_hypotheses=[state.top_hypothesis],  # Commit to best
                    cost_delta=0.0,
                    heuristic_estimate=0.0  # Goal reached
                )
                commit_successor.search_metadata.heuristic_cost = heuristic_function(commit_successor)
                successors.append(commit_successor)
        
        return successors
    
    def _generate_crm_successors(
        self,
        state: HypothesisState,
        heuristic_function: Callable[[HypothesisState], float]
    ) -> List[HypothesisState]:
        """Generate successors using CRM operations."""
        successors = []
        
        # Check memory pressure
        memory_pressure = self.crm_operations.compute_memory_pressure(state)
        
        # Generate collapse successor if memory pressure is high
        if memory_pressure > 0.7:  # High memory pressure
            collapsed_hypotheses = self.crm_operations.collapse_intermediate_traces(state.hypotheses)
            if collapsed_hypotheses != state.hypotheses:
                collapse_successor = state.create_successor_state(
                    transition=StateTransition.COLLAPSE,
                    new_hypotheses=collapsed_hypotheses,
                    cost_delta=0.05,  # Small collapse cost
                    heuristic_estimate=0.0  # Will be recomputed
                )
                collapse_successor.search_metadata.heuristic_cost = heuristic_function(collapse_successor)
                collapse_successor.search_metadata.memory_pressure = memory_pressure * 0.7  # Reduced
                successors.append(collapse_successor)
                self.stats['crm_collapses'] += 1
        
        return successors
    
    def _expand_hypothesis(
        self, 
        hypothesis: ProgramHypothesis, 
        refinement_target: str
    ) -> Optional[ProgramHypothesis]:
        """
        Expand a hypothesis with a specific refinement.
        
        This is a simplified implementation - full expansion would involve
        the VOI chooser and program builder components.
        """
        try:
            # Create copy of hypothesis
            new_hypothesis = ProgramHypothesis(
                program_steps=hypothesis.program_steps.copy(),
                mdl_score=hypothesis.mdl_score,
                likelihood_score=hypothesis.likelihood_score,
                confidence=hypothesis.confidence * 0.9,  # Slightly reduced confidence
                refinement_history=hypothesis.refinement_history.copy(),
                builder_state=hypothesis.builder_state,
                metadata=hypothesis.metadata.copy()
            )
            
            # Apply refinement (simplified)
            new_hypothesis.metadata[f'refined_{refinement_target}'] = True
            new_hypothesis.mdl_score += 0.1  # Small cost increase
            
            return new_hypothesis
            
        except Exception as e:
            logger.warning(f"Hypothesis expansion failed: {e}")
            return None
    
    def _rescore_hypotheses(
        self,
        hypotheses: List[ProgramHypothesis],
        training_data: List[Tuple[Any, Any]]
    ) -> List[ProgramHypothesis]:
        """Re-score hypotheses on training data."""
        # This would integrate with the actual ARC evaluator
        # For now, just return the same hypotheses
        return hypotheses
    
    def _should_terminate(self) -> bool:
        """Check if search should terminate."""
        # Time limit
        if time.time() - self.stats['start_time'] > self.config.max_time_seconds:
            return True
        
        # Iteration limit  
        if self.stats['iterations'] >= self.config.max_iterations:
            return True
        
        # Memory limit (approximate)
        if len(self.transposition_table) > 10000:  # Simple memory check
            return True
        
        return False
    
    def _is_better_state(self, state1: HypothesisState, state2: HypothesisState) -> bool:
        """Check if state1 is better than state2."""
        if not state1.top_hypothesis or not state2.top_hypothesis:
            return False
        
        return (state1.top_hypothesis.combined_score > 
                state2.top_hypothesis.combined_score)
    
    def _reconstruct_path(self, final_state: HypothesisState) -> List[HypothesisState]:
        """Reconstruct solution path from final state."""
        path = []
        current = final_state
        
        while current:
            path.append(current)
            
            # Find parent state
            parent_hash = current.search_metadata.parent_state_hash
            if parent_hash and parent_hash in self.transposition_table:
                current = self.transposition_table[parent_hash]
            else:
                break
        
        path.reverse()
        return path
    
    def estimate_cost_to_goal(self, state: HypothesisState) -> float:
        """
        Admissible heuristic function for A* search.
        
        Estimates remaining cost to reach goal state based on:
        - Current hypothesis quality (inverse of best score)
        - Decision instability (more unstable = more work needed)
        - Beam diversity (more diverse = more refinement needed)
        """
        if not state.hypotheses:
            return float('inf')
        
        # Base cost from hypothesis quality
        best_score = state.top_hypothesis.combined_score if state.top_hypothesis else 0.0
        base_cost = max(0.0, 1.0 - best_score)  # Inverse quality
        
        # Instability penalty
        instability = state.compute_decision_instability()
        instability_cost = instability * 2.0
        
        # Diversity penalty (simplified)
        diversity = len(set(h.combined_score for h in state.hypotheses)) / max(len(state.hypotheses), 1)
        diversity_cost = diversity * 0.5
        
        total_heuristic = base_cost + instability_cost + diversity_cost
        
        logger.debug(f"Heuristic for {state.state_id}: {total_heuristic:.3f} "
                    f"(base: {base_cost:.3f}, instability: {instability_cost:.3f}, "
                    f"diversity: {diversity_cost:.3f})")
        
        return total_heuristic