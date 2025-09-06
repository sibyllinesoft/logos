"""
Hypothesis State Representation for A* Search

This module defines the state space representation used by the A* planner
to search over beams of program hypotheses. Each state represents a point
in the search space containing:
- Current beam of hypotheses (programs)
- Search metadata (iteration, cost, stability)
- State transitions (expand, collapse, evaluate actions)

The state space is designed to integrate with the existing ARC DSL program
generation system and support CRM operations for memory management.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Union, FrozenSet
from enum import Enum
import logging

# Import from existing ARC components
from ..generator.program_builder import IncrementalProgramBuilder, BuildStep
from ..dsl.grammar import Operation, DSLType
from ..dsl.cost_model import estimate_program_cost
from ..voi.voi_chooser import RefinementResult

logger = logging.getLogger(__name__)


class StateTransition(Enum):
    """Types of state transitions in the search space."""
    
    EXPAND = "expand"        # Expand a specific hypothesis
    COLLAPSE = "collapse"    # Collapse intermediate traces
    EVALUATE = "evaluate"    # Evaluate hypotheses on training data
    REFINE = "refine"        # VOI-driven refinement
    COMMIT = "commit"        # Commit to a program execution
    REVERT = "revert"        # Revert to previous state


@dataclass
class SearchMetadata:
    """
    Metadata about the search state for A* algorithm.
    
    Attributes:
        iteration: Current search iteration number
        total_cost: Cumulative cost to reach this state
        heuristic_cost: Estimated cost to goal from this state
        stability_score: Measure of decision stability (0-1)
        memory_pressure: Current memory usage pressure (0-1)
        parent_state_hash: Hash of parent state for path reconstruction
        transition_taken: Type of transition that created this state
        timestamp: When this state was created
    """
    iteration: int
    total_cost: float
    heuristic_cost: float
    stability_score: float = 0.0
    memory_pressure: float = 0.0
    parent_state_hash: Optional[str] = None
    transition_taken: Optional[StateTransition] = None
    timestamp: float = field(default_factory=time.time)
    
    @property
    def total_estimated_cost(self) -> float:
        """Total estimated cost for A* (g + h)."""
        return self.total_cost + self.heuristic_cost


@dataclass
class ProgramHypothesis:
    """
    Represents a single program hypothesis in the beam.
    
    Attributes:
        program_steps: Sequence of operations forming the program
        mdl_score: Minimum Description Length score
        likelihood_score: Likelihood on training data
        confidence: Confidence estimate (0-1)
        refinement_history: History of VOI refinements applied
        builder_state: Current state of incremental builder
        metadata: Additional metadata about this hypothesis
    """
    program_steps: List[BuildStep]
    mdl_score: float
    likelihood_score: float
    confidence: float = 0.5
    refinement_history: List[RefinementResult] = field(default_factory=list)
    builder_state: Optional[IncrementalProgramBuilder] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def combined_score(self) -> float:
        """Combined score for ranking (MDL + likelihood)."""
        return self.mdl_score + self.likelihood_score
    
    @property
    def program_cost(self) -> float:
        """Calculate program execution cost."""
        if not self.program_steps:
            return 0.0
        
        # Use existing cost model from DSL
        operations = [step.operation for step in self.program_steps]
        return estimate_program_cost(operations)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for hashing/serialization."""
        return {
            'program_steps': [
                {
                    'operation': step.operation.name if hasattr(step.operation, 'name') else str(step.operation),
                    'input_type': step.input_type.name if hasattr(step.input_type, 'name') else str(step.input_type),
                    'output_type': step.output_type.name if hasattr(step.output_type, 'name') else str(step.output_type),
                    'position': step.position
                }
                for step in self.program_steps
            ],
            'mdl_score': self.mdl_score,
            'likelihood_score': self.likelihood_score,
            'confidence': self.confidence
        }


@dataclass
class HypothesisState:
    """
    Represents a complete state in the hypothesis search space.
    
    This is the primary state representation used by the A* planner.
    Each state contains a beam of program hypotheses along with search
    metadata needed for the A* algorithm.
    
    Attributes:
        hypotheses: Current beam of program hypotheses
        search_metadata: A* search metadata for this state
        decision_context: Context for decision invariance checking
        training_data: Training pairs for evaluation
        goal_condition: Goal condition for the search
        state_id: Unique identifier for this state
    """
    hypotheses: List[ProgramHypothesis]
    search_metadata: SearchMetadata
    decision_context: Dict[str, Any] = field(default_factory=dict)
    training_data: List[Tuple[Any, Any]] = field(default_factory=list)
    goal_condition: Optional[Dict[str, Any]] = None
    state_id: Optional[str] = None
    
    def __post_init__(self):
        """Generate state ID if not provided."""
        if self.state_id is None:
            self.state_id = self._generate_state_id()
    
    def _generate_state_id(self) -> str:
        """Generate unique state identifier based on hypotheses."""
        # Create hash from hypotheses and metadata
        state_data = {
            'hypotheses': [h.to_dict() for h in self.hypotheses],
            'iteration': self.search_metadata.iteration,
            'timestamp': self.search_metadata.timestamp
        }
        
        state_str = json.dumps(state_data, sort_keys=True)
        return hashlib.sha256(state_str.encode()).hexdigest()[:16]
    
    @property
    def beam_size(self) -> int:
        """Number of hypotheses in current beam."""
        return len(self.hypotheses)
    
    @property 
    def top_hypothesis(self) -> Optional[ProgramHypothesis]:
        """Get the highest-scored hypothesis in the beam."""
        if not self.hypotheses:
            return None
        return max(self.hypotheses, key=lambda h: h.combined_score)
    
    @property
    def top_k_hypotheses(self, k: int = 3) -> List[ProgramHypothesis]:
        """Get top-K hypotheses by combined score."""
        return sorted(self.hypotheses, key=lambda h: h.combined_score, reverse=True)[:k]
    
    def compute_decision_instability(self, previous_state: Optional['HypothesisState'] = None, k: int = 3) -> float:
        """
        Compute decision instability metric.
        
        Measures how much the top-K rankings have changed since the previous state.
        High instability indicates need for further expansion.
        
        Args:
            previous_state: Previous state to compare against
            k: Number of top hypotheses to consider
            
        Returns:
            Instability score (0 = stable, 1 = completely unstable)
        """
        if previous_state is None or not previous_state.hypotheses:
            return 0.0  # No previous state to compare
            
        current_top_k = self.top_k_hypotheses(k)
        previous_top_k = previous_state.top_k_hypotheses(k)
        
        if not current_top_k or not previous_top_k:
            return 0.0
        
        # Compare rankings - count position changes
        rank_changes = 0
        for i, current_hyp in enumerate(current_top_k):
            # Find this hypothesis in previous ranking
            for j, prev_hyp in enumerate(previous_top_k):
                if self._hypotheses_equal(current_hyp, prev_hyp):
                    if i != j:  # Position changed
                        rank_changes += abs(i - j)
                    break
            else:
                # Hypothesis not in previous top-K
                rank_changes += k
        
        # Normalize by maximum possible rank changes
        max_changes = k * k
        return min(rank_changes / max_changes, 1.0) if max_changes > 0 else 0.0
    
    def _hypotheses_equal(self, h1: ProgramHypothesis, h2: ProgramHypothesis) -> bool:
        """Check if two hypotheses represent the same program."""
        if len(h1.program_steps) != len(h2.program_steps):
            return False
        
        for s1, s2 in zip(h1.program_steps, h2.program_steps):
            if (s1.operation != s2.operation or 
                s1.input_type != s2.input_type or
                s1.output_type != s2.output_type):
                return False
        
        return True
    
    def get_expansion_candidates(self) -> List[Tuple[int, str]]:
        """
        Get candidates for expansion (hypothesis index, refinement target).
        
        Returns list of (hypothesis_index, refinement_target) tuples
        representing possible expansions from this state.
        """
        candidates = []
        
        for i, hypothesis in enumerate(self.hypotheses):
            # For each hypothesis, identify possible refinement points
            for j, step in enumerate(hypothesis.program_steps):
                if step.alternatives:  # Has alternative operations
                    candidates.append((i, f"step_{j}_alternatives"))
                
                # Could expand incomplete operations
                if hasattr(step, 'metadata') and step.metadata.get('incomplete', False):
                    candidates.append((i, f"step_{j}_completion"))
        
        return candidates
    
    def create_successor_state(
        self, 
        transition: StateTransition,
        new_hypotheses: List[ProgramHypothesis],
        cost_delta: float,
        heuristic_estimate: float
    ) -> 'HypothesisState':
        """
        Create a successor state with updated hypotheses and metadata.
        
        Args:
            transition: Type of transition being applied
            new_hypotheses: New beam of hypotheses
            cost_delta: Additional cost incurred by transition
            heuristic_estimate: New heuristic estimate for successor
            
        Returns:
            New HypothesisState representing the successor
        """
        new_metadata = SearchMetadata(
            iteration=self.search_metadata.iteration + 1,
            total_cost=self.search_metadata.total_cost + cost_delta,
            heuristic_cost=heuristic_estimate,
            stability_score=0.0,  # Will be computed by stability checker
            memory_pressure=self.search_metadata.memory_pressure,
            parent_state_hash=self.state_id,
            transition_taken=transition,
            timestamp=time.time()
        )
        
        successor = HypothesisState(
            hypotheses=new_hypotheses,
            search_metadata=new_metadata,
            decision_context=self.decision_context.copy(),
            training_data=self.training_data.copy(),
            goal_condition=self.goal_condition
        )
        
        return successor
    
    def __hash__(self) -> int:
        """Hash state for use in transposition table."""
        return hash(self.state_id)
    
    def __eq__(self, other) -> bool:
        """Check state equality."""
        if not isinstance(other, HypothesisState):
            return False
        return self.state_id == other.state_id
    
    def __lt__(self, other) -> bool:
        """Comparison for priority queue (A* algorithm)."""
        if not isinstance(other, HypothesisState):
            return False
        return (self.search_metadata.total_estimated_cost < 
                other.search_metadata.total_estimated_cost)


def create_initial_state(
    initial_hypotheses: List[ProgramHypothesis],
    training_data: List[Tuple[Any, Any]],
    goal_condition: Optional[Dict[str, Any]] = None
) -> HypothesisState:
    """
    Create the initial state for A* search.
    
    Args:
        initial_hypotheses: Initial beam of program hypotheses
        training_data: Training pairs for evaluation
        goal_condition: Goal condition for the search
        
    Returns:
        Initial HypothesisState for A* search
    """
    metadata = SearchMetadata(
        iteration=0,
        total_cost=0.0,
        heuristic_cost=0.0,  # Will be computed by heuristic function
        stability_score=1.0,  # Start stable
        memory_pressure=0.0,
        parent_state_hash=None,
        transition_taken=None,
        timestamp=time.time()
    )
    
    return HypothesisState(
        hypotheses=initial_hypotheses,
        search_metadata=metadata,
        decision_context={},
        training_data=training_data,
        goal_condition=goal_condition
    )