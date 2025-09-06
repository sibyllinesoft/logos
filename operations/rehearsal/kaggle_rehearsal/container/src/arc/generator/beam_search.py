"""
Beam Search Program Generator for ARC DSL

Implements typed beam search to generate programs by expanding partial candidates,
scoring by MDL + likelihood, and maintaining top-K hypotheses.
"""

import heapq
import math
import time
from typing import List, Dict, Any, Optional, Tuple, Set, Callable
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from ..dsl.grammar import Operation, DSLType, get_compatible_operations, validate_program
from ..dsl.cost_model import MDLCostModel, default_cost_model
from .anti_unification import AntiUnificationCache
from .program_builder import IncrementalProgramBuilder


@dataclass
class ProgramHypothesis:
    """
    Represents a program candidate during beam search.
    
    Attributes:
        operations: List of operations in the program
        score: Combined MDL + likelihood score (lower is better)
        depth: Current depth/length of program
        completion_status: Whether program is complete or partial
        type_context: Current type context for further expansion
        cached_predictions: Cached predictions on training examples
        metadata: Additional metadata for debugging/analysis
    """
    operations: List[Operation]
    score: float
    depth: int
    completion_status: str  # 'complete', 'partial', 'invalid'
    type_context: DSLType
    cached_predictions: Optional[List[np.ndarray]] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def __lt__(self, other):
        """Enable heap ordering by score."""
        return self.score < other.score
    
    def copy(self) -> 'ProgramHypothesis':
        """Create a copy of this hypothesis."""
        return ProgramHypothesis(
            operations=self.operations.copy(),
            score=self.score,
            depth=self.depth,
            completion_status=self.completion_status,
            type_context=self.type_context,
            cached_predictions=self.cached_predictions.copy() if self.cached_predictions else None,
            metadata=self.metadata.copy()
        )
    
    def extend(self, operation: Operation) -> 'ProgramHypothesis':
        """
        Create new hypothesis by extending with an operation.
        
        Args:
            operation: Operation to add
            
        Returns:
            New extended hypothesis
        """
        new_ops = self.operations + [operation]
        new_hyp = ProgramHypothesis(
            operations=new_ops,
            score=float('inf'),  # Will be recalculated
            depth=self.depth + 1,
            completion_status='partial',
            type_context=operation.signature.output,
            metadata=self.metadata.copy()
        )
        return new_hyp


@dataclass 
class SearchState:
    """
    Represents the current state of beam search.
    
    Attributes:
        beam: Current beam of hypotheses (priority queue)
        completed: List of completed programs
        iteration: Current iteration number
        expansions_count: Total number of expansions performed
        start_time: Search start time
        best_score: Best score seen so far
    """
    beam: List[ProgramHypothesis]
    completed: List[ProgramHypothesis] 
    iteration: int = 0
    expansions_count: int = 0
    start_time: float = 0.0
    best_score: float = float('inf')
    
    def __post_init__(self):
        if self.start_time == 0.0:
            self.start_time = time.time()
    
    def add_to_beam(self, hypothesis: ProgramHypothesis, beam_size: int):
        """Add hypothesis to beam, maintaining size limit."""
        heapq.heappush(self.beam, hypothesis)
        
        if len(self.beam) > beam_size:
            # Remove worst hypothesis
            heapq.heappop(self.beam)
    
    def get_beam_sorted(self) -> List[ProgramHypothesis]:
        """Get beam sorted by score (best first)."""
        return sorted(self.beam, key=lambda h: h.score)
    
    def prune_beam(self, beam_size: int):
        """Prune beam to specified size."""
        if len(self.beam) <= beam_size:
            return
        
        # Keep only the best hypotheses
        self.beam = sorted(self.beam, key=lambda h: h.score)[:beam_size]


class BeamSearchGenerator:
    """
    Main beam search generator for ARC DSL programs.
    
    Uses typed expansion to generate programs, scoring by MDL + likelihood
    on training pairs, and maintains a beam of top-N candidates.
    """
    
    def __init__(self,
                 beam_size: int = 10,
                 max_depth: int = 5,
                 max_iterations: int = 100,
                 cost_model: Optional[MDLCostModel] = None,
                 cache: Optional[AntiUnificationCache] = None,
                 expansion_temperature: float = 1.0,
                 diversity_penalty: float = 0.1):
        """
        Initialize beam search generator.
        
        Args:
            beam_size: Maximum number of hypotheses in beam
            max_depth: Maximum program depth/length
            max_iterations: Maximum search iterations
            cost_model: MDL cost model for scoring
            cache: Anti-unification cache for shared patterns
            expansion_temperature: Temperature for expansion scoring
            diversity_penalty: Penalty for similar programs in beam
        """
        self.beam_size = beam_size
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.cost_model = cost_model or default_cost_model
        self.cache = cache or AntiUnificationCache()
        self.expansion_temperature = expansion_temperature
        self.diversity_penalty = diversity_penalty
        
        # Statistics tracking
        self.stats = {
            'total_expansions': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'pruned_invalid': 0,
            'pruned_duplicate': 0,
        }
    
    def generate(self, 
                 training_examples: List[Tuple[np.ndarray, np.ndarray]],
                 initial_type: DSLType = DSLType.GRID,
                 target_type: DSLType = DSLType.GRID,
                 timeout_seconds: Optional[float] = None) -> List[ProgramHypothesis]:
        """
        Generate programs using beam search.
        
        Args:
            training_examples: List of (input, output) pairs
            initial_type: Input type for programs
            target_type: Expected output type
            timeout_seconds: Optional timeout
            
        Returns:
            List of best program hypotheses found
        """
        if not training_examples:
            raise ValueError("No training examples provided")
        
        # Initialize search state
        state = SearchState(
            beam=[],
            completed=[],
            start_time=time.time()
        )
        
        # Create initial hypotheses
        initial_hypotheses = self._create_initial_hypotheses(initial_type)
        for hyp in initial_hypotheses:
            state.add_to_beam(hyp, self.beam_size)
        
        # Main search loop
        while (state.iteration < self.max_iterations and 
               state.beam and
               (timeout_seconds is None or 
                time.time() - state.start_time < timeout_seconds)):
            
            self._search_iteration(state, training_examples, target_type)
            state.iteration += 1
            
            # Early stopping if we have good complete programs
            if (len(state.completed) >= self.beam_size and 
                state.completed[0].score < 1.0):
                break
        
        # Combine beam and completed programs, return best
        all_programs = state.get_beam_sorted() + state.completed
        all_programs.sort(key=lambda h: h.score)
        
        return all_programs[:self.beam_size]
    
    def _create_initial_hypotheses(self, initial_type: DSLType) -> List[ProgramHypothesis]:
        """Create initial single-operation hypotheses."""
        hypotheses = []
        
        # Get all operations that can take the initial type
        compatible_ops = get_compatible_operations(initial_type)
        
        # Filter to only single-argument operations for now
        single_arg_ops = [op for op in compatible_ops 
                         if op in ['segment', 'map_colors', 'mirror', 'rotate']]
        
        for op_name in single_arg_ops:
            # Create minimal program with single operation
            builder = IncrementalProgramBuilder()
            builder.set_input_type(initial_type)
            
            try:
                program = builder.add_operation(op_name).build()
                if program:
                    hyp = ProgramHypothesis(
                        operations=program,
                        score=float('inf'),  # Will be calculated
                        depth=1,
                        completion_status='partial',
                        type_context=program[-1].signature.output,
                        metadata={'initial_op': op_name}
                    )
                    hypotheses.append(hyp)
            except Exception:
                # Skip invalid initial operations
                continue
        
        return hypotheses
    
    def _search_iteration(self, 
                         state: SearchState,
                         training_examples: List[Tuple[np.ndarray, np.ndarray]],
                         target_type: DSLType):
        """Perform one iteration of beam search."""
        if not state.beam:
            return
        
        # Get current beam
        current_beam = state.get_beam_sorted()
        new_hypotheses = []
        
        # Expand each hypothesis in current beam
        for hypothesis in current_beam:
            if hypothesis.depth >= self.max_depth:
                # Move to completed if it produces target type
                if hypothesis.type_context == target_type:
                    state.completed.append(hypothesis)
                continue
            
            # Generate expansions
            expansions = self._expand_hypothesis(hypothesis, training_examples, target_type)
            new_hypotheses.extend(expansions)
            
            state.expansions_count += len(expansions)
        
        # Score all new hypotheses
        for hyp in new_hypotheses:
            hyp.score = self._score_hypothesis(hyp, training_examples)
        
        # Filter out invalid and duplicate hypotheses
        new_hypotheses = self._filter_hypotheses(new_hypotheses, state)
        
        # Update beam with new hypotheses
        state.beam = []
        for hyp in new_hypotheses:
            state.add_to_beam(hyp, self.beam_size)
        
        # Update best score
        if new_hypotheses:
            best_new = min(h.score for h in new_hypotheses)
            state.best_score = min(state.best_score, best_new)
    
    def _expand_hypothesis(self, 
                          hypothesis: ProgramHypothesis,
                          training_examples: List[Tuple[np.ndarray, np.ndarray]],
                          target_type: DSLType) -> List[ProgramHypothesis]:
        """
        Expand a single hypothesis by adding compatible operations.
        
        Args:
            hypothesis: Hypothesis to expand
            training_examples: Training data
            target_type: Target output type
            
        Returns:
            List of expanded hypotheses
        """
        expansions = []
        
        # Check cache for common patterns
        cache_key = self._hypothesis_cache_key(hypothesis)
        cached_expansions = self.cache.get_expansions(cache_key)
        
        if cached_expansions:
            self.stats['cache_hits'] += 1
            # Use cached expansions as starting point
            for cached_ops in cached_expansions:
                new_hyp = hypothesis.copy()
                new_hyp.operations.extend(cached_ops)
                new_hyp.depth += len(cached_ops)
                if cached_ops:
                    new_hyp.type_context = cached_ops[-1].signature.output
                expansions.append(new_hyp)
        else:
            self.stats['cache_misses'] += 1
        
        # Get compatible operations for current type
        current_type = hypothesis.type_context
        compatible_ops = get_compatible_operations(current_type)
        
        # Filter to single-argument operations
        single_arg_ops = [op for op in compatible_ops 
                         if op in ['segment', 'map_colors', 'mirror', 'rotate']]
        
        # Prioritize operations that move toward target type
        prioritized_ops = self._prioritize_operations(
            single_arg_ops, current_type, target_type, training_examples
        )
        
        # Create expansions
        for op_name in prioritized_ops[:3]:  # Limit expansions per hypothesis
            try:
                builder = IncrementalProgramBuilder()
                builder.set_operations(hypothesis.operations)
                
                new_program = builder.add_operation(op_name).build()
                if new_program and validate_program(new_program):
                    new_hyp = hypothesis.extend(new_program[-1])
                    
                    # Check if this completes a valid program
                    if new_hyp.type_context == target_type:
                        new_hyp.completion_status = 'complete'
                    
                    expansions.append(new_hyp)
                
            except Exception as e:
                # Skip invalid expansions
                self.stats['pruned_invalid'] += 1
                continue
        
        # Cache successful expansion patterns
        if expansions and not cached_expansions:
            expansion_ops = [exp.operations[-1:] for exp in expansions[:3]]
            self.cache.store_expansions(cache_key, expansion_ops)
        
        return expansions
    
    def _prioritize_operations(self, 
                              operations: List[str],
                              current_type: DSLType,
                              target_type: DSLType,
                              training_examples: List[Tuple[np.ndarray, np.ndarray]]) -> List[str]:
        """
        Prioritize operations based on type compatibility and heuristics.
        
        Args:
            operations: Available operations
            current_type: Current type context
            target_type: Target output type
            training_examples: Training data for heuristics
            
        Returns:
            Sorted list of operation names (best first)
        """
        scores = []
        
        for op_name in operations:
            score = 0.0
            
            # Type progression score - prefer operations that move toward target
            if current_type != target_type:
                # This is a simplified heuristic - could be much more sophisticated
                if op_name in ['segment', 'components'] and target_type == DSLType.OBJECT_LIST:
                    score += 2.0
                elif op_name in ['argmax'] and current_type == DSLType.OBJECT_LIST:
                    score += 1.5
                elif op_name in ['mirror', 'rotate', 'translate'] and target_type == DSLType.GRID:
                    score += 1.0
            
            # Operation frequency/usefulness heuristic
            usefulness_scores = {
                'segment': 2.0,
                'components': 1.8,
                'map_colors': 1.5,
                'mirror': 1.2,
                'rotate': 1.2,
                'translate': 1.0,
                'argmax': 1.3,
                'fill': 1.1,
            }
            score += usefulness_scores.get(op_name, 0.5)
            
            # Cost penalty (prefer cheaper operations)
            op_cost = self.cost_model.operation_costs.get(op_name, 2.0)
            score -= 0.1 * op_cost
            
            scores.append((score, op_name))
        
        # Sort by score (descending)
        scores.sort(reverse=True)
        return [op_name for _, op_name in scores]
    
    def _score_hypothesis(self,
                         hypothesis: ProgramHypothesis, 
                         training_examples: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        """
        Score a hypothesis using MDL + likelihood.
        
        Args:
            hypothesis: Hypothesis to score
            training_examples: Training data
            
        Returns:
            Score (lower is better)
        """
        # Get predictions if not cached
        if hypothesis.cached_predictions is None:
            try:
                hypothesis.cached_predictions = self._get_predictions(
                    hypothesis, training_examples
                )
            except Exception:
                # If prediction fails, assign very high cost
                return float('inf')
        
        # Extract targets
        targets = [target for _, target in training_examples]
        
        # Calculate MDL cost
        mdl_cost = self.cost_model.total_cost(
            hypothesis.operations,
            hypothesis.cached_predictions, 
            targets
        )
        
        # Add complexity penalty
        complexity_penalty = self.cost_model.complexity_penalty(hypothesis.operations)
        
        # Add diversity penalty if enabled
        diversity_penalty = 0.0
        if self.diversity_penalty > 0:
            diversity_penalty = self.diversity_penalty * hypothesis.depth
        
        total_score = mdl_cost + complexity_penalty + diversity_penalty
        
        return total_score
    
    def _get_predictions(self,
                        hypothesis: ProgramHypothesis,
                        training_examples: List[Tuple[np.ndarray, np.ndarray]]) -> List[np.ndarray]:
        """
        Execute program to get predictions on training examples.
        
        This is a placeholder - would need actual program execution engine.
        """
        predictions = []
        
        for input_grid, _ in training_examples:
            try:
                # This would execute the actual program
                # For now, return input as placeholder
                prediction = input_grid.copy()
                predictions.append(prediction)
            except Exception:
                # If execution fails, return empty grid
                predictions.append(np.zeros_like(input_grid))
        
        return predictions
    
    def _filter_hypotheses(self, 
                          hypotheses: List[ProgramHypothesis],
                          state: SearchState) -> List[ProgramHypothesis]:
        """Filter out invalid and duplicate hypotheses."""
        filtered = []
        seen_signatures = set()
        
        for hyp in hypotheses:
            # Skip invalid programs
            if not validate_program(hyp.operations):
                self.stats['pruned_invalid'] += 1
                continue
            
            # Skip duplicates based on operation sequence
            signature = self._hypothesis_signature(hyp)
            if signature in seen_signatures:
                self.stats['pruned_duplicate'] += 1
                continue
            
            seen_signatures.add(signature)
            filtered.append(hyp)
        
        return filtered
    
    def _hypothesis_signature(self, hypothesis: ProgramHypothesis) -> str:
        """Create signature for duplicate detection."""
        return "|".join(op.name for op in hypothesis.operations)
    
    def _hypothesis_cache_key(self, hypothesis: ProgramHypothesis) -> str:
        """Create cache key for hypothesis."""
        return f"{hypothesis.type_context.value}_{hypothesis.depth}"
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get search statistics."""
        return self.stats.copy()
    
    def reset_statistics(self):
        """Reset search statistics."""
        for key in self.stats:
            self.stats[key] = 0