"""
CRM Operations - Compress, Revert, Memory Management

Implements the CRM (Compress, Revert, Memory) operations for hypothesis
management during search. These operations manage memory pressure by:
- Collapsing intermediate computation traces when memory is high
- Expanding hypotheses under decision-instability conditions  
- Managing memory budgets and pressure tracking
- Coordinating with the Decision-Invariance Gate

Key Components:
- CRMOperations: Main interface for CRM functionality
- MemoryPressure: Memory pressure tracking and metrics
- CollapseStrategy: Different strategies for trace compression
- ExpandStrategy: Different strategies for hypothesis expansion
"""

import logging
import time
import gc
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
import os
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Union
from enum import Enum
import math

from .hypothesis_states import HypothesisState, ProgramHypothesis, StateTransition

logger = logging.getLogger(__name__)


class CollapseStrategy(Enum):
    """Strategies for collapsing intermediate traces."""
    
    LEAST_RECENT = "least_recent"          # Collapse oldest refinements first
    LOWEST_CONFIDENCE = "lowest_confidence" # Collapse least confident hypotheses
    HIGHEST_COST = "highest_cost"          # Collapse most expensive traces
    ADAPTIVE = "adaptive"                  # Adaptive strategy based on context


class ExpandStrategy(Enum):
    """Strategies for hypothesis expansion under decision-instability."""
    
    HIGHEST_VOI = "highest_voi"           # Expand hypothesis with highest VOI
    MOST_UNSTABLE = "most_unstable"      # Expand most unstable hypothesis
    BALANCED = "balanced"                 # Balance VOI and instability
    GRADIENT_BASED = "gradient_based"     # Expand based on gradient information


@dataclass
class MemoryPressure:
    """
    Tracks memory pressure and usage metrics.
    
    Memory pressure is computed from multiple sources:
    - Hypothesis beam size and complexity
    - Intermediate computation traces
    - System memory usage
    - Search state table size
    """
    
    current_usage_mb: float
    max_budget_mb: float
    hypothesis_count: int
    trace_count: int
    search_states: int
    system_memory_pct: float
    
    @property
    def pressure_ratio(self) -> float:
        """Overall memory pressure ratio (0-1)."""
        usage_pressure = self.current_usage_mb / max(self.max_budget_mb, 1.0)
        system_pressure = self.system_memory_pct / 100.0
        return min(max(usage_pressure, system_pressure), 1.0)
    
    @property
    def is_high_pressure(self) -> bool:
        """Whether memory pressure is critically high."""
        return self.pressure_ratio > 0.8
    
    @property
    def needs_collapse(self) -> bool:
        """Whether CRM collapse operations are recommended."""
        return self.pressure_ratio > 0.7 or self.hypothesis_count > 50


@dataclass
class CRMConfig:
    """Configuration for CRM operations."""
    
    # Memory limits
    max_memory_budget_mb: int = 512
    memory_warning_threshold: float = 0.7
    memory_critical_threshold: float = 0.9
    
    # Collapse parameters
    collapse_strategy: CollapseStrategy = CollapseStrategy.ADAPTIVE
    min_hypotheses_after_collapse: int = 3
    collapse_batch_size: int = 5
    
    # Expansion parameters
    expand_strategy: ExpandStrategy = ExpandStrategy.BALANCED
    max_expansions_per_cycle: int = 3
    expansion_cost_threshold: float = 10.0
    
    # Trace management
    max_refinement_history_length: int = 10
    trace_compression_ratio: float = 0.5
    
    # System integration
    gc_after_collapse: bool = True
    monitor_system_memory: bool = True


class CRMOperations:
    """
    Main interface for CRM (Compress, Revert, Memory) operations.
    
    Handles memory management during hypothesis search by collapsing
    intermediate traces and expanding under decision-instability.
    """
    
    def __init__(self, config: CRMConfig):
        """
        Initialize CRM operations.
        
        Args:
            config: CRM configuration parameters
        """
        self.config = config
        self.collapse_count = 0
        self.expand_count = 0
        self.memory_history: List[MemoryPressure] = []
        
    def compute_memory_pressure(self, state: HypothesisState) -> float:
        """
        Compute current memory pressure for the given state.
        
        Args:
            state: Current hypothesis state
            
        Returns:
            Memory pressure ratio (0-1)
        """
        try:
            # Estimate hypothesis memory usage
            hypothesis_size = self._estimate_hypothesis_memory(state.hypotheses)
            
            # Count traces and refinements
            total_traces = sum(
                len(h.refinement_history) for h in state.hypotheses
            )
            
            # Get system memory usage
            system_memory = 0.0
            if self.config.monitor_system_memory and HAS_PSUTIL:
                try:
                    process = psutil.Process(os.getpid())
                    system_memory = process.memory_percent()
                except:
                    pass
            
            # Create memory pressure object
            pressure = MemoryPressure(
                current_usage_mb=hypothesis_size / (1024 * 1024),
                max_budget_mb=self.config.max_memory_budget_mb,
                hypothesis_count=len(state.hypotheses),
                trace_count=total_traces,
                search_states=len(getattr(state, 'search_states', [])),
                system_memory_pct=system_memory
            )
            
            # Store in history
            self.memory_history.append(pressure)
            if len(self.memory_history) > 100:  # Keep limited history
                self.memory_history = self.memory_history[-100:]
            
            logger.debug(f"Memory pressure: {pressure.pressure_ratio:.3f} "
                        f"({pressure.current_usage_mb:.1f}MB / {pressure.max_budget_mb}MB)")
            
            return pressure.pressure_ratio
            
        except Exception as e:
            logger.warning(f"Failed to compute memory pressure: {e}")
            return 0.5  # Default to moderate pressure
    
    def collapse_intermediate_traces(
        self, 
        hypotheses: List[ProgramHypothesis],
        target_reduction: Optional[float] = None
    ) -> List[ProgramHypothesis]:
        """
        Collapse intermediate computation traces to reduce memory usage.
        
        Args:
            hypotheses: List of hypotheses to potentially collapse
            target_reduction: Target reduction ratio (0-1), None for auto
            
        Returns:
            List of hypotheses with collapsed traces
        """
        if not hypotheses:
            return hypotheses
        
        logger.debug(f"Collapsing traces for {len(hypotheses)} hypotheses "
                    f"using strategy {self.config.collapse_strategy}")
        
        # Determine target reduction
        if target_reduction is None:
            target_reduction = self.config.trace_compression_ratio
        
        # Apply collapse strategy
        if self.config.collapse_strategy == CollapseStrategy.LEAST_RECENT:
            collapsed = self._collapse_by_recency(hypotheses, target_reduction)
        elif self.config.collapse_strategy == CollapseStrategy.LOWEST_CONFIDENCE:
            collapsed = self._collapse_by_confidence(hypotheses, target_reduction)
        elif self.config.collapse_strategy == CollapseStrategy.HIGHEST_COST:
            collapsed = self._collapse_by_cost(hypotheses, target_reduction)
        else:  # ADAPTIVE
            collapsed = self._collapse_adaptive(hypotheses, target_reduction)
        
        # Ensure minimum hypothesis count
        if len(collapsed) < self.config.min_hypotheses_after_collapse:
            # Keep top hypotheses by score
            top_hypotheses = sorted(
                hypotheses, 
                key=lambda h: h.combined_score, 
                reverse=True
            )[:self.config.min_hypotheses_after_collapse]
            collapsed = top_hypotheses
        
        # Trigger garbage collection if configured
        if self.config.gc_after_collapse:
            gc.collect()
        
        self.collapse_count += 1
        logger.info(f"Collapsed {len(hypotheses)} → {len(collapsed)} hypotheses "
                   f"(reduction: {(1 - len(collapsed)/len(hypotheses)):.2%})")
        
        return collapsed
    
    def should_expand(
        self, 
        state: HypothesisState, 
        decision_instability: float,
        budget_remaining: int
    ) -> bool:
        """
        Determine if hypothesis expansion should occur.
        
        Args:
            state: Current hypothesis state
            decision_instability: Current decision instability score
            budget_remaining: Remaining expansion budget
            
        Returns:
            Whether expansion should be performed
        """
        # Check budget
        if budget_remaining <= 0:
            return False
        
        # Check instability threshold
        if decision_instability < 0.3:  # Low instability
            return False
        
        # Check memory pressure
        memory_pressure = self.compute_memory_pressure(state)
        if memory_pressure > self.config.memory_critical_threshold:
            logger.debug("Skipping expansion due to high memory pressure")
            return False
        
        # Check expansion cost
        estimated_cost = self._estimate_expansion_cost(state)
        if estimated_cost > self.config.expansion_cost_threshold:
            logger.debug("Skipping expansion due to high estimated cost")
            return False
        
        return True
    
    def expand_hypothesis(
        self,
        hypothesis: ProgramHypothesis,
        expansion_target: str,
        context: Dict[str, Any]
    ) -> Optional[ProgramHypothesis]:
        """
        Expand a specific hypothesis with VOI guidance.
        
        Args:
            hypothesis: Hypothesis to expand
            expansion_target: Target for expansion (e.g., "step_2_alternatives")
            context: Additional context for expansion
            
        Returns:
            Expanded hypothesis or None if expansion failed
        """
        try:
            logger.debug(f"Expanding hypothesis with target: {expansion_target}")
            
            # Create expanded copy
            expanded = ProgramHypothesis(
                program_steps=hypothesis.program_steps.copy(),
                mdl_score=hypothesis.mdl_score,
                likelihood_score=hypothesis.likelihood_score,
                confidence=hypothesis.confidence,
                refinement_history=hypothesis.refinement_history.copy(),
                builder_state=hypothesis.builder_state,
                metadata=hypothesis.metadata.copy()
            )
            
            # Apply expansion based on target
            if "alternatives" in expansion_target:
                expanded = self._expand_alternatives(expanded, expansion_target, context)
            elif "completion" in expansion_target:
                expanded = self._expand_completion(expanded, expansion_target, context)
            else:
                logger.warning(f"Unknown expansion target: {expansion_target}")
                return None
            
            if expanded:
                self.expand_count += 1
                logger.debug(f"Successfully expanded hypothesis (total expansions: {self.expand_count})")
            
            return expanded
            
        except Exception as e:
            logger.error(f"Hypothesis expansion failed: {e}")
            return None
    
    def _estimate_hypothesis_memory(self, hypotheses: List[ProgramHypothesis]) -> int:
        """Estimate memory usage of hypotheses in bytes."""
        total_size = 0
        
        for hypothesis in hypotheses:
            # Program steps
            total_size += len(hypothesis.program_steps) * 64  # Rough estimate
            
            # Refinement history
            total_size += len(hypothesis.refinement_history) * 128
            
            # Metadata
            total_size += len(str(hypothesis.metadata)) * 2
            
            # Builder state (if present)
            if hypothesis.builder_state:
                total_size += 256  # Rough estimate
        
        return total_size
    
    def _collapse_by_recency(
        self, 
        hypotheses: List[ProgramHypothesis], 
        target_reduction: float
    ) -> List[ProgramHypothesis]:
        """Collapse traces by removing least recent refinements."""
        collapsed = []
        
        for hypothesis in hypotheses:
            new_hypothesis = ProgramHypothesis(
                program_steps=hypothesis.program_steps,
                mdl_score=hypothesis.mdl_score,
                likelihood_score=hypothesis.likelihood_score,
                confidence=hypothesis.confidence,
                refinement_history=hypothesis.refinement_history.copy(),
                builder_state=hypothesis.builder_state,
                metadata=hypothesis.metadata.copy()
            )
            
            # Remove oldest refinements
            target_length = int(len(new_hypothesis.refinement_history) * (1 - target_reduction))
            if len(new_hypothesis.refinement_history) > target_length:
                new_hypothesis.refinement_history = new_hypothesis.refinement_history[-target_length:]
            
            collapsed.append(new_hypothesis)
        
        return collapsed
    
    def _collapse_by_confidence(
        self,
        hypotheses: List[ProgramHypothesis],
        target_reduction: float
    ) -> List[ProgramHypothesis]:
        """Collapse by removing lowest confidence hypotheses."""
        # Sort by confidence and keep top portion
        sorted_hypotheses = sorted(hypotheses, key=lambda h: h.confidence, reverse=True)
        target_count = int(len(sorted_hypotheses) * (1 - target_reduction))
        return sorted_hypotheses[:max(target_count, 1)]
    
    def _collapse_by_cost(
        self,
        hypotheses: List[ProgramHypothesis],
        target_reduction: float
    ) -> List[ProgramHypothesis]:
        """Collapse by removing highest cost hypotheses."""
        # Sort by cost and keep lowest cost portion
        sorted_hypotheses = sorted(hypotheses, key=lambda h: h.program_cost)
        target_count = int(len(sorted_hypotheses) * (1 - target_reduction))
        return sorted_hypotheses[:max(target_count, 1)]
    
    def _collapse_adaptive(
        self,
        hypotheses: List[ProgramHypothesis], 
        target_reduction: float
    ) -> List[ProgramHypothesis]:
        """Adaptive collapse strategy combining multiple criteria."""
        if not hypotheses:
            return hypotheses
        
        # Score hypotheses for collapse priority (higher = more likely to collapse)
        scored_hypotheses = []
        
        for hypothesis in hypotheses:
            # Factors favoring collapse
            low_confidence_factor = 1.0 - hypothesis.confidence
            high_cost_factor = min(hypothesis.program_cost / 10.0, 1.0)
            trace_length_factor = min(len(hypothesis.refinement_history) / 20.0, 1.0)
            
            collapse_score = (low_confidence_factor * 0.4 + 
                            high_cost_factor * 0.3 + 
                            trace_length_factor * 0.3)
            
            scored_hypotheses.append((hypothesis, collapse_score))
        
        # Sort by collapse score (ascending - keep lowest scores)
        scored_hypotheses.sort(key=lambda x: x[1])
        
        # Keep target number of hypotheses
        target_count = int(len(scored_hypotheses) * (1 - target_reduction))
        target_count = max(target_count, self.config.min_hypotheses_after_collapse)
        
        kept_hypotheses = [h for h, score in scored_hypotheses[:target_count]]
        
        return kept_hypotheses
    
    def _estimate_expansion_cost(self, state: HypothesisState) -> float:
        """Estimate cost of expanding hypotheses in current state."""
        if not state.hypotheses:
            return 0.0
        
        # Base cost scales with beam size
        base_cost = len(state.hypotheses) * 0.5
        
        # Additional cost for complex hypotheses
        avg_complexity = sum(len(h.program_steps) for h in state.hypotheses) / len(state.hypotheses)
        complexity_cost = avg_complexity * 0.2
        
        # Memory pressure penalty
        memory_pressure = self.compute_memory_pressure(state)
        memory_cost = memory_pressure * 5.0
        
        return base_cost + complexity_cost + memory_cost
    
    def _expand_alternatives(
        self,
        hypothesis: ProgramHypothesis,
        target: str,
        context: Dict[str, Any]
    ) -> Optional[ProgramHypothesis]:
        """Expand hypothesis by exploring alternative operations."""
        try:
            # Extract step index from target (e.g., "step_2_alternatives" -> 2)
            step_idx = int(target.split('_')[1])
            
            if step_idx >= len(hypothesis.program_steps):
                return None
            
            step = hypothesis.program_steps[step_idx]
            
            # If step has alternatives, create expanded version
            if step.alternatives:
                # For now, just mark as expanded - full implementation would
                # integrate with program builder to generate actual alternatives
                hypothesis.metadata[f'expanded_{target}'] = True
                hypothesis.mdl_score += 0.1  # Small cost increase
                
                return hypothesis
            
            return None
            
        except (ValueError, IndexError) as e:
            logger.warning(f"Failed to expand alternatives for {target}: {e}")
            return None
    
    def _expand_completion(
        self,
        hypothesis: ProgramHypothesis,
        target: str, 
        context: Dict[str, Any]
    ) -> Optional[ProgramHypothesis]:
        """Expand hypothesis by completing incomplete operations."""
        try:
            # Extract step index
            step_idx = int(target.split('_')[1])
            
            if step_idx >= len(hypothesis.program_steps):
                return None
            
            step = hypothesis.program_steps[step_idx]
            
            # Check if step is marked as incomplete
            if (hasattr(step, 'metadata') and 
                step.metadata and 
                step.metadata.get('incomplete', False)):
                
                # Mark as completed
                step.metadata['incomplete'] = False
                step.metadata['completed_by_expansion'] = True
                hypothesis.metadata[f'expanded_{target}'] = True
                
                return hypothesis
            
            return None
            
        except (ValueError, IndexError) as e:
            logger.warning(f"Failed to expand completion for {target}: {e}")
            return None
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory management statistics."""
        current_pressure = (self.memory_history[-1].pressure_ratio 
                          if self.memory_history else 0.0)
        
        return {
            'collapse_count': self.collapse_count,
            'expand_count': self.expand_count,
            'current_memory_pressure': current_pressure,
            'memory_history_length': len(self.memory_history),
            'average_pressure': (sum(p.pressure_ratio for p in self.memory_history[-10:]) / 
                               len(self.memory_history[-10:]) if self.memory_history else 0.0)
        }