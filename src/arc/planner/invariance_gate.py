"""
Decision-Invariance Gate Implementation

Implements the Decision-Invariance Gate to prevent dominance violations
by ensuring decisions are invariant under expansion before commit.
Based on the existing simulator/decision_invariance_gate.py but adapted
for the ARC planner and hypothesis-based reasoning.

The gate ensures:
1. Top-K hypothesis rankings remain stable (no rank flips)
2. Expansion budget is managed with sensitivity-based prioritization
3. Safe fallback when invariance cannot be achieved
4. Integration with CRM operations and A* planner

Key Components:
- InvariantGate: Main orchestrator ensuring invariant decisions
- StabilityMetrics: Quantitative stability measurements
- GateDecision: Decision outcomes with detailed reasoning
- RankingStabilityChecker: Core stability analysis
"""

import logging
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable
from enum import Enum
import math

from .hypothesis_states import HypothesisState, ProgramHypothesis
from .crm_operations import CRMOperations

logger = logging.getLogger(__name__)


class GateResult(Enum):
    """Decision invariance gate results."""
    
    INVARIANT_ACHIEVED = "invariant_achieved"  # Rankings stable, can commit
    EXPANSION_REQUIRED = "expansion_required"  # Need more expansion for stability
    FALLBACK_TO_SAFE = "fallback_to_safe"     # Use safe baseline policy
    BUDGET_EXHAUSTED = "budget_exhausted"     # Cannot achieve invariance in budget
    ERROR = "error"                           # Error during gate processing


@dataclass
class StabilityMetrics:
    """Quantitative measures of ranking stability."""
    
    rank_stability_score: float    # 0-1, higher = more stable
    top_k_unchanged_ratio: float   # Ratio of top-K that haven't moved
    max_rank_displacement: int     # Maximum position change in top-K
    score_variance: float          # Variance in hypothesis scores
    confidence_spread: float       # Spread in confidence values
    spearman_correlation: float    # Rank correlation between iterations
    
    @property
    def is_stable(self, threshold: float = 0.8) -> bool:
        """Whether rankings are considered stable."""
        return (self.rank_stability_score >= threshold and 
                self.max_rank_displacement <= 1)
    
    @property
    def stability_confidence(self) -> float:
        """Overall confidence in stability assessment."""
        factors = [
            self.rank_stability_score,
            self.top_k_unchanged_ratio,
            1.0 - min(self.max_rank_displacement / 3.0, 1.0),
            max(0.0, 1.0 - self.score_variance),
            max(0.0, 1.0 - self.confidence_spread),
            (self.spearman_correlation + 1.0) / 2.0  # Normalize to 0-1
        ]
        return np.mean(factors)


@dataclass
class ExpansionTarget:
    """Represents a target for hypothesis expansion."""
    
    hypothesis_index: int
    refinement_target: str
    priority_score: float
    estimated_impact: float
    expansion_cost: float
    
    @property
    def roi_score(self) -> float:
        """Return on investment score for this expansion."""
        if self.expansion_cost <= 0:
            return float('inf')
        return self.estimated_impact / self.expansion_cost


@dataclass
class GateDecision:
    """Final decision from the invariance gate."""
    
    result: GateResult
    stability_metrics: StabilityMetrics
    recommended_action: Optional[str]
    expansion_targets: List[ExpansionTarget]
    budget_used: int
    budget_remaining: int
    timing_ms: float
    confidence: float
    reasoning: str
    fallback_reason: Optional[str] = None
    
    @property
    def passed(self) -> bool:
        """Whether the gate passed (invariance achieved)."""
        return self.result == GateResult.INVARIANT_ACHIEVED


@dataclass
class GateConfig:
    """Configuration for the Decision-Invariance Gate."""
    
    # Stability thresholds
    stability_threshold: float = 0.8
    top_k_for_stability: int = 3
    max_rank_displacement: int = 1
    score_variance_threshold: float = 0.1
    
    # Expansion parameters
    max_expansion_budget: int = 10
    min_expansion_impact: float = 0.05
    expansion_batch_size: int = 2
    
    # Timing limits
    max_gate_time_ms: float = 1000.0
    
    # Fallback parameters
    enable_safe_fallback: bool = True
    fallback_confidence_threshold: float = 0.6


class RankingStabilityChecker:
    """
    Analyzes ranking stability among hypothesis candidates.
    
    Detects rank flips and computes quantitative stability metrics
    for the Decision-Invariance Gate.
    """
    
    def __init__(self, epsilon: float = 1e-6):
        """
        Initialize stability checker.
        
        Args:
            epsilon: Numerical epsilon for tie-breaking
        """
        self.epsilon = epsilon
        self.history: List[Tuple[List[ProgramHypothesis], float]] = []
    
    def compute_stability(
        self,
        current_hypotheses: List[ProgramHypothesis],
        previous_hypotheses: Optional[List[ProgramHypothesis]] = None,
        top_k: int = 3
    ) -> StabilityMetrics:
        """
        Compute comprehensive stability metrics.
        
        Args:
            current_hypotheses: Current beam of hypotheses
            previous_hypotheses: Previous beam for comparison (optional)
            top_k: Number of top hypotheses to analyze
            
        Returns:
            Detailed stability metrics
        """
        if not current_hypotheses:
            return self._empty_stability_metrics()
        
        # Record in history
        timestamp = time.time()
        self.history.append((current_hypotheses.copy(), timestamp))
        if len(self.history) > 10:  # Keep limited history
            self.history = self.history[-10:]
        
        # Use previous hypotheses from history if not provided
        if previous_hypotheses is None and len(self.history) >= 2:
            previous_hypotheses = self.history[-2][0]
        
        if previous_hypotheses is None:
            # No previous state - assume fully stable
            return StabilityMetrics(
                rank_stability_score=1.0,
                top_k_unchanged_ratio=1.0,
                max_rank_displacement=0,
                score_variance=self._compute_score_variance(current_hypotheses),
                confidence_spread=self._compute_confidence_spread(current_hypotheses),
                spearman_correlation=1.0
            )
        
        # Compute stability metrics
        rank_stability = self._compute_rank_stability(
            current_hypotheses, previous_hypotheses, top_k
        )
        
        unchanged_ratio = self._compute_unchanged_ratio(
            current_hypotheses, previous_hypotheses, top_k
        )
        
        max_displacement = self._compute_max_displacement(
            current_hypotheses, previous_hypotheses, top_k
        )
        
        score_variance = self._compute_score_variance(current_hypotheses)
        confidence_spread = self._compute_confidence_spread(current_hypotheses)
        
        correlation = self._compute_rank_correlation(
            current_hypotheses, previous_hypotheses, top_k
        )
        
        return StabilityMetrics(
            rank_stability_score=rank_stability,
            top_k_unchanged_ratio=unchanged_ratio,
            max_rank_displacement=max_displacement,
            score_variance=score_variance,
            confidence_spread=confidence_spread,
            spearman_correlation=correlation
        )
    
    def _empty_stability_metrics(self) -> StabilityMetrics:
        """Return default stability metrics for empty state."""
        return StabilityMetrics(
            rank_stability_score=0.0,
            top_k_unchanged_ratio=0.0,
            max_rank_displacement=0,
            score_variance=0.0,
            confidence_spread=0.0,
            spearman_correlation=0.0
        )
    
    def _compute_rank_stability(
        self,
        current: List[ProgramHypothesis],
        previous: List[ProgramHypothesis],
        top_k: int
    ) -> float:
        """Compute overall rank stability score."""
        if not current or not previous:
            return 0.0
        
        # Get top-K from each
        current_top = sorted(current, key=lambda h: h.combined_score, reverse=True)[:top_k]
        previous_top = sorted(previous, key=lambda h: h.combined_score, reverse=True)[:top_k]
        
        if not current_top or not previous_top:
            return 0.0
        
        # Count stable positions
        stable_positions = 0
        total_positions = min(len(current_top), len(previous_top))
        
        for i in range(total_positions):
            current_hyp = current_top[i]
            
            # Find this hypothesis in previous ranking
            for j, prev_hyp in enumerate(previous_top):
                if self._hypotheses_equivalent(current_hyp, prev_hyp):
                    if i == j:  # Same position
                        stable_positions += 1
                    break
        
        return stable_positions / max(total_positions, 1)
    
    def _compute_unchanged_ratio(
        self,
        current: List[ProgramHypothesis], 
        previous: List[ProgramHypothesis],
        top_k: int
    ) -> float:
        """Compute ratio of top-K hypotheses that haven't changed."""
        current_top = sorted(current, key=lambda h: h.combined_score, reverse=True)[:top_k]
        previous_top = sorted(previous, key=lambda h: h.combined_score, reverse=True)[:top_k]
        
        if not current_top:
            return 0.0
        
        unchanged_count = 0
        for current_hyp in current_top:
            for previous_hyp in previous_top:
                if self._hypotheses_equivalent(current_hyp, previous_hyp):
                    unchanged_count += 1
                    break
        
        return unchanged_count / len(current_top)
    
    def _compute_max_displacement(
        self,
        current: List[ProgramHypothesis],
        previous: List[ProgramHypothesis], 
        top_k: int
    ) -> int:
        """Compute maximum rank displacement in top-K."""
        current_top = sorted(current, key=lambda h: h.combined_score, reverse=True)[:top_k]
        previous_top = sorted(previous, key=lambda h: h.combined_score, reverse=True)[:top_k]
        
        max_displacement = 0
        
        for i, current_hyp in enumerate(current_top):
            for j, prev_hyp in enumerate(previous_top):
                if self._hypotheses_equivalent(current_hyp, prev_hyp):
                    displacement = abs(i - j)
                    max_displacement = max(max_displacement, displacement)
                    break
        
        return max_displacement
    
    def _compute_score_variance(self, hypotheses: List[ProgramHypothesis]) -> float:
        """Compute variance in hypothesis scores."""
        if len(hypotheses) < 2:
            return 0.0
        
        scores = [h.combined_score for h in hypotheses]
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        return variance
    
    def _compute_confidence_spread(self, hypotheses: List[ProgramHypothesis]) -> float:
        """Compute spread in confidence values."""
        if not hypotheses:
            return 0.0
        
        confidences = [h.confidence for h in hypotheses]
        return max(confidences) - min(confidences)
    
    def _compute_rank_correlation(
        self,
        current: List[ProgramHypothesis],
        previous: List[ProgramHypothesis],
        top_k: int
    ) -> float:
        """Compute Spearman rank correlation between current and previous."""
        try:
            from scipy.stats import spearmanr
        except ImportError:
            logger.warning("scipy not available, using approximate correlation")
            return self._approximate_rank_correlation(current, previous, top_k)
        
        # Get common hypotheses and their ranks
        current_ranks = {}
        previous_ranks = {}
        
        current_top = sorted(current, key=lambda h: h.combined_score, reverse=True)[:top_k]
        previous_top = sorted(previous, key=lambda h: h.combined_score, reverse=True)[:top_k]
        
        for i, hyp in enumerate(current_top):
            current_ranks[self._hypothesis_signature(hyp)] = i
        
        for i, hyp in enumerate(previous_top):
            previous_ranks[self._hypothesis_signature(hyp)] = i
        
        # Find common hypotheses
        common_sigs = set(current_ranks.keys()) & set(previous_ranks.keys())
        
        if len(common_sigs) < 2:
            return 0.0
        
        current_common_ranks = [current_ranks[sig] for sig in common_sigs]
        previous_common_ranks = [previous_ranks[sig] for sig in common_sigs]
        
        correlation, _ = spearmanr(current_common_ranks, previous_common_ranks)
        return correlation if not np.isnan(correlation) else 0.0
    
    def _approximate_rank_correlation(
        self,
        current: List[ProgramHypothesis],
        previous: List[ProgramHypothesis],
        top_k: int
    ) -> float:
        """Approximate rank correlation without scipy."""
        current_top = sorted(current, key=lambda h: h.combined_score, reverse=True)[:top_k]
        previous_top = sorted(previous, key=lambda h: h.combined_score, reverse=True)[:top_k]
        
        # Simple correlation approximation
        rank_diffs = []
        
        for i, current_hyp in enumerate(current_top):
            for j, prev_hyp in enumerate(previous_top):
                if self._hypotheses_equivalent(current_hyp, prev_hyp):
                    rank_diffs.append(abs(i - j))
                    break
        
        if not rank_diffs:
            return 0.0
        
        # Convert to correlation-like score
        avg_diff = sum(rank_diffs) / len(rank_diffs)
        max_diff = top_k - 1
        normalized_diff = avg_diff / max(max_diff, 1)
        
        return max(0.0, 1.0 - normalized_diff)
    
    def _hypotheses_equivalent(self, h1: ProgramHypothesis, h2: ProgramHypothesis) -> bool:
        """Check if two hypotheses are equivalent."""
        return self._hypothesis_signature(h1) == self._hypothesis_signature(h2)
    
    def _hypothesis_signature(self, hypothesis: ProgramHypothesis) -> str:
        """Generate signature for hypothesis comparison."""
        steps_sig = "_".join(
            f"{step.operation}_{step.input_type}_{step.output_type}" 
            for step in hypothesis.program_steps
        )
        return f"{steps_sig}_{hypothesis.mdl_score:.6f}"


class InvariantGate:
    """
    Decision-Invariance Gate for ensuring stable decisions before commitment.
    
    Prevents dominance violations by expanding hypotheses until top-K rankings
    stabilize or budget is exhausted. Integrates with CRM operations and
    provides safe fallback when invariance cannot be achieved.
    """
    
    def __init__(self, config: GateConfig):
        """
        Initialize the invariance gate.
        
        Args:
            config: Gate configuration parameters
        """
        self.config = config
        self.stability_checker = RankingStabilityChecker()
        self.gate_count = 0
        self.pass_count = 0
    
    def check_invariance(
        self,
        hypotheses: List[ProgramHypothesis],
        budget_remaining: int,
        crm_operations: Optional[CRMOperations] = None,
        expansion_function: Optional[Callable] = None
    ) -> GateDecision:
        """
        Check decision invariance and determine if commit is safe.
        
        Args:
            hypotheses: Current beam of hypotheses
            budget_remaining: Remaining expansion budget
            crm_operations: CRM operations handler (optional)
            expansion_function: Function to perform expansions (optional)
            
        Returns:
            Gate decision with recommended action
        """
        start_time = time.time()
        self.gate_count += 1
        
        logger.debug(f"Checking invariance for {len(hypotheses)} hypotheses "
                    f"with budget {budget_remaining}")
        
        try:
            # Compute initial stability
            initial_stability = self.stability_checker.compute_stability(
                hypotheses, top_k=self.config.top_k_for_stability
            )
            
            # Check if already stable
            if self._is_sufficiently_stable(initial_stability):
                self.pass_count += 1
                
                decision = GateDecision(
                    result=GateResult.INVARIANT_ACHIEVED,
                    stability_metrics=initial_stability,
                    recommended_action="commit",
                    expansion_targets=[],
                    budget_used=0,
                    budget_remaining=budget_remaining,
                    timing_ms=(time.time() - start_time) * 1000,
                    confidence=initial_stability.stability_confidence,
                    reasoning="Top-K rankings already stable, safe to commit"
                )
                
                logger.debug(f"Gate passed immediately (stability: {initial_stability.rank_stability_score:.3f})")
                return decision
            
            # Need expansion - identify targets
            expansion_targets = self._identify_expansion_targets(
                hypotheses, initial_stability, budget_remaining
            )
            
            if not expansion_targets or budget_remaining <= 0:
                # Cannot expand - decide on fallback
                if self.config.enable_safe_fallback:
                    return self._create_fallback_decision(
                        initial_stability, 
                        "No expansion budget available",
                        start_time
                    )
                else:
                    return self._create_budget_exhausted_decision(
                        initial_stability,
                        start_time
                    )
            
            # Recommend expansion
            decision = GateDecision(
                result=GateResult.EXPANSION_REQUIRED,
                stability_metrics=initial_stability,
                recommended_action="expand", 
                expansion_targets=expansion_targets,
                budget_used=0,
                budget_remaining=budget_remaining,
                timing_ms=(time.time() - start_time) * 1000,
                confidence=initial_stability.stability_confidence,
                reasoning=f"Instability detected (score: {initial_stability.rank_stability_score:.3f}), " +
                         f"expansion recommended for {len(expansion_targets)} targets"
            )
            
            logger.debug(f"Gate requires expansion ({len(expansion_targets)} targets)")
            return decision
            
        except Exception as e:
            logger.error(f"Invariance gate error: {e}")
            return GateDecision(
                result=GateResult.ERROR,
                stability_metrics=self.stability_checker._empty_stability_metrics(),
                recommended_action="fallback",
                expansion_targets=[],
                budget_used=0,
                budget_remaining=budget_remaining,
                timing_ms=(time.time() - start_time) * 1000,
                confidence=0.0,
                reasoning=f"Gate error: {e}"
            )
    
    def _is_sufficiently_stable(self, stability: StabilityMetrics) -> bool:
        """Check if stability metrics meet requirements."""
        return (stability.rank_stability_score >= self.config.stability_threshold and
                stability.max_rank_displacement <= self.config.max_rank_displacement and
                stability.score_variance <= self.config.score_variance_threshold)
    
    def _identify_expansion_targets(
        self,
        hypotheses: List[ProgramHypothesis],
        stability: StabilityMetrics,
        budget: int
    ) -> List[ExpansionTarget]:
        """Identify hypotheses and refinements to target for expansion."""
        targets = []
        
        # Focus on top-K hypotheses since they affect decisions most
        top_k = sorted(hypotheses, key=lambda h: h.combined_score, reverse=True)
        top_k = top_k[:self.config.top_k_for_stability]
        
        for i, hypothesis in enumerate(top_k):
            # Look for expansion opportunities in this hypothesis
            for j, step in enumerate(hypothesis.program_steps):
                # Target alternatives if available
                if step.alternatives:
                    priority = self._compute_expansion_priority(hypothesis, i, stability)
                    impact = self._estimate_expansion_impact(hypothesis, j, "alternatives")
                    cost = 1.0  # Base expansion cost
                    
                    target = ExpansionTarget(
                        hypothesis_index=i,
                        refinement_target=f"step_{j}_alternatives",
                        priority_score=priority,
                        estimated_impact=impact,
                        expansion_cost=cost
                    )
                    targets.append(target)
                
                # Target incomplete operations
                if (hasattr(step, 'metadata') and 
                    step.metadata and 
                    step.metadata.get('incomplete', False)):
                    
                    priority = self._compute_expansion_priority(hypothesis, i, stability)
                    impact = self._estimate_expansion_impact(hypothesis, j, "completion")
                    cost = 0.5  # Completion typically cheaper
                    
                    target = ExpansionTarget(
                        hypothesis_index=i,
                        refinement_target=f"step_{j}_completion",
                        priority_score=priority,
                        estimated_impact=impact,
                        expansion_cost=cost
                    )
                    targets.append(target)
        
        # Sort by ROI and take top targets within budget
        targets.sort(key=lambda t: t.roi_score, reverse=True)
        
        # Select targets within budget
        selected_targets = []
        remaining_budget = budget
        
        for target in targets:
            if remaining_budget >= target.expansion_cost:
                if target.estimated_impact >= self.config.min_expansion_impact:
                    selected_targets.append(target)
                    remaining_budget -= target.expansion_cost
                    
                    if len(selected_targets) >= self.config.expansion_batch_size:
                        break
        
        return selected_targets
    
    def _compute_expansion_priority(
        self,
        hypothesis: ProgramHypothesis,
        rank: int,
        stability: StabilityMetrics
    ) -> float:
        """Compute priority score for expanding this hypothesis."""
        # Higher priority for top-ranked hypotheses
        rank_factor = 1.0 / max(rank + 1, 1)
        
        # Higher priority for hypotheses with low confidence
        confidence_factor = 1.0 - hypothesis.confidence
        
        # Higher priority when overall stability is low
        instability_factor = 1.0 - stability.rank_stability_score
        
        priority = rank_factor * 0.5 + confidence_factor * 0.3 + instability_factor * 0.2
        return priority
    
    def _estimate_expansion_impact(
        self,
        hypothesis: ProgramHypothesis,
        step_index: int,
        expansion_type: str
    ) -> float:
        """Estimate potential impact of expanding this hypothesis."""
        # Base impact depends on expansion type
        base_impact = 0.3 if expansion_type == "alternatives" else 0.2
        
        # Impact scales with hypothesis quality (better hypotheses = higher impact)
        quality_factor = hypothesis.combined_score
        
        # Impact scales with step importance (earlier steps typically more important)
        step_factor = 1.0 - (step_index / max(len(hypothesis.program_steps), 1))
        
        return base_impact * quality_factor * step_factor
    
    def _create_fallback_decision(
        self,
        stability: StabilityMetrics,
        reason: str,
        start_time: float
    ) -> GateDecision:
        """Create decision for safe fallback."""
        return GateDecision(
            result=GateResult.FALLBACK_TO_SAFE,
            stability_metrics=stability,
            recommended_action="fallback_to_safe",
            expansion_targets=[],
            budget_used=0,
            budget_remaining=0,
            timing_ms=(time.time() - start_time) * 1000,
            confidence=max(stability.stability_confidence, self.config.fallback_confidence_threshold),
            reasoning="Falling back to safe baseline policy",
            fallback_reason=reason
        )
    
    def _create_budget_exhausted_decision(
        self,
        stability: StabilityMetrics,
        start_time: float
    ) -> GateDecision:
        """Create decision for budget exhaustion."""
        return GateDecision(
            result=GateResult.BUDGET_EXHAUSTED,
            stability_metrics=stability,
            recommended_action="commit_best_available",
            expansion_targets=[],
            budget_used=0,
            budget_remaining=0,
            timing_ms=(time.time() - start_time) * 1000,
            confidence=stability.stability_confidence,
            reasoning="Expansion budget exhausted, committing to best available hypothesis"
        )
    
    def get_gate_stats(self) -> Dict[str, Any]:
        """Get gate performance statistics."""
        pass_rate = self.pass_count / max(self.gate_count, 1)
        
        return {
            'total_gate_checks': self.gate_count,
            'gates_passed': self.pass_count,
            'pass_rate': pass_rate,
            'avg_stability_checks': len(self.stability_checker.history)
        }