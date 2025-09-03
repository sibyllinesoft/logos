"""
Decision Invariance Gate - P1 Fix for Dominance Violations

Implements TODO.md step 2: Decision Invariance Gate to prevent dominance violations 
by ensuring decisions are invariant under expansion before commit.

The gate ensures that:
1. Action rankings remain stable (no rank flips) among top-K actions
2. Expansion budget is managed efficiently with sensitivity-based prioritization  
3. Safe fallback to baseline A0 policy when invariance cannot be achieved
4. Conservative ramp settings for initial deployment safety

Key Components:
- RankStabilityChecker: Detects rank flips in top-K action candidates
- SensitivityProxy: Prioritizes refs for expansion based on Q-value impact
- DecisionInvarianceGate: Main orchestrator ensuring invariant decisions
- Conservative ramp: expand_cap=2, topK=3, stricter delta threshold
"""

import logging
import time
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable
from enum import Enum

logger = logging.getLogger(__name__)


class GateResult(Enum):
    """Decision invariance gate results"""
    INVARIANT_ACHIEVED = "invariant_achieved"     # Rank stable, can commit
    FALLBACK_TO_BASELINE = "fallback_to_baseline" # Budget exhausted, use A0
    EPISTEMIC_ACTION = "epistemic_action"         # Request safe expansion
    BUDGET_EXHAUSTED = "budget_exhausted"         # Cannot achieve invariance


@dataclass
class ActionCandidate:
    """Represents an action candidate with scoring metadata"""
    action: Dict[str, Any]
    q_score: float
    original_rank: int
    current_rank: int
    touched_refs: Set[str] = field(default_factory=set)
    
    def __post_init__(self):
        self.touched_refs = set(self.touched_refs) if self.touched_refs else set()


@dataclass 
class ExpansionMetadata:
    """Metadata about a single ref expansion"""
    ref_id: str
    sensitivity_score: float
    expansion_cost: int
    q_delta_estimate: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class GateDecision:
    """Final decision from the invariance gate"""
    result: GateResult
    chosen_action: Optional[Dict[str, Any]]
    expansions_performed: List[ExpansionMetadata]
    total_expansions: int
    rank_stable: bool
    budget_used: int
    fallback_reason: Optional[str] = None
    timing_ms: float = 0.0


class RankStabilityChecker:
    """
    Checks for rank stability among top-K action candidates.
    
    Implements the rank_stable() predicate with tie-break rules and 
    ε-insensitivity for robust decision invariance checking.
    """
    
    def __init__(self, epsilon: float = 1e-6, tie_break_threshold: float = 1e-4):
        self.epsilon = epsilon
        self.tie_break_threshold = tie_break_threshold
        
    def is_rank_stable(self, 
                      candidates: List[ActionCandidate], 
                      top_k: int = 3) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if top-K rankings are stable.
        
        Args:
            candidates: List of action candidates with scores
            top_k: Number of top candidates to check for stability
            
        Returns:
            (is_stable, metadata) - stability status and diagnostic info
        """
        if len(candidates) < top_k:
            return True, {"reason": "insufficient_candidates", "count": len(candidates)}
            
        # Sort by current Q scores (descending)
        sorted_candidates = sorted(candidates, key=lambda c: c.q_score, reverse=True)
        top_candidates = sorted_candidates[:top_k]
        
        # Check for rank flips in top-K
        rank_flips = []
        for i, candidate in enumerate(top_candidates):
            expected_rank = i  # Expected rank based on current scoring
            if abs(candidate.original_rank - expected_rank) > self.epsilon:
                rank_flips.append({
                    "action": candidate.action,
                    "original_rank": candidate.original_rank,
                    "current_rank": expected_rank,
                    "q_score": candidate.q_score
                })
        
        # Check for ties that could cause instability
        tie_groups = self._identify_ties(top_candidates)
        
        is_stable = len(rank_flips) == 0 and len(tie_groups) <= 1
        
        metadata = {
            "rank_flips": rank_flips,
            "tie_groups": tie_groups,
            "top_k_scores": [c.q_score for c in top_candidates],
            "score_variance": np.var([c.q_score for c in top_candidates]),
            "stability_margin": self._calculate_stability_margin(top_candidates)
        }
        
        return is_stable, metadata
    
    def _identify_ties(self, candidates: List[ActionCandidate]) -> List[List[int]]:
        """Identify groups of candidates with tied scores"""
        tie_groups = []
        
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                score_diff = abs(candidates[i].q_score - candidates[j].q_score)
                if score_diff < self.tie_break_threshold:
                    # Found a tie - add to appropriate group
                    added_to_group = False
                    for group in tie_groups:
                        if i in group or j in group:
                            group.extend([i, j])
                            added_to_group = True
                            break
                    
                    if not added_to_group:
                        tie_groups.append([i, j])
        
        # Remove duplicates within groups
        for group in tie_groups:
            group[:] = list(set(group))
            
        return tie_groups
    
    def _calculate_stability_margin(self, candidates: List[ActionCandidate]) -> float:
        """Calculate margin between top candidates (larger = more stable)"""
        if len(candidates) < 2:
            return float('inf')
            
        scores = [c.q_score for c in candidates]
        return min(scores[i] - scores[i + 1] for i in range(len(scores) - 1))


class SensitivityProxy:
    """
    Estimates sensitivity of refs to prioritize expansion order.
    
    Uses cached single-ref expansion deltas or gradient surrogate to rank
    refs by their expected impact on Q-values for efficient expansion.
    """
    
    def __init__(self, 
                 cache_ttl: float = 300.0,  # 5 minute cache TTL
                 gradient_fallback: bool = True):
        self.cache_ttl = cache_ttl
        self.gradient_fallback = gradient_fallback
        self.expansion_cache: Dict[str, Tuple[float, float]] = {}  # ref_id -> (delta, timestamp)
        
    def rank_refs_by_sensitivity(self,
                                ref_ids: Set[str],
                                belief_snapshot: Dict[str, Any],
                                q_scorer: Callable,
                                candidates: List[ActionCandidate]) -> List[Tuple[str, float]]:
        """
        Rank refs by sensitivity proxy for optimal expansion order.
        
        Args:
            ref_ids: Set of reference IDs that could be expanded
            belief_snapshot: Current belief state snapshot
            q_scorer: Function to compute Q-values for candidates
            candidates: Current action candidates
            
        Returns:
            List of (ref_id, sensitivity_score) sorted by sensitivity descending
        """
        sensitivity_scores = []
        current_time = time.time()
        
        for ref_id in ref_ids:
            # Check cache first
            if ref_id in self.expansion_cache:
                cached_delta, timestamp = self.expansion_cache[ref_id]
                if current_time - timestamp < self.cache_ttl:
                    sensitivity_scores.append((ref_id, cached_delta))
                    continue
            
            # Calculate sensitivity proxy
            sensitivity = self._calculate_sensitivity(
                ref_id, belief_snapshot, q_scorer, candidates
            )
            
            # Cache the result
            self.expansion_cache[ref_id] = (sensitivity, current_time)
            sensitivity_scores.append((ref_id, sensitivity))
        
        # Sort by sensitivity descending (highest impact first)
        sensitivity_scores.sort(key=lambda x: x[1], reverse=True)
        
        logger.debug(f"Ranked {len(ref_ids)} refs by sensitivity: "
                    f"top ref {sensitivity_scores[0] if sensitivity_scores else 'none'}")
        
        return sensitivity_scores
    
    def _calculate_sensitivity(self,
                              ref_id: str,
                              belief_snapshot: Dict[str, Any],
                              q_scorer: Callable,
                              candidates: List[ActionCandidate]) -> float:
        """
        Calculate sensitivity proxy for a single ref.
        
        Uses VOI estimation or cached single-ref expansion delta.
        """
        try:
            # Method 1: Try cached single-ref expansion delta
            expanded_belief = self._simulate_single_ref_expansion(belief_snapshot, ref_id)
            
            # Score candidates under expanded belief
            baseline_scores = [c.q_score for c in candidates]
            expanded_scores = [q_scorer(c.action, expanded_belief) for c in candidates]
            
            # Calculate absolute change in Q-values
            total_delta = sum(abs(exp - base) for exp, base in zip(expanded_scores, baseline_scores))
            
            logger.debug(f"Ref {ref_id} sensitivity: {total_delta:.6f}")
            return total_delta
            
        except Exception as e:
            logger.warning(f"Sensitivity calculation failed for ref {ref_id}: {e}")
            
            # Method 2: Fallback to gradient surrogate
            if self.gradient_fallback:
                return self._gradient_surrogate(ref_id, belief_snapshot)
            else:
                return 0.0
    
    def _simulate_single_ref_expansion(self, 
                                     belief_snapshot: Dict[str, Any], 
                                     ref_id: str) -> Dict[str, Any]:
        """Simulate expansion of a single reference"""
        expanded_belief = belief_snapshot.copy()
        
        # Simple expansion simulation - in practice this would interface
        # with the actual belief expansion system
        if ref_id in expanded_belief:
            ref_data = expanded_belief[ref_id]
            if isinstance(ref_data, dict) and 'confidence' in ref_data:
                # Increase confidence through expansion
                expanded_belief[ref_id] = {
                    **ref_data,
                    'confidence': min(1.0, ref_data.get('confidence', 0.5) * 1.2),
                    'expanded': True
                }
        
        return expanded_belief
    
    def _gradient_surrogate(self, ref_id: str, belief_snapshot: Dict[str, Any]) -> float:
        """Fallback gradient-based sensitivity estimate"""
        # Simple heuristic based on ref uncertainty
        if ref_id not in belief_snapshot:
            return 0.0
            
        ref_data = belief_snapshot[ref_id]
        if isinstance(ref_data, dict):
            confidence = ref_data.get('confidence', 0.5)
            uncertainty = 1.0 - confidence
            return uncertainty  # Higher uncertainty = higher potential sensitivity
        
        return 0.1  # Default low sensitivity


class DecisionInvarianceGate:
    """
    Main Decision Invariance Gate implementation.
    
    Orchestrates the complete decision invariance checking process:
    1. Snapshot belief state and score initial candidates
    2. Check rank stability among top-K actions
    3. If unstable, iteratively expand highest-sensitivity refs
    4. Fallback to baseline A0 or epistemic action if invariance not achieved
    """
    
    def __init__(self,
                 expand_cap: int = 2,
                 top_k: int = 3, 
                 delta_threshold: float = 1e-4,  # Stricter for conservative ramp
                 enable_conservative_mode: bool = True):
        self.expand_cap = expand_cap
        self.top_k = top_k
        self.delta_threshold = delta_threshold
        self.enable_conservative_mode = enable_conservative_mode
        
        # Components
        self.rank_checker = RankStabilityChecker(epsilon=delta_threshold)
        self.sensitivity_proxy = SensitivityProxy()
        
        # Statistics
        self.total_decisions = 0
        self.fallback_count = 0
        self.expansion_stats = {"total": 0, "avg_per_decision": 0.0}
        
        logger.info(f"DecisionInvarianceGate initialized: expand_cap={expand_cap}, "
                   f"top_k={top_k}, delta_threshold={delta_threshold}")
    
    def process_decision(self,
                        candidate_actions: List[Dict[str, Any]],
                        belief_snapshot: Dict[str, Any],
                        q_scorer: Callable,
                        ref_extractor: Callable[[List[Dict[str, Any]]], Set[str]],
                        ref_expander: Callable[[str, Dict[str, Any]], Dict[str, Any]],
                        baseline_fallback: Optional[Callable] = None) -> GateDecision:
        """
        Process a decision through the invariance gate.
        
        Args:
            candidate_actions: List of candidate actions to choose from
            belief_snapshot: Current belief state snapshot
            q_scorer: Function to score actions given belief state
            ref_extractor: Function to extract touched refs from actions
            ref_expander: Function to expand a specific ref in belief state
            baseline_fallback: Optional function to get baseline A0 action
            
        Returns:
            GateDecision with chosen action and metadata
        """
        start_time = time.time()
        self.total_decisions += 1
        
        logger.debug(f"Processing decision {self.total_decisions} with "
                    f"{len(candidate_actions)} candidates")
        
        # Step 1: Initial scoring and candidate setup
        candidates = []
        touched_refs = ref_extractor(candidate_actions)
        
        for i, action in enumerate(candidate_actions):
            q_score = q_scorer(action, belief_snapshot)
            candidates.append(ActionCandidate(
                action=action,
                q_score=q_score,
                original_rank=i,
                current_rank=i,
                touched_refs=touched_refs
            ))
        
        # Step 2: Check initial rank stability
        is_stable, stability_metadata = self.rank_checker.is_rank_stable(candidates, self.top_k)
        
        expansions_performed = []
        budget_used = 0
        current_belief = belief_snapshot.copy()
        
        # Step 3: Iterative expansion until stable or budget exhausted
        while not is_stable and budget_used < self.expand_cap:
            # Get sensitivity-ranked refs
            sensitivity_ranking = self.sensitivity_proxy.rank_refs_by_sensitivity(
                touched_refs, current_belief, q_scorer, candidates
            )
            
            if not sensitivity_ranking:
                logger.warning("No refs available for expansion")
                break
                
            # Expand highest-sensitivity ref
            highest_sensitivity_ref, sensitivity_score = sensitivity_ranking[0]
            
            logger.debug(f"Expanding ref {highest_sensitivity_ref} "
                        f"(sensitivity: {sensitivity_score:.6f})")
            
            try:
                # Perform expansion
                expanded_belief = ref_expander(highest_sensitivity_ref, current_belief)
                current_belief = expanded_belief
                budget_used += 1
                
                # Record expansion metadata
                expansion_metadata = ExpansionMetadata(
                    ref_id=highest_sensitivity_ref,
                    sensitivity_score=sensitivity_score,
                    expansion_cost=1,  # Simplified cost model
                    q_delta_estimate=sensitivity_score
                )
                expansions_performed.append(expansion_metadata)
                
                # Re-score candidates with expanded belief
                for candidate in candidates:
                    candidate.q_score = q_scorer(candidate.action, current_belief)
                
                # Re-sort to update current ranks
                candidates.sort(key=lambda c: c.q_score, reverse=True)
                for i, candidate in enumerate(candidates):
                    candidate.current_rank = i
                
                # Check stability again
                is_stable, stability_metadata = self.rank_checker.is_rank_stable(candidates, self.top_k)
                
                if is_stable:
                    logger.debug(f"Rank stability achieved after {budget_used} expansions")
                    break
                    
            except Exception as e:
                logger.error(f"Expansion failed for ref {highest_sensitivity_ref}: {e}")
                break
        
        # Step 4: Make final decision
        timing_ms = (time.time() - start_time) * 1000
        
        if is_stable:
            # Success - return top-ranked action
            best_candidate = max(candidates, key=lambda c: c.q_score)
            result = GateDecision(
                result=GateResult.INVARIANT_ACHIEVED,
                chosen_action=best_candidate.action,
                expansions_performed=expansions_performed,
                total_expansions=budget_used,
                rank_stable=True,
                budget_used=budget_used,
                timing_ms=timing_ms
            )
            
        else:
            # Fallback required
            self.fallback_count += 1
            result = self._handle_fallback(
                candidates, baseline_fallback, expansions_performed, 
                budget_used, timing_ms, stability_metadata
            )
        
        # Update statistics
        self.expansion_stats["total"] += budget_used
        self.expansion_stats["avg_per_decision"] = (
            self.expansion_stats["total"] / self.total_decisions
        )
        
        logger.info(f"Decision {self.total_decisions} completed: {result.result.value} "
                   f"({budget_used} expansions, {timing_ms:.1f}ms)")
        
        return result
    
    def _handle_fallback(self,
                        candidates: List[ActionCandidate],
                        baseline_fallback: Optional[Callable],
                        expansions_performed: List[ExpansionMetadata],
                        budget_used: int,
                        timing_ms: float,
                        stability_metadata: Dict[str, Any]) -> GateDecision:
        """Handle fallback when rank stability cannot be achieved"""
        
        fallback_reason = f"Rank instability after {budget_used} expansions"
        
        if stability_metadata.get("rank_flips"):
            fallback_reason += f" (rank_flips: {len(stability_metadata['rank_flips'])})"
        
        # Try baseline fallback first
        if baseline_fallback:
            try:
                baseline_action = baseline_fallback()
                logger.info(f"Falling back to baseline A0 action: {fallback_reason}")
                
                return GateDecision(
                    result=GateResult.FALLBACK_TO_BASELINE,
                    chosen_action=baseline_action,
                    expansions_performed=expansions_performed,
                    total_expansions=budget_used,
                    rank_stable=False,
                    budget_used=budget_used,
                    fallback_reason=fallback_reason,
                    timing_ms=timing_ms
                )
                
            except Exception as e:
                logger.error(f"Baseline fallback failed: {e}")
        
        # If baseline fallback unavailable, request epistemic action
        if self.enable_conservative_mode:
            logger.warning(f"Requesting epistemic action: {fallback_reason}")
            
            return GateDecision(
                result=GateResult.EPISTEMIC_ACTION,
                chosen_action=None,  # Requires external epistemic action
                expansions_performed=expansions_performed,
                total_expansions=budget_used,
                rank_stable=False,
                budget_used=budget_used,
                fallback_reason=fallback_reason,
                timing_ms=timing_ms
            )
        
        # Last resort: use best current candidate
        best_candidate = max(candidates, key=lambda c: c.q_score)
        logger.error(f"Budget exhausted, using best candidate: {fallback_reason}")
        
        return GateDecision(
            result=GateResult.BUDGET_EXHAUSTED,
            chosen_action=best_candidate.action,
            expansions_performed=expansions_performed,
            total_expansions=budget_used,
            rank_stable=False,
            budget_used=budget_used,
            fallback_reason=fallback_reason,
            timing_ms=timing_ms
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get gate performance statistics"""
        return {
            "total_decisions": self.total_decisions,
            "fallback_rate": self.fallback_count / max(1, self.total_decisions),
            "expansion_stats": self.expansion_stats,
            "config": {
                "expand_cap": self.expand_cap,
                "top_k": self.top_k,
                "delta_threshold": self.delta_threshold,
                "conservative_mode": self.enable_conservative_mode
            }
        }
    
    def reset_statistics(self):
        """Reset performance statistics"""
        self.total_decisions = 0
        self.fallback_count = 0
        self.expansion_stats = {"total": 0, "avg_per_decision": 0.0}


# Integration helper functions

def extract_touched_refs(actions: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract all references touched by candidate actions.
    
    This is a placeholder implementation - in practice this would analyze
    the actions to determine which belief state references they depend on.
    """
    touched_refs = set()
    
    for action in actions:
        # Extract refs based on action structure
        if 'refs' in action:
            touched_refs.update(action['refs'])
        
        # Heuristic: actions with 'target' likely touch that reference
        if 'target' in action:
            touched_refs.add(str(action['target']))
            
        # Actions may reference belief variables
        if 'variables' in action:
            touched_refs.update(str(v) for v in action['variables'])
    
    return touched_refs


def create_conservative_gate(strict_delta: bool = True) -> DecisionInvarianceGate:
    """
    Create a Decision Invariance Gate configured for conservative ramp deployment.
    
    Args:
        strict_delta: Whether to use stricter delta threshold for early deployment
        
    Returns:
        Configured DecisionInvarianceGate for conservative ramp
    """
    delta_threshold = 1e-5 if strict_delta else 1e-4
    
    gate = DecisionInvarianceGate(
        expand_cap=2,  # Conservative ramp setting
        top_k=3,      # Focus on top-3 stability
        delta_threshold=delta_threshold,  # Stricter threshold
        enable_conservative_mode=True
    )
    
    logger.info("Created conservative Decision Invariance Gate for ramp deployment")
    return gate


if __name__ == "__main__":
    # Simple test of Decision Invariance Gate
    print("Testing DecisionInvarianceGate...")
    
    # Mock components
    def mock_q_scorer(action, belief):
        """Mock Q-value scorer"""
        base_score = action.get('value', 0.0)
        confidence_bonus = belief.get('confidence', 0.5) * 0.1
        return base_score + confidence_bonus
    
    def mock_ref_expander(ref_id, belief):
        """Mock reference expander"""
        expanded = belief.copy()
        expanded['confidence'] = min(1.0, belief.get('confidence', 0.5) + 0.2)
        expanded[f'{ref_id}_expanded'] = True
        return expanded
    
    def mock_baseline_fallback():
        """Mock baseline fallback"""
        return {'type': 'baseline', 'value': 0.5}
    
    # Test gate
    gate = create_conservative_gate()
    
    # Mock decision scenario
    candidates = [
        {'type': 'action_a', 'value': 0.8, 'refs': ['ref1', 'ref2']},
        {'type': 'action_b', 'value': 0.82, 'refs': ['ref1', 'ref3']},  # Slight lead
        {'type': 'action_c', 'value': 0.79, 'refs': ['ref2', 'ref3']}
    ]
    
    belief_state = {'confidence': 0.3, 'ref1': {'confidence': 0.4}}
    
    # Process decision
    decision = gate.process_decision(
        candidate_actions=candidates,
        belief_snapshot=belief_state,
        q_scorer=mock_q_scorer,
        ref_extractor=extract_touched_refs,
        ref_expander=mock_ref_expander,
        baseline_fallback=mock_baseline_fallback
    )
    
    print(f"Gate result: {decision.result.value}")
    print(f"Chosen action: {decision.chosen_action}")
    print(f"Expansions: {decision.total_expansions}")
    print(f"Rank stable: {decision.rank_stable}")
    print(f"Timing: {decision.timing_ms:.1f}ms")
    print(f"Gate statistics: {gate.get_statistics()}")
    print("✅ Decision Invariance Gate test completed!")