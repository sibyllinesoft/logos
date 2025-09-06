"""
Decision Invariance Gate - V11 Enhanced with Human-Prior Integration

Implements TODO.md step 2: Decision Invariance Gate to prevent dominance violations
by ensuring decisions are invariant under expansion before commit.

V11 Enhancement: Human-Prior Safety Integration
- Checks rank stability WITH and WITHOUT human hints
- Ensures dominance=0 safety requirement with hints
- Falls back or expands if hint causes instability
- Maintains existing ARC system integrity

The gate ensures that:
1. Action rankings remain stable (no rank flips) among top-K actions
2. Expansion budget is managed efficiently with sensitivity-based prioritization
3. Safe fallback to baseline A0 policy when invariance cannot be achieved
4. Conservative ramp settings for initial deployment safety
5. [V11] Human priors do not cause rank instability or dominance violations

Key Components:
- RankStabilityChecker: Detects rank flips in top-K action candidates
- SensitivityProxy: Prioritizes refs for expansion based on Q-value impact
- DecisionInvarianceGate: Main orchestrator ensuring invariant decisions
- [V11] HumanPriorValidator: Validates hint stability and safety
- Conservative ramp: expand_cap=2, topK=3, stricter delta threshold
"""

import logging
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable
from enum import Enum

# V11 Human-Prior Integration imports
try:
    from lrm.ir.types import HumanPrior, ConsultPriorAction, extract_human_priors_from_context
except ImportError:
    # Fallback for testing without full IR system
    HumanPrior = None
    ConsultPriorAction = None
    extract_human_priors_from_context = lambda context: []

logger = logging.getLogger(__name__)


class GateResult(Enum):
    """Decision invariance gate results"""

    INVARIANT_ACHIEVED = "invariant_achieved"  # Rank stable, can commit
    FALLBACK_TO_BASELINE = "fallback_to_baseline"  # Budget exhausted, use A0
    EPISTEMIC_ACTION = "epistemic_action"  # Request safe expansion
    BUDGET_EXHAUSTED = "budget_exhausted"  # Cannot achieve invariance
    HINT_INSTABILITY = "hint_instability"  # V11: Human hint causes rank instability
    CONSULT_PRIOR_REQUEST = "consult_prior_request"  # V11: Request human prior consultation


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
    # V11 Human-Prior Integration fields
    hint_stability_check: Optional[Dict[str, Any]] = None  # Results of with/without hint check
    applicable_priors: List[Any] = field(default_factory=list)  # Human priors considered
    dominance_violations: int = 0  # Count of dominance violations detected


class RankStabilityChecker:
    """
    Checks for rank stability among top-K action candidates.

    Implements the rank_stable() predicate with tie-break rules and
    ε-insensitivity for robust decision invariance checking.
    """

    def __init__(self, epsilon: float = 1e-6, tie_break_threshold: float = 1e-4):
        self.epsilon = epsilon
        self.tie_break_threshold = tie_break_threshold

    def is_rank_stable(
        self, candidates: List[ActionCandidate], top_k: int = 3
    ) -> Tuple[bool, Dict[str, Any]]:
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
                rank_flips.append(
                    {
                        "action": candidate.action,
                        "original_rank": candidate.original_rank,
                        "current_rank": expected_rank,
                        "q_score": candidate.q_score,
                    }
                )

        # Check for ties that could cause instability
        tie_groups = self._identify_ties(top_candidates)

        is_stable = len(rank_flips) == 0 and len(tie_groups) <= 1

        metadata = {
            "rank_flips": rank_flips,
            "tie_groups": tie_groups,
            "top_k_scores": [c.q_score for c in top_candidates],
            "score_variance": np.var([c.q_score for c in top_candidates]),
            "stability_margin": self._calculate_stability_margin(top_candidates),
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
            return float("inf")

        scores = [c.q_score for c in candidates]
        return min(scores[i] - scores[i + 1] for i in range(len(scores) - 1))


class SensitivityProxy:
    """
    Estimates sensitivity of refs to prioritize expansion order.

    Uses cached single-ref expansion deltas or gradient surrogate to rank
    refs by their expected impact on Q-values for efficient expansion.
    """

    def __init__(
        self,
        cache_ttl: float = 300.0,  # 5 minute cache TTL
        gradient_fallback: bool = True,
    ):
        self.cache_ttl = cache_ttl
        self.gradient_fallback = gradient_fallback
        self.expansion_cache: Dict[
            str, Tuple[float, float]
        ] = {}  # ref_id -> (delta, timestamp)

    def rank_refs_by_sensitivity(
        self,
        ref_ids: Set[str],
        belief_snapshot: Dict[str, Any],
        q_scorer: Callable,
        candidates: List[ActionCandidate],
    ) -> List[Tuple[str, float]]:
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

        logger.debug(
            f"Ranked {len(ref_ids)} refs by sensitivity: "
            f"top ref {sensitivity_scores[0] if sensitivity_scores else 'none'}"
        )

        return sensitivity_scores

    def _calculate_sensitivity(
        self,
        ref_id: str,
        belief_snapshot: Dict[str, Any],
        q_scorer: Callable,
        candidates: List[ActionCandidate],
    ) -> float:
        """
        Calculate sensitivity proxy for a single ref.

        Uses VOI estimation or cached single-ref expansion delta.
        """
        try:
            # Method 1: Try cached single-ref expansion delta
            expanded_belief = self._simulate_single_ref_expansion(
                belief_snapshot, ref_id
            )

            # Score candidates under expanded belief
            baseline_scores = [c.q_score for c in candidates]
            expanded_scores = [q_scorer(c.action, expanded_belief) for c in candidates]

            # Calculate absolute change in Q-values
            total_delta = sum(
                abs(exp - base) for exp, base in zip(expanded_scores, baseline_scores)
            )

            logger.debug(f"Ref {ref_id} sensitivity: {total_delta:.6f}")
            return total_delta

        except Exception as e:
            logger.warning(f"Sensitivity calculation failed for ref {ref_id}: {e}")

            # Method 2: Fallback to gradient surrogate
            if self.gradient_fallback:
                return self._gradient_surrogate(ref_id, belief_snapshot)
            else:
                return 0.0

    def _simulate_single_ref_expansion(
        self, belief_snapshot: Dict[str, Any], ref_id: str
    ) -> Dict[str, Any]:
        """Simulate expansion of a single reference"""
        expanded_belief = belief_snapshot.copy()

        # Simple expansion simulation - in practice this would interface
        # with the actual belief expansion system
        if ref_id in expanded_belief:
            ref_data = expanded_belief[ref_id]
            if isinstance(ref_data, dict) and "confidence" in ref_data:
                # Increase confidence through expansion
                expanded_belief[ref_id] = {
                    **ref_data,
                    "confidence": min(1.0, ref_data.get("confidence", 0.5) * 1.2),
                    "expanded": True,
                }

        return expanded_belief

    def _gradient_surrogate(
        self, ref_id: str, belief_snapshot: Dict[str, Any]
    ) -> float:
        """Fallback gradient-based sensitivity estimate"""
        # Simple heuristic based on ref uncertainty
        if ref_id not in belief_snapshot:
            return 0.0

        ref_data = belief_snapshot[ref_id]
        if isinstance(ref_data, dict):
            confidence = ref_data.get("confidence", 0.5)
            uncertainty = 1.0 - confidence
            return uncertainty  # Higher uncertainty = higher potential sensitivity

        return 0.1  # Default low sensitivity


# V11 Human-Prior Integration: Human Prior Validator
class HumanPriorValidator:
    """
    Validates human prior stability and safety requirements.
    
    V11 Safety Requirements:
    - Dominance=0: No action can dominate purely due to hint presence
    - Rank stability: Decision must be stable with/without hint consideration
    - Hint instability detection: If hint causes instability, gate must expand or ignore
    """
    
    def __init__(self, enable_hint_validation: bool = True):
        self.enable_hint_validation = enable_hint_validation
        self.hint_stability_checks = 0
        self.hint_instability_count = 0
        self.dominance_violations_detected = 0
    
    def validate_hint_stability(
        self,
        candidates: List[ActionCandidate],
        belief_snapshot: Dict[str, Any],
        q_scorer: Callable,
        human_priors: List[Any],
        top_k: int = 3
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Check rank stability with and without human hints.
        
        Args:
            candidates: Action candidates to check
            belief_snapshot: Current belief state
            q_scorer: Q-value scoring function
            human_priors: Available human priors
            top_k: Number of top actions to check
            
        Returns:
            (is_stable, metadata) - stability status and diagnostic info
        """
        if not self.enable_hint_validation or not human_priors:
            return True, {"reason": "no_hints_or_disabled", "hint_count": 0}
        
        self.hint_stability_checks += 1
        
        # Score candidates WITHOUT hints
        candidates_without_hints = []
        belief_without_hints = self._remove_hints_from_belief(belief_snapshot)
        
        for i, candidate in enumerate(candidates):
            q_score_no_hints = q_scorer(candidate.action, belief_without_hints)
            candidates_without_hints.append(
                ActionCandidate(
                    action=candidate.action,
                    q_score=q_score_no_hints,
                    original_rank=i,
                    current_rank=i,
                    touched_refs=candidate.touched_refs
                )
            )
        
        # Score candidates WITH hints
        candidates_with_hints = []
        belief_with_hints = self._integrate_hints_into_belief(belief_snapshot, human_priors)
        
        for i, candidate in enumerate(candidates):
            q_score_with_hints = q_scorer(candidate.action, belief_with_hints)
            candidates_with_hints.append(
                ActionCandidate(
                    action=candidate.action,
                    q_score=q_score_with_hints,
                    original_rank=i,
                    current_rank=i,
                    touched_refs=candidate.touched_refs
                )
            )
        
        # Check rank stability in both cases
        from simulator.decision_invariance_gate import RankStabilityChecker
        rank_checker = RankStabilityChecker()
        
        stable_without, metadata_without = rank_checker.is_rank_stable(
            candidates_without_hints, top_k
        )
        stable_with, metadata_with = rank_checker.is_rank_stable(
            candidates_with_hints, top_k
        )
        
        # Check for dominance violations due to hints
        dominance_violations = self._check_hint_dominance_violations(
            candidates_without_hints, candidates_with_hints
        )
        
        is_stable = stable_without and stable_with and dominance_violations == 0
        
        if not is_stable:
            self.hint_instability_count += 1
            if dominance_violations > 0:
                self.dominance_violations_detected += dominance_violations
        
        metadata = {
            "stable_without_hints": stable_without,
            "stable_with_hints": stable_with,
            "dominance_violations": dominance_violations,
            "hint_count": len(human_priors),
            "metadata_without": metadata_without,
            "metadata_with": metadata_with,
            "hint_stability_violations": self.hint_instability_count,
        }
        
        return is_stable, metadata
    
    def _remove_hints_from_belief(self, belief_snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Remove human priors from belief state."""
        clean_belief = belief_snapshot.copy()
        
        # Remove any human_priors key
        if "human_priors" in clean_belief:
            del clean_belief["human_priors"]
        
        # Remove any HumanPrior objects if present
        if HumanPrior:
            for key, value in list(clean_belief.items()):
                if isinstance(value, HumanPrior):
                    del clean_belief[key]
                elif isinstance(value, list):
                    clean_belief[key] = [item for item in value if not isinstance(item, HumanPrior)]
        
        return clean_belief
    
    def _integrate_hints_into_belief(
        self, belief_snapshot: Dict[str, Any], human_priors: List[Any]
    ) -> Dict[str, Any]:
        """Integrate human priors into belief state."""
        enhanced_belief = belief_snapshot.copy()
        
        # Add human priors to belief state
        if human_priors:
            enhanced_belief["human_priors"] = human_priors
            
            # Add evidence strength weighting
            total_evidence = sum(prior.get_evidence_strength() for prior in human_priors if hasattr(prior, 'get_evidence_strength'))
            enhanced_belief["hint_evidence_strength"] = total_evidence
        
        return enhanced_belief
    
    def _check_hint_dominance_violations(
        self,
        candidates_without_hints: List[ActionCandidate],
        candidates_with_hints: List[ActionCandidate]
    ) -> int:
        """
        Check for dominance violations caused by hints.
        
        Dominance=0 requirement: No action should dominate purely due to hint presence.
        """
        violations = 0
        
        # Sort both candidate lists by score
        sorted_without = sorted(candidates_without_hints, key=lambda c: c.q_score, reverse=True)
        sorted_with = sorted(candidates_with_hints, key=lambda c: c.q_score, reverse=True)
        
        # Check if any action that was not top-ranked becomes top-ranked only due to hints
        top_without = sorted_without[0] if sorted_without else None
        top_with = sorted_with[0] if sorted_with else None
        
        if (top_without and top_with and 
            top_without.action != top_with.action):
            
            # Check if the change is solely due to hint influence
            score_change = top_with.q_score - top_without.q_score
            if score_change > 0.01:  # Significant score increase from hints
                violations += 1
                logger.warning(
                    f"Potential dominance violation: action {top_with.action} "
                    f"became top-ranked due to hint influence (score change: {score_change:.4f})"
                )
        
        return violations
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get human prior validation statistics."""
        return {
            "hint_stability_checks": self.hint_stability_checks,
            "hint_instability_count": self.hint_instability_count,
            "dominance_violations_detected": self.dominance_violations_detected,
            "hint_instability_rate": (self.hint_instability_count / max(1, self.hint_stability_checks)) * 100.0
        }


class DecisionInvarianceGate:
    """
    Main Decision Invariance Gate implementation with V11 Human-Prior Integration.

    Orchestrates the complete decision invariance checking process:
    1. Snapshot belief state and score initial candidates
    2. [V11] Check rank stability with and without human hints
    3. Check rank stability among top-K actions
    4. If unstable, iteratively expand highest-sensitivity refs
    5. [V11] Fallback or ignore hints if they cause instability
    6. Fallback to baseline A0 or epistemic action if invariance not achieved
    """

    def __init__(
        self,
        expand_cap: int = 2,
        top_k: int = 3,
        delta_threshold: float = 1e-4,  # Stricter for conservative ramp
        enable_conservative_mode: bool = True,
        enable_human_prior_validation: bool = True,  # V11: Enable hint validation
    ):
        self.expand_cap = expand_cap
        self.top_k = top_k
        self.delta_threshold = delta_threshold
        self.enable_conservative_mode = enable_conservative_mode
        self.enable_human_prior_validation = enable_human_prior_validation

        # Components
        self.rank_checker = RankStabilityChecker(epsilon=delta_threshold)
        self.sensitivity_proxy = SensitivityProxy()
        # V11: Human prior validator
        self.human_prior_validator = HumanPriorValidator(enable_human_prior_validation)

        # Statistics
        self.total_decisions = 0
        self.fallback_count = 0
        self.expansion_stats = {"total": 0, "avg_per_decision": 0.0}
        # V11: Human prior statistics
        self.hint_instability_fallbacks = 0

        logger.info(
            f"DecisionInvarianceGate initialized: expand_cap={expand_cap}, "
            f"top_k={top_k}, delta_threshold={delta_threshold}"
        )

    def process_decision(
        self,
        candidate_actions: List[Dict[str, Any]],
        belief_snapshot: Dict[str, Any],
        q_scorer: Callable,
        ref_extractor: Callable[[List[Dict[str, Any]]], Set[str]],
        ref_expander: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        baseline_fallback: Optional[Callable] = None,
    ) -> GateDecision:
        """
        Process a decision through the invariance gate with V11 human-prior integration.

        Args:
            candidate_actions: List of candidate actions to choose from
            belief_snapshot: Current belief state snapshot
            q_scorer: Function to score actions given belief state
            ref_extractor: Function to extract touched refs from actions
            ref_expander: Function to expand a specific ref in belief state
            baseline_fallback: Optional function to get baseline A0 action

        Returns:
            GateDecision with chosen action and V11 human-prior metadata
        """
        start_time = time.time()
        self.total_decisions += 1

        logger.debug(
            f"Processing decision {self.total_decisions} with "
            f"{len(candidate_actions)} candidates"
        )

        # Step 1: Extract human priors and validate if enabled
        human_priors = []
        hint_stability_result = None
        applicable_priors = []
        
        if self.enable_human_prior_validation and extract_human_priors_from_context:
            applicable_priors = extract_human_priors_from_context(belief_snapshot)
            
            # Create preliminary candidates for hint stability check
            preliminary_candidates = []
            for i, action in enumerate(candidate_actions):
                q_score = q_scorer(action, belief_snapshot)
                preliminary_candidates.append(
                    ActionCandidate(
                        action=action,
                        q_score=q_score,
                        original_rank=i,
                        current_rank=i,
                        touched_refs=set(),
                    )
                )
            
            # V11 Safety Check: Validate hint stability BEFORE proceeding
            if applicable_priors:
                hint_stable, hint_metadata = self.human_prior_validator.validate_hint_stability(
                    preliminary_candidates, belief_snapshot, q_scorer, applicable_priors, self.top_k
                )
                hint_stability_result = hint_metadata
                
                if not hint_stable:
                    logger.warning(f"Human hints cause rank instability: {hint_metadata}")
                    
                    # V11 Safety: If hints cause instability, either expand or ignore hints
                    if hint_metadata.get("dominance_violations", 0) > 0:
                        self.hint_instability_fallbacks += 1
                        return self._handle_hint_instability(
                            candidate_actions, belief_snapshot, hint_metadata, 
                            baseline_fallback, time.time() - start_time
                        )
        
        # Step 2: Initial scoring and candidate setup (using validated hints)
        candidates = []
        touched_refs = ref_extractor(candidate_actions)

        for i, action in enumerate(candidate_actions):
            q_score = q_scorer(action, belief_snapshot)
            candidates.append(
                ActionCandidate(
                    action=action,
                    q_score=q_score,
                    original_rank=i,
                    current_rank=i,
                    touched_refs=touched_refs,
                )
            )

        # Step 2: Check initial rank stability
        is_stable, stability_metadata = self.rank_checker.is_rank_stable(
            candidates, self.top_k
        )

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

            logger.debug(
                f"Expanding ref {highest_sensitivity_ref} "
                f"(sensitivity: {sensitivity_score:.6f})"
            )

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
                    q_delta_estimate=sensitivity_score,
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
                is_stable, stability_metadata = self.rank_checker.is_rank_stable(
                    candidates, self.top_k
                )

                if is_stable:
                    logger.debug(
                        f"Rank stability achieved after {budget_used} expansions"
                    )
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
                timing_ms=timing_ms,
                # V11 Human-Prior Integration metadata
                hint_stability_check=hint_stability_result,
                applicable_priors=applicable_priors,
                dominance_violations=hint_stability_result.get("dominance_violations", 0) if hint_stability_result else 0,
            )

        else:
            # Fallback required
            self.fallback_count += 1
            result = self._handle_fallback(
                candidates,
                baseline_fallback,
                expansions_performed,
                budget_used,
                timing_ms,
                stability_metadata,
            )

        # Update statistics
        self.expansion_stats["total"] += budget_used
        self.expansion_stats["avg_per_decision"] = (
            self.expansion_stats["total"] / self.total_decisions
        )

        logger.info(
            f"Decision {self.total_decisions} completed: {result.result.value} "
            f"({budget_used} expansions, {timing_ms:.1f}ms)"
        )

        return result

    def _handle_fallback(
        self,
        candidates: List[ActionCandidate],
        baseline_fallback: Optional[Callable],
        expansions_performed: List[ExpansionMetadata],
        budget_used: int,
        timing_ms: float,
        stability_metadata: Dict[str, Any],
    ) -> GateDecision:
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
                    timing_ms=timing_ms,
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
                timing_ms=timing_ms,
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
            timing_ms=timing_ms,
            # V11 Human-Prior Integration metadata
            hint_stability_check=hint_stability_result,
            applicable_priors=applicable_priors,
            dominance_violations=hint_stability_result.get("dominance_violations", 0) if hint_stability_result else 0,
        )
    
    def _handle_hint_instability(
        self,
        candidate_actions: List[Dict[str, Any]],
        belief_snapshot: Dict[str, Any],
        hint_metadata: Dict[str, Any],
        baseline_fallback: Optional[Callable],
        elapsed_time_ms: float
    ) -> GateDecision:
        """
        Handle case where human hints cause rank instability.
        
        V11 Safety Protocol: When hints cause instability or dominance violations,
        the gate must either expand to resolve or fallback to safe baseline.
        """
        logger.warning(
            f"Human hints caused rank instability - dominance violations: "
            f"{hint_metadata.get('dominance_violations', 0)}"
        )
        
        # V11 Safety: Prioritize baseline fallback for hint instability
        if baseline_fallback:
            try:
                baseline_action = baseline_fallback()
                logger.info("Falling back to baseline due to hint instability")
                
                return GateDecision(
                    result=GateResult.HINT_INSTABILITY,
                    chosen_action=baseline_action,
                    expansions_performed=[],
                    total_expansions=0,
                    rank_stable=False,
                    budget_used=0,
                    fallback_reason="Human hints caused rank instability",
                    timing_ms=elapsed_time_ms * 1000,
                    hint_stability_check=hint_metadata,
                    applicable_priors=hint_metadata.get("hint_count", 0),
                    dominance_violations=hint_metadata.get("dominance_violations", 0),
                )
                
            except Exception as e:
                logger.error(f"Baseline fallback failed during hint instability: {e}")
        
        # If no baseline, request expansion or epistemic action
        if self.enable_conservative_mode:
            return GateDecision(
                result=GateResult.CONSULT_PRIOR_REQUEST,
                chosen_action=None,
                expansions_performed=[],
                total_expansions=0,
                rank_stable=False,
                budget_used=0,
                fallback_reason="Request expansion to resolve hint instability",
                timing_ms=elapsed_time_ms * 1000,
                hint_stability_check=hint_metadata,
                applicable_priors=hint_metadata.get("hint_count", 0),
                dominance_violations=hint_metadata.get("dominance_violations", 0),
            )
        
        # Last resort: ignore hints and proceed with baseline scoring
        logger.error("Ignoring hints due to instability, proceeding with baseline scoring")
        clean_belief = self.human_prior_validator._remove_hints_from_belief(belief_snapshot)
        
        # Re-process without hints
        best_action = max(
            candidate_actions,
            key=lambda action: self._score_without_hints(action, clean_belief)
        )
        
        return GateDecision(
            result=GateResult.HINT_INSTABILITY,
            chosen_action=best_action,
            expansions_performed=[],
            total_expansions=0,
            rank_stable=True,  # Stable without hints
            budget_used=0,
            fallback_reason="Ignored unstable hints, used clean baseline scoring",
            timing_ms=elapsed_time_ms * 1000,
            hint_stability_check=hint_metadata,
            applicable_priors=hint_metadata.get("hint_count", 0),
            dominance_violations=hint_metadata.get("dominance_violations", 0),
        )
    
    def _score_without_hints(self, action: Dict[str, Any], clean_belief: Dict[str, Any]) -> float:
        """Score action without human hints influence."""
        # Simple baseline scoring - in practice would use the provided q_scorer
        base_score = action.get("value", 0.0)
        confidence_bonus = clean_belief.get("confidence", 0.5) * 0.1
        return base_score + confidence_bonus

    def get_statistics(self) -> Dict[str, Any]:
        """Get gate performance statistics including V11 human-prior metrics"""
        base_stats = {
            "total_decisions": self.total_decisions,
            "fallback_rate": self.fallback_count / max(1, self.total_decisions),
            "expansion_stats": self.expansion_stats,
            "config": {
                "expand_cap": self.expand_cap,
                "top_k": self.top_k,
                "delta_threshold": self.delta_threshold,
                "conservative_mode": self.enable_conservative_mode,
                "human_prior_validation": self.enable_human_prior_validation,
            },
        }
        
        # V11: Add human prior statistics if validation enabled
        if self.enable_human_prior_validation:
            human_prior_stats = self.human_prior_validator.get_statistics()
            base_stats["human_prior_stats"] = {
                **human_prior_stats,
                "hint_instability_fallbacks": self.hint_instability_fallbacks,
                "hint_instability_fallback_rate": (self.hint_instability_fallbacks / max(1, self.total_decisions)) * 100.0
            }
        
        return base_stats

    def reset_statistics(self):
        """Reset performance statistics including V11 human-prior metrics"""
        self.total_decisions = 0
        self.fallback_count = 0
        self.expansion_stats = {"total": 0, "avg_per_decision": 0.0}
        # V11: Reset human prior statistics
        self.hint_instability_fallbacks = 0
        if hasattr(self, 'human_prior_validator'):
            self.human_prior_validator.hint_stability_checks = 0
            self.human_prior_validator.hint_instability_count = 0
            self.human_prior_validator.dominance_violations_detected = 0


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
        if "refs" in action:
            touched_refs.update(action["refs"])

        # Heuristic: actions with 'target' likely touch that reference
        if "target" in action:
            touched_refs.add(str(action["target"]))

        # Actions may reference belief variables
        if "variables" in action:
            touched_refs.update(str(v) for v in action["variables"])

    return touched_refs


def create_conservative_gate(
    strict_delta: bool = True, 
    enable_human_prior_validation: bool = True
) -> DecisionInvarianceGate:
    """
    Create a Decision Invariance Gate configured for conservative ramp deployment with V11 human-prior support.

    Args:
        strict_delta: Whether to use stricter delta threshold for early deployment
        enable_human_prior_validation: Whether to enable V11 human prior validation

    Returns:
        Configured DecisionInvarianceGate for conservative ramp with V11 features
    """
    delta_threshold = 1e-5 if strict_delta else 1e-4

    gate = DecisionInvarianceGate(
        expand_cap=2,  # Conservative ramp setting
        top_k=3,  # Focus on top-3 stability
        delta_threshold=delta_threshold,  # Stricter threshold
        enable_conservative_mode=True,
        enable_human_prior_validation=enable_human_prior_validation,  # V11 feature
    )

    logger.info(
        f"Created conservative Decision Invariance Gate for ramp deployment "
        f"(V11 human-prior validation: {enable_human_prior_validation})"
    )
    return gate


class DisruptionAwareGate(DecisionInvarianceGate):
    """
    Enhanced Decision Invariance Gate with disruption response capabilities.
    
    Extends the base gate with:
    1. Disruption context awareness and parameter adjustment
    2. Tighter invariance constraints during disruptions (expand_cap=2, stricter δ)
    3. Enhanced diagnostic probe triggering
    4. Dynamic cost adjustment integration
    5. Disruption-specific fallback strategies
    """
    
    def __init__(
        self,
        base_expand_cap: int = 2,
        base_top_k: int = 3,
        base_delta_threshold: float = 1e-4,
        enable_conservative_mode: bool = True,
        enable_human_prior_validation: bool = True,
        # Disruption-specific parameters
        enable_disruption_response: bool = True,
        disruption_expand_cap: int = 2,        # Expanded cap during disruptions
        disruption_delta_threshold: float = 1e-5,  # Stricter δ during disruptions
        glr_response_threshold: float = 3.0,   # GLR threshold to trigger disruption response
    ):
        # Initialize base gate
        super().__init__(
            expand_cap=base_expand_cap,
            top_k=base_top_k,
            delta_threshold=base_delta_threshold,
            enable_conservative_mode=enable_conservative_mode,
            enable_human_prior_validation=enable_human_prior_validation
        )
        
        # Disruption response configuration
        self.enable_disruption_response = enable_disruption_response
        self.disruption_expand_cap = disruption_expand_cap
        self.disruption_delta_threshold = disruption_delta_threshold
        self.glr_response_threshold = glr_response_threshold
        
        # Store base parameters for restoration
        self.base_expand_cap = base_expand_cap
        self.base_delta_threshold = base_delta_threshold
        
        # Disruption state tracking
        self.in_disruption_mode = False
        self.disruption_context = None
        self.disruption_adjustments: Dict[str, Any] = {}
        self.disruption_response_count = 0
        
        logger.info(
            f"DisruptionAwareGate initialized: disruption_response={enable_disruption_response}, "
            f"glr_threshold={glr_response_threshold}, disruption_expand_cap={disruption_expand_cap}"
        )
    
    def update_disruption_context(
        self,
        glr_score: float,
        active_disruptions: List[Any] = None,
        disruption_types: Set[str] = None,
        detection_confidence: float = 0.0
    ):
        """
        Update disruption context and adjust gate parameters accordingly.
        
        Args:
            glr_score: Current GLR detection score
            active_disruptions: List of active DisruptionVector objects
            disruption_types: Set of active disruption type strings
            detection_confidence: Confidence in disruption detection (0-1)
        """
        
        if not self.enable_disruption_response:
            return
        
        # Check if we should enter disruption mode
        should_enter_disruption_mode = (
            glr_score > self.glr_response_threshold or 
            (active_disruptions and len(active_disruptions) > 0)
        )
        
        # State transition logic
        if should_enter_disruption_mode and not self.in_disruption_mode:
            self._enter_disruption_mode(glr_score, active_disruptions, disruption_types, detection_confidence)
        elif not should_enter_disruption_mode and self.in_disruption_mode:
            self._exit_disruption_mode()
        elif self.in_disruption_mode:
            # Update existing disruption context
            self._update_disruption_parameters(glr_score, active_disruptions, disruption_types, detection_confidence)
    
    def _enter_disruption_mode(
        self,
        glr_score: float,
        active_disruptions: List[Any],
        disruption_types: Set[str],
        detection_confidence: float
    ):
        """Enter disruption response mode and tighten constraints."""
        
        self.in_disruption_mode = True
        self.disruption_response_count += 1
        
        # Store disruption context
        self.disruption_context = {
            "glr_score": glr_score,
            "active_disruptions": active_disruptions or [],
            "disruption_types": disruption_types or set(),
            "detection_confidence": detection_confidence,
            "entry_step": self.total_decisions
        }
        
        # Apply disruption-specific parameter adjustments
        self.disruption_adjustments = self._compute_disruption_adjustments(disruption_types or set())
        
        # Tighten gate parameters per TODO.md spec
        self.expand_cap = self.disruption_adjustments.get("expand_cap", self.disruption_expand_cap)
        self.rank_checker.epsilon = self.disruption_adjustments.get("delta_threshold", self.disruption_delta_threshold)
        
        logger.warning(
            f"Entered disruption mode: GLR={glr_score:.3f}, types={disruption_types}, "
            f"expand_cap={self.expand_cap}, delta={self.rank_checker.epsilon:.2e}"
        )
    
    def _exit_disruption_mode(self):
        """Exit disruption response mode and restore normal parameters."""
        
        if not self.in_disruption_mode:
            return
        
        duration = self.total_decisions - self.disruption_context.get("entry_step", 0)
        
        # Restore base parameters
        self.expand_cap = self.base_expand_cap
        self.rank_checker.epsilon = self.base_delta_threshold
        
        logger.info(
            f"Exited disruption mode after {duration} decisions, "
            f"restored expand_cap={self.expand_cap}, delta={self.rank_checker.epsilon:.2e}"
        )
        
        self.in_disruption_mode = False
        self.disruption_context = None
        self.disruption_adjustments = {}
    
    def _update_disruption_parameters(
        self,
        glr_score: float,
        active_disruptions: List[Any],
        disruption_types: Set[str],
        detection_confidence: float
    ):
        """Update disruption parameters while in disruption mode."""
        
        # Update context
        self.disruption_context.update({
            "glr_score": glr_score,
            "active_disruptions": active_disruptions or [],
            "disruption_types": disruption_types or set(),
            "detection_confidence": detection_confidence
        })
        
        # Recompute adjustments based on current disruptions
        new_adjustments = self._compute_disruption_adjustments(disruption_types or set())
        
        if new_adjustments != self.disruption_adjustments:
            self.disruption_adjustments = new_adjustments
            
            # Apply updated parameters
            self.expand_cap = self.disruption_adjustments.get("expand_cap", self.disruption_expand_cap)
            self.rank_checker.epsilon = self.disruption_adjustments.get("delta_threshold", self.disruption_delta_threshold)
            
            logger.debug(
                f"Updated disruption parameters: expand_cap={self.expand_cap}, "
                f"delta={self.rank_checker.epsilon:.2e}"
            )
    
    def _compute_disruption_adjustments(self, disruption_types: Set[str]) -> Dict[str, Any]:
        """
        Compute parameter adjustments based on active disruption types.
        
        Per TODO.md specification:
        - Memory burst: raise c_m, tighter expansion control
        - Cost shock: adjust probe costs  
        - Oracle outage: route to alternatives
        - General disruption: stricter δ, expand_cap=2
        """
        
        adjustments = {
            "expand_cap": self.disruption_expand_cap,
            "delta_threshold": self.disruption_delta_threshold,
            "cost_multipliers": {},
            "exploration_penalty": 0.0
        }
        
        # Type-specific adjustments
        for disruption_type in disruption_types:
            if disruption_type == "memory_burst":
                # Tighter expansion control for memory pressure
                adjustments["expand_cap"] = min(adjustments["expand_cap"], 1)  # Even tighter
                adjustments["cost_multipliers"]["memory"] = 2.0
                adjustments["exploration_penalty"] = 0.2
                
            elif disruption_type == "cost_shock":
                # Adjust probe and expansion costs
                adjustments["cost_multipliers"]["probe"] = 3.0
                adjustments["cost_multipliers"]["expand"] = 2.0
                adjustments["exploration_penalty"] = 0.3
                
            elif disruption_type == "oracle_outage":
                # Route to alternatives, be more conservative
                adjustments["delta_threshold"] = min(adjustments["delta_threshold"], 1e-6)
                adjustments["cost_multipliers"]["oracle"] = 10.0
                
            elif disruption_type in ["obs_occlusion", "palette_scramble"]:
                # Moderate tightening for observation disruptions
                adjustments["delta_threshold"] = min(adjustments["delta_threshold"], 5e-5)
                adjustments["exploration_penalty"] = 0.1
                
            elif disruption_type == "hint_injection":
                # Special handling for V11 human priors - already handled by HumanPriorValidator
                # Just ensure we're being conservative about instability
                adjustments["delta_threshold"] = min(adjustments["delta_threshold"], 5e-5)
        
        return adjustments
    
    def process_decision(
        self,
        candidate_actions: List[Dict[str, Any]],
        belief_snapshot: Dict[str, Any],
        q_scorer: Callable,
        ref_extractor: Callable[[List[Dict[str, Any]]], Set[str]],
        ref_expander: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        baseline_fallback: Optional[Callable] = None,
        # Disruption-specific parameters
        disruption_context: Dict[str, Any] = None
    ) -> 'GateDecision':
        """
        Process decision with disruption awareness.
        
        Extends base process_decision with disruption-specific enhancements:
        - Dynamic parameter adjustment
        - Enhanced diagnostic triggering  
        - Disruption-aware cost computation
        - Alternative routing when needed
        """
        
        # Apply disruption context if provided
        if disruption_context and self.enable_disruption_response:
            self.update_disruption_context(
                glr_score=disruption_context.get("glr_score", 0.0),
                active_disruptions=disruption_context.get("active_disruptions", []),
                disruption_types=disruption_context.get("disruption_types", set()),
                detection_confidence=disruption_context.get("detection_confidence", 0.0)
            )
        
        # Enhanced belief snapshot with disruption adjustments
        enhanced_belief = belief_snapshot.copy()
        if self.in_disruption_mode and self.disruption_adjustments:
            # Apply cost multipliers to belief state
            if "costs" not in enhanced_belief:
                enhanced_belief["costs"] = {}
            
            for cost_type, multiplier in self.disruption_adjustments.get("cost_multipliers", {}).items():
                enhanced_belief["costs"][cost_type] = multiplier
            
            # Add disruption context to belief for downstream use
            enhanced_belief["disruption_context"] = self.disruption_context
        
        # Call base decision processing with enhanced belief
        decision = super().process_decision(
            candidate_actions=candidate_actions,
            belief_snapshot=enhanced_belief,
            q_scorer=q_scorer,
            ref_extractor=ref_extractor,
            ref_expander=ref_expander,
            baseline_fallback=baseline_fallback
        )
        
        # Add disruption-specific metadata to decision
        if self.in_disruption_mode:
            decision.disruption_response_applied = True
            decision.disruption_adjustments = self.disruption_adjustments.copy()
            decision.glr_score = self.disruption_context.get("glr_score", 0.0)
        else:
            decision.disruption_response_applied = False
        
        return decision
    
    def get_disruption_statistics(self) -> Dict[str, Any]:
        """Get disruption-specific gate statistics."""
        
        base_stats = self.get_statistics()
        
        disruption_stats = {
            "disruption_response_enabled": self.enable_disruption_response,
            "in_disruption_mode": self.in_disruption_mode,
            "disruption_response_count": self.disruption_response_count,
            "glr_response_threshold": self.glr_response_threshold,
            "current_disruption_context": self.disruption_context,
            "current_adjustments": self.disruption_adjustments,
            "parameter_overrides": {
                "base_expand_cap": self.base_expand_cap,
                "base_delta_threshold": self.base_delta_threshold,
                "disruption_expand_cap": self.disruption_expand_cap,
                "disruption_delta_threshold": self.disruption_delta_threshold
            }
        }
        
        # Merge with base statistics
        base_stats["disruption_aware_gate"] = disruption_stats
        
        return base_stats
    
    def reset_statistics(self):
        """Reset statistics including disruption-specific counters."""
        super().reset_statistics()
        
        # Reset disruption-specific statistics
        self.disruption_response_count = 0
        if self.in_disruption_mode:
            self._exit_disruption_mode()


def create_disruption_aware_gate(
    enable_disruption_response: bool = True,
    glr_response_threshold: float = 3.0,
    strict_delta: bool = True,
    enable_human_prior_validation: bool = True
) -> DisruptionAwareGate:
    """
    Create a disruption-aware Decision Invariance Gate.
    
    Args:
        enable_disruption_response: Enable disruption response capabilities
        glr_response_threshold: GLR threshold for triggering disruption mode
        strict_delta: Use stricter delta threshold for disruption response
        enable_human_prior_validation: Enable V11 human prior validation
        
    Returns:
        Configured DisruptionAwareGate
    """
    
    delta_threshold = 1e-5 if strict_delta else 1e-4
    disruption_delta = 1e-6 if strict_delta else 1e-5
    
    gate = DisruptionAwareGate(
        base_expand_cap=2,                                    # Conservative base
        base_top_k=3,                                        # Focus on top-3 stability
        base_delta_threshold=delta_threshold,                # Stricter base threshold
        enable_conservative_mode=True,                       # Enable fallback mechanisms
        enable_human_prior_validation=enable_human_prior_validation,  # V11 human prior support
        # Disruption-specific settings
        enable_disruption_response=enable_disruption_response,
        disruption_expand_cap=2,                            # Maintain tight control during disruptions
        disruption_delta_threshold=disruption_delta,        # Even stricter during disruptions
        glr_response_threshold=glr_response_threshold
    )
    
    logger.info(
        f"Created disruption-aware Decision Invariance Gate: "
        f"disruption_response={enable_disruption_response}, "
        f"glr_threshold={glr_response_threshold}, "
        f"strict_delta={strict_delta}, "
        f"human_prior_validation={enable_human_prior_validation}"
    )
    
    return gate


if __name__ == "__main__":
    # Simple test of Decision Invariance Gate
    print("Testing DecisionInvarianceGate...")

    # Mock components
    def mock_q_scorer(action, belief):
        """Mock Q-value scorer"""
        base_score = action.get("value", 0.0)
        confidence_bonus = belief.get("confidence", 0.5) * 0.1
        return base_score + confidence_bonus

    def mock_ref_expander(ref_id, belief):
        """Mock reference expander"""
        expanded = belief.copy()
        expanded["confidence"] = min(1.0, belief.get("confidence", 0.5) + 0.2)
        expanded[f"{ref_id}_expanded"] = True
        return expanded

    def mock_baseline_fallback():
        """Mock baseline fallback"""
        return {"type": "baseline", "value": 0.5}

    # Test gate
    gate = create_conservative_gate()

    # Mock decision scenario
    candidates = [
        {"type": "action_a", "value": 0.8, "refs": ["ref1", "ref2"]},
        {"type": "action_b", "value": 0.82, "refs": ["ref1", "ref3"]},  # Slight lead
        {"type": "action_c", "value": 0.79, "refs": ["ref2", "ref3"]},
    ]

    belief_state = {"confidence": 0.3, "ref1": {"confidence": 0.4}}

    # Process decision
    decision = gate.process_decision(
        candidate_actions=candidates,
        belief_snapshot=belief_state,
        q_scorer=mock_q_scorer,
        ref_extractor=extract_touched_refs,
        ref_expander=mock_ref_expander,
        baseline_fallback=mock_baseline_fallback,
    )

    print(f"Gate result: {decision.result.value}")
    print(f"Chosen action: {decision.chosen_action}")
    print(f"Expansions: {decision.total_expansions}")
    print(f"Rank stable: {decision.rank_stable}")
    print(f"Timing: {decision.timing_ms:.1f}ms")
    print(f"Gate statistics: {gate.get_statistics()}")
    print("✅ Decision Invariance Gate test completed!")
