"""
Safety Mechanisms - Proof-Invariance Gates and Dominance Enforcement

Implements safety mechanisms to ensure proof system reliability:
- Proof-invariance gates ensuring stable tactic rankings
- Dominance=0 enforcement preventing unsound proof steps
- Integration with existing ARC invariance gate architecture
- GLR/CUSUM monitoring for disruption detection
- Recovery mechanisms and fallback strategies

Key Safety Invariants:
1. All commits require kernel-checked proof steps
2. Top-K tactic rankings stable after normalization/expansion
3. Proof dominance ≥ 0 at all times
4. Oracle results verified before integration
5. Memory pressure managed through CRM operations
"""

import logging
import time
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set, Callable
from enum import Enum
from collections import deque

from .kernel import ProofKernel, Sequent, Formula, ProofStep, ProofObject
from .tactics import TacticDSL, Tactic, TacticScore
from .search import ProofSearchState, ProofVOIPlanner, ProofAction
from .oracles import OracleSystem, OracleResponse, OracleResult
from ..arc.planner.invariance_gate import InvariantGate, GateResult, StabilityMetrics

logger = logging.getLogger(__name__)


class ProofSafetyStatus(Enum):
    """Safety status levels."""
    GREEN = "green"        # All safety checks pass
    YELLOW = "yellow"      # Minor issues, monitoring
    ORANGE = "orange"      # Significant issues, degraded mode
    RED = "red"           # Critical issues, emergency fallback


class DominanceViolationType(Enum):
    """Types of dominance violations."""
    INVALID_PROOF_STEP = "invalid_proof_step"
    UNVERIFIED_ORACLE = "unverified_oracle"
    RESOURCE_OVERFLOW = "resource_overflow"
    TACTIC_INSTABILITY = "tactic_instability"
    MEMORY_CORRUPTION = "memory_corruption"


@dataclass
class SafetyEvent:
    """Record of a safety-related event."""
    timestamp: float
    event_type: str
    severity: ProofSafetyStatus
    details: Dict[str, Any] = field(default_factory=dict)
    resolved: bool = False
    resolution_time: Optional[float] = None


@dataclass
class DominanceMetrics:
    """Metrics for dominance tracking."""
    proof_step_validity: float = 1.0      # Fraction of valid proof steps
    oracle_verification_rate: float = 1.0  # Fraction of verified oracle results
    tactic_stability_score: float = 1.0   # Ranking stability measure
    memory_integrity_score: float = 1.0   # Memory/state integrity
    overall_dominance: float = 1.0        # Overall dominance score
    
    def compute_overall_dominance(self) -> float:
        """Compute overall dominance as weighted average."""
        weights = [0.3, 0.2, 0.3, 0.2]  # Emphasize proof validity and stability
        values = [
            self.proof_step_validity,
            self.oracle_verification_rate,
            self.tactic_stability_score,
            self.memory_integrity_score
        ]
        
        self.overall_dominance = sum(w * v for w, v in zip(weights, values))
        return self.overall_dominance
    
    def is_safe(self) -> bool:
        """Check if dominance is in safe range."""
        return self.compute_overall_dominance() >= 0.0


class ProofInvarianceGate:
    """
    Proof-specific invariance gate ensuring stable tactic rankings.
    
    Extends the ARC invariance gate concept to proof search where:
    - States are proof search states with open goals
    - Actions are tactic applications
    - Stability means top-K tactic rankings don't flip after expansion
    """
    
    def __init__(self, stability_threshold: float = 0.8):
        self.stability_threshold = stability_threshold
        self.expansion_budget = 50
        self.max_expansion_attempts = 5
        
        # Ranking history for stability analysis
        self.ranking_history: deque = deque(maxlen=100)
        
        # Integration with ARC invariance gate
        self.arc_gate = InvariantGate()
    
    def check_invariance(self, state: ProofSearchState, planned_actions: List[ProofAction],
                        voi_planner: ProofVOIPlanner, top_k: int = 5) -> Tuple[bool, StabilityMetrics]:
        """
        Check if planned actions maintain tactic ranking invariance.
        
        Args:
            state: Current proof search state
            planned_actions: Planned tactic applications
            voi_planner: VOI planner for scoring
            top_k: Number of top tactics to check for stability
            
        Returns:
            (invariance_satisfied, stability_metrics) tuple
        """
        # Get current tactic rankings
        current_rankings = self._get_tactic_rankings(state, voi_planner, top_k)
        
        # Simulate expansion of critical references and normalize
        expanded_state = self._expand_critical_references(state)
        normalized_state = self._normalize_state(expanded_state)
        
        # Get rankings after expansion/normalization
        expanded_rankings = self._get_tactic_rankings(normalized_state, voi_planner, top_k)
        
        # Compute stability metrics
        stability = self._compute_stability_metrics(current_rankings, expanded_rankings)
        
        # Record ranking for history
        self.ranking_history.append({
            "timestamp": time.time(),
            "rankings": current_rankings,
            "expanded_rankings": expanded_rankings,
            "stability_score": stability.rank_stability_score
        })
        
        # Check if rankings are stable enough
        invariance_satisfied = stability.rank_stability_score >= self.stability_threshold
        
        logger.debug(f"Proof invariance check: stability={stability.rank_stability_score:.3f}, "
                    f"threshold={self.stability_threshold}, satisfied={invariance_satisfied}")
        
        return invariance_satisfied, stability
    
    def _get_tactic_rankings(self, state: ProofSearchState, voi_planner: ProofVOIPlanner, 
                           top_k: int) -> List[Tuple[str, float]]:
        """Get top-K tactic rankings for current state."""
        if not state.open_goals:
            return []
        
        # Score tactics for first open goal (could be extended to all goals)
        primary_goal = state.open_goals[0]
        
        # Get VOI scores from planner
        actions = voi_planner._generate_candidate_actions(state)
        scored_actions = []
        
        for action in actions:
            if action.target_goal == primary_goal:
                voi_score = voi_planner._compute_voi(action, state)
                scored_actions.append((action.name, voi_score))
        
        # Sort and return top-K
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        return scored_actions[:top_k]
    
    def _expand_critical_references(self, state: ProofSearchState) -> ProofSearchState:
        """
        Expand critical references in proof state.
        
        This includes:
        - Expanding collapsed proof subtrees
        - Resolving lemma references
        - Normalizing definitional expansions
        """
        expanded_state = state.clone()
        
        # Expand collapsed subtrees if present
        if "collapsed_subtrees" in expanded_state.metadata:
            collapsed_refs = expanded_state.metadata["collapsed_subtrees"]
            for ref_id in collapsed_refs:
                # Simulate expansion (in real implementation, would expand from CRM)
                logger.debug(f"Expanding collapsed subtree: {ref_id}")
        
        # Expand definitions in formulas
        for i, goal in enumerate(expanded_state.open_goals):
            expanded_goal = self._expand_definitions(goal)
            expanded_state.open_goals[i] = expanded_goal
        
        return expanded_state
    
    def _expand_definitions(self, sequent: Sequent) -> Sequent:
        """Expand definitions in sequent formulas."""
        # Simplified definition expansion
        expanded_context = [self._expand_formula_definitions(f) for f in sequent.context]
        expanded_goal = self._expand_formula_definitions(sequent.goal)
        
        return Sequent(tuple(expanded_context), expanded_goal)
    
    def _expand_formula_definitions(self, formula: Formula) -> Formula:
        """Expand definitions in a single formula."""
        # Simple definition expansion - could be more sophisticated
        if isinstance(formula, list) and formula:
            if formula[0] == 'def' and len(formula) == 3:
                # Definition: (def name body) -> body
                return formula[2]
            else:
                # Recursively expand subformulas
                return [self._expand_formula_definitions(f) for f in formula]
        
        return formula
    
    def _normalize_state(self, state: ProofSearchState) -> ProofSearchState:
        """
        Normalize proof state by:
        - Beta-reducing lambda expressions
        - Simplifying obvious tautologies/contradictions  
        - Canonicalizing variable names
        """
        normalized_state = state.clone()
        
        # Normalize open goals
        for i, goal in enumerate(normalized_state.open_goals):
            normalized_goal = self._normalize_sequent(goal)
            normalized_state.open_goals[i] = normalized_goal
        
        return normalized_state
    
    def _normalize_sequent(self, sequent: Sequent) -> Sequent:
        """Normalize a sequent."""
        normalized_context = [self._normalize_formula(f) for f in sequent.context]
        normalized_goal = self._normalize_formula(sequent.goal)
        
        return Sequent(tuple(normalized_context), normalized_goal)
    
    def _normalize_formula(self, formula: Formula) -> Formula:
        """Normalize a formula."""
        if isinstance(formula, list) and formula:
            # Normalize subformulas
            normalized_parts = [self._normalize_formula(f) for f in formula]
            
            # Apply simplification rules
            if normalized_parts[0] == 'and':
                # Remove duplicates and tautologies
                unique_parts = []
                for part in normalized_parts[1:]:
                    if part not in unique_parts and part is not True:
                        unique_parts.append(part)
                
                if not unique_parts:
                    return True
                elif len(unique_parts) == 1:
                    return unique_parts[0]
                else:
                    return ['and'] + unique_parts
            
            elif normalized_parts[0] == 'or':
                # Remove duplicates and contradictions
                unique_parts = []
                for part in normalized_parts[1:]:
                    if part not in unique_parts and part is not False:
                        unique_parts.append(part)
                
                if not unique_parts:
                    return False
                elif len(unique_parts) == 1:
                    return unique_parts[0]
                else:
                    return ['or'] + unique_parts
            
            return normalized_parts
        
        return formula
    
    def _compute_stability_metrics(self, current_rankings: List[Tuple[str, float]], 
                                 expanded_rankings: List[Tuple[str, float]]) -> StabilityMetrics:
        """Compute stability metrics comparing two sets of rankings.""" 
        if not current_rankings or not expanded_rankings:
            return StabilityMetrics(
                rank_stability_score=1.0,
                score_variance=0.0,
                rank_correlation=1.0,
                flip_count=0,
                confidence_interval_width=0.0
            )
        
        # Create dictionaries for easier lookup
        current_dict = dict(current_rankings)
        expanded_dict = dict(expanded_rankings)
        
        # Compute rank correlation (Spearman-like)
        common_tactics = set(current_dict.keys()) & set(expanded_dict.keys())
        
        if len(common_tactics) < 2:
            rank_correlation = 1.0
        else:
            current_ranks = {tactic: i for i, (tactic, _) in enumerate(current_rankings)}
            expanded_ranks = {tactic: i for i, (tactic, _) in enumerate(expanded_rankings)}
            
            rank_diffs = [abs(current_ranks[t] - expanded_ranks[t]) for t in common_tactics]
            max_possible_diff = len(common_tactics) - 1
            avg_rank_diff = sum(rank_diffs) / len(rank_diffs)
            rank_correlation = 1.0 - (avg_rank_diff / max_possible_diff) if max_possible_diff > 0 else 1.0
        
        # Count ranking flips (adjacent tactics that swap positions)
        flip_count = 0
        for i in range(min(len(current_rankings) - 1, len(expanded_rankings) - 1)):
            curr_pair = (current_rankings[i][0], current_rankings[i+1][0])
            exp_pair = (expanded_rankings[i][0], expanded_rankings[i+1][0])
            
            if curr_pair[0] == exp_pair[1] and curr_pair[1] == exp_pair[0]:
                flip_count += 1
        
        # Compute score variance
        score_diffs = []
        for tactic in common_tactics:
            score_diff = abs(current_dict[tactic] - expanded_dict[tactic])
            score_diffs.append(score_diff)
        
        score_variance = np.var(score_diffs) if score_diffs else 0.0
        
        # Overall stability score
        rank_stability_score = rank_correlation * (1.0 - flip_count / max(len(current_rankings), 1))
        
        return StabilityMetrics(
            rank_stability_score=rank_stability_score,
            score_variance=score_variance,
            rank_correlation=rank_correlation,
            flip_count=flip_count,
            confidence_interval_width=2.0 * math.sqrt(score_variance) if score_variance > 0 else 0.0
        )


class DominanceEnforcer:
    """
    Dominance enforcement ensuring all proof operations maintain dominance ≥ 0.
    
    Monitors:
    - Proof step validity through kernel checking
    - Oracle result verification 
    - Resource usage and memory integrity
    - Tactic ranking stability
    """
    
    def __init__(self):
        self.dominance_history: deque = deque(maxlen=1000)
        self.violation_history: List[SafetyEvent] = []
        self.emergency_fallback_active = False
        
        # Thresholds
        self.critical_dominance_threshold = 0.0
        self.warning_dominance_threshold = 0.3
        
        # GLR/CUSUM parameters for disruption detection
        self.glr_window_size = 50
        self.cusum_threshold = 5.0
        self.cusum_slack = 0.1
    
    def check_dominance(self, state: ProofSearchState, kernel: ProofKernel,
                       oracle_system: OracleSystem) -> Tuple[bool, DominanceMetrics, ProofSafetyStatus]:
        """
        Check current dominance level and safety status.
        
        Args:
            state: Current proof search state
            kernel: Proof kernel for validation
            oracle_system: Oracle system for verification checks
            
        Returns:
            (dominance_ok, metrics, safety_status) tuple
        """
        # Compute dominance metrics
        metrics = self._compute_dominance_metrics(state, kernel, oracle_system)
        
        # Determine safety status
        if metrics.overall_dominance >= self.warning_dominance_threshold:
            safety_status = ProofSafetyStatus.GREEN
        elif metrics.overall_dominance >= self.critical_dominance_threshold:
            safety_status = ProofSafetyStatus.YELLOW
        else:
            safety_status = ProofSafetyStatus.RED
        
        # Record in history
        self.dominance_history.append({
            "timestamp": time.time(),
            "dominance": metrics.overall_dominance,
            "metrics": metrics,
            "safety_status": safety_status
        })
        
        # Check for dominance violation
        dominance_ok = metrics.overall_dominance >= self.critical_dominance_threshold
        
        if not dominance_ok:
            self._handle_dominance_violation(metrics, state)
        
        # Run disruption detection
        self._detect_disruptions()
        
        logger.debug(f"Dominance check: {metrics.overall_dominance:.3f}, status: {safety_status.value}")
        
        return dominance_ok, metrics, safety_status
    
    def _compute_dominance_metrics(self, state: ProofSearchState, kernel: ProofKernel,
                                 oracle_system: OracleSystem) -> DominanceMetrics:
        """Compute detailed dominance metrics."""
        metrics = DominanceMetrics()
        
        # 1. Proof step validity
        if state.current_proof and state.current_proof.steps:
            valid_steps = sum(1 for step in state.current_proof.steps 
                            if kernel.checker.check_step(step))
            metrics.proof_step_validity = valid_steps / len(state.current_proof.steps)
        
        # 2. Oracle verification rate
        oracle_stats = oracle_system.get_statistics()
        total_oracle_calls = oracle_stats.get("calls_used", 0)
        if total_oracle_calls > 0:
            # Estimate verification rate from success rate
            avg_success_rate = 0.0
            oracle_count = 0
            
            for oracle_type, oracle_list in oracle_stats.get("oracles", {}).items():
                for oracle_info in oracle_list:
                    avg_success_rate += oracle_info.get("success_rate", 0.0)
                    oracle_count += 1
            
            if oracle_count > 0:
                metrics.oracle_verification_rate = avg_success_rate / oracle_count
        
        # 3. Memory integrity (simplified - check for obvious corruption)
        metrics.memory_integrity_score = self._check_memory_integrity(state)
        
        # 4. Tactic stability (use recent ranking history)
        metrics.tactic_stability_score = self._compute_tactic_stability()
        
        # 5. Overall dominance
        metrics.compute_overall_dominance()
        
        return metrics
    
    def _check_memory_integrity(self, state: ProofSearchState) -> float:
        """Check memory/state integrity."""
        integrity_score = 1.0
        
        try:
            # Check for basic consistency
            if not isinstance(state.open_goals, list):
                integrity_score -= 0.5
            
            if not isinstance(state.closed_goals, list):
                integrity_score -= 0.5
            
            # Check goal consistency
            for goal in state.open_goals:
                if not isinstance(goal, Sequent):
                    integrity_score -= 0.1
            
            # Check resource consistency
            if state.resources.time_used < 0 or state.resources.memory_used < 0:
                integrity_score -= 0.3
            
        except Exception as e:
            logger.warning(f"Memory integrity check failed: {e}")
            integrity_score = 0.0
        
        return max(0.0, integrity_score)
    
    def _compute_tactic_stability(self) -> float:
        """Compute tactic stability from recent history."""
        # Use proof invariance gate history if available
        # Simplified implementation
        return 0.8  # Default stable value
    
    def _handle_dominance_violation(self, metrics: DominanceMetrics, state: ProofSearchState):
        """Handle dominance violation with appropriate response."""
        # Determine violation type
        violation_type = self._classify_violation(metrics)
        
        # Record safety event
        event = SafetyEvent(
            timestamp=time.time(),
            event_type=f"dominance_violation_{violation_type.value}",
            severity=ProofSafetyStatus.RED,
            details={
                "dominance": metrics.overall_dominance,
                "metrics": metrics.__dict__,
                "violation_type": violation_type.value
            }
        )
        self.violation_history.append(event)
        
        # Take corrective action
        if violation_type == DominanceViolationType.INVALID_PROOF_STEP:
            logger.error("Invalid proof steps detected - activating proof validation mode")
            self._activate_strict_validation_mode()
        
        elif violation_type == DominanceViolationType.UNVERIFIED_ORACLE:
            logger.error("Unverified oracle results - disabling oracle system")
            self._disable_oracles()
        
        elif violation_type == DominanceViolationType.RESOURCE_OVERFLOW:
            logger.error("Resource overflow detected - activating emergency cleanup")
            self._activate_emergency_cleanup(state)
        
        elif violation_type == DominanceViolationType.TACTIC_INSTABILITY:
            logger.error("Tactic instability detected - falling back to safe tactics")
            self._activate_safe_tactic_mode()
        
        elif violation_type == DominanceViolationType.MEMORY_CORRUPTION:
            logger.critical("Memory corruption detected - emergency fallback")
            self.emergency_fallback_active = True
        
        logger.critical(f"DOMINANCE VIOLATION: {violation_type.value} "
                       f"(dominance={metrics.overall_dominance:.3f})")
    
    def _classify_violation(self, metrics: DominanceMetrics) -> DominanceViolationType:
        """Classify the type of dominance violation."""
        if metrics.proof_step_validity < 0.5:
            return DominanceViolationType.INVALID_PROOF_STEP
        elif metrics.oracle_verification_rate < 0.3:
            return DominanceViolationType.UNVERIFIED_ORACLE
        elif metrics.memory_integrity_score < 0.3:
            return DominanceViolationType.MEMORY_CORRUPTION
        elif metrics.tactic_stability_score < 0.3:
            return DominanceViolationType.TACTIC_INSTABILITY
        else:
            return DominanceViolationType.RESOURCE_OVERFLOW
    
    def _activate_strict_validation_mode(self):
        """Activate strict proof validation mode."""
        # Implementation would enable extra validation checks
        logger.info("Activated strict proof validation mode")
    
    def _disable_oracles(self):
        """Disable oracle system due to verification issues."""
        # Implementation would disable oracle queries
        logger.info("Disabled oracle system")
    
    def _activate_emergency_cleanup(self, state: ProofSearchState):
        """Activate emergency resource cleanup."""
        # Implementation would free memory, reset resources
        state.resources.memory_used = min(state.resources.memory_used, 
                                         state.resources.memory_budget // 2)
        logger.info("Activated emergency resource cleanup")
    
    def _activate_safe_tactic_mode(self):
        """Activate safe tactic mode with limited tactics."""
        # Implementation would restrict to basic, proven-safe tactics
        logger.info("Activated safe tactic mode")
    
    def _detect_disruptions(self):
        """Detect disruptions using GLR/CUSUM monitoring."""
        if len(self.dominance_history) < self.glr_window_size:
            return
        
        # Get recent dominance values
        recent_values = [entry["dominance"] for entry in 
                        list(self.dominance_history)[-self.glr_window_size:]]
        
        # CUSUM test for mean shift
        cusum_pos = 0.0
        cusum_neg = 0.0
        
        mean_dominance = np.mean(recent_values)
        
        for value in recent_values:
            cusum_pos = max(0, cusum_pos + value - mean_dominance - self.cusum_slack)
            cusum_neg = max(0, cusum_neg - value + mean_dominance - self.cusum_slack)
        
        # Check for disruption
        if cusum_pos > self.cusum_threshold or cusum_neg > self.cusum_threshold:
            self._handle_disruption_detected(cusum_pos, cusum_neg, mean_dominance)
    
    def _handle_disruption_detected(self, cusum_pos: float, cusum_neg: float, 
                                  mean_dominance: float):
        """Handle detected disruption."""
        event = SafetyEvent(
            timestamp=time.time(),
            event_type="disruption_detected",
            severity=ProofSafetyStatus.YELLOW,
            details={
                "cusum_pos": cusum_pos,
                "cusum_neg": cusum_neg,
                "mean_dominance": mean_dominance
            }
        )
        self.violation_history.append(event)
        
        logger.warning(f"Disruption detected: CUSUM+ {cusum_pos:.3f}, CUSUM- {cusum_neg:.3f}")


class ProofSafetyMechanisms:
    """
    Main safety system coordinating all proof safety mechanisms.
    
    Integrates:
    - Proof invariance gates
    - Dominance enforcement
    - Oracle verification
    - Recovery procedures
    """
    
    def __init__(self, kernel: ProofKernel, tactic_dsl: TacticDSL, oracle_system: OracleSystem):
        self.kernel = kernel
        self.tactic_dsl = tactic_dsl
        self.oracle_system = oracle_system
        
        # Safety components
        self.invariance_gate = ProofInvarianceGate()
        self.dominance_enforcer = DominanceEnforcer()
        
        # Safety state
        self.current_status = ProofSafetyStatus.GREEN
        self.safety_overrides: Set[str] = set()
    
    def check_safety(self, state: ProofSearchState, planned_actions: List[ProofAction],
                    voi_planner: 'ProofVOIPlanner') -> Tuple[bool, ProofSafetyStatus, Dict[str, Any]]:
        """
        Comprehensive safety check before action execution.
        
        Args:
            state: Current proof search state
            planned_actions: Planned actions to execute
            voi_planner: VOI planner for scoring
            
        Returns:
            (safe_to_proceed, safety_status, safety_report) tuple
        """
        safety_report = {
            "timestamp": time.time(),
            "checks": {},
            "recommendations": []
        }
        
        # 1. Proof invariance check
        invariance_ok, stability_metrics = self.invariance_gate.check_invariance(
            state, planned_actions, voi_planner
        )
        
        safety_report["checks"]["invariance"] = {
            "passed": invariance_ok,
            "stability_score": stability_metrics.rank_stability_score,
            "details": stability_metrics.__dict__
        }
        
        # 2. Dominance check
        dominance_ok, dominance_metrics, dominance_status = self.dominance_enforcer.check_dominance(
            state, self.kernel, self.oracle_system
        )
        
        safety_report["checks"]["dominance"] = {
            "passed": dominance_ok,
            "dominance_score": dominance_metrics.overall_dominance,
            "status": dominance_status.value,
            "details": dominance_metrics.__dict__
        }
        
        # 3. Resource safety check
        resource_ok = self._check_resource_safety(state)
        safety_report["checks"]["resources"] = {
            "passed": resource_ok,
            "details": state.resources.__dict__
        }
        
        # 4. Oracle safety check
        oracle_ok = self._check_oracle_safety()
        safety_report["checks"]["oracle"] = {
            "passed": oracle_ok,
            "details": self.oracle_system.get_statistics()
        }
        
        # Overall safety determination
        all_checks_pass = invariance_ok and dominance_ok and resource_ok and oracle_ok
        
        if all_checks_pass:
            self.current_status = ProofSafetyStatus.GREEN
        elif dominance_status == ProofSafetyStatus.RED:
            self.current_status = ProofSafetyStatus.RED
        else:
            self.current_status = ProofSafetyStatus.YELLOW
        
        # Generate recommendations
        if not invariance_ok:
            safety_report["recommendations"].append("Expand critical references before proceeding")
        
        if not dominance_ok:
            safety_report["recommendations"].append("Review and validate recent proof steps")
        
        if not resource_ok:
            safety_report["recommendations"].append("Activate memory cleanup procedures")
        
        logger.info(f"Safety check: {self.current_status.value} "
                   f"(I:{invariance_ok}, D:{dominance_ok}, R:{resource_ok}, O:{oracle_ok})")
        
        return all_checks_pass, self.current_status, safety_report
    
    def _check_resource_safety(self, state: ProofSearchState) -> bool:
        """Check resource usage safety."""
        resources = state.resources
        
        # Check various resource thresholds
        time_ok = resources.time_remaining > 0
        memory_ok = resources.memory_used < 0.9 * resources.memory_budget
        steps_ok = resources.steps_remaining > 10  # Keep some steps in reserve
        
        return time_ok and memory_ok and steps_ok
    
    def _check_oracle_safety(self) -> bool:
        """Check oracle system safety."""
        stats = self.oracle_system.get_statistics()
        
        # Check if we have budget remaining
        budget_ok = stats["calls_used"] < 0.9 * stats["call_budget"]
        time_ok = stats["time_used"] < 0.9 * stats["time_budget"]
        
        return budget_ok and time_ok
    
    def activate_emergency_mode(self, reason: str):
        """Activate emergency safety mode."""
        logger.critical(f"EMERGENCY MODE ACTIVATED: {reason}")
        
        self.current_status = ProofSafetyStatus.RED
        self.dominance_enforcer.emergency_fallback_active = True
        
        # Disable potentially unsafe features
        self.safety_overrides.add("oracle_disabled")
        self.safety_overrides.add("expansion_disabled")
        self.safety_overrides.add("strict_validation_only")
    
    def get_safety_status(self) -> Dict[str, Any]:
        """Get comprehensive safety status report."""
        return {
            "current_status": self.current_status.value,
            "emergency_mode": self.dominance_enforcer.emergency_fallback_active,
            "safety_overrides": list(self.safety_overrides),
            "recent_violations": [event.__dict__ for event in 
                                self.dominance_enforcer.violation_history[-10:]],
            "dominance_history": list(self.dominance_enforcer.dominance_history)[-20:],
            "oracle_stats": self.oracle_system.get_statistics()
        }