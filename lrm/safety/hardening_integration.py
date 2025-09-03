"""
V9 Hardening Integration Module

Integrates all three hardening features with existing CRM workflow:

1. Rank-flip sentry metrics for decision instability detection
2. Collapse provenance tracking for correct risk computation
3. Dominance-under-CRM property validation

Provides unified interface for CRM planner to use hardening features seamlessly.
Per TODO.md: "teach the system when not to be clever" through meta-policy signals.

Integration Points:
- CRM planner: decision-critical expand triggering
- Unified telemetry: comprehensive hardening metrics
- Safety guards: enhanced dominance checking with provenance
- Property tests: automated CI validation
"""

import time
from typing import Dict, Any, List, Tuple, Optional, Callable, Union
from dataclasses import dataclass, asdict
import logging

from lrm.ir.types import (
    Ref, CollapseProvenance, create_collapse_provenance,
    get_risk_computation_posterior, validate_ref_garbling
)
from lrm.safety.dominance import BlackwellDominanceChecker, DominanceResult
from lrm.safety.rank_flip_detector import (
    RankFlipDetector, RankFlipEvent, decision_instability_check
)
from lrm.instrumentation.unified_telemetry import (
    get_unified_logger, log_rank_flip_detection, log_forced_expand_action,
    CRMActionType, GameType, ActionOutcome
)

logger = logging.getLogger(__name__)


@dataclass
class HardeningContext:
    """Context for hardening operations within CRM workflow."""
    game: str                           # Current game
    step: int                          # Decision step
    working_memory: List[Dict[str, Any]]  # Current working memory
    planner_state: Dict[str, Any]       # Planner state
    decision_path: List[str]            # Current decision path
    token_pressure: float              # Memory pressure (0-1)


@dataclass
class HardeningDecision:
    """Decision output from hardening analysis."""
    should_expand_refs: List[str]       # Refs requiring forced expansion
    rank_flips_detected: List[RankFlipEvent]  # Detected rank flip events
    dominance_violations: List[str]     # Actions with dominance violations
    risk_baselines: Dict[str, float]    # Risk baselines from provenance
    recommended_action: Optional[str]   # Recommended action after hardening
    confidence: float                   # Confidence in recommendation (0-1)


class HardeningIntegrator:
    """
    Integrates all V9 hardening features with CRM workflow.
    
    Provides unified interface for:
    - Decision instability detection via rank-flip sentry
    - Provenance-based risk computation
    - Dominance property validation
    - Meta-policy signal generation for V10
    """
    
    def __init__(self, 
                 instability_threshold: float = 0.3,
                 expand_threshold: float = 0.5,
                 dominance_confidence: float = 0.8):
        """
        Initialize hardening integrator.
        
        Args:
            instability_threshold: Threshold for rank flip detection
            expand_threshold: Threshold for forced expand triggering
            dominance_confidence: Confidence threshold for dominance checking
        """
        self.instability_threshold = instability_threshold
        self.expand_threshold = expand_threshold
        
        # Initialize components
        self.rank_flip_detector = RankFlipDetector(
            instability_threshold=instability_threshold,
            expand_threshold=expand_threshold
        )
        
        self.dominance_checker = BlackwellDominanceChecker(
            confidence_threshold=dominance_confidence
        )
        
        # Tracking
        self.hardening_decisions: List[HardeningDecision] = []
        self.provenance_cache: Dict[str, CollapseProvenance] = {}
        
        logger.info(f"HardeningIntegrator initialized with thresholds: "
                   f"instability={instability_threshold}, expand={expand_threshold}")
    
    def create_hardening_context(self,
                                game: str,
                                step: int,
                                working_memory: List[Dict[str, Any]], 
                                planner_state: Dict[str, Any],
                                decision_path: List[str],
                                token_pressure: float = 0.0) -> HardeningContext:
        """Create hardening context from CRM workflow state."""
        return HardeningContext(
            game=game,
            step=step,
            working_memory=working_memory,
            planner_state=planner_state,
            decision_path=decision_path,
            token_pressure=token_pressure
        )
    
    def analyze_collapse_candidates(self,
                                  context: HardeningContext,
                                  collapse_targets: List[Dict[str, Any]]) -> Dict[str, CollapseProvenance]:
        """
        Analyze collapse candidates and create provenance tracking.
        
        Args:
            context: Hardening context
            collapse_targets: Memory items being considered for collapse
            
        Returns:
            Dict mapping target IDs to collapse provenance
        """
        provenance_map = {}
        
        for target in collapse_targets:
            target_id = target.get('id', f"target_{len(provenance_map)}")
            
            # Extract original posterior from target
            original_posterior = {
                'beliefs': target.get('beliefs', {}),
                'uncertainty': target.get('uncertainty', context.planner_state.get('base_uncertainty', 0.1)),
                'timestamp': time.time(),
                'content': target.get('content', {}),
                'confidence': target.get('confidence', 0.5)
            }
            
            # Determine collapse policy based on pressure
            if context.token_pressure > 0.7:
                collapse_policy = 'abstractive_intervals'  # More aggressive under pressure
            else:
                collapse_policy = 'extractive_pointers'   # Safer default
            
            # Create decision context
            decision_context = {
                'step': context.step,
                'decision_path': context.decision_path,
                'pressure': context.token_pressure,
                'game': context.game,
                'planner_state': context.planner_state
            }
            
            # Generate garbling map witness
            garbling_map = f"sha256_{hash(str(original_posterior))}"
            
            # Create provenance
            provenance = create_collapse_provenance(
                original_posterior=original_posterior,
                collapse_policy=collapse_policy,
                decision_context=decision_context,
                garbling_map=garbling_map
            )
            
            provenance_map[target_id] = provenance
            self.provenance_cache[target_id] = provenance
            
            logger.debug(f"Created collapse provenance for {target_id} with policy {collapse_policy}")
        
        return provenance_map
    
    def compute_provenance_risk_baselines(self,
                                        refs_with_provenance: List[Ref],
                                        risk_function: Callable[[Dict[str, Any]], float]) -> Dict[str, float]:
        """
        Compute risk baselines using collapse provenance.
        
        Per TODO.md: "risk is always computed against the correct pre-garbling posterior"
        
        Args:
            refs_with_provenance: List of Ref nodes with provenance
            risk_function: Function to compute risk from belief state
            
        Returns:
            Dict mapping ref IDs to risk baselines
        """
        risk_baselines = {}
        
        for ref in refs_with_provenance:
            # Get correct posterior for risk computation
            risk_posterior = get_risk_computation_posterior(ref)
            
            # Compute risk baseline
            if ref.collapse_provenance is not None:
                risk_baseline = ref.collapse_provenance.compute_risk_baseline(risk_function)
            else:
                # Fallback computation
                risk_baseline = risk_function(risk_posterior)
            
            risk_baselines[ref.id] = risk_baseline
            
            logger.debug(f"Computed risk baseline {risk_baseline:.3f} for ref {ref.id}")
        
        return risk_baselines
    
    def detect_decision_instability(self,
                                  context: HardeningContext,
                                  action_candidates: List[Dict[str, Any]]) -> List[RankFlipEvent]:
        """
        Detect decision instability through rank-flip analysis.
        
        Implements TODO.md decision_instability function:
        "compare action ranks from (i) summary features vs (ii) one-step cached expansion"
        
        Args:
            context: Hardening context
            action_candidates: List of action candidates with scores
            
        Returns:
            List of detected rank flip events
        """
        detected_flips = []
        
        # Extract action rankings
        action_rankings = []
        ref_mapping = {}
        
        for idx, candidate in enumerate(action_candidates):
            action_id = candidate.get('id', f"action_{idx}")
            score = candidate.get('score', 0.0)
            rank = idx + 1  # Assume sorted by score
            
            action_rankings.append((action_id, rank, score))
            
            # Map to ref if action involves expanding a ref
            if candidate.get('type') == 'expand' and 'ref_id' in candidate:
                ref_mapping[action_id] = candidate['ref_id']
        
        # Monitor for rank flips
        detected_flips = self.rank_flip_detector.monitor_decision_path(
            action_rankings=action_rankings,
            decision_context={
                'game': context.game,
                'step': context.step,
                'pressure': context.token_pressure,
                'decision_path': context.decision_path
            },
            ref_mapping=ref_mapping
        )
        
        logger.info(f"Detected {len(detected_flips)} rank flip events at step {context.step}")
        
        return detected_flips
    
    def validate_dominance_properties(self,
                                    context: HardeningContext,
                                    proposed_actions: List[Dict[str, Any]]) -> List[str]:
        """
        Validate dominance properties for proposed actions.
        
        Per TODO.md: "Bake a 'dominance-under-CRM' property test into contracts"
        
        Args:
            context: Hardening context
            proposed_actions: Actions being validated
            
        Returns:
            List of action IDs with dominance violations
        """
        violations = []
        
        for action in proposed_actions:
            action_id = action.get('id', 'unknown')
            action_type = action.get('type', 'unknown')
            
            if action_type == 'expand':
                # Validate expand action dominance
                ref_id = action.get('ref_id')
                expanded_content = action.get('expanded_content', {})
                
                # Find ref in working memory
                ref_data = None
                for item in context.working_memory:
                    if item.get('type') == 'ref' and item.get('id') == ref_id:
                        ref_data = item
                        break
                
                if ref_data:
                    result, explanation = self.dominance_checker.check_expand_dominance(
                        context.planner_state,
                        context.working_memory,
                        ref_data,
                        expanded_content
                    )
                    
                    if result == DominanceResult.DOMINATED:
                        violations.append(action_id)
                        logger.warning(f"Dominance violation detected for action {action_id}: {explanation}")
                        
                        # Log violation to telemetry
                        get_unified_logger().log_crm_action(
                            game=context.game,
                            action=CRMActionType.EXPAND,
                            delta_m=action.get('delta_m', 0.0),
                            cost_ms=action.get('cost_ms', 0.0),
                            outcome=ActionOutcome.GUARD_BLOCKED,
                            guard=f"dominance_violation: {explanation}",
                            ref_id=ref_id
                        )
            
            elif action_type == 'query':
                # Validate query action dominance
                query_results = action.get('query_results', [])
                
                result, explanation = self.dominance_checker.check_query_dominance(
                    context.planner_state,
                    context.working_memory,
                    query_results
                )
                
                if result == DominanceResult.DOMINATED:
                    violations.append(action_id)
                    logger.warning(f"Query dominance violation for action {action_id}: {explanation}")
        
        return violations
    
    def generate_hardening_decision(self,
                                  context: HardeningContext,
                                  action_candidates: List[Dict[str, Any]],
                                  risk_function: Optional[Callable] = None) -> HardeningDecision:
        """
        Generate comprehensive hardening decision.
        
        Integrates all three hardening features:
        1. Rank-flip detection for forced expands
        2. Provenance-based risk computation
        3. Dominance property validation
        
        Args:
            context: Hardening context
            action_candidates: List of action candidates
            risk_function: Optional risk computation function
            
        Returns:
            HardeningDecision with recommendations
        """
        # 1. Detect rank flips
        rank_flips = self.detect_decision_instability(context, action_candidates)
        
        # 2. Identify forced expand candidates from rank flips
        forced_expand_refs = []
        for flip in rank_flips:
            if self.rank_flip_detector.should_force_expand(flip) and flip.ref_id:
                forced_expand_refs.append(flip.ref_id)
        
        # 3. Compute risk baselines from provenance
        risk_baselines = {}
        if risk_function:
            refs_in_memory = []
            for item in context.working_memory:
                if item.get('type') == 'ref' and 'collapse_provenance' in item:
                    # Reconstruct Ref object for risk computation
                    provenance = item['collapse_provenance']
                    ref = Ref(
                        id=item['id'],
                        type=item.get('ref_type', 'belief'),
                        summary=item.get('summary', {}),
                        cred=item.get('cred', [0.5, 0.8]),
                        wit=item.get('wit', ''),
                        collapse_provenance=provenance
                    )
                    refs_in_memory.append(ref)
            
            risk_baselines = self.compute_provenance_risk_baselines(refs_in_memory, risk_function)
        
        # 4. Validate dominance properties
        dominance_violations = self.validate_dominance_properties(context, action_candidates)
        
        # 5. Generate recommendation
        recommended_action = None
        confidence = 0.5
        
        if len(dominance_violations) == 0 and len(forced_expand_refs) == 0:
            # No hardening issues - proceed with top candidate
            if action_candidates:
                recommended_action = action_candidates[0].get('id')
                confidence = 0.8
        elif len(forced_expand_refs) > 0:
            # Force expand needed
            recommended_action = f"forced_expand_{forced_expand_refs[0]}"
            confidence = 0.9
        else:
            # Dominance violations - recommend safe fallback
            safe_candidates = [a for a in action_candidates if a.get('id') not in dominance_violations]
            if safe_candidates:
                recommended_action = safe_candidates[0].get('id')
                confidence = 0.6
        
        # Create decision
        decision = HardeningDecision(
            should_expand_refs=forced_expand_refs,
            rank_flips_detected=rank_flips,
            dominance_violations=dominance_violations,
            risk_baselines=risk_baselines,
            recommended_action=recommended_action,
            confidence=confidence
        )
        
        self.hardening_decisions.append(decision)
        
        logger.info(f"Generated hardening decision: expand {len(forced_expand_refs)} refs, "
                   f"{len(rank_flips)} rank flips, {len(dominance_violations)} violations")
        
        return decision
    
    def apply_hardening_decision(self,
                               context: HardeningContext,
                               decision: HardeningDecision) -> Dict[str, Any]:
        """
        Apply hardening decision to CRM workflow.
        
        Args:
            context: Hardening context
            decision: Hardening decision to apply
            
        Returns:
            Dict with application results and modified state
        """
        results = {
            'forced_expands_applied': 0,
            'actions_blocked': len(decision.dominance_violations),
            'rank_flips_handled': len(decision.rank_flips_detected),
            'modified_memory': context.working_memory.copy()
        }
        
        # Apply forced expands
        for ref_id in decision.should_expand_refs:
            # Find ref in memory
            for item in results['modified_memory']:
                if item.get('type') == 'ref' and item.get('id') == ref_id:
                    # Simulate expansion using provenance
                    if 'collapse_provenance' in item:
                        provenance = item['collapse_provenance']
                        # Replace ref with expanded content from provenance
                        expanded_item = {
                            'type': 'expanded_belief',
                            'content': provenance.original_posterior,
                            'source_ref': ref_id,
                            'forced_expand': True,
                            'instability_score': max(
                                [flip.instability_score for flip in decision.rank_flips_detected 
                                 if flip.ref_id == ref_id], default=0.0
                            )
                        }
                        results['modified_memory'].remove(item)
                        results['modified_memory'].append(expanded_item)
                        results['forced_expands_applied'] += 1
                        
                        # Log forced expand
                        log_forced_expand_action(
                            game=context.game,
                            delta_m=-0.5,  # Placeholder cost
                            cost_ms=100.0,  # Placeholder time
                            ref_id=ref_id,
                            instability_score=expanded_item['instability_score']
                        )
                        break
        
        return results
    
    def get_hardening_stats(self) -> Dict[str, Any]:
        """Get comprehensive hardening statistics."""
        if not self.hardening_decisions:
            return {
                'total_decisions': 0,
                'total_forced_expands': 0,
                'total_rank_flips': 0,
                'total_violations': 0
            }
        
        total_forced_expands = sum(len(d.should_expand_refs) for d in self.hardening_decisions)
        total_rank_flips = sum(len(d.rank_flips_detected) for d in self.hardening_decisions)
        total_violations = sum(len(d.dominance_violations) for d in self.hardening_decisions)
        
        return {
            'total_decisions': len(self.hardening_decisions),
            'total_forced_expands': total_forced_expands,
            'total_rank_flips': total_rank_flips,
            'total_violations': total_violations,
            'avg_confidence': sum(d.confidence for d in self.hardening_decisions) / len(self.hardening_decisions),
            'rank_flip_stats': self.rank_flip_detector.get_detection_stats(),
            'dominance_stats': self.dominance_checker.get_stats()
        }
    
    def reset_episode(self) -> None:
        """Reset state for new episode/game."""
        self.rank_flip_detector.reset_state()
        self.dominance_checker.reset_stats()
        self.hardening_decisions.clear()
        self.provenance_cache.clear()


# Factory and utility functions
def create_hardening_integrator(config: Optional[Dict[str, Any]] = None) -> HardeningIntegrator:
    """
    Factory function to create hardening integrator with configuration.
    
    Args:
        config: Optional configuration dict
        
    Returns:
        Configured HardeningIntegrator
    """
    if config is None:
        config = {}
    
    return HardeningIntegrator(
        instability_threshold=config.get('instability_threshold', 0.3),
        expand_threshold=config.get('expand_threshold', 0.5),
        dominance_confidence=config.get('dominance_confidence', 0.8)
    )


def simple_risk_function(belief_state: Dict[str, Any]) -> float:
    """
    Simple risk function for testing and fallback scenarios.
    
    Args:
        belief_state: Belief state dict
        
    Returns:
        Risk score (higher = more risky)
    """
    uncertainty = belief_state.get('uncertainty', 0.1)
    confidence = belief_state.get('confidence', 0.5)
    
    # Simple risk: uncertainty / confidence
    risk = uncertainty / max(confidence, 0.1)
    
    return min(risk, 10.0)  # Cap risk score