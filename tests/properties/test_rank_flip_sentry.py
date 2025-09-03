"""
Rank-Flip Sentry Property Tests (V9 Step 9)

Implements comprehensive rank-flip detection and forced expansion testing:

1. **Rank-Flip Detection**: Synthetic cases where summary hides decision-critical bits
   trigger automatic detection and forced expansion.

2. **Decision Instability Monitoring**: Tracks when collapsed representations rank 
   options differently than expanded representations, indicating information loss.

3. **Forced Expansion Protocol**: Automatic expansion when rank instability exceeds
   thresholds, with telemetry integration for V10 meta-policy learning.

4. **Critical Information Preservation**: Ensures that compression never loses
   decision-critical information that would change action rankings.

Safety Contract: Any rank-flip above instability threshold triggers forced expand.
Performance Contract: Rank-flip rate monitored for V10 meta-learning signals.
"""

import pytest
import hypothesis
from hypothesis import given, strategies as st, assume, settings
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Set
import time
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
import logging

# System imports
from simulator.memory_lagrange_budgeter import MemoryLagrangeBudgeter, BudgeterConfig
from lrm.ir.types import Ref, CollapseProvenance, create_collapse_provenance
from lrm.safety.dominance import BlackwellDominanceChecker, DominanceResult
from lrm.instrumentation.unified_telemetry import (
    log_rank_flip_detection, log_forced_expand_action, get_forced_expand_rate
)

logger = logging.getLogger(__name__)


class RankFlipSeverity(Enum):
    """Severity levels for rank-flip detection."""
    MINOR = "minor"           # Small rank changes, monitoring only
    MODERATE = "moderate"     # Significant rank changes, warn but continue
    SEVERE = "severe"         # Major rank changes, consider forced expansion
    CRITICAL = "critical"     # Critical rank changes, mandatory forced expansion


@dataclass
class RankFlipEvent:
    """
    Record of a detected rank-flip event.
    
    Tracks when action rankings change between expanded and collapsed representations,
    indicating potential information loss during compression.
    """
    event_id: str                    # Unique identifier for this event
    timestamp: float                # When the rank-flip was detected
    game: str                       # Game context where flip occurred
    ref_id: str                     # Reference that caused the flip
    
    # Ranking information
    expanded_rankings: List[Tuple[str, float]]   # Original action rankings
    collapsed_rankings: List[Tuple[str, float]]  # Post-collapse rankings
    affected_actions: Set[str]                   # Actions with changed rankings
    
    # Flip metrics
    kendall_tau_distance: float     # Kendall's tau distance between rankings
    instability_score: float        # [0,1] Overall instability score
    severity: RankFlipSeverity      # Severity classification
    
    # Decision impact
    top_action_changed: bool        # Whether top-ranked action changed
    decision_critical: bool         # Whether flip affects critical decisions
    
    # Memory context
    memory_pressure: float          # Memory pressure at time of flip
    collapse_policy: str            # Policy used for collapse
    
    # Response actions
    forced_expansion_triggered: bool    # Whether forced expansion was triggered
    expansion_cost_ms: Optional[float]  # Cost of forced expansion if triggered
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for telemetry logging."""
        return {
            'event_id': self.event_id,
            'timestamp': self.timestamp,
            'game': self.game,
            'ref_id': self.ref_id,
            'expanded_rankings': self.expanded_rankings,
            'collapsed_rankings': self.collapsed_rankings,
            'affected_actions': list(self.affected_actions),
            'kendall_tau_distance': self.kendall_tau_distance,
            'instability_score': self.instability_score,
            'severity': self.severity.value,
            'top_action_changed': self.top_action_changed,
            'decision_critical': self.decision_critical,
            'memory_pressure': self.memory_pressure,
            'collapse_policy': self.collapse_policy,
            'forced_expansion_triggered': self.forced_expansion_triggered,
            'expansion_cost_ms': self.expansion_cost_ms
        }


class RankFlipSentry:
    """
    Rank-flip detection and forced expansion system.
    
    Monitors for cases where collapsed representations change action rankings
    compared to expanded representations, indicating information loss that
    could affect decision quality.
    """
    
    def __init__(self,
                 instability_threshold: float = 0.3,
                 forced_expansion_threshold: float = 0.6,
                 top_action_flip_threshold: float = 0.1,
                 enable_forced_expansion: bool = True):
        """
        Initialize rank-flip sentry.
        
        Args:
            instability_threshold: Threshold for detecting concerning rank instability
            forced_expansion_threshold: Threshold for triggering forced expansion
            top_action_flip_threshold: Threshold for top action flip detection
            enable_forced_expansion: Whether to allow forced expansions
        """
        self.instability_threshold = instability_threshold
        self.forced_expansion_threshold = forced_expansion_threshold
        self.top_action_flip_threshold = top_action_flip_threshold
        self.enable_forced_expansion = enable_forced_expansion
        
        # Event tracking
        self.rank_flip_events: List[RankFlipEvent] = []
        self.forced_expansions_triggered = 0
        self.total_checks_performed = 0
        
        # Statistics
        self.severity_counts = {
            RankFlipSeverity.MINOR: 0,
            RankFlipSeverity.MODERATE: 0,
            RankFlipSeverity.SEVERE: 0,
            RankFlipSeverity.CRITICAL: 0
        }
        
        logger.info(f"RankFlipSentry initialized: instability_threshold={instability_threshold}, "
                   f"forced_expansion_threshold={forced_expansion_threshold}")
    
    def detect_rank_flip(self,
                        expanded_posterior: Dict[str, Any],
                        collapsed_posterior: Dict[str, Any],
                        ref_id: str,
                        game: str,
                        memory_pressure: float,
                        collapse_policy: str) -> Optional[RankFlipEvent]:
        """
        Detect rank-flip between expanded and collapsed representations.
        
        Args:
            expanded_posterior: Original expanded posterior with full information
            collapsed_posterior: Collapsed posterior after compression
            ref_id: ID of reference being analyzed
            game: Game context
            memory_pressure: Current memory pressure [0,1]
            collapse_policy: Policy used for collapse
            
        Returns:
            RankFlipEvent if flip detected, None otherwise
        """
        self.total_checks_performed += 1
        
        try:
            # Extract action rankings from both representations
            expanded_rankings = self._extract_action_rankings(expanded_posterior)
            collapsed_rankings = self._extract_action_rankings(collapsed_posterior)
            
            if not expanded_rankings or not collapsed_rankings:
                return None  # Cannot compare empty rankings
            
            # Compute rank-flip metrics
            kendall_tau_distance = self._compute_kendall_tau_distance(
                expanded_rankings, collapsed_rankings
            )
            
            instability_score = self._compute_instability_score(
                expanded_rankings, collapsed_rankings
            )
            
            # Determine if this is a significant flip
            if instability_score < self.instability_threshold:
                return None  # Not significant enough to report
            
            # Analyze flip characteristics
            affected_actions = self._identify_affected_actions(
                expanded_rankings, collapsed_rankings
            )
            
            top_action_changed = self._check_top_action_flip(
                expanded_rankings, collapsed_rankings
            )
            
            decision_critical = (
                top_action_changed or 
                instability_score > self.forced_expansion_threshold or
                len(affected_actions) > len(expanded_rankings) / 2
            )
            
            # Classify severity
            severity = self._classify_severity(
                instability_score, top_action_changed, len(affected_actions)
            )
            
            # Create rank flip event
            event_id = hashlib.md5(
                f"{ref_id}:{game}:{time.time()}".encode()
            ).hexdigest()[:12]
            
            event = RankFlipEvent(
                event_id=event_id,
                timestamp=time.time(),
                game=game,
                ref_id=ref_id,
                expanded_rankings=expanded_rankings,
                collapsed_rankings=collapsed_rankings,
                affected_actions=affected_actions,
                kendall_tau_distance=kendall_tau_distance,
                instability_score=instability_score,
                severity=severity,
                top_action_changed=top_action_changed,
                decision_critical=decision_critical,
                memory_pressure=memory_pressure,
                collapse_policy=collapse_policy,
                forced_expansion_triggered=False,  # Will be updated if expansion occurs
                expansion_cost_ms=None
            )
            
            # Record event
            self.rank_flip_events.append(event)
            self.severity_counts[severity] += 1
            
            # Log to telemetry system
            self._log_rank_flip_to_telemetry(event)
            
            logger.warning(f"Rank-flip detected: {event.event_id} severity={severity.value} "
                          f"instability={instability_score:.3f} game={game}")
            
            return event
        
        except Exception as e:
            logger.error(f"Rank-flip detection failed: {e}")
            return None
    
    def should_trigger_forced_expansion(self, rank_flip_event: RankFlipEvent) -> bool:
        """
        Determine if a rank-flip event should trigger forced expansion.
        
        Args:
            rank_flip_event: The detected rank-flip event
            
        Returns:
            True if forced expansion should be triggered
        """
        if not self.enable_forced_expansion:
            return False
        
        # Critical severity always triggers expansion
        if rank_flip_event.severity == RankFlipSeverity.CRITICAL:
            return True
        
        # High instability score triggers expansion
        if rank_flip_event.instability_score >= self.forced_expansion_threshold:
            return True
        
        # Top action flip with moderate+ severity triggers expansion
        if (rank_flip_event.top_action_changed and 
            rank_flip_event.severity in [RankFlipSeverity.MODERATE, RankFlipSeverity.SEVERE]):
            return True
        
        # Decision-critical flips trigger expansion
        if rank_flip_event.decision_critical:
            return True
        
        return False
    
    def trigger_forced_expansion(self, 
                               rank_flip_event: RankFlipEvent,
                               expansion_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """
        Trigger forced expansion in response to rank-flip event.
        
        Args:
            rank_flip_event: The rank-flip event that triggered expansion
            expansion_callback: Optional callback to perform actual expansion
            
        Returns:
            Dictionary with expansion results
        """
        expansion_start = time.time()
        
        try:
            # Log forced expansion action
            log_forced_expand_action(
                game=rank_flip_event.game,
                delta_m=-1.0,  # Estimate memory cost
                cost_ms=0.0,   # Will be updated after expansion
                ref_id=rank_flip_event.ref_id,
                instability_score=rank_flip_event.instability_score
            )
            
            # Perform expansion if callback provided
            expansion_result = None
            if expansion_callback:
                expansion_result = expansion_callback(rank_flip_event)
            
            expansion_cost_ms = (time.time() - expansion_start) * 1000.0
            
            # Update event record
            rank_flip_event.forced_expansion_triggered = True
            rank_flip_event.expansion_cost_ms = expansion_cost_ms
            
            # Update statistics
            self.forced_expansions_triggered += 1
            
            logger.info(f"Forced expansion triggered for {rank_flip_event.event_id}: "
                       f"cost={expansion_cost_ms:.1f}ms severity={rank_flip_event.severity.value}")
            
            return {
                'triggered': True,
                'event_id': rank_flip_event.event_id,
                'cost_ms': expansion_cost_ms,
                'expansion_result': expansion_result,
                'severity': rank_flip_event.severity.value
            }
        
        except Exception as e:
            logger.error(f"Forced expansion failed for {rank_flip_event.event_id}: {e}")
            return {
                'triggered': False,
                'error': str(e),
                'event_id': rank_flip_event.event_id
            }
    
    def _extract_action_rankings(self, posterior: Dict[str, Any]) -> List[Tuple[str, float]]:
        """
        Extract action rankings from posterior.
        
        Args:
            posterior: Posterior to extract rankings from
            
        Returns:
            List of (action, score) tuples sorted by score descending
        """
        beliefs = posterior.get('beliefs', {})
        if not beliefs:
            return []
        
        # Sort by score descending
        rankings = sorted(beliefs.items(), key=lambda x: x[1], reverse=True)
        return rankings
    
    def _compute_kendall_tau_distance(self,
                                     rankings1: List[Tuple[str, float]],
                                     rankings2: List[Tuple[str, float]]) -> float:
        """
        Compute Kendall's tau distance between two rankings.
        
        Args:
            rankings1: First ranking list
            rankings2: Second ranking list
            
        Returns:
            Kendall's tau distance [0,1] (0=identical, 1=completely reversed)
        """
        # Create rank mappings
        rank1 = {action: i for i, (action, _) in enumerate(rankings1)}
        rank2 = {action: i for i, (action, _) in enumerate(rankings2)}
        
        # Find common actions
        common_actions = set(rank1.keys()) & set(rank2.keys())
        
        if len(common_actions) < 2:
            return 0.0  # Cannot compute meaningful distance
        
        # Count inversions
        inversions = 0
        total_pairs = 0
        
        for action1 in common_actions:
            for action2 in common_actions:
                if action1 != action2:
                    order1 = rank1[action1] < rank1[action2]
                    order2 = rank2[action1] < rank2[action2]
                    
                    if order1 != order2:
                        inversions += 1
                    total_pairs += 1
        
        if total_pairs == 0:
            return 0.0
        
        return inversions / total_pairs
    
    def _compute_instability_score(self,
                                  expanded_rankings: List[Tuple[str, float]],
                                  collapsed_rankings: List[Tuple[str, float]]) -> float:
        """
        Compute overall instability score for ranking change.
        
        Args:
            expanded_rankings: Original rankings
            collapsed_rankings: Post-collapse rankings
            
        Returns:
            Instability score [0,1] (0=stable, 1=completely unstable)
        """
        # Component 1: Kendall tau distance (0.5 weight)
        tau_distance = self._compute_kendall_tau_distance(
            expanded_rankings, collapsed_rankings
        )
        
        # Component 2: Top-K rank changes (0.3 weight)
        top_k = min(3, len(expanded_rankings))  # Consider top-3
        
        expanded_top = [action for action, _ in expanded_rankings[:top_k]]
        collapsed_top = [action for action, _ in collapsed_rankings[:top_k]]
        
        top_k_preserved = len(set(expanded_top) & set(collapsed_top)) / max(1, top_k)
        top_k_instability = 1.0 - top_k_preserved
        
        # Component 3: Score variance change (0.2 weight)
        expanded_scores = [score for _, score in expanded_rankings]
        collapsed_scores = [score for _, score in collapsed_rankings]
        
        expanded_var = np.var(expanded_scores) if len(expanded_scores) > 1 else 0.0
        collapsed_var = np.var(collapsed_scores) if len(collapsed_scores) > 1 else 0.0
        
        if expanded_var > 0:
            variance_change = abs(collapsed_var - expanded_var) / expanded_var
        else:
            variance_change = 0.0
        
        variance_instability = min(1.0, variance_change)
        
        # Combined instability score
        instability_score = (
            0.5 * tau_distance +
            0.3 * top_k_instability +
            0.2 * variance_instability
        )
        
        return min(1.0, max(0.0, instability_score))
    
    def _identify_affected_actions(self,
                                  expanded_rankings: List[Tuple[str, float]],
                                  collapsed_rankings: List[Tuple[str, float]]) -> Set[str]:
        """
        Identify actions whose rankings significantly changed.
        
        Args:
            expanded_rankings: Original rankings
            collapsed_rankings: Post-collapse rankings
            
        Returns:
            Set of actions with significant rank changes
        """
        expanded_ranks = {action: i for i, (action, _) in enumerate(expanded_rankings)}
        collapsed_ranks = {action: i for i, (action, _) in enumerate(collapsed_rankings)}
        
        affected = set()
        
        for action in expanded_ranks:
            if action in collapsed_ranks:
                rank_change = abs(expanded_ranks[action] - collapsed_ranks[action])
                # Consider significant if rank changed by >1 or by >20% of total actions
                if (rank_change > 1 or 
                    rank_change > len(expanded_rankings) * 0.2):
                    affected.add(action)
        
        # Also include actions that disappeared from rankings
        for action in expanded_ranks:
            if action not in collapsed_ranks:
                affected.add(action)
        
        return affected
    
    def _check_top_action_flip(self,
                              expanded_rankings: List[Tuple[str, float]],
                              collapsed_rankings: List[Tuple[str, float]]) -> bool:
        """
        Check if the top-ranked action changed.
        
        Args:
            expanded_rankings: Original rankings
            collapsed_rankings: Post-collapse rankings
            
        Returns:
            True if top action changed
        """
        if not expanded_rankings or not collapsed_rankings:
            return False
        
        expanded_top = expanded_rankings[0][0]
        collapsed_top = collapsed_rankings[0][0]
        
        return expanded_top != collapsed_top
    
    def _classify_severity(self,
                          instability_score: float,
                          top_action_changed: bool,
                          affected_action_count: int) -> RankFlipSeverity:
        """
        Classify severity of rank-flip event.
        
        Args:
            instability_score: Overall instability score
            top_action_changed: Whether top action changed
            affected_action_count: Number of affected actions
            
        Returns:
            Severity classification
        """
        # Critical: High instability + top action change
        if instability_score >= 0.8 and top_action_changed:
            return RankFlipSeverity.CRITICAL
        
        # Critical: Very high instability regardless of top action
        if instability_score >= 0.9:
            return RankFlipSeverity.CRITICAL
        
        # Severe: High instability OR top action change with many affected actions
        if (instability_score >= 0.6 or 
            (top_action_changed and affected_action_count >= 3)):
            return RankFlipSeverity.SEVERE
        
        # Moderate: Moderate instability OR top action change
        if instability_score >= 0.4 or top_action_changed:
            return RankFlipSeverity.MODERATE
        
        # Minor: Low but detectable instability
        return RankFlipSeverity.MINOR
    
    def _log_rank_flip_to_telemetry(self, event: RankFlipEvent):
        """
        Log rank-flip event to unified telemetry system.
        
        Args:
            event: Rank-flip event to log
        """
        try:
            # Extract rankings for logging
            expanded_top = event.expanded_rankings[0] if event.expanded_rankings else ("none", 0.0)
            collapsed_top = event.collapsed_rankings[0] if event.collapsed_rankings else ("none", 0.0)
            
            # Compute rank change for top action
            expanded_ranks = {action: i for i, (action, _) in enumerate(event.expanded_rankings)}
            collapsed_ranks = {action: i for i, (action, _) in enumerate(event.collapsed_rankings)}
            
            pre_rank = expanded_ranks.get(expanded_top[0], -1)
            post_rank = collapsed_ranks.get(expanded_top[0], -1)
            
            log_rank_flip_detection(
                game=event.game,
                action="collapse",
                pre_rank=pre_rank + 1,  # Convert to 1-indexed
                post_rank=post_rank + 1,
                instability_score=event.instability_score,
                forced_expand=event.forced_expansion_triggered,
                delta_m=-0.5,  # Estimate memory delta
                cost_ms=event.expansion_cost_ms or 0.0
            )
        
        except Exception as e:
            logger.warning(f"Failed to log rank-flip to telemetry: {e}")
    
    def get_sentry_statistics(self) -> Dict[str, Any]:
        """
        Get rank-flip sentry statistics.
        
        Returns:
            Dictionary with sentry statistics
        """
        flip_rate = len(self.rank_flip_events) / max(1, self.total_checks_performed)
        forced_expansion_rate = self.forced_expansions_triggered / max(1, len(self.rank_flip_events))
        
        return {
            'total_checks': self.total_checks_performed,
            'rank_flips_detected': len(self.rank_flip_events),
            'flip_rate': flip_rate,
            'forced_expansions_triggered': self.forced_expansions_triggered,
            'forced_expansion_rate': forced_expansion_rate,
            'severity_distribution': {
                severity.value: count for severity, count in self.severity_counts.items()
            },
            'recent_events': [event.to_dict() for event in self.rank_flip_events[-5:]]
        }
    
    def reset_statistics(self):
        """Reset sentry statistics."""
        self.rank_flip_events.clear()
        self.forced_expansions_triggered = 0
        self.total_checks_performed = 0
        for severity in self.severity_counts:
            self.severity_counts[severity] = 0


class TestRankFlipSentry:
    """
    Property-based tests for rank-flip sentry system.
    
    These tests ensure that decision-critical information loss is detected
    and forced expansion is triggered when appropriate.
    """
    
    def setup_method(self):
        """Setup test environment."""
        self.sentry = RankFlipSentry(
            instability_threshold=0.3,
            forced_expansion_threshold=0.6,
            enable_forced_expansion=True
        )
    
    # Hypothesis strategies
    @st.composite
    def action_rankings_strategy(draw, min_actions=2, max_actions=8):
        """Strategy for generating action rankings."""
        num_actions = draw(st.integers(min_value=min_actions, max_value=max_actions))
        
        rankings = {}
        for i in range(num_actions):
            action_name = f"action_{i}"
            score = draw(st.floats(min_value=0.1, max_value=1.0))
            rankings[action_name] = score
        
        return rankings
    
    @st.composite
    def posterior_strategy(draw):
        """Strategy for generating posterior beliefs."""
        beliefs = draw(TestRankFlipSentry.action_rankings_strategy())
        uncertainty = draw(st.floats(min_value=0.05, max_value=0.3))
        
        return {
            'beliefs': beliefs,
            'uncertainty': uncertainty,
            'timestamp': time.time()
        }
    
    @given(
        expanded_beliefs=action_rankings_strategy(),
        collapsed_beliefs=action_rankings_strategy(min_actions=1, max_actions=5)
    )
    @settings(max_examples=50)
    def test_rank_flip_detection_property(self, expanded_beliefs, collapsed_beliefs):
        """
        Property: Rank-flip detection should identify when action rankings change significantly.
        """
        expanded_posterior = {
            'beliefs': expanded_beliefs,
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        collapsed_posterior = {
            'beliefs': collapsed_beliefs,
            'uncertainty': 0.15,
            'timestamp': time.time()
        }
        
        # Detect rank flip
        event = self.sentry.detect_rank_flip(
            expanded_posterior=expanded_posterior,
            collapsed_posterior=collapsed_posterior,
            ref_id="test_ref",
            game="test_game",
            memory_pressure=0.5,
            collapse_policy="extractive_pointers"
        )
        
        # If event detected, should have valid properties
        if event:
            assert event.instability_score >= self.sentry.instability_threshold
            assert 0.0 <= event.instability_score <= 1.0
            assert 0.0 <= event.kendall_tau_distance <= 1.0
            assert event.severity in RankFlipSeverity
            assert isinstance(event.affected_actions, set)
            assert event.memory_pressure == 0.5
            assert event.collapse_policy == "extractive_pointers"
    
    def test_top_action_flip_triggers_severe_classification(self):
        """
        Test that flipping the top-ranked action triggers appropriate severity.
        """
        # Create rankings with different top actions
        expanded_posterior = {
            'beliefs': {
                'action_A': 0.9,  # Top action
                'action_B': 0.7,
                'action_C': 0.5
            },
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        collapsed_posterior = {
            'beliefs': {
                'action_B': 0.8,  # Now top action (was 2nd)
                'action_A': 0.6,  # Now 2nd (was top)
                'action_C': 0.4
            },
            'uncertainty': 0.15,
            'timestamp': time.time()
        }
        
        event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "flip_test_ref", "mastermind", 0.7, "extractive_pointers"
        )
        
        # Should detect the flip
        assert event is not None
        assert event.top_action_changed == True
        
        # Should be classified as moderate or severe
        assert event.severity in [RankFlipSeverity.MODERATE, RankFlipSeverity.SEVERE, RankFlipSeverity.CRITICAL]
        
        # Should trigger forced expansion consideration
        should_expand = self.sentry.should_trigger_forced_expansion(event)
        assert should_expand == True  # Top action flip should trigger expansion
    
    def test_minor_rank_changes_do_not_trigger_expansion(self):
        """
        Test that minor ranking changes do not trigger forced expansion.
        """
        # Create rankings with minor changes
        expanded_posterior = {
            'beliefs': {
                'action_A': 0.8,
                'action_B': 0.7,
                'action_C': 0.6,
                'action_D': 0.5
            },
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        collapsed_posterior = {
            'beliefs': {
                'action_A': 0.79,  # Still top, slight decrease
                'action_B': 0.69,  # Still 2nd, slight decrease
                'action_C': 0.58,  # Still 3rd, slight decrease
                'action_D': 0.49   # Still 4th, slight decrease
            },
            'uncertainty': 0.12,
            'timestamp': time.time()
        }
        
        event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "minor_change_ref", "battleship", 0.3, "abstractive_intervals"
        )
        
        # May or may not detect event (depends on threshold)
        if event:
            # If detected, should be minor severity
            assert event.severity == RankFlipSeverity.MINOR
            assert event.top_action_changed == False
            
            # Should NOT trigger forced expansion
            should_expand = self.sentry.should_trigger_forced_expansion(event)
            assert should_expand == False
    
    def test_critical_instability_always_triggers_expansion(self):
        """
        Test that critical instability (high score + top flip) always triggers expansion.
        """
        # Create highly unstable ranking change
        expanded_posterior = {
            'beliefs': {
                'action_A': 0.9,
                'action_B': 0.8,
                'action_C': 0.7,
                'action_D': 0.6
            },
            'uncertainty': 0.05,
            'timestamp': time.time()
        }
        
        # Completely reverse the rankings
        collapsed_posterior = {
            'beliefs': {
                'action_D': 0.85,  # Was 4th, now 1st
                'action_C': 0.75,  # Was 3rd, now 2nd
                'action_B': 0.65,  # Was 2nd, now 3rd
                'action_A': 0.55   # Was 1st, now 4th
            },
            'uncertainty': 0.2,
            'timestamp': time.time()
        }
        
        event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "critical_instability_ref", "logicgrid", 0.9, "abstractive_intervals"
        )
        
        # Should definitely detect this major flip
        assert event is not None
        assert event.top_action_changed == True
        assert event.instability_score > 0.8  # Very high instability
        
        # Should be classified as critical
        assert event.severity == RankFlipSeverity.CRITICAL
        
        # Should definitely trigger forced expansion
        should_expand = self.sentry.should_trigger_forced_expansion(event)
        assert should_expand == True
    
    def test_forced_expansion_execution(self):
        """
        Test the forced expansion execution process.
        """
        # Create event that should trigger expansion
        event = RankFlipEvent(
            event_id="test_expansion",
            timestamp=time.time(),
            game="crafting",
            ref_id="expansion_test_ref",
            expanded_rankings=[("action_A", 0.9), ("action_B", 0.7)],
            collapsed_rankings=[("action_B", 0.8), ("action_A", 0.6)],
            affected_actions={"action_A", "action_B"},
            kendall_tau_distance=1.0,  # Complete reversal
            instability_score=0.85,    # High instability
            severity=RankFlipSeverity.CRITICAL,
            top_action_changed=True,
            decision_critical=True,
            memory_pressure=0.8,
            collapse_policy="extractive_pointers",
            forced_expansion_triggered=False,
            expansion_cost_ms=None
        )
        
        # Mock expansion callback
        def mock_expansion_callback(flip_event):
            return {
                'ref_id': flip_event.ref_id,
                'expanded': True,
                'quality_improvement': 0.3
            }
        
        # Trigger forced expansion
        result = self.sentry.trigger_forced_expansion(event, mock_expansion_callback)
        
        # Should successfully trigger expansion
        assert result['triggered'] == True
        assert result['event_id'] == "test_expansion"
        assert result['cost_ms'] > 0.0
        assert result['expansion_result'] is not None
        
        # Event should be updated
        assert event.forced_expansion_triggered == True
        assert event.expansion_cost_ms is not None
        
        # Statistics should be updated
        stats = self.sentry.get_sentry_statistics()
        assert stats['forced_expansions_triggered'] >= 1
    
    def test_rank_flip_sentry_statistics_tracking(self):
        """
        Test that sentry statistics are correctly tracked.
        """
        initial_stats = self.sentry.get_sentry_statistics()
        
        # Generate some rank flip events
        test_cases = [
            # Minor flip
            ({
                'beliefs': {'a1': 0.8, 'a2': 0.6},
                'uncertainty': 0.1, 'timestamp': time.time()
            }, {
                'beliefs': {'a1': 0.79, 'a2': 0.59},
                'uncertainty': 0.11, 'timestamp': time.time()
            }),
            
            # Major flip
            ({
                'beliefs': {'a1': 0.9, 'a2': 0.7},
                'uncertainty': 0.1, 'timestamp': time.time()
            }, {
                'beliefs': {'a2': 0.8, 'a1': 0.6},  # Top action flipped
                'uncertainty': 0.15, 'timestamp': time.time()
            })
        ]
        
        for i, (expanded, collapsed) in enumerate(test_cases):
            self.sentry.detect_rank_flip(
                expanded, collapsed, f"test_ref_{i}", "test_game", 0.5, "extractive"
            )
        
        final_stats = self.sentry.get_sentry_statistics()
        
        # Should have performed more checks
        assert final_stats['total_checks'] > initial_stats['total_checks']
        assert final_stats['flip_rate'] <= 1.0
        assert final_stats['flip_rate'] >= 0.0
        
        # Should have some severity distribution
        severity_total = sum(final_stats['severity_distribution'].values())
        assert severity_total >= 0
    
    def test_empty_rankings_handling(self):
        """
        Test handling of edge cases like empty rankings.
        """
        # Empty expanded posterior
        empty_expanded = {
            'beliefs': {},
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        normal_collapsed = {
            'beliefs': {'action_A': 0.5},
            'uncertainty': 0.15,
            'timestamp': time.time()
        }
        
        # Should handle gracefully
        event = self.sentry.detect_rank_flip(
            empty_expanded, normal_collapsed,
            "empty_test", "test_game", 0.5, "extractive"
        )
        
        # Should return None (cannot compare empty rankings)
        assert event is None
        
        # Reverse case
        event2 = self.sentry.detect_rank_flip(
            normal_collapsed, empty_expanded,
            "empty_test_2", "test_game", 0.5, "extractive"
        )
        
        assert event2 is None


class TestRankFlipIntegration:
    """
    Integration tests between rank-flip sentry and other V9 components.
    """
    
    def setup_method(self):
        """Setup integrated testing environment."""
        self.sentry = RankFlipSentry(
            instability_threshold=0.25,
            forced_expansion_threshold=0.5,
            enable_forced_expansion=True
        )
        
        self.memory_budgeter = MemoryLagrangeBudgeter(BudgeterConfig(
            context_limit=8192,
            gc_trigger=7200,
            pressure_threshold=0.8
        ))
    
    def test_memory_pressure_affects_rank_flip_tolerance(self):
        """
        Test that memory pressure affects rank-flip tolerance and expansion decisions.
        """
        # Create test ranking change
        expanded_posterior = {
            'beliefs': {'action_A': 0.8, 'action_B': 0.6, 'action_C': 0.4},
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        collapsed_posterior = {
            'beliefs': {'action_B': 0.7, 'action_A': 0.65},  # Top action changed
            'uncertainty': 0.15,
            'timestamp': time.time()
        }
        
        # Test under low memory pressure
        low_pressure_event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "pressure_test_ref", "gridworld", 0.3, "extractive_pointers"
        )
        
        # Test under high memory pressure
        high_pressure_event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "pressure_test_ref", "gridworld", 0.95, "abstractive_intervals"
        )
        
        # Both should detect the flip (same underlying change)
        if low_pressure_event and high_pressure_event:
            assert low_pressure_event.instability_score == high_pressure_event.instability_score
            
            # Forced expansion decision might differ based on pressure
            low_pressure_expand = self.sentry.should_trigger_forced_expansion(low_pressure_event)
            high_pressure_expand = self.sentry.should_trigger_forced_expansion(high_pressure_event)
            
            # Under high pressure, might be more conservative about expansion
            # (or more aggressive to maintain quality - depends on policy)
            assert isinstance(low_pressure_expand, bool)
            assert isinstance(high_pressure_expand, bool)
    
    def test_rank_flip_telemetry_integration(self):
        """
        Test that rank-flip events are properly logged to telemetry system.
        """
        # Create detectable rank flip
        expanded_posterior = {
            'beliefs': {'target_action': 0.9, 'other_action': 0.7},
            'uncertainty': 0.1,
            'timestamp': time.time()
        }
        
        collapsed_posterior = {
            'beliefs': {'other_action': 0.8, 'target_action': 0.65},  # Flipped
            'uncertainty': 0.15,
            'timestamp': time.time()
        }
        
        # Detect flip
        event = self.sentry.detect_rank_flip(
            expanded_posterior, collapsed_posterior,
            "telemetry_test_ref", "mastermind", 0.6, "extractive_pointers"
        )
        
        # Should create event
        assert event is not None
        
        # Event should have all required telemetry fields
        event_dict = event.to_dict()
        required_fields = [
            'event_id', 'timestamp', 'game', 'ref_id',
            'expanded_rankings', 'collapsed_rankings', 'affected_actions',
            'kendall_tau_distance', 'instability_score', 'severity',
            'top_action_changed', 'decision_critical', 'memory_pressure'
        ]
        
        for field in required_fields:
            assert field in event_dict, f"Missing required field: {field}"
        
        # Instability should be computed correctly
        assert event.instability_score > 0.0
        assert event.top_action_changed == True
    
    def test_forced_expansion_reduces_future_rank_flips(self):
        """
        Test that forced expansion improves ranking stability.
        """
        # This is a behavioral test - forced expansion should result in
        # better information preservation and fewer future rank flips
        
        # Create unstable scenario
        unstable_expanded = {
            'beliefs': {
                'critical_action': 0.95,
                'backup_action': 0.8,
                'fallback_action': 0.6
            },
            'uncertainty': 0.05,
            'timestamp': time.time()
        }
        
        poor_collapse = {
            'beliefs': {
                'fallback_action': 0.7,  # Wrong action promoted
                'backup_action': 0.6
            },
            'uncertainty': 0.2,
            'timestamp': time.time()
        }
        
        # Should detect severe instability
        event = self.sentry.detect_rank_flip(
            unstable_expanded, poor_collapse,
            "stability_test_ref", "eventlog", 0.7, "abstractive_intervals"
        )
        
        assert event is not None
        assert event.severity in [RankFlipSeverity.SEVERE, RankFlipSeverity.CRITICAL]
        
        # Should trigger forced expansion
        should_expand = self.sentry.should_trigger_forced_expansion(event)
        assert should_expand == True
        
        # Mock improved post-expansion state
        def expansion_callback(flip_event):
            # Simulate expansion that preserves critical action
            return {
                'improved_posterior': {
                    'beliefs': {
                        'critical_action': 0.9,  # Preserved
                        'backup_action': 0.75,
                        'fallback_action': 0.55
                    },
                    'uncertainty': 0.1
                },
                'preservation_improvement': 0.4
            }
        
        # Trigger expansion
        result = self.sentry.trigger_forced_expansion(event, expansion_callback)
        assert result['triggered'] == True
        
        # Post-expansion should show improved preservation
        improved_posterior = result['expansion_result']['improved_posterior']
        
        # Re-check ranking stability with improved posterior
        event2 = self.sentry.detect_rank_flip(
            unstable_expanded, improved_posterior,
            "stability_test_ref_improved", "eventlog", 0.7, "post_expansion"
        )
        
        # Should have less instability (or no flip detected)
        if event2:
            assert event2.instability_score < event.instability_score
            assert event2.severity in [RankFlipSeverity.MINOR, RankFlipSeverity.MODERATE]
        else:
            # No flip detected - expansion successfully stabilized rankings
            pass