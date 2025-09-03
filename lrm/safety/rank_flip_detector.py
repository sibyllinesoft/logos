"""
V9 Hardening: Rank-Flip Detection System

Per TODO.md: "decision_instability(r, a) > δ or voi_expand(r) > ε: Bx = expand(r)"
Implements rank-flip sentry to detect when action rankings change between decision steps.

Provides signals for V10's meta-policy over collapse/expand - teach the system "when not to be clever".

Integration Points:
- CRM planner for decision-critical auto-expand
- Unified telemetry for rank-flip metrics  
- Blackwell dominance checker for expand validation
"""

import time
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass
from enum import Enum

from lrm.instrumentation.unified_telemetry import (
    log_rank_flip_detection, log_forced_expand_action,
    GameType, CRMActionType, ActionOutcome
)


class RankFlipSeverity(Enum):
    """Severity levels for rank flip detection."""
    LOW = "low"          # Minor rank change (within top 3)
    MEDIUM = "medium"    # Moderate rank change (3-5 positions)
    HIGH = "high"        # Major rank change (5+ positions)
    CRITICAL = "critical"  # Action dropped out of top choices entirely


@dataclass
class ActionRanking:
    """Action ranking at a specific decision point."""
    action_id: str
    rank: int                  # 1-based ranking (1 = best action)
    score: float              # Action score/utility
    timestamp: float          # When ranking was computed
    context: Dict[str, Any]   # Decision context


@dataclass  
class RankFlipEvent:
    """Detected rank flip event."""
    action_id: str
    ref_id: Optional[str]            # Associated ref if relevant
    pre_ranking: ActionRanking       # Ranking before flip
    post_ranking: ActionRanking      # Ranking after flip
    instability_score: float        # Instability metric (0-1)
    severity: RankFlipSeverity      # Event severity
    forced_expand: bool             # Whether this triggered forced expand
    game: str                       # Game context
    

class RankFlipDetector:
    """
    Detects decision instability through action rank changes.
    
    Implements the decision_instability function mentioned in TODO.md:
    "compare action ranks from (i) summary features vs (ii) one-step cached expansion"
    """
    
    def __init__(self, 
                 instability_threshold: float = 0.3,
                 rank_change_threshold: int = 2,
                 expand_threshold: float = 0.5):
        """
        Initialize rank flip detector.
        
        Args:
            instability_threshold: Minimum instability score to trigger detection
            rank_change_threshold: Minimum rank change to consider significant
            expand_threshold: Instability threshold for forced expand
        """
        self.instability_threshold = instability_threshold
        self.rank_change_threshold = rank_change_threshold
        self.expand_threshold = expand_threshold
        
        # Tracking state
        self.previous_rankings: Dict[str, ActionRanking] = {}
        self.flip_events: List[RankFlipEvent] = []
        self.forced_expands: int = 0
        self.detection_count: int = 0
    
    def compute_instability_score(self, 
                                 pre_rank: int, 
                                 post_rank: int,
                                 pre_score: float,
                                 post_score: float) -> float:
        """
        Compute decision instability score.
        
        Per TODO.md: "decision_instability can be a cheap surrogate: compare action ranks"
        
        Args:
            pre_rank: Action rank before change
            post_rank: Action rank after change  
            pre_score: Action score before change
            post_score: Action score after change
            
        Returns:
            Instability score between 0-1 (higher = more unstable)
        """
        # Rank change component (0-1)
        max_rank = max(pre_rank, post_rank)
        rank_instability = abs(post_rank - pre_rank) / max(max_rank, 1)
        
        # Score change component (0-1)
        max_score = max(abs(pre_score), abs(post_score), 0.001)  # Avoid div by zero
        score_instability = abs(post_score - pre_score) / max_score
        
        # Combined instability (weighted average)
        instability = 0.6 * rank_instability + 0.4 * score_instability
        
        return min(instability, 1.0)  # Cap at 1.0
    
    def classify_severity(self, instability_score: float, rank_change: int) -> RankFlipSeverity:
        """Classify rank flip severity based on instability and rank change."""
        if instability_score > 0.8 or rank_change > 8:
            return RankFlipSeverity.CRITICAL
        elif instability_score > 0.6 or rank_change > 5:
            return RankFlipSeverity.HIGH  
        elif instability_score > 0.4 or rank_change > 3:
            return RankFlipSeverity.MEDIUM
        else:
            return RankFlipSeverity.LOW
    
    def detect_rank_flip(self,
                        action_id: str,
                        current_rank: int, 
                        current_score: float,
                        context: Dict[str, Any],
                        ref_id: Optional[str] = None) -> Optional[RankFlipEvent]:
        """
        Detect rank flip for a specific action.
        
        Args:
            action_id: Unique identifier for the action
            current_rank: Current rank of the action
            current_score: Current score/utility of the action
            context: Decision context
            ref_id: Associated reference ID if relevant
            
        Returns:
            RankFlipEvent if flip detected, None otherwise
        """
        current_time = time.time()
        
        # Create current ranking
        current_ranking = ActionRanking(
            action_id=action_id,
            rank=current_rank,
            score=current_score,
            timestamp=current_time,
            context=context
        )
        
        # Check if we have previous ranking for this action
        if action_id in self.previous_rankings:
            prev_ranking = self.previous_rankings[action_id]
            
            # Compute instability
            instability = self.compute_instability_score(
                prev_ranking.rank, current_rank,
                prev_ranking.score, current_score
            )
            
            rank_change = abs(current_rank - prev_ranking.rank)
            
            # Check if this constitutes a significant flip
            if (instability >= self.instability_threshold and 
                rank_change >= self.rank_change_threshold):
                
                self.detection_count += 1
                severity = self.classify_severity(instability, rank_change)
                
                # Determine if this should trigger forced expand
                forced_expand = (instability >= self.expand_threshold and
                               ref_id is not None)
                
                if forced_expand:
                    self.forced_expands += 1
                
                # Create rank flip event
                flip_event = RankFlipEvent(
                    action_id=action_id,
                    ref_id=ref_id,
                    pre_ranking=prev_ranking,
                    post_ranking=current_ranking,
                    instability_score=instability,
                    severity=severity,
                    forced_expand=forced_expand,
                    game=context.get('game', 'unknown')
                )
                
                self.flip_events.append(flip_event)
                
                # Update previous ranking
                self.previous_rankings[action_id] = current_ranking
                
                return flip_event
        
        # Store current ranking for next comparison
        self.previous_rankings[action_id] = current_ranking
        return None
    
    def should_force_expand(self, flip_event: RankFlipEvent) -> bool:
        """
        Determine if rank flip should trigger forced expand.
        
        Per TODO.md: "if decision_instability(r, a) > δ [...]: Bx = expand(r)"
        
        Args:
            flip_event: Detected rank flip event
            
        Returns:
            True if should force expand, False otherwise
        """
        return (flip_event.forced_expand and
                flip_event.ref_id is not None and
                flip_event.instability_score >= self.expand_threshold)
    
    def log_flip_event(self, flip_event: RankFlipEvent) -> None:
        """
        Log rank flip event to unified telemetry.
        
        Args:
            flip_event: Rank flip event to log
        """
        # Log rank flip detection
        log_rank_flip_detection(
            game=flip_event.game,
            action=CRMActionType.EXPAND.value if flip_event.forced_expand else 'rank_flip',
            pre_rank=flip_event.pre_ranking.rank,
            post_rank=flip_event.post_ranking.rank,
            instability_score=flip_event.instability_score,
            forced_expand=flip_event.forced_expand,
            ref_id=flip_event.ref_id,
            severity=flip_event.severity.value,
            delta_m=flip_event.post_ranking.context.get('delta_m', 0.0),
            cost_ms=flip_event.post_ranking.context.get('cost_ms', 0.0)
        )
        
        # If forced expand, log the expand action too
        if flip_event.forced_expand and flip_event.ref_id:
            log_forced_expand_action(
                game=flip_event.game,
                delta_m=flip_event.post_ranking.context.get('expand_delta_m', -0.5),
                cost_ms=flip_event.post_ranking.context.get('expand_cost_ms', 100.0),
                ref_id=flip_event.ref_id,
                instability_score=flip_event.instability_score,
                severity=flip_event.severity.value,
                trigger_action=flip_event.action_id
            )
    
    def monitor_decision_path(self,
                             action_rankings: List[Tuple[str, int, float]],
                             decision_context: Dict[str, Any],
                             ref_mapping: Optional[Dict[str, str]] = None) -> List[RankFlipEvent]:
        """
        Monitor multiple actions for rank flips in decision path.
        
        Args:
            action_rankings: List of (action_id, rank, score) tuples
            decision_context: Current decision context
            ref_mapping: Optional mapping from action_id to ref_id
            
        Returns:
            List of detected rank flip events
        """
        detected_flips = []
        
        for action_id, rank, score in action_rankings:
            ref_id = ref_mapping.get(action_id) if ref_mapping else None
            
            flip_event = self.detect_rank_flip(
                action_id=action_id,
                current_rank=rank,
                current_score=score,
                context=decision_context,
                ref_id=ref_id
            )
            
            if flip_event:
                detected_flips.append(flip_event)
                self.log_flip_event(flip_event)
        
        return detected_flips
    
    def get_forced_expand_candidates(self) -> List[str]:
        """
        Get list of ref_ids that should be force-expanded due to rank flips.
        
        Returns:
            List of ref_ids requiring forced expansion
        """
        candidates = []
        
        for flip_event in self.flip_events:
            if (self.should_force_expand(flip_event) and 
                flip_event.ref_id not in candidates):
                candidates.append(flip_event.ref_id)
        
        return candidates
    
    def get_detection_stats(self) -> Dict[str, Any]:
        """Get rank flip detection statistics."""
        if not self.flip_events:
            return {
                'total_detections': 0,
                'forced_expands': 0,
                'avg_instability': 0.0,
                'severity_breakdown': {}
            }
        
        severity_counts = {}
        total_instability = 0.0
        
        for event in self.flip_events:
            severity = event.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            total_instability += event.instability_score
        
        return {
            'total_detections': len(self.flip_events),
            'forced_expands': self.forced_expands,
            'avg_instability': total_instability / len(self.flip_events),
            'severity_breakdown': severity_counts,
            'recent_events': len([e for e in self.flip_events if time.time() - e.post_ranking.timestamp < 3600])
        }
    
    def reset_state(self) -> None:
        """Reset detector state for new episode/game."""
        self.previous_rankings.clear()
        self.flip_events.clear()
        self.forced_expands = 0
        self.detection_count = 0


# Factory and utility functions
def create_rank_flip_detector(config: Optional[Dict[str, Any]] = None) -> RankFlipDetector:
    """
    Factory function to create rank flip detector with configuration.
    
    Args:
        config: Optional configuration dict
        
    Returns:
        Configured RankFlipDetector
    """
    if config is None:
        config = {}
    
    return RankFlipDetector(
        instability_threshold=config.get('instability_threshold', 0.3),
        rank_change_threshold=config.get('rank_change_threshold', 2),
        expand_threshold=config.get('expand_threshold', 0.5)
    )


def decision_instability_check(action_scores_summary: List[Tuple[str, float]],
                              action_scores_expanded: List[Tuple[str, float]],
                              threshold: float = 0.3) -> Tuple[bool, List[str], float]:
    """
    Cheap surrogate for decision instability as mentioned in TODO.md.
    
    "compare action ranks from (i) summary features vs (ii) one-step cached expansion"
    
    Args:
        action_scores_summary: Action scores from summary features
        action_scores_expanded: Action scores from expanded features
        threshold: Instability threshold
        
    Returns:
        Tuple of (instability_detected, unstable_actions, max_instability)
    """
    # Create rankings
    summary_ranks = {action: idx + 1 for idx, (action, _) in 
                    enumerate(sorted(action_scores_summary, key=lambda x: x[1], reverse=True))}
    expanded_ranks = {action: idx + 1 for idx, (action, _) in
                     enumerate(sorted(action_scores_expanded, key=lambda x: x[1], reverse=True))}
    
    unstable_actions = []
    max_instability = 0.0
    
    # Compare rankings
    for action in summary_ranks:
        if action in expanded_ranks:
            summary_rank = summary_ranks[action]
            expanded_rank = expanded_ranks[action]
            
            # Compute instability
            rank_change = abs(expanded_rank - summary_rank)
            max_rank = max(summary_rank, expanded_rank)
            instability = rank_change / max(max_rank, 1)
            
            max_instability = max(max_instability, instability)
            
            if instability >= threshold:
                unstable_actions.append(action)
    
    return len(unstable_actions) > 0, unstable_actions, max_instability