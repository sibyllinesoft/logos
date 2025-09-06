"""
Unified Decision-Invariance Gate - Cross-Domain Stability Enforcement
==================================================================

This module implements a single Decision-Invariance Gate that works across
all reasoning domains (ARC, proofs, logic programs) to ensure decision
stability and prevent harmful oscillations or instabilities.

Key Features:
- Unified stability checking across all domains
- Configurable stability thresholds per domain
- Historical decision tracking and analysis
- Automatic instability detection and correction
- Telemetry and monitoring integration
- Thread-safe operation with concurrent domains
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional, Union, Set
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from collections import deque, defaultdict
import hashlib
import json

logger = logging.getLogger(__name__)

class Domain(Enum):
    """Supported reasoning domains"""
    ARC = "arc"
    PROOF = "proof" 
    LOGIC = "logic"

class StabilityLevel(Enum):
    """Decision stability levels"""
    STABLE = "stable"
    MINOR_FLUCTUATION = "minor_fluctuation"
    MODERATE_INSTABILITY = "moderate_instability"
    SEVERE_INSTABILITY = "severe_instability"
    CRITICAL_OSCILLATION = "critical_oscillation"

@dataclass
class DecisionPoint:
    """Represents a decision made by the reasoning system"""
    timestamp: float
    domain: Domain
    context_hash: str
    action: str
    confidence: float
    voi_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class StabilityMetrics:
    """Metrics measuring decision stability"""
    stability_level: StabilityLevel
    oscillation_frequency: float
    decision_entropy: float
    confidence_variance: float
    temporal_consistency: float
    context_sensitivity: float
    
    # Per-domain breakdown
    domain_metrics: Dict[Domain, Dict[str, float]] = field(default_factory=dict)
    
    # Statistical measures
    mean_confidence: float = 0.0
    std_confidence: float = 0.0
    decision_count: int = 0
    unique_decisions: int = 0

@dataclass
class GateConfig:
    """Configuration for the invariance gate"""
    # Stability thresholds
    oscillation_threshold: float = 0.3  # Max allowed oscillation frequency
    entropy_threshold: float = 2.0      # Max allowed decision entropy
    confidence_var_threshold: float = 0.2  # Max confidence variance
    temporal_consistency_threshold: float = 0.7  # Min temporal consistency
    
    # Window sizes for analysis
    decision_window_size: int = 20      # Number of recent decisions to analyze
    time_window_seconds: float = 60.0   # Time window for temporal analysis
    
    # Domain-specific adjustments
    domain_sensitivity: Dict[Domain, float] = field(default_factory=lambda: {
        Domain.ARC: 1.0,      # Standard sensitivity
        Domain.PROOF: 1.2,    # Higher sensitivity for formal proofs  
        Domain.LOGIC: 0.9     # Slightly lower for logic programming
    })
    
    # Intervention strategies
    enable_smoothing: bool = True        # Apply decision smoothing
    enable_context_locking: bool = True  # Lock decisions for similar contexts
    enable_confidence_gating: bool = True  # Gate low-confidence decisions
    
    # Monitoring
    log_all_decisions: bool = False      # Log every decision (debug mode)
    telemetry_interval: int = 100       # Telemetry update frequency

@dataclass
class GateDecision:
    """Result of gate evaluation"""
    allow_decision: bool
    stability_metrics: StabilityMetrics
    intervention_applied: Optional[str]
    recommended_action: Optional[str]
    explanation: str
    confidence_adjustment: float = 0.0

class UnifiedInvarianceGate:
    """Unified decision-invariance gate for all reasoning domains"""
    
    def __init__(self, config: Optional[GateConfig] = None):
        self.config = config or GateConfig()
        self.decision_history: deque = deque(maxlen=self.config.decision_window_size * 3)
        self.context_locks: Dict[str, Tuple[str, float]] = {}  # context_hash -> (action, timestamp)
        self.domain_stats: Dict[Domain, Dict[str, Any]] = defaultdict(dict)
        self.telemetry: Dict[str, Any] = {
            "total_decisions": 0,
            "blocked_decisions": 0,
            "interventions": 0,
            "stability_violations": 0
        }
        
        self._lock = threading.Lock()
        self._last_telemetry_update = time.time()
        
        logger.info("UnifiedInvarianceGate initialized")
    
    def evaluate_decision(self, domain: Domain, context: Dict[str, Any],
                         proposed_action: str, confidence: float,
                         voi_score: float, **metadata) -> GateDecision:
        """Evaluate whether to allow a proposed decision"""
        start_time = time.time()
        
        try:
            with self._lock:
                self.telemetry["total_decisions"] += 1
                
                # Create decision point
                context_hash = self._compute_context_hash(context)
                decision_point = DecisionPoint(
                    timestamp=start_time,
                    domain=domain,
                    context_hash=context_hash,
                    action=proposed_action,
                    confidence=confidence,
                    voi_score=voi_score,
                    metadata=metadata
                )
                
                # Compute stability metrics
                stability_metrics = self._compute_stability_metrics(
                    domain, context_hash, proposed_action
                )
                
                # Apply gate logic
                gate_result = self._apply_gate_logic(
                    decision_point, stability_metrics
                )
                
                # Record decision if allowed
                if gate_result.allow_decision:
                    self.decision_history.append(decision_point)
                    self._update_context_locks(context_hash, proposed_action, start_time)
                else:
                    self.telemetry["blocked_decisions"] += 1
                
                # Update domain statistics
                self._update_domain_stats(domain, gate_result)
                
                # Update telemetry if needed
                self._maybe_update_telemetry()
                
                logger.debug(f"Gate evaluation: {domain.value}:{proposed_action} -> "
                           f"{'ALLOW' if gate_result.allow_decision else 'BLOCK'} "
                           f"(stability: {stability_metrics.stability_level.value})")
                
                return gate_result
                
        except Exception as e:
            logger.error(f"Error in gate evaluation: {e}")
            # Fail-safe: allow decision but log error
            return GateDecision(
                allow_decision=True,
                stability_metrics=StabilityMetrics(
                    stability_level=StabilityLevel.STABLE,
                    oscillation_frequency=0.0,
                    decision_entropy=0.0,
                    confidence_variance=0.0,
                    temporal_consistency=1.0,
                    context_sensitivity=0.0
                ),
                intervention_applied="error_failsafe",
                recommended_action=proposed_action,
                explanation=f"Gate evaluation failed: {e}. Allowing decision as failsafe."
            )
    
    def _compute_context_hash(self, context: Dict[str, Any]) -> str:
        """Compute stable hash of context for similarity detection"""
        # Sort keys for consistency and handle nested structures
        def serialize_context(obj):
            if isinstance(obj, dict):
                return sorted((k, serialize_context(v)) for k, v in obj.items())
            elif isinstance(obj, (list, tuple)):
                return [serialize_context(v) for v in obj]
            else:
                return str(obj)
        
        serialized = str(serialize_context(context))
        return hashlib.md5(serialized.encode()).hexdigest()[:16]
    
    def _compute_stability_metrics(self, domain: Domain, context_hash: str,
                                 proposed_action: str) -> StabilityMetrics:
        """Compute comprehensive stability metrics"""
        recent_decisions = self._get_recent_decisions(domain)
        
        if len(recent_decisions) < 2:
            # Not enough history for meaningful analysis
            return StabilityMetrics(
                stability_level=StabilityLevel.STABLE,
                oscillation_frequency=0.0,
                decision_entropy=0.0,
                confidence_variance=0.0,
                temporal_consistency=1.0,
                context_sensitivity=0.0
            )
        
        # Extract decision sequences
        actions = [d.action for d in recent_decisions]
        confidences = [d.confidence for d in recent_decisions]
        timestamps = [d.timestamp for d in recent_decisions]
        
        # Compute oscillation frequency
        oscillation_freq = self._compute_oscillation_frequency(actions)
        
        # Compute decision entropy
        decision_entropy = self._compute_decision_entropy(actions)
        
        # Compute confidence variance
        confidence_var = np.var(confidences) if len(confidences) > 1 else 0.0
        
        # Compute temporal consistency
        temporal_consistency = self._compute_temporal_consistency(
            actions, timestamps
        )
        
        # Compute context sensitivity
        context_sensitivity = self._compute_context_sensitivity(
            recent_decisions, context_hash
        )
        
        # Determine overall stability level
        stability_level = self._determine_stability_level(
            oscillation_freq, decision_entropy, confidence_var, temporal_consistency
        )
        
        return StabilityMetrics(
            stability_level=stability_level,
            oscillation_frequency=oscillation_freq,
            decision_entropy=decision_entropy,
            confidence_variance=confidence_var,
            temporal_consistency=temporal_consistency,
            context_sensitivity=context_sensitivity,
            mean_confidence=np.mean(confidences),
            std_confidence=np.std(confidences),
            decision_count=len(recent_decisions),
            unique_decisions=len(set(actions))
        )
    
    def _get_recent_decisions(self, domain: Domain) -> List[DecisionPoint]:
        """Get recent decisions for a specific domain"""
        now = time.time()
        cutoff_time = now - self.config.time_window_seconds
        
        return [
            d for d in self.decision_history
            if d.domain == domain and d.timestamp >= cutoff_time
        ]
    
    def _compute_oscillation_frequency(self, actions: List[str]) -> float:
        """Compute frequency of oscillations in decision sequence"""
        if len(actions) < 3:
            return 0.0
        
        # Count transitions between different actions
        transitions = 0
        for i in range(1, len(actions)):
            if actions[i] != actions[i-1]:
                transitions += 1
        
        # Normalize by sequence length
        return transitions / (len(actions) - 1)
    
    def _compute_decision_entropy(self, actions: List[str]) -> float:
        """Compute entropy of decision distribution"""
        if not actions:
            return 0.0
        
        # Count action frequencies
        action_counts = {}
        for action in actions:
            action_counts[action] = action_counts.get(action, 0) + 1
        
        # Compute entropy
        total = len(actions)
        entropy = 0.0
        for count in action_counts.values():
            prob = count / total
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        return entropy
    
    def _compute_temporal_consistency(self, actions: List[str], 
                                    timestamps: List[float]) -> float:
        """Compute consistency of decisions over time"""
        if len(actions) < 2:
            return 1.0
        
        # Group decisions by time windows
        window_size = 10.0  # seconds
        windows = {}
        
        for action, timestamp in zip(actions, timestamps):
            window_key = int(timestamp // window_size)
            if window_key not in windows:
                windows[window_key] = []
            windows[window_key].append(action)
        
        # Compute consistency within each window
        consistencies = []
        for window_actions in windows.values():
            if len(window_actions) > 1:
                most_common = max(set(window_actions), key=window_actions.count)
                consistency = window_actions.count(most_common) / len(window_actions)
                consistencies.append(consistency)
        
        return np.mean(consistencies) if consistencies else 1.0
    
    def _compute_context_sensitivity(self, recent_decisions: List[DecisionPoint],
                                   current_context_hash: str) -> float:
        """Compute how much decisions change with context"""
        if len(recent_decisions) < 2:
            return 0.0
        
        # Group decisions by context similarity
        context_groups = {}
        for decision in recent_decisions:
            ctx_hash = decision.context_hash
            if ctx_hash not in context_groups:
                context_groups[ctx_hash] = []
            context_groups[ctx_hash].append(decision.action)
        
        # Compute within-context consistency
        total_variance = 0.0
        total_groups = 0
        
        for actions in context_groups.values():
            if len(actions) > 1:
                unique_actions = len(set(actions))
                variance = unique_actions / len(actions)
                total_variance += variance
                total_groups += 1
        
        if total_groups == 0:
            return 0.0
        
        return total_variance / total_groups
    
    def _determine_stability_level(self, oscillation_freq: float, 
                                 decision_entropy: float,
                                 confidence_var: float,
                                 temporal_consistency: float) -> StabilityLevel:
        """Determine overall stability level from metrics"""
        config = self.config
        
        # Count violations
        violations = 0
        if oscillation_freq > config.oscillation_threshold:
            violations += 1
        if decision_entropy > config.entropy_threshold:
            violations += 1
        if confidence_var > config.confidence_var_threshold:
            violations += 1
        if temporal_consistency < config.temporal_consistency_threshold:
            violations += 1
        
        # Map violation count to stability level
        if violations == 0:
            return StabilityLevel.STABLE
        elif violations == 1:
            return StabilityLevel.MINOR_FLUCTUATION
        elif violations == 2:
            return StabilityLevel.MODERATE_INSTABILITY
        elif violations == 3:
            return StabilityLevel.SEVERE_INSTABILITY
        else:
            return StabilityLevel.CRITICAL_OSCILLATION
    
    def _apply_gate_logic(self, decision_point: DecisionPoint,
                         stability_metrics: StabilityMetrics) -> GateDecision:
        """Apply gate logic to determine if decision should be allowed"""
        domain = decision_point.domain
        action = decision_point.action
        context_hash = decision_point.context_hash
        confidence = decision_point.confidence
        
        # Default: allow decision
        allow_decision = True
        intervention = None
        recommended_action = action
        confidence_adjustment = 0.0
        
        # Apply domain-specific sensitivity
        sensitivity = self.config.domain_sensitivity.get(domain, 1.0)
        
        # Check stability level
        stability_level = stability_metrics.stability_level
        
        if stability_level == StabilityLevel.CRITICAL_OSCILLATION:
            # Block critical oscillations
            allow_decision = False
            intervention = "critical_oscillation_block"
            recommended_action = self._get_stable_alternative(
                domain, context_hash, action
            )
            
        elif stability_level == StabilityLevel.SEVERE_INSTABILITY:
            # Apply strong intervention
            if confidence < 0.7:  # Block low-confidence decisions
                allow_decision = False
                intervention = "low_confidence_block"
            else:
                # Apply smoothing
                if self.config.enable_smoothing:
                    recommended_action = self._apply_decision_smoothing(
                        domain, context_hash, action
                    )
                    if recommended_action != action:
                        intervention = "decision_smoothing"
                
        elif stability_level == StabilityLevel.MODERATE_INSTABILITY:
            # Apply moderate intervention
            if self.config.enable_confidence_gating and confidence < 0.5:
                allow_decision = False
                intervention = "confidence_gating"
            else:
                # Adjust confidence downward
                confidence_adjustment = -0.1 * sensitivity
                
        elif stability_level == StabilityLevel.MINOR_FLUCTUATION:
            # Minor adjustment only
            confidence_adjustment = -0.05 * sensitivity
        
        # Check context locks
        if (self.config.enable_context_locking and 
            context_hash in self.context_locks):
            locked_action, lock_time = self.context_locks[context_hash]
            if (time.time() - lock_time < 30.0 and  # 30 second lock
                action != locked_action):
                allow_decision = False
                intervention = "context_lock"
                recommended_action = locked_action
        
        # Update telemetry
        if intervention:
            self.telemetry["interventions"] += 1
        
        if not allow_decision:
            self.telemetry["stability_violations"] += 1
        
        # Generate explanation
        explanation = self._generate_explanation(
            decision_point, stability_metrics, allow_decision, intervention
        )
        
        return GateDecision(
            allow_decision=allow_decision,
            stability_metrics=stability_metrics,
            intervention_applied=intervention,
            recommended_action=recommended_action,
            explanation=explanation,
            confidence_adjustment=confidence_adjustment
        )
    
    def _get_stable_alternative(self, domain: Domain, context_hash: str,
                              current_action: str) -> str:
        """Find a stable alternative action for the given context"""
        # Look for historically stable actions in similar contexts
        similar_decisions = [
            d for d in self.decision_history
            if d.domain == domain and d.context_hash == context_hash
        ]
        
        if similar_decisions:
            # Return most frequent action in this context
            actions = [d.action for d in similar_decisions]
            action_counts = {}
            for action in actions:
                action_counts[action] = action_counts.get(action, 0) + 1
            
            return max(action_counts, key=action_counts.get)
        
        # Fallback: return current action
        return current_action
    
    def _apply_decision_smoothing(self, domain: Domain, context_hash: str,
                                action: str) -> str:
        """Apply smoothing to reduce decision oscillations"""
        recent_decisions = self._get_recent_decisions(domain)
        
        if len(recent_decisions) < 3:
            return action
        
        # Get recent actions
        recent_actions = [d.action for d in recent_decisions[-3:]]
        
        # If last two actions are different, use the action before them
        if len(recent_actions) >= 3:
            if (recent_actions[-1] != recent_actions[-2] and
                action != recent_actions[-1]):
                return recent_actions[-2]  # Stabilize on previous choice
        
        return action
    
    def _generate_explanation(self, decision_point: DecisionPoint,
                            stability_metrics: StabilityMetrics,
                            allow_decision: bool,
                            intervention: Optional[str]) -> str:
        """Generate human-readable explanation for gate decision"""
        domain_name = decision_point.domain.value.upper()
        action = decision_point.action
        stability = stability_metrics.stability_level.value
        
        base_msg = (f"{domain_name} decision '{action}' with stability level "
                   f"'{stability}'")
        
        if allow_decision:
            if intervention:
                return f"{base_msg} ALLOWED with intervention: {intervention}"
            else:
                return f"{base_msg} ALLOWED (stable)"
        else:
            reason = intervention or "stability_violation"
            return f"{base_msg} BLOCKED due to: {reason}"
    
    def _update_context_locks(self, context_hash: str, action: str,
                            timestamp: float) -> None:
        """Update context locks for stable contexts"""
        if self.config.enable_context_locking:
            self.context_locks[context_hash] = (action, timestamp)
    
    def _update_domain_stats(self, domain: Domain, gate_result: GateDecision) -> None:
        """Update per-domain statistics"""
        if domain not in self.domain_stats:
            self.domain_stats[domain] = {
                "total_decisions": 0,
                "blocked_decisions": 0,
                "stability_levels": defaultdict(int)
            }
        
        stats = self.domain_stats[domain]
        stats["total_decisions"] += 1
        
        if not gate_result.allow_decision:
            stats["blocked_decisions"] += 1
        
        stability_level = gate_result.stability_metrics.stability_level
        stats["stability_levels"][stability_level.value] += 1
    
    def _maybe_update_telemetry(self) -> None:
        """Update telemetry if enough time has passed"""
        now = time.time()
        if (now - self._last_telemetry_update > 
            self.config.telemetry_interval):
            self._last_telemetry_update = now
            logger.info(f"Gate telemetry: {self.telemetry}")
    
    def get_stability_report(self) -> Dict[str, Any]:
        """Generate comprehensive stability report"""
        with self._lock:
            report = {
                "overall_telemetry": self.telemetry.copy(),
                "domain_breakdown": {},
                "recent_stability": {},
                "configuration": {
                    "oscillation_threshold": self.config.oscillation_threshold,
                    "entropy_threshold": self.config.entropy_threshold,
                    "confidence_var_threshold": self.config.confidence_var_threshold,
                    "temporal_consistency_threshold": self.config.temporal_consistency_threshold
                }
            }
            
            # Add domain-specific stats
            for domain, stats in self.domain_stats.items():
                total = stats["total_decisions"]
                blocked = stats["blocked_decisions"]
                report["domain_breakdown"][domain.value] = {
                    "total_decisions": total,
                    "blocked_decisions": blocked,
                    "block_rate": blocked / total if total > 0 else 0.0,
                    "stability_distribution": dict(stats["stability_levels"])
                }
            
            # Add recent stability analysis
            for domain in Domain:
                recent_decisions = self._get_recent_decisions(domain)
                if recent_decisions:
                    metrics = self._compute_stability_metrics(
                        domain, "", ""  # Dummy values for aggregate analysis
                    )
                    report["recent_stability"][domain.value] = {
                        "stability_level": metrics.stability_level.value,
                        "oscillation_frequency": metrics.oscillation_frequency,
                        "decision_entropy": metrics.decision_entropy,
                        "temporal_consistency": metrics.temporal_consistency
                    }
            
            return report
    
    def reset_history(self) -> None:
        """Reset decision history (for testing/debugging)"""
        with self._lock:
            self.decision_history.clear()
            self.context_locks.clear()
            self.domain_stats.clear()
            self.telemetry = {
                "total_decisions": 0,
                "blocked_decisions": 0,
                "interventions": 0,
                "stability_violations": 0
            }
            logger.info("Gate history reset")

# Global gate instance
_invariance_gate: Optional[UnifiedInvarianceGate] = None
_gate_lock = threading.Lock()

def get_invariance_gate() -> UnifiedInvarianceGate:
    """Get global invariance gate instance (singleton pattern)"""
    global _invariance_gate
    with _gate_lock:
        if _invariance_gate is None:
            _invariance_gate = UnifiedInvarianceGate()
        return _invariance_gate

def check_decision_stability(domain: Domain, context: Dict[str, Any],
                           action: str, confidence: float,
                           voi_score: float = 0.0, **metadata) -> GateDecision:
    """Convenience function for checking decision stability"""
    gate = get_invariance_gate()
    return gate.evaluate_decision(domain, context, action, confidence, 
                                voi_score, **metadata)

# Example usage and testing
if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create gate with custom config
    config = GateConfig(
        oscillation_threshold=0.4,
        entropy_threshold=1.5,
        decision_window_size=15
    )
    gate = UnifiedInvarianceGate(config)
    
    # Simulate decision sequence for ARC domain
    from unified_voi import Domain
    
    arc_context = {"grid_size": 3, "pattern": "rotation"}
    
    # Simulate stable decisions
    for i in range(5):
        result = gate.evaluate_decision(
            Domain.ARC, arc_context, "rotate", 0.8, 0.7
        )
        print(f"Decision {i+1}: {'ALLOW' if result.allow_decision else 'BLOCK'}")
    
    # Simulate oscillating decisions
    actions = ["rotate", "translate", "rotate", "translate", "rotate"]
    for i, action in enumerate(actions):
        result = gate.evaluate_decision(
            Domain.ARC, arc_context, action, 0.6, 0.5
        )
        print(f"Oscillation {i+1} ({action}): "
              f"{'ALLOW' if result.allow_decision else 'BLOCK'}")
    
    # Generate stability report
    report = gate.get_stability_report()
    print("\nStability Report:")
    print(json.dumps(report, indent=2))