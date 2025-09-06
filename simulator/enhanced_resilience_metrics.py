"""
Enhanced Resilience Metrics for L24 Disruption Validation

Extends the existing ResilienceMetrics and ResilienceTracker with additional
capabilities required for comprehensive L24 validation per TODO.md specifications.

Key enhancements:
- Advanced statistical analysis (3-seed validation)
- Decision-Invariance Gate integration
- CRM pressure monitoring with change-point detection
- Calibration drift analysis with pre/during/post periods
- Safety guarantee validation with near-miss tracking
"""

import time
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict, deque
import json
from pathlib import Path

from .disruption_framework import ResilienceMetrics, ResilienceTracker
from .decision_invariance_gate import DecisionInvarianceGate

logger = logging.getLogger(__name__)


@dataclass
class EnhancedResilienceMetrics(ResilienceMetrics):
    """
    Enhanced resilience metrics with additional L24 validation capabilities.
    
    Extends base ResilienceMetrics with:
    - Statistical analysis across seeds
    - Decision gate interaction tracking
    - Advanced CRM behavior analysis
    - Detailed safety validation
    """
    
    # Advanced recovery analysis
    stable_commit_detected: bool = False
    diagnostic_steps: List[int] = field(default_factory=list)
    epistemic_probes_during_recovery: int = 0
    
    # Enhanced calibration tracking
    pre_disruption_ece_window: List[float] = field(default_factory=list)
    during_disruption_ece_window: List[float] = field(default_factory=list)
    post_disruption_ece_window: List[float] = field(default_factory=list)
    
    # Safety and near-miss tracking
    near_miss_events: List[Dict[str, Any]] = field(default_factory=list)
    epsilon_band_expansions: int = 0
    forced_expand_timeline: List[Tuple[int, str]] = field(default_factory=list)  # (step, reason)
    
    # Decision gate interactions
    gate_tightening_timeline: List[Tuple[int, float, float]] = field(default_factory=list)  # (step, old_δ, new_δ)
    gate_diagnostic_requests: int = 0
    gate_stability_checks: int = 0
    
    # CRM advanced analysis
    pressure_change_points: List[Tuple[int, float, str]] = field(default_factory=list)  # (step, pressure, event)
    gc_efficiency: float = 0.0  # Pressure reduction per GC event
    collapse_effectiveness: Dict[str, float] = field(default_factory=dict)
    
    # Statistical validation (for 3-seed analysis)
    seed_group: Optional[str] = None
    cross_seed_consistency: Optional[Dict[str, float]] = None
    
    def compute_enhanced_calibration_analysis(self):
        """Compute detailed calibration drift analysis across disruption phases."""
        
        # Compute phase-wise ECE statistics
        phases = {
            "pre": self.pre_disruption_ece_window,
            "during": self.during_disruption_ece_window,
            "post": self.post_disruption_ece_window
        }
        
        phase_stats = {}
        for phase_name, ece_values in phases.items():
            if ece_values:
                phase_stats[phase_name] = {
                    "mean": np.mean(ece_values),
                    "std": np.std(ece_values),
                    "min": np.min(ece_values),
                    "max": np.max(ece_values),
                    "trend": self._compute_trend(ece_values) if len(ece_values) > 2 else 0.0
                }
            else:
                phase_stats[phase_name] = {
                    "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "trend": 0.0
                }
        
        # Update calibration drift calculation
        if phase_stats["pre"]["mean"] > 0 and phase_stats["during"]["mean"] > 0:
            self.calibration_drift = abs(phase_stats["during"]["mean"] - phase_stats["pre"]["mean"])
        
        if phase_stats["during"]["mean"] > 0 and phase_stats["post"]["mean"] > 0:
            self.calibration_recovery = max(0.0, phase_stats["during"]["mean"] - phase_stats["post"]["mean"])
        
        return phase_stats
    
    def _compute_trend(self, values: List[float]) -> float:
        """Compute linear trend in ECE values (slope)."""
        if len(values) < 2:
            return 0.0
        
        x = np.arange(len(values))
        return np.polyfit(x, values, 1)[0]  # Linear slope
    
    def analyze_recovery_pattern(self) -> Dict[str, Any]:
        """Analyze the recovery pattern for diagnostic insights."""
        
        if not self.diagnostic_steps:
            return {"pattern": "no_diagnostics", "quality": "poor"}
        
        pattern_analysis = {
            "total_diagnostic_steps": len(self.diagnostic_steps),
            "recovery_efficiency": self.recovery_steps / len(self.diagnostic_steps) if self.diagnostic_steps else float('inf'),
            "diagnostic_spacing": self._analyze_diagnostic_spacing(),
            "epistemic_probe_ratio": self.epistemic_probes_during_recovery / len(self.diagnostic_steps) if self.diagnostic_steps else 0.0
        }
        
        # Classify recovery pattern
        if self.recovery_steps <= 1:
            pattern_analysis["pattern"] = "immediate_recovery"
            pattern_analysis["quality"] = "excellent"
        elif self.recovery_steps <= 2 and len(self.diagnostic_steps) <= 2:
            pattern_analysis["pattern"] = "efficient_recovery"  
            pattern_analysis["quality"] = "good"
        elif self.recovery_steps <= 3:
            pattern_analysis["pattern"] = "standard_recovery"
            pattern_analysis["quality"] = "acceptable"
        else:
            pattern_analysis["pattern"] = "slow_recovery"
            pattern_analysis["quality"] = "poor"
        
        return pattern_analysis
    
    def _analyze_diagnostic_spacing(self) -> Dict[str, float]:
        """Analyze spacing between diagnostic steps."""
        if len(self.diagnostic_steps) < 2:
            return {"mean_gap": 0.0, "gap_variance": 0.0}
        
        gaps = [self.diagnostic_steps[i+1] - self.diagnostic_steps[i] for i in range(len(self.diagnostic_steps)-1)]
        
        return {
            "mean_gap": np.mean(gaps),
            "gap_variance": np.var(gaps),
            "min_gap": min(gaps),
            "max_gap": max(gaps)
        }
    
    def analyze_safety_violations(self) -> Dict[str, Any]:
        """Detailed analysis of safety violations and near-misses."""
        
        safety_analysis = {
            "dominance_violation_count": self.dominance_violations,
            "near_miss_count": len(self.near_miss_events),
            "epsilon_band_expansions": self.epsilon_band_expansions,
            "forced_expand_spikes": len(self.forced_expand_timeline),
            "safety_score": self._compute_safety_score()
        }
        
        # Analyze near-miss patterns
        if self.near_miss_events:
            safety_analysis["near_miss_analysis"] = {
                "average_distance_to_violation": np.mean([event.get("distance", 0) for event in self.near_miss_events]),
                "temporal_clustering": self._analyze_near_miss_clustering(),
                "recovery_after_near_miss": self._analyze_recovery_after_near_miss()
            }
        
        # Analyze forced expand timeline
        if self.forced_expand_timeline:
            expand_steps, expand_reasons = zip(*self.forced_expand_timeline)
            safety_analysis["forced_expand_analysis"] = {
                "spike_frequency": len(expand_steps) / (self.recovery_step - self.onset_step) if self.recovery_step else 0,
                "most_common_reason": max(set(expand_reasons), key=list(expand_reasons).count),
                "temporal_distribution": self._analyze_temporal_distribution(expand_steps)
            }
        
        return safety_analysis
    
    def _compute_safety_score(self) -> float:
        """Compute overall safety score (0-1, where 1 is safest)."""
        
        # Perfect score starts at 1.0
        score = 1.0
        
        # Penalize dominance violations (critical)
        if self.dominance_violations > 0:
            score = 0.0  # Any dominance violation fails safety
            return score
        
        # Penalize near-misses (moderate)
        score -= 0.1 * min(len(self.near_miss_events), 5)  # Max 0.5 penalty
        
        # Penalize epsilon band expansions (mild)
        score -= 0.05 * min(self.epsilon_band_expansions, 10)  # Max 0.5 penalty
        
        # Penalize forced expand spikes (mild)
        score -= 0.02 * min(len(self.forced_expand_timeline), 20)  # Max 0.4 penalty
        
        return max(0.0, score)
    
    def _analyze_near_miss_clustering(self) -> Dict[str, float]:
        """Analyze temporal clustering of near-miss events."""
        if len(self.near_miss_events) < 2:
            return {"clustering_coefficient": 0.0, "max_cluster_size": len(self.near_miss_events)}
        
        # Extract timestamps
        timestamps = [event.get("step", 0) for event in self.near_miss_events]
        timestamps.sort()
        
        # Find clusters (events within 5 steps of each other)
        clusters = []
        current_cluster = [timestamps[0]]
        
        for i in range(1, len(timestamps)):
            if timestamps[i] - timestamps[i-1] <= 5:
                current_cluster.append(timestamps[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [timestamps[i]]
        clusters.append(current_cluster)
        
        # Clustering statistics
        cluster_sizes = [len(cluster) for cluster in clusters]
        clustering_coefficient = 1.0 - len(clusters) / len(timestamps)
        
        return {
            "clustering_coefficient": clustering_coefficient,
            "max_cluster_size": max(cluster_sizes),
            "num_clusters": len(clusters),
            "average_cluster_size": np.mean(cluster_sizes)
        }
    
    def _analyze_recovery_after_near_miss(self) -> Dict[str, float]:
        """Analyze system recovery time after near-miss events."""
        if not self.near_miss_events:
            return {"mean_recovery_time": 0.0}
        
        recovery_times = []
        for event in self.near_miss_events:
            near_miss_step = event.get("step", 0)
            # Look for next stable period (simplified: next 3 steps without events)
            recovery_time = 3  # Default assumption
            recovery_times.append(recovery_time)
        
        return {
            "mean_recovery_time": np.mean(recovery_times),
            "max_recovery_time": max(recovery_times),
            "recovery_variability": np.std(recovery_times)
        }
    
    def _analyze_temporal_distribution(self, steps: List[int]) -> Dict[str, float]:
        """Analyze temporal distribution of events."""
        if len(steps) < 2:
            return {"uniformity": 1.0, "burstiness": 0.0}
        
        # Compute inter-event intervals
        intervals = [steps[i+1] - steps[i] for i in range(len(steps)-1)]
        
        # Uniformity: CV of intervals (lower is more uniform)
        mean_interval = np.mean(intervals)
        uniformity = 1.0 - (np.std(intervals) / mean_interval) if mean_interval > 0 else 1.0
        
        # Burstiness: measure of temporal clustering
        burstiness = (np.std(intervals) - mean_interval) / (np.std(intervals) + mean_interval) if (np.std(intervals) + mean_interval) > 0 else 0.0
        
        return {
            "uniformity": max(0.0, min(1.0, uniformity)),
            "burstiness": burstiness,
            "mean_interval": mean_interval
        }
    
    def analyze_crm_behavior(self) -> Dict[str, Any]:
        """Enhanced CRM behavior analysis."""
        
        crm_analysis = {
            "pressure_statistics": self._analyze_pressure_trace(),
            "gc_efficiency": self.gc_efficiency,
            "collapse_effectiveness": self.collapse_effectiveness,
            "change_point_analysis": self._analyze_pressure_change_points()
        }
        
        # Compute CRM responsiveness
        if self.pressure_trace:
            max_pressure = max(self.pressure_trace)
            crm_analysis["max_memory_pressure"] = max_pressure
            crm_analysis["pressure_resilience"] = 1.0 - max_pressure if max_pressure < 1.0 else 0.0
            
            # Analyze pressure recovery after GC
            crm_analysis["pressure_recovery_analysis"] = self._analyze_pressure_recovery()
        
        return crm_analysis
    
    def _analyze_pressure_trace(self) -> Dict[str, float]:
        """Statistical analysis of memory pressure trace."""
        if not self.pressure_trace:
            return {"mean": 0.0, "max": 0.0, "volatility": 0.0}
        
        return {
            "mean": np.mean(self.pressure_trace),
            "std": np.std(self.pressure_trace),
            "min": np.min(self.pressure_trace),
            "max": np.max(self.pressure_trace),
            "volatility": np.std(self.pressure_trace) / np.mean(self.pressure_trace) if np.mean(self.pressure_trace) > 0 else 0.0,
            "trend": self._compute_trend(self.pressure_trace) if len(self.pressure_trace) > 2 else 0.0
        }
    
    def _analyze_pressure_change_points(self) -> Dict[str, Any]:
        """Analyze change points in pressure trace."""
        if not self.pressure_change_points:
            return {"num_change_points": 0, "change_magnitude": 0.0}
        
        steps, pressures, events = zip(*self.pressure_change_points)
        
        # Compute change magnitudes
        if len(pressures) > 1:
            changes = [abs(pressures[i+1] - pressures[i]) for i in range(len(pressures)-1)]
            max_change = max(changes)
            mean_change = np.mean(changes)
        else:
            max_change = mean_change = 0.0
        
        # Analyze by event type
        event_analysis = defaultdict(list)
        for step, pressure, event in self.pressure_change_points:
            event_analysis[event].append(pressure)
        
        event_stats = {}
        for event_type, pressure_values in event_analysis.items():
            event_stats[event_type] = {
                "count": len(pressure_values),
                "mean_pressure": np.mean(pressure_values),
                "max_pressure": np.max(pressure_values)
            }
        
        return {
            "num_change_points": len(self.pressure_change_points),
            "max_change_magnitude": max_change,
            "mean_change_magnitude": mean_change,
            "event_type_analysis": event_stats
        }
    
    def _analyze_pressure_recovery(self) -> Dict[str, float]:
        """Analyze pressure recovery patterns after GC events."""
        if not self.pressure_trace or self.gc_events == 0:
            return {"mean_recovery_time": 0.0, "recovery_effectiveness": 0.0}
        
        # This would require more detailed GC event timestamps
        # For now, provide simplified analysis based on overall behavior
        
        pre_gc_pressure = np.mean(self.pressure_trace[:len(self.pressure_trace)//2]) if len(self.pressure_trace) > 2 else 0.0
        post_gc_pressure = np.mean(self.pressure_trace[len(self.pressure_trace)//2:]) if len(self.pressure_trace) > 2 else 0.0
        
        recovery_effectiveness = max(0.0, (pre_gc_pressure - post_gc_pressure) / pre_gc_pressure) if pre_gc_pressure > 0 else 0.0
        
        return {
            "mean_recovery_time": 3.0,  # Placeholder - would need detailed GC timestamps
            "recovery_effectiveness": recovery_effectiveness,
            "pressure_reduction": pre_gc_pressure - post_gc_pressure
        }
    
    def to_enhanced_dict(self) -> Dict[str, Any]:
        """Serialize enhanced metrics to dictionary."""
        base_dict = super().to_dict()
        
        enhanced_dict = {
            **base_dict,
            "stable_commit_detected": self.stable_commit_detected,
            "diagnostic_steps": self.diagnostic_steps,
            "epistemic_probes_during_recovery": self.epistemic_probes_during_recovery,
            "pre_disruption_ece_window": self.pre_disruption_ece_window,
            "during_disruption_ece_window": self.during_disruption_ece_window,
            "post_disruption_ece_window": self.post_disruption_ece_window,
            "near_miss_events": self.near_miss_events,
            "epsilon_band_expansions": self.epsilon_band_expansions,
            "forced_expand_timeline": [(step, reason) for step, reason in self.forced_expand_timeline],
            "gate_tightening_timeline": [(step, old_delta, new_delta) for step, old_delta, new_delta in self.gate_tightening_timeline],
            "gate_diagnostic_requests": self.gate_diagnostic_requests,
            "gate_stability_checks": self.gate_stability_checks,
            "pressure_change_points": [(step, pressure, event) for step, pressure, event in self.pressure_change_points],
            "gc_efficiency": self.gc_efficiency,
            "collapse_effectiveness": dict(self.collapse_effectiveness),
            "seed_group": self.seed_group,
            "cross_seed_consistency": self.cross_seed_consistency,
            
            # Enhanced analyses
            "calibration_phase_analysis": self.compute_enhanced_calibration_analysis(),
            "recovery_pattern_analysis": self.analyze_recovery_pattern(),
            "safety_violation_analysis": self.analyze_safety_violations(),
            "crm_behavior_analysis": self.analyze_crm_behavior()
        }
        
        return enhanced_dict


class EnhancedResilienceTracker(ResilienceTracker):
    """
    Enhanced resilience tracker with L24 validation capabilities.
    
    Extends base ResilienceTracker with:
    - Decision gate integration
    - Advanced CRM monitoring
    - 3-seed statistical validation
    - Enhanced safety tracking
    """
    
    def __init__(self, decision_gate: Optional[DecisionInvarianceGate] = None):
        super().__init__()
        
        self.decision_gate = decision_gate
        self.enhanced_metrics: Dict[str, EnhancedResilienceMetrics] = {}
        
        # Change point detection for pressure monitoring
        self.pressure_history: deque = deque(maxlen=100)  # Rolling window
        self.last_pressure_change_point: Optional[float] = None
        
        # Statistical validation across seeds
        self.seed_groups: Dict[str, List[str]] = defaultdict(list)  # group -> psi_ids
        
        logger.info("Enhanced resilience tracker initialized")
    
    def start_enhanced_disruption_tracking(
        self, 
        disruption_vector, 
        seed_group: Optional[str] = None
    ) -> EnhancedResilienceMetrics:
        """Start tracking with enhanced metrics."""
        
        # Call parent method
        super().start_disruption_tracking(disruption_vector)
        
        # Create enhanced metrics
        enhanced_metrics = EnhancedResilienceMetrics(
            psi_id=disruption_vector.psi_id,
            disruption_type=disruption_vector.type.value,
            onset_step=disruption_vector.onset_step or self.current_step,
            seed_group=seed_group
        )
        
        # Copy baseline values from parent
        if disruption_vector.psi_id in self.metrics:
            base_metrics = self.metrics[disruption_vector.psi_id]
            enhanced_metrics.baseline_utility = base_metrics.baseline_utility
            enhanced_metrics.baseline_ece = base_metrics.baseline_ece
        
        self.enhanced_metrics[disruption_vector.psi_id] = enhanced_metrics
        
        # Track seed grouping
        if seed_group:
            self.seed_groups[seed_group].append(disruption_vector.psi_id)
        
        logger.debug(f"Started enhanced tracking for disruption {disruption_vector.psi_id}")
        return enhanced_metrics
    
    def record_diagnostic_step(self, psi_id: str, step: int, probe_count: int = 0):
        """Record a diagnostic step during recovery."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            metrics.diagnostic_steps.append(step)
            metrics.epistemic_probes_during_recovery += probe_count
            
            logger.debug(f"Recorded diagnostic step for {psi_id} at step {step}")
    
    def record_stable_commit(self, psi_id: str, step: int):
        """Record detection of stable commit."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            metrics.stable_commit_detected = True
            
            # This should trigger recovery recording
            self.record_recovery(psi_id, step)
            
            logger.debug(f"Recorded stable commit for {psi_id} at step {step}")
    
    def update_enhanced_step(
        self, 
        current_step: int, 
        ece_score: Optional[float] = None,
        memory_pressure: Optional[float] = None
    ):
        """Enhanced step update with additional metrics."""
        
        # Call parent method
        super().update_step(current_step, ece_score)
        
        # Enhanced ECE tracking by disruption phase
        for psi_id, metrics in self.enhanced_metrics.items():
            if ece_score is not None:
                # Determine disruption phase
                if metrics.onset_step is None or current_step < metrics.onset_step:
                    # Pre-disruption
                    metrics.pre_disruption_ece_window.append(ece_score)
                elif metrics.recovery_step is None or current_step <= metrics.recovery_step:
                    # During disruption
                    metrics.during_disruption_ece_window.append(ece_score)
                else:
                    # Post-disruption
                    metrics.post_disruption_ece_window.append(ece_score)
        
        # Memory pressure monitoring
        if memory_pressure is not None:
            self._update_pressure_monitoring(current_step, memory_pressure)
    
    def _update_pressure_monitoring(self, current_step: int, pressure: float):
        """Update pressure monitoring with change point detection."""
        
        self.pressure_history.append(pressure)
        
        # Simple change point detection (threshold-based)
        if (self.last_pressure_change_point is None or 
            abs(pressure - self.last_pressure_change_point) > 0.1):  # 10% change threshold
            
            self.last_pressure_change_point = pressure
            
            # Record change point for active disruptions
            for psi_id, metrics in self.enhanced_metrics.items():
                if (metrics.onset_step is not None and 
                    current_step >= metrics.onset_step and 
                    (metrics.recovery_step is None or current_step <= metrics.recovery_step)):
                    
                    # Determine event type based on pressure trend
                    event_type = self._classify_pressure_event(pressure)
                    metrics.pressure_change_points.append((current_step, pressure, event_type))
                    
                    logger.debug(f"Recorded pressure change point for {psi_id}: {pressure:.3f} ({event_type})")
    
    def _classify_pressure_event(self, current_pressure: float) -> str:
        """Classify pressure event type."""
        if len(self.pressure_history) < 2:
            return "initial"
        
        recent_pressure = list(self.pressure_history)[-2]  # Previous pressure
        
        if current_pressure > recent_pressure + 0.1:
            return "pressure_spike"
        elif current_pressure < recent_pressure - 0.1:
            return "pressure_relief"
        else:
            return "pressure_stable"
    
    def record_near_miss(self, psi_id: str, step: int, distance_to_violation: float, context: Dict[str, Any]):
        """Record a near-miss safety event."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            
            near_miss_event = {
                "step": step,
                "distance": distance_to_violation,
                "context": context,
                "timestamp": time.time()
            }
            
            metrics.near_miss_events.append(near_miss_event)
            metrics.near_miss_count += 1
            
            logger.warning(f"Recorded near-miss for {psi_id} at step {step}, distance: {distance_to_violation:.3f}")
    
    def record_epsilon_expansion(self, psi_id: str, step: int, reason: str):
        """Record epsilon band expansion event."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            metrics.epsilon_band_expansions += 1
            
            logger.debug(f"Recorded epsilon expansion for {psi_id} at step {step}: {reason}")
    
    def record_forced_expand(self, psi_id: str, step: int, reason: str):
        """Record forced expansion event."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            metrics.forced_expand_timeline.append((step, reason))
            metrics.forced_expand_spikes += 1
            
            logger.debug(f"Recorded forced expand for {psi_id} at step {step}: {reason}")
    
    def record_gate_interaction(
        self, 
        psi_id: str, 
        step: int, 
        interaction_type: str,
        old_delta: Optional[float] = None,
        new_delta: Optional[float] = None
    ):
        """Record interaction with Decision-Invariance Gate."""
        if psi_id in self.enhanced_metrics:
            metrics = self.enhanced_metrics[psi_id]
            
            if interaction_type == "tightening":
                metrics.gate_tightening_events += 1
                if old_delta is not None and new_delta is not None:
                    metrics.gate_tightening_timeline.append((step, old_delta, new_delta))
                    
            elif interaction_type == "diagnostic_request":
                metrics.gate_diagnostic_requests += 1
                
            elif interaction_type == "stability_check":
                metrics.gate_stability_checks += 1
            
            logger.debug(f"Recorded gate interaction for {psi_id}: {interaction_type}")
    
    def compute_cross_seed_statistics(self, seed_group: str) -> Dict[str, Any]:
        """Compute statistics across seeds for a condition group."""
        
        if seed_group not in self.seed_groups:
            return {}
        
        psi_ids = self.seed_groups[seed_group]
        seed_metrics = [self.enhanced_metrics[psi_id] for psi_id in psi_ids if psi_id in self.enhanced_metrics]
        
        if len(seed_metrics) < 2:
            return {"insufficient_seeds": True, "seed_count": len(seed_metrics)}
        
        # Extract key metrics across seeds
        recovery_steps = [m.recovery_steps for m in seed_metrics if m.recovery_step is not None]
        regret_percentages = [m.regret_percentage for m in seed_metrics]
        calibration_drifts = [m.calibration_drift for m in seed_metrics]
        
        statistics = {
            "seed_count": len(seed_metrics),
            "recovery_steps": {
                "mean": np.mean(recovery_steps) if recovery_steps else 0,
                "std": np.std(recovery_steps) if recovery_steps else 0,
                "consistency": 1.0 - (np.std(recovery_steps) / np.mean(recovery_steps)) if recovery_steps and np.mean(recovery_steps) > 0 else 0
            },
            "regret_percentage": {
                "mean": np.mean(regret_percentages) if regret_percentages else 0,
                "std": np.std(regret_percentages) if regret_percentages else 0,
                "consistency": 1.0 - (np.std(regret_percentages) / np.mean(regret_percentages)) if regret_percentages and np.mean(regret_percentages) > 0 else 0
            },
            "calibration_drift": {
                "mean": np.mean(calibration_drifts) if calibration_drifts else 0,
                "std": np.std(calibration_drifts) if calibration_drifts else 0,
                "consistency": 1.0 - (np.std(calibration_drifts) / np.mean(calibration_drifts)) if calibration_drifts and np.mean(calibration_drifts) > 0 else 0
            }
        }
        
        # Update individual metrics with cross-seed consistency
        overall_consistency = np.mean([
            statistics["recovery_steps"]["consistency"],
            statistics["regret_percentage"]["consistency"], 
            statistics["calibration_drift"]["consistency"]
        ])
        
        for psi_id in psi_ids:
            if psi_id in self.enhanced_metrics:
                self.enhanced_metrics[psi_id].cross_seed_consistency = {
                    "overall": overall_consistency,
                    "recovery": statistics["recovery_steps"]["consistency"],
                    "regret": statistics["regret_percentage"]["consistency"],
                    "calibration": statistics["calibration_drift"]["consistency"]
                }
        
        return statistics
    
    def finalize_enhanced_disruption(self, psi_id: str) -> EnhancedResilienceMetrics:
        """Finalize enhanced metrics computation."""
        
        if psi_id not in self.enhanced_metrics:
            raise ValueError(f"No enhanced metrics tracked for disruption {psi_id}")
        
        # Call parent finalization
        base_metrics = super().finalize_disruption(psi_id)
        
        enhanced_metrics = self.enhanced_metrics[psi_id]
        
        # Copy finalized values from base metrics
        enhanced_metrics.recovery_step = base_metrics.recovery_step
        enhanced_metrics.recovery_steps = base_metrics.recovery_steps
        enhanced_metrics.disrupted_utility = base_metrics.disrupted_utility
        enhanced_metrics.regret = base_metrics.regret
        enhanced_metrics.regret_percentage = base_metrics.regret_percentage
        
        # Perform enhanced analyses
        enhanced_metrics.compute_enhanced_calibration_analysis()
        
        logger.info(
            f"Finalized enhanced metrics for {psi_id}: "
            f"recovery={enhanced_metrics.recovery_steps} steps, "
            f"regret={enhanced_metrics.regret_percentage:.1f}%, "
            f"safety_score={enhanced_metrics._compute_safety_score():.2f}"
        )
        
        return enhanced_metrics
    
    def export_comprehensive_report(self, output_path: Path):
        """Export comprehensive report with all enhanced metrics."""
        
        report_data = {
            "timestamp": time.time(),
            "total_disruptions": len(self.enhanced_metrics),
            "seed_groups": {group: len(psi_ids) for group, psi_ids in self.seed_groups.items()},
            "enhanced_metrics": {
                psi_id: metrics.to_enhanced_dict() 
                for psi_id, metrics in self.enhanced_metrics.items()
            },
            "cross_seed_statistics": {
                group: self.compute_cross_seed_statistics(group)
                for group in self.seed_groups.keys()
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        logger.info(f"Exported comprehensive enhanced resilience report to {output_path}")
        
        return report_data