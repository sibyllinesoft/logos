"""
Disruption Monitor - GLR/CUSUM Change-Point Detection for Disruption Response

Implements TODO.md step 2: Disruption monitor using statistics {ℓt, It, Et} to track
train likelihood, rank instability, and forced-expand rate. Maintains GLR score Gt 
for change-point detection and triggers diagnostic VOI probes when disruptions are detected.

Key Components:
1. DisruptionStatistics: Track ℓt, It, Et signals
2. GLRMonitor: Generalized Likelihood Ratio for change-point detection  
3. CUSUMMonitor: Cumulative Sum control for drift detection
4. DisruptionDetector: Orchestrates monitoring and response
5. DiagnosticProber: Executes diagnostic epistemics when disruption detected

Integration with existing systems:
- Uses existing VOI planner for diagnostic probes
- Integrates with Decision-Invariance Gate for stricter δ
- Works with CRM for forced expansion detection
- Provides signals to enhance disruption framework
"""

import time
import logging
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Callable
from enum import Enum
from collections import deque
import scipy.stats
from pathlib import Path
import json

logger = logging.getLogger(__name__)


@dataclass
class DisruptionStatistics:
    """
    Core disruption detection statistics per TODO.md:
    - ℓt = log p(train|h*): train likelihood under MAP hypothesis
    - It = rank_instability: rank instability measure  
    - Et = forced_expand_rate: rate of forced expansions
    """
    
    timestamp: float
    step: int
    
    # Core statistics
    train_log_likelihood: float         # ℓt = log p(train|h*)
    rank_instability: float            # It = rank instability measure
    forced_expand_rate: float          # Et = forced expansion rate
    
    # Supporting signals
    map_hypothesis_confidence: float = 0.0    # Confidence in MAP hypothesis  
    top_k_variance: float = 0.0              # Variance in top-K action scores
    expansion_pressure: float = 0.0          # Memory/context pressure
    
    # Composite signals
    composite_residual: float = 0.0          # Weighted combination
    z_score: float = 0.0                    # Standardized residual
    
    def compute_composite_residual(
        self, 
        weights: Dict[str, float] = None,
        baselines: Dict[str, float] = None
    ):
        """
        Compute composite residual signal for GLR.
        
        Combines ℓt, It, Et into single change-point detection signal.
        """
        if weights is None:
            weights = {"likelihood": 0.4, "instability": 0.4, "expand_rate": 0.2}
        
        if baselines is None:
            baselines = {"likelihood": 0.0, "instability": 0.0, "expand_rate": 0.0}
        
        # Normalize signals against baselines
        likelihood_delta = self.train_log_likelihood - baselines.get("likelihood", 0.0)
        instability_delta = self.rank_instability - baselines.get("instability", 0.0) 
        expand_delta = self.forced_expand_rate - baselines.get("expand_rate", 0.0)
        
        # Weighted combination (negative likelihood delta = worse fit)
        self.composite_residual = (
            weights["likelihood"] * (-likelihood_delta) +    # Negative = worse likelihood
            weights["instability"] * instability_delta +     # Positive = more instability
            weights["expand_rate"] * expand_delta             # Positive = more expansions
        )
    
    def compute_z_score(self, mean: float, std: float):
        """Compute standardized z-score for composite residual."""
        if std > 0:
            self.z_score = (self.composite_residual - mean) / std
        else:
            self.z_score = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize statistics for logging."""
        return {
            "timestamp": self.timestamp,
            "step": self.step,
            "train_log_likelihood": self.train_log_likelihood,
            "rank_instability": self.rank_instability,
            "forced_expand_rate": self.forced_expand_rate,
            "map_hypothesis_confidence": self.map_hypothesis_confidence,
            "top_k_variance": self.top_k_variance,
            "expansion_pressure": self.expansion_pressure,
            "composite_residual": self.composite_residual,
            "z_score": self.z_score
        }


class ChangePointDetector(ABC):
    """Abstract base for change-point detection algorithms."""
    
    @abstractmethod
    def update(self, statistics: DisruptionStatistics) -> float:
        """
        Update detector with new statistics.
        
        Args:
            statistics: Current disruption statistics
            
        Returns:
            Detection score (higher = more likely disruption)
        """
        pass
    
    @abstractmethod
    def is_change_detected(self, threshold: float) -> bool:
        """Check if change point is detected given threshold."""
        pass
    
    @abstractmethod
    def reset(self):
        """Reset detector state."""
        pass


class GLRMonitor(ChangePointDetector):
    """
    Generalized Likelihood Ratio (GLR) monitor for change-point detection.
    
    Implements the GLR statistic Gt = max(0, Gt-1 + Δ) where Δ is a 
    weighted z-score of disruption statistics.
    """
    
    def __init__(
        self,
        window_size: int = 10,
        weights: Dict[str, float] = None,
        decay_factor: float = 0.95
    ):
        self.window_size = window_size
        self.weights = weights or {"likelihood": 0.4, "instability": 0.4, "expand_rate": 0.2}
        self.decay_factor = decay_factor
        
        # GLR state
        self.g_score = 0.0                                    # Current GLR score
        self.history = deque(maxlen=window_size)             # Statistics history
        self.baselines = {"likelihood": 0.0, "instability": 0.0, "expand_rate": 0.0}
        
        # Running statistics for z-score computation
        self.residual_mean = 0.0
        self.residual_m2 = 0.0  # For Welford's online variance
        self.residual_count = 0
        
        logger.debug(f"GLR monitor initialized with window={window_size}, weights={weights}")
    
    def update(self, statistics: DisruptionStatistics) -> float:
        """Update GLR score with new statistics."""
        
        # Update running baselines (exponential moving average)
        if self.residual_count > 0:
            alpha = 1.0 - self.decay_factor
            self.baselines["likelihood"] = (
                self.decay_factor * self.baselines["likelihood"] + 
                alpha * statistics.train_log_likelihood
            )
            self.baselines["instability"] = (
                self.decay_factor * self.baselines["instability"] +
                alpha * statistics.rank_instability
            )
            self.baselines["expand_rate"] = (
                self.decay_factor * self.baselines["expand_rate"] +
                alpha * statistics.forced_expand_rate
            )
        else:
            # Initialize baselines
            self.baselines["likelihood"] = statistics.train_log_likelihood
            self.baselines["instability"] = statistics.rank_instability  
            self.baselines["expand_rate"] = statistics.forced_expand_rate
        
        # Compute composite residual
        statistics.compute_composite_residual(self.weights, self.baselines)
        
        # Update running statistics for z-score (Welford's method)
        self.residual_count += 1
        delta = statistics.composite_residual - self.residual_mean
        self.residual_mean += delta / self.residual_count
        delta2 = statistics.composite_residual - self.residual_mean
        self.residual_m2 += delta * delta2
        
        # Compute z-score
        if self.residual_count > 1:
            residual_variance = self.residual_m2 / (self.residual_count - 1)
            residual_std = np.sqrt(max(residual_variance, 1e-6))  # Avoid division by zero
        else:
            residual_std = 1.0
        
        statistics.compute_z_score(self.residual_mean, residual_std)
        
        # Update GLR: Gt = max(0, Gt-1 + Δ) where Δ is the z-score  
        delta = statistics.z_score
        self.g_score = max(0.0, self.g_score + delta)
        
        # Add to history
        self.history.append(statistics)
        
        logger.debug(
            f"GLR update: step={statistics.step}, residual={statistics.composite_residual:.3f}, "
            f"z_score={statistics.z_score:.2f}, G={self.g_score:.3f}"
        )
        
        return self.g_score
    
    def is_change_detected(self, threshold: float) -> bool:
        """Check if GLR score exceeds threshold."""
        return self.g_score > threshold
    
    def reset(self):
        """Reset GLR state."""
        self.g_score = 0.0
        self.history.clear()
        self.residual_mean = 0.0
        self.residual_m2 = 0.0
        self.residual_count = 0
        
        logger.debug("GLR monitor reset")
    
    def get_recent_peak(self) -> Tuple[float, int]:
        """Get recent peak GLR score and step."""
        if not self.history:
            return 0.0, 0
        
        # Find maximum GLR in recent history
        recent_scores = [
            (i, stats) for i, stats in enumerate(self.history)
            if hasattr(stats, 'glr_score')  # If we stored GLR scores
        ]
        
        if recent_scores:
            max_idx, max_stats = max(recent_scores, key=lambda x: getattr(x[1], 'glr_score', 0))
            return getattr(max_stats, 'glr_score', 0), max_stats.step
        else:
            return self.g_score, self.history[-1].step if self.history else 0


class CUSUMMonitor(ChangePointDetector):
    """
    Cumulative Sum (CUSUM) control chart for drift detection.
    
    Complements GLR with cumulative deviation tracking for 
    gradual changes vs sudden disruptions.
    """
    
    def __init__(
        self,
        reference_value: float = 0.0,
        drift_magnitude: float = 1.0,
        alpha: float = 0.05
    ):
        self.reference_value = reference_value
        self.drift_magnitude = drift_magnitude
        self.alpha = alpha
        
        # CUSUM state
        self.cusum_pos = 0.0  # Positive drift CUSUM
        self.cusum_neg = 0.0  # Negative drift CUSUM
        self.sample_count = 0
        
        # Control limits (will be set based on data)
        self.control_limit = None
        
        logger.debug(f"CUSUM monitor initialized with reference={reference_value}, drift={drift_magnitude}")
    
    def update(self, statistics: DisruptionStatistics) -> float:
        """Update CUSUM statistics."""
        
        observation = statistics.composite_residual
        self.sample_count += 1
        
        # Set control limit if not set (based on data variance)
        if self.control_limit is None and self.sample_count >= 10:
            # Estimate control limit from early observations
            self.control_limit = abs(self.drift_magnitude) * 2.0
        
        # Update CUSUM statistics
        # Positive CUSUM: detects upward drift
        self.cusum_pos = max(0.0, self.cusum_pos + observation - self.reference_value - self.drift_magnitude/2)
        
        # Negative CUSUM: detects downward drift  
        self.cusum_neg = max(0.0, self.cusum_neg - observation + self.reference_value - self.drift_magnitude/2)
        
        # Return maximum CUSUM as detection score
        cusum_score = max(self.cusum_pos, self.cusum_neg)
        
        logger.debug(
            f"CUSUM update: step={statistics.step}, obs={observation:.3f}, "
            f"C+={self.cusum_pos:.3f}, C-={self.cusum_neg:.3f}, score={cusum_score:.3f}"
        )
        
        return cusum_score
    
    def is_change_detected(self, threshold: float) -> bool:
        """Check if CUSUM score exceeds threshold."""
        if self.control_limit is None:
            return False
        
        effective_threshold = threshold * self.control_limit if self.control_limit > 0 else threshold
        return max(self.cusum_pos, self.cusum_neg) > effective_threshold
    
    def reset(self):
        """Reset CUSUM state."""
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self.sample_count = 0
        self.control_limit = None
        
        logger.debug("CUSUM monitor reset")


@dataclass
class DetectionEvent:
    """Event record when disruption is detected."""
    
    timestamp: float
    step: int
    detector_type: str        # "GLR", "CUSUM", "Combined"
    detection_score: float    # Detection strength
    threshold: float         # Threshold that was exceeded
    confidence: float        # Confidence in detection (0-1)
    statistics: DisruptionStatistics  # Statistics that triggered detection
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize detection event."""
        return {
            "timestamp": self.timestamp,
            "step": self.step,
            "detector_type": self.detector_type,
            "detection_score": self.detection_score,
            "threshold": self.threshold,
            "confidence": self.confidence,
            "statistics": self.statistics.to_dict()
        }


class DisruptionDetector:
    """
    Orchestrates multiple change-point detectors for robust disruption detection.
    
    Combines GLR and CUSUM monitors with consensus logic and triggers
    diagnostic probes when disruptions are detected.
    """
    
    def __init__(
        self,
        glr_threshold: float = 3.0,
        cusum_threshold: float = 2.0,
        consensus_mode: str = "either",  # "either", "both", "majority"
        enable_diagnostics: bool = True
    ):
        self.glr_threshold = glr_threshold
        self.cusum_threshold = cusum_threshold
        self.consensus_mode = consensus_mode
        self.enable_diagnostics = enable_diagnostics
        
        # Initialize detectors
        self.glr_monitor = GLRMonitor()
        self.cusum_monitor = CUSUMMonitor()
        
        # State tracking
        self.current_step = 0
        self.detection_history: List[DetectionEvent] = []
        self.in_disruption_state = False
        self.disruption_start_step: Optional[int] = None
        
        # Statistics history
        self.statistics_history: List[DisruptionStatistics] = []
        
        logger.info(
            f"Disruption detector initialized: GLR_threshold={glr_threshold}, "
            f"CUSUM_threshold={cusum_threshold}, consensus={consensus_mode}"
        )
    
    def update(
        self,
        train_log_likelihood: float,
        rank_instability: float, 
        forced_expand_rate: float,
        current_step: int,
        additional_signals: Dict[str, float] = None
    ) -> Optional[DetectionEvent]:
        """
        Update monitors with new statistics and check for disruption detection.
        
        Args:
            train_log_likelihood: ℓt = log p(train|h*)
            rank_instability: It = rank instability measure
            forced_expand_rate: Et = forced expansion rate 
            current_step: Current episode step
            additional_signals: Optional additional monitoring signals
            
        Returns:
            DetectionEvent if disruption detected, None otherwise
        """
        self.current_step = current_step
        
        # Create statistics object
        stats = DisruptionStatistics(
            timestamp=time.time(),
            step=current_step,
            train_log_likelihood=train_log_likelihood,
            rank_instability=rank_instability,
            forced_expand_rate=forced_expand_rate
        )
        
        # Add additional signals if provided
        if additional_signals:
            stats.map_hypothesis_confidence = additional_signals.get("map_confidence", 0.0)
            stats.top_k_variance = additional_signals.get("top_k_variance", 0.0)  
            stats.expansion_pressure = additional_signals.get("expansion_pressure", 0.0)
        
        # Update monitors
        glr_score = self.glr_monitor.update(stats)
        cusum_score = self.cusum_monitor.update(stats)
        
        # Check for detection
        glr_detected = self.glr_monitor.is_change_detected(self.glr_threshold)
        cusum_detected = self.cusum_monitor.is_change_detected(self.cusum_threshold)
        
        # Consensus logic
        disruption_detected = self._check_consensus(glr_detected, cusum_detected)
        
        # Store statistics
        self.statistics_history.append(stats)
        
        # Handle detection
        detection_event = None
        if disruption_detected and not self.in_disruption_state:
            # New disruption detected
            self.in_disruption_state = True
            self.disruption_start_step = current_step
            
            # Determine detection confidence
            confidence = self._compute_detection_confidence(glr_score, cusum_score)
            
            # Create detection event
            detection_event = DetectionEvent(
                timestamp=time.time(),
                step=current_step,
                detector_type=self._get_detector_type(glr_detected, cusum_detected),
                detection_score=max(glr_score, cusum_score),
                threshold=max(self.glr_threshold, self.cusum_threshold),
                confidence=confidence,
                statistics=stats
            )
            
            self.detection_history.append(detection_event)
            
            logger.warning(
                f"Disruption detected at step {current_step}: GLR={glr_score:.3f} "
                f"(>{self.glr_threshold}), CUSUM={cusum_score:.3f} (>{self.cusum_threshold}), "
                f"confidence={confidence:.2f}"
            )
        
        elif not disruption_detected and self.in_disruption_state:
            # Disruption ended
            self.in_disruption_state = False
            duration = current_step - (self.disruption_start_step or current_step)
            
            logger.info(
                f"Disruption ended at step {current_step}, duration={duration} steps"
            )
            
            self.disruption_start_step = None
        
        return detection_event
    
    def _check_consensus(self, glr_detected: bool, cusum_detected: bool) -> bool:
        """Apply consensus logic to detection signals."""
        if self.consensus_mode == "either":
            return glr_detected or cusum_detected
        elif self.consensus_mode == "both": 
            return glr_detected and cusum_detected
        elif self.consensus_mode == "majority":
            # For 2 detectors, this is equivalent to "both"
            return glr_detected and cusum_detected
        else:
            return glr_detected  # Default to GLR
    
    def _get_detector_type(self, glr_detected: bool, cusum_detected: bool) -> str:
        """Get string description of which detectors triggered."""
        if glr_detected and cusum_detected:
            return "GLR+CUSUM"
        elif glr_detected:
            return "GLR"
        elif cusum_detected:
            return "CUSUM"
        else:
            return "None"
    
    def _compute_detection_confidence(self, glr_score: float, cusum_score: float) -> float:
        """Compute confidence score for detection (0-1)."""
        
        # Confidence based on how much thresholds were exceeded
        glr_confidence = min(1.0, glr_score / (self.glr_threshold * 2.0)) if glr_score > 0 else 0.0
        cusum_confidence = min(1.0, cusum_score / (self.cusum_threshold * 2.0)) if cusum_score > 0 else 0.0
        
        # Combine confidences (max for "either", average for "both")
        if self.consensus_mode == "either":
            return max(glr_confidence, cusum_confidence)
        else:
            return (glr_confidence + cusum_confidence) / 2.0
    
    def get_current_scores(self) -> Dict[str, float]:
        """Get current detection scores."""
        return {
            "glr_score": self.glr_monitor.g_score,
            "cusum_score": max(self.cusum_monitor.cusum_pos, self.cusum_monitor.cusum_neg),
            "in_disruption": float(self.in_disruption_state),
            "disruption_duration": (
                self.current_step - self.disruption_start_step 
                if self.disruption_start_step is not None else 0
            )
        }
    
    def reset_detectors(self):
        """Reset all detectors to initial state."""
        self.glr_monitor.reset()
        self.cusum_monitor.reset()
        self.in_disruption_state = False
        self.disruption_start_step = None
        
        logger.info("All disruption detectors reset")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get detector performance statistics."""
        return {
            "total_detections": len(self.detection_history),
            "current_step": self.current_step,
            "in_disruption": self.in_disruption_state,
            "disruption_start": self.disruption_start_step,
            "detection_types": {
                dtype: len([d for d in self.detection_history if dtype in d.detector_type])
                for dtype in ["GLR", "CUSUM", "GLR+CUSUM"]
            },
            "average_confidence": (
                np.mean([d.confidence for d in self.detection_history]) 
                if self.detection_history else 0.0
            ),
            "glr_threshold": self.glr_threshold,
            "cusum_threshold": self.cusum_threshold,
            "consensus_mode": self.consensus_mode
        }
    
    def export_detection_log(self) -> List[Dict[str, Any]]:
        """Export detection event log for analysis."""
        return [event.to_dict() for event in self.detection_history]


class DiagnosticProber:
    """
    Executes diagnostic epistemics when disruption is detected.
    
    Interfaces with VOI system to execute cheap probes and forced expansions
    on sentinel refs when disruption monitor triggers.
    """
    
    def __init__(self, enable_probing: bool = True):
        self.enable_probing = enable_probing
        self.probe_history: List[Dict[str, Any]] = []
        self.current_step = 0
        
        logger.info(f"Diagnostic prober initialized, enabled={enable_probing}")
    
    def execute_diagnostic_response(
        self,
        detection_event: DetectionEvent,
        belief_state: Dict[str, Any],
        voi_scorer: Optional[Callable] = None,
        ref_expander: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        Execute diagnostic response to disruption detection.
        
        Args:
            detection_event: Detection that triggered response
            belief_state: Current belief state
            voi_scorer: Function to score VOI for refs
            ref_expander: Function to expand refs
            
        Returns:
            Dictionary with response actions taken
        """
        if not self.enable_probing:
            return {"action": "disabled", "probes_executed": 0}
        
        self.current_step = detection_event.step
        
        response_actions = {
            "detection_step": detection_event.step,
            "detection_score": detection_event.detection_score,
            "actions": [],
            "probes_executed": 0,
            "expansions_forced": 0,
            "timing_ms": 0.0
        }
        
        start_time = time.time()
        
        try:
            # Action 1: Execute cheap diagnostic probes
            if voi_scorer is not None:
                probe_results = self._execute_diagnostic_probes(
                    belief_state, voi_scorer, detection_event
                )
                response_actions["actions"].append(probe_results)
                response_actions["probes_executed"] = probe_results.get("n_probes", 0)
            
            # Action 2: Force expansion of sentinel refs
            if ref_expander is not None:
                expansion_results = self._force_sentinel_expansions(
                    belief_state, ref_expander, detection_event
                )
                response_actions["actions"].append(expansion_results)
                response_actions["expansions_forced"] = expansion_results.get("n_expansions", 0)
            
            # Action 3: Tighten Decision-Invariance Gate (handled by caller)
            response_actions["actions"].append({
                "type": "gate_tightening",
                "recommendation": "set expand_cap=2, delta=stricter"
            })
            
            response_actions["timing_ms"] = (time.time() - start_time) * 1000
            
            logger.info(
                f"Diagnostic response executed: {response_actions['probes_executed']} probes, "
                f"{response_actions['expansions_forced']} expansions in "
                f"{response_actions['timing_ms']:.1f}ms"
            )
            
        except Exception as e:
            logger.error(f"Diagnostic response failed: {e}")
            response_actions["error"] = str(e)
        
        # Log probe execution
        self.probe_history.append(response_actions)
        
        return response_actions
    
    def _execute_diagnostic_probes(
        self,
        belief_state: Dict[str, Any],
        voi_scorer: Callable,
        detection_event: DetectionEvent
    ) -> Dict[str, Any]:
        """Execute cheap diagnostic probes to gather information."""
        
        probe_results = {
            "type": "diagnostic_probes",
            "n_probes": 0,
            "refs_probed": [],
            "voi_scores": {},
            "probe_cost": 0.0
        }
        
        # Identify candidate refs for probing
        candidate_refs = self._identify_probe_candidates(belief_state, detection_event)
        
        # Execute probes on top candidates (limit to avoid excessive cost)
        max_probes = 3
        probed_refs = candidate_refs[:max_probes]
        
        for ref_id in probed_refs:
            try:
                # Execute cheap probe (mock implementation - would interface with VOI system)
                voi_score = voi_scorer(ref_id, belief_state)
                
                probe_results["refs_probed"].append(ref_id)
                probe_results["voi_scores"][ref_id] = voi_score
                probe_results["n_probes"] += 1
                probe_results["probe_cost"] += 0.1  # Cheap probe cost
                
                logger.debug(f"Diagnostic probe: ref={ref_id}, voi={voi_score:.3f}")
                
            except Exception as e:
                logger.warning(f"Probe failed for ref {ref_id}: {e}")
        
        return probe_results
    
    def _force_sentinel_expansions(
        self,
        belief_state: Dict[str, Any],
        ref_expander: Callable,
        detection_event: DetectionEvent
    ) -> Dict[str, Any]:
        """Force expansion of sentinel refs for diagnosis."""
        
        expansion_results = {
            "type": "forced_expansions", 
            "n_expansions": 0,
            "refs_expanded": [],
            "expansion_cost": 0.0
        }
        
        # Identify sentinel refs (high-confidence, low-expansion refs)
        sentinel_refs = self._identify_sentinel_refs(belief_state)
        
        # Force expand top sentinels (limit to avoid excessive cost)
        max_expansions = 2
        expand_refs = sentinel_refs[:max_expansions]
        
        for ref_id in expand_refs:
            try:
                # Force expansion (mock implementation)
                expanded_state = ref_expander(ref_id, belief_state)
                
                expansion_results["refs_expanded"].append(ref_id)
                expansion_results["n_expansions"] += 1
                expansion_results["expansion_cost"] += 1.0  # Standard expansion cost
                
                logger.debug(f"Forced expansion: ref={ref_id}")
                
            except Exception as e:
                logger.warning(f"Expansion failed for ref {ref_id}: {e}")
        
        return expansion_results
    
    def _identify_probe_candidates(
        self,
        belief_state: Dict[str, Any],
        detection_event: DetectionEvent
    ) -> List[str]:
        """Identify refs that are good candidates for diagnostic probes."""
        
        candidates = []
        
        # Look for refs in belief state
        if "refs" in belief_state:
            refs = belief_state["refs"]
            
            # Prioritize refs with moderate confidence (most informative)
            for ref_id, ref_data in refs.items():
                if isinstance(ref_data, dict):
                    confidence = ref_data.get("confidence", 0.5)
                    
                    # Target refs with 0.3 < confidence < 0.7 for maximum info gain
                    if 0.3 < confidence < 0.7:
                        candidates.append((ref_id, abs(confidence - 0.5)))  # Distance from 0.5
            
            # Sort by information potential (closest to 0.5 confidence first)
            candidates.sort(key=lambda x: x[1])
            candidates = [ref_id for ref_id, _ in candidates]
        
        return candidates
    
    def _identify_sentinel_refs(self, belief_state: Dict[str, Any]) -> List[str]:
        """Identify sentinel refs for forced expansion."""
        
        sentinels = []
        
        if "refs" in belief_state:
            refs = belief_state["refs"]
            
            # Look for high-confidence, unexpanded refs
            for ref_id, ref_data in refs.items():
                if isinstance(ref_data, dict):
                    confidence = ref_data.get("confidence", 0.0)
                    expanded = ref_data.get("expanded", False)
                    
                    # High confidence (>0.8) but not yet expanded = sentinel
                    if confidence > 0.8 and not expanded:
                        sentinels.append((ref_id, confidence))
            
            # Sort by confidence descending
            sentinels.sort(key=lambda x: x[1], reverse=True)
            sentinels = [ref_id for ref_id, _ in sentinels]
        
        return sentinels
    
    def get_probe_statistics(self) -> Dict[str, Any]:
        """Get diagnostic probe statistics."""
        if not self.probe_history:
            return {"total_responses": 0}
        
        total_probes = sum(response.get("probes_executed", 0) for response in self.probe_history)
        total_expansions = sum(response.get("expansions_forced", 0) for response in self.probe_history)
        total_cost = sum(
            sum(action.get("probe_cost", 0) + action.get("expansion_cost", 0) 
                for action in response.get("actions", []) if isinstance(action, dict))
            for response in self.probe_history
        )
        
        return {
            "total_responses": len(self.probe_history),
            "total_probes": total_probes,
            "total_expansions": total_expansions,
            "total_cost": total_cost,
            "average_probes_per_response": total_probes / len(self.probe_history),
            "average_expansions_per_response": total_expansions / len(self.probe_history),
            "enable_probing": self.enable_probing
        }