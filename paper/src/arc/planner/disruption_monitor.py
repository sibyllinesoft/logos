"""
Disruption Monitor and Planner Integration

Implements TODO.md sections 2-3: disruption monitoring with GLR detection
and surgical planner modifications for adaptive response.

Core Components:
1. DisruptionStatistics: Statistics collection (ℓ_t, I_t, E_t)
2. GLRDisruptionMonitor: Change-point detection with weighted z-score
3. PlannerDisruptionAdapter: Surgical modifications to planner loop
4. AdaptiveMechanisms: VOI probe prioritization and parameter adjustment

Integration Requirements:
- Extends existing planner loop with minimal disruption
- Uses existing Decision-Invariance Gate
- Maintains safety invariants (dominance=0, rank stability)
"""

import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable
from enum import Enum

logger = logging.getLogger(__name__)


@dataclass
class DisruptionStatistics:
    """
    Core disruption detection statistics per TODO.md specification.
    
    Statistics:
    - ℓ_t = log p(train|h*): training likelihood of MAP hypothesis
    - I_t = rank instability measure (top-K hypothesis ranking changes)
    - E_t = forced expansion rate (expansions triggered by instability)
    """
    timestamp: float
    step: int
    
    # Core statistics (ℓ_t, I_t, E_t)
    train_log_likelihood: float      # ℓ_t = log p(train|h*)
    rank_instability: float          # I_t = instability in top-K rankings
    forced_expand_rate: float        # E_t = rate of forced expansions
    
    # Additional monitoring signals
    map_hypothesis_confidence: float = 0.0
    top_k_variance: float = 0.0
    expansion_pressure: float = 0.0
    memory_pressure: float = 0.0
    cost_pressure: float = 0.0
    
    def to_vector(self, weights: Dict[str, float] = None) -> np.ndarray:
        """Convert to weighted feature vector for GLR detection."""
        if weights is None:
            weights = {
                "train_log_likelihood": 1.0,
                "rank_instability": 2.0,      # Higher weight for instability
                "forced_expand_rate": 1.5,
                "map_confidence": 0.5,
                "top_k_variance": 1.0,
                "expansion_pressure": 1.2
            }
        
        vector = np.array([
            self.train_log_likelihood * weights.get("train_log_likelihood", 1.0),
            self.rank_instability * weights.get("rank_instability", 2.0),
            self.forced_expand_rate * weights.get("forced_expand_rate", 1.5),
            self.map_hypothesis_confidence * weights.get("map_confidence", 0.5),
            self.top_k_variance * weights.get("top_k_variance", 1.0),
            self.expansion_pressure * weights.get("expansion_pressure", 1.2)
        ])
        
        return vector


@dataclass
class DisruptionDetectionEvent:
    """Event record when disruption is detected."""
    timestamp: float
    step: int
    glr_score: float
    threshold: float
    confidence: float
    statistics: DisruptionStatistics
    detection_reason: str = ""


class GLRDisruptionMonitor:
    """
    Generalized Likelihood Ratio monitor for disruption detection.
    
    Implements GLR test with weighted z-score of disruption statistics:
    G_t = max(0, G_{t-1} + Δ) where Δ is weighted z-score of statistics vector.
    
    Detection occurs when G_t > τ (threshold).
    """
    
    def __init__(
        self,
        window_size: int = 50,
        min_samples: int = 10,
        decay_factor: float = 0.95,
        statistical_weights: Dict[str, float] = None
    ):
        self.window_size = window_size
        self.min_samples = min_samples
        self.decay_factor = decay_factor
        self.statistical_weights = statistical_weights or {
            "train_log_likelihood": 1.0,
            "rank_instability": 2.0,
            "forced_expand_rate": 1.5,
            "map_confidence": 0.5,
            "top_k_variance": 1.0,
            "expansion_pressure": 1.2
        }
        
        # GLR state
        self.g_score: float = 0.0  # Current GLR score G_t
        self.baseline_mean: Optional[np.ndarray] = None
        self.baseline_std: Optional[np.ndarray] = None
        
        # Statistics history
        self.statistics_history: List[DisruptionStatistics] = []
        self.detection_history: List[DisruptionDetectionEvent] = []
        
        logger.info(f"GLR disruption monitor initialized with window_size={window_size}")
    
    def update(self, statistics: DisruptionStatistics) -> float:
        """
        Update GLR monitor with new statistics and compute detection score.
        
        Args:
            statistics: Current disruption statistics
            
        Returns:
            Detection score (higher = more likely disruption)
        """
        self.statistics_history.append(statistics)
        
        # Convert to feature vector
        feature_vector = statistics.to_vector(self.statistical_weights)
        
        # Update baseline if we have enough samples
        if len(self.statistics_history) >= self.min_samples:
            self._update_baseline()
        
        # Compute GLR increment
        if self.baseline_mean is not None and self.baseline_std is not None:
            delta = self._compute_glr_increment(feature_vector)
            
            # Update GLR score: G_t = max(0, G_{t-1} + Δ)
            self.g_score = max(0.0, self.g_score * self.decay_factor + delta)
        else:
            # Not enough baseline data yet
            self.g_score = 0.0
        
        return self.g_score
    
    def is_disruption_detected(self, threshold: float) -> bool:
        """Check if disruption is detected given threshold τ."""
        return self.g_score > threshold
    
    def detect_disruption(
        self, 
        statistics: DisruptionStatistics, 
        threshold: float = 3.0
    ) -> Optional[DisruptionDetectionEvent]:
        """
        Update monitor and check for disruption detection.
        
        Args:
            statistics: Current disruption statistics
            threshold: Detection threshold τ
            
        Returns:
            DisruptionDetectionEvent if detected, None otherwise
        """
        score = self.update(statistics)
        
        if self.is_disruption_detected(threshold):
            # Compute detection confidence
            confidence = min(1.0, score / (threshold * 2.0))
            
            # Determine detection reason
            reason = self._analyze_detection_reason(statistics)
            
            event = DisruptionDetectionEvent(
                timestamp=time.time(),
                step=statistics.step,
                glr_score=score,
                threshold=threshold,
                confidence=confidence,
                statistics=statistics,
                detection_reason=reason
            )
            
            self.detection_history.append(event)
            
            logger.warning(
                f"Disruption detected at step {statistics.step}: GLR={score:.3f} > {threshold}, "
                f"confidence={confidence:.2f}, reason={reason}"
            )
            
            return event
        
        return None
    
    def _update_baseline(self):
        """Update baseline statistics from recent history."""
        if len(self.statistics_history) < self.min_samples:
            return
        
        # Use sliding window for baseline
        window = self.statistics_history[-self.window_size:]
        vectors = [s.to_vector(self.statistical_weights) for s in window]
        
        # Compute baseline mean and std
        baseline_matrix = np.array(vectors)
        self.baseline_mean = np.mean(baseline_matrix, axis=0)
        self.baseline_std = np.std(baseline_matrix, axis=0) + 1e-6  # Avoid division by zero
    
    def _compute_glr_increment(self, feature_vector: np.ndarray) -> float:
        """Compute GLR increment Δ as weighted z-score."""
        if self.baseline_mean is None or self.baseline_std is None:
            return 0.0
        
        # Compute z-score for each feature
        z_scores = (feature_vector - self.baseline_mean) / self.baseline_std
        
        # Weighted average of absolute z-scores
        weights = np.array(list(self.statistical_weights.values()))
        weights = weights / np.sum(weights)  # Normalize weights
        
        weighted_z_score = np.dot(np.abs(z_scores), weights)
        
        return weighted_z_score
    
    def _analyze_detection_reason(self, statistics: DisruptionStatistics) -> str:
        """Analyze which statistics triggered the detection."""
        if self.baseline_mean is None or self.baseline_std is None:
            return "insufficient_baseline"
        
        feature_vector = statistics.to_vector(self.statistical_weights)
        z_scores = np.abs((feature_vector - self.baseline_mean) / self.baseline_std)
        
        feature_names = [
            "train_log_likelihood", "rank_instability", "forced_expand_rate",
            "map_confidence", "top_k_variance", "expansion_pressure"
        ]
        
        # Find features with highest z-scores
        top_indices = np.argsort(z_scores)[-2:]  # Top 2 contributors
        reasons = [feature_names[i] for i in top_indices if z_scores[i] > 2.0]
        
        return "+".join(reasons) if reasons else "general_instability"
    
    def reset(self):
        """Reset monitor to initial state."""
        self.g_score = 0.0
        self.baseline_mean = None
        self.baseline_std = None
        self.statistics_history.clear()
        self.detection_history.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get monitor performance statistics."""
        return {
            "glr_score": self.g_score,
            "baseline_samples": len(self.statistics_history),
            "total_detections": len(self.detection_history),
            "has_baseline": self.baseline_mean is not None,
            "window_size": self.window_size,
            "min_samples": self.min_samples
        }


@dataclass
class AdaptiveParameters:
    """Adaptive parameters for disruption response."""
    expand_cap: int = 2           # Reduced expand capacity during disruption
    delta_threshold: float = 1e-5 # Stricter δ for invariance gate
    cost_multipliers: Dict[str, float] = field(default_factory=dict)
    voi_boost_factor: float = 2.0 # Boost for diagnostic VOI probes
    oracle_fallback: bool = False # Use alternative features if oracle down


class PlannerDisruptionAdapter:
    """
    Surgical modifications to planner loop for disruption response.
    
    Implements adaptive mechanisms when G_t > τ:
    - Elevate diagnostic VOI probes
    - Set expand_cap=2 and stricter δ
    - Adjust costs under memory/cost bursts
    - Route to alternative features for oracle outages
    """
    
    def __init__(
        self,
        glr_monitor: GLRDisruptionMonitor,
        disruption_threshold: float = 3.0,
        enable_adaptive_response: bool = True
    ):
        self.glr_monitor = glr_monitor
        self.disruption_threshold = disruption_threshold
        self.enable_adaptive_response = enable_adaptive_response
        
        # Adaptive state
        self.in_disruption_mode: bool = False
        self.disruption_start_step: Optional[int] = None
        self.baseline_parameters: Optional[AdaptiveParameters] = None
        self.current_parameters: AdaptiveParameters = AdaptiveParameters()
        
        # Response statistics
        self.disruption_episodes: int = 0
        self.total_adaptive_steps: int = 0
        self.successful_recoveries: int = 0
        
        logger.info(f"Planner disruption adapter initialized with threshold={disruption_threshold}")
    
    def process_planner_step(
        self,
        step: int,
        hypotheses: List[Any],
        training_data: List[Any],
        belief_state: Dict[str, Any],
        planner_context: Dict[str, Any]
    ) -> Tuple[AdaptiveParameters, Optional[DisruptionDetectionEvent]]:
        """
        Process one planner step with disruption monitoring and adaptation.
        
        Args:
            step: Current planner step
            hypotheses: Current beam of hypotheses
            training_data: Training data for likelihood computation
            belief_state: Current belief state
            planner_context: Additional planner context
            
        Returns:
            Tuple of (adaptive_parameters, detection_event)
        """
        # Collect disruption statistics
        statistics = self._collect_statistics(
            step, hypotheses, training_data, belief_state, planner_context
        )
        
        # Update GLR monitor and check for detection
        detection_event = self.glr_monitor.detect_disruption(
            statistics, self.disruption_threshold
        )
        
        # Update adaptive parameters based on detection
        if detection_event and not self.in_disruption_mode:
            # Enter disruption mode
            self._enter_disruption_mode(step, detection_event)
        elif not detection_event and self.in_disruption_mode:
            # Exit disruption mode
            self._exit_disruption_mode(step)
        
        # Update parameters if in disruption mode
        if self.in_disruption_mode and self.enable_adaptive_response:
            self._update_adaptive_parameters(statistics, detection_event)
            self.total_adaptive_steps += 1
        
        return self.current_parameters, detection_event
    
    def _collect_statistics(
        self,
        step: int,
        hypotheses: List[Any],
        training_data: List[Any],
        belief_state: Dict[str, Any],
        planner_context: Dict[str, Any]
    ) -> DisruptionStatistics:
        """Collect disruption statistics from planner state."""
        
        # ℓ_t = log p(train|h*): training likelihood of MAP hypothesis
        train_log_likelihood = 0.0
        if hypotheses:
            best_hypothesis = max(hypotheses, key=lambda h: getattr(h, 'combined_score', 0))
            train_log_likelihood = -getattr(best_hypothesis, 'likelihood_score', 0.0)
        
        # I_t = rank instability measure
        rank_instability = 0.0
        if len(hypotheses) >= 3:
            # Compute rank instability from hypothesis scores
            scores = [getattr(h, 'combined_score', 0.0) for h in hypotheses[:5]]
            if len(scores) > 1:
                rank_instability = np.std(scores) / (np.mean(scores) + 1e-6)
        
        # E_t = forced expansion rate  
        forced_expand_rate = planner_context.get('recent_expansions', 0) / max(
            planner_context.get('recent_steps', 1), 1
        )
        
        # Additional signals
        map_confidence = getattr(hypotheses[0], 'confidence', 0.0) if hypotheses else 0.0
        top_k_variance = np.var([getattr(h, 'combined_score', 0.0) for h in hypotheses[:3]]) if len(hypotheses) >= 3 else 0.0
        expansion_pressure = belief_state.get('expansion_pressure', 0.0)
        memory_pressure = belief_state.get('memory_pressure', 0.0)
        cost_pressure = belief_state.get('cost_pressure', 0.0)
        
        return DisruptionStatistics(
            timestamp=time.time(),
            step=step,
            train_log_likelihood=train_log_likelihood,
            rank_instability=rank_instability,
            forced_expand_rate=forced_expand_rate,
            map_hypothesis_confidence=map_confidence,
            top_k_variance=top_k_variance,
            expansion_pressure=expansion_pressure,
            memory_pressure=memory_pressure,
            cost_pressure=cost_pressure
        )
    
    def _enter_disruption_mode(self, step: int, detection_event: DisruptionDetectionEvent):
        """Enter disruption response mode."""
        self.in_disruption_mode = True
        self.disruption_start_step = step
        self.disruption_episodes += 1
        
        # Store baseline parameters
        if self.baseline_parameters is None:
            self.baseline_parameters = AdaptiveParameters()
        
        logger.warning(
            f"Entering disruption mode at step {step}: GLR={detection_event.glr_score:.3f}, "
            f"reason={detection_event.detection_reason}"
        )
    
    def _exit_disruption_mode(self, step: int):
        """Exit disruption response mode."""
        duration = step - (self.disruption_start_step or step)
        
        self.in_disruption_mode = False
        self.successful_recoveries += 1
        
        # Restore baseline parameters
        if self.baseline_parameters:
            self.current_parameters = self.baseline_parameters
        
        logger.info(f"Exiting disruption mode at step {step}, duration={duration} steps")
    
    def _update_adaptive_parameters(
        self, 
        statistics: DisruptionStatistics, 
        detection_event: Optional[DisruptionDetectionEvent]
    ):
        """Update adaptive parameters based on current disruption state."""
        
        # Core adaptive mechanisms per TODO.md:
        
        # 1. Set expand_cap=2 and stricter δ in invariance gate
        self.current_parameters.expand_cap = 2
        self.current_parameters.delta_threshold = 1e-5
        
        # 2. Adjust costs under memory/cost bursts
        if statistics.memory_pressure > 0.8:
            self.current_parameters.cost_multipliers['memory'] = 2.0
            logger.debug("Elevated memory costs due to memory burst")
        
        if statistics.cost_pressure > 0.8:
            self.current_parameters.cost_multipliers['expansion'] = 1.5
            logger.debug("Elevated expansion costs due to cost pressure")
        
        # 3. Boost diagnostic VOI probes
        if detection_event and 'rank_instability' in detection_event.detection_reason:
            self.current_parameters.voi_boost_factor = 2.5
            logger.debug("Boosted VOI for diagnostic probes due to rank instability")
        
        # 4. Route to alternative features for oracle outages
        if detection_event and 'oracle' in detection_event.detection_reason.lower():
            self.current_parameters.oracle_fallback = True
            logger.debug("Enabled oracle fallback routing")
    
    def get_disruption_context(self) -> Dict[str, Any]:
        """Get current disruption context for planner integration."""
        return {
            "in_disruption_mode": self.in_disruption_mode,
            "glr_score": self.glr_monitor.g_score,
            "disruption_start_step": self.disruption_start_step,
            "adaptive_parameters": {
                "expand_cap": self.current_parameters.expand_cap,
                "delta_threshold": self.current_parameters.delta_threshold,
                "cost_multipliers": self.current_parameters.cost_multipliers,
                "voi_boost_factor": self.current_parameters.voi_boost_factor,
                "oracle_fallback": self.current_parameters.oracle_fallback
            }
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get adapter performance statistics."""
        return {
            "disruption_episodes": self.disruption_episodes,
            "total_adaptive_steps": self.total_adaptive_steps,
            "successful_recoveries": self.successful_recoveries,
            "currently_in_disruption": self.in_disruption_mode,
            "glr_monitor_stats": self.glr_monitor.get_statistics()
        }


def create_disruption_enhanced_planner_step(
    original_step_function: Callable,
    disruption_adapter: PlannerDisruptionAdapter
) -> Callable:
    """
    Create disruption-enhanced version of planner step function.
    
    Wraps the original planner step with disruption monitoring and adaptation
    while maintaining the original interface and behavior.
    """
    
    def enhanced_planner_step(
        step: int,
        hypotheses: List[Any],
        training_data: List[Any],
        belief_state: Dict[str, Any],
        **kwargs
    ) -> Any:
        """Enhanced planner step with disruption adaptation."""
        
        # Get planner context
        planner_context = kwargs.get('planner_context', {})
        
        # Process disruption monitoring and adaptation
        adaptive_params, detection_event = disruption_adapter.process_planner_step(
            step, hypotheses, training_data, belief_state, planner_context
        )
        
        # Inject adaptive parameters into planner context
        enhanced_context = planner_context.copy()
        enhanced_context['disruption_context'] = disruption_adapter.get_disruption_context()
        enhanced_context['adaptive_parameters'] = adaptive_params
        
        # Update kwargs with enhanced context
        kwargs['planner_context'] = enhanced_context
        
        # Apply adaptive parameter modifications to invariance gate if present
        if 'invariance_gate' in kwargs and adaptive_params.expand_cap != 10:  # Default expand_cap
            gate = kwargs['invariance_gate']
            if hasattr(gate, 'config'):
                # Temporarily modify gate config
                original_expand_cap = getattr(gate.config, 'expand_budget', 10)
                original_delta = getattr(gate.config, 'stability_threshold', 1e-4)
                
                gate.config.expand_budget = adaptive_params.expand_cap
                gate.config.stability_threshold = adaptive_params.delta_threshold
                
                try:
                    # Call original step function with modified parameters
                    result = original_step_function(step, hypotheses, training_data, belief_state, **kwargs)
                finally:
                    # Restore original parameters
                    gate.config.expand_budget = original_expand_cap
                    gate.config.stability_threshold = original_delta
                
                return result
        
        # Call original step function
        return original_step_function(step, hypotheses, training_data, belief_state, **kwargs)
    
    return enhanced_planner_step


# Pseudocode implementation as per TODO.md section 3
def disruption_aware_planner_pseudocode():
    """
    Pseudocode implementation of disruption-aware planner loop per TODO.md section 3.
    
    ```pseudo
    for step t:
      stats ← {residual=−loglik(train|MAP), instab=rank_instability(H,K=3), fx=forced_expand_rate}
      G ← max(0, G + w⋅zscore(stats))                    # disruption score
      if G > τ:
         prioritize(diagnostic_probes); expand_cap ← 2; δ ← δ_strict
         adjust_costs_if(memory_burst or cost_shock)
      (A,Q) ← score_topK(H); if not rank_stable(Q): expand_highest_VOI_ref()
      if rank_stable(Q) and dominance_witness≥0: commit() else continue
    ```
    """
    # Initialize disruption monitoring
    glr_monitor = GLRDisruptionMonitor()
    adapter = PlannerDisruptionAdapter(glr_monitor)
    
    G = 0.0  # GLR score
    tau = 3.0  # Detection threshold
    
    for t in range(max_steps):
        # Collect statistics
        stats = {
            'residual': -log_likelihood(training_data, map_hypothesis),
            'instab': rank_instability(hypotheses, K=3), 
            'fx': forced_expand_rate
        }
        
        # Update GLR score: G ← max(0, G + w⋅zscore(stats))
        G = max(0, G + weighted_zscore(stats))
        
        # Check for disruption
        if G > tau:
            # Prioritize diagnostic probes
            prioritize_diagnostic_probes()
            
            # Set expand_cap=2 and stricter δ
            expand_cap = 2
            delta = delta_strict  # e.g., 1e-5
            
            # Adjust costs if memory burst or cost shock
            if memory_burst or cost_shock:
                adjust_costs()
        
        # Score top-K hypotheses
        A, Q = score_topK(hypotheses)
        
        # Check rank stability
        if not rank_stable(Q):
            expand_highest_VOI_ref()
            continue
        
        # Check dominance witness for commit decision
        if rank_stable(Q) and dominance_witness >= 0:
            commit()
            break
        else:
            continue
    
    return final_hypothesis