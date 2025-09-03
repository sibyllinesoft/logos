#!/usr/bin/env python3
"""
Latent Shift Detection and Re-probe Logic for LRM V5 Matrix

Implements KL divergence-based latent shift detection with re-probing as described
in the TODO.md plan for the matrix experiment.
"""

import numpy as np
import scipy.stats
from typing import Dict, Any, Tuple, Optional
import logging
import json

logger = logging.getLogger(__name__)


class LatentShiftDetector:
    """Detects latent shifts using KL divergence and manages re-probing."""
    
    def __init__(self, kl_threshold: float = 0.5, max_probes_per_floor: int = 1):
        self.kl_threshold = kl_threshold
        self.max_probes_per_floor = max_probes_per_floor
        self.allow_extra_reprobe = True  # Allow one extra re-probe beyond cap when shift detected
        
        # State tracking
        self.previous_posterior = None
        self.probe_count = 0
        self.shift_detected_at = None
        self.reprobe_attempts = []
        
    def reset_for_new_floor(self):
        """Reset detector state for a new floor."""
        self.previous_posterior = None
        self.probe_count = 0
        self.shift_detected_at = None
        self.reprobe_attempts = []
    
    def compute_kl_divergence(self, p_prev: Dict[str, Any], p_curr: Dict[str, Any]) -> float:
        """
        Compute KL divergence between two posterior distributions.
        
        For demonstration, we use entropy as a proxy for the full distribution.
        In practice, this would compute KL(p_prev || p_curr) for the actual posterior.
        """
        if not p_prev or not p_curr:
            return 0.0
        
        # Simplified KL computation using entropy change as proxy
        entropy_prev = p_prev.get('entropy', 1.0)
        entropy_curr = p_curr.get('entropy', 1.0)
        
        # Mock KL divergence based on entropy difference
        # In practice, this would be the actual KL divergence computation
        kl_divergence = abs(entropy_prev - entropy_curr) * 2.0
        
        # Add some realistic noise and scaling
        if entropy_prev > entropy_curr:
            # Moving from uncertain to certain - this is expected during probing
            kl_divergence *= 0.3
        else:
            # Moving from certain to uncertain - this suggests latent shift
            kl_divergence *= 1.5
        
        return kl_divergence
    
    def detect_shift(self, current_posterior: Dict[str, Any], puzzle_idx: int) -> bool:
        """
        Detect if a latent shift has occurred based on KL divergence.
        
        Args:
            current_posterior: Current latent belief state
            puzzle_idx: Current puzzle index in the floor
            
        Returns:
            True if shift detected, False otherwise
        """
        if self.previous_posterior is None:
            self.previous_posterior = current_posterior.copy()
            return False
        
        # Compute KL divergence
        kl_div = self.compute_kl_divergence(self.previous_posterior, current_posterior)
        
        logger.debug(f"Puzzle {puzzle_idx}: KL divergence = {kl_div:.3f} (threshold = {self.kl_threshold})")
        
        # Check if shift detected
        shift_detected = kl_div > self.kl_threshold
        
        if shift_detected and self.shift_detected_at is None:
            self.shift_detected_at = puzzle_idx
            logger.info(f"🔄 Latent shift detected at puzzle {puzzle_idx} (KL = {kl_div:.3f})")
        
        # Update previous posterior for next comparison
        self.previous_posterior = current_posterior.copy()
        
        return shift_detected
    
    def should_reprobe(self, puzzle_idx: int, current_posterior: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Determine if we should re-probe due to latent shift.
        
        Args:
            puzzle_idx: Current puzzle index
            current_posterior: Current belief state
            
        Returns:
            (should_reprobe, reason) tuple
        """
        # Check for latent shift
        shift_detected = self.detect_shift(current_posterior, puzzle_idx)
        
        # Standard probe budget check
        if self.probe_count >= self.max_probes_per_floor and not self.allow_extra_reprobe:
            return False, "probe_budget_exceeded"
        
        # Re-probe logic after shift detection
        if self.shift_detected_at is not None:
            puzzles_since_shift = puzzle_idx - self.shift_detected_at
            
            # Re-probe within 2 puzzles of shift detection (as per TODO.md)
            if puzzles_since_shift <= 2:
                # Allow extra re-probe beyond normal cap if shift was detected
                if self.probe_count >= self.max_probes_per_floor and self.allow_extra_reprobe:
                    logger.info(f"🔄 Allowing extra re-probe due to latent shift (budget exceeded but shift detected)")
                    return True, "reprobe_after_shift_extra"
                elif self.probe_count < self.max_probes_per_floor:
                    return True, "reprobe_after_shift_normal"
        
        # Standard probing logic (early in floor, high uncertainty)
        if (puzzle_idx < 3 and 
            self.probe_count < self.max_probes_per_floor and
            current_posterior.get('entropy', 0.0) > 0.5):
            return True, "standard_probe"
        
        return False, "no_reprobe_needed"
    
    def record_probe(self, puzzle_idx: int, reprobe_reason: str):
        """Record that a probe was attempted."""
        self.probe_count += 1
        
        reprobe_info = {
            "puzzle_idx": puzzle_idx,
            "probe_number": self.probe_count,
            "reason": reprobe_reason,
            "shift_detected_at": self.shift_detected_at,
            "puzzles_since_shift": puzzle_idx - self.shift_detected_at if self.shift_detected_at else None
        }
        
        self.reprobe_attempts.append(reprobe_info)
        logger.debug(f"Probe #{self.probe_count} at puzzle {puzzle_idx}: {reprobe_reason}")
    
    def get_reprobe_stats(self) -> Dict[str, Any]:
        """Get statistics about re-probing behavior."""
        if not self.reprobe_attempts:
            return {
                "reprobe_triggered": False,
                "reprobe_within_2_puzzles": False,
                "total_probes": 0,
                "shift_detected": self.shift_detected_at is not None
            }
        
        # Check if any re-probe happened within 2 puzzles of shift
        reprobe_within_2 = False
        if self.shift_detected_at is not None:
            for attempt in self.reprobe_attempts:
                if (attempt["shift_detected_at"] is not None and
                    attempt["puzzles_since_shift"] is not None and
                    attempt["puzzles_since_shift"] <= 2):
                    reprobe_within_2 = True
                    break
        
        return {
            "reprobe_triggered": len(self.reprobe_attempts) > 0,
            "reprobe_within_2_puzzles": reprobe_within_2,
            "total_probes": self.probe_count,
            "shift_detected": self.shift_detected_at is not None,
            "shift_detected_at": self.shift_detected_at,
            "reprobe_attempts": self.reprobe_attempts.copy()
        }


def simulate_floor_with_enhanced_shift_detection(
    floor_data: Dict[str, Any], 
    config: Dict[str, Any],
    rng: np.random.Generator
) -> Dict[str, Any]:
    """
    Enhanced floor simulation with proper latent shift detection and re-probing.
    
    This implements the pseudocode from TODO.md:
    ```python
    if z_entropy > tau and probes_used < max_probes:
        e = argmax_e VOI_hat(e|B)/cost(e) over proposal_k
        if VOI_hat/cost > ΔQ_world/cost_world:
            take_epistemic(e)
    else:
        take_world(a*)
    # latent shift detection
    if KL(z_post_prev || z_post_now) > shift_thresh:
        allow_reprobe_extra = True
    ```
    """
    
    # Initialize shift detector
    shift_detector = LatentShiftDetector(
        kl_threshold=config.get('latent_shift', {}).get('kl_threshold', 0.5),
        max_probes_per_floor=config.get('policy', {}).get('epistemics', {}).get('max_probes_per_floor', 1)
    )
    
    template = floor_data["template"]
    true_latent = floor_data["latent"]["true_value"]
    
    # Generate puzzles
    num_puzzles = rng.integers(5, 11)  # 5-10 puzzles per floor
    
    floor_results = {
        "floor_id": floor_data["floor_id"],
        "template": template,
        "latent_shift_occurred": False,
        "reprobe_stats": {},
        "puzzle_results": [],
        "unlock_success": False,
        "total_queries": 0,
        "probe_efficiency": 0.0
    }
    
    # Simulate latent shift
    shift_step = None
    if config.get('env', {}).get('latent_shift_prob', 0.1) > rng.random() and num_puzzles > 2:
        shift_step = rng.integers(2, num_puzzles)
        floor_results["latent_shift_occurred"] = True
    
    # Current belief state (mock)
    current_posterior = {"entropy": 1.0, "confidence": 0.1}
    
    # Simulate puzzle sequence
    successful_puzzles = 0
    total_queries = 0
    
    for puzzle_idx in range(num_puzzles):
        
        # Apply latent shift if scheduled
        if shift_step == puzzle_idx:
            # Simulate belief becoming uncertain again
            current_posterior = {"entropy": 1.2, "confidence": 0.05}
            logger.info(f"🔄 Latent shift occurred at puzzle {puzzle_idx}")
        
        # Check if we should probe
        should_probe, reprobe_reason = shift_detector.should_reprobe(puzzle_idx, current_posterior)
        
        puzzle_result = {
            "puzzle_idx": puzzle_idx,
            "epistemic_query": should_probe,
            "reprobe_reason": reprobe_reason if should_probe else None,
            "success": False,
            "queries_used": 0
        }
        
        if should_probe:
            shift_detector.record_probe(puzzle_idx, reprobe_reason)
            
            # Simulate epistemic observation
            if rng.random() > 0.1:  # 90% success rate for probes
                # Update belief after successful probe
                current_posterior = {
                    "entropy": max(0.1, current_posterior["entropy"] - 0.6),
                    "confidence": min(0.9, current_posterior["confidence"] + 0.4)
                }
            
            puzzle_result["queries_used"] += 1
        
        # Puzzle solving phase
        base_success_prob = 0.15 if shift_step == puzzle_idx else 0.25
        
        # Boost if we have good latent belief
        if current_posterior["confidence"] > 0.6:
            base_success_prob *= 2.5
        
        puzzle_result["success"] = rng.random() < base_success_prob
        puzzle_result["queries_used"] += rng.integers(1, 4)
        
        if puzzle_result["success"]:
            successful_puzzles += 1
        
        total_queries += puzzle_result["queries_used"]
        floor_results["puzzle_results"].append(puzzle_result)
    
    # Calculate final metrics
    floor_results["unlock_success"] = successful_puzzles >= max(1, num_puzzles // 2)
    floor_results["total_queries"] = total_queries
    floor_results["reprobe_stats"] = shift_detector.get_reprobe_stats()
    
    # Probe efficiency (ΔRisk/ms)
    if shift_detector.probe_count > 0:
        risk_reduction = 0.3 * shift_detector.probe_count  # Mock risk reduction
        probe_time_ms = 50 * shift_detector.probe_count    # Mock probe time
        floor_results["probe_efficiency"] = risk_reduction / probe_time_ms
    
    return floor_results


if __name__ == "__main__":
    # Test the latent shift detection
    logging.basicConfig(level=logging.INFO)
    
    rng = np.random.default_rng(42)
    
    floor_data = {
        "floor_id": "test_001",
        "template": "numeric", 
        "latent": {"type": "real", "true_value": 1.5}
    }
    
    config = {
        "env": {"latent_shift_prob": 0.5},
        "policy": {"epistemics": {"max_probes_per_floor": 1}},
        "latent_shift": {"kl_threshold": 0.5}
    }
    
    result = simulate_floor_with_enhanced_shift_detection(floor_data, config, rng)
    
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_numpy(x) for x in obj]
        return obj
    
    result = convert_numpy(result)
    print(json.dumps(result, indent=2))