"""
Stage B Scheduler Mode Implementation  
====================================

Implements Stage B (36h) of the epsilon 0.20 experimental protocol:
- Re-enable scheduler with radius r=0.015 (≈1.5% per knob)
- Max one accept/12h with comprehensive acceptance test
- Acceptance test: dominance==0 ∧ p95_latency≤budget ∧ ECE in-bounds ∧ LCB(ΔU)≥0 
                   ∧ ∀slices: Δ(struggle_mass_s) ≤ 0 ∧ max{Δ(DNMR, RIH, DCR)} ≤ +0.2pp
- Revert on failure with r ← r/2

Key Components:
1. TrustRegionScheduler: Manages theta updates with trust region constraints
2. AcceptanceTestValidator: Comprehensive acceptance test implementation
3. AttributionMonitor: Tracks DNMR/DCR/RIH/FEO/HDG patterns
4. StageBExecutor: Orchestrates Stage B execution with 12h window validation
"""

import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Union
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict, deque
import scipy.stats
from enum import Enum
import copy

# Import from Stage A
from .stage_a_shadow_mode import (
    ExecutionStage, SliceMetrics, StruggleMassMonitor, 
    QualityGateResult, ShadowModeExecutor
)

logger = logging.getLogger(__name__)


@dataclass
class ThetaUpdate:
    """Represents a theta parameter update proposal."""
    
    update_id: str
    timestamp: float
    
    # Update details
    current_theta: Dict[str, float]
    proposed_theta: Dict[str, float]
    update_delta: Dict[str, float]
    
    # Trust region info
    trust_region_radius: float
    l2_norm_delta: float
    within_trust_region: bool
    
    # Update metadata
    optimizer_reason: str
    expected_improvement: float
    update_step: int
    
    def compute_l2_norm(self) -> float:
        """Compute L2 norm of parameter update."""
        deltas = list(self.update_delta.values())
        return np.sqrt(sum(d**2 for d in deltas))
    
    def check_trust_region(self) -> bool:
        """Check if update is within trust region."""
        self.l2_norm_delta = self.compute_l2_norm()
        self.within_trust_region = self.l2_norm_delta <= self.trust_region_radius
        return self.within_trust_region
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "update_id": self.update_id,
            "timestamp": self.timestamp,
            "current_theta": self.current_theta,
            "proposed_theta": self.proposed_theta,
            "update_delta": self.update_delta,
            "trust_region_radius": self.trust_region_radius,
            "l2_norm_delta": self.l2_norm_delta,
            "within_trust_region": self.within_trust_region,
            "optimizer_reason": self.optimizer_reason,
            "expected_improvement": self.expected_improvement,
            "update_step": self.update_step
        }


@dataclass
class AcceptanceTestResult:
    """Result of acceptance test evaluation."""
    
    test_id: str
    timestamp: float
    theta_update: ThetaUpdate
    
    # Test results
    passed: bool
    criteria_results: Dict[str, bool]
    measured_values: Dict[str, Any]
    
    # Decision details
    decision: str  # "accept", "reject", "revert"
    revert_reason: Optional[str] = None
    
    # Performance impact
    performance_impact: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "timestamp": self.timestamp,
            "theta_update": self.theta_update.to_dict(),
            "passed": self.passed,
            "criteria_results": self.criteria_results,
            "measured_values": self.measured_values,
            "decision": self.decision,
            "revert_reason": self.revert_reason,
            "performance_impact": self.performance_impact
        }


class TrustRegionScheduler:
    """
    Trust region scheduler with adaptive radius management.
    
    Implements the Stage B scheduler with:
    - Initial radius r=0.015 (≈1.5% per knob)
    - Max one accept per 12h window
    - Automatic radius reduction on revert: r ← r/2
    """
    
    def __init__(
        self,
        initial_theta: Dict[str, float],
        initial_radius: float = 0.015,
        max_accepts_per_12h: int = 1,
        min_radius: float = 0.001
    ):
        self.current_theta = copy.deepcopy(initial_theta)
        self.initial_theta = copy.deepcopy(initial_theta)
        self.initial_radius = initial_radius
        self.current_radius = initial_radius
        self.max_accepts_per_12h = max_accepts_per_12h
        self.min_radius = min_radius
        
        # Update tracking
        self.update_history: List[ThetaUpdate] = []
        self.acceptance_history: List[AcceptanceTestResult] = []
        self.total_updates_proposed = 0
        self.total_updates_accepted = 0
        
        # 12-hour window tracking
        self.window_duration_hours = 12
        self.accepts_in_current_window = 0
        self.current_window_start: Optional[float] = None
        
        logger.info(
            f"Trust region scheduler initialized: r={initial_radius:.3f}, "
            f"max_accepts_per_12h={max_accepts_per_12h}, theta_params={len(initial_theta)}"
        )
    
    def propose_theta_update(
        self,
        optimizer_reason: str,
        expected_improvement: float,
        proposed_delta: Dict[str, float]
    ) -> ThetaUpdate:
        """
        Propose a theta update within trust region constraints.
        
        Args:
            optimizer_reason: Reason for proposed update
            expected_improvement: Expected performance improvement  
            proposed_delta: Proposed parameter changes
            
        Returns:
            ThetaUpdate object with trust region validation
        """
        
        self.total_updates_proposed += 1
        
        # Create proposed theta
        proposed_theta = {}
        for param_name in self.current_theta:
            current_value = self.current_theta[param_name]
            delta = proposed_delta.get(param_name, 0.0)
            proposed_theta[param_name] = current_value + delta
        
        # Create update object
        update = ThetaUpdate(
            update_id=f"update_{self.total_updates_proposed:04d}",
            timestamp=time.time(),
            current_theta=copy.deepcopy(self.current_theta),
            proposed_theta=proposed_theta,
            update_delta=proposed_delta,
            trust_region_radius=self.current_radius,
            l2_norm_delta=0.0,  # Will be computed
            within_trust_region=False,  # Will be computed
            optimizer_reason=optimizer_reason,
            expected_improvement=expected_improvement,
            update_step=self.total_updates_proposed
        )
        
        # Validate trust region
        update.check_trust_region()
        
        # Add to history
        self.update_history.append(update)
        
        logger.info(
            f"Proposed theta update {update.update_id}: "
            f"L2_norm={update.l2_norm_delta:.4f}, trust_region={update.trust_region_radius:.4f}, "
            f"within_region={update.within_trust_region}"
        )
        
        return update
    
    def can_accept_update(self) -> Tuple[bool, str]:
        """
        Check if an update can be accepted based on 12h window constraints.
        
        Returns:
            (can_accept, reason)
        """
        
        current_time = time.time()
        
        # Initialize window if needed
        if self.current_window_start is None:
            self.current_window_start = current_time
            self.accepts_in_current_window = 0
            
        # Check if we need to start a new 12h window
        window_elapsed_hours = (current_time - self.current_window_start) / 3600
        if window_elapsed_hours >= self.window_duration_hours:
            # Start new window
            self.current_window_start = current_time
            self.accepts_in_current_window = 0
            window_elapsed_hours = 0
            
        # Check acceptance quota
        if self.accepts_in_current_window >= self.max_accepts_per_12h:
            remaining_hours = self.window_duration_hours - window_elapsed_hours
            return False, f"Max {self.max_accepts_per_12h} accepts per 12h reached. Window resets in {remaining_hours:.1f}h"
        
        return True, f"Can accept: {self.accepts_in_current_window}/{self.max_accepts_per_12h} in current window"
    
    def accept_theta_update(self, theta_update: ThetaUpdate) -> bool:
        """
        Accept a theta update and update current parameters.
        
        Args:
            theta_update: Update to accept
            
        Returns:
            True if accepted successfully
        """
        
        # Check if we can accept
        can_accept, reason = self.can_accept_update()
        if not can_accept:
            logger.warning(f"Cannot accept theta update {theta_update.update_id}: {reason}")
            return False
            
        # Check trust region
        if not theta_update.within_trust_region:
            logger.warning(
                f"Cannot accept theta update {theta_update.update_id}: "
                f"outside trust region (L2={theta_update.l2_norm_delta:.4f} > {theta_update.trust_region_radius:.4f})"
            )
            return False
        
        # Accept the update
        self.current_theta = copy.deepcopy(theta_update.proposed_theta)
        self.total_updates_accepted += 1
        self.accepts_in_current_window += 1
        
        logger.info(
            f"Accepted theta update {theta_update.update_id}: "
            f"accepts_in_window={self.accepts_in_current_window}/{self.max_accepts_per_12h}"
        )
        
        return True
    
    def revert_theta_update(self, theta_update: ThetaUpdate, reason: str) -> float:
        """
        Revert theta update and reduce trust region radius.
        
        Args:
            theta_update: Update to revert
            reason: Reason for reversion
            
        Returns:
            New trust region radius
        """
        
        # Revert to previous parameters (should already be current_theta if not accepted)
        # This is mainly for logging and state consistency
        
        # Reduce trust region radius: r ← r/2
        old_radius = self.current_radius
        self.current_radius = max(self.min_radius, self.current_radius / 2.0)
        
        logger.warning(
            f"Reverted theta update {theta_update.update_id}: {reason}. "
            f"Trust region radius: {old_radius:.4f} → {self.current_radius:.4f}"
        )
        
        return self.current_radius
    
    def get_scheduler_status(self) -> Dict[str, Any]:
        """Get current scheduler status."""
        
        current_time = time.time()
        window_elapsed_hours = 0
        if self.current_window_start:
            window_elapsed_hours = (current_time - self.current_window_start) / 3600
            
        return {
            "current_theta": self.current_theta,
            "current_radius": self.current_radius,
            "initial_radius": self.initial_radius,
            "total_updates_proposed": self.total_updates_proposed,
            "total_updates_accepted": self.total_updates_accepted,
            "acceptance_rate": (
                self.total_updates_accepted / self.total_updates_proposed 
                if self.total_updates_proposed > 0 else 0.0
            ),
            "current_window": {
                "accepts_in_window": self.accepts_in_current_window,
                "max_accepts_per_window": self.max_accepts_per_12h,
                "window_elapsed_hours": window_elapsed_hours,
                "window_duration_hours": self.window_duration_hours
            }
        }


@dataclass 
class AttributionMetrics:
    """Attribution analysis metrics for failure pattern detection."""
    
    dnmr: float = 0.0  # Does Not Meet Requirements
    dcr: float = 0.0   # Domain Constraint Rejection
    rih: float = 0.0   # Reasoning In Hindsight 
    feo: float = 0.0   # False Epistemic Optimization
    hdg: float = 0.0   # Hint Dependency Gap
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "dnmr": self.dnmr,
            "dcr": self.dcr, 
            "rih": self.rih,
            "feo": self.feo,
            "hdg": self.hdg
        }
    
    def max_delta(self, baseline: 'AttributionMetrics') -> float:
        """Compute maximum delta from baseline."""
        deltas = [
            abs(self.dnmr - baseline.dnmr),
            abs(self.dcr - baseline.dcr),
            abs(self.rih - baseline.rih),
            abs(self.feo - baseline.feo),
            abs(self.hdg - baseline.hdg)
        ]
        return max(deltas)


class AttributionMonitor:
    """
    Monitors attribution patterns for DNMR/DCR/RIH/FEO/HDG detection.
    
    Implements pattern detection from TODO.md attribution analysis.
    """
    
    def __init__(self):
        self.baseline_metrics = AttributionMetrics()
        self.current_metrics = AttributionMetrics()
        self.metrics_history: List[Tuple[float, AttributionMetrics]] = []
        
        # Pattern thresholds from TODO.md
        self.pattern_thresholds = {
            "dnmr_pockets": 0.015,      # 1.5% threshold
            "dcr_nibbles": 0.06,        # 6% threshold  
            "rih_spike": 0.13,          # 13% threshold
            "feo_spike": 0.08,          # 8% threshold
            "hdg_clusters": 0.05        # 5% threshold
        }
        
        logger.info("Attribution monitor initialized")
    
    def update_metrics(
        self,
        dnmr: float,
        dcr: float,
        rih: float,
        feo: float = 0.0,
        hdg: float = 0.0
    ):
        """Update current attribution metrics."""
        
        self.current_metrics = AttributionMetrics(
            dnmr=dnmr, dcr=dcr, rih=rih, feo=feo, hdg=hdg
        )
        
        # Add to history
        self.metrics_history.append((time.time(), copy.deepcopy(self.current_metrics)))
        
        # Set baseline from first measurement
        if not self.metrics_history or len(self.metrics_history) == 1:
            self.baseline_metrics = copy.deepcopy(self.current_metrics)
    
    def detect_patterns(self) -> Dict[str, Any]:
        """
        Detect attribution patterns based on current vs baseline metrics.
        
        Returns:
            Dictionary with detected patterns and recommended interventions
        """
        
        detected_patterns = {}
        
        # DNMR pockets persist
        if self.current_metrics.dnmr > self.pattern_thresholds["dnmr_pockets"]:
            detected_patterns["dnmr_pockets"] = {
                "detected": True,
                "current_value": self.current_metrics.dnmr,
                "threshold": self.pattern_thresholds["dnmr_pockets"],
                "recommended_action": "inspect_blackwell_witness_choices",
                "intervention": "forced_expand_targeted_slices",
                "validation": "margin_histogram_shift_right"
            }
        
        # DCR nibbles upward
        if self.current_metrics.dcr > self.pattern_thresholds["dcr_nibbles"]:
            detected_patterns["dcr_nibbles"] = {
                "detected": True,
                "current_value": self.current_metrics.dcr,
                "threshold": self.pattern_thresholds["dcr_nibbles"],
                "recommended_action": "regenerate_hidden_tests",
                "intervention": "hitting_set_conflicting_unsat_cores",
                "validation": "learned_voi_decoy_penalty"
            }
        
        # RIH/FEO spike
        rih_spike = self.current_metrics.rih > self.pattern_thresholds["rih_spike"]
        feo_spike = self.current_metrics.feo > self.pattern_thresholds["feo_spike"]
        
        if rih_spike or feo_spike:
            detected_patterns["rih_feo_spike"] = {
                "detected": True,
                "rih_current": self.current_metrics.rih,
                "feo_current": self.current_metrics.feo,
                "rih_threshold": self.pattern_thresholds["rih_spike"],
                "feo_threshold": self.pattern_thresholds["feo_spike"],
                "recommended_action": "rebalance_crm_index_query_vs_expand",
                "intervention": "retrain_voi_predictor_failing_slices",
                "validation": "ece_improvement_without_dnmr_increase"
            }
        
        # HDG clusters appear
        if self.current_metrics.hdg > self.pattern_thresholds["hdg_clusters"]:
            detected_patterns["hdg_clusters"] = {
                "detected": True,
                "current_value": self.current_metrics.hdg,
                "threshold": self.pattern_thresholds["hdg_clusters"],
                "recommended_action": "enforce_dual_view_stability",
                "intervention": "skeptical_hints_in_slice", 
                "validation": "time_to_solve_per_hint_bit"
            }
        
        return {
            "patterns_detected": len(detected_patterns),
            "detected_patterns": detected_patterns,
            "current_metrics": self.current_metrics.to_dict(),
            "baseline_metrics": self.baseline_metrics.to_dict(),
            "max_delta_from_baseline": self.current_metrics.max_delta(self.baseline_metrics)
        }


class AcceptanceTestValidator:
    """
    Comprehensive acceptance test validator for Stage B theta updates.
    
    Implements the acceptance test from TODO.md:
    accept θ' iff
        dominance==0 ∧ p95_latency≤budget ∧ ECE in-bounds ∧ LCB(ΔU)≥0
        ∧ ∀slices: Δ(struggle_mass_s) ≤ 0  
        ∧ max{Δ(DNMR, RIH, DCR)} ≤ +0.2pp
    else revert; r ← r/2
    """
    
    def __init__(
        self,
        struggle_mass_monitor: StruggleMassMonitor,
        attribution_monitor: AttributionMonitor
    ):
        self.struggle_mass_monitor = struggle_mass_monitor
        self.attribution_monitor = attribution_monitor
        
        # Test thresholds (from config)
        self.thresholds = {
            "dominance": 0,              # Exactly 0
            "p95_latency_ms": 1200,      # ≤1200ms budget
            "ece_max": 0.035,            # ECE in-bounds ≤3.5%
            "lcb_delta_u_min": 0.0,      # LCB(ΔU) ≥ 0
            "attribution_max_delta": 0.002  # max{Δ(DNMR,RIH,DCR)} ≤ +0.2pp
        }
        
        self.test_history: List[AcceptanceTestResult] = []
        self.tests_performed = 0
        
        logger.info("Acceptance test validator initialized")
    
    def run_acceptance_test(
        self,
        theta_update: ThetaUpdate,
        episode_metrics: Dict[str, Any]
    ) -> AcceptanceTestResult:
        """
        Run comprehensive acceptance test on theta update.
        
        Args:
            theta_update: Proposed theta update
            episode_metrics: Current episode metrics
            
        Returns:
            AcceptanceTestResult with pass/fail and detailed results
        """
        
        self.tests_performed += 1
        test_id = f"acceptance_test_{self.tests_performed:04d}"
        
        # Extract metrics
        dominance_violations = episode_metrics.get('dominance_violations', 0)
        p95_latency_ms = episode_metrics.get('p95_latency_ms', 0)
        ece = episode_metrics.get('ece', 0.0)
        lcb_delta_u = episode_metrics.get('lcb_delta_u', 0.0)
        
        # Initialize test result
        test_result = AcceptanceTestResult(
            test_id=test_id,
            timestamp=time.time(),
            theta_update=theta_update,
            passed=False,
            criteria_results={},
            measured_values={},
            decision="reject"
        )
        
        # Store measured values
        test_result.measured_values = {
            "dominance_violations": dominance_violations,
            "p95_latency_ms": p95_latency_ms,
            "ece": ece,
            "lcb_delta_u": lcb_delta_u
        }
        
        # Test 1: dominance==0
        dominance_ok = dominance_violations == self.thresholds["dominance"]
        test_result.criteria_results["dominance_zero"] = dominance_ok
        
        # Test 2: p95_latency≤budget
        latency_ok = p95_latency_ms <= self.thresholds["p95_latency_ms"]
        test_result.criteria_results["latency_budget"] = latency_ok
        
        # Test 3: ECE in-bounds
        ece_ok = ece <= self.thresholds["ece_max"]
        test_result.criteria_results["ece_bounds"] = ece_ok
        
        # Test 4: LCB(ΔU)≥0
        lcb_ok = lcb_delta_u >= self.thresholds["lcb_delta_u_min"]
        test_result.criteria_results["lcb_improvement"] = lcb_ok
        
        # Test 5: ∀slices: Δ(struggle_mass_s) ≤ 0
        struggle_mass_ok, per_slice_results = self.struggle_mass_monitor.validate_all_slices()
        test_result.criteria_results["struggle_mass_non_increase"] = struggle_mass_ok
        test_result.measured_values["struggle_mass_per_slice"] = per_slice_results
        
        # Test 6: max{Δ(DNMR, RIH, DCR)} ≤ +0.2pp
        attribution_patterns = self.attribution_monitor.detect_patterns()
        max_attribution_delta = attribution_patterns["max_delta_from_baseline"]
        attribution_ok = max_attribution_delta <= self.thresholds["attribution_max_delta"]
        test_result.criteria_results["attribution_bounds"] = attribution_ok
        test_result.measured_values["max_attribution_delta"] = max_attribution_delta
        test_result.measured_values["attribution_patterns"] = attribution_patterns
        
        # Overall pass/fail decision
        all_criteria_passed = all(test_result.criteria_results.values())
        test_result.passed = all_criteria_passed
        
        if all_criteria_passed:
            test_result.decision = "accept"
            logger.info(f"Acceptance test {test_id} PASSED - theta update will be accepted")
        else:
            test_result.decision = "reject"
            failed_criteria = [k for k, v in test_result.criteria_results.items() if not v]
            test_result.revert_reason = f"Failed criteria: {failed_criteria}"
            logger.warning(f"Acceptance test {test_id} FAILED - {test_result.revert_reason}")
        
        # Add to history
        self.test_history.append(test_result)
        
        return test_result
    
    def get_test_statistics(self) -> Dict[str, Any]:
        """Get acceptance test statistics."""
        
        if not self.test_history:
            return {"tests_performed": 0}
        
        # Overall statistics
        total_tests = len(self.test_history)
        passed_tests = sum(1 for test in self.test_history if test.passed)
        pass_rate = passed_tests / total_tests if total_tests > 0 else 0.0
        
        # Per-criteria failure rates
        criteria_failures = defaultdict(int)
        for test in self.test_history:
            for criterion, passed in test.criteria_results.items():
                if not passed:
                    criteria_failures[criterion] += 1
        
        criteria_failure_rates = {
            criterion: failures / total_tests
            for criterion, failures in criteria_failures.items()
        }
        
        return {
            "tests_performed": total_tests,
            "tests_passed": passed_tests,
            "pass_rate": pass_rate,
            "criteria_failure_rates": dict(criteria_failure_rates),
            "most_common_failure": max(criteria_failure_rates.items(), key=lambda x: x[1])[0] if criteria_failure_rates else None
        }


class StageBExecutor:
    """
    Orchestrates Stage B scheduler mode execution.
    
    Key responsibilities:
    1. Enable scheduler with trust region r=0.015
    2. Run acceptance tests with comprehensive criteria
    3. Track 12h window validation for promotion  
    4. Manage theta updates and reversions
    """
    
    def __init__(
        self,
        config_path: str,
        initial_theta: Dict[str, float],
        struggle_mass_monitor: StruggleMassMonitor
    ):
        """Initialize Stage B executor."""
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.stage_b_config = self.config['stage_b']
        self.trust_region_config = self.stage_b_config['trust_region']
        self.acceptance_config = self.stage_b_config['acceptance_test']
        
        # Initialize components
        self.trust_region_scheduler = TrustRegionScheduler(
            initial_theta=initial_theta,
            initial_radius=self.trust_region_config['radius'],
            max_accepts_per_12h=self.trust_region_config['max_accepts_per_12h']
        )
        
        self.attribution_monitor = AttributionMonitor()
        self.struggle_mass_monitor = struggle_mass_monitor
        
        self.acceptance_validator = AcceptanceTestValidator(
            struggle_mass_monitor=self.struggle_mass_monitor,
            attribution_monitor=self.attribution_monitor
        )
        
        # Execution state
        self.stage = ExecutionStage.STAGE_B_SCHEDULER
        self.start_time: Optional[float] = None
        self.duration_hours = self.stage_b_config['duration_hours']
        
        # 12h window tracking for promotion
        self.promotion_windows: List[Dict[str, Any]] = []
        self.current_window_start: Optional[float] = None
        self.window_duration_hours = 12
        
        # Episode tracking
        self.episodes_processed = 0
        
        logger.info(f"Stage B executor initialized for {self.duration_hours}h")
    
    def start_stage_b(self) -> Dict[str, Any]:
        """Start Stage B execution."""
        
        self.start_time = time.time()
        self.current_window_start = self.start_time
        self.stage = ExecutionStage.STAGE_B_SCHEDULER
        
        start_result = {
            "stage": self.stage.value,
            "start_time": self.start_time,
            "duration_hours": self.duration_hours,
            "epsilon": self.stage_b_config['epsilon'],
            "theta_frozen": self.stage_b_config['theta_frozen'],
            "scheduler_enabled": self.stage_b_config['scheduler_enabled'],
            "trust_region_radius": self.trust_region_config['radius'],
            "max_accepts_per_12h": self.trust_region_config['max_accepts_per_12h']
        }
        
        logger.info(f"Started Stage B scheduler mode: theta_frozen={start_result['theta_frozen']}, r={start_result['trust_region_radius']}")
        
        return start_result
    
    def process_episode_with_optimizer(
        self,
        episode_data: Dict[str, Any],
        optimizer_update: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process episode with optional optimizer-proposed theta update.
        
        Args:
            episode_data: Episode data including metrics
            optimizer_update: Optional theta update from optimizer
            
        Returns:
            Processing result with acceptance test results
        """
        
        if self.stage != ExecutionStage.STAGE_B_SCHEDULER:
            raise ValueError(f"Cannot process episodes in stage: {self.stage}")
            
        self.episodes_processed += 1
        
        # Update attribution metrics
        attribution_metrics = episode_data.get('attribution_metrics', {})
        if attribution_metrics:
            self.attribution_monitor.update_metrics(
                dnmr=attribution_metrics.get('dnmr', 0.0),
                dcr=attribution_metrics.get('dcr', 0.0), 
                rih=attribution_metrics.get('rih', 0.0),
                feo=attribution_metrics.get('feo', 0.0),
                hdg=attribution_metrics.get('hdg', 0.0)
            )
        
        # Update struggle mass (if available from Stage A monitor)
        slice_data = episode_data.get('slice_metrics', {})
        for slice_name, slice_metrics in slice_data.items():
            if slice_name in self.struggle_mass_monitor.slice_metrics:
                self.struggle_mass_monitor.update_slice_metrics(
                    slice_name=slice_name,
                    struggle_mass=slice_metrics.get('struggle_mass', 0.0),
                    success_rate=slice_metrics.get('success_rate', 0.0),
                    latency_ms=slice_metrics.get('latency_ms', 0.0),
                    dominance_violations=slice_metrics.get('dominance_violations', 0)
                )
        
        # Process optimizer update if provided
        acceptance_result = None
        theta_update_result = None
        
        if optimizer_update:
            theta_update_result = self._process_theta_update(optimizer_update, episode_data)
            if theta_update_result["acceptance_test"]:
                acceptance_result = theta_update_result["acceptance_test"]
        
        # Check 12h window status
        window_status = self._update_12h_window_status()
        
        result = {
            "episode": self.episodes_processed,
            "stage": self.stage.value,
            "elapsed_hours": (time.time() - self.start_time) / 3600 if self.start_time else 0,
            "scheduler_status": self.trust_region_scheduler.get_scheduler_status(),
            "theta_update_result": theta_update_result,
            "acceptance_test_result": acceptance_result.to_dict() if acceptance_result else None,
            "attribution_patterns": self.attribution_monitor.detect_patterns(),
            "struggle_mass_summary": self.struggle_mass_monitor.get_monitoring_summary(),
            "window_status": window_status,
            "promotion_readiness": self._check_promotion_readiness()
        }
        
        return result
    
    def _process_theta_update(
        self,
        optimizer_update: Dict[str, Any],
        episode_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process optimizer-proposed theta update."""
        
        # Create theta update proposal
        theta_update = self.trust_region_scheduler.propose_theta_update(
            optimizer_reason=optimizer_update.get('reason', 'optimizer_improvement'),
            expected_improvement=optimizer_update.get('expected_improvement', 0.0),
            proposed_delta=optimizer_update.get('proposed_delta', {})
        )
        
        # Check if we can accept updates in current window
        can_accept, window_reason = self.trust_region_scheduler.can_accept_update()
        
        acceptance_result = None
        final_decision = "skipped"
        
        if can_accept and theta_update.within_trust_region:
            # Run acceptance test
            acceptance_result = self.acceptance_validator.run_acceptance_test(
                theta_update=theta_update,
                episode_metrics=episode_data
            )
            
            if acceptance_result.passed:
                # Accept the update
                accepted = self.trust_region_scheduler.accept_theta_update(theta_update)
                final_decision = "accepted" if accepted else "quota_exceeded"
                
            else:
                # Reject and revert
                new_radius = self.trust_region_scheduler.revert_theta_update(
                    theta_update, 
                    acceptance_result.revert_reason or "acceptance_test_failed"
                )
                final_decision = "rejected_reverted"
                acceptance_result.decision = "revert"
                
        elif not theta_update.within_trust_region:
            final_decision = "outside_trust_region"
            
        else:
            final_decision = "quota_exceeded" 
            
        return {
            "theta_update": theta_update.to_dict(),
            "can_accept": can_accept,
            "window_reason": window_reason,
            "acceptance_test": acceptance_result,
            "final_decision": final_decision,
            "new_radius": self.trust_region_scheduler.current_radius
        }
    
    def _update_12h_window_status(self) -> Dict[str, Any]:
        """Update and check 12h window status for promotion criteria."""
        
        current_time = time.time()
        
        if self.current_window_start is None:
            self.current_window_start = current_time
            
        # Check if current window is complete
        window_elapsed_hours = (current_time - self.current_window_start) / 3600
        window_complete = window_elapsed_hours >= self.window_duration_hours
        
        if window_complete:
            # Evaluate current window
            window_result = self._evaluate_12h_window()
            self.promotion_windows.append(window_result)
            
            # Start new window
            self.current_window_start = current_time
            window_elapsed_hours = 0
            
        return {
            "current_window_elapsed_hours": window_elapsed_hours,
            "window_duration_hours": self.window_duration_hours,
            "completed_windows": len(self.promotion_windows),
            "consecutive_green_windows": self._count_consecutive_green_windows()
        }
    
    def _evaluate_12h_window(self) -> Dict[str, Any]:
        """Evaluate 12h window for green/red status."""
        
        # Get acceptance test statistics for this window
        test_stats = self.acceptance_validator.get_test_statistics()
        
        # Get current attribution patterns
        attribution_patterns = self.attribution_monitor.detect_patterns()
        
        # Get struggle mass status
        struggle_mass_valid, _ = self.struggle_mass_monitor.validate_all_slices()
        
        # Window criteria from config
        criteria = self.stage_b_config['promotion_criteria']['green_window_criteria']
        
        # Evaluate green window criteria
        green_criteria = {
            "struggle_mass_non_increase": struggle_mass_valid,
            "attribution_bounds_respected": attribution_patterns['patterns_detected'] == 0,
            "acceptance_test_pass_rate": (
                test_stats.get('pass_rate', 0.0) >= criteria.get('acceptance_test_pass_rate', 0.8)
            )
        }
        
        # Overall green status
        is_green_window = all(green_criteria.values())
        
        window_result = {
            "window_start": self.current_window_start,
            "window_end": time.time(),
            "is_green": is_green_window,
            "criteria": green_criteria,
            "test_statistics": test_stats,
            "attribution_patterns": attribution_patterns,
            "struggle_mass_valid": struggle_mass_valid
        }
        
        logger.info(f"12h window evaluated: green={is_green_window}, criteria={green_criteria}")
        
        return window_result
    
    def _count_consecutive_green_windows(self) -> int:
        """Count consecutive green windows from the end."""
        
        consecutive = 0
        for window in reversed(self.promotion_windows):
            if window['is_green']:
                consecutive += 1
            else:
                break
                
        return consecutive
    
    def _check_promotion_readiness(self) -> Dict[str, Any]:
        """Check if Stage B promotion criteria are met."""
        
        criteria = self.stage_b_config['promotion_criteria']
        
        # Time requirement
        elapsed_hours = (time.time() - self.start_time) / 3600 if self.start_time else 0
        time_requirement_met = elapsed_hours >= self.duration_hours
        
        # Consecutive green windows requirement
        consecutive_green = self._count_consecutive_green_windows()
        consecutive_requirement_met = consecutive_green >= criteria['consecutive_green_windows']
        
        # Correlation requirement (τ(D, latency) ≥ 0.6)
        # This would need to be implemented with episode data correlation analysis
        correlation_requirement_met = True  # Placeholder - needs implementation
        
        # Overall readiness
        all_criteria_met = (
            time_requirement_met and
            consecutive_requirement_met and
            correlation_requirement_met
        )
        
        readiness = {
            "ready_for_promotion": all_criteria_met,
            "criteria_status": {
                "time_requirement": {
                    "met": time_requirement_met,
                    "elapsed_hours": elapsed_hours,
                    "required_hours": self.duration_hours
                },
                "consecutive_green_windows": {
                    "met": consecutive_requirement_met,
                    "consecutive": consecutive_green,
                    "required": criteria['consecutive_green_windows']
                },
                "correlation_requirement": {
                    "met": correlation_requirement_met,
                    "details": "tau_d_latency_correlation_analysis_needed"
                }
            },
            "completed_windows": len(self.promotion_windows),
            "scheduler_statistics": self.trust_region_scheduler.get_scheduler_status(),
            "acceptance_test_statistics": self.acceptance_validator.get_test_statistics()
        }
        
        if all_criteria_met:
            logger.info("Stage B promotion criteria met - ready for final promotion")
        
        return readiness
    
    def get_stage_summary(self) -> Dict[str, Any]:
        """Get comprehensive Stage B summary."""
        
        elapsed_hours = (time.time() - self.start_time) / 3600 if self.start_time else 0
        
        return {
            "stage": self.stage.value,
            "elapsed_hours": elapsed_hours,
            "target_hours": self.duration_hours,
            "episodes_processed": self.episodes_processed,
            "scheduler_status": self.trust_region_scheduler.get_scheduler_status(),
            "acceptance_test_statistics": self.acceptance_validator.get_test_statistics(),
            "attribution_patterns": self.attribution_monitor.detect_patterns(),
            "struggle_mass_summary": self.struggle_mass_monitor.get_monitoring_summary(),
            "promotion_windows": self.promotion_windows,
            "consecutive_green_windows": self._count_consecutive_green_windows(),
            "promotion_readiness": self._check_promotion_readiness(),
            "config": {
                "epsilon": self.stage_b_config['epsilon'],
                "theta_frozen": self.stage_b_config['theta_frozen'],
                "scheduler_enabled": self.stage_b_config['scheduler_enabled'],
                "trust_region_radius": self.trust_region_scheduler.current_radius
            }
        }


# Example usage and integration functions
def create_stage_b_executor(
    config_path: str = None,
    initial_theta: Dict[str, float] = None,
    struggle_mass_monitor: StruggleMassMonitor = None
) -> StageBExecutor:
    """Create Stage B executor."""
    
    if config_path is None:
        config_path = "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
        
    if initial_theta is None:
        # Mock initial theta for demo
        initial_theta = {
            "learning_rate": 0.001,
            "temperature": 1.0,
            "exploration_coeff": 0.1,
            "voi_threshold": 0.05
        }
        
    if struggle_mass_monitor is None:
        # Create mock struggle mass monitor
        slice_names = ["phi_simple", "phi_medium", "phi_complex", "psi_baseline", "psi_variant"]
        struggle_mass_monitor = StruggleMassMonitor(slice_names)
        
    return StageBExecutor(config_path, initial_theta, struggle_mass_monitor)


def demo_stage_b_execution():
    """Demo Stage B execution with mock optimizer updates."""
    
    # Create executor
    executor = create_stage_b_executor()
    
    # Start Stage B
    start_result = executor.start_stage_b()
    print(f"Started Stage B: {start_result}")
    
    # Process episodes with occasional optimizer updates
    for episode in range(100):
        # Mock episode data
        episode_data = {
            "dominance_violations": 0,
            "p95_latency_ms": 1000,
            "ece": 0.025,
            "lcb_delta_u": 0.01,
            "attribution_metrics": {
                "dnmr": 0.01,
                "dcr": 0.02,
                "rih": 0.08,
                "feo": 0.03,
                "hdg": 0.01
            },
            "slice_metrics": {
                "phi_simple": {"struggle_mass": 0.08, "success_rate": 0.78},
                "phi_medium": {"struggle_mass": 0.10, "success_rate": 0.72}, 
                "phi_complex": {"struggle_mass": 0.15, "success_rate": 0.68}
            }
        }
        
        # Occasional optimizer update (every 10 episodes)
        optimizer_update = None
        if episode % 10 == 0:
            optimizer_update = {
                "reason": f"performance_improvement_episode_{episode}",
                "expected_improvement": 0.02,
                "proposed_delta": {
                    "learning_rate": np.random.normal(0, 0.005),
                    "temperature": np.random.normal(0, 0.01),
                    "exploration_coeff": np.random.normal(0, 0.002)
                }
            }
        
        # Process episode
        result = executor.process_episode_with_optimizer(episode_data, optimizer_update)
        
        if episode % 20 == 0:
            print(f"Episode {episode}: theta_updates_accepted={result['scheduler_status']['total_updates_accepted']}")
    
    # Get final summary
    summary = executor.get_stage_summary()
    print(f"Final summary: promotion_ready={summary['promotion_readiness']['ready_for_promotion']}")
    
    return executor


if __name__ == "__main__":
    # Run demo
    demo_executor = demo_stage_b_execution()