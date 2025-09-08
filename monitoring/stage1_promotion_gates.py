"""
Stage-1 Promotion Gates and Monitoring System

Implements comprehensive promotion gates for Stage-1 (Graph-Go PD) expansion:
- ΔU LCB ≥ 0 vs sampler
- struggle-mass ↓ in PD slices  
- τ(D, p95-latency) ≥ 0.6/family
- robustness slope (ΔU vs w) ≥ 0 up to D2
- SLOs green (dominance=0, ECE≤0.025, p95≤750ms)
- ARC transfer non-negative

From TODO.md: "Promote a stage when all hold: LCB(ΔU) ≥ 0, struggle-mass↓ per major slice, 
dominance=0, ECE in-bounds, p95 within budget, τ(D, p95-latency) ≥ 0.6, and ARC transfer non-negative"
"""

import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
import json
from pathlib import Path
import scipy.stats as stats
from datetime import datetime, timedelta

# Import our evaluation components
import sys
sys.path.append(str(Path(__file__).parent.parent))
from evaluation.arc_transfer_evaluator import ARCTransferEvaluator, ARCEvaluationConfig, ARCFamily
from curriculum.learning_scheduler import HumanLearningScheduler, DesirabilityConfig


class GateStatus(Enum):
    """Status of individual promotion gates"""
    PASS = "pass"
    FAIL = "fail"
    PENDING = "pending"
    NOT_APPLICABLE = "not_applicable"


class SliceType(Enum):
    """Major slice types for struggle-mass tracking"""
    GRAPH_GO_PD = "graph_go_pd"
    ARC_CURATED = "arc_curated"
    PS_HARD = "ps_hard"
    DIST_EST = "dist_est"
    GRAPH_OPT = "graph_opt"


@dataclass
class PerformanceMetrics:
    """Performance metrics for a time window"""
    timestamp: float
    
    # Core SLOs
    dominance_violations: int = 0
    ece_score: float = 0.0
    p95_latency_ms: float = 0.0
    
    # Transfer metrics
    delta_u: float = 0.0
    delta_u_lcb: float = 0.0
    
    # Struggle metrics per slice
    slice_struggle_mass: Dict[str, float] = field(default_factory=dict)
    
    # Robustness metrics
    robustness_slope: float = 0.0  # ΔU vs mask window w
    
    # Correlation metrics
    tau_d_latency: float = 0.0  # τ(D, p95-latency) Kendall's tau
    
    # Sample sizes for statistical validity
    sample_sizes: Dict[str, int] = field(default_factory=dict)


@dataclass
class GateResult:
    """Result of evaluating a single promotion gate"""
    gate_name: str
    status: GateStatus
    value: float
    threshold: float
    message: str
    details: Dict = field(default_factory=dict)


@dataclass
class PromotionDecision:
    """Overall promotion decision with detailed gate results"""
    stage_name: str
    timestamp: float
    eligible: bool
    gate_results: List[GateResult]
    overall_message: str
    
    # Additional context
    evaluation_window_hours: float
    total_samples: int
    confidence_level: float


class Stage1PromotionGates:
    """
    Stage-1 promotion gate system for Graph-Go PD domain expansion.
    
    Monitors and evaluates all promotion criteria with statistical rigor.
    """
    
    def __init__(self, 
                 evaluation_window_hours: float = 12.0,
                 confidence_level: float = 0.95):
        
        self.evaluation_window = evaluation_window_hours * 3600  # Convert to seconds
        self.confidence_level = confidence_level
        
        # Historical performance tracking
        self.performance_history: deque = deque(maxlen=1000)
        
        # Gate thresholds (from TODO.md)
        self.thresholds = {
            "delta_u_lcb": 0.0,           # LCB(ΔU) ≥ 0
            "dominance_violations": 0,     # dominance=0 (exactly zero)
            "ece_score": 0.025,           # ECE ≤ 0.025
            "p95_latency_ms": 750.0,      # p95 ≤ 750ms
            "tau_d_latency": 0.6,         # τ(D, p95-latency) ≥ 0.6
            "robustness_slope": 0.0,      # robustness slope ≥ 0
            "struggle_mass_decrease": 0.0, # struggle-mass must decrease
            "arc_transfer_lcb": 0.0       # ARC transfer LCB ≥ 0
        }
        
        # Slice tracking for struggle-mass
        self.slice_struggle_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
        # ARC transfer evaluator
        arc_config = ARCEvaluationConfig(
            promotion_thresholds={"graph_go_pd": 0.0}  # Stage-1: just need non-negative
        )
        self.arc_evaluator = ARCTransferEvaluator(arc_config)
        
        logging.info(f"Stage1PromotionGates initialized with {evaluation_window_hours}h window")
    
    def record_performance_sample(self, metrics: PerformanceMetrics):
        """Record a performance sample for gate evaluation"""
        
        self.performance_history.append(metrics)
        
        # Update slice struggle history
        for slice_name, struggle_value in metrics.slice_struggle_mass.items():
            self.slice_struggle_history[slice_name].append({
                "timestamp": metrics.timestamp,
                "struggle_mass": struggle_value
            })
        
        logging.debug(f"Recorded performance sample: "
                     f"ΔU_LCB={metrics.delta_u_lcb:.4f}, "
                     f"ECE={metrics.ece_score:.4f}, "
                     f"p95={metrics.p95_latency_ms:.1f}ms")
    
    def _evaluate_delta_u_lcb_gate(self) -> GateResult:
        """Gate 1: ΔU LCB ≥ 0 vs sampler"""
        
        recent_samples = self._get_recent_samples()
        
        if not recent_samples:
            return GateResult(
                gate_name="delta_u_lcb",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["delta_u_lcb"],
                message="No recent samples available"
            )
        
        # Calculate mean LCB over evaluation window
        lcb_values = [s.delta_u_lcb for s in recent_samples]
        mean_lcb = np.mean(lcb_values)
        
        # Statistical test: one-sample t-test against 0
        t_stat, p_value = stats.ttest_1samp(lcb_values, 0.0)
        
        status = GateStatus.PASS if mean_lcb >= self.thresholds["delta_u_lcb"] else GateStatus.FAIL
        
        return GateResult(
            gate_name="delta_u_lcb",
            status=status,
            value=mean_lcb,
            threshold=self.thresholds["delta_u_lcb"],
            message=f"Mean LCB(ΔU) = {mean_lcb:.4f} {'≥' if status == GateStatus.PASS else '<'} {self.thresholds['delta_u_lcb']:.4f}",
            details={
                "t_statistic": t_stat,
                "p_value": p_value,
                "sample_size": len(lcb_values),
                "std_error": stats.sem(lcb_values)
            }
        )
    
    def _evaluate_slo_gates(self) -> List[GateResult]:
        """Gates 2-4: SLO gates (dominance, ECE, p95 latency)"""
        
        recent_samples = self._get_recent_samples()
        results = []
        
        if not recent_samples:
            for gate_name in ["dominance", "ece", "p95_latency"]:
                results.append(GateResult(
                    gate_name=gate_name,
                    status=GateStatus.PENDING,
                    value=0.0,
                    threshold=0.0,
                    message="No recent samples available"
                ))
            return results
        
        # Dominance violations gate (must be exactly 0)
        dominance_counts = [s.dominance_violations for s in recent_samples]
        total_violations = sum(dominance_counts)
        
        results.append(GateResult(
            gate_name="dominance",
            status=GateStatus.PASS if total_violations == 0 else GateStatus.FAIL,
            value=float(total_violations),
            threshold=float(self.thresholds["dominance_violations"]),
            message=f"Total dominance violations: {total_violations} (must be 0)",
            details={"violation_breakdown": dominance_counts}
        ))
        
        # ECE score gate
        ece_values = [s.ece_score for s in recent_samples]
        mean_ece = np.mean(ece_values)
        
        results.append(GateResult(
            gate_name="ece",
            status=GateStatus.PASS if mean_ece <= self.thresholds["ece_score"] else GateStatus.FAIL,
            value=mean_ece,
            threshold=self.thresholds["ece_score"],
            message=f"Mean ECE = {mean_ece:.4f} {'≤' if mean_ece <= self.thresholds['ece_score'] else '>'} {self.thresholds['ece_score']:.4f}",
            details={"ece_std": np.std(ece_values), "sample_size": len(ece_values)}
        ))
        
        # P95 latency gate
        latency_values = [s.p95_latency_ms for s in recent_samples]
        mean_p95 = np.mean(latency_values)
        
        results.append(GateResult(
            gate_name="p95_latency",
            status=GateStatus.PASS if mean_p95 <= self.thresholds["p95_latency_ms"] else GateStatus.FAIL,
            value=mean_p95,
            threshold=self.thresholds["p95_latency_ms"],
            message=f"Mean p95 latency = {mean_p95:.1f}ms {'≤' if mean_p95 <= self.thresholds['p95_latency_ms'] else '>'} {self.thresholds['p95_latency_ms']:.1f}ms",
            details={"latency_std": np.std(latency_values), "sample_size": len(latency_values)}
        ))
        
        return results
    
    def _evaluate_correlation_gate(self) -> GateResult:
        """Gate 5: τ(D, p95-latency) ≥ 0.6/family"""
        
        recent_samples = self._get_recent_samples()
        
        if not recent_samples:
            return GateResult(
                gate_name="tau_d_latency",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["tau_d_latency"],
                message="No recent samples available"
            )
        
        # Extract correlation values
        tau_values = [s.tau_d_latency for s in recent_samples if s.tau_d_latency is not None]
        
        if not tau_values:
            return GateResult(
                gate_name="tau_d_latency",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["tau_d_latency"],
                message="No τ(D, p95-latency) measurements available"
            )
        
        mean_tau = np.mean(tau_values)
        
        status = GateStatus.PASS if mean_tau >= self.thresholds["tau_d_latency"] else GateStatus.FAIL
        
        return GateResult(
            gate_name="tau_d_latency",
            status=status,
            value=mean_tau,
            threshold=self.thresholds["tau_d_latency"],
            message=f"Mean τ(D, p95-latency) = {mean_tau:.3f} {'≥' if status == GateStatus.PASS else '<'} {self.thresholds['tau_d_latency']:.3f}",
            details={
                "tau_std": np.std(tau_values),
                "sample_size": len(tau_values),
                "families_measured": len(set(s.sample_sizes.keys() for s in recent_samples))
            }
        )
    
    def _evaluate_struggle_mass_gate(self) -> GateResult:
        """Gate 6: struggle-mass ↓ per major slice"""
        
        slice_results = {}
        overall_passing = True
        
        for slice_name, history in self.slice_struggle_history.items():
            if len(history) < 10:  # Need minimum samples for trend analysis
                continue
                
            # Calculate trend over recent history
            recent_history = list(history)[-20:]  # Last 20 samples
            timestamps = [h["timestamp"] for h in recent_history]
            struggle_values = [h["struggle_mass"] for h in recent_history]
            
            # Linear regression to detect trend
            if len(timestamps) >= 3:
                # Normalize timestamps to hours from start
                time_hours = [(t - timestamps[0]) / 3600 for t in timestamps]
                slope, intercept, r_value, p_value, std_err = stats.linregress(time_hours, struggle_values)
                
                # Struggle-mass should be decreasing (negative slope)
                slice_passing = slope <= self.thresholds["struggle_mass_decrease"]
                overall_passing = overall_passing and slice_passing
                
                slice_results[slice_name] = {
                    "slope": slope,
                    "r_squared": r_value**2,
                    "p_value": p_value,
                    "passing": slice_passing,
                    "recent_mean": np.mean(struggle_values[-5:]) if len(struggle_values) >= 5 else np.mean(struggle_values)
                }
        
        if not slice_results:
            return GateResult(
                gate_name="struggle_mass",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["struggle_mass_decrease"],
                message="Insufficient struggle-mass history for trend analysis"
            )
        
        # Overall slope (average of slice slopes)
        overall_slope = np.mean([r["slope"] for r in slice_results.values()])
        
        status = GateStatus.PASS if overall_passing else GateStatus.FAIL
        
        passing_slices = sum(1 for r in slice_results.values() if r["passing"])
        total_slices = len(slice_results)
        
        return GateResult(
            gate_name="struggle_mass",
            status=status,
            value=overall_slope,
            threshold=self.thresholds["struggle_mass_decrease"],
            message=f"Struggle-mass trends: {passing_slices}/{total_slices} slices decreasing (slope ≤ 0)",
            details={
                "slice_results": slice_results,
                "overall_slope": overall_slope,
                "slices_analyzed": list(slice_results.keys())
            }
        )
    
    def _evaluate_robustness_gate(self) -> GateResult:
        """Gate 7: robustness slope (ΔU vs w) ≥ 0 up to D2"""
        
        recent_samples = self._get_recent_samples()
        
        if not recent_samples:
            return GateResult(
                gate_name="robustness_slope",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["robustness_slope"],
                message="No recent samples available"
            )
        
        # Extract robustness slope values
        slope_values = [s.robustness_slope for s in recent_samples if s.robustness_slope is not None]
        
        if not slope_values:
            return GateResult(
                gate_name="robustness_slope",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["robustness_slope"],
                message="No robustness slope measurements available"
            )
        
        mean_slope = np.mean(slope_values)
        
        status = GateStatus.PASS if mean_slope >= self.thresholds["robustness_slope"] else GateStatus.FAIL
        
        return GateResult(
            gate_name="robustness_slope",
            status=status,
            value=mean_slope,
            threshold=self.thresholds["robustness_slope"],
            message=f"Mean robustness slope = {mean_slope:.4f} {'≥' if status == GateStatus.PASS else '<'} {self.thresholds['robustness_slope']:.4f}",
            details={
                "slope_std": np.std(slope_values),
                "sample_size": len(slope_values),
                "slope_range": (min(slope_values), max(slope_values))
            }
        )
    
    def _evaluate_arc_transfer_gate(self) -> GateResult:
        """Gate 8: ARC transfer non-negative (LCB ≥ 0)"""
        
        # Check if we have ARC transfer results for Graph-Go PD
        decision = self.arc_evaluator.check_promotion_eligibility("graph_go_pd")
        
        if not decision["family_results"]:
            return GateResult(
                gate_name="arc_transfer",
                status=GateStatus.PENDING,
                value=0.0,
                threshold=self.thresholds["arc_transfer_lcb"],
                message="No ARC transfer evaluation results available"
            )
        
        # Check that all family LCBs are non-negative
        family_lcbs = [f["lcb"] for f in decision["family_results"]]
        min_lcb = min(family_lcbs)
        
        status = GateStatus.PASS if min_lcb >= self.thresholds["arc_transfer_lcb"] else GateStatus.FAIL
        
        families_passing = sum(1 for f in decision["family_results"] if f["lcb"] >= 0)
        total_families = len(decision["family_results"])
        
        return GateResult(
            gate_name="arc_transfer",
            status=status,
            value=min_lcb,
            threshold=self.thresholds["arc_transfer_lcb"],
            message=f"ARC transfer: {families_passing}/{total_families} families with LCB ≥ 0 (min LCB = {min_lcb:.4f})",
            details={
                "family_results": decision["family_results"],
                "min_lcb": min_lcb,
                "avg_lcb": np.mean(family_lcbs),
                "transfer_decision": decision
            }
        )
    
    def _get_recent_samples(self) -> List[PerformanceMetrics]:
        """Get samples within the evaluation window"""
        
        current_time = time.time()
        cutoff_time = current_time - self.evaluation_window
        
        return [sample for sample in self.performance_history 
                if sample.timestamp >= cutoff_time]
    
    def evaluate_promotion_eligibility(self) -> PromotionDecision:
        """
        Evaluate all promotion gates and make overall decision.
        
        Returns comprehensive promotion decision with gate-by-gate results.
        """
        
        logging.info("🚦 Evaluating Stage-1 promotion gates...")
        
        gate_results = []
        
        # Evaluate all gates
        gate_results.append(self._evaluate_delta_u_lcb_gate())
        gate_results.extend(self._evaluate_slo_gates())
        gate_results.append(self._evaluate_correlation_gate())
        gate_results.append(self._evaluate_struggle_mass_gate())
        gate_results.append(self._evaluate_robustness_gate())
        gate_results.append(self._evaluate_arc_transfer_gate())
        
        # Overall decision: all gates must pass
        passing_gates = sum(1 for g in gate_results if g.status == GateStatus.PASS)
        pending_gates = sum(1 for g in gate_results if g.status == GateStatus.PENDING)
        total_gates = len(gate_results)
        
        # Promotion eligible only if all non-pending gates pass
        evaluable_gates = total_gates - pending_gates
        eligible = (passing_gates == evaluable_gates) and (pending_gates == 0)
        
        # Generate overall message
        if eligible:
            overall_message = f"✅ PROMOTION ELIGIBLE: All {total_gates} gates pass"
        elif pending_gates > 0:
            overall_message = f"⏳ EVALUATION PENDING: {pending_gates} gates need more data"
        else:
            failing_gates = [g.gate_name for g in gate_results if g.status == GateStatus.FAIL]
            overall_message = f"❌ PROMOTION BLOCKED: Gates failing: {failing_gates}"
        
        # Calculate total samples for statistical confidence
        recent_samples = self._get_recent_samples()
        total_samples = len(recent_samples)
        
        decision = PromotionDecision(
            stage_name="Stage-1 (Graph-Go PD)",
            timestamp=time.time(),
            eligible=eligible,
            gate_results=gate_results,
            overall_message=overall_message,
            evaluation_window_hours=self.evaluation_window / 3600,
            total_samples=total_samples,
            confidence_level=self.confidence_level
        )
        
        # Log detailed results
        logging.info(f"Promotion decision: {'ELIGIBLE' if eligible else 'NOT ELIGIBLE'}")
        for gate_result in gate_results:
            status_symbol = {"pass": "✅", "fail": "❌", "pending": "⏳", "not_applicable": "➖"}[gate_result.status.value]
            logging.info(f"  {status_symbol} {gate_result.gate_name}: {gate_result.message}")
        
        return decision
    
    def save_decision_log(self, decision: PromotionDecision, filepath: str):
        """Save promotion decision to file for audit trail"""
        
        decision_data = {
            "stage_name": decision.stage_name,
            "timestamp": decision.timestamp,
            "eligible": decision.eligible,
            "overall_message": decision.overall_message,
            "evaluation_window_hours": decision.evaluation_window_hours,
            "total_samples": decision.total_samples,
            "confidence_level": decision.confidence_level,
            "gate_results": [
                {
                    "gate_name": g.gate_name,
                    "status": g.status.value,
                    "value": g.value,
                    "threshold": g.threshold,
                    "message": g.message,
                    "details": g.details
                }
                for g in decision.gate_results
            ],
            "thresholds_used": self.thresholds
        }
        
        with open(filepath, 'w') as f:
            json.dump(decision_data, f, indent=2)
        
        logging.info(f"Promotion decision saved to {filepath}")
    
    def generate_monitoring_dashboard_data(self) -> Dict:
        """Generate data for monitoring dashboard"""
        
        recent_samples = self._get_recent_samples()
        
        if not recent_samples:
            return {"status": "no_data", "message": "No recent performance samples"}
        
        # Time series data
        timestamps = [s.timestamp for s in recent_samples]
        
        dashboard_data = {
            "status": "active",
            "last_updated": time.time(),
            "evaluation_window_hours": self.evaluation_window / 3600,
            "sample_count": len(recent_samples),
            
            "time_series": {
                "timestamps": timestamps,
                "delta_u_lcb": [s.delta_u_lcb for s in recent_samples],
                "ece_scores": [s.ece_score for s in recent_samples],
                "p95_latencies": [s.p95_latency_ms for s in recent_samples],
                "dominance_violations": [s.dominance_violations for s in recent_samples],
                "tau_d_latency": [s.tau_d_latency for s in recent_samples if s.tau_d_latency is not None]
            },
            
            "current_status": {
                "mean_delta_u_lcb": np.mean([s.delta_u_lcb for s in recent_samples]),
                "mean_ece": np.mean([s.ece_score for s in recent_samples]),
                "mean_p95_latency": np.mean([s.p95_latency_ms for s in recent_samples]),
                "total_dominance_violations": sum(s.dominance_violations for s in recent_samples),
                "mean_tau_correlation": np.mean([s.tau_d_latency for s in recent_samples if s.tau_d_latency is not None]) if any(s.tau_d_latency for s in recent_samples) else None
            },
            
            "thresholds": self.thresholds,
            
            "slice_struggle_trends": {
                slice_name: {
                    "recent_values": [h["struggle_mass"] for h in list(history)[-10:]],
                    "timestamps": [h["timestamp"] for h in list(history)[-10:]]
                }
                for slice_name, history in self.slice_struggle_history.items()
                if len(history) >= 5
            }
        }
        
        return dashboard_data


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🚦 STAGE-1 PROMOTION GATES SYSTEM")
    print("=" * 50)
    
    # Initialize promotion gates
    gates = Stage1PromotionGates(evaluation_window_hours=12.0)
    
    # Simulate performance samples over time
    print("\n📊 Simulating performance samples...")
    
    base_time = time.time()
    
    for i in range(50):
        # Simulate realistic performance metrics
        sample = PerformanceMetrics(
            timestamp=base_time + i * 300,  # Every 5 minutes
            
            # SLO metrics (mostly passing)
            dominance_violations=0 if i % 10 != 0 else 1,  # Occasional violation
            ece_score=np.random.normal(0.02, 0.005),       # Around 0.02 ± 0.005
            p95_latency_ms=np.random.normal(650, 50),      # Around 650ms ± 50
            
            # Transfer metrics (improving over time)
            delta_u=0.01 + i * 0.0002,                     # Gradual improvement
            delta_u_lcb=max(-0.005, -0.01 + i * 0.0003),  # LCB improving toward positive
            
            # Slice struggle mass (decreasing over time)
            slice_struggle_mass={
                "graph_go_pd_d0": max(0.1, 1.0 - i * 0.015),
                "graph_go_pd_d1": max(0.15, 1.2 - i * 0.012),
                "arc_curated": max(0.05, 0.5 - i * 0.005)
            },
            
            # Robustness and correlation
            robustness_slope=max(-0.02, -0.05 + i * 0.001),
            tau_d_latency=min(0.8, 0.4 + i * 0.008),
            
            sample_sizes={"total": 100, "pd_slices": 30, "arc_slices": 70}
        )
        
        gates.record_performance_sample(sample)
    
    # Add some ARC transfer results
    print("\n🎯 Simulating ARC transfer evaluation...")
    
    # Mock ARC transfer results (would come from real evaluation)
    arc_families_results = [
        (ARCFamily.CURATED, [0.65] * 200, [0.68] * 200),      # +3% transfer
        (ARCFamily.SEGMENTATION, [0.55] * 200, [0.59] * 200)  # +4% transfer
    ]
    
    for family, baseline, transfer in arc_families_results:
        gates.arc_evaluator.evaluate_domain_transfer(
            "graph_go_pd", family, baseline, transfer
        )
    
    # Evaluate promotion eligibility
    print(f"\n🚦 Evaluating promotion gates...")
    decision = gates.evaluate_promotion_eligibility()
    
    print(f"\n📋 PROMOTION DECISION:")
    print(f"Stage: {decision.stage_name}")
    print(f"Eligible: {'✅ YES' if decision.eligible else '❌ NO'}")
    print(f"Message: {decision.overall_message}")
    print(f"Evaluation window: {decision.evaluation_window_hours:.1f} hours")
    print(f"Total samples: {decision.total_samples}")
    
    print(f"\n📊 Gate Results:")
    for gate_result in decision.gate_results:
        status_symbol = {"pass": "✅", "fail": "❌", "pending": "⏳", "not_applicable": "➖"}[gate_result.status.value]
        print(f"  {status_symbol} {gate_result.gate_name}: {gate_result.message}")
    
    # Generate dashboard data
    print(f"\n📈 Dashboard preview:")
    dashboard_data = gates.generate_monitoring_dashboard_data()
    
    print(f"Sample count: {dashboard_data['sample_count']}")
    print(f"Mean ΔU LCB: {dashboard_data['current_status']['mean_delta_u_lcb']:.4f}")
    print(f"Mean ECE: {dashboard_data['current_status']['mean_ece']:.4f}")
    print(f"Mean p95 latency: {dashboard_data['current_status']['mean_p95_latency']:.1f}ms")
    
    print(f"\n🎉 Stage-1 promotion gates system ready for ε_PD=0.05 canary monitoring!")