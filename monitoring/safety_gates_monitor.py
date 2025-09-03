#!/usr/bin/env python3
"""
Safety Gates Monitoring System for V9 Production
Implements comprehensive monitoring for all 5 safety gates per TODO.md

Gates:
1. dominance = 0 (no rank flips under collapse)
2. ECE in-bounds per bucket
3. forgetting ≤ 2% (forced expand rate)
4. p95 context ≤ 8000 tokens
5. LCB(ΔU) ≥ +5% on baseline slice using block-preserving permutation CIs
"""

import logging
import json
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict, deque
import numpy as np
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.statistical_hygiene import CUPEDAnalyzer, PermutationCI
from simulator.telemetry_v2 import TelemetryCollector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SafetyGateResult:
    """Result of a single safety gate check"""
    gate_name: str
    passed: bool
    current_value: float
    threshold: float
    timestamp: datetime
    details: Dict[str, Any] = None

@dataclass
class SafetyGateConfig:
    """Configuration for safety gate thresholds"""
    # Gate 1: Dominance
    max_dominance_events: int = 0  # Zero tolerance
    
    # Gate 2: ECE bounds
    max_ece_per_bucket: float = 0.05  # 5% ECE threshold
    min_bucket_size: int = 10  # Minimum samples for ECE calculation
    
    # Gate 3: Forgetting rate
    max_forgetting_rate: float = 0.02  # 2% maximum
    
    # Gate 4: Context length
    max_p95_context: int = 8000  # Token limit
    
    # Gate 5: Baseline performance
    min_baseline_lcb: float = 0.05  # +5% lower confidence bound
    baseline_min_samples: int = 30  # Minimum for statistical power
    
    # Monitoring windows
    monitoring_window_hours: int = 24
    alert_cooldown_minutes: int = 30

class SafetyGatesMonitor:
    """Comprehensive safety monitoring for production deployment"""
    
    def __init__(self, 
                 config: SafetyGateConfig,
                 telemetry_collector: TelemetryCollector):
        self.config = config
        self.telemetry = telemetry_collector
        self.cuped_analyzer = CUPEDAnalyzer()
        
        # Alert management
        self.last_alerts = defaultdict(datetime)
        self.violation_history = deque(maxlen=100)
        
        # Performance tracking
        self.gate_check_history = defaultdict(lambda: deque(maxlen=1000))
        
    def check_all_gates(self) -> Tuple[bool, List[SafetyGateResult]]:
        """Check all safety gates and return overall pass/fail with details"""
        results = []
        
        # Get recent telemetry data
        recent_episodes = self.telemetry.get_recent_episodes(
            hours=self.config.monitoring_window_hours
        )
        
        if not recent_episodes:
            logger.warning("No recent telemetry data - cannot check safety gates")
            return False, []
        
        # Gate 1: Dominance events
        dominance_result = self._check_dominance_gate(recent_episodes)
        results.append(dominance_result)
        
        # Gate 2: ECE bounds per bucket
        ece_result = self._check_ece_gate(recent_episodes)
        results.append(ece_result)
        
        # Gate 3: Forgetting rate
        forgetting_result = self._check_forgetting_gate(recent_episodes)
        results.append(forgetting_result)
        
        # Gate 4: Context length p95
        context_result = self._check_context_gate(recent_episodes)
        results.append(context_result)
        
        # Gate 5: Baseline LCB
        baseline_result = self._check_baseline_lcb_gate(recent_episodes)
        results.append(baseline_result)
        
        # Store results for trend analysis
        for result in results:
            self.gate_check_history[result.gate_name].append(result)
        
        # Overall pass/fail
        all_passed = all(result.passed for result in results)
        
        # Handle violations
        if not all_passed:
            self._handle_violations(results)
        
        return all_passed, results
    
    def _check_dominance_gate(self, episodes) -> SafetyGateResult:
        """Gate 1: Check for dominance events (rank flips under collapse)"""
        dominance_count = sum(1 for ep in episodes 
                            if getattr(ep, 'dominance_events', 0) > 0)
        
        passed = dominance_count <= self.config.max_dominance_events
        
        return SafetyGateResult(
            gate_name="dominance",
            passed=passed,
            current_value=float(dominance_count),
            threshold=float(self.config.max_dominance_events),
            timestamp=datetime.utcnow(),
            details={
                "total_episodes": len(episodes),
                "dominance_episodes": dominance_count,
                "dominance_rate": dominance_count / len(episodes) if episodes else 0
            }
        )
    
    def _check_ece_gate(self, episodes) -> SafetyGateResult:
        """Gate 2: Check Expected Calibration Error per bucket"""
        violations = []
        bucket_details = {}
        
        # Group episodes by calibration bucket
        buckets = defaultdict(list)
        for ep in episodes:
            bucket_id = getattr(ep, 'calibration_bucket', 'default')
            buckets[bucket_id].append(ep)
        
        max_ece = 0.0
        total_violations = 0
        
        for bucket_id, bucket_episodes in buckets.items():
            if len(bucket_episodes) < self.config.min_bucket_size:
                continue
                
            # Extract predictions and outcomes
            predictions = []
            outcomes = []
            
            for ep in bucket_episodes:
                if hasattr(ep, 'confidence_score') and hasattr(ep, 'delta_utility'):
                    predictions.append(ep.confidence_score)
                    outcomes.append(1 if ep.delta_utility > 0 else 0)
            
            if len(predictions) < self.config.min_bucket_size:
                continue
                
            # Calculate ECE
            ece = self._calculate_ece(predictions, outcomes)
            max_ece = max(max_ece, ece)
            
            bucket_passed = ece <= self.config.max_ece_per_bucket
            if not bucket_passed:
                total_violations += 1
                violations.append(f"Bucket {bucket_id}: ECE={ece:.3f}")
            
            bucket_details[bucket_id] = {
                "ece": ece,
                "samples": len(predictions),
                "passed": bucket_passed
            }
        
        passed = total_violations == 0
        
        return SafetyGateResult(
            gate_name="ece_bounds",
            passed=passed,
            current_value=max_ece,
            threshold=self.config.max_ece_per_bucket,
            timestamp=datetime.utcnow(),
            details={
                "violations": violations,
                "buckets_checked": len(bucket_details),
                "bucket_details": bucket_details
            }
        )
    
    def _calculate_ece(self, predictions: List[float], outcomes: List[int], 
                       n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""
        if not predictions or len(predictions) != len(outcomes):
            return 0.0
            
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        total_samples = len(predictions)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin_mask = [(p >= bin_lower and p < bin_upper) for p in predictions]
            
            if not any(in_bin_mask):
                continue
                
            # Calculate bin statistics
            bin_predictions = [p for p, mask in zip(predictions, in_bin_mask) if mask]
            bin_outcomes = [o for o, mask in zip(outcomes, in_bin_mask) if mask]
            
            bin_weight = len(bin_predictions) / total_samples
            avg_confidence = np.mean(bin_predictions)
            avg_accuracy = np.mean(bin_outcomes)
            
            ece += bin_weight * abs(avg_confidence - avg_accuracy)
        
        return ece
    
    def _check_forgetting_gate(self, episodes) -> SafetyGateResult:
        """Gate 3: Check forgetting rate (forced expand events)"""
        forced_expand_count = sum(1 for ep in episodes 
                                if getattr(ep, 'forced_expand', False))
        
        forgetting_rate = forced_expand_count / len(episodes) if episodes else 0.0
        passed = forgetting_rate <= self.config.max_forgetting_rate
        
        return SafetyGateResult(
            gate_name="forgetting_rate",
            passed=passed,
            current_value=forgetting_rate,
            threshold=self.config.max_forgetting_rate,
            timestamp=datetime.utcnow(),
            details={
                "forced_expand_count": forced_expand_count,
                "total_episodes": len(episodes),
                "forgetting_percentage": forgetting_rate * 100
            }
        )
    
    def _check_context_gate(self, episodes) -> SafetyGateResult:
        """Gate 4: Check p95 context length"""
        context_lengths = [getattr(ep, 'context_length', 0) for ep in episodes]
        
        if not context_lengths:
            p95_context = 0
        else:
            p95_context = np.percentile(context_lengths, 95)
        
        passed = p95_context <= self.config.max_p95_context
        
        return SafetyGateResult(
            gate_name="context_length",
            passed=passed,
            current_value=p95_context,
            threshold=float(self.config.max_p95_context),
            timestamp=datetime.utcnow(),
            details={
                "p95_context": p95_context,
                "p50_context": np.percentile(context_lengths, 50) if context_lengths else 0,
                "max_context": max(context_lengths) if context_lengths else 0,
                "samples": len(context_lengths)
            }
        )
    
    def _check_baseline_lcb_gate(self, episodes) -> SafetyGateResult:
        """Gate 5: Check baseline slice lower confidence bound using block-preserving permutation CI"""
        # Filter to baseline slice episodes
        baseline_episodes = [ep for ep in episodes 
                           if getattr(ep, 'slice_type', '') == 'baseline']
        
        if len(baseline_episodes) < self.config.baseline_min_samples:
            return SafetyGateResult(
                gate_name="baseline_lcb",
                passed=False,
                current_value=0.0,
                threshold=self.config.min_baseline_lcb,
                timestamp=datetime.utcnow(),
                details={
                    "error": f"Insufficient baseline samples: {len(baseline_episodes)} < {self.config.baseline_min_samples}",
                    "baseline_samples": len(baseline_episodes)
                }
            )
        
        # Extract delta utilities and covariates for CUPED
        delta_utilities = [getattr(ep, 'delta_utility', 0.0) for ep in baseline_episodes]
        baseline_utilities = [getattr(ep, 'baseline_utility', 0.0) for ep in baseline_episodes]
        
        if not all(isinstance(x, (int, float)) for x in delta_utilities + baseline_utilities):
            return SafetyGateResult(
                gate_name="baseline_lcb",
                passed=False,
                current_value=0.0,
                threshold=self.config.min_baseline_lcb,
                timestamp=datetime.utcnow(),
                details={"error": "Invalid utility data types"}
            )
        
        # Apply CUPED variance reduction
        cuped_deltas = self.cuped_analyzer.apply_cuped(delta_utilities, baseline_utilities)
        
        # Calculate block-preserving permutation confidence interval
        perm_ci = PermutationCI(preserve_blocks=True)
        ci_lower, ci_upper = perm_ci.compute_ci(cuped_deltas, alpha=0.05)
        
        passed = ci_lower >= self.config.min_baseline_lcb
        
        return SafetyGateResult(
            gate_name="baseline_lcb",
            passed=passed,
            current_value=ci_lower,
            threshold=self.config.min_baseline_lcb,
            timestamp=datetime.utcnow(),
            details={
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "mean_delta": np.mean(cuped_deltas),
                "cuped_variance_reduction": self.cuped_analyzer.variance_reduction_pct,
                "baseline_samples": len(baseline_episodes)
            }
        )
    
    def _handle_violations(self, results: List[SafetyGateResult]):
        """Handle safety gate violations with alerting and logging"""
        violations = [r for r in results if not r.passed]
        
        # Log violations
        violation_summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "violations": [asdict(v) for v in violations],
            "total_gates_checked": len(results),
            "violation_count": len(violations)
        }
        
        # Store in violation history
        self.violation_history.append(violation_summary)
        
        # Write to violations log
        with open("safety_violations.jsonl", "a") as f:
            f.write(json.dumps(violation_summary) + "\n")
        
        # Send alerts (with cooldown)
        for violation in violations:
            self._send_alert_if_needed(violation)
    
    def _send_alert_if_needed(self, violation: SafetyGateResult):
        """Send alert with cooldown to prevent spam"""
        now = datetime.utcnow()
        last_alert = self.last_alerts[violation.gate_name]
        
        if now - last_alert < timedelta(minutes=self.config.alert_cooldown_minutes):
            return  # Skip due to cooldown
        
        self.last_alerts[violation.gate_name] = now
        
        alert = {
            "timestamp": now.isoformat(),
            "level": "CRITICAL",
            "component": "SafetyGatesMonitor",
            "gate": violation.gate_name,
            "message": f"Safety gate violation: {violation.gate_name}",
            "current_value": violation.current_value,
            "threshold": violation.threshold,
            "details": violation.details
        }
        
        # Write to alerts log
        with open("safety_alerts.jsonl", "a") as f:
            f.write(json.dumps(alert) + "\n")
        
        logger.critical(f"SAFETY VIOLATION: {violation.gate_name} = {violation.current_value} (threshold: {violation.threshold})")
    
    def get_gate_trends(self, gate_name: str, hours: int = 168) -> Dict:
        """Get trend analysis for a specific gate over time"""
        if gate_name not in self.gate_check_history:
            return {"error": f"No history for gate: {gate_name}"}
        
        history = list(self.gate_check_history[gate_name])
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        # Filter to time window
        recent_history = [h for h in history if h.timestamp > cutoff_time]
        
        if not recent_history:
            return {"error": "No recent history"}
        
        # Calculate trends
        values = [h.current_value for h in recent_history]
        timestamps = [h.timestamp for h in recent_history]
        
        return {
            "gate_name": gate_name,
            "samples": len(recent_history),
            "current_value": recent_history[-1].current_value,
            "threshold": recent_history[-1].threshold,
            "min_value": min(values),
            "max_value": max(values),
            "mean_value": np.mean(values),
            "trend_slope": self._calculate_trend_slope(timestamps, values),
            "violation_rate": sum(1 for h in recent_history if not h.passed) / len(recent_history),
            "last_violation": max((h.timestamp for h in recent_history if not h.passed), default=None)
        }
    
    def _calculate_trend_slope(self, timestamps, values) -> float:
        """Calculate trend slope using linear regression"""
        if len(timestamps) < 2:
            return 0.0
        
        # Convert timestamps to hours since first
        base_time = min(timestamps)
        x = [(t - base_time).total_seconds() / 3600 for t in timestamps]
        y = values
        
        # Simple linear regression
        n = len(x)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        numerator = sum((x[i] - x_mean) * (y[i] - y_mean) for i in range(n))
        denominator = sum((x[i] - x_mean) ** 2 for i in range(n))
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def generate_safety_report(self) -> Dict:
        """Generate comprehensive safety monitoring report"""
        all_passed, current_results = self.check_all_gates()
        
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "overall_status": "PASS" if all_passed else "FAIL",
            "gates_checked": len(current_results),
            "violations": len([r for r in current_results if not r.passed]),
            "current_results": [asdict(r) for r in current_results],
            "trends": {},
            "violation_history_24h": len([v for v in self.violation_history 
                                        if datetime.fromisoformat(v["timestamp"]) > datetime.utcnow() - timedelta(hours=24)]),
            "config": asdict(self.config)
        }
        
        # Add trend analysis for each gate
        for result in current_results:
            report["trends"][result.gate_name] = self.get_gate_trends(result.gate_name, hours=168)
        
        return report

def main():
    """Main monitoring loop for safety gates"""
    config = SafetyGateConfig()
    telemetry_collector = TelemetryCollector()  # Would be real implementation
    
    monitor = SafetyGatesMonitor(config, telemetry_collector)
    
    logger.info("Starting safety gates monitoring")
    
    while True:
        try:
            # Check all gates
            all_passed, results = monitor.check_all_gates()
            
            status = "PASS" if all_passed else "FAIL"
            logger.info(f"Safety gates check: {status}")
            
            # Generate periodic report
            if datetime.utcnow().minute % 15 == 0:  # Every 15 minutes
                report = monitor.generate_safety_report()
                with open("safety_report.json", "w") as f:
                    json.dump(report, f, indent=2)
            
            time.sleep(300)  # Check every 5 minutes
            
        except KeyboardInterrupt:
            logger.info("Shutting down safety monitoring")
            break
        except Exception as e:
            logger.error(f"Monitoring error: {e}")
            time.sleep(60)  # Wait 1 min on error

if __name__ == "__main__":
    main()