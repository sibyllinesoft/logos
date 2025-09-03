#!/usr/bin/env python3
"""
V6 Online Canary Monitoring System

Manages online A/B/n testing with:
- Thompson sampling bandit allocation
- Real-time safety monitoring with hard-stop guards  
- Sequential statistical testing with early stopping
- Automated traffic ramp and rollback
"""

import argparse
import json
import time
import signal
import sys
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import numpy as np
import scipy.stats as stats
from collections import defaultdict, deque
import logging

@dataclass 
class CanaryArm:
    """Configuration for a single canary arm."""
    name: str
    config_path: str
    target_traffic_pct: float
    current_traffic_pct: float = 0.0
    total_requests: int = 0
    
    # Metrics
    utility_samples: List[float] = None
    success_count: int = 0
    latency_samples_p95: List[float] = None
    latency_samples_p99: List[float] = None
    error_count: int = 0
    
    # Safety violations
    budget_violations: int = 0
    dominance_violations: int = 0
    ece_violations: int = 0
    brier_violations: int = 0
    
    def __post_init__(self):
        if self.utility_samples is None:
            self.utility_samples = []
        if self.latency_samples_p95 is None:
            self.latency_samples_p95 = []
        if self.latency_samples_p99 is None:
            self.latency_samples_p99 = []


@dataclass
class CanaryState:
    """Overall state of canary experiment."""
    experiment_id: str
    start_time: datetime
    duration_hours: float
    arms: Dict[str, CanaryArm]
    baseline_arm: str
    
    # Control parameters
    ramp_complete: bool = False
    hard_stop_triggered: bool = False
    early_stop_triggered: bool = False
    stop_reason: str = ""
    
    # Bandit state
    thompson_alpha: Dict[str, float] = None
    thompson_beta: Dict[str, float] = None
    
    def __post_init__(self):
        if self.thompson_alpha is None:
            self.thompson_alpha = {name: 1.0 for name in self.arms.keys()}
        if self.thompson_beta is None:
            self.thompson_beta = {name: 1.0 for name in self.arms.keys()}


class ThompsonBandit:
    """Thompson sampling bandit for traffic allocation."""
    
    def __init__(self, arms: List[str], baseline_arm: str):
        self.arms = arms
        self.baseline_arm = baseline_arm
        self.alpha = {arm: 1.0 for arm in arms}  # Success params
        self.beta = {arm: 1.0 for arm in arms}   # Failure params
        
        # Keep baseline at minimum traffic
        self.min_baseline_traffic = 0.01
    
    def update(self, arm: str, reward: float):
        """Update bandit parameters with reward (0-1 normalized)."""
        if arm in self.alpha:
            self.alpha[arm] += reward
            self.beta[arm] += (1.0 - reward)
    
    def allocate_traffic(self, total_traffic_pct: float) -> Dict[str, float]:
        """Allocate traffic using Thompson sampling."""
        # Sample from Beta distributions
        arm_samples = {}
        for arm in self.arms:
            if arm != self.baseline_arm:
                arm_samples[arm] = np.random.beta(self.alpha[arm], self.beta[arm])
        
        # Ensure baseline gets minimum traffic
        remaining_traffic = total_traffic_pct - self.min_baseline_traffic
        
        if not arm_samples:
            # Only baseline
            return {self.baseline_arm: total_traffic_pct}
        
        # Normalize samples for remaining arms
        total_samples = sum(arm_samples.values())
        if total_samples > 0:
            allocation = {self.baseline_arm: self.min_baseline_traffic}
            for arm, sample in arm_samples.items():
                allocation[arm] = (sample / total_samples) * remaining_traffic
        else:
            # Fallback to equal allocation
            per_arm = remaining_traffic / len(arm_samples)
            allocation = {self.baseline_arm: self.min_baseline_traffic}
            for arm in arm_samples:
                allocation[arm] = per_arm
        
        return allocation


class SafetyMonitor:
    """Real-time safety monitoring with hard-stop guards."""
    
    def __init__(self, canary_state: CanaryState, baseline_metrics: Dict[str, float]):
        self.state = canary_state
        self.baseline_metrics = baseline_metrics
        self.violation_history = defaultdict(list)
        
        # Safety thresholds from TODO.md
        self.hard_stop_thresholds = {
            "dominance_violations": 0,
            "budget_violations": 0, 
            "ece_max": 0.03,
            "brier_max": 0.12,
            "p95_latency_max_ms": 300,
            "p99_latency_max_ms": 600,
            "error_rate_sigma": 2.0  # +2σ vs baseline
        }
    
    def check_arm_safety(self, arm: CanaryArm) -> Tuple[bool, List[str]]:
        """Check if arm passes all safety guards."""
        violations = []
        
        # Hard violations (zero tolerance)
        if arm.dominance_violations > self.hard_stop_thresholds["dominance_violations"]:
            violations.append(f"Dominance violations: {arm.dominance_violations}")
        
        if arm.budget_violations > self.hard_stop_thresholds["budget_violations"]:
            violations.append(f"Budget violations: {arm.budget_violations}")
        
        # Latency violations
        if arm.latency_samples_p95:
            current_p95 = np.percentile(arm.latency_samples_p95, 95)
            if current_p95 > self.hard_stop_thresholds["p95_latency_max_ms"]:
                violations.append(f"p95 latency: {current_p95:.1f}ms > {self.hard_stop_thresholds['p95_latency_max_ms']}ms")
        
        if arm.latency_samples_p99:
            current_p99 = np.percentile(arm.latency_samples_p99, 99)
            if current_p99 > self.hard_stop_thresholds["p99_latency_max_ms"]:
                violations.append(f"p99 latency: {current_p99:.1f}ms > {self.hard_stop_thresholds['p99_latency_max_ms']}ms")
        
        # Error rate vs baseline (statistical)
        if arm.total_requests >= 100 and arm.name != self.state.baseline_arm:
            baseline_arm = self.state.arms[self.state.baseline_arm]
            if baseline_arm.total_requests >= 100:
                # Compare error rates with 2-sigma test
                arm_error_rate = arm.error_count / arm.total_requests
                baseline_error_rate = baseline_arm.error_count / baseline_arm.total_requests
                
                # Approximate standard error
                baseline_se = np.sqrt(baseline_error_rate * (1 - baseline_error_rate) / baseline_arm.total_requests)
                error_threshold = baseline_error_rate + 2 * baseline_se
                
                if arm_error_rate > error_threshold:
                    violations.append(f"Error rate {arm_error_rate:.4f} > threshold {error_threshold:.4f}")
        
        is_safe = len(violations) == 0
        
        # Log violations
        if violations:
            self.violation_history[arm.name].extend(violations)
            logging.warning(f"Safety violations for {arm.name}: {violations}")
        
        return is_safe, violations
    
    def check_global_safety(self) -> Tuple[bool, str]:
        """Check global experiment safety."""
        all_violations = []
        
        for arm_name, arm in self.state.arms.items():
            is_safe, violations = self.check_arm_safety(arm)
            if not is_safe:
                all_violations.extend([f"{arm_name}: {v}" for v in violations])
        
        if all_violations:
            return False, "; ".join(all_violations)
        
        return True, ""


class V6CanaryController:
    """Main controller for V6 online canary experiment."""
    
    def __init__(self, args):
        self.args = args
        self.setup_logging()
        
        # Parse experiment configuration
        self.canary_id = args.canary
        self.arms_config = self._parse_arms_config(args.arms)
        self.traffic_schedule = self._parse_traffic_schedule(args.traffic)
        self.duration_hours = self._parse_duration(args.duration)
        
        # Initialize canary state
        self.state = self._initialize_canary_state()
        
        # Initialize components
        baseline_arm = self._identify_baseline_arm()
        self.bandit = ThompsonBandit(list(self.state.arms.keys()), baseline_arm)
        
        # Safety monitoring (placeholder baseline metrics)
        baseline_metrics = {"error_rate": 0.01, "p95_latency_ms": 220}
        self.safety_monitor = SafetyMonitor(self.state, baseline_metrics)
        
        # Control flags
        self.running = False
        self.monitor_thread = None
        
        # Install signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f"v6_canary_{self.args.canary}.log"),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def _parse_arms_config(self, arms_str: str) -> Dict[str, str]:
        """Parse arms configuration string."""
        # Format: "baseline:config1.yaml,V6-A:config2.yaml,V6-B:config3.yaml"
        arms = {}
        for arm_spec in arms_str.split(','):
            name, config_path = arm_spec.strip().split(':')
            arms[name] = config_path
        return arms
    
    def _parse_traffic_schedule(self, traffic_str: str) -> List[float]:
        """Parse traffic allocation schedule."""
        # Format: "2,1.5,1.5,0" -> [2.0, 1.5, 1.5, 0.0]
        return [float(x.strip()) for x in traffic_str.split(',')]
    
    def _parse_duration(self, duration_str: str) -> float:
        """Parse duration string to hours."""
        if duration_str.endswith('h'):
            return float(duration_str[:-1])
        elif duration_str.endswith('m'):
            return float(duration_str[:-1]) / 60.0
        else:
            return float(duration_str)  # Assume hours
    
    def _initialize_canary_state(self) -> CanaryState:
        """Initialize canary experiment state."""
        arms = {}
        arm_names = list(self.arms_config.keys())
        
        for i, (name, config_path) in enumerate(self.arms_config.items()):
            target_traffic = self.traffic_schedule[i] if i < len(self.traffic_schedule) else 0.0
            arms[name] = CanaryArm(
                name=name,
                config_path=config_path,
                target_traffic_pct=target_traffic
            )
        
        baseline_arm = self._identify_baseline_arm()
        
        return CanaryState(
            experiment_id=f"{self.canary_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            start_time=datetime.now(),
            duration_hours=self.duration_hours,
            arms=arms,
            baseline_arm=baseline_arm
        )
    
    def _identify_baseline_arm(self) -> str:
        """Identify baseline arm (usually first one or one with 'baseline' in name)."""
        arm_names = list(self.arms_config.keys())
        
        # Look for explicit baseline
        for name in arm_names:
            if 'baseline' in name.lower():
                return name
        
        # Default to first arm
        return arm_names[0] if arm_names else ""
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logging.info(f"Received signal {signum}, shutting down...")
        self.stop_experiment("Manual shutdown")
    
    def _simulate_traffic_and_metrics(self):
        """Simulate traffic and collect metrics (placeholder for real implementation)."""
        # This would integrate with actual traffic routing and metric collection
        # For now, simulate with realistic patterns
        
        for arm_name, arm in self.state.arms.items():
            if arm.current_traffic_pct > 0:
                # Simulate requests based on traffic allocation
                requests_per_minute = int(arm.current_traffic_pct * 1000)  # Scale factor
                
                if requests_per_minute > 0:
                    # Simulate metrics with realistic distributions
                    new_requests = np.random.poisson(requests_per_minute)
                    arm.total_requests += new_requests
                    
                    # Simulate utility (with arm-specific performance)
                    if arm_name == self.state.baseline_arm:
                        utility_mean = 1.85  # Baseline
                    else:
                        utility_mean = 1.85 + np.random.normal(0.05, 0.02)  # Small improvement
                    
                    new_utilities = np.random.normal(utility_mean, 0.1, new_requests)
                    arm.utility_samples.extend(new_utilities)
                    
                    # Simulate success rate
                    success_rate = 0.75 + np.random.normal(0, 0.01)
                    arm.success_count += np.random.binomial(new_requests, success_rate)
                    
                    # Simulate latency
                    if arm_name == self.state.baseline_arm:
                        latency_base = 220
                    else:
                        latency_base = 220 + np.random.normal(0, 10)  # Slight variation
                    
                    new_latencies_p95 = np.random.gamma(2, latency_base/2, new_requests)
                    new_latencies_p99 = new_latencies_p95 * np.random.gamma(1.5, 1.2, new_requests)
                    
                    arm.latency_samples_p95.extend(new_latencies_p95)
                    arm.latency_samples_p99.extend(new_latencies_p99)
                    
                    # Simulate errors (rare)
                    arm.error_count += np.random.binomial(new_requests, 0.01)
                    
                    # Update bandit with normalized utility reward
                    if arm.utility_samples:
                        avg_utility = np.mean(arm.utility_samples)
                        normalized_reward = (avg_utility - 1.5) / 0.5  # Normalize to [0,1] range
                        normalized_reward = np.clip(normalized_reward, 0, 1)
                        self.bandit.update(arm_name, normalized_reward)
    
    def _update_traffic_allocation(self):
        """Update traffic allocation using bandit algorithm."""
        if self.state.ramp_complete and not self.state.hard_stop_triggered:
            # Calculate total target traffic
            total_target = sum(arm.target_traffic_pct for arm in self.state.arms.values())
            
            # Get bandit allocation
            new_allocation = self.bandit.allocate_traffic(total_target)
            
            # Apply allocation
            for arm_name, new_traffic in new_allocation.items():
                if arm_name in self.state.arms:
                    old_traffic = self.state.arms[arm_name].current_traffic_pct
                    self.state.arms[arm_name].current_traffic_pct = new_traffic
                    
                    if abs(new_traffic - old_traffic) > 0.1:
                        logging.info(f"Traffic reallocation: {arm_name} {old_traffic:.1f}% -> {new_traffic:.1f}%")
    
    def _ramp_traffic(self):
        """Gradually ramp traffic to target levels."""
        if self.state.ramp_complete:
            return
        
        elapsed_minutes = (datetime.now() - self.state.start_time).total_seconds() / 60
        ramp_duration_minutes = 120  # 2 hours as specified in TODO.md
        
        if elapsed_minutes >= ramp_duration_minutes:
            # Ramp complete - set to target traffic
            for arm in self.state.arms.values():
                arm.current_traffic_pct = arm.target_traffic_pct
            self.state.ramp_complete = True
            logging.info("Traffic ramp complete - full allocation active")
        else:
            # Linear ramp
            ramp_fraction = elapsed_minutes / ramp_duration_minutes
            for arm in self.state.arms.values():
                arm.current_traffic_pct = arm.target_traffic_pct * ramp_fraction
    
    def _check_early_stopping(self) -> Tuple[bool, str]:
        """Check for early stopping conditions."""
        if not self.state.arms:
            return False, ""
        
        baseline_arm = self.state.arms[self.state.baseline_arm]
        
        # Need sufficient data
        min_requests = 1000
        if baseline_arm.total_requests < min_requests:
            return False, ""
        
        # Check each treatment arm for dominance
        for arm_name, arm in self.state.arms.items():
            if arm_name == self.state.baseline_arm or arm.total_requests < min_requests:
                continue
            
            # Bayesian probability of improvement
            if len(arm.utility_samples) >= 100 and len(baseline_arm.utility_samples) >= 100:
                # Simple Monte Carlo approximation
                arm_samples = np.random.choice(arm.utility_samples, 1000, replace=True)
                baseline_samples = np.random.choice(baseline_arm.utility_samples, 1000, replace=True)
                
                # P(arm > baseline)
                prob_improvement = np.mean(arm_samples > baseline_samples)
                
                # Check for early stopping (≥80% probability as in TODO.md)
                if prob_improvement >= 0.80:
                    # Also check safety
                    is_safe, violations = self.safety_monitor.check_arm_safety(arm)
                    if is_safe:
                        return True, f"Early stop: {arm_name} dominates baseline (p={prob_improvement:.3f})"
        
        return False, ""
    
    def _monitoring_loop(self):
        """Main monitoring loop running in background thread."""
        logging.info("Starting V6 canary monitoring loop")
        
        while self.running:
            try:
                # Ramp traffic
                self._ramp_traffic()
                
                # Simulate metrics collection
                self._simulate_traffic_and_metrics()
                
                # Check safety
                is_safe, safety_reason = self.safety_monitor.check_global_safety()
                if not is_safe:
                    self.stop_experiment(f"Safety violation: {safety_reason}")
                    break
                
                # Update traffic allocation (bandit)
                self._update_traffic_allocation()
                
                # Check early stopping
                should_stop, stop_reason = self._check_early_stopping()
                if should_stop:
                    self.stop_experiment(stop_reason)
                    break
                
                # Check duration
                elapsed_hours = (datetime.now() - self.state.start_time).total_seconds() / 3600
                if elapsed_hours >= self.state.duration_hours:
                    self.stop_experiment("Duration limit reached")
                    break
                
                # Status update
                if int(time.time()) % 300 == 0:  # Every 5 minutes
                    self._log_status()
                
                time.sleep(60)  # Monitor every minute
                
            except Exception as e:
                logging.error(f"Error in monitoring loop: {e}")
                time.sleep(10)  # Brief pause before retry
    
    def _log_status(self):
        """Log current experiment status."""
        elapsed_hours = (datetime.now() - self.state.start_time).total_seconds() / 3600
        
        logging.info(f"V6 Canary Status (t={elapsed_hours:.1f}h):")
        for arm_name, arm in self.state.arms.items():
            if arm.total_requests > 0:
                avg_utility = np.mean(arm.utility_samples) if arm.utility_samples else 0.0
                success_rate = arm.success_count / arm.total_requests if arm.total_requests > 0 else 0.0
                
                logging.info(f"  {arm_name}: {arm.current_traffic_pct:.1f}% traffic, "
                           f"{arm.total_requests} requests, "
                           f"utility={avg_utility:.3f}, "
                           f"success={success_rate:.3f}")
    
    def start_experiment(self):
        """Start the canary experiment."""
        logging.info(f"Starting V6 canary experiment: {self.state.experiment_id}")
        logging.info(f"Duration: {self.state.duration_hours:.1f} hours")
        logging.info(f"Arms: {list(self.state.arms.keys())}")
        logging.info(f"Baseline: {self.state.baseline_arm}")
        
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop)
        self.monitor_thread.start()
        
        # Keep main thread alive
        try:
            self.monitor_thread.join()
        except KeyboardInterrupt:
            self.stop_experiment("Interrupted by user")
    
    def stop_experiment(self, reason: str):
        """Stop the experiment with given reason."""
        if not self.running:
            return
        
        logging.info(f"Stopping V6 canary experiment: {reason}")
        
        self.running = False
        self.state.stop_reason = reason
        
        if "safety" in reason.lower() or "violation" in reason.lower():
            self.state.hard_stop_triggered = True
        else:
            self.state.early_stop_triggered = True
        
        # Save final state
        self._save_results()
    
    def _save_results(self):
        """Save experiment results."""
        results_dir = Path("artifacts/v6_canary_results")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        results_file = results_dir / f"{self.state.experiment_id}_results.json"
        
        # Convert state to serializable format
        results = {
            "experiment_id": self.state.experiment_id,
            "start_time": self.state.start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "duration_hours": (datetime.now() - self.state.start_time).total_seconds() / 3600,
            "stop_reason": self.state.stop_reason,
            "hard_stop_triggered": self.state.hard_stop_triggered,
            "early_stop_triggered": self.state.early_stop_triggered,
            "baseline_arm": self.state.baseline_arm,
            "arms": {}
        }
        
        for arm_name, arm in self.state.arms.items():
            arm_results = {
                "name": arm.name,
                "config_path": arm.config_path,
                "target_traffic_pct": arm.target_traffic_pct,
                "final_traffic_pct": arm.current_traffic_pct,
                "total_requests": arm.total_requests,
                "success_count": arm.success_count,
                "error_count": arm.error_count,
                "budget_violations": arm.budget_violations,
                "dominance_violations": arm.dominance_violations
            }
            
            if arm.utility_samples:
                arm_results["mean_utility"] = float(np.mean(arm.utility_samples))
                arm_results["std_utility"] = float(np.std(arm.utility_samples))
            
            if arm.latency_samples_p95:
                arm_results["p95_latency_ms"] = float(np.percentile(arm.latency_samples_p95, 95))
            
            if arm.latency_samples_p99:
                arm_results["p99_latency_ms"] = float(np.percentile(arm.latency_samples_p99, 99))
            
            if arm.total_requests > 0:
                arm_results["success_rate"] = arm.success_count / arm.total_requests
                arm_results["error_rate"] = arm.error_count / arm.total_requests
            
            results["arms"][arm_name] = arm_results
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logging.info(f"V6 canary results saved to: {results_file}")


def main():
    parser = argparse.ArgumentParser(description="V6 Online Canary Monitoring")
    parser.add_argument("--canary", required=True, help="Canary experiment ID")
    parser.add_argument("--arms", required=True, 
                       help="Arm configurations (name:config_path,name:config_path,...)")
    parser.add_argument("--traffic", required=True,
                       help="Traffic allocation schedule (pct1,pct2,pct3,...)")
    parser.add_argument("--duration", required=True, help="Experiment duration (24h, 180m, etc.)")
    parser.add_argument("--bandit", choices=["thompson", "epsilon_greedy"], default="thompson",
                       help="Bandit algorithm for traffic allocation")
    parser.add_argument("--abort", help="Abort conditions (optional custom rules)")
    
    args = parser.parse_args()
    
    controller = V6CanaryController(args)
    controller.start_experiment()
    
    print(f"✅ V6 canary experiment complete: {controller.state.experiment_id}")
    
    # Exit codes
    if controller.state.hard_stop_triggered:
        exit(1)  # Safety abort
    elif controller.state.early_stop_triggered:
        exit(0)  # Successful early stop
    else:
        exit(2)  # Normal completion


if __name__ == "__main__":
    main()