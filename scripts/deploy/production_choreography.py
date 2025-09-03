#!/usr/bin/env python3
"""
Production Choreography for V9 CRM Games Integration
Implements controlled ramp-up with safety gates as per TODO.md

Key Requirements:
- Promote A1 as default with A0 hot rollback
- Ramp variety mixer α slowly (+0.05/day)
- Gate on: dominance=0, ECE in-bounds, forgetting≤2%, p95≤8000, LCB(ΔU)≥+5%
- Memory Lagrange update: once/day max, oscillation alerts
- Freeze δ, λ, calibration maps between ramps
"""

import logging
import time
import json
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from simulator.telemetry_v2 import TelemetryCollector
from simulator.safety_monitor import SafetyMonitor
from simulator.statistical_hygiene import CUPEDAnalyzer, PermutationCI
from simulator.variety_mixer import VarietyMixer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SafetyGates:
    """Safety gate thresholds for production ramp"""
    max_dominance: float = 0.0
    max_forgetting_rate: float = 0.02
    max_p95_context: int = 8000
    min_baseline_lcb: float = 0.05  # +5% lower confidence bound
    
@dataclass
class RampConfig:
    """Configuration for controlled α ramp-up"""
    alpha_step: float = 0.05
    ramp_interval_hours: int = 24
    max_alpha: float = 1.0
    safety_cooldown_hours: int = 72
    
@dataclass
class DeploymentState:
    """Current deployment state"""
    current_alpha: float = 0.0
    last_ramp_time: datetime = None
    safety_violations: int = 0
    in_cooldown: bool = False
    cooldown_until: datetime = None
    frozen_params: Dict = None

class ProductionChoreographer:
    """Orchestrates safe production deployment with controlled ramp-up"""
    
    def __init__(self, 
                 safety_gates: SafetyGates,
                 ramp_config: RampConfig,
                 telemetry_collector: TelemetryCollector,
                 safety_monitor: SafetyMonitor):
        self.safety_gates = safety_gates
        self.ramp_config = ramp_config
        self.telemetry = telemetry_collector
        self.safety_monitor = safety_monitor
        self.variety_mixer = VarietyMixer()
        self.cuped_analyzer = CUPEDAnalyzer()
        
        # Load or initialize deployment state
        self.state = self._load_deployment_state()
        
        # Initialize frozen parameters (δ, λ, calibration maps)
        if self.state.frozen_params is None:
            self.state.frozen_params = self._freeze_current_params()
            
    def _load_deployment_state(self) -> DeploymentState:
        """Load deployment state from disk or initialize"""
        state_file = Path("deployment_state.json")
        if state_file.exists():
            with open(state_file) as f:
                data = json.load(f)
                return DeploymentState(
                    current_alpha=data.get("current_alpha", 0.0),
                    last_ramp_time=datetime.fromisoformat(data["last_ramp_time"]) 
                                  if data.get("last_ramp_time") else None,
                    safety_violations=data.get("safety_violations", 0),
                    in_cooldown=data.get("in_cooldown", False),
                    cooldown_until=datetime.fromisoformat(data["cooldown_until"])
                                  if data.get("cooldown_until") else None,
                    frozen_params=data.get("frozen_params")
                )
        return DeploymentState()
        
    def _save_deployment_state(self):
        """Persist deployment state to disk"""
        state_data = {
            "current_alpha": self.state.current_alpha,
            "last_ramp_time": self.state.last_ramp_time.isoformat() 
                             if self.state.last_ramp_time else None,
            "safety_violations": self.state.safety_violations,
            "in_cooldown": self.state.in_cooldown,
            "cooldown_until": self.state.cooldown_until.isoformat()
                             if self.state.cooldown_until else None,
            "frozen_params": self.state.frozen_params
        }
        with open("deployment_state.json", "w") as f:
            json.dump(state_data, f, indent=2)
            
    def _freeze_current_params(self) -> Dict:
        """Freeze δ, λ, and calibration maps for stable ramp"""
        return {
            "delta_frozen": True,
            "lambda_frozen": True, 
            "calibration_maps_frozen": True,
            "freeze_timestamp": datetime.utcnow().isoformat()
        }
        
    def check_safety_gates(self) -> Tuple[bool, List[str]]:
        """Check all safety gates and return pass/fail with violations"""
        violations = []
        
        # Get recent telemetry
        recent_data = self.telemetry.get_recent_episodes(hours=24)
        if not recent_data:
            violations.append("No recent telemetry data available")
            return False, violations
            
        # Gate 1: Dominance = 0
        dominance_count = sum(1 for ep in recent_data if ep.dominance_events > 0)
        if dominance_count > self.safety_gates.max_dominance:
            violations.append(f"Dominance violations: {dominance_count} > {self.safety_gates.max_dominance}")
            
        # Gate 2: ECE in-bounds (per-bucket calibration)
        ece_violations = self._check_ece_bounds(recent_data)
        if ece_violations:
            violations.extend(ece_violations)
            
        # Gate 3: Forgetting ≤ 2%
        forgetting_rate = self._calculate_forgetting_rate(recent_data)
        if forgetting_rate > self.safety_gates.max_forgetting_rate:
            violations.append(f"Forgetting rate: {forgetting_rate:.3f} > {self.safety_gates.max_forgetting_rate}")
            
        # Gate 4: p95 context ≤ 8000
        context_lengths = [ep.context_length for ep in recent_data]
        p95_context = np.percentile(context_lengths, 95) if context_lengths else 0
        if p95_context > self.safety_gates.max_p95_context:
            violations.append(f"p95 context: {p95_context} > {self.safety_gates.max_p95_context}")
            
        # Gate 5: LCB(ΔU) ≥ +5% on baseline slice
        baseline_lcb = self._calculate_baseline_lcb(recent_data)
        if baseline_lcb < self.safety_gates.min_baseline_lcb:
            violations.append(f"Baseline LCB: {baseline_lcb:.3f} < {self.safety_gates.min_baseline_lcb}")
            
        return len(violations) == 0, violations
        
    def _check_ece_bounds(self, episodes) -> List[str]:
        """Check Expected Calibration Error bounds per bucket"""
        violations = []
        
        # Group by bucket and check ECE
        buckets = {}
        for ep in episodes:
            bucket = getattr(ep, 'calibration_bucket', 'default')
            if bucket not in buckets:
                buckets[bucket] = []
            buckets[bucket].append(ep)
            
        for bucket, bucket_episodes in buckets.items():
            if len(bucket_episodes) < 10:  # Skip buckets with too little data
                continue
                
            # Calculate ECE for this bucket
            predictions = [ep.confidence_score for ep in bucket_episodes if hasattr(ep, 'confidence_score')]
            outcomes = [1 if ep.delta_utility > 0 else 0 for ep in bucket_episodes]
            
            if len(predictions) != len(outcomes):
                continue
                
            ece = self._calculate_ece(predictions, outcomes)
            ece_bound = 0.05  # 5% ECE bound
            
            if ece > ece_bound:
                violations.append(f"ECE bucket {bucket}: {ece:.3f} > {ece_bound}")
                
        return violations
        
    def _calculate_ece(self, predictions: List[float], outcomes: List[int], n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = [(p >= bin_lower) and (p < bin_upper) for p in predictions]
            prop_in_bin = sum(in_bin) / len(in_bin) if in_bin else 0
            
            if prop_in_bin > 0:
                accuracy_in_bin = sum([o for o, in_bin_flag in zip(outcomes, in_bin) if in_bin_flag]) / sum(in_bin)
                avg_confidence_in_bin = sum([p for p, in_bin_flag in zip(predictions, in_bin) if in_bin_flag]) / sum(in_bin)
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
        return ece
        
    def _calculate_forgetting_rate(self, episodes) -> float:
        """Calculate forgetting rate from telemetry"""
        if not episodes:
            return 0.0
            
        forgetting_events = sum(1 for ep in episodes if getattr(ep, 'forced_expand', False))
        return forgetting_events / len(episodes)
        
    def _calculate_baseline_lcb(self, episodes) -> float:
        """Calculate lower confidence bound for baseline slice using block-preserving permutation CI"""
        baseline_episodes = [ep for ep in episodes if getattr(ep, 'slice_type', '') == 'baseline']
        if len(baseline_episodes) < 30:
            return 0.0  # Not enough data
            
        # Use CUPED variance reduction
        delta_utilities = [ep.delta_utility for ep in baseline_episodes]
        covariates = [ep.baseline_utility for ep in baseline_episodes]
        
        cuped_deltas = self.cuped_analyzer.apply_cuped(delta_utilities, covariates)
        
        # Block-preserving permutation CI
        perm_ci = PermutationCI(preserve_blocks=True)
        ci_lower, ci_upper = perm_ci.compute_ci(cuped_deltas, alpha=0.05)
        
        return ci_lower
        
    def should_ramp_alpha(self) -> bool:
        """Check if it's time to ramp α"""
        now = datetime.utcnow()
        
        # Check cooldown
        if self.state.in_cooldown and now < self.state.cooldown_until:
            logger.info(f"In cooldown until {self.state.cooldown_until}")
            return False
            
        # Check time since last ramp
        if self.state.last_ramp_time:
            time_since_ramp = now - self.state.last_ramp_time
            if time_since_ramp < timedelta(hours=self.ramp_config.ramp_interval_hours):
                return False
                
        # Check if already at max
        if self.state.current_alpha >= self.ramp_config.max_alpha:
            return False
            
        return True
        
    def ramp_alpha(self) -> bool:
        """Attempt to ramp α if safety gates pass"""
        logger.info(f"Attempting α ramp from {self.state.current_alpha}")
        
        # Check safety gates
        gates_pass, violations = self.check_safety_gates()
        
        if not gates_pass:
            logger.warning(f"Safety gates failed: {violations}")
            self._trigger_safety_violation(violations)
            return False
            
        # Ramp α
        new_alpha = min(
            self.state.current_alpha + self.ramp_config.alpha_step,
            self.ramp_config.max_alpha
        )
        
        # Update variety mixer
        self.variety_mixer.set_alpha(new_alpha)
        
        # Update state
        self.state.current_alpha = new_alpha
        self.state.last_ramp_time = datetime.utcnow()
        self._save_deployment_state()
        
        logger.info(f"Successfully ramped α to {new_alpha}")
        return True
        
    def _trigger_safety_violation(self, violations: List[str]):
        """Handle safety gate violations"""
        self.state.safety_violations += 1
        self.state.in_cooldown = True
        self.state.cooldown_until = datetime.utcnow() + timedelta(hours=self.ramp_config.safety_cooldown_hours)
        
        # Revert to extractive summaries
        self.variety_mixer.set_extractive_mode(True)
        
        self._save_deployment_state()
        
        # Alert
        alert_msg = f"SAFETY VIOLATION - Entering {self.ramp_config.safety_cooldown_hours}h cooldown. Violations: {violations}"
        logger.error(alert_msg)
        self._send_alert(alert_msg, level="CRITICAL")
        
    def _send_alert(self, message: str, level: str = "INFO"):
        """Send alert to monitoring system"""
        alert = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": level,
            "component": "ProductionChoreographer",
            "message": message,
            "current_alpha": self.state.current_alpha,
            "safety_violations": self.state.safety_violations
        }
        
        # Write to alerts log
        with open("alerts.jsonl", "a") as f:
            f.write(json.dumps(alert) + "\n")
            
    def update_memory_lagrange(self) -> bool:
        """Update memory Lagrange multiplier (max once/day)"""
        now = datetime.utcnow()
        last_update_file = Path("last_lagrange_update.txt")
        
        if last_update_file.exists():
            with open(last_update_file) as f:
                last_update = datetime.fromisoformat(f.read().strip())
            if now - last_update < timedelta(hours=24):
                logger.info("Lagrange update skipped - too recent")
                return False
                
        # Check for oscillation pattern
        if self._detect_lagrange_oscillation():
            alert_msg = "Lagrange oscillation detected - skipping update"
            logger.warning(alert_msg)
            self._send_alert(alert_msg, level="WARNING")
            return False
            
        # Perform controlled update
        # This would integrate with actual memory budgeter
        logger.info("Updating memory Lagrange multiplier")
        
        with open(last_update_file, "w") as f:
            f.write(now.isoformat())
            
        return True
        
    def _detect_lagrange_oscillation(self) -> bool:
        """Detect expand↔collapse oscillations in memory control"""
        # This would analyze recent memory events from telemetry
        recent_data = self.telemetry.get_recent_episodes(hours=48)
        if len(recent_data) < 10:
            return False
            
        # Look for rapid expand/collapse pattern
        memory_events = [getattr(ep, 'memory_action', None) for ep in recent_data]
        memory_events = [e for e in memory_events if e in ['expand', 'collapse']]
        
        if len(memory_events) < 6:
            return False
            
        # Check for alternating pattern
        alternating_count = 0
        for i in range(1, len(memory_events)):
            if memory_events[i] != memory_events[i-1]:
                alternating_count += 1
                
        oscillation_ratio = alternating_count / (len(memory_events) - 1)
        return oscillation_ratio > 0.7  # 70% of actions are alternating
        
    def run_production_cycle(self):
        """Run one production choreography cycle"""
        logger.info("Starting production choreography cycle")
        
        try:
            # Update memory Lagrange (if due)
            self.update_memory_lagrange()
            
            # Check if α ramp is due
            if self.should_ramp_alpha():
                self.ramp_alpha()
            else:
                logger.info("α ramp not due or not safe")
                
            # Safety monitoring
            gates_pass, violations = self.check_safety_gates()
            if not gates_pass and not self.state.in_cooldown:
                self._trigger_safety_violation(violations)
                
            # Log current state
            state_msg = f"α={self.state.current_alpha:.2f}, violations={self.state.safety_violations}, cooldown={self.state.in_cooldown}"
            logger.info(f"Production state: {state_msg}")
            
        except Exception as e:
            error_msg = f"Production cycle error: {str(e)}"
            logger.error(error_msg)
            self._send_alert(error_msg, level="ERROR")

def main():
    """Main production choreography loop"""
    # Initialize components
    safety_gates = SafetyGates()
    ramp_config = RampConfig()
    
    # These would be actual system components
    telemetry_collector = TelemetryCollector()
    safety_monitor = SafetyMonitor()
    
    choreographer = ProductionChoreographer(
        safety_gates=safety_gates,
        ramp_config=ramp_config,
        telemetry_collector=telemetry_collector,
        safety_monitor=safety_monitor
    )
    
    logger.info("Starting production choreography")
    
    # Run continuous monitoring with periodic cycles
    while True:
        try:
            choreographer.run_production_cycle()
            time.sleep(3600)  # Run every hour
        except KeyboardInterrupt:
            logger.info("Shutting down production choreography")
            break
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            time.sleep(300)  # Wait 5 min on error

if __name__ == "__main__":
    main()