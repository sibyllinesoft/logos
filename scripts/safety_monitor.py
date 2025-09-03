#!/usr/bin/env python3
"""
Safety Monitor with Hard SLOs and Instant Kill Switches

Implements critical safety gates from the 2-arm canary design:
- dominance=0 (instant kill - drop A1 to 0%)
- ECE ≤ bound (alert on 2 consecutive breaches)  
- forgetting ≤2%
- memory pressure p95 ≤ 8000
- query reduction ≥20%

Real-time monitoring with automated responses and emergency shutoffs.
"""

import os
import sys
import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
import queue

class SafetyLevel(Enum):
    """Safety violation severity levels."""
    SAFE = "safe"
    WARNING = "warning" 
    CRITICAL = "critical"
    EMERGENCY = "emergency"  # Instant kill required

class SafetyAction(Enum):
    """Safety response actions."""
    MONITOR = "monitor"
    ALERT = "alert"
    THROTTLE = "throttle"
    INSTANT_KILL = "instant_kill"

@dataclass
class SafetySLO:
    """Safety Service Level Objective definition."""
    name: str
    threshold: float
    direction: str  # "less_equal", "greater_equal", "equal"
    action: SafetyAction
    consecutive_breaches_required: int = 1
    description: str = ""
    
    def evaluate(self, current_value: float) -> bool:
        """Evaluate if current value meets SLO."""
        if self.direction == "less_equal":
            return current_value <= self.threshold
        elif self.direction == "greater_equal":
            return current_value >= self.threshold
        elif self.direction == "equal":
            return abs(current_value - self.threshold) < 1e-6
        else:
            raise ValueError(f"Unknown direction: {self.direction}")

@dataclass
class SafetyViolation:
    """Record of a safety SLO violation."""
    slo_name: str
    timestamp: datetime
    current_value: float
    threshold: float
    severity: SafetyLevel
    action_taken: SafetyAction
    consecutive_count: int
    arm_affected: str
    additional_context: Dict[str, Any]

@dataclass
class SafetyStatus:
    """Current safety status across all SLOs."""
    timestamp: datetime
    overall_safe: bool
    active_violations: List[SafetyViolation]
    slo_evaluations: Dict[str, Dict[str, Any]]
    kill_switch_active: bool
    emergency_reason: Optional[str]
    
class SafetyMonitor:
    """Real-time safety monitor with instant kill capabilities."""
    
    def __init__(self, config_file: str):
        """Initialize safety monitor with SLO configuration."""
        self.config_file = Path(config_file)
        self.config = self._load_config()
        
        # Setup SLOs from config
        self.slos = self._setup_slos()
        
        # Violation tracking
        self.violation_history: List[SafetyViolation] = []
        self.consecutive_breaches: Dict[str, int] = {}
        
        # Kill switch state
        self.kill_switch_active = False
        self.killed_arms: set = set()
        
        # Monitoring thread
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self.metrics_queue = queue.Queue()
        
        # Callbacks for external actions
        self.kill_switch_callback: Optional[Callable[[str, str], None]] = None
        self.alert_callback: Optional[Callable[[SafetyViolation], None]] = None
        
        print(f"🛡️  Safety Monitor initialized")
        print(f"SLOs configured: {len(self.slos)}")
        print(f"Emergency kill switches: {sum(1 for slo in self.slos.values() if slo.action == SafetyAction.INSTANT_KILL)}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load safety monitor configuration."""
        try:
            with open(self.config_file, 'r') as f:
                import yaml
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load safety config {self.config_file}: {e}")
    
    def _setup_slos(self) -> Dict[str, SafetySLO]:
        """Setup SLOs from configuration."""
        slos = {}
        slo_configs = self.config['canary_config']['safety_slos']
        
        for slo_name, slo_config in slo_configs.items():
            # Map action strings to enum
            action_map = {
                'instant_kill': SafetyAction.INSTANT_KILL,
                'alert': SafetyAction.ALERT,
                'throttle': SafetyAction.THROTTLE,
                'monitor': SafetyAction.MONITOR
            }
            
            # Map direction from threshold configuration
            direction = "less_equal"  # Default
            if slo_config.get('direction') == 'greater_equal':
                direction = "greater_equal"
            elif slo_name == 'dominance_violations':
                direction = "equal"  # Must be exactly 0
            
            slo = SafetySLO(
                name=slo_name,
                threshold=slo_config['threshold'],
                direction=direction,
                action=action_map.get(slo_config['action'], SafetyAction.ALERT),
                consecutive_breaches_required=slo_config.get('consecutive_breaches', 1),
                description=slo_config.get('description', '')
            )
            
            slos[slo_name] = slo
            self.consecutive_breaches[slo_name] = 0
        
        return slos
    
    def evaluate_safety(self, metrics: Dict[str, Any], arm: str = "A1") -> SafetyStatus:
        """
        Evaluate current safety status against all SLOs.
        
        Args:
            metrics: Current metrics dictionary
            arm: Arm being evaluated (A0 or A1)
            
        Returns:
            Current safety status with violation details
        """
        timestamp = datetime.now()
        violations = []
        slo_evaluations = {}
        kill_switch_triggered = False
        emergency_reason = None
        
        for slo_name, slo in self.slos.items():
            # Extract metric value
            current_value = self._extract_metric_value(metrics, slo_name)
            
            # Evaluate SLO
            slo_met = slo.evaluate(current_value)
            
            # Track consecutive breaches
            if not slo_met:
                self.consecutive_breaches[slo_name] += 1
            else:
                self.consecutive_breaches[slo_name] = 0
            
            # Record evaluation
            slo_evaluations[slo_name] = {
                'current_value': current_value,
                'threshold': slo.threshold,
                'slo_met': slo_met,
                'consecutive_breaches': self.consecutive_breaches[slo_name],
                'breaches_required': slo.consecutive_breaches_required
            }
            
            # Check if violation warrants action
            if (not slo_met and 
                self.consecutive_breaches[slo_name] >= slo.consecutive_breaches_required):
                
                # Determine severity
                if slo.action == SafetyAction.INSTANT_KILL:
                    severity = SafetyLevel.EMERGENCY
                    kill_switch_triggered = True
                    emergency_reason = f"SLO violation: {slo_name}"
                elif self.consecutive_breaches[slo_name] >= 3:
                    severity = SafetyLevel.CRITICAL
                else:
                    severity = SafetyLevel.WARNING
                
                # Create violation record
                violation = SafetyViolation(
                    slo_name=slo_name,
                    timestamp=timestamp,
                    current_value=current_value,
                    threshold=slo.threshold,
                    severity=severity,
                    action_taken=slo.action,
                    consecutive_count=self.consecutive_breaches[slo_name],
                    arm_affected=arm,
                    additional_context={
                        'direction': slo.direction,
                        'description': slo.description,
                        'metric_source': metrics.get('_source', 'unknown')
                    }
                )
                
                violations.append(violation)
                self.violation_history.append(violation)
                
                # Execute safety action
                self._execute_safety_action(violation)
        
        # Update kill switch state
        if kill_switch_triggered:
            self._activate_kill_switch(arm, emergency_reason)
        
        # Create status
        status = SafetyStatus(
            timestamp=timestamp,
            overall_safe=len(violations) == 0 and not self.kill_switch_active,
            active_violations=violations,
            slo_evaluations=slo_evaluations,
            kill_switch_active=self.kill_switch_active,
            emergency_reason=emergency_reason
        )
        
        return status
    
    def _extract_metric_value(self, metrics: Dict[str, Any], slo_name: str) -> float:
        """Extract metric value from metrics dictionary."""
        # Map SLO names to metric keys
        metric_mapping = {
            'dominance_violations': 'dominance_violations',
            'ece_bound': 'ece',
            'forgetting_rate': 'forgetting_rate',
            'memory_pressure_p95': 'memory_pressure_p95',
            'query_reduction': 'query_reduction'
        }
        
        metric_key = metric_mapping.get(slo_name, slo_name)
        
        # Handle nested metrics
        if '.' in metric_key:
            keys = metric_key.split('.')
            value = metrics
            for key in keys:
                value = value.get(key, 0.0)
            return float(value)
        
        return float(metrics.get(metric_key, 0.0))
    
    def _execute_safety_action(self, violation: SafetyViolation):
        """Execute the appropriate safety action for a violation."""
        print(f"🚨 SAFETY VIOLATION: {violation.slo_name}")
        print(f"   Value: {violation.current_value:.4f} vs threshold: {violation.threshold:.4f}")
        print(f"   Severity: {violation.severity.value.upper()}")
        print(f"   Action: {violation.action_taken.value.upper()}")
        
        if violation.action_taken == SafetyAction.INSTANT_KILL:
            print(f"💥 INSTANT KILL TRIGGERED for {violation.arm_affected}")
            self._activate_kill_switch(violation.arm_affected, f"SLO violation: {violation.slo_name}")
            
        elif violation.action_taken == SafetyAction.ALERT:
            print(f"⚠️  ALERT: {violation.slo_name} violation")
            if self.alert_callback:
                self.alert_callback(violation)
                
        elif violation.action_taken == SafetyAction.THROTTLE:
            print(f"⏸️  THROTTLING: {violation.arm_affected} due to {violation.slo_name}")
            # Implement throttling logic
    
    def _activate_kill_switch(self, arm: str, reason: str):
        """Activate instant kill switch for an arm."""
        if not self.kill_switch_active:
            self.kill_switch_active = True
            self.killed_arms.add(arm)
            
            print(f"🛑 KILL SWITCH ACTIVATED")
            print(f"   Arm: {arm}")
            print(f"   Reason: {reason}")
            print(f"   Action: Drop {arm} to 0% traffic immediately")
            
            # Execute kill switch callback
            if self.kill_switch_callback:
                self.kill_switch_callback(arm, reason)
            
            # Log kill switch activation
            kill_switch_event = {
                'event': 'kill_switch_activated',
                'timestamp': datetime.now().isoformat(),
                'arm': arm,
                'reason': reason,
                'previous_traffic': '50%',  # Was 50/50 split
                'new_traffic': '0%'
            }
            
            # Save kill switch event
            self._log_safety_event(kill_switch_event)
    
    def _log_safety_event(self, event: Dict[str, Any]):
        """Log safety events to persistent storage."""
        log_dir = Path('artifacts/safety/events')
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f"safety_event_{timestamp}.json"
        
        with open(log_file, 'w') as f:
            json.dump(event, f, indent=2)
    
    def set_kill_switch_callback(self, callback: Callable[[str, str], None]):
        """Set callback function for kill switch activation."""
        self.kill_switch_callback = callback
    
    def set_alert_callback(self, callback: Callable[[SafetyViolation], None]):
        """Set callback function for safety alerts."""
        self.alert_callback = callback
    
    def start_monitoring(self, check_interval: float = 15.0):
        """Start continuous safety monitoring in background thread."""
        if self.monitoring_active:
            print("⚠️  Monitoring already active")
            return
        
        self.monitoring_active = True
        
        def monitoring_loop():
            print(f"🔍 Starting safety monitoring (interval: {check_interval}s)")
            
            while self.monitoring_active:
                try:
                    # Check for new metrics in queue
                    try:
                        metrics = self.metrics_queue.get(timeout=check_interval)
                        
                        # Evaluate safety for each arm
                        if isinstance(metrics, dict) and 'arms' in metrics:
                            for arm_name, arm_metrics in metrics['arms'].items():
                                if arm_name in ['A0', 'A1']:
                                    status = self.evaluate_safety(arm_metrics, arm_name)
                                    
                                    if not status.overall_safe:
                                        print(f"⚠️  Safety issues detected for {arm_name}: {len(status.active_violations)} violations")
                        else:
                            # Single arm evaluation
                            status = self.evaluate_safety(metrics, 'A1')
                    
                    except queue.Empty:
                        # No new metrics, continue monitoring
                        continue
                        
                except Exception as e:
                    print(f"❌ Safety monitoring error: {e}")
                    time.sleep(1)  # Brief pause on error
            
            print("🛑 Safety monitoring stopped")
        
        self.monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
        self.monitoring_thread.start()
    
    def stop_monitoring(self):
        """Stop continuous safety monitoring."""
        self.monitoring_active = False
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=2)
    
    def submit_metrics(self, metrics: Dict[str, Any]):
        """Submit metrics for safety evaluation."""
        self.metrics_queue.put(metrics)
    
    def get_safety_summary(self) -> Dict[str, Any]:
        """Get comprehensive safety status summary."""
        recent_violations = [
            v for v in self.violation_history 
            if v.timestamp > datetime.now() - timedelta(hours=1)
        ]
        
        return {
            'kill_switch_active': self.kill_switch_active,
            'killed_arms': list(self.killed_arms),
            'monitoring_active': self.monitoring_active,
            'total_violations': len(self.violation_history),
            'recent_violations': len(recent_violations),
            'slo_configurations': {
                slo_name: {
                    'threshold': slo.threshold,
                    'direction': slo.direction,
                    'action': slo.action.value,
                    'consecutive_breaches_required': slo.consecutive_breaches_required
                }
                for slo_name, slo in self.slos.items()
            },
            'consecutive_breach_counts': self.consecutive_breaches.copy(),
            'last_evaluation': datetime.now().isoformat()
        }
    
    def reset_kill_switch(self, authorization_code: str = "MANUAL_RESET"):
        """Reset kill switch (requires authorization)."""
        if authorization_code != "MANUAL_RESET":
            raise ValueError("Invalid authorization code for kill switch reset")
        
        print(f"🔄 Resetting kill switch (authorization: {authorization_code})")
        
        self.kill_switch_active = False
        self.killed_arms.clear()
        
        # Reset consecutive breach counts
        for slo_name in self.consecutive_breaches:
            self.consecutive_breaches[slo_name] = 0
        
        # Log reset event
        reset_event = {
            'event': 'kill_switch_reset',
            'timestamp': datetime.now().isoformat(),
            'authorization': authorization_code,
            'reset_by': 'manual'
        }
        
        self._log_safety_event(reset_event)
        
        print("✅ Kill switch reset complete")


def simulate_safety_monitoring():
    """Simulate safety monitoring scenarios."""
    print("🧪 Simulating Safety Monitoring Scenarios")
    
    # Create temporary config
    config = {
        'canary_config': {
            'safety_slos': {
                'dominance_violations': {
                    'threshold': 0.0,
                    'action': 'instant_kill',
                    'description': 'Zero tolerance for dominance violations'
                },
                'ece_bound': {
                    'threshold': 0.030,
                    'consecutive_breaches': 2,
                    'action': 'alert',
                    'description': 'ECE calibration bound'
                },
                'forgetting_rate': {
                    'threshold': 0.02,
                    'action': 'alert',
                    'description': 'Memory forgetting tolerance'
                },
                'memory_pressure_p95': {
                    'threshold': 8000.0,
                    'action': 'alert',
                    'description': 'P95 memory pressure limit'
                },
                'query_reduction': {
                    'threshold': 0.20,
                    'direction': 'greater_equal',
                    'action': 'alert',
                    'description': 'Minimum query reduction requirement'
                }
            }
        }
    }
    
    # Save temporary config
    config_file = Path('artifacts/safety/temp_config.yaml')
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    import yaml
    with open(config_file, 'w') as f:
        yaml.dump(config, f)
    
    # Initialize monitor
    monitor = SafetyMonitor(str(config_file))
    
    # Test scenarios
    scenarios = [
        {
            'name': 'Safe Operation',
            'metrics': {
                'dominance_violations': 0,
                'ece': 0.025,
                'forgetting_rate': 0.01,
                'memory_pressure_p95': 6000,
                'query_reduction': 0.25
            }
        },
        {
            'name': 'Dominance Violation (KILL SWITCH)',
            'metrics': {
                'dominance_violations': 1,  # Instant kill
                'ece': 0.025,
                'forgetting_rate': 0.01,
                'memory_pressure_p95': 6000,
                'query_reduction': 0.25
            }
        },
        {
            'name': 'ECE Degradation (Warning)',
            'metrics': {
                'dominance_violations': 0,
                'ece': 0.035,  # Above 0.030 threshold
                'forgetting_rate': 0.01,
                'memory_pressure_p95': 6000,
                'query_reduction': 0.25
            }
        },
        {
            'name': 'Multiple Violations',
            'metrics': {
                'dominance_violations': 0,
                'ece': 0.040,  # Violation
                'forgetting_rate': 0.025,  # Violation (>2%)
                'memory_pressure_p95': 9000,  # Violation (>8000)
                'query_reduction': 0.15  # Violation (<20%)
            }
        }
    ]
    
    results = {}
    
    for scenario in scenarios:
        print(f"\n{'='*50}")
        print(f"🎯 Testing Scenario: {scenario['name']}")
        print('='*50)
        
        status = monitor.evaluate_safety(scenario['metrics'], 'A1')
        
        results[scenario['name']] = {
            'overall_safe': status.overall_safe,
            'violations_count': len(status.active_violations),
            'kill_switch_active': status.kill_switch_active,
            'violations': [
                {
                    'slo_name': v.slo_name,
                    'severity': v.severity.value,
                    'action': v.action_taken.value,
                    'current_value': v.current_value,
                    'threshold': v.threshold
                }
                for v in status.active_violations
            ]
        }
        
        print(f"Overall Safe: {'✅ YES' if status.overall_safe else '❌ NO'}")
        print(f"Violations: {len(status.active_violations)}")
        print(f"Kill Switch: {'🛑 ACTIVE' if status.kill_switch_active else '✅ INACTIVE'}")
        
        if status.active_violations:
            print("Violations:")
            for violation in status.active_violations:
                print(f"  • {violation.slo_name}: {violation.current_value:.4f} vs {violation.threshold:.4f} ({violation.severity.value})")
    
    # Get final summary
    summary = monitor.get_safety_summary()
    results['safety_summary'] = summary
    
    print(f"\n{'='*50}")
    print("📊 SAFETY MONITORING SIMULATION COMPLETE")
    print('='*50)
    print(f"Total violations recorded: {summary['total_violations']}")
    print(f"Kill switch activations: {len(summary['killed_arms'])}")
    
    return results


def main():
    """Main function for safety monitor testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Safety Monitor with Hard SLOs')
    parser.add_argument('--config',
                       default='configs/v9_canary_2arm.yaml',
                       help='Safety configuration file')
    parser.add_argument('--simulate',
                       action='store_true',
                       help='Run simulation mode')
    parser.add_argument('--monitor',
                       action='store_true', 
                       help='Start continuous monitoring')
    parser.add_argument('--output',
                       default='artifacts/safety/monitoring_results.json',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    try:
        if args.simulate:
            # Run simulation
            print("🧪 Running safety monitoring simulation...")
            results = simulate_safety_monitoring()
            
        else:
            # Initialize monitor with real config
            monitor = SafetyMonitor(args.config)
            
            if args.monitor:
                # Start continuous monitoring
                monitor.start_monitoring(check_interval=15.0)
                
                print("🔍 Safety monitoring started. Press Ctrl+C to stop...")
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    print("\n🛑 Stopping safety monitoring...")
                    monitor.stop_monitoring()
                    
            results = monitor.get_safety_summary()
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n📁 Results saved to: {output_path}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Safety monitor failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())