#!/usr/bin/env python3
"""
Live Monitoring & Triage System - 4 Critical Tripwires
Based on TODO.md specifications for immediate response to critical conditions
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from collections import deque
import numpy as np

@dataclass
class TripwireAlert:
    tripwire_id: str
    condition: str
    current_value: Any
    threshold: Any
    timestamp: float
    action: str

class LiveMonitoringSystem:
    """
    Monitor four critical tripwires during container execution:
    1. safety.jsonl: dominance_margin < 0 or rank_stable=false 
    2. calibration.jsonl: CUSUM on bucketed ECE residuals
    3. crm_actions.jsonl: GC pressure >0.9× for >5% steps
    4. voi_decisions.jsonl: forced-expand rate > historical p95
    """
    
    def __init__(self, base_path: Path):
        self.base_path = Path(base_path)
        self.logger = logging.getLogger(__name__)
        
        # Historical p95 for VOI forced-expand rate (from requirements)
        self.voi_historical_p95 = 0.15  # 15% forced expand rate
        
        # CUSUM parameters for ECE drift detection
        self.ece_cusum_threshold = 2.0
        self.ece_cusum_mu = 0.0
        self.ece_cusum_state = 0.0
        
        # GC pressure tracking
        self.gc_pressure_window = deque(maxlen=100)  # Track last 100 steps
        self.gc_pressure_threshold = 0.9
        self.gc_pressure_duration_threshold = 0.05  # 5% of steps
        
        # Alert system
        self.active_alerts: List[TripwireAlert] = []
        
        self.logger.info("LiveMonitoringSystem initialized with 4 tripwires")
    
    def monitor_safety_jsonl(self, safety_file: Path) -> Optional[TripwireAlert]:
        """
        Tripwire 1: safety.jsonl - dominance_margin < 0 or rank_stable=false
        Action: immediate expand-on-instability fallback
        """
        if not safety_file.exists():
            return None
            
        try:
            with open(safety_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    
                    # Check dominance margin
                    dominance_margin = data.get('dominance_margin', 1.0)
                    if dominance_margin < 0:
                        return TripwireAlert(
                            tripwire_id="safety_dominance",
                            condition="dominance_margin < 0",
                            current_value=dominance_margin,
                            threshold=0.0,
                            timestamp=time.time(),
                            action="expand-on-instability fallback + tag episode"
                        )
                    
                    # Check rank stability
                    rank_stable = data.get('rank_stable', True)
                    if not rank_stable:
                        return TripwireAlert(
                            tripwire_id="safety_rank_stability",
                            condition="rank_stable=false",
                            current_value=rank_stable,
                            threshold=True,
                            timestamp=time.time(),
                            action="expand-on-instability fallback + tag episode"
                        )
                        
        except Exception as e:
            self.logger.error(f"Error monitoring safety.jsonl: {e}")
            
        return None
    
    def monitor_calibration_jsonl(self, calibration_file: Path) -> Optional[TripwireAlert]:
        """
        Tripwire 2: calibration.jsonl - CUSUM on bucketed ECE residuals
        Action: auto-expand per calibrator-binding rule
        """
        if not calibration_file.exists():
            return None
            
        try:
            with open(calibration_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    
                    # Get ECE residual for CUSUM
                    ece_residual = data.get('ece_residual', 0.0)
                    
                    # Update CUSUM
                    self.ece_cusum_state = max(0, self.ece_cusum_state + ece_residual - self.ece_cusum_mu)
                    
                    if self.ece_cusum_state > self.ece_cusum_threshold:
                        # Reset CUSUM after alert
                        cusum_value = self.ece_cusum_state
                        self.ece_cusum_state = 0.0
                        
                        return TripwireAlert(
                            tripwire_id="calibration_drift",
                            condition="CUSUM drift spike detected",
                            current_value=cusum_value,
                            threshold=self.ece_cusum_threshold,
                            timestamp=time.time(),
                            action="auto-expand per calibrator-binding rule"
                        )
                        
        except Exception as e:
            self.logger.error(f"Error monitoring calibration.jsonl: {e}")
            
        return None
    
    def monitor_crm_actions_jsonl(self, crm_file: Path) -> Optional[TripwireAlert]:
        """
        Tripwire 3: crm_actions.jsonl - GC pressure >0.9× for >5% steps
        Action: lower beam and increase index/query ratio
        """
        if not crm_file.exists():
            return None
            
        try:
            with open(crm_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    
                    # Track GC pressure
                    gc_pressure = data.get('gc_pressure', 0.0)
                    self.gc_pressure_window.append(gc_pressure)
                    
                    # Check if we have enough data and if threshold exceeded
                    if len(self.gc_pressure_window) >= 20:  # At least 20 steps
                        high_pressure_count = sum(1 for p in self.gc_pressure_window if p > self.gc_pressure_threshold)
                        high_pressure_rate = high_pressure_count / len(self.gc_pressure_window)
                        
                        if high_pressure_rate > self.gc_pressure_duration_threshold:
                            return TripwireAlert(
                                tripwire_id="crm_gc_pressure",
                                condition=f"GC pressure >{self.gc_pressure_threshold}× for >{self.gc_pressure_duration_threshold*100}% steps",
                                current_value=high_pressure_rate,
                                threshold=self.gc_pressure_duration_threshold,
                                timestamp=time.time(),
                                action="lower beam and increase index/query ratio"
                            )
                            
        except Exception as e:
            self.logger.error(f"Error monitoring crm_actions.jsonl: {e}")
            
        return None
    
    def monitor_voi_decisions_jsonl(self, voi_file: Path) -> Optional[TripwireAlert]:
        """
        Tripwire 4: voi_decisions.jsonl - forced-expand rate > historical p95
        Action: VOI threshold bump by smallest safe δ
        """
        if not voi_file.exists():
            return None
            
        forced_expands = 0
        total_decisions = 0
        
        try:
            with open(voi_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    
                    total_decisions += 1
                    if data.get('forced_expand', False):
                        forced_expands += 1
                        
            if total_decisions > 0:
                forced_expand_rate = forced_expands / total_decisions
                
                if forced_expand_rate > self.voi_historical_p95:
                    return TripwireAlert(
                        tripwire_id="voi_forced_expand",
                        condition=f"forced-expand rate > historical p95",
                        current_value=forced_expand_rate,
                        threshold=self.voi_historical_p95,
                        timestamp=time.time(),
                        action="VOI threshold bump by smallest safe δ"
                    )
                    
        except Exception as e:
            self.logger.error(f"Error monitoring voi_decisions.jsonl: {e}")
            
        return None
    
    def run_monitoring_cycle(self) -> List[TripwireAlert]:
        """Run one complete monitoring cycle checking all 4 tripwires"""
        alerts = []
        
        # Define expected log file locations
        log_files = {
            'safety': self.base_path / 'logs' / 'safety.jsonl',
            'calibration': self.base_path / 'logs' / 'calibration.jsonl', 
            'crm_actions': self.base_path / 'logs' / 'crm_actions.jsonl',
            'voi_decisions': self.base_path / 'logs' / 'voi_decisions.jsonl'
        }
        
        # Check each tripwire
        alert = self.monitor_safety_jsonl(log_files['safety'])
        if alert:
            alerts.append(alert)
            
        alert = self.monitor_calibration_jsonl(log_files['calibration'])
        if alert:
            alerts.append(alert)
            
        alert = self.monitor_crm_actions_jsonl(log_files['crm_actions'])
        if alert:
            alerts.append(alert)
            
        alert = self.monitor_voi_decisions_jsonl(log_files['voi_decisions'])
        if alert:
            alerts.append(alert)
            
        # Store active alerts
        self.active_alerts.extend(alerts)
        
        return alerts
    
    def check_public_lb_threshold(self, current_score: float) -> Optional[str]:
        """
        Check if public LB < 82% and return rollback action
        """
        if current_score < 0.82:  # 82% threshold from TODO.md
            if current_score < 0.75:  # Very low, use calibrator-refresh
                return "calibrator-refresh path with bound checks"
            else:
                return "re-submit with lowered beam + aggressive expand-on-instability"
        return None
    
    def generate_monitoring_report(self) -> Dict[str, Any]:
        """Generate monitoring status report"""
        return {
            "timestamp": time.time(),
            "active_alerts": [
                {
                    "tripwire_id": alert.tripwire_id,
                    "condition": alert.condition, 
                    "current_value": alert.current_value,
                    "threshold": alert.threshold,
                    "action": alert.action,
                    "alert_time": alert.timestamp
                }
                for alert in self.active_alerts
            ],
            "tripwires_status": {
                "safety_dominance": "monitoring",
                "safety_rank_stability": "monitoring", 
                "calibration_drift": "monitoring",
                "crm_gc_pressure": "monitoring",
                "voi_forced_expand": "monitoring"
            },
            "ece_cusum_state": self.ece_cusum_state,
            "gc_pressure_window_size": len(self.gc_pressure_window)
        }

def main():
    """Main monitoring loop"""
    logging.basicConfig(level=logging.INFO)
    
    base_path = Path("/media/nathan/Seagate Hub/Projects/logos")
    monitor = LiveMonitoringSystem(base_path)
    
    print("🚨 Starting Live Monitoring & Triage System")
    print("Monitoring 4 critical tripwires:")
    print("1. safety.jsonl: dominance_margin < 0 or rank_stable=false")
    print("2. calibration.jsonl: CUSUM on bucketed ECE residuals") 
    print("3. crm_actions.jsonl: GC pressure >0.9× for >5% steps")
    print("4. voi_decisions.jsonl: forced-expand rate > historical p95")
    print()
    
    try:
        while True:
            alerts = monitor.run_monitoring_cycle()
            
            if alerts:
                print(f"🚨 TRIPWIRE ALERTS ({len(alerts)}):")
                for alert in alerts:
                    print(f"  • {alert.tripwire_id}: {alert.condition}")
                    print(f"    Current: {alert.current_value}, Threshold: {alert.threshold}")
                    print(f"    Action: {alert.action}")
                print()
            
            # Generate status report
            report = monitor.generate_monitoring_report() 
            
            # Save monitoring state
            with open(base_path / "live_monitoring_status.json", "w") as f:
                json.dump(report, f, indent=2)
            
            time.sleep(5)  # Monitor every 5 seconds
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")
        
        # Final report
        final_report = monitor.generate_monitoring_report()
        print(f"\nFinal Status: {len(final_report['active_alerts'])} total alerts")

if __name__ == "__main__":
    main()