#!/usr/bin/env python3
"""
Safety Monitoring and Auto-Revert System (Clean Version)
Implements comprehensive safety monitoring with automatic rollback capabilities.
"""

import time
import logging
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from threading import Thread, Event
import queue

logger = logging.getLogger(__name__)

class SafetyLevel(Enum):
    """Safety alert levels"""
    GREEN = "green"      # All systems normal
    YELLOW = "yellow"    # Warning thresholds exceeded
    ORANGE = "orange"    # Critical thresholds exceeded  
    RED = "red"         # Emergency - auto-revert required

@dataclass
class SafetyTripwire:
    """Configuration for a safety tripwire"""
    name: str
    yellow_threshold: float
    orange_threshold: float
    red_threshold: float
    window_size: int = 100  # Number of measurements to consider
    auto_revert_on_red: bool = True
    enabled: bool = True

@dataclass
class SafetyAlert:
    """Safety alert generated when thresholds are exceeded"""
    tripwire_name: str
    level: SafetyLevel
    current_value: float
    threshold_exceeded: float
    timestamp: float
    auto_revert_triggered: bool = False
    message: str = ""

class SafetyMonitor:
    """
    Continuous safety monitoring with configurable tripwires and auto-revert.
    
    Monitors key safety metrics and triggers alerts/reverts when thresholds exceeded.
    """
    
    def __init__(self):
        """Initialize safety monitoring system"""
        
        self.tripwires: Dict[str, SafetyTripwire] = {}
        self.measurements: Dict[str, List[float]] = {}
        self.alerts: List[SafetyAlert] = []
        self.current_safety_level = SafetyLevel.GREEN
        
        # Auto-revert callbacks
        self.revert_callbacks: List[Callable[[], bool]] = []
        
        self.setup_default_tripwires()
        logger.info("Safety monitoring system initialized")
    
    def setup_default_tripwires(self):
        """Setup default safety tripwires"""
        
        default_tripwires = [
            SafetyTripwire(
                name="dominance_violations",
                yellow_threshold=0.0,
                orange_threshold=0.0,
                red_threshold=0.0,  # Zero tolerance
                window_size=10,
                auto_revert_on_red=True
            ),
            SafetyTripwire(
                name="p95_latency",
                yellow_threshold=600.0,  # 600ms warning
                orange_threshold=750.0,  # 750ms critical
                red_threshold=1000.0,    # 1000ms emergency
                window_size=50
            ),
            SafetyTripwire(
                name="calibration_drift",
                yellow_threshold=0.020,  # 2% warning
                orange_threshold=0.025,  # 2.5% critical
                red_threshold=0.035,     # 3.5% emergency
                window_size=100
            ),
        ]
        
        for tripwire in default_tripwires:
            self.add_tripwire(tripwire)
    
    def add_tripwire(self, tripwire: SafetyTripwire):
        """Add a safety tripwire"""
        
        self.tripwires[tripwire.name] = tripwire
        self.measurements[tripwire.name] = []
        
        logger.info(f"Added safety tripwire: {tripwire.name}")
    
    def add_revert_callback(self, callback: Callable[[], bool]):
        """Add a callback function for auto-revert"""
        self.revert_callbacks.append(callback)
    
    def record_measurement(self, tripwire_name: str, value: float):
        """Record a safety measurement"""
        
        if tripwire_name not in self.tripwires:
            logger.warning(f"Unknown tripwire: {tripwire_name}")
            return
        
        measurements = self.measurements[tripwire_name]
        measurements.append(value)
        
        # Maintain window size
        tripwire = self.tripwires[tripwire_name]
        if len(measurements) > tripwire.window_size:
            measurements.pop(0)
        
        # Check thresholds
        self._check_thresholds(tripwire_name, value)
    
    def _check_thresholds(self, tripwire_name: str, value: float):
        """Check if measurement exceeds safety thresholds"""
        
        tripwire = self.tripwires[tripwire_name]
        
        if not tripwire.enabled:
            return
        
        # Determine safety level
        safety_level = SafetyLevel.GREEN
        threshold_exceeded = None
        
        if value >= tripwire.red_threshold:
            safety_level = SafetyLevel.RED
            threshold_exceeded = tripwire.red_threshold
        elif value >= tripwire.orange_threshold:
            safety_level = SafetyLevel.ORANGE  
            threshold_exceeded = tripwire.orange_threshold
        elif value >= tripwire.yellow_threshold:
            safety_level = SafetyLevel.YELLOW
            threshold_exceeded = tripwire.yellow_threshold
        
        # Generate alert if threshold exceeded
        if safety_level != SafetyLevel.GREEN:
            self._generate_alert(tripwire, value, safety_level, threshold_exceeded)
    
    def _generate_alert(self, tripwire: SafetyTripwire, value: float, level: SafetyLevel, threshold: float):
        """Generate a safety alert"""
        
        auto_revert_triggered = False
        
        # Trigger auto-revert for RED level alerts
        if level == SafetyLevel.RED and tripwire.auto_revert_on_red:
            auto_revert_triggered = self._trigger_auto_revert(tripwire.name)
        
        # Create alert
        alert = SafetyAlert(
            tripwire_name=tripwire.name,
            level=level,
            current_value=value,
            threshold_exceeded=threshold,
            timestamp=time.time(),
            auto_revert_triggered=auto_revert_triggered,
            message=f"{tripwire.name} {level.value}: {value:.3f} exceeds {threshold:.3f}"
        )
        
        self.alerts.append(alert)
        
        # Update current safety level
        if level.value == 'red':
            self.current_safety_level = SafetyLevel.RED
        elif level.value == 'orange' and self.current_safety_level != SafetyLevel.RED:
            self.current_safety_level = SafetyLevel.ORANGE
        elif level.value == 'yellow' and self.current_safety_level == SafetyLevel.GREEN:
            self.current_safety_level = SafetyLevel.YELLOW
        
        # Log alert
        log_func = logger.error if level == SafetyLevel.RED else logger.warning
        revert_msg = " (AUTO-REVERT TRIGGERED)" if auto_revert_triggered else ""
        log_func(f"SAFETY ALERT [{level.value.upper()}]: {alert.message}{revert_msg}")
    
    def _trigger_auto_revert(self, tripwire_name: str) -> bool:
        """Trigger automatic system revert"""
        
        logger.error(f"TRIGGERING AUTO-REVERT for tripwire: {tripwire_name}")
        
        success_count = 0
        
        # Execute all revert callbacks
        for i, callback in enumerate(self.revert_callbacks):
            try:
                result = callback()
                if result:
                    success_count += 1
                    logger.info(f"Revert callback {i} executed successfully")
                else:
                    logger.error(f"Revert callback {i} failed")
            except Exception as e:
                logger.error(f"Revert callback {i} raised exception: {e}")
        
        revert_success = success_count == len(self.revert_callbacks)
        
        if revert_success:
            logger.info(f"AUTO-REVERT SUCCESSFUL: {success_count}/{len(self.revert_callbacks)} callbacks succeeded")
        else:
            logger.error(f"AUTO-REVERT FAILED: {success_count}/{len(self.revert_callbacks)} callbacks succeeded")
        
        return revert_success
    
    def get_safety_status(self) -> Dict[str, Any]:
        """Get current safety status summary"""
        
        # Recent alerts (last hour)
        recent_cutoff = time.time() - 3600
        recent_alerts = [a for a in self.alerts if a.timestamp >= recent_cutoff]
        
        return {
            'overall_safety_level': self.current_safety_level.value,
            'total_alerts': len(self.alerts),
            'recent_alerts_1h': len(recent_alerts),
            'auto_reverts_triggered': sum(1 for a in self.alerts if a.auto_revert_triggered),
        }


def create_default_revert_callback() -> Callable[[], bool]:
    """Create a default auto-revert callback for testing"""
    
    def default_revert() -> bool:
        logger.info("Executing default auto-revert procedure")
        logger.info("Default auto-revert completed successfully")
        return True
    
    return default_revert


def main():
    """Test the safety monitoring system"""
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    
    # Initialize safety monitor
    monitor = SafetyMonitor()
    
    # Add default revert callback
    monitor.add_revert_callback(create_default_revert_callback())
    
    # Simulate measurements
    print("Simulating safety measurements...")
    
    # Normal measurements (should not trigger alerts)
    for i in range(10):
        monitor.record_measurement('p95_latency', 500.0 + i * 10)  # 500-590ms
        monitor.record_measurement('calibration_drift', 0.015)  # Normal ECE
        time.sleep(0.01)
    
    # Warning level measurement
    print("Testing WARNING level...")
    monitor.record_measurement('p95_latency', 650.0)  # Warning level
    time.sleep(0.1)
    
    # Emergency level measurement (should trigger auto-revert)
    print("Testing EMERGENCY level (auto-revert)...")
    monitor.record_measurement('dominance_violations', 1.0)  # RED level - zero tolerance
    time.sleep(0.1)
    
    # Get safety status
    status = monitor.get_safety_status()
    print(f"\nFinal Safety Status: {status['overall_safety_level']}")
    print(f"Total Alerts: {status['total_alerts']}")
    print(f"Auto-reverts Triggered: {status['auto_reverts_triggered']}")


if __name__ == '__main__':
    main()