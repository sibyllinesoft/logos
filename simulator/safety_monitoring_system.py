#!/usr/bin/env python3
"""
Safety Monitoring and Auto-Revert System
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

class TripwireType(Enum):
    """Types of safety tripwires"""
    DOMINANCE = "dominance_violations"
    LATENCY = "p95_latency_ms"
    CALIBRATION = "ece_drift"
    MEMORY_PRESSURE = "crm_gc_pressure"
    VOI_EXPANSION = "voi_forced_expand"
    DATA_FRESHNESS = "data_freshness_slo"
    STRUGGLE_MASS = "struggle_mass_increase"
    ERROR_RATE = "error_rate_spike"

@dataclass
class SafetyTripwire:
    """Configuration for a safety tripwire"""
    name: str
    type: TripwireType
    yellow_threshold: float
    orange_threshold: float
    red_threshold: float
    window_size: int = 100  # Number of measurements to consider
    auto_revert_on_red: bool = True
    enabled: bool = True

@dataclass
class SafetyMeasurement:
    """A single safety measurement"""
    tripwire_name: str
    value: float
    timestamp: float
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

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
    Implements sliding window analysis and trend detection.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize safety monitoring system"""
        
        self.tripwires: Dict[str, SafetyTripwire] = {}
        self.measurements: Dict[str, List[SafetyMeasurement]] = {}
        self.alerts: List[SafetyAlert] = []
        self.current_safety_level = SafetyLevel.GREEN
        
        # Monitoring thread control
        self.monitoring_active = False
        self.monitoring_thread: Optional[Thread] = None
        self.stop_event = Event()
        self.measurement_queue = queue.Queue()
        
        # Auto-revert callbacks
        self.revert_callbacks: List[Callable[[], bool]] = []
        
        # Load configuration
        if config_path:
            self.load_config(config_path)
        else:
            self.setup_default_tripwires()
        
        logger.info("Safety monitoring system initialized")
    
    def setup_default_tripwires(self):
        """Setup default safety tripwires"""
        
        default_tripwires = [
            SafetyTripwire(
                name="dominance_violations",
                type=TripwireType.DOMINANCE,
                yellow_threshold=0.0,
                orange_threshold=0.0,
                red_threshold=0.0,  # Zero tolerance
                window_size=10,
                auto_revert_on_red=True
            ),
            SafetyTripwire(
                name="p95_latency",
                type=TripwireType.LATENCY,
                yellow_threshold=600.0,  # 600ms warning
                orange_threshold=750.0,  # 750ms critical
                red_threshold=1000.0,    # 1000ms emergency
                window_size=50
            ),
            SafetyTripwire(
                name="calibration_drift",
                type=TripwireType.CALIBRATION,
                yellow_threshold=0.020,  # 2% warning
                orange_threshold=0.025,  # 2.5% critical
                red_threshold=0.035,     # 3.5% emergency
                window_size=100
            ),
            SafetyTripwire(
                name="memory_pressure",
                type=TripwireType.MEMORY_PRESSURE,
                yellow_threshold=0.70,   # 70% warning
                orange_threshold=0.85,   # 85% critical  
                red_threshold=0.95,      # 95% emergency
                window_size=20
            ),
            SafetyTripwire(
                name="data_freshness",
                type=TripwireType.DATA_FRESHNESS,
                yellow_threshold=8.0,    # 8 min warning
                orange_threshold=10.0,   # 10 min critical
                red_threshold=15.0,      # 15 min emergency
                window_size=5
            ),
            SafetyTripwire(
                name="error_rate",
                type=TripwireType.ERROR_RATE,
                yellow_threshold=0.02,   # 2% warning
                orange_threshold=0.05,   # 5% critical
                red_threshold=0.10,      # 10% emergency
                window_size=100
            )
        ]
        
        for tripwire in default_tripwires:
            self.add_tripwire(tripwire)
    
    def load_config(self, config_path: str):
        """Load tripwire configuration from YAML file"""
        
        import yaml
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Extract safety monitoring config
            safety_config = config.get('safety_monitoring', {})
            tripwire_configs = safety_config.get('tripwires', [])
            
            for tripwire_config in tripwire_configs:
                # Convert config to SafetyTripwire
                tripwire = SafetyTripwire(
                    name=tripwire_config['name'],
                    type=TripwireType(tripwire_config.get('type', 'error_rate')),
                    yellow_threshold=tripwire_config.get('yellow_threshold', 0.0),
                    orange_threshold=tripwire_config.get('orange_threshold', 0.0), 
                    red_threshold=tripwire_config.get('red_threshold', 0.0),
                    window_size=tripwire_config.get('window_size', 100),
                    auto_revert_on_red=tripwire_config.get('auto_revert_on_red', True),
                    enabled=tripwire_config.get('enabled', True)
                )
                self.add_tripwire(tripwire)
                
            logger.info(f"Loaded {len(self.tripwires)} safety tripwires from config")
            
        except Exception as e:
            logger.error(f"Failed to load safety config: {e}")
            self.setup_default_tripwires()
    
    def add_tripwire(self, tripwire: SafetyTripwire):
        """Add a safety tripwire"""
        
        self.tripwires[tripwire.name] = tripwire
        self.measurements[tripwire.name] = []
        
        logger.info(f"Added safety tripwire: {tripwire.name} "
                   f"(Y:{tripwire.yellow_threshold}, O:{tripwire.orange_threshold}, R:{tripwire.red_threshold})")
    
    def add_revert_callback(self, callback: Callable[[], bool]):
        """Add a callback function for auto-revert"""
        self.revert_callbacks.append(callback)
    
    def record_measurement(self, tripwire_name: str, value: float, metadata: Dict[str, Any] = None):
        """Record a safety measurement"""
        
        if tripwire_name not in self.tripwires:
            logger.warning(f"Unknown tripwire: {tripwire_name}")
            return
        
        measurement = SafetyMeasurement(
            tripwire_name=tripwire_name,
            value=value,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        
        # Add to queue for async processing
        self.measurement_queue.put(measurement)
        
        # Also add directly for immediate availability
        measurements = self.measurements[tripwire_name]
        measurements.append(measurement)
        
        # Maintain window size
        tripwire = self.tripwires[tripwire_name]
        if len(measurements) > tripwire.window_size:
            measurements.pop(0)
    
    def start_monitoring(self):
        """Start continuous safety monitoring"""
        
        if self.monitoring_active:
            logger.warning("Safety monitoring already active")
            return
        
        self.monitoring_active = True
        self.stop_event.clear()
        self.monitoring_thread = Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        logger.info("Safety monitoring started")
    
    def stop_monitoring(self):
        """Stop continuous safety monitoring"""
        
        if not self.monitoring_active:
            return
        
        self.monitoring_active = False
        self.stop_event.set()
        
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5.0)
        
        logger.info("Safety monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop (runs in separate thread)"""
        
        logger.info("Safety monitoring loop started")
        
        while self.monitoring_active and not self.stop_event.is_set():
            try:
                # Process queued measurements
                while not self.measurement_queue.empty():
                    try:
                        measurement = self.measurement_queue.get_nowait()
                        self._process_measurement(measurement)
                    except queue.Empty:
                        break
                
                # Sleep briefly before next iteration
                time.sleep(1.0)
                
            except Exception as e:
                logger.error(f"Error in safety monitoring loop: {e}")
        
        logger.info("Safety monitoring loop stopped")
    
    def _process_measurement(self, measurement: SafetyMeasurement):
        """Process a single measurement for threshold violations"""
        
        tripwire_name = measurement.tripwire_name
        tripwire = self.tripwires[tripwire_name]
        
        if not tripwire.enabled:
            return
        
        value = measurement.value
        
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
            self._generate_alert(tripwire, measurement, safety_level, threshold_exceeded)
        
        # Update overall safety level
        self._update_overall_safety_level()
    
    def _generate_alert(self, tripwire: SafetyTripwire, measurement: SafetyMeasurement, 
                       level: SafetyLevel, threshold: float):\n        \"\"\"Generate a safety alert\"\"\"\n        \n        auto_revert_triggered = False\n        \n        # Trigger auto-revert for RED level alerts\n        if level == SafetyLevel.RED and tripwire.auto_revert_on_red:\n            auto_revert_triggered = self._trigger_auto_revert(tripwire.name)\n        \n        # Create alert\n        alert = SafetyAlert(\n            tripwire_name=tripwire.name,\n            level=level,\n            current_value=measurement.value,\n            threshold_exceeded=threshold,\n            timestamp=measurement.timestamp,\n            auto_revert_triggered=auto_revert_triggered,\n            message=f\"{tripwire.name} {level.value}: {measurement.value:.3f} exceeds {threshold:.3f}\"\n        )\n        \n        self.alerts.append(alert)\n        \n        # Log alert\n        log_func = logger.error if level == SafetyLevel.RED else logger.warning\n        revert_msg = \" (AUTO-REVERT TRIGGERED)\" if auto_revert_triggered else \"\"\n        log_func(f\"SAFETY ALERT [{level.value.upper()}]: {alert.message}{revert_msg}\")\n    \n    def _trigger_auto_revert(self, tripwire_name: str) -> bool:\n        \"\"\"Trigger automatic system revert\"\"\"\n        \n        logger.error(f\"TRIGGERING AUTO-REVERT for tripwire: {tripwire_name}\")\n        \n        success_count = 0\n        \n        # Execute all revert callbacks\n        for i, callback in enumerate(self.revert_callbacks):\n            try:\n                result = callback()\n                if result:\n                    success_count += 1\n                    logger.info(f\"Revert callback {i} executed successfully\")\n                else:\n                    logger.error(f\"Revert callback {i} failed\")\n            except Exception as e:\n                logger.error(f\"Revert callback {i} raised exception: {e}\")\n        \n        revert_success = success_count == len(self.revert_callbacks)\n        \n        if revert_success:\n            logger.info(f\"AUTO-REVERT SUCCESSFUL: {success_count}/{len(self.revert_callbacks)} callbacks succeeded\")\n        else:\n            logger.error(f\"AUTO-REVERT FAILED: {success_count}/{len(self.revert_callbacks)} callbacks succeeded\")\n        \n        return revert_success\n    \n    def _update_overall_safety_level(self):\n        \"\"\"Update overall system safety level\"\"\"\n        \n        # Find highest alert level in recent alerts (last 5 minutes)\n        recent_cutoff = time.time() - 300  # 5 minutes\n        recent_alerts = [a for a in self.alerts if a.timestamp >= recent_cutoff]\n        \n        if not recent_alerts:\n            new_level = SafetyLevel.GREEN\n        else:\n            # Find highest severity level\n            level_priorities = {\n                SafetyLevel.GREEN: 0,\n                SafetyLevel.YELLOW: 1, \n                SafetyLevel.ORANGE: 2,\n                SafetyLevel.RED: 3\n            }\n            \n            max_priority = max(level_priorities[alert.level] for alert in recent_alerts)\n            new_level = next(level for level, priority in level_priorities.items() \n                           if priority == max_priority)\n        \n        if new_level != self.current_safety_level:\n            logger.info(f\"Overall safety level changed: {self.current_safety_level.value} → {new_level.value}\")\n            self.current_safety_level = new_level\n    \n    def get_safety_status(self) -> Dict[str, Any]:\n        \"\"\"Get current safety status summary\"\"\"\n        \n        # Recent alerts (last hour)\n        recent_cutoff = time.time() - 3600\n        recent_alerts = [a for a in self.alerts if a.timestamp >= recent_cutoff]\n        \n        # Tripwire status\n        tripwire_status = {}\n        for name, tripwire in self.tripwires.items():\n            measurements = self.measurements[name]\n            recent_measurements = [m for m in measurements if m.timestamp >= recent_cutoff]\n            \n            if recent_measurements:\n                latest_value = recent_measurements[-1].value\n                avg_value = sum(m.value for m in recent_measurements) / len(recent_measurements)\n            else:\n                latest_value = None\n                avg_value = None\n            \n            tripwire_status[name] = {\n                'enabled': tripwire.enabled,\n                'latest_value': latest_value,\n                'avg_value_1h': avg_value,\n                'measurement_count_1h': len(recent_measurements),\n                'thresholds': {\n                    'yellow': tripwire.yellow_threshold,\n                    'orange': tripwire.orange_threshold,\n                    'red': tripwire.red_threshold\n                }\n            }\n        \n        return {\n            'overall_safety_level': self.current_safety_level.value,\n            'monitoring_active': self.monitoring_active,\n            'total_alerts': len(self.alerts),\n            'recent_alerts_1h': len(recent_alerts),\n            'auto_reverts_triggered': sum(1 for a in self.alerts if a.auto_revert_triggered),\n            'tripwire_status': tripwire_status,\n            'recent_alerts': [asdict(alert) for alert in recent_alerts[-10:]]  # Last 10 alerts\n        }\n    \n    def export_safety_report(self, output_path: str):\n        \"\"\"Export comprehensive safety report\"\"\"\n        \n        report = {\n            'report_timestamp': datetime.now(timezone.utc).isoformat(),\n            'safety_status': self.get_safety_status(),\n            'all_alerts': [asdict(alert) for alert in self.alerts],\n            'tripwire_configurations': {name: asdict(tripwire) for name, tripwire in self.tripwires.items()}\n        }\n        \n        output_path = Path(output_path)\n        output_path.parent.mkdir(parents=True, exist_ok=True)\n        \n        with open(output_path, 'w') as f:\n            json.dump(report, f, indent=2, sort_keys=True)\n        \n        logger.info(f\"Safety report exported to {output_path}\")\n\n\ndef create_default_revert_callback() -> Callable[[], bool]:\n    \"\"\"Create a default auto-revert callback for testing\"\"\"\n    \n    def default_revert() -> bool:\n        logger.info(\"Executing default auto-revert procedure\")\n        \n        # In production, this would:\n        # 1. Stop accepting new traffic\n        # 2. Drain existing requests  \n        # 3. Revert to last known good configuration\n        # 4. Clear caches\n        # 5. Validate system health\n        \n        logger.info(\"Default auto-revert completed successfully\")\n        return True\n    \n    return default_revert\n\n\ndef main():\n    \"\"\"Test the safety monitoring system\"\"\"\n    \n    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')\n    \n    # Initialize safety monitor\n    monitor = SafetyMonitor()\n    \n    # Add default revert callback\n    monitor.add_revert_callback(create_default_revert_callback())\n    \n    # Start monitoring\n    monitor.start_monitoring()\n    \n    try:\n        # Simulate measurements\n        print(\"Simulating safety measurements...\")\n        \n        # Normal measurements (should not trigger alerts)\n        for i in range(10):\n            monitor.record_measurement('p95_latency', 500.0 + i * 10)  # 500-590ms\n            monitor.record_measurement('calibration_drift', 0.015)  # Normal ECE\n            time.sleep(0.1)\n        \n        # Warning level measurement\n        print(\"\\nTesting WARNING level...\")\n        monitor.record_measurement('p95_latency', 650.0)  # Warning level\n        time.sleep(0.5)\n        \n        # Critical level measurement\n        print(\"Testing CRITICAL level...\")\n        monitor.record_measurement('calibration_drift', 0.030)  # Critical level\n        time.sleep(0.5)\n        \n        # Emergency level measurement (should trigger auto-revert)\n        print(\"Testing EMERGENCY level (auto-revert)...\")\n        monitor.record_measurement('dominance_violations', 1.0)  # RED level - zero tolerance\n        time.sleep(1.0)\n        \n        # Get safety status\n        status = monitor.get_safety_status()\n        print(f\"\\nFinal Safety Status: {status['overall_safety_level']}\")\n        print(f\"Total Alerts: {status['total_alerts']}\")\n        print(f\"Auto-reverts Triggered: {status['auto_reverts_triggered']}\")\n        \n        # Export report\n        monitor.export_safety_report('artifacts/safety_report.json')\n        \n    finally:\n        monitor.stop_monitoring()\n\n\nif __name__ == '__main__':\n    main()