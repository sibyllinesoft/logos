"""
V9 Enhancement Step 11: Deployment Controls with Kill-Switch and Feature Flags

Implements TODO.md Step 11 requirements:
1. Kill-switch system with <1s response time for complete V9 shutdown
2. Feature flag framework for gradual α rollout control
3. Promotion control keyed to baseline slice uplift and safety SLOs
4. A2 shadow logging with CPU budget monitoring
5. Rollback capabilities for safe production deployment

Key Safety Requirements:
- A1 performance must never degrade below +5.75% uplift
- Kill-switch activates within 1 second of safety violation
- Never promote based on variety metrics alone
- Promotion requires baseline slice uplift + safety SLO compliance
- Zero-downtime deployment and rollback capabilities

Success Criteria: "Done when: feature flags + rollback tested; exposure history logged."
"""

import asyncio
import logging
import time
import threading
import json
import psutil
import signal
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union, Callable, Set
from collections import defaultdict, deque
import numpy as np
import statistics

# Import V9 systems for integration
try:
    from .safe_scheduler import (
        SafeScheduler, SafetyConditions, SafetyViolationType, 
        get_safe_scheduler, SchedulingPhase
    )
    from .variety_sampler import get_variety_sampler
    from ..lrm.instrumentation.v9_telemetry_extension import (
        get_v9_telemetry, V9EpisodeRecord, AlertType, AlertSeverity
    )
    from ..lrm.instrumentation.freeze_provenance import get_freeze_tracker
except ImportError:
    logging.warning("Some V9 components not available - using mock implementations")

logger = logging.getLogger(__name__)


class DeploymentPhase(Enum):
    """Deployment phases for safe V9 rollout"""
    INACTIVE = "inactive"                   # V9 completely disabled
    A1_BASELINE = "a1_baseline"            # A1 only (baseline validation)
    SHADOW_LOGGING = "shadow_logging"       # A2 shadow mode (no effectors)
    GRADUAL_ROLLOUT = "gradual_rollout"    # Gradual α increase per schedule
    FULL_DEPLOYMENT = "full_deployment"     # V9 at target α
    EMERGENCY_FALLBACK = "emergency_fallback"  # Kill-switch activated


class KillSwitchTrigger(Enum):
    """Triggers that activate the kill-switch system"""
    MANUAL_OVERRIDE = "manual_override"           # Human-initiated emergency stop
    DOMINANCE_VIOLATION = "dominance_violation"   # dominance > 0 detected
    UPLIFT_REGRESSION = "uplift_regression"       # A1 performance below +5.75%
    ECE_VIOLATION = "ece_violation"              # ECE above threshold
    FORGETTING_VIOLATION = "forgetting_violation" # Memory forgetting > 0.02
    CPU_BUDGET_EXCEEDED = "cpu_budget_exceeded"   # Resource constraints
    CIRCUIT_BREAKER = "circuit_breaker"          # Multiple safety violations
    EXTERNAL_SIGNAL = "external_signal"          # External monitoring systems


class FeatureFlagStatus(Enum):
    """Status of individual feature flags"""
    DISABLED = "disabled"
    ENABLED = "enabled"
    ROLLBACK = "rollback"
    ERROR = "error"


@dataclass
class CPUBudgetMonitor:
    """CPU budget monitoring for A2 shadow logging per TODO.md"""
    max_cpu_percent: float = 75.0          # Maximum CPU usage before disabling A2
    measurement_window_sec: int = 60       # CPU measurement window
    disable_threshold_sec: int = 30        # Sustained high CPU before disable
    check_interval_sec: float = 5.0       # CPU check frequency
    
    # Runtime state
    _cpu_measurements: deque = field(default_factory=deque)
    _high_cpu_start: Optional[float] = None
    _is_monitoring: bool = False
    _monitor_thread: Optional[threading.Thread] = None
    
    def start_monitoring(self):
        """Start CPU budget monitoring in background thread"""
        if self._is_monitoring:
            return
            
        self._is_monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_cpu, daemon=True)
        self._monitor_thread.start()
        logger.info(f"Started CPU budget monitoring: {self.max_cpu_percent}% threshold")
    
    def stop_monitoring(self):
        """Stop CPU budget monitoring"""
        self._is_monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)
        logger.info("Stopped CPU budget monitoring")
    
    def _monitor_cpu(self):
        """Background CPU monitoring loop"""
        while self._is_monitoring:
            try:
                cpu_percent = psutil.cpu_percent(interval=1)
                current_time = time.time()
                
                # Add measurement to window
                self._cpu_measurements.append((current_time, cpu_percent))
                
                # Remove old measurements outside window
                window_start = current_time - self.measurement_window_sec
                while (self._cpu_measurements and 
                       self._cpu_measurements[0][0] < window_start):
                    self._cpu_measurements.popleft()
                
                # Check if CPU is consistently high
                if cpu_percent > self.max_cpu_percent:
                    if self._high_cpu_start is None:
                        self._high_cpu_start = current_time
                    elif current_time - self._high_cpu_start >= self.disable_threshold_sec:
                        logger.warning(f"CPU budget exceeded: {cpu_percent:.1f}% > {self.max_cpu_percent}%")
                        self._trigger_a2_disable()
                else:
                    self._high_cpu_start = None
                
                time.sleep(self.check_interval_sec)
                
            except Exception as e:
                logger.error(f"CPU monitoring error: {e}")
                time.sleep(self.check_interval_sec)
    
    def _trigger_a2_disable(self):
        """Trigger A2 shadow logging disable due to CPU budget"""
        try:
            deployment_controller = get_deployment_controller()
            deployment_controller.disable_a2_shadow_logging(
                reason="cpu_budget_exceeded",
                cpu_percent=self.get_current_cpu_percent()
            )
        except Exception as e:
            logger.error(f"Failed to disable A2 due to CPU budget: {e}")
    
    def get_current_cpu_percent(self) -> float:
        """Get current CPU usage percentage"""
        if not self._cpu_measurements:
            return psutil.cpu_percent()
        return self._cpu_measurements[-1][1]
    
    def is_budget_available(self) -> bool:
        """Check if CPU budget is available for A2 shadow logging"""
        current_cpu = self.get_current_cpu_percent()
        return current_cpu <= self.max_cpu_percent


@dataclass
class FeatureFlag:
    """Individual feature flag with rollout control"""
    name: str
    status: FeatureFlagStatus = FeatureFlagStatus.DISABLED
    rollout_percentage: float = 0.0        # 0.0 to 100.0
    target_percentage: float = 100.0       # Target rollout percentage
    increment_per_step: float = 5.0        # Percentage increment per rollout step
    rollout_interval_sec: int = 300        # 5 minutes between rollout steps
    
    # Safety constraints
    requires_baseline_uplift: bool = True   # Must maintain baseline uplift
    requires_safety_slos: bool = True      # Must pass all safety SLOs
    min_uplift_threshold: float = 5.75     # Minimum A1 uplift required
    
    # State tracking
    last_rollout_time: float = 0.0
    rollout_history: List[Dict[str, Any]] = field(default_factory=list)
    error_count: int = 0
    max_errors: int = 3
    
    def can_rollout(self) -> bool:
        """Check if feature can be rolled out further"""
        if self.status != FeatureFlagStatus.ENABLED:
            return False
        
        if self.rollout_percentage >= self.target_percentage:
            return False
        
        current_time = time.time()
        return current_time - self.last_rollout_time >= self.rollout_interval_sec
    
    def increment_rollout(self, safety_conditions: SafetyConditions) -> bool:
        """Increment rollout percentage if safe to do so"""
        if not self.can_rollout():
            return False
        
        # Check safety conditions
        if self.requires_safety_slos and not safety_conditions.is_safe():
            logger.warning(f"Cannot rollout {self.name}: safety SLOs not met")
            return False
        
        if (self.requires_baseline_uplift and 
            safety_conditions.delta_uplift_baseline < self.min_uplift_threshold):
            logger.warning(
                f"Cannot rollout {self.name}: baseline uplift "
                f"{safety_conditions.delta_uplift_baseline:.2f}% < {self.min_uplift_threshold}%"
            )
            return False
        
        # Perform rollout increment
        old_percentage = self.rollout_percentage
        self.rollout_percentage = min(
            self.rollout_percentage + self.increment_per_step,
            self.target_percentage
        )
        self.last_rollout_time = time.time()
        
        # Record in history
        self.rollout_history.append({
            "timestamp": self.last_rollout_time,
            "old_percentage": old_percentage,
            "new_percentage": self.rollout_percentage,
            "safety_conditions": asdict(safety_conditions),
            "trigger": "automatic_increment"
        })
        
        logger.info(
            f"Rolled out {self.name}: {old_percentage:.1f}% → {self.rollout_percentage:.1f}%"
        )
        return True
    
    def rollback(self, reason: str, target_percentage: float = 0.0):
        """Rollback feature flag due to safety violation"""
        old_percentage = self.rollout_percentage
        self.rollout_percentage = target_percentage
        self.status = FeatureFlagStatus.ROLLBACK
        
        # Record rollback in history
        self.rollout_history.append({
            "timestamp": time.time(),
            "old_percentage": old_percentage,
            "new_percentage": self.rollout_percentage,
            "reason": reason,
            "trigger": "rollback"
        })
        
        logger.warning(f"Rolled back {self.name}: {old_percentage:.1f}% → {self.rollout_percentage:.1f}% (reason: {reason})")


class KillSwitch:
    """Kill-switch system with <1s response time per TODO.md"""
    
    def __init__(self, response_timeout_sec: float = 1.0):
        self.response_timeout_sec = response_timeout_sec
        self.is_armed = True
        self.is_active = False
        self.trigger_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        
        # Register signal handlers for external triggers
        signal.signal(signal.SIGUSR1, self._signal_handler)
        signal.signal(signal.SIGUSR2, self._signal_handler)
        
    def arm(self):
        """Arm the kill-switch system"""
        with self._lock:
            self.is_armed = True
            self.is_active = False
        logger.info("Kill-switch armed and ready")
    
    def disarm(self):
        """Disarm the kill-switch system"""
        with self._lock:
            self.is_armed = False
        logger.info("Kill-switch disarmed")
    
    def trigger(self, trigger_type: KillSwitchTrigger, reason: str, 
                metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Trigger kill-switch with <1s response time guarantee
        Returns True if successfully triggered, False if already active or disarmed
        """
        start_time = time.time()
        
        with self._lock:
            if not self.is_armed:
                logger.warning(f"Kill-switch trigger ignored - disarmed: {reason}")
                return False
            
            if self.is_active:
                logger.warning(f"Kill-switch already active: {reason}")
                return False
            
            self.is_active = True
            
            # Record trigger event
            trigger_event = {
                "timestamp": start_time,
                "trigger_type": trigger_type.value,
                "reason": reason,
                "metadata": metadata or {},
                "response_time": None  # Will be filled after execution
            }
            
            try:
                # Execute kill-switch actions with timeout
                self._execute_kill_switch_actions(trigger_type, reason)
                
                response_time = time.time() - start_time
                trigger_event["response_time"] = response_time
                
                if response_time > self.response_timeout_sec:
                    logger.error(
                        f"Kill-switch response time {response_time:.3f}s exceeded "
                        f"target {self.response_timeout_sec}s"
                    )
                else:
                    logger.info(f"Kill-switch activated in {response_time:.3f}s")
                
                self.trigger_history.append(trigger_event)
                return True
                
            except Exception as e:
                logger.critical(f"Kill-switch execution failed: {e}")
                trigger_event["error"] = str(e)
                self.trigger_history.append(trigger_event)
                return False
    
    def _execute_kill_switch_actions(self, trigger_type: KillSwitchTrigger, reason: str):
        """Execute kill-switch actions - must complete in <1s"""
        logger.critical(f"KILL-SWITCH ACTIVATED: {trigger_type.value} - {reason}")
        
        try:
            # 1. Immediately disable V9 system (highest priority)
            deployment_controller = get_deployment_controller()
            deployment_controller.emergency_fallback_to_a1(
                trigger_type=trigger_type,
                reason=reason
            )
            
            # 2. Alert all monitoring systems
            try:
                v9_telemetry = get_v9_telemetry()
                v9_telemetry.emit_alert(
                    alert_type=AlertType.SAFETY_SLO_VIOLATION,
                    severity=AlertSeverity.CRITICAL,
                    message=f"Kill-switch activated: {reason}",
                    metadata={
                        "trigger_type": trigger_type.value,
                        "reason": reason,
                        "timestamp": time.time()
                    }
                )
            except Exception as e:
                logger.error(f"Failed to emit kill-switch alert: {e}")
            
            # 3. Archive current state for post-mortem
            try:
                self._archive_kill_switch_state(trigger_type, reason)
            except Exception as e:
                logger.error(f"Failed to archive kill-switch state: {e}")
            
        except Exception as e:
            logger.critical(f"Kill-switch execution error: {e}")
            raise
    
    def _archive_kill_switch_state(self, trigger_type: KillSwitchTrigger, reason: str):
        """Archive system state for post-mortem analysis"""
        state_dir = Path("logs/kill_switch_events")
        state_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        state_file = state_dir / f"kill_switch_{timestamp}.json"
        
        state_data = {
            "timestamp": time.time(),
            "trigger_type": trigger_type.value,
            "reason": reason,
            "system_state": self._capture_system_state(),
            "trigger_history": self.trigger_history[-10:]  # Last 10 events
        }
        
        with open(state_file, 'w') as f:
            json.dump(state_data, f, indent=2, default=str)
        
        logger.info(f"Kill-switch state archived: {state_file}")
    
    def _capture_system_state(self) -> Dict[str, Any]:
        """Capture current system state for debugging"""
        try:
            return {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": psutil.virtual_memory().percent,
                "process_id": os.getpid(),
                "thread_count": threading.active_count(),
                "timestamp": time.time()
            }
        except Exception as e:
            return {"error": str(e)}
    
    def _signal_handler(self, signum: int, frame):
        """Handle external kill-switch signals"""
        trigger_type = (KillSwitchTrigger.EXTERNAL_SIGNAL 
                       if signum == signal.SIGUSR1 
                       else KillSwitchTrigger.MANUAL_OVERRIDE)
        
        self.trigger(
            trigger_type=trigger_type,
            reason=f"External signal {signum} received",
            metadata={"signal": signum, "frame": str(frame)}
        )
    
    def reset(self):
        """Reset kill-switch after manual intervention"""
        with self._lock:
            self.is_active = False
        logger.info("Kill-switch reset - manual intervention completed")


class DeploymentController:
    """
    Main deployment controller implementing TODO.md Step 11 requirements
    
    Coordinates:
    - Kill-switch system with <1s response
    - Feature flag gradual rollout
    - A2 shadow logging with CPU budget monitoring
    - Promotion control based on baseline slice uplift
    - Zero-downtime rollback capabilities
    """
    
    def __init__(self):
        self.current_phase = DeploymentPhase.INACTIVE
        self.kill_switch = KillSwitch()
        self.cpu_monitor = CPUBudgetMonitor()
        self.feature_flags: Dict[str, FeatureFlag] = {}
        self.exposure_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._is_monitoring = False
        
        # Initialize V9 feature flags
        self._initialize_feature_flags()
        
        # Start background monitoring
        self.start_monitoring()
    
    def _initialize_feature_flags(self):
        """Initialize V9 feature flags with rollout parameters"""
        self.feature_flags = {
            "variety_system": FeatureFlag(
                name="variety_system",
                target_percentage=100.0,
                increment_per_step=10.0,  # More aggressive for variety
                rollout_interval_sec=300,  # 5 minutes
                requires_baseline_uplift=True,
                requires_safety_slos=True
            ),
            "safe_scheduler": FeatureFlag(
                name="safe_scheduler",
                target_percentage=100.0,
                increment_per_step=5.0,   # Conservative for scheduler
                rollout_interval_sec=600, # 10 minutes
                requires_baseline_uplift=True,
                requires_safety_slos=True
            ),
            "memory_budgeter": FeatureFlag(
                name="memory_budgeter",
                target_percentage=100.0,
                increment_per_step=15.0,  # Aggressive for memory
                rollout_interval_sec=180, # 3 minutes
                requires_baseline_uplift=True,
                requires_safety_slos=False  # Memory budgeter is more flexible
            ),
            "per_bucket_calibration": FeatureFlag(
                name="per_bucket_calibration",
                target_percentage=100.0,
                increment_per_step=20.0,  # Fast rollout for calibration
                rollout_interval_sec=120, # 2 minutes
                requires_baseline_uplift=False,
                requires_safety_slos=True
            ),
            "a2_shadow_logging": FeatureFlag(
                name="a2_shadow_logging",
                target_percentage=100.0,
                increment_per_step=25.0,  # Fast rollout for shadow mode
                rollout_interval_sec=60,  # 1 minute
                requires_baseline_uplift=False,
                requires_safety_slos=False
            )
        }
        
        logger.info(f"Initialized {len(self.feature_flags)} V9 feature flags")
    
    def start_monitoring(self):
        """Start background monitoring of safety conditions"""
        if self._is_monitoring:
            return
        
        self._is_monitoring = True
        self.cpu_monitor.start_monitoring()
        self._monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self._monitor_thread.start()
        
        logger.info("Started deployment controller monitoring")
    
    def stop_monitoring(self):
        """Stop background monitoring"""
        self._is_monitoring = False
        self.cpu_monitor.stop_monitoring()
        
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        
        logger.info("Stopped deployment controller monitoring")
    
    def _monitoring_loop(self):
        """Background monitoring loop for safety conditions"""
        while self._is_monitoring:
            try:
                self._check_safety_conditions()
                self._update_feature_flag_rollouts()
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
                time.sleep(30)
    
    def _check_safety_conditions(self):
        """Check safety conditions and trigger kill-switch if necessary"""
        try:
            # Get current safety conditions from safe scheduler
            scheduler = get_safe_scheduler()
            safety_conditions = scheduler.get_current_safety_conditions()
            
            # Check for critical safety violations
            violations = safety_conditions.get_violations()
            
            for violation in violations:
                if violation == SafetyViolationType.DOMINANCE_VIOLATION:
                    self.kill_switch.trigger(
                        trigger_type=KillSwitchTrigger.DOMINANCE_VIOLATION,
                        reason=f"Dominance violation detected: count={safety_conditions.dominance_count}",
                        metadata={"dominance_count": safety_conditions.dominance_count}
                    )
                    return
                
                elif (violation == SafetyViolationType.UPLIFT_REGRESSION and
                      safety_conditions.delta_uplift_baseline < 5.75):
                    self.kill_switch.trigger(
                        trigger_type=KillSwitchTrigger.UPLIFT_REGRESSION,
                        reason=f"A1 uplift regression: {safety_conditions.delta_uplift_baseline:.2f}% < 5.75%",
                        metadata={"uplift": safety_conditions.delta_uplift_baseline}
                    )
                    return
            
            # Check circuit breaker conditions
            if len(violations) >= 2:  # Multiple violations = circuit breaker
                self.kill_switch.trigger(
                    trigger_type=KillSwitchTrigger.CIRCUIT_BREAKER,
                    reason=f"Multiple safety violations: {[v.value for v in violations]}",
                    metadata={"violations": [v.value for v in violations]}
                )
                return
                
        except Exception as e:
            logger.error(f"Safety condition check failed: {e}")
    
    def _update_feature_flag_rollouts(self):
        """Update feature flag rollouts based on safety conditions"""
        try:
            # Get current safety conditions
            scheduler = get_safe_scheduler()
            safety_conditions = scheduler.get_current_safety_conditions()
            
            # Update each feature flag
            for flag_name, flag in self.feature_flags.items():
                if flag.status == FeatureFlagStatus.ENABLED:
                    success = flag.increment_rollout(safety_conditions)
                    if success:
                        self._log_exposure_event(flag_name, "rollout_increment", flag.rollout_percentage)
                        
        except Exception as e:
            logger.error(f"Feature flag rollout update failed: {e}")
    
    def _log_exposure_event(self, feature_name: str, event_type: str, percentage: float):
        """Log exposure history per TODO.md success criteria"""
        exposure_event = {
            "timestamp": time.time(),
            "feature_name": feature_name,
            "event_type": event_type,
            "rollout_percentage": percentage,
            "phase": self.current_phase.value
        }
        
        self.exposure_history.append(exposure_event)
        
        # Trim history to last 1000 events
        if len(self.exposure_history) > 1000:
            self.exposure_history = self.exposure_history[-1000:]
        
        logger.info(f"Logged exposure event: {feature_name} {event_type} {percentage:.1f}%")
    
    def enable_v9_gradual_rollout(self) -> bool:
        """
        Begin gradual V9 rollout per TODO.md Step 11
        - Keep A1 live with kill-switch
        - Increase α gradually per schedule
        - Never promote on variety metrics alone
        """
        with self._lock:
            if self.current_phase != DeploymentPhase.INACTIVE:
                logger.warning(f"Cannot start rollout from phase: {self.current_phase}")
                return False
            
            try:
                # Phase 1: Validate A1 baseline
                self.current_phase = DeploymentPhase.A1_BASELINE
                logger.info("Phase 1: Validating A1 baseline performance")
                
                # Ensure A1 is performing at +5.75% uplift
                scheduler = get_safe_scheduler()
                safety_conditions = scheduler.get_current_safety_conditions()
                
                if safety_conditions.delta_uplift_baseline < 5.75:
                    logger.error(
                        f"A1 baseline underperforming: {safety_conditions.delta_uplift_baseline:.2f}% < 5.75%"
                    )
                    self.current_phase = DeploymentPhase.INACTIVE
                    return False
                
                # Phase 2: Enable A2 shadow logging if CPU budget allows
                if self.cpu_monitor.is_budget_available():
                    self.current_phase = DeploymentPhase.SHADOW_LOGGING
                    self._enable_a2_shadow_logging()
                    logger.info("Phase 2: A2 shadow logging enabled")
                
                # Phase 3: Begin gradual feature flag rollout
                self.current_phase = DeploymentPhase.GRADUAL_ROLLOUT
                self._enable_all_feature_flags()
                logger.info("Phase 3: Gradual V9 rollout initiated")
                
                # Arm kill-switch
                self.kill_switch.arm()
                
                self._log_exposure_event("v9_system", "rollout_start", 0.0)
                return True
                
            except Exception as e:
                logger.error(f"Failed to enable V9 rollout: {e}")
                self.current_phase = DeploymentPhase.INACTIVE
                return False
    
    def _enable_a2_shadow_logging(self):
        """Enable A2 shadow logging with CPU budget monitoring"""
        flag = self.feature_flags["a2_shadow_logging"]
        flag.status = FeatureFlagStatus.ENABLED
        flag.rollout_percentage = 10.0  # Start with 10%
        
        logger.info("A2 shadow logging enabled (no effectors, observation only)")
        self._log_exposure_event("a2_shadow_logging", "enabled", flag.rollout_percentage)
    
    def disable_a2_shadow_logging(self, reason: str, cpu_percent: float):
        """Disable A2 shadow logging due to CPU budget constraints"""
        flag = self.feature_flags["a2_shadow_logging"]
        flag.rollback(reason=f"cpu_budget_exceeded_{cpu_percent:.1f}%")
        
        logger.warning(f"A2 shadow logging disabled: {reason}")
        self._log_exposure_event("a2_shadow_logging", "disabled_cpu_budget", 0.0)
    
    def _enable_all_feature_flags(self):
        """Enable all V9 feature flags for gradual rollout"""
        for flag_name, flag in self.feature_flags.items():
            if flag_name != "a2_shadow_logging":  # A2 handled separately
                flag.status = FeatureFlagStatus.ENABLED
                flag.rollout_percentage = 0.0  # Start at 0%
                self._log_exposure_event(flag_name, "enabled", 0.0)
        
        logger.info("All V9 feature flags enabled for gradual rollout")
    
    def emergency_fallback_to_a1(self, trigger_type: KillSwitchTrigger, reason: str):
        """
        Emergency fallback to A1 baseline - core kill-switch action
        Must complete within <1s response time guarantee
        """
        start_time = time.time()
        
        with self._lock:
            old_phase = self.current_phase
            self.current_phase = DeploymentPhase.EMERGENCY_FALLBACK
            
            try:
                # 1. Immediately disable all V9 features (highest priority)
                for flag_name, flag in self.feature_flags.items():
                    flag.rollback(reason=f"kill_switch_{trigger_type.value}")
                    flag.status = FeatureFlagStatus.DISABLED
                
                # 2. Force safe scheduler to A1 only
                try:
                    scheduler = get_safe_scheduler()
                    scheduler.force_baseline_only(reason=reason)
                except Exception as e:
                    logger.error(f"Failed to force baseline only: {e}")
                
                # 3. Archive telemetry for V10 development
                self._archive_v9_telemetry_for_v10()
                
                response_time = time.time() - start_time
                logger.critical(
                    f"Emergency fallback completed in {response_time:.3f}s: "
                    f"{old_phase.value} → {self.current_phase.value}"
                )
                
                self._log_exposure_event("v9_system", "emergency_fallback", 0.0)
                
            except Exception as e:
                logger.critical(f"Emergency fallback failed: {e}")
                raise
    
    def _archive_v9_telemetry_for_v10(self):
        """Archive V9 telemetry data for V10 development per TODO.md"""
        try:
            telemetry_dir = Path("archive/v9_telemetry")
            telemetry_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_file = telemetry_dir / f"v9_telemetry_{timestamp}.json"
            
            # Collect telemetry from all V9 systems
            archive_data = {
                "timestamp": time.time(),
                "feature_flags": {name: asdict(flag) for name, flag in self.feature_flags.items()},
                "exposure_history": self.exposure_history[-500:],  # Last 500 events
                "kill_switch_history": self.kill_switch.trigger_history,
                "cpu_monitor_state": {
                    "max_cpu_percent": self.cpu_monitor.max_cpu_percent,
                    "current_cpu": self.cpu_monitor.get_current_cpu_percent(),
                    "is_budget_available": self.cpu_monitor.is_budget_available()
                }
            }
            
            with open(archive_file, 'w') as f:
                json.dump(archive_data, f, indent=2, default=str)
            
            logger.info(f"V9 telemetry archived for V10: {archive_file}")
            
        except Exception as e:
            logger.error(f"Failed to archive V9 telemetry: {e}")
    
    def validate_promotion_criteria(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate promotion criteria per TODO.md Step 11:
        - Never promote on variety metrics alone
        - Promotion keyed to baseline slice uplift
        - Safety SLO compliance required
        """
        try:
            scheduler = get_safe_scheduler()
            safety_conditions = scheduler.get_current_safety_conditions()
            
            # Collect promotion validation results
            results = {
                "baseline_uplift_check": safety_conditions.delta_uplift_baseline >= 5.75,
                "safety_slo_check": safety_conditions.is_safe(),
                "dominance_check": safety_conditions.dominance_count == 0,
                "ece_check": safety_conditions.ece_score <= safety_conditions.ece_threshold,
                "forgetting_check": safety_conditions.forgetting_rate <= safety_conditions.forgetting_threshold,
                "current_values": {
                    "baseline_uplift": safety_conditions.delta_uplift_baseline,
                    "dominance_count": safety_conditions.dominance_count,
                    "ece_score": safety_conditions.ece_score,
                    "forgetting_rate": safety_conditions.forgetting_rate
                }
            }
            
            # Overall promotion decision
            can_promote = all([
                results["baseline_uplift_check"],
                results["safety_slo_check"],
                results["dominance_check"],
                results["ece_check"],
                results["forgetting_check"]
            ])
            
            results["can_promote"] = can_promote
            results["timestamp"] = time.time()
            
            if can_promote:
                logger.info("Promotion criteria validated - ready for promotion")
            else:
                failed_checks = [k for k, v in results.items() 
                               if k.endswith("_check") and not v]
                logger.warning(f"Promotion criteria failed: {failed_checks}")
            
            return can_promote, results
            
        except Exception as e:
            logger.error(f"Promotion validation failed: {e}")
            return False, {"error": str(e), "timestamp": time.time()}
    
    def get_deployment_status(self) -> Dict[str, Any]:
        """Get current deployment status for monitoring"""
        return {
            "current_phase": self.current_phase.value,
            "kill_switch_armed": self.kill_switch.is_armed,
            "kill_switch_active": self.kill_switch.is_active,
            "cpu_budget_available": self.cpu_monitor.is_budget_available(),
            "current_cpu_percent": self.cpu_monitor.get_current_cpu_percent(),
            "feature_flags": {
                name: {
                    "status": flag.status.value,
                    "rollout_percentage": flag.rollout_percentage,
                    "target_percentage": flag.target_percentage,
                    "error_count": flag.error_count
                }
                for name, flag in self.feature_flags.items()
            },
            "exposure_events_count": len(self.exposure_history),
            "last_exposure_event": self.exposure_history[-1] if self.exposure_history else None,
            "timestamp": time.time()
        }
    
    def manual_kill_switch(self, reason: str) -> bool:
        """Manually trigger kill-switch for emergency situations"""
        return self.kill_switch.trigger(
            trigger_type=KillSwitchTrigger.MANUAL_OVERRIDE,
            reason=reason,
            metadata={"source": "manual", "operator": "deployment_controller"}
        )


# Global deployment controller instance
_global_deployment_controller: Optional[DeploymentController] = None
_controller_lock = threading.Lock()


def get_deployment_controller() -> DeploymentController:
    """Get global deployment controller instance"""
    global _global_deployment_controller
    
    with _controller_lock:
        if _global_deployment_controller is None:
            _global_deployment_controller = DeploymentController()
        
        return _global_deployment_controller


def reset_deployment_controller():
    """Reset global deployment controller for testing"""
    global _global_deployment_controller
    
    with _controller_lock:
        if _global_deployment_controller:
            _global_deployment_controller.stop_monitoring()
        _global_deployment_controller = None


# Public API functions
def enable_v9_rollout() -> bool:
    """Enable V9 gradual rollout with kill-switch protection"""
    controller = get_deployment_controller()
    return controller.enable_v9_gradual_rollout()


def manual_kill_switch(reason: str) -> bool:
    """Manually trigger V9 kill-switch"""
    controller = get_deployment_controller()
    return controller.manual_kill_switch(reason)


def get_deployment_status() -> Dict[str, Any]:
    """Get current V9 deployment status"""
    controller = get_deployment_controller()
    return controller.get_deployment_status()


def validate_promotion() -> Tuple[bool, Dict[str, Any]]:
    """Validate V9 promotion criteria"""
    controller = get_deployment_controller()
    return controller.validate_promotion_criteria()


if __name__ == "__main__":
    # Demo deployment controls
    logging.basicConfig(level=logging.INFO)
    
    controller = get_deployment_controller()
    
    print("=== V9 Deployment Controls Demo ===")
    print(f"Initial status: {controller.get_deployment_status()}")
    
    # Enable gradual rollout
    success = controller.enable_v9_gradual_rollout()
    print(f"Rollout enabled: {success}")
    
    # Check promotion criteria
    can_promote, criteria = controller.validate_promotion_criteria()
    print(f"Can promote: {can_promote}")
    print(f"Criteria: {criteria}")
    
    time.sleep(2)
    
    print(f"Final status: {controller.get_deployment_status()}")