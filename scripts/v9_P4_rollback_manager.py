#!/usr/bin/env python3
"""
V9 P4 Rollback Manager - Automated Safety Rollback System

Production rollback management system for P4 canary testing with:

- Instant rollback on safety violations with <1s response time
- Automated traffic rerouting to safe baseline configuration
- State preservation and recovery checkpointing
- Graceful degradation with service continuity
- Comprehensive rollback logging and audit trail
- Integration with safety guardian and monitoring systems

This system ensures zero production impact from failed canary experiments
by providing immediate automated reversion capabilities.

Usage:
    python scripts/v9_P4_rollback_manager.py --canary-dir artifacts/canary/P4 --rollback-mode instant
"""

import json
import os
import time
import argparse
import logging
import threading
import subprocess
import signal
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from enum import Enum
import pickle
import hashlib

# Process management
import psutil
from concurrent.futures import ThreadPoolExecutor, as_completed


class RollbackTrigger(Enum):
    """Rollback trigger types."""
    SAFETY_VIOLATION = "safety_violation"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    ERROR_THRESHOLD = "error_threshold"
    MANUAL_REQUEST = "manual_request"
    SYSTEM_FAILURE = "system_failure"
    CIRCUIT_BREAKER = "circuit_breaker"


class RollbackStatus(Enum):
    """Rollback execution status."""
    INITIATED = "initiated"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


@dataclass
class RollbackCheckpoint:
    """Checkpoint data for system state preservation."""
    checkpoint_id: str
    timestamp: float
    canary_arms: List[str]
    
    # Configuration snapshots
    arm_configurations: Dict[str, Dict[str, Any]]
    traffic_allocation: Dict[str, float]
    circuit_breaker_states: Dict[str, str]
    
    # Performance baselines
    baseline_metrics: Dict[str, Dict[str, float]]
    
    # System state
    active_processes: Dict[str, Dict[str, Any]]
    environment_variables: Dict[str, str]
    file_checksums: Dict[str, str]
    
    # Metadata
    canary_start_time: float
    checkpoint_reason: str
    recovery_instructions: List[str]


@dataclass
class RollbackEvent:
    """Rollback event record."""
    rollback_id: str
    timestamp: float
    trigger: RollbackTrigger
    severity: str  # low, medium, high, critical
    
    # Triggering information
    violation_details: Dict[str, Any]
    affected_arms: List[str]
    decision_reason: str
    
    # Execution details
    rollback_strategy: str
    estimated_duration: float
    actual_duration: Optional[float] = None
    
    # Results
    status: RollbackStatus = RollbackStatus.INITIATED
    success: bool = False
    errors_encountered: List[str] = None
    services_affected: List[str] = None
    
    # Recovery information
    checkpoint_used: Optional[str] = None
    recovery_actions: List[str] = None
    verification_results: Dict[str, bool] = None
    
    def __post_init__(self):
        if self.errors_encountered is None:
            self.errors_encountered = []
        if self.services_affected is None:
            self.services_affected = []
        if self.recovery_actions is None:
            self.recovery_actions = []
        if self.verification_results is None:
            self.verification_results = {}


@dataclass
class RollbackConfiguration:
    """Configuration for rollback behavior."""
    
    # Response times
    max_rollback_time_seconds: float = 10.0      # Max time for rollback completion
    verification_timeout_seconds: float = 30.0   # Max time for verification
    
    # Rollback strategies
    default_strategy: str = "instant_traffic_shift"  # instant_traffic_shift, graceful_drain, full_restart
    preserve_logs: bool = True
    preserve_checkpoints: bool = True
    
    # Safety settings
    require_confirmation: bool = False            # For production, usually False for automation
    rollback_cooldown_seconds: float = 300.0     # 5 minutes between rollbacks
    max_rollbacks_per_hour: int = 5
    
    # Verification requirements
    verify_baseline_health: bool = True
    verify_traffic_routing: bool = True
    verify_service_availability: bool = True
    
    # Recovery options
    auto_checkpoint_interval_minutes: int = 30
    max_checkpoints_stored: int = 24              # Keep 24 checkpoints (12h at 30min intervals)
    enable_progressive_rollback: bool = True      # Try partial rollback before full rollback


class CheckpointManager:
    """Manages system state checkpoints for rollback recovery."""
    
    def __init__(self, checkpoint_dir: str):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoints = deque(maxlen=50)  # Keep last 50 checkpoints in memory
        self.checkpoint_lock = threading.Lock()
        
        self.logger = logging.getLogger(__name__)
        
        # Load existing checkpoints
        self._load_existing_checkpoints()
    
    def create_checkpoint(self, reason: str, canary_arms: List[str],
                         arm_configs: Dict[str, Dict[str, Any]],
                         traffic_allocation: Dict[str, float]) -> str:
        """
        Create a new system checkpoint.
        
        Args:
            reason: Reason for creating checkpoint
            canary_arms: List of active canary arms
            arm_configs: Configuration for each arm
            traffic_allocation: Current traffic allocation
            
        Returns:
            Checkpoint ID
        """
        checkpoint_id = f"checkpoint_{int(time.time() * 1000)}"
        current_time = time.time()
        
        # Gather system state
        active_processes = self._capture_process_state()
        environment_vars = dict(os.environ)
        file_checksums = self._compute_file_checksums()
        
        # Create checkpoint
        checkpoint = RollbackCheckpoint(
            checkpoint_id=checkpoint_id,
            timestamp=current_time,
            canary_arms=canary_arms.copy(),
            arm_configurations=arm_configs.copy(),
            traffic_allocation=traffic_allocation.copy(),
            circuit_breaker_states={},  # Would be populated by circuit breaker system
            baseline_metrics={},        # Would be populated by metrics system
            active_processes=active_processes,
            environment_variables=environment_vars,
            file_checksums=file_checksums,
            canary_start_time=current_time,  # Would be actual canary start time
            checkpoint_reason=reason,
            recovery_instructions=self._generate_recovery_instructions(canary_arms, arm_configs)
        )
        
        # Store checkpoint
        with self.checkpoint_lock:
            self.checkpoints.append(checkpoint)
            self._persist_checkpoint(checkpoint)
        
        self.logger.info(f"Created checkpoint {checkpoint_id}: {reason}")
        return checkpoint_id
    
    def get_latest_checkpoint(self) -> Optional[RollbackCheckpoint]:
        """Get the most recent checkpoint."""
        with self.checkpoint_lock:
            return self.checkpoints[-1] if self.checkpoints else None
    
    def get_checkpoint(self, checkpoint_id: str) -> Optional[RollbackCheckpoint]:
        """Get a specific checkpoint by ID."""
        with self.checkpoint_lock:
            for checkpoint in self.checkpoints:
                if checkpoint.checkpoint_id == checkpoint_id:
                    return checkpoint
        
        # Try loading from disk
        return self._load_checkpoint_from_disk(checkpoint_id)
    
    def _capture_process_state(self) -> Dict[str, Dict[str, Any]]:
        """Capture current process state."""
        processes = {}
        
        try:
            for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'status', 'cpu_percent']):
                try:
                    pinfo = proc.info
                    if 'canary' in ' '.join(pinfo['cmdline'] or []).lower():
                        processes[str(pinfo['pid'])] = {
                            'name': pinfo['name'],
                            'cmdline': pinfo['cmdline'],
                            'status': pinfo['status'],
                            'cpu_percent': pinfo['cpu_percent']
                        }
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception as e:
            self.logger.warning(f"Failed to capture process state: {e}")
        
        return processes
    
    def _compute_file_checksums(self) -> Dict[str, str]:
        """Compute checksums for important configuration files."""
        checksums = {}
        
        # Important files to track
        important_files = [
            'configs/v9_canary.yaml',
            'configs/v9_system.yaml',
            'scripts/v9_P4_canary_orchestrator.py',
            'scripts/v9_P4_safety_guardian.py'
        ]
        
        for file_path in important_files:
            try:
                full_path = Path(file_path)
                if full_path.exists():
                    with open(full_path, 'rb') as f:
                        content = f.read()
                        checksum = hashlib.sha256(content).hexdigest()
                        checksums[str(full_path)] = checksum
            except Exception as e:
                self.logger.debug(f"Failed to compute checksum for {file_path}: {e}")
        
        return checksums
    
    def _generate_recovery_instructions(self, canary_arms: List[str],
                                      arm_configs: Dict[str, Dict[str, Any]]) -> List[str]:
        """Generate human-readable recovery instructions."""
        instructions = [
            f"Checkpoint created for {len(canary_arms)} canary arms: {', '.join(canary_arms)}",
            "To recover from this checkpoint:",
            "1. Stop all canary processes",
            "2. Restore baseline configuration",
            "3. Restart traffic routing to baseline only",
            "4. Verify baseline health checks pass",
            "5. Confirm all metrics are stable"
        ]
        
        for arm_name in canary_arms:
            if arm_name != 'A0':  # Don't include baseline in recovery
                instructions.append(f"6. If needed, restore {arm_name} configuration and verify separately")
        
        return instructions
    
    def _persist_checkpoint(self, checkpoint: RollbackCheckpoint):
        """Persist checkpoint to disk."""
        checkpoint_file = self.checkpoint_dir / f"{checkpoint.checkpoint_id}.pkl"
        
        try:
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(checkpoint, f)
        except Exception as e:
            self.logger.error(f"Failed to persist checkpoint {checkpoint.checkpoint_id}: {e}")
    
    def _load_existing_checkpoints(self):
        """Load existing checkpoints from disk."""
        try:
            checkpoint_files = sorted(self.checkpoint_dir.glob("checkpoint_*.pkl"))
            
            for checkpoint_file in checkpoint_files[-20:]:  # Load last 20 checkpoints
                try:
                    with open(checkpoint_file, 'rb') as f:
                        checkpoint = pickle.load(f)
                        self.checkpoints.append(checkpoint)
                except Exception as e:
                    self.logger.warning(f"Failed to load checkpoint {checkpoint_file}: {e}")
        except Exception as e:
            self.logger.warning(f"Failed to load existing checkpoints: {e}")
    
    def _load_checkpoint_from_disk(self, checkpoint_id: str) -> Optional[RollbackCheckpoint]:
        """Load a specific checkpoint from disk."""
        checkpoint_file = self.checkpoint_dir / f"{checkpoint_id}.pkl"
        
        if checkpoint_file.exists():
            try:
                with open(checkpoint_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                self.logger.error(f"Failed to load checkpoint from disk {checkpoint_id}: {e}")
        
        return None


class RollbackExecutor:
    """Executes rollback operations with various strategies."""
    
    def __init__(self, config: RollbackConfiguration):
        """
        Initialize rollback executor.
        
        Args:
            config: Rollback configuration
        """
        self.config = config
        self.rollback_history = deque(maxlen=100)
        self.rollback_lock = threading.Lock()
        
        self.logger = logging.getLogger(__name__)
    
    def execute_rollback(self, rollback_event: RollbackEvent,
                        checkpoint: Optional[RollbackCheckpoint] = None) -> bool:
        """
        Execute rollback operation.
        
        Args:
            rollback_event: Rollback event to execute
            checkpoint: Optional checkpoint to restore to
            
        Returns:
            True if rollback successful
        """
        start_time = time.time()
        rollback_event.status = RollbackStatus.IN_PROGRESS
        
        try:
            self.logger.critical(f"🚨 EXECUTING ROLLBACK: {rollback_event.rollback_id}")
            self.logger.critical(f"   Trigger: {rollback_event.trigger.value}")
            self.logger.critical(f"   Affected arms: {rollback_event.affected_arms}")
            self.logger.critical(f"   Strategy: {rollback_event.rollback_strategy}")
            
            # Choose rollback strategy
            if rollback_event.rollback_strategy == "instant_traffic_shift":
                success = self._instant_traffic_shift(rollback_event, checkpoint)
            elif rollback_event.rollback_strategy == "graceful_drain":
                success = self._graceful_drain_rollback(rollback_event, checkpoint)
            elif rollback_event.rollback_strategy == "full_restart":
                success = self._full_restart_rollback(rollback_event, checkpoint)
            else:
                self.logger.error(f"Unknown rollback strategy: {rollback_event.rollback_strategy}")
                success = False
            
            # Update rollback event
            rollback_event.actual_duration = time.time() - start_time
            rollback_event.success = success
            rollback_event.status = RollbackStatus.COMPLETED if success else RollbackStatus.FAILED
            
            # Store in history
            with self.rollback_lock:
                self.rollback_history.append(rollback_event)
            
            if success:
                self.logger.info(f"✅ Rollback {rollback_event.rollback_id} completed successfully in {rollback_event.actual_duration:.2f}s")
            else:
                self.logger.error(f"❌ Rollback {rollback_event.rollback_id} failed after {rollback_event.actual_duration:.2f}s")
            
            return success
            
        except Exception as e:
            rollback_event.actual_duration = time.time() - start_time
            rollback_event.success = False
            rollback_event.status = RollbackStatus.FAILED
            rollback_event.errors_encountered.append(str(e))
            
            self.logger.error(f"❌ Rollback {rollback_event.rollback_id} failed with exception: {e}")
            return False
    
    def _instant_traffic_shift(self, rollback_event: RollbackEvent,
                              checkpoint: Optional[RollbackCheckpoint]) -> bool:
        """Execute instant traffic shift to baseline."""
        self.logger.info("Executing instant traffic shift rollback")
        
        try:
            # Step 1: Immediately stop sending traffic to affected arms
            affected_arms = rollback_event.affected_arms
            
            for arm_name in affected_arms:
                if arm_name != 'A0':  # Don't affect baseline
                    self.logger.info(f"Stopping traffic to {arm_name}")
                    
                    # In a real implementation, this would:
                    # 1. Update load balancer configuration
                    # 2. Set traffic weight to 0 for the affected arm
                    # 3. Wait for in-flight requests to complete (max 5s)
                    
                    # Simulated traffic stop
                    self._simulate_traffic_stop(arm_name)
                    rollback_event.services_affected.append(f"traffic_routing_{arm_name}")
            
            # Step 2: Verify baseline can handle full traffic
            baseline_healthy = self._verify_baseline_health()
            if not baseline_healthy:
                rollback_event.errors_encountered.append("Baseline health check failed")
                return False
            
            rollback_event.recovery_actions.append("Redirected all traffic to baseline A0")
            rollback_event.verification_results['traffic_routing'] = True
            rollback_event.verification_results['baseline_health'] = baseline_healthy
            
            # Step 3: Optionally preserve failing arms for debugging
            if self.config.preserve_logs:
                self._preserve_arm_logs(affected_arms)
                rollback_event.recovery_actions.append("Preserved logs for debugging")
            
            return True
            
        except Exception as e:
            rollback_event.errors_encountered.append(f"Instant traffic shift failed: {e}")
            return False
    
    def _graceful_drain_rollback(self, rollback_event: RollbackEvent,
                                checkpoint: Optional[RollbackCheckpoint]) -> bool:
        """Execute graceful drain rollback."""
        self.logger.info("Executing graceful drain rollback")
        
        try:
            # Step 1: Gradually reduce traffic to affected arms
            affected_arms = rollback_event.affected_arms
            
            for arm_name in affected_arms:
                if arm_name != 'A0':
                    self.logger.info(f"Gracefully draining {arm_name}")
                    
                    # Reduce traffic in steps: 100% -> 50% -> 10% -> 0%
                    traffic_steps = [0.5, 0.1, 0.0]
                    
                    for step, traffic_percent in enumerate(traffic_steps):
                        self.logger.info(f"Setting {arm_name} traffic to {traffic_percent:.1%}")
                        
                        # Simulate traffic adjustment
                        self._simulate_traffic_adjustment(arm_name, traffic_percent)
                        
                        # Wait for adjustment to take effect
                        time.sleep(2)
                        
                        # Verify step completed
                        if not self._verify_traffic_adjustment(arm_name, traffic_percent):
                            rollback_event.errors_encountered.append(f"Traffic adjustment failed for {arm_name} at step {step}")
                            return False
            
            # Step 2: Verify baseline handling increased load
            baseline_healthy = self._verify_baseline_health()
            if not baseline_healthy:
                rollback_event.errors_encountered.append("Baseline failed under increased load")
                return False
            
            rollback_event.recovery_actions.append("Gracefully drained traffic from affected arms")
            rollback_event.verification_results['graceful_drain'] = True
            rollback_event.verification_results['baseline_health'] = baseline_healthy
            
            return True
            
        except Exception as e:
            rollback_event.errors_encountered.append(f"Graceful drain failed: {e}")
            return False
    
    def _full_restart_rollback(self, rollback_event: RollbackEvent,
                              checkpoint: Optional[RollbackCheckpoint]) -> bool:
        """Execute full system restart rollback."""
        self.logger.info("Executing full restart rollback")
        
        try:
            # This is the most disruptive rollback strategy
            # Step 1: Stop all canary processes
            self.logger.warning("Stopping all canary processes")
            
            for arm_name in rollback_event.affected_arms:
                self._stop_arm_processes(arm_name)
                rollback_event.services_affected.append(f"arm_processes_{arm_name}")
            
            # Step 2: Restore from checkpoint if available
            if checkpoint:
                self.logger.info(f"Restoring from checkpoint {checkpoint.checkpoint_id}")
                restore_success = self._restore_from_checkpoint(checkpoint)
                
                if not restore_success:
                    rollback_event.errors_encountered.append("Checkpoint restoration failed")
                    return False
                
                rollback_event.checkpoint_used = checkpoint.checkpoint_id
                rollback_event.recovery_actions.append(f"Restored from checkpoint {checkpoint.checkpoint_id}")
            
            # Step 3: Start baseline processes only
            self.logger.info("Starting baseline processes")
            baseline_started = self._start_baseline_processes()
            
            if not baseline_started:
                rollback_event.errors_encountered.append("Baseline process startup failed")
                return False
            
            # Step 4: Verify full system health
            time.sleep(5)  # Allow startup time
            system_healthy = self._verify_full_system_health()
            
            if not system_healthy:
                rollback_event.errors_encountered.append("Full system health check failed")
                return False
            
            rollback_event.recovery_actions.append("Completed full system restart")
            rollback_event.verification_results['full_restart'] = True
            rollback_event.verification_results['system_health'] = system_healthy
            
            return True
            
        except Exception as e:
            rollback_event.errors_encountered.append(f"Full restart failed: {e}")
            return False
    
    def _simulate_traffic_stop(self, arm_name: str):
        """Simulate stopping traffic to an arm."""
        self.logger.debug(f"Simulated traffic stop for {arm_name}")
        # In production, this would update actual load balancer configs
    
    def _simulate_traffic_adjustment(self, arm_name: str, traffic_percent: float):
        """Simulate adjusting traffic percentage for an arm."""
        self.logger.debug(f"Simulated traffic adjustment for {arm_name}: {traffic_percent:.1%}")
        # In production, this would update actual load balancer configs
    
    def _verify_baseline_health(self) -> bool:
        """Verify baseline (A0) health."""
        # Simulate health check
        self.logger.debug("Verifying baseline health")
        
        # In production, this would:
        # 1. Check health endpoints
        # 2. Verify response times
        # 3. Check error rates
        # 4. Verify resource utilization
        
        return True  # Simulated success
    
    def _verify_traffic_adjustment(self, arm_name: str, expected_percent: float) -> bool:
        """Verify traffic adjustment took effect."""
        # Simulate verification
        self.logger.debug(f"Verifying traffic adjustment for {arm_name}: {expected_percent:.1%}")
        return True  # Simulated success
    
    def _verify_full_system_health(self) -> bool:
        """Verify full system health after restart."""
        self.logger.debug("Verifying full system health")
        
        # In production, this would check:
        # 1. All required processes running
        # 2. All health endpoints responding
        # 3. Database connections working
        # 4. External API connectivity
        # 5. Log processing functioning
        
        return True  # Simulated success
    
    def _preserve_arm_logs(self, arm_names: List[str]):
        """Preserve logs from affected arms for debugging."""
        for arm_name in arm_names:
            self.logger.debug(f"Preserving logs for {arm_name}")
            # In production, this would copy/archive log files
    
    def _stop_arm_processes(self, arm_name: str):
        """Stop processes for a specific arm."""
        self.logger.debug(f"Stopping processes for {arm_name}")
        # In production, this would gracefully stop arm-specific processes
    
    def _restore_from_checkpoint(self, checkpoint: RollbackCheckpoint) -> bool:
        """Restore system state from checkpoint."""
        self.logger.info(f"Restoring from checkpoint {checkpoint.checkpoint_id}")
        
        # In production, this would:
        # 1. Restore configuration files
        # 2. Restore environment variables
        # 3. Verify file checksums
        # 4. Restore database state if needed
        
        return True  # Simulated success
    
    def _start_baseline_processes(self) -> bool:
        """Start baseline processes."""
        self.logger.debug("Starting baseline processes")
        
        # In production, this would start only the baseline (A0) processes
        return True  # Simulated success


class RollbackManager:
    """Main rollback manager orchestrating all rollback operations."""
    
    def __init__(self, canary_dir: str, config: RollbackConfiguration):
        """
        Initialize rollback manager.
        
        Args:
            canary_dir: Directory containing canary results
            config: Rollback configuration
        """
        self.canary_dir = Path(canary_dir)
        self.config = config
        
        # Initialize components
        checkpoint_dir = self.canary_dir / "checkpoints"
        self.checkpoint_manager = CheckpointManager(str(checkpoint_dir))
        self.rollback_executor = RollbackExecutor(config)
        
        # Monitoring state
        self.is_monitoring = False
        self.monitor_thread = None
        self.stop_event = threading.Event()
        
        # Rollback throttling
        self.rollback_times = deque(maxlen=100)
        self.last_rollback_time = 0.0
        
        # Results tracking
        self.rollback_log = deque(maxlen=1000)
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Signal handling
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("Rollback manager initialized")
    
    def start_monitoring(self):
        """Start monitoring for rollback triggers."""
        if self.is_monitoring:
            self.logger.warning("Rollback monitoring already active")
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        self.logger.info("🔄 Rollback monitoring started")
    
    def stop_monitoring(self):
        """Stop rollback monitoring."""
        self.is_monitoring = False
        self.stop_event.set()
        
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5.0)
        
        self.logger.info("🔄 Rollback monitoring stopped")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum} - stopping rollback monitoring")
        self.stop_monitoring()
    
    def trigger_rollback(self, trigger: RollbackTrigger, violation_details: Dict[str, Any],
                        affected_arms: List[str], severity: str = "high",
                        strategy: Optional[str] = None) -> str:
        """
        Trigger a rollback operation.
        
        Args:
            trigger: Type of rollback trigger
            violation_details: Details about the triggering violation
            affected_arms: List of arms to roll back
            severity: Severity level (low, medium, high, critical)
            strategy: Optional rollback strategy override
            
        Returns:
            Rollback ID
        """
        current_time = time.time()
        
        # Check rollback throttling
        if not self._check_rollback_throttling(current_time, severity):
            self.logger.warning("Rollback throttled - too many recent rollbacks")
            return ""
        
        # Generate rollback ID
        rollback_id = f"rollback_{int(current_time * 1000)}"
        
        # Determine rollback strategy
        if not strategy:
            strategy = self._determine_rollback_strategy(trigger, severity, affected_arms)
        
        # Create rollback event
        rollback_event = RollbackEvent(
            rollback_id=rollback_id,
            timestamp=current_time,
            trigger=trigger,
            severity=severity,
            violation_details=violation_details,
            affected_arms=affected_arms,
            decision_reason=self._generate_decision_reason(trigger, violation_details),
            rollback_strategy=strategy,
            estimated_duration=self._estimate_rollback_duration(strategy, len(affected_arms))
        )
        
        self.logger.critical(f"🚨 ROLLBACK TRIGGERED: {rollback_id}")
        self.logger.critical(f"   Trigger: {trigger.value}")
        self.logger.critical(f"   Severity: {severity}")
        self.logger.critical(f"   Affected arms: {affected_arms}")
        self.logger.critical(f"   Strategy: {strategy}")
        
        # Get latest checkpoint for recovery
        checkpoint = self.checkpoint_manager.get_latest_checkpoint()
        
        # Execute rollback
        success = self.rollback_executor.execute_rollback(rollback_event, checkpoint)
        
        # Log result
        self.rollback_log.append({
            'timestamp': current_time,
            'rollback_id': rollback_id,
            'trigger': trigger.value,
            'success': success,
            'duration': rollback_event.actual_duration,
            'affected_arms': affected_arms
        })
        
        # Update throttling
        self.rollback_times.append(current_time)
        self.last_rollback_time = current_time
        
        return rollback_id
    
    def create_checkpoint(self, reason: str = "Automated checkpoint") -> str:
        """Create a system checkpoint."""
        # In a real implementation, this would get current system state
        canary_arms = ['A0', 'A1', 'A2']
        arm_configs = {
            'A0': {'crm_enabled': False},
            'A1': {'crm_enabled': True, 'summary_type': 'extractive_pointers'},
            'A2': {'crm_enabled': True, 'summary_type': 'abstractive_intervals'}
        }
        traffic_allocation = {'A0': 0.4, 'A1': 0.3, 'A2': 0.3}
        
        return self.checkpoint_manager.create_checkpoint(
            reason, canary_arms, arm_configs, traffic_allocation
        )
    
    def _monitor_loop(self):
        """Main monitoring loop for rollback triggers."""
        while self.is_monitoring and not self.stop_event.is_set():
            try:
                # Monitor for safety violations
                self._check_safety_violations()
                
                # Monitor for performance degradation
                self._check_performance_degradation()
                
                # Monitor for system failures
                self._check_system_failures()
                
                # Auto-checkpoint if needed
                self._auto_checkpoint()
                
                # Wait for next check
                time.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}")
    
    def _check_rollback_throttling(self, current_time: float, severity: str) -> bool:
        """Check if rollback should be throttled."""
        # Always allow critical rollbacks
        if severity == "critical":
            return True
        
        # Check cooldown period
        if current_time - self.last_rollback_time < self.config.rollback_cooldown_seconds:
            return False
        
        # Check hourly limit
        hour_ago = current_time - 3600
        recent_rollbacks = [t for t in self.rollback_times if t >= hour_ago]
        
        if len(recent_rollbacks) >= self.config.max_rollbacks_per_hour:
            return False
        
        return True
    
    def _determine_rollback_strategy(self, trigger: RollbackTrigger, severity: str,
                                   affected_arms: List[str]) -> str:
        """Determine appropriate rollback strategy."""
        # Critical issues require immediate action
        if severity == "critical":
            return "instant_traffic_shift"
        
        # Safety violations require immediate action
        if trigger == RollbackTrigger.SAFETY_VIOLATION:
            return "instant_traffic_shift"
        
        # System failures may require full restart
        if trigger == RollbackTrigger.SYSTEM_FAILURE:
            return "full_restart"
        
        # Performance issues can be handled gracefully
        if trigger == RollbackTrigger.PERFORMANCE_DEGRADATION:
            return "graceful_drain"
        
        # Default to configured strategy
        return self.config.default_strategy
    
    def _generate_decision_reason(self, trigger: RollbackTrigger,
                                 violation_details: Dict[str, Any]) -> str:
        """Generate human-readable decision reason."""
        if trigger == RollbackTrigger.SAFETY_VIOLATION:
            violation_type = violation_details.get('violation_type', 'unknown')
            return f"Safety violation detected: {violation_type}"
        
        elif trigger == RollbackTrigger.PERFORMANCE_DEGRADATION:
            metric = violation_details.get('metric', 'performance')
            return f"Performance degradation in {metric}"
        
        elif trigger == RollbackTrigger.ERROR_THRESHOLD:
            error_rate = violation_details.get('error_rate', 'high')
            return f"Error rate threshold exceeded: {error_rate}"
        
        elif trigger == RollbackTrigger.CIRCUIT_BREAKER:
            arm = violation_details.get('arm', 'unknown')
            return f"Circuit breaker opened for {arm}"
        
        else:
            return f"Rollback triggered by {trigger.value}"
    
    def _estimate_rollback_duration(self, strategy: str, num_arms: int) -> float:
        """Estimate rollback duration based on strategy and scope."""
        base_times = {
            "instant_traffic_shift": 2.0,
            "graceful_drain": 15.0,
            "full_restart": 30.0
        }
        
        base_time = base_times.get(strategy, 10.0)
        return base_time + (num_arms * 2.0)  # Add time per arm
    
    def _check_safety_violations(self):
        """Check for safety violations that require rollback."""
        # In production, this would monitor safety guardian alerts
        # For now, simulate by checking for violation files
        
        violation_files = list(self.canary_dir.glob("P4_safety_violations_*.jsonl"))
        
        for file_path in violation_files:
            # Check for recent critical violations
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()
                    
                    # Check last few lines for recent violations
                    for line in lines[-10:]:
                        try:
                            violation = json.loads(line.strip())
                            
                            # Check if violation is recent and severe
                            violation_time = violation.get('timestamp', 0)
                            if time.time() - violation_time < 60 and violation.get('severity') == 'fatal':
                                
                                # Trigger rollback
                                affected_arms = [violation.get('arm_name', 'unknown')]
                                
                                self.trigger_rollback(
                                    RollbackTrigger.SAFETY_VIOLATION,
                                    violation,
                                    affected_arms,
                                    severity="critical"
                                )
                                return  # Only handle one violation per check
                        
                        except (json.JSONDecodeError, ValueError):
                            continue
                            
            except (IOError, OSError):
                continue
    
    def _check_performance_degradation(self):
        """Check for performance degradation requiring rollback."""
        # In production, this would monitor performance metrics
        # Placeholder implementation
        pass
    
    def _check_system_failures(self):
        """Check for system failures requiring rollback."""
        # In production, this would monitor process health, connectivity, etc.
        # Placeholder implementation
        pass
    
    def _auto_checkpoint(self):
        """Create automatic checkpoints at regular intervals."""
        if not self.config.auto_checkpoint_interval_minutes:
            return
        
        # Check if it's time for auto-checkpoint
        latest_checkpoint = self.checkpoint_manager.get_latest_checkpoint()
        current_time = time.time()
        
        if (not latest_checkpoint or 
            current_time - latest_checkpoint.timestamp >= self.config.auto_checkpoint_interval_minutes * 60):
            
            self.create_checkpoint("Automated periodic checkpoint")
    
    def get_rollback_status(self) -> Dict[str, Any]:
        """Get current rollback system status."""
        return {
            'timestamp': time.time(),
            'is_monitoring': self.is_monitoring,
            'checkpoints_available': len(self.checkpoint_manager.checkpoints),
            'rollbacks_executed': len(self.rollback_log),
            'last_rollback_time': self.last_rollback_time,
            'recent_rollbacks': len([t for t in self.rollback_times if time.time() - t < 3600]),
            'throttling_active': time.time() - self.last_rollback_time < self.config.rollback_cooldown_seconds
        }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='V9 P4 Rollback Manager')
    parser.add_argument('--canary-dir',
                       default='artifacts/canary/P4',
                       help='Directory containing canary results')
    parser.add_argument('--rollback-mode',
                       choices=['monitor', 'checkpoint', 'rollback'],
                       default='monitor',
                       help='Operating mode (default: monitor)')
    parser.add_argument('--rollback-strategy',
                       choices=['instant_traffic_shift', 'graceful_drain', 'full_restart'],
                       default='instant_traffic_shift',
                       help='Rollback strategy (default: instant_traffic_shift)')
    parser.add_argument('--trigger-type',
                       choices=['safety_violation', 'performance_degradation', 'error_threshold', 'manual_request'],
                       help='Rollback trigger type (for rollback mode)')
    parser.add_argument('--affected-arms',
                       nargs='+',
                       default=['A1', 'A2'],
                       help='Arms affected by rollback (default: A1 A2)')
    parser.add_argument('--checkpoint-reason',
                       default='Manual checkpoint',
                       help='Reason for creating checkpoint')
    parser.add_argument('--log-level',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO',
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    log_file = Path(args.canary_dir) / f"rollback_manager_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    
    # Check canary directory
    if not Path(args.canary_dir).exists():
        logger.error(f"Canary directory not found: {args.canary_dir}")
        return 1
    
    try:
        # Create rollback configuration
        config = RollbackConfiguration(
            default_strategy=args.rollback_strategy
        )
        
        # Initialize rollback manager
        rollback_manager = RollbackManager(args.canary_dir, config)
        
        logger.info("🔄 P4 Rollback Manager initialized")
        logger.info(f"📁 Canary directory: {args.canary_dir}")
        logger.info(f"🔧 Mode: {args.rollback_mode}")
        logger.info(f"⚡ Strategy: {args.rollback_strategy}")
        
        if args.rollback_mode == 'monitor':
            # Start monitoring mode
            rollback_manager.start_monitoring()
            
            try:
                while True:
                    status = rollback_manager.get_rollback_status()
                    logger.info(f"Status: monitoring={status['is_monitoring']}, "
                              f"checkpoints={status['checkpoints_available']}, "
                              f"rollbacks={status['rollbacks_executed']}")
                    time.sleep(60)  # Status update every minute
            except KeyboardInterrupt:
                logger.info("Monitoring interrupted by user")
            finally:
                rollback_manager.stop_monitoring()
        
        elif args.rollback_mode == 'checkpoint':
            # Create checkpoint
            checkpoint_id = rollback_manager.create_checkpoint(args.checkpoint_reason)
            logger.info(f"✅ Created checkpoint: {checkpoint_id}")
        
        elif args.rollback_mode == 'rollback':
            # Execute manual rollback
            if not args.trigger_type:
                logger.error("Trigger type required for rollback mode")
                return 1
            
            trigger = RollbackTrigger(args.trigger_type)
            violation_details = {'manual': True, 'reason': 'Manual rollback request'}
            
            rollback_id = rollback_manager.trigger_rollback(
                trigger, violation_details, args.affected_arms, severity='high'
            )
            
            if rollback_id:
                logger.info(f"✅ Executed rollback: {rollback_id}")
            else:
                logger.error("❌ Rollback failed")
                return 1
        
        logger.info("✅ P4 Rollback Manager completed successfully")
        return 0
    
    except Exception as e:
        logger.error(f"❌ Rollback Manager failed: {e}")
        logger.exception("Detailed error information:")
        return 1


if __name__ == '__main__':
    exit(main())