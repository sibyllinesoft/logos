"""
Auto-degradation system with intelligent performance optimization.

This module provides automatic performance degradation capabilities that reduce
system complexity when SLO violations are detected, ensuring demo performance
stays within acceptable thresholds.
"""

import time
import asyncio
from typing import List, Dict, Optional, Callable, Any, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import threading
import logging
from collections import defaultdict, deque
import json

from .slo_monitor import SLOMonitor, PerformanceTier, SLOViolation
from .latency_tracker import LatencyTracker, MetricType

logger = logging.getLogger(__name__)


class DegradationStep(Enum):
    """Available degradation steps in order of severity"""
    NONE = "none"                          # No degradation
    REDUCE_BEAM_WIDTH = "reduce_beam_width"    # Step 1: Drop search - smaller beam width
    EXTRACTIVE_ONLY = "extractive_only"        # Step 2: Extractive summaries only
    EMERGENCY_FAILOVER = "emergency_failover"   # Step 3: Failover to recorded trace
    

@dataclass
class DegradationConfig:
    """Configuration for a specific degradation step"""
    step: DegradationStep
    trigger_tier: PerformanceTier
    beam_width: Optional[int] = None
    max_iterations: Optional[int] = None
    timeout_ms: Optional[int] = None
    extractive_only: Optional[bool] = None
    disable_features: Optional[List[str]] = None
    description: str = ""
    recovery_delay: float = 60.0  # Seconds before attempting recovery
    

@dataclass 
class DegradationEvent:
    """Record of a degradation event"""
    step: DegradationStep
    trigger_reason: str
    timestamp: float
    previous_step: DegradationStep
    trigger_tier: PerformanceTier
    slo_violation: Optional[SLOViolation] = None
    config_applied: Optional[Dict[str, Any]] = None
    

@dataclass
class SystemConfiguration:
    """Current system configuration state"""
    beam_width: int = 5
    max_iterations: int = 10
    timeout_ms: int = 30000
    extractive_only: bool = False
    enabled_features: Set[str] = field(default_factory=lambda: {
        'search', 'beam_search', 'hypothesis_generation', 'validation', 
        'explanation_generation', 'confidence_scoring'
    })
    degradation_step: DegradationStep = DegradationStep.NONE
    

class AutoDegradationSystem:
    """
    Intelligent auto-degradation system that automatically reduces system complexity
    when performance SLOs are violated, ensuring professional demo performance.
    
    Features:
    - Multi-step degradation with increasing severity
    - Automatic recovery when performance improves
    - Integration with SLO monitoring for trigger decisions
    - Configurable degradation strategies per performance tier
    - Detailed logging and event tracking for analysis
    - Emergency failover capabilities
    """
    
    # Default degradation configurations
    DEFAULT_CONFIGS = {
        DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
            step=DegradationStep.REDUCE_BEAM_WIDTH,
            trigger_tier=PerformanceTier.GOOD,
            beam_width=3,  # Reduce from default 5 to 3
            max_iterations=7,  # Reduce from default 10 to 7
            timeout_ms=25000,  # Reduce from 30s to 25s
            description="Reduce search space - smaller beam width and fewer iterations",
            recovery_delay=45.0
        ),
        DegradationStep.EXTRACTIVE_ONLY: DegradationConfig(
            step=DegradationStep.EXTRACTIVE_ONLY,
            trigger_tier=PerformanceTier.ACCEPTABLE,
            beam_width=2,  # Further reduce beam width
            max_iterations=5,  # Minimal iterations
            timeout_ms=20000,  # 20s timeout
            extractive_only=True,
            disable_features=['explanation_generation', 'confidence_scoring'],
            description="Extractive summaries only - disable generative features",
            recovery_delay=60.0
        ),
        DegradationStep.EMERGENCY_FAILOVER: DegradationConfig(
            step=DegradationStep.EMERGENCY_FAILOVER,
            trigger_tier=PerformanceTier.CRITICAL,
            beam_width=1,
            max_iterations=1,
            timeout_ms=10000,
            extractive_only=True,
            disable_features=[
                'beam_search', 'hypothesis_generation', 'validation',
                'explanation_generation', 'confidence_scoring'
            ],
            description="Emergency failover - minimal processing before trace fallback",
            recovery_delay=120.0
        )
    }
    
    def __init__(
        self,
        slo_monitor: SLOMonitor,
        latency_tracker: LatencyTracker,
        configurations: Optional[Dict[DegradationStep, DegradationConfig]] = None,
        recovery_buffer: float = 1.2  # 20% performance buffer before recovery
    ):
        """
        Initialize auto-degradation system.
        
        Args:
            slo_monitor: SLO monitor for performance tracking
            latency_tracker: Latency tracker for metrics
            configurations: Custom degradation configurations
            recovery_buffer: Performance buffer factor for recovery decisions
        """
        self.slo_monitor = slo_monitor
        self.latency_tracker = latency_tracker
        self.configurations = configurations or self.DEFAULT_CONFIGS.copy()
        self.recovery_buffer = recovery_buffer
        
        # Current system state
        self.current_config = SystemConfiguration()
        self.baseline_config = SystemConfiguration()  # Store original config
        
        # Event tracking
        self.degradation_history: deque = deque(maxlen=1000)
        self.last_degradation_time = 0.0
        self.last_recovery_time = 0.0
        
        # Callbacks
        self.degradation_callbacks: List[Callable[[DegradationEvent], None]] = []
        self.recovery_callbacks: List[Callable[[DegradationStep, DegradationStep], None]] = []
        self.config_change_callbacks: List[Callable[[SystemConfiguration], None]] = []
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Recovery monitoring
        self._recovery_task = None
        self._shutdown_event = threading.Event()
        
        # Statistics
        self.stats = {
            'total_degradations': 0,
            'total_recoveries': 0,
            'time_degraded': 0.0,
            'step_counts': defaultdict(int),
            'start_time': time.time()
        }
        
        # Register with SLO monitor
        self.slo_monitor.register_tier_change_callback(self._on_tier_change)
        self.slo_monitor.register_violation_callback(self._on_slo_violation)
        
        # Start recovery monitoring
        self._start_recovery_monitoring()
        
        logger.info(f"Auto-degradation system initialized with {len(self.configurations)} steps")
    
    def _start_recovery_monitoring(self) -> None:
        """Start background task to monitor for recovery opportunities"""
        def recovery_loop():
            while not self._shutdown_event.wait(15.0):  # Check every 15 seconds
                try:
                    self._check_recovery_opportunity()
                except Exception as e:
                    logger.error(f"Recovery monitoring error: {e}")
        
        self._recovery_task = threading.Thread(target=recovery_loop, daemon=True)
        self._recovery_task.start()
        logger.info("Recovery monitoring started")
    
    def _on_tier_change(self, old_tier: PerformanceTier, new_tier: PerformanceTier) -> None:
        """Handle performance tier changes from SLO monitor"""
        current_time = time.time()
        
        logger.info(f"Performance tier changed: {old_tier.value} -> {new_tier.value}")
        
        # Check if we need to apply degradation
        if self._should_degrade(new_tier):
            degradation_step = self._get_degradation_for_tier(new_tier)
            if degradation_step and degradation_step != self.current_config.degradation_step:
                self._apply_degradation(
                    degradation_step,
                    f"tier_change_{old_tier.value}_to_{new_tier.value}",
                    current_time
                )
        
        # Check if we can recover
        elif self._should_recover(new_tier):
            self._attempt_recovery(f"tier_improvement_to_{new_tier.value}", current_time)
    
    def _on_slo_violation(self, violation: SLOViolation) -> None:
        """Handle SLO violations"""
        current_time = time.time()
        current_tier = self.slo_monitor.current_tier
        
        # Only react to severe violations that require immediate action
        if violation.severity_ratio > 1.5:  # 50% over threshold
            degradation_step = self._get_degradation_for_tier(current_tier)
            if degradation_step and degradation_step != self.current_config.degradation_step:
                logger.warning(
                    f"Severe SLO violation detected: {violation.violation_type} "
                    f"{violation.measured_value:.1f}ms (ratio: {violation.severity_ratio:.2f})"
                )
                self._apply_degradation(
                    degradation_step,
                    f"severe_violation_{violation.violation_type}",
                    current_time,
                    violation
                )
    
    def _should_degrade(self, tier: PerformanceTier) -> bool:
        """Determine if degradation is needed for the given tier"""
        # Get the appropriate degradation step for this tier
        target_step = self._get_degradation_for_tier(tier)
        
        # Should degrade if:
        # 1. We have a degradation step for this tier
        # 2. The target step is more severe than current step
        # 3. We haven't degraded too recently
        if target_step and target_step != self.current_config.degradation_step:
            severity_order = [
                DegradationStep.NONE,
                DegradationStep.REDUCE_BEAM_WIDTH,
                DegradationStep.EXTRACTIVE_ONLY,
                DegradationStep.EMERGENCY_FAILOVER
            ]
            
            try:
                current_severity = severity_order.index(self.current_config.degradation_step)
                target_severity = severity_order.index(target_step)
                
                return (target_severity > current_severity and 
                        time.time() - self.last_degradation_time > 30.0)  # 30s cooldown
            except ValueError:
                return False
        
        return False
    
    def _should_recover(self, tier: PerformanceTier) -> bool:
        """Determine if recovery is appropriate for the given tier"""
        # Only consider recovery if we're currently degraded
        if self.current_config.degradation_step == DegradationStep.NONE:
            return False
        
        # Check if tier improvement suggests we can recover
        target_step = self._get_degradation_for_tier(tier) 
        
        if not target_step:
            # No degradation needed for this tier, can potentially recover
            return time.time() - self.last_degradation_time > 60.0  # At least 1 minute
        
        # Check if we can move to a less severe degradation step
        severity_order = [
            DegradationStep.NONE,
            DegradationStep.REDUCE_BEAM_WIDTH,
            DegradationStep.EXTRACTIVE_ONLY,
            DegradationStep.EMERGENCY_FAILOVER
        ]
        
        try:
            current_severity = severity_order.index(self.current_config.degradation_step)
            target_severity = severity_order.index(target_step)
            
            return (target_severity < current_severity and
                    time.time() - self.last_degradation_time > 45.0)
        except ValueError:
            return False
    
    def _get_degradation_for_tier(self, tier: PerformanceTier) -> Optional[DegradationStep]:
        """Get the appropriate degradation step for a performance tier"""
        # Map performance tiers to degradation steps
        tier_mapping = {
            PerformanceTier.OPTIMAL: None,
            PerformanceTier.GOOD: DegradationStep.REDUCE_BEAM_WIDTH,
            PerformanceTier.ACCEPTABLE: DegradationStep.EXTRACTIVE_ONLY,
            PerformanceTier.CRITICAL: DegradationStep.EMERGENCY_FAILOVER,
            PerformanceTier.FAILED: DegradationStep.EMERGENCY_FAILOVER
        }
        
        return tier_mapping.get(tier)
    
    def _apply_degradation(
        self,
        step: DegradationStep,
        reason: str,
        timestamp: float,
        violation: Optional[SLOViolation] = None
    ) -> None:
        """Apply a specific degradation step"""
        if step not in self.configurations:
            logger.error(f"No configuration for degradation step: {step}")
            return
        
        config = self.configurations[step]
        previous_step = self.current_config.degradation_step
        
        with self.lock:
            # Apply configuration changes
            old_config = SystemConfiguration(
                beam_width=self.current_config.beam_width,
                max_iterations=self.current_config.max_iterations,
                timeout_ms=self.current_config.timeout_ms,
                extractive_only=self.current_config.extractive_only,
                enabled_features=self.current_config.enabled_features.copy(),
                degradation_step=self.current_config.degradation_step
            )
            
            # Apply new settings
            if config.beam_width is not None:
                self.current_config.beam_width = config.beam_width
            if config.max_iterations is not None:
                self.current_config.max_iterations = config.max_iterations
            if config.timeout_ms is not None:
                self.current_config.timeout_ms = config.timeout_ms
            if config.extractive_only is not None:
                self.current_config.extractive_only = config.extractive_only
            
            if config.disable_features:
                for feature in config.disable_features:
                    self.current_config.enabled_features.discard(feature)
            
            self.current_config.degradation_step = step
            
            # Record event
            event = DegradationEvent(
                step=step,
                trigger_reason=reason,
                timestamp=timestamp,
                previous_step=previous_step,
                trigger_tier=self.slo_monitor.current_tier,
                slo_violation=violation,
                config_applied={
                    'beam_width': self.current_config.beam_width,
                    'max_iterations': self.current_config.max_iterations,
                    'timeout_ms': self.current_config.timeout_ms,
                    'extractive_only': self.current_config.extractive_only,
                    'enabled_features': list(self.current_config.enabled_features)
                }
            )
            
            self.degradation_history.append(event)
            self.last_degradation_time = timestamp
            
            # Update statistics
            self.stats['total_degradations'] += 1
            self.stats['step_counts'][step.value] += 1
            
            logger.warning(
                f"Applied degradation: {step.value} (reason: {reason})\n"
                f"  Beam width: {old_config.beam_width} -> {self.current_config.beam_width}\n"
                f"  Max iterations: {old_config.max_iterations} -> {self.current_config.max_iterations}\n"
                f"  Timeout: {old_config.timeout_ms} -> {self.current_config.timeout_ms}ms\n"
                f"  Extractive only: {old_config.extractive_only} -> {self.current_config.extractive_only}\n"
                f"  Description: {config.description}"
            )
            
            # Notify callbacks
            for callback in self.degradation_callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"Degradation callback error: {e}")
            
            for callback in self.config_change_callbacks:
                try:
                    callback(self.current_config)
                except Exception as e:
                    logger.error(f"Config change callback error: {e}")
    
    def _attempt_recovery(self, reason: str, timestamp: float) -> None:
        """Attempt to recover from current degradation"""
        if self.current_config.degradation_step == DegradationStep.NONE:
            return  # Already at baseline
        
        current_tier = self.slo_monitor.current_tier
        
        # Check if performance metrics support recovery
        if not self._verify_recovery_performance(current_tier):
            logger.debug(f"Recovery not viable - performance insufficient for tier {current_tier.value}")
            return
        
        # Determine target recovery step
        target_step = self._get_degradation_for_tier(current_tier)
        if target_step is None:
            target_step = DegradationStep.NONE  # Full recovery
        
        with self.lock:
            previous_step = self.current_config.degradation_step
            
            # Apply recovery (restore towards baseline)
            if target_step == DegradationStep.NONE:
                # Full recovery to baseline
                self.current_config = SystemConfiguration(
                    beam_width=self.baseline_config.beam_width,
                    max_iterations=self.baseline_config.max_iterations,
                    timeout_ms=self.baseline_config.timeout_ms,
                    extractive_only=self.baseline_config.extractive_only,
                    enabled_features=self.baseline_config.enabled_features.copy(),
                    degradation_step=DegradationStep.NONE
                )
            else:
                # Partial recovery to target step
                self._apply_degradation(target_step, f"partial_recovery_{reason}", timestamp)
                return  # _apply_degradation handles the rest
            
            self.last_recovery_time = timestamp
            self.stats['total_recoveries'] += 1
            
            logger.info(
                f"System recovered from {previous_step.value} to {target_step.value if target_step else 'baseline'} "
                f"(reason: {reason})"
            )
            
            # Notify callbacks
            for callback in self.recovery_callbacks:
                try:
                    callback(previous_step, target_step or DegradationStep.NONE)
                except Exception as e:
                    logger.error(f"Recovery callback error: {e}")
            
            for callback in self.config_change_callbacks:
                try:
                    callback(self.current_config)
                except Exception as e:
                    logger.error(f"Config change callback error: {e}")
    
    def _check_recovery_opportunity(self) -> None:
        """Check if recovery is possible based on current performance"""
        if self.current_config.degradation_step == DegradationStep.NONE:
            return  # Not degraded
        
        current_time = time.time()
        
        # Get recovery delay for current step
        if self.current_config.degradation_step in self.configurations:
            recovery_delay = self.configurations[self.current_config.degradation_step].recovery_delay
        else:
            recovery_delay = 60.0  # Default
        
        # Check if enough time has passed since last degradation
        if current_time - self.last_degradation_time < recovery_delay:
            return
        
        # Check current tier and performance
        current_tier = self.slo_monitor.current_tier
        if self._should_recover(current_tier):
            self._attempt_recovery("automatic_recovery_check", current_time)
    
    def _verify_recovery_performance(self, tier: PerformanceTier) -> bool:
        """Verify that current performance supports recovery"""
        # Get recent metrics with buffer
        metrics = self.latency_tracker.get_current_metrics(
            window_size=60,
            metric_type=MetricType.SOLVER_TOTAL
        )
        
        if not metrics or metrics.count < 3:
            return False  # Not enough data
        
        # Get SLO thresholds for the tier
        if tier not in self.slo_monitor.thresholds:
            return False
        
        threshold = self.slo_monitor.thresholds[tier]
        
        # Check if current performance is better than threshold with buffer
        median_ok = metrics.median_ms <= (threshold.median_ms * self.recovery_buffer)
        p95_ok = metrics.p95_ms <= (threshold.p95_ms * self.recovery_buffer)
        
        return median_ok and p95_ok
    
    def force_degradation(self, step: DegradationStep, reason: str = "manual") -> bool:
        """Manually force a specific degradation step"""
        if step not in self.configurations and step != DegradationStep.NONE:
            logger.error(f"Invalid degradation step: {step}")
            return False
        
        if step == DegradationStep.NONE:
            self._attempt_recovery(reason, time.time())
        else:
            self._apply_degradation(step, reason, time.time())
        
        return True
    
    def get_current_status(self) -> Dict[str, Any]:
        """Get current degradation system status"""
        with self.lock:
            current_time = time.time()
            
            # Calculate time in current state
            if self.current_config.degradation_step != DegradationStep.NONE:
                time_degraded = current_time - self.last_degradation_time
            else:
                time_degraded = 0.0
            
            return {
                'current_step': self.current_config.degradation_step.value,
                'time_in_current_step': time_degraded,
                'current_configuration': {
                    'beam_width': self.current_config.beam_width,
                    'max_iterations': self.current_config.max_iterations,
                    'timeout_ms': self.current_config.timeout_ms,
                    'extractive_only': self.current_config.extractive_only,
                    'enabled_features': list(self.current_config.enabled_features)
                },
                'baseline_configuration': {
                    'beam_width': self.baseline_config.beam_width,
                    'max_iterations': self.baseline_config.max_iterations,
                    'timeout_ms': self.baseline_config.timeout_ms,
                    'extractive_only': self.baseline_config.extractive_only,
                    'enabled_features': list(self.baseline_config.enabled_features)
                },
                'performance_tier': self.slo_monitor.current_tier.value,
                'last_degradation': self.last_degradation_time,
                'last_recovery': self.last_recovery_time,
                'can_recover': self._should_recover(self.slo_monitor.current_tier)
            }
    
    def get_degradation_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Get degradation history for specified time period"""
        cutoff_time = time.time() - (hours * 3600)
        
        with self.lock:
            relevant_events = [
                {
                    'step': event.step.value,
                    'trigger_reason': event.trigger_reason,
                    'timestamp': event.timestamp,
                    'previous_step': event.previous_step.value,
                    'trigger_tier': event.trigger_tier.value,
                    'config_applied': event.config_applied,
                    'has_violation': event.slo_violation is not None
                }
                for event in self.degradation_history
                if event.timestamp >= cutoff_time
            ]
        
        return relevant_events
    
    def register_degradation_callback(self, callback: Callable[[DegradationEvent], None]) -> None:
        """Register callback for degradation events"""
        self.degradation_callbacks.append(callback)
    
    def register_recovery_callback(
        self, 
        callback: Callable[[DegradationStep, DegradationStep], None]
    ) -> None:
        """Register callback for recovery events"""
        self.recovery_callbacks.append(callback)
    
    def register_config_change_callback(
        self, 
        callback: Callable[[SystemConfiguration], None]
    ) -> None:
        """Register callback for configuration changes"""
        self.config_change_callbacks.append(callback)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        with self.lock:
            current_time = time.time()
            uptime = current_time - self.stats['start_time']
            
            # Calculate total time degraded
            total_time_degraded = 0.0
            if self.current_config.degradation_step != DegradationStep.NONE:
                total_time_degraded += current_time - self.last_degradation_time
            
            return {
                'uptime_seconds': uptime,
                'total_degradations': self.stats['total_degradations'],
                'total_recoveries': self.stats['total_recoveries'],
                'degradation_rate': self.stats['total_degradations'] / max(1, uptime / 3600),  # per hour
                'recovery_rate': self.stats['total_recoveries'] / max(1, uptime / 3600),
                'total_time_degraded': total_time_degraded,
                'degradation_percentage': (total_time_degraded / uptime * 100) if uptime > 0 else 0,
                'step_counts': dict(self.stats['step_counts']),
                'current_step': self.current_config.degradation_step.value,
                'available_steps': len(self.configurations),
                'recovery_buffer': self.recovery_buffer
            }
    
    def shutdown(self) -> None:
        """Shutdown auto-degradation system"""
        logger.info("Shutting down auto-degradation system...")
        self._shutdown_event.set()
        
        if self._recovery_task:
            self._recovery_task.join(timeout=5.0)
        
        # Restore baseline configuration if degraded
        if self.current_config.degradation_step != DegradationStep.NONE:
            logger.info("Restoring baseline configuration on shutdown")
            with self.lock:
                self.current_config = self.baseline_config
        
        logger.info("Auto-degradation system shutdown complete")