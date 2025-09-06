"""
SLO monitoring system with real-time violation detection and alerting.

This module provides comprehensive Service Level Objective monitoring for Mini-ARC
demonstrations, ensuring performance stays within acceptable thresholds with
automatic violation detection and escalation.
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
from pathlib import Path

from .latency_tracker import LatencyTracker, LatencyMetrics, MetricType

logger = logging.getLogger(__name__)


class PerformanceTier(Enum):
    """Performance tiers for different demo scenarios"""
    OPTIMAL = "optimal"       # Perfect conditions - all features enabled
    GOOD = "good"            # Minor degradation - some features scaled back  
    ACCEPTABLE = "acceptable" # Noticeable degradation - key features only
    CRITICAL = "critical"     # Severe degradation - emergency mode
    FAILED = "failed"        # Complete failure - failover required


@dataclass
class SLOThreshold:
    """SLO threshold configuration"""
    name: str
    median_ms: float
    p95_ms: float
    window_size: int = 60  # seconds
    violation_threshold: int = 3  # consecutive violations before trigger
    recovery_threshold: int = 2   # consecutive passes before recovery
    
    
@dataclass
class SLOViolation:
    """SLO violation event"""
    threshold_name: str
    violation_type: str  # 'median' or 'p95'
    measured_value: float
    threshold_value: float
    timestamp: float
    window_size: int
    attempt_id: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def severity_ratio(self) -> float:
        """Ratio of measured value to threshold (>1.0 indicates violation)"""
        return self.measured_value / self.threshold_value if self.threshold_value > 0 else float('inf')


@dataclass
class SLOStatus:
    """Current SLO status"""
    tier: PerformanceTier
    violations: List[SLOViolation]
    consecutive_violations: Dict[str, int]
    time_since_last_violation: Optional[float]
    time_in_current_tier: float
    total_violations_today: int
    error_budget_remaining: float  # percentage
    
    
class SLOMonitor:
    """
    Comprehensive SLO monitoring system for Mini-ARC demonstrations.
    
    Features:
    - Multiple SLO thresholds for different performance tiers
    - Real-time violation detection with configurable sensitivity
    - Error budget tracking and management
    - Automatic tier degradation and recovery
    - Historical violation analysis and reporting
    - Integration with alerting and degradation systems
    """
    
    # Default SLO thresholds optimized for Mini-ARC demos
    DEFAULT_THRESHOLDS = {
        PerformanceTier.OPTIMAL: SLOThreshold(
            name="optimal",
            median_ms=1500,    # ≤1.5s median per attempt
            p95_ms=3000,       # ≤3s p95 per attempt
            window_size=60,
            violation_threshold=2,
            recovery_threshold=3
        ),
        PerformanceTier.GOOD: SLOThreshold(
            name="good", 
            median_ms=2500,    # ≤2.5s median per attempt
            p95_ms=4500,       # ≤4.5s p95 per attempt
            window_size=60,
            violation_threshold=3,
            recovery_threshold=2
        ),
        PerformanceTier.ACCEPTABLE: SLOThreshold(
            name="acceptable",
            median_ms=4000,    # ≤4s median per attempt  
            p95_ms=6000,       # ≤6s p95 per attempt
            window_size=90,
            violation_threshold=2,
            recovery_threshold=2
        ),
        PerformanceTier.CRITICAL: SLOThreshold(
            name="critical",
            median_ms=6000,    # ≤6s median per attempt
            p95_ms=8000,       # ≤8s p95 per attempt
            window_size=120,
            violation_threshold=1,  # Immediate action
            recovery_threshold=3
        )
    }
    
    def __init__(
        self,
        latency_tracker: LatencyTracker,
        thresholds: Optional[Dict[PerformanceTier, SLOThreshold]] = None,
        error_budget_percent: float = 1.0,  # 1% error budget per day
        monitoring_interval: float = 10.0,   # Check SLOs every 10 seconds
        violation_history_size: int = 1000   # Keep last 1000 violations
    ):
        """
        Initialize SLO monitor.
        
        Args:
            latency_tracker: LatencyTracker instance for metrics
            thresholds: Custom SLO thresholds (uses defaults if None)
            error_budget_percent: Daily error budget as percentage
            monitoring_interval: How often to check SLOs (seconds)
            violation_history_size: Max violations to keep in history
        """
        self.latency_tracker = latency_tracker
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS.copy()
        self.error_budget_percent = error_budget_percent
        self.monitoring_interval = monitoring_interval
        
        # Current status
        self.current_tier = PerformanceTier.OPTIMAL
        self.tier_start_time = time.time()
        self.violation_history: deque = deque(maxlen=violation_history_size)
        
        # Violation tracking per threshold
        self.consecutive_violations: Dict[str, int] = defaultdict(int)
        self.consecutive_recoveries: Dict[str, int] = defaultdict(int)
        
        # Error budget tracking
        self.daily_error_budget_start = time.time()
        self.daily_violation_time = 0.0  # Total time in violation today
        
        # Callbacks and alerts
        self.violation_callbacks: List[Callable[[SLOViolation], None]] = []
        self.tier_change_callbacks: List[Callable[[PerformanceTier, PerformanceTier], None]] = []
        self.status_callbacks: List[Callable[[SLOStatus], None]] = []
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Background monitoring
        self._monitoring_task = None
        self._shutdown_event = threading.Event()
        
        # Statistics
        self.stats = {
            'total_checks': 0,
            'total_violations': 0,
            'tier_changes': 0,
            'uptime_start': time.time()
        }
        
        # Start monitoring
        self._start_monitoring()
        
        logger.info(f"SLO monitor initialized with {len(self.thresholds)} tiers")
    
    def _start_monitoring(self) -> None:
        """Start background SLO monitoring task"""
        def monitor_loop():
            while not self._shutdown_event.wait(self.monitoring_interval):
                try:
                    self._check_slos()
                    self._update_error_budget()
                except Exception as e:
                    logger.error(f"SLO monitoring error: {e}")
        
        self._monitoring_task = threading.Thread(target=monitor_loop, daemon=True)
        self._monitoring_task.start()
        logger.info("SLO background monitoring started")
    
    def _check_slos(self) -> None:
        """Check all SLO thresholds and detect violations"""
        current_time = time.time()
        
        with self.lock:
            self.stats['total_checks'] += 1
            
            # Get current threshold for active tier
            current_threshold = self.thresholds[self.current_tier]
            
            # Get current metrics
            current_metrics = self.latency_tracker.get_current_metrics(
                window_size=current_threshold.window_size,
                metric_type=MetricType.SOLVER_TOTAL
            )
            
            if not current_metrics or current_metrics.count < 3:
                # Not enough data for reliable SLO checking
                return
            
            violations = []
            
            # Check median threshold
            if current_metrics.median_ms > current_threshold.median_ms:
                violation = SLOViolation(
                    threshold_name=current_threshold.name,
                    violation_type="median",
                    measured_value=current_metrics.median_ms,
                    threshold_value=current_threshold.median_ms,
                    timestamp=current_time,
                    window_size=current_threshold.window_size,
                    context={
                        'tier': self.current_tier.value,
                        'window_count': current_metrics.count,
                        'mean_ms': current_metrics.mean_ms
                    }
                )
                violations.append(violation)
                
            # Check p95 threshold  
            if current_metrics.p95_ms > current_threshold.p95_ms:
                violation = SLOViolation(
                    threshold_name=current_threshold.name,
                    violation_type="p95",
                    measured_value=current_metrics.p95_ms,
                    threshold_value=current_threshold.p95_ms,
                    timestamp=current_time,
                    window_size=current_threshold.window_size,
                    context={
                        'tier': self.current_tier.value,
                        'window_count': current_metrics.count,
                        'p99_ms': current_metrics.p99_ms
                    }
                )
                violations.append(violation)
            
            # Process violations
            self._process_violations(violations, current_time)
            
            # Check for tier changes
            self._evaluate_tier_changes(current_time)
            
            # Notify status callbacks
            status = self.get_current_status()
            for callback in self.status_callbacks:
                try:
                    callback(status)
                except Exception as e:
                    logger.error(f"Status callback error: {e}")
    
    def _process_violations(self, violations: List[SLOViolation], current_time: float) -> None:
        """Process detected violations and update tracking"""
        threshold_name = self.thresholds[self.current_tier].name
        
        if violations:
            # Record violations
            for violation in violations:
                self.violation_history.append(violation)
                self.stats['total_violations'] += 1
                
                logger.warning(
                    f"SLO violation: {violation.violation_type} "
                    f"{violation.measured_value:.1f}ms > {violation.threshold_value:.1f}ms"
                )
                
                # Notify callbacks
                for callback in self.violation_callbacks:
                    try:
                        callback(violation)
                    except Exception as e:
                        logger.error(f"Violation callback error: {e}")
            
            # Update consecutive violation count
            self.consecutive_violations[threshold_name] += 1
            self.consecutive_recoveries[threshold_name] = 0
            
        else:
            # No violations - track recovery
            if self.consecutive_violations[threshold_name] > 0:
                self.consecutive_recoveries[threshold_name] += 1
                
                # Reset violations if we've had enough consecutive recoveries
                recovery_threshold = self.thresholds[self.current_tier].recovery_threshold
                if self.consecutive_recoveries[threshold_name] >= recovery_threshold:
                    self.consecutive_violations[threshold_name] = 0
                    self.consecutive_recoveries[threshold_name] = 0
                    logger.info(f"SLO recovered for tier {self.current_tier.value}")
    
    def _evaluate_tier_changes(self, current_time: float) -> None:
        """Evaluate whether performance tier should change"""
        current_threshold = self.thresholds[self.current_tier]
        threshold_name = current_threshold.name
        
        # Check for degradation (tier down)
        if self.consecutive_violations[threshold_name] >= current_threshold.violation_threshold:
            new_tier = self._get_next_tier_down(self.current_tier)
            if new_tier != self.current_tier:
                self._change_tier(new_tier, current_time, "degradation")
        
        # Check for recovery (tier up) - only if we've been stable for a while
        elif (self.consecutive_violations[threshold_name] == 0 and
              current_time - self.tier_start_time > 120):  # At least 2 minutes stable
            
            new_tier = self._get_next_tier_up(self.current_tier)
            if new_tier != self.current_tier:
                # Verify we can meet the higher tier's requirements
                if self._can_meet_tier_requirements(new_tier):
                    self._change_tier(new_tier, current_time, "recovery")
    
    def _get_next_tier_down(self, current_tier: PerformanceTier) -> PerformanceTier:
        """Get the next lower performance tier"""
        tier_order = [
            PerformanceTier.OPTIMAL,
            PerformanceTier.GOOD,
            PerformanceTier.ACCEPTABLE,
            PerformanceTier.CRITICAL,
            PerformanceTier.FAILED
        ]
        
        try:
            current_index = tier_order.index(current_tier)
            if current_index < len(tier_order) - 1:
                return tier_order[current_index + 1]
        except ValueError:
            pass
        
        return current_tier
    
    def _get_next_tier_up(self, current_tier: PerformanceTier) -> PerformanceTier:
        """Get the next higher performance tier"""
        tier_order = [
            PerformanceTier.OPTIMAL,
            PerformanceTier.GOOD,
            PerformanceTier.ACCEPTABLE,
            PerformanceTier.CRITICAL,
            PerformanceTier.FAILED
        ]
        
        try:
            current_index = tier_order.index(current_tier)
            if current_index > 0:
                return tier_order[current_index - 1]
        except ValueError:
            pass
        
        return current_tier
    
    def _can_meet_tier_requirements(self, tier: PerformanceTier) -> bool:
        """Check if current performance can meet requirements for tier"""
        if tier not in self.thresholds:
            return False
        
        threshold = self.thresholds[tier]
        current_metrics = self.latency_tracker.get_current_metrics(
            window_size=threshold.window_size,
            metric_type=MetricType.SOLVER_TOTAL
        )
        
        if not current_metrics or current_metrics.count < 3:
            return False
        
        # Check with some buffer (20% better than threshold)
        buffer_factor = 0.8
        return (current_metrics.median_ms <= threshold.median_ms * buffer_factor and
                current_metrics.p95_ms <= threshold.p95_ms * buffer_factor)
    
    def _change_tier(self, new_tier: PerformanceTier, timestamp: float, reason: str) -> None:
        """Change performance tier and notify callbacks"""
        old_tier = self.current_tier
        
        self.current_tier = new_tier
        self.tier_start_time = timestamp
        self.stats['tier_changes'] += 1
        
        # Reset violation counters for new tier
        if new_tier in self.thresholds:
            threshold_name = self.thresholds[new_tier].name
            self.consecutive_violations[threshold_name] = 0
            self.consecutive_recoveries[threshold_name] = 0
        
        logger.warning(
            f"Performance tier changed: {old_tier.value} -> {new_tier.value} "
            f"(reason: {reason})"
        )
        
        # Notify callbacks
        for callback in self.tier_change_callbacks:
            try:
                callback(old_tier, new_tier)
            except Exception as e:
                logger.error(f"Tier change callback error: {e}")
    
    def _update_error_budget(self) -> None:
        """Update daily error budget tracking"""
        current_time = time.time()
        
        # Reset daily budget if it's a new day
        if current_time - self.daily_error_budget_start > 86400:  # 24 hours
            self.daily_error_budget_start = current_time
            self.daily_violation_time = 0.0
            logger.info("Daily error budget reset")
        
        # Add violation time if currently in violation
        if self.consecutive_violations.get(self.thresholds[self.current_tier].name, 0) > 0:
            self.daily_violation_time += self.monitoring_interval
    
    def get_current_status(self) -> SLOStatus:
        """Get current SLO status"""
        current_time = time.time()
        
        with self.lock:
            # Get recent violations (last hour)
            recent_violations = [
                v for v in self.violation_history
                if current_time - v.timestamp <= 3600
            ]
            
            # Calculate error budget remaining
            daily_seconds = 86400
            error_budget_seconds = daily_seconds * (self.error_budget_percent / 100)
            error_budget_remaining = max(0, 
                (error_budget_seconds - self.daily_violation_time) / error_budget_seconds * 100
            )
            
            # Time since last violation
            last_violation_time = None
            if self.violation_history:
                last_violation_time = current_time - self.violation_history[-1].timestamp
            
            return SLOStatus(
                tier=self.current_tier,
                violations=recent_violations,
                consecutive_violations=dict(self.consecutive_violations),
                time_since_last_violation=last_violation_time,
                time_in_current_tier=current_time - self.tier_start_time,
                total_violations_today=len([
                    v for v in self.violation_history
                    if current_time - v.timestamp <= 86400
                ]),
                error_budget_remaining=error_budget_remaining
            )
    
    def force_tier_change(self, new_tier: PerformanceTier, reason: str = "manual") -> bool:
        """Manually force a tier change"""
        if new_tier not in self.thresholds:
            logger.error(f"Invalid tier: {new_tier}")
            return False
        
        with self.lock:
            self._change_tier(new_tier, time.time(), reason)
            return True
    
    def get_violation_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get violation summary for specified time period"""
        cutoff_time = time.time() - (hours * 3600)
        
        with self.lock:
            relevant_violations = [
                v for v in self.violation_history
                if v.timestamp >= cutoff_time
            ]
            
            if not relevant_violations:
                return {
                    'period_hours': hours,
                    'total_violations': 0,
                    'by_type': {},
                    'by_tier': {},
                    'severity_distribution': {},
                    'average_severity_ratio': 0
                }
            
            # Group by type and tier
            by_type = defaultdict(int)
            by_tier = defaultdict(int)
            severity_ratios = []
            
            for violation in relevant_violations:
                by_type[violation.violation_type] += 1
                by_tier[violation.context.get('tier', 'unknown')] += 1
                severity_ratios.append(violation.severity_ratio)
            
            # Severity distribution
            severity_distribution = {
                'minor': len([r for r in severity_ratios if 1.0 < r <= 1.2]),
                'moderate': len([r for r in severity_ratios if 1.2 < r <= 1.5]),
                'severe': len([r for r in severity_ratios if 1.5 < r <= 2.0]),
                'critical': len([r for r in severity_ratios if r > 2.0])
            }
            
            return {
                'period_hours': hours,
                'total_violations': len(relevant_violations),
                'by_type': dict(by_type),
                'by_tier': dict(by_tier),
                'severity_distribution': severity_distribution,
                'average_severity_ratio': sum(severity_ratios) / len(severity_ratios),
                'first_violation': relevant_violations[0].timestamp,
                'last_violation': relevant_violations[-1].timestamp
            }
    
    def register_violation_callback(self, callback: Callable[[SLOViolation], None]) -> None:
        """Register callback for SLO violations"""
        self.violation_callbacks.append(callback)
    
    def register_tier_change_callback(
        self, 
        callback: Callable[[PerformanceTier, PerformanceTier], None]
    ) -> None:
        """Register callback for performance tier changes"""
        self.tier_change_callbacks.append(callback)
    
    def register_status_callback(self, callback: Callable[[SLOStatus], None]) -> None:
        """Register callback for periodic status updates"""
        self.status_callbacks.append(callback)
    
    def export_configuration(self, file_path: str) -> None:
        """Export current SLO configuration to file"""
        config = {
            'thresholds': {
                tier.value: {
                    'name': threshold.name,
                    'median_ms': threshold.median_ms,
                    'p95_ms': threshold.p95_ms,
                    'window_size': threshold.window_size,
                    'violation_threshold': threshold.violation_threshold,
                    'recovery_threshold': threshold.recovery_threshold
                }
                for tier, threshold in self.thresholds.items()
            },
            'error_budget_percent': self.error_budget_percent,
            'monitoring_interval': self.monitoring_interval
        }
        
        with open(file_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"SLO configuration exported to {file_path}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about SLO monitoring"""
        with self.lock:
            current_time = time.time()
            uptime = current_time - self.stats['uptime_start']
            
            return {
                'uptime_seconds': uptime,
                'current_tier': self.current_tier.value,
                'time_in_current_tier': current_time - self.tier_start_time,
                'total_checks': self.stats['total_checks'],
                'total_violations': self.stats['total_violations'],
                'tier_changes': self.stats['tier_changes'],
                'violation_rate': self.stats['total_violations'] / max(1, self.stats['total_checks']),
                'configured_tiers': len(self.thresholds),
                'error_budget_remaining': self.get_current_status().error_budget_remaining,
                'consecutive_violations': dict(self.consecutive_violations),
                'monitoring_interval': self.monitoring_interval
            }
    
    def shutdown(self) -> None:
        """Shutdown SLO monitoring and cleanup resources"""
        logger.info("Shutting down SLO monitor...")
        self._shutdown_event.set()
        
        if self._monitoring_task:
            self._monitoring_task.join(timeout=5.0)
        
        with self.lock:
            self.violation_history.clear()
            self.consecutive_violations.clear()
            self.consecutive_recoveries.clear()
        
        logger.info("SLO monitor shutdown complete")