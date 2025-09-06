"""
Integration layer for SLO system with existing demo monitoring infrastructure.

This module bridges the comprehensive SLO monitoring system with the existing
backstage panel and monitoring API, providing seamless integration for demos.
"""

import time
import asyncio
import json
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, asdict
import threading
import logging
from pathlib import Path

from .slo_monitor import SLOMonitor, SLOViolation, PerformanceTier, SLOStatus
from .auto_degradation import AutoDegradationSystem, DegradationStep, DegradationEvent
from .failover_controller import FailoverController, FailoverReason, FailoverEvent
from .latency_tracker import LatencyTracker, MetricType, LatencyMeasurement

logger = logging.getLogger(__name__)


@dataclass
class DemoPerformanceMetrics:
    """Enhanced metrics structure for demo monitoring API"""
    # Core SLO metrics
    slo_tier: str
    slo_violations_count: int
    time_since_last_violation: Optional[float]
    error_budget_remaining: float
    
    # Latency metrics (compatible with existing API)
    median_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Degradation status
    degradation_step: str
    beam_width: int
    max_iterations: int
    extractive_only: bool
    
    # Failover status
    is_failed_over: bool
    failover_reason: Optional[str]
    current_trace_id: Optional[str]
    time_in_failover: float
    
    # System health
    performance_stable: bool
    alert_level: str  # 'none', 'warning', 'critical'
    recommended_action: Optional[str]


@dataclass
class DemoAlert:
    """Enhanced alert structure for backstage panel"""
    level: str  # 'info', 'warning', 'critical'
    type: str
    message: str
    timestamp: float
    context: Dict[str, Any]
    recommended_action: Optional[str] = None
    auto_handled: bool = False


class DemoSLOIntegration:
    """
    Main integration class that coordinates all SLO components and provides
    unified interface for demo monitoring systems.
    """
    
    def __init__(
        self,
        latency_tracker: LatencyTracker,
        slo_monitor: SLOMonitor,
        degradation_system: AutoDegradationSystem,
        failover_controller: FailoverController,
        demo_config: Optional[Dict[str, Any]] = None
    ):
        """Initialize demo SLO integration"""
        self.latency_tracker = latency_tracker
        self.slo_monitor = slo_monitor
        self.degradation_system = degradation_system
        self.failover_controller = failover_controller
        self.demo_config = demo_config or {}
        
        # State tracking
        self.current_demo_session = None
        self.session_start_time = time.time()
        self.alerts_queue = []
        
        # Integration callbacks
        self.api_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        
        # Setup cross-system callbacks
        self._setup_callbacks()
        
        logger.info("Demo SLO integration initialized")
    
    def _setup_callbacks(self) -> None:
        """Setup callbacks between different SLO components"""
        
        # SLO violations -> alerts
        self.slo_monitor.register_violation_callback(self._on_slo_violation)
        self.slo_monitor.register_tier_change_callback(self._on_tier_change)
        
        # Degradation events -> alerts  
        self.degradation_system.register_degradation_callback(self._on_degradation)
        self.degradation_system.register_recovery_callback(self._on_degradation_recovery)
        
        # Failover events -> alerts
        self.failover_controller.register_failover_callback(self._on_failover)
        self.failover_controller.register_recovery_callback(self._on_failover_recovery)
        
        # Latency alerts
        self.latency_tracker.register_alert_callback(self._on_latency_alert)
    
    def _on_slo_violation(self, violation: SLOViolation) -> None:
        """Handle SLO violation events"""
        alert_level = "critical" if violation.severity_ratio > 2.0 else "warning"
        
        alert = DemoAlert(
            level=alert_level,
            type="slo_violation",
            message=f"SLO violation: {violation.violation_type} {violation.measured_value:.1f}ms > {violation.threshold_value:.1f}ms",
            timestamp=violation.timestamp,
            context={
                "severity_ratio": violation.severity_ratio,
                "threshold_name": violation.threshold_name,
                "window_size": violation.window_size,
                "attempt_id": violation.attempt_id
            },
            recommended_action="Monitor for auto-degradation or manual intervention"
        )
        
        self._add_alert(alert)
    
    def _on_tier_change(self, old_tier: PerformanceTier, new_tier: PerformanceTier) -> None:
        """Handle performance tier changes"""
        if new_tier.value == 'optimal' or new_tier.value == 'good':
            alert_level = "info"
            recommended_action = "Performance improved - monitor stability"
        else:
            alert_level = "warning" if new_tier.value == 'acceptable' else "critical"
            recommended_action = f"Performance degraded to {new_tier.value} - expect auto-degradation"
        
        alert = DemoAlert(
            level=alert_level,
            type="tier_change",
            message=f"Performance tier: {old_tier.value} → {new_tier.value}",
            timestamp=time.time(),
            context={
                "old_tier": old_tier.value,
                "new_tier": new_tier.value,
                "direction": "improvement" if alert_level == "info" else "degradation"
            },
            recommended_action=recommended_action
        )
        
        self._add_alert(alert)
    
    def _on_degradation(self, event: DegradationEvent) -> None:
        """Handle degradation events"""
        alert = DemoAlert(
            level="warning",
            type="auto_degradation",
            message=f"Auto-degradation applied: {event.step.value}",
            timestamp=event.timestamp,
            context={
                "step": event.step.value,
                "trigger_reason": event.trigger_reason,
                "previous_step": event.previous_step.value,
                "trigger_tier": event.trigger_tier.value,
                "config_applied": event.config_applied
            },
            recommended_action="Monitor performance - degradation should improve response times",
            auto_handled=True
        )
        
        self._add_alert(alert)
    
    def _on_degradation_recovery(self, old_step: DegradationStep, new_step: DegradationStep) -> None:
        """Handle degradation recovery"""
        alert = DemoAlert(
            level="info",
            type="degradation_recovery",
            message=f"System recovery: {old_step.value} → {new_step.value}",
            timestamp=time.time(),
            context={
                "old_step": old_step.value,
                "new_step": new_step.value,
                "recovery_type": "full" if new_step == DegradationStep.NONE else "partial"
            },
            recommended_action="Performance recovered - monitor for stability",
            auto_handled=True
        )
        
        self._add_alert(alert)
    
    def _on_failover(self, event: FailoverEvent) -> None:
        """Handle failover events"""
        alert_level = "critical" if event.reason == FailoverReason.EMERGENCY else "warning"
        
        alert = DemoAlert(
            level=alert_level,
            type="failover",
            message=f"Failover activated: {event.reason.value}",
            timestamp=event.timestamp,
            context={
                "reason": event.reason.value,
                "trace_id": event.selected_trace.id if event.selected_trace else None,
                "successful": event.fallback_successful,
                "performance_tier": event.performance_tier.value if event.performance_tier else None
            },
            recommended_action="Using pre-recorded demonstration - monitor for recovery opportunity",
            auto_handled=True
        )
        
        self._add_alert(alert)
    
    def _on_failover_recovery(self, recovery_duration: float) -> None:
        """Handle failover recovery"""
        alert = DemoAlert(
            level="info",
            type="failover_recovery",
            message=f"Recovered from failover after {recovery_duration:.1f}s",
            timestamp=time.time(),
            context={
                "recovery_duration": recovery_duration,
                "back_to_live": True
            },
            recommended_action="Back to live demonstration - monitor performance stability",
            auto_handled=True
        )
        
        self._add_alert(alert)
    
    def _on_latency_alert(self, alert_type: str, data: Dict[str, Any]) -> None:
        """Handle latency-based alerts"""
        if alert_type == "latency_threshold_exceeded":
            measurement = data['measurement']
            
            alert = DemoAlert(
                level=data['severity'],
                type="latency_spike",
                message=f"Latency spike: {measurement.duration_ms:.1f}ms ({measurement.metric_type.value})",
                timestamp=measurement.timestamp,
                context={
                    "metric_type": measurement.metric_type.value,
                    "attempt_id": measurement.attempt_id,
                    "threshold": data['threshold'],
                    "measurement_context": measurement.context
                },
                recommended_action="High latency detected - SLO monitoring will handle auto-degradation"
            )
            
            self._add_alert(alert)
    
    def _add_alert(self, alert: DemoAlert) -> None:
        """Add alert to queue and notify callbacks"""
        self.alerts_queue.append(alert)
        
        # Keep only recent alerts (last 100)
        if len(self.alerts_queue) > 100:
            self.alerts_queue = self.alerts_queue[-100:]
        
        logger.info(f"Demo alert: [{alert.level.upper()}] {alert.message}")
        
        # Notify API callbacks
        alert_data = asdict(alert)
        for callback in self.api_callbacks:
            try:
                callback({"type": "alert", "data": alert_data})
            except Exception as e:
                logger.error(f"API callback error: {e}")
    
    def get_enhanced_metrics(self) -> DemoPerformanceMetrics:
        """Get comprehensive metrics for demo monitoring"""
        current_time = time.time()
        
        # Get SLO status
        slo_status = self.slo_monitor.get_current_status()
        
        # Get current latency metrics
        latency_metrics = self.latency_tracker.get_current_metrics(
            window_size=60,
            metric_type=MetricType.SOLVER_TOTAL
        )
        
        # Get degradation status
        degradation_status = self.degradation_system.get_current_status()
        
        # Get failover status
        failover_status = self.failover_controller.get_current_status()
        
        # Determine alert level and recommended action
        alert_level = "none"
        recommended_action = None
        performance_stable = True
        
        if slo_status.violations:
            alert_level = "critical" if len(slo_status.violations) > 3 else "warning"
            performance_stable = False
            recommended_action = "Performance issues detected - monitoring auto-degradation"
        elif failover_status['is_failed_over']:
            alert_level = "warning"
            performance_stable = False
            recommended_action = "Using fallback demonstration - monitoring for recovery"
        elif degradation_status['current_step'] != 'none':
            alert_level = "warning"
            recommended_action = f"System degraded ({degradation_status['current_step']}) - monitoring performance"
        
        return DemoPerformanceMetrics(
            # SLO metrics
            slo_tier=slo_status.tier.value,
            slo_violations_count=len(slo_status.violations),
            time_since_last_violation=slo_status.time_since_last_violation,
            error_budget_remaining=slo_status.error_budget_remaining,
            
            # Latency metrics
            median_latency_ms=latency_metrics.median_ms if latency_metrics else 0.0,
            p95_latency_ms=latency_metrics.p95_ms if latency_metrics else 0.0,
            p99_latency_ms=latency_metrics.p99_ms if latency_metrics else 0.0,
            
            # Degradation status
            degradation_step=degradation_status['current_step'],
            beam_width=degradation_status['current_configuration']['beam_width'],
            max_iterations=degradation_status['current_configuration']['max_iterations'],
            extractive_only=degradation_status['current_configuration']['extractive_only'],
            
            # Failover status
            is_failed_over=failover_status['is_failed_over'],
            failover_reason=None,  # Would need to track current reason
            current_trace_id=failover_status.get('current_trace_id'),
            time_in_failover=failover_status['time_in_failover'],
            
            # System health
            performance_stable=performance_stable,
            alert_level=alert_level,
            recommended_action=recommended_action
        )
    
    def get_alerts(self, max_age_hours: int = 1) -> List[Dict[str, Any]]:
        """Get recent alerts for backstage panel"""
        cutoff_time = time.time() - (max_age_hours * 3600)
        
        recent_alerts = [
            asdict(alert) for alert in self.alerts_queue
            if alert.timestamp >= cutoff_time
        ]
        
        return recent_alerts
    
    def emergency_failover(self) -> bool:
        """Trigger emergency failover"""
        return self.failover_controller.trigger_failover(
            reason=FailoverReason.EMERGENCY,
            context={
                "trigger": "manual_emergency",
                "timestamp": time.time(),
                "session": self.current_demo_session
            }
        )
    
    def force_recovery(self) -> bool:
        """Force recovery from any degraded state"""
        success = True
        
        # Force failover recovery
        if self.failover_controller.is_failed_over:
            success &= self.failover_controller.force_recovery()
        
        # Force degradation recovery  
        if self.degradation_system.current_config.degradation_step != DegradationStep.NONE:
            success &= self.degradation_system.force_degradation(DegradationStep.NONE, "manual_recovery")
        
        return success
    
    def start_demo_session(self, session_info: Dict[str, Any]) -> None:
        """Start a new demo session with enhanced monitoring"""
        self.current_demo_session = session_info
        self.session_start_time = time.time()
        self.alerts_queue.clear()  # Clear old alerts
        
        alert = DemoAlert(
            level="info",
            type="demo_start",
            message="Demo session started with SLO monitoring",
            timestamp=self.session_start_time,
            context=session_info,
            recommended_action="Monitor performance metrics and alerts during demonstration"
        )
        
        self._add_alert(alert)
        logger.info(f"Demo session started: {session_info.get('name', 'Unknown')}")
    
    def end_demo_session(self) -> Dict[str, Any]:
        """End demo session and generate summary"""
        end_time = time.time()
        session_duration = end_time - self.session_start_time
        
        # Gather session statistics
        slo_stats = self.slo_monitor.get_statistics()
        degradation_stats = self.degradation_system.get_statistics()
        failover_stats = self.failover_controller.get_statistics()
        latency_stats = self.latency_tracker.get_statistics()
        
        # Count alerts by type and level
        alert_summary = {}
        for alert in self.alerts_queue:
            alert_key = f"{alert.level}_{alert.type}"
            alert_summary[alert_key] = alert_summary.get(alert_key, 0) + 1
        
        session_summary = {
            'session_duration': session_duration,
            'session_info': self.current_demo_session,
            'performance_summary': {
                'final_slo_tier': self.slo_monitor.current_tier.value,
                'total_slo_violations': slo_stats['total_violations'],
                'total_degradations': degradation_stats['total_degradations'],
                'total_failovers': failover_stats['total_failovers'],
                'time_degraded_percent': degradation_stats['degradation_percentage'],
                'time_failed_over_percent': failover_stats['failover_percentage']
            },
            'alert_summary': alert_summary,
            'final_metrics': asdict(self.get_enhanced_metrics()),
            'recommendations': self._generate_session_recommendations()
        }
        
        alert = DemoAlert(
            level="info",
            type="demo_end",
            message=f"Demo session completed ({session_duration:.1f}s)",
            timestamp=end_time,
            context=session_summary,
            recommended_action="Review session performance summary for improvements"
        )
        
        self._add_alert(alert)
        logger.info(f"Demo session ended - duration: {session_duration:.1f}s")
        
        return session_summary
    
    def _generate_session_recommendations(self) -> List[str]:
        """Generate recommendations based on session performance"""
        recommendations = []
        
        slo_stats = self.slo_monitor.get_statistics()
        degradation_stats = self.degradation_system.get_statistics()
        failover_stats = self.failover_controller.get_statistics()
        
        # SLO recommendations
        if slo_stats['violation_rate'] > 0.1:  # >10% violation rate
            recommendations.append("Consider adjusting SLO thresholds or improving baseline performance")
        
        if slo_stats['tier_changes'] > 5:
            recommendations.append("High tier volatility - investigate performance stability")
        
        # Degradation recommendations
        if degradation_stats['degradation_percentage'] > 30:
            recommendations.append("System spent significant time degraded - consider performance optimization")
        
        if degradation_stats['total_degradations'] > 3:
            recommendations.append("Frequent degradations detected - review trigger sensitivity")
        
        # Failover recommendations
        if failover_stats['total_failovers'] > 0:
            recommendations.append("Failover events occurred - review trace quality and selection algorithm")
        
        if failover_stats['success_rate'] < 100:
            recommendations.append("Some failovers failed - ensure trace repository is properly configured")
        
        # General recommendations
        if not recommendations:
            recommendations.append("Excellent demo performance - no issues detected")
        
        return recommendations
    
    def register_api_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Register callback for API integration"""
        self.api_callbacks.append(callback)
    
    def get_comprehensive_status(self) -> Dict[str, Any]:
        """Get comprehensive status for monitoring API"""
        return {
            'metrics': asdict(self.get_enhanced_metrics()),
            'alerts': self.get_alerts(max_age_hours=1),
            'system_status': {
                'slo_monitor': self.slo_monitor.get_statistics(),
                'degradation_system': self.degradation_system.get_statistics(),
                'failover_controller': self.failover_controller.get_statistics(),
                'latency_tracker': self.latency_tracker.get_statistics()
            },
            'session_info': {
                'current_session': self.current_demo_session,
                'session_duration': time.time() - self.session_start_time,
                'alerts_count': len(self.alerts_queue)
            }
        }


class BackstagePanelEnhancer:
    """
    Enhances the existing backstage panel with SLO monitoring capabilities.
    Provides JavaScript-compatible data structures for the web interface.
    """
    
    def __init__(self, slo_integration: DemoSLOIntegration):
        self.slo_integration = slo_integration
    
    def get_enhanced_dominance_metrics(self) -> Dict[str, Any]:
        """Enhanced dominance counter with SLO context"""
        # Get current enhanced metrics
        metrics = self.slo_integration.get_enhanced_metrics()
        
        # Translate SLO violations to dominance-style alerts
        dominance_value = 1 if metrics.slo_violations_count > 0 else 0
        
        return {
            'value': dominance_value,
            'pageSize': 1,
            'alertCount': metrics.slo_violations_count,
            'lastAlert': None,
            'history': [],
            # SLO enhancements
            'slo_context': {
                'tier': metrics.slo_tier,
                'error_budget': metrics.error_budget_remaining,
                'performance_stable': metrics.performance_stable
            }
        }
    
    def get_enhanced_performance_metrics(self) -> Dict[str, Any]:
        """Enhanced performance metrics with SLO data"""
        metrics = self.slo_integration.get_enhanced_metrics()
        
        return {
            # Existing API compatibility
            'forcedExpandRate': 0,  # Not directly applicable to new system
            'p95Latency': metrics.p95_latency_ms,
            'avgLatency': metrics.median_latency_ms,
            'requests': [],
            'history': [],
            # SLO enhancements
            'slo_tier': metrics.slo_tier,
            'degradation_step': metrics.degradation_step,
            'beam_width': metrics.beam_width,
            'extractive_only': metrics.extractive_only,
            'auto_degradation_active': metrics.degradation_step != 'none'
        }
    
    def get_enhanced_alerts(self) -> List[Dict[str, Any]]:
        """Enhanced alerts compatible with backstage panel"""
        alerts = self.slo_integration.get_alerts()
        
        # Convert to backstage panel format
        enhanced_alerts = []
        for alert in alerts:
            enhanced_alerts.append({
                'level': alert['level'].upper(),
                'type': alert['type'],
                'message': alert['message'],
                'timestamp': alert['timestamp'],
                'auto_handled': alert.get('auto_handled', False),
                'recommended_action': alert.get('recommended_action'),
                # Additional context for advanced users
                'context': alert.get('context', {})
            })
        
        return enhanced_alerts
    
    def get_failover_status(self) -> Dict[str, Any]:
        """Get failover status for display"""
        metrics = self.slo_integration.get_enhanced_metrics()
        failover_status = self.slo_integration.failover_controller.get_current_status()
        
        return {
            'is_active': metrics.is_failed_over,
            'trace_id': metrics.current_trace_id,
            'time_in_failover': metrics.time_in_failover,
            'reason': metrics.failover_reason,
            'repository_stats': failover_status.get('repository_stats', {}),
            'can_recover': not metrics.is_failed_over or metrics.performance_stable
        }
    
    def get_system_health_summary(self) -> Dict[str, Any]:
        """Get overall system health summary"""
        metrics = self.slo_integration.get_enhanced_metrics()
        
        # Determine overall health status
        if metrics.alert_level == 'critical':
            health_status = 'critical'
            health_color = '#ff4444'
        elif metrics.alert_level == 'warning':
            health_status = 'warning'
            health_color = '#ffaa00'
        else:
            health_status = 'healthy'
            health_color = '#44ff44'
        
        return {
            'status': health_status,
            'color': health_color,
            'performance_tier': metrics.slo_tier,
            'error_budget': metrics.error_budget_remaining,
            'degradation_active': metrics.degradation_step != 'none',
            'failover_active': metrics.is_failed_over,
            'recommended_action': metrics.recommended_action,
            'key_metrics': {
                'median_latency': f"{metrics.median_latency_ms:.0f}ms",
                'p95_latency': f"{metrics.p95_latency_ms:.0f}ms",
                'beam_width': metrics.beam_width,
                'violations': metrics.slo_violations_count
            }
        }