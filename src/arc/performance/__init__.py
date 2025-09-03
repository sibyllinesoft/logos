"""
Performance monitoring and SLO system for Mini-ARC demos.

This module provides comprehensive latency SLO monitoring with auto-degradation
capabilities to ensure professional demo performance.
"""

from .slo_monitor import SLOMonitor, SLOViolation, PerformanceTier
from .auto_degradation import AutoDegradationSystem, DegradationStep
from .latency_tracker import LatencyTracker, LatencyMetrics, SlidingWindow
from .failover_controller import FailoverController, FailoverReason, FailoverEvent

__all__ = [
    'SLOMonitor',
    'SLOViolation', 
    'PerformanceTier',
    'AutoDegradationSystem',
    'DegradationStep',
    'LatencyTracker',
    'LatencyMetrics',
    'SlidingWindow',
    'FailoverController',
    'FailoverReason',
    'FailoverEvent'
]