"""
Latency tracking system with sliding window calculations for real-time SLO monitoring.

This module provides comprehensive latency measurement and analysis capabilities
with support for percentile calculations, trend analysis, and real-time metrics.
"""

import time
import asyncio
from typing import List, Dict, Optional, Callable, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
from statistics import median, mean
import threading
import logging
from enum import Enum
import bisect
import heapq

logger = logging.getLogger(__name__)


class MetricType(Enum):
    """Types of latency metrics tracked"""
    SOLVER_TOTAL = "solver_total"
    BEAM_SEARCH = "beam_search"
    HYPOTHESIS_GENERATION = "hypothesis_generation"
    VALIDATION = "validation"
    EXTRACTION = "extraction"


@dataclass
class LatencyMeasurement:
    """Individual latency measurement with context"""
    timestamp: float
    duration_ms: float
    metric_type: MetricType
    attempt_id: str
    context: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LatencyMetrics:
    """Aggregated latency metrics for a time window"""
    window_start: float
    window_end: float
    count: int
    median_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    std_dev_ms: float
    
    @property
    def window_duration_s(self) -> float:
        """Duration of the measurement window in seconds"""
        return self.window_end - self.window_start


class SlidingWindow:
    """
    Efficient sliding window for real-time percentile calculations.
    Uses sorted list and binary search for O(log n) insertions and deletions.
    """
    
    def __init__(self, window_size_seconds: float):
        self.window_size = window_size_seconds
        self.measurements: List[Tuple[float, float]] = []  # (timestamp, duration)
        self.lock = threading.RLock()
        
    def add_measurement(self, timestamp: float, duration_ms: float) -> None:
        """Add a new measurement to the sliding window"""
        with self.lock:
            # Remove expired measurements
            cutoff_time = timestamp - self.window_size
            while self.measurements and self.measurements[0][0] < cutoff_time:
                self.measurements.pop(0)
            
            # Insert new measurement in sorted order by duration
            # We keep timestamps for expiry but sort by duration for percentiles
            bisect.insort(self.measurements, (timestamp, duration_ms), key=lambda x: x[1])
    
    def get_percentile(self, percentile: float) -> Optional[float]:
        """Get the specified percentile from current window"""
        with self.lock:
            if not self.measurements:
                return None
                
            durations = [m[1] for m in self.measurements]
            index = int((percentile / 100.0) * (len(durations) - 1))
            return durations[index]
    
    def get_metrics(self) -> Optional[Dict[str, float]]:
        """Get comprehensive metrics from current window"""
        with self.lock:
            if not self.measurements:
                return None
            
            durations = [m[1] for m in self.measurements]
            durations_sorted = sorted(durations)
            
            return {
                'count': len(durations),
                'median': durations_sorted[len(durations_sorted) // 2],
                'p95': durations_sorted[int(0.95 * (len(durations_sorted) - 1))],
                'p99': durations_sorted[int(0.99 * (len(durations_sorted) - 1))],
                'mean': mean(durations),
                'min': min(durations),
                'max': max(durations),
                'std_dev': self._calculate_std_dev(durations)
            }
    
    def _calculate_std_dev(self, values: List[float]) -> float:
        """Calculate standard deviation"""
        if len(values) < 2:
            return 0.0
        
        avg = mean(values)
        variance = sum((x - avg) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    def cleanup_expired(self, current_time: float) -> None:
        """Remove expired measurements from the window"""
        with self.lock:
            cutoff_time = current_time - self.window_size
            while self.measurements and self.measurements[0][0] < cutoff_time:
                self.measurements.pop(0)


class LatencyTracker:
    """
    Comprehensive latency tracking system with real-time metrics calculation.
    
    Features:
    - Multiple sliding windows for different time ranges
    - Per-metric-type tracking
    - Real-time percentile calculations
    - Trend analysis and alerting
    - Thread-safe operations
    """
    
    def __init__(
        self,
        window_sizes: Optional[List[int]] = None,
        max_measurements: int = 10000,
        cleanup_interval: float = 30.0
    ):
        """
        Initialize latency tracker.
        
        Args:
            window_sizes: List of window sizes in seconds (default: [60, 300, 900])
            max_measurements: Maximum measurements to keep in memory
            cleanup_interval: How often to clean up expired data (seconds)
        """
        self.window_sizes = window_sizes or [60, 300, 900]  # 1m, 5m, 15m
        self.max_measurements = max_measurements
        self.cleanup_interval = cleanup_interval
        
        # Storage for all measurements
        self.measurements: deque = deque(maxlen=max_measurements)
        self.measurements_by_type: Dict[MetricType, deque] = {
            metric_type: deque(maxlen=max_measurements) 
            for metric_type in MetricType
        }
        
        # Sliding windows for real-time calculations
        self.windows: Dict[int, SlidingWindow] = {
            size: SlidingWindow(size) for size in self.window_sizes
        }
        
        self.windows_by_type: Dict[MetricType, Dict[int, SlidingWindow]] = {
            metric_type: {size: SlidingWindow(size) for size in self.window_sizes}
            for metric_type in MetricType
        }
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Alerting and callbacks
        self.alert_callbacks: List[Callable[[str, Dict], None]] = []
        self.metric_callbacks: List[Callable[[LatencyMetrics], None]] = []
        
        # Background cleanup task
        self._cleanup_task = None
        self._shutdown_event = threading.Event()
        self._start_cleanup_task()
        
        logger.info(f"Latency tracker initialized with windows: {self.window_sizes}s")
    
    def _start_cleanup_task(self) -> None:
        """Start background cleanup task"""
        def cleanup_loop():
            while not self._shutdown_event.wait(self.cleanup_interval):
                try:
                    self._cleanup_expired_data()
                except Exception as e:
                    logger.error(f"Cleanup task error: {e}")
        
        self._cleanup_task = threading.Thread(target=cleanup_loop, daemon=True)
        self._cleanup_task.start()
    
    def record_latency(
        self,
        duration_ms: float,
        metric_type: MetricType,
        attempt_id: str,
        context: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Record a latency measurement.
        
        Args:
            duration_ms: Latency duration in milliseconds
            metric_type: Type of operation being measured
            attempt_id: Unique identifier for the attempt
            context: Additional context information
            metadata: Metadata about the measurement
        """
        timestamp = time.time()
        measurement = LatencyMeasurement(
            timestamp=timestamp,
            duration_ms=duration_ms,
            metric_type=metric_type,
            attempt_id=attempt_id,
            context=context or {},
            metadata=metadata or {}
        )
        
        with self.lock:
            # Store measurement
            self.measurements.append(measurement)
            self.measurements_by_type[metric_type].append(measurement)
            
            # Update sliding windows
            for window in self.windows.values():
                window.add_measurement(timestamp, duration_ms)
            
            for window in self.windows_by_type[metric_type].values():
                window.add_measurement(timestamp, duration_ms)
        
        logger.debug(f"Recorded {metric_type.value} latency: {duration_ms:.2f}ms")
        
        # Check for alerts
        self._check_alerts(measurement)
    
    def get_current_metrics(
        self,
        window_size: int = 60,
        metric_type: Optional[MetricType] = None
    ) -> Optional[LatencyMetrics]:
        """
        Get current latency metrics for specified window and metric type.
        
        Args:
            window_size: Window size in seconds
            metric_type: Specific metric type (None for all)
            
        Returns:
            LatencyMetrics object or None if no data
        """
        if window_size not in self.window_sizes:
            logger.warning(f"Window size {window_size} not configured")
            return None
        
        with self.lock:
            if metric_type:
                window = self.windows_by_type[metric_type][window_size]
            else:
                window = self.windows[window_size]
            
            metrics_dict = window.get_metrics()
            if not metrics_dict:
                return None
            
            current_time = time.time()
            return LatencyMetrics(
                window_start=current_time - window_size,
                window_end=current_time,
                count=metrics_dict['count'],
                median_ms=metrics_dict['median'],
                p95_ms=metrics_dict['p95'],
                p99_ms=metrics_dict['p99'],
                mean_ms=metrics_dict['mean'],
                min_ms=metrics_dict['min'],
                max_ms=metrics_dict['max'],
                std_dev_ms=metrics_dict['std_dev']
            )
    
    def get_percentile(
        self,
        percentile: float,
        window_size: int = 60,
        metric_type: Optional[MetricType] = None
    ) -> Optional[float]:
        """
        Get specific percentile for given window and metric type.
        
        Args:
            percentile: Percentile to calculate (0-100)
            window_size: Window size in seconds
            metric_type: Specific metric type (None for all)
            
        Returns:
            Percentile value in milliseconds or None
        """
        if window_size not in self.window_sizes:
            return None
        
        with self.lock:
            if metric_type:
                window = self.windows_by_type[metric_type][window_size]
            else:
                window = self.windows[window_size]
            
            return window.get_percentile(percentile)
    
    def get_trend_analysis(
        self,
        window_size: int = 300,
        metric_type: Optional[MetricType] = None,
        intervals: int = 5
    ) -> Dict[str, Any]:
        """
        Analyze latency trends over time within the specified window.
        
        Args:
            window_size: Window size in seconds
            metric_type: Specific metric type (None for all)
            intervals: Number of sub-intervals to analyze
            
        Returns:
            Trend analysis data
        """
        current_time = time.time()
        interval_size = window_size / intervals
        trend_data = []
        
        with self.lock:
            if metric_type:
                measurements = [
                    m for m in self.measurements_by_type[metric_type]
                    if current_time - m.timestamp <= window_size
                ]
            else:
                measurements = [
                    m for m in self.measurements
                    if current_time - m.timestamp <= window_size
                ]
            
            # Group measurements by intervals
            for i in range(intervals):
                interval_start = current_time - window_size + (i * interval_size)
                interval_end = interval_start + interval_size
                
                interval_measurements = [
                    m.duration_ms for m in measurements
                    if interval_start <= m.timestamp < interval_end
                ]
                
                if interval_measurements:
                    sorted_measurements = sorted(interval_measurements)
                    trend_data.append({
                        'interval': i,
                        'start_time': interval_start,
                        'end_time': interval_end,
                        'count': len(interval_measurements),
                        'median': median(interval_measurements),
                        'p95': sorted_measurements[int(0.95 * (len(sorted_measurements) - 1))],
                        'mean': mean(interval_measurements)
                    })
                else:
                    trend_data.append({
                        'interval': i,
                        'start_time': interval_start,
                        'end_time': interval_end,
                        'count': 0,
                        'median': None,
                        'p95': None,
                        'mean': None
                    })
        
        # Calculate trend indicators
        valid_intervals = [t for t in trend_data if t['count'] > 0]
        if len(valid_intervals) >= 2:
            recent_median = valid_intervals[-1]['median']
            earlier_median = valid_intervals[0]['median']
            trend_direction = 'increasing' if recent_median > earlier_median else 'decreasing'
            trend_magnitude = abs(recent_median - earlier_median) / earlier_median if earlier_median > 0 else 0
        else:
            trend_direction = 'insufficient_data'
            trend_magnitude = 0
        
        return {
            'window_size': window_size,
            'intervals': trend_data,
            'trend_direction': trend_direction,
            'trend_magnitude': trend_magnitude,
            'analysis_timestamp': current_time
        }
    
    def register_alert_callback(self, callback: Callable[[str, Dict], None]) -> None:
        """Register callback for latency alerts"""
        self.alert_callbacks.append(callback)
    
    def register_metric_callback(self, callback: Callable[[LatencyMetrics], None]) -> None:
        """Register callback for periodic metrics updates"""
        self.metric_callbacks.append(callback)
    
    def _check_alerts(self, measurement: LatencyMeasurement) -> None:
        """Check if measurement triggers any alerts"""
        # Simple threshold-based alerts (will be enhanced by SLOMonitor)
        if measurement.duration_ms > 3000:  # 3 second threshold
            alert_data = {
                'measurement': measurement,
                'threshold': 3000,
                'severity': 'critical' if measurement.duration_ms > 6000 else 'warning'
            }
            
            for callback in self.alert_callbacks:
                try:
                    callback('latency_threshold_exceeded', alert_data)
                except Exception as e:
                    logger.error(f"Alert callback error: {e}")
    
    def _cleanup_expired_data(self) -> None:
        """Clean up expired measurements from sliding windows"""
        current_time = time.time()
        
        with self.lock:
            # Cleanup main windows
            for window in self.windows.values():
                window.cleanup_expired(current_time)
            
            # Cleanup type-specific windows
            for type_windows in self.windows_by_type.values():
                for window in type_windows.values():
                    window.cleanup_expired(current_time)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the latency tracker"""
        with self.lock:
            total_measurements = len(self.measurements)
            measurements_by_type = {
                metric_type.value: len(measurements)
                for metric_type, measurements in self.measurements_by_type.items()
            }
            
            window_stats = {}
            for size, window in self.windows.items():
                metrics = window.get_metrics()
                window_stats[f'{size}s'] = metrics
        
        return {
            'total_measurements': total_measurements,
            'measurements_by_type': measurements_by_type,
            'window_statistics': window_stats,
            'window_sizes': self.window_sizes,
            'max_measurements': self.max_measurements,
            'alert_callbacks': len(self.alert_callbacks),
            'metric_callbacks': len(self.metric_callbacks)
        }
    
    def shutdown(self) -> None:
        """Shutdown the latency tracker and cleanup resources"""
        logger.info("Shutting down latency tracker...")
        self._shutdown_event.set()
        
        if self._cleanup_task:
            self._cleanup_task.join(timeout=5.0)
        
        with self.lock:
            self.measurements.clear()
            for measurements in self.measurements_by_type.values():
                measurements.clear()
        
        logger.info("Latency tracker shutdown complete")


# Context manager for measuring latency
class LatencyMeasurer:
    """Context manager for measuring operation latency"""
    
    def __init__(
        self,
        tracker: LatencyTracker,
        metric_type: MetricType,
        attempt_id: str,
        context: Optional[Dict[str, Any]] = None
    ):
        self.tracker = tracker
        self.metric_type = metric_type
        self.attempt_id = attempt_id
        self.context = context or {}
        self.start_time = None
    
    def __enter__(self) -> 'LatencyMeasurer':
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.start_time is not None:
            duration_ms = (time.time() - self.start_time) * 1000
            
            # Add error information to context if exception occurred
            if exc_type is not None:
                self.context['error'] = True
                self.context['error_type'] = exc_type.__name__
                self.context['error_message'] = str(exc_val)
            
            self.tracker.record_latency(
                duration_ms=duration_ms,
                metric_type=self.metric_type,
                attempt_id=self.attempt_id,
                context=self.context
            )


# Async context manager for measuring async operation latency  
class AsyncLatencyMeasurer:
    """Async context manager for measuring operation latency"""
    
    def __init__(
        self,
        tracker: LatencyTracker,
        metric_type: MetricType,
        attempt_id: str,
        context: Optional[Dict[str, Any]] = None
    ):
        self.tracker = tracker
        self.metric_type = metric_type
        self.attempt_id = attempt_id
        self.context = context or {}
        self.start_time = None
    
    async def __aenter__(self) -> 'AsyncLatencyMeasurer':
        self.start_time = time.time()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.start_time is not None:
            duration_ms = (time.time() - self.start_time) * 1000
            
            # Add error information to context if exception occurred
            if exc_type is not None:
                self.context['error'] = True
                self.context['error_type'] = exc_type.__name__
                self.context['error_message'] = str(exc_val)
            
            self.tracker.record_latency(
                duration_ms=duration_ms,
                metric_type=self.metric_type,
                attempt_id=self.attempt_id,
                context=self.context
            )