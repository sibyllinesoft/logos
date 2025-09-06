#!/usr/bin/env python3
"""
Runtime Trace Playback Guardrails

This module provides real-time validation and safety controls during trace playback.
It monitors trace execution, enforces performance bounds, provides circuit breakers,
and ensures safe resource usage during replay operations.

Key Features:
- Real-time validation during playback
- Performance monitoring and bounds checking  
- Circuit breaker patterns for failure handling
- Memory usage monitoring and limits
- Frame validation and grid state verification
- Timeline consistency checking
- Error recovery mechanisms

Usage:
    from src.trace_playback_guardrails import PlaybackGuardrails, PlaybackConfig
    
    config = PlaybackConfig(max_memory_mb=500, max_duration_sec=300)
    guardrails = PlaybackGuardrails(config)
    
    with guardrails.monitor_playback(trace_data) as monitor:
        for event in trace_data["timeline"]:
            monitor.validate_event(event)
            # Process event...
"""

import time
import threading
import logging
import psutil
from typing import Dict, List, Any, Optional, Callable, Iterator, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
from contextlib import contextmanager
import json
from collections import deque, defaultdict
import weakref


class PlaybackState(Enum):
    """Playback state enumeration."""
    IDLE = "idle"
    STARTING = "starting"  
    PLAYING = "playing"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"
    COMPLETED = "completed"


class AlertLevel(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class PlaybackConfig:
    """Configuration for playback guardrails."""
    # Performance limits
    max_memory_mb: float = 1000.0          # Max memory usage
    max_duration_sec: float = 600.0        # Max playback duration
    max_events_per_second: float = 1000.0  # Max event processing rate
    max_grid_operations: int = 10000       # Max grid operations
    
    # Safety limits
    enable_circuit_breaker: bool = True    # Enable circuit breaker
    circuit_breaker_threshold: int = 10    # Consecutive failures to trip
    circuit_breaker_timeout_sec: float = 30.0  # Circuit breaker reset timeout
    
    # Monitoring settings
    monitoring_interval_sec: float = 1.0   # Monitoring sample interval
    alert_memory_threshold: float = 0.8    # Memory alert threshold (80%)
    alert_duration_threshold: float = 0.9  # Duration alert threshold (90%)
    
    # Validation settings
    validate_grid_state: bool = True       # Validate grid state consistency
    validate_timeline_order: bool = True   # Validate timeline ordering
    strict_bounds_checking: bool = True    # Strict bounds checking
    
    # Recovery settings
    enable_auto_recovery: bool = True      # Enable automatic error recovery
    max_recovery_attempts: int = 3         # Max recovery attempts
    recovery_delay_sec: float = 1.0        # Delay between recovery attempts


@dataclass
class PlaybackAlert:
    """Playback alert/warning."""
    level: AlertLevel
    code: str
    message: str
    timestamp: float = field(default_factory=time.time)
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PlaybackMetrics:
    """Real-time playback metrics."""
    # Timing metrics
    start_time: float = 0.0
    current_time: float = 0.0
    duration_sec: float = 0.0
    
    # Event metrics
    events_processed: int = 0
    events_per_second: float = 0.0
    current_tick: int = 0
    
    # Resource metrics
    memory_usage_mb: float = 0.0
    memory_peak_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    
    # Grid metrics
    grid_operations: int = 0
    grid_state_changes: int = 0
    grid_validation_errors: int = 0
    
    # Error metrics
    validation_errors: int = 0
    warnings: int = 0
    circuit_breaker_trips: int = 0


class CircuitBreaker:
    """Circuit breaker for failure handling."""
    
    def __init__(self, threshold: int, timeout_sec: float):
        self.threshold = threshold
        self.timeout_sec = timeout_sec
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.state = "closed"  # closed, open, half_open
        self._lock = threading.Lock()
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection."""
        with self._lock:
            if self.state == "open":
                if time.time() - self.last_failure_time > self.timeout_sec:
                    self.state = "half_open"
                else:
                    raise RuntimeError("Circuit breaker is OPEN")
            
            try:
                result = func(*args, **kwargs)
                if self.state == "half_open":
                    self.state = "closed"
                    self.failure_count = 0
                return result
            
            except Exception as e:
                self.failure_count += 1
                self.last_failure_time = time.time()
                
                if self.failure_count >= self.threshold:
                    self.state = "open"
                
                raise e
    
    def is_open(self) -> bool:
        """Check if circuit breaker is open."""
        return self.state == "open"
    
    def reset(self) -> None:
        """Reset circuit breaker."""
        with self._lock:
            self.state = "closed"
            self.failure_count = 0
            self.last_failure_time = 0.0


class GridStateValidator:
    """Validates grid state consistency during playback."""
    
    def __init__(self, grid_w: int, grid_h: int, palette_size: int):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.palette_size = palette_size
        self.current_grid: Optional[List[List[int]]] = None
        self.grid_history: deque = deque(maxlen=10)  # Keep last 10 states
        self.operation_count = 0
        
    def initialize_grid(self, grid: List[List[int]]) -> List[str]:
        """Initialize grid state."""
        errors = []
        
        # Validate grid dimensions
        if len(grid) != self.grid_h:
            errors.append(f"Grid height {len(grid)} != expected {self.grid_h}")
        
        for i, row in enumerate(grid):
            if len(row) != self.grid_w:
                errors.append(f"Grid row {i} width {len(row)} != expected {self.grid_w}")
            
            for j, color in enumerate(row):
                if not isinstance(color, int) or not (0 <= color < self.palette_size):
                    errors.append(f"Invalid color {color} at [{i}][{j}]")
        
        if not errors:
            self.current_grid = [row[:] for row in grid]  # Deep copy
            self.grid_history.append([row[:] for row in grid])
        
        return errors
    
    def apply_patch(self, patch: List[List[int]]) -> List[str]:
        """Apply grid patch and validate."""
        if self.current_grid is None:
            return ["No grid initialized for patch operation"]
        
        errors = []
        self.operation_count += 1
        
        # Create working copy
        new_grid = [row[:] for row in self.current_grid]
        
        for i, entry in enumerate(patch):
            if not isinstance(entry, list) or len(entry) != 3:
                errors.append(f"Patch entry {i} invalid format: {entry}")
                continue
                
            x, y, color = entry
            
            # Validate coordinates
            if not (0 <= x < self.grid_w):
                errors.append(f"Patch x coordinate {x} out of bounds [0, {self.grid_w})")
            if not (0 <= y < self.grid_h):
                errors.append(f"Patch y coordinate {y} out of bounds [0, {self.grid_h})")
            if not (0 <= color < self.palette_size):
                errors.append(f"Patch color {color} out of palette bounds [0, {self.palette_size})")
            
            # Apply patch if valid
            if not errors:
                new_grid[y][x] = color
        
        if not errors:
            self.current_grid = new_grid
            self.grid_history.append([row[:] for row in new_grid])
        
        return errors
    
    def validate_commit_grid(self, grid: List[List[int]]) -> List[str]:
        """Validate commit grid matches current state."""
        if self.current_grid is None:
            return ["No grid state to validate against"]
        
        errors = []
        
        if len(grid) != len(self.current_grid):
            errors.append(f"Commit grid height mismatch")
        
        for i, (current_row, commit_row) in enumerate(zip(self.current_grid, grid)):
            if len(commit_row) != len(current_row):
                errors.append(f"Commit grid row {i} width mismatch")
            
            for j, (current_val, commit_val) in enumerate(zip(current_row, commit_row)):
                if current_val != commit_val:
                    errors.append(f"Grid state mismatch at [{i}][{j}]: current={current_val}, commit={commit_val}")
        
        return errors
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get current grid state summary."""
        return {
            "has_grid": self.current_grid is not None,
            "operation_count": self.operation_count,
            "history_length": len(self.grid_history),
            "dimensions": f"{self.grid_w}x{self.grid_h}",
            "palette_size": self.palette_size
        }


class PlaybackMonitor:
    """Real-time playback monitoring."""
    
    def __init__(self, trace_data: Dict[str, Any], config: PlaybackConfig):
        self.trace_data = trace_data
        self.config = config
        self.metrics = PlaybackMetrics()
        self.alerts: deque = deque(maxlen=1000)
        self.state = PlaybackState.IDLE
        
        # Initialize components
        self.logger = logging.getLogger(__name__ + ".PlaybackMonitor")
        
        # Circuit breaker
        if config.enable_circuit_breaker:
            self.circuit_breaker = CircuitBreaker(
                config.circuit_breaker_threshold,
                config.circuit_breaker_timeout_sec
            )
        else:
            self.circuit_breaker = None
        
        # Grid validator
        meta = trace_data.get("meta", {})
        grid_w = meta.get("grid_w", 10)
        grid_h = meta.get("grid_h", 10)
        palette = meta.get("palette", list(range(10)))
        self.grid_validator = GridStateValidator(grid_w, grid_h, len(palette))
        
        # Event tracking
        self.event_timestamps: deque = deque(maxlen=1000)
        self.last_tick = -1
        self.recovery_attempts = 0
        
        # Resource monitoring
        self._start_monitoring()
    
    def _start_monitoring(self) -> None:
        """Start resource monitoring thread."""
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitor_resources, daemon=True)
        self.monitoring_thread.start()
    
    def _monitor_resources(self) -> None:
        """Monitor system resources."""
        while self.monitoring_active:
            try:
                process = psutil.Process()
                
                # Update metrics
                self.metrics.memory_usage_mb = process.memory_info().rss / 1024 / 1024
                self.metrics.memory_peak_mb = max(self.metrics.memory_peak_mb, self.metrics.memory_usage_mb)
                self.metrics.cpu_usage_percent = process.cpu_percent()
                
                # Check thresholds
                memory_limit = self.config.max_memory_mb
                if self.metrics.memory_usage_mb > memory_limit * self.config.alert_memory_threshold:
                    self._add_alert(
                        AlertLevel.WARNING,
                        "HIGH_MEMORY_USAGE",
                        f"Memory usage {self.metrics.memory_usage_mb:.1f}MB approaching limit {memory_limit}MB",
                        {"current": self.metrics.memory_usage_mb, "limit": memory_limit}
                    )
                
                # Duration check
                elapsed = time.time() - self.metrics.start_time
                duration_limit = self.config.max_duration_sec
                if elapsed > duration_limit * self.config.alert_duration_threshold:
                    self._add_alert(
                        AlertLevel.WARNING,
                        "LONG_PLAYBACK_DURATION",
                        f"Playback duration {elapsed:.1f}s approaching limit {duration_limit}s",
                        {"elapsed": elapsed, "limit": duration_limit}
                    )
                
                time.sleep(self.config.monitoring_interval_sec)
                
            except Exception as e:
                self.logger.error(f"Resource monitoring error: {e}")
                time.sleep(self.config.monitoring_interval_sec)
    
    def start_playback(self) -> None:
        """Start playback monitoring."""
        self.state = PlaybackState.STARTING
        self.metrics.start_time = time.time()
        self.metrics.current_time = self.metrics.start_time
        
        # Initialize with first event if it's initGrid
        timeline = self.trace_data.get("timeline", [])
        if timeline and timeline[0].get("op") == "initGrid":
            first_event = timeline[0]
            if "grid" in first_event:
                errors = self.grid_validator.initialize_grid(first_event["grid"])
                if errors:
                    for error in errors:
                        self._add_alert(AlertLevel.ERROR, "GRID_INIT_ERROR", error)
        
        self.state = PlaybackState.PLAYING
        self.logger.info("Playback monitoring started")
    
    def validate_event(self, event: Dict[str, Any]) -> List[str]:
        """Validate individual event during playback."""
        errors = []
        
        try:
            if self.circuit_breaker:
                errors = self.circuit_breaker.call(self._validate_event_impl, event)
            else:
                errors = self._validate_event_impl(event)
        except Exception as e:
            errors = [f"Circuit breaker triggered: {str(e)}"]
            self.metrics.circuit_breaker_trips += 1
            self._add_alert(AlertLevel.CRITICAL, "CIRCUIT_BREAKER_TRIP", str(e))
        
        # Update metrics
        self.metrics.events_processed += 1
        self.metrics.current_time = time.time()
        self.metrics.duration_sec = self.metrics.current_time - self.metrics.start_time
        
        # Calculate events per second
        self.event_timestamps.append(self.metrics.current_time)
        if len(self.event_timestamps) > 1:
            time_window = self.event_timestamps[-1] - self.event_timestamps[0]
            if time_window > 0:
                self.metrics.events_per_second = len(self.event_timestamps) / time_window
        
        # Check performance limits
        self._check_performance_limits()
        
        return errors
    
    def _validate_event_impl(self, event: Dict[str, Any]) -> List[str]:
        """Internal event validation implementation."""
        errors = []
        
        # Basic event structure
        if not isinstance(event, dict):
            return ["Event must be a dictionary"]
        
        if "t" not in event or "op" not in event:
            return ["Event missing 't' or 'op' field"]
        
        t = event["t"]
        op = event["op"]
        
        # Timeline ordering
        if self.config.validate_timeline_order and t <= self.last_tick:
            errors.append(f"Timeline order violation: t={t} <= last_tick={self.last_tick}")
        
        self.last_tick = t
        self.metrics.current_tick = t
        
        # Event-specific validation
        if op == "initGrid":
            if "grid" in event:
                grid_errors = self.grid_validator.initialize_grid(event["grid"])
                errors.extend(grid_errors)
                
        elif op == "gridPatch":
            if "patch" in event:
                patch_errors = self.grid_validator.apply_patch(event["patch"])
                errors.extend(patch_errors)
                self.metrics.grid_operations += 1
                if patch_errors:
                    self.metrics.grid_validation_errors += 1
                
        elif op == "commit":
            if "grid" in event and self.config.validate_grid_state:
                commit_errors = self.grid_validator.validate_commit_grid(event["grid"])
                errors.extend(commit_errors)
                if not commit_errors:
                    self.metrics.grid_state_changes += 1
        
        # Record errors in metrics
        if errors:
            self.metrics.validation_errors += len(errors)
            for error in errors:
                self._add_alert(AlertLevel.ERROR, "EVENT_VALIDATION_ERROR", error, {"event": event})
        
        return errors
    
    def _check_performance_limits(self) -> None:
        """Check performance limits and add alerts."""
        # Memory limit
        if self.metrics.memory_usage_mb > self.config.max_memory_mb:
            self._add_alert(
                AlertLevel.CRITICAL,
                "MEMORY_LIMIT_EXCEEDED",
                f"Memory usage {self.metrics.memory_usage_mb:.1f}MB > limit {self.config.max_memory_mb}MB"
            )
        
        # Duration limit
        if self.metrics.duration_sec > self.config.max_duration_sec:
            self._add_alert(
                AlertLevel.CRITICAL,
                "DURATION_LIMIT_EXCEEDED",
                f"Duration {self.metrics.duration_sec:.1f}s > limit {self.config.max_duration_sec}s"
            )
        
        # Event rate limit
        if self.metrics.events_per_second > self.config.max_events_per_second:
            self._add_alert(
                AlertLevel.WARNING,
                "HIGH_EVENT_RATE",
                f"Event rate {self.metrics.events_per_second:.1f}/s > limit {self.config.max_events_per_second}/s"
            )
        
        # Grid operations limit
        if self.metrics.grid_operations > self.config.max_grid_operations:
            self._add_alert(
                AlertLevel.WARNING,
                "TOO_MANY_GRID_OPERATIONS",
                f"Grid operations {self.metrics.grid_operations} > limit {self.config.max_grid_operations}"
            )
    
    def _add_alert(self, level: AlertLevel, code: str, message: str, context: Dict[str, Any] = None) -> None:
        """Add alert to the system."""
        alert = PlaybackAlert(level, code, message, context=context or {})
        self.alerts.append(alert)
        
        if level in [AlertLevel.ERROR, AlertLevel.CRITICAL]:
            self.logger.error(f"{code}: {message}")
        elif level == AlertLevel.WARNING:
            self.logger.warning(f"{code}: {message}")
        else:
            self.logger.info(f"{code}: {message}")
    
    def stop_playback(self) -> None:
        """Stop playback monitoring."""
        self.state = PlaybackState.STOPPING
        self.monitoring_active = False
        if self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=1.0)
        self.state = PlaybackState.COMPLETED
        self.logger.info("Playback monitoring stopped")
    
    def get_alerts(self, level: Optional[AlertLevel] = None) -> List[PlaybackAlert]:
        """Get alerts, optionally filtered by level."""
        if level:
            return [alert for alert in self.alerts if alert.level == level]
        return list(self.alerts)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get playback summary."""
        return {
            "state": self.state.value,
            "metrics": {
                "duration_sec": self.metrics.duration_sec,
                "events_processed": self.metrics.events_processed,
                "events_per_second": self.metrics.events_per_second,
                "memory_peak_mb": self.metrics.memory_peak_mb,
                "grid_operations": self.metrics.grid_operations,
                "validation_errors": self.metrics.validation_errors,
                "circuit_breaker_trips": self.metrics.circuit_breaker_trips
            },
            "alerts": {
                "total": len(self.alerts),
                "errors": len([a for a in self.alerts if a.level == AlertLevel.ERROR]),
                "warnings": len([a for a in self.alerts if a.level == AlertLevel.WARNING]),
                "critical": len([a for a in self.alerts if a.level == AlertLevel.CRITICAL])
            },
            "grid_state": self.grid_validator.get_state_summary()
        }


class PlaybackGuardrails:
    """Main playback guardrails system."""
    
    def __init__(self, config: Optional[PlaybackConfig] = None):
        self.config = config or PlaybackConfig()
        self.active_monitors: Dict[str, PlaybackMonitor] = {}
        self.logger = logging.getLogger(__name__ + ".PlaybackGuardrails")
        self._monitor_lock = threading.Lock()
    
    @contextmanager
    def monitor_playback(self, trace_data: Dict[str, Any], monitor_id: str = None) -> Iterator[PlaybackMonitor]:
        """Context manager for monitoring trace playback."""
        if monitor_id is None:
            monitor_id = f"playback_{int(time.time())}_{id(trace_data)}"
        
        monitor = PlaybackMonitor(trace_data, self.config)
        
        with self._monitor_lock:
            self.active_monitors[monitor_id] = monitor
        
        try:
            monitor.start_playback()
            yield monitor
        finally:
            monitor.stop_playback()
            with self._monitor_lock:
                self.active_monitors.pop(monitor_id, None)
    
    def get_active_monitors(self) -> Dict[str, Dict[str, Any]]:
        """Get summary of all active monitors."""
        with self._monitor_lock:
            return {
                monitor_id: monitor.get_summary() 
                for monitor_id, monitor in self.active_monitors.items()
            }
    
    def emergency_stop_all(self) -> None:
        """Emergency stop all active playback monitors."""
        with self._monitor_lock:
            monitors = list(self.active_monitors.values())
        
        for monitor in monitors:
            try:
                monitor.stop_playback()
            except Exception as e:
                self.logger.error(f"Error stopping monitor: {e}")
        
        self.logger.warning("Emergency stop executed for all monitors")
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get overall system health status."""
        with self._monitor_lock:
            active_count = len(self.active_monitors)
            
            # Aggregate metrics
            total_memory = sum(m.metrics.memory_usage_mb for m in self.active_monitors.values())
            total_errors = sum(len(m.get_alerts(AlertLevel.ERROR)) for m in self.active_monitors.values())
            total_warnings = sum(len(m.get_alerts(AlertLevel.WARNING)) for m in self.active_monitors.values())
        
        return {
            "active_monitors": active_count,
            "total_memory_mb": total_memory,
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "config": {
                "max_memory_mb": self.config.max_memory_mb,
                "max_duration_sec": self.config.max_duration_sec,
                "circuit_breaker_enabled": self.config.enable_circuit_breaker
            }
        }


# Convenience functions
def create_playback_guardrails(
    max_memory_mb: float = 1000.0,
    max_duration_sec: float = 600.0,
    strict_validation: bool = True
) -> PlaybackGuardrails:
    """Create playback guardrails with common configuration."""
    config = PlaybackConfig(
        max_memory_mb=max_memory_mb,
        max_duration_sec=max_duration_sec,
        validate_grid_state=strict_validation,
        validate_timeline_order=strict_validation,
        strict_bounds_checking=strict_validation
    )
    return PlaybackGuardrails(config)


def monitor_trace_playback(trace_data: Dict[str, Any], config: Optional[PlaybackConfig] = None) -> PlaybackMonitor:
    """Simple function to create and return a playback monitor."""
    guardrails = PlaybackGuardrails(config)
    return PlaybackMonitor(trace_data, guardrails.config)


if __name__ == "__main__":
    # Demo/test functionality
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python trace_playback_guardrails.py <trace_file>")
        sys.exit(1)
    
    # Load trace file
    try:
        with open(sys.argv[1], 'r') as f:
            trace_data = json.load(f)
    except Exception as e:
        print(f"Error loading trace: {e}")
        sys.exit(1)
    
    # Test playback monitoring
    config = PlaybackConfig(max_memory_mb=100, max_duration_sec=60)
    guardrails = PlaybackGuardrails(config)
    
    print("Starting playback monitoring...")
    
    with guardrails.monitor_playback(trace_data) as monitor:
        timeline = trace_data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            errors = monitor.validate_event(event)
            if errors:
                print(f"Event {i} errors: {errors}")
            
            # Simulate processing time
            time.sleep(0.001)
    
    # Print final summary
    summary = monitor.get_summary()
    print("\nPlayback Summary:")
    print(f"State: {summary['state']}")
    print(f"Events processed: {summary['metrics']['events_processed']}")
    print(f"Duration: {summary['metrics']['duration_sec']:.2f}s")
    print(f"Peak memory: {summary['metrics']['memory_peak_mb']:.1f}MB")
    print(f"Validation errors: {summary['metrics']['validation_errors']}")
    print(f"Alerts: {summary['alerts']['total']}")