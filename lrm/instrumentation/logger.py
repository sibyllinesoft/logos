"""
V9 CRM Structured Logging and Instrumentation

Provides comprehensive logging, metrics collection, and observability for CRM system.
Implements structured JSON logging with OpenTelemetry-style attributes.

Key features:
- Structured JSON logging with consistent schema
- Performance metrics collection
- Safety event tracking
- Memory operation instrumentation
- Error aggregation and alerting
"""

import json
import time
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from contextlib import contextmanager
import logging
import sys


class LogLevel(Enum):
    """Log levels matching standard logging levels."""
    TRACE = 5
    DEBUG = 10
    INFO = 20
    WARN = 30
    ERROR = 40
    FATAL = 50


class EventType(Enum):
    """Types of CRM events for structured logging."""
    # Core CRM operations
    COLLAPSE = "crm.collapse"
    EXPAND = "crm.expand"
    QUERY = "crm.query"
    INDEX_CREATE = "crm.index.create"
    INDEX_QUERY = "crm.index.query"
    GC_MARK = "crm.gc.mark"
    GC_SWEEP = "crm.gc.sweep"
    
    # Safety events
    DOMINANCE_CHECK = "safety.dominance.check"
    DOMINANCE_VIOLATION = "safety.dominance.violation"
    ROLLBACK_TRIGGERED = "safety.rollback.triggered"
    ROLLBACK_COMPLETED = "safety.rollback.completed"
    WITNESS_VERIFICATION = "safety.witness.verification"
    WITNESS_CORRUPTION = "safety.witness.corruption"
    GUARD_VIOLATION = "safety.guard.violation"
    
    # Memory operations
    MEMORY_PRESSURE = "memory.pressure"
    MEMORY_ALLOCATION = "memory.allocation"
    MEMORY_DEALLOCATION = "memory.deallocation"
    CACHE_HIT = "memory.cache.hit"
    CACHE_MISS = "memory.cache.miss"
    
    # Performance events
    VOI_CALCULATION = "performance.voi.calculation"
    COST_CALCULATION = "performance.cost.calculation"
    LATENCY_MEASUREMENT = "performance.latency"
    THROUGHPUT_MEASUREMENT = "performance.throughput"
    
    # System events
    SYSTEM_STARTUP = "system.startup"
    SYSTEM_SHUTDOWN = "system.shutdown"
    CONFIGURATION_LOADED = "system.config.loaded"
    ERROR_OCCURRED = "system.error"
    HEALTH_CHECK = "system.health.check"


class LogEntry:
    """Structured log entry with OpenTelemetry-style attributes."""
    
    def __init__(self, 
                 timestamp: float,
                 level: str,
                 event_type: str,
                 message: str,
                 trace_id: Optional[str] = None,
                 span_id: Optional[str] = None,
                 session_id: Optional[str] = None,
                 **kwargs):
        """
        Initialize log entry with required fields and arbitrary attributes.
        
        Args:
            timestamp: Event timestamp
            level: Log level
            event_type: Type of event
            message: Human-readable message
            trace_id: Trace identifier
            span_id: Span identifier
            session_id: Session identifier
            **kwargs: Additional attributes
        """
        self.timestamp = timestamp
        self.level = level
        self.event_type = event_type
        self.message = message
        self.trace_id = trace_id
        self.span_id = span_id
        self.session_id = session_id
        
        # CRM-specific attributes
        self.crm_action = kwargs.get('crm_action')
        self.crm_ref_id = kwargs.get('crm_ref_id')
        self.memory_usage_before = kwargs.get('memory_usage_before')
        self.memory_usage_after = kwargs.get('memory_usage_after')
        self.tokens_processed = kwargs.get('tokens_processed')
        
        # Performance attributes
        self.duration_ms = kwargs.get('duration_ms')
        self.cpu_time_ms = kwargs.get('cpu_time_ms')
        
        # Safety attributes
        self.dominance_score = kwargs.get('dominance_score')
        self.rollback_reason = kwargs.get('rollback_reason')
        self.witness_hash = kwargs.get('witness_hash')
        
        # Error attributes
        self.error_type = kwargs.get('error_type')
        self.error_message = kwargs.get('error_message')
        self.stack_trace = kwargs.get('stack_trace')
        
        # Store all attributes including custom ones
        self.attributes = kwargs
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            'timestamp': self.timestamp,
            'level': self.level,
            'event_type': self.event_type,
            'message': self.message,
            'trace_id': self.trace_id,
            'span_id': self.span_id,
            'session_id': self.session_id,
            'crm_action': self.crm_action,
            'crm_ref_id': self.crm_ref_id,
            'memory_usage_before': self.memory_usage_before,
            'memory_usage_after': self.memory_usage_after,
            'tokens_processed': self.tokens_processed,
            'duration_ms': self.duration_ms,
            'cpu_time_ms': self.cpu_time_ms,
            'dominance_score': self.dominance_score,
            'rollback_reason': self.rollback_reason,
            'witness_hash': self.witness_hash,
            'error_type': self.error_type,
            'error_message': self.error_message,
            'stack_trace': self.stack_trace
        }
        
        # Add custom attributes
        if self.attributes:
            for key, value in self.attributes.items():
                if key not in result:  # Don't override standard fields
                    result[key] = value
        
        # Remove None values for cleaner logs
        return {k: v for k, v in result.items() if v is not None}


class CRMLogger:
    """Structured logger for CRM system with metrics collection."""
    
    def __init__(self, 
                 name: str = "crm_logger",
                 output_file: Optional[str] = None,
                 console_output: bool = True,
                 min_level: LogLevel = LogLevel.INFO):
        """
        Initialize CRM logger.
        
        Args:
            name: Logger name
            output_file: Optional file path for log output
            console_output: Whether to output to console
            min_level: Minimum log level to output
        """
        self.name = name
        self.min_level = min_level
        self.session_id = str(uuid.uuid4())[:8]
        
        # Thread-local storage for trace context
        self._local = threading.local()
        
        # Metrics collection
        self._metrics = {
            'events_by_type': {},
            'errors_by_type': {},
            'performance_samples': [],
            'safety_violations': [],
            'memory_usage_samples': []
        }
        self._metrics_lock = threading.Lock()
        
        # Output configuration
        self.output_file = Path(output_file) if output_file else None
        if self.output_file:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.console_output = console_output
        
        # Standard library logger for fallback
        self._stdlib_logger = logging.getLogger(name)
        self._stdlib_logger.setLevel(logging.DEBUG)
        
        print(f"CRM Logger initialized: {name}")
        print(f"  Session ID: {self.session_id}")
        print(f"  Output file: {self.output_file}")
        print(f"  Min level: {min_level.name}")
    
    def _should_log(self, level: LogLevel) -> bool:
        """Check if log level meets minimum threshold."""
        return level.value >= self.min_level.value
    
    def _write_log(self, entry: LogEntry):
        """Write log entry to configured outputs."""
        if not self._should_log(LogLevel[entry.level]):
            return
        
        log_dict = entry.to_dict()
        log_json = json.dumps(log_dict, separators=(',', ':'))
        
        # Console output
        if self.console_output:
            timestamp_str = datetime.fromtimestamp(entry.timestamp).strftime('%H:%M:%S.%f')[:-3]
            level_str = entry.level.ljust(5)
            event_str = entry.event_type.ljust(25)
            
            console_line = f"{timestamp_str} {level_str} {event_str} {entry.message}"
            if entry.duration_ms:
                console_line += f" ({entry.duration_ms:.1f}ms)"
            
            print(console_line)
        
        # File output
        if self.output_file:
            try:
                with open(self.output_file, 'a') as f:
                    f.write(log_json + '\n')
            except Exception as e:
                # Fallback to stderr
                print(f"Failed to write log: {e}", file=sys.stderr)
        
        # Update metrics
        self._update_metrics(entry)
    
    def _update_metrics(self, entry: LogEntry):
        """Update internal metrics based on log entry."""
        with self._metrics_lock:
            # Event type counts
            event_type = entry.event_type
            self._metrics['events_by_type'][event_type] = (
                self._metrics['events_by_type'].get(event_type, 0) + 1
            )
            
            # Error tracking
            if entry.level in ['ERROR', 'FATAL'] and entry.error_type:
                error_type = entry.error_type
                self._metrics['errors_by_type'][error_type] = (
                    self._metrics['errors_by_type'].get(error_type, 0) + 1
                )
            
            # Performance samples
            if entry.duration_ms is not None:
                sample = {
                    'timestamp': entry.timestamp,
                    'event_type': event_type,
                    'duration_ms': entry.duration_ms,
                    'cpu_time_ms': entry.cpu_time_ms
                }
                self._metrics['performance_samples'].append(sample)
                
                # Keep only recent samples (last 1000)
                if len(self._metrics['performance_samples']) > 1000:
                    self._metrics['performance_samples'] = (
                        self._metrics['performance_samples'][-1000:]
                    )
            
            # Safety violations
            if 'violation' in event_type.lower() or entry.rollback_reason:
                violation = {
                    'timestamp': entry.timestamp,
                    'event_type': event_type,
                    'reason': entry.rollback_reason or entry.error_message,
                    'dominance_score': entry.dominance_score
                }
                self._metrics['safety_violations'].append(violation)
            
            # Memory usage samples
            if entry.memory_usage_after is not None:
                sample = {
                    'timestamp': entry.timestamp,
                    'usage_bytes': entry.memory_usage_after,
                    'delta_bytes': (entry.memory_usage_after - entry.memory_usage_before) 
                                   if entry.memory_usage_before else None
                }
                self._metrics['memory_usage_samples'].append(sample)
                
                # Keep only recent samples
                if len(self._metrics['memory_usage_samples']) > 1000:
                    self._metrics['memory_usage_samples'] = (
                        self._metrics['memory_usage_samples'][-1000:]
                    )
    
    @contextmanager
    def trace_context(self, trace_id: str, span_id: Optional[str] = None):
        """Context manager for setting trace context."""
        if not hasattr(self._local, 'trace_id'):
            self._local.trace_id = None
            self._local.span_id = None
        
        old_trace_id = self._local.trace_id
        old_span_id = self._local.span_id
        
        self._local.trace_id = trace_id
        self._local.span_id = span_id or str(uuid.uuid4())[:8]
        
        try:
            yield
        finally:
            self._local.trace_id = old_trace_id
            self._local.span_id = old_span_id
    
    def _get_trace_context(self) -> tuple[Optional[str], Optional[str]]:
        """Get current trace context."""
        if not hasattr(self._local, 'trace_id'):
            return None, None
        return self._local.trace_id, self._local.span_id
    
    def log(self, 
            level: LogLevel,
            event_type: EventType,
            message: str,
            **kwargs):
        """
        Log a structured event.
        
        Args:
            level: Log level
            event_type: Type of event being logged
            message: Human-readable message
            **kwargs: Additional attributes for the log entry
        """
        trace_id, span_id = self._get_trace_context()
        
        entry = LogEntry(
            timestamp=time.time(),
            level=level.name,
            event_type=event_type.value,
            message=message,
            trace_id=trace_id,
            span_id=span_id,
            session_id=self.session_id,
            **kwargs
        )
        
        self._write_log(entry)
    
    # Convenience methods for different log levels
    def trace(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.TRACE, event_type, message, **kwargs)
    
    def debug(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.DEBUG, event_type, message, **kwargs)
    
    def info(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.INFO, event_type, message, **kwargs)
    
    def warn(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.WARN, event_type, message, **kwargs)
    
    def error(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.ERROR, event_type, message, **kwargs)
    
    def fatal(self, event_type: EventType, message: str, **kwargs):
        self.log(LogLevel.FATAL, event_type, message, **kwargs)
    
    @contextmanager
    def timed_operation(self, 
                       event_type: EventType,
                       operation_name: str,
                       level: LogLevel = LogLevel.INFO,
                       **attributes):
        """
        Context manager for timing operations.
        
        Args:
            event_type: Type of event
            operation_name: Name of operation being timed
            level: Log level for start/end messages
            **attributes: Additional attributes to log
        """
        trace_id = str(uuid.uuid4())[:8]
        span_id = str(uuid.uuid4())[:8]
        
        with self.trace_context(trace_id, span_id):
            start_time = time.time()
            start_cpu = time.process_time()
            
            self.log(level, event_type, f"Starting {operation_name}", **attributes)
            
            try:
                yield
                
                end_time = time.time()
                end_cpu = time.process_time()
                duration_ms = (end_time - start_time) * 1000
                cpu_time_ms = (end_cpu - start_cpu) * 1000
                
                self.log(level, event_type, f"Completed {operation_name}",
                        duration_ms=duration_ms,
                        cpu_time_ms=cpu_time_ms,
                        **attributes)
                
            except Exception as e:
                end_time = time.time()
                duration_ms = (end_time - start_time) * 1000
                
                self.error(EventType.ERROR_OCCURRED, f"Failed {operation_name}: {e}",
                          duration_ms=duration_ms,
                          error_type=type(e).__name__,
                          error_message=str(e),
                          **attributes)
                raise
    
    def log_crm_operation(self, 
                         operation: str,
                         ref_id: str,
                         success: bool,
                         duration_ms: float,
                         memory_before: int,
                         memory_after: int,
                         tokens: Optional[int] = None,
                         error: Optional[str] = None,
                         **attributes):
        """
        Log a CRM operation with standard attributes.
        
        Args:
            operation: CRM operation name (collapse, expand, etc.)
            ref_id: Reference ID being operated on
            success: Whether operation succeeded
            duration_ms: Operation duration
            memory_before: Memory usage before operation
            memory_after: Memory usage after operation
            tokens: Number of tokens processed
            error: Error message if failed
            **attributes: Additional attributes
        """
        event_type = getattr(EventType, operation.upper(), EventType.ERROR_OCCURRED)
        level = LogLevel.INFO if success else LogLevel.ERROR
        
        self.log(level, event_type, 
                f"CRM {operation} {'succeeded' if success else 'failed'}",
                crm_action=operation,
                crm_ref_id=ref_id,
                memory_usage_before=memory_before,
                memory_usage_after=memory_after,
                tokens_processed=tokens,
                duration_ms=duration_ms,
                error_message=error,
                **attributes)
    
    def log_safety_event(self,
                        event_type: EventType,
                        message: str,
                        dominance_score: Optional[float] = None,
                        rollback_reason: Optional[str] = None,
                        witness_hash: Optional[str] = None,
                        **attributes):
        """
        Log a safety-related event.
        
        Args:
            event_type: Safety event type
            message: Event description
            dominance_score: Blackwell dominance score if applicable
            rollback_reason: Reason for rollback if applicable
            witness_hash: Witness hash if applicable
            **attributes: Additional attributes
        """
        level = LogLevel.WARN if 'violation' in event_type.value else LogLevel.INFO
        
        self.log(level, event_type, message,
                dominance_score=dominance_score,
                rollback_reason=rollback_reason,
                witness_hash=witness_hash,
                **attributes)
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get current metrics summary."""
        with self._metrics_lock:
            # Calculate performance statistics
            perf_samples = self._metrics['performance_samples']
            if perf_samples:
                durations = [s['duration_ms'] for s in perf_samples]
                perf_stats = {
                    'count': len(durations),
                    'mean_ms': sum(durations) / len(durations),
                    'min_ms': min(durations),
                    'max_ms': max(durations),
                    'p95_ms': sorted(durations)[int(len(durations) * 0.95)] if durations else 0
                }
            else:
                perf_stats = {'count': 0}
            
            # Calculate memory statistics
            memory_samples = self._metrics['memory_usage_samples']
            if memory_samples:
                usages = [s['usage_bytes'] for s in memory_samples]
                memory_stats = {
                    'count': len(usages),
                    'current_bytes': usages[-1] if usages else 0,
                    'peak_bytes': max(usages),
                    'mean_bytes': sum(usages) / len(usages)
                }
            else:
                memory_stats = {'count': 0}
            
            return {
                'session_id': self.session_id,
                'timestamp': time.time(),
                'events_by_type': dict(self._metrics['events_by_type']),
                'errors_by_type': dict(self._metrics['errors_by_type']),
                'performance': perf_stats,
                'memory': memory_stats,
                'safety_violations': len(self._metrics['safety_violations']),
                'total_events': sum(self._metrics['events_by_type'].values())
            }
    
    def flush_metrics(self, output_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Flush current metrics to file and return summary.
        
        Args:
            output_file: Optional path to save metrics summary
            
        Returns:
            Metrics summary dictionary
        """
        summary = self.get_metrics_summary()
        
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(summary, f, indent=2)
            
            print(f"Metrics flushed to: {output_path}")
        
        return summary


# Global logger instance
_default_logger: Optional[CRMLogger] = None


def get_logger(name: str = "crm") -> CRMLogger:
    """Get or create the default CRM logger."""
    global _default_logger
    
    if _default_logger is None:
        _default_logger = CRMLogger(
            name=name,
            output_file="artifacts/logs/crm_instrumentation.jsonl",
            console_output=True,
            min_level=LogLevel.INFO
        )
        
        # Print integration note about unified telemetry
        print("Note: CRM actions are now logged via unified telemetry system")
        print("  Main ledger: artifacts/metrics/crm_actions.jsonl")
        print("  Debug logs: artifacts/logs/crm_instrumentation.jsonl")
    
    return _default_logger


def configure_logger(output_file: str,
                    console_output: bool = True,
                    min_level: LogLevel = LogLevel.INFO) -> CRMLogger:
    """Configure the global CRM logger."""
    global _default_logger
    
    _default_logger = CRMLogger(
        name="crm",
        output_file=output_file,
        console_output=console_output,
        min_level=min_level
    )
    
    return _default_logger