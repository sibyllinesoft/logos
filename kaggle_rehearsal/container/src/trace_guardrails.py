#!/usr/bin/env python3
"""
Comprehensive Trace Guardrails System

This module provides comprehensive validation and tamper detection for ARC trace files.
It implements multiple layers of validation, security checking, and runtime guardrails
to ensure trace integrity throughout the replay system.

Key Features:
- Multi-layer validation (schema, format, integrity)
- Tamper detection with cryptographic verification
- Runtime guardrails for trace playback
- Performance monitoring and bounds checking
- Security validation and file integrity
- Comprehensive error reporting and logging

Usage:
    from src.trace_guardrails import TraceGuardrailsSystem
    
    guardrails = TraceGuardrailsSystem()
    result = guardrails.validate_trace_file("trace.json")
    
    if result.is_valid:
        print("✅ Trace is valid and secure")
    else:
        print("❌ Validation failed:", result.errors)
"""

import json
import hashlib
import time
import logging
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union, Set
from dataclasses import dataclass, field
from enum import Enum
import threading
from contextlib import contextmanager
import psutil


class ValidationLevel(Enum):
    """Validation level for different use cases."""
    BASIC = "basic"           # Schema and structure only
    STANDARD = "standard"     # Basic + format validation
    COMPREHENSIVE = "comprehensive"  # Standard + integrity checks
    SECURITY = "security"     # All validations + security checks


class TamperStatus(Enum):
    """Tamper detection status."""
    VALID = "valid"           # Hash matches, no tampering
    TAMPERED = "tampered"     # Hash mismatch detected
    UNKNOWN = "unknown"       # Unable to verify (missing hash)
    ERROR = "error"          # Error during verification


@dataclass
class ValidationError:
    """Individual validation error."""
    code: str
    message: str
    severity: str = "error"  # "error", "warning", "info"
    location: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


@dataclass
class SecurityMetrics:
    """Security-related metrics."""
    file_hash: Optional[str] = None
    manifest_hash: Optional[str] = None
    tamper_status: TamperStatus = TamperStatus.UNKNOWN
    hash_computation_time: float = 0.0
    file_size_bytes: int = 0
    permissions_valid: bool = False
    path_traversal_safe: bool = False


@dataclass
class PerformanceMetrics:
    """Performance and resource metrics."""
    validation_time_ms: float = 0.0
    memory_usage_mb: float = 0.0
    event_count: int = 0
    max_timestamp: int = 0
    grid_operations: int = 0
    timeline_density: float = 0.0  # events per tick


@dataclass
class ValidationResult:
    """Comprehensive validation result."""
    filepath: str
    is_valid: bool = False
    validation_level: ValidationLevel = ValidationLevel.BASIC
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    security: SecurityMetrics = field(default_factory=SecurityMetrics)
    performance: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    trace_metadata: Dict[str, Any] = field(default_factory=dict)
    validated_at: float = field(default_factory=time.time)
    
    def add_error(self, code: str, message: str, location: str = None, context: Dict[str, Any] = None):
        """Add validation error."""
        self.errors.append(ValidationError(code, message, "error", location, context))
        self.is_valid = False
    
    def add_warning(self, code: str, message: str, location: str = None, context: Dict[str, Any] = None):
        """Add validation warning."""
        self.warnings.append(ValidationError(code, message, "warning", location, context))
    
    def has_tampering(self) -> bool:
        """Check if trace has been tampered with."""
        return self.security.tamper_status == TamperStatus.TAMPERED
    
    def get_summary(self) -> str:
        """Get validation summary."""
        status = "✅ VALID" if self.is_valid else "❌ INVALID"
        tamper = ""
        if self.security.tamper_status == TamperStatus.TAMPERED:
            tamper = " 🚨 TAMPERED"
        elif self.security.tamper_status == TamperStatus.VALID:
            tamper = " 🔒 SECURE"
        
        return f"{status}{tamper} ({len(self.errors)} errors, {len(self.warnings)} warnings)"


class TraceValidator:
    """Core trace validation engine."""
    
    # Schema constants
    REQUIRED_VERSION = "arc-replay/1.0"
    ALLOWED_EVENT_TYPES = {
        "initGrid", "gridPatch", "commit", "hypothesis", 
        "voi", "memory", "crm", "safety"
    }
    REQUIRED_META_FIELDS = {
        "task_id", "seed", "grid_w", "grid_h", "palette", 
        "duration_ticks", "gc_threshold", "sha256", "build"
    }
    REQUIRED_BUILD_FIELDS = {"kernel", "configs", "scripts"}
    
    # Validation limits
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    MAX_EVENTS = 100000
    MAX_GRID_SIZE = 30
    MAX_PALETTE_SIZE = 20
    MAX_DURATION_TICKS = 1000000
    
    def validate_schema_structure(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate basic schema structure."""
        if not isinstance(data, dict):
            result.add_error("SCHEMA_ROOT_TYPE", "Root must be a JSON object")
            return
            
        required_fields = {"version", "meta", "timeline"}
        for field in required_fields:
            if field not in data:
                result.add_error("SCHEMA_MISSING_FIELD", f"Missing required field: {field}", field)
    
    def validate_version(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate version field."""
        version = data.get("version")
        if version != self.REQUIRED_VERSION:
            result.add_error(
                "VERSION_MISMATCH", 
                f"Invalid version: expected '{self.REQUIRED_VERSION}', got '{version}'",
                "version",
                {"expected": self.REQUIRED_VERSION, "actual": version}
            )
    
    def validate_meta_fields(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate meta section fields."""
        meta = data.get("meta", {})
        if not isinstance(meta, dict):
            result.add_error("META_TYPE", "meta must be an object", "meta")
            return
        
        # Store metadata for later use
        result.trace_metadata = dict(meta)
        
        # Check required meta fields
        for field in self.REQUIRED_META_FIELDS:
            if field not in meta:
                result.add_error("META_MISSING_FIELD", f"Missing required meta field: {field}", f"meta.{field}")
        
        # Validate build section
        build = meta.get("build", {})
        if not isinstance(build, dict):
            result.add_error("BUILD_TYPE", "meta.build must be an object", "meta.build")
        else:
            for field in self.REQUIRED_BUILD_FIELDS:
                if field not in build:
                    result.add_error("BUILD_MISSING_FIELD", f"Missing required build field: {field}", f"meta.build.{field}")
        
        # Validate field types and bounds
        self._validate_meta_types_and_bounds(meta, result)
    
    def _validate_meta_types_and_bounds(self, meta: Dict[str, Any], result: ValidationResult) -> None:
        """Validate meta field types and bounds."""
        # Integer fields with bounds
        int_fields = {
            "seed": (0, 2**32),
            "grid_w": (1, self.MAX_GRID_SIZE),
            "grid_h": (1, self.MAX_GRID_SIZE),
            "duration_ticks": (0, self.MAX_DURATION_TICKS),
            "gc_threshold": (1, self.MAX_DURATION_TICKS)
        }
        
        for field, (min_val, max_val) in int_fields.items():
            if field in meta:
                value = meta[field]
                if not isinstance(value, int):
                    result.add_error("META_TYPE", f"meta.{field} must be an integer", f"meta.{field}")
                elif not (min_val <= value <= max_val):
                    result.add_error(
                        "META_BOUNDS", 
                        f"meta.{field} value {value} out of bounds [{min_val}, {max_val}]",
                        f"meta.{field}",
                        {"value": value, "min": min_val, "max": max_val}
                    )
        
        # Palette validation
        if "palette" in meta:
            palette = meta["palette"]
            if not isinstance(palette, list):
                result.add_error("PALETTE_TYPE", "meta.palette must be an array", "meta.palette")
            elif len(palette) > self.MAX_PALETTE_SIZE:
                result.add_error(
                    "PALETTE_SIZE", 
                    f"Palette too large: {len(palette)} colors (max {self.MAX_PALETTE_SIZE})",
                    "meta.palette"
                )
            elif not all(isinstance(c, int) and 0 <= c <= 9 for c in palette):
                result.add_error("PALETTE_VALUES", "Palette must contain integers 0-9 only", "meta.palette")
    
    def validate_timeline_structure(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate timeline structure."""
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list):
            result.add_error("TIMELINE_TYPE", "timeline must be an array", "timeline")
            return
            
        if len(timeline) == 0:
            result.add_error("TIMELINE_EMPTY", "timeline cannot be empty", "timeline")
            return
        
        if len(timeline) > self.MAX_EVENTS:
            result.add_error(
                "TIMELINE_TOO_LONG", 
                f"Timeline too long: {len(timeline)} events (max {self.MAX_EVENTS})",
                "timeline"
            )
        
        result.performance.event_count = len(timeline)
    
    def validate_monotonic_time(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate monotonic time progression."""
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list):
            return
        
        prev_t = -1
        max_t = 0
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                result.add_error("EVENT_TYPE", f"Event {i} is not an object", f"timeline[{i}]")
                continue
            
            if "t" not in event:
                result.add_error("EVENT_MISSING_T", f"Event {i} missing 't' field", f"timeline[{i}].t")
                continue
            
            t = event["t"]
            if not isinstance(t, int):
                result.add_error(
                    "EVENT_T_TYPE", 
                    f"Event {i} 't' field must be integer, got {type(t).__name__}",
                    f"timeline[{i}].t"
                )
                continue
            
            if t <= prev_t:
                result.add_error(
                    "TIME_NOT_MONOTONIC", 
                    f"Event {i} time {t} not monotonically increasing (prev: {prev_t})",
                    f"timeline[{i}].t",
                    {"current_t": t, "previous_t": prev_t, "event_index": i}
                )
            
            prev_t = t
            max_t = max(max_t, t)
        
        result.performance.max_timestamp = max_t
        if len(timeline) > 0:
            result.performance.timeline_density = len(timeline) / max(max_t, 1)
    
    def validate_init_grid(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate initGrid@t=0 requirement."""
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list) or len(timeline) == 0:
            return
        
        first_event = timeline[0]
        if not isinstance(first_event, dict):
            return
        
        if first_event.get("t") != 0:
            result.add_error("INIT_GRID_TIME", "First event must be at t=0", "timeline[0].t")
        
        if first_event.get("op") != "initGrid":
            result.add_error("INIT_GRID_OP", "First event must be initGrid operation", "timeline[0].op")
        
        if "grid" not in first_event:
            result.add_error("INIT_GRID_MISSING", "initGrid event missing grid field", "timeline[0].grid")
    
    def validate_color_bounds(self, data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate color palette bounds."""
        meta = data.get("meta", {})
        palette = meta.get("palette", [])
        if not isinstance(palette, list):
            return
        
        palette_size = len(palette)
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
            
            op = event.get("op")
            
            # Validate grid events
            if op in ["initGrid", "commit"]:
                self._validate_grid_colors(event.get("grid", []), palette_size, f"timeline[{i}]", result)
            
            # Validate patch events  
            elif op == "gridPatch":
                patch = event.get("patch", [])
                if isinstance(patch, list):
                    for j, entry in enumerate(patch):
                        if isinstance(entry, list) and len(entry) >= 3:
                            color_idx = entry[2]
                            if isinstance(color_idx, int) and not (0 <= color_idx < palette_size):
                                result.add_error(
                                    "COLOR_OUT_OF_BOUNDS",
                                    f"Event {i} patch[{j}] color {color_idx} out of palette bounds [0, {palette_size-1}]",
                                    f"timeline[{i}].patch[{j}][2]",
                                    {"color_index": color_idx, "palette_size": palette_size}
                                )
    
    def _validate_grid_colors(self, grid: List[List[int]], palette_size: int, location: str, result: ValidationResult) -> None:
        """Validate colors in a grid."""
        if not isinstance(grid, list):
            return
        
        for row_idx, row in enumerate(grid):
            if isinstance(row, list):
                for col_idx, color in enumerate(row):
                    if isinstance(color, int) and not (0 <= color < palette_size):
                        result.add_error(
                            "GRID_COLOR_OUT_OF_BOUNDS",
                            f"Grid[{row_idx}][{col_idx}] color {color} out of palette bounds [0, {palette_size-1}]",
                            f"{location}.grid[{row_idx}][{col_idx}]",
                            {"color_index": color, "palette_size": palette_size}
                        )


class TamperDetector:
    """Tamper detection and file integrity validation."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__ + ".TamperDetector")
    
    def validate_file_integrity(self, filepath: str, trace_data: Dict[str, Any], result: ValidationResult) -> None:
        """Validate file integrity and detect tampering."""
        start_time = time.time()
        
        try:
            # Basic file security checks
            self._validate_file_security(filepath, result)
            
            # Hash-based tamper detection
            stored_hash = trace_data.get("meta", {}).get("sha256")
            if stored_hash:
                computed_hash = self._compute_canonical_hash(trace_data)
                
                if stored_hash == computed_hash:
                    result.security.tamper_status = TamperStatus.VALID
                else:
                    result.security.tamper_status = TamperStatus.TAMPERED
                    result.add_error(
                        "TAMPER_DETECTED",
                        f"File has been tampered with - SHA-256 hash mismatch",
                        "meta.sha256",
                        {"stored": stored_hash, "computed": computed_hash}
                    )
                
                result.security.file_hash = computed_hash
                result.security.manifest_hash = stored_hash
            else:
                result.security.tamper_status = TamperStatus.UNKNOWN
                result.add_warning("HASH_MISSING", "No SHA-256 hash found for integrity verification", "meta.sha256")
            
            # File size validation
            file_size = os.path.getsize(filepath)
            result.security.file_size_bytes = file_size
            
            if file_size > TraceValidator.MAX_FILE_SIZE:
                result.add_error(
                    "FILE_TOO_LARGE",
                    f"File size {file_size} bytes exceeds maximum {TraceValidator.MAX_FILE_SIZE} bytes",
                    None,
                    {"file_size": file_size, "max_size": TraceValidator.MAX_FILE_SIZE}
                )
        
        except Exception as e:
            result.security.tamper_status = TamperStatus.ERROR
            result.add_error("INTEGRITY_CHECK_FAILED", f"Integrity validation failed: {str(e)}", None)
            self.logger.error(f"Integrity check failed for {filepath}: {e}")
        
        result.security.hash_computation_time = time.time() - start_time
    
    def _validate_file_security(self, filepath: str, result: ValidationResult) -> None:
        """Validate file security properties."""
        try:
            path = Path(filepath).resolve()
            
            # Check for path traversal attempts
            if ".." in str(path) or str(path).startswith("~"):
                result.add_error("PATH_TRAVERSAL", "Potential path traversal detected", None)
            else:
                result.security.path_traversal_safe = True
            
            # Check file permissions
            if path.exists():
                stat = path.stat()
                # Check if file is readable but not writable by others
                result.security.permissions_valid = (stat.st_mode & 0o022) == 0
                if not result.security.permissions_valid:
                    result.add_warning("INSECURE_PERMISSIONS", "File has insecure permissions", None)
        
        except Exception as e:
            result.add_warning("SECURITY_CHECK_FAILED", f"Security validation failed: {str(e)}", None)
    
    def _compute_canonical_hash(self, data: Dict[str, Any]) -> str:
        """Compute canonical SHA-256 hash."""
        # Create copy without hash field
        data_copy = dict(data)
        if "meta" in data_copy and isinstance(data_copy["meta"], dict):
            meta_copy = dict(data_copy["meta"])
            meta_copy.pop("sha256", None)
            data_copy["meta"] = meta_copy
        
        # Serialize with sorted keys
        json_str = json.dumps(data_copy, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(json_str.encode('utf-8')).hexdigest()


class RuntimeGuardrails:
    """Runtime monitoring and performance guardrails."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__ + ".RuntimeGuardrails")
        self._active_validations = set()
        self._validation_lock = threading.Lock()
    
    @contextmanager
    def monitor_validation(self, filepath: str, result: ValidationResult):
        """Context manager for validation monitoring."""
        validation_id = f"{filepath}:{int(time.time())}"
        
        with self._validation_lock:
            self._active_validations.add(validation_id)
        
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            yield
        finally:
            # Record performance metrics
            result.performance.validation_time_ms = (time.time() - start_time) * 1000
            result.performance.memory_usage_mb = max(0, self._get_memory_usage() - start_memory)
            
            with self._validation_lock:
                self._active_validations.discard(validation_id)
    
    def validate_performance_bounds(self, result: ValidationResult) -> None:
        """Validate performance is within acceptable bounds."""
        perf = result.performance
        
        # Validation time bounds
        if perf.validation_time_ms > 30000:  # 30 seconds
            result.add_warning(
                "SLOW_VALIDATION",
                f"Validation took {perf.validation_time_ms:.0f}ms (>30s threshold)",
                None,
                {"validation_time_ms": perf.validation_time_ms}
            )
        
        # Memory usage bounds  
        if perf.memory_usage_mb > 1000:  # 1GB
            result.add_warning(
                "HIGH_MEMORY_USAGE",
                f"Validation used {perf.memory_usage_mb:.1f}MB memory (>1GB threshold)",
                None,
                {"memory_usage_mb": perf.memory_usage_mb}
            )
        
        # Timeline density analysis
        if perf.timeline_density > 100:  # More than 100 events per tick
            result.add_warning(
                "HIGH_TIMELINE_DENSITY",
                f"Very dense timeline: {perf.timeline_density:.1f} events/tick",
                None,
                {"timeline_density": perf.timeline_density}
            )
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except:
            return 0.0
    
    def get_active_validation_count(self) -> int:
        """Get number of active validations."""
        with self._validation_lock:
            return len(self._active_validations)


class TraceGuardrailsSystem:
    """Main trace guardrails system coordinating all validation components."""
    
    def __init__(self, validation_level: ValidationLevel = ValidationLevel.COMPREHENSIVE):
        self.validation_level = validation_level
        self.validator = TraceValidator()
        self.tamper_detector = TamperDetector()
        self.runtime_guardrails = RuntimeGuardrails()
        self.logger = logging.getLogger(__name__ + ".TraceGuardrailsSystem")
        
        # Configure logging if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def validate_trace_file(self, filepath: str, validation_level: Optional[ValidationLevel] = None) -> ValidationResult:
        """Validate a trace file with comprehensive guardrails."""
        level = validation_level or self.validation_level
        result = ValidationResult(filepath=filepath, validation_level=level)
        
        try:
            with self.runtime_guardrails.monitor_validation(filepath, result):
                # Load and parse JSON
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        trace_data = json.load(f)
                except FileNotFoundError:
                    result.add_error("FILE_NOT_FOUND", f"File not found: {filepath}")
                    return result
                except PermissionError:
                    result.add_error("PERMISSION_DENIED", f"Permission denied: {filepath}")
                    return result
                except json.JSONDecodeError as e:
                    result.add_error("INVALID_JSON", f"Invalid JSON: {str(e)}")
                    return result
                
                # Basic validation (always performed)
                if level.value in [ValidationLevel.BASIC.value, ValidationLevel.STANDARD.value, 
                                   ValidationLevel.COMPREHENSIVE.value, ValidationLevel.SECURITY.value]:
                    self.validator.validate_schema_structure(trace_data, result)
                    self.validator.validate_version(trace_data, result)
                    self.validator.validate_meta_fields(trace_data, result)
                    self.validator.validate_timeline_structure(trace_data, result)
                
                # Standard validation
                if level.value in [ValidationLevel.STANDARD.value, ValidationLevel.COMPREHENSIVE.value, 
                                   ValidationLevel.SECURITY.value]:
                    self.validator.validate_monotonic_time(trace_data, result)
                    self.validator.validate_init_grid(trace_data, result)
                    self.validator.validate_color_bounds(trace_data, result)
                
                # Comprehensive validation
                if level.value in [ValidationLevel.COMPREHENSIVE.value, ValidationLevel.SECURITY.value]:
                    self._validate_comprehensive_format(trace_data, result)
                
                # Security validation
                if level.value == ValidationLevel.SECURITY.value:
                    self.tamper_detector.validate_file_integrity(filepath, trace_data, result)
                
                # Performance bounds checking
                self.runtime_guardrails.validate_performance_bounds(result)
                
                # Final validation status
                result.is_valid = len(result.errors) == 0
        
        except Exception as e:
            result.add_error("VALIDATION_SYSTEM_ERROR", f"Validation system error: {str(e)}")
            self.logger.error(f"Validation system error for {filepath}: {e}", exc_info=True)
        
        return result
    
    def _validate_comprehensive_format(self, trace_data: Dict[str, Any], result: ValidationResult) -> None:
        """Perform comprehensive format validation."""
        # Duration matching
        meta = trace_data.get("meta", {})
        timeline = trace_data.get("timeline", [])
        
        if isinstance(timeline, list) and len(timeline) > 0:
            duration_ticks = meta.get("duration_ticks")
            max_t = max((event.get("t", 0) for event in timeline if isinstance(event, dict)), default=0)
            
            if duration_ticks != max_t:
                result.add_error(
                    "DURATION_MISMATCH",
                    f"meta.duration_ticks ({duration_ticks}) != max timeline t ({max_t})",
                    "meta.duration_ticks",
                    {"meta_duration": duration_ticks, "timeline_max": max_t}
                )
        
        # Event type validation
        for i, event in enumerate(timeline):
            if isinstance(event, dict):
                op = event.get("op")
                if op not in self.validator.ALLOWED_EVENT_TYPES:
                    result.add_error(
                        "INVALID_EVENT_TYPE",
                        f"Event {i} has invalid operation: {op}",
                        f"timeline[{i}].op",
                        {"operation": op, "allowed": list(self.validator.ALLOWED_EVENT_TYPES)}
                    )
    
    def validate_trace_data(self, trace_data: Dict[str, Any], filepath: str = "<memory>") -> ValidationResult:
        """Validate trace data already loaded into memory."""
        level = self.validation_level
        result = ValidationResult(filepath=filepath, validation_level=level)
        
        try:
            start_time = time.time()
            
            # Stage 1: Schema and structure validation (all levels)
            self.validator.validate_schema_structure(trace_data, result)
            self.validator.validate_version(trace_data, result)
            self.validator.validate_meta_fields(trace_data, result)
            
            if level in [ValidationLevel.STANDARD, ValidationLevel.COMPREHENSIVE, ValidationLevel.SECURITY]:
                # Stage 2: Timeline and format validation
                self.validator.validate_timeline_structure(trace_data, result)
                self.validator.validate_monotonic_time(trace_data, result)
                self.validator.validate_grid_bounds(trace_data, result)
                self.validator.validate_palette_usage(trace_data, result)
                
            if level in [ValidationLevel.COMPREHENSIVE, ValidationLevel.SECURITY]:
                # Stage 3: Integrity and performance validation
                self.validator.validate_event_consistency(trace_data, result)
                self.validator.validate_commit_state(trace_data, result)
                
            if level == ValidationLevel.SECURITY:
                # Stage 4: Security validation
                security_metrics = self.tamper_detector.verify_trace_integrity(trace_data, filepath)
                result.security = security_metrics
                
                if security_metrics.tamper_status == TamperStatus.TAMPERED:
                    result.add_error("SECURITY", "Trace file has been tampered with", context={
                        "expected_hash": security_metrics.manifest_hash,
                        "actual_hash": security_metrics.file_hash
                    })
                
            # Calculate performance metrics
            validation_time = (time.time() - start_time) * 1000
            result.performance.validation_time_ms = validation_time
            
            if 'timeline' in trace_data:
                result.performance.event_count = len(trace_data['timeline'])
                if result.performance.event_count > 0:
                    timestamps = [event.get('t', 0) for event in trace_data['timeline']]
                    result.performance.max_timestamp = max(timestamps)
                    result.performance.timeline_density = result.performance.event_count / max(result.performance.max_timestamp, 1)
            
            # Set valid if no errors
            result.is_valid = len(result.errors) == 0
            
            return result
            
        except Exception as e:
            result.add_error("SYSTEM", f"Validation failed: {str(e)}")
            return result
    
    def validate_manifest(self, manifest_path: str) -> Dict[str, ValidationResult]:
        """Validate all traces referenced in a manifest file."""
        results = {}
        
        try:
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            
            traces = manifest.get("traces", [])
            manifest_dir = Path(manifest_path).parent
            
            for trace_info in traces:
                if isinstance(trace_info, dict) and "file" in trace_info:
                    trace_path = manifest_dir / trace_info["file"]
                    results[trace_info["file"]] = self.validate_trace_file(str(trace_path))
        
        except Exception as e:
            self.logger.error(f"Failed to validate manifest {manifest_path}: {e}")
        
        return results
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status."""
        return {
            "validation_level": self.validation_level.value,
            "active_validations": self.runtime_guardrails.get_active_validation_count(),
            "logger_level": self.logger.level,
            "version": "1.0.0"
        }


# Convenience functions for common operations
def validate_trace(filepath: str, validation_level: ValidationLevel = ValidationLevel.COMPREHENSIVE) -> ValidationResult:
    """Validate a single trace file."""
    system = TraceGuardrailsSystem(validation_level)
    return system.validate_trace_file(filepath)


def quick_validate(filepath: str) -> bool:
    """Quick validation check - returns True if valid."""
    result = validate_trace(filepath, ValidationLevel.BASIC)
    return result.is_valid


def security_validate(filepath: str) -> ValidationResult:
    """Full security validation including tamper detection."""
    return validate_trace(filepath, ValidationLevel.SECURITY)


def batch_validate(filepaths: List[str], validation_level: ValidationLevel = ValidationLevel.COMPREHENSIVE) -> Dict[str, ValidationResult]:
    """Validate multiple trace files."""
    system = TraceGuardrailsSystem(validation_level)
    results = {}
    
    for filepath in filepaths:
        results[filepath] = system.validate_trace_file(filepath)
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python trace_guardrails.py <trace_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    result = security_validate(filepath)
    
    print(result.get_summary())
    
    if not result.is_valid:
        print("\nErrors:")
        for error in result.errors:
            print(f"  {error.code}: {error.message}")
    
    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  {warning.code}: {warning.message}")
    
    sys.exit(0 if result.is_valid else 1)