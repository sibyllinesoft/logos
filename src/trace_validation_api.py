#!/usr/bin/env python3
"""
Trace Validation API & Integration Components

This module provides API endpoints and integration components for the trace guardrails system.
It exposes HTTP/REST interfaces, batch processing capabilities, and integration hooks
for external systems to validate traces and monitor playback.

Key Features:
- RESTful API for trace validation
- Batch processing endpoints
- WebSocket streaming for real-time monitoring
- Integration with existing replay system
- Configurable validation pipelines
- Caching and performance optimization
- Comprehensive logging and metrics

Usage:
    from src.trace_validation_api import TraceValidationAPI, APIConfig
    
    # Start API server
    api = TraceValidationAPI()
    api.run(host="0.0.0.0", port=8080)
    
    # Or integrate with Flask app
    app = api.create_flask_app()
"""

import json
import time
import logging
import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, asdict
from functools import wraps, lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
import weakref

try:
    from flask import Flask, request, jsonify, Response, stream_template
    from flask_cors import CORS
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    from werkzeug.exceptions import BadRequest, NotFound, TooManyRequests
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    # Create dummy Flask class for type hints
    Flask = None
    print("Warning: Flask not available. Web API functionality disabled.")

from trace_guardrails import (
    TraceGuardrailsSystem, ValidationLevel, ValidationResult, 
    TamperStatus, SecurityMetrics, PerformanceMetrics
)
from trace_playback_guardrails import (
    PlaybackGuardrails, PlaybackConfig, PlaybackMonitor, AlertLevel
)


@dataclass
class APIConfig:
    """API configuration."""
    # Server settings
    host: str = "127.0.0.1"
    port: int = 8080
    debug: bool = False
    
    # Performance settings
    max_file_size_mb: float = 50.0
    max_concurrent_validations: int = 10
    validation_timeout_sec: float = 60.0
    cache_size: int = 1000
    cache_ttl_sec: float = 3600.0
    
    # Rate limiting
    enable_rate_limiting: bool = True
    rate_limit_per_minute: int = 100
    rate_limit_per_hour: int = 1000
    
    # Security settings
    enable_cors: bool = True
    allowed_origins: List[str] = None
    require_api_key: bool = False
    api_keys: List[str] = None
    
    # Validation settings
    default_validation_level: ValidationLevel = ValidationLevel.COMPREHENSIVE
    enable_batch_processing: bool = True
    batch_size_limit: int = 100
    
    # Monitoring settings
    enable_metrics: bool = True
    metrics_retention_hours: int = 24


class ValidationCache:
    """LRU cache for validation results."""
    
    def __init__(self, max_size: int = 1000, ttl_sec: float = 3600.0):
        self.max_size = max_size
        self.ttl_sec = ttl_sec
        self._cache: Dict[str, Tuple[ValidationResult, float]] = {}
        self._access_times: Dict[str, float] = {}
        self._lock = threading.Lock()
    
    def get(self, cache_key: str) -> Optional[ValidationResult]:
        """Get cached validation result."""
        with self._lock:
            if cache_key in self._cache:
                result, cache_time = self._cache[cache_key]
                
                # Check TTL
                if time.time() - cache_time <= self.ttl_sec:
                    self._access_times[cache_key] = time.time()
                    return result
                else:
                    # Expired, remove
                    del self._cache[cache_key]
                    del self._access_times[cache_key]
            
            return None
    
    def put(self, cache_key: str, result: ValidationResult) -> None:
        """Cache validation result."""
        with self._lock:
            current_time = time.time()
            
            # Evict oldest if at capacity
            if len(self._cache) >= self.max_size:
                oldest_key = min(self._access_times.keys(), key=lambda k: self._access_times[k])
                del self._cache[oldest_key]
                del self._access_times[oldest_key]
            
            self._cache[cache_key] = (result, current_time)
            self._access_times[cache_key] = current_time
    
    def clear(self) -> None:
        """Clear cache."""
        with self._lock:
            self._cache.clear()
            self._access_times.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "hit_ratio": getattr(self, '_hit_count', 0) / max(getattr(self, '_total_requests', 1), 1),
                "oldest_entry_age": time.time() - min(self._access_times.values()) if self._access_times else 0
            }


class APIMetrics:
    """API usage metrics."""
    
    def __init__(self, retention_hours: int = 24):
        self.retention_hours = retention_hours
        self.requests: List[Dict[str, Any]] = []
        self.validations: List[Dict[str, Any]] = []
        self.errors: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
    
    def record_request(self, endpoint: str, method: str, status_code: int, duration_ms: float) -> None:
        """Record API request."""
        with self._lock:
            self.requests.append({
                "timestamp": time.time(),
                "endpoint": endpoint,
                "method": method,
                "status_code": status_code,
                "duration_ms": duration_ms
            })
            self._cleanup_old_entries()
    
    def record_validation(self, filepath: str, validation_level: str, is_valid: bool, 
                         duration_ms: float, error_count: int, warning_count: int) -> None:
        """Record validation operation."""
        with self._lock:
            self.validations.append({
                "timestamp": time.time(),
                "filepath": filepath,
                "validation_level": validation_level,
                "is_valid": is_valid,
                "duration_ms": duration_ms,
                "error_count": error_count,
                "warning_count": warning_count
            })
            self._cleanup_old_entries()
    
    def record_error(self, error_type: str, message: str, context: Dict[str, Any] = None) -> None:
        """Record error."""
        with self._lock:
            self.errors.append({
                "timestamp": time.time(),
                "error_type": error_type,
                "message": message,
                "context": context or {}
            })
            self._cleanup_old_entries()
    
    def _cleanup_old_entries(self) -> None:
        """Remove old entries outside retention window."""
        cutoff_time = time.time() - (self.retention_hours * 3600)
        
        self.requests = [r for r in self.requests if r["timestamp"] > cutoff_time]
        self.validations = [v for v in self.validations if v["timestamp"] > cutoff_time]
        self.errors = [e for e in self.errors if e["timestamp"] > cutoff_time]
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        with self._lock:
            now = time.time()
            hour_ago = now - 3600
            
            recent_requests = [r for r in self.requests if r["timestamp"] > hour_ago]
            recent_validations = [v for v in self.validations if v["timestamp"] > hour_ago]
            recent_errors = [e for e in self.errors if e["timestamp"] > hour_ago]
            
            return {
                "total_requests": len(self.requests),
                "recent_requests_per_hour": len(recent_requests),
                "total_validations": len(self.validations),
                "recent_validations_per_hour": len(recent_validations),
                "total_errors": len(self.errors),
                "recent_errors_per_hour": len(recent_errors),
                "average_validation_time_ms": sum(v["duration_ms"] for v in self.validations) / max(len(self.validations), 1),
                "success_rate": sum(1 for v in self.validations if v["is_valid"]) / max(len(self.validations), 1),
                "error_rate": len(recent_errors) / max(len(recent_requests), 1)
            }


class TraceValidationAPI:
    """Main trace validation API."""
    
    def __init__(self, config: Optional[APIConfig] = None):
        if not FLASK_AVAILABLE:
            raise ImportError("Flask is required for API functionality")
        
        self.config = config or APIConfig()
        self.guardrails_system = TraceGuardrailsSystem(self.config.default_validation_level)
        self.playback_guardrails = PlaybackGuardrails()
        
        # Initialize components
        self.cache = ValidationCache(self.config.cache_size, self.config.cache_ttl_sec)
        self.metrics = APIMetrics(self.config.metrics_retention_hours) if self.config.enable_metrics else None
        self.executor = ThreadPoolExecutor(max_workers=self.config.max_concurrent_validations)
        
        # Logging
        self.logger = logging.getLogger(__name__ + ".TraceValidationAPI")
        
        # Flask app
        self.app = None
    
    def create_flask_app(self) -> Optional[Any]:
        """Create and configure Flask application."""
        if not FLASK_AVAILABLE:
            raise ImportError("Flask is not available. Please install Flask to use the web API.")
        
        app = Flask(__name__)
        
        # Configure CORS
        if self.config.enable_cors:
            origins = self.config.allowed_origins or ["*"]
            CORS(app, origins=origins)
        
        # Configure rate limiting
        if self.config.enable_rate_limiting:
            limiter = Limiter(
                app,
                key_func=get_remote_address,
                default_limits=[f"{self.config.rate_limit_per_minute}/minute", 
                               f"{self.config.rate_limit_per_hour}/hour"]
            )
        
        # Middleware
        @app.before_request
        def before_request():
            """Request preprocessing."""
            request.start_time = time.time()
            
            # API key validation
            if self.config.require_api_key:
                api_key = request.headers.get("X-API-Key")
                if not api_key or api_key not in (self.config.api_keys or []):
                    return jsonify({"error": "Invalid or missing API key"}), 401
        
        @app.after_request
        def after_request(response):
            """Request postprocessing."""
            if self.metrics and hasattr(request, 'start_time'):
                duration = (time.time() - request.start_time) * 1000
                self.metrics.record_request(
                    request.endpoint or "unknown",
                    request.method,
                    response.status_code,
                    duration
                )
            return response
        
        # Error handlers
        @app.errorhandler(BadRequest)
        def handle_bad_request(e):
            if self.metrics:
                self.metrics.record_error("BAD_REQUEST", str(e))
            return jsonify({"error": "Bad request", "message": str(e)}), 400
        
        @app.errorhandler(NotFound)
        def handle_not_found(e):
            return jsonify({"error": "Not found", "message": str(e)}), 404
        
        @app.errorhandler(TooManyRequests)
        def handle_rate_limit(e):
            if self.metrics:
                self.metrics.record_error("RATE_LIMIT", str(e))
            return jsonify({"error": "Rate limit exceeded"}), 429
        
        @app.errorhandler(Exception)
        def handle_error(e):
            self.logger.error(f"Unhandled error: {e}", exc_info=True)
            if self.metrics:
                self.metrics.record_error("INTERNAL_ERROR", str(e))
            return jsonify({"error": "Internal server error"}), 500
        
        # Register routes
        self._register_routes(app)
        
        self.app = app
        return app
    
    def _register_routes(self, app: Flask) -> None:
        """Register API routes."""
        
        @app.route("/health", methods=["GET"])
        def health_check():
            """Health check endpoint."""
            return jsonify({
                "status": "healthy",
                "timestamp": time.time(),
                "version": "1.0.0",
                "active_validations": len(self.executor._threads) if hasattr(self.executor, '_threads') else 0
            })
        
        @app.route("/validate", methods=["POST"])
        def validate_trace():
            """Validate trace file or data."""
            try:
                # Parse request
                if request.is_json:
                    # Direct trace data
                    trace_data = request.get_json()
                    if not trace_data:
                        raise BadRequest("No trace data provided")
                    
                    # Create cache key
                    data_str = json.dumps(trace_data, sort_keys=True)
                    cache_key = hashlib.md5(data_str.encode()).hexdigest()
                    filepath = f"<data:{cache_key[:8]}>"
                else:
                    # File upload
                    if 'file' not in request.files:
                        raise BadRequest("No file provided")
                    
                    file = request.files['file']
                    if file.filename == '':
                        raise BadRequest("Empty filename")
                    
                    # Size check
                    file.seek(0, 2)  # Seek to end
                    size_mb = file.tell() / 1024 / 1024
                    file.seek(0)  # Reset
                    
                    if size_mb > self.config.max_file_size_mb:
                        raise BadRequest(f"File too large: {size_mb:.1f}MB > {self.config.max_file_size_mb}MB")
                    
                    # Parse JSON
                    try:
                        trace_data = json.load(file)
                        cache_key = hashlib.md5(file.read()).hexdigest()
                        filepath = file.filename
                        file.seek(0)
                    except json.JSONDecodeError as e:
                        raise BadRequest(f"Invalid JSON: {str(e)}")
                
                # Get validation level
                validation_level_str = request.args.get("level", self.config.default_validation_level.value)
                try:
                    validation_level = ValidationLevel(validation_level_str)
                except ValueError:
                    raise BadRequest(f"Invalid validation level: {validation_level_str}")
                
                # Check cache
                cached_result = self.cache.get(cache_key) if cache_key else None
                if cached_result and cached_result.validation_level == validation_level:
                    return self._format_validation_result(cached_result, from_cache=True)
                
                # Validate
                start_time = time.time()
                result = self.guardrails_system.validate_trace_data(trace_data, filepath)
                duration_ms = (time.time() - start_time) * 1000
                
                # Cache result
                if cache_key:
                    self.cache.put(cache_key, result)
                
                # Record metrics
                if self.metrics:
                    self.metrics.record_validation(
                        filepath, validation_level.value, result.is_valid,
                        duration_ms, len(result.errors), len(result.warnings)
                    )
                
                return self._format_validation_result(result)
                
            except BadRequest:
                raise
            except Exception as e:
                self.logger.error(f"Validation error: {e}", exc_info=True)
                if self.metrics:
                    self.metrics.record_error("VALIDATION_ERROR", str(e))
                return jsonify({"error": "Validation failed", "message": str(e)}), 500
        
        @app.route("/validate/batch", methods=["POST"])
        def validate_batch():
            """Validate multiple traces."""
            if not self.config.enable_batch_processing:
                return jsonify({"error": "Batch processing disabled"}), 403
            
            try:
                data = request.get_json()
                if not data or "traces" not in data:
                    raise BadRequest("No traces provided")
                
                traces = data["traces"]
                if len(traces) > self.config.batch_size_limit:
                    raise BadRequest(f"Batch size {len(traces)} > limit {self.config.batch_size_limit}")
                
                # Process in parallel
                futures = {}
                for i, trace_info in enumerate(traces):
                    if isinstance(trace_info, str):
                        # File path
                        future = self.executor.submit(self.guardrails_system.validate_trace_file, trace_info)
                    elif isinstance(trace_info, dict):
                        # Direct data
                        future = self.executor.submit(self.guardrails_system.validate_trace_data, trace_info, f"<batch:{i}>")
                    else:
                        continue
                    
                    futures[future] = i
                
                # Collect results
                results = {}
                for future in as_completed(futures, timeout=self.config.validation_timeout_sec):
                    index = futures[future]
                    try:
                        result = future.result()
                        results[index] = self._format_validation_result(result)
                    except Exception as e:
                        results[index] = {"error": str(e)}
                
                return jsonify({
                    "results": results,
                    "summary": {
                        "total": len(traces),
                        "processed": len(results),
                        "valid": len([r for r in results.values() if r.get("is_valid", False)]),
                        "failed": len([r for r in results.values() if "error" in r])
                    }
                })
                
            except Exception as e:
                self.logger.error(f"Batch validation error: {e}", exc_info=True)
                return jsonify({"error": "Batch validation failed", "message": str(e)}), 500
        
        @app.route("/validate/manifest", methods=["POST"])
        def validate_manifest():
            """Validate all traces in a manifest."""
            try:
                if request.is_json:
                    manifest_data = request.get_json()
                    if not manifest_data:
                        raise BadRequest("No manifest data provided")
                    
                    # Process manifest in memory
                    traces = manifest_data.get("traces", [])
                    results = {}
                    
                    for trace_info in traces:
                        if "file" in trace_info and "trace_data" in trace_info:
                            filename = trace_info["file"]
                            result = self.guardrails_system.validate_trace_data(
                                trace_info["trace_data"], filename
                            )
                            results[filename] = self._format_validation_result(result)
                    
                else:
                    # File upload
                    if 'manifest' not in request.files:
                        raise BadRequest("No manifest file provided")
                    
                    file = request.files['manifest']
                    manifest_path = f"/tmp/manifest_{int(time.time())}.json"
                    file.save(manifest_path)
                    
                    try:
                        results = self.guardrails_system.validate_manifest(manifest_path)
                        results = {k: self._format_validation_result(v) for k, v in results.items()}
                    finally:
                        Path(manifest_path).unlink(missing_ok=True)
                
                # Summary stats
                total = len(results)
                valid = len([r for r in results.values() if r.get("is_valid", False)])
                tampered = len([r for r in results.values() if r.get("security", {}).get("tamper_status") == "tampered"])
                
                return jsonify({
                    "results": results,
                    "summary": {
                        "total_traces": total,
                        "valid_traces": valid,
                        "invalid_traces": total - valid,
                        "tampered_traces": tampered,
                        "validation_rate": valid / max(total, 1)
                    }
                })
                
            except Exception as e:
                self.logger.error(f"Manifest validation error: {e}", exc_info=True)
                return jsonify({"error": "Manifest validation failed", "message": str(e)}), 500
        
        @app.route("/playback/monitor", methods=["POST"])
        def monitor_playback():
            """Create playback monitor."""
            try:
                trace_data = request.get_json()
                if not trace_data:
                    raise BadRequest("No trace data provided")
                
                # Parse config
                config_data = request.args.get("config", "{}")
                config_dict = json.loads(config_data)
                config = PlaybackConfig(**config_dict)
                
                # Create monitor
                monitor_id = f"monitor_{int(time.time())}_{id(trace_data)}"
                
                # Start monitoring in background
                def run_monitor():
                    with self.playback_guardrails.monitor_playback(trace_data, monitor_id) as monitor:
                        # Process timeline
                        timeline = trace_data.get("timeline", [])
                        for event in timeline:
                            monitor.validate_event(event)
                            time.sleep(0.001)  # Simulate processing
                
                threading.Thread(target=run_monitor, daemon=True).start()
                
                return jsonify({
                    "monitor_id": monitor_id,
                    "status": "started",
                    "config": asdict(config)
                })
                
            except Exception as e:
                self.logger.error(f"Playback monitor error: {e}", exc_info=True)
                return jsonify({"error": "Failed to start playback monitor", "message": str(e)}), 500
        
        @app.route("/playback/status", methods=["GET"])
        def playback_status():
            """Get playback status for all monitors."""
            try:
                monitors = self.playback_guardrails.get_active_monitors()
                health = self.playback_guardrails.get_system_health()
                
                return jsonify({
                    "active_monitors": monitors,
                    "system_health": health,
                    "timestamp": time.time()
                })
                
            except Exception as e:
                self.logger.error(f"Playback status error: {e}", exc_info=True)
                return jsonify({"error": "Failed to get playback status", "message": str(e)}), 500
        
        @app.route("/metrics", methods=["GET"])
        def get_metrics():
            """Get API metrics and statistics."""
            if not self.metrics:
                return jsonify({"error": "Metrics disabled"}), 404
            
            try:
                summary = self.metrics.get_summary()
                cache_stats = self.cache.get_stats()
                system_status = self.guardrails_system.get_system_status()
                
                return jsonify({
                    "metrics": summary,
                    "cache": cache_stats,
                    "system": system_status,
                    "timestamp": time.time()
                })
                
            except Exception as e:
                self.logger.error(f"Metrics error: {e}", exc_info=True)
                return jsonify({"error": "Failed to get metrics", "message": str(e)}), 500
        
        @app.route("/cache/clear", methods=["POST"])
        def clear_cache():
            """Clear validation cache."""
            try:
                self.cache.clear()
                return jsonify({"message": "Cache cleared", "timestamp": time.time()})
            except Exception as e:
                return jsonify({"error": "Failed to clear cache", "message": str(e)}), 500
    
    def _format_validation_result(self, result: ValidationResult, from_cache: bool = False) -> Dict[str, Any]:
        """Format validation result for API response."""
        return {
            "filepath": result.filepath,
            "is_valid": result.is_valid,
            "validation_level": result.validation_level.value,
            "errors": [
                {
                    "code": e.code,
                    "message": e.message,
                    "severity": e.severity,
                    "location": e.location,
                    "context": e.context
                } for e in result.errors
            ],
            "warnings": [
                {
                    "code": w.code,
                    "message": w.message,
                    "severity": w.severity,
                    "location": w.location,
                    "context": w.context
                } for w in result.warnings
            ],
            "security": {
                "tamper_status": result.security.tamper_status.value,
                "file_hash": result.security.file_hash,
                "manifest_hash": result.security.manifest_hash,
                "file_size_bytes": result.security.file_size_bytes,
                "hash_computation_time": result.security.hash_computation_time,
                "permissions_valid": result.security.permissions_valid,
                "path_traversal_safe": result.security.path_traversal_safe
            },
            "performance": {
                "validation_time_ms": result.performance.validation_time_ms,
                "memory_usage_mb": result.performance.memory_usage_mb,
                "event_count": result.performance.event_count,
                "max_timestamp": result.performance.max_timestamp,
                "timeline_density": result.performance.timeline_density
            },
            "metadata": result.trace_metadata,
            "validated_at": result.validated_at,
            "from_cache": from_cache
        }
    
    def run(self, host: str = None, port: int = None, debug: bool = None) -> None:
        """Run the API server."""
        if not self.app:
            self.create_flask_app()
        
        self.app.run(
            host=host or self.config.host,
            port=port or self.config.port,
            debug=debug if debug is not None else self.config.debug,
            threaded=True
        )
    
    def shutdown(self) -> None:
        """Shutdown API and cleanup resources."""
        self.playback_guardrails.emergency_stop_all()
        self.executor.shutdown(wait=True)
        self.cache.clear()


# Integration helper functions
def create_api_server(config: Optional[APIConfig] = None) -> TraceValidationAPI:
    """Create API server with default configuration."""
    return TraceValidationAPI(config)


def validate_via_api(trace_data: Dict[str, Any], api_url: str = "http://localhost:8080") -> Dict[str, Any]:
    """Validate trace via API (client helper)."""
    import requests
    
    response = requests.post(
        f"{api_url}/validate",
        json=trace_data,
        headers={"Content-Type": "application/json"}
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    if not FLASK_AVAILABLE:
        print("Flask is not available. Please install Flask to run the API server.")
        exit(1)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create and run API server
    config = APIConfig(debug=True, port=8080)
    api = TraceValidationAPI(config)
    
    print("Starting Trace Validation API...")
    print(f"Server: http://{config.host}:{config.port}")
    print("Endpoints:")
    print("  GET  /health - Health check")
    print("  POST /validate - Validate single trace")
    print("  POST /validate/batch - Validate multiple traces")
    print("  POST /validate/manifest - Validate manifest")
    print("  POST /playback/monitor - Start playback monitoring")
    print("  GET  /playback/status - Get playback status")
    print("  GET  /metrics - Get API metrics")
    print("  POST /cache/clear - Clear cache")
    
    try:
        api.run()
    except KeyboardInterrupt:
        print("\nShutting down...")
        api.shutdown()