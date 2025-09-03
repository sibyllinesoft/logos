#!/usr/bin/env python3
"""
Trace Validation Integration & Error Reporting

This module provides integration with the existing replay system and comprehensive
error reporting capabilities. It bridges the guardrails system with the web-based
replay interface, providing real-time validation feedback and tamper detection.

Key Features:
- Integration with existing replay HTML/JS system
- Real-time validation feedback for web interface
- Tamper detection indicators ("TAMPER" pill)
- JavaScript API for client-side validation
- Comprehensive error logging and reporting
- Performance monitoring integration
- Configuration management

Usage:
    # Server-side integration
    from src.trace_validation_integration import ReplaySystemIntegrator
    
    integrator = ReplaySystemIntegrator()
    integrator.validate_and_serve_trace("trace.json")
    
    # Client-side JavaScript API available at /js/trace-validation.js
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
import socketserver
import urllib.parse
import mimetypes
import hashlib

from .trace_guardrails import TraceGuardrailsSystem, ValidationLevel, TamperStatus
from .trace_playback_guardrails import PlaybackGuardrails
from .trace_validation_api import TraceValidationAPI, APIConfig


@dataclass 
class IntegrationConfig:
    """Integration configuration."""
    # Web server settings
    web_port: int = 8888
    api_port: int = 8080
    enable_web_server: bool = True
    enable_api_server: bool = True
    
    # Paths
    web_root: str = "."
    replay_html_path: str = "web/arc_replay.html"
    manifest_path: str = "traces/showcase/manifest.json"
    traces_dir: str = "traces/showcase"
    
    # Validation settings
    auto_validate_on_load: bool = True
    show_tamper_indicators: bool = True
    enable_real_time_validation: bool = True
    
    # Error reporting
    log_level: str = "INFO"
    log_file: Optional[str] = "trace_validation.log"
    max_log_size_mb: float = 10.0
    
    # Performance settings
    cache_validation_results: bool = True
    preload_manifest_validation: bool = True


class ValidationReportGenerator:
    """Generate comprehensive validation reports."""
    
    def __init__(self, config: IntegrationConfig):
        self.config = config
        self.logger = logging.getLogger(__name__ + ".ValidationReportGenerator")
    
    def generate_validation_report(self, validation_results: Dict[str, Any]) -> str:
        """Generate HTML validation report."""
        
        html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trace Validation Report</title>
    <style>
        body { 
            font-family: 'Monaco', 'Consolas', monospace; 
            background: #0a0e15; 
            color: #e4e4e7; 
            margin: 0; 
            padding: 20px; 
        }
        .header { 
            background: linear-gradient(135deg, #1a1f2e 0%, #2d3748 100%); 
            padding: 20px; 
            border-radius: 8px; 
            margin-bottom: 20px; 
        }
        .title { 
            font-size: 24px; 
            color: #60a5fa; 
            margin-bottom: 10px; 
        }
        .summary { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
            gap: 15px; 
            margin-bottom: 20px; 
        }
        .metric { 
            background: #1e293b; 
            padding: 15px; 
            border-radius: 6px; 
            border-left: 4px solid #60a5fa; 
        }
        .metric.error { border-left-color: #ef4444; }
        .metric.warning { border-left-color: #f59e0b; }
        .metric.success { border-left-color: #34d399; }
        .metric-value { 
            font-size: 24px; 
            font-weight: bold; 
            margin-bottom: 5px; 
        }
        .metric-label { 
            font-size: 12px; 
            opacity: 0.8; 
        }
        .section { 
            background: #1e293b; 
            padding: 20px; 
            border-radius: 6px; 
            margin-bottom: 20px; 
        }
        .section-title { 
            font-size: 18px; 
            color: #60a5fa; 
            margin-bottom: 15px; 
            border-bottom: 1px solid #374151; 
            padding-bottom: 5px; 
        }
        .trace-item { 
            background: #0f172a; 
            margin: 10px 0; 
            padding: 15px; 
            border-radius: 4px; 
            border-left: 4px solid #374151; 
        }
        .trace-item.valid { border-left-color: #34d399; }
        .trace-item.invalid { border-left-color: #ef4444; }
        .trace-item.tampered { 
            border-left-color: #ef4444; 
            background: rgba(239, 68, 68, 0.1); 
        }
        .trace-name { 
            font-weight: bold; 
            margin-bottom: 5px; 
        }
        .trace-status { 
            display: inline-block; 
            padding: 2px 8px; 
            border-radius: 12px; 
            font-size: 11px; 
            font-weight: bold; 
        }
        .status-valid { 
            background: rgba(52, 211, 153, 0.2); 
            color: #34d399; 
        }
        .status-invalid { 
            background: rgba(239, 68, 68, 0.2); 
            color: #ef4444; 
        }
        .status-tampered { 
            background: rgba(239, 68, 68, 0.3); 
            color: #ef4444; 
            animation: pulse 2s infinite; 
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.6; }
        }
        .error-list { 
            margin-top: 10px; 
        }
        .error-item { 
            background: rgba(239, 68, 68, 0.1); 
            padding: 8px; 
            margin: 5px 0; 
            border-radius: 4px; 
            font-size: 12px; 
        }
        .warning-item { 
            background: rgba(245, 158, 11, 0.1); 
            padding: 8px; 
            margin: 5px 0; 
            border-radius: 4px; 
            font-size: 12px; 
        }
        .performance-stats { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); 
            gap: 10px; 
            margin-top: 10px; 
        }
        .perf-stat { 
            text-align: center; 
            padding: 10px; 
            background: #0f172a; 
            border-radius: 4px; 
        }
        .code { 
            font-family: 'Monaco', 'Consolas', monospace; 
            background: #0f172a; 
            padding: 2px 4px; 
            border-radius: 2px; 
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="title">🔍 Trace Validation Report</div>
        <div>Generated: {timestamp}</div>
    </div>

    <div class="summary">
        <div class="metric {total_class}">
            <div class="metric-value">{total_traces}</div>
            <div class="metric-label">Total Traces</div>
        </div>
        <div class="metric {valid_class}">
            <div class="metric-value">{valid_traces}</div>
            <div class="metric-label">Valid Traces</div>
        </div>
        <div class="metric {invalid_class}">
            <div class="metric-value">{invalid_traces}</div>
            <div class="metric-label">Invalid Traces</div>
        </div>
        <div class="metric {tampered_class}">
            <div class="metric-value">{tampered_traces}</div>
            <div class="metric-label">Tampered Traces</div>
        </div>
    </div>

    <div class="section">
        <div class="section-title">Validation Results</div>
        {trace_results}
    </div>

    <div class="section">
        <div class="section-title">System Performance</div>
        <div class="performance-stats">
            <div class="perf-stat">
                <div><strong>{avg_validation_time:.1f}ms</strong></div>
                <div>Avg Validation Time</div>
            </div>
            <div class="perf-stat">
                <div><strong>{success_rate:.1f}%</strong></div>
                <div>Success Rate</div>
            </div>
            <div class="perf-stat">
                <div><strong>{total_errors}</strong></div>
                <div>Total Errors</div>
            </div>
            <div class="perf-stat">
                <div><strong>{total_warnings}</strong></div>
                <div>Total Warnings</div>
            </div>
        </div>
    </div>
</body>
</html>
        """
        
        # Process results
        traces = validation_results.get("results", {})
        total_traces = len(traces)
        valid_traces = sum(1 for r in traces.values() if r.get("is_valid", False))
        invalid_traces = total_traces - valid_traces
        tampered_traces = sum(1 for r in traces.values() 
                             if r.get("security", {}).get("tamper_status") == "tampered")
        
        # Generate trace results HTML
        trace_results_html = ""
        total_errors = 0
        total_warnings = 0
        total_validation_time = 0
        
        for filename, result in traces.items():
            is_valid = result.get("is_valid", False)
            is_tampered = result.get("security", {}).get("tamper_status") == "tampered"
            errors = result.get("errors", [])
            warnings = result.get("warnings", [])
            perf = result.get("performance", {})
            
            total_errors += len(errors)
            total_warnings += len(warnings)
            total_validation_time += perf.get("validation_time_ms", 0)
            
            # Determine CSS class and status
            if is_tampered:
                css_class = "tampered"
                status_class = "status-tampered"
                status_text = "TAMPERED"
            elif is_valid:
                css_class = "valid"
                status_class = "status-valid"
                status_text = "VALID"
            else:
                css_class = "invalid"
                status_class = "status-invalid"
                status_text = "INVALID"
            
            # Build error/warning HTML
            errors_html = ""
            if errors:
                errors_html += '<div class="error-list"><strong>Errors:</strong>'
                for error in errors:
                    errors_html += f'<div class="error-item">{error.get("code", "UNKNOWN")}: {error.get("message", "")}</div>'
                errors_html += '</div>'
            
            if warnings:
                if not errors_html:
                    errors_html = '<div class="error-list">'
                errors_html += '<strong>Warnings:</strong>'
                for warning in warnings:
                    errors_html += f'<div class="warning-item">{warning.get("code", "UNKNOWN")}: {warning.get("message", "")}</div>'
                if not errors:
                    errors_html += '</div>'
            
            trace_results_html += f"""
            <div class="trace-item {css_class}">
                <div class="trace-name">
                    <span class="code">{filename}</span>
                    <span class="trace-status {status_class}">{status_text}</span>
                </div>
                <div>Size: {result.get("security", {}).get("file_size_bytes", 0)} bytes | 
                     Time: {perf.get("validation_time_ms", 0):.1f}ms | 
                     Events: {perf.get("event_count", 0)}</div>
                {errors_html}
            </div>
            """
        
        # Calculate metrics
        avg_validation_time = total_validation_time / max(total_traces, 1)
        success_rate = (valid_traces / max(total_traces, 1)) * 100
        
        # Format timestamp
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        
        # Fill template
        return html_template.format(
            timestamp=timestamp,
            total_traces=total_traces,
            valid_traces=valid_traces,
            invalid_traces=invalid_traces,
            tampered_traces=tampered_traces,
            total_class="success" if total_traces > 0 else "",
            valid_class="success" if valid_traces > 0 else "",
            invalid_class="error" if invalid_traces > 0 else "",
            tampered_class="error" if tampered_traces > 0 else "",
            trace_results=trace_results_html,
            avg_validation_time=avg_validation_time,
            success_rate=success_rate,
            total_errors=total_errors,
            total_warnings=total_warnings
        )
    
    def generate_json_report(self, validation_results: Dict[str, Any]) -> str:
        """Generate JSON validation report."""
        return json.dumps(validation_results, indent=2, default=str)


class ReplaySystemIntegrator:
    """Main integration class for replay system."""
    
    def __init__(self, config: Optional[IntegrationConfig] = None):
        self.config = config or IntegrationConfig()
        
        # Initialize systems
        self.guardrails = TraceGuardrailsSystem()
        self.playback_guardrails = PlaybackGuardrails()
        self.report_generator = ValidationReportGenerator(self.config)
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__ + ".ReplaySystemIntegrator")
        
        # Validation cache
        self.validation_cache: Dict[str, Any] = {}
        self._cache_lock = threading.Lock()
        
        # API server
        if self.config.enable_api_server:
            api_config = APIConfig(port=self.config.api_port)
            self.api_server = TraceValidationAPI(api_config)
        else:
            self.api_server = None
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        
        # Configure root logger
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # File handler if specified
        if self.config.log_file:
            from logging.handlers import RotatingFileHandler
            
            handler = RotatingFileHandler(
                self.config.log_file,
                maxBytes=int(self.config.max_log_size_mb * 1024 * 1024),
                backupCount=3
            )
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            
            logging.getLogger().addHandler(handler)
    
    def validate_and_enhance_manifest(self, manifest_path: str) -> Dict[str, Any]:
        """Validate all traces in manifest and enhance with validation results."""
        self.logger.info(f"Validating manifest: {manifest_path}")
        
        try:
            # Load manifest
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            
            # Validate all traces
            manifest_dir = Path(manifest_path).parent
            validation_results = {}
            enhanced_traces = []
            
            for trace_info in manifest.get("traces", []):
                filename = trace_info.get("file")
                if not filename:
                    continue
                
                trace_path = manifest_dir / filename
                
                # Check cache first
                cache_key = f"{trace_path}:{trace_path.stat().st_mtime}"
                with self._cache_lock:
                    if cache_key in self.validation_cache:
                        result = self.validation_cache[cache_key]
                    else:
                        result = self.guardrails.validate_trace_file(str(trace_path))
                        if self.config.cache_validation_results:
                            self.validation_cache[cache_key] = result
                
                validation_results[filename] = result
                
                # Enhance trace info
                enhanced_trace = dict(trace_info)
                enhanced_trace.update({
                    "validation": {
                        "is_valid": result.is_valid,
                        "error_count": len(result.errors),
                        "warning_count": len(result.warnings),
                        "validation_level": result.validation_level.value,
                        "tamper_status": result.security.tamper_status.value,
                        "file_hash_match": result.security.tamper_status == TamperStatus.VALID
                    }
                })
                
                enhanced_traces.append(enhanced_trace)
            
            # Create enhanced manifest
            enhanced_manifest = dict(manifest)
            enhanced_manifest["traces"] = enhanced_traces
            enhanced_manifest["validation_summary"] = {
                "total_traces": len(enhanced_traces),
                "valid_traces": sum(1 for r in validation_results.values() if r.is_valid),
                "tampered_traces": sum(1 for r in validation_results.values() 
                                     if r.security.tamper_status == TamperStatus.TAMPERED),
                "validated_at": time.time()
            }
            
            return {
                "manifest": enhanced_manifest,
                "validation_results": validation_results
            }
        
        except Exception as e:
            self.logger.error(f"Failed to validate manifest {manifest_path}: {e}")
            raise
    
    def generate_client_side_api(self) -> str:
        """Generate JavaScript API for client-side integration."""
        
        js_api = f"""
// Trace Validation Client API
// Auto-generated integration code for trace validation system

class TraceValidationAPI {{
    constructor(config = {{}}) {{
        this.apiBaseUrl = config.apiBaseUrl || 'http://localhost:{self.config.api_port}';
        this.enableTamperDetection = config.enableTamperDetection !== false;
        this.enableRealTimeValidation = config.enableRealTimeValidation !== false;
        this.cache = new Map();
        this.activeValidations = new Set();
    }}

    async validateTrace(traceData, options = {{}}) {{
        const url = `${{this.apiBaseUrl}}/validate`;
        const level = options.level || 'comprehensive';
        
        try {{
            const response = await fetch(`${{url}}?level=${{level}}`, {{
                method: 'POST',
                headers: {{
                    'Content-Type': 'application/json'
                }},
                body: JSON.stringify(traceData)
            }});
            
            if (!response.ok) {{
                throw new Error(`Validation failed: ${{response.statusText}}`);
            }
            
            const result = await response.json();
            
            // Update UI indicators
            if (this.enableTamperDetection) {{
                this.updateTamperIndicator(result);
            }}
            
            return result;
        }} catch (error) {{
            console.error('Validation error:', error);
            throw error;
        }}
    }}

    async validateTraceFile(file, options = {{}}) {{
        const url = `${{this.apiBaseUrl}}/validate`;
        const level = options.level || 'comprehensive';
        
        const formData = new FormData();
        formData.append('file', file);
        
        try {{
            const response = await fetch(`${{url}}?level=${{level}}`, {{
                method: 'POST',
                body: formData
            }});
            
            if (!response.ok) {{
                throw new Error(`File validation failed: ${{response.statusText}}`);
            }
            
            return await response.json();
        }} catch (error) {{
            console.error('File validation error:', error);
            throw error;
        }}
    }}

    updateTamperIndicator(validationResult) {{
        const tamperStatus = validationResult.security?.tamper_status;
        const shaPill = document.querySelector('.sha-pill');
        
        if (shaPill) {{
            shaPill.classList.remove('tamper-pill');
            
            if (tamperStatus === 'tampered') {{
                shaPill.classList.add('tamper-pill');
                shaPill.textContent = '⚠️ TAMPER';
                shaPill.title = 'File has been tampered with - SHA-256 hash mismatch';
            }} else if (tamperStatus === 'valid') {{
                shaPill.textContent = '✓ VERIFIED';
                shaPill.title = 'File integrity verified';
            }} else {{
                shaPill.textContent = '? UNKNOWN';
                shaPill.title = 'Unable to verify file integrity';
            }}
        }}
    }}

    async startPlaybackMonitoring(traceData, config = {{}}) {{
        const url = `${{this.apiBaseUrl}}/playback/monitor`;
        
        try {{
            const response = await fetch(url, {{
                method: 'POST',
                headers: {{
                    'Content-Type': 'application/json'
                }},
                body: JSON.stringify(traceData)
            }});
            
            if (!response.ok) {{
                throw new Error(`Playback monitoring failed: ${{response.statusText}}`);
            }
            
            const result = await response.json();
            
            if (this.enableRealTimeValidation) {{
                this.pollPlaybackStatus(result.monitor_id);
            }}
            
            return result;
        }} catch (error) {{
            console.error('Playback monitoring error:', error);
            throw error;
        }}
    }}

    async pollPlaybackStatus(monitorId, callback) {{
        const url = `${{this.apiBaseUrl}}/playback/status`;
        
        const poll = async () => {{
            try {{
                const response = await fetch(url);
                if (response.ok) {{
                    const status = await response.json();
                    const monitor = status.active_monitors[monitorId];
                    
                    if (monitor && callback) {{
                        callback(monitor);
                    }}
                    
                    // Continue polling if monitor is active
                    if (monitor && monitor.state === 'playing') {{
                        setTimeout(poll, 1000);
                    }}
                }}
            }} catch (error) {{
                console.warn('Playback status polling error:', error);
            }}
        }};
        
        poll();
    }}

    async getSystemHealth() {{
        const url = `${{this.apiBaseUrl}}/metrics`;
        
        try {{
            const response = await fetch(url);
            if (!response.ok) {{
                throw new Error(`Metrics request failed: ${{response.statusText}}`);
            }
            
            return await response.json();
        }} catch (error) {{
            console.error('System health check error:', error);
            throw error;
        }}
    }}

    // Utility methods for common validation patterns
    async validateCurrentTrace() {{
        if (typeof window.currentTraceData !== 'undefined') {{
            return await this.validateTrace(window.currentTraceData);
        }}
        throw new Error('No current trace data available');
    }}

    async validateManifest(manifestData) {{
        const url = `${{this.apiBaseUrl}}/validate/manifest`;
        
        try {{
            const response = await fetch(url, {{
                method: 'POST',
                headers: {{
                    'Content-Type': 'application/json'
                }},
                body: JSON.stringify(manifestData)
            }});
            
            if (!response.ok) {{
                throw new Error(`Manifest validation failed: ${{response.statusText}}`);
            }
            
            return await response.json();
        }} catch (error) {{
            console.error('Manifest validation error:', error);
            throw error;
        }}
    }}

    // Event handlers for integration with replay system
    onTraceLoad(traceData) {{
        if (this.enableRealTimeValidation) {{
            this.validateTrace(traceData).then(result => {{
                console.log('Trace validation result:', result);
                
                // Emit custom event
                const event = new CustomEvent('traceValidated', {{
                    detail: {{ result, traceData }}
                }});
                document.dispatchEvent(event);
            }}).catch(error => {{
                console.error('Auto-validation failed:', error);
            }});
        }}
    }}

    onPlaybackStart(traceData) {{
        if (this.enableRealTimeValidation) {{
            this.startPlaybackMonitoring(traceData).then(result => {{
                console.log('Playback monitoring started:', result);
            }}).catch(error => {{
                console.error('Playback monitoring failed:', error);
            }});
        }}
    }}
}}

// Global API instance
window.TraceValidation = new TraceValidationAPI({{
    enableTamperDetection: {str(self.config.show_tamper_indicators).lower()},
    enableRealTimeValidation: {str(self.config.enable_real_time_validation).lower()}
}});

// Auto-integration with existing replay system
document.addEventListener('DOMContentLoaded', () => {{
    // Hook into existing trace loading if available
    if (typeof window.loadTrace === 'function') {{
        const originalLoadTrace = window.loadTrace;
        window.loadTrace = function(...args) {{
            const result = originalLoadTrace.apply(this, args);
            
            // Trigger validation after trace loads
            if (args[0]) {{
                window.TraceValidation.onTraceLoad(args[0]);
            }}
            
            return result;
        }};
    }}
    
    // Listen for custom trace events
    document.addEventListener('traceLoaded', (event) => {{
        window.TraceValidation.onTraceLoad(event.detail);
    }});
    
    document.addEventListener('playbackStarted', (event) => {{
        window.TraceValidation.onPlaybackStart(event.detail);
    }});
    
    console.log('Trace Validation API initialized');
}});

// Export for module usage
if (typeof module !== 'undefined' && module.exports) {{
    module.exports = {{ TraceValidationAPI }};
}}
        """
        
        return js_api
    
    def run_integrated_server(self):
        """Run integrated web server with validation capabilities."""
        
        class ValidationHTTPRequestHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args, integrator=None, **kwargs):
                self.integrator = integrator
                super().__init__(*args, **kwargs)
            
            def do_GET(self):
                """Handle GET requests with validation integration."""
                parsed_path = urllib.parse.urlparse(self.path)
                path = parsed_path.path.lstrip('/')
                
                # Special endpoints
                if path == 'js/trace-validation.js':
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/javascript')
                    self.end_headers()
                    js_api = self.integrator.generate_client_side_api()
                    self.wfile.write(js_api.encode())
                    return
                
                elif path == 'validation/report.html':
                    # Generate validation report
                    try:
                        manifest_path = Path(self.integrator.config.manifest_path)
                        result = self.integrator.validate_and_enhance_manifest(str(manifest_path))
                        report_html = self.integrator.report_generator.generate_validation_report(result)
                        
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html')
                        self.end_headers()
                        self.wfile.write(report_html.encode())
                        return
                    except Exception as e:
                        self.send_error(500, f"Report generation failed: {str(e)}")
                        return
                
                elif path == 'validation/manifest.json':
                    # Serve enhanced manifest
                    try:
                        manifest_path = Path(self.integrator.config.manifest_path)
                        result = self.integrator.validate_and_enhance_manifest(str(manifest_path))
                        
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/json')
                        self.end_headers()
                        json_data = json.dumps(result["manifest"], indent=2)
                        self.wfile.write(json_data.encode())
                        return
                    except Exception as e:
                        self.send_error(500, f"Manifest validation failed: {str(e)}")
                        return
                
                # Default handling
                super().do_GET()
        
        # Create server
        os.chdir(self.config.web_root)
        handler_class = lambda *args, **kwargs: ValidationHTTPRequestHandler(*args, integrator=self, **kwargs)
        
        with socketserver.TCPServer(("", self.config.web_port), handler_class) as httpd:
            self.logger.info(f"Starting integrated web server on port {self.config.web_port}")
            self.logger.info(f"Validation report: http://localhost:{self.config.web_port}/validation/report.html")
            self.logger.info(f"Enhanced manifest: http://localhost:{self.config.web_port}/validation/manifest.json")
            self.logger.info(f"JavaScript API: http://localhost:{self.config.web_port}/js/trace-validation.js")
            
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                self.logger.info("Shutting down web server...")
    
    def start_services(self):
        """Start all integrated services."""
        import threading
        
        threads = []
        
        # Start API server
        if self.config.enable_api_server and self.api_server:
            api_thread = threading.Thread(
                target=self.api_server.run,
                kwargs={"host": "0.0.0.0", "port": self.config.api_port},
                daemon=True
            )
            api_thread.start()
            threads.append(api_thread)
            self.logger.info(f"API server started on port {self.config.api_port}")
        
        # Start web server
        if self.config.enable_web_server:
            self.run_integrated_server()
        
        return threads


# Convenience functions
def create_integrated_system(config: Optional[IntegrationConfig] = None) -> ReplaySystemIntegrator:
    """Create fully integrated validation system."""
    return ReplaySystemIntegrator(config)


def validate_trace_collection(traces_dir: str) -> Dict[str, Any]:
    """Validate entire trace collection."""
    integrator = create_integrated_system()
    manifest_path = Path(traces_dir) / "manifest.json"
    
    if manifest_path.exists():
        return integrator.validate_and_enhance_manifest(str(manifest_path))
    else:
        # Generate manifest and validate
        from scripts.generate_manifest import generate_manifest
        generate_manifest(traces_dir, str(manifest_path))
        return integrator.validate_and_enhance_manifest(str(manifest_path))


if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Trace Validation Integration Server")
    parser.add_argument("--web-port", type=int, default=8888, help="Web server port")
    parser.add_argument("--api-port", type=int, default=8080, help="API server port") 
    parser.add_argument("--web-root", default=".", help="Web root directory")
    parser.add_argument("--traces-dir", default="traces/showcase", help="Traces directory")
    parser.add_argument("--no-api", action="store_true", help="Disable API server")
    parser.add_argument("--no-web", action="store_true", help="Disable web server")
    parser.add_argument("--validate-only", action="store_true", help="Validate and exit")
    
    args = parser.parse_args()
    
    # Configure system
    config = IntegrationConfig(
        web_port=args.web_port,
        api_port=args.api_port,
        web_root=args.web_root,
        traces_dir=args.traces_dir,
        enable_api_server=not args.no_api,
        enable_web_server=not args.no_web
    )
    
    integrator = ReplaySystemIntegrator(config)
    
    if args.validate_only:
        # Just validate and show report
        try:
            result = validate_trace_collection(args.traces_dir)
            print("Validation completed:")
            summary = result["manifest"]["validation_summary"]
            print(f"  Total traces: {summary['total_traces']}")
            print(f"  Valid traces: {summary['valid_traces']}")  
            print(f"  Tampered traces: {summary['tampered_traces']}")
        except Exception as e:
            print(f"Validation failed: {e}")
            exit(1)
    else:
        # Start integrated services
        print("Starting Trace Validation Integration System...")
        print(f"Web Server: http://localhost:{config.web_port}")
        if config.enable_api_server:
            print(f"API Server: http://localhost:{config.api_port}")
        print(f"Validation Report: http://localhost:{config.web_port}/validation/report.html")
        print(f"Enhanced Manifest: http://localhost:{config.web_port}/validation/manifest.json")
        
        try:
            integrator.start_services()
        except KeyboardInterrupt:
            print("\nShutting down...")