#!/usr/bin/env python3
"""
Trace Guardrails CLI

Comprehensive command-line interface for the trace validation and guardrails system.
Provides easy access to all validation, monitoring, and reporting capabilities.

Commands:
  validate        - Validate single or multiple trace files
  monitor         - Start playback monitoring for traces
  serve          - Start integrated web/API server
  report         - Generate validation reports
  manifest       - Validate and enhance manifest files
  health         - System health check

Usage:
  python scripts/trace_guardrails_cli.py validate traces/*.json
  python scripts/trace_guardrails_cli.py serve --port 8080
  python scripts/trace_guardrails_cli.py report --format html --output report.html
"""

import sys
import argparse
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from trace_guardrails import (
        TraceGuardrailsSystem, ValidationLevel, ValidationResult, 
        validate_trace, batch_validate, security_validate
    )
    from trace_playback_guardrails import (
        PlaybackGuardrails, PlaybackConfig, create_playback_guardrails
    )
    from trace_validation_api import TraceValidationAPI, APIConfig
    from trace_validation_integration import (
        ReplaySystemIntegrator, IntegrationConfig, validate_trace_collection
    )
except ImportError as e:
    print(f"Error importing trace guardrails modules: {e}")
    print("Please ensure the src/ directory contains the guardrails system modules.")
    sys.exit(1)


def setup_logging(verbose: bool = False, quiet: bool = False):
    """Setup logging configuration."""
    if quiet:
        level = logging.ERROR
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def format_validation_result(result: ValidationResult, verbose: bool = False) -> str:
    """Format validation result for console output."""
    lines = []
    
    # Status line
    if result.is_valid:
        status_icon = "✅"
        status_text = "VALID"
    else:
        status_icon = "❌"
        status_text = "INVALID"
    
    # Tamper status
    tamper_status = result.security.tamper_status.value
    if tamper_status == "tampered":
        status_text += " 🚨 TAMPERED"
    elif tamper_status == "valid":
        status_text += " 🔒 SECURE"
    
    lines.append(f"{status_icon} {Path(result.filepath).name} - {status_text}")
    
    # Summary stats
    if verbose or not result.is_valid:
        lines.append(f"   Errors: {len(result.errors)}, Warnings: {len(result.warnings)}")
        lines.append(f"   Events: {result.performance.event_count}, "
                    f"Duration: {result.performance.max_timestamp} ticks")
        lines.append(f"   Validation: {result.performance.validation_time_ms:.1f}ms, "
                    f"Memory: {result.performance.memory_usage_mb:.1f}MB")
    
    # Errors
    if result.errors and (verbose or len(result.errors) <= 5):
        for error in result.errors[:5]:
            location = f" ({error.location})" if error.location else ""
            lines.append(f"   ❌ {error.code}: {error.message}{location}")
        if len(result.errors) > 5:
            lines.append(f"   ... and {len(result.errors) - 5} more errors")
    
    # Warnings (only in verbose mode)
    if verbose and result.warnings:
        for warning in result.warnings[:3]:
            location = f" ({warning.location})" if warning.location else ""
            lines.append(f"   ⚠️  {warning.code}: {warning.message}{location}")
        if len(result.warnings) > 3:
            lines.append(f"   ... and {len(result.warnings) - 3} more warnings")
    
    return '\n'.join(lines)


def cmd_validate(args):
    """Validate trace files."""
    print(f"🔍 Validating {len(args.files)} trace file(s)...")
    
    # Determine validation level
    validation_level = ValidationLevel(args.level)
    
    # Validate files
    if len(args.files) == 1:
        # Single file validation
        result = validate_trace(args.files[0], validation_level)
        print(format_validation_result(result, args.verbose))
        
        if args.output:
            output_path = Path(args.output)
            if output_path.suffix.lower() == '.json':
                output_data = {
                    "filepath": result.filepath,
                    "is_valid": result.is_valid,
                    "errors": [{"code": e.code, "message": e.message, "location": e.location} for e in result.errors],
                    "warnings": [{"code": w.code, "message": w.message, "location": w.location} for w in result.warnings],
                    "performance": {
                        "validation_time_ms": result.performance.validation_time_ms,
                        "memory_usage_mb": result.performance.memory_usage_mb,
                        "event_count": result.performance.event_count
                    },
                    "security": {
                        "tamper_status": result.security.tamper_status.value,
                        "file_hash": result.security.file_hash
                    }
                }
                with open(output_path, 'w') as f:
                    json.dump(output_data, f, indent=2)
            else:
                with open(output_path, 'w') as f:
                    f.write(format_validation_result(result, verbose=True))
            print(f"Results saved to: {output_path}")
        
        return 0 if result.is_valid else 1
    
    else:
        # Batch validation
        results = batch_validate(args.files, validation_level)
        
        valid_count = 0
        tampered_count = 0
        
        for filepath, result in results.items():
            print(format_validation_result(result, args.verbose))
            if result.is_valid:
                valid_count += 1
            if result.security.tamper_status.value == "tampered":
                tampered_count += 1
        
        # Summary
        total = len(results)
        print(f"\n📊 Summary: {valid_count}/{total} valid")
        if tampered_count > 0:
            print(f"🚨 {tampered_count} trace(s) have been tampered with!")
        
        # Save batch results
        if args.output:
            output_data = {
                "summary": {
                    "total_files": total,
                    "valid_files": valid_count,
                    "invalid_files": total - valid_count,
                    "tampered_files": tampered_count,
                    "validation_level": validation_level.value,
                    "timestamp": time.time()
                },
                "results": {
                    filepath: {
                        "is_valid": result.is_valid,
                        "error_count": len(result.errors),
                        "warning_count": len(result.warnings),
                        "tamper_status": result.security.tamper_status.value,
                        "validation_time_ms": result.performance.validation_time_ms
                    } for filepath, result in results.items()
                }
            }
            
            with open(args.output, 'w') as f:
                json.dump(output_data, f, indent=2)
            print(f"Batch results saved to: {args.output}")
        
        return 0 if valid_count == total else 1


def cmd_monitor(args):
    """Monitor trace playback."""
    print(f"📹 Starting playback monitoring for {args.trace_file}...")
    
    try:
        # Load trace
        with open(args.trace_file, 'r') as f:
            trace_data = json.load(f)
        
        # Setup playback config
        config = PlaybackConfig(
            max_memory_mb=args.max_memory_mb,
            max_duration_sec=args.max_duration_sec,
            validate_grid_state=args.validate_grid,
            enable_circuit_breaker=args.circuit_breaker
        )
        
        guardrails = PlaybackGuardrails(config)
        
        print(f"Config: max_memory={config.max_memory_mb}MB, "
              f"max_duration={config.max_duration_sec}s")
        
        # Start monitoring
        with guardrails.monitor_playback(trace_data) as monitor:
            timeline = trace_data.get("timeline", [])
            print(f"Processing {len(timeline)} events...")
            
            for i, event in enumerate(timeline):
                errors = monitor.validate_event(event)
                
                if errors:
                    for error in errors:
                        print(f"Event {i}: ❌ {error}")
                
                # Progress indicator
                if i % 100 == 0 or i == len(timeline) - 1:
                    print(f"Progress: {i+1}/{len(timeline)} events processed", end='\r')
                
                # Simulate processing time if requested
                if args.simulate_delay:
                    time.sleep(0.001)
            
            print()  # New line after progress
            
            # Final summary
            summary = monitor.get_summary()
            print(f"\n📈 Monitoring Summary:")
            print(f"   State: {summary['state']}")
            print(f"   Duration: {summary['metrics']['duration_sec']:.2f}s")
            print(f"   Events/sec: {summary['metrics']['events_per_second']:.1f}")
            print(f"   Peak memory: {summary['metrics']['memory_peak_mb']:.1f}MB")
            print(f"   Grid operations: {summary['metrics']['grid_operations']}")
            print(f"   Validation errors: {summary['metrics']['validation_errors']}")
            
            # Alerts
            alerts = monitor.get_alerts()
            if alerts:
                print(f"\n⚠️  {len(alerts)} alert(s) generated:")
                for alert in alerts[-5:]:  # Show last 5 alerts
                    print(f"   {alert.level.value.upper()}: {alert.message}")
        
        return 0 if summary['metrics']['validation_errors'] == 0 else 1
        
    except Exception as e:
        print(f"❌ Monitoring failed: {e}")
        return 1


def cmd_serve(args):
    """Start integrated server."""
    print("🚀 Starting integrated trace validation server...")
    
    config = IntegrationConfig(
        web_port=args.port,
        api_port=args.api_port,
        web_root=args.web_root,
        traces_dir=args.traces_dir,
        enable_api_server=not args.no_api,
        enable_web_server=not args.no_web,
        auto_validate_on_load=args.auto_validate,
        show_tamper_indicators=args.tamper_detection
    )
    
    integrator = ReplaySystemIntegrator(config)
    
    print(f"Configuration:")
    print(f"  Web server: {'enabled' if config.enable_web_server else 'disabled'} (port {config.web_port})")
    print(f"  API server: {'enabled' if config.enable_api_server else 'disabled'} (port {config.api_port})")
    print(f"  Web root: {config.web_root}")
    print(f"  Traces directory: {config.traces_dir}")
    print(f"  Auto validation: {'enabled' if config.auto_validate_on_load else 'disabled'}")
    print(f"  Tamper detection: {'enabled' if config.show_tamper_indicators else 'disabled'}")
    
    if config.enable_web_server:
        print(f"\n🌐 Web Interface:")
        print(f"  Main replay: http://localhost:{config.web_port}/web/arc_replay.html")
        print(f"  Validation report: http://localhost:{config.web_port}/validation/report.html")
        print(f"  Enhanced manifest: http://localhost:{config.web_port}/validation/manifest.json")
        print(f"  JavaScript API: http://localhost:{config.web_port}/js/trace-validation.js")
    
    if config.enable_api_server:
        print(f"\n🔌 API Endpoints:")
        print(f"  Health check: http://localhost:{config.api_port}/health")
        print(f"  Validate trace: POST http://localhost:{config.api_port}/validate")
        print(f"  Batch validate: POST http://localhost:{config.api_port}/validate/batch")
        print(f"  Monitor playback: POST http://localhost:{config.api_port}/playback/monitor")
        print(f"  System metrics: http://localhost:{config.api_port}/metrics")
    
    try:
        integrator.start_services()
        return 0
    except KeyboardInterrupt:
        print("\n⏹️  Server stopped")
        return 0
    except Exception as e:
        print(f"❌ Server failed: {e}")
        return 1


def cmd_report(args):
    """Generate validation reports."""
    print("📄 Generating validation report...")
    
    try:
        # Determine what to validate
        if args.manifest:
            # Validate manifest
            integrator = ReplaySystemIntegrator()
            result = integrator.validate_and_enhance_manifest(args.manifest)
            validation_data = result
        elif args.traces_dir:
            # Validate trace collection
            validation_data = validate_trace_collection(args.traces_dir)
        elif args.files:
            # Validate specific files
            results = batch_validate(args.files, ValidationLevel.COMPREHENSIVE)
            validation_data = {
                "results": {
                    filepath: {
                        "is_valid": result.is_valid,
                        "errors": [{"code": e.code, "message": e.message} for e in result.errors],
                        "warnings": [{"code": w.code, "message": w.message} for w in result.warnings],
                        "security": {"tamper_status": result.security.tamper_status.value},
                        "performance": {
                            "validation_time_ms": result.performance.validation_time_ms,
                            "event_count": result.performance.event_count
                        }
                    } for filepath, result in results.items()
                }
            }
        else:
            print("❌ No input specified. Use --manifest, --traces-dir, or provide files")
            return 1
        
        # Generate report
        integrator = ReplaySystemIntegrator()
        
        if args.format == 'html':
            report_content = integrator.report_generator.generate_validation_report(validation_data)
        elif args.format == 'json':
            report_content = integrator.report_generator.generate_json_report(validation_data)
        else:
            print(f"❌ Unsupported format: {args.format}")
            return 1
        
        # Save report
        if args.output:
            output_path = Path(args.output)
            with open(output_path, 'w') as f:
                f.write(report_content)
            print(f"✅ Report saved to: {output_path}")
            
            if args.format == 'html':
                print(f"🌐 Open in browser: file://{output_path.absolute()}")
        else:
            print(report_content)
        
        return 0
        
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        return 1


def cmd_manifest(args):
    """Validate and enhance manifest."""
    print(f"📋 Processing manifest: {args.manifest_file}")
    
    try:
        integrator = ReplaySystemIntegrator()
        result = integrator.validate_and_enhance_manifest(args.manifest_file)
        
        manifest = result["manifest"]
        validation_results = result["validation_results"]
        
        summary = manifest["validation_summary"]
        print(f"📊 Validation Summary:")
        print(f"   Total traces: {summary['total_traces']}")
        print(f"   Valid traces: {summary['valid_traces']}")
        print(f"   Tampered traces: {summary['tampered_traces']}")
        
        # Show details for invalid/tampered traces
        for trace_info in manifest["traces"]:
            validation = trace_info.get("validation", {})
            if not validation.get("is_valid") or validation.get("tamper_status") == "tampered":
                filename = trace_info["file"]
                print(f"\n❌ {filename}:")
                
                if validation.get("tamper_status") == "tampered":
                    print(f"   🚨 TAMPERED - Hash mismatch detected")
                
                print(f"   Errors: {validation.get('error_count', 0)}")
                print(f"   Warnings: {validation.get('warning_count', 0)}")
        
        # Save enhanced manifest
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(manifest, f, indent=2)
            print(f"✅ Enhanced manifest saved to: {args.output}")
        
        # Return appropriate exit code
        return 0 if summary['tampered_traces'] == 0 else 1
        
    except Exception as e:
        print(f"❌ Manifest processing failed: {e}")
        return 1


def cmd_health(args):
    """System health check."""
    print("🏥 Performing system health check...")
    
    try:
        # Check core system
        guardrails = TraceGuardrailsSystem()
        status = guardrails.get_system_status()
        
        print(f"✅ Core System:")
        print(f"   Validation level: {status['validation_level']}")
        print(f"   Active validations: {status['active_validations']}")
        
        # Check if API server is running
        if not args.no_api_check:
            try:
                import requests
                api_url = f"http://localhost:{args.api_port}/health"
                response = requests.get(api_url, timeout=5)
                
                if response.status_code == 200:
                    api_status = response.json()
                    print(f"✅ API Server:")
                    print(f"   Status: {api_status['status']}")
                    print(f"   Active validations: {api_status['active_validations']}")
                else:
                    print(f"⚠️  API Server: HTTP {response.status_code}")
            except requests.exceptions.RequestException:
                print(f"❌ API Server: Not responding on port {args.api_port}")
            except ImportError:
                print(f"⚠️  API Server: requests module not available")
        
        # Test validation with sample data
        test_trace = {
            "version": "arc-replay/1.0",
            "meta": {
                "task_id": "health_check",
                "seed": 12345,
                "grid_w": 3,
                "grid_h": 3,
                "palette": [0, 1, 2],
                "duration_ticks": 10,
                "gc_threshold": 100,
                "sha256": "test_hash",
                "build": {"kernel": "test", "configs": "test", "scripts": "test"}
            },
            "timeline": [
                {
                    "t": 0,
                    "op": "initGrid",
                    "grid": [[0, 1, 0], [1, 2, 1], [0, 1, 0]]
                },
                {
                    "t": 10,
                    "op": "commit",
                    "grid": [[0, 1, 0], [1, 2, 1], [0, 1, 0]],
                    "result": "correct"
                }
            ]
        }
        
        result = guardrails.validate_trace_data(test_trace, "<health_check>")
        
        print(f"✅ Validation Test:")
        print(f"   Sample validation: {'passed' if result.is_valid else 'failed'}")
        print(f"   Performance: {result.performance.validation_time_ms:.1f}ms")
        
        # Check trace collection if specified
        if args.traces_dir:
            traces_dir = Path(args.traces_dir)
            if traces_dir.exists():
                trace_files = list(traces_dir.glob("*.json"))
                print(f"✅ Trace Collection:")
                print(f"   Directory: {traces_dir}")
                print(f"   Trace files found: {len(trace_files)}")
                
                manifest_path = traces_dir / "manifest.json"
                if manifest_path.exists():
                    print(f"   Manifest: present")
                else:
                    print(f"   Manifest: missing")
            else:
                print(f"❌ Trace Collection: Directory not found: {traces_dir}")
        
        print("\n🎉 Health check completed!")
        return 0
        
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return 1


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Trace Guardrails CLI - Comprehensive trace validation and monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate single trace
  %(prog)s validate trace.json
  
  # Validate multiple traces with security check
  %(prog)s validate --level security traces/*.json
  
  # Monitor trace playback
  %(prog)s monitor --max-memory 500 trace.json
  
  # Start integrated server
  %(prog)s serve --port 8080 --auto-validate
  
  # Generate HTML validation report
  %(prog)s report --format html --output report.html --traces-dir traces/
  
  # Validate manifest and enhance it
  %(prog)s manifest traces/manifest.json --output enhanced_manifest.json
  
  # System health check
  %(prog)s health --traces-dir traces/showcase
        """
    )
    
    # Global options
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--quiet", "-q", action="store_true", help="Quiet output (errors only)")
    
    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate trace files")
    validate_parser.add_argument("files", nargs="+", help="Trace files to validate")
    validate_parser.add_argument("--level", choices=["basic", "standard", "comprehensive", "security"],
                                default="comprehensive", help="Validation level")
    validate_parser.add_argument("--output", "-o", help="Output file for results")
    
    # Monitor command  
    monitor_parser = subparsers.add_parser("monitor", help="Monitor trace playback")
    monitor_parser.add_argument("trace_file", help="Trace file to monitor")
    monitor_parser.add_argument("--max-memory-mb", type=float, default=1000,
                               help="Maximum memory usage in MB")
    monitor_parser.add_argument("--max-duration-sec", type=float, default=600,
                               help="Maximum duration in seconds")
    monitor_parser.add_argument("--validate-grid", action="store_true",
                               help="Enable grid state validation")
    monitor_parser.add_argument("--circuit-breaker", action="store_true",
                               help="Enable circuit breaker")
    monitor_parser.add_argument("--simulate-delay", action="store_true",
                               help="Simulate processing delay")
    
    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start integrated server")
    serve_parser.add_argument("--port", type=int, default=8888, help="Web server port")
    serve_parser.add_argument("--api-port", type=int, default=8080, help="API server port")
    serve_parser.add_argument("--web-root", default=".", help="Web root directory")
    serve_parser.add_argument("--traces-dir", default="traces/showcase", help="Traces directory")
    serve_parser.add_argument("--no-api", action="store_true", help="Disable API server")
    serve_parser.add_argument("--no-web", action="store_true", help="Disable web server")
    serve_parser.add_argument("--auto-validate", action="store_true", help="Auto-validate on load")
    serve_parser.add_argument("--tamper-detection", action="store_true", help="Show tamper indicators")
    
    # Report command
    report_parser = subparsers.add_parser("report", help="Generate validation reports")
    report_parser.add_argument("--format", choices=["html", "json"], default="html",
                              help="Report format")
    report_parser.add_argument("--output", "-o", help="Output file")
    report_parser.add_argument("--manifest", help="Manifest file to validate")
    report_parser.add_argument("--traces-dir", help="Traces directory to validate")
    report_parser.add_argument("files", nargs="*", help="Specific trace files")
    
    # Manifest command
    manifest_parser = subparsers.add_parser("manifest", help="Validate and enhance manifest")
    manifest_parser.add_argument("manifest_file", help="Manifest file to process")
    manifest_parser.add_argument("--output", "-o", help="Output file for enhanced manifest")
    
    # Health command
    health_parser = subparsers.add_parser("health", help="System health check")
    health_parser.add_argument("--api-port", type=int, default=8080, help="API server port to check")
    health_parser.add_argument("--traces-dir", help="Traces directory to check")
    health_parser.add_argument("--no-api-check", action="store_true", help="Skip API server check")
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Setup logging
    setup_logging(args.verbose, args.quiet)
    
    # Execute command
    try:
        if args.command == "validate":
            return cmd_validate(args)
        elif args.command == "monitor":
            return cmd_monitor(args)
        elif args.command == "serve":
            return cmd_serve(args)
        elif args.command == "report":
            return cmd_report(args)
        elif args.command == "manifest":
            return cmd_manifest(args)
        elif args.command == "health":
            return cmd_health(args)
        else:
            print(f"❌ Unknown command: {args.command}")
            return 1
    
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted")
        return 130
    except Exception as e:
        logging.error(f"Command failed: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())