#!/usr/bin/env python3
"""
Pre-Demo Test Runner CLI

Command-line interface for executing the comprehensive determinism and reliability
testing framework. Provides easy access to all test components with flexible
configuration and reporting options.

Usage:
    python scripts/run_pre_demo_tests.py [options]

Examples:
    # Run all tests with default configuration
    python scripts/run_pre_demo_tests.py

    # Run specific test only
    python scripts/run_pre_demo_tests.py --test trace_replay

    # Run with custom configuration
    python scripts/run_pre_demo_tests.py --config configs/pre_demo_test_config.yaml

    # Run in CI mode (JSON output, exit codes)
    python scripts/run_pre_demo_tests.py --ci --output-json

    # Run with verbose logging
    python scripts/run_pre_demo_tests.py --verbose --log-file pre_demo_tests.log
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from testing.determinism_reliability_framework import (
    run_pre_demo_tests,
    run_specific_test,
    get_test_runner,
    TestResult,
    TestSeverity
)


def setup_logging(verbose: bool = False, log_file: Optional[str] = None):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Load test configuration from file"""
    if not config_path:
        return {}
    
    config_file = Path(config_path)
    if not config_file.exists():
        print(f"Warning: Config file {config_path} not found, using defaults")
        return {}
    
    try:
        if config_file.suffix.lower() == '.json':
            with open(config_file, 'r') as f:
                return json.load(f)
        elif config_file.suffix.lower() in ['.yaml', '.yml']:
            try:
                import yaml
                with open(config_file, 'r') as f:
                    return yaml.safe_load(f)
            except ImportError:
                print("Warning: PyYAML not available, cannot load YAML config")
                return {}
        else:
            print(f"Warning: Unsupported config file format: {config_file.suffix}")
            return {}
            
    except Exception as e:
        print(f"Error loading config file {config_path}: {e}")
        return {}


def print_banner():
    """Print test runner banner"""
    print("=" * 80)
    print("🧪 DETERMINISM AND RELIABILITY TEST FRAMEWORK")
    print("   Pre-Demo System Validation Suite")
    print("=" * 80)


def print_test_summary(health_report, verbose: bool = False):
    """Print formatted test summary"""
    # Overall status
    status_emoji = "✅" if health_report.overall_status == TestResult.PASS else "❌"
    print(f"\n{status_emoji} OVERALL STATUS: {health_report.overall_status.value.upper()}")
    
    demo_ready = health_report.is_demo_ready()
    ready_emoji = "🟢" if demo_ready else "🔴"
    print(f"{ready_emoji} DEMO READY: {'YES' if demo_ready else 'NO'}")
    
    # Summary statistics
    stats = health_report.summary_stats
    print(f"\n📊 TEST SUMMARY:")
    print(f"   Total Tests: {stats['total_tests']}")
    print(f"   Passed: {stats['passed_tests']} ({stats['success_rate']:.1%})")
    print(f"   Failed: {stats['failed_tests']}")
    print(f"   Errors: {stats['error_tests']}")
    print(f"   Execution Time: {health_report.execution_time_ms:.1f}ms")

    # Individual test results
    if verbose or health_report.overall_status == TestResult.FAIL:
        print(f"\n📋 DETAILED RESULTS:")
        for report in health_report.test_reports:
            result_emoji = {"pass": "✅", "fail": "❌", "error": "💥", "skip": "⏭️"}.get(
                report.result.value, "❓"
            )
            severity_emoji = {
                TestSeverity.CRITICAL: "🚨",
                TestSeverity.HIGH: "⚠️",
                TestSeverity.MEDIUM: "ℹ️",
                TestSeverity.LOW: "💡",
                TestSeverity.INFO: "📝"
            }.get(report.severity, "")
            
            print(f"   {result_emoji} {severity_emoji} {report.test_name} ({report.component})")
            print(f"      Duration: {report.duration_ms:.1f}ms")
            print(f"      Message: {report.message}")
            
            if verbose and report.details:
                print(f"      Details: {json.dumps(report.details, indent=8, default=str)}")

    # Failed tests detail
    failed_tests = health_report.get_failed_tests()
    if failed_tests:
        print(f"\n❌ FAILED TESTS ({len(failed_tests)}):")
        for test in failed_tests:
            severity_emoji = "🚨" if test.severity == TestSeverity.CRITICAL else "⚠️"
            print(f"   {severity_emoji} {test.test_name} ({test.component})")
            print(f"      {test.message}")

    # Recommendations
    if health_report.recommendations:
        print(f"\n💡 RECOMMENDATIONS:")
        for rec in health_report.recommendations:
            print(f"   {rec}")

    # Artifacts location
    print(f"\n📁 Detailed reports: {health_report.artifacts_directory}")


def print_json_summary(health_report):
    """Print JSON summary for CI/automation"""
    summary = {
        "overall_status": health_report.overall_status.value,
        "demo_ready": health_report.is_demo_ready(),
        "summary_stats": health_report.summary_stats,
        "execution_time_ms": health_report.execution_time_ms,
        "timestamp": health_report.timestamp,
        "critical_failures": len(health_report.get_critical_failures()),
        "total_failures": len(health_report.get_failed_tests()),
        "artifacts_directory": health_report.artifacts_directory,
        "test_results": [
            {
                "test_name": r.test_name,
                "component": r.component,
                "result": r.result.value,
                "severity": r.severity.value,
                "duration_ms": r.duration_ms,
                "message": r.message
            }
            for r in health_report.test_reports
        ],
        "recommendations": health_report.recommendations
    }
    
    print(json.dumps(summary, indent=2))


async def run_single_test(test_name: str, context: Dict[str, Any], verbose: bool = False):
    """Run a single specified test"""
    print(f"🔍 Running single test: {test_name}")
    
    try:
        start_time = time.time()
        report = await run_specific_test(test_name, context)
        duration = time.time() - start_time
        
        result_emoji = {"pass": "✅", "fail": "❌", "error": "💥", "skip": "⏭️"}.get(
            report.result.value, "❓"
        )
        
        print(f"\n{result_emoji} TEST RESULT: {report.result.value.upper()}")
        print(f"   Test: {report.test_name}")
        print(f"   Component: {report.component}")
        print(f"   Duration: {report.duration_ms:.1f}ms")
        print(f"   Message: {report.message}")
        
        if verbose and report.details:
            print(f"   Details: {json.dumps(report.details, indent=2, default=str)}")
        
        if report.artifacts:
            print(f"   Artifacts: {report.artifacts}")
        
        return report.result == TestResult.PASS
        
    except Exception as e:
        print(f"❌ Test execution failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False


async def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Pre-Demo Determinism and Reliability Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              # Run all tests
  %(prog)s --test trace_replay          # Run specific test
  %(prog)s --config test_config.yaml   # Use custom config
  %(prog)s --ci --output-json           # CI mode with JSON output
  %(prog)s --verbose --log-file test.log # Verbose with logging
        """
    )
    
    parser.add_argument(
        "--test", "-t",
        choices=["trace_replay", "kill_switch", "calibrator", "invariance_gate"],
        help="Run only specified test component"
    )
    
    parser.add_argument(
        "--config", "-c",
        help="Path to configuration file (JSON or YAML)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output with detailed test information"
    )
    
    parser.add_argument(
        "--ci",
        action="store_true",
        help="CI mode: minimal output, appropriate exit codes"
    )
    
    parser.add_argument(
        "--output-json",
        action="store_true",
        help="Output results in JSON format for automation"
    )
    
    parser.add_argument(
        "--log-file",
        help="Write detailed logs to specified file"
    )
    
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/pre_demo_tests",
        help="Directory to store test artifacts and reports"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,  # 5 minutes
        help="Overall test timeout in seconds"
    )
    
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop testing on first critical failure"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(verbose=args.verbose, log_file=args.log_file)
    
    # Load configuration
    context = load_config(args.config)
    
    # Add CLI arguments to context
    context.update({
        "artifacts_dir": args.artifacts_dir,
        "timeout": args.timeout,
        "fail_fast": args.fail_fast,
        "verbose": args.verbose
    })
    
    # Print banner unless in CI mode
    if not args.ci:
        print_banner()
    
    try:
        if args.test:
            # Run single test
            success = await run_single_test(args.test, context, args.verbose)
            return 0 if success else 1
        
        else:
            # Run full test suite
            if not args.ci:
                print("🚀 Starting comprehensive pre-demo test suite...")
                print(f"   Configuration: {args.config or 'default'}")
                print(f"   Artifacts: {args.artifacts_dir}")
                print(f"   Timeout: {args.timeout}s")
            
            # Execute tests with timeout
            health_report = await asyncio.wait_for(
                run_pre_demo_tests(context),
                timeout=args.timeout
            )
            
            # Output results
            if args.output_json:
                print_json_summary(health_report)
            elif not args.ci:
                print_test_summary(health_report, verbose=args.verbose)
            
            # CI mode summary
            if args.ci:
                status = health_report.overall_status.value.upper()
                ready = "READY" if health_report.is_demo_ready() else "NOT_READY"
                failures = len(health_report.get_failed_tests())
                critical = len(health_report.get_critical_failures())
                
                print(f"STATUS={status} DEMO={ready} FAILURES={failures} CRITICAL={critical}")
            
            # Determine exit code
            if health_report.is_demo_ready():
                return 0  # Success - demo ready
            elif len(health_report.get_critical_failures()) > 0:
                return 2  # Critical failures - demo blocked
            else:
                return 1  # Non-critical failures - demo possible with risk
    
    except asyncio.TimeoutError:
        error_msg = f"❌ Test execution timed out after {args.timeout} seconds"
        if args.output_json:
            print(json.dumps({"error": "timeout", "message": error_msg}))
        else:
            print(error_msg)
        return 3  # Timeout error
    
    except KeyboardInterrupt:
        error_msg = "⚠️ Test execution interrupted by user"
        if not args.ci:
            print(error_msg)
        return 130  # Interrupted
    
    except Exception as e:
        error_msg = f"💥 Test execution failed: {e}"
        if args.output_json:
            print(json.dumps({"error": "execution_failed", "message": str(e)}))
        elif not args.ci:
            print(error_msg)
            if args.verbose:
                import traceback
                traceback.print_exc()
        return 4  # Execution error


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)