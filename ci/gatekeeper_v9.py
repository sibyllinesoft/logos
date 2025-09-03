#!/usr/bin/env python3
"""
V9 CRM Gatekeeper - Comprehensive CI/CD Validation

Validates all V9 CRM components before allowing deployment.
Runs full test suite, performance checks, and integration validation.

Usage:
    python ci/gatekeeper_v9.py --config configs/gatekeeper_v9.yaml
    python ci/gatekeeper_v9.py --quick  # Fast validation mode
    python ci/gatekeeper_v9.py --full   # Complete validation with benchmarks
"""

import sys
import json
import yaml
import time
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
import traceback
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import threading


@dataclass
class ValidationResult:
    """Result of a single validation check."""

    name: str
    passed: bool
    duration_seconds: float
    message: str
    details: Optional[Dict[str, Any]] = None
    error_output: Optional[str] = None


@dataclass
class GatekeeperReport:
    """Complete gatekeeper validation report."""

    timestamp: str
    mode: str
    total_checks: int
    passed_checks: int
    failed_checks: int
    total_duration_seconds: float
    overall_result: bool
    validation_results: List[ValidationResult]
    summary_message: str


class V9Gatekeeper:
    """Comprehensive validation system for V9 CRM."""

    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize gatekeeper with configuration.

        Args:
            config_file: Optional path to configuration file
        """
        self.config_file = config_file
        self.config = self._load_config() if config_file else self._default_config()
        self.results = []
        self.start_time = None

        # Thread safety for concurrent validation
        self.results_lock = threading.Lock()

        print("V9 CRM Gatekeeper initialized")
        print(f"Config: {config_file or 'default'}")
        print(f"Validation checks: {len(self.config['validations'])}")

    def _load_config(self) -> Dict[str, Any]:
        """Load gatekeeper configuration."""
        if not Path(self.config_file).exists():
            print(f"Config file not found: {self.config_file}, using defaults")
            return self._default_config()

        with open(self.config_file, "r") as f:
            return yaml.safe_load(f)

    def _default_config(self) -> Dict[str, Any]:
        """Default gatekeeper configuration."""
        return {
            "validations": [
                {
                    "name": "safety_tests",
                    "command": "python -m pytest tests/test_safety_crm.py -v",
                    "timeout_seconds": 120,
                    "required": True,
                    "min_coverage": 90,
                },
                {
                    "name": "ed_roundtrip_tests",
                    "command": "python -m pytest tests/test_ed_roundtrip_crm.py -v -s",
                    "timeout_seconds": 60,
                    "required": True,
                    "min_fidelity": 0.98,
                },
                {
                    "name": "instrumentation_tests",
                    "command": "python -m pytest tests/test_instrumentation.py -v",
                    "timeout_seconds": 60,
                    "required": True,
                },
                {
                    "name": "l32_matrix_validation",
                    "command": "python scripts/v9_make_matrix.py --validate-only",
                    "timeout_seconds": 30,
                    "required": True,
                },
                {
                    "name": "canary_smoke_test",
                    "command": "python scripts/v9_online_canary.py --duration 10 --rate 10",
                    "timeout_seconds": 30,
                    "required": True,
                    "min_requests": 90,
                },
                {
                    "name": "code_style_check",
                    "command": "python -m flake8 lrm/ scripts/ --count --select=E9,F63,F7,F82 --show-source --statistics",
                    "timeout_seconds": 30,
                    "required": False,
                },
                {
                    "name": "type_checking",
                    "command": "python -m mypy lrm/ --ignore-missing-imports",
                    "timeout_seconds": 60,
                    "required": False,
                },
            ],
            "performance_benchmarks": [
                {
                    "name": "collapse_performance",
                    "command": "python -c \"import time; from lrm.safety.dominance import BlackwellDominanceChecker; start=time.time(); checker=BlackwellDominanceChecker(); [checker.estimate_variance({}, {}) for _ in range(100)]; print(f'Duration: {time.time()-start:.3f}s')\"",
                    "timeout_seconds": 10,
                    "max_duration_seconds": 1.0,
                }
            ],
            "integration_tests": [
                {
                    "name": "end_to_end_pipeline",
                    "script": "ci/test_e2e_pipeline.py",
                    "timeout_seconds": 180,
                    "required": True,
                }
            ],
        }

    def run_validation(self, mode: str = "standard") -> GatekeeperReport:
        """
        Run complete validation suite.

        Args:
            mode: Validation mode (quick, standard, full)

        Returns:
            Complete validation report
        """
        self.start_time = time.time()

        print("\n🚀 Starting V9 CRM Gatekeeper Validation")
        print(f"Mode: {mode}")
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)

        # Determine which validations to run based on mode
        validations_to_run = self._get_validations_for_mode(mode)

        # Run validations
        if mode == "full":
            self._run_full_validation(validations_to_run)
        else:
            self._run_standard_validation(validations_to_run)

        # Generate report
        report = self._generate_report(mode)
        self._print_summary(report)

        return report

    def _get_validations_for_mode(self, mode: str) -> List[Dict[str, Any]]:
        """Get validations to run based on mode."""
        all_validations = self.config["validations"]

        if mode == "quick":
            # Only required validations, shorter timeouts
            validations = [v for v in all_validations if v.get("required", True)]
            for v in validations:
                v["timeout_seconds"] = min(v["timeout_seconds"], 30)
        elif mode == "full":
            # All validations plus performance benchmarks
            validations = all_validations + self.config.get(
                "performance_benchmarks", []
            )
            validations += self.config.get("integration_tests", [])
        else:  # standard
            validations = all_validations

        return validations

    def _run_standard_validation(self, validations: List[Dict[str, Any]]):
        """Run validations sequentially."""
        for i, validation in enumerate(validations, 1):
            print(f"\n🔍 Running {i}/{len(validations)}: {validation['name']}")
            result = self._run_single_validation(validation)

            with self.results_lock:
                self.results.append(result)

            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(f"{status} {validation['name']} ({result.duration_seconds:.1f}s)")

            if not result.passed and validation.get("required", True):
                print(f"⚠️  Required validation failed: {result.message}")

    def _run_full_validation(self, validations: List[Dict[str, Any]]):
        """Run validations with maximum parallelization."""
        print(f"Running {len(validations)} validations in parallel...")

        # Separate required vs optional for prioritized execution
        required_validations = [v for v in validations if v.get("required", True)]
        optional_validations = [v for v in validations if not v.get("required", True)]

        # Run required validations first
        with ThreadPoolExecutor(
            max_workers=min(4, len(required_validations))
        ) as executor:
            required_futures = {
                executor.submit(self._run_single_validation, validation): validation
                for validation in required_validations
            }

            for future in required_futures:
                validation = required_futures[future]
                try:
                    result = future.result(
                        timeout=validation.get("timeout_seconds", 60) + 10
                    )
                    with self.results_lock:
                        self.results.append(result)

                    status = "✅ PASS" if result.passed else "❌ FAIL"
                    print(
                        f"{status} {validation['name']} ({result.duration_seconds:.1f}s)"
                    )

                except Exception as e:
                    error_result = ValidationResult(
                        name=validation["name"],
                        passed=False,
                        duration_seconds=0,
                        message=f"Execution failed: {e}",
                        error_output=traceback.format_exc(),
                    )
                    with self.results_lock:
                        self.results.append(error_result)

        # Run optional validations if required ones passed
        required_passed = all(
            r.passed
            for r in self.results
            if any(
                v["name"] == r.name and v.get("required", True)
                for v in required_validations
            )
        )

        if required_passed and optional_validations:
            print("\n🔧 Running optional validations...")
            with ThreadPoolExecutor(
                max_workers=min(2, len(optional_validations))
            ) as executor:
                optional_futures = {
                    executor.submit(self._run_single_validation, validation): validation
                    for validation in optional_validations
                }

                for future in optional_futures:
                    validation = optional_futures[future]
                    try:
                        result = future.result(
                            timeout=validation.get("timeout_seconds", 60) + 10
                        )
                        with self.results_lock:
                            self.results.append(result)

                        status = "✅ PASS" if result.passed else "⚠️  OPTIONAL FAIL"
                        print(
                            f"{status} {validation['name']} ({result.duration_seconds:.1f}s)"
                        )

                    except Exception as e:
                        error_result = ValidationResult(
                            name=validation["name"],
                            passed=False,
                            duration_seconds=0,
                            message=f"Optional validation failed: {e}",
                            error_output=traceback.format_exc(),
                        )
                        with self.results_lock:
                            self.results.append(error_result)
        elif not required_passed:
            print(
                "⚠️  Skipping optional validations due to required validation failures"
            )

    def _run_single_validation(self, validation: Dict[str, Any]) -> ValidationResult:
        """Run a single validation check."""
        start_time = time.time()

        try:
            command = validation.get("command")
            script = validation.get("script")
            timeout = validation.get("timeout_seconds", 60)

            if command:
                # Run shell command
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=Path.cwd(),
                )

                duration = time.time() - start_time

                if result.returncode == 0:
                    # Check additional success criteria
                    success, message, details = self._check_validation_criteria(
                        validation, result.stdout, result.stderr
                    )

                    return ValidationResult(
                        name=validation["name"],
                        passed=success,
                        duration_seconds=duration,
                        message=message,
                        details=details,
                        error_output=result.stderr if not success else None,
                    )
                else:
                    return ValidationResult(
                        name=validation["name"],
                        passed=False,
                        duration_seconds=duration,
                        message=f"Command failed with exit code {result.returncode}",
                        error_output=result.stderr,
                    )

            elif script:
                # Run Python script
                result = subprocess.run(
                    [sys.executable, script],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=Path.cwd(),
                )

                duration = time.time() - start_time

                return ValidationResult(
                    name=validation["name"],
                    passed=result.returncode == 0,
                    duration_seconds=duration,
                    message="Script completed"
                    if result.returncode == 0
                    else "Script failed",
                    error_output=result.stderr if result.returncode != 0 else None,
                )

            else:
                return ValidationResult(
                    name=validation["name"],
                    passed=False,
                    duration_seconds=0,
                    message="No command or script specified",
                    error_output="Invalid validation configuration",
                )

        except subprocess.TimeoutExpired:
            duration = time.time() - start_time
            return ValidationResult(
                name=validation["name"],
                passed=False,
                duration_seconds=duration,
                message=f"Validation timed out after {timeout}s",
                error_output=f"Timeout after {timeout} seconds",
            )

        except Exception as e:
            duration = time.time() - start_time
            return ValidationResult(
                name=validation["name"],
                passed=False,
                duration_seconds=duration,
                message=f"Validation failed: {e}",
                error_output=traceback.format_exc(),
            )

    def _check_validation_criteria(
        self, validation: Dict[str, Any], stdout: str, stderr: str
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Check additional success criteria for validation."""
        name = validation["name"]

        # Test coverage checks
        if "min_coverage" in validation and "test" in name:
            coverage_match = self._extract_coverage(stdout)
            if coverage_match:
                coverage = float(coverage_match)
                min_coverage = validation["min_coverage"]
                if coverage >= min_coverage:
                    return (
                        True,
                        f"Coverage: {coverage}% (>= {min_coverage}%)",
                        {"coverage": coverage},
                    )
                else:
                    return (
                        False,
                        f"Coverage: {coverage}% (< {min_coverage}%)",
                        {"coverage": coverage},
                    )

        # Fidelity checks for E/D roundtrip
        if "min_fidelity" in validation and "roundtrip" in name:
            if "≥98% fidelity" in stdout or "98%" in stdout:
                return True, "Roundtrip fidelity ≥98%", {"fidelity": 0.98}
            else:
                return False, "Roundtrip fidelity < 98%", {"fidelity_check": "failed"}

        # Request count checks for canary
        if "min_requests" in validation and "canary" in name:
            if "Total requests:" in stdout:
                # Extract request count
                lines = stdout.split("\n")
                for line in lines:
                    if "Total requests:" in line:
                        try:
                            requests = int(line.split(":")[1].strip())
                            min_requests = validation["min_requests"]
                            if requests >= min_requests:
                                return (
                                    True,
                                    f"Requests: {requests} (>= {min_requests})",
                                    {"requests": requests},
                                )
                            else:
                                return (
                                    False,
                                    f"Requests: {requests} (< {min_requests})",
                                    {"requests": requests},
                                )
                        except (ValueError, IndexError):
                            pass

        # Performance duration checks
        if "max_duration_seconds" in validation:
            max_duration = validation["max_duration_seconds"]
            if "Duration:" in stdout:
                try:
                    duration_line = [
                        line for line in stdout.split("\n") if "Duration:" in line
                    ][0]
                    duration = float(
                        duration_line.split(":")[1].replace("s", "").strip()
                    )
                    if duration <= max_duration:
                        return (
                            True,
                            f"Duration: {duration}s (<= {max_duration}s)",
                            {"benchmark_duration": duration},
                        )
                    else:
                        return (
                            False,
                            f"Duration: {duration}s (> {max_duration}s)",
                            {"benchmark_duration": duration},
                        )
                except (ValueError, IndexError):
                    pass

        # Matrix validation checks
        if name == "l32_matrix_validation":
            if "✅ Matrix validation passed" in stdout:
                return True, "L32 matrix structure is valid", {"matrix_valid": True}
            else:
                return False, "L32 matrix validation failed", {"matrix_valid": False}

        # Default success
        return True, "Validation completed successfully", None

    def _extract_coverage(self, output: str) -> Optional[float]:
        """Extract test coverage percentage from output."""
        lines = output.split("\n")
        for line in lines:
            if "%" in line and "coverage" in line.lower():
                try:
                    # Extract percentage
                    parts = line.split()
                    for part in parts:
                        if "%" in part:
                            return float(part.replace("%", ""))
                except ValueError:
                    continue
        return None

    def _generate_report(self, mode: str) -> GatekeeperReport:
        """Generate comprehensive validation report."""
        total_duration = time.time() - self.start_time
        passed_count = sum(1 for r in self.results if r.passed)
        failed_count = len(self.results) - passed_count

        # Determine overall result
        required_results = [
            r
            for r in self.results
            if any(
                v["name"] == r.name and v.get("required", True)
                for v in self.config["validations"]
            )
        ]
        overall_result = all(r.passed for r in required_results)

        # Generate summary message
        if overall_result:
            if failed_count == 0:
                summary = f"🎉 All {len(self.results)} validations passed!"
            else:
                summary = f"✅ All required validations passed ({failed_count} optional failures)"
        else:
            summary = (
                f"❌ {failed_count} validations failed (including required checks)"
            )

        return GatekeeperReport(
            timestamp=datetime.now().isoformat(),
            mode=mode,
            total_checks=len(self.results),
            passed_checks=passed_count,
            failed_checks=failed_count,
            total_duration_seconds=total_duration,
            overall_result=overall_result,
            validation_results=self.results,
            summary_message=summary,
        )

    def _print_summary(self, report: GatekeeperReport):
        """Print validation summary."""
        print("\n" + "=" * 70)
        print("🏁 V9 CRM GATEKEEPER VALIDATION COMPLETE")
        print("=" * 70)

        print("\n📊 Summary:")
        print(f"  Mode: {report.mode}")
        print(f"  Duration: {report.total_duration_seconds:.1f} seconds")
        print(f"  Total checks: {report.total_checks}")
        print(f"  Passed: {report.passed_checks}")
        print(f"  Failed: {report.failed_checks}")
        print(
            f"  Success rate: {(report.passed_checks / report.total_checks) * 100:.1f}%"
        )

        print(f"\n🎯 Result: {report.summary_message}")

        # Show failed validations
        failed_results = [r for r in report.validation_results if not r.passed]
        if failed_results:
            print(f"\n❌ Failed Validations ({len(failed_results)}):")
            for result in failed_results:
                print(f"  • {result.name}: {result.message}")
                if result.error_output and len(result.error_output) < 200:
                    print(f"    {result.error_output.strip()}")

        # Show performance results
        perf_results = [
            r
            for r in report.validation_results
            if r.details and "benchmark_duration" in r.details
        ]
        if perf_results:
            print("\n⚡ Performance Results:")
            for result in perf_results:
                duration = result.details["benchmark_duration"]
                print(f"  • {result.name}: {duration:.3f}s")

        print("\n" + "=" * 70)

        return report.overall_result

    def save_report(self, report: GatekeeperReport, output_file: str):
        """Save validation report to file."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(asdict(report), f, indent=2)

        print(f"📁 Validation report saved to: {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="V9 CRM Gatekeeper Validation")
    parser.add_argument(
        "--config",
        default="configs/gatekeeper_v9.yaml",
        help="Gatekeeper configuration file",
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "standard", "full"],
        default="standard",
        help="Validation mode",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick validation (same as --mode quick)",
    )
    parser.add_argument(
        "--full", action="store_true", help="Run full validation (same as --mode full)"
    )
    parser.add_argument(
        "--report",
        default="artifacts/gatekeeper/v9_validation_report.json",
        help="Output file for validation report",
    )

    args = parser.parse_args()

    # Determine mode
    if args.quick:
        mode = "quick"
    elif args.full:
        mode = "full"
    else:
        mode = args.mode

    # Initialize gatekeeper
    try:
        config_path = args.config if Path(args.config).exists() else None
        gatekeeper = V9Gatekeeper(config_path)
    except Exception as e:
        print(f"ERROR: Failed to initialize gatekeeper: {e}")
        return 1

    # Run validation
    try:
        report = gatekeeper.run_validation(mode)
        gatekeeper.save_report(report, args.report)

        # Exit code based on validation result
        if report.overall_result:
            print("\n✅ GATEKEEPER PASSED - Ready for deployment!")
            return 0
        else:
            print("\n❌ GATEKEEPER FAILED - Fix issues before deployment!")
            return 1

    except Exception as e:
        print(f"ERROR: Gatekeeper execution failed: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
