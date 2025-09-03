#!/usr/bin/env python3
"""
V9 CRM Final Production Validation Script

Executes all critical runbook commands to validate system readiness.
This script serves as the final acceptance test before production deployment.

Usage:
    python scripts/final_validation.py [--quick|--full]
"""

import sys
import subprocess
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class FinalValidator:
    """Final production validation for V9 CRM system."""

    def __init__(self, mode: str = "full"):
        self.mode = mode
        self.start_time = time.time()
        self.validation_results = []
        self.critical_failures = []

    def log_result(
        self, test_name: str, success: bool, details: str = "", critical: bool = False
    ):
        """Log a validation result."""
        result = {
            "test": test_name,
            "success": success,
            "details": details,
            "critical": critical,
            "timestamp": time.time(),
        }
        self.validation_results.append(result)

        status = "✅ PASS" if success else "❌ FAIL"
        if critical and not success:
            status = "🚨 CRITICAL FAIL"
            self.critical_failures.append(test_name)

        print(f"{status} {test_name}")
        if details:
            print(f"    {details}")

    def run_command(
        self, command: List[str], timeout: int = 60
    ) -> Tuple[bool, str, str]:
        """Run a command and return success status and output."""
        try:
            result = subprocess.run(
                command,
                cwd=Path(__file__).parent.parent,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.returncode == 0, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            return False, "", f"Command timed out after {timeout}s"
        except Exception as e:
            return False, "", str(e)

    def validate_environment(self) -> bool:
        """Validate the deployment environment."""
        print("\n🔍 Environment Validation")
        print("-" * 40)

        # Python version check
        python_version = sys.version_info
        if python_version >= (3, 11):
            self.log_result(
                "Python Version",
                True,
                f"Python {python_version.major}.{python_version.minor}",
            )
        else:
            self.log_result(
                "Python Version",
                False,
                f"Python {python_version.major}.{python_version.minor} < 3.11",
                critical=True,
            )

        # Core module imports
        try:
            import lrm
            from lrm.safety.dominance import BlackwellDominanceChecker
            from lrm.ed.translator import CRMTranslator
            from lrm.instrumentation.logger import CRMLogger

            self.log_result("Core Module Imports", True, "All CRM modules importable")
        except ImportError as e:
            self.log_result(
                "Core Module Imports", False, f"Import error: {e}", critical=True
            )

        # Directory structure
        required_dirs = [
            "artifacts/logs",
            "artifacts/metrics",
            "artifacts/l32_results",
            "artifacts/e2e",
            "artifacts/gatekeeper",
            "configs",
            "tests",
            "scripts",
        ]
        missing_dirs = []
        for dir_path in required_dirs:
            if not Path(dir_path).exists():
                Path(dir_path).mkdir(parents=True, exist_ok=True)
                missing_dirs.append(dir_path)

        if not missing_dirs:
            self.log_result(
                "Directory Structure",
                True,
                f"All {len(required_dirs)} directories present",
            )
        else:
            self.log_result(
                "Directory Structure",
                True,
                f"Created {len(missing_dirs)} missing directories",
            )

        return len(self.critical_failures) == 0

    def validate_gatekeeper(self) -> bool:
        """Run the comprehensive gatekeeper validation."""
        print("\n🚀 Gatekeeper Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            ["python", "ci/gatekeeper_v9.py", "--mode", "full"], timeout=120
        )

        if success and "GATEKEEPER PASSED" in stdout:
            # Parse gatekeeper results
            lines = stdout.split("\n")
            passed_count = 0
            total_count = 0
            for line in lines:
                if "Passed:" in line:
                    passed_count = int(line.split("Passed:")[1].strip().split()[0])
                elif "Total checks:" in line:
                    total_count = int(line.split("Total checks:")[1].strip().split()[0])

            self.log_result(
                "Gatekeeper Validation",
                True,
                f"{passed_count}/{total_count} validations passed",
                critical=True,
            )
            return True
        else:
            error_details = stderr if stderr else "Gatekeeper validation failed"
            self.log_result(
                "Gatekeeper Validation", False, error_details, critical=True
            )
            return False

    def validate_translation_fidelity(self) -> bool:
        """Validate E/D translation fidelity ≥98%."""
        print("\n🔄 Translation Fidelity Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            [
                "python",
                "-m",
                "pytest",
                "tests/test_ed_roundtrip_crm.py",
                "-v",
                "-s",
                "-q",
            ],
            timeout=60,
        )

        if success and "≥98% semantic fidelity confirmed" in stdout:
            # Count fidelity confirmations
            confirmations = stdout.count("≥98% semantic fidelity confirmed")
            self.log_result(
                "Translation Fidelity",
                True,
                f"{confirmations} fidelity confirmations ≥98%",
                critical=True,
            )
            return True
        else:
            self.log_result(
                "Translation Fidelity",
                False,
                "Fidelity below 98% threshold",
                critical=True,
            )
            return False

    def validate_safety_systems(self) -> bool:
        """Validate safety system components."""
        print("\n🛡️  Safety System Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            ["python", "-m", "pytest", "tests/test_safety_crm.py", "-v", "-q"],
            timeout=30,
        )

        if success:
            # Extract test counts from pytest output
            if " PASSED" in stdout:
                passed_tests = stdout.count(" PASSED")
                self.log_result(
                    "Safety Tests",
                    True,
                    f"{passed_tests} safety tests passed",
                    critical=True,
                )
            else:
                self.log_result(
                    "Safety Tests", True, "All safety tests passed", critical=True
                )
            return True
        else:
            failed_detail = stderr if stderr else "Safety tests failed"
            self.log_result("Safety Tests", False, failed_detail, critical=True)
            return False

    def validate_e2e_pipeline(self) -> bool:
        """Validate end-to-end pipeline test."""
        print("\n🔗 End-to-End Pipeline Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            ["python", "ci/test_e2e_pipeline.py"], timeout=60
        )

        if success and "E2E PIPELINE TEST PASSED" in stdout:
            # Extract success rate
            for line in stdout.split("\n"):
                if "Success rate:" in line:
                    success_rate = line.split("Success rate:")[1].strip()
                    self.log_result(
                        "E2E Pipeline",
                        True,
                        f"Success rate: {success_rate}",
                        critical=True,
                    )
                    break
            else:
                self.log_result(
                    "E2E Pipeline", True, "All E2E tests passed", critical=True
                )
            return True
        else:
            error_details = stderr if stderr else "E2E pipeline failed"
            self.log_result("E2E Pipeline", False, error_details, critical=True)
            return False

    def validate_l32_matrix(self) -> bool:
        """Validate L32 experimental matrix configuration."""
        print("\n📊 L32 Matrix Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            ["python", "scripts/v9_make_matrix.py", "--validate-only"], timeout=30
        )

        if success:
            self.log_result("L32 Matrix", True, "Matrix configuration validated")
            return True
        else:
            error_details = stderr if stderr else "L32 matrix validation failed"
            self.log_result("L32 Matrix", False, error_details)
            return False

    def validate_canary_system(self) -> bool:
        """Validate canary test system (quick smoke test)."""
        print("\n🕊️  Canary System Validation")
        print("-" * 40)

        # Run a quick canary test with minimal parameters
        success, stdout, stderr = self.run_command(
            [
                "python",
                "scripts/v9_online_canary.py",
                "--duration",
                "10",
                "--rate",
                "0.1",
            ],
            timeout=30,
        )

        if success:
            self.log_result(
                "Canary System", True, "Thompson sampling bandit operational"
            )
            return True
        else:
            error_details = stderr if stderr else "Canary system validation failed"
            self.log_result("Canary System", False, error_details)
            return False

    def validate_instrumentation(self) -> bool:
        """Validate instrumentation and logging systems."""
        print("\n📊 Instrumentation Validation")
        print("-" * 40)

        success, stdout, stderr = self.run_command(
            ["python", "-m", "pytest", "tests/test_instrumentation.py", "-v", "-q"],
            timeout=30,
        )

        if success:
            self.log_result(
                "Instrumentation", True, "Logging and metrics systems operational"
            )
            return True
        else:
            error_details = stderr if stderr else "Instrumentation tests failed"
            self.log_result("Instrumentation", False, error_details)
            return False

    def validate_performance(self) -> bool:
        """Quick performance validation."""
        print("\n⚡ Performance Validation")
        print("-" * 40)

        # Test basic CRM operation performance
        try:
            import time
            from lrm.ed.translator import CRMTranslator

            translator = CRMTranslator(fidelity_threshold=0.98)
            test_sexp = {
                "type": "act",
                "action_type": "collapse",
                "target": "/test/performance",
                "summary_policy": "extractive_pointers",
            }

            start_time = time.time()
            passes, fidelity, details = translator.test_roundtrip_fidelity(test_sexp)
            duration = (time.time() - start_time) * 1000  # Convert to ms

            if duration < 200 and passes:
                self.log_result(
                    "Performance",
                    True,
                    f"Translation: {duration:.1f}ms, fidelity: {fidelity:.3f}",
                )
                return True
            else:
                self.log_result(
                    "Performance",
                    False,
                    f"Translation: {duration:.1f}ms (>200ms limit)",
                )
                return False

        except Exception as e:
            self.log_result("Performance", False, f"Performance test error: {e}")
            return False

    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report."""
        duration = time.time() - self.start_time
        total_tests = len(self.validation_results)
        passed_tests = sum(1 for r in self.validation_results if r["success"])
        critical_passed = sum(
            1 for r in self.validation_results if r["critical"] and r["success"]
        )
        critical_total = sum(1 for r in self.validation_results if r["critical"])

        success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0
        critical_success_rate = (
            (critical_passed / critical_total) * 100 if critical_total > 0 else 0
        )

        overall_status = (
            "PRODUCTION_READY" if len(self.critical_failures) == 0 else "NOT_READY"
        )

        report = {
            "validation_timestamp": time.time(),
            "duration_seconds": duration,
            "overall_status": overall_status,
            "summary": {
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": total_tests - passed_tests,
                "success_rate": success_rate,
                "critical_tests": critical_total,
                "critical_passed": critical_passed,
                "critical_success_rate": critical_success_rate,
                "critical_failures": self.critical_failures,
            },
            "detailed_results": self.validation_results,
            "mode": self.mode,
        }

        return report

    def run_validation(self) -> bool:
        """Run the complete validation suite."""
        print("🚀 V9 CRM Final Production Validation")
        print(f"Mode: {self.mode}")
        print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)

        # Environment validation (always required)
        env_ok = self.validate_environment()
        if not env_ok:
            print("\n🚨 CRITICAL: Environment validation failed!")
            return False

        # Core validations
        validations = [
            ("gatekeeper", self.validate_gatekeeper),
            ("translation_fidelity", self.validate_translation_fidelity),
            ("safety_systems", self.validate_safety_systems),
            ("e2e_pipeline", self.validate_e2e_pipeline),
        ]

        # Additional validations for full mode
        if self.mode == "full":
            validations.extend(
                [
                    ("l32_matrix", self.validate_l32_matrix),
                    ("canary_system", self.validate_canary_system),
                    ("instrumentation", self.validate_instrumentation),
                    ("performance", self.validate_performance),
                ]
            )

        # Run all validations
        for name, validation_func in validations:
            try:
                validation_func()
            except Exception as e:
                self.log_result(
                    f"{name}_validation", False, f"Exception: {e}", critical=True
                )

        # Generate final report
        report = self.generate_report()

        # Save report
        report_file = Path("artifacts/final_validation_report.json")
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2)

        # Print summary
        print("\n" + "=" * 60)
        print("🏁 V9 CRM FINAL VALIDATION COMPLETE")
        print("=" * 60)

        print("\n📊 Summary:")
        print(f"  Duration: {report['duration_seconds']:.1f} seconds")
        print(f"  Total tests: {report['summary']['total_tests']}")
        print(f"  Passed: {report['summary']['passed_tests']}")
        print(f"  Failed: {report['summary']['failed_tests']}")
        print(f"  Success rate: {report['summary']['success_rate']:.1f}%")
        print(
            f"  Critical tests: {report['summary']['critical_passed']}/{report['summary']['critical_tests']}"
        )

        if report["overall_status"] == "PRODUCTION_READY":
            print("\n✅ PRODUCTION READY: All critical validations passed")
            print("🚀 V9 CRM SYSTEM APPROVED FOR DEPLOYMENT")
            return True
        else:
            print("\n❌ NOT READY FOR PRODUCTION")
            print(f"🚨 Critical failures: {', '.join(self.critical_failures)}")
            print("💡 Fix critical issues before deployment")
            return False


def main():
    """Main entry point for final validation."""
    parser = argparse.ArgumentParser(description="V9 CRM Final Production Validation")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="full",
        help="Validation mode (quick=core tests only, full=comprehensive)",
    )

    args = parser.parse_args()

    validator = FinalValidator(mode=args.mode)
    success = validator.run_validation()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
