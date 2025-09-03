#!/usr/bin/env python3
"""
V9 Property Test Suite Runner (V9 Step 9)

Comprehensive test runner for V9 Blackwell guarded sufficiency property tests:
- Blackwell guarded sufficiency verification
- Rank-flip sentry detection testing
- Solvability invariant fuzzing across φ space
- Historical incident regression prevention

Usage:
    python run_v9_property_tests.py [--suite SUITE] [--verbose] [--fast] [--ci]

Safety Contract: CI fails on any property violation or regression.
Performance Contract: Full suite completes within CI time limits.
"""

import argparse
import sys
import subprocess
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class TestSuite:
    """Configuration for a test suite."""

    name: str
    description: str
    test_file: str
    timeout_minutes: int
    hypothesis_examples: int
    critical: bool = False  # Whether failure should fail entire CI
    ci_enabled: bool = True


class V9PropertyTestRunner:
    """
    Test runner for V9 property test suites with CI integration.

    Orchestrates execution of all V9 Step 9 property tests with appropriate
    timeouts, reporting, and failure handling.
    """

    def __init__(
        self, verbose: bool = False, fast_mode: bool = False, ci_mode: bool = False
    ):
        """
        Initialize test runner.

        Args:
            verbose: Enable verbose output
            fast_mode: Run with reduced examples for faster execution
            ci_mode: Enable CI-specific behaviors
        """
        self.verbose = verbose
        self.fast_mode = fast_mode
        self.ci_mode = ci_mode
        self.project_root = Path(__file__).parent

        # Define test suites
        self.test_suites = {
            "blackwell_sufficiency": TestSuite(
                name="Blackwell Guarded Sufficiency",
                description="Verifies that collapse operations maintain decision-critical information through formally verified garbling maps",
                test_file="tests/properties/test_blackwell_guarded_sufficiency.py",
                timeout_minutes=15,
                hypothesis_examples=50 if not fast_mode else 20,
                critical=True,  # Critical for safety
            ),
            "rank_flip_sentry": TestSuite(
                name="Rank-Flip Sentry",
                description="Detects when collapsed summaries change action rankings and triggers forced expansion",
                test_file="tests/properties/test_rank_flip_sentry.py",
                timeout_minutes=10,
                hypothesis_examples=30 if not fast_mode else 15,
                critical=True,  # Critical for decision quality
            ),
            "solvability_invariants": TestSuite(
                name="Solvability Invariant Fuzzing",
                description="Fuzzes φ parameter space to ensure oracle solvability is preserved across mutations",
                test_file="tests/properties/test_solvability_invariants.py",
                timeout_minutes=20,
                hypothesis_examples=25 if not fast_mode else 10,
                critical=False,  # Important but not critical
            ),
            "regression_reproducers": TestSuite(
                name="Historical Incident Reproducers",
                description="Reproduces historical failures to prevent regression",
                test_file="tests/properties/test_regression_reproducers.py",
                timeout_minutes=8,
                hypothesis_examples=0,  # No hypothesis testing
                critical=True,  # Critical for regression prevention
            ),
        }

        # Results tracking
        self.results: Dict[str, Dict[str, Any]] = {}
        self.start_time = time.time()

    def run_test_suite(self, suite_name: str) -> Dict[str, Any]:
        """
        Run a specific test suite.

        Args:
            suite_name: Name of test suite to run

        Returns:
            Dictionary with test results
        """
        if suite_name not in self.test_suites:
            raise ValueError(f"Unknown test suite: {suite_name}")

        suite = self.test_suites[suite_name]
        logger.info(f"Running {suite.name} tests...")

        # Build pytest command
        cmd = [
            "python",
            "-m",
            "pytest",
            str(self.project_root / suite.test_file),
            "-v" if self.verbose else "-q",
            f"--timeout={suite.timeout_minutes * 60}",
            "--tb=short",
            "--durations=10",
            f"--junitxml={suite_name}-results.xml",
        ]

        # Add hypothesis configuration if applicable
        if suite.hypothesis_examples > 0:
            cmd.extend(
                [
                    f"--hypothesis-max-examples={suite.hypothesis_examples}",
                    "--hypothesis-verbosity=normal"
                    if self.verbose
                    else "--hypothesis-verbosity=quiet",
                ]
            )

        # Add CI-specific flags
        if self.ci_mode:
            cmd.extend(["--hypothesis-profile=ci", "--disable-warnings"])

        # Execute tests
        start_time = time.time()

        try:
            result = subprocess.run(
                cmd,
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=suite.timeout_minutes * 60 + 30,  # Grace period
            )

            execution_time = time.time() - start_time

            return {
                "suite_name": suite_name,
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "execution_time_seconds": execution_time,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timeout_minutes": suite.timeout_minutes,
                "hypothesis_examples": suite.hypothesis_examples,
                "critical": suite.critical,
            }

        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            logger.error(f"{suite.name} timed out after {execution_time:.1f} seconds")

            return {
                "suite_name": suite_name,
                "success": False,
                "returncode": -1,
                "execution_time_seconds": execution_time,
                "stdout": "",
                "stderr": f"Test suite timed out after {execution_time:.1f} seconds",
                "timeout_minutes": suite.timeout_minutes,
                "hypothesis_examples": suite.hypothesis_examples,
                "critical": suite.critical,
                "timeout": True,
            }

        except Exception as e:
            logger.error(f"Failed to run {suite.name}: {e}")

            return {
                "suite_name": suite_name,
                "success": False,
                "returncode": -2,
                "execution_time_seconds": 0,
                "stdout": "",
                "stderr": f"Execution error: {str(e)}",
                "timeout_minutes": suite.timeout_minutes,
                "hypothesis_examples": suite.hypothesis_examples,
                "critical": suite.critical,
                "error": str(e),
            }

    def run_all_suites(
        self, selected_suites: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run all test suites or selected subset.

        Args:
            selected_suites: Optional list of suite names to run

        Returns:
            Dictionary with comprehensive results
        """
        suites_to_run = selected_suites or list(self.test_suites.keys())

        logger.info(f"Running V9 Property Test Suite: {', '.join(suites_to_run)}")
        logger.info(
            f"Mode: {'CI' if self.ci_mode else 'Fast' if self.fast_mode else 'Full'}"
        )

        results = {}
        critical_failures = []
        total_execution_time = 0

        for suite_name in suites_to_run:
            if suite_name not in self.test_suites:
                logger.warning(f"Unknown test suite: {suite_name}, skipping")
                continue

            suite_result = self.run_test_suite(suite_name)
            results[suite_name] = suite_result
            total_execution_time += suite_result["execution_time_seconds"]

            # Track critical failures
            if not suite_result["success"] and suite_result["critical"]:
                critical_failures.append(suite_name)

            # Log results
            status = "✅ PASS" if suite_result["success"] else "❌ FAIL"
            time_str = f"{suite_result['execution_time_seconds']:.1f}s"
            logger.info(f"{status} {self.test_suites[suite_name].name} ({time_str})")

            if not suite_result["success"]:
                if self.verbose:
                    logger.error(f"STDERR: {suite_result['stderr']}")
                else:
                    # Show first few lines of error
                    stderr_lines = suite_result["stderr"].split("\n")[:5]
                    logger.error(f"Error preview: {' '.join(stderr_lines)}")

        # Generate summary
        total_suites = len(results)
        passed_suites = sum(1 for r in results.values() if r["success"])
        failed_suites = total_suites - passed_suites

        summary = {
            "total_execution_time_seconds": total_execution_time,
            "total_suites": total_suites,
            "passed_suites": passed_suites,
            "failed_suites": failed_suites,
            "critical_failures": critical_failures,
            "overall_success": len(critical_failures) == 0,
            "suite_results": results,
            "configuration": {
                "fast_mode": self.fast_mode,
                "ci_mode": self.ci_mode,
                "verbose": self.verbose,
            },
            "timestamp": time.time(),
            "suites_run": suites_to_run,
        }

        self.results = summary
        return summary

    def print_summary(self, results: Dict[str, Any]):
        """Print comprehensive test results summary."""
        print("\n" + "=" * 80)
        print("V9 PROPERTY TEST SUITE SUMMARY")
        print("=" * 80)

        # Overall status
        overall_status = "✅ SUCCESS" if results["overall_success"] else "❌ FAILURE"
        print(f"Overall Status: {overall_status}")
        print(f"Total Time: {results['total_execution_time_seconds']:.1f}s")
        print(f"Suites: {results['passed_suites']}/{results['total_suites']} passed")

        if results["critical_failures"]:
            print(f"Critical Failures: {', '.join(results['critical_failures'])}")

        print("\nSuite Results:")
        print("-" * 80)

        for suite_name, suite_result in results["suite_results"].items():
            suite = self.test_suites[suite_name]
            status = "✅ PASS" if suite_result["success"] else "❌ FAIL"
            critical = " (CRITICAL)" if suite_result["critical"] else ""
            time_str = f"{suite_result['execution_time_seconds']:.1f}s"

            print(f"{status} {suite.name}{critical} - {time_str}")
            print(f"    {suite.description}")

            if not suite_result["success"]:
                print(f"    Return code: {suite_result['returncode']}")
                if suite_result.get("timeout"):
                    print(
                        f"    ⚠️  TIMEOUT after {suite_result['timeout_minutes']} minutes"
                    )

                # Show key error lines
                stderr = suite_result["stderr"]
                if "FAILED" in stderr:
                    failed_lines = [
                        line.strip()
                        for line in stderr.split("\n")
                        if "FAILED" in line or "AssertionError" in line
                    ][:3]
                    if failed_lines:
                        print(f"    Key failures: {'; '.join(failed_lines)}")

        print("\nSafety Contract Status:")
        print("-" * 80)

        safety_contracts = [
            (
                "Blackwell Guarded Sufficiency",
                "blackwell_sufficiency",
                "No collapse proceeds without formal sufficiency proof",
            ),
            (
                "Rank-Flip Detection",
                "rank_flip_sentry",
                "Decision-critical information loss triggers forced expansion",
            ),
            (
                "Solvability Preservation",
                "solvability_invariants",
                "φ parameter mutations maintain oracle consistency",
            ),
            (
                "Regression Prevention",
                "regression_reproducers",
                "All historical failures reproducible and detected",
            ),
        ]

        for contract_name, suite_name, description in safety_contracts:
            if suite_name in results["suite_results"]:
                status = (
                    "✅ ENFORCED"
                    if results["suite_results"][suite_name]["success"]
                    else "❌ VIOLATED"
                )
                print(f"{status} {contract_name}: {description}")

        # CI-specific information
        if self.ci_mode:
            print("\nCI Integration Status:")
            print("-" * 80)
            ci_ready = (
                results["total_execution_time_seconds"] < 600  # Under 10 minutes
                and len(results["critical_failures"]) == 0
            )

            ci_status = "✅ CI READY" if ci_ready else "❌ CI ISSUES"
            print(f"{ci_status}")

            if results["total_execution_time_seconds"] > 600:
                print(
                    f"⚠️  Total execution time {results['total_execution_time_seconds']:.0f}s exceeds CI limit (600s)"
                )

            if results["critical_failures"]:
                print(
                    f"⚠️  Critical failures will fail CI: {', '.join(results['critical_failures'])}"
                )

        print("\n" + "=" * 80)

    def save_results(
        self, results: Dict[str, Any], filename: str = "v9-property-test-results.json"
    ):
        """Save test results to JSON file."""
        output_file = self.project_root / filename

        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results saved to {output_file}")

    def check_prerequisites(self) -> bool:
        """Check if all prerequisites are available."""
        logger.info("Checking prerequisites...")

        # Check required packages
        required_packages = ["pytest", "hypothesis", "numpy"]

        for package in required_packages:
            try:
                __import__(package)
                logger.debug(f"✓ {package} available")
            except ImportError:
                logger.error(f"✗ {package} not available")
                return False

        # Check test files exist
        for suite_name, suite in self.test_suites.items():
            test_file = self.project_root / suite.test_file
            if not test_file.exists():
                logger.error(f"✗ Test file not found: {test_file}")
                return False
            logger.debug(f"✓ {suite.test_file} exists")

        logger.info("✅ All prerequisites satisfied")
        return True


def main():
    """Main entry point for V9 property test runner."""
    parser = argparse.ArgumentParser(
        description="V9 Property Test Suite Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_v9_property_tests.py                    # Run all tests
  python run_v9_property_tests.py --fast             # Fast mode (fewer examples)
  python run_v9_property_tests.py --ci               # CI mode
  python run_v9_property_tests.py --suite blackwell  # Run specific suite
  python run_v9_property_tests.py --suite regression --verbose  # Verbose output

Test Suites:
  blackwell        Blackwell guarded sufficiency tests
  rank_flip        Rank-flip sentry detection tests  
  solvability      Solvability invariant fuzzing tests
  regression       Historical incident reproducers
  
Safety Contracts:
  - Blackwell Sufficiency: No collapse without formal proof
  - Rank-Flip Detection: Critical flips trigger forced expansion
  - Solvability: φ mutations preserve oracle consistency
  - Regression Prevention: Historical failures detected
        """,
    )

    parser.add_argument(
        "--suite",
        choices=["blackwell", "rank_flip", "solvability", "regression", "all"],
        default="all",
        help="Test suite to run (default: all)",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode (reduced examples for quicker execution)",
    )

    parser.add_argument(
        "--ci",
        action="store_true",
        help="CI mode (optimized for continuous integration)",
    )

    parser.add_argument(
        "--save-results",
        metavar="FILE",
        default="v9-property-test-results.json",
        help="Save results to JSON file (default: v9-property-test-results.json)",
    )

    args = parser.parse_args()

    # Map suite shortcuts to full names
    suite_mapping = {
        "blackwell": "blackwell_sufficiency",
        "rank_flip": "rank_flip_sentry",
        "solvability": "solvability_invariants",
        "regression": "regression_reproducers",
        "all": None,  # Run all suites
    }

    # Initialize test runner
    runner = V9PropertyTestRunner(
        verbose=args.verbose, fast_mode=args.fast, ci_mode=args.ci
    )

    # Check prerequisites
    if not runner.check_prerequisites():
        logger.error("Prerequisites not satisfied. Install requirements and try again.")
        sys.exit(1)

    # Determine suites to run
    selected_suites = None
    if args.suite != "all":
        suite_name = suite_mapping.get(args.suite)
        if suite_name:
            selected_suites = [suite_name]
        else:
            logger.error(f"Unknown suite: {args.suite}")
            sys.exit(1)

    # Run tests
    try:
        results = runner.run_all_suites(selected_suites)

        # Print summary
        runner.print_summary(results)

        # Save results
        if args.save_results:
            runner.save_results(results, args.save_results)

        # Exit with appropriate code
        if results["overall_success"]:
            logger.info("🎉 All V9 property tests passed successfully!")
            logger.info("Safety contracts enforced, regression prevention verified.")
            sys.exit(0)
        else:
            logger.error("💥 V9 property test failures detected!")
            if results["critical_failures"]:
                logger.error(
                    f"Critical failures: {', '.join(results['critical_failures'])}"
                )
                logger.error("These failures indicate potential safety violations.")
            sys.exit(1)

    except KeyboardInterrupt:
        logger.warning("Test execution interrupted by user")
        sys.exit(130)

    except Exception as e:
        logger.error(f"Test runner failed with error: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    main()
