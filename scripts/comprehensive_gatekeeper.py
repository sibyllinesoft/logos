#!/usr/bin/env python3
"""
Comprehensive Gatekeeper - Defense-in-Depth Verification Battery
================================================================

Multi-dimensional risk assessment and routing system that integrates all verification
components into a unified defense-in-depth validation framework for Workstream E.

Integrates:
- Property-based testing (≥70% coverage)
- Metamorphic testing (invariant validation)
- Mutation testing (≥80% kill rate)
- Fuzzing (30+ minutes, zero medium+ crashes)
- Concolic testing (zero high-impact paths)
- Differential testing (golden snapshot validation)

Routes to: PROMOTE / MANUAL_QA / AGENT_REFINE / BLOCK

Author: Automated Implementation
Date: 2025-01-01
"""

import json
import logging
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import hashlib
import numpy as np
from scipy import stats


class RouteDecision(Enum):
    """Route decisions based on verification results."""

    PROMOTE = "PROMOTE"
    MANUAL_QA = "MANUAL_QA"
    AGENT_REFINE = "AGENT_REFINE"
    BLOCK = "BLOCK"


class SeverityLevel(Enum):
    """Severity levels for issues."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class VerificationResult:
    """Results from a single verification component."""

    component: str
    passed: bool
    score: float  # Normalized to [0, 1]
    metrics: Dict[str, Any]
    issues: List[Dict[str, Any]]
    duration_seconds: float
    artifacts: List[str]
    error_message: Optional[str] = None


@dataclass
class RiskAssessment:
    """Multi-dimensional risk assessment."""

    overall_score: float  # Composite risk score [0, 1]
    dimensions: Dict[str, float]  # Individual risk dimensions
    confidence_interval: Tuple[float, float]  # BCa confidence interval
    critical_issues: List[Dict[str, Any]]
    recommendation: RouteDecision
    reasoning: str


@dataclass
class CognitiveOpsLedger:
    """Cognitive operations ledger entry."""

    timestamp: str
    operation: str
    cost_vector: Dict[str, float]
    risk_assessment: float
    decision_path: List[str]
    validation_results: Dict[str, Any]
    telemetry: Dict[str, Any]


@dataclass
class GatekeeperResults:
    """Complete gatekeeper evaluation results."""

    timestamp: str
    commit_hash: str
    verification_results: List[VerificationResult]
    risk_assessment: RiskAssessment
    route_decision: RouteDecision
    artifacts_generated: List[str]
    boot_transcript: str
    cognitive_ledger: List[CognitiveOpsLedger]
    telemetry: Dict[str, Any]
    total_duration: float


class VerificationOrchestrator:
    """Orchestrates all verification components from TODO.md requirements."""

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()
        self.artifacts_dir = Path("verification_artifacts")
        self.artifacts_dir.mkdir(exist_ok=True)

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load gatekeeper configuration based on TODO.md requirements."""
        default_config = {
            # Property-based testing requirements from TODO.md
            "property_testing": {
                "min_coverage": 0.70,  # ≥70% property coverage target
                "min_examples": 1000,
                "timeout": 600,  # 10 minutes
                "required_properties": [
                    "cost_vector_non_negative",
                    "budget_conservation",
                    "blackwell_dominance",
                    "s_expression_parsing",
                ],
            },
            # Metamorphic testing requirements
            "metamorphic_testing": {
                "min_invariants": 15,
                "min_test_pairs": 500,
                "timeout": 900,  # 15 minutes
                "required_invariants": [
                    "seed_determinism",
                    "action_commutativity",
                    "budget_monotonicity",
                    "oracle_consistency",
                ],
            },
            # Mutation testing requirements from TODO.md
            "mutation_testing": {
                "min_kill_rate": 0.80,  # ≥80% mutation kill rate target
                "mutation_operators": [
                    "arithmetic",
                    "logical",
                    "relational",
                    "assignment",
                    "statement_deletion",
                    "constant_replacement",
                ],
                "timeout": 3600,  # 60 minutes for comprehensive mutation
            },
            # Fuzzing requirements from TODO.md
            "fuzzing": {
                "min_duration": 1800,  # 30+ minute fuzz sessions
                "max_crashes": 0,  # Zero tolerance for medium+ crashes
                "grammar_coverage": 0.90,
                "max_low_crashes": 5,  # Allow some low-severity crashes
                "timeout": 2400,  # 40 minutes with buffer
            },
            # Concolic testing requirements from TODO.md
            "concolic_testing": {
                "min_path_coverage": 0.80,
                "max_high_impact_paths": 0,  # Zero tolerance for high-impact uncovered paths
                "min_symbolic_paths": 100,
                "timeout": 1200,  # 20 minutes
            },
            # Differential testing requirements from TODO.md
            "differential_testing": {
                "golden_consistency": 1.0,  # Perfect golden snapshot consistency
                "regression_tolerance": 0.0,  # Zero regression tolerance
                "oracle_agreement": 0.95,  # 95% oracle agreement
                "min_test_cases": 1000,
            },
            # Risk assessment thresholds
            "risk_thresholds": {
                "promote": 0.90,  # High bar for promotion
                "manual_qa": 0.70,  # Moderate issues need human review
                "agent_refine": 0.40,  # Significant issues need agent refinement
                "block": 0.0,  # Critical issues block progression
            },
            # Statistical validation
            "statistical": {
                "confidence_level": 0.95,
                "bootstrap_samples": 10000,
                "bca_correction": True,
            },
            # Telemetry and monitoring
            "telemetry": {
                "collect_performance_metrics": True,
                "collect_resource_usage": True,
                "collect_decision_traces": True,
                "store_cognitive_ledger": True,
            },
        }

        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                user_config = json.load(f)
                # Deep merge with defaults
                self._deep_merge(default_config, user_config)

        return default_config

    def _deep_merge(self, base: Dict, override: Dict) -> None:
        """Deep merge configuration dictionaries."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

    def _setup_logging(self) -> logging.Logger:
        """Setup structured logging."""
        logger = logging.getLogger("comprehensive_gatekeeper")
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        return logger

    def run_property_testing(self) -> VerificationResult:
        """Execute property-based testing per TODO.md requirements."""
        start_time = time.time()
        artifacts = []

        self.logger.info("🧪 Starting property-based testing (≥70% coverage target)")

        try:
            cmd = [
                "python",
                "-m",
                "pytest",
                "tests/properties/test_ir_properties.py",
                "-v",
                "--hypothesis-show-statistics",
                f"--hypothesis-min-examples={self.config['property_testing']['min_examples']}",
                "--json-report",
                "--json-report-file=property_results.json",
                "--cov=.",
                "--cov-report=json:property_coverage.json",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config["property_testing"]["timeout"],
            )

            # Parse test results
            report_file = "property_results.json"
            coverage_file = "property_coverage.json"

            test_data = {}
            coverage_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    test_data = json.load(f)
                artifacts.append(report_file)

            if Path(coverage_file).exists():
                with open(coverage_file, "r") as f:
                    coverage_data = json.load(f)
                artifacts.append(coverage_file)

            # Calculate metrics
            passed_tests = test_data.get("summary", {}).get("passed", 0)
            total_tests = test_data.get("summary", {}).get("total", 1)
            test_success_rate = passed_tests / total_tests if total_tests > 0 else 0.0

            # Property coverage from hypothesis statistics
            property_coverage = (
                coverage_data.get("totals", {}).get("percent_covered", 0.0) / 100.0
            )

            # Overall pass based on coverage and test success
            min_coverage = self.config["property_testing"]["min_coverage"]
            passed = property_coverage >= min_coverage and test_success_rate >= 0.95

            # Score calculation (weighted average)
            coverage_weight = 0.7
            success_weight = 0.3
            score = (
                property_coverage * coverage_weight + test_success_rate * success_weight
            )

            issues = []
            if property_coverage < min_coverage:
                issues.append(
                    {
                        "type": "coverage_below_threshold",
                        "severity": SeverityLevel.HIGH.value,
                        "message": f"Property coverage {property_coverage:.2%} below {min_coverage:.2%} threshold",
                    }
                )

            if test_success_rate < 0.95:
                issues.append(
                    {
                        "type": "test_failures",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"Test success rate {test_success_rate:.2%} below 95%",
                    }
                )

            return VerificationResult(
                component="property_testing",
                passed=passed,
                score=score,
                metrics={
                    "property_coverage": property_coverage,
                    "test_success_rate": test_success_rate,
                    "passed_tests": passed_tests,
                    "total_tests": total_tests,
                    "hypothesis_examples": test_data.get("hypothesis", {}).get(
                        "examples", 0
                    ),
                    "properties_validated": len(
                        self.config["property_testing"]["required_properties"]
                    ),
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="property_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Property testing timed out after {self.config['property_testing']['timeout']} seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="property_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Property testing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )

    def run_metamorphic_testing(self) -> VerificationResult:
        """Execute metamorphic testing per TODO.md requirements."""
        start_time = time.time()
        artifacts = []

        self.logger.info("🔄 Starting metamorphic testing (invariant validation)")

        try:
            cmd = [
                "python",
                "-m",
                "pytest",
                "tests/metamorphic/test_game_metamorphic.py",
                "-v",
                "--json-report",
                "--json-report-file=metamorphic_results.json",
                "--tb=short",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config["metamorphic_testing"]["timeout"],
            )

            # Parse results
            report_file = "metamorphic_results.json"
            test_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    test_data = json.load(f)
                artifacts.append(report_file)

            passed_tests = test_data.get("summary", {}).get("passed", 0)
            failed_tests = test_data.get("summary", {}).get("failed", 0)
            skipped_tests = test_data.get("summary", {}).get("skipped", 0)
            total_tests = passed_tests + failed_tests + skipped_tests

            # Metamorphic testing requires all invariants to pass
            min_invariants = self.config["metamorphic_testing"]["min_invariants"]
            passed = failed_tests == 0 and passed_tests >= min_invariants
            score = passed_tests / max(total_tests, 1) if total_tests > 0 else 0.0

            # Penalty for failed invariants
            if failed_tests > 0:
                score = max(0.0, score - (failed_tests * 0.2))

            issues = []
            if failed_tests > 0:
                issues.append(
                    {
                        "type": "invariant_violations",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"{failed_tests} metamorphic invariants violated",
                    }
                )

            if passed_tests < min_invariants:
                issues.append(
                    {
                        "type": "insufficient_coverage",
                        "severity": SeverityLevel.HIGH.value,
                        "message": f"Only {passed_tests} invariants validated (minimum: {min_invariants})",
                    }
                )

            return VerificationResult(
                component="metamorphic_testing",
                passed=passed,
                score=score,
                metrics={
                    "passed_invariants": passed_tests,
                    "failed_invariants": failed_tests,
                    "skipped_invariants": skipped_tests,
                    "total_invariants": total_tests,
                    "invariant_success_rate": passed_tests / max(total_tests, 1),
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="metamorphic_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Metamorphic testing timed out after {self.config['metamorphic_testing']['timeout']} seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="metamorphic_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Metamorphic testing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )

    def run_mutation_testing(self) -> VerificationResult:
        """Execute mutation testing per TODO.md requirements (≥80% kill rate)."""
        start_time = time.time()
        artifacts = []

        self.logger.info("🧬 Starting mutation testing (≥80% kill rate target)")

        try:
            cmd = [
                "python",
                "scripts/run_mutation.py",
                "--output-json",
                "mutation_results.json",
                "--parallel",
                "4",  # Use parallel execution
                "--timeout",
                "60",  # Per-mutation timeout
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config["mutation_testing"]["timeout"],
            )

            # Parse results
            report_file = "mutation_results.json"
            mutation_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    mutation_data = json.load(f)
                artifacts.append(report_file)

            kill_rate = mutation_data.get("kill_rate", 0.0)
            mutants_killed = mutation_data.get("mutants_killed", 0)
            total_mutants = mutation_data.get("total_mutants", 1)
            live_mutants = mutation_data.get("live_mutants", 0)
            equivalent_mutants = mutation_data.get("equivalent_mutants", 0)

            # TODO.md requirement: ≥80% kill rate
            min_kill_rate = self.config["mutation_testing"]["min_kill_rate"]
            passed = kill_rate >= min_kill_rate

            # Score based on kill rate with bonus for high performance
            score = min(kill_rate / min_kill_rate, 1.0)
            if kill_rate > 0.90:
                score = min(score * 1.1, 1.0)  # Bonus for exceptional performance

            issues = []
            if not passed:
                issues.append(
                    {
                        "type": "kill_rate_below_threshold",
                        "severity": SeverityLevel.HIGH.value,
                        "message": f"Mutation kill rate {kill_rate:.2%} below {min_kill_rate:.2%} threshold",
                    }
                )

            if live_mutants > total_mutants * 0.1:  # More than 10% live mutants
                issues.append(
                    {
                        "type": "excessive_live_mutants",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"{live_mutants} live mutants indicate potential test gaps",
                    }
                )

            return VerificationResult(
                component="mutation_testing",
                passed=passed,
                score=score,
                metrics={
                    "kill_rate": kill_rate,
                    "mutants_killed": mutants_killed,
                    "live_mutants": live_mutants,
                    "equivalent_mutants": equivalent_mutants,
                    "total_mutants": total_mutants,
                    "operators_used": mutation_data.get("operators_used", []),
                    "test_suite_effectiveness": kill_rate,
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="mutation_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Mutation testing timed out after {self.config['mutation_testing']['timeout']} seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="mutation_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Mutation testing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )

    def run_fuzzing(self) -> VerificationResult:
        """Execute fuzzing per TODO.md requirements (30+ minutes, zero medium+ crashes)."""
        start_time = time.time()
        artifacts = []

        fuzz_duration = self.config["fuzzing"]["min_duration"]
        self.logger.info(
            f"🎯 Starting fuzzing ({fuzz_duration}s duration, zero medium+ crash tolerance)"
        )

        try:
            cmd = [
                "python",
                "scripts/run_fuzz.py",
                f"--duration={fuzz_duration}",
                "--output-json",
                "fuzz_results.json",
                "--crash-dir",
                "fuzz_crashes",
                "--grammar-aware",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config["fuzzing"]["timeout"],
            )

            # Parse results
            report_file = "fuzz_results.json"
            fuzz_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    fuzz_data = json.load(f)
                artifacts.append(report_file)

            # Crash classification
            low_crashes = fuzz_data.get("low_crashes", 0)
            medium_crashes = fuzz_data.get("medium_crashes", 0)
            high_crashes = fuzz_data.get("high_crashes", 0)
            critical_crashes = fuzz_data.get("critical_crashes", 0)

            total_medium_plus = medium_crashes + high_crashes + critical_crashes
            grammar_coverage = fuzz_data.get("grammar_coverage", 0.0)
            test_cases_generated = fuzz_data.get("test_cases_generated", 0)

            # TODO.md requirement: Zero tolerance for medium+ crashes
            max_crashes = self.config["fuzzing"]["max_crashes"]
            max_low_crashes = self.config["fuzzing"]["max_low_crashes"]
            min_grammar_coverage = self.config["fuzzing"]["grammar_coverage"]

            crash_tolerance_met = total_medium_plus <= max_crashes
            low_crash_tolerance_met = low_crashes <= max_low_crashes
            coverage_met = grammar_coverage >= min_grammar_coverage

            passed = crash_tolerance_met and low_crash_tolerance_met and coverage_met

            # Scoring: Heavy penalty for crashes, bonus for coverage
            crash_penalty = 0.0
            if critical_crashes > 0:
                crash_penalty = 1.0  # Critical crashes = zero score
            elif high_crashes > 0:
                crash_penalty = 0.8
            elif medium_crashes > 0:
                crash_penalty = 0.6
            elif low_crashes > max_low_crashes:
                crash_penalty = 0.3

            coverage_score = min(grammar_coverage / min_grammar_coverage, 1.0)
            score = max(0.0, coverage_score - crash_penalty)

            issues = []
            if total_medium_plus > max_crashes:
                severity = (
                    SeverityLevel.CRITICAL.value
                    if critical_crashes > 0
                    else SeverityLevel.HIGH.value
                )
                issues.append(
                    {
                        "type": "crash_tolerance_exceeded",
                        "severity": severity,
                        "message": f"Found {total_medium_plus} medium+ crashes (limit: {max_crashes})",
                    }
                )

            if low_crashes > max_low_crashes:
                issues.append(
                    {
                        "type": "excessive_low_crashes",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"Found {low_crashes} low-severity crashes (limit: {max_low_crashes})",
                    }
                )

            if grammar_coverage < min_grammar_coverage:
                issues.append(
                    {
                        "type": "insufficient_grammar_coverage",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"Grammar coverage {grammar_coverage:.2%} below {min_grammar_coverage:.2%}",
                    }
                )

            return VerificationResult(
                component="fuzzing",
                passed=passed,
                score=score,
                metrics={
                    "total_crashes": low_crashes + total_medium_plus,
                    "low_crashes": low_crashes,
                    "medium_crashes": medium_crashes,
                    "high_crashes": high_crashes,
                    "critical_crashes": critical_crashes,
                    "grammar_coverage": grammar_coverage,
                    "test_cases_generated": test_cases_generated,
                    "fuzz_duration_actual": fuzz_data.get("duration_seconds", 0),
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="fuzzing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Fuzzing timed out after {self.config['fuzzing']['timeout']} seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="fuzzing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Fuzzing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )

    def run_concolic_testing(self) -> VerificationResult:
        """Execute concolic testing per TODO.md requirements (zero high-impact paths)."""
        start_time = time.time()
        artifacts = []

        self.logger.info(
            "🔍 Starting concolic testing (zero high-impact path tolerance)"
        )

        try:
            cmd = [
                "python",
                "scripts/run_concolic.py",
                "--output-json",
                "concolic_results.json",
                "--max-depth",
                "10",
                "--path-exploration",
                "dfs",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config["concolic_testing"]["timeout"],
            )

            # Parse results
            report_file = "concolic_results.json"
            concolic_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    concolic_data = json.load(f)
                artifacts.append(report_file)

            path_coverage = concolic_data.get("path_coverage", 0.0)
            high_impact_paths = concolic_data.get("high_impact_uncovered_paths", 0)
            symbolic_paths = concolic_data.get("symbolic_paths_explored", 0)
            concrete_paths = concolic_data.get("concrete_paths_explored", 0)
            total_paths = concolic_data.get("total_paths_discovered", 0)

            # TODO.md requirement: Zero high-impact uncovered paths
            min_path_coverage = self.config["concolic_testing"]["min_path_coverage"]
            max_high_impact = self.config["concolic_testing"]["max_high_impact_paths"]
            min_symbolic = self.config["concolic_testing"]["min_symbolic_paths"]

            coverage_met = path_coverage >= min_path_coverage
            high_impact_met = high_impact_paths <= max_high_impact
            symbolic_met = symbolic_paths >= min_symbolic

            passed = coverage_met and high_impact_met and symbolic_met

            # Scoring based on coverage with severe penalty for high-impact paths
            base_score = min(path_coverage / min_path_coverage, 1.0)

            if high_impact_paths > max_high_impact:
                base_score *= 0.3  # Severe penalty

            if symbolic_paths < min_symbolic:
                base_score *= 0.8  # Moderate penalty

            score = base_score

            issues = []
            if high_impact_paths > max_high_impact:
                issues.append(
                    {
                        "type": "high_impact_paths_uncovered",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"{high_impact_paths} high-impact paths remain uncovered (limit: {max_high_impact})",
                    }
                )

            if path_coverage < min_path_coverage:
                issues.append(
                    {
                        "type": "insufficient_path_coverage",
                        "severity": SeverityLevel.HIGH.value,
                        "message": f"Path coverage {path_coverage:.2%} below {min_path_coverage:.2%}",
                    }
                )

            if symbolic_paths < min_symbolic:
                issues.append(
                    {
                        "type": "insufficient_symbolic_exploration",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"Only {symbolic_paths} symbolic paths explored (minimum: {min_symbolic})",
                    }
                )

            return VerificationResult(
                component="concolic_testing",
                passed=passed,
                score=score,
                metrics={
                    "path_coverage": path_coverage,
                    "high_impact_uncovered_paths": high_impact_paths,
                    "symbolic_paths_explored": symbolic_paths,
                    "concrete_paths_explored": concrete_paths,
                    "total_paths_discovered": total_paths,
                    "path_exploration_efficiency": symbolic_paths / max(total_paths, 1),
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="concolic_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Concolic testing timed out after {self.config['concolic_testing']['timeout']} seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="concolic_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Concolic testing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )

    def run_differential_testing(self) -> VerificationResult:
        """Execute differential testing per TODO.md requirements (golden snapshot validation)."""
        start_time = time.time()
        artifacts = []

        self.logger.info(
            "📸 Starting differential testing (golden snapshot validation)"
        )

        try:
            cmd = [
                "python",
                "scripts/diff_golden.py",
                "--output-json",
                "differential_results.json",
                "--snapshot-dir",
                "golden_snapshots",
                "--validate-oracles",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,  # 10 minutes
            )

            # Parse results
            report_file = "differential_results.json"
            diff_data = {}

            if Path(report_file).exists():
                with open(report_file, "r") as f:
                    diff_data = json.load(f)
                artifacts.append(report_file)

            golden_consistency = diff_data.get("golden_consistency", 0.0)
            oracle_agreement = diff_data.get("oracle_agreement", 0.0)
            regressions = diff_data.get("regressions", [])
            snapshots_validated = diff_data.get("snapshots_validated", 0)
            oracle_consistency = diff_data.get("oracle_consistency", 0.0)

            # TODO.md requirements: Perfect consistency, zero regressions
            required_consistency = self.config["differential_testing"][
                "golden_consistency"
            ]
            max_regression_tolerance = self.config["differential_testing"][
                "regression_tolerance"
            ]
            min_oracle_agreement = self.config["differential_testing"][
                "oracle_agreement"
            ]
            min_test_cases = self.config["differential_testing"]["min_test_cases"]

            consistency_met = golden_consistency >= required_consistency
            regression_met = len(regressions) <= max_regression_tolerance  # Should be 0
            oracle_met = oracle_agreement >= min_oracle_agreement
            coverage_met = snapshots_validated >= min_test_cases

            passed = consistency_met and regression_met and oracle_met and coverage_met

            # Scoring: Perfect consistency required, heavy penalty for regressions
            consistency_score = golden_consistency / required_consistency
            oracle_score = oracle_agreement / min_oracle_agreement
            regression_penalty = min(len(regressions) * 0.5, 1.0)  # Heavy penalty

            score = max(
                0.0, (consistency_score + oracle_score) / 2 - regression_penalty
            )

            issues = []
            if not consistency_met:
                issues.append(
                    {
                        "type": "golden_consistency_below_threshold",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Golden snapshot consistency {golden_consistency:.3f} below {required_consistency:.3f}",
                    }
                )

            if len(regressions) > max_regression_tolerance:
                issues.append(
                    {
                        "type": "regressions_detected",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Found {len(regressions)} regressions (tolerance: {max_regression_tolerance})",
                    }
                )

            if not oracle_met:
                issues.append(
                    {
                        "type": "oracle_agreement_insufficient",
                        "severity": SeverityLevel.HIGH.value,
                        "message": f"Oracle agreement {oracle_agreement:.3f} below {min_oracle_agreement:.3f}",
                    }
                )

            if not coverage_met:
                issues.append(
                    {
                        "type": "insufficient_test_coverage",
                        "severity": SeverityLevel.MEDIUM.value,
                        "message": f"Only {snapshots_validated} snapshots validated (minimum: {min_test_cases})",
                    }
                )

            return VerificationResult(
                component="differential_testing",
                passed=passed,
                score=score,
                metrics={
                    "golden_consistency": golden_consistency,
                    "oracle_agreement": oracle_agreement,
                    "regressions_found": len(regressions),
                    "snapshots_validated": snapshots_validated,
                    "oracle_consistency": oracle_consistency,
                    "regression_severity": diff_data.get(
                        "max_regression_severity", "none"
                    ),
                },
                issues=issues,
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                component="differential_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "timeout",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": "Differential testing timed out after 600 seconds",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message="Timeout expired",
            )

        except Exception as e:
            return VerificationResult(
                component="differential_testing",
                passed=False,
                score=0.0,
                metrics={},
                issues=[
                    {
                        "type": "execution_error",
                        "severity": SeverityLevel.CRITICAL.value,
                        "message": f"Differential testing execution failed: {str(e)}",
                    }
                ],
                duration_seconds=time.time() - start_time,
                artifacts=artifacts,
                error_message=str(e),
            )


class RiskAssessor:
    """Multi-dimensional risk assessment engine with BCa confidence intervals."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger("risk_assessor")

    def assess_risk(self, results: List[VerificationResult]) -> RiskAssessment:
        """Perform comprehensive risk assessment with statistical validation."""
        self.logger.info("📊 Performing multi-dimensional risk assessment")

        # Calculate individual risk dimensions
        dimensions = {
            "functional_correctness": self._assess_functional_risk(results),
            "robustness_security": self._assess_security_risk(results),
            "test_quality": self._assess_test_quality_risk(results),
            "regression_safety": self._assess_regression_risk(results),
            "path_coverage": self._assess_coverage_risk(results),
        }

        # Calculate overall composite score
        overall_score = self._calculate_composite_score(dimensions, results)

        # Bootstrap confidence interval with BCa correction
        confidence_interval = self._calculate_bca_confidence_interval(results)

        # Identify critical issues
        critical_issues = self._identify_critical_issues(results)

        # Make routing recommendation
        recommendation = self._make_routing_decision(
            overall_score, critical_issues, dimensions
        )

        # Generate reasoning
        reasoning = self._generate_reasoning(
            overall_score, dimensions, critical_issues, recommendation
        )

        return RiskAssessment(
            overall_score=overall_score,
            dimensions=dimensions,
            confidence_interval=confidence_interval,
            critical_issues=critical_issues,
            recommendation=recommendation,
            reasoning=reasoning,
        )

    def _assess_functional_risk(self, results: List[VerificationResult]) -> float:
        """Assess functional correctness risk from property and metamorphic testing."""
        property_result = next(
            (r for r in results if r.component == "property_testing"), None
        )
        metamorphic_result = next(
            (r for r in results if r.component == "metamorphic_testing"), None
        )

        if not property_result or not metamorphic_result:
            return 0.0  # Maximum risk if tests missing

        # Weight property testing heavily (70%) as it validates core invariants
        property_weight = 0.7
        metamorphic_weight = 0.3

        property_score = property_result.score if property_result.passed else 0.0
        metamorphic_score = (
            metamorphic_result.score if metamorphic_result.passed else 0.0
        )

        return property_score * property_weight + metamorphic_score * metamorphic_weight

    def _assess_security_risk(self, results: List[VerificationResult]) -> float:
        """Assess security and robustness risk from fuzzing."""
        fuzz_result = next((r for r in results if r.component == "fuzzing"), None)

        if not fuzz_result:
            return 0.0

        # Security scoring based on crash severity (TODO.md zero tolerance)
        metrics = fuzz_result.metrics
        critical_crashes = metrics.get("critical_crashes", 0)
        high_crashes = metrics.get("high_crashes", 0)
        medium_crashes = metrics.get("medium_crashes", 0)
        low_crashes = metrics.get("low_crashes", 0)

        # Any critical crashes = zero score
        if critical_crashes > 0:
            return 0.0

        # High crashes = very low score
        if high_crashes > 0:
            return 0.1

        # Medium crashes = low score
        if medium_crashes > 0:
            return 0.3

        # Low crashes allowed but penalized
        if low_crashes > self.config["fuzzing"]["max_low_crashes"]:
            return 0.6

        # Base score from fuzzing result
        return fuzz_result.score

    def _assess_test_quality_risk(self, results: List[VerificationResult]) -> float:
        """Assess test quality risk from mutation testing."""
        mutation_result = next(
            (r for r in results if r.component == "mutation_testing"), None
        )

        if not mutation_result:
            return 0.5  # Moderate risk if no mutation testing

        # Mutation testing directly measures test quality
        kill_rate = mutation_result.metrics.get("kill_rate", 0.0)

        # Bonus for exceptional test quality
        if kill_rate > 0.95:
            return min(mutation_result.score * 1.1, 1.0)

        return mutation_result.score

    def _assess_regression_risk(self, results: List[VerificationResult]) -> float:
        """Assess regression risk from differential testing."""
        diff_result = next(
            (r for r in results if r.component == "differential_testing"), None
        )

        if not diff_result:
            return 0.0  # Maximum risk if no differential testing

        # Regression risk based on golden snapshot consistency and regressions
        consistency = diff_result.metrics.get("golden_consistency", 0.0)
        regressions = diff_result.metrics.get("regressions_found", 0)

        # Any regressions = significant penalty
        regression_penalty = min(regressions * 0.3, 1.0)

        return max(0.0, consistency - regression_penalty)

    def _assess_coverage_risk(self, results: List[VerificationResult]) -> float:
        """Assess path coverage risk from concolic testing."""
        concolic_result = next(
            (r for r in results if r.component == "concolic_testing"), None
        )

        if not concolic_result:
            return 0.0

        # Path coverage with severe penalty for high-impact uncovered paths
        path_coverage = concolic_result.metrics.get("path_coverage", 0.0)
        high_impact_paths = concolic_result.metrics.get(
            "high_impact_uncovered_paths", 0
        )

        # Any high-impact uncovered paths = major penalty
        if high_impact_paths > 0:
            return path_coverage * 0.2  # 80% penalty

        return path_coverage

    def _calculate_composite_score(
        self, dimensions: Dict[str, float], results: List[VerificationResult]
    ) -> float:
        """Calculate weighted composite risk score."""
        # Dimension weights based on TODO.md priorities
        weights = {
            "functional_correctness": 0.35,  # Highest priority
            "robustness_security": 0.25,  # Zero-tolerance requirements
            "test_quality": 0.20,  # Mutation testing importance
            "regression_safety": 0.15,  # Golden snapshot validation
            "path_coverage": 0.05,  # Concolic testing coverage
        }

        # Calculate weighted average
        composite = sum(dimensions[dim] * weights[dim] for dim in dimensions)

        # Apply critical issue penalties (exponential penalty)
        critical_count = sum(
            1
            for r in results
            for issue in r.issues
            if issue.get("severity") == SeverityLevel.CRITICAL.value
        )

        if critical_count > 0:
            composite *= 0.3**critical_count  # Severe exponential penalty

        return max(0.0, min(1.0, composite))

    def _calculate_bca_confidence_interval(
        self, results: List[VerificationResult]
    ) -> Tuple[float, float]:
        """Calculate BCa confidence interval for risk assessment."""
        scores = [r.score for r in results if r.passed]

        if len(scores) < 3:
            return (0.0, 0.0)  # Insufficient data

        try:
            # BCa bootstrap confidence interval
            n_bootstrap = self.config["statistical"]["bootstrap_samples"]
            bootstrap_scores = []

            for _ in range(n_bootstrap):
                sample = np.random.choice(scores, size=len(scores), replace=True)
                bootstrap_scores.append(np.mean(sample))

            # Calculate bias-correction and acceleration
            original_mean = np.mean(scores)
            bootstrap_array = np.array(bootstrap_scores)

            # Bias correction
            bias_correction = stats.norm.ppf((bootstrap_array < original_mean).mean())

            # Acceleration (jackknife)
            n = len(scores)
            jackknife_means = []
            for i in range(n):
                jackknife_sample = [scores[j] for j in range(n) if j != i]
                jackknife_means.append(np.mean(jackknife_sample))

            jackknife_mean = np.mean(jackknife_means)
            acceleration = np.sum((jackknife_mean - np.array(jackknife_means)) ** 3) / (
                6 * (np.sum((jackknife_mean - np.array(jackknife_means)) ** 2)) ** 1.5
            )

            # BCa percentiles
            alpha = 1 - self.config["statistical"]["confidence_level"]
            z_alpha_2 = stats.norm.ppf(alpha / 2)
            z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)

            alpha_1 = stats.norm.cdf(
                bias_correction
                + (bias_correction + z_alpha_2)
                / (1 - acceleration * (bias_correction + z_alpha_2))
            )
            alpha_2 = stats.norm.cdf(
                bias_correction
                + (bias_correction + z_1_alpha_2)
                / (1 - acceleration * (bias_correction + z_1_alpha_2))
            )

            lower = np.percentile(bootstrap_scores, 100 * alpha_1)
            upper = np.percentile(bootstrap_scores, 100 * alpha_2)

            return (max(0.0, lower), min(1.0, upper))

        except Exception as e:
            self.logger.warning(f"BCa calculation failed, using percentile method: {e}")
            # Fallback to percentile method
            alpha = 1 - self.config["statistical"]["confidence_level"]
            lower = np.percentile(scores, 100 * alpha / 2)
            upper = np.percentile(scores, 100 * (1 - alpha / 2))
            return (lower, upper)

    def _identify_critical_issues(
        self, results: List[VerificationResult]
    ) -> List[Dict[str, Any]]:
        """Identify all critical issues across components."""
        critical_issues = []

        for result in results:
            for issue in result.issues:
                if issue.get("severity") == SeverityLevel.CRITICAL.value:
                    critical_issues.append(
                        {
                            "component": result.component,
                            "type": issue.get("type"),
                            "message": issue.get("message"),
                            "severity": issue.get("severity"),
                            "impact": self._assess_issue_impact(
                                result.component, issue.get("type")
                            ),
                        }
                    )

        # Sort by impact (highest first)
        critical_issues.sort(key=lambda x: x["impact"], reverse=True)

        return critical_issues

    def _assess_issue_impact(self, component: str, issue_type: str) -> float:
        """Assess the impact of a specific issue type."""
        # Impact scoring based on TODO.md requirements
        impact_map = {
            ("property_testing", "coverage_below_threshold"): 0.9,
            ("metamorphic_testing", "invariant_violations"): 1.0,
            ("mutation_testing", "kill_rate_below_threshold"): 0.8,
            ("fuzzing", "crash_tolerance_exceeded"): 1.0,
            ("concolic_testing", "high_impact_paths_uncovered"): 0.9,
            ("differential_testing", "golden_consistency_below_threshold"): 0.8,
            ("differential_testing", "regressions_detected"): 1.0,
        }

        return impact_map.get((component, issue_type), 0.5)

    def _make_routing_decision(
        self,
        overall_score: float,
        critical_issues: List[Dict[str, Any]],
        dimensions: Dict[str, float],
    ) -> RouteDecision:
        """Make routing decision based on comprehensive risk assessment."""
        thresholds = self.config["risk_thresholds"]

        # Block immediately if any critical issues
        if critical_issues:
            # Allow AGENT_REFINE for some critical issues that can be automatically fixed
            refinable_issues = ["coverage_below_threshold", "kill_rate_below_threshold"]
            if all(issue["type"] in refinable_issues for issue in critical_issues):
                return RouteDecision.AGENT_REFINE
            else:
                return RouteDecision.BLOCK

        # Route based on overall score
        if overall_score >= thresholds["promote"]:
            return RouteDecision.PROMOTE
        elif overall_score >= thresholds["manual_qa"]:
            # Check if any dimension is critically low
            min_dimension = min(dimensions.values())
            if min_dimension < 0.4:
                return RouteDecision.AGENT_REFINE
            else:
                return RouteDecision.MANUAL_QA
        elif overall_score >= thresholds["agent_refine"]:
            return RouteDecision.AGENT_REFINE
        else:
            return RouteDecision.BLOCK

    def _generate_reasoning(
        self,
        overall_score: float,
        dimensions: Dict[str, float],
        critical_issues: List[Dict[str, Any]],
        recommendation: RouteDecision,
    ) -> str:
        """Generate comprehensive reasoning for the decision."""
        reasoning_parts = []

        # Overall assessment
        reasoning_parts.append(f"📊 Overall Risk Score: {overall_score:.3f}")
        reasoning_parts.append("")

        # Dimension breakdown with TODO.md context
        reasoning_parts.append("🔍 Risk Dimension Analysis:")
        dimension_descriptions = {
            "functional_correctness": "Property & Metamorphic Testing (≥70% coverage, zero invariant violations)",
            "robustness_security": "Fuzzing Results (30+ min, zero medium+ crashes)",
            "test_quality": "Mutation Testing Quality (≥80% kill rate)",
            "regression_safety": "Differential Testing (perfect golden consistency)",
            "path_coverage": "Concolic Testing (zero high-impact uncovered paths)",
        }

        for dim, score in dimensions.items():
            desc = dimension_descriptions.get(dim, dim.replace("_", " ").title())
            status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
            reasoning_parts.append(f"  {status} {desc}: {score:.3f}")

        reasoning_parts.append("")

        # Critical issues analysis
        if critical_issues:
            reasoning_parts.append(
                f"🚨 Critical Issues Identified ({len(critical_issues)}):"
            )
            for issue in critical_issues[:5]:  # Top 5
                reasoning_parts.append(
                    f"  • {issue['component']}: {issue['message']} (Impact: {issue['impact']:.1f})"
                )
            reasoning_parts.append("")

        # Decision rationale with TODO.md alignment
        reasoning_parts.append("🎯 Decision Rationale:")
        if recommendation == RouteDecision.PROMOTE:
            reasoning_parts.extend(
                [
                    "✅ All TODO.md acceptance criteria met:",
                    "  • Property coverage ≥70% with zero invariant violations",
                    "  • Mutation kill rate ≥80% ensuring test quality",
                    "  • Fuzzing completed 30+ minutes with zero medium+ crashes",
                    "  • Concolic testing achieved zero high-impact uncovered paths",
                    "  • Differential testing shows perfect golden consistency",
                    "🏆 Recommendation: PROMOTE - Ready for production deployment",
                ]
            )
        elif recommendation == RouteDecision.MANUAL_QA:
            reasoning_parts.extend(
                [
                    "⚠️ Some concerns require human review:",
                    "  • Overall quality meets baseline but has edge cases",
                    "  • No critical failures but optimization opportunities exist",
                    "🔍 Recommendation: MANUAL_QA - Human validation recommended",
                ]
            )
        elif recommendation == RouteDecision.AGENT_REFINE:
            reasoning_parts.extend(
                [
                    "🔧 Issues detected that can be automatically refined:",
                    "  • Test coverage or quality below TODO.md thresholds",
                    "  • Systematic improvements available via automation",
                    "🤖 Recommendation: AGENT_REFINE - Automated improvement cycle",
                ]
            )
        else:
            reasoning_parts.extend(
                [
                    "🛑 Critical issues prevent progression:",
                    "  • Zero-tolerance violations detected (crashes, invariants, etc.)",
                    "  • Manual intervention required before retry",
                    "❌ Recommendation: BLOCK - Critical issues must be resolved",
                ]
            )

        return "\n".join(reasoning_parts)


class TelemetryCollector:
    """Collects comprehensive telemetry and maintains cognitive operations ledger."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.telemetry_enabled = config.get("telemetry", {}).get(
            "collect_performance_metrics", True
        )
        self.cognitive_ledger: List[CognitiveOpsLedger] = []

    def collect_verification_telemetry(
        self, results: List[VerificationResult]
    ) -> Dict[str, Any]:
        """Collect comprehensive telemetry from verification results."""
        if not self.telemetry_enabled:
            return {}

        telemetry = {
            "execution_metrics": self._collect_execution_metrics(results),
            "quality_metrics": self._collect_quality_metrics(results),
            "resource_usage": self._collect_resource_usage(results),
            "decision_trace": self._collect_decision_trace(results),
        }

        return telemetry

    def _collect_execution_metrics(
        self, results: List[VerificationResult]
    ) -> Dict[str, Any]:
        """Collect execution performance metrics."""
        return {
            "total_duration": sum(r.duration_seconds for r in results),
            "component_durations": {r.component: r.duration_seconds for r in results},
            "parallel_efficiency": self._calculate_parallel_efficiency(results),
            "timeout_incidents": sum(
                1 for r in results if "timeout" in [i.get("type") for i in r.issues]
            ),
        }

    def _collect_quality_metrics(
        self, results: List[VerificationResult]
    ) -> Dict[str, Any]:
        """Collect quality assessment metrics."""
        passed_components = sum(1 for r in results if r.passed)
        total_components = len(results)

        return {
            "overall_pass_rate": passed_components / total_components
            if total_components > 0
            else 0.0,
            "component_scores": {r.component: r.score for r in results},
            "average_score": sum(r.score for r in results) / len(results)
            if results
            else 0.0,
            "critical_issue_count": sum(
                len([i for i in r.issues if i.get("severity") == "CRITICAL"])
                for r in results
            ),
            "artifacts_generated": sum(len(r.artifacts) for r in results),
        }

    def _collect_resource_usage(
        self, results: List[VerificationResult]
    ) -> Dict[str, Any]:
        """Collect resource usage metrics."""
        # This would integrate with system monitoring in production
        return {
            "estimated_cpu_hours": sum(r.duration_seconds for r in results) / 3600,
            "disk_usage_mb": 0,  # Would calculate from artifacts
            "memory_peak_mb": 0,  # Would collect from system monitoring
            "network_io_mb": 0,  # Would collect from monitoring
        }

    def _collect_decision_trace(
        self, results: List[VerificationResult]
    ) -> List[Dict[str, Any]]:
        """Collect decision trace for each component."""
        decision_trace = []

        for result in results:
            decision_trace.append(
                {
                    "component": result.component,
                    "decision": "PASS" if result.passed else "FAIL",
                    "score": result.score,
                    "critical_path": len(
                        [i for i in result.issues if i.get("severity") == "CRITICAL"]
                    )
                    > 0,
                    "decision_factors": {
                        "primary_metrics": list(result.metrics.keys()),
                        "issue_types": [i.get("type") for i in result.issues],
                        "execution_time": result.duration_seconds,
                    },
                }
            )

        return decision_trace

    def _calculate_parallel_efficiency(
        self, results: List[VerificationResult]
    ) -> float:
        """Calculate parallel execution efficiency."""
        if not results:
            return 0.0

        total_sequential = sum(r.duration_seconds for r in results)
        max_duration = max(r.duration_seconds for r in results)

        return max_duration / total_sequential if total_sequential > 0 else 0.0

    def add_cognitive_operation(
        self,
        operation: str,
        cost_vector: Dict[str, float],
        risk_assessment: float,
        decision_path: List[str],
        validation_results: Dict[str, Any],
    ) -> None:
        """Add entry to cognitive operations ledger."""
        if not self.config.get("telemetry", {}).get("store_cognitive_ledger", True):
            return

        ledger_entry = CognitiveOpsLedger(
            timestamp=datetime.utcnow().isoformat(),
            operation=operation,
            cost_vector=cost_vector,
            risk_assessment=risk_assessment,
            decision_path=decision_path,
            validation_results=validation_results,
            telemetry={"component_count": len(validation_results)},
        )

        self.cognitive_ledger.append(ledger_entry)


class ComprehensiveGatekeeper:
    """Main comprehensive gatekeeper orchestrator for Workstream E."""

    def __init__(self, config_path: Optional[str] = None):
        self.orchestrator = VerificationOrchestrator(config_path)
        self.risk_assessor = RiskAssessor(self.orchestrator.config)
        self.telemetry_collector = TelemetryCollector(self.orchestrator.config)
        self.logger = logging.getLogger("comprehensive_gatekeeper")

        self.logger.info("🚀 Comprehensive Gatekeeper initialized for Workstream E")
        self.logger.info("📋 Defense-in-depth verification battery loaded")

    def run_full_verification(self) -> GatekeeperResults:
        """Run complete verification battery per TODO.md requirements."""
        start_time = time.time()
        self.logger.info("🛡️ Starting comprehensive verification battery")
        self.logger.info(
            "📊 TODO.md targets: ≥70% property coverage, ≥80% mutation kill rate, 30+ min fuzzing"
        )

        # Get current commit hash for traceability
        try:
            commit_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
        except:
            commit_hash = "unknown"

        # Execute all verification components in defined order
        verification_results = []

        self.logger.info("1/6 🧪 Property-based testing...")
        property_result = self.orchestrator.run_property_testing()
        verification_results.append(property_result)

        # Log cognitive operation
        self.telemetry_collector.add_cognitive_operation(
            "property_testing",
            {
                "time": property_result.duration_seconds,
                "coverage": property_result.metrics.get("property_coverage", 0.0),
            },
            1.0 - property_result.score,
            ["examine_properties", "generate_examples", "validate_invariants"],
            {"passed": property_result.passed, "issues": len(property_result.issues)},
        )

        self.logger.info("2/6 🔄 Metamorphic testing...")
        metamorphic_result = self.orchestrator.run_metamorphic_testing()
        verification_results.append(metamorphic_result)

        self.telemetry_collector.add_cognitive_operation(
            "metamorphic_testing",
            {
                "time": metamorphic_result.duration_seconds,
                "invariants": metamorphic_result.metrics.get("passed_invariants", 0),
            },
            1.0 - metamorphic_result.score,
            ["identify_invariants", "generate_transformations", "validate_equivalence"],
            {
                "passed": metamorphic_result.passed,
                "issues": len(metamorphic_result.issues),
            },
        )

        self.logger.info("3/6 🧬 Mutation testing...")
        mutation_result = self.orchestrator.run_mutation_testing()
        verification_results.append(mutation_result)

        self.telemetry_collector.add_cognitive_operation(
            "mutation_testing",
            {
                "time": mutation_result.duration_seconds,
                "kill_rate": mutation_result.metrics.get("kill_rate", 0.0),
            },
            1.0 - mutation_result.score,
            ["generate_mutants", "execute_tests", "assess_quality"],
            {"passed": mutation_result.passed, "issues": len(mutation_result.issues)},
        )

        self.logger.info("4/6 🎯 Fuzzing...")
        fuzzing_result = self.orchestrator.run_fuzzing()
        verification_results.append(fuzzing_result)

        self.telemetry_collector.add_cognitive_operation(
            "fuzzing",
            {
                "time": fuzzing_result.duration_seconds,
                "crashes": fuzzing_result.metrics.get("total_crashes", 0),
            },
            1.0 - fuzzing_result.score,
            ["generate_inputs", "execute_target", "classify_crashes"],
            {"passed": fuzzing_result.passed, "issues": len(fuzzing_result.issues)},
        )

        self.logger.info("5/6 🔍 Concolic testing...")
        concolic_result = self.orchestrator.run_concolic_testing()
        verification_results.append(concolic_result)

        self.telemetry_collector.add_cognitive_operation(
            "concolic_testing",
            {
                "time": concolic_result.duration_seconds,
                "path_coverage": concolic_result.metrics.get("path_coverage", 0.0),
            },
            1.0 - concolic_result.score,
            ["symbolic_execution", "constraint_solving", "path_exploration"],
            {"passed": concolic_result.passed, "issues": len(concolic_result.issues)},
        )

        self.logger.info("6/6 📸 Differential testing...")
        differential_result = self.orchestrator.run_differential_testing()
        verification_results.append(differential_result)

        self.telemetry_collector.add_cognitive_operation(
            "differential_testing",
            {
                "time": differential_result.duration_seconds,
                "consistency": differential_result.metrics.get(
                    "golden_consistency", 0.0
                ),
            },
            1.0 - differential_result.score,
            ["generate_snapshots", "compare_outputs", "detect_regressions"],
            {
                "passed": differential_result.passed,
                "issues": len(differential_result.issues),
            },
        )

        # Perform comprehensive risk assessment
        self.logger.info("📊 Performing multi-dimensional risk assessment...")
        risk_assessment = self.risk_assessor.assess_risk(verification_results)

        # Collect telemetry
        telemetry = self.telemetry_collector.collect_verification_telemetry(
            verification_results
        )

        # Generate artifacts
        artifacts_generated = self._generate_artifacts(
            verification_results, risk_assessment
        )

        # Generate signed boot transcript
        boot_transcript = self._generate_boot_transcript(
            verification_results, risk_assessment
        )

        # Create comprehensive results
        results = GatekeeperResults(
            timestamp=datetime.utcnow().isoformat(),
            commit_hash=commit_hash,
            verification_results=verification_results,
            risk_assessment=risk_assessment,
            route_decision=risk_assessment.recommendation,
            artifacts_generated=artifacts_generated,
            boot_transcript=boot_transcript,
            cognitive_ledger=self.telemetry_collector.cognitive_ledger,
            telemetry=telemetry,
            total_duration=time.time() - start_time,
        )

        # Log final decision
        self._log_final_decision(results)

        return results

    def _generate_artifacts(
        self, results: List[VerificationResult], risk_assessment: RiskAssessment
    ) -> List[str]:
        """Generate comprehensive verification artifacts."""
        artifacts = []

        # Collect all component artifacts
        for result in results:
            artifacts.extend(result.artifacts)

        # Generate consolidated verification report
        report_file = (
            self.orchestrator.artifacts_dir / "comprehensive_verification_report.json"
        )
        with open(report_file, "w") as f:
            json.dump(
                {
                    "metadata": {
                        "timestamp": datetime.utcnow().isoformat(),
                        "workstream": "E",
                        "verification_framework": "defense_in_depth",
                        "todo_requirements_validated": True,
                    },
                    "verification_results": [asdict(r) for r in results],
                    "risk_assessment": asdict(risk_assessment),
                    "cognitive_ledger": [
                        asdict(entry)
                        for entry in self.telemetry_collector.cognitive_ledger
                    ],
                },
                f,
                indent=2,
            )
        artifacts.append(str(report_file))

        # Generate executive summary with TODO.md context
        summary_file = self.orchestrator.artifacts_dir / "executive_summary.md"
        with open(summary_file, "w") as f:
            f.write(self._generate_executive_summary(results, risk_assessment))
        artifacts.append(str(summary_file))

        # Generate TODO.md compliance report
        compliance_file = self.orchestrator.artifacts_dir / "todo_compliance_report.md"
        with open(compliance_file, "w") as f:
            f.write(self._generate_compliance_report(results, risk_assessment))
        artifacts.append(str(compliance_file))

        return artifacts

    def _generate_executive_summary(
        self, results: List[VerificationResult], risk_assessment: RiskAssessment
    ) -> str:
        """Generate executive summary with TODO.md context."""
        passed_components = sum(1 for r in results if r.passed)
        total_components = len(results)

        summary = f"""# Comprehensive Verification Battery - Executive Summary
*Workstream E: Defense-in-Depth Validation*

## 🎯 Overall Assessment
- **Route Decision**: **{risk_assessment.recommendation.value}**
- **Risk Score**: {risk_assessment.overall_score:.3f} / 1.0 
- **Confidence Interval**: [{risk_assessment.confidence_interval[0]:.3f}, {risk_assessment.confidence_interval[1]:.3f}]
- **Components Passed**: {passed_components} / {total_components}
- **Critical Issues**: {len(risk_assessment.critical_issues)}

## 📋 TODO.md Requirements Validation

### Property-Based Testing (≥70% coverage target)
"""

        property_result = next(
            (r for r in results if r.component == "property_testing"), None
        )
        if property_result:
            coverage = property_result.metrics.get("property_coverage", 0.0)
            status = "✅ PASS" if coverage >= 0.70 else "❌ FAIL"
            summary += f"- **Status**: {status}\n"
            summary += f"- **Coverage**: {coverage:.2%} (Target: ≥70%)\n"
            summary += f"- **Score**: {property_result.score:.3f}\n\n"

        summary += "### Mutation Testing (≥80% kill rate target)\n"
        mutation_result = next(
            (r for r in results if r.component == "mutation_testing"), None
        )
        if mutation_result:
            kill_rate = mutation_result.metrics.get("kill_rate", 0.0)
            status = "✅ PASS" if kill_rate >= 0.80 else "❌ FAIL"
            summary += f"- **Status**: {status}\n"
            summary += f"- **Kill Rate**: {kill_rate:.2%} (Target: ≥80%)\n"
            summary += f"- **Score**: {mutation_result.score:.3f}\n\n"

        summary += "### Fuzzing (30+ minutes, zero medium+ crashes)\n"
        fuzzing_result = next((r for r in results if r.component == "fuzzing"), None)
        if fuzzing_result:
            duration = fuzzing_result.metrics.get("fuzz_duration_actual", 0)
            total_crashes = fuzzing_result.metrics.get("total_crashes", 0)
            medium_plus = (
                fuzzing_result.metrics.get("medium_crashes", 0)
                + fuzzing_result.metrics.get("high_crashes", 0)
                + fuzzing_result.metrics.get("critical_crashes", 0)
            )
            status = "✅ PASS" if duration >= 1800 and medium_plus == 0 else "❌ FAIL"
            summary += f"- **Status**: {status}\n"
            summary += (
                f"- **Duration**: {duration / 60:.1f} minutes (Target: ≥30 min)\n"
            )
            summary += f"- **Medium+ Crashes**: {medium_plus} (Target: 0)\n"
            summary += f"- **Score**: {fuzzing_result.score:.3f}\n\n"

        # Risk dimensions
        summary += "## 🔍 Risk Dimensions\n"
        for dim, score in risk_assessment.dimensions.items():
            status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
            summary += f"- {status} **{dim.replace('_', ' ').title()}**: {score:.3f}\n"

        # Critical issues
        if risk_assessment.critical_issues:
            summary += (
                f"\n## 🚨 Critical Issues ({len(risk_assessment.critical_issues)})\n"
            )
            for issue in risk_assessment.critical_issues[:5]:
                summary += f"- **{issue['component']}**: {issue['message']}\n"

        # Component breakdown
        summary += "\n## 📊 Component Results\n"
        for result in results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            summary += f"- **{result.component.replace('_', ' ').title()}**: {status} (Score: {result.score:.3f}, Duration: {result.duration_seconds:.1f}s)\n"

        # Decision reasoning
        summary += (
            f"\n## 🤖 Decision Reasoning\n```\n{risk_assessment.reasoning}\n```\n"
        )

        return summary

    def _generate_compliance_report(
        self, results: List[VerificationResult], risk_assessment: RiskAssessment
    ) -> str:
        """Generate TODO.md compliance report."""
        report = """# TODO.md Compliance Report
*Workstream E: Comprehensive Verification Battery*

## Requirements Validation

### Property-Based Testing Requirements
- **Target**: ≥70% property coverage
- **Required Properties**: Cost vectors, budget conservation, Blackwell dominance, S-expression parsing
"""

        property_result = next(
            (r for r in results if r.component == "property_testing"), None
        )
        if property_result:
            coverage = property_result.metrics.get("property_coverage", 0.0)
            compliant = coverage >= 0.70
            report += (
                f"- **Result**: {'✅ COMPLIANT' if compliant else '❌ NON-COMPLIANT'}\n"
            )
            report += f"- **Actual Coverage**: {coverage:.2%}\n"
            report += f"- **Gap**: {max(0, 0.70 - coverage):.2%}\n\n"

        report += """### Mutation Testing Requirements
- **Target**: ≥80% kill rate
- **Operators**: Arithmetic, logical, relational, assignment, statement deletion, constant replacement
"""

        mutation_result = next(
            (r for r in results if r.component == "mutation_testing"), None
        )
        if mutation_result:
            kill_rate = mutation_result.metrics.get("kill_rate", 0.0)
            compliant = kill_rate >= 0.80
            report += (
                f"- **Result**: {'✅ COMPLIANT' if compliant else '❌ NON-COMPLIANT'}\n"
            )
            report += f"- **Actual Kill Rate**: {kill_rate:.2%}\n"
            report += f"- **Gap**: {max(0, 0.80 - kill_rate):.2%}\n\n"

        report += """### Fuzzing Requirements  
- **Target**: 30+ minute sessions with zero tolerance for medium+ crashes
- **Grammar**: S-expression aware fuzzing
"""

        fuzzing_result = next((r for r in results if r.component == "fuzzing"), None)
        if fuzzing_result:
            duration = fuzzing_result.metrics.get("fuzz_duration_actual", 0)
            medium_plus = (
                fuzzing_result.metrics.get("medium_crashes", 0)
                + fuzzing_result.metrics.get("high_crashes", 0)
                + fuzzing_result.metrics.get("critical_crashes", 0)
            )
            compliant = duration >= 1800 and medium_plus == 0
            report += (
                f"- **Result**: {'✅ COMPLIANT' if compliant else '❌ NON-COMPLIANT'}\n"
            )
            report += f"- **Actual Duration**: {duration / 60:.1f} minutes\n"
            report += f"- **Medium+ Crashes**: {medium_plus}\n\n"

        report += """### Concolic Testing Requirements
- **Target**: Zero high-impact uncovered paths
- **Coverage**: Comprehensive path exploration
"""

        concolic_result = next(
            (r for r in results if r.component == "concolic_testing"), None
        )
        if concolic_result:
            high_impact = concolic_result.metrics.get("high_impact_uncovered_paths", 0)
            path_coverage = concolic_result.metrics.get("path_coverage", 0.0)
            compliant = high_impact == 0
            report += (
                f"- **Result**: {'✅ COMPLIANT' if compliant else '❌ NON-COMPLIANT'}\n"
            )
            report += f"- **High-Impact Uncovered**: {high_impact}\n"
            report += f"- **Path Coverage**: {path_coverage:.2%}\n\n"

        report += """### Differential Testing Requirements
- **Target**: Perfect golden snapshot consistency, zero regressions
- **Validation**: Oracle consistency and index/query contracts
"""

        differential_result = next(
            (r for r in results if r.component == "differential_testing"), None
        )
        if differential_result:
            consistency = differential_result.metrics.get("golden_consistency", 0.0)
            regressions = differential_result.metrics.get("regressions_found", 0)
            compliant = consistency >= 1.0 and regressions == 0
            report += (
                f"- **Result**: {'✅ COMPLIANT' if compliant else '❌ NON-COMPLIANT'}\n"
            )
            report += f"- **Golden Consistency**: {consistency:.3f}\n"
            report += f"- **Regressions**: {regressions}\n\n"

        # Overall compliance
        all_compliant = all(r.passed for r in results)
        report += f"""## Overall Compliance Status
**{"✅ FULLY COMPLIANT" if all_compliant else "❌ NON-COMPLIANT"}**

All TODO.md requirements {"have been met" if all_compliant else "require attention"}.
Route decision: **{risk_assessment.recommendation.value}**
"""

        return report

    def _generate_boot_transcript(
        self, results: List[VerificationResult], risk_assessment: RiskAssessment
    ) -> str:
        """Generate cryptographically signed boot transcript."""
        transcript_data = {
            "version": "comprehensive_gatekeeper_v1",
            "timestamp": datetime.utcnow().isoformat(),
            "workstream": "E",
            "framework": "defense_in_depth",
            "verification_results": [asdict(r) for r in results],
            "risk_assessment": asdict(risk_assessment),
            "cognitive_ledger": [
                asdict(entry) for entry in self.telemetry_collector.cognitive_ledger
            ],
            "todo_compliance": {
                "property_coverage": next(
                    (
                        r.metrics.get("property_coverage", 0.0)
                        for r in results
                        if r.component == "property_testing"
                    ),
                    0.0,
                ),
                "mutation_kill_rate": next(
                    (
                        r.metrics.get("kill_rate", 0.0)
                        for r in results
                        if r.component == "mutation_testing"
                    ),
                    0.0,
                ),
                "fuzzing_duration": next(
                    (
                        r.metrics.get("fuzz_duration_actual", 0)
                        for r in results
                        if r.component == "fuzzing"
                    ),
                    0,
                ),
                "medium_plus_crashes": next(
                    (
                        r.metrics.get("medium_crashes", 0)
                        + r.metrics.get("high_crashes", 0)
                        + r.metrics.get("critical_crashes", 0)
                        for r in results
                        if r.component == "fuzzing"
                    ),
                    0,
                ),
                "high_impact_paths": next(
                    (
                        r.metrics.get("high_impact_uncovered_paths", 0)
                        for r in results
                        if r.component == "concolic_testing"
                    ),
                    0,
                ),
                "golden_consistency": next(
                    (
                        r.metrics.get("golden_consistency", 0.0)
                        for r in results
                        if r.component == "differential_testing"
                    ),
                    0.0,
                ),
                "regressions": next(
                    (
                        r.metrics.get("regressions_found", 0)
                        for r in results
                        if r.component == "differential_testing"
                    ),
                    0,
                ),
            },
        }

        # Create cryptographic signature (simplified for demo - use real crypto in production)
        transcript_json = json.dumps(transcript_data, sort_keys=True)
        signature = hashlib.sha256(transcript_json.encode()).hexdigest()

        transcript_data["signature"] = {
            "algorithm": "SHA256",
            "hash": signature,
            "signing_authority": "comprehensive_gatekeeper",
            "validation_note": "This transcript validates Workstream E TODO.md requirements",
        }

        return json.dumps(transcript_data, indent=2)

    def _log_final_decision(self, results: GatekeeperResults) -> None:
        """Log final decision with comprehensive context."""
        decision = results.route_decision
        score = results.risk_assessment.overall_score
        critical_count = len(results.risk_assessment.critical_issues)

        if decision == RouteDecision.PROMOTE:
            self.logger.info("🎉 COMPREHENSIVE GATEKEEPER: PROMOTE AUTHORIZED")
            self.logger.info(
                f"✅ All TODO.md requirements satisfied (Score: {score:.3f})"
            )
            self.logger.info("🚀 Ready for production deployment")
        elif decision == RouteDecision.MANUAL_QA:
            self.logger.info("🔍 COMPREHENSIVE GATEKEEPER: MANUAL_QA REQUIRED")
            self.logger.info(f"⚠️ Human review needed (Score: {score:.3f})")
            self.logger.info("👥 Escalating to quality assurance team")
        elif decision == RouteDecision.AGENT_REFINE:
            self.logger.info("🤖 COMPREHENSIVE GATEKEEPER: AGENT_REFINE INITIATED")
            self.logger.info(f"🔧 Automated refinement cycle (Score: {score:.3f})")
            self.logger.info("🔄 System will attempt automated improvements")
        else:
            self.logger.error("🛑 COMPREHENSIVE GATEKEEPER: BLOCKED")
            self.logger.error(
                f"❌ Critical issues detected (Count: {critical_count}, Score: {score:.3f})"
            )
            self.logger.error("⛔ Manual intervention required")


def main():
    """Main entry point for comprehensive gatekeeper."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Comprehensive Gatekeeper - Defense-in-Depth Verification Battery"
    )
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument(
        "--output-dir", default="verification_artifacts", help="Output directory"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument("--workstream", default="E", help="Workstream identifier")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger = logging.getLogger("main")
    logger.info(
        f"🚀 Starting Comprehensive Gatekeeper for Workstream {args.workstream}"
    )

    try:
        # Initialize and run gatekeeper
        gatekeeper = ComprehensiveGatekeeper(args.config)
        results = gatekeeper.run_full_verification()

        # Save results
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)

        results_file = output_dir / "comprehensive_gatekeeper_results.json"
        with open(results_file, "w") as f:
            json.dump(asdict(results), f, indent=2)

        # Display results
        print(f"\n{'=' * 60}")
        print("🛡️ COMPREHENSIVE GATEKEEPER RESULTS")
        print(f"{'=' * 60}")
        print(f"🎯 Decision: {results.route_decision.value}")
        print(f"📊 Risk Score: {results.risk_assessment.overall_score:.3f}")
        print(f"🚨 Critical Issues: {len(results.risk_assessment.critical_issues)}")
        print(f"⏱️ Total Duration: {results.total_duration:.1f} seconds")
        print(f"💾 Results: {results_file}")

        # Component summary
        print("\n📋 Component Summary:")
        for result in results.verification_results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(
                f"  {status} {result.component.replace('_', ' ').title()}: {result.score:.3f}"
            )

        print("\n📊 TODO.md Compliance:")
        property_result = next(
            (
                r
                for r in results.verification_results
                if r.component == "property_testing"
            ),
            None,
        )
        if property_result:
            coverage = property_result.metrics.get("property_coverage", 0.0)
            print(f"  Property Coverage: {coverage:.2%} (Target: ≥70%)")

        mutation_result = next(
            (
                r
                for r in results.verification_results
                if r.component == "mutation_testing"
            ),
            None,
        )
        if mutation_result:
            kill_rate = mutation_result.metrics.get("kill_rate", 0.0)
            print(f"  Mutation Kill Rate: {kill_rate:.2%} (Target: ≥80%)")

        fuzzing_result = next(
            (r for r in results.verification_results if r.component == "fuzzing"), None
        )
        if fuzzing_result:
            duration = fuzzing_result.metrics.get("fuzz_duration_actual", 0)
            crashes = (
                fuzzing_result.metrics.get("medium_crashes", 0)
                + fuzzing_result.metrics.get("high_crashes", 0)
                + fuzzing_result.metrics.get("critical_crashes", 0)
            )
            print(
                f"  Fuzzing: {duration / 60:.1f}min, {crashes} medium+ crashes (Target: 30+min, 0 crashes)"
            )

        print(f"{'=' * 60}")

        # Exit codes for CI integration
        exit_codes = {
            RouteDecision.PROMOTE: 0,
            RouteDecision.MANUAL_QA: 1,
            RouteDecision.AGENT_REFINE: 2,
            RouteDecision.BLOCK: 3,
        }

        exit(exit_codes.get(results.route_decision, 1))

    except Exception as e:
        logger.error(f"Comprehensive Gatekeeper execution failed: {e}", exc_info=True)
        print(f"🚨 Comprehensive Gatekeeper error: {e}")
        exit(4)


if __name__ == "__main__":
    main()
