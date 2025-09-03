#!/usr/bin/env python3
"""
Enhanced V9 CRM Gatekeeper for L32 Offline Validation

Validates L32 experimental matrix results against critical gates from TODO.md section B1:
- P(ΔU>0) ≥ 0.99 and utility_uplift ≥ +5%
- query_reduction ≥ 20%
- dominance_violations = 0 (CRITICAL SAFETY)
- ece ≤ (V8A_ece + 0.5%) and brier ≤ (V8A_brier + 0.01)
- forgetting ≤ 2% on recurrent templates
- rollback_rate ≤ 0.5%

Usage:
    python scripts/gatekeeper_v9.py --report artifacts/reports/v9_report.md
    python scripts/gatekeeper_v9.py --canary artifacts/reports/v9_canary.json
    python scripts/gatekeeper_v9.py --mode offline --matrix artifacts/metrics/v9_L32/
"""

import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
import traceback
from dataclasses import dataclass, asdict


@dataclass
class GateResult:
    """Result of a single gate validation."""

    gate_name: str
    passed: bool
    actual_value: float
    target_value: float
    margin: float
    critical: bool
    description: str
    details: Optional[Dict[str, Any]] = None


@dataclass
class L32ValidationReport:
    """L32 offline validation report."""

    timestamp: str
    validation_mode: str
    total_gates: int
    passed_gates: int
    failed_gates: int
    critical_failures: List[str]
    gate_results: List[GateResult]
    overall_result: bool
    recommendations: List[str]
    corrective_actions: List[str]


class L32GatekeeperValidator:
    """Enhanced gatekeeper for L32 offline experimental matrix validation."""

    def __init__(self):
        """Initialize L32 gatekeeper validator."""
        # V8A baseline values (from TODO.md requirements)
        self.v8a_baseline = {
            "utility_uplift": 0.0,  # V8A baseline
            "query_reduction": 0.0,  # V8A baseline
            "ece": 0.025,  # Typical V8A ECE baseline
            "brier": 0.08,  # Typical V8A Brier baseline
            "dominance_violations": 0,
            "forgetting_rate": 0.0,
            "rollback_rate": 0.0,
        }

        # Critical gates from TODO.md section B1
        self.critical_gates = {
            "utility_uplift_probability": {
                "target": 0.99,
                "description": "P(ΔU>0) ≥ 0.99",
                "critical": True,
            },
            "utility_uplift_magnitude": {
                "target": 0.05,  # +5%
                "description": "utility_uplift ≥ +5%",
                "critical": True,
            },
            "query_reduction": {
                "target": 0.20,  # 20%
                "description": "query_reduction ≥ 20%",
                "critical": True,
            },
            "dominance_violations": {
                "target": 0.0,
                "description": "dominance_violations = 0 (CRITICAL SAFETY)",
                "critical": True,
            },
            "calibration_ece": {
                "target": self.v8a_baseline["ece"] + 0.005,  # V8A + 0.5%
                "description": "ece ≤ (V8A_ece + 0.5%)",
                "critical": True,
            },
            "calibration_brier": {
                "target": self.v8a_baseline["brier"] + 0.01,  # V8A + 0.01
                "description": "brier ≤ (V8A_brier + 0.01)",
                "critical": True,
            },
            "forgetting_rate": {
                "target": 0.02,  # 2%
                "description": "forgetting ≤ 2% on recurrent templates",
                "critical": True,
            },
            "rollback_rate": {
                "target": 0.005,  # 0.5%
                "description": "rollback_rate ≤ 0.5%",
                "critical": True,
            },
        }

        # Risk mitigation strategies from TODO.md section F
        self.risk_mitigations = {
            "voi_never_selects_crm": {
                "condition": "Low CRM action selection rate",
                "action": "Lower τ by 0.05, raise c_m weight one notch",
                "parameters": {"tau": -0.05, "c_m": "+1_notch"},
            },
            "aggressive_gc_regret": {
                "condition": "High rollback rate or forgetting",
                "action": "Switch gc_cadence to periodic, increase collapse_threshold 0.2→0.4",
                "parameters": {"gc_cadence": "periodic", "collapse_threshold": 0.4},
            },
            "indexing_overhead": {
                "condition": "Negative ROI on indexing",
                "action": "Disable create-index for Mastermind/Logic-Grid; keep for Event-Log/Crafting",
                "parameters": {"indexing": "selective"},
            },
            "option_crm_interference": {
                "condition": "Option abort rate >10%",
                "action": "Add auto-expand on option-entry guard",
                "parameters": {"option_guard": "auto_expand_on_entry"},
            },
        }

    def validate_l32_offline(self, results_path: str) -> L32ValidationReport:
        """
        Validate L32 offline experimental matrix results.

        Args:
            results_path: Path to L32 results directory or summary file

        Returns:
            Complete validation report with gate results and recommendations
        """
        print("🔍 Starting L32 Offline Validation")
        print(f"Results path: {results_path}")
        print("=" * 60)

        # Load L32 results
        results = self._load_l32_results(results_path)
        if not results:
            return self._create_error_report("Failed to load L32 results")

        print(f"✅ Loaded L32 results: {len(results.get('cells', []))} cells")

        # Validate each critical gate
        gate_results = []
        for gate_name, gate_config in self.critical_gates.items():
            result = self._validate_gate(gate_name, gate_config, results)
            gate_results.append(result)

            status = "✅ PASS" if result.passed else "❌ FAIL"
            critical_flag = " (CRITICAL)" if result.critical else ""
            print(
                f"{status} {gate_name}: {result.actual_value:.4f} vs {result.target_value:.4f}{critical_flag}"
            )

            if not result.passed and result.critical:
                print(f"  ⚠️  CRITICAL FAILURE: {result.description}")

        # Generate recommendations and corrective actions
        recommendations = self._generate_recommendations(gate_results, results)
        corrective_actions = self._generate_corrective_actions(gate_results, results)

        # Determine overall result
        critical_failures = [
            r.gate_name for r in gate_results if not r.passed and r.critical
        ]
        overall_result = len(critical_failures) == 0

        report = L32ValidationReport(
            timestamp=datetime.now().isoformat(),
            validation_mode="offline_l32",
            total_gates=len(gate_results),
            passed_gates=sum(1 for r in gate_results if r.passed),
            failed_gates=sum(1 for r in gate_results if not r.passed),
            critical_failures=critical_failures,
            gate_results=gate_results,
            overall_result=overall_result,
            recommendations=recommendations,
            corrective_actions=corrective_actions,
        )

        self._print_validation_summary(report)
        return report

    def validate_canary_results(self, canary_path: str) -> L32ValidationReport:
        """Validate canary deployment results."""
        print("🔍 Starting Canary Results Validation")
        print(f"Canary path: {canary_path}")
        print("=" * 60)

        # Load canary results
        try:
            with open(canary_path, "r") as f:
                canary_results = json.load(f)
        except Exception as e:
            return self._create_error_report(f"Failed to load canary results: {e}")

        # Validate canary-specific gates
        gate_results = []

        # Extract key metrics from canary results
        for arm_name, arm_data in canary_results.get("arms", {}).items():
            if arm_name == "A0":  # Skip baseline
                continue

            # Validate utility uplift
            utility_uplift = arm_data.get("utility_uplift", 0)
            p_positive = arm_data.get("p_utility_positive", 0)

            gate_results.append(
                GateResult(
                    gate_name=f"{arm_name}_utility_probability",
                    passed=p_positive >= 0.99,
                    actual_value=p_positive,
                    target_value=0.99,
                    margin=p_positive - 0.99,
                    critical=True,
                    description=f"P(ΔU>0) ≥ 0.99 for {arm_name}",
                )
            )

            gate_results.append(
                GateResult(
                    gate_name=f"{arm_name}_utility_magnitude",
                    passed=utility_uplift >= 0.05,
                    actual_value=utility_uplift,
                    target_value=0.05,
                    margin=utility_uplift - 0.05,
                    critical=True,
                    description=f"utility_uplift ≥ +5% for {arm_name}",
                )
            )

            # Check for safety violations
            dominance_violations = arm_data.get("dominance_violations", 0)
            gate_results.append(
                GateResult(
                    gate_name=f"{arm_name}_dominance_safety",
                    passed=dominance_violations == 0,
                    actual_value=dominance_violations,
                    target_value=0,
                    margin=-dominance_violations,
                    critical=True,
                    description=f"No dominance violations for {arm_name}",
                )
            )

        # Generate report
        critical_failures = [
            r.gate_name for r in gate_results if not r.passed and r.critical
        ]
        overall_result = len(critical_failures) == 0

        report = L32ValidationReport(
            timestamp=datetime.now().isoformat(),
            validation_mode="canary",
            total_gates=len(gate_results),
            passed_gates=sum(1 for r in gate_results if r.passed),
            failed_gates=sum(1 for r in gate_results if not r.passed),
            critical_failures=critical_failures,
            gate_results=gate_results,
            overall_result=overall_result,
            recommendations=self._generate_canary_recommendations(gate_results),
            corrective_actions=[],
        )

        self._print_validation_summary(report)
        return report

    def _load_l32_results(self, results_path: str) -> Optional[Dict[str, Any]]:
        """Load L32 experimental results from file or directory."""
        path = Path(results_path)

        if not path.exists():
            print(f"❌ Results path does not exist: {results_path}")
            return None

        # Try to load as JSON file first
        if path.is_file():
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception as e:
                print(f"❌ Failed to load results file: {e}")
                return None

        # If directory, look for summary files
        elif path.is_dir():
            summary_files = [
                path / "v9_summary.json",
                path / "l32_summary.json",
                path / "summary.json",
            ]

            for summary_file in summary_files:
                if summary_file.exists():
                    try:
                        with open(summary_file, "r") as f:
                            return json.load(f)
                    except Exception as e:
                        print(f"⚠️  Failed to load {summary_file}: {e}")
                        continue

            # If no summary, try to aggregate individual cell results
            return self._aggregate_cell_results(path)

        return None

    def _aggregate_cell_results(self, results_dir: Path) -> Optional[Dict[str, Any]]:
        """Aggregate individual L32 cell results into summary."""
        cell_files = list(results_dir.glob("cell_*.json"))

        if not cell_files:
            print(f"❌ No cell result files found in {results_dir}")
            return None

        print(f"📊 Aggregating {len(cell_files)} cell results...")

        aggregated = {
            "cells": [],
            "summary": {
                "total_cells": len(cell_files),
                "aggregation_timestamp": datetime.now().isoformat(),
            },
        }

        utility_uplifts = []
        query_reductions = []
        dominance_violations = []
        eces = []
        briers = []
        forgetting_rates = []
        rollback_rates = []

        for cell_file in cell_files:
            try:
                with open(cell_file, "r") as f:
                    cell_data = json.load(f)

                aggregated["cells"].append(cell_data)

                # Extract metrics for gate validation
                if "utility_uplift" in cell_data:
                    utility_uplifts.append(cell_data["utility_uplift"])
                if "query_reduction" in cell_data:
                    query_reductions.append(cell_data["query_reduction"])
                if "dominance_violations" in cell_data:
                    dominance_violations.append(cell_data["dominance_violations"])
                if "ece" in cell_data:
                    eces.append(cell_data["ece"])
                if "brier" in cell_data:
                    briers.append(cell_data["brier"])
                if "forgetting_rate" in cell_data:
                    forgetting_rates.append(cell_data["forgetting_rate"])
                if "rollback_rate" in cell_data:
                    rollback_rates.append(cell_data["rollback_rate"])

            except Exception as e:
                print(f"⚠️  Failed to load cell {cell_file}: {e}")
                continue

        # Compute aggregate statistics
        aggregated["summary"].update(
            {
                "utility_uplift_mean": np.mean(utility_uplifts)
                if utility_uplifts
                else 0,
                "utility_uplift_positive_rate": np.mean(
                    [u > 0 for u in utility_uplifts]
                )
                if utility_uplifts
                else 0,
                "query_reduction_mean": np.mean(query_reductions)
                if query_reductions
                else 0,
                "total_dominance_violations": np.sum(dominance_violations)
                if dominance_violations
                else 0,
                "ece_mean": np.mean(eces) if eces else 0,
                "brier_mean": np.mean(briers) if briers else 0,
                "forgetting_rate_mean": np.mean(forgetting_rates)
                if forgetting_rates
                else 0,
                "rollback_rate_mean": np.mean(rollback_rates) if rollback_rates else 0,
            }
        )

        return aggregated

    def _validate_gate(
        self, gate_name: str, gate_config: Dict[str, Any], results: Dict[str, Any]
    ) -> GateResult:
        """Validate a single gate against L32 results."""
        target = gate_config["target"]
        description = gate_config["description"]
        critical = gate_config["critical"]

        # Extract actual value based on gate type
        if gate_name == "utility_uplift_probability":
            actual = results.get("summary", {}).get("utility_uplift_positive_rate", 0.0)
            passed = actual >= target

        elif gate_name == "utility_uplift_magnitude":
            actual = results.get("summary", {}).get("utility_uplift_mean", 0.0)
            passed = actual >= target

        elif gate_name == "query_reduction":
            actual = results.get("summary", {}).get("query_reduction_mean", 0.0)
            passed = actual >= target

        elif gate_name == "dominance_violations":
            actual = results.get("summary", {}).get("total_dominance_violations", 0)
            passed = actual == target  # Must be exactly 0

        elif gate_name == "calibration_ece":
            actual = results.get("summary", {}).get("ece_mean", 1.0)
            passed = actual <= target

        elif gate_name == "calibration_brier":
            actual = results.get("summary", {}).get("brier_mean", 1.0)
            passed = actual <= target

        elif gate_name == "forgetting_rate":
            actual = results.get("summary", {}).get("forgetting_rate_mean", 1.0)
            passed = actual <= target

        elif gate_name == "rollback_rate":
            actual = results.get("summary", {}).get("rollback_rate_mean", 1.0)
            passed = actual <= target

        else:
            # Unknown gate
            actual = 0.0
            passed = False

        margin = (
            actual - target
            if "magnitude" in gate_name
            or "reduction" in gate_name
            or "probability" in gate_name
            else target - actual
        )

        return GateResult(
            gate_name=gate_name,
            passed=passed,
            actual_value=actual,
            target_value=target,
            margin=margin,
            critical=critical,
            description=description,
            details={"gate_type": gate_name},
        )

    def _generate_recommendations(
        self, gate_results: List[GateResult], results: Dict[str, Any]
    ) -> List[str]:
        """Generate specific recommendations based on gate failures."""
        recommendations = []
        failed_gates = [r for r in gate_results if not r.passed]

        for failed_gate in failed_gates:
            gate_name = failed_gate.gate_name

            if "utility_uplift" in gate_name:
                if failed_gate.actual_value < 0.01:  # Very low utility
                    recommendations.append(
                        "CRITICAL: Utility uplift near zero - check VOI calibration and CRM action selection"
                    )
                    recommendations.append(
                        "Apply mitigation: Lower τ by 0.05, raise c_m weight one notch"
                    )
                else:
                    recommendations.append(
                        f"Utility uplift insufficient ({failed_gate.actual_value:.3f} vs {failed_gate.target_value:.3f}) - tune reward model"
                    )

            elif "query_reduction" in gate_name:
                recommendations.append(
                    f"Query reduction below target ({failed_gate.actual_value:.3f} vs {failed_gate.target_value:.3f})"
                )
                recommendations.append(
                    "Check CRM collapse/expand effectiveness and threshold tuning"
                )

            elif "dominance_violations" in gate_name:
                recommendations.append(
                    "🚨 CRITICAL SAFETY FAILURE: Dominance violations detected!"
                )
                recommendations.append(
                    "Immediate action required: Review Blackwell dominance checker implementation"
                )
                recommendations.append("DO NOT DEPLOY until dominance violations = 0")

            elif "calibration" in gate_name:
                recommendations.append(
                    f"Calibration degraded ({gate_name}: {failed_gate.actual_value:.4f} vs {failed_gate.target_value:.4f})"
                )
                recommendations.append(
                    "Review prediction model calibration and validation methodology"
                )

            elif "forgetting" in gate_name:
                recommendations.append(
                    f"Memory forgetting rate too high ({failed_gate.actual_value:.3f} vs {failed_gate.target_value:.3f})"
                )
                recommendations.append(
                    "Apply mitigation: Switch gc_cadence to periodic, increase collapse_threshold 0.2→0.4"
                )

            elif "rollback" in gate_name:
                recommendations.append(
                    f"Rollback rate exceeds threshold ({failed_gate.actual_value:.3f} vs {failed_gate.target_value:.3f})"
                )
                recommendations.append(
                    "Investigate option-CRM interference and add auto-expand guards"
                )

        if not failed_gates:
            recommendations.append(
                "✅ All gates passed - ready for online canary deployment"
            )

        return recommendations

    def _generate_corrective_actions(
        self, gate_results: List[GateResult], results: Dict[str, Any]
    ) -> List[str]:
        """Generate specific corrective actions based on failure patterns."""
        actions = []
        failed_gates = [r for r in gate_results if not r.passed]

        # Dominance violations (critical safety)
        dominance_failures = [r for r in failed_gates if "dominance" in r.gate_name]
        if dominance_failures:
            actions.append("IMMEDIATE ACTION REQUIRED:")
            actions.append("1. Halt all deployment activities")
            actions.append("2. Review lrm/safety/dominance.py implementation")
            actions.append("3. Verify Blackwell dominance checker logic")
            actions.append("4. Run comprehensive safety test suite")
            actions.append("5. Fix dominance checking before any retry")

        # Utility uplift failures
        utility_failures = [r for r in failed_gates if "utility" in r.gate_name]
        if utility_failures:
            actions.append("PARAMETER TUNING ACTIONS:")
            actions.append("1. Reduce τ (VOI threshold) by 0.05")
            actions.append("2. Increase c_m weight by one notch")
            actions.append("3. Verify CRM action selection in search candidates")
            actions.append("4. Re-run subset of L32 cells with adjusted parameters")

        # Memory/GC issues
        memory_failures = [
            r
            for r in failed_gates
            if "forgetting" in r.gate_name or "rollback" in r.gate_name
        ]
        if memory_failures:
            actions.append("MEMORY MANAGEMENT ACTIONS:")
            actions.append("1. Set gc_cadence = 'periodic' in all configs")
            actions.append("2. Increase collapse_threshold from 0.2 to 0.4")
            actions.append("3. Review indexing overhead for Mastermind/Logic-Grid")
            actions.append("4. Add option-entry auto-expand guards")

        # Calibration issues
        calibration_failures = [r for r in failed_gates if "calibration" in r.gate_name]
        if calibration_failures:
            actions.append("CALIBRATION IMPROVEMENT ACTIONS:")
            actions.append("1. Review prediction model training data")
            actions.append("2. Verify temperature scaling in calibration")
            actions.append("3. Check validation methodology consistency")
            actions.append("4. Re-calibrate with additional validation samples")

        if not failed_gates:
            actions.append("✅ No corrective actions needed - all gates passed")

        return actions

    def _generate_canary_recommendations(
        self, gate_results: List[GateResult]
    ) -> List[str]:
        """Generate recommendations for canary deployment."""
        recommendations = []
        failed_gates = [r for r in gate_results if not r.passed]

        if failed_gates:
            recommendations.append("🚨 CANARY DEPLOYMENT FAILURE")
            recommendations.append("Automatic rollback required for failed arms")
            for failed_gate in failed_gates:
                recommendations.append(
                    f"• {failed_gate.gate_name}: {failed_gate.description}"
                )
        else:
            recommendations.append("✅ Canary validation passed")
            recommendations.append("Ready for full deployment promotion")

        return recommendations

    def _create_error_report(self, error_message: str) -> L32ValidationReport:
        """Create error report when validation cannot be performed."""
        return L32ValidationReport(
            timestamp=datetime.now().isoformat(),
            validation_mode="error",
            total_gates=0,
            passed_gates=0,
            failed_gates=0,
            critical_failures=["validation_error"],
            gate_results=[],
            overall_result=False,
            recommendations=[error_message],
            corrective_actions=["Fix validation setup and retry"],
        )

    def _print_validation_summary(self, report: L32ValidationReport):
        """Print comprehensive validation summary."""
        print("\n" + "=" * 70)
        print("🏁 L32 GATEKEEPER VALIDATION COMPLETE")
        print("=" * 70)

        print("\n📊 Summary:")
        print(f"  Mode: {report.validation_mode}")
        print(f"  Timestamp: {report.timestamp}")
        print(f"  Total gates: {report.total_gates}")
        print(f"  Passed: {report.passed_gates}")
        print(f"  Failed: {report.failed_gates}")

        if report.critical_failures:
            print(f"\n🚨 CRITICAL FAILURES ({len(report.critical_failures)}):")
            for failure in report.critical_failures:
                print(f"  • {failure}")

        print(
            f"\n🎯 Overall Result: {'✅ PASSED' if report.overall_result else '❌ FAILED'}"
        )

        if report.recommendations:
            print(f"\n💡 Recommendations ({len(report.recommendations)}):")
            for i, rec in enumerate(report.recommendations, 1):
                print(f"  {i}. {rec}")

        if report.corrective_actions:
            print(f"\n🔧 Corrective Actions ({len(report.corrective_actions)}):")
            for i, action in enumerate(report.corrective_actions, 1):
                print(f"  {i}. {action}")

        print("\n" + "=" * 70)

        if not report.overall_result:
            print("❌ GATEKEEPER BLOCKED - Address critical failures before proceeding")
        else:
            print("✅ GATEKEEPER APPROVED - Ready for next phase")

    def save_report(self, report: L32ValidationReport, output_file: str):
        """Save validation report to file."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(asdict(report), f, indent=2)

        print(f"📁 Validation report saved to: {output_path}")


def simulate_l32_failure_results():
    """Simulate L32 results based on user's described failures for testing."""
    return {
        "summary": {
            "total_cells": 32,
            "utility_uplift_mean": 0.025,  # Below 5% target
            "utility_uplift_positive_rate": 0.65,  # Below 99% target
            "query_reduction_mean": 0.8095,  # 80.95% - PASSED
            "total_dominance_violations": 2.75,  # 0.086*32 ≈ 2.75 - FAILED CRITICAL
            "ece_mean": 0.032,  # Above baseline + 0.5% - FAILED
            "brier_mean": 0.095,  # Above baseline + 0.01 - FAILED
            "forgetting_rate_mean": 0.0136,  # 1.36% - PASSED
            "rollback_rate_mean": 0.008,  # Above 0.5% target - FAILED
        },
        "cells": [],  # Would contain individual cell results
    }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="V9 L32 Gatekeeper Validation")
    parser.add_argument("--report", help="Path to V9 L32 report markdown file")
    parser.add_argument("--canary", help="Path to canary results JSON file")
    parser.add_argument("--matrix", help="Path to L32 results directory")
    parser.add_argument(
        "--mode",
        choices=["offline", "canary", "simulate"],
        default="offline",
        help="Validation mode",
    )
    parser.add_argument(
        "--output",
        default="artifacts/gatekeeper/l32_validation_report.json",
        help="Output file for validation report",
    )

    args = parser.parse_args()

    # Initialize gatekeeper
    gatekeeper = L32GatekeeperValidator()

    try:
        if args.mode == "simulate" or (
            not args.report and not args.canary and not args.matrix
        ):
            print("🧪 Running simulation mode with described L32 failures...")
            results = simulate_l32_failure_results()
            gate_results = [
                GateResult(
                    "utility_uplift_probability",
                    False,
                    0.65,
                    0.99,
                    -0.34,
                    True,
                    "P(ΔU>0) ≥ 0.99",
                ),
                GateResult(
                    "utility_uplift_magnitude",
                    False,
                    0.025,
                    0.05,
                    -0.025,
                    True,
                    "utility_uplift ≥ +5%",
                ),
                GateResult(
                    "query_reduction",
                    True,
                    0.8095,
                    0.20,
                    0.6095,
                    True,
                    "query_reduction ≥ 20%",
                ),
                GateResult(
                    "dominance_violations",
                    False,
                    2.75,
                    0.0,
                    -2.75,
                    True,
                    "dominance_violations = 0 (CRITICAL SAFETY)",
                ),
                GateResult(
                    "calibration_ece",
                    False,
                    0.032,
                    0.030,
                    -0.002,
                    True,
                    "ece ≤ (V8A_ece + 0.5%)",
                ),
                GateResult(
                    "calibration_brier",
                    False,
                    0.095,
                    0.090,
                    -0.005,
                    True,
                    "brier ≤ (V8A_brier + 0.01)",
                ),
                GateResult(
                    "forgetting_rate",
                    True,
                    0.0136,
                    0.02,
                    0.0064,
                    True,
                    "forgetting ≤ 2% on recurrent templates",
                ),
                GateResult(
                    "rollback_rate",
                    False,
                    0.008,
                    0.005,
                    -0.003,
                    True,
                    "rollback_rate ≤ 0.5%",
                ),
            ]

            report = L32ValidationReport(
                timestamp=datetime.now().isoformat(),
                validation_mode="simulation",
                total_gates=len(gatekeeper.critical_gates),
                passed_gates=2,  # query_reduction and forgetting_rate
                failed_gates=6,  # utility_uplift (2), dominance, ece, brier, rollback
                critical_failures=[
                    "utility_uplift_probability",
                    "utility_uplift_magnitude",
                    "dominance_violations",
                    "calibration_ece",
                    "calibration_brier",
                    "rollback_rate",
                ],
                gate_results=gate_results,
                overall_result=False,
                recommendations=gatekeeper._generate_recommendations(
                    gate_results, results
                ),
                corrective_actions=gatekeeper._generate_corrective_actions(
                    gate_results, results
                ),
            )
            gatekeeper._print_validation_summary(report)

        elif args.canary:
            report = gatekeeper.validate_canary_results(args.canary)

        elif args.report:
            # Parse markdown report file (would need implementation)
            print("⚠️  Markdown report parsing not yet implemented")
            return 1

        elif args.matrix:
            report = gatekeeper.validate_l32_offline(args.matrix)

        else:
            print(
                "❌ No input specified. Use --report, --canary, --matrix, or --mode simulate"
            )
            return 1

        # Save report
        gatekeeper.save_report(report, args.output)

        # Return exit code
        return 0 if report.overall_result else 1

    except Exception as e:
        print(f"❌ Gatekeeper execution failed: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
