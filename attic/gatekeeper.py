#!/usr/bin/env python3
"""
Gatekeeper Script - V2 Evaluation Quality Gate Enforcement
Constrained S-Expression Agent System

Validates LRM V2 evaluation results against acceptance gates defined in TODO.md.
Must validate exact metrics and thresholds specified in the requirements.

Usage:
    python scripts/gatekeeper.py --report artifacts/reports/lrm_v2_eval.json \
      --ci-config ci/gatekeeper.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml

logger = logging.getLogger(__name__)


class V2Gatekeeper:
    """
    V2-specific gatekeeper that validates against TODO.md acceptance gates:

    - Success rate ≥ 0.74 overall
    - Monotone steps ratio ≥ 0.95 (fraction of steps with positive delta_risk)
    - Teacher match ≥ 0.90 on evaluation seeds that have teacher traces
    - Budget violations = 0
    - Dominance violations = 0
    """

    def __init__(self, ci_config_path: str):
        """Initialize gatekeeper with CI configuration."""
        self.config = self._load_config(ci_config_path)
        logger.info(f"Loaded gatekeeper config from {ci_config_path}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load CI configuration from YAML."""
        if not Path(config_path).exists():
            logger.warning(f"Config file {config_path} not found, using default gates")
            return self._get_default_config()

        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default gate configuration matching TODO.md specification."""
        return {
            "gates": {
                "success_threshold": {"value": 0.74, "operator": ">="},
                "monotone_steps_ratio": {"value": 0.95, "operator": ">="},
                "teacher_match_min": {
                    "value": 0.90,
                    "operator": ">=",
                    "required": False,
                },
                "budget_violation": {"value": 0.0, "operator": "=="},
                "dominance_violation": {"value": 0.0, "operator": "=="},
            }
        }

    def validate_report(self, report_path: str) -> Tuple[bool, List[str]]:
        """
        Validate evaluation report against all acceptance gates.

        Args:
            report_path: Path to the JSON evaluation report

        Returns:
            Tuple of (all_gates_passed, failure_messages)
        """
        logger.info(f"Validating report: {report_path}")

        # Load evaluation report
        report = self._load_report(report_path)
        if not report:
            return False, ["Failed to load evaluation report"]

        # Validate required fields
        field_validation = self._validate_required_fields(report)
        if not field_validation[0]:
            return False, field_validation[1]

        # Run gate validations
        gate_results = []
        gates_config = self.config.get("gates", {})

        # Success Rate Gate
        success_rate = report.get("success_rate", 0.0)
        success_threshold = gates_config.get("success_threshold", {}).get("value", 0.74)
        success_pass = success_rate >= success_threshold
        gate_results.append(
            (
                "success_threshold",
                success_pass,
                f"Success rate: {success_rate:.3f} {'≥' if success_pass else '<'} {success_threshold}",
            )
        )

        # Monotone Steps Ratio Gate
        monotone_ratio = report.get("avg_monotone_steps_ratio", 0.0)
        monotone_threshold = gates_config.get("monotone_steps_ratio", {}).get(
            "value", 0.95
        )
        monotone_pass = monotone_ratio >= monotone_threshold
        gate_results.append(
            (
                "monotone_steps_ratio",
                monotone_pass,
                f"Monotone steps ratio: {monotone_ratio:.3f} {'≥' if monotone_pass else '<'} {monotone_threshold}",
            )
        )

        # Teacher Match Gate (optional if no teacher data available)
        teacher_match_ratio = report.get("avg_teacher_match_ratio")
        teacher_threshold = gates_config.get("teacher_match_min", {}).get("value", 0.90)
        teacher_required = gates_config.get("teacher_match_min", {}).get(
            "required", False
        )

        if teacher_match_ratio is not None:
            teacher_pass = teacher_match_ratio >= teacher_threshold
            gate_results.append(
                (
                    "teacher_match_min",
                    teacher_pass,
                    f"Teacher match ratio: {teacher_match_ratio:.3f} {'≥' if teacher_pass else '<'} {teacher_threshold}",
                )
            )
        elif teacher_required:
            gate_results.append(
                (
                    "teacher_match_min",
                    False,
                    "Teacher match ratio required but not available",
                )
            )
        else:
            gate_results.append(
                (
                    "teacher_match_min",
                    True,
                    "Teacher match ratio not available (optional)",
                )
            )

        # Budget Violation Gate
        budget_violation_rate = report.get("budget_violation_rate", 0.0)
        budget_threshold = gates_config.get("budget_violation", {}).get("value", 0.0)
        budget_pass = budget_violation_rate <= budget_threshold
        gate_results.append(
            (
                "budget_violation",
                budget_pass,
                f"Budget violation rate: {budget_violation_rate:.3f} {'≤' if budget_pass else '>'} {budget_threshold}",
            )
        )

        # Dominance Violation Gate
        dominance_violation_rate = report.get("dominance_violation_rate", 0.0)
        dominance_threshold = gates_config.get("dominance_violation", {}).get(
            "value", 0.0
        )
        dominance_pass = dominance_violation_rate <= dominance_threshold
        gate_results.append(
            (
                "dominance_violation",
                dominance_pass,
                f"Dominance violation rate: {dominance_violation_rate:.3f} {'≤' if dominance_pass else '>'} {dominance_threshold}",
            )
        )

        # Collect results
        all_passed = all(result[1] for result in gate_results)
        failed_gates = [result for result in gate_results if not result[1]]

        # Log results
        logger.info("Gate Validation Results:")
        for gate_name, passed, message in gate_results:
            status = "✅ PASS" if passed else "❌ FAIL"
            logger.info(f"  {status}: {message}")

        if failed_gates:
            failure_messages = [
                f"GATE FAILURE - {result[2]}" for result in failed_gates
            ]
            return False, failure_messages
        else:
            return True, ["All acceptance gates PASSED"]

    def _load_report(self, report_path: str) -> Dict[str, Any]:
        """Load evaluation report from JSON file."""
        try:
            with open(report_path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load report {report_path}: {e}")
            return {}

    def _validate_required_fields(
        self, report: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """Validate that report contains all required fields from TODO.md."""
        required_fields = [
            "variant",
            "episodes",
            "success_rate",
            "avg_monotone_steps_ratio",
            "budget_violation_rate",
            "dominance_violation_rate",
            "by_domain",
            "pass",
        ]

        missing_fields = []
        for field in required_fields:
            if field not in report:
                missing_fields.append(field)

        if missing_fields:
            return False, [f"Missing required fields: {', '.join(missing_fields)}"]

        # Validate variant
        if report.get("variant") != "V2":
            return False, [f"Expected variant 'V2', got '{report.get('variant')}'"]

        # Validate domain breakdown
        by_domain = report.get("by_domain", {})
        required_domains = ["hanoi", "blocks", "arith"]
        missing_domains = [
            domain for domain in required_domains if domain not in by_domain
        ]

        if missing_domains:
            return False, [
                f"Missing domain breakdown for: {', '.join(missing_domains)}"
            ]

        return True, []

    def validate_output_files(self, base_path: str) -> Tuple[bool, List[str]]:
        """
        Validate that all required output files exist with correct format.

        Required files from TODO.md:
        - artifacts/reports/lrm_v2_eval.json
        - artifacts/reports/lrm_v2_eval.md
        - artifacts/metrics/lrm_eval_steps.jsonl
        - artifacts/metrics/lrm_eval_episodes.jsonl
        """
        base = Path(base_path)

        required_files = [
            "artifacts/reports/lrm_v2_eval.json",
            "artifacts/reports/lrm_v2_eval.md",
            "artifacts/metrics/lrm_eval_steps.jsonl",
            "artifacts/metrics/lrm_eval_episodes.jsonl",
        ]

        missing_files = []
        invalid_files = []

        for file_path in required_files:
            full_path = base / file_path

            if not full_path.exists():
                missing_files.append(file_path)
                continue

            # Validate file format
            try:
                if file_path.endswith(".json"):
                    with open(full_path, "r") as f:
                        json.load(f)
                elif file_path.endswith(".jsonl"):
                    with open(full_path, "r") as f:
                        lines = f.readlines()
                        if not lines:
                            invalid_files.append(f"{file_path}: Empty JSONL file")
                        else:
                            # Validate first line as JSON
                            json.loads(lines[0])
            except Exception as e:
                invalid_files.append(f"{file_path}: {str(e)}")

        errors = []
        if missing_files:
            errors.extend([f"Missing file: {f}" for f in missing_files])
        if invalid_files:
            errors.extend([f"Invalid file: {f}" for f in invalid_files])

        return len(errors) == 0, errors


def main():
    """Main entry point for the gatekeeper."""
    parser = argparse.ArgumentParser(
        description="Validate LRM V2 evaluation results against acceptance gates"
    )
    parser.add_argument(
        "--report", required=True, help="Path to evaluation report JSON file"
    )
    parser.add_argument(
        "--ci-config", required=True, help="Path to CI gatekeeper configuration YAML"
    )
    parser.add_argument(
        "--base-path",
        default=".",
        help="Base path for validating output files (default: current directory)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger.info("🚪 Starting V2 Gatekeeper validation")
    logger.info(f"Report: {args.report}")
    logger.info(f"CI Config: {args.ci_config}")

    try:
        # Initialize gatekeeper
        gatekeeper = V2Gatekeeper(args.ci_config)

        # Validate report content
        report_valid, report_messages = gatekeeper.validate_report(args.report)

        # Validate output files exist
        files_valid, file_messages = gatekeeper.validate_output_files(args.base_path)

        # Combine results
        all_valid = report_valid and files_valid
        all_messages = report_messages + file_messages

        # Print results
        if all_valid:
            logger.info("✅ V2 GATEKEEPER: ALL GATES PASSED")
            for message in all_messages:
                logger.info(f"✅ {message}")
            print("🎉 V2 evaluation meets all acceptance criteria!")
            sys.exit(0)
        else:
            logger.error("❌ V2 GATEKEEPER: GATE FAILURES DETECTED")
            for message in all_messages:
                if (
                    message.startswith("GATE FAILURE")
                    or message.startswith("Missing")
                    or message.startswith("Invalid")
                ):
                    logger.error(f"❌ {message}")
                else:
                    logger.info(f"✅ {message}")
            print("💥 V2 evaluation FAILED acceptance gates!")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Gatekeeper execution failed: {e}")
        print(f"🚨 Gatekeeper error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
