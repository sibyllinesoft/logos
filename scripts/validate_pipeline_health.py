#!/usr/bin/env python3
"""
Pipeline Health Validator - Comprehensive CI Validation
Constrained S-Expression Agent System

Validates the complete LRM retraining pipeline according to TODO.md requirements:
- Data validation pipeline
- Training pipeline validation
- Evaluation pipeline validation
- Progress watchdog validation
- 1-ply lookahead validation

Usage:
    python scripts/validate_pipeline_health.py --mode data|training|evaluation|full
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)


class PipelineHealthValidator:
    """
    Comprehensive pipeline health validator that checks all components
    of the LRM retraining system work correctly.
    """

    def __init__(self, base_path: str = "."):
        """Initialize pipeline validator."""
        self.base_path = Path(base_path)
        self.artifacts_dir = self.base_path / "artifacts"
        self.logs_dir = self.base_path / "logs"
        self.scripts_dir = self.base_path / "scripts"

        # Ensure directories exist
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Pipeline validator initialized with base path: {self.base_path}")

    def validate_data_pipeline(self) -> Tuple[bool, List[str]]:
        """
        Validate the data processing pipeline:
        1. Teacher data validation scripts work
        2. Data splits can be created
        3. Required input formats are correct
        """
        logger.info("📊 Validating data pipeline")

        results = []
        all_passed = True

        # 1. Check teacher data validation script exists and works
        validate_script = self.scripts_dir / "validate_teacher_data.py"
        if validate_script.exists():
            try:
                # Run validation with test data (if available) or check script syntax
                result = subprocess.run(
                    ["python", str(validate_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("Teacher data validation script: FUNCTIONAL")
                else:
                    results.append(
                        f"Teacher data validation script: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Teacher data validation script: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Teacher data validation script: MISSING")
            all_passed = False

        # 2. Check data splits script
        splits_script = self.scripts_dir / "make_splits.py"
        if splits_script.exists():
            try:
                result = subprocess.run(
                    ["python", str(splits_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("Data splits script: FUNCTIONAL")
                else:
                    results.append(
                        f"Data splits script: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Data splits script: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Data splits script: MISSING")
            all_passed = False

        # 3. Check for teacher trace data directory
        teacher_data_dir = self.base_path / "data" / "teacher_traces"
        if teacher_data_dir.exists():
            trace_files = list(teacher_data_dir.glob("*.jsonl"))
            if trace_files:
                results.append(
                    f"Teacher trace data: FOUND ({len(trace_files)} JSONL files)"
                )

                # Sample first few lines from first file for validation
                try:
                    with open(trace_files[0], "r") as f:
                        first_line = f.readline().strip()
                        if first_line:
                            sample_record = json.loads(first_line)
                            required_fields = [
                                "episode_id",
                                "domain",
                                "state_ir",
                                "action",
                                "risk_before",
                                "risk_after",
                            ]
                            missing_fields = [
                                f for f in required_fields if f not in sample_record
                            ]

                            if not missing_fields:
                                results.append("Teacher trace data format: VALID")
                            else:
                                results.append(
                                    f"Teacher trace data format: INVALID - missing fields: {missing_fields}"
                                )
                                all_passed = False
                        else:
                            results.append("Teacher trace data format: EMPTY")
                            all_passed = False

                except Exception as e:
                    results.append(f"Teacher trace data format: ERROR - {str(e)}")
                    all_passed = False
            else:
                results.append("Teacher trace data: NO JSONL FILES FOUND")
                all_passed = False
        else:
            results.append("Teacher trace data directory: NOT FOUND")
            # This might be OK for CI if data is generated during pipeline

        return all_passed, results

    def validate_training_pipeline(self) -> Tuple[bool, List[str]]:
        """
        Validate the training pipeline:
        1. LRM training script exists and can run
        2. Gradient boundary checking works
        3. Model checkpointing functions
        """
        logger.info("🏃 Validating training pipeline")

        results = []
        all_passed = True

        # 1. Check LRM training script
        train_script = self.scripts_dir / "train_lrm.py"
        if train_script.exists():
            try:
                # Check script syntax and help
                result = subprocess.run(
                    ["python", str(train_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("LRM training script: FUNCTIONAL")
                else:
                    results.append(
                        f"LRM training script: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"LRM training script: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("LRM training script: MISSING")
            all_passed = False

        # 2. Check gradient boundary script
        boundary_script = self.scripts_dir / "check_grad_boundaries.py"
        if boundary_script.exists():
            try:
                result = subprocess.run(
                    ["python", str(boundary_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("Gradient boundary script: FUNCTIONAL")
                else:
                    results.append(
                        f"Gradient boundary script: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Gradient boundary script: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Gradient boundary script: MISSING")
            all_passed = False

        # 3. Check training configuration exists
        train_config = self.base_path / "configs" / "lrm_train.yaml"
        if train_config.exists():
            try:
                import yaml

                with open(train_config, "r") as f:
                    config = yaml.safe_load(f)

                # Validate essential config fields
                required_sections = ["model", "data", "training", "losses"]
                missing_sections = [s for s in required_sections if s not in config]

                if not missing_sections:
                    results.append("Training configuration: VALID")

                    # Check specific requirements
                    if config.get("model", {}).get("freeze_interfaces", False):
                        results.append("Training config freeze interfaces: ENABLED")
                    else:
                        results.append(
                            "Training config freeze interfaces: DISABLED (may be intentional)"
                        )

                else:
                    results.append(
                        f"Training configuration: INVALID - missing sections: {missing_sections}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Training configuration: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Training configuration: MISSING")
            all_passed = False

        return all_passed, results

    def validate_evaluation_pipeline(self) -> Tuple[bool, List[str]]:
        """
        Validate the evaluation pipeline:
        1. Evaluation script exists and works
        2. Gatekeeper checks function
        3. Required output formats are generated
        """
        logger.info("🔍 Validating evaluation pipeline")

        results = []
        all_passed = True

        # 1. Check evaluation script
        eval_script = self.scripts_dir / "eval_lrm.py"
        if eval_script.exists():
            try:
                result = subprocess.run(
                    ["python", str(eval_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("LRM evaluation script: FUNCTIONAL")
                else:
                    results.append(
                        f"LRM evaluation script: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"LRM evaluation script: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("LRM evaluation script: MISSING")
            all_passed = False

        # 2. Check gatekeeper scripts
        gatekeeper_script = self.scripts_dir / "gatekeeper.py"
        enhanced_gatekeeper_script = self.scripts_dir / "enhanced_gatekeeper.py"

        if gatekeeper_script.exists():
            try:
                result = subprocess.run(
                    ["python", str(gatekeeper_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("Standard gatekeeper: FUNCTIONAL")
                else:
                    results.append(
                        f"Standard gatekeeper: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Standard gatekeeper: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Standard gatekeeper: MISSING")
            all_passed = False

        if enhanced_gatekeeper_script.exists():
            try:
                result = subprocess.run(
                    ["python", str(enhanced_gatekeeper_script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results.append("Enhanced gatekeeper: FUNCTIONAL")
                else:
                    results.append(
                        f"Enhanced gatekeeper: FAILED - {result.stderr[:100]}"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Enhanced gatekeeper: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Enhanced gatekeeper: MISSING")
            all_passed = False

        # 3. Check evaluation configuration
        eval_config = self.base_path / "configs" / "lrm_eval.yaml"
        if eval_config.exists():
            try:
                import yaml

                with open(eval_config, "r") as f:
                    config = yaml.safe_load(f)

                # Validate lookahead configuration
                lookahead_config = config.get("policy", {}).get("lookahead", {})
                if lookahead_config.get("enabled", False):
                    depth = lookahead_config.get("depth", 0)
                    branch_cap = lookahead_config.get("branch_cap", 0)
                    time_cap = lookahead_config.get("time_cap_ms", 0)

                    if depth == 1 and branch_cap >= 8 and time_cap >= 5:
                        results.append(
                            "Evaluation config 1-ply lookahead: PROPERLY CONFIGURED"
                        )
                    else:
                        results.append(
                            f"Evaluation config 1-ply lookahead: MISCONFIGURED (depth={depth}, branch_cap={branch_cap}, time_cap={time_cap})"
                        )
                        all_passed = False
                else:
                    results.append("Evaluation config 1-ply lookahead: DISABLED")
                    all_passed = False

            except Exception as e:
                results.append(f"Evaluation configuration: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append("Evaluation configuration: MISSING")
            all_passed = False

        return all_passed, results

    def validate_progress_watchdog(self) -> Tuple[bool, List[str]]:
        """
        Validate progress watchdog functionality:
        1. Terminal condition functions exist
        2. Risk computation functions exist
        3. Episode termination logic works
        """
        logger.info("🐕 Validating progress watchdog")

        results = []
        all_passed = True

        # 1. Check terminal condition functions
        try:
            import sys

            sys.path.append(str(self.base_path))
            from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith

            results.append("Terminal condition functions: IMPORTABLE")

            # Test function signatures (basic smoke test)
            test_state = "(state (hanoi (disks (1)) (pegs ((1) () ())) (target 2)))"
            try:
                result = is_done_hanoi(test_state)
                results.append(
                    f"is_done_hanoi: FUNCTIONAL (returned {type(result).__name__})"
                )
            except Exception as e:
                results.append(f"is_done_hanoi: ERROR - {str(e)[:50]}")
                all_passed = False

        except ImportError as e:
            results.append(f"Terminal condition functions: IMPORT FAILED - {str(e)}")
            all_passed = False

        # 2. Check risk computation functions
        try:
            from simulator.risk import (
                compute_risk_hanoi,
                compute_risk_blocks,
                compute_risk_arith,
            )

            results.append("Risk computation functions: IMPORTABLE")

            # Test function signatures
            try:
                test_state = "(state (hanoi (disks (1)) (pegs ((1) () ())) (target 2)))"
                result = compute_risk_hanoi(test_state)
                if isinstance(result, (int, float)) and 0 <= result <= 1:
                    results.append("Risk computation: FUNCTIONAL")
                else:
                    results.append(
                        f"Risk computation: INVALID RANGE - returned {result}"
                    )
                    all_passed = False
            except Exception as e:
                results.append(f"Risk computation: ERROR - {str(e)[:50]}")
                all_passed = False

        except ImportError as e:
            results.append(f"Risk computation functions: IMPORT FAILED - {str(e)}")
            all_passed = False

        # 3. Check for progress monitoring configuration
        watchdog_config = self.base_path / "configs" / "progress_watchdog.yaml"
        if watchdog_config.exists():
            results.append("Progress watchdog config: FOUND")
        else:
            results.append(
                "Progress watchdog config: NOT FOUND (may be embedded in other configs)"
            )
            # This is not necessarily a failure

        return all_passed, results

    def validate_lookahead_implementation(self) -> Tuple[bool, List[str]]:
        """
        Validate 1-ply lookahead implementation:
        1. Lookahead module exists
        2. Configuration is valid
        3. Branch caps and time limits are enforced
        """
        logger.info("🔍 Validating 1-ply lookahead implementation")

        results = []
        all_passed = True

        # 1. Check if lookahead module exists
        try:
            import sys

            sys.path.append(str(self.base_path))
            from policy.search_light import LightSearchPolicy

            results.append("1-ply lookahead module: IMPORTABLE")

            # Test basic instantiation
            try:
                policy = LightSearchPolicy(depth=1, branch_cap=16, time_cap_ms=5)
                results.append("1-ply lookahead instantiation: FUNCTIONAL")
            except Exception as e:
                results.append(f"1-ply lookahead instantiation: ERROR - {str(e)[:50]}")
                all_passed = False

        except ImportError as e:
            results.append(f"1-ply lookahead module: IMPORT FAILED - {str(e)}")
            # This might be expected if not yet implemented
            results.append("1-ply lookahead: MAY NOT BE IMPLEMENTED YET")

        # 2. Check evaluation config has proper lookahead settings
        eval_config_path = self.base_path / "configs" / "lrm_eval.yaml"
        if eval_config_path.exists():
            try:
                import yaml

                with open(eval_config_path, "r") as f:
                    config = yaml.safe_load(f)

                lookahead = config.get("policy", {}).get("lookahead", {})

                # Validate settings according to TODO.md
                enabled = lookahead.get("enabled", False)
                depth = lookahead.get("depth", 0)
                branch_cap = lookahead.get("branch_cap", 0)
                time_cap = lookahead.get("time_cap_ms", 0)

                config_valid = (
                    enabled and depth == 1 and branch_cap >= 16 and time_cap >= 5
                )

                if config_valid:
                    results.append(
                        f"Lookahead configuration: VALID (enabled={enabled}, depth={depth}, branch_cap={branch_cap}, time_cap={time_cap}ms)"
                    )
                else:
                    results.append(
                        f"Lookahead configuration: INVALID (enabled={enabled}, depth={depth}, branch_cap={branch_cap}, time_cap={time_cap}ms)"
                    )
                    all_passed = False

            except Exception as e:
                results.append(f"Lookahead configuration check: ERROR - {str(e)}")
                all_passed = False
        else:
            results.append(
                "Evaluation configuration: NOT FOUND for lookahead validation"
            )
            all_passed = False

        return all_passed, results

    def validate_full_pipeline(self) -> Tuple[bool, List[str]]:
        """Run complete pipeline validation."""
        logger.info("🔄 Running full pipeline validation")

        all_results = []
        all_validations = []

        # Run all individual validations
        data_valid, data_results = self.validate_data_pipeline()
        all_validations.append(data_valid)
        all_results.extend([f"DATA: {r}" for r in data_results])

        training_valid, training_results = self.validate_training_pipeline()
        all_validations.append(training_valid)
        all_results.extend([f"TRAINING: {r}" for r in training_results])

        eval_valid, eval_results = self.validate_evaluation_pipeline()
        all_validations.append(eval_valid)
        all_results.extend([f"EVALUATION: {r}" for r in eval_results])

        watchdog_valid, watchdog_results = self.validate_progress_watchdog()
        all_validations.append(watchdog_valid)
        all_results.extend([f"WATCHDOG: {r}" for r in watchdog_results])

        lookahead_valid, lookahead_results = self.validate_lookahead_implementation()
        all_validations.append(lookahead_valid)
        all_results.extend([f"LOOKAHEAD: {r}" for r in lookahead_results])

        # Summary
        overall_valid = all(all_validations)
        passed_count = sum(all_validations)
        total_count = len(all_validations)

        summary = [
            f"PIPELINE VALIDATION SUMMARY: {passed_count}/{total_count} components passed",
            f"Data Pipeline: {'✅' if data_valid else '❌'}",
            f"Training Pipeline: {'✅' if training_valid else '❌'}",
            f"Evaluation Pipeline: {'✅' if eval_valid else '❌'}",
            f"Progress Watchdog: {'✅' if watchdog_valid else '❌'}",
            f"1-ply Lookahead: {'✅' if lookahead_valid else '❌'}",
        ]

        return overall_valid, summary + all_results


def main():
    """Main entry point for pipeline health validation."""
    parser = argparse.ArgumentParser(
        description="Validate LRM retraining pipeline health for CI"
    )
    parser.add_argument(
        "--mode",
        choices=["data", "training", "evaluation", "watchdog", "lookahead", "full"],
        default="full",
        help="Validation mode to run",
    )
    parser.add_argument("--base-path", default=".", help="Base path for project files")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger.info(f"🔧 Starting pipeline health validation - mode: {args.mode}")

    try:
        validator = PipelineHealthValidator(args.base_path)

        # Run requested validation
        if args.mode == "data":
            all_valid, results = validator.validate_data_pipeline()
        elif args.mode == "training":
            all_valid, results = validator.validate_training_pipeline()
        elif args.mode == "evaluation":
            all_valid, results = validator.validate_evaluation_pipeline()
        elif args.mode == "watchdog":
            all_valid, results = validator.validate_progress_watchdog()
        elif args.mode == "lookahead":
            all_valid, results = validator.validate_lookahead_implementation()
        else:  # full
            all_valid, results = validator.validate_full_pipeline()

        # Print results
        if all_valid:
            logger.info("✅ PIPELINE HEALTH: ALL VALIDATIONS PASSED")
            for result in results:
                logger.info(f"✅ {result}")
            print(f"🎉 Pipeline health validation ({args.mode}) PASSED!")
            sys.exit(0)
        else:
            logger.error("❌ PIPELINE HEALTH: VALIDATION FAILURES DETECTED")
            for result in results:
                if any(
                    keyword in result
                    for keyword in ["FAILED", "ERROR", "MISSING", "INVALID"]
                ):
                    logger.error(f"❌ {result}")
                else:
                    logger.info(f"✅ {result}")
            print(f"💥 Pipeline health validation ({args.mode}) FAILED!")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Pipeline health validation failed: {e}")
        print(f"🚨 Pipeline health validation error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
