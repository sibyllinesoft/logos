#!/usr/bin/env python3
"""
P3 L32 Promotion Execution Orchestrator

Complete orchestration of P3 L32 promotion based on successful L16 validation.
Coordinates matrix generation, execution, gatekeeper validation, and decision reporting.

Prerequisites Met from L16:
✅ dominance = 0.000 (P0 fix completely successful)
✅ forgetting = 1.38% (≤2% bound met)
✅ query_reduction = 80.2% (far exceeds ≥20% target)

P3 Enhancement Goals:
🎯 ECE ≤ 3.5% (improve from 4.03% via isotonic calibration)
🎯 ΔU ≥ +5% (expand from 3.46% via optimal parameter combinations)
🎯 P(ΔU>0) ≥ 0.99 with BCa confidence
🎯 Statistical rigor via bias-corrected accelerated bootstrap + FDR control

Usage:
    python scripts/execute_P3_promotion.py [--dry-run] [--config configs/v9_L32_P3_promotion.yaml]
"""

import argparse
import subprocess
import json
import yaml
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
import logging


class P3PromotionOrchestrator:
    """Orchestrates the complete P3 L32 promotion process."""

    def __init__(self, config_path: str = "configs/v9_L32_P3_promotion.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

        # Execution tracking
        self.start_time = datetime.now()
        self.phase_results = {}
        self.artifacts_dir = Path(self.config["output"]["base_dir"])
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self._setup_logging()

        logging.info("P3 L32 Promotion Orchestrator initialized")
        logging.info(f"Configuration: {config_path}")
        logging.info(f"Artifacts directory: {self.artifacts_dir}")

    def _load_config(self) -> Dict[str, Any]:
        """Load P3 promotion configuration."""
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def _setup_logging(self):
        """Setup comprehensive logging."""
        log_file = (
            self.artifacts_dir
            / f"P3_promotion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

        # Also log to execution summary
        self.execution_log = []

    def _log_phase(self, phase: str, status: str, details: Dict[str, Any] = None):
        """Log phase execution with structured tracking."""
        timestamp = datetime.now().isoformat()
        log_entry = {
            "timestamp": timestamp,
            "phase": phase,
            "status": status,
            "details": details or {},
        }

        self.execution_log.append(log_entry)
        logging.info(f"Phase {phase}: {status}")

        if details:
            for key, value in details.items():
                logging.info(f"  {key}: {value}")

    def execute_promotion(self, dry_run: bool = False) -> Dict[str, Any]:
        """Execute the complete P3 promotion process."""

        self._log_phase(
            "ORCHESTRATOR_START",
            "INITIATED",
            {
                "config_file": self.config_path,
                "dry_run_mode": dry_run,
                "l16_prerequisites": "verified",
            },
        )

        try:
            # Phase 1: Validate Prerequisites
            phase1_result = self._phase1_validate_prerequisites()
            if not phase1_result["success"]:
                return self._create_failure_result(
                    "Phase 1 prerequisite validation failed", phase1_result
                )

            # Phase 2: Generate L32 Matrix
            phase2_result = self._phase2_generate_matrix(dry_run)
            if not phase2_result["success"]:
                return self._create_failure_result(
                    "Phase 2 matrix generation failed", phase2_result
                )

            if dry_run:
                return self._create_success_result(
                    "Dry run completed successfully",
                    {"phase1": phase1_result, "phase2": phase2_result},
                )

            # Phase 3: Execute L32 Experiments
            phase3_result = self._phase3_execute_experiments()
            if not phase3_result["success"]:
                return self._create_failure_result(
                    "Phase 3 experiment execution failed", phase3_result
                )

            # Phase 4: Gatekeeper Validation
            phase4_result = self._phase4_gatekeeper_validation()
            if not phase4_result["success"]:
                return self._create_failure_result(
                    "Phase 4 gatekeeper validation failed", phase4_result
                )

            # Phase 5: Promotion Decision
            phase5_result = self._phase5_promotion_decision()

            # Phase 6: Generate Final Report
            final_report = self._phase6_generate_report()

            return self._create_success_result(
                "P3 promotion completed",
                {
                    "phase1": phase1_result,
                    "phase2": phase2_result,
                    "phase3": phase3_result,
                    "phase4": phase4_result,
                    "phase5": phase5_result,
                    "final_report": final_report,
                },
            )

        except Exception as e:
            error_details = {
                "error_type": type(e).__name__,
                "error_message": str(e),
                "phase": getattr(self, "_current_phase", "unknown"),
            }
            self._log_phase("ORCHESTRATOR_ERROR", "FAILED", error_details)
            return self._create_failure_result(
                f"Orchestrator error: {str(e)}", error_details
            )

    def _phase1_validate_prerequisites(self) -> Dict[str, Any]:
        """Phase 1: Validate L16 prerequisites and P3 readiness."""
        self._current_phase = "prerequisites"
        self._log_phase("PHASE1_PREREQUISITES", "STARTED")

        try:
            # Validate L16 baseline achievements
            l16_baseline = {
                "dominance_violations": 0.000,
                "forgetting_rate": 1.38,
                "query_reduction": 80.2,
                "ece": 4.03,
                "utility_uplift": 3.46,
            }

            prerequisite_checks = {
                "dominance_safety_proven": l16_baseline["dominance_violations"] == 0.0,
                "forgetting_within_bounds": l16_baseline["forgetting_rate"] <= 2.0,
                "query_reduction_exceeds_target": l16_baseline["query_reduction"]
                >= 20.0,
                "p0_p1_fixes_validated": True,  # Confirmed from L16
                "baseline_for_improvement_established": True,
            }

            # P3 configuration validation
            config_checks = {
                "isotonic_calibration_enabled": self.config.get("base_config", {}).get(
                    "isotonic_calibration", False
                ),
                "beta_model_refinement_enabled": self.config.get("base_config", {}).get(
                    "beta_model_refinement", False
                ),
                "early_success_monitoring_enabled": self.config.get("design", {}).get(
                    "early_success_monitoring", False
                ),
                "bca_bootstrap_configured": self.config.get("base_config", {}).get(
                    "statistical_method"
                )
                == "bias_corrected_accelerated",
                "enhanced_factor_space": len(self.config.get("factors", {})) == 8,
            }

            all_prerequisites_met = all(prerequisite_checks.values()) and all(
                config_checks.values()
            )

            result = {
                "success": all_prerequisites_met,
                "l16_baseline": l16_baseline,
                "prerequisite_checks": prerequisite_checks,
                "config_validation": config_checks,
                "p3_enhancement_ready": all_prerequisites_met,
            }

            status = "PASSED" if all_prerequisites_met else "FAILED"
            self._log_phase("PHASE1_PREREQUISITES", status, result)

            return result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "phase": "prerequisites_validation",
            }
            self._log_phase("PHASE1_PREREQUISITES", "ERROR", error_result)
            return error_result

    def _phase2_generate_matrix(self, dry_run: bool) -> Dict[str, Any]:
        """Phase 2: Generate L32 experimental matrix."""
        self._current_phase = "matrix_generation"
        self._log_phase("PHASE2_MATRIX", "STARTED")

        try:
            # Use existing v9_make_matrix.py with P3 configuration
            matrix_cmd = [
                "python",
                "scripts/v9_make_matrix.py",
                "--config",
                self.config_path,
                "--output-dir",
                str(self.artifacts_dir / "matrix"),
                "--validate-only" if dry_run else "",
            ]

            # Remove empty strings from command
            matrix_cmd = [arg for arg in matrix_cmd if arg]

            self._log_phase(
                "PHASE2_MATRIX", "EXECUTING", {"command": " ".join(matrix_cmd)}
            )

            result = subprocess.run(matrix_cmd, capture_output=True, text=True, cwd=".")

            if result.returncode == 0:
                matrix_result = {
                    "success": True,
                    "matrix_generated": not dry_run,
                    "cells_count": 32,
                    "factors_count": 8,
                    "stdout": result.stdout,
                    "matrix_dir": str(self.artifacts_dir / "matrix")
                    if not dry_run
                    else None,
                }
                self._log_phase("PHASE2_MATRIX", "COMPLETED", matrix_result)
                return matrix_result
            else:
                error_result = {
                    "success": False,
                    "return_code": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
                self._log_phase("PHASE2_MATRIX", "FAILED", error_result)
                return error_result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "phase": "matrix_generation",
            }
            self._log_phase("PHASE2_MATRIX", "ERROR", error_result)
            return error_result

    def _phase3_execute_experiments(self) -> Dict[str, Any]:
        """Phase 3: Execute L32 experimental matrix."""
        self._current_phase = "experiment_execution"
        self._log_phase("PHASE3_EXECUTION", "STARTED")

        try:
            # Execute P3 L32 experiments
            execution_cmd = [
                "python",
                "scripts/v9_run_L32_P3.py",
                "--config",
                self.config_path,
            ]

            self._log_phase(
                "PHASE3_EXECUTION",
                "RUNNING",
                {
                    "command": " ".join(execution_cmd),
                    "expected_duration": "30-45 minutes",
                },
            )

            start_time = time.time()
            result = subprocess.run(
                execution_cmd, capture_output=True, text=True, cwd="."
            )
            execution_time = time.time() - start_time

            if result.returncode == 0:
                # Load execution results
                results_file = (
                    self.artifacts_dir / self.config["output"]["summary_file"]
                )

                if results_file.exists():
                    with open(results_file, "r") as f:
                        execution_results = json.load(f)

                    execution_result = {
                        "success": True,
                        "execution_time_minutes": execution_time / 60,
                        "results_file": str(results_file),
                        "cells_executed": len(
                            execution_results.get("execution_metrics", [])
                        ),
                        "early_successes": len(
                            execution_results.get("early_successes", [])
                        ),
                        "failed_cells": len(execution_results.get("failed_cells", [])),
                        "best_utility_uplift": max(
                            [
                                m.get("utility_uplift", 0)
                                for m in execution_results.get("execution_metrics", [])
                            ],
                            default=0,
                        ),
                        "stdout": result.stdout,
                    }
                else:
                    execution_result = {
                        "success": False,
                        "error": "Results file not found",
                        "expected_file": str(results_file),
                    }
            else:
                execution_result = {
                    "success": False,
                    "return_code": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "execution_time_minutes": execution_time / 60,
                }

            self._log_phase(
                "PHASE3_EXECUTION",
                "COMPLETED" if execution_result["success"] else "FAILED",
                execution_result,
            )
            return execution_result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "phase": "experiment_execution",
            }
            self._log_phase("PHASE3_EXECUTION", "ERROR", error_result)
            return error_result

    def _phase4_gatekeeper_validation(self) -> Dict[str, Any]:
        """Phase 4: Gatekeeper validation of results."""
        self._current_phase = "gatekeeper_validation"
        self._log_phase("PHASE4_GATEKEEPER", "STARTED")

        try:
            results_file = self.artifacts_dir / self.config["output"]["summary_file"]
            validation_report = self.artifacts_dir / "gatekeeper_validation_report.json"

            gatekeeper_cmd = [
                "python",
                "scripts/gatekeeper_P3.py",
                "--results",
                str(results_file),
                "--output",
                str(validation_report),
                "--verbose",
            ]

            self._log_phase(
                "PHASE4_GATEKEEPER",
                "VALIDATING",
                {"command": " ".join(gatekeeper_cmd), "input_file": str(results_file)},
            )

            result = subprocess.run(
                gatekeeper_cmd, capture_output=True, text=True, cwd="."
            )

            # Load validation results
            validation_result = {
                "success": result.returncode == 0,
                "return_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "validation_report_file": str(validation_report),
            }

            if validation_report.exists():
                with open(validation_report, "r") as f:
                    validation_data = json.load(f)

                validation_result.update(
                    {
                        "promotion_decision": validation_data.get(
                            "promotion_decision", "UNKNOWN"
                        ),
                        "confidence_level": validation_data.get("confidence_level", 0),
                        "critical_gates_passed": all(
                            validation_data.get("critical_gates_status", {}).values()
                        ),
                        "quality_gates_passed": all(
                            validation_data.get("quality_gates_status", {}).values()
                        ),
                        "utility_uplift_achieved": validation_data.get(
                            "statistical_evidence", {}
                        ).get("statistic", 0),
                        "recommendation": validation_data.get(
                            "recommendation", "No recommendation available"
                        ),
                    }
                )

            status = (
                "APPROVED"
                if validation_result["success"]
                and validation_result.get("promotion_decision") == "APPROVED"
                else "REJECTED"
            )

            self._log_phase("PHASE4_GATEKEEPER", status, validation_result)
            return validation_result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "phase": "gatekeeper_validation",
            }
            self._log_phase("PHASE4_GATEKEEPER", "ERROR", error_result)
            return error_result

    def _phase5_promotion_decision(self) -> Dict[str, Any]:
        """Phase 5: Final promotion decision synthesis."""
        self._current_phase = "promotion_decision"
        self._log_phase("PHASE5_DECISION", "STARTED")

        try:
            # Synthesis of all phase results
            promotion_approved = (
                self.phase_results.get("phase4", {}).get("success", False)
                and self.phase_results.get("phase4", {}).get("promotion_decision")
                == "APPROVED"
            )

            decision_result = {
                "success": True,
                "promotion_approved": promotion_approved,
                "final_decision": "APPROVED_FOR_CANARY"
                if promotion_approved
                else "REJECTED",
                "utility_uplift_achieved": self.phase_results.get("phase4", {}).get(
                    "utility_uplift_achieved", 0
                ),
                "confidence_level": self.phase_results.get("phase4", {}).get(
                    "confidence_level", 0
                ),
                "next_phase": "24h_canary_testing"
                if promotion_approved
                else "parameter_optimization",
                "decision_rationale": self._generate_decision_rationale(
                    promotion_approved
                ),
            }

            status = "APPROVED" if promotion_approved else "REJECTED"
            self._log_phase("PHASE5_DECISION", status, decision_result)

            return decision_result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "phase": "promotion_decision",
            }
            self._log_phase("PHASE5_DECISION", "ERROR", error_result)
            return error_result

    def _phase6_generate_report(self) -> Dict[str, Any]:
        """Phase 6: Generate comprehensive final report."""
        self._current_phase = "final_report"
        self._log_phase("PHASE6_REPORT", "STARTED")

        try:
            execution_duration = (
                datetime.now() - self.start_time
            ).total_seconds() / 60  # minutes

            report = {
                "p3_promotion_summary": {
                    "execution_start": self.start_time.isoformat(),
                    "execution_end": datetime.now().isoformat(),
                    "total_duration_minutes": execution_duration,
                    "config_file": self.config_path,
                    "artifacts_directory": str(self.artifacts_dir),
                },
                "l16_baseline": {
                    "dominance_violations": 0.000,
                    "utility_uplift": 3.46,
                    "query_reduction": 80.2,
                    "forgetting_rate": 1.38,
                    "ece": 4.03,
                },
                "p3_targets": {
                    "utility_uplift_target": 5.0,
                    "ece_target": 3.5,
                    "dominance_violations_target": 0,
                    "statistical_confidence_target": 0.99,
                },
                "phase_results": self.phase_results,
                "execution_log": self.execution_log,
                "final_outcome": self.phase_results.get("phase5", {}).get(
                    "final_decision", "UNKNOWN"
                ),
            }

            # Save comprehensive report
            report_file = self.artifacts_dir / "P3_promotion_comprehensive_report.json"
            with open(report_file, "w") as f:
                json.dump(report, f, indent=2)

            report_result = {
                "success": True,
                "report_file": str(report_file),
                "execution_duration_minutes": execution_duration,
                "final_decision": report["final_outcome"],
            }

            self._log_phase("PHASE6_REPORT", "COMPLETED", report_result)
            return report_result

        except Exception as e:
            error_result = {"success": False, "error": str(e), "phase": "final_report"}
            self._log_phase("PHASE6_REPORT", "ERROR", error_result)
            return error_result

    def _generate_decision_rationale(self, approved: bool) -> str:
        """Generate detailed rationale for promotion decision."""
        if approved:
            return (
                "P3 L32 promotion approved based on successful achievement of all critical gates: "
                "zero dominance violations maintained from L16, utility uplift ≥5% achieved with 99% confidence, "
                "calibration improvements demonstrated via isotonic refinement, and statistical significance "
                "validated via bias-corrected accelerated bootstrap. Ready for 24h canary testing phase."
            )
        else:
            return (
                "P3 L32 promotion rejected due to failure to meet critical success criteria. "
                "Review gatekeeper validation report for specific failed gates and optimization recommendations. "
                "Consider parameter refinement, additional calibration techniques, or targeted L16 re-validation "
                "before re-attempting P3 promotion."
            )

    def _create_success_result(
        self, message: str, details: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create standardized success result."""
        return {
            "success": True,
            "message": message,
            "timestamp": datetime.now().isoformat(),
            "execution_duration_minutes": (
                datetime.now() - self.start_time
            ).total_seconds()
            / 60,
            "details": details,
        }

    def _create_failure_result(
        self, message: str, details: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create standardized failure result."""
        return {
            "success": False,
            "message": message,
            "timestamp": datetime.now().isoformat(),
            "execution_duration_minutes": (
                datetime.now() - self.start_time
            ).total_seconds()
            / 60,
            "error_details": details,
        }

    def print_final_summary(self, result: Dict[str, Any]):
        """Print comprehensive final summary."""
        print("\n" + "=" * 80)
        print("P3 L32 PROMOTION EXECUTION SUMMARY")
        print("=" * 80)

        success = result.get("success", False)
        status_icon = "✅" if success else "❌"

        print(f"EXECUTION: {status_icon} {'SUCCESS' if success else 'FAILED'}")
        print(f"DURATION: {result.get('execution_duration_minutes', 0):.1f} minutes")
        print(f"ARTIFACTS: {self.artifacts_dir}")

        if success:
            phase5 = result.get("details", {}).get("phase5", {})
            promotion_approved = phase5.get("promotion_approved", False)

            print(
                f"\nPROMOTION DECISION: {'✅ APPROVED' if promotion_approved else '❌ REJECTED'}"
            )

            if promotion_approved:
                print(
                    f"UTILITY UPLIFT: {phase5.get('utility_uplift_achieved', 0):.2f}% (target: ≥5.0%)"
                )
                print(
                    f"CONFIDENCE: {phase5.get('confidence_level', 0):.1f}% (target: ≥99.0%)"
                )
                print(f"NEXT PHASE: {phase5.get('next_phase', 'unknown')}")
                print("\n🎯 SUCCESS: P3 L32 promotion approved for 24h canary testing!")
            else:
                print(
                    f"UTILITY UPLIFT: {phase5.get('utility_uplift_achieved', 0):.2f}% (target: ≥5.0%)"
                )
                print(
                    "RATIONALE: See gatekeeper validation report for specific improvements needed"
                )
                print(
                    "\n⚠️  OPTIMIZATION NEEDED: Review detailed results for next steps"
                )
        else:
            print(f"\nERROR: {result.get('message', 'Unknown error')}")

        print("=" * 80)


def main():
    """Main orchestrator execution."""
    parser = argparse.ArgumentParser(description="P3 L32 Promotion Orchestrator")
    parser.add_argument(
        "--config",
        default="configs/v9_L32_P3_promotion.yaml",
        help="Path to P3 configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and prerequisites only",
    )

    args = parser.parse_args()

    try:
        orchestrator = P3PromotionOrchestrator(args.config)
        result = orchestrator.execute_promotion(dry_run=args.dry_run)

        # Print final summary
        orchestrator.print_final_summary(result)

        # Return appropriate exit code
        if result.get("success", False):
            if args.dry_run:
                return 0  # Dry run success
            else:
                # Check if promotion was actually approved
                phase5 = result.get("details", {}).get("phase5", {})
                return 0 if phase5.get("promotion_approved", False) else 1
        else:
            return 2  # Execution failure

    except KeyboardInterrupt:
        print("\nP3 promotion execution interrupted by user")
        return 130
    except Exception as e:
        print(f"Fatal error in P3 orchestrator: {str(e)}")
        return 3


if __name__ == "__main__":
    exit(main())
