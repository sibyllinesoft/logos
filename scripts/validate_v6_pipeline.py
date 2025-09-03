#!/usr/bin/env python3
"""
V6 Pipeline Validation Script

Validates the complete V6 research program implementation:
1. Phase 1 - Offline L32 matrix validation
2. Phase 2 - Online A/B/n canary validation
3. End-to-end workflow validation
4. Configuration validation
5. Statistical gates validation
"""

import argparse
import json
import yaml
import csv
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any
import pandas as pd


class V6PipelineValidator:
    """Validates the complete V6 implementation pipeline."""

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self.validation_results = {}
        self.errors = []
        self.warnings = []

        # Expected file structure
        self.expected_files = {
            "configs/v6_matrix_L32.csv": "V6 L32 orthogonal matrix",
            "configs/v6_base_eval.yaml": "V6 base evaluation configuration",
            "scripts/v6_run_matrix.py": "V6 matrix runner script",
            "scripts/v6_rank.py": "V6 ranking and selection script",
            "scripts/v6_monitor.py": "V6 online canary monitoring",
            "scripts/decide_promotion.py": "V6 promotion decision logic",
        }

    def log_error(self, message: str):
        """Log an error."""
        self.errors.append(message)
        print(f"❌ ERROR: {message}")

    def log_warning(self, message: str):
        """Log a warning."""
        self.warnings.append(message)
        print(f"⚠️  WARNING: {message}")

    def log_success(self, message: str):
        """Log a success."""
        print(f"✅ {message}")

    def validate_file_structure(self) -> bool:
        """Validate that all required files exist."""
        print("\n🔍 Validating file structure...")
        all_files_exist = True

        for file_path, description in self.expected_files.items():
            path = Path(file_path)
            if path.exists():
                self.log_success(f"{description}: {file_path}")
            else:
                self.log_error(f"Missing {description}: {file_path}")
                all_files_exist = False

        self.validation_results["file_structure"] = {
            "passed": all_files_exist,
            "missing_files": [
                f for f, _ in self.expected_files.items() if not Path(f).exists()
            ],
        }

        return all_files_exist

    def validate_l32_matrix(self) -> bool:
        """Validate the L32 orthogonal matrix structure."""
        print("\n🔍 Validating L32 matrix structure...")

        matrix_file = Path("configs/v6_matrix_L32.csv")
        if not matrix_file.exists():
            self.log_error("Matrix file does not exist")
            return False

        try:
            # Load and validate matrix
            with open(matrix_file, "r") as f:
                lines = [
                    line
                    for line in f
                    if not line.strip().startswith("#") and line.strip()
                ]

            import io

            csv_content = io.StringIO("".join(lines))
            reader = csv.DictReader(csv_content)

            variants = list(reader)

            # Check variant count (excluding header)
            if len(variants) != 32:
                self.log_error(f"Expected 32 variants, found {len(variants)}")
                return False

            self.log_success(f"Matrix has correct size: {len(variants)} variants")

            # Validate factors
            required_columns = ["id", "A", "B", "C", "D", "E"]
            missing_columns = [
                col for col in required_columns if col not in reader.fieldnames
            ]

            if missing_columns:
                self.log_error(f"Missing columns: {missing_columns}")
                return False

            self.log_success("All required columns present")

            # Validate factor values
            valid_A_values = {"time-heavy", "dollar-heavy", "balanced", "edge-energy"}
            valid_B_values = {0.0, 0.25, 0.5, 1.0}
            valid_C_values = {0.0, 0.25}
            valid_D_values = {"myopic", "depth-2"}
            valid_E_values = {"strict", "lenient"}

            validation_errors = 0

            for i, variant in enumerate(variants):
                if variant["A"] not in valid_A_values:
                    self.log_error(
                        f"Variant {variant['id']}: Invalid A value '{variant['A']}'"
                    )
                    validation_errors += 1

                try:
                    b_val = float(variant["B"])
                    if b_val not in valid_B_values:
                        self.log_error(
                            f"Variant {variant['id']}: Invalid B value {b_val}"
                        )
                        validation_errors += 1
                except ValueError:
                    self.log_error(f"Variant {variant['id']}: B value not numeric")
                    validation_errors += 1

                try:
                    c_val = float(variant["C"])
                    if c_val not in valid_C_values:
                        self.log_error(
                            f"Variant {variant['id']}: Invalid C value {c_val}"
                        )
                        validation_errors += 1
                except ValueError:
                    self.log_error(f"Variant {variant['id']}: C value not numeric")
                    validation_errors += 1

                if variant["D"] not in valid_D_values:
                    self.log_error(
                        f"Variant {variant['id']}: Invalid D value '{variant['D']}'"
                    )
                    validation_errors += 1

                if variant["E"] not in valid_E_values:
                    self.log_error(
                        f"Variant {variant['id']}: Invalid E value '{variant['E']}'"
                    )
                    validation_errors += 1

            if validation_errors == 0:
                self.log_success("All factor values are valid")

            # Check orthogonality (simplified check)
            factor_combinations = set()
            for variant in variants:
                combo = (
                    variant["A"],
                    variant["B"],
                    variant["C"],
                    variant["D"],
                    variant["E"],
                )
                if combo in factor_combinations:
                    self.log_warning(f"Duplicate factor combination found: {combo}")
                factor_combinations.add(combo)

            self.log_success(
                f"Matrix has {len(factor_combinations)} unique factor combinations"
            )

            matrix_valid = validation_errors == 0

        except Exception as e:
            self.log_error(f"Failed to parse matrix file: {e}")
            matrix_valid = False

        self.validation_results["l32_matrix"] = {
            "passed": matrix_valid,
            "variant_count": len(variants) if "variants" in locals() else 0,
            "validation_errors": validation_errors
            if "validation_errors" in locals()
            else 0,
        }

        return matrix_valid

    def validate_base_config(self) -> bool:
        """Validate the base evaluation configuration."""
        print("\n🔍 Validating base evaluation configuration...")

        config_file = Path("configs/v6_base_eval.yaml")
        if not config_file.exists():
            self.log_error("Base config file does not exist")
            return False

        try:
            with open(config_file, "r") as f:
                config = yaml.safe_load(f)

            # Check required sections
            required_sections = [
                "env",
                "cost_utility",
                "policy",
                "gates",
                "v5_baseline",
                "outputs",
            ]
            missing_sections = [
                section for section in required_sections if section not in config
            ]

            if missing_sections:
                self.log_error(f"Missing config sections: {missing_sections}")
                return False

            self.log_success("All required config sections present")

            # Validate specific settings
            env_config = config["env"]
            if env_config.get("floors") != 400:
                self.log_warning(
                    f"Expected 400 floors, found {env_config.get('floors')}"
                )

            if len(env_config.get("templates", [])) != 4:
                self.log_warning(
                    f"Expected 4 templates, found {len(env_config.get('templates', []))}"
                )

            # Validate cost utility parameters
            cost_util = config["cost_utility"]
            required_cost_params = [
                "time_weight",
                "energy_weight",
                "dollar_weight",
                "entropy_coefficient",
                "risk_aversion",
            ]
            missing_params = [
                param for param in required_cost_params if param not in cost_util
            ]

            if missing_params:
                self.log_error(f"Missing cost utility parameters: {missing_params}")
                return False

            self.log_success("Cost utility parameters present")

            # Validate gates
            gates = config["gates"]
            required_gates = [
                "reward_vs_v5_min_uplift",
                "success_vs_v5_max_drop",
                "budget_violation",
                "dominance_violation",
                "brier_max",
                "ece_max",
                "p95_latency_max_ms",
            ]
            missing_gates = [gate for gate in required_gates if gate not in gates]

            if missing_gates:
                self.log_error(f"Missing gates: {missing_gates}")
                return False

            self.log_success("All statistical gates configured")

            config_valid = True

        except Exception as e:
            self.log_error(f"Failed to parse config file: {e}")
            config_valid = False

        self.validation_results["base_config"] = {
            "passed": config_valid,
            "sections_present": len(config.keys()) if "config" in locals() else 0,
        }

        return config_valid

    def validate_scripts_syntax(self) -> bool:
        """Validate Python syntax of all scripts."""
        print("\n🔍 Validating script syntax...")

        scripts = [
            "scripts/v6_run_matrix.py",
            "scripts/v6_rank.py",
            "scripts/v6_monitor.py",
            "scripts/decide_promotion.py",
        ]

        all_valid = True

        for script_path in scripts:
            path = Path(script_path)
            if not path.exists():
                self.log_error(f"Script does not exist: {script_path}")
                all_valid = False
                continue

            try:
                with open(path, "r") as f:
                    script_content = f.read()

                # Check for syntax errors
                compile(script_content, script_path, "exec")
                self.log_success(f"Syntax valid: {script_path}")

            except SyntaxError as e:
                self.log_error(f"Syntax error in {script_path}: {e}")
                all_valid = False
            except Exception as e:
                self.log_error(f"Error checking {script_path}: {e}")
                all_valid = False

        self.validation_results["script_syntax"] = {
            "passed": all_valid,
            "scripts_checked": len(scripts),
        }

        return all_valid

    def validate_cost_utility_implementation(self) -> bool:
        """Validate the cost utility function implementation."""
        print("\n🔍 Validating cost utility implementation...")

        # Check that the cost utility function is correctly implemented
        try:
            # Read the matrix runner script to check for cost utility
            matrix_script = Path("scripts/v6_run_matrix.py")
            with open(matrix_script, "r") as f:
                script_content = f.read()

            # Check for key cost utility components
            required_patterns = [
                "cost_coefficients",
                "entropy_coefficient",
                "risk_aversion",
                "U(a) = E[ΔR|a]",  # Part of the utility function comment
                "cost_utility",
            ]

            missing_patterns = []
            for pattern in required_patterns:
                if pattern not in script_content:
                    missing_patterns.append(pattern)

            if missing_patterns:
                self.log_warning(f"Missing cost utility patterns: {missing_patterns}")
            else:
                self.log_success("Cost utility implementation patterns found")

            # Check for factor mapping
            factor_checks = {
                "time-heavy": (1.0, 0.2, 0.2),
                "dollar-heavy": (0.3, 0.3, 1.0),
                "balanced": (1.0, 1.0, 1.0),
                "edge-energy": (0.5, 1.5, 0.1),
            }

            cost_mapping_found = all(
                factor in script_content for factor in factor_checks.keys()
            )

            if cost_mapping_found:
                self.log_success("Cost prior mappings found")
            else:
                self.log_error("Cost prior mappings not found")

            utility_valid = len(missing_patterns) <= 1 and cost_mapping_found

        except Exception as e:
            self.log_error(f"Error validating cost utility: {e}")
            utility_valid = False

        self.validation_results["cost_utility"] = {
            "passed": utility_valid,
            "patterns_found": len(required_patterns) - len(missing_patterns)
            if "missing_patterns" in locals()
            else 0,
        }

        return utility_valid

    def validate_statistical_gates(self) -> bool:
        """Validate statistical gates implementation."""
        print("\n🔍 Validating statistical gates...")

        try:
            # Check matrix runner for gate implementation
            with open("scripts/v6_run_matrix.py", "r") as f:
                matrix_content = f.read()

            # Check for statistical testing patterns
            statistical_patterns = [
                "bootstrap",
                "wilson",
                "_check_gates",
                "gate_pass",
                "violations",
            ]

            gates_found = sum(
                1 for pattern in statistical_patterns if pattern in matrix_content
            )

            if gates_found >= 4:
                self.log_success(
                    f"Statistical gates implementation found ({gates_found}/5 patterns)"
                )
            else:
                self.log_warning(
                    f"Limited statistical gates implementation ({gates_found}/5 patterns)"
                )

            # Check promotion decision for Bayesian testing
            with open("scripts/decide_promotion.py", "r") as f:
                promotion_content = f.read()

            bayesian_patterns = [
                "posterior_probability",
                "BayesianTesting",
                "bootstrap",
                "monte_carlo",
            ]

            bayesian_found = sum(
                1 for pattern in bayesian_patterns if pattern in promotion_content
            )

            if bayesian_found >= 3:
                self.log_success(
                    f"Bayesian testing implementation found ({bayesian_found}/4 patterns)"
                )
            else:
                self.log_warning(
                    f"Limited Bayesian testing implementation ({bayesian_found}/4 patterns)"
                )

            gates_valid = gates_found >= 4 and bayesian_found >= 3

        except Exception as e:
            self.log_error(f"Error validating statistical gates: {e}")
            gates_valid = False

        self.validation_results["statistical_gates"] = {
            "passed": gates_valid,
            "matrix_patterns_found": gates_found if "gates_found" in locals() else 0,
            "bayesian_patterns_found": bayesian_found
            if "bayesian_found" in locals()
            else 0,
        }

        return gates_valid

    def validate_workflow_integration(self) -> bool:
        """Validate that the workflow components integrate properly."""
        print("\n🔍 Validating workflow integration...")

        integration_checks = []

        # Check if scripts can import each other's components
        try:
            # Check argument parsing consistency
            scripts_with_args = [
                (
                    "scripts/v6_run_matrix.py",
                    ["--matrix", "--base-eval", "--ckpt", "--seeds", "--outdir"],
                ),
                ("scripts/v6_rank.py", ["--summary", "--top", "--out"]),
                (
                    "scripts/v6_monitor.py",
                    ["--canary", "--arms", "--traffic", "--duration"],
                ),
                (
                    "scripts/decide_promotion.py",
                    ["--canary", "--min-uplift", "--post-prob", "--out"],
                ),
            ]

            consistent_args = True
            for script, expected_args in scripts_with_args:
                with open(script, "r") as f:
                    content = f.read()

                missing_args = [arg for arg in expected_args if arg not in content]
                if missing_args:
                    self.log_warning(f"{script} missing args: {missing_args}")
                    consistent_args = False

            if consistent_args:
                self.log_success("Script argument parsing is consistent")

            integration_checks.append(consistent_args)

            # Check output/input file format compatibility
            output_formats = [
                ("v6_run_matrix.py", "summary.json"),
                ("v6_rank.py", "candidates.json"),
                ("v6_monitor.py", "results.json"),
                ("decide_promotion.py", "promotion.json"),
            ]

            format_consistency = True
            for script, output_format in output_formats:
                script_path = f"scripts/{script}"
                with open(script_path, "r") as f:
                    content = f.read()

                if "json.dump" not in content:
                    self.log_warning(f"{script} may not output JSON correctly")
                    format_consistency = False

            if format_consistency:
                self.log_success("Output format consistency validated")

            integration_checks.append(format_consistency)

        except Exception as e:
            self.log_error(f"Error validating workflow integration: {e}")
            integration_checks.append(False)

        integration_valid = all(integration_checks)

        self.validation_results["workflow_integration"] = {
            "passed": integration_valid,
            "checks_passed": sum(integration_checks),
            "total_checks": len(integration_checks),
        }

        return integration_valid

    def test_dry_run_execution(self) -> bool:
        """Test dry run execution of key scripts."""
        print("\n🔍 Testing dry run execution...")

        if not self.dry_run:
            print("Skipping execution tests (not in dry-run mode)")
            return True

        execution_tests = []

        # Test matrix runner help
        try:
            result = subprocess.run(
                ["python3", "scripts/v6_run_matrix.py", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                self.log_success("Matrix runner help executed successfully")
                execution_tests.append(True)
            else:
                self.log_error(f"Matrix runner help failed: {result.stderr}")
                execution_tests.append(False)

        except Exception as e:
            self.log_error(f"Error testing matrix runner: {e}")
            execution_tests.append(False)

        # Test ranking script help
        try:
            result = subprocess.run(
                ["python3", "scripts/v6_rank.py", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                self.log_success("Ranking script help executed successfully")
                execution_tests.append(True)
            else:
                self.log_error(f"Ranking script help failed: {result.stderr}")
                execution_tests.append(False)

        except Exception as e:
            self.log_error(f"Error testing ranking script: {e}")
            execution_tests.append(False)

        # Test monitor script help
        try:
            result = subprocess.run(
                ["python3", "scripts/v6_monitor.py", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                self.log_success("Monitor script help executed successfully")
                execution_tests.append(True)
            else:
                self.log_error(f"Monitor script help failed: {result.stderr}")
                execution_tests.append(False)

        except Exception as e:
            self.log_error(f"Error testing monitor script: {e}")
            execution_tests.append(False)

        # Test promotion decision help
        try:
            result = subprocess.run(
                ["python3", "scripts/decide_promotion.py", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                self.log_success("Promotion decision help executed successfully")
                execution_tests.append(True)
            else:
                self.log_error(f"Promotion decision help failed: {result.stderr}")
                execution_tests.append(False)

        except Exception as e:
            self.log_error(f"Error testing promotion decision: {e}")
            execution_tests.append(False)

        execution_valid = all(execution_tests)

        self.validation_results["dry_run_execution"] = {
            "passed": execution_valid,
            "tests_passed": sum(execution_tests),
            "total_tests": len(execution_tests),
        }

        return execution_valid

    def generate_validation_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report."""
        print("\n📊 Generating validation report...")

        total_checks = len(self.validation_results)
        passed_checks = sum(
            1
            for result in self.validation_results.values()
            if result.get("passed", False)
        )

        report = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "validation_summary": {
                "total_checks": total_checks,
                "passed_checks": passed_checks,
                "failed_checks": total_checks - passed_checks,
                "success_rate": passed_checks / total_checks
                if total_checks > 0
                else 0.0,
                "overall_status": "PASSED"
                if passed_checks == total_checks
                else "FAILED",
            },
            "detailed_results": self.validation_results,
            "errors": self.errors,
            "warnings": self.warnings,
            "recommendations": [],
        }

        # Generate recommendations
        if self.errors:
            report["recommendations"].append(
                "Address all errors before proceeding with V6 implementation"
            )

        if self.warnings:
            report["recommendations"].append(
                "Review warnings for potential improvements"
            )

        if passed_checks == total_checks:
            report["recommendations"].append("V6 pipeline is ready for execution")
        else:
            report["recommendations"].append(
                "Fix failed validation checks before production use"
            )

        return report

    def run_full_validation(self) -> bool:
        """Run complete validation suite."""
        print("🚀 Starting V6 Pipeline Validation")
        print("=" * 60)

        validation_steps = [
            ("File Structure", self.validate_file_structure),
            ("L32 Matrix", self.validate_l32_matrix),
            ("Base Configuration", self.validate_base_config),
            ("Script Syntax", self.validate_scripts_syntax),
            ("Cost Utility Implementation", self.validate_cost_utility_implementation),
            ("Statistical Gates", self.validate_statistical_gates),
            ("Workflow Integration", self.validate_workflow_integration),
            ("Dry Run Execution", self.test_dry_run_execution),
        ]

        all_passed = True

        for step_name, step_function in validation_steps:
            try:
                step_result = step_function()
                if not step_result:
                    all_passed = False
            except Exception as e:
                self.log_error(
                    f"Validation step '{step_name}' failed with exception: {e}"
                )
                all_passed = False

        # Generate final report
        report = self.generate_validation_report()

        # Save report
        report_path = Path("artifacts/v6_validation_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # Print summary
        print("\n" + "=" * 60)
        print("🎯 V6 PIPELINE VALIDATION COMPLETE")
        print("=" * 60)

        summary = report["validation_summary"]
        print(f"Overall Status: {summary['overall_status']}")
        print(f"Checks Passed: {summary['passed_checks']}/{summary['total_checks']}")
        print(f"Success Rate: {summary['success_rate']:.1%}")
        print(f"Errors: {len(self.errors)}")
        print(f"Warnings: {len(self.warnings)}")

        if summary["overall_status"] == "PASSED":
            print("\n✅ V6 pipeline is ready for execution!")
        else:
            print("\n❌ V6 pipeline has validation issues that need to be addressed")

        print(f"\n📄 Full validation report saved to: {report_path}")

        return all_passed


def main():
    parser = argparse.ArgumentParser(description="Validate V6 pipeline implementation")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Run in dry-run mode (default: True)",
    )
    parser.add_argument(
        "--no-execution-tests", action="store_true", help="Skip script execution tests"
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    validator = V6PipelineValidator(dry_run=args.dry_run)

    if args.no_execution_tests:
        # Monkey patch to skip execution tests
        validator.test_dry_run_execution = lambda: True

    success = validator.run_full_validation()

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
