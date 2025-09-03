#!/usr/bin/env python3
"""
Complete L24/L12 Experimental Matrix Orchestrator
Executes the complete experimental evaluation pipeline for cognitive games hardening.

Implements the full Workstream D - Batched Exploration:
1. L24 matrix execution with 8 factors × 3 levels
2. L12 effort sweep with 6 factors × 2 levels
3. Statistical analysis with BCa confidence intervals
4. Policy distillation from best MCTS trees
5. Success criteria validation and reporting

Based on TODO.md requirements for Phase 4.
"""

import argparse
import json
import yaml
import subprocess
import time
import logging
from pathlib import Path
from typing import Dict, List, Any
import sys


class ExperimentalPipeline:
    """Orchestrates the complete L24/L12 experimental pipeline."""

    def __init__(self, args):
        self.args = args
        self.setup_logging()

        # Setup paths
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.artifacts_dir = self.output_dir / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)

        self.logs_dir = self.output_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)

        # Load configurations
        with open(args.matrix_config, "r") as f:
            self.matrix_config = yaml.safe_load(f)

        with open(args.sweep_config, "r") as f:
            self.sweep_config = yaml.safe_load(f)

        with open(args.budget_config, "r") as f:
            self.budget_config = yaml.safe_load(f)

        with open(args.gates_config, "r") as f:
            self.gates_config = yaml.safe_load(f)

        # Pipeline state
        self.pipeline_results = {
            "l24_results": None,
            "l12_results": None,
            "statistical_analysis": None,
            "distilled_models": {},
            "success_criteria_evaluation": None,
            "overall_success": False,
        }

        # Timing
        self.start_time = time.time()
        self.phase_times = {}

    def setup_logging(self):
        """Setup comprehensive logging."""
        log_dir = Path(self.args.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_dir / "complete_pipeline.log"),
                logging.StreamHandler(),
            ],
        )

        self.logger = logging.getLogger(__name__)

    def run_complete_pipeline(self) -> Dict[str, Any]:
        """Execute the complete experimental pipeline."""
        self.logger.info("🚀 Starting complete L24/L12 experimental pipeline")

        try:
            # Phase 1: L24 Matrix Execution
            self.phase_times["l24_start"] = time.time()
            self.logger.info("📊 Phase 1: Executing L24 experimental matrix")
            self.pipeline_results["l24_results"] = self.run_l24_matrix()
            self.phase_times["l24_end"] = time.time()

            if not self.pipeline_results["l24_results"]:
                raise Exception("L24 matrix execution failed")

            # Phase 2: L12 Effort Sweep
            self.phase_times["l12_start"] = time.time()
            self.logger.info("🔧 Phase 2: Executing L12 effort sweep")
            self.pipeline_results["l12_results"] = self.run_l12_sweep()
            self.phase_times["l12_end"] = time.time()

            if not self.pipeline_results["l12_results"]:
                raise Exception("L12 effort sweep failed")

            # Phase 3: Statistical Analysis
            self.phase_times["stats_start"] = time.time()
            self.logger.info("📈 Phase 3: Computing statistical analysis")
            self.pipeline_results["statistical_analysis"] = (
                self.run_statistical_analysis()
            )
            self.phase_times["stats_end"] = time.time()

            # Phase 4: Policy Distillation
            self.phase_times["distillation_start"] = time.time()
            self.logger.info("🧠 Phase 4: Distilling policies from MCTS trees")
            self.pipeline_results["distilled_models"] = self.run_policy_distillation()
            self.phase_times["distillation_end"] = time.time()

            # Phase 5: Success Criteria Evaluation
            self.phase_times["evaluation_start"] = time.time()
            self.logger.info("🎯 Phase 5: Evaluating success criteria")
            self.pipeline_results["success_criteria_evaluation"] = (
                self.evaluate_success_criteria()
            )
            self.phase_times["evaluation_end"] = time.time()

            # Generate final report
            self.phase_times["reporting_start"] = time.time()
            final_report = self.generate_final_report()
            self.save_pipeline_results(final_report)
            self.phase_times["reporting_end"] = time.time()

            self.pipeline_results["overall_success"] = self.determine_overall_success()

            # Print summary
            self.print_pipeline_summary()

            return final_report

        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            self.pipeline_results["error"] = str(e)
            return self.pipeline_results

    def run_l24_matrix(self) -> Dict[str, Any]:
        """Execute L24 experimental matrix."""
        cmd = [
            "python3",
            "scripts/run_matrix_l24.py",
            "--matrix-config",
            self.args.matrix_config,
            "--budget-config",
            self.args.budget_config,
            "--output-dir",
            str(self.artifacts_dir / "L24"),
        ]

        if self.args.parallel_workers:
            cmd.extend(["--parallel", str(self.args.parallel_workers)])

        try:
            self.logger.info(f"Running L24 matrix: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)

            # Load results
            results_file = self.artifacts_dir / "L24" / "l24_analysis.json"
            if results_file.exists():
                with open(results_file, "r") as f:
                    return json.load(f)
            else:
                self.logger.warning("L24 results file not found")
                return {"success": False, "error": "Results file not found"}

        except subprocess.CalledProcessError as e:
            self.logger.error(f"L24 matrix failed: {e.stderr}")
            return {"success": False, "error": e.stderr}

    def run_l12_sweep(self) -> Dict[str, Any]:
        """Execute L12 effort sweep."""
        cmd = [
            "python3",
            "scripts/run_sweep_l12.py",
            "--sweep-config",
            self.args.sweep_config,
            "--budget-config",
            self.args.budget_config,
            "--output-dir",
            str(self.artifacts_dir / "L12"),
        ]

        if self.args.parallel_workers:
            cmd.extend(["--parallel", str(self.args.parallel_workers)])

        try:
            self.logger.info(f"Running L12 sweep: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)

            # Load results
            results_file = self.artifacts_dir / "L12" / "l12_analysis.json"
            if results_file.exists():
                with open(results_file, "r") as f:
                    return json.load(f)
            else:
                self.logger.warning("L12 results file not found")
                return {"success": False, "error": "Results file not found"}

        except subprocess.CalledProcessError as e:
            self.logger.error(f"L12 sweep failed: {e.stderr}")
            return {"success": False, "error": e.stderr}

    def run_statistical_analysis(self) -> Dict[str, Any]:
        """Compute comprehensive statistical analysis."""
        l24_results_file = self.artifacts_dir / "L24" / "l24_results.json"
        l12_results_file = self.artifacts_dir / "L12" / "l12_results.json"

        cmd = [
            "python3",
            "scripts/compute_stats.py",
            "--l24-results",
            str(l24_results_file),
            "--l12-results",
            str(l12_results_file),
            "--output",
            str(self.artifacts_dir / "statistical_analysis.json"),
            "--bootstrap",
            "10000",
            "--confidence-level",
            "0.95",
            "--fdr-alpha",
            "0.05",
        ]

        try:
            self.logger.info(f"Computing statistics: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)

            # Load results
            stats_file = self.artifacts_dir / "statistical_analysis.json"
            if stats_file.exists():
                with open(stats_file, "r") as f:
                    return json.load(f)
            else:
                return {"success": False, "error": "Statistics file not found"}

        except subprocess.CalledProcessError as e:
            self.logger.error(f"Statistical analysis failed: {e.stderr}")
            return {"success": False, "error": e.stderr}

    def run_policy_distillation(self) -> Dict[str, Dict[str, Any]]:
        """Distill policies from MCTS trees."""
        distilled_models = {}

        # Find tree directories
        trees_dirs = [
            self.artifacts_dir / "trees",
            self.artifacts_dir / "L24" / "artifacts" / "trees",
            self.artifacts_dir / "L12" / "artifacts" / "trees",
        ]

        for trees_dir in trees_dirs:
            if not trees_dir.exists():
                continue

            # Distill policy for each experiment type
            for experiment_type in ["L24", "L12"]:
                tree_pattern = f"*{experiment_type}*.json"

                output_model = (
                    self.artifacts_dir
                    / f"distilled_policy_{experiment_type.lower()}.pt"
                )

                cmd = [
                    "python3",
                    "scripts/distill_from_mcts.py",
                    "--trees-dir",
                    str(trees_dir),
                    "--output-model",
                    str(output_model),
                    "--max-trees",
                    "1000",  # Limit for performance
                    "--batch-size",
                    "64",
                    "--epochs",
                    "50",
                    "--learning-rate",
                    "0.001",
                ]

                try:
                    self.logger.info(
                        f"Distilling {experiment_type} policy from {trees_dir}"
                    )
                    result = subprocess.run(
                        cmd, check=True, capture_output=True, text=True
                    )

                    # Load distillation report
                    report_file = (
                        output_model.parent / f"{output_model.stem}_report.json"
                    )
                    if report_file.exists():
                        with open(report_file, "r") as f:
                            distilled_models[experiment_type] = json.load(f)
                    else:
                        distilled_models[experiment_type] = {
                            "success": True,
                            "model_path": str(output_model),
                        }

                except subprocess.CalledProcessError as e:
                    self.logger.warning(
                        f"Policy distillation failed for {experiment_type}: {e.stderr}"
                    )
                    distilled_models[experiment_type] = {
                        "success": False,
                        "error": e.stderr,
                    }

        return distilled_models

    def evaluate_success_criteria(self) -> Dict[str, Any]:
        """Evaluate results against TODO.md success criteria."""
        evaluation = {
            "criteria_evaluated": [],
            "criteria_met": 0,
            "total_criteria": 0,
            "overall_success": False,
        }

        # Utility targets: ΔUtility ≥ +5% for EventLog & Battleship
        if self.pipeline_results["l24_results"]:
            l24_analysis = self.pipeline_results["l24_results"]

            # EventLog utility target
            eventlog_criterion = self.evaluate_utility_criterion(
                l24_analysis, "eventlog", 0.05, "EventLog ΔUtility ≥ +5%"
            )
            evaluation["criteria_evaluated"].append(eventlog_criterion)

            # Battleship utility target
            battleship_criterion = self.evaluate_utility_criterion(
                l24_analysis, "battleship", 0.05, "Battleship ΔUtility ≥ +5%"
            )
            evaluation["criteria_evaluated"].append(battleship_criterion)

        # Efficiency targets
        if self.pipeline_results["l24_results"]:
            # EventLog expand-bytes reduction ≥25%
            expand_bytes_criterion = self.evaluate_efficiency_criterion(
                l24_analysis,
                "eventlog_expand_bytes",
                -0.25,
                "EventLog expand-bytes ≥25% reduction",
            )
            evaluation["criteria_evaluated"].append(expand_bytes_criterion)

            # EventLog queries reduction ≥20%
            queries_criterion = self.evaluate_efficiency_criterion(
                l24_analysis,
                "eventlog_queries",
                -0.20,
                "EventLog queries ≥20% reduction",
            )
            evaluation["criteria_evaluated"].append(queries_criterion)

            # Battleship probes reduction ≥15%
            probes_criterion = self.evaluate_efficiency_criterion(
                l24_analysis,
                "battleship_probes",
                -0.15,
                "Battleship probes ≥15% reduction",
            )
            evaluation["criteria_evaluated"].append(probes_criterion)

        # Effort reduction target from L12
        if self.pipeline_results["l12_results"]:
            l12_analysis = self.pipeline_results["l12_results"]
            effort_criterion = self.evaluate_effort_criterion(
                l12_analysis, -0.15, "Δeffort ≥15% reduction"
            )
            evaluation["criteria_evaluated"].append(effort_criterion)

        # Budget parity requirement
        budget_criterion = self.evaluate_budget_parity()
        evaluation["criteria_evaluated"].append(budget_criterion)

        # Statistical validation
        stats_criterion = self.evaluate_statistical_validation()
        evaluation["criteria_evaluated"].append(stats_criterion)

        # Count met criteria
        evaluation["criteria_met"] = sum(
            1 for c in evaluation["criteria_evaluated"] if c.get("met", False)
        )
        evaluation["total_criteria"] = len(evaluation["criteria_evaluated"])

        # Overall success (≥80% criteria must be met)
        success_rate = (
            evaluation["criteria_met"] / evaluation["total_criteria"]
            if evaluation["total_criteria"] > 0
            else 0
        )
        evaluation["overall_success"] = success_rate >= 0.8
        evaluation["success_rate"] = success_rate

        return evaluation

    def evaluate_utility_criterion(
        self, analysis: Dict[str, Any], game: str, threshold: float, description: str
    ) -> Dict[str, Any]:
        """Evaluate utility improvement criterion."""
        criterion = {
            "name": description,
            "type": "utility_improvement",
            "game": game,
            "threshold": threshold,
            "met": False,
            "value": None,
            "confidence_interval": None,
        }

        # Look for game-specific results in L24 analysis
        if "success_criteria_evaluation" in analysis:
            success_eval = analysis["success_criteria_evaluation"]
            game_key = f"{game}_utility"

            if game_key in success_eval["details"]:
                game_results = success_eval["details"][game_key]
                criterion["value"] = game_results.get("value", 0)
                criterion["met"] = game_results.get("met", False)

                if "confidence_interval" in game_results:
                    criterion["confidence_interval"] = game_results[
                        "confidence_interval"
                    ]

        return criterion

    def evaluate_efficiency_criterion(
        self, analysis: Dict[str, Any], metric: str, threshold: float, description: str
    ) -> Dict[str, Any]:
        """Evaluate efficiency improvement criterion."""
        criterion = {
            "name": description,
            "type": "efficiency_improvement",
            "metric": metric,
            "threshold": threshold,
            "met": False,
            "value": None,
            "confidence_interval": None,
        }

        if "success_criteria_evaluation" in analysis:
            success_eval = analysis["success_criteria_evaluation"]

            if metric in success_eval["details"]:
                metric_results = success_eval["details"][metric]
                criterion["value"] = metric_results.get("value", 0)
                criterion["met"] = metric_results.get("met", False)

                if "confidence_interval" in metric_results:
                    criterion["confidence_interval"] = metric_results[
                        "confidence_interval"
                    ]

        return criterion

    def evaluate_effort_criterion(
        self, analysis: Dict[str, Any], threshold: float, description: str
    ) -> Dict[str, Any]:
        """Evaluate effort reduction criterion."""
        criterion = {
            "name": description,
            "type": "effort_reduction",
            "threshold": threshold,
            "met": False,
            "value": None,
            "confidence_interval": None,
        }

        if "success_criteria_evaluation" in analysis:
            success_eval = analysis["success_criteria_evaluation"]

            if "effort_reduction_15_percent" in success_eval["details"]:
                effort_results = success_eval["details"]["effort_reduction_15_percent"]
                criterion["met"] = effort_results.get("met", False)
                criterion["configurations_meeting"] = effort_results.get(
                    "configurations_meeting", 0
                )

        return criterion

    def evaluate_budget_parity(self) -> Dict[str, Any]:
        """Evaluate budget parity requirement."""
        criterion = {
            "name": "Budget parity within ±5%",
            "type": "budget_parity",
            "threshold": 0.05,
            "met": False,
            "violations": [],
        }

        # Check budget violations from both L24 and L12
        for exp_type, results in [
            ("L24", self.pipeline_results["l24_results"]),
            ("L12", self.pipeline_results["l12_results"]),
        ]:
            if results and "budget_analysis" in results:
                budget_analysis = results["budget_analysis"]
                violations = budget_analysis.get("violations", [])

                if violations:
                    criterion["violations"].extend(
                        [f"{exp_type}: {v}" for v in violations]
                    )

        criterion["met"] = len(criterion["violations"]) == 0

        return criterion

    def evaluate_statistical_validation(self) -> Dict[str, Any]:
        """Evaluate statistical validation requirements."""
        criterion = {
            "name": "Statistical validation with BCa 95% CIs",
            "type": "statistical_validation",
            "met": False,
            "bca_computed": False,
            "fdr_controlled": False,
        }

        if self.pipeline_results["statistical_analysis"]:
            stats = self.pipeline_results["statistical_analysis"]

            # Check if BCa confidence intervals were computed
            l24_analysis = stats.get("l24_analysis", {})
            if "bca_confidence_intervals" in l24_analysis:
                criterion["bca_computed"] = True

            # Check if FDR control was applied
            if any(
                "fdr_controlled" in family.get("details", {})
                for family in l24_analysis.get("bca_confidence_intervals", {}).values()
            ):
                criterion["fdr_controlled"] = True

            criterion["met"] = criterion["bca_computed"] and criterion["fdr_controlled"]

        return criterion

    def determine_overall_success(self) -> bool:
        """Determine overall pipeline success."""
        if not self.pipeline_results["success_criteria_evaluation"]:
            return False

        evaluation = self.pipeline_results["success_criteria_evaluation"]
        return evaluation.get("overall_success", False)

    def generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive final report."""
        total_time = time.time() - self.start_time

        report = {
            "experiment_info": {
                "name": "L24_L12_Cognitive_Games_Hardening",
                "start_time": self.start_time,
                "total_duration_seconds": total_time,
                "total_duration_formatted": self.format_duration(total_time),
                "phases_completed": len(
                    [k for k in self.phase_times.keys() if k.endswith("_end")]
                ),
            },
            "phase_timing": self.compute_phase_timing(),
            "l24_matrix_results": self.pipeline_results["l24_results"],
            "l12_sweep_results": self.pipeline_results["l12_results"],
            "statistical_analysis": self.pipeline_results["statistical_analysis"],
            "distilled_models": self.pipeline_results["distilled_models"],
            "success_criteria_evaluation": self.pipeline_results[
                "success_criteria_evaluation"
            ],
            "overall_success": self.pipeline_results["overall_success"],
            "recommendations": self.generate_recommendations(),
        }

        return report

    def compute_phase_timing(self) -> Dict[str, Dict[str, float]]:
        """Compute timing for each phase."""
        phases = {
            "l24_matrix": ("l24_start", "l24_end"),
            "l12_sweep": ("l12_start", "l12_end"),
            "statistical_analysis": ("stats_start", "stats_end"),
            "policy_distillation": ("distillation_start", "distillation_end"),
            "success_evaluation": ("evaluation_start", "evaluation_end"),
            "reporting": ("reporting_start", "reporting_end"),
        }

        timing = {}
        for phase_name, (start_key, end_key) in phases.items():
            if start_key in self.phase_times and end_key in self.phase_times:
                duration = self.phase_times[end_key] - self.phase_times[start_key]
                timing[phase_name] = {
                    "duration_seconds": duration,
                    "duration_formatted": self.format_duration(duration),
                    "start_time": self.phase_times[start_key],
                    "end_time": self.phase_times[end_key],
                }

        return timing

    def format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format."""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds / 60:.1f}m"
        else:
            return f"{seconds / 3600:.1f}h"

    def generate_recommendations(self) -> List[str]:
        """Generate recommendations based on results."""
        recommendations = []

        # Based on success criteria results
        if self.pipeline_results["success_criteria_evaluation"]:
            evaluation = self.pipeline_results["success_criteria_evaluation"]

            if not evaluation["overall_success"]:
                recommendations.append(
                    "Overall success criteria not met - investigate specific failures"
                )

                # Specific recommendations based on failed criteria
                for criterion in evaluation["criteria_evaluated"]:
                    if not criterion.get("met", True):
                        if criterion["type"] == "utility_improvement":
                            recommendations.append(
                                f"Improve {criterion['game']} utility - current: {criterion.get('value', 'unknown')}, target: {criterion['threshold']}"
                            )
                        elif criterion["type"] == "efficiency_improvement":
                            recommendations.append(
                                f"Optimize {criterion['metric']} - current: {criterion.get('value', 'unknown')}, target: {criterion['threshold']}"
                            )
                        elif criterion["type"] == "budget_parity":
                            recommendations.append(
                                "Address budget parity violations for fair comparison"
                            )
            else:
                recommendations.append(
                    "All success criteria met - consider promotion to production"
                )

        # Based on statistical analysis
        if self.pipeline_results["statistical_analysis"]:
            stats = self.pipeline_results["statistical_analysis"]

            # Check effect sizes
            if (
                "meta_analysis" in stats
                and "combined_effect_size" in stats["meta_analysis"]
            ):
                effect_size = stats["meta_analysis"]["combined_effect_size"]
                if abs(effect_size) < 0.5:
                    recommendations.append(
                        "Effect sizes are small - consider investigating larger parameter changes"
                    )

        # Based on distillation results
        if self.pipeline_results["distilled_models"]:
            for exp_type, model_results in self.pipeline_results[
                "distilled_models"
            ].items():
                if model_results.get("success", False):
                    recommendations.append(
                        f"Successfully distilled {exp_type} policy - ready for deployment"
                    )
                else:
                    recommendations.append(
                        f"Policy distillation failed for {exp_type} - investigate tree quality"
                    )

        if not recommendations:
            recommendations.append(
                "Pipeline completed successfully with no specific recommendations"
            )

        return recommendations

    def save_pipeline_results(self, report: Dict[str, Any]):
        """Save comprehensive pipeline results."""
        # Save main report
        report_file = self.output_dir / "complete_pipeline_report.json"
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # Save individual components
        components_dir = self.output_dir / "components"
        components_dir.mkdir(exist_ok=True)

        for component, data in [
            ("l24_results", self.pipeline_results["l24_results"]),
            ("l12_results", self.pipeline_results["l12_results"]),
            ("statistical_analysis", self.pipeline_results["statistical_analysis"]),
            (
                "success_evaluation",
                self.pipeline_results["success_criteria_evaluation"],
            ),
        ]:
            if data:
                with open(components_dir / f"{component}.json", "w") as f:
                    json.dump(data, f, indent=2, default=str)

        self.logger.info(f"Pipeline results saved to {report_file}")

    def print_pipeline_summary(self):
        """Print human-readable pipeline summary."""
        print(f"\n{'=' * 80}")
        print("🎯 COMPLETE L24/L12 EXPERIMENTAL PIPELINE SUMMARY")
        print(f"{'=' * 80}")

        total_time = time.time() - self.start_time
        print(f"Total execution time: {self.format_duration(total_time)}")

        # Phase timing summary
        phase_timing = self.compute_phase_timing()
        print("\n⏱️  PHASE TIMING:")
        for phase_name, timing in phase_timing.items():
            print(
                f"   {phase_name.replace('_', ' ').title()}: {timing['duration_formatted']}"
            )

        # Results summary
        print("\n📊 RESULTS SUMMARY:")
        if self.pipeline_results["l24_results"]:
            l24_info = self.pipeline_results["l24_results"].get("experiment_info", {})
            print(
                f"   L24 Matrix: {l24_info.get('successful_configurations', 0)}/{l24_info.get('total_configurations', 0)} successful"
            )

        if self.pipeline_results["l12_results"]:
            l12_info = self.pipeline_results["l12_results"].get("experiment_info", {})
            print(
                f"   L12 Sweep: {l12_info.get('successful_configurations', 0)}/{l12_info.get('total_configurations', 0)} successful"
            )

        # Success criteria
        if self.pipeline_results["success_criteria_evaluation"]:
            evaluation = self.pipeline_results["success_criteria_evaluation"]
            print("\n🎯 SUCCESS CRITERIA:")
            print(
                f"   Criteria met: {evaluation['criteria_met']}/{evaluation['total_criteria']}"
            )
            print(f"   Success rate: {evaluation['success_rate']:.1%}")
            print(
                f"   Overall success: {'✅ YES' if evaluation['overall_success'] else '❌ NO'}"
            )

            # Failed criteria
            failed_criteria = [
                c for c in evaluation["criteria_evaluated"] if not c.get("met", True)
            ]
            if failed_criteria:
                print("\n❌ FAILED CRITERIA:")
                for criterion in failed_criteria:
                    print(f"   - {criterion['name']}")

        # Recommendations
        recommendations = self.generate_recommendations()
        if recommendations:
            print("\n💡 RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec}")

        # Final status
        if self.pipeline_results["overall_success"]:
            print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print("   Ready for promotion to production")
        else:
            print("\n⚠️  PIPELINE COMPLETED WITH ISSUES")
            print("   Review failed criteria and apply recommendations")


def main():
    parser = argparse.ArgumentParser(
        description="Run complete L24/L12 experimental matrix pipeline"
    )
    parser.add_argument(
        "--matrix-config", required=True, help="Path to L24 matrix configuration"
    )
    parser.add_argument(
        "--sweep-config", required=True, help="Path to L12 sweep configuration"
    )
    parser.add_argument(
        "--budget-config", required=True, help="Path to budget configuration"
    )
    parser.add_argument(
        "--gates-config", required=True, help="Path to acceptance gates configuration"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for all results"
    )
    parser.add_argument(
        "--parallel-workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configurations without execution",
    )

    args = parser.parse_args()

    if args.dry_run:
        print("🔍 Dry run mode - validating all configurations...")

        configs_to_check = [
            (args.matrix_config, "L24 matrix"),
            (args.sweep_config, "L12 sweep"),
            (args.budget_config, "Budget"),
            (args.gates_config, "Gates"),
        ]

        all_valid = True
        for config_path, config_name in configs_to_check:
            try:
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                print(f"✅ {config_name} configuration: {config_path}")
            except Exception as e:
                print(f"❌ {config_name} configuration failed: {e}")
                all_valid = False

        if all_valid:
            print("✅ All configurations valid - ready for execution")
        else:
            print("❌ Configuration validation failed")
            sys.exit(1)

        return

    # Run complete pipeline
    pipeline = ExperimentalPipeline(args)

    try:
        final_report = pipeline.run_complete_pipeline()

        # Exit with appropriate code
        if pipeline.pipeline_results["overall_success"]:
            print("\n🎉 Complete pipeline finished successfully!")
            sys.exit(0)
        else:
            print("\n⚠️  Pipeline completed but success criteria not fully met")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n🛑 Pipeline interrupted by user")
        sys.exit(2)
    except Exception as e:
        print(f"\n💥 Pipeline failed with error: {e}")
        sys.exit(3)


if __name__ == "__main__":
    main()
