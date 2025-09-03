#!/usr/bin/env python3
"""
R3 - Controlled Experiment Matrix Runner
========================================

Comprehensive 24-cell grid experiment framework for epistemic learning system validation.
Grid: depth ∈ {0,1,2}, β ∈ {0,0.2,0.4}, η ∈ {0,0.1}, k ∈ {3,5}, λ₀ ∈ {0.6,0.8}

Key Features:
- 24-cell factorial experiment design
- Wilson confidence intervals for statistical validation
- Comprehensive metrics: Wilson-LB@95%, probe efficiency, monotonicity, Brier/ECE
- Selection criteria: argmax mean Wilson-LB with safety/calibration constraints
- Parallel execution with proper statistical analysis

Usage:
    python scripts/sweep.py --config configs/experiment_matrix.yaml --output-dir artifacts/experiment_matrix
"""

import argparse
import json
import yaml
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor, as_completed
import subprocess
import time
from itertools import product
from scipy import stats
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentCondition:
    """Single experiment condition in the matrix."""

    depth: int
    beta: float
    eta: float
    k: int
    lambda_0: float
    condition_id: str = field(init=False)

    def __post_init__(self):
        self.condition_id = f"d{self.depth}_b{self.beta:.1f}_e{self.eta:.1f}_k{self.k}_l{self.lambda_0:.1f}"

    def to_config(self) -> Dict[str, Any]:
        """Convert to scheduler configuration."""
        return {
            "max_depth": self.depth,
            "beta": self.beta,
            "eta": self.eta,
            "k_best": self.k,
            "lambda_init": self.lambda_0,
            "enable_variance_penalty": self.eta > 0.0,
            "enable_entropy_bonus": self.beta > 0.0,
        }


@dataclass
class ExperimentResult:
    """Result from a single experiment run."""

    condition: ExperimentCondition
    seed: int
    metrics: Dict[str, float]
    success: bool
    error_message: str = ""
    runtime_seconds: float = 0.0


@dataclass
class WilsonConfidenceInterval:
    """Wilson confidence interval for proportion."""

    lower_bound: float
    upper_bound: float
    point_estimate: float
    n_samples: int


class StatisticalAnalyzer:
    """Statistical analysis tools for experiment results."""

    @staticmethod
    def wilson_confidence_interval(
        successes: int, trials: int, confidence: float = 0.95
    ) -> WilsonConfidenceInterval:
        """Compute Wilson confidence interval for proportion."""
        if trials == 0:
            return WilsonConfidenceInterval(0.0, 0.0, 0.0, 0)

        p = successes / trials
        z = stats.norm.ppf(1 - (1 - confidence) / 2)

        denominator = 1 + z**2 / trials
        center = (p + z**2 / (2 * trials)) / denominator
        margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / denominator

        return WilsonConfidenceInterval(
            lower_bound=max(0.0, center - margin),
            upper_bound=min(1.0, center + margin),
            point_estimate=p,
            n_samples=trials,
        )

    @staticmethod
    def compute_monotonicity_score(values: List[float]) -> float:
        """Compute monotonicity score (fraction of pairs in correct order)."""
        if len(values) < 2:
            return 1.0

        correct_pairs = 0
        total_pairs = 0

        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if values[i] != values[j]:  # Skip ties
                    if values[i] <= values[j]:  # Expect non-decreasing
                        correct_pairs += 1
                    total_pairs += 1

        return correct_pairs / total_pairs if total_pairs > 0 else 1.0

    @staticmethod
    def compute_probe_efficiency(
        risk_reductions: List[float], costs: List[float]
    ) -> float:
        """Compute probe efficiency: ΔRisk/cost per probe."""
        if not risk_reductions or not costs:
            return 0.0

        total_risk_reduction = sum(risk_reductions)
        total_cost = sum(costs)

        return total_risk_reduction / total_cost if total_cost > 0 else 0.0


class ExperimentRunner:
    """Runs individual experiments with specific configurations."""

    def __init__(self, base_config: Dict[str, Any], templates: List[str]):
        self.base_config = base_config
        self.templates = templates

    def run_single_experiment(
        self, condition: ExperimentCondition, seed: int, output_dir: Path
    ) -> ExperimentResult:
        """Run a single experiment with given condition and seed."""
        start_time = time.time()

        try:
            # Create experiment-specific config
            experiment_config = self.base_config.copy()
            experiment_config["scheduler"] = condition.to_config()
            experiment_config["seed"] = seed
            experiment_config["condition_id"] = condition.condition_id

            # Write config file
            config_path = (
                output_dir / f"config_{condition.condition_id}_seed{seed}.yaml"
            )
            with open(config_path, "w") as f:
                yaml.safe_dump(experiment_config, f)

            # Run evaluation
            results_path = (
                output_dir / f"results_{condition.condition_id}_seed{seed}.json"
            )

            cmd = [
                "python",
                "scripts/eval_lrm_v5.py",
                "--config",
                str(config_path),
                "--output",
                str(results_path),
                "--templates",
            ] + self.templates

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=1800
            )  # 30 min timeout

            if result.returncode != 0:
                return ExperimentResult(
                    condition=condition,
                    seed=seed,
                    metrics={},
                    success=False,
                    error_message=f"Evaluation failed: {result.stderr}",
                    runtime_seconds=time.time() - start_time,
                )

            # Load results
            with open(results_path, "r") as f:
                results_data = json.load(f)

            # Extract key metrics
            metrics = self._extract_metrics(results_data)

            return ExperimentResult(
                condition=condition,
                seed=seed,
                metrics=metrics,
                success=True,
                runtime_seconds=time.time() - start_time,
            )

        except Exception as e:
            return ExperimentResult(
                condition=condition,
                seed=seed,
                metrics={},
                success=False,
                error_message=str(e),
                runtime_seconds=time.time() - start_time,
            )

    def _extract_metrics(self, results_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract key metrics from evaluation results."""
        metrics = {}

        # Template-wise unlock success rates
        templates_data = results_data.get("unlock_success_by_template", {})
        for template in self.templates:
            template_data = templates_data.get(template, {})
            metrics[f"unlock_success_{template}"] = template_data.get(
                "success_rate", 0.0
            )
            metrics[f"unlock_wilson_lb_{template}"] = template_data.get(
                "wilson_ci_lower", 0.0
            )

        # Overall metrics
        metrics["overall_success_rate"] = results_data.get("overall_success", {}).get(
            "rate", 0.0
        )
        metrics["probe_efficiency"] = results_data.get("probe_efficiency_avg", 0.0)
        metrics["brier_score"] = results_data.get("brier", 1.0)
        metrics["ece"] = results_data.get("ece", 1.0)
        metrics["runtime_seconds"] = results_data.get("runtime_seconds", 0.0)

        # Query efficiency
        metrics["queries_per_puzzle"] = results_data.get("queries_per_puzzle_avg", 0.0)
        metrics["median_epistemics_per_floor"] = results_data.get(
            "median_epistemics_per_floor", 0.0
        )

        # Scheduler-specific metrics
        scheduler_stats = results_data.get("scheduler_stats", {})
        metrics["mean_utility"] = scheduler_stats.get("mean_utility", 0.0)
        metrics["mean_depth"] = scheduler_stats.get("mean_depth", 0.0)
        metrics["budget_efficiency"] = scheduler_stats.get(
            "budget_manager_stats", {}
        ).get("budget_efficiency", 0.0)

        return metrics


class ExperimentMatrixRunner:
    """Main coordinator for the 24-cell experiment matrix."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.templates = config.get(
            "templates", ["numeric", "symbolic", "blocks", "combo"]
        )
        self.n_seeds = config.get("n_seeds", 3)
        self.max_workers = config.get("max_workers", 4)

        # Generate experiment matrix
        self.conditions = self._generate_experiment_matrix()
        logger.info(f"Generated {len(self.conditions)} experiment conditions")

        # Initialize experiment runner
        self.experiment_runner = ExperimentRunner(
            config.get("base_config", {}), self.templates
        )

    def _generate_experiment_matrix(self) -> List[ExperimentCondition]:
        """Generate 24-cell experiment matrix."""
        # Parameter grid
        depths = [0, 1, 2]
        betas = [0.0, 0.2, 0.4]
        etas = [0.0, 0.1]
        ks = [3, 5]
        lambda_0s = [0.6, 0.8]

        # Generate all combinations
        conditions = []
        for depth, beta, eta, k, lambda_0 in product(
            depths, betas, etas, ks, lambda_0s
        ):
            condition = ExperimentCondition(
                depth=depth, beta=beta, eta=eta, k=k, lambda_0=lambda_0
            )
            conditions.append(condition)

        logger.info(f"Experiment matrix: {len(conditions)} conditions")
        logger.info(f"  depth: {depths}")
        logger.info(f"  beta: {betas}")
        logger.info(f"  eta: {etas}")
        logger.info(f"  k: {ks}")
        logger.info(f"  lambda_0: {lambda_0s}")

        return conditions

    def run_experiment_matrix(self, output_dir: Path) -> Dict[str, Any]:
        """Run the complete experiment matrix."""
        logger.info(
            f"Starting experiment matrix with {len(self.conditions)} conditions × {self.n_seeds} seeds"
        )

        # Prepare experiment tasks
        tasks = []
        for condition in self.conditions:
            for seed in range(self.n_seeds):
                tasks.append((condition, seed))

        logger.info(f"Total experiments to run: {len(tasks)}")

        # Run experiments in parallel
        results = []
        completed = 0

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(
                    self.experiment_runner.run_single_experiment,
                    condition,
                    seed,
                    output_dir,
                ): (condition, seed)
                for condition, seed in tasks
            }

            # Collect results as they complete
            for future in as_completed(future_to_task):
                condition, seed = future_to_task[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1

                    success_indicator = "✅" if result.success else "❌"
                    logger.info(
                        f"{success_indicator} [{completed}/{len(tasks)}] {condition.condition_id} seed{seed} "
                        f"({result.runtime_seconds:.1f}s)"
                    )

                except Exception as e:
                    logger.error(
                        f"❌ [{completed + 1}/{len(tasks)}] {condition.condition_id} seed{seed} failed: {e}"
                    )
                    results.append(
                        ExperimentResult(
                            condition=condition,
                            seed=seed,
                            metrics={},
                            success=False,
                            error_message=str(e),
                        )
                    )
                    completed += 1

        logger.info(f"Experiment matrix complete: {len(results)} results")

        # Analyze results
        analysis = self._analyze_results(results)

        return {
            "experiment_config": self.config,
            "conditions": [c.to_config() for c in self.conditions],
            "results": [self._result_to_dict(r) for r in results],
            "analysis": analysis,
            "summary": {
                "total_experiments": len(results),
                "successful_experiments": sum(1 for r in results if r.success),
                "failed_experiments": sum(1 for r in results if not r.success),
                "total_runtime_hours": sum(r.runtime_seconds for r in results) / 3600,
            },
        }

    def _analyze_results(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Analyze experiment matrix results."""
        logger.info("Analyzing experiment matrix results")

        # Group results by condition
        condition_results = {}
        for result in results:
            condition_id = result.condition.condition_id
            if condition_id not in condition_results:
                condition_results[condition_id] = []
            condition_results[condition_id].append(result)

        # Compute condition-level statistics
        condition_stats = {}
        analyzer = StatisticalAnalyzer()

        for condition_id, cond_results in condition_results.items():
            successful_results = [r for r in cond_results if r.success]

            if not successful_results:
                logger.warning(f"No successful results for condition {condition_id}")
                continue

            stats_dict = {}

            # Wilson confidence intervals for template unlock rates
            template_wilson_lbs = []
            for template in self.templates:
                unlock_successes = sum(
                    1
                    for r in successful_results
                    if r.metrics.get(f"unlock_success_{template}", 0) >= 0.9
                )
                wilson_ci = analyzer.wilson_confidence_interval(
                    unlock_successes, len(successful_results)
                )

                stats_dict[f"unlock_success_{template}_wilson_lb"] = (
                    wilson_ci.lower_bound
                )
                stats_dict[f"unlock_success_{template}_point"] = (
                    wilson_ci.point_estimate
                )
                template_wilson_lbs.append(wilson_ci.lower_bound)

            # Mean Wilson lower bound across templates
            stats_dict["mean_wilson_lb"] = np.mean(template_wilson_lbs)
            stats_dict["min_wilson_lb"] = np.min(template_wilson_lbs)

            # Templates meeting Wilson-LB ≥ 0.90 threshold
            templates_passing = sum(1 for lb in template_wilson_lbs if lb >= 0.9)
            stats_dict["templates_passing_wilson"] = templates_passing
            stats_dict["templates_passing_fraction"] = templates_passing / len(
                self.templates
            )

            # Aggregate other metrics
            metric_names = [
                "probe_efficiency",
                "brier_score",
                "ece",
                "overall_success_rate",
            ]
            for metric in metric_names:
                values = [
                    r.metrics.get(metric, 0)
                    for r in successful_results
                    if metric in r.metrics
                ]
                if values:
                    stats_dict[f"{metric}_mean"] = np.mean(values)
                    stats_dict[f"{metric}_std"] = np.std(values)
                    stats_dict[f"{metric}_min"] = np.min(values)
                    stats_dict[f"{metric}_max"] = np.max(values)

            # Monotonicity checks
            probe_effs = [
                r.metrics.get("probe_efficiency", 0) for r in successful_results
            ]
            stats_dict["probe_efficiency_monotonicity"] = (
                analyzer.compute_monotonicity_score(probe_effs)
            )

            condition_stats[condition_id] = stats_dict

        # Selection criteria: argmax mean Wilson-LB with constraints
        best_condition = None
        best_wilson_lb = -1.0

        safety_constraints = {
            "brier_score_mean": 0.12,  # ≤ 0.12
            "ece_mean": 0.03,  # ≤ 0.03
            "probe_efficiency_mean": 0.05,  # ≥ 0.05
        }

        valid_conditions = []
        for condition_id, stats in condition_stats.items():
            # Check safety constraints
            brier_ok = (
                stats.get("brier_score_mean", 1.0)
                <= safety_constraints["brier_score_mean"]
            )
            ece_ok = stats.get("ece_mean", 1.0) <= safety_constraints["ece_mean"]
            probe_eff_ok = (
                stats.get("probe_efficiency_mean", 0.0)
                >= safety_constraints["probe_efficiency_mean"]
            )

            if brier_ok and ece_ok and probe_eff_ok:
                valid_conditions.append(condition_id)

                # Check if best so far
                wilson_lb = stats.get("mean_wilson_lb", 0.0)
                if wilson_lb > best_wilson_lb:
                    best_wilson_lb = wilson_lb
                    best_condition = condition_id

        # Create ranking
        condition_ranking = sorted(
            condition_stats.keys(),
            key=lambda cid: condition_stats[cid].get("mean_wilson_lb", 0.0),
            reverse=True,
        )

        analysis = {
            "condition_statistics": condition_stats,
            "selection_criteria": {
                "primary_metric": "mean_wilson_lb",
                "safety_constraints": safety_constraints,
                "valid_conditions": valid_conditions,
                "best_condition": best_condition,
                "best_wilson_lb": best_wilson_lb,
            },
            "condition_ranking": condition_ranking,
            "summary_statistics": {
                "conditions_analyzed": len(condition_stats),
                "conditions_meeting_safety": len(valid_conditions),
                "best_mean_wilson_lb": max(
                    stats.get("mean_wilson_lb", 0) for stats in condition_stats.values()
                ),
                "conditions_with_all_templates_passing": sum(
                    1
                    for stats in condition_stats.values()
                    if stats.get("templates_passing_fraction", 0) == 1.0
                ),
            },
        }

        logger.info("Analysis complete:")
        logger.info(
            f"  Best condition: {best_condition} (Wilson-LB: {best_wilson_lb:.3f})"
        )
        logger.info(
            f"  Conditions meeting safety: {len(valid_conditions)}/{len(condition_stats)}"
        )
        logger.info(
            f"  All templates passing: {analysis['summary_statistics']['conditions_with_all_templates_passing']} conditions"
        )

        return analysis

    def _result_to_dict(self, result: ExperimentResult) -> Dict[str, Any]:
        """Convert ExperimentResult to dictionary."""
        return {
            "condition_id": result.condition.condition_id,
            "condition_config": result.condition.to_config(),
            "seed": result.seed,
            "success": result.success,
            "error_message": result.error_message,
            "runtime_seconds": result.runtime_seconds,
            "metrics": result.metrics,
        }


def main():
    """Main execution for experiment matrix runner."""
    parser = argparse.ArgumentParser(
        description="Run 24-cell controlled experiment matrix"
    )
    parser.add_argument(
        "--config", required=True, help="Experiment matrix configuration file"
    )
    parser.add_argument(
        "--output-dir", default="artifacts/experiment_matrix", help="Output directory"
    )
    parser.add_argument(
        "--max-workers", type=int, default=4, help="Maximum parallel workers"
    )
    parser.add_argument(
        "--n-seeds", type=int, default=3, help="Number of random seeds per condition"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Override with command line arguments
    config["max_workers"] = args.max_workers
    config["n_seeds"] = args.n_seeds

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("🧪 Starting R3 - Controlled Experiment Matrix")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Seeds per condition: {args.n_seeds}")
    logger.info(f"Max workers: {args.max_workers}")

    # Initialize and run experiment matrix
    matrix_runner = ExperimentMatrixRunner(config)
    results = matrix_runner.run_experiment_matrix(output_dir)

    # Save comprehensive results
    results_path = output_dir / "experiment_matrix_results.json"
    with open(results_path, "w") as f:
        json.dump(
            results,
            f,
            indent=2,
            default=lambda x: float(x) if isinstance(x, np.number) else x,
        )

    logger.info(f"Results saved to {results_path}")

    # Generate summary report
    analysis = results["analysis"]
    best_condition = analysis["selection_criteria"]["best_condition"]
    best_wilson_lb = analysis["selection_criteria"]["best_wilson_lb"]

    logger.info("🎯 R3 Experiment Matrix Summary:")
    logger.info(f"  Total experiments: {results['summary']['total_experiments']}")
    logger.info(f"  Successful: {results['summary']['successful_experiments']}")
    logger.info(f"  Failed: {results['summary']['failed_experiments']}")
    logger.info(
        f"  Total runtime: {results['summary']['total_runtime_hours']:.1f} hours"
    )
    logger.info(f"  Best condition: {best_condition}")
    logger.info(f"  Best Wilson-LB: {best_wilson_lb:.3f}")

    # Check R3 acceptance criteria
    success_criteria = []

    # Wilson-LB ≥ 0.90 for ≥3/4 templates
    valid_conditions = len(analysis["selection_criteria"]["valid_conditions"])
    total_conditions = len(analysis["condition_statistics"])
    wilson_criteria_met = best_wilson_lb >= 0.90 and valid_conditions > 0
    success_criteria.append(
        f"Wilson-LB ≥0.90: {wilson_criteria_met} (best: {best_wilson_lb:.3f})"
    )

    # Safety constraints met
    safety_met = valid_conditions > 0
    success_criteria.append(
        f"Safety constraints: {safety_met} ({valid_conditions}/{total_conditions} conditions)"
    )

    logger.info("🎯 R3 Acceptance Criteria:")
    for criterion in success_criteria:
        logger.info(f"  {criterion}")

    all_passed = all("True" in criterion for criterion in success_criteria)
    if all_passed and best_condition:
        print("✅ R3 - Controlled Experiment Matrix: ACCEPTANCE CRITERIA MET")
        print("🎉 24-cell factorial design successfully completed")
        print(f"📊 Best configuration: {best_condition}")
        print(f"📈 Wilson-LB: {best_wilson_lb:.3f}")

        # Save best configuration for deployment
        best_config_path = output_dir / "best_configuration.yaml"
        best_condition_obj = next(
            c for c in matrix_runner.conditions if c.condition_id == best_condition
        )
        with open(best_config_path, "w") as f:
            yaml.safe_dump(
                {
                    "scheduler": best_condition_obj.to_config(),
                    "selection_criteria": analysis["selection_criteria"],
                    "validation_metrics": analysis["condition_statistics"][
                        best_condition
                    ],
                },
                f,
            )
        logger.info(f"Best configuration saved to {best_config_path}")
    else:
        print("⚠️  R3 - Controlled Experiment Matrix: Some acceptance criteria not met")
        print("🔧 Review experimental conditions and safety constraints")

    return results


if __name__ == "__main__":
    main()
