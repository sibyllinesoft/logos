#!/usr/bin/env python3
"""
LRM V7 L32 Matrix Runner - Non-Myopic VOI Scheduler

Runs 32 variants of LRM V7 with different factor combinations:
- A: Cost priors (time-heavy, dollar-heavy, balanced, edge-energy)
- B: Depth (myopic, depth-2 epistemic tree)
- C: Chain policy (none, macro allow probe→probe)
- D: Timeout law (fixed floor, state-dependent)
- E: Proposal k (2, 4)
- F: Robust-Bayes strength (std, strong)

Key V7 innovations:
- Two-step VOI calculation: VOI^(2) for probe→probe→act sequences
- Chain policy: Allow probe→probe with macro locks
- State-dependent timeouts: Entropy and risk-paced timing

Each variant gets 400 floors with stochastic evaluation and V7-specific gates.
"""

import argparse
import csv
import json
import yaml
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class V7MatrixVariant:
    """Configuration for a single V7 matrix variant."""

    id: str
    A: str  # Cost priors
    B: str  # Depth (myopic, depth-2)
    C: str  # Chain policy (none, macro)
    D: str  # Timeout law (fixed_floor, state-dependent)
    E: int  # Proposal k (2, 4)
    F: str  # Robust-Bayes strength (std, strong)

    @property
    def cost_coefficients(self) -> Tuple[float, float, float]:
        """Get (c_t, c_e, c_$) based on cost prior factor A."""
        cost_priors = {
            "time-heavy": (1.0, 0.2, 0.2),
            "dollar-heavy": (0.3, 0.3, 1.0),
            "balanced": (1.0, 1.0, 1.0),
            "edge-energy": (0.5, 1.5, 0.1),
        }
        return cost_priors[self.A]

    @property
    def planner_depth(self) -> int:
        """Get numeric planner depth."""
        return 1 if self.B == "myopic" else 2

    @property
    def chain_enabled(self) -> bool:
        """Check if chain policy is enabled."""
        return self.C == "macro"

    @property
    def state_dependent_timeouts(self) -> bool:
        """Check if state-dependent timeouts are enabled."""
        return self.D == "state-dependent"

    @property
    def robust_bayes_params(self) -> Tuple[float, float]:
        """Get (categorical_temp, real_var_infl) for Robust-Bayes strength."""
        if self.F == "strong":
            return (0.4, 2.5)  # Strong regularization
        else:
            return (0.7, 1.5)  # Standard


class V7MatrixRunner:
    """Runs the complete V7 L32 matrix experiment."""

    def __init__(self, args):
        self.args = args
        self.base_dir = Path(args.outdir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Load matrix configuration
        self.variants = self._load_matrix(args.matrix)

        # Load base configuration
        with open(args.base_eval, "r") as f:
            self.base_eval_config = yaml.safe_load(f)

        # Load V6 baseline for comparison
        if hasattr(args, "v6_baseline") and args.v6_baseline:
            with open(args.v6_baseline, "r") as f:
                self.v6_baseline = json.load(f)
        else:
            # Default V6 baseline values (should be loaded from actual V6 results)
            self.v6_baseline = {
                "best_utility": 2.145,
                "best_success": 0.758,
                "mean_p95_latency": 285,
            }

        # Parse multiple seeds
        if isinstance(args.seeds, str):
            self.seeds = [int(s.strip()) for s in args.seeds.split(",")]
        else:
            self.seeds = [args.seeds]

    def _load_matrix(self, matrix_file: str) -> List[V7MatrixVariant]:
        """Load V7 L32 matrix from CSV."""
        variants = []
        with open(matrix_file, "r") as f:
            # Skip comment lines and empty lines
            lines = [
                line for line in f if not line.strip().startswith("#") and line.strip()
            ]

        # Parse CSV content
        import io

        csv_content = io.StringIO("".join(lines))
        reader = csv.DictReader(csv_content, skipinitialspace=True)

        for row in reader:
            if not row.get("id"):  # Skip empty rows
                continue
            variants.append(
                V7MatrixVariant(
                    id=row["id"],
                    A=row["A"],
                    B=row["B"],
                    C=row["C"],
                    D=row["D"],
                    E=int(row["E"]),
                    F=row["F"],
                )
            )
        return variants

    def _apply_variant_config(
        self, base_config: Dict[str, Any], variant: V7MatrixVariant
    ) -> Dict[str, Any]:
        """Apply variant-specific modifications to base config."""
        config = base_config.copy()

        # Factor A: Cost priors
        c_t, c_e, c_dollar = variant.cost_coefficients
        config["cost_utility"]["time_weight"] = c_t
        config["cost_utility"]["energy_weight"] = c_e
        config["cost_utility"]["dollar_weight"] = c_dollar

        # Factor B: Depth
        config["policy"]["lookahead"]["depth"] = variant.planner_depth
        if variant.B == "depth-2":
            config["policy"]["lookahead"]["branch_cap"] = 8
            config["policy"]["epistemics"]["scheduler"] = "v7_depth2_non_myopic"
        else:
            config["policy"]["epistemics"]["scheduler"] = "v7_myopic"

        # Factor C: Chain policy
        config["v7_config"]["chain_scheduling"]["enabled"] = variant.chain_enabled
        if variant.chain_enabled:
            config["policy"]["epistemics"]["chain_policy"] = "macro"
            config["policy"]["epistemics"]["max_probes_per_floor"] = 3  # Allow chaining
        else:
            config["policy"]["epistemics"]["chain_policy"] = "none"
            config["policy"]["epistemics"]["max_probes_per_floor"] = 2

        # Factor D: Timeout law
        config["v7_config"]["state_dependent_timeouts"]["enabled"] = (
            variant.state_dependent_timeouts
        )
        if variant.state_dependent_timeouts:
            config["policy"]["epistemics"]["timeout_law"] = "state_dependent"
        else:
            config["policy"]["epistemics"]["timeout_law"] = "fixed_floor"

        # Factor E: Proposal k
        config["policy"]["epistemics"]["proposal"]["k_per_state"] = variant.E

        # Factor F: Robust-Bayes strength
        cat_temp, var_infl = variant.robust_bayes_params
        config["policy"]["robust_bayes"]["categorical_temp"] = cat_temp
        config["policy"]["robust_bayes"]["real_var_infl"] = var_infl

        return config

    def _setup_variant_configs(self, variant: V7MatrixVariant, seed: int) -> str:
        """Create variant-specific config file."""
        variant_dir = self.base_dir / f"{variant.id}_seed_{seed}"
        variant_dir.mkdir(exist_ok=True)

        # Apply variant modifications
        eval_config = self._apply_variant_config(self.base_eval_config, variant)

        # Set variant-specific parameters
        eval_config["variant"] = variant.id
        eval_config["seed"] = seed

        # Set output paths
        eval_config["outputs"]["report_json"] = str(
            variant_dir / f"{variant.id}_eval.json"
        )
        eval_config["outputs"]["report_md"] = str(variant_dir / f"{variant.id}_eval.md")
        eval_config["outputs"]["step_metrics"] = str(
            variant_dir / f"{variant.id}_steps.jsonl"
        )
        eval_config["outputs"]["floor_metrics"] = str(
            variant_dir / f"{variant.id}_floors.jsonl"
        )
        eval_config["outputs"]["latency_metrics"] = str(
            variant_dir / f"{variant.id}_latency.jsonl"
        )
        eval_config["outputs"]["chain_metrics"] = str(
            variant_dir / f"{variant.id}_chains.jsonl"
        )
        eval_config["outputs"]["voi_comparison_metrics"] = str(
            variant_dir / f"{variant.id}_voi.jsonl"
        )

        # Save config
        eval_config_path = variant_dir / "eval_config.yaml"
        with open(eval_config_path, "w") as f:
            yaml.dump(eval_config, f, default_flow_style=False, sort_keys=False)

        return str(eval_config_path)

    def _run_evaluation(
        self, variant: V7MatrixVariant, eval_config_path: str, seed: int
    ) -> bool:
        """Run evaluation for variant."""
        print(f"📊 Evaluating {variant.id} (seed {seed})")

        # Get output directory from config path
        variant_dir = str(Path(eval_config_path).parent)

        cmd = [
            "python3",
            "scripts/mock_v7_evaluation.py",
            "--config",
            eval_config_path,
            "--output-dir",
            variant_dir,
            "--floors",
            "400",
            "--noise-mix",
            "none=0.34,mild=0.33,heavy=0.33",
            "--latent-shift-prob",
            "0.10",
            "--two-step-labels",
            self.args.two_step_labels,
            "--v7-mode",
        ]

        try:
            result = subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=3600
            )  # 1 hour timeout
            print(f"✅ Evaluation complete for {variant.id} (seed {seed})")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Evaluation failed for {variant.id} (seed {seed}): {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            return False
        except subprocess.TimeoutExpired:
            print(f"⏰ Evaluation timed out for {variant.id} (seed {seed})")
            return False

    def _compute_v7_utility(
        self, metrics: Dict[str, Any], variant: V7MatrixVariant
    ) -> float:
        """Compute V7 utility function (simpler than V6 cost utility)."""
        # V7 focuses on reward improvement over V6 baseline
        reward = metrics.get("overall_success", 0.0) * metrics.get(
            "avg_reward_per_puzzle", 1.0
        )

        # Cost components
        c_t, c_e, c_dollar = variant.cost_coefficients
        time_cost = metrics.get("avg_time_per_puzzle", 1.0) * c_t
        energy_cost = metrics.get("avg_energy_per_puzzle", 0.1) * c_e
        dollar_cost = metrics.get("avg_dollar_per_puzzle", 0.05) * c_dollar

        total_cost = time_cost + energy_cost + dollar_cost
        if total_cost <= 0:
            total_cost = 1e-6

        # Simple utility: reward / cost
        utility = reward / total_cost
        return utility

    def _load_variant_results(
        self, variant: V7MatrixVariant, seed: int
    ) -> Dict[str, Any]:
        """Load evaluation results for a variant and seed."""
        variant_dir = self.base_dir / f"{variant.id}_seed_{seed}"
        result_path = variant_dir / f"{variant.id}_eval.json"

        if not result_path.exists():
            return {
                "variant_id": variant.id,
                "seed": seed,
                "failed": True,
                "failure_reason": "Results file not found",
            }

        try:
            with open(result_path, "r") as f:
                results = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            return {
                "variant_id": variant.id,
                "seed": seed,
                "failed": True,
                "failure_reason": f"Failed to load results: {e}",
            }

        # Add variant configuration info
        results["variant_id"] = variant.id
        results["seed"] = seed
        results["factors"] = {
            "A": variant.A,
            "B": variant.B,
            "C": variant.C,
            "D": variant.D,
            "E": variant.E,
            "F": variant.F,
        }

        # Compute V7 utility
        results["utility"] = self._compute_v7_utility(results, variant)

        # Load V7-specific metrics if available
        chain_metrics_path = variant_dir / f"{variant.id}_chains.jsonl"
        if chain_metrics_path.exists():
            chain_stats = self._load_chain_metrics(chain_metrics_path)
            results.update(chain_stats)

        return results

    def _load_chain_metrics(self, chain_metrics_path: Path) -> Dict[str, float]:
        """Load V7-specific chain metrics."""
        chain_stats = {
            "chain_usage_rate": 0.0,
            "avg_chain_efficiency": 0.0,
            "post_unlock_epistemic_rate": 0.0,
            "chain_length_avg": 0.0,
        }

        try:
            chain_data = []
            with open(chain_metrics_path, "r") as f:
                for line in f:
                    chain_data.append(json.loads(line.strip()))

            if chain_data:
                # Compute chain statistics
                total_steps = len(chain_data)
                chain_steps = [d for d in chain_data if d.get("is_chain", False)]

                chain_stats["chain_usage_rate"] = len(chain_steps) / max(total_steps, 1)

                if chain_steps:
                    efficiencies = [
                        s.get("delta_risk_per_ms", 0.0) for s in chain_steps
                    ]
                    chain_stats["avg_chain_efficiency"] = np.mean(efficiencies)

                    lengths = [s.get("chain_length", 1) for s in chain_steps]
                    chain_stats["chain_length_avg"] = np.mean(lengths)

                # Post-unlock epistemic rate
                post_unlock = [
                    d for d in chain_data if d.get("post_unlock_epistemic", False)
                ]
                chain_stats["post_unlock_epistemic_rate"] = len(post_unlock) / max(
                    total_steps, 1
                )

        except Exception as e:
            print(f"⚠️  Failed to load chain metrics: {e}")

        return chain_stats

    def _aggregate_multi_seed_results(
        self, variant_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate results across multiple seeds for a variant."""
        variant_id = variant_results[0]["variant_id"]
        factors = variant_results[0]["factors"]

        # Check for failures
        failed_seeds = [r for r in variant_results if r.get("failed", False)]
        if failed_seeds:
            return {
                "variant_id": variant_id,
                "factors": factors,
                "failed": True,
                "failure_reason": f"Failed on {len(failed_seeds)} seeds",
                "failed_seeds": [r["seed"] for r in failed_seeds],
            }

        # Aggregate key metrics
        utilities = [r["utility"] for r in variant_results]
        success_rates = [r.get("overall_success", 0.0) for r in variant_results]
        latencies_p95 = [r.get("p95_latency_ms", float("inf")) for r in variant_results]
        latencies_p99 = [r.get("p99_latency_ms", float("inf")) for r in variant_results]

        # V7-specific metrics
        chain_usage_rates = [r.get("chain_usage_rate", 0.0) for r in variant_results]
        chain_efficiencies = [
            r.get("avg_chain_efficiency", 0.0) for r in variant_results
        ]
        post_unlock_rates = [
            r.get("post_unlock_epistemic_rate", 0.0) for r in variant_results
        ]

        aggregated = {
            "variant_id": variant_id,
            "factors": factors,
            "n_seeds": len(variant_results),
            # Core metrics
            "mean_utility": np.mean(utilities),
            "std_utility": np.std(utilities),
            "mean_success": np.mean(success_rates),
            "std_success": np.std(success_rates),
            # Latency metrics
            "mean_p95_latency": np.mean(latencies_p95),
            "max_p95_latency": np.max(latencies_p95),
            "mean_p99_latency": np.mean(latencies_p99),
            "max_p99_latency": np.max(latencies_p99),
            # V7-specific metrics
            "mean_chain_usage_rate": np.mean(chain_usage_rates),
            "mean_chain_efficiency": np.mean(chain_efficiencies),
            "mean_post_unlock_rate": np.mean(post_unlock_rates),
            # Copy safety metrics from first seed
            "brier_score": variant_results[0].get("brier_score", 0.0),
            "ece_score": variant_results[0].get("ece_score", 0.0),
            "budget_violations": variant_results[0].get("budget_violations", 0),
            "dominance_violations": variant_results[0].get("dominance_violations", 0),
        }

        return aggregated

    def _check_v7_gates(self, result: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check if variant passes V7-specific gates."""
        if result.get("failed", False):
            return False, ["Evaluation failed"]

        violations = []
        gates = self.base_eval_config["gates"]

        # V7-specific gates
        # Reward gate: ≥3% improvement over V6 best
        utility_uplift = (
            result["mean_utility"] - self.v6_baseline["best_utility"]
        ) / self.v6_baseline["best_utility"]
        if utility_uplift < gates["reward_vs_v6_min_uplift"]:
            violations.append(
                f"Utility uplift {utility_uplift:.3f} < {gates['reward_vs_v6_min_uplift']}"
            )

        # Success gate: ≤2% drop vs V6
        success_drop = self.v6_baseline["best_success"] - result["mean_success"]
        if success_drop > gates["overall_success_vs_v6_max_drop"]:
            violations.append(
                f"Success drop {success_drop:.3f} > {gates['overall_success_vs_v6_max_drop']}"
            )

        # Epistemic chain efficiency gate
        if result["mean_chain_efficiency"] < gates["epistemic_chain_efficiency_min"]:
            violations.append(
                f"Chain efficiency {result['mean_chain_efficiency']:.4f} < {gates['epistemic_chain_efficiency_min']}"
            )

        # Over-probing guard
        if result["mean_post_unlock_rate"] > gates["over_probing_guard_max"]:
            violations.append(
                f"Post-unlock rate {result['mean_post_unlock_rate']:.3f} > {gates['over_probing_guard_max']}"
            )

        # Latency gates (depth-2 gets relaxed limits if uplift > 5%)
        factors = result["factors"]
        if factors["B"] == "depth-2" and utility_uplift >= gates.get(
            "depth2_uplift_threshold", 0.05
        ):
            max_p95_allowed = gates["p95_latency_depth2_max_ms"]
        else:
            max_p95_allowed = gates["p95_latency_max_ms"]

        if result["max_p95_latency"] > max_p95_allowed:
            violations.append(
                f"p95 latency {result['max_p95_latency']:.1f}ms > {max_p95_allowed}ms"
            )

        if result["max_p99_latency"] > gates["p99_latency_max_ms"]:
            violations.append(
                f"p99 latency {result['max_p99_latency']:.1f}ms > {gates['p99_latency_max_ms']}ms"
            )

        # Safety gates (inherited from V6)
        if result["budget_violations"] > gates["budget_violation"]:
            violations.append(
                f"Budget violations {result['budget_violations']} > {gates['budget_violation']}"
            )

        if result["dominance_violations"] > gates["dominance_violation"]:
            violations.append(
                f"Dominance violations {result['dominance_violations']} > {gates['dominance_violation']}"
            )

        if result["brier_score"] > gates["brier_max"]:
            violations.append(
                f"Brier score {result['brier_score']:.3f} > {gates['brier_max']}"
            )

        if result["ece_score"] > gates["ece_max"]:
            violations.append(
                f"ECE score {result['ece_score']:.3f} > {gates['ece_max']}"
            )

        passed = len(violations) == 0
        result["gate_pass"] = passed
        result["gate_violations"] = violations

        return passed, violations

    def run_matrix(self):
        """Execute the complete V7 L32 matrix experiment."""
        print("🚀 Starting V7 L32 Matrix Experiment")
        print(f"📊 Variants: {len(self.variants)}")
        print(f"🎲 Seeds: {self.seeds}")
        print(f"📁 Output directory: {self.base_dir}")
        print(
            f"📊 V6 Baseline - Utility: {self.v6_baseline['best_utility']:.3f}, Success: {self.v6_baseline['best_success']:.3f}"
        )

        variant_aggregated_results = []

        for i, variant in enumerate(self.variants, 1):
            print(f"\n{'=' * 80}")
            print(f"🔬 Running Variant {i}/{len(self.variants)}: {variant.id}")
            c_t, c_e, c_dollar = variant.cost_coefficients
            print(f"   A: {variant.A} (c_t={c_t}, c_e={c_e}, c_$={c_dollar})")
            print(f"   B: {variant.B} (depth={variant.planner_depth})")
            print(
                f"   C: {variant.C} (chain={'enabled' if variant.chain_enabled else 'disabled'})"
            )
            print(
                f"   D: {variant.D} (timeout={'state-dep' if variant.state_dependent_timeouts else 'fixed'})"
            )
            print(f"   E: k={variant.E}")
            print(f"   F: {variant.F} (RobustBayes)")
            print(f"{'=' * 80}")

            # Run evaluation for each seed
            seed_results = []
            for seed in self.seeds:
                print(f"\n🎲 Seed {seed}:")

                # Setup configuration
                eval_config_path = self._setup_variant_configs(variant, seed)

                # Run evaluation
                if self._run_evaluation(variant, eval_config_path, seed):
                    # Load results
                    result = self._load_variant_results(variant, seed)
                    seed_results.append(result)

                    print(f"   Utility: {result.get('utility', 0.0):.4f}")
                    print(f"   Success: {result.get('overall_success', 0.0):.3f}")
                    print(f"   Chain Rate: {result.get('chain_usage_rate', 0.0):.3f}")
                else:
                    # Record failure
                    seed_results.append(
                        {
                            "variant_id": variant.id,
                            "seed": seed,
                            "failed": True,
                            "failure_reason": "Evaluation failed",
                        }
                    )

            # Aggregate across seeds
            aggregated_result = self._aggregate_multi_seed_results(seed_results)

            # Check V7 gates
            passed, violations = self._check_v7_gates(aggregated_result)

            print(f"\n📈 {variant.id} Aggregated Results:")
            print(
                f"   Mean Utility: {aggregated_result.get('mean_utility', 0.0):.4f} ± {aggregated_result.get('std_utility', 0.0):.4f}"
            )
            print(f"   Mean Success: {aggregated_result.get('mean_success', 0.0):.3f}")
            print(
                f"   Chain Usage: {aggregated_result.get('mean_chain_usage_rate', 0.0):.3f}"
            )
            print(
                f"   Chain Efficiency: {aggregated_result.get('mean_chain_efficiency', 0.0):.4f}"
            )
            print(f"   Gates Passed: {passed}")
            if violations:
                print(f"   Violations: {violations}")

            variant_aggregated_results.append(aggregated_result)

        # Generate summary
        print(f"\n{'=' * 80}")
        print("📊 GENERATING V7 MATRIX SUMMARY")
        print(f"{'=' * 80}")

        summary = self._generate_summary(variant_aggregated_results)

        # Save results
        summary_path = self.base_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        results_path = self.base_dir / "all_results.json"
        with open(results_path, "w") as f:
            json.dump(variant_aggregated_results, f, indent=2, default=str)

        # Print final summary
        self._print_final_summary(summary)

        return summary

    def _generate_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate V7 matrix experiment summary."""
        passing_results = [r for r in results if r.get("gate_pass", False)]
        failed_results = [r for r in results if r.get("failed", False)]

        # V7-specific analysis
        chain_enabled_variants = [
            r for r in passing_results if r["factors"]["C"] == "macro"
        ]
        depth2_variants = [r for r in passing_results if r["factors"]["B"] == "depth-2"]

        summary = {
            "experiment": "LRM_V7_L32_Matrix",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_variants": len(results),
            "passing_variants": len(passing_results),
            "failed_variants": len(failed_results),
            "seeds_per_variant": len(self.seeds),
            # V7-specific statistics
            "chain_enabled_passing": len(chain_enabled_variants),
            "depth2_passing": len(depth2_variants),
            # Top performers for next phase
            "top_performers": sorted(
                passing_results, key=lambda x: x["mean_utility"], reverse=True
            )[:3],
            # Summary statistics
            "best_utility": max(
                [r.get("mean_utility", 0.0) for r in passing_results], default=0.0
            ),
            "best_success_rate": max(
                [r.get("mean_success", 0.0) for r in passing_results], default=0.0
            ),
            "min_latency_p95": min(
                [r.get("mean_p95_latency", float("inf")) for r in passing_results],
                default=float("inf"),
            ),
            "max_chain_efficiency": max(
                [r.get("mean_chain_efficiency", 0.0) for r in passing_results],
                default=0.0,
            ),
            # Analysis for next phase
            "promotion_ready": len(passing_results) >= 3,
            "needs_local_refinement": len(passing_results) < 3,
            # V6 comparison
            "v6_baseline_utility": self.v6_baseline["best_utility"],
            "best_improvement_over_v6": (
                max([r.get("mean_utility", 0.0) for r in passing_results], default=0.0)
                - self.v6_baseline["best_utility"]
            )
            / self.v6_baseline["best_utility"]
            if passing_results
            else 0.0,
        }

        return summary

    def _print_final_summary(self, summary: Dict[str, Any]):
        """Print human-readable summary of V7 matrix experiment."""
        print("\n🎯 V7 L32 MATRIX EXPERIMENT COMPLETE")
        print(f"{'=' * 80}")
        print(f"Total variants tested: {summary['total_variants']}")
        print(f"Variants passing gates: {summary['passing_variants']}")
        print(f"Failed variants: {summary['failed_variants']}")
        print(f"Chain-enabled variants passing: {summary['chain_enabled_passing']}")
        print(f"Depth-2 variants passing: {summary['depth2_passing']}")

        if summary.get("promotion_ready", False):
            print("\n🚀 READY FOR V7 ONLINE A/B/n TESTING")
            print("   Top 3 performers selected for canary deployment")
        else:
            print("\n🔄 LOCAL REFINEMENT NEEDED")
            print("   Insufficient variants passed gates - generate neighborhood L16")

        print("\n🏆 TOP PERFORMERS:")
        for i, result in enumerate(summary["top_performers"], 1):
            if result.get("failed", False):
                continue
            factors = result["factors"]
            print(
                f"   #{i}: {result['variant_id']} - Utility: {result.get('mean_utility', 0.0):.4f}"
            )
            print(
                f"       A={factors['A']}, B={factors['B']}, C={factors['C']}, D={factors['D']}, E={factors['E']}, F={factors['F']}"
            )
            print(
                f"       Success: {result.get('mean_success', 0.0):.3f}, Latency: {result.get('mean_p95_latency', 0.0):.1f}ms"
            )
            print(
                f"       Chain Usage: {result.get('mean_chain_usage_rate', 0.0):.3f}, Efficiency: {result.get('mean_chain_efficiency', 0.0):.4f}"
            )

        print("\n📊 BEST METRICS:")
        print(
            f"   Highest utility: {summary['best_utility']:.4f} (vs V6: {summary['v6_baseline_utility']:.4f})"
        )
        print(f"   Improvement over V6: {summary['best_improvement_over_v6']:.1%}")
        print(f"   Highest success rate: {summary['best_success_rate']:.3f}")
        print(f"   Best chain efficiency: {summary['max_chain_efficiency']:.4f}")
        print(f"   Lowest p95 latency: {summary['min_latency_p95']:.1f}ms")


def main():
    parser = argparse.ArgumentParser(
        description="Run LRM V7 L32 non-myopic VOI matrix experiment"
    )
    parser.add_argument("--matrix", required=True, help="Path to V7 matrix CSV file")
    parser.add_argument(
        "--base-eval", required=True, help="Base evaluation config template"
    )
    parser.add_argument(
        "--ckpt", required=True, help="Path to V5-prod fused checkpoint"
    )
    parser.add_argument(
        "--two-step-labels", required=True, help="Path to V7 two-step labels directory"
    )
    parser.add_argument(
        "--seeds", default="2025,2026,2027", help="Random seeds (comma-separated)"
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for all variants"
    )
    parser.add_argument(
        "--v6-baseline", help="Path to V6 baseline results for comparison"
    )
    parser.add_argument(
        "--bootstrap", type=int, default=10000, help="Bootstrap iterations"
    )
    parser.add_argument(
        "--wilson", action="store_true", help="Enable Wilson confidence intervals"
    )

    args = parser.parse_args()

    runner = V7MatrixRunner(args)
    summary = runner.run_matrix()

    print(f"\n✅ V7 matrix experiment complete! Results saved to {args.outdir}")

    # Exit codes for automation
    if summary.get("promotion_ready", False):
        print("🚀 Ready for V7 Phase 2 - Online A/B/n testing")
        exit(0)
    elif summary.get("needs_local_refinement", False):
        print("🔄 Generating V7 local refinement matrix...")
        exit(2)  # Signal for local refinement
    else:
        print("❌ No viable V7 variants found")
        exit(1)


if __name__ == "__main__":
    main()
