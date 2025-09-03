#!/usr/bin/env python3
"""
LRM V6 L32 Matrix Runner - Cost Utility Optimization

Runs 32 variants of LRM V6 with different factor combinations:
- A: Cost priors (time-heavy, dollar-heavy, balanced, edge-energy)
- B: Entropy shaping coefficient β {0.0, 0.25, 0.5, 1.0}
- C: Risk aversion coefficient η {0.0, 0.25}
- D: Planner depth (myopic, depth-2 with branch cap 8)
- E: Probe scheduling guard (strict, lenient)

Implements cost utility function:
U(a) = E[ΔR|a] / (c_t*Δt + c_e*ΔE + c_$*Δ$) + β*E[ΔH|a] - η*Var(ΔR|a)

Each variant gets 400 floors (100 per template x 4 templates) with stochastic evaluation.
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
class V6MatrixVariant:
    """Configuration for a single V6 matrix variant."""

    id: str
    A: str  # Cost priors
    B: float  # Entropy shaping β
    C: float  # Risk aversion η
    D: str  # Planner depth
    E: str  # Probe scheduling guard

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
        return 1 if self.D == "myopic" else 2

    @property
    def probe_guard_params(self) -> Tuple[float, int]:
        """Get (tau_z, cap) for probe scheduling guard."""
        if self.E == "strict":
            return (0.08, 2)
        else:  # lenient
            return (0.15, 3)


class V6MatrixRunner:
    """Runs the complete V6 L32 matrix experiment."""

    def __init__(self, args):
        self.args = args
        self.base_dir = Path(args.outdir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Load matrix configuration
        self.variants = self._load_matrix(args.matrix)

        # Load base configuration
        with open(args.base_eval, "r") as f:
            self.base_eval_config = yaml.safe_load(f)

        # Parse multiple seeds
        if isinstance(args.seeds, str):
            self.seeds = [int(s.strip()) for s in args.seeds.split(",")]
        else:
            self.seeds = [args.seeds]

    def _load_matrix(self, matrix_file: str) -> List[V6MatrixVariant]:
        """Load V6 L32 matrix from CSV."""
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
                V6MatrixVariant(
                    id=row["id"],
                    A=row["A"],
                    B=float(row["B"]),
                    C=float(row["C"]),
                    D=row["D"],
                    E=row["E"],
                )
            )
        return variants

    def _apply_variant_config(
        self, base_config: Dict[str, Any], variant: V6MatrixVariant
    ) -> Dict[str, Any]:
        """Apply variant-specific modifications to base config."""
        config = base_config.copy()

        # Factor A: Cost priors
        c_t, c_e, c_dollar = variant.cost_coefficients
        config["cost_utility"]["time_weight"] = c_t
        config["cost_utility"]["energy_weight"] = c_e
        config["cost_utility"]["dollar_weight"] = c_dollar

        # Factor B: Entropy shaping coefficient β
        config["cost_utility"]["entropy_coefficient"] = variant.B

        # Factor C: Risk aversion coefficient η
        config["cost_utility"]["risk_aversion"] = variant.C

        # Factor D: Planner depth
        config["policy"]["lookahead"]["depth"] = variant.planner_depth
        if variant.D == "depth-2":
            config["policy"]["lookahead"]["branch_cap"] = 8

        # Factor E: Probe scheduling guard
        tau_z, probe_cap = variant.probe_guard_params
        config["policy"]["epistemics"]["entropy_lock_tau"] = tau_z
        config["policy"]["epistemics"]["max_probes_per_floor"] = probe_cap

        return config

    def _setup_variant_configs(self, variant: V6MatrixVariant, seed: int) -> str:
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

        # Save config
        eval_config_path = variant_dir / "eval_config.yaml"
        with open(eval_config_path, "w") as f:
            yaml.dump(eval_config, f, default_flow_style=False, sort_keys=False)

        return str(eval_config_path)

    def _run_evaluation(
        self, variant: V6MatrixVariant, eval_config_path: str, seed: int
    ) -> bool:
        """Run evaluation for variant."""
        print(f"📊 Evaluating {variant.id} (seed {seed})")

        # Get output directory from config path
        variant_dir = str(Path(eval_config_path).parent)

        cmd = [
            "python3",
            "scripts/mock_v6_evaluation.py",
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

    def _compute_cost_utility(
        self, metrics: Dict[str, Any], variant: V6MatrixVariant
    ) -> float:
        """Compute cost utility function U(a)."""
        # Expected reward change
        delta_reward = metrics.get("reward_delta_vs_baseline", 0.0)

        # Cost components
        c_t, c_e, c_dollar = variant.cost_coefficients
        delta_time = metrics.get("time_delta_vs_baseline", 0.0)
        delta_energy = metrics.get("energy_delta_vs_baseline", 0.0)
        delta_dollar = metrics.get("dollar_delta_vs_baseline", 0.0)

        # Entropy gain (information)
        delta_entropy = metrics.get("entropy_gain_per_episode", 0.0)

        # Reward variance (risk)
        reward_variance = metrics.get("reward_variance", 0.0)

        # Total cost denominator
        total_cost = c_t * delta_time + c_e * delta_energy + c_dollar * delta_dollar
        if total_cost <= 0:
            total_cost = 1e-6  # Avoid division by zero

        # Cost utility function
        utility = (
            (delta_reward / total_cost)
            + (variant.B * delta_entropy)
            - (variant.C * reward_variance)
        )

        return utility

    def _load_variant_results(
        self, variant: V6MatrixVariant, seed: int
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
        }

        # Compute cost utility
        results["cost_utility"] = self._compute_cost_utility(results, variant)

        return results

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
        utilities = [r["cost_utility"] for r in variant_results]
        success_rates = [r.get("overall_success", 0.0) for r in variant_results]
        latencies_p95 = [r.get("p95_latency_ms", float("inf")) for r in variant_results]
        latencies_p99 = [r.get("p99_latency_ms", float("inf")) for r in variant_results]

        # Statistical aggregation
        aggregated = {
            "variant_id": variant_id,
            "factors": factors,
            "n_seeds": len(variant_results),
            # Cost utility metrics
            "mean_utility": np.mean(utilities),
            "std_utility": np.std(utilities),
            "utility_variance_pct": (np.max(utilities) - np.min(utilities))
            / np.mean(utilities)
            if np.mean(utilities) > 0
            else 0.0,
            # Success metrics
            "mean_success": np.mean(success_rates),
            "std_success": np.std(success_rates),
            # Latency metrics
            "mean_p95_latency": np.mean(latencies_p95),
            "max_p95_latency": np.max(latencies_p95),
            "mean_p99_latency": np.mean(latencies_p99),
            "max_p99_latency": np.max(latencies_p99),
            # Copy representative values from first seed
            "brier_score": variant_results[0].get("brier_score", 0.0),
            "ece_score": variant_results[0].get("ece_score", 0.0),
            "budget_violations": variant_results[0].get("budget_violations", 0),
            "dominance_violations": variant_results[0].get("dominance_violations", 0),
        }

        return aggregated

    def _check_gates(self, result: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check if variant passes all gates."""
        if result.get("failed", False):
            return False, ["Evaluation failed"]

        violations = []
        gates = self.base_eval_config["gates"]
        baseline = self.base_eval_config["v5_baseline"]

        # Reward gate
        utility_uplift = (result["mean_utility"] - baseline["mean_utility"]) / baseline[
            "mean_utility"
        ]
        if utility_uplift < gates["reward_vs_v5_min_uplift"]:
            violations.append(
                f"Reward uplift {utility_uplift:.3f} < {gates['reward_vs_v5_min_uplift']}"
            )

        # Success gate
        success_drop = baseline["overall_success"] - result["mean_success"]
        if success_drop > gates["success_vs_v5_max_drop"]:
            violations.append(
                f"Success drop {success_drop:.3f} > {gates['success_vs_v5_max_drop']}"
            )

        # Latency gates
        if result["max_p95_latency"] > gates["p95_latency_max_ms"]:
            violations.append(
                f"p95 latency {result['max_p95_latency']:.1f}ms > {gates['p95_latency_max_ms']}ms"
            )

        if result["max_p99_latency"] > gates["p99_latency_max_ms"]:
            violations.append(
                f"p99 latency {result['max_p99_latency']:.1f}ms > {gates['p99_latency_max_ms']}ms"
            )

        # Safety gates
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

        # Stability gate
        if result["utility_variance_pct"] > gates["utility_variance_max"]:
            violations.append(
                f"Utility variance {result['utility_variance_pct']:.3f} > {gates['utility_variance_max']}"
            )

        passed = len(violations) == 0
        result["gate_pass"] = passed
        result["gate_violations"] = violations

        return passed, violations

    def run_matrix(self):
        """Execute the complete V6 L32 matrix experiment."""
        print("🚀 Starting V6 L32 Matrix Experiment")
        print(f"📊 Variants: {len(self.variants)}")
        print(f"🎲 Seeds: {self.seeds}")
        print(f"📁 Output directory: {self.base_dir}")

        variant_aggregated_results = []

        for i, variant in enumerate(self.variants, 1):
            print(f"\n{'=' * 80}")
            print(f"🔬 Running Variant {i}/{len(self.variants)}: {variant.id}")
            c_t, c_e, c_dollar = variant.cost_coefficients
            print(f"   A: {variant.A} (c_t={c_t}, c_e={c_e}, c_$={c_dollar})")
            print(f"   B: β={variant.B} (entropy shaping)")
            print(f"   C: η={variant.C} (risk aversion)")
            print(f"   D: {variant.D} (depth={variant.planner_depth})")
            tau_z, probe_cap = variant.probe_guard_params
            print(f"   E: {variant.E} (τ_z={tau_z}, cap={probe_cap})")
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

                    print(f"   Utility: {result.get('cost_utility', 0.0):.4f}")
                    print(f"   Success: {result.get('overall_success', 0.0):.3f}")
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

            # Check gates
            passed, violations = self._check_gates(aggregated_result)

            print(f"\n📈 {variant.id} Aggregated Results:")
            print(
                f"   Mean Utility: {aggregated_result.get('mean_utility', 0.0):.4f} ± {aggregated_result.get('std_utility', 0.0):.4f}"
            )
            print(f"   Mean Success: {aggregated_result.get('mean_success', 0.0):.3f}")
            print(f"   Gates Passed: {passed}")
            if violations:
                print(f"   Violations: {violations}")

            variant_aggregated_results.append(aggregated_result)

        # Generate summary
        print(f"\n{'=' * 80}")
        print("📊 GENERATING V6 MATRIX SUMMARY")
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
        """Generate V6 matrix experiment summary."""
        passing_results = [r for r in results if r.get("gate_pass", False)]
        failed_results = [r for r in results if r.get("failed", False)]

        summary = {
            "experiment": "LRM_V6_L32_Matrix",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_variants": len(results),
            "passing_variants": len(passing_results),
            "failed_variants": len(failed_results),
            "seeds_per_variant": len(self.seeds),
            # Extract top performers for next phase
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
            # Analysis for next phase
            "promotion_ready": len(passing_results) >= 3,
            "needs_local_refinement": len(passing_results) < 3,
        }

        return summary

    def _print_final_summary(self, summary: Dict[str, Any]):
        """Print human-readable summary of V6 matrix experiment."""
        print("\n🎯 V6 L32 MATRIX EXPERIMENT COMPLETE")
        print(f"{'=' * 80}")
        print(f"Total variants tested: {summary['total_variants']}")
        print(f"Variants passing gates: {summary['passing_variants']}")
        print(f"Failed variants: {summary['failed_variants']}")
        print(f"Seeds per variant: {summary['seeds_per_variant']}")

        if summary.get("promotion_ready", False):
            print("\n🚀 READY FOR PHASE 2: Online A/B/n testing")
            print("   Top 3 performers selected for canary deployment")
        else:
            print("\n🔄 LOCAL REFINEMENT NEEDED")
            print("   Insufficient variants passed gates - generate neighborhood L32")

        print("\n🏆 TOP PERFORMERS:")
        for i, result in enumerate(summary["top_performers"], 1):
            if result.get("failed", False):
                continue
            factors = result["factors"]
            print(
                f"   #{i}: {result['variant_id']} - Utility: {result.get('mean_utility', 0.0):.4f}"
            )
            print(
                f"       A={factors['A']}, B={factors['B']}, C={factors['C']}, D={factors['D']}, E={factors['E']}"
            )
            print(
                f"       Success: {result.get('mean_success', 0.0):.3f}, Latency p95: {result.get('mean_p95_latency', 0.0):.1f}ms"
            )

        print("\n📊 BEST METRICS:")
        print(f"   Highest utility: {summary['best_utility']:.4f}")
        print(f"   Highest success rate: {summary['best_success_rate']:.3f}")
        print(f"   Lowest p95 latency: {summary['min_latency_p95']:.1f}ms")


def main():
    parser = argparse.ArgumentParser(
        description="Run LRM V6 L32 orthogonal matrix experiment"
    )
    parser.add_argument("--matrix", required=True, help="Path to V6 matrix CSV file")
    parser.add_argument(
        "--base-eval", required=True, help="Base evaluation config template"
    )
    parser.add_argument(
        "--ckpt", required=True, help="Path to V5-prod fused checkpoint"
    )
    parser.add_argument(
        "--seeds", default="2025", help="Random seeds (comma-separated)"
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for all variants"
    )
    parser.add_argument(
        "--collect-latency", action="store_true", help="Enable p95 latency capture"
    )
    parser.add_argument(
        "--bootstrap", type=int, default=10000, help="Bootstrap iterations"
    )
    parser.add_argument(
        "--wilson", action="store_true", help="Enable Wilson confidence intervals"
    )

    args = parser.parse_args()

    runner = V6MatrixRunner(args)
    summary = runner.run_matrix()

    print(f"\n✅ V6 matrix experiment complete! Results saved to {args.outdir}")

    # Exit codes for automation
    if summary.get("promotion_ready", False):
        print("🚀 Ready for Phase 2 - Online A/B/n testing")
        exit(0)
    elif summary.get("needs_local_refinement", False):
        print("🔄 Generating local refinement matrix...")
        exit(2)  # Signal for local refinement
    else:
        print("❌ No viable variants found")
        exit(1)


if __name__ == "__main__":
    main()
