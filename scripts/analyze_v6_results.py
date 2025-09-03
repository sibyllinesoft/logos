#!/usr/bin/env python3
"""
V6 Results Analysis - Generate comprehensive analysis from existing matrix results
"""

import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
# Visualization imports removed for compatibility


def load_matrix_results(results_dir: Path) -> List[Dict[str, Any]]:
    """Load all variant results from the matrix experiment."""
    results = []

    # Load matrix variants
    with open("configs/v6_matrix_L32.csv", "r") as f:
        lines = [
            line for line in f if not line.strip().startswith("#") and line.strip()
        ]

    import csv
    import io

    csv_content = io.StringIO("".join(lines))
    reader = csv.DictReader(csv_content, skipinitialspace=True)

    for row in reader:
        variant_id = row["id"]

        # Load results for all seeds
        seed_results = []
        for seed in [2025, 2026, 2027]:
            variant_dir = results_dir / f"{variant_id}_seed_{seed}"
            result_file = variant_dir / f"{variant_id}_eval.json"

            if result_file.exists():
                with open(result_file, "r") as f:
                    result = json.load(f)
                    result["variant_id"] = variant_id
                    result["seed"] = seed
                    result["factors"] = {
                        "A": row["A"],
                        "B": float(row["B"]),
                        "C": float(row["C"]),
                        "D": row["D"],
                        "E": row["E"],
                    }
                    seed_results.append(result)

        if seed_results:
            # Aggregate across seeds
            utilities = [r["cost_utility"] for r in seed_results]
            success_rates = [r["overall_success"] for r in seed_results]
            p95_latencies = [r["p95_latency_ms"] for r in seed_results]
            p99_latencies = [r["p99_latency_ms"] for r in seed_results]

            aggregated = {
                "variant_id": variant_id,
                "factors": seed_results[0]["factors"],
                "mean_utility": np.mean(utilities),
                "std_utility": np.std(utilities),
                "mean_success": np.mean(success_rates),
                "mean_p95_latency": np.mean(p95_latencies),
                "max_p95_latency": np.max(p95_latencies),
                "mean_p99_latency": np.mean(p99_latencies),
                "max_p99_latency": np.max(p99_latencies),
                "budget_violations": seed_results[0]["budget_violations"],
                "dominance_violations": seed_results[0]["dominance_violations"],
                "ece": seed_results[0]["ece"],
                "brier_score": seed_results[0]["brier_score"],
                "seed_results": seed_results,
            }
            results.append(aggregated)

    return results


def check_gates(
    result: Dict[str, Any], base_config: Dict[str, Any]
) -> tuple[bool, List[str]]:
    """Check if variant passes all gates."""
    violations = []
    gates = base_config["gates"]
    baseline = base_config["v5_baseline"]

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

    # Calibration gates
    if result["ece"] > gates["ece_max"]:
        violations.append(f"ECE {result['ece']:.3f} > {gates['ece_max']}")

    if result["brier_score"] > gates["brier_max"]:
        violations.append(
            f"Brier score {result['brier_score']:.3f} > {gates['brier_max']}"
        )

    return len(violations) == 0, violations


def generate_comprehensive_analysis(
    results: List[Dict[str, Any]], base_config: Dict[str, Any]
):
    """Generate comprehensive analysis report."""

    print("🎯 V6 COMPREHENSIVE RESULTS ANALYSIS")
    print("=" * 80)

    # Gate analysis
    passing_results = []
    failing_results = []

    for result in results:
        passed, violations = check_gates(result, base_config)
        if passed:
            passing_results.append(result)
        else:
            result["violations"] = violations
            failing_results.append(result)

    print("\n📊 GATE ANALYSIS:")
    print(f"   Total variants: {len(results)}")
    print(f"   Passing gates: {len(passing_results)}")
    print(f"   Failing gates: {len(failing_results)}")

    if passing_results:
        print("\n🏆 TOP PERFORMERS (Passing Gates):")
        # Sort by utility
        top_performers = sorted(
            passing_results, key=lambda x: x["mean_utility"], reverse=True
        )[:5]

        for i, result in enumerate(top_performers, 1):
            factors = result["factors"]
            print(
                f"   {i}. {result['variant_id']}: Utility {result['mean_utility']:.4f}"
            )
            print(
                f"      A:{factors['A']}, β:{factors['B']}, η:{factors['C']}, D:{factors['D']}, E:{factors['E']}"
            )
            print(
                f"      Success: {result['mean_success']:.3f}, P95: {result['mean_p95_latency']:.1f}ms"
            )

    # Factor analysis
    print("\n🔬 FACTOR ANALYSIS:")
    df = pd.DataFrame(
        [
            {
                "variant_id": r["variant_id"],
                "cost_prior": r["factors"]["A"],
                "entropy_beta": r["factors"]["B"],
                "risk_eta": r["factors"]["C"],
                "depth": r["factors"]["D"],
                "probe_guard": r["factors"]["E"],
                "utility": r["mean_utility"],
                "success": r["mean_success"],
                "p95_latency": r["mean_p95_latency"],
                "passed_gates": r in passing_results,
            }
            for r in results
        ]
    )

    # Cost prior analysis
    cost_prior_analysis = (
        df.groupby("cost_prior")
        .agg(
            {
                "utility": ["mean", "std"],
                "success": "mean",
                "p95_latency": "mean",
                "passed_gates": "sum",
            }
        )
        .round(3)
    )

    print("\n   📈 Cost Prior Performance:")
    for prior in ["time-heavy", "dollar-heavy", "balanced", "edge-energy"]:
        if prior in cost_prior_analysis.index:
            row = cost_prior_analysis.loc[prior]
            print(
                f"      {prior:12}: Utility {row[('utility', 'mean')]:.3f}±{row[('utility', 'std')]:.3f}, "
                + f"Success {row[('success', 'mean')]:.3f}, "
                + f"P95 {row[('p95_latency', 'mean')]:.1f}ms, "
                + f"Passing {int(row[('passed_gates', 'sum')])}"
            )

    # Entropy shaping analysis
    print("\n   🌊 Entropy Shaping (β) Analysis:")
    beta_analysis = (
        df.groupby("entropy_beta")
        .agg({"utility": "mean", "success": "mean", "passed_gates": "sum"})
        .round(3)
    )

    for beta in [0.0, 0.25, 0.5, 1.0]:
        if beta in beta_analysis.index:
            row = beta_analysis.loc[beta]
            print(
                f"      β={beta:4}: Utility {row['utility']:.3f}, "
                + f"Success {row['success']:.3f}, "
                + f"Passing {int(row['passed_gates'])}"
            )

    # Risk aversion analysis
    print("\n   ⚖️  Risk Aversion (η) Analysis:")
    eta_analysis = (
        df.groupby("risk_eta")
        .agg({"utility": "mean", "success": "mean", "passed_gates": "sum"})
        .round(3)
    )

    for eta in [0.0, 0.25]:
        if eta in eta_analysis.index:
            row = eta_analysis.loc[eta]
            print(
                f"      η={eta:4}: Utility {row['utility']:.3f}, "
                + f"Success {row['success']:.3f}, "
                + f"Passing {int(row['passed_gates'])}"
            )

    # Depth analysis
    print("\n   🏗️  Planning Depth Analysis:")
    depth_analysis = (
        df.groupby("depth")
        .agg({"utility": "mean", "p95_latency": "mean", "passed_gates": "sum"})
        .round(3)
    )

    for depth in ["myopic", "depth-2"]:
        if depth in depth_analysis.index:
            row = depth_analysis.loc[depth]
            print(
                f"      {depth:8}: Utility {row['utility']:.3f}, "
                + f"P95 {row['p95_latency']:.1f}ms, "
                + f"Passing {int(row['passed_gates'])}"
            )

    # Generate summary statistics
    print("\n📊 SUMMARY STATISTICS:")
    print(f"   Best utility: {df['utility'].max():.4f}")
    print(f"   Best success rate: {df['success'].max():.3f}")
    print(f"   Lowest P95 latency: {df['p95_latency'].min():.1f}ms")
    print(f"   Mean utility: {df['utility'].mean():.4f} ± {df['utility'].std():.4f}")
    print(f"   Mean success: {df['success'].mean():.3f} ± {df['success'].std():.3f}")

    return {
        "total_variants": len(results),
        "passing_variants": len(passing_results),
        "top_performers": top_performers[:3] if passing_results else [],
        "factor_analysis": {
            "cost_prior": cost_prior_analysis.to_dict(),
            "entropy_beta": beta_analysis.to_dict(),
            "risk_eta": eta_analysis.to_dict(),
            "depth": depth_analysis.to_dict(),
        },
        "summary_stats": {
            "best_utility": float(df["utility"].max()),
            "best_success": float(df["success"].max()),
            "lowest_p95_latency": float(df["p95_latency"].min()),
            "mean_utility": float(df["utility"].mean()),
            "std_utility": float(df["utility"].std()),
        },
    }


def main():
    results_dir = Path("artifacts/v6_L32")

    # Load base configuration
    with open("configs/v6_base_eval.yaml", "r") as f:
        base_config = yaml.safe_load(f)

    # Load matrix results
    print("📁 Loading V6 matrix results...")
    results = load_matrix_results(results_dir)

    if not results:
        print("❌ No results found!")
        return

    # Generate analysis
    analysis = generate_comprehensive_analysis(results, base_config)

    # Save analysis results
    output_file = results_dir / "comprehensive_analysis.json"
    with open(output_file, "w") as f:
        json.dump(analysis, f, indent=2)

    print(f"\n✅ Analysis complete! Full results saved to {output_file}")


if __name__ == "__main__":
    main()
