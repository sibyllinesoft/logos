#!/usr/bin/env python3
"""
V7 Ranking and Candidate Selection

Performs Pareto analysis on V7 matrix results with focus on:
- Utility improvement over V6 baseline
- Epistemic chain efficiency
- Over-probing guard compliance
- Latency vs depth-2 benefits tradeoff

Selects top 3 diverse candidates for V7 online A/B/n testing.
"""

import argparse
import json
import numpy as np
from typing import Dict, List, Any
from pathlib import Path
import time


class V7RankingAnalyzer:
    """Analyzes V7 matrix results and selects top candidates with V7-specific criteria."""

    def __init__(self, summary_file: str):
        self.summary_file = Path(summary_file)
        with open(summary_file, "r") as f:
            self.data = json.load(f)

        # Load detailed results
        results_file = self.summary_file.parent / "all_results.json"
        with open(results_file, "r") as f:
            self.all_results = json.load(f)

        # V7-specific thresholds
        self.v6_baseline = self.data.get("v6_baseline_utility", 2.145)

    def _compute_v7_pareto_ranking(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Compute V7-specific Pareto ranking."""
        # Filter to passing variants only
        valid_results = [r for r in results if r.get("gate_pass", False)]

        if not valid_results:
            print("⚠️  No variants passed V7 gates - cannot compute Pareto ranking")
            return []

        print(
            f"📊 Computing V7 Pareto analysis on {len(valid_results)} passing variants"
        )

        # V7-specific objectives (higher is better after normalization)
        objectives = []
        variant_info = []

        for r in valid_results:
            factors = r["factors"]

            # Objective 1: Utility improvement over V6 (primary)
            utility_improvement = (
                r.get("mean_utility", 0.0) - self.v6_baseline
            ) / self.v6_baseline

            # Objective 2: Chain efficiency (V7-specific)
            chain_efficiency = r.get("mean_chain_efficiency", 0.0)

            # Objective 3: Latency efficiency (lower p95 is better, so negate)
            # Give depth-2 variants credit if they have significant utility gains
            latency = r.get("mean_p95_latency", 1000.0)
            if factors["B"] == "depth-2" and utility_improvement >= 0.05:
                # Allow up to 325ms for depth-2 with >5% improvement
                latency_efficiency = -(min(latency, 325.0))
            else:
                latency_efficiency = -(min(latency, 300.0))

            # Objective 4: Over-probing control (lower is better, so negate)
            over_probing_control = -r.get("mean_post_unlock_rate", 1.0)

            objectives.append(
                [
                    utility_improvement,
                    chain_efficiency,
                    latency_efficiency,
                    over_probing_control,
                ]
            )
            variant_info.append(r)

        objectives = np.array(objectives)

        # Normalize objectives to [0, 1] for fair comparison
        obj_min = objectives.min(axis=0)
        obj_max = objectives.max(axis=0)
        obj_range = obj_max - obj_min
        obj_range[obj_range == 0] = 1  # Avoid division by zero

        objectives_norm = (objectives - obj_min) / obj_range

        # Compute Pareto dominance
        pareto_mask = np.ones(len(objectives), dtype=bool)
        for i, obj_i in enumerate(objectives_norm):
            for j, obj_j in enumerate(objectives_norm):
                if i != j:
                    # j dominates i if j >= i in all dimensions and j > i in at least one
                    if np.all(obj_j >= obj_i) and np.any(obj_j > obj_i):
                        pareto_mask[i] = False
                        break

        # Add V7-specific scoring to results
        pareto_results = []
        for i, result in enumerate(variant_info):
            result_copy = result.copy()
            result_copy["pareto_optimal"] = bool(pareto_mask[i])

            # V7-specific composite score (weighted)
            utility_weight = 0.4
            chain_weight = 0.3
            latency_weight = 0.2
            control_weight = 0.1

            composite_score = (
                utility_weight * objectives_norm[i][0]
                + chain_weight * objectives_norm[i][1]
                + latency_weight * objectives_norm[i][2]
                + control_weight * objectives_norm[i][3]
            )

            result_copy["v7_composite_score"] = float(composite_score)
            result_copy["utility_improvement_pct"] = float(objectives[i][0] * 100)
            result_copy["chain_efficiency_score"] = float(objectives[i][1])
            result_copy["latency_efficiency_score"] = float(objectives[i][2])
            result_copy["over_probing_control_score"] = float(
                -objectives[i][3]
            )  # Flip back to positive

            pareto_results.append(result_copy)

        # Sort by Pareto optimality first, then by composite score
        pareto_results.sort(
            key=lambda x: (-x["pareto_optimal"], -x["v7_composite_score"])
        )

        return pareto_results

    def _select_v7_diverse_candidates(
        self, pareto_results: List[Dict[str, Any]], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Select top K diverse V7 candidates emphasizing architectural diversity."""
        if not pareto_results:
            return []

        selected = []
        used_factor_combos = set()

        # Prioritize Pareto optimal variants first
        pareto_optimal = [r for r in pareto_results if r.get("pareto_optimal", False)]
        remaining = [r for r in pareto_results if not r.get("pareto_optimal", False)]

        candidates = pareto_optimal + remaining

        # First pass: Select diverse architectural choices (B, C combinations)
        for result in candidates:
            if len(selected) >= top_k:
                break

            factors = result["factors"]

            # V7 architectural diversity: Depth × Chain Policy
            arch_sig = (factors["B"], factors["C"])  # (myopic/depth-2, none/macro)

            if arch_sig not in used_factor_combos:
                selected.append(result)
                used_factor_combos.add(arch_sig)
                print(
                    f"✅ Selected {result['variant_id']}: {arch_sig}, Utility: +{result['utility_improvement_pct']:.1f}%"
                )

        # Second pass: Fill remaining slots with best performers regardless of diversity
        while len(selected) < top_k and len(selected) < len(candidates):
            for result in candidates:
                if result not in selected:
                    selected.append(result)
                    factors = result["factors"]
                    print(
                        f"✅ Selected {result['variant_id']} (best remaining): ({factors['B']}, {factors['C']}), Utility: +{result['utility_improvement_pct']:.1f}%"
                    )
                    break

        return selected

    def _generate_v7_candidate_configs(
        self, candidates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate V7 scheduler configurations for selected candidates."""
        candidate_configs = {}

        for i, candidate in enumerate(candidates):
            candidate_id = f"V7-{chr(65 + i)}"  # V7-A, V7-B, V7-C
            factors = candidate["factors"]

            # V7-specific configuration
            config = {
                "variant_id": candidate["variant_id"],
                "candidate_name": candidate_id,
                "v7_features": {
                    "two_step_voi": factors["B"] == "depth-2",
                    "chain_scheduling": factors["C"] == "macro",
                    "state_dependent_timeouts": factors["D"] == "state-dependent",
                },
                "cost_utility": {
                    "time_weight": {
                        "time-heavy": 1.0,
                        "dollar-heavy": 0.3,
                        "balanced": 1.0,
                        "edge-energy": 0.5,
                    }[factors["A"]],
                    "energy_weight": {
                        "time-heavy": 0.2,
                        "dollar-heavy": 0.3,
                        "balanced": 1.0,
                        "edge-energy": 1.5,
                    }[factors["A"]],
                    "dollar_weight": {
                        "time-heavy": 0.2,
                        "dollar-heavy": 1.0,
                        "balanced": 1.0,
                        "edge-energy": 0.1,
                    }[factors["A"]],
                },
                "policy": {
                    "lookahead": {
                        "depth": 1 if factors["B"] == "myopic" else 2,
                        "branch_cap": 16 if factors["B"] == "myopic" else 8,
                    },
                    "epistemics": {
                        "scheduler": f"v7_{'depth2_' if factors['B'] == 'depth-2' else ''}non_myopic",
                        "k_per_state": factors["E"],
                        "chain_policy": factors["C"],
                        "timeout_law": factors["D"],
                    },
                    "robust_bayes": {"strength": factors["F"]},
                },
                "expected_metrics": {
                    "utility_improvement_pct": candidate["utility_improvement_pct"],
                    "mean_utility": candidate["mean_utility"],
                    "mean_success": candidate["mean_success"],
                    "mean_p95_latency": candidate["mean_p95_latency"],
                    "chain_efficiency": candidate["chain_efficiency_score"],
                    "chain_usage_rate": candidate.get("mean_chain_usage_rate", 0.0),
                },
            }

            candidate_configs[candidate_id] = config

        return candidate_configs

    def analyze_and_rank(self, top_k: int = 3) -> Dict[str, Any]:
        """Perform complete V7 ranking analysis and candidate selection."""
        print("🔍 V7 Ranking Analysis")
        print(f"{'=' * 60}")
        print(f"V6 Baseline Utility: {self.v6_baseline:.3f}")

        # Compute V7-specific Pareto ranking
        pareto_results = self._compute_v7_pareto_ranking(self.all_results)

        if not pareto_results:
            return {
                "status": "no_candidates",
                "message": "No variants passed V7 gates",
                "candidates": {},
                "v7_analysis": {},
            }

        # Select diverse top candidates
        print(f"\n🎯 Selecting Top {top_k} Diverse V7 Candidates")
        print(f"{'=' * 60}")

        selected_candidates = self._select_v7_diverse_candidates(pareto_results, top_k)

        if len(selected_candidates) < top_k:
            print(
                f"⚠️  Only {len(selected_candidates)} candidates available (requested {top_k})"
            )

        # Generate V7 configurations
        candidate_configs = self._generate_v7_candidate_configs(selected_candidates)

        # V7-specific analysis
        pareto_optimal_count = len(
            [r for r in pareto_results if r.get("pareto_optimal", False)]
        )
        chain_variants = len(
            [r for r in pareto_results if r["factors"]["C"] == "macro"]
        )
        depth2_variants = len(
            [r for r in pareto_results if r["factors"]["B"] == "depth-2"]
        )

        analysis_result = {
            "status": "success",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_evaluated": len(self.all_results),
            "passed_v7_gates": len(
                [r for r in self.all_results if r.get("gate_pass", False)]
            ),
            "v7_analysis": {
                "pareto_optimal_count": pareto_optimal_count,
                "chain_enabled_variants": chain_variants,
                "depth2_variants": depth2_variants,
                "best_utility_improvement": max(
                    [r["utility_improvement_pct"] for r in pareto_results]
                ),
                "best_chain_efficiency": max(
                    [r["chain_efficiency_score"] for r in pareto_results]
                ),
                "utility_improvement_range": [
                    min([r["utility_improvement_pct"] for r in pareto_results]),
                    max([r["utility_improvement_pct"] for r in pareto_results]),
                ],
                "latency_range": [
                    min([r["mean_p95_latency"] for r in pareto_results]),
                    max([r["mean_p95_latency"] for r in pareto_results]),
                ],
            },
            "selected_candidates": len(selected_candidates),
            "candidates": candidate_configs,
            "ready_for_v7_online_phase": len(selected_candidates) >= 3,
        }

        return analysis_result

    def print_analysis_summary(self, analysis: Dict[str, Any]):
        """Print human-readable V7 analysis summary."""
        print("\n🎯 V7 RANKING ANALYSIS COMPLETE")
        print(f"{'=' * 60}")
        print(f"Status: {analysis['status']}")
        print(f"Total variants evaluated: {analysis.get('total_evaluated', 0)}")
        print(f"Variants passed V7 gates: {analysis.get('passed_v7_gates', 0)}")

        if analysis["status"] == "success":
            v7_analysis = analysis["v7_analysis"]
            print("\n📊 V7-SPECIFIC ANALYSIS:")
            print(f"   Pareto optimal variants: {v7_analysis['pareto_optimal_count']}")
            print(f"   Chain-enabled variants: {v7_analysis['chain_enabled_variants']}")
            print(f"   Depth-2 variants: {v7_analysis['depth2_variants']}")
            print(
                f"   Best utility improvement: +{v7_analysis['best_utility_improvement']:.1f}% over V6"
            )
            print(
                f"   Best chain efficiency: {v7_analysis['best_chain_efficiency']:.4f}"
            )
            print(
                f"   Utility range: +{v7_analysis['utility_improvement_range'][0]:.1f}% to +{v7_analysis['utility_improvement_range'][1]:.1f}%"
            )
            print(
                f"   Latency range: [{v7_analysis['latency_range'][0]:.1f}ms, {v7_analysis['latency_range'][1]:.1f}ms]"
            )

            print("\n🏆 SELECTED V7 CANDIDATES FOR ONLINE PHASE:")
            for candidate_id, config in analysis["candidates"].items():
                expected = config["expected_metrics"]
                v7_features = config["v7_features"]
                policy = config["policy"]

                print(f"   {candidate_id}: {config['variant_id']}")
                print(
                    f"      Utility Improvement: +{expected['utility_improvement_pct']:.1f}% over V6"
                )
                print(
                    f"      Success: {expected['mean_success']:.3f}, Latency: {expected['mean_p95_latency']:.1f}ms"
                )
                print(
                    f"      Chain Usage: {expected['chain_usage_rate']:.3f}, Efficiency: {expected['chain_efficiency']:.4f}"
                )

                features = []
                if v7_features["two_step_voi"]:
                    features.append("2-step VOI")
                if v7_features["chain_scheduling"]:
                    features.append("macro chains")
                if v7_features["state_dependent_timeouts"]:
                    features.append("dynamic timeouts")

                print(
                    f"      V7 Features: {', '.join(features) if features else 'baseline'}"
                )
                print(
                    f"      Config: depth={policy['lookahead']['depth']}, k={policy['epistemics']['k_per_state']}"
                )

            if analysis.get("ready_for_v7_online_phase", False):
                print("\n🚀 READY FOR V7 ONLINE A/B/n CANARY TESTING")
            else:
                print("\n⚠️  INSUFFICIENT CANDIDATES: Consider V7 local refinement")


def main():
    parser = argparse.ArgumentParser(
        description="Rank V7 matrix results and select candidates"
    )
    parser.add_argument(
        "--summary", required=True, help="Path to V7 matrix summary.json file"
    )
    parser.add_argument(
        "--top", type=int, default=3, help="Number of top candidates to select"
    )
    parser.add_argument(
        "--out", required=True, help="Output file for V7 candidate configurations"
    )

    args = parser.parse_args()

    analyzer = V7RankingAnalyzer(args.summary)
    analysis = analyzer.analyze_and_rank(args.top)

    # Save analysis results
    with open(args.out, "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Print summary
    analyzer.print_analysis_summary(analysis)

    print(f"\n✅ V7 candidate selection complete! Results saved to {args.out}")

    # Exit codes for automation
    if analysis.get("ready_for_v7_online_phase", False):
        exit(0)  # Ready for V7 online phase
    elif analysis["status"] == "no_candidates":
        exit(1)  # No viable candidates
    else:
        exit(2)  # Insufficient candidates - need local refinement


if __name__ == "__main__":
    main()
