#!/usr/bin/env python3
"""
V6 Ranking and Candidate Selection

Performs Pareto analysis on V6 matrix results to select top 3 candidates for online testing.
Ranking criteria: maximize utility, minimize costs, minimize p95 latency.
"""

import argparse
import json
import numpy as np
from typing import Dict, List, Any
from pathlib import Path


class V6RankingAnalyzer:
    """Analyzes V6 matrix results and selects top candidates."""

    def __init__(self, summary_file: str):
        self.summary_file = Path(summary_file)
        with open(summary_file, "r") as f:
            self.data = json.load(f)

        # Load detailed results
        results_file = self.summary_file.parent / "all_results.json"
        with open(results_file, "r") as f:
            self.all_results = json.load(f)

    def _compute_pareto_ranking(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Compute Pareto ranking based on utility↑, cost↓, latency↓."""
        # Filter to passing variants only
        valid_results = [r for r in results if r.get("gate_pass", False)]

        if not valid_results:
            print("⚠️  No variants passed gates - cannot compute Pareto ranking")
            return []

        print(f"📊 Computing Pareto analysis on {len(valid_results)} passing variants")

        # Extract objectives (higher is better after normalization)
        objectives = []
        variant_info = []

        for r in valid_results:
            # Utility (higher is better)
            utility = r.get("mean_utility", 0.0)

            # Cost efficiency (lower total cost is better, so we negate)
            factors = r["factors"]
            time_weight = {
                "time-heavy": 1.0,
                "dollar-heavy": 0.3,
                "balanced": 1.0,
                "edge-energy": 0.5,
            }[factors["A"]]
            energy_weight = {
                "time-heavy": 0.2,
                "dollar-heavy": 0.3,
                "balanced": 1.0,
                "edge-energy": 1.5,
            }[factors["A"]]
            dollar_weight = {
                "time-heavy": 0.2,
                "dollar-heavy": 1.0,
                "balanced": 1.0,
                "edge-energy": 0.1,
            }[factors["A"]]

            # Approximate total cost (lower is better, so negate for maximization)
            estimated_cost = (
                time_weight + energy_weight + dollar_weight
            )  # Simplified proxy
            cost_efficiency = -estimated_cost

            # Latency efficiency (lower p95 latency is better, so negate)
            latency_efficiency = -r.get("mean_p95_latency", 1000.0)

            objectives.append([utility, cost_efficiency, latency_efficiency])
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

        # Add Pareto information to results
        pareto_results = []
        for i, result in enumerate(variant_info):
            result_copy = result.copy()
            result_copy["pareto_optimal"] = bool(pareto_mask[i])
            result_copy["pareto_score"] = float(np.mean(objectives_norm[i]))
            result_copy["objective_utility"] = float(objectives[i][0])
            result_copy["objective_cost_efficiency"] = float(objectives[i][1])
            result_copy["objective_latency_efficiency"] = float(objectives[i][2])
            pareto_results.append(result_copy)

        # Sort by Pareto optimality first, then by combined score
        pareto_results.sort(key=lambda x: (-x["pareto_optimal"], -x["pareto_score"]))

        return pareto_results

    def _select_diverse_candidates(
        self, pareto_results: List[Dict[str, Any]], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Select top K diverse candidates with different factor combinations."""
        if not pareto_results:
            return []

        selected = []
        used_factor_combos = set()

        # Prioritize Pareto optimal variants first
        pareto_optimal = [r for r in pareto_results if r.get("pareto_optimal", False)]
        remaining = [r for r in pareto_results if not r.get("pareto_optimal", False)]

        candidates = pareto_optimal + remaining

        for result in candidates:
            if len(selected) >= top_k:
                break

            factors = result["factors"]

            # Create a signature for factor diversity
            factor_sig = (
                factors["A"],
                factors["D"],
                factors["E"],
            )  # Focus on architectural choices

            if factor_sig not in used_factor_combos:
                selected.append(result)
                used_factor_combos.add(factor_sig)
                print(
                    f"✅ Selected {result['variant_id']}: {factor_sig}, Utility: {result['mean_utility']:.4f}"
                )

        # If we need more candidates and have exhausted diversity, take best remaining
        while len(selected) < top_k and len(selected) < len(candidates):
            for result in candidates:
                if result not in selected:
                    selected.append(result)
                    print(
                        f"✅ Selected {result['variant_id']} (best remaining): Utility: {result['mean_utility']:.4f}"
                    )
                    break

        return selected

    def _generate_candidate_configs(
        self, candidates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate scheduler configurations for selected candidates."""
        candidate_configs = {}

        for i, candidate in enumerate(candidates):
            candidate_id = f"V6-{chr(65 + i)}"  # V6-A, V6-B, V6-C
            factors = candidate["factors"]

            # Convert factors to scheduler configuration
            config = {
                "variant_id": candidate["variant_id"],
                "candidate_name": candidate_id,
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
                    "entropy_coefficient": factors["B"],
                    "risk_aversion": factors["C"],
                },
                "policy": {
                    "lookahead": {
                        "depth": 1 if factors["D"] == "myopic" else 2,
                        "branch_cap": 8 if factors["D"] == "depth-2" else 16,
                    },
                    "epistemics": {
                        "entropy_lock_tau": 0.08 if factors["E"] == "strict" else 0.15,
                        "max_probes_per_floor": 2 if factors["E"] == "strict" else 3,
                    },
                },
                "expected_metrics": {
                    "mean_utility": candidate["mean_utility"],
                    "mean_success": candidate["mean_success"],
                    "mean_p95_latency": candidate["mean_p95_latency"],
                },
            }

            candidate_configs[candidate_id] = config

        return candidate_configs

    def analyze_and_rank(self, top_k: int = 3) -> Dict[str, Any]:
        """Perform complete ranking analysis and candidate selection."""
        print("🔍 V6 Ranking Analysis")
        print(f"{'=' * 60}")

        # Compute Pareto ranking
        pareto_results = self._compute_pareto_ranking(self.all_results)

        if not pareto_results:
            return {
                "status": "no_candidates",
                "message": "No variants passed gates",
                "candidates": {},
                "pareto_analysis": {},
            }

        # Select diverse top candidates
        print(f"\n🎯 Selecting Top {top_k} Diverse Candidates")
        print(f"{'=' * 60}")

        selected_candidates = self._select_diverse_candidates(pareto_results, top_k)

        if len(selected_candidates) < top_k:
            print(
                f"⚠️  Only {len(selected_candidates)} candidates available (requested {top_k})"
            )

        # Generate configurations
        candidate_configs = self._generate_candidate_configs(selected_candidates)

        # Analysis summary
        pareto_optimal_count = len(
            [r for r in pareto_results if r.get("pareto_optimal", False)]
        )

        analysis_result = {
            "status": "success",
            "timestamp": self.data.get("timestamp", ""),
            "total_evaluated": len(self.all_results),
            "passed_gates": len(
                [r for r in self.all_results if r.get("gate_pass", False)]
            ),
            "pareto_analysis": {
                "pareto_optimal_count": pareto_optimal_count,
                "analyzed_variants": len(pareto_results),
                "best_utility": max([r["mean_utility"] for r in pareto_results]),
                "utility_range": [
                    min([r["mean_utility"] for r in pareto_results]),
                    max([r["mean_utility"] for r in pareto_results]),
                ],
                "latency_range": [
                    min([r["mean_p95_latency"] for r in pareto_results]),
                    max([r["mean_p95_latency"] for r in pareto_results]),
                ],
            },
            "selected_candidates": len(selected_candidates),
            "candidates": candidate_configs,
            "ready_for_online_phase": len(selected_candidates) >= 3,
        }

        return analysis_result

    def print_analysis_summary(self, analysis: Dict[str, Any]):
        """Print human-readable analysis summary."""
        print("\n🎯 V6 RANKING ANALYSIS COMPLETE")
        print(f"{'=' * 60}")
        print(f"Status: {analysis['status']}")
        print(f"Total variants evaluated: {analysis.get('total_evaluated', 0)}")
        print(f"Variants passed gates: {analysis.get('passed_gates', 0)}")

        if analysis["status"] == "success":
            pareto = analysis["pareto_analysis"]
            print("\n📊 PARETO ANALYSIS:")
            print(f"   Pareto optimal variants: {pareto['pareto_optimal_count']}")
            print(f"   Best utility: {pareto['best_utility']:.4f}")
            print(
                f"   Utility range: [{pareto['utility_range'][0]:.4f}, {pareto['utility_range'][1]:.4f}]"
            )
            print(
                f"   Latency range: [{pareto['latency_range'][0]:.1f}ms, {pareto['latency_range'][1]:.1f}ms]"
            )

            print("\n🏆 SELECTED CANDIDATES FOR ONLINE PHASE:")
            for candidate_id, config in analysis["candidates"].items():
                expected = config["expected_metrics"]
                print(f"   {candidate_id}: {config['variant_id']}")
                print(f"      Utility: {expected['mean_utility']:.4f}")
                print(f"      Success: {expected['mean_success']:.3f}")
                print(f"      Latency: {expected['mean_p95_latency']:.1f}ms")

                cost_util = config["cost_utility"]
                policy = config["policy"]
                print(
                    f"      Cost prior: (t={cost_util['time_weight']}, e={cost_util['energy_weight']}, $={cost_util['dollar_weight']})"
                )
                print(
                    f"      β={cost_util['entropy_coefficient']}, η={cost_util['risk_aversion']}"
                )
                print(
                    f"      Depth={policy['lookahead']['depth']}, τ_z={policy['epistemics']['entropy_lock_tau']}"
                )

            if analysis.get("ready_for_online_phase", False):
                print("\n🚀 READY FOR PHASE 2: Online A/B/n Canary Testing")
            else:
                print("\n⚠️  INSUFFICIENT CANDIDATES: Consider local refinement")


def main():
    parser = argparse.ArgumentParser(
        description="Rank V6 matrix results and select candidates"
    )
    parser.add_argument(
        "--summary", required=True, help="Path to matrix summary.json file"
    )
    parser.add_argument(
        "--top", type=int, default=3, help="Number of top candidates to select"
    )
    parser.add_argument(
        "--out", required=True, help="Output file for candidate configurations"
    )

    args = parser.parse_args()

    analyzer = V6RankingAnalyzer(args.summary)
    analysis = analyzer.analyze_and_rank(args.top)

    # Save analysis results
    with open(args.out, "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Print summary
    analyzer.print_analysis_summary(analysis)

    print(f"\n✅ Candidate selection complete! Results saved to {args.out}")

    # Exit codes for automation
    if analysis.get("ready_for_online_phase", False):
        exit(0)  # Ready for online phase
    elif analysis["status"] == "no_candidates":
        exit(1)  # No viable candidates
    else:
        exit(2)  # Insufficient candidates - need local refinement


if __name__ == "__main__":
    main()
