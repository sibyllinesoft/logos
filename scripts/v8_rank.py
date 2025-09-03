#!/usr/bin/env python3
"""
V8 Ranking and Candidate Selection

Performs Pareto analysis on V8 matrix results with focus on:
- Campaign efficiency improvement over V7
- Memory system ROI and hit rates
- Options system effectiveness and abort rates
- Cross-campaign transfer learning success
- Hierarchical structure benefits

Selects top 3 diverse candidates for V8 online A/B/n testing.
"""

import argparse
import json
import numpy as np
from typing import Dict, List, Any
from pathlib import Path
import time


class V8RankingAnalyzer:
    """Analyzes V8 matrix results and selects top candidates with V8-specific criteria."""

    def __init__(self, summary_file: str):
        self.summary_file = Path(summary_file)
        with open(summary_file, "r") as f:
            self.data = json.load(f)

        # Load detailed results
        results_file = self.summary_file.parent / "all_results.json"
        with open(results_file, "r") as f:
            self.all_results = json.load(f)

        # V8-specific thresholds
        self.v7_baseline = self.data.get("v7_baseline_utility", 2.250)

    def _compute_v8_pareto_ranking(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Compute V8-specific Pareto ranking."""
        # Filter to passing variants only
        valid_results = [r for r in results if r.get("gate_pass", False)]

        if not valid_results:
            print("⚠️  No variants passed V8 gates - cannot compute Pareto ranking")
            return []

        print(
            f"📊 Computing V8 Pareto analysis on {len(valid_results)} passing variants"
        )

        # V8-specific objectives (higher is better after normalization)
        objectives = []
        variant_info = []

        for r in valid_results:
            factors = r["factors"]

            # Objective 1: Campaign efficiency improvement over V7 (primary)
            campaign_efficiency = r.get("mean_campaign_efficiency", 0.0)

            # Objective 2: Memory system effectiveness
            memory_enabled = factors["A"] > 0
            if memory_enabled:
                memory_hit_rate = r.get("mean_memory_hit_rate", 0.0)
                memory_roi_rate = r.get("mean_memory_roi_rate", 0.0)
                memory_effectiveness = (memory_hit_rate + memory_roi_rate) / 2
            else:
                memory_effectiveness = 0.0  # Baseline for no memory

            # Objective 3: Options system effectiveness
            options_enabled = factors["E"] != "none"
            if options_enabled:
                option_usage = r.get("mean_option_usage_rate", 0.0)
                option_abort_rate = r.get("mean_option_abort_rate", 1.0)
                option_effectiveness = option_usage * (
                    1 - option_abort_rate
                )  # Usage weighted by success
            else:
                option_effectiveness = 0.0  # Baseline for no options

            # Objective 4: Latency efficiency (lower is better, so negate)
            latency = r.get("mean_p95_latency", 1000.0)
            # V8 gets more lenient latency treatment due to complexity
            latency_efficiency = -(min(latency, 325.0))

            # Objective 5: Cross-campaign transfer success
            transfer_success = r.get(
                "mean_recurrent_boost", 0.0
            )  # Benefit on recurrent patterns

            objectives.append(
                [
                    campaign_efficiency,
                    memory_effectiveness,
                    option_effectiveness,
                    latency_efficiency,
                    transfer_success,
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

        # Add V8-specific scoring to results
        pareto_results = []
        for i, result in enumerate(variant_info):
            result_copy = result.copy()
            result_copy["pareto_optimal"] = bool(pareto_mask[i])

            # V8-specific composite score (weighted by importance)
            campaign_weight = 0.35  # Campaign efficiency is most important
            memory_weight = 0.25  # Memory system effectiveness
            options_weight = 0.25  # Options system effectiveness
            latency_weight = 0.1  # Latency (less critical for V8)
            transfer_weight = 0.05  # Transfer learning bonus

            composite_score = (
                campaign_weight * objectives_norm[i][0]
                + memory_weight * objectives_norm[i][1]
                + options_weight * objectives_norm[i][2]
                + latency_weight * objectives_norm[i][3]
                + transfer_weight * objectives_norm[i][4]
            )

            result_copy["v8_composite_score"] = float(composite_score)
            result_copy["campaign_efficiency_score"] = float(objectives[i][0])
            result_copy["memory_effectiveness_score"] = float(objectives[i][1])
            result_copy["option_effectiveness_score"] = float(objectives[i][2])
            result_copy["latency_efficiency_score"] = float(
                -objectives[i][3]
            )  # Flip back to positive
            result_copy["transfer_success_score"] = float(objectives[i][4])

            pareto_results.append(result_copy)

        # Sort by Pareto optimality first, then by composite score
        pareto_results.sort(
            key=lambda x: (-x["pareto_optimal"], -x["v8_composite_score"])
        )

        return pareto_results

    def _select_v8_diverse_candidates(
        self, pareto_results: List[Dict[str, Any]], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Select top K diverse V8 candidates emphasizing system feature diversity."""
        if not pareto_results:
            return []

        selected = []
        used_feature_combos = set()

        # Prioritize Pareto optimal variants first
        pareto_optimal = [r for r in pareto_results if r.get("pareto_optimal", False)]
        remaining = [r for r in pareto_results if not r.get("pareto_optimal", False)]

        candidates = pareto_optimal + remaining

        # First pass: Select diverse V8 feature combinations (Memory × Options)
        for result in candidates:
            if len(selected) >= top_k:
                break

            factors = result["factors"]

            # V8 feature diversity: Memory system × Options system
            memory_tier = (
                "none"
                if factors["A"] == 0
                else ("small" if factors["A"] <= 16 else "large")
            )
            options_tier = factors["E"]  # none, distilled, distilled+RL

            feature_sig = (memory_tier, options_tier)

            if feature_sig not in used_feature_combos:
                selected.append(result)
                used_feature_combos.add(feature_sig)
                efficiency_pct = result["campaign_efficiency_score"] * 100
                print(
                    f"✅ Selected {result['variant_id']}: ({memory_tier} memory, {options_tier} options), Efficiency: +{efficiency_pct:.1f}%"
                )

        # Second pass: Fill remaining slots with best performers regardless of diversity
        while len(selected) < top_k and len(selected) < len(candidates):
            for result in candidates:
                if result not in selected:
                    selected.append(result)
                    factors = result["factors"]
                    memory_tier = (
                        "none"
                        if factors["A"] == 0
                        else ("small" if factors["A"] <= 16 else "large")
                    )
                    options_tier = factors["E"]
                    efficiency_pct = result["campaign_efficiency_score"] * 100
                    print(
                        f"✅ Selected {result['variant_id']} (best remaining): ({memory_tier}, {options_tier}), Efficiency: +{efficiency_pct:.1f}%"
                    )
                    break

        return selected

    def _generate_v8_candidate_configs(
        self, candidates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate V8 scheduler configurations for selected candidates."""
        candidate_configs = {}

        for i, candidate in enumerate(candidates):
            candidate_id = f"V8-{chr(65 + i)}"  # V8-A, V8-B, V8-C
            factors = candidate["factors"]

            # V8-specific configuration
            config = {
                "variant_id": candidate["variant_id"],
                "candidate_name": candidate_id,
                "v8_features": {
                    "memory_system": {
                        "enabled": factors["A"] > 0,
                        "size": factors["A"],
                        "retrieval_policy": factors["B"],
                        "write_policy": factors["C"],
                    },
                    "options_system": {
                        "enabled": factors["E"] != "none",
                        "library": factors["E"],
                        "horizon_limit": factors["D"],
                    },
                    "regularization": {
                        "enabled": factors["F"] == "stability",
                        "method": factors["F"],
                    },
                },
                "policy": {
                    "epistemics": {
                        "scheduler": "v8_hierarchical",
                        "memory_retrieval": factors["B"]
                        if factors["A"] > 0
                        else "none",
                        "options_library": factors["E"],
                        "option_horizon": factors["D"],
                    }
                },
                "expected_metrics": {
                    "campaign_efficiency_improvement": candidate[
                        "campaign_efficiency_score"
                    ],
                    "mean_utility": candidate["mean_utility"],
                    "mean_success": candidate["mean_success"],
                    "mean_p95_latency": candidate["mean_p95_latency"],
                    "memory_hit_rate": candidate.get("mean_memory_hit_rate", 0.0),
                    "option_usage_rate": candidate.get("mean_option_usage_rate", 0.0),
                    "recurrent_latent_boost": candidate.get(
                        "mean_recurrent_boost", 0.0
                    ),
                },
            }

            candidate_configs[candidate_id] = config

        return candidate_configs

    def analyze_and_rank(self, top_k: int = 3) -> Dict[str, Any]:
        """Perform complete V8 ranking analysis and candidate selection."""
        print("🔍 V8 Ranking Analysis")
        print(f"{'=' * 60}")
        print(f"V7 Baseline Utility: {self.v7_baseline:.3f}")

        # Compute V8-specific Pareto ranking
        pareto_results = self._compute_v8_pareto_ranking(self.all_results)

        if not pareto_results:
            return {
                "status": "no_candidates",
                "message": "No variants passed V8 gates",
                "candidates": {},
                "v8_analysis": {},
            }

        # Select diverse top candidates
        print(f"\n🎯 Selecting Top {top_k} Diverse V8 Candidates")
        print(f"{'=' * 60}")

        selected_candidates = self._select_v8_diverse_candidates(pareto_results, top_k)

        if len(selected_candidates) < top_k:
            print(
                f"⚠️  Only {len(selected_candidates)} candidates available (requested {top_k})"
            )

        # Generate V8 configurations
        candidate_configs = self._generate_v8_candidate_configs(selected_candidates)

        # V8-specific analysis
        pareto_optimal_count = len(
            [r for r in pareto_results if r.get("pareto_optimal", False)]
        )
        memory_variants = len([r for r in pareto_results if r["factors"]["A"] > 0])
        options_variants = len(
            [r for r in pareto_results if r["factors"]["E"] != "none"]
        )
        full_v8_variants = len(
            [
                r
                for r in pareto_results
                if r["factors"]["A"] > 0 and r["factors"]["E"] != "none"
            ]
        )

        analysis_result = {
            "status": "success",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_evaluated": len(self.all_results),
            "passed_v8_gates": len(
                [r for r in self.all_results if r.get("gate_pass", False)]
            ),
            "v8_analysis": {
                "pareto_optimal_count": pareto_optimal_count,
                "memory_enabled_variants": memory_variants,
                "options_enabled_variants": options_variants,
                "full_v8_variants": full_v8_variants,
                "best_campaign_efficiency": max(
                    [r["campaign_efficiency_score"] for r in pareto_results]
                ),
                "best_memory_effectiveness": max(
                    [r["memory_effectiveness_score"] for r in pareto_results]
                ),
                "best_option_effectiveness": max(
                    [r["option_effectiveness_score"] for r in pareto_results]
                ),
                "campaign_efficiency_range": [
                    min([r["campaign_efficiency_score"] for r in pareto_results]),
                    max([r["campaign_efficiency_score"] for r in pareto_results]),
                ],
                "latency_range": [
                    min([r["mean_p95_latency"] for r in pareto_results]),
                    max([r["mean_p95_latency"] for r in pareto_results]),
                ],
            },
            "selected_candidates": len(selected_candidates),
            "candidates": candidate_configs,
            "ready_for_v8_online_phase": len(selected_candidates) >= 3,
        }

        return analysis_result

    def print_analysis_summary(self, analysis: Dict[str, Any]):
        """Print human-readable V8 analysis summary."""
        print("\n🎯 V8 RANKING ANALYSIS COMPLETE")
        print(f"{'=' * 60}")
        print(f"Status: {analysis['status']}")
        print(f"Total variants evaluated: {analysis.get('total_evaluated', 0)}")
        print(f"Variants passed V8 gates: {analysis.get('passed_v8_gates', 0)}")

        if analysis["status"] == "success":
            v8_analysis = analysis["v8_analysis"]
            print("\n📊 V8-SPECIFIC ANALYSIS:")
            print(f"   Pareto optimal variants: {v8_analysis['pareto_optimal_count']}")
            print(
                f"   Memory-enabled variants: {v8_analysis['memory_enabled_variants']}"
            )
            print(
                f"   Options-enabled variants: {v8_analysis['options_enabled_variants']}"
            )
            print(f"   Full V8 variants: {v8_analysis['full_v8_variants']}")
            print(
                f"   Best campaign efficiency: +{v8_analysis['best_campaign_efficiency']:.1%} over V7"
            )
            print(
                f"   Best memory effectiveness: {v8_analysis['best_memory_effectiveness']:.3f}"
            )
            print(
                f"   Best option effectiveness: {v8_analysis['best_option_effectiveness']:.3f}"
            )
            print(
                f"   Campaign efficiency range: +{v8_analysis['campaign_efficiency_range'][0]:.1%} to +{v8_analysis['campaign_efficiency_range'][1]:.1%}"
            )
            print(
                f"   Latency range: [{v8_analysis['latency_range'][0]:.1f}ms, {v8_analysis['latency_range'][1]:.1f}ms]"
            )

            print("\n🏆 SELECTED V8 CANDIDATES FOR ONLINE PHASE:")
            for candidate_id, config in analysis["candidates"].items():
                expected = config["expected_metrics"]
                v8_features = config["v8_features"]

                print(f"   {candidate_id}: {config['variant_id']}")
                print(
                    f"      Campaign Efficiency: +{expected['campaign_efficiency_improvement']:.1%} over V7"
                )
                print(
                    f"      Success: {expected['mean_success']:.3f}, Latency: {expected['mean_p95_latency']:.1f}ms"
                )

                # Memory system details
                memory_sys = v8_features["memory_system"]
                if memory_sys["enabled"]:
                    print(
                        f"      Memory: {memory_sys['size']} slots, {memory_sys['retrieval_policy']} retrieval, {memory_sys['write_policy']} write"
                    )
                    print(f"      Memory Hit Rate: {expected['memory_hit_rate']:.3f}")
                else:
                    print("      Memory: Disabled (baseline)")

                # Options system details
                options_sys = v8_features["options_system"]
                if options_sys["enabled"]:
                    print(
                        f"      Options: {options_sys['library']} library, ≤{options_sys['horizon_limit']} steps"
                    )
                    print(f"      Option Usage: {expected['option_usage_rate']:.3f}")
                else:
                    print("      Options: Disabled (baseline)")

                # Regularization
                reg_sys = v8_features["regularization"]
                reg_status = (
                    f"{reg_sys['method']} regularization"
                    if reg_sys["enabled"]
                    else "no regularization"
                )
                print(f"      Regularization: {reg_status}")

                # Transfer learning
                if expected["recurrent_latent_boost"] > 0:
                    print(
                        f"      Recurrent Latent Boost: +{expected['recurrent_latent_boost']:.1%}"
                    )

            if analysis.get("ready_for_v8_online_phase", False):
                print("\n🚀 READY FOR V8 ONLINE A/B/n CANARY TESTING")
            else:
                print("\n⚠️  INSUFFICIENT CANDIDATES: Consider V8 local refinement")


def main():
    parser = argparse.ArgumentParser(
        description="Rank V8 matrix results and select candidates"
    )
    parser.add_argument(
        "--summary", required=True, help="Path to V8 matrix summary.json file"
    )
    parser.add_argument(
        "--top", type=int, default=3, help="Number of top candidates to select"
    )
    parser.add_argument(
        "--out", required=True, help="Output file for V8 candidate configurations"
    )

    args = parser.parse_args()

    analyzer = V8RankingAnalyzer(args.summary)
    analysis = analyzer.analyze_and_rank(args.top)

    # Save analysis results
    with open(args.out, "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Print summary
    analyzer.print_analysis_summary(analysis)

    print(f"\n✅ V8 candidate selection complete! Results saved to {args.out}")

    # Exit codes for automation
    if analysis.get("ready_for_v8_online_phase", False):
        exit(0)  # Ready for V8 online phase
    elif analysis["status"] == "no_candidates":
        exit(1)  # No viable candidates
    else:
        exit(2)  # Insufficient candidates - need local refinement


if __name__ == "__main__":
    main()
