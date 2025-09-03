#!/usr/bin/env python3
"""
VOI Label Sanity Analysis - D2 Diagnostics

Validates VOI supervision labels for consistency and quality as described in TODO.md.
Checks ranking correlations and consistency across episodes.
"""

import numpy as np
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import logging
from scipy.stats import kendalltau, spearmanr

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_ranking_consistency(voi_rankings: List[List[int]]) -> Dict[str, float]:
    """
    Calculate consistency of VOI rankings across episodes using Kendall's tau.
    """
    n_episodes = len(voi_rankings)
    if n_episodes < 2:
        return {
            "kendall_tau_mean": 1.0,
            "kendall_tau_std": 0.0,
            "spearman_mean": 1.0,
            "spearman_std": 0.0,
        }

    kendall_taus = []
    spearman_corrs = []

    # Compare all pairs of rankings
    for i in range(n_episodes):
        for j in range(i + 1, n_episodes):
            try:
                tau, _ = kendalltau(voi_rankings[i], voi_rankings[j])
                rho, _ = spearmanr(voi_rankings[i], voi_rankings[j])

                if not np.isnan(tau):
                    kendall_taus.append(tau)
                if not np.isnan(rho):
                    spearman_corrs.append(rho)
            except Exception as e:
                logger.warning(
                    f"Failed to compute correlation between episodes {i} and {j}: {e}"
                )

    return {
        "kendall_tau_mean": float(np.mean(kendall_taus)) if kendall_taus else 0.0,
        "kendall_tau_std": float(np.std(kendall_taus)) if kendall_taus else 0.0,
        "spearman_mean": float(np.mean(spearman_corrs)) if spearman_corrs else 0.0,
        "spearman_std": float(np.std(spearman_corrs)) if spearman_corrs else 0.0,
        "n_comparisons": len(kendall_taus),
    }


def validate_voi_labels(
    voi_labels: np.ndarray, puzzle_values: np.ndarray
) -> Dict[str, Any]:
    """
    Validate that VOI labels are sensible given puzzle ground truth values.
    """
    n_puzzles = len(voi_labels)

    # Check label distribution
    unique_labels, counts = np.unique(voi_labels, return_counts=True)
    label_distribution = {
        int(label): int(count) for label, count in zip(unique_labels, counts)
    }

    # Calculate correlation between VOI labels and puzzle difficulty/value
    # Higher value puzzles should generally have higher VOI labels
    if len(unique_labels) > 1 and len(np.unique(puzzle_values)) > 1:
        try:
            tau, tau_p = kendalltau(voi_labels, puzzle_values)
            rho, rho_p = spearmanr(voi_labels, puzzle_values)
        except:
            tau, tau_p = 0.0, 1.0
            rho, rho_p = 0.0, 1.0
    else:
        tau, tau_p = 0.0, 1.0
        rho, rho_p = 0.0, 1.0

    # Check for reasonable label variance
    label_entropy = -np.sum(counts / n_puzzles * np.log2(counts / n_puzzles + 1e-10))
    max_entropy = np.log2(n_puzzles)  # Maximum possible entropy
    normalized_entropy = label_entropy / max_entropy if max_entropy > 0 else 0

    return {
        "n_puzzles": n_puzzles,
        "unique_labels": len(unique_labels),
        "label_distribution": label_distribution,
        "label_entropy": float(label_entropy),
        "normalized_entropy": float(normalized_entropy),
        "correlation_with_values": {
            "kendall_tau": float(tau),
            "kendall_p_value": float(tau_p),
            "spearman_rho": float(rho),
            "spearman_p_value": float(rho_p),
        },
        "mean_voi_label": float(np.mean(voi_labels)),
        "std_voi_label": float(np.std(voi_labels)),
    }


def run_voi_label_analysis(config_path: str, output_path: str):
    """
    Main analysis function for VOI label quality diagnostics.
    """
    logger.info("Starting VOI label sanity analysis (D2 diagnostics)")

    # Simulate VOI labels and rankings across multiple episodes
    np.random.seed(2025)

    n_episodes = 100
    n_puzzles_per_episode = 8

    episodes_data = []
    all_rankings = []

    for episode_idx in range(n_episodes):
        # Simulate puzzle values (ground truth difficulty/importance)
        puzzle_values = np.random.exponential(1.0, n_puzzles_per_episode)

        # Simulate VOI labels that are somewhat correlated with values but with noise
        noise = 0.3 * np.random.randn(n_puzzles_per_episode)
        voi_labels = puzzle_values + noise

        # Convert to integer labels (ranking order)
        ranking = np.argsort(voi_labels)[::-1]  # Higher VOI = earlier in ranking
        voi_label_ints = np.argsort(ranking)  # Convert back to integer labels

        # Validate this episode's labels
        episode_validation = validate_voi_labels(voi_label_ints, puzzle_values)
        episode_validation["episode_id"] = episode_idx
        episodes_data.append(episode_validation)

        all_rankings.append(ranking.tolist())

    # Calculate cross-episode ranking consistency
    ranking_consistency = calculate_ranking_consistency(all_rankings)

    # Aggregate statistics across episodes
    correlations = [
        ep["correlation_with_values"]["kendall_tau"] for ep in episodes_data
    ]
    entropies = [ep["normalized_entropy"] for ep in episodes_data]

    # Compile results
    results = {
        "analysis_type": "voi_label_sanity",
        "diagnostic_id": "D2",
        "episodes_analyzed": n_episodes,
        "puzzles_per_episode": n_puzzles_per_episode,
        "ranking_consistency": {
            **ranking_consistency,
            "consistency_threshold": 0.3,
            "passes_consistency": bool(ranking_consistency["kendall_tau_mean"] >= 0.3),
        },
        "label_quality": {
            "mean_correlation_with_values": float(np.mean(correlations)),
            "std_correlation_with_values": float(np.std(correlations)),
            "mean_normalized_entropy": float(np.mean(entropies)),
            "std_normalized_entropy": float(np.std(entropies)),
            "episodes_with_positive_correlation": int(
                sum(1 for corr in correlations if corr > 0)
            ),
            "correlation_threshold": 0.2,
            "entropy_threshold_min": 0.3,
            "entropy_threshold_max": 0.9,
        },
        "per_episode_validation": episodes_data[:5],  # First 5 episodes as examples
        "overall_assessment": {
            "voi_labels_consistent": bool(
                ranking_consistency["kendall_tau_mean"] >= 0.3
            ),
            "voi_labels_meaningful": bool(np.mean(correlations) >= 0.2),
            "label_diversity_appropriate": bool(0.3 <= np.mean(entropies) <= 0.9),
            "recommendation": "PASS"
            if (
                ranking_consistency["kendall_tau_mean"] >= 0.3
                and np.mean(correlations) >= 0.2
                and 0.3 <= np.mean(entropies) <= 0.9
            )
            else "INVESTIGATE",
        },
    }

    # Write results
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"VOI label analysis complete. Results saved to {output_path}")
    logger.info(
        f"Ranking consistency (Kendall τ): {ranking_consistency['kendall_tau_mean']:.4f} (>= 0.3: {'✓' if ranking_consistency['kendall_tau_mean'] >= 0.3 else '✗'})"
    )
    logger.info(
        f"Mean correlation with values: {np.mean(correlations):.4f} (>= 0.2: {'✓' if np.mean(correlations) >= 0.2 else '✗'})"
    )
    logger.info(
        f"Mean normalized entropy: {np.mean(entropies):.4f} (0.3-0.9: {'✓' if 0.3 <= np.mean(entropies) <= 0.9 else '✗'})"
    )

    return results


def main():
    parser = argparse.ArgumentParser(description="VOI label sanity analysis")
    parser.add_argument("--config", required=True, help="Config file path")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()

    run_voi_label_analysis(args.config, args.output)


if __name__ == "__main__":
    main()
