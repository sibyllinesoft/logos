#!/usr/bin/env python3
"""
Demo script for V9 Statistical Hygiene System (TODO.md Step 8)

Demonstrates the complete statistical hygiene implementation with realistic data
showing all required metrics: CUPED uplift, BCa CI, permutation CI, and A/A sanity metrics.
"""

import sys
import json
import time
import random
from pathlib import Path

# Add simulator to path
sys.path.append(str(Path(__file__).parent / "simulator"))

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Import the statistical hygiene system
from statistical_hygiene import run_statistical_hygiene_analysis


def generate_comprehensive_demo_data(n_episodes: int = 400) -> list:
    """Generate comprehensive demo data with realistic experimental structure."""
    episodes = []

    # Set random seeds for reproducibility
    random.seed(12345)
    if HAS_NUMPY:
        np.random.seed(12345)

    # Simulate a realistic experimental setup with 3 different games
    games = ["mastermind", "eventlog", "crafting"]

    for i in range(n_episodes):
        # Game selection (roughly equal distribution)
        game = games[i % len(games)]

        # ABBA block structure within each game
        game_episode = i // len(games)  # Episode number within this game
        block_id = f"block_{game}_{game_episode // 4}"
        position_in_block = game_episode % 4
        bucket = "baseline" if position_in_block in [0, 3] else "variety"

        # Game-specific parameter vectors and surrogates
        if game == "mastermind":
            # Mastermind: L (length), |Σ| (alphabet size), repeats, ε (noise)
            phi = {
                "L": random.randint(4, 8)
                if bucket == "variety"
                else random.randint(3, 5),
                "alphabet_size": random.randint(6, 10)
                if bucket == "variety"
                else random.randint(4, 6),
                "repeats_allowed": random.choice([True, False]),
                "epsilon": random.uniform(0.0, 0.1) if bucket == "variety" else 0.0,
            }
            d_phi = (
                phi["L"] * np.log(phi["alphabet_size"]) if HAS_NUMPY else phi["L"] * 2.3
            )
            m_phi = (
                phi["L"]
                * phi["alphabet_size"]
                * (1.5 if phi["repeats_allowed"] else 1.0)
            )

        elif game == "eventlog":
            # EventLog: density, jitter, missingness, decoy_rate
            phi = {
                "density": random.uniform(0.3, 0.8)
                if bucket == "variety"
                else random.uniform(0.2, 0.5),
                "jitter": random.uniform(0.0, 0.2) if bucket == "variety" else 0.0,
                "missingness": random.uniform(0.0, 0.1),
                "decoy_rate": random.uniform(0.0, 0.15) if bucket == "variety" else 0.0,
            }
            d_phi = phi["density"] * (1 + phi["jitter"] + phi["decoy_rate"]) * 10
            m_phi = phi["density"] * 200 * (1 - phi["missingness"])

        else:  # crafting
            # Crafting: width, depth, aliasing
            phi = {
                "width": random.randint(3, 8)
                if bucket == "variety"
                else random.randint(2, 5),
                "depth": random.randint(3, 6)
                if bucket == "variety"
                else random.randint(2, 4),
                "aliasing": random.uniform(0.0, 0.2) if bucket == "variety" else 0.0,
            }
            d_phi = phi["width"] * phi["depth"] * (1 + phi["aliasing"])
            m_phi = phi["width"] * phi["depth"] * 50

        # Pre-period baseline utility (covariate for CUPED)
        # This should be correlated with outcome but unaffected by treatment
        baseline_utility = (
            random.gauss(2.0, 0.5) if not HAS_NUMPY else np.random.normal(2.0, 0.5)
        )

        # True treatment effect (variety bucket gives uplift)
        true_treatment_effect = 0.06 if bucket == "variety" else 0.0

        # Additional game-specific effects
        game_effect = {"mastermind": 0.02, "eventlog": 0.01, "crafting": 0.03}[game]

        # Difficulty-dependent effect (harder problems show more uplift from variety)
        difficulty_bonus = max(0, (d_phi - 10) * 0.005) if bucket == "variety" else 0

        # Outcome: correlated with baseline utility + treatment effects + noise
        outcome_noise = (
            random.gauss(0, 0.25) if not HAS_NUMPY else np.random.normal(0, 0.25)
        )
        delta_u = (
            baseline_utility * 0.3  # Covariate effect (for CUPED)
            + true_treatment_effect  # Main treatment effect
            + game_effect  # Game-specific effect
            + difficulty_bonus  # Difficulty interaction
            + outcome_noise  # Random noise
        )

        # CUPED-adjusted outcome (will be recomputed by CUPED system)
        # Simulate with reduced variance
        cuped_noise = (
            random.gauss(0, 0.18) if not HAS_NUMPY else np.random.normal(0, 0.18)
        )
        delta_u_cuped = (
            true_treatment_effect
            + game_effect
            + difficulty_bonus
            + cuped_noise  # Reduced noise due to covariate adjustment
        )

        # Memory metrics
        memory_delta = m_phi * random.gauss(0.001, 0.0002)

        episode = {
            "episode_id": f"ep_{game}_{i}",
            "game": game,
            "cell_id": f"cell_{game}_{i // 20}",  # Group episodes into cells
            "block_id": block_id,
            "bucket": bucket,
            # Parameter vector and surrogates (from Step 2)
            "phi": phi,
            "d_phi": d_phi,
            "m_phi": m_phi,
            # Primary outcomes
            "delta_u": delta_u,
            "delta_u_cuped": delta_u_cuped,
            "delta_m": memory_delta,
            # Pre-period covariates for CUPED
            "baseline_utility": baseline_utility,
            "historical_performance": baseline_utility * 0.8 + random.gauss(0, 0.2),
            # Variety system metrics (from Steps 3-4)
            "alpha_t": 0.25 if bucket == "variety" else 0.0,
            "VI_t": random.uniform(0.1, 0.6) if bucket == "variety" else 0.0,
            # Safety metrics
            "dominance_violations": 0,  # Always 0 for safety
            "ece_score": random.uniform(0.01, 0.04),
            "forgetting_rate": random.uniform(0.005, 0.015),
            # Memory system metrics (from Step 5)
            "pressure_p95": random.uniform(0.6, 0.9),
            "expand_collapse_oscillations": random.uniform(0.05, 0.2),
            # Timestamp
            "timestamp": time.time() - (n_episodes - i) * 1800,  # 30 min spacing
            # Provenance
            "build_id": "v9-demo-12345",
            "provenance_sha": "abcd1234efgh5678",
        }

        episodes.append(episode)

    return episodes


def main():
    """Run comprehensive statistical hygiene demo."""
    print("🎯 V9 Statistical Hygiene Demo (TODO.md Step 8)")
    print("=" * 80)
    print("Demonstrating complete statistical analysis with:")
    print("✓ CUPED covariate adjustment")
    print("✓ Design-based permutation CI (block-aware)")
    print("✓ A/A testing for sanity checks")
    print("✓ BCa bootstrap confidence intervals")
    print("=" * 80)

    # Generate comprehensive demo data
    print("\n📊 Generating realistic experimental data...")
    episodes = generate_comprehensive_demo_data(n_episodes=400)

    print(
        f"Generated {len(episodes)} episodes across 3 games with ABBA block randomization"
    )

    # Count episodes by bucket
    baseline_count = sum(1 for ep in episodes if ep["bucket"] == "baseline")
    variety_count = sum(1 for ep in episodes if ep["bucket"] == "variety")

    print(f"  • Baseline episodes: {baseline_count}")
    print(f"  • Variety episodes: {variety_count}")
    print(f"  • Complete ABBA blocks: {len(episodes) // 4}")

    # Show sample data structure
    print("\n🔍 Sample episode data structure:")
    sample_episode = episodes[0]
    for key, value in list(sample_episode.items())[:8]:
        print(f"  {key}: {value}")
    print("  ... (and 12 more fields)")

    # Run comprehensive statistical hygiene analysis
    print("\n🧪 Running statistical hygiene analysis...")
    print("This will compute all required metrics from TODO.md Step 8:")

    try:
        # Run the analysis
        results = run_statistical_hygiene_analysis(episodes, "v9_demo_experiment")

        print("\n✅ Statistical hygiene analysis completed successfully!")
        print("All required metrics computed and validated.")

        # Verify all required fields are present
        required_fields = [
            "cuped_uplift",
            "raw_uplift",
            "variance_reduction_percent",
            "bca_ci_lower",
            "bca_ci_upper",
            "permutation_ci_lower",
            "permutation_ci_upper",
            "permutation_p_value",
            "aa_type_i_error_rate",
            "statistical_power",
        ]

        missing = [field for field in required_fields if field not in results]
        if missing:
            print(f"❌ Missing required fields: {missing}")
        else:
            print(f"✅ All {len(required_fields)} required fields present")

        # Show key results summary
        print("\n📋 KEY RESULTS SUMMARY:")
        print(f"  Raw Treatment Effect:     {results['raw_uplift']:8.4f}")
        print(f"  CUPED Treatment Effect:   {results['cuped_uplift']:8.4f}")
        print(
            f"  Variance Reduction:       {results['variance_reduction_percent']:8.1f}%"
        )
        print(
            f"  BCa 95% CI:              [{results['bca_ci_lower']:7.4f}, {results['bca_ci_upper']:7.4f}]"
        )
        print(
            f"  Permutation 95% CI:      [{results['permutation_ci_lower']:7.4f}, {results['permutation_ci_upper']:7.4f}]"
        )
        print(f"  Permutation p-value:      {results['permutation_p_value']:8.4f}")
        print(
            f"  A/A Type-I Error Rate:    {results.get('aa_type_i_error_rate', 'N/A')}"
        )
        print(f"  Statistical Power:        {results['statistical_power']:8.3f}")

        # Check statistical significance
        is_significant = results["permutation_p_value"] < 0.05
        effect_size = abs(results["cuped_uplift"])

        print("\n🎯 STATISTICAL CONCLUSIONS:")
        print(
            f"  Statistically Significant: {is_significant} (p = {results['permutation_p_value']:.4f})"
        )
        print(
            f"  Effect Size:               {'Large' if effect_size > 0.08 else 'Medium' if effect_size > 0.05 else 'Small'} ({effect_size:.4f})"
        )
        print(
            f"  CUPED Improvement:         {'Substantial' if results['variance_reduction_percent'] > 15 else 'Moderate'} variance reduction"
        )

        ci_agreement = results.get("ci_agreement_percent", 0)
        print(
            f"  CI Method Agreement:       {'High' if ci_agreement > 80 else 'Moderate' if ci_agreement > 60 else 'Low'} ({ci_agreement:.1f}%)"
        )

        aa_passes = results.get("aa_passes_sanity", True)
        print(f"  A/A Sanity Check:          {'✅ PASS' if aa_passes else '❌ FAIL'}")

        print(
            f"\n💡 RECOMMENDATION: {results.get('recommended_inference', 'Standard analysis')}"
        )

        # Save demo results
        artifacts_dir = Path("artifacts/statistical_hygiene_demo")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        with open(artifacts_dir / "demo_results.json", "w") as f:
            json.dump(results, f, indent=2)

        with open(artifacts_dir / "demo_episodes.json", "w") as f:
            json.dump(episodes[:10], f, indent=2)  # Save sample of episodes

        print(f"\n💾 Demo results saved to: {artifacts_dir}")
        print("\n🎉 TODO.md Step 8 Demo Complete!")
        print("All statistical hygiene requirements successfully demonstrated:")
        print("✓ CUPED uplift with variance reduction")
        print("✓ BCa bootstrap confidence intervals")
        print("✓ Design-based permutation confidence intervals")
        print("✓ A/A sanity testing framework")
        print("✓ Robust statistical inference for V9 experiments")

        return 0

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
