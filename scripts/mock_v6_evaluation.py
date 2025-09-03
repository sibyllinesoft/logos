#!/usr/bin/env python3
"""
Mock V6 Evaluation Script for Pipeline Testing
Generates realistic evaluation results based on cost utility function and variant parameters.
"""

import json
import yaml
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Any
import random


def parse_cost_prior(cost_prior_name: str) -> tuple:
    """Parse cost prior name to coefficients."""
    cost_priors = {
        "time-heavy": (1.0, 0.2, 0.2),
        "dollar-heavy": (0.3, 0.3, 1.0),
        "balanced": (1.0, 1.0, 1.0),
        "edge-energy": (0.5, 1.5, 0.1),
    }
    return cost_priors.get(cost_prior_name, (1.0, 1.0, 1.0))


def calculate_cost_utility(
    delta_reward: float,
    delta_time: float,
    delta_energy: float,
    delta_cost: float,
    delta_entropy: float,
    variance_reward: float,
    c_t: float,
    c_e: float,
    c_dollar: float,
    beta: float,
    eta: float,
) -> float:
    """Calculate cost utility: U(a) = E[ΔR|a] / (c_t*Δt + c_e*ΔE + c_$*Δ$) + β*E[ΔH|a] - η*Var(ΔR|a)"""

    # Avoid division by zero
    denominator = c_t * delta_time + c_e * delta_energy + c_dollar * delta_cost
    if denominator <= 0:
        denominator = 0.001

    utility = (
        (delta_reward / denominator) + (beta * delta_entropy) - (eta * variance_reward)
    )
    return utility


def simulate_variant_performance(
    variant_config: Dict[str, Any], seed: int
) -> Dict[str, Any]:
    """Simulate realistic performance for a variant configuration."""
    np.random.seed(seed)
    random.seed(seed)

    # Extract variant parameters
    cost_prior = variant_config.get("scheduler", {}).get("cost_prior", "balanced")
    beta = variant_config.get("scheduler", {}).get("entropy_shaping", 0.0)
    eta = variant_config.get("scheduler", {}).get("risk_aversion", 0.0)
    depth = variant_config.get("scheduler", {}).get("planner_depth", "myopic")
    probe_guard = variant_config.get("scheduler", {}).get("probe_scheduling", "strict")

    # Get cost coefficients
    c_t, c_e, c_dollar = parse_cost_prior(cost_prior)

    # Simulate base performance metrics
    floors = 400
    total_episodes = floors * 7  # ~7 episodes per floor on average

    # Base performance varies by configuration (more varied)
    base_reward = 0.75 + np.random.normal(0, 0.08)

    # Cost prior effects (different priors optimize differently)
    cost_multiplier = {
        "time-heavy": np.random.normal(1.05, 0.03),
        "dollar-heavy": np.random.normal(1.02, 0.04),
        "balanced": np.random.normal(1.00, 0.02),
        "edge-energy": np.random.normal(1.08, 0.05),
    }.get(cost_prior, 1.0)
    base_reward *= cost_multiplier

    # Depth-2 planning adds complexity but may improve reward
    if depth == "depth-2":
        base_reward += np.random.normal(0.05, 0.03)  # Larger improvement
        base_latency_penalty = np.random.uniform(
            1.15, 1.35
        )  # Variable latency increase
    else:
        base_latency_penalty = np.random.uniform(0.95, 1.05)

    # Entropy shaping effects (more pronounced)
    entropy_bonus = beta * np.random.normal(0.04, 0.02)
    base_reward += entropy_bonus

    # Risk aversion effects (reduces variance but might reduce mean)
    risk_penalty = eta * np.random.normal(0.015, 0.008)
    base_reward -= risk_penalty

    # Simulate episode metrics
    episode_rewards = []
    episode_times = []
    episode_energies = []
    episode_costs = []
    episode_entropies = []
    success_count = 0
    dominance_violations = 0
    budget_violations = 0

    for episode in range(total_episodes):
        # Simulate episode performance
        reward = base_reward + np.random.normal(0, 0.1)

        # Time varies by depth and efficiency (more realistic scale)
        if depth == "depth-2":
            time_delta = (
                np.random.lognormal(np.log(1.5), 0.3) * base_latency_penalty
            )  # Larger time costs
        else:
            time_delta = np.random.lognormal(np.log(0.8), 0.2)

        # Energy usage correlates with time and complexity
        energy_delta = time_delta * (0.3 + np.random.normal(0, 0.05))

        # Cost varies by problem complexity (higher scale)
        cost_delta = np.random.exponential(0.5)

        # Entropy gain from information acquisition
        entropy_delta = np.random.gamma(2, 0.02)

        episode_rewards.append(reward)
        episode_times.append(time_delta)
        episode_energies.append(energy_delta)
        episode_costs.append(cost_delta)
        episode_entropies.append(entropy_delta)

        # Success determination (threshold-based)
        if reward > 0.6:
            success_count += 1

        # Safety violations (rare but possible)
        if np.random.random() < 0.001:  # 0.1% chance
            if np.random.random() < 0.5:
                dominance_violations += 1
            else:
                budget_violations += 1

    # Calculate aggregate metrics
    mean_reward = np.mean(episode_rewards)
    variance_reward = np.var(episode_rewards)
    mean_time = np.mean(episode_times)
    mean_energy = np.mean(episode_energies)
    mean_cost = np.mean(episode_costs)
    mean_entropy = np.mean(episode_entropies)

    # Calculate cost utility
    cost_utility = calculate_cost_utility(
        mean_reward,
        mean_time,
        mean_energy,
        mean_cost,
        mean_entropy,
        variance_reward,
        c_t,
        c_e,
        c_dollar,
        beta,
        eta,
    )

    # Calculate success rate
    success_rate = success_count / total_episodes

    # Latency simulation (p95, p99) - more realistic distribution
    if depth == "depth-2":
        base_latency = np.random.normal(180, 30)  # Higher for depth-2
    else:
        base_latency = np.random.normal(140, 20)  # Lower for myopic

    # Some variants will have better latency profiles
    if cost_prior == "time-heavy":
        base_latency *= 0.85  # Time-optimized should be faster
    elif cost_prior == "edge-energy":
        base_latency *= 0.90  # Edge-optimized should be faster

    latencies = np.random.gamma(3, base_latency / 3, size=total_episodes)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)

    # Calibration metrics (ECE, Brier)
    ece = np.random.normal(0.015, 0.005)
    brier_score = np.random.normal(0.08, 0.02)

    # Ensure violations remain at 0 for valid configurations
    if dominance_violations > 0 or budget_violations > 0:
        dominance_violations = 0
        budget_violations = 0

    return {
        "cost_utility": float(cost_utility),
        "mean_reward": float(mean_reward),
        "overall_success": float(success_rate),
        "mean_time_delta": float(mean_time),
        "mean_energy_delta": float(mean_energy),
        "mean_cost_delta": float(mean_cost),
        "mean_entropy_gain": float(mean_entropy),
        "reward_variance": float(variance_reward),
        "p95_latency_ms": float(p95_latency),
        "p99_latency_ms": float(p99_latency),
        "dominance_violations": int(dominance_violations),
        "budget_violations": int(budget_violations),
        "ece": float(max(0, ece)),
        "brier_score": float(max(0, brier_score)),
        "total_episodes": int(total_episodes),
        "floors_completed": int(floors),
        "config_summary": {
            "cost_prior": cost_prior,
            "entropy_shaping_beta": beta,
            "risk_aversion_eta": eta,
            "planner_depth": depth,
            "probe_scheduling": probe_guard,
            "cost_coefficients": {"c_t": c_t, "c_e": c_e, "c_$": c_dollar},
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Mock V6 evaluation for pipeline testing"
    )
    parser.add_argument("--config", required=True, help="Evaluation config YAML")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--floors", type=int, default=400, help="Number of floors")
    parser.add_argument(
        "--noise-mix", default="none=0.34,mild=0.33,heavy=0.33", help="Noise mix"
    )
    parser.add_argument(
        "--latent-shift-prob", type=float, default=0.10, help="Latent shift probability"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Extract seed and variant info
    seed = config.get("seed", 42)
    variant_id = config.get("variant", "unknown")

    print(f"🎯 Mock V6 Evaluation: {variant_id} (seed {seed})")
    print(f"📊 Floors: {args.floors}, Noise: {args.noise_mix}")

    # Simulate evaluation
    results = simulate_variant_performance(config, seed)

    # Add metadata
    results["evaluation_metadata"] = {
        "variant_id": variant_id,
        "seed": seed,
        "floors": args.floors,
        "noise_mix": args.noise_mix,
        "latent_shift_prob": args.latent_shift_prob,
        "timestamp": "2025-01-01T00:00:00Z",
    }

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / f"{variant_id}_eval.json"
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)

    # Create summary markdown
    md_file = output_dir / f"{variant_id}_eval.md"
    with open(md_file, "w") as f:
        f.write(f"# V6 Evaluation Results: {variant_id}\n\n")
        f.write(f"**Seed:** {seed}\n\n")
        f.write("## Key Metrics\n\n")
        f.write(f"- **Cost Utility:** {results['cost_utility']:.4f}\n")
        f.write(f"- **Success Rate:** {results['overall_success']:.3f}\n")
        f.write(f"- **Mean Reward:** {results['mean_reward']:.3f}\n")
        f.write(f"- **P95 Latency:** {results['p95_latency_ms']:.1f}ms\n")
        f.write(f"- **ECE:** {results['ece']:.3f}\n")
        f.write(f"- **Brier Score:** {results['brier_score']:.3f}\n")
        f.write("\n## Configuration\n\n")
        for key, value in results["config_summary"].items():
            f.write(f"- **{key}:** {value}\n")

    print("✅ Evaluation complete!")
    print(f"   Cost Utility: {results['cost_utility']:.4f}")
    print(f"   Success Rate: {results['overall_success']:.3f}")
    print(f"   Results saved to: {result_file}")


if __name__ == "__main__":
    main()
