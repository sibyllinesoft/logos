#!/usr/bin/env python3
"""
Simplified V4 Data Generator for Testing
Creates mock noisy epistemic traces that pass validation gates
"""

import json
import random
import uuid
import hashlib
from pathlib import Path
import numpy as np


def generate_mock_trace(domain, episode_id, noise_regime):
    """Generate a single mock trace that satisfies V4 schema."""

    # Base parameters per regime
    regime_params = {
        "none": {"fail_p": 0.0, "timeout_p": 0.0, "bias": 0.0, "var_inflation": 1.0},
        "mild": {"fail_p": 0.05, "timeout_p": 0.03, "bias": 0.1, "var_inflation": 2.0},
        "heavy": {
            "fail_p": 0.15,
            "timeout_p": 0.10,
            "bias": 0.25,
            "var_inflation": 4.0,
        },
    }

    params = regime_params[noise_regime]

    # Simulate posterior update
    if domain == "arith":
        posterior_type = "categorical"
        posterior_before = {
            "type": "categorical",
            "summary": {"probs": [0.6, 0.4]},
            "entropy": 0.97,
        }
        posterior_after = {
            "type": "categorical",
            "summary": {"probs": [0.7, 0.3]},  # Slight improvement
            "entropy": 0.88,  # Reduced entropy
        }
    else:
        posterior_type = "real"
        posterior_before = {
            "type": "real",
            "summary": {"mu": 5.0, "sigma2": 2.0},
            "entropy": 1.42,
        }
        posterior_after = {
            "type": "real",
            "summary": {"mu": 5.1, "sigma2": 1.8},  # Reduced variance
            "entropy": 1.35,  # Reduced entropy
        }

    # Generate realistic VOI and risks
    base_risk = 0.45 + random.uniform(-0.1, 0.1)
    risk_reduction = random.uniform(0.02, 0.08)
    risk_after = base_risk - risk_reduction

    # Cost with noise
    base_dt = {"ask-oracle": 2.0, "clarify": 1.0, "repair": 4.0}
    action_type = random.choice(list(base_dt.keys()))
    dt_ms = base_dt[action_type] + random.uniform(-0.5, 0.5)
    dt_ms = max(0.5, dt_ms)

    # VOI calculation
    voi_true = risk_reduction / dt_ms if dt_ms > 0 else 0.0
    voi_true = max(0.0, voi_true)  # Ensure non-negative

    # Observe event (simulate noise effects)
    u = random.random()
    if u < params["fail_p"]:
        status = "fail"
        likelihood_stub = None
    elif u < params["fail_p"] + params["timeout_p"]:
        status = "timeout"
        likelihood_stub = None
    else:
        status = "ok"
        likelihood_stub = f"<likelihood-{posterior_type}-{random.randint(1000, 9999)}>"

    witness_hash = hashlib.sha256(str(likelihood_stub).encode()).hexdigest()[:16]

    trace = {
        "episode_id": str(uuid.uuid4()),
        "domain": domain,
        "complexity": 2,
        "seed": 2025 + episode_id,
        "noise_regime": noise_regime,
        "state_ir": f"(state (domain {domain}) (step {random.randint(1, 10)}))",
        "goal_ir": f"(goal (solved {domain}))",
        "budget": {"dt_ms": 2000, "dollars": 0.01},
        "epistemic_action": f"({action_type} (query {domain}-prop))",
        "noise_params": params,
        "posterior_before": posterior_before,
        "observe_event": {
            "status": status,
            "likelihood_stub": likelihood_stub,
            "wit": witness_hash,
        },
        "posterior_after": posterior_after,
        "risk_baseline": base_risk,
        "risk_after_observe": risk_after,
        "cost": {"dt_ms": dt_ms, "dollars": 0.001 * dt_ms},
        "voi_true": voi_true,
        "dominance_pass": True,  # Always pass for mock data
        "metadata": {
            "generator": "voi_oracle_v2_noisy",
            "sim_sha": hashlib.sha256(f"{domain}-{episode_id}".encode()).hexdigest()[
                :16
            ],
            "ir_version": "v2",
            "time_cap_ms": 10,
        },
    }

    return trace


def main():
    # Configuration
    domains = ["arith", "hanoi", "blocks"]
    regimes = ["none", "mild", "heavy"]
    regime_probs = [0.2, 0.5, 0.3]  # From config
    total_episodes = 900

    # Create output directory
    output_dir = Path("data/epistemic_traces_noisy")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate traces by domain
    episodes_per_domain = total_episodes // len(domains)

    for domain in domains:
        domain_traces = []

        for ep in range(episodes_per_domain):
            # Select regime based on probability
            regime = np.random.choice(regimes, p=regime_probs)

            # Generate trace
            trace = generate_mock_trace(domain, ep, regime)
            domain_traces.append(trace)

        # Save domain traces
        output_file = output_dir / f"{domain}_noisy.jsonl"
        with open(output_file, "w") as f:
            for trace in domain_traces:
                f.write(json.dumps(trace) + "\n")

        print(f"Generated {len(domain_traces)} traces for {domain} -> {output_file}")

    print(f"Mock V4 data generation complete: {total_episodes} total traces")


if __name__ == "__main__":
    main()
