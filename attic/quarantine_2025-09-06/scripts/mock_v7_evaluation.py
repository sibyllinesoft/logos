#!/usr/bin/env python3
"""
Mock V7 Evaluation - Non-Myopic VOI Scheduler Testing

Simulates V7 evaluation with:
- Two-step VOI calculation and comparison
- Chain scheduling metrics (probe→probe sequences)
- State-dependent timeout behavior
- V7-specific gates and performance metrics

This provides realistic V7 evaluation data for matrix testing.
"""

import argparse
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import time


@dataclass
class V7Step:
    """Single step in V7 evaluation with chain tracking."""

    step_id: str
    floor_id: str
    action_type: str  # epistemic, world_action, chain_continue
    is_chain: bool
    chain_length: int
    voi_1step: float
    voi_2step: Optional[float]
    chosen_voi: float
    delta_risk_per_ms: float
    latency_ms: float
    entropy_before: float
    entropy_after: float
    post_unlock_epistemic: bool
    timestamp: float


class MockV7Evaluator:
    """Mock evaluator for V7 non-myopic VOI scheduler."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.variant_id = config.get("variant", "V7-mock")
        self.seed = config.get("seed", 2025)

        # Set random seed for reproducible results
        np.random.seed(self.seed)

        # Extract V7-specific configuration
        self.v7_config = config.get("v7_config", {})
        self.policy_config = config.get("policy", {})
        self.epistemics_config = self.policy_config.get("epistemics", {})

        # V7 features
        self.depth = self.policy_config.get("lookahead", {}).get("depth", 1)
        self.chain_enabled = (
            self.epistemics_config.get("chain_policy", "none") == "macro"
        )
        self.state_dependent_timeouts = (
            self.epistemics_config.get("timeout_law", "fixed_floor")
            == "state_dependent"
        )
        self.k_proposals = self.epistemics_config.get("proposal", {}).get(
            "k_per_state", 2
        )

        # Cost coefficients
        cost_config = config.get("cost_utility", {})
        self.c_time = cost_config.get("time_weight", 1.0)
        self.c_energy = cost_config.get("energy_weight", 1.0)
        self.c_dollar = cost_config.get("dollar_weight", 1.0)

        # Statistics tracking
        self.step_data = []
        self.floor_data = []
        self.chain_data = []
        self.voi_comparison_data = []

        # Performance modifiers based on V7 features
        self.base_success_rate = 0.75
        self.base_latency = 250  # ms

        # Apply V7 feature effects
        if self.depth == 2:
            self.base_success_rate += 0.03  # 2-step VOI improves success
            self.base_latency += 35  # But increases latency

        if self.chain_enabled:
            self.base_success_rate += 0.02  # Chains help success
            self.base_latency += 15  # Small latency cost

        if self.state_dependent_timeouts:
            self.base_success_rate += 0.01  # Better timeout management
            self.base_latency += 5  # Minimal cost

    def _compute_dynamic_timeout(self, entropy: float, risk: float) -> float:
        """Compute state-dependent timeout based on entropy and risk."""
        if not self.state_dependent_timeouts:
            return 200.0  # Fixed timeout

        base_timeout = 200.0
        entropy_scaling = 0.5
        risk_scaling = 0.3
        max_timeout = 500.0

        dynamic_timeout = base_timeout * (
            1 + entropy * entropy_scaling + risk * risk_scaling
        )
        return min(dynamic_timeout, max_timeout)

    def _should_chain_probe(
        self, current_entropy: float, voi_1step: float, voi_2step: Optional[float]
    ) -> bool:
        """Decide whether to chain another probe."""
        if not self.chain_enabled or voi_2step is None:
            return False

        # Chain if 2-step VOI significantly exceeds 1-step
        voi_improvement = voi_2step - voi_1step
        min_improvement = self.v7_config.get("chain_scheduling", {}).get(
            "voi_improvement_threshold", 0.02
        )

        # Also require sufficient entropy
        min_entropy = self.v7_config.get("chain_scheduling", {}).get(
            "entropy_chain_threshold", 0.4
        )

        return voi_improvement >= min_improvement and current_entropy >= min_entropy

    def _simulate_voi_calculation(
        self, entropy: float, step_type: str
    ) -> Tuple[float, Optional[float]]:
        """Simulate VOI^(1) and VOI^(2) calculation."""
        # VOI^(1): Myopic VOI
        base_voi_1 = entropy * np.random.uniform(0.3, 0.7)  # Information gain potential

        # VOI^(2): Non-myopic VOI (only available for depth-2 variants)
        voi_2step = None
        if self.depth == 2:
            # 2-step VOI is usually higher due to better planning
            improvement_factor = np.random.uniform(1.1, 1.4)  # 10-40% improvement
            voi_2step = base_voi_1 * improvement_factor

            # Add some noise
            voi_2step *= np.random.uniform(0.9, 1.1)

        # Apply noise to 1-step VOI
        voi_1step = base_voi_1 * np.random.uniform(0.8, 1.2)

        return max(0.01, voi_1step), voi_2step

    def _simulate_epistemic_step(
        self,
        floor_id: str,
        step_idx: int,
        current_entropy: float,
        in_chain: bool = False,
        chain_length: int = 1,
    ) -> V7Step:
        """Simulate a single epistemic step with V7 features."""
        step_id = f"{floor_id}_step_{step_idx}"

        # Calculate VOI values
        voi_1step, voi_2step = self._simulate_voi_calculation(
            current_entropy, "epistemic"
        )

        # Choose between 1-step and 2-step VOI (if available)
        if voi_2step is not None and voi_2step > voi_1step:
            chosen_voi = voi_2step
        else:
            chosen_voi = voi_1step

        # Compute latency based on features
        base_latency = self.base_latency
        if self.depth == 2:
            base_latency += 25  # 2-step calculation cost

        # State-dependent timeout affects latency
        current_risk = np.random.uniform(0.1, 0.9)
        timeout = self._compute_dynamic_timeout(current_entropy, current_risk)

        # Actual latency is influenced by timeout and complexity
        latency = base_latency * np.random.uniform(0.8, 1.2)
        latency = min(latency, timeout * 0.9)  # Don't exceed timeout

        # Information gain and entropy reduction
        info_gain = min(current_entropy * 0.6, 1.2) * np.random.uniform(0.7, 1.3)
        entropy_after = max(0.1, current_entropy - info_gain)

        # Chain efficiency (ΔRisk/ms)
        risk_reduction = info_gain * np.random.uniform(0.8, 1.2)
        delta_risk_per_ms = risk_reduction / max(latency, 1.0)

        # Check if this is a post-unlock epistemic (should be minimal)
        post_unlock = np.random.random() < 0.03  # 3% chance

        step = V7Step(
            step_id=step_id,
            floor_id=floor_id,
            action_type="chain_continue" if in_chain else "epistemic",
            is_chain=in_chain,
            chain_length=chain_length,
            voi_1step=voi_1step,
            voi_2step=voi_2step,
            chosen_voi=chosen_voi,
            delta_risk_per_ms=delta_risk_per_ms,
            latency_ms=latency,
            entropy_before=current_entropy,
            entropy_after=entropy_after,
            post_unlock_epistemic=post_unlock,
            timestamp=time.time(),
        )

        return step

    def _simulate_floor(self, template: str, floor_idx: int) -> Dict[str, Any]:
        """Simulate evaluation of one floor with V7 features."""
        floor_id = f"{template}_floor_{floor_idx}"

        # Initial state
        initial_entropy = np.random.uniform(1.2, 2.5)
        current_entropy = initial_entropy

        steps = []
        step_idx = 0
        epistemics_count = 0
        chain_count = 0
        total_chain_length = 0

        # Simulate epistemic sequence
        max_epistemics = min(self.epistemics_config.get("max_probes_per_floor", 2), 4)

        while epistemics_count < max_epistemics and current_entropy > 0.3:
            # Simulate epistemic step
            step = self._simulate_epistemic_step(floor_id, step_idx, current_entropy)
            steps.append(step)
            epistemics_count += 1
            step_idx += 1

            # Update entropy
            current_entropy = step.entropy_after

            # Check for chaining opportunity
            if (
                self.chain_enabled
                and epistemics_count < max_epistemics
                and self._should_chain_probe(
                    current_entropy, step.voi_1step, step.voi_2step
                )
            ):
                # Execute chain
                chain_length = np.random.randint(2, 4)  # 2-3 step chains
                for chain_step in range(
                    1, min(chain_length, max_epistemics - epistemics_count + 1)
                ):
                    chain_step_obj = self._simulate_epistemic_step(
                        floor_id,
                        step_idx,
                        current_entropy,
                        in_chain=True,
                        chain_length=chain_step + 1,
                    )
                    steps.append(chain_step_obj)
                    epistemics_count += 1
                    step_idx += 1
                    current_entropy = chain_step_obj.entropy_after

                    if current_entropy <= 0.3:
                        break

                chain_count += 1
                total_chain_length += chain_length

        # Simulate world actions (puzzle solving)
        puzzle_success_prob = self.base_success_rate

        # Entropy reduction improves success probability
        entropy_reduction = initial_entropy - current_entropy
        success_boost = min(entropy_reduction * 0.1, 0.15)  # Cap at 15% boost
        puzzle_success_prob += success_boost

        # Chain efficiency boost
        if chain_count > 0:
            puzzle_success_prob += 0.02  # Small chain bonus

        # Add noise
        puzzle_success_prob *= np.random.uniform(0.9, 1.1)
        puzzle_success_prob = np.clip(puzzle_success_prob, 0.0, 1.0)

        # Determine success
        puzzles_attempted = np.random.randint(8, 12)
        puzzles_solved = np.random.binomial(puzzles_attempted, puzzle_success_prob)

        # Compute floor metrics
        avg_latency = np.mean([s.latency_ms for s in steps])
        total_epistemics = len(steps)
        chain_usage_rate = (
            chain_count / max(total_epistemics, 1) if total_epistemics > 0 else 0.0
        )

        avg_chain_efficiency = 0.0
        if chain_count > 0:
            chain_steps = [s for s in steps if s.is_chain]
            if chain_steps:
                avg_chain_efficiency = np.mean(
                    [s.delta_risk_per_ms for s in chain_steps]
                )

        floor_result = {
            "floor_id": floor_id,
            "template": template,
            "initial_entropy": initial_entropy,
            "final_entropy": current_entropy,
            "entropy_reduction": initial_entropy - current_entropy,
            "total_epistemics": total_epistemics,
            "chain_count": chain_count,
            "chain_usage_rate": chain_usage_rate,
            "avg_chain_efficiency": avg_chain_efficiency,
            "total_chain_length": total_chain_length,
            "avg_latency_ms": avg_latency,
            "puzzles_attempted": puzzles_attempted,
            "puzzles_solved": puzzles_solved,
            "success_rate": puzzles_solved / max(puzzles_attempted, 1),
            "steps": [asdict(s) for s in steps],
        }

        # Store step data for aggregation
        self.step_data.extend([asdict(s) for s in steps])
        self.floor_data.append(floor_result)

        # Store chain-specific data
        for step in steps:
            if step.is_chain:
                self.chain_data.append(asdict(step))

        # Store VOI comparison data
        for step in steps:
            if step.voi_2step is not None:
                voi_comparison = {
                    "step_id": step.step_id,
                    "voi_1step": step.voi_1step,
                    "voi_2step": step.voi_2step,
                    "voi_improvement": step.voi_2step - step.voi_1step,
                    "chosen_voi": step.chosen_voi,
                    "used_2step": step.chosen_voi == step.voi_2step,
                }
                self.voi_comparison_data.append(voi_comparison)

        return floor_result

    def _compute_aggregated_metrics(
        self, floors: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute aggregated V7 metrics across all floors."""
        if not floors:
            return {}

        # Basic success metrics
        total_puzzles = sum(f["puzzles_attempted"] for f in floors)
        total_solved = sum(f["puzzles_solved"] for f in floors)
        overall_success = total_solved / max(total_puzzles, 1)

        # Latency metrics
        all_step_latencies = []
        for floor in floors:
            for step in floor["steps"]:
                all_step_latencies.append(step["latency_ms"])

        if all_step_latencies:
            p95_latency = np.percentile(all_step_latencies, 95)
            p99_latency = np.percentile(all_step_latencies, 99)
            mean_latency = np.mean(all_step_latencies)
        else:
            p95_latency = p99_latency = mean_latency = 0.0

        # V7-specific metrics
        total_epistemics = sum(f["total_epistemics"] for f in floors)
        total_chains = sum(f["chain_count"] for f in floors)
        chain_usage_rate = (
            total_chains / max(total_epistemics, 1) if total_epistemics > 0 else 0.0
        )

        # Chain efficiency
        chain_efficiencies = [s["delta_risk_per_ms"] for s in self.chain_data]
        avg_chain_efficiency = (
            np.mean(chain_efficiencies) if chain_efficiencies else 0.0
        )

        # Post-unlock epistemic rate
        total_steps = len(self.step_data)
        post_unlock_steps = len(
            [s for s in self.step_data if s.get("post_unlock_epistemic", False)]
        )
        post_unlock_rate = post_unlock_steps / max(total_steps, 1)

        # VOI comparison metrics
        voi_improvements = []
        two_step_usage_rate = 0.0
        if self.voi_comparison_data:
            voi_improvements = [v["voi_improvement"] for v in self.voi_comparison_data]
            two_step_used = len(
                [v for v in self.voi_comparison_data if v["used_2step"]]
            )
            two_step_usage_rate = two_step_used / len(self.voi_comparison_data)

        # Compute utility (simplified V7 version)
        avg_reward_per_puzzle = (
            overall_success * 1.5
        )  # Assume 1.5 reward per successful puzzle
        avg_time_per_puzzle = mean_latency / 1000.0  # Convert ms to seconds
        avg_energy_per_puzzle = 0.1  # Mock energy cost
        avg_dollar_per_puzzle = 0.05  # Mock dollar cost

        total_cost = (
            avg_time_per_puzzle * self.c_time
            + avg_energy_per_puzzle * self.c_energy
            + avg_dollar_per_puzzle * self.c_dollar
        )

        utility = avg_reward_per_puzzle / max(total_cost, 1e-6)

        # Mock calibration metrics (realistic values)
        brier_score = np.random.uniform(0.08, 0.15)
        ece_score = np.random.uniform(0.01, 0.04)

        # Mock safety violations (should be zero for passing variants)
        budget_violations = (
            0 if np.random.random() > 0.1 else 1
        )  # 10% chance of violation
        dominance_violations = 0 if np.random.random() > 0.05 else 1  # 5% chance

        metrics = {
            # Core metrics
            "overall_success": overall_success,
            "utility": utility,
            "avg_reward_per_puzzle": avg_reward_per_puzzle,
            "avg_time_per_puzzle": avg_time_per_puzzle,
            "avg_energy_per_puzzle": avg_energy_per_puzzle,
            "avg_dollar_per_puzzle": avg_dollar_per_puzzle,
            # Latency metrics
            "mean_latency_ms": mean_latency,
            "p95_latency_ms": p95_latency,
            "p99_latency_ms": p99_latency,
            # V7-specific metrics
            "total_epistemics": total_epistemics,
            "total_chains": total_chains,
            "chain_usage_rate": chain_usage_rate,
            "avg_chain_efficiency": avg_chain_efficiency,
            "post_unlock_epistemic_rate": post_unlock_rate,
            # VOI metrics
            "avg_voi_improvement": np.mean(voi_improvements)
            if voi_improvements
            else 0.0,
            "two_step_voi_usage_rate": two_step_usage_rate,
            "voi_comparison_samples": len(self.voi_comparison_data),
            # Calibration and safety
            "brier_score": brier_score,
            "ece_score": ece_score,
            "budget_violations": budget_violations,
            "dominance_violations": dominance_violations,
            # Counts
            "total_floors": len(floors),
            "total_puzzles": total_puzzles,
            "total_solved": total_solved,
            # Configuration summary
            "v7_features": {
                "depth": self.depth,
                "chain_enabled": self.chain_enabled,
                "state_dependent_timeouts": self.state_dependent_timeouts,
                "k_proposals": self.k_proposals,
            },
        }

        return metrics

    def run_evaluation(
        self, num_floors: int = 400, templates: List[str] = None
    ) -> Dict[str, Any]:
        """Run complete V7 evaluation."""
        if templates is None:
            templates = ["numeric", "symbolic", "blocks", "combo"]

        print(f"🎯 Running Mock V7 Evaluation: {self.variant_id}")
        print(f"   Floors: {num_floors}, Templates: {templates}")
        print(
            f"   V7 Features: depth={self.depth}, chains={self.chain_enabled}, dynamic_timeouts={self.state_dependent_timeouts}"
        )

        floors_per_template = num_floors // len(templates)
        all_floors = []

        for template in templates:
            print(f"   Evaluating {template}: {floors_per_template} floors")

            for floor_idx in range(floors_per_template):
                if floor_idx % 25 == 0:
                    print(f"     Floor {floor_idx + 1}/{floors_per_template}")

                floor_result = self._simulate_floor(template, floor_idx)
                all_floors.append(floor_result)

        # Compute aggregated metrics
        metrics = self._compute_aggregated_metrics(all_floors)

        # Add evaluation metadata
        metrics.update(
            {
                "variant_id": self.variant_id,
                "seed": self.seed,
                "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "floors_evaluated": len(all_floors),
                "templates": templates,
            }
        )

        return metrics

    def save_results(self, metrics: Dict[str, Any], output_dir: Path):
        """Save evaluation results and detailed metrics."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Main results
        main_results_path = output_dir / f"{self.variant_id}_eval.json"
        with open(main_results_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # Detailed step metrics
        if self.step_data:
            steps_path = output_dir / f"{self.variant_id}_steps.jsonl"
            with open(steps_path, "w") as f:
                for step in self.step_data:
                    f.write(json.dumps(step, default=str) + "\n")

        # Floor metrics
        if self.floor_data:
            floors_path = output_dir / f"{self.variant_id}_floors.jsonl"
            with open(floors_path, "w") as f:
                for floor in self.floor_data:
                    f.write(json.dumps(floor, default=str) + "\n")

        # V7-specific chain metrics
        if self.chain_data:
            chains_path = output_dir / f"{self.variant_id}_chains.jsonl"
            with open(chains_path, "w") as f:
                for chain in self.chain_data:
                    f.write(json.dumps(chain, default=str) + "\n")

        # VOI comparison metrics
        if self.voi_comparison_data:
            voi_path = output_dir / f"{self.variant_id}_voi.jsonl"
            with open(voi_path, "w") as f:
                for voi in self.voi_comparison_data:
                    f.write(json.dumps(voi, default=str) + "\n")

        print(f"✅ Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Mock V7 evaluation with non-myopic VOI features"
    )
    parser.add_argument(
        "--config", required=True, help="V7 evaluation configuration file"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for results"
    )
    parser.add_argument(
        "--floors", type=int, default=400, help="Number of floors to evaluate"
    )
    parser.add_argument(
        "--noise-mix", default="none=0.34,mild=0.33,heavy=0.33", help="Noise regime mix"
    )
    parser.add_argument(
        "--latent-shift-prob", type=float, default=0.10, help="Latent shift probability"
    )
    parser.add_argument(
        "--two-step-labels", help="Path to V7 two-step labels (for realism)"
    )
    parser.add_argument(
        "--v7-mode", action="store_true", help="Enable V7-specific features"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Run evaluation
    evaluator = MockV7Evaluator(config)
    metrics = evaluator.run_evaluation(args.floors)

    # Save results
    evaluator.save_results(metrics, args.output_dir)

    # Print summary
    print("\n📊 V7 Mock Evaluation Complete:")
    print(f"   Variant: {metrics['variant_id']}")
    print(f"   Utility: {metrics['utility']:.4f}")
    print(f"   Success: {metrics['overall_success']:.3f}")
    print(f"   Chain Usage: {metrics['chain_usage_rate']:.3f}")
    print(f"   Chain Efficiency: {metrics['avg_chain_efficiency']:.4f}")
    print(f"   p95 Latency: {metrics['p95_latency_ms']:.1f}ms")
    print(f"   VOI 2-step Usage: {metrics['two_step_voi_usage_rate']:.3f}")


if __name__ == "__main__":
    main()
