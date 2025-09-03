#!/usr/bin/env python3
"""
V7 Two-Step Epistemic Data Generation

Generates training data for non-myopic VOI models by computing ground-truth 2-step epistemic trees.
For each state, enumerates all possible probe sequences up to depth 2 and computes:
- VOI^(1): Myopic value of information for single probes
- VOI^(2): Non-myopic value of information for 2-step probe sequences
- Entropy curves and posterior rollouts for each sequence

This teacher data enables training surrogate models to predict VOI^(2) efficiently.
"""

import argparse
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class EpistemicProposal:
    """Single epistemic proposal with metadata."""

    type: str  # uncertainty, goal_sensitive, constraint_unlock, decoy_filter
    target: str  # What this proposal is probing
    cost_time: float  # Time cost in seconds
    cost_energy: float  # Energy cost
    cost_dollar: float  # Dollar cost
    entropy_before: float  # State entropy before this probe
    complexity: int  # Complexity score for proposal selection


@dataclass
class EpistemicOutcome:
    """Outcome of executing an epistemic probe."""

    probe_id: str
    posterior_entropy: float
    belief_shift_kl: float  # KL divergence from prior
    information_gain: float  # Entropy reduction
    downstream_actions: List[Dict[str, Any]]  # Available actions after this probe
    world_model_updates: Dict[str, Any]  # Updates to world model


@dataclass
class TwoStepTree:
    """Complete 2-step epistemic tree with all outcomes."""

    root_state: Dict[str, Any]
    first_probes: List[EpistemicProposal]
    outcomes_1step: Dict[str, EpistemicOutcome]  # probe_id -> outcome
    second_probes: Dict[str, List[EpistemicProposal]]  # after_probe_id -> proposals
    outcomes_2step: Dict[
        Tuple[str, str], EpistemicOutcome
    ]  # (probe1, probe2) -> outcome
    voi_1step: Dict[str, float]  # probe_id -> VOI^(1)
    voi_2step: Dict[Tuple[str, str], float]  # (probe1, probe2) -> VOI^(2)
    optimal_1step: str  # Best single probe
    optimal_2step: Tuple[str, str]  # Best 2-step sequence


class TwoStepTeacher:
    """Ground truth teacher that generates optimal 2-step epistemic sequences."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.two_step_config = config.get("two_step", {})
        self.max_depth = self.two_step_config.get("max_depth", 2)
        self.branch_limit = self.two_step_config.get("branch_limit", 8)
        self.discount_factor = self.two_step_config.get("discount_factor", 0.95)
        self.enumeration_timeout = (
            self.two_step_config.get("enumeration_timeout_ms", 100) / 1000.0
        )

        # Quality filters
        self.quality_filters = config.get("quality_filters", {})
        self.min_voi_diff = self.quality_filters.get("min_voi_difference", 0.01)
        self.max_entropy_thresh = self.quality_filters.get("max_entropy_threshold", 2.5)
        self.min_proposal_diversity = self.quality_filters.get(
            "min_proposal_diversity", 2
        )

    def generate_epistemic_proposals(
        self, state: Dict[str, Any]
    ) -> List[EpistemicProposal]:
        """Generate epistemic proposals for current state."""
        proposals = []

        # Mock proposal generation (in real implementation, this would use the actual epistemic generator)
        proposal_types = ["uncertainty", "goal_sensitive", "constraint_unlock"]

        for i, ptype in enumerate(proposal_types):
            # Generate diverse proposals of different types
            for variant in range(2):  # 2 variants per type
                proposal = EpistemicProposal(
                    type=ptype,
                    target=f"{ptype}_{variant}",
                    cost_time=np.random.uniform(0.1, 0.5),
                    cost_energy=np.random.uniform(0.05, 0.2),
                    cost_dollar=np.random.uniform(0.01, 0.1),
                    entropy_before=state.get("entropy", 1.5),
                    complexity=i + variant + 1,
                )
                proposals.append(proposal)

        # Filter to branch limit
        proposals = sorted(proposals, key=lambda p: -p.entropy_before)[
            : self.branch_limit
        ]
        return proposals

    def simulate_probe_outcome(
        self, state: Dict[str, Any], probe: EpistemicProposal
    ) -> EpistemicOutcome:
        """Simulate the outcome of executing an epistemic probe."""
        # Mock outcome simulation (in real implementation, this would run the actual epistemic)

        # Information gain depends on probe type and state entropy
        if probe.type == "uncertainty":
            info_gain = min(probe.entropy_before * 0.6, 1.2)
        elif probe.type == "goal_sensitive":
            info_gain = min(probe.entropy_before * 0.4, 0.8)
        else:  # constraint_unlock
            info_gain = min(probe.entropy_before * 0.7, 1.0)

        # Add noise to make it realistic
        info_gain *= np.random.uniform(0.7, 1.3)
        info_gain = max(0.01, info_gain)  # Ensure positive

        posterior_entropy = max(0.1, probe.entropy_before - info_gain)
        belief_shift_kl = info_gain * 0.8  # Approximate KL divergence

        # Generate mock downstream actions
        num_actions = max(2, int(3 * np.exp(-posterior_entropy)))
        downstream_actions = []
        for i in range(num_actions):
            action = {
                "type": f"action_{i}",
                "expected_reward": np.random.uniform(0.2, 0.8),
                "confidence": np.random.uniform(0.6, 0.95),
                "cost": np.random.uniform(0.05, 0.2),
            }
            downstream_actions.append(action)

        outcome = EpistemicOutcome(
            probe_id=f"{probe.type}_{probe.target}",
            posterior_entropy=posterior_entropy,
            belief_shift_kl=belief_shift_kl,
            information_gain=info_gain,
            downstream_actions=downstream_actions,
            world_model_updates={
                "entropy_reduction": info_gain,
                "probe_type": probe.type,
            },
        )

        return outcome

    def compute_voi_1step(
        self, state: Dict[str, Any], probe: EpistemicProposal, outcome: EpistemicOutcome
    ) -> float:
        """Compute single-step VOI for a probe."""
        # Expected improvement in best action value after probe
        best_action_before = max(
            [
                a.get("expected_reward", 0.0)
                for a in state.get("available_actions", [{"expected_reward": 0.5}])
            ]
        )
        best_action_after = max(
            [a.get("expected_reward", 0.0) for a in outcome.downstream_actions]
        )

        reward_improvement = best_action_after - best_action_before
        total_cost = probe.cost_time + probe.cost_energy + probe.cost_dollar

        voi = reward_improvement / max(total_cost, 1e-6)  # Avoid division by zero
        return max(0.0, voi)

    def compute_voi_2step(
        self,
        state: Dict[str, Any],
        probe1: EpistemicProposal,
        probe2: EpistemicProposal,
        outcome1: EpistemicOutcome,
        outcome2: EpistemicOutcome,
    ) -> float:
        """Compute 2-step VOI for a probe sequence."""
        # Expected improvement after full sequence
        best_action_before = max(
            [
                a.get("expected_reward", 0.0)
                for a in state.get("available_actions", [{"expected_reward": 0.5}])
            ]
        )
        best_action_after = max(
            [a.get("expected_reward", 0.0) for a in outcome2.downstream_actions]
        )

        reward_improvement = best_action_after - best_action_before
        total_cost = (
            probe1.cost_time
            + probe1.cost_energy
            + probe1.cost_dollar
            + probe2.cost_time
            + probe2.cost_energy
            + probe2.cost_dollar
        )

        # Apply discounting for second step
        voi = (reward_improvement * self.discount_factor) / max(total_cost, 1e-6)
        return max(0.0, voi)

    def enumerate_2step_tree(self, state: Dict[str, Any]) -> Optional[TwoStepTree]:
        """Enumerate complete 2-step epistemic tree for a state."""
        start_time = time.time()

        try:
            # Generate first-level proposals
            first_probes = self.generate_epistemic_proposals(state)
            if len(first_probes) < self.min_proposal_diversity:
                return None

            # Check timeout
            if time.time() - start_time > self.enumeration_timeout:
                logger.warning("Timeout during first-level proposal generation")
                return None

            # Simulate outcomes for first-level probes
            outcomes_1step = {}
            voi_1step = {}

            for probe in first_probes:
                outcome = self.simulate_probe_outcome(state, probe)
                outcomes_1step[outcome.probe_id] = outcome
                voi_1step[outcome.probe_id] = self.compute_voi_1step(
                    state, probe, outcome
                )

            # Generate second-level proposals for each first-level outcome
            second_probes = {}
            outcomes_2step = {}
            voi_2step = {}

            for probe1 in first_probes:
                if time.time() - start_time > self.enumeration_timeout:
                    logger.warning("Timeout during second-level enumeration")
                    break

                outcome1 = outcomes_1step[f"{probe1.type}_{probe1.target}"]

                # Create state after first probe for second-level planning
                state_after_probe1 = state.copy()
                state_after_probe1["entropy"] = outcome1.posterior_entropy
                state_after_probe1["available_actions"] = outcome1.downstream_actions

                # Generate second-level proposals
                second_level_proposals = self.generate_epistemic_proposals(
                    state_after_probe1
                )
                second_probes[outcome1.probe_id] = second_level_proposals

                # Simulate second-level outcomes
                for probe2 in second_level_proposals:
                    if time.time() - start_time > self.enumeration_timeout:
                        break

                    outcome2 = self.simulate_probe_outcome(state_after_probe1, probe2)
                    sequence_key = (outcome1.probe_id, outcome2.probe_id)
                    outcomes_2step[sequence_key] = outcome2
                    voi_2step[sequence_key] = self.compute_voi_2step(
                        state, probe1, probe2, outcome1, outcome2
                    )

            # Find optimal sequences
            optimal_1step = max(voi_1step.keys(), key=lambda k: voi_1step[k])
            optimal_2step = (
                max(voi_2step.keys(), key=lambda k: voi_2step[k])
                if voi_2step
                else (optimal_1step, "")
            )

            tree = TwoStepTree(
                root_state=state,
                first_probes=first_probes,
                outcomes_1step=outcomes_1step,
                second_probes=second_probes,
                outcomes_2step=outcomes_2step,
                voi_1step=voi_1step,
                voi_2step=voi_2step,
                optimal_1step=optimal_1step,
                optimal_2step=optimal_2step,
            )

            return tree

        except Exception as e:
            logger.error(f"Error enumerating 2-step tree: {e}")
            return None

    def should_include_example(self, tree: TwoStepTree) -> bool:
        """Apply quality filters to determine if tree should be included in training data."""
        # Check entropy threshold
        if tree.root_state.get("entropy", 0.0) > self.max_entropy_thresh:
            return False

        # Check VOI difference threshold
        best_1step_voi = max(tree.voi_1step.values()) if tree.voi_1step else 0.0
        best_2step_voi = max(tree.voi_2step.values()) if tree.voi_2step else 0.0

        if best_2step_voi - best_1step_voi < self.min_voi_diff:
            return False

        # Check proposal diversity
        probe_types = set([p.type for p in tree.first_probes])
        if len(probe_types) < self.min_proposal_diversity:
            return False

        # Check valid chains requirement
        if self.quality_filters.get("require_valid_chains", False):
            if not tree.voi_2step or len(tree.voi_2step) == 0:
                return False

        return True


class V7DataGenerator:
    """Main data generator for V7 two-step epistemic training data."""

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.teacher = TwoStepTeacher(self.config)
        self.output_dir = Path(self.config["outputs"]["labels_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize counters
        self.stats = {
            "total_states": 0,
            "valid_trees": 0,
            "filtered_out": 0,
            "timeouts": 0,
            "examples_written": 0,
        }

    def generate_mock_floor_states(
        self, template: str, num_floors: int
    ) -> List[Dict[str, Any]]:
        """Generate mock floor states for data generation."""
        states = []

        for floor_idx in range(num_floors):
            # Generate mock state based on template
            base_entropy = {
                "numeric": np.random.uniform(1.0, 2.0),
                "symbolic": np.random.uniform(1.5, 2.5),
                "blocks": np.random.uniform(1.2, 2.2),
                "combo": np.random.uniform(1.8, 2.8),
            }[template]

            # Add noise
            entropy = base_entropy * np.random.uniform(0.8, 1.2)

            # Generate available actions
            num_actions = max(2, int(np.random.poisson(4)))
            available_actions = []
            for i in range(num_actions):
                action = {
                    "type": f"action_{i}",
                    "expected_reward": np.random.uniform(0.1, 0.9),
                    "confidence": np.random.uniform(0.5, 0.9),
                    "cost": np.random.uniform(0.02, 0.15),
                }
                available_actions.append(action)

            state = {
                "template": template,
                "floor_id": f"{template}_floor_{floor_idx}",
                "step_id": f"step_{np.random.randint(1, 8)}",
                "entropy": entropy,
                "available_actions": available_actions,
                "puzzle_state": {
                    "complexity": np.random.uniform(0.3, 0.9),
                    "solved_puzzles": np.random.randint(0, 5),
                    "remaining_puzzles": np.random.randint(1, 6),
                },
                "timestamp": time.time(),
            }
            states.append(state)

        return states

    def save_training_example(self, tree: TwoStepTree, filepath: Path):
        """Save a single training example to JSONL format."""
        # Convert tree to serializable format
        example = {
            "root_state": tree.root_state,
            "proposals_1step": [asdict(p) for p in tree.first_probes],
            "voi_1step": tree.voi_1step,
            "voi_2step": {f"{k[0]}_{k[1]}": v for k, v in tree.voi_2step.items()},
            "optimal_1step": tree.optimal_1step,
            "optimal_2step": f"{tree.optimal_2step[0]}_{tree.optimal_2step[1]}"
            if tree.optimal_2step[1]
            else tree.optimal_2step[0],
            "comparison_metrics": {
                "best_voi_1step": max(tree.voi_1step.values())
                if tree.voi_1step
                else 0.0,
                "best_voi_2step": max(tree.voi_2step.values())
                if tree.voi_2step
                else 0.0,
                "voi_improvement": (
                    max(tree.voi_2step.values()) - max(tree.voi_1step.values())
                )
                if (tree.voi_2step and tree.voi_1step)
                else 0.0,
            },
            "metadata": {
                "template": tree.root_state.get("template", "unknown"),
                "entropy": tree.root_state.get("entropy", 0.0),
                "num_first_probes": len(tree.first_probes),
                "num_2step_sequences": len(tree.voi_2step),
                "generation_timestamp": time.time(),
            },
        }

        # Append to JSONL file
        with open(filepath, "a") as f:
            f.write(json.dumps(example) + "\n")

        self.stats["examples_written"] += 1

    def generate_template_data(self, template: str) -> int:
        """Generate training data for one template."""
        logger.info(f"🎯 Generating V7 data for template: {template}")

        floors_per_template = self.config["generation"]["floors_per_template"]
        states = self.generate_mock_floor_states(template, floors_per_template)

        output_file = self.output_dir / f"{template}_two_step_labels.jsonl"

        # Clear existing file
        if output_file.exists():
            output_file.unlink()

        valid_examples = 0

        for i, state in enumerate(states):
            if i % 50 == 0:
                logger.info(f"   Processing state {i + 1}/{len(states)} for {template}")

            self.stats["total_states"] += 1

            # Generate 2-step tree
            tree = self.teacher.enumerate_2step_tree(state)

            if tree is None:
                self.stats["timeouts"] += 1
                continue

            self.stats["valid_trees"] += 1

            # Apply quality filters
            if not self.teacher.should_include_example(tree):
                self.stats["filtered_out"] += 1
                continue

            # Save training example
            self.save_training_example(tree, output_file)
            valid_examples += 1

        logger.info(f"   ✅ Generated {valid_examples} valid examples for {template}")
        return valid_examples

    def generate_all_data(self) -> Dict[str, Any]:
        """Generate complete V7 training dataset."""
        logger.info("🚀 Starting V7 Two-Step Epistemic Data Generation")
        logger.info(f"{'=' * 60}")

        start_time = time.time()
        templates = self.config["generation"]["templates"]

        template_results = {}
        total_examples = 0

        for template in templates:
            examples_count = self.generate_template_data(template)
            template_results[template] = examples_count
            total_examples += examples_count

        # Generate summary statistics
        duration = time.time() - start_time

        summary = {
            "generation_config": self.config,
            "template_results": template_results,
            "total_examples": total_examples,
            "statistics": self.stats,
            "generation_time_seconds": duration,
            "examples_per_second": total_examples / duration if duration > 0 else 0,
            "quality_metrics": {
                "valid_tree_rate": self.stats["valid_trees"]
                / max(self.stats["total_states"], 1),
                "inclusion_rate": self.stats["examples_written"]
                / max(self.stats["valid_trees"], 1),
                "timeout_rate": self.stats["timeouts"]
                / max(self.stats["total_states"], 1),
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        # Save summary
        summary_path = self.output_dir / "generation_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Save metadata for matrix runner
        metadata_path = self.output_dir / "dataset_metadata.json"
        metadata = {
            "version": "V7_two_step",
            "files": [f"{template}_two_step_labels.jsonl" for template in templates],
            "total_examples": total_examples,
            "generation_date": time.strftime("%Y-%m-%d"),
            "ready_for_training": total_examples
            >= 1000,  # Minimum threshold for training
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return summary

    def print_generation_summary(self, summary: Dict[str, Any]):
        """Print human-readable generation summary."""
        logger.info("\n🎯 V7 DATA GENERATION COMPLETE")
        logger.info(f"{'=' * 60}")
        logger.info(f"Total examples generated: {summary['total_examples']}")
        logger.info(f"Generation time: {summary['generation_time_seconds']:.1f}s")
        logger.info(f"Rate: {summary['examples_per_second']:.1f} examples/sec")

        logger.info("\n📊 TEMPLATE BREAKDOWN:")
        for template, count in summary["template_results"].items():
            logger.info(f"   {template}: {count} examples")

        stats = summary["statistics"]
        logger.info("\n📈 QUALITY METRICS:")
        logger.info(f"   Total states processed: {stats['total_states']}")
        logger.info(f"   Valid trees generated: {stats['valid_trees']}")
        logger.info(f"   Examples written: {stats['examples_written']}")
        logger.info(f"   Filtered out: {stats['filtered_out']}")
        logger.info(f"   Timeouts: {stats['timeouts']}")

        quality = summary["quality_metrics"]
        logger.info("\n✨ EFFICIENCY STATS:")
        logger.info(f"   Valid tree rate: {quality['valid_tree_rate']:.3f}")
        logger.info(f"   Inclusion rate: {quality['inclusion_rate']:.3f}")
        logger.info(f"   Timeout rate: {quality['timeout_rate']:.3f}")

        if summary["total_examples"] >= 1000:
            logger.info("\n🚀 READY FOR V7 TRAINING")
        else:
            logger.info("\n⚠️  INSUFFICIENT DATA: Need ≥1000 examples for training")


def main():
    parser = argparse.ArgumentParser(
        description="Generate V7 two-step epistemic training data"
    )
    parser.add_argument(
        "--config", required=True, help="Path to V7 data generation config"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Generate training data
    generator = V7DataGenerator(args.config)
    summary = generator.generate_all_data()
    generator.print_generation_summary(summary)

    logger.info(f"\n✅ V7 data generation complete! Output: {generator.output_dir}")

    # Exit with appropriate code
    if summary["total_examples"] >= 1000:
        logger.info("🚀 Ready for V7 matrix training")
        exit(0)
    else:
        logger.info("❌ Insufficient data generated")
        exit(1)


if __name__ == "__main__":
    main()
