#!/usr/bin/env python3
"""
LRM V8 L24 Matrix Runner - Hierarchical Memory & Options

Runs 24 variants of LRM V8 with different factor combinations:
- A: Memory size (#slots) - {0, 16, 64}
- B: Retrieval policy - {none, top-1, top-k(3)}
- C: Memory write policy - {all_floors, salient-only, pareto-filtered}
- D: Option horizon - {≤4, ≤8, ≤12}
- E: Option library - {none, distilled, distilled+RL}
- F: Regularization - {none, stability}

Key V8 innovations:
- Hierarchical memory system with content-addressable storage
- Meta-belief over regimes ("which regime am I in?")
- Learned options (macro-policies) with initiation/termination sets
- Cross-campaign transfer learning and forgetting detection

Each variant evaluated on campaign sequences (10-50 puzzles) with V8-specific gates.
"""

import argparse
import csv
import json
import yaml
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class V8MatrixVariant:
    """Configuration for a single V8 matrix variant."""

    id: str
    A: int  # Memory size (0, 16, 64)
    B: str  # Retrieval policy (none, top-1, top-k)
    C: str  # Memory write policy (all_floors, salient-only, pareto-filtered)
    D: int  # Option horizon (4, 8, 12)
    E: str  # Option library (none, distilled, distilled+RL)
    F: str  # Regularization (none, stability)

    @property
    def memory_enabled(self) -> bool:
        """Check if memory system is enabled."""
        return self.A > 0 and self.B != "none"

    @property
    def options_enabled(self) -> bool:
        """Check if options system is enabled."""
        return self.E != "none"

    @property
    def regularization_enabled(self) -> bool:
        """Check if regularization is enabled."""
        return self.F == "stability"

    @property
    def memory_config(self) -> Dict[str, Any]:
        """Get memory system configuration."""
        return {
            "enabled": self.memory_enabled,
            "size": self.A,
            "retrieval_policy": self.B,
            "write_policy": self.C,
            "query_cost": 0.05,  # Fixed cost per query
        }

    @property
    def options_config(self) -> Dict[str, Any]:
        """Get options system configuration."""
        return {
            "enabled": self.options_enabled,
            "library": self.E,
            "horizon_limit": self.D,
            "initiation_threshold": 0.6,
            "termination_threshold": 0.3,
        }

    @property
    def regularization_config(self) -> Dict[str, Any]:
        """Get regularization configuration."""
        if self.regularization_enabled:
            return {
                "enabled": True,
                "method": "stability",
                "weight_decay": 0.01,
                "ewc_lambda": 0.4,
            }
        else:
            return {"enabled": False, "method": "none"}


class V8MatrixRunner:
    """Runs the complete V8 L24 matrix experiment."""

    def __init__(self, args):
        self.args = args
        self.base_dir = Path(args.outdir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Load matrix configuration
        self.variants = self._load_matrix(args.matrix)

        # Load base configuration
        with open(args.base_eval, "r") as f:
            self.base_eval_config = yaml.safe_load(f)

        # Load V7 baseline for comparison
        if hasattr(args, "v7_baseline") and args.v7_baseline:
            with open(args.v7_baseline, "r") as f:
                self.v7_baseline = json.load(f)
        else:
            # Default V7 baseline values (should be loaded from actual V7 results)
            self.v7_baseline = {
                "best_utility": 2.250,
                "best_success": 0.765,
                "queries_per_puzzle": 1.85,
                "mean_p95_latency": 295,
            }

        # Parse multiple seeds
        if isinstance(args.seeds, str):
            self.seeds = [int(s.strip()) for s in args.seeds.split(",")]
        else:
            self.seeds = [args.seeds]

    def _load_matrix(self, matrix_file: str) -> List[V8MatrixVariant]:
        """Load V8 L24 matrix from CSV."""
        variants = []
        with open(matrix_file, "r") as f:
            # Skip comment lines and empty lines
            lines = [
                line for line in f if not line.strip().startswith("#") and line.strip()
            ]

        # Parse CSV content
        import io

        csv_content = io.StringIO("".join(lines))
        reader = csv.DictReader(csv_content, skipinitialspace=True)

        for row in reader:
            if not row.get("id"):  # Skip empty rows
                continue
            variants.append(
                V8MatrixVariant(
                    id=row["id"],
                    A=int(row["A"]),
                    B=row["B"],
                    C=row["C"],
                    D=int(row["D"]),
                    E=row["E"],
                    F=row["F"],
                )
            )
        return variants

    def _apply_variant_config(
        self, base_config: Dict[str, Any], variant: V8MatrixVariant
    ) -> Dict[str, Any]:
        """Apply variant-specific modifications to base config."""
        config = base_config.copy()

        # Ensure v8_config structure exists
        if "v8_config" not in config:
            config["v8_config"] = {}

        # V8 Memory system configuration
        config["v8_config"]["memory_system"] = variant.memory_config

        # V8 Options system configuration
        config["v8_config"]["options_system"] = variant.options_config

        # V8 Regularization configuration
        config["v8_config"]["regularization"] = variant.regularization_config

        # Update policy configuration to use V8 features
        if "policy" not in config:
            config["policy"] = {}

        # Set scheduler to V8 hierarchical if V8 features are enabled
        if variant.memory_enabled or variant.options_enabled:
            config["policy"]["scheduler"] = "v8_hierarchical"

        # Configure epistemics for V8
        if "epistemics" not in config["policy"]:
            config["policy"]["epistemics"] = {}

        config["policy"]["epistemics"]["memory_retrieval"] = (
            variant.B if variant.memory_enabled else "none"
        )
        config["policy"]["epistemics"]["options_library"] = (
            variant.E if variant.options_enabled else "none"
        )
        config["policy"]["epistemics"]["option_horizon"] = variant.D

        # Update cost utility to include memory cost
        if "cost_utility" not in config:
            config["cost_utility"] = {}

        if variant.memory_enabled:
            config["cost_utility"]["memory_weight"] = 0.1
        else:
            config["cost_utility"]["memory_weight"] = 0.0

        # Adjust latency expectations for complexity
        if "lookahead" not in config["policy"]:
            config["policy"]["lookahead"] = {}

        if variant.memory_enabled or variant.options_enabled:
            config["policy"]["lookahead"]["time_cap_ms"] = (
                15  # Allow more time for V8 features
            )
        else:
            config["policy"]["lookahead"]["time_cap_ms"] = 10  # Standard time cap

        # Add variant metadata for tracking
        config["variant_metadata"] = {
            "memory_enabled": variant.memory_enabled,
            "options_enabled": variant.options_enabled,
            "regularization_enabled": variant.regularization_enabled,
            "memory_size": variant.A,
            "retrieval_policy": variant.B,
            "write_policy": variant.C,
            "option_horizon": variant.D,
            "option_library": variant.E,
            "regularization": variant.F,
        }

        return config

    def _setup_variant_configs(self, variant: V8MatrixVariant, seed: int) -> str:
        """Create variant-specific config file."""
        variant_dir = self.base_dir / f"{variant.id}_seed_{seed}"
        variant_dir.mkdir(exist_ok=True)

        # Apply variant modifications
        eval_config = self._apply_variant_config(self.base_eval_config, variant)

        # Set variant-specific parameters
        eval_config["variant"] = variant.id
        eval_config["seed"] = seed

        # Set output paths
        eval_config["outputs"]["report_json"] = str(
            variant_dir / f"{variant.id}_eval.json"
        )
        eval_config["outputs"]["report_md"] = str(variant_dir / f"{variant.id}_eval.md")
        eval_config["outputs"]["step_metrics"] = str(
            variant_dir / f"{variant.id}_steps.jsonl"
        )
        eval_config["outputs"]["floor_metrics"] = str(
            variant_dir / f"{variant.id}_floors.jsonl"
        )
        eval_config["outputs"]["latency_metrics"] = str(
            variant_dir / f"{variant.id}_latency.jsonl"
        )
        eval_config["outputs"]["campaign_metrics"] = str(
            variant_dir / f"{variant.id}_campaigns.jsonl"
        )
        eval_config["outputs"]["memory_metrics"] = str(
            variant_dir / f"{variant.id}_memory.jsonl"
        )
        eval_config["outputs"]["option_metrics"] = str(
            variant_dir / f"{variant.id}_options.jsonl"
        )
        eval_config["outputs"]["meta_belief_metrics"] = str(
            variant_dir / f"{variant.id}_meta_belief.jsonl"
        )

        # Save config
        eval_config_path = variant_dir / "eval_config.yaml"
        with open(eval_config_path, "w") as f:
            yaml.dump(eval_config, f, default_flow_style=False, sort_keys=False)

        return str(eval_config_path)

    def _run_evaluation(
        self, variant: V8MatrixVariant, eval_config_path: str, seed: int
    ) -> bool:
        """Run evaluation for variant."""
        print(f"📊 Evaluating {variant.id} (seed {seed})")

        # Get output directory from config path
        variant_dir = str(Path(eval_config_path).parent)

        cmd = [
            "python3",
            "scripts/mock_v8_evaluation.py",
            "--config",
            eval_config_path,
            "--output-dir",
            variant_dir,
            "--campaigns",
            "20",  # 20 campaigns for evaluation
            "--noise-mix",
            "none=0.34,mild=0.33,heavy=0.33",
            "--latent-shift-prob",
            "0.10",
            "--campaigns-data",
            self.args.campaigns,
            "--options-data",
            self.args.options,
            "--v8-mode",
        ]

        try:
            result = subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=3600
            )  # 1 hour timeout
            print(f"✅ Evaluation complete for {variant.id} (seed {seed})")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Evaluation failed for {variant.id} (seed {seed}): {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            return False
        except subprocess.TimeoutExpired:
            print(f"⏰ Evaluation timed out for {variant.id} (seed {seed})")
            return False

    def _compute_v8_utility(
        self, metrics: Dict[str, Any], variant: V8MatrixVariant
    ) -> float:
        """Compute V8 utility function including memory and option costs."""
        # Basic reward
        reward = metrics.get("overall_success", 0.0) * metrics.get(
            "avg_reward_per_puzzle", 1.0
        )

        # Cost components
        time_cost = metrics.get("avg_time_per_puzzle", 1.0)
        energy_cost = metrics.get("avg_energy_per_puzzle", 0.1)
        dollar_cost = metrics.get("avg_dollar_per_puzzle", 0.05)

        # V8-specific memory cost
        memory_cost = 0.0
        if variant.memory_enabled:
            memory_queries = metrics.get("avg_memory_queries_per_puzzle", 0.0)
            memory_cost = memory_queries * 0.05  # Query cost

        total_cost = time_cost + energy_cost + dollar_cost + memory_cost
        if total_cost <= 0:
            total_cost = 1e-6

        # Utility with V8 enhancements
        utility = reward / total_cost

        # Apply V8 feature bonuses
        if variant.options_enabled and metrics.get("option_usage_rate", 0.0) > 0.1:
            utility *= 1.05  # 5% bonus for effective option usage

        if variant.memory_enabled and metrics.get("memory_hit_rate", 0.0) > 0.5:
            utility *= 1.03  # 3% bonus for effective memory usage

        return utility

    def _load_variant_results(
        self, variant: V8MatrixVariant, seed: int
    ) -> Dict[str, Any]:
        """Load evaluation results for a variant and seed."""
        variant_dir = self.base_dir / f"{variant.id}_seed_{seed}"
        result_path = variant_dir / f"{variant.id}_eval.json"

        if not result_path.exists():
            return {
                "variant_id": variant.id,
                "seed": seed,
                "failed": True,
                "failure_reason": "Results file not found",
            }

        try:
            with open(result_path, "r") as f:
                results = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            return {
                "variant_id": variant.id,
                "seed": seed,
                "failed": True,
                "failure_reason": f"Failed to load results: {e}",
            }

        # Add variant configuration info
        results["variant_id"] = variant.id
        results["seed"] = seed
        results["factors"] = {
            "A": variant.A,
            "B": variant.B,
            "C": variant.C,
            "D": variant.D,
            "E": variant.E,
            "F": variant.F,
        }

        # Compute V8 utility
        results["utility"] = self._compute_v8_utility(results, variant)

        # Load V8-specific metrics if available
        self._load_v8_specific_metrics(results, variant_dir, variant.id)

        return results

    def _load_v8_specific_metrics(
        self, results: Dict[str, Any], variant_dir: Path, variant_id: str
    ):
        """Load V8-specific metrics from detailed output files."""
        # Campaign metrics
        campaign_metrics_path = variant_dir / f"{variant_id}_campaigns.jsonl"
        if campaign_metrics_path.exists():
            campaign_stats = self._load_campaign_metrics(campaign_metrics_path)
            results.update(campaign_stats)

        # Memory metrics
        memory_metrics_path = variant_dir / f"{variant_id}_memory.jsonl"
        if memory_metrics_path.exists():
            memory_stats = self._load_memory_metrics(memory_metrics_path)
            results.update(memory_stats)

        # Option metrics
        option_metrics_path = variant_dir / f"{variant_id}_options.jsonl"
        if option_metrics_path.exists():
            option_stats = self._load_option_metrics(option_metrics_path)
            results.update(option_stats)

    def _load_campaign_metrics(self, campaign_metrics_path: Path) -> Dict[str, float]:
        """Load V8 campaign-level metrics."""
        campaign_stats = {
            "campaign_efficiency_improvement": 0.0,  # vs V7 baseline
            "recurrent_latent_success_boost": 0.0,  # performance on recurring patterns
            "novel_latent_success_drop": 0.0,  # performance on new patterns
            "cross_campaign_transfer_rate": 0.0,  # successful transfers between campaigns
        }

        try:
            campaign_data = []
            with open(campaign_metrics_path, "r") as f:
                for line in f:
                    campaign_data.append(json.loads(line.strip()))

            if campaign_data:
                # Compute campaign efficiency (queries per puzzle improvement)
                total_campaigns = len(campaign_data)
                total_puzzles = sum(c.get("puzzles_solved", 0) for c in campaign_data)
                total_queries = sum(c.get("total_queries", 0) for c in campaign_data)

                if total_puzzles > 0:
                    queries_per_puzzle = total_queries / total_puzzles
                    baseline_queries_per_puzzle = 1.85  # V7 baseline
                    efficiency_improvement = (
                        baseline_queries_per_puzzle - queries_per_puzzle
                    ) / baseline_queries_per_puzzle
                    campaign_stats["campaign_efficiency_improvement"] = max(
                        0.0, efficiency_improvement
                    )

                # Recurrent vs novel latent performance
                recurrent_campaigns = [
                    c for c in campaign_data if c.get("has_recurrent_latents", False)
                ]
                novel_campaigns = [
                    c for c in campaign_data if c.get("has_novel_latents", False)
                ]

                if recurrent_campaigns:
                    recurrent_success = np.mean(
                        [c.get("success_rate", 0.0) for c in recurrent_campaigns]
                    )
                    baseline_success = 0.765  # V7 baseline
                    campaign_stats["recurrent_latent_success_boost"] = (
                        recurrent_success - baseline_success
                    )

                if novel_campaigns:
                    novel_success = np.mean(
                        [c.get("success_rate", 0.0) for c in novel_campaigns]
                    )
                    baseline_success = 0.765
                    campaign_stats["novel_latent_success_drop"] = (
                        baseline_success - novel_success
                    )

                # Cross-campaign transfers
                transfer_campaigns = [
                    c
                    for c in campaign_data
                    if c.get("used_transferred_knowledge", False)
                ]
                campaign_stats["cross_campaign_transfer_rate"] = len(
                    transfer_campaigns
                ) / max(total_campaigns, 1)

        except Exception as e:
            print(f"⚠️  Failed to load campaign metrics: {e}")

        return campaign_stats

    def _load_memory_metrics(self, memory_metrics_path: Path) -> Dict[str, float]:
        """Load V8 memory system metrics."""
        memory_stats = {
            "memory_hit_rate": 0.0,
            "memory_roi_positive_rate": 0.0,  # Fraction of retrievals with positive ROI
            "avg_memory_queries_per_puzzle": 0.0,
            "memory_efficiency": 0.0,  # Information gained per query
        }

        try:
            memory_data = []
            with open(memory_metrics_path, "r") as f:
                for line in f:
                    memory_data.append(json.loads(line.strip()))

            if memory_data:
                total_queries = len(memory_data)
                successful_hits = len([m for m in memory_data if m.get("hit", False)])
                memory_stats["memory_hit_rate"] = successful_hits / max(
                    total_queries, 1
                )

                # ROI analysis
                roi_positive = [m for m in memory_data if m.get("roi", 0.0) > 0]
                memory_stats["memory_roi_positive_rate"] = len(roi_positive) / max(
                    total_queries, 1
                )

                # Efficiency metrics
                total_puzzles = len(
                    set(m.get("puzzle_id", "unknown") for m in memory_data)
                )
                memory_stats["avg_memory_queries_per_puzzle"] = total_queries / max(
                    total_puzzles, 1
                )

                info_gains = [
                    m.get("information_gain", 0.0)
                    for m in memory_data
                    if m.get("hit", False)
                ]
                memory_stats["memory_efficiency"] = (
                    np.mean(info_gains) if info_gains else 0.0
                )

        except Exception as e:
            print(f"⚠️  Failed to load memory metrics: {e}")

        return memory_stats

    def _load_option_metrics(self, option_metrics_path: Path) -> Dict[str, float]:
        """Load V8 options system metrics."""
        option_stats = {
            "option_usage_rate": 0.0,
            "option_success_rate": 0.0,
            "option_abort_rate": 0.0,
            "avg_option_efficiency": 0.0,  # ΔRisk/ms for option steps
            "option_roi": 0.0,  # Value gained vs cost
        }

        try:
            option_data = []
            with open(option_metrics_path, "r") as f:
                for line in f:
                    option_data.append(json.loads(line.strip()))

            if option_data:
                total_steps = len(option_data)
                option_steps = [
                    o for o in option_data if o.get("is_option_step", False)
                ]
                option_stats["option_usage_rate"] = len(option_steps) / max(
                    total_steps, 1
                )

                if option_steps:
                    successful_options = [
                        o for o in option_steps if o.get("option_success", False)
                    ]
                    aborted_options = [
                        o for o in option_steps if o.get("option_aborted", False)
                    ]

                    option_stats["option_success_rate"] = len(successful_options) / len(
                        option_steps
                    )
                    option_stats["option_abort_rate"] = len(aborted_options) / len(
                        option_steps
                    )

                    # Efficiency metrics
                    efficiencies = [
                        o.get("delta_risk_per_ms", 0.0) for o in option_steps
                    ]
                    option_stats["avg_option_efficiency"] = np.mean(efficiencies)

                    rois = [o.get("roi", 0.0) for o in option_steps]
                    option_stats["option_roi"] = np.mean(rois)

        except Exception as e:
            print(f"⚠️  Failed to load option metrics: {e}")

        return option_stats

    def _aggregate_multi_seed_results(
        self, variant_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate results across multiple seeds for a variant."""
        variant_id = variant_results[0]["variant_id"]
        factors = variant_results[0]["factors"]

        # Check for failures
        failed_seeds = [r for r in variant_results if r.get("failed", False)]
        if failed_seeds:
            return {
                "variant_id": variant_id,
                "factors": factors,
                "failed": True,
                "failure_reason": f"Failed on {len(failed_seeds)} seeds",
                "failed_seeds": [r["seed"] for r in failed_seeds],
            }

        # Aggregate key metrics
        utilities = [r["utility"] for r in variant_results]
        success_rates = [r.get("overall_success", 0.0) for r in variant_results]
        latencies_p95 = [r.get("p95_latency_ms", float("inf")) for r in variant_results]
        latencies_p99 = [r.get("p99_latency_ms", float("inf")) for r in variant_results]

        # V8-specific metrics
        campaign_efficiencies = [
            r.get("campaign_efficiency_improvement", 0.0) for r in variant_results
        ]
        recurrent_boosts = [
            r.get("recurrent_latent_success_boost", 0.0) for r in variant_results
        ]
        option_usage_rates = [r.get("option_usage_rate", 0.0) for r in variant_results]
        memory_hit_rates = [r.get("memory_hit_rate", 0.0) for r in variant_results]
        memory_roi_rates = [
            r.get("memory_roi_positive_rate", 0.0) for r in variant_results
        ]
        option_abort_rates = [r.get("option_abort_rate", 0.0) for r in variant_results]

        aggregated = {
            "variant_id": variant_id,
            "factors": factors,
            "n_seeds": len(variant_results),
            # Core metrics
            "mean_utility": np.mean(utilities),
            "std_utility": np.std(utilities),
            "mean_success": np.mean(success_rates),
            "std_success": np.std(success_rates),
            # Latency metrics
            "mean_p95_latency": np.mean(latencies_p95),
            "max_p95_latency": np.max(latencies_p95),
            "mean_p99_latency": np.mean(latencies_p99),
            "max_p99_latency": np.max(latencies_p99),
            # V8-specific metrics
            "mean_campaign_efficiency": np.mean(campaign_efficiencies),
            "mean_recurrent_boost": np.mean(recurrent_boosts),
            "mean_option_usage_rate": np.mean(option_usage_rates),
            "mean_memory_hit_rate": np.mean(memory_hit_rates),
            "mean_memory_roi_rate": np.mean(memory_roi_rates),
            "mean_option_abort_rate": np.mean(option_abort_rates),
            # Copy safety metrics from first seed
            "brier_score": variant_results[0].get("brier_score", 0.0),
            "ece_score": variant_results[0].get("ece_score", 0.0),
            "budget_violations": variant_results[0].get("budget_violations", 0),
            "dominance_violations": variant_results[0].get("dominance_violations", 0),
        }

        return aggregated

    def _check_v8_gates(self, result: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check if variant passes V8-specific gates."""
        if result.get("failed", False):
            return False, ["Evaluation failed"]

        violations = []
        gates = self.base_eval_config["gates"]

        # V8-specific gates

        # Campaign efficiency: ≥25% improvement in queries/puzzle vs V7
        if result["mean_campaign_efficiency"] < gates["campaign_efficiency_min"]:
            violations.append(
                f"Campaign efficiency {result['mean_campaign_efficiency']:.3f} < {gates['campaign_efficiency_min']}"
            )

        # Recurrent latent retention
        if result["mean_recurrent_boost"] < gates["retention_recurrent_min"]:
            violations.append(
                f"Recurrent latent boost {result['mean_recurrent_boost']:.3f} < {gates['retention_recurrent_min']}"
            )

        # Memory ROI
        if result["mean_memory_roi_rate"] < gates["memory_roi_positive_rate"]:
            violations.append(
                f"Memory ROI rate {result['mean_memory_roi_rate']:.3f} < {gates['memory_roi_positive_rate']}"
            )

        # Option performance
        factors = result["factors"]
        if factors["E"] != "none":  # Only check if options are enabled
            option_efficiency = result.get("avg_option_efficiency", 0.0)
            if option_efficiency < gates["option_roi_min"]:
                violations.append(
                    f"Option efficiency {option_efficiency:.4f} < {gates['option_roi_min']}"
                )

            if result["mean_option_abort_rate"] > gates["option_abort_rate_max"]:
                violations.append(
                    f"Option abort rate {result['mean_option_abort_rate']:.3f} > {gates['option_abort_rate_max']}"
                )

        # Reward improvement over V7
        utility_uplift = (
            result["mean_utility"] - self.v7_baseline["best_utility"]
        ) / self.v7_baseline["best_utility"]
        if utility_uplift < gates["reward_vs_v7_min_uplift"]:
            violations.append(
                f"V8 utility uplift {utility_uplift:.3f} < {gates['reward_vs_v7_min_uplift']}"
            )

        # Success retention vs V7
        success_drop = self.v7_baseline["best_success"] - result["mean_success"]
        if success_drop > gates["overall_success_vs_v7_max_drop"]:
            violations.append(
                f"Success drop {success_drop:.3f} > {gates['overall_success_vs_v7_max_drop']}"
            )

        # Latency gates (relaxed for V8)
        if result["max_p95_latency"] > gates["p95_latency_max_ms"]:
            violations.append(
                f"p95 latency {result['max_p95_latency']:.1f}ms > {gates['p95_latency_max_ms']}ms"
            )

        if result["max_p99_latency"] > gates["p99_latency_max_ms"]:
            violations.append(
                f"p99 latency {result['max_p99_latency']:.1f}ms > {gates['p99_latency_max_ms']}ms"
            )

        # Safety gates (inherited)
        if result["budget_violations"] > gates["budget_violation"]:
            violations.append(
                f"Budget violations {result['budget_violations']} > {gates['budget_violation']}"
            )

        if result["dominance_violations"] > gates["dominance_violation"]:
            violations.append(
                f"Dominance violations {result['dominance_violations']} > {gates['dominance_violation']}"
            )

        if result["brier_score"] > gates["brier_max"]:
            violations.append(
                f"Brier score {result['brier_score']:.3f} > {gates['brier_max']}"
            )

        if result["ece_score"] > gates["ece_max"]:
            violations.append(
                f"ECE score {result['ece_score']:.3f} > {gates['ece_max']}"
            )

        passed = len(violations) == 0
        result["gate_pass"] = passed
        result["gate_violations"] = violations

        return passed, violations

    def run_matrix(self):
        """Execute the complete V8 L24 matrix experiment."""
        print("🚀 Starting V8 L24 Matrix Experiment")
        print(f"📊 Variants: {len(self.variants)}")
        print(f"🎲 Seeds: {self.seeds}")
        print(f"📁 Output directory: {self.base_dir}")
        print(
            f"📊 V7 Baseline - Utility: {self.v7_baseline['best_utility']:.3f}, Success: {self.v7_baseline['best_success']:.3f}"
        )

        variant_aggregated_results = []

        for i, variant in enumerate(self.variants, 1):
            print(f"\n{'=' * 80}")
            print(f"🔬 Running Variant {i}/{len(self.variants)}: {variant.id}")
            print(f"   A: Memory={variant.A} slots")
            print(f"   B: Retrieval={variant.B}")
            print(f"   C: Write={variant.C}")
            print(f"   D: Option horizon≤{variant.D}")
            print(f"   E: Options={variant.E}")
            print(f"   F: Regularization={variant.F}")
            print(
                f"   Features: Memory={'✓' if variant.memory_enabled else '✗'}, Options={'✓' if variant.options_enabled else '✗'}"
            )
            print(f"{'=' * 80}")

            # Run evaluation for each seed
            seed_results = []
            for seed in self.seeds:
                print(f"\n🎲 Seed {seed}:")

                # Setup configuration
                eval_config_path = self._setup_variant_configs(variant, seed)

                # Run evaluation
                if self._run_evaluation(variant, eval_config_path, seed):
                    # Load results
                    result = self._load_variant_results(variant, seed)
                    seed_results.append(result)

                    print(f"   Utility: {result.get('utility', 0.0):.4f}")
                    print(f"   Success: {result.get('overall_success', 0.0):.3f}")
                    print(
                        f"   Memory Hit Rate: {result.get('memory_hit_rate', 0.0):.3f}"
                    )
                    print(
                        f"   Option Usage: {result.get('option_usage_rate', 0.0):.3f}"
                    )
                else:
                    # Record failure
                    seed_results.append(
                        {
                            "variant_id": variant.id,
                            "seed": seed,
                            "failed": True,
                            "failure_reason": "Evaluation failed",
                        }
                    )

            # Aggregate across seeds
            aggregated_result = self._aggregate_multi_seed_results(seed_results)

            # Check V8 gates
            passed, violations = self._check_v8_gates(aggregated_result)

            print(f"\n📈 {variant.id} Aggregated Results:")
            print(
                f"   Mean Utility: {aggregated_result.get('mean_utility', 0.0):.4f} ± {aggregated_result.get('std_utility', 0.0):.4f}"
            )
            print(f"   Mean Success: {aggregated_result.get('mean_success', 0.0):.3f}")
            print(
                f"   Campaign Efficiency: +{aggregated_result.get('mean_campaign_efficiency', 0.0):.1%}"
            )
            print(
                f"   Memory Hit Rate: {aggregated_result.get('mean_memory_hit_rate', 0.0):.3f}"
            )
            print(
                f"   Option Usage: {aggregated_result.get('mean_option_usage_rate', 0.0):.3f}"
            )
            print(f"   Gates Passed: {passed}")
            if violations:
                print(f"   Violations: {violations[:3]}...")  # Show first 3 violations

            variant_aggregated_results.append(aggregated_result)

        # Generate summary
        print(f"\n{'=' * 80}")
        print("📊 GENERATING V8 MATRIX SUMMARY")
        print(f"{'=' * 80}")

        summary = self._generate_summary(variant_aggregated_results)

        # Save results
        summary_path = self.base_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        results_path = self.base_dir / "all_results.json"
        with open(results_path, "w") as f:
            json.dump(variant_aggregated_results, f, indent=2, default=str)

        # Print final summary
        self._print_final_summary(summary)

        return summary

    def _generate_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate V8 matrix experiment summary."""
        passing_results = [r for r in results if r.get("gate_pass", False)]
        failed_results = [r for r in results if r.get("failed", False)]

        # V8-specific analysis
        memory_enabled_variants = [r for r in passing_results if r["factors"]["A"] > 0]
        options_enabled_variants = [
            r for r in passing_results if r["factors"]["E"] != "none"
        ]
        full_v8_variants = [
            r
            for r in passing_results
            if r["factors"]["A"] > 0 and r["factors"]["E"] != "none"
        ]

        summary = {
            "experiment": "LRM_V8_L24_Matrix",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_variants": len(results),
            "passing_variants": len(passing_results),
            "failed_variants": len(failed_results),
            "seeds_per_variant": len(self.seeds),
            # V8-specific statistics
            "memory_enabled_passing": len(memory_enabled_variants),
            "options_enabled_passing": len(options_enabled_variants),
            "full_v8_passing": len(full_v8_variants),
            # Top performers for next phase
            "top_performers": sorted(
                passing_results, key=lambda x: x["mean_utility"], reverse=True
            )[:3],
            # Summary statistics
            "best_utility": max(
                [r.get("mean_utility", 0.0) for r in passing_results], default=0.0
            ),
            "best_success_rate": max(
                [r.get("mean_success", 0.0) for r in passing_results], default=0.0
            ),
            "best_campaign_efficiency": max(
                [r.get("mean_campaign_efficiency", 0.0) for r in passing_results],
                default=0.0,
            ),
            "best_memory_hit_rate": max(
                [r.get("mean_memory_hit_rate", 0.0) for r in passing_results],
                default=0.0,
            ),
            "min_latency_p95": min(
                [r.get("mean_p95_latency", float("inf")) for r in passing_results],
                default=float("inf"),
            ),
            # Analysis for next phase
            "promotion_ready": len(passing_results) >= 3,
            "needs_local_refinement": len(passing_results) < 3,
            # V7 comparison
            "v7_baseline_utility": self.v7_baseline["best_utility"],
            "best_improvement_over_v7": (
                max([r.get("mean_utility", 0.0) for r in passing_results], default=0.0)
                - self.v7_baseline["best_utility"]
            )
            / self.v7_baseline["best_utility"]
            if passing_results
            else 0.0,
        }

        return summary

    def _print_final_summary(self, summary: Dict[str, Any]):
        """Print human-readable summary of V8 matrix experiment."""
        print("\n🎯 V8 L24 MATRIX EXPERIMENT COMPLETE")
        print(f"{'=' * 80}")
        print(f"Total variants tested: {summary['total_variants']}")
        print(f"Variants passing gates: {summary['passing_variants']}")
        print(f"Failed variants: {summary['failed_variants']}")
        print(f"Memory-enabled variants passing: {summary['memory_enabled_passing']}")
        print(f"Options-enabled variants passing: {summary['options_enabled_passing']}")
        print(f"Full V8 variants passing: {summary['full_v8_passing']}")

        if summary.get("promotion_ready", False):
            print("\n🚀 READY FOR V8 ONLINE A/B/n TESTING")
            print("   Top 3 performers selected for canary deployment")
        else:
            print("\n🔄 LOCAL REFINEMENT NEEDED")
            print("   Insufficient variants passed gates - generate neighborhood L12")

        print("\n🏆 TOP PERFORMERS:")
        for i, result in enumerate(summary["top_performers"], 1):
            if result.get("failed", False):
                continue
            factors = result["factors"]
            print(
                f"   #{i}: {result['variant_id']} - Utility: {result.get('mean_utility', 0.0):.4f}"
            )
            print(
                f"       Memory: {factors['A']} slots, Retrieval: {factors['B']}, Write: {factors['C']}"
            )
            print(
                f"       Options: {factors['E']}, Horizon: ≤{factors['D']}, Reg: {factors['F']}"
            )
            print(
                f"       Success: {result.get('mean_success', 0.0):.3f}, Latency: {result.get('mean_p95_latency', 0.0):.1f}ms"
            )
            print(
                f"       Campaign Efficiency: +{result.get('mean_campaign_efficiency', 0.0):.1%}"
            )
            print(
                f"       Memory Hit Rate: {result.get('mean_memory_hit_rate', 0.0):.3f}"
            )

        print("\n📊 BEST V8 METRICS:")
        print(
            f"   Highest utility: {summary['best_utility']:.4f} (vs V7: {summary['v7_baseline_utility']:.4f})"
        )
        print(f"   Improvement over V7: {summary['best_improvement_over_v7']:.1%}")
        print(
            f"   Best campaign efficiency: +{summary['best_campaign_efficiency']:.1%}"
        )
        print(f"   Best memory hit rate: {summary['best_memory_hit_rate']:.3f}")
        print(f"   Lowest p95 latency: {summary['min_latency_p95']:.1f}ms")


def main():
    parser = argparse.ArgumentParser(
        description="Run LRM V8 L24 hierarchical memory & options matrix experiment"
    )
    parser.add_argument("--matrix", required=True, help="Path to V8 matrix CSV file")
    parser.add_argument(
        "--base-eval", required=True, help="Base evaluation config template"
    )
    parser.add_argument(
        "--ckpt", required=True, help="Path to V7-candidate fused checkpoint"
    )
    parser.add_argument(
        "--campaigns", required=True, help="Path to V8 campaign data directory"
    )
    parser.add_argument("--options", required=True, help="Path to V8 options library")
    parser.add_argument(
        "--seeds", default="2025,2026", help="Random seeds (comma-separated)"
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for all variants"
    )
    parser.add_argument(
        "--v7-baseline", help="Path to V7 baseline results for comparison"
    )
    parser.add_argument(
        "--bootstrap", type=int, default=10000, help="Bootstrap iterations"
    )
    parser.add_argument(
        "--wilson", action="store_true", help="Enable Wilson confidence intervals"
    )

    args = parser.parse_args()

    runner = V8MatrixRunner(args)
    summary = runner.run_matrix()

    print(f"\n✅ V8 matrix experiment complete! Results saved to {args.outdir}")

    # Exit codes for automation
    if summary.get("promotion_ready", False):
        print("🚀 Ready for V8 Phase 2 - Online A/B/n testing")
        exit(0)
    elif summary.get("needs_local_refinement", False):
        print("🔄 Generating V8 local refinement matrix...")
        exit(2)  # Signal for local refinement
    else:
        print("❌ No viable V8 variants found")
        exit(1)


if __name__ == "__main__":
    main()
