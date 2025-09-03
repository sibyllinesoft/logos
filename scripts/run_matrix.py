#!/usr/bin/env python3
"""
LRM V5 L16 Orthogonal Matrix Runner

Runs 16 variants of LRM V5 with different factor combinations:
- A: VOI supervision (A1=baseline, A2=+teacher labels)
- B: Proposal generator (B1=k=2, B2=k=4 with decoy filter)
- C: Entropy lock tau (0.30, 0.15, 0.08)
- D: Robust Bayes strength (D1=moderate, D2=conservative)
- E: Probe cap per floor (E1=1, E2=2)

Each variant gets 240 floors (60 per template x 4 templates) with stochastic evaluation.
Only A2 variants require VOI head fine-tuning; others reuse existing checkpoints.
"""

import argparse
import csv
import json
import yaml
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class MatrixVariant:
    """Configuration for a single matrix variant."""

    id: str
    A: str  # VOI supervision
    B: str  # Proposal generator
    C_tau: float  # Entropy lock threshold
    D: str  # Robust Bayes strength
    E: str  # Probe cap per floor

    @property
    def needs_voi_training(self) -> bool:
        """Check if this variant needs VOI head fine-tuning."""
        return self.A == "A2"

    @property
    def probe_cap(self) -> int:
        """Get numeric probe cap."""
        return 1 if self.E == "E1" else 2


class MatrixRunner:
    """Runs the complete L16 matrix experiment."""

    def __init__(self, args):
        self.args = args
        self.base_dir = Path(args.outdir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Load matrix configuration
        self.variants = self._load_matrix(args.matrix)

        # Load base configurations
        with open(args.base_train, "r") as f:
            self.base_train_config = yaml.safe_load(f)
        with open(args.base_eval, "r") as f:
            self.base_eval_config = yaml.safe_load(f)

    def _load_matrix(self, matrix_file: str) -> List[MatrixVariant]:
        """Load L16 matrix from CSV."""
        variants = []
        with open(matrix_file, "r") as f:
            # Skip comment lines
            lines = [line for line in f if not line.strip().startswith("#")]

        # Parse CSV content
        import io

        csv_content = io.StringIO("".join(lines))
        reader = csv.DictReader(csv_content, skipinitialspace=True)

        for row in reader:
            if not row["id"]:  # Skip empty rows
                continue
            variants.append(
                MatrixVariant(
                    id=row["id"],
                    A=row["A"],
                    B=row["B"],
                    C_tau=float(row["C_tau"]),
                    D=row["D"],
                    E=row["E"],
                )
            )
        return variants

    def _apply_factor_config(
        self, base_config: Dict[str, Any], variant: MatrixVariant
    ) -> Dict[str, Any]:
        """Apply factor-specific modifications to base config."""
        config = base_config.copy()

        # Factor A: VOI supervision (training configs only)
        if "losses" in config:  # This is a training config
            if variant.A == "A2":
                # Enable teacher VOI distillation
                config["losses"]["voi_l1_weight"] = 0.7
                config["losses"]["voi_bce_weight"] = 0.3  # beneficial vs not
                config["training"]["freeze_interfaces"] = True
                config["training"]["freeze_backbone"] = True
            else:
                # A1: baseline supervision
                config["losses"]["voi_l1_weight"] = 0.5
                config["losses"].pop("voi_bce_weight", None)
                config["training"]["freeze_interfaces"] = False
                config["training"]["freeze_backbone"] = False

        # Factor B: Proposal generator
        if variant.B == "B2":
            config["policy"]["epistemics"]["proposal"]["k_per_state"] = 4
            config["policy"]["epistemics"]["proposal"]["constraint_unlockers"] = True
            config["policy"]["epistemics"]["proposal"]["decoy_filter"] = True
        else:
            # B1: baseline k=2
            config["policy"]["epistemics"]["proposal"]["k_per_state"] = 2
            config["policy"]["epistemics"]["proposal"]["constraint_unlockers"] = False
            config["policy"]["epistemics"]["proposal"]["decoy_filter"] = False

        # Factor C: Entropy lock threshold
        config["policy"]["epistemics"]["entropy_lock_tau"] = variant.C_tau

        # Factor D: Robust Bayes strength
        if variant.D == "D2":
            config["policy"]["robust_bayes"]["categorical_temp"] = 0.4
            config["policy"]["robust_bayes"]["real_var_infl"] = 2.5
        else:
            # D1: moderate robustness
            config["policy"]["robust_bayes"]["categorical_temp"] = 0.7
            config["policy"]["robust_bayes"]["real_var_infl"] = 1.5

        # Factor E: Probe cap per floor
        config["policy"]["epistemics"]["max_probes_per_floor"] = variant.probe_cap

        return config

    def _setup_variant_configs(self, variant: MatrixVariant) -> Tuple[str, str]:
        """Create variant-specific config files."""
        variant_dir = self.base_dir / variant.id
        variant_dir.mkdir(exist_ok=True)

        # Apply factor modifications
        train_config = self._apply_factor_config(self.base_train_config, variant)
        eval_config = self._apply_factor_config(self.base_eval_config, variant)

        # Set variant-specific parameters
        train_config["variant"] = variant.id
        train_config["seed"] = self.args.seeds
        eval_config["variant"] = variant.id
        eval_config["seed"] = self.args.seeds
        eval_config["env"]["floors"] = self.args.floors_per_template * 4  # 4 templates

        # Set output paths
        model_dir = variant_dir / "models"
        model_dir.mkdir(exist_ok=True)
        train_config["outputs"]["model_dir"] = str(model_dir)
        eval_config["outputs"]["report_json"] = str(
            variant_dir / f"{variant.id}_eval.json"
        )
        eval_config["outputs"]["report_md"] = str(variant_dir / f"{variant.id}_eval.md")
        eval_config["outputs"]["floor_metrics"] = str(
            variant_dir / f"{variant.id}_floors.jsonl"
        )

        # Save configs
        train_config_path = variant_dir / "train_config.yaml"
        eval_config_path = variant_dir / "eval_config.yaml"

        with open(train_config_path, "w") as f:
            yaml.dump(train_config, f, default_flow_style=False)
        with open(eval_config_path, "w") as f:
            yaml.dump(eval_config, f, default_flow_style=False)

        return str(train_config_path), str(eval_config_path)

    def _run_voi_training(self, variant: MatrixVariant, train_config_path: str) -> bool:
        """Fine-tune VOI head for A2 variants."""
        print(f"🔥 Training VOI head for {variant.id} (A2 variant)")

        cmd = [
            "python3",
            "scripts/train_voi_head.py",
            "--config",
            train_config_path,
            "--epochs",
            str(self.args.epochs_voi_head),
            "--base-model",
            "artifacts/models/lrm_v5/backbone.pt",
        ]

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✅ VOI training complete for {variant.id}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ VOI training failed for {variant.id}: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            return False

    def _run_evaluation(self, variant: MatrixVariant, eval_config_path: str) -> bool:
        """Run stochastic evaluation for variant."""
        print(f"📊 Evaluating {variant.id}")

        cmd = ["python3", "scripts/eval_lrm_v5.py", "--config", eval_config_path]

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✅ Evaluation complete for {variant.id}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Evaluation failed for {variant.id}: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            return False

    def _load_variant_results(self, variant: MatrixVariant) -> Dict[str, Any]:
        """Load evaluation results for a variant."""
        result_path = self.base_dir / variant.id / f"{variant.id}_eval.json"
        if not result_path.exists():
            return {"variant_id": variant.id, "failed": True}

        with open(result_path, "r") as f:
            results = json.load(f)

        # Add variant configuration info
        results["variant_id"] = variant.id
        results["factors"] = {
            "A": variant.A,
            "B": variant.B,
            "C_tau": variant.C_tau,
            "D": variant.D,
            "E": variant.E,
        }

        return results

    def _compute_pareto_ranking(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Compute Pareto ranking based on unlock↑, queries/puzzle↓, efficiency↑."""
        valid_results = [
            r for r in results if not r.get("failed", False) and r.get("pass", False)
        ]

        if not valid_results:
            return []

        # Extract objectives (higher is better after normalization)
        objectives = []
        for r in valid_results:
            unlock_success = r.get("overall_success", 0.0)
            queries_reduction = -r.get(
                "queries_per_puzzle_delta_vs_V4", 0.0
            )  # More negative = better
            probe_efficiency = r.get("probe_efficiency_avg", 0.0)
            objectives.append([unlock_success, queries_reduction, probe_efficiency])

        objectives = np.array(objectives)

        # Compute Pareto dominance
        pareto_mask = np.ones(len(objectives), dtype=bool)
        for i, obj_i in enumerate(objectives):
            for j, obj_j in enumerate(objectives):
                if i != j and np.all(obj_j >= obj_i) and np.any(obj_j > obj_i):
                    pareto_mask[i] = False
                    break

        # Rank by combined score for non-dominated solutions
        pareto_results = []
        for i, result in enumerate(valid_results):
            result["pareto_optimal"] = bool(pareto_mask[i])
            result["pareto_score"] = float(np.mean(objectives[i]))
            pareto_results.append(result)

        # Sort by Pareto optimality first, then by combined score
        pareto_results.sort(key=lambda x: (-x["pareto_optimal"], -x["pareto_score"]))

        return pareto_results

    def _generate_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate matrix experiment summary."""
        pareto_results = self._compute_pareto_ranking(results)

        # Main effects analysis (simplified regression on coded factors)
        passing_results = [r for r in results if r.get("pass", False)]

        main_effects = {}
        if passing_results:
            df_data = []
            for r in passing_results:
                factors = r["factors"]
                row = {
                    "unlock_success": r.get("overall_success", 0.0),
                    "A": 1 if factors["A"] == "A2" else -1,
                    "B": 1 if factors["B"] == "B2" else -1,
                    "C_tau": factors["C_tau"],
                    "D": 1 if factors["D"] == "D2" else -1,
                    "E": 1 if factors["E"] == "E2" else -1,
                }
                df_data.append(row)

            if len(df_data) > 1:
                df = pd.DataFrame(df_data)

                # Simple correlation analysis for main effects
                for factor in ["A", "B", "D", "E"]:
                    if factor in df.columns:
                        corr = df[factor].corr(df["unlock_success"])
                        main_effects[f"{factor}_effect"] = (
                            float(corr) if not pd.isna(corr) else 0.0
                        )

                # Tau effect (continuous)
                tau_corr = df["C_tau"].corr(df["unlock_success"])
                main_effects["C_tau_effect"] = (
                    float(tau_corr) if not pd.isna(tau_corr) else 0.0
                )

        # Top performers
        top_3 = pareto_results[:3] if len(pareto_results) >= 3 else pareto_results

        summary = {
            "experiment": "LRM_V5_L16_Matrix",
            "total_variants": len(results),
            "passing_variants": len([r for r in results if r.get("pass", False)]),
            "failed_variants": len([r for r in results if r.get("failed", False)]),
            "main_effects": main_effects,
            "top_performers": top_3,
            "stopping_rule_triggered": len(
                [r for r in results if r.get("overall_success", 0.0) >= 0.6]
            )
            == 0,
            "pareto_analysis": {
                "pareto_optimal_count": len(
                    [r for r in pareto_results if r.get("pareto_optimal", False)]
                ),
                "best_unlock_rate": max(
                    [r.get("overall_success", 0.0) for r in results]
                ),
                "best_efficiency": max(
                    [
                        r.get("probe_efficiency_avg", 0.0)
                        for r in results
                        if r.get("pass", False)
                    ],
                    default=0.0,
                ),
            },
        }

        return summary

    def run_matrix(self):
        """Execute the complete L16 matrix experiment."""
        print(f"🚀 Starting L16 Matrix Experiment with {len(self.variants)} variants")
        print(f"📁 Output directory: {self.base_dir}")
        print(f"🎲 Seed: {self.args.seeds}")
        print(f"📊 Floors per template: {self.args.floors_per_template}")

        all_results = []

        for i, variant in enumerate(self.variants, 1):
            print(f"\n{'=' * 60}")
            print(f"🔬 Running Variant {i}/{len(self.variants)}: {variant.id}")
            print(
                f"   Factors: A={variant.A}, B={variant.B}, C_tau={variant.C_tau}, D={variant.D}, E={variant.E}"
            )
            print(f"{'=' * 60}")

            # Setup configurations
            train_config_path, eval_config_path = self._setup_variant_configs(variant)

            # Train VOI head if needed (A2 variants)
            if variant.needs_voi_training:
                if not self._run_voi_training(variant, train_config_path):
                    print(
                        f"⚠️  Skipping evaluation for {variant.id} due to training failure"
                    )
                    all_results.append(
                        {
                            "variant_id": variant.id,
                            "failed": True,
                            "failure_reason": "VOI training failed",
                        }
                    )
                    continue
            else:
                print(f"⚡ Using existing checkpoint for {variant.id} (A1 variant)")

            # Run evaluation
            if not self._run_evaluation(variant, eval_config_path):
                print(f"⚠️  Evaluation failed for {variant.id}")
                all_results.append(
                    {
                        "variant_id": variant.id,
                        "failed": True,
                        "failure_reason": "Evaluation failed",
                    }
                )
                continue

            # Load results
            variant_results = self._load_variant_results(variant)
            all_results.append(variant_results)

            # Print quick summary
            if not variant_results.get("failed", False):
                unlock_rate = variant_results.get("overall_success", 0.0)
                efficiency = variant_results.get("probe_efficiency_avg", 0.0)
                passed = variant_results.get("pass", False)
                print(
                    f"📈 {variant.id}: Unlock={unlock_rate:.3f}, Efficiency={efficiency:.4f}, Pass={passed}"
                )

        # Generate summary analysis
        print(f"\n{'=' * 60}")
        print("📊 GENERATING MATRIX SUMMARY")
        print(f"{'=' * 60}")

        summary = self._generate_summary(all_results)

        # Save complete results
        summary_path = self.base_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        results_path = self.base_dir / "all_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)

        # Print final summary
        self._print_final_summary(summary)

        return summary

    def _print_final_summary(self, summary: Dict[str, Any]):
        """Print human-readable summary of matrix experiment."""
        print("\n🎯 L16 MATRIX EXPERIMENT COMPLETE")
        print(f"{'=' * 60}")
        print(f"Total variants tested: {summary['total_variants']}")
        print(f"Variants passing gates: {summary['passing_variants']}")
        print(f"Failed variants: {summary['failed_variants']}")

        if summary.get("stopping_rule_triggered", False):
            print("\n⚠️  STOPPING RULE TRIGGERED: No variant achieved ≥60% unlock rate")
            print("   → Investigate generator separability and VOI label quality")

        print("\n📈 MAIN EFFECTS (correlation with unlock success):")
        for effect, value in summary["main_effects"].items():
            print(f"   {effect}: {value:+.3f}")

        print("\n🏆 TOP PERFORMERS:")
        for i, result in enumerate(summary["top_performers"], 1):
            if result.get("failed", False):
                continue
            factors = result["factors"]
            print(
                f"   #{i}: {result['variant_id']} - Unlock: {result.get('overall_success', 0.0):.3f}"
            )
            print(
                f"       Factors: A={factors['A']}, B={factors['B']}, C_tau={factors['C_tau']}, D={factors['D']}, E={factors['E']}"
            )
            print(
                f"       Pareto: {result.get('pareto_optimal', False)}, Score: {result.get('pareto_score', 0.0):.3f}"
            )

        pareto_info = summary.get("pareto_analysis", {})
        print("\n📊 PARETO ANALYSIS:")
        print(
            f"   Pareto optimal variants: {pareto_info.get('pareto_optimal_count', 0)}"
        )
        print(f"   Best unlock rate: {pareto_info.get('best_unlock_rate', 0.0):.3f}")
        print(
            f"   Best probe efficiency: {pareto_info.get('best_efficiency', 0.0):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run LRM V5 L16 orthogonal matrix experiment"
    )
    parser.add_argument("--matrix", required=True, help="Path to matrix CSV file")
    parser.add_argument(
        "--base-train", required=True, help="Base training config template"
    )
    parser.add_argument(
        "--base-eval", required=True, help="Base evaluation config template"
    )
    parser.add_argument(
        "--floors-per-template",
        type=int,
        default=60,
        help="Floors per template (default: 60)",
    )
    parser.add_argument(
        "--epochs-voi-head",
        type=int,
        default=20000,
        help="VOI head training epochs (default: 20000)",
    )
    parser.add_argument(
        "--seeds", type=int, default=2025, help="Random seed (default: 2025)"
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for all variants"
    )

    args = parser.parse_args()

    runner = MatrixRunner(args)
    summary = runner.run_matrix()

    print(f"\n✅ Matrix experiment complete! Results saved to {args.outdir}")

    if summary.get("stopping_rule_triggered", False):
        exit(1)  # Signal that no variants met minimum thresholds


if __name__ == "__main__":
    main()
