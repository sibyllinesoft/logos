#!/usr/bin/env python3
"""
Configuration Linting and Back-Compatibility Tool

This tool provides a compatibility shim that allows newer configs to work with older training scripts.
It implements:
1. Unknown-key ignore with warn: log and drop keys it doesn't use
2. Back-compat mapping for newer config parameters to existing CLI flags
3. Print effective config to artifacts/metrics/effective_config_stage{1,2}.yaml
4. Exit 0 on success and show expected effective args

Usage:
    python scripts/config_lint.py --config configs/lrm_v5_integrate_stage1.yaml
"""

import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ConfigLinter:
    """Configuration linter with back-compatibility mapping."""

    def __init__(self):
        # Define known configuration keys that are accepted
        self.known_keys = {
            "seed",
            "device",
            "variant",
            "model",
            "data",
            "training",
            "losses",
            "policy",
            "rl",
            "outputs",
            "init",
            "latent_shift",
            "freeze_modules",
            "scheduler",
        }

        # Define nested known keys for major sections
        self.known_nested_keys = {
            "model": {
                "name",
                "grammar_constrained",
                "freeze_interfaces",
                "backbone_adapters",
                "voi_head",
            },
            "data": {
                "world_traces",
                "epistemic_traces",
                "floors",
                "train_files",
                "splits",
                "pairs_file",
                "lists_file",
            },
            "training": {
                "batch_size",
                "max_steps",
                "steps",
                "lr",
                "optimizer",
                "weight_decay",
                "grad_clip",
                "log_every",
                "eval_every",
                "save_every",
                "freeze_interfaces",
                "freeze_backbone",
            },
            "losses": {
                "action_ce_weight",
                "delta_risk_l1_weight",
                "voi_l1_weight",
                "calibration_weight",
                "invalid_ir_penalty",
                "voi_ranking_weight",
                "voi_bce_weight",
                "unlock_probe_l1_weight",
                "floor_entropy_aux_weight",
                "pairwise_margin",
                "pairwise_weight",
                "beneficial_bce_weight",
            },
            "policy": {"epistemics", "robust_bayes"},
            "rl": {"enabled", "objective", "budget", "lambda_lr"},
            "outputs": {
                "ckpt_dir",
                "model_dir",
                "train_log",
                "log",
                "metrics_file",
                "metrics",
            },
            "init": {"backbone_ckpt", "voi_head_init"},
            "latent_shift": {"kl_threshold", "allow_extra_reprobe"},
            "splits": {"train_ids", "valid_ids", "test_ids"},
            "voi_head": {
                "per_template_heads",
                "hidden_dim",
                "dropout",
                "inputs",
                "width_mult",
            },
            "backbone_adapters": {"type", "rank", "alpha", "target_modules"},
            "budget": {"dt_ms", "dollars"},
            "epistemics": {
                "enabled",
                "scheduler",
                "entropy_lock_tau",
                "max_probes_per_floor",
                "proposal",
            },
            "robust_bayes": {
                "enabled",
                "real_update",
                "categorical_temp",
                "real_var_infl",
            },
            "proposal": {"k_per_state", "constraint_unlockers", "decoy_filter"},
            "scheduler": {"temperature", "lambda_cost", "probe_budget_ms"},
        }

        # Back-compatibility mapping: newer config keys -> CLI equivalent flags
        self.back_compat_mappings = {
            "freeze_modules": self._map_freeze_modules,
            "model.voi_head.width_mult": self._map_voi_width_mult,
            "scheduler.temperature": self._map_scheduler_temperature,
            "scheduler.lambda_cost": self._map_scheduler_lambda_cost,
            "scheduler.probe_budget_ms": self._map_scheduler_probe_budget,
        }

        # Track unknown keys for warning
        self.unknown_keys = []
        self.dropped_keys = []
        self.mapped_keys = []

        # Store effective CLI args that would be generated
        self.effective_cli_args = []

    def _map_freeze_modules(self, value: Any, config: Dict[str, Any]) -> None:
        """Map freeze_modules to existing CLI flags."""
        if isinstance(value, list):
            for module in value:
                if module == "encoder":
                    self.effective_cli_args.append("--freeze-encoder")
                elif module == "decoder":
                    self.effective_cli_args.append("--freeze-decoder")
                elif module == "backbone":
                    self.effective_cli_args.append("--freeze-backbone")
        elif isinstance(value, dict):
            for module, freeze in value.items():
                if freeze:
                    if module == "encoder":
                        self.effective_cli_args.append("--freeze-encoder")
                    elif module == "decoder":
                        self.effective_cli_args.append("--freeze-decoder")
                    elif module == "backbone":
                        self.effective_cli_args.append("--freeze-backbone")
        self.mapped_keys.append("freeze_modules")

    def _map_voi_width_mult(self, value: Any, config: Dict[str, Any]) -> None:
        """Map voi_head.width_mult to --voi-width flag."""
        if isinstance(value, (int, float)):
            self.effective_cli_args.append(f"--voi-width={float(value)}")
        elif isinstance(value, str) and value.endswith("x"):
            mult = float(value[:-1])
            self.effective_cli_args.append(f"--voi-width={mult}")
        self.mapped_keys.append("voi_head.width_mult")

    def _map_scheduler_temperature(self, value: Any, config: Dict[str, Any]) -> None:
        """Map scheduler.temperature to existing RL/scheduler args."""
        self.effective_cli_args.append(f"--scheduler-temperature={value}")
        self.mapped_keys.append("scheduler.temperature")

    def _map_scheduler_lambda_cost(self, value: Any, config: Dict[str, Any]) -> None:
        """Map scheduler.lambda_cost to existing RL/scheduler args."""
        self.effective_cli_args.append(f"--lambda-cost={value}")
        self.mapped_keys.append("scheduler.lambda_cost")

    def _map_scheduler_probe_budget(self, value: Any, config: Dict[str, Any]) -> None:
        """Map scheduler.probe_budget_ms to existing RL/scheduler args."""
        self.effective_cli_args.append(f"--probe-budget-ms={value}")
        self.mapped_keys.append("scheduler.probe_budget_ms")

    def _check_nested_keys(
        self, section_name: str, section_data: Any, path: str = ""
    ) -> Dict[str, Any]:
        """Check nested keys and filter out unknown ones."""
        if not isinstance(section_data, dict):
            return section_data

        cleaned_section = {}
        known_section_keys = self.known_nested_keys.get(section_name, set())

        for key, value in section_data.items():
            current_path = f"{path}.{key}" if path else key

            # Check for back-compat mappings first
            if current_path in self.back_compat_mappings:
                self.back_compat_mappings[current_path](value, section_data)
                continue

            # Special case for width_mult in voi_head - map to CLI
            if key == "width_mult" and "voi_head" in path:
                self._map_voi_width_mult(value, section_data)
                self.mapped_keys.append(current_path)
                continue

            # Check if key is known
            if key in known_section_keys:
                # Recursively check nested structures
                if isinstance(value, dict):
                    cleaned_section[key] = self._check_nested_keys(
                        key, value, current_path
                    )
                else:
                    cleaned_section[key] = value
            else:
                # Unknown key - warn and drop
                logger.warning(f"Unknown config key '{current_path}' - dropping")
                self.unknown_keys.append(current_path)
                self.dropped_keys.append(current_path)

        return cleaned_section

    def lint_config(self, config_path: Path) -> Tuple[Dict[str, Any], bool]:
        """
        Lint configuration file and apply back-compatibility mappings.

        Returns:
            Tuple of (cleaned_config, success)
        """
        try:
            # Load config
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            logger.info(f"Loaded config from {config_path}")

            # Process top-level keys
            cleaned_config = {}

            for key, value in config.items():
                # Check for back-compat mappings
                if key in self.back_compat_mappings:
                    self.back_compat_mappings[key](value, config)
                    continue

                # Check if top-level key is known
                if key in self.known_keys:
                    # Process nested sections
                    if isinstance(value, dict) and key in self.known_nested_keys:
                        cleaned_config[key] = self._check_nested_keys(key, value, key)
                    else:
                        cleaned_config[key] = value
                else:
                    # Unknown top-level key
                    logger.warning(f"Unknown config key '{key}' - dropping")
                    self.unknown_keys.append(key)
                    self.dropped_keys.append(key)

            # Log summary of changes
            if self.dropped_keys:
                logger.info(
                    f"Dropped {len(self.dropped_keys)} unknown keys: {', '.join(self.dropped_keys)}"
                )

            if self.mapped_keys:
                logger.info(
                    f"Mapped {len(self.mapped_keys)} back-compat keys: {', '.join(self.mapped_keys)}"
                )

            if self.effective_cli_args:
                logger.info(f"Effective CLI args: {' '.join(self.effective_cli_args)}")

            return cleaned_config, True

        except Exception as e:
            logger.error(f"Failed to lint config {config_path}: {e}")
            return {}, False

    def write_effective_config(self, config: Dict[str, Any], config_path: Path) -> bool:
        """Write effective config to artifacts/metrics/ directory."""
        try:
            # Determine stage from config path
            config_name = config_path.stem
            if "stage1" in config_name:
                output_name = "effective_config_stage1.yaml"
            elif "stage2" in config_name:
                output_name = "effective_config_stage2.yaml"
            else:
                output_name = f"effective_config_{config_name}.yaml"

            # Ensure output directory exists
            output_dir = Path("artifacts/metrics")
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / output_name

            # Write cleaned config
            with open(output_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, indent=2)

            logger.info(f"Wrote effective config to {output_path}")

            # Also write CLI args summary
            cli_summary_path = (
                output_dir / f"{output_name.replace('.yaml', '_cli_args.txt')}"
            )
            with open(cli_summary_path, "w") as f:
                if self.effective_cli_args:
                    f.write(
                        "# Effective CLI arguments from back-compatibility mappings:\n"
                    )
                    f.write(" ".join(self.effective_cli_args))
                    f.write("\n")
                else:
                    f.write(
                        "# No CLI arguments generated from back-compatibility mappings\n"
                    )

                if self.dropped_keys:
                    f.write(
                        f"\n# Dropped unknown keys: {', '.join(self.dropped_keys)}\n"
                    )

                if self.mapped_keys:
                    f.write(f"# Mapped keys: {', '.join(self.mapped_keys)}\n")

            logger.info(f"Wrote CLI args summary to {cli_summary_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to write effective config: {e}")
            return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Lint configuration file and provide back-compatibility mapping"
    )
    parser.add_argument("--config", required=True, help="Configuration file to lint")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config_path = Path(args.config)

    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    # Create linter and process config
    linter = ConfigLinter()
    cleaned_config, success = linter.lint_config(config_path)

    if not success:
        logger.error("Config linting failed")
        return 1

    # Write effective config
    if not linter.write_effective_config(cleaned_config, config_path):
        logger.error("Failed to write effective config")
        return 1

    # Print summary
    print("=" * 60)
    print("CONFIG LINTING SUMMARY")
    print("=" * 60)
    print(f"Input config: {config_path}")
    print(f"Unknown keys dropped: {len(linter.dropped_keys)}")
    if linter.dropped_keys:
        print(f"  - {', '.join(linter.dropped_keys)}")

    print(f"Back-compat mappings applied: {len(linter.mapped_keys)}")
    if linter.mapped_keys:
        print(f"  - {', '.join(linter.mapped_keys)}")

    print(f"Effective CLI args: {len(linter.effective_cli_args)}")
    if linter.effective_cli_args:
        print(f"  {' '.join(linter.effective_cli_args)}")

    print("=" * 60)
    print("✅ Config linting completed successfully")
    print("Check artifacts/metrics/ for effective config files")

    return 0


if __name__ == "__main__":
    exit(main())
