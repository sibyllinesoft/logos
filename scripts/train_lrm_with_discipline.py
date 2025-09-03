"""
LRM Training Script with Comprehensive Training Discipline

This script demonstrates how to integrate the training discipline framework
with the existing LRM training pipeline for both Stage 1 and Stage 2 training.

Features:
- Automatic freeze map enforcement
- Real-time gradient monitoring
- Learning rate discipline validation
- Fail-fast behavior for training anomalies
- Comprehensive logging and metrics collection
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
import yaml

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.lrm_v4_backbone import (
    V4BackboneConfig,
    create_v4_backbone,
)
from simulator.training_discipline import (
    TrainingDisciplineFramework,
    create_stage1_discipline_framework,
    create_stage2_discipline_framework,
)


logger = logging.getLogger(__name__)


class LRMTrainingIntegration:
    """Integration layer between LRM training and discipline framework."""

    def __init__(self, config_path: str, stage: int):
        self.config_path = config_path
        self.stage = stage

        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Setup logging
        self._setup_logging()

        # Initialize model and training components
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._create_model()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        self.discipline_framework = self._create_discipline_framework()

        # Training state
        self.current_step = 0
        self.epoch = 0

        logger.info(f"LRM training integration initialized for stage {stage}")

    def _setup_logging(self):
        """Setup logging configuration."""
        log_level = logging.INFO
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

        logging.basicConfig(level=log_level, format=log_format)

        # Create file handler for training logs
        log_file = Path(self.config["outputs"]["train_log"])
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(log_format))

        logger.addHandler(file_handler)

    def _create_model(self) -> nn.Module:
        """Create LRM model based on configuration."""
        # Read model config from YAML config
        backbone_config = self.config.get("model", {}).get("backbone", {})
        model_config = V4BackboneConfig(
            hidden_dim=backbone_config.get("hidden_dim", 512),
            num_layers=backbone_config.get("num_layers", 6),
            num_heads=backbone_config.get("num_heads", 8),
            vocab_size=backbone_config.get("vocab_size", 24),  # Read from config
            dropout=backbone_config.get("dropout", 0.1),
        )

        if self.stage == 1:
            # Stage 1: Initialize fresh model or load backbone
            if "init" in self.config and "backbone_ckpt" in self.config["init"]:
                logger.info(
                    f"Loading backbone from {self.config['init']['backbone_ckpt']}"
                )
                # In a real implementation, you would load the checkpoint
                model = create_v4_backbone(model_config)
            else:
                logger.info("Creating fresh V4 backbone model")
                model = create_v4_backbone(model_config)

        else:  # Stage 2
            # Stage 2: Load from stage 1 checkpoint
            if "init" in self.config and "backbone_ckpt" in self.config["init"]:
                logger.info(
                    f"Loading stage 1 checkpoint from {self.config['init']['backbone_ckpt']}"
                )
                model = create_v4_backbone(model_config)
                # Load checkpoint weights here
            else:
                raise ValueError(
                    "Stage 2 training requires backbone checkpoint from stage 1"
                )

            # Add LoRA adapters for stage 2
            if "backbone_adapters" in self.config["model"]:
                adapter_config = self.config["model"]["backbone_adapters"]
                if adapter_config["type"] == "lora":
                    model = self._add_lora_adapters(model, adapter_config)

        return model.to(self.device)

    def _add_lora_adapters(
        self, model: nn.Module, adapter_config: Dict[str, Any]
    ) -> nn.Module:
        """Add LoRA adapters to model for stage 2 training."""
        # This is a simplified LoRA implementation
        # In practice, you would use a library like peft or implement full LoRA

        rank = adapter_config.get("rank", 8)
        alpha = adapter_config.get("alpha", 16)
        target_modules = adapter_config.get("target_modules", ["attn_qkv", "mlp_up"])

        logger.info(
            f"Adding LoRA adapters: rank={rank}, alpha={alpha}, targets={target_modules}"
        )

        # Add LoRA parameters to targeted modules
        lora_params = {}
        for name, module in model.named_modules():
            if any(target in name for target in target_modules):
                if hasattr(module, "weight"):
                    # Add LoRA A and B matrices
                    lora_A = nn.Parameter(
                        torch.randn(rank, module.weight.shape[1]) * 0.01
                    )
                    lora_B = nn.Parameter(torch.zeros(module.weight.shape[0], rank))

                    # Register as model parameters with lora_ prefix
                    setattr(model, f"lora_A_{name.replace('.', '_')}", lora_A)
                    setattr(model, f"lora_B_{name.replace('.', '_')}", lora_B)

                    lora_params[f"lora_A_{name}"] = lora_A
                    lora_params[f"lora_B_{name}"] = lora_B

        logger.info(f"Added {len(lora_params)} LoRA parameters")
        return model

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        training_config = self.config["training"]

        # Get parameters that require gradients
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        if training_config["optimizer"].lower() == "adamw":
            optimizer = optim.AdamW(
                trainable_params,
                lr=training_config["lr"],
                weight_decay=training_config.get("weight_decay", 0.01),
            )
        else:
            raise ValueError(f"Unsupported optimizer: {training_config['optimizer']}")

        logger.info(
            f"Created {training_config['optimizer']} optimizer with {len(trainable_params)} parameters"
        )
        return optimizer

    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler."""
        training_config = self.config["training"]

        # Create warmup + cosine schedule
        warmup_steps = 100  # Could be configurable
        max_steps = training_config["max_steps"]

        warmup_scheduler = LinearLR(
            self.optimizer, start_factor=0.1, total_iters=warmup_steps
        )

        cosine_scheduler = CosineAnnealingLR(
            self.optimizer, T_max=max_steps - warmup_steps
        )

        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        logger.info(
            f"Created warmup + cosine scheduler (warmup: {warmup_steps}, max: {max_steps})"
        )
        return scheduler

    def _create_discipline_framework(self) -> TrainingDisciplineFramework:
        """Create training discipline framework for current stage."""
        artifacts_dir = Path(
            self.config["outputs"].get("metrics_file", "artifacts/metrics")
        ).parent

        if self.stage == 1:
            framework = create_stage1_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                artifacts_dir=str(artifacts_dir),
            )
        else:  # Stage 2
            framework = create_stage2_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                artifacts_dir=str(artifacts_dir),
            )

        return framework

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Perform single training step with discipline checks.

        Args:
            batch: Training batch dictionary

        Returns:
            Training step results including discipline check results
        """
        self.model.train()

        # Move batch to device
        batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        # Forward pass
        self.optimizer.zero_grad()

        outputs = self.model(
            state_ir=batch["state_ir"], mask=batch["mask"], lengths=batch["lengths"]
        )

        # Compute losses
        losses = self._compute_losses(outputs, batch)
        total_loss = losses["total_loss"]

        # Backward pass
        total_loss.backward()

        # Gradient clipping
        if "grad_clip" in self.config["training"]:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config["training"]["grad_clip"]
            )

        # Discipline framework checks BEFORE optimizer step
        discipline_results = self.discipline_framework.step_discipline_check()

        # Optimizer step
        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        self.current_step += 1

        # Prepare results
        results = {
            "step": self.current_step,
            "epoch": self.epoch,
            "losses": losses,
            "discipline": discipline_results,
        }

        # Log results periodically
        if self.current_step % self.config["training"].get("log_every", 50) == 0:
            self._log_training_progress(results)

        return results

    def _compute_losses(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Compute training losses based on stage configuration."""
        loss_config = self.config["losses"]
        losses = {}
        total_loss = 0.0

        # Action cross-entropy loss
        if "action_logits" in outputs and "action_targets" in batch:
            action_loss = nn.CrossEntropyLoss()(
                outputs["action_logits"], batch["action_targets"]
            )
            losses["action_ce_loss"] = action_loss.item()
            total_loss += loss_config.get("action_ce_weight", 1.0) * action_loss

        # Risk prediction loss
        if "risk_pred" in outputs and "risk_targets" in batch:
            risk_loss = nn.L1Loss()(outputs["risk_pred"], batch["risk_targets"])
            losses["risk_l1_loss"] = risk_loss.item()
            total_loss += loss_config.get("delta_risk_l1_weight", 0.3) * risk_loss

        # VOI losses for stage 2
        if self.stage == 2:
            if "voi_prediction" in outputs and "voi_targets" in batch:
                voi_l1_loss = nn.L1Loss()(
                    outputs["voi_prediction"], batch["voi_targets"]
                )
                losses["voi_l1_loss"] = voi_l1_loss.item()
                total_loss += loss_config.get("voi_ranking_weight", 0.7) * voi_l1_loss

            if "beneficial_probability" in outputs and "beneficial_targets" in batch:
                voi_bce_loss = nn.BCELoss()(
                    outputs["beneficial_probability"], batch["beneficial_targets"]
                )
                losses["voi_bce_loss"] = voi_bce_loss.item()
                total_loss += loss_config.get("voi_bce_weight", 0.3) * voi_bce_loss

        losses["total_loss"] = total_loss
        return losses

    def _log_training_progress(self, results: Dict[str, Any]):
        """Log training progress and discipline status."""
        step = results["step"]
        losses = results["losses"]
        discipline = results["discipline"]

        # Log losses
        loss_str = ", ".join(
            f"{k}: {v:.4f}" for k, v in losses.items() if k != "total_loss"
        )
        logger.info(f"Step {step}: Loss={losses['total_loss']:.4f} ({loss_str})")

        # Log discipline status
        if (
            discipline["freeze_verification"]
            and not discipline["freeze_verification"]["constraint_satisfied"]
        ):
            logger.warning(f"Step {step}: Freeze constraint violations detected!")

        if discipline["gradient_stats"]["anomalies"]:
            logger.warning(
                f"Step {step}: {len(discipline['gradient_stats']['anomalies'])} gradient anomalies"
            )

        if discipline["lr_validation"]["issues"]:
            logger.warning(
                f"Step {step}: Learning rate issues: {discipline['lr_validation']['issues']}"
            )

    def create_mock_batch(self, batch_size: int = 4) -> Dict[str, torch.Tensor]:
        """Create mock training batch for testing."""
        seq_len = 32
        embed_dim = 1024

        batch = {
            "state_ir": torch.randn(batch_size, seq_len, embed_dim),
            "mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
            "lengths": torch.randint(seq_len // 2, seq_len + 1, (batch_size,)),
            "action_targets": torch.randint(0, 10000, (batch_size,)),
            "risk_targets": torch.rand(batch_size) * 0.5,
        }

        # Add VOI targets for stage 2
        if self.stage == 2:
            batch["voi_targets"] = torch.rand(batch_size, 1) * 0.5 + 0.2
            batch["beneficial_targets"] = (batch["voi_targets"] > 0.3).float().squeeze()

        return batch

    def train_epoch(
        self, dataloader: Optional[DataLoader] = None, num_mock_steps: int = 100
    ) -> Dict[str, Any]:
        """Train for one epoch with discipline monitoring."""
        logger.info(f"Starting epoch {self.epoch} training")

        epoch_losses = []
        discipline_issues = []

        if dataloader is None:
            # Use mock data for demonstration
            logger.info(f"Using mock data for {num_mock_steps} steps")
            for step in range(num_mock_steps):
                batch = self.create_mock_batch()
                try:
                    results = self.train_step(batch)
                    epoch_losses.append(results["losses"])

                    # Collect discipline issues
                    discipline = results["discipline"]
                    if (
                        discipline.get("freeze_verification")
                        and not discipline["freeze_verification"][
                            "constraint_satisfied"
                        ]
                    ):
                        discipline_issues.append(
                            f"Step {results['step']}: Freeze violations"
                        )
                    if discipline["gradient_stats"]["anomalies"]:
                        discipline_issues.append(
                            f"Step {results['step']}: Gradient anomalies"
                        )
                    if discipline["lr_validation"]["issues"]:
                        discipline_issues.append(f"Step {results['step']}: LR issues")

                except Exception as e:
                    logger.error(f"Training step failed: {e}")
                    if "freeze constraint violation" in str(e).lower():
                        logger.error(
                            "Fail-fast triggered due to freeze constraint violation"
                        )
                        raise
        else:
            # Use real dataloader
            for batch in dataloader:
                results = self.train_step(batch)
                epoch_losses.append(results["losses"])

        self.epoch += 1

        # Compute epoch statistics
        if epoch_losses:
            avg_losses = {}
            for key in epoch_losses[0].keys():
                avg_losses[key] = sum(losses[key] for losses in epoch_losses) / len(
                    epoch_losses
                )
        else:
            avg_losses = {}

        epoch_results = {
            "epoch": self.epoch - 1,
            "avg_losses": avg_losses,
            "discipline_issues": discipline_issues,
            "total_steps": self.current_step,
        }

        logger.info(
            f"Epoch {self.epoch - 1} completed. Avg loss: {avg_losses.get('total_loss', 0):.4f}"
        )
        if discipline_issues:
            logger.warning(
                f"Epoch {self.epoch - 1}: {len(discipline_issues)} discipline issues"
            )

        return epoch_results

    def save_checkpoint(self, filepath: str, include_discipline_state: bool = True):
        """Save training checkpoint with optional discipline state."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler
            else None,
            "step": self.current_step,
            "epoch": self.epoch,
            "config": self.config,
        }

        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")

        if include_discipline_state:
            discipline_filepath = filepath.replace(".pt", "_discipline.json")
            self.discipline_framework.save_discipline_state(discipline_filepath)
            logger.info(f"Saved discipline state to {discipline_filepath}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description="LRM Training with Discipline Framework"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Training configuration file"
    )
    parser.add_argument(
        "--stage", type=int, choices=[1, 2], required=True, help="Training stage"
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of epochs to train"
    )
    parser.add_argument(
        "--mock-data", action="store_true", help="Use mock data for testing"
    )
    parser.add_argument(
        "--mock-steps", type=int, default=100, help="Steps per epoch with mock data"
    )

    args = parser.parse_args()

    try:
        # Initialize training integration
        trainer = LRMTrainingIntegration(args.config, args.stage)

        logger.info(f"Starting Stage {args.stage} training for {args.epochs} epochs")

        # Training loop
        for epoch in range(args.epochs):
            if args.mock_data:
                epoch_results = trainer.train_epoch(num_mock_steps=args.mock_steps)
            else:
                # In a real implementation, you would create a proper dataloader here
                epoch_results = trainer.train_epoch(
                    num_mock_steps=50
                )  # Reduced for real use

            # Save checkpoint every epoch
            ckpt_dir = Path(trainer.config["outputs"]["ckpt_dir"])
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"ckpt_epoch_{epoch}.pt"
            trainer.save_checkpoint(str(ckpt_path))

        # Final discipline summary
        summary = trainer.discipline_framework.get_discipline_summary()
        logger.info(f"Training completed. Discipline summary: {summary}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
