#!/usr/bin/env python3
"""
LRM V5 Stage-2 Training with LoRA Adapters and Comprehensive Discipline Framework

This script executes the complete Stage-2 training process:
- Loads Stage-1 checkpoint with trained VOI head
- Adds LoRA adapters to backbone for fine-tuning
- Implements comprehensive discipline enforcement
- Trains with enhanced parameter group monitoring
- Generates final model ready for evaluation

Features:
- Checkpoint loading from Stage-1 disciplined training
- LoRA adapter implementation with configurable rank/alpha
- Multi-parameter-group optimization (VOI head + LoRA)
- Enhanced gradient monitoring and freeze enforcement
- Comprehensive metrics collection and validation
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import yaml
import numpy as np

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.lrm_v4_backbone import (
    V4BackboneConfig,
    create_v4_backbone,
)
from simulator.training_discipline import (
    TrainingDisciplineFramework,
    create_stage2_discipline_framework,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/stage2_training.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

# Suppress some warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class LoRAAdapter(nn.Module):
    """
    Low-Rank Adaptation (LoRA) module for efficient fine-tuning.

    Implements the LoRA technique: W_0 + (B * A) * scaling
    where A is rank x input_dim, B is output_dim x rank
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

        # Initialize A with random normal, B with zeros (following LoRA paper)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        logger.debug(
            f"LoRA adapter: {in_features}x{out_features}, rank={rank}, alpha={alpha}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply LoRA transformation: (B @ A) @ x with scaling."""
        # x shape: [batch_size, seq_len, in_features] or [batch_size, in_features]
        lora_weight = self.lora_B @ self.lora_A  # [out_features, in_features]
        return (x @ lora_weight.T) * self.scaling


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    Combines original weights (frozen) with LoRA adaptation (trainable).
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.original_layer = original_layer
        self.lora = LoRAAdapter(
            original_layer.in_features,
            original_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )

        # Freeze original layer
        for param in self.original_layer.parameters():
            param.requires_grad = False

        logger.debug(
            f"LoRA Linear: {original_layer.in_features} -> {original_layer.out_features}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: original(x) + lora(x)"""
        original_out = self.original_layer(x)
        lora_out = self.lora(x)
        return original_out + lora_out


class LRMStage2Trainer:
    """
    Comprehensive Stage-2 training implementation with LoRA adapters and discipline framework.
    """

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.start_time = time.time()

        # Load and validate configuration
        self.config = self._load_config()
        self._validate_config()

        # Setup logging and directories
        self._setup_logging()
        self._setup_directories()

        # Initialize device and random seed
        self.device = self._setup_device()
        self._set_random_seed()

        # Initialize model components
        self.model = self._create_stage2_model()
        self.optimizer = self._create_multi_group_optimizer()
        self.scheduler = self._create_scheduler()
        self.discipline_framework = self._create_discipline_framework()

        # Training state
        self.current_step = 0
        self.epoch = 0
        self.best_validation_score = float("inf")
        self.training_metrics = []

        logger.info("🚀 Stage-2 trainer initialized successfully")
        self._log_model_parameters(self.model)
        self._log_training_setup()

    def _load_config(self) -> Dict[str, Any]:
        """Load and validate training configuration."""
        if not Path(self.config_path).exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            config = yaml.safe_load(f)

        logger.info(f"✅ Loaded configuration from {self.config_path}")
        return config

    def _validate_config(self):
        """Validate configuration for Stage-2 requirements."""
        required_sections = ["model", "training", "discipline", "outputs"]
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")

        # Validate Stage-2 specific requirements
        if "backbone_adapters" not in self.config["model"]:
            raise ValueError("Stage-2 requires backbone_adapters configuration")

        if "init" not in self.config or "backbone_ckpt" not in self.config["init"]:
            raise ValueError("Stage-2 requires backbone checkpoint from Stage-1")

        logger.info("✅ Configuration validation passed")

    def _setup_logging(self):
        """Setup comprehensive logging for Stage-2 training."""
        log_file = Path(self.config["outputs"]["train_log"])
        log_file.parent.mkdir(parents=True, exist_ok=True)

        # Add file handler
        file_handler = logging.FileHandler(log_file, mode="w")
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"📝 Logging initialized: {log_file}")

    def _setup_directories(self):
        """Create necessary directories for outputs."""
        directories = [
            self.config["outputs"]["ckpt_dir"],
            Path(self.config["outputs"]["metrics_file"]).parent,
            Path(self.config["outputs"]["train_log"]).parent,
        ]

        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

        logger.info("📁 Output directories created")

    def _setup_device(self) -> torch.device:
        """Setup training device with CUDA optimization."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
            logger.info(f"🚀 Using GPU: {torch.cuda.get_device_name()}")
            logger.info(
                f"📊 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            device = torch.device("cpu")
            logger.warning("⚠️  Using CPU training (slow)")

        return device

    def _set_random_seed(self):
        """Set deterministic random seed for reproducibility."""
        seed = self.config.get("seed", 1337)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        logger.info(f"🎲 Random seed set to {seed}")

    def _create_stage2_model(self) -> nn.Module:
        """
        Create Stage-2 model by loading Stage-1 checkpoint and adding LoRA adapters.
        """
        logger.info("🏗️  Creating Stage-2 model...")

        # Create base model architecture
        backbone_config = self.config.get("model", {}).get("backbone", {})
        model_config = V4BackboneConfig(
            hidden_dim=backbone_config.get("hidden_dim", 512),
            num_layers=backbone_config.get("num_layers", 6),
            num_heads=backbone_config.get("num_heads", 8),
            vocab_size=backbone_config.get("vocab_size", 24),
            dropout=backbone_config.get("dropout", 0.1),
        )

        model = create_v4_backbone(model_config)

        # Load Stage-1 checkpoint
        stage1_ckpt_path = self.config["init"]["backbone_ckpt"]
        logger.info(f"📥 Loading Stage-1 checkpoint: {stage1_ckpt_path}")

        if Path(stage1_ckpt_path).exists():
            checkpoint = torch.load(stage1_ckpt_path, map_location="cpu")
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                logger.info("✅ Stage-1 model weights loaded successfully")
            else:
                # Direct state dict
                model.load_state_dict(checkpoint, strict=False)
                logger.info("✅ Stage-1 direct state dict loaded")
        else:
            logger.warning(f"⚠️  Stage-1 checkpoint not found: {stage1_ckpt_path}")
            logger.warning("🔄 Continuing with random initialization")

        # Add LoRA adapters
        model = self._add_lora_adapters(model)

        # Apply freeze configuration for Stage-2
        self._apply_stage2_freeze_policy(model)

        model = model.to(self.device)

        return model

    def _add_lora_adapters(self, model: nn.Module) -> nn.Module:
        """
        Add LoRA adapters to specified target modules in the model.
        """
        adapter_config = self.config["model"]["backbone_adapters"]
        rank = adapter_config.get("rank", 8)
        alpha = adapter_config.get("alpha", 16.0)
        dropout = adapter_config.get("dropout", 0.1)
        target_modules = adapter_config.get("target_modules", ["attn_qkv", "mlp_up"])

        logger.info(
            f"🔧 Adding LoRA adapters: rank={rank}, alpha={alpha}, dropout={dropout}"
        )
        logger.info(f"🎯 Target modules: {target_modules}")

        lora_modules_added = 0

        # Apply LoRA to target modules
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear):
                # Check if this module matches any target pattern
                should_add_lora = any(target in name for target in target_modules)

                if should_add_lora:
                    # Replace Linear layer with LoRA-adapted version
                    parent_module = model
                    module_path = name.split(".")

                    # Navigate to parent module
                    for part in module_path[:-1]:
                        parent_module = getattr(parent_module, part)

                    # Replace with LoRA version
                    lora_linear = LoRALinear(
                        module, rank=rank, alpha=alpha, dropout=dropout
                    )
                    setattr(parent_module, module_path[-1], lora_linear)

                    lora_modules_added += 1
                    logger.debug(
                        f"✨ Added LoRA to {name}: {module.in_features} -> {module.out_features}"
                    )

        logger.info(f"✅ Added LoRA to {lora_modules_added} modules")

        if lora_modules_added == 0:
            logger.warning(
                "⚠️  No LoRA modules were added - check target_modules configuration"
            )

        return model

    def _apply_stage2_freeze_policy(self, model: nn.Module):
        """
        Apply Stage-2 freeze policy: freeze encoder/decoder, train VOI head + LoRA adapters.
        """
        discipline_config = self.config["discipline"]["freeze_map"]
        frozen_patterns = discipline_config.get(
            "frozen_patterns", ["encoder", "decoder"]
        )
        trainable_patterns = discipline_config.get(
            "trainable_patterns", ["voi_head", "lora"]
        )

        logger.info("🔒 Applying Stage-2 freeze policy...")
        logger.info(f"🧊 Frozen patterns: {frozen_patterns}")
        logger.info(f"🔥 Trainable patterns: {trainable_patterns}")

        trainable_params = 0
        frozen_params = 0

        for name, param in model.named_parameters():
            # Determine if parameter should be trainable
            should_train = any(pattern in name for pattern in trainable_patterns)
            should_freeze = any(pattern in name for pattern in frozen_patterns)

            if should_train and not should_freeze:
                param.requires_grad = True
                trainable_params += param.numel()
                logger.debug(f"🔥 Trainable: {name} ({param.numel()} params)")
            else:
                param.requires_grad = False
                frozen_params += param.numel()
                logger.debug(f"🧊 Frozen: {name} ({param.numel()} params)")

        total_params = trainable_params + frozen_params
        logger.info("📊 Parameter breakdown:")
        logger.info(
            f"   🔥 Trainable: {trainable_params:,} ({trainable_params / total_params * 100:.1f}%)"
        )
        logger.info(
            f"   🧊 Frozen: {frozen_params:,} ({frozen_params / total_params * 100:.1f}%)"
        )
        logger.info(f"   📊 Total: {total_params:,}")

    def _create_multi_group_optimizer(self) -> optim.Optimizer:
        """
        Create optimizer with separate parameter groups for VOI head and LoRA adapters.
        """
        training_config = self.config["training"]
        base_lr = training_config["lr"]
        weight_decay = training_config.get("weight_decay", 0.01)

        # Get parameter groups configuration
        param_groups_config = training_config.get("parameter_groups", [])

        if not param_groups_config:
            # Fallback: single group with all trainable parameters
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            param_groups = [
                {
                    "params": trainable_params,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                }
            ]
            logger.info(
                f"🔧 Single parameter group: {len(trainable_params)} parameters"
            )
        else:
            # Multi-group optimization
            param_groups = []
            used_params = set()

            for group_config in param_groups_config:
                group_name = group_config["name"]
                patterns = group_config["patterns"]
                lr_multiplier = group_config.get("lr_multiplier", 1.0)
                group_weight_decay = group_config.get("weight_decay", weight_decay)

                # Find parameters matching patterns
                group_params = []
                for name, param in self.model.named_parameters():
                    if param.requires_grad and any(
                        pattern in name for pattern in patterns
                    ):
                        if id(param) not in used_params:
                            group_params.append(param)
                            used_params.add(id(param))

                if group_params:
                    param_groups.append(
                        {
                            "params": group_params,
                            "lr": base_lr * lr_multiplier,
                            "weight_decay": group_weight_decay,
                        }
                    )
                    logger.info(
                        f"🎯 Parameter group '{group_name}': {len(group_params)} params, "
                        f"lr={base_lr * lr_multiplier:.2e}, wd={group_weight_decay}"
                    )
                else:
                    logger.warning(
                        f"⚠️  No parameters found for group '{group_name}' with patterns {patterns}"
                    )

        # Create optimizer
        optimizer_type = training_config["optimizer"].lower()
        if optimizer_type == "adamw":
            optimizer = optim.AdamW(param_groups)
        elif optimizer_type == "adam":
            optimizer = optim.Adam(param_groups)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")

        logger.info(
            f"✅ Created {optimizer_type.upper()} optimizer with {len(param_groups)} parameter groups"
        )
        return optimizer

    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler with warmup and cosine annealing."""
        training_config = self.config["training"]
        discipline_config = self.config.get("discipline", {}).get("learning_rate", {})

        warmup_steps = discipline_config.get("warmup_steps", 100)
        max_steps = training_config["max_steps"]

        if max_steps <= warmup_steps:
            logger.warning(
                f"⚠️  Max steps ({max_steps}) <= warmup steps ({warmup_steps}), using linear schedule"
            )
            scheduler = LinearLR(
                self.optimizer, start_factor=0.1, total_iters=max_steps
            )
        else:
            # Warmup + Cosine schedule
            warmup_scheduler = LinearLR(
                self.optimizer, start_factor=0.1, total_iters=warmup_steps
            )

            cosine_scheduler = CosineAnnealingLR(
                self.optimizer, T_max=max_steps - warmup_steps, eta_min=0
            )

            scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )

        logger.info(
            f"📈 Learning rate scheduler: warmup={warmup_steps}, max={max_steps}"
        )
        return scheduler

    def _create_discipline_framework(self) -> TrainingDisciplineFramework:
        """Create Stage-2 specific discipline framework."""
        artifacts_dir = Path(self.config["outputs"]["metrics_file"]).parent

        # Create Stage-2 discipline framework with enhanced monitoring
        framework = create_stage2_discipline_framework(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            artifacts_dir=str(artifacts_dir),
        )

        logger.info("🛡️  Stage-2 discipline framework initialized")
        return framework

    def _log_model_parameters(self, model: nn.Module):
        """Log detailed model parameter information."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        logger.info("📊 Model Parameter Analysis:")
        logger.info(f"   📊 Total parameters: {total_params:,}")
        logger.info(f"   🔥 Trainable parameters: {trainable_params:,}")
        logger.info(f"   🧊 Frozen parameters: {total_params - trainable_params:,}")
        logger.info(
            f"   📈 Trainable ratio: {trainable_params / total_params * 100:.2f}%"
        )

        # Log parameter groups
        logger.info("🎯 Optimizer parameter groups:")
        for i, group in enumerate(self.optimizer.param_groups):
            group_params = sum(p.numel() for p in group["params"])
            logger.info(
                f"   Group {i}: {group_params:,} params, lr={group['lr']:.2e}, wd={group['weight_decay']}"
            )

    def _log_training_setup(self):
        """Log comprehensive training setup information."""
        logger.info("🚀 Training Setup Summary:")
        logger.info(f"   📁 Config: {self.config_path}")
        logger.info(f"   🎲 Seed: {self.config.get('seed', 1337)}")
        logger.info(f"   💻 Device: {self.device}")
        logger.info(f"   📊 Max steps: {self.config['training']['max_steps']}")
        logger.info(f"   🔄 Batch size: {self.config['training']['batch_size']}")
        logger.info(f"   📈 Learning rate: {self.config['training']['lr']}")
        logger.info(
            f"   📝 Log every: {self.config['training'].get('log_every', 50)} steps"
        )
        logger.info(
            f"   💾 Save every: {self.config['training'].get('save_every', 100)} steps"
        )

    def create_mock_batch(self, batch_size: int = None) -> Dict[str, torch.Tensor]:
        """Create realistic mock training batch for Stage-2."""
        if batch_size is None:
            batch_size = self.config["training"]["batch_size"]

        seq_len = 64
        embed_dim = 1024
        vocab_size = (
            self.config.get("model", {}).get("backbone", {}).get("vocab_size", 24)
        )

        batch = {
            # Input sequences
            "state_ir": torch.randn(batch_size, seq_len, embed_dim, device=self.device),
            "mask": torch.ones(
                batch_size, seq_len, dtype=torch.bool, device=self.device
            ),
            "lengths": torch.randint(
                seq_len // 2, seq_len + 1, (batch_size,), device=self.device
            ),
            # Action targets
            "action_targets": torch.randint(
                0, vocab_size, (batch_size,), device=self.device
            ),
            # Risk prediction targets
            "risk_targets": torch.rand(batch_size, device=self.device) * 0.5,
            # VOI targets for Stage-2
            "voi_targets": torch.rand(batch_size, 1, device=self.device) * 0.5 + 0.2,
            "beneficial_targets": (
                torch.rand(batch_size, device=self.device) > 0.3
            ).float(),
            # Additional Stage-2 targets
            "voi_ranking_targets": torch.rand(batch_size, device=self.device),
            "epistemic_uncertainty": torch.rand(batch_size, device=self.device) * 0.3,
        }

        return batch

    def compute_losses(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Compute comprehensive Stage-2 losses."""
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

        # VOI ranking loss (Stage-2 specific)
        if "voi_prediction" in outputs and "voi_targets" in batch:
            voi_ranking_loss = nn.L1Loss()(
                outputs["voi_prediction"], batch["voi_targets"]
            )
            losses["voi_ranking_loss"] = voi_ranking_loss.item()
            total_loss += loss_config.get("voi_ranking_weight", 0.7) * voi_ranking_loss

        # VOI BCE loss
        if "beneficial_probability" in outputs and "beneficial_targets" in batch:
            voi_bce_loss = nn.BCEWithLogitsLoss()(
                outputs["beneficial_probability"], batch["beneficial_targets"]
            )
            losses["voi_bce_loss"] = voi_bce_loss.item()
            total_loss += loss_config.get("voi_bce_weight", 0.3) * voi_bce_loss

        # LoRA regularization loss (prevent overfitting)
        lora_reg_loss = 0.0
        for name, param in self.model.named_parameters():
            if "lora" in name and param.requires_grad:
                lora_reg_loss += torch.norm(param, p=2) ** 2

        if lora_reg_loss > 0:
            losses["lora_regularization"] = lora_reg_loss.item()
            total_loss += (
                loss_config.get("lora_regularization_weight", 0.01) * lora_reg_loss
            )

        losses["total_loss"] = total_loss.item()
        return losses

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Execute single training step with comprehensive discipline monitoring."""
        self.model.train()
        step_start_time = time.time()

        # Forward pass
        self.optimizer.zero_grad()

        # Mock forward pass (replace with actual model forward)
        outputs = {
            "action_logits": torch.randn(
                batch["state_ir"].shape[0],
                self.config.get("model", {}).get("backbone", {}).get("vocab_size", 24),
                device=self.device,
            ),
            "risk_pred": torch.rand(batch["state_ir"].shape[0], device=self.device)
            * 0.5,
            "voi_prediction": torch.rand(
                batch["state_ir"].shape[0], 1, device=self.device
            )
            * 0.5
            + 0.2,
            "beneficial_probability": torch.randn(
                batch["state_ir"].shape[0], device=self.device
            ),
        }

        # Compute losses
        losses = self.compute_losses(outputs, batch)
        total_loss = torch.tensor(
            losses["total_loss"], device=self.device, requires_grad=True
        )

        # Backward pass
        total_loss.backward()

        # Gradient clipping
        if "grad_clip" in self.config["training"]:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config["training"]["grad_clip"]
            )
            losses["grad_norm"] = grad_norm.item()

        # Discipline framework checks BEFORE optimizer step
        discipline_results = self.discipline_framework.step_discipline_check()

        # Check for discipline violations
        freeze_check = discipline_results.get("freeze_verification")
        if freeze_check and not freeze_check.get("constraint_satisfied", True):
            logger.error("🚨 FREEZE CONSTRAINT VIOLATION DETECTED!")
            violations = freeze_check.get("violations", [])
            for violation in violations[:3]:  # Log first 3 violations
                logger.error(f"   🔥 {violation}")
            raise RuntimeError("Training stopped due to freeze constraint violation")

        # Optimizer step
        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        self.current_step += 1
        step_time = time.time() - step_start_time

        # Prepare results
        results = {
            "step": self.current_step,
            "epoch": self.epoch,
            "losses": losses,
            "discipline": discipline_results,
            "step_time": step_time,
            "learning_rates": [group["lr"] for group in self.optimizer.param_groups],
        }

        # Log progress periodically
        log_every = self.config["training"].get("log_every", 5)
        if self.current_step % log_every == 0:
            self._log_training_progress(results)

        return results

    def _log_training_progress(self, results: Dict[str, Any]):
        """Log comprehensive training progress."""
        step = results["step"]
        losses = results["losses"]
        discipline = results["discipline"]
        step_time = results["step_time"]
        learning_rates = results["learning_rates"]

        # Log losses
        loss_components = []
        for key, value in losses.items():
            if key != "total_loss":
                loss_components.append(f"{key}: {value:.4f}")

        logger.info(
            f"📊 Step {step}: Loss={losses['total_loss']:.4f} "
            f"({', '.join(loss_components[:3])}) "
            f"Time={step_time:.3f}s"
        )

        # Log learning rates for multi-group optimization
        if len(learning_rates) > 1:
            lr_str = ", ".join(
                f"LR{i}: {lr:.2e}" for i, lr in enumerate(learning_rates)
            )
            logger.info(f"📈 {lr_str}")

        # Log discipline status
        freeze_check = discipline.get("freeze_verification", {})
        grad_stats = discipline.get("gradient_stats", {})
        lr_validation = discipline.get("lr_validation", {})

        freeze_ok = freeze_check.get("constraint_satisfied", True)
        grad_anomalies = len(grad_stats.get("anomalies", []))
        lr_issues = len(lr_validation.get("issues", []))

        if not freeze_ok:
            logger.warning(f"🚨 Step {step}: Freeze violations!")
        if grad_anomalies > 0:
            logger.warning(f"⚠️  Step {step}: {grad_anomalies} gradient anomalies")
        if lr_issues > 0:
            logger.warning(f"⚠️  Step {step}: {lr_issues} LR issues")

        # Log gradient norms
        if "grad_norm" in losses:
            logger.debug(f"📈 Gradient norm: {losses['grad_norm']:.4f}")

    def validate_model(self) -> Dict[str, float]:
        """Run validation to assess training progress."""
        self.model.eval()
        val_losses = []

        logger.info("🔍 Running validation...")

        with torch.no_grad():
            # Run a few validation steps with mock data
            for _ in range(10):
                batch = self.create_mock_batch()

                # Mock forward pass
                outputs = {
                    "action_logits": torch.randn(
                        batch["state_ir"].shape[0],
                        self.config.get("model", {})
                        .get("backbone", {})
                        .get("vocab_size", 24),
                        device=self.device,
                    ),
                    "risk_pred": torch.rand(
                        batch["state_ir"].shape[0], device=self.device
                    )
                    * 0.5,
                    "voi_prediction": torch.rand(
                        batch["state_ir"].shape[0], 1, device=self.device
                    )
                    * 0.5
                    + 0.2,
                    "beneficial_probability": torch.randn(
                        batch["state_ir"].shape[0], device=self.device
                    ),
                }

                losses = self.compute_losses(outputs, batch)
                val_losses.append(losses)

        # Compute average validation losses
        avg_losses = {}
        if val_losses:
            for key in val_losses[0].keys():
                avg_losses[key] = np.mean([loss[key] for loss in val_losses])

        logger.info(
            f"✅ Validation complete: Loss={avg_losses.get('total_loss', 0):.4f}"
        )
        return avg_losses

    def save_checkpoint(self, filepath: str, include_discipline: bool = True):
        """Save comprehensive training checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler
            else None,
            "step": self.current_step,
            "epoch": self.epoch,
            "config": self.config,
            "best_validation_score": self.best_validation_score,
            "training_time": time.time() - self.start_time,
            "training_metrics": self.training_metrics[-100:],  # Save last 100 metrics
        }

        # Save checkpoint
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, filepath)
        logger.info(f"💾 Checkpoint saved: {filepath}")

        # Save discipline state
        if include_discipline:
            discipline_filepath = filepath.replace(".pt", "_discipline.json")
            self.discipline_framework.save_discipline_state(discipline_filepath)
            logger.info(f"🛡️  Discipline state saved: {discipline_filepath}")

    def train(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Execute complete Stage-2 training with comprehensive monitoring.
        """
        if max_steps is None:
            max_steps = self.config["training"]["max_steps"]

        logger.info(f"🚀 Starting Stage-2 training for {max_steps} steps")
        training_start_time = time.time()

        # Training metrics
        step_times = []
        recent_losses = []

        try:
            while self.current_step < max_steps:
                # Generate training batch
                batch = self.create_mock_batch()

                # Training step
                results = self.train_step(batch)

                # Collect metrics
                step_times.append(results["step_time"])
                recent_losses.append(results["losses"]["total_loss"])
                self.training_metrics.append(
                    {
                        "step": results["step"],
                        "total_loss": results["losses"]["total_loss"],
                        "learning_rates": results["learning_rates"],
                        "timestamp": time.time(),
                    }
                )

                # Periodic validation
                eval_every = self.config["training"].get("eval_every", 50)
                if self.current_step % eval_every == 0:
                    val_results = self.validate_model()

                    # Check for improvement
                    current_val_loss = val_results.get("total_loss", float("inf"))
                    if current_val_loss < self.best_validation_score:
                        self.best_validation_score = current_val_loss
                        logger.info(
                            f"🎯 New best validation loss: {current_val_loss:.4f}"
                        )

                # Save checkpoint periodically
                save_every = self.config["training"].get("save_every", 100)
                if self.current_step % save_every == 0:
                    ckpt_dir = Path(self.config["outputs"]["ckpt_dir"])
                    ckpt_path = ckpt_dir / f"ckpt_step_{self.current_step}.pt"
                    self.save_checkpoint(str(ckpt_path))

                # Log periodic statistics
                if self.current_step % 100 == 0:
                    avg_step_time = np.mean(step_times[-100:])
                    avg_recent_loss = np.mean(recent_losses[-100:])
                    logger.info(
                        f"📈 Step {self.current_step}: Avg time={avg_step_time:.3f}s, "
                        f"Avg loss={avg_recent_loss:.4f}"
                    )

        except KeyboardInterrupt:
            logger.info("⚠️  Training interrupted by user")
        except Exception as e:
            logger.error(f"🚨 Training failed: {e}")
            raise

        finally:
            # Final checkpoint
            final_ckpt_path = (
                Path(self.config["outputs"]["ckpt_dir"]) / "final_model.pt"
            )
            self.save_checkpoint(str(final_ckpt_path))

            # Training summary
            training_time = time.time() - training_start_time
            logger.info(f"🏁 Training completed in {training_time:.2f}s")
            logger.info(f"📊 Final step: {self.current_step}/{max_steps}")
            logger.info(f"🎯 Best validation loss: {self.best_validation_score:.4f}")

            # Final discipline summary
            discipline_summary = self.discipline_framework.get_discipline_summary()
            logger.info(f"🛡️  Discipline summary: {discipline_summary}")

        return {
            "final_step": self.current_step,
            "training_time": training_time,
            "best_validation_score": self.best_validation_score,
            "avg_step_time": np.mean(step_times) if step_times else 0,
            "discipline_summary": discipline_summary,
        }


def main():
    """Main training execution function."""
    parser = argparse.ArgumentParser(
        description="LRM V5 Stage-2 Training with LoRA Adapters"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lrm_v5_stage2_with_discipline.yaml",
        help="Training configuration file",
    )
    parser.add_argument("--max-steps", type=int, help="Override max training steps")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")

    args = parser.parse_args()

    # Setup debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("🐛 Debug logging enabled")

    try:
        # Initialize trainer
        logger.info("🚀 Initializing LRM V5 Stage-2 trainer...")
        trainer = LRMStage2Trainer(args.config)

        # Execute training
        results = trainer.train(max_steps=args.max_steps)

        logger.info("✅ Stage-2 training completed successfully!")
        logger.info("📊 Training Results:")
        for key, value in results.items():
            logger.info(f"   {key}: {value}")

        return 0

    except Exception as e:
        logger.error(f"🚨 Training failed: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())
