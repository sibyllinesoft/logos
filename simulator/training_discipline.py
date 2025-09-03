"""
Training Discipline Framework for LRM Model

This module implements a comprehensive training discipline system with:
1. Freeze map system for stage-specific parameter isolation
2. Gradient monitoring with per-layer norm tracking
3. Learning rate discipline with per-parameter-group validation
4. Fail-fast mechanisms for training anomaly detection

The system ensures proper parameter isolation across training stages and provides
comprehensive monitoring and fail-fast behavior for training anomalies.
"""

import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


logger = logging.getLogger(__name__)


@dataclass
class FreezeMapConfig:
    """Configuration for parameter freeze maps."""

    stage_1_frozen: List[str] = field(
        default_factory=lambda: ["encoder", "decoder", "backbone"]
    )
    stage_1_trainable: List[str] = field(default_factory=lambda: ["voi_head"])

    stage_2_frozen: List[str] = field(default_factory=lambda: ["encoder", "decoder"])
    stage_2_trainable: List[str] = field(default_factory=lambda: ["voi_head", "lora_"])

    # Verification settings
    gradient_check_interval: int = 10  # Check every N steps
    fail_on_forbidden_gradients: bool = True
    tolerance: float = 1e-8  # Tolerance for "zero" gradients


@dataclass
class GradientMonitorConfig:
    """Configuration for gradient monitoring."""

    log_interval: int = 10  # Log every N steps
    save_interval: int = 100  # Save to disk every N steps

    # Thresholds for anomaly detection
    grad_norm_explosion_threshold: float = 100.0
    grad_norm_vanishing_threshold: float = 1e-6

    # Storage settings
    artifacts_dir: str = "artifacts/metrics"
    stage_1_filename: str = "gradnorms_stage1.json"
    stage_2_filename: str = "gradnorms_stage2.json"

    # What to monitor
    monitor_layer_norms: bool = True
    monitor_parameter_groups: bool = True
    monitor_individual_params: bool = False  # Can be expensive


@dataclass
class LearningRateConfig:
    """Configuration for learning rate discipline."""

    warmup_steps: int = 100
    cosine_schedule_tolerance: float = 1e-4

    # Validation settings
    check_interval: int = 10
    require_nonzero_updates: bool = True
    min_update_magnitude: float = 1e-10

    # Per-parameter-group settings
    log_per_group_rates: bool = True


class ParameterFreezeMap:
    """Manages parameter freezing based on training stage."""

    def __init__(self, model: nn.Module, config: FreezeMapConfig):
        self.model = model
        self.config = config
        self.current_stage: Optional[int] = None
        self.frozen_params: Set[str] = set()
        self.trainable_params: Set[str] = set()

        # Cache parameter names for efficiency
        self.all_param_names = {name for name, _ in model.named_parameters()}

        logger.info(
            f"Parameter freeze map initialized with {len(self.all_param_names)} parameters"
        )

    def apply_stage_freeze_map(self, stage: int) -> Dict[str, Any]:
        """Apply freeze map for specified training stage.

        Args:
            stage: Training stage (1 or 2)

        Returns:
            Dictionary with freeze operation statistics
        """
        if stage not in [1, 2]:
            raise ValueError(f"Invalid stage {stage}. Must be 1 or 2.")

        self.current_stage = stage

        if stage == 1:
            frozen_patterns = self.config.stage_1_frozen
            trainable_patterns = self.config.stage_1_trainable
        else:  # stage == 2
            frozen_patterns = self.config.stage_2_frozen
            trainable_patterns = self.config.stage_2_trainable

        # First, freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Then unfreeze trainable parameters
        self.frozen_params.clear()
        self.trainable_params.clear()

        trainable_count = 0
        frozen_count = 0

        for name, param in self.model.named_parameters():
            should_train = any(pattern in name for pattern in trainable_patterns)
            should_freeze = any(pattern in name for pattern in frozen_patterns)

            if should_train and should_freeze:
                warnings.warn(
                    f"Parameter {name} matches both freeze and trainable patterns. Freezing by default."
                )
                should_train = False

            if should_train:
                param.requires_grad = True
                self.trainable_params.add(name)
                trainable_count += 1
                logger.debug(f"Stage {stage}: Unfrozen parameter {name}")
            else:
                param.requires_grad = False
                self.frozen_params.add(name)
                frozen_count += 1

        stats = {
            "stage": stage,
            "trainable_count": trainable_count,
            "frozen_count": frozen_count,
            "trainable_params": list(self.trainable_params),
            "frozen_params": list(self.frozen_params),
        }

        logger.info(
            f"Stage {stage}: {trainable_count} trainable, {frozen_count} frozen parameters"
        )
        return stats

    def verify_freeze_constraints(self, step: int) -> Dict[str, Any]:
        """Verify that frozen parameters have zero gradients.

        Args:
            step: Current training step

        Returns:
            Verification results dictionary

        Raises:
            RuntimeError: If forbidden parameters have non-zero gradients and fail_on_forbidden_gradients is True
        """
        violations = []
        max_forbidden_grad = 0.0

        for name, param in self.model.named_parameters():
            if name in self.frozen_params and param.grad is not None:
                grad_norm = param.grad.norm().item()
                if grad_norm > self.config.tolerance:
                    violations.append(
                        {"parameter": name, "grad_norm": grad_norm, "step": step}
                    )
                    max_forbidden_grad = max(max_forbidden_grad, grad_norm)

        results = {
            "step": step,
            "stage": self.current_stage,
            "violations": violations,
            "max_forbidden_grad": max_forbidden_grad,
            "constraint_satisfied": len(violations) == 0,
        }

        if violations:
            violation_summary = f"{len(violations)} parameters with forbidden gradients (max norm: {max_forbidden_grad:.2e})"
            if self.config.fail_on_forbidden_gradients:
                logger.error(f"Step {step}: {violation_summary}")
                raise RuntimeError(f"Freeze constraint violation: {violation_summary}")
            else:
                logger.warning(f"Step {step}: {violation_summary}")
        else:
            logger.debug(f"Step {step}: All freeze constraints satisfied")

        return results


class GradientMonitor:
    """Monitors gradient statistics and detects anomalies."""

    def __init__(self, model: nn.Module, config: GradientMonitorConfig):
        self.model = model
        self.config = config

        # Create artifacts directory
        self.artifacts_dir = Path(config.artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Storage for gradient statistics
        self.gradient_history: Dict[str, List[Dict[str, Any]]] = {}
        self.current_stage: Optional[int] = None

        logger.info(
            f"Gradient monitor initialized. Artifacts dir: {self.artifacts_dir}"
        )

    def set_stage(self, stage: int):
        """Set current training stage."""
        self.current_stage = stage
        logger.info(f"Gradient monitor set to stage {stage}")

    def record_gradients(self, step: int, optimizer: Optimizer) -> Dict[str, Any]:
        """Record gradient statistics for current step.

        Args:
            step: Current training step
            optimizer: The optimizer (used to get parameter groups)

        Returns:
            Dictionary with gradient statistics
        """
        stats = {
            "step": step,
            "stage": self.current_stage,
            "timestamp": time.time(),
            "layer_norms": {},
            "parameter_group_norms": {},
            "individual_params": {},
            "anomalies": [],
        }

        # Monitor layer-wise gradient norms
        if self.config.monitor_layer_norms:
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    stats["layer_norms"][name] = grad_norm

                    # Check for anomalies
                    if grad_norm > self.config.grad_norm_explosion_threshold:
                        stats["anomalies"].append(
                            {
                                "type": "gradient_explosion",
                                "parameter": name,
                                "grad_norm": grad_norm,
                                "threshold": self.config.grad_norm_explosion_threshold,
                            }
                        )
                    elif (
                        grad_norm < self.config.grad_norm_vanishing_threshold
                        and param.requires_grad
                    ):
                        stats["anomalies"].append(
                            {
                                "type": "gradient_vanishing",
                                "parameter": name,
                                "grad_norm": grad_norm,
                                "threshold": self.config.grad_norm_vanishing_threshold,
                            }
                        )

        # Monitor parameter group gradient norms
        if self.config.monitor_parameter_groups:
            for i, param_group in enumerate(optimizer.param_groups):
                group_norm = 0.0
                param_count = 0

                for param in param_group["params"]:
                    if param.grad is not None:
                        group_norm += param.grad.norm().item() ** 2
                        param_count += 1

                if param_count > 0:
                    group_norm = group_norm**0.5  # RMS norm
                    stats["parameter_group_norms"][f"group_{i}"] = {
                        "norm": group_norm,
                        "param_count": param_count,
                        "lr": param_group["lr"],
                    }

        # Monitor individual parameters (expensive, usually disabled)
        if self.config.monitor_individual_params:
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    stats["individual_params"][name] = {
                        "grad_norm": param.grad.norm().item(),
                        "param_norm": param.data.norm().item(),
                        "requires_grad": param.requires_grad,
                    }

        # Store in history
        stage_key = (
            f"stage_{self.current_stage}" if self.current_stage else "unknown_stage"
        )
        if stage_key not in self.gradient_history:
            self.gradient_history[stage_key] = []
        self.gradient_history[stage_key].append(stats)

        # Log if needed
        if step % self.config.log_interval == 0:
            self._log_gradient_summary(stats)

        # Save to disk if needed
        if step % self.config.save_interval == 0:
            self._save_gradient_history()

        # Report anomalies
        if stats["anomalies"]:
            logger.warning(
                f"Step {step}: Detected {len(stats['anomalies'])} gradient anomalies"
            )
            for anomaly in stats["anomalies"]:
                logger.warning(
                    f"  {anomaly['type']}: {anomaly['parameter']} (norm={anomaly['grad_norm']:.2e})"
                )

        return stats

    def _log_gradient_summary(self, stats: Dict[str, Any]):
        """Log summary of gradient statistics."""
        layer_norms = stats["layer_norms"]
        if layer_norms:
            max_norm = max(layer_norms.values())
            min_norm = min(layer_norms.values())
            avg_norm = sum(layer_norms.values()) / len(layer_norms)

            logger.info(
                f"Step {stats['step']}: Grad norms - avg: {avg_norm:.2e}, "
                f"min: {min_norm:.2e}, max: {max_norm:.2e}"
            )

    def _save_gradient_history(self):
        """Save gradient history to disk."""
        for stage_key, history in self.gradient_history.items():
            if self.current_stage == 1:
                filename = self.config.stage_1_filename
            elif self.current_stage == 2:
                filename = self.config.stage_2_filename
            else:
                filename = f"gradnorms_{stage_key}.json"

            filepath = self.artifacts_dir / filename

            try:
                with open(filepath, "w") as f:
                    json.dump(history, f, indent=2)
                logger.debug(f"Saved gradient history to {filepath}")
            except Exception as e:
                logger.error(f"Failed to save gradient history to {filepath}: {e}")

    def get_recent_anomalies(self, last_n_steps: int = 10) -> List[Dict[str, Any]]:
        """Get anomalies from recent steps."""
        anomalies = []
        stage_key = (
            f"stage_{self.current_stage}" if self.current_stage else "unknown_stage"
        )

        if stage_key in self.gradient_history:
            recent_history = self.gradient_history[stage_key][-last_n_steps:]
            for step_data in recent_history:
                anomalies.extend(step_data["anomalies"])

        return anomalies


class LearningRateDiscipline:
    """Enforces learning rate discipline and validation."""

    def __init__(
        self,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler],
        config: LearningRateConfig,
    ):
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config

        # Track learning rates
        self.lr_history: List[Dict[str, Any]] = []

        logger.info(
            f"Learning rate discipline initialized with {len(optimizer.param_groups)} parameter groups"
        )

    def validate_learning_rates(self, step: int) -> Dict[str, Any]:
        """Validate learning rates and schedules.

        Args:
            step: Current training step

        Returns:
            Validation results dictionary
        """
        current_lrs = [group["lr"] for group in self.optimizer.param_groups]

        validation = {
            "step": step,
            "learning_rates": current_lrs,
            "warmup_complete": step >= self.config.warmup_steps,
            "issues": [],
        }

        # Check for zero learning rates (except during warmup)
        if step >= self.config.warmup_steps:
            for i, lr in enumerate(current_lrs):
                if lr <= 0:
                    validation["issues"].append(
                        f"Parameter group {i} has zero/negative learning rate: {lr}"
                    )

        # Validate cosine schedule if scheduler is available
        if self.scheduler and hasattr(self.scheduler, "get_last_lr"):
            expected_lrs = self.scheduler.get_last_lr()
            for i, (actual, expected) in enumerate(zip(current_lrs, expected_lrs)):
                diff = abs(actual - expected)
                if diff > self.config.cosine_schedule_tolerance:
                    validation["issues"].append(
                        f"Parameter group {i} LR mismatch: "
                        f"actual={actual:.2e}, expected={expected:.2e}, diff={diff:.2e}"
                    )

        # Store history
        lr_record = {
            "step": step,
            "timestamp": time.time(),
            "learning_rates": current_lrs,
            "issues": validation["issues"],
        }

        if self.config.log_per_group_rates:
            for i, lr in enumerate(current_lrs):
                lr_record[f"group_{i}_lr"] = lr

        self.lr_history.append(lr_record)

        # Log validation results
        if step % self.config.check_interval == 0:
            if validation["issues"]:
                logger.warning(
                    f"Step {step}: Learning rate issues: {validation['issues']}"
                )
            else:
                logger.debug(f"Step {step}: Learning rate validation passed")

            if self.config.log_per_group_rates:
                lr_str = ", ".join(
                    f"group_{i}: {lr:.2e}" for i, lr in enumerate(current_lrs)
                )
                logger.info(f"Step {step}: Learning rates - {lr_str}")

        return validation

    def check_parameter_updates(
        self, step: int, prev_params: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Check that parameters are actually being updated.

        Args:
            step: Current training step
            prev_params: Parameters from previous step

        Returns:
            Update check results
        """
        results = {
            "step": step,
            "total_params": 0,
            "updated_params": 0,
            "update_magnitudes": {},
            "issues": [],
        }

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in prev_params:
                prev_param = prev_params[name]
                update_magnitude = (param.data - prev_param).norm().item()

                results["total_params"] += 1
                results["update_magnitudes"][name] = update_magnitude

                if update_magnitude > self.config.min_update_magnitude:
                    results["updated_params"] += 1
                elif (
                    self.config.require_nonzero_updates
                    and step >= self.config.warmup_steps
                ):
                    results["issues"].append(
                        f"Parameter {name} not updating (magnitude: {update_magnitude:.2e})"
                    )

        # Log results
        if results["issues"]:
            logger.warning(
                f"Step {step}: {len(results['issues'])} parameters not updating"
            )
        else:
            update_rate = (
                results["updated_params"] / max(results["total_params"], 1) * 100
            )
            logger.debug(f"Step {step}: {update_rate:.1f}% of parameters updating")

        return results


class TrainingDisciplineFramework:
    """Main framework coordinating all training discipline components."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler] = None,
        freeze_config: Optional[FreezeMapConfig] = None,
        gradient_config: Optional[GradientMonitorConfig] = None,
        lr_config: Optional[LearningRateConfig] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Initialize components
        self.freeze_map = ParameterFreezeMap(model, freeze_config or FreezeMapConfig())
        self.gradient_monitor = GradientMonitor(
            model, gradient_config or GradientMonitorConfig()
        )
        self.lr_discipline = LearningRateDiscipline(
            optimizer, scheduler, lr_config or LearningRateConfig()
        )

        # State tracking
        self.current_stage: Optional[int] = None
        self.step_count = 0
        self.prev_params: Dict[str, torch.Tensor] = {}

        logger.info("Training discipline framework initialized")

    def begin_stage(self, stage: int) -> Dict[str, Any]:
        """Begin a training stage with appropriate discipline enforcement.

        Args:
            stage: Training stage (1 or 2)

        Returns:
            Stage initialization results
        """
        logger.info(f"Beginning training stage {stage}")

        self.current_stage = stage
        self.gradient_monitor.set_stage(stage)

        # Apply freeze map
        freeze_stats = self.freeze_map.apply_stage_freeze_map(stage)

        # Store initial parameters for update tracking
        self._store_current_parameters()

        results = {
            "stage": stage,
            "freeze_stats": freeze_stats,
            "timestamp": time.time(),
        }

        logger.info(
            f"Stage {stage} initialized: {freeze_stats['trainable_count']} trainable parameters"
        )
        return results

    def step_discipline_check(self) -> Dict[str, Any]:
        """Perform discipline checks for current training step.

        Returns:
            Combined discipline check results
        """
        self.step_count += 1

        results = {
            "step": self.step_count,
            "stage": self.current_stage,
            "timestamp": time.time(),
            "freeze_verification": None,
            "gradient_stats": None,
            "lr_validation": None,
            "parameter_updates": None,
        }

        # Freeze constraint verification
        if self.step_count % self.freeze_map.config.gradient_check_interval == 0:
            results["freeze_verification"] = self.freeze_map.verify_freeze_constraints(
                self.step_count
            )

        # Gradient monitoring
        results["gradient_stats"] = self.gradient_monitor.record_gradients(
            self.step_count, self.optimizer
        )

        # Learning rate validation
        results["lr_validation"] = self.lr_discipline.validate_learning_rates(
            self.step_count
        )

        # Parameter update checking
        if (
            self.prev_params
            and self.step_count % self.lr_discipline.config.check_interval == 0
        ):
            results["parameter_updates"] = self.lr_discipline.check_parameter_updates(
                self.step_count, self.prev_params
            )
            self._store_current_parameters()

        return results

    def _store_current_parameters(self):
        """Store current parameter values for update tracking."""
        self.prev_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def get_discipline_summary(self) -> Dict[str, Any]:
        """Get comprehensive discipline summary."""
        summary = {
            "current_stage": self.current_stage,
            "total_steps": self.step_count,
            "freeze_map_status": {
                "trainable_params": len(self.freeze_map.trainable_params),
                "frozen_params": len(self.freeze_map.frozen_params),
            },
            "recent_gradient_anomalies": self.gradient_monitor.get_recent_anomalies(
                last_n_steps=20
            ),
            "lr_history_length": len(self.lr_discipline.lr_history),
        }

        return summary

    def save_discipline_state(self, filepath: Union[str, Path]):
        """Save complete discipline state to disk."""
        filepath = Path(filepath)

        state = {
            "framework_config": {
                "current_stage": self.current_stage,
                "step_count": self.step_count,
            },
            "freeze_map": {
                "trainable_params": list(self.freeze_map.trainable_params),
                "frozen_params": list(self.freeze_map.frozen_params),
            },
            "gradient_history": self.gradient_monitor.gradient_history,
            "lr_history": self.lr_discipline.lr_history,
            "timestamp": time.time(),
        }

        try:
            with open(filepath, "w") as f:
                json.dump(state, f, indent=2)
            logger.info(f"Saved training discipline state to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save discipline state to {filepath}: {e}")


# Convenience functions for common usage patterns


def create_stage1_discipline_framework(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler] = None,
    artifacts_dir: str = "artifacts/metrics",
) -> TrainingDisciplineFramework:
    """Create discipline framework configured for Stage 1 training."""

    freeze_config = FreezeMapConfig(
        stage_1_frozen=["encoder", "decoder", "backbone"],
        stage_1_trainable=["voi_head"],
        gradient_check_interval=10,
        fail_on_forbidden_gradients=True,
    )

    gradient_config = GradientMonitorConfig(
        artifacts_dir=artifacts_dir, log_interval=10, save_interval=100
    )

    lr_config = LearningRateConfig(warmup_steps=50, check_interval=10)

    framework = TrainingDisciplineFramework(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        freeze_config=freeze_config,
        gradient_config=gradient_config,
        lr_config=lr_config,
    )

    framework.begin_stage(1)
    return framework


def create_stage2_discipline_framework(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler] = None,
    artifacts_dir: str = "artifacts/metrics",
) -> TrainingDisciplineFramework:
    """Create discipline framework configured for Stage 2 training."""

    freeze_config = FreezeMapConfig(
        stage_2_frozen=["encoder", "decoder"],
        stage_2_trainable=["voi_head", "lora_"],
        gradient_check_interval=10,
        fail_on_forbidden_gradients=True,
    )

    gradient_config = GradientMonitorConfig(
        artifacts_dir=artifacts_dir, log_interval=10, save_interval=100
    )

    lr_config = LearningRateConfig(warmup_steps=100, check_interval=10)

    framework = TrainingDisciplineFramework(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        freeze_config=freeze_config,
        gradient_config=gradient_config,
        lr_config=lr_config,
    )

    framework.begin_stage(2)
    return framework
