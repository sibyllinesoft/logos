#!/usr/bin/env python3
"""
Training Pipeline Integration for Data Contract Validation

Provides hooks and decorators to integrate data contract validation
with the existing LRM training pipeline. Ensures data quality gates
are enforced before training execution.
"""

import functools
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
import yaml

from .data_contracts import validate_training_data, DataQualityAssurance, ValidationConfig

logger = logging.getLogger(__name__)


class DataContractValidationError(Exception):
    """Raised when data contract validation fails."""
    pass


class TrainingDataValidator:
    """
    Integration layer for training pipeline data validation.
    Provides decorators and hooks to ensure data quality before training.
    """
    
    def __init__(self, config: ValidationConfig = None):
        self.config = config or ValidationConfig()
        self.validation_cache: Dict[str, bool] = {}
        
    def validate_config(self, config_path: str, stage: str = "stage1") -> bool:
        """
        Validate training configuration and associated data files.
        
        Args:
            config_path: Path to training configuration YAML
            stage: Training stage identifier
            
        Returns:
            True if validation passes, False otherwise
        """
        cache_key = f"{config_path}:{stage}"
        
        # Check cache first (for efficiency during development)
        if cache_key in self.validation_cache:
            logger.info(f"Using cached validation result for {cache_key}")
            return self.validation_cache[cache_key]
        
        logger.info(f"Validating training data for config: {config_path}, stage: {stage}")
        
        try:
            # Load and parse configuration
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Extract data paths
            data_paths = self._extract_data_paths(config)
            if not data_paths:
                logger.error("No data paths found in training configuration")
                self.validation_cache[cache_key] = False
                return False
            
            # Run comprehensive validation
            qa_pipeline = DataQualityAssurance(self.config)
            result = qa_pipeline.run_full_validation(
                data_paths=data_paths,
                output_dir=f"artifacts/audits/{stage}"
            )
            
            # Cache and return result
            self.validation_cache[cache_key] = result.passed
            
            if result.passed:
                logger.info("✅ Training data validation PASSED")
            else:
                logger.error("❌ Training data validation FAILED")
                logger.error("Errors:")
                for error in result.errors[:5]:  # Show first 5 errors
                    logger.error(f"  - {error}")
                if len(result.errors) > 5:
                    logger.error(f"  ... and {len(result.errors) - 5} more errors")
            
            return result.passed
            
        except Exception as e:
            logger.error(f"Validation failed with exception: {e}")
            self.validation_cache[cache_key] = False
            return False
    
    def _extract_data_paths(self, config: Dict[str, Any]) -> List[str]:
        """Extract data file paths from training configuration."""
        data_paths = []
        
        if 'data' in config:
            data_section = config['data']
            
            # Handle different data path formats
            for key, paths in data_section.items():
                if isinstance(paths, list):
                    data_paths.extend(paths)
                elif isinstance(paths, str):
                    data_paths.append(paths)
                elif isinstance(paths, dict):
                    # Handle nested data configurations
                    for nested_key, nested_paths in paths.items():
                        if isinstance(nested_paths, list):
                            data_paths.extend(nested_paths)
                        elif isinstance(nested_paths, str):
                            data_paths.append(nested_paths)
        
        # Expand glob patterns to actual files
        expanded_paths = []
        for path_pattern in data_paths:
            if '*' in path_pattern:
                from glob import glob
                expanded_paths.extend(glob(path_pattern))
            else:
                expanded_paths.append(path_pattern)
        
        # Filter to existing files
        existing_paths = []
        for path in expanded_paths:
            if Path(path).exists():
                existing_paths.append(path)
            else:
                logger.warning(f"Data file not found: {path}")
        
        logger.info(f"Found {len(existing_paths)} data files for validation")
        return existing_paths


# Global validator instance
_global_validator = TrainingDataValidator()


def require_valid_data(stage: str = "stage1", 
                      config_key: str = "config_path",
                      strict: bool = True):
    """
    Decorator to enforce data contract validation before training execution.
    
    Args:
        stage: Training stage identifier
        config_key: Keyword argument name containing config path
        strict: If True, raise exception on validation failure; if False, log warning
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Extract config path
            config_path = kwargs.get(config_key)
            if not config_path:
                # Try to find config path in positional arguments
                if args:
                    config_path = args[0]
            
            if not config_path:
                message = f"No configuration path found for data validation (looking for '{config_key}')"
                if strict:
                    raise DataContractValidationError(message)
                else:
                    logger.warning(message)
                    return func(*args, **kwargs)
            
            # Validate data
            validation_passed = _global_validator.validate_config(config_path, stage)
            
            if not validation_passed:
                message = f"Data contract validation failed for {config_path} (stage: {stage})"
                if strict:
                    raise DataContractValidationError(message)
                else:
                    logger.warning(message)
            
            return func(*args, **kwargs)
        
        return wrapper
    return decorator


def validate_before_training(config_path: str, stage: str = "stage1") -> None:
    """
    Standalone validation function for training scripts.
    Exits with error code 1 if validation fails.
    
    Args:
        config_path: Path to training configuration
        stage: Training stage identifier
    """
    logger.info(f"Running data contract validation before training")
    
    validation_passed = _global_validator.validate_config(config_path, stage)
    
    if not validation_passed:
        logger.error("❌ TRAINING BLOCKED: Data contract validation failed")
        logger.error("Fix data quality issues before proceeding with training")
        sys.exit(1)
    else:
        logger.info("✅ Data contract validation passed - training can proceed")


def patch_training_scripts():
    """
    Monkey-patch existing training scripts to include data validation.
    This provides backward compatibility while enforcing data contracts.
    """
    import importlib
    import types
    
    # List of training modules to patch
    training_modules = [
        'scripts.train_lrm',
        'scripts.train_lrm_v4_backbone',
        'scripts.train_voi_head',
    ]
    
    logger.info("Patching training scripts with data contract validation")
    
    for module_name in training_modules:
        try:
            # Import module
            module = importlib.import_module(module_name)
            
            # Find main/train functions to patch
            for attr_name in ['main', 'train', 'train_model']:
                if hasattr(module, attr_name):
                    original_func = getattr(module, attr_name)
                    
                    # Create wrapper with validation
                    @functools.wraps(original_func)
                    def validation_wrapper(*args, **kwargs):
                        # Try to extract config path from arguments
                        config_path = None
                        if 'config' in kwargs:
                            config_path = kwargs['config']
                        elif args:
                            config_path = args[0]
                        
                        if config_path:
                            validate_before_training(config_path)
                        
                        return original_func(*args, **kwargs)
                    
                    # Replace function
                    setattr(module, attr_name, validation_wrapper)
                    logger.info(f"Patched {module_name}.{attr_name} with data validation")
                    
        except ImportError:
            logger.debug(f"Could not import {module_name} for patching")
        except Exception as e:
            logger.warning(f"Failed to patch {module_name}: {e}")


def create_validation_config(
    r2_threshold: float = 0.97,
    kendall_tau_threshold: float = 0.6,
    max_missing_rate: float = 0.01,
    ambiguity_rate_threshold: float = 0.05
) -> ValidationConfig:
    """
    Create validation configuration for training pipeline integration.
    
    Args:
        r2_threshold: Minimum R² score for golden alignment
        kendall_tau_threshold: Minimum Kendall τ for golden alignment
        max_missing_rate: Maximum allowed missing field rate
        ambiguity_rate_threshold: Maximum allowed ambiguity rate
        
    Returns:
        ValidationConfig instance
    """
    return ValidationConfig(
        r2_threshold=r2_threshold,
        kendall_tau_threshold=kendall_tau_threshold,
        max_missing_rate=max_missing_rate,
        ambiguity_rate_threshold=ambiguity_rate_threshold
    )


# Training stage specific configurations
STAGE_CONFIGS = {
    'stage1': ValidationConfig(
        r2_threshold=0.95,  # Slightly relaxed for initial training
        kendall_tau_threshold=0.55,
        max_missing_rate=0.02,
        ambiguity_rate_threshold=0.08
    ),
    'stage2': ValidationConfig(
        r2_threshold=0.97,  # Stricter for fine-tuning
        kendall_tau_threshold=0.6,
        max_missing_rate=0.01,
        ambiguity_rate_threshold=0.05
    ),
    'evaluation': ValidationConfig(
        r2_threshold=0.98,  # Strictest for evaluation
        kendall_tau_threshold=0.65,
        max_missing_rate=0.005,
        ambiguity_rate_threshold=0.03
    )
}


def get_stage_validator(stage: str) -> TrainingDataValidator:
    """Get validator with stage-specific configuration."""
    config = STAGE_CONFIGS.get(stage, ValidationConfig())
    return TrainingDataValidator(config)


# Auto-patch on import (optional - can be disabled)
AUTO_PATCH_ENABLED = False

if AUTO_PATCH_ENABLED:
    try:
        patch_training_scripts()
        logger.info("Training scripts auto-patched with data contract validation")
    except Exception as e:
        logger.warning(f"Auto-patching failed: {e}")


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Training data validation")
    parser.add_argument('config_path', help='Path to training configuration')
    parser.add_argument('--stage', default='stage1', help='Training stage')
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    validate_before_training(args.config_path, args.stage)