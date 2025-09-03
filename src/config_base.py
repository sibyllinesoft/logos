#!/usr/bin/env python3
"""
Unified Configuration Base Classes

Provides standardized configuration patterns to address semantic drift
across the codebase. All new configuration classes should inherit from
these base classes.

See ADR-001 for design decisions and migration strategy.
"""

import json
import yaml
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Type, TypeVar
import warnings

T = TypeVar('T', bound='BaseConfig')


@dataclass
class ValidationResult:
    """Standardized validation result across all components."""
    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_error(self, message: str):
        """Add an error message."""
        self.errors.append(message)
        self.passed = False
    
    def add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
    
    def merge(self, other: 'ValidationResult'):
        """Merge another validation result."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.metadata.update(other.metadata)
        if not other.passed:
            self.passed = False


@dataclass
class BaseConfig(ABC):
    """
    Base class for all configuration objects.
    
    Provides consistent interfaces for validation, serialization,
    and loading from files.
    """
    
    def validate(self) -> ValidationResult:
        """
        Validate configuration parameters.
        
        Returns:
            ValidationResult with any errors or warnings
        """
        result = ValidationResult(passed=True)
        
        # Run standard validations
        self._validate_required_fields(result)
        self._validate_types(result)
        
        # Run custom validations
        self._validate_custom(result)
        
        return result
    
    def _validate_required_fields(self, result: ValidationResult):
        """Validate that required fields are present and non-None."""
        # Override in subclasses to specify required fields
        pass
    
    def _validate_types(self, result: ValidationResult):
        """Validate that fields have expected types."""
        # Basic type validation - override for custom logic
        pass
    
    @abstractmethod
    def _validate_custom(self, result: ValidationResult):
        """Custom validation logic specific to the config type."""
        pass
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        """
        Serialize configuration to JSON.
        
        Args:
            path: Optional file path to write JSON
            
        Returns:
            JSON string representation
        """
        data = self.to_dict()
        json_str = json.dumps(data, indent=2)
        
        if path:
            Path(path).write_text(json_str)
        
        return json_str
    
    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        """
        Serialize configuration to YAML.
        
        Args:
            path: Optional file path to write YAML
            
        Returns:
            YAML string representation
        """
        data = self.to_dict()
        yaml_str = yaml.dump(data, default_flow_style=False, indent=2)
        
        if path:
            Path(path).write_text(yaml_str)
            
        return yaml_str
    
    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
        """
        Create configuration from dictionary.
        
        Args:
            data: Dictionary with configuration parameters
            
        Returns:
            Configuration instance
        """
        # Filter out unknown fields to avoid TypeError
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        
        unknown_fields = set(data.keys()) - valid_fields
        if unknown_fields:
            warnings.warn(
                f"Unknown configuration fields ignored: {unknown_fields}",
                UserWarning,
                stacklevel=2
            )
        
        return cls(**filtered_data)
    
    @classmethod
    def from_json(cls: Type[T], path: Union[str, Path]) -> T:
        """
        Load configuration from JSON file.
        
        Args:
            path: Path to JSON configuration file
            
        Returns:
            Configuration instance
        """
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)
    
    @classmethod
    def from_yaml(cls: Type[T], path: Union[str, Path]) -> T:
        """
        Load configuration from YAML file.
        
        Args:
            path: Path to YAML configuration file
            
        Returns:
            Configuration instance
        """
        data = yaml.safe_load(Path(path).read_text())
        return cls.from_dict(data)
    
    @classmethod
    def from_file(cls: Type[T], path: Union[str, Path]) -> T:
        """
        Load configuration from file (auto-detect format).
        
        Args:
            path: Path to configuration file (.json, .yaml, .yml)
            
        Returns:
            Configuration instance
        """
        path = Path(path)
        suffix = path.suffix.lower()
        
        if suffix == '.json':
            return cls.from_json(path)
        elif suffix in ['.yaml', '.yml']:
            return cls.from_yaml(path)
        else:
            raise ValueError(f"Unsupported configuration file format: {suffix}")


@dataclass
class TrainingConfig(BaseConfig):
    """Standard training configuration pattern."""
    
    # Data parameters
    data_path: Optional[str] = None
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    # Training parameters 
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    
    # Output parameters
    output_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    log_interval: int = 100
    
    # Compute parameters
    device: str = "auto"
    num_workers: int = 4
    mixed_precision: bool = False
    
    # Debug parameters
    debug: bool = False
    mock: bool = False
    verbose: bool = True
    
    def _validate_custom(self, result: ValidationResult):
        """Validate training-specific parameters."""
        # Validate splits sum to 1.0
        total_split = self.train_split + self.val_split + self.test_split
        if abs(total_split - 1.0) > 1e-6:
            result.add_error(f"Data splits must sum to 1.0, got {total_split}")
        
        # Validate positive parameters
        if self.epochs <= 0:
            result.add_error("epochs must be positive")
        
        if self.batch_size <= 0:
            result.add_error("batch_size must be positive")
        
        if self.learning_rate <= 0:
            result.add_error("learning_rate must be positive")
        
        # Validate paths exist if specified
        if self.data_path and not Path(self.data_path).exists():
            result.add_warning(f"data_path does not exist: {self.data_path}")


@dataclass
class EvaluationConfig(BaseConfig):
    """Standard evaluation configuration pattern."""
    
    # Model parameters
    model_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    
    # Data parameters
    data_path: Optional[str] = None
    batch_size: int = 32
    
    # Evaluation parameters
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "precision", "recall"])
    output_path: Optional[str] = None
    
    # Compute parameters
    device: str = "auto"
    num_workers: int = 4
    
    # Debug parameters
    debug: bool = False
    mock: bool = False
    verbose: bool = True
    
    def _validate_custom(self, result: ValidationResult):
        """Validate evaluation-specific parameters."""
        if not self.model_path and not self.checkpoint_path:
            result.add_error("Either model_path or checkpoint_path must be specified")
        
        if self.batch_size <= 0:
            result.add_error("batch_size must be positive")
        
        if self.model_path and not Path(self.model_path).exists():
            result.add_warning(f"model_path does not exist: {self.model_path}")


# Backward compatibility adapters for common legacy patterns
def adapt_legacy_config(legacy_config: Dict[str, Any], target_class: Type[T]) -> T:
    """
    Adapt legacy configuration dictionaries to new standard format.
    
    Args:
        legacy_config: Dictionary with legacy configuration
        target_class: Target configuration class
        
    Returns:
        Standardized configuration instance
    """
    # Common legacy field mappings
    field_mappings = {
        'config': 'config_path',
        'cfg_path': 'config_path', 
        'configuration_file': 'config_path',
        'output': 'output_path',
        'out_dir': 'output_path',
        'results_path': 'output_path',
        'batch_sz': 'batch_size',
        'bsz': 'batch_size',
        'lr': 'learning_rate',
        'wd': 'weight_decay'
    }
    
    # Apply mappings
    adapted_config = {}
    for key, value in legacy_config.items():
        new_key = field_mappings.get(key, key)
        adapted_config[new_key] = value
    
    warnings.warn(
        "Using legacy configuration format. Consider migrating to new standard.",
        DeprecationWarning,
        stacklevel=3
    )
    
    return target_class.from_dict(adapted_config)


# Export public interface
__all__ = [
    'BaseConfig',
    'ValidationResult', 
    'TrainingConfig',
    'EvaluationConfig',
    'adapt_legacy_config'
]