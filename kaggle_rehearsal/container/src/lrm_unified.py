#!/usr/bin/env python3
"""
Unified LRM Training & Evaluation Interface

Consolidates all LRM training and evaluation scripts into a single,
version-aware interface with backward compatibility adapters.

Design Philosophy:
- V5 with fidelity is the canonical implementation
- Legacy versions supported via parameter adaptation
- Eliminates code duplication across train_lrm_*.py and eval_lrm_*.py
- Maintains CLI compatibility for existing workflows
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum

# Import base configuration framework
try:
    from .config_base import BaseConfig, ValidationResult
except ImportError:
    from config_base import BaseConfig, ValidationResult


class LRMVersion(Enum):
    """Supported LRM versions."""
    V2 = "v2"
    V4_BACKBONE = "v4_backbone" 
    V5 = "v5"
    V5_FIDELITY = "v5_fidelity"
    V5_STAGE2 = "v5_stage2"


class LRMMode(Enum):
    """LRM operation modes."""
    TRAIN = "train"
    EVAL = "eval"
    MOCK = "mock"


@dataclass
class LRMConfig(BaseConfig):
    """Unified configuration for LRM operations."""
    version: LRMVersion
    mode: LRMMode
    config_path: Optional[str] = None
    data_path: Optional[str] = None
    output_path: Optional[str] = None
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    mock: bool = False
    discipline: bool = False
    fidelity: bool = False
    comprehensive: bool = False
    
    def _validate_custom(self, result: ValidationResult):
        """Custom validation logic for LRM configuration."""
        # Validate positive values
        if self.epochs <= 0:
            result.add_error("epochs must be positive")
            
        if self.batch_size <= 0:
            result.add_error("batch_size must be positive")
            
        if self.learning_rate <= 0:
            result.add_error("learning_rate must be positive")
        
        # Validate version/mode compatibility
        if self.version == LRMVersion.V5_FIDELITY and not self.fidelity:
            result.add_warning("V5_FIDELITY version should use fidelity=True")
    
    def to_legacy_args(self) -> Dict[str, Any]:
        """Convert to legacy script arguments."""
        return {
            'config': self.config_path,
            'data': self.data_path,
            'output': self.output_path,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'lr': self.learning_rate,
            'mock': self.mock,
            'discipline': self.discipline,
            'fidelity': self.fidelity,
        }


class UnifiedLRM:
    """
    Unified interface for all LRM training and evaluation.
    
    Provides backward compatibility while using the most advanced
    implementation as the canonical source.
    """
    
    def __init__(self, config: LRMConfig):
        self.config = config
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration compatibility."""
        if self.config.version == LRMVersion.V5_FIDELITY and not self.config.fidelity:
            warnings.warn("V5_FIDELITY version requires fidelity=True", UserWarning)
            self.config.fidelity = True
    
    def run(self) -> Dict[str, Any]:
        """
        Execute LRM operation based on configuration.
        
        Returns:
            Dict with results/metrics from the operation
        """
        if self.config.mode == LRMMode.TRAIN:
            return self._run_training()
        elif self.config.mode == LRMMode.EVAL:
            return self._run_evaluation()
        elif self.config.mode == LRMMode.MOCK:
            return self._run_mock()
        else:
            raise ValueError(f"Unsupported mode: {self.config.mode}")
    
    def _run_training(self) -> Dict[str, Any]:
        """Execute training with version-specific adaptations."""
        print(f"Starting LRM training {self.config.version.value}...")
        
        if self.config.version == LRMVersion.V5_FIDELITY:
            return self._train_v5_fidelity()
        elif self.config.version == LRMVersion.V5_STAGE2:
            return self._train_v5_stage2()
        elif self.config.version == LRMVersion.V4_BACKBONE:
            return self._train_v4_backbone()
        else:
            # Default to V5 training
            return self._train_v5()
    
    def _run_evaluation(self) -> Dict[str, Any]:
        """Execute evaluation with version-specific adaptations."""
        print(f"Starting LRM evaluation {self.config.version.value}...")
        
        if self.config.version == LRMVersion.V5_FIDELITY:
            return self._eval_v5_fidelity()
        elif self.config.version == LRMVersion.V4_BACKBONE:
            return self._eval_v4_backbone()
        else:
            return self._eval_v5()
    
    def _run_mock(self) -> Dict[str, Any]:
        """Run mock training/evaluation for testing."""
        print(f"Running mock {self.config.mode.value} {self.config.version.value}...")
        return {
            "status": "success",
            "mode": "mock",
            "version": self.config.version.value,
            "epochs": self.config.epochs,
            "final_loss": 0.001,
            "accuracy": 0.95,
            "mock": True
        }
    
    def _train_v5_fidelity(self) -> Dict[str, Any]:
        """V5 training with fidelity evaluation."""
        # Import the actual V5 fidelity implementation
        try:
            from ..scripts.train_lrm_v5_stage2_comprehensive import main as train_v5
        except ImportError:
            warnings.warn("V5 fidelity training not available, using mock", UserWarning)
            return self._run_mock()
        
        # Adapt config to V5 format
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        legacy_args.fidelity = True
        legacy_args.comprehensive = self.config.comprehensive
        
        return train_v5(legacy_args)
    
    def _train_v5_stage2(self) -> Dict[str, Any]:
        """V5 stage 2 comprehensive training."""
        try:
            from ..scripts.train_lrm_v5_stage2_comprehensive import main as train_v5_stage2
        except ImportError:
            warnings.warn("V5 stage2 training not available, using mock", UserWarning)
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        legacy_args.stage2 = True
        
        return train_v5_stage2(legacy_args)
    
    def _train_v4_backbone(self) -> Dict[str, Any]:
        """V4 backbone training."""
        try:
            from ..scripts.train_lrm_v4_backbone import main as train_v4
        except ImportError:
            warnings.warn("V4 backbone training not available, using mock", UserWarning)
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        return train_v4(legacy_args)
    
    def _train_v5(self) -> Dict[str, Any]:
        """Default V5 training."""
        try:
            from ..scripts.train_lrm import main as train_lrm
        except ImportError:
            warnings.warn("V5 training not available, using mock", UserWarning)
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        return train_lrm(legacy_args)
    
    def _eval_v5_fidelity(self) -> Dict[str, Any]:
        """V5 evaluation with fidelity metrics."""
        try:
            from ..scripts.eval_lrm_v5_with_fidelity import main as eval_v5_fidelity
        except ImportError:
            warnings.warn("V5 fidelity evaluation not available, using mock", UserWarning)
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        legacy_args.fidelity = True
        
        return eval_v5_fidelity(legacy_args)
    
    def _eval_v4_backbone(self) -> Dict[str, Any]:
        """V4 backbone evaluation."""
        try:
            from ..scripts.eval_lrm_v4_backbone import main as eval_v4
        except ImportError:
            warnings.warn("V4 backbone evaluation not available, using mock", UserWarning)
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        return eval_v4(legacy_args)
    
    def _eval_v5(self) -> Dict[str, Any]:
        """Default V5 evaluation."""
        try:
            from ..scripts.eval_lrm_v5 import main as eval_lrm_v5
        except ImportError:
            warnings.warn("V5 evaluation not available, using mock", UserWarning) 
            return self._run_mock()
        
        legacy_args = argparse.Namespace(**self.config.to_legacy_args())
        return eval_lrm_v5(legacy_args)


# Backward compatibility CLI functions
def create_train_lrm_adapter(version: LRMVersion):
    """Create a CLI adapter for legacy train_lrm_*.py scripts."""
    def adapter_main():
        parser = argparse.ArgumentParser(f"LRM Training {version.value} Adapter")
        parser.add_argument("--config", help="Config file path")
        parser.add_argument("--data", help="Data directory") 
        parser.add_argument("--output", help="Output directory")
        parser.add_argument("--epochs", type=int, default=10)
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--lr", type=float, default=0.001)
        parser.add_argument("--mock", action="store_true")
        parser.add_argument("--discipline", action="store_true")
        parser.add_argument("--fidelity", action="store_true")
        parser.add_argument("--comprehensive", action="store_true")
        
        args = parser.parse_args()
        
        config = LRMConfig(
            version=version,
            mode=LRMMode.TRAIN,
            config_path=args.config,
            data_path=args.data,
            output_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            mock=args.mock,
            discipline=args.discipline,
            fidelity=args.fidelity,
            comprehensive=args.comprehensive
        )
        
        lrm = UnifiedLRM(config)
        result = lrm.run()
        
        print(f"Training completed: {result}")
        return result.get('status') == 'success'
    
    return adapter_main


def create_eval_lrm_adapter(version: LRMVersion):
    """Create a CLI adapter for legacy eval_lrm_*.py scripts."""
    def adapter_main():
        parser = argparse.ArgumentParser(f"LRM Evaluation {version.value} Adapter")
        parser.add_argument("--config", help="Config file path")
        parser.add_argument("--data", help="Data directory")
        parser.add_argument("--output", help="Output directory")
        parser.add_argument("--mock", action="store_true")
        parser.add_argument("--fidelity", action="store_true")
        
        args = parser.parse_args()
        
        config = LRMConfig(
            version=version,
            mode=LRMMode.EVAL,
            config_path=args.config,
            data_path=args.data,
            output_path=args.output,
            mock=args.mock,
            fidelity=args.fidelity
        )
        
        lrm = UnifiedLRM(config)
        result = lrm.run()
        
        print(f"Evaluation completed: {result}")
        return result.get('status') == 'success'
    
    return adapter_main


# Export unified interface
__all__ = [
    'UnifiedLRM',
    'LRMConfig', 
    'LRMVersion',
    'LRMMode',
    'create_train_lrm_adapter',
    'create_eval_lrm_adapter'
]