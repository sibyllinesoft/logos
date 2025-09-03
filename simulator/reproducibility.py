#!/usr/bin/env python3
"""
Comprehensive Reproducible Baseline Framework for V5 Integration Pipeline.

This module provides deterministic environment setup, manifest management,
determinism validation, and baseline parity testing infrastructure.
"""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import warnings
from contextlib import contextmanager

import numpy as np
import structlog
import torch
from pydantic import BaseModel, Field, validator
from jsonschema import validate, ValidationError as JsonValidationError

logger = structlog.get_logger(__name__)

# Global seed for reproducibility
DEFAULT_SEED = 1337


@dataclass
class EnvironmentInfo:
    """Environment metadata for reproducibility tracking."""
    
    python_version: str
    platform_info: str
    git_revision: Optional[str]
    git_dirty: bool
    cuda_version: Optional[str]
    cudnn_version: Optional[str]
    torch_version: str
    numpy_version: str
    timestamp: str
    hostname: str
    seed_used: int
    cuda_deterministic: bool
    cuda_benchmark: bool


class ReproducibilityManifest(BaseModel):
    """Pydantic model for reproducibility manifest with validation."""
    
    version: str = Field(default="1.0", description="Manifest schema version")
    experiment_id: str = Field(description="Unique identifier for this experiment")
    environment: Dict[str, Any] = Field(description="Environment metadata")
    artifacts: Dict[str, str] = Field(default_factory=dict, description="SHA256 hashes of artifacts")
    config: Dict[str, Any] = Field(default_factory=dict, description="Configuration parameters")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Baseline metrics")
    validation_results: Dict[str, Any] = Field(default_factory=dict, description="Validation outcomes")
    created_at: str = Field(description="ISO timestamp of creation")
    
    @validator('experiment_id')
    def validate_experiment_id(cls, v):
        if not v or len(v) < 8:
            raise ValueError("experiment_id must be at least 8 characters long")
        return v
    
    @validator('artifacts')
    def validate_artifact_hashes(cls, v):
        for artifact_path, hash_value in v.items():
            if len(hash_value) != 64:  # SHA256 hex length
                raise ValueError(f"Invalid SHA256 hash for {artifact_path}: {hash_value}")
        return v


class SeedManager:
    """Global seed management for deterministic execution."""
    
    def __init__(self, seed: int = DEFAULT_SEED):
        """Initialize seed manager with specified seed.
        
        Args:
            seed: Random seed to use for all random number generators
        """
        self.seed = seed
        self._original_cuda_deterministic = None
        self._original_cuda_benchmark = None
        self._environment_set = False
        
    def set_deterministic_environment(self) -> None:
        """Configure all random number generators for deterministic execution."""
        if self._environment_set:
            logger.warning("Deterministic environment already configured")
            return
            
        # Python random
        random.seed(self.seed)
        
        # NumPy
        np.random.seed(self.seed)
        
        # PyTorch CPU
        torch.manual_seed(self.seed)
        
        # PyTorch CUDA
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            
            # Store original values for restoration
            self._original_cuda_deterministic = torch.backends.cudnn.deterministic
            self._original_cuda_benchmark = torch.backends.cudnn.benchmark
            
            # Enable CUDA deterministic operations
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            
            # Set additional CUDA determinism flags
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            
            # Enable PyTorch deterministic algorithms
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError as e:
                logger.warning(f"Could not enable deterministic algorithms: {e}")
        
        # Additional environment variables for reproducibility
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        
        self._environment_set = True
        logger.info(f"Deterministic environment configured with seed {self.seed}")
    
    def restore_environment(self) -> None:
        """Restore original CUDA settings."""
        if torch.cuda.is_available() and self._environment_set:
            if self._original_cuda_deterministic is not None:
                torch.backends.cudnn.deterministic = self._original_cuda_deterministic
            if self._original_cuda_benchmark is not None:
                torch.backends.cudnn.benchmark = self._original_cuda_benchmark
                
        self._environment_set = False
        logger.info("Environment settings restored")
    
    @contextmanager
    def deterministic_context(self):
        """Context manager for temporary deterministic execution."""
        self.set_deterministic_environment()
        try:
            yield
        finally:
            self.restore_environment()


class EnvironmentFingerprinter:
    """Collects comprehensive environment metadata for reproducibility."""
    
    @staticmethod
    def get_git_info() -> Tuple[Optional[str], bool]:
        """Get git revision and dirty status."""
        try:
            # Get git revision
            revision = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'],
                cwd=Path.cwd(),
                stderr=subprocess.DEVNULL
            ).decode().strip()
            
            # Check if working directory is dirty
            dirty_check = subprocess.run(
                ['git', 'diff-index', '--quiet', 'HEAD', '--'],
                cwd=Path.cwd(),
                stderr=subprocess.DEVNULL
            )
            is_dirty = dirty_check.returncode != 0
            
            return revision, is_dirty
            
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None, False
    
    @staticmethod
    def get_cuda_info() -> Tuple[Optional[str], Optional[str]]:
        """Get CUDA and cuDNN version information."""
        if not torch.cuda.is_available():
            return None, None
            
        try:
            cuda_version = torch.version.cuda
            cudnn_version = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
            return cuda_version, cudnn_version
        except Exception as e:
            logger.warning(f"Could not determine CUDA/cuDNN versions: {e}")
            return None, None
    
    @classmethod
    def capture_environment(cls, seed: int) -> EnvironmentInfo:
        """Capture complete environment information."""
        git_rev, git_dirty = cls.get_git_info()
        cuda_version, cudnn_version = cls.get_cuda_info()
        
        return EnvironmentInfo(
            python_version=sys.version,
            platform_info=platform.platform(),
            git_revision=git_rev,
            git_dirty=git_dirty,
            cuda_version=cuda_version,
            cudnn_version=cudnn_version,
            torch_version=torch.__version__,
            numpy_version=np.__version__,
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
            hostname=platform.node(),
            seed_used=seed,
            cuda_deterministic=torch.backends.cudnn.deterministic if torch.cuda.is_available() else False,
            cuda_benchmark=torch.backends.cudnn.benchmark if torch.cuda.is_available() else False
        )


class ArtifactHasher:
    """SHA256 hashing utilities for artifact integrity verification."""
    
    @staticmethod
    def hash_file(filepath: Union[str, Path]) -> str:
        """Compute SHA256 hash of a file."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
            
        sha256_hash = hashlib.sha256()
        with open(filepath, 'rb') as f:
            # Read file in chunks to handle large files
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        
        return sha256_hash.hexdigest()
    
    @staticmethod
    def hash_directory(dirpath: Union[str, Path], pattern: str = "*") -> Dict[str, str]:
        """Compute hashes for all files matching pattern in directory."""
        dirpath = Path(dirpath)
        if not dirpath.exists() or not dirpath.is_dir():
            raise ValueError(f"Directory not found: {dirpath}")
        
        hashes = {}
        for filepath in sorted(dirpath.glob(pattern)):
            if filepath.is_file():
                relative_path = filepath.relative_to(dirpath)
                hashes[str(relative_path)] = ArtifactHasher.hash_file(filepath)
        
        return hashes
    
    @staticmethod
    def hash_model_state(model: torch.nn.Module) -> str:
        """Compute hash of PyTorch model state dict."""
        state_dict = model.state_dict()
        
        # Serialize state dict to bytes
        import io
        import pickle
        buffer = io.BytesIO()
        torch.save(state_dict, buffer)
        buffer.seek(0)
        
        # Hash the serialized data
        sha256_hash = hashlib.sha256()
        sha256_hash.update(buffer.read())
        return sha256_hash.hexdigest()


# JSON Schema for manifest validation
MANIFEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "title": "Reproducibility Manifest Schema",
    "description": "Schema for V5 reproducibility manifest",
    "required": ["version", "experiment_id", "environment", "created_at"],
    "properties": {
        "version": {
            "type": "string",
            "pattern": "^\\d+\\.\\d+$",
            "description": "Manifest schema version"
        },
        "experiment_id": {
            "type": "string",
            "minLength": 8,
            "description": "Unique experiment identifier"
        },
        "environment": {
            "type": "object",
            "required": ["python_version", "torch_version", "seed_used"],
            "properties": {
                "python_version": {"type": "string"},
                "platform_info": {"type": "string"},
                "git_revision": {"type": ["string", "null"]},
                "git_dirty": {"type": "boolean"},
                "cuda_version": {"type": ["string", "null"]},
                "cudnn_version": {"type": ["string", "null"]},
                "torch_version": {"type": "string"},
                "numpy_version": {"type": "string"},
                "timestamp": {"type": "string"},
                "hostname": {"type": "string"},
                "seed_used": {"type": "integer"},
                "cuda_deterministic": {"type": "boolean"},
                "cuda_benchmark": {"type": "boolean"}
            }
        },
        "artifacts": {
            "type": "object",
            "patternProperties": {
                ".*": {
                    "type": "string",
                    "pattern": "^[a-fA-F0-9]{64}$"
                }
            }
        },
        "config": {"type": "object"},
        "metrics": {"type": "object"},
        "validation_results": {"type": "object"},
        "created_at": {
            "type": "string",
            "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}",
            "description": "ISO timestamp"
        }
    }
}


class ManifestManager:
    """Manages reproducibility manifests with validation and comparison."""
    
    def __init__(self, artifact_dir: Union[str, Path] = "artifacts"):
        """Initialize manifest manager.
        
        Args:
            artifact_dir: Directory for storing manifests and artifacts
        """
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(exist_ok=True, parents=True)
        self.manifest_path = self.artifact_dir / "manifest_v5.json"
    
    def generate_manifest(
        self,
        experiment_id: str,
        config: Optional[Dict[str, Any]] = None,
        seed: int = DEFAULT_SEED
    ) -> ReproducibilityManifest:
        """Generate a new reproducibility manifest."""
        
        # Capture environment
        env_info = EnvironmentFingerprinter.capture_environment(seed)
        
        # Create manifest
        manifest = ReproducibilityManifest(
            experiment_id=experiment_id,
            environment=asdict(env_info),
            config=config or {},
            created_at=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
        )
        
        logger.info(f"Generated manifest for experiment {experiment_id}")
        return manifest
    
    def add_artifacts(self, manifest: ReproducibilityManifest, artifact_paths: List[Union[str, Path]]) -> None:
        """Add artifact hashes to manifest."""
        for artifact_path in artifact_paths:
            path = Path(artifact_path)
            if path.exists():
                if path.is_file():
                    hash_value = ArtifactHasher.hash_file(path)
                    manifest.artifacts[str(path)] = hash_value
                elif path.is_dir():
                    dir_hashes = ArtifactHasher.hash_directory(path)
                    for rel_path, hash_value in dir_hashes.items():
                        manifest.artifacts[str(path / rel_path)] = hash_value
                        
        logger.info(f"Added {len(artifact_paths)} artifact entries to manifest")
    
    def validate_manifest(self, manifest_dict: Dict[str, Any]) -> bool:
        """Validate manifest against schema."""
        try:
            validate(instance=manifest_dict, schema=MANIFEST_SCHEMA)
            return True
        except JsonValidationError as e:
            logger.error(f"Manifest validation failed: {e}")
            return False
    
    def save_manifest(self, manifest: ReproducibilityManifest, path: Optional[Path] = None) -> Path:
        """Save manifest to JSON file."""
        save_path = path or self.manifest_path
        
        # Convert to dict and validate
        manifest_dict = manifest.dict()
        if not self.validate_manifest(manifest_dict):
            raise ValueError("Manifest validation failed")
        
        # Save with pretty formatting
        with open(save_path, 'w') as f:
            json.dump(manifest_dict, f, indent=2, sort_keys=True)
        
        logger.info(f"Saved manifest to {save_path}")
        return save_path
    
    def load_manifest(self, path: Optional[Path] = None) -> ReproducibilityManifest:
        """Load manifest from JSON file."""
        load_path = path or self.manifest_path
        
        if not load_path.exists():
            raise FileNotFoundError(f"Manifest not found: {load_path}")
        
        with open(load_path) as f:
            manifest_dict = json.load(f)
        
        if not self.validate_manifest(manifest_dict):
            raise ValueError("Loaded manifest failed validation")
        
        return ReproducibilityManifest(**manifest_dict)
    
    def compare_manifests(self, manifest1: ReproducibilityManifest, manifest2: ReproducibilityManifest) -> Dict[str, Any]:
        """Compare two manifests for differences."""
        comparison = {
            "environment_differences": {},
            "artifact_differences": {},
            "config_differences": {},
            "summary": {
                "identical_environment": True,
                "identical_artifacts": True,
                "identical_config": True
            }
        }
        
        # Compare environments
        env1, env2 = manifest1.environment, manifest2.environment
        for key in set(env1.keys()) | set(env2.keys()):
            if env1.get(key) != env2.get(key):
                comparison["environment_differences"][key] = {
                    "manifest1": env1.get(key),
                    "manifest2": env2.get(key)
                }
                comparison["summary"]["identical_environment"] = False
        
        # Compare artifacts
        artifacts1, artifacts2 = manifest1.artifacts, manifest2.artifacts
        for artifact in set(artifacts1.keys()) | set(artifacts2.keys()):
            if artifacts1.get(artifact) != artifacts2.get(artifact):
                comparison["artifact_differences"][artifact] = {
                    "manifest1": artifacts1.get(artifact),
                    "manifest2": artifacts2.get(artifact)
                }
                comparison["summary"]["identical_artifacts"] = False
        
        # Compare configs
        config1, config2 = manifest1.config, manifest2.config
        if config1 != config2:
            comparison["config_differences"] = {
                "manifest1": config1,
                "manifest2": config2
            }
            comparison["summary"]["identical_config"] = False
        
        return comparison