#!/usr/bin/env python3
"""
Effective Configuration Recording System

This system materializes post-shim configurations and tracks configuration drift
between runs to prevent regressions through CI validation.
"""

import hashlib
import json
import logging
import os
import shutil
import time
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ConfigDrift:
    """Record of configuration drift between runs."""
    timestamp: str
    previous_hash: str
    current_hash: str
    changed_keys: List[str]
    added_keys: List[str]
    removed_keys: List[str]
    value_changes: Dict[str, Tuple[Any, Any]]  # key -> (old_value, new_value)
    is_regression_risk: bool


@dataclass
class EffectiveConfigManifest:
    """Manifest of effective configuration state."""
    experiment_id: str
    stage: str
    timestamp: str
    config_hash: str
    config_path: str
    shim_applied: bool
    shim_config: Optional[Dict[str, Any]] = None
    base_config: Optional[Dict[str, Any]] = None
    effective_config: Optional[Dict[str, Any]] = None
    environment_fingerprint: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)


class ConfigurationRecorder:
    """Records and tracks effective configurations after shimming."""
    
    def __init__(self, artifact_dir: Path = Path("artifacts/metrics")):
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.drift_log = self.artifact_dir / "config_drift.jsonl"
        
        # Whitelist of allowed configuration changes that don't constitute drift
        self.allowed_changes = {
            "run_id", "timestamp", "experiment_id", "seed", "output_dir",
            "log_level", "device", "num_workers"  # Runtime/environment specific
        }
    
    def _compute_config_hash(self, config: Dict[str, Any]) -> str:
        """Compute stable hash of configuration excluding runtime-specific keys."""
        # Remove runtime-specific keys for stable hashing
        filtered_config = {
            k: v for k, v in config.items() 
            if k not in self.allowed_changes
        }
        
        # Sort keys for deterministic hashing
        config_str = json.dumps(filtered_config, sort_keys=True, default=str)
        return hashlib.sha256(config_str.encode()).hexdigest()
    
    def _deep_diff_configs(self, old_config: Dict[str, Any], 
                          new_config: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], Dict[str, Tuple[Any, Any]]]:
        """Deep diff between two configuration dictionaries."""
        old_keys = set(old_config.keys())
        new_keys = set(new_config.keys())
        
        # Find key changes
        added_keys = list(new_keys - old_keys)
        removed_keys = list(old_keys - new_keys)
        common_keys = old_keys & new_keys
        
        # Find value changes
        changed_keys = []
        value_changes = {}
        
        for key in common_keys:
            if key in self.allowed_changes:
                continue
                
            old_val = old_config[key]
            new_val = new_config[key]
            
            if old_val != new_val:
                changed_keys.append(key)
                value_changes[key] = (old_val, new_val)
        
        return changed_keys, added_keys, removed_keys, value_changes
    
    def _is_regression_risk(self, drift: ConfigDrift) -> bool:
        """Determine if configuration drift poses regression risk."""
        # High-risk configuration changes that often introduce regressions
        high_risk_patterns = {
            "learning_rate", "batch_size", "optimizer", "loss_function",
            "model_architecture", "data_pipeline", "evaluation_metrics",
            "threshold", "gate", "fidelity", "validation"
        }
        
        # Check if any high-risk patterns are affected
        all_affected_keys = set(drift.changed_keys + drift.added_keys + drift.removed_keys)
        
        for key in all_affected_keys:
            key_lower = key.lower()
            if any(pattern in key_lower for pattern in high_risk_patterns):
                return True
        
        # Check for significant value changes in critical parameters
        for key, (old_val, new_val) in drift.value_changes.items():
            if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
                if old_val != 0 and abs((new_val - old_val) / old_val) > 0.1:  # >10% change
                    return True
        
        return False
    
    def record_effective_config(self, experiment_id: str, stage: str,
                              base_config: Dict[str, Any],
                              shim_config: Optional[Dict[str, Any]] = None,
                              effective_config: Optional[Dict[str, Any]] = None) -> EffectiveConfigManifest:
        """Record effective configuration after shimming."""
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        
        # If effective_config not provided, merge base and shim
        if effective_config is None:
            effective_config = base_config.copy()
            if shim_config:
                effective_config.update(shim_config)
        
        # Compute config hash
        config_hash = self._compute_config_hash(effective_config)
        
        # Create manifest
        manifest = EffectiveConfigManifest(
            experiment_id=experiment_id,
            stage=stage,
            timestamp=timestamp,
            config_hash=config_hash,
            config_path=f"effective_config_{stage}_{timestamp}.yaml",
            shim_applied=shim_config is not None,
            shim_config=shim_config,
            base_config=base_config,
            effective_config=effective_config,
            environment_fingerprint=self._capture_environment_fingerprint(),
            dependencies=self._capture_dependencies()
        )
        
        # Save effective configuration
        config_path = self.artifact_dir / manifest.config_path
        with open(config_path, 'w') as f:
            yaml.dump(effective_config, f, default_flow_style=False, sort_keys=True)
        
        # Save manifest
        manifest_path = self.artifact_dir / f"config_manifest_{stage}_{timestamp}.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest.__dict__, f, indent=2, sort_keys=True, default=str)
        
        logger.info(f"Recorded effective configuration: {config_path}")
        logger.info(f"Configuration hash: {config_hash}")
        
        return manifest
    
    def _capture_environment_fingerprint(self) -> Dict[str, Any]:
        """Capture environment fingerprint for reproducibility tracking."""
        return {
            "python_version": os.sys.version,
            "working_directory": str(Path.cwd()),
            "environment_variables": {
                k: v for k, v in os.environ.items() 
                if k.startswith(("CUDA_", "TORCH_", "LRM_", "CI_"))
            },
            "git_commit": self._get_git_commit(),
            "timestamp": time.time()
        }
    
    def _get_git_commit(self) -> Optional[str]:
        """Get current git commit hash if available."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, cwd=Path.cwd()
            )
            return result.stdout.strip() if result.returncode == 0 else None
        except:
            return None
    
    def _capture_dependencies(self) -> List[str]:
        """Capture key dependency versions."""
        dependencies = []
        try:
            import torch
            dependencies.append(f"torch=={torch.__version__}")
        except ImportError:
            pass
        
        try:
            import numpy
            dependencies.append(f"numpy=={numpy.__version__}")
        except ImportError:
            pass
        
        # Add more critical dependencies as needed
        return dependencies
    
    def detect_config_drift(self, current_manifest: EffectiveConfigManifest,
                           reference_stage: str = "stage1") -> Optional[ConfigDrift]:
        """Detect configuration drift against reference configuration."""
        # Find most recent reference configuration
        reference_manifest = self._get_latest_manifest(reference_stage)
        if not reference_manifest:
            logger.warning(f"No reference configuration found for stage: {reference_stage}")
            return None
        
        # Compare configurations
        changed_keys, added_keys, removed_keys, value_changes = self._deep_diff_configs(
            reference_manifest.effective_config, 
            current_manifest.effective_config
        )
        
        # Create drift record
        drift = ConfigDrift(
            timestamp=current_manifest.timestamp,
            previous_hash=reference_manifest.config_hash,
            current_hash=current_manifest.config_hash,
            changed_keys=changed_keys,
            added_keys=added_keys,
            removed_keys=removed_keys,
            value_changes=value_changes,
            is_regression_risk=False  # Will be computed below
        )
        
        # Assess regression risk
        drift.is_regression_risk = self._is_regression_risk(drift)
        
        # Log drift if detected
        if changed_keys or added_keys or removed_keys:
            self._log_drift(drift)
            
            logger.warning(f"Configuration drift detected!")
            logger.warning(f"Changed keys: {changed_keys}")
            logger.warning(f"Added keys: {added_keys}")
            logger.warning(f"Removed keys: {removed_keys}")
            logger.warning(f"Regression risk: {drift.is_regression_risk}")
        
        return drift if (changed_keys or added_keys or removed_keys) else None
    
    def _get_latest_manifest(self, stage: str) -> Optional[EffectiveConfigManifest]:
        """Get the most recent configuration manifest for a stage."""
        pattern = f"config_manifest_{stage}_*.json"
        manifest_files = list(self.artifact_dir.glob(pattern))
        
        if not manifest_files:
            return None
        
        # Sort by timestamp (embedded in filename)
        latest_file = sorted(manifest_files, key=lambda x: x.stem)[-1]
        
        try:
            with open(latest_file, 'r') as f:
                data = json.load(f)
                return EffectiveConfigManifest(**data)
        except Exception as e:
            logger.error(f"Failed to load manifest {latest_file}: {e}")
            return None
    
    def _log_drift(self, drift: ConfigDrift):
        """Log configuration drift to persistent log."""
        drift_record = {
            "timestamp": drift.timestamp,
            "previous_hash": drift.previous_hash,
            "current_hash": drift.current_hash,
            "changed_keys": drift.changed_keys,
            "added_keys": drift.added_keys,
            "removed_keys": drift.removed_keys,
            "value_changes": drift.value_changes,
            "is_regression_risk": drift.is_regression_risk
        }
        
        with open(self.drift_log, 'a') as f:
            f.write(json.dumps(drift_record) + '\n')
    
    def validate_config_changes(self, current_manifest: EffectiveConfigManifest,
                               allowed_drift: bool = False) -> bool:
        """Validate configuration changes for CI gate."""
        drift = self.detect_config_drift(current_manifest)
        
        if not drift:
            logger.info("✅ No configuration drift detected")
            return True
        
        if not allowed_drift and drift.is_regression_risk:
            logger.error("❌ High-risk configuration drift detected - CI should block")
            logger.error(f"Changed critical keys: {drift.changed_keys}")
            logger.error("Review configuration changes before proceeding")
            return False
        
        if allowed_drift:
            logger.warning("⚠️  Configuration drift detected but allowed")
            return True
        
        logger.info("✅ Low-risk configuration drift - proceeding")
        return True
    
    def create_drift_report(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        """Create comprehensive configuration drift report."""
        if output_path is None:
            output_path = self.artifact_dir / "config_drift_report.json"
        
        # Load all drift records
        drift_records = []
        if self.drift_log.exists():
            with open(self.drift_log, 'r') as f:
                for line in f:
                    drift_records.append(json.loads(line))
        
        # Analyze drift patterns
        total_drifts = len(drift_records)
        regression_risks = sum(1 for record in drift_records if record.get("is_regression_risk", False))
        most_changed_keys = {}
        
        for record in drift_records:
            for key in record.get("changed_keys", []):
                most_changed_keys[key] = most_changed_keys.get(key, 0) + 1
        
        report = {
            "total_configuration_drifts": total_drifts,
            "high_risk_drifts": regression_risks,
            "risk_rate": regression_risks / max(total_drifts, 1),
            "most_frequently_changed_keys": sorted(
                most_changed_keys.items(), key=lambda x: x[1], reverse=True
            )[:10],
            "recent_drifts": drift_records[-10:] if drift_records else [],
            "analysis_timestamp": time.strftime("%Y-%m-%d_%H-%M-%S")
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, sort_keys=True)
        
        logger.info(f"Configuration drift report saved to: {output_path}")
        return report


# Convenience functions for common use cases
def record_stage1_config(base_config: Dict[str, Any], 
                        shim_config: Optional[Dict[str, Any]] = None,
                        experiment_id: str = "default") -> EffectiveConfigManifest:
    """Record Stage-1 training configuration."""
    recorder = ConfigurationRecorder()
    return recorder.record_effective_config(experiment_id, "stage1", base_config, shim_config)


def record_eval_config(base_config: Dict[str, Any], 
                      shim_config: Optional[Dict[str, Any]] = None,
                      experiment_id: str = "default") -> EffectiveConfigManifest:
    """Record evaluation configuration."""
    recorder = ConfigurationRecorder()
    return recorder.record_effective_config(experiment_id, "eval", base_config, shim_config)


def validate_no_unexpected_drift(current_config: Dict[str, Any], 
                                stage: str = "stage1",
                                experiment_id: str = "default") -> bool:
    """Validate no unexpected configuration drift for CI."""
    recorder = ConfigurationRecorder()
    manifest = recorder.record_effective_config(experiment_id, stage, current_config)
    return recorder.validate_config_changes(manifest, allowed_drift=False)


if __name__ == "__main__":
    # Demo usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Configuration Recording System Demo")
    parser.add_argument("--mode", choices=["record", "validate", "report"], default="demo")
    parser.add_argument("--config-file", type=Path, help="Configuration file to process")
    parser.add_argument("--stage", default="stage1", help="Configuration stage")
    args = parser.parse_args()
    
    if args.mode == "demo":
        # Demo configuration recording
        base_config = {
            "model": {"hidden_dim": 256, "learning_rate": 0.001},
            "training": {"batch_size": 32, "epochs": 10},
            "validation": {"threshold": 0.8}
        }
        
        shim_config = {"training": {"epochs": 15}}  # Override epochs
        
        print("🔧 Recording effective configuration...")
        manifest = record_stage1_config(base_config, shim_config, "demo_experiment")
        print(f"✅ Recorded config with hash: {manifest.config_hash}")
        
        # Simulate configuration drift
        modified_config = base_config.copy()
        modified_config["model"]["learning_rate"] = 0.002  # Change learning rate
        
        print("\n🔍 Detecting configuration drift...")
        is_valid = validate_no_unexpected_drift(modified_config, "stage1", "drift_test")
        print(f"Config validation: {'✅ PASSED' if is_valid else '❌ FAILED'}")
        
    elif args.mode == "report":
        recorder = ConfigurationRecorder()
        report = recorder.create_drift_report()
        print(f"📊 Drift Report: {report['total_configuration_drifts']} total drifts")
        print(f"⚠️  High-risk drifts: {report['high_risk_drifts']}")