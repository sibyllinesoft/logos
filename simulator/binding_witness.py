#!/usr/bin/env python3
"""
Binding Witness System - Runtime Evidence Collection
==================================================

Provides cryptographic witness binding for runtime environment matching.
Ensures that runtime execution matches intended build configuration.

Created: 2025-09-06  
Purpose: Implement binding witness requirements from TODO.md
"""

import os
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List
import importlib.util
import logging

logger = logging.getLogger(__name__)


class BindingWitness:
    """
    Collects and validates binding witness data for runtime environment.
    
    Witness Fields:
    - impl_resolved: The actual implementation string used
    - config_sha: SHA256 of configuration file
    - wheel_sha: SHA256 of relevant wheel/package 
    - image_sha: SHA256 of container image (when available)
    - env_fingerprint: Key environment variables affecting execution
    - module_origins: Origins of loaded simulator modules
    """
    
    def __init__(self):
        self.witness_data = {}
        self.start_time = time.time()
    
    def collect_config_sha(self, config_path: str) -> str:
        """Compute SHA256 of configuration file."""
        try:
            with open(config_path, 'rb') as f:
                config_bytes = f.read()
            config_sha = hashlib.sha256(config_bytes).hexdigest()
            logger.debug(f"Config SHA: {config_sha} for {config_path}")
            return config_sha
        except Exception as e:
            logger.error(f"Failed to compute config SHA: {e}")
            return "UNKNOWN"
    
    def collect_wheel_sha(self, module_name: str = "simulator") -> str:
        """
        Compute SHA256 of wheel or package source.
        
        For development installations, computes SHA of the source directory.
        For wheel installations, finds the wheel file.
        """
        try:
            # Get module spec
            spec = importlib.util.find_spec(module_name)
            if spec is None or spec.origin is None:
                return "MODULE_NOT_FOUND"
            
            module_path = Path(spec.origin).parent
            
            # If it's a package directory, hash the entire directory
            if module_path.is_dir():
                return self._hash_directory(module_path)
            else:
                # Single file module
                return self._hash_file(Path(spec.origin))
                
        except Exception as e:
            logger.error(f"Failed to compute wheel SHA: {e}")
            return "COMPUTATION_FAILED"
    
    def _hash_directory(self, dir_path: Path) -> str:
        """Compute SHA256 of directory contents."""
        hasher = hashlib.sha256()
        
        # Sort files for deterministic hashing
        files = sorted(dir_path.rglob("*.py"))
        
        for file_path in files:
            try:
                # Add filename to hash for structure sensitivity
                hasher.update(str(file_path.relative_to(dir_path)).encode())
                
                # Add file content
                with open(file_path, 'rb') as f:
                    hasher.update(f.read())
                    
            except Exception as e:
                logger.warning(f"Skipping file {file_path}: {e}")
                hasher.update(b"UNREADABLE_FILE")
        
        return hasher.hexdigest()
    
    def _hash_file(self, file_path: Path) -> str:
        """Compute SHA256 of single file."""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception:
            return "FILE_READ_ERROR"
    
    def collect_image_sha(self) -> str:
        """
        Collect container image SHA if running in container.
        
        Attempts multiple methods to detect container image.
        """
        try:
            # Method 1: Check for container environment files
            container_files = [
                "/proc/1/cgroup",
                "/.dockerenv", 
                "/run/secrets/kubernetes.io"
            ]
            
            for container_file in container_files:
                if Path(container_file).exists():
                    # Try to get image info from environment
                    image_info = os.getenv("CONTAINER_IMAGE_SHA")
                    if image_info:
                        return image_info
                    
                    # Try to get from docker inspect if available
                    try:
                        result = subprocess.run([
                            "docker", "inspect", "--format", "{{.Image}}", 
                            os.getenv("HOSTNAME", "localhost")
                        ], capture_output=True, text=True, timeout=5)
                        
                        if result.returncode == 0:
                            return result.stdout.strip()
                    except (subprocess.TimeoutExpired, FileNotFoundError):
                        pass
                        
                    return "CONTAINER_DETECTED_NO_SHA"
            
            # Not in container
            return "BARE_METAL"
            
        except Exception as e:
            logger.error(f"Failed to collect image SHA: {e}")
            return "DETECTION_FAILED"
    
    def collect_env_fingerprint(self) -> Dict[str, str]:
        """Collect key environment variables affecting execution."""
        
        env_keys = [
            "PYTHONPATH",
            "PYTHONHOME", 
            "VIRTUAL_ENV",
            "LRM_STAGE_A_IMPL",
            "LOGOS_SEED",
            "LOGOS_BUDGET",
            "LOGOS_STRICT"
        ]
        
        fingerprint = {}
        for key in env_keys:
            value = os.getenv(key)
            if value is not None:
                fingerprint[key] = value
            else:
                fingerprint[key] = "UNSET"
        
        return fingerprint
    
    def collect_module_origins(self, prefix: str = "simulator") -> Dict[str, str]:
        """
        Collect origins of all loaded modules with given prefix.
        
        Used to detect duplicate module loading or shadowing.
        """
        origins = {}
        
        for module_name, module in sys.modules.items():
            if module_name.startswith(prefix):
                if hasattr(module, '__spec__') and module.__spec__ is not None:
                    origin = getattr(module.__spec__, 'origin', 'UNKNOWN')
                    origins[module_name] = str(origin) if origin else "NO_ORIGIN"
                else:
                    origins[module_name] = "NO_SPEC"
        
        return origins
    
    def validate_no_quarantine_access(self) -> Dict[str, Any]:
        """
        Validate that no quarantined modules are loaded.
        
        Returns validation results and any violations found.
        """
        quarantine_patterns = [
            "automated_staging_system",
            "quarantined",
            "deprecated"
        ]
        
        violations = []
        loaded_modules = list(sys.modules.keys())
        
        for module_name in loaded_modules:
            for pattern in quarantine_patterns:
                if pattern in module_name.lower():
                    violations.append({
                        "module": module_name,
                        "pattern": pattern,
                        "origin": getattr(sys.modules[module_name], '__file__', 'UNKNOWN')
                    })
        
        return {
            "quarantine_violations": violations,
            "violation_count": len(violations),
            "validation_passed": len(violations) == 0
        }
    
    def generate_witness(self, impl_resolved: str, config_path: str) -> Dict[str, Any]:
        """
        Generate complete binding witness.
        
        Returns comprehensive witness data for runtime validation.
        """
        
        logger.info("Generating binding witness...")
        
        witness = {
            "metadata": {
                "generated_at": time.time(),
                "generated_by": "binding_witness.py",
                "duration_ms": int((time.time() - self.start_time) * 1000)
            },
            "binding": {
                "impl_resolved": impl_resolved,
                "config_sha": self.collect_config_sha(config_path),
                "wheel_sha": self.collect_wheel_sha("simulator"),
                "image_sha": self.collect_image_sha()
            },
            "environment": {
                "env_fingerprint": self.collect_env_fingerprint(),
                "python_version": sys.version,
                "python_executable": sys.executable
            },
            "modules": {
                "origins": self.collect_module_origins("simulator"),
                "quarantine_validation": self.validate_no_quarantine_access()
            }
        }
        
        # Add witness hash for tamper detection
        witness_json = json.dumps(witness, sort_keys=True)
        witness["witness_hash"] = hashlib.sha256(witness_json.encode()).hexdigest()
        
        logger.info(f"Binding witness generated: {witness['witness_hash'][:12]}...")
        
        return witness
    
    def save_witness(self, witness: Dict[str, Any], output_path: Optional[str] = None) -> str:
        """Save witness to file and return path."""
        
        if output_path is None:
            output_path = "artifacts/binding_witness.json"
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(witness, f, indent=2)
        
        logger.info(f"Binding witness saved to: {output_file}")
        return str(output_file)
    
    def validate_witness_against_expected(self, witness: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate witness against expected values.
        
        Returns validation results with any mismatches.
        """
        
        validation_results = {
            "validation_passed": True,
            "mismatches": [],
            "warnings": []
        }
        
        # Check implementation binding
        if witness["binding"]["impl_resolved"] != expected.get("impl_resolved"):
            validation_results["mismatches"].append({
                "field": "impl_resolved",
                "expected": expected.get("impl_resolved"),
                "actual": witness["binding"]["impl_resolved"]
            })
            validation_results["validation_passed"] = False
        
        # Check config SHA
        if witness["binding"]["config_sha"] != expected.get("config_sha", ""):
            validation_results["mismatches"].append({
                "field": "config_sha", 
                "expected": expected.get("config_sha"),
                "actual": witness["binding"]["config_sha"]
            })
            validation_results["validation_passed"] = False
        
        # Check for quarantine violations
        if not witness["modules"]["quarantine_validation"]["validation_passed"]:
            validation_results["mismatches"].append({
                "field": "quarantine_validation",
                "violations": witness["modules"]["quarantine_validation"]["quarantine_violations"]
            })
            validation_results["validation_passed"] = False
        
        return validation_results


def generate_binding_witness(impl_resolved: str, config_path: str) -> Dict[str, Any]:
    """
    Convenience function to generate binding witness.
    
    Used by orchestrator to collect runtime evidence.
    """
    witness_collector = BindingWitness()
    return witness_collector.generate_witness(impl_resolved, config_path)


def validate_runtime_binding(witness_path: str, expected_impl: str) -> bool:
    """
    Validate runtime binding against expected implementation.
    
    Returns True if binding is valid, False otherwise.
    """
    try:
        with open(witness_path, 'r') as f:
            witness = json.load(f)
        
        # Basic validation checks
        if witness["binding"]["impl_resolved"] != expected_impl:
            logger.error(f"Implementation mismatch: expected {expected_impl}, got {witness['binding']['impl_resolved']}")
            return False
        
        if not witness["modules"]["quarantine_validation"]["validation_passed"]:
            logger.error("Quarantine validation failed - blocked modules detected")
            return False
        
        logger.info("Runtime binding validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Runtime binding validation failed: {e}")
        return False


if __name__ == "__main__":
    # Test witness generation
    logging.basicConfig(level=logging.INFO)
    
    witness_collector = BindingWitness()
    test_witness = witness_collector.generate_witness(
        "simulator.clean_automated_staging_system:StageACollector",
        "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
    )
    
    witness_path = witness_collector.save_witness(test_witness)
    print(f"Test witness generated: {witness_path}")
    print(f"Witness hash: {test_witness['witness_hash']}")