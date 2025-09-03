#!/usr/bin/env python3
"""
Manifest Generation Script for V5 Production Deployment

Creates a comprehensive, signed, and hashed manifest containing:
- Git revision and repository state
- Data and label index hashes
- CUDA/PyTorch version information
- Checkpoint SHA256 and metadata
- Model configuration and deployment info

This script implements the second step of the V5 promotion crank:
  python scripts/make_manifest.py \
    --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \
    --scheduler configs/scheduler_v5.yaml \
    --labels_index data/_index.json \
    --out artifacts/manifest_v5.json

The manifest serves as a complete bill-of-materials for production deployment,
enabling reproducibility, rollback capabilities, and integrity verification.
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any
import warnings

import torch
import yaml
import platform

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class ManifestGenerator:
    """
    Generates comprehensive deployment manifests for production model releases.

    The manifest captures all information needed to:
    - Reproduce the exact deployment environment
    - Verify model integrity and authenticity
    - Enable precise rollback procedures
    - Track configuration and dependency versions
    """

    def __init__(
        self,
        checkpoint_path: str,
        scheduler_config_path: str,
        labels_index_path: str,
        output_path: str,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.scheduler_config_path = Path(scheduler_config_path)
        self.labels_index_path = Path(labels_index_path)
        self.output_path = Path(output_path)

        # Validate input paths
        self._validate_inputs()

        # Create output directory if needed
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Manifest Generator initialized:")
        logger.info(f"  - Checkpoint: {self.checkpoint_path}")
        logger.info(f"  - Scheduler config: {self.scheduler_config_path}")
        logger.info(f"  - Labels index: {self.labels_index_path}")
        logger.info(f"  - Output: {self.output_path}")

    def _validate_inputs(self) -> None:
        """Validate all input paths exist and are readable."""
        for path in [
            self.checkpoint_path,
            self.scheduler_config_path,
            self.labels_index_path,
        ]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")
            if not path.is_file():
                raise ValueError(f"Path is not a file: {path}")

    def compute_file_hash(self, file_path: Path, algorithm: str = "sha256") -> str:
        """
        Compute cryptographic hash of a file.

        Args:
            file_path: Path to file
            algorithm: Hash algorithm ('sha256', 'sha1', 'md5')

        Returns:
            Hexadecimal hash string
        """
        hash_obj = hashlib.new(algorithm)

        try:
            with open(file_path, "rb") as f:
                # Read in chunks to handle large files
                while chunk := f.read(8192):
                    hash_obj.update(chunk)

            return hash_obj.hexdigest()

        except Exception as e:
            logger.error(f"Failed to compute hash for {file_path}: {e}")
            raise

    def get_git_info(self) -> Dict[str, Any]:
        """
        Capture comprehensive Git repository information.

        Returns:
            Dictionary with git revision, branch, status, and remote info
        """
        git_info = {}

        try:
            # Get current commit hash
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            )
            git_info["commit_hash"] = result.stdout.strip()

            # Get abbreviated commit hash
            result = subprocess.run(
                ["git", "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            git_info["commit_hash_short"] = result.stdout.strip()

            # Get current branch
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            git_info["branch"] = result.stdout.strip()

            # Get commit timestamp
            result = subprocess.run(
                ["git", "show", "-s", "--format=%ct", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            git_info["commit_timestamp"] = int(result.stdout.strip())

            # Get commit message
            result = subprocess.run(
                ["git", "show", "-s", "--format=%s", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            git_info["commit_message"] = result.stdout.strip()

            # Check for uncommitted changes
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            )
            git_info["has_uncommitted_changes"] = bool(result.stdout.strip())

            # Get remote origin URL
            try:
                result = subprocess.run(
                    ["git", "remote", "get-url", "origin"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                git_info["remote_origin"] = result.stdout.strip()
            except subprocess.CalledProcessError:
                git_info["remote_origin"] = None

            # Get list of modified files if any
            if git_info["has_uncommitted_changes"]:
                result = subprocess.run(
                    ["git", "status", "--porcelain", "--untracked-files=no"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                modified_files = [
                    line[3:]
                    for line in result.stdout.strip().split("\n")
                    if line.strip()
                ]
                git_info["modified_files"] = modified_files

            logger.info(
                f"Git info captured: {git_info['commit_hash_short']} on {git_info['branch']}"
            )

        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to get git info: {e}")
            git_info["error"] = str(e)

        return git_info

    def get_environment_info(self) -> Dict[str, Any]:
        """
        Capture comprehensive environment information.

        Returns:
            Dictionary with Python, PyTorch, CUDA, and system information
        """
        env_info = {}

        # Python information
        env_info["python"] = {
            "version": sys.version,
            "version_info": list(sys.version_info),
            "executable": sys.executable,
            "platform": platform.platform(),
            "architecture": platform.architecture(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        }

        # PyTorch information
        env_info["pytorch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "cudnn_version": torch.backends.cudnn.version()
            if torch.cuda.is_available()
            else None,
            "num_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }

        # CUDA device information
        if torch.cuda.is_available():
            devices = []
            for i in range(torch.cuda.device_count()):
                device_info = {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_total": torch.cuda.get_device_properties(i).total_memory,
                    "memory_reserved": torch.cuda.memory_reserved(i),
                    "memory_allocated": torch.cuda.memory_allocated(i),
                }
                devices.append(device_info)
            env_info["cuda_devices"] = devices

        # System environment variables (selective)
        relevant_env_vars = [
            "CUDA_VISIBLE_DEVICES",
            "PYTORCH_CUDA_ALLOC_CONF",
            "OMP_NUM_THREADS",
            "TOKENIZERS_PARALLELISM",
        ]
        env_vars = {}
        for var in relevant_env_vars:
            if var in os.environ:
                env_vars[var] = os.environ[var]
        env_info["environment_variables"] = env_vars

        return env_info

    def load_checkpoint_metadata(self) -> Dict[str, Any]:
        """
        Extract metadata from checkpoint without loading full model.

        Returns:
            Dictionary with checkpoint configuration and training info
        """
        try:
            # Load checkpoint with metadata only
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

            metadata = {
                "file_size_bytes": self.checkpoint_path.stat().st_size,
                "file_size_mb": round(
                    self.checkpoint_path.stat().st_size / (1024 * 1024), 2
                ),
            }

            # Extract available metadata
            if "config" in checkpoint:
                metadata["model_config"] = checkpoint["config"]

            if "epoch" in checkpoint:
                metadata["training_epoch"] = checkpoint["epoch"]

            if "best_metrics" in checkpoint:
                metadata["best_metrics"] = checkpoint["best_metrics"]

            if "merge_info" in checkpoint:
                metadata["merge_info"] = checkpoint["merge_info"]

            # Count parameters
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
                total_params = sum(
                    p.numel()
                    for p in state_dict.values()
                    if isinstance(p, torch.Tensor)
                )
                metadata["total_parameters"] = total_params
                metadata["state_dict_keys"] = len(state_dict)

            logger.info(
                f"Checkpoint metadata extracted: {metadata.get('total_parameters', 'unknown')} parameters"
            )

            return metadata

        except Exception as e:
            logger.error(f"Failed to load checkpoint metadata: {e}")
            raise

    def load_scheduler_config(self) -> Dict[str, Any]:
        """Load and validate scheduler configuration."""
        try:
            with open(self.scheduler_config_path, "r") as f:
                config = yaml.safe_load(f)

            logger.info("Scheduler configuration loaded successfully")
            return config

        except Exception as e:
            logger.error(f"Failed to load scheduler config: {e}")
            raise

    def load_labels_index(self) -> Dict[str, Any]:
        """Load and validate labels index."""
        try:
            with open(self.labels_index_path, "r") as f:
                index = json.load(f)

            logger.info(f"Labels index loaded: {len(index)} entries")
            return index

        except Exception as e:
            logger.error(f"Failed to load labels index: {e}")
            raise

    def generate_manifest(self) -> Dict[str, Any]:
        """
        Generate the complete deployment manifest.

        Returns:
            Complete manifest dictionary ready for JSON serialization
        """
        logger.info("Generating deployment manifest...")
        start_time = time.time()

        manifest = {
            "manifest_version": "1.0",
            "generated_at": time.time(),
            "generated_by": f"{os.getenv('USER', 'unknown')}@{platform.node()}",
            "deployment_target": "v5.0.0-prod",
        }

        # File hashes and metadata
        manifest["files"] = {
            "checkpoint": {
                "path": str(self.checkpoint_path),
                "sha256": self.compute_file_hash(self.checkpoint_path, "sha256"),
                "sha1": self.compute_file_hash(self.checkpoint_path, "sha1"),
                "size_bytes": self.checkpoint_path.stat().st_size,
                "metadata": self.load_checkpoint_metadata(),
            },
            "scheduler_config": {
                "path": str(self.scheduler_config_path),
                "sha256": self.compute_file_hash(self.scheduler_config_path, "sha256"),
                "content": self.load_scheduler_config(),
            },
            "labels_index": {
                "path": str(self.labels_index_path),
                "sha256": self.compute_file_hash(self.labels_index_path, "sha256"),
                "size_bytes": self.labels_index_path.stat().st_size,
                "entries_count": len(self.load_labels_index()),
            },
        }

        # Git repository information
        manifest["git"] = self.get_git_info()

        # Environment information
        manifest["environment"] = self.get_environment_info()

        # Deployment configuration
        manifest["deployment"] = {
            "model_name": "lrm_v5_prod",
            "version_tag": "v5.0.0-prod",
            "promotion_stage": "canary",
            "target_traffic_fraction": 0.05,
            "rollback_checkpoint": None,  # Will be set during deployment
            "monitoring_config": {
                "wilson_lb_threshold": 0.90,
                "max_violations": 0,
                "max_ece": 0.03,
                "max_brier": 0.12,
                "p95_latency_target_ms": None,  # To be set based on budget
            },
        }

        # Integrity verification
        manifest["integrity"] = {
            "manifest_hash": None,  # Will be computed after manifest is complete
            "verification_timestamp": None,
            "signed_by": None,  # Will be set if GPG signing is used
        }

        # Generate time
        generation_time = time.time() - start_time
        manifest["generation_time_seconds"] = round(generation_time, 3)

        # Compute manifest hash (excluding the integrity section)
        manifest_copy = manifest.copy()
        manifest_copy.pop("integrity")
        manifest_json = json.dumps(manifest_copy, sort_keys=True, indent=2)
        manifest_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
        manifest["integrity"]["manifest_hash"] = manifest_hash
        manifest["integrity"]["verification_timestamp"] = time.time()

        logger.info(f"Manifest generated successfully in {generation_time:.2f}s")
        logger.info(f"  - Manifest hash: {manifest_hash[:16]}...")
        logger.info(
            f"  - Git commit: {manifest['git'].get('commit_hash_short', 'unknown')}"
        )
        logger.info(
            f"  - Model parameters: {manifest['files']['checkpoint']['metadata'].get('total_parameters', 'unknown'):,}"
        )

        return manifest

    def save_manifest(self, manifest: Dict[str, Any]) -> None:
        """Save manifest to JSON file with proper formatting."""
        try:
            with open(self.output_path, "w") as f:
                json.dump(manifest, f, indent=2, sort_keys=True, default=str)

            logger.info(f"Manifest saved to {self.output_path}")
            logger.info(f"  - File size: {self.output_path.stat().st_size} bytes")

            # Verify saved manifest
            with open(self.output_path, "r") as f:
                verification_manifest = json.load(f)

            if (
                verification_manifest["integrity"]["manifest_hash"]
                != manifest["integrity"]["manifest_hash"]
            ):
                raise ValueError("Manifest integrity verification failed after save")

            logger.info("Manifest integrity verified after save")

        except Exception as e:
            logger.error(f"Failed to save manifest: {e}")
            if self.output_path.exists():
                self.output_path.unlink()
            raise

    def run(self) -> None:
        """Execute the complete manifest generation process."""
        logger.info("Starting manifest generation...")

        try:
            # Generate manifest
            manifest = self.generate_manifest()

            # Save to file
            self.save_manifest(manifest)

            logger.info("Manifest generation completed successfully!")
            logger.info("Next steps:")
            logger.info(
                f"  1. Sign manifest: gpg --detach-sign --armor {self.output_path}"
            )
            logger.info("  2. Register model with manifest")
            logger.info("  3. Deploy to canary environment")

        except Exception as e:
            logger.error(f"Manifest generation failed: {e}")
            raise


def main():
    """Main entry point for the manifest generation script."""
    parser = argparse.ArgumentParser(
        description="Generate comprehensive deployment manifest for production model release",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard usage (from TODO.md promotion crank)
  python scripts/make_manifest.py \\
    --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \\
    --scheduler configs/scheduler_v5.yaml \\
    --labels_index data/_index.json \\
    --out artifacts/manifest_v5.json
  
  # With custom target
  python scripts/make_manifest.py \\
    --ckpt model.pt --scheduler config.yaml --labels_index index.json \\
    --out manifest.json --target v5.1.0-experimental
        """,
    )

    parser.add_argument(
        "--ckpt",
        "--checkpoint",
        dest="checkpoint_path",
        required=True,
        help="Path to fused model checkpoint",
    )

    parser.add_argument(
        "--scheduler",
        "--scheduler-config",
        dest="scheduler_config_path",
        required=True,
        help="Path to scheduler configuration YAML",
    )

    parser.add_argument(
        "--labels_index",
        "--labels-index",
        dest="labels_index_path",
        required=True,
        help="Path to labels index JSON file",
    )

    parser.add_argument(
        "--out",
        "--output",
        dest="output_path",
        required=True,
        help="Output path for generated manifest JSON",
    )

    parser.add_argument(
        "--target",
        "--deployment-target",
        default="v5.0.0-prod",
        help="Deployment target version (default: v5.0.0-prod)",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Generate manifest
        generator = ManifestGenerator(
            args.checkpoint_path,
            args.scheduler_config_path,
            args.labels_index_path,
            args.output_path,
        )
        generator.run()

        logger.info("SUCCESS: Manifest generation completed - ready for GPG signing")
        logger.info(f"Next: gpg --detach-sign --armor {args.output_path}")

    except KeyboardInterrupt:
        logger.info("Manifest generation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"FAILED: Manifest generation error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
