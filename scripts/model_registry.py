#!/usr/bin/env python3
"""
Model Registry Script for V5 Production Deployment

Manages model versioning, registration, and deployment lifecycle through a
centralized registry system. Provides model discovery, version management,
and deployment tracking for production ML systems.

This script implements the third step of the V5 promotion crank:
  python scripts/model_registry.py register \
    --name lrm_v5_prod --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \
    --manifest artifacts/manifest_v5.json --tag v5.0.0-prod

Features:
- Model registration with version tagging
- Manifest-based integrity verification
- Deployment status tracking
- Rollback capability management
- Git integration for release tagging
"""

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, Any, Optional, List
import warnings
import subprocess
import shutil

import torch
import yaml

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class ModelRegistry:
    """
    Centralized model registry for production deployment management.
    
    Manages:
    - Model version registration and discovery
    - Deployment status tracking
    - Rollback capability
    - Integrity verification via manifests
    - Git tag integration for releases
    """
    
    def __init__(self, registry_path: Optional[str] = None):
        """
        Initialize model registry.
        
        Args:
            registry_path: Path to registry database (defaults to artifacts/model_registry.json)
        """
        if registry_path is None:
            registry_path = Path(__file__).parent.parent / "artifacts" / "model_registry.json"
        
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing registry or create new
        self.registry = self._load_registry()
        
        logger.info(f"Model Registry initialized: {self.registry_path}")
        logger.info(f"  - Registered models: {len(self.registry.get('models', {}))}")
    
    def _load_registry(self) -> Dict[str, Any]:
        """Load registry from disk or create new empty registry."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, 'r') as f:
                    registry = json.load(f)
                logger.info(f"Loaded existing registry with {len(registry.get('models', {}))} models")
                return registry
            except Exception as e:
                logger.warning(f"Failed to load registry, creating new: {e}")
        
        # Create new empty registry
        return {
            'registry_version': '1.0',
            'created_at': time.time(),
            'models': {},
            'deployments': {},
            'metadata': {
                'total_registrations': 0,
                'active_deployments': 0
            }
        }
    
    def _save_registry(self) -> None:
        """Save registry to disk with atomic write."""
        temp_path = self.registry_path.with_suffix('.tmp')
        
        try:
            with open(temp_path, 'w') as f:
                json.dump(self.registry, f, indent=2, sort_keys=True, default=str)
            
            # Atomic move
            shutil.move(str(temp_path), str(self.registry_path))
            
            logger.debug(f"Registry saved to {self.registry_path}")
            
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")
            if temp_path.exists():
                temp_path.unlink()
            raise
    
    def _validate_manifest(self, manifest_path: Path) -> Dict[str, Any]:
        """Load and validate manifest file."""
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        
        try:
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            
            # Validate required fields
            required_fields = ['manifest_version', 'files', 'git', 'environment', 'deployment']
            missing_fields = [field for field in required_fields if field not in manifest]
            if missing_fields:
                raise ValueError(f"Manifest missing required fields: {missing_fields}")
            
            # Validate file hashes
            checkpoint_info = manifest.get('files', {}).get('checkpoint', {})
            if not checkpoint_info.get('sha256'):
                raise ValueError("Manifest missing checkpoint SHA256 hash")
            
            logger.info(f"Manifest validation passed: {manifest_path.name}")
            return manifest
            
        except Exception as e:
            logger.error(f"Manifest validation failed: {e}")
            raise
    
    def _validate_checkpoint(self, checkpoint_path: Path, expected_hash: str) -> None:
        """Validate checkpoint exists and matches expected hash."""
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Compute checkpoint hash
        import hashlib
        hash_obj = hashlib.sha256()
        with open(checkpoint_path, 'rb') as f:
            while chunk := f.read(8192):
                hash_obj.update(chunk)
        
        actual_hash = hash_obj.hexdigest()
        
        if actual_hash != expected_hash:
            raise ValueError(f"Checkpoint hash mismatch. Expected: {expected_hash[:16]}..., Got: {actual_hash[:16]}...")
        
        logger.info(f"Checkpoint validation passed: {checkpoint_path.name}")
    
    def _create_git_tag(self, tag_name: str, message: str) -> bool:
        """Create and push git tag for model release."""
        try:
            # Create annotated tag
            subprocess.run(
                ['git', 'tag', '-a', tag_name, '-m', message],
                check=True, capture_output=True, text=True
            )
            
            # Push tag to remote
            subprocess.run(
                ['git', 'push', '--tags'],
                check=True, capture_output=True, text=True
            )
            
            logger.info(f"Git tag created and pushed: {tag_name}")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to create git tag: {e}")
            return False
    
    def register_model(self, name: str, checkpoint_path: str, manifest_path: str, 
                      tag: str, description: Optional[str] = None) -> str:
        """
        Register a new model version in the registry.
        
        Args:
            name: Model name (e.g., 'lrm_v5_prod')
            checkpoint_path: Path to model checkpoint
            manifest_path: Path to deployment manifest
            tag: Version tag (e.g., 'v5.0.0-prod')
            description: Optional model description
        
        Returns:
            Model registration ID (UUID)
        """
        logger.info(f"Registering model: {name} with tag {tag}")
        
        # Convert paths
        checkpoint_path = Path(checkpoint_path)
        manifest_path = Path(manifest_path)
        
        # Validate inputs
        manifest = self._validate_manifest(manifest_path)
        expected_hash = manifest['files']['checkpoint']['sha256']
        self._validate_checkpoint(checkpoint_path, expected_hash)
        
        # Generate registration ID
        registration_id = str(uuid.uuid4())
        
        # Create model entry
        model_entry = {
            'registration_id': registration_id,
            'name': name,
            'version_tag': tag,
            'description': description or f"Production deployment of {name}",
            'registered_at': time.time(),
            'status': 'registered',
            
            # File paths (store as absolute paths)
            'checkpoint_path': str(checkpoint_path.resolve()),
            'manifest_path': str(manifest_path.resolve()),
            
            # Manifest metadata
            'manifest_hash': manifest['integrity']['manifest_hash'],
            'git_commit': manifest['git'].get('commit_hash'),
            'git_commit_short': manifest['git'].get('commit_hash_short'),
            'model_parameters': manifest['files']['checkpoint']['metadata'].get('total_parameters'),
            'checkpoint_size_mb': manifest['files']['checkpoint']['metadata'].get('file_size_mb'),
            
            # Environment info
            'pytorch_version': manifest['environment']['pytorch']['version'],
            'cuda_version': manifest['environment']['pytorch']['cuda_version'],
            'python_version': manifest['environment']['python']['version_info'],
            
            # Deployment configuration
            'deployment_config': manifest.get('deployment', {}),
            
            # Registration metadata
            'registered_by': manifest.get('generated_by'),
            'registration_node': manifest['environment']['python'].get('platform'),
        }
        
        # Add to registry
        if 'models' not in self.registry:
            self.registry['models'] = {}
        
        self.registry['models'][registration_id] = model_entry
        
        # Update registry metadata
        self.registry['metadata']['total_registrations'] += 1
        self.registry['metadata']['last_registration'] = time.time()
        
        # Create git tag for release
        git_tag_message = f"{tag}: fused, gated, manifest-signed"
        tag_created = self._create_git_tag(tag, git_tag_message)
        model_entry['git_tag_created'] = tag_created
        
        # Save registry
        self._save_registry()
        
        logger.info(f"Model registered successfully:")
        logger.info(f"  - Registration ID: {registration_id}")
        logger.info(f"  - Name: {name}")
        logger.info(f"  - Version tag: {tag}")
        logger.info(f"  - Git commit: {model_entry.get('git_commit_short', 'unknown')}")
        logger.info(f"  - Parameters: {model_entry.get('model_parameters', 'unknown'):,}")
        logger.info(f"  - Git tag created: {tag_created}")
        
        return registration_id
    
    def list_models(self, name_filter: Optional[str] = None, 
                   status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List registered models with optional filtering.
        
        Args:
            name_filter: Filter by model name (substring match)
            status_filter: Filter by status ('registered', 'deployed', 'deprecated')
        
        Returns:
            List of model entries matching filters
        """
        models = list(self.registry.get('models', {}).values())
        
        # Apply name filter
        if name_filter:
            models = [m for m in models if name_filter.lower() in m.get('name', '').lower()]
        
        # Apply status filter
        if status_filter:
            models = [m for m in models if m.get('status') == status_filter]
        
        # Sort by registration time (newest first)
        models.sort(key=lambda m: m.get('registered_at', 0), reverse=True)
        
        return models
    
    def get_model(self, identifier: str) -> Optional[Dict[str, Any]]:
        """
        Get model by registration ID, name, or version tag.
        
        Args:
            identifier: Registration ID, model name, or version tag
        
        Returns:
            Model entry or None if not found
        """
        models = self.registry.get('models', {})
        
        # Try direct lookup by registration ID
        if identifier in models:
            return models[identifier]
        
        # Search by name or tag
        for model in models.values():
            if (model.get('name') == identifier or 
                model.get('version_tag') == identifier):
                return model
        
        return None
    
    def update_model_status(self, identifier: str, status: str, 
                           deployment_info: Optional[Dict[str, Any]] = None) -> bool:
        """
        Update model status and deployment information.
        
        Args:
            identifier: Model registration ID, name, or version tag
            status: New status ('registered', 'deployed', 'deprecated', 'failed')
            deployment_info: Optional deployment metadata
        
        Returns:
            True if update successful, False if model not found
        """
        model = self.get_model(identifier)
        if not model:
            logger.error(f"Model not found: {identifier}")
            return False
        
        registration_id = model['registration_id']
        
        # Update status
        self.registry['models'][registration_id]['status'] = status
        self.registry['models'][registration_id]['status_updated_at'] = time.time()
        
        # Add deployment info if provided
        if deployment_info:
            self.registry['models'][registration_id]['deployment_info'] = deployment_info
        
        # Update registry metadata
        if status == 'deployed':
            self.registry['metadata']['active_deployments'] = len([
                m for m in self.registry['models'].values() 
                if m.get('status') == 'deployed'
            ])
        
        # Save registry
        self._save_registry()
        
        logger.info(f"Model status updated: {identifier} -> {status}")
        return True
    
    def print_registry_summary(self) -> None:
        """Print a human-readable summary of the registry."""
        models = list(self.registry.get('models', {}).values())
        
        print("\n=== Model Registry Summary ===")
        print(f"Registry Path: {self.registry_path}")
        print(f"Total Models: {len(models)}")
        
        if not models:
            print("No models registered.")
            return
        
        # Group by status
        status_counts = {}
        for model in models:
            status = model.get('status', 'unknown')
            status_counts[status] = status_counts.get(status, 0) + 1
        
        print(f"Status Distribution: {dict(status_counts)}")
        print()
        
        # Show recent models
        recent_models = sorted(models, key=lambda m: m.get('registered_at', 0), reverse=True)[:5]
        
        print("Recent Models:")
        print(f"{'Name':<20} {'Tag':<15} {'Status':<10} {'Commit':<10} {'Registered'}")
        print("-" * 80)
        
        for model in recent_models:
            name = model.get('name', 'unknown')[:19]
            tag = model.get('version_tag', 'unknown')[:14] 
            status = model.get('status', 'unknown')[:9]
            commit = model.get('git_commit_short', 'unknown')[:9]
            reg_time = time.strftime('%Y-%m-%d %H:%M', time.localtime(model.get('registered_at', 0)))
            
            print(f"{name:<20} {tag:<15} {status:<10} {commit:<10} {reg_time}")


def main():
    """Main entry point for the model registry script."""
    parser = argparse.ArgumentParser(
        description="Model registry for production deployment management",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  register    Register a new model version
  list        List registered models  
  get         Get details for a specific model
  update      Update model status
  summary     Show registry summary

Examples:
  # Register model (from TODO.md promotion crank)
  python scripts/model_registry.py register \\
    --name lrm_v5_prod --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \\
    --manifest artifacts/manifest_v5.json --tag v5.0.0-prod
  
  # List all models
  python scripts/model_registry.py list
  
  # Get specific model
  python scripts/model_registry.py get --id lrm_v5_prod
  
  # Update deployment status
  python scripts/model_registry.py update --id lrm_v5_prod --status deployed
        """
    )
    
    parser.add_argument(
        '--registry-path',
        help='Path to registry database (default: artifacts/model_registry.json)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Register command
    register_parser = subparsers.add_parser('register', help='Register a new model')
    register_parser.add_argument('--name', required=True, help='Model name')
    register_parser.add_argument('--ckpt', '--checkpoint', dest='checkpoint_path', required=True, help='Path to model checkpoint')
    register_parser.add_argument('--manifest', dest='manifest_path', required=True, help='Path to deployment manifest')
    register_parser.add_argument('--tag', required=True, help='Version tag')
    register_parser.add_argument('--description', help='Model description')
    
    # List command
    list_parser = subparsers.add_parser('list', help='List registered models')
    list_parser.add_argument('--name-filter', help='Filter by model name')
    list_parser.add_argument('--status-filter', choices=['registered', 'deployed', 'deprecated', 'failed'], help='Filter by status')
    
    # Get command
    get_parser = subparsers.add_parser('get', help='Get model details')
    get_parser.add_argument('--id', '--identifier', dest='identifier', required=True, help='Model ID, name, or tag')
    
    # Update command
    update_parser = subparsers.add_parser('update', help='Update model status')
    update_parser.add_argument('--id', '--identifier', dest='identifier', required=True, help='Model ID, name, or tag')
    update_parser.add_argument('--status', required=True, choices=['registered', 'deployed', 'deprecated', 'failed'], help='New status')
    
    # Summary command
    summary_parser = subparsers.add_parser('summary', help='Show registry summary')
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        # Initialize registry
        registry = ModelRegistry(args.registry_path)
        
        # Execute command
        if args.command == 'register':
            registration_id = registry.register_model(
                args.name, 
                args.checkpoint_path,
                args.manifest_path,
                args.tag,
                args.description
            )
            print(f"Model registered successfully: {registration_id}")
            
        elif args.command == 'list':
            models = registry.list_models(args.name_filter, args.status_filter)
            
            if not models:
                print("No models found matching criteria.")
            else:
                print(f"Found {len(models)} model(s):\n")
                for model in models:
                    print(f"Name: {model['name']}")
                    print(f"  ID: {model['registration_id']}")
                    print(f"  Tag: {model['version_tag']}")
                    print(f"  Status: {model['status']}")
                    print(f"  Commit: {model.get('git_commit_short', 'unknown')}")
                    print(f"  Registered: {time.ctime(model['registered_at'])}")
                    print()
        
        elif args.command == 'get':
            model = registry.get_model(args.identifier)
            if not model:
                print(f"Model not found: {args.identifier}")
                sys.exit(1)
            
            print(json.dumps(model, indent=2, default=str))
        
        elif args.command == 'update':
            success = registry.update_model_status(args.identifier, args.status)
            if success:
                print(f"Model status updated: {args.identifier} -> {args.status}")
            else:
                print(f"Failed to update model: {args.identifier}")
                sys.exit(1)
        
        elif args.command == 'summary':
            registry.print_registry_summary()
        
        logger.info("Registry operation completed successfully")
        
    except KeyboardInterrupt:
        logger.info("Registry operation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Registry operation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()