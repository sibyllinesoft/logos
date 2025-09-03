#!/usr/bin/env python3
"""
V5 Integration Pipeline Reproducible Baseline Framework - Main Script.

This script demonstrates the complete reproducibility framework including:
- Deterministic environment setup
- Manifest generation and validation
- Determinism validation with statistical analysis
- Baseline parity testing between V4 and current implementations

Usage:
    python scripts/reproducibility_framework.py --experiment-id my_experiment --mode full
    python scripts/reproducibility_framework.py --experiment-id my_experiment --mode determinism-only
    python scripts/reproducibility_framework.py --experiment-id my_experiment --mode parity-only
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.reproducibility import SeedManager, ManifestManager, EnvironmentFingerprinter, ArtifactHasher
from simulator.determinism_validator import validate_experiment_determinism
from simulator.baseline_validator import validate_baseline_parity

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="ISO"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)


class MockLRMModel(nn.Module):
    """Mock Language Reasoning Model for demonstration purposes."""
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.reasoning_core = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        reasoned = self.reasoning_core(encoded)
        return self.decoder(reasoned)


def create_mock_dataset(num_samples: int = 1000, input_dim: int = 512) -> List[Dict[str, Any]]:
    """Create mock dataset for testing purposes."""
    torch.manual_seed(1337)  # Fixed seed for reproducible mock data
    
    dataset = []
    for i in range(num_samples):
        # Generate mock input data
        input_data = torch.randn(input_dim)
        
        # Generate mock target (simplified S-expression parsing task)
        target_success = torch.rand(1).item() > 0.3  # 70% success rate target
        target_metrics = {
            "accuracy": 0.8 + 0.2 * torch.rand(1).item(),
            "ir_validity": 0.95 + 0.05 * torch.rand(1).item(),
            "budget_violation_count": int(torch.randint(0, 3, (1,)).item())
        }
        
        dataset.append({
            "sample_id": f"sample_{i:04d}",
            "input": input_data,
            "target_success": target_success,
            "target_metrics": target_metrics
        })
    
    return dataset


def mock_experiment_function() -> Dict[str, float]:
    """Mock experiment function that returns metrics (for determinism validation)."""
    # Create mock model and data
    model = MockLRMModel()
    dataset = create_mock_dataset(100)
    
    # Run mock evaluation
    model.eval()
    with torch.no_grad():
        total_accuracy = 0.0
        total_ir_validity = 0.0
        total_budget_violations = 0
        success_count = 0
        
        for sample in dataset:
            # Mock forward pass
            input_tensor = sample["input"].unsqueeze(0)
            output = model(input_tensor)
            
            # Mock evaluation metrics
            predicted_success = torch.sigmoid(output.mean()).item() > 0.5
            if predicted_success and sample["target_success"]:
                success_count += 1
            
            total_accuracy += sample["target_metrics"]["accuracy"]
            total_ir_validity += sample["target_metrics"]["ir_validity"]
            total_budget_violations += sample["target_metrics"]["budget_violation_count"]
        
        # Add some controlled randomness to test determinism
        noise_factor = torch.randn(1).item() * 0.001  # Very small noise
        
        return {
            "success_rate": success_count / len(dataset) + noise_factor,
            "average_accuracy": total_accuracy / len(dataset) + noise_factor,
            "average_ir_validity": total_ir_validity / len(dataset) + noise_factor,
            "total_budget_violations": total_budget_violations,
            "evaluation_samples": len(dataset)
        }


def mock_evaluation_function(model: torch.nn.Module, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mock evaluation function for baseline parity testing."""
    model.eval()
    with torch.no_grad():
        per_sample_results = []
        total_accuracy = 0.0
        total_ir_validity = 0.0
        total_budget_violations = 0
        success_count = 0
        
        for sample in dataset:
            # Mock forward pass
            input_tensor = sample["input"].unsqueeze(0)
            output = model(input_tensor)
            
            # Mock evaluation
            sample_score = torch.sigmoid(output.mean()).item()
            per_sample_results.append(sample_score)
            
            predicted_success = sample_score > 0.5
            if predicted_success and sample["target_success"]:
                success_count += 1
            
            total_accuracy += sample["target_metrics"]["accuracy"]
            total_ir_validity += sample["target_metrics"]["ir_validity"]
            total_budget_violations += sample["target_metrics"]["budget_violation_count"]
        
        return {
            "success_rate": success_count / len(dataset),
            "average_accuracy": total_accuracy / len(dataset),
            "average_ir_validity": total_ir_validity / len(dataset),
            "total_budget_violations": total_budget_violations,
            "per_sample_results": per_sample_results,
            "evaluation_samples": len(dataset)
        }


def run_full_reproducibility_validation(experiment_id: str, artifact_dir: Path) -> Dict[str, Any]:
    """Run complete reproducibility validation pipeline."""
    logger.info("Starting full reproducibility validation pipeline")
    
    # 1. Set up deterministic environment
    seed = 1337
    seed_manager = SeedManager(seed)
    seed_manager.set_deterministic_environment()
    
    # 2. Generate baseline manifest
    manifest_manager = ManifestManager(artifact_dir)
    config = {
        "model_architecture": "MockLRMModel",
        "input_dim": 512,
        "hidden_dim": 256,
        "output_dim": 128,
        "dataset_size": 1000,
        "validation_runs": 3
    }
    
    manifest = manifest_manager.generate_manifest(
        experiment_id=experiment_id,
        config=config,
        seed=seed
    )
    
    # 3. Create mock artifacts and add to manifest
    model = MockLRMModel()
    torch.save(model.state_dict(), artifact_dir / "mock_model.pth")
    
    # Add artifact hashes
    manifest_manager.add_artifacts(manifest, [
        artifact_dir / "mock_model.pth"
    ])
    
    # Save manifest
    manifest_path = manifest_manager.save_manifest(manifest)
    
    # 4. Run determinism validation
    logger.info("Running determinism validation")
    determinism_result = validate_experiment_determinism(
        experiment_function=mock_experiment_function,
        experiment_id=f"{experiment_id}_determinism",
        num_runs=3,
        key_metrics=["success_rate", "average_accuracy"],
        artifact_dir=artifact_dir,
        config=config
    )
    
    # 5. Run baseline parity validation
    logger.info("Running baseline parity validation")
    test_dataset = create_mock_dataset(500)  # Smaller dataset for faster validation
    
    parity_result = validate_baseline_parity(
        current_model=model,
        test_dataset=test_dataset,
        evaluation_function=mock_evaluation_function,
        experiment_id=f"{experiment_id}_parity",
        artifact_dir=artifact_dir,
        config=config
    )
    
    # 6. Compile overall results
    overall_results = {
        "experiment_id": experiment_id,
        "seed_used": seed,
        "manifest_path": str(manifest_path),
        "determinism_validation": {
            "passed": determinism_result.passed_validation,
            "num_runs": determinism_result.num_runs,
            "metric_count": len(determinism_result.metric_stats),
            "failure_reasons": determinism_result.failure_reasons
        },
        "baseline_parity": {
            "passed": parity_result.validation_passed,
            "success_rate_v4": parity_result.success_rate_v4,
            "success_rate_current": parity_result.success_rate_current,
            "success_rate_within_tolerance": parity_result.success_rate_within_tolerance,
            "failure_reasons": parity_result.failure_reasons
        },
        "overall_validation_passed": (
            determinism_result.passed_validation and 
            parity_result.validation_passed
        ),
        "environment_info": manifest.environment
    }
    
    # Save comprehensive results
    results_path = artifact_dir / f"reproducibility_validation_{experiment_id}.json"
    with open(results_path, 'w') as f:
        json.dump(overall_results, f, indent=2, sort_keys=True)
    
    logger.info(f"Saved comprehensive results to {results_path}")
    return overall_results


def run_determinism_only(experiment_id: str, artifact_dir: Path) -> Dict[str, Any]:
    """Run determinism validation only."""
    logger.info("Running determinism validation only")
    
    config = {
        "mode": "determinism_only",
        "validation_runs": 5
    }
    
    result = validate_experiment_determinism(
        experiment_function=mock_experiment_function,
        experiment_id=experiment_id,
        num_runs=5,
        key_metrics=["success_rate", "average_accuracy"],
        artifact_dir=artifact_dir,
        config=config
    )
    
    return {
        "experiment_id": experiment_id,
        "mode": "determinism_only",
        "validation_passed": result.passed_validation,
        "failure_reasons": result.failure_reasons
    }


def run_parity_only(experiment_id: str, artifact_dir: Path) -> Dict[str, Any]:
    """Run baseline parity validation only."""
    logger.info("Running baseline parity validation only")
    
    # Set up deterministic environment
    seed_manager = SeedManager(1337)
    seed_manager.set_deterministic_environment()
    
    model = MockLRMModel()
    test_dataset = create_mock_dataset(500)
    
    config = {
        "mode": "parity_only",
        "test_samples": len(test_dataset)
    }
    
    result = validate_baseline_parity(
        current_model=model,
        test_dataset=test_dataset,
        evaluation_function=mock_evaluation_function,
        experiment_id=experiment_id,
        artifact_dir=artifact_dir,
        config=config
    )
    
    return {
        "experiment_id": experiment_id,
        "mode": "parity_only",
        "validation_passed": result.validation_passed,
        "success_rate_parity": result.success_rate_within_tolerance,
        "failure_reasons": result.failure_reasons
    }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="V5 Integration Pipeline Reproducible Baseline Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run full validation pipeline
    python scripts/reproducibility_framework.py --experiment-id exp_001 --mode full
    
    # Run only determinism validation
    python scripts/reproducibility_framework.py --experiment-id exp_001 --mode determinism-only
    
    # Run only baseline parity validation
    python scripts/reproducibility_framework.py --experiment-id exp_001 --mode parity-only
    
    # Specify custom artifact directory
    python scripts/reproducibility_framework.py --experiment-id exp_001 --artifact-dir ./my_artifacts
        """
    )
    
    parser.add_argument(
        "--experiment-id",
        required=True,
        help="Unique identifier for this experiment"
    )
    
    parser.add_argument(
        "--mode",
        choices=["full", "determinism-only", "parity-only"],
        default="full",
        help="Validation mode to run (default: full)"
    )
    
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for storing artifacts and results (default: artifacts)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for reproducibility (default: 1337)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level)
    
    # Create artifact directory
    args.artifact_dir.mkdir(exist_ok=True, parents=True)
    
    logger.info(f"Starting reproducibility validation with mode: {args.mode}")
    logger.info(f"Experiment ID: {args.experiment_id}")
    logger.info(f"Artifact directory: {args.artifact_dir}")
    logger.info(f"Seed: {args.seed}")
    
    start_time = time.time()
    
    try:
        # Run validation based on mode
        if args.mode == "full":
            results = run_full_reproducibility_validation(args.experiment_id, args.artifact_dir)
        elif args.mode == "determinism-only":
            results = run_determinism_only(args.experiment_id, args.artifact_dir)
        elif args.mode == "parity-only":
            results = run_parity_only(args.experiment_id, args.artifact_dir)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
        
        execution_time = time.time() - start_time
        
        # Print summary
        print("\n" + "="*60)
        print(f"REPRODUCIBILITY VALIDATION SUMMARY")
        print("="*60)
        print(f"Experiment ID: {results['experiment_id']}")
        print(f"Mode: {args.mode}")
        print(f"Execution Time: {execution_time:.2f} seconds")
        
        if args.mode == "full":
            print(f"Overall Validation: {'✅ PASSED' if results['overall_validation_passed'] else '❌ FAILED'}")
            print(f"Determinism Check: {'✅ PASSED' if results['determinism_validation']['passed'] else '❌ FAILED'}")
            print(f"Baseline Parity: {'✅ PASSED' if results['baseline_parity']['passed'] else '❌ FAILED'}")
            
            if not results['overall_validation_passed']:
                print("\nFailure Details:")
                for reason in results.get('determinism_validation', {}).get('failure_reasons', []):
                    print(f"  [Determinism] {reason}")
                for reason in results.get('baseline_parity', {}).get('failure_reasons', []):
                    print(f"  [Parity] {reason}")
        else:
            validation_key = "validation_passed"
            print(f"Validation: {'✅ PASSED' if results.get(validation_key, False) else '❌ FAILED'}")
            
            if not results.get(validation_key, False):
                print("\nFailure Details:")
                for reason in results.get('failure_reasons', []):
                    print(f"  - {reason}")
        
        print("="*60)
        
        # Exit with appropriate code
        if args.mode == "full":
            exit_code = 0 if results.get('overall_validation_passed', False) else 1
        else:
            exit_code = 0 if results.get('validation_passed', False) else 1
            
        sys.exit(exit_code)
        
    except Exception as e:
        logger.error(f"Validation failed with error: {e}", exc_info=True)
        print(f"\n❌ VALIDATION FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()