#!/usr/bin/env python3
"""
Comprehensive test suite for the V5 Integration Pipeline Reproducible Baseline Framework.

Tests cover:
- Deterministic environment setup and seed management
- Manifest generation, validation, and comparison
- Determinism validation with statistical analysis
- Baseline parity testing and V4 reconstruction
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
import torch
import torch.nn as nn
import numpy as np

# Import the modules under test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.reproducibility import (
    SeedManager, 
    EnvironmentFingerprinter, 
    ArtifactHasher, 
    ManifestManager,
    ReproducibilityManifest,
    MANIFEST_SCHEMA
)
from simulator.determinism_validator import (
    DeterminismValidator,
    MetricStats,
    validate_experiment_determinism
)
from simulator.baseline_validator import (
    BaselineValidator,
    V4BackboneReconstructor,
    BaselineComparison,
    validate_baseline_parity
)


class TestSeedManager:
    """Test suite for SeedManager."""
    
    def test_seed_initialization(self):
        """Test seed manager initialization."""
        seed = 42
        manager = SeedManager(seed)
        assert manager.seed == seed
        assert not manager._environment_set
    
    def test_deterministic_environment_setup(self):
        """Test deterministic environment configuration."""
        manager = SeedManager(1337)
        
        # Set environment
        manager.set_deterministic_environment()
        assert manager._environment_set
        
        # Check CUDA settings if available
        if torch.cuda.is_available():
            assert torch.backends.cudnn.deterministic
            assert not torch.backends.cudnn.benchmark
        
        # Check environment variable
        assert os.environ.get('PYTHONHASHSEED') == '1337'
    
    def test_deterministic_context_manager(self):
        """Test deterministic context manager."""
        manager = SeedManager(42)
        
        with manager.deterministic_context():
            assert manager._environment_set
        
        # Should be restored after context
        # Note: CUDA settings may not be fully restored in test environment
    
    def test_reproducible_random_numbers(self):
        """Test that random numbers are reproducible."""
        seed = 999
        
        # First run
        manager1 = SeedManager(seed)
        with manager1.deterministic_context():
            torch.manual_seed(seed)  # Explicit reseed for test
            random1 = torch.randn(5)
            np_random1 = np.random.randn(5)
        
        # Second run with same seed
        manager2 = SeedManager(seed)
        with manager2.deterministic_context():
            torch.manual_seed(seed)  # Explicit reseed for test
            random2 = torch.randn(5)
            np_random2 = np.random.randn(5)
        
        # Should be identical
        assert torch.allclose(random1, random2, atol=1e-10)
        assert np.allclose(np_random1, np_random2, atol=1e-10)


class TestEnvironmentFingerprinter:
    """Test suite for EnvironmentFingerprinter."""
    
    @patch('subprocess.check_output')
    @patch('subprocess.run')
    def test_get_git_info_success(self, mock_run, mock_check_output):
        """Test successful git info retrieval."""
        # Mock git revision
        mock_check_output.return_value = b'abc123def456\n'
        
        # Mock git dirty check (clean repo)
        mock_run.return_value.returncode = 0
        
        revision, dirty = EnvironmentFingerprinter.get_git_info()
        
        assert revision == 'abc123def456'
        assert not dirty
    
    @patch('subprocess.check_output')
    @patch('subprocess.run')
    def test_get_git_info_dirty(self, mock_run, mock_check_output):
        """Test git info with dirty working directory."""
        mock_check_output.return_value = b'abc123def456\n'
        
        # Mock git dirty check (dirty repo)
        mock_run.return_value.returncode = 1
        
        revision, dirty = EnvironmentFingerprinter.get_git_info()
        
        assert revision == 'abc123def456'
        assert dirty
    
    def test_get_cuda_info(self):
        """Test CUDA info retrieval."""
        cuda_version, cudnn_version = EnvironmentFingerprinter.get_cuda_info()
        
        if torch.cuda.is_available():
            assert cuda_version is not None
            # cuDNN version might be None if not available
        else:
            assert cuda_version is None
            assert cudnn_version is None
    
    def test_capture_environment(self):
        """Test complete environment capture."""
        seed = 123
        env_info = EnvironmentFingerprinter.capture_environment(seed)
        
        assert env_info.seed_used == seed
        assert env_info.python_version is not None
        assert env_info.platform_info is not None
        assert env_info.torch_version is not None
        assert env_info.numpy_version is not None
        assert env_info.timestamp is not None
        assert env_info.hostname is not None


class TestArtifactHasher:
    """Test suite for ArtifactHasher."""
    
    def test_hash_file(self):
        """Test file hashing."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content for hashing")
            temp_path = f.name
        
        try:
            hash_value = ArtifactHasher.hash_file(temp_path)
            
            # Should be 64-character hex string (SHA256)
            assert len(hash_value) == 64
            assert all(c in '0123456789abcdef' for c in hash_value)
            
            # Should be reproducible
            hash_value2 = ArtifactHasher.hash_file(temp_path)
            assert hash_value == hash_value2
            
        finally:
            os.unlink(temp_path)
    
    def test_hash_file_not_found(self):
        """Test hashing non-existent file."""
        with pytest.raises(FileNotFoundError):
            ArtifactHasher.hash_file("/nonexistent/file.txt")
    
    def test_hash_directory(self):
        """Test directory hashing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test files
            (temp_path / "file1.txt").write_text("content1")
            (temp_path / "file2.txt").write_text("content2")
            (temp_path / "subdir").mkdir()
            (temp_path / "subdir" / "file3.txt").write_text("content3")
            
            hashes = ArtifactHasher.hash_directory(temp_path, "*.txt")
            
            assert "file1.txt" in hashes
            assert "file2.txt" in hashes
            assert len(hashes) == 2  # Should not include subdir/file3.txt
            
            # Test recursive pattern
            all_hashes = ArtifactHasher.hash_directory(temp_path, "**/*.txt")
            assert len(all_hashes) >= 2
    
    def test_hash_model_state(self):
        """Test PyTorch model state hashing."""
        model = nn.Linear(10, 5)
        hash1 = ArtifactHasher.hash_model_state(model)
        
        # Should be 64-character hex string
        assert len(hash1) == 64
        
        # Should be reproducible for same model
        hash2 = ArtifactHasher.hash_model_state(model)
        assert hash1 == hash2
        
        # Should be different for different model
        model2 = nn.Linear(10, 5)
        hash3 = ArtifactHasher.hash_model_state(model2)
        assert hash1 != hash3


class TestManifestManager:
    """Test suite for ManifestManager."""
    
    def test_generate_manifest(self):
        """Test manifest generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = ManifestManager(temp_dir)
            
            manifest = manager.generate_manifest(
                experiment_id="test_exp_001",
                config={"param1": "value1"},
                seed=42
            )
            
            assert manifest.experiment_id == "test_exp_001"
            assert manifest.config == {"param1": "value1"}
            assert manifest.environment["seed_used"] == 42
    
    def test_validate_manifest(self):
        """Test manifest validation against schema."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = ManifestManager(temp_dir)
            
            # Valid manifest
            valid_manifest = {
                "version": "1.0",
                "experiment_id": "test_exp_001",
                "environment": {
                    "python_version": "3.11.0",
                    "torch_version": "2.0.0",
                    "seed_used": 42
                },
                "created_at": "2024-01-01T12:00:00"
            }
            
            assert manager.validate_manifest(valid_manifest)
            
            # Invalid manifest (missing required fields)
            invalid_manifest = {
                "version": "1.0",
                "experiment_id": "test"
            }
            
            assert not manager.validate_manifest(invalid_manifest)
    
    def test_save_and_load_manifest(self):
        """Test manifest save/load cycle."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = ManifestManager(temp_dir)
            
            # Generate and save manifest
            original_manifest = manager.generate_manifest(
                experiment_id="test_save_load",
                config={"test": True}
            )
            
            save_path = manager.save_manifest(original_manifest)
            assert save_path.exists()
            
            # Load manifest
            loaded_manifest = manager.load_manifest()
            
            assert loaded_manifest.experiment_id == original_manifest.experiment_id
            assert loaded_manifest.config == original_manifest.config
    
    def test_compare_manifests(self):
        """Test manifest comparison."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = ManifestManager(temp_dir)
            
            # Create two similar manifests
            manifest1 = manager.generate_manifest("exp1", {"param": "value1"})
            manifest2 = manager.generate_manifest("exp2", {"param": "value2"})
            
            comparison = manager.compare_manifests(manifest1, manifest2)
            
            assert not comparison["summary"]["identical_config"]
            assert "config_differences" in comparison
            
            # Test identical manifests
            manifest3 = manager.generate_manifest("exp1", {"param": "value1"})
            manifest3.environment = manifest1.environment  # Make environments identical
            
            identical_comparison = manager.compare_manifests(manifest1, manifest3)
            assert identical_comparison["summary"]["identical_config"]


class TestMetricStats:
    """Test suite for MetricStats."""
    
    def test_metric_stats_calculation(self):
        """Test metric statistics calculation."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = MetricStats("test_metric", values)
        
        assert stats.mean == 3.0
        assert stats.min_value == 1.0
        assert stats.max_value == 5.0
        assert stats.range_value == 4.0
        assert stats.variance > 0
        assert stats.std > 0
    
    def test_threshold_checking(self):
        """Test threshold checking functionality."""
        values = [1.0, 1.1, 0.9, 1.05, 0.95]  # Low variance
        stats = MetricStats("low_variance", values)
        
        assert stats.passes_threshold("absolute_variance", 0.5)  # Range = 0.2, should pass
        assert not stats.passes_threshold("absolute_variance", 0.1)  # Should fail
        
        assert stats.passes_threshold("relative_variance", 0.1)  # Low CV, should pass
    
    def test_empty_values_error(self):
        """Test error handling for empty values."""
        with pytest.raises(ValueError):
            MetricStats("empty", [])


class TestDeterminismValidator:
    """Test suite for DeterminismValidator."""
    
    def test_validator_initialization(self):
        """Test validator initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            validator = DeterminismValidator(seed=123, artifact_dir=temp_dir)
            
            assert validator.seed == 123
            assert validator.artifact_dir == Path(temp_dir)
    
    def test_deterministic_experiment(self):
        """Test deterministic experiment validation."""
        def deterministic_function():
            # Always return the same values
            return {"metric1": 1.0, "metric2": 2.0}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            validator = DeterminismValidator(artifact_dir=temp_dir)
            
            result = validator.run_determinism_experiment(
                experiment_function=deterministic_function,
                experiment_id="deterministic_test",
                num_runs=3,
                key_metrics=["metric1"]
            )
            
            assert result.passed_validation
            assert result.num_runs == 3
            assert len(result.failure_reasons) == 0
    
    def test_non_deterministic_experiment(self):
        """Test non-deterministic experiment detection."""
        def non_deterministic_function():
            # Return random values (should fail determinism check)
            import random
            return {"metric1": random.random(), "metric2": random.random()}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            validator = DeterminismValidator(artifact_dir=temp_dir)
            
            result = validator.run_determinism_experiment(
                experiment_function=non_deterministic_function,
                experiment_id="non_deterministic_test",
                num_runs=3,
                key_metrics=["metric1"]
            )
            
            # Should fail due to high variance
            assert not result.passed_validation
            assert len(result.failure_reasons) > 0


class TestV4BackboneReconstructor:
    """Test suite for V4BackboneReconstructor."""
    
    def test_reconstructor_initialization(self):
        """Test reconstructor initialization."""
        reconstructor = V4BackboneReconstructor()
        assert reconstructor.config == {}
    
    def test_v4_backbone_reconstruction(self):
        """Test V4 backbone reconstruction."""
        # Create a mock current model
        current_model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )
        
        reconstructor = V4BackboneReconstructor()
        v4_model = reconstructor.reconstruct_v4_backbone(current_model)
        
        # Should return a model (exact implementation depends on requirements)
        assert isinstance(v4_model, nn.Module)
        
        # Should be in eval mode and have frozen parameters
        assert not v4_model.training
        for param in v4_model.parameters():
            assert not param.requires_grad


class TestBaselineValidator:
    """Test suite for BaselineValidator."""
    
    def test_validator_initialization(self):
        """Test baseline validator initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            validator = BaselineValidator(seed=456, artifact_dir=temp_dir)
            
            assert validator.seed == 456
            assert validator.artifact_dir == Path(temp_dir)
    
    def test_baseline_comparison(self):
        """Test baseline comparison functionality."""
        v4_metrics = {"accuracy": 0.8, "loss": 0.2}
        current_metrics = {"accuracy": 0.82, "loss": 0.18}
        
        comparison = BaselineComparison(v4_metrics, current_metrics)
        
        assert "accuracy" in comparison.absolute_differences
        assert "loss" in comparison.absolute_differences
        assert comparison.absolute_differences["accuracy"] == 0.02
        assert comparison.absolute_differences["loss"] == 0.02


class MockEvaluationFunction:
    """Mock evaluation function for testing."""
    
    def __init__(self, base_success_rate=0.8, variance=0.01):
        self.base_success_rate = base_success_rate
        self.variance = variance
    
    def __call__(self, model, dataset):
        # Add small random variance to simulate realistic evaluation
        import random
        noise = (random.random() - 0.5) * self.variance
        
        return {
            "success_rate": self.base_success_rate + noise,
            "average_accuracy": 0.85 + noise,
            "per_sample_results": [
                self.base_success_rate + (random.random() - 0.5) * 0.1
                for _ in range(len(dataset))
            ]
        }


def test_validate_experiment_determinism_convenience_function():
    """Test the convenience function for determinism validation."""
    def simple_experiment():
        return {"result": 42.0}
    
    with tempfile.TemporaryDirectory() as temp_dir:
        result = validate_experiment_determinism(
            experiment_function=simple_experiment,
            experiment_id="convenience_test",
            num_runs=3,
            artifact_dir=temp_dir
        )
        
        assert result.experiment_id == "convenience_test"
        assert result.passed_validation  # Should pass since it's deterministic


def test_validate_baseline_parity_convenience_function():
    """Test the convenience function for baseline parity validation."""
    model = nn.Linear(10, 1)
    dataset = [{"input": torch.randn(10)} for _ in range(50)]
    
    eval_func = MockEvaluationFunction(base_success_rate=0.8, variance=0.001)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        result = validate_baseline_parity(
            current_model=model,
            test_dataset=dataset,
            evaluation_function=eval_func,
            experiment_id="parity_convenience_test",
            artifact_dir=temp_dir
        )
        
        assert result.experiment_id == "parity_convenience_test"
        # May pass or fail depending on V4 reconstruction vs current model performance


class TestIntegration:
    """Integration tests for the complete framework."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end reproducibility workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # 1. Set up deterministic environment
            seed_manager = SeedManager(1337)
            seed_manager.set_deterministic_environment()
            
            # 2. Generate manifest
            manifest_manager = ManifestManager(temp_dir)
            manifest = manifest_manager.generate_manifest(
                experiment_id="e2e_test",
                config={"test_mode": True}
            )
            
            # 3. Create and hash artifacts
            model = nn.Linear(5, 3)
            model_path = Path(temp_dir) / "test_model.pth"
            torch.save(model.state_dict(), model_path)
            
            manifest_manager.add_artifacts(manifest, [model_path])
            manifest_path = manifest_manager.save_manifest(manifest)
            
            # 4. Validate determinism
            def test_experiment():
                return {"accuracy": 0.95, "loss": 0.05}
            
            determinism_result = validate_experiment_determinism(
                experiment_function=test_experiment,
                experiment_id="e2e_determinism",
                num_runs=3,
                artifact_dir=temp_dir
            )
            
            # 5. Validate baseline parity
            dataset = [{"input": torch.randn(5)} for _ in range(100)]
            eval_func = MockEvaluationFunction()
            
            parity_result = validate_baseline_parity(
                current_model=model,
                test_dataset=dataset,
                evaluation_function=eval_func,
                experiment_id="e2e_parity",
                artifact_dir=temp_dir
            )
            
            # Verify results
            assert manifest_path.exists()
            assert determinism_result.passed_validation
            assert isinstance(parity_result.validation_passed, bool)  # May pass or fail
            
            # Verify artifact directory contains expected files
            artifact_files = list(Path(temp_dir).glob("*"))
            assert len(artifact_files) >= 3  # manifest, model, and validation results


if __name__ == "__main__":
    pytest.main([__file__, "-v"])