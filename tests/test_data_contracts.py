#!/usr/bin/env python3
"""
Comprehensive Tests for Data Contract Validation System

Tests all components of the data contract validation system including:
- JSONL Schema Validator
- Golden Alignment Verifier  
- Dataset Versioning System
- Data Quality Assurance Pipeline
- Training Pipeline Integration
"""

import json
import pytest
import tempfile
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from unittest.mock import patch, MagicMock
import yaml

from simulator.data_contracts import (
    ValidationConfig, JSONLSchemaValidator, GoldenAlignmentVerifier,
    DatasetVersioner, DataQualityAssurance, ValidationResult,
    SchemaValidationReport, AlignmentValidationReport, DatasetManifest
)
from simulator.training_integration import (
    TrainingDataValidator, require_valid_data, validate_before_training,
    DataContractValidationError
)


class TestValidationConfig:
    """Test ValidationConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ValidationConfig()
        
        assert config.min_candidates_per_group == 2
        assert config.max_missing_rate == 0.01
        assert config.r2_threshold == 0.97
        assert config.kendall_tau_threshold == 0.6
        assert config.sample_fraction == 0.05
        assert config.ambiguity_rate_threshold == 0.05
        
        # Check required fields
        expected_fields = {
            'template_id', 'instance_id', 'action_id', 
            'delta_risk', 'cost_vector'
        }
        assert config.required_fields == expected_fields
    
    def test_custom_config(self):
        """Test custom configuration values."""
        custom_fields = {'field1', 'field2'}
        config = ValidationConfig(
            min_candidates_per_group=3,
            required_fields=custom_fields,
            r2_threshold=0.95,
            max_missing_rate=0.02
        )
        
        assert config.min_candidates_per_group == 3
        assert config.required_fields == custom_fields
        assert config.r2_threshold == 0.95
        assert config.max_missing_rate == 0.02


class TestJSONLSchemaValidator:
    """Test JSONL Schema Validator."""
    
    @pytest.fixture
    def validator(self):
        """Create validator instance."""
        return JSONLSchemaValidator(ValidationConfig())
    
    @pytest.fixture
    def valid_records(self):
        """Create valid test records."""
        return [
            {
                "template_id": "template_A",
                "instance_id": "inst_001",
                "action_id": "action_1",
                "delta_risk": 0.5,
                "cost_vector": [1.0, 2.0],
                "features": {"feature1": 0.8}
            },
            {
                "template_id": "template_A",
                "instance_id": "inst_001", 
                "action_id": "action_2",
                "delta_risk": 0.3,
                "cost_vector": [1.5, 2.5],
                "features": {"feature1": 0.6}
            },
            {
                "template_id": "template_B",
                "instance_id": "inst_002",
                "action_id": "action_1",
                "delta_risk": 0.7,
                "cost_vector": [0.5, 1.0],
                "features": {"feature1": 0.9, "feature2": 0.4}
            },
            {
                "template_id": "template_B", 
                "instance_id": "inst_002",
                "action_id": "action_2",
                "delta_risk": 0.2,
                "cost_vector": [0.8, 1.2],
                "features": {"feature1": 0.7}
            }
        ]
    
    def create_test_jsonl(self, records: List[Dict], filepath: Path) -> None:
        """Create test JSONL file."""
        with open(filepath, 'w') as f:
            for record in records:
                json.dump(record, f)
                f.write('\n')
    
    def test_valid_file(self, validator, valid_records, tmp_path):
        """Test validation of valid JSONL file."""
        test_file = tmp_path / "test_valid.jsonl"
        self.create_test_jsonl(valid_records, test_file)
        
        result = validator.validate_file(test_file)
        
        assert result.passed
        assert len(result.errors) == 0
        assert result.metrics['valid_records'] == 4
        assert result.metrics['listwise_groups'] == 2  # 2 groups with 2 candidates each
        assert result.metrics['singleton_groups'] == 0
    
    def test_missing_file(self, validator):
        """Test validation of non-existent file."""
        result = validator.validate_file("/nonexistent/file.jsonl")
        
        assert not result.passed
        assert len(result.errors) == 1
        assert "File not found" in result.errors[0]
    
    def test_invalid_json(self, validator, tmp_path):
        """Test file with invalid JSON."""
        test_file = tmp_path / "test_invalid.jsonl"
        with open(test_file, 'w') as f:
            f.write('{"valid": "json"}\n')
            f.write('invalid json line\n')
            f.write('{"another": "valid"}\n')
        
        result = validator.validate_file(test_file)
        
        assert not result.passed
        assert result.metrics['parse_errors'] == 1
        assert result.metrics['valid_records'] == 0  # Schema validation would fail
    
    def test_missing_required_fields(self, validator, tmp_path):
        """Test records missing required fields."""
        records = [
            {"template_id": "test", "instance_id": "inst1"},  # Missing required fields
            {
                "template_id": "test",
                "instance_id": "inst1", 
                "action_id": "act1",
                "delta_risk": 0.5,
                "cost_vector": [1.0]
            }
        ]
        
        test_file = tmp_path / "test_missing.jsonl"
        self.create_test_jsonl(records, test_file)
        
        result = validator.validate_file(test_file)
        
        assert not result.passed
        assert result.metrics['schema_violations'] == 1
        assert result.metrics['valid_records'] == 1
    
    def test_singleton_groups(self, validator, tmp_path):
        """Test detection of singleton groups."""
        records = [
            {
                "template_id": "template_A",
                "instance_id": "inst_001",
                "action_id": "action_1", 
                "delta_risk": 0.5,
                "cost_vector": [1.0]
            }
            # Only one candidate in group - should fail listwise requirement
        ]
        
        test_file = tmp_path / "test_singleton.jsonl"
        self.create_test_jsonl(records, test_file)
        
        result = validator.validate_file(test_file)
        
        assert not result.passed
        assert "singleton groups" in result.errors[0]
        assert result.metrics['singleton_groups'] == 1
        assert result.metrics['listwise_groups'] == 0
    
    def test_duplicate_detection(self, validator, tmp_path):
        """Test duplicate record detection."""
        records = [
            {
                "template_id": "test",
                "instance_id": "inst1",
                "action_id": "act1",
                "delta_risk": 0.5,
                "cost_vector": [1.0]
            },
            {
                "template_id": "test", 
                "instance_id": "inst1",
                "action_id": "act1",  # Duplicate key
                "delta_risk": 0.6,
                "cost_vector": [1.1]
            }
        ]
        
        test_file = tmp_path / "test_duplicates.jsonl"
        self.create_test_jsonl(records, test_file)
        
        result = validator.validate_file(test_file)
        
        assert result.metrics['duplicate_count'] == 1


class TestGoldenAlignmentVerifier:
    """Test Golden Alignment Verifier."""
    
    @pytest.fixture
    def verifier(self):
        """Create verifier instance."""
        return GoldenAlignmentVerifier(ValidationConfig())
    
    def create_label_file(self, labels: List[Dict], filepath: Path) -> None:
        """Create test label file."""
        with open(filepath, 'w') as f:
            for label in labels:
                json.dump(label, f)
                f.write('\n')
    
    def test_perfect_alignment(self, verifier, tmp_path):
        """Test perfect alignment between stored and recomputed labels."""
        # Create test data with perfect alignment
        np.random.seed(42)
        n_records = 100
        
        stored_labels = []
        recomputed_labels = []
        
        for i in range(n_records):
            template_id = f"template_{i % 5}"  # 5 templates
            instance_id = f"inst_{i:03d}"
            action_id = f"action_{i % 2}"
            
            # Same value for both (perfect alignment)
            value = np.random.exponential(0.15)
            
            stored_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "delta_risk": value
            })
            
            recomputed_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "voi_true": value
            })
        
        stored_file = tmp_path / "stored.jsonl"
        recomputed_file = tmp_path / "recomputed.jsonl"
        
        self.create_label_file(stored_labels, stored_file)
        self.create_label_file(recomputed_labels, recomputed_file)
        
        result = verifier.verify_alignment(stored_file, recomputed_file)
        
        assert result.passed
        assert result.metrics['r2_score'] > 0.99  # Should be nearly perfect
        assert result.metrics['kendall_tau'] > 0.95
        assert result.metrics['ambiguity_rate'] < 0.01
    
    def test_poor_alignment(self, verifier, tmp_path):
        """Test poor alignment detection."""
        # Create test data with poor alignment
        np.random.seed(42)
        n_records = 100
        
        stored_labels = []
        recomputed_labels = []
        
        for i in range(n_records):
            template_id = f"template_{i % 3}"
            instance_id = f"inst_{i:03d}"
            action_id = f"action_{i % 2}"
            
            # Poor alignment - different values
            stored_value = np.random.exponential(0.15)
            recomputed_value = np.random.exponential(0.25) + 0.1  # Different distribution
            
            stored_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "delta_risk": stored_value
            })
            
            recomputed_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "voi_true": recomputed_value
            })
        
        stored_file = tmp_path / "stored.jsonl"
        recomputed_file = tmp_path / "recomputed.jsonl"
        
        self.create_label_file(stored_labels, stored_file)
        self.create_label_file(recomputed_labels, recomputed_file)
        
        result = verifier.verify_alignment(stored_file, recomputed_file)
        
        assert not result.passed  # Should fail due to poor alignment
        assert result.metrics['r2_score'] < 0.97
        assert len(result.errors) > 0
    
    def test_high_ambiguity(self, verifier, tmp_path):
        """Test high ambiguity rate detection."""
        # Create data with high ambiguity (many zeros in recomputed)
        stored_labels = []
        recomputed_labels = []
        
        for i in range(100):
            template_id = f"template_{i % 2}"
            instance_id = f"inst_{i:03d}"
            action_id = "action_1"
            
            stored_value = np.random.exponential(0.15)
            recomputed_value = 0.0 if i % 2 == 0 else stored_value  # 50% ambiguous
            
            stored_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "delta_risk": stored_value
            })
            
            recomputed_labels.append({
                "template_id": template_id,
                "instance_id": instance_id,
                "action_id": action_id,
                "voi_true": recomputed_value
            })
        
        stored_file = tmp_path / "stored.jsonl"
        recomputed_file = tmp_path / "recomputed.jsonl"
        
        self.create_label_file(stored_labels, stored_file)
        self.create_label_file(recomputed_labels, recomputed_file)
        
        result = verifier.verify_alignment(stored_file, recomputed_file)
        
        assert not result.passed
        assert result.metrics['ambiguity_rate'] > 0.05  # Above threshold
        assert "ambiguity rate" in " ".join(result.errors)


class TestDatasetVersioner:
    """Test Dataset Versioning System."""
    
    @pytest.fixture
    def versioner(self, tmp_path):
        """Create versioner instance."""
        return DatasetVersioner(tmp_path)
    
    def create_test_data_files(self, data_dir: Path) -> List[Path]:
        """Create test data files."""
        files = []
        
        # Create some test JSONL files
        for i in range(3):
            file_path = data_dir / f"shard_{i}.jsonl"
            with open(file_path, 'w') as f:
                for j in range(10):
                    record = {
                        "template_id": f"template_{j % 3}",
                        "instance_id": f"inst_{i}_{j}",
                        "action_id": f"action_{j % 2}",
                        "delta_risk": float(j * 0.1),
                        "cost_vector": [float(j), float(j + 1)]
                    }
                    json.dump(record, f)
                    f.write('\n')
            files.append(file_path)
        
        return files
    
    def test_create_manifest(self, versioner):
        """Test manifest creation."""
        # Create test files
        files = self.create_test_data_files(versioner.data_dir)
        
        # Create manifest
        shard_patterns = [f.name for f in files]
        manifest = versioner.create_manifest(shard_patterns, version="test_v1")
        
        assert manifest.version == "test_v1"
        assert len(manifest.shard_hashes) == 3
        assert manifest.total_records == 30  # 3 files * 10 records each
        
        # All hashes should be valid SHA256
        for shard_hash in manifest.shard_hashes.values():
            assert len(shard_hash) == 64
            assert all(c in '0123456789abcdef' for c in shard_hash)
    
    def test_save_load_manifest(self, versioner):
        """Test saving and loading manifest."""
        # Create test files and manifest
        files = self.create_test_data_files(versioner.data_dir)
        shard_patterns = [f.name for f in files]
        original_manifest = versioner.create_manifest(shard_patterns)
        
        # Save manifest
        manifest_path = versioner.save_manifest(original_manifest)
        assert manifest_path.exists()
        
        # Load manifest
        loaded_manifest = versioner.load_manifest()
        
        assert loaded_manifest is not None
        assert loaded_manifest.version == original_manifest.version
        assert loaded_manifest.shard_hashes == original_manifest.shard_hashes
        assert loaded_manifest.total_records == original_manifest.total_records
    
    def test_verify_integrity_success(self, versioner):
        """Test successful integrity verification."""
        # Create test files and manifest
        files = self.create_test_data_files(versioner.data_dir)
        shard_patterns = [f.name for f in files]
        manifest = versioner.create_manifest(shard_patterns)
        versioner.save_manifest(manifest)
        
        # Verify integrity
        result = versioner.verify_integrity(manifest)
        
        assert result.passed
        assert len(result.errors) == 0
        assert result.metrics['verified_shards'] == 3
        assert result.metrics['missing_shards'] == 0
    
    def test_verify_integrity_failure(self, versioner):
        """Test integrity verification with file changes."""
        # Create test files and manifest
        files = self.create_test_data_files(versioner.data_dir)
        shard_patterns = [f.name for f in files]
        manifest = versioner.create_manifest(shard_patterns)
        
        # Modify one file after manifest creation
        with open(files[0], 'a') as f:
            f.write('{"modified": true}\n')
        
        # Verify integrity (should fail)
        result = versioner.verify_integrity(manifest)
        
        assert not result.passed
        assert len(result.errors) == 1
        assert "Hash mismatch" in result.errors[0]
    
    def test_missing_files(self, versioner):
        """Test integrity verification with missing files."""
        # Create manifest with non-existent files
        manifest = DatasetManifest(
            version="test",
            created_at="2024-01-01T00:00:00Z",
            shard_hashes={"nonexistent.jsonl": "abc123"},
            total_records=0,
            validation_results={},
            config_hash="def456"
        )
        
        result = versioner.verify_integrity(manifest)
        
        assert not result.passed
        assert len(result.errors) == 1
        assert "Missing shard file" in result.errors[0]


class TestDataQualityAssurance:
    """Test comprehensive data quality assurance."""
    
    @pytest.fixture
    def qa_pipeline(self):
        """Create QA pipeline instance."""
        config = ValidationConfig(
            r2_threshold=0.95,  # Relaxed for testing
            kendall_tau_threshold=0.5
        )
        return DataQualityAssurance(config)
    
    def create_test_files(self, tmp_path: Path) -> tuple:
        """Create test data files."""
        # Create valid JSONL files
        data_files = []
        for i in range(2):
            file_path = tmp_path / f"test_data_{i}.jsonl"
            records = []
            for j in range(20):
                record = {
                    "template_id": f"template_{j % 3}",
                    "instance_id": f"inst_{i}_{j // 2}",  # Multiple candidates per instance
                    "action_id": f"action_{j % 2}",
                    "delta_risk": float(j * 0.1),
                    "cost_vector": [float(j), float(j + 1)]
                }
                records.append(record)
            
            with open(file_path, 'w') as f:
                for record in records:
                    json.dump(record, f)
                    f.write('\n')
            
            data_files.append(str(file_path))
        
        return data_files
    
    def test_full_validation_success(self, qa_pipeline, tmp_path):
        """Test successful full validation pipeline."""
        # Create test files
        data_files = self.create_test_files(tmp_path)
        
        # Run full validation
        result = qa_pipeline.run_full_validation(
            data_paths=data_files,
            output_dir=str(tmp_path / "audits")
        )
        
        assert result.passed
        assert 'schema_validation' in result.metrics
        assert 'integrity_verification' in result.metrics
        
        # Check that report was created
        report_path = tmp_path / "audits" / "voi_schema_report.json"
        assert report_path.exists()
        
        with open(report_path) as f:
            report = json.load(f)
        
        assert report['validation_passed']
        assert 'schema_results' in report


class TestTrainingIntegration:
    """Test training pipeline integration."""
    
    @pytest.fixture
    def training_validator(self):
        """Create training validator instance."""
        return TrainingDataValidator()
    
    def create_test_config(self, tmp_path: Path, data_files: List[str]) -> Path:
        """Create test training configuration."""
        config = {
            'seed': 2025,
            'model': {'name': 'test-model'},
            'data': {
                'world_traces': data_files[:1],
                'epistemic_traces': data_files[1:] if len(data_files) > 1 else []
            },
            'training': {
                'batch_size': 32,
                'max_steps': 1000
            }
        }
        
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        return config_path
    
    def create_test_data_files(self, tmp_path: Path) -> List[str]:
        """Create test data files for training."""
        data_files = []
        
        # Create valid JSONL files
        for i in range(2):
            file_path = tmp_path / f"data_{i}.jsonl"
            with open(file_path, 'w') as f:
                for j in range(10):
                    record = {
                        "template_id": f"template_{j % 2}",
                        "instance_id": f"inst_{i}_{j // 2}",
                        "action_id": f"action_{j % 2}", 
                        "delta_risk": float(j * 0.1),
                        "cost_vector": [float(j), float(j + 1)]
                    }
                    json.dump(record, f)
                    f.write('\n')
            
            data_files.append(str(file_path))
        
        return data_files
    
    def test_validate_config_success(self, training_validator, tmp_path):
        """Test successful configuration validation."""
        # Create test data and config
        data_files = self.create_test_data_files(tmp_path)
        config_path = self.create_test_config(tmp_path, data_files)
        
        # Should pass validation
        result = training_validator.validate_config(str(config_path), "stage1")
        assert result
    
    def test_validate_config_missing_data(self, training_validator, tmp_path):
        """Test validation with missing data files."""
        # Create config with non-existent data files
        data_files = ["/nonexistent/file.jsonl"]
        config_path = self.create_test_config(tmp_path, data_files)
        
        # Should fail validation
        result = training_validator.validate_config(str(config_path), "stage1")
        assert not result
    
    def test_require_valid_data_decorator_success(self, tmp_path):
        """Test successful decorator validation."""
        # Create test data and config
        data_files = []
        for i in range(1):
            file_path = tmp_path / f"data_{i}.jsonl"
            with open(file_path, 'w') as f:
                for j in range(4):  # Create listwise groups
                    record = {
                        "template_id": "template_1",
                        "instance_id": f"inst_{j // 2}",
                        "action_id": f"action_{j % 2}",
                        "delta_risk": float(j * 0.1),
                        "cost_vector": [float(j)]
                    }
                    json.dump(record, f)
                    f.write('\n')
            data_files.append(str(file_path))
        
        config_path = self.create_test_config(tmp_path, data_files)
        
        # Define test function with decorator
        @require_valid_data(stage="stage1", strict=False)
        def test_training_function(config_path: str):
            return "success"
        
        # Should not raise exception
        result = test_training_function(str(config_path))
        assert result == "success"
    
    def test_require_valid_data_decorator_failure(self, tmp_path):
        """Test decorator with validation failure."""
        # Create config with missing data
        config_path = self.create_test_config(tmp_path, ["/nonexistent/file.jsonl"])
        
        # Define test function with strict decorator
        @require_valid_data(stage="stage1", strict=True)
        def test_training_function(config_path: str):
            return "success"
        
        # Should raise exception
        with pytest.raises(DataContractValidationError):
            test_training_function(str(config_path))
    
    def test_validate_before_training_success(self, tmp_path):
        """Test standalone validation function success."""
        # Create valid test data
        data_files = []
        for i in range(1):
            file_path = tmp_path / f"data_{i}.jsonl"
            with open(file_path, 'w') as f:
                for j in range(4):
                    record = {
                        "template_id": "template_1",
                        "instance_id": f"inst_{j // 2}",
                        "action_id": f"action_{j % 2}",
                        "delta_risk": float(j * 0.1),
                        "cost_vector": [float(j)]
                    }
                    json.dump(record, f)
                    f.write('\n')
            data_files.append(str(file_path))
        
        config_path = self.create_test_config(tmp_path, data_files)
        
        # Should not exit
        try:
            validate_before_training(str(config_path), "stage1")
        except SystemExit:
            pytest.fail("validate_before_training should not exit on success")
    
    def test_validate_before_training_failure(self, tmp_path):
        """Test standalone validation function failure."""
        # Create config with missing data
        config_path = self.create_test_config(tmp_path, ["/nonexistent/file.jsonl"])
        
        # Should exit with code 1
        with pytest.raises(SystemExit) as exc_info:
            validate_before_training(str(config_path), "stage1")
        
        assert exc_info.value.code == 1


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])