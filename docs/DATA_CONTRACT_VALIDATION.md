# Data Contract Validation System

A comprehensive data quality assurance system for LRM V5 that ensures data integrity, prevents silent corruption, and enforces quality gates before training execution.

## Overview

The Data Contract Validation System provides:

1. **JSONL Schema Validator** - Enforces listwise groups (≥2 candidates per group), validates required fields, and checks data quality
2. **Golden Alignment Verification** - Statistical validation with R² ≥0.97, Kendall τ ≥0.6 per template
3. **Dataset Versioning System** - Content-hash based versioning with SHA256 integrity checks
4. **Training Pipeline Integration** - Automatic validation gates that refuse execution on quality failures

## Quick Start

### Command Line Interface

```bash
# Full comprehensive validation
python scripts/validate_data_contracts.py full-validation \
  data/floors/*.jsonl \
  --stored-labels data/epistemic_traces/stored_labels.jsonl \
  --recomputed-labels data/voi_outputs/recomputed_labels.jsonl \
  --output-dir artifacts/audits

# Schema validation only
python scripts/validate_data_contracts.py validate-schema \
  data/floors/*.jsonl \
  --output artifacts/audits/schema_report.json

# Golden alignment verification
python scripts/validate_data_contracts.py validate-alignment \
  data/epistemic_traces/stored_labels.jsonl \
  data/voi_outputs/recomputed_labels.jsonl \
  --output artifacts/audits/alignment_report.json

# Training gate validation
python scripts/validate_data_contracts.py training-gate \
  configs/lrm_v5_train.yaml \
  --stage stage1
```

### Python API

```python
from simulator.data_contracts import DataQualityAssurance, ValidationConfig
from simulator.training_integration import validate_before_training

# Configure validation thresholds
config = ValidationConfig(
    r2_threshold=0.97,
    kendall_tau_threshold=0.6,
    max_missing_rate=0.01,
    ambiguity_rate_threshold=0.05
)

# Run comprehensive validation
qa_pipeline = DataQualityAssurance(config)
result = qa_pipeline.run_full_validation(
    data_paths=["data/floors/*.jsonl"],
    stored_labels_path="data/epistemic_traces/stored_labels.jsonl",
    recomputed_labels_path="data/voi_outputs/recomputed_labels.jsonl"
)

if result.passed:
    print("✅ All validation checks passed!")
else:
    print("❌ Validation failed:", result.errors)

# Training integration
validate_before_training("configs/lrm_v5_train.yaml", "stage1")
```

## Validation Components

### 1. JSONL Schema Validator

Validates JSONL data files against strict schema requirements:

#### Required Fields
- `template_id`: Template identifier (string)
- `instance_id`: Instance identifier (string) 
- `action_id`: Action identifier (string)
- `delta_risk`: Risk delta value (number)
- `cost_vector`: Cost vector (array of numbers)

#### Listwise Group Validation
- Enforces ≥2 candidates per group (template_id, instance_id)
- Rejects singleton groups that violate listwise learning requirements
- Reports group statistics and distribution

#### Data Quality Checks
- Missing field detection (≤1% threshold)
- NaN/null value validation
- Duplicate record detection (≤1% threshold)
- Feature presence validation
- JSON parsing error detection

#### Example Usage

```python
from simulator.data_contracts import JSONLSchemaValidator, ValidationConfig

validator = JSONLSchemaValidator(ValidationConfig())
result = validator.validate_file("data/floors/template_A.jsonl")

if result.passed:
    print(f"✅ Schema validation passed")
    print(f"Valid records: {result.metrics['valid_records']}")
    print(f"Listwise groups: {result.metrics['listwise_groups']}")
else:
    print("❌ Schema validation failed:")
    for error in result.errors:
        print(f"  - {error}")
```

### 2. Golden Alignment Verification

Verifies alignment between stored labels and recomputed values using statistical validation:

#### Statistical Thresholds
- **R² Score**: ≥0.97 (coefficient of determination)
- **Kendall τ**: ≥0.6 (rank correlation)
- **Ambiguity Rate**: ≤5% (percentage of ambiguous/zero values)
- **Sample Size**: 5% stratified sample per template

#### Per-Template Validation
- Validates each template separately
- Reports template-specific R² and Kendall τ
- Identifies problematic templates
- Supports template-specific thresholds

#### Outlier Detection
- Z-score based outlier identification
- Residual analysis for alignment quality
- Statistical significance testing

#### Example Usage

```python
from simulator.data_contracts import GoldenAlignmentVerifier

verifier = GoldenAlignmentVerifier(ValidationConfig())
result = verifier.verify_alignment(
    stored_labels_path="data/epistemic_traces/stored.jsonl",
    recomputed_labels_path="data/voi_outputs/recomputed.jsonl"
)

if result.passed:
    print(f"✅ Golden alignment verified")
    print(f"R² score: {result.metrics['r2_score']:.4f}")
    print(f"Kendall τ: {result.metrics['kendall_tau']:.4f}")
    print(f"Ambiguity rate: {result.metrics['ambiguity_rate']:.3f}")
else:
    print("❌ Golden alignment verification failed")
```

### 3. Dataset Versioning System

Content-based versioning with SHA256 hashing for data integrity:

#### Features
- SHA256 content hashing of all data shards
- Immutable dataset manifests (`data/_index.json`)
- Integrity verification against stored hashes
- Training pipeline integration with hash mismatch detection

#### Manifest Format
```json
{
  "version": "v20250101_120000",
  "created_at": "2025-01-01T12:00:00Z",
  "shard_hashes": {
    "floors/template_A.jsonl": "abc123...",
    "floors/template_B.jsonl": "def456...",
    "epistemic_traces/trace_001.jsonl": "ghi789..."
  },
  "total_records": 50000,
  "config_hash": "xyz890..."
}
```

#### Example Usage

```python
from simulator.data_contracts import DatasetVersioner

versioner = DatasetVersioner("data")

# Create version manifest
manifest = versioner.create_manifest([
    "floors/*.jsonl",
    "epistemic_traces/*.jsonl"
], version="v5_training")

# Save manifest
versioner.save_manifest(manifest)

# Verify integrity
result = versioner.verify_integrity()
if result.passed:
    print("✅ Dataset integrity verified")
else:
    print("❌ Integrity check failed - data corruption detected")
```

### 4. Training Pipeline Integration

Automatic validation gates that prevent training on corrupted or invalid data:

#### Decorator-based Validation

```python
from simulator.training_integration import require_valid_data

@require_valid_data(stage="stage1", strict=True)
def train_model(config_path: str):
    """Training function with automatic data validation."""
    # Training logic here - only executes if data passes validation
    pass

# Will raise DataContractValidationError if validation fails
train_model("configs/lrm_v5_train.yaml")
```

#### Standalone Validation Gates

```python
from simulator.training_integration import validate_before_training

# Validates data and exits with code 1 if validation fails
validate_before_training("configs/lrm_v5_train.yaml", "stage1")

# Training proceeds only if validation passes
print("Data validation passed - starting training...")
```

#### Stage-Specific Configurations

Different validation thresholds for different training stages:

```python
from simulator.training_integration import STAGE_CONFIGS

# Stage 1: Relaxed thresholds for initial training
stage1_config = STAGE_CONFIGS['stage1']  # R²≥0.95, τ≥0.55

# Stage 2: Stricter thresholds for fine-tuning  
stage2_config = STAGE_CONFIGS['stage2']  # R²≥0.97, τ≥0.6

# Evaluation: Strictest thresholds
eval_config = STAGE_CONFIGS['evaluation']  # R²≥0.98, τ≥0.65
```

## Validation Reports

The system generates comprehensive validation reports in JSON format:

### Schema Validation Report
```json
{
  "validation_passed": true,
  "total_records": 10000,
  "valid_records": 9995,
  "listwise_groups": 4998,
  "singleton_groups": 2,
  "missing_field_counts": {
    "template_id": 0,
    "delta_risk": 5
  },
  "feature_presence_stats": {
    "feature1": 0.98,
    "feature2": 0.85
  },
  "duplicate_count": 3
}
```

### Golden Alignment Report
```json
{
  "validation_passed": true,
  "sample_size": 500,
  "r2_score": 0.982,
  "kendall_tau": 0.731,
  "ambiguity_rate": 0.032,
  "template_statistics": {
    "template_A": {
      "r2": 0.985,
      "kendall_tau": 0.742,
      "sample_count": 150
    },
    "template_B": {
      "r2": 0.978,
      "kendall_tau": 0.708,
      "sample_count": 200
    }
  },
  "outlier_count": 12
}
```

### Comprehensive Quality Report
```json
{
  "validation_timestamp": "2025-01-01T12:00:00Z",
  "validation_passed": true,
  "total_errors": 0,
  "total_warnings": 3,
  "errors": [],
  "warnings": [
    "Schema/template_A.jsonl: 2 singleton groups found",
    "Alignment: Template template_C has low sample count"
  ],
  "metrics": {
    "schema_validation": {
      "files_validated": 5,
      "files_passed": 5,
      "total_records": 50000
    },
    "alignment_verification": {
      "r2_score": 0.982,
      "kendall_tau": 0.731
    },
    "integrity_verification": {
      "verified_shards": 8,
      "missing_shards": 0
    }
  }
}
```

## Integration with Training Pipeline

### Pre-Training Validation

Add to training scripts:

```python
#!/usr/bin/env python3
import sys
from simulator.training_integration import validate_before_training

def main():
    config_path = sys.argv[1]
    
    # Validate data before training
    validate_before_training(config_path, "stage1")
    
    # Proceed with training only if validation passes
    print("Starting training with validated data...")
    # ... training logic
```

### CI/CD Integration

Add to your CI pipeline:

```yaml
# .github/workflows/training.yml
- name: Validate Training Data
  run: |
    python scripts/validate_data_contracts.py training-gate \
      configs/lrm_v5_train.yaml \
      --stage stage1

- name: Train Model
  if: success()  # Only run if validation passes
  run: |
    python scripts/train_lrm.py configs/lrm_v5_train.yaml
```

### Makefile Integration

```makefile
.PHONY: validate-data train-stage1 train-stage2

validate-data:
	python scripts/validate_data_contracts.py full-validation \
		data/floors/*.jsonl \
		--output-dir artifacts/audits

train-stage1: validate-data
	python scripts/train_lrm.py configs/lrm_v5_train.yaml --stage stage1

train-stage2: validate-data  
	python scripts/train_lrm.py configs/lrm_v5_train.yaml --stage stage2
```

## Configuration Options

### ValidationConfig Parameters

```python
@dataclass
class ValidationConfig:
    # JSONL Schema Validation
    min_candidates_per_group: int = 2          # Minimum listwise candidates
    required_fields: Set[str] = {...}          # Required field set
    max_missing_rate: float = 0.01             # 1% max missing values
    duplicate_threshold: float = 0.01          # 1% max duplicate rate
    
    # Golden Alignment Verification
    r2_threshold: float = 0.97                 # R² coefficient threshold
    kendall_tau_threshold: float = 0.6         # Kendall τ threshold  
    sample_fraction: float = 0.05              # 5% stratified sample
    ambiguity_rate_threshold: float = 0.05     # 5% max ambiguous rate
    
    # Data Quality Thresholds
    outlier_z_threshold: float = 3.5           # Z-score outlier detection
```

### Environment Variables

```bash
# Override validation thresholds
export DATA_VALIDATION_R2_THRESHOLD=0.95
export DATA_VALIDATION_MISSING_RATE_THRESHOLD=0.02
export DATA_VALIDATION_STRICT_MODE=true

# Disable validation (development only)
export DATA_VALIDATION_DISABLED=false
```

## Best Practices

### 1. Development Workflow
1. **Generate/modify data** → Run schema validation
2. **Recompute labels** → Run alignment verification  
3. **Before training** → Run full validation pipeline
4. **Commit data** → Create versioned manifest

### 2. Production Deployment
1. **Strict validation** with high thresholds
2. **Automated validation** in CI/CD pipelines
3. **Version manifests** for reproducibility
4. **Monitor validation** metrics over time

### 3. Troubleshooting
1. **Check validation reports** for detailed error information
2. **Use debug logging** for detailed trace information
3. **Verify data sources** if alignment fails
4. **Check file permissions** for integrity verification

### 4. Performance Considerations
1. **Cache validation results** during development
2. **Use stratified sampling** for large datasets
3. **Parallel validation** of multiple files
4. **Incremental validation** for changed files only

## Error Codes and Troubleshooting

### Common Error Codes

| Error Code | Description | Solution |
|------------|-------------|----------|
| `SCHEMA_001` | Missing required fields | Add missing fields to data |
| `SCHEMA_002` | Singleton groups detected | Ensure ≥2 candidates per group |
| `SCHEMA_003` | High duplicate rate | Remove or fix duplicate records |
| `ALIGN_001` | Low R² score | Check label computation consistency |
| `ALIGN_002` | Low Kendall τ | Check rank correlation in labels |
| `ALIGN_003` | High ambiguity rate | Review ambiguous case handling |
| `HASH_001` | File hash mismatch | Data file has been modified |
| `HASH_002` | Missing data files | Ensure all data files are present |

### Troubleshooting Guide

**Q: Schema validation fails with singleton groups**
A: Ensure each (template_id, instance_id) combination has at least 2 action candidates. This is required for listwise learning.

**Q: Golden alignment shows low R² score**  
A: Check that stored and recomputed labels use the same computation method. Verify that both datasets reference the same underlying data.

**Q: Hash mismatch errors during training**
A: Data files have been modified since the manifest was created. Regenerate the manifest or restore the original files.

**Q: High ambiguity rate in alignment verification**
A: Review the ambiguous case detection logic. Ensure recomputed labels properly handle edge cases rather than defaulting to zero.

**Q: Training pipeline refuses to start**
A: Check the validation report in `artifacts/audits/` for detailed error information. Fix data quality issues before retrying.

## API Reference

See the comprehensive API documentation in the source files:
- `simulator/data_contracts.py` - Core validation components
- `simulator/training_integration.py` - Training pipeline integration
- `scripts/validate_data_contracts.py` - Command-line interface