# V5 Integration Pipeline Reproducible Baseline Framework

## Overview

The V5 Integration Pipeline Reproducible Baseline Framework provides comprehensive infrastructure for ensuring reproducible machine learning experiments with deterministic execution, environment fingerprinting, and baseline validation. This framework is specifically designed for the Constrained S-Expression Agent project but can be adapted for other ML pipelines.

## Key Components

### 1. Deterministic Environment Setup (`simulator/reproducibility.py`)

**SeedManager**: Global seed management for all random number generators
- Python `random`, NumPy, PyTorch CPU/CUDA, CUBLAS workspace configuration
- Context manager support for temporary deterministic execution
- Environment restoration capabilities

**EnvironmentFingerprinter**: Comprehensive environment metadata collection
- Git revision and dirty status detection
- CUDA/cuDNN version information
- Python/PyTorch/NumPy version tracking
- Platform and hostname identification
- Timestamp recording with timezone handling

**ArtifactHasher**: SHA256 integrity verification for artifacts
- File and directory hashing with recursive patterns
- PyTorch model state dict hashing
- Batch artifact processing with relative path handling

### 2. Manifest System (`simulator/reproducibility.py`)

**ReproducibilityManifest**: Pydantic model with JSON schema validation
- Environment metadata with type validation
- Artifact integrity hashes with SHA256 verification
- Configuration parameter tracking
- Metrics and validation results storage
- ISO timestamp formatting

**ManifestManager**: Manifest lifecycle management
- Generation with automatic environment capture
- JSON schema validation against formal specification
- Comparison utilities for manifest diff analysis
- Artifact integration with automatic hashing

### 3. Determinism Validation Framework (`simulator/determinism_validator.py`)

**DeterminismValidator**: Multi-run experiment validation
- Statistical analysis with variance tracking
- Configurable acceptance thresholds (≤1% absolute variance)
- Key vs secondary metric classification
- Automatic manifest integration

**MetricStats**: Statistical summary computation
- Mean, standard deviation, variance, range calculation
- Coefficient of variation for relative variance
- Threshold validation with configurable criteria
- JSON serialization for persistence

**Key Features:**
- Minimum 3 runs for statistical validity
- Separate thresholds for critical vs secondary metrics
- Comprehensive failure reason tracking
- Execution time monitoring

### 4. Baseline Validation Infrastructure (`simulator/baseline_validator.py`)

**V4BackboneReconstructor**: V4 equivalent system reconstruction
- Architectural simplification from current system
- Compatible weight transfer with shape validation
- V4-style inference mode configuration
- Gradient freezing for evaluation-only mode

**BaselineValidator**: Parity testing between V4 and current systems
- Success rate tolerance checking (±2% default)
- Aggregate metric comparison with configurable thresholds
- Statistical distribution testing (Kolmogorov-Smirnov)
- Sample size validation (minimum 100 samples)

**BaselineComparison**: Detailed parity analysis
- Absolute and relative difference computation
- Tolerance validation per metric
- Common metric identification
- Structured comparison reporting

## Usage Examples

### Basic Determinism Validation

```python
from simulator.determinism_validator import validate_experiment_determinism

def my_experiment():
    # Your experiment code here
    model = create_model()
    results = evaluate_model(model, test_data)
    return {
        "accuracy": results.accuracy,
        "loss": results.loss,
        "success_rate": results.success_rate
    }

# Validate determinism with 5 runs
result = validate_experiment_determinism(
    experiment_function=my_experiment,
    experiment_id="my_model_v1",
    num_runs=5,
    key_metrics=["accuracy", "success_rate"],  # Stricter thresholds
    seed=1337
)

if result.passed_validation:
    print("✅ Experiment is deterministic!")
else:
    print("❌ Determinism issues found:")
    for reason in result.failure_reasons:
        print(f"  - {reason}")
```

### Baseline Parity Validation

```python
from simulator.baseline_validator import validate_baseline_parity

def evaluate_model(model, dataset):
    # Your evaluation function
    return {
        "success_rate": 0.85,
        "average_accuracy": 0.92,
        "per_sample_results": [...],  # Individual sample scores
        "total_budget_violations": 0
    }

# Validate V4 parity
result = validate_baseline_parity(
    current_model=my_current_model,
    test_dataset=test_samples,
    evaluation_function=evaluate_model,
    experiment_id="v4_parity_validation",
    seed=1337
)

print(f"V4 Success Rate: {result.success_rate_v4:.3f}")
print(f"Current Success Rate: {result.success_rate_current:.3f}")
print(f"Within Tolerance: {result.success_rate_within_tolerance}")
```

### Complete Framework Usage

```python
from simulator.reproducibility import SeedManager, ManifestManager

# 1. Set deterministic environment
seed_manager = SeedManager(1337)
with seed_manager.deterministic_context():
    
    # 2. Generate manifest
    manifest_manager = ManifestManager("artifacts")
    manifest = manifest_manager.generate_manifest(
        experiment_id="comprehensive_validation",
        config={
            "model_type": "LRM",
            "architecture": "transformer",
            "hidden_dim": 512
        }
    )
    
    # 3. Add artifacts
    model_path = "artifacts/trained_model.pth"
    torch.save(model.state_dict(), model_path)
    manifest_manager.add_artifacts(manifest, [model_path])
    
    # 4. Run validations
    determinism_result = validate_experiment_determinism(...)
    parity_result = validate_baseline_parity(...)
    
    # 5. Save comprehensive manifest
    manifest.validation_results = {
        "determinism": determinism_result.dict(),
        "parity": parity_result.dict()
    }
    manifest_manager.save_manifest(manifest)
```

### Command Line Interface

```bash
# Run complete validation pipeline
python scripts/reproducibility_framework.py \
    --experiment-id v5_integration_test \
    --mode full \
    --seed 1337

# Run only determinism validation
python scripts/reproducibility_framework.py \
    --experiment-id det_test \
    --mode determinism-only \
    --artifact-dir ./my_artifacts

# Run only parity validation
python scripts/reproducibility_framework.py \
    --experiment-id parity_test \
    --mode parity-only \
    --verbose
```

## Configuration and Thresholds

### Determinism Thresholds

```python
DETERMINISM_THRESHOLDS = {
    "max_absolute_variance": 0.01,     # ≤1% absolute variance for key metrics
    "max_relative_variance": 0.005,    # ≤0.5% relative variance for secondary metrics
    "min_runs": 3,                     # Minimum validation runs
    "confidence_level": 0.95,          # Statistical confidence level
}
```

### Parity Thresholds

```python
PARITY_THRESHOLDS = {
    "success_rate_tolerance": 0.02,        # ±2% success rate tolerance
    "metric_absolute_tolerance": 0.01,     # ±1% absolute tolerance for key metrics
    "metric_relative_tolerance": 0.05,     # ±5% relative tolerance for secondary metrics
    "distribution_ks_threshold": 0.05,     # Kolmogorov-Smirnov test threshold
    "min_sample_size": 100,                # Minimum samples for statistical validation
}
```

## Manifest Schema

The framework uses a formal JSON schema for manifest validation:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": ["version", "experiment_id", "environment", "created_at"],
  "properties": {
    "version": {"type": "string", "pattern": "^\\d+\\.\\d+$"},
    "experiment_id": {"type": "string", "minLength": 8},
    "environment": {
      "type": "object",
      "required": ["python_version", "torch_version", "seed_used"],
      "properties": {
        "python_version": {"type": "string"},
        "git_revision": {"type": ["string", "null"]},
        "cuda_version": {"type": ["string", "null"]},
        "seed_used": {"type": "integer"}
      }
    },
    "artifacts": {
      "type": "object",
      "patternProperties": {
        ".*": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"}
      }
    }
  }
}
```

## Quality Gates and Success Criteria

### Determinism Validation
- **Pass Criteria**: All key metrics within ≤1% absolute variance across runs
- **Secondary Metrics**: More lenient thresholds (2x tolerance)
- **Statistical Validity**: Minimum 3 runs required
- **Execution Stability**: Track runtime variance for performance regression detection

### Baseline Parity Validation
- **Success Rate Parity**: Within ±2% of V4 baseline
- **Metric Compatibility**: All comparable metrics within tolerance
- **Statistical Significance**: Kolmogorov-Smirnov test for distribution similarity
- **Sample Size**: Minimum 100 samples for statistical validity

## Integration with Existing Systems

### With CI/CD Pipelines
```yaml
# .github/workflows/reproducibility.yml
- name: Validate Reproducibility
  run: |
    python scripts/reproducibility_framework.py \
      --experiment-id ${{ github.sha }} \
      --mode full \
      --artifact-dir ./ci_artifacts
```

### With Quality Gates
```python
# Integration with existing gatekeeper system
from simulator.determinism_validator import validate_experiment_determinism

def validate_model_determinism(model_path, test_data):
    """Quality gate for model determinism."""
    def experiment():
        model = load_model(model_path)
        return evaluate_model(model, test_data)
    
    result = validate_experiment_determinism(
        experiment_function=experiment,
        experiment_id=f"gate_check_{int(time.time())}",
        num_runs=3
    )
    
    if not result.passed_validation:
        raise QualityGateError(f"Determinism check failed: {result.failure_reasons}")
```

## Error Handling and Logging

The framework uses structured logging with JSON output for machine processing:

```python
import structlog
logger = structlog.get_logger(__name__)

# Structured logging example
logger.info(
    "Determinism validation completed",
    experiment_id=experiment_id,
    passed=result.passed_validation,
    num_runs=result.num_runs,
    failure_count=len(result.failure_reasons)
)
```

## Performance Considerations

### Optimization Strategies
- **Parallel Execution**: Independent validation runs can be parallelized
- **Caching**: Manifest and artifact hashes cached for repeated validations
- **Incremental Validation**: Skip validation if artifacts unchanged
- **Resource Limits**: Configurable timeouts and memory limits

### Scalability
- **Large Datasets**: Batch processing with configurable chunk sizes
- **Model Sizes**: Streaming hash computation for large model files
- **Storage**: Compressed manifest storage for large experiments
- **Cleanup**: Automatic artifact cleanup with configurable retention

## Troubleshooting

### Common Issues

**Non-Deterministic Results:**
- Check CUDA version compatibility
- Verify PyTorch version supports deterministic algorithms
- Ensure all random number generators are seeded
- Check for non-deterministic operations in custom code

**Baseline Parity Failures:**
- Verify V4 reconstruction accuracy
- Check evaluation function consistency
- Validate test dataset representativeness
- Review tolerance thresholds for appropriateness

**Schema Validation Errors:**
- Verify manifest structure matches schema
- Check artifact hash format (64-character SHA256)
- Validate timestamp format (ISO 8601)
- Ensure required fields are present

### Debug Mode
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Run with verbose output
python scripts/reproducibility_framework.py \
    --experiment-id debug_test \
    --verbose
```

## Extending the Framework

### Custom Validators
```python
from simulator.determinism_validator import DeterminismValidator

class CustomValidator(DeterminismValidator):
    def custom_analysis(self, metrics):
        # Add custom analysis logic
        pass
```

### Additional Metrics
```python
def enhanced_experiment_function():
    # Your experiment code
    return {
        "standard_metrics": {...},
        "custom_metrics": {
            "domain_specific_score": 0.95,
            "efficiency_ratio": 1.2
        }
    }
```

### Integration Hooks
```python
# Pre/post validation hooks
class HookedValidator(DeterminismValidator):
    def run_determinism_experiment(self, *args, **kwargs):
        self.pre_validation_hook()
        result = super().run_determinism_experiment(*args, **kwargs)
        self.post_validation_hook(result)
        return result
```

## Future Enhancements

- **Distributed Validation**: Support for multi-node validation runs
- **Advanced Statistics**: Bayesian analysis and confidence intervals
- **Visualization**: Automated plots and charts for validation results
- **Integration APIs**: REST endpoints for external system integration
- **Real-time Monitoring**: Live validation dashboards
- **Historical Analysis**: Trend analysis across experiment versions