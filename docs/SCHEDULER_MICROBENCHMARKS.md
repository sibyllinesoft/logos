# Scheduler Microbenchmarks with Off-Policy Replay Validation

## Overview

The Scheduler Microbenchmark system provides comprehensive evaluation of epistemic reasoning scheduler performance through off-policy replay validation, isolating scheduler capability from environment noise. This system enables precise measurement of scheduler prediction quality and entropy convergence behavior.

## Architecture

### Core Components

1. **Off-Policy Replay System** (`OffPolicyReplayEvaluator`)
   - Runs scheduler on logged belief states with fixed action slates
   - Computes correlation between predicted and realized ΔRisk/cost
   - Eliminates environment noise to isolate scheduler prediction quality
   - Validates against acceptance criteria (slope ∈ [0.9, 1.1] and R² ≥ 0.6)

2. **Probe Choice Entropy Analyzer** (`ProbeChoiceEntropyAnalyzer`)
   - Measures entropy over probe-type distribution per decision step
   - Tracks convergence behavior with downward trend detection
   - Detects "probe dithering" with monotonicity analysis (≤1 inflection allowed)
   - Provides statistical validation of entropy dynamics

3. **Performance Isolation Framework** (`SchedulerMicrobenchmarkSuite`)
   - Separates scheduler capability from environment variability
   - Validates VOI head predictions against ground truth outcomes
   - Cross-validation using logged data from successful/failed attempts
   - Statistical significance testing for scheduler improvements

4. **LRM Integration** (`LRMSchedulerAdapter`)
   - Adapts LRM V5 models for microbenchmark evaluation
   - Provides consistent interface between model and benchmark suite
   - Handles model loading, inference, and prediction extraction

## Key Features

### Off-Policy Replay Validation

```python
# Example usage
replay_evaluator = OffPolicyReplayEvaluator()

# Log decisions during normal operation
replay_entry = ReplayLogEntry(
    step_id="hanoi_step_1",
    belief_state=current_belief_state,
    action_slate=available_actions,
    chosen_action=selected_action,
    predicted_delta_risk=scheduler_prediction.delta_risk,
    predicted_cost=scheduler_prediction.cost,
    realized_delta_risk=actual_outcome.delta_risk,
    realized_cost=actual_outcome.cost,
    # ... additional fields
)
replay_evaluator.log_decision(replay_entry)

# Evaluate replay correlation
replay_result = replay_evaluator.evaluate_replay_correlation()
print(f"Acceptance criteria met: {replay_result.acceptance_criteria_met}")
print(f"ΔRisk correlation: {replay_result.correlation_delta_risk:.3f}")
print(f"R² score: {replay_result.r2_delta_risk:.3f}")
```

### Entropy Analysis

```python
# Track probe choice entropy
entropy_analyzer = ProbeChoiceEntropyAnalyzer()

# Update with probe counts at each decision step
probe_counts = {"lookahead": 45, "sampling": 30, "constraint": 20, "heuristic": 5}
entropy = entropy_analyzer.update_probe_distribution(probe_counts, timestamp)

# Analyze convergence patterns
convergence_result = entropy_analyzer.analyze_convergence()
print(f"Converged: {convergence_result.converged}")
print(f"Monotonicity violations: {convergence_result.monotonicity_violations}")
print(f"Entropy reduction: {convergence_result.initial_entropy - convergence_result.final_entropy:.3f}")
```

### Comprehensive Microbenchmarks

```python
# Run full microbenchmark suite
suite = create_scheduler_microbenchmark_suite()

performance_metrics = suite.run_microbenchmark(
    scheduler_fn=lrm_scheduler,
    golden_dataset=golden_test_cases,
    domain="hanoi",
    template="numeric", 
    noise_regime="mild"
)

# Results include all metrics
print(f"Off-policy replay: {performance_metrics.off_policy_replay.acceptance_criteria_met}")
print(f"Entropy convergence: {performance_metrics.entropy_analysis.converged}")
print(f"VOI prediction accuracy: {performance_metrics.voi_prediction_accuracy:.3f}")
```

## Usage Guide

### 1. Generate Golden Datasets

```bash
# Generate comprehensive golden datasets
python scripts/generate_scheduler_golden_dataset.py \
    --config configs/scheduler_microbenchmark_eval.yaml \
    --output-path artifacts/golden_datasets/scheduler_benchmarks.json \
    --parallel-workers 4
```

### 2. Run Microbenchmark Evaluation

```bash
# Evaluate scheduler with comprehensive microbenchmarks
python scripts/eval_scheduler_microbenchmarks.py \
    --config configs/scheduler_microbenchmark_eval.yaml \
    --model-path artifacts/models/lrm_v5/best_model.ckpt \
    --device cuda \
    --output-dir artifacts/scheduler_evaluation_results
```

### 3. Run Demonstration

```bash
# See complete demonstration of capabilities
python scripts/demo_scheduler_microbenchmarks.py
```

## Configuration

### Scheduler Evaluation Config (`scheduler_microbenchmark_eval.yaml`)

```yaml
scheduler_evaluation:
  domains: ["hanoi", "blocks", "arithmetic"]
  templates: ["numeric", "symbolic", "blocks", "combo"]
  noise_regimes: ["none", "mild", "heavy"]
  min_samples_per_regime: 100
  enable_voi_calibration: true
  enable_cross_validation: true

off_policy_replay:
  slope_range: [0.9, 1.1]  # Acceptance criteria for slope
  r2_threshold: 0.6        # Minimum R² for acceptance
  correlation_significance_threshold: 0.05

entropy_analysis:
  stability_threshold: 0.01
  max_monotonicity_violations: 1
  min_entropy_reduction: 0.2

quality_gates:
  replay_r2_min: 0.6
  entropy_convergence_rate_min: 0.8
  voi_accuracy_min: 0.6
  domain_consistency_min: 0.7
```

## Metrics and Validation

### Off-Policy Replay Metrics

- **Correlation (Pearson/Spearman)**: Between predicted and realized outcomes
- **R² Score**: Coefficient of determination for prediction quality
- **Regression Slope**: Should be ∈ [0.9, 1.1] for well-calibrated scheduler
- **RMSE**: Root mean square error for prediction accuracy
- **Acceptance Criteria**: Combination of slope and R² requirements

### Entropy Analysis Metrics

- **Initial/Final Entropy**: Starting and ending entropy values
- **Convergence Step**: When entropy stabilized
- **Monotonicity Violations**: Number of entropy increases (should be ≤1)
- **Entropy Rate**: Rate of entropy decrease over time
- **Convergence Success**: Boolean indicating successful convergence

### Performance Isolation Metrics

- **VOI Prediction Accuracy**: Correlation with ground truth VOI
- **Probe Efficiency**: ΔRisk/cost ratio for probe actions
- **Cross-Domain Consistency**: Performance consistency across domains
- **Noise Sensitivity**: Performance degradation under noise

## Quality Gates

The system enforces several quality gates for production readiness:

### Replay Validation Gates
- Slope ∈ [0.9, 1.1] for both ΔRisk and cost predictions
- R² ≥ 0.6 for both ΔRisk and cost predictions  
- Correlation significance p < 0.05

### Entropy Convergence Gates
- ≥80% of evaluation regimes show entropy convergence
- ≤1 monotonicity violation per evaluation
- ≥20% entropy reduction from initial to final

### Cross-Validation Gates
- Domain consistency ≥0.7 across different problem domains
- Template consistency ≥0.6 across different templates
- Noise degradation ≤10% for mild noise, ≤20% for heavy noise

## Integration with LRM V5 Pipeline

The microbenchmark system integrates seamlessly with the existing LRM V5 evaluation pipeline:

### Shared Infrastructure
- Uses same floor context management and risk calculation
- Leverages existing VOI calibration system
- Integrates with statistical validation frameworks
- Supports same domain/template/noise combinations

### Additional Metrics
- Scheduler isolation scores independent of environment
- Entropy convergence reliability across conditions
- Cross-domain scheduler consistency measures
- Noise regime robustness indicators

### Evaluation Pipeline Integration

```python
# Example integration in evaluation pipeline
from simulator.scheduler_microbenchmarks import create_scheduler_microbenchmark_suite

# Add to existing evaluation flow
def enhanced_lrm_evaluation(model_path, config):
    # Standard LRM V5 evaluation
    standard_results = run_standard_evaluation(model_path, config)
    
    # Add scheduler microbenchmarks
    scheduler_suite = create_scheduler_microbenchmark_suite()
    scheduler_results = scheduler_suite.run_comprehensive_evaluation(
        model_path=model_path,
        golden_dataset=load_golden_dataset(config)
    )
    
    # Combined reporting
    return {
        'standard_evaluation': standard_results,
        'scheduler_microbenchmarks': scheduler_results,
        'combined_metrics': combine_metrics(standard_results, scheduler_results)
    }
```

## Advanced Features

### Statistical Significance Testing
- Pearson/Spearman correlation tests for prediction accuracy
- Mann-Kendall trend tests for entropy convergence
- Wilcoxon signed-rank tests for paired comparisons
- Bootstrap confidence intervals for robustness

### Cross-Validation Analysis
- K-fold cross-validation across domains and templates
- Stratified sampling by problem characteristics
- Leave-one-domain-out validation for generalization
- Temporal validation for consistency over time

### Ablation Studies
- VOI head ablation to measure contribution
- Probe selection mechanism ablation
- Entropy tracking ablation for feature importance
- Component-wise performance attribution

### Causal Analysis (Experimental)
- Propensity score matching for scheduler decisions
- Instrumental variables for causal effect estimation
- Mediation analysis for understanding mechanisms
- Counterfactual evaluation of alternative decisions

## Output and Reporting

### Comprehensive Reports
The system generates detailed JSON reports with:

```json
{
  "summary": {
    "total_benchmarks": 24,
    "replay_acceptance_rate": 0.875,
    "entropy_convergence_rate": 0.917,
    "mean_voi_accuracy": 0.823,
    "overall_pass_rate": 0.792
  },
  "detailed_results": {
    "hanoi_numeric_mild": {
      "off_policy_replay": {...},
      "entropy_analysis": {...},
      "performance_metrics": {...}
    }
  },
  "cross_domain_analysis": {...},
  "statistical_significance": {...},
  "quality_gate_results": {...}
}
```

### Visualization Support
- Entropy trajectory plots showing convergence
- Correlation scatter plots for replay validation
- Performance heatmaps across domains/templates/noise
- Quality gate dashboard for quick assessment

## Best Practices

### Golden Dataset Quality
1. **Sufficient Samples**: ≥100 samples per domain/template/noise combination
2. **Balanced Outcomes**: Mix of beneficial and non-beneficial actions
3. **Realistic Scenarios**: Based on actual problem distributions
4. **Ground Truth Accuracy**: Use optimal solvers for precise truth values

### Evaluation Protocol
1. **Deterministic Seeds**: Ensure reproducible results
2. **Statistical Power**: Sufficient samples for significance testing  
3. **Multiple Domains**: Test generalization across problem types
4. **Noise Sensitivity**: Evaluate robustness to different noise levels

### Integration Guidelines
1. **Incremental Adoption**: Start with single domain/template combinations
2. **Baseline Comparison**: Establish baseline scheduler performance first
3. **Regular Monitoring**: Include in CI/CD for regression detection
4. **Quality Gates**: Enforce minimum standards for production deployment

## Troubleshooting

### Common Issues

**Low Replay Correlation**
- Check scheduler prediction calibration
- Verify ground truth outcome accuracy
- Examine action slate diversity and quality
- Consider model architecture limitations

**Poor Entropy Convergence**
- Analyze probe selection mechanism
- Check for conflicting objectives in scheduler
- Verify probe type distribution balance
- Review convergence threshold settings

**Cross-Domain Inconsistency**  
- Examine domain-specific biases in model
- Check feature representation differences
- Verify consistent evaluation protocols
- Consider domain adaptation techniques

### Debugging Tools

```python
# Enable detailed logging
import logging
logging.getLogger('simulator.scheduler_microbenchmarks').setLevel(logging.DEBUG)

# Save intermediate results
suite.benchmark_suite.save_detailed_logs = True

# Inspect replay log entries
for entry in replay_evaluator.replay_log:
    print(f"Predicted: {entry.predicted_delta_risk:.3f}, Actual: {entry.realized_delta_risk:.3f}")
```

## Performance Considerations

### Computational Requirements
- **CPU**: Multi-core recommended for parallel golden dataset generation
- **Memory**: ~2GB RAM for comprehensive evaluation (24 combinations)
- **Storage**: ~100MB for golden datasets, ~50MB for results
- **Time**: ~30 minutes for full evaluation with 100 samples per combination

### Optimization Tips
- Use parallel workers for dataset generation
- Cache golden datasets between evaluations
- Batch model inference for efficiency
- Use sampling for rapid prototyping (fewer samples)

## Future Enhancements

### Planned Features
- Real-time scheduler monitoring integration
- Automated hyperparameter tuning based on microbenchmarks
- Advanced causal analysis capabilities  
- Integration with A/B testing frameworks

### Research Directions
- Adaptive microbenchmarking based on model performance
- Online learning integration with replay-based evaluation
- Multi-agent scheduler evaluation frameworks
- Uncertainty quantification for scheduler predictions

## References

### Theoretical Foundation
- Off-policy evaluation methods for contextual bandits
- Entropy-based convergence analysis for decision processes
- Statistical methods for prediction validation
- Causal inference in observational settings

### Implementation References
- LRM V5 evaluation pipeline integration
- VOI calibration and reliability metrics
- Statistical significance testing frameworks
- Cross-validation methodologies

---

*This documentation covers the comprehensive scheduler microbenchmark system. For implementation details, see the source code in `simulator/scheduler_microbenchmarks.py` and related evaluation scripts.*