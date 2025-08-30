# LRM CI/CD Pipeline Documentation

This document describes the comprehensive CI/CD pipeline for the LRM (Language Reasoning Model) system, implementing all quality gates and validation requirements specified in the TODO.md.

## Overview

The CI pipeline ensures that the LRM retraining system meets all acceptance criteria before code changes are merged. It implements a multi-stage validation approach with both standard and enhanced quality gates.

## Pipeline Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Data Pipeline  │    │Training Pipeline│    │ Eval Pipeline   │
│   Validation    │───▶│   Validation    │───▶│   Validation    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Progress Watch- │    │ 1-Ply Lookahead│    │ Enhanced Gate-  │
│ dog Validation  │    │   Validation    │    │keeper Validation│
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Core Quality Gates (TODO.md Requirements)

### 1. Standard Acceptance Gates
- **Success rate ≥ 0.74** overall
- **Monotone steps ratio ≥ 0.95** (fraction of steps with positive delta_risk)
- **Teacher match ≥ 0.90** on evaluation seeds that have teacher traces
- **Budget violations = 0**
- **Dominance violations = 0**

### 2. Extended CI Failure Conditions
The CI **MUST FAIL** on:
- `is_done` false-negatives for golden goals
- Non-decreasing Risk for K consecutive steps (K=4 by default)
- Zero successful episodes on smoke seeds

## Pipeline Components

### 1. Data Validation Pipeline
**Purpose**: Ensure data quality and format correctness

**Components**:
- `scripts/validate_teacher_data.py` - Validates JSONL format and required fields
- `scripts/make_splits.py` - Creates train/validation/test splits
- Format validation for teacher trace data

**Validation Rules**:
```yaml
required_fields: [episode_id, domain, state_ir, action, risk_before, risk_after]
delta_risk_validation: risk_before - risk_after ± 1e-6
terminal_state_validation: is_terminal=true → risk_after=0.0
```

### 2. Training Pipeline Validation
**Purpose**: Verify training scripts and model boundary enforcement

**Components**:
- `scripts/train_lrm.py` - Main training script validation
- `scripts/check_grad_boundaries.py` - Ensures encoder/decoder frozen
- Training configuration validation

**Key Checks**:
- Gradient boundaries respected (E/D frozen, LRM trainable)
- Training configuration completeness
- Model checkpointing functionality

### 3. Evaluation Pipeline Validation
**Purpose**: Verify evaluation system and quality measurement

**Components**:
- `scripts/eval_lrm.py` - Main evaluation script
- `scripts/gatekeeper.py` - Standard quality gates
- `scripts/enhanced_gatekeeper.py` - Extended validation
- Report format validation

**Key Metrics**:
- Per-step metrics: risk monotonicity, action matching
- Per-episode metrics: success rates, termination reasons
- Aggregate metrics: overall success, domain breakdown

### 4. Progress Watchdog Validation
**Purpose**: Ensure episodes terminate properly and progress is monitored

**Components**:
- Terminal condition function validation (`is_done_*`)
- Risk computation function validation
- Episode termination reason analysis

**Validation Logic**:
```python
# Check for non-decreasing risk over K consecutive steps
consecutive_non_decreasing = 0
for step in episode_steps:
    if not step['monotone'] or step['delta_risk'] <= 0:
        consecutive_non_decreasing += 1
        if consecutive_non_decreasing >= K:
            # FAIL CI - risk not improving
            return False
```

### 5. 1-Ply Lookahead Validation
**Purpose**: Ensure lookahead is properly configured and functional

**Requirements**:
- `lookahead.enabled = true`
- `lookahead.depth = 1`
- `lookahead.branch_cap >= 8`
- `lookahead.time_cap_ms >= 5`

**Validation**:
- Configuration completeness
- Performance metrics within bounds
- Branch simulation counts > 0

### 6. Golden Goals Validation
**Purpose**: Prevent `is_done` false negatives on known terminal states

**Test Cases**:
```python
golden_states = {
    'hanoi': ['(state (hanoi (disks (1 2 3)) (pegs (() () (1 2 3))) (target 2)))'],
    'blocks': ['(state (blocks (on-table (a)) (on (b a)) (clear (b)) (goal (on (b a)))))'],  
    'arith': ['(state (arith (value 42) (target 42) (ops ())))']
}
```

### 7. Smoke Tests
**Purpose**: Verify core functionality with minimal dataset

**Components**:
- `scripts/run_smoke_tests.py` - Minimal dataset testing
- Fast end-to-end validation
- Zero success detection

## Configuration Files

### Gatekeeper Configuration (`ci/gatekeeper.yaml`)
```yaml
gates:
  success_threshold: {value: 0.74, operator: ">="}
  monotone_steps_ratio: {value: 0.95, operator: ">="}
  budget_violation: {value: 0.0, operator: "=="}
  dominance_violation: {value: 0.0, operator: "=="}

extended_validation:
  max_consecutive_non_decreasing: 4
  min_smoke_success_rate: 0.01
  progress_timeout_threshold: 0.10
```

### GitHub Actions Workflow (`.github/workflows/ci.yml`)
The workflow defines parallel and sequential job execution:

```yaml
jobs:
  data-validation → training-pipeline → evaluation-pipeline → gatekeeper-validation
       ↓                    ↓                     ↓                      ↓
  progress-watchdog → lookahead-validation → smoke-tests → golden-goals
                                    ↓
                            integration-test
```

## Enhanced Validation Scripts

### `scripts/enhanced_gatekeeper.py`
Comprehensive validation including:
- Standard gate validation
- Risk monotonicity analysis  
- Episode success pattern analysis
- Golden goals false-negative detection
- Progress watchdog functionality validation
- 1-ply lookahead configuration validation

### `scripts/validate_pipeline_health.py`
System health validation:
- Data pipeline component availability
- Training pipeline script functionality
- Evaluation pipeline completeness
- Progress monitoring system status
- Lookahead implementation validation

### `scripts/run_smoke_tests.py`
Fast smoke testing:
- Minimal dataset generation
- Quick training validation
- Basic evaluation functionality
- Zero success detection

## Failure Modes and Troubleshooting

### Common CI Failures

| Failure Type | Symptom | Solution |
|-------------|---------|----------|
| Data validation failure | JSONL format errors | Fix teacher data format, check required fields |
| Training boundary violation | Encoder/decoder modified | Ensure `freeze_interfaces: true` in config |
| Risk monotonicity failure | K consecutive non-decreasing steps | Review risk computation, check progress logic |
| Zero smoke success | No successful episodes | Check basic functionality, review terminal conditions |
| False negatives | `is_done` incorrect on golden states | Fix terminal condition functions |
| Lookahead disabled | Lookahead config missing/wrong | Enable and configure 1-ply lookahead properly |

### Debug Commands

```bash
# Run individual pipeline components
python scripts/validate_pipeline_health.py --mode data
python scripts/validate_pipeline_health.py --mode training  
python scripts/validate_pipeline_health.py --mode evaluation

# Run smoke tests locally
python scripts/run_smoke_tests.py --seeds 5 --max-steps 10 --verbose

# Run enhanced validation
python scripts/enhanced_gatekeeper.py \
  --report artifacts/reports/lrm_v2_eval.json \
  --ci-config ci/gatekeeper.yaml \
  --steps-file artifacts/metrics/lrm_eval_steps.jsonl \
  --episodes-file artifacts/metrics/lrm_eval_episodes.jsonl \
  --verbose
```

## Monitoring and Metrics

### Success Indicators
- ✅ All pipeline components functional
- ✅ Standard acceptance gates passed
- ✅ Extended validation passed
- ✅ Smoke tests successful
- ✅ Golden goals validated
- ✅ Risk monotonicity maintained

### Performance Metrics
- Pipeline execution time: < 30 minutes
- Smoke test execution: < 5 minutes
- False positive rate: < 5%
- Coverage: All TODO.md requirements

## Integration Points

### Trigger Events
- Push to main/develop branches
- Pull requests to main
- Manual workflow dispatch

### Artifact Management
- Training checkpoints preserved
- Evaluation reports archived
- Metrics data retained
- Log files uploaded

### Notification
- Slack/email on CI failure
- GitHub status checks
- PR comments with results

## Future Enhancements

### Planned Improvements
- Performance regression detection
- Automatic rollback on quality degradation
- Enhanced smoke test coverage
- Distributed evaluation for larger datasets
- Real-time monitoring dashboard

### Extensibility
The pipeline is designed to be extended with:
- Additional domain validators
- Custom quality gates  
- Domain-specific smoke tests
- Performance benchmarking
- Security scanning integration

## Maintenance

### Regular Tasks
- Review and update quality gate thresholds
- Validate new test cases for golden goals
- Monitor CI performance and optimize
- Update documentation as requirements change

### Version Control
- All configuration files in version control
- Pipeline changes require PR review
- Rollback capability for pipeline changes
- Change log maintenance

This comprehensive CI system ensures that the LRM retraining pipeline meets all TODO.md requirements and maintains high quality standards throughout development.