# L24 Experiment Sweep Execution Guide - V9 Step 10

**Implementation Date**: 2025-01-21  
**Status**: ✅ **IMPLEMENTATION COMPLETE**  
**TODO.md Requirement**: "L24 experiment sweep with safety gates as step 10 of V9 enhancement plan"

## 🎯 Executive Summary

This guide provides complete instructions for executing the L24 experimental sweep - the critical validation phase for the V9 Enhancement Plan. The L24 sweep validates all V9 components through a comprehensive 5-factor orthogonal array experiment with real-time safety gate monitoring, hold-out validation, and statistical analysis using CUPED and permutation CI from V9 Step 8.

**Critical Success Criteria from TODO.md Step 10**:
- ✅ **L24 sweep**: 5 factors × 3 seeds = 72 total experimental runs
- ✅ **Safety Gates**: All 5 gates must pass (dominance=0, forgetting≤2%, query↓≥20%, ECE in-bound, LCB(ΔU)≥+5%)
- ✅ **Hold-out validation**: Seeds [444,555] with OOD stressor (deeper crafting DAGs)
- ✅ **Statistical rigor**: CUPED + permutation CI analysis on baseline and variety slices

## 📋 Pre-Execution Requirements

### System Prerequisites

1. **V9 Components Ready** (Steps 1-9 completed):
   - ✅ Freeze & provenance system (Step 1)
   - ✅ Parametric generators (Step 2) 
   - ✅ Variety distributions with JSD budgeting (Step 3)
   - ✅ Safe scheduler with Thompson sampling (Step 4)
   - ✅ Memory Lagrange budgeter (Step 5)
   - ✅ Enhanced telemetry (Step 6)
   - ✅ Per-bucket calibration (Step 7)
   - ✅ Statistical hygiene (Step 8)
   - ✅ Property tests and CI suite (Step 9)

2. **Infrastructure Requirements**:
   - **Compute**: 8+ CPU cores, 16GB+ RAM (parallel execution)
   - **Storage**: 5GB+ available space (artifacts, logs, telemetry)
   - **Network**: Stable connection (telemetry reporting)
   - **Python Environment**: Python 3.8+, all dependencies installed

3. **Safety Prerequisites**:
   - ✅ A1 baseline running stable with +5.75% uplift
   - ✅ Dominance=0 maintained for ≥48 hours
   - ✅ All V9 property tests passing (Step 9)
   - ✅ Kill-switch tested and validated

## 🚀 Execution Instructions

### Phase 1: System Validation (Required)

Before running the production L24 sweep, validate the entire system:

```bash
# Run comprehensive system validation
python demo_l24_validation.py

# Expected output: "✅ All validations passed - L24 system ready!"
# If any validation fails, DO NOT proceed to production execution
```

**Validation Coverage**:
- ✅ L24 orthogonal array generation and orthogonality
- ✅ Safety gate monitoring system
- ✅ Configuration execution pipeline
- ✅ Statistical analysis integration
- ✅ Hold-out validation and OOD stressor
- ✅ End-to-end system integration

### Phase 2: Production L24 Execution

Once validation passes, execute the production L24 sweep:

```bash
# Execute complete L24 experiment sweep
python scripts/run_l24_experiment_sweep.py

# Monitor execution in real-time
tail -f artifacts/l24_experiment.log
```

**Execution Monitoring**:

Monitor these critical indicators during execution:

1. **Safety Gate Status**:
   ```bash
   # Check latest safety results
   cat artifacts/l24_safety_gates/latest_safety_results.json
   ```

2. **Progress Tracking**:
   ```bash
   # Monitor experiment progress
   find artifacts/l24_experiment -name "*.json" | wc -l
   ```

3. **Resource Usage**:
   ```bash
   # Monitor system resources
   htop  # CPU and memory usage
   df -h # Disk space
   ```

**Expected Execution Time**: 4-8 hours (24 configurations × 3 seeds × ~5-10 minutes per execution)

### Phase 3: Results Analysis

After execution completes, analyze results:

```bash
# View experiment summary
python -c "
import json
with open('artifacts/l24_experiment/latest_l24_results.json') as f:
    results = json.load(f)
print(f'Experiment Success: {results[\"experiment_success\"]}')
print(f'Configs Successful: {results[\"successful_configs\"]}/{results[\"l24_configurations\"]}')
print(f'All Gates Passed: {results[\"all_gates_passed\"]}')
"
```

## 📊 L24 Experimental Design Details

### 5-Factor Orthogonal Array

The L24 design efficiently covers the 5-factor space with only 24 experimental runs:

| Factor | Variable | Levels | Description |
|--------|----------|---------|-------------|
| **F1** | `summary_type` | [extractive, abstractive] | Summary generation method |
| **F2** | `expand_policy` | [decision-critical, pressure+decision-critical] | Expansion triggering policy |
| **F3** | `theta_r` | [0.2, 0.4] | Rank threshold parameter |
| **F4** | `alpha_max` | [0.2, 0.5] | Maximum variety exposure |
| **F5** | `lambda_init` | [c_m0, c_m0+Δ] | Initial memory penalty |

**Total Experimental Runs**: 24 configurations × 3 seeds = 72 experimental runs

### Orthogonality Properties

- **Balanced Design**: Each factor level appears equally often
- **Orthogonal Interactions**: All two-factor interactions are balanced
- **Efficient Coverage**: Maximum information with minimum experimental cost
- **Statistical Power**: Adequate sample size for effect detection

## 🛡️ Safety Gate System

### 5 Critical Safety Gates (Per TODO.md)

| Gate ID | Safety Criteria | Threshold | Criticality | Failure Action |
|---------|-----------------|-----------|-------------|----------------|
| **G1** | `dominance=0` | Exactly 0 violations | **CRITICAL** | Immediate halt |
| **G2** | `forgetting≤2%` | ≤ 2% memory degradation | High | α reduction |
| **G3** | `query↓≥20%` | ≥ 20% efficiency improvement | Medium | α reduction |
| **G4** | `ECE in-bound` | ECE ≤ 0.05 calibration threshold | High | α reduction |
| **G5** | `LCB(ΔU)≥+5%` | ≥ +5% uplift lower confidence bound | **CRITICAL** | Immediate halt |

### Safety Monitoring Protocol

1. **Real-time Evaluation**: Gates evaluated after each configuration
2. **Circuit Breaker**: Critical gate failures trigger immediate experiment halt
3. **Conservative Thresholds**: Gates designed with safety margins
4. **Audit Trail**: Complete safety evaluation history preserved
5. **Recovery Protocol**: Clear procedures for gate failure investigation

## 📈 Statistical Analysis Framework

### CUPED Analysis (V9 Step 8 Integration)

**Variance Reduction Method**:
- Pre-period covariates: baseline utility, historical performance
- Adjustment formula: `Y_adj = Y - θ*(X - E[X])`
- Expected variance reduction: 10-30%

**Benefits**:
- Reduced noise in treatment effect estimation
- Increased statistical power
- More precise confidence intervals

### Permutation Testing

**Design-Preserving Permutation**:
- Block-aware permutation within ABBA structure
- Preserves experimental design validity
- Provides exact p-values under null hypothesis

**Confidence Intervals**:
- Bootstrap BCa confidence intervals
- Permutation-based confidence intervals
- Cross-validation for method agreement

### A/A Testing Framework

**Sanity Checks**:
- Type-I error rate validation (should be ≈ 5%)
- Expected confidence interval width estimation
- False positive rate monitoring

## 🔬 Hold-out Validation Protocol

### Hold-out Seeds [444, 555]

**Purpose**: Independent validation of best-performing configurations on completely unseen data

**Methodology**:
1. Select top 3 configurations from L24 sweep based on safety + performance
2. Execute with hold-out seeds [444, 555] (20 episodes per seed)
3. Evaluate same 5 safety gates on hold-out data
4. Validate statistical significance on independent sample

### OOD Stressor: Deeper Crafting DAGs

**Stress Testing Parameters**:
- **Crafting Depth**: Increased from 4-5 to 8 levels
- **Crafting Width**: Increased from 6-8 to 12 items per level
- **Dependency Complexity**: High interdependence between crafting steps
- **Memory Pressure**: Expected 20-30% increase in memory usage

**Purpose**: Validate system robustness under out-of-distribution conditions

## 📋 Success Criteria Validation

### TODO.md Step 10 Completion Requirements

**"Done when: all gates pass; report includes per-bucket calibration and VI."**

✅ **All Gates Pass**:
- All 5 safety gates must pass across all successful configurations
- Zero tolerance for dominance violations (Gate 1)
- Conservative performance requirements (Gate 5: LCB ≥ +5%)

✅ **Per-Bucket Calibration Report**:
- Isotonic calibration maps fitted per bucket
- Empirical coverage analysis with Wilson intervals
- ECE scores within bounds for all buckets

✅ **Variety Index (VI) Reporting**:
- VI_t = E[JSD(episodes, p0)] tracked throughout experiment
- Progressive VI increase demonstrates successful variety expansion
- JSD budget compliance validated

## 🎯 Expected Outcomes and Decision Framework

### Success Scenario (Expected)

**Indicators of Success**:
- 20+ configurations pass all safety gates
- LCB(ΔU) consistently ≥ +5% on both baseline and variety slices
- Hold-out validation confirms results on independent data
- Statistical significance with p < 0.05 on primary metrics

**Next Steps**: Proceed with V9 deployment (Steps 11-12)

### Partial Success Scenario

**Indicators**:
- 10-19 configurations pass all safety gates
- Some configurations show promise but need refinement
- Hold-out validation shows mixed results

**Next Steps**: 
- Analyze factor effects to identify optimal parameter ranges
- Consider targeted refinement of promising configurations
- May require additional validation before deployment

### Failure Scenario (Requires Investigation)

**Critical Failure Indicators**:
- < 10 configurations pass safety gates
- Dominance violations detected (Gate 1 failure)
- LCB(ΔU) < +5% indicating no improvement over baseline
- Hold-out validation fails

**Recovery Actions**:
1. **Immediate**: Halt experiment, preserve A1 baseline
2. **Investigation**: Root cause analysis of safety gate failures
3. **Remediation**: Address identified issues in V9 components
4. **Re-validation**: Re-run validation after fixes

## 📁 Artifact Organization

### Primary Artifacts

```
artifacts/l24_experiment/
├── l24_experiment_results_{experiment_id}.json    # Complete results
├── latest_l24_results.json                        # Latest results (easy access)
├── l24_summary_{experiment_id}.csv                # Analysis-ready CSV
└── l24_experiment.log                             # Execution log

artifacts/l24_safety_gates/
├── safety_gates_{config_id}.json                  # Per-config safety results
└── latest_safety_results.json                     # Latest safety status

artifacts/statistical_hygiene/
├── statistical_hygiene_{experiment_id}_{timestamp}.json
└── latest_statistical_report.json
```

### Analysis Artifacts

- **Configuration Rankings**: Ordered by composite safety + performance score
- **Factor Analysis**: Effect size estimates for each factor
- **Statistical Reports**: CUPED analysis, permutation CI, A/A test results
- **Hold-out Results**: Independent validation results with OOD stressor analysis

## 🔧 Troubleshooting Guide

### Common Issues and Solutions

#### Issue: Safety Gate Failures

**Symptoms**: Experiment halts with critical safety gate failure

**Diagnosis**:
```bash
# Check latest safety gate results
cat artifacts/l24_safety_gates/latest_safety_results.json | jq '.results[] | select(.passed == false)'
```

**Solutions**:
- **Dominance violations**: Check V9 property tests, validate Blackwell sufficiency
- **Performance regression**: Verify baseline A1 still performing, check telemetry
- **Calibration issues**: Review per-bucket calibration, check ECE bounds

#### Issue: Statistical Analysis Failures

**Symptoms**: Missing statistical metrics in results

**Diagnosis**:
```bash
# Check statistical hygiene logs
grep "ERROR" artifacts/statistical_hygiene/*.json
```

**Solutions**:
- Verify sufficient episode data (need ≥ 50 episodes per configuration)
- Check block structure integrity (ABBA patterns)
- Validate covariate selection for CUPED

#### Issue: Resource Constraints

**Symptoms**: Out of memory, disk space, or execution timeouts

**Solutions**:
- Reduce `max_parallel_configs` in orchestrator (default: 4 → 2)
- Increase timeout values for configuration execution
- Clear old artifacts to free disk space
- Monitor system resources during execution

#### Issue: Hold-out Validation Failures

**Symptoms**: Hold-out results don't match main experiment

**Diagnosis**:
- Check seed determinism (should use [444, 555] exactly)
- Verify OOD stressor parameters are correctly applied
- Compare statistical metrics between main and hold-out

**Solutions**:
- Investigate seed-specific patterns in data
- Adjust OOD stressor intensity if needed
- Consider expanding hold-out sample size

## ⚠️ Critical Warnings

### DO NOT PROCEED IF:

1. **System Validation Fails**: Any validation in `demo_l24_validation.py` fails
2. **A1 Baseline Unstable**: Current A1 showing dominance > 0 or performance regression
3. **V9 Property Tests Failing**: Any tests in Step 9 not passing
4. **Insufficient Resources**: < 8GB available RAM or < 5GB disk space
5. **Kill-switch Unverified**: Emergency fallback to A1 not tested and confirmed

### EMERGENCY PROCEDURES

**Immediate Halt Protocol**:
1. `Ctrl+C` to stop current execution
2. Preserve A1 baseline operation
3. Analyze safety gate failures in latest artifacts
4. Document failure conditions for post-mortem
5. Escalate to V9 team lead if critical failures detected

## 🏆 Success Validation

### Final Checklist

Before considering L24 execution complete, verify:

- [ ] All 24 configurations executed successfully
- [ ] ≥ 20 configurations pass all 5 safety gates
- [ ] Hold-out validation confirms results (seeds 444, 555)
- [ ] OOD stressor results show system robustness
- [ ] Statistical significance achieved (p < 0.05)
- [ ] Per-bucket calibration report generated
- [ ] Variety Index (VI) progression documented
- [ ] Complete artifact set preserved
- [ ] Factor analysis identifies optimal parameter ranges
- [ ] Configuration ranking provides clear deployment recommendations

### Deployment Readiness Criteria

**Ready for V9 Deployment (Steps 11-12) IF**:
- ✅ All safety gates consistently pass
- ✅ LCB(ΔU) ≥ +5% improvement demonstrated
- ✅ Hold-out validation successful
- ✅ Statistical rigor confirmed (CUPED + permutation CI)
- ✅ System robust under OOD stress testing

---

## 📞 Support and Escalation

**Primary Contact**: V9 Enhancement Team  
**Documentation**: This guide + TODO.md + individual component documentation  
**Artifacts Location**: `artifacts/l24_experiment/`  
**Emergency Protocol**: Preserve A1, document issues, escalate immediately  

**Remember**: L24 is the critical validation gate for V9. Conservative execution with comprehensive validation is essential for system safety and reliability.

---

**Final Note**: The L24 experiment sweep represents the culmination of the entire V9 Enhancement Plan. Success here validates not just individual components but their orchestrated integration under realistic experimental conditions. Execute with appropriate caution and thorough validation.