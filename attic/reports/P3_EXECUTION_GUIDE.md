# P3 L32 Promotion Execution Guide

## Overview

This guide executes the P3 L32 promotion based on successful L16 validation results. The L16 phase achieved zero dominance violations and strong query reduction, meeting the prerequisite requirements for full L32 parameter space expansion.

## Prerequisites Met (L16 Validation)

✅ **dominance = 0.000** - P0 fix completely successful  
✅ **forgetting = 1.38%** - Within ≤2% bound  
✅ **query_reduction = 80.2%** - Far exceeds ≥20% target  
⚠️  **ECE = 4.03%** - Needs improvement to ≤3.5% via isotonic calibration  
⚠️  **ΔU = 3.46%** - Needs expansion to ≥5% via optimal parameters  

## P3 Enhancement Strategy

### Core Improvements
1. **P0 Safety**: Continue Blackwell guarded sufficiency (zero tolerance for violations)
2. **P1+ Calibration**: Deploy isotonic + Beta model refinement for ECE improvement
3. **Expanded Parameters**: Full L32 space (8 factors) with successful L16 patterns prioritized
4. **Statistical Rigor**: Bias-corrected accelerated bootstrap + FDR control

### Enhanced Parameter Space
- **collapse_threshold**: [0.2, 0.4] (proven L16 range)
- **granularity**: [node, chunk] (both showed promise)
- **summary_type**: [extractive_pointers, abstractive_intervals] (L16 validated)
- **indexing**: [none, time_key, entity_key] (full exploration)
- **expand_trigger**: [voi_threshold, pressure_and_voi, decision_critical, pressure+decision_critical] (enhanced)
- **gc_cadence**: [periodic, on_pressure] (stable approaches)
- **cred_model**: [fixed, calibrated, isotonic] (enhanced with isotonic for ECE improvement)
- **c_m**: [0.3, 0.45, 0.6] (optimized from L16 success patterns)

## Execution Options

### Quick Start (Recommended)
```bash
# Complete P3 promotion execution
python scripts/execute_P3_promotion.py

# Dry run to validate configuration first
python scripts/execute_P3_promotion.py --dry-run
```

### Manual Step-by-Step Execution

#### Step 1: Validate Configuration
```bash
python scripts/execute_P3_promotion.py --dry-run --config configs/v9_L32_P3_promotion.yaml
```

#### Step 2: Generate L32 Matrix
```bash
python scripts/v9_make_matrix.py --config configs/v9_L32_P3_promotion.yaml --output-dir artifacts/v9_L32_P3/matrix
```

#### Step 3: Execute Experiments
```bash
python scripts/v9_run_L32_P3.py --config configs/v9_L32_P3_promotion.yaml
```

#### Step 4: Gatekeeper Validation
```bash
python scripts/gatekeeper_P3.py --results artifacts/metrics/v9_L32_P3/v9_L32_P3_promotion_summary.json --output artifacts/v9_L32_P3/gatekeeper_report.json --verbose
```

## Success Criteria

### Critical Gates (Must Pass ALL)
- **dominance_violations = 0** (zero tolerance)
- **utility_uplift ≥ +5%** with 99% confidence
- **query_reduction ≥ 20%** (maintained from L16)
- **forgetting ≤ 2%** (maintained from L16) 
- **rollback_rate ≤ 0.5%** (stability)

### Quality Gates
- **ECE ≤ 3.5%** (improved from L16's 4.03%)
- **P(ΔU>0) ≥ 0.99** via BCa bootstrap
- **Statistical significance** validated

## Expected Outcomes

### If Successful (Target)
```
🎯 P3 L32 PROMOTION APPROVED FOR 24H CANARY TESTING

Key Metrics:
✅ dominance_violations = 0 (maintained from L16)
✅ utility_uplift ≥ +5% (expanded from L16's 3.46%)
✅ query_reduction ≥ 20% (maintained from L16's 80.2%)
✅ ECE ≤ 3.5% (improved from L16's 4.03% via isotonic calibration)
✅ P(ΔU>0) ≥ 0.99 with BCa confidence
✅ Statistical significance achieved

Next Steps:
→ Deploy to 24h canary testing (A0/A1/A2 criteria)
→ Monitor production metrics
→ Prepare full rollout
```

### If Enhancement Needed
```
⚠️ P3 L32 OPTIMIZATION NEEDED

Common Issues & Solutions:
• ΔU < 5%: Optimize expand triggers, reduce c_m further
• ECE > 3.5%: Enhance isotonic calibration, try Beta refinement  
• Statistical significance: Increase bootstrap samples, check effect size
• Safety violations: Immediate abort - review P0 implementation

Next Steps:
→ Analyze gatekeeper report for specific failed gates
→ Targeted parameter optimization
→ Re-run focused L16 validation if needed
```

## Monitoring During Execution

The orchestrator provides real-time progress updates:

```
Phase 1: ✅ Prerequisites validated (L16 baseline confirmed)
Phase 2: ✅ L32 matrix generated (32 cells, 8 factors)
Phase 3: 🔄 Executing experiments (estimated 30-45 minutes)
         - Early success detected in Cell 07: ΔU = 5.2%
         - Calibration improvement: ECE = 3.1%
Phase 4: 🔄 Gatekeeper validation in progress
Phase 5: 🎯 Final promotion decision
```

## Artifacts Generated

All results are saved to `artifacts/metrics/v9_L32_P3/`:

- `v9_L32_P3_promotion_summary.json` - Main execution results
- `gatekeeper_validation_report.json` - Statistical validation
- `P3_promotion_comprehensive_report.json` - Full execution log
- `individual_cells/` - Per-cell detailed results
- `matrix/` - Generated experimental matrix files

## Troubleshooting

### Common Issues

#### Configuration Validation Fails
```bash
# Check configuration syntax
python -c "import yaml; yaml.safe_load(open('configs/v9_L32_P3_promotion.yaml'))"

# Validate prerequisites
python scripts/execute_P3_promotion.py --dry-run
```

#### Matrix Generation Fails
```bash
# Debug matrix generation
python scripts/v9_make_matrix.py --config configs/v9_L32_P3_promotion.yaml --validate-only

# Check factor definitions and orthogonal array
```

#### Experiment Execution Fails
```bash
# Check execution logs
tail -f artifacts/metrics/v9_L32_P3/*.log

# Monitor individual cell results
ls -la artifacts/metrics/v9_L32_P3/individual_cells/
```

#### Safety Violations Detected
```bash
# Immediate abort - check dominance violations
grep -i "dominance" artifacts/metrics/v9_L32_P3/*.log

# Review P0 implementation and Blackwell compliance
```

### Recovery Strategies

#### Performance Below Target
- Analyze parameter interaction effects
- Focus on L16 successful combinations
- Optimize expand triggers and cost multipliers

#### Calibration Improvement Insufficient  
- Verify isotonic calibration implementation
- Try Beta model refinement parameters
- Check per-index calibration coverage

#### Statistical Significance Issues
- Increase bootstrap samples
- Check effect size and variance
- Validate BCa bootstrap implementation

## Integration with Existing Workflow

This P3 execution integrates with the existing TODO.md workflow:

```
TODO.md Status: P2 L16 ✅ COMPLETED → P3 L32 🔄 IN PROGRESS → P4 Canary ⏳ PENDING
```

The gatekeeper validates against exact TODO.md P3 requirements:
- Only promote if: dominance=0, forgetting≤2%, ECE within bound, query reduction≥20%, ΔU≥+5% @99% BCa

## Performance Expectations

- **Total Execution Time**: 45-75 minutes
- **Matrix Generation**: 2-5 minutes  
- **Experiment Execution**: 30-45 minutes (32 cells × 5 seeds each)
- **Gatekeeper Validation**: 5-10 minutes
- **Reporting**: 2-3 minutes

The execution automatically parallelizes cell evaluation and includes early success detection to potentially reduce total time.

---

## Ready to Execute

The P3 L32 promotion is ready for execution based on successful L16 validation. The enhanced parameter space, isotonic calibration improvements, and statistical rigor provide a strong foundation for achieving the ≥5% utility uplift target while maintaining the zero dominance violations achieved in L16.

Execute when ready:
```bash
python scripts/execute_P3_promotion.py
```