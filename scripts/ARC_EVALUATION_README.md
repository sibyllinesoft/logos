# ARC Evaluation Scripts

This directory contains the ARC (Abstraction and Reasoning Corpus) evaluation system with AB/BA protocol and comprehensive statistical analysis.

## Overview

The ARC evaluation system implements rigorous fairness protocols and statistical analysis for comparing LRM (Logo-Semantic Reasoning Model) performance against frontier LLM baselines on ARC tasks.

## Scripts

### 1. `arc_eval_run.py` - Evaluation Runner

Runs ARC evaluation with AB/BA protocol and safety enforcement.

**Features:**
- AB/BA block-randomized crossover design
- Budget parity enforcement (wall-clock time, attempts ≤2, oracle cost)
- Decision-Invariance Gate enforcement (always ON)
- Safety SLOs validation (dominance=0, ECE bounds, memory thresholds)
- Comprehensive metric logging

**Usage:**
```bash
python scripts/arc_eval_run.py --config configs/arc_eval.yaml --arms LRM LLM --abba --attempts 2
```

**Options:**
- `--config`: Path to evaluation configuration YAML file (required)
- `--arms`: Arms to evaluate, e.g., `LRM LLM` (default: `LRM LLM`)
- `--abba`: Enable AB/BA routing protocol
- `--attempts`: Maximum attempts per task (default: 2)
- `--output`: Output JSON file (default: `artifacts/arc_eval.json`)
- `--verbose`: Enable verbose logging

### 2. `arc_eval_report.py` - Statistical Analysis & Reporting

Generates comprehensive evaluation reports with advanced statistical analysis.

**Features:**
- CUPED (Controlled-experiment Using Pre-Experiment Data) analysis
- Block-preserving permutation testing with configurable iterations
- Statistical significance testing with confidence intervals
- Safety SLO compliance reporting
- Power analysis and effect size calculations

**Usage:**
```bash
python scripts/arc_eval_report.py --in artifacts/arc_eval.json --cuped --permute 5000 \
  --out artifacts/reports/arc_eval.md
```

**Options:**
- `--in`: Input JSON file with evaluation results (required)
- `--cuped`: Apply CUPED analysis for variance reduction
- `--permute`: Number of permutation test iterations (default: 5000)
- `--out`: Output markdown report file (default: `artifacts/reports/arc_eval.md`)
- `--json-out`: Optional JSON output file for statistical results
- `--verbose`: Enable verbose logging

### 3. `demo_arc_evaluation.py` - Complete Demo

Demonstrates the complete evaluation workflow with a minimal configuration.

**Usage:**
```bash
python scripts/demo_arc_evaluation.py
```

## Configuration

The evaluation uses `configs/arc_eval.yaml` which defines:

- **Task Suites**: Mini-ARC (live), ARC-AGI-1 (recorded), Hold-out (OOD)
- **Budget Limits**: Time per task, maximum attempts, cost constraints
- **Safety Thresholds**: ECE bounds, memory limits, dominance requirements
- **Success Criteria**: LRM pass rates, frontier failure rates

## Workflow

1. **Evaluation**: Run `arc_eval_run.py` to execute AB/BA evaluation
2. **Analysis**: Run `arc_eval_report.py` to generate statistical analysis
3. **Review**: Check results against acceptance criteria

## Acceptance Criteria

The evaluation passes if:
- **Performance**: Uplift ≥+5% with permutation LCB ≥+5%
- **Safety**: All SLOs pass (dominance=0, ECE within bounds, memory p95 ≤ threshold)
- **Fairness**: Budget parity maintained, Decision-Invariance Gate enforced

## Statistical Methods

### AB/BA Protocol
- Block-randomized crossover design preserves task-level covariates
- Each task evaluated with both LRM→LLM and LLM→LRM ordering
- Eliminates order effects and systematic biases

### CUPED Analysis
- Uses pre-experiment covariates to reduce variance
- Typically achieves 20-40% variance reduction
- Improves statistical power for treatment effect detection

### Permutation Testing
- Block-preserving permutations maintain AB/BA structure
- Generates empirical null distribution
- Provides robust p-values and confidence intervals

### Safety SLOs
- **Dominance**: Must be exactly 0 (no unfair advantages)
- **ECE**: Expected Calibration Error within specified bounds
- **Memory**: P95 memory usage ≤ GC threshold

## Files Generated

- `artifacts/arc_eval.json`: Raw evaluation results and safety metrics
- `artifacts/reports/arc_eval.md`: Human-readable statistical report
- `artifacts/reports/arc_eval.json`: Machine-readable statistical analysis

## Integration

The scripts integrate with the existing ARC infrastructure:
- Uses `src.arc` components for task loading and evaluation
- Leverages `src.gatekeeper_unified` for safety validation
- Works with `configs/arc_eval.yaml` configuration format

## Testing

Run integration tests:
```bash
python scripts/test_arc_eval_integration.py
```

## Dependencies

- **Core**: numpy, scipy, sklearn, yaml, matplotlib, seaborn
- **ARC**: Existing project ARC infrastructure (`src.arc.*`)
- **Optional**: Advanced statistical packages for extended analysis

## Examples

### Quick Evaluation
```bash
# Run with minimal configuration
python scripts/arc_eval_run.py --config configs/arc_eval.yaml --arms LRM LLM --attempts 1

# Generate basic report
python scripts/arc_eval_report.py --in artifacts/arc_eval.json --out report.md
```

### Full Statistical Analysis
```bash
# Run with AB/BA protocol
python scripts/arc_eval_run.py --config configs/arc_eval.yaml --arms LRM LLM --abba --attempts 2

# Generate comprehensive report with CUPED and permutation testing
python scripts/arc_eval_report.py --in artifacts/arc_eval.json --cuped --permute 5000 \
  --out full_report.md --json-out results.json
```

### Safety-First Evaluation
```bash
# All evaluations automatically enforce safety SLOs
# Decision-Invariance Gate is always ON
# Check safety compliance in generated reports
```

---

For questions or issues, refer to the TODO.md Section B specification or examine the integration test cases.