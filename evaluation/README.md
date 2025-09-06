# ARC Evaluation Framework

A comprehensive evaluation system for testing ARC (Abstraction and Reasoning Corpus) model performance with rigorous statistical validation and fairness constraints.

## Overview

This framework implements the complete evaluation methodology specified in `FAIRNESS_CARD.md`, including:

- **Curated Evaluation Set**: 6-8 diverse puzzles across relational, size-OOD, and decoy reasoning modes
- **CUPED Statistical Analysis**: Variance reduction with permutation confidence intervals  
- **Performance Metrics**: Accuracy, attempts, cost, ECE, dominance tracking
- **Statistical Validation**: Dominance=0 enforcement and quality gates
- **OOD Generalization Testing**: Size shifts, distractors, compositional variants
- **Comprehensive Reporting**: Executive summaries and technical documentation

## Success Criteria

The framework enforces strict success criteria:

- ✅ **CUPED Uplift ≥ +5%** with permutation LCB ≥ +5%
- ✅ **Dominance = 0** (exactly zero unfair computational advantage)  
- ✅ **ECE ≤ 0.03** (expected calibration error bound)
- ✅ **Brier Score ≤ 0.12** (probabilistic accuracy)
- ✅ **Zero Budget Violations** (strict resource enforcement)

## Quick Start

### Run Full Evaluation Pipeline

```bash
# Complete evaluation from traces
python evaluation/run_evaluation.py --full-pipeline --traces traces/showcase/ --output evaluation/

# With baseline data for CUPED analysis
python evaluation/run_evaluation.py --full-pipeline --traces traces/showcase/ --baseline baseline.json --output evaluation/
```

### Individual Components

```bash
# Generate curated puzzle set (2 per mode + 2 backups = 8 puzzles)
python evaluation/curated_set.py --generate --validate --output evaluation/curated/

# Collect performance metrics
python evaluation/metrics_collector.py --collect traces/ --output evaluation/metrics.json

# CUPED statistical analysis
python evaluation/cuped_analysis.py --baseline baseline.json --experiment metrics.json --output cuped_analysis.json

# Statistical validation with dominance checking
python evaluation/statistical_validation.py --validate-results evaluation/ --strict-dominance

# OOD generalization testing
python evaluation/ood_testing.py --generate-ood evaluation/curated/ --size-shift 1.5 --distractor-rate 0.3

# Comprehensive reporting
python evaluation/comprehensive_reporter.py --compile-report evaluation/ --output reports/ --format html
```

## Framework Architecture

### Core Components

1. **curated_set.py** - Generates diverse evaluation puzzles with reproducible seeds
2. **metrics_collector.py** - Extracts performance metrics from trace files
3. **cuped_analysis.py** - Implements CUPED + block-permutation statistical analysis
4. **statistical_validation.py** - Validates dominance=0 and quality constraints
5. **ood_testing.py** - Tests out-of-distribution generalization capabilities
6. **comprehensive_reporter.py** - Generates multi-format evaluation reports
7. **run_evaluation.py** - Master orchestration script

### Data Flow

```
Traces → Metrics Collection → Statistical Analysis → Validation → Reporting
   ↓            ↓                     ↓               ↓           ↓
Curated Set → Performance → CUPED + Permutation → Quality → Executive
              Tracking      Confidence Intervals    Gates    Summary
```

## Curated Evaluation Set

The framework generates a carefully balanced set of 8 puzzles:

### Relational Mode (2 + 1 backup)
- **Symmetry Transformation**: Tests reflective pattern understanding
- **Logical Conjunction**: Tests AND operations between pattern layers
- **Spatial Relationship**: Tests relative positioning logic (backup)

### Size-OOD Mode (2 + 1 backup)  
- **Pattern Scaling**: Tests generalization to larger grid sizes
- **Fractal Repetition**: Tests recursive pattern application
- **Multi-scale Composition**: Tests cross-scale pattern integration (backup)

### Decoy Mode (2 + 1 backup)
- **Color Distractor**: Tests resistance to irrelevant color information
- **Spurious Correlation**: Tests avoidance of coincidental patterns
- **Red Herring Structure**: Tests focus on subtle vs prominent features (backup)

Each puzzle includes:
- Reproducible generation seeds (1001-1003, 2001-2003, 3001-3003)
- SHA-256 verification hashes
- Complexity ratings (1-5 scale)
- Expected difficulty assessments
- **Dominance score = 0.0** (verified)

## Statistical Methodology

### CUPED Analysis
- **Variance Reduction**: Target 20-40% reduction using pre-experiment covariates
- **Covariate Collection**: 30-minute A0-only baseline period
- **Safety Guards**: Outlier detection, standardized features, fallback procedures

### Block-Permutation CI
- **Iterations**: 5,000 permutation samples for robust confidence intervals
- **Structure Preservation**: Maintains AB/BA crossover design validity
- **BCa Bootstrap**: Bias-corrected accelerated interval estimation

### Success Thresholds
- **Primary Endpoint**: CUPED uplift ≥ +5% with permutation LCB ≥ +5%
- **Secondary Endpoints**: ECE ≤ 0.03, Brier ≤ 0.12, dominance = 0

## Performance Metrics

### Core Metrics
- **Accuracy**: Task success rate (0.0-1.0)
- **Attempts**: Solution attempts per task
- **Cost**: Multi-dimensional (time, monetary, energy)
- **ECE**: Expected calibration error for confidence assessment
- **Dominance**: Computational fairness score (must be 0.0)

### Latency Tracking
- **Response Time**: P50, P95, P99 percentiles
- **Temporal Distribution**: Full latency characterization

### Calibration Analysis
- **Brier Score**: Probabilistic accuracy measurement
- **Reliability Curves**: Confidence vs accuracy alignment

## OOD Generalization Testing

### Test Modalities
- **Size Shift**: Scale factors 1.5x, 2.0x beyond training distribution
- **Distractor Injection**: Irrelevant pattern elements (10%, 30% rates)
- **Compositional**: Multi-step transformations testing systematic combination

### Fixed Seeds
- **Primary OOD**: Seeds 444, 555 (from FAIRNESS_CARD.md)
- **Secondary**: Derived seeds (1444, 1555, 2444, 2555)

### Analysis
- **Generalization Gap**: ID performance - OOD performance
- **Statistical Tests**: Two-sample comparisons with effect sizes
- **Significance**: Permutation tests with multiple testing correction

## Quality Gates & Validation

### Critical Constraints
1. **Dominance = 0**: Zero unfair computational advantage (tolerance: 1e-9)
2. **Budget Compliance**: Zero violations across all resource dimensions
3. **Calibration Bounds**: ECE ≤ 0.03, Brier ≤ 0.12
4. **Statistical Power**: Minimum 80% for meaningful effect detection

### Validation Pipeline
- **A/A Testing**: 100 trials to validate statistical procedures
- **Multiple Testing**: Bonferroni correction for family-wise error control
- **Effect Size**: Cohen's d for practical significance assessment

## Reporting & Compliance

### Multi-Format Output
- **HTML Executive Summary**: Stakeholder-friendly with visual status indicators
- **JSON Machine-Readable**: Complete results for automation and APIs
- **LaTeX Technical Report**: Academic publication format with methodology
- **Interactive Plots**: Detailed visualizations for analysis

### Regulatory Compliance
- **Methodological Transparency**: Complete procedure documentation
- **Reproducibility**: Fixed seeds, versioned configurations, audit trails
- **Statistical Rigor**: Peer-reviewable methodology with confidence intervals
- **Fairness Validation**: Zero-tolerance dominance constraint enforcement

## File Structure

```
evaluation/
├── README.md                     # This documentation
├── run_evaluation.py             # Master orchestration script
├── curated_set.py                # Curated puzzle generation
├── metrics_collector.py          # Performance metrics extraction
├── cuped_analysis.py             # CUPED statistical analysis
├── statistical_validation.py     # Quality gates and validation
├── ood_testing.py               # OOD generalization testing
├── comprehensive_reporter.py     # Multi-format reporting
├── templates/                    # Report templates
├── curated/                      # Generated curated puzzles
├── reports/                      # Generated evaluation reports
└── validation_plots/             # Statistical validation plots
```

## Example Usage

### Complete Evaluation Workflow

```bash
# 1. Run full pipeline
python evaluation/run_evaluation.py --full-pipeline --traces traces/showcase/

# 2. Check results
cat evaluation/pipeline_log.json

# 3. View executive summary  
open evaluation/reports/executive_summary.html

# 4. Examine statistical details
cat evaluation/reports/comprehensive_report.json | jq '.executive_summary'
```

### Success Validation

```bash
# Check if all criteria met
python -c "
import json
with open('evaluation/reports/comprehensive_report.json') as f:
    report = json.load(f)
success = report['executive_summary']['overall_success']
print(f'Overall Success: {\"PASSED\" if success else \"FAILED\"}')
"
```

## Dependencies

- **Python 3.8+**
- **NumPy**: Array operations and statistics  
- **SciPy**: Statistical functions and tests
- **Pandas**: Data manipulation and analysis
- **Matplotlib/Seaborn**: Visualization and plotting
- **Jinja2**: HTML template rendering
- **scikit-learn**: Machine learning utilities

Install with:
```bash
pip install numpy scipy pandas matplotlib seaborn jinja2 scikit-learn
```

## Integration with FAIRNESS_CARD.md

This framework implements the complete evaluation protocol specified in `FAIRNESS_CARD.md`:

- ✅ **AB/BA Crossover Design**: Block-randomized with perfect balance
- ✅ **Budget Parity**: Identical resource allocation enforcement
- ✅ **CUPED Variance Reduction**: 30-minute covariate collection + adjustment
- ✅ **Block-Permutation CI**: 5K iterations preserving experimental structure
- ✅ **No Prompt Leaking**: Complete model evaluation isolation
- ✅ **Dominance=0 Policy**: Zero-tolerance computational fairness
- ✅ **Reproducibility**: Fixed seeds, containerization, audit trails

## Contributing

When extending the framework:

1. **Maintain dominance=0**: All new components must preserve fairness
2. **Document methodology**: Update statistical procedures in comments
3. **Preserve reproducibility**: Use fixed seeds and versioned configurations  
4. **Test thoroughly**: Validate against existing success criteria
5. **Update reports**: Ensure new metrics appear in comprehensive output

## Academic Citation

If using this framework for research:

```bibtex
@software{arc_evaluation_framework,
  title={ARC Evaluation Framework: CUPED Statistical Analysis with Fairness Constraints},
  author={Logo-Semantic Reasoning Model Team},
  year={2025},
  version={1.0},
  url={https://github.com/example/arc-evaluation}
}
```

## License

This evaluation framework is designed for research and academic use. See project root for specific licensing terms.