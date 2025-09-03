# Logos - Constrained S-Expression Agent System

A Bayesian POMDP system implementing budgeted epistemic reasoning through grammar-constrained decoding, Value of Information scheduling, and multi-game cognitive experiments.

## Architecture Overview

This research system implements a novel approach to AI agent reasoning:

- **Language Reasoning Model (LRM)**: Grammar-constrained S-expression decoding with V9 implementation
- **Unified Telemetry**: Comprehensive metrics collection and dashboard system  
- **Parametric Games**: Battleship, Crafting, GridWorld, LogicGrid, Mastermind generators
- **Safety Framework**: Blackwell dominance validation and statistical hygiene
- **Memory System**: Lagrangian budget optimization with hierarchical memory
- **Canary System**: 2-arm statistical testing with CUPED variance reduction

## Quick Start

### Prerequisites

```bash
# Python 3.13+ with uv (recommended) or pip
curl -LsSf https://astral.sh/uv/install.sh | sh
cd logos/
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### Basic Usage

```bash
# Test unified interfaces (quick validation)
python examples/test_unified_interfaces.py

# Run unified gatekeeper (quality gates)
python scripts/gatekeeper_v9.py --report artifacts/reports/v9_report.md

# Train LRM with unified interface (requires dependencies)
python -m src.lrm_unified --mode train --version v5_fidelity --config configs/lrm_v5_train.yaml

# Run parametric game demos (requires full ML stack)
python examples/demo_v9_telemetry_system.py
python examples/demo_canary_2arm_system.py

# Execute property tests
python scripts/run_v9_property_tests.py
```

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements-test.txt

# Run tests
python -m pytest tests/ -v

# Run V1 variant
./scripts/run_variant.sh V1 --seed 1337 --budget dt=2000,d$=0.01 --episodes 100
```

## System Variants

The system is implemented as a progressive series of variants:

| Variant | Description | Promotion Criteria |
|---------|-------------|-------------------|
| **V1** | 300M point-estimate | ≥75% success; IR valid ≥99.9%; 0 budget/dominance violations |
| **V2** | +Bayesian cells (no VOI) | CI coverage [0.92,0.98]; Brier ≤0.12; success ≥ V1−1% |
| **V3** | +Myopic VOI (surrogate) | Epistemics −30% vs V2; success ≥ V2−1%; ECE ≤3% |
| **V4** | +Oracle (200ms cap) | −40% critical errors; parity success; budget respected |
| **V5** | +Unlock curriculum | Unlock ≥90%; query decline stage→stage; parity success |
| **V6** | +Cost vectors (λ learned) | Cost ≤ B; success ≥ V5−2%; λ stability gate passes |
| **V7** | Scale to 1B + stretch research | +10% abs success over V6; Pareto-dominant; non-myopic pilot |

## Repository Structure

```
├── spec/                    # IR specifications, type definitions, invariants
│   ├── invariants.md       # System non-negotiables
│   ├── ir.lisp            # S-expression grammar
│   ├── types.md           # Type system specification
│   ├── costs.md           # Cost model specification
│   └── algos.md           # Core algorithms
├── simulator/              # Toyworld environment and validators
│   ├── validator.py       # Fast Blackwell validator
│   ├── cost_ledger.py     # Budget enforcement
│   ├── oracles.py         # Ask-oracle implementation
│   └── toyworld.py        # Towers-of-Hanoi + arithmetic lab
├── data/                   # Generators and training splits
│   └── splits/            # train/valid/test data
├── tests/                  # Comprehensive test suites
│   ├── contracts/         # Contract tests (invariants)
│   ├── properties/        # Property-based tests
│   ├── metamorphic/       # Round-trip invariants
│   ├── mutation/          # Fault injection tests
│   ├── fuzz/              # Fuzzing tests
│   └── differential/      # Oracle on/off parity
├── scripts/               # Execution and automation
│   ├── run_variant.sh     # Main execution script
│   └── ...               # Data generation, analysis scripts
├── artifacts/             # Generated metrics, plots, reports
│   ├── metrics/          # JSONL metrics
│   ├── plots/            # Performance visualizations
│   ├── reports/          # Summary reports
│   └── witnesses/        # Evidence lineage
└── infra/                 # Docker, CI configuration
    ├── gatekeeper.yaml   # Quality gates
    └── Dockerfile        # Container definitions
```

## Core Concepts

### IR (Intermediate Representation)

All reasoning occurs in typed S-expressions:

```lisp
;; Numeric types with uncertainty
(real x 5.0 2.0 :cred [1.0 9.0] :wit abc123)
(int 42)

;; Actions with cost vectors  
(act (world move 0 1 :cost [10 0.001 0.0001]))
(act (ask-oracle φ :cap 200ms :cost [50 0.0005 0.00005]))

;; Events and observations
(event (observe real_x :lik N(5.2, 1.5) :wit def456))
```

### Budget Enforcement

Multi-dimensional cost tracking:

```python
cost = CostVector(
    dt=100.0,        # Time in milliseconds
    dflops=0.5,      # Computation in GFLOP
    d_dollar=0.001,  # Economic cost in USD
    risk=0.0         # Safety penalty
)
```

### Blackwell Dominance

Epistemic actions must strictly improve posteriors:

```python
# Valid: variance reduction
old: σ² = 2.0, new: σ² = 1.5  ✓
  
# Invalid: information loss  
old: σ² = 1.0, new: σ² = 1.5  ✗ (raises DominanceViolationError)
```

## Quality Gates

All variants must pass comprehensive CI gates:

- **IR Validity**: ≥99.9% valid S-expressions
- **Budget Violations**: Exactly 0 violations
- **Dominance Violations**: Exactly 0 violations  
- **Test Quality**: ≥80% mutation score, ≥70% metamorphic coverage
- **Calibration**: Brier score ≤0.12, CI coverage [0.92,0.98]

See `infra/gatekeeper.yaml` for complete gate definitions.

## Development Workflow

### Running Tests

```bash
# Core contract tests
python -m pytest tests/contracts/ -v

# Property-based tests
python -m pytest tests/properties/ -v

# Full test suite
python -m pytest tests/ -v --cov=simulator --cov=spec
```

### Adding New Features

1. **Implement behind contracts**: All new functionality must have explicit contracts
2. **Add validation**: Include Blackwell dominance checks for epistemic features
3. **Update gates**: Add quality gates in `gatekeeper.yaml`
4. **Test thoroughly**: Include unit, integration, and metamorphic tests

### Debugging Failures

```bash
# Check detailed logs
tail -f artifacts/runs/V1_*/logs/run.log

# Validate specific components
python -c "from simulator.validator import BlackwellValidator; v = BlackwellValidator(); print('Validator OK')"

# Run minimal example
python simulator/toyworld.py
```

## Research Features

### VOI (Value of Information)

The system learns to schedule epistemic actions using a surrogate model trained on perfect-VOI labels:

```python
voi_true = E_o[Risk*(B) - Risk*(B ⬆ o)]  # Ground truth from oracle planner
voi_hat = voi_net(belief_features, action)  # Learned surrogate
```

### Lagrangian Optimization

Cost-constrained training using adaptive λ:

```python
L(θ, λ) = E[Risk] + λ(E[Cost] - B)
λ_{k+1} = max(0, λ_k + α(E_batch[Cost] - B))
```

### Grammar-Constrained Decoding

S-expression grammar enforced at generation time:

- Parser state tracks valid tokens
- Invalid continuations masked with -∞ logits
- Guarantees syntactically valid IR

## Performance Targets

- **V1**: 75% success rate on deterministic puzzles
- **V2**: Maintain success with proper uncertainty quantification  
- **V3**: 30% reduction in epistemic actions through learned VOI
- **V6**: Stable λ (CoV < 0.2) with budget constraints respected
- **V7**: 10% absolute improvement over V6 with Pareto dominance

## Citation

```bibtex
@misc{constrained-sexp-agent-2024,
  title={Constrained S-Expression Agent: Budgeted Bayesian POMDP with Grammar-Constrained Reasoning},
  author={Research Team},
  year={2024},
  note={Implementation of budgeted epistemic reasoning with typed S-expressions}
}
```

## License

This research implementation is provided under the MIT License. See LICENSE file for details.

---

**Status**: Implementation of V2-mini vertical slice (7 days target)  
**Contact**: Research team for questions and contributions