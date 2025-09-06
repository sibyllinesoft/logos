# CLAUDE.md - Logos Repository Context Guide

**Essential context for productive Claude sessions on the Constrained S-Expression Agent System**

---

## 🎯 What is Logos?

**Core Innovation**: A Bayesian POMDP system that implements budgeted epistemic reasoning through grammar-constrained S-expression decoding, Value of Information scheduling, and rigorous Blackwell dominance validation.

**Key Breakthrough**: Unlike traditional AI systems, Logos enforces mathematical guarantees on reasoning quality through runtime validators that prevent information loss and budget violations.

**Research Status**: Progressive variant system (V1→V7) with each variant adding complexity: point estimates → Bayesian uncertainty → VOI scheduling → oracle integration → curriculum learning → cost optimization → scale + non-myopic reasoning.

---

## 🏗️ Core Architecture Components

### 1. S-Expression IR (Intermediate Representation)
**Location**: `/spec/ir.lisp`  
**Purpose**: All reasoning occurs in typed S-expressions with mathematical guarantees

```lisp
;; Numeric types with uncertainty and witnesses
(real id μ σ2 :cred [l u] :wit abc123)  ; Normal-IG posterior
(int 42)                               ; Simple integer

;; Actions with multi-dimensional costs
(act (world move 0 1 :cost [10 0.001 0.0001]))        ; World action
(act (ask-oracle φ :cap 200ms :cost [50 0.0005 0.00005])) ; Epistemic action

;; Events and observations  
(event (observe real_x :lik N(5.2, 1.5) :wit def456))
```

**Critical**: All expressions must parse as valid S-expressions with correct typing. Grammar-constrained decoding enforces this at generation time.

### 2. Blackwell Dominance Validator
**Location**: `/simulator/validator.py`  
**Purpose**: Prevents information loss in epistemic updates  

```python
# Valid: variance reduction (information gain)
old: σ² = 2.0, new: σ² = 1.5  ✓

# Invalid: information loss (raises DominanceViolationError)  
old: σ² = 1.0, new: σ² = 1.5  ✗
```

**Critical**: Zero tolerance policy - any dominance violation causes immediate system halt.

### 3. Multi-Dimensional Budget System
**Location**: `/simulator/cost_ledger.py`  
**Purpose**: Tracks and enforces resource constraints

```python
cost = CostVector(
    dt=100.0,        # Time in milliseconds
    dflops=0.5,      # Computation in GFLOP  
    d_dollar=0.001,  # Economic cost in USD
    risk=0.0         # Safety penalty
)
```

**Critical**: Budget violations are exactly 0 - system blocks over-spend before decode.

### 4. Language Reasoning Model (LRM)
**Location**: `/lrm/`  
**Purpose**: Grammar-constrained neural planner with shape validation

**Key Features**:
- Shape invariant system prevents "flatten T" bugs (`[B,T,D]` enforced, `[B·T,D]` forbidden)
- Gradient isolation: E/D parameters frozen during LRM training
- Comprehensive NaN/Inf detection throughout pipeline

### 5. VOI (Value of Information) System  
**Location**: `/lrm/voi/`
**Purpose**: Learns to schedule epistemic actions using surrogate models

```python
voi_true = E_o[Risk*(B) - Risk*(B ⬆ o)]  # Ground truth from oracle
voi_hat = voi_net(belief_features, action)  # Learned surrogate  
```

---

## 📁 Repository Structure & Key Entry Points

```
logos/
├── spec/                    # CRITICAL: System specifications
│   ├── invariants.md       # Non-negotiable system rules  
│   ├── ir.lisp            # S-expression grammar definition
│   ├── types.md           # Type system specification
│   └── costs.md           # Cost model specification
│
├── simulator/              # Core runtime system
│   ├── validator.py       # Blackwell dominance validator
│   ├── cost_ledger.py     # Budget enforcement 
│   ├── toyworld.py        # Test environment (Towers of Hanoi)
│   └── oracles.py         # Ask-oracle implementation
│
├── lrm/                    # Language Reasoning Model
│   ├── shape_invariants.py # Runtime shape validation system
│   ├── ir/                # IR parsing and generation
│   ├── planner/           # Neural planning components  
│   ├── voi/               # Value of information system
│   └── memory/            # Hierarchical memory system
│
├── tests/                  # Comprehensive test suites
│   ├── contracts/         # Contract tests (system invariants)
│   ├── properties/        # Property-based tests
│   ├── metamorphic/       # Round-trip invariant tests
│   ├── mutation/          # Fault injection tests
│   └── differential/      # Oracle on/off parity tests
│
├── scripts/                # Execution and automation
│   ├── run_variant.sh     # Main execution script
│   ├── gatekeeper_v9.py   # Quality gate validation
│   └── train_lrm.py       # LRM training pipeline
│
├── infra/                  # Infrastructure configuration
│   └── gatekeeper.yaml    # Quality gate definitions
│
└── src/                    # Unified interfaces and demos
    ├── lrm_unified.py     # Unified LRM interface
    ├── arc/               # ARC challenge integration
    └── trace_guardrails.py # Trace validation system
```

**Entry Points for Common Tasks**:
- **Quick validation**: `python examples/test_unified_interfaces.py`
- **Run quality gates**: `python scripts/gatekeeper_v9.py --report artifacts/reports/v9_report.md`
- **Train LRM**: `python -m src.lrm_unified --mode train --version v5_fidelity`
- **Run variant**: `./scripts/run_variant.sh V1 --seed 1337 --episodes 100`

---

## 🔒 System Invariants (Non-Negotiable)

**Location**: `/spec/invariants.md`

1. **Planner Boundary**: LRM is sole planner; E/D are stateless translators
2. **IR-Only Cognition**: All reasoning in S-expressions; integers are only primitive
3. **Runtime Budget Enforcement**: Cost ledger blocks over-spend before decode
4. **Blackwell Dominance**: Every epistemic step must tighten posteriors (zero tolerance)
5. **Hermeticity**: Pinned seeds, container digests, deterministic execution
6. **Gradient Isolation**: Planner gradients stop at LRM boundary

**Enforcement**: Runtime validators, CI gates, contract tests, property-based tests

---

## 📊 Quality Gates System

**Location**: `/infra/gatekeeper.yaml`

**Mandatory Gates (All Variants)**:
- IR Validity: ≥99.9% valid S-expressions
- Budget Violations: Exactly 0 violations
- Dominance Violations: Exactly 0 violations  
- Mutation Score: ≥80% fault tolerance
- Metamorphic Coverage: ≥70% round-trip tests

**Variant-Specific Gates**:
- **V1**: 75% success rate, deterministic point estimates
- **V2**: Bayesian uncertainty, CI coverage [0.92,0.98], Brier ≤0.12
- **V3**: VOI scheduling, 30% epistemic efficiency gain, ECE ≤3%
- **V6**: Lambda stability (CoV <0.2), budget constraints respected
- **V7**: Pareto dominance, +10% absolute success over V6

**Critical**: All mandatory gates must pass for variant promotion. Zero tolerance on core violations.

---

## 🧪 Testing Framework & Patterns

**Comprehensive Test Strategy**:

1. **Contract Tests** (`/tests/contracts/`): Validate system invariants
2. **Property Tests** (`/tests/properties/`): Mathematical properties hold
3. **Metamorphic Tests** (`/tests/metamorphic/`): Round-trip invariants  
4. **Mutation Tests** (`/tests/mutation/`): Fault injection tolerance
5. **Differential Tests** (`/tests/differential/`): Oracle on/off parity

**Running Tests**:
```bash
# Core contract tests
python -m pytest tests/contracts/ -v

# Property-based tests  
python -m pytest tests/properties/ -v

# Full test suite with coverage
python -m pytest tests/ -v --cov=simulator --cov=spec
```

**Test Quality Requirements**:
- ≥80% mutation score (fault tolerance)
- ≥70% metamorphic coverage (round-trip validation)
- Zero flaky tests (deterministic execution required)

---

## 🎮 Development Patterns & Common Tasks

### Adding New Features
1. **Implement behind contracts**: All functionality has explicit contracts
2. **Add Blackwell validation**: Include dominance checks for epistemic features
3. **Update quality gates**: Add gates in `gatekeeper.yaml`
4. **Comprehensive testing**: Unit + integration + metamorphic tests

### Debugging Failures
```bash
# Check detailed logs
tail -f artifacts/runs/V1_*/logs/run.log

# Validate core components
python -c "from simulator.validator import BlackwellValidator; v = BlackwellValidator(); print('Validator OK')"

# Run minimal example
python simulator/toyworld.py
```

### Working with S-Expressions
- **Parser**: Use `lrm.ir` parsing utilities
- **Validation**: All expressions must pass grammar constraints
- **Witnesses**: Every belief update needs SHA256 witness hash
- **Cost tracking**: All actions require cost vector annotation

### Shape Validation (LRM Development)
```python
from lrm.shape_invariants import validate_lrm_forward

# Automatic validation decorator
@validate_lrm_forward  
def forward(self, state_ir, mask, lengths):
    # Shape validation happens automatically
    # Prevents critical [B*T,D] flattening bugs
    return outputs
```

---

## 🚨 Critical Failure Modes & Prevention

### 1. Dominance Violations
**Cause**: Epistemic actions that increase uncertainty  
**Prevention**: Blackwell validator runs on all belief updates
**Detection**: `DominanceViolationError` raised immediately

### 2. Budget Overruns
**Cause**: Actions exceeding available cost budget
**Prevention**: Cost ledger blocks actions before execution
**Detection**: Budget violation rate tracked in quality gates

### 3. Shape Invariant Violations (LRM)
**Cause**: Tensor shape corruption (`[B,T,D]` → `[B*T,D]`)
**Prevention**: Shape validation system with runtime checks
**Detection**: Automatic validation in training pipeline

### 4. IR Grammar Violations  
**Cause**: Invalid S-expression generation
**Prevention**: Grammar-constrained decoding
**Detection**: Parser failures caught at generation time

### 5. Non-Deterministic Execution
**Cause**: Unseeded randomness or floating-point variance
**Prevention**: Pinned seeds, hermetic containers
**Detection**: Differential testing across runs

---

## 🔧 Configuration & Environment

### Prerequisites
```bash
# Python 3.13+ with uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
cd logos/
uv venv && source .venv/bin/activate  
uv pip install -r requirements.txt
```

### Key Configuration Files
- **LRM Training**: `configs/lrm_v5_train.yaml`
- **Quality Gates**: `infra/gatekeeper.yaml`  
- **Variant Configs**: Generated in `artifacts/matrix_v5/`
- **Test Configs**: `tests/` directory structure

### Environment Variables
- `LOGOS_SEED`: Global random seed (default: 1337)
- `LOGOS_BUDGET`: Budget specification (e.g., `dt=2000,d$=0.01`)
- `LOGOS_STRICT`: Enable strict validation mode

---

## 📈 Performance Targets & Success Metrics

### Variant Success Criteria
- **V1 (Point Estimates)**: 75% success, 0 violations
- **V2 (Bayesian)**: Maintain V1-1% success + proper calibration  
- **V3 (VOI)**: 30% epistemic efficiency gain + ECE ≤3%
- **V6 (Cost Optimization)**: Lambda stability + budget respect
- **V7 (Scale + Non-Myopic)**: +10% absolute success, Pareto dominance

### Key Performance Indicators
- **Success Rate**: Episode completion percentage
- **Calibration Quality**: Brier score ≤0.12, CI coverage [0.92,0.98]  
- **Efficiency**: Epistemic action reduction through learned VOI
- **Stability**: Lambda coefficient of variation <0.2
- **Budget Compliance**: 95% of episodes respect cost constraints

---

## 💡 Architecture Patterns & Constraints

### Design Principles
1. **Functional Core, Imperative Shell**: Pure domain logic, I/O at boundaries
2. **Grammar-First**: S-expression grammar drives all reasoning
3. **Validator-Driven**: Runtime validation prevents mathematical violations
4. **Witness-Based**: All evidence has cryptographic lineage
5. **Multi-Dimensional Optimization**: Cost, success, calibration jointly optimized

### Architectural Constraints  
- **No flattened tensors**: `[B,T,D]` mandatory, `[B*T,D]` forbidden
- **E/D parameter freezing**: Gradients don't flow to encoder/decoder
- **Zero budget violations**: Hard constraint, no soft budgets
- **Deterministic execution**: Same seed → identical results
- **Fast validators**: O(1) dominance checking for real-time constraints

---

## 🔍 Research Context & State of Work

### Current Focus (September 2025)
- **Production System Integration**: Advanced staging and canary deployment systems
- **PS-Hard Infrastructure**: 24-hour continuous operation with contamination safeguards
- **Experimental Protocol Dashboard**: Real-time monitoring with statistical quality gates
- **Epsilon Scaling**: Controlled expansion of system parameters with automated staging

### Recent Major Developments
- **Production System Hardening**: Complete contamination remediation and policy enforcement
- **Automated Staging System**: Multi-stage deployment with statistical validation
- **Live Monitoring Tripwires**: Real-time system health detection with automated rollback
- **Comprehensive Telemetry**: Statistical dashboards with CUPED variance reduction
- **ARC Integration**: Challenge problem integration with full evaluation pipeline

### Active Production Systems
- **Stage-0 Canary**: Currently validating DNMR=1.0 anomaly and 3.8ms latency metrics
- **12-Hour Canary System**: Continuous validation across φ/ψ/D slices with evidence floors
- **Live Dashboard**: Port 8501 web interface and console monitoring active
- **PS-Hard Daemon**: 24-hour production integration with hard constraints

### Next Milestones
- **Stage-1 Expansion**: 5% canary deployment with enhanced statistical validation  
- **Production Scheduler**: Re-enable after 12-hour validation window
- **Full Production**: 50% deployment with comprehensive slice coverage

---

## 🗂️ Repository Organization Insights

### Root Directory Analysis (Current State)
The repository root contains **44 Python files** and **44 Markdown documents**, indicating significant sprawl that needs organization. Key patterns identified:

**File Categories in Root**:
- **Demo Scripts**: `demo_*.py` (13 files) - Various system demonstrations  
- **Test Files**: `test_*.py` (12 files) - Validation and testing scripts
- **Proof Systems**: `proof_*.py` (3 files) - Proof-of-concept implementations  
- **Validation Scripts**: `validate_*.py` (2 files) - System validation utilities
- **Production Scripts**: `*_production.py`, `*_integration.py` (6 files) - Production systems
- **Rehearsal/Monitor**: `*_rehearsal*.py`, `*_monitoring*.py` (4 files) - Operational tools

**Documentation Categories in Root**:
- **Implementation Summaries**: `*_IMPLEMENTATION_*.md` (8 files) - Feature completion reports
- **Validation Reports**: `*_VALIDATION_*.md` (3 files) - System validation documentation  
- **System Documentation**: `*_SUMMARY.md`, `*_COMPLETE.md` (12 files) - Status reports
- **Stakeholder Materials**: `PRESS_*`, `STAKEHOLDER_*`, `EXTERNAL_*` (4 files) - External documentation

**Critical Insights**:
1. **Heavy Demo Layer**: Many demos exist for different system variants and integration points
2. **Active Production Systems**: Multiple production integration scripts suggest live deployment
3. **Extensive Documentation**: High volume of completion/summary docs indicates mature development
4. **Mixed Concerns**: Root contains everything from quick tests to production deployment scripts

### Organizational Principles Discovered
- **Progressive Variants**: V1→V7 system evolution with corresponding demos/tests
- **Production Focus**: Significant investment in deployment, monitoring, and validation infrastructure
- **Evidence-Based**: Heavy emphasis on validation, testing, and statistical quality gates
- **Multi-Domain**: Integration with ARC challenges, PS-Hard systems, and various game environments

---

## 🚀 Quick Start for New Tasks

### Orientation Checklist
1. **Read system invariants**: `/spec/invariants.md` (non-negotiable rules)
2. **Understand IR grammar**: `/spec/ir.lisp` (reasoning language)
3. **Check quality gates**: `/infra/gatekeeper.yaml` (success criteria)
4. **Run validation**: `python examples/test_unified_interfaces.py`
5. **Review current variant**: Check progression V1→V7 in README

### Common Task Patterns
- **Adding validation**: Extend `/simulator/validator.py` with new checks
- **IR modifications**: Update `/spec/ir.lisp` and parsing logic
- **New test types**: Add to appropriate `/tests/` subdirectory
- **Performance optimization**: Use profiling and shape validation
- **Quality gates**: Update `/infra/gatekeeper.yaml` with new thresholds

### Critical Success Factors
1. **Respect invariants**: Zero tolerance on violations
2. **Maintain determinism**: Identical results from same seed
3. **Validate comprehensively**: Multiple test types for robustness  
4. **Document witnesses**: Cryptographic evidence lineage
5. **Monitor quality gates**: Continuous validation against thresholds

---

**Remember**: Logos is a research system with mathematical guarantees. All changes must preserve invariants and pass comprehensive quality gates. When in doubt, consult the specification files in `/spec/` and run the full validation suite.