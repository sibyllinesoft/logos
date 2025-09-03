# V9 Property Test Suite - Blackwell Guarded Sufficiency

**Safety-Critical Property Testing for V9 Enhancement Plan Step 9**

This directory contains comprehensive property tests that implement the safety guarantees required by TODO.md Step 9: "Property tests and CI suite with Blackwell guarded sufficiency."

## 🛡️ Safety Contracts

The V9 property test suite enforces four critical safety contracts:

1. **Blackwell Guarded Sufficiency**: For any `(collapse r)` used in a decision, prove existence of a deterministic garbling map from expanded to collapsed posterior; fail fast if proof cannot be established.

2. **Rank-Flip Sentry**: Synthetic cases where summary hides decision-critical bits must trigger forced expand; decision instability above threshold automatically triggers expansion.

3. **Solvability Invariants**: Mutated φ parameters must not break oracle consistency; fuzz across φ edges to ensure all generated instances remain solvable.

4. **Regression Prevention**: All historical incidents must be reproducible and detected by current systems; CI fails on any regression to prior failure patterns.

## 📋 Test Suites

### 1. Blackwell Guarded Sufficiency (`test_blackwell_guarded_sufficiency.py`)

**Purpose**: Formal verification that collapse operations preserve decision-critical information.

**Key Components**:
- `BlackwellSufficiencyChecker`: Verifies sufficiency before allowing collapse
- `GarblingMap`: Deterministic mapping with witness proofs
- Property tests for information preservation scoring
- Integration with memory pressure scenarios

**Safety Contract**: No collapse operation proceeds without formal sufficiency proof.

**Critical Properties Tested**:
- Garbling map determinism and witness verification
- Information preservation scoring (min 85% threshold)
- Decision distance computation (max 15% threshold) 
- High-pressure sufficiency requirements (95% threshold)
- Corruption detection through witness proofs

### 2. Rank-Flip Sentry (`test_rank_flip_sentry.py`)

**Purpose**: Detection and forced expansion when collapsed summaries change decision rankings.

**Key Components**:
- `RankFlipSentry`: Monitors for decision-critical rank changes
- `RankFlipEvent`: Records flip events with severity classification
- Forced expansion triggering based on instability scores
- Telemetry integration for V10 meta-policy learning

**Safety Contract**: Rank flips above instability threshold trigger forced expand.

**Critical Properties Tested**:
- Top action flip detection (always triggers ≥ moderate severity)
- Instability score computation using Kendall's tau distance
- Forced expansion triggering (threshold-based and critical scenarios)
- Integration with memory pressure and collapse policies

### 3. Solvability Invariant Fuzzing (`test_solvability_invariants.py`)

**Purpose**: Comprehensive fuzzing across φ parameter space to ensure oracle consistency.

**Key Components**:
- `SolvabilityInvariantFuzzer`: Systematic parameter mutation testing
- `ParameterMutator`: Generates boundary, random, and extreme mutations
- Oracle consistency verification across similar parameter sets
- Performance regression detection

**Safety Contract**: φ mutations must preserve oracle solvability.

**Critical Properties Tested**:
- Parameter boundary conditions (min/max values)
- Oracle consistency across small parameter changes
- Solution uniqueness preservation
- Performance regression prevention (solve times)
- All six games tested: Mastermind, EventLog, Crafting, Battleship, GridWorld, LogicGrid

### 4. Historical Incident Reproducers (`test_regression_reproducers.py`)

**Purpose**: Reproduction of historical failures to prevent regression.

**Key Components**:
- `IncidentReproducerLibrary`: Catalog of historical incidents
- `HistoricalIncident`: Structured incident data with reproduction steps
- Comprehensive CI-enabled regression suite
- Integration with all property test frameworks

**Safety Contract**: All historical failures must be detected by current systems.

**Critical Incidents Covered**:
- **L32_DOMINANCE_0086**: The 0.086 dominance violation that motivated V9 Step 9
- **RF_STEALTH_001**: Undetected rank flip that caused 3 hours of suboptimal decisions
- **SOLVE_BREAK_MM_L1**: Mastermind L=1 parameters producing unsolvable instances
- **GARBLE_CORRUPT_SHA**: Garbling map corruption during high-memory operations
- **MEM_PRESSURE_CASCADE**: Memory pressure death spiral with quality degradation
- **ORACLE_INCONSIST_CRAFT**: Crafting oracle inconsistencies across similar parameters

## 🚀 Quick Start

### Running All Tests
```bash
# Full test suite
python run_v9_property_tests.py

# Fast mode (reduced examples)
python run_v9_property_tests.py --fast

# CI mode (optimized for continuous integration)
python run_v9_property_tests.py --ci
```

### Running Specific Test Suites
```bash
# Blackwell sufficiency tests only
python run_v9_property_tests.py --suite blackwell

# Rank-flip sentry tests only
python run_v9_property_tests.py --suite rank_flip

# Solvability invariant fuzzing
python run_v9_property_tests.py --suite solvability

# Historical incident reproducers
python run_v9_property_tests.py --suite regression
```

### Manual pytest Execution
```bash
# Individual test files
pytest tests/properties/test_blackwell_guarded_sufficiency.py -v
pytest tests/properties/test_rank_flip_sentry.py -v
pytest tests/properties/test_solvability_invariants.py -v
pytest tests/properties/test_regression_reproducers.py -v

# With hypothesis configuration
pytest tests/properties/ --hypothesis-max-examples=50 -v
```

## 🔧 CI Integration

The property tests integrate with GitHub Actions through `.github/workflows/v9-property-tests.yml`:

### Execution Strategy
- **Parallel execution**: Each test suite runs in its own job
- **Fail-fast behavior**: Critical failures immediately fail CI
- **Performance monitoring**: Execution times tracked and thresholds enforced
- **Comprehensive reporting**: Detailed results with safety contract status

### Performance Requirements
- **Total execution time**: < 10 minutes for CI compatibility
- **Individual suite limits**: Blackwell (15min), Rank-flip (10min), Solvability (20min), Regression (8min)
- **Example limits**: Reduced examples in CI mode for performance

### Critical Failure Conditions
- **Blackwell sufficiency violations**: Any collapse without formal proof
- **Rank-flip detection failures**: Undetected decision-critical flips
- **Solvability breaks**: φ mutations that break oracle consistency
- **Historical regressions**: Any reproduction failure for known incidents

## 📊 Property Test Theory

### Blackwell Sufficiency Theory

The Blackwell sufficiency framework is based on information theory concepts for decision preservation:

**Garbling Maps**: A garbling map π: Expanded_Posterior → Collapsed_Posterior must be:
1. **Deterministic**: Same input always produces same output
2. **Information-preserving**: Maintains decision-relevant information  
3. **Verifiable**: Can prove sufficiency via cryptographic witness

**Preservation Scoring**: 
- Entropy preservation: H(collapsed) / H(expanded)
- Decision preservation: Top-K ranking correlation
- Combined score: 0.6 * entropy + 0.4 * decision

**Decision Distance**: Kendall's tau distance between original and collapsed rankings, normalized to [0,1].

### Rank-Flip Detection Theory

**Instability Score Computation**:
- **Kendall tau distance** (50% weight): Measures ranking correlation
- **Top-K changes** (30% weight): Preservation of top-3 actions
- **Variance change** (20% weight): Score distribution changes

**Severity Classification**:
- **CRITICAL**: Instability ≥ 0.8 + top action change, or instability ≥ 0.9
- **SEVERE**: Instability ≥ 0.6 OR (top change + many affected actions)
- **MODERATE**: Instability ≥ 0.4 OR top action change
- **MINOR**: Detectable instability below thresholds

### Solvability Invariant Theory

**Parameter Mutation Types**:
- **Boundary**: Test parameter limits and edge conditions
- **Random**: Statistical sampling within reasonable bounds
- **Extreme**: Stress testing with dramatic changes

**Consistency Verification**:
- **Small changes** (< 10% parameter change): Oracle should behave consistently
- **Large changes** (> 50% parameter change): Behavioral differences acceptable
- **Structural consistency**: Type, length, complexity should be similar

## 🔍 Debugging and Troubleshooting

### Common Issues

**Hypothesis Timeout Errors**:
```bash
# Reduce examples for debugging
pytest --hypothesis-max-examples=10 tests/properties/test_blackwell_guarded_sufficiency.py
```

**Memory Pressure in CI**:
```bash
# Enable garbage collection hints
PYTHONMAXHEAP=2GB pytest tests/properties/
```

**Flaky Tests**:
```bash
# Run with fixed seeds
pytest --hypothesis-seed=12345 tests/properties/
```

### Verbose Debugging
```bash
# Enable full hypothesis output
pytest --hypothesis-verbosity=verbose tests/properties/

# Show all test output
pytest -s -v tests/properties/

# Run specific failing test with full context
pytest tests/properties/test_regression_reproducers.py::TestRegressionReproducers::test_l32_dominance_violation_0086 -vvv
```

### Performance Analysis
```bash
# Profile test execution
pytest --durations=0 tests/properties/

# Memory usage tracking
python -m memory_profiler run_v9_property_tests.py --fast
```

## 📈 Metrics and Monitoring

### Safety Metrics Tracked
- **Sufficiency success rate**: % of collapse operations with valid proofs
- **Rank-flip detection rate**: % of critical flips detected
- **Solvability preservation rate**: % of φ mutations maintaining consistency
- **Regression prevention rate**: % of historical incidents correctly reproduced

### Performance Metrics Tracked
- **Test execution times**: Per-suite and total duration
- **Hypothesis example counts**: Number of property tests executed
- **Memory usage**: Peak memory consumption during testing
- **CI throughput**: Tests per minute in continuous integration

### Quality Metrics Tracked
- **Coverage**: Code paths exercised by property tests
- **Mutation testing**: Resilience to code changes
- **Flake rate**: Consistency of test results across runs

## 🔗 Integration Points

### Memory Budgeter Integration
- Tests integrate with `MemoryLagrangeBudgeter` for pressure scenarios
- Collapse decisions guided by sufficiency verification
- Expansion decisions informed by rank-flip detection

### Dominance Checker Integration
- `BlackwellDominanceChecker` used for variance estimation
- Dominance results inform sufficiency scoring
- Integration prevents the L32-type violations (0.086 threshold)

### Telemetry Integration
- Rank-flip events logged to unified telemetry system
- Forced expansion actions tracked for V10 meta-policy learning
- Performance metrics fed to monitoring dashboards

### Parametric Generator Integration  
- All six game types tested for solvability invariants
- Parameter mutations tested across complete φ space
- Oracle consistency verified for boundary conditions

## 🎯 Success Criteria

As specified in TODO.md Step 9, the property tests are complete when:

✅ **CI suite fails on any regression**: All historical incidents reproduce and trigger detection  
✅ **Reproducer fixtures added from prior incidents**: L32, RF_STEALTH_001, SOLVE_BREAK_MM_L1, GARBLE_CORRUPT_SHA, MEM_PRESSURE_CASCADE, ORACLE_INCONSIST_CRAFT  
✅ **Blackwell guarded sufficiency**: Formal verification before any collapse operation  
✅ **Rank-flip sentry**: Forced expansion when decision-critical information hidden  
✅ **Solvability invariants**: φ parameter mutations preserve oracle consistency  

The V9 property test suite provides comprehensive safety verification that prevents the types of failures that motivated V9 Step 9, while enabling confident operation under memory pressure through formally verified information preservation guarantees.