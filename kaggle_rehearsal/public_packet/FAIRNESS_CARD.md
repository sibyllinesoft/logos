# FAIRNESS CARD - ARC Evaluation Methodology

**Version**: 1.0  
**Created**: 2025-09-03  
**System**: Logo-Semantic Reasoning Model (LRM) ARC Evaluation Framework  
**Purpose**: Comprehensive experimental methodology documentation for transparency, reproducibility, and regulatory compliance

---

## 🎯 **EXECUTIVE SUMMARY**

This fairness card documents the complete experimental methodology for evaluating the Logo-Semantic Reasoning Model (LRM) against frontier LLM baselines on Abstraction and Reasoning Corpus (ARC) tasks. The evaluation implements rigorous statistical controls, budget parity enforcement, and bias mitigation through AB/BA crossover design with CUPED variance reduction and block-permutation confidence intervals.

**Key Integrity Assurance**: **NO PROMPT LEAKING** - All experimental conditions maintain strict isolation between LRM and LLM evaluation contexts with zero cross-contamination of prompts, contexts, or intermediate reasoning states.

---

## 💰 **RESOURCE BUDGETS & ALLOCATIONS**

### Computational Budget
- **Total Evaluation Budget**: 72 task evaluations (24 tasks × 3 suites)
- **Per-Task Budget**: 
  - Mini-ARC: 30 seconds maximum (target: 3s median)
  - ARC-AGI-1: 60 seconds maximum  
  - Hold-out: 45 seconds maximum
- **Maximum Attempts**: **≤2 attempts per task** (strict enforcement)
- **Wall-clock Time Budget**: ~90 minutes total evaluation time

### Oracle Resource Costs
- **Ask-Oracle Base Cost**: 2ms + query complexity scaling
- **Oracle Timeout**: 200ms hard cap per query
- **Budget Violation Policy**: Zero tolerance - evaluation terminates immediately on budget exceed
- **Cost Tracking**: Multi-dimensional vectors (time: dt, monetary: d$, energy: dE)

### Memory & Computational Resources
- **Memory Budget**: P95 usage ≤ GC threshold with automatic monitoring
- **CPU Budget**: Tracked with automatic A2 shadow logging disable if exceeded
- **Search Budget**: Beam width progressive reduction on budget pressure

---

## 📊 **EXPERIMENTAL DESIGN: AB/BA CROSSOVER PROTOCOL**

### Block-Randomized Crossover Design
- **Design Type**: AB/BA crossover with block randomization
- **Block Structure**: Each task evaluated in both LRM→LLM and LLM→LRM orders
- **Randomization**: Cryptographically secure block-level randomization
- **Order Effect Mitigation**: Perfect crossover eliminates systematic ordering bias

### Task Suite Allocation
- **Mini-ARC Live**: 8 tasks × 2 orders = 16 evaluations
- **ARC-AGI-1 Historical**: 8 tasks × 2 orders = 16 evaluations  
- **Hold-out OOD**: 6 tasks × 2 orders = 12 evaluations
- **Coverage**: 3 modes (relational, size-OOD, decoy) × 2-3 tasks per mode per suite

### Experimental Controls
- **Decision-Invariance Gate**: Always ON - validates rank stability before commit
- **Budget Parity**: Identical resource allocation across both arms
- **Task Isolation**: Zero information leakage between evaluation contexts
- **Deterministic Seeds**: Fixed seeds (444, 555) for reproducible OOD generation

---

## 🤖 **MODEL CONFIGURATIONS & PROMPTS**

### LRM (Logo-Semantic Reasoning Model) Configuration
- **Architecture**: Bayesian POMDP with grammar-constrained decoding
- **Temperature**: 0.7 (fixed across all evaluations)
- **Search Parameters**: 
  - Beam width: Adaptive based on budget pressure
  - VOI threshold: Context-dependent optimization
  - Expansion cap: 2 in conservative mode
- **Stop Conditions**: 
  - Solution found with confidence ≥ threshold
  - Budget exhausted (time/cost/attempts)
  - Decision-Invariance Gate failure

### Frontier LLM Baseline Configuration  
- **Model**: Claude-3.5-Sonnet (consistent across all evaluations)
- **Temperature**: 0.7 (matched to LRM configuration)
- **Context Length**: Standardized prompt format
- **Stop Conditions**:
  - Max tokens reached
  - Explicit solution marker detected
  - Timeout (matched to LRM budget)

### Prompt Specifications
- **LRM Prompts**: S-expression based reasoning with formal grammar constraints
- **LLM Prompts**: Natural language task descriptions with standardized format
- **Prompt Isolation**: Zero sharing or cross-contamination between model types
- **Context Management**: Independent reasoning contexts with no information leakage

---

## 📈 **STATISTICAL METHODOLOGY: CUPED + PERMUTATION CI**

### CUPED (Controlled-experiment Using Pre-experiment Data) Analysis
- **Baseline Collection**: 30-minute A0-only covariate collection period
- **Covariate Selection**: Memory pressure, query patterns, time-to-first-action
- **Variance Reduction**: Target 20-40% variance reduction
- **Formula**: `Y_adj = Y - θ*(X - E[X])` where θ is fitted coefficient
- **Safety Guards**: Standardized features, extreme value detection, fallback to raw analysis

### Block-Permutation Confidence Intervals
- **Permutation Method**: Block-preserving permutations maintain AB/BA structure
- **Iterations**: 5,000 permutation samples for robust CI estimation
- **CI Method**: BCa (bias-corrected and accelerated) bootstrap intervals
- **Significance Level**: α = 0.05 (95% confidence intervals)
- **Block Structure Preservation**: Maintains experimental design validity

### Success Criteria Thresholds
- **Primary Endpoint**: CUPED uplift ≥ +5% with permutation LCB ≥ +5%
- **Safety Requirements**: 
  - Dominance = 0 (exactly zero unfair advantage)
  - Budget violations = 0 (zero tolerance)
  - ECE ≤ 0.03 (expected calibration error bound)
  - Brier score ≤ 0.12 (probabilistic accuracy)

---

## 🔒 **SAFETY & INTEGRITY CONTROLS**

### Decision-Invariance Gate (Always ON)
- **Function**: Validates solution rank stability under dual perspectives
- **Enforcement**: Hard gate - unstable rankings trigger expansion or fallback
- **Coverage**: Applied to all solution commits across both model types
- **Failure Handling**: Automatic expansion or recorded trace fallback

### Budget Violation Detection
- **Monitoring**: Real-time resource usage tracking
- **Thresholds**: Hard limits with zero tolerance policy
- **Violation Response**: Immediate evaluation termination with audit trail
- **Logging**: Complete resource utilization logs for post-hoc analysis

### Prompt Leakage Prevention
- **Isolation**: Complete separation of LRM and LLM evaluation contexts
- **Context Management**: Independent prompt formatting and response processing
- **Information Barriers**: Zero sharing of intermediate states or reasoning traces
- **Audit Trail**: Complete prompt and response logging with leak detection

---

## 📋 **EXPERIMENTAL EXECUTION LOGS**

### AB/BA Routing Protocol
```yaml
Experimental_Structure:
  Block_1: [TaskA_LRM→LLM, TaskB_LLM→LRM, TaskC_LRM→LLM, ...]
  Block_2: [TaskD_LLM→LRM, TaskE_LRM→LLM, TaskF_LLM→LRM, ...]
  Randomization: Cryptographic_secure_block_permutation
  Order_Balance: Perfect_crossover_design
```

### Resource Monitoring
```yaml
Budget_Tracking:
  Per_Task_Limits:
    Mini_ARC: {time: 30s, attempts: 2, oracle_cost: dynamic}
    ARC_AGI_1: {time: 60s, attempts: 2, oracle_cost: dynamic}
    Holdout: {time: 45s, attempts: 2, oracle_cost: dynamic}
  Violation_Policy: Zero_tolerance_immediate_termination
  Usage_Logging: Complete_audit_trail
```

### Decision-Invariance Gate Logs
```yaml
Gate_Enforcement:
  Application: All_solution_commits
  Stability_Check: Rank_correlation_under_dual_views
  Threshold: Correlation ≥ stability_minimum
  Failure_Response: [Expand_search, Fallback_to_recorded_trace]
```

---

## 🧪 **STATISTICAL ANALYSIS IMPLEMENTATION**

### CUPED Baseline Integration
- **Collection Period**: 30 minutes A0-only baseline for covariate fitting
- **Feature Engineering**: Standardized covariates with safety bounds
- **Coefficient Fitting**: OLS regression with outlier detection
- **Application**: `ΔU_CUPED = ΔU - θ*(X - μ_x)` for variance reduction

### Permutation Testing Methodology
- **Block Preservation**: Maintains AB/BA experimental structure
- **Sample Size**: N = 5,000 for robust null distribution
- **Test Statistic**: CUPED-adjusted mean difference
- **P-value Calculation**: Empirical tail probability estimation
- **Multiple Testing**: Bonferroni correction for multiple endpoints

### A/A Validation Testing
- **Control Test**: A/A split to validate statistical procedures
- **Expected Result**: No significant difference (Type I error check)
- **Detection Threshold**: p > 0.05 expected for A/A comparison
- **Validation**: Confirms statistical pipeline integrity

---

## 🎯 **ACCEPTANCE CRITERIA & SUCCESS METRICS**

### Primary Success Criteria
- **Performance**: LRM pass rate ≥ 80% vs frontier fail rate ≥ 50%
- **Statistical Significance**: CUPED uplift ≥ +5% with permutation LCB ≥ +5%
- **Safety Compliance**: Zero violations (dominance, budget, ECE bounds)
- **Temporal Performance**: Mini-ARC median ≤ 3s per attempt

### Quality Gates
- **Dominance**: Exactly 0 (no unfair computational advantages)
- **Budget**: Zero violations across all resource dimensions
- **Calibration**: ECE ≤ 0.03, Brier ≤ 0.12
- **Latency**: P95 ≤ 6s, P99 ≤ 10s per attempt

### Failure Mode Analysis
- **Taxonomy**: Greedy commit, size non-generalization, decoy lock-in, segmentation errors
- **Documentation**: Single annotated frame per failure mode for diagnosis
- **Mitigation**: Decision-Invariance Gate and budget pressure response

---

## 📊 **REPRODUCIBILITY ARTIFACTS**

### Computational Reproducibility
- **Seeds**: Fixed deterministic seeds for all random components
- **Configurations**: Complete YAML configuration preservation
- **Environment**: Docker containerization with pinned dependencies
- **Execution Logs**: Complete audit trail with timing and resource usage

### Statistical Reproducibility  
- **Random Seeds**: Fixed for permutation testing and bootstrap sampling
- **Software Versions**: Pinned statistical computing dependencies
- **Algorithm Implementation**: Complete CUPED and permutation CI source code
- **Data Preservation**: Raw evaluation results and processed statistics

### Experimental Verification
- **Manifest Generation**: SHA256 hashes for all experimental artifacts
- **Nightly Replay**: Automated re-execution with diff detection
- **Configuration Validation**: Schema validation for all experimental parameters
- **Trace Verification**: Round-trip hash validation for all recorded traces

---

## ✅ **COMPLIANCE & VALIDATION CHECKLIST**

### Methodological Compliance
- ✅ **AB/BA Crossover**: Block-randomized design implemented
- ✅ **Budget Parity**: Identical resource allocation enforced  
- ✅ **CUPED Variance Reduction**: Implemented with safety guards
- ✅ **Permutation CI**: Block-preserving method with 5K iterations
- ✅ **No Prompt Leaking**: Complete isolation verified

### Safety & Quality Assurance
- ✅ **Decision-Invariance Gate**: Always ON across all evaluations
- ✅ **Zero Tolerance Policy**: Budget and dominance violations = immediate termination
- ✅ **Calibration Bounds**: ECE and Brier score monitoring implemented
- ✅ **Resource Monitoring**: Real-time tracking with automatic controls

### Documentation & Transparency
- ✅ **Complete Methodology**: All experimental procedures documented
- ✅ **Statistical Methods**: CUPED and permutation CI fully specified
- ✅ **Resource Accounting**: Complete budget and usage documentation
- ✅ **Reproducibility**: Artifacts and verification procedures provided

---

## 📞 **CONTACT & GOVERNANCE**

**Experimental Design**: ARC Evaluation Framework v1.0  
**Statistical Methodology**: CUPED + Block-Permutation CI  
**Implementation**: Logo-Semantic Reasoning Model Team  
**Review Status**: Ready for academic review and regulatory compliance  
**Last Updated**: 2025-09-03  

---

*This fairness card provides complete transparency for the ARC evaluation methodology, ensuring reproducibility, statistical rigor, and regulatory compliance for the Logo-Semantic Reasoning Model experimental validation.*