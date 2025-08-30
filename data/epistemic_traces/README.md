# Epistemic Traces Dataset

## Purpose

This dataset contains epistemic counterfactual traces with ground-truth Value of Information (VOI) for training the LRM V3 model. These traces capture epistemic actions (`clarify`, `repair`, `ask-oracle`) and their effectiveness in reducing epistemic uncertainty for Toyworld reasoning tasks.

## Consumer

The primary consumer of this dataset is the LRM V3 training pipeline, which uses these traces to train a VOI surrogate model that predicts the value of epistemic actions before executing them.

## Schema Definition

Each JSONL file contains one epistemic proposal per line with the following schema:

```json
{
  "episode_id": "uuid-string",
  "domain": "hanoi|blocks|arith",
  "complexity": 1,
  "seed": 2025,
  "state_ir": "(state ...)",                       // Lisp S-expr
  "goal_ir": "(goal ...)",
  "budget": { "dt_ms": 2000, "dollars": 0.01 },    // remaining at this decision
  "epistemic_action": "(clarify …)|(repair …)|(ask-oracle …)",
  "posterior_before": {
    "type": "real|categorical|iso",
    "summary": { "mu": 0.0, "sigma2": 1.0, "cred": [ -1.96, 1.96 ] },  // real example
    "entropy": 1.234
  },
  "posterior_after": {
    "type": "real|categorical|iso", 
    "summary": { "mu": 0.1, "sigma2": 0.5, "cred": [ -1.4, 1.6 ] },
    "entropy": 0.987
  },
  "risk_baseline": 0.42,                           // risk if you take best world act now
  "risk_after_observe": 0.31,                      // risk after observing and then acting optimally
  "cost": { "dt_ms": 2.1, "dollars": 0.001 },
  "voi_true": 0.052,                               // (risk_baseline - risk_after_observe)/cost.dt_ms
  "dominance_pass": true,
  "metadata": {
    "generator": "voi_oracle_v1",
    "wit": "sha256-of-observation",
    "proposal_reason": "topk_uncertainty|constraint_violation|goal_sensitivity",
    "sim_sha": "mock_simulator_v1",
    "ir_version": "v1.0",
    "time_cap_ms": 10
  }
}
```

### Key Fields

- **voi_true**: Ground-truth Value of Information, normalized by time cost (ΔRisk/ms)
- **dominance_pass**: Boolean indicating whether the epistemic action satisfies Blackwell dominance (entropy reduction)
- **posterior_before/after**: Belief states before and after the epistemic observation
- **cost**: Resource consumption in milliseconds and estimated dollars
- **epistemic_action**: The specific epistemic action being evaluated

## Provenance

### Generation Configuration
- **Config file**: `configs/epi_gen.yaml`
- **Generator**: `scripts/generate_epistemics.py`
- **Seed**: 2025 (deterministic generation)
- **Simulator**: Mock Toyworld simulator v1.0
- **IR version**: v1.0

### Generation Parameters
- **Total episodes**: 600 decision points
- **Domains**: arith, hanoi, blocks
- **Episodes per domain**: ~200
- **Proposal heuristics**: 
  - topk_uncertainty: Rank by epistemic uncertainty
  - goal_sensitivity: Rank by impact on goal achievement
  - constraint_violation: Target constraint conflicts

### Quality Controls
- **Blackwell dominance**: All records enforce entropy reduction
- **Cost model**: Realistic latency estimates per epistemic type
- **VOI bounds**: All VOI values are non-negative and finite

## Data Size Targets

- **Minimum total records**: ≥1500 valid records across all domains
- **Minimum per domain**: ≥400 records (arith, hanoi, blocks)
- **Recommended**: ≥500 records per domain for robust training

### Current Statistics
*(Generated 2025-08-30)*

- **arith_epis.jsonl**: 533 records
- **hanoi_epis.jsonl**: 533 records  
- **blocks_epis.jsonl**: 533 records
- **Total**: 1599 records

## File Descriptions

### arith_epis.jsonl
Epistemic traces for arithmetic reasoning tasks. These typically involve uncertainty about variable values, equation solving, and symbolic manipulation.

**Common epistemic actions**:
- `(clarify (variable x) (precision 0.1))`: Reduce uncertainty about variable values
- `(repair (constraint 0) (method symbolic-search))`: Fix constraint violations
- `(ask-oracle (query arith-uncertainty-N))`: Query oracle about arithmetic relationships

### hanoi_epis.jsonl  
Epistemic traces for Tower of Hanoi planning tasks. These involve uncertainty about disk positions, move legality, and optimal sequences.

**Common epistemic actions**:
- `(clarify (state-component hanoi-var-N))`: Clarify disk positions or tower states
- `(repair (constraint N) (method symbolic-search))`: Fix move legality violations
- `(ask-oracle (query hanoi-uncertainty-N))`: Query oracle about move sequences

### blocks_epis.jsonl
Epistemic traces for blocks world planning tasks. These involve uncertainty about block positions, stability, and goal configurations.

**Common epistemic actions**:
- `(clarify (state-component blocks-var-N))`: Clarify block positions or relationships
- `(repair (constraint N) (method symbolic-search))`: Fix stacking violations
- `(ask-oracle (query blocks-uncertainty-N))`: Query oracle about block arrangements

## Known Limitations

1. **Myopic VOI only**: Only single-step epistemic planning, no multi-step epistemic sequences
2. **Mock simulator**: Uses simplified mock dynamics, not full Toyworld simulator
3. **Limited action types**: Only three epistemic action types (clarify, repair, ask-oracle)
4. **Categorical posteriors**: Simplified representation of categorical beliefs
5. **Cost model**: Approximate latency estimates, not measured from real oracle

## Usage Notes

### For Training
1. Load JSONL files using standard JSON line processing
2. Extract features: `(state_ir, epistemic_action)` → `voi_true`  
3. Filter records with `dominance_pass == true`
4. Normalize VOI values if needed for training stability

### For Evaluation
1. Use `voi_true` as ground truth for VOI model validation
2. Check `dominance_pass` for epistemic action validity
3. Monitor cost distribution for realistic budgeting

### Data Quality Checks
Run the validation pipeline before training:

```bash
# Validate records
python scripts/validate_epistemic_data.py \
  --inputs data/epistemic_traces/*.jsonl \
  --out logs/epistemic_filter.log \
  --fail_on_error

# Check data quality gates  
python scripts/epi_data_gates.py \
  --inputs data/epistemic_traces/*.jsonl

# Verify schema compatibility
python scripts/check_schema_compat.py \
  --epistemic data/epistemic_traces/*.jsonl \
  --expect-fields episode_id,domain,state_ir,goal_ir,epistemic_action,posterior_before,posterior_after,voi_true,cost,dominance_pass,metadata
```

## Integration with V3 Pipeline

This dataset is designed to slot directly into the LRM V3 training pipeline:

1. **Training config**: `configs/lrm_v3_train.yaml` references `data/epistemic_traces/*.jsonl`
2. **Data loading**: Training script automatically loads and validates epistemic traces
3. **Loss function**: VOI head trained with L1 loss on `voi_true` targets
4. **Evaluation**: VOI model predictions compared against `voi_true` during validation

The schema and field names are fully compatible with the V3 training requirements, requiring no preprocessing or transformation.