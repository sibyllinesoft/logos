# Cost Model Specification

## Cost Vector Components

All operations in the system are tracked using a multi-dimensional cost vector:

### `dt` - Time Cost
- **Unit**: milliseconds 
- **Reference**: 1× reference GPU (baseline hardware)
- **Measurement**: Wall-clock time for operation completion
- **Examples**: 
  - Simple arithmetic: 1ms
  - LRM inference: 50-200ms  
  - Oracle query: 10-200ms (capped)

### `dflops` - Computational Cost
- **Unit**: giga-FLOPs (10^9 floating-point operations)
- **Measurement**: Counted operations for neural network forward/backward passes
- **Examples**:
  - 300M parameter forward pass: ~0.6 GFLOP
  - 7B parameter LoRA update: ~14 GFLOP
  - Gradient computation: 2× forward pass cost

### `d$` - Economic Cost  
- **Unit**: US dollars
- **Reference**: Cloud on-demand pricing (AWS/GCP baseline)
- **Components**:
  - GPU time: $0.0001-0.001 per second depending on instance
  - Storage: $0.000001 per MB-hour
  - Network: $0.00001 per MB transfer
- **Examples**:
  - Simple inference: $0.0001
  - Training iteration: $0.001-0.01

### `risk` - Safety Penalty
- **Unit**: Dimensionless penalty score
- **Source**: Added by contract violations and unsafe operations
- **Scaling**: Infinite penalty for hard constraint violations
- **Examples**:
  - Budget violation: +∞
  - Invalid IR generation: +∞  
  - Dominance violation: +∞
  - Soft constraint violation: +1-100

## Budget Constraints

### Budget Specification
Budgets are specified as maximum allowable cost per episode:
```json
{
  "dt": 2000,      // 2 seconds max
  "dflops": 10.0,  // 10 GFLOP max  
  "d$": 0.01       // 1 cent max
}
```

### Enforcement Rules
1. **Pre-action Check**: Budget must be sufficient before any action
2. **Atomic Deduction**: Costs are deducted atomically with action execution
3. **Hard Limits**: Exceeding budget raises `BudgetViolationError`
4. **No Rollback**: Failed actions still consume their costs

## Lagrangian Optimization

### Objective Function
Minimize expected risk subject to budget constraint:
```
minimize E[Risk] subject to E[Cost] ≤ B
```

### Lagrangian Formulation  
```
L(θ, λ) = E_π_θ[Risk] + λ (E_π_θ[Cost] - B)
```

Where:
- `θ`: Policy parameters  
- `λ`: Lagrange multiplier (learned)
- `B`: Budget constraint vector

### Lambda Update Rule
```
λ_{k+1} = max(0, λ_k + α (E_batch[Cost] - B))
```

Parameters:
- `α`: Learning rate (warm-start 1e-3)
- Update frequency: Per batch
- Stability requirement: CoV(λ) < 0.2 over 1k updates

### Implementation Notes

1. **Vector Operations**: All cost operations maintain full vector structure
2. **Numerical Stability**: Use log-space for very small/large λ values  
3. **Warm Start**: Initialize λ based on historical cost/budget ratios
4. **Monitoring**: Log λ trajectory for stability analysis

## Cost Accounting System

### Ledger Structure
```python
@dataclass
class CostLedger:
    initial_budget: CostVector
    remaining_budget: CostVector
    spent_costs: List[CostEntry]
    total_spent: CostVector
```

### Cost Entry Format
```python
@dataclass  
class CostEntry:
    action_type: str         # "world" | "epistemic" | "meta"
    action_name: str         # Specific action identifier
    cost: CostVector         # Actual cost incurred
    timestamp: float         # When cost was incurred
    metadata: Dict[str, Any] # Additional context
```

### Validation Rules
1. `remaining_budget + total_spent == initial_budget` (conservation)
2. `remaining_budget >= 0` (non-negative constraint)  
3. All cost entries must have valid timestamps and metadata
4. Total spent must equal sum of individual entries