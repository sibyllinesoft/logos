# Type System Specification

## Primitive Types

### `int`
Simple integer values. No uncertainty representation needed.
```lisp
(int 42)
```

### `real` 
Real values with Normal-Inverse-Gamma posterior representation.
```lisp
(real id μ σ2 :cred [l u] :wit w)
```

Where:
- `id`: unique identifier for this real variable
- `μ`: posterior mean
- `σ2`: posterior variance
- `:cred [l u]`: 95% credible interval bounds
- `:wit w`: witness hash (SHA256) linking to external evidence

### `ival`
Interval values with credible bounds.
```lisp
(ival lo hi :cred [l u] :wit w)
```

### `rat`
Rational numbers as p/q.
```lisp
(rat p q :wit w)
```

## Compound Types (V4+)

### `iso`
Isomorphism with finite hypothesis set and Dirichlet parameters.
```lisp
(iso id H α :map f :inv finv)
```

### `order`
Ordering relation with Beta posterior over satisfaction rate.
```lisp
(order id S cmp :beta [a b])
```

## Type Constraints

1. **Consistency**: Type annotations must be internally consistent
2. **Witness Integrity**: All witness hashes must reference valid external data
3. **Bounds**: Credible intervals must satisfy `l ≤ u`
4. **Precision**: Variance `σ2` must be positive
5. **Identifiers**: All `id` fields must be unique within scope

## Type Inference

The type system supports limited inference:
- Literal integers infer as `int`
- Operations preserve type constraints
- Observations update type parameters while maintaining structure

## Error Conditions

- `type_mismatch`: Operation applied to incompatible types
- `invalid_bounds`: Credible interval bounds are inconsistent
- `missing_witness`: Required witness reference is invalid
- `precision_loss`: Operation would degrade uncertainty bounds illegally