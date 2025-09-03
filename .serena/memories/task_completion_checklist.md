# Task Completion Checklist

## Code Quality Requirements
- [ ] **Type Hints**: All functions must have complete type annotations
- [ ] **Docstrings**: Public APIs require comprehensive docstrings with examples
- [ ] **Error Handling**: Explicit exception handling with structured logging
- [ ] **Testing**: Minimum 80% coverage with meaningful assertions

## Testing Requirements
- [ ] **Unit Tests**: Test individual components in isolation
- [ ] **Integration Tests**: Test component interactions
- [ ] **Contract Tests**: Validate invariants and specifications
- [ ] **Property Tests**: Use hypothesis for property-based testing
- [ ] **Metamorphic Tests**: Round-trip and transformation invariants

## Quality Gates (Must Pass)
- [ ] **IR Validity**: ≥99.9% valid S-expressions
- [ ] **Budget Violations**: Exactly 0 violations
- [ ] **Dominance Violations**: Exactly 0 violations  
- [ ] **Test Quality**: ≥80% mutation score, ≥70% metamorphic coverage
- [ ] **Calibration**: Brier score ≤0.12, CI coverage [0.92,0.98]

## Documentation Requirements
- [ ] **README Updates**: Update relevant documentation
- [ ] **Schema Documentation**: JSON schemas for all data formats
- [ ] **API Documentation**: Complete function/class documentation
- [ ] **Examples**: Working code examples for new features

## Validation Steps
- [ ] **Linting**: Code passes all style checks
- [ ] **Type Checking**: mypy validation passes
- [ ] **Security**: No hardcoded secrets or security issues
- [ ] **Performance**: No significant performance regressions

## CI/CD Integration
- [ ] **Local CI**: `bash scripts/test_ci_locally.sh` passes
- [ ] **Gatekeeper**: Quality gates validate successfully
- [ ] **Docker Build**: Container builds without errors
- [ ] **End-to-End**: Pipeline runs successfully end-to-end