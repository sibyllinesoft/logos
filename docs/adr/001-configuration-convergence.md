# ADR-001: Configuration Pattern Convergence

**Status**: Accepted  
**Date**: 2025-09-02  
**Deciders**: Repository Cleanup Process  

## Context

The codebase has evolved with inconsistent configuration patterns:

- 10+ different `*Config` classes with varying interfaces
- Validation methods spread across files with different signatures
- No standard configuration loading/validation pattern
- Some configs use dataclasses, others use regular classes
- Inconsistent parameter naming conventions

## Decision

We will standardize on a unified configuration pattern to address semantic drift:

### 1. Configuration Base Pattern

All configuration classes should inherit from a common base:

```python
@dataclass
class BaseConfig:
    def validate(self) -> ValidationResult:
        """Standard validation interface."""
        pass
    
    def to_dict(self) -> Dict[str, Any]:
        """Standard serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        """Standard deserialization."""
        return cls(**data)
```

### 2. Validation Interface Convergence

All validation methods should return a consistent `ValidationResult`:

```python
@dataclass
class ValidationResult:
    passed: bool
    errors: List[str]
    warnings: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### 3. Parameter Naming Standards

- Use snake_case consistently
- Standard parameter names:
  - `config_path` (not `config`, `cfg_path`, `configuration_file`)
  - `output_path` (not `output`, `out_dir`, `results_path`)
  - `batch_size` (not `batch_sz`, `bsz`)

## Implementation Plan

1. Create `src/config_base.py` with unified patterns
2. Migrate existing configs via adapter pattern (no breaking changes)
3. Update validation methods to use consistent interface
4. Add deprecation warnings for old patterns

## Consequences

**Positive:**
- Consistent configuration across all modules
- Easier testing and validation
- Reduced cognitive load for developers
- Clear upgrade path for legacy code

**Negative:**
- Temporary complexity during migration
- Some adapter overhead until full migration
- Need to maintain backward compatibility

**Mitigation:**
- Use adapter pattern to avoid breaking changes
- Gradual migration with deprecation warnings
- Clear documentation of new patterns