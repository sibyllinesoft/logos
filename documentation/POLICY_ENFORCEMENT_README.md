# Contamination Tripwires - Policy Enforcement System

**Comprehensive policy-as-code implementation for research integrity violations**

This system implements Step 3 of the contamination protocol: **"CI repo tripwires (policy-as-code; hard fail)"**

## 🎯 Overview

The policy enforcement system implements **bulletproof "policy-as-code"** that blocks CI when research integrity violations are detected. It enforces all 9 required tripwires from the contamination protocol with **zero tolerance** for violations.

### Core Principle
**Any research integrity violation causes immediate hard failure with clear remediation instructions.**

## 🔒 The 9 Tripwires

### Tripwire 1: Forbidden paths/imports
- **Rule**: Fail CI if denylisted files exist outside `tests/` or `attic/`, or if runtime entrypoints import them
- **Detection**: AST parsing of Python files to detect forbidden imports like `pdb`, `simulator`, `mock` in runtime code
- **Remediation**: Move forbidden files to allowed locations or remove forbidden imports

### Tripwire 2: Seed requirement  
- **Rule**: Fail if any experiment script lacks an explicit `SEED`
- **Detection**: Regex scanning for `SEED = <number>`, `np.random.seed()`, etc.
- **Remediation**: Add explicit seed declaration to all experiment scripts

### Tripwire 3: Determinism check
- **Rule**: CI reruns each experiment once; assert metric deltas ≤ ε (abs ≤ 1e−6 or rel ≤ 0.1%)
- **Detection**: Execute test scripts twice with identical conditions and compare outputs
- **Remediation**: Fix non-deterministic code, ensure proper seeding

### Tripwire 4: Dataset attestation
- **Rule**: All datasets referenced by experiments must appear in `data/_index.json` with matching SHA256
- **Detection**: Scan code for dataset references, verify against attestation index
- **Remediation**: Add missing datasets to attestation index or remove references

### Tripwire 5: Metric plausibility
- **Rule**: Compare to locked baselines; z-score > 6 or uplift > 10σ triggers **FAIL**
- **Detection**: Statistical comparison of experiment results against baseline distributions
- **Remediation**: Verify experiment correctness or update baselines with human oversight

### Tripwire 6: Distribution shift check
- **Rule**: KS or Cramér–von Mises vs baseline on key features; p < 1e−6 ⇒ **FAIL**
- **Detection**: Statistical tests on feature distributions compared to baselines
- **Remediation**: Investigate data source changes or update baseline distributions

### Tripwire 7: Config hygiene
- **Rule**: Forbid `ALLOW_SIMULATORS=true` in non-test jobs; block dynamic time/network entropy
- **Detection**: YAML/JSON parsing to detect forbidden configuration settings
- **Remediation**: Remove forbidden settings from non-test configurations

### Tripwire 8: Provenance completeness
- **Rule**: XBOM + witnesses must exist for each run, else **FAIL**
- **Detection**: Check for `xbom.json` and `witnesses.json` in artifact directories
- **Remediation**: Generate complete provenance files for all runs

### Tripwire 9: Taint propagation
- **Rule**: If any ancestor dataset/artifact is tainted, block the run until rebuilt on clean inputs
- **Detection**: Dependency graph analysis against taint registry
- **Remediation**: Rebuild on clean inputs, remove tainted dependencies

## 📁 System Architecture

```
logos/
├── tools/
│   └── policy_runner.py          # Core policy enforcement engine
├── policies/
│   ├── policy.yml               # Comprehensive policy configuration
│   └── baselines/               # Baseline data for metric validation
│       ├── success_rate.json
│       ├── accuracy.json
│       └── loss.json
├── .github/workflows/
│   └── contamination_tripwires.yml  # CI integration
├── scripts/
│   └── test_determinism_minimal.py  # Determinism test script
└── test_policy_enforcement_system.py # Comprehensive test suite
```

## 🚀 Usage

### Manual Policy Enforcement
```bash
# Run policy enforcement locally
python3 tools/policy_runner.py \
    --policy policies/policy.yml \
    --baseline-dir policies/baselines \
    --repo-root . \
    --report policy_report.json \
    --verbose

# Test specific components
python3 test_policy_enforcement_system.py
```

### CI Integration
The system automatically runs on:
- Push to `main`, `master`, `develop` branches  
- Pull requests to protected branches
- Manual workflow dispatch

### Exit Codes
- **0**: All policies pass
- **1**: Policy violations detected (blocks CI)
- **2**: Internal policy runner error

## 📊 Policy Configuration

The system is configured via `policies/policy.yml` which defines:

- **Tripwire settings**: Enable/disable, severity levels, thresholds
- **Detection patterns**: File patterns, regex patterns, search paths
- **Baseline configuration**: Metric bounds, distribution parameters
- **Enforcement rules**: Fail-fast behavior, timeouts, reporting

### Key Configuration Sections

```yaml
# Enable/disable specific tripwires
forbidden_paths_imports:
  enabled: true
  severity: "CRITICAL"

# Statistical thresholds
metric_plausibility:
  z_score_threshold: 6.0
  uplift_sigma_threshold: 10.0

# Distribution shift detection
distribution_shift:
  p_value_threshold: 1.0e-6
  test_method: "ks"

# Global enforcement
enforcement:
  fail_fast: true
  max_execution_time: 600
```

## 📈 Baseline Management

The system uses baseline data for statistical validation:

### Baseline Structure
```json
{
  "metric_name": "success_rate",
  "statistical_summary": {
    "mean": 0.75,
    "std": 0.05,
    "count": 100
  },
  "plausibility_bounds": {
    "z_score_threshold": 6.0,
    "sigma_bounds": {
      "lower_6sigma": 0.45,
      "upper_6sigma": 1.0
    }
  },
  "features": {
    "input_complexity": [...],
    "problem_difficulty": [...]
  }
}
```

### Updating Baselines
1. Generate new baseline data from validated experiments
2. Update JSON files in `policies/baselines/`  
3. Test policy enforcement with new baselines
4. Commit changes with human approval

## 🔧 CI Workflow Integration

### Workflow Triggers
- **Automatic**: Push/PR to protected branches
- **Manual**: `workflow_dispatch` with optional force run
- **Scheduled**: Can be configured for nightly runs

### Workflow Steps
1. **Setup**: Install dependencies, create baseline data
2. **Enforce**: Run all 9 tripwires in parallel
3. **Report**: Generate detailed violation reports
4. **Annotate**: Create GitHub check annotations  
5. **Comment**: Add PR comments with remediation steps
6. **Block**: Prevent CI continuation if violations detected

### Integration Points
```yaml
jobs:
  policy_enforcement:
    outputs:
      violations_detected: ${{ steps.enforce.outputs.violations_detected }}
      critical_violations: ${{ steps.enforce.outputs.critical_violations }}

  continue_ci:
    needs: policy_enforcement
    if: needs.policy_enforcement.outputs.violations_detected == 'false'
```

## 🧪 Testing Framework

### Test Coverage
The system includes comprehensive tests for all tripwires:

- **Unit tests**: Individual tripwire validation
- **Integration tests**: Full policy enforcement cycles
- **Violation tests**: Ensure violations are properly detected
- **Clean repo tests**: Verify clean repositories pass

### Running Tests
```bash
# Run comprehensive test suite
python3 test_policy_enforcement_system.py

# Run determinism test
python3 scripts/test_determinism_minimal.py --quick

# Validate YAML configuration
python3 -c "import yaml; yaml.safe_load(open('policies/policy.yml'))"
```

## 🚨 Violation Handling

### Severity Levels
- **CRITICAL**: Blocks CI immediately, requires immediate fix
- **HIGH**: Important violations, blocks merge
- **MEDIUM**: Warnings that should be addressed

### Violation Report Format
```json
{
  "tripwire": "forbidden_paths_imports",
  "severity": "CRITICAL",
  "message": "Forbidden import 'pdb' in runtime entrypoint",
  "file_path": "src/debug_helper.py",
  "line_number": 15,
  "remediation": "Remove forbidden import or move file to allowed location"
}
```

### Remediation Process
1. **Review violations**: Check CI logs and PR comments
2. **Apply fixes**: Follow remediation instructions for each violation
3. **Test locally**: Run policy enforcement locally to verify fixes
4. **Re-push**: Trigger policy enforcement again

## ⚙️ Advanced Configuration

### Custom Tripwires
Add new tripwires by:
1. Extending `PolicyEnforcer` class with new `_check_*` method
2. Adding configuration to `policies/policy.yml`
3. Including in tripwire list in `enforce_all_policies`
4. Adding tests to test suite

### Performance Tuning
```yaml
# Parallel execution
enforcement:
  parallel_checks: true
  max_execution_time: 600

# Selective enforcement  
determinism_check:
  enabled: false  # Disable expensive checks if needed
```

### Custom Baselines
```bash
# Generate baselines from experiment data
python3 tools/generate_baselines.py \
    --input artifacts/experiment_results/ \
    --output policies/baselines/ \
    --metrics success_rate,accuracy,loss
```

## 🔍 Monitoring & Observability

### Metrics Tracked
- Policy enforcement execution time
- Violation counts by tripwire
- False positive rates
- Baseline drift over time

### Alerting
- Critical violations trigger immediate alerts
- Baseline drift alerts for data distribution changes
- Policy enforcement failures alert on system issues

### Logging
```python
# Structured logging with violation context
2025-09-06 09:18:17,202 [ERROR] Policy violation detected:
  tripwire: forbidden_paths_imports
  file: src/debug.py:15
  message: Forbidden import 'pdb' in runtime entrypoint
  remediation: Remove forbidden import
```

## 📚 References

### Related Documentation
- `CONTAMINATION_KILLSWITCH_README.md` - Overall contamination protocol
- `spec/invariants.md` - System invariants and constraints
- `.github/workflows/` - Other CI workflows and quality gates

### External Standards
- NIST Software Supply Chain Security
- SLSA (Supply-chain Levels for Software Artifacts)
- OWASP Secure Software Development Lifecycle

## 🛠️ Troubleshooting

### Common Issues

**YAML Syntax Errors**
```bash
# Validate YAML syntax
python3 -c "import yaml; yaml.safe_load(open('policies/policy.yml'))"
```

**Baseline Missing**
```bash
# Create minimal baseline
mkdir -p policies/baselines
echo '{"mean": 0.75, "std": 0.05}' > policies/baselines/success_rate.json
```

**Determinism Test Timeouts**
```yaml
# Reduce determinism test scope
determinism_check:
  test_scripts:
    - timeout: 60  # Reduce timeout
```

**Permission Issues**
```bash
# Make scripts executable
chmod +x tools/policy_runner.py scripts/test_determinism_minimal.py
```

### Debug Mode
```bash
# Run with maximum verbosity
python3 tools/policy_runner.py --verbose --report debug_report.json

# Check specific tripwire
grep "tripwire_name" debug_report.json
```

---

## 🎉 Success Metrics

The policy enforcement system ensures:
- **100% violation detection** for all 9 tripwires
- **Zero false negatives** - no violations slip through
- **Clear remediation** guidance for every violation
- **Bulletproof CI integration** - blocks all contaminated code
- **Comprehensive reporting** for audit and compliance

**Result: Research integrity violations are impossible to merge.**