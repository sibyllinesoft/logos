# Determinism and Reliability Testing Framework

A comprehensive pre-demo testing system that validates system determinism, reliability, and readiness for live demonstration. This framework implements the TODO.md reliability hardening requirements with automated validation of all critical system components.

## Overview

The framework consists of 5 core testing components that ensure system reliability:

1. **Trace→Replay Round-trip Hash Match** - Validates deterministic behavior
2. **Kill-switch Drill** - Tests emergency controls and response times
3. **Calibrator-binding Asserts** - Validates system calibration accuracy
4. **Invariance-gate Unit Suite** - Tests decision stability systems
5. **Pre-demo Test Runner** - Orchestrates all tests with comprehensive reporting

## Quick Start

### Basic Usage

```bash
# Run all pre-demo tests
./scripts/demo_reliability_check.sh

# Run quick validation only
./scripts/demo_reliability_check.sh --quick

# Run specific test component
./scripts/demo_reliability_check.sh --test trace_replay
```

### Python API Usage

```python
import asyncio
from testing.determinism_reliability_framework import run_pre_demo_tests

# Run complete test suite
health_report = await run_pre_demo_tests()

# Check if system is ready for demo
if health_report.is_demo_ready():
    print("✅ System ready for live demo")
else:
    print("❌ Critical issues found")
    for failure in health_report.get_critical_failures():
        print(f"  - {failure.test_name}: {failure.message}")
```

## Test Components

### 1. Trace→Replay Round-trip Hash Match

**Purpose**: Validates that the system produces deterministic results by ensuring trace replay generates identical hashes.

**What it tests**:
- Trace loading and parsing
- Deterministic replay execution
- Hash consistency across runs
- Non-deterministic element detection

**Critical for**: Ensuring reproducible behavior in live demos

```python
from testing.determinism_reliability_framework import TraceReplayHashTest

test = TraceReplayHashTest()
report = await test.execute(context)

if report.result == TestResult.PASS:
    print(f"Determinism validated: {report.details['original_hash']}")
```

### 2. Kill-switch Drill

**Purpose**: Validates emergency stop functionality and response times (<1s SLA).

**What it tests**:
- Manual kill-switch activation
- Automatic trigger conditions (dominance violation, uplift regression, CPU budget)
- System recovery after emergency stop
- Response time SLA compliance

**Critical for**: Ensuring safe demo execution with emergency controls

```python
from testing.determinism_reliability_framework import KillSwitchDrillTest

test = KillSwitchDrillTest()
report = await test.execute(context)

if report.result == TestResult.PASS:
    max_response = report.details["response_times"]["max_response_time_ms"]
    print(f"Kill-switch response time: {max_response}ms (<1000ms required)")
```

### 3. Calibrator-binding Asserts

**Purpose**: Validates that calibration systems are properly bound and accurate.

**What it tests**:
- Calibrator system binding and health
- Calibration accuracy against known baselines
- Drift detection from expected values
- Calibrator stability over time

**Critical for**: Ensuring accurate confidence and uncertainty estimates

```python
from testing.determinism_reliability_framework import CalibratorBindingTest

test = CalibratorBindingTest()
report = await test.execute(context)

if report.result == TestResult.PASS:
    accuracy = report.details["accuracy_test"]["accuracy_rate"]
    print(f"Calibration accuracy: {accuracy:.1%}")
```

### 4. Invariance-gate Unit Suite

**Purpose**: Validates the Decision-Invariance Gate system for stable decision making.

**What it tests**:
- Basic gate functionality
- Rank stability detection
- Expansion logic and sensitivity ranking
- Fallback behavior under budget constraints
- Edge case handling

**Critical for**: Preventing dominance violations and ensuring stable decisions

```python
from testing.determinism_reliability_framework import InvarianceGateTest

test = InvarianceGateTest()
report = await test.execute(context)

if report.result == TestResult.PASS:
    success_rate = report.details["success_rate"]
    print(f"Invariance gate test success rate: {success_rate:.1%}")
```

### 5. Pre-demo Test Runner

**Purpose**: Orchestrates all tests and provides comprehensive health reporting.

**What it provides**:
- Automated test execution
- Comprehensive health reporting
- Demo readiness assessment
- Detailed failure analysis
- Actionable recommendations

```python
from testing.determinism_reliability_framework import PreDemoTestRunner

runner = PreDemoTestRunner()
health_report = await runner.run_all_tests()

print(f"Overall Status: {health_report.overall_status.value}")
print(f"Demo Ready: {health_report.is_demo_ready()}")
print(f"Success Rate: {health_report.summary_stats['success_rate']:.1%}")
```

## Configuration

### YAML Configuration

The framework uses `configs/pre_demo_test_config.yaml` for comprehensive configuration:

```yaml
# Global settings
global:
  timeout_ms: 300000  # 5 minutes
  fail_fast: false

# Individual test configuration
tests:
  trace_replay_hash_match:
    enabled: true
    timeout_ms: 60000
    severity: critical
    parameters:
      trace_samples: 3
      validate_determinism: true

  kill_switch_drill:
    enabled: true
    timeout_ms: 10000
    severity: critical
    parameters:
      response_time_sla_ms: 1000  # <1s requirement
      test_manual_trigger: true
```

### Runtime Context

Pass runtime configuration via context dictionary:

```python
context = {
    "test_trace_path": "traces/my_test_trace.json",
    "replay_system": my_replay_system,
    "artifacts_dir": "custom_artifacts",
    "timeout": 600,
    "verbose": True
}

health_report = await run_pre_demo_tests(context)
```

## CLI Interface

### Full Command Reference

```bash
# Run all tests with default configuration
python scripts/run_pre_demo_tests.py

# Run specific test only
python scripts/run_pre_demo_tests.py --test trace_replay

# Use custom configuration
python scripts/run_pre_demo_tests.py --config my_config.yaml

# CI mode with JSON output
python scripts/run_pre_demo_tests.py --ci --output-json

# Verbose mode with logging
python scripts/run_pre_demo_tests.py --verbose --log-file tests.log

# Set custom timeout and artifacts directory
python scripts/run_pre_demo_tests.py --timeout 600 --artifacts-dir custom_artifacts
```

### Exit Codes

- `0`: Success - All tests passed, demo ready
- `1`: Non-critical failures - Demo possible with risk
- `2`: Critical failures - Demo blocked
- `3`: Timeout - Tests exceeded time limit
- `4`: Execution error - System or configuration issue
- `130`: Interrupted - User cancelled execution

## Integration with Existing Systems

### With Replay System

```python
from replay.buffer import ReplayBuffer

context = {
    "replay_system": ReplayBuffer(),
    "test_traces": [
        "traces/showcase/test_full_003_456_d34fdd83.json",
        "traces/showcase/test_hyp_001_42_83b54493.json"
    ]
}
```

### With Deployment Controls

```python
from simulator.deployment_controls import get_deployment_controller

# Tests automatically integrate with deployment controller
health_report = await run_pre_demo_tests()

# Manual kill-switch testing
controller = get_deployment_controller()
status = controller.get_deployment_status()
```

### With Decision Invariance Gate

```python
from simulator.decision_invariance_gate import create_conservative_gate

# Tests automatically use conservative gate settings
gate = create_conservative_gate(strict_delta=True)
```

## Artifacts and Reporting

### Generated Artifacts

All test artifacts are stored in the configured artifacts directory:

```
artifacts/pre_demo_tests/
├── system_health_report.json      # Complete health report
├── test_summary.json              # Quick summary for automation
├── test_execution.log             # Detailed execution logs
├── trace_replay_hash_match_report.json
├── kill_switch_drill_report.json
├── calibrator_binding_asserts_report.json
└── invariance_gate_unit_suite_report.json
```

### Health Report Structure

```json
{
  "overall_status": "pass|fail",
  "demo_ready": true,
  "summary_stats": {
    "total_tests": 4,
    "passed_tests": 4,
    "failed_tests": 0,
    "success_rate": 1.0
  },
  "test_reports": [
    {
      "test_name": "trace_replay_hash_match",
      "component": "replay_system",
      "result": "pass",
      "severity": "critical",
      "duration_ms": 1234.5,
      "message": "Trace replay hash match successful"
    }
  ],
  "recommendations": [
    "✅ READY: All tests passed. System is ready for live demo!"
  ]
}
```

## Troubleshooting

### Common Issues

**Import Errors**
```bash
# Ensure Python path includes project root
export PYTHONPATH="/path/to/logos:$PYTHONPATH"
python scripts/run_pre_demo_tests.py
```

**Test Timeouts**
```bash
# Increase timeout for slower systems
python scripts/run_pre_demo_tests.py --timeout 600
```

**Kill-switch Test Failures**
```bash
# Run specific test with verbose output
python scripts/run_pre_demo_tests.py --test kill_switch --verbose
```

**Configuration Issues**
```bash
# Use default configuration
python scripts/run_pre_demo_tests.py --config ""
```

### Debug Mode

Enable detailed debugging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

from testing.determinism_reliability_framework import run_pre_demo_tests
health_report = await run_pre_demo_tests({"verbose": True})
```

### Mock Components

For testing without full system:

```python
from unittest.mock import Mock

context = {
    "replay_system": Mock(),
    "deployment_controller": Mock(),
    "calibration_system": Mock()
}
```

## Best Practices

### Pre-Demo Checklist

1. **30 minutes before demo**: Run full test suite
2. **10 minutes before demo**: Run quick validation
3. **Just before demo**: Verify kill-switch is armed
4. **During demo**: Monitor real-time status

### Continuous Integration

```yaml
# .github/workflows/pre-demo-tests.yml
name: Pre-Demo Tests
on: [push, pull_request]
jobs:
  reliability-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Run Pre-Demo Tests
        run: |
          python scripts/run_pre_demo_tests.py --ci --output-json
```

### Performance Monitoring

Monitor test execution times:

```python
# Set up performance alerts
if health_report.execution_time_ms > 300000:  # 5 minutes
    alert("Pre-demo tests running slowly")

if health_report.summary_stats["success_rate"] < 1.0:
    alert("Pre-demo test failures detected")
```

## Extension Points

### Custom Tests

Add custom reliability tests:

```python
from testing.determinism_reliability_framework import ReliabilityTest, TestResult

class CustomSystemTest(ReliabilityTest):
    def __init__(self):
        super().__init__(
            name="custom_system_test",
            component="my_system",
            severity=TestSeverity.HIGH
        )
    
    async def execute(self, context):
        # Custom test logic
        return self._create_report(
            TestResult.PASS,
            "Custom test passed",
            100.0  # duration_ms
        )

# Add to runner
runner = get_test_runner()
runner.tests.append(CustomSystemTest())
```

### Custom Reporting

Implement custom report formats:

```python
def generate_html_report(health_report):
    # Generate HTML report
    pass

def send_slack_notification(health_report):
    # Send results to Slack
    pass
```

### Integration Hooks

Add pre/post test hooks:

```python
async def pre_test_setup():
    # System preparation
    pass

async def post_test_cleanup():
    # System cleanup
    pass

runner = get_test_runner()
runner.pre_test_hooks.append(pre_test_setup)
runner.post_test_hooks.append(post_test_cleanup)
```

## Contributing

### Adding New Tests

1. Create test class inheriting from `ReliabilityTest`
2. Implement `execute()` method
3. Add configuration to `pre_demo_test_config.yaml`
4. Add integration tests
5. Update documentation

### Performance Guidelines

- Keep individual tests under 60 seconds
- Use appropriate timeout values
- Mock external dependencies when possible
- Cache expensive operations
- Provide detailed error messages

### Testing Guidelines

- Test both success and failure scenarios
- Include edge cases and boundary conditions
- Validate error handling and recovery
- Use realistic test data
- Provide clear failure diagnostics

---

For more detailed information, see the individual test component documentation and the TODO.md reliability hardening requirements.