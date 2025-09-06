# XBOM System Documentation

**Experiment Bill of Materials (XBOM) - Contamination Protocol Step 4**

The XBOM system implements comprehensive provenance tracking for all experiment scripts through static analysis, cryptographic signatures, and contamination detection baselines.

## Overview

The XBOM system provides:

- **Static Analysis**: AST-based extraction of all experiment dependencies
- **Provenance Tracking**: Complete bills of materials for every experiment
- **Tamper Detection**: Cryptographic signatures prevent silent modifications
- **Contamination Prevention**: Baseline comparison detects dependency changes
- **Reproducibility**: Full environment and dependency capture

## Architecture

### Core Components

```
├── tools/xbom_static_scan.py           # AST-based XBOM scanner
├── scripts/xbom_contamination_protocol.py  # Integration workflow
├── spec/xbom_schema.json               # JSON schema definition
├── experiments/                        # Example experiment scripts
├── provenance/xbom/                    # Generated XBOM files
├── provenance/contamination_baseline.json  # Master baseline
└── test_xbom_system.py                # Comprehensive test suite
```

### XBOM Data Structure

Each XBOM file contains:

- **Metadata**: Git SHA, script hash, timestamps, file size
- **Imports**: All module dependencies with aliases and line numbers
- **Dataset Paths**: File operations with access types and context
- **Config Files**: Configuration file references with integrity hashes
- **Environment Variables**: Env var usage with defaults
- **Seeds**: Random seed declarations with types and values
- **Entrypoint**: Main function and CLI argument parsing details
- **Signature**: RSA-PSS cryptographic signature for tamper detection

### Example XBOM Output

```json
{
  "metadata": {
    "git_sha": "09239f94be2616913781797cde5d2349744f90dd",
    "script_path": "experiments/example_ml_experiment.py",
    "script_sha256": "7e27766e0e0c49e1adde774bcdaaa2ff45881954727db9b60107dafb14028903",
    "script_size_bytes": 4551,
    "scan_timestamp": 1757165521.7852395,
    "scanner_version": "1.0.0"
  },
  "imports": [
    {
      "module": "numpy",
      "alias": "np",
      "from_module": null,
      "level": 0,
      "line_number": 22
    }
  ],
  "environment_vars": [
    {
      "var_name": "BATCH_SIZE",
      "default_value": null,
      "line_number": 87
    }
  ],
  "seeds": [
    {
      "seed_type": "random",
      "seed_value": null,
      "line_number": 53
    }
  ],
  "signature": "NGjfgPqWz5uh2XL1sddGdZpIlhhBNLJnqhlPz..."
}
```

## Usage

### Basic XBOM Generation

```bash
# Scan single experiment
python3 tools/xbom_static_scan.py --single-file experiments/my_experiment.py

# Batch scan all experiments
python3 tools/xbom_static_scan.py --experiments-dir experiments --output-dir provenance/xbom

# Validate XBOM signature
python3 tools/xbom_static_scan.py --validate provenance/xbom/my_experiment.json
```

### Complete Contamination Protocol

```bash
# Run full contamination protocol workflow
python3 scripts/xbom_contamination_protocol.py --verbose

# Generate contamination baseline with custom paths
python3 scripts/xbom_contamination_protocol.py \
  --experiments-dir experiments \
  --output-dir provenance/xbom \
  --baseline-output provenance/contamination_baseline.json \
  --report-output artifacts/contamination_report.md
```

### Integration Testing

```bash
# Run comprehensive system tests
python3 test_xbom_system.py
```

## Features

### AST Static Analysis

The XBOM scanner uses Python's AST module to extract:

- **Import statements**: All `import` and `from...import` declarations
- **File operations**: `open()`, `read_csv()`, `load()`, etc. with access types
- **Environment access**: `os.getenv()`, `os.environ[]` calls
- **Seed declarations**: `random.seed()`, `np.random.seed()`, `torch.manual_seed()`
- **Config loading**: `yaml.load()`, `json.load()`, `configparser` usage
- **CLI parsing**: `ArgumentParser`, `click` detection
- **Main functions**: Entrypoint and argument detection

### Cryptographic Security

- **RSA-PSS Signatures**: 2048-bit RSA keys with PSS padding
- **Tamper Detection**: Any modification invalidates signature
- **Key Management**: Automatic key pair generation and storage
- **Integrity Hashing**: SHA-256 checksums for all files

### Contamination Detection

The baseline comparison system detects:

- **New Dependencies**: Imported modules not in baseline
- **Modified Scripts**: Changed file hashes or sizes
- **Environment Changes**: New or modified environment variables
- **Config Drift**: Changes to configuration file references
- **Seed Changes**: Modified randomization patterns

## Schema Validation

All XBOM files conform to the JSON schema in `spec/xbom_schema.json` with:

- **Type Validation**: Strict typing for all fields
- **Required Fields**: Mandatory metadata and signature
- **Pattern Matching**: Git SHA, file hash validation
- **Enum Constraints**: Limited values for access types, seed types

## Security Considerations

### Threat Model

The XBOM system protects against:

- **Silent Dependency Changes**: Baseline comparison alerts
- **Script Tampering**: Cryptographic signature validation
- **Supply Chain Attacks**: Dependency provenance tracking
- **Configuration Drift**: Config file integrity monitoring
- **Reproducibility Failures**: Complete environment capture

### Limitations

- **Dynamic Imports**: Only static analysis, runtime imports not captured
- **Indirect Dependencies**: Direct imports only, not transitive
- **Code Generation**: Generated code paths may be missed
- **Runtime Configuration**: Only static config references detected

## Best Practices

### Development Workflow

1. **Pre-Commit**: Generate XBOMs before committing experiments
2. **Baseline Updates**: Regenerate baseline after legitimate changes
3. **Signature Verification**: Always validate signatures before execution
4. **Change Documentation**: Document reasons for dependency changes

### Operational Security

1. **Key Protection**: Secure storage of signing keys
2. **Baseline Integrity**: Verify baseline hash before comparisons
3. **Audit Logging**: Track all XBOM operations and validations
4. **Regular Validation**: Periodic re-verification of all XBOMs

### Integration Points

1. **CI/CD Pipeline**: Automated XBOM generation and validation
2. **Monitoring**: Alert on baseline deviations
3. **Compliance**: Audit trail for regulatory requirements
4. **Documentation**: Automatic experiment documentation

## File Outputs

The XBOM system generates:

- `provenance/xbom/*.json` - Individual experiment XBOMs
- `provenance/contamination_baseline.json` - Master dependency baseline
- `provenance/contamination_baseline.sha256` - Baseline integrity hash
- `provenance/xbom_signing_key.pem` - RSA private signing key
- `provenance/xbom_signing_key.pub` - RSA public verification key
- `artifacts/xbom_contamination_report.md` - Human-readable summary
- `artifacts/xbom_contamination_protocol.log` - Detailed operation log

## Error Handling

The system handles common error conditions:

- **Syntax Errors**: Invalid Python scripts are logged and skipped
- **Missing Files**: Referenced config files are noted but not fatal
- **Key Generation**: Automatic creation of signing keys if missing
- **Permission Issues**: Clear error messages for file access problems
- **Signature Failures**: Detailed validation error reporting

## Performance

Typical performance characteristics:

- **Scanning Speed**: ~1-5 seconds per experiment script
- **Memory Usage**: <50MB for typical experiment batches
- **Storage**: ~2-5KB per XBOM file
- **CPU Impact**: Minimal, suitable for CI/CD integration

## Future Enhancements

Planned improvements include:

- **Dynamic Analysis**: Runtime dependency capture
- **Transitive Dependencies**: Full dependency graph analysis
- **Version Pinning**: Specific version tracking for all imports
- **Container Integration**: Docker/OCI image analysis
- **Automated Remediation**: Suggested fixes for contamination detection
- **Distributed Signing**: Multi-party signature schemes

## Compliance & Auditing

The XBOM system supports:

- **Reproducible Research**: Complete experiment provenance
- **Regulatory Compliance**: Audit trails for data science workflows  
- **Supply Chain Security**: Dependency tracking and validation
- **Change Management**: Controlled experiment environment updates
- **Quality Assurance**: Systematic experiment documentation

---

*Generated by XBOM System v1.0 - Part of the Logos Contamination Protocol*