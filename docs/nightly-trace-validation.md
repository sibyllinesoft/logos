# Nightly Trace Validation System

## Overview

The nightly trace validation system is a comprehensive GitHub Actions workflow that validates ARC trace files on a scheduled basis. It ensures trace integrity, performs replay validation, and generates visual comparisons against reference frames.

## Features

### 🔍 **Comprehensive Validation**
- **Schema Validation**: Validates traces against the arc-replay/1.0 schema
- **Hash Integrity**: Verifies SHA256 hashes match manifest entries
- **Structure Validation**: Checks timeline consistency, event types, and data integrity

### 🎬 **Replay & Visual Testing**
- **Trace Replay**: Replays traces using the existing replay system
- **Frame Generation**: Creates PNG frames at key timesteps
- **Visual Comparison**: Compares generated frames against reference images
- **Difference Detection**: Identifies visual regressions using similarity scoring

### 📊 **Comprehensive Reporting**
- **HTML Reports**: Rich, interactive validation reports
- **Summary Statistics**: Pass/fail rates, performance metrics
- **Detailed Analysis**: Per-trace validation results with visual comparisons
- **Artifact Storage**: 30-day retention of validation results

### 🚨 **Failure Handling**
- **Automatic Issue Creation**: Creates GitHub issues for validation failures
- **Detailed Diagnostics**: Comprehensive error reporting and debugging info
- **Progressive Validation**: Continues validation even if some traces fail
- **Rollback Detection**: Identifies traces that may need attention

## Workflow Configuration

### Schedule
- **Default**: Runs at 2 AM UTC daily (`cron: '0 2 * * *'`)
- **Manual Trigger**: Can be triggered manually via workflow_dispatch

### Input Parameters
- `trace_filter`: Filter traces by name pattern (optional)
- `skip_visual_comparison`: Skip visual comparison tests (optional)

## File Structure

```
.github/workflows/
├── nightly-trace-validation.yml    # Main GitHub Actions workflow

scripts/
├── validate-traces.py              # Comprehensive validation script
├── generate-validation-report.py   # HTML report generation
├── test-trace-validation.py        # Local testing script
├── mock_replay.py                  # Mock replay for testing
└── validate_trace.py               # Existing basic validation

traces/showcase/
├── manifest.json                   # Trace manifest with metadata
├── reference-frames/               # Reference frames for comparison
│   ├── trace_name_1/
│   │   ├── frame_00000.png
│   │   └── frame_00005.png
│   └── trace_name_2/
└── *.json                         # Trace files
```

## Usage

### Running Locally

Test the validation system locally before deploying:

```bash
# Test the complete workflow
python3 scripts/test-trace-validation.py

# Run validation on specific traces
python3 scripts/validate-traces.py \
    --manifest traces/showcase/manifest.json \
    --output-dir validation-results \
    --reference-dir traces/showcase/reference-frames \
    --filter "test_"

# Generate HTML report
python3 scripts/generate-validation-report.py \
    --results-dir validation-results \
    --output validation-report.html
```

### Manual GitHub Actions Trigger

1. Go to **Actions** → **Nightly Trace Validation**
2. Click **Run workflow**
3. Optionally set filter parameters
4. Click **Run workflow**

### Adding New Traces

1. **Add trace file** to `traces/showcase/`
2. **Update manifest** using `scripts/generate_manifest.py`
3. **Add reference frames** to `traces/showcase/reference-frames/trace_name/`
4. **Test locally** with `scripts/test-trace-validation.py`

## Validation Process

### 1. Basic Validation
- ✅ JSON schema compliance (arc-replay/1.0)
- ✅ Required fields presence and types
- ✅ Timeline monotonicity and consistency
- ✅ Color palette bounds checking
- ✅ Grid dimension validation
- ✅ SHA256 hash verification

### 2. Replay Validation
- ✅ Trace replay execution
- ✅ Frame generation at key timesteps
- ✅ Output directory structure
- ✅ Frame count validation
- ✅ Replay timeout handling

### 3. Visual Comparison
- ✅ Frame-by-frame comparison with references
- ✅ Similarity scoring (95% threshold)
- ✅ Pixel difference counting
- ✅ Visual regression detection
- ✅ Missing reference handling

### 4. Report Generation
- ✅ Comprehensive HTML report
- ✅ Summary statistics and trends
- ✅ Detailed per-trace results
- ✅ Visual comparison galleries
- ✅ Error and warning categorization

## Error Handling

### Validation Failures
The workflow handles various failure scenarios:

- **Schema Violations**: Invalid JSON structure or missing fields
- **Hash Mismatches**: File corruption or manifest inconsistency
- **Replay Failures**: Timeout, crashes, or invalid trace structure
- **Visual Regressions**: Frames that don't match reference images
- **Missing Assets**: Reference frames or trace files not found

### Failure Actions
When validation fails:

1. **Continue Processing**: Other traces continue validation
2. **Detailed Logging**: Full error context and stack traces
3. **Artifact Creation**: Debug information saved for 30 days
4. **Issue Creation**: Automatic GitHub issue for scheduled runs
5. **Notification**: Optional Slack/Discord notifications

### Recovery
- **Partial Failures**: System continues with remaining traces
- **Timeout Handling**: Individual trace timeouts don't fail entire run
- **Resource Limits**: Memory and disk usage monitoring
- **Cleanup**: Automatic cleanup of temporary files

## Configuration

### Environment Variables
```yaml
PYTHON_VERSION: '3.11'
NODE_VERSION: '18'
TRACE_MANIFEST_PATH: 'traces/showcase/manifest.json'
REFERENCE_FRAMES_DIR: 'traces/showcase/reference-frames'
OUTPUT_FRAMES_DIR: 'validation-output/frames'
REPORTS_DIR: 'validation-output/reports'
```

### Timeouts
- **Overall Workflow**: 60 minutes
- **Individual Trace Replay**: 5 minutes
- **Report Generation**: 5 minutes

### Artifact Retention
- **Validation Results**: 30 days
- **Reference Frame Updates**: 7 days
- **Debug Information**: 30 days

## Customization

### Adding New Validation Checks

1. **Extend TraceValidator**: Add new validation methods
2. **Update ValidationResult**: Include new result fields
3. **Modify Report Template**: Add new sections to HTML report
4. **Test Changes**: Use test script to verify functionality

### Integrating Real Replay System

Replace the mock replay system:

1. **Update replay command** in `validate-traces.py`
2. **Adjust timeout values** for your replay system
3. **Update frame output paths** and naming conventions
4. **Test with actual traces** to ensure compatibility

### Custom Notification Systems

Add notification integrations:

1. **Slack Integration**: Add webhook URL to workflow secrets
2. **Discord Integration**: Use Discord webhook API
3. **Email Notifications**: Configure SMTP settings
4. **Custom APIs**: Add HTTP POST to internal systems

## Troubleshooting

### Common Issues

**"No module named src.arc_planner"**
- The workflow uses a mock replay system by default
- Update the replay command in `validate-traces.py` to use your actual replay system

**"Manifest not found"**
- Ensure `traces/showcase/manifest.json` exists
- Run `python3 scripts/generate_manifest.py` to create it

**"Visual comparison failed"**
- Check that PIL (Pillow) is installed: `pip install Pillow`
- Verify reference frames exist in the expected directory structure

**"Permission denied"**
- Ensure scripts are executable: `chmod +x scripts/*.py`
- Check file permissions in the repository

### Debug Mode

Enable debug logging:
```bash
python3 scripts/validate-traces.py \
    --log-level DEBUG \
    --manifest traces/showcase/manifest.json \
    --output-dir debug-results
```

### Manual Investigation

Access validation artifacts:
1. Go to failed workflow run
2. Download **trace-validation-results** artifact
3. Extract and examine detailed logs and reports
4. Check frame comparisons in the frames directory

## Performance

### Resource Usage
- **Memory**: ~500MB peak (varies by trace complexity)
- **Disk**: ~100MB temporary files per trace
- **CPU**: Moderate (mostly I/O bound)
- **Network**: Minimal (only for notifications)

### Optimization Tips
- **Filter traces** for faster iteration during development
- **Skip visual comparison** for schema-only validation
- **Use SSD runners** for better I/O performance
- **Parallel processing** can be added for large trace sets

### Scaling
For repositories with many traces:
- **Matrix strategy**: Split traces across multiple workflow jobs
- **Selective validation**: Only validate changed traces
- **Caching**: Cache reference frames and validation results
- **Distributed storage**: Use external storage for large artifacts

## Security

### Best Practices
- **No secrets in traces**: Ensure trace files contain no sensitive data
- **Artifact access**: Validation artifacts are accessible to repository collaborators
- **Input validation**: All trace inputs are validated before processing
- **Resource limits**: Timeouts prevent runaway processes

### Considerations
- **Trace content**: Ensure traces don't contain proprietary algorithms
- **Reference frames**: Visual comparisons may reveal implementation details
- **Workflow logs**: Detailed logs may expose internal system behavior

## Contributing

### Making Changes
1. **Test locally** with `scripts/test-trace-validation.py`
2. **Update documentation** in this file
3. **Add test cases** for new functionality
4. **Verify workflow** with manual trigger before merging

### Adding Features
1. **Schema changes**: Update validation logic and tests
2. **New comparisons**: Add visual or statistical comparisons
3. **Reporting enhancements**: Improve HTML report templates
4. **Integration points**: Add new notification or storage systems

## Support

### Resources
- **GitHub Issues**: Report bugs or request features
- **Workflow Logs**: Check Actions tab for execution details
- **Test Suite**: Use local testing for development and debugging
- **Documentation**: This file and inline code comments

### Getting Help
1. **Run test suite** to identify issues
2. **Check workflow logs** for detailed error messages
3. **Examine artifacts** from failed runs
4. **Create GitHub issue** with full context and logs