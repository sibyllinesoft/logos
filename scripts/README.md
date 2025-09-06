# ARC Scripts Directory

## 🌙 Nightly Trace Validation System

**New comprehensive trace validation system for automated CI/CD testing:**

- `validate-traces.py` - **NEW** Comprehensive trace validation with replay and visual testing
- `generate-validation-report.py` - **NEW** HTML report generation for validation results  
- `test-trace-validation.py` - **NEW** Local testing script for validation workflow
- `mock_replay.py` - **NEW** Mock replay system for testing environments

See [Nightly Trace Validation Documentation](../docs/nightly-trace-validation.md) for complete details.

**Quick Start:**
```bash
# Test the validation system locally
python3 scripts/test-trace-validation.py

# Run validation on traces
python3 scripts/validate-traces.py \
    --manifest traces/showcase/manifest.json \
    --output-dir validation-results \
    --reference-dir traces/showcase/reference-frames

# Generate HTML report
python3 scripts/generate-validation-report.py \
    --results-dir validation-results \
    --output report.html
```

**GitHub Actions Integration:**
- **Automated Schedule**: Runs every night at 2 AM UTC  
- **Manual Trigger**: Actions → 🌙 Nightly Trace Validation
- **Comprehensive Reports**: HTML reports with visual comparisons
- **Issue Creation**: Automatically creates issues for failures
- **Artifact Storage**: 30-day retention of validation results

---

# ARC Visualization System Test Scripts

## generate_manifest.py

A comprehensive script that generates a manifest.json file for the traces/showcase directory, providing complete artifact inventory and provenance tracking.

### Features:
- Scans all JSON files in `traces/showcase/`
- Extracts metadata including SHA256 hashes, seeds, prompts, and build configurations
- Calculates file hashes for integrity verification
- Captures build information including platform, git commit, and script hashes
- Generates timestamped manifest with complete artifact inventory
- Includes validation and error handling

### Usage:
```bash
python3 scripts/generate_manifest.py
```

Generates `manifest.json` in the project root with structure:
```json
{
  "generated_at": "ISO timestamp",
  "build_info": {
    "timestamp": "...",
    "platform": {...},
    "git": {"commit": "...", "branch": "..."},
    "scripts_hash": "..."
  },
  "summary": {"total_traces": N, ...},
  "traces": [
    {
      "file": "filename.json",
      "task_id": "...",
      "sha256": "trace sha from meta",
      "file_hash": "actual file hash",
      "seed": 123,
      "meta": {...}
    }
  ]
}
```

## test_visualization.py

A comprehensive test demonstration of the 4-panel ARC visualization system.

### What it tests:

1. **Panel 1: Grid Visualization** - Shows ARC grid puzzles with train pairs and test inputs
2. **Panel 2: Program Sketches** - Displays top-K program hypotheses with MDL scores  
3. **Panel 3: VOI/Memory Monitoring** - Shows Value of Information analysis and memory pressure
4. **Panel 4: Safety Dashboard** - Displays dominance margins and safety metrics
5. **Unified Dashboard** - Complete 4-panel layout combining all visualizations
6. **Replay Controller** - Session recording/playback functionality

### Usage:

```bash
cd /media/nathan/Seagate Hub/Projects/logos
python3 scripts/test_visualization.py
```

### Generated Files:

- `test_panel_1.png` - Individual panel 1 test
- `test_panel_2.png` - Individual panel 2 test  
- `test_panel_3.png` - Individual panel 3 test
- `test_panel_4.png` - Individual panel 4 test
- `test_unified_dashboard.png` - Complete dashboard
- `test_replay_state.png` - Replay controller demo

### Features Demonstrated:

- **Grid Rendering**: ARC color palette, grid lines, different patterns
- **Program Visualization**: MDL scoring, confidence bars, hypothesis ranking
- **VOI Analysis**: Exploration branches, computational costs, priority scoring
- **Memory Monitoring**: Usage tracking, pressure gauges, sketch counting
- **Safety Metrics**: Dominance margins, convergence analysis, resource limits
- **Replay System**: State navigation, session recording, playback controls

### Test Data:

The script creates realistic mock data that demonstrates:
- Various grid patterns (checker, cross, border, default)
- Program sketches with different MDL scores and confidence levels
- VOI data with exploration branches and computational costs
- Memory pressure simulation with usage trends
- Safety metrics including dominance margins and convergence data

All visualizations use the proper ARC color palette and follow the specification in TODO.md.