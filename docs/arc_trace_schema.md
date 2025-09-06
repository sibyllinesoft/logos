# ARC Trace Schema Documentation

**Version:** arc-replay/1.0

This document specifies the exact trace format for ARC task replay recordings.

## Overview

The ARC trace format is designed to capture complete execution traces from ARC problem-solving runs, enabling deterministic replay and analysis. Each trace is a self-contained JSON file that records the complete timeline of events during an ARC task execution.

## Schema Structure

### Envelope Structure

```json
{
  "version": "arc-replay/1.0",
  "meta": {
    "task_id": "string",
    "seed": "integer",
    "grid_w": "integer",
    "grid_h": "integer", 
    "palette": ["array of color values"],
    "duration_ticks": "integer",
    "gc_threshold": "integer",
    "sha256": "string",
    "build": {
      "kernel": "string",
      "configs": "string", 
      "scripts": "string"
    }
  },
  "train_pairs": [
    {
      "in": "2D array grid",
      "out": "2D array grid"
    }
  ],
  "timeline": ["array of event objects"]
}
```

### Metadata Fields

- **version**: Must be exactly `"arc-replay/1.0"`
- **meta.task_id**: Unique identifier for the ARC task
- **meta.seed**: Random seed used for this run
- **meta.grid_w**: Grid width (typically 10)
- **meta.grid_h**: Grid height (typically 10)
- **meta.palette**: Array of color values used in the grid (colors are referenced by index)
- **meta.duration_ticks**: Total duration in ticks (equals max `t` in timeline)
- **meta.gc_threshold**: Memory garbage collection threshold
- **meta.sha256**: SHA-256 hash of the JSON file with keys sorted
- **meta.build**: Build information
  - **kernel**: Kernel version/commit hash
  - **configs**: Configuration version/hash
  - **scripts**: Script version/hash
- **train_pairs**: Optional array of input/output training examples
- **timeline**: Chronologically ordered array of events

## Event Types

All events have a monotonically increasing `t` (tick) field. The first event must be at `t=0` and must be `initGrid`.

### 1. initGrid (Required)

Initializes the working grid. Must be the first event at `t=0`.

```json
{
  "t": 0,
  "op": "initGrid",
  "grid": [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8]
  ]
}
```

### 2. gridPatch

Records sparse changes to the grid using coordinate patches.

```json
{
  "t": 150,
  "op": "gridPatch", 
  "patch": [
    [2, 3, 7],  // [x, y, colorIdx]
    [4, 1, 2],
    [0, 0, 5]
  ]
}
```

Each patch element is `[x, y, colorIdx]` where:
- `x`: Column coordinate
- `y`: Row coordinate  
- `colorIdx`: Index into `meta.palette` array

### 3. commit

Records a complete grid state when finalizing an answer.

```json
{
  "t": 500,
  "op": "commit",
  "grid": [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8]
  ],
  "result": "correct"
}
```

- **grid**: Complete 2D grid state
- **result**: Either `"correct"` or `"wrong"`

### 4. hypothesis

Records the top-k hypotheses being considered.

```json
{
  "t": 200,
  "op": "hypothesis",
  "topk": [
    {
      "prog": "rotate_90(input)",
      "mdl": 12.5,
      "cred": 0.85
    },
    {
      "prog": "flip_horizontal(input)", 
      "mdl": 15.2,
      "cred": 0.72
    }
  ]
}
```

- **prog**: Program/hypothesis as string
- **mdl**: Model description length (numeric)
- **cred**: Credibility score (0.0 to 1.0)

### 5. voi (Value of Information)

Records value-of-information scoring bars.

```json
{
  "t": 300,
  "op": "voi",
  "bars": [
    ["rotation", 0.65],
    ["symmetry", 0.42], 
    ["color_fill", 0.28],
    ["pattern_match", 0.15]
  ]
}
```

Each bar is `[label, value]` where value is typically 0.0 to 1.0.

### 6. memory

Records memory pressure and expansion statistics.

```json
{
  "t": 180,
  "op": "memory",
  "pressure": 0.73,
  "forced_expand_rate": 0.12
}
```

- **pressure**: Memory pressure (0.0 to 1.0)
- **forced_expand_rate**: Rate of forced memory expansion (0.0 to 1.0)

### 7. crm (Context Reconstruction Memory)

Records CRM operations and reasoning.

```json
{
  "t": 250,
  "op": "crm",
  "event": "expand",
  "ref": "hypothesis_chain_42",
  "reason": "insufficient_context_coverage"
}
```

- **event**: Either `"expand"` or `"collapse"`
- **ref**: Reference identifier for the memory operation
- **reason**: Human-readable reason for the operation

### 8. safety

Records safety and calibration metrics.

```json
{
  "t": 400,
  "op": "safety", 
  "dominance_margin": 0.0,
  "ece_bin": [0.05, 128]
}
```

- **dominance_margin**: Dominance margin (should be 0.0 for safe operation)
- **ece_bin**: `[expected_calibration_error, num_samples]`

## Rules and Constraints

### Color Indexing
All colors in grids are represented as indices into the `meta.palette` array, not as direct color values.

### Timing Constraints
- All events must have monotonically increasing `t` values
- First event must be at `t=0` and must be `initGrid`
- `meta.duration_ticks` must equal the maximum `t` value in the timeline

### SHA-256 Computation
The `meta.sha256` field contains the SHA-256 hash of the complete JSON file with:
- All keys sorted alphabetically
- No extra whitespace
- Consistent formatting

### Required Events
- Every trace must contain exactly one `initGrid` event at `t=0`
- All other event types are optional but recommended for complete traces

### Grid Dimensions
- Grid arrays must be exactly `meta.grid_h` rows by `meta.grid_w` columns
- All color indices must be valid indices into `meta.palette`

## Example Complete Trace

```json
{
  "version": "arc-replay/1.0",
  "meta": {
    "task_id": "007bbfb7", 
    "seed": 12345,
    "grid_w": 5,
    "grid_h": 5,
    "palette": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "duration_ticks": 450,
    "gc_threshold": 1000,
    "sha256": "a1b2c3d4e5f6789...",
    "build": {
      "kernel": "v2.1.0-abc123",
      "configs": "def456", 
      "scripts": "ghi789"
    }
  },
  "train_pairs": [
    {
      "in": [[0, 1], [2, 3]],
      "out": [[1, 0], [3, 2]]
    }
  ],
  "timeline": [
    {
      "t": 0,
      "op": "initGrid",
      "grid": [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0], 
        [0, 1, 2, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]
      ]
    },
    {
      "t": 50,
      "op": "hypothesis",
      "topk": [
        {
          "prog": "fill_center(input, 3)", 
          "mdl": 8.2,
          "cred": 0.91
        }
      ]
    },
    {
      "t": 100,
      "op": "voi",
      "bars": [
        ["center_fill", 0.82],
        ["edge_detect", 0.43]
      ]
    },
    {
      "t": 150,
      "op": "gridPatch",
      "patch": [[2, 2, 3]]
    },
    {
      "t": 200,
      "op": "memory",
      "pressure": 0.45,
      "forced_expand_rate": 0.0
    },
    {
      "t": 250,
      "op": "crm", 
      "event": "expand",
      "ref": "center_analysis",
      "reason": "exploring_fill_patterns"
    },
    {
      "t": 300,
      "op": "safety",
      "dominance_margin": 0.0,
      "ece_bin": [0.02, 64]
    },
    {
      "t": 450,
      "op": "commit",
      "grid": [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 3, 1, 0], 
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]
      ],
      "result": "correct"
    }
  ]
}
```

## Validation Rules

A valid ARC trace must satisfy:

1. **Schema Compliance**: All required fields present with correct types
2. **Version Match**: `version` field exactly `"arc-replay/1.0"`
3. **Initial Event**: First timeline event at `t=0` with `op="initGrid"`
4. **Monotonic Time**: All `t` values in timeline are monotonically increasing
5. **Duration Match**: `meta.duration_ticks` equals maximum `t` in timeline
6. **Grid Dimensions**: All grids are `meta.grid_h` × `meta.grid_w`
7. **Color Bounds**: All color indices are valid indices into `meta.palette`
8. **Hash Integrity**: Recomputed SHA-256 matches `meta.sha256`
9. **Event Structure**: All events have valid `op` values and required fields
10. **Patch Coordinates**: All patch coordinates are within grid bounds

## Implementation Notes

### File Size Optimization
- Use sparse `gridPatch` events instead of full grid commits when possible
- Consider gzip compression for storage if files exceed 500KB
- Typical trace for 10×10 grid with sparse patches should be <500KB

### Deterministic Serialization
When computing SHA-256:
1. Sort all JSON keys alphabetically at every level
2. Use consistent number formatting (no unnecessary decimals)
3. Remove all unnecessary whitespace
4. Use UTF-8 encoding

### Error Handling
Validators should provide clear error messages indicating:
- Which validation rule was violated
- The specific location in the trace (event index, field name)
- Expected vs actual values where applicable

This schema enables complete reconstruction and replay of ARC problem-solving sessions while maintaining deterministic verification through cryptographic hashing.