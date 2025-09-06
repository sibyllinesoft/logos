#!/usr/bin/env python3
"""
ARC Trace Validation Script

Validates ARC trace files against the arc-replay/1.0 schema.
Performs comprehensive validation including:
- Schema compliance
- Monotonic timeline validation  
- Color palette bounds checking
- Hash integrity verification
- Event structure validation

Usage:
    python scripts/validate_trace.py traces/*.json
    python scripts/validate_trace.py --verbose traces/trace1.json traces/trace2.json
    python scripts/validate_trace.py --help

Exit codes:
    0: All traces valid
    1: At least one trace invalid
    2: System error (file not found, permission denied, etc.)
"""

import argparse
import json
import hashlib
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of validating a single trace file."""
    filepath: str
    valid: bool
    errors: List[str]
    warnings: List[str]
    stats: Dict[str, Any]


class TraceValidator:
    """Comprehensive ARC trace validator based on arc-replay/1.0 schema."""
    
    REQUIRED_VERSION = "arc-replay/1.0"
    
    ALLOWED_EVENT_TYPES = {
        "initGrid", "gridPatch", "commit", "hypothesis", 
        "voi", "memory", "crm", "safety"
    }
    
    REQUIRED_META_FIELDS = {
        "task_id", "seed", "grid_w", "grid_h", "palette", 
        "duration_ticks", "gc_threshold", "sha256", "build"
    }
    
    REQUIRED_BUILD_FIELDS = {"kernel", "configs", "scripts"}
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        
    def validate_file(self, filepath: str) -> ValidationResult:
        """Validate a single trace file."""
        errors = []
        warnings = []
        stats = {}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                trace_data = json.load(f)
                
            # Collect stats
            stats = {
                "file_size_bytes": Path(filepath).stat().st_size,
                "timeline_events": len(trace_data.get("timeline", [])),
                "duration_ticks": trace_data.get("meta", {}).get("duration_ticks", 0),
                "grid_dimensions": f"{trace_data.get('meta', {}).get('grid_w', 0)}x{trace_data.get('meta', {}).get('grid_h', 0)}",
                "palette_size": len(trace_data.get("meta", {}).get("palette", []))
            }
            
            # Run all validation checks
            errors.extend(self._validate_schema_structure(trace_data))
            errors.extend(self._validate_version(trace_data))
            errors.extend(self._validate_meta_fields(trace_data))
            errors.extend(self._validate_timeline_structure(trace_data))
            errors.extend(self._validate_monotonic_time(trace_data))
            errors.extend(self._validate_init_grid(trace_data))
            errors.extend(self._validate_color_bounds(trace_data))
            errors.extend(self._validate_duration_match(trace_data))
            errors.extend(self._validate_event_types(trace_data))
            errors.extend(self._validate_event_structure(trace_data))
            errors.extend(self._validate_grid_dimensions(trace_data))
            errors.extend(self._validate_patch_coordinates(trace_data))
            
            # Hash validation (computationally expensive, do last)
            hash_errors = self._validate_sha256(trace_data, filepath)
            errors.extend(hash_errors)
            
        except FileNotFoundError:
            errors.append(f"File not found: {filepath}")
        except PermissionError:
            errors.append(f"Permission denied reading file: {filepath}")
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON: {e}")
        except Exception as e:
            errors.append(f"Unexpected error: {e}")
            
        return ValidationResult(
            filepath=filepath,
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats=stats
        )
        
    def _validate_schema_structure(self, data: Dict[str, Any]) -> List[str]:
        """Validate basic schema structure."""
        errors = []
        
        if not isinstance(data, dict):
            errors.append("Root must be a JSON object")
            return errors
            
        required_fields = {"version", "meta", "timeline"}
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")
                
        return errors
        
    def _validate_version(self, data: Dict[str, Any]) -> List[str]:
        """Validate version field."""
        errors = []
        
        version = data.get("version")
        if version != self.REQUIRED_VERSION:
            errors.append(f"Invalid version: expected '{self.REQUIRED_VERSION}', got '{version}'")
            
        return errors
        
    def _validate_meta_fields(self, data: Dict[str, Any]) -> List[str]:
        """Validate meta section fields."""
        errors = []
        
        meta = data.get("meta", {})
        if not isinstance(meta, dict):
            errors.append("meta must be an object")
            return errors
            
        # Check required meta fields
        for field in self.REQUIRED_META_FIELDS:
            if field not in meta:
                errors.append(f"Missing required meta field: {field}")
                
        # Validate build section
        build = meta.get("build", {})
        if not isinstance(build, dict):
            errors.append("meta.build must be an object")
        else:
            for field in self.REQUIRED_BUILD_FIELDS:
                if field not in build:
                    errors.append(f"Missing required build field: {field}")
                    
        # Validate field types
        if "seed" in meta and not isinstance(meta["seed"], int):
            errors.append("meta.seed must be an integer")
            
        if "grid_w" in meta and not isinstance(meta["grid_w"], int):
            errors.append("meta.grid_w must be an integer")
            
        if "grid_h" in meta and not isinstance(meta["grid_h"], int):
            errors.append("meta.grid_h must be an integer")
            
        if "duration_ticks" in meta and not isinstance(meta["duration_ticks"], int):
            errors.append("meta.duration_ticks must be an integer")
            
        if "gc_threshold" in meta and not isinstance(meta["gc_threshold"], int):
            errors.append("meta.gc_threshold must be an integer")
            
        if "palette" in meta and not isinstance(meta["palette"], list):
            errors.append("meta.palette must be an array")
            
        return errors
        
    def _validate_timeline_structure(self, data: Dict[str, Any]) -> List[str]:
        """Validate timeline structure."""
        errors = []
        
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list):
            errors.append("timeline must be an array")
            return errors
            
        if len(timeline) == 0:
            errors.append("timeline cannot be empty")
            
        return errors
        
    def _validate_monotonic_time(self, data: Dict[str, Any]) -> List[str]:
        """Validate monotonic time progression in timeline."""
        errors = []
        
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list) or len(timeline) == 0:
            return errors
            
        prev_t = None
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                errors.append(f"Event {i} is not an object")
                continue
                
            if "t" not in event:
                errors.append(f"Event {i} missing 't' field")
                continue
                
            t = event["t"]
            if not isinstance(t, int):
                errors.append(f"Event {i} 't' field must be an integer, got {type(t).__name__}")
                continue
                
            if prev_t is not None and t <= prev_t:
                errors.append(f"Event {i} time {t} not monotonically increasing (prev: {prev_t})")
                
            prev_t = t
            
        return errors
        
    def _validate_init_grid(self, data: Dict[str, Any]) -> List[str]:
        """Validate presence of initGrid at t=0."""
        errors = []
        
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list) or len(timeline) == 0:
            return errors
            
        first_event = timeline[0]
        if not isinstance(first_event, dict):
            return errors
            
        if first_event.get("t") != 0:
            errors.append("First event must be at t=0")
            
        if first_event.get("op") != "initGrid":
            errors.append("First event must be initGrid operation")
            
        if "grid" not in first_event:
            errors.append("initGrid event missing grid field")
            
        return errors
        
    def _validate_color_bounds(self, data: Dict[str, Any]) -> List[str]:
        """Validate color indices are within palette bounds."""
        errors = []
        
        meta = data.get("meta", {})
        palette = meta.get("palette", [])
        if not isinstance(palette, list):
            return errors
            
        palette_size = len(palette)
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
                
            # Check initGrid and commit grids
            if event.get("op") in ["initGrid", "commit"]:
                grid = event.get("grid", [])
                if isinstance(grid, list):
                    for row_idx, row in enumerate(grid):
                        if isinstance(row, list):
                            for col_idx, color_idx in enumerate(row):
                                if isinstance(color_idx, int):
                                    if color_idx < 0 or color_idx >= palette_size:
                                        errors.append(f"Event {i} ({event.get('op')}) grid[{row_idx}][{col_idx}] color index {color_idx} out of palette bounds (0-{palette_size-1})")
                                        
            # Check gridPatch patches
            elif event.get("op") == "gridPatch":
                patch = event.get("patch", [])
                if isinstance(patch, list):
                    for patch_idx, patch_entry in enumerate(patch):
                        if isinstance(patch_entry, list) and len(patch_entry) >= 3:
                            color_idx = patch_entry[2]
                            if isinstance(color_idx, int):
                                if color_idx < 0 or color_idx >= palette_size:
                                    errors.append(f"Event {i} (gridPatch) patch[{patch_idx}] color index {color_idx} out of palette bounds (0-{palette_size-1})")
                                    
        return errors
        
    def _validate_duration_match(self, data: Dict[str, Any]) -> List[str]:
        """Validate duration_ticks matches max t in timeline."""
        errors = []
        
        meta = data.get("meta", {})
        duration_ticks = meta.get("duration_ticks")
        
        timeline = data.get("timeline", [])
        if not isinstance(timeline, list) or len(timeline) == 0:
            return errors
            
        max_t = None
        for event in timeline:
            if isinstance(event, dict) and "t" in event and isinstance(event["t"], int):
                if max_t is None or event["t"] > max_t:
                    max_t = event["t"]
                    
        if max_t is not None and duration_ticks != max_t:
            errors.append(f"meta.duration_ticks ({duration_ticks}) does not match max timeline t ({max_t})")
            
        return errors
        
    def _validate_event_types(self, data: Dict[str, Any]) -> List[str]:
        """Validate only allowed event types are used."""
        errors = []
        
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
                
            op = event.get("op")
            if op not in self.ALLOWED_EVENT_TYPES:
                errors.append(f"Event {i} has invalid operation type: '{op}' (allowed: {', '.join(sorted(self.ALLOWED_EVENT_TYPES))})")
                
        return errors
        
    def _validate_event_structure(self, data: Dict[str, Any]) -> List[str]:
        """Validate event-specific field requirements."""
        errors = []
        
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
                
            op = event.get("op")
            
            # All events need t and op
            if "t" not in event:
                errors.append(f"Event {i} missing 't' field")
            if "op" not in event:
                errors.append(f"Event {i} missing 'op' field")
                
            # Event-specific validations
            if op == "initGrid":
                if "grid" not in event:
                    errors.append(f"Event {i} (initGrid) missing 'grid' field")
                    
            elif op == "gridPatch":
                if "patch" not in event:
                    errors.append(f"Event {i} (gridPatch) missing 'patch' field")
                else:
                    patch = event["patch"]
                    if not isinstance(patch, list):
                        errors.append(f"Event {i} (gridPatch) 'patch' must be an array")
                    else:
                        for j, entry in enumerate(patch):
                            if not isinstance(entry, list) or len(entry) != 3:
                                errors.append(f"Event {i} (gridPatch) patch[{j}] must be [x, y, colorIdx]")
                                
            elif op == "commit":
                required_fields = ["grid", "result"]
                for field in required_fields:
                    if field not in event:
                        errors.append(f"Event {i} (commit) missing '{field}' field")
                if "result" in event and event["result"] not in ["correct", "wrong"]:
                    errors.append(f"Event {i} (commit) result must be 'correct' or 'wrong'")
                    
            elif op == "hypothesis":
                if "topk" not in event:
                    errors.append(f"Event {i} (hypothesis) missing 'topk' field")
                else:
                    topk = event["topk"]
                    if not isinstance(topk, list):
                        errors.append(f"Event {i} (hypothesis) 'topk' must be an array")
                    else:
                        for j, hyp in enumerate(topk):
                            if isinstance(hyp, dict):
                                req_fields = ["prog", "mdl", "cred"]
                                for field in req_fields:
                                    if field not in hyp:
                                        errors.append(f"Event {i} (hypothesis) topk[{j}] missing '{field}' field")
                                if "cred" in hyp:
                                    cred = hyp["cred"]
                                    if isinstance(cred, (int, float)) and not (0.0 <= cred <= 1.0):
                                        errors.append(f"Event {i} (hypothesis) topk[{j}] cred must be in [0.0, 1.0]")
                                        
            elif op == "voi":
                if "bars" not in event:
                    errors.append(f"Event {i} (voi) missing 'bars' field")
                else:
                    bars = event["bars"]
                    if not isinstance(bars, list):
                        errors.append(f"Event {i} (voi) 'bars' must be an array")
                    else:
                        for j, bar in enumerate(bars):
                            if not isinstance(bar, list) or len(bar) != 2:
                                errors.append(f"Event {i} (voi) bars[{j}] must be [label, value]")
                                
            elif op == "memory":
                required_fields = ["pressure", "forced_expand_rate"]
                for field in required_fields:
                    if field not in event:
                        errors.append(f"Event {i} (memory) missing '{field}' field")
                        
            elif op == "crm":
                required_fields = ["event", "ref", "reason"]
                for field in required_fields:
                    if field not in event:
                        errors.append(f"Event {i} (crm) missing '{field}' field")
                if "event" in event and event["event"] not in ["expand", "collapse"]:
                    errors.append(f"Event {i} (crm) event must be 'expand' or 'collapse'")
                    
            elif op == "safety":
                required_fields = ["dominance_margin", "ece_bin"]
                for field in required_fields:
                    if field not in event:
                        errors.append(f"Event {i} (safety) missing '{field}' field")
                if "ece_bin" in event:
                    ece_bin = event["ece_bin"]
                    if not isinstance(ece_bin, list) or len(ece_bin) != 2:
                        errors.append(f"Event {i} (safety) ece_bin must be [error, num_samples]")
                        
        return errors
        
    def _validate_grid_dimensions(self, data: Dict[str, Any]) -> List[str]:
        """Validate grid dimensions match meta fields."""
        errors = []
        
        meta = data.get("meta", {})
        expected_w = meta.get("grid_w")
        expected_h = meta.get("grid_h")
        
        if not isinstance(expected_w, int) or not isinstance(expected_h, int):
            return errors
            
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
                
            if event.get("op") in ["initGrid", "commit"]:
                grid = event.get("grid", [])
                if isinstance(grid, list):
                    if len(grid) != expected_h:
                        errors.append(f"Event {i} ({event.get('op')}) grid has {len(grid)} rows, expected {expected_h}")
                    else:
                        for row_idx, row in enumerate(grid):
                            if isinstance(row, list) and len(row) != expected_w:
                                errors.append(f"Event {i} ({event.get('op')}) grid row {row_idx} has {len(row)} columns, expected {expected_w}")
                                
        return errors
        
    def _validate_patch_coordinates(self, data: Dict[str, Any]) -> List[str]:
        """Validate patch coordinates are within grid bounds."""
        errors = []
        
        meta = data.get("meta", {})
        grid_w = meta.get("grid_w")
        grid_h = meta.get("grid_h")
        
        if not isinstance(grid_w, int) or not isinstance(grid_h, int):
            return errors
            
        timeline = data.get("timeline", [])
        
        for i, event in enumerate(timeline):
            if not isinstance(event, dict):
                continue
                
            if event.get("op") == "gridPatch":
                patch = event.get("patch", [])
                if isinstance(patch, list):
                    for j, entry in enumerate(patch):
                        if isinstance(entry, list) and len(entry) >= 3:
                            x, y = entry[0], entry[1]
                            if isinstance(x, int) and isinstance(y, int):
                                if not (0 <= x < grid_w):
                                    errors.append(f"Event {i} (gridPatch) patch[{j}] x coordinate {x} out of bounds (0-{grid_w-1})")
                                if not (0 <= y < grid_h):
                                    errors.append(f"Event {i} (gridPatch) patch[{j}] y coordinate {y} out of bounds (0-{grid_h-1})")
                                    
        return errors
        
    def _validate_sha256(self, data: Dict[str, Any], filepath: str) -> List[str]:
        """Validate SHA-256 hash matches computed hash."""
        errors = []
        
        meta = data.get("meta", {})
        stored_hash = meta.get("sha256")
        
        if not isinstance(stored_hash, str):
            errors.append("meta.sha256 must be a string")
            return errors
            
        try:
            # Recompute hash with sorted keys
            computed_hash = self._compute_canonical_hash(data)
            
            if stored_hash != computed_hash:
                errors.append(f"SHA-256 hash mismatch: stored='{stored_hash}', computed='{computed_hash}'")
                
        except Exception as e:
            errors.append(f"Error computing SHA-256 hash: {e}")
            
        return errors
        
    def _compute_canonical_hash(self, data: Dict[str, Any]) -> str:
        """Compute canonical SHA-256 hash with sorted keys."""
        # Create a copy without the hash field for computation
        data_copy = dict(data)
        if "meta" in data_copy and isinstance(data_copy["meta"], dict):
            meta_copy = dict(data_copy["meta"])
            meta_copy.pop("sha256", None)  # Remove hash field for computation
            data_copy["meta"] = meta_copy
            
        # Serialize with sorted keys and no extra whitespace
        json_str = json.dumps(data_copy, sort_keys=True, separators=(',', ':'))
        
        # Compute hash
        return hashlib.sha256(json_str.encode('utf-8')).hexdigest()


def main():
    """Main entry point for the validation script."""
    parser = argparse.ArgumentParser(
        description="Validate ARC trace files against arc-replay/1.0 schema",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/validate_trace.py traces/*.json
    python scripts/validate_trace.py --verbose traces/task1_42_run1.json
    python scripts/validate_trace.py --summary-only traces/showcase/*.json

Exit codes:
    0: All traces valid
    1: At least one trace invalid  
    2: System error (file not found, etc.)
        """
    )
    
    parser.add_argument(
        "files", 
        nargs="+", 
        help="Trace files to validate"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed validation info and statistics"
    )
    
    parser.add_argument(
        "--summary-only", "-s",
        action="store_true", 
        help="Show only summary statistics, no detailed errors"
    )
    
    args = parser.parse_args()
    
    validator = TraceValidator(verbose=args.verbose)
    results = []
    
    # Validate all files
    for filepath in args.files:
        result = validator.validate_file(filepath)
        results.append(result)
        
        # Print per-file results unless summary-only
        if not args.summary_only:
            print(f"\n{'='*60}")
            print(f"Validating: {result.filepath}")
            print(f"{'='*60}")
            
            if result.valid:
                print("✅ VALID")
            else:
                print("❌ INVALID")
                
            # Show errors
            if result.errors:
                print(f"\n{len(result.errors)} Error(s):")
                for i, error in enumerate(result.errors, 1):
                    print(f"  {i}. {error}")
                    
            # Show warnings  
            if result.warnings:
                print(f"\n{len(result.warnings)} Warning(s):")
                for i, warning in enumerate(result.warnings, 1):
                    print(f"  {i}. {warning}")
                    
            # Show stats in verbose mode
            if args.verbose and result.stats:
                print(f"\nStatistics:")
                for key, value in result.stats.items():
                    print(f"  {key}: {value}")
                    
    # Print summary
    valid_count = sum(1 for r in results if r.valid)
    total_count = len(results)
    
    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"Files processed: {total_count}")
    print(f"Valid: {valid_count}")
    print(f"Invalid: {total_count - valid_count}")
    
    if args.verbose or args.summary_only:
        # Show aggregate statistics
        total_errors = sum(len(r.errors) for r in results)
        total_warnings = sum(len(r.warnings) for r in results)
        
        print(f"Total errors: {total_errors}")
        print(f"Total warnings: {total_warnings}")
        
        if results:
            avg_file_size = sum(r.stats.get("file_size_bytes", 0) for r in results) / len(results)
            avg_events = sum(r.stats.get("timeline_events", 0) for r in results) / len(results)
            
            print(f"Average file size: {avg_file_size:.0f} bytes")
            print(f"Average events per trace: {avg_events:.1f}")
    
    # Exit with appropriate code
    if valid_count == total_count:
        print("\n🎉 All traces are valid!")
        sys.exit(0)
    else:
        print(f"\n⚠️  {total_count - valid_count} trace(s) failed validation")
        sys.exit(1)


if __name__ == "__main__":
    main()