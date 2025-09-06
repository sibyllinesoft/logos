#!/usr/bin/env python3
"""
Generate comprehensive manifest.json for traces/showcase directory.

This script scans all JSON files in traces/showcase/, extracts metadata,
calculates file hashes, and creates a unified manifest with complete
artifact inventory for provenance tracking.
"""

import json
import hashlib
import os
import sys
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional


def calculate_file_hash(filepath: Path) -> str:
    """Calculate SHA256 hash of file contents."""
    sha256_hash = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            # Read in chunks to handle large files efficiently
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except (IOError, OSError) as e:
        print(f"Warning: Could not hash file {filepath}: {e}", file=sys.stderr)
        return "ERROR_HASHING_FILE"


def get_git_info() -> Dict[str, Optional[str]]:
    """Get git commit hash and branch info if available."""
    git_info = {"commit": None, "branch": None}
    try:
        # Get current commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            git_info["commit"] = result.stdout.strip()
        
        # Get current branch
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            git_info["branch"] = result.stdout.strip()
            
    except (subprocess.TimeoutExpired, subprocess.SubprocessError, FileNotFoundError):
        # Git not available or not a git repo
        pass
    
    return git_info


def calculate_scripts_hash() -> str:
    """Calculate hash of all Python scripts in scripts/ directory for build provenance."""
    script_files = []
    scripts_dir = Path("scripts")
    
    if scripts_dir.exists():
        # Collect all Python files in scripts directory
        for py_file in sorted(scripts_dir.glob("*.py")):
            if py_file.is_file():
                script_files.append(py_file)
    
    # Create combined hash of all scripts
    combined_hasher = hashlib.sha256()
    for script_file in script_files:
        try:
            with open(script_file, "rb") as f:
                combined_hasher.update(f.read())
        except (IOError, OSError):
            continue
    
    return combined_hasher.hexdigest()


def extract_trace_metadata(trace_path: Path) -> Optional[Dict[str, Any]]:
    """Extract metadata from a trace JSON file."""
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Validate that this is a trace file with expected structure
        if "meta" not in data:
            print(f"Warning: {trace_path.name} missing 'meta' section", file=sys.stderr)
            return None
            
        meta = data["meta"]
        
        # Extract key metadata
        trace_info = {
            "file": trace_path.name,
            "task_id": meta.get("task_id", "UNKNOWN"),
            "sha256": meta.get("sha256", "UNKNOWN"),
            "file_hash": calculate_file_hash(trace_path),
            "seed": meta.get("seed", None),
            "meta": meta.copy()  # Include full meta object
        }
        
        # Add additional derived info
        trace_info["file_size"] = trace_path.stat().st_size
        trace_info["modified_time"] = datetime.fromtimestamp(
            trace_path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
        
        return trace_info
        
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {trace_path.name}: {e}", file=sys.stderr)
        return None
    except (IOError, OSError) as e:
        print(f"Error: Could not read {trace_path.name}: {e}", file=sys.stderr)
        return None


def generate_build_info() -> Dict[str, Any]:
    """Generate comprehensive build information for provenance."""
    build_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python_version": platform.python_version(),
        "scripts_hash": calculate_scripts_hash(),
    }
    
    # Add git info if available
    git_info = get_git_info()
    if git_info["commit"] or git_info["branch"]:
        build_info["git"] = git_info
    
    return build_info


def validate_manifest_structure(manifest: Dict[str, Any]) -> List[str]:
    """Validate the generated manifest structure and return any issues."""
    issues = []
    
    # Check required top-level fields
    required_fields = ["generated_at", "build_info", "traces"]
    for field in required_fields:
        if field not in manifest:
            issues.append(f"Missing required field: {field}")
    
    # Check build_info structure
    if "build_info" in manifest:
        build_info = manifest["build_info"]
        required_build_fields = ["timestamp", "platform", "scripts_hash"]
        for field in required_build_fields:
            if field not in build_info:
                issues.append(f"Missing build_info field: {field}")
    
    # Check traces structure
    if "traces" in manifest:
        traces = manifest["traces"]
        if not isinstance(traces, list):
            issues.append("traces field must be a list")
        else:
            for i, trace in enumerate(traces):
                if not isinstance(trace, dict):
                    issues.append(f"trace[{i}] must be a dictionary")
                    continue
                
                required_trace_fields = ["file", "task_id", "sha256", "file_hash", "meta"]
                for field in required_trace_fields:
                    if field not in trace:
                        issues.append(f"trace[{i}] missing field: {field}")
    
    return issues


def main():
    """Generate manifest.json for traces/showcase directory."""
    # Set up paths
    showcase_dir = Path("traces/showcase")
    output_path = Path("manifest.json")
    
    if not showcase_dir.exists():
        print(f"Error: Directory {showcase_dir} does not exist", file=sys.stderr)
        sys.exit(1)
    
    if not showcase_dir.is_dir():
        print(f"Error: {showcase_dir} is not a directory", file=sys.stderr)
        sys.exit(1)
    
    print(f"Scanning {showcase_dir} for trace files...")
    
    # Find all JSON files in showcase directory
    json_files = list(showcase_dir.glob("*.json"))
    if not json_files:
        print(f"Warning: No JSON files found in {showcase_dir}")
    
    print(f"Found {len(json_files)} JSON files")
    
    # Extract metadata from each trace file
    traces = []
    processed_count = 0
    error_count = 0
    
    for json_file in sorted(json_files):
        print(f"Processing {json_file.name}...")
        trace_info = extract_trace_metadata(json_file)
        
        if trace_info:
            traces.append(trace_info)
            processed_count += 1
        else:
            error_count += 1
    
    print(f"Successfully processed {processed_count} traces, {error_count} errors")
    
    # Generate the manifest
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "build_info": generate_build_info(),
        "summary": {
            "total_traces": len(traces),
            "total_files_processed": len(json_files),
            "processing_errors": error_count,
        },
        "traces": traces
    }
    
    # Validate manifest structure
    validation_issues = validate_manifest_structure(manifest)
    if validation_issues:
        print("Validation issues found:", file=sys.stderr)
        for issue in validation_issues:
            print(f"  - {issue}", file=sys.stderr)
        print("Proceeding anyway...", file=sys.stderr)
    
    # Write manifest to file
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
        
        print(f"✅ Manifest generated successfully: {output_path}")
        print(f"📊 Summary:")
        print(f"   - Total traces: {len(traces)}")
        print(f"   - Build timestamp: {manifest['build_info']['timestamp']}")
        print(f"   - Scripts hash: {manifest['build_info']['scripts_hash'][:16]}...")
        
        # Show sample trace info
        if traces:
            sample = traces[0]
            print(f"   - Sample trace: {sample['task_id']} (seed={sample.get('seed', 'N/A')})")
        
    except (IOError, OSError) as e:
        print(f"Error: Could not write manifest to {output_path}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()