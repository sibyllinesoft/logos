#!/usr/bin/env python3
"""
Schema Compatibility Check Script

Validates that epistemic traces have the expected schema fields for V3 training.
"""

import json
import argparse
import sys
import glob
from pathlib import Path
from typing import Set, List, Dict, Any


def check_record_fields(
    record: Dict[str, Any], expected_fields: Set[str], filename: str, record_idx: int
) -> List[str]:
    """Check if a record has all expected fields."""
    missing_fields = []
    record_fields = set(record.keys())

    for field in expected_fields:
        if field not in record_fields:
            missing_fields.append(field)

    return missing_fields


def check_file_schema(filepath: str, expected_fields: Set[str]) -> bool:
    """Check schema compatibility for a single file."""
    filename = Path(filepath).name
    print(f"Checking schema compatibility: {filename}")

    try:
        with open(filepath, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"ERROR: File not found: {filepath}")
        return False
    except Exception as e:
        print(f"ERROR: Failed to read {filepath}: {e}")
        return False

    if not lines:
        print(f"WARNING: {filename} is empty")
        return True

    total_records = 0
    compatible_records = 0
    error_samples = []

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        try:
            record = json.loads(line)
            total_records += 1

            missing_fields = check_record_fields(record, expected_fields, filename, i)

            if missing_fields:
                error_msg = f"Line {i + 1}: Missing fields: {', '.join(missing_fields)}"
                print(f"  ERROR: {error_msg}")

                if len(error_samples) < 3:  # Keep only first 3 samples
                    error_samples.append(
                        {
                            "line": i + 1,
                            "missing": missing_fields,
                            "sample": str(record)[:200] + "..."
                            if len(str(record)) > 200
                            else str(record),
                        }
                    )
            else:
                compatible_records += 1

        except json.JSONDecodeError as e:
            print(f"  ERROR: Line {i + 1}: JSON parse error: {e}")
            continue

    if total_records == 0:
        print(f"  No valid JSON records found in {filename}")
        return False

    success_rate = compatible_records / total_records
    print(
        f"  Result: {compatible_records}/{total_records} records have all expected fields ({success_rate:.2%})"
    )

    # Print error samples
    if error_samples:
        print("  Error samples:")
        for sample in error_samples:
            print(f"    Line {sample['line']}: Missing {sample['missing']}")
            print(f"      Sample: {sample['sample']}")

    return success_rate == 1.0


def main():
    parser = argparse.ArgumentParser(
        description="Check schema compatibility of epistemic traces"
    )
    parser.add_argument(
        "--epistemic",
        nargs="+",
        required=True,
        help="Epistemic trace files or glob patterns",
    )
    parser.add_argument(
        "--expect-fields",
        required=True,
        help="Comma-separated list of expected field names",
    )

    args = parser.parse_args()

    # Parse expected fields
    expected_fields = set(field.strip() for field in args.expect_fields.split(","))
    print(
        f"Expected fields ({len(expected_fields)}): {', '.join(sorted(expected_fields))}"
    )
    print()

    # Expand glob patterns
    all_files = []
    for pattern in args.epistemic:
        files = glob.glob(pattern)
        if not files:
            print(f"WARNING: No files found matching pattern: {pattern}")
        all_files.extend(files)

    if not all_files:
        print("ERROR: No input files found")
        sys.exit(1)

    print(f"Checking {len(all_files)} files for schema compatibility...")
    print()

    # Check each file
    all_compatible = True

    for filepath in all_files:
        is_compatible = check_file_schema(filepath, expected_fields)
        if not is_compatible:
            all_compatible = False
        print()

    # Summary
    if all_compatible:
        print("✅ SCHEMA COMPATIBILITY CHECK PASSED")
        print("All files have the expected schema fields.")
    else:
        print("❌ SCHEMA COMPATIBILITY CHECK FAILED")
        print("Some files are missing required fields.")
        sys.exit(1)


if __name__ == "__main__":
    main()
