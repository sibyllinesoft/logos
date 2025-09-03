#!/usr/bin/env python3
"""
Epistemic Data Validation Script

Validates epistemic traces according to the hard rules specified in the V3 requirements.
"""

import json
import argparse
import sys
import glob
from pathlib import Path
import logging
from typing import Dict, Any, Set, Tuple
import math


def setup_logging(log_file: str) -> logging.Logger:
    """Setup logging to file and console."""
    logger = logging.getLogger("epistemic_validator")
    logger.setLevel(logging.INFO)

    # File handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def validate_record(
    record: Dict[str, Any], record_idx: int, filename: str, logger: logging.Logger
) -> bool:
    """
    Validate a single epistemic record according to hard rules.

    Returns True if valid, False if invalid.
    """
    errors = []

    # Required fields
    required_fields = [
        "episode_id",
        "domain",
        "state_ir",
        "epistemic_action",
        "posterior_before",
        "posterior_after",
        "voi_true",
        "cost",
        "dominance_pass",
        "metadata",
    ]

    for field in required_fields:
        if field not in record:
            errors.append(f"Missing required field: {field}")

    if errors:
        logger.error(f"{filename}:{record_idx} - Missing fields: {', '.join(errors)}")
        return False

    # Hard Rule 1: voi_true >= 0 and finite
    try:
        voi_true = float(record["voi_true"])
        if not (voi_true >= 0 and math.isfinite(voi_true)):
            errors.append(f"voi_true must be >= 0 and finite, got {voi_true}")
    except (ValueError, TypeError):
        errors.append(f"voi_true must be numeric, got {record['voi_true']}")

    # Hard Rule 2: risk_baseline >= risk_after_observe - tolerance
    tolerance = 1e-9
    try:
        risk_baseline = float(record.get("risk_baseline", 0))
        risk_after_observe = float(record.get("risk_after_observe", 0))
        if not (risk_baseline >= risk_after_observe - tolerance):
            errors.append(
                f"risk_baseline ({risk_baseline}) must be >= risk_after_observe ({risk_after_observe}) - tolerance"
            )
    except (ValueError, TypeError):
        errors.append("risk_baseline and risk_after_observe must be numeric")

    # Hard Rule 3: Dominance check - entropy must decrease
    try:
        entropy_before = float(record["posterior_before"]["entropy"])
        entropy_after = float(record["posterior_after"]["entropy"])
        if not (entropy_after <= entropy_before + tolerance):
            errors.append(
                f"posterior_after.entropy ({entropy_after}) must be <= posterior_before.entropy ({entropy_before}) + tolerance"
            )
    except (ValueError, TypeError, KeyError):
        errors.append(
            "posterior_before and posterior_after must have valid entropy fields"
        )

    # Hard Rule 4: Non-negative costs
    try:
        cost = record["cost"]
        dt_ms = float(cost.get("dt_ms", 0))
        dollars = float(cost.get("dollars", 0))
        if dt_ms < 0:
            errors.append(f"cost.dt_ms must be >= 0, got {dt_ms}")
        if dollars < 0:
            errors.append(f"cost.dollars must be >= 0, got {dollars}")
    except (ValueError, TypeError, KeyError):
        errors.append("cost must be a dict with numeric dt_ms and dollars fields")

    # Hard Rule 5: Epistemic action format
    epistemic_action = record.get("epistemic_action", "")
    valid_prefixes = ["(clarify", "(repair", "(ask-oracle"]
    if not any(epistemic_action.startswith(prefix) for prefix in valid_prefixes):
        errors.append(
            f"epistemic_action must start with one of {valid_prefixes}, got '{epistemic_action}'"
        )

    # Hard Rule 6: Grammar validation (basic S-expression check)
    for field in ["state_ir", "goal_ir"]:
        if field in record:
            ir_expr = record[field]
            if not (
                isinstance(ir_expr, str)
                and ir_expr.startswith("(")
                and ir_expr.endswith(")")
            ):
                errors.append(
                    f"{field} must be a valid S-expression starting with '(' and ending with ')'"
                )

    # Log errors if any
    if errors:
        logger.error(
            f"{filename}:{record_idx} - Validation errors: {'; '.join(errors)}"
        )
        logger.error(f"Sample record: {json.dumps(record, indent=2)[:200]}...")
        return False

    return True


def check_duplicates(records: list, filename: str, logger: logging.Logger) -> list:
    """
    Check for and remove duplicates based on (episode_id, step_index, epistemic_action).
    Note: step_index may not be present in all records, so we use a flexible approach.
    """
    seen_keys: Set[Tuple] = set()
    deduplicated = []

    for i, record in enumerate(records):
        # Create a key for duplicate detection
        episode_id = record.get("episode_id", "")
        step_index = record.get("step_index", i)  # Use record index if no step_index
        epistemic_action = record.get("epistemic_action", "")

        key = (episode_id, step_index, epistemic_action)

        if key in seen_keys:
            logger.warning(
                f"{filename}:{i} - Duplicate record with key {key}, dropping"
            )
            continue

        seen_keys.add(key)
        deduplicated.append(record)

    if len(deduplicated) != len(records):
        logger.info(
            f"{filename} - Removed {len(records) - len(deduplicated)} duplicate records"
        )

    return deduplicated


def validate_file(filepath: str, logger: logging.Logger) -> Tuple[int, int]:
    """
    Validate a single JSONL file.

    Returns (total_records, valid_records).
    """
    filename = Path(filepath).name
    logger.info(f"Validating {filepath}")

    try:
        with open(filepath, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        return 0, 0
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        return 0, 0

    records = []
    parse_errors = 0

    # Parse JSON records
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        try:
            record = json.loads(line)
            records.append(record)
        except json.JSONDecodeError as e:
            logger.error(f"{filename}:{i + 1} - JSON parse error: {e}")
            parse_errors += 1

    total_records = len(records)
    logger.info(
        f"{filename} - Parsed {total_records} records ({parse_errors} parse errors)"
    )

    if total_records == 0:
        return 0, 0

    # Remove duplicates
    records = check_duplicates(records, filename, logger)

    # Validate each record
    valid_records = 0
    for i, record in enumerate(records):
        if validate_record(record, i, filename, logger):
            valid_records += 1

    logger.info(
        f"{filename} - {valid_records}/{len(records)} records passed validation"
    )
    return total_records, valid_records


def main():
    parser = argparse.ArgumentParser(description="Validate epistemic traces")
    parser.add_argument(
        "--inputs", nargs="+", required=True, help="Input JSONL files or glob patterns"
    )
    parser.add_argument("--out", required=True, help="Output log file")
    parser.add_argument(
        "--fail_on_error",
        action="store_true",
        help="Exit with non-zero code if validation fails",
    )

    args = parser.parse_args()

    # Setup logging
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(args.out)

    # Expand glob patterns
    all_files = []
    for pattern in args.inputs:
        files = glob.glob(pattern)
        if not files:
            logger.warning(f"No files found matching pattern: {pattern}")
        all_files.extend(files)

    if not all_files:
        logger.error("No input files found")
        if args.fail_on_error:
            sys.exit(1)
        return

    logger.info(f"Validating {len(all_files)} files")

    # Validate all files
    total_records = 0
    total_valid = 0

    for filepath in all_files:
        file_total, file_valid = validate_file(filepath, logger)
        total_records += file_total
        total_valid += file_valid

    # Summary
    if total_records == 0:
        logger.error("No records found in any file")
        if args.fail_on_error:
            sys.exit(1)
    else:
        success_rate = total_valid / total_records
        logger.info(
            f"SUMMARY: {total_valid}/{total_records} records valid ({success_rate:.2%})"
        )

        if success_rate < 1.0:
            logger.warning("Some records failed validation")
            if args.fail_on_error:
                logger.error("Exiting with error due to --fail_on_error")
                sys.exit(1)
        else:
            logger.info("All records passed validation")


if __name__ == "__main__":
    main()
