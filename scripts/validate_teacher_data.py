#!/usr/bin/env python3
"""
LRM Teacher Data Validation Script

Validates JSONL files with per-step teacher data according to the exact schema
specified in the TODO.md document.

Usage:
    python scripts/validate_teacher_data.py \
        --inputs data/teacher_traces/*.jsonl \
        --out logs/data_filter.log \
        --fail_on_error
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any
import re
import uuid


def setup_logging(log_file: Path) -> logging.Logger:
    """Setup logging to file and console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("validate_teacher_data")
    logger.setLevel(logging.INFO)

    # Clear any existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # File handler
    file_handler = logging.FileHandler(log_file)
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


def is_valid_uuid_or_hash(episode_id: str) -> bool:
    """Check if episode_id is a valid UUIDv4 or stable hash."""
    if not episode_id:
        return False

    # Try UUIDv4
    try:
        uuid_obj = uuid.UUID(episode_id, version=4)
        return str(uuid_obj) == episode_id
    except ValueError:
        pass

    # Check for stable hash pattern (alphanumeric with optional hyphens/underscores)
    if re.match(r"^[a-zA-Z0-9_-]+$", episode_id):
        return True

    return False


def is_valid_action_sexp(action: str) -> bool:
    """Check if action is a valid S-expression starting with (act."""
    if not isinstance(action, str):
        return False

    action = action.strip()
    if not action.startswith("(act"):
        return False

    # Basic S-expression validation - balanced parentheses
    paren_count = 0
    for char in action:
        if char == "(":
            paren_count += 1
        elif char == ")":
            paren_count -= 1
            if paren_count < 0:
                return False

    return paren_count == 0


def is_valid_ir_sexp(ir: str, expected_prefix: str) -> bool:
    """Check if IR is a valid S-expression with expected prefix."""
    if not isinstance(ir, str):
        return False

    ir = ir.strip()
    if not ir.startswith(expected_prefix):
        return False

    # Basic S-expression validation - balanced parentheses
    paren_count = 0
    for char in ir:
        if char == "(":
            paren_count += 1
        elif char == ")":
            paren_count -= 1
            if paren_count < 0:
                return False

    return paren_count == 0


def validate_record(
    record: Dict[str, Any], line_num: int, logger: logging.Logger
) -> bool:
    """Validate a single JSONL record according to the schema."""
    errors = []

    # Required fields check
    required_fields = {
        "episode_id",
        "domain",
        "complexity",
        "state_ir",
        "goal_ir",
        "action",
        "risk_before",
        "risk_after",
        "delta_risk",
        "is_terminal",
        "metadata",
    }

    missing_fields = required_fields - set(record.keys())
    if missing_fields:
        errors.append(f"Missing required fields: {missing_fields}")

    # episode_id validation
    if "episode_id" in record:
        if not is_valid_uuid_or_hash(record["episode_id"]):
            errors.append(f"Invalid episode_id format: {record['episode_id']}")

    # domain validation
    if "domain" in record:
        if record["domain"] not in ["hanoi", "blocks", "arith"]:
            errors.append(f"Invalid domain: {record['domain']}")

    # complexity validation
    if "complexity" in record:
        if not isinstance(record["complexity"], int) or record["complexity"] < 1:
            errors.append(f"Invalid complexity: {record['complexity']}")

    # state_ir validation
    if "state_ir" in record:
        if not is_valid_ir_sexp(record["state_ir"], "(state"):
            errors.append(f"Invalid state_ir format: {record['state_ir'][:50]}...")

    # goal_ir validation
    if "goal_ir" in record:
        if not is_valid_ir_sexp(record["goal_ir"], "(goal"):
            errors.append(f"Invalid goal_ir format: {record['goal_ir'][:50]}...")

    # action validation
    if "action" in record:
        if not is_valid_action_sexp(record["action"]):
            errors.append(f"Invalid action format: {record['action']}")

    # risk values validation
    if "risk_before" in record:
        if not isinstance(record["risk_before"], (int, float)) or not (
            0 <= record["risk_before"] <= 1
        ):
            errors.append(f"Invalid risk_before: {record['risk_before']}")

    if "risk_after" in record:
        if not isinstance(record["risk_after"], (int, float)) or not (
            0 <= record["risk_after"] <= 1
        ):
            errors.append(f"Invalid risk_after: {record['risk_after']}")

    if "delta_risk" in record:
        if not isinstance(record["delta_risk"], (int, float)):
            errors.append(f"Invalid delta_risk type: {record['delta_risk']}")

    # Hard validation rules
    if all(field in record for field in ["risk_before", "risk_after", "delta_risk"]):
        expected_delta = record["risk_before"] - record["risk_after"]
        if abs(record["delta_risk"] - expected_delta) > 1e-6:
            errors.append(
                f"delta_risk validation failed: {record['delta_risk']} != {expected_delta}"
            )

        if record["delta_risk"] < 0:
            errors.append(f"delta_risk must be >= 0: {record['delta_risk']}")

    # Terminal state validation
    if "is_terminal" in record and "risk_after" in record:
        if record["is_terminal"] and abs(record["risk_after"]) > 1e-6:
            errors.append(
                f"Terminal state must have risk_after == 0.0: {record['risk_after']}"
            )

    # is_terminal type validation
    if "is_terminal" in record:
        if not isinstance(record["is_terminal"], bool):
            errors.append(f"is_terminal must be boolean: {record['is_terminal']}")

    # metadata validation
    if "metadata" in record:
        if not isinstance(record["metadata"], dict):
            errors.append("metadata must be a dictionary")
        else:
            metadata = record["metadata"]
            required_meta_fields = {
                "optimal_length",
                "teacher_solver",
                "wit",
                "step_index",
                "total_steps",
                "seed",
            }
            missing_meta = required_meta_fields - set(metadata.keys())
            if missing_meta:
                errors.append(f"Missing metadata fields: {missing_meta}")

            # Validate teacher_solver
            if "teacher_solver" in metadata:
                valid_solvers = ["hanoi_opt", "blocks_astar", "arith_eval"]
                if metadata["teacher_solver"] not in valid_solvers:
                    errors.append(
                        f"Invalid teacher_solver: {metadata['teacher_solver']}"
                    )

            # Validate wit (sha256 pattern)
            if "wit" in metadata:
                if not re.match(r"^sha256-[a-fA-F0-9]{64}$", metadata["wit"]):
                    errors.append(f"Invalid wit format: {metadata['wit']}")

            # Validate numeric fields
            for field in ["optimal_length", "step_index", "total_steps", "seed"]:
                if field in metadata:
                    if not isinstance(metadata[field], int) or metadata[field] < 0:
                        errors.append(f"Invalid {field}: {metadata[field]}")

    if errors:
        for error in errors:
            logger.error(f"Line {line_num}: {error}")
        return False

    return True


def validate_file(
    file_path: Path, logger: logging.Logger, fail_on_error: bool
) -> tuple[int, int]:
    """Validate a single JSONL file."""
    logger.info(f"Validating file: {file_path}")

    total_records = 0
    valid_records = 0

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                total_records += 1

                try:
                    record = json.loads(line)
                    if validate_record(record, line_num, logger):
                        valid_records += 1
                    elif fail_on_error:
                        logger.error(
                            f"Validation failed on line {line_num}, exiting due to --fail_on_error"
                        )
                        sys.exit(1)

                except json.JSONDecodeError as e:
                    logger.error(f"Line {line_num}: JSON parse error: {e}")
                    if fail_on_error:
                        sys.exit(1)

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        if fail_on_error:
            sys.exit(1)
        return 0, 0

    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        if fail_on_error:
            sys.exit(1)
        return 0, 0

    logger.info(f"File {file_path}: {valid_records}/{total_records} valid records")
    return total_records, valid_records


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Validate teacher data JSONL files")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input JSONL files (supports glob patterns)",
    )
    parser.add_argument("--out", required=True, help="Output log file")
    parser.add_argument(
        "--fail_on_error",
        action="store_true",
        help="Exit with non-zero code on first validation error",
    )

    args = parser.parse_args()

    # Setup logging
    log_file = Path(args.out)
    logger = setup_logging(log_file)

    logger.info("Starting teacher data validation")
    logger.info(f"Input files: {args.inputs}")
    logger.info(f"Fail on error: {args.fail_on_error}")

    total_files = 0
    total_records = 0
    total_valid_records = 0

    # Process each input file/pattern
    from glob import glob

    all_files = []
    for pattern in args.inputs:
        matched_files = glob(pattern)
        if not matched_files:
            logger.warning(f"No files found matching pattern: {pattern}")
        all_files.extend(matched_files)

    if not all_files:
        logger.error("No input files found")
        sys.exit(1)

    for file_path in all_files:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.warning(f"File does not exist: {file_path}")
            continue

        total_files += 1
        file_total, file_valid = validate_file(file_path, logger, args.fail_on_error)
        total_records += file_total
        total_valid_records += file_valid

    # Summary
    logger.info("=" * 50)
    logger.info("Validation complete")
    logger.info(f"Files processed: {total_files}")
    logger.info(f"Total records: {total_records}")
    logger.info(f"Valid records: {total_valid_records}")
    logger.info(f"Invalid records: {total_records - total_valid_records}")

    if total_valid_records == total_records:
        logger.info("✅ All records passed validation")
    else:
        logger.warning(
            f"❌ {total_records - total_valid_records} records failed validation"
        )
        if args.fail_on_error:
            sys.exit(1)


if __name__ == "__main__":
    main()
