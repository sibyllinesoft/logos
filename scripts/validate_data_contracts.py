#!/usr/bin/env python3
"""
Data Contract Validation CLI

Command-line interface for comprehensive data contract validation including:
- JSONL Schema validation with listwise groups
- Golden alignment verification
- Dataset versioning and integrity checks
- Integration with training pipeline validation
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simulator.data_contracts import (
    ValidationConfig,
    DataQualityAssurance,
    validate_training_data,
    DatasetVersioner,
)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Setup logging configuration."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    # Configure logging
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=numeric_level,
            format=log_format,
            handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        )
    else:
        logging.basicConfig(
            level=numeric_level,
            format=log_format,
            handlers=[logging.StreamHandler(sys.stdout)],
        )


def validate_schema_command(args) -> int:
    """Run JSONL schema validation command."""
    logger = logging.getLogger(__name__)
    logger.info("Running JSONL schema validation")

    # Build configuration
    config = ValidationConfig(
        min_candidates_per_group=args.min_candidates_per_group,
        max_missing_rate=args.max_missing_rate,
        duplicate_threshold=args.duplicate_threshold,
    )

    if args.required_fields:
        config.required_fields = set(args.required_fields)

    # Run validation
    qa_pipeline = DataQualityAssurance(config)

    # Validate each file
    all_passed = True
    all_metrics = {}

    for data_path in args.data_paths:
        logger.info(f"Validating {data_path}")
        result = qa_pipeline.schema_validator.validate_file(data_path)

        file_name = Path(data_path).name
        all_metrics[file_name] = result.metrics

        if not result.passed:
            all_passed = False
            logger.error(f"Schema validation failed for {file_name}")
            for error in result.errors:
                logger.error(f"  - {error}")
        else:
            logger.info(f"Schema validation passed for {file_name}")

        if result.warnings:
            for warning in result.warnings:
                logger.warning(f"  - {warning}")

    # Save results if output specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(
                {
                    "validation_passed": all_passed,
                    "config": {
                        "min_candidates_per_group": config.min_candidates_per_group,
                        "max_missing_rate": config.max_missing_rate,
                        "duplicate_threshold": config.duplicate_threshold,
                        "required_fields": list(config.required_fields),
                    },
                    "file_metrics": all_metrics,
                },
                f,
                indent=2,
            )

        logger.info(f"Results saved to {output_path}")

    return 0 if all_passed else 1


def validate_alignment_command(args) -> int:
    """Run golden alignment verification command."""
    logger = logging.getLogger(__name__)
    logger.info("Running golden alignment verification")

    # Build configuration
    config = ValidationConfig(
        r2_threshold=args.r2_threshold,
        kendall_tau_threshold=args.kendall_tau_threshold,
        sample_fraction=args.sample_fraction,
        ambiguity_rate_threshold=args.ambiguity_rate_threshold,
    )

    # Run verification
    qa_pipeline = DataQualityAssurance(config)
    result = qa_pipeline.alignment_verifier.verify_alignment(
        args.stored_labels, args.recomputed_labels
    )

    # Log results
    if result.passed:
        logger.info("Golden alignment verification PASSED")
        logger.info(f"R² score: {result.metrics.get('r2_score', 'N/A'):.4f}")
        logger.info(f"Kendall τ: {result.metrics.get('kendall_tau', 'N/A'):.4f}")
        logger.info(
            f"Ambiguity rate: {result.metrics.get('ambiguity_rate', 'N/A'):.3f}"
        )
    else:
        logger.error("Golden alignment verification FAILED")
        for error in result.errors:
            logger.error(f"  - {error}")

    if result.warnings:
        for warning in result.warnings:
            logger.warning(f"  - {warning}")

    # Save results if output specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(
                {
                    "validation_passed": result.passed,
                    "config": {
                        "r2_threshold": config.r2_threshold,
                        "kendall_tau_threshold": config.kendall_tau_threshold,
                        "sample_fraction": config.sample_fraction,
                        "ambiguity_rate_threshold": config.ambiguity_rate_threshold,
                    },
                    "metrics": result.metrics,
                    "errors": result.errors,
                    "warnings": result.warnings,
                },
                f,
                indent=2,
            )

        logger.info(f"Results saved to {output_path}")

    return 0 if result.passed else 1


def create_version_command(args) -> int:
    """Create dataset version manifest command."""
    logger = logging.getLogger(__name__)
    logger.info("Creating dataset version manifest")

    # Initialize versioner
    versioner = DatasetVersioner(args.data_dir)

    # Create manifest
    manifest = versioner.create_manifest(
        shard_patterns=args.shard_patterns, version=args.version
    )

    # Save manifest
    manifest_path = versioner.save_manifest(manifest)

    logger.info(f"Dataset manifest created: {manifest_path}")
    logger.info(f"Version: {manifest.version}")
    logger.info(f"Total records: {manifest.total_records}")
    logger.info(f"Shards: {len(manifest.shard_hashes)}")

    return 0


def verify_integrity_command(args) -> int:
    """Verify dataset integrity command."""
    logger = logging.getLogger(__name__)
    logger.info("Verifying dataset integrity")

    # Initialize versioner
    versioner = DatasetVersioner(args.data_dir)

    # Load manifest
    manifest = versioner.load_manifest()
    if manifest is None:
        logger.error(f"No manifest found in {args.data_dir}")
        return 1

    # Verify integrity
    result = versioner.verify_integrity(manifest)

    if result.passed:
        logger.info("Dataset integrity verification PASSED")
        logger.info(f"Verified {result.metrics.get('verified_shards', 0)} shards")
    else:
        logger.error("Dataset integrity verification FAILED")
        for error in result.errors:
            logger.error(f"  - {error}")

    if result.warnings:
        for warning in result.warnings:
            logger.warning(f"  - {warning}")

    return 0 if result.passed else 1


def full_validation_command(args) -> int:
    """Run comprehensive data quality assurance."""
    logger = logging.getLogger(__name__)
    logger.info("Running comprehensive data quality validation")

    # Build configuration
    config = ValidationConfig()

    # Apply custom thresholds if provided
    if hasattr(args, "r2_threshold") and args.r2_threshold:
        config.r2_threshold = args.r2_threshold
    if hasattr(args, "kendall_tau_threshold") and args.kendall_tau_threshold:
        config.kendall_tau_threshold = args.kendall_tau_threshold
    if hasattr(args, "max_missing_rate") and args.max_missing_rate:
        config.max_missing_rate = args.max_missing_rate

    # Run full validation pipeline
    qa_pipeline = DataQualityAssurance(config)
    result = qa_pipeline.run_full_validation(
        data_paths=args.data_paths,
        stored_labels_path=args.stored_labels,
        recomputed_labels_path=args.recomputed_labels,
        output_dir=args.output_dir,
    )

    # Summary
    if result.passed:
        logger.info("🎉 All validation checks PASSED!")
    else:
        logger.error("❌ Some validation checks FAILED")
        logger.error(f"Total errors: {len(result.errors)}")

        for error in result.errors[:10]:  # Show first 10 errors
            logger.error(f"  - {error}")

        if len(result.errors) > 10:
            logger.error(f"  ... and {len(result.errors) - 10} more errors")

    if result.warnings:
        logger.warning(f"Total warnings: {len(result.warnings)}")
        for warning in result.warnings[:5]:  # Show first 5 warnings
            logger.warning(f"  - {warning}")

    logger.info(
        f"Detailed report available at: {args.output_dir}/voi_schema_report.json"
    )

    return 0 if result.passed else 1


def training_gate_command(args) -> int:
    """Validate data before training pipeline execution."""
    logger = logging.getLogger(__name__)
    logger.info("Running training pipeline data validation gate")

    # Validate training configuration and data
    passed = validate_training_data(args.config_path, args.stage)

    if passed:
        logger.info("✅ Training data validation PASSED - pipeline can proceed")
        return 0
    else:
        logger.error("❌ Training data validation FAILED - refusing pipeline execution")
        return 1


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Data Contract Validation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Global options
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level",
    )
    parser.add_argument("--log-file", type=str, help="Write logs to file")

    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Schema validation command
    schema_parser = subparsers.add_parser(
        "validate-schema", help="Validate JSONL schema"
    )
    schema_parser.add_argument("data_paths", nargs="+", help="Paths to JSONL files")
    schema_parser.add_argument("--output", "-o", help="Output validation report JSON")
    schema_parser.add_argument(
        "--min-candidates-per-group",
        type=int,
        default=2,
        help="Minimum candidates per listwise group",
    )
    schema_parser.add_argument(
        "--max-missing-rate",
        type=float,
        default=0.01,
        help="Maximum allowed missing field rate",
    )
    schema_parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=0.01,
        help="Maximum allowed duplicate rate",
    )
    schema_parser.add_argument(
        "--required-fields",
        nargs="+",
        default=[
            "template_id",
            "instance_id",
            "action_id",
            "delta_risk",
            "cost_vector",
        ],
        help="Required fields in records",
    )

    # Alignment verification command
    alignment_parser = subparsers.add_parser(
        "validate-alignment", help="Verify golden alignment"
    )
    alignment_parser.add_argument("stored_labels", help="Path to stored labels file")
    alignment_parser.add_argument(
        "recomputed_labels", help="Path to recomputed labels file"
    )
    alignment_parser.add_argument(
        "--output", "-o", help="Output validation report JSON"
    )
    alignment_parser.add_argument(
        "--r2-threshold", type=float, default=0.97, help="Minimum R² score threshold"
    )
    alignment_parser.add_argument(
        "--kendall-tau-threshold",
        type=float,
        default=0.6,
        help="Minimum Kendall τ threshold",
    )
    alignment_parser.add_argument(
        "--sample-fraction",
        type=float,
        default=0.05,
        help="Stratified sample fraction for verification",
    )
    alignment_parser.add_argument(
        "--ambiguity-rate-threshold",
        type=float,
        default=0.05,
        help="Maximum allowed ambiguity rate",
    )

    # Version creation command
    version_parser = subparsers.add_parser(
        "create-version", help="Create dataset version"
    )
    version_parser.add_argument("shard_patterns", nargs="+", help="Shard file patterns")
    version_parser.add_argument("--data-dir", default="data", help="Data directory")
    version_parser.add_argument(
        "--version", help="Version identifier (auto-generated if not provided)"
    )

    # Integrity verification command
    integrity_parser = subparsers.add_parser(
        "verify-integrity", help="Verify dataset integrity"
    )
    integrity_parser.add_argument("--data-dir", default="data", help="Data directory")

    # Full validation command
    full_parser = subparsers.add_parser(
        "full-validation", help="Run comprehensive validation"
    )
    full_parser.add_argument("data_paths", nargs="+", help="Paths to data files")
    full_parser.add_argument("--stored-labels", help="Path to stored labels (optional)")
    full_parser.add_argument(
        "--recomputed-labels", help="Path to recomputed labels (optional)"
    )
    full_parser.add_argument(
        "--output-dir", default="artifacts/audits", help="Output directory"
    )
    full_parser.add_argument("--r2-threshold", type=float, help="R² threshold override")
    full_parser.add_argument(
        "--kendall-tau-threshold", type=float, help="Kendall τ threshold override"
    )
    full_parser.add_argument(
        "--max-missing-rate", type=float, help="Max missing rate override"
    )

    # Training gate command
    gate_parser = subparsers.add_parser(
        "training-gate", help="Validate data before training"
    )
    gate_parser.add_argument("config_path", help="Path to training config YAML")
    gate_parser.add_argument(
        "--stage", default="stage1", help="Training stage (stage1/stage2)"
    )

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Setup logging
    setup_logging(args.log_level, args.log_file)

    # Route to appropriate command
    command_map = {
        "validate-schema": validate_schema_command,
        "validate-alignment": validate_alignment_command,
        "create-version": create_version_command,
        "verify-integrity": verify_integrity_command,
        "full-validation": full_validation_command,
        "training-gate": training_gate_command,
    }

    try:
        return command_map[args.command](args)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        return 1
    except Exception as e:
        logging.getLogger(__name__).error(f"Command failed: {e}")
        if args.log_level == "DEBUG":
            import traceback

            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
