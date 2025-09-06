#!/usr/bin/env python3
"""
Data Contract Validation System for LRM V5 + Production Episode Collection

Implements comprehensive data/label contract validation including:
- JSONL Schema Validator with listwise group validation
- Golden Alignment Verification with statistical validation
- Dataset Versioning with SHA256 content hashing
- Data Quality Assurance pipeline
- Production Episode Schema Validation with Evidence Gates
- Freshness, Completeness, and Idempotency Monitoring
"""

import json
import hashlib
import logging
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union, Set
from datetime import datetime
from scipy import stats
from sklearn.metrics import r2_score
from jsonschema import validate, ValidationError

logger = logging.getLogger(__name__)


# ============================================================================
# Data Structure Definitions
# ============================================================================


@dataclass
class ValidationConfig:
    """Configuration for data contract validation."""

    # JSONL Schema Validation
    min_candidates_per_group: int = 2
    required_fields: Set[str] = None
    max_missing_rate: float = 0.01  # 1% max missing values

    # Golden Alignment Verification
    r2_threshold: float = 0.97
    kendall_tau_threshold: float = 0.6
    sample_fraction: float = 0.05  # 5% stratified sample
    ambiguity_rate_threshold: float = 0.05  # 5% max ambiguous

    # Data Quality Thresholds
    outlier_z_threshold: float = 3.5
    duplicate_threshold: float = 0.01  # 1% max duplicates

    def __post_init__(self):
        if self.required_fields is None:
            self.required_fields = {
                "template_id",
                "instance_id",
                "action_id",
                "delta_risk",
                "cost_vector",
            }


@dataclass
class ValidationResult:
    """Result of a validation operation."""

    passed: bool
    errors: List[str]
    warnings: List[str]
    metrics: Dict[str, Any]
    timestamp: str

    def __post_init__(self):
        if not hasattr(self, "timestamp"):
            self.timestamp = datetime.utcnow().isoformat() + "Z"


@dataclass
class SchemaValidationReport:
    """Detailed schema validation report."""

    total_records: int
    valid_records: int
    invalid_records: int
    parse_errors: int
    schema_violations: int
    listwise_groups: int
    singleton_groups: int
    missing_field_counts: Dict[str, int]
    feature_presence_stats: Dict[str, float]
    duplicate_count: int


@dataclass
class AlignmentValidationReport:
    """Golden alignment verification report."""

    sample_size: int
    r2_score: float
    kendall_tau: float
    ambiguity_rate: float
    template_statistics: Dict[str, Dict[str, float]]
    outlier_count: int
    validation_passed: bool


@dataclass
class DatasetManifest:
    """Dataset versioning manifest."""

    version: str
    created_at: str
    shard_hashes: Dict[str, str]  # shard_name -> SHA256
    total_records: int
    validation_results: Dict[str, Any]
    config_hash: str


# ============================================================================
# JSONL Schema Validator
# ============================================================================


class JSONLSchemaValidator:
    """
    Validates JSONL data against schema requirements with listwise group validation.
    Enforces ≥2 candidates per group, required field presence, and data quality gates.
    """

    # JSON Schema for individual records
    RECORD_SCHEMA = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": [
            "template_id",
            "instance_id",
            "action_id",
            "delta_risk",
            "cost_vector",
        ],
        "properties": {
            "template_id": {
                "type": "string",
                "minLength": 1,
                "description": "Template identifier",
            },
            "instance_id": {
                "type": "string",
                "minLength": 1,
                "description": "Instance identifier",
            },
            "action_id": {
                "type": "string",
                "minLength": 1,
                "description": "Action identifier",
            },
            "delta_risk": {"type": "number", "description": "Risk delta value"},
            "cost_vector": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 1,
                "description": "Cost vector values",
            },
            "voi_true": {
                "type": ["number", "null"],
                "description": "True VOI value (optional)",
            },
            "features": {"type": "object", "description": "Feature values (optional)"},
        },
        "additionalProperties": True,
    }

    def __init__(self, config: ValidationConfig):
        self.config = config

    def validate_file(self, filepath: Union[str, Path]) -> ValidationResult:
        """Validate a single JSONL file."""
        filepath = Path(filepath)

        if not filepath.exists():
            return ValidationResult(
                passed=False,
                errors=[f"File not found: {filepath}"],
                warnings=[],
                metrics={},
            )

        logger.info(f"Validating JSONL file: {filepath}")

        # Parse and validate records
        records = []
        parse_errors = []
        schema_violations = []

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        record = json.loads(line)

                        # Validate against schema
                        try:
                            validate(instance=record, schema=self.RECORD_SCHEMA)
                            records.append(record)
                        except ValidationError as e:
                            schema_violations.append(f"Line {line_num}: {e.message}")

                    except json.JSONDecodeError as e:
                        parse_errors.append(f"Line {line_num}: JSON decode error - {e}")

        except Exception as e:
            return ValidationResult(
                passed=False,
                errors=[f"Failed to read file: {e}"],
                warnings=[],
                metrics={},
            )

        # Validate listwise groups and data quality
        report = self._validate_records(records, parse_errors, schema_violations)

        # Generate result
        errors = []
        warnings = []

        if parse_errors:
            errors.extend(parse_errors)
        if schema_violations:
            errors.extend(schema_violations)

        # Check listwise group requirement
        if report.singleton_groups > 0:
            errors.append(
                f"Found {report.singleton_groups} singleton groups (require ≥2 candidates per group)"
            )

        # Check missing field rates
        for field, count in report.missing_field_counts.items():
            rate = count / max(report.total_records, 1)
            if rate > self.config.max_missing_rate:
                errors.append(
                    f"Field '{field}' missing rate {rate:.3f} exceeds threshold {self.config.max_missing_rate}"
                )

        # Check duplicate rate
        duplicate_rate = report.duplicate_count / max(report.total_records, 1)
        if duplicate_rate > self.config.duplicate_threshold:
            errors.append(
                f"Duplicate rate {duplicate_rate:.3f} exceeds threshold {self.config.duplicate_threshold}"
            )

        return ValidationResult(
            passed=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metrics=asdict(report),
        )

    def _validate_records(
        self, records: List[Dict], parse_errors: List[str], schema_violations: List[str]
    ) -> SchemaValidationReport:
        """Validate parsed records for listwise groups and data quality."""

        if not records:
            return SchemaValidationReport(
                total_records=0,
                valid_records=0,
                invalid_records=len(parse_errors) + len(schema_violations),
                parse_errors=len(parse_errors),
                schema_violations=len(schema_violations),
                listwise_groups=0,
                singleton_groups=0,
                missing_field_counts={},
                feature_presence_stats={},
                duplicate_count=0,
            )

        # Group records by (template_id, instance_id)
        groups = {}
        for record in records:
            group_key = (record.get("template_id", ""), record.get("instance_id", ""))
            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(record)

        # Count listwise vs singleton groups
        listwise_groups = sum(
            1
            for group in groups.values()
            if len(group) >= self.config.min_candidates_per_group
        )
        singleton_groups = sum(
            1
            for group in groups.values()
            if len(group) < self.config.min_candidates_per_group
        )

        # Calculate missing field statistics
        missing_field_counts = {}
        for field in self.config.required_fields:
            missing_count = sum(
                1
                for record in records
                if field not in record
                or record[field] is None
                or (isinstance(record[field], float) and np.isnan(record[field]))
            )
            missing_field_counts[field] = missing_count

        # Calculate feature presence statistics
        feature_presence_stats = {}
        feature_records = [r for r in records if "features" in r and r["features"]]
        if feature_records:
            all_features = set()
            for record in feature_records:
                all_features.update(record["features"].keys())

            for feature in all_features:
                present_count = sum(
                    1
                    for record in feature_records
                    if feature in record["features"]
                    and record["features"][feature] is not None
                )
                feature_presence_stats[feature] = present_count / len(feature_records)

        # Detect duplicates (based on key fields)
        seen_keys = set()
        duplicate_count = 0
        for record in records:
            key = (
                record.get("template_id", ""),
                record.get("instance_id", ""),
                record.get("action_id", ""),
            )
            if key in seen_keys:
                duplicate_count += 1
            else:
                seen_keys.add(key)

        return SchemaValidationReport(
            total_records=len(records) + len(parse_errors) + len(schema_violations),
            valid_records=len(records),
            invalid_records=len(parse_errors) + len(schema_violations),
            parse_errors=len(parse_errors),
            schema_violations=len(schema_violations),
            listwise_groups=listwise_groups,
            singleton_groups=singleton_groups,
            missing_field_counts=missing_field_counts,
            feature_presence_stats=feature_presence_stats,
            duplicate_count=duplicate_count,
        )


# ============================================================================
# Golden Alignment Verification
# ============================================================================


class GoldenAlignmentVerifier:
    """
    Verifies golden alignment between stored labels and recomputed values.
    Implements statistical validation with R² ≥0.97, Kendall τ ≥0.6 per template.
    """

    def __init__(self, config: ValidationConfig):
        self.config = config

    def verify_alignment(
        self,
        stored_labels_path: Union[str, Path],
        recomputed_labels_path: Union[str, Path],
    ) -> ValidationResult:
        """Verify alignment between stored and recomputed labels."""

        logger.info("Starting golden alignment verification")

        try:
            # Load labels
            stored_labels = self._load_labels(stored_labels_path, "stored")
            recomputed_labels = self._load_labels(recomputed_labels_path, "recomputed")

            if not stored_labels or not recomputed_labels:
                return ValidationResult(
                    passed=False,
                    errors=["Failed to load labels for comparison"],
                    warnings=[],
                    metrics={},
                )

            # Create stratified sample for verification
            sample_data = self._create_stratified_sample(
                stored_labels, recomputed_labels
            )

            # Perform statistical validation
            report = self._validate_alignment(sample_data)

            # Generate result
            errors = []
            warnings = []

            if report.r2_score < self.config.r2_threshold:
                errors.append(
                    f"R² score {report.r2_score:.4f} below threshold {self.config.r2_threshold}"
                )

            if report.kendall_tau < self.config.kendall_tau_threshold:
                errors.append(
                    f"Kendall τ {report.kendall_tau:.4f} below threshold {self.config.kendall_tau_threshold}"
                )

            if report.ambiguity_rate > self.config.ambiguity_rate_threshold:
                errors.append(
                    f"Ambiguity rate {report.ambiguity_rate:.3f} exceeds threshold {self.config.ambiguity_rate_threshold}"
                )

            # Check per-template statistics
            for template_id, template_stats in report.template_statistics.items():
                if template_stats["r2"] < self.config.r2_threshold:
                    warnings.append(
                        f"Template {template_id} R² {template_stats['r2']:.4f} below threshold"
                    )
                if template_stats["kendall_tau"] < self.config.kendall_tau_threshold:
                    warnings.append(
                        f"Template {template_id} Kendall τ {template_stats['kendall_tau']:.4f} below threshold"
                    )

            return ValidationResult(
                passed=len(errors) == 0,
                errors=errors,
                warnings=warnings,
                metrics=asdict(report),
            )

        except Exception as e:
            logger.error(f"Alignment verification failed: {e}")
            return ValidationResult(
                passed=False,
                errors=[f"Alignment verification error: {e}"],
                warnings=[],
                metrics={},
            )

    def _load_labels(
        self, filepath: Union[str, Path], label_type: str
    ) -> Dict[str, float]:
        """Load labels from JSONL file."""
        labels = {}
        filepath = Path(filepath)

        if not filepath.exists():
            logger.error(f"Labels file not found: {filepath}")
            return labels

        logger.info(f"Loading {label_type} labels from {filepath}")

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        record = json.loads(line)

                        # Create key from record
                        key = self._create_record_key(record)
                        if key:
                            # Extract delta_risk or voi_true value
                            value = record.get("delta_risk") or record.get(
                                "voi_true", 0.0
                            )
                            labels[key] = float(value)

                    except (json.JSONDecodeError, ValueError) as e:
                        logger.warning(
                            f"Error parsing {label_type} label at line {line_num}: {e}"
                        )

        except Exception as e:
            logger.error(f"Error loading {label_type} labels: {e}")

        logger.info(f"Loaded {len(labels)} {label_type} labels")
        return labels

    def _create_record_key(self, record: Dict[str, Any]) -> Optional[str]:
        """Create a unique key for record matching."""
        template_id = record.get("template_id")
        instance_id = record.get("instance_id")
        action_id = record.get("action_id")

        if all(x is not None for x in [template_id, instance_id, action_id]):
            return f"{template_id}:{instance_id}:{action_id}"
        return None

    def _create_stratified_sample(
        self, stored_labels: Dict[str, float], recomputed_labels: Dict[str, float]
    ) -> List[Tuple[str, float, float, str]]:
        """Create stratified sample for verification."""

        # Find matching keys
        common_keys = set(stored_labels.keys()) & set(recomputed_labels.keys())

        if len(common_keys) < 10:
            logger.warning(
                f"Only {len(common_keys)} common keys found for alignment verification"
            )

        # Group by template for stratified sampling
        template_groups = {}
        for key in common_keys:
            template_id = key.split(":")[0]
            if template_id not in template_groups:
                template_groups[template_id] = []
            template_groups[template_id].append(key)

        # Sample from each template
        sample_data = []
        for template_id, keys in template_groups.items():
            sample_size = max(1, int(len(keys) * self.config.sample_fraction))
            sampled_keys = np.random.choice(keys, size=sample_size, replace=False)

            for key in sampled_keys:
                stored_val = stored_labels[key]
                recomputed_val = recomputed_labels[key]
                sample_data.append((key, stored_val, recomputed_val, template_id))

        logger.info(
            f"Created stratified sample of {len(sample_data)} pairs from {len(template_groups)} templates"
        )
        return sample_data

    def _validate_alignment(
        self, sample_data: List[Tuple[str, float, float, str]]
    ) -> AlignmentValidationReport:
        """Perform statistical validation on sample data."""

        if not sample_data:
            return AlignmentValidationReport(
                sample_size=0,
                r2_score=0.0,
                kendall_tau=0.0,
                ambiguity_rate=1.0,
                template_statistics={},
                outlier_count=0,
                validation_passed=False,
            )

        # Extract values
        stored_values = np.array([x[1] for x in sample_data])
        recomputed_values = np.array([x[2] for x in sample_data])
        template_ids = [x[3] for x in sample_data]

        # Filter out ambiguous cases (recomputed ≈ 0)
        non_ambiguous_mask = np.abs(recomputed_values) > 1e-6
        if np.sum(non_ambiguous_mask) > 0:
            filtered_stored = stored_values[non_ambiguous_mask]
            filtered_recomputed = recomputed_values[non_ambiguous_mask]
        else:
            filtered_stored = stored_values
            filtered_recomputed = recomputed_values

        ambiguity_rate = 1 - (np.sum(non_ambiguous_mask) / len(sample_data))

        # Calculate overall statistics
        if len(filtered_stored) >= 2:
            r2 = r2_score(filtered_stored, filtered_recomputed)
            kendall_tau, _ = stats.kendalltau(filtered_stored, filtered_recomputed)
        else:
            r2 = 0.0
            kendall_tau = 0.0

        # Detect outliers
        if len(filtered_stored) > 0:
            residuals = np.abs(filtered_stored - filtered_recomputed)
            z_scores = np.abs(stats.zscore(residuals))
            outlier_count = np.sum(z_scores > self.config.outlier_z_threshold)
        else:
            outlier_count = 0

        # Calculate per-template statistics
        template_statistics = {}
        template_groups = {}

        for i, template_id in enumerate(template_ids):
            if template_id not in template_groups:
                template_groups[template_id] = []
            if non_ambiguous_mask[i]:
                template_groups[template_id].append(
                    (stored_values[i], recomputed_values[i])
                )

        for template_id, values in template_groups.items():
            if len(values) >= 2:
                template_stored = np.array([v[0] for v in values])
                template_recomputed = np.array([v[1] for v in values])

                template_r2 = r2_score(template_stored, template_recomputed)
                template_tau, _ = stats.kendalltau(template_stored, template_recomputed)

                template_statistics[template_id] = {
                    "r2": template_r2,
                    "kendall_tau": template_tau,
                    "sample_count": len(values),
                }

        validation_passed = (
            r2 >= self.config.r2_threshold
            and kendall_tau >= self.config.kendall_tau_threshold
            and ambiguity_rate <= self.config.ambiguity_rate_threshold
        )

        return AlignmentValidationReport(
            sample_size=len(sample_data),
            r2_score=float(r2),
            kendall_tau=float(kendall_tau),
            ambiguity_rate=float(ambiguity_rate),
            template_statistics=template_statistics,
            outlier_count=int(outlier_count),
            validation_passed=validation_passed,
        )


# ============================================================================
# Dataset Versioning System
# ============================================================================


class DatasetVersioner:
    """
    Content-hash based dataset versioning system.
    Creates SHA256 hashes for data shards and maintains data/_index.json manifest.
    """

    def __init__(self, data_dir: Union[str, Path] = "data"):
        self.data_dir = Path(data_dir)
        self.index_path = self.data_dir / "_index.json"

    def create_manifest(
        self, shard_patterns: List[str], version: str = None
    ) -> DatasetManifest:
        """Create dataset manifest with content hashes."""

        if version is None:
            version = f"v{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

        logger.info(f"Creating dataset manifest version {version}")

        # Find all shard files
        shard_files = []
        for pattern in shard_patterns:
            pattern_path = self.data_dir / pattern
            if pattern_path.is_file():
                shard_files.append(pattern_path)
            else:
                # Handle glob patterns
                shard_files.extend(self.data_dir.glob(pattern))

        shard_files = list(set(shard_files))  # Remove duplicates
        logger.info(f"Found {len(shard_files)} shard files to hash")

        # Compute hashes
        shard_hashes = {}
        total_records = 0

        for shard_file in sorted(shard_files):
            if shard_file.is_file():
                relative_path = shard_file.relative_to(self.data_dir)
                shard_hash = self._compute_file_hash(shard_file)
                shard_hashes[str(relative_path)] = shard_hash

                # Count records
                record_count = self._count_jsonl_records(shard_file)
                total_records += record_count

                logger.info(
                    f"Hashed {relative_path}: {shard_hash[:16]}... ({record_count} records)"
                )

        # Create configuration hash
        config_data = {
            "shard_patterns": sorted(shard_patterns),
            "version": version,
            "timestamp": datetime.utcnow().isoformat(),
        }
        config_hash = hashlib.sha256(
            json.dumps(config_data, sort_keys=True).encode()
        ).hexdigest()

        # Create manifest
        manifest = DatasetManifest(
            version=version,
            created_at=datetime.utcnow().isoformat() + "Z",
            shard_hashes=shard_hashes,
            total_records=total_records,
            validation_results={},
            config_hash=config_hash,
        )

        logger.info(
            f"Created manifest with {len(shard_hashes)} shards, {total_records} total records"
        )
        return manifest

    def save_manifest(self, manifest: DatasetManifest) -> Path:
        """Save manifest to _index.json."""

        # Ensure data directory exists
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Save manifest
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(asdict(manifest), f, indent=2, sort_keys=True)

        logger.info(f"Saved dataset manifest to {self.index_path}")
        return self.index_path

    def load_manifest(self) -> Optional[DatasetManifest]:
        """Load manifest from _index.json."""

        if not self.index_path.exists():
            logger.warning(f"No manifest found at {self.index_path}")
            return None

        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            manifest = DatasetManifest(**data)
            logger.info(
                f"Loaded manifest version {manifest.version} with {len(manifest.shard_hashes)} shards"
            )
            return manifest

        except Exception as e:
            logger.error(f"Failed to load manifest: {e}")
            return None

    def verify_integrity(self, manifest: DatasetManifest = None) -> ValidationResult:
        """Verify dataset integrity against manifest."""

        if manifest is None:
            manifest = self.load_manifest()
            if manifest is None:
                return ValidationResult(
                    passed=False,
                    errors=["No manifest available for integrity verification"],
                    warnings=[],
                    metrics={},
                )

        logger.info("Verifying dataset integrity")

        errors = []
        warnings = []
        verified_count = 0
        missing_count = 0

        for shard_path, expected_hash in manifest.shard_hashes.items():
            full_path = self.data_dir / shard_path

            if not full_path.exists():
                errors.append(f"Missing shard file: {shard_path}")
                missing_count += 1
                continue

            actual_hash = self._compute_file_hash(full_path)
            if actual_hash != expected_hash:
                errors.append(
                    f"Hash mismatch for {shard_path}: expected {expected_hash[:16]}..., got {actual_hash[:16]}..."
                )
            else:
                verified_count += 1

        metrics = {
            "verified_shards": verified_count,
            "missing_shards": missing_count,
            "total_shards": len(manifest.shard_hashes),
            "manifest_version": manifest.version,
        }

        if verified_count > 0:
            logger.info(
                f"Verified {verified_count}/{len(manifest.shard_hashes)} shards successfully"
            )

        return ValidationResult(
            passed=len(errors) == 0, errors=errors, warnings=warnings, metrics=metrics
        )

    def _compute_file_hash(self, filepath: Path) -> str:
        """Compute SHA256 hash of file."""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()

    def _count_jsonl_records(self, filepath: Path) -> int:
        """Count non-empty lines in JSONL file."""
        count = 0
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
        except Exception as e:
            logger.warning(f"Could not count records in {filepath}: {e}")
        return count


# ============================================================================
# Data Quality Assurance Pipeline
# ============================================================================


class DataQualityAssurance:
    """
    Comprehensive data quality assurance pipeline.
    Integrates schema validation, alignment verification, and integrity checks.
    """

    def __init__(self, config: ValidationConfig = None):
        self.config = config or ValidationConfig()
        self.schema_validator = JSONLSchemaValidator(self.config)
        self.alignment_verifier = GoldenAlignmentVerifier(self.config)
        self.versioner = DatasetVersioner()

    def run_full_validation(
        self,
        data_paths: List[str],
        stored_labels_path: str = None,
        recomputed_labels_path: str = None,
        output_dir: str = "artifacts/audits",
    ) -> ValidationResult:
        """Run complete data quality assurance pipeline."""

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Starting comprehensive data quality validation")

        all_errors = []
        all_warnings = []
        all_metrics = {}

        # 1. Schema Validation
        logger.info("=== Phase 1: Schema Validation ===")
        schema_results = []

        for data_path in data_paths:
            result = self.schema_validator.validate_file(data_path)
            schema_results.append((data_path, result))
            all_errors.extend(
                [f"Schema/{Path(data_path).name}: {err}" for err in result.errors]
            )
            all_warnings.extend(
                [f"Schema/{Path(data_path).name}: {warn}" for warn in result.warnings]
            )

        # Aggregate schema metrics
        all_metrics["schema_validation"] = {
            "files_validated": len(schema_results),
            "files_passed": sum(1 for _, result in schema_results if result.passed),
            "total_records": sum(
                result.metrics.get("valid_records", 0) for _, result in schema_results
            ),
            "total_errors": sum(len(result.errors) for _, result in schema_results),
        }

        # 2. Golden Alignment Verification (if labels provided)
        if stored_labels_path and recomputed_labels_path:
            logger.info("=== Phase 2: Golden Alignment Verification ===")
            alignment_result = self.alignment_verifier.verify_alignment(
                stored_labels_path, recomputed_labels_path
            )
            all_errors.extend([f"Alignment: {err}" for err in alignment_result.errors])
            all_warnings.extend(
                [f"Alignment: {warn}" for warn in alignment_result.warnings]
            )
            all_metrics["alignment_verification"] = alignment_result.metrics

        # 3. Dataset Versioning and Integrity
        logger.info("=== Phase 3: Dataset Versioning ===")
        try:
            manifest = self.versioner.create_manifest(data_paths)
            manifest.validation_results = all_metrics
            manifest_path = self.versioner.save_manifest(manifest)

            integrity_result = self.versioner.verify_integrity(manifest)
            all_errors.extend([f"Integrity: {err}" for err in integrity_result.errors])
            all_warnings.extend(
                [f"Integrity: {warn}" for warn in integrity_result.warnings]
            )
            all_metrics["integrity_verification"] = integrity_result.metrics
            all_metrics["manifest_path"] = str(manifest_path)

        except Exception as e:
            all_errors.append(f"Versioning failed: {e}")

        # 4. Generate comprehensive report
        report_data = {
            "validation_timestamp": datetime.utcnow().isoformat() + "Z",
            "config": asdict(self.config),
            "data_paths": data_paths,
            "validation_passed": len(all_errors) == 0,
            "total_errors": len(all_errors),
            "total_warnings": len(all_warnings),
            "errors": all_errors,
            "warnings": all_warnings,
            "metrics": all_metrics,
            "schema_results": {path: asdict(result) for path, result in schema_results},
        }

        # Save report
        report_path = output_dir / "voi_schema_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, sort_keys=True)

        logger.info(f"Comprehensive validation report saved to {report_path}")

        return ValidationResult(
            passed=len(all_errors) == 0,
            errors=all_errors,
            warnings=all_warnings,
            metrics=all_metrics,
        )


# ============================================================================
# Training Pipeline Integration
# ============================================================================


def validate_training_data(config_path: str, stage: str = "stage1") -> bool:
    """
    Validate training data before pipeline execution.
    Refuses execution on hash mismatches or validation failures.
    """
    logger.info(f"Validating training data for {stage}")

    try:
        # Load training configuration
        import yaml

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Extract data paths
        data_paths = []
        if "data" in config:
            for key, paths in config["data"].items():
                if isinstance(paths, list):
                    data_paths.extend(paths)
                elif isinstance(paths, str):
                    data_paths.append(paths)

        if not data_paths:
            logger.error("No data paths found in configuration")
            return False

        # Run validation
        qa_pipeline = DataQualityAssurance()
        result = qa_pipeline.run_full_validation(data_paths)

        if not result.passed:
            logger.error("Training data validation failed!")
            logger.error(f"Errors: {result.errors}")
            return False

        logger.info("Training data validation passed!")
        return True

    except Exception as e:
        logger.error(f"Training data validation error: {e}")
        return False


# ============================================================================
# Production Episode Data Contracts (NEW)
# ============================================================================

class InsufficientEvidence(Exception):
    """Raised when evidence floor is not met for aggregation"""
    pass

class DataContractViolation(Exception):
    """Raised when data doesn't conform to required schema"""
    pass

class FreshnessViolation(Exception):
    """Raised when data is too old for processing"""
    pass

class IdempotencyViolation(Exception):
    """Raised when duplicate records are detected"""
    pass

@dataclass
class EpisodeDataSchema:
    """Production episode data schema"""
    required_fields: Set[str]
    field_types: Dict[str, type]
    field_constraints: Dict[str, Any]
    
    @classmethod
    def production_episode_schema(cls) -> 'EpisodeDataSchema':
        """Standard production episode data schema"""
        return cls(
            required_fields={
                'episode_id', 'timestamp', 'phi', 'psi', 'D', 
                'success', 'struggle_mass', 'latency_ms', 'sha_witness', 'xrun_id'
            },
            field_types={
                'episode_id': str,
                'timestamp': float,
                'phi': float,
                'psi': float,
                'D': str,
                'success': bool,
                'struggle_mass': float,
                'latency_ms': float,
                'sha_witness': str,
                'xrun_id': str
            },
            field_constraints={
                'phi': {'min': 0.0, 'max': 1.0},
                'psi': {'min': 0.0, 'max': 1.0},
                'struggle_mass': {'min': 0.0, 'max': 10.0},
                'latency_ms': {'min': 0.0, 'max': 30000.0},
                'timestamp': {'min_age_hours': 0, 'max_age_hours': 24}
            }
        )

@dataclass
class SliceDefinition:
    """Definition of a data slice for aggregation"""
    phi_range: Tuple[float, float]
    psi_range: Tuple[float, float] 
    domain_filter: Optional[str] = None
    
    def matches(self, episode: Dict[str, Any]) -> bool:
        """Check if episode matches this slice"""
        phi_match = self.phi_range[0] <= episode['phi'] <= self.phi_range[1]
        psi_match = self.psi_range[0] <= episode['psi'] <= self.psi_range[1]
        
        if self.domain_filter is None:
            domain_match = True
        else:
            domain_match = episode['D'] == self.domain_filter
            
        return phi_match and psi_match and domain_match
    
    def slice_key(self) -> str:
        """Unique identifier for this slice"""
        domain_str = f"_D_{self.domain_filter}" if self.domain_filter else ""
        return f"phi_{self.phi_range[0]:.2f}_{self.phi_range[1]:.2f}_psi_{self.psi_range[0]:.2f}_{self.psi_range[1]:.2f}{domain_str}"

class ProductionDataValidator:
    """Validates production episode data against contracts and enforces evidence gates"""
    
    def __init__(self, schema: EpisodeDataSchema, min_evidence_per_slice: int = 50):
        self.schema = schema
        self.min_evidence_per_slice = min_evidence_per_slice
        self.seen_witnesses: Set[str] = set()
        
    def validate_episode(self, episode: Dict[str, Any]) -> bool:
        """Validate single episode against schema"""
        import time
        
        # Check required fields
        missing_fields = self.schema.required_fields - set(episode.keys())
        if missing_fields:
            raise DataContractViolation(f"Missing required fields: {missing_fields}")
        
        # Check field types
        for field, expected_type in self.schema.field_types.items():
            if field in episode:
                value = episode[field]
                if not isinstance(value, expected_type):
                    raise DataContractViolation(f"Field {field} has type {type(value)}, expected {expected_type}")
        
        # Check field constraints
        for field, constraints in self.schema.field_constraints.items():
            if field in episode:
                value = episode[field]
                
                # Range constraints
                if 'min' in constraints and value < constraints['min']:
                    raise DataContractViolation(f"Field {field} value {value} below minimum {constraints['min']}")
                if 'max' in constraints and value > constraints['max']:
                    raise DataContractViolation(f"Field {field} value {value} above maximum {constraints['max']}")
                
                # Timestamp age constraints
                if field == 'timestamp' and 'max_age_hours' in constraints:
                    age_hours = (time.time() - value) / 3600
                    max_age = constraints['max_age_hours']
                    if age_hours > max_age:
                        raise FreshnessViolation(f"Episode timestamp {age_hours:.1f} hours old, max allowed: {max_age}")
        
        return True
    
    def validate_episodes(self, episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate list of episodes, return valid ones"""
        valid_episodes = []
        
        for episode in episodes:
            try:
                self.validate_episode(episode)
                
                # Check for duplicates via witness hash
                witness = episode['sha_witness']
                if witness in self.seen_witnesses:
                    logger.warning(f"Duplicate episode with witness {witness[:8]}..., skipping")
                    continue
                
                self.seen_witnesses.add(witness)
                valid_episodes.append(episode)
                
            except (DataContractViolation, FreshnessViolation) as e:
                logger.warning(f"Episode {episode.get('episode_id', 'unknown')} failed validation: {e}")
                continue
        
        logger.info(f"Validated {len(valid_episodes)} of {len(episodes)} episodes")
        return valid_episodes
    
    def enforce_evidence_gates(self, episodes: List[Dict[str, Any]], slices: List[SliceDefinition]) -> Dict[str, List[Dict[str, Any]]]:
        """Enforce minimum evidence requirements per slice"""
        
        slice_episodes = {}
        
        for slice_def in slices:
            slice_key = slice_def.slice_key()
            matching_episodes = [ep for ep in episodes if slice_def.matches(ep)]
            
            if len(matching_episodes) < self.min_evidence_per_slice:
                raise InsufficientEvidence(
                    f"Slice {slice_key} has {len(matching_episodes)} episodes, minimum required: {self.min_evidence_per_slice}"
                )
            
            slice_episodes[slice_key] = matching_episodes
            logger.info(f"Slice {slice_key}: {len(matching_episodes)} episodes (✓)")
        
        return slice_episodes

def mean_safe(values: List[float], min_count: int = 1) -> float:
    """Safe mean calculation with minimum count requirement"""
    if len(values) < min_count:
        raise InsufficientEvidence(f"Cannot compute mean: {len(values)} values, minimum required: {min_count}")
    
    if len(values) == 0:
        raise InsufficientEvidence("Cannot compute mean of empty array")
    
    return sum(values) / len(values)

def compute_struggle_mass_safe(episodes: List[Dict[str, Any]], min_count: int = 50) -> float:
    """Safely compute struggle mass with evidence gate"""
    
    if len(episodes) < min_count:
        raise InsufficientEvidence(f"Insufficient episodes for struggle mass: {len(episodes)}, minimum: {min_count}")
    
    struggle_masses = [ep['struggle_mass'] for ep in episodes if 'struggle_mass' in ep]
    
    if not struggle_masses:
        raise InsufficientEvidence("No struggle mass values found in episodes")
    
    return mean_safe(struggle_masses, min_count=min_count)

class ProductionQualityGateMonitor:
    """Monitors quality gates with tripwires for production episodes"""
    
    def __init__(self):
        self.freshness_slo_minutes = 10
        self.completeness_min_per_slice = 50
        self.max_duplicate_rate = 0.01  # 1% duplicates allowed
        
    def check_freshness_slo(self, episodes: List[Dict[str, Any]]) -> bool:
        """Check freshness SLO: newest record age <= 10 min"""
        import time
        
        if not episodes:
            logger.error("No episodes for freshness check")
            return False
        
        newest_timestamp = max(ep['timestamp'] for ep in episodes)
        age_minutes = (time.time() - newest_timestamp) / 60
        
        is_fresh = age_minutes <= self.freshness_slo_minutes
        logger.info(f"Freshness SLO: {age_minutes:.1f} min age (limit: {self.freshness_slo_minutes}) - {'✓' if is_fresh else '✗'}")
        
        return is_fresh
    
    def check_completeness_gate(self, episodes: List[Dict[str, Any]], slices: List[SliceDefinition]) -> bool:
        """Check completeness: per-slice counts >= min threshold"""
        
        all_complete = True
        
        for slice_def in slices:
            matching = [ep for ep in episodes if slice_def.matches(ep)]
            is_complete = len(matching) >= self.completeness_min_per_slice
            
            if not is_complete:
                all_complete = False
            
            logger.info(f"Completeness {slice_def.slice_key()}: {len(matching)} episodes (min: {self.completeness_min_per_slice}) - {'✓' if is_complete else '✗'}")
        
        return all_complete
    
    def check_idempotency_gate(self, episodes: List[Dict[str, Any]]) -> bool:
        """Check idempotency: duplicates drop silently, counts don't inflate"""
        
        witnesses = [ep.get('sha_witness', '') for ep in episodes]
        unique_witnesses = set(w for w in witnesses if w)  # Filter out empty witnesses
        
        if len(witnesses) == 0:
            logger.error("No witnesses found for idempotency check")
            return False
        
        duplicate_rate = 1 - (len(unique_witnesses) / len(witnesses))
        is_idempotent = duplicate_rate <= self.max_duplicate_rate
        
        logger.info(f"Idempotency gate: {duplicate_rate:.3%} duplicate rate (limit: {self.max_duplicate_rate:.1%}) - {'✓' if is_idempotent else '✗'}")
        
        return is_idempotent

# Standard slice definitions for experimental protocol
PRODUCTION_STANDARD_SLICES = [
    SliceDefinition(phi_range=(0.15, 0.25), psi_range=(0.7, 0.9), domain_filter="arc"),
    SliceDefinition(phi_range=(0.15, 0.25), psi_range=(0.5, 0.7), domain_filter="arc"),
    SliceDefinition(phi_range=(0.10, 0.20), psi_range=(0.7, 0.9), domain_filter="arc"),
    SliceDefinition(phi_range=(0.10, 0.20), psi_range=(0.5, 0.7), domain_filter="arc"),
    SliceDefinition(phi_range=(0.15, 0.25), psi_range=(0.7, 0.9), domain_filter="toyworld"),
    SliceDefinition(phi_range=(0.15, 0.25), psi_range=(0.5, 0.7), domain_filter="toyworld"),
    SliceDefinition(phi_range=(0.10, 0.20), psi_range=(0.7, 0.9), domain_filter="toyworld"),
    SliceDefinition(phi_range=(0.10, 0.20), psi_range=(0.5, 0.7), domain_filter="toyworld"),
]


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Test original LRM validation
    config = ValidationConfig()
    qa_pipeline = DataQualityAssurance(config)

    # Run validation on test data
    data_paths = ["data/floors/*.jsonl"] 
    result = qa_pipeline.run_full_validation(data_paths)

    print(f"LRM Validation {'PASSED' if result.passed else 'FAILED'}")
    if result.errors:
        print("Errors:")
        for error in result.errors:
            print(f"  - {error}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    
    # Test new production episode validation
    print("\n" + "="*60)
    print("Testing Production Episode Validation")
    print("="*60)
    
    # Create production validator
    episode_schema = EpisodeDataSchema.production_episode_schema()
    prod_validator = ProductionDataValidator(episode_schema, min_evidence_per_slice=10)  # Lower threshold for test
    
    # Create test episodes
    test_episodes = []
    for i in range(100):
        episode = {
            'episode_id': f'test_{i}',
            'timestamp': time.time() - i * 60,  # 1 minute intervals
            'phi': 0.20 if i % 2 == 0 else 0.15,
            'psi': 0.8 if i % 3 == 0 else 0.6,
            'D': 'arc' if i % 4 == 0 else 'toyworld',
            'success': i % 5 != 0,
            'struggle_mass': 0.3 + (i % 10) * 0.05,
            'latency_ms': 150 + (i % 20) * 10,
            'sha_witness': hashlib.sha256(f'witness_{i}'.encode()).hexdigest(),
            'xrun_id': f'xrun_{i}'
        }
        test_episodes.append(episode)
    
    try:
        # Validate episodes
        valid_episodes = prod_validator.validate_episodes(test_episodes)
        print(f"✓ Validated {len(valid_episodes)} production episodes")
        
        # Enforce evidence gates
        slice_episodes = prod_validator.enforce_evidence_gates(valid_episodes, PRODUCTION_STANDARD_SLICES[:2])  # Test with 2 slices
        print(f"✓ Evidence gates passed for {len(slice_episodes)} slices")
        
        # Test quality gates
        monitor = ProductionQualityGateMonitor()
        monitor.completeness_min_per_slice = 10  # Lower for test
        
        freshness_ok = monitor.check_freshness_slo(valid_episodes)
        completeness_ok = monitor.check_completeness_gate(valid_episodes, PRODUCTION_STANDARD_SLICES[:2])
        idempotency_ok = monitor.check_idempotency_gate(valid_episodes)
        
        all_gates_pass = freshness_ok and completeness_ok and idempotency_ok
        print(f"✓ Production quality gates: {'PASS' if all_gates_pass else 'FAIL'}")
        
        # Test safe aggregation
        for slice_key, slice_eps in slice_episodes.items():
            struggle_mass = compute_struggle_mass_safe(slice_eps, min_count=10)
            print(f"✓ Slice {slice_key}: struggle_mass = {struggle_mass:.3f}")
        
        print("\nProduction episode validation PASSED")
        
    except (InsufficientEvidence, DataContractViolation, FreshnessViolation) as e:
        print(f"✗ Production episode validation failed: {e}")
