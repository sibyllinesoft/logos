#!/usr/bin/env python3
"""
Data Contract Validation System Demo

Demonstrates the comprehensive data validation system with the LRM V5 pipeline.
Shows schema validation, golden alignment verification, dataset versioning,
and training pipeline integration.
"""

import sys
import logging
import tempfile
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simulator.data_contracts import (
    ValidationConfig, DataQualityAssurance, DatasetVersioner,
    JSONLSchemaValidator, GoldenAlignmentVerifier
)
from simulator.training_integration import TrainingDataValidator, validate_before_training


def setup_logging():
    """Setup demo logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def create_demo_data() -> tuple:
    """Create demonstration data for validation."""
    print("🏗️  Creating demonstration data...")
    
    # Create temporary directory for demo
    demo_dir = Path(tempfile.mkdtemp(prefix="data_validation_demo_"))
    print(f"Demo directory: {demo_dir}")
    
    # Create data subdirectories
    data_dir = demo_dir / "data"
    floors_dir = data_dir / "floors"
    traces_dir = data_dir / "epistemic_traces"
    voi_dir = data_dir / "voi_outputs"
    
    for dir_path in [floors_dir, traces_dir, voi_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic floor data (JSONL format)
    print("  📄 Generating floor data...")
    floor_files = []
    
    for template_idx in range(3):
        template_id = f"template_{chr(65 + template_idx)}"  # template_A, template_B, etc.
        file_path = floors_dir / f"{template_id}.jsonl"
        
        with open(file_path, 'w') as f:
            for instance_idx in range(20):
                instance_id = f"inst_{instance_idx:03d}"
                
                # Create listwise groups (2-3 candidates per instance)
                num_actions = np.random.choice([2, 3], p=[0.7, 0.3])
                
                for action_idx in range(num_actions):
                    action_id = f"action_{action_idx}"
                    
                    # Generate realistic values
                    delta_risk = np.random.exponential(0.15)  # Typical VOI distribution
                    cost_vector = [
                        np.random.uniform(0.5, 2.0),  # Time cost
                        np.random.uniform(0.01, 0.05)  # Dollar cost
                    ]
                    
                    record = {
                        "template_id": template_id,
                        "instance_id": instance_id,
                        "action_id": action_id,
                        "delta_risk": float(delta_risk),
                        "cost_vector": cost_vector,
                        "features": {
                            "complexity": np.random.uniform(0.1, 1.0),
                            "uncertainty": np.random.uniform(0.0, 0.8)
                        }
                    }
                    
                    json.dump(record, f)
                    f.write('\n')
        
        floor_files.append(file_path)
        print(f"    Created {file_path.name} with {20 * 2.3:.0f} records")
    
    # Generate stored labels (epistemic traces)
    print("  📊 Generating stored labels...")
    stored_labels = []
    stored_file = traces_dir / "stored_labels.jsonl"
    
    # Read floor data to create consistent labels
    all_floor_records = []
    for floor_file in floor_files:
        with open(floor_file, 'r') as f:
            for line in f:
                if line.strip():
                    all_floor_records.append(json.loads(line))
    
    # Create stored labels
    with open(stored_file, 'w') as f:
        for record in all_floor_records:
            label_record = {
                "template_id": record["template_id"],
                "instance_id": record["instance_id"],
                "action_id": record["action_id"],
                "delta_risk": record["delta_risk"]  # Use same value for perfect alignment
            }
            json.dump(label_record, f)
            f.write('\n')
            stored_labels.append(label_record)
    
    print(f"    Created stored_labels.jsonl with {len(stored_labels)} labels")
    
    # Generate recomputed labels (with slight noise for realistic alignment)
    print("  🔄 Generating recomputed labels...")
    recomputed_file = voi_dir / "recomputed_labels.jsonl"
    
    with open(recomputed_file, 'w') as f:
        for record in stored_labels:
            # Add small amount of noise for realistic alignment
            original_value = record["delta_risk"]
            noise_factor = 0.02  # 2% noise
            noise = np.random.normal(0, noise_factor * original_value)
            recomputed_value = max(0, original_value + noise)
            
            # Simulate some ambiguous cases (5% marked as ambiguous)
            if np.random.random() < 0.05:
                recomputed_value = 0.0
            
            recomputed_record = {
                "template_id": record["template_id"],
                "instance_id": record["instance_id"],
                "action_id": record["action_id"],
                "voi_true": float(recomputed_value)
            }
            json.dump(recomputed_record, f)
            f.write('\n')
    
    print(f"    Created recomputed_labels.jsonl with ~2% noise and 5% ambiguous cases")
    
    # Create training configuration
    config_file = demo_dir / "demo_config.yaml"
    config_content = f"""
seed: 2025
variant: DEMO

model:
  name: LRM-Demo
  
data:
  floors: ["{floors_dir}/*.jsonl"]
  epistemic_traces: ["{traces_dir}/*.jsonl"]
  
training:
  batch_size: 32
  max_steps: 1000
  
outputs:
  model_dir: {demo_dir}/models/
  train_log: {demo_dir}/logs/train.log
"""
    
    with open(config_file, 'w') as f:
        f.write(config_content.strip())
    
    print(f"    Created demo_config.yaml")
    
    return demo_dir, floor_files, stored_file, recomputed_file, config_file


def demo_schema_validation(floor_files: List[Path]):
    """Demonstrate JSONL schema validation."""
    print("\n📋 DEMO: JSONL Schema Validation")
    print("=" * 50)
    
    # Configure validator
    config = ValidationConfig(
        min_candidates_per_group=2,
        max_missing_rate=0.01,
        duplicate_threshold=0.01
    )
    
    validator = JSONLSchemaValidator(config)
    
    # Validate each file
    total_valid = 0
    total_records = 0
    total_groups = 0
    
    for floor_file in floor_files:
        print(f"\n🔍 Validating {floor_file.name}...")
        result = validator.validate_file(floor_file)
        
        if result.passed:
            print(f"  ✅ PASSED - {result.metrics['valid_records']} valid records")
            print(f"  📊 Listwise groups: {result.metrics['listwise_groups']}")
            print(f"  🔢 Singleton groups: {result.metrics['singleton_groups']}")
            
            total_valid += result.metrics['valid_records']
            total_records += result.metrics['total_records']
            total_groups += result.metrics['listwise_groups']
        else:
            print(f"  ❌ FAILED")
            for error in result.errors[:3]:
                print(f"    - {error}")
    
    print(f"\n📈 Schema Validation Summary:")
    print(f"  Total valid records: {total_valid}")
    print(f"  Total listwise groups: {total_groups}")
    print(f"  Validation success rate: {(total_valid / total_records * 100):.1f}%")


def demo_golden_alignment(stored_file: Path, recomputed_file: Path):
    """Demonstrate golden alignment verification."""
    print("\n🎯 DEMO: Golden Alignment Verification")
    print("=" * 50)
    
    config = ValidationConfig(
        r2_threshold=0.95,  # Slightly relaxed for demo
        kendall_tau_threshold=0.5,
        sample_fraction=0.1,  # 10% sample for demo
        ambiguity_rate_threshold=0.08  # Allow slightly higher ambiguity
    )
    
    verifier = GoldenAlignmentVerifier(config)
    
    print(f"🔍 Verifying alignment between:")
    print(f"  Stored: {stored_file.name}")
    print(f"  Recomputed: {recomputed_file.name}")
    
    result = verifier.verify_alignment(stored_file, recomputed_file)
    
    if result.passed:
        print(f"\n✅ GOLDEN ALIGNMENT VERIFIED")
        print(f"  📊 R² score: {result.metrics['r2_score']:.4f}")
        print(f"  📊 Kendall τ: {result.metrics['kendall_tau']:.4f}")
        print(f"  📊 Ambiguity rate: {result.metrics['ambiguity_rate']:.3f}")
        print(f"  📊 Sample size: {result.metrics['sample_size']}")
        
        # Show per-template statistics
        if 'template_statistics' in result.metrics:
            print(f"\n  📋 Per-template statistics:")
            for template_id, stats in result.metrics['template_statistics'].items():
                print(f"    {template_id}: R²={stats['r2']:.3f}, τ={stats['kendall_tau']:.3f}")
    else:
        print(f"\n❌ GOLDEN ALIGNMENT FAILED")
        for error in result.errors:
            print(f"  - {error}")
        
        if result.warnings:
            for warning in result.warnings:
                print(f"  ⚠️ {warning}")


def demo_dataset_versioning(demo_dir: Path, floor_files: List[Path]):
    """Demonstrate dataset versioning."""
    print("\n🏷️  DEMO: Dataset Versioning")
    print("=" * 50)
    
    # Initialize versioner
    data_dir = demo_dir / "data"
    versioner = DatasetVersioner(data_dir)
    
    print("🔨 Creating dataset manifest...")
    
    # Create manifest with floor files
    shard_patterns = [f"floors/{f.name}" for f in floor_files]
    shard_patterns.extend(["epistemic_traces/*.jsonl", "voi_outputs/*.jsonl"])
    
    manifest = versioner.create_manifest(
        shard_patterns=shard_patterns,
        version="demo_v1.0"
    )
    
    print(f"  ✅ Manifest created: {manifest.version}")
    print(f"  📁 Shards: {len(manifest.shard_hashes)}")
    print(f"  📊 Total records: {manifest.total_records}")
    
    # Save manifest
    manifest_path = versioner.save_manifest(manifest)
    print(f"  💾 Saved to: {manifest_path}")
    
    # Verify integrity
    print(f"\n🔍 Verifying dataset integrity...")
    result = versioner.verify_integrity(manifest)
    
    if result.passed:
        print(f"  ✅ INTEGRITY VERIFIED")
        print(f"  📊 Verified shards: {result.metrics['verified_shards']}")
    else:
        print(f"  ❌ INTEGRITY CHECK FAILED")
        for error in result.errors:
            print(f"    - {error}")


def demo_comprehensive_validation(demo_dir: Path, stored_file: Path, recomputed_file: Path):
    """Demonstrate comprehensive validation pipeline."""
    print("\n🏭 DEMO: Comprehensive Data Quality Assurance")
    print("=" * 50)
    
    # Configure for demo (relaxed thresholds)
    config = ValidationConfig(
        r2_threshold=0.93,
        kendall_tau_threshold=0.5,
        max_missing_rate=0.02,
        ambiguity_rate_threshold=0.08
    )
    
    qa_pipeline = DataQualityAssurance(config)
    
    # Get all data files
    data_paths = list((demo_dir / "data" / "floors").glob("*.jsonl"))
    data_paths = [str(p) for p in data_paths]
    
    print(f"🔍 Running comprehensive validation on {len(data_paths)} files...")
    
    result = qa_pipeline.run_full_validation(
        data_paths=data_paths,
        stored_labels_path=str(stored_file),
        recomputed_labels_path=str(recomputed_file),
        output_dir=str(demo_dir / "audits")
    )
    
    if result.passed:
        print(f"\n🎉 ALL VALIDATION CHECKS PASSED!")
        print(f"  ✅ Schema validation: {result.metrics['schema_validation']['files_passed']}/{result.metrics['schema_validation']['files_validated']} files")
        print(f"  ✅ Alignment verification: R²={result.metrics['alignment_verification']['r2_score']:.3f}")
        print(f"  ✅ Integrity verification: {result.metrics['integrity_verification']['verified_shards']} shards")
    else:
        print(f"\n⚠️  VALIDATION ISSUES DETECTED")
        print(f"  Errors: {len(result.errors)}")
        print(f"  Warnings: {len(result.warnings)}")
        
        if result.errors:
            print("\n  🔴 Errors:")
            for error in result.errors[:3]:
                print(f"    - {error}")
        
        if result.warnings:
            print("\n  🟡 Warnings:")
            for warning in result.warnings[:3]:
                print(f"    - {warning}")
    
    # Show report location
    report_path = demo_dir / "audits" / "voi_schema_report.json"
    print(f"\n📄 Detailed report available at: {report_path}")


def demo_training_integration(config_file: Path):
    """Demonstrate training pipeline integration."""
    print("\n🚂 DEMO: Training Pipeline Integration")
    print("=" * 50)
    
    # Create training validator
    validator = TrainingDataValidator()
    
    print(f"🔍 Validating training configuration: {config_file.name}")
    
    # Test configuration validation
    is_valid = validator.validate_config(str(config_file), "demo_stage")
    
    if is_valid:
        print(f"  ✅ TRAINING DATA VALIDATED")
        print(f"  🚀 Training pipeline can proceed safely")
        
        # Demonstrate decorator usage
        from simulator.training_integration import require_valid_data
        
        @require_valid_data(stage="demo_stage", strict=False)
        def demo_training_function(config_path: str):
            return f"Training completed with config: {Path(config_path).name}"
        
        result = demo_training_function(str(config_file))
        print(f"  🎯 {result}")
        
    else:
        print(f"  ❌ TRAINING DATA VALIDATION FAILED")
        print(f"  🛑 Training pipeline would be blocked")


def main():
    """Run the complete demonstration."""
    setup_logging()
    
    print("🎭 Data Contract Validation System Demo")
    print("=" * 60)
    
    try:
        # Create demonstration data
        demo_dir, floor_files, stored_file, recomputed_file, config_file = create_demo_data()
        
        # Run demonstrations
        demo_schema_validation(floor_files)
        demo_golden_alignment(stored_file, recomputed_file)
        demo_dataset_versioning(demo_dir, floor_files)
        demo_comprehensive_validation(demo_dir, stored_file, recomputed_file)
        demo_training_integration(config_file)
        
        print(f"\n🎉 DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print(f"📁 Demo files preserved at: {demo_dir}")
        print(f"\nKey takeaways:")
        print(f"  ✅ Schema validation ensures listwise groups and data quality")
        print(f"  ✅ Golden alignment verifies label consistency with high statistical thresholds")
        print(f"  ✅ Dataset versioning prevents silent data corruption")
        print(f"  ✅ Training integration blocks execution on validation failures")
        print(f"\n🔧 Ready for production use with LRM V5 pipeline!")
        
    except Exception as e:
        print(f"\n💥 Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())