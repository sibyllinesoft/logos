#!/usr/bin/env python3
"""
XBOM Contamination Protocol Integration Script

Implements Step 4 of the contamination protocol as an integrated workflow:
1. Scans all experiments for dependencies
2. Generates cryptographically signed XBOMs
3. Validates XBOM integrity
4. Creates contamination baseline

This script provides the operational interface for contamination detection
through comprehensive experiment bill of materials tracking.
"""

import sys
import json
import subprocess
from pathlib import Path
import logging
import argparse
from typing import List, Dict, Any
import hashlib
import time


def setup_logging(verbose: bool = False):
    """Configure logging for contamination protocol"""
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('artifacts/xbom_contamination_protocol.log', mode='a')
        ]
    )
    return logging.getLogger(__name__)


def validate_prerequisites(logger: logging.Logger) -> bool:
    """Validate that all prerequisites are available"""
    logger.info("🔍 Validating XBOM system prerequisites...")
    
    # Check scanner exists
    scanner_path = Path("tools/xbom_static_scan.py")
    if not scanner_path.exists():
        logger.error("❌ XBOM scanner not found: tools/xbom_static_scan.py")
        return False
    
    # Check experiments directory
    experiments_dir = Path("experiments")
    if not experiments_dir.exists():
        logger.error("❌ Experiments directory not found: experiments/")
        return False
        
    # Check schema
    schema_path = Path("spec/xbom_schema.json")
    if not schema_path.exists():
        logger.error("❌ XBOM schema not found: spec/xbom_schema.json")
        return False
        
    logger.info("✅ All prerequisites validated")
    return True


def generate_xboms(experiments_dir: Path, output_dir: Path, logger: logging.Logger) -> bool:
    """Generate XBOMs for all experiments"""
    logger.info(f"🏭 Generating XBOMs from {experiments_dir}...")
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run XBOM scanner
    cmd = [
        "python3", "tools/xbom_static_scan.py",
        "--experiments-dir", str(experiments_dir),
        "--output-dir", str(output_dir),
        "--verbose"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info("✅ XBOM generation completed successfully")
        
        # Count generated files
        xbom_files = list(output_dir.glob("*.json"))
        logger.info(f"📄 Generated {len(xbom_files)} XBOM files")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ XBOM generation failed: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")
        return False


def validate_xboms(xbom_dir: Path, logger: logging.Logger) -> bool:
    """Validate all generated XBOM files"""
    logger.info(f"🔒 Validating XBOMs in {xbom_dir}...")
    
    xbom_files = list(xbom_dir.glob("*.json"))
    if not xbom_files:
        logger.error("❌ No XBOM files found to validate")
        return False
        
    failed_validations = 0
    
    for xbom_file in xbom_files:
        cmd = [
            "python3", "tools/xbom_static_scan.py",
            "--validate", str(xbom_file)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info(f"✅ {xbom_file.name} validation passed")
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ {xbom_file.name} validation failed")
            failed_validations += 1
            
    if failed_validations == 0:
        logger.info(f"✅ All {len(xbom_files)} XBOM files passed validation")
        return True
    else:
        logger.error(f"❌ {failed_validations}/{len(xbom_files)} XBOM files failed validation")
        return False


def generate_contamination_baseline(xbom_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Generate contamination detection baseline from XBOMs"""
    logger.info("📊 Generating contamination baseline...")
    
    baseline = {
        "timestamp": time.time(),
        "experiments": {},
        "dependencies": {
            "unique_imports": set(),
            "dataset_patterns": set(),
            "config_patterns": set(),
            "env_vars": set(),
            "seed_patterns": set()
        },
        "signatures": {},
        "statistics": {}
    }
    
    xbom_files = list(xbom_dir.glob("*.json"))
    
    for xbom_file in xbom_files:
        try:
            with open(xbom_file) as f:
                xbom_data = json.load(f)
                
            experiment_name = xbom_file.stem
            
            # Store experiment metadata
            baseline["experiments"][experiment_name] = {
                "script_path": xbom_data["metadata"]["script_path"],
                "script_sha256": xbom_data["metadata"]["script_sha256"],
                "git_sha": xbom_data["metadata"]["git_sha"],
                "scan_timestamp": xbom_data["metadata"]["scan_timestamp"]
            }
            
            # Store signature
            baseline["signatures"][experiment_name] = xbom_data.get("signature")
            
            # Collect dependencies for pattern analysis
            for imp in xbom_data["imports"]:
                baseline["dependencies"]["unique_imports"].add(
                    f"{imp.get('from_module', '')}.{imp['module']}" if imp.get('from_module') else imp["module"]
                )
                
            for ds in xbom_data["dataset_paths"]:
                baseline["dependencies"]["dataset_patterns"].add(ds["access_type"])
                
            for cfg in xbom_data["config_files"]:
                baseline["dependencies"]["config_patterns"].add(Path(cfg["path"]).suffix)
                
            for env in xbom_data["environment_vars"]:
                baseline["dependencies"]["env_vars"].add(env["var_name"])
                
            for seed in xbom_data["seeds"]:
                baseline["dependencies"]["seed_patterns"].add(seed["seed_type"])
                
        except Exception as e:
            logger.error(f"❌ Failed to process {xbom_file}: {e}")
            
    # Convert sets to lists for JSON serialization
    for key in baseline["dependencies"]:
        baseline["dependencies"][key] = sorted(list(baseline["dependencies"][key]))
        
    # Generate statistics
    baseline["statistics"] = {
        "total_experiments": len(baseline["experiments"]),
        "unique_imports": len(baseline["dependencies"]["unique_imports"]),
        "dataset_access_types": len(baseline["dependencies"]["dataset_patterns"]),
        "config_file_types": len(baseline["dependencies"]["config_patterns"]),
        "environment_variables": len(baseline["dependencies"]["env_vars"]),
        "seed_types": len(baseline["dependencies"]["seed_patterns"])
    }
    
    logger.info(f"✅ Baseline generated with {baseline['statistics']['total_experiments']} experiments")
    logger.info(f"📈 {baseline['statistics']['unique_imports']} unique imports detected")
    
    return baseline


def save_contamination_baseline(baseline: Dict[str, Any], output_path: Path, logger: logging.Logger):
    """Save contamination baseline to file"""
    logger.info(f"💾 Saving contamination baseline to {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(baseline, f, indent=2, sort_keys=True)
        
    # Generate hash of baseline for integrity
    with open(output_path, 'rb') as f:
        baseline_hash = hashlib.sha256(f.read()).hexdigest()
        
    hash_file = output_path.with_suffix('.sha256')
    with open(hash_file, 'w') as f:
        f.write(f"{baseline_hash}  {output_path.name}\n")
        
    logger.info(f"✅ Contamination baseline saved")
    logger.info(f"🔐 Baseline hash: {baseline_hash}")


def generate_summary_report(baseline: Dict[str, Any], logger: logging.Logger) -> str:
    """Generate human-readable summary report"""
    
    report = f"""
# XBOM Contamination Protocol - Execution Summary

**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(baseline['timestamp']))}

## Experiment Coverage

- **Total Experiments**: {baseline['statistics']['total_experiments']}
- **Experiments Analyzed**: {', '.join(baseline['experiments'].keys())}

## Dependency Analysis

- **Unique Imports**: {baseline['statistics']['unique_imports']}
  - Key Libraries: {', '.join(baseline['dependencies']['unique_imports'][:10])}{'...' if len(baseline['dependencies']['unique_imports']) > 10 else ''}

- **Dataset Access Patterns**: {baseline['statistics']['dataset_access_types']}
  - Access Types: {', '.join(baseline['dependencies']['dataset_patterns'])}

- **Configuration Files**: {baseline['statistics']['config_file_types']} 
  - File Types: {', '.join(baseline['dependencies']['config_patterns'])}

- **Environment Variables**: {baseline['statistics']['environment_variables']}
  - Variables: {', '.join(baseline['dependencies']['env_vars'])}

- **Random Seeds**: {baseline['statistics']['seed_types']}
  - Seed Types: {', '.join(baseline['dependencies']['seed_patterns'])}

## Cryptographic Signatures

All experiments have been cryptographically signed for tamper detection:
"""
    
    for exp_name, signature in baseline['signatures'].items():
        report += f"- **{exp_name}**: `{signature[:16]}...{signature[-16:]}`\n"
        
    report += f"""
## Usage

The generated XBOM files and contamination baseline can be used for:

1. **Contamination Detection**: Compare future experiment scans against this baseline
2. **Provenance Tracking**: Full dependency lineage for each experiment  
3. **Integrity Verification**: Cryptographic signatures prevent tampering
4. **Change Detection**: Monitor modifications to experiment dependencies

## Files Generated

- `provenance/xbom/*.json` - Individual experiment XBOMs
- `provenance/contamination_baseline.json` - Master baseline for comparison
- `provenance/contamination_baseline.sha256` - Integrity hash

## Next Steps

1. Integrate XBOM scanning into CI/CD pipeline
2. Set up automated contamination detection alerts
3. Review baseline for unexpected dependencies
4. Establish XBOM update procedures

---
*Generated by XBOM Contamination Protocol v1.0*
"""
    
    return report


def main():
    """Main contamination protocol execution"""
    parser = argparse.ArgumentParser(
        description="XBOM Contamination Protocol - Step 4 Implementation"
    )
    parser.add_argument("--experiments-dir", type=Path, default="experiments",
                       help="Directory containing experiment scripts")
    parser.add_argument("--output-dir", type=Path, default="provenance/xbom",
                       help="Output directory for XBOM files")
    parser.add_argument("--baseline-output", type=Path, default="provenance/contamination_baseline.json",
                       help="Output path for contamination baseline")
    parser.add_argument("--report-output", type=Path, default="artifacts/xbom_contamination_report.md",
                       help="Output path for summary report")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    logger.info("🚀 Starting XBOM Contamination Protocol (Step 4)")
    
    # Validate prerequisites
    if not validate_prerequisites(logger):
        logger.error("❌ Prerequisites validation failed")
        sys.exit(1)
        
    # Generate XBOMs
    if not generate_xboms(args.experiments_dir, args.output_dir, logger):
        logger.error("❌ XBOM generation failed")
        sys.exit(1)
        
    # Validate XBOMs
    if not validate_xboms(args.output_dir, logger):
        logger.error("❌ XBOM validation failed")
        sys.exit(1)
        
    # Generate contamination baseline
    baseline = generate_contamination_baseline(args.output_dir, logger)
    
    # Save baseline
    save_contamination_baseline(baseline, args.baseline_output, logger)
    
    # Generate and save report
    report = generate_summary_report(baseline, logger)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_output, 'w') as f:
        f.write(report)
        
    logger.info(f"📝 Summary report saved to {args.report_output}")
    
    # Final success message
    logger.info("🎉 XBOM Contamination Protocol completed successfully!")
    logger.info(f"📊 Analyzed {baseline['statistics']['total_experiments']} experiments")
    logger.info(f"🔍 Detected {baseline['statistics']['unique_imports']} unique dependencies")
    logger.info(f"🔐 Generated cryptographic signatures for tamper detection")
    
    print("\n" + "="*60)
    print("✅ CONTAMINATION PROTOCOL STEP 4 COMPLETE")
    print("="*60)
    print(f"XBOMs Generated: {len(list(args.output_dir.glob('*.json')))}")
    print(f"Baseline Created: {args.baseline_output}")
    print(f"Report Available: {args.report_output}")
    print("="*60)


if __name__ == "__main__":
    main()