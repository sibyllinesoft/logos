#!/usr/bin/env python3
"""
ECE Bounds Validation Gate - P1 Calibration Fix CI Integration

Validates that Expected Calibration Error (ECE) is within acceptable bounds
for all CRM index types. This restores the ECE validation that was lost
during L32 gate failures.

Usage:
    python scripts/validate_ece_bounds.py
    python scripts/validate_ece_bounds.py --max-ece 0.08 --telemetry-path artifacts/metrics/crm_actions.jsonl

Exit codes:
    0: All ECE bounds pass validation
    1: ECE validation failed
    2: Error in validation process
"""

import sys
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.crm_calibration import CRMIsotonicCalibrator, CRMCalibrationConfig
from lrm.planner.transitions_crm import create_crm_transitions

logger = logging.getLogger(__name__)

def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def validate_ece_bounds(config: CRMCalibrationConfig, verbose: bool = False) -> Dict[str, Any]:
    """
    Validate ECE bounds using isotonic calibration system.
    
    Args:
        config: CRM calibration configuration
        verbose: Enable verbose logging
        
    Returns:
        Validation results dictionary
    """
    # Create isotonic calibrator
    calibrator = CRMIsotonicCalibrator(config)
    
    if verbose:
        logger.info(f"Mining expand events from {config.telemetry_path}")
    
    # Mine expand events from telemetry
    expand_events = calibrator.mine_expand_events()
    
    if not expand_events:
        return {
            "status": "no_data",
            "error": "No expand events found in telemetry for ECE validation",
            "passes": False
        }
    
    if verbose:
        logger.info(f"Found {len(expand_events)} expand events")
    
    # Fit isotonic calibration
    calibrations = calibrator.fit_isotonic_calibration(expand_events)
    
    if not calibrations:
        return {
            "status": "no_calibration",
            "error": "Failed to fit isotonic calibrations",
            "passes": False
        }
    
    # Validate ECE bounds
    validation = calibrator.validate_ece_bounds()
    
    if verbose:
        logger.info(f"ECE validation result: {validation}")
    
    return {
        "status": "validated",
        "expand_events_count": len(expand_events),
        "calibrations_fitted": len(calibrations),
        "validation": validation,
        "passes": validation["overall_pass"]
    }

def main():
    """Main ECE validation gate function."""
    parser = argparse.ArgumentParser(
        description="ECE Bounds Validation Gate for P1 Calibration Fix"
    )
    
    parser.add_argument(
        "--max-ece",
        type=float,
        default=0.08,
        help="Maximum acceptable ECE (default: 0.08 = V8A + 0.5%%)"
    )
    
    parser.add_argument(
        "--telemetry-path", 
        type=str,
        default="artifacts/metrics/crm_actions.jsonl",
        help="Path to CRM actions telemetry file"
    )
    
    parser.add_argument(
        "--calibration-path",
        type=str,
        default="artifacts/calibration/crm_isotonic_calibration.json",
        help="Path to save/load calibration data"
    )
    
    parser.add_argument(
        "--min-samples",
        type=int,
        default=50,
        help="Minimum samples per index type for validation"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--force-refit",
        action="store_true",
        help="Force calibration refit even with existing data"
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    logger.info("P1 Calibration Fix - ECE Bounds Validation Gate")
    logger.info("=" * 50)
    
    # Create configuration
    config = CRMCalibrationConfig(
        ece_max_acceptable=args.max_ece,
        telemetry_path=args.telemetry_path,
        calibration_path=args.calibration_path,
        min_samples_per_bin=args.min_samples,
        shrinkage_threshold=args.min_samples * 2
    )
    
    # Check if telemetry file exists
    telemetry_path = Path(args.telemetry_path)
    if not telemetry_path.exists():
        logger.error(f"Telemetry file not found: {telemetry_path}")
        logger.error("Cannot validate ECE bounds without CRM action telemetry")
        return 2
    
    # Run ECE validation
    try:
        result = validate_ece_bounds(config, args.verbose)
        
        # Print results
        print("\nECE Validation Results:")
        print(f"  Status: {result['status']}")
        
        if result['status'] == 'validated':
            validation = result['validation']
            print(f"  Overall Pass: {validation['overall_pass']}")
            print(f"  Max Acceptable ECE: {config.ece_max_acceptable}")
            print(f"  Expand Events: {result['expand_events_count']}")
            print(f"  Calibrations Fitted: {result['calibrations_fitted']}")
            
            # Per-index results
            if 'per_index_results' in validation:
                print("\n  Per-Index ECE Results:")
                for index_type, index_result in validation['per_index_results'].items():
                    status_icon = "✅" if index_result['passes'] else "❌"
                    print(f"    {status_icon} {index_type}: "
                          f"ECE={index_result['ece_score']:.4f}, "
                          f"samples={index_result['n_samples']}")
            
            # Summary
            if 'summary' in validation:
                summary = validation['summary']
                print(f"\n  Summary:")
                print(f"    Max ECE: {summary['max_ece']:.4f}")
                print(f"    Failing Indices: {summary['failing_indices']}")
        
        elif result['status'] in ['no_data', 'no_calibration']:
            print(f"  Error: {result['error']}")
        
        # Return appropriate exit code
        if result['passes']:
            print(f"\n✅ ECE validation PASSED - all indices within bounds")
            return 0
        else:
            print(f"\n❌ ECE validation FAILED - some indices exceed bounds")
            if result['status'] == 'validated':
                failing = result['validation']['summary']['failing_indices']
                print(f"   Failing indices: {failing}")
            return 1
            
    except Exception as e:
        logger.error(f"ECE validation failed with error: {e}")
        return 2

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)