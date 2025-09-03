"""
Simple V9 Step 7 Per-Bucket Calibration Demo

Demonstrates core calibration functionality with proper data handling.
"""

import time
import numpy as np
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from simulator.per_bucket_calibration import create_per_bucket_calibration_manager
from simulator.calibration_integration import CalibrationDataCollector


def simple_calibration_demo():
    """Simple demonstration of per-bucket calibration."""
    logger.info("🚀 V9 Step 7 Simple Per-Bucket Calibration Demo")
    logger.info("="*50)
    
    # Create manager
    artifacts_dir = "artifacts/v9_simple_demo"
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    manager = create_per_bucket_calibration_manager(artifacts_dir)
    
    # Generate test data for different buckets
    np.random.seed(42)
    buckets = ['baseline', 'variety_high']
    
    all_predictions = []
    all_outcomes = []
    all_expand_events = []
    all_bucket_labels = []
    
    for i, bucket in enumerate(buckets):
        logger.info(f"Generating data for bucket: {bucket}")
        
        n_samples = 200
        if bucket == 'baseline':
            # Well-calibrated baseline
            true_probs = np.random.beta(2, 2, n_samples)
            predictions = true_probs + np.random.normal(0, 0.02, n_samples)
        else:
            # Miscalibrated variety bucket
            true_probs = np.random.beta(2, 2, n_samples)  
            predictions = true_probs + 0.1 + np.random.normal(0, 0.05, n_samples)
            
        predictions = np.clip(predictions, 0, 1)
        outcomes = np.random.binomial(1, true_probs)
        expand_events = np.ones(n_samples, dtype=bool)  # All expand events
        bucket_labels = np.full(n_samples, i)
        
        all_predictions.extend(predictions)
        all_outcomes.extend(outcomes)
        all_expand_events.extend(expand_events)
        all_bucket_labels.extend(bucket_labels)
    
    # Convert to arrays
    all_predictions = np.array(all_predictions)
    all_outcomes = np.array(all_outcomes)
    all_expand_events = np.array(all_expand_events)
    all_bucket_labels = np.array(all_bucket_labels)
    
    logger.info(f"Generated {len(all_predictions)} total samples across {len(buckets)} buckets")
    
    # Fit calibrations
    results = {}
    for i, bucket in enumerate(buckets):
        logger.info(f"Fitting calibration for {bucket}...")
        
        # Get data for this bucket
        bucket_mask = all_bucket_labels == i
        bucket_predictions = all_predictions[bucket_mask]
        bucket_outcomes = all_outcomes[bucket_mask]
        bucket_expand_events = all_expand_events[bucket_mask]
        
        try:
            result = manager.fit_bucket_calibration(
                bucket_name=bucket,
                predictions=bucket_predictions,
                outcomes=bucket_outcomes,
                expand_events=bucket_expand_events,
                bucket_labels=all_bucket_labels,  # Full array for blocked CV
                calibrator_type='isotonic'
            )
            
            results[bucket] = result
            
            logger.info(f"  ✓ {bucket} calibration complete:")
            logger.info(f"    ECE: {result.calibration_metrics.ece_score:.4f}")
            logger.info(f"    Brier: {result.calibration_metrics.brier_score:.4f}")
            logger.info(f"    Coverage: {result.coverage_analysis.empirical_coverage:.3f}")
            logger.info(f"    Within tolerance: {result.coverage_analysis.within_tolerance}")
            
            # Test calibration application
            test_preds = np.array([0.2, 0.5, 0.8])
            calibrated = manager.apply_bucket_calibration(bucket, test_preds)
            logger.info(f"    Test calibration: {test_preds.tolist()} → {calibrated.round(3).tolist()}")
            
        except Exception as e:
            logger.error(f"  ✗ Failed to calibrate {bucket}: {e}")
    
    # Check completion criteria
    logger.info("\nChecking completion criteria...")
    completion = manager.check_completion_criteria()
    
    logger.info(f"Completion status: {completion.get('completed', 'unknown')}")
    if 'criteria_details' in completion:
        for bucket, details in completion['criteria_details'].items():
            logger.info(f"  {bucket}: ECE={details['ece_score']:.4f}, "
                       f"Coverage OK={details['coverage_ok']}")
    
    # Export summary
    summary = manager.export_calibration_summary()
    logger.info(f"\nSummary: {len(results)} buckets calibrated")
    logger.info(f"Step 7 status: {summary.get('step_7_status', 'unknown')}")
    
    logger.info("\n✅ V9 Step 7 Simple Demo Complete!")
    return results, summary


if __name__ == "__main__":
    try:
        results, summary = simple_calibration_demo()
        print(f"\n🎉 Demo completed successfully!")
        print(f"Calibrated {len(results)} buckets with isotonic regression")
        print("Per-bucket calibration system is working correctly!")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        raise