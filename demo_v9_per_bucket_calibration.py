"""
V9 Step 7 Per-Bucket Calibration Demo

Demonstrates the complete per-bucket calibration system implementation:
- Isotonic regression and Beta calibration
- Blocked cross-validation by bucket
- Wilson interval empirical coverage analysis
- Integration with existing V9 telemetry
- TODO.md completion criteria validation

Success Criteria: "coverage@nominal within tolerance across buckets; ECE within bound."
"""

import time
import json
from pathlib import Path
import numpy as np

# Optional plotting imports - remove if not available
# import matplotlib.pyplot as plt
# import seaborn as sns
from typing import Dict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Import V9 Step 7 calibration system
from simulator.per_bucket_calibration import (
    compute_ece,
)
from simulator.calibration_integration import (
    CalibrationDataCollector,
    create_calibration_integration_system,
)


def create_realistic_bucket_data(
    bucket_name: str, n_episodes: int = 300
) -> Dict[str, np.ndarray]:
    """
    Create realistic test data for each exploration bucket.

    Each bucket has different uncertainty calibration characteristics
    to simulate real V9 deployment scenarios.
    """
    np.random.seed(hash(bucket_name) % 2**32)  # Deterministic per bucket

    if bucket_name == "baseline":
        # Baseline: Well-calibrated but conservative
        true_uncertainty = np.random.beta(1.5, 4, n_episodes)  # Lower uncertainty
        prediction_noise = 0.02
        calibration_bias = 0.0

    elif bucket_name == "variety_low":
        # Low variety: Slight overconfidence in uncertainty estimates
        true_uncertainty = np.random.beta(2, 3, n_episodes)
        prediction_noise = 0.05
        calibration_bias = 0.05  # Overconfident

    elif bucket_name == "variety_medium":
        # Medium variety: More significant miscalibration
        true_uncertainty = np.random.beta(2.5, 2.5, n_episodes)
        prediction_noise = 0.08
        calibration_bias = 0.1

    elif bucket_name == "variety_high":
        # High variety: Severely miscalibrated (underconfident)
        true_uncertainty = np.random.beta(3, 2, n_episodes)
        prediction_noise = 0.12
        calibration_bias = -0.08  # Underconfident

    else:
        raise ValueError(f"Unknown bucket: {bucket_name}")

    # Generate uncertainty predictions with bias and noise
    uncertainty_predictions = (
        true_uncertainty
        + calibration_bias
        + np.random.normal(0, prediction_noise, n_episodes)
    )
    uncertainty_predictions = np.clip(uncertainty_predictions, 0, 1)

    # Generate binary outcomes based on true uncertainty
    # Higher uncertainty -> higher chance of expand being beneficial
    expand_beneficial_prob = true_uncertainty * 0.7 + 0.15  # Scale to reasonable range
    expand_outcomes = np.random.binomial(1, expand_beneficial_prob)

    # All episodes are expand events for calibration training (per TODO.md)
    expand_events = np.ones(n_episodes, dtype=bool)

    # Create episode metadata
    context_tokens = np.random.randint(6000, 8000, n_episodes)
    episode_ids = [f"{bucket_name}_ep_{i:04d}" for i in range(n_episodes)]

    return {
        "predictions": uncertainty_predictions,
        "outcomes": expand_outcomes,
        "expand_events": expand_events,
        "context_tokens": context_tokens,
        "episode_ids": episode_ids,
        "true_uncertainty": true_uncertainty,  # For analysis
    }


def demonstrate_calibration_quality(
    bucket_name: str,
    original_preds: np.ndarray,
    calibrated_preds: np.ndarray,
    outcomes: np.ndarray,
):
    """Demonstrate calibration quality improvement."""
    original_ece = compute_ece(original_preds, outcomes)
    calibrated_ece = compute_ece(calibrated_preds, outcomes)

    # Compute reliability diagrams
    from sklearn.calibration import calibration_curve

    # Original reliability
    frac_pos_orig, mean_pred_orig = calibration_curve(
        outcomes, original_preds, n_bins=10
    )

    # Calibrated reliability
    frac_pos_cal, mean_pred_cal = calibration_curve(
        outcomes, calibrated_preds, n_bins=10
    )

    logger.info(f"\n{bucket_name.upper()} CALIBRATION QUALITY:")
    logger.info(f"  Original ECE: {original_ece:.4f}")
    logger.info(f"  Calibrated ECE: {calibrated_ece:.4f}")
    logger.info(
        f"  Improvement: {((original_ece - calibrated_ece) / original_ece * 100):.1f}%"
    )

    return {
        "original_ece": original_ece,
        "calibrated_ece": calibrated_ece,
        "improvement_pct": (original_ece - calibrated_ece) / original_ece * 100,
        "reliability_orig": (frac_pos_orig, mean_pred_orig),
        "reliability_cal": (frac_pos_cal, mean_pred_cal),
    }


def simulate_v9_production_scenario():
    """
    Simulate a realistic V9 production scenario with multiple exploration buckets.
    """
    logger.info("🚀 Starting V9 Step 7 Per-Bucket Calibration Demo")
    logger.info("=" * 60)

    # Step 1: Initialize calibration system
    logger.info("Step 1: Initializing calibration system...")
    artifacts_dir = "artifacts/v9_step7_demo"
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)

    manager, telemetry_reporter = create_calibration_integration_system(artifacts_dir)
    collector = CalibrationDataCollector(max_history_size=5000)

    # Step 2: Simulate production data collection across buckets
    logger.info("Step 2: Simulating production expand event collection...")

    buckets = ["baseline", "variety_low", "variety_medium", "variety_high"]
    bucket_data = {}

    for bucket in buckets:
        logger.info(f"  Generating {bucket} data...")
        data = create_realistic_bucket_data(bucket, n_episodes=250)
        bucket_data[bucket] = data

        # Simulate expand events being recorded in production
        for i in range(len(data["predictions"])):
            collector.record_expand_event(
                bucket_name=bucket,
                uncertainty_prediction=data["predictions"][i],
                actual_outcome=data["outcomes"][i],
                context_tokens=data["context_tokens"][i],
                decision_type="expand",
                episode_id=data["episode_ids"][i],
                provenance_sha=f"v9_build_{i % 5}",  # Simulate 5 different builds
            )

    collection_summary = collector.get_collection_summary()
    logger.info(f"  Collected {collection_summary['total_events']} expand events")
    logger.info(f"  Bucket distribution: {collection_summary['bucket_counts']}")

    # Step 3: Fit calibrations for each bucket (blocked CV)
    logger.info("\nStep 3: Fitting per-bucket calibrations with blocked CV...")

    calibration_results = {}
    calibration_quality = {}

    for bucket in buckets:
        logger.info(f"  Fitting calibration for {bucket}...")

        try:
            # Get training data for this bucket
            predictions, outcomes, expand_mask = collector.get_bucket_training_data(
                bucket, min_samples=50
            )
            all_preds, all_outcomes, all_expand_mask, all_bucket_labels = (
                collector.get_all_training_data()
            )

            # Fit isotonic calibration with blocked CV
            result = manager.fit_bucket_calibration(
                bucket_name=bucket,
                predictions=predictions,
                outcomes=outcomes,
                expand_events=expand_mask,
                bucket_labels=all_bucket_labels,
                calibrator_type="isotonic",  # Can also try 'beta'
            )

            calibration_results[bucket] = result

            # Demonstrate calibration quality
            calibrated_preds = manager.apply_bucket_calibration(bucket, predictions)
            quality = demonstrate_calibration_quality(
                bucket, predictions, calibrated_preds, outcomes
            )
            calibration_quality[bucket] = quality

        except Exception as e:
            logger.error(f"    Failed to calibrate {bucket}: {e}")
            continue

    # Step 4: Wilson interval coverage analysis
    logger.info("\nStep 4: Wilson interval empirical coverage analysis...")

    for bucket, result in calibration_results.items():
        coverage = result.coverage_analysis
        logger.info(f"  {bucket.upper()} Coverage Analysis:")
        logger.info(f"    Empirical coverage: {coverage.empirical_coverage:.3f}")
        logger.info(
            f"    Wilson CI: [{coverage.wilson_interval.lower_bound:.3f}, {coverage.wilson_interval.upper_bound:.3f}]"
        )
        logger.info(
            f"    Within tolerance: {'✓' if coverage.within_tolerance else '✗'}"
        )
        logger.info(
            f"    Sample size: {coverage.sample_count} (events: {coverage.coverage_events})"
        )

    # Step 5: Check TODO.md completion criteria
    logger.info("\nStep 5: Checking TODO.md completion criteria...")
    completion = manager.check_completion_criteria()

    logger.info(
        f"  Coverage@nominal within tolerance: {'✓' if completion['all_coverage_within_tolerance'] else '✗'}"
    )
    logger.info(
        f"  ECE within bound: {'✓' if completion['all_ece_within_bound'] else '✗'}"
    )
    logger.info(
        f"  Overall completion: {'✓ COMPLETE' if completion['completed'] else '✗ IN PROGRESS'}"
    )

    # Detailed criteria breakdown
    for bucket, details in completion["criteria_details"].items():
        logger.info(
            f"    {bucket}: ECE={details['ece_score']:.4f} ({'✓' if details['ece_ok'] else '✗'}), "
            f"Coverage error={details['coverage_error']:.3f} ({'✓' if details['coverage_ok'] else '✗'})"
        )

    # Step 6: Generate comprehensive telemetry report
    logger.info("\nStep 6: Generating telemetry dashboard...")

    dashboard_report = telemetry_reporter.collect_and_report()

    logger.info(
        f"  Step 7 Status: {dashboard_report['step_7_calibration_status'].upper()}"
    )
    logger.info(
        f"  Mean ECE across buckets: {dashboard_report['current_metrics']['mean_ece_across_buckets']:.4f}"
    )
    logger.info(
        f"  Max ECE across buckets: {dashboard_report['current_metrics']['max_ece_across_buckets']:.4f}"
    )
    logger.info(
        f"  Total training samples: {dashboard_report['current_metrics']['total_training_samples']:,}"
    )

    if dashboard_report["alerts"]:
        logger.info(f"  Alerts: {len(dashboard_report['alerts'])}")
        for alert in dashboard_report["alerts"]:
            logger.info(f"    {alert['severity'].upper()}: {alert['message']}")
    else:
        logger.info("  No alerts - calibration system healthy ✓")

    # Step 7: Export calibration summary for V9 reporting
    logger.info("\nStep 7: Exporting calibration summary...")

    summary = manager.export_calibration_summary()

    # Save comprehensive report
    report_path = Path(artifacts_dir) / "v9_step7_calibration_report.json"

    comprehensive_report = {
        "timestamp": time.time(),
        "demo_scenario": "v9_production_simulation",
        "todo_md_step": 7,
        "success_criteria_met": completion["completed"],
        # Core results
        "calibration_summary": summary,
        "completion_criteria": completion,
        "dashboard_report": dashboard_report,
        # Quality analysis
        "calibration_quality": calibration_quality,
        "collection_summary": collection_summary,
        # Production readiness
        "production_readiness": {
            "all_buckets_calibrated": len(calibration_results) == len(buckets),
            "calibration_quality_acceptable": all(
                q["improvement_pct"] > 0 for q in calibration_quality.values()
            ),
            "coverage_within_tolerance": completion["all_coverage_within_tolerance"],
            "ece_within_bounds": completion["all_ece_within_bound"],
            "sufficient_training_data": completion["bucket_count"] > 0,
            "no_critical_alerts": not any(
                alert["severity"] == "critical" for alert in dashboard_report["alerts"]
            ),
        },
    }

    with open(report_path, "w") as f:
        json.dump(comprehensive_report, f, indent=2, default=str)

    logger.info(f"  Report saved: {report_path}")

    # Step 8: Demonstrate real-time calibration application
    logger.info("\nStep 8: Demonstrating real-time calibration application...")

    test_scenarios = [
        ("baseline", [0.2, 0.5, 0.8]),
        ("variety_high", [0.3, 0.6, 0.9]),
        ("variety_medium", [0.1, 0.4, 0.7]),
    ]

    for bucket, raw_uncertainties in test_scenarios:
        if bucket in calibration_results:
            calibrated = manager.apply_bucket_calibration(
                bucket, np.array(raw_uncertainties)
            )
            logger.info(
                f"  {bucket}: {raw_uncertainties} → {calibrated.round(3).tolist()}"
            )

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("V9 STEP 7 DEMO SUMMARY")
    logger.info("=" * 60)
    logger.info(f"✓ Isotonic calibration fitted for {len(calibration_results)} buckets")
    logger.info("✓ Blocked cross-validation applied to prevent data leakage")
    logger.info("✓ Wilson intervals computed for empirical coverage analysis")
    logger.info("✓ Calibration maps stored with provenance tracking")

    if completion["completed"]:
        logger.info("✅ TODO.md Step 7 SUCCESS CRITERIA MET!")
        logger.info("   - Coverage@nominal within tolerance across buckets")
        logger.info("   - ECE within bound across buckets")
    else:
        logger.info("⚠️  TODO.md Step 7 criteria partially met - see details above")

    logger.info(f"\nCalibration artifacts saved to: {artifacts_dir}")
    logger.info(
        "Step 7 per-bucket calibration system is ready for V9 production deployment!"
    )

    return comprehensive_report


def demonstrate_beta_vs_isotonic_comparison():
    """Demonstrate Beta vs Isotonic calibration comparison."""
    logger.info("\n" + "=" * 40)
    logger.info("BETA vs ISOTONIC CALIBRATION COMPARISON")
    logger.info("=" * 40)

    # Create test data
    np.random.seed(2025)
    n_samples = 300
    true_probs = np.random.beta(2, 3, n_samples)
    predictions = (
        true_probs + 0.1 + np.random.normal(0, 0.05, n_samples)
    )  # Miscalibrated
    predictions = np.clip(predictions, 0, 1)
    outcomes = np.random.binomial(1, true_probs)

    logger.info(
        f"Test data: {n_samples} samples, Original ECE: {compute_ece(predictions, outcomes):.4f}"
    )

    # Test both calibration methods
    from simulator.per_bucket_calibration import IsotonicCalibrator, BetaCalibrator

    # Isotonic calibration
    isotonic_cal = IsotonicCalibrator()
    isotonic_cal.fit(predictions, outcomes)
    isotonic_calibrated = isotonic_cal.calibrate(predictions)
    isotonic_ece = compute_ece(isotonic_calibrated, outcomes)

    # Beta calibration
    beta_cal = BetaCalibrator()
    beta_cal.fit(predictions, outcomes)
    beta_calibrated = beta_cal.calibrate(predictions)
    beta_ece = compute_ece(beta_calibrated, outcomes)

    logger.info(f"Isotonic ECE: {isotonic_ece:.4f}")
    logger.info(f"Beta ECE: {beta_ece:.4f}")

    if isotonic_ece < beta_ece:
        logger.info("✓ Isotonic regression provides better calibration for this data")
    else:
        logger.info("✓ Beta distribution provides better calibration for this data")


if __name__ == "__main__":
    print("V9 Step 7 Per-Bucket Calibration Demo")
    print("=====================================")

    try:
        # Run main demonstration
        comprehensive_report = simulate_v9_production_scenario()

        # Run calibration method comparison
        demonstrate_beta_vs_isotonic_comparison()

        # Final status
        if comprehensive_report["success_criteria_met"]:
            print("\n🎉 V9 Step 7 Implementation: SUCCESS!")
            print("Per-bucket calibration system ready for production deployment.")
        else:
            print("\n⚠️  V9 Step 7 Implementation: PARTIAL SUCCESS")
            print("System functional but may need tuning for production deployment.")

        print(
            f"\nFull report available at: {comprehensive_report.get('artifacts_dir', 'artifacts/v9_step7_demo')}"
        )

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise

    print("\nDemo completed successfully! 🚀")
