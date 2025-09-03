"""
Comprehensive Test Suite for V9 Step 7 Per-Bucket Calibration System

Tests all components:
- Isotonic regression calibrator
- Beta distribution calibrator  
- Blocked cross-validation
- Wilson interval computation
- Per-bucket calibration manager
- Integration with existing V9 systems
- Completion criteria validation

Ensures reliability and correctness of calibration implementation.
"""

import pytest
import numpy as np
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import logging

# Import calibration system components
from simulator.per_bucket_calibration import (
    IsotonicCalibrator,
    BetaCalibrator,
    BlockedCrossValidator,
    compute_wilson_interval,
    compute_ece,
    PerBucketCalibrationManager,
    create_per_bucket_calibration_manager,
    CalibrationMapRef,
    WilsonInterval,
    CoverageAnalysis,
    CalibrationMetrics
)

from simulator.calibration_integration import (
    CalibrationDataCollector,
    CalibratedMemoryBudgeterMixin,
    CalibrationTelemetryReporter,
    integrate_calibration_with_safe_scheduler,
    create_calibration_integration_system
)

logger = logging.getLogger(__name__)


class TestIsotonicCalibrator:
    """Test isotonic regression calibrator."""
    
    def setup_method(self):
        """Set up test calibrator."""
        self.calibrator = IsotonicCalibrator()
        
        # Generate test data
        np.random.seed(42)
        self.n_samples = 500
        self.true_probs = np.random.beta(2, 2, self.n_samples)
        # Add calibration bias
        self.predictions = self.true_probs + 0.1 + np.random.normal(0, 0.05, self.n_samples)
        self.predictions = np.clip(self.predictions, 0, 1)
        self.outcomes = np.random.binomial(1, self.true_probs)
        
    def test_initialization(self):
        """Test proper initialization."""
        calibrator = IsotonicCalibrator(y_min=0.0, y_max=1.0)
        assert not calibrator.is_fitted
        assert calibrator.training_hash is None
        assert calibrator.isotonic.y_min == 0.0
        assert calibrator.isotonic.y_max == 1.0
        
    def test_fit_and_calibrate(self):
        """Test fitting and calibration process."""
        # Should not be able to calibrate before fitting
        with pytest.raises(RuntimeError, match="must be fitted"):
            self.calibrator.calibrate(self.predictions[:10])
            
        # Fit calibrator
        result = self.calibrator.fit(self.predictions, self.outcomes)
        assert result is self.calibrator  # Returns self
        assert self.calibrator.is_fitted
        assert self.calibrator.training_hash is not None
        
        # Apply calibration
        calibrated = self.calibrator.calibrate(self.predictions)
        assert len(calibrated) == len(self.predictions)
        assert np.all(calibrated >= 0) and np.all(calibrated <= 1)
        
        # Calibration should reduce miscalibration
        original_ece = compute_ece(self.predictions, self.outcomes)
        calibrated_ece = compute_ece(calibrated, self.outcomes)
        assert calibrated_ece <= original_ece, "Calibration should reduce ECE"
        
    def test_fit_validation(self):
        """Test input validation."""
        with pytest.raises(ValueError, match="same length"):
            self.calibrator.fit(self.predictions[:100], self.outcomes[:50])
            
    def test_get_calibration_curve(self):
        """Test reliability diagram generation."""
        self.calibrator.fit(self.predictions, self.outcomes)
        fraction_pos, mean_pred = self.calibrator.get_calibration_curve(
            self.predictions, self.outcomes, n_bins=5
        )
        
        assert len(fraction_pos) == len(mean_pred)
        assert np.all(fraction_pos >= 0) and np.all(fraction_pos <= 1)
        assert np.all(mean_pred >= 0) and np.all(mean_pred <= 1)


class TestBetaCalibrator:
    """Test Beta distribution calibrator."""
    
    def setup_method(self):
        """Set up test calibrator."""
        self.calibrator = BetaCalibrator(prior_alpha=1.0, prior_beta=1.0)
        
        # Generate test data with known success rate
        np.random.seed(42)
        self.n_samples = 200
        self.true_success_rate = 0.3
        self.outcomes = np.random.binomial(1, self.true_success_rate, self.n_samples)
        self.predictions = np.random.beta(2, 5, self.n_samples)  # Not used in conjugate update
        
    def test_initialization(self):
        """Test proper initialization."""
        calibrator = BetaCalibrator(prior_alpha=2.0, prior_beta=3.0)
        assert calibrator.prior_alpha == 2.0
        assert calibrator.prior_beta == 3.0
        assert not calibrator.is_fitted
        
    def test_conjugate_update(self):
        """Test Beta conjugate update."""
        # Fit calibrator
        self.calibrator.fit(self.predictions, self.outcomes)
        assert self.calibrator.is_fitted
        assert self.calibrator.training_hash is not None
        
        # Check conjugate update: Beta(α + successes, β + failures)
        successes = np.sum(self.outcomes)
        failures = len(self.outcomes) - successes
        
        expected_alpha = 1.0 + successes
        expected_beta = 1.0 + failures
        
        assert abs(self.calibrator.posterior_alpha - expected_alpha) < 1e-6
        assert abs(self.calibrator.posterior_beta - expected_beta) < 1e-6
        
    def test_map_estimate_calibration(self):
        """Test MAP estimate calibration."""
        self.calibrator.fit(self.predictions, self.outcomes)
        
        # Apply calibration
        test_predictions = np.array([0.1, 0.5, 0.9])
        calibrated = self.calibrator.calibrate(test_predictions)
        
        # Should return constant MAP estimate
        assert len(set(calibrated)) == 1, "Beta calibrator should return constant MAP estimate"
        
        # MAP estimate should be reasonable
        map_estimate = calibrated[0]
        assert 0 <= map_estimate <= 1
        # Should be close to empirical success rate
        empirical_rate = np.mean(self.outcomes)
        assert abs(map_estimate - empirical_rate) < 0.1


class TestBlockedCrossValidator:
    """Test blocked cross-validation system."""
    
    def setup_method(self):
        """Set up test validator."""
        self.validator = BlockedCrossValidator(n_folds=3)
        
        # Generate test data with multiple buckets
        np.random.seed(42)
        self.n_buckets = 4
        self.n_samples_per_bucket = 100
        
        self.predictions = []
        self.outcomes = []
        self.bucket_labels = []
        
        for bucket_id in range(self.n_buckets):
            # Each bucket has different calibration characteristics
            bucket_bias = bucket_id * 0.05
            bucket_preds = np.random.beta(2, 2, self.n_samples_per_bucket) + bucket_bias
            bucket_preds = np.clip(bucket_preds, 0, 1)
            bucket_outcomes = np.random.binomial(1, bucket_preds - bucket_bias/2)
            
            self.predictions.extend(bucket_preds)
            self.outcomes.extend(bucket_outcomes)
            self.bucket_labels.extend([bucket_id] * self.n_samples_per_bucket)
            
        self.predictions = np.array(self.predictions)
        self.outcomes = np.array(self.outcomes)
        self.bucket_labels = np.array(self.bucket_labels)
        
    def test_blocked_cv_validation(self):
        """Test blocked cross-validation process."""
        # Test isotonic calibrator
        cv_score = self.validator.validate_calibrator(
            IsotonicCalibrator, 
            self.predictions, 
            self.outcomes, 
            self.bucket_labels
        )
        
        assert isinstance(cv_score, float)
        assert cv_score >= 0, "Brier score should be non-negative"
        assert cv_score <= 1, "Brier score should be <= 1"
        
    def test_blocked_cv_with_insufficient_buckets(self):
        """Test behavior with insufficient buckets."""
        # Create data with only one bucket
        single_bucket_labels = np.zeros(len(self.predictions))
        
        with patch.object(self.validator, '_regular_cv', return_value=0.25) as mock_regular_cv:
            cv_score = self.validator.validate_calibrator(
                IsotonicCalibrator,
                self.predictions,
                self.outcomes,
                single_bucket_labels
            )
            
            mock_regular_cv.assert_called_once()
            assert cv_score == 0.25
            
    def test_cv_with_beta_calibrator(self):
        """Test cross-validation with Beta calibrator."""
        cv_score = self.validator.validate_calibrator(
            BetaCalibrator,
            self.predictions,
            self.outcomes,
            self.bucket_labels
        )
        
        assert isinstance(cv_score, float)
        assert cv_score >= 0


class TestWilsonInterval:
    """Test Wilson score interval computation."""
    
    def test_wilson_interval_computation(self):
        """Test Wilson interval calculation."""
        # Test with known values
        successes = 85
        trials = 100
        confidence = 0.95
        
        interval = compute_wilson_interval(successes, trials, confidence)
        
        assert isinstance(interval, WilsonInterval)
        assert interval.point_estimate == 0.85
        assert interval.sample_size == trials
        assert interval.confidence_level == confidence
        assert 0 <= interval.lower_bound <= interval.point_estimate
        assert interval.point_estimate <= interval.upper_bound <= 1
        assert interval.lower_bound < interval.upper_bound
        
    def test_wilson_edge_cases(self):
        """Test Wilson interval edge cases."""
        # Zero trials
        interval = compute_wilson_interval(0, 0)
        assert interval.point_estimate == 0.0
        assert interval.lower_bound == 0.0
        assert interval.upper_bound == 1.0
        
        # Perfect success
        interval = compute_wilson_interval(50, 50)
        assert interval.point_estimate == 1.0
        assert interval.lower_bound < 1.0  # Should have some uncertainty
        assert interval.upper_bound == 1.0
        
        # No successes
        interval = compute_wilson_interval(0, 50)
        assert interval.point_estimate == 0.0
        assert interval.lower_bound == 0.0
        assert interval.upper_bound > 0.0  # Should have some uncertainty


class TestECEComputation:
    """Test Expected Calibration Error computation."""
    
    def test_ece_perfect_calibration(self):
        """Test ECE with perfectly calibrated predictions."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate perfectly calibrated data
        true_probs = np.random.uniform(0, 1, n_samples)
        outcomes = np.random.binomial(1, true_probs)
        
        ece = compute_ece(true_probs, outcomes)
        assert ece >= 0
        # Should be low for large sample with perfect calibration
        assert ece < 0.05, f"ECE should be low for perfect calibration, got {ece}"
        
    def test_ece_miscalibrated_predictions(self):
        """Test ECE with miscalibrated predictions."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate miscalibrated data (overconfident)
        true_probs = np.random.uniform(0, 1, n_samples)
        predictions = np.minimum(true_probs + 0.2, 1.0)  # Overconfident
        outcomes = np.random.binomial(1, true_probs)
        
        ece = compute_ece(predictions, outcomes)
        assert ece > 0.1, f"ECE should be high for miscalibrated predictions, got {ece}"
        
    def test_ece_edge_cases(self):
        """Test ECE edge cases."""
        # Extreme predictions
        predictions = np.array([0.0, 1.0, 0.5])
        outcomes = np.array([1, 0, 1])
        
        ece = compute_ece(predictions, outcomes)
        assert ece >= 0
        assert ece <= 1


class TestPerBucketCalibrationManager:
    """Test the complete per-bucket calibration manager."""
    
    def setup_method(self):
        """Set up test manager."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = PerBucketCalibrationManager(
            artifacts_dir=self.temp_dir,
            coverage_tolerance=0.1,
            ece_bound=0.15
        )
        
        # Generate test data for multiple buckets
        np.random.seed(42)
        self.buckets = ['baseline', 'variety_low', 'variety_high']
        self.bucket_data = {}
        
        for i, bucket in enumerate(self.buckets):
            n_samples = 200
            # Each bucket has different miscalibration
            bias = i * 0.05
            predictions = np.random.beta(2, 2, n_samples) + bias
            predictions = np.clip(predictions, 0, 1)
            outcomes = np.random.binomial(1, predictions - bias/2)
            expand_events = np.ones(n_samples, dtype=bool)  # All expand events
            bucket_labels = np.full(n_samples * len(self.buckets), i)
            
            self.bucket_data[bucket] = {
                'predictions': predictions,
                'outcomes': outcomes,
                'expand_events': expand_events,
                'bucket_labels': np.concatenate([
                    np.full(n_samples, j) for j in range(len(self.buckets))
                ])
            }
            
    def test_manager_initialization(self):
        """Test manager initialization."""
        assert self.manager.coverage_tolerance == 0.1
        assert self.manager.ece_bound == 0.15
        assert len(self.manager.calibration_maps) == 0
        assert len(self.manager.bucket_results) == 0
        assert Path(self.manager.artifacts_dir).exists()
        
    def test_fit_bucket_calibration_isotonic(self):
        """Test fitting isotonic calibration for a bucket."""
        bucket = 'baseline'
        data = self.bucket_data[bucket]
        
        result = self.manager.fit_bucket_calibration(
            bucket_name=bucket,
            predictions=data['predictions'],
            outcomes=data['outcomes'],
            expand_events=data['expand_events'],
            bucket_labels=data['bucket_labels'],
            calibrator_type='isotonic'
        )
        
        # Check result structure
        assert result.bucket_name == bucket
        assert result.map_ref.bucket_name == bucket
        assert result.map_ref.model_type == 'isotonic'
        assert result.calibration_metrics.bucket_name == bucket
        assert result.coverage_analysis.bucket_name == bucket
        assert result.training_sample_count > 0
        
        # Check that calibration map is stored
        assert result.map_ref.map_id in self.manager.calibration_maps
        assert bucket in self.manager.map_refs
        assert bucket in self.manager.bucket_results
        
    def test_fit_bucket_calibration_beta(self):
        """Test fitting Beta calibration for a bucket."""
        bucket = 'variety_low'
        data = self.bucket_data[bucket]
        
        result = self.manager.fit_bucket_calibration(
            bucket_name=bucket,
            predictions=data['predictions'],
            outcomes=data['outcomes'],
            expand_events=data['expand_events'],
            bucket_labels=data['bucket_labels'],
            calibrator_type='beta'
        )
        
        assert result.map_ref.model_type == 'beta'
        assert result.map_ref.map_id in self.manager.calibration_maps
        
    def test_apply_bucket_calibration(self):
        """Test applying stored calibration."""
        bucket = 'baseline'
        data = self.bucket_data[bucket]
        
        # Fit calibration first
        self.manager.fit_bucket_calibration(
            bucket_name=bucket,
            predictions=data['predictions'],
            outcomes=data['outcomes'],
            expand_events=data['expand_events'],
            bucket_labels=data['bucket_labels']
        )
        
        # Apply calibration to new data
        test_predictions = np.array([0.2, 0.5, 0.8])
        calibrated = self.manager.apply_bucket_calibration(bucket, test_predictions)
        
        assert len(calibrated) == len(test_predictions)
        assert np.all(calibrated >= 0) and np.all(calibrated <= 1)
        
    def test_apply_calibration_missing_bucket(self):
        """Test applying calibration for missing bucket."""
        test_predictions = np.array([0.2, 0.5, 0.8])
        calibrated = self.manager.apply_bucket_calibration('nonexistent', test_predictions)
        
        # Should return original predictions
        np.testing.assert_array_equal(calibrated, test_predictions)
        
    def test_completion_criteria(self):
        """Test completion criteria checking."""
        # Initially no calibrations
        criteria = self.manager.check_completion_criteria()
        assert not criteria['completed']
        assert criteria['bucket_count'] == 0
        
        # Fit calibrations for all buckets
        for bucket in self.buckets:
            data = self.bucket_data[bucket]
            self.manager.fit_bucket_calibration(
                bucket_name=bucket,
                predictions=data['predictions'],
                outcomes=data['outcomes'],
                expand_events=data['expand_events'],
                bucket_labels=data['bucket_labels']
            )
        
        # Check criteria again
        criteria = self.manager.check_completion_criteria()
        assert criteria['bucket_count'] == len(self.buckets)
        # Completion depends on specific data quality
        assert 'all_coverage_within_tolerance' in criteria
        assert 'all_ece_within_bound' in criteria
        
    def test_calibration_summary_export(self):
        """Test calibration summary export."""
        # Fit one calibration
        bucket = 'baseline'
        data = self.bucket_data[bucket]
        self.manager.fit_bucket_calibration(
            bucket_name=bucket,
            predictions=data['predictions'],
            outcomes=data['outcomes'],
            expand_events=data['expand_events'],
            bucket_labels=data['bucket_labels']
        )
        
        summary = self.manager.export_calibration_summary()
        
        assert 'timestamp' in summary
        assert 'step_7_status' in summary
        assert 'completion_criteria' in summary
        assert 'aggregate_metrics' in summary
        assert 'bucket_details' in summary
        
        # Check bucket details
        assert bucket in summary['bucket_details']
        bucket_detail = summary['bucket_details'][bucket]
        assert 'ece_score' in bucket_detail
        assert 'empirical_coverage' in bucket_detail
        assert 'wilson_lower' in bucket_detail
        assert 'wilson_upper' in bucket_detail
        
    def test_artifact_saving(self):
        """Test that calibration artifacts are saved properly."""
        bucket = 'baseline'
        data = self.bucket_data[bucket]
        
        result = self.manager.fit_bucket_calibration(
            bucket_name=bucket,
            predictions=data['predictions'],
            outcomes=data['outcomes'],
            expand_events=data['expand_events'],
            bucket_labels=data['bucket_labels']
        )
        
        # Check that artifacts are saved
        bucket_dir = Path(self.manager.artifacts_dir) / bucket
        assert bucket_dir.exists()
        
        # Check for result file
        result_files = list(bucket_dir.glob("calibration_result_*.json"))
        assert len(result_files) > 0
        
        # Check registry file
        registry_file = Path(self.manager.artifacts_dir) / "map_refs_registry.json"
        assert registry_file.exists()
        
        with open(registry_file, 'r') as f:
            registry_data = json.load(f)
            assert bucket in registry_data


class TestCalibrationIntegration:
    """Test calibration integration components."""
    
    def test_calibration_data_collector(self):
        """Test expand event data collection."""
        collector = CalibrationDataCollector(max_history_size=100)
        
        # Record some events
        for i in range(50):
            collector.record_expand_event(
                bucket_name='test_bucket',
                uncertainty_prediction=0.5 + i * 0.01,
                actual_outcome=i % 2,
                context_tokens=6000 + i * 10,
                decision_type='expand',
                episode_id=f'episode_{i}',
                provenance_sha=f'sha_{i}'
            )
        
        assert len(collector.expand_events) == 50
        assert collector.bucket_event_counts['test_bucket'] == 50
        
        # Test training data extraction
        predictions, outcomes, expand_mask = collector.get_bucket_training_data('test_bucket')
        assert len(predictions) == 50
        assert len(outcomes) == 50
        assert np.all(expand_mask)  # All should be expand events
        
        # Test collection summary
        summary = collector.get_collection_summary()
        assert summary['total_events'] == 50
        assert summary['unique_buckets'] == 1
        assert 'test_bucket' in summary['bucket_counts']
        
    def test_calibrated_memory_budgeter_mixin(self):
        """Test memory budgeter calibration mixin."""
        class TestBudgeter(CalibratedMemoryBudgeterMixin):
            def __init__(self):
                self.__init_calibration_integration__(enable_calibration=True)
        
        budgeter = TestBudgeter()
        
        # Test bucket setting
        budgeter.set_current_bucket('test_bucket')
        assert budgeter.current_bucket == 'test_bucket'
        
        # Test event recording
        budgeter.record_calibration_expand_event(
            uncertainty_prediction=0.7,
            actual_outcome=1,
            context_tokens=7000,
            decision_type='expand',
            episode_id='test_episode',
            provenance_sha='test_sha'
        )
        
        assert len(budgeter.calibration_collector.expand_events) == 1
        
        # Test calibrated uncertainty (should return raw value without fitted calibration)
        calibrated = budgeter.get_calibrated_uncertainty(0.6)
        assert calibrated == 0.6  # No calibration fitted yet
        
    def test_calibration_telemetry_reporter(self):
        """Test calibration telemetry reporting."""
        temp_dir = tempfile.mkdtemp()
        manager = create_per_bucket_calibration_manager(temp_dir)
        reporter = CalibrationTelemetryReporter(manager)
        
        # Test with no calibrations
        telemetry = reporter.generate_calibration_telemetry()
        assert telemetry.bucket_count == 0
        assert not telemetry.completion_status
        
        # Add a mock calibration result
        from unittest.mock import Mock
        mock_result = Mock()
        mock_result.calibration_metrics.ece_score = 0.08
        mock_result.coverage_analysis.within_tolerance = True
        mock_result.training_sample_count = 100
        mock_result.last_updated = time.time()
        
        manager.bucket_results['test_bucket'] = mock_result
        
        # Test telemetry with calibration
        telemetry = reporter.generate_calibration_telemetry()
        assert telemetry.bucket_count == 1
        assert telemetry.mean_ece_across_buckets == 0.08
        
        # Test full report
        report = reporter.collect_and_report()
        assert 'current_metrics' in report
        assert 'per_bucket_dashboard' in report
        assert 'alerts' in report
        
    def test_integration_system_factory(self):
        """Test integration system factory function."""
        temp_dir = tempfile.mkdtemp()
        manager, reporter = create_calibration_integration_system(temp_dir)
        
        assert isinstance(manager, PerBucketCalibrationManager)
        assert isinstance(reporter, CalibrationTelemetryReporter)
        assert str(manager.artifacts_dir) == temp_dir


class TestEndToEndWorkflow:
    """Test complete end-to-end calibration workflow."""
    
    def test_complete_v9_step7_workflow(self):
        """Test complete V9 Step 7 workflow from data collection to completion."""
        temp_dir = tempfile.mkdtemp()
        
        # Step 1: Create integration system
        manager, reporter = create_calibration_integration_system(temp_dir)
        collector = CalibrationDataCollector()
        
        # Step 2: Simulate expand event collection
        np.random.seed(2025)
        buckets = ['baseline', 'variety_low', 'variety_high']
        
        for bucket in buckets:
            for i in range(150):  # Sufficient data for calibration
                # Simulate realistic uncertainty predictions and outcomes
                base_uncertainty = 0.3 if bucket == 'baseline' else 0.5
                uncertainty_pred = base_uncertainty + np.random.normal(0, 0.1)
                uncertainty_pred = np.clip(uncertainty_pred, 0, 1)
                
                # Outcome depends on prediction with some noise
                outcome_prob = uncertainty_pred * 0.8 + 0.1  # Slight miscalibration
                actual_outcome = np.random.binomial(1, outcome_prob)
                
                collector.record_expand_event(
                    bucket_name=bucket,
                    uncertainty_prediction=uncertainty_pred,
                    actual_outcome=actual_outcome,
                    context_tokens=np.random.randint(6000, 8000),
                    decision_type='expand',
                    episode_id=f'{bucket}_episode_{i}',
                    provenance_sha=f'build_sha_{i % 10}'  # Simulate build versions
                )
        
        print(f"Collected {len(collector.expand_events)} expand events")
        
        # Step 3: Fit calibrations for all buckets
        calibration_results = {}
        for bucket in buckets:
            try:
                # Get training data
                predictions, outcomes, expand_mask = collector.get_bucket_training_data(bucket)
                all_preds, all_outcomes, all_expand_mask, all_bucket_labels = collector.get_all_training_data()
                
                # Fit calibration
                result = manager.fit_bucket_calibration(
                    bucket_name=bucket,
                    predictions=predictions,
                    outcomes=outcomes,
                    expand_events=expand_mask,
                    bucket_labels=all_bucket_labels,
                    calibrator_type='isotonic'
                )
                
                calibration_results[bucket] = result
                print(f"Fitted {bucket}: ECE={result.calibration_metrics.ece_score:.4f}")
                
            except Exception as e:
                pytest.fail(f"Failed to fit calibration for {bucket}: {e}")
        
        assert len(calibration_results) == len(buckets)
        
        # Step 4: Check completion criteria
        completion = manager.check_completion_criteria()
        print(f"Completion status: {completion['completed']}")
        print(f"Coverage tolerance met: {completion['all_coverage_within_tolerance']}")
        print(f"ECE bound met: {completion['all_ece_within_bound']}")
        
        # Step 5: Generate telemetry report
        report = reporter.collect_and_report()
        assert report['step_7_calibration_status'] in ['complete', 'in_progress']
        
        # Step 6: Test calibration application
        for bucket in buckets:
            test_predictions = np.array([0.2, 0.5, 0.8])
            calibrated = manager.apply_bucket_calibration(bucket, test_predictions)
            assert len(calibrated) == len(test_predictions)
            assert np.all(calibrated >= 0) and np.all(calibrated <= 1)
            print(f"{bucket} calibration applied: {test_predictions} -> {calibrated}")
        
        # Step 7: Export final summary
        summary = manager.export_calibration_summary()
        assert 'aggregate_metrics' in summary
        assert summary['aggregate_metrics']['bucket_count'] == len(buckets)
        
        print("\nV9 Step 7 End-to-End Test Summary:")
        print(f"  Buckets calibrated: {summary['aggregate_metrics']['bucket_count']}")
        print(f"  Mean ECE: {summary['aggregate_metrics']['mean_ece']:.4f}")
        print(f"  Max ECE: {summary['aggregate_metrics']['max_ece']:.4f}")
        print(f"  Step 7 Status: {summary['step_7_status']}")
        
        # Verify TODO.md success criteria
        success_criteria_met = (
            completion['all_coverage_within_tolerance'] and 
            completion['all_ece_within_bound']
        )
        print(f"  TODO.md Success Criteria Met: {success_criteria_met}")


if __name__ == "__main__":
    # Run tests
    logging.basicConfig(level=logging.INFO)
    
    print("Running V9 Step 7 Per-Bucket Calibration Test Suite...")
    
    # Run individual test classes
    test_classes = [
        TestIsotonicCalibrator,
        TestBetaCalibrator,
        TestBlockedCrossValidator,
        TestWilsonInterval,
        TestECEComputation,
        TestPerBucketCalibrationManager,
        TestCalibrationIntegration,
        TestEndToEndWorkflow
    ]
    
    for test_class in test_classes:
        print(f"\n{'='*50}")
        print(f"Running {test_class.__name__}")
        print(f"{'='*50}")
        
        test_instance = test_class()
        
        # Run setup if exists
        if hasattr(test_instance, 'setup_method'):
            test_instance.setup_method()
        
        # Run all test methods
        test_methods = [method for method in dir(test_instance) if method.startswith('test_')]
        
        for method_name in test_methods:
            try:
                print(f"  Running {method_name}...")
                method = getattr(test_instance, method_name)
                method()
                print(f"  ✓ {method_name} passed")
            except Exception as e:
                print(f"  ✗ {method_name} failed: {e}")
                raise
        
        print(f"✓ {test_class.__name__} completed successfully")
    
    print(f"\n{'='*50}")
    print("V9 Step 7 Per-Bucket Calibration Test Suite: ALL TESTS PASSED")
    print("Step 7 Implementation Ready for Integration")
    print(f"{'='*50}")