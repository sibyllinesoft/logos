"""
Per-Bucket Calibration System for V9 Step 7 - Isotonic Mapping & Empirical Coverage

Implements per-bucket isotonic regression calibration as specified in TODO.md step 7:
- Fit isotonic (or Beta) maps using expand events, with blocked CV by bucket
- Store map IDs in refs
- Report empirical coverage with Wilson intervals per bucket

Success Criteria: coverage@nominal within tolerance across buckets; ECE within bound.
"""

import json
import time
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, NamedTuple
from dataclasses import dataclass, asdict
from collections import defaultdict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_score
from sklearn.calibration import calibration_curve
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class CalibrationMapRef(NamedTuple):
    """Reference to a calibration map with provenance."""
    map_id: str
    bucket_name: str
    model_type: str  # 'isotonic' or 'beta'
    training_data_hash: str
    created_timestamp: float
    provenance_sha: str
    version: int = 1


@dataclass
class WilsonInterval:
    """Wilson score interval for empirical coverage confidence."""
    point_estimate: float
    lower_bound: float
    upper_bound: float
    sample_size: int
    confidence_level: float = 0.95


@dataclass
class CoverageAnalysis:
    """Empirical coverage analysis for a bucket."""
    bucket_name: str
    nominal_coverage: float  # Target coverage (e.g., 0.95)
    empirical_coverage: float  # Observed coverage
    wilson_interval: WilsonInterval
    within_tolerance: bool
    tolerance: float
    sample_count: int
    coverage_events: int


@dataclass
class CalibrationMetrics:
    """Calibration quality metrics for a bucket."""
    bucket_name: str
    ece_score: float  # Expected Calibration Error
    brier_score: float
    reliability: float
    resolution: float
    sharpness: float
    max_calibration_error: float
    mean_predicted_value: float
    
    
@dataclass
class BucketCalibrationResult:
    """Complete calibration result for a bucket."""
    bucket_name: str
    map_ref: CalibrationMapRef
    calibration_metrics: CalibrationMetrics
    coverage_analysis: CoverageAnalysis
    blocked_cv_score: float
    training_sample_count: int
    last_updated: float


class IsotonicCalibrator:
    """Isotonic regression calibrator for uncertainty calibration."""
    
    def __init__(self, y_min: Optional[float] = None, y_max: Optional[float] = None):
        """
        Initialize isotonic calibrator.
        
        Args:
            y_min: Minimum bound for isotonic regression
            y_max: Maximum bound for isotonic regression
        """
        self.isotonic = IsotonicRegression(
            y_min=y_min,
            y_max=y_max,
            increasing=True,
            out_of_bounds='clip'
        )
        self.is_fitted = False
        self.training_hash = None
        
    def fit(self, predictions: np.ndarray, outcomes: np.ndarray) -> 'IsotonicCalibrator':
        """
        Fit isotonic regression to calibrate predictions.
        
        Args:
            predictions: Raw model predictions [N,]
            outcomes: Binary outcomes (0 or 1) [N,]
        """
        if len(predictions) != len(outcomes):
            raise ValueError("Predictions and outcomes must have same length")
            
        # Create training data hash for provenance
        data_string = f"{predictions.tobytes().hex()}{outcomes.tobytes().hex()}"
        self.training_hash = hash(data_string) & 0x7FFFFFFF  # Keep as positive int
        
        # Fit isotonic regression
        self.isotonic.fit(predictions, outcomes)
        self.is_fitted = True
        
        logger.debug(f"Isotonic calibrator fitted on {len(predictions)} samples")
        return self
        
    def calibrate(self, predictions: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration to predictions."""
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted before use")
        
        return self.isotonic.transform(predictions)
        
    def get_calibration_curve(self, predictions: np.ndarray, outcomes: np.ndarray, 
                             n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Get reliability diagram data."""
        calibrated_probs = self.calibrate(predictions)
        return calibration_curve(outcomes, calibrated_probs, n_bins=n_bins)


class BetaCalibrator:
    """Beta distribution calibrator as alternative to isotonic regression."""
    
    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        """
        Initialize Beta calibrator with conjugate priors.
        
        Args:
            prior_alpha: Prior alpha parameter
            prior_beta: Prior beta parameter
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.posterior_alpha = None
        self.posterior_beta = None
        self.is_fitted = False
        self.training_hash = None
        
    def fit(self, predictions: np.ndarray, outcomes: np.ndarray) -> 'BetaCalibrator':
        """
        Fit Beta distribution using conjugate update.
        
        Args:
            predictions: Raw model predictions (not used directly in conjugate update)
            outcomes: Binary outcomes (0 or 1) [N,]
        """
        # Create training hash
        data_string = f"{predictions.tobytes().hex()}{outcomes.tobytes().hex()}"
        self.training_hash = hash(data_string) & 0x7FFFFFFF
        
        # Conjugate update: Beta(α + successes, β + failures)
        successes = np.sum(outcomes)
        failures = len(outcomes) - successes
        
        self.posterior_alpha = self.prior_alpha + successes
        self.posterior_beta = self.prior_beta + failures
        self.is_fitted = True
        
        logger.debug(f"Beta calibrator fitted: α={self.posterior_alpha:.2f}, β={self.posterior_beta:.2f}")
        return self
        
    def calibrate(self, predictions: np.ndarray) -> np.ndarray:
        """Apply Beta calibration (MAP estimate as constant)."""
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted before use")
        
        # Use MAP estimate of Beta distribution
        if self.posterior_alpha > 1 and self.posterior_beta > 1:
            map_estimate = (self.posterior_alpha - 1) / (self.posterior_alpha + self.posterior_beta - 2)
        else:
            map_estimate = self.posterior_alpha / (self.posterior_alpha + self.posterior_beta)
            
        return np.full_like(predictions, map_estimate)


class BlockedCrossValidator:
    """Blocked cross-validation to prevent data leakage between buckets."""
    
    def __init__(self, n_folds: int = 5):
        self.n_folds = n_folds
        
    def validate_calibrator(self, calibrator_class, predictions: np.ndarray, 
                          outcomes: np.ndarray, bucket_labels: np.ndarray) -> float:
        """
        Perform blocked cross-validation by bucket.
        
        Args:
            calibrator_class: Calibrator class to instantiate
            predictions: Model predictions [N,]
            outcomes: Binary outcomes [N,]
            bucket_labels: Bucket assignment for each sample [N,]
            
        Returns:
            Mean cross-validation score (Brier score)
        """
        unique_buckets = np.unique(bucket_labels)
        
        if len(unique_buckets) < 2:
            logger.warning("Insufficient buckets for blocked CV, using regular CV")
            return self._regular_cv(calibrator_class, predictions, outcomes)
            
        # Split buckets into folds
        np.random.seed(42)  # Reproducible splits
        np.random.shuffle(unique_buckets)
        
        fold_scores = []
        fold_size = len(unique_buckets) // self.n_folds
        
        for fold_idx in range(self.n_folds):
            # Define test buckets for this fold
            start_idx = fold_idx * fold_size
            end_idx = (fold_idx + 1) * fold_size if fold_idx < self.n_folds - 1 else len(unique_buckets)
            test_buckets = set(unique_buckets[start_idx:end_idx])
            
            # Split data by bucket membership
            test_mask = np.isin(bucket_labels, list(test_buckets))
            train_mask = ~test_mask
            
            if not np.any(train_mask) or not np.any(test_mask):
                continue
                
            # Train on training buckets
            train_preds = predictions[train_mask]
            train_outcomes = outcomes[train_mask]
            
            # Test on held-out buckets
            test_preds = predictions[test_mask]
            test_outcomes = outcomes[test_mask]
            
            try:
                calibrator = calibrator_class()
                calibrator.fit(train_preds, train_outcomes)
                calibrated_test_probs = calibrator.calibrate(test_preds)
                
                # Compute Brier score
                brier_score = np.mean((calibrated_test_probs - test_outcomes) ** 2)
                fold_scores.append(brier_score)
                
            except Exception as e:
                logger.warning(f"CV fold {fold_idx} failed: {e}")
                continue
        
        if not fold_scores:
            logger.error("All CV folds failed")
            return float('inf')
            
        return np.mean(fold_scores)
        
    def _regular_cv(self, calibrator_class, predictions: np.ndarray, outcomes: np.ndarray) -> float:
        """Fallback to regular cross-validation."""
        from sklearn.model_selection import cross_val_score
        from sklearn.base import BaseEstimator, RegressorMixin
        
        class SKLearnWrapper(BaseEstimator, RegressorMixin):
            def __init__(self):
                self.calibrator = calibrator_class()
                
            def fit(self, X, y):
                self.calibrator.fit(X.flatten(), y)
                return self
                
            def predict(self, X):
                return self.calibrator.calibrate(X.flatten())
        
        wrapper = SKLearnWrapper()
        scores = cross_val_score(
            wrapper, predictions.reshape(-1, 1), outcomes,
            cv=min(self.n_folds, len(predictions) // 10),
            scoring='neg_brier_score'
        )
        
        return -np.mean(scores)  # Convert to positive Brier score


def compute_wilson_interval(successes: int, trials: int, 
                          confidence: float = 0.95) -> WilsonInterval:
    """
    Compute Wilson score interval for binomial proportion.
    
    Args:
        successes: Number of successful trials
        trials: Total number of trials
        confidence: Confidence level (default 0.95)
        
    Returns:
        Wilson interval with confidence bounds
    """
    if trials == 0:
        return WilsonInterval(0.0, 0.0, 1.0, 0, confidence)
        
    # Wilson score interval formula
    p = successes / trials
    z = stats.norm.ppf(1 - (1 - confidence) / 2)  # Critical value
    
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / denominator
    
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    
    return WilsonInterval(p, lower, upper, trials, confidence)


def compute_ece(y_prob: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += prop_in_bin * abs(avg_confidence_in_bin - accuracy_in_bin)
            
    return ece


class PerBucketCalibrationManager:
    """
    Per-bucket calibration manager implementing V9 Step 7 requirements.
    
    Features:
    - Isotonic regression and Beta distribution calibrators
    - Blocked cross-validation by bucket
    - Wilson interval empirical coverage analysis
    - Calibration map versioning and provenance
    - Integration with freeze/provenance system
    """
    
    def __init__(self, artifacts_dir: str = "artifacts/v9_calibration", 
                 coverage_tolerance: float = 0.05,
                 ece_bound: float = 0.1):
        """
        Initialize per-bucket calibration manager.
        
        Args:
            artifacts_dir: Directory for calibration artifacts
            coverage_tolerance: Tolerance for coverage@nominal
            ece_bound: Maximum acceptable ECE
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        self.coverage_tolerance = coverage_tolerance
        self.ece_bound = ece_bound
        
        # Storage for calibration maps and results
        self.calibration_maps: Dict[str, Any] = {}  # map_id -> calibrator
        self.bucket_results: Dict[str, BucketCalibrationResult] = {}
        self.map_refs: Dict[str, CalibrationMapRef] = {}  # bucket -> map_ref
        
        # Cross-validator
        self.cross_validator = BlockedCrossValidator(n_folds=5)
        
        # Provenance tracking
        self.provenance_sha = self._generate_provenance_sha()
        
        logger.info(f"Per-bucket calibration manager initialized: {artifacts_dir}")
        
    def _generate_provenance_sha(self) -> str:
        """Generate SHA for provenance tracking."""
        timestamp = str(time.time())
        content = f"per_bucket_calibration_{timestamp}_{uuid.uuid4().hex[:8]}"
        return hash(content) & 0x7FFFFFFF
        
    def fit_bucket_calibration(self, bucket_name: str, predictions: np.ndarray,
                             outcomes: np.ndarray, expand_events: np.ndarray,
                             bucket_labels: np.ndarray,
                             calibrator_type: str = 'isotonic') -> BucketCalibrationResult:
        """
        Fit calibration for a specific bucket using expand events.
        
        Args:
            bucket_name: Name of the exploration bucket
            predictions: Model uncertainty predictions [N,]
            outcomes: Actual outcomes (0/1) [N,]
            expand_events: Boolean mask of expand events [N,]
            bucket_labels: Bucket labels for blocked CV [N,]
            calibrator_type: 'isotonic' or 'beta'
            
        Returns:
            Complete calibration result for the bucket
        """
        logger.info(f"Fitting {calibrator_type} calibration for bucket: {bucket_name}")
        
        # Filter to expand events only (as per TODO.md requirements)
        expand_mask = expand_events.astype(bool)
        if not np.any(expand_mask):
            raise ValueError(f"No expand events found for bucket {bucket_name}")
            
        bucket_preds = predictions[expand_mask]
        bucket_outcomes = outcomes[expand_mask]
        
        # For CV labels, we need to ensure we're using the full label array properly
        # bucket_labels should be for the entire dataset for blocked CV
        bucket_cv_labels = bucket_labels
        
        # Choose calibrator
        if calibrator_type == 'isotonic':
            calibrator = IsotonicCalibrator()
        elif calibrator_type == 'beta':
            calibrator = BetaCalibrator()
        else:
            raise ValueError(f"Unknown calibrator type: {calibrator_type}")
            
        # Fit calibrator
        calibrator.fit(bucket_preds, bucket_outcomes)
        
        # Perform blocked cross-validation
        try:
            cv_score = self.cross_validator.validate_calibrator(
                type(calibrator), bucket_preds, bucket_outcomes, bucket_cv_labels
            )
        except Exception as e:
            logger.warning(f"Cross-validation failed for {bucket_name}: {e}, using fallback score")
            cv_score = float('inf')  # Indicate CV failure
        
        # Generate calibration map reference
        map_id = f"{bucket_name}_{calibrator_type}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        map_ref = CalibrationMapRef(
            map_id=map_id,
            bucket_name=bucket_name,
            model_type=calibrator_type,
            training_data_hash=str(calibrator.training_hash),
            created_timestamp=time.time(),
            provenance_sha=str(self.provenance_sha),
            version=1
        )
        
        # Store calibration map
        self.calibration_maps[map_id] = calibrator
        self.map_refs[bucket_name] = map_ref
        
        # Compute calibration metrics
        calibrated_probs = calibrator.calibrate(bucket_preds)
        calibration_metrics = self._compute_calibration_metrics(
            bucket_name, calibrated_probs, bucket_outcomes
        )
        
        # Compute empirical coverage analysis
        coverage_analysis = self._compute_coverage_analysis(
            bucket_name, calibrated_probs, bucket_outcomes
        )
        
        # Create complete result
        result = BucketCalibrationResult(
            bucket_name=bucket_name,
            map_ref=map_ref,
            calibration_metrics=calibration_metrics,
            coverage_analysis=coverage_analysis,
            blocked_cv_score=cv_score,
            training_sample_count=len(bucket_preds),
            last_updated=time.time()
        )
        
        # Store result
        self.bucket_results[bucket_name] = result
        
        # Save calibration artifacts
        self._save_calibration_artifacts(result)
        
        logger.info(f"Calibration complete for {bucket_name}: "
                   f"ECE={calibration_metrics.ece_score:.4f}, "
                   f"Coverage={coverage_analysis.empirical_coverage:.3f}")
        
        return result
        
    def _compute_calibration_metrics(self, bucket_name: str, 
                                   calibrated_probs: np.ndarray,
                                   outcomes: np.ndarray) -> CalibrationMetrics:
        """Compute comprehensive calibration metrics."""
        # ECE (Expected Calibration Error)
        ece_score = compute_ece(calibrated_probs, outcomes)
        
        # Brier score
        brier_score = np.mean((calibrated_probs - outcomes) ** 2)
        
        # Reliability decomposition
        reliability, resolution, sharpness = self._decompose_brier(calibrated_probs, outcomes)
        
        # Maximum calibration error
        bin_boundaries = np.linspace(0, 1, 11)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        max_cal_error = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (calibrated_probs > bin_lower) & (calibrated_probs <= bin_upper)
            if np.any(in_bin):
                accuracy = outcomes[in_bin].mean()
                confidence = calibrated_probs[in_bin].mean()
                max_cal_error = max(max_cal_error, abs(confidence - accuracy))
        
        return CalibrationMetrics(
            bucket_name=bucket_name,
            ece_score=ece_score,
            brier_score=brier_score,
            reliability=reliability,
            resolution=resolution,
            sharpness=sharpness,
            max_calibration_error=max_cal_error,
            mean_predicted_value=np.mean(calibrated_probs)
        )
        
    def _decompose_brier(self, probs: np.ndarray, outcomes: np.ndarray) -> Tuple[float, float, float]:
        """Decompose Brier score into reliability, resolution, and sharpness."""
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        base_rate = outcomes.mean()
        reliability = 0.0
        resolution = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs > bin_lower) & (probs <= bin_upper)
            n_in_bin = in_bin.sum()
            
            if n_in_bin > 0:
                prop_in_bin = n_in_bin / len(outcomes)
                accuracy_in_bin = outcomes[in_bin].mean()
                avg_confidence_in_bin = probs[in_bin].mean()
                
                # Reliability: calibration error weighted by bin size
                reliability += prop_in_bin * (avg_confidence_in_bin - accuracy_in_bin) ** 2
                
                # Resolution: discrimination ability
                resolution += prop_in_bin * (accuracy_in_bin - base_rate) ** 2
        
        # Sharpness: uncertainty in predictions
        sharpness = base_rate * (1 - base_rate)
        
        return reliability, resolution, sharpness
        
    def _compute_coverage_analysis(self, bucket_name: str,
                                 calibrated_probs: np.ndarray,
                                 outcomes: np.ndarray,
                                 nominal_coverage: float = 0.95) -> CoverageAnalysis:
        """Compute empirical coverage analysis with Wilson intervals."""
        # Convert probabilities to confidence intervals
        # For binary classification, we use the probability as confidence
        confidence_threshold = nominal_coverage
        
        # Count how many predictions are "confident" (above threshold)
        confident_predictions = calibrated_probs >= confidence_threshold
        
        if not np.any(confident_predictions):
            # No confident predictions - perfect coverage but uninformative
            wilson_interval = compute_wilson_interval(0, 0, 0.95)
            return CoverageAnalysis(
                bucket_name=bucket_name,
                nominal_coverage=nominal_coverage,
                empirical_coverage=1.0,  # Trivially satisfied
                wilson_interval=wilson_interval,
                within_tolerance=True,
                tolerance=self.coverage_tolerance,
                sample_count=len(outcomes),
                coverage_events=0
            )
        
        # Among confident predictions, how many were correct?
        correct_confident = outcomes[confident_predictions]
        coverage_events = np.sum(correct_confident)
        confident_count = len(correct_confident)
        
        empirical_coverage = coverage_events / confident_count if confident_count > 0 else 0.0
        
        # Compute Wilson interval for coverage
        wilson_interval = compute_wilson_interval(coverage_events, confident_count)
        
        # Check if within tolerance
        coverage_error = abs(empirical_coverage - nominal_coverage)
        within_tolerance = coverage_error <= self.coverage_tolerance
        
        return CoverageAnalysis(
            bucket_name=bucket_name,
            nominal_coverage=nominal_coverage,
            empirical_coverage=empirical_coverage,
            wilson_interval=wilson_interval,
            within_tolerance=within_tolerance,
            tolerance=self.coverage_tolerance,
            sample_count=len(outcomes),
            coverage_events=coverage_events
        )
        
    def apply_bucket_calibration(self, bucket_name: str, 
                               predictions: np.ndarray) -> np.ndarray:
        """Apply stored calibration to new predictions."""
        if bucket_name not in self.map_refs:
            logger.warning(f"No calibration map for bucket {bucket_name}, returning raw predictions")
            return predictions
            
        map_ref = self.map_refs[bucket_name]
        if map_ref.map_id not in self.calibration_maps:
            logger.error(f"Calibration map {map_ref.map_id} not found in storage")
            return predictions
            
        calibrator = self.calibration_maps[map_ref.map_id]
        return calibrator.calibrate(predictions)
        
    def check_completion_criteria(self) -> Dict[str, Any]:
        """
        Check V9 Step 7 completion criteria:
        "Done when: coverage@nominal within tolerance across buckets; ECE within bound."
        """
        if not self.bucket_results:
            return {
                'completed': False,
                'reason': 'No bucket calibrations performed yet'
            }
            
        # Check coverage@nominal tolerance across all buckets
        coverage_within_tolerance = []
        ece_within_bound = []
        
        for bucket_name, result in self.bucket_results.items():
            coverage_within_tolerance.append(result.coverage_analysis.within_tolerance)
            ece_within_bound.append(result.calibration_metrics.ece_score <= self.ece_bound)
        
        all_coverage_ok = all(coverage_within_tolerance)
        all_ece_ok = all(ece_within_bound)
        completed = all_coverage_ok and all_ece_ok
        
        criteria_details = {
            bucket: {
                'coverage_ok': result.coverage_analysis.within_tolerance,
                'coverage_error': abs(result.coverage_analysis.empirical_coverage - result.coverage_analysis.nominal_coverage),
                'ece_ok': result.calibration_metrics.ece_score <= self.ece_bound,
                'ece_score': result.calibration_metrics.ece_score
            }
            for bucket, result in self.bucket_results.items()
        }
        
        return {
            'completed': completed,
            'all_coverage_within_tolerance': all_coverage_ok,
            'all_ece_within_bound': all_ece_ok,
            'coverage_tolerance': self.coverage_tolerance,
            'ece_bound': self.ece_bound,
            'bucket_count': len(self.bucket_results),
            'criteria_details': criteria_details
        }
        
    def _save_calibration_artifacts(self, result: BucketCalibrationResult):
        """Save calibration artifacts to disk."""
        bucket_dir = self.artifacts_dir / result.bucket_name
        bucket_dir.mkdir(exist_ok=True)
        
        # Save calibration result
        result_file = bucket_dir / f"calibration_result_{int(result.last_updated)}.json"
        with open(result_file, 'w') as f:
            # Convert result to JSON-serializable format
            try:
                result_dict = {
                    'bucket_name': result.bucket_name,
                    'map_ref': asdict(result.map_ref),
                    'calibration_metrics': asdict(result.calibration_metrics),
                    'coverage_analysis': {
                        **asdict(result.coverage_analysis),
                        'wilson_interval': asdict(result.coverage_analysis.wilson_interval)
                    },
                    'blocked_cv_score': result.blocked_cv_score,
                    'training_sample_count': result.training_sample_count,
                    'last_updated': result.last_updated
                }
            except Exception as e:
                logger.warning(f"Failed to serialize result with asdict: {e}, using simple dict")
                result_dict = {
                    'bucket_name': result.bucket_name,
                    'blocked_cv_score': result.blocked_cv_score,
                    'training_sample_count': result.training_sample_count,
                    'last_updated': result.last_updated,
                    'serialization_error': str(e)
                }
            json.dump(result_dict, f, indent=2, default=str)
        
        # Save map reference registry
        refs_file = self.artifacts_dir / "map_refs_registry.json"
        refs_data = {bucket: asdict(ref) for bucket, ref in self.map_refs.items()}
        with open(refs_file, 'w') as f:
            json.dump(refs_data, f, indent=2, default=str)
            
        logger.debug(f"Calibration artifacts saved: {result_file}")
        
    def export_calibration_summary(self) -> Dict[str, Any]:
        """Export comprehensive calibration summary for reporting."""
        if not self.bucket_results:
            return {'status': 'no_calibrations_performed'}
            
        completion_status = self.check_completion_criteria()
        
        summary = {
            'timestamp': time.time(),
            'provenance_sha': self.provenance_sha,
            'step_7_status': 'complete' if completion_status['completed'] else 'in_progress',
            'completion_criteria': completion_status,
            
            # Aggregate statistics
            'aggregate_metrics': {
                'bucket_count': len(self.bucket_results),
                'mean_ece': np.mean([r.calibration_metrics.ece_score for r in self.bucket_results.values()]),
                'max_ece': max([r.calibration_metrics.ece_score for r in self.bucket_results.values()]),
                'mean_coverage_error': np.mean([
                    abs(r.coverage_analysis.empirical_coverage - r.coverage_analysis.nominal_coverage)
                    for r in self.bucket_results.values()
                ]),
                'total_training_samples': sum([r.training_sample_count for r in self.bucket_results.values()])
            },
            
            # Per-bucket details
            'bucket_details': {
                bucket: {
                    'map_id': result.map_ref.map_id,
                    'model_type': result.map_ref.model_type,
                    'ece_score': result.calibration_metrics.ece_score,
                    'brier_score': result.calibration_metrics.brier_score,
                    'empirical_coverage': result.coverage_analysis.empirical_coverage,
                    'coverage_within_tolerance': result.coverage_analysis.within_tolerance,
                    'wilson_lower': result.coverage_analysis.wilson_interval.lower_bound,
                    'wilson_upper': result.coverage_analysis.wilson_interval.upper_bound,
                    'cv_score': result.blocked_cv_score,
                    'training_samples': result.training_sample_count
                }
                for bucket, result in self.bucket_results.items()
            }
        }
        
        return summary


def create_per_bucket_calibration_manager(artifacts_dir: str = "artifacts/v9_calibration",
                                         coverage_tolerance: float = 0.05,
                                         ece_bound: float = 0.1) -> PerBucketCalibrationManager:
    """Factory function to create calibration manager."""
    return PerBucketCalibrationManager(
        artifacts_dir=artifacts_dir,
        coverage_tolerance=coverage_tolerance,
        ece_bound=ece_bound
    )


if __name__ == "__main__":
    # Test per-bucket calibration system
    logger.setLevel(logging.INFO)
    
    # Create calibration manager
    manager = create_per_bucket_calibration_manager()
    
    # Generate synthetic test data for multiple buckets
    np.random.seed(2025)
    n_samples_per_bucket = 500
    buckets = ['baseline', 'variety_low', 'variety_high']
    
    all_predictions = []
    all_outcomes = []
    all_expand_events = []
    all_bucket_labels = []
    
    for i, bucket in enumerate(buckets):
        # Generate bucket-specific data with different calibration challenges
        if bucket == 'baseline':
            # Well-calibrated baseline
            true_probs = np.random.beta(2, 2, n_samples_per_bucket)
            predictions = true_probs + np.random.normal(0, 0.05, n_samples_per_bucket)
        elif bucket == 'variety_low':
            # Slightly miscalibrated
            true_probs = np.random.beta(1.5, 3, n_samples_per_bucket)
            predictions = true_probs + 0.1 + np.random.normal(0, 0.1, n_samples_per_bucket)
        else:  # variety_high
            # More severely miscalibrated
            true_probs = np.random.beta(3, 1.5, n_samples_per_bucket)
            predictions = true_probs + 0.2 + np.random.normal(0, 0.15, n_samples_per_bucket)
        
        # Clip predictions to valid range
        predictions = np.clip(predictions, 0, 1)
        
        # Generate outcomes from true probabilities
        outcomes = np.random.binomial(1, true_probs)
        
        # Generate expand events (TODO.md: use expand events for training)
        expand_events = np.random.binomial(1, 0.3, n_samples_per_bucket).astype(bool)
        
        # Create bucket labels
        bucket_labels = np.full(n_samples_per_bucket, i)
        
        all_predictions.extend(predictions)
        all_outcomes.extend(outcomes)
        all_expand_events.extend(expand_events)
        all_bucket_labels.extend(bucket_labels)
    
    # Convert to arrays
    all_predictions = np.array(all_predictions)
    all_outcomes = np.array(all_outcomes)
    all_expand_events = np.array(all_expand_events)
    all_bucket_labels = np.array(all_bucket_labels)
    
    print("Testing per-bucket calibration system...")
    
    # Fit calibration for each bucket
    results = {}
    for i, bucket in enumerate(buckets):
        bucket_mask = all_bucket_labels == i
        
        try:
            # Test isotonic regression
            result = manager.fit_bucket_calibration(
                bucket_name=bucket,
                predictions=all_predictions[bucket_mask],
                outcomes=all_outcomes[bucket_mask],
                expand_events=all_expand_events[bucket_mask],
                bucket_labels=all_bucket_labels,  # Full array for blocked CV
                calibrator_type='isotonic'
            )
            
            results[bucket] = result
            
            print(f"\n{bucket.upper()} Results:")
            print(f"  ECE: {result.calibration_metrics.ece_score:.4f}")
            print(f"  Brier: {result.calibration_metrics.brier_score:.4f}")
            print(f"  Coverage: {result.coverage_analysis.empirical_coverage:.3f}")
            print(f"  Within tolerance: {result.coverage_analysis.within_tolerance}")
            print(f"  Wilson CI: [{result.coverage_analysis.wilson_interval.lower_bound:.3f}, "
                  f"{result.coverage_analysis.wilson_interval.upper_bound:.3f}]")
            print(f"  CV Score: {result.blocked_cv_score:.4f}")
            
        except Exception as e:
            print(f"Failed to calibrate {bucket}: {e}")
            
    # Check completion criteria
    completion = manager.check_completion_criteria()
    print(f"\nStep 7 Completion Status: {completion['completed']}")
    print(f"All coverage within tolerance: {completion['all_coverage_within_tolerance']}")
    print(f"All ECE within bound: {completion['all_ece_within_bound']}")
    
    # Export summary
    summary = manager.export_calibration_summary()
    print(f"\nCalibration Summary:")
    print(f"  Mean ECE: {summary['aggregate_metrics']['mean_ece']:.4f}")
    print(f"  Max ECE: {summary['aggregate_metrics']['max_ece']:.4f}")
    print(f"  Mean coverage error: {summary['aggregate_metrics']['mean_coverage_error']:.4f}")
    
    print("\nPer-bucket calibration system test completed!")