"""
V9 Step 7 Calibration Integration Layer

Integrates per-bucket calibration system with existing V9 components:
- Safe scheduler bucket assignments
- Memory budgeter expand events
- Enhanced telemetry system
- Freeze/provenance tracking

Provides seamless integration following V9 architecture patterns.
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import numpy as np
import logging

from .per_bucket_calibration import (
    PerBucketCalibrationManager, 
    create_per_bucket_calibration_manager,
    BucketCalibrationResult
)

logger = logging.getLogger(__name__)


@dataclass
class CalibrationTelemetryMetrics:
    """Telemetry metrics for calibration system integration."""
    timestamp: float
    bucket_count: int
    active_calibrations: List[str]
    mean_ece_across_buckets: float
    max_ece_across_buckets: float
    buckets_within_coverage_tolerance: int
    buckets_within_ece_bound: int
    total_training_samples: int
    last_update_time: float
    completion_status: bool
    
    
@dataclass
class ExpandEventData:
    """Structured data for expand events from memory budgeter."""
    timestamp: float
    bucket_name: str
    uncertainty_prediction: float
    actual_outcome: int  # 0 or 1
    context_tokens: int
    decision_type: str  # 'expand', 'collapse', 'maintain'
    episode_id: str
    provenance_sha: str


class CalibrationDataCollector:
    """Collects expand event data from memory budgeter for calibration training."""
    
    def __init__(self, max_history_size: int = 10000):
        self.max_history_size = max_history_size
        self.expand_events: List[ExpandEventData] = []
        self.bucket_event_counts: Dict[str, int] = {}
        
    def record_expand_event(self, bucket_name: str, uncertainty_prediction: float,
                          actual_outcome: int, context_tokens: int,
                          decision_type: str, episode_id: str,
                          provenance_sha: str = "") -> None:
        """Record an expand event for calibration training."""
        event = ExpandEventData(
            timestamp=time.time(),
            bucket_name=bucket_name,
            uncertainty_prediction=uncertainty_prediction,
            actual_outcome=actual_outcome,
            context_tokens=context_tokens,
            decision_type=decision_type,
            episode_id=episode_id,
            provenance_sha=provenance_sha
        )
        
        self.expand_events.append(event)
        self.bucket_event_counts[bucket_name] = self.bucket_event_counts.get(bucket_name, 0) + 1
        
        # Maintain history size limit
        if len(self.expand_events) > self.max_history_size:
            removed_event = self.expand_events.pop(0)
            self.bucket_event_counts[removed_event.bucket_name] -= 1
            
    def get_bucket_training_data(self, bucket_name: str, 
                               min_samples: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get training data for a specific bucket.
        
        Returns:
            (predictions, outcomes, expand_events_mask)
        """
        bucket_events = [e for e in self.expand_events if e.bucket_name == bucket_name]
        
        if len(bucket_events) < min_samples:
            raise ValueError(f"Insufficient samples for bucket {bucket_name}: "
                           f"{len(bucket_events)} < {min_samples}")
        
        predictions = np.array([e.uncertainty_prediction for e in bucket_events])
        outcomes = np.array([e.actual_outcome for e in bucket_events])
        # All events are expand events by construction
        expand_mask = np.ones(len(bucket_events), dtype=bool)
        
        return predictions, outcomes, expand_mask
        
    def get_all_training_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get all training data across buckets for blocked CV.
        
        Returns:
            (predictions, outcomes, expand_events_mask, bucket_labels)
        """
        if not self.expand_events:
            return np.array([]), np.array([]), np.array([]), np.array([])
            
        predictions = []
        outcomes = []
        bucket_labels = []
        
        # Create bucket name to ID mapping
        unique_buckets = list(set(e.bucket_name for e in self.expand_events))
        bucket_to_id = {bucket: i for i, bucket in enumerate(unique_buckets)}
        
        for event in self.expand_events:
            predictions.append(event.uncertainty_prediction)
            outcomes.append(event.actual_outcome)
            bucket_labels.append(bucket_to_id[event.bucket_name])
            
        predictions = np.array(predictions)
        outcomes = np.array(outcomes)
        expand_mask = np.ones(len(predictions), dtype=bool)  # All are expand events
        bucket_labels = np.array(bucket_labels)
        
        return predictions, outcomes, expand_mask, bucket_labels
        
    def get_collection_summary(self) -> Dict[str, Any]:
        """Get summary of collected expand event data."""
        return {
            'total_events': len(self.expand_events),
            'unique_buckets': len(self.bucket_event_counts),
            'bucket_counts': dict(self.bucket_event_counts),
            'oldest_event_age_minutes': (time.time() - self.expand_events[0].timestamp) / 60 
                                      if self.expand_events else 0,
            'collection_rate_per_minute': len(self.expand_events) / max(1, 
                (time.time() - self.expand_events[0].timestamp) / 60) if self.expand_events else 0
        }


class CalibratedMemoryBudgeterMixin:
    """
    Mixin to add calibration integration to memory budgeter.
    Automatically collects expand events and applies calibrated uncertainty predictions.
    """
    
    def __init_calibration_integration__(self, calibration_manager: Optional[PerBucketCalibrationManager] = None,
                                       enable_calibration: bool = True):
        """Initialize calibration integration."""
        self.calibration_enabled = enable_calibration
        self.calibration_manager = calibration_manager or create_per_bucket_calibration_manager()
        self.calibration_collector = CalibrationDataCollector()
        self.current_bucket = "baseline"  # Default bucket
        
    def set_current_bucket(self, bucket_name: str):
        """Set current exploration bucket for calibration context."""
        self.current_bucket = bucket_name
        
    def record_calibration_expand_event(self, uncertainty_prediction: float,
                                      actual_outcome: int, context_tokens: int,
                                      decision_type: str, episode_id: str,
                                      provenance_sha: str = ""):
        """Record expand event for calibration training (implements TODO.md requirement)."""
        if not self.calibration_enabled:
            return
            
        self.calibration_collector.record_expand_event(
            bucket_name=self.current_bucket,
            uncertainty_prediction=uncertainty_prediction,
            actual_outcome=actual_outcome,
            context_tokens=context_tokens,
            decision_type=decision_type,
            episode_id=episode_id,
            provenance_sha=provenance_sha
        )
        
    def get_calibrated_uncertainty(self, raw_uncertainty: float) -> float:
        """Apply bucket-specific calibration to uncertainty prediction."""
        if not self.calibration_enabled:
            return raw_uncertainty
            
        try:
            calibrated = self.calibration_manager.apply_bucket_calibration(
                self.current_bucket, 
                np.array([raw_uncertainty])
            )
            return float(calibrated[0])
        except Exception as e:
            logger.warning(f"Calibration failed for bucket {self.current_bucket}: {e}")
            return raw_uncertainty
            
    def should_update_bucket_calibration(self, bucket_name: str, 
                                       min_samples: int = 100,
                                       max_age_hours: float = 24.0) -> bool:
        """Determine if bucket calibration should be updated."""
        if not self.calibration_enabled:
            return False
            
        # Check if we have enough new samples
        if self.calibration_collector.bucket_event_counts.get(bucket_name, 0) < min_samples:
            return False
            
        # Check if existing calibration is stale
        if bucket_name in self.calibration_manager.bucket_results:
            result = self.calibration_manager.bucket_results[bucket_name]
            age_hours = (time.time() - result.last_updated) / 3600
            if age_hours < max_age_hours:
                return False  # Still fresh
                
        return True
        
    def update_bucket_calibration(self, bucket_name: str, 
                                calibrator_type: str = 'isotonic') -> Optional[BucketCalibrationResult]:
        """Update calibration for a specific bucket using collected data."""
        if not self.calibration_enabled:
            return None
            
        try:
            # Get training data for this bucket
            bucket_predictions, bucket_outcomes, bucket_expand_mask = (
                self.calibration_collector.get_bucket_training_data(bucket_name)
            )
            
            # Get all data for blocked CV
            all_predictions, all_outcomes, all_expand_mask, all_bucket_labels = (
                self.calibration_collector.get_all_training_data()
            )
            
            # Fit calibration
            result = self.calibration_manager.fit_bucket_calibration(
                bucket_name=bucket_name,
                predictions=bucket_predictions,
                outcomes=bucket_outcomes,
                expand_events=bucket_expand_mask,
                bucket_labels=all_bucket_labels,
                calibrator_type=calibrator_type
            )
            
            logger.info(f"Updated calibration for bucket {bucket_name}: "
                       f"ECE={result.calibration_metrics.ece_score:.4f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to update calibration for bucket {bucket_name}: {e}")
            return None


class CalibrationTelemetryReporter:
    """Enhanced telemetry reporter with calibration metrics integration."""
    
    def __init__(self, calibration_manager: PerBucketCalibrationManager,
                 reporting_interval_minutes: float = 5.0):
        self.calibration_manager = calibration_manager
        self.reporting_interval = reporting_interval_minutes * 60
        self.last_report_time = 0.0
        self.telemetry_history: List[CalibrationTelemetryMetrics] = []
        
    def should_report(self) -> bool:
        """Check if it's time for a telemetry report."""
        return time.time() - self.last_report_time >= self.reporting_interval
        
    def generate_calibration_telemetry(self) -> CalibrationTelemetryMetrics:
        """Generate current calibration telemetry metrics."""
        current_time = time.time()
        
        if not self.calibration_manager.bucket_results:
            return CalibrationTelemetryMetrics(
                timestamp=current_time,
                bucket_count=0,
                active_calibrations=[],
                mean_ece_across_buckets=0.0,
                max_ece_across_buckets=0.0,
                buckets_within_coverage_tolerance=0,
                buckets_within_ece_bound=0,
                total_training_samples=0,
                last_update_time=0.0,
                completion_status=False
            )
        
        results = self.calibration_manager.bucket_results
        ece_scores = [r.calibration_metrics.ece_score for r in results.values()]
        
        # Count buckets meeting criteria
        buckets_coverage_ok = sum(
            1 for r in results.values() 
            if r.coverage_analysis.within_tolerance
        )
        
        buckets_ece_ok = sum(
            1 for r in results.values()
            if r.calibration_metrics.ece_score <= self.calibration_manager.ece_bound
        )
        
        completion_criteria = self.calibration_manager.check_completion_criteria()
        
        return CalibrationTelemetryMetrics(
            timestamp=current_time,
            bucket_count=len(results),
            active_calibrations=list(results.keys()),
            mean_ece_across_buckets=np.mean(ece_scores),
            max_ece_across_buckets=max(ece_scores),
            buckets_within_coverage_tolerance=buckets_coverage_ok,
            buckets_within_ece_bound=buckets_ece_ok,
            total_training_samples=sum(r.training_sample_count for r in results.values()),
            last_update_time=max(r.last_updated for r in results.values()),
            completion_status=completion_criteria['completed']
        )
        
    def collect_and_report(self) -> Dict[str, Any]:
        """Collect telemetry and generate dashboard report."""
        telemetry = self.generate_calibration_telemetry()
        self.telemetry_history.append(telemetry)
        self.last_report_time = telemetry.timestamp
        
        # Keep recent history
        if len(self.telemetry_history) > 1000:
            self.telemetry_history = self.telemetry_history[-1000:]
            
        # Generate comprehensive report
        report = {
            'timestamp': telemetry.timestamp,
            'step_7_calibration_status': 'complete' if telemetry.completion_status else 'in_progress',
            
            # Current state
            'current_metrics': asdict(telemetry),
            
            # Completion criteria progress
            'completion_progress': self.calibration_manager.check_completion_criteria(),
            
            # Per-bucket dashboard data
            'per_bucket_dashboard': self._generate_per_bucket_dashboard(),
            
            # Alert conditions
            'alerts': self._check_calibration_alerts(telemetry),
            
            # Trend analysis
            'trend_analysis': self._analyze_trends() if len(self.telemetry_history) > 1 else {}
        }
        
        return report
        
    def _generate_per_bucket_dashboard(self) -> Dict[str, Any]:
        """Generate per-bucket dashboard data for monitoring."""
        dashboard_data = {}
        
        for bucket_name, result in self.calibration_manager.bucket_results.items():
            dashboard_data[bucket_name] = {
                'ece_score': result.calibration_metrics.ece_score,
                'ece_status': 'ok' if result.calibration_metrics.ece_score <= self.calibration_manager.ece_bound else 'high',
                'coverage': result.coverage_analysis.empirical_coverage,
                'coverage_status': 'ok' if result.coverage_analysis.within_tolerance else 'out_of_tolerance',
                'wilson_ci_lower': result.coverage_analysis.wilson_interval.lower_bound,
                'wilson_ci_upper': result.coverage_analysis.wilson_interval.upper_bound,
                'training_samples': result.training_sample_count,
                'last_updated_hours_ago': (time.time() - result.last_updated) / 3600,
                'calibrator_type': result.map_ref.model_type,
                'brier_score': result.calibration_metrics.brier_score,
                'max_calibration_error': result.calibration_metrics.max_calibration_error
            }
            
        return dashboard_data
        
    def _check_calibration_alerts(self, telemetry: CalibrationTelemetryMetrics) -> List[Dict[str, Any]]:
        """Check for alert conditions in calibration system."""
        alerts = []
        
        # Alert: ECE too high
        if telemetry.max_ece_across_buckets > self.calibration_manager.ece_bound * 1.5:
            alerts.append({
                'severity': 'warning',
                'type': 'high_ece',
                'message': f"Maximum ECE ({telemetry.max_ece_across_buckets:.4f}) exceeds 1.5x bound",
                'bucket_count_affected': telemetry.bucket_count - telemetry.buckets_within_ece_bound
            })
            
        # Alert: Many buckets out of coverage tolerance
        if telemetry.buckets_within_coverage_tolerance < telemetry.bucket_count * 0.8:
            alerts.append({
                'severity': 'warning',
                'type': 'coverage_tolerance',
                'message': f"Only {telemetry.buckets_within_coverage_tolerance}/{telemetry.bucket_count} buckets within coverage tolerance",
                'threshold': '80% of buckets'
            })
            
        # Alert: Insufficient training data
        avg_samples = telemetry.total_training_samples / max(1, telemetry.bucket_count)
        if avg_samples < 100:
            alerts.append({
                'severity': 'info',
                'type': 'insufficient_data',
                'message': f"Average training samples per bucket: {avg_samples:.0f} (recommend >100)",
                'total_samples': telemetry.total_training_samples
            })
            
        return alerts
        
    def _analyze_trends(self) -> Dict[str, Any]:
        """Analyze trends in calibration quality over time."""
        if len(self.telemetry_history) < 2:
            return {}
            
        recent = self.telemetry_history[-5:]  # Last 5 reports
        
        # ECE trend
        ece_values = [t.mean_ece_across_buckets for t in recent]
        ece_trend = 'improving' if ece_values[-1] < ece_values[0] else 'degrading' if ece_values[-1] > ece_values[0] else 'stable'
        
        # Coverage trend
        coverage_counts = [t.buckets_within_coverage_tolerance for t in recent]
        coverage_trend = 'improving' if coverage_counts[-1] > coverage_counts[0] else 'degrading' if coverage_counts[-1] < coverage_counts[0] else 'stable'
        
        return {
            'ece_trend': ece_trend,
            'ece_change': ece_values[-1] - ece_values[0] if len(ece_values) > 1 else 0,
            'coverage_trend': coverage_trend,
            'coverage_bucket_change': coverage_counts[-1] - coverage_counts[0] if len(coverage_counts) > 1 else 0,
            'analysis_window': len(recent)
        }


def integrate_calibration_with_safe_scheduler(safe_scheduler, 
                                           calibration_manager: Optional[PerBucketCalibrationManager] = None) -> None:
    """
    Integrate calibration system with existing safe scheduler.
    Adds calibration hooks to scheduler methods.
    """
    if calibration_manager is None:
        calibration_manager = create_per_bucket_calibration_manager()
        
    # Store calibration components
    safe_scheduler.calibration_manager = calibration_manager
    safe_scheduler.calibration_collector = CalibrationDataCollector()
    safe_scheduler.calibration_telemetry = CalibrationTelemetryReporter(calibration_manager)
    
    # Hook into episode generation to record bucket context
    original_generate_episode = safe_scheduler.generate_variety_episode
    
    def calibration_aware_generate_episode(game, seed=None):
        """Enhanced episode generation with calibration context tracking."""
        # Generate episode normally
        result = original_generate_episode(game, seed)
        
        # Extract bucket information and set calibration context
        bucket_name = result.get('actual_bucket', 'baseline')
        safe_scheduler.calibration_collector.record_expand_event(
            bucket_name=bucket_name,
            uncertainty_prediction=0.5,  # Placeholder - would come from actual uncertainty model
            actual_outcome=1,  # Placeholder - would be determined post-episode
            context_tokens=result.get('sampling_result', {}).get('context_estimate', 0),
            decision_type='episode_start',
            episode_id=result.get('episode_header', {}).get('episode_id', str(time.time())),
            provenance_sha=result.get('episode_header', {}).get('build_id', '')
        )
        
        return result
        
    # Replace method
    safe_scheduler.generate_variety_episode = calibration_aware_generate_episode
    
    logger.info("Calibration integration added to safe scheduler")


def create_calibration_integration_system(artifacts_dir: str = "artifacts/v9_calibration") -> Tuple[PerBucketCalibrationManager, CalibrationTelemetryReporter]:
    """Factory function to create complete calibration integration system."""
    # Create calibration manager
    calibration_manager = create_per_bucket_calibration_manager(artifacts_dir)
    
    # Create telemetry reporter
    telemetry_reporter = CalibrationTelemetryReporter(calibration_manager)
    
    logger.info(f"V9 Step 7 calibration integration system created: {artifacts_dir}")
    
    return calibration_manager, telemetry_reporter


if __name__ == "__main__":
    # Test calibration integration system
    logger.setLevel(logging.INFO)
    
    print("Testing V9 Step 7 calibration integration...")
    
    # Create integration system
    calibration_manager, telemetry_reporter = create_calibration_integration_system()
    
    # Test data collection
    collector = CalibrationDataCollector()
    
    # Generate test expand events
    np.random.seed(2025)
    buckets = ['baseline', 'variety_low', 'variety_high']
    
    for bucket in buckets:
        for i in range(150):  # Enough samples for calibration
            # Simulate expand event
            uncertainty_pred = np.random.beta(2, 2)
            actual_outcome = np.random.binomial(1, uncertainty_pred * 0.8 + 0.1)  # Slight miscalibration
            
            collector.record_expand_event(
                bucket_name=bucket,
                uncertainty_prediction=uncertainty_pred,
                actual_outcome=actual_outcome,
                context_tokens=np.random.randint(5000, 8000),
                decision_type='expand',
                episode_id=f"{bucket}_episode_{i}",
                provenance_sha=f"test_sha_{i}"
            )
    
    print(f"Collected {len(collector.expand_events)} expand events")
    print(f"Bucket distribution: {collector.bucket_event_counts}")
    
    # Test calibration fitting
    print("\nFitting bucket calibrations...")
    for bucket in buckets:
        try:
            # Get training data
            predictions, outcomes, expand_mask = collector.get_bucket_training_data(bucket)
            all_preds, all_outcomes, all_expand_mask, all_bucket_labels = collector.get_all_training_data()
            
            # Fit calibration
            result = calibration_manager.fit_bucket_calibration(
                bucket_name=bucket,
                predictions=predictions,
                outcomes=outcomes,
                expand_events=expand_mask,
                bucket_labels=all_bucket_labels,
                calibrator_type='isotonic'
            )
            
            print(f"  {bucket}: ECE={result.calibration_metrics.ece_score:.4f}, "
                  f"Coverage={result.coverage_analysis.empirical_coverage:.3f}")
                  
        except Exception as e:
            print(f"  {bucket}: Failed - {e}")
    
    # Test telemetry reporting
    print("\nGenerating telemetry report...")
    report = telemetry_reporter.collect_and_report()
    
    print(f"Step 7 Status: {report['step_7_calibration_status']}")
    print(f"Completion: {report['completion_progress']['completed']}")
    print(f"Mean ECE: {report['current_metrics']['mean_ece_across_buckets']:.4f}")
    print(f"Buckets within tolerance: {report['current_metrics']['buckets_within_coverage_tolerance']}")
    
    if report['alerts']:
        print(f"\nAlerts: {len(report['alerts'])}")
        for alert in report['alerts']:
            print(f"  - {alert['severity'].upper()}: {alert['message']}")
    
    print("\nV9 Step 7 calibration integration test completed!")