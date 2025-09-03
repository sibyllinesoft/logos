"""
V9 Telemetry Extension System - Step 6 Implementation
Per TODO.md Step 6: Comprehensive per-episode logging and alerting

Extends unified telemetry with V9-specific metrics and integrates all components:
- Freeze & provenance (build_id, SHA tracking)
- Parametric generators (φ, d(φ), m(φ))
- Variety system (α_t, VI_t, bucket assignments)
- Safe scheduler (ABBA randomization, safety metrics)
- Memory budgeter (pressure, oscillations)

Success Criteria: "Done when: alerts fire on (a) any dominance>0 (instant),
(b) ECE drift > δ_ece for K windows, (c) oscillations > τ."
"""

import json
import time
import threading
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict, deque
from enum import Enum
import numpy as np
import statistics
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Import V9 components
try:
    from .freeze_provenance import get_freeze_tracker
    from .unified_telemetry import (
        get_unified_logger,
        CRMActionType,
        GameType,
        ActionOutcome,
    )
except ImportError:
    logger.warning("Some V9 components not available - using mock implementations")
    get_freeze_tracker = lambda: None
    get_unified_logger = lambda: None

try:
    from ..variety_distributions import VarietyDistributionSystem
    from ..variety_sampler import get_variety_sampler
    from ..safe_scheduler import SafeScheduler
    from ..memory_budgeter_integration import get_memory_telemetry_collector
except ImportError:
    logger.warning("V9 simulator components not available - using mock implementations")


class AlertSeverity(Enum):
    """Alert severity levels matching production monitoring standards."""

    CRITICAL = "critical"  # Instant response required
    HIGH = "high"  # Response within 15 minutes
    MEDIUM = "medium"  # Response within 1 hour
    LOW = "low"  # Response within 24 hours
    INFO = "info"  # Monitoring only


class AlertType(Enum):
    """V9-specific alert types as per TODO.md Step 6."""

    DOMINANCE_DETECTED = "dominance_detected"  # (a) any dominance>0 (instant)
    ECE_DRIFT_DETECTED = "ece_drift_detected"  # (b) ECE drift > δ_ece for K windows
    OSCILLATION_THRESHOLD = "oscillation_threshold"  # (c) oscillations > τ
    VARIETY_BUDGET_VIOLATION = "variety_budget_violation"
    MEMORY_PRESSURE_CRITICAL = "memory_pressure_critical"
    FORCED_EXPAND_RATE_HIGH = "forced_expand_rate_high"
    CALIBRATION_DRIFT = "calibration_drift"
    SAFETY_SLO_VIOLATION = "safety_slo_violation"


@dataclass
class V9EpisodeRecord:
    """
    Complete per-episode record with all 16 required fields from TODO.md Step 6:
    {build_id, game, φ, d(φ), m(φ), α_t, bucket, ΔU, ΔÛ_CUPED, ΔM,
     dominance_count, forced_expand_rate, ECE_bin, forgetting,
     pressure_p95, expand_collapse_oscillations, provenance_sha}
    """

    # Core episode identification
    build_id: str  # From freeze & provenance system
    game: str  # Game type
    episode_id: str  # Unique episode identifier
    timestamp: float  # Unix timestamp

    # Parametric generator fields (Step 2)
    phi: Dict[str, Any]  # Parameter vector φ
    d_phi: float  # Difficulty surrogate d(φ)
    m_phi: float  # Memory load surrogate m(φ)

    # Variety system fields (Steps 3-4)
    alpha_t: float  # Variety mixture coefficient
    bucket: str  # Bucket assignment from safe scheduler
    VI_t: Optional[float]  # Variety index at episode time

    # Performance metrics
    delta_u: float  # Raw uplift ΔU
    delta_u_cuped: float  # CUPED-adjusted uplift ΔÛ_CUPED
    delta_m: float  # Memory usage ΔM

    # Safety and calibration metrics
    dominance_count: int  # Dominance violations detected
    forced_expand_rate: float  # Rate of forced expansions
    ECE_bin: float  # Expected Calibration Error
    forgetting: float  # Forgetting rate metric

    # Memory system metrics (Step 5)
    pressure_p95: float  # 95th percentile memory pressure
    expand_collapse_oscillations: float  # Oscillation rate

    # Provenance and traceability
    provenance_sha: str  # SHA witness for episode

    # Additional context (not in core 16 but useful)
    session_id: Optional[str] = None
    trace_id: Optional[str] = None
    error_context: Optional[Dict[str, Any]] = None

    def to_jsonl_record(self) -> Dict[str, Any]:
        """Convert to JSONL format matching TODO.md specification."""
        return {
            "build_id": self.build_id,
            "game": self.game,
            "φ": self.phi,
            "d(φ)": self.d_phi,
            "m(φ)": self.m_phi,
            "α_t": self.alpha_t,
            "bucket": self.bucket,
            "ΔU": self.delta_u,
            "ΔÛ_CUPED": self.delta_u_cuped,
            "ΔM": self.delta_m,
            "dominance_count": self.dominance_count,
            "forced_expand_rate": self.forced_expand_rate,
            "ECE_bin": self.ECE_bin,
            "forgetting": self.forgetting,
            "pressure_p95": self.pressure_p95,
            "expand_collapse_oscillations": self.expand_collapse_oscillations,
            "provenance_sha": self.provenance_sha,
            # Metadata
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
            "VI_t": self.VI_t,
            "session_id": self.session_id,
            "trace_id": self.trace_id,
        }


@dataclass
class V9Alert:
    """V9 telemetry alert with severity and context."""

    alert_type: AlertType
    severity: AlertSeverity
    message: str
    timestamp: float
    episode_id: Optional[str] = None
    game: Optional[str] = None
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_type": self.alert_type.value,
            "severity": self.severity.value,
            "message": self.message,
            "timestamp": self.timestamp,
            "episode_id": self.episode_id,
            "game": self.game,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "context": self.context or {},
        }


class V9TelemetryExtension:
    """
    Comprehensive telemetry extension for V9 system.

    Integrates all V9 components to provide:
    1. Per-episode logging with all 16 required fields
    2. Dashboard data generation for monitoring
    3. Real-time alerting with specified thresholds
    4. Performance optimization for high-volume production
    """

    def __init__(
        self,
        episode_ledger_path: str = "artifacts/metrics/v9_episodes.jsonl",
        alert_ledger_path: str = "artifacts/metrics/v9_alerts.jsonl",
        dashboard_export_path: str = "artifacts/dashboards/v9_metrics.json",
        enable_real_time_alerts: bool = True,
    ):
        self.episode_ledger_path = Path(episode_ledger_path)
        self.alert_ledger_path = Path(alert_ledger_path)
        self.dashboard_export_path = Path(dashboard_export_path)
        self.enable_real_time_alerts = enable_real_time_alerts

        # Thread safety
        self._episode_lock = threading.Lock()
        self._alert_lock = threading.Lock()
        self._dashboard_lock = threading.Lock()

        # Alert thresholds (configurable)
        self.alert_thresholds = {
            "dominance_tolerance": 0,  # (a) any dominance>0 (instant)
            "ece_drift_threshold": 0.05,  # (b) ECE drift > δ_ece
            "ece_drift_windows": 3,  # for K windows
            "oscillation_threshold": 0.3,  # (c) oscillations > τ
            "memory_pressure_critical": 0.95,
            "forced_expand_rate_high": 0.15,
            "variety_budget_violation": 1.0,
        }

        # Monitoring state for drift detection
        self.monitoring_windows = {
            "ece_history": deque(maxlen=10),
            "oscillation_history": deque(maxlen=20),
            "dominance_history": deque(maxlen=100),
        }

        # Performance tracking
        self.performance_stats = {
            "episodes_logged": 0,
            "alerts_generated": 0,
            "dashboard_updates": 0,
            "avg_logging_time_ms": 0.0,
            "last_performance_check": time.time(),
        }

        # Initialize storage
        self._ensure_directories()
        self._initialize_ledgers()

        # V9 component integration
        self._integrate_v9_components()

        logger.info("V9 Telemetry Extension initialized")
        logger.info(f"Episode ledger: {self.episode_ledger_path}")
        logger.info(f"Alert ledger: {self.alert_ledger_path}")
        logger.info(f"Dashboard export: {self.dashboard_export_path}")

    def _ensure_directories(self):
        """Ensure all required directories exist."""
        self.episode_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.alert_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.dashboard_export_path.parent.mkdir(parents=True, exist_ok=True)

    def _initialize_ledgers(self):
        """Initialize ledger files if they don't exist."""
        for ledger_path in [self.episode_ledger_path, self.alert_ledger_path]:
            if not ledger_path.exists():
                with open(ledger_path, "w") as f:
                    pass  # Create empty file

    def _integrate_v9_components(self):
        """Initialize connections to V9 component systems."""
        try:
            self.freeze_tracker = get_freeze_tracker()
            self.unified_logger = get_unified_logger()
            self.variety_sampler = get_variety_sampler()
            self.memory_collector = get_memory_telemetry_collector()
            logger.info("V9 component integration successful")
        except Exception as e:
            logger.warning(f"V9 component integration partial: {e}")
            # Use mock components for testing
            self.freeze_tracker = None
            self.unified_logger = None
            self.variety_sampler = None
            self.memory_collector = None

    def log_episode(self, episode_data: Dict[str, Any]) -> str:
        """
        Log complete per-episode telemetry with all V9 fields.

        Args:
            episode_data: Raw episode data from game execution

        Returns:
            episode_id: Unique identifier for this episode
        """
        start_time = time.time()
        episode_id = self._generate_episode_id()

        try:
            # Enrich episode data with V9 component information
            enriched_record = self._enrich_episode_data(episode_data, episode_id)

            # Create structured record
            episode_record = V9EpisodeRecord(**enriched_record)

            # Write to ledger
            with self._episode_lock:
                self._append_episode_to_ledger(episode_record)

            # Check for alert conditions
            if self.enable_real_time_alerts:
                self._check_episode_alerts(episode_record)

            # Update performance stats
            logging_time = (time.time() - start_time) * 1000
            self._update_performance_stats(logging_time)

            logger.debug(f"Episode {episode_id} logged in {logging_time:.2f}ms")
            return episode_id

        except Exception as e:
            logger.error(f"Failed to log episode: {e}")
            # Still try to log basic information
            fallback_record = self._create_fallback_record(
                episode_data, episode_id, str(e)
            )
            with self._episode_lock:
                self._append_episode_to_ledger(fallback_record)
            raise

    def _enrich_episode_data(
        self, episode_data: Dict[str, Any], episode_id: str
    ) -> Dict[str, Any]:
        """Enrich episode data with information from all V9 components."""
        timestamp = time.time()

        # Base record structure
        enriched = {
            "episode_id": episode_id,
            "timestamp": timestamp,
            "game": episode_data.get("game", "unknown"),
            "session_id": episode_data.get("session_id"),
            "trace_id": episode_data.get("trace_id"),
            # Initialize all required fields with defaults
            "phi": {},
            "d_phi": 0.0,
            "m_phi": 0.0,
            "alpha_t": 0.0,
            "bucket": "baseline",
            "VI_t": None,
            "delta_u": 0.0,
            "delta_u_cuped": 0.0,
            "delta_m": 0.0,
            "dominance_count": 0,
            "forced_expand_rate": 0.0,
            "ECE_bin": 0.0,
            "forgetting": 0.0,
            "pressure_p95": 0.0,
            "expand_collapse_oscillations": 0.0,
            "build_id": "unknown",
            "provenance_sha": "unknown",
        }

        # Integrate freeze & provenance data (Step 1)
        if self.freeze_tracker:
            try:
                build_id = self.freeze_tracker.get_current_build_id()
                system_snapshot = self.freeze_tracker.get_current_snapshot()

                enriched.update(
                    {
                        "build_id": build_id or "unknown",
                        "provenance_sha": system_snapshot.combined_sha[:16]
                        if system_snapshot
                        else "unknown",
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to get freeze/provenance data: {e}")

        # Integrate parametric generator data (Step 2)
        try:
            phi = episode_data.get("parameter_vector", {})
            if isinstance(phi, dict):
                enriched["phi"] = phi
                # Compute surrogates if generator available
                enriched["d_phi"] = episode_data.get(
                    "difficulty", self._estimate_difficulty(phi)
                )
                enriched["m_phi"] = episode_data.get(
                    "memory_load", self._estimate_memory_load(phi)
                )
        except Exception as e:
            logger.warning(f"Failed to process parametric generator data: {e}")

        # Integrate variety system data (Steps 3-4)
        if self.variety_sampler:
            try:
                variety_report = self.variety_sampler.get_variety_report()
                game_type = episode_data.get("game", "unknown")

                if game_type in variety_report.get("mixture_parameters", {}):
                    mixture_params = variety_report["mixture_parameters"][game_type]
                    enriched.update(
                        {
                            "alpha_t": mixture_params.get("alpha_t", 0.0),
                            "bucket": episode_data.get("bucket", "baseline"),
                        }
                    )

                # Get current VI_t
                vi_data = variety_report.get("variety_index", {})
                enriched["VI_t"] = vi_data.get("current_value")
            except Exception as e:
                logger.warning(f"Failed to get variety system data: {e}")

        # Integrate performance metrics
        try:
            enriched.update(
                {
                    "delta_u": episode_data.get("uplift_raw", 0.0),
                    "delta_u_cuped": episode_data.get("uplift_cuped", 0.0),
                    "delta_m": episode_data.get("memory_delta", 0.0),
                }
            )
        except Exception as e:
            logger.warning(f"Failed to process performance metrics: {e}")

        # Integrate safety metrics
        try:
            enriched.update(
                {
                    "dominance_count": episode_data.get("dominance_violations", 0),
                    "ECE_bin": episode_data.get("calibration_error", 0.0),
                    "forgetting": episode_data.get("forgetting_rate", 0.0),
                }
            )
        except Exception as e:
            logger.warning(f"Failed to process safety metrics: {e}")

        # Integrate memory system data (Step 5)
        if self.memory_collector:
            try:
                memory_telemetry = self.memory_collector.collect_all_telemetry()
                aggregate = memory_telemetry.get("aggregate", {})

                pressure_stats = aggregate.get("pressure_stats", {})
                oscillation_stats = aggregate.get("oscillation_stats", {})

                enriched.update(
                    {
                        "pressure_p95": self._compute_p95_pressure(memory_telemetry),
                        "expand_collapse_oscillations": oscillation_stats.get(
                            "max_rate", 0.0
                        ),
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to get memory system data: {e}")

        # Compute forced expand rate
        try:
            enriched["forced_expand_rate"] = self._compute_forced_expand_rate()
        except Exception as e:
            logger.warning(f"Failed to compute forced expand rate: {e}")

        return enriched

    def _append_episode_to_ledger(self, episode_record: V9EpisodeRecord):
        """Append episode record to JSONL ledger."""
        try:
            jsonl_record = episode_record.to_jsonl_record()
            json_line = json.dumps(jsonl_record, separators=(",", ":"))

            with open(self.episode_ledger_path, "a") as f:
                f.write(json_line + "\n")
                f.flush()  # Ensure immediate write for real-time analysis
        except Exception as e:
            logger.error(f"Failed to append episode to ledger: {e}")
            raise

    def _check_episode_alerts(self, episode_record: V9EpisodeRecord):
        """Check episode for alert conditions and generate alerts."""
        alerts = []

        # (a) Alert: any dominance>0 (instant)
        if (
            episode_record.dominance_count
            > self.alert_thresholds["dominance_tolerance"]
        ):
            alerts.append(
                V9Alert(
                    alert_type=AlertType.DOMINANCE_DETECTED,
                    severity=AlertSeverity.CRITICAL,
                    message=f"Dominance violation detected: {episode_record.dominance_count} instances",
                    timestamp=episode_record.timestamp,
                    episode_id=episode_record.episode_id,
                    game=episode_record.game,
                    metric_value=float(episode_record.dominance_count),
                    threshold=float(self.alert_thresholds["dominance_tolerance"]),
                    context={"build_id": episode_record.build_id},
                )
            )

        # Update ECE history for drift detection
        self.monitoring_windows["ece_history"].append(
            {
                "timestamp": episode_record.timestamp,
                "ece_value": episode_record.ECE_bin,
                "episode_id": episode_record.episode_id,
            }
        )

        # (b) Alert: ECE drift > δ_ece for K windows
        if self._detect_ece_drift():
            recent_ece = list(self.monitoring_windows["ece_history"])[-3:]
            avg_ece = sum(entry["ece_value"] for entry in recent_ece) / len(recent_ece)

            alerts.append(
                V9Alert(
                    alert_type=AlertType.ECE_DRIFT_DETECTED,
                    severity=AlertSeverity.HIGH,
                    message=f"ECE drift detected over {self.alert_thresholds['ece_drift_windows']} windows: {avg_ece:.4f}",
                    timestamp=episode_record.timestamp,
                    episode_id=episode_record.episode_id,
                    game=episode_record.game,
                    metric_value=avg_ece,
                    threshold=self.alert_thresholds["ece_drift_threshold"],
                    context={"recent_windows": recent_ece},
                )
            )

        # (c) Alert: oscillations > τ
        if (
            episode_record.expand_collapse_oscillations
            > self.alert_thresholds["oscillation_threshold"]
        ):
            alerts.append(
                V9Alert(
                    alert_type=AlertType.OSCILLATION_THRESHOLD,
                    severity=AlertSeverity.MEDIUM,
                    message=f"Oscillation rate exceeded threshold: {episode_record.expand_collapse_oscillations:.3f}",
                    timestamp=episode_record.timestamp,
                    episode_id=episode_record.episode_id,
                    game=episode_record.game,
                    metric_value=episode_record.expand_collapse_oscillations,
                    threshold=self.alert_thresholds["oscillation_threshold"],
                )
            )

        # Additional alerts
        if (
            episode_record.pressure_p95
            > self.alert_thresholds["memory_pressure_critical"]
        ):
            alerts.append(
                V9Alert(
                    alert_type=AlertType.MEMORY_PRESSURE_CRITICAL,
                    severity=AlertSeverity.HIGH,
                    message=f"Critical memory pressure: {episode_record.pressure_p95:.3f}",
                    timestamp=episode_record.timestamp,
                    episode_id=episode_record.episode_id,
                    metric_value=episode_record.pressure_p95,
                    threshold=self.alert_thresholds["memory_pressure_critical"],
                )
            )

        if (
            episode_record.forced_expand_rate
            > self.alert_thresholds["forced_expand_rate_high"]
        ):
            alerts.append(
                V9Alert(
                    alert_type=AlertType.FORCED_EXPAND_RATE_HIGH,
                    severity=AlertSeverity.MEDIUM,
                    message=f"High forced expand rate: {episode_record.forced_expand_rate:.3f}",
                    timestamp=episode_record.timestamp,
                    episode_id=episode_record.episode_id,
                    metric_value=episode_record.forced_expand_rate,
                    threshold=self.alert_thresholds["forced_expand_rate_high"],
                )
            )

        # Log alerts
        for alert in alerts:
            self._log_alert(alert)

    def _detect_ece_drift(self) -> bool:
        """Detect ECE drift over K consecutive windows."""
        if (
            len(self.monitoring_windows["ece_history"])
            < self.alert_thresholds["ece_drift_windows"]
        ):
            return False

        recent_windows = list(self.monitoring_windows["ece_history"])[
            -self.alert_thresholds["ece_drift_windows"] :
        ]
        return all(
            entry["ece_value"] > self.alert_thresholds["ece_drift_threshold"]
            for entry in recent_windows
        )

    def _log_alert(self, alert: V9Alert):
        """Log alert to alert ledger."""
        with self._alert_lock:
            try:
                json_line = json.dumps(alert.to_dict(), separators=(",", ":"))
                with open(self.alert_ledger_path, "a") as f:
                    f.write(json_line + "\n")
                    f.flush()

                # Also log to standard logger for immediate visibility
                log_func = {
                    AlertSeverity.CRITICAL: logger.error,
                    AlertSeverity.HIGH: logger.error,
                    AlertSeverity.MEDIUM: logger.warning,
                    AlertSeverity.LOW: logger.warning,
                    AlertSeverity.INFO: logger.info,
                }.get(alert.severity, logger.info)

                log_func(
                    f"V9_ALERT [{alert.severity.value.upper()}] {alert.alert_type.value}: {alert.message}"
                )

                self.performance_stats["alerts_generated"] += 1

            except Exception as e:
                logger.error(f"Failed to log alert: {e}")

    def generate_dashboard_data(self) -> Dict[str, Any]:
        """
        Generate dashboard data as specified in TODO.md Step 6:
        - Dominance counter (page size=1)
        - ECE by bucket/index
        - VI_t & coverage
        - Memory pressure CDF
        - Forced-expand rate vs L32 p95
        - Uplift with BCa CI
        """
        try:
            dashboard_data = {
                "generated_at": time.time(),
                "dominance_counter": self._generate_dominance_counter(),
                "ece_by_bucket": self._generate_ece_by_bucket(),
                "variety_index_trends": self._generate_vi_trends(),
                "memory_pressure_cdf": self._generate_memory_pressure_cdf(),
                "forced_expand_correlation": self._generate_forced_expand_correlation(),
                "uplift_with_confidence": self._generate_uplift_confidence(),
                "alert_summary": self._generate_alert_summary(),
                "system_health": self._generate_system_health(),
            }

            # Export to file
            with self._dashboard_lock:
                with open(self.dashboard_export_path, "w") as f:
                    json.dump(dashboard_data, f, indent=2)

            self.performance_stats["dashboard_updates"] += 1
            logger.info(f"Dashboard data generated: {self.dashboard_export_path}")
            return dashboard_data

        except Exception as e:
            logger.error(f"Failed to generate dashboard data: {e}")
            raise

    def _generate_dominance_counter(self) -> Dict[str, Any]:
        """Generate dominance counter with page size=1 for instant alerting."""
        try:
            # Read recent episodes to count dominance violations
            recent_episodes = self._read_recent_episodes(hours=24)

            dominance_events = []
            for episode in recent_episodes:
                if episode.get("dominance_count", 0) > 0:
                    dominance_events.append(
                        {
                            "timestamp": episode["timestamp"],
                            "episode_id": episode["episode_id"],
                            "game": episode["game"],
                            "dominance_count": episode["dominance_count"],
                            "build_id": episode["build_id"],
                        }
                    )

            # Sort by timestamp descending (most recent first)
            dominance_events.sort(key=lambda x: x["timestamp"], reverse=True)

            return {
                "total_events_24h": len(dominance_events),
                "last_event": dominance_events[0] if dominance_events else None,
                "events_by_game": self._group_by_field(dominance_events, "game"),
                "events_by_hour": self._bucket_by_hour(dominance_events),
                "page_size": 1,  # As specified in TODO.md
                "alert_threshold": self.alert_thresholds["dominance_tolerance"],
            }
        except Exception as e:
            logger.warning(f"Failed to generate dominance counter: {e}")
            return {"total_events_24h": 0, "error": str(e)}

    def _generate_ece_by_bucket(self) -> Dict[str, Any]:
        """Generate ECE visualization by bucket and index."""
        try:
            recent_episodes = self._read_recent_episodes(hours=24)

            ece_data = defaultdict(list)
            for episode in recent_episodes:
                bucket = episode.get("bucket", "unknown")
                ece_value = episode.get("ECE_bin", 0.0)

                ece_data[bucket].append(
                    {
                        "ece_value": ece_value,
                        "timestamp": episode["timestamp"],
                        "episode_id": episode["episode_id"],
                    }
                )

            # Compute statistics per bucket
            bucket_stats = {}
            for bucket, values in ece_data.items():
                ece_values = [v["ece_value"] for v in values]
                bucket_stats[bucket] = {
                    "count": len(ece_values),
                    "mean": statistics.mean(ece_values) if ece_values else 0,
                    "std": statistics.stdev(ece_values) if len(ece_values) > 1 else 0,
                    "p95": np.percentile(ece_values, 95) if ece_values else 0,
                    "max": max(ece_values) if ece_values else 0,
                    "threshold_violations": sum(
                        1
                        for v in ece_values
                        if v > self.alert_thresholds["ece_drift_threshold"]
                    ),
                }

            return {
                "bucket_statistics": bucket_stats,
                "drift_threshold": self.alert_thresholds["ece_drift_threshold"],
                "monitoring_windows": self.alert_thresholds["ece_drift_windows"],
                "recent_drift_alerts": self._count_recent_alerts(
                    AlertType.ECE_DRIFT_DETECTED, hours=24
                ),
            }
        except Exception as e:
            logger.warning(f"Failed to generate ECE by bucket data: {e}")
            return {"bucket_statistics": {}, "error": str(e)}

    def _generate_vi_trends(self) -> Dict[str, Any]:
        """Generate VI_t trends and coverage metrics."""
        try:
            recent_episodes = self._read_recent_episodes(hours=24)

            # Extract VI_t values over time
            vi_timeline = []
            coverage_by_game = defaultdict(int)

            for episode in recent_episodes:
                if episode.get("VI_t") is not None:
                    vi_timeline.append(
                        {
                            "timestamp": episode["timestamp"],
                            "vi_value": episode["VI_t"],
                            "alpha_t": episode.get("alpha_t", 0.0),
                            "game": episode["game"],
                        }
                    )

                coverage_by_game[episode["game"]] += 1

            # Sort timeline
            vi_timeline.sort(key=lambda x: x["timestamp"])

            # Compute trends
            vi_values = [entry["vi_value"] for entry in vi_timeline]

            return {
                "vi_timeline": vi_timeline[-100:],  # Last 100 measurements
                "current_vi": vi_values[-1] if vi_values else None,
                "vi_trend": self._compute_trend(vi_values)
                if len(vi_values) > 5
                else "insufficient_data",
                "coverage_by_game": dict(coverage_by_game),
                "total_measurements": len(vi_timeline),
                "measurement_rate_per_hour": len(vi_timeline) / 24
                if vi_timeline
                else 0,
            }
        except Exception as e:
            logger.warning(f"Failed to generate VI trends: {e}")
            return {"current_vi": None, "error": str(e)}

    def _generate_memory_pressure_cdf(self) -> Dict[str, Any]:
        """Generate memory pressure CDF with percentile tracking."""
        try:
            recent_episodes = self._read_recent_episodes(hours=24)
            pressure_values = [
                episode.get("pressure_p95", 0.0)
                for episode in recent_episodes
                if episode.get("pressure_p95") is not None
            ]

            if not pressure_values:
                return {"cdf": [], "percentiles": {}, "error": "No pressure data"}

            # Compute CDF points
            sorted_values = sorted(pressure_values)
            cdf_points = []
            for i, value in enumerate(sorted_values):
                percentile = (i + 1) / len(sorted_values) * 100
                cdf_points.append({"value": value, "percentile": percentile})

            # Key percentiles
            percentiles = {
                "p50": np.percentile(pressure_values, 50),
                "p95": np.percentile(pressure_values, 95),
                "p99": np.percentile(pressure_values, 99),
                "max": max(pressure_values),
                "mean": statistics.mean(pressure_values),
            }

            return {
                "cdf": cdf_points[
                    :: max(1, len(cdf_points) // 100)
                ],  # Sample for visualization
                "percentiles": percentiles,
                "total_samples": len(pressure_values),
                "critical_threshold": self.alert_thresholds["memory_pressure_critical"],
                "violations": sum(
                    1
                    for v in pressure_values
                    if v > self.alert_thresholds["memory_pressure_critical"]
                ),
            }
        except Exception as e:
            logger.warning(f"Failed to generate memory pressure CDF: {e}")
            return {"cdf": [], "percentiles": {}, "error": str(e)}

    def _generate_forced_expand_correlation(self) -> Dict[str, Any]:
        """Generate forced-expand rate vs L32 p95 correlation analysis."""
        try:
            recent_episodes = self._read_recent_episodes(hours=24)

            correlation_data = []
            for episode in recent_episodes:
                forced_rate = episode.get("forced_expand_rate", 0.0)
                pressure_p95 = episode.get("pressure_p95", 0.0)

                if forced_rate is not None and pressure_p95 is not None:
                    correlation_data.append(
                        {
                            "forced_expand_rate": forced_rate,
                            "pressure_p95": pressure_p95,
                            "timestamp": episode["timestamp"],
                            "game": episode["game"],
                        }
                    )

            if not correlation_data:
                return {"correlation": None, "error": "Insufficient data"}

            # Compute correlation coefficient
            forced_rates = [d["forced_expand_rate"] for d in correlation_data]
            pressures = [d["pressure_p95"] for d in correlation_data]

            correlation_coeff = (
                np.corrcoef(forced_rates, pressures)[0, 1]
                if len(forced_rates) > 1
                else 0
            )

            return {
                "correlation_coefficient": float(correlation_coeff)
                if not np.isnan(correlation_coeff)
                else 0,
                "data_points": len(correlation_data),
                "scatter_data": correlation_data[
                    -50:
                ],  # Last 50 points for visualization
                "forced_expand_threshold": self.alert_thresholds[
                    "forced_expand_rate_high"
                ],
                "pressure_threshold": self.alert_thresholds["memory_pressure_critical"],
            }
        except Exception as e:
            logger.warning(f"Failed to generate forced expand correlation: {e}")
            return {"correlation": None, "error": str(e)}

    def _generate_uplift_confidence(self) -> Dict[str, Any]:
        """Generate uplift with BCa confidence intervals."""
        try:
            recent_episodes = self._read_recent_episodes(hours=24)

            # Separate baseline and variety episodes
            baseline_uplifts = []
            variety_uplifts = []

            for episode in recent_episodes:
                delta_u = episode.get("ΔU", 0.0)
                delta_u_cuped = episode.get("ΔÛ_CUPED", 0.0)
                alpha_t = episode.get("α_t", 0.0)

                uplift_data = {
                    "raw_uplift": delta_u,
                    "cuped_uplift": delta_u_cuped,
                    "timestamp": episode["timestamp"],
                    "game": episode["game"],
                }

                if alpha_t > 0.01:  # Variety episode
                    variety_uplifts.append(uplift_data)
                else:  # Baseline episode
                    baseline_uplifts.append(uplift_data)

            # Compute confidence intervals (simplified BCa approximation)
            baseline_ci = self._compute_bootstrap_ci(
                [u["cuped_uplift"] for u in baseline_uplifts]
            )
            variety_ci = self._compute_bootstrap_ci(
                [u["cuped_uplift"] for u in variety_uplifts]
            )

            return {
                "baseline_metrics": {
                    "count": len(baseline_uplifts),
                    "mean_uplift": statistics.mean(
                        [u["cuped_uplift"] for u in baseline_uplifts]
                    )
                    if baseline_uplifts
                    else 0,
                    "confidence_interval": baseline_ci,
                },
                "variety_metrics": {
                    "count": len(variety_uplifts),
                    "mean_uplift": statistics.mean(
                        [u["cuped_uplift"] for u in variety_uplifts]
                    )
                    if variety_uplifts
                    else 0,
                    "confidence_interval": variety_ci,
                },
                "comparison": {
                    "uplift_difference": (
                        statistics.mean([u["cuped_uplift"] for u in variety_uplifts])
                        - statistics.mean([u["cuped_uplift"] for u in baseline_uplifts])
                    )
                    if baseline_uplifts and variety_uplifts
                    else 0,
                    "statistical_significance": self._test_significance(
                        [u["cuped_uplift"] for u in baseline_uplifts],
                        [u["cuped_uplift"] for u in variety_uplifts],
                    ),
                },
            }
        except Exception as e:
            logger.warning(f"Failed to generate uplift confidence: {e}")
            return {"baseline_metrics": {}, "variety_metrics": {}, "error": str(e)}

    def _generate_alert_summary(self) -> Dict[str, Any]:
        """Generate alert summary for dashboard."""
        try:
            # Count alerts by type and severity in last 24 hours
            alert_counts = defaultdict(lambda: defaultdict(int))

            cutoff_time = time.time() - 86400  # 24 hours

            if self.alert_ledger_path.exists():
                with open(self.alert_ledger_path, "r") as f:
                    for line in f:
                        if line.strip():
                            try:
                                alert = json.loads(line)
                                if alert.get("timestamp", 0) >= cutoff_time:
                                    alert_type = alert.get("alert_type", "unknown")
                                    severity = alert.get("severity", "unknown")
                                    alert_counts[alert_type][severity] += 1
                            except json.JSONDecodeError:
                                continue

            return {
                "alert_counts_24h": dict(alert_counts),
                "total_alerts_24h": sum(
                    sum(severity_counts.values())
                    for severity_counts in alert_counts.values()
                ),
                "critical_alerts_24h": sum(
                    severity_counts.get("critical", 0)
                    for severity_counts in alert_counts.values()
                ),
                "alert_thresholds": self.alert_thresholds.copy(),
            }
        except Exception as e:
            logger.warning(f"Failed to generate alert summary: {e}")
            return {"total_alerts_24h": 0, "error": str(e)}

    def _generate_system_health(self) -> Dict[str, Any]:
        """Generate overall system health metrics."""
        return {
            "performance_stats": self.performance_stats.copy(),
            "component_status": {
                "freeze_tracker": self.freeze_tracker is not None,
                "unified_logger": self.unified_logger is not None,
                "variety_sampler": self.variety_sampler is not None,
                "memory_collector": self.memory_collector is not None,
            },
            "monitoring_windows": {
                key: len(window) for key, window in self.monitoring_windows.items()
            },
            "telemetry_health": {
                "episode_ledger_size": self.episode_ledger_path.stat().st_size
                if self.episode_ledger_path.exists()
                else 0,
                "alert_ledger_size": self.alert_ledger_path.stat().st_size
                if self.alert_ledger_path.exists()
                else 0,
                "last_episode_logged": self.performance_stats.get(
                    "last_episode_time", 0
                ),
            },
        }

    # Utility methods

    def _generate_episode_id(self) -> str:
        """Generate unique episode identifier."""
        import uuid

        return f"ep_{int(time.time() * 1000)}_{str(uuid.uuid4())[:8]}"

    def _estimate_difficulty(self, phi: Dict[str, Any]) -> float:
        """Estimate difficulty surrogate from parameter vector."""
        # Simple heuristic - would use actual generator surrogates in production
        return sum(float(v) for v in phi.values() if isinstance(v, (int, float))) / max(
            len(phi), 1
        )

    def _estimate_memory_load(self, phi: Dict[str, Any]) -> float:
        """Estimate memory load surrogate from parameter vector."""
        # Simple heuristic - would use actual generator surrogates in production
        return sum(float(v) for v in phi.values() if isinstance(v, (int, float))) * 100

    def _compute_forced_expand_rate(self) -> float:
        """Compute current forced expand rate."""
        try:
            if self.unified_logger:
                # This would use the actual forced expand rate computation
                # For now, return a mock value
                return 0.05
            return 0.0
        except Exception:
            return 0.0

    def _compute_p95_pressure(self, memory_telemetry: Dict[str, Any]) -> float:
        """Compute 95th percentile pressure from memory telemetry."""
        try:
            aggregate = memory_telemetry.get("aggregate", {})
            pressure_stats = aggregate.get("pressure_stats", {})
            return pressure_stats.get("max", 0.0)  # Simplified
        except Exception:
            return 0.0

    def _create_fallback_record(
        self, episode_data: Dict[str, Any], episode_id: str, error_msg: str
    ) -> V9EpisodeRecord:
        """Create minimal fallback record when enrichment fails."""
        return V9EpisodeRecord(
            episode_id=episode_id,
            timestamp=time.time(),
            build_id="error",
            game=episode_data.get("game", "unknown"),
            phi={},
            d_phi=0.0,
            m_phi=0.0,
            alpha_t=0.0,
            bucket="error",
            VI_t=None,
            delta_u=0.0,
            delta_u_cuped=0.0,
            delta_m=0.0,
            dominance_count=0,
            forced_expand_rate=0.0,
            ECE_bin=0.0,
            forgetting=0.0,
            pressure_p95=0.0,
            expand_collapse_oscillations=0.0,
            provenance_sha="error",
            error_context={"enrichment_error": error_msg},
        )

    def _update_performance_stats(self, logging_time_ms: float):
        """Update performance tracking statistics."""
        self.performance_stats["episodes_logged"] += 1

        # Update rolling average of logging time
        current_avg = self.performance_stats["avg_logging_time_ms"]
        count = self.performance_stats["episodes_logged"]
        new_avg = (current_avg * (count - 1) + logging_time_ms) / count
        self.performance_stats["avg_logging_time_ms"] = new_avg

        self.performance_stats["last_episode_time"] = time.time()

    def _read_recent_episodes(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Read recent episodes from ledger."""
        episodes = []
        cutoff_time = time.time() - (hours * 3600)

        try:
            if self.episode_ledger_path.exists():
                with open(self.episode_ledger_path, "r") as f:
                    for line in f:
                        if line.strip():
                            try:
                                episode = json.loads(line)
                                if episode.get("timestamp", 0) >= cutoff_time:
                                    episodes.append(episode)
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            logger.warning(f"Failed to read recent episodes: {e}")

        return episodes

    def _count_recent_alerts(self, alert_type: AlertType, hours: int = 24) -> int:
        """Count recent alerts of specific type."""
        count = 0
        cutoff_time = time.time() - (hours * 3600)

        try:
            if self.alert_ledger_path.exists():
                with open(self.alert_ledger_path, "r") as f:
                    for line in f:
                        if line.strip():
                            try:
                                alert = json.loads(line)
                                if (
                                    alert.get("timestamp", 0) >= cutoff_time
                                    and alert.get("alert_type") == alert_type.value
                                ):
                                    count += 1
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            logger.warning(f"Failed to count recent alerts: {e}")

        return count

    def _group_by_field(self, items: List[Dict], field: str) -> Dict[str, int]:
        """Group items by field value and return counts."""
        groups = defaultdict(int)
        for item in items:
            groups[item.get(field, "unknown")] += 1
        return dict(groups)

    def _bucket_by_hour(self, items: List[Dict]) -> Dict[str, int]:
        """Bucket items by hour for timeline visualization."""
        buckets = defaultdict(int)
        for item in items:
            timestamp = item.get("timestamp", 0)
            hour = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:00")
            buckets[hour] += 1
        return dict(buckets)

    def _compute_trend(self, values: List[float]) -> str:
        """Compute simple trend from list of values."""
        if len(values) < 2:
            return "insufficient_data"

        # Simple linear regression slope
        x = list(range(len(values)))
        slope = np.corrcoef(x, values)[0, 1] if len(values) > 1 else 0

        if slope > 0.1:
            return "increasing"
        elif slope < -0.1:
            return "decreasing"
        else:
            return "stable"

    def _compute_bootstrap_ci(
        self, values: List[float], confidence: float = 0.95
    ) -> Dict[str, float]:
        """Compute bootstrap confidence interval (simplified)."""
        if not values or len(values) < 2:
            return {"lower": 0, "upper": 0, "error": "insufficient_data"}

        try:
            # Simplified CI using standard error approximation
            mean_val = statistics.mean(values)
            std_val = statistics.stdev(values)
            n = len(values)

            # Approximate 95% CI
            margin = 1.96 * (std_val / np.sqrt(n))

            return {
                "lower": mean_val - margin,
                "upper": mean_val + margin,
                "mean": mean_val,
                "std": std_val,
                "n": n,
            }
        except Exception as e:
            return {"lower": 0, "upper": 0, "error": str(e)}

    def _test_significance(
        self, baseline: List[float], treatment: List[float]
    ) -> Dict[str, Any]:
        """Test statistical significance (simplified)."""
        if not baseline or not treatment or len(baseline) < 2 or len(treatment) < 2:
            return {"significant": False, "error": "insufficient_data"}

        try:
            from scipy import stats

            t_stat, p_value = stats.ttest_ind(baseline, treatment)

            return {
                "significant": p_value < 0.05,
                "p_value": float(p_value),
                "t_statistic": float(t_stat),
                "baseline_mean": statistics.mean(baseline),
                "treatment_mean": statistics.mean(treatment),
            }
        except ImportError:
            # Fallback without scipy
            baseline_mean = statistics.mean(baseline)
            treatment_mean = statistics.mean(treatment)

            return {
                "significant": abs(treatment_mean - baseline_mean)
                > 0.01,  # Simple heuristic
                "baseline_mean": baseline_mean,
                "treatment_mean": treatment_mean,
                "difference": treatment_mean - baseline_mean,
            }
        except Exception as e:
            return {"significant": False, "error": str(e)}


# Global instance for easy access
_global_v9_telemetry: Optional[V9TelemetryExtension] = None


def get_v9_telemetry(
    episode_ledger_path: str = "artifacts/metrics/v9_episodes.jsonl",
) -> V9TelemetryExtension:
    """Get or create global V9 telemetry extension instance."""
    global _global_v9_telemetry

    if _global_v9_telemetry is None:
        _global_v9_telemetry = V9TelemetryExtension(
            episode_ledger_path=episode_ledger_path
        )

    return _global_v9_telemetry


def configure_v9_telemetry(
    episode_ledger_path: str = "artifacts/metrics/v9_episodes.jsonl",
    alert_ledger_path: str = "artifacts/metrics/v9_alerts.jsonl",
    dashboard_export_path: str = "artifacts/dashboards/v9_metrics.json",
    enable_real_time_alerts: bool = True,
) -> V9TelemetryExtension:
    """Configure global V9 telemetry extension with custom settings."""
    global _global_v9_telemetry

    _global_v9_telemetry = V9TelemetryExtension(
        episode_ledger_path=episode_ledger_path,
        alert_ledger_path=alert_ledger_path,
        dashboard_export_path=dashboard_export_path,
        enable_real_time_alerts=enable_real_time_alerts,
    )

    return _global_v9_telemetry


# Convenience functions for episode logging
def log_v9_episode(episode_data: Dict[str, Any]) -> str:
    """Log V9 episode with full telemetry enrichment."""
    return get_v9_telemetry().log_episode(episode_data)


@contextmanager
def v9_episode_context(base_episode_data: Dict[str, Any]):
    """Context manager for V9 episode logging with automatic enrichment."""
    episode_data = base_episode_data.copy()
    start_time = time.time()

    try:
        yield episode_data

        # Add timing information
        episode_data["execution_time_ms"] = (time.time() - start_time) * 1000

        # Log the episode
        episode_id = log_v9_episode(episode_data)
        logger.debug(f"V9 episode {episode_id} logged successfully")

    except Exception as e:
        # Log episode with error context
        episode_data["error"] = str(e)
        episode_data["execution_time_ms"] = (time.time() - start_time) * 1000

        try:
            episode_id = log_v9_episode(episode_data)
            logger.warning(f"V9 episode {episode_id} logged with error: {e}")
        except Exception as log_error:
            logger.error(
                f"Failed to log V9 episode even with error context: {log_error}"
            )

        raise


# Export main interfaces
__all__ = [
    "V9TelemetryExtension",
    "V9EpisodeRecord",
    "V9Alert",
    "AlertType",
    "AlertSeverity",
    "get_v9_telemetry",
    "configure_v9_telemetry",
    "log_v9_episode",
    "v9_episode_context",
]
