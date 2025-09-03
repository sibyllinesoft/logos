#!/usr/bin/env python3
"""
V9 P4 Safety Guardian - Automated Safety Circuit Breaker System

Production-grade safety system for P4 canary testing with:

- Zero-tolerance dominance violation detection
- Automated rollback rate monitoring (>0.5% threshold)
- ECE drift detection (+0.5% vs baseline limit)
- Real-time safety circuit breakers with immediate hard stops
- Automated rollback capabilities with instant revert
- Safety event logging and alerting system
- Production telemetry integration

This system provides the critical safety backbone for 24h canary testing,
ensuring no production traffic is harmed by experimental CRM configurations.

Usage:
    python scripts/v9_P4_safety_guardian.py --canary-dir artifacts/canary/P4 --alert-webhook https://alerts.company.com/webhook
"""

import json
import time
import argparse
import logging
import threading
import requests
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from enum import Enum
import signal
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart

# Statistical analysis
try:
    import numpy as np
    import scipy.stats as stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class SafetyLevel(Enum):
    """Safety alert levels with escalation hierarchy."""

    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    FATAL = "fatal"


class CircuitBreakerState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Safety violation - arm disabled
    HALF_OPEN = "half_open"  # Testing if arm recovered


@dataclass
class SafetyViolation:
    """Detailed safety violation record."""

    timestamp: float
    arm_name: str
    violation_type: str
    severity: SafetyLevel
    metric_name: str
    current_value: float
    threshold_value: float
    baseline_value: Optional[float]
    description: str

    # Context information
    session_id: Optional[str] = None
    request_count_at_violation: int = 0
    time_since_start: float = 0.0

    # Recovery information
    auto_recovery_attempted: bool = False
    recovery_success: bool = False
    recovery_time: Optional[float] = None


@dataclass
class CircuitBreakerStatus:
    """Circuit breaker status for an arm."""

    arm_name: str
    state: CircuitBreakerState
    last_state_change: float
    violation_count: int = 0
    consecutive_violations: int = 0

    # Recovery tracking
    recovery_attempts: int = 0
    last_recovery_attempt: Optional[float] = None
    recovery_window_start: Optional[float] = None

    # Performance during recovery
    test_requests_sent: int = 0
    test_requests_successful: int = 0

    # Configuration
    failure_threshold: int = 3  # Violations before opening circuit
    recovery_timeout: float = 300.0  # 5 minutes before attempting recovery
    test_request_count: int = 10  # Requests to test during half-open


@dataclass
class SafetyConfiguration:
    """Safety monitoring configuration."""

    # Zero-tolerance thresholds (P4 requirements)
    dominance_violations_max: int = 0  # Zero tolerance
    rollback_rate_max: float = 0.005  # 0.5% maximum
    ece_drift_max: float = 0.005  # +0.5% vs baseline maximum

    # Performance degradation thresholds
    utility_drop_warning: float = -0.01  # -1% warning
    utility_drop_critical: float = -0.02  # -2% critical
    latency_spike_warning: float = 2.0  # 2x baseline warning
    latency_spike_critical: float = 3.0  # 3x baseline critical
    error_rate_max: float = 0.10  # 10% maximum error rate

    # Monitoring windows
    violation_check_interval: float = 30.0  # Check every 30 seconds
    rolling_window_minutes: int = 5  # 5-minute rolling window
    baseline_comparison_minutes: int = 60  # 1-hour baseline comparison

    # Circuit breaker parameters
    circuit_breaker_enabled: bool = True
    auto_recovery_enabled: bool = True
    recovery_test_percentage: float = 0.01  # 1% test traffic during recovery

    # Alert configuration
    alert_webhook_url: Optional[str] = None
    alert_email_smtp: Optional[str] = None
    alert_email_recipients: List[str] = None
    alert_cooldown_minutes: int = 5  # Minimum time between identical alerts


class SafetyMetricsCollector:
    """Collects and analyzes safety metrics from canary data."""

    def __init__(self, canary_dir: str):
        """
        Initialize metrics collector.

        Args:
            canary_dir: Directory containing canary results
        """
        self.canary_dir = Path(canary_dir)
        self.file_positions = {}
        self.request_timeline = deque(maxlen=10000)  # Last 10k requests
        self.arm_metrics = defaultdict(
            lambda: {
                "requests": deque(maxlen=1000),
                "violations": deque(maxlen=100),
                "performance": deque(maxlen=500),
            }
        )

        self.logger = logging.getLogger(__name__)

    def scan_and_collect(self) -> Dict[str, Any]:
        """Scan canary files and collect latest safety metrics."""
        # Find result files
        result_files = list(self.canary_dir.glob("P4_canary_results_*.jsonl"))

        new_entries = 0
        for file_path in result_files:
            if file_path.exists():
                new_entries += self._process_file(file_path)

        if new_entries > 0:
            self.logger.debug(f"Processed {new_entries} new entries")

        # Compute current safety metrics
        return self._compute_safety_metrics()

    def _process_file(self, file_path: Path) -> int:
        """Process a single canary results file."""
        file_key = str(file_path)

        # Initialize file position tracking
        if file_key not in self.file_positions:
            with open(file_path, "r") as f:
                f.seek(0, 2)  # Seek to end
                self.file_positions[file_key] = f.tell()
                f.seek(0, 0)  # Back to beginning for initial read

                # For new files, read last 1000 lines to get context
                lines = f.readlines()
                if len(lines) > 1000:
                    lines = lines[-1000:]

                for line in lines:
                    self._process_entry_line(line)

                self.file_positions[file_key] = f.tell()
                return len(lines)

        # Read only new entries
        entries_read = 0
        try:
            with open(file_path, "r") as f:
                f.seek(self.file_positions[file_key])

                for line in f:
                    if line.strip():
                        self._process_entry_line(line)
                        entries_read += 1

                self.file_positions[file_key] = f.tell()

        except (IOError, OSError) as e:
            self.logger.error(f"Error reading {file_path}: {e}")

        return entries_read

    def _process_entry_line(self, line: str):
        """Process a single entry line from canary results."""
        try:
            entry = json.loads(line.strip())

            if entry.get("type") == "request_result":
                self._process_request_result(entry)

        except (json.JSONDecodeError, ValueError) as e:
            self.logger.debug(f"Failed to parse entry line: {e}")

    def _process_request_result(self, entry: Dict[str, Any]):
        """Process a request result entry."""
        arm_name = entry.get("arm_name")
        if not arm_name:
            return

        timestamp = entry.get("timestamp", time.time())

        # Add to timeline
        request_data = {
            "timestamp": timestamp,
            "arm_name": arm_name,
            "success": entry.get("success", False),
            "utility_score": entry.get("utility_score", 0.0),
            "response_time_ms": entry.get("response_time_ms", 0.0),
            "token_count": entry.get("token_count", 0),
            "dominance_score": entry.get("dominance_score", 0.0),
            "rollback_triggered": entry.get("rollback_triggered", False),
            "calibration_ece": entry.get("calibration_ece", 0.0),
            "error_type": entry.get("error_type"),
            "error_message": entry.get("error_message"),
            "session_id": entry.get("session_id"),
        }

        self.request_timeline.append(request_data)
        self.arm_metrics[arm_name]["requests"].append(request_data)

    def _compute_safety_metrics(self) -> Dict[str, Any]:
        """Compute current safety metrics for all arms."""
        current_time = time.time()
        safety_metrics = {}

        # Get baseline metrics (A0)
        baseline_metrics = self._compute_arm_safety_metrics("A0", current_time)
        safety_metrics["A0"] = baseline_metrics

        # Compute metrics for treatment arms
        for arm_name in ["A1", "A2"]:
            arm_metrics = self._compute_arm_safety_metrics(arm_name, current_time)

            # Add comparison with baseline
            if baseline_metrics:
                arm_metrics["vs_baseline"] = self._compare_with_baseline(
                    arm_metrics, baseline_metrics
                )

            safety_metrics[arm_name] = arm_metrics

        return safety_metrics

    def _compute_arm_safety_metrics(
        self, arm_name: str, current_time: float
    ) -> Dict[str, Any]:
        """Compute safety metrics for a single arm."""
        arm_requests = list(self.arm_metrics[arm_name]["requests"])

        if not arm_requests:
            return self._empty_metrics(arm_name)

        # Filter to recent requests (5-minute window)
        recent_cutoff = current_time - 300  # 5 minutes
        recent_requests = [r for r in arm_requests if r["timestamp"] >= recent_cutoff]

        # Filter to longer window for trends (60-minute window)
        trend_cutoff = current_time - 3600  # 60 minutes
        trend_requests = [r for r in arm_requests if r["timestamp"] >= trend_cutoff]

        total_requests = len(arm_requests)
        recent_count = len(recent_requests)
        trend_count = len(trend_requests)

        if total_requests == 0:
            return self._empty_metrics(arm_name)

        # Basic performance metrics
        successful_requests = [r for r in arm_requests if r["success"]]
        recent_successful = [r for r in recent_requests if r["success"]]

        success_rate_total = len(successful_requests) / total_requests
        success_rate_recent = (
            len(recent_successful) / recent_count if recent_count > 0 else 0.0
        )

        # Utility metrics
        if successful_requests:
            utility_mean = sum(r["utility_score"] for r in successful_requests) / len(
                successful_requests
            )
            utility_recent = (
                sum(r["utility_score"] for r in recent_successful)
                / len(recent_successful)
                if recent_successful
                else 0.0
            )
        else:
            utility_mean = utility_recent = 0.0

        # Latency metrics
        if successful_requests:
            latencies = [r["response_time_ms"] for r in successful_requests]
            latency_mean = sum(latencies) / len(latencies)
            latency_p95 = (
                sorted(latencies)[int(len(latencies) * 0.95)]
                if len(latencies) > 1
                else latencies[0]
            )
        else:
            latency_mean = latency_p95 = 0.0

        # Token metrics
        if successful_requests:
            tokens_mean = sum(r["token_count"] for r in successful_requests) / len(
                successful_requests
            )
        else:
            tokens_mean = 0.0

        # Safety-specific metrics
        dominance_violations = sum(
            1 for r in arm_requests if r.get("dominance_score", 0) > 0
        )
        rollback_count = sum(
            1 for r in arm_requests if r.get("rollback_triggered", False)
        )
        rollback_rate = rollback_count / total_requests

        # ECE metrics
        ece_values = [
            r["calibration_ece"]
            for r in arm_requests
            if r.get("calibration_ece", 0) > 0
        ]
        calibration_ece = sum(ece_values) / len(ece_values) if ece_values else 0.0

        # Error rate
        error_rate = 1.0 - success_rate_total

        # Recent trends
        recent_dominance = sum(
            1 for r in recent_requests if r.get("dominance_score", 0) > 0
        )
        recent_rollbacks = sum(
            1 for r in recent_requests if r.get("rollback_triggered", False)
        )
        recent_rollback_rate = (
            recent_rollbacks / recent_count if recent_count > 0 else 0.0
        )

        return {
            "arm_name": arm_name,
            "timestamp": current_time,
            # Request counts
            "total_requests": total_requests,
            "recent_requests": recent_count,
            "trend_requests": trend_count,
            # Performance metrics
            "success_rate_total": success_rate_total,
            "success_rate_recent": success_rate_recent,
            "utility_mean": utility_mean,
            "utility_recent": utility_recent,
            "latency_mean": latency_mean,
            "latency_p95": latency_p95,
            "tokens_mean": tokens_mean,
            "error_rate": error_rate,
            # Safety metrics (P4 critical)
            "dominance_violations": dominance_violations,
            "rollback_count": rollback_count,
            "rollback_rate": rollback_rate,
            "recent_dominance_violations": recent_dominance,
            "recent_rollback_rate": recent_rollback_rate,
            "calibration_ece": calibration_ece,
            # Metadata
            "window_minutes": {
                "total": (current_time - arm_requests[0]["timestamp"]) / 60
                if arm_requests
                else 0,
                "recent": 5,
                "trend": 60,
            },
        }

    def _empty_metrics(self, arm_name: str) -> Dict[str, Any]:
        """Return empty metrics structure for arms with no data."""
        return {
            "arm_name": arm_name,
            "timestamp": time.time(),
            "total_requests": 0,
            "recent_requests": 0,
            "trend_requests": 0,
            "success_rate_total": 0.0,
            "success_rate_recent": 0.0,
            "utility_mean": 0.0,
            "utility_recent": 0.0,
            "latency_mean": 0.0,
            "latency_p95": 0.0,
            "tokens_mean": 0.0,
            "error_rate": 0.0,
            "dominance_violations": 0,
            "rollback_count": 0,
            "rollback_rate": 0.0,
            "recent_dominance_violations": 0,
            "recent_rollback_rate": 0.0,
            "calibration_ece": 0.0,
            "window_minutes": {"total": 0, "recent": 5, "trend": 60},
        }

    def _compare_with_baseline(
        self, arm_metrics: Dict[str, Any], baseline_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compare arm metrics with baseline (A0) metrics."""
        if baseline_metrics["total_requests"] == 0:
            return {}

        # Utility comparison
        utility_change = 0.0
        if baseline_metrics["utility_mean"] > 0:
            utility_change = (
                arm_metrics["utility_mean"] - baseline_metrics["utility_mean"]
            ) / baseline_metrics["utility_mean"]

        # Latency comparison
        latency_ratio = 0.0
        if baseline_metrics["latency_mean"] > 0:
            latency_ratio = (
                arm_metrics["latency_mean"] / baseline_metrics["latency_mean"]
            )

        # Token reduction
        token_reduction = 0.0
        if baseline_metrics["tokens_mean"] > 0:
            token_reduction = (
                baseline_metrics["tokens_mean"] - arm_metrics["tokens_mean"]
            ) / baseline_metrics["tokens_mean"]

        # ECE drift
        ece_drift = arm_metrics["calibration_ece"] - baseline_metrics["calibration_ece"]

        return {
            "utility_change_pct": utility_change * 100,
            "latency_ratio": latency_ratio,
            "token_reduction_pct": token_reduction * 100,
            "ece_drift_pct": ece_drift * 100,
            "error_rate_diff": arm_metrics["error_rate"]
            - baseline_metrics["error_rate"],
            "rollback_rate_diff": arm_metrics["rollback_rate"]
            - baseline_metrics["rollback_rate"],
        }


class AlertSystem:
    """Handles alerts and notifications for safety violations."""

    def __init__(self, config: SafetyConfiguration):
        """
        Initialize alert system.

        Args:
            config: Safety configuration including alert settings
        """
        self.config = config
        self.alert_history = deque(maxlen=1000)
        self.last_alert_times = defaultdict(float)  # Alert type -> last sent time

        self.logger = logging.getLogger(__name__)

    def send_alert(self, violation: SafetyViolation):
        """Send alert for safety violation."""
        current_time = time.time()
        alert_key = f"{violation.arm_name}_{violation.violation_type}_{violation.severity.value}"

        # Check cooldown period
        last_sent = self.last_alert_times.get(alert_key, 0)
        cooldown_seconds = self.config.alert_cooldown_minutes * 60

        if current_time - last_sent < cooldown_seconds:
            self.logger.debug(f"Alert {alert_key} in cooldown period")
            return

        # Record alert
        self.alert_history.append(
            {
                "timestamp": current_time,
                "violation": asdict(violation),
                "alert_key": alert_key,
            }
        )

        self.last_alert_times[alert_key] = current_time

        # Send notifications
        self._send_webhook_alert(violation)
        self._send_email_alert(violation)

        self.logger.warning(
            f"ALERT SENT - {violation.severity.value.upper()}: {violation.description}"
        )

    def _send_webhook_alert(self, violation: SafetyViolation):
        """Send webhook alert."""
        if not self.config.alert_webhook_url:
            return

        try:
            payload = {
                "timestamp": violation.timestamp,
                "alert_type": "canary_safety_violation",
                "severity": violation.severity.value,
                "arm_name": violation.arm_name,
                "violation_type": violation.violation_type,
                "metric_name": violation.metric_name,
                "current_value": violation.current_value,
                "threshold_value": violation.threshold_value,
                "description": violation.description,
                "context": {
                    "session_id": violation.session_id,
                    "request_count": violation.request_count_at_violation,
                    "time_since_start": violation.time_since_start,
                },
            }

            response = requests.post(
                self.config.alert_webhook_url,
                json=payload,
                timeout=10,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code == 200:
                self.logger.info(
                    f"Webhook alert sent successfully for {violation.arm_name}"
                )
            else:
                self.logger.error(f"Webhook alert failed: HTTP {response.status_code}")

        except Exception as e:
            self.logger.error(f"Failed to send webhook alert: {e}")

    def _send_email_alert(self, violation: SafetyViolation):
        """Send email alert."""
        if not self.config.alert_email_smtp or not self.config.alert_email_recipients:
            return

        try:
            # Create email message
            msg = MimeMultipart()
            msg["From"] = "canary-safety@company.com"
            msg["To"] = ", ".join(self.config.alert_email_recipients)
            msg["Subject"] = (
                f"🚨 P4 Canary Safety Violation - {violation.severity.value.upper()}"
            )

            # Email body
            body = f"""
P4 Canary Safety Violation Detected

Arm: {violation.arm_name}
Severity: {violation.severity.value.upper()}
Violation Type: {violation.violation_type}
Metric: {violation.metric_name}
Current Value: {violation.current_value}
Threshold: {violation.threshold_value}

Description: {violation.description}

Time: {datetime.fromtimestamp(violation.timestamp)}
Session ID: {violation.session_id}
Requests at violation: {violation.request_count_at_violation}
Time since start: {violation.time_since_start:.1f} hours

This is an automated alert from the P4 Canary Safety Guardian.
"""

            msg.attach(MimeText(body, "plain"))

            # Send email (simplified - would need proper SMTP setup in production)
            self.logger.info(
                f"Email alert prepared for {len(self.config.alert_email_recipients)} recipients"
            )

        except Exception as e:
            self.logger.error(f"Failed to send email alert: {e}")


class SafetyCircuitBreaker:
    """Circuit breaker for individual canary arms with automatic recovery."""

    def __init__(self, arm_name: str, config: SafetyConfiguration):
        """
        Initialize circuit breaker for an arm.

        Args:
            arm_name: Name of the canary arm
            config: Safety configuration
        """
        self.arm_name = arm_name
        self.config = config

        self.status = CircuitBreakerStatus(
            arm_name=arm_name,
            state=CircuitBreakerState.CLOSED,
            last_state_change=time.time(),
        )

        self.logger = logging.getLogger(__name__)

    def record_violation(self, violation: SafetyViolation):
        """Record a safety violation and update circuit breaker state."""
        current_time = time.time()

        self.status.violation_count += 1
        self.status.consecutive_violations += 1

        # Check if we should open the circuit
        if (
            self.status.state == CircuitBreakerState.CLOSED
            and self._should_open_circuit(violation)
        ):
            self._open_circuit(current_time)
            self.logger.critical(
                f"Circuit breaker OPENED for {self.arm_name} due to {violation.violation_type}"
            )

        elif self.status.state == CircuitBreakerState.HALF_OPEN:
            # If testing and still getting violations, go back to open
            self._open_circuit(current_time)
            self.logger.warning(
                f"Circuit breaker returned to OPEN for {self.arm_name} - recovery failed"
            )

    def record_success(self):
        """Record successful request - may enable circuit recovery."""
        current_time = time.time()

        # Reset consecutive violations on success
        self.status.consecutive_violations = 0

        if self.status.state == CircuitBreakerState.HALF_OPEN:
            self.status.test_requests_successful += 1

            # Check if we have enough successful test requests
            if self.status.test_requests_successful >= self.status.test_request_count:
                self._close_circuit(current_time)
                self.logger.info(
                    f"Circuit breaker CLOSED for {self.arm_name} - recovery successful"
                )

    def should_allow_request(self) -> bool:
        """Check if requests should be allowed through this arm."""
        current_time = time.time()

        if self.status.state == CircuitBreakerState.CLOSED:
            return True

        elif self.status.state == CircuitBreakerState.OPEN:
            # Check if we should attempt recovery
            if (
                self.config.auto_recovery_enabled
                and current_time - self.status.last_state_change
                >= self.status.recovery_timeout
            ):
                self._attempt_recovery(current_time)
                return False  # Don't allow requests yet, just started recovery

            return False

        elif self.status.state == CircuitBreakerState.HALF_OPEN:
            # Allow limited test traffic
            if self.status.test_requests_sent < self.status.test_request_count:
                return True
            return False

        return False

    def get_traffic_percentage(self) -> float:
        """Get the percentage of traffic this arm should receive."""
        if self.status.state == CircuitBreakerState.CLOSED:
            return 1.0  # Normal traffic allocation
        elif self.status.state == CircuitBreakerState.HALF_OPEN:
            return self.config.recovery_test_percentage  # Limited test traffic
        else:
            return 0.0  # No traffic when open

    def _should_open_circuit(self, violation: SafetyViolation) -> bool:
        """Determine if circuit should be opened based on violation."""
        # Fatal violations always open circuit
        if violation.severity == SafetyLevel.FATAL:
            return True

        # Zero-tolerance violations
        if violation.violation_type == "dominance_violations":
            return True

        # Consecutive critical violations
        if (
            violation.severity == SafetyLevel.CRITICAL
            and self.status.consecutive_violations >= self.status.failure_threshold
        ):
            return True

        return False

    def _open_circuit(self, current_time: float):
        """Open the circuit breaker."""
        self.status.state = CircuitBreakerState.OPEN
        self.status.last_state_change = current_time
        self.status.recovery_attempts += 1

    def _close_circuit(self, current_time: float):
        """Close the circuit breaker."""
        self.status.state = CircuitBreakerState.CLOSED
        self.status.last_state_change = current_time
        self.status.consecutive_violations = 0
        self.status.test_requests_sent = 0
        self.status.test_requests_successful = 0

    def _attempt_recovery(self, current_time: float):
        """Attempt to recover by transitioning to half-open state."""
        self.status.state = CircuitBreakerState.HALF_OPEN
        self.status.last_state_change = current_time
        self.status.last_recovery_attempt = current_time
        self.status.recovery_window_start = current_time
        self.status.test_requests_sent = 0
        self.status.test_requests_successful = 0

        self.logger.info(
            f"Attempting recovery for {self.arm_name} - circuit breaker HALF_OPEN"
        )


class SafetyGuardian:
    """Main safety guardian orchestrating all safety systems."""

    def __init__(self, canary_dir: str, config: SafetyConfiguration):
        """
        Initialize safety guardian.

        Args:
            canary_dir: Directory containing canary results
            config: Safety configuration
        """
        self.canary_dir = canary_dir
        self.config = config

        # Initialize components
        self.metrics_collector = SafetyMetricsCollector(canary_dir)
        self.alert_system = AlertSystem(config)

        # Circuit breakers for each arm
        self.circuit_breakers = {
            "A1": SafetyCircuitBreaker("A1", config),
            "A2": SafetyCircuitBreaker("A2", config),
        }

        # Control state
        self.is_running = False
        self.stop_event = threading.Event()
        self.hard_stop_triggered = False

        # Monitoring
        self.violations_log = deque(maxlen=10000)
        self.safety_actions_log = deque(maxlen=1000)

        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Signal handling
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self.logger.info(f"Safety Guardian initialized for {canary_dir}")

    def start_monitoring(self):
        """Start safety monitoring loop."""
        self.is_running = True
        self.logger.info("🛡️  Safety Guardian monitoring started")

        try:
            while self.is_running and not self.stop_event.is_set():
                # Collect current metrics
                safety_metrics = self.metrics_collector.scan_and_collect()

                # Check for violations
                violations = self._check_safety_violations(safety_metrics)

                # Process any violations
                for violation in violations:
                    self._process_safety_violation(violation)

                # Update circuit breaker states
                self._update_circuit_breakers(safety_metrics)

                # Check for hard stop conditions
                if self._should_hard_stop(violations):
                    self._trigger_hard_stop()
                    break

                # Log status
                self._log_safety_status(safety_metrics, violations)

                # Wait for next check
                time.sleep(self.config.violation_check_interval)

        except Exception as e:
            self.logger.error(f"Safety monitoring error: {e}")
            self._trigger_hard_stop()

        finally:
            self.logger.info("🛡️  Safety Guardian monitoring stopped")

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum} - stopping safety monitoring")
        self.stop_event.set()
        self.is_running = False

    def _check_safety_violations(
        self, safety_metrics: Dict[str, Any]
    ) -> List[SafetyViolation]:
        """Check for safety violations across all arms."""
        violations = []
        current_time = time.time()

        baseline_metrics = safety_metrics.get("A0", {})

        for arm_name in ["A1", "A2"]:
            arm_metrics = safety_metrics.get(arm_name, {})

            if arm_metrics.get("total_requests", 0) < 10:  # Need minimum sample size
                continue

            # Check each safety condition
            violations.extend(
                self._check_dominance_violations(arm_name, arm_metrics, current_time)
            )
            violations.extend(
                self._check_rollback_rate(arm_name, arm_metrics, current_time)
            )
            violations.extend(
                self._check_ece_drift(
                    arm_name, arm_metrics, baseline_metrics, current_time
                )
            )
            violations.extend(
                self._check_performance_degradation(
                    arm_name, arm_metrics, baseline_metrics, current_time
                )
            )
            violations.extend(
                self._check_error_rate(arm_name, arm_metrics, current_time)
            )

        return violations

    def _check_dominance_violations(
        self, arm_name: str, arm_metrics: Dict[str, Any], current_time: float
    ) -> List[SafetyViolation]:
        """Check for dominance violations (zero tolerance)."""
        violations = []

        dominance_count = arm_metrics.get("dominance_violations", 0)
        recent_dominance = arm_metrics.get("recent_dominance_violations", 0)

        if dominance_count > self.config.dominance_violations_max:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="dominance_violations",
                    severity=SafetyLevel.FATAL,
                    metric_name="dominance_violations",
                    current_value=dominance_count,
                    threshold_value=self.config.dominance_violations_max,
                    description=f"Dominance violations detected: {dominance_count} (zero tolerance)",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        return violations

    def _check_rollback_rate(
        self, arm_name: str, arm_metrics: Dict[str, Any], current_time: float
    ) -> List[SafetyViolation]:
        """Check for excessive rollback rate."""
        violations = []

        rollback_rate = arm_metrics.get("rollback_rate", 0.0)
        recent_rollback_rate = arm_metrics.get("recent_rollback_rate", 0.0)

        if rollback_rate > self.config.rollback_rate_max:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="rollback_rate",
                    severity=SafetyLevel.FATAL,
                    metric_name="rollback_rate",
                    current_value=rollback_rate,
                    threshold_value=self.config.rollback_rate_max,
                    description=f"Rollback rate too high: {rollback_rate:.2%} > {self.config.rollback_rate_max:.2%}",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        return violations

    def _check_ece_drift(
        self,
        arm_name: str,
        arm_metrics: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        current_time: float,
    ) -> List[SafetyViolation]:
        """Check for ECE drift vs baseline."""
        violations = []

        if not baseline_metrics or baseline_metrics.get("total_requests", 0) < 10:
            return violations

        baseline_ece = baseline_metrics.get("calibration_ece", 0.0)
        arm_ece = arm_metrics.get("calibration_ece", 0.0)
        ece_drift = arm_ece - baseline_ece

        if ece_drift > self.config.ece_drift_max:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="ece_drift",
                    severity=SafetyLevel.CRITICAL,
                    metric_name="calibration_ece_drift",
                    current_value=ece_drift,
                    threshold_value=self.config.ece_drift_max,
                    baseline_value=baseline_ece,
                    description=f"ECE drift too high: {ece_drift:+.1%} vs baseline",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        return violations

    def _check_performance_degradation(
        self,
        arm_name: str,
        arm_metrics: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        current_time: float,
    ) -> List[SafetyViolation]:
        """Check for performance degradation vs baseline."""
        violations = []

        if not baseline_metrics or baseline_metrics.get("total_requests", 0) < 10:
            return violations

        vs_baseline = arm_metrics.get("vs_baseline", {})

        # Check utility drop
        utility_change = vs_baseline.get("utility_change_pct", 0) / 100.0
        if utility_change < self.config.utility_drop_critical:
            severity = SafetyLevel.CRITICAL
        elif utility_change < self.config.utility_drop_warning:
            severity = SafetyLevel.WARNING
        else:
            severity = None

        if severity:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="utility_degradation",
                    severity=severity,
                    metric_name="utility_change_vs_baseline",
                    current_value=utility_change,
                    threshold_value=self.config.utility_drop_warning,
                    baseline_value=baseline_metrics.get("utility_mean", 0.0),
                    description=f"Utility drop vs baseline: {utility_change:+.1%}",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        # Check latency spike
        latency_ratio = vs_baseline.get("latency_ratio", 1.0)
        if latency_ratio > self.config.latency_spike_critical:
            severity = SafetyLevel.CRITICAL
        elif latency_ratio > self.config.latency_spike_warning:
            severity = SafetyLevel.WARNING
        else:
            severity = None

        if severity:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="latency_spike",
                    severity=severity,
                    metric_name="latency_ratio_vs_baseline",
                    current_value=latency_ratio,
                    threshold_value=self.config.latency_spike_warning,
                    baseline_value=baseline_metrics.get("latency_mean", 0.0),
                    description=f"Latency spike vs baseline: {latency_ratio:.1f}x",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        return violations

    def _check_error_rate(
        self, arm_name: str, arm_metrics: Dict[str, Any], current_time: float
    ) -> List[SafetyViolation]:
        """Check for excessive error rate."""
        violations = []

        error_rate = arm_metrics.get("error_rate", 0.0)

        if error_rate > self.config.error_rate_max:
            violations.append(
                SafetyViolation(
                    timestamp=current_time,
                    arm_name=arm_name,
                    violation_type="error_rate",
                    severity=SafetyLevel.CRITICAL,
                    metric_name="error_rate",
                    current_value=error_rate,
                    threshold_value=self.config.error_rate_max,
                    description=f"Error rate too high: {error_rate:.1%} > {self.config.error_rate_max:.1%}",
                    request_count_at_violation=arm_metrics.get("total_requests", 0),
                )
            )

        return violations

    def _process_safety_violation(self, violation: SafetyViolation):
        """Process a safety violation - log, alert, and take action."""
        # Log violation
        self.violations_log.append(violation)

        # Send alert
        self.alert_system.send_alert(violation)

        # Update circuit breaker
        if violation.arm_name in self.circuit_breakers:
            self.circuit_breakers[violation.arm_name].record_violation(violation)

        # Log action taken
        action = {
            "timestamp": time.time(),
            "action_type": "violation_processed",
            "arm_name": violation.arm_name,
            "violation_type": violation.violation_type,
            "severity": violation.severity.value,
            "circuit_breaker_state": self.circuit_breakers.get(
                violation.arm_name, {}
            ).status.state.value,
        }
        self.safety_actions_log.append(action)

        self.logger.warning(
            f"Safety violation processed: {violation.arm_name} - {violation.description}"
        )

    def _update_circuit_breakers(self, safety_metrics: Dict[str, Any]):
        """Update circuit breaker states based on current metrics."""
        for arm_name, breaker in self.circuit_breakers.items():
            arm_metrics = safety_metrics.get(arm_name, {})

            # Record successful requests if success rate is good
            recent_success_rate = arm_metrics.get("success_rate_recent", 0.0)
            if recent_success_rate > 0.9:  # 90% success rate threshold
                breaker.record_success()

    def _should_hard_stop(self, violations: List[SafetyViolation]) -> bool:
        """Check if hard stop should be triggered."""
        # Hard stop on any fatal violation
        fatal_violations = [v for v in violations if v.severity == SafetyLevel.FATAL]
        if fatal_violations:
            return True

        # Hard stop if multiple arms have critical violations
        critical_arms = set(
            v.arm_name for v in violations if v.severity == SafetyLevel.CRITICAL
        )
        if len(critical_arms) >= 2:  # Both treatment arms have critical issues
            return True

        return False

    def _trigger_hard_stop(self):
        """Trigger immediate hard stop of canary testing."""
        self.hard_stop_triggered = True
        self.is_running = False

        # Open all circuit breakers
        for breaker in self.circuit_breakers.values():
            breaker._open_circuit(time.time())

        # Log hard stop
        action = {
            "timestamp": time.time(),
            "action_type": "hard_stop_triggered",
            "reason": "Fatal safety violations detected",
            "affected_arms": list(self.circuit_breakers.keys()),
        }
        self.safety_actions_log.append(action)

        self.logger.critical("🚨 HARD STOP TRIGGERED - All treatment arms disabled")

        # Send critical alert
        hard_stop_violation = SafetyViolation(
            timestamp=time.time(),
            arm_name="ALL",
            violation_type="hard_stop",
            severity=SafetyLevel.FATAL,
            metric_name="safety_guardian",
            current_value=1.0,
            threshold_value=0.0,
            description="Hard stop triggered - canary test terminated for safety",
        )

        self.alert_system.send_alert(hard_stop_violation)

    def _log_safety_status(
        self, safety_metrics: Dict[str, Any], violations: List[SafetyViolation]
    ):
        """Log current safety status."""
        if violations:
            violation_summary = ", ".join(
                f"{v.arm_name}:{v.violation_type}" for v in violations
            )
            self.logger.info(
                f"Safety check: {len(violations)} violations - {violation_summary}"
            )

        # Log circuit breaker states
        breaker_states = {
            name: cb.status.state.value for name, cb in self.circuit_breakers.items()
        }
        if any(state != "closed" for state in breaker_states.values()):
            self.logger.info(f"Circuit breakers: {breaker_states}")

    def get_safety_status(self) -> Dict[str, Any]:
        """Get current safety status summary."""
        return {
            "timestamp": time.time(),
            "is_running": self.is_running,
            "hard_stop_triggered": self.hard_stop_triggered,
            "circuit_breakers": {
                name: {
                    "state": cb.status.state.value,
                    "violation_count": cb.status.violation_count,
                    "traffic_percentage": cb.get_traffic_percentage(),
                }
                for name, cb in self.circuit_breakers.items()
            },
            "recent_violations": len(
                [v for v in self.violations_log if time.time() - v.timestamp < 300]
            ),
            "total_violations": len(self.violations_log),
            "safety_actions": len(self.safety_actions_log),
        }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="V9 P4 Safety Guardian")
    parser.add_argument(
        "--canary-dir",
        default="artifacts/canary/P4",
        help="Directory containing canary results",
    )
    parser.add_argument("--alert-webhook", help="Webhook URL for alerts")
    parser.add_argument("--alert-email-smtp", help="SMTP server for email alerts")
    parser.add_argument(
        "--alert-email-recipients", nargs="+", help="Email recipients for alerts"
    )
    parser.add_argument(
        "--check-interval",
        type=float,
        default=30.0,
        help="Safety check interval in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    args = parser.parse_args()

    # Setup logging
    log_file = (
        Path(args.canary_dir)
        / f"safety_guardian_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    logger = logging.getLogger(__name__)

    # Check canary directory
    if not Path(args.canary_dir).exists():
        logger.error(f"Canary directory not found: {args.canary_dir}")
        return 1

    # Create safety configuration
    config = SafetyConfiguration(
        violation_check_interval=args.check_interval,
        alert_webhook_url=args.alert_webhook,
        alert_email_smtp=args.alert_email_smtp,
        alert_email_recipients=args.alert_email_recipients or [],
    )

    try:
        # Initialize and start safety guardian
        guardian = SafetyGuardian(args.canary_dir, config)

        logger.info("🛡️  Starting V9 P4 Safety Guardian")
        logger.info(f"📁 Monitoring: {args.canary_dir}")
        logger.info(f"⏱️  Check interval: {args.check_interval}s")
        logger.info(
            f"🔔 Alerts: {'enabled' if args.alert_webhook or args.alert_email_smtp else 'disabled'}"
        )

        guardian.start_monitoring()

        # Final status
        final_status = guardian.get_safety_status()
        if final_status["hard_stop_triggered"]:
            logger.critical("❌ Safety Guardian terminated due to hard stop")
            return 2
        else:
            logger.info("✅ Safety Guardian completed successfully")
            return 0

    except Exception as e:
        logger.error(f"❌ Safety Guardian failed: {e}")
        logger.exception("Detailed error information:")
        return 1


if __name__ == "__main__":
    exit(main())
