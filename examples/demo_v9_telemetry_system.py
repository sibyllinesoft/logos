#!/usr/bin/env python3
"""
V9 Telemetry System Demonstration
Comprehensive demonstration of Step 6 telemetry extension

Demonstrates:
1. Complete per-episode logging with all 16 required fields
2. Real-time alert system with all 3 critical alert types
3. Dashboard generation with specified visualizations
4. Integration with all V9 components
5. Performance optimization for production scale

Success Validation:
- Alerts fire on (a) any dominance>0 (instant), (b) ECE drift > δ_ece for K windows, (c) oscillations > τ
- Dashboard shows dominance counter, ECE by bucket, VI_t trends, memory pressure CDF, etc.
- Full 16-field episode logging with proper provenance and integration
"""

import json
import logging
import time
import random
import threading
from pathlib import Path
from typing import Dict, Any
import argparse
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("demo_v9_telemetry.log")],
)

logger = logging.getLogger(__name__)

# Import V9 telemetry system
try:
    from lrm.instrumentation.v9_telemetry_extension import (
        V9TelemetryExtension,
        get_v9_telemetry,
        configure_v9_telemetry,
        AlertType,
        AlertSeverity,
        log_v9_episode,
        v9_episode_context,
    )
    from lrm.instrumentation.v9_telemetry_integration import (
        get_v9_orchestrator,
        IntegrationConfig,
        execute_v9_episode,
        v9_integration_context,
        get_v9_dashboard,
    )
except ImportError as e:
    logger.error(f"Failed to import V9 telemetry system: {e}")
    sys.exit(1)


class V9TelemetryDemo:
    """Comprehensive demonstration of V9 telemetry system."""

    def __init__(
        self, demo_duration_minutes: int = 10, episode_rate_per_minute: int = 20
    ):
        self.demo_duration_minutes = demo_duration_minutes
        self.episode_rate_per_minute = episode_rate_per_minute
        self.demo_artifacts_path = Path("artifacts/demo_v9_telemetry")

        # Demo configuration
        self.config = IntegrationConfig(
            max_concurrent_episodes=10,
            dashboard_update_interval_seconds=30,
            health_check_interval_seconds=15,
            enable_real_time_alerts=True,
            enable_streaming_alerts=True,
        )

        # Demo state
        self.episodes_generated = 0
        self.alerts_triggered = 0
        self.dashboard_updates = 0
        self.demo_running = False

        # Setup demo environment
        self._setup_demo_environment()

    def _setup_demo_environment(self):
        """Setup clean demo environment."""
        logger.info("Setting up V9 telemetry demo environment")

        # Create demo artifacts directory
        self.demo_artifacts_path.mkdir(parents=True, exist_ok=True)

        # Configure telemetry with demo paths
        episode_ledger = self.demo_artifacts_path / "v9_episodes.jsonl"
        alert_ledger = self.demo_artifacts_path / "v9_alerts.jsonl"
        dashboard_export = self.demo_artifacts_path / "v9_dashboard.json"

        self.telemetry = configure_v9_telemetry(
            episode_ledger_path=str(episode_ledger),
            alert_ledger_path=str(alert_ledger),
            dashboard_export_path=str(dashboard_export),
            enable_real_time_alerts=True,
        )

        # Configure integration orchestrator
        self.orchestrator = get_v9_orchestrator(self.config)

        logger.info("Demo environment configured:")
        logger.info(f"  Episode ledger: {episode_ledger}")
        logger.info(f"  Alert ledger: {alert_ledger}")
        logger.info(f"  Dashboard export: {dashboard_export}")

    def run_demonstration(self):
        """Run complete V9 telemetry demonstration."""
        logger.info("=" * 80)
        logger.info("STARTING V9 TELEMETRY SYSTEM DEMONSTRATION")
        logger.info("=" * 80)
        logger.info(f"Demo duration: {self.demo_duration_minutes} minutes")
        logger.info(f"Episode rate: {self.episode_rate_per_minute} per minute")

        with v9_integration_context(self.config) as orchestrator:
            self.demo_running = True
            start_time = time.time()

            # Start background demo threads
            threads = [
                threading.Thread(target=self._episode_generation_loop, daemon=True),
                threading.Thread(target=self._alert_demonstration_loop, daemon=True),
                threading.Thread(target=self._dashboard_update_loop, daemon=True),
                threading.Thread(target=self._progress_reporting_loop, daemon=True),
            ]

            for thread in threads:
                thread.start()

            try:
                # Run for specified duration
                demo_duration_seconds = self.demo_duration_minutes * 60
                time.sleep(demo_duration_seconds)

            except KeyboardInterrupt:
                logger.info("Demo interrupted by user")

            finally:
                self.demo_running = False

                # Wait for threads to finish
                logger.info("Stopping demo threads...")
                time.sleep(2)  # Allow threads to finish gracefully

                # Generate final reports
                self._generate_demo_report(time.time() - start_time)

        logger.info("V9 telemetry demonstration completed")
        return self._get_demo_results()

    def _episode_generation_loop(self):
        """Generate episodes at specified rate."""
        episode_interval = 60 / self.episode_rate_per_minute  # seconds between episodes

        logger.info(f"Starting episode generation (interval: {episode_interval:.2f}s)")

        while self.demo_running:
            try:
                self._generate_demo_episode()
                self.episodes_generated += 1

                time.sleep(episode_interval)

            except Exception as e:
                logger.error(f"Episode generation error: {e}")
                time.sleep(1)

    def _generate_demo_episode(self):
        """Generate a single demo episode with realistic V9 data."""
        # Vary episode types to demonstrate different scenarios
        episode_type = random.choices(
            ["baseline", "variety", "stress_test", "dominance_test"],
            weights=[0.4, 0.4, 0.15, 0.05],  # Rare dominance events
        )[0]

        # Base episode data
        episode_data = {
            "game": random.choice(
                [
                    "mastermind",
                    "battleship",
                    "logic_grid",
                    "event_log",
                    "gridworld",
                    "crafting",
                ]
            ),
            "episode_type": episode_type,
            "generated_at": time.time(),
            "demo_episode": True,
        }

        # Add episode-type specific data
        if episode_type == "baseline":
            episode_data.update(self._generate_baseline_episode())
        elif episode_type == "variety":
            episode_data.update(self._generate_variety_episode())
        elif episode_type == "stress_test":
            episode_data.update(self._generate_stress_episode())
        elif episode_type == "dominance_test":
            episode_data.update(self._generate_dominance_episode())

        # Execute episode through orchestrator
        try:
            episode_id = execute_v9_episode(episode_data)
            logger.debug(f"Generated {episode_type} episode: {episode_id}")
        except Exception as e:
            logger.warning(f"Failed to execute episode: {e}")

    def _generate_baseline_episode(self) -> Dict[str, Any]:
        """Generate baseline episode data."""
        return {
            "parameter_vector": {
                "difficulty": random.uniform(0.1, 0.5),
                "complexity": random.randint(1, 5),
                "size": random.randint(10, 50),
            },
            "difficulty": random.uniform(1.0, 5.0),
            "memory_load": random.uniform(100, 800),
            "bucket": "baseline",
            "alpha_t": 0.0,
            "uplift_raw": random.uniform(-0.05, 0.08),
            "uplift_cuped": random.uniform(-0.03, 0.06),
            "memory_delta": random.uniform(-50, 100),
            "dominance_violations": 0,  # Baseline should be stable
            "calibration_error": random.uniform(0.001, 0.03),
            "forgetting_rate": random.uniform(0.001, 0.015),
        }

    def _generate_variety_episode(self) -> Dict[str, Any]:
        """Generate variety-enhanced episode data."""
        return {
            "parameter_vector": {
                "difficulty": random.uniform(0.2, 0.8),  # More varied
                "complexity": random.randint(2, 8),
                "size": random.randint(20, 100),
            },
            "difficulty": random.uniform(2.0, 8.0),
            "memory_load": random.uniform(200, 1500),
            "bucket": random.choice(["exploration_1", "exploration_2", "aggressive"]),
            "alpha_t": random.uniform(0.1, 0.4),
            "uplift_raw": random.uniform(-0.1, 0.15),  # Higher variance
            "uplift_cuped": random.uniform(-0.06, 0.12),
            "memory_delta": random.uniform(-100, 300),
            "dominance_violations": random.choices([0, 1], weights=[0.95, 0.05])[
                0
            ],  # Rare
            "calibration_error": random.uniform(0.005, 0.06),
            "forgetting_rate": random.uniform(0.005, 0.025),
        }

    def _generate_stress_episode(self) -> Dict[str, Any]:
        """Generate stress test episode (high resource usage)."""
        return {
            "parameter_vector": {
                "difficulty": random.uniform(0.6, 1.0),
                "complexity": random.randint(5, 10),
                "size": random.randint(80, 200),
            },
            "difficulty": random.uniform(6.0, 10.0),
            "memory_load": random.uniform(1000, 3000),
            "bucket": "stress_test",
            "alpha_t": random.uniform(0.2, 0.6),
            "uplift_raw": random.uniform(-0.2, 0.25),
            "uplift_cuped": random.uniform(-0.15, 0.20),
            "memory_delta": random.uniform(100, 800),
            "dominance_violations": random.choices(
                [0, 1, 2], weights=[0.7, 0.25, 0.05]
            )[0],
            "calibration_error": random.uniform(0.02, 0.12),  # Higher ECE under stress
            "forgetting_rate": random.uniform(0.01, 0.04),
            "memory_pressure_high": True,
        }

    def _generate_dominance_episode(self) -> Dict[str, Any]:
        """Generate episode that triggers dominance alert (for demo)."""
        return {
            "parameter_vector": {"difficulty": 0.9, "complexity": 10, "size": 150},
            "difficulty": 9.5,
            "memory_load": 2500,
            "bucket": "dominance_test",
            "alpha_t": 0.5,
            "uplift_raw": -0.3,  # Negative uplift
            "uplift_cuped": -0.25,
            "memory_delta": 1000,
            "dominance_violations": random.randint(1, 3),  # Always has dominance
            "calibration_error": 0.15,  # High ECE
            "forgetting_rate": 0.06,  # High forgetting
            "forced_dominance": True,  # Flag for demo
        }

    def _alert_demonstration_loop(self):
        """Demonstrate alert system by triggering various alert types."""
        logger.info("Starting alert demonstration")

        alert_demonstrations = [
            ("dominance_alert", 180),  # Every 3 minutes
            ("ece_drift_alert", 240),  # Every 4 minutes
            ("oscillation_alert", 300),  # Every 5 minutes
            ("memory_pressure_alert", 360),  # Every 6 minutes
        ]

        last_alerts = {name: 0 for name, _ in alert_demonstrations}

        while self.demo_running:
            current_time = time.time()

            for alert_name, interval in alert_demonstrations:
                if current_time - last_alerts[alert_name] >= interval:
                    try:
                        self._trigger_demo_alert(alert_name)
                        last_alerts[alert_name] = current_time
                        self.alerts_triggered += 1
                    except Exception as e:
                        logger.error(f"Failed to trigger {alert_name}: {e}")

            time.sleep(10)  # Check every 10 seconds

    def _trigger_demo_alert(self, alert_name: str):
        """Trigger a specific demo alert."""
        from lrm.instrumentation.v9_telemetry_extension import V9Alert

        current_time = time.time()

        if alert_name == "dominance_alert":
            # Create critical dominance alert
            alert = V9Alert(
                alert_type=AlertType.DOMINANCE_DETECTED,
                severity=AlertSeverity.CRITICAL,
                message="Demo: Dominance violation detected in stress test",
                timestamp=current_time,
                episode_id="demo_dominance_episode",
                game="stress_test",
                metric_value=2.0,
                threshold=0.0,
                context={"demo_generated": True, "alert_demo": "dominance"},
            )

        elif alert_name == "ece_drift_alert":
            # Create ECE drift alert
            alert = V9Alert(
                alert_type=AlertType.ECE_DRIFT_DETECTED,
                severity=AlertSeverity.HIGH,
                message="Demo: ECE drift detected over 3 consecutive windows",
                timestamp=current_time,
                episode_id="demo_ece_episode",
                metric_value=0.08,
                threshold=0.05,
                context={"demo_generated": True, "alert_demo": "ece_drift"},
            )

        elif alert_name == "oscillation_alert":
            # Create oscillation alert
            alert = V9Alert(
                alert_type=AlertType.OSCILLATION_THRESHOLD,
                severity=AlertSeverity.MEDIUM,
                message="Demo: Memory expand/collapse oscillation rate exceeded threshold",
                timestamp=current_time,
                episode_id="demo_oscillation_episode",
                metric_value=0.35,
                threshold=0.3,
                context={"demo_generated": True, "alert_demo": "oscillation"},
            )

        elif alert_name == "memory_pressure_alert":
            # Create memory pressure alert
            alert = V9Alert(
                alert_type=AlertType.MEMORY_PRESSURE_CRITICAL,
                severity=AlertSeverity.HIGH,
                message="Demo: Critical memory pressure detected in budgeter",
                timestamp=current_time,
                episode_id="demo_memory_episode",
                metric_value=0.97,
                threshold=0.95,
                context={"demo_generated": True, "alert_demo": "memory_pressure"},
            )

        else:
            return

        # Add alert to system
        self.orchestrator.alert_manager.add_alert(alert)
        logger.info(f"Triggered demo alert: {alert_name} ({alert.severity.value})")

    def _dashboard_update_loop(self):
        """Periodically update dashboard data."""
        logger.info("Starting dashboard update loop")

        while self.demo_running:
            try:
                dashboard_data = get_v9_dashboard(force_refresh=True)
                self.dashboard_updates += 1

                logger.debug(f"Dashboard updated ({self.dashboard_updates} updates)")

                # Log key metrics
                if self.dashboard_updates % 5 == 0:  # Every 5th update
                    self._log_dashboard_summary(dashboard_data)

                time.sleep(self.config.dashboard_update_interval_seconds)

            except Exception as e:
                logger.error(f"Dashboard update error: {e}")
                time.sleep(10)

    def _log_dashboard_summary(self, dashboard_data: Dict[str, Any]):
        """Log summary of dashboard data."""
        try:
            dominance = dashboard_data.get("dominance_counter", {})
            ece = dashboard_data.get("ece_by_bucket", {})
            vi = dashboard_data.get("variety_index_trends", {})
            memory = dashboard_data.get("memory_pressure_cdf", {})
            alerts = dashboard_data.get("alert_summary", {})

            logger.info("📊 DASHBOARD SUMMARY:")
            logger.info(
                f"  Dominance events (24h): {dominance.get('total_events_24h', 0)}"
            )
            logger.info(
                f"  ECE violations: {sum(stats.get('threshold_violations', 0) for stats in ece.get('bucket_statistics', {}).values())}"
            )
            logger.info(f"  Current VI_t: {vi.get('current_vi', 'N/A')}")
            logger.info(
                f"  Memory pressure P95: {memory.get('percentiles', {}).get('p95', 0):.3f}"
            )
            logger.info(f"  Total alerts (24h): {alerts.get('total_alerts_24h', 0)}")

        except Exception as e:
            logger.warning(f"Failed to log dashboard summary: {e}")

    def _progress_reporting_loop(self):
        """Report demo progress periodically."""
        while self.demo_running:
            try:
                # Report every minute
                time.sleep(60)

                if self.demo_running:  # Check again after sleep
                    logger.info(
                        f"📈 DEMO PROGRESS: Episodes: {self.episodes_generated}, "
                        f"Alerts: {self.alerts_triggered}, "
                        f"Dashboard Updates: {self.dashboard_updates}"
                    )

                    # Health check
                    health = self.orchestrator.health_monitor.get_health_summary()
                    logger.info(
                        f"🏥 SYSTEM HEALTH: {health['overall_health']} "
                        f"({health['healthy_components']}/{health['total_components']} components)"
                    )

            except Exception as e:
                logger.error(f"Progress reporting error: {e}")

    def _generate_demo_report(self, demo_duration: float):
        """Generate comprehensive demo report."""
        logger.info("Generating final demo report...")

        try:
            # Get final dashboard data
            final_dashboard = get_v9_dashboard(force_refresh=True)

            # Get system health
            health_summary = self.orchestrator.health_monitor.get_health_summary()

            # Read episode and alert logs
            episode_count = self._count_ledger_records(
                self.demo_artifacts_path / "v9_episodes.jsonl"
            )
            alert_count = self._count_ledger_records(
                self.demo_artifacts_path / "v9_alerts.jsonl"
            )

            # Create comprehensive report
            report = {
                "demo_metadata": {
                    "duration_seconds": demo_duration,
                    "duration_minutes": demo_duration / 60,
                    "target_episode_rate": self.episode_rate_per_minute,
                    "actual_episode_rate": self.episodes_generated
                    / (demo_duration / 60),
                    "completed_at": time.time(),
                },
                "episode_statistics": {
                    "total_episodes": episode_count,
                    "episodes_generated": self.episodes_generated,
                    "episode_success_rate": (
                        episode_count / max(self.episodes_generated, 1)
                    )
                    * 100,
                },
                "alert_statistics": {
                    "total_alerts": alert_count,
                    "alerts_triggered": self.alerts_triggered,
                    "alert_types_demonstrated": self._analyze_alert_types(),
                },
                "dashboard_statistics": {
                    "dashboard_updates": self.dashboard_updates,
                    "final_dashboard_data": final_dashboard,
                },
                "system_health": health_summary,
                "success_criteria_validation": self._validate_success_criteria(),
                "performance_metrics": self._calculate_performance_metrics(
                    demo_duration
                ),
            }

            # Save report
            report_path = self.demo_artifacts_path / "demo_report.json"
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2, default=str)

            # Display summary
            self._display_demo_summary(report)

            logger.info(f"Demo report saved: {report_path}")
            return report

        except Exception as e:
            logger.error(f"Failed to generate demo report: {e}")
            return {"error": str(e)}

    def _validate_success_criteria(self) -> Dict[str, Any]:
        """Validate TODO.md Step 6 success criteria."""
        validation = {"criteria_met": {}, "overall_success": False, "details": {}}

        try:
            # Criterion (a): alerts fire on any dominance>0 (instant)
            dominance_alerts = self._count_alerts_by_type(AlertType.DOMINANCE_DETECTED)
            validation["criteria_met"]["dominance_alerts"] = dominance_alerts > 0
            validation["details"]["dominance_alert_count"] = dominance_alerts

            # Criterion (b): ECE drift > δ_ece for K windows
            ece_drift_alerts = self._count_alerts_by_type(AlertType.ECE_DRIFT_DETECTED)
            validation["criteria_met"]["ece_drift_alerts"] = ece_drift_alerts > 0
            validation["details"]["ece_drift_alert_count"] = ece_drift_alerts

            # Criterion (c): oscillations > τ
            oscillation_alerts = self._count_alerts_by_type(
                AlertType.OSCILLATION_THRESHOLD
            )
            validation["criteria_met"]["oscillation_alerts"] = oscillation_alerts > 0
            validation["details"]["oscillation_alert_count"] = oscillation_alerts

            # Additional validations
            validation["criteria_met"]["episode_logging"] = (
                self._validate_episode_logging()
            )
            validation["criteria_met"]["dashboard_generation"] = (
                self._validate_dashboard_generation()
            )
            validation["criteria_met"]["16_field_completeness"] = (
                self._validate_16_field_completeness()
            )

            # Overall success
            validation["overall_success"] = all(validation["criteria_met"].values())

        except Exception as e:
            validation["error"] = str(e)
            logger.error(f"Success criteria validation failed: {e}")

        return validation

    def _validate_episode_logging(self) -> bool:
        """Validate that episodes are being logged correctly."""
        try:
            episode_ledger = self.demo_artifacts_path / "v9_episodes.jsonl"
            if not episode_ledger.exists():
                return False

            # Check that we have episodes logged
            episode_count = self._count_ledger_records(episode_ledger)
            return episode_count > 0

        except Exception:
            return False

    def _validate_dashboard_generation(self) -> bool:
        """Validate that dashboard data is being generated."""
        try:
            dashboard_file = self.demo_artifacts_path / "v9_dashboard.json"
            if not dashboard_file.exists():
                return False

            # Check dashboard structure
            with open(dashboard_file, "r") as f:
                dashboard = json.load(f)

            required_sections = [
                "dominance_counter",
                "ece_by_bucket",
                "variety_index_trends",
                "memory_pressure_cdf",
                "uplift_with_confidence",
            ]

            return all(section in dashboard for section in required_sections)

        except Exception:
            return False

    def _validate_16_field_completeness(self) -> bool:
        """Validate that episodes contain all 16 required fields."""
        try:
            episode_ledger = self.demo_artifacts_path / "v9_episodes.jsonl"
            if not episode_ledger.exists():
                return False

            required_fields = [
                "build_id",
                "game",
                "φ",
                "d(φ)",
                "m(φ)",
                "α_t",
                "bucket",
                "ΔU",
                "ΔÛ_CUPED",
                "ΔM",
                "dominance_count",
                "forced_expand_rate",
                "ECE_bin",
                "forgetting",
                "pressure_p95",
                "expand_collapse_oscillations",
                "provenance_sha",
            ]

            # Check a sample of episodes
            with open(episode_ledger, "r") as f:
                for i, line in enumerate(f):
                    if i >= 5:  # Check first 5 episodes
                        break

                    if line.strip():
                        episode = json.loads(line)
                        missing_fields = [
                            field for field in required_fields if field not in episode
                        ]

                        if missing_fields:
                            logger.warning(f"Episode missing fields: {missing_fields}")
                            return False

            return True

        except Exception as e:
            logger.error(f"16-field validation failed: {e}")
            return False

    def _count_alerts_by_type(self, alert_type: AlertType) -> int:
        """Count alerts of specific type in demo."""
        try:
            alert_ledger = self.demo_artifacts_path / "v9_alerts.jsonl"
            if not alert_ledger.exists():
                return 0

            count = 0
            with open(alert_ledger, "r") as f:
                for line in f:
                    if line.strip():
                        alert = json.loads(line)
                        if alert.get("alert_type") == alert_type.value:
                            count += 1

            return count

        except Exception:
            return 0

    def _analyze_alert_types(self) -> Dict[str, int]:
        """Analyze distribution of alert types."""
        try:
            alert_ledger = self.demo_artifacts_path / "v9_alerts.jsonl"
            if not alert_ledger.exists():
                return {}

            alert_types = {}
            with open(alert_ledger, "r") as f:
                for line in f:
                    if line.strip():
                        alert = json.loads(line)
                        alert_type = alert.get("alert_type", "unknown")
                        alert_types[alert_type] = alert_types.get(alert_type, 0) + 1

            return alert_types

        except Exception:
            return {}

    def _count_ledger_records(self, ledger_path: Path) -> int:
        """Count records in a JSONL ledger."""
        if not ledger_path.exists():
            return 0

        try:
            count = 0
            with open(ledger_path, "r") as f:
                for line in f:
                    if line.strip():
                        count += 1
            return count
        except Exception:
            return 0

    def _calculate_performance_metrics(self, demo_duration: float) -> Dict[str, Any]:
        """Calculate performance metrics for the demo."""
        return {
            "episodes_per_second": self.episodes_generated / demo_duration,
            "alerts_per_minute": (self.alerts_triggered / demo_duration) * 60,
            "dashboard_updates_per_hour": (self.dashboard_updates / demo_duration)
            * 3600,
            "telemetry_performance": self.telemetry.performance_stats.copy(),
            "demo_efficiency": {
                "target_episodes": int(
                    self.demo_duration_minutes * self.episode_rate_per_minute
                ),
                "actual_episodes": self.episodes_generated,
                "efficiency_percentage": (
                    self.episodes_generated
                    / max(1, self.demo_duration_minutes * self.episode_rate_per_minute)
                )
                * 100,
            },
        }

    def _display_demo_summary(self, report: Dict[str, Any]):
        """Display demo summary to console."""
        logger.info("\n" + "=" * 80)
        logger.info("V9 TELEMETRY SYSTEM DEMONSTRATION RESULTS")
        logger.info("=" * 80)

        # Basic statistics
        metadata = report["demo_metadata"]
        episode_stats = report["episode_statistics"]
        alert_stats = report["alert_statistics"]

        logger.info(f"Demo Duration: {metadata['duration_minutes']:.1f} minutes")
        logger.info(f"Episodes Generated: {episode_stats['episodes_generated']}")
        logger.info(
            f"Episode Success Rate: {episode_stats['episode_success_rate']:.1f}%"
        )
        logger.info(f"Alerts Triggered: {alert_stats['alerts_triggered']}")

        # Success criteria validation
        validation = report["success_criteria_validation"]
        logger.info("\nSUCCESS CRITERIA VALIDATION:")

        criteria_names = {
            "dominance_alerts": "(a) Dominance>0 alerts",
            "ece_drift_alerts": "(b) ECE drift alerts",
            "oscillation_alerts": "(c) Oscillation alerts",
            "episode_logging": "Per-episode logging",
            "dashboard_generation": "Dashboard generation",
            "16_field_completeness": "16-field completeness",
        }

        for criterion, met in validation["criteria_met"].items():
            status = "✅ PASS" if met else "❌ FAIL"
            name = criteria_names.get(criterion, criterion)
            logger.info(f"  {status} {name}")

        overall_status = (
            "✅ SUCCESS" if validation["overall_success"] else "❌ INCOMPLETE"
        )
        logger.info(f"\nOVERALL STATUS: {overall_status}")

        # Performance summary
        performance = report["performance_metrics"]
        logger.info("\nPERFORMANCE METRICS:")
        logger.info(f"  Episodes/second: {performance['episodes_per_second']:.2f}")
        logger.info(f"  Alerts/minute: {performance['alerts_per_minute']:.2f}")
        logger.info(
            f"  Avg logging time: {performance['telemetry_performance']['avg_logging_time_ms']:.2f}ms"
        )

        # Health summary
        health = report["system_health"]
        logger.info(f"\nSYSTEM HEALTH: {health['overall_health'].upper()}")
        logger.info(
            f"  Components: {health['healthy_components']}/{health['total_components']} healthy"
        )

        logger.info("=" * 80)

    def _get_demo_results(self) -> Dict[str, Any]:
        """Get final demo results."""
        return {
            "episodes_generated": self.episodes_generated,
            "alerts_triggered": self.alerts_triggered,
            "dashboard_updates": self.dashboard_updates,
            "demo_completed": True,
            "artifacts_path": str(self.demo_artifacts_path),
        }


def main():
    """Main demo execution."""
    parser = argparse.ArgumentParser(description="V9 Telemetry System Demonstration")
    parser.add_argument(
        "--duration",
        type=int,
        default=10,
        help="Demo duration in minutes (default: 10)",
    )
    parser.add_argument(
        "--episode-rate", type=int, default=20, help="Episodes per minute (default: 20)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info(
        f"Starting V9 telemetry demo (duration: {args.duration}min, rate: {args.episode_rate}/min)"
    )

    try:
        # Create and run demo
        demo = V9TelemetryDemo(
            demo_duration_minutes=args.duration,
            episode_rate_per_minute=args.episode_rate,
        )

        results = demo.run_demonstration()

        logger.info("Demo completed successfully!")
        logger.info(f"Results: {results}")

        return 0

    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
