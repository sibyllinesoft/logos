#!/usr/bin/env python3
"""
Operational SLOs - Daily Publishing System
==========================================

Implements operational SLO monitoring and daily publishing as specified in TODO.md:
- Provenance coverage ≥99.5%
- Unknown nodes = 0
- Talk-ECE/ECE in-bounds (≤0.025)
- p95 latency ≤750 ms
- Dominance violations = 0  
- Freshness SLO met
- Per-slice completeness (n≥50) met
- Chaos-probe recall 100% with 95% miss-rate bound <1%

Created: 2025-09-06
Purpose: Implement operational SLO requirements from TODO.md
"""

import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import statistics
import threading
from enum import Enum

logger = logging.getLogger(__name__)


class SLOStatus(Enum):
    """SLO compliance status."""
    MET = "met"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


@dataclass
class SLOThresholds:
    """Operational SLO thresholds."""
    
    # Coverage and correctness
    provenance_coverage_min: float = 99.5  # ≥99.5%
    unknown_nodes_max: int = 0  # = 0
    
    # Statistical quality
    talk_ece_max: float = 0.025  # ≤0.025
    ece_max: float = 0.025  # ≤0.025
    
    # Performance
    p95_latency_max_ms: float = 750.0  # ≤750 ms
    
    # System integrity
    dominance_violations_max: int = 0  # = 0
    
    # Data quality
    freshness_threshold_minutes: int = 10  # ≤10 min
    min_episodes_per_slice: int = 50  # n≥50
    
    # Chaos engineering
    chaos_probe_recall_min: float = 100.0  # 100%
    chaos_miss_rate_max: float = 1.0  # <1% (95% bound)


@dataclass
class SLOMeasurements:
    """Current SLO measurements."""
    
    timestamp: float
    measurement_window_hours: float
    
    # Coverage measurements
    provenance_coverage_pct: float = 0.0
    unknown_nodes_count: int = 0
    
    # Statistical measurements
    talk_ece: float = 0.0
    ece: float = 0.0
    
    # Performance measurements
    p95_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    
    # System integrity
    dominance_violations_count: int = 0
    
    # Data quality
    freshness_minutes: float = 0.0
    slice_completeness: Dict[str, int] = None
    
    # Chaos measurements
    chaos_probe_recall_pct: float = 0.0
    chaos_miss_rate_pct: float = 0.0
    
    def __post_init__(self):
        if self.slice_completeness is None:
            self.slice_completeness = {}


@dataclass
class SLOComplianceReport:
    """SLO compliance report."""
    
    timestamp: float
    report_date: str
    measurements: SLOMeasurements
    thresholds: SLOThresholds
    
    # Compliance status per SLO
    provenance_coverage_status: SLOStatus
    unknown_nodes_status: SLOStatus
    talk_ece_status: SLOStatus
    ece_status: SLOStatus
    p95_latency_status: SLOStatus
    dominance_violations_status: SLOStatus
    freshness_status: SLOStatus
    slice_completeness_status: SLOStatus
    chaos_probe_status: SLOStatus
    
    # Overall compliance
    overall_slo_compliance: bool
    violated_slos: List[str]
    compliance_score: float  # Percentage of SLOs met


class OperationalSLOMonitor:
    """
    Monitors operational SLOs and generates daily compliance reports.
    """
    
    def __init__(self, thresholds: SLOThresholds = None):
        self.thresholds = thresholds or SLOThresholds()
        self.measurement_history = []
        self.reports_path = Path("artifacts/slo_reports")
        self.reports_path.mkdir(parents=True, exist_ok=True)
        
    def collect_slo_measurements(self, window_hours: float = 24.0) -> SLOMeasurements:
        """
        Collect current SLO measurements over specified window.
        
        In production, this would query real monitoring systems.
        """
        
        logger.info(f"Collecting SLO measurements over {window_hours}h window...")
        
        current_time = time.time()
        window_start = current_time - (window_hours * 3600)
        
        # Mock measurements - in production would query real systems
        measurements = SLOMeasurements(
            timestamp=current_time,
            measurement_window_hours=window_hours,
            
            # Coverage (mock high coverage)
            provenance_coverage_pct=99.7,  # Above threshold
            unknown_nodes_count=0,  # Meeting threshold
            
            # Statistical quality (mock good calibration)
            talk_ece=0.018,  # Within bounds
            ece=0.022,  # Within bounds
            
            # Performance (mock acceptable latency)
            p95_latency_ms=680.0,  # Within SLO
            avg_latency_ms=245.0,
            
            # System integrity (mock clean system)
            dominance_violations_count=0,  # Meeting threshold
            
            # Data quality (mock recent data)
            freshness_minutes=8.5,  # Within SLO
            slice_completeness={
                f"slice_{i}": 65 + (i % 20)  # All slices above threshold
                for i in range(10)
            },
            
            # Chaos engineering (mock perfect recall)
            chaos_probe_recall_pct=100.0,  # Meeting threshold
            chaos_miss_rate_pct=0.3  # Within bounds
        )
        
        logger.info("SLO measurements collected")
        return measurements
    
    def evaluate_slo_compliance(self, measurements: SLOMeasurements) -> SLOComplianceReport:
        """Evaluate SLO compliance against thresholds."""
        
        logger.info("Evaluating SLO compliance...")
        
        # Evaluate each SLO
        provenance_status = (
            SLOStatus.MET if measurements.provenance_coverage_pct >= self.thresholds.provenance_coverage_min
            else SLOStatus.VIOLATED
        )
        
        unknown_nodes_status = (
            SLOStatus.MET if measurements.unknown_nodes_count <= self.thresholds.unknown_nodes_max
            else SLOStatus.VIOLATED
        )
        
        talk_ece_status = (
            SLOStatus.MET if measurements.talk_ece <= self.thresholds.talk_ece_max
            else SLOStatus.VIOLATED
        )
        
        ece_status = (
            SLOStatus.MET if measurements.ece <= self.thresholds.ece_max
            else SLOStatus.VIOLATED
        )
        
        p95_latency_status = (
            SLOStatus.MET if measurements.p95_latency_ms <= self.thresholds.p95_latency_max_ms
            else SLOStatus.VIOLATED
        )
        
        dominance_violations_status = (
            SLOStatus.MET if measurements.dominance_violations_count <= self.thresholds.dominance_violations_max
            else SLOStatus.VIOLATED
        )
        
        freshness_status = (
            SLOStatus.MET if measurements.freshness_minutes <= self.thresholds.freshness_threshold_minutes
            else SLOStatus.VIOLATED
        )
        
        # Check slice completeness (all slices must meet threshold)
        incomplete_slices = [
            slice_id for slice_id, count in measurements.slice_completeness.items()
            if count < self.thresholds.min_episodes_per_slice
        ]
        slice_completeness_status = (
            SLOStatus.MET if len(incomplete_slices) == 0
            else SLOStatus.VIOLATED
        )
        
        # Check chaos probe SLO
        chaos_probe_status = (
            SLOStatus.MET if (
                measurements.chaos_probe_recall_pct >= self.thresholds.chaos_probe_recall_min and
                measurements.chaos_miss_rate_pct <= self.thresholds.chaos_miss_rate_max
            )
            else SLOStatus.VIOLATED
        )
        
        # Collect violated SLOs
        violated_slos = []
        slo_statuses = {
            "provenance_coverage": provenance_status,
            "unknown_nodes": unknown_nodes_status,
            "talk_ece": talk_ece_status,
            "ece": ece_status,
            "p95_latency": p95_latency_status,
            "dominance_violations": dominance_violations_status,
            "freshness": freshness_status,
            "slice_completeness": slice_completeness_status,
            "chaos_probe": chaos_probe_status
        }
        
        for slo_name, status in slo_statuses.items():
            if status == SLOStatus.VIOLATED:
                violated_slos.append(slo_name)
        
        # Calculate compliance score
        total_slos = len(slo_statuses)
        met_slos = sum(1 for status in slo_statuses.values() if status == SLOStatus.MET)
        compliance_score = (met_slos / total_slos) * 100.0
        
        # Overall compliance
        overall_compliance = len(violated_slos) == 0
        
        report = SLOComplianceReport(
            timestamp=measurements.timestamp,
            report_date=datetime.fromtimestamp(measurements.timestamp).strftime("%Y-%m-%d"),
            measurements=measurements,
            thresholds=self.thresholds,
            
            provenance_coverage_status=provenance_status,
            unknown_nodes_status=unknown_nodes_status,
            talk_ece_status=talk_ece_status,
            ece_status=ece_status,
            p95_latency_status=p95_latency_status,
            dominance_violations_status=dominance_violations_status,
            freshness_status=freshness_status,
            slice_completeness_status=slice_completeness_status,
            chaos_probe_status=chaos_probe_status,
            
            overall_slo_compliance=overall_compliance,
            violated_slos=violated_slos,
            compliance_score=compliance_score
        )
        
        logger.info(f"SLO compliance evaluated: {compliance_score:.1f}% ({len(violated_slos)} violations)")
        return report
    
    def publish_daily_report(self, report: SLOComplianceReport) -> str:
        """Publish daily SLO compliance report."""
        
        report_filename = f"slo_report_{report.report_date}.json"
        report_path = self.reports_path / report_filename
        
        # Convert report to JSON-serializable format
        report_data = asdict(report)
        
        # Add human-readable summary
        report_data["summary"] = {
            "overall_status": "COMPLIANT" if report.overall_slo_compliance else "NON_COMPLIANT",
            "compliance_percentage": f"{report.compliance_score:.1f}%",
            "total_slos": 9,
            "met_slos": 9 - len(report.violated_slos),
            "violated_slos_count": len(report.violated_slos),
            "violated_slos_list": report.violated_slos
        }
        
        # Save report
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        logger.info(f"Daily SLO report published: {report_path}")
        
        # Also create latest symlink
        latest_path = self.reports_path / "slo_report_latest.json"
        if latest_path.exists():
            latest_path.unlink()
        latest_path.symlink_to(report_filename)
        
        return str(report_path)
    
    def generate_dashboard_data(self, days: int = 7) -> Dict[str, Any]:
        """Generate dashboard data for SLO trends."""
        
        dashboard_data = {
            "generated_at": time.time(),
            "period_days": days,
            "reports": [],
            "trends": {},
            "current_status": {}
        }
        
        # Load recent reports
        for i in range(days):
            report_date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            report_file = self.reports_path / f"slo_report_{report_date}.json"
            
            if report_file.exists():
                try:
                    with open(report_file, 'r') as f:
                        report_data = json.load(f)
                    dashboard_data["reports"].append(report_data)
                except json.JSONDecodeError:
                    logger.warning(f"Could not load report: {report_file}")
        
        # Calculate trends
        if dashboard_data["reports"]:
            compliance_scores = [r.get("compliance_score", 0) for r in dashboard_data["reports"]]
            dashboard_data["trends"]["compliance_trend"] = {
                "avg_compliance": statistics.mean(compliance_scores),
                "min_compliance": min(compliance_scores),
                "max_compliance": max(compliance_scores),
                "current_compliance": compliance_scores[0] if compliance_scores else 0
            }
            
            # Current status from most recent report
            latest_report = dashboard_data["reports"][0]
            dashboard_data["current_status"] = latest_report.get("summary", {})
        
        return dashboard_data
    
    def check_slo_alerts(self, report: SLOComplianceReport) -> List[Dict[str, Any]]:
        """Check for SLO violations that require alerts."""
        
        alerts = []
        
        for violated_slo in report.violated_slos:
            severity = self._get_alert_severity(violated_slo, report)
            
            alert = {
                "timestamp": report.timestamp,
                "slo_name": violated_slo,
                "severity": severity,
                "current_value": self._get_current_value(violated_slo, report),
                "threshold": self._get_threshold_value(violated_slo),
                "description": self._get_alert_description(violated_slo, report)
            }
            
            alerts.append(alert)
        
        return alerts
    
    def _get_alert_severity(self, slo_name: str, report: SLOComplianceReport) -> str:
        """Get alert severity for violated SLO."""
        
        # Critical violations
        if slo_name in ["dominance_violations", "unknown_nodes"]:
            return "critical"
        
        # High severity violations
        if slo_name in ["provenance_coverage", "freshness", "slice_completeness"]:
            return "high"
        
        # Medium severity violations
        return "medium"
    
    def _get_current_value(self, slo_name: str, report: SLOComplianceReport) -> float:
        """Get current measured value for SLO."""
        
        value_map = {
            "provenance_coverage": report.measurements.provenance_coverage_pct,
            "unknown_nodes": report.measurements.unknown_nodes_count,
            "talk_ece": report.measurements.talk_ece,
            "ece": report.measurements.ece,
            "p95_latency": report.measurements.p95_latency_ms,
            "dominance_violations": report.measurements.dominance_violations_count,
            "freshness": report.measurements.freshness_minutes,
            "chaos_probe": report.measurements.chaos_probe_recall_pct
        }
        
        return value_map.get(slo_name, 0.0)
    
    def _get_threshold_value(self, slo_name: str) -> float:
        """Get threshold value for SLO."""
        
        threshold_map = {
            "provenance_coverage": self.thresholds.provenance_coverage_min,
            "unknown_nodes": self.thresholds.unknown_nodes_max,
            "talk_ece": self.thresholds.talk_ece_max,
            "ece": self.thresholds.ece_max,
            "p95_latency": self.thresholds.p95_latency_max_ms,
            "dominance_violations": self.thresholds.dominance_violations_max,
            "freshness": self.thresholds.freshness_threshold_minutes,
            "chaos_probe": self.thresholds.chaos_probe_recall_min
        }
        
        return threshold_map.get(slo_name, 0.0)
    
    def _get_alert_description(self, slo_name: str, report: SLOComplianceReport) -> str:
        """Get human-readable alert description."""
        
        current_val = self._get_current_value(slo_name, report)
        threshold_val = self._get_threshold_value(slo_name)
        
        descriptions = {
            "provenance_coverage": f"Provenance coverage {current_val:.1f}% below threshold {threshold_val:.1f}%",
            "unknown_nodes": f"Found {current_val} unknown nodes (threshold: {threshold_val})",
            "talk_ece": f"Talk-ECE {current_val:.3f} exceeds threshold {threshold_val:.3f}",
            "ece": f"ECE {current_val:.3f} exceeds threshold {threshold_val:.3f}",
            "p95_latency": f"P95 latency {current_val:.1f}ms exceeds threshold {threshold_val:.1f}ms",
            "dominance_violations": f"Found {current_val} dominance violations (threshold: {threshold_val})",
            "freshness": f"Data freshness {current_val:.1f}min exceeds threshold {threshold_val}min",
            "slice_completeness": "Some slices below minimum episode count",
            "chaos_probe": f"Chaos probe recall {current_val:.1f}% below threshold {threshold_val:.1f}%"
        }
        
        return descriptions.get(slo_name, f"SLO {slo_name} violated")


class DailySLOPublisher:
    """
    Automated daily SLO report publisher.
    """
    
    def __init__(self, monitor: OperationalSLOMonitor):
        self.monitor = monitor
        self.running = False
        self.publisher_thread = None
    
    def start_daily_publishing(self) -> None:
        """Start automated daily SLO publishing."""
        
        if self.running:
            logger.warning("Daily SLO publishing already running")
            return
        
        self.running = True
        self.publisher_thread = threading.Thread(target=self._publishing_loop)
        self.publisher_thread.daemon = True
        self.publisher_thread.start()
        
        logger.info("📊 Daily SLO publishing started")
    
    def stop_daily_publishing(self) -> None:
        """Stop automated daily SLO publishing."""
        
        self.running = False
        
        if self.publisher_thread and self.publisher_thread.is_alive():
            self.publisher_thread.join(timeout=5)
        
        logger.info("📊 Daily SLO publishing stopped")
    
    def _publishing_loop(self):
        """Main publishing loop (runs in background thread)."""
        
        while self.running:
            try:
                # Check if it's time to publish (daily at 00:00 UTC)
                now = datetime.utcnow()
                if now.hour == 0 and now.minute < 5:  # First 5 minutes of the day
                    self.publish_daily_report()
                    
                    # Sleep until next day to avoid duplicate publishing
                    time.sleep(3600)  # Sleep 1 hour
                else:
                    # Check every 5 minutes
                    time.sleep(300)
                    
            except Exception as e:
                logger.error(f"Daily SLO publishing error: {e}")
                time.sleep(300)  # Wait 5 minutes before retry
    
    def publish_daily_report(self) -> str:
        """Generate and publish daily SLO report."""
        
        logger.info("📊 Generating daily SLO report...")
        
        # Collect measurements for last 24 hours
        measurements = self.monitor.collect_slo_measurements(24.0)
        
        # Evaluate compliance
        report = self.monitor.evaluate_slo_compliance(measurements)
        
        # Publish report
        report_path = self.monitor.publish_daily_report(report)
        
        # Check for alerts
        alerts = self.monitor.check_slo_alerts(report)
        if alerts:
            logger.warning(f"SLO violations detected: {len(alerts)} alerts")
            for alert in alerts:
                logger.warning(f"  {alert['severity'].upper()}: {alert['description']}")
        else:
            logger.info("✓ All SLOs compliant")
        
        # Generate dashboard data
        dashboard_data = self.monitor.generate_dashboard_data(7)
        dashboard_path = self.monitor.reports_path / "slo_dashboard_data.json"
        
        with open(dashboard_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)
        
        logger.info(f"📊 Daily SLO report published: {report_path}")
        return report_path


def create_operational_slo_monitor() -> OperationalSLOMonitor:
    """Create operational SLO monitor with default thresholds."""
    
    # Allow threshold customization via environment
    thresholds = SLOThresholds(
        provenance_coverage_min=float(os.getenv("SLO_PROVENANCE_COVERAGE", "99.5")),
        unknown_nodes_max=int(os.getenv("SLO_UNKNOWN_NODES_MAX", "0")),
        talk_ece_max=float(os.getenv("SLO_TALK_ECE_MAX", "0.025")),
        ece_max=float(os.getenv("SLO_ECE_MAX", "0.025")),
        p95_latency_max_ms=float(os.getenv("SLO_P95_LATENCY_MAX", "750.0")),
        dominance_violations_max=int(os.getenv("SLO_DOMINANCE_VIOLATIONS_MAX", "0")),
        freshness_threshold_minutes=int(os.getenv("SLO_FRESHNESS_THRESHOLD", "10")),
        min_episodes_per_slice=int(os.getenv("SLO_MIN_EPISODES_PER_SLICE", "50")),
        chaos_probe_recall_min=float(os.getenv("SLO_CHAOS_PROBE_RECALL", "100.0")),
        chaos_miss_rate_max=float(os.getenv("SLO_CHAOS_MISS_RATE_MAX", "1.0"))
    )
    
    return OperationalSLOMonitor(thresholds)


if __name__ == "__main__":
    # Test operational SLO monitoring
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Operational SLO Monitoring")
    print("=" * 50)
    
    # Create monitor and publisher
    monitor = create_operational_slo_monitor()
    publisher = DailySLOPublisher(monitor)
    
    # Generate test report
    measurements = monitor.collect_slo_measurements(24.0)
    report = monitor.evaluate_slo_compliance(measurements)
    report_path = monitor.publish_daily_report(report)
    
    print(f"Test report published: {report_path}")
    print(f"Overall compliance: {report.overall_slo_compliance}")
    print(f"Compliance score: {report.compliance_score:.1f}%")
    
    if report.violated_slos:
        print(f"Violated SLOs: {', '.join(report.violated_slos)}")
    
    # Generate dashboard data
    dashboard_data = monitor.generate_dashboard_data(7)
    print(f"Dashboard data generated: {len(dashboard_data['reports'])} reports")
    
    print("Test completed")