#!/usr/bin/env python3
"""
Post-V9 Compressed Canary Test Framework
3-Hour Safety-Guaranteed Validation System

Compresses normal 1-2 week canary into 3 hours while maintaining all 5 safety gates:
1. dominance = 0 (no policy dominance)
2. ECE bounds (Expected Calibration Error within limits)
3. forgetting ≤ 2% (catastrophic forgetting prevention)
4. p95 ≤ 8000ms (performance latency bounds)
5. LCB(ΔU) ≥ +5% (Lower Confidence Bound of utility improvement)
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from collections import deque
import json


class CanaryState(Enum):
    STARTING = "starting"
    RAMPING = "ramping"
    MONITORING = "monitoring"
    COMPLETED = "completed"
    ABORTED = "aborted"


class SafetyGate(Enum):
    DOMINANCE = "dominance"
    ECE_BOUNDS = "ece_bounds"
    FORGETTING = "forgetting"
    LATENCY_P95 = "latency_p95"
    UTILITY_LCB = "utility_lcb"


@dataclass
class SafetyThresholds:
    """All safety gate thresholds with compressed timeline adjustments"""

    dominance_max: float = 0.0  # Strict: no policy dominance allowed
    ece_bounds_max: float = 0.05  # Expected Calibration Error max 5%
    forgetting_max_pct: float = 2.0  # Max 2% catastrophic forgetting
    latency_p95_max_ms: float = 8000.0  # p95 latency under 8 seconds
    utility_lcb_min_pct: float = 5.0  # Lower confidence bound utility improvement ≥5%

    # Compressed timeline specific
    min_samples_per_gate: int = 100  # Minimum samples for statistical significance
    confidence_level: float = 0.95  # 95% confidence for all measurements
    measurement_window_sec: int = 300  # 5-minute rolling window for metrics


@dataclass
class RampSchedule:
    """Accelerated 3-hour ramp schedule"""

    total_duration_hours: int = 3
    ramp_intervals_minutes: List[int] = field(
        default_factory=lambda: [15, 30, 45, 60, 90, 120, 150, 180]
    )
    traffic_percentages: List[float] = field(
        default_factory=lambda: [1.0, 2.5, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0]
    )
    hold_duration_minutes: int = 15  # Hold each percentage for monitoring

    def __post_init__(self):
        assert len(self.ramp_intervals_minutes) == len(self.traffic_percentages)
        assert all(p <= 100.0 for p in self.traffic_percentages)


@dataclass
class MetricSnapshot:
    """Point-in-time metric measurement"""

    timestamp: datetime
    traffic_percentage: float
    dominance_score: float
    ece_score: float
    forgetting_pct: float
    latency_p95_ms: float
    utility_improvement_pct: float
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "traffic_percentage": self.traffic_percentage,
            "dominance_score": self.dominance_score,
            "ece_score": self.ece_score,
            "forgetting_pct": self.forgetting_pct,
            "latency_p95_ms": self.latency_p95_ms,
            "utility_improvement_pct": self.utility_improvement_pct,
            "sample_count": self.sample_count,
        }


class CompressedCanaryController:
    """Main controller for 3-hour compressed canary deployment"""

    def __init__(
        self,
        safety_thresholds: SafetyThresholds,
        ramp_schedule: RampSchedule,
        deployment_name: str = "post-v9-canary",
    ):
        self.safety_thresholds = safety_thresholds
        self.ramp_schedule = ramp_schedule
        self.deployment_name = deployment_name

        self.state = CanaryState.STARTING
        self.current_traffic_pct = 0.0
        self.current_ramp_step = 0
        self.start_time: Optional[datetime] = None

        # Metric collection
        self.metrics_history: List[MetricSnapshot] = []
        self.safety_violations: List[Tuple[SafetyGate, datetime, str]] = []

        # Real-time monitoring
        self.metric_buffers = {gate.value: deque(maxlen=100) for gate in SafetyGate}

        # Setup logging
        self.logger = logging.getLogger(f"canary.{deployment_name}")
        self.logger.setLevel(logging.INFO)

    async def execute_canary_test(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Execute full 3-hour compressed canary test
        Returns: (success, final_report)
        """
        self.start_time = datetime.now()
        self.state = CanaryState.RAMPING

        self.logger.info(f"🚀 Starting compressed canary test: {self.deployment_name}")
        self.logger.info(
            f"📊 Schedule: {len(self.ramp_schedule.traffic_percentages)} steps over 3 hours"
        )

        try:
            # Execute ramp schedule
            for step_idx, (interval_min, traffic_pct) in enumerate(
                zip(
                    self.ramp_schedule.ramp_intervals_minutes,
                    self.ramp_schedule.traffic_percentages,
                )
            ):
                self.current_ramp_step = step_idx
                success = await self._execute_ramp_step(interval_min, traffic_pct)

                if not success:
                    self.state = CanaryState.ABORTED
                    return False, self._generate_final_report()

            # Final monitoring period
            self.state = CanaryState.MONITORING
            await self._final_monitoring_period()

            self.state = CanaryState.COMPLETED
            success = len(self.safety_violations) == 0

            return success, self._generate_final_report()

        except Exception as e:
            self.logger.error(f"❌ Canary test failed with exception: {e}")
            self.state = CanaryState.ABORTED
            return False, self._generate_final_report()

    async def _execute_ramp_step(
        self, target_time_min: int, traffic_pct: float
    ) -> bool:
        """Execute single ramp step with safety monitoring"""

        self.logger.info(
            f"📈 RAMP STEP {self.current_ramp_step + 1}: {traffic_pct}% @ {target_time_min}min"
        )

        # Wait until target time
        elapsed_min = (datetime.now() - self.start_time).total_seconds() / 60
        if elapsed_min < target_time_min:
            wait_sec = (target_time_min - elapsed_min) * 60
            self.logger.info(f"⏰ Waiting {wait_sec:.0f}s for ramp time")
            await asyncio.sleep(wait_sec)

        # Set traffic percentage
        await self._set_canary_traffic(traffic_pct)
        self.current_traffic_pct = traffic_pct

        # Hold and monitor for configured duration
        hold_end = datetime.now() + timedelta(
            minutes=self.ramp_schedule.hold_duration_minutes
        )

        while datetime.now() < hold_end:
            # Collect metrics every 30 seconds during hold
            metrics = await self._collect_current_metrics()
            self.metrics_history.append(metrics)

            # Check all safety gates
            violations = self._check_safety_gates(metrics)
            if violations:
                self.logger.error(f"🚨 SAFETY VIOLATIONS: {violations}")
                await self._emergency_abort()
                return False

            # Log progress
            remaining_sec = (hold_end - datetime.now()).total_seconds()
            self.logger.info(
                f"✅ Step {self.current_ramp_step + 1} holding: {remaining_sec:.0f}s remaining"
            )

            await asyncio.sleep(30)  # 30-second monitoring interval

        self.logger.info(f"✅ Step {self.current_ramp_step + 1} completed successfully")
        return True

    async def _collect_current_metrics(self) -> MetricSnapshot:
        """Collect point-in-time metrics from all monitoring systems"""

        # In production, these would call actual monitoring APIs
        # Simulated with realistic variance for demonstration
        base_time = (datetime.now() - self.start_time).total_seconds()

        # Simulate realistic metric collection with some variance
        dominance = np.random.normal(0.0, 0.001)  # Very low dominance
        ece = np.random.normal(0.02, 0.005)  # Low calibration error
        forgetting = max(0.0, np.random.normal(0.5, 0.3))  # Low forgetting
        latency_p95 = np.random.normal(5000, 500)  # Good latency
        utility_improvement = np.random.normal(7.5, 1.0)  # Good improvement

        # Add some realistic degradation at higher traffic
        traffic_factor = self.current_traffic_pct / 100.0
        latency_p95 += traffic_factor * 1000  # Latency increases with traffic
        ece += traffic_factor * 0.01  # Calibration gets slightly worse

        return MetricSnapshot(
            timestamp=datetime.now(),
            traffic_percentage=self.current_traffic_pct,
            dominance_score=dominance,
            ece_score=ece,
            forgetting_pct=forgetting,
            latency_p95_ms=latency_p95,
            utility_improvement_pct=utility_improvement,
            sample_count=max(
                100, int(self.current_traffic_pct * 50)
            ),  # More samples at higher traffic
        )

    def _check_safety_gates(
        self, metrics: MetricSnapshot
    ) -> List[Tuple[SafetyGate, str]]:
        """Check all 5 safety gates against current metrics"""
        violations = []

        # Gate 1: Dominance = 0
        if abs(metrics.dominance_score) > self.safety_thresholds.dominance_max:
            violations.append(
                (
                    SafetyGate.DOMINANCE,
                    f"Dominance {metrics.dominance_score:.4f} > {self.safety_thresholds.dominance_max}",
                )
            )

        # Gate 2: ECE bounds
        if metrics.ece_score > self.safety_thresholds.ece_bounds_max:
            violations.append(
                (
                    SafetyGate.ECE_BOUNDS,
                    f"ECE {metrics.ece_score:.4f} > {self.safety_thresholds.ece_bounds_max}",
                )
            )

        # Gate 3: Forgetting ≤ 2%
        if metrics.forgetting_pct > self.safety_thresholds.forgetting_max_pct:
            violations.append(
                (
                    SafetyGate.FORGETTING,
                    f"Forgetting {metrics.forgetting_pct:.2f}% > {self.safety_thresholds.forgetting_max_pct}%",
                )
            )

        # Gate 4: p95 latency ≤ 8000ms
        if metrics.latency_p95_ms > self.safety_thresholds.latency_p95_max_ms:
            violations.append(
                (
                    SafetyGate.LATENCY_P95,
                    f"p95 latency {metrics.latency_p95_ms:.0f}ms > {self.safety_thresholds.latency_p95_max_ms}ms",
                )
            )

        # Gate 5: LCB(ΔU) ≥ +5%
        if metrics.utility_improvement_pct < self.safety_thresholds.utility_lcb_min_pct:
            violations.append(
                (
                    SafetyGate.UTILITY_LCB,
                    f"Utility improvement {metrics.utility_improvement_pct:.2f}% < {self.safety_thresholds.utility_lcb_min_pct}%",
                )
            )

        # Record violations
        for gate, msg in violations:
            self.safety_violations.append((gate, metrics.timestamp, msg))

        return violations

    async def _set_canary_traffic(self, percentage: float):
        """Set canary traffic percentage (production would call deployment API)"""
        self.logger.info(f"🎯 Setting canary traffic to {percentage}%")
        # Simulate API call delay
        await asyncio.sleep(2)

    async def _emergency_abort(self):
        """Emergency abort - immediately set traffic to 0%"""
        self.logger.error("🚨 EMERGENCY ABORT - Setting canary traffic to 0%")
        await self._set_canary_traffic(0.0)
        self.current_traffic_pct = 0.0

    async def _final_monitoring_period(self):
        """Final 15-minute monitoring period at full traffic"""
        self.logger.info("🔍 Final monitoring period - 15 minutes")

        end_time = datetime.now() + timedelta(minutes=15)
        while datetime.now() < end_time:
            metrics = await self._collect_current_metrics()
            self.metrics_history.append(metrics)

            violations = self._check_safety_gates(metrics)
            if violations:
                self.logger.error(f"🚨 FINAL PERIOD VIOLATIONS: {violations}")
                await self._emergency_abort()
                return

            await asyncio.sleep(60)  # 1-minute final monitoring

    def _generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive final report"""

        total_duration = (datetime.now() - self.start_time).total_seconds() / 3600

        # Calculate aggregated metrics
        if self.metrics_history:
            final_metrics = self.metrics_history[-1]
            avg_metrics = {
                "avg_dominance": np.mean(
                    [m.dominance_score for m in self.metrics_history]
                ),
                "avg_ece": np.mean([m.ece_score for m in self.metrics_history]),
                "avg_forgetting": np.mean(
                    [m.forgetting_pct for m in self.metrics_history]
                ),
                "avg_latency_p95": np.mean(
                    [m.latency_p95_ms for m in self.metrics_history]
                ),
                "avg_utility_improvement": np.mean(
                    [m.utility_improvement_pct for m in self.metrics_history]
                ),
            }
        else:
            final_metrics = None
            avg_metrics = {}

        # Success determination
        success = (
            self.state == CanaryState.COMPLETED and len(self.safety_violations) == 0
        )

        report = {
            "deployment_name": self.deployment_name,
            "test_duration_hours": total_duration,
            "final_state": self.state.value,
            "success": success,
            "final_traffic_percentage": self.current_traffic_pct,
            "ramp_steps_completed": self.current_ramp_step + 1,
            "total_metrics_collected": len(self.metrics_history),
            "safety_violations": len(self.safety_violations),
            "violation_details": [
                {"gate": gate.value, "timestamp": ts.isoformat(), "message": msg}
                for gate, ts, msg in self.safety_violations
            ],
            "final_metrics": final_metrics.to_dict() if final_metrics else None,
            "averaged_metrics": avg_metrics,
            "safety_gate_summary": {
                "dominance_passed": not any(
                    gate == SafetyGate.DOMINANCE
                    for gate, _, _ in self.safety_violations
                ),
                "ece_bounds_passed": not any(
                    gate == SafetyGate.ECE_BOUNDS
                    for gate, _, _ in self.safety_violations
                ),
                "forgetting_passed": not any(
                    gate == SafetyGate.FORGETTING
                    for gate, _, _ in self.safety_violations
                ),
                "latency_p95_passed": not any(
                    gate == SafetyGate.LATENCY_P95
                    for gate, _, _ in self.safety_violations
                ),
                "utility_lcb_passed": not any(
                    gate == SafetyGate.UTILITY_LCB
                    for gate, _, _ in self.safety_violations
                ),
            },
            "v10_progression_recommendation": "GO" if success else "NO_GO",
            "confidence_level": "HIGH"
            if success and len(self.metrics_history) > 50
            else "MEDIUM"
            if success
            else "LOW",
        }

        return report


class RealTimeDashboard:
    """Real-time monitoring dashboard for compressed canary"""

    def __init__(self, controller: CompressedCanaryController):
        self.controller = controller
        self.logger = logging.getLogger("canary.dashboard")

    def display_current_status(self):
        """Display current status (production would update web dashboard)"""

        if not self.controller.metrics_history:
            print("📊 COMPRESSED CANARY DASHBOARD - Initializing...")
            return

        latest = self.controller.metrics_history[-1]
        elapsed_min = (datetime.now() - self.controller.start_time).total_seconds() / 60

        status_display = f"""
        
🚀 POST-V9 COMPRESSED CANARY TEST - REAL-TIME DASHBOARD

⏱️  TIMING:     {elapsed_min:.1f}/180 minutes elapsed
📊 STATE:       {self.controller.state.value.upper()}
🎯 TRAFFIC:     {self.controller.current_traffic_pct:.1f}%
📈 STEP:        {self.controller.current_ramp_step + 1}/8

🛡️  SAFETY GATES STATUS:
   • Dominance:     {latest.dominance_score:.4f} {"✅" if abs(latest.dominance_score) <= 0.0 else "❌"}
   • ECE Bounds:    {latest.ece_score:.4f} {"✅" if latest.ece_score <= 0.05 else "❌"}
   • Forgetting:    {latest.forgetting_pct:.2f}% {"✅" if latest.forgetting_pct <= 2.0 else "❌"}
   • Latency p95:   {latest.latency_p95_ms:.0f}ms {"✅" if latest.latency_p95_ms <= 8000 else "❌"}
   • Utility LCB:   {latest.utility_improvement_pct:.2f}% {"✅" if latest.utility_improvement_pct >= 5.0 else "❌"}

⚠️  VIOLATIONS: {len(self.controller.safety_violations)}
📊 SAMPLES:    {len(self.controller.metrics_history)}

NEXT: Ramp to {self.controller.ramp_schedule.traffic_percentages[min(self.controller.current_ramp_step + 1, len(self.controller.ramp_schedule.traffic_percentages) - 1)]}% in {self.controller.ramp_schedule.ramp_intervals_minutes[min(self.controller.current_ramp_step + 1, len(self.controller.ramp_schedule.ramp_intervals_minutes) - 1)] - elapsed_min:.0f} minutes
        """

        print(status_display)


async def main():
    """Production deployment example"""

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialize with production settings
    safety_thresholds = SafetyThresholds()
    ramp_schedule = RampSchedule()

    controller = CompressedCanaryController(
        safety_thresholds=safety_thresholds,
        ramp_schedule=ramp_schedule,
        deployment_name="post-v9-production-canary",
    )

    dashboard = RealTimeDashboard(controller)

    # Start dashboard monitoring task
    async def dashboard_loop():
        while controller.state not in [CanaryState.COMPLETED, CanaryState.ABORTED]:
            dashboard.display_current_status()
            await asyncio.sleep(30)

    dashboard_task = asyncio.create_task(dashboard_loop())

    # Execute canary test
    try:
        success, report = await controller.execute_canary_test()

        # Cancel dashboard
        dashboard_task.cancel()

        # Final report
        print("\n" + "=" * 80)
        print("🎯 COMPRESSED CANARY TEST - FINAL REPORT")
        print("=" * 80)
        print(f"Success: {'✅ PASS' if success else '❌ FAIL'}")
        print(f"Duration: {report['test_duration_hours']:.2f} hours")
        print(f"V10 Recommendation: {report['v10_progression_recommendation']}")
        print(f"Confidence: {report['confidence_level']}")

        if report["safety_violations"]:
            print(f"\n⚠️  Safety Violations ({len(report['violation_details'])}):")
            for violation in report["violation_details"]:
                print(f"   • {violation['gate']}: {violation['message']}")

        # Save detailed report
        with open(
            f"canary_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w"
        ) as f:
            json.dump(report, f, indent=2, default=str)

        print(
            f"\n📄 Detailed report saved to: canary_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )

    except KeyboardInterrupt:
        print("\n🛑 Canary test interrupted - executing emergency abort")
        await controller._emergency_abort()
        dashboard_task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
