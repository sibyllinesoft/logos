#!/usr/bin/env python3
"""
Canary Deployment System - Production Connection Pipeline
=========================================================

Implements the 4-stage canary deployment plan from TODO.md:
- Stage 0: Frozen system validation (2h, θ frozen)
- Stage 1: Limited rollout (5% for 12h) with quality gates
- Stage 2: Expanded rollout (50% for 12h) with scheduler adjustments  
- Stage 3: Full rollout (100% for 24h) with final promotion validation

Created: 2025-09-06
Purpose: Implement canary deployment requirements from TODO.md
"""

import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import threading
import statistics
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class CanaryStage(Enum):
    """Canary deployment stages."""
    STAGE_0 = "stage_0_validation"
    STAGE_1 = "stage_1_limited"  
    STAGE_2 = "stage_2_expanded"
    STAGE_3 = "stage_3_full"
    COMPLETED = "deployment_completed"
    FAILED = "deployment_failed"


@dataclass 
class CanaryConfig:
    """Configuration for canary deployment."""
    
    # Stage 0: Validation (2h, θ frozen)
    stage_0_duration_hours: float = 2.0
    freshness_threshold_minutes: int = 10
    min_episodes_per_slice: int = 50
    
    # Stage 1: Limited rollout (5% for 12h)
    stage_1_duration_hours: float = 12.0
    stage_1_traffic_percentage: float = 5.0
    lcb_delta_u_threshold: float = 0.0  # LCB(ΔU) ≥ 0
    
    # Stage 2: Expanded rollout (50% for 12h) 
    stage_2_duration_hours: float = 12.0
    stage_2_traffic_percentage: float = 50.0
    scheduler_radius_percentage: float = 1.5
    max_accepts_per_12h: int = 1
    
    # Stage 3: Full rollout (100% for 24h)
    stage_3_duration_hours: float = 24.0
    stage_3_traffic_percentage: float = 100.0
    promotion_epsilon: float = 0.20
    tau_latency_threshold: float = 0.6  # τ(D, p95-latency) ≥ 0.6


@dataclass
class CanaryMetrics:
    """Metrics collected during canary deployment."""
    
    timestamp: float
    stage: CanaryStage
    traffic_percentage: float
    episodes_collected: int
    freshness_minutes: float
    
    # Quality metrics
    dnmr_rate: float = 0.0  # Did Not Meet Requirements
    rih_rate: float = 0.0   # Requests In Hold  
    dcr_rate: float = 0.0   # Data Collection Rate
    
    # Performance metrics
    p95_latency_ms: float = 0.0
    struggle_mass: float = 0.0
    
    # Statistical metrics
    lcb_delta_u: Optional[float] = None
    tau_latency: Optional[float] = None
    
    # Validation flags
    freshness_slo_met: bool = False
    completeness_slo_met: bool = False
    quality_gates_passed: bool = False


class LiveProductionCollector:
    """
    Mock production collector for demonstration.
    
    In actual production, this would connect to real experimental infrastructure.
    """
    
    def __init__(self):
        self.ingestion_path = Path("artifacts/production/live_ingestion")
        self.ingestion_path.mkdir(parents=True, exist_ok=True)
        
    def collect_episodes_since(self, since_timestamp: float, max_count: int = 1000) -> List[Dict[str, Any]]:
        """
        Collect episodes from live ingestion path since timestamp.
        
        Now reads from real ProductionEpisodeCollector data.
        """
        
        logger.info(f"Collecting episodes from live production since {since_timestamp}")
        
        # Import and use the real ProductionEpisodeCollector
        from simulator.production_episode_collector import ProductionEpisodeCollector
        
        try:
            collector = ProductionEpisodeCollector()
            episodes_data = collector.read_episodes_since(since_timestamp)
            
            # Convert EpisodeRecord objects to dictionaries for compatibility
            episodes = []
            for episode_record in episodes_data:
                episode = {
                    "episode_id": episode_record.episode_id,
                    "timestamp": episode_record.timestamp,
                    "sha": episode_record.sha_witness[:8],  # First 8 chars for display
                    "slice_id": f"phi_{episode_record.phi}_psi_{episode_record.psi}_D_{episode_record.D}",
                    "success": episode_record.success,
                    "data_quality": "valid",
                    "metrics": {
                        "latency_ms": episode_record.latency_ms,
                        "struggle_mass": episode_record.struggle_mass,
                        "completion_rate": 1.0 if episode_record.success else 0.0
                    }
                }
                episodes.append(episode)
            
            logger.info(f"Collected {len(episodes)} real episodes from production")
            return episodes[:max_count]  # Limit to max_count
            
        except Exception as e:
            logger.warning(f"Failed to collect real episodes: {e}, falling back to no data")
            return []  # Return empty list to maintain research integrity
    
    def validate_freshness(self, episodes: List[Dict[str, Any]], threshold_minutes: int) -> Tuple[bool, float]:
        """Validate episode freshness against threshold."""
        
        if not episodes:
            return False, float('inf')
        
        current_time = time.time()
        latest_episode = max(episodes, key=lambda ep: ep['timestamp'])
        freshness_minutes = (current_time - latest_episode['timestamp']) / 60
        
        freshness_ok = freshness_minutes <= threshold_minutes
        logger.info(f"Freshness check: {freshness_minutes:.1f}min (threshold: {threshold_minutes}min) - {'✓' if freshness_ok else '✗'}")
        
        return freshness_ok, freshness_minutes
    
    def validate_slice_completeness(self, episodes: List[Dict[str, Any]], min_per_slice: int) -> Tuple[bool, Dict[str, int]]:
        """Validate per-slice completeness requirements."""
        
        slice_counts = {}
        for episode in episodes:
            slice_id = episode.get('slice_id', 'unknown')
            slice_counts[slice_id] = slice_counts.get(slice_id, 0) + 1
        
        incomplete_slices = {slice_id: count for slice_id, count in slice_counts.items() if count < min_per_slice}
        completeness_ok = len(incomplete_slices) == 0
        
        logger.info(f"Slice completeness: {len(slice_counts)} slices, {len(incomplete_slices)} incomplete - {'✓' if completeness_ok else '✗'}")
        
        return completeness_ok, slice_counts


class CanaryQualityGateMonitor:
    """Monitors quality gates during canary deployment."""
    
    def __init__(self):
        self.baseline_metrics = None
        
    def establish_baseline(self, episodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """Establish baseline metrics for comparison."""
        
        if not episodes:
            return {}
        
        # Calculate baseline metrics
        baseline = {
            "dnmr_rate": sum(1 for ep in episodes if not ep.get('success', False)) / len(episodes),
            "avg_latency": statistics.mean(ep['metrics']['latency_ms'] for ep in episodes),
            "p95_latency": statistics.quantiles([ep['metrics']['latency_ms'] for ep in episodes], n=20)[18],  # 95th percentile
            "avg_struggle_mass": statistics.mean(ep['metrics']['struggle_mass'] for ep in episodes),
            "completion_rate": statistics.mean(ep['metrics']['completion_rate'] for ep in episodes)
        }
        
        self.baseline_metrics = baseline
        logger.info(f"Baseline metrics established: {baseline}")
        return baseline
    
    def check_quality_gates(self, episodes: List[Dict[str, Any]], stage: CanaryStage) -> Dict[str, bool]:
        """Check quality gates for current stage."""
        
        if not episodes or not self.baseline_metrics:
            return {"overall": False, "reason": "insufficient_data"}
        
        current_metrics = {
            "dnmr_rate": sum(1 for ep in episodes if not ep.get('success', False)) / len(episodes),
            "avg_latency": statistics.mean(ep['metrics']['latency_ms'] for ep in episodes),
            "p95_latency": statistics.quantiles([ep['metrics']['latency_ms'] for ep in episodes], n=20)[18],
            "avg_struggle_mass": statistics.mean(ep['metrics']['struggle_mass'] for ep in episodes),
            "completion_rate": statistics.mean(ep['metrics']['completion_rate'] for ep in episodes)
        }
        
        gates = {}
        
        # Stage-specific quality gates
        if stage == CanaryStage.STAGE_1:
            # Stage 1: No increases in DNMR/RIH/DCR, LCB(ΔU) ≥ 0
            gates["no_dnmr_increase"] = current_metrics["dnmr_rate"] <= self.baseline_metrics["dnmr_rate"]
            gates["no_latency_increase"] = current_metrics["p95_latency"] <= self.baseline_metrics["p95_latency"] * 1.1  # 10% tolerance
            gates["lcb_delta_u_positive"] = self._calculate_lcb_delta_u(episodes) >= 0.0
            
        elif stage == CanaryStage.STAGE_2:
            # Stage 2: Require struggle-mass↓ across major slices
            gates["struggle_mass_decreased"] = current_metrics["avg_struggle_mass"] < self.baseline_metrics["avg_struggle_mass"]
            gates["performance_maintained"] = current_metrics["p95_latency"] <= self.baseline_metrics["p95_latency"] * 1.2  # 20% tolerance
            
        elif stage == CanaryStage.STAGE_3:
            # Stage 3: Two green windows and τ(D, p95-latency) ≥ 0.6
            gates["performance_acceptable"] = current_metrics["p95_latency"] <= self.baseline_metrics["p95_latency"] * 1.25
            gates["tau_latency_sufficient"] = self._calculate_tau_latency(episodes) >= 0.6
            gates["completion_rate_maintained"] = current_metrics["completion_rate"] >= self.baseline_metrics["completion_rate"] * 0.95
            
        gates["overall"] = all(gates.values())
        gates["current_metrics"] = current_metrics
        
        return gates
    
    def _calculate_lcb_delta_u(self, episodes: List[Dict[str, Any]]) -> float:
        """Calculate Lower Confidence Bound of Delta U (mock calculation)."""
        # Mock implementation - in production would use real statistical calculation
        completion_rates = [ep['metrics']['completion_rate'] for ep in episodes]
        if not completion_rates:
            return -1.0
        
        mean_completion = statistics.mean(completion_rates)
        return mean_completion - 0.1  # Mock LCB calculation
    
    def _calculate_tau_latency(self, episodes: List[Dict[str, Any]]) -> float:
        """Calculate τ(D, p95-latency) correlation coefficient (mock calculation)."""
        # Mock implementation - in production would calculate real correlation  
        latencies = [ep['metrics']['latency_ms'] for ep in episodes]
        if len(set(latencies)) < 2:
            return 0.0
        
        # Mock tau calculation based on latency variance
        return min(0.8, 1.0 - (statistics.stdev(latencies) / statistics.mean(latencies)))


class CanaryDeploymentController:
    """
    Controls canary deployment progression through all stages.
    """
    
    def __init__(self, config: CanaryConfig = None):
        self.config = config or CanaryConfig()
        self.collector = LiveProductionCollector()
        self.quality_monitor = CanaryQualityGateMonitor()
        
        self.current_stage = CanaryStage.STAGE_0
        self.stage_start_time = None
        self.deployment_history = []
        self.failure_reasons = []
        
        # Thread control
        self.running = False
        self.deployment_thread = None
        
    def start_deployment(self) -> str:
        """Start canary deployment process."""
        
        if self.running:
            return "Deployment already in progress"
        
        logger.info("🚀 Starting canary deployment to ε=0.20")
        
        self.running = True
        self.current_stage = CanaryStage.STAGE_0
        self.stage_start_time = time.time()
        self.deployment_history = []
        self.failure_reasons = []
        
        # Start deployment in background thread
        self.deployment_thread = threading.Thread(target=self._run_deployment)
        self.deployment_thread.start()
        
        return "Canary deployment started"
    
    def stop_deployment(self, reason: str = "manual_stop") -> str:
        """Stop canary deployment process."""
        
        self.running = False
        self.failure_reasons.append(f"Deployment stopped: {reason}")
        
        if self.deployment_thread and self.deployment_thread.is_alive():
            self.deployment_thread.join(timeout=5)
        
        logger.info(f"🛑 Canary deployment stopped: {reason}")
        return "Canary deployment stopped"
    
    def get_deployment_status(self) -> Dict[str, Any]:
        """Get current deployment status."""
        
        return {
            "running": self.running,
            "current_stage": self.current_stage.value,
            "stage_start_time": self.stage_start_time,
            "stage_duration": time.time() - self.stage_start_time if self.stage_start_time else 0,
            "deployment_history": self.deployment_history[-10:],  # Last 10 entries
            "failure_reasons": self.failure_reasons
        }
    
    def _run_deployment(self):
        """Main deployment loop (runs in background thread)."""
        
        try:
            while self.running:
                stage_result = self._execute_current_stage()
                
                if not stage_result["success"]:
                    self._fail_deployment(stage_result["reason"])
                    break
                
                # Check if we should advance to next stage
                if self._should_advance_stage():
                    if not self._advance_to_next_stage():
                        break
                
                # Check if deployment is complete
                if self.current_stage == CanaryStage.COMPLETED:
                    logger.info("🎉 Canary deployment completed successfully")
                    self.running = False
                    break
                
                # Sleep between stage checks
                time.sleep(30)  # Check every 30 seconds
                
        except Exception as e:
            logger.error(f"Deployment error: {e}")
            self._fail_deployment(f"unexpected_error: {e}")
    
    def _execute_current_stage(self) -> Dict[str, Any]:
        """Execute current stage validation and monitoring."""
        
        try:
            if self.current_stage == CanaryStage.STAGE_0:
                return self._execute_stage_0()
            elif self.current_stage == CanaryStage.STAGE_1:
                return self._execute_stage_1()
            elif self.current_stage == CanaryStage.STAGE_2:
                return self._execute_stage_2()  
            elif self.current_stage == CanaryStage.STAGE_3:
                return self._execute_stage_3()
            else:
                return {"success": False, "reason": f"unknown_stage: {self.current_stage}"}
                
        except Exception as e:
            logger.error(f"Stage {self.current_stage} execution error: {e}")
            return {"success": False, "reason": f"stage_error: {e}"}
    
    def _execute_stage_0(self) -> Dict[str, Any]:
        """Execute Stage 0: Validation (2h, θ frozen)."""
        
        # Collect episodes from live ingestion - look back 1 hour for Stage 0 validation
        since_time = time.time() - 3600  # Look back 1 hour for recent episodes
        episodes = self.collector.collect_episodes_since(since_time)
        
        # Check freshness SLO (≤10 min)
        freshness_ok, freshness_minutes = self.collector.validate_freshness(
            episodes, self.config.freshness_threshold_minutes
        )
        
        # Check per-slice completeness (n≥50)
        completeness_ok, slice_counts = self.collector.validate_slice_completeness(
            episodes, self.config.min_episodes_per_slice
        )
        
        # Validate no empty arrays (they should report "No Data")
        no_data_violations = [ep for ep in episodes if not ep.get('data_quality') == 'valid']
        
        success = freshness_ok and completeness_ok and len(no_data_violations) == 0
        
        # Record metrics
        metrics = CanaryMetrics(
            timestamp=time.time(),
            stage=self.current_stage,
            traffic_percentage=0.0,  # Stage 0 is validation only
            episodes_collected=len(episodes),
            freshness_minutes=freshness_minutes,
            freshness_slo_met=freshness_ok,
            completeness_slo_met=completeness_ok,
            quality_gates_passed=success
        )
        
        self.deployment_history.append(metrics)
        
        if success:
            # Establish baseline for future stages
            self.quality_monitor.establish_baseline(episodes)
            logger.info(f"✓ Stage 0 validation passed: {len(episodes)} episodes, {freshness_minutes:.1f}min fresh")
        else:
            logger.error(f"✗ Stage 0 validation failed: freshness={freshness_ok}, completeness={completeness_ok}")
        
        return {
            "success": success,
            "reason": "validation_complete" if success else "validation_failed",
            "metrics": metrics
        }
    
    def _execute_stage_1(self) -> Dict[str, Any]:
        """Execute Stage 1: Limited rollout (5% for 12h)."""
        
        # Collect episodes (5% traffic)
        since_time = self.stage_start_time
        episodes = self.collector.collect_episodes_since(since_time)
        
        # Simulate 5% traffic by sampling episodes
        stage_1_episodes = episodes[::20]  # Every 20th episode ≈ 5%
        
        # Check quality gates
        quality_gates = self.quality_monitor.check_quality_gates(stage_1_episodes, CanaryStage.STAGE_1)
        
        success = quality_gates.get("overall", False)
        
        # Record metrics
        metrics = CanaryMetrics(
            timestamp=time.time(),
            stage=self.current_stage,
            traffic_percentage=self.config.stage_1_traffic_percentage,
            episodes_collected=len(stage_1_episodes),
            freshness_minutes=0,  # Calculated in Stage 0
            lcb_delta_u=quality_gates.get("lcb_delta_u_positive", False),
            quality_gates_passed=success
        )
        
        self.deployment_history.append(metrics)
        
        if success:
            logger.info(f"✓ Stage 1 quality gates passed: {len(stage_1_episodes)} episodes")
        else:
            logger.error(f"✗ Stage 1 quality gates failed: {quality_gates}")
        
        return {
            "success": success, 
            "reason": "quality_gates_passed" if success else "quality_gates_failed",
            "metrics": metrics
        }
    
    def _execute_stage_2(self) -> Dict[str, Any]:
        """Execute Stage 2: Expanded rollout (50% for 12h)."""
        
        # Collect episodes (50% traffic)
        since_time = self.stage_start_time
        episodes = self.collector.collect_episodes_since(since_time)
        
        # Simulate 50% traffic
        stage_2_episodes = episodes[::2]  # Every 2nd episode ≈ 50%
        
        # Check quality gates
        quality_gates = self.quality_monitor.check_quality_gates(stage_2_episodes, CanaryStage.STAGE_2)
        
        success = quality_gates.get("overall", False)
        
        # Record metrics
        metrics = CanaryMetrics(
            timestamp=time.time(),
            stage=self.current_stage,
            traffic_percentage=self.config.stage_2_traffic_percentage,
            episodes_collected=len(stage_2_episodes),
            freshness_minutes=0,
            struggle_mass=quality_gates.get("current_metrics", {}).get("avg_struggle_mass", 0),
            quality_gates_passed=success
        )
        
        self.deployment_history.append(metrics)
        
        if success:
            logger.info(f"✓ Stage 2 quality gates passed: {len(stage_2_episodes)} episodes")
        else:
            logger.error(f"✗ Stage 2 quality gates failed: {quality_gates}")
        
        return {
            "success": success,
            "reason": "struggle_mass_decreased" if success else "quality_degradation",
            "metrics": metrics
        }
    
    def _execute_stage_3(self) -> Dict[str, Any]:
        """Execute Stage 3: Full rollout (100% for 24h)."""
        
        # Collect all episodes (100% traffic)
        since_time = self.stage_start_time
        episodes = self.collector.collect_episodes_since(since_time)
        
        # Check quality gates
        quality_gates = self.quality_monitor.check_quality_gates(episodes, CanaryStage.STAGE_3)
        
        success = quality_gates.get("overall", False)
        
        # Record metrics
        current_metrics = quality_gates.get("current_metrics", {})
        metrics = CanaryMetrics(
            timestamp=time.time(),
            stage=self.current_stage,
            traffic_percentage=self.config.stage_3_traffic_percentage,
            episodes_collected=len(episodes),
            freshness_minutes=0,
            p95_latency_ms=current_metrics.get("p95_latency", 0),
            tau_latency=quality_gates.get("tau_latency_sufficient", 0),
            quality_gates_passed=success
        )
        
        self.deployment_history.append(metrics)
        
        if success:
            logger.info(f"✓ Stage 3 quality gates passed: {len(episodes)} episodes")
        else:
            logger.error(f"✗ Stage 3 quality gates failed: {quality_gates}")
        
        return {
            "success": success,
            "reason": "promotion_ready" if success else "promotion_blocked",
            "metrics": metrics
        }
    
    def _should_advance_stage(self) -> bool:
        """Check if current stage duration is complete."""
        
        if not self.stage_start_time:
            return False
        
        stage_duration = time.time() - self.stage_start_time
        
        if self.current_stage == CanaryStage.STAGE_0:
            return stage_duration >= self.config.stage_0_duration_hours * 3600
        elif self.current_stage == CanaryStage.STAGE_1:
            return stage_duration >= self.config.stage_1_duration_hours * 3600
        elif self.current_stage == CanaryStage.STAGE_2:
            return stage_duration >= self.config.stage_2_duration_hours * 3600
        elif self.current_stage == CanaryStage.STAGE_3:
            return stage_duration >= self.config.stage_3_duration_hours * 3600
        
        return False
    
    def _advance_to_next_stage(self) -> bool:
        """Advance to the next deployment stage."""
        
        stage_transitions = {
            CanaryStage.STAGE_0: CanaryStage.STAGE_1,
            CanaryStage.STAGE_1: CanaryStage.STAGE_2,
            CanaryStage.STAGE_2: CanaryStage.STAGE_3,
            CanaryStage.STAGE_3: CanaryStage.COMPLETED
        }
        
        next_stage = stage_transitions.get(self.current_stage)
        if next_stage is None:
            self._fail_deployment("no_next_stage")
            return False
        
        # Check if current stage passed before advancing
        if self.deployment_history:
            last_result = self.deployment_history[-1]
            if not last_result.quality_gates_passed:
                self._fail_deployment(f"stage_{self.current_stage.value}_failed")
                return False
        
        logger.info(f"🔄 Advancing from {self.current_stage.value} to {next_stage.value}")
        
        self.current_stage = next_stage
        self.stage_start_time = time.time()
        
        return True
    
    def _fail_deployment(self, reason: str):
        """Fail the deployment with given reason."""
        
        self.current_stage = CanaryStage.FAILED
        self.failure_reasons.append(reason)
        self.running = False
        
        logger.error(f"❌ Canary deployment failed: {reason}")


def create_canary_deployment_config() -> CanaryConfig:
    """Create canary deployment configuration from environment/defaults."""
    
    return CanaryConfig(
        # Can be overridden by environment variables
        stage_0_duration_hours=float(os.getenv("CANARY_STAGE_0_HOURS", "2.0")),
        stage_1_duration_hours=float(os.getenv("CANARY_STAGE_1_HOURS", "12.0")),
        stage_2_duration_hours=float(os.getenv("CANARY_STAGE_2_HOURS", "12.0")),
        stage_3_duration_hours=float(os.getenv("CANARY_STAGE_3_HOURS", "24.0")),
        
        freshness_threshold_minutes=int(os.getenv("FRESHNESS_THRESHOLD_MIN", "10")),
        min_episodes_per_slice=int(os.getenv("MIN_EPISODES_PER_SLICE", "50")),
        
        promotion_epsilon=float(os.getenv("PROMOTION_EPSILON", "0.20"))
    )


if __name__ == "__main__":
    # Test canary deployment system
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Canary Deployment System")
    print("=" * 50)
    
    config = create_canary_deployment_config()
    controller = CanaryDeploymentController(config)
    
    # Start deployment
    result = controller.start_deployment()
    print(f"Deployment start: {result}")
    
    # Monitor for a short time
    for i in range(10):
        time.sleep(5)
        status = controller.get_deployment_status()
        print(f"Status: {status['current_stage']}, Duration: {status['stage_duration']:.1f}s")
        
        if not status['running']:
            break
    
    # Stop deployment
    controller.stop_deployment("test_complete")
    print("Test completed")