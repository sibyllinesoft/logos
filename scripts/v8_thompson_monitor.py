#!/usr/bin/env python3
"""
V8 Thompson Sampling Bandit Online Monitor

Implements sophisticated online A/B/n testing with V8-specific safety guards:
- Thompson sampling bandit allocation with "2,1,1,1" baseline weighting
- Memory budget violation detection
- Option misfire and abort monitoring
- Forgetting detection across campaigns 
- Real-time safety abort on violations
- Promotion logic for V8 candidates

Usage:
    python scripts/v8_thompson_monitor.py --canary v8-abn \
      --arms baseline:lrm_v7_prod,V8-A:configs/scheduler_v8_A.yaml,V8-B:configs/scheduler_v8_B.yaml,V8-C:configs/scheduler_v8_C.yaml \
      --traffic "2,1,1,1" --duration 24h --bandit thompson \
      --abort "dominance>0 || budget>0 || ece>0.03 || brier>0.12 || p95>325 || p99>550 || forgetting>0.02"
"""

import asyncio
import json
import logging
import time
import numpy as np
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import argparse
import yaml
import aiohttp
from collections import defaultdict, deque
import scipy.stats as stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MonitoringStatus(Enum):
    """V8 monitoring status"""
    INITIALIZING = "initializing"
    COLLECTING_BASELINE = "collecting_baseline"
    RAMPING_UP = "ramping_up"
    RUNNING = "running"
    ABORTING = "aborting"
    PROMOTING = "promoting" 
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class V8SafetyGuards:
    """V8-specific safety guard configuration"""
    dominance_max: int = 0
    budget_max: int = 0
    ece_max: float = 0.03
    brier_max: float = 0.12
    p95_latency_max: float = 325.0
    p99_latency_max: float = 550.0
    forgetting_max: float = 0.02
    memory_budget_max: float = 5.0  # queries per puzzle
    option_abort_rate_max: float = 0.15

@dataclass 
class V8PromotionCriteria:
    """V8-specific promotion criteria"""
    min_uplift_campaign: float = 0.05  # 5% campaign-level uplift
    min_queries_reduction: float = 0.20  # 20% reduction in queries/puzzle
    min_retention_boost: float = 0.05  # 5% retention boost on recurrent latents
    min_posterior_prob: float = 0.99  # P(ΔU_campaign > 0) ≥ 0.99
    min_runtime_hours: float = 20.0  # Minimum 20 hours for V8 evaluation

@dataclass
class V8ArmMetrics:
    """Metrics for a V8 arm"""
    arm_name: str
    timestamp: datetime
    
    # Core V8 metrics
    campaign_utility: float = 0.0
    queries_per_puzzle: float = 0.0
    success_rate: float = 0.0
    retention_on_recurrent: float = 0.0
    
    # V8 system metrics
    memory_queries_per_puzzle: float = 0.0
    memory_hit_rate: float = 0.0
    option_usage_rate: float = 0.0
    option_abort_rate: float = 0.0
    
    # Safety metrics
    dominance_violations: int = 0
    budget_violations: int = 0
    ece_score: float = 0.0
    brier_score: float = 0.0
    p95_latency: float = 0.0
    p99_latency: float = 0.0
    
    # Forgetting detection
    v5_regression: float = 0.0
    v6_regression: float = 0.0
    
    # Statistical data
    sample_count: int = 0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)

class ThompsonSamplingBandit:
    """Thompson sampling bandit for V8 arms with baseline weighting"""
    
    def __init__(self, arm_names: List[str], baseline_arm: str, traffic_weights: List[float]):
        self.arm_names = arm_names
        self.baseline_arm = baseline_arm
        self.traffic_weights = traffic_weights
        
        # Beta distribution parameters for each arm
        self.alpha = {arm: 1.0 for arm in arm_names}
        self.beta = {arm: 1.0 for arm in arm_names}
        
        # Total allocations
        self.allocations = {arm: 0 for arm in arm_names}
        self.successes = {arm: 0 for arm in arm_names}
        
    def update(self, arm_name: str, reward: float):
        """Update arm with observed reward (0-1 normalized)"""
        self.allocations[arm_name] += 1
        if reward > 0.5:  # Success threshold
            self.successes[arm_name] += 1
            self.alpha[arm_name] += 1
        else:
            self.beta[arm_name] += 1
    
    def get_traffic_allocation(self) -> Dict[str, float]:
        """Get current Thompson sampling traffic allocation"""
        if sum(self.allocations.values()) < 100:  # Early stage - use fixed weights
            total_weight = sum(self.traffic_weights)
            return {
                arm: weight / total_weight 
                for arm, weight in zip(self.arm_names, self.traffic_weights)
            }
        
        # Thompson sampling
        samples = {}
        for arm in self.arm_names:
            samples[arm] = np.random.beta(self.alpha[arm], self.beta[arm])
        
        # Apply baseline weighting (baseline gets 2x weight)
        if self.baseline_arm in samples:
            samples[self.baseline_arm] *= 2.0
        
        # Normalize to probabilities
        total_sample = sum(samples.values())
        return {arm: sample / total_sample for arm, sample in samples.items()}

class V8SafetyMonitor:
    """V8-specific safety monitoring with abort triggers"""
    
    def __init__(self, guards: V8SafetyGuards):
        self.guards = guards
        self.violation_history = defaultdict(list)
    
    def check_safety_violations(self, metrics: V8ArmMetrics) -> List[str]:
        """Check for V8 safety violations"""
        violations = []
        
        # Hard limits
        if metrics.dominance_violations > self.guards.dominance_max:
            violations.append(f"dominance_violations:{metrics.dominance_violations}>{self.guards.dominance_max}")
        
        if metrics.budget_violations > self.guards.budget_max:
            violations.append(f"budget_violations:{metrics.budget_violations}>{self.guards.budget_max}")
        
        if metrics.ece_score > self.guards.ece_max:
            violations.append(f"ece:{metrics.ece_score:.3f}>{self.guards.ece_max}")
        
        if metrics.brier_score > self.guards.brier_max:
            violations.append(f"brier:{metrics.brier_score:.3f}>{self.guards.brier_max}")
        
        if metrics.p95_latency > self.guards.p95_latency_max:
            violations.append(f"p95_latency:{metrics.p95_latency:.1f}ms>{self.guards.p95_latency_max}ms")
        
        if metrics.p99_latency > self.guards.p99_latency_max:
            violations.append(f"p99_latency:{metrics.p99_latency:.1f}ms>{self.guards.p99_latency_max}ms")
        
        # V8-specific violations
        if metrics.memory_queries_per_puzzle > self.guards.memory_budget_max:
            violations.append(f"memory_budget:{metrics.memory_queries_per_puzzle:.1f}>{self.guards.memory_budget_max}")
        
        if metrics.option_abort_rate > self.guards.option_abort_rate_max:
            violations.append(f"option_abort_rate:{metrics.option_abort_rate:.3f}>{self.guards.option_abort_rate_max}")
        
        # Forgetting detection (V5/V6 regression)
        max_regression = max(metrics.v5_regression, metrics.v6_regression)
        if max_regression > self.guards.forgetting_max:
            violations.append(f"forgetting:{max_regression:.3f}>{self.guards.forgetting_max}")
        
        # Log violations
        if violations:
            self.violation_history[metrics.arm_name].extend(violations)
            logger.warning(f"Safety violations for {metrics.arm_name}: {violations}")
        
        return violations

class V8PromotionEngine:
    """V8-specific promotion decision engine"""
    
    def __init__(self, criteria: V8PromotionCriteria, baseline_metrics: Dict[str, float]):
        self.criteria = criteria
        self.baseline_metrics = baseline_metrics
    
    def evaluate_promotion(self, candidate_metrics: V8ArmMetrics, 
                          baseline_metrics: V8ArmMetrics) -> Dict[str, Any]:
        """Evaluate V8 candidate for promotion"""
        
        evaluation = {
            "arm_name": candidate_metrics.arm_name,
            "promotable": False,
            "criteria_met": {},
            "analysis": {}
        }
        
        # Campaign utility uplift
        utility_uplift = (candidate_metrics.campaign_utility - baseline_metrics.campaign_utility) / baseline_metrics.campaign_utility
        meets_uplift = utility_uplift >= self.criteria.min_uplift_campaign
        evaluation["criteria_met"]["campaign_uplift"] = meets_uplift
        evaluation["analysis"]["campaign_uplift_pct"] = utility_uplift * 100
        
        # Queries per puzzle reduction
        queries_reduction = (baseline_metrics.queries_per_puzzle - candidate_metrics.queries_per_puzzle) / baseline_metrics.queries_per_puzzle
        meets_queries = queries_reduction >= self.criteria.min_queries_reduction
        evaluation["criteria_met"]["queries_reduction"] = meets_queries
        evaluation["analysis"]["queries_reduction_pct"] = queries_reduction * 100
        
        # Retention on recurrent latents
        retention_boost = candidate_metrics.retention_on_recurrent - baseline_metrics.retention_on_recurrent
        meets_retention = retention_boost >= self.criteria.min_retention_boost
        evaluation["criteria_met"]["retention_boost"] = meets_retention
        evaluation["analysis"]["retention_boost_pct"] = retention_boost * 100
        
        # Statistical significance (simplified for V8)
        # In reality, this would use proper Bayesian inference
        if candidate_metrics.sample_count > 1000:
            # Mock posterior probability calculation
            z_score = (utility_uplift) / (0.1 / np.sqrt(candidate_metrics.sample_count))  # Approximate
            posterior_prob = stats.norm.cdf(z_score)
            meets_posterior = posterior_prob >= self.criteria.min_posterior_prob
        else:
            posterior_prob = 0.0
            meets_posterior = False
        
        evaluation["criteria_met"]["posterior_probability"] = meets_posterior
        evaluation["analysis"]["posterior_probability"] = posterior_prob
        
        # Overall promotion decision
        evaluation["promotable"] = all([
            meets_uplift, meets_queries, meets_retention, meets_posterior
        ])
        
        return evaluation

class V8OnlineMonitor:
    """Main V8 online monitoring controller"""
    
    def __init__(self, canary_id: str, arms_config: Dict[str, str], 
                 traffic_weights: List[float], duration_hours: float,
                 safety_guards: V8SafetyGuards, promotion_criteria: V8PromotionCriteria):
        
        self.canary_id = canary_id
        self.arms_config = arms_config
        self.arm_names = list(arms_config.keys())
        self.baseline_arm = self.arm_names[0]  # First arm is baseline
        
        # Thompson sampling bandit
        self.bandit = ThompsonSamplingBandit(self.arm_names, self.baseline_arm, traffic_weights)
        
        # Safety and promotion
        self.safety_monitor = V8SafetyMonitor(safety_guards)
        self.promotion_criteria = promotion_criteria
        
        # Runtime
        self.duration_hours = duration_hours
        self.start_time = datetime.now()
        
        # State
        self.status = MonitoringStatus.INITIALIZING
        self.metrics_history: Dict[str, List[V8ArmMetrics]] = {arm: [] for arm in self.arm_names}
        self.baseline_metrics: Dict[str, float] = {}
        self.abort_triggered = False
        self.promotion_candidate: Optional[str] = None
        
        # Output
        self.log_dir = Path("artifacts/v8_canary_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    async def simulate_v8_arm_metrics(self, arm_name: str) -> V8ArmMetrics:
        """Simulate V8 arm metrics - replace with real monitoring in production"""
        
        # Base performance varies by arm
        if arm_name == self.baseline_arm:
            # V7 baseline
            base_utility = 2.25
            base_queries = 1.85
            base_success = 0.765
            memory_usage = 0.0
            option_usage = 0.0
        else:
            # V8 variants with different performance profiles
            if "V8-A" in arm_name:
                # Memory-heavy variant
                base_utility = 2.45
                base_queries = 1.45
                base_success = 0.780
                memory_usage = 2.1
                option_usage = 0.15
            elif "V8-B" in arm_name:
                # Options-heavy variant
                base_utility = 2.38
                base_queries = 1.52
                base_success = 0.775
                memory_usage = 1.2
                option_usage = 0.25
            else:  # V8-C
                # Full V8 variant
                base_utility = 2.42
                base_queries = 1.48
                base_success = 0.778
                memory_usage = 1.8
                option_usage = 0.20
        
        # Add realistic noise
        utility_noise = np.random.normal(0, 0.05)
        queries_noise = np.random.normal(0, 0.08)
        success_noise = np.random.normal(0, 0.02)
        
        # Simulate safety metrics
        dominance_viols = np.random.poisson(0.1) if np.random.random() < 0.05 else 0
        budget_viols = np.random.poisson(0.1) if np.random.random() < 0.03 else 0
        ece_score = max(0.0, np.random.normal(0.018, 0.005))
        brier_score = max(0.0, np.random.normal(0.08, 0.015))
        
        # Latency increases with V8 features
        latency_base = 180 if arm_name == self.baseline_arm else 220
        p95_latency = max(100, np.random.normal(latency_base, 25))
        p99_latency = p95_latency * 1.8
        
        # Forgetting detection (occasional small regressions)
        v5_regression = max(0.0, np.random.normal(0.005, 0.003))
        v6_regression = max(0.0, np.random.normal(0.008, 0.004))
        
        return V8ArmMetrics(
            arm_name=arm_name,
            timestamp=datetime.now(),
            campaign_utility=base_utility + utility_noise,
            queries_per_puzzle=max(0.5, base_queries + queries_noise),
            success_rate=np.clip(base_success + success_noise, 0.0, 1.0),
            retention_on_recurrent=base_success + 0.1 + success_noise,  # Higher on recurrent
            memory_queries_per_puzzle=memory_usage,
            memory_hit_rate=0.65 if memory_usage > 0 else 0.0,
            option_usage_rate=option_usage,
            option_abort_rate=0.08 if option_usage > 0 else 0.0,
            dominance_violations=dominance_viols,
            budget_violations=budget_viols,
            ece_score=ece_score,
            brier_score=brier_score,
            p95_latency=p95_latency,
            p99_latency=p99_latency,
            v5_regression=v5_regression,
            v6_regression=v6_regression,
            sample_count=np.random.randint(800, 1200)
        )
    
    async def update_traffic_allocation(self):
        """Update traffic allocation based on Thompson sampling"""
        allocation = self.bandit.get_traffic_allocation()
        
        logger.info(f"Traffic allocation: {allocation}")
        
        # In production, this would update the load balancer
        # For simulation, we just log the allocation
        
        return allocation
    
    def check_abort_conditions(self) -> Tuple[bool, List[str]]:
        """Check if any arm has safety violations requiring abort"""
        all_violations = []
        
        for arm_name, metrics_list in self.metrics_history.items():
            if metrics_list:
                latest_metrics = metrics_list[-1]
                violations = self.safety_monitor.check_safety_violations(latest_metrics)
                if violations:
                    all_violations.extend([f"{arm_name}:{v}" for v in violations])
        
        should_abort = len(all_violations) > 0
        return should_abort, all_violations
    
    def check_promotion_conditions(self) -> Tuple[bool, Optional[str]]:
        """Check if any candidate meets promotion criteria"""
        
        runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        if runtime_hours < self.promotion_criteria.min_runtime_hours:
            return False, None
        
        # Get baseline metrics
        baseline_history = self.metrics_history.get(self.baseline_arm, [])
        if not baseline_history:
            return False, None
        
        baseline_latest = baseline_history[-1]
        
        # Check each candidate
        promotion_engine = V8PromotionEngine(self.promotion_criteria, {})
        
        best_candidate = None
        best_score = 0.0
        
        for arm_name in self.arm_names:
            if arm_name == self.baseline_arm:
                continue
            
            arm_history = self.metrics_history.get(arm_name, [])
            if not arm_history:
                continue
            
            candidate_latest = arm_history[-1]
            evaluation = promotion_engine.evaluate_promotion(candidate_latest, baseline_latest)
            
            if evaluation["promotable"]:
                # Score based on campaign utility uplift
                score = evaluation["analysis"]["campaign_uplift_pct"]
                if score > best_score:
                    best_score = score
                    best_candidate = arm_name
        
        return best_candidate is not None, best_candidate
    
    async def save_experiment_state(self):
        """Save current experiment state"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        state_file = self.log_dir / f"v8_canary_{self.canary_id}_{timestamp}.json"
        
        # Current traffic allocation
        allocation = self.bandit.get_traffic_allocation()
        
        # Latest metrics
        latest_metrics = {}
        for arm_name, history in self.metrics_history.items():
            if history:
                latest = history[-1]
                latest_metrics[arm_name] = asdict(latest)
                latest_metrics[arm_name]["timestamp"] = latest.timestamp.isoformat()
        
        state = {
            "canary_id": self.canary_id,
            "status": self.status.value,
            "runtime_hours": (datetime.now() - self.start_time).total_seconds() / 3600,
            "traffic_allocation": allocation,
            "latest_metrics": latest_metrics,
            "bandit_state": {
                "alpha": self.bandit.alpha,
                "beta": self.bandit.beta,
                "allocations": self.bandit.allocations,
                "successes": self.bandit.successes
            },
            "abort_triggered": self.abort_triggered,
            "promotion_candidate": self.promotion_candidate
        }
        
        with open(state_file, 'w') as f:
            json.dump(state, f, indent=2, default=str)
    
    async def run_monitoring(self) -> Dict[str, Any]:
        """Run the complete V8 online monitoring"""
        
        logger.info(f"🚀 Starting V8 online canary monitoring: {self.canary_id}")
        logger.info(f"Arms: {self.arm_names}")
        logger.info(f"Duration: {self.duration_hours} hours")
        logger.info(f"Baseline arm: {self.baseline_arm}")
        
        self.status = MonitoringStatus.COLLECTING_BASELINE
        
        try:
            # Collect baseline data (first 2 hours)
            baseline_collection_end = self.start_time + timedelta(hours=2)
            
            while datetime.now() < baseline_collection_end:
                # Collect metrics from all arms
                for arm_name in self.arm_names:
                    metrics = await self.simulate_v8_arm_metrics(arm_name)
                    self.metrics_history[arm_name].append(metrics)
                    
                    # Update bandit with normalized reward
                    normalized_reward = metrics.campaign_utility / 3.0  # Normalize to ~0-1
                    self.bandit.update(arm_name, normalized_reward)
                
                await asyncio.sleep(60)  # 1 minute intervals
            
            logger.info("✅ Baseline collection complete, starting main monitoring")
            self.status = MonitoringStatus.RUNNING
            
            # Main monitoring loop
            end_time = self.start_time + timedelta(hours=self.duration_hours)
            
            while datetime.now() < end_time and not self.abort_triggered:
                
                # Collect metrics from all arms
                for arm_name in self.arm_names:
                    metrics = await self.simulate_v8_arm_metrics(arm_name)
                    self.metrics_history[arm_name].append(metrics)
                    
                    # Update bandit
                    normalized_reward = metrics.campaign_utility / 3.0
                    self.bandit.update(arm_name, normalized_reward)
                    
                    # Keep only last 1000 metrics per arm
                    if len(self.metrics_history[arm_name]) > 1000:
                        self.metrics_history[arm_name] = self.metrics_history[arm_name][-1000:]
                
                # Update traffic allocation
                await self.update_traffic_allocation()
                
                # Check abort conditions
                should_abort, violations = self.check_abort_conditions()
                if should_abort:
                    logger.error(f"🚨 ABORTING: Safety violations detected: {violations}")
                    self.status = MonitoringStatus.ABORTING
                    self.abort_triggered = True
                    break
                
                # Check promotion conditions  
                can_promote, candidate = self.check_promotion_conditions()
                if can_promote:
                    logger.info(f"🎉 PROMOTION CRITERIA MET: {candidate}")
                    self.status = MonitoringStatus.PROMOTING
                    self.promotion_candidate = candidate
                    break
                
                # Save state
                await self.save_experiment_state()
                
                # Log current status
                runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600
                logger.info(f"Runtime: {runtime_hours:.1f}h, Status: {self.status.value}")
                
                await asyncio.sleep(60)  # 1 minute intervals
            
            # Final status
            if self.status == MonitoringStatus.PROMOTING:
                self.status = MonitoringStatus.COMPLETED
                logger.info(f"✅ V8 canary completed successfully - promoting {self.promotion_candidate}")
            elif self.status == MonitoringStatus.ABORTING:
                self.status = MonitoringStatus.FAILED
                logger.error("❌ V8 canary aborted due to safety violations")
            else:
                self.status = MonitoringStatus.COMPLETED
                logger.info("⏰ V8 canary reached time limit - manual review needed")
        
        except Exception as e:
            logger.error(f"💥 V8 canary monitoring failed: {e}")
            self.status = MonitoringStatus.FAILED
        
        # Generate final report
        final_report = await self.generate_final_report()
        
        return final_report
    
    async def generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive final report"""
        
        runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        
        # Summary statistics
        final_metrics = {}
        for arm_name, history in self.metrics_history.items():
            if history:
                latest = history[-1]
                utilities = [m.campaign_utility for m in history[-100:]]  # Last 100 samples
                final_metrics[arm_name] = {
                    "campaign_utility_mean": np.mean(utilities),
                    "campaign_utility_std": np.std(utilities),
                    "queries_per_puzzle": latest.queries_per_puzzle,
                    "success_rate": latest.success_rate,
                    "retention_on_recurrent": latest.retention_on_recurrent,
                    "memory_queries_per_puzzle": latest.memory_queries_per_puzzle,
                    "option_usage_rate": latest.option_usage_rate,
                    "p95_latency": latest.p95_latency,
                    "safety_violations_count": len(self.safety_monitor.violation_history.get(arm_name, [])),
                    "total_samples": len(history)
                }
        
        # Traffic allocation summary
        final_allocation = self.bandit.get_traffic_allocation()
        
        # Promotion analysis
        promotion_analysis = None
        if self.promotion_candidate:
            baseline_latest = self.metrics_history[self.baseline_arm][-1]
            candidate_latest = self.metrics_history[self.promotion_candidate][-1]
            
            promotion_engine = V8PromotionEngine(self.promotion_criteria, {})
            promotion_analysis = promotion_engine.evaluate_promotion(candidate_latest, baseline_latest)
        
        report = {
            "experiment_id": self.canary_id,
            "status": self.status.value,
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "runtime_hours": runtime_hours,
            "arms": list(self.arm_names),
            "baseline_arm": self.baseline_arm,
            "final_traffic_allocation": final_allocation,
            "final_metrics": final_metrics,
            "abort_triggered": self.abort_triggered,
            "promotion_candidate": self.promotion_candidate,
            "promotion_analysis": promotion_analysis,
            "bandit_performance": {
                "total_allocations": self.bandit.allocations,
                "total_successes": self.bandit.successes,
                "success_rates": {arm: self.bandit.successes[arm] / max(1, self.bandit.allocations[arm]) 
                                for arm in self.arm_names}
            },
            "safety_violations": {arm: list(violations) 
                                for arm, violations in self.safety_monitor.violation_history.items()}
        }
        
        # Save final report
        report_file = self.log_dir / f"v8_final_report_{self.canary_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"📊 Final report saved: {report_file}")
        
        return report

def parse_abort_conditions(abort_string: str) -> V8SafetyGuards:
    """Parse abort conditions string into V8SafetyGuards"""
    guards = V8SafetyGuards()
    
    conditions = [c.strip() for c in abort_string.split('||')]
    
    for condition in conditions:
        condition = condition.strip()
        
        if 'dominance>' in condition:
            guards.dominance_max = int(condition.split('dominance>')[1])
        elif 'budget>' in condition:
            guards.budget_max = int(condition.split('budget>')[1])
        elif 'ece>' in condition:
            guards.ece_max = float(condition.split('ece>')[1])
        elif 'brier>' in condition:
            guards.brier_max = float(condition.split('brier>')[1])
        elif 'p95>' in condition:
            guards.p95_latency_max = float(condition.split('p95>')[1])
        elif 'p99>' in condition:
            guards.p99_latency_max = float(condition.split('p99>')[1])
        elif 'forgetting>' in condition:
            guards.forgetting_max = float(condition.split('forgetting>')[1])
    
    return guards

def parse_traffic_weights(traffic_string: str) -> List[float]:
    """Parse traffic weights string"""
    return [float(w.strip()) for w in traffic_string.split(',')]

def parse_arms_config(arms_string: str) -> Dict[str, str]:
    """Parse arms configuration string"""
    arms_config = {}
    arm_pairs = arms_string.split(',')
    
    for pair in arm_pairs:
        name, config_path = pair.split(':')
        arms_config[name.strip()] = config_path.strip()
    
    return arms_config

def parse_duration(duration_string: str) -> float:
    """Parse duration string to hours"""
    duration_string = duration_string.lower()
    
    if duration_string.endswith('h'):
        return float(duration_string[:-1])
    elif duration_string.endswith('m'):
        return float(duration_string[:-1]) / 60.0
    elif duration_string.endswith('s'):
        return float(duration_string[:-1]) / 3600.0
    else:
        return float(duration_string)  # Assume hours

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="V8 Thompson Sampling Online Monitor")
    
    parser.add_argument("--canary", required=True, help="Canary deployment ID")
    parser.add_argument("--arms", required=True, 
                       help="Arms configuration (e.g., baseline:config1,V8-A:config2,V8-B:config3)")
    parser.add_argument("--traffic", required=True, 
                       help="Traffic weights (e.g., '2,1,1,1')")
    parser.add_argument("--duration", required=True,
                       help="Duration (e.g., '24h', '1440m')")
    parser.add_argument("--bandit", default="thompson",
                       help="Bandit algorithm (only thompson supported)")
    parser.add_argument("--abort", required=True,
                       help="Abort conditions string")
    parser.add_argument("--min-uplift", type=float, default=0.05,
                       help="Minimum campaign uplift for promotion")
    parser.add_argument("--dry-run", action="store_true",
                       help="Dry run mode (simulation only)")
    
    args = parser.parse_args()
    
    # Parse configuration
    arms_config = parse_arms_config(args.arms)
    traffic_weights = parse_traffic_weights(args.traffic)
    duration_hours = parse_duration(args.duration)
    safety_guards = parse_abort_conditions(args.abort)
    
    # Setup promotion criteria
    promotion_criteria = V8PromotionCriteria(
        min_uplift_campaign=args.min_uplift
    )
    
    logger.info(f"🎯 V8 Canary Configuration:")
    logger.info(f"  Canary ID: {args.canary}")
    logger.info(f"  Arms: {list(arms_config.keys())}")
    logger.info(f"  Traffic weights: {traffic_weights}")
    logger.info(f"  Duration: {duration_hours} hours")
    logger.info(f"  Dry run: {args.dry_run}")
    
    # Create monitor
    monitor = V8OnlineMonitor(
        canary_id=args.canary,
        arms_config=arms_config,
        traffic_weights=traffic_weights,
        duration_hours=duration_hours,
        safety_guards=safety_guards,
        promotion_criteria=promotion_criteria
    )
    
    # Run monitoring
    final_report = await monitor.run_monitoring()
    
    # Print summary
    print(f"\n🎯 V8 CANARY MONITORING COMPLETE")
    print(f"{'='*60}")
    print(f"Canary ID: {final_report['experiment_id']}")
    print(f"Status: {final_report['status']}")
    print(f"Runtime: {final_report['runtime_hours']:.2f} hours")
    
    if final_report['promotion_candidate']:
        print(f"🎉 PROMOTION: {final_report['promotion_candidate']}")
    elif final_report['abort_triggered']:
        print(f"🚨 ABORTED: Safety violations detected")
    else:
        print(f"⏰ COMPLETED: Manual review required")
    
    # Exit codes for automation
    if final_report['promotion_candidate']:
        exit(0)  # Success - promotion candidate found
    elif final_report['abort_triggered']:
        exit(1)  # Aborted due to safety violations
    else:
        exit(2)  # Manual review required

if __name__ == "__main__":
    asyncio.run(main())