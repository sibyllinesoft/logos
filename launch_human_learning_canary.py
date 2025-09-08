#!/usr/bin/env python3
"""
Human-Learning Scheduler A/B Canary Launcher
============================================

Launches the Stage-1 A/B canary deployment of the human-learning scheduler
with comprehensive monitoring, quality gates, and statistical validation.

This implements the TODO.md specification:
- Arm A: Current sampler (control)
- Arm B: Human-learning scheduler (treatment)  
- 5% canary, 12h window, θ frozen
- Promotion gates: LCB(ΔU) ≥ 0, struggle-mass decrease, SLO compliance

Usage:
    python launch_human_learning_canary.py --config configs/human_learning_ab_canary.yaml
"""

import os
import sys
import json
import time
import yaml
import logging
import asyncio
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict, deque

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from curriculum.learning_scheduler import HumanLearningScheduler, DesirabilityConfig, Domain
from scripts.episode_emitter import RealEpisodeGenerator

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('artifacts/human_learning_canary.log')
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class ABTestStatistics:
    """Statistical tracking for A/B test arms"""
    episodes_total: int = 0
    episodes_success: int = 0
    struggle_mass_sum: float = 0.0
    latency_samples: List[float] = field(default_factory=list)
    ece_samples: List[float] = field(default_factory=list)
    dominance_violations: int = 0
    
    # Human-learning specific metrics
    recall_probabilities: List[float] = field(default_factory=list)
    desirable_difficulty_scores: List[float] = field(default_factory=list)
    interleaving_violations: int = 0
    
    @property
    def success_rate(self) -> float:
        return self.episodes_success / max(self.episodes_total, 1)
    
    @property
    def mean_struggle_mass(self) -> float:
        return self.struggle_mass_sum / max(self.episodes_total, 1)
    
    @property
    def p95_latency_ms(self) -> float:
        return np.percentile(self.latency_samples, 95) if self.latency_samples else 0.0
    
    @property
    def mean_ece(self) -> float:
        return np.mean(self.ece_samples) if self.ece_samples else 0.0
    
    def update_from_episode(self, episode: Dict[str, Any]):
        """Update statistics from episode record"""
        self.episodes_total += 1
        
        if episode.get('metrics', {}).get('success', False):
            self.episodes_success += 1
            
        self.struggle_mass_sum += episode.get('metrics', {}).get('struggle_mass', 0.0)
        self.latency_samples.append(episode.get('metrics', {}).get('latency_ms', 0.0))
        self.ece_samples.append(episode.get('metrics', {}).get('ECE', 0.0))
        self.dominance_violations += episode.get('metrics', {}).get('dominance', 0)
        
        # Human-learning metrics (only for arm B)
        if 'recall_probability' in episode.get('metrics', {}):
            self.recall_probabilities.append(episode['metrics']['recall_probability'])
        if 'desirable_difficulty_score' in episode.get('metrics', {}):
            self.desirable_difficulty_scores.append(episode['metrics']['desirable_difficulty_score'])


class HumanLearningABCanary:
    """
    A/B test controller for human-learning scheduler vs current sampler
    
    Manages:
    - Traffic splitting between arms  
    - Quality gate monitoring
    - Statistical significance testing
    - Promotion decision making
    """
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Initialize components
        self.start_time = time.time()
        self.episode_generator = RealEpisodeGenerator()
        
        # Initialize human-learning scheduler (Arm B)
        scheduler_config = DesirabilityConfig(
            target_recall=self.config['arms']['arm_b']['scheduler_config']['target_recall'],
            recall_bandwidth=self.config['arms']['arm_b']['scheduler_config']['recall_bandwidth'],
            review_budget=self.config['arms']['arm_b']['scheduler_config']['review_budget']
        )
        self.human_learning_scheduler = HumanLearningScheduler(scheduler_config)
        
        # Statistics tracking
        self.arm_a_stats = ABTestStatistics()
        self.arm_b_stats = ABTestStatistics()
        
        # Quality gate tracking
        self.quality_gate_violations = []
        self.promotion_gates_status = {}
        
        logger.info(f"🚀 Human-Learning A/B Canary initialized")
        logger.info(f"📊 Configuration: {config_path}")
        logger.info(f"⏰ Duration: {self.config['experiment']['duration_hours']}h")
        logger.info(f"🎯 Canary: {self.config['experiment']['canary_percentage']*100:.1f}%")
    
    def assign_to_arm(self, episode_num: int) -> str:
        """Assign episode to Arm A or Arm B based on canary percentage"""
        canary_rate = self.config['experiment']['canary_percentage']
        
        # Simple hash-based assignment for reproducibility
        assignment_hash = hash(f"episode_{episode_num}") % 100
        
        if assignment_hash < canary_rate * 100:
            return "arm_b"  # Human-learning scheduler
        else:
            return "arm_a"  # Current sampler
    
    def generate_episode_with_arm(self, episode_num: int, arm: str) -> Dict[str, Any]:
        """Generate episode using specified arm's methodology"""
        
        if arm == "arm_a":
            # Arm A: Current sampler (control)
            episode = self.episode_generator.generate_real_episode(episode_num, "towers_of_hanoi")
            episode['arm'] = 'arm_a'
            episode['scheduler'] = 'default'
            
        elif arm == "arm_b":
            # Arm B: Human-learning scheduler (treatment)
            episode = self.generate_human_learning_episode(episode_num)
            episode['arm'] = 'arm_b' 
            episode['scheduler'] = 'human_learning'
        
        else:
            raise ValueError(f"Unknown arm: {arm}")
            
        return episode
    
    def generate_human_learning_episode(self, episode_num: int) -> Dict[str, Any]:
        """Generate episode using human-learning scheduler"""
        
        # Register some skills if this is early in the experiment
        if episode_num <= 10:
            domains = [Domain.ARC, Domain.PS_HARD, Domain.PROOFS, Domain.TALK]
            for i, domain in enumerate(domains):
                skill_id = f"{domain.value}_skill_{i}"
                difficulty = 0.3 + 0.1 * i  # Varying difficulty
                self.human_learning_scheduler.register_skill(skill_id, domain, difficulty)
        
        # Select skills using human-learning scheduler
        selected_skills = self.human_learning_scheduler.select_skills(K=3)
        
        # Generate episode using first selected skill
        primary_skill = selected_skills[0] if selected_skills else None
        domain_name = primary_skill.domain.value if primary_skill else "towers_of_hanoi"
        
        # Generate base episode
        episode = self.episode_generator.generate_real_episode(episode_num, domain_name)
        
        # Enhance with human-learning scheduler data
        if primary_skill:
            # Get recall probability prediction
            current_time = time.time()
            recall_prob = self.human_learning_scheduler.recall_model.predict_recall(primary_skill, current_time)
            
            # Calculate desirable difficulty score
            target_recall = self.human_learning_scheduler.config.target_recall
            bandwidth = self.human_learning_scheduler.config.recall_bandwidth
            dd_score = np.exp(-((recall_prob - target_recall) ** 2) / (2 * bandwidth ** 2))
            
            # Update episode with human-learning metrics
            episode['skill_id'] = primary_skill.skill_id
            episode['lag_s'] = primary_skill.lag_s
            episode['domain'] = primary_skill.domain.value
            episode['difficulty'] = primary_skill.D_s
            
            episode['metrics']['recall_probability'] = recall_prob
            episode['metrics']['desirable_difficulty_score'] = dd_score
            episode['metrics']['selected_skills_count'] = len(selected_skills)
            
            # Update skill state based on episode outcome
            success = episode.get('metrics', {}).get('success', False)
            self.human_learning_scheduler.update_skill_outcome(primary_skill.skill_id, success)
            
        return episode
    
    def check_quality_gates(self) -> Dict[str, bool]:
        """Check mandatory quality gates for both arms"""
        gates_status = {}
        
        # Evidence floors
        min_episodes = self.config['quality_gates']['mandatory']['evidence_floors']['min_episodes_per_major_slice']
        gates_status['arm_a_evidence_floor'] = bool(self.arm_a_stats.episodes_total >= min_episodes)
        gates_status['arm_b_evidence_floor'] = bool(self.arm_b_stats.episodes_total >= min_episodes)
        
        # Safety constraints
        gates_status['arm_a_dominance'] = bool(self.arm_a_stats.dominance_violations == 0)
        gates_status['arm_b_dominance'] = bool(self.arm_b_stats.dominance_violations == 0)
        
        ece_threshold = self.config['quality_gates']['mandatory']['ece_threshold']
        gates_status['arm_a_ece'] = bool(self.arm_a_stats.mean_ece <= ece_threshold)
        gates_status['arm_b_ece'] = bool(self.arm_b_stats.mean_ece <= ece_threshold)
        
        latency_threshold = self.config['quality_gates']['mandatory']['p95_latency_ms']
        gates_status['arm_a_latency'] = bool(self.arm_a_stats.p95_latency_ms <= latency_threshold)
        gates_status['arm_b_latency'] = bool(self.arm_b_stats.p95_latency_ms <= latency_threshold)
        
        return gates_status
    
    def check_promotion_gates(self) -> Dict[str, bool]:
        """Check promotion gates for human-learning scheduler"""
        promotion_status = {}
        
        # Statistical significance: LCB(ΔU_B - ΔU_A) ≥ 0
        if self.arm_a_stats.episodes_total >= 10 and self.arm_b_stats.episodes_total >= 10:
            delta_success = self.arm_b_stats.success_rate - self.arm_a_stats.success_rate
            
            # Simple confidence interval calculation (bootstrap would be better)
            pooled_var = (self.arm_a_stats.success_rate * (1 - self.arm_a_stats.success_rate) / self.arm_a_stats.episodes_total +
                         self.arm_b_stats.success_rate * (1 - self.arm_b_stats.success_rate) / self.arm_b_stats.episodes_total)
            lcb_delta = delta_success - 1.96 * np.sqrt(pooled_var)  # 95% LCB
            
            promotion_status['lcb_delta_u_positive'] = bool(lcb_delta >= 0.0)
        else:
            promotion_status['lcb_delta_u_positive'] = False
        
        # Struggle-mass improvement
        delta_struggle = self.arm_a_stats.mean_struggle_mass - self.arm_b_stats.mean_struggle_mass
        promotion_status['struggle_mass_improvement'] = bool(delta_struggle > 0.0)
        
        return promotion_status
    
    def run_canary_episode_loop(self):
        """Main loop: generate episodes, track statistics, monitor gates"""
        
        duration_seconds = self.config['experiment']['duration_hours'] * 3600
        episode_num = 0
        
        logger.info("🎬 Starting A/B canary episode generation loop")
        
        try:
            while time.time() - self.start_time < duration_seconds:
                episode_num += 1
                
                # Assign to arm
                arm = self.assign_to_arm(episode_num)
                
                # Generate episode
                start_time = time.time()
                episode = self.generate_episode_with_arm(episode_num, arm)
                generation_time = time.time() - start_time
                
                # Update statistics
                if arm == "arm_a":
                    self.arm_a_stats.update_from_episode(episode)
                elif arm == "arm_b":
                    self.arm_b_stats.update_from_episode(episode)
                
                # Log episode
                success = episode.get('metrics', {}).get('success', False)
                latency = episode.get('metrics', {}).get('latency_ms', 0)
                
                logger.info(f"Episode {episode_num} ({arm}): "
                          f"success={success}, latency={latency:.1f}ms, "
                          f"gen_time={generation_time*1000:.1f}ms")
                
                # Check quality gates every 10 episodes
                if episode_num % 10 == 0:
                    quality_gates = self.check_quality_gates()
                    promotion_gates = self.check_promotion_gates()
                    
                    self.log_canary_status(episode_num, quality_gates, promotion_gates)
                    
                    # Check for early termination conditions
                    if self.should_terminate_early(quality_gates, promotion_gates):
                        break
                
                # Brief pause between episodes
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            logger.info("🛑 Canary interrupted by user")
        
        logger.info("✅ Canary episode loop completed")
        self.generate_final_report()
    
    def log_canary_status(self, episode_num: int, quality_gates: Dict[str, bool], promotion_gates: Dict[str, bool]):
        """Log comprehensive canary status"""
        
        elapsed_hours = (time.time() - self.start_time) / 3600
        
        logger.info(f"\n📊 CANARY STATUS REPORT - Episode {episode_num} ({elapsed_hours:.1f}h elapsed)")
        logger.info("=" * 60)
        
        # Arm A (Control) Statistics
        logger.info(f"🅰️  ARM A (Current Sampler):")
        logger.info(f"   Episodes: {self.arm_a_stats.episodes_total}")
        logger.info(f"   Success Rate: {self.arm_a_stats.success_rate:.3f}")
        logger.info(f"   Mean Struggle Mass: {self.arm_a_stats.mean_struggle_mass:.3f}")
        logger.info(f"   P95 Latency: {self.arm_a_stats.p95_latency_ms:.1f}ms")
        logger.info(f"   Mean ECE: {self.arm_a_stats.mean_ece:.4f}")
        logger.info(f"   Dominance Violations: {self.arm_a_stats.dominance_violations}")
        
        # Arm B (Treatment) Statistics  
        logger.info(f"🅱️  ARM B (Human-Learning Scheduler):")
        logger.info(f"   Episodes: {self.arm_b_stats.episodes_total}")
        logger.info(f"   Success Rate: {self.arm_b_stats.success_rate:.3f}")
        logger.info(f"   Mean Struggle Mass: {self.arm_b_stats.mean_struggle_mass:.3f}")
        logger.info(f"   P95 Latency: {self.arm_b_stats.p95_latency_ms:.1f}ms")
        logger.info(f"   Mean ECE: {self.arm_b_stats.mean_ece:.4f}")
        logger.info(f"   Dominance Violations: {self.arm_b_stats.dominance_violations}")
        
        if self.arm_b_stats.recall_probabilities:
            mean_recall = np.mean(self.arm_b_stats.recall_probabilities)
            mean_dd_score = np.mean(self.arm_b_stats.desirable_difficulty_scores)
            logger.info(f"   Mean Recall Probability: {mean_recall:.3f}")
            logger.info(f"   Mean Desirable Difficulty Score: {mean_dd_score:.3f}")
            logger.info(f"   Interleaving Violations: {self.arm_b_stats.interleaving_violations}")
        
        # Quality Gates Status
        logger.info(f"🚨 QUALITY GATES:")
        for gate, status in quality_gates.items():
            status_symbol = "✅" if status else "❌"
            logger.info(f"   {status_symbol} {gate}")
        
        # Promotion Gates Status
        logger.info(f"🎯 PROMOTION GATES:")
        for gate, status in promotion_gates.items():
            status_symbol = "✅" if status else "❌"
            logger.info(f"   {status_symbol} {gate}")
        
        # Human-Learning Scheduler Status
        if hasattr(self, 'human_learning_scheduler'):
            scheduler_stats = self.human_learning_scheduler.get_scheduler_statistics()
            logger.info(f"🧠 SCHEDULER STATUS:")
            logger.info(f"   Total Skills: {scheduler_stats['total_skills']}")
            
            if scheduler_stats['total_skills'] > 0:
                logger.info(f"   Domain Distribution: {scheduler_stats.get('domain_distribution', {})}")
                recall_stats = scheduler_stats.get('recall_prob_stats', {})
                if recall_stats:
                    logger.info(f"   Mean Recall Prob: {recall_stats['mean']:.3f} (target: {recall_stats['target_band']})")
            else:
                logger.info("   No skills registered yet")
    
    def should_terminate_early(self, quality_gates: Dict[str, bool], promotion_gates: Dict[str, bool]) -> bool:
        """Check if canary should terminate early due to safety or clear results"""
        
        # Safety: terminate if dominance violations detected
        if not quality_gates.get('arm_a_dominance', True) or not quality_gates.get('arm_b_dominance', True):
            logger.warning("🚨 Early termination: dominance violations detected")
            return True
        
        # Safety: terminate if ECE exceeds threshold significantly  
        if (not quality_gates.get('arm_a_ece', True) or not quality_gates.get('arm_b_ece', True)):
            logger.warning("🚨 Early termination: ECE threshold exceeded")
            return True
            
        # Continue if no early termination conditions met
        return False
    
    def generate_final_report(self):
        """Generate comprehensive final report"""
        
        total_duration = time.time() - self.start_time
        final_quality_gates = self.check_quality_gates()
        final_promotion_gates = self.check_promotion_gates()
        
        logger.info("\n" + "=" * 80)
        logger.info("🎉 HUMAN-LEARNING SCHEDULER A/B CANARY FINAL REPORT")
        logger.info("=" * 80)
        
        logger.info(f"⏰ Total Duration: {total_duration/3600:.2f} hours")
        logger.info(f"📊 Total Episodes: {self.arm_a_stats.episodes_total + self.arm_b_stats.episodes_total}")
        logger.info(f"🅰️  Arm A Episodes: {self.arm_a_stats.episodes_total}")
        logger.info(f"🅱️  Arm B Episodes: {self.arm_b_stats.episodes_total}")
        
        # Statistical comparison
        logger.info("\n📈 STATISTICAL COMPARISON:")
        if self.arm_a_stats.episodes_total > 0 and self.arm_b_stats.episodes_total > 0:
            delta_success = self.arm_b_stats.success_rate - self.arm_a_stats.success_rate
            delta_struggle = self.arm_a_stats.mean_struggle_mass - self.arm_b_stats.mean_struggle_mass
            delta_latency = self.arm_b_stats.p95_latency_ms - self.arm_a_stats.p95_latency_ms
            
            logger.info(f"   ΔSuccess Rate (B-A): {delta_success:+.3f}")
            logger.info(f"   ΔStruggle Mass (A-B): {delta_struggle:+.3f}")  
            logger.info(f"   ΔP95 Latency (B-A): {delta_latency:+.1f}ms")
        
        # Final gate status
        logger.info("\n🚨 FINAL QUALITY GATE STATUS:")
        all_quality_passed = all(final_quality_gates.values())
        for gate, status in final_quality_gates.items():
            status_symbol = "✅" if status else "❌"
            logger.info(f"   {status_symbol} {gate}")
        
        logger.info("\n🎯 FINAL PROMOTION GATE STATUS:")
        all_promotion_passed = all(final_promotion_gates.values()) if final_promotion_gates else False
        for gate, status in final_promotion_gates.items():
            status_symbol = "✅" if status else "❌"
            logger.info(f"   {status_symbol} {gate}")
        
        # Final decision
        logger.info("\n🎯 PROMOTION DECISION:")
        if all_quality_passed and all_promotion_passed:
            logger.info("   ✅ RECOMMEND PROMOTION: All gates passed")
            decision = "PROMOTE"
        elif all_quality_passed:
            logger.info("   ⚠️  MIXED RESULTS: Quality gates passed, promotion gates failed")
            decision = "MANUAL_REVIEW"
        else:
            logger.info("   ❌ RECOMMEND ROLLBACK: Quality gate failures")
            decision = "ROLLBACK"
        
        # Save final report
        report = {
            "experiment": self.config["experiment"]["name"],
            "duration_hours": total_duration / 3600,
            "total_episodes": self.arm_a_stats.episodes_total + self.arm_b_stats.episodes_total,
            "arm_a_stats": {
                "episodes": int(self.arm_a_stats.episodes_total),
                "success_rate": float(self.arm_a_stats.success_rate),
                "mean_struggle_mass": float(self.arm_a_stats.mean_struggle_mass),
                "p95_latency_ms": float(self.arm_a_stats.p95_latency_ms),
                "mean_ece": float(self.arm_a_stats.mean_ece),
                "dominance_violations": int(self.arm_a_stats.dominance_violations)
            },
            "arm_b_stats": {
                "episodes": int(self.arm_b_stats.episodes_total),
                "success_rate": float(self.arm_b_stats.success_rate),
                "mean_struggle_mass": float(self.arm_b_stats.mean_struggle_mass),
                "p95_latency_ms": float(self.arm_b_stats.p95_latency_ms),
                "mean_ece": float(self.arm_b_stats.mean_ece),
                "dominance_violations": int(self.arm_b_stats.dominance_violations),
                "mean_recall_probability": float(np.mean(self.arm_b_stats.recall_probabilities) if self.arm_b_stats.recall_probabilities else 0),
                "mean_desirable_difficulty_score": float(np.mean(self.arm_b_stats.desirable_difficulty_scores) if self.arm_b_stats.desirable_difficulty_scores else 0),
                "interleaving_violations": int(self.arm_b_stats.interleaving_violations)
            },
            "quality_gates": final_quality_gates,
            "promotion_gates": final_promotion_gates,
            "decision": decision,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        report_path = f"artifacts/human_learning_canary_report_{int(time.time())}.json"
        os.makedirs("artifacts", exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"💾 Final report saved: {report_path}")
        
        return decision


def main():
    parser = argparse.ArgumentParser(description="Launch Human-Learning Scheduler A/B Canary")
    parser.add_argument('--config', required=True, help='Configuration YAML file')
    parser.add_argument('--episodes', type=int, help='Override episode count (for testing)')
    args = parser.parse_args()
    
    # Ensure artifacts directory exists
    os.makedirs("artifacts", exist_ok=True)
    
    # Initialize and run canary
    canary = HumanLearningABCanary(args.config)
    
    if args.episodes:
        # Override for testing
        original_duration = canary.config['experiment']['duration_hours']
        canary.config['experiment']['duration_hours'] = 0.01  # Very short for testing
        logger.info(f"🧪 Test mode: running {args.episodes} episodes instead of {original_duration}h")
    
    try:
        canary.run_canary_episode_loop()
    except Exception as e:
        logger.error(f"💥 Canary failed with error: {e}")
        raise
    
    logger.info("🏁 Human-Learning Scheduler A/B Canary completed successfully!")


if __name__ == "__main__":
    main()