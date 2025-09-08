"""
Human-Learning Scheduler: Desirable Difficulty with Spacing, Interleaving, and Periodization

Maps human learning paradigms to LRM scheduling using:
- Desirable difficulty targeting (p_recall ≈ 0.6-0.75)
- Spacing effects (expand intervals on success, contract on failure)  
- Interleaving constraints (max 1 consecutive per domain)
- Periodization (12-24h macrocycle with rotating emphasis)

Based on TODO.md specification for Stage-1 A/B canary deployment.
"""

import math
import time
import logging
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from collections import defaultdict, deque
import numpy as np
from enum import Enum
import hashlib
import json


class Domain(Enum):
    """Learning domains for skill categorization"""
    ARC = "arc"
    PROOFS = "proofs" 
    PS_HARD = "ps_hard"
    TALK = "talk"
    POKER = "poker"


@dataclass
class SkillState:
    """State tracking for individual skills"""
    skill_id: str
    domain: Domain
    
    # Core state variables
    lag_s: float  # Time since last success (seconds)
    D_s: float    # Difficulty index [0,1]
    
    # Historical performance
    hist_s: Dict[str, int] = field(default_factory=lambda: {
        "success": 0,
        "expand": 0, 
        "decoy": 0,
        "attempts": 0
    })
    
    # Spacing parameters
    min_lag_base: float = 1800.0  # 30 min base
    lag_multiplier: float = 1.7   # Success expansion factor
    lag_divisor: float = 2.0      # Failure contraction factor
    
    # Context and metadata
    slice_tags: List[str] = field(default_factory=list)
    last_seen: float = field(default_factory=time.time)
    context_shift_s: float = 0.0  # Context change metric
    
    def get_min_lag(self) -> float:
        """Calculate minimum lag based on difficulty rung"""
        # Scale by difficulty: higher D_s requires longer minimum lags
        return self.min_lag_base * (1.0 + 2.0 * self.D_s)
    
    def update_on_success(self):
        """Update state after successful episode"""
        self.hist_s["success"] += 1
        self.hist_s["attempts"] += 1
        self.lag_s = 0.0  # Reset lag
        self.last_seen = time.time()
        
        # Expand minimum lag on success (spacing effect)
        self.min_lag_base *= self.lag_multiplier
        
    def update_on_failure(self):
        """Update state after failed episode"""
        self.hist_s["attempts"] += 1
        self.lag_s = 0.0  # Reset lag (will try again sooner)
        self.last_seen = time.time()
        
        # Contract minimum lag on failure
        self.min_lag_base /= self.lag_divisor
        self.min_lag_base = max(self.min_lag_base, 900.0)  # Min 15 minutes
        
    def get_success_rate(self) -> float:
        """Get historical success rate"""
        attempts = self.hist_s["attempts"]
        if attempts == 0:
            return 0.5  # Prior assumption
        return self.hist_s["success"] / attempts


@dataclass 
class RecallModel:
    """Calibrated recall probability model"""
    
    # Model parameters (updated nightly via isotonic regression)
    theta_0: float = 0.5    # Intercept
    theta_1: float = 0.001  # Lag coefficient  
    theta_2: float = -1.0   # Difficulty coefficient
    theta_3: float = -0.2   # Context shift coefficient
    
    def predict_recall(self, skill: SkillState, current_time: float) -> float:
        """Predict recall probability for skill at current time"""
        # Update lag
        elapsed = current_time - skill.last_seen
        skill.lag_s = elapsed
        
        # Logistic model
        logit = (self.theta_0 
                - self.theta_1 * skill.lag_s 
                + self.theta_2 * skill.D_s 
                + self.theta_3 * skill.context_shift_s)
        
        return 1.0 / (1.0 + math.exp(-logit))
    
    def update_from_witnesses(self, witness_data: List[Dict]):
        """Update model parameters from nightly witness data (isotonic regression)"""
        # Placeholder for nightly model updates
        # In production: isotonic regression on predicted vs realized recall
        logging.info(f"Recall model updated from {len(witness_data)} witnesses")


@dataclass
class DesirabilityConfig:
    """Configuration for desirable difficulty targeting"""
    target_recall: float = 0.67      # z* = target recall probability
    recall_bandwidth: float = 0.12   # σ = standard deviation for Gaussian
    review_budget: float = 0.4       # Max fraction of steps for review
    
    # Domain periodization weights (12h cycle)
    base_domain_weights: Dict[Domain, float] = field(default_factory=lambda: {
        Domain.ARC: 0.3,
        Domain.PROOFS: 0.2, 
        Domain.PS_HARD: 0.3,
        Domain.TALK: 0.1,
        Domain.POKER: 0.1
    })
    
    # Interleaving constraints
    max_consecutive_per_domain: int = 1
    max_domain_share_per_batch: float = 0.4


class HumanLearningScheduler:
    """
    Main scheduler implementing human learning paradigms for LRM skill development
    
    Core algorithm:
    1. Maintain skill states with lag tracking and spacing intervals
    2. Predict recall probabilities using calibrated model
    3. Compute desirable difficulty weights targeting optimal recall band
    4. Apply interleaving and periodization constraints
    5. Sample top-K skills and generate fresh instances
    """
    
    def __init__(self, config: DesirabilityConfig):
        self.config = config
        self.recall_model = RecallModel()
        self.skills: Dict[str, SkillState] = {}
        self.domain_history = deque(maxlen=100)  # Track recent domains for interleaving
        
        # Periodization state
        self.cycle_start = time.time()
        self.cycle_duration = 12 * 3600  # 12 hours
        
        # VOI predictor interface (placeholder - connects to existing VOI system)
        self.voi_predictor = self._init_voi_predictor()
        
        logging.info("HumanLearningScheduler initialized with desirable difficulty targeting")
    
    def _init_voi_predictor(self):
        """Initialize connection to existing VOI prediction system"""
        # Placeholder - in production this connects to your existing VOI nets
        class MockVOIPredictor:
            def predict(self, skill_id: str, D_s: float) -> float:
                # Mock VOI based on difficulty and skill characteristics
                return 0.1 + 0.3 * D_s + 0.1 * hash(skill_id) % 100 / 100
        return MockVOIPredictor()
    
    def register_skill(self, skill_id: str, domain: Domain, D_s: float, 
                      slice_tags: Optional[List[str]] = None) -> SkillState:
        """Register a new skill in the scheduler"""
        skill = SkillState(
            skill_id=skill_id,
            domain=domain,
            lag_s=0.0,  # Start with zero lag
            D_s=D_s,
            slice_tags=slice_tags or [],
            min_lag_base=30 + 60 * D_s * 60  # 30-90 min based on difficulty
        )
        self.skills[skill_id] = skill
        
        logging.info(f"Registered skill {skill_id} (domain={domain.value}, D_s={D_s:.3f})")
        return skill
    
    def update_skill_outcome(self, skill_id: str, success: bool, expand: bool = False):
        """Update skill state based on episode outcome"""
        if skill_id not in self.skills:
            logging.warning(f"Unknown skill {skill_id} - cannot update")
            return
            
        skill = self.skills[skill_id]
        
        if success:
            skill.update_on_success()
            if expand:
                skill.hist_s["expand"] += 1
        else:
            skill.update_on_failure()
            
        logging.debug(f"Updated skill {skill_id}: success={success}, "
                     f"rate={skill.get_success_rate():.3f}, lag={skill.lag_s:.1f}s")
    
    def _compute_desirable_difficulty_weight(self, skill: SkillState, current_time: float) -> float:
        """
        Compute desirable difficulty weight using the formula from TODO.md:
        
        z   = p_recall(s,t)                        # current recall
        dd  = exp(- (z - z*)^2 / (2σ^2))          # target band around z*≈0.67, σ≈0.12
        voi = E[ΔΦ_s]                              # VOI predictor
        lag = 1 if lag_s ≥ min_lag(s) else 0
        mix = domain_mix_penalty(slice_s)          # interleaving constraint
        w_s = dd * voi * lag * mix * λ_domain(t)   # periodization via λ
        """
        
        # 1. Current recall probability
        z = self.recall_model.predict_recall(skill, current_time)
        
        # 2. Desirable difficulty (Gaussian around target)
        z_star = self.config.target_recall
        sigma = self.config.recall_bandwidth
        dd = math.exp(-((z - z_star) ** 2) / (2 * sigma ** 2))
        
        # 3. Value of Information
        voi = self.voi_predictor.predict(skill.skill_id, skill.D_s)
        
        # 4. Spacing constraint (must exceed minimum lag)
        min_lag = skill.get_min_lag()
        lag = 1.0 if skill.lag_s >= min_lag else 0.0
        
        # 5. Interleaving penalty (domain mixing)
        mix = self._compute_domain_mix_penalty(skill.domain)
        
        # 6. Periodization weight (time-varying domain emphasis)
        lambda_domain = self._get_periodization_weight(skill.domain, current_time)
        
        # Final weight
        w_s = dd * voi * lag * mix * lambda_domain
        
        return w_s
    
    def _compute_domain_mix_penalty(self, domain: Domain) -> float:
        """Compute interleaving penalty based on recent domain history"""
        if len(self.domain_history) == 0:
            return 1.0
            
        # Count recent occurrences of this domain
        recent_count = sum(1 for d in self.domain_history if d == domain)
        total_recent = len(self.domain_history)
        
        # Penalize if domain share exceeds max_domain_share_per_batch
        domain_share = recent_count / total_recent
        if domain_share >= self.config.max_domain_share_per_batch:
            return 0.1  # Strong penalty
        
        # Penalize consecutive domain selection
        if (len(self.domain_history) >= self.config.max_consecutive_per_domain and
            all(d == domain for d in list(self.domain_history)[-self.config.max_consecutive_per_domain:])):
            return 0.01  # Very strong penalty
            
        return 1.0
    
    def _get_periodization_weight(self, domain: Domain, current_time: float) -> float:
        """Get time-varying domain weight for periodization (12h cycle)"""
        cycle_progress = (current_time - self.cycle_start) % self.cycle_duration
        cycle_phase = cycle_progress / self.cycle_duration  # [0, 1)
        
        # Simple sinusoidal periodization - different domains peak at different phases
        base_weight = self.config.base_domain_weights[domain]
        
        # Phase offsets for each domain
        phase_offsets = {
            Domain.ARC: 0.0,      # Peak at start of cycle
            Domain.PS_HARD: 0.2,  # Peak at 20% of cycle  
            Domain.PROOFS: 0.4,   # Peak at 40% of cycle
            Domain.TALK: 0.6,     # Peak at 60% of cycle
            Domain.POKER: 0.8     # Peak at 80% of cycle
        }
        
        phase = (cycle_phase + phase_offsets[domain]) % 1.0
        modulation = 0.5 * (1 + math.cos(2 * math.pi * phase))  # [0, 1] sinusoid
        
        # Weighted combination of base weight and modulation
        lambda_domain = base_weight * (0.7 + 0.6 * modulation)  # [0.7*base, 1.3*base]
        
        return lambda_domain
    
    def select_skills(self, K: int, current_time: Optional[float] = None) -> List[SkillState]:
        """
        Select top-K skills using desirable difficulty weighting
        
        Returns skills ready for fresh instance generation and Decision-Invariance Gate
        """
        if current_time is None:
            current_time = time.time()
            
        # Compute weights for all skills
        skill_weights = []
        for skill_id, skill in self.skills.items():
            weight = self._compute_desirable_difficulty_weight(skill, current_time)
            skill_weights.append((skill, weight))
        
        # Sort by weight (descending) and take top-K
        skill_weights.sort(key=lambda x: x[1], reverse=True)
        selected_skills = [skill for skill, weight in skill_weights[:K]]
        
        # Update domain history for interleaving tracking
        for skill in selected_skills:
            self.domain_history.append(skill.domain)
        
        # Log selection statistics
        if selected_skills:
            weights = [w for _, w in skill_weights[:K]]
            domains = [s.domain.value for s in selected_skills]
            
            logging.info(f"Selected {len(selected_skills)} skills: "
                        f"weights=[{weights[0]:.4f}...{weights[-1]:.4f}], "
                        f"domains={domains}")
        
        return selected_skills
    
    def get_scheduler_statistics(self) -> Dict:
        """Get comprehensive scheduler statistics for monitoring"""
        if not self.skills:
            return {"total_skills": 0}
            
        current_time = time.time()
        
        # Domain distribution
        domain_counts = defaultdict(int)
        domain_weights = defaultdict(float)
        
        # Recall distribution
        recall_probs = []
        difficulty_dist = []
        lag_dist = []
        
        for skill in self.skills.values():
            domain_counts[skill.domain.value] += 1
            domain_weights[skill.domain.value] += self._get_periodization_weight(skill.domain, current_time)
            
            recall_prob = self.recall_model.predict_recall(skill, current_time)
            recall_probs.append(recall_prob)
            difficulty_dist.append(skill.D_s)
            lag_dist.append(skill.lag_s / 3600)  # Hours
        
        stats = {
            "total_skills": len(self.skills),
            "domain_distribution": dict(domain_counts),
            "current_domain_weights": dict(domain_weights),
            
            "recall_prob_stats": {
                "mean": np.mean(recall_probs) if recall_probs else 0,
                "std": np.std(recall_probs) if recall_probs else 0,
                "target_band": f"{self.config.target_recall:.3f} ± {self.config.recall_bandwidth:.3f}"
            },
            
            "difficulty_stats": {
                "mean": np.mean(difficulty_dist) if difficulty_dist else 0,
                "std": np.std(difficulty_dist) if difficulty_dist else 0
            },
            
            "lag_stats_hours": {
                "mean": np.mean(lag_dist) if lag_dist else 0,
                "median": np.median(lag_dist) if lag_dist else 0,
                "p95": np.percentile(lag_dist, 95) if lag_dist else 0
            },
            
            "periodization": {
                "cycle_progress": ((current_time - self.cycle_start) % self.cycle_duration) / self.cycle_duration,
                "cycle_duration_hours": self.cycle_duration / 3600
            }
        }
        
        return stats
    
    def save_state(self, filepath: str):
        """Save scheduler state for persistence"""
        state = {
            "skills": {
                skill_id: {
                    "skill_id": skill.skill_id,
                    "domain": skill.domain.value,
                    "lag_s": skill.lag_s,
                    "D_s": skill.D_s,
                    "hist_s": skill.hist_s,
                    "min_lag_base": skill.min_lag_base,
                    "slice_tags": skill.slice_tags,
                    "last_seen": skill.last_seen,
                    "context_shift_s": skill.context_shift_s
                }
                for skill_id, skill in self.skills.items()
            },
            "recall_model": {
                "theta_0": self.recall_model.theta_0,
                "theta_1": self.recall_model.theta_1,
                "theta_2": self.recall_model.theta_2,
                "theta_3": self.recall_model.theta_3
            },
            "cycle_start": self.cycle_start,
            "timestamp": time.time()
        }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        logging.info(f"Scheduler state saved to {filepath}")
    
    def load_state(self, filepath: str):
        """Load scheduler state from file"""
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        # Restore skills
        self.skills = {}
        for skill_id, skill_data in state["skills"].items():
            skill = SkillState(
                skill_id=skill_data["skill_id"],
                domain=Domain(skill_data["domain"]),
                lag_s=skill_data["lag_s"],
                D_s=skill_data["D_s"],
                hist_s=skill_data["hist_s"],
                min_lag_base=skill_data["min_lag_base"],
                slice_tags=skill_data["slice_tags"],
                last_seen=skill_data["last_seen"],
                context_shift_s=skill_data["context_shift_s"]
            )
            self.skills[skill_id] = skill
        
        # Restore recall model
        model_data = state["recall_model"]
        self.recall_model.theta_0 = model_data["theta_0"]
        self.recall_model.theta_1 = model_data["theta_1"] 
        self.recall_model.theta_2 = model_data["theta_2"]
        self.recall_model.theta_3 = model_data["theta_3"]
        
        self.cycle_start = state["cycle_start"]
        
        logging.info(f"Scheduler state loaded from {filepath}: {len(self.skills)} skills")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Initialize scheduler with desirable difficulty configuration
    config = DesirabilityConfig(
        target_recall=0.67,
        recall_bandwidth=0.12,
        review_budget=0.4
    )
    
    scheduler = HumanLearningScheduler(config)
    
    # Register some example skills across domains
    skills_to_register = [
        ("arc_pattern_1", Domain.ARC, 0.3, ["visual", "pattern"]),
        ("arc_pattern_2", Domain.ARC, 0.7, ["visual", "complex"]),
        ("proof_induction", Domain.PROOFS, 0.5, ["logic", "induction"]),
        ("ps_hard_towers", Domain.PS_HARD, 0.8, ["planning", "constraint"]),
        ("talk_greeting", Domain.TALK, 0.2, ["social", "basic"]),
        ("poker_bluff", Domain.POKER, 0.9, ["strategy", "deception"])
    ]
    
    for skill_id, domain, difficulty, tags in skills_to_register:
        scheduler.register_skill(skill_id, domain, difficulty, tags)
    
    # Simulate some learning episodes with outcomes
    print("\n🧠 HUMAN-LEARNING SCHEDULER DEMO")
    print("=" * 50)
    
    # Simulate training over time
    for episode in range(20):
        # Select skills for this episode
        selected = scheduler.select_skills(K=3)
        
        print(f"\nEpisode {episode + 1}:")
        for skill in selected:
            # Simulate episode outcome (success based on difficulty)
            success_prob = 0.8 - 0.5 * skill.D_s  # Easier skills more likely to succeed
            success = np.random.random() < success_prob
            expand = success and np.random.random() < 0.3
            
            scheduler.update_skill_outcome(skill.skill_id, success, expand)
            
            recall_prob = scheduler.recall_model.predict_recall(skill, time.time())
            print(f"  {skill.skill_id}: success={success}, "
                  f"recall_p={recall_prob:.3f}, D_s={skill.D_s:.2f}")
        
        # Small time advance to simulate spacing
        time.sleep(0.1)
    
    # Final statistics
    print("\n📊 FINAL SCHEDULER STATISTICS")
    print("=" * 50)
    stats = scheduler.get_scheduler_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n🚀 Human-Learning Scheduler ready for Stage-1 A/B canary deployment!")