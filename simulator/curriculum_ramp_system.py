"""
Curriculum Ramping System v1 - ε-mixing with laddered difficulty progression

Per TODO.md curriculum algorithm:
```
for rung in [D0..D3]:
  λ_mix := {ARC: 1-ε_rung, PS-Hard: ε_rung}         # ε: 0.1 → 0.4 over rungs
  sample families ∝ exp(-MDL/τ_rung)                 # gentle MDL heating
  gate: dominance=0 ∧ recovery≤2 steps p90 ∧ LCB(ΔU)≥+5%
```

Ramp plan from TODO.md:
- Week 1: ε=0.10
- Week 2: ε=0.20  
- Week 3: ε=0.30
- Advance a rung only when recovery≤2 steps p90 and forced-expand rate ≤ historical p95

Integration with PS-Hard families and trust-region scheduler for safe progression.
"""

import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
from enum import Enum
import numpy as np
from abc import ABC, abstractmethod
import logging

from games.ps_hard_generator import PSHardFamily, PSHardTask, create_ps_hard_curriculum
from simulator.struggle_auditor import StruggleAuditor, StruggleBucket
from simulator.trust_region_scheduler import TrustRegionScheduler, KnobVector


class DifficultyRung(Enum):
    """Difficulty rungs D0..D3 for curriculum progression."""
    D0 = 0  # Easy
    D1 = 1  # Medium
    D2 = 2  # Hard
    D3 = 3  # Very Hard


@dataclass
class CurriculumMix:
    """Dataset mixing configuration for curriculum step."""
    
    arc_proportion: float  # 1 - ε_rung 
    ps_hard_proportion: float  # ε_rung
    difficulty_rung: DifficultyRung
    mdl_temperature: float  # τ_rung for family sampling
    week: int  # Week number in curriculum
    
    def __post_init__(self):
        """Validate mixing proportions sum to 1.0."""
        total = self.arc_proportion + self.ps_hard_proportion
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Proportions must sum to 1.0, got {total}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "arc_proportion": self.arc_proportion,
            "ps_hard_proportion": self.ps_hard_proportion,
            "difficulty_rung": self.difficulty_rung.value,
            "mdl_temperature": self.mdl_temperature,
            "week": self.week
        }


@dataclass
class RungGatingCriteria:
    """Gating criteria for advancing to next difficulty rung."""
    
    dominance_violations: int = 0  # Must be exactly 0
    recovery_p90_threshold: float = 2.0  # steps, ≤2 steps p90
    forced_expand_rate_p95: float = 0.05  # Historical p95 threshold
    lcb_improvement_threshold: float = 0.05  # ≥+5% LCB(ΔU)
    min_episodes_required: int = 100  # Minimum episodes to evaluate
    statistical_confidence: float = 0.95  # Confidence level for advancement
    
    def evaluate(self, performance_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Evaluate whether gating criteria are met.
        
        Args:
            performance_data: Performance metrics for current rung
            
        Returns:
            (can_advance, failed_criteria) tuple
        """
        failed_criteria = []
        
        # Criterion 1: dominance = 0
        dominance_viols = performance_data.get("dominance_violations", 1)
        if dominance_viols > self.dominance_violations:
            failed_criteria.append(f"dominance_violations={dominance_viols} > {self.dominance_violations}")
        
        # Criterion 2: recovery ≤ 2 steps p90
        recovery_p90 = performance_data.get("recovery_time_p90", float('inf'))
        if recovery_p90 > self.recovery_p90_threshold:
            failed_criteria.append(f"recovery_p90={recovery_p90:.2f} > {self.recovery_p90_threshold}")
        
        # Criterion 3: forced-expand rate ≤ historical p95
        expand_rate = performance_data.get("forced_expand_rate", 1.0)
        if expand_rate > self.forced_expand_rate_p95:
            failed_criteria.append(f"forced_expand_rate={expand_rate:.3f} > {self.forced_expand_rate_p95}")
        
        # Criterion 4: LCB(ΔU) ≥ +5%
        lcb_improvement = performance_data.get("lcb_improvement", -1.0)
        if lcb_improvement < self.lcb_improvement_threshold:
            failed_criteria.append(f"lcb_improvement={lcb_improvement:.3f} < {self.lcb_improvement_threshold}")
        
        # Criterion 5: Sufficient sample size
        episode_count = performance_data.get("episode_count", 0)
        if episode_count < self.min_episodes_required:
            failed_criteria.append(f"episode_count={episode_count} < {self.min_episodes_required}")
        
        can_advance = len(failed_criteria) == 0
        return can_advance, failed_criteria


@dataclass
class CurriculumProgress:
    """Tracks curriculum progression state."""
    
    current_rung: DifficultyRung = DifficultyRung.D0
    current_week: int = 1
    current_epsilon: float = 0.1
    rung_start_time: float = field(default_factory=time.time)
    total_episodes: int = 0
    advancement_history: List[Dict[str, Any]] = field(default_factory=list)
    
    # Performance tracking
    rung_performance: Dict[DifficultyRung, Dict[str, Any]] = field(default_factory=dict)
    gating_attempts: Dict[DifficultyRung, int] = field(default_factory=dict)
    
    def advance_rung(self, performance_data: Dict[str, Any], reason: str):
        """Advance to next difficulty rung."""
        old_rung = self.current_rung
        
        # Record advancement
        advancement = {
            "timestamp": time.time(),
            "from_rung": old_rung.value,
            "to_rung": min(old_rung.value + 1, 3),
            "time_on_rung_hours": (time.time() - self.rung_start_time) / 3600.0,
            "performance_data": performance_data.copy(),
            "reason": reason
        }
        self.advancement_history.append(advancement)
        
        # Update state
        if self.current_rung.value < 3:  # Don't advance beyond D3
            self.current_rung = DifficultyRung(self.current_rung.value + 1)
        
        self.rung_start_time = time.time()
        self.current_week += 1
        
        # Update epsilon for new rung (0.1 → 0.4 progression)
        epsilon_progression = [0.1, 0.2, 0.3, 0.4]
        if self.current_rung.value < len(epsilon_progression):
            self.current_epsilon = epsilon_progression[self.current_rung.value]
        
    def get_time_on_current_rung(self) -> float:
        """Get time spent on current rung in hours."""
        return (time.time() - self.rung_start_time) / 3600.0


class FamilySampler:
    """Samples PS-Hard families proportional to exp(-MDL/τ_rung)."""
    
    def __init__(self, seed: int = 1337):
        self.rng = np.random.RandomState(seed)
        
        # Approximate MDL complexities for PS-Hard families
        self.family_mdl = {
            PSHardFamily.STRING_GRID: 3.5,
            PSHardFamily.COUNTER_LOOP: 2.8,
            PSHardFamily.SYMMETRY_BREAKER: 4.2,
            PSHardFamily.ALIASING_SHADOW: 3.8
        }
    
    def sample_families(
        self,
        temperature: float,
        num_samples: int = 100
    ) -> List[PSHardFamily]:
        """
        Sample families ∝ exp(-MDL/τ_rung).
        
        Args:
            temperature: τ_rung for MDL heating (higher = more uniform sampling)
            num_samples: Number of family samples to generate
            
        Returns:
            List of sampled families
        """
        families = list(PSHardFamily)
        mdl_values = [self.family_mdl[family] for family in families]
        
        # Compute sampling weights: exp(-MDL/τ)
        weights = np.exp(-np.array(mdl_values) / temperature)
        weights = weights / np.sum(weights)  # Normalize
        
        # Sample with replacement
        family_indices = self.rng.choice(
            len(families), 
            size=num_samples, 
            p=weights
        )
        
        return [families[i] for i in family_indices]
    
    def get_family_distribution(self, temperature: float) -> Dict[PSHardFamily, float]:
        """Get family sampling probabilities for given temperature."""
        families = list(PSHardFamily)
        mdl_values = [self.family_mdl[family] for family in families]
        
        weights = np.exp(-np.array(mdl_values) / temperature)
        weights = weights / np.sum(weights)
        
        return {families[i]: weights[i] for i in range(len(families))}


class CurriculumDatasetGenerator:
    """Generates mixed datasets according to curriculum specification."""
    
    def __init__(self, ps_hard_curriculum: List[Any], seed: int = 1337):
        self.ps_hard_curriculum = ps_hard_curriculum
        self.family_sampler = FamilySampler(seed)
        self.rng = np.random.RandomState(seed)
    
    def generate_curriculum_batch(
        self,
        mix_config: CurriculumMix,
        batch_size: int = 1000
    ) -> Dict[str, Any]:
        """
        Generate mixed batch according to curriculum configuration.
        
        Args:
            mix_config: Curriculum mixing configuration
            batch_size: Total number of instances in batch
            
        Returns:
            Mixed dataset batch with metadata
        """
        arc_count = int(batch_size * mix_config.arc_proportion)
        ps_hard_count = batch_size - arc_count
        
        # Generate ARC instances (mock)
        arc_instances = self._generate_arc_instances(arc_count, mix_config.difficulty_rung)
        
        # Generate PS-Hard instances with family sampling
        ps_hard_instances = self._generate_ps_hard_instances(
            ps_hard_count, mix_config.mdl_temperature, mix_config.difficulty_rung
        )
        
        batch = {
            "mix_config": mix_config.to_dict(),
            "batch_size": batch_size,
            "arc_instances": arc_instances,
            "ps_hard_instances": ps_hard_instances,
            "family_distribution": self.family_sampler.get_family_distribution(mix_config.mdl_temperature),
            "generation_timestamp": time.time()
        }
        
        return batch
    
    def _generate_arc_instances(
        self, 
        count: int, 
        difficulty_rung: DifficultyRung
    ) -> List[Dict[str, Any]]:
        """Generate ARC instances for curriculum (mock implementation)."""
        instances = []
        
        for i in range(count):
            # Mock ARC instance generation
            instance = {
                "instance_id": f"arc_{difficulty_rung.value}_{i}",
                "difficulty_rung": difficulty_rung.value,
                "problem_type": self.rng.choice(["pattern", "counting", "spatial"]),
                "estimated_difficulty": 0.3 + (difficulty_rung.value * 0.2),
                "grid_size": (3 + difficulty_rung.value, 3 + difficulty_rung.value)
            }
            instances.append(instance)
        
        return instances
    
    def _generate_ps_hard_instances(
        self,
        count: int,
        temperature: float,
        difficulty_rung: DifficultyRung
    ) -> List[Dict[str, Any]]:
        """Generate PS-Hard instances with family sampling."""
        # Sample families according to exp(-MDL/τ) distribution
        sampled_families = self.family_sampler.sample_families(temperature, count)
        
        instances = []
        for i, family in enumerate(sampled_families):
            # Mock PS-Hard instance generation
            instance = {
                "instance_id": f"pshard_{family.value}_{difficulty_rung.value}_{i}",
                "family": family.value,
                "difficulty_rung": difficulty_rung.value,
                "estimated_mdl": self.family_sampler.family_mdl[family],
                "composition_depth": 4 + difficulty_rung.value,
                "decoy_count": 3 + (difficulty_rung.value * 2),
                "temperature_used": temperature
            }
            instances.append(instance)
        
        return instances


class CurriculumRampSystem:
    """
    Main curriculum ramping system with ε-mixing and advancement gating.
    
    Implements the full curriculum algorithm from TODO.md with integration
    to PS-Hard generator, struggle auditor, and trust-region scheduler.
    """
    
    def __init__(
        self,
        output_dir: Path = Path("artifacts/curriculum"),
        struggle_auditor: Optional[StruggleAuditor] = None,
        trust_scheduler: Optional[TrustRegionScheduler] = None,
        gating_criteria: Optional[RungGatingCriteria] = None
    ):
        """
        Initialize curriculum ramping system.
        
        Args:
            output_dir: Directory for curriculum artifacts
            struggle_auditor: Struggle auditor for performance monitoring
            trust_scheduler: Trust-region scheduler for knob optimization
            gating_criteria: Criteria for rung advancement
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.progress = CurriculumProgress()
        self.gating_criteria = gating_criteria or RungGatingCriteria()
        
        # Initialize components
        self.struggle_auditor = struggle_auditor
        self.trust_scheduler = trust_scheduler
        
        # Initialize PS-Hard curriculum and dataset generator
        ps_hard_curriculum = create_ps_hard_curriculum()
        self.dataset_generator = CurriculumDatasetGenerator(ps_hard_curriculum)
        
        self.logger = logging.getLogger(__name__)
        
        # Temperature schedule for family sampling (gentle MDL heating)
        self.temperature_schedule = {
            DifficultyRung.D0: 2.0,  # High temperature = more uniform sampling
            DifficultyRung.D1: 1.5,  # Medium temperature
            DifficultyRung.D2: 1.0,  # Lower temperature = more selective
            DifficultyRung.D3: 0.7   # Low temperature = focus on high-complexity families
        }
    
    def run_curriculum_step(
        self,
        batch_size: int = 1000,
        evaluation_episodes: int = 200
    ) -> Dict[str, Any]:
        """
        Run single curriculum step with current mixing configuration.
        
        Args:
            batch_size: Size of training batch to generate
            evaluation_episodes: Number of episodes for performance evaluation
            
        Returns:
            Curriculum step results with performance and advancement decision
        """
        step_start = time.time()
        
        # Create curriculum mixing configuration
        mix_config = CurriculumMix(
            arc_proportion=1.0 - self.progress.current_epsilon,
            ps_hard_proportion=self.progress.current_epsilon,
            difficulty_rung=self.progress.current_rung,
            mdl_temperature=self.temperature_schedule[self.progress.current_rung],
            week=self.progress.current_week
        )
        
        self.logger.info(f"Running curriculum step: rung={self.progress.current_rung.name}, ε={self.progress.current_epsilon}, week={self.progress.current_week}")
        
        # Generate curriculum batch
        curriculum_batch = self.dataset_generator.generate_curriculum_batch(
            mix_config, batch_size
        )
        
        # Run evaluation on curriculum batch
        performance_data = self._evaluate_curriculum_performance(
            curriculum_batch, evaluation_episodes
        )
        
        # Update progress tracking
        self.progress.rung_performance[self.progress.current_rung] = performance_data
        self.progress.total_episodes += evaluation_episodes
        
        # Check advancement criteria
        advancement_decision = self._evaluate_advancement(performance_data)
        
        step_results = {
            "step_timestamp": time.time(),
            "mix_config": mix_config.to_dict(),
            "batch_metadata": {
                "batch_size": batch_size,
                "arc_count": len(curriculum_batch["arc_instances"]),
                "ps_hard_count": len(curriculum_batch["ps_hard_instances"]),
                "family_distribution": curriculum_batch["family_distribution"]
            },
            "performance_data": performance_data,
            "advancement_decision": advancement_decision,
            "progress_state": {
                "current_rung": self.progress.current_rung.name,
                "current_week": self.progress.current_week,
                "current_epsilon": self.progress.current_epsilon,
                "time_on_rung_hours": self.progress.get_time_on_current_rung(),
                "total_episodes": self.progress.total_episodes
            },
            "step_duration_s": time.time() - step_start
        }
        
        # Save step results
        self._save_curriculum_step(step_results)
        
        # Apply advancement decision
        if advancement_decision["should_advance"]:
            self.progress.advance_rung(performance_data, advancement_decision["reason"])
            self.logger.info(f"Advanced to rung {self.progress.current_rung.name}: {advancement_decision['reason']}")
        
        return step_results
    
    def _evaluate_curriculum_performance(
        self,
        curriculum_batch: Dict[str, Any],
        evaluation_episodes: int
    ) -> Dict[str, Any]:
        """Evaluate performance on curriculum batch."""
        
        # Mock performance evaluation (in practice would run actual episodes)
        base_performance = 0.65
        
        # Performance scales with difficulty rung
        rung_difficulty_factor = self.progress.current_rung.value * 0.1
        performance_adjustment = -rung_difficulty_factor  # Harder rungs = lower performance initially
        
        # PS-Hard mixing impact (more PS-Hard initially hurts performance)
        ps_hard_penalty = self.progress.current_epsilon * 0.15
        
        # Add noise and compute final performance
        performance = base_performance + performance_adjustment - ps_hard_penalty
        performance += np.random.normal(0, 0.05)  # Add evaluation noise
        performance = np.clip(performance, 0.0, 1.0)
        
        # Generate other metrics
        dominance_violations = max(0, int(np.random.poisson(0.1)))
        recovery_time_p90 = abs(np.random.normal(1.8, 0.5))  # Target ≤2.0
        forced_expand_rate = abs(np.random.normal(0.04, 0.02))  # Target ≤0.05
        lcb_improvement = np.random.normal(0.06, 0.03)  # Target ≥0.05
        
        # Integrate struggle auditor results if available
        struggle_mass = 0.08
        if self.struggle_auditor:
            # Mock struggle auditor integration
            struggle_mass = np.random.normal(0.08, 0.02)
        
        return {
            "utility_score": performance,
            "dominance_violations": dominance_violations,
            "recovery_time_p90": recovery_time_p90,
            "forced_expand_rate": forced_expand_rate,
            "lcb_improvement": lcb_improvement,
            "struggle_mass": struggle_mass,
            "episode_count": evaluation_episodes,
            "evaluation_timestamp": time.time(),
            "curriculum_difficulty": self.progress.current_rung.value,
            "ps_hard_proportion": self.progress.current_epsilon
        }
    
    def _evaluate_advancement(self, performance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate whether to advance to next difficulty rung."""
        
        # Check if we've reached maximum rung
        if self.progress.current_rung == DifficultyRung.D3:
            return {
                "should_advance": False,
                "reason": "Already at maximum difficulty rung D3",
                "criteria_met": False,
                "failed_criteria": []
            }
        
        # Evaluate gating criteria
        can_advance, failed_criteria = self.gating_criteria.evaluate(performance_data)
        
        # Additional check: minimum time on rung (at least 1 week)
        time_on_rung = self.progress.get_time_on_current_rung()
        min_time_hours = 7 * 24  # 1 week
        
        if time_on_rung < min_time_hours:
            can_advance = False
            failed_criteria.append(f"time_on_rung={time_on_rung:.1f}h < {min_time_hours}h")
        
        # Integration with struggle auditor: no significant struggle mass increase
        if self.struggle_auditor and can_advance:
            # Check if struggle mass has increased significantly
            current_struggle = performance_data.get("struggle_mass", 0.0)
            struggle_threshold = 0.12  # Allow slight increase
            
            if current_struggle > struggle_threshold:
                can_advance = False
                failed_criteria.append(f"struggle_mass={current_struggle:.3f} > {struggle_threshold}")
        
        advancement_decision = {
            "should_advance": can_advance,
            "reason": "All advancement criteria met" if can_advance else f"Failed criteria: {'; '.join(failed_criteria)}",
            "criteria_met": can_advance,
            "failed_criteria": failed_criteria,
            "time_on_rung_hours": time_on_rung,
            "next_rung": DifficultyRung(self.progress.current_rung.value + 1).name if can_advance else None
        }
        
        # Record gating attempt
        current_attempts = self.progress.gating_attempts.get(self.progress.current_rung, 0)
        self.progress.gating_attempts[self.progress.current_rung] = current_attempts + 1
        
        return advancement_decision
    
    def _save_curriculum_step(self, step_results: Dict[str, Any]):
        """Save curriculum step results."""
        timestamp = int(time.time())
        step_path = self.output_dir / f"curriculum_step_{timestamp}.json"
        
        # Enhanced results with full state
        enhanced_results = {
            **step_results,
            "system_state": {
                "progress": {
                    "current_rung": self.progress.current_rung.name,
                    "current_week": self.progress.current_week,
                    "current_epsilon": self.progress.current_epsilon,
                    "total_episodes": self.progress.total_episodes,
                    "advancement_history": self.progress.advancement_history
                },
                "gating_attempts": {rung.name: attempts for rung, attempts in self.progress.gating_attempts.items()},
                "temperature_schedule": {rung.name: temp for rung, temp in self.temperature_schedule.items()}
            }
        }
        
        with open(step_path, 'w') as f:
            json.dump(enhanced_results, f, indent=2, default=str)
    
    def get_curriculum_summary(self) -> Dict[str, Any]:
        """Get comprehensive curriculum progress summary."""
        return {
            "current_state": {
                "rung": self.progress.current_rung.name,
                "week": self.progress.current_week,
                "epsilon": self.progress.current_epsilon,
                "time_on_current_rung_hours": self.progress.get_time_on_current_rung()
            },
            "progression_history": [
                {
                    "rung": f"D{adv['from_rung']} → D{adv['to_rung']}",
                    "timestamp": adv["timestamp"],
                    "time_on_rung_hours": adv["time_on_rung_hours"],
                    "reason": adv["reason"]
                }
                for adv in self.progress.advancement_history
            ],
            "performance_by_rung": {
                rung.name: perf for rung, perf in self.progress.rung_performance.items()
            },
            "gating_attempts": {
                rung.name: attempts for rung, attempts in self.progress.gating_attempts.items()
            },
            "total_episodes": self.progress.total_episodes,
            "curriculum_duration_hours": (time.time() - self.progress.rung_start_time + 
                                        sum(adv["time_on_rung_hours"] for adv in self.progress.advancement_history)) / 3600.0
        }
    
    def emergency_curriculum_reset(self, target_rung: DifficultyRung, reason: str) -> Dict[str, Any]:
        """Emergency reset to specified difficulty rung."""
        
        reset_data = {
            "timestamp": time.time(),
            "reason": reason,
            "from_rung": self.progress.current_rung.name,
            "to_rung": target_rung.name,
            "previous_progress": self.get_curriculum_summary()
        }
        
        # Reset progress
        self.progress.current_rung = target_rung
        self.progress.current_week = target_rung.value + 1
        self.progress.current_epsilon = [0.1, 0.2, 0.3, 0.4][target_rung.value]
        self.progress.rung_start_time = time.time()
        
        # Save reset log
        reset_path = self.output_dir / f"emergency_reset_{int(time.time())}.json"
        with open(reset_path, 'w') as f:
            json.dump(reset_data, f, indent=2, default=str)
        
        self.logger.warning(f"Emergency curriculum reset: {reason}")
        
        return {
            "status": "reset_complete",
            "new_rung": target_rung.name,
            "new_epsilon": self.progress.current_epsilon,
            "reset_log": str(reset_path)
        }


def run_weekly_curriculum_progression(
    curriculum_system: Optional[CurriculumRampSystem] = None,
    weeks_to_run: int = 4
) -> Dict[str, Any]:
    """
    Run weekly curriculum progression per TODO.md plan.
    
    Args:
        curriculum_system: Curriculum system (creates default if None)
        weeks_to_run: Number of weeks to simulate
        
    Returns:
        Weekly progression summary
    """
    if curriculum_system is None:
        curriculum_system = CurriculumRampSystem()
    
    weekly_results = []
    
    for week in range(weeks_to_run):
        week_start = time.time()
        
        # Run multiple curriculum steps per week
        steps_per_week = 7  # Daily curriculum steps
        week_performance = []
        
        for day in range(steps_per_week):
            try:
                step_result = curriculum_system.run_curriculum_step(
                    batch_size=1000,
                    evaluation_episodes=200
                )
                week_performance.append(step_result)
                
                # Check for advancement
                if step_result["advancement_decision"]["should_advance"]:
                    break  # Advanced to next rung, week complete
                
            except Exception as e:
                curriculum_system.logger.error(f"Curriculum step failed: {e}")
        
        week_summary = {
            "week": week + 1,
            "rung_at_start": week_performance[0]["progress_state"]["current_rung"] if week_performance else "unknown",
            "rung_at_end": week_performance[-1]["progress_state"]["current_rung"] if week_performance else "unknown",
            "epsilon": week_performance[-1]["progress_state"]["current_epsilon"] if week_performance else 0.0,
            "steps_completed": len(week_performance),
            "advanced_during_week": any(step["advancement_decision"]["should_advance"] for step in week_performance),
            "avg_performance": np.mean([step["performance_data"]["utility_score"] for step in week_performance]) if week_performance else 0.0,
            "week_duration_hours": (time.time() - week_start) / 3600.0
        }
        
        weekly_results.append(week_summary)
        
        # Log weekly progress
        curriculum_system.logger.info(f"Week {week + 1} complete: {week_summary}")
    
    return {
        "total_weeks": weeks_to_run,
        "weekly_results": weekly_results,
        "final_curriculum_state": curriculum_system.get_curriculum_summary(),
        "total_advancements": sum(1 for week in weekly_results if week["advanced_during_week"])
    }


if __name__ == "__main__":
    # Test curriculum ramping system
    print("Curriculum Ramping System v1 Test")
    
    # Create curriculum system
    curriculum_system = CurriculumRampSystem(
        output_dir=Path("test_curriculum_output")
    )
    
    print(f"Initial state: {curriculum_system.progress.current_rung.name}, ε={curriculum_system.progress.current_epsilon}")
    
    # Run test progression
    try:
        progression_result = run_weekly_curriculum_progression(
            curriculum_system, weeks_to_run=2
        )
        
        print(f"Progression completed: {progression_result['total_advancements']} advancements")
        print(f"Final rung: {progression_result['final_curriculum_state']['current_state']['rung']}")
        
        # Show curriculum summary
        summary = curriculum_system.get_curriculum_summary()
        print(f"Total episodes: {summary['total_episodes']}")
        print(f"Curriculum duration: {summary['curriculum_duration_hours']:.1f} hours")
        
    except Exception as e:
        print(f"Curriculum progression failed: {e}")
    
    print("Curriculum Ramping System v1 initialized!")