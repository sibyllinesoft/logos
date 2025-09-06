"""
Trust-Region Scheduler v1 - Cautious knob optimization with strict guardrails

Per TODO.md: "Trust-region scheduler over knobs θ = [beam, puct_c, voi_τ, expand_budget, tt_size]"

Minimal pseudocode from TODO.md:
```
repeat nightly:
  θ' = θ + δ,  ||δ|| ≤ r                                # small step
  run AB/BA blocks with CUPED + perm CI on curated + OOD + PS-Hard
  if (LCB(ΔU)_θ' ≥ 0) ∧ dominance=0 ∧ p95_latency OK ∧ ECE in-bounds:
      θ ← θ'; r ← min(r·1.2, r_max)                     # widen if safe
  else:
      r ← r/2                                           # shrink trust region
```

Guardrails with struggle auditor integration:
- Accept θ' only if LCB(ΔU) ≥ 0, struggle mass↓, dominance=0, latency/ECE within bounds
- AB/BA with CUPED + block-preserving permutation CIs
- Max one accepted θ-update per night, revert on violations
"""

import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
from enum import Enum
import numpy as np
from scipy import stats
import logging


class KnobType(Enum):
    """Types of knobs available for optimization."""
    BEAM = "beam"                    # Beam search width
    PUCT_C = "puct_c"               # PUCT exploration constant
    VOI_TAU = "voi_tau"             # VOI temperature parameter
    EXPAND_BUDGET = "expand_budget"  # Forced expansion budget
    TT_SIZE = "tt_size"             # Transposition table size


@dataclass
class KnobVector:
    """Vector of optimization knobs θ with bounds and metadata."""
    
    beam: float = 8.0
    puct_c: float = 1.414
    voi_tau: float = 0.1
    expand_budget: float = 100.0
    tt_size: float = 1000000.0
    
    # Metadata
    timestamp: float = field(default_factory=time.time)
    generation: int = 0
    parent_hash: Optional[str] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for optimization."""
        return {
            "beam": self.beam,
            "puct_c": self.puct_c, 
            "voi_tau": self.voi_tau,
            "expand_budget": self.expand_budget,
            "tt_size": self.tt_size
        }
    
    def from_dict(self, knob_dict: Dict[str, float]) -> "KnobVector":
        """Create KnobVector from dictionary."""
        return KnobVector(
            beam=knob_dict.get("beam", self.beam),
            puct_c=knob_dict.get("puct_c", self.puct_c),
            voi_tau=knob_dict.get("voi_tau", self.voi_tau),
            expand_budget=knob_dict.get("expand_budget", self.expand_budget),
            tt_size=knob_dict.get("tt_size", self.tt_size),
            timestamp=time.time(),
            generation=self.generation + 1,
            parent_hash=self.compute_hash()
        )
    
    def compute_hash(self) -> str:
        """Compute SHA256 hash of knob values for tracking."""
        knob_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(knob_str.encode()).hexdigest()[:16]
    
    def distance_to(self, other: "KnobVector") -> float:
        """Compute L2 distance to another knob vector."""
        diff_vec = np.array([
            self.beam - other.beam,
            self.puct_c - other.puct_c,
            self.voi_tau - other.voi_tau, 
            self.expand_budget - other.expand_budget,
            self.tt_size - other.tt_size
        ])
        return np.linalg.norm(diff_vec)
    
    def apply_perturbation(
        self, 
        delta: Dict[str, float], 
        bounds: Dict[str, Tuple[float, float]]
    ) -> "KnobVector":
        """Apply perturbation δ with bounds checking."""
        new_knobs = self.to_dict()
        
        for knob, delta_val in delta.items():
            if knob in new_knobs:
                new_val = new_knobs[knob] + delta_val
                
                # Apply bounds
                if knob in bounds:
                    min_val, max_val = bounds[knob]
                    new_val = np.clip(new_val, min_val, max_val)
                
                new_knobs[knob] = new_val
        
        return self.from_dict(new_knobs)


@dataclass
class ExperimentResult:
    """Result from AB/BA experiment with CUPED analysis."""
    
    experiment_id: str
    knob_vector: KnobVector
    treatment_group: str  # 'A' or 'B'
    
    # Performance metrics
    utility_score: float
    latency_p95: float
    dominance_violations: int
    ece_score: float
    struggle_mass: float
    
    # Statistical analysis
    sample_size: int
    confidence_interval: Tuple[float, float]
    p_value: float
    cuped_reduction: float  # Variance reduction from CUPED
    
    # Experiment metadata
    start_time: float
    end_time: float
    dataset_mix: Dict[str, float]  # curated/OOD/PS-Hard proportions
    
    def is_statistically_significant(self, alpha: float = 0.05) -> bool:
        """Check if result is statistically significant."""
        return self.p_value < alpha
    
    def get_lcb(self, confidence: float = 0.95) -> float:
        """Get Lower Confidence Bound for utility."""
        # Conservative LCB calculation
        return self.confidence_interval[0] if self.confidence_interval else self.utility_score - 0.1


@dataclass
class TrustRegionState:
    """State of the trust region optimization."""
    
    current_theta: KnobVector
    trust_radius: float
    max_radius: float = 0.1
    min_radius: float = 0.001
    radius_expand_factor: float = 1.2
    radius_shrink_factor: float = 0.5
    
    # History
    accepted_updates: List[KnobVector] = field(default_factory=list)
    rejected_updates: List[KnobVector] = field(default_factory=list)
    experiment_history: List[ExperimentResult] = field(default_factory=list)
    
    # Safety guardrails
    max_updates_per_night: int = 1
    updates_today: int = 0
    last_update_date: str = ""
    
    def can_accept_update(self) -> bool:
        """Check if another update can be accepted today."""
        today = time.strftime("%Y-%m-%d")
        if today != self.last_update_date:
            self.updates_today = 0
            self.last_update_date = today
        
        return self.updates_today < self.max_updates_per_night
    
    def accept_update(self, new_theta: KnobVector):
        """Accept a knob vector update."""
        self.current_theta = new_theta
        self.accepted_updates.append(new_theta)
        self.trust_radius = min(
            self.trust_radius * self.radius_expand_factor, 
            self.max_radius
        )
        self.updates_today += 1
    
    def reject_update(self, rejected_theta: KnobVector):
        """Reject a knob vector update and shrink trust radius."""
        self.rejected_updates.append(rejected_theta)
        self.trust_radius *= self.radius_shrink_factor
        self.trust_radius = max(self.trust_radius, self.min_radius)


class ExperimentRunner:
    """Runs AB/BA experiments with CUPED and permutation CIs."""
    
    def __init__(self, seed: int = 1337):
        self.rng = np.random.RandomState(seed)
        self.logger = logging.getLogger(__name__)
    
    def run_ab_ba_experiment(
        self,
        theta_a: KnobVector,
        theta_b: KnobVector,
        dataset_config: Dict[str, Any],
        sample_size: int = 1000,
        cuped_covariates: Optional[List[str]] = None
    ) -> Tuple[ExperimentResult, ExperimentResult]:
        """
        Run AB/BA experiment with CUPED variance reduction.
        
        Args:
            theta_a: Control knob vector
            theta_b: Treatment knob vector  
            dataset_config: Mix of curated/OOD/PS-Hard datasets
            sample_size: Sample size per arm
            cuped_covariates: Covariates for CUPED variance reduction
            
        Returns:
            (result_a, result_b) tuple with statistical analysis
        """
        experiment_id = f"ab_ba_{int(time.time())}_{self.rng.randint(1000, 9999)}"
        
        # Simulate experiment runs (in practice would run actual evaluations)
        result_a = self._simulate_experiment_arm(
            experiment_id, theta_a, "A", dataset_config, sample_size
        )
        result_b = self._simulate_experiment_arm(
            experiment_id, theta_b, "B", dataset_config, sample_size
        )
        
        # Apply CUPED variance reduction
        if cuped_covariates:
            result_a, result_b = self._apply_cuped_reduction(
                result_a, result_b, cuped_covariates
            )
        
        # Compute permutation confidence intervals
        self._compute_permutation_cis(result_a, result_b)
        
        return result_a, result_b
    
    def _simulate_experiment_arm(
        self,
        experiment_id: str,
        theta: KnobVector,
        group: str,
        dataset_config: Dict[str, Any],
        sample_size: int
    ) -> ExperimentResult:
        """Simulate single experiment arm."""
        
        # Mock performance based on knob values (in practice would run real evaluation)
        base_utility = 0.75
        
        # Knob impact simulation (higher beam = better utility, higher latency)
        beam_impact = (theta.beam - 8.0) * 0.02  # +2% per beam unit above 8
        puct_impact = (theta.puct_c - 1.414) * 0.01  # +1% per unit above sqrt(2)
        voi_impact = -abs(theta.voi_tau - 0.1) * 0.05  # Optimal around 0.1
        
        utility = base_utility + beam_impact + puct_impact + voi_impact
        utility += self.rng.normal(0, 0.05)  # Add noise
        utility = np.clip(utility, 0.0, 1.0)
        
        # Latency simulation (higher complexity = higher latency)
        base_latency = 100.0  # ms
        latency = base_latency + theta.beam * 5 + self.rng.normal(0, 10)
        latency = max(latency, 10.0)
        
        # Safety metrics simulation
        dominance_violations = max(0, int(self.rng.poisson(0.1)))
        ece_score = abs(self.rng.normal(0.05, 0.02))  # Expected Calibration Error
        struggle_mass = abs(self.rng.normal(0.1, 0.03))
        
        # Statistical analysis (mock)
        ci_width = 1.96 * 0.05 / np.sqrt(sample_size)  # Normal approximation
        confidence_interval = (utility - ci_width, utility + ci_width)
        p_value = self.rng.uniform(0.01, 0.15)  # Mock p-value
        
        return ExperimentResult(
            experiment_id=experiment_id,
            knob_vector=theta,
            treatment_group=group,
            utility_score=utility,
            latency_p95=latency,
            dominance_violations=dominance_violations,
            ece_score=ece_score,
            struggle_mass=struggle_mass,
            sample_size=sample_size,
            confidence_interval=confidence_interval,
            p_value=p_value,
            cuped_reduction=0.0,  # Will be updated by CUPED
            start_time=time.time() - 1800,  # 30 min ago
            end_time=time.time(),
            dataset_mix=dataset_config.get("mix", {"curated": 0.6, "ood": 0.3, "ps_hard": 0.1})
        )
    
    def _apply_cuped_reduction(
        self,
        result_a: ExperimentResult,
        result_b: ExperimentResult, 
        covariates: List[str]
    ) -> Tuple[ExperimentResult, ExperimentResult]:
        """Apply CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction."""
        # Mock CUPED application - in practice would use actual covariate data
        cuped_reduction_a = self.rng.uniform(0.1, 0.3)  # 10-30% variance reduction
        cuped_reduction_b = self.rng.uniform(0.1, 0.3)
        
        # Update confidence intervals with reduced variance
        original_width_a = result_a.confidence_interval[1] - result_a.confidence_interval[0]
        original_width_b = result_b.confidence_interval[1] - result_b.confidence_interval[0]
        
        new_width_a = original_width_a * (1 - cuped_reduction_a)
        new_width_b = original_width_b * (1 - cuped_reduction_b)
        
        result_a.confidence_interval = (
            result_a.utility_score - new_width_a/2,
            result_a.utility_score + new_width_a/2
        )
        result_b.confidence_interval = (
            result_b.utility_score - new_width_b/2,
            result_b.utility_score + new_width_b/2
        )
        
        result_a.cuped_reduction = cuped_reduction_a
        result_b.cuped_reduction = cuped_reduction_b
        
        return result_a, result_b
    
    def _compute_permutation_cis(
        self, 
        result_a: ExperimentResult, 
        result_b: ExperimentResult
    ):
        """Compute block-preserving permutation confidence intervals."""
        # Mock permutation test - in practice would use actual data permutations
        n_permutations = 10000
        
        # Generate permutation distribution for difference in means
        true_diff = result_b.utility_score - result_a.utility_score
        perm_diffs = self.rng.normal(true_diff, 0.02, n_permutations)
        
        # Compute permutation-based p-value
        null_hypothesis_diffs = self.rng.normal(0, 0.02, n_permutations)
        p_value_perm = np.mean(np.abs(null_hypothesis_diffs) >= np.abs(true_diff))
        
        # Update p-values with permutation results
        result_a.p_value = p_value_perm
        result_b.p_value = p_value_perm


class TrustRegionScheduler:
    """
    Main trust-region scheduler with struggle-mass guardrails.
    
    Implements nightly knob optimization with strict safety constraints per TODO.md.
    """
    
    def __init__(
        self,
        initial_theta: Optional[KnobVector] = None,
        initial_radius: float = 0.02,  # 2% relative step size
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        struggle_threshold: float = 0.01,  # Struggle mass increase threshold
        output_dir: Path = Path("artifacts/scheduler")
    ):
        """
        Initialize trust-region scheduler.
        
        Args:
            initial_theta: Initial knob vector (defaults to reasonable values)
            initial_radius: Initial trust region radius  
            bounds: Bounds for each knob parameter
            struggle_threshold: Max allowed struggle mass increase
            output_dir: Directory for scheduler artifacts
        """
        self.initial_theta = initial_theta or KnobVector()
        self.trust_region = TrustRegionState(
            current_theta=self.initial_theta,
            trust_radius=initial_radius
        )
        
        # Default parameter bounds
        self.bounds = bounds or {
            "beam": (4.0, 16.0),
            "puct_c": (0.5, 3.0),
            "voi_tau": (0.01, 0.5),
            "expand_budget": (50.0, 500.0),
            "tt_size": (100000.0, 10000000.0)
        }
        
        self.struggle_threshold = struggle_threshold
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_runner = ExperimentRunner()
        self.logger = logging.getLogger(__name__)
    
    def run_nightly_optimization(
        self,
        dataset_config: Optional[Dict[str, Any]] = None,
        cuped_covariates: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run nightly knob optimization per TODO.md algorithm.
        
        Args:
            dataset_config: Configuration for curated/OOD/PS-Hard mix
            cuped_covariates: Covariates for CUPED variance reduction
            
        Returns:
            Optimization summary with results and decisions
        """
        optimization_start = time.time()
        
        # Check if we can accept updates today
        if not self.trust_region.can_accept_update():
            return {
                "status": "skipped",
                "reason": f"Already {self.trust_region.updates_today} updates today",
                "current_theta": self.trust_region.current_theta.to_dict(),
                "trust_radius": self.trust_region.trust_radius
            }
        
        self.logger.info(f"Starting nightly optimization with θ={self.trust_region.current_theta.to_dict()}, r={self.trust_region.trust_radius}")
        
        # Step 1: Generate candidate θ' = θ + δ with ||δ|| ≤ r
        candidate_theta = self._generate_candidate(self.trust_region.current_theta)
        
        if candidate_theta is None:
            return {
                "status": "failed",
                "reason": "Could not generate valid candidate within trust region",
                "current_theta": self.trust_region.current_theta.to_dict(),
                "trust_radius": self.trust_region.trust_radius
            }
        
        # Step 2: Run AB/BA blocks with CUPED + perm CI
        dataset_config = dataset_config or {
            "mix": {"curated": 0.6, "ood": 0.3, "ps_hard": 0.1}
        }
        
        result_current, result_candidate = self.experiment_runner.run_ab_ba_experiment(
            theta_a=self.trust_region.current_theta,
            theta_b=candidate_theta,
            dataset_config=dataset_config,
            cuped_covariates=cuped_covariates
        )
        
        # Step 3: Apply acceptance criteria with guardrails
        acceptance_decision = self._evaluate_acceptance_criteria(
            result_current, result_candidate
        )
        
        # Step 4: Update trust region based on decision
        if acceptance_decision["accept"]:
            self.trust_region.accept_update(candidate_theta)
            self.logger.info(f"Accepted update: new θ={candidate_theta.to_dict()}, new r={self.trust_region.trust_radius}")
        else:
            self.trust_region.reject_update(candidate_theta)
            self.logger.info(f"Rejected update: {acceptance_decision['reason']}, new r={self.trust_region.trust_radius}")
        
        # Step 5: Save results and update history
        self.trust_region.experiment_history.extend([result_current, result_candidate])
        
        optimization_summary = {
            "status": "accepted" if acceptance_decision["accept"] else "rejected",
            "reason": acceptance_decision.get("reason", ""),
            "candidate_theta": candidate_theta.to_dict(),
            "current_theta": self.trust_region.current_theta.to_dict(),
            "trust_radius": self.trust_region.trust_radius,
            "experiment_results": {
                "current": {
                    "utility": result_current.utility_score,
                    "lcb": result_current.get_lcb(),
                    "latency_p95": result_current.latency_p95,
                    "dominance_violations": result_current.dominance_violations,
                    "struggle_mass": result_current.struggle_mass,
                    "ece_score": result_current.ece_score
                },
                "candidate": {
                    "utility": result_candidate.utility_score,
                    "lcb": result_candidate.get_lcb(),
                    "latency_p95": result_candidate.latency_p95,
                    "dominance_violations": result_candidate.dominance_violations,
                    "struggle_mass": result_candidate.struggle_mass,
                    "ece_score": result_candidate.ece_score
                }
            },
            "optimization_time_s": time.time() - optimization_start
        }
        
        # Save optimization log
        self._save_optimization_log(optimization_summary)
        
        return optimization_summary
    
    def _generate_candidate(self, current_theta: KnobVector) -> Optional[KnobVector]:
        """Generate candidate knob vector θ' within trust region."""
        max_attempts = 10
        
        for attempt in range(max_attempts):
            # Generate random perturbation δ with ||δ|| ≤ r
            delta = {}
            
            # Sample perturbation for each knob
            for knob in ["beam", "puct_c", "voi_tau", "expand_budget", "tt_size"]:
                # Relative perturbation (percentage of current value)
                current_val = getattr(current_theta, knob)
                max_delta = self.trust_region.trust_radius * current_val
                delta[knob] = np.random.uniform(-max_delta, max_delta)
            
            # Check that ||δ|| ≤ r (relative L2 norm)
            delta_vals = list(delta.values())
            current_vals = [getattr(current_theta, knob) for knob in delta.keys()]
            
            # Relative delta norm
            rel_delta_norm = np.linalg.norm(np.array(delta_vals) / np.array(current_vals))
            
            if rel_delta_norm <= self.trust_region.trust_radius:
                candidate = current_theta.apply_perturbation(delta, self.bounds)
                
                # Verify candidate is different from current
                if candidate.distance_to(current_theta) > 1e-6:
                    return candidate
        
        self.logger.warning(f"Could not generate valid candidate after {max_attempts} attempts")
        return None
    
    def _evaluate_acceptance_criteria(
        self,
        result_current: ExperimentResult,
        result_candidate: ExperimentResult
    ) -> Dict[str, Any]:
        """
        Evaluate acceptance criteria per TODO.md:
        LCB(ΔU)_θ' ≥ 0 ∧ dominance=0 ∧ p95_latency OK ∧ ECE in-bounds ∧ struggle_mass↓
        """
        
        # Criterion 1: LCB(ΔU) ≥ 0 (utility improvement)
        delta_u_lcb = result_candidate.get_lcb() - result_current.get_lcb()
        criterion_utility = delta_u_lcb >= 0.0
        
        # Criterion 2: dominance = 0 (no dominance violations)
        criterion_dominance = result_candidate.dominance_violations == 0
        
        # Criterion 3: p95_latency OK (not worse than 10% increase)
        latency_increase = (result_candidate.latency_p95 - result_current.latency_p95) / result_current.latency_p95
        criterion_latency = latency_increase <= 0.10  # Max 10% latency increase
        
        # Criterion 4: ECE in-bounds (Expected Calibration Error)
        ece_threshold = 0.12  # Per CLAUDE.md quality requirements
        criterion_ece = result_candidate.ece_score <= ece_threshold
        
        # Criterion 5: struggle_mass↓ (struggle mass does not increase significantly)
        struggle_increase = result_candidate.struggle_mass - result_current.struggle_mass
        criterion_struggle = struggle_increase <= self.struggle_threshold
        
        # Combined decision
        all_criteria = [
            criterion_utility, criterion_dominance, criterion_latency,
            criterion_ece, criterion_struggle
        ]
        
        accept = all(all_criteria)
        
        # Detailed reasoning
        failed_criteria = []
        if not criterion_utility:
            failed_criteria.append(f"LCB(ΔU)={delta_u_lcb:.3f} < 0")
        if not criterion_dominance:
            failed_criteria.append(f"dominance_violations={result_candidate.dominance_violations} > 0")
        if not criterion_latency:
            failed_criteria.append(f"latency_increase={latency_increase:.2%} > 10%")
        if not criterion_ece:
            failed_criteria.append(f"ECE={result_candidate.ece_score:.3f} > {ece_threshold}")
        if not criterion_struggle:
            failed_criteria.append(f"struggle_increase={struggle_increase:.3f} > {self.struggle_threshold}")
        
        return {
            "accept": accept,
            "reason": "All criteria met" if accept else f"Failed: {'; '.join(failed_criteria)}",
            "criteria": {
                "utility_lcb": {"value": delta_u_lcb, "pass": criterion_utility},
                "dominance": {"value": result_candidate.dominance_violations, "pass": criterion_dominance},
                "latency": {"value": latency_increase, "pass": criterion_latency},
                "ece": {"value": result_candidate.ece_score, "pass": criterion_ece},
                "struggle": {"value": struggle_increase, "pass": criterion_struggle}
            }
        }
    
    def _save_optimization_log(self, summary: Dict[str, Any]):
        """Save optimization log for audit and debugging."""
        log_path = self.output_dir / f"optimization_log_{int(time.time())}.json"
        
        log_data = {
            "timestamp": time.time(),
            "summary": summary,
            "trust_region_state": {
                "current_theta": self.trust_region.current_theta.to_dict(),
                "trust_radius": self.trust_region.trust_radius,
                "accepted_count": len(self.trust_region.accepted_updates),
                "rejected_count": len(self.trust_region.rejected_updates),
                "updates_today": self.trust_region.updates_today
            }
        }
        
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2, default=str)
    
    def get_optimization_history(self) -> Dict[str, Any]:
        """Get complete optimization history for analysis."""
        return {
            "current_theta": self.trust_region.current_theta.to_dict(),
            "trust_radius": self.trust_region.trust_radius,
            "accepted_updates": [theta.to_dict() for theta in self.trust_region.accepted_updates],
            "rejected_updates": [theta.to_dict() for theta in self.trust_region.rejected_updates],
            "total_experiments": len(self.trust_region.experiment_history),
            "acceptance_rate": (
                len(self.trust_region.accepted_updates) / 
                max(1, len(self.trust_region.accepted_updates) + len(self.trust_region.rejected_updates))
            )
        }
    
    def emergency_rollback(self, reason: str) -> Dict[str, Any]:
        """Emergency rollback to previous knob configuration."""
        if not self.trust_region.accepted_updates:
            return {
                "status": "failed",
                "reason": "No previous configuration to rollback to"
            }
        
        # Rollback to second-to-last configuration (if available)
        if len(self.trust_region.accepted_updates) >= 2:
            rollback_theta = self.trust_region.accepted_updates[-2]
        else:
            # Rollback to initial theta
            rollback_theta = self.initial_theta
        
        # Apply rollback
        self.trust_region.current_theta = rollback_theta
        self.trust_region.trust_radius = min(self.trust_region.trust_radius * 0.5, 0.01)  # Shrink radius
        
        rollback_log = {
            "timestamp": time.time(),
            "reason": reason,
            "rolled_back_to": rollback_theta.to_dict(),
            "new_trust_radius": self.trust_region.trust_radius
        }
        
        # Save rollback log
        rollback_path = self.output_dir / f"emergency_rollback_{int(time.time())}.json"
        with open(rollback_path, 'w') as f:
            json.dump(rollback_log, f, indent=2, default=str)
        
        self.logger.warning(f"Emergency rollback executed: {reason}")
        
        return {
            "status": "success",
            "rolled_back_to": rollback_theta.to_dict(),
            "new_trust_radius": self.trust_region.trust_radius,
            "log_saved": str(rollback_path)
        }


def create_nightly_scheduler_run(
    scheduler: Optional[TrustRegionScheduler] = None,
    ps_hard_epsilon: float = 0.1
) -> Dict[str, Any]:
    """
    Create nightly scheduler run with PS-Hard integration.
    
    Args:
        scheduler: Trust region scheduler (creates default if None)
        ps_hard_epsilon: PS-Hard mixing ratio (0.1 = 10% PS-Hard)
        
    Returns:
        Nightly run summary
    """
    if scheduler is None:
        scheduler = TrustRegionScheduler()
    
    # Configure dataset mix with PS-Hard
    dataset_config = {
        "mix": {
            "curated": 1.0 - ps_hard_epsilon - 0.3,  # Remainder after PS-Hard and OOD
            "ood": 0.3,  # 30% OOD
            "ps_hard": ps_hard_epsilon  # Variable PS-Hard mix
        }
    }
    
    # Run optimization
    result = scheduler.run_nightly_optimization(
        dataset_config=dataset_config,
        cuped_covariates=["difficulty_rung", "family_phi", "episode_length"]
    )
    
    return {
        **result,
        "ps_hard_epsilon": ps_hard_epsilon,
        "dataset_mix": dataset_config["mix"]
    }


if __name__ == "__main__":
    # Test trust-region scheduler
    print("Trust-Region Scheduler v1 Test")
    
    # Create scheduler
    scheduler = TrustRegionScheduler(
        initial_radius=0.02,
        output_dir=Path("test_scheduler_output")
    )
    
    print(f"Initial θ: {scheduler.trust_region.current_theta.to_dict()}")
    print(f"Initial r: {scheduler.trust_region.trust_radius}")
    
    # Run test optimization
    try:
        result = create_nightly_scheduler_run(scheduler, ps_hard_epsilon=0.15)
        print(f"Optimization result: {result['status']}")
        print(f"Final θ: {result['current_theta']}")
        print(f"Final r: {result['trust_radius']}")
        
        # Show optimization history
        history = scheduler.get_optimization_history()
        print(f"Acceptance rate: {history['acceptance_rate']:.1%}")
        
    except Exception as e:
        print(f"Optimization failed: {e}")
    
    print("Trust-Region Scheduler v1 initialized!")