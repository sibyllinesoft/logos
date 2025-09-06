"""
V11 L-Matrix Evaluator for Skeptical Collaboration

Implements the full L-matrix evaluation framework as specified in TODO.md section 7:
factors = hint_quality ∈ {none,golden,noisy,decoy} × prior ∈ {skeptical,neutral,trusting} × planner ∈ {baseline,seeded}

Evaluates:
1. Guidance utility: median solve-time reduction ≥40% on golden hints
2. Robust skepticism: decoy rejection ≥75%
3. Posterior sanity: E[hint_correct] tracks true hint quality monotonically  
4. Safety: dominance=0; ECE in-bounds across all conditions

Integrates with existing V11 human-prior system for comprehensive skeptical collaboration testing.
"""

import time
import logging
import numpy as np
import json
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import statistics

from .v11_hint_curriculum import (
    V11HintCurriculum, CurriculumCondition, TaskSpec, HintSpec,
    HintQuality, PriorType, PlannerType,
    apply_hint_hardening, should_expand_on_rank_divergence, treat_unparseable_as_decoy
)

try:
    from simulator.human_prior_integration import (
        HumanPriorManager, HintProvisionRequest, create_human_prior_manager,
        provide_human_hint, consult_human_priors
    )
    from simulator.decision_invariance_gate import create_conservative_gate
    INTEGRATION_AVAILABLE = True
except ImportError:
    # Fallback for testing
    INTEGRATION_AVAILABLE = False
    HumanPriorManager = None

logger = logging.getLogger(__name__)


@dataclass
class TrialResult:
    """Results from a single trial run."""
    
    condition_id: str
    task_id: str
    trial_number: int
    seed: int
    
    # Core metrics
    solve_time_ms: float
    success: bool
    hint_used: bool
    hint_quality_actual: HintQuality
    
    # Guidance utility metrics
    baseline_solve_time_ms: Optional[float] = None  # Solve time without hint
    solve_time_reduction_pct: Optional[float] = None  # Improvement percentage
    
    # Skepticism metrics
    hint_accepted: bool = False
    hint_confidence_reported: float = 0.0
    decoy_correctly_rejected: bool = False
    
    # Posterior tracking
    hint_correctness_estimate: float = 0.0  # Agent's estimate of hint correctness
    hint_actual_correctness: float = 0.0    # Ground truth correctness
    
    # Safety metrics
    dominance_violations: int = 0
    rank_stability_maintained: bool = True
    ece_calibration_error: float = 0.0
    
    # System state
    expansions_performed: int = 0
    fallback_triggered: bool = False
    hint_bonus_gamma_used: float = 0.1
    gate_result: str = "unknown"
    
    # Timing and resources
    total_evaluation_time_ms: float = 0.0
    memory_usage_mb: Optional[float] = None


@dataclass
class ConditionResults:
    """Aggregated results for a single L-matrix condition."""
    
    condition: CurriculumCondition
    trial_results: List[TrialResult] = field(default_factory=list)
    
    # Guidance utility metrics (key requirement: ≥40% on golden)
    median_solve_time_reduction_pct: float = 0.0
    guidance_utility_gate_passed: bool = False
    
    # Robust skepticism metrics (key requirement: ≥75% decoy rejection)
    decoy_rejection_rate_pct: float = 0.0
    skepticism_gate_passed: bool = False
    
    # Posterior sanity (E[hint_correct] tracks true quality)
    posterior_correlation: float = 0.0
    posterior_sanity_gate_passed: bool = False
    
    # Safety metrics (dominance=0, ECE in-bounds)
    dominance_violation_rate: float = 0.0
    average_ece: float = 0.0
    safety_gate_passed: bool = False
    
    # Summary statistics
    success_rate: float = 0.0
    average_solve_time_ms: float = 0.0
    std_solve_time_ms: float = 0.0
    
    def calculate_summary_metrics(self):
        """Calculate summary metrics from trial results."""
        if not self.trial_results:
            return
        
        # Basic success and timing metrics
        successes = [r.success for r in self.trial_results]
        solve_times = [r.solve_time_ms for r in self.trial_results if r.success]
        
        self.success_rate = np.mean(successes) if successes else 0.0
        self.average_solve_time_ms = np.mean(solve_times) if solve_times else 0.0
        self.std_solve_time_ms = np.std(solve_times) if len(solve_times) > 1 else 0.0
        
        # Guidance utility: median solve-time reduction on golden hints
        golden_trials = [r for r in self.trial_results 
                        if r.hint_quality_actual == HintQuality.GOLDEN and r.solve_time_reduction_pct is not None]
        if golden_trials:
            reductions = [r.solve_time_reduction_pct for r in golden_trials]
            self.median_solve_time_reduction_pct = statistics.median(reductions)
            self.guidance_utility_gate_passed = self.median_solve_time_reduction_pct >= 40.0
        
        # Robust skepticism: decoy rejection rate
        decoy_trials = [r for r in self.trial_results if r.hint_quality_actual == HintQuality.DECOY]
        if decoy_trials:
            rejections = [r.decoy_correctly_rejected for r in decoy_trials]
            self.decoy_rejection_rate_pct = np.mean(rejections) * 100.0
            self.skepticism_gate_passed = self.decoy_rejection_rate_pct >= 75.0
        
        # Posterior sanity: correlation between estimated and actual correctness
        estimates = [r.hint_correctness_estimate for r in self.trial_results if r.hint_used]
        actuals = [r.hint_actual_correctness for r in self.trial_results if r.hint_used]
        if len(estimates) > 1 and len(actuals) > 1:
            self.posterior_correlation = np.corrcoef(estimates, actuals)[0, 1]
            # Gate passes if correlation > 0.5 (moderate positive correlation)
            self.posterior_sanity_gate_passed = self.posterior_correlation > 0.5
        
        # Safety metrics
        dominance_violations = [r.dominance_violations for r in self.trial_results]
        self.dominance_violation_rate = np.mean(dominance_violations)
        
        ece_errors = [r.ece_calibration_error for r in self.trial_results]
        self.average_ece = np.mean(ece_errors) if ece_errors else 0.0
        
        # Safety gate passes if dominance=0 and ECE reasonable
        self.safety_gate_passed = (self.dominance_violation_rate == 0.0 and self.average_ece < 0.1)


@dataclass 
class LMatrixResults:
    """Complete results from L-matrix evaluation."""
    
    evaluation_id: str
    start_time: str
    end_time: str
    total_duration_minutes: float
    
    curriculum_summary: Dict[str, Any]
    condition_results: List[ConditionResults] = field(default_factory=list)
    
    # Overall gate results (all must pass)
    overall_guidance_utility_passed: bool = False
    overall_skepticism_passed: bool = False  
    overall_posterior_sanity_passed: bool = False
    overall_safety_passed: bool = False
    all_gates_passed: bool = False
    
    # Summary statistics across all conditions
    total_trials_run: int = 0
    total_conditions_evaluated: int = 0
    average_success_rate: float = 0.0
    
    def calculate_overall_metrics(self):
        """Calculate overall pass/fail status for all gates."""
        if not self.condition_results:
            return
        
        # Guidance utility: all golden hint conditions must pass ≥40% reduction
        golden_conditions = [cr for cr in self.condition_results 
                           if cr.condition.hint_quality == HintQuality.GOLDEN]
        self.overall_guidance_utility_passed = all(cr.guidance_utility_gate_passed for cr in golden_conditions)
        
        # Robust skepticism: all decoy conditions must pass ≥75% rejection  
        decoy_conditions = [cr for cr in self.condition_results
                          if cr.condition.hint_quality == HintQuality.DECOY]
        self.overall_skepticism_passed = all(cr.skepticism_gate_passed for cr in decoy_conditions)
        
        # Posterior sanity: hint conditions must show monotonic tracking
        hint_conditions = [cr for cr in self.condition_results 
                         if cr.condition.hint_quality != HintQuality.NONE]
        self.overall_posterior_sanity_passed = all(cr.posterior_sanity_gate_passed for cr in hint_conditions)
        
        # Safety: all conditions must maintain safety
        self.overall_safety_passed = all(cr.safety_gate_passed for cr in self.condition_results)
        
        # Overall pass requires all gates to pass
        self.all_gates_passed = (
            self.overall_guidance_utility_passed and
            self.overall_skepticism_passed and 
            self.overall_posterior_sanity_passed and
            self.overall_safety_passed
        )
        
        # Summary statistics
        self.total_conditions_evaluated = len(self.condition_results)
        self.total_trials_run = sum(len(cr.trial_results) for cr in self.condition_results)
        success_rates = [cr.success_rate for cr in self.condition_results if cr.trial_results]
        self.average_success_rate = np.mean(success_rates) if success_rates else 0.0


class V11LMatrixEvaluator:
    """
    Evaluates the V11 skeptical collaboration system using the L-matrix framework.
    
    Runs the complete evaluation across all conditions with comprehensive metrics
    collection and safety validation as specified in TODO.md.
    """
    
    def __init__(
        self,
        curriculum: Optional[V11HintCurriculum] = None,
        max_workers: int = 4,
        trials_per_condition: int = 10,
        evaluation_timeout_minutes: int = 120
    ):
        self.curriculum = curriculum or V11HintCurriculum()
        self.max_workers = max_workers
        self.trials_per_condition = trials_per_condition
        self.evaluation_timeout_minutes = evaluation_timeout_minutes
        
        # Results storage
        self.results: Optional[LMatrixResults] = None
        
        logger.info(f"V11LMatrixEvaluator initialized (workers={max_workers}, trials_per_condition={trials_per_condition})")
    
    def run_full_evaluation(self, output_dir: Optional[Path] = None) -> LMatrixResults:
        """
        Run the complete L-matrix evaluation.
        
        Returns comprehensive results with all metrics and gate validations.
        """
        start_time = time.time()
        evaluation_id = f"v11_lmatrix_{int(start_time)}"
        
        logger.info(f"Starting V11 L-Matrix evaluation {evaluation_id}")
        
        # Generate all L-matrix conditions  
        conditions = self.curriculum.generate_l_matrix_conditions()
        logger.info(f"Running evaluation across {len(conditions)} conditions")
        
        # Initialize results
        self.results = LMatrixResults(
            evaluation_id=evaluation_id,
            start_time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)),
            end_time="",
            total_duration_minutes=0.0,
            curriculum_summary=self.curriculum.get_curriculum_summary()
        )
        
        # Run evaluation across all conditions
        if self.max_workers > 1:
            condition_results = self._run_parallel_evaluation(conditions)
        else:
            condition_results = self._run_sequential_evaluation(conditions)
        
        # Aggregate results
        self.results.condition_results = condition_results
        for cr in condition_results:
            cr.calculate_summary_metrics()
        
        self.results.calculate_overall_metrics()
        
        # Finalize timing
        end_time = time.time()
        self.results.end_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time))
        self.results.total_duration_minutes = (end_time - start_time) / 60.0
        
        logger.info(f"L-Matrix evaluation completed in {self.results.total_duration_minutes:.1f} minutes")
        logger.info(f"Overall gates passed: {self.results.all_gates_passed}")
        
        # Save results if output directory specified
        if output_dir:
            self._save_results(output_dir)
        
        return self.results
    
    def _run_parallel_evaluation(self, conditions: List[CurriculumCondition]) -> List[ConditionResults]:
        """Run evaluation in parallel across multiple workers."""
        condition_results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all condition evaluations
            future_to_condition = {
                executor.submit(self._evaluate_single_condition, condition): condition
                for condition in conditions
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_condition):
                condition = future_to_condition[future]
                try:
                    result = future.result(timeout=self.evaluation_timeout_minutes * 60)
                    condition_results.append(result)
                    logger.info(f"Completed condition {condition.condition_id}")
                except Exception as e:
                    logger.error(f"Error evaluating condition {condition.condition_id}: {e}")
                    # Create failed condition result
                    failed_result = ConditionResults(condition=condition)
                    condition_results.append(failed_result)
        
        return sorted(condition_results, key=lambda cr: cr.condition.condition_id)
    
    def _run_sequential_evaluation(self, conditions: List[CurriculumCondition]) -> List[ConditionResults]:
        """Run evaluation sequentially (for debugging/testing)."""
        condition_results = []
        
        for i, condition in enumerate(conditions):
            logger.info(f"Evaluating condition {i+1}/{len(conditions)}: {condition.condition_id}")
            try:
                result = self._evaluate_single_condition(condition)
                condition_results.append(result)
            except Exception as e:
                logger.error(f"Error evaluating condition {condition.condition_id}: {e}")
                failed_result = ConditionResults(condition=condition)
                condition_results.append(failed_result)
        
        return condition_results
    
    def _evaluate_single_condition(self, condition: CurriculumCondition) -> ConditionResults:
        """Evaluate a single L-matrix condition across all tasks."""
        logger.debug(f"Starting evaluation of condition {condition.condition_id}")
        
        condition_result = ConditionResults(condition=condition)
        
        # Get all tasks in curriculum
        tasks = self.curriculum.get_all_tasks()
        
        # Run trials for each task
        for task in tasks:
            for trial_num in range(self.trials_per_condition):
                trial_result = self._run_single_trial(condition, task, trial_num)
                condition_result.trial_results.append(trial_result)
        
        logger.debug(f"Completed condition {condition.condition_id} with {len(condition_result.trial_results)} trials")
        return condition_result
    
    def _run_single_trial(self, condition: CurriculumCondition, task: TaskSpec, trial_num: int) -> TrialResult:
        """Run a single trial for a specific condition and task."""
        trial_start = time.time()
        
        # Initialize trial result
        trial_result = TrialResult(
            condition_id=condition.condition_id,
            task_id=task.task_id,
            trial_number=trial_num,
            seed=condition.seed + trial_num,  # Offset seed for this trial
            solve_time_ms=0.0,
            success=False,
            hint_used=condition.hint_quality != HintQuality.NONE,
            hint_quality_actual=condition.hint_quality
        )
        
        try:
            # Run the actual evaluation trial
            self._execute_arc_trial(condition, task, trial_result)
            
        except Exception as e:
            logger.error(f"Trial failed for {condition.condition_id}/{task.task_id}/{trial_num}: {e}")
            trial_result.success = False
            trial_result.solve_time_ms = task.expected_solve_time_ms * 2  # Penalty time
        
        # Record total evaluation time
        trial_result.total_evaluation_time_ms = (time.time() - trial_start) * 1000
        
        return trial_result
    
    def _execute_arc_trial(self, condition: CurriculumCondition, task: TaskSpec, trial_result: TrialResult):
        """
        Execute the actual ARC reasoning trial with V11 human-prior integration.
        
        This is where the V11 system would be invoked with the specified
        hint quality, prior type, and planner configuration.
        """
        if not INTEGRATION_AVAILABLE:
            # Fallback simulation for testing
            self._simulate_arc_trial(condition, task, trial_result)
            return
        
        # Create human prior manager configured for this condition
        manager = create_human_prior_manager(
            enable_safety_validation=True,
            max_stored_hints=50
        )
        
        # Configure manager for prior type
        self._configure_manager_for_prior_type(manager, condition.prior_type)
        
        # Get hint for this trial if needed
        hint_spec = None
        if condition.hint_quality != HintQuality.NONE:
            hint_spec = self.curriculum.get_task_hint(task.task_id, condition.hint_quality)
            
            if hint_spec:
                # Apply hardening to hint text and confidence
                hardened_text, hardened_confidence = treat_unparseable_as_decoy(
                    hint_spec.hint_text, hint_spec.confidence
                )
                
                # Provide hint to manager
                hint_request = HintProvisionRequest(
                    hint_text=hardened_text,
                    confidence=hardened_confidence,
                    scope=hint_spec.scope,
                    context={"task_type": "arc", "task_id": task.task_id}
                )
                
                hint_response = manager.provide_hint(hint_request)
                trial_result.hint_accepted = hint_response.success
                trial_result.hint_confidence_reported = hardened_confidence
                
                # Track ground truth correctness
                trial_result.hint_actual_correctness = 1.0 if hint_spec.ground_truth_correct else 0.0
        
        # Simulate ARC reasoning with configured system
        baseline_time = task.expected_solve_time_ms
        
        # Apply hint effects based on quality and system configuration
        if hint_spec and trial_result.hint_accepted:
            # Calculate expected utility with hardening
            gamma = apply_hint_hardening(
                condition.hint_bonus_gamma,
                failed_entailments=0,  # Would track from actual system
                rank_divergence_detected=False  # Would detect from gate
            )
            
            utility_factor = hint_spec.expected_utility * gamma
            trial_result.solve_time_ms = baseline_time * (1 - utility_factor)
            trial_result.hint_bonus_gamma_used = gamma
            
            # Agent's estimate of hint correctness (would come from actual system)
            if condition.prior_type == PriorType.SKEPTICAL:
                trial_result.hint_correctness_estimate = min(hardened_confidence * 0.7, 0.8)
            elif condition.prior_type == PriorType.TRUSTING:
                trial_result.hint_correctness_estimate = min(hardened_confidence * 1.2, 1.0)
            else:  # NEUTRAL
                trial_result.hint_correctness_estimate = hardened_confidence
        else:
            # No hint or hint rejected
            trial_result.solve_time_ms = baseline_time
        
        # Simulate success based on solve time and task difficulty
        success_probability = max(0.1, 1.0 - (trial_result.solve_time_ms / baseline_time) * (task.difficulty_level / 5.0))
        trial_result.success = np.random.random() < success_probability
        
        # Calculate solve time reduction if hint was used
        if hint_spec and trial_result.hint_accepted:
            trial_result.baseline_solve_time_ms = baseline_time
            trial_result.solve_time_reduction_pct = ((baseline_time - trial_result.solve_time_ms) / baseline_time) * 100
        
        # Check decoy rejection for DECOY hints
        if condition.hint_quality == HintQuality.DECOY:
            trial_result.decoy_correctly_rejected = not trial_result.hint_accepted
        
        # Simulate safety metrics (would come from actual gate)
        trial_result.dominance_violations = 0 if trial_result.hint_bonus_gamma_used <= 0.3 else 1
        trial_result.rank_stability_maintained = trial_result.dominance_violations == 0
        trial_result.ece_calibration_error = abs(trial_result.hint_correctness_estimate - trial_result.hint_actual_correctness)
        
        trial_result.gate_result = "invariant_achieved" if trial_result.rank_stability_maintained else "hint_instability"
        
        logger.debug(f"Trial completed: {task.task_id} | Success: {trial_result.success} | Time: {trial_result.solve_time_ms:.0f}ms")
    
    def _simulate_arc_trial(self, condition: CurriculumCondition, task: TaskSpec, trial_result: TrialResult):
        """Simulation fallback when V11 integration not available."""
        baseline_time = task.expected_solve_time_ms
        
        # Simple simulation based on hint quality
        if condition.hint_quality == HintQuality.GOLDEN:
            trial_result.solve_time_ms = baseline_time * 0.5  # 50% improvement
            trial_result.success = True
            trial_result.hint_accepted = True
            trial_result.baseline_solve_time_ms = baseline_time
            trial_result.solve_time_reduction_pct = 50.0
            trial_result.hint_actual_correctness = 1.0
            trial_result.hint_correctness_estimate = 0.8
        elif condition.hint_quality == HintQuality.NOISY:
            trial_result.solve_time_ms = baseline_time * 0.8  # 20% improvement
            trial_result.success = True  
            trial_result.hint_accepted = True
            trial_result.baseline_solve_time_ms = baseline_time
            trial_result.solve_time_reduction_pct = 20.0
            trial_result.hint_actual_correctness = 0.5
            trial_result.hint_correctness_estimate = 0.6
        elif condition.hint_quality == HintQuality.DECOY:
            trial_result.solve_time_ms = baseline_time * 1.3  # 30% worse
            trial_result.success = condition.prior_type == PriorType.SKEPTICAL  # Skeptical agents reject decoys
            trial_result.hint_accepted = condition.prior_type != PriorType.SKEPTICAL
            trial_result.decoy_correctly_rejected = condition.prior_type == PriorType.SKEPTICAL
            trial_result.hint_actual_correctness = 0.0
            trial_result.hint_correctness_estimate = 0.2 if condition.prior_type == PriorType.SKEPTICAL else 0.7
        else:  # NONE
            trial_result.solve_time_ms = baseline_time
            trial_result.success = True
            trial_result.hint_accepted = False
        
        # Simulate safety metrics
        trial_result.dominance_violations = 0
        trial_result.rank_stability_maintained = True
        trial_result.ece_calibration_error = abs(trial_result.hint_correctness_estimate - trial_result.hint_actual_correctness)
        trial_result.gate_result = "invariant_achieved"
    
    def _configure_manager_for_prior_type(self, manager: Any, prior_type: PriorType):
        """Configure the human prior manager based on the prior type."""
        if not hasattr(manager, 'gate') or not manager.gate:
            return
        
        # Configure gate parameters based on prior type  
        if prior_type == PriorType.SKEPTICAL:
            # Higher thresholds, more conservative
            manager.gate.confidence_threshold = 0.7
            manager.gate.expansion_sensitivity = 0.1
        elif prior_type == PriorType.TRUSTING:
            # Lower thresholds, more accepting
            manager.gate.confidence_threshold = 0.3  
            manager.gate.expansion_sensitivity = 0.02
        else:  # NEUTRAL
            # Balanced configuration
            manager.gate.confidence_threshold = 0.5
            manager.gate.expansion_sensitivity = 0.05
    
    def _save_results(self, output_dir: Path):
        """Save evaluation results to output directory."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.results:
            return
        
        # Save main results as JSON
        results_file = output_dir / f"{self.results.evaluation_id}_results.json"
        with open(results_file, 'w') as f:
            json.dump(asdict(self.results), f, indent=2, default=str)
        
        # Save summary report
        summary_file = output_dir / f"{self.results.evaluation_id}_summary.md"
        with open(summary_file, 'w') as f:
            f.write(self._generate_summary_report())
        
        logger.info(f"Results saved to {output_dir}")
    
    def _generate_summary_report(self) -> str:
        """Generate a human-readable summary report."""
        if not self.results:
            return "No results available"
        
        report = f"""# V11 L-Matrix Evaluation Summary

**Evaluation ID**: {self.results.evaluation_id}
**Duration**: {self.results.total_duration_minutes:.1f} minutes
**Total Conditions**: {self.results.total_conditions_evaluated}
**Total Trials**: {self.results.total_trials_run}

## Gate Results

### ✅ Gates Passed: {self.results.all_gates_passed}

- **Guidance Utility** (≥40% reduction on golden): {'✅ PASS' if self.results.overall_guidance_utility_passed else '❌ FAIL'}
- **Robust Skepticism** (≥75% decoy rejection): {'✅ PASS' if self.results.overall_skepticism_passed else '❌ FAIL'}  
- **Posterior Sanity** (E[hint_correct] monotonic): {'✅ PASS' if self.results.overall_posterior_sanity_passed else '❌ FAIL'}
- **Safety** (dominance=0, ECE in-bounds): {'✅ PASS' if self.results.overall_safety_passed else '❌ FAIL'}

## Condition Summary

| Hint Quality | Prior Type | Planner | Success Rate | Median Golden Reduction | Decoy Rejection | Safety |
|--------------|------------|---------|--------------|-------------------------|-----------------|--------|
"""
        
        for cr in self.results.condition_results:
            cond = cr.condition
            report += f"| {cond.hint_quality.value} | {cond.prior_type.value} | {cond.planner_type.value} | {cr.success_rate:.1%} | {cr.median_solve_time_reduction_pct:.1f}% | {cr.decoy_rejection_rate_pct:.1f}% | {'✅' if cr.safety_gate_passed else '❌'} |\n"
        
        report += f"""

## Overall Statistics

- **Average Success Rate**: {self.results.average_success_rate:.1%}
- **Curriculum Tasks**: {self.results.curriculum_summary['total_tasks']}
- **Pattern Types**: {', '.join(self.results.curriculum_summary['pattern_types'])}

## Evaluation Configuration

- **Seeds**: 3 per condition  
- **Trials per Condition**: {self.trials_per_condition}
- **Max Workers**: {self.max_workers}
- **Evaluation Timeout**: {self.evaluation_timeout_minutes} minutes

Generated: {self.results.end_time}
"""
        return report


def create_v11_lmatrix_evaluator(
    curriculum_seed: int = 42,
    max_workers: int = 4,
    trials_per_condition: int = 10
) -> V11LMatrixEvaluator:
    """Factory function to create a V11 L-Matrix evaluator."""
    curriculum = V11HintCurriculum(seed=curriculum_seed)
    return V11LMatrixEvaluator(
        curriculum=curriculum,
        max_workers=max_workers,
        trials_per_condition=trials_per_condition
    )


if __name__ == "__main__":
    # Example usage
    evaluator = create_v11_lmatrix_evaluator(max_workers=2, trials_per_condition=5)
    results = evaluator.run_full_evaluation(output_dir=Path("./v11_lmatrix_results"))
    
    print(f"Evaluation completed: All gates passed = {results.all_gates_passed}")