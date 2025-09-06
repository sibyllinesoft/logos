"""
ARC Scoring System

Comprehensive scoring and metrics computation for ARC task evaluation including:
- Task and pattern accuracy metrics
- Expected Calibration Error (ECE)
- Cost efficiency metrics
- Dominance margin analysis for LRM vs LLM comparison
"""

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict
import scipy.stats as stats

from .attempt_protocol import TaskResult, AttemptData, AttemptResult

logger = logging.getLogger(__name__)


@dataclass
class AccuracyMetrics:
    """Task-level accuracy metrics."""
    task_accuracy: float
    pattern_accuracy: float
    first_attempt_accuracy: float
    second_attempt_accuracy: float
    success_rate_by_attempt: List[float]
    
    
@dataclass
class CalibrationMetrics:
    """Expected Calibration Error and related metrics."""
    ece_score: float
    max_calibration_error: float
    reliability_diagram_bins: List[Tuple[float, float, int]]  # (confidence, accuracy, count)
    brier_score: float
    
    
@dataclass
class CostMetrics:
    """Cost and efficiency metrics."""
    avg_cost_per_task: Dict[str, float]
    cost_per_successful_task: Dict[str, float]
    query_efficiency: float
    time_efficiency: float
    cost_distribution: Dict[str, List[float]]
    

@dataclass 
class DominanceMetrics:
    """Head-to-head comparison metrics."""
    dominance_score: float
    win_rate: float
    significant_improvements: int
    cost_adjusted_dominance: float
    fairness_validated: bool


@dataclass
class ComprehensiveScore:
    """Complete scoring breakdown for evaluation results."""
    accuracy: AccuracyMetrics
    calibration: CalibrationMetrics
    cost: CostMetrics
    dominance: Optional[DominanceMetrics] = None
    metadata: Dict = None


class ScoringSystem:
    """Comprehensive scoring system for ARC task evaluation."""
    
    def __init__(self, calibration_bins: int = 10):
        self.calibration_bins = calibration_bins
        self.score_cache = {}
    
    def compute_comprehensive_score(
        self, 
        results: List[TaskResult],
        baseline_results: Optional[List[TaskResult]] = None
    ) -> ComprehensiveScore:
        """
        Compute complete scoring metrics for evaluation results.
        
        Args:
            results: Task results to evaluate
            baseline_results: Optional baseline for dominance comparison
            
        Returns:
            ComprehensiveScore with all metrics
        """
        logger.info(f"Computing comprehensive score for {len(results)} tasks")
        
        accuracy_metrics = self.compute_accuracy_metrics(results)
        calibration_metrics = self.compute_calibration_metrics(results)
        cost_metrics = self.compute_cost_metrics(results)
        
        dominance_metrics = None
        if baseline_results:
            dominance_metrics = self.compute_dominance_margin(results, baseline_results)
        
        return ComprehensiveScore(
            accuracy=accuracy_metrics,
            calibration=calibration_metrics,
            cost=cost_metrics,
            dominance=dominance_metrics,
            metadata={
                'total_tasks': len(results),
                'evaluation_timestamp': np.datetime64('now'),
                'scoring_version': '1.0.0'
            }
        )
    
    def compute_accuracy_metrics(self, results: List[TaskResult]) -> AccuracyMetrics:
        """
        Compute task and pattern accuracy metrics.
        
        Args:
            results: List of task results
            
        Returns:
            AccuracyMetrics object
        """
        if not results:
            return AccuracyMetrics(0, 0, 0, 0, [])
        
        total_tasks = len(results)
        successful_tasks = sum(1 for r in results if r.final_success)
        
        # Task-level accuracy
        task_accuracy = successful_tasks / total_tasks
        
        # Pattern accuracy (more granular)
        pattern_accuracy = self._compute_pattern_accuracy(results)
        
        # First attempt accuracy
        first_attempt_successes = sum(
            1 for r in results 
            if r.first_attempt.result == AttemptResult.SUCCESS
        )
        first_attempt_accuracy = first_attempt_successes / total_tasks
        
        # Second attempt accuracy (among tasks that made second attempt)
        second_attempt_tasks = [r for r in results if r.second_attempt]
        second_attempt_successes = sum(
            1 for r in second_attempt_tasks
            if r.second_attempt.result == AttemptResult.SUCCESS
        )
        second_attempt_accuracy = (
            second_attempt_successes / len(second_attempt_tasks) 
            if second_attempt_tasks else 0
        )
        
        # Success rate by attempt number
        success_by_attempt = [first_attempt_accuracy]
        if second_attempt_tasks:
            success_by_attempt.append(second_attempt_accuracy)
        
        return AccuracyMetrics(
            task_accuracy=task_accuracy,
            pattern_accuracy=pattern_accuracy,
            first_attempt_accuracy=first_attempt_accuracy,
            second_attempt_accuracy=second_attempt_accuracy,
            success_rate_by_attempt=success_by_attempt
        )
    
    def compute_calibration_metrics(self, results: List[TaskResult]) -> CalibrationMetrics:
        """
        Compute Expected Calibration Error and related metrics.
        
        Args:
            results: List of task results with confidence scores
            
        Returns:
            CalibrationMetrics object
        """
        predictions = []
        confidences = []
        
        # Extract predictions and confidences from all attempts
        for result in results:
            attempts = [result.first_attempt]
            if result.second_attempt:
                attempts.append(result.second_attempt)
            
            for attempt in attempts:
                if attempt.confidence_score > 0:
                    is_correct = (attempt.result == AttemptResult.SUCCESS)
                    predictions.append(is_correct)
                    confidences.append(attempt.confidence_score)
        
        if not predictions:
            return CalibrationMetrics(0, 0, [], 0)
        
        predictions = np.array(predictions)
        confidences = np.array(confidences)
        
        # Compute ECE
        ece_score, reliability_bins = self._compute_ece(confidences, predictions)
        
        # Max calibration error
        max_calibration_error = max(abs(acc - conf) for conf, acc, _ in reliability_bins)
        
        # Brier score
        brier_score = np.mean((confidences - predictions) ** 2)
        
        return CalibrationMetrics(
            ece_score=ece_score,
            max_calibration_error=max_calibration_error,
            reliability_diagram_bins=reliability_bins,
            brier_score=brier_score
        )
    
    def compute_cost_metrics(self, results: List[TaskResult]) -> CostMetrics:
        """
        Compute cost efficiency and resource utilization metrics.
        
        Args:
            results: List of task results with cost data
            
        Returns:
            CostMetrics object
        """
        if not results:
            return CostMetrics({}, {}, 0, 0, {})
        
        # Extract cost data
        all_costs = defaultdict(list)
        successful_costs = defaultdict(list)
        
        for result in results:
            task_cost = result.total_cost
            
            for metric, value in task_cost.items():
                all_costs[metric].append(value)
                if result.final_success:
                    successful_costs[metric].append(value)
        
        # Average cost per task
        avg_cost_per_task = {
            metric: np.mean(costs) for metric, costs in all_costs.items()
        }
        
        # Cost per successful task
        cost_per_successful_task = {
            metric: np.mean(costs) if costs else 0
            for metric, costs in successful_costs.items()
        }
        
        # Query efficiency (success rate per query)
        total_queries = sum(all_costs.get('total_queries', [0]))
        successful_tasks = sum(1 for r in results if r.final_success)
        query_efficiency = successful_tasks / total_queries if total_queries > 0 else 0
        
        # Time efficiency (success rate per second)
        total_time = sum(all_costs.get('total_time', [0]))
        time_efficiency = successful_tasks / total_time if total_time > 0 else 0
        
        return CostMetrics(
            avg_cost_per_task=avg_cost_per_task,
            cost_per_successful_task=cost_per_successful_task,
            query_efficiency=query_efficiency,
            time_efficiency=time_efficiency,
            cost_distribution=dict(all_costs)
        )
    
    def compute_dominance_margin(
        self, 
        lrm_results: List[TaskResult], 
        llm_results: List[TaskResult]
    ) -> DominanceMetrics:
        """
        Compute dominance margin comparing LRM vs LLM performance.
        
        Args:
            lrm_results: Results from LRM (Language Representation Model)
            llm_results: Results from LLM baseline
            
        Returns:
            DominanceMetrics object
        """
        logger.info("Computing dominance margin between LRM and LLM")
        
        if len(lrm_results) != len(llm_results):
            logger.warning("Result sets have different sizes, aligning by task_id")
            lrm_results, llm_results = self._align_results_by_task_id(lrm_results, llm_results)
        
        # Head-to-head comparison
        lrm_wins = 0
        llm_wins = 0
        ties = 0
        significant_improvements = 0
        
        for lrm_result, llm_result in zip(lrm_results, llm_results):
            lrm_success = lrm_result.final_success
            llm_success = llm_result.final_success
            
            if lrm_success and not llm_success:
                lrm_wins += 1
                # Check if improvement is significant (e.g., better efficiency)
                if self._is_significant_improvement(lrm_result, llm_result):
                    significant_improvements += 1
            elif llm_success and not lrm_success:
                llm_wins += 1
            else:
                ties += 1
        
        total_tasks = len(lrm_results)
        win_rate = lrm_wins / total_tasks if total_tasks > 0 else 0
        
        # Dominance score: (wins - losses) / total
        dominance_score = (lrm_wins - llm_wins) / total_tasks if total_tasks > 0 else 0
        
        # Cost-adjusted dominance
        cost_adjusted_dominance = self._compute_cost_adjusted_dominance(lrm_results, llm_results)
        
        # Fairness validation - check if comparison is fair
        fairness_validated = self._validate_comparison_fairness(lrm_results, llm_results)
        
        return DominanceMetrics(
            dominance_score=dominance_score,
            win_rate=win_rate,
            significant_improvements=significant_improvements,
            cost_adjusted_dominance=cost_adjusted_dominance,
            fairness_validated=fairness_validated
        )
    
    def generate_score_report(self, score: ComprehensiveScore) -> str:
        """Generate human-readable score report."""
        report = []
        report.append("=== ARC Evaluation Score Report ===\n")
        
        # Accuracy section
        acc = score.accuracy
        report.append("ACCURACY METRICS:")
        report.append(f"  Task Accuracy: {acc.task_accuracy:.3f}")
        report.append(f"  Pattern Accuracy: {acc.pattern_accuracy:.3f}")
        report.append(f"  First Attempt Success: {acc.first_attempt_accuracy:.3f}")
        report.append(f"  Second Attempt Success: {acc.second_attempt_accuracy:.3f}")
        report.append("")
        
        # Calibration section
        cal = score.calibration
        report.append("CALIBRATION METRICS:")
        report.append(f"  Expected Calibration Error: {cal.ece_score:.3f}")
        report.append(f"  Max Calibration Error: {cal.max_calibration_error:.3f}")
        report.append(f"  Brier Score: {cal.brier_score:.3f}")
        report.append("")
        
        # Cost section
        cost = score.cost
        report.append("COST METRICS:")
        for metric, value in cost.avg_cost_per_task.items():
            report.append(f"  Average {metric}: {value:.2f}")
        report.append(f"  Query Efficiency: {cost.query_efficiency:.4f}")
        report.append(f"  Time Efficiency: {cost.time_efficiency:.4f}")
        report.append("")
        
        # Dominance section (if available)
        if score.dominance:
            dom = score.dominance
            report.append("DOMINANCE METRICS:")
            report.append(f"  Dominance Score: {dom.dominance_score:.3f}")
            report.append(f"  Win Rate: {dom.win_rate:.3f}")
            report.append(f"  Significant Improvements: {dom.significant_improvements}")
            report.append(f"  Cost-Adjusted Dominance: {dom.cost_adjusted_dominance:.3f}")
            report.append(f"  Fairness Validated: {dom.fairness_validated}")
            report.append("")
        
        return "\n".join(report)
    
    def _compute_pattern_accuracy(self, results: List[TaskResult]) -> float:
        """Compute pattern-level accuracy considering partial solutions."""
        # This could be expanded to analyze specific pattern types
        # For now, use same as task accuracy but could weight by pattern complexity
        successful_tasks = sum(1 for r in results if r.final_success)
        return successful_tasks / len(results) if results else 0
    
    def _compute_ece(
        self, 
        confidences: np.ndarray, 
        predictions: np.ndarray
    ) -> Tuple[float, List[Tuple[float, float, int]]]:
        """Compute Expected Calibration Error."""
        bin_boundaries = np.linspace(0, 1, self.calibration_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        reliability_bins = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find predictions in this confidence bin
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = predictions[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                count_in_bin = in_bin.sum()
                
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                reliability_bins.append((avg_confidence_in_bin, accuracy_in_bin, count_in_bin))
            else:
                reliability_bins.append((0, 0, 0))
        
        return ece, reliability_bins
    
    def _align_results_by_task_id(
        self, 
        results1: List[TaskResult], 
        results2: List[TaskResult]
    ) -> Tuple[List[TaskResult], List[TaskResult]]:
        """Align two result sets by task_id for fair comparison."""
        results1_dict = {r.task_id: r for r in results1}
        results2_dict = {r.task_id: r for r in results2}
        
        # Find common task IDs
        common_task_ids = set(results1_dict.keys()) & set(results2_dict.keys())
        
        aligned_results1 = [results1_dict[task_id] for task_id in common_task_ids]
        aligned_results2 = [results2_dict[task_id] for task_id in common_task_ids]
        
        logger.info(f"Aligned {len(aligned_results1)} tasks for comparison")
        return aligned_results1, aligned_results2
    
    def _is_significant_improvement(
        self, 
        result1: TaskResult, 
        result2: TaskResult
    ) -> bool:
        """Check if result1 represents a significant improvement over result2."""
        # Consider improvement significant if:
        # 1. Solved with fewer attempts
        # 2. Solved with lower cost
        # 3. Higher confidence score
        
        if not result1.final_success or result2.final_success:
            return False
        
        cost1 = result1.total_cost.get('total_tokens', float('inf'))
        cost2 = result2.total_cost.get('total_tokens', float('inf'))
        
        # Significant if cost is 20% lower
        return cost1 < cost2 * 0.8
    
    def _compute_cost_adjusted_dominance(
        self, 
        lrm_results: List[TaskResult], 
        llm_results: List[TaskResult]
    ) -> float:
        """Compute dominance score adjusted for cost efficiency."""
        if not lrm_results or not llm_results:
            return 0
        
        lrm_efficiency = self._compute_efficiency_score(lrm_results)
        llm_efficiency = self._compute_efficiency_score(llm_results)
        
        if llm_efficiency == 0:
            return 1.0 if lrm_efficiency > 0 else 0
        
        return (lrm_efficiency - llm_efficiency) / llm_efficiency
    
    def _compute_efficiency_score(self, results: List[TaskResult]) -> float:
        """Compute efficiency as success rate per unit cost."""
        if not results:
            return 0
        
        successful_tasks = sum(1 for r in results if r.final_success)
        total_cost = sum(r.total_cost.get('total_tokens', 0) for r in results)
        
        return successful_tasks / total_cost if total_cost > 0 else 0
    
    def _validate_comparison_fairness(
        self, 
        results1: List[TaskResult], 
        results2: List[TaskResult]
    ) -> bool:
        """Validate that comparison between two result sets is fair."""
        # Check that both used similar budget constraints
        if not results1 or not results2:
            return False
        
        # Compare average budget usage
        avg_cost1 = np.mean([r.total_cost.get('total_tokens', 0) for r in results1])
        avg_cost2 = np.mean([r.total_cost.get('total_tokens', 0) for r in results2])
        
        # Fair if costs are within 20% of each other
        cost_ratio = abs(avg_cost1 - avg_cost2) / max(avg_cost1, avg_cost2, 1)
        
        return cost_ratio < 0.2