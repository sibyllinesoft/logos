"""
ARC Fairness Controller

Implements fairness controls for ARC evaluation including:
- Budget parity between different approaches (LRM vs LLM)
- AB/BA block pairing for identical task presentations
- Cost meters and resource tracking
- Fairness validation and transparency reporting
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set
from enum import Enum
import numpy as np
from collections import defaultdict
import time

from .task_loader import ARCTask
from .attempt_protocol import BudgetConfig, TaskResult

logger = logging.getLogger(__name__)


class PairingStrategy(Enum):
    """Strategies for task pairing in experiments."""
    AB_BA = "ab_ba"  # Each task presented in both orders
    RANDOMIZED = "randomized"  # Random order assignment
    FIXED = "fixed"  # Fixed presentation order
    INTERLEAVED = "interleaved"  # Alternate between approaches


@dataclass
class ExperimentArm:
    """Represents one arm of a comparative experiment."""
    name: str
    approach: str  # 'lrm' or 'llm' or other identifier
    budget_config: BudgetConfig
    solver_config: Dict = field(default_factory=dict)
    tasks_assigned: List[str] = field(default_factory=list)
    
    
@dataclass
class TaskPair:
    """Represents a paired task presentation."""
    task_id: str
    task: ARCTask
    block_id: str
    presentation_order: List[str]  # Order of approaches for this task
    completed_arms: Set[str] = field(default_factory=set)
    results: Dict[str, TaskResult] = field(default_factory=dict)


@dataclass
class FairnessMetrics:
    """Metrics for evaluating fairness of experimental setup."""
    budget_parity_score: float
    presentation_balance_score: float
    cost_variance_ratio: float
    pairing_completeness: float
    statistical_power: float
    

@dataclass
class FairnessCard:
    """Transparency report for experimental fairness."""
    experiment_id: str
    timestamp: str
    arms: List[ExperimentArm]
    pairing_strategy: PairingStrategy
    total_tasks: int
    completed_pairs: int
    fairness_metrics: FairnessMetrics
    budget_analysis: Dict
    recommendations: List[str]
    warnings: List[str] = field(default_factory=list)


class FairnessController:
    """Controls fairness aspects of ARC evaluation experiments."""
    
    def __init__(self, experiment_id: Optional[str] = None):
        self.experiment_id = experiment_id or str(uuid.uuid4())
        self.arms: Dict[str, ExperimentArm] = {}
        self.task_pairs: List[TaskPair] = []
        self.cost_meters: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.fairness_violations: List[str] = []
        
    def setup_block_pairing(
        self, 
        tasks: Dict[str, ARCTask],
        arms: List[ExperimentArm],
        strategy: PairingStrategy = PairingStrategy.AB_BA
    ) -> List[TaskPair]:
        """
        Set up block pairing for fair task presentation.
        
        Args:
            tasks: Dictionary of tasks to pair
            arms: Experiment arms to compare
            strategy: Pairing strategy to use
            
        Returns:
            List of TaskPair objects for execution
        """
        logger.info(f"Setting up block pairing with {strategy.value} strategy")
        
        self.arms = {arm.name: arm for arm in arms}
        task_pairs = []
        
        if strategy == PairingStrategy.AB_BA:
            task_pairs = self._create_ab_ba_pairs(tasks, arms)
        elif strategy == PairingStrategy.RANDOMIZED:
            task_pairs = self._create_randomized_pairs(tasks, arms)
        elif strategy == PairingStrategy.FIXED:
            task_pairs = self._create_fixed_pairs(tasks, arms)
        elif strategy == PairingStrategy.INTERLEAVED:
            task_pairs = self._create_interleaved_pairs(tasks, arms)
        
        self.task_pairs = task_pairs
        logger.info(f"Created {len(task_pairs)} task pairs")
        
        return task_pairs
    
    def enforce_budget_parity(
        self, 
        lrm_config: BudgetConfig, 
        llm_config: BudgetConfig,
        tolerance: float = 0.1
    ) -> Tuple[BudgetConfig, BudgetConfig]:
        """
        Enforce budget parity between LRM and LLM configurations.
        
        Args:
            lrm_config: Budget configuration for LRM
            llm_config: Budget configuration for LLM
            tolerance: Acceptable relative difference
            
        Returns:
            Tuple of adjusted budget configurations
        """
        logger.info("Enforcing budget parity between configurations")
        
        # Find the most restrictive budget across both configs
        min_tokens = min(
            lrm_config.max_tokens_per_attempt,
            llm_config.max_tokens_per_attempt
        )
        min_queries = min(
            lrm_config.max_queries_per_attempt,
            llm_config.max_queries_per_attempt
        )
        min_time = min(
            lrm_config.max_execution_time,
            llm_config.max_execution_time
        )
        
        # Create balanced configs
        balanced_lrm_config = BudgetConfig(
            max_tokens_per_attempt=min_tokens,
            max_queries_per_attempt=min_queries,
            max_execution_time=min_time,
            total_budget_tokens=lrm_config.total_budget_tokens,
            total_budget_queries=lrm_config.total_budget_queries
        )
        
        balanced_llm_config = BudgetConfig(
            max_tokens_per_attempt=min_tokens,
            max_queries_per_attempt=min_queries,
            max_execution_time=min_time,
            total_budget_tokens=llm_config.total_budget_tokens,
            total_budget_queries=llm_config.total_budget_queries
        )
        
        # Log adjustments
        logger.info(f"Budget parity enforced:")
        logger.info(f"  Tokens per attempt: {min_tokens}")
        logger.info(f"  Queries per attempt: {min_queries}")
        logger.info(f"  Time per attempt: {min_time:.1f}s")
        
        return balanced_lrm_config, balanced_llm_config
    
    def validate_fairness_criteria(self, experiment_setup: Dict) -> Tuple[bool, List[str]]:
        """
        Validate fairness criteria before experiment execution.
        
        Args:
            experiment_setup: Complete experiment configuration
            
        Returns:
            Tuple of (is_valid, list_of_violations)
        """
        violations = []
        
        # Check budget parity
        if not self._check_budget_parity(experiment_setup):
            violations.append("Budget parity not maintained across arms")
        
        # Check task balance
        if not self._check_task_balance(experiment_setup):
            violations.append("Task assignment not balanced across arms")
        
        # Check presentation order balance
        if not self._check_presentation_balance(experiment_setup):
            violations.append("Presentation order not balanced")
        
        # Check sample size adequacy
        if not self._check_sample_size(experiment_setup):
            violations.append("Sample size insufficient for statistical power")
        
        # Check for potential confounders
        confounders = self._identify_confounders(experiment_setup)
        if confounders:
            violations.extend([f"Potential confounder: {c}" for c in confounders])
        
        is_valid = len(violations) == 0
        self.fairness_violations = violations
        
        logger.info(f"Fairness validation: {'PASSED' if is_valid else 'FAILED'}")
        if violations:
            for violation in violations:
                logger.warning(f"  - {violation}")
        
        return is_valid, violations
    
    def update_cost_meter(
        self, 
        arm_name: str, 
        resource_type: str, 
        amount: float
    ):
        """
        Update cost meter for an experiment arm.
        
        Args:
            arm_name: Name of the experiment arm
            resource_type: Type of resource (tokens, queries, time)
            amount: Amount consumed
        """
        self.cost_meters[arm_name][resource_type] += amount
        
        # Check for budget violations
        if arm_name in self.arms:
            arm = self.arms[arm_name]
            config = arm.budget_config
            
            current_usage = self.cost_meters[arm_name]
            
            # Check per-attempt limits (this would be enforced elsewhere)
            # Check total budget limits
            if config.total_budget_tokens and current_usage['tokens'] > config.total_budget_tokens:
                warning = f"Arm {arm_name} exceeded total token budget"
                logger.warning(warning)
                self.fairness_violations.append(warning)
    
    def get_cost_analysis(self) -> Dict:
        """Get detailed cost analysis across all arms."""
        analysis = {
            'per_arm_costs': dict(self.cost_meters),
            'cost_parity_analysis': {},
            'efficiency_metrics': {}
        }
        
        if len(self.cost_meters) < 2:
            return analysis
        
        # Parity analysis
        arm_names = list(self.cost_meters.keys())
        for resource_type in ['tokens', 'queries', 'time']:
            costs = [self.cost_meters[arm][resource_type] for arm in arm_names]
            if max(costs) > 0:
                cv = np.std(costs) / np.mean(costs)  # Coefficient of variation
                analysis['cost_parity_analysis'][resource_type] = {
                    'coefficient_of_variation': cv,
                    'is_fair': cv < 0.2,  # Threshold for fairness
                    'costs_by_arm': dict(zip(arm_names, costs))
                }
        
        # Efficiency metrics (cost per successful task)
        for arm_name in arm_names:
            arm_costs = self.cost_meters[arm_name]
            # This would need task results to compute actual efficiency
            # For now, just track raw costs
            analysis['efficiency_metrics'][arm_name] = arm_costs
        
        return analysis
    
    def generate_fairness_card(self, results: Optional[List[TaskResult]] = None) -> FairnessCard:
        """
        Generate fairness transparency report.
        
        Args:
            results: Optional task results for analysis
            
        Returns:
            FairnessCard with comprehensive fairness analysis
        """
        logger.info("Generating fairness transparency card")
        
        # Calculate fairness metrics
        fairness_metrics = self._calculate_fairness_metrics(results)
        
        # Generate recommendations
        recommendations = self._generate_recommendations()
        
        # Prepare budget analysis
        budget_analysis = self.get_cost_analysis()
        
        fairness_card = FairnessCard(
            experiment_id=self.experiment_id,
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
            arms=list(self.arms.values()),
            pairing_strategy=PairingStrategy.AB_BA,  # Default assumption
            total_tasks=len(self.task_pairs),
            completed_pairs=sum(1 for pair in self.task_pairs if len(pair.completed_arms) > 0),
            fairness_metrics=fairness_metrics,
            budget_analysis=budget_analysis,
            recommendations=recommendations,
            warnings=self.fairness_violations
        )
        
        return fairness_card
    
    def _create_ab_ba_pairs(
        self, 
        tasks: Dict[str, ARCTask], 
        arms: List[ExperimentArm]
    ) -> List[TaskPair]:
        """Create AB/BA paired blocks."""
        pairs = []
        
        # Create blocks for each task
        for i, (task_id, task) in enumerate(tasks.items()):
            block_id = f"block_{i:04d}"
            
            # Alternate AB and BA order
            if i % 2 == 0:
                presentation_order = [arms[0].name, arms[1].name]
            else:
                presentation_order = [arms[1].name, arms[0].name]
            
            pair = TaskPair(
                task_id=task_id,
                task=task,
                block_id=block_id,
                presentation_order=presentation_order
            )
            pairs.append(pair)
        
        return pairs
    
    def _create_randomized_pairs(
        self, 
        tasks: Dict[str, ARCTask], 
        arms: List[ExperimentArm]
    ) -> List[TaskPair]:
        """Create randomized presentation pairs."""
        pairs = []
        arm_names = [arm.name for arm in arms]
        
        for i, (task_id, task) in enumerate(tasks.items()):
            block_id = f"block_{i:04d}"
            
            # Random presentation order
            presentation_order = np.random.permutation(arm_names).tolist()
            
            pair = TaskPair(
                task_id=task_id,
                task=task,
                block_id=block_id,
                presentation_order=presentation_order
            )
            pairs.append(pair)
        
        return pairs
    
    def _create_fixed_pairs(
        self, 
        tasks: Dict[str, ARCTask], 
        arms: List[ExperimentArm]
    ) -> List[TaskPair]:
        """Create fixed order pairs."""
        pairs = []
        presentation_order = [arm.name for arm in arms]
        
        for i, (task_id, task) in enumerate(tasks.items()):
            block_id = f"block_{i:04d}"
            
            pair = TaskPair(
                task_id=task_id,
                task=task,
                block_id=block_id,
                presentation_order=presentation_order
            )
            pairs.append(pair)
        
        return pairs
    
    def _create_interleaved_pairs(
        self, 
        tasks: Dict[str, ARCTask], 
        arms: List[ExperimentArm]
    ) -> List[TaskPair]:
        """Create interleaved presentation pairs."""
        pairs = []
        arm_names = [arm.name for arm in arms]
        
        for i, (task_id, task) in enumerate(tasks.items()):
            block_id = f"block_{i:04d}"
            
            # Cycle through arms
            first_arm = arm_names[i % len(arm_names)]
            remaining_arms = [arm for arm in arm_names if arm != first_arm]
            presentation_order = [first_arm] + remaining_arms
            
            pair = TaskPair(
                task_id=task_id,
                task=task,
                block_id=block_id,
                presentation_order=presentation_order
            )
            pairs.append(pair)
        
        return pairs
    
    def _check_budget_parity(self, experiment_setup: Dict) -> bool:
        """Check if budget parity is maintained."""
        budgets = []
        for arm in self.arms.values():
            budget = arm.budget_config
            budgets.append({
                'tokens': budget.max_tokens_per_attempt,
                'queries': budget.max_queries_per_attempt,
                'time': budget.max_execution_time
            })
        
        # Check if all budgets are equal
        if len(budgets) < 2:
            return True
        
        first_budget = budgets[0]
        for budget in budgets[1:]:
            for resource, value in budget.items():
                if abs(value - first_budget[resource]) / max(value, first_budget[resource]) > 0.1:
                    return False
        
        return True
    
    def _check_task_balance(self, experiment_setup: Dict) -> bool:
        """Check if tasks are balanced across arms."""
        if not self.task_pairs:
            return False
        
        # Each task should be assigned to all arms
        tasks_per_arm = defaultdict(set)
        for pair in self.task_pairs:
            for arm_name in pair.presentation_order:
                tasks_per_arm[arm_name].add(pair.task_id)
        
        # Check if all arms have the same tasks
        task_sets = list(tasks_per_arm.values())
        return all(task_set == task_sets[0] for task_set in task_sets)
    
    def _check_presentation_balance(self, experiment_setup: Dict) -> bool:
        """Check if presentation order is balanced."""
        if not self.task_pairs or len(self.arms) != 2:
            return True
        
        # Count AB vs BA presentations
        arm_names = list(self.arms.keys())
        ab_count = 0
        ba_count = 0
        
        for pair in self.task_pairs:
            if pair.presentation_order[0] == arm_names[0]:
                ab_count += 1
            else:
                ba_count += 1
        
        # Should be roughly balanced
        total = ab_count + ba_count
        return abs(ab_count - ba_count) / total < 0.2
    
    def _check_sample_size(self, experiment_setup: Dict) -> bool:
        """Check if sample size is adequate for statistical power."""
        # Basic check: at least 30 tasks per arm for decent power
        min_sample_size = 30
        return len(self.task_pairs) >= min_sample_size
    
    def _identify_confounders(self, experiment_setup: Dict) -> List[str]:
        """Identify potential confounding factors."""
        confounders = []
        
        # Check for systematic differences in task characteristics
        # This would require more detailed task analysis
        
        # Check for time-based confounders
        if len(self.arms) > 1:
            # If presentation is always in the same order, timing could be a confounder
            confounders.append("Presentation timing may introduce bias")
        
        return confounders
    
    def _calculate_fairness_metrics(self, results: Optional[List[TaskResult]]) -> FairnessMetrics:
        """Calculate comprehensive fairness metrics."""
        # Budget parity score
        cost_analysis = self.get_cost_analysis()
        budget_parity_score = 1.0
        if 'cost_parity_analysis' in cost_analysis:
            cvs = [
                analysis.get('coefficient_of_variation', 0)
                for analysis in cost_analysis['cost_parity_analysis'].values()
            ]
            if cvs:
                budget_parity_score = max(0, 1 - np.mean(cvs))
        
        # Presentation balance score
        presentation_balance_score = 1.0  # Would compute from presentation order analysis
        
        # Cost variance ratio
        cost_variance_ratio = 0.1  # Placeholder
        
        # Pairing completeness
        completed_pairs = sum(1 for pair in self.task_pairs if len(pair.completed_arms) > 0)
        pairing_completeness = completed_pairs / len(self.task_pairs) if self.task_pairs else 0
        
        # Statistical power estimate
        statistical_power = min(1.0, len(self.task_pairs) / 50)  # Rough estimate
        
        return FairnessMetrics(
            budget_parity_score=budget_parity_score,
            presentation_balance_score=presentation_balance_score,
            cost_variance_ratio=cost_variance_ratio,
            pairing_completeness=pairing_completeness,
            statistical_power=statistical_power
        )
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations for improving fairness."""
        recommendations = []
        
        if self.fairness_violations:
            recommendations.append("Address identified fairness violations before proceeding")
        
        if len(self.task_pairs) < 50:
            recommendations.append("Consider increasing sample size for better statistical power")
        
        if len(self.arms) > 2:
            recommendations.append("Multi-arm experiments may require more sophisticated balancing")
        
        recommendations.append("Validate results with independent holdout set")
        recommendations.append("Report complete experimental methodology for reproducibility")
        
        return recommendations