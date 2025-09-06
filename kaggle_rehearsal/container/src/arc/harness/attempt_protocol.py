"""
ARC Attempt Protocol

Implements the two-attempt protocol for ARC task solving:
1. First attempt uses MAP (Most A Posterior) program
2. Second attempt uses next-best rank-stable program

Includes budget tracking and validation to ensure fair evaluation.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import numpy as np

from .task_loader import ARCTask

logger = logging.getLogger(__name__)


class AttemptResult(Enum):
    """Result status for individual attempts."""
    SUCCESS = "success"
    FAILURE = "failure" 
    TIMEOUT = "timeout"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"


@dataclass
class AttemptData:
    """Data from a single attempt on an ARC task."""
    attempt_number: int
    task_id: str
    method: str  # 'map_program' or 'rank_stable'
    result: AttemptResult
    predicted_output: Optional[np.ndarray] = None
    confidence_score: float = 0.0
    execution_time: float = 0.0
    tokens_used: int = 0
    queries_made: int = 0
    reasoning_trace: List[str] = field(default_factory=list)
    program_code: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class TaskResult:
    """Complete result for both attempts on a single task."""
    task_id: str
    task: ARCTask
    first_attempt: AttemptData
    second_attempt: Optional[AttemptData] = None
    final_success: bool = False
    total_cost: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    @property
    def attempts_made(self) -> int:
        """Number of attempts actually made."""
        return 1 if self.second_attempt is None else 2
    
    @property
    def succeeded_on_attempt(self) -> Optional[int]:
        """Which attempt succeeded, if any."""
        if self.first_attempt.result == AttemptResult.SUCCESS:
            return 1
        elif self.second_attempt and self.second_attempt.result == AttemptResult.SUCCESS:
            return 2
        return None


@dataclass
class BudgetConfig:
    """Configuration for attempt budgets."""
    max_tokens_per_attempt: int = 10000
    max_queries_per_attempt: int = 50
    max_execution_time: float = 30.0  # seconds
    total_budget_tokens: Optional[int] = None
    total_budget_queries: Optional[int] = None


class AttemptProtocol:
    """Manages the two-attempt protocol for ARC task evaluation."""
    
    def __init__(self, budget_config: Optional[BudgetConfig] = None):
        self.budget_config = budget_config or BudgetConfig()
        self.results_history: List[TaskResult] = []
        self.current_budget_usage = {
            'tokens': 0,
            'queries': 0,
            'time': 0.0
        }
    
    def execute_two_attempt_protocol(
        self, 
        task: ARCTask, 
        solver: Any,
        enable_second_attempt: bool = True
    ) -> TaskResult:
        """
        Execute the complete two-attempt protocol on a task.
        
        Args:
            task: ARC task to solve
            solver: Solver instance with required interface
            enable_second_attempt: Whether to make second attempt if first fails
            
        Returns:
            TaskResult with attempt data and final outcome
        """
        logger.info(f"Starting two-attempt protocol for task {task.task_id}")
        
        # Initialize result tracking
        result = TaskResult(task_id=task.task_id, task=task, first_attempt=None)
        
        # First attempt: MAP program
        try:
            result.first_attempt = self.make_first_attempt(task, solver)
            
            # Check if first attempt succeeded
            if result.first_attempt.result == AttemptResult.SUCCESS:
                result.final_success = True
                result.total_cost = self._calculate_total_cost([result.first_attempt])
                logger.info(f"Task {task.task_id} solved on first attempt")
                
            elif enable_second_attempt and self._should_make_second_attempt(result.first_attempt):
                # Second attempt: rank-stable fallback
                result.second_attempt = self.make_second_attempt(task, solver, result.first_attempt)
                
                if result.second_attempt.result == AttemptResult.SUCCESS:
                    result.final_success = True
                    
                result.total_cost = self._calculate_total_cost([
                    result.first_attempt, 
                    result.second_attempt
                ])
                
                logger.info(f"Task {task.task_id} completed after {result.attempts_made} attempts")
            else:
                logger.info(f"Task {task.task_id} failed, second attempt skipped")
                result.total_cost = self._calculate_total_cost([result.first_attempt])
                
        except Exception as e:
            logger.error(f"Error in two-attempt protocol for task {task.task_id}: {e}")
            if result.first_attempt is None:
                result.first_attempt = AttemptData(
                    attempt_number=1,
                    task_id=task.task_id,
                    method="map_program",
                    result=AttemptResult.ERROR,
                    metadata={'error': str(e)}
                )
        
        # Update tracking
        self.results_history.append(result)
        self._update_budget_usage(result)
        
        return result
    
    def make_first_attempt(self, task: ARCTask, solver: Any) -> AttemptData:
        """
        Make first attempt using MAP program approach.
        
        Args:
            task: ARC task to solve
            solver: Solver instance
            
        Returns:
            AttemptData for first attempt
        """
        logger.debug(f"First attempt (MAP) on task {task.task_id}")
        
        attempt = AttemptData(
            attempt_number=1,
            task_id=task.task_id,
            method="map_program"
        )
        
        start_time = time.time()
        
        try:
            # Set up budget constraints for this attempt
            solver_config = self._create_solver_config_with_budget(1)
            
            # Execute MAP program approach
            result = solver.solve_with_map_program(
                task=task,
                config=solver_config
            )
            
            attempt.execution_time = time.time() - start_time
            
            # Extract results based on solver interface
            attempt.predicted_output = result.get('prediction')
            attempt.confidence_score = result.get('confidence', 0.0)
            attempt.tokens_used = result.get('tokens_used', 0)
            attempt.queries_made = result.get('queries_made', 0)
            attempt.reasoning_trace = result.get('reasoning_trace', [])
            attempt.program_code = result.get('program_code')
            
            # Validate prediction against ground truth
            if self._validate_prediction(attempt.predicted_output, task.test_outputs[0]):
                attempt.result = AttemptResult.SUCCESS
            else:
                attempt.result = AttemptResult.FAILURE
            
            # Check budget compliance
            if not self.validate_attempt_budget(attempt):
                attempt.result = AttemptResult.BUDGET_EXCEEDED
                
        except TimeoutError:
            attempt.result = AttemptResult.TIMEOUT
            attempt.execution_time = time.time() - start_time
        except Exception as e:
            attempt.result = AttemptResult.ERROR
            attempt.execution_time = time.time() - start_time
            attempt.metadata['error'] = str(e)
            logger.error(f"Error in first attempt: {e}")
        
        logger.debug(f"First attempt result: {attempt.result.value}")
        return attempt
    
    def make_second_attempt(
        self, 
        task: ARCTask, 
        solver: Any, 
        first_result: AttemptData
    ) -> AttemptData:
        """
        Make second attempt using rank-stable approach.
        
        Args:
            task: ARC task to solve
            solver: Solver instance
            first_result: Data from first attempt for context
            
        Returns:
            AttemptData for second attempt
        """
        logger.debug(f"Second attempt (rank-stable) on task {task.task_id}")
        
        attempt = AttemptData(
            attempt_number=2,
            task_id=task.task_id,
            method="rank_stable"
        )
        
        start_time = time.time()
        
        try:
            # Set up budget constraints for second attempt
            solver_config = self._create_solver_config_with_budget(2)
            
            # Include first attempt context
            solver_config['first_attempt_context'] = {
                'program_code': first_result.program_code,
                'reasoning_trace': first_result.reasoning_trace,
                'failure_reason': first_result.result.value
            }
            
            # Execute rank-stable approach  
            result = solver.solve_with_rank_stable(
                task=task,
                config=solver_config
            )
            
            attempt.execution_time = time.time() - start_time
            
            # Extract results
            attempt.predicted_output = result.get('prediction')
            attempt.confidence_score = result.get('confidence', 0.0)
            attempt.tokens_used = result.get('tokens_used', 0)
            attempt.queries_made = result.get('queries_made', 0) 
            attempt.reasoning_trace = result.get('reasoning_trace', [])
            attempt.program_code = result.get('program_code')
            
            # Validate prediction
            if self._validate_prediction(attempt.predicted_output, task.test_outputs[0]):
                attempt.result = AttemptResult.SUCCESS
            else:
                attempt.result = AttemptResult.FAILURE
            
            # Check budget compliance
            if not self.validate_attempt_budget(attempt):
                attempt.result = AttemptResult.BUDGET_EXCEEDED
                
        except TimeoutError:
            attempt.result = AttemptResult.TIMEOUT
            attempt.execution_time = time.time() - start_time
        except Exception as e:
            attempt.result = AttemptResult.ERROR
            attempt.execution_time = time.time() - start_time
            attempt.metadata['error'] = str(e)
            logger.error(f"Error in second attempt: {e}")
        
        logger.debug(f"Second attempt result: {attempt.result.value}")
        return attempt
    
    def validate_attempt_budget(self, attempt_data: AttemptData) -> bool:
        """
        Validate that attempt stayed within budget constraints.
        
        Args:
            attempt_data: Attempt data to validate
            
        Returns:
            True if within budget, False otherwise
        """
        config = self.budget_config
        
        # Check per-attempt limits
        if attempt_data.tokens_used > config.max_tokens_per_attempt:
            logger.warning(f"Attempt exceeded token budget: {attempt_data.tokens_used} > {config.max_tokens_per_attempt}")
            return False
            
        if attempt_data.queries_made > config.max_queries_per_attempt:
            logger.warning(f"Attempt exceeded query budget: {attempt_data.queries_made} > {config.max_queries_per_attempt}")
            return False
            
        if attempt_data.execution_time > config.max_execution_time:
            logger.warning(f"Attempt exceeded time budget: {attempt_data.execution_time:.2f} > {config.max_execution_time}")
            return False
        
        # Check total budget limits if specified
        if config.total_budget_tokens and self.current_budget_usage['tokens'] + attempt_data.tokens_used > config.total_budget_tokens:
            logger.warning("Attempt would exceed total token budget")
            return False
            
        if config.total_budget_queries and self.current_budget_usage['queries'] + attempt_data.queries_made > config.total_budget_queries:
            logger.warning("Attempt would exceed total query budget")
            return False
        
        return True
    
    def get_protocol_statistics(self) -> Dict:
        """Get statistics about protocol execution across all tasks."""
        if not self.results_history:
            return {}
        
        total_tasks = len(self.results_history)
        successful_tasks = sum(1 for r in self.results_history if r.final_success)
        
        first_attempt_successes = sum(
            1 for r in self.results_history 
            if r.first_attempt.result == AttemptResult.SUCCESS
        )
        
        second_attempt_successes = sum(
            1 for r in self.results_history 
            if r.second_attempt and r.second_attempt.result == AttemptResult.SUCCESS
        )
        
        avg_attempts = np.mean([r.attempts_made for r in self.results_history])
        
        return {
            'total_tasks': total_tasks,
            'successful_tasks': successful_tasks,
            'success_rate': successful_tasks / total_tasks,
            'first_attempt_success_rate': first_attempt_successes / total_tasks,
            'second_attempt_success_rate': second_attempt_successes / total_tasks if total_tasks > 0 else 0,
            'average_attempts_per_task': avg_attempts,
            'total_budget_usage': dict(self.current_budget_usage)
        }
    
    def reset_statistics(self):
        """Reset all tracking statistics."""
        self.results_history = []
        self.current_budget_usage = {'tokens': 0, 'queries': 0, 'time': 0.0}
    
    def _should_make_second_attempt(self, first_attempt: AttemptData) -> bool:
        """Determine if second attempt should be made based on first attempt result."""
        # Make second attempt if first failed but didn't exceed budget or timeout
        return first_attempt.result in [AttemptResult.FAILURE]
    
    def _validate_prediction(self, prediction: Optional[np.ndarray], ground_truth: np.ndarray) -> bool:
        """Validate prediction against ground truth."""
        if prediction is None:
            return False
        
        try:
            # Ensure same shape
            if prediction.shape != ground_truth.shape:
                return False
            
            # Check element-wise equality
            return np.array_equal(prediction, ground_truth)
            
        except Exception:
            return False
    
    def _create_solver_config_with_budget(self, attempt_number: int) -> Dict:
        """Create solver configuration with budget constraints."""
        config = self.budget_config
        
        return {
            'max_tokens': config.max_tokens_per_attempt,
            'max_queries': config.max_queries_per_attempt,
            'max_time': config.max_execution_time,
            'attempt_number': attempt_number
        }
    
    def _calculate_total_cost(self, attempts: List[AttemptData]) -> Dict[str, float]:
        """Calculate total cost across all attempts."""
        return {
            'total_tokens': sum(a.tokens_used for a in attempts if a),
            'total_queries': sum(a.queries_made for a in attempts if a),
            'total_time': sum(a.execution_time for a in attempts if a),
            'average_confidence': np.mean([a.confidence_score for a in attempts if a])
        }
    
    def _update_budget_usage(self, result: TaskResult):
        """Update global budget usage tracking."""
        attempts = [result.first_attempt]
        if result.second_attempt:
            attempts.append(result.second_attempt)
        
        for attempt in attempts:
            if attempt:
                self.current_budget_usage['tokens'] += attempt.tokens_used
                self.current_budget_usage['queries'] += attempt.queries_made
                self.current_budget_usage['time'] += attempt.execution_time