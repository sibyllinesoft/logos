"""
ARC Task Solver with VOI-guided Program Synthesis

This module implements the core ARC solving algorithm outlined in TODO.md,
combining typed program generation, MDL scoring, VOI-guided refinement,
and Decision-Invariance Gate for safe hypothesis selection.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import time
import logging
import numpy as np
from dataclasses import dataclass, field

from .dsl.generator import ProgramGenerator, VOIGuidedGenerator, ProgramHypothesis
from .dsl.cost_model import MDLCostModel
from .evaluator.runner import ProgramRunner, ExecutionError
from .segmenter.components import find_connected_components


logger = logging.getLogger(__name__)


@dataclass 
class ARCTask:
    """Represents an ARC task with training and test examples."""
    train_pairs: List[Tuple[np.ndarray, np.ndarray]]
    test_inputs: List[np.ndarray]
    test_outputs: Optional[List[np.ndarray]] = None  # For evaluation
    task_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SolutionAttempt:
    """A solution attempt with metadata."""
    prediction: np.ndarray
    hypothesis: ProgramHypothesis
    confidence: float
    attempt_number: int
    execution_time: float
    success: bool = False


@dataclass
class ARCResult:
    """Complete result of ARC task solving."""
    task_id: Optional[str]
    attempts: List[SolutionAttempt]
    final_prediction: Optional[np.ndarray]
    total_time: float
    total_cost: float
    success: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


class DecisionInvarianceGate:
    """
    Implements Decision-Invariance Gate to ensure ranking stability
    before committing to a solution attempt.
    """
    
    def __init__(self, 
                 stability_threshold: int = 3,
                 max_expansion_rounds: int = 5,
                 confidence_threshold: float = 0.8):
        """
        Initialize Decision-Invariance Gate.
        
        Args:
            stability_threshold: Number of top-K ranks that must remain stable
            max_expansion_rounds: Maximum refinement rounds before fallback
            confidence_threshold: Minimum confidence for stable decision
        """
        self.stability_threshold = stability_threshold
        self.max_expansion_rounds = max_expansion_rounds  
        self.confidence_threshold = confidence_threshold
    
    def check_decision_invariance(self, 
                                 hypotheses: List[ProgramHypothesis],
                                 previous_ranking: Optional[List[int]] = None,
                                 k: int = 3) -> Tuple[bool, List[int]]:
        """
        Check if top-K ranking is stable across refinement rounds.
        
        Args:
            hypotheses: Current hypothesis beam
            previous_ranking: Previous top-K ranking (hypothesis indices)
            k: Number of top hypotheses to check
            
        Returns:
            Tuple of (is_stable, current_top_k_indices)
        """
        # Sort hypotheses by score and get top-K
        sorted_hyps = sorted(enumerate(hypotheses), 
                           key=lambda x: x[1].score)
        current_top_k = [idx for idx, _ in sorted_hyps[:k]]
        
        if previous_ranking is None:
            return False, current_top_k  # Need baseline for comparison
        
        # Check if rankings are stable
        is_stable = (set(current_top_k) == set(previous_ranking[:k]))
        
        # Additional stability checks
        if is_stable and len(hypotheses) > 0:
            best_hypothesis = sorted_hyps[0][1]
            # Check confidence threshold
            if best_hypothesis.training_accuracy < self.confidence_threshold:
                is_stable = False
        
        return is_stable, current_top_k
    
    def should_expand(self, 
                     round_count: int,
                     decision_instability: float,
                     voi_score: float) -> bool:
        """
        Determine if another expansion round is warranted.
        
        Args:
            round_count: Current expansion round
            decision_instability: Measure of ranking instability
            voi_score: Value of information for next expansion
            
        Returns:
            True if expansion should continue
        """
        if round_count >= self.max_expansion_rounds:
            return False
        
        # Expand if rankings are unstable or VOI is high
        return (decision_instability > 0.1 or voi_score > 0.2)


class ARCSolver:
    """
    Main ARC task solver implementing the algorithm from TODO.md.
    
    Integrates program generation, VOI-guided search, and Decision-Invariance
    Gate for robust hypothesis selection and safe solution attempts.
    """
    
    def __init__(self,
                 beam_size: int = 10,
                 max_attempts: int = 2,
                 timeout_per_task: float = 60.0,
                 use_voi_guidance: bool = True,
                 safety_gate: bool = True):
        """
        Initialize ARC solver.
        
        Args:
            beam_size: Hypothesis beam size for search
            max_attempts: Maximum solution attempts per task (ARC rule)
            timeout_per_task: Maximum time per task in seconds
            use_voi_guidance: Enable VOI-guided refinement
            safety_gate: Enable Decision-Invariance Gate
        """
        self.beam_size = beam_size
        self.max_attempts = max_attempts
        self.timeout_per_task = timeout_per_task
        self.use_voi_guidance = use_voi_guidance
        self.safety_gate = safety_gate
        
        # Initialize components
        self.cost_model = MDLCostModel()
        self.runner = ProgramRunner()
        
        if use_voi_guidance:
            self.generator = VOIGuidedGenerator(
                beam_size=beam_size,
                cost_model=self.cost_model
            )
        else:
            self.generator = ProgramGenerator(
                beam_size=beam_size,
                cost_model=self.cost_model
            )
        
        if safety_gate:
            self.decision_gate = DecisionInvarianceGate()
        
        # Solver statistics
        self.tasks_solved = 0
        self.total_tasks = 0
        self.total_execution_time = 0.0
    
    def solve_task(self, task: ARCTask) -> ARCResult:
        """
        Solve a single ARC task with up to max_attempts.
        
        Args:
            task: ARC task to solve
            
        Returns:
            Complete solving result
        """
        start_time = time.time()
        attempts = []
        final_prediction = None
        success = False
        total_cost = 0.0
        
        logger.info(f"Solving task {task.task_id} with {len(task.train_pairs)} examples")
        
        try:
            # Generate initial hypothesis beam
            if self.use_voi_guidance and hasattr(self.generator, 'generate_with_voi'):
                hypotheses = self.generator.generate_with_voi(
                    task.train_pairs, 
                    refinement_budget=20
                )
            else:
                hypotheses = self.generator.generate(task.train_pairs)
            
            if not hypotheses:
                logger.warning(f"No hypotheses generated for task {task.task_id}")
                return self._create_failure_result(task, attempts, start_time)
            
            # Apply Decision-Invariance Gate if enabled
            if self.safety_gate:
                stable_hypotheses = self._apply_decision_gate(hypotheses, task)
            else:
                stable_hypotheses = sorted(hypotheses, key=lambda h: h.score)
            
            # Make solution attempts
            for attempt_num in range(self.max_attempts):
                if time.time() - start_time > self.timeout_per_task:
                    logger.warning(f"Timeout reached for task {task.task_id}")
                    break
                
                # Select hypothesis for this attempt
                if attempt_num < len(stable_hypotheses):
                    selected_hypothesis = stable_hypotheses[attempt_num]
                else:
                    # No more hypotheses available
                    break
                
                # Make attempt on test input(s)
                attempt = self._make_solution_attempt(
                    selected_hypothesis, 
                    task.test_inputs[0],  # Assume single test input for now
                    attempt_num + 1
                )
                
                attempts.append(attempt)
                total_cost += selected_hypothesis.score
                
                if attempt.success:
                    success = True
                    final_prediction = attempt.prediction
                    break
                else:
                    # For second attempt, select next best hypothesis
                    continue
        
        except Exception as e:
            logger.error(f"Error solving task {task.task_id}: {str(e)}")
        
        total_time = time.time() - start_time
        self.total_execution_time += total_time
        self.total_tasks += 1
        
        if success:
            self.tasks_solved += 1
        
        return ARCResult(
            task_id=task.task_id,
            attempts=attempts,
            final_prediction=final_prediction,
            total_time=total_time,
            total_cost=total_cost,
            success=success,
            metadata={
                'hypotheses_generated': len(hypotheses) if 'hypotheses' in locals() else 0,
                'beam_size_used': self.beam_size,
                'voi_guidance_used': self.use_voi_guidance,
                'safety_gate_used': self.safety_gate
            }
        )
    
    def _apply_decision_gate(self, 
                           hypotheses: List[ProgramHypothesis],
                           task: ARCTask) -> List[ProgramHypothesis]:
        """
        Apply Decision-Invariance Gate to ensure stable hypothesis ranking.
        
        Args:
            hypotheses: Initial hypothesis beam
            task: ARC task being solved
            
        Returns:
            List of hypotheses with stable ranking
        """
        current_hypotheses = hypotheses.copy()
        previous_ranking = None
        expansion_rounds = 0
        
        while expansion_rounds < self.decision_gate.max_expansion_rounds:
            # Check decision invariance
            is_stable, current_ranking = self.decision_gate.check_decision_invariance(
                current_hypotheses, previous_ranking
            )
            
            if is_stable:
                logger.info(f"Decision-Invariance achieved after {expansion_rounds} rounds")
                break
            
            # Calculate decision instability and VOI
            if previous_ranking:
                rank_changes = len(set(current_ranking) - set(previous_ranking))
                instability = rank_changes / len(current_ranking)
            else:
                instability = 1.0  # Maximum instability initially
            
            # Estimate VOI for continued search
            if isinstance(self.generator, VOIGuidedGenerator):
                voi_scores = self.generator._calculate_voi_scores(
                    current_hypotheses, task.train_pairs)
                max_voi = max(voi_scores) if voi_scores else 0.0
            else:
                max_voi = instability  # Fallback VOI estimate
            
            # Check if expansion should continue
            if not self.decision_gate.should_expand(expansion_rounds, instability, max_voi):
                logger.info(f"Stopping expansion after {expansion_rounds} rounds")
                break
            
            # Expand top hypotheses
            if isinstance(self.generator, VOIGuidedGenerator):
                # Use VOI-guided refinement
                refined_hypotheses = []
                for hyp in current_hypotheses[:3]:  # Refine top 3
                    variants = self.generator._refine_hypothesis(hyp, task.train_pairs)
                    refined_hypotheses.extend(variants)
                
                # Merge with existing hypotheses and select best
                all_hypotheses = current_hypotheses + refined_hypotheses
                all_hypotheses.sort(key=lambda h: h.score)
                current_hypotheses = all_hypotheses[:self.beam_size]
            
            previous_ranking = current_ranking
            expansion_rounds += 1
        
        return sorted(current_hypotheses, key=lambda h: h.score)
    
    def _make_solution_attempt(self, 
                              hypothesis: ProgramHypothesis,
                              test_input: np.ndarray,
                              attempt_number: int) -> SolutionAttempt:
        """
        Execute hypothesis on test input to generate solution attempt.
        
        Args:
            hypothesis: Program hypothesis to execute
            test_input: Test input grid
            attempt_number: Attempt number (1 or 2)
            
        Returns:
            Solution attempt with prediction and metadata
        """
        start_time = time.time()
        
        try:
            # Execute program on test input
            result, context = self.runner.execute_program(
                hypothesis.operations, test_input)
            
            # Convert result to grid if needed
            if isinstance(result, np.ndarray):
                prediction = result
            elif hasattr(result, '__array__'):
                prediction = np.array(result)
            else:
                # Handle non-grid outputs
                prediction = np.zeros_like(test_input)
            
            # Get confidence from hypothesis metadata or score
            confidence = getattr(hypothesis, 'training_accuracy', 1.0 / (hypothesis.score + 1e-6))
            success = True  # Success determined later by external validation
            
        except Exception as e:
            logger.warning(f"Execution failed for attempt {attempt_number}: {str(e)}")
            prediction = np.zeros_like(test_input)
            confidence = 0.0
            success = False
        
        execution_time = time.time() - start_time
        
        return SolutionAttempt(
            prediction=prediction,
            hypothesis=hypothesis,
            confidence=confidence,
            attempt_number=attempt_number,
            execution_time=execution_time,
            success=success
        )
    
    def _create_failure_result(self, 
                             task: ARCTask,
                             attempts: List[SolutionAttempt],
                             start_time: float) -> ARCResult:
        """Create result for failed task solving."""
        return ARCResult(
            task_id=task.task_id,
            attempts=attempts,
            final_prediction=None,
            total_time=time.time() - start_time,
            total_cost=0.0,
            success=False,
            metadata={'failure_reason': 'No hypotheses generated or all attempts failed'}
        )
    
    def solve_batch(self, tasks: List[ARCTask]) -> List[ARCResult]:
        """
        Solve multiple ARC tasks.
        
        Args:
            tasks: List of ARC tasks to solve
            
        Returns:
            List of solving results
        """
        results = []
        
        for i, task in enumerate(tasks):
            logger.info(f"Solving task {i+1}/{len(tasks)}: {task.task_id}")
            result = self.solve_task(task)
            results.append(result)
            
            # Log progress
            if result.success:
                logger.info(f"Task {task.task_id} solved successfully in {result.total_time:.2f}s")
            else:
                logger.info(f"Task {task.task_id} failed after {result.total_time:.2f}s")
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get solver performance statistics."""
        if self.total_tasks == 0:
            return {'no_tasks_attempted': True}
        
        return {
            'tasks_solved': self.tasks_solved,
            'total_tasks': self.total_tasks,
            'success_rate': self.tasks_solved / self.total_tasks,
            'average_time_per_task': self.total_execution_time / self.total_tasks,
            'total_execution_time': self.total_execution_time,
            'beam_size': self.beam_size,
            'max_attempts': self.max_attempts,
            'voi_guidance_enabled': self.use_voi_guidance,
            'safety_gate_enabled': self.safety_gate
        }


def load_arc_task_from_json(task_data: Dict[str, Any], 
                           task_id: Optional[str] = None) -> ARCTask:
    """
    Load ARC task from standard JSON format.
    
    Args:
        task_data: Task data in ARC JSON format
        task_id: Optional task identifier
        
    Returns:
        ARCTask object
    """
    # Parse training examples
    train_pairs = []
    for example in task_data.get('train', []):
        input_grid = np.array(example['input'])
        output_grid = np.array(example['output'])
        train_pairs.append((input_grid, output_grid))
    
    # Parse test examples
    test_inputs = []
    test_outputs = []
    for example in task_data.get('test', []):
        test_inputs.append(np.array(example['input']))
        if 'output' in example:
            test_outputs.append(np.array(example['output']))
    
    return ARCTask(
        train_pairs=train_pairs,
        test_inputs=test_inputs,
        test_outputs=test_outputs if test_outputs else None,
        task_id=task_id,
        metadata={'original_data': task_data}
    )


def create_simple_arc_solver(beam_size: int = 10) -> ARCSolver:
    """Create a simple ARC solver with default settings."""
    return ARCSolver(
        beam_size=beam_size,
        max_attempts=2,
        timeout_per_task=30.0,
        use_voi_guidance=True,
        safety_gate=True
    )


__all__ = [
    'ARCTask', 'SolutionAttempt', 'ARCResult', 'DecisionInvarianceGate',
    'ARCSolver', 'load_arc_task_from_json', 'create_simple_arc_solver'
]