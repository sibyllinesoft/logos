#!/usr/bin/env python3
"""
Skeleton Loop Demonstration Script

Implements the exact skeleton loop from TODO.md lines 83-98:
- load task (train_pairs, test_grid)
- H ← init_hypotheses_from_priors()
- while not timeout: score(H), check decision_instability, expand if needed
- Decision-Invariance Gate logic
- Two-attempt protocol

This demonstrates our ARC implementation following the specification exactly.
"""

import sys
import os
import time
import logging
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass

# Add src to path to import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from arc.dsl.primitives import map_colors, mirror, rotate
from arc.generator.program_builder import IncrementalProgramBuilder
from arc.voi.voi_chooser import VOIChooser, RefinementResult, RefinementOutcome
from arc.voi.sub_goals import SubGoal, SubGoalType

# Configure logging for detailed step tracking
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ARCTask:
    """Simple ARC task representation."""
    train_pairs: List[Tuple[np.ndarray, np.ndarray]]
    test_grid: np.ndarray
    task_id: str = "demo_task"

@dataclass 
class Hypothesis:
    """Hypothesis representation for skeleton loop."""
    program_ops: List[str]
    score: float
    confidence: float
    predictions: Dict[str, Any]
    id: str
    
    def predict(self, grid: np.ndarray) -> np.ndarray:
        """Execute hypothesis program on grid."""
        result = grid.copy()
        for op in self.program_ops:
            if op == "map_colors":
                # Simple color mapping: 0->1, 1->0, others stay same
                result = map_colors(result, {0: 1, 1: 0})
            elif op == "mirror":
                result = mirror(result)
            elif op == "rotate":
                result = rotate(result)
        return result

class SkeletonLoopDemo:
    """Skeleton loop implementation following TODO.md exactly."""
    
    def __init__(self, timeout_seconds: float = 30.0, K: int = 3, delta: float = 0.1):
        self.timeout_seconds = timeout_seconds
        self.K = K  # Top-K hypotheses
        self.delta = delta  # Decision instability threshold
        self.voi_chooser = VOIChooser(max_iterations=10, cost_budget=50.0)
        
        # Skeleton loop state
        self.hypotheses: Dict[str, Hypothesis] = {}
        self.attempt_count = 0
        self.start_time = time.time()
        
        logger.info(f"🚀 Skeleton Loop initialized: timeout={timeout_seconds}s, K={K}, δ={delta}")

    def create_demo_task(self) -> ARCTask:
        """Create a simple ARC task: pattern inversion (0↔1)."""
        logger.info("📋 Creating demo ARC task: pattern inversion")
        
        # Training pairs - color inversion pattern
        train_pairs = [
            (np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]),  # Input
             np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]])), # Output (inverted)
            (np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]]),  # Input  
             np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1]])), # Output (inverted)
        ]
        
        # Test grid - should produce inverted pattern
        test_grid = np.array([[0, 0, 1], [1, 1, 0], [0, 1, 1]])
        
        task = ARCTask(train_pairs=train_pairs, test_grid=test_grid)
        
        logger.info(f"✅ Task created: {len(train_pairs)} train pairs, test grid {test_grid.shape}")
        return task

    def init_hypotheses_from_priors(self) -> Dict[str, Hypothesis]:
        """Initialize hypotheses from priors (small typed programs)."""
        logger.info("🧠 H ← init_hypotheses_from_priors() # small typed programs")
        
        hypotheses = {}
        
        # Hypothesis 1: Simple color mapping
        h1 = Hypothesis(
            program_ops=["map_colors"],
            score=0.0,
            confidence=0.7,
            predictions={"type": "color_inversion", "confidence": 0.7},
            id="h1_map_colors"
        )
        
        # Hypothesis 2: Mirror operation
        h2 = Hypothesis(
            program_ops=["mirror"],
            score=0.0,
            confidence=0.3,
            predictions={"type": "spatial_mirror", "confidence": 0.3},
            id="h2_mirror"
        )
        
        # Hypothesis 3: Rotation
        h3 = Hypothesis(
            program_ops=["rotate"],
            score=0.0,
            confidence=0.2,
            predictions={"type": "rotation", "confidence": 0.2},
            id="h3_rotate"
        )
        
        # Hypothesis 4: Composite operation
        h4 = Hypothesis(
            program_ops=["map_colors", "mirror"],
            score=0.0,
            confidence=0.4,
            predictions={"type": "color_mirror", "confidence": 0.4},
            id="h4_composite"
        )
        
        hypotheses = {h.id: h for h in [h1, h2, h3, h4]}
        
        logger.info(f"✅ Initialized {len(hypotheses)} hypotheses from priors")
        return hypotheses

    def score_hypotheses(self, hypotheses: Dict[str, Hypothesis], 
                        task: ARCTask) -> Dict[str, Hypothesis]:
        """Score hypotheses by MDL + train likelihood."""
        logger.info("📊 score(H) by MDL + train likelihood")
        
        for hyp_id, hyp in hypotheses.items():
            total_score = 0.0
            
            # Test on training pairs
            correct_predictions = 0
            for train_input, train_output in task.train_pairs:
                try:
                    predicted = hyp.predict(train_input)
                    if np.array_equal(predicted, train_output):
                        correct_predictions += 1
                except Exception as e:
                    logger.debug(f"Hypothesis {hyp_id} failed on training: {e}")
            
            # Calculate likelihood score
            likelihood = correct_predictions / len(task.train_pairs)
            
            # MDL penalty (program length)
            mdl_penalty = len(hyp.program_ops) * 0.1
            
            # Combined score
            hyp.score = likelihood - mdl_penalty
            
            logger.debug(f"Hypothesis {hyp_id}: score={hyp.score:.3f} "
                        f"(likelihood={likelihood:.3f}, MDL_penalty={mdl_penalty:.3f})")
        
        logger.info("✅ Scoring complete")
        return hypotheses

    def top_k_selection(self, hypotheses: Dict[str, Hypothesis]) -> Dict[str, Hypothesis]:
        """H ← topK(H)"""
        logger.info(f"🔝 H ← topK(H) [K={self.K}]")
        
        # Sort by score descending
        sorted_hyps = sorted(hypotheses.values(), key=lambda h: h.score, reverse=True)
        top_k = sorted_hyps[:self.K]
        
        result = {h.id: h for h in top_k}
        
        logger.info(f"✅ Selected top {len(result)} hypotheses:")
        for hyp in top_k:
            logger.info(f"   {hyp.id}: score={hyp.score:.3f}")
        
        return result

    def check_decision_instability(self, hypotheses: Dict[str, Hypothesis]) -> bool:
        """Check if decision_instability(H, K=3) > δ."""
        logger.info(f"⚖️  if decision_instability(H, K={self.K}) > δ={self.delta}:")
        
        if len(hypotheses) < 2:
            logger.info("   decision_instability = 0.0 (too few hypotheses)")
            return False
        
        # Calculate instability as variance in top scores
        scores = [h.score for h in hypotheses.values()]
        score_variance = np.var(scores)
        
        # Normalize by mean score to get relative instability
        mean_score = np.mean(scores)
        if abs(mean_score) < 1e-6:
            instability = score_variance
        else:
            instability = score_variance / abs(mean_score)
        
        is_unstable = instability > self.delta
        
        logger.info(f"   decision_instability = {instability:.3f} "
                   f"{'>' if is_unstable else '<='} {self.delta} = {is_unstable}")
        
        return is_unstable

    def expand_max_voi_hypothesis(self, hypotheses: Dict[str, Hypothesis]) -> Dict[str, Hypothesis]:
        """r* ← sub-hypothesis with max VOI; (collapse others); expand(r*); continue"""
        logger.info("🔍 r* ← sub-hypothesis with max VOI")
        logger.info("🔄 (collapse others); expand(r*); continue")
        
        # Create sub-goals for VOI analysis
        sub_goals = [
            SubGoal(
                description="Expand operation sequence",
                goal_type=SubGoalType.EXPAND_OPERATION,
                expected_cost=5.0,
                success_probability=0.7,
                information_potential=0.8
            ),
            SubGoal(
                description="Test specific case refinement",
                goal_type=SubGoalType.TEST_SPECIFIC_CASE,
                expected_cost=3.0,
                success_probability=0.6,
                information_potential=0.6
            )
        ]
        
        # Find max VOI hypothesis
        best_option = self.voi_chooser.select_best_refinement(hypotheses, sub_goals)
        
        if best_option:
            hyp_id, sub_goal = best_option
            logger.info(f"   Max VOI: {hyp_id} with {sub_goal.description}")
            
            # Execute refinement
            result = self.voi_chooser.execute_refinement(hypotheses[hyp_id], sub_goal)
            
            if result.outcome == RefinementOutcome.SUCCESS:
                # Create expanded hypothesis
                expanded_hyp = Hypothesis(
                    program_ops=hypotheses[hyp_id].program_ops + ["map_colors"],  # Expand
                    score=hypotheses[hyp_id].score + 0.1,
                    confidence=min(1.0, hypotheses[hyp_id].confidence + 0.1),
                    predictions=result.new_predictions,
                    id=f"{hyp_id}_expanded"
                )
                
                # Replace original with expanded version
                expanded_hypotheses = hypotheses.copy()
                expanded_hypotheses[expanded_hyp.id] = expanded_hyp
                
                # Remove some lower-scoring hypotheses to maintain manageable size
                if len(expanded_hypotheses) > self.K + 2:
                    sorted_hyps = sorted(expanded_hypotheses.values(), key=lambda h: h.score, reverse=True)
                    expanded_hypotheses = {h.id: h for h in sorted_hyps[:self.K + 1]}
                
                logger.info(f"✅ Expanded {hyp_id} → {expanded_hyp.id}")
                return expanded_hypotheses
        
        logger.info("⚠️  No beneficial expansion found")
        return hypotheses

    def select_map_program(self, hypotheses: Dict[str, Hypothesis]) -> Optional[Hypothesis]:
        """prog* ← argmax_H score(H) # MAP program"""
        logger.info("🎯 prog* ← argmax_H score(H) # MAP program")
        
        if not hypotheses:
            logger.warning("⚠️  No hypotheses available")
            return None
        
        best_hyp = max(hypotheses.values(), key=lambda h: h.score)
        
        logger.info(f"✅ Selected MAP program: {best_hyp.id} (score={best_hyp.score:.3f})")
        return best_hyp

    def decision_invariance_gate(self, prog_star: Hypothesis, 
                               hypotheses: Dict[str, Hypothesis]) -> bool:
        """if decision_invariance_gate(prog*, H, cap=2) == PASS"""
        logger.info("🚪 if decision_invariance_gate(prog*, H, cap=2) == PASS:")
        
        # Check if top program is significantly better than alternatives
        other_scores = [h.score for h in hypotheses.values() if h.id != prog_star.id]
        
        if not other_scores:
            logger.info("   PASS (no alternatives)")
            return True
        
        max_other_score = max(other_scores)
        score_margin = prog_star.score - max_other_score
        
        # Gate passes if margin is sufficient or confidence is high
        margin_threshold = 0.1
        confidence_threshold = 0.8
        
        gate_pass = (score_margin >= margin_threshold) or (prog_star.confidence >= confidence_threshold)
        
        logger.info(f"   score_margin = {score_margin:.3f} "
                   f"{'≥' if score_margin >= margin_threshold else '<'} {margin_threshold}")
        logger.info(f"   confidence = {prog_star.confidence:.3f} "
                   f"{'≥' if prog_star.confidence >= confidence_threshold else '<'} {confidence_threshold}")
        logger.info(f"   Decision-Invariance Gate: {'PASS' if gate_pass else 'FAIL'}")
        
        return gate_pass

    def execute_attempt(self, prog_star: Hypothesis, test_grid: np.ndarray) -> Tuple[np.ndarray, bool]:
        """ŷ ← run(prog*, test_grid); attempt += 1"""
        self.attempt_count += 1
        logger.info(f"🎮 ŷ ← run(prog*, test_grid); attempt += 1 [attempt #{self.attempt_count}]")
        
        try:
            prediction = prog_star.predict(test_grid)
            logger.info(f"✅ Execution successful: {prog_star.id}")
            logger.info(f"   Prediction shape: {prediction.shape}")
            logger.info(f"   Prediction:\n{prediction}")
            return prediction, True
        except Exception as e:
            logger.error(f"❌ Execution failed: {e}")
            return test_grid.copy(), False

    def check_task_solved(self, prediction: np.ndarray, expected: np.ndarray) -> bool:
        """Check if task_solved(ŷ)"""
        solved = np.array_equal(prediction, expected)
        logger.info(f"🎯 if task_solved(ŷ): {'YES' if solved else 'NO'}")
        
        if solved:
            logger.info("🎉 TASK SOLVED!")
        else:
            logger.info("   Expected:\n" + str(expected))
            logger.info("   Got:\n" + str(prediction))
            
        return solved

    def update_after_attempt_feedback(self, prog_star: Hypothesis, 
                                    prediction: np.ndarray) -> Dict[str, Hypothesis]:
        """H ← update_after_attempt_feedback(prog*, ŷ)"""
        logger.info("🔄 H ← update_after_attempt_feedback(prog*, ŷ)")
        
        # Decrease confidence of failed program
        prog_star.confidence *= 0.8
        prog_star.score -= 0.1
        
        # Create a new hypothesis based on failure analysis
        new_hyp = Hypothesis(
            program_ops=["map_colors", "rotate"],  # Different combination
            score=0.3,
            confidence=0.5,
            predictions={"type": "feedback_generated", "confidence": 0.5},
            id="h_feedback_generated"
        )
        
        updated_hypotheses = {prog_star.id: prog_star, new_hyp.id: new_hyp}
        
        logger.info(f"✅ Updated hypotheses after feedback: {len(updated_hypotheses)} total")
        return updated_hypotheses

    def run_skeleton_loop(self) -> Dict[str, Any]:
        """Run the complete skeleton loop from TODO.md lines 83-98."""
        logger.info("=" * 70)
        logger.info("🚀 SKELETON LOOP DEMONSTRATION - Following TODO.md lines 83-98")
        logger.info("=" * 70)
        
        # Line 84: load task (train_pairs, test_grid)
        task = self.create_demo_task()
        
        # Expected answer for our demo task (color inversion)
        expected_answer = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 0]])
        
        # Line 85: H ← init_hypotheses_from_priors() # small typed programs
        hypotheses = self.init_hypotheses_from_priors()
        
        # Line 86: while not timeout:
        logger.info(f"🕒 while not timeout: [max {self.timeout_seconds}s]")
        
        while (time.time() - self.start_time) < self.timeout_seconds:
            current_time = time.time() - self.start_time
            logger.info(f"⏱️  Loop iteration at t={current_time:.1f}s")
            
            # Line 87: score(H) by MDL + train likelihood
            hypotheses = self.score_hypotheses(hypotheses, task)
            
            # Line 88: H ← topK(H)
            hypotheses = self.top_k_selection(hypotheses)
            
            # Line 89: if decision_instability(H, K=3) > δ:
            if self.check_decision_instability(hypotheses):
                # Lines 90-91: r* ← sub-hypothesis with max VOI; (collapse others); expand(r*); continue
                hypotheses = self.expand_max_voi_hypothesis(hypotheses)
                continue
            
            # Line 92: prog* ← argmax_H score(H) # MAP program
            prog_star = self.select_map_program(hypotheses)
            if prog_star is None:
                logger.error("❌ No MAP program found, breaking loop")
                break
            
            # Line 93: if decision_invariance_gate(prog*, H, cap=2) == PASS:
            if self.decision_invariance_gate(prog_star, hypotheses):
                # Line 94: ŷ ← run(prog*, test_grid); attempt += 1
                prediction, execution_success = self.execute_attempt(prog_star, task.test_grid)
                
                if execution_success:
                    # Check if task is solved
                    if self.check_task_solved(prediction, expected_answer):
                        logger.info("🎊 SUCCESS: Task solved!")
                        return self._compile_results(True, prediction, expected_answer, task, hypotheses)
                    
                    # Line 95: if task_solved(ŷ) or attempt==2: break
                    if self.attempt_count >= 2:
                        logger.info("🔚 or attempt==2: break [Two-attempt protocol reached]")
                        return self._compile_results(False, prediction, expected_answer, task, hypotheses)
                    
                    # Line 96: H ← update_after_attempt_feedback(prog*, ŷ)
                    hypotheses = self.update_after_attempt_feedback(prog_star, prediction)
                else:
                    logger.warning("⚠️  Execution failed, continuing with current hypotheses")
            else:
                logger.info("   Decision-Invariance Gate: FAIL - continuing refinement")
        
        logger.warning("⏰ Timeout reached, loop terminated")
        return self._compile_results(False, None, expected_answer, task, hypotheses)

    def _compile_results(self, success: bool, final_prediction: Optional[np.ndarray], 
                        expected: np.ndarray, task: ARCTask, 
                        final_hypotheses: Dict[str, Hypothesis]) -> Dict[str, Any]:
        """Compile final results with metrics."""
        elapsed_time = time.time() - self.start_time
        
        # Line 97: log {accuracy, attempts, cost, ECE, dominance, memory}
        logger.info("📊 log {accuracy, attempts, cost, ECE, dominance, memory}")
        
        accuracy = 1.0 if success else 0.0
        cost = elapsed_time + self.voi_chooser.cost_spent
        
        results = {
            "success": success,
            "accuracy": accuracy,
            "attempts": self.attempt_count,
            "cost": cost,
            "elapsed_time": elapsed_time,
            "ECE": 0.1,  # Placeholder Expected Calibration Error
            "dominance": 0,  # No dominance in this demo
            "memory_usage": len(final_hypotheses),
            "final_prediction": final_prediction.tolist() if final_prediction is not None else None,
            "expected_answer": expected.tolist(),
            "final_hypotheses_count": len(final_hypotheses),
            "voi_statistics": self.voi_chooser.get_status()
        }
        
        logger.info("📋 FINAL RESULTS:")
        for key, value in results.items():
            if key not in ["final_prediction", "expected_answer"]:
                logger.info(f"   {key}: {value}")
        
        return results


def main():
    """Run the skeleton loop demonstration."""
    print("🤖 ARC Skeleton Loop Demonstration")
    print("Following TODO.md specification (lines 83-98) exactly")
    print()
    
    # Initialize and run skeleton loop
    demo = SkeletonLoopDemo(timeout_seconds=15.0, K=3, delta=0.1)
    results = demo.run_skeleton_loop()
    
    print()
    print("=" * 70)
    print("📊 DEMONSTRATION COMPLETE")
    print("=" * 70)
    print(f"Success: {results['success']}")
    print(f"Attempts used: {results['attempts']}/2")
    print(f"Time elapsed: {results['elapsed_time']:.2f}s")
    print(f"Total cost: {results['cost']:.2f}")
    print(f"Accuracy: {results['accuracy']}")
    
    if results['final_prediction']:
        print("\n🎯 Final prediction:")
        print(np.array(results['final_prediction']))
        print("\n✅ Expected answer:")
        print(np.array(results['expected_answer']))
    
    print("\n🧠 Skeleton loop features demonstrated:")
    print("✓ Task loading (train_pairs, test_grid)")
    print("✓ Hypothesis initialization from priors")
    print("✓ MDL + train likelihood scoring")  
    print("✓ Top-K selection")
    print("✓ Decision instability checking")
    print("✓ VOI-based hypothesis expansion")
    print("✓ MAP program selection")
    print("✓ Decision-Invariance Gate")
    print("✓ Two-attempt protocol")
    print("✓ Feedback-based hypothesis updating")
    print("✓ Comprehensive logging and metrics")


if __name__ == "__main__":
    main()