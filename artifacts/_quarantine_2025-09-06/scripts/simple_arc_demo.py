#!/usr/bin/env python3
"""
Simple ARC Demonstration Script

This script demonstrates the core skeleton loop working with our ARC components:
1. Simple 3x3 grid ARC task
2. Basic skeleton loop structure  
3. Decision-Invariance Gate concept
4. Two-attempt protocol
5. Integration of core ARC components

Focus: Architecture validation rather than complex VOI computations.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# Core Data Structures
# ============================================================================

@dataclass
class ARCGrid:
    """Simple ARC grid representation"""
    data: np.ndarray
    
    def __init__(self, data: List[List[int]]):
        self.data = np.array(data)
    
    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape
    
    def __str__(self) -> str:
        return str(self.data)

@dataclass 
class ARCTask:
    """Simple ARC task with input/output pairs"""
    train_pairs: List[Tuple[ARCGrid, ARCGrid]]
    test_input: ARCGrid
    test_output: Optional[ARCGrid] = None
    
    @property
    def name(self) -> str:
        return "Simple 3x3 Pattern Task"

class DecisionType(Enum):
    """Types of decisions in the skeleton loop"""
    REPRESENTATION = "representation"
    HYPOTHESIS = "hypothesis" 
    SOLUTION = "solution"
    
class ConfidenceLevel(Enum):
    """Confidence levels for decisions"""
    LOW = 0.3
    MEDIUM = 0.6
    HIGH = 0.9

# ============================================================================
# Decision-Invariance Gate
# ============================================================================

@dataclass
class Decision:
    """Represents a decision with confidence"""
    decision_type: DecisionType
    content: Any
    confidence: float
    reasoning: str

class DecisionInvarianceGate:
    """
    Implements Decision-Invariance Gate concept:
    - Tracks decisions across attempts
    - Identifies when decisions become invariant (stable)
    - Triggers progression or termination
    """
    
    def __init__(self):
        self.decision_history: List[List[Decision]] = []
        self.invariance_threshold = 0.8
        
    def record_attempt_decisions(self, decisions: List[Decision]) -> None:
        """Record decisions from an attempt"""
        self.decision_history.append(decisions)
        logger.info(f"Recorded {len(decisions)} decisions for attempt {len(self.decision_history)}")
        
    def check_invariance(self) -> Tuple[bool, str]:
        """
        Check if decisions have become invariant across attempts
        Returns: (is_invariant, reasoning)
        """
        if len(self.decision_history) < 2:
            return False, "Need at least 2 attempts for invariance check"
            
        last_attempt = self.decision_history[-1]
        prev_attempt = self.decision_history[-2]
        
        # Simple invariance check: same number of decisions with high confidence
        if len(last_attempt) != len(prev_attempt):
            return False, "Different number of decisions between attempts"
            
        stable_decisions = 0
        for i, (curr, prev) in enumerate(zip(last_attempt, prev_attempt)):
            if (curr.decision_type == prev.decision_type and 
                curr.confidence > self.invariance_threshold and
                prev.confidence > self.invariance_threshold):
                stable_decisions += 1
                
        invariance_ratio = stable_decisions / len(last_attempt)
        is_invariant = invariance_ratio >= self.invariance_threshold
        
        reasoning = f"Stable decisions: {stable_decisions}/{len(last_attempt)} (ratio: {invariance_ratio:.2f})"
        return is_invariant, reasoning

# ============================================================================
# Simple ARC Components
# ============================================================================

class SimpleRepresentationBuilder:
    """Builds simple representations of ARC grids"""
    
    def build_representation(self, task: ARCTask) -> Dict[str, Any]:
        """Build simple representation focusing on basic patterns"""
        decisions = []
        
        # Simple pattern analysis
        train_pair = task.train_pairs[0]  # Just use first pair for demo
        input_grid, output_grid = train_pair
        
        # Decision 1: Grid size analysis
        size_decision = Decision(
            decision_type=DecisionType.REPRESENTATION,
            content=f"Grid size: {input_grid.shape}",
            confidence=0.9,
            reasoning="Grid dimensions are clearly observable"
        )
        decisions.append(size_decision)
        
        # Decision 2: Color analysis  
        unique_colors = len(np.unique(input_grid.data))
        color_decision = Decision(
            decision_type=DecisionType.REPRESENTATION,
            content=f"Unique colors: {unique_colors}",
            confidence=0.8,
            reasoning="Color counting is straightforward"
        )
        decisions.append(color_decision)
        
        representation = {
            "input_shape": input_grid.shape,
            "output_shape": output_grid.shape,
            "unique_colors": unique_colors,
            "decisions": decisions
        }
        
        logger.info(f"Built representation with {len(decisions)} decisions")
        return representation

class SimpleHypothesisGenerator:
    """Generates simple hypotheses about ARC patterns"""
    
    def generate_hypothesis(self, representation: Dict[str, Any]) -> Dict[str, Any]:
        """Generate hypothesis based on representation"""
        decisions = []
        
        # Decision 1: Transformation type
        transform_decision = Decision(
            decision_type=DecisionType.HYPOTHESIS,
            content="identity_transform",
            confidence=0.7,
            reasoning="For demo, assume simple identity transformation"
        )
        decisions.append(transform_decision)
        
        # Decision 2: Pattern rule
        rule_decision = Decision(
            decision_type=DecisionType.HYPOTHESIS,
            content="copy_input_to_output",
            confidence=0.6,
            reasoning="Simplest possible rule for demonstration"
        )
        decisions.append(rule_decision)
        
        hypothesis = {
            "transform_type": "identity_transform",
            "rule": "copy_input_to_output",
            "confidence": 0.65,  # Average of decision confidences
            "decisions": decisions
        }
        
        logger.info(f"Generated hypothesis with {len(decisions)} decisions")
        return hypothesis

class SimpleSolutionGenerator:
    """Generates simple solutions for ARC tasks"""
    
    def generate_solution(self, task: ARCTask, hypothesis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate solution based on hypothesis"""
        decisions = []
        
        # Decision 1: Apply transformation
        solution_grid = ARCGrid(task.test_input.data.copy())  # Simple copy for demo
        
        apply_decision = Decision(
            decision_type=DecisionType.SOLUTION,
            content=solution_grid,
            confidence=0.7,
            reasoning=f"Applied {hypothesis['rule']} transformation"
        )
        decisions.append(apply_decision)
        
        solution = {
            "output_grid": solution_grid,
            "method": hypothesis['rule'],
            "confidence": 0.7,
            "decisions": decisions
        }
        
        logger.info(f"Generated solution with {len(decisions)} decisions")
        return solution

# ============================================================================
# Skeleton Loop Implementation  
# ============================================================================

class ARCSkeletonLoop:
    """
    Core skeleton loop implementation demonstrating:
    - Two-attempt protocol
    - Decision-Invariance Gate
    - Component integration
    """
    
    def __init__(self):
        self.representation_builder = SimpleRepresentationBuilder()
        self.hypothesis_generator = SimpleHypothesisGenerator()
        self.solution_generator = SimpleSolutionGenerator()
        self.decision_gate = DecisionInvarianceGate()
        
    def run_single_attempt(self, task: ARCTask, attempt_num: int) -> Dict[str, Any]:
        """Run a single attempt of the skeleton loop"""
        logger.info(f"\n--- Attempt {attempt_num} ---")
        
        # Step 1: Build representation
        logger.info("Step 1: Building representation...")
        representation = self.representation_builder.build_representation(task)
        
        # Step 2: Generate hypothesis
        logger.info("Step 2: Generating hypothesis...")
        hypothesis = self.hypothesis_generator.generate_hypothesis(representation)
        
        # Step 3: Generate solution
        logger.info("Step 3: Generating solution...")
        solution = self.solution_generator.generate_solution(task, hypothesis)
        
        # Collect all decisions from this attempt
        all_decisions = []
        all_decisions.extend(representation.get("decisions", []))
        all_decisions.extend(hypothesis.get("decisions", []))
        all_decisions.extend(solution.get("decisions", []))
        
        # Record decisions in Decision-Invariance Gate
        self.decision_gate.record_attempt_decisions(all_decisions)
        
        return {
            "attempt_num": attempt_num,
            "representation": representation,
            "hypothesis": hypothesis,
            "solution": solution,
            "total_decisions": len(all_decisions)
        }
    
    def solve_task(self, task: ARCTask) -> Dict[str, Any]:
        """
        Solve ARC task using two-attempt protocol with Decision-Invariance Gate
        """
        logger.info(f"Starting skeleton loop for task: {task.name}")
        logger.info(f"Task has {len(task.train_pairs)} training pairs")
        
        results = []
        max_attempts = 2
        
        for attempt in range(1, max_attempts + 1):
            # Run attempt
            attempt_result = self.run_single_attempt(task, attempt)
            results.append(attempt_result)
            
            # Check Decision-Invariance Gate after first attempt
            if attempt > 1:
                is_invariant, reasoning = self.decision_gate.check_invariance()
                logger.info(f"Decision-Invariance Gate: {is_invariant}")
                logger.info(f"Reasoning: {reasoning}")
                
                if is_invariant:
                    logger.info("Decisions have become invariant - skeleton loop converged")
                    break
                else:
                    logger.info("Decisions not yet invariant - continuing would require more attempts")
        
        # Final result
        final_result = {
            "task_name": task.name,
            "attempts": results,
            "total_attempts": len(results),
            "converged": len(results) > 1 and is_invariant if 'is_invariant' in locals() else False,
            "final_solution": results[-1]["solution"]
        }
        
        return final_result

# ============================================================================
# Demo Task Creation
# ============================================================================

def create_simple_demo_task() -> ARCTask:
    """Create a very simple 3x3 ARC task for demonstration"""
    
    # Simple 3x3 grids - identity transformation (copy input to output)
    input1 = ARCGrid([
        [1, 0, 1],
        [0, 1, 0], 
        [1, 0, 1]
    ])
    
    output1 = ARCGrid([
        [1, 0, 1],
        [0, 1, 0],
        [1, 0, 1]
    ])
    
    test_input = ARCGrid([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0]
    ])
    
    task = ARCTask(
        train_pairs=[(input1, output1)],
        test_input=test_input
    )
    
    return task

# ============================================================================
# Main Demo
# ============================================================================

def main():
    """Main demonstration function"""
    print("=" * 60)
    print("ARC Skeleton Loop Demonstration")
    print("=" * 60)
    
    # Create demo task
    print("\n1. Creating simple demo task...")
    task = create_simple_demo_task()
    
    print(f"Task: {task.name}")
    print(f"Training input:\n{task.train_pairs[0][0]}")
    print(f"Training output:\n{task.train_pairs[0][1]}")
    print(f"Test input:\n{task.test_input}")
    
    # Run skeleton loop
    print("\n2. Running skeleton loop...")
    skeleton_loop = ARCSkeletonLoop()
    result = skeleton_loop.solve_task(task)
    
    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print(f"Task: {result['task_name']}")
    print(f"Total attempts: {result['total_attempts']}")
    print(f"Converged: {result['converged']}")
    
    for i, attempt in enumerate(result['attempts']):
        print(f"\nAttempt {attempt['attempt_num']}:")
        print(f"  - Representation decisions: {len(attempt['representation']['decisions'])}")
        print(f"  - Hypothesis decisions: {len(attempt['hypothesis']['decisions'])}")
        print(f"  - Solution decisions: {len(attempt['solution']['decisions'])}")
        print(f"  - Total decisions: {attempt['total_decisions']}")
        
        # Show hypothesis confidence
        print(f"  - Hypothesis confidence: {attempt['hypothesis']['confidence']:.2f}")
        print(f"  - Solution confidence: {attempt['solution']['confidence']:.2f}")
    
    # Show final solution
    final_solution = result['final_solution']['output_grid']
    print(f"\nFinal solution:\n{final_solution}")
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("Key concepts shown:")
    print("✓ Basic skeleton loop structure")
    print("✓ Decision-Invariance Gate concept")
    print("✓ Two-attempt protocol")
    print("✓ ARC component integration")
    print("✓ Decision tracking and confidence")
    print("=" * 60)

if __name__ == "__main__":
    main()