#!/usr/bin/env python3
"""
Simple test script for the ARC solver to verify basic functionality.
"""

import numpy as np
import sys
import os
sys.path.insert(0, 'src')

from arc import ARCSolver, ARCTask, create_simple_arc_solver


def create_simple_test_task():
    """Create a simple ARC task for testing - mirror transformation."""
    # Simple horizontal mirror task
    input1 = np.array([
        [1, 0, 0],
        [1, 1, 0], 
        [1, 0, 0]
    ])
    output1 = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [0, 0, 1] 
    ])
    
    input2 = np.array([
        [2, 2, 0],
        [2, 0, 0],
        [0, 0, 0]
    ])
    output2 = np.array([
        [0, 2, 2],
        [0, 0, 2],
        [0, 0, 0]
    ])
    
    test_input = np.array([
        [3, 3, 0],
        [0, 3, 0],
        [0, 0, 0]
    ])
    
    expected_output = np.array([
        [0, 3, 3],
        [0, 3, 0],
        [0, 0, 0]
    ])
    
    return ARCTask(
        train_pairs=[(input1, output1), (input2, output2)],
        test_inputs=[test_input],
        test_outputs=[expected_output],
        task_id="simple_mirror_test"
    )


def test_arc_solver():
    """Test basic ARC solver functionality."""
    print("Testing ARC Solver...")
    
    # Create test task
    task = create_simple_test_task()
    print(f"Created test task with {len(task.train_pairs)} training examples")
    
    # Create solver
    solver = create_simple_arc_solver(beam_size=5)
    print("Created ARC solver")
    
    # Solve task
    print("Solving task...")
    try:
        result = solver.solve_task(task)
        
        print(f"Task completed in {result.total_time:.2f}s")
        print(f"Success: {result.success}")
        print(f"Attempts made: {len(result.attempts)}")
        print(f"Total cost: {result.total_cost:.2f}")
        
        if result.attempts:
            for i, attempt in enumerate(result.attempts):
                print(f"  Attempt {attempt.attempt_number}: confidence={attempt.confidence:.3f}")
                print(f"    Prediction shape: {attempt.prediction.shape}")
                if attempt.prediction.size <= 9:  # Small enough to print
                    print(f"    Prediction:\n{attempt.prediction}")
        
        if result.final_prediction is not None:
            print(f"Final prediction:\n{result.final_prediction}")
            
            # Compare with expected
            expected = task.test_outputs[0]
            if np.array_equal(result.final_prediction, expected):
                print("✅ Prediction matches expected output!")
            else:
                print("❌ Prediction does not match expected output")
                print(f"Expected:\n{expected}")
        else:
            print("❌ No final prediction generated")
        
        # Show solver statistics
        stats = solver.get_statistics()
        print(f"Solver stats: {stats}")
        
        return result.success
        
    except Exception as e:
        print(f"❌ Error during solving: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_arc_solver()
    sys.exit(0 if success else 1)