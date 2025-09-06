#!/usr/bin/env python3
"""
Simple test of just the ARC solver integration.
"""

import sys
import numpy as np
sys.path.insert(0, 'src')

from arc import ARCSolver, ARCTask


def test_solver_integration():
    """Test ARC solver directly."""
    print("Testing ARC solver integration...")
    
    # Create simple test task
    input1 = np.array([[1, 0], [0, 1]])
    output1 = np.array([[0, 1], [1, 0]])
    
    task = ARCTask(
        train_pairs=[(input1, output1)],
        test_inputs=[input1],
        task_id="simple_test"
    )
    
    print(f"Task created: {len(task.train_pairs)} examples")
    
    # Create solver with VOI disabled for simplicity
    solver = ARCSolver(
        beam_size=3,
        max_attempts=1,
        timeout_per_task=10.0,
        use_voi_guidance=False,  # Disable VOI for debugging
        safety_gate=False       # Disable safety gate for debugging
    )
    
    print("Solver created (VOI and safety disabled)")
    print(f"Generator type: {type(solver.generator)}")
    
    # Test generator directly
    print("\nTesting generator directly...")
    try:
        hypotheses = solver.generator.generate(task.train_pairs)
        print(f"Generated {len(hypotheses)} hypotheses directly")
        
        for i, hyp in enumerate(hypotheses[:3]):
            op_names = [op.name for op in hyp.operations] if hyp.operations else []
            print(f"  Hypothesis {i+1}: {op_names}, score={hyp.score:.2f}")
    
    except Exception as e:
        print(f"Direct generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test full solver
    print(f"\nTesting full solver...")
    try:
        result = solver.solve_task(task)
        
        print(f"Solver result:")
        print(f"  Success: {result.success}")
        print(f"  Attempts: {len(result.attempts)}")
        print(f"  Time: {result.total_time:.3f}s")
        print(f"  Cost: {result.total_cost:.2f}")
        
        if result.metadata:
            print(f"  Metadata: {result.metadata}")
        
        return result.success or len(result.attempts) > 0
        
    except Exception as e:
        print(f"Solver failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_solver_integration()
    print(f"\nTest result: {'SUCCESS' if success else 'FAILED'}")
    sys.exit(0 if success else 1)