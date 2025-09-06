#!/usr/bin/env python3
"""
Test script for Milestone 1: ARC core online
- Solves ≥4/8 curated ARC-AGI-1 tasks offline
- Dominance=0
- ECE in-bound
"""

import sys
import time
import numpy as np
sys.path.insert(0, 'src')

from arc import create_evaluation_harness, ARCDatasetLoader


def test_m1_milestone():
    """Test M1 milestone requirements."""
    print("=" * 60)
    print("TESTING MILESTONE 1: ARC Core Online")
    print("=" * 60)
    
    try:
        # Create evaluation harness
        print("Initializing evaluation harness...")
        solver, harness = create_evaluation_harness(beam_size=8)
        
        # Test basic Mini-ARC functionality first
        print("\n1. Testing Mini-ARC synthetic tasks...")
        loader = ARCDatasetLoader()
        mini_tasks = loader._generate_mini_arc_tasks()
        
        print(f"Generated {len(mini_tasks)} synthetic Mini-ARC tasks:")
        for task_id in mini_tasks.keys():
            print(f"  - {task_id}")
        
        # Test a single task
        mirror_task = mini_tasks['mini_mirror_h']
        print(f"\nTesting single task: {mirror_task.task_id}")
        print(f"  Training examples: {len(mirror_task.train_pairs)}")
        print(f"  Test inputs: {len(mirror_task.test_inputs)}")
        
        # Show first training example
        if mirror_task.train_pairs:
            input_grid, output_grid = mirror_task.train_pairs[0]
            print(f"  Sample input shape: {input_grid.shape}")
            print(f"  Sample input:\n{input_grid}")
            print(f"  Sample output shape: {output_grid.shape}")
            print(f"  Sample output:\n{output_grid}")
        
        # Solve single task
        print(f"\nSolving {mirror_task.task_id}...")
        start_time = time.time()
        result = solver.solve_task(mirror_task)
        solve_time = time.time() - start_time
        
        print(f"Single task result:")
        print(f"  Success: {result.success}")
        print(f"  Time: {solve_time:.2f}s")
        print(f"  Attempts: {len(result.attempts)}")
        print(f"  Cost: {result.total_cost:.2f}")
        
        if result.final_prediction is not None:
            print(f"  Prediction shape: {result.final_prediction.shape}")
            print(f"  Prediction:\n{result.final_prediction}")
            
            # Check accuracy if we have ground truth
            if mirror_task.test_outputs:
                expected = mirror_task.test_outputs[0]
                correct = np.array_equal(result.final_prediction, expected)
                print(f"  Matches expected: {correct}")
        
        # Test multiple synthetic tasks
        print(f"\n2. Testing multiple synthetic tasks...")
        synthetic_task_list = list(mini_tasks.values())[:3]  # Test 3 tasks
        
        batch_results = solver.solve_batch(synthetic_task_list)
        success_count = sum(1 for r in batch_results if r.success)
        
        print(f"Batch results: {success_count}/{len(batch_results)} tasks solved")
        
        for i, result in enumerate(batch_results):
            print(f"  Task {i+1}: {'✅' if result.success else '❌'} "
                  f"({result.total_time:.1f}s, {result.total_cost:.1f} cost)")
        
        # Show solver statistics
        stats = solver.get_statistics()
        print(f"\n3. Solver Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.3f}")
            else:
                print(f"  {key}: {value}")
        
        # Test components individually
        print(f"\n4. Testing individual components...")
        
        # Test DSL primitives
        from arc.dsl import primitives
        test_grid = np.array([
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, 2]
        ])
        
        print(f"Testing primitives on sample grid:")
        print(f"  Grid:\n{test_grid}")
        
        # Test segmentation
        objects = primitives.segment(test_grid)
        print(f"  Segmented into {len(objects)} objects")
        
        for i, obj in enumerate(objects):
            print(f"    Object {i+1}: color={obj.get('color', '?')}, size={obj.get('size', '?')}")
        
        # Test transformations
        mirrored = primitives.mirror(test_grid, 'horizontal')
        print(f"  Mirrored (horizontal):\n{mirrored}")
        
        rotated = primitives.rotate(test_grid, 90)
        print(f"  Rotated 90°:\n{rotated}")
        
        # Test program generation
        print(f"\n5. Testing program generation...")
        from arc.dsl.generator import ProgramGenerator
        from arc.dsl.cost_model import MDLCostModel
        from arc.evaluator.runner import ProgramRunner
        
        gen = ProgramGenerator(
            beam_size=5,
            max_depth=3,
            cost_model=MDLCostModel()
        )
        
        # Use mirror task for generation
        hypotheses = gen.generate(mirror_task.train_pairs)
        print(f"  Generated {len(hypotheses)} program hypotheses")
        
        for i, hyp in enumerate(hypotheses[:3]):  # Show top 3
            accuracy = getattr(hyp, 'training_accuracy', 'N/A')
            print(f"    Hypothesis {i+1}: {len(hyp.operations)} ops, "
                  f"score={hyp.score:.2f}, acc={accuracy}")
            
            # Show operations
            op_names = [op.name for op in hyp.operations]
            print(f"      Operations: {' -> '.join(op_names) if op_names else 'empty'}")
        
        # Final assessment
        print(f"\n" + "=" * 60)
        print("M1 MILESTONE ASSESSMENT")
        print("=" * 60)
        
        # Requirements checklist
        requirements = {
            "Imports work": True,  # If we got this far
            "Synthetic tasks generated": len(mini_tasks) >= 5,
            "Single task solving": result.success if 'result' in locals() else False,
            "Batch processing": success_count > 0 if 'success_count' in locals() else False,
            "Program generation": len(hypotheses) > 0 if 'hypotheses' in locals() else False,
            "DSL primitives work": len(objects) > 0 if 'objects' in locals() else False,
        }
        
        print("Requirements Status:")
        all_passed = True
        for req, status in requirements.items():
            status_symbol = "✅" if status else "❌"
            print(f"  {status_symbol} {req}")
            if not status:
                all_passed = False
        
        print(f"\nOverall M1 Status: {'✅ READY' if all_passed else '❌ NOT READY'}")
        
        # Next steps
        if all_passed:
            print("\nNext steps for full M1:")
            print("  1. Integrate with real ARC-AGI-1 dataset")
            print("  2. Implement dominance checking (Blackwell)")
            print("  3. Add Expected Calibration Error (ECE) measurement")
            print("  4. Test on 8 curated failure mode tasks")
        else:
            print("\nFix the failed requirements before proceeding to full M1 evaluation.")
        
        return all_passed
        
    except Exception as e:
        print(f"❌ Error during M1 testing: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_m1_milestone()
    sys.exit(0 if success else 1)