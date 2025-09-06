#!/usr/bin/env python3
"""
Debug script for ARC generator issues.
"""

import sys
import numpy as np
sys.path.insert(0, 'src')


def test_dsl_grammar():
    """Test DSL grammar and operations."""
    print("Testing DSL grammar...")
    
    from arc.dsl.grammar import DSLType, PRIMITIVE_SIGNATURES, get_compatible_operations
    
    print(f"Available operation signatures: {len(PRIMITIVE_SIGNATURES)}")
    for op_name, sig in PRIMITIVE_SIGNATURES.items():
        print(f"  {op_name}: {sig.inputs} -> {sig.output}")
    
    # Test compatible operations
    print(f"\nCompatible operations for GRID:")
    compatible = get_compatible_operations(DSLType.GRID)
    print(f"  Found: {compatible}")
    
    print(f"\nCompatible operations for OBJECT_LIST:")
    compatible = get_compatible_operations(DSLType.OBJECT_LIST) 
    print(f"  Found: {compatible}")
    
    return len(compatible) > 0


def test_program_builder():
    """Test program builder."""
    print("\nTesting program builder...")
    
    try:
        from arc.generator.program_builder import IncrementalProgramBuilder
        from arc.dsl.grammar import DSLType
        
        builder = IncrementalProgramBuilder()
        builder.set_input_type(DSLType.GRID)
        
        print("Program builder created successfully")
        
        # Try to add an operation
        try:
            program = builder.add_operation('segment').build()
            print(f"Built program with {len(program)} operations")
            return True
        except Exception as e:
            print(f"Error building program: {e}")
            return False
            
    except ImportError as e:
        print(f"Import error: {e}")
        return False


def test_beam_search():
    """Test beam search generator."""
    print("\nTesting beam search generator...")
    
    try:
        from arc.generator.beam_search import BeamSearchGenerator
        from arc.dsl.cost_model import MDLCostModel
        
        generator = BeamSearchGenerator(
            beam_size=3,
            max_depth=2,
            cost_model=MDLCostModel()
        )
        
        print("Beam search generator created successfully")
        
        # Create simple training example
        input1 = np.array([[1, 0], [0, 1]])
        output1 = np.array([[0, 1], [1, 0]])  # Mirror
        training_examples = [(input1, output1)]
        
        print("Testing generation...")
        try:
            hypotheses = generator.generate(training_examples)
            print(f"Generated {len(hypotheses)} hypotheses")
            
            for i, hyp in enumerate(hypotheses[:3]):
                op_names = [op.name for op in hyp.operations] if hyp.operations else []
                print(f"  Hypothesis {i+1}: {op_names}, score={hyp.score:.2f}")
            
            return len(hypotheses) > 0
            
        except Exception as e:
            print(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    except ImportError as e:
        print(f"Import error: {e}")
        return False


def test_primitives():
    """Test DSL primitives."""
    print("\nTesting DSL primitives...")
    
    from arc.dsl import primitives
    
    test_grid = np.array([
        [1, 1, 0],
        [0, 1, 0], 
        [0, 0, 2]
    ])
    
    print(f"Test grid:\n{test_grid}")
    
    try:
        # Test segmentation
        objects = primitives.segment(test_grid)
        print(f"Segmented into {len(objects)} objects")
        
        # Test transformations  
        mirrored = primitives.mirror(test_grid, 'horizontal')
        print(f"Mirror works: {mirrored.shape}")
        
        return True
        
    except Exception as e:
        print(f"Primitives error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 50)
    print("DEBUGGING ARC GENERATOR")
    print("=" * 50)
    
    results = {}
    
    results['dsl_grammar'] = test_dsl_grammar()
    results['primitives'] = test_primitives()
    results['program_builder'] = test_program_builder()
    results['beam_search'] = test_beam_search()
    
    print("\n" + "=" * 50)
    print("TEST RESULTS")
    print("=" * 50)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}")
    
    all_passed = all(results.values())
    print(f"\nOverall: {'✅ ALL PASS' if all_passed else '❌ SOME FAILED'}")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)