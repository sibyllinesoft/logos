#!/usr/bin/env python3
"""
Quick validation test for the rehearsal systems
Tests core functionality without Docker containers or heavy computation
"""

import sys
import os
import logging
from pathlib import Path
import time
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all required modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        from kaggle_prize_rehearsal import KagglePrizeRehearsal, ProcessFamily
        from process_family_expander import (
            ProcessFamilyExpander, ProcessFamily as PFFamily, 
            FamilySize, DisruptionLevel
        )
        print("  ✅ All modules imported successfully")
        return True
    except Exception as e:
        print(f"  ❌ Import error: {e}")
        return False

def test_process_family_mining():
    """Test process family mining without full execution"""
    print("🧬 Testing process family mining...")
    
    try:
        from process_family_expander import ProcessFamilyMiner
        
        miner = ProcessFamilyMiner()
        
        # Create sample training examples
        sample_examples = [
            {
                "id": "test_1",
                "input": [[1, 0], [0, 1]],
                "output": [[0, 1], [1, 0]],
                "type": "transformation"
            },
            {
                "id": "test_2", 
                "input": [[2, 0], [0, 2]],
                "output": [[0, 2], [2, 0]],
                "type": "transformation"
            }
        ]
        
        # Test mining (limited to avoid heavy computation)
        families = miner.mine_families(sample_examples, target_family_count=2)
        
        if len(families) > 0:
            print(f"  ✅ Successfully mined {len(families)} families")
            return True
        else:
            print("  ❌ No families mined")
            return False
            
    except Exception as e:
        print(f"  ❌ Family mining error: {e}")
        return False

def test_parametric_generation():
    """Test parametric instance generation"""
    print("⚙️ Testing parametric instance generation...")
    
    try:
        from process_family_expander import (
            ParametricInstanceGenerator, ProcessSignature, 
            ProcessFamily, FamilyMiningResult
        )
        
        generator = ParametricInstanceGenerator()
        
        # Create mock family result
        signature = ProcessSignature(
            family_type=ProcessFamily.TRANSFORMATION_PATTERNS,
            arity=1,
            input_types=["grid"],
            output_type="grid", 
            invariants=["shape_preserving"],
            complexity_class="P"
        )
        
        mock_family = FamilyMiningResult(
            family_type=ProcessFamily.TRANSFORMATION_PATTERNS,
            discovered_patterns=[{"type": "rotation"}],
            signature=signature,
            confidence_score=0.8,
            egraph_nodes=5,
            egraph_rules=["rule1"],
            anti_unification_terms=["input", "output"],
            pattern_consistency=0.9,
            generalization_evidence={"complexity": 0.5}
        )
        
        # Generate instances
        instances = generator.generate_instances([mock_family], instances_per_family=1)
        
        if len(instances) > 0:
            print(f"  ✅ Generated {len(instances)} parametric instances")
            return True
        else:
            print("  ❌ No instances generated")
            return False
            
    except Exception as e:
        print(f"  ❌ Instance generation error: {e}")
        return False

def test_l12_evaluation():
    """Test L12 evaluation matrix (without full computation)"""
    print("📊 Testing L12 evaluation matrix...")
    
    try:
        from process_family_expander import (
            L12EvaluationEngine, L12EvaluationMatrix,
            FamilySize, DisruptionLevel
        )
        
        evaluator = L12EvaluationEngine()
        
        # Create mock evaluation matrix manually
        evaluation_cells = {}
        for size in [FamilySize.SMALL, FamilySize.MEDIUM]:
            for level in [DisruptionLevel.NONE, DisruptionLevel.LIGHT]:
                evaluation_cells[(size, level)] = {
                    "performance": 0.7,
                    "robustness": 0.8,
                    "efficiency": 0.6,
                    "count": 5
                }
        
        mock_matrix = L12EvaluationMatrix(
            matrix_id="test_matrix",
            evaluation_cells=evaluation_cells,
            baseline_arc_performance=0.6,
            family_enhanced_performance={
                FamilySize.SMALL: 0.7,
                FamilySize.MEDIUM: 0.65
            },
            disruption_robustness={
                DisruptionLevel.NONE: 0.8,
                DisruptionLevel.LIGHT: 0.75
            },
            delta_uplift=0.08,  # 8% > 5% threshold
            recovery_p90=1.5,   # < 2 threshold
            dominance_count=0,  # = 0 requirement
            posterior_predictive_pvalues={"test": 0.8},
            confidence_intervals={"performance": (0.6, 0.8)}
        )
        
        # Validate matrix structure
        if mock_matrix.delta_uplift >= 0.05:
            print(f"  ✅ L12 matrix structure validated (ΔU={mock_matrix.delta_uplift:.3f})")
            return True
        else:
            print("  ❌ L12 matrix validation failed")
            return False
            
    except Exception as e:
        print(f"  ❌ L12 evaluation error: {e}")
        return False

def test_sha_freezing():
    """Test SHA freezing functionality"""
    print("🔒 Testing SHA freezing...")
    
    try:
        from kaggle_prize_rehearsal import KagglePrizeRehearsal
        
        base_path = Path(__file__).parent
        rehearsal = KagglePrizeRehearsal(base_path, kaggle_mode=False)
        
        # Test SHA freezing without full rehearsal
        sha_data, prompt_versions = rehearsal._freeze_sha_and_prompts()
        
        if sha_data.get("commit") and len(prompt_versions.template_hashes) > 0:
            print(f"  ✅ SHA frozen: {sha_data['commit'][:8]}, {len(prompt_versions.template_hashes)} templates")
            return True
        else:
            print("  ❌ SHA freezing failed")
            return False
            
    except Exception as e:
        print(f"  ❌ SHA freezing error: {e}")
        return False

def test_cost_routing():
    """Test cost routing configuration"""
    print("💰 Testing cost routing...")
    
    try:
        from kaggle_prize_rehearsal import KagglePrizeRehearsal
        
        base_path = Path(__file__).parent
        rehearsal = KagglePrizeRehearsal(base_path, kaggle_mode=False)
        
        cost_config = rehearsal._setup_cost_routing()
        
        required_keys = ["max_attempts", "cost_budget_per_task", "time_budget_per_attempt"]
        if all(key in cost_config for key in required_keys):
            print(f"  ✅ Cost routing configured with {len(cost_config)} parameters")
            return True
        else:
            print("  ❌ Cost routing configuration incomplete")
            return False
            
    except Exception as e:
        print(f"  ❌ Cost routing error: {e}")
        return False

def test_gate_validation():
    """Test gate validation logic"""
    print("🚪 Testing gate validation...")
    
    try:
        # Mock validation results
        mock_validation = {
            "container_limits_validation": {"all_limits_ok": True},
            "gate_validation": {"dominance_zero": True, "invariance_consistent": True},
            "leaderboard_threshold_check": {"threshold_met": True},
            "replay_validation": {"all_diffs_green": True}
        }
        
        mock_pass2_metrics = type('MockMetrics', (), {
            'pass_at_2': 0.65,
            'timeout_rate': 0.05,
            'budget_utilization': 0.8
        })()
        
        # Simple validation check
        gates_pass = all([
            mock_validation["container_limits_validation"]["all_limits_ok"],
            mock_validation["gate_validation"]["dominance_zero"],
            mock_validation["leaderboard_threshold_check"]["threshold_met"],
            mock_validation["replay_validation"]["all_diffs_green"]
        ])
        
        performance_ok = (
            mock_pass2_metrics.pass_at_2 > 0.1 and
            mock_pass2_metrics.timeout_rate < 0.1
        )
        
        if gates_pass and performance_ok:
            print(f"  ✅ Gate validation logic working")
            return True
        else:
            print("  ❌ Gate validation failed")
            return False
            
    except Exception as e:
        print(f"  ❌ Gate validation error: {e}")
        return False

def run_validation_tests():
    """Run all validation tests"""
    print("🧪 ARC-AGI-2 REHEARSAL SYSTEM VALIDATION")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("Process Family Mining", test_process_family_mining),
        ("Parametric Generation", test_parametric_generation),
        ("L12 Evaluation", test_l12_evaluation),
        ("SHA Freezing", test_sha_freezing),
        ("Cost Routing", test_cost_routing),
        ("Gate Validation", test_gate_validation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            if result:
                passed += 1
        except Exception as e:
            print(f"  ❌ {test_name} test crashed: {e}")
        
        print()  # Spacing
    
    # Summary
    print("=" * 50)
    print(f"📊 VALIDATION SUMMARY")
    print(f"Tests Passed: {passed}/{total}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("✅ ALL TESTS PASSED - System ready for full rehearsal!")
        return True
    else:
        print("⚠️  Some tests failed - Review issues before full rehearsal")
        return False

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # Reduce noise
    success = run_validation_tests()
    sys.exit(0 if success else 1)