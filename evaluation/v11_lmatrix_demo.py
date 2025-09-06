"""
V11 L-Matrix Evaluation Demo

Quick demonstration script for the V11 skeptical collaboration evaluation system.
Runs a minimal evaluation to showcase the framework and validate implementation.

This script demonstrates:
1. 6-task hint curriculum generation
2. L-matrix evaluation execution  
3. Comprehensive metrics validation
4. Report generation
5. All safety and quality gates
"""

import sys
import logging
from pathlib import Path

# Add project root for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from evaluation.v11_hint_curriculum import create_v11_hint_curriculum
from evaluation.v11_lmatrix_evaluator import create_v11_lmatrix_evaluator  
from evaluation.v11_metrics_validator import validate_v11_metrics
from evaluation.v11_report_generator import V11ReportGenerator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_v11_demo():
    """Run a quick V11 L-matrix evaluation demo."""
    
    print("🚀 V11 L-Matrix Skeptical Collaboration Demo")
    print("=" * 50)
    
    # 1. Create curriculum
    print("\n📚 Creating 6-task hint curriculum...")
    curriculum = create_v11_hint_curriculum(seed=42)
    
    # Show curriculum summary
    summary = curriculum.get_curriculum_summary()
    print(f"✅ Curriculum created with {summary['total_tasks']} tasks")
    print(f"   Pattern types: {', '.join(summary['pattern_types'])}")
    print(f"   Total conditions: {summary['total_conditions']}")
    
    # 2. Generate sample conditions
    print("\n🧪 Generating L-matrix conditions...")
    conditions = curriculum.generate_l_matrix_conditions()
    print(f"✅ Generated {len(conditions)} evaluation conditions")
    
    # Show sample conditions
    print("\n📋 Sample conditions:")
    for i, condition in enumerate(conditions[:3]):  # Show first 3
        print(f"   {i+1}. {condition.hint_quality.value} × {condition.prior_type.value} × {condition.planner_type.value} (seed={condition.seed})")
    print(f"   ... and {len(conditions)-3} more")
    
    # 3. Create evaluator  
    print("\n⚙️  Creating L-matrix evaluator...")
    evaluator = create_v11_lmatrix_evaluator(
        curriculum_seed=42,
        max_workers=1,          # Single worker for demo
        trials_per_condition=2  # Minimal trials for demo
    )
    print("✅ Evaluator created")
    
    # 4. Run mini evaluation (just first 4 conditions for demo)
    print("\n🔬 Running mini evaluation (4 conditions, 2 trials each)...")
    
    # Override condition generation for demo
    demo_conditions = conditions[:4]  # Just first 4 conditions
    original_method = evaluator.curriculum.generate_l_matrix_conditions
    evaluator.curriculum.generate_l_matrix_conditions = lambda: demo_conditions
    
    # Create demo output directory
    output_dir = Path("v11_demo_results")
    output_dir.mkdir(exist_ok=True)
    
    try:
        results = evaluator.run_full_evaluation(output_dir=output_dir)
        
        print(f"✅ Mini evaluation completed!")
        print(f"   Conditions: {len(results.condition_results)}")
        print(f"   Total trials: {results.total_trials_run}")
        print(f"   Duration: {results.total_duration_minutes:.1f} minutes")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        return False
    
    finally:
        # Restore original method
        evaluator.curriculum.generate_l_matrix_conditions = original_method
    
    # 5. Collect trial results for validation
    print("\n📊 Collecting trial results...")
    all_trial_results = []
    for condition_result in results.condition_results:
        all_trial_results.extend(condition_result.trial_results)
    
    print(f"✅ Collected {len(all_trial_results)} trial results")
    
    # 6. Run metrics validation
    print("\n🔍 Running metrics validation...")
    
    try:
        all_gates_passed, validation_summary, detailed_report = validate_v11_metrics(all_trial_results)
        
        print(f"✅ Metrics validation completed")
        print(f"   All gates passed: {'✅ YES' if all_gates_passed else '❌ NO'}")
        
        # Show key metrics
        if validation_summary:
            print("\n📈 Key Metrics:")
            
            guidance = validation_summary.get("guidance_utility", {})
            print(f"   • Guidance Utility: {guidance.get('median_reduction_pct', 0):.1f}% (need ≥40%)")
            
            skepticism = validation_summary.get("robust_skepticism", {})
            print(f"   • Skepticism: {skepticism.get('rejection_rate_pct', 0):.1f}% (need ≥75%)")
            
            posterior = validation_summary.get("posterior_sanity", {})
            print(f"   • Posterior Sanity: r={posterior.get('correlation', 0):.3f} (need >0.5)")
            
            safety = validation_summary.get("safety", {})
            print(f"   • Safety: dominance={safety.get('dominance_violation_rate_pct', 0):.1f}%, ECE={safety.get('expected_calibration_error', 0):.3f}")
        
    except Exception as e:
        print(f"❌ Metrics validation failed: {e}")
        return False
    
    # 7. Generate report
    print("\n📄 Generating evaluation report...")
    
    try:
        generator = V11ReportGenerator(results.__dict__, output_dir)
        report = generator.generate_complete_report()
        
        print("✅ Report generated successfully")
        print(f"   Report saved to: {output_dir}/V11_L_Matrix_Evaluation_Report.md")
        
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        return False
    
    # 8. Show final summary
    print("\n" + "=" * 50)
    print("🎉 V11 L-Matrix Demo Completed Successfully!")
    print("=" * 50)
    
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\n📋 Generated files:")
    for file in sorted(output_dir.glob("*")):
        if file.is_file():
            print(f"   • {file.name}")
    
    print(f"\n🎯 Evaluation Status: {'✅ ALL GATES PASSED' if all_gates_passed else '⚠️ SOME GATES FAILED'}")
    
    if all_gates_passed:
        print("\n🚀 V11 system ready for skeptical collaboration!")
    else:
        print("\n⚙️ V11 system needs refinement before deployment")
    
    return True


def showcase_curriculum_features():
    """Showcase key curriculum features."""
    
    print("\n🔬 Curriculum Feature Showcase")
    print("-" * 30)
    
    curriculum = create_v11_hint_curriculum(seed=42)
    
    # Show task specs
    tasks = curriculum.get_all_tasks()
    print(f"\n📝 Task Specifications ({len(tasks)} tasks):")
    for task in tasks:
        print(f"   • {task.task_name}: {task.pattern_type} (difficulty {task.difficulty_level})")
    
    # Show hint examples
    print(f"\n💡 Hint Quality Examples:")
    sample_task = tasks[0]
    
    golden_hint = curriculum.get_task_hint(sample_task.task_id, curriculum.HintQuality.GOLDEN)
    noisy_hint = curriculum.get_task_hint(sample_task.task_id, curriculum.HintQuality.NOISY)
    decoy_hint = curriculum.get_task_hint(sample_task.task_id, curriculum.HintQuality.DECOY)
    
    if golden_hint:
        print(f"   ✨ GOLDEN: \"{golden_hint.hint_text[:50]}...\"")
    if noisy_hint:
        print(f"   🌫️  NOISY: \"{noisy_hint.hint_text[:50]}...\"")
    if decoy_hint:
        print(f"   🎭 DECOY: \"{decoy_hint.hint_text[:50]}...\"")
    
    # Show hardening mechanisms
    from evaluation.v11_hint_curriculum import apply_hint_hardening, should_expand_on_rank_divergence
    
    print(f"\n🛡️ Hardening Mechanisms:")
    gamma_original = 0.2
    gamma_hardened = apply_hint_hardening(gamma_original, failed_entailments=1, rank_divergence_detected=True)
    print(f"   • Hint bonus γ: {gamma_original:.3f} → {gamma_hardened:.3f} (after hardening)")
    
    ranks_with = [1, 2, 3]
    ranks_without = [2, 1, 3] 
    should_expand = should_expand_on_rank_divergence(ranks_with, ranks_without)
    print(f"   • Auto-expansion triggered: {should_expand}")


def main():
    """Main demo entry point."""
    print("V11 L-Matrix Skeptical Collaboration Evaluation")
    print("Implementing TODO.md Section 7 Requirements")
    
    try:
        # Run curriculum showcase
        showcase_curriculum_features()
        
        # Run main demo
        success = run_v11_demo()
        
        if success:
            print("\n🎊 Demo completed successfully!")
            print("\nTo run full evaluation:")
            print("  python evaluation/run_v11_lmatrix.py")
            return 0
        else:
            print("\n❌ Demo encountered errors")
            return 1
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)