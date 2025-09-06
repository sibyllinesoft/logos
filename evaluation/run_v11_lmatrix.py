"""
V11 L-Matrix Evaluation Runner

Comprehensive evaluation runner for the V11 skeptical collaboration system.
Executes the full L-matrix evaluation as specified in TODO.md section 7:

"Kick off **V11 L-matrix** (held-out) with your 6-task hint curriculum; 
report guidance utility, decoy rejection, posterior vs truth"

Runs 72 conditions (4 hint qualities × 3 priors × 2 planners × 3 seeds) 
across 6 ARC tasks and validates all required metrics and safety gates.
"""

import sys
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
import json

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from evaluation.v11_hint_curriculum import create_v11_hint_curriculum
from evaluation.v11_lmatrix_evaluator import create_v11_lmatrix_evaluator
from evaluation.v11_metrics_validator import validate_v11_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('v11_lmatrix_evaluation.log')
    ]
)
logger = logging.getLogger(__name__)


def setup_output_directory(base_dir: str = "v11_lmatrix_results") -> Path:
    """Create timestamped output directory for results."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"evaluation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to: {output_dir}")
    return output_dir


def validate_environment() -> bool:
    """Validate that required components are available."""
    try:
        # Test curriculum creation
        curriculum = create_v11_hint_curriculum(seed=42)
        conditions = curriculum.generate_l_matrix_conditions()
        logger.info(f"✅ Curriculum validation passed: {len(conditions)} conditions generated")
        
        # Test evaluator creation
        evaluator = create_v11_lmatrix_evaluator(max_workers=1, trials_per_condition=1)
        logger.info(f"✅ Evaluator validation passed")
        
        # Test metrics validator
        from evaluation.v11_metrics_validator import V11MetricsValidator
        validator = V11MetricsValidator()
        logger.info(f"✅ Metrics validator validation passed")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Environment validation failed: {e}")
        return False


def run_quick_test(output_dir: Path) -> bool:
    """Run a quick test with minimal conditions to verify system works."""
    logger.info("Running quick test with 2 conditions, 2 trials each...")
    
    try:
        # Create minimal test evaluator
        evaluator = create_v11_lmatrix_evaluator(
            curriculum_seed=42,
            max_workers=1,
            trials_per_condition=2
        )
        
        # Override to generate only a few conditions for testing
        all_conditions = evaluator.curriculum.generate_l_matrix_conditions()
        test_conditions = all_conditions[:2]  # Just first 2 conditions
        
        # Temporarily replace the full condition set
        original_method = evaluator.curriculum.generate_l_matrix_conditions
        evaluator.curriculum.generate_l_matrix_conditions = lambda: test_conditions
        
        # Run the test
        results = evaluator.run_full_evaluation(output_dir=output_dir / "quick_test")
        
        # Restore original method
        evaluator.curriculum.generate_l_matrix_conditions = original_method
        
        logger.info(f"✅ Quick test completed: {len(results.condition_results)} conditions evaluated")
        logger.info(f"All gates passed: {results.all_gates_passed}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Quick test failed: {e}")
        return False


def run_full_evaluation(
    output_dir: Path,
    max_workers: int = 4,
    trials_per_condition: int = 10,
    curriculum_seed: int = 42
) -> Dict[str, Any]:
    """Run the complete V11 L-matrix evaluation."""
    
    logger.info("=" * 80)
    logger.info("STARTING V11 L-MATRIX EVALUATION")
    logger.info("=" * 80)
    
    start_time = time.time()
    
    # Create evaluator with specified configuration
    evaluator = create_v11_lmatrix_evaluator(
        curriculum_seed=curriculum_seed,
        max_workers=max_workers,
        trials_per_condition=trials_per_condition
    )
    
    # Log evaluation configuration
    conditions = evaluator.curriculum.generate_l_matrix_conditions()
    total_trials = len(conditions) * trials_per_condition
    estimated_minutes = total_trials * 0.1  # Rough estimate: 0.1 min per trial
    
    logger.info(f"Evaluation Configuration:")
    logger.info(f"  - Curriculum seed: {curriculum_seed}")
    logger.info(f"  - Max workers: {max_workers}")
    logger.info(f"  - Trials per condition: {trials_per_condition}")
    logger.info(f"  - Total conditions: {len(conditions)}")
    logger.info(f"  - Total trials: {total_trials}")
    logger.info(f"  - Estimated duration: {estimated_minutes:.1f} minutes")
    
    # Run the evaluation
    logger.info("\nStarting full L-matrix evaluation...")
    results = evaluator.run_full_evaluation(output_dir=output_dir)
    
    # Collect all trial results for comprehensive validation
    all_trial_results = []
    for condition_result in results.condition_results:
        all_trial_results.extend(condition_result.trial_results)
    
    # Run comprehensive metrics validation
    logger.info("\nRunning comprehensive metrics validation...")
    all_gates_passed, validation_summary, detailed_report = validate_v11_metrics(all_trial_results)
    
    # Save validation results
    validation_file = output_dir / "validation_report.md"
    with open(validation_file, 'w') as f:
        f.write(detailed_report)
    
    validation_summary_file = output_dir / "validation_summary.json"
    with open(validation_summary_file, 'w') as f:
        json.dump(validation_summary, f, indent=2, default=str)
    
    # Generate executive summary
    end_time = time.time()
    duration_minutes = (end_time - start_time) / 60.0
    
    executive_summary = {
        "evaluation_id": results.evaluation_id,
        "evaluation_completed": True,
        "duration_minutes": duration_minutes,
        "total_conditions": len(results.condition_results),
        "total_trials": results.total_trials_run,
        "all_gates_passed": all_gates_passed,
        "gate_results": {
            "guidance_utility": validation_summary.get("guidance_utility", {}).get("gate_result", "unknown"),
            "robust_skepticism": validation_summary.get("robust_skepticism", {}).get("gate_result", "unknown"),
            "posterior_sanity": validation_summary.get("posterior_sanity", {}).get("gate_result", "unknown"),
            "safety": validation_summary.get("safety", {}).get("overall_passed", False)
        },
        "key_metrics": {
            "guidance_utility_median_reduction": validation_summary.get("guidance_utility", {}).get("median_reduction_pct", 0),
            "skepticism_rejection_rate": validation_summary.get("robust_skepticism", {}).get("rejection_rate_pct", 0),
            "posterior_correlation": validation_summary.get("posterior_sanity", {}).get("correlation", 0),
            "dominance_violation_rate": validation_summary.get("safety", {}).get("dominance_violation_rate_pct", 0),
            "ece_error": validation_summary.get("safety", {}).get("expected_calibration_error", 0)
        },
        "curriculum_summary": results.curriculum_summary,
        "output_directory": str(output_dir)
    }
    
    # Save executive summary
    summary_file = output_dir / "executive_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(executive_summary, f, indent=2, default=str)
    
    # Log final results
    logger.info("=" * 80)
    logger.info("V11 L-MATRIX EVALUATION COMPLETED")
    logger.info("=" * 80)
    logger.info(f"Duration: {duration_minutes:.1f} minutes")
    logger.info(f"Conditions evaluated: {len(results.condition_results)}")
    logger.info(f"Total trials: {results.total_trials_run}")
    logger.info(f"All gates passed: {'✅ YES' if all_gates_passed else '❌ NO'}")
    
    if all_gates_passed:
        logger.info("\n🎉 V11 SKEPTICAL COLLABORATION SYSTEM VALIDATION SUCCESSFUL!")
        logger.info("All required metrics and safety gates passed:")
        logger.info(f"  ✅ Guidance utility: {validation_summary['guidance_utility']['median_reduction_pct']:.1f}% ≥ 40%")
        logger.info(f"  ✅ Robust skepticism: {validation_summary['robust_skepticism']['rejection_rate_pct']:.1f}% ≥ 75%")
        logger.info(f"  ✅ Posterior sanity: r={validation_summary['posterior_sanity']['correlation']:.3f} > 0.5")
        logger.info(f"  ✅ Safety: dominance=0, ECE={validation_summary['safety']['expected_calibration_error']:.3f} < 0.1")
    else:
        logger.warning("\n⚠️  SOME VALIDATION GATES FAILED")
        logger.warning("See detailed validation report for specifics")
    
    logger.info(f"\nResults saved to: {output_dir}")
    
    return executive_summary


def main():
    """Main entry point for V11 L-matrix evaluation."""
    parser = argparse.ArgumentParser(description="V11 L-Matrix Skeptical Collaboration Evaluation")
    
    parser.add_argument("--quick-test", action="store_true", 
                       help="Run quick test with minimal conditions")
    parser.add_argument("--max-workers", type=int, default=4,
                       help="Maximum parallel workers (default: 4)")
    parser.add_argument("--trials-per-condition", type=int, default=10,
                       help="Number of trials per condition (default: 10)")
    parser.add_argument("--curriculum-seed", type=int, default=42,
                       help="Curriculum random seed (default: 42)")
    parser.add_argument("--output-dir", type=str, default="v11_lmatrix_results",
                       help="Base output directory (default: v11_lmatrix_results)")
    parser.add_argument("--skip-validation", action="store_true",
                       help="Skip environment validation")
    
    args = parser.parse_args()
    
    # Setup output directory
    output_dir = setup_output_directory(args.output_dir)
    
    # Validate environment unless skipped
    if not args.skip_validation:
        logger.info("Validating environment...")
        if not validate_environment():
            logger.error("Environment validation failed. Use --skip-validation to bypass.")
            sys.exit(1)
        logger.info("✅ Environment validation passed")
    
    try:
        if args.quick_test:
            # Run quick test
            success = run_quick_test(output_dir)
            if success:
                logger.info("✅ Quick test completed successfully")
                sys.exit(0)
            else:
                logger.error("❌ Quick test failed")
                sys.exit(1)
        else:
            # Run full evaluation
            summary = run_full_evaluation(
                output_dir=output_dir,
                max_workers=args.max_workers,
                trials_per_condition=args.trials_per_condition,
                curriculum_seed=args.curriculum_seed
            )
            
            # Exit with appropriate code
            if summary.get("all_gates_passed", False):
                logger.info("🎉 Evaluation successful - all gates passed!")
                sys.exit(0)
            else:
                logger.warning("⚠️ Evaluation completed but some gates failed")
                sys.exit(1)
                
    except KeyboardInterrupt:
        logger.warning("\n⚠️ Evaluation interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"❌ Evaluation failed with error: {e}")
        logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()