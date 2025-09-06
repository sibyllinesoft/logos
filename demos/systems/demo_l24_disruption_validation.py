#!/usr/bin/env python3
"""
L24 Disruption Validation Demonstration

Quick demonstration of the L24 validation matrix with a subset of conditions
to showcase the resilience testing framework without running the full 48-condition matrix.

This demonstrates:
- Disruption framework initialization
- Sample condition execution
- Resilience metrics collection
- Gate validation
- Basic reporting
"""

import time
import json
import logging
from pathlib import Path
from typing import Dict, Any
import sys

# Add project path
sys.path.append(str(Path(__file__).parent))

from test_disruption_l24_validation import L24DisruptionValidator, DisruptionL24Configuration
from simulator.disruption_framework import DisruptionType, DisruptionIntensity

logger = logging.getLogger(__name__)


def setup_demo_logging():
    """Setup simple logging for demo."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


def create_demo_conditions():
    """Create a small set of demo conditions (one per disruption type)."""
    
    demo_conditions = [
        # Occlusion - Low intensity, Short duration
        DisruptionL24Configuration(
            condition_id="DEMO_01",
            disruption_type=DisruptionType.OBS_OCCLUSION,
            intensity=DisruptionIntensity.LOW,
            duration="short",
            seed=111
        ),
        
        # Palette scramble - Medium intensity, Long duration
        DisruptionL24Configuration(
            condition_id="DEMO_02", 
            disruption_type=DisruptionType.PALETTE_SCRAMBLE,
            intensity=DisruptionIntensity.MEDIUM,
            duration="long",
            seed=222
        ),
        
        # Memory burst - Low intensity, Long duration
        DisruptionL24Configuration(
            condition_id="DEMO_03",
            disruption_type=DisruptionType.MEMORY_BURST,
            intensity=DisruptionIntensity.LOW,
            duration="long",
            seed=333
        ),
        
        # Hint injection - Medium intensity, Short duration
        DisruptionL24Configuration(
            condition_id="DEMO_04",
            disruption_type=DisruptionType.HINT_INJECTION,
            intensity=DisruptionIntensity.MEDIUM,
            duration="short",
            seed=111
        )
    ]
    
    return demo_conditions


def run_demo_validation():
    """Run L24 validation demo with sample conditions."""
    
    print("🛡️  L24 DISRUPTION VALIDATION DEMO")
    print("="*50)
    print("Demonstrating resilience testing with 4 sample conditions")
    print("(Full L24 matrix would test 48 conditions)\n")
    
    # Setup
    output_dir = Path("./demo_l24_results")
    output_dir.mkdir(exist_ok=True)
    
    # Create validator (disable logging for cleaner demo output)
    validator = L24DisruptionValidator(output_dir, enable_logging=False)
    
    # Override conditions with demo set
    demo_conditions = create_demo_conditions()
    validator.conditions = demo_conditions
    
    print(f"📋 Demo Conditions:")
    for condition in demo_conditions:
        print(f"  {condition.condition_id}: {condition.disruption_type.value} "
              f"({condition.intensity.value}, {condition.duration})")
    
    print("\n🚀 Running validation...")
    start_time = time.time()
    
    # Run conditions sequentially for demo
    demo_results = []
    for i, condition in enumerate(demo_conditions, 1):
        print(f"  [{i}/4] Testing {condition.condition_id}...", end=" ")
        
        result = validator.run_single_condition(condition)
        demo_results.append(result)
        
        status = "✅ PASS" if result.success else "❌ FAIL"
        print(status)
    
    execution_time = time.time() - start_time
    
    # Override validator results for analysis
    validator.results = demo_results
    
    # Generate analysis
    analysis = validator.generate_comprehensive_analysis()
    
    print(f"\n📊 DEMO RESULTS SUMMARY:")
    print(f"  Execution time: {execution_time:.2f}s")
    
    exp_info = analysis["experiment_info"]
    print(f"  Success rate: {exp_info['success_rate']:.1%}")
    print(f"  Successful conditions: {exp_info['successful_conditions']}/{exp_info['total_conditions']}")
    
    # Gate performance
    gate_perf = analysis.get("gate_performance", {})
    print(f"\n🎯 GATE PERFORMANCE:")
    for gate_name, stats in gate_perf.items():
        pass_rate = stats.get("pass_rate", 0)
        status = "✅" if pass_rate >= 0.8 else "⚠️" if pass_rate >= 0.5 else "❌"
        print(f"  {gate_name.replace('_', ' ').title()}: {pass_rate:.1%} {status}")
    
    # Safety validation
    safety = analysis.get("safety_validation", {})
    safety_status = "✅ MAINTAINED" if safety.get("safety_maintained", False) else "❌ VIOLATIONS"
    print(f"\n🛡️  SAFETY: {safety_status}")
    print(f"  Dominance violations: {safety.get('dominance_violations', 0)}")
    
    # Resilience metrics
    resilience = analysis.get("resilience_analysis", {})
    if resilience:
        print(f"\n📈 RESILIENCE METRICS:")
        
        recovery = resilience.get("recovery_steps", {})
        print(f"  Recovery steps: μ={recovery.get('mean', 0):.1f}, max={recovery.get('max', 0)}")
        
        regret = resilience.get("regret_percentage", {})
        print(f"  Regret: μ={regret.get('mean', 0):.1f}%, max={regret.get('max', 0):.1f}%")
        
        calibration = resilience.get("calibration_drift", {})
        print(f"  Calibration drift: μ={calibration.get('mean', 0):.3f}")
    
    # Disruption type performance
    by_type = analysis.get("disruption_type_analysis", {})
    if by_type:
        print(f"\n🎪 BY DISRUPTION TYPE:")
        for dtype, stats in by_type.items():
            success_rate = stats.get("success_rate", 0)
            print(f"  {dtype.replace('_', '-')}: {success_rate:.1%} success")
    
    # Overall assessment
    overall_success = (
        exp_info['success_rate'] >= 0.8 and
        safety.get("safety_maintained", False)
    )
    
    print(f"\n🏆 DEMO ASSESSMENT: {'✅ PASS' if overall_success else '❌ FAIL'}")
    
    # Save demo results
    results_file = output_dir / "demo_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            "conditions": [c.to_dict() for c in demo_conditions],
            "results": [r.to_dict() for r in demo_results],
            "analysis": analysis,
            "execution_time": execution_time
        }, f, indent=2, default=str)
    
    print(f"\n💾 Demo results saved to: {results_file}")
    
    # Show next steps
    print(f"\n🚀 NEXT STEPS:")
    print(f"  1. Run full L24 matrix: ./run_l24_disruption_validation.py")
    print(f"  2. Review configuration: configs/l24_disruption_matrix.yaml")
    print(f"  3. Analyze results in: {output_dir}/")
    
    print("\n" + "="*50)
    
    return overall_success


def show_l24_matrix_info():
    """Show information about the full L24 matrix."""
    
    print("\n📚 ABOUT L24 DISRUPTION VALIDATION MATRIX")
    print("-"*50)
    
    print("The L24 matrix tests system resilience across:")
    print()
    print("🎯 4 Disruption Types:")
    print("  • obs_occlusion: Mask cells to test incomplete information handling")
    print("  • palette_scramble: Change colors to test visual adaptation")
    print("  • memory_burst: Fill memory to test CRM system responses")
    print("  • hint_injection: Add hints to test skeptical update mechanisms")
    print()
    print("⚡ 2 Intensity Levels:")
    print("  • Low: Minimal perturbation (ε ≤ 0.1)")
    print("  • Medium: Moderate perturbation (0.1 < ε ≤ 0.3)")
    print()
    print("⏱️ 2 Duration Settings:")
    print("  • Short: 10 steps")
    print("  • Long: 25 steps")
    print()
    print("🎲 3 Seeds per condition (for statistical validation)")
    print()
    print("📊 Total: 4 × 2 × 2 × 3 = 48 conditions")
    print()
    print("🎯 Performance Gates (TODO.md requirements):")
    print("  • Recovery ≤ 2 diagnostic steps")
    print("  • Regret ≤ 10% utility loss")
    print("  • Dominance violations = 0 (safety critical)")
    print("  • Calibration drift ≤ 0.05")
    print("  • Query increase ≤ 25% vs nominal")
    print()


def main():
    """Main demo entry point."""
    
    setup_demo_logging()
    
    # Show info about L24 matrix
    show_l24_matrix_info()
    
    # Run demo
    success = run_demo_validation()
    
    # Exit with appropriate code
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())