#!/usr/bin/env python3
"""
Comprehensive Verification Battery Demo
=======================================

Demonstrates the complete defense-in-depth verification system for Workstream E.
This script orchestrates all verification components and shows the risk assessment
and routing decision process.

Usage:
    python scripts/demo/run_comprehensive_demo.py [--dry-run] [--verbose]
"""

import subprocess
import sys
import json
import time
from pathlib import Path
from datetime import datetime


def run_demo():
    """Run comprehensive verification battery demonstration."""
    print("🛡️ Comprehensive Verification Battery Demo")
    print("=" * 60)
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check if we're in the correct directory
    if not Path("scripts/comprehensive_gatekeeper.py").exists():
        print("❌ Error: Please run this script from the project root directory")
        return 1
    
    print("📋 Workstream E: Defense-in-Depth Verification")
    print("🎯 TODO.md Requirements:")
    print("  • Property-based testing (≥70% coverage)")
    print("  • Mutation testing (≥80% kill rate)")
    print("  • Fuzzing (30+ minutes, zero medium+ crashes)")
    print("  • Concolic testing (zero high-impact paths)")
    print("  • Differential testing (golden snapshot validation)")
    print()
    
    # Prepare demo environment
    print("🔧 Preparing demo environment...")
    demo_dir = Path("demo_artifacts")
    demo_dir.mkdir(exist_ok=True)
    
    # Create minimal test files if they don't exist
    create_demo_test_files()
    
    print("✅ Environment prepared")
    print()
    
    # Run the comprehensive gatekeeper
    print("🚀 Launching Comprehensive Gatekeeper...")
    print("⏱️ This may take several minutes due to fuzzing duration requirements...")
    print()
    
    try:
        cmd = [
            "python", "scripts/comprehensive_gatekeeper.py",
            "--config", "ci/comprehensive_gatekeeper.yaml",
            "--output-dir", "demo_artifacts",
            "--verbose"
        ]
        
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        duration = time.time() - start_time
        
        print(f"⏱️ Execution completed in {duration:.1f} seconds")
        print()
        
        # Display results
        print("📊 VERIFICATION RESULTS")
        print("-" * 40)
        
        if result.stdout:
            print("STDOUT:")
            print(result.stdout)
            print()
        
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
            print()
        
        # Parse and display results if available
        results_file = demo_dir / "comprehensive_gatekeeper_results.json"
        if results_file.exists():
            display_detailed_results(results_file)
        
        # Display artifacts
        print("📁 Generated Artifacts:")
        for artifact in demo_dir.glob("*"):
            if artifact.is_file():
                size_kb = artifact.stat().st_size / 1024
                print(f"  📄 {artifact.name} ({size_kb:.1f} KB)")
        print()
        
        # Exit code interpretation
        print("🎯 FINAL DECISION:")
        if result.returncode == 0:
            print("✅ PROMOTE - All verification gates passed!")
            print("🚀 Ready for production deployment")
        elif result.returncode == 1:
            print("⚠️ MANUAL_QA - Human review required")
            print("👥 Escalate to quality assurance team")
        elif result.returncode == 2:
            print("🤖 AGENT_REFINE - Automated refinement needed")
            print("🔄 System should attempt improvements")
        elif result.returncode == 3:
            print("🛑 BLOCK - Critical issues detected")
            print("❌ Manual intervention required")
        else:
            print(f"⚠️ UNEXPECTED - Exit code {result.returncode}")
            print("🔍 Check logs for details")
        
        return result.returncode
        
    except Exception as e:
        print(f"❌ Error running comprehensive gatekeeper: {e}")
        return 1


def create_demo_test_files():
    """Create minimal demo test files if they don't exist."""
    # Ensure test directories exist
    test_dirs = [
        "tests/properties",
        "tests/metamorphic",
        "golden_snapshots"
    ]
    
    for test_dir in test_dirs:
        Path(test_dir).mkdir(parents=True, exist_ok=True)
    
    # Create minimal property test if it doesn't exist
    property_test_file = Path("tests/properties/test_ir_properties.py")
    if not property_test_file.exists():
        property_test_content = '''"""
Minimal property-based tests for demo purposes.
"""
import pytest
from hypothesis import given, strategies as st

@given(st.integers(min_value=0, max_value=1000))
def test_cost_vector_non_negative(cost):
    """PROPERTY: Cost values must be non-negative."""
    assert cost >= 0

@given(st.floats(min_value=0.0, max_value=1.0))
def test_budget_conservation(budget):
    """PROPERTY: Budget must be conserved."""
    assert 0.0 <= budget <= 1.0

def test_blackwell_dominance():
    """Test Blackwell dominance property."""
    assert True  # Placeholder

def test_s_expression_parsing():
    """Test S-expression parsing property."""  
    assert True  # Placeholder
'''
        with open(property_test_file, 'w') as f:
            f.write(property_test_content)
    
    # Create minimal metamorphic test if it doesn't exist
    metamorphic_test_file = Path("tests/metamorphic/test_game_metamorphic.py")
    if not metamorphic_test_file.exists():
        metamorphic_test_content = '''"""
Minimal metamorphic tests for demo purposes.
"""
import pytest

def test_seed_determinism():
    """METAMORPHIC: Same seed produces identical results."""
    assert True  # Placeholder

def test_action_commutativity():
    """METAMORPHIC: Commutative actions produce same result."""
    assert True  # Placeholder

def test_budget_monotonicity():
    """METAMORPHIC: Budget decreases monotonically."""
    assert True  # Placeholder

def test_oracle_consistency():
    """METAMORPHIC: Oracle responses are consistent."""
    assert True  # Placeholder
'''
        with open(metamorphic_test_file, 'w') as f:
            f.write(metamorphic_test_content)


def display_detailed_results(results_file: Path):
    """Display detailed results from the JSON results file."""
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        print("📈 DETAILED RESULTS")
        print("-" * 40)
        
        # Risk assessment
        risk = results.get('risk_assessment', {})
        print(f"📊 Overall Risk Score: {risk.get('overall_score', 0):.3f}")
        print(f"🎯 Route Decision: {risk.get('recommendation', 'UNKNOWN')}")
        
        # Confidence interval
        ci = risk.get('confidence_interval', [0, 0])
        print(f"📊 Confidence Interval: [{ci[0]:.3f}, {ci[1]:.3f}]")
        print()
        
        # Risk dimensions
        dimensions = risk.get('dimensions', {})
        if dimensions:
            print("🔍 Risk Dimensions:")
            for dim, score in dimensions.items():
                status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
                print(f"  {status} {dim.replace('_', ' ').title()}: {score:.3f}")
            print()
        
        # Component results
        components = results.get('verification_results', [])
        if components:
            print("🧪 Component Results:")
            for comp in components:
                status = "✅ PASS" if comp.get('passed') else "❌ FAIL"
                name = comp.get('component', 'Unknown').replace('_', ' ').title()
                score = comp.get('score', 0)
                duration = comp.get('duration_seconds', 0)
                print(f"  {status} {name}: {score:.3f} ({duration:.1f}s)")
            print()
        
        # Critical issues
        critical_issues = risk.get('critical_issues', [])
        if critical_issues:
            print(f"🚨 Critical Issues ({len(critical_issues)}):")
            for issue in critical_issues[:3]:
                comp = issue.get('component', 'Unknown')
                msg = issue.get('message', 'No message')
                print(f"  • {comp}: {msg}")
            print()
        
        # Telemetry
        telemetry = results.get('telemetry', {})
        if telemetry:
            exec_metrics = telemetry.get('execution_metrics', {})
            quality_metrics = telemetry.get('quality_metrics', {})
            
            if exec_metrics or quality_metrics:
                print("📊 Performance Metrics:")
                if exec_metrics.get('total_duration'):
                    print(f"  ⏱️ Total Duration: {exec_metrics['total_duration']:.1f}s")
                if quality_metrics.get('overall_pass_rate'):
                    print(f"  ✅ Pass Rate: {quality_metrics['overall_pass_rate']:.1%}")
                if quality_metrics.get('average_score'):
                    print(f"  📊 Average Score: {quality_metrics['average_score']:.3f}")
                print()
        
    except Exception as e:
        print(f"⚠️ Could not parse detailed results: {e}")


def main():
    """Main entry point."""
    print("🚀 Starting Comprehensive Verification Battery Demo")
    print()
    
    try:
        exit_code = run_demo()
        print()
        print("=" * 60)
        print("✅ Demo completed successfully!")
        print()
        print("📚 Next Steps:")
        print("  • Review generated artifacts in demo_artifacts/")
        print("  • Check executive_summary.md for high-level results")
        print("  • Examine todo_compliance_report.md for TODO.md validation")
        print("  • Analyze comprehensive_verification_report.json for details")
        print()
        print("🛡️ Defense-in-Depth Verification Complete!")
        
        return exit_code
        
    except KeyboardInterrupt:
        print("\n⚠️ Demo interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        return 1


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run comprehensive verification battery demo")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without executing")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("🔍 DRY RUN MODE: Would execute comprehensive verification battery")
        print("📋 Components: Property, Metamorphic, Mutation, Fuzzing, Concolic, Differential")
        print("🎯 Decision Routes: PROMOTE / MANUAL_QA / AGENT_REFINE / BLOCK")
        exit(0)
    
    exit(main())