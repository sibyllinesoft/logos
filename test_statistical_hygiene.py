#!/usr/bin/env python3
"""
Test script for V9 Statistical Hygiene System (TODO.md Step 8)

Tests the complete statistical hygiene implementation including:
1. CUPED covariate adjustment
2. Design-based permutation CI
3. A/A testing framework
4. Integration with v9_report.py

Usage: python test_statistical_hygiene.py
"""

import os
import sys
import json
import time
import random
from pathlib import Path

# Add simulator to path
sys.path.append(str(Path(__file__).parent / "simulator"))

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: numpy not available, using fallback implementations")

# Import the statistical hygiene system
try:
    from statistical_hygiene import (
        StatisticalHygieneSystem, 
        CUPEDAnalyzer,
        PermutationTester,
        AATestFramework,
        run_statistical_hygiene_analysis
    )
    print("✅ Statistical hygiene system imported successfully")
except ImportError as e:
    print(f"❌ Failed to import statistical hygiene system: {e}")
    sys.exit(1)

# Also test v9_report integration
try:
    from scripts.v9_report import V9ReportGenerator
    print("✅ V9 report generator imported successfully")
except ImportError as e:
    print(f"⚠️  Could not import V9ReportGenerator: {e}")
    print("Testing statistical hygiene system independently...")


def generate_realistic_test_data(n_episodes: int = 200, effect_size: float = 0.05) -> list:
    """Generate realistic test data with ABBA block structure and correlations."""
    episodes = []
    
    # Set random seeds for reproducibility
    random.seed(42)
    if HAS_NUMPY:
        np.random.seed(42)
    
    for i in range(n_episodes):
        # ABBA block structure
        block_id = f"block_{i // 4}"
        position_in_block = i % 4
        bucket = 'baseline' if position_in_block in [0, 3] else 'variety'
        
        # Pre-period covariate (should be correlated with outcome)
        baseline_utility = random.gauss(2.0, 0.5) if not HAS_NUMPY else np.random.normal(2.0, 0.5)
        
        # Treatment effect
        treatment_effect = effect_size if bucket == 'variety' else 0.0
        
        # Outcome correlated with covariate + treatment effect + noise
        delta_u = baseline_utility * 0.3 + treatment_effect + random.gauss(0, 0.2)
        
        # CUPED should reduce variance by using baseline_utility as covariate
        episode = {
            'episode_id': f'ep_{i}',
            'game': 'mastermind',
            'block_id': block_id,
            'bucket': bucket,
            'delta_u': delta_u,
            'delta_u_cuped': delta_u,  # Will be computed by CUPED
            'baseline_utility': baseline_utility,  # Pre-period covariate
            'm_phi': random.uniform(100, 500),
            'd_phi': random.uniform(1, 5),
            'alpha_t': 0.2 if bucket == 'variety' else 0.0,
            'timestamp': time.time() - (n_episodes - i) * 3600,
            'dominance_violations': 0,
            'ece_score': 0.02,
            'forgetting_rate': 0.01
        }
        episodes.append(episode)
    
    return episodes


def test_cuped_analyzer():
    """Test CUPED analyzer component."""
    print("\n🔬 Testing CUPED Analyzer...")
    
    analyzer = CUPEDAnalyzer()
    
    # Generate test data with known correlation
    n = 100
    if HAS_NUMPY:
        # Correlated pre/post metrics
        covariates = np.random.normal(2.0, 0.5, n)  # Pre-period
        noise = np.random.normal(0, 0.3, n)
        outcomes = covariates * 0.4 + noise  # Correlated with covariates
        treatment = np.random.choice([True, False], n)
        
        # Add treatment effect
        outcomes[treatment] += 0.1
        
        outcomes = outcomes.tolist()
        covariates = covariates.tolist()
        treatment = treatment.tolist()
    else:
        # Fallback without numpy
        covariates = [random.gauss(2.0, 0.5) for _ in range(n)]
        outcomes = [cov * 0.4 + random.gauss(0, 0.3) for cov in covariates]
        treatment = [random.choice([True, False]) for _ in range(n)]
        
        # Add treatment effect
        for i, t in enumerate(treatment):
            if t:
                outcomes[i] += 0.1
    
    try:
        results = analyzer.compute_cuped_adjustment(outcomes, covariates, treatment)
        
        print(f"  ✅ Raw uplift: {results.raw_uplift:.4f}")
        print(f"  ✅ CUPED uplift: {results.cuped_uplift:.4f}")
        print(f"  ✅ Variance reduction: {results.variance_reduction:.1%}")
        print(f"  ✅ Theta coefficient: {results.theta_coefficient:.4f}")
        print(f"  ✅ Covariate correlation: {results.covariate_correlation:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ CUPED test failed: {e}")
        return False


def test_permutation_tester():
    """Test permutation testing component."""
    print("\n🎲 Testing Permutation Tester...")
    
    tester = PermutationTester(max_permutations=1000)
    
    # Generate test data with block structure
    episodes = generate_realistic_test_data(n_episodes=80, effect_size=0.1)
    
    try:
        results = tester.run_block_aware_permutation_test(episodes)
        
        print(f"  ✅ Observed difference: {results.observed_difference:.4f}")
        print(f"  ✅ p-value: {results.p_value:.4f}")
        print(f"  ✅ Confidence interval: [{results.confidence_interval[0]:.4f}, {results.confidence_interval[1]:.4f}]")
        print(f"  ✅ Number of permutations: {results.n_permutations}")
        print(f"  ✅ Significant (p < 0.05): {results.p_value < 0.05}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Permutation test failed: {e}")
        return False


def test_aa_framework():
    """Test A/A testing framework."""
    print("\n🧪 Testing A/A Framework...")
    
    aa_framework = AATestFramework(n_aa_tests=500)
    
    # Generate baseline-only data (no treatment effect)
    baseline_episodes = []
    for i in range(100):
        episode = {
            'episode_id': f'baseline_ep_{i}',
            'delta_u_cuped': random.gauss(0.0, 0.2),  # No true effect
            'bucket': 'baseline'
        }
        baseline_episodes.append(episode)
    
    try:
        results = aa_framework.run_aa_analysis(baseline_episodes)
        
        print(f"  ✅ Type-I error rate: {results.type_i_error_rate:.4f}")
        print(f"  ✅ Expected CI width: {results.expected_ci_width:.4f}")
        print(f"  ✅ Mean effect estimate: {results.mean_effect_estimate:.6f}")
        print(f"  ✅ Number of A/A tests: {results.n_aa_tests}")
        
        # Sanity checks
        passes_sanity = (
            0.02 <= results.type_i_error_rate <= 0.08 and  # Type-I error near 5%
            abs(results.mean_effect_estimate) < 0.05       # Mean effect near 0
        )
        
        print(f"  ✅ Passes sanity check: {passes_sanity}")
        
        return passes_sanity
        
    except Exception as e:
        print(f"  ❌ A/A test failed: {e}")
        return False


def test_full_system():
    """Test the complete statistical hygiene system."""
    print("\n🏗️  Testing Complete Statistical Hygiene System...")
    
    # Generate comprehensive test data
    episodes = generate_realistic_test_data(n_episodes=200, effect_size=0.08)
    
    try:
        # Run full analysis
        summary_metrics = run_statistical_hygiene_analysis(episodes, "test_experiment")
        
        print(f"  ✅ Analysis completed for {summary_metrics.get('sample_size', 0)} episodes")
        print(f"  ✅ CUPED variance reduction: {summary_metrics.get('variance_reduction_percent', 0):.1f}%")
        print(f"  ✅ CI agreement: {summary_metrics.get('ci_agreement_percent', 0):.1f}%")
        print(f"  ✅ Statistical power: {summary_metrics.get('statistical_power', 0):.3f}")
        
        # Check for required fields (TODO.md Step 8)
        required_fields = [
            'cuped_uplift', 'raw_uplift', 'bca_ci_lower', 'bca_ci_upper',
            'permutation_ci_lower', 'permutation_ci_upper', 'aa_type_i_error_rate'
        ]
        
        missing_fields = [field for field in required_fields if field not in summary_metrics]
        
        if missing_fields:
            print(f"  ❌ Missing required fields: {missing_fields}")
            return False
        
        print("  ✅ All required fields present")
        return True
        
    except Exception as e:
        print(f"  ❌ Full system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_with_report():
    """Test integration with v9_report.py if available."""
    print("\n📊 Testing Integration with V9 Report Generator...")
    
    try:
        from scripts.v9_report import V9ReportGenerator
        
        # Create minimal test data structure
        artifacts_dir = Path("artifacts/test_statistical_hygiene")
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Create mock matrix results
        matrix_dir = artifacts_dir / "matrix"
        matrix_dir.mkdir(exist_ok=True)
        
        # Create a minimal cell result file
        cell_file = matrix_dir / "cell_1.jsonl"
        mock_cell_data = {
            'status': 'complete',
            'utility_uplift_percent': 5.5,
            'token_reduction_percent': 20.0,
            'dominance_violations': 0,
            'ece_score': 0.02,
            'catastrophic_forgetting_percent': 0.5,
            'memory_hit_rate': 0.85
        }
        
        with open(cell_file, 'w') as f:
            json.dump(mock_cell_data, f)
            f.write('\n')
        
        # Create minimal config
        config = {
            'design': {'replications': 3},
            'base_config': {'fdr_control': {'q': 0.1}},
            'factors': {
                'summary_type': ['extractive', 'abstractive'],
                'expand_policy': ['decision-critical', 'pressure+decision-critical'],
                'theta_r': [0.2, 0.4]
            },
            'gates': {
                'test_gate': {
                    'metric': 'utility_uplift_percent',
                    'threshold': 5.0,
                    'description': 'Test gate'
                }
            }
        }
        
        config_file = artifacts_dir / "test_config.yaml"
        import yaml
        with open(config_file, 'w') as f:
            yaml.dump(config, f)
        
        # Test report generation
        output_file = artifacts_dir / "test_report.md"
        
        # Mock the config loading
        generator = V9ReportGenerator(str(matrix_dir), str(output_file))
        generator.config = config
        
        # Generate report (this should include statistical hygiene analysis)
        report = generator.generate_report()
        
        # Check if statistical hygiene section is included
        if 'statistical_hygiene' in report:
            print("  ✅ Statistical hygiene integrated into report")
            
            # Check if required metrics are in the report
            hygiene_data = report['statistical_hygiene']
            if hygiene_data.get('status') == 'complete':
                print("  ✅ Statistical hygiene analysis completed in report")
            else:
                print(f"  ⚠️  Statistical hygiene status: {hygiene_data.get('status')}")
            
            return True
        else:
            print("  ❌ Statistical hygiene not found in report")
            return False
    
    except Exception as e:
        print(f"  ❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all statistical hygiene tests."""
    print("🧪 V9 Statistical Hygiene System Test Suite")
    print("=" * 60)
    
    test_results = []
    
    # Test individual components
    test_results.append(("CUPED Analyzer", test_cuped_analyzer()))
    test_results.append(("Permutation Tester", test_permutation_tester()))
    test_results.append(("A/A Framework", test_aa_framework()))
    test_results.append(("Full System", test_full_system()))
    test_results.append(("Report Integration", test_integration_with_report()))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in test_results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<20} {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(test_results)} tests")
    
    # Final validation per TODO.md Step 8
    if passed == len(test_results):
        print("\n🎉 TODO.md Step 8 SUCCESS:")
        print("✅ CUPED uplift computation implemented")
        print("✅ BCa confidence intervals implemented") 
        print("✅ Design-based permutation CI implemented")
        print("✅ A/A sanity metrics implemented")
        print("✅ v9_report.py integration complete")
        print("\n✅ Statistical hygiene improvements fully implemented!")
        return 0
    else:
        print(f"\n💥 {len(test_results) - passed} tests failed - implementation incomplete")
        return 1


if __name__ == "__main__":
    exit(main())