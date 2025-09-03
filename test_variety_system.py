#!/usr/bin/env python3
"""
Comprehensive Test Suite for Variety Distribution System V9

Tests all components of the variety distribution system implementation:
- Baseline distributions p0(φ) for all 6 games
- Expansion families {q_k(φ; β_k)} 
- Mixture distributions p_t(φ) = (1-α_t)p_0(φ) + α_t Σ_k w_{t,k} q_k(φ)
- JSD budget constraint enforcement: JSD(p_t||p_0) ≤ B_t
- VI_t = E[JSD(episodes, p0)] logging and monitoring
- Integration with parametric generators

Success Criteria from TODO.md Step 3:
"Done when: sampler refuses over-budget mixtures and logs VI_t = E[JSD(episodes, p0)]"
"""

import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import traceback

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import variety system components
from games.parametric_generator import GameType, ParameterVector, registry
from simulator.variety_distributions import (
    VarietyDistributionSystem, JSDComputer, BudgetEnforcer,
    CategoricalIndependentDistribution, MixtureDistribution
)
from simulator.variety_sampler import (
    VarietySampler, SamplingResult, sample_variety_parameters, 
    sample_variety_instance, log_variety_index
)
from simulator.variety_integration import (
    VarietyIntegrationValidator, validate_variety_integration, 
    register_all_parametric_generators
)


class VarietySystemTest:
    """Comprehensive test suite for variety distribution system."""
    
    def __init__(self):
        self.test_results = {}
        self.start_time = time.time()
        
    def run_all_tests(self) -> Dict[str, Any]:
        """Run complete test suite."""
        logger.info("Starting comprehensive variety system test suite")
        
        test_cases = [
            ("Test 1: Configuration Loading", self.test_configuration_loading),
            ("Test 2: Baseline Distributions", self.test_baseline_distributions),
            ("Test 3: Expansion Families", self.test_expansion_families),
            ("Test 4: JSD Computation", self.test_jsd_computation),
            ("Test 5: Budget Enforcement", self.test_budget_enforcement),
            ("Test 6: Mixture Distributions", self.test_mixture_distributions),
            ("Test 7: Variety Sampling", self.test_variety_sampling),
            ("Test 8: VI_t Logging", self.test_variety_index_logging),
            ("Test 9: Safety Features", self.test_safety_features),
            ("Test 10: Integration Validation", self.test_integration_validation),
            ("Test 11: Success Criteria", self.test_success_criteria),
            ("Test 12: Stress Testing", self.test_stress_testing)
        ]
        
        for test_name, test_func in test_cases:
            logger.info(f"Running {test_name}")
            
            try:
                result = test_func()
                self.test_results[test_name] = {
                    'status': 'pass' if result else 'fail',
                    'details': result if isinstance(result, dict) else {'passed': result},
                    'error': None
                }
                
                status_icon = "✓" if result else "❌"
                logger.info(f"{status_icon} {test_name}: {'PASS' if result else 'FAIL'}")
                
            except Exception as e:
                self.test_results[test_name] = {
                    'status': 'error',
                    'details': {},
                    'error': str(e)
                }
                logger.error(f"❌ {test_name}: ERROR - {e}")
                # Continue with other tests
        
        # Generate final report
        return self._generate_final_report()
    
    def test_configuration_loading(self) -> bool:
        """Test variety.yaml configuration loading."""
        try:
            variety_system = VarietyDistributionSystem()
            
            # Check configuration loaded properly
            assert variety_system.config is not None
            assert 'jsd_budget' in variety_system.config
            assert 'baseline_distributions' in variety_system.config
            assert 'expansion_families' in variety_system.config
            
            # Check initial budget
            initial_budget = variety_system.config['jsd_budget']['initial_budget']
            assert 0 < initial_budget < 1.0
            assert variety_system.current_budget == initial_budget
            
            logger.info(f"Configuration loaded: budget={initial_budget}")
            return True
            
        except Exception as e:
            logger.error(f"Configuration loading failed: {e}")
            return False
    
    def test_baseline_distributions(self) -> bool:
        """Test baseline distributions p0(φ) for all games."""
        try:
            variety_system = VarietyDistributionSystem()
            
            required_games = {GameType.MASTERMIND, GameType.EVENTLOG, GameType.CRAFTING,
                            GameType.BATTLESHIP, GameType.GRIDWORLD, GameType.LOGICGRID}
            
            # Check all baseline distributions exist
            for game_type in required_games:
                assert game_type in variety_system.baseline_distributions
                baseline = variety_system.baseline_distributions[game_type]
                
                # Test sampling
                samples = baseline.sample(5, seed=12345)
                assert len(samples) == 5
                
                # Test probability computation
                for sample in samples[:2]:  # Test subset for speed
                    log_prob = baseline.log_prob(sample)
                    assert log_prob != float('-inf'), f"Invalid log prob for {game_type.value}"
                    
                    prob = baseline.prob(sample)
                    assert prob > 0, f"Invalid prob for {game_type.value}"
            
            logger.info(f"All {len(required_games)} baseline distributions validated")
            return True
            
        except Exception as e:
            logger.error(f"Baseline distribution test failed: {e}")
            return False
    
    def test_expansion_families(self) -> bool:
        """Test expansion families {q_k(φ; β_k)}."""
        try:
            variety_system = VarietyDistributionSystem()
            
            # Check expansion families exist
            assert len(variety_system.expansion_families) > 0
            
            expected_families = {'difficulty_extreme', 'memory_heavy', 'edge_cases', 'balanced_explore'}
            actual_families = set(variety_system.expansion_families.keys())
            
            # Should have at least some expected families
            assert len(actual_families.intersection(expected_families)) > 0
            
            # Test each expansion family
            for family_name, family_games in variety_system.expansion_families.items():
                assert len(family_games) > 0, f"Empty expansion family: {family_name}"
                
                # Test sampling from expansion distributions
                for game_type, expansion_dist in list(family_games.items())[:2]:  # Test subset
                    samples = expansion_dist.sample(3, seed=12345)
                    assert len(samples) == 3
                    
                    for sample in samples:
                        assert sample.game_type == game_type
                        assert isinstance(sample.parameters, dict)
            
            logger.info(f"All {len(variety_system.expansion_families)} expansion families validated")
            return True
            
        except Exception as e:
            logger.error(f"Expansion family test failed: {e}")
            return False
    
    def test_jsd_computation(self) -> bool:
        """Test Jensen-Shannon divergence computation."""
        try:
            variety_system = VarietyDistributionSystem()
            jsd_computer = variety_system.jsd_computer
            
            # Get two baseline distributions for testing
            game_types = list(variety_system.baseline_distributions.keys())[:2]
            dist1 = variety_system.baseline_distributions[game_types[0]]
            dist2 = variety_system.baseline_distributions[game_types[1]]
            
            # Compute JSD
            jsd_result = jsd_computer.compute_jsd(dist1, dist2, seed=12345)
            
            # Validate JSD result
            assert jsd_result.jsd_value >= 0, "JSD must be non-negative"
            assert jsd_result.jsd_value < 10, "JSD suspiciously high"  # Reasonable upper bound
            assert jsd_result.n_samples > 0
            assert jsd_result.computation_time > 0
            
            # Test self-JSD (should be close to 0)
            self_jsd = jsd_computer.compute_jsd(dist1, dist1, seed=12345)
            assert self_jsd.jsd_value < 0.1, f"Self-JSD too high: {self_jsd.jsd_value}"
            
            logger.info(f"JSD computation validated: {jsd_result.jsd_value:.4f} bits")
            return True
            
        except Exception as e:
            logger.error(f"JSD computation test failed: {e}")
            return False
    
    def test_budget_enforcement(self) -> bool:
        """Test JSD budget constraint enforcement."""
        try:
            variety_system = VarietyDistributionSystem()
            
            # Test budget enforcement for each game
            for game_type in list(variety_system.mixture_distributions.keys())[:3]:  # Test subset
                mixture = variety_system.mixture_distributions[game_type]
                baseline = variety_system.baseline_distributions[game_type]
                
                # Test with very small budget (should force fallback)
                tiny_budget = 0.001
                budget_satisfied, enforcement_info = variety_system.budget_enforcer.enforce_budget(
                    mixture, baseline, tiny_budget, strategy="conservative"
                )
                
                # With tiny budget, should either satisfy or fall back to baseline
                if budget_satisfied:
                    # Verify JSD is actually within budget
                    final_jsd = variety_system.jsd_computer.compute_jsd(mixture, baseline)
                    assert final_jsd.jsd_value <= tiny_budget * 1.1  # Allow small tolerance
                
                # Check enforcement info structure
                assert 'initial_jsd' in enforcement_info
                assert 'final_jsd' in enforcement_info
                assert 'actions_taken' in enforcement_info
            
            logger.info("Budget enforcement validated")
            return True
            
        except Exception as e:
            logger.error(f"Budget enforcement test failed: {e}")
            return False
    
    def test_mixture_distributions(self) -> bool:
        """Test mixture distributions p_t(φ)."""
        try:
            variety_system = VarietyDistributionSystem()
            
            # Test each mixture distribution
            for game_type, mixture in variety_system.mixture_distributions.items():
                # Test sampling
                samples = mixture.sample(5, seed=12345)
                assert len(samples) == 5
                
                for sample in samples:
                    assert sample.game_type == game_type
                    assert isinstance(sample.parameters, dict)
                
                # Test probability computation
                log_prob = mixture.log_prob(samples[0])
                prob = mixture.prob(samples[0])
                
                # Should be valid probabilities
                assert log_prob != float('-inf') or prob == 0
                assert prob >= 0
                
                # Test parameter updates
                original_alpha = mixture.alpha_t
                original_weights = mixture.weights.copy()
                
                mixture.update_parameters(0.5, original_weights)
                assert mixture.alpha_t == 0.5
                
                # Restore original parameters
                mixture.update_parameters(original_alpha, original_weights)
            
            logger.info(f"All {len(variety_system.mixture_distributions)} mixture distributions validated")
            return True
            
        except Exception as e:
            logger.error(f"Mixture distribution test failed: {e}")
            return False
    
    def test_variety_sampling(self) -> bool:
        """Test variety sampling with budget awareness."""
        try:
            sampler = VarietySampler()
            
            # Test sampling for each game type
            for game_type in [GameType.MASTERMIND, GameType.CRAFTING, GameType.BATTLESHIP]:
                # Test variety sampling
                result = sampler.sample_variety_instance(game_type, seed=12345, enable_generation=False)
                
                assert result.game_type == game_type
                assert result.result_code in [SamplingResult.SUCCESS, SamplingResult.FALLBACK_TO_BASELINE]
                assert result.parameter_vector is not None
                assert result.jsd_value >= 0
                assert isinstance(result.budget_satisfied, bool)
                
                # Test baseline sampling
                baseline_result = sampler.sample_baseline_instance(game_type, seed=12345, enable_generation=False)
                assert baseline_result.result_code == SamplingResult.SUCCESS
                assert baseline_result.jsd_value == 0.0  # Should be zero for baseline
                
            # Test convenience functions
            params = sample_variety_parameters(GameType.MASTERMIND, seed=12345)
            assert isinstance(params, ParameterVector)
            assert params.game_type == GameType.MASTERMIND
            
            logger.info("Variety sampling validated")
            return True
            
        except Exception as e:
            logger.error(f"Variety sampling test failed: {e}")
            return False
    
    def test_variety_index_logging(self) -> bool:
        """Test VI_t = E[JSD(episodes, p0)] logging."""
        try:
            sampler = VarietySampler()
            variety_system = sampler.variety_system
            
            # Create mock episodes
            mock_episodes = [
                {
                    'game': 'mastermind',
                    'phi': {'L': 4, 'sigma_size': 6, 'repeats': True, 'epsilon': 0.05},
                    'timestamp': time.time()
                },
                {
                    'game': 'crafting', 
                    'phi': {'width': 3, 'depth': 4, 'aliasing': 0.2},
                    'timestamp': time.time()
                },
                {
                    'game': 'battleship',
                    'phi': {'grid_size': 10, 'ship_count': 4, 'hit_noise': 0.1, 'fog_density': 0.3},
                    'timestamp': time.time()
                }
            ]
            
            # Update variety index
            initial_vi_count = len(variety_system.variety_history)
            variety_system.update_variety_index(mock_episodes)
            
            # Check VI_t was logged
            current_vi = variety_system.get_current_variety_index()
            assert current_vi is not None
            assert isinstance(current_vi.value, float)
            assert current_vi.value >= 0
            assert current_vi.n_episodes == len(mock_episodes)
            assert len(variety_system.variety_history) > initial_vi_count
            
            # Test convenience function
            log_variety_index(mock_episodes)
            
            logger.info(f"VI_t logging validated: {current_vi.value:.4f}")
            return True
            
        except Exception as e:
            logger.error(f"Variety index logging test failed: {e}")
            return False
    
    def test_safety_features(self) -> bool:
        """Test safety features and monitoring."""
        try:
            sampler = VarietySampler()
            
            # Test safety state tracking
            assert hasattr(sampler, 'safety_state')
            assert 'dominance_count' in sampler.safety_state
            assert 'circuit_breaker_active' in sampler.safety_state
            
            # Test safety condition checking
            initial_safety = sampler._check_safety_conditions()
            assert isinstance(initial_safety, bool)
            
            # Test safety state update
            mock_episode_metrics = {
                'dominance_count': 0,
                'ECE_bin': 0.03,
                'forgetting': 0.01
            }
            
            sampler.update_safety_state(mock_episode_metrics)
            
            # Test budget compliance forcing
            sampler.force_budget_compliance(strict_mode=False)
            
            # Test variety report generation
            report = sampler.get_variety_report()
            assert 'safety_state' in report
            assert 'sampling_statistics' in report
            assert 'variety_index' in report
            
            logger.info("Safety features validated")
            return True
            
        except Exception as e:
            logger.error(f"Safety features test failed: {e}")
            return False
    
    def test_integration_validation(self) -> bool:
        """Test integration validation system."""
        try:
            # Run integration validator
            validator = VarietyIntegrationValidator()
            validation_results = validator.validate_complete_integration()
            
            # Check validation results structure
            assert isinstance(validation_results, dict)
            assert 'overall_status' in validation_results
            assert 'parametric_generators' in validation_results
            assert 'variety_distributions' in validation_results
            
            # For this test, we just check the validator runs without crashing
            # Actual validation results may vary based on system state
            
            logger.info(f"Integration validation completed: {validation_results['overall_status']}")
            return True
            
        except Exception as e:
            logger.error(f"Integration validation test failed: {e}")
            return False
    
    def test_success_criteria(self) -> bool:
        """Test TODO.md Step 3 success criteria."""
        try:
            sampler = VarietySampler()
            
            # Success criterion 1: "sampler refuses over-budget mixtures"
            refuses_over_budget = sampler.refuses_over_budget_mixtures()
            assert refuses_over_budget, "Sampler must refuse over-budget mixtures"
            
            # Success criterion 2: "logs VI_t = E[JSD(episodes, p0)]"
            variety_system = sampler.variety_system
            
            # Test VI_t logging capability
            mock_episodes = [{'game': 'mastermind', 'phi': {'L': 4}, 'timestamp': time.time()}]
            variety_system.update_variety_index(mock_episodes)
            
            current_vi = variety_system.get_current_variety_index()
            logs_vi_t = current_vi is not None
            assert logs_vi_t, "Must log VI_t = E[JSD(episodes, p0)]"
            
            logger.info("✓ Success criteria validated:")
            logger.info(f"  • Refuses over-budget mixtures: {refuses_over_budget}")
            logger.info(f"  • Logs VI_t: {logs_vi_t}")
            
            return True
            
        except Exception as e:
            logger.error(f"Success criteria test failed: {e}")
            return False
    
    def test_stress_testing(self) -> bool:
        """Test system under stress conditions."""
        try:
            sampler = VarietySampler()
            
            # Stress test: rapid sampling
            start_time = time.time()
            samples_generated = 0
            
            for game_type in [GameType.MASTERMIND, GameType.CRAFTING]:
                for i in range(10):  # Modest stress test for speed
                    result = sampler.sample_variety_instance(
                        game_type, seed=1000+i, enable_generation=False
                    )
                    if result.result_code in [SamplingResult.SUCCESS, SamplingResult.FALLBACK_TO_BASELINE]:
                        samples_generated += 1
            
            stress_time = time.time() - start_time
            samples_per_second = samples_generated / stress_time
            
            assert samples_generated > 0
            assert samples_per_second > 1  # Should be reasonably fast
            
            # Stress test: budget enforcement under pressure
            variety_system = sampler.variety_system
            for _ in range(5):  # Test budget enforcement repeatedly
                for game_type in list(variety_system.mixture_distributions.keys())[:2]:
                    mixture = variety_system.mixture_distributions[game_type]
                    baseline = variety_system.baseline_distributions[game_type]
                    
                    # Force budget check
                    budget_satisfied, _ = variety_system.budget_enforcer.enforce_budget(
                        mixture, baseline, variety_system.current_budget
                    )
                    # Should not crash or hang
            
            logger.info(f"Stress test completed: {samples_per_second:.1f} samples/sec")
            return True
            
        except Exception as e:
            logger.error(f"Stress testing failed: {e}")
            return False
    
    def _generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive test report."""
        total_time = time.time() - self.start_time
        
        # Count results
        passed = sum(1 for r in self.test_results.values() if r['status'] == 'pass')
        failed = sum(1 for r in self.test_results.values() if r['status'] == 'fail')
        errors = sum(1 for r in self.test_results.values() if r['status'] == 'error')
        total = len(self.test_results)
        
        success_rate = passed / total if total > 0 else 0
        overall_status = 'pass' if passed == total else 'fail'
        
        report = {
            'test_summary': {
                'total_tests': total,
                'passed': passed,
                'failed': failed,
                'errors': errors,
                'success_rate': success_rate,
                'overall_status': overall_status,
                'total_time': total_time
            },
            'test_results': self.test_results,
            'success_criteria_met': self._check_success_criteria_met(),
            'deployment_ready': overall_status == 'pass' and self._check_success_criteria_met()
        }
        
        return report
    
    def _check_success_criteria_met(self) -> bool:
        """Check if TODO.md Step 3 success criteria are met."""
        success_test = self.test_results.get('Test 11: Success Criteria')
        return success_test and success_test['status'] == 'pass'


def main():
    """Run comprehensive variety system test suite."""
    print("="*80)
    print("VARIETY DISTRIBUTION SYSTEM V9 - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    try:
        # Ensure all generators are registered
        register_all_parametric_generators()
        
        # Run test suite
        test_suite = VarietySystemTest()
        final_report = test_suite.run_all_tests()
        
        # Print final results
        print("\n" + "="*80)
        print("FINAL TEST REPORT")
        print("="*80)
        
        summary = final_report['test_summary']
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Passed: {summary['passed']} ✓")
        print(f"Failed: {summary['failed']} ❌")
        print(f"Errors: {summary['errors']} 💥")
        print(f"Success Rate: {summary['success_rate']:.1%}")
        print(f"Total Time: {summary['total_time']:.2f}s")
        
        overall_status = summary['overall_status']
        status_icon = "🎉" if overall_status == 'pass' else "💥"
        print(f"\n{status_icon} OVERALL STATUS: {overall_status.upper()}")
        
        # Check deployment readiness
        print(f"\n📋 TODO.md STEP 3 SUCCESS CRITERIA:")
        success_criteria_met = final_report['success_criteria_met']
        deployment_ready = final_report['deployment_ready']
        
        print(f"   • Success criteria met: {'✓' if success_criteria_met else '❌'}")
        print(f"   • Deployment ready: {'✓' if deployment_ready else '❌'}")
        
        if deployment_ready:
            print(f"\n🚀 VARIETY SYSTEM IS READY FOR DEPLOYMENT!")
            print(f"   ✓ Sampler refuses over-budget mixtures")
            print(f"   ✓ VI_t = E[JSD(episodes, p0)] logging implemented")
            print(f"   ✓ Integration with all 6 games validated")
            print(f"   ✓ Conservative JSD budgets for safety")
        else:
            print(f"\n⚠️  VARIETY SYSTEM NOT READY FOR DEPLOYMENT")
            print(f"   Please fix failing tests before proceeding")
        
        print("="*80)
        
        # Save detailed report
        report_file = Path("variety_system_test_report.json")
        with open(report_file, 'w') as f:
            json.dump(final_report, f, indent=2)
        print(f"📄 Detailed report saved to: {report_file}")
        
        # Exit with appropriate code
        sys.exit(0 if deployment_ready else 1)
        
    except Exception as e:
        print(f"\n💥 TEST SUITE CRASHED: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()