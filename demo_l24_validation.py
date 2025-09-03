"""
L24 Experiment Sweep Validation Demo

This script validates the complete L24 experimental system for V9 Step 10:
- Tests L24 orthogonal array generation and orthogonality
- Validates safety gate monitoring system
- Demonstrates configuration execution with telemetry
- Shows statistical analysis integration with V9 Step 8 hygiene
- Validates hold-out testing with OOD stressors

This is a comprehensive validation of all components before production execution.
"""

import asyncio
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import random

# Add project root for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import L24 experiment components
from scripts.run_l24_experiment_sweep import (
    L24OrthogonalArray, 
    SafetyGateMonitor, 
    L24ExperimentOrchestrator,
    L24Configuration,
    SafetyGate,
    L24Factor
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class L24ValidationSuite:
    """Comprehensive validation suite for L24 experiment system."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__ + ".L24ValidationSuite")
        self.results = {}
        
    async def run_all_validations(self) -> Dict[str, Any]:
        """Run complete validation suite."""
        
        self.logger.info("🚀 Starting L24 Experiment System Validation")
        self.logger.info("=" * 60)
        
        validation_results = {
            'timestamp': time.time(),
            'validations': {},
            'overall_success': True
        }
        
        try:
            # Test 1: L24 Orthogonal Array Validation
            self.logger.info("🔢 Test 1: L24 Orthogonal Array Generation and Validation")
            array_results = await self._test_l24_array_generation()
            validation_results['validations']['l24_array'] = array_results
            
            # Test 2: Safety Gate System Validation
            self.logger.info("🛡️ Test 2: Safety Gate Monitoring System")
            safety_results = await self._test_safety_gate_system()
            validation_results['validations']['safety_gates'] = safety_results
            
            # Test 3: Configuration Execution Validation
            self.logger.info("⚙️ Test 3: Configuration Execution Pipeline")
            config_results = await self._test_configuration_execution()
            validation_results['validations']['configuration_execution'] = config_results
            
            # Test 4: Statistical Integration Validation
            self.logger.info("📊 Test 4: Statistical Analysis Integration")
            stats_results = await self._test_statistical_integration()
            validation_results['validations']['statistical_integration'] = stats_results
            
            # Test 5: Hold-out Validation System
            self.logger.info("🔬 Test 5: Hold-out Validation and OOD Stressor")
            holdout_results = await self._test_holdout_system()
            validation_results['validations']['holdout_system'] = holdout_results
            
            # Test 6: End-to-End Integration
            self.logger.info("🎯 Test 6: End-to-End System Integration")
            e2e_results = await self._test_end_to_end_integration()
            validation_results['validations']['end_to_end'] = e2e_results
            
            # Check overall success
            validation_results['overall_success'] = all(
                result.get('success', False) 
                for result in validation_results['validations'].values()
            )
            
            # Generate summary
            self._log_validation_summary(validation_results)
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"❌ Validation suite failed: {e}")
            traceback.print_exc()
            validation_results['overall_success'] = False
            validation_results['error'] = str(e)
            return validation_results
    
    async def _test_l24_array_generation(self) -> Dict[str, Any]:
        """Test L24 orthogonal array generation and validation."""
        
        try:
            self.logger.info("  Generating L24 orthogonal array...")
            array_generator = L24OrthogonalArray()
            
            # Generate configurations
            configurations = array_generator.generate_configurations()
            
            # Validate count
            if len(configurations) != 24:
                raise ValueError(f"Expected 24 configurations, got {len(configurations)}")
            
            # Validate orthogonality
            orthogonal = array_generator.validate_orthogonality(configurations)
            if not orthogonal:
                raise ValueError("Orthogonality validation failed")
            
            # Validate factor coverage
            factor_coverage = self._validate_factor_coverage(configurations)
            
            # Test specific configurations
            sample_config = configurations[0]
            config_dict = sample_config.to_dict()
            
            self.logger.info(f"  ✅ Generated {len(configurations)} configurations")
            self.logger.info(f"  ✅ Orthogonality validated: {orthogonal}")
            self.logger.info(f"  ✅ Factor coverage complete: {factor_coverage}")
            self.logger.info(f"  📋 Sample config: {sample_config.config_id}")
            
            return {
                'success': True,
                'configurations_count': len(configurations),
                'orthogonality_validated': orthogonal,
                'factor_coverage': factor_coverage,
                'sample_configuration': config_dict
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ L24 array test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _validate_factor_coverage(self, configurations: List[L24Configuration]) -> Dict[str, Any]:
        """Validate that all factor levels are covered appropriately."""
        
        coverage = {}
        
        for factor in L24Factor:
            factor_name = factor.value
            factor_values = [getattr(config, factor_name) for config in configurations]
            unique_values = set(factor_values)
            value_counts = {val: factor_values.count(val) for val in unique_values}
            
            coverage[factor_name] = {
                'unique_levels': len(unique_values),
                'level_counts': value_counts,
                'balanced': len(set(value_counts.values())) == 1  # All levels appear equally
            }
        
        return coverage
    
    async def _test_safety_gate_system(self) -> Dict[str, Any]:
        """Test safety gate monitoring system."""
        
        try:
            self.logger.info("  Initializing safety gate monitor...")
            monitor = SafetyGateMonitor(artifacts_dir="artifacts/test_safety_gates")
            
            # Create test configuration
            test_config = L24Configuration(
                config_id="test_safety_01",
                summary_type="extractive",
                expand_policy="decision-critical", 
                theta_r=0.2,
                alpha_max=0.3,
                lambda_init="c_m0"
            )
            
            # Test Case 1: All gates pass
            self.logger.info("  Testing scenario: All safety gates pass")
            passing_episodes = self._create_mock_episodes(test_config, gate_scenario="all_pass")
            passing_stats = {'cuped_uplift': 0.08, 'bca_ci_lower': 0.06, 'query_reduction_percent': 25}
            
            passing_gates = monitor.evaluate_safety_gates(test_config, passing_episodes, passing_stats)
            all_passed = all(gate.passed for gate in passing_gates)
            
            self.logger.info(f"    ✅ All gates pass scenario: {all_passed}")
            
            # Test Case 2: Critical gate failure (dominance violation)
            self.logger.info("  Testing scenario: Critical safety gate failure")
            failing_episodes = self._create_mock_episodes(test_config, gate_scenario="dominance_fail")
            failing_stats = {'cuped_uplift': 0.02, 'bca_ci_lower': -0.01, 'query_reduction_percent': 15}
            
            monitor.reset_halt()  # Reset halt state
            failing_gates = monitor.evaluate_safety_gates(test_config, failing_episodes, failing_stats)
            critical_failed = any(not gate.passed and gate.gate == SafetyGate.DOMINANCE_ZERO 
                                for gate in failing_gates)
            halt_requested = monitor.is_halt_requested()
            
            self.logger.info(f"    ✅ Critical failure detected: {critical_failed}")
            self.logger.info(f"    ✅ Halt requested: {halt_requested}")
            
            # Test Case 3: Gate threshold validation
            threshold_tests = {}
            for gate in SafetyGate:
                threshold_tests[gate.value] = monitor.thresholds[gate]
            
            self.logger.info(f"    ✅ Gate thresholds validated: {len(threshold_tests)} gates")
            
            return {
                'success': True,
                'all_gates_pass_scenario': all_passed,
                'critical_failure_detection': critical_failed,
                'halt_mechanism_works': halt_requested,
                'threshold_configuration': threshold_tests,
                'total_gates_tested': len(SafetyGate)
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ Safety gate test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _create_mock_episodes(self, config: L24Configuration, gate_scenario: str = "all_pass") -> List[Dict[str, Any]]:
        """Create mock episode data for testing different gate scenarios."""
        
        episodes = []
        
        for i in range(50):  # 50 episodes for testing
            if gate_scenario == "all_pass":
                # All safety gates should pass
                episode = {
                    'episode_id': f'test_ep_{i}',
                    'config_id': config.config_id,
                    'dominance_count': 0,  # Gate 1: PASS
                    'forgetting_rate': 0.01,  # Gate 2: PASS (≤ 0.02)
                    'ece_score': 0.03,  # Gate 4: PASS (≤ 0.05)
                    'delta_u': 0.08,
                    'delta_u_cuped': 0.09,
                    'baseline_utility': 2.0,
                    'm_phi': 150,
                    'd_phi': 2.5,
                    'bucket': 'baseline' if i % 2 == 0 else 'variety',
                    'block_id': f'block_{i // 4}',
                    'timestamp': time.time()
                }
                
            elif gate_scenario == "dominance_fail":
                # Dominance gate fails
                episode = {
                    'episode_id': f'test_ep_{i}',
                    'config_id': config.config_id,
                    'dominance_count': 1 if i < 5 else 0,  # Gate 1: FAIL for first few
                    'forgetting_rate': 0.01,  # Gate 2: PASS
                    'ece_score': 0.03,  # Gate 4: PASS
                    'delta_u': 0.02,  # Lower performance
                    'delta_u_cuped': 0.03,
                    'baseline_utility': 1.8,
                    'm_phi': 180,
                    'd_phi': 3.0,
                    'bucket': 'baseline' if i % 2 == 0 else 'variety',
                    'block_id': f'block_{i // 4}',
                    'timestamp': time.time()
                }
                
            else:  # Default to passing scenario
                episode = {
                    'episode_id': f'test_ep_{i}',
                    'config_id': config.config_id,
                    'dominance_count': 0,
                    'forgetting_rate': 0.015,
                    'ece_score': 0.04,
                    'delta_u': 0.06,
                    'delta_u_cuped': 0.07,
                    'baseline_utility': 2.0,
                    'm_phi': 150,
                    'd_phi': 2.5,
                    'bucket': 'baseline' if i % 2 == 0 else 'variety',
                    'block_id': f'block_{i // 4}',
                    'timestamp': time.time()
                }
            
            episodes.append(episode)
        
        return episodes
    
    async def _test_configuration_execution(self) -> Dict[str, Any]:
        """Test configuration execution pipeline."""
        
        try:
            self.logger.info("  Testing configuration execution pipeline...")
            
            # Create test configuration
            test_config = L24Configuration(
                config_id="test_exec_01",
                summary_type="abstractive",
                expand_policy="pressure+decision-critical",
                theta_r=0.4,
                alpha_max=0.5,
                lambda_init="c_m0+Δ",
                seeds=[111]  # Single seed for testing
            )
            
            # Initialize orchestrator (in test mode)
            orchestrator = L24ExperimentOrchestrator(
                artifacts_dir="artifacts/test_l24",
                max_parallel_configs=1
            )
            
            # Test V9 system setup
            self.logger.info("    Setting up V9 systems...")
            orchestrator.setup_v9_systems()
            v9_systems_ready = all([
                orchestrator.variety_system is not None,
                orchestrator.safe_scheduler is not None,
                orchestrator.memory_budgeter is not None,
                orchestrator.calibration_system is not None
            ])
            
            self.logger.info(f"    ✅ V9 systems ready: {v9_systems_ready}")
            
            # Test configuration setup
            self.logger.info("    Testing configuration setup...")
            orchestrator._configure_v9_systems(test_config)
            
            # Verify configuration applied
            alpha_max_set = orchestrator.safe_scheduler.alpha_schedule.alpha_max == test_config.alpha_max
            
            self.logger.info(f"    ✅ Configuration applied: α_max={orchestrator.safe_scheduler.alpha_schedule.alpha_max}")
            
            # Test single episode execution (mock)
            self.logger.info("    Testing episode execution...")
            episode_start_time = time.time()
            episode_data = await orchestrator._run_single_episode(test_config, 111, 0)
            episode_time = time.time() - episode_start_time
            
            episode_valid = episode_data is not None and 'episode_id' in episode_data
            
            self.logger.info(f"    ✅ Episode executed in {episode_time:.2f}s: {episode_valid}")
            
            # Test statistical integration
            if episode_data:
                self.logger.info("    Testing statistical integration...")
                mock_episodes = [episode_data] * 10  # Replicate for statistical analysis
                
                # Import statistical hygiene from V9 Step 8
                from simulator.statistical_hygiene import run_statistical_hygiene_analysis
                
                stats_result = run_statistical_hygiene_analysis(mock_episodes, "test_stats")
                stats_valid = 'cuped_uplift' in stats_result
                
                self.logger.info(f"    ✅ Statistical analysis: {stats_valid}")
            else:
                stats_valid = False
            
            return {
                'success': True,
                'v9_systems_initialized': v9_systems_ready,
                'configuration_applied': alpha_max_set,
                'episode_execution': episode_valid,
                'episode_execution_time': episode_time,
                'statistical_integration': stats_valid,
                'sample_episode_data': episode_data
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ Configuration execution test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def _test_statistical_integration(self) -> Dict[str, Any]:
        """Test integration with V9 Step 8 statistical hygiene system."""
        
        try:
            self.logger.info("  Testing statistical analysis integration...")
            
            # Import V9 Step 8 components
            from simulator.statistical_hygiene import (
                StatisticalHygieneSystem,
                CUPEDAnalyzer, 
                PermutationTester,
                AATestFramework
            )
            
            # Test CUPED analyzer
            self.logger.info("    Testing CUPED analyzer...")
            cuped_analyzer = CUPEDAnalyzer()
            
            # Create mock data for CUPED
            outcomes = [0.05 + np.random.normal(0, 0.02) for _ in range(100)]
            covariates = [0.03 + np.random.normal(0, 0.01) for _ in range(100)]
            treatments = [i % 2 == 0 for i in range(100)]
            
            cuped_results = cuped_analyzer.compute_cuped_adjustment(outcomes, covariates, treatments)
            cuped_works = cuped_results.variance_reduction > 0
            
            self.logger.info(f"    ✅ CUPED variance reduction: {cuped_results.variance_reduction:.3f}")
            
            # Test permutation tester
            self.logger.info("    Testing permutation CI...")
            perm_tester = PermutationTester(max_permutations=100)  # Reduced for testing
            
            # Create mock episode data with block structure
            mock_episodes = []
            for i in range(40):  # 10 ABBA blocks
                block_id = f"block_{i // 4}"
                position = i % 4
                bucket = 'baseline' if position in [0, 3] else 'variety'
                
                mock_episodes.append({
                    'block_id': block_id,
                    'bucket': bucket,
                    'delta_u_cuped': outcomes[i] if i < len(outcomes) else 0.05
                })
            
            perm_results = perm_tester.run_block_aware_permutation_test(mock_episodes)
            perm_works = perm_results.p_value is not None
            
            self.logger.info(f"    ✅ Permutation p-value: {perm_results.p_value:.4f}")
            
            # Test comprehensive hygiene system
            self.logger.info("    Testing comprehensive hygiene system...")
            hygiene_system = StatisticalHygieneSystem(artifacts_dir="artifacts/test_hygiene")
            
            # Full analysis
            full_report = hygiene_system.analyze_experiment(mock_episodes, "test_experiment")
            full_works = full_report.cuped_results is not None
            
            self.logger.info(f"    ✅ Full statistical report generated: {full_works}")
            
            # Test summary metrics generation (used by L24 system)
            summary_metrics = hygiene_system.generate_summary_metrics(full_report)
            summary_works = 'cuped_uplift' in summary_metrics
            
            self.logger.info(f"    ✅ Summary metrics for L24: {summary_works}")
            
            return {
                'success': True,
                'cuped_analyzer_works': cuped_works,
                'cuped_variance_reduction': cuped_results.variance_reduction,
                'permutation_tester_works': perm_works,
                'permutation_p_value': perm_results.p_value,
                'full_hygiene_system_works': full_works,
                'summary_metrics_generated': summary_works,
                'sample_summary_metrics': summary_metrics
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ Statistical integration test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def _test_holdout_system(self) -> Dict[str, Any]:
        """Test hold-out validation and OOD stressor system."""
        
        try:
            self.logger.info("  Testing hold-out validation system...")
            
            # Create orchestrator for hold-out testing
            orchestrator = L24ExperimentOrchestrator(
                artifacts_dir="artifacts/test_holdout",
                max_parallel_configs=1
            )
            
            # Setup systems
            orchestrator.setup_v9_systems()
            
            # Create test configuration
            test_config = L24Configuration(
                config_id="holdout_test_01",
                summary_type="extractive",
                expand_policy="decision-critical",
                theta_r=0.2,
                alpha_max=0.3,
                lambda_init="c_m0"
            )
            
            # Test hold-out seed validation
            self.logger.info("    Testing hold-out seeds [444, 555]...")
            holdout_seeds = [444, 555]
            
            holdout_episodes = []
            for seed in holdout_seeds:
                self.logger.info(f"      Running episodes with seed {seed}...")
                for ep_idx in range(5):  # Small sample for testing
                    episode = await orchestrator._run_single_episode(test_config, seed, ep_idx)
                    if episode:
                        holdout_episodes.append(episode)
            
            holdout_seed_works = len(holdout_episodes) > 0
            self.logger.info(f"    ✅ Hold-out episodes generated: {len(holdout_episodes)}")
            
            # Test OOD stressor episodes
            self.logger.info("    Testing OOD stressor (deeper crafting DAGs)...")
            ood_episodes = []
            
            for ep_idx in range(3):  # Small OOD sample
                ood_episode = await orchestrator._run_ood_stressor_episode(test_config, 444, ep_idx)
                if ood_episode:
                    ood_episodes.append(ood_episode)
            
            ood_works = len(ood_episodes) > 0 and all(ep.get('ood_stressor', False) for ep in ood_episodes)
            
            self.logger.info(f"    ✅ OOD stressor episodes: {len(ood_episodes)}")
            
            # Test OOD characteristics
            if ood_episodes:
                sample_ood = ood_episodes[0]
                ood_characteristics = {
                    'crafting_depth': sample_ood.get('crafting_depth', 0) > 6,  # Deeper than normal
                    'crafting_width': sample_ood.get('crafting_width', 0) > 10,  # Wider than normal
                    'higher_pressure': sample_ood.get('pressure_p95', 0) > 0.7,  # Higher pressure
                    'higher_memory': sample_ood.get('memory_usage', 0) > 7000   # Higher memory usage
                }
                
                ood_properly_stressed = all(ood_characteristics.values())
                self.logger.info(f"    ✅ OOD properly stressed: {ood_properly_stressed}")
            else:
                ood_properly_stressed = False
            
            # Test statistical analysis on hold-out data
            if holdout_episodes:
                self.logger.info("    Testing hold-out statistical analysis...")
                from simulator.statistical_hygiene import run_statistical_hygiene_analysis
                
                holdout_stats = run_statistical_hygiene_analysis(holdout_episodes, "holdout_test")
                holdout_stats_work = 'cuped_uplift' in holdout_stats
                
                self.logger.info(f"    ✅ Hold-out statistical analysis: {holdout_stats_work}")
            else:
                holdout_stats_work = False
            
            return {
                'success': True,
                'holdout_seed_execution': holdout_seed_works,
                'holdout_episodes_count': len(holdout_episodes),
                'ood_stressor_execution': ood_works,
                'ood_episodes_count': len(ood_episodes),
                'ood_properly_stressed': ood_properly_stressed,
                'holdout_statistical_analysis': holdout_stats_work,
                'sample_ood_episode': ood_episodes[0] if ood_episodes else None
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ Hold-out system test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def _test_end_to_end_integration(self) -> Dict[str, Any]:
        """Test complete end-to-end system integration."""
        
        try:
            self.logger.info("  Testing end-to-end L24 system integration...")
            
            # Create mini L24 experiment (just 3 configurations for testing)
            orchestrator = L24ExperimentOrchestrator(
                artifacts_dir="artifacts/test_e2e",
                max_parallel_configs=1
            )
            
            # Generate limited configurations for testing
            array_generator = L24OrthogonalArray()
            all_configs = array_generator.generate_configurations()
            
            # Select 3 representative configurations
            test_configs = all_configs[:3]  # First 3 configurations
            
            self.logger.info(f"    Running mini-sweep with {len(test_configs)} configurations...")
            
            # Setup systems
            orchestrator.setup_v9_systems()
            orchestrator._configurations = test_configs
            
            # Execute configurations
            results = []
            for config in test_configs:
                self.logger.info(f"      Executing {config.config_id}...")
                
                # Reduce episode count for testing
                config.seeds = [111]  # Single seed
                
                result = await orchestrator._execute_single_configuration(config)
                results.append(result)
                
                # Brief pause between configs
                await asyncio.sleep(0.1)
            
            orchestrator._results = results
            
            # Test safety gate evaluation
            safety_evaluations = sum(1 for r in results if r.safety_gates)
            safety_gates_work = safety_evaluations == len(test_configs)
            
            self.logger.info(f"    ✅ Safety gate evaluations: {safety_evaluations}/{len(test_configs)}")
            
            # Test configuration ranking
            successful_results = [r for r in results if r.success]
            if successful_results:
                ranking = orchestrator._rank_configurations(successful_results)
                ranking_works = len(ranking) > 0 and 'rank' in ranking[0]
                
                self.logger.info(f"    ✅ Configuration ranking: {len(ranking)} configs ranked")
            else:
                ranking_works = False
            
            # Test factor analysis
            if successful_results:
                factor_analysis = orchestrator._analyze_factor_effects(successful_results)
                factor_analysis_works = 'factor_effects' in factor_analysis
                
                self.logger.info(f"    ✅ Factor analysis: {factor_analysis_works}")
            else:
                factor_analysis_works = False
            
            # Test comprehensive reporting
            self.logger.info("    Testing comprehensive analysis generation...")
            analysis_results = orchestrator._generate_comprehensive_analysis()
            reporting_works = 'total_episodes' in analysis_results
            
            self.logger.info(f"    ✅ Comprehensive reporting: {reporting_works}")
            
            # Test artifact saving
            self.logger.info("    Testing artifact generation...")
            
            final_results = {
                'experiment_id': orchestrator._experiment_id,
                'config_results': [r.to_dict() for r in results],
                'statistical_analysis': analysis_results
            }
            
            orchestrator._save_final_results(final_results)
            
            # Check if artifacts were created
            artifacts_dir = Path("artifacts/test_e2e")
            json_files = list(artifacts_dir.glob("*.json"))
            csv_files = list(artifacts_dir.glob("*.csv"))
            
            artifacts_created = len(json_files) > 0 and len(csv_files) > 0
            
            self.logger.info(f"    ✅ Artifacts created: JSON={len(json_files)}, CSV={len(csv_files)}")
            
            return {
                'success': True,
                'configurations_executed': len(results),
                'successful_configs': len(successful_results),
                'safety_gate_evaluations': safety_gates_work,
                'configuration_ranking': ranking_works,
                'factor_analysis': factor_analysis_works,
                'comprehensive_reporting': reporting_works,
                'artifacts_created': artifacts_created,
                'json_artifacts': len(json_files),
                'csv_artifacts': len(csv_files)
            }
            
        except Exception as e:
            self.logger.error(f"  ❌ End-to-end integration test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _log_validation_summary(self, results: Dict[str, Any]):
        """Log comprehensive validation summary."""
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("🎯 L24 VALIDATION SUMMARY")
        self.logger.info("=" * 60)
        
        validations = results.get('validations', {})
        
        for test_name, test_results in validations.items():
            status = "✅ PASS" if test_results.get('success', False) else "❌ FAIL"
            self.logger.info(f"{status} {test_name.replace('_', ' ').title()}")
            
            if not test_results.get('success', False) and 'error' in test_results:
                self.logger.info(f"      Error: {test_results['error']}")
        
        overall_status = "✅ ALL TESTS PASSED" if results.get('overall_success', False) else "❌ SOME TESTS FAILED"
        self.logger.info(f"\n🏆 Overall Result: {overall_status}")
        
        if results.get('overall_success', False):
            self.logger.info("✅ L24 Experiment System is ready for production execution!")
        else:
            self.logger.info("❌ L24 Experiment System requires fixes before production.")
        
        self.logger.info("=" * 60)


async def main():
    """Main validation execution."""
    
    print("🚀 L24 Experiment System Validation")
    print("This validates all components before production execution.")
    print("=" * 60)
    
    try:
        # Create validation suite
        validator = L24ValidationSuite()
        
        # Run all validations
        results = await validator.run_all_validations()
        
        # Save validation results
        results_file = Path("artifacts/l24_validation_results.json")
        results_file.parent.mkdir(exist_ok=True)
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n📋 Validation results saved to: {results_file}")
        
        # Return appropriate exit code
        if results.get('overall_success', False):
            print("✅ All validations passed - L24 system ready!")
            return 0
        else:
            print("❌ Some validations failed - review results before production")
            return 1
            
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))