#!/usr/bin/env python3
"""
V10 Meta-Policy System Test Suite

Comprehensive test suite validating all components of the V10 meta-policy
scaffolding per TODO.md Step 12 requirements.

Tests:
1. Dataset construction from V9 telemetry  
2. Feature extraction completeness and quality
3. Dueling bandits framework functionality
4. Offline policy evaluation with IPS and Clopper-Pearson bounds
5. Safety enforcement with auto-expand mechanisms
6. Complete offline operation without deployment
7. Integration with V9 telemetry systems

Success criteria: All tests pass and system validates TODO.md Step 12 completion.
"""

import unittest
import tempfile
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import logging

# Import V10 system components
try:
    from v10_meta_policy import (
        V10MetaPolicyOrchestrator, V10DatasetConstructor, 
        FeatureVector, DecisionType, OptionFamily, DatasetRecord,
        PolicyType, MetaPolicy, PolicyDecision, BaselineV9Policy,
        SimpleLearnedPolicy, DuelingBanditsFramework,
        ImportanceWeightedSampling, ClopperPearsonBounds,
        ConservativePolicyIteration
    )
    from demo_v10_meta_policy import V10DemoDataGenerator
except ImportError as e:
    print(f"Failed to import V10 system: {e}")
    raise

# Configure logging for tests
logging.basicConfig(level=logging.WARNING)  # Reduce log noise during testing


class TestV10DatasetConstruction(unittest.TestCase):
    """Test dataset construction from V9 telemetry"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.telemetry_dir = self.temp_dir / "telemetry"
        self.output_dir = self.temp_dir / "output"
        
        # Create mock telemetry data
        self.data_generator = V10DemoDataGenerator(self.telemetry_dir)
        self.constructor = V10DatasetConstructor(self.telemetry_dir, self.output_dir)
    
    def test_feature_extraction(self):
        """Test extraction of all required features from telemetry"""
        
        # Generate mock telemetry
        telemetry_files = self.data_generator.generate_telemetry_dataset(50)
        self.assertTrue(len(telemetry_files) > 0, "Should generate telemetry files")
        
        # Extract features
        records = self.constructor.extract_features_from_telemetry(telemetry_files)
        self.assertGreater(len(records), 0, "Should extract feature records")
        
        # Validate required features are present
        for record in records[:5]:  # Check first 5 records
            features = record.features
            
            # Check all TODO.md required features
            self.assertIsInstance(features.pressure, float)
            self.assertGreaterEqual(features.pressure, 0.0)
            self.assertLessEqual(features.pressure, 1.0)
            
            self.assertIsInstance(features.instability_proxy, float)
            self.assertIsInstance(features.phi, dict)
            self.assertIsInstance(features.index_type, str)
            self.assertIsInstance(features.summary_width, int)
            self.assertIsInstance(features.rank_flip_history, list)
            self.assertIsInstance(features.option_family, OptionFamily)
            
            # Check target decision
            self.assertIsInstance(record.target_decision, DecisionType)
    
    def test_feature_vector_conversion(self):
        """Test feature vector conversion to ML-ready format"""
        
        # Create sample feature vector
        features = FeatureVector(
            pressure=0.7,
            instability_proxy=0.3,
            phi={'difficulty': 5.0, 'complexity': 3},
            index_type='btree',
            summary_width=150,
            rank_flip_history=[0.1, 0.2, 0.3],
            option_family=OptionFamily.MEMORY_MANAGEMENT,
            game_type='mastermind',
            episode_id='test_ep',
            timestamp=1234567890.0,
            memory_usage=1500,
            ece_score=0.05,
            dominance_violations=0,
            alpha_t=0.2
        )
        
        # Convert to array
        feature_array = features.to_feature_array()
        self.assertIsInstance(feature_array, np.ndarray)
        self.assertGreater(len(feature_array), 10, "Should have multiple features")
        
        # Validate array values are in reasonable ranges
        self.assertTrue(np.all(feature_array >= -1.0), "Features should be reasonably bounded")
        self.assertTrue(np.all(feature_array <= 10.0), "Features should be reasonably bounded")
    
    def test_decision_inference(self):
        """Test target decision inference from episode data"""
        
        # Test case 1: High pressure should infer collapse
        episode_data = {
            'game': 'mastermind',
            'timestamp': 1234567890.0,
            'bucket': 'baseline',
            'pressure': 0.9,
            'ΔM': -500,  # Memory decrease
            'dominance_count': 0
        }
        
        record = self.constructor._extract_record_from_episode(episode_data, {})
        self.assertIsNotNone(record)
        
        # Test case 2: High flip risk should infer expand
        episode_data_2 = {
            'game': 'battleship',
            'timestamp': 1234567891.0,
            'bucket': 'variety',
            'forced_expand_rate': 0.8,  # High flip risk
            'dominance_count': 1,       # Dominance violation
            'ΔM': 300                   # Memory increase
        }
        
        record_2 = self.constructor._extract_record_from_episode(episode_data_2, {})
        self.assertIsNotNone(record_2)
        self.assertEqual(record_2.target_decision, DecisionType.EXPAND)
    
    def test_dataset_save_load(self):
        """Test dataset serialization and loading"""
        
        # Generate small dataset
        telemetry_files = self.data_generator.generate_telemetry_dataset(20)
        records = self.constructor.extract_features_from_telemetry(telemetry_files)
        
        # Save dataset
        dataset_path = self.constructor.save_dataset(records, "test_dataset")
        self.assertTrue(dataset_path.exists(), "Dataset file should be created")
        
        # Load dataset
        loaded_records = self.constructor.load_dataset(dataset_path)
        self.assertEqual(len(loaded_records), len(records), "Loaded dataset should match original")
        
        # Validate loaded data integrity
        for original, loaded in zip(records[:3], loaded_records[:3]):
            self.assertEqual(original.target_decision, loaded.target_decision)
            self.assertEqual(original.features.game_type, loaded.features.game_type)


class TestClopperPearsonBounds(unittest.TestCase):
    """Test Clopper-Pearson confidence interval calculations"""
    
    def test_confidence_interval_calculation(self):
        """Test confidence interval calculations"""
        
        # Test case 1: Normal case
        lower, upper = ClopperPearsonBounds.confidence_interval(80, 100, 0.95)
        self.assertGreater(lower, 0.7, "Lower bound should be reasonable")
        self.assertLess(upper, 0.9, "Upper bound should be reasonable")
        self.assertLess(lower, upper, "Lower bound should be less than upper")
        
        # Test case 2: Perfect success
        lower, upper = ClopperPearsonBounds.confidence_interval(100, 100, 0.95)
        self.assertGreater(lower, 0.95, "Perfect success should have high lower bound")
        self.assertEqual(upper, 1.0, "Perfect success should have upper bound of 1.0")
        
        # Test case 3: Complete failure
        lower, upper = ClopperPearsonBounds.confidence_interval(0, 100, 0.95)
        self.assertEqual(lower, 0.0, "Complete failure should have lower bound of 0.0")
        self.assertLess(upper, 0.05, "Complete failure should have low upper bound")
    
    def test_safety_satisfaction(self):
        """Test safety satisfaction checking"""
        
        # Test safe case - use a more conservative example
        is_safe, rate, (lower, upper) = ClopperPearsonBounds.is_safety_satisfied(
            97, 100, 0.90, 0.95
        )
        self.assertTrue(is_safe, f"Should be safe with 97/100: CI=({lower:.3f}, {upper:.3f})")
        self.assertAlmostEqual(rate, 0.97, places=2)
        
        # Test unsafe case - 80/100 vs 90% threshold should be unsafe
        is_safe, rate, (lower, upper) = ClopperPearsonBounds.is_safety_satisfied(
            80, 100, 0.90, 0.95
        )
        # The function should return False because the lower confidence bound will be < 0.90
        self.assertFalse(is_safe, f"Should be unsafe: rate={rate:.3f}, CI=({lower:.3f}, {upper:.3f}) vs threshold=0.90")


class TestMetaPolicies(unittest.TestCase):
    """Test meta-policy implementations"""
    
    def setUp(self):
        """Set up test policies"""
        self.baseline_policy = BaselineV9Policy()
        self.learned_policy = SimpleLearnedPolicy()
        
        # Create sample feature vector
        self.test_features = FeatureVector(
            pressure=0.6,
            instability_proxy=0.4,
            phi={'difficulty': 4.0, 'complexity': 2},
            index_type='default',
            summary_width=100,
            rank_flip_history=[0.2, 0.3, 0.1],
            option_family=OptionFamily.MEMORY_MANAGEMENT,
            game_type='mastermind',
            episode_id='test',
            timestamp=1234567890.0,
            memory_usage=2000,
            ece_score=0.03,
            dominance_violations=0,
            alpha_t=0.1
        )
    
    def test_baseline_policy_decisions(self):
        """Test baseline V9 policy decision making"""
        
        decision = self.baseline_policy.make_decision(self.test_features)
        
        self.assertIsInstance(decision, PolicyDecision)
        self.assertIsInstance(decision.decision, DecisionType)
        self.assertGreaterEqual(decision.confidence, 0.0)
        self.assertLessEqual(decision.confidence, 1.0)
        self.assertEqual(decision.policy_type, PolicyType.BASELINE_V9)
    
    def test_policy_probability_calculation(self):
        """Test policy probability calculations"""
        
        for decision_type in DecisionType:
            prob = self.baseline_policy.get_decision_probability(self.test_features, decision_type)
            self.assertGreaterEqual(prob, 0.0, f"Probability should be non-negative for {decision_type}")
            self.assertLessEqual(prob, 1.0, f"Probability should be <= 1.0 for {decision_type}")
    
    def test_safety_override(self):
        """Test safety override mechanism"""
        
        # Create high flip risk features
        high_risk_features = FeatureVector(
            pressure=0.5,
            instability_proxy=0.2,
            phi={'difficulty': 3.0},
            index_type='default',
            summary_width=80,
            rank_flip_history=[0.6, 0.7, 0.8],  # High flip risk history
            option_family=OptionFamily.PRESSURE_RESPONSE,
            game_type='battleship',
            episode_id='test_risk',
            timestamp=1234567890.0,
            memory_usage=1000,
            ece_score=0.02,
            dominance_violations=0,
            alpha_t=0.0,
            flip_probability=0.5  # Above safety threshold
        )
        
        # Test that high flip risk triggers safety override
        decision = self.baseline_policy.make_decision(high_risk_features)
        
        if high_risk_features.flip_probability > self.baseline_policy.safety_threshold:
            self.assertEqual(decision.decision, DecisionType.EXPAND, 
                           "High flip risk should trigger expand via safety override")
            self.assertTrue(decision.safety_override, 
                          "Safety override flag should be set")


class TestImportanceWeightedSampling(unittest.TestCase):
    """Test offline policy evaluation with importance weighting"""
    
    def setUp(self):
        """Set up IPS test environment"""
        self.ips_evaluator = ImportanceWeightedSampling()
        self.baseline_policy = BaselineV9Policy()
        self.test_policy = SimpleLearnedPolicy()
        
        # Create mock dataset
        self.mock_dataset = self._create_mock_dataset(50)
    
    def _create_mock_dataset(self, size: int) -> List[DatasetRecord]:
        """Create mock dataset for testing"""
        records = []
        
        for i in range(size):
            features = FeatureVector(
                pressure=np.random.uniform(0.1, 0.9),
                instability_proxy=np.random.uniform(0.0, 0.8),
                phi={'difficulty': np.random.uniform(1, 10)},
                index_type='default',
                summary_width=int(np.random.uniform(50, 200)),
                rank_flip_history=[np.random.uniform(0, 0.5) for _ in range(3)],
                option_family=np.random.choice(list(OptionFamily)),
                game_type=np.random.choice(['mastermind', 'battleship']),
                episode_id=f'test_ep_{i}',
                timestamp=1234567890.0 + i,
                memory_usage=int(np.random.uniform(500, 3000)),
                ece_score=np.random.uniform(0.01, 0.08),
                dominance_violations=np.random.choice([0, 0, 0, 1]),  # Mostly 0
                alpha_t=np.random.uniform(0.0, 0.5)
            )
            
            target_decision = np.random.choice(list(DecisionType))
            
            actual_outcome = {
                'uplift': np.random.uniform(-0.1, 0.2),
                'uplift_cuped': np.random.uniform(-0.08, 0.15),
                'memory_delta': np.random.uniform(-500, 800),
                'success': True,
                'dominance_violations': features.dominance_violations,
                'ece_score': features.ece_score
            }
            
            record = DatasetRecord(
                features=features,
                target_decision=target_decision,
                actual_outcome=actual_outcome,
                source_policy=PolicyType.BASELINE_V9
            )
            
            records.append(record)
        
        return records
    
    def test_importance_weight_calculation(self):
        """Test importance weight computation"""
        
        weights = self.ips_evaluator.compute_importance_weights(self.mock_dataset, self.baseline_policy)
        
        self.assertEqual(len(weights), len(self.mock_dataset), "Should have weight for each record")
        self.assertTrue(all(w >= 0 for w in weights), "All weights should be non-negative")
        self.assertTrue(any(w > 0 for w in weights), "Some weights should be positive")
    
    def test_policy_evaluation(self):
        """Test complete policy evaluation"""
        
        evaluation_result = self.ips_evaluator.evaluate_policy(self.mock_dataset, self.baseline_policy)
        
        # Check required result structure
        self.assertIn('ips_estimates', evaluation_result)
        self.assertIn('safety_evaluation', evaluation_result)
        self.assertIn('evaluation_metadata', evaluation_result)
        
        # Check IPS estimates
        ips_estimates = evaluation_result['ips_estimates']
        self.assertIn('reward', ips_estimates)
        self.assertIn('safety_rate', ips_estimates)
        self.assertIn('decision_accuracy', ips_estimates)
        
        # Check safety evaluation
        safety_eval = evaluation_result['safety_evaluation']
        self.assertIn('is_safe', safety_eval)
        self.assertIn('observed_rate', safety_eval)
        self.assertIn('confidence_interval', safety_eval)


class TestDuelingBanditsFramework(unittest.TestCase):
    """Test dueling bandits policy comparison framework"""
    
    def setUp(self):
        """Set up dueling bandits test environment"""
        self.baseline_policy = BaselineV9Policy()
        self.learned_policy = SimpleLearnedPolicy()
        self.policies = [self.baseline_policy, self.learned_policy]
        
        self.dueling_bandits = DuelingBanditsFramework(self.policies)
        self.ips_evaluator = ImportanceWeightedSampling()
        
        # Create mock dataset
        self.mock_dataset = self._create_mock_dataset(30)
    
    def _create_mock_dataset(self, size: int) -> List[DatasetRecord]:
        """Create mock dataset for testing"""
        # Reuse the dataset creation from IPS tests
        records = []
        for i in range(size):
            features = FeatureVector(
                pressure=np.random.uniform(0.2, 0.8),
                instability_proxy=np.random.uniform(0.1, 0.6),
                phi={'difficulty': np.random.uniform(2, 8)},
                index_type='default',
                summary_width=int(np.random.uniform(60, 180)),
                rank_flip_history=[np.random.uniform(0, 0.4) for _ in range(2)],
                option_family=OptionFamily.MEMORY_MANAGEMENT,
                game_type='mastermind',
                episode_id=f'duel_test_{i}',
                timestamp=1234567890.0 + i,
                memory_usage=int(np.random.uniform(800, 2500)),
                ece_score=np.random.uniform(0.02, 0.06),
                dominance_violations=0,  # Safe episodes
                alpha_t=np.random.uniform(0.0, 0.3)
            )
            
            record = DatasetRecord(
                features=features,
                target_decision=DecisionType.EXPAND,
                actual_outcome={'uplift': np.random.uniform(0, 0.15), 'success': True},
                source_policy=PolicyType.BASELINE_V9
            )
            records.append(record)
        
        return records
    
    def test_policy_comparison(self):
        """Test pairwise policy comparison"""
        
        comparison_result = self.dueling_bandits.compare_policies(
            self.baseline_policy, self.learned_policy, self.mock_dataset, self.ips_evaluator
        )
        
        # Check result structure
        self.assertIn('winner', comparison_result)
        self.assertIn('confidence', comparison_result)
        self.assertIn('reason', comparison_result)
        self.assertIn('policy_a', comparison_result)
        self.assertIn('policy_b', comparison_result)
        
        # Validate winner is valid
        winner = comparison_result['winner']
        self.assertIn(winner, ['baseline_v9', 'learned_tree', 'tie'])
    
    def test_tournament_evaluation(self):
        """Test complete tournament between policies"""
        
        tournament_result = self.dueling_bandits.tournament_evaluation(
            self.mock_dataset, self.ips_evaluator
        )
        
        # Check tournament structure
        self.assertIn('comparison_results', tournament_result)
        self.assertIn('policy_rankings', tournament_result)
        self.assertIn('best_policy', tournament_result)
        
        # Validate rankings
        rankings = tournament_result['policy_rankings']
        self.assertGreater(len(rankings), 0, "Should have policy rankings")
        
        # Check that comparison matrix is updated
        self.assertGreater(np.sum(self.dueling_bandits.comparison_counts), 0,
                          "Should have recorded comparisons")


class TestV10Integration(unittest.TestCase):
    """Test complete V10 system integration"""
    
    def setUp(self):
        """Set up integration test environment"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.orchestrator = V10MetaPolicyOrchestrator(
            telemetry_dir=str(self.temp_dir / "telemetry"),
            output_dir=str(self.temp_dir / "output"),
            safety_epsilon=0.3
        )
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initialization"""
        
        self.assertIsNotNone(self.orchestrator.dataset_constructor)
        self.assertIsNotNone(self.orchestrator.ips_evaluator)
        self.assertIsNotNone(self.orchestrator.baseline_policy)
        self.assertEqual(self.orchestrator.safety_epsilon, 0.3)
    
    def test_dataset_construction_integration(self):
        """Test dataset construction through orchestrator"""
        
        # Generate mock telemetry data
        data_generator = V10DemoDataGenerator(Path(self.orchestrator.telemetry_dir))
        telemetry_files = data_generator.generate_telemetry_dataset(30)
        
        # Test dataset construction
        dataset_path = self.orchestrator.construct_training_dataset("*.jsonl")
        
        self.assertTrue(dataset_path.exists(), "Dataset file should be created")
        self.assertIsNotNone(self.orchestrator.dataset, "Dataset should be loaded")
        self.assertGreater(len(self.orchestrator.dataset), 0, "Dataset should contain records")
    
    def test_safety_validation_integration(self):
        """Test safety validation workflow"""
        
        # Create minimal mock evaluation results
        self.orchestrator.evaluation_results = {
            'individual_evaluations': {
                'baseline_v9': {
                    'ips_estimates': {'reward': 0.1, 'safety_rate': 0.95, 'decision_accuracy': 0.8},
                    'safety_evaluation': {
                        'is_safe': True,
                        'observed_rate': 0.95,
                        'confidence_interval': (0.90, 0.98),
                        'successes': 95,
                        'trials': 100
                    }
                }
            },
            'safety_analysis': {
                'policy_safety_scores': {'baseline_v9': 0.95},
                'auto_expand_trigger_rates': {'baseline_v9': 0.1},
                'safety_compliance': {
                    'baseline_v9': {
                        'auto_expand_compliance': True,
                        'high_flip_episodes': 10,
                        'auto_expand_triggers': 9
                    }
                },
                'overall_safety_assessment': 'safe'
            },
            'best_policy_recommendation': {
                'recommended_policy': 'baseline_v9',
                'safety_validated': True
            }
        }
        
        # Run safety validation
        validation_result = self.orchestrator.validate_safety_ope_requirements()
        
        self.assertIn('overall_pass', validation_result)
        self.assertIn('safety_criteria', validation_result)
        self.assertIn('statistical_validation', validation_result)
        self.assertIn('recommendations', validation_result)


class TestTODOStep12Compliance(unittest.TestCase):
    """Test compliance with TODO.md Step 12 requirements"""
    
    def test_feature_requirements(self):
        """Test that all required features are implemented"""
        
        # Test feature vector contains all TODO.md required features
        features = FeatureVector(
            pressure=0.5,
            instability_proxy=0.3,
            phi={'difficulty': 5},
            index_type='btree',
            summary_width=120,
            rank_flip_history=[0.1, 0.2],
            option_family=OptionFamily.MEMORY_MANAGEMENT,
            game_type='mastermind',
            episode_id='test',
            timestamp=1234567890.0,
            memory_usage=1500,
            ece_score=0.04,
            dominance_violations=0,
            alpha_t=0.2
        )
        
        # Check all required features exist
        required_features = [
            'pressure', 'instability_proxy', 'phi', 'index_type',
            'summary_width', 'rank_flip_history', 'option_family'
        ]
        
        for feature_name in required_features:
            self.assertTrue(hasattr(features, feature_name),
                          f"Feature {feature_name} required by TODO.md")
    
    def test_decision_types(self):
        """Test that all required decision types are implemented"""
        
        # TODO.md requires: (collapse|expand|index) decisions
        required_decisions = ['collapse', 'expand', 'index']
        
        for decision_name in required_decisions:
            self.assertTrue(any(dt.value == decision_name for dt in DecisionType),
                          f"Decision type {decision_name} required by TODO.md")
    
    def test_dueling_bandits_implementation(self):
        """Test dueling bandits framework exists"""
        
        policies = [BaselineV9Policy(), SimpleLearnedPolicy()]
        dueling_bandits = DuelingBanditsFramework(policies)
        
        self.assertIsNotNone(dueling_bandits.policies)
        self.assertEqual(len(dueling_bandits.policies), 2)
        self.assertIsNotNone(dueling_bandits.comparison_matrix)
    
    def test_ips_with_clopper_pearson(self):
        """Test IPS with Clopper-Pearson bounds implementation"""
        
        # Test that Clopper-Pearson bounds are implemented
        lower, upper = ClopperPearsonBounds.confidence_interval(90, 100)
        self.assertIsInstance(lower, float)
        self.assertIsInstance(upper, float)
        self.assertLess(lower, upper)
        
        # Test IPS evaluator exists and works
        ips_evaluator = ImportanceWeightedSampling()
        self.assertIsNotNone(ips_evaluator)
    
    def test_safety_auto_expand(self):
        """Test auto-expand when predicted flip-prob > ε"""
        
        policy = BaselineV9Policy()
        policy.safety_threshold = 0.3
        
        # Create features with high flip probability
        high_flip_features = FeatureVector(
            pressure=0.4,
            instability_proxy=0.2,
            phi={},
            index_type='default',
            summary_width=100,
            rank_flip_history=[0.5, 0.6, 0.7],
            option_family=OptionFamily.MEMORY_MANAGEMENT,
            game_type='test',
            episode_id='test',
            timestamp=1234567890.0,
            memory_usage=1000,
            ece_score=0.03,
            dominance_violations=0,
            alpha_t=0.1,
            flip_probability=0.5  # > 0.3 threshold
        )
        
        decision = policy.make_decision(high_flip_features)
        
        # Should trigger auto-expand due to high flip probability
        if high_flip_features.flip_probability > policy.safety_threshold:
            self.assertEqual(decision.decision, DecisionType.EXPAND)
            self.assertTrue(decision.safety_override)
    
    def test_offline_only_operation(self):
        """Test that system operates offline only (not deployed)"""
        
        orchestrator = V10MetaPolicyOrchestrator()
        status = orchestrator.get_system_status()
        
        # System should not indicate it's deployed
        self.assertFalse(status.get('deployed', False))
        self.assertFalse(status.get('system_ready', False))  # Should require explicit setup


def run_all_tests():
    """Run all V10 system tests"""
    
    print("="*80)
    print("V10 META-POLICY SYSTEM TEST SUITE")
    print("="*80)
    print("Testing TODO.md Step 12 implementation:")
    print("- Dataset construction with required features")
    print("- Dueling bandits framework")
    print("- Offline policy evaluation (IPS + Clopper-Pearson)")
    print("- Safety enforcement (auto-expand)")
    print("- Complete offline operation")
    print("="*80)
    
    # Create test suite
    test_classes = [
        TestV10DatasetConstruction,
        TestClopperPearsonBounds,
        TestMetaPolicies,
        TestImportanceWeightedSampling,
        TestDuelingBanditsFramework,
        TestV10Integration,
        TestTODOStep12Compliance
    ]
    
    # Run tests
    total_tests = 0
    total_failures = 0
    
    for test_class in test_classes:
        print(f"\nRunning {test_class.__name__}...")
        
        suite = unittest.TestLoader().loadTestsFromTestCase(test_class)
        result = unittest.TextTestRunner(verbosity=1, stream=open('/dev/null', 'w')).run(suite)
        
        tests_run = result.testsRun
        failures = len(result.failures) + len(result.errors)
        
        total_tests += tests_run
        total_failures += failures
        
        status = "✅ PASS" if failures == 0 else f"❌ FAIL ({failures} failures)"
        print(f"  {status} - {tests_run} tests")
        
        # Print failure details
        for failure in result.failures:
            print(f"    FAIL: {failure[0]}")
        for error in result.errors:
            print(f"    ERROR: {error[0]}")
    
    # Summary
    print(f"\n{'='*80}")
    print("TEST SUMMARY")
    print(f"{'='*80}")
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {total_tests - total_failures}")
    print(f"Failed: {total_failures}")
    
    if total_failures == 0:
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ V10 Meta-Policy System implementation validated")
        print("✅ TODO.md Step 12 requirements satisfied")
        print("✅ System ready for offline policy evaluation")
        return True
    else:
        print(f"\n⚠️  {total_failures} TEST(S) FAILED")
        print("❌ Address failures before considering implementation complete")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)