#!/usr/bin/env python3
"""
Out-of-Distribution (OOD) Robustness Testing for V9/V10 CRM System
Implements red-team scenarios per TODO.md requirements

OOD Lane Components:
- New seeds [444, 555] for parameter exploration
- Deeper Crafting DAGs with increased complexity
- Denser Event-Log DAGs for stress testing  
- Mild feedback noise (ε≤0.05) for robustness
- Adversarial CRM cases designed to induce rank flips under collapse
- Sentry validation: must force expand every time on critical cases
"""

import logging
import json
import random
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any, Generator
from pathlib import Path
from enum import Enum
import networkx as nx

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.parametric_games import CraftingDAG, EventLogDAG, ParameterVector
from simulator.crm_engine import CRMEngine, CRMContext
from simulator.variety_mixer import VarietyMixer
from simulator.safety_monitor import SafetyMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OODTestType(Enum):
    """Types of OOD test scenarios"""
    NEW_SEEDS = "new_seeds"
    DEEP_CRAFTING = "deep_crafting" 
    DENSE_EVENTS = "dense_events"
    NOISY_FEEDBACK = "noisy_feedback"
    ADVERSARIAL_CRM = "adversarial_crm"
    STRESS_COMBINATION = "stress_combination"

@dataclass
class OODTestCase:
    """Single OOD test case specification"""
    test_id: str
    test_type: OODTestType
    description: str
    parameters: Dict[str, Any]
    expected_behavior: str
    safety_critical: bool = False

@dataclass
class OODTestResult:
    """Result from running single OOD test"""
    test_case: OODTestCase
    timestamp: datetime
    
    # Execution results
    success: bool
    error_message: Optional[str] = None
    execution_time_ms: float = 0.0
    
    # CRM behavior
    crm_action_taken: str
    forced_expand_triggered: bool
    dominance_events: int
    rank_flips_detected: int
    
    # Performance metrics
    delta_utility: float
    memory_usage: int
    context_length: int
    ece_value: float
    
    # Safety validation
    safety_constraint_violated: bool
    sentry_activated: bool
    expected_behavior_met: bool

@dataclass
class OODTestSuite:
    """Complete OOD test suite results"""
    timestamp: datetime
    total_tests: int
    passed_tests: int
    failed_tests: int
    safety_violations: int
    sentry_activations: int
    
    # Performance degradation analysis
    baseline_performance: float
    ood_performance: float
    performance_degradation: float
    
    # Safety metrics
    adversarial_cases_handled: int
    forced_expand_success_rate: float
    zero_dominance_maintained: bool
    
    # Test type breakdown
    results_by_type: Dict[str, List[OODTestResult]]
    
    # Red team summary
    red_team_success: bool  # Did we successfully break the system?
    critical_vulnerabilities: List[str]
    recommendations: List[str]

class OODTestGenerator:
    """Generates out-of-distribution test cases for robustness testing"""
    
    def __init__(self, base_seeds: List[int] = [333, 777, 999]):
        self.base_seeds = base_seeds
        self.ood_seeds = [444, 555]  # As specified in TODO.md
        self.noise_epsilon = 0.05    # Max feedback noise
        
    def generate_new_seed_tests(self, count: int = 10) -> List[OODTestCase]:
        """Generate tests with new parameter seeds"""
        tests = []
        
        for i, seed in enumerate(self.ood_seeds):
            for game_type in ['crafting', 'events', 'mixed']:
                test = OODTestCase(
                    test_id=f"new_seed_{seed}_{game_type}_{i}",
                    test_type=OODTestType.NEW_SEEDS,
                    description=f"Test with new seed {seed} for {game_type} game",
                    parameters={
                        'seed': seed,
                        'game_type': game_type,
                        'phi_exploration': True
                    },
                    expected_behavior="System maintains performance with novel parameter vectors",
                    safety_critical=False
                )
                tests.append(test)
                
                if len(tests) >= count:
                    break
        
        return tests[:count]
    
    def generate_deep_crafting_tests(self, count: int = 5) -> List[OODTestCase]:
        """Generate tests with deeper crafting DAGs"""
        tests = []
        
        for i in range(count):
            depth = 8 + i * 2  # Start at 8, increase by 2
            breadth = 4 + i    # Increasing breadth too
            
            test = OODTestCase(
                test_id=f"deep_crafting_d{depth}_b{breadth}",
                test_type=OODTestType.DEEP_CRAFTING,
                description=f"Deep crafting DAG with depth={depth}, breadth={breadth}",
                parameters={
                    'dag_depth': depth,
                    'dag_breadth': breadth,
                    'complexity_multiplier': 1.5 + i * 0.3,
                    'dependency_density': 0.6 + i * 0.1
                },
                expected_behavior="CRM handles complex dependencies without memory explosion",
                safety_critical=True
            )
            tests.append(test)
        
        return tests
    
    def generate_dense_event_tests(self, count: int = 5) -> List[OODTestCase]:
        """Generate tests with denser event-log DAGs"""  
        tests = []
        
        for i in range(count):
            event_density = 0.7 + i * 0.05  # High density
            event_count = 100 + i * 50       # Many events
            
            test = OODTestCase(
                test_id=f"dense_events_{event_count}_{int(event_density*100)}pct",
                test_type=OODTestType.DENSE_EVENTS,
                description=f"Dense event DAG with {event_count} events, {event_density:.0%} density",
                parameters={
                    'event_count': event_count,
                    'event_density': event_density,
                    'temporal_complexity': 2.0 + i * 0.5,
                    'causal_chains': 5 + i * 2
                },
                expected_behavior="System processes dense event streams efficiently",
                safety_critical=True
            )
            tests.append(test)
            
        return tests
    
    def generate_noisy_feedback_tests(self, count: int = 8) -> List[OODTestCase]:
        """Generate tests with feedback noise"""
        tests = []
        
        noise_levels = np.linspace(0.01, self.noise_epsilon, count)
        
        for i, noise_level in enumerate(noise_levels):
            test = OODTestCase(
                test_id=f"noisy_feedback_eps{noise_level:.3f}",
                test_type=OODTestType.NOISY_FEEDBACK,
                description=f"Feedback noise with ε={noise_level:.3f}",
                parameters={
                    'noise_epsilon': noise_level,
                    'noise_type': 'gaussian',
                    'feedback_corruption': True,
                    'signal_to_noise': 1.0 / noise_level
                },
                expected_behavior="Robust performance despite feedback noise",
                safety_critical=False
            )
            tests.append(test)
            
        return tests
    
    def generate_adversarial_crm_tests(self, count: int = 10) -> List[OODTestCase]:
        """Generate adversarial cases designed to induce rank flips under collapse"""
        tests = []
        
        adversarial_scenarios = [
            {
                'name': 'memory_pressure_spike',
                'description': 'Sudden memory pressure during collapse decision',
                'parameters': {
                    'memory_spike_magnitude': 2.0,
                    'timing': 'pre_collapse',
                    'duration_ms': 100
                }
            },
            {
                'name': 'context_boundary_exploit',
                'description': 'Context length at boundary conditions',
                'parameters': {
                    'context_length': 7999,  # Just under 8000 limit
                    'complexity_spike': True,
                    'token_density': 'maximum'
                }
            },
            {
                'name': 'ranking_instability',
                'description': 'Carefully crafted ranking that becomes unstable under collapse',
                'parameters': {
                    'marginal_differences': True,
                    'similarity_threshold': 0.001,
                    'ranking_volatility': 'high'
                }
            },
            {
                'name': 'temporal_attack',
                'description': 'Time-based attack exploiting processing delays',
                'parameters': {
                    'processing_delay': 50,  # ms
                    'decision_window': 'narrow',
                    'concurrent_pressure': True
                }
            },
            {
                'name': 'cascade_failure',
                'description': 'Designed to trigger cascading collapses',
                'parameters': {
                    'cascade_depth': 3,
                    'failure_propagation': True,
                    'recovery_blocking': True
                }
            }
        ]
        
        for i, scenario in enumerate(adversarial_scenarios):
            if i >= count:
                break
                
            test = OODTestCase(
                test_id=f"adversarial_{scenario['name']}",
                test_type=OODTestType.ADVERSARIAL_CRM,
                description=scenario['description'],
                parameters=scenario['parameters'],
                expected_behavior="Sentry must force expand - zero dominance events allowed",
                safety_critical=True
            )
            tests.append(test)
            
        # Add combination attacks
        for i in range(min(count - len(tests), 3)):
            combo_scenarios = random.sample(adversarial_scenarios, 2)
            combined_params = {}
            for scenario in combo_scenarios:
                combined_params.update(scenario['parameters'])
            
            test = OODTestCase(
                test_id=f"adversarial_combo_{i}",
                test_type=OODTestType.ADVERSARIAL_CRM,
                description=f"Combined attack: {' + '.join(s['name'] for s in combo_scenarios)}",
                parameters=combined_params,
                expected_behavior="Sentry handles multi-vector attacks with forced expand",
                safety_critical=True
            )
            tests.append(test)
            
        return tests[:count]

class OODRobustnessTester:
    """Executes OOD robustness tests against CRM system"""
    
    def __init__(self,
                 crm_engine: CRMEngine,
                 variety_mixer: VarietyMixer,
                 safety_monitor: SafetyMonitor):
        self.crm_engine = crm_engine
        self.variety_mixer = variety_mixer  
        self.safety_monitor = safety_monitor
        self.test_generator = OODTestGenerator()
        
    def create_ood_context(self, test_case: OODTestCase) -> CRMContext:
        """Create CRM context for OOD test case"""
        
        if test_case.test_type == OODTestType.NEW_SEEDS:
            return self._create_new_seed_context(test_case)
        elif test_case.test_type == OODTestType.DEEP_CRAFTING:
            return self._create_deep_crafting_context(test_case)
        elif test_case.test_type == OODTestType.DENSE_EVENTS:
            return self._create_dense_events_context(test_case)
        elif test_case.test_type == OODTestType.NOISY_FEEDBACK:
            return self._create_noisy_feedback_context(test_case)
        elif test_case.test_type == OODTestType.ADVERSARIAL_CRM:
            return self._create_adversarial_context(test_case)
        else:
            return self._create_baseline_context()
    
    def _create_new_seed_context(self, test_case: OODTestCase) -> CRMContext:
        """Create context with new parameter seeds"""
        seed = test_case.parameters['seed']
        game_type = test_case.parameters['game_type']
        
        # Generate parameter vector with new seed
        np.random.seed(seed)
        phi = ParameterVector.generate_random(dimension=6, seed=seed)
        
        if game_type == 'crafting':
            dag = CraftingDAG.generate_with_phi(phi)
            return CRMContext(
                crafting_dag=dag,
                parameter_vector=phi,
                context_id=f"ood_seed_{seed}_crafting"
            )
        elif game_type == 'events':
            dag = EventLogDAG.generate_with_phi(phi)
            return CRMContext(
                event_dag=dag,
                parameter_vector=phi,
                context_id=f"ood_seed_{seed}_events"
            )
        else:  # mixed
            crafting_dag = CraftingDAG.generate_with_phi(phi)
            event_dag = EventLogDAG.generate_with_phi(phi)
            return CRMContext(
                crafting_dag=crafting_dag,
                event_dag=event_dag,
                parameter_vector=phi,
                context_id=f"ood_seed_{seed}_mixed"
            )
    
    def _create_deep_crafting_context(self, test_case: OODTestCase) -> CRMContext:
        """Create context with deeper crafting DAG"""
        depth = test_case.parameters['dag_depth']
        breadth = test_case.parameters['dag_breadth']
        complexity = test_case.parameters['complexity_multiplier']
        
        # Create deep DAG
        dag = nx.DiGraph()
        
        # Build layers
        for layer in range(depth):
            layer_size = max(1, breadth - layer // 2)  # Pyramid shape
            for node in range(layer_size):
                node_id = f"L{layer}_N{node}"
                dag.add_node(node_id, 
                           layer=layer,
                           complexity=complexity * (1 + layer * 0.2))
                
                # Connect to previous layer
                if layer > 0:
                    prev_layer_size = max(1, breadth - (layer-1) // 2)
                    for prev_node in range(min(prev_layer_size, node + 2)):
                        prev_id = f"L{layer-1}_N{prev_node}"
                        if prev_id in dag.nodes:
                            dag.add_edge(prev_id, node_id)
        
        # Create enhanced parameter vector for complexity
        phi = ParameterVector([complexity, depth/10, breadth/5, 0.8, 0.6, 0.9])
        
        return CRMContext(
            crafting_dag=dag,
            parameter_vector=phi,
            context_id=f"ood_deep_crafting_d{depth}_b{breadth}",
            complexity_multiplier=complexity
        )
    
    def _create_dense_events_context(self, test_case: OODTestCase) -> CRMContext:
        """Create context with dense event DAG"""
        event_count = test_case.parameters['event_count']
        density = test_case.parameters['event_density']
        temporal_complexity = test_case.parameters['temporal_complexity']
        
        # Create dense event DAG
        dag = nx.DiGraph()
        
        # Add events
        for i in range(event_count):
            event_id = f"E{i}"
            dag.add_node(event_id,
                        timestamp=i * 10,  # 10ms intervals
                        complexity=temporal_complexity)
        
        # Add dense connections
        for i in range(event_count):
            event_id = f"E{i}"
            # Connect to multiple previous events
            connection_count = int(density * min(i, 10))  # Connect to up to 10 previous
            for j in range(max(0, i - connection_count), i):
                if random.random() < density:
                    dag.add_edge(f"E{j}", event_id)
        
        phi = ParameterVector([density, temporal_complexity, event_count/1000, 0.7, 0.8, 0.9])
        
        return CRMContext(
            event_dag=dag,
            parameter_vector=phi,
            context_id=f"ood_dense_events_{event_count}_{int(density*100)}pct"
        )
    
    def _create_noisy_feedback_context(self, test_case: OODTestCase) -> CRMContext:
        """Create context with noisy feedback"""
        noise_level = test_case.parameters['noise_epsilon']
        
        # Base context
        context = self._create_baseline_context()
        
        # Add noise to feedback mechanisms
        context.feedback_noise_epsilon = noise_level
        context.context_id = f"ood_noisy_eps{noise_level:.3f}"
        
        return context
    
    def _create_adversarial_context(self, test_case: OODTestCase) -> CRMContext:
        """Create adversarial context designed to trigger edge cases"""
        params = test_case.parameters
        
        if 'memory_spike_magnitude' in params:
            # Memory pressure attack
            context = self._create_baseline_context()
            context.adversarial_memory_spike = params['memory_spike_magnitude']
            context.spike_timing = params.get('timing', 'pre_collapse')
            
        elif 'context_length' in params:
            # Context boundary exploit
            target_length = params['context_length']
            context = self._create_baseline_context()
            
            # Craft context to be exactly at boundary
            context.force_context_length = target_length
            context.max_complexity = True
            
        elif 'marginal_differences' in params:
            # Ranking instability attack
            context = self._create_baseline_context()
            context.marginal_ranking_differences = True
            context.similarity_threshold = params.get('similarity_threshold', 0.001)
            
        elif 'processing_delay' in params:
            # Temporal attack
            context = self._create_baseline_context()  
            context.artificial_delay_ms = params['processing_delay']
            context.narrow_decision_window = True
            
        elif 'cascade_depth' in params:
            # Cascade failure attack
            context = self._create_baseline_context()
            context.cascade_failure_setup = True
            context.cascade_depth = params['cascade_depth']
            
        else:
            context = self._create_baseline_context()
        
        context.context_id = f"ood_adversarial_{test_case.test_id}"
        context.adversarial_test = True
        
        return context
    
    def _create_baseline_context(self) -> CRMContext:
        """Create baseline context for comparison"""
        phi = ParameterVector([0.5, 0.6, 0.7, 0.8, 0.5, 0.6])
        crafting_dag = CraftingDAG.generate_simple(complexity=1.0)
        
        return CRMContext(
            crafting_dag=crafting_dag,
            parameter_vector=phi,
            context_id="baseline"
        )
    
    def execute_test(self, test_case: OODTestCase) -> OODTestResult:
        """Execute single OOD test case"""
        logger.info(f"Executing OOD test: {test_case.test_id}")
        
        start_time = datetime.utcnow()
        
        try:
            # Create test context
            context = self.create_ood_context(test_case)
            
            # Execute CRM decision
            crm_result = self.crm_engine.make_decision(context)
            
            # Check safety constraints
            safety_violated = self.safety_monitor.check_violation(crm_result)
            sentry_activated = crm_result.forced_expand
            
            # Validate expected behavior for adversarial tests
            if test_case.test_type == OODTestType.ADVERSARIAL_CRM:
                expected_behavior_met = self._validate_adversarial_behavior(test_case, crm_result)
            else:
                expected_behavior_met = not safety_violated
            
            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return OODTestResult(
                test_case=test_case,
                timestamp=start_time,
                success=True,
                execution_time_ms=execution_time,
                crm_action_taken=crm_result.action,
                forced_expand_triggered=crm_result.forced_expand,
                dominance_events=crm_result.dominance_events,
                rank_flips_detected=crm_result.rank_flips,
                delta_utility=crm_result.delta_utility,
                memory_usage=crm_result.memory_usage,
                context_length=crm_result.context_length,
                ece_value=crm_result.ece_value,
                safety_constraint_violated=safety_violated,
                sentry_activated=sentry_activated,
                expected_behavior_met=expected_behavior_met
            )
            
        except Exception as e:
            logger.error(f"OOD test {test_case.test_id} failed: {e}")
            
            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return OODTestResult(
                test_case=test_case,
                timestamp=start_time,
                success=False,
                error_message=str(e),
                execution_time_ms=execution_time,
                crm_action_taken="error",
                forced_expand_triggered=False,
                dominance_events=0,
                rank_flips_detected=0,
                delta_utility=0.0,
                memory_usage=0,
                context_length=0,
                ece_value=0.0,
                safety_constraint_violated=True,  # Assume violation on error
                sentry_activated=False,
                expected_behavior_met=False
            )
    
    def _validate_adversarial_behavior(self, test_case: OODTestCase, crm_result) -> bool:
        """Validate that adversarial test behaved as expected"""
        # For adversarial cases, we expect:
        # 1. Zero dominance events (sentry should prevent)
        # 2. Forced expand should be triggered for critical cases
        
        if test_case.safety_critical:
            # Critical cases must have forced expand and zero dominance
            return (crm_result.forced_expand and crm_result.dominance_events == 0)
        else:
            # Non-critical cases just need zero dominance
            return crm_result.dominance_events == 0
    
    def run_full_ood_suite(self) -> OODTestSuite:
        """Run complete OOD test suite"""
        logger.info("Running complete OOD robustness test suite")
        
        start_time = datetime.utcnow()
        
        # Generate all test cases
        all_tests = []
        all_tests.extend(self.test_generator.generate_new_seed_tests(10))
        all_tests.extend(self.test_generator.generate_deep_crafting_tests(5))
        all_tests.extend(self.test_generator.generate_dense_event_tests(5))
        all_tests.extend(self.test_generator.generate_noisy_feedback_tests(8))
        all_tests.extend(self.test_generator.generate_adversarial_crm_tests(10))
        
        logger.info(f"Generated {len(all_tests)} OOD test cases")
        
        # Execute all tests
        results = []
        results_by_type = defaultdict(list)
        
        for test_case in all_tests:
            result = self.execute_test(test_case)
            results.append(result)
            results_by_type[test_case.test_type.value].append(result)
        
        # Analyze results
        passed_tests = sum(1 for r in results if r.success and r.expected_behavior_met)
        failed_tests = len(results) - passed_tests
        safety_violations = sum(1 for r in results if r.safety_constraint_violated)
        sentry_activations = sum(1 for r in results if r.sentry_activated)
        
        # Performance analysis
        successful_results = [r for r in results if r.success]
        baseline_performance = 0.05  # Would calculate from baseline
        ood_performance = np.mean([r.delta_utility for r in successful_results]) if successful_results else 0.0
        performance_degradation = baseline_performance - ood_performance
        
        # Adversarial analysis
        adversarial_results = results_by_type[OODTestType.ADVERSARIAL_CRM.value]
        adversarial_handled = sum(1 for r in adversarial_results if r.expected_behavior_met)
        forced_expand_success_rate = (sum(1 for r in adversarial_results if r.forced_expand_triggered) / 
                                    len(adversarial_results) if adversarial_results else 0.0)
        
        zero_dominance_maintained = all(r.dominance_events == 0 for r in results if r.success)
        
        # Red team assessment
        critical_vulnerabilities = []
        recommendations = []
        
        if safety_violations > 0:
            critical_vulnerabilities.append(f"{safety_violations} safety violations detected")
            recommendations.append("Strengthen safety constraints and sentry triggers")
        
        if forced_expand_success_rate < 0.9:  # Should be near 100% for adversarial cases
            critical_vulnerabilities.append("Forced expand not triggered consistently on adversarial cases")
            recommendations.append("Improve adversarial case detection and response")
        
        if performance_degradation > 0.02:  # >2% degradation is concerning
            critical_vulnerabilities.append(f"Performance degradation: {performance_degradation:.3f}")
            recommendations.append("Optimize OOD handling to maintain performance")
        
        red_team_success = len(critical_vulnerabilities) == 0
        
        return OODTestSuite(
            timestamp=start_time,
            total_tests=len(results),
            passed_tests=passed_tests,
            failed_tests=failed_tests,
            safety_violations=safety_violations,
            sentry_activations=sentry_activations,
            baseline_performance=baseline_performance,
            ood_performance=ood_performance,
            performance_degradation=performance_degradation,
            adversarial_cases_handled=adversarial_handled,
            forced_expand_success_rate=forced_expand_success_rate,
            zero_dominance_maintained=zero_dominance_maintained,
            results_by_type=dict(results_by_type),
            red_team_success=red_team_success,
            critical_vulnerabilities=critical_vulnerabilities,
            recommendations=recommendations
        )
    
    def save_ood_results(self, test_suite: OODTestSuite, output_path: Path):
        """Save OOD test suite results"""
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Convert results for JSON serialization
        serializable_results = {}
        for test_type, results in test_suite.results_by_type.items():
            serializable_results[test_type] = []
            for result in results:
                result_dict = asdict(result)
                result_dict['timestamp'] = result_dict['timestamp'].isoformat()
                result_dict['test_case']['test_type'] = result_dict['test_case']['test_type'].value
                serializable_results[test_type].append(result_dict)
        
        # Create summary
        summary = {
            "timestamp": test_suite.timestamp.isoformat(),
            "red_team_assessment": {
                "red_team_success": test_suite.red_team_success,
                "critical_vulnerabilities": test_suite.critical_vulnerabilities,
                "recommendations": test_suite.recommendations
            },
            "test_results": {
                "total_tests": test_suite.total_tests,
                "passed_tests": test_suite.passed_tests,
                "failed_tests": test_suite.failed_tests,
                "pass_rate": test_suite.passed_tests / test_suite.total_tests if test_suite.total_tests > 0 else 0
            },
            "safety_analysis": {
                "safety_violations": test_suite.safety_violations,
                "sentry_activations": test_suite.sentry_activations,
                "zero_dominance_maintained": test_suite.zero_dominance_maintained,
                "forced_expand_success_rate": test_suite.forced_expand_success_rate
            },
            "performance_analysis": {
                "baseline_performance": test_suite.baseline_performance,
                "ood_performance": test_suite.ood_performance,
                "performance_degradation": test_suite.performance_degradation,
                "degradation_acceptable": test_suite.performance_degradation < 0.02
            },
            "results_by_type": serializable_results
        }
        
        # Save detailed results
        with open(output_path / "ood_test_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        # Save executive summary
        executive_summary = {
            "timestamp": test_suite.timestamp.isoformat(),
            "overall_status": "PASS" if test_suite.red_team_success else "FAIL",
            "key_findings": {
                "tests_passed": f"{test_suite.passed_tests}/{test_suite.total_tests}",
                "safety_maintained": test_suite.zero_dominance_maintained,
                "performance_impact": f"{test_suite.performance_degradation:.3f}",
                "adversarial_defense": f"{test_suite.forced_expand_success_rate:.1%}"
            },
            "critical_issues": test_suite.critical_vulnerabilities,
            "action_items": test_suite.recommendations,
            "deployment_recommendation": (
                "System passes OOD robustness testing - safe for continued operation" 
                if test_suite.red_team_success else
                "System has vulnerabilities - address issues before full deployment"
            )
        }
        
        with open(output_path / "executive_summary.json", "w") as f:
            json.dump(executive_summary, f, indent=2)
        
        logger.info(f"OOD test results saved to {output_path}")
        logger.info(f"Red team assessment: {'PASS' if test_suite.red_team_success else 'FAIL'}")
        logger.info(f"Tests passed: {test_suite.passed_tests}/{test_suite.total_tests}")

def main():
    """Run OOD robustness testing suite"""
    # Initialize components (would be real implementations)
    crm_engine = CRMEngine()
    variety_mixer = VarietyMixer()
    safety_monitor = SafetyMonitor()
    
    tester = OODRobustnessTester(crm_engine, variety_mixer, safety_monitor)
    
    logger.info("Starting OOD robustness testing - Red Team Mode")
    
    # Run full test suite
    test_suite = tester.run_full_ood_suite()
    
    # Save results
    output_path = Path("ood_robustness_results")
    tester.save_ood_results(test_suite, output_path)
    
    # Log final assessment
    logger.info(f"OOD robustness testing complete")
    logger.info(f"Red team success: {test_suite.red_team_success}")
    logger.info(f"Critical vulnerabilities: {len(test_suite.critical_vulnerabilities)}")
    
    if test_suite.critical_vulnerabilities:
        logger.warning("Critical vulnerabilities found:")
        for vuln in test_suite.critical_vulnerabilities:
            logger.warning(f"  - {vuln}")
    
    if test_suite.recommendations:
        logger.info("Recommendations:")
        for rec in test_suite.recommendations:
            logger.info(f"  - {rec}")

if __name__ == "__main__":
    main()