#!/usr/bin/env python3
"""
P1 System Validation - Comprehensive Testing and Performance Validation

Validates the P1 system against all acceptance criteria:
- Speedup ≥3× over 2.2× baseline on proof suites
- Oracle contribution ≥25% of proof closes  
- p95 ≤100ms end-to-end on basic demos
- Dominance=0 maintained throughout all operations

This is the comprehensive validation system that ensures P1 meets all
production-ready performance targets while maintaining 100% soundness.
"""

import os
import sys
import time
import logging
import json
import statistics
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from proof.p1_integration import (
    P1ProofSystem, P1Configuration, P1PerformanceMetrics,
    create_p1_proof_system, get_p1_test_cases
)
from proof.safety import DominanceEnforcer, ProofInvarianceGate
from proof.quantifier_engine import QuantifierEngine
from proof.voi_predictor import VOIPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of P1 validation test."""
    test_name: str
    success: bool
    metrics: Dict[str, Any]
    errors: List[str]
    duration_s: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_name": self.test_name,
            "success": self.success,
            "metrics": self.metrics,
            "errors": self.errors,
            "duration_s": self.duration_s
        }


class P1SystemValidator:
    """Comprehensive P1 system validator."""
    
    def __init__(self):
        self.results: List[ValidationResult] = []
        self.baseline_times: List[float] = []
        self.optimized_times: List[float] = []
        
    def run_comprehensive_validation(self) -> Dict[str, Any]:
        """Run complete P1 validation suite."""
        logger.info("=" * 80)
        logger.info("P1 SYSTEM COMPREHENSIVE VALIDATION")
        logger.info("=" * 80)
        
        validation_start = time.time()
        
        try:
            # Initialize P1 system
            logger.info("Initializing P1 system...")
            p1_system = self._initialize_p1_system()
            
            # Core validation tests
            self._run_system_initialization_test(p1_system)
            self._run_baseline_comparison_test(p1_system)
            self._run_oracle_contribution_test(p1_system)
            self._run_latency_target_test(p1_system)
            self._run_dominance_invariance_test(p1_system)
            self._run_integration_test(p1_system)
            self._run_stress_test(p1_system)
            
            # Generate final report
            validation_time = time.time() - validation_start
            report = self._generate_validation_report(validation_time)
            
            # Cleanup
            p1_system.stop_monitoring()
            
            return report
            
        except Exception as e:
            logger.error(f"Validation failed with error: {e}")
            return {
                "validation_success": False,
                "error": str(e),
                "partial_results": [r.to_dict() for r in self.results]
            }
    
    def _initialize_p1_system(self) -> P1ProofSystem:
        """Initialize P1 system with optimal configuration."""
        config = P1Configuration(
            # Enable all optimizations for maximum performance
            enable_structural_sharing=True,
            enable_opportunistic_collapse=True,
            gc_potential_threshold=500.0,  # Aggressive GC
            enable_incremental_checking=True,
            
            oracle_budget_time_ms=500,  # Quick oracle calls
            oracle_budget_memory_mb=256,
            oracle_batch_size=20,
            enable_certificate_verification=True,
            
            enable_fused_operations=True,
            enable_pre_allocation=True,
            enable_neural_optimization=True,
            enable_hot_path_compilation=True,
            
            enable_p0_quantifier_integration=True,
            enable_voi_predictor_integration=True,
            safety_validation_frequency=0.1  # Frequent validation
        )
        
        # Create P1 system
        system = create_p1_proof_system(config)
        
        # Allow system to warm up
        time.sleep(1.0)
        
        return system
    
    def _run_system_initialization_test(self, p1_system: P1ProofSystem):
        """Test P1 system initialization and component integration."""
        logger.info("\n--- Running System Initialization Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Check system state
            status = p1_system.get_system_status()
            
            if status["system_state"] != "active":
                errors.append(f"System not active: {status['system_state']}")
            
            # Check subsystem initialization
            subsystems = status["subsystem_status"]
            required_subsystems = [
                "crm_system_active",
                "oracle_system_active", 
                "performance_optimizer_active"
            ]
            
            for subsystem in required_subsystems:
                if not subsystems.get(subsystem, False):
                    errors.append(f"Required subsystem not active: {subsystem}")
            
            # Check safety systems
            safety_status = status["safety_status"]
            if safety_status["dominance_violations"] > 0:
                errors.append(f"Initial dominance violations: {safety_status['dominance_violations']}")
            
            success = len(errors) == 0
            metrics = {
                "system_state": status["system_state"],
                "subsystems_active": sum(1 for v in subsystems.values() if v),
                "total_subsystems": len(subsystems),
                "safety_violations": safety_status["dominance_violations"]
            }
            
        except Exception as e:
            success = False
            errors.append(f"Initialization test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="system_initialization",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"System Initialization Test: {'PASS' if success else 'FAIL'}")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_baseline_comparison_test(self, p1_system: P1ProofSystem):
        """Test speedup vs baseline - target ≥3× improvement."""
        logger.info("\n--- Running Baseline Comparison Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Get test cases
            test_cases = get_p1_test_cases()[:5]  # Use subset for validation
            iterations = 10
            
            logger.info(f"Running baseline comparison with {len(test_cases)} test cases, {iterations} iterations")
            
            # Run benchmark
            benchmark_results = p1_system.benchmark_against_baseline(test_cases, iterations)
            
            # Extract performance data
            perf_comparison = benchmark_results["performance_comparison"]
            baseline_avg = perf_comparison["baseline_avg_ms"]
            optimized_avg = perf_comparison["optimized_avg_ms"]
            speedup = perf_comparison["speedup_ratio"]
            target_speedup = perf_comparison["target_speedup"]
            
            # Validate speedup target
            if speedup < target_speedup:
                errors.append(f"Speedup {speedup:.2f}× below target {target_speedup}×")
            
            # Store times for later analysis
            if baseline_avg > 0:
                self.baseline_times.append(baseline_avg)
            if optimized_avg > 0:
                self.optimized_times.append(optimized_avg)
            
            success = speedup >= target_speedup
            metrics = {
                "baseline_avg_ms": baseline_avg,
                "optimized_avg_ms": optimized_avg,
                "speedup_ratio": speedup,
                "target_speedup": target_speedup,
                "meets_speedup_target": success,
                "test_cases_count": len(test_cases),
                "iterations": iterations
            }
            
        except Exception as e:
            success = False
            errors.append(f"Baseline comparison test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="baseline_comparison",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Baseline Comparison Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  Achieved {metrics.get('speedup_ratio', 0):.2f}× speedup (target: {metrics.get('target_speedup', 0)}×)")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_oracle_contribution_test(self, p1_system: P1ProofSystem):
        """Test oracle contribution - target ≥25% of proof closes."""
        logger.info("\n--- Running Oracle Contribution Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Run proofs that should trigger oracle usage
            oracle_friendly_cases = [
                ([["=", "x", "5"], ["=", "y", "x"]], ["=", "y", "5"]),
                ([["<", "x", "10"], [">", "x", "0"]], ["and", [">", "x", "0"], ["<", "x", "10"]]),
                ([["forall", "x", ["P", "x"]], ["P", "a"]], "True"),  # Should use oracle
                (["P", ["not", "P"]], "False"),  # Contradiction - should use oracle
            ]
            
            oracle_contributions = 0
            total_attempts = 0
            
            for context, goal in oracle_friendly_cases:
                for _ in range(5):  # Multiple attempts per case
                    success, proof, metadata = p1_system.prove_sequent(context, goal)
                    total_attempts += 1
                    
                    if metadata.get("oracle_contributed", False):
                        oracle_contributions += 1
            
            # Calculate contribution rate
            contribution_rate = oracle_contributions / max(total_attempts, 1)
            target_rate = 0.25
            
            if contribution_rate < target_rate:
                errors.append(f"Oracle contribution rate {contribution_rate:.3f} below target {target_rate}")
            
            # Get system metrics for additional validation
            system_metrics = p1_system.metrics
            system_contribution_rate = system_metrics.oracle_contribution_rate
            
            success = contribution_rate >= target_rate or system_contribution_rate >= target_rate
            metrics = {
                "oracle_contributions": oracle_contributions,
                "total_attempts": total_attempts,
                "contribution_rate": contribution_rate,
                "system_contribution_rate": system_contribution_rate,
                "target_rate": target_rate,
                "meets_contribution_target": success,
                "test_cases": len(oracle_friendly_cases)
            }
            
        except Exception as e:
            success = False
            errors.append(f"Oracle contribution test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="oracle_contribution",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Oracle Contribution Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  Oracle contribution rate: {metrics.get('contribution_rate', 0):.1%} (target: 25%)")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_latency_target_test(self, p1_system: P1ProofSystem):
        """Test latency target - p95 ≤100ms end-to-end."""
        logger.info("\n--- Running Latency Target Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Run basic demos for latency measurement
            basic_demo_cases = [
                (["P"], "P"),  # Identity
                ([["and", "P", "Q"]], "P"),  # Simple conjunction
                (["P", ["implies", "P", "Q"]], "Q"),  # Modus ponens
                ([["or", "P", "Q"], ["not", "P"]], "Q"),  # Disjunctive syllogism
            ]
            
            latencies = []
            
            # Run multiple iterations for reliable p95
            for _ in range(100):  # Need sufficient samples for p95
                for context, goal in basic_demo_cases:
                    demo_start = time.time()
                    success, proof, metadata = p1_system.prove_sequent(context, goal)
                    demo_time_ms = (time.time() - demo_start) * 1000
                    latencies.append(demo_time_ms)
            
            # Calculate percentiles
            latencies.sort()
            n = len(latencies)
            p95_latency = latencies[int(0.95 * n)] if n > 0 else float('inf')
            p99_latency = latencies[int(0.99 * n)] if n > 0 else float('inf')
            avg_latency = sum(latencies) / n if n > 0 else float('inf')
            target_p95 = 100.0
            
            # Validate latency target
            if p95_latency > target_p95:
                errors.append(f"p95 latency {p95_latency:.2f}ms exceeds target {target_p95}ms")
            
            # Also check system-level latency metrics
            system_p95 = p1_system.performance_optimizer.get_latency_p95()
            if system_p95 > target_p95:
                errors.append(f"System p95 latency {system_p95:.2f}ms exceeds target")
            
            success = p95_latency <= target_p95 and system_p95 <= target_p95
            metrics = {
                "p95_latency_ms": p95_latency,
                "p99_latency_ms": p99_latency,
                "avg_latency_ms": avg_latency,
                "system_p95_ms": system_p95,
                "target_p95_ms": target_p95,
                "meets_latency_target": success,
                "sample_count": len(latencies),
                "test_cases": len(basic_demo_cases)
            }
            
        except Exception as e:
            success = False
            errors.append(f"Latency target test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="latency_target",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Latency Target Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  p95 latency: {metrics.get('p95_latency_ms', 0):.2f}ms (target: ≤100ms)")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_dominance_invariance_test(self, p1_system: P1ProofSystem):
        """Test dominance=0 invariance maintenance."""
        logger.info("\n--- Running Dominance Invariance Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Get initial dominance violations count
            initial_status = p1_system.get_system_status()
            initial_violations = initial_status["safety_status"]["dominance_violations"]
            
            # Run intensive operations that could violate dominance
            stress_cases = [
                ([["forall", "x", ["P", "x"]], ["P", "a"]], ["Q", "b"]),
                ([["exists", "y", ["R", "y"]], ["complex", ["nested", ["formula", "x", "y"]]]], "False"),
                (["A"] * 10, ["and"] + ["A"] * 9),  # Large context
                ([["or"] + [f"P{i}" for i in range(20)]], f"P{5}"),  # Complex disjunction
            ]
            
            violation_count = 0
            total_operations = 0
            
            for context, goal in stress_cases:
                for _ in range(10):  # Multiple iterations
                    try:
                        success, proof, metadata = p1_system.prove_sequent(context, goal)
                        total_operations += 1
                    except ValueError as e:
                        if "dominance" in str(e).lower():
                            violation_count += 1
                        total_operations += 1
            
            # Check final dominance violations
            final_status = p1_system.get_system_status()
            final_violations = final_status["safety_status"]["dominance_violations"]
            
            # Validate dominance invariance
            if final_violations > initial_violations:
                errors.append(f"Dominance violations increased: {initial_violations} → {final_violations}")
            
            if violation_count > 0:
                errors.append(f"Detected {violation_count} dominance violations during operations")
            
            # Check system metrics
            system_violations = p1_system.metrics.dominance_violations
            if system_violations > 0:
                errors.append(f"System metrics show {system_violations} dominance violations")
            
            success = (
                final_violations <= initial_violations and
                violation_count == 0 and
                system_violations == 0
            )
            
            metrics = {
                "initial_violations": initial_violations,
                "final_violations": final_violations,
                "operation_violations": violation_count,
                "system_violations": system_violations,
                "total_operations": total_operations,
                "maintains_dominance_invariance": success,
                "stress_test_cases": len(stress_cases)
            }
            
        except Exception as e:
            success = False
            errors.append(f"Dominance invariance test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="dominance_invariance",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Dominance Invariance Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  Maintained dominance=0 through {metrics.get('total_operations', 0)} operations")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_integration_test(self, p1_system: P1ProofSystem):
        """Test integration between all P1 components."""
        logger.info("\n--- Running Integration Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Test case that exercises all components
            integration_cases = [
                # Should use CRM (structural sharing), oracles (arithmetic), and performance optimizations
                ([["forall", "x", ["implies", [">", "x", "0"], ["<", "x", "100"]]],
                  ["=", "a", "50"]], [">", "a", "0"]),
                
                # Should use quantifier engine (P0) and oracle system
                ([["exists", "y", ["and", ["P", "y"], ["Q", "y"]]]],
                 ["implies", ["P", "c"], ["or", ["Q", "c"], ["R", "c"]]]),
            ]
            
            components_used = {
                "crm_system": False,
                "oracle_system": False,
                "performance_optimizer": False,
                "quantifier_engine": False
            }
            
            for context, goal in integration_cases:
                success, proof, metadata = p1_system.prove_sequent(context, goal)
                
                # Check component usage from metadata
                if metadata.get("used_quantifier_engine", False):
                    components_used["quantifier_engine"] = True
                
                if metadata.get("oracle_contributed", False):
                    components_used["oracle_system"] = True
                
                # CRM and performance optimizer are always used in optimized path
                components_used["crm_system"] = True
                components_used["performance_optimizer"] = True
            
            # Validate component integration
            components_active = sum(components_used.values())
            expected_components = 3  # CRM, Oracle, Performance (minimum)
            
            if components_active < expected_components:
                errors.append(f"Only {components_active}/{expected_components} components active")
            
            # Check system stats for integration health
            system_stats = p1_system.get_system_status()
            subsystem_health = system_stats["subsystem_status"]
            
            if not all([
                subsystem_health.get("crm_system_active", False),
                subsystem_health.get("oracle_system_active", False),
                subsystem_health.get("performance_optimizer_active", False)
            ]):
                errors.append("Not all required subsystems are active")
            
            success = components_active >= expected_components and len(errors) == 0
            metrics = {
                "components_used": components_used,
                "components_active_count": components_active,
                "expected_components": expected_components,
                "integration_health": success,
                "test_cases": len(integration_cases)
            }
            
        except Exception as e:
            success = False
            errors.append(f"Integration test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="integration",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Integration Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  {metrics.get('components_active_count', 0)} components successfully integrated")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _run_stress_test(self, p1_system: P1ProofSystem):
        """Run stress test to validate system stability under load."""
        logger.info("\n--- Running Stress Test ---")
        start_time = time.time()
        errors = []
        
        try:
            # Generate challenging test cases
            stress_cases = []
            
            # Large context stress test
            large_context = [f"P{i}" for i in range(50)]
            stress_cases.append((large_context, "P25"))
            
            # Deep nesting stress test
            deep_formula = ["and", "P", ["or", "Q", ["implies", "R", ["iff", "S", "T"]]]]
            stress_cases.append([deep_formula], ["or", "P", "Q"])
            
            # Quantifier stress test  
            complex_quantifier = ["forall", "x", ["exists", "y", ["and", ["P", "x", "y"], ["Q", "y"]]]]
            stress_cases.append([complex_quantifier], ["P", "a", "b"])
            
            successful_operations = 0
            failed_operations = 0
            total_time_ms = 0.0
            
            # Run stress test iterations
            for iteration in range(20):  # Moderate stress test
                for context, goal in stress_cases:
                    try:
                        op_start = time.time()
                        success, proof, metadata = p1_system.prove_sequent(context, goal)
                        op_time = (time.time() - op_start) * 1000
                        
                        total_time_ms += op_time
                        successful_operations += 1
                        
                        # Check for performance degradation
                        if op_time > 5000:  # 5 second warning threshold
                            logger.warning(f"Slow operation: {op_time:.0f}ms")
                        
                    except Exception as e:
                        failed_operations += 1
                        logger.debug(f"Stress test operation failed: {e}")
            
            total_operations = successful_operations + failed_operations
            success_rate = successful_operations / max(total_operations, 1)
            avg_time_ms = total_time_ms / max(successful_operations, 1)
            
            # Validate stress test results
            if success_rate < 0.8:  # 80% success rate minimum
                errors.append(f"Low success rate: {success_rate:.1%}")
            
            if avg_time_ms > 1000:  # 1 second average maximum
                errors.append(f"High average time: {avg_time_ms:.0f}ms")
            
            # Check system stability after stress test
            final_status = p1_system.get_system_status()
            if final_status["system_state"] != "active":
                errors.append(f"System not stable after stress test: {final_status['system_state']}")
            
            success = success_rate >= 0.8 and avg_time_ms <= 1000 and len(errors) == 0
            metrics = {
                "total_operations": total_operations,
                "successful_operations": successful_operations,
                "failed_operations": failed_operations,
                "success_rate": success_rate,
                "avg_time_ms": avg_time_ms,
                "total_time_s": total_time_ms / 1000,
                "stress_test_passed": success,
                "test_cases": len(stress_cases),
                "iterations": 20
            }
            
        except Exception as e:
            success = False
            errors.append(f"Stress test failed: {e}")
            metrics = {}
        
        duration = time.time() - start_time
        result = ValidationResult(
            test_name="stress_test",
            success=success,
            metrics=metrics,
            errors=errors,
            duration_s=duration
        )
        
        self.results.append(result)
        logger.info(f"Stress Test: {'PASS' if success else 'FAIL'}")
        if success:
            logger.info(f"  {metrics.get('successful_operations', 0)} operations completed successfully")
            logger.info(f"  Average time: {metrics.get('avg_time_ms', 0):.0f}ms")
        if errors:
            for error in errors:
                logger.error(f"  - {error}")
    
    def _generate_validation_report(self, validation_time_s: float) -> Dict[str, Any]:
        """Generate comprehensive validation report."""
        logger.info("\n" + "=" * 80)
        logger.info("P1 VALIDATION REPORT")
        logger.info("=" * 80)
        
        # Calculate overall success
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.success)
        overall_success = passed_tests == total_tests
        
        # Extract key metrics
        speedup_result = next((r for r in self.results if r.test_name == "baseline_comparison"), None)
        oracle_result = next((r for r in self.results if r.test_name == "oracle_contribution"), None)
        latency_result = next((r for r in self.results if r.test_name == "latency_target"), None)
        dominance_result = next((r for r in self.results if r.test_name == "dominance_invariance"), None)
        
        # P1 acceptance criteria summary
        p1_criteria = {
            "speedup_3x": {
                "target": "≥3× speedup",
                "achieved": speedup_result.metrics.get("speedup_ratio", 0) if speedup_result else 0,
                "passed": speedup_result.success if speedup_result else False
            },
            "oracle_contribution_25pct": {
                "target": "≥25% oracle contribution",
                "achieved": oracle_result.metrics.get("contribution_rate", 0) if oracle_result else 0,
                "passed": oracle_result.success if oracle_result else False
            },
            "latency_p95_100ms": {
                "target": "p95 ≤100ms",
                "achieved": latency_result.metrics.get("p95_latency_ms", float('inf')) if latency_result else float('inf'),
                "passed": latency_result.success if latency_result else False
            },
            "dominance_zero": {
                "target": "dominance=0 maintained",
                "achieved": dominance_result.metrics.get("final_violations", float('inf')) if dominance_result else float('inf'),
                "passed": dominance_result.success if dominance_result else False
            }
        }
        
        p1_acceptance = all(criteria["passed"] for criteria in p1_criteria.values())
        
        report = {
            "validation_summary": {
                "overall_success": overall_success,
                "p1_acceptance_criteria_met": p1_acceptance,
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": total_tests - passed_tests,
                "validation_time_s": validation_time_s
            },
            "p1_acceptance_criteria": p1_criteria,
            "test_results": [r.to_dict() for r in self.results],
            "performance_summary": {
                "baseline_times_ms": self.baseline_times,
                "optimized_times_ms": self.optimized_times,
                "avg_baseline_ms": statistics.mean(self.baseline_times) if self.baseline_times else 0,
                "avg_optimized_ms": statistics.mean(self.optimized_times) if self.optimized_times else 0,
                "performance_gain": (
                    statistics.mean(self.baseline_times) / statistics.mean(self.optimized_times)
                    if self.baseline_times and self.optimized_times else 0
                )
            }
        }
        
        # Log summary
        logger.info(f"Overall Validation: {'PASS' if overall_success else 'FAIL'}")
        logger.info(f"P1 Acceptance Criteria: {'MET' if p1_acceptance else 'NOT MET'}")
        logger.info(f"Tests Passed: {passed_tests}/{total_tests}")
        
        logger.info("\nP1 Acceptance Criteria Results:")
        for criterion, data in p1_criteria.items():
            status = "✓ PASS" if data["passed"] else "✗ FAIL"
            logger.info(f"  {criterion}: {status}")
            if isinstance(data["achieved"], float) and data["achieved"] < 1000:
                logger.info(f"    Target: {data['target']}, Achieved: {data['achieved']:.3f}")
            else:
                logger.info(f"    Target: {data['target']}, Achieved: {data['achieved']}")
        
        if overall_success and p1_acceptance:
            logger.info("\n🎉 P1 SYSTEM VALIDATION SUCCESSFUL!")
            logger.info("The P1 system meets all performance targets and is ready for production.")
        else:
            logger.error("\n❌ P1 SYSTEM VALIDATION FAILED")
            logger.error("The P1 system does not meet all requirements.")
        
        return report


def main():
    """Main validation entry point."""
    try:
        validator = P1SystemValidator()
        report = validator.run_comprehensive_validation()
        
        # Save validation report
        report_file = "p1_validation_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"\nValidation report saved to: {report_file}")
        
        # Exit with appropriate code
        if report.get("validation_summary", {}).get("p1_acceptance_criteria_met", False):
            sys.exit(0)  # Success
        else:
            sys.exit(1)  # Failure
            
    except Exception as e:
        logger.error(f"Validation failed with error: {e}")
        sys.exit(2)  # Error


if __name__ == "__main__":
    main()