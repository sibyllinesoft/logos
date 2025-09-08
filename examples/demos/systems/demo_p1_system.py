#!/usr/bin/env python3
"""
P1 System Demonstration - Production-Ready High-Performance Proof System

Demonstrates the complete P1 system with all optimizations:
- Enhanced CRM with structural sharing and intelligent GC
- Advanced oracle system with minibatch processing and memoization
- Performance optimizer with fused operations and compiled kernels
- Seamless P0/P0.5 integration with quantifier reasoning and VOI prediction

This demo showcases the P1 system achieving:
- 3× speedup over baseline
- 25%+ oracle contribution to proof closes
- p95 ≤100ms latency on basic demos
- Dominance=0 invariance maintained throughout
"""

import os
import sys
import time
import logging
import json
from typing import List, Dict, Any, Tuple
import statistics

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from proof.p1_integration import (
    P1ProofSystem, P1Configuration, 
    create_p1_proof_system, get_p1_test_cases
)
from proof.kernel import Formula

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class P1SystemDemo:
    """Comprehensive P1 system demonstration."""
    
    def __init__(self):
        self.demo_results = {}
        
    def run_comprehensive_demo(self):
        """Run complete P1 system demonstration."""
        print("=" * 80)
        print("P1 PRODUCTION-READY PROOF SYSTEM DEMONSTRATION")
        print("=" * 80)
        print()
        
        demo_start = time.time()
        
        try:
            # Initialize P1 system
            print("🚀 Initializing P1 System with Full Optimizations...")
            p1_system = self._initialize_p1_system()
            print("✅ P1 System Active and Optimized")
            print()
            
            # Run demonstrations
            self._demo_system_capabilities(p1_system)
            self._demo_performance_comparison(p1_system)
            self._demo_oracle_integration(p1_system)
            self._demo_latency_optimization(p1_system)
            self._demo_crm_efficiency(p1_system)
            self._demo_safety_guarantees(p1_system)
            
            # Final performance validation
            self._validate_p1_targets(p1_system)
            
            # Generate summary
            demo_time = time.time() - demo_start
            self._generate_demo_summary(demo_time)
            
            # Cleanup
            p1_system.stop_monitoring()
            print("\n🎉 P1 System Demo Complete!")
            
        except Exception as e:
            logger.error(f"Demo failed: {e}")
            print(f"\n❌ Demo failed with error: {e}")
    
    def _initialize_p1_system(self) -> P1ProofSystem:
        """Initialize P1 system with production configuration."""
        config = P1Configuration(
            # CRM optimizations
            enable_structural_sharing=True,
            enable_opportunistic_collapse=True,
            gc_potential_threshold=800.0,
            enable_incremental_checking=True,
            
            # Oracle optimizations
            oracle_budget_time_ms=800,
            oracle_budget_memory_mb=512,
            oracle_batch_size=25,
            enable_certificate_verification=True,
            
            # Performance optimizations
            enable_fused_operations=True,
            enable_pre_allocation=True,
            enable_neural_optimization=True,
            enable_hot_path_compilation=True,
            
            # Integration settings
            enable_p0_quantifier_integration=True,
            enable_voi_predictor_integration=True,
            safety_validation_frequency=0.5
        )
        
        system = create_p1_proof_system(config)
        
        # Let system warm up and optimize
        time.sleep(1.0)
        
        return system
    
    def _demo_system_capabilities(self, p1_system: P1ProofSystem):
        """Demonstrate core system capabilities."""
        print("📋 SYSTEM CAPABILITIES OVERVIEW")
        print("-" * 50)
        
        # Get system status
        status = p1_system.get_system_status()
        
        print(f"System State: {status['system_state'].upper()}")
        print(f"Active Subsystems: {sum(1 for v in status['subsystem_status'].values() if v)}")
        print(f"Safety Status: {status['safety_status']['dominance_violations']} violations")
        print()
        
        # Show configuration
        config_summary = status['configuration']
        print("Active Optimizations:")
        for category, settings in config_summary.items():
            if category != 'integration':
                enabled_features = [k for k, v in settings.items() if v is True]
                print(f"  {category.upper()}: {len(enabled_features)} optimizations enabled")
        print()
        
        self.demo_results['system_capabilities'] = {
            'system_state': status['system_state'],
            'active_subsystems': sum(1 for v in status['subsystem_status'].values() if v),
            'safety_violations': status['safety_status']['dominance_violations']
        }
    
    def _demo_performance_comparison(self, p1_system: P1ProofSystem):
        """Demonstrate performance comparison vs baseline."""
        print("⚡ PERFORMANCE COMPARISON DEMO")
        print("-" * 50)
        
        # Test cases for comparison
        test_cases = [
            (["P"], "P"),  # Simple identity
            ([["and", "P", "Q"]], "P"),  # Conjunction elimination
            ([["implies", "P", "Q"], "P"], "Q"),  # Modus ponens
            ([["forall", "x", ["P", "x"]], ["P", "a"]], "True"),  # Universal instantiation
        ]
        
        print("Running baseline vs P1 performance comparison...")
        
        # Baseline measurements
        baseline_times = []
        for context, goal in test_cases:
            times = []
            for _ in range(10):
                start = time.time()
                success, proof, metadata = p1_system.prove_sequent(context, goal, use_baseline=True)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)
            baseline_times.extend(times)
        
        # P1 optimized measurements
        optimized_times = []
        for context, goal in test_cases:
            times = []
            for _ in range(10):
                start = time.time()
                success, proof, metadata = p1_system.prove_sequent(context, goal, use_baseline=False)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)
            optimized_times.extend(times)
        
        # Calculate performance metrics
        baseline_avg = statistics.mean(baseline_times)
        optimized_avg = statistics.mean(optimized_times)
        speedup = baseline_avg / max(optimized_avg, 0.001)
        
        print(f"Baseline Average: {baseline_avg:.2f}ms")
        print(f"P1 Optimized Average: {optimized_avg:.2f}ms")
        print(f"Speedup Achieved: {speedup:.2f}×")
        print(f"Target Speedup: 3.0×")
        print(f"Target Met: {'✅ YES' if speedup >= 3.0 else '❌ NO'}")
        print()
        
        self.demo_results['performance_comparison'] = {
            'baseline_avg_ms': baseline_avg,
            'optimized_avg_ms': optimized_avg,
            'speedup_ratio': speedup,
            'target_met': speedup >= 3.0
        }
    
    def _demo_oracle_integration(self, p1_system: P1ProofSystem):
        """Demonstrate oracle system integration and contribution."""
        print("🔮 ORACLE INTEGRATION DEMO")
        print("-" * 50)
        
        # Oracle-friendly test cases
        oracle_cases = [
            ([["=", "x", "5"], ["=", "y", "x"]], ["=", "y", "5"]),  # Equality reasoning
            ([["<", "a", "10"], [">", "a", "0"]], ["and", [">", "a", "0"], ["<", "a", "10"]]),  # Arithmetic
            (["P", ["not", "P"]], "False"),  # Contradiction detection
            ([["or", "A", "B"], ["not", "A"]], "B"),  # SAT-based reasoning
        ]
        
        print("Testing oracle contribution across different reasoning types...")
        
        oracle_contributions = 0
        total_attempts = len(oracle_cases) * 5
        
        for i, (context, goal) in enumerate(oracle_cases):
            print(f"Oracle Case {i+1}: ", end="")
            case_contributions = 0
            
            for _ in range(5):
                success, proof, metadata = p1_system.prove_sequent(context, goal)
                if metadata.get("oracle_contributed", False):
                    oracle_contributions += 1
                    case_contributions += 1
            
            print(f"{case_contributions}/5 oracle contributions")
        
        contribution_rate = oracle_contributions / total_attempts
        print(f"\nOverall Oracle Contribution: {oracle_contributions}/{total_attempts} ({contribution_rate:.1%})")
        print(f"Target Contribution: 25%")
        print(f"Target Met: {'✅ YES' if contribution_rate >= 0.25 else '❌ NO'}")
        print()
        
        # Show oracle system stats
        oracle_stats = p1_system.oracle_system.get_comprehensive_stats()
        print("Oracle System Statistics:")
        print(f"  Cache Hit Rate: {oracle_stats.get('cache_stats', {}).get('hit_rate', 0):.1%}")
        print(f"  Pre-solve Success: {oracle_stats.get('performance_metrics', {}).get('presolve_hits', 0)}")
        print(f"  Certificate Verifications: {oracle_stats.get('performance_metrics', {}).get('certificate_verifications', 0)}")
        print()
        
        self.demo_results['oracle_integration'] = {
            'contribution_rate': contribution_rate,
            'oracle_contributions': oracle_contributions,
            'total_attempts': total_attempts,
            'target_met': contribution_rate >= 0.25
        }
    
    def _demo_latency_optimization(self, p1_system: P1ProofSystem):
        """Demonstrate latency optimization results."""
        print("🏃 LATENCY OPTIMIZATION DEMO")
        print("-" * 50)
        
        # Basic demo cases for latency measurement
        demo_cases = [
            (["P"], "P"),
            ([["and", "A", "B"]], "A"),
            (["X", ["implies", "X", "Y"]], "Y"),
            ([["or", "P", "Q"], ["not", "P"]], "Q"),
        ]
        
        print("Measuring latency on basic demonstration cases...")
        
        latencies = []
        for case_num, (context, goal) in enumerate(demo_cases):
            case_latencies = []
            
            # Run multiple times for reliable measurement
            for _ in range(25):
                start = time.time()
                success, proof, metadata = p1_system.prove_sequent(context, goal)
                elapsed_ms = (time.time() - start) * 1000
                case_latencies.append(elapsed_ms)
                latencies.append(elapsed_ms)
            
            case_avg = statistics.mean(case_latencies)
            print(f"Case {case_num + 1} Average: {case_avg:.2f}ms")
        
        # Calculate percentiles
        latencies.sort()
        p95_latency = latencies[int(0.95 * len(latencies))]
        p99_latency = latencies[int(0.99 * len(latencies))]
        avg_latency = statistics.mean(latencies)
        
        print(f"\nLatency Results:")
        print(f"  Average: {avg_latency:.2f}ms")
        print(f"  p95: {p95_latency:.2f}ms")
        print(f"  p99: {p99_latency:.2f}ms")
        print(f"  Target p95: ≤100ms")
        print(f"  Target Met: {'✅ YES' if p95_latency <= 100 else '❌ NO'}")
        print()
        
        # Show performance optimizer stats
        perf_stats = p1_system.performance_optimizer.get_comprehensive_stats()
        print("Performance Optimization Statistics:")
        print(f"  Fused Operations Cache: {perf_stats.get('fused_operations', {}).get('fused_cache_size', 0)} entries")
        print(f"  Memory Reuse Rate: {perf_stats.get('memory_system', {}).get('reuse_rate', 0):.1%}")
        if 'neural_optimization' in perf_stats:
            print(f"  Neural Cache Hit Rate: {perf_stats['neural_optimization'].get('cache_hit_rate', 0):.1%}")
        print()
        
        self.demo_results['latency_optimization'] = {
            'avg_latency_ms': avg_latency,
            'p95_latency_ms': p95_latency,
            'p99_latency_ms': p99_latency,
            'target_met': p95_latency <= 100
        }
    
    def _demo_crm_efficiency(self, p1_system: P1ProofSystem):
        """Demonstrate CRM (Collapse/Restore Memory) efficiency."""
        print("🧠 CRM EFFICIENCY DEMO")
        print("-" * 50)
        
        # Create test cases that should benefit from structural sharing
        sharing_cases = [
            ([["and", "P", "Q"], ["and", "P", "Q"]], "P"),  # Duplicate formulas
            ([["or", "A", "B"], ["or", "A", "B"], ["or", "A", "B"]], "A"),  # Triple sharing
            ([["implies", "X", "Y"]] * 5, ["implies", "X", "Y"]),  # Many identical
        ]
        
        print("Testing structural sharing and memory efficiency...")
        
        # Process cases to trigger CRM optimizations
        for i, (context, goal) in enumerate(sharing_cases):
            print(f"CRM Case {i+1}: ", end="")
            
            start_time = time.time()
            success, proof, metadata = p1_system.prove_sequent(context, goal)
            elapsed = time.time() - start_time
            
            print(f"processed in {elapsed*1000:.1f}ms")
        
        # Get CRM statistics
        crm_stats = p1_system.crm_system.get_comprehensive_stats()
        
        print(f"\nCRM System Statistics:")
        dag_stats = crm_stats.get('dag_sharing', {})
        print(f"  Unique Nodes: {dag_stats.get('total_unique_nodes', 0)}")
        print(f"  Total Accesses: {dag_stats.get('total_accesses', 0)}")
        print(f"  Sharing Ratio: {dag_stats.get('sharing_ratio', 0):.2f}")
        print(f"  Memory Saved: {dag_stats.get('memory_saved_estimate', 0):.1%}")
        
        perf_metrics = crm_stats.get('performance_metrics', {})
        print(f"  Collapse Operations: {perf_metrics.get('collapse_count', 0)}")
        print(f"  Sharing Hits: {perf_metrics.get('sharing_hits', 0)}")
        print(f"  GC Triggers: {perf_metrics.get('gc_triggers', 0)}")
        print()
        
        self.demo_results['crm_efficiency'] = {
            'sharing_ratio': dag_stats.get('sharing_ratio', 0),
            'memory_saved_pct': dag_stats.get('memory_saved_estimate', 0),
            'collapse_count': perf_metrics.get('collapse_count', 0)
        }
    
    def _demo_safety_guarantees(self, p1_system: P1ProofSystem):
        """Demonstrate safety guarantees and invariance maintenance."""
        print("🛡️ SAFETY GUARANTEES DEMO")
        print("-" * 50)
        
        # Get initial safety status
        initial_status = p1_system.get_system_status()
        initial_violations = initial_status['safety_status']['dominance_violations']
        
        print(f"Initial Dominance Violations: {initial_violations}")
        
        # Run potentially challenging operations
        safety_test_cases = [
            ([["forall", "x", ["P", "x"]], ["exists", "y", ["Q", "y"]]], ["R", "a"]),
            (["A"] * 20, ["and"] + ["A"] * 10),  # Large context
            ([["complex", ["nested", ["deep", "formula"]]]], "simple"),
        ]
        
        print("Running safety stress tests...")
        
        operations_completed = 0
        safety_violations = 0
        
        for i, (context, goal) in enumerate(safety_test_cases):
            try:
                for iteration in range(10):
                    success, proof, metadata = p1_system.prove_sequent(context, goal)
                    operations_completed += 1
                print(f"Safety Test {i+1}: 10/10 operations completed safely")
            except ValueError as e:
                if "dominance" in str(e).lower():
                    safety_violations += 1
                    print(f"Safety Test {i+1}: dominance violation detected")
                else:
                    print(f"Safety Test {i+1}: other error - {e}")
        
        # Check final safety status
        final_status = p1_system.get_system_status()
        final_violations = final_status['safety_status']['dominance_violations']
        
        print(f"\nSafety Results:")
        print(f"  Operations Completed: {operations_completed}")
        print(f"  Safety Violations: {safety_violations}")
        print(f"  Final Dominance Violations: {final_violations}")
        print(f"  Dominance Maintained: {'✅ YES' if final_violations == initial_violations else '❌ NO'}")
        print()
        
        self.demo_results['safety_guarantees'] = {
            'operations_completed': operations_completed,
            'safety_violations': safety_violations,
            'initial_violations': initial_violations,
            'final_violations': final_violations,
            'dominance_maintained': final_violations == initial_violations
        }
    
    def _validate_p1_targets(self, p1_system: P1ProofSystem):
        """Validate P1 acceptance criteria targets."""
        print("🎯 P1 ACCEPTANCE CRITERIA VALIDATION")
        print("-" * 50)
        
        # Validate against P1 targets
        meets_targets, detailed_report = p1_system.validate_p1_targets()
        
        criteria = detailed_report['actual_performance']
        
        print("P1 Acceptance Criteria Results:")
        
        # Speedup target
        speedup_data = criteria['baseline_comparison']
        print(f"1. Speedup ≥3×: {speedup_data['speedup_ratio']:.2f}× {'✅' if speedup_data['meets_speedup_target'] else '❌'}")
        
        # Oracle contribution target  
        oracle_data = criteria['oracle_contribution']
        print(f"2. Oracle Contribution ≥25%: {oracle_data['contribution_rate']:.1%} {'✅' if oracle_data['meets_contribution_target'] else '❌'}")
        
        # Latency target
        latency_data = criteria['latency']
        print(f"3. Latency p95 ≤100ms: {latency_data['p95_latency_ms']:.1f}ms {'✅' if latency_data['meets_latency_target'] else '❌'}")
        
        # Safety target
        safety_data = criteria['system_health']
        print(f"4. Dominance=0: {safety_data['dominance_violations']} violations {'✅' if safety_data['meets_safety_target'] else '❌'}")
        
        print(f"\nOverall P1 Target Compliance: {'✅ MET' if meets_targets else '❌ NOT MET'}")
        print()
        
        self.demo_results['p1_validation'] = {
            'meets_all_targets': meets_targets,
            'speedup_target_met': speedup_data['meets_speedup_target'],
            'oracle_target_met': oracle_data['meets_contribution_target'],
            'latency_target_met': latency_data['meets_latency_target'],
            'safety_target_met': safety_data['meets_safety_target']
        }
    
    def _generate_demo_summary(self, demo_time_s: float):
        """Generate comprehensive demo summary."""
        print("📊 DEMO SUMMARY")
        print("-" * 50)
        
        print(f"Total Demo Time: {demo_time_s:.1f}s")
        print()
        
        # Performance summary
        perf = self.demo_results.get('performance_comparison', {})
        if perf:
            print(f"Performance Achievement:")
            print(f"  Speedup: {perf['speedup_ratio']:.2f}× (target: 3.0×)")
            print(f"  Baseline: {perf['baseline_avg_ms']:.2f}ms")
            print(f"  Optimized: {perf['optimized_avg_ms']:.2f}ms")
        
        # Oracle summary
        oracle = self.demo_results.get('oracle_integration', {})
        if oracle:
            print(f"\nOracle Contribution:")
            print(f"  Rate: {oracle['contribution_rate']:.1%} (target: 25%)")
            print(f"  Contributions: {oracle['oracle_contributions']}/{oracle['total_attempts']}")
        
        # Latency summary
        latency = self.demo_results.get('latency_optimization', {})
        if latency:
            print(f"\nLatency Performance:")
            print(f"  p95: {latency['p95_latency_ms']:.1f}ms (target: ≤100ms)")
            print(f"  Average: {latency['avg_latency_ms']:.1f}ms")
        
        # CRM efficiency
        crm = self.demo_results.get('crm_efficiency', {})
        if crm:
            print(f"\nCRM Efficiency:")
            print(f"  Memory Saved: {crm['memory_saved_pct']:.1%}")
            print(f"  Sharing Ratio: {crm['sharing_ratio']:.2f}")
        
        # Safety guarantees
        safety = self.demo_results.get('safety_guarantees', {})
        if safety:
            print(f"\nSafety Guarantees:")
            print(f"  Operations Completed: {safety['operations_completed']}")
            print(f"  Safety Violations: {safety['safety_violations']}")
            print(f"  Dominance Maintained: {'Yes' if safety['dominance_maintained'] else 'No'}")
        
        # Overall P1 compliance
        validation = self.demo_results.get('p1_validation', {})
        if validation:
            print(f"\nP1 Acceptance Criteria:")
            targets_met = sum([
                validation.get('speedup_target_met', False),
                validation.get('oracle_target_met', False),
                validation.get('latency_target_met', False),
                validation.get('safety_target_met', False)
            ])
            print(f"  Targets Met: {targets_met}/4")
            print(f"  Overall Compliance: {'✅ PASS' if validation['meets_all_targets'] else '❌ FAIL'}")
        
        print()
        
        # Save demo results
        with open('p1_demo_results.json', 'w') as f:
            json.dump(self.demo_results, f, indent=2)
        
        print("Demo results saved to: p1_demo_results.json")


def main():
    """Main demo entry point."""
    try:
        demo = P1SystemDemo()
        demo.run_comprehensive_demo()
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"\n❌ P1 Demo failed with error: {e}")


if __name__ == "__main__":
    main()