#!/usr/bin/env python3
"""
Scheduler Microbenchmark Demonstration
Complete end-to-end demonstration of scheduler microbenchmarks with off-policy replay validation.
"""

import json
import logging
import time
from pathlib import Path
import numpy as np
from typing import Dict, Any, List
import sys
import os

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.scheduler_microbenchmarks import (
    SchedulerMicrobenchmarkSuite, 
    create_scheduler_microbenchmark_suite,
    ReplayLogEntry,
    OffPolicyReplayResult,
    EntropyAnalysisResult
)
from simulator.calibration import VOICalibrator

logger = logging.getLogger(__name__)

class MockLRMScheduler:
    """
    Mock LRM scheduler for demonstration purposes.
    
    Simulates realistic scheduler behavior with controllable quality levels
    to demonstrate microbenchmark capabilities.
    """
    
    def __init__(self, quality_level: str = "good"):
        self.quality_level = quality_level
        
        # Quality parameters
        self.quality_params = {
            "perfect": {
                "voi_correlation": 0.95,
                "delta_risk_noise": 0.01,
                "cost_noise": 0.05,
                "bias": 0.0
            },
            "good": {
                "voi_correlation": 0.80,
                "delta_risk_noise": 0.03,
                "cost_noise": 0.10,
                "bias": 0.01
            },
            "mediocre": {
                "voi_correlation": 0.60,
                "delta_risk_noise": 0.08,
                "cost_noise": 0.20,
                "bias": 0.02
            },
            "poor": {
                "voi_correlation": 0.30,
                "delta_risk_noise": 0.15,
                "cost_noise": 0.35,
                "bias": 0.05
            }
        }
        
        self.params = self.quality_params.get(quality_level, self.quality_params["good"])
    
    def __call__(self, belief_state: Dict[str, Any], action_slate: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Mock scheduler function that predicts VOI, delta risk, and cost.
        
        Args:
            belief_state: Current belief state
            action_slate: Available actions
            
        Returns:
            Dictionary with scheduler predictions
        """
        if not action_slate:
            return {
                'voi_prediction': 0.0,
                'delta_risk_prediction': 0.0,
                'cost_prediction': 1.0,
                'chosen_action': {}
            }
        
        # Generate predictions for each action with quality-dependent accuracy
        action_scores = []
        
        for action in action_slate:
            # Use action characteristics to generate realistic predictions
            base_voi = self._compute_base_voi(action, belief_state)
            base_delta_risk = self._compute_base_delta_risk(action, belief_state)
            base_cost = self._compute_base_cost(action, belief_state)
            
            # Add quality-dependent noise
            voi_pred = base_voi + np.random.normal(0, 1 - self.params["voi_correlation"]) * 0.1
            delta_risk_pred = base_delta_risk + np.random.normal(0, self.params["delta_risk_noise"])
            cost_pred = max(base_cost + np.random.normal(0, self.params["cost_noise"]), 0.1)
            
            # Add systematic bias
            voi_pred += self.params["bias"]
            
            action_scores.append({
                'action': action,
                'voi_prediction': voi_pred,
                'delta_risk_prediction': delta_risk_pred,
                'cost_prediction': cost_pred,
                'composite_score': voi_pred  # Simple scoring
            })
        
        # Select best action
        best_action = max(action_scores, key=lambda x: x['composite_score'])
        
        return {
            'voi_prediction': best_action['voi_prediction'],
            'delta_risk_prediction': best_action['delta_risk_prediction'],
            'cost_prediction': best_action['cost_prediction'],
            'chosen_action': best_action['action']
        }
    
    def _compute_base_voi(self, action: Dict[str, Any], belief_state: Dict[str, Any]) -> float:
        """Compute base VOI for action."""
        if action.get('type', '').startswith('probe'):
            return np.random.uniform(0.02, 0.12)  # Probes generally have positive VOI
        else:
            return np.random.uniform(-0.05, 0.08)  # Regular actions vary
    
    def _compute_base_delta_risk(self, action: Dict[str, Any], belief_state: Dict[str, Any]) -> float:
        """Compute base delta risk for action."""
        action_type = action.get('type', '')
        if 'optimal' in action_type or action.get('optimal_hint', False):
            return np.random.uniform(0.05, 0.15)  # Good actions
        elif action_type.startswith('probe'):
            return np.random.uniform(-0.02, 0.05)  # Probes may not directly improve risk
        else:
            return np.random.uniform(-0.08, 0.08)  # Random actions
    
    def _compute_base_cost(self, action: Dict[str, Any], belief_state: Dict[str, Any]) -> float:
        """Compute base cost for action."""
        if action.get('type', '').startswith('probe'):
            return np.random.uniform(1.0, 2.5)  # Probes are more expensive
        else:
            return np.random.uniform(0.5, 1.5)  # Regular actions

def generate_mock_golden_dataset(n_samples: int = 100, 
                                domain: str = "hanoi",
                                template: str = "numeric",
                                noise: str = "mild") -> List[Dict[str, Any]]:
    """
    Generate mock golden dataset for demonstration.
    
    Args:
        n_samples: Number of samples to generate
        domain: Problem domain
        template: Template type
        noise: Noise regime
        
    Returns:
        List of golden test cases
    """
    golden_dataset = []
    
    for i in range(n_samples):
        np.random.seed(i + 1000)
        
        # Generate belief state
        belief_state = {
            'state_id': f"{domain}_state_{i}",
            'complexity': np.random.uniform(0.2, 0.8),
            'uncertainty': np.random.uniform(0.1, 0.6),
            'template': template,
            'noise_regime': noise
        }
        
        # Generate action slate
        n_actions = np.random.randint(4, 8)
        action_slate = []
        
        for j in range(n_actions):
            if j < 2:  # Always include some probes
                action_slate.append({
                    'type': f'probe_{np.random.choice(["lookahead", "sampling", "heuristic"])}',
                    'action_id': f"probe_{j}",
                    'domain': domain
                })
            else:
                action_slate.append({
                    'type': 'regular_action',
                    'action_id': f"action_{j}",
                    'domain': domain,
                    'optimal_hint': np.random.random() < 0.3  # Some actions are near-optimal
                })
        
        # Generate ground truth outcomes
        ground_truth_outcomes = []
        for action in action_slate:
            outcome = _generate_mock_outcome(action, belief_state, noise, i + j * 100)
            ground_truth_outcomes.append(outcome)
        
        # Select optimal action
        voi_values = [outcome['voi_true'] for outcome in ground_truth_outcomes]
        optimal_idx = int(np.argmax(voi_values))
        
        golden_dataset.append({
            'case_id': f"{domain}_{template}_{noise}_{i}",
            'domain': domain,
            'template': template,
            'noise_regime': noise,
            'belief_state': belief_state,
            'action_slate': action_slate,
            'ground_truth': ground_truth_outcomes[optimal_idx],
            'all_outcomes': ground_truth_outcomes,
            'optimal_action_idx': optimal_idx
        })
    
    return golden_dataset

def _generate_mock_outcome(action: Dict[str, Any], 
                          belief_state: Dict[str, Any], 
                          noise: str, 
                          seed: int) -> Dict[str, Any]:
    """Generate mock ground truth outcome."""
    np.random.seed(seed)
    
    # Base outcomes
    if action.get('type', '').startswith('probe'):
        base_delta_risk = np.random.uniform(-0.02, 0.08)
        base_cost = np.random.uniform(1.0, 2.5)
        is_probe = True
        probe_type = action.get('type', '').replace('probe_', '')
    else:
        base_delta_risk = np.random.uniform(-0.05, 0.12)
        base_cost = np.random.uniform(0.5, 1.5)
        is_probe = False
        probe_type = None
    
    # Apply noise
    noise_levels = {'none': 0.0, 'mild': 0.3, 'heavy': 0.7}
    noise_mult = noise_levels.get(noise, 0.3)
    
    delta_risk = base_delta_risk + np.random.normal(0, 0.03 * noise_mult)
    cost = max(base_cost + np.random.normal(0, 0.1 * noise_mult), 0.1)
    
    # Compute VOI
    if is_probe:
        voi_true = max(delta_risk * 0.7 - cost * 0.2, -0.1)
    else:
        voi_true = delta_risk - cost * 0.1
    
    return {
        'delta_risk': delta_risk,
        'cost': cost,
        'voi_true': voi_true,
        'is_probe': is_probe,
        'probe_type': probe_type,
        'environment_context': {
            'noise_regime': noise,
            'base_delta_risk': base_delta_risk,
            'base_cost': base_cost
        }
    }

def run_comprehensive_demo():
    """Run comprehensive demonstration of scheduler microbenchmarks."""
    print("="*80)
    print("SCHEDULER MICROBENCHMARK COMPREHENSIVE DEMONSTRATION")
    print("="*80)
    
    # Create benchmark suite
    print("\n1. Creating scheduler microbenchmark suite...")
    suite = create_scheduler_microbenchmark_suite()
    print("   ✓ Microbenchmark suite created")
    
    # Test different scheduler quality levels
    quality_levels = ["perfect", "good", "mediocre", "poor"]
    
    results_by_quality = {}
    
    for quality in quality_levels:
        print(f"\n2. Testing '{quality}' scheduler quality level...")
        
        # Create scheduler
        scheduler = MockLRMScheduler(quality_level=quality)
        
        # Generate golden dataset
        golden_dataset = generate_mock_golden_dataset(
            n_samples=150,
            domain="hanoi",
            template="numeric", 
            noise="mild"
        )
        print(f"   ✓ Generated {len(golden_dataset)} golden test cases")
        
        # Run microbenchmark
        start_time = time.time()
        results = suite.run_microbenchmark(
            scheduler_fn=scheduler,
            golden_dataset=golden_dataset,
            domain="hanoi",
            template="numeric",
            noise_regime="mild"
        )
        duration = time.time() - start_time
        
        results_by_quality[quality] = results
        
        # Print results for this quality level
        print(f"   ✓ Microbenchmark completed in {duration:.2f}s")
        print(f"     Off-policy replay acceptance: {'✓' if results.off_policy_replay.acceptance_criteria_met else '✗'}")
        print(f"     Entropy convergence: {'✓' if results.entropy_analysis.converged else '✗'}")
        print(f"     VOI prediction accuracy: {results.voi_prediction_accuracy:.3f}")
        print(f"     Probe efficiency: {results.probe_efficiency:.3f}")
        
        # Detailed metrics
        replay = results.off_policy_replay
        entropy = results.entropy_analysis
        print(f"     Replay R² (ΔRisk): {replay.r2_delta_risk:.3f}")
        print(f"     Replay slope (ΔRisk): {replay.slope_delta_risk:.3f}")
        print(f"     Entropy reduction: {entropy.initial_entropy - entropy.final_entropy:.3f}")
        print(f"     Monotonicity violations: {entropy.monotonicity_violations}")
    
    # Generate comprehensive report
    print("\n3. Generating comprehensive report...")
    comprehensive_report = suite.generate_benchmark_report()
    
    # Print summary comparison
    print("\n4. Quality Level Comparison Summary:")
    print("-" * 80)
    print(f"{'Quality':<10} {'Replay OK':<10} {'Entropy OK':<12} {'VOI Acc':<8} {'Probe Eff':<10}")
    print("-" * 80)
    
    for quality in quality_levels:
        results = results_by_quality[quality]
        replay_ok = "✓" if results.off_policy_replay.acceptance_criteria_met else "✗"
        entropy_ok = "✓" if results.entropy_analysis.converged else "✗"
        voi_acc = f"{results.voi_prediction_accuracy:.3f}"
        probe_eff = f"{results.probe_efficiency:.3f}"
        
        print(f"{quality:<10} {replay_ok:<10} {entropy_ok:<12} {voi_acc:<8} {probe_eff:<10}")
    
    print("-" * 80)
    
    # Test noise sensitivity
    print("\n5. Testing noise sensitivity...")
    noise_regimes = ["none", "mild", "heavy"]
    noise_results = {}
    
    good_scheduler = MockLRMScheduler(quality_level="good")
    
    for noise in noise_regimes:
        print(f"   Testing {noise} noise regime...")
        
        golden_dataset = generate_mock_golden_dataset(
            n_samples=100,
            domain="hanoi",
            template="numeric",
            noise=noise
        )
        
        results = suite.run_microbenchmark(
            scheduler_fn=good_scheduler,
            golden_dataset=golden_dataset,
            domain="hanoi", 
            template="numeric",
            noise_regime=noise
        )
        
        noise_results[noise] = results
        print(f"     VOI accuracy: {results.voi_prediction_accuracy:.3f}")
        print(f"     Replay R²: {results.off_policy_replay.r2_delta_risk:.3f}")
    
    # Print noise sensitivity analysis
    print("\n6. Noise Sensitivity Analysis:")
    print("-" * 60)
    print(f"{'Noise':<10} {'VOI Acc':<10} {'Replay R²':<12} {'Entropy Conv':<12}")
    print("-" * 60)
    
    for noise in noise_regimes:
        results = noise_results[noise]
        voi_acc = f"{results.voi_prediction_accuracy:.3f}"
        replay_r2 = f"{results.off_policy_replay.r2_delta_risk:.3f}"
        entropy_conv = "✓" if results.entropy_analysis.converged else "✗"
        
        print(f"{noise:<10} {voi_acc:<10} {replay_r2:<12} {entropy_conv:<12}")
    
    print("-" * 60)
    
    # Test cross-domain consistency  
    print("\n7. Testing cross-domain consistency...")
    domains = ["hanoi", "blocks", "arithmetic"]
    domain_results = {}
    
    for domain in domains:
        print(f"   Testing {domain} domain...")
        
        golden_dataset = generate_mock_golden_dataset(
            n_samples=80,
            domain=domain,
            template="numeric",
            noise="mild"
        )
        
        results = suite.run_microbenchmark(
            scheduler_fn=good_scheduler,
            golden_dataset=golden_dataset,
            domain=domain,
            template="numeric", 
            noise_regime="mild"
        )
        
        domain_results[domain] = results
        print(f"     VOI accuracy: {results.voi_prediction_accuracy:.3f}")
    
    # Generate final comprehensive report
    final_report = suite.generate_benchmark_report(
        output_path="artifacts/scheduler_benchmarks/demo_comprehensive_report.json"
    )
    
    print("\n8. Final Summary:")
    print("="*60)
    summary = final_report.get('summary', {})
    print(f"Total benchmarks run: {summary.get('total_benchmarks', 0)}")
    print(f"Overall replay acceptance rate: {summary.get('replay_acceptance_rate', 0):.3f}")
    print(f"Overall entropy convergence rate: {summary.get('entropy_convergence_rate', 0):.3f}")
    print(f"Mean VOI accuracy: {summary.get('mean_voi_accuracy', 0):.3f}")
    print(f"Mean probe efficiency: {summary.get('mean_probe_efficiency', 0):.3f}")
    
    acceptance_summary = final_report.get('acceptance_criteria_summary', {})
    print(f"Overall system pass rate: {acceptance_summary.get('overall_pass_rate', 0):.3f}")
    
    print("\nDemonstration completed successfully!")
    print("Full report saved to: artifacts/scheduler_benchmarks/demo_comprehensive_report.json")
    print("="*80)

def run_focused_entropy_demo():
    """Run focused demonstration of entropy analysis capabilities."""
    print("\n" + "="*60)
    print("FOCUSED ENTROPY ANALYSIS DEMONSTRATION")
    print("="*60)
    
    # Create entropy analyzer directly
    from simulator.scheduler_microbenchmarks import ProbeChoiceEntropyAnalyzer
    
    analyzer = ProbeChoiceEntropyAnalyzer()
    
    print("Simulating probe choice sequence with convergence...")
    
    # Simulate a sequence of probe choices that shows convergence
    probe_sequences = [
        # Initial high entropy (uniform distribution)
        {'lookahead': 25, 'sampling': 25, 'constraint': 25, 'heuristic': 25},
        # Starting to favor lookahead
        {'lookahead': 40, 'sampling': 20, 'constraint': 20, 'heuristic': 20},
        # More convergence
        {'lookahead': 60, 'sampling': 15, 'constraint': 15, 'heuristic': 10},
        # Strong preference emerging
        {'lookahead': 80, 'sampling': 10, 'constraint': 5, 'heuristic': 5},
        # Convergence with slight dither
        {'lookahead': 85, 'sampling': 8, 'constraint': 4, 'heuristic': 3},
        # Stable convergence
        {'lookahead': 90, 'sampling': 5, 'constraint': 3, 'heuristic': 2},
        {'lookahead': 88, 'sampling': 6, 'constraint': 3, 'heuristic': 3},
        # Final convergence
        {'lookahead': 92, 'sampling': 4, 'constraint': 2, 'heuristic': 2}
    ]
    
    entropies = []
    for i, probe_counts in enumerate(probe_sequences):
        timestamp = i * 1.0  # 1 second intervals
        entropy_val = analyzer.update_probe_distribution(probe_counts, timestamp)
        entropies.append(entropy_val)
        
        print(f"Step {i+1}: Entropy = {entropy_val:.3f} bits")
        print(f"  Distribution: {probe_counts}")
    
    # Analyze convergence
    result = analyzer.analyze_convergence()
    
    print(f"\nEntropy Analysis Results:")
    print(f"Initial entropy: {result.initial_entropy:.3f} bits")
    print(f"Final entropy: {result.final_entropy:.3f} bits")
    print(f"Entropy reduction: {result.initial_entropy - result.final_entropy:.3f} bits")
    print(f"Convergence step: {result.convergence_step}")
    print(f"Monotonicity violations: {result.monotonicity_violations}")
    print(f"Max entropy increase: {result.max_entropy_increase:.3f}")
    print(f"Entropy decrease rate: {result.entropy_rate:.3f} bits/sec")
    print(f"Converged: {'✓' if result.converged else '✗'}")
    
    # Test probe dithering detection
    print("\n" + "-"*40)
    print("Testing probe dithering detection...")
    
    analyzer_dither = ProbeChoiceEntropyAnalyzer()
    
    # Simulate problematic dithering behavior
    dither_sequences = [
        {'lookahead': 50, 'sampling': 30, 'constraint': 10, 'heuristic': 10},
        {'lookahead': 30, 'sampling': 50, 'constraint': 10, 'heuristic': 10},
        {'lookahead': 60, 'sampling': 20, 'constraint': 10, 'heuristic': 10},
        {'lookahead': 25, 'sampling': 55, 'constraint': 10, 'heuristic': 10},
        {'lookahead': 70, 'sampling': 15, 'constraint': 10, 'heuristic': 5},
        {'lookahead': 20, 'sampling': 60, 'constraint': 15, 'heuristic': 5}
    ]
    
    for i, probe_counts in enumerate(dither_sequences):
        entropy_val = analyzer_dither.update_probe_distribution(probe_counts, i * 1.0)
        print(f"Dither Step {i+1}: Entropy = {entropy_val:.3f} bits")
    
    dither_result = analyzer_dither.analyze_convergence()
    print(f"\nDithering Analysis:")
    print(f"Monotonicity violations: {dither_result.monotonicity_violations}")
    print(f"Converged: {'✗ (dithering detected)' if dither_result.monotonicity_violations > 1 else '✓'}")
    
    print("Entropy analysis demonstration completed!")

def main():
    """Main demonstration function."""
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create output directory
    Path("artifacts/scheduler_benchmarks").mkdir(parents=True, exist_ok=True)
    
    # Run comprehensive demo
    run_comprehensive_demo()
    
    # Run focused entropy demo
    run_focused_entropy_demo()
    
    print("\n🎉 All demonstrations completed successfully!")

if __name__ == "__main__":
    main()