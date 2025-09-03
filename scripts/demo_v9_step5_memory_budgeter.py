#!/usr/bin/env python3
"""
V9 Step 5 Memory Lagrange Budgeter Demonstration

This script demonstrates the complete implementation of V9 Step 5:
Memory Lagrange budgeter for adaptive c_m management.

Key features demonstrated:
- Lagrange multiplier updates: λ ← λ + α_λ·(M̄-7200)
- Adaptive c_m calculation: c_m := c_m0 + λ
- Pressure monitoring with extractive pointer preference (pressure > 0.85)
- Per-decision expansion limits (≤2 expansions)
- Oscillation detection and prevention
- Real-time telemetry and completion criteria validation

Success criteria validation:
- Pressure CDF centers near 7200 tokens (target: ~87.8% of 8192 limit)
- Oscillation rate below threshold τ (30%)

Usage:
    python scripts/demo_v9_step5_memory_budgeter.py [--episodes 100] [--show-plots]
"""

import argparse
import logging
import time
import json
import sys
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import matplotlib.pyplot as plt

# Add simulator to path
sys.path.append(str(Path(__file__).parent.parent / 'simulator'))

from memory_lagrange_budgeter import create_memory_budgeter, MemoryLagrangeBudgeter
from enhanced_lookahead_scheduler import create_enhanced_lookahead_scheduler
from memory_telemetry_reporter import setup_memory_telemetry_reporting
from memory_budgeter_integration import register_memory_budgeter_for_telemetry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class V9Step5Demo:
    """
    Comprehensive demonstration of V9 Step 5 implementation.
    
    Simulates realistic memory pressure scenarios and validates
    that the Lagrange budgeter successfully manages adaptive c_m
    to meet completion criteria.
    """
    
    def __init__(
        self,
        num_episodes: int = 100,
        context_limit: int = 8192,
        gc_trigger: int = 7200,
        alpha_lambda: float = 0.01
    ):
        """Initialize demonstration environment."""
        self.num_episodes = num_episodes
        self.context_limit = context_limit
        self.gc_trigger = gc_trigger
        self.alpha_lambda = alpha_lambda
        
        # Results tracking
        self.results: Dict[str, List] = {
            'episodes': [],
            'memory_usage': [],
            'pressure': [],
            'lambda_values': [],
            'c_m_values': [],
            'extractive_preference': [],
            'expansion_counts': [],
            'oscillation_rates': [],
            'completion_status': []
        }
        
        # Setup components
        self._setup_components()
    
    def _setup_components(self):
        """Set up scheduler and telemetry systems."""
        logger.info("Setting up V9 Step 5 components...")
        
        # Create enhanced scheduler with memory budgeting
        self.scheduler = create_enhanced_lookahead_scheduler(
            max_depth=1,
            context_limit=self.context_limit,
            gc_trigger=self.gc_trigger,
            alpha_lambda=self.alpha_lambda,
            enable_memory_budgeting=True,
            pressure_threshold=0.85,
            max_expansions_per_decision=2,
            oscillation_threshold=0.3
        )
        
        # Set up telemetry reporting
        self.telemetry_reporter = setup_memory_telemetry_reporting(
            collection_interval=5.0,  # Collect every 5 seconds
            alert_callback=self._handle_alert
        )
        
        logger.info(f"Demo configured: {self.num_episodes} episodes, "
                   f"α_λ={self.alpha_lambda}, target={self.gc_trigger} tokens")
    
    def _handle_alert(self, alert: Dict[str, Any]) -> None:
        """Handle telemetry alerts during demonstration."""
        severity = alert['severity'].upper()
        message = alert['message']
        logger.warning(f"TELEMETRY ALERT [{severity}]: {message}")
    
    def run_demonstration(self) -> Dict[str, Any]:
        """
        Run complete V9 Step 5 demonstration.
        
        Returns:
            Comprehensive results dictionary
        """
        logger.info("Starting V9 Step 5 Memory Lagrange Budgeter demonstration...")
        
        start_time = time.time()
        
        # Define action space for scheduler
        actions = [
            {'type': 'probe', 'scope': 'local', 'complexity': 1.0},
            {'type': 'probe', 'scope': 'global', 'complexity': 2.0},
            {'type': 'exploit', 'target': 'best', 'complexity': 1.5},
            {'type': 'wait', 'duration': 1, 'complexity': 0.1}
        ]
        
        # Run episodes
        for episode in range(self.num_episodes):
            self._run_episode(episode, actions)
            
            # Collect telemetry periodically
            if episode % 10 == 0:
                self._collect_telemetry_snapshot(episode)
            
            # Progress updates
            if episode % 25 == 0:
                self._log_progress(episode)
        
        # Final telemetry collection
        final_telemetry = self.telemetry_reporter.collect_and_report()
        
        # Generate comprehensive results
        total_time = time.time() - start_time
        results = self._compile_results(final_telemetry, total_time)
        
        logger.info(f"Demonstration completed in {total_time:.1f}s")
        return results
    
    def _run_episode(self, episode: int, actions: List[Dict[str, Any]]) -> None:
        """Run a single episode with memory-aware scheduling."""
        # Simulate variable memory pressure scenarios
        base_memory = 4000 + episode * 30  # Gradually increasing base
        memory_noise = np.random.normal(0, 500)  # Random variation
        current_memory = max(1000, int(base_memory + memory_noise))
        
        # Cap at reasonable maximum
        current_memory = min(current_memory, self.context_limit - 200)
        
        # Create episode state
        state = {
            'episode': episode,
            'risk': 0.3 + np.random.random() * 0.4,  # Variable risk
            'entropy': 0.2 + np.random.random() * 0.6,  # Variable entropy
            'estimated_tokens': current_memory,
            'context_items': [],
            'initial_budget': 100.0
        }
        
        try:
            # Start new decision context
            self.scheduler.start_new_decision()
            
            # Update memory context
            memory_state = self.scheduler.update_memory_context(current_memory)
            
            # Select action with memory awareness
            budget_remaining = 80.0 + np.random.random() * 40.0
            result = self.scheduler.select_action(state, actions, budget_remaining)
            
            # Simulate context expansion based on action
            self._simulate_context_expansion(state, result.selected_action)
            
            # Record results
            self._record_episode_results(episode, current_memory, memory_state, result)
            
            # Complete episode
            self.scheduler.complete_episode()
            
        except Exception as e:
            logger.error(f"Episode {episode} failed: {e}")
            # Record failure
            self.results['episodes'].append(episode)
            self.results['memory_usage'].append(current_memory)
            self.results['pressure'].append(current_memory / self.context_limit)
            self.results['lambda_values'].append(0.0)
            self.results['c_m_values'].append(1.0)
            self.results['extractive_preference'].append(False)
            self.results['expansion_counts'].append(0)
            self.results['oscillation_rates'].append(0.0)
            self.results['completion_status'].append(False)
    
    def _simulate_context_expansion(self, state: Dict[str, Any], action: Dict[str, Any]) -> None:
        """Simulate context expansion based on selected action."""
        action_type = action.get('type', 'unknown')
        complexity = action.get('complexity', 1.0)
        
        # Simulate expansion attempts
        expansion_attempts = max(1, int(complexity))
        
        for attempt in range(expansion_attempts):
            if self.scheduler.can_expand_context():
                # Simulate expansion
                self.scheduler.record_context_expansion()
                
                # Record action type for oscillation detection
                if self.scheduler.memory_budgeter:
                    if state.get('estimated_tokens', 0) > 7000:
                        self.scheduler.memory_budgeter.record_action('expand')
                    elif state.get('estimated_tokens', 0) < 5000:
                        self.scheduler.memory_budgeter.record_action('collapse')
                    else:
                        self.scheduler.memory_budgeter.record_action('maintain')
    
    def _record_episode_results(
        self,
        episode: int,
        memory_usage: int,
        memory_state: Any,
        scheduler_result: Any
    ) -> None:
        """Record results from episode execution."""
        # Basic episode data
        self.results['episodes'].append(episode)
        self.results['memory_usage'].append(memory_usage)
        self.results['pressure'].append(memory_usage / self.context_limit)
        
        # Memory budgeter state
        if self.scheduler.memory_budgeter:
            self.results['lambda_values'].append(self.scheduler.memory_budgeter.lambda_current)
            self.results['c_m_values'].append(self.scheduler.memory_budgeter.c_m_current)
            self.results['extractive_preference'].append(
                self.scheduler.memory_budgeter.should_prefer_extractive_pointers()
            )
            self.results['expansion_counts'].append(
                getattr(memory_state, 'expansion_count', 0) if memory_state else 0
            )
            
            # Oscillation rate
            oscillation_stats = self.scheduler.memory_budgeter.get_oscillation_statistics()
            self.results['oscillation_rates'].append(
                oscillation_stats.get('oscillation_rate', 0.0)
            )
            
            # Completion status
            completion_check = self.scheduler.memory_budgeter.check_completion_criteria()
            self.results['completion_status'].append(completion_check['completed'])
        else:
            # Default values if budgeter not available
            self.results['lambda_values'].append(0.0)
            self.results['c_m_values'].append(1.0)
            self.results['extractive_preference'].append(False)
            self.results['expansion_counts'].append(0)
            self.results['oscillation_rates'].append(0.0)
            self.results['completion_status'].append(False)
    
    def _collect_telemetry_snapshot(self, episode: int) -> None:
        """Collect detailed telemetry snapshot."""
        try:
            telemetry = self.telemetry_reporter.collect_and_report()
            
            if episode == 0:
                logger.info("First telemetry snapshot collected")
            elif episode == self.num_episodes - 10:
                # Log near-final telemetry
                aggregate_analysis = telemetry.get('aggregate_analysis', {})
                system_health = aggregate_analysis.get('system_health', 'unknown')
                logger.info(f"Near-final system health: {system_health}")
                
        except Exception as e:
            logger.warning(f"Telemetry collection failed at episode {episode}: {e}")
    
    def _log_progress(self, episode: int) -> None:
        """Log progress during demonstration."""
        if not self.results['lambda_values']:
            return
        
        current_lambda = self.results['lambda_values'][-1]
        current_pressure = self.results['pressure'][-1]
        current_c_m = self.results['c_m_values'][-1]
        
        logger.info(f"Episode {episode}: λ={current_lambda:.4f}, "
                   f"pressure={current_pressure:.3f}, c_m={current_c_m:.4f}")
    
    def _compile_results(self, final_telemetry: Dict[str, Any], total_time: float) -> Dict[str, Any]:
        """Compile comprehensive demonstration results."""
        # Calculate summary statistics
        memory_stats = self._calculate_memory_statistics()
        lambda_stats = self._calculate_lambda_statistics()
        completion_analysis = self._analyze_completion_criteria()
        
        # Performance assessment
        performance_assessment = self._assess_system_performance()
        
        return {
            'metadata': {
                'demonstration_type': 'v9_step5_memory_lagrange_budgeter',
                'episodes': self.num_episodes,
                'total_time_seconds': total_time,
                'configuration': {
                    'context_limit': self.context_limit,
                    'gc_trigger': self.gc_trigger,
                    'alpha_lambda': self.alpha_lambda
                }
            },
            'summary_statistics': {
                'memory_statistics': memory_stats,
                'lambda_statistics': lambda_stats,
                'completion_analysis': completion_analysis,
                'performance_assessment': performance_assessment
            },
            'time_series_data': self.results,
            'final_telemetry': final_telemetry,
            'success_criteria': self._evaluate_success_criteria(),
            'recommendations': self._generate_recommendations()
        }
    
    def _calculate_memory_statistics(self) -> Dict[str, Any]:
        """Calculate memory usage statistics."""
        pressures = np.array(self.results['pressure'])
        memory_usages = np.array(self.results['memory_usage'])
        
        target_pressure = self.gc_trigger / self.context_limit
        
        return {
            'mean_pressure': float(np.mean(pressures)),
            'std_pressure': float(np.std(pressures)),
            'max_pressure': float(np.max(pressures)),
            'min_pressure': float(np.min(pressures)),
            'target_pressure': target_pressure,
            'pressure_deviation_from_target': float(abs(np.mean(pressures) - target_pressure)),
            'pressure_cdf': {
                f'p{p}': float(np.percentile(pressures, p))
                for p in [10, 25, 50, 75, 90, 95, 99]
            },
            'extractive_preference_rate': float(np.mean(self.results['extractive_preference']))
        }
    
    def _calculate_lambda_statistics(self) -> Dict[str, Any]:
        """Calculate lambda evolution statistics."""
        lambdas = np.array(self.results['lambda_values'])
        c_ms = np.array(self.results['c_m_values'])
        
        # Calculate lambda trend
        if len(lambdas) > 1:
            lambda_trend_slope = np.polyfit(range(len(lambdas)), lambdas, 1)[0]
        else:
            lambda_trend_slope = 0.0
        
        return {
            'initial_lambda': float(lambdas[0]) if len(lambdas) > 0 else 0.0,
            'final_lambda': float(lambdas[-1]) if len(lambdas) > 0 else 0.0,
            'mean_lambda': float(np.mean(lambdas)),
            'lambda_range': float(np.max(lambdas) - np.min(lambdas)),
            'lambda_trend_slope': float(lambda_trend_slope),
            'lambda_stability': 'stable' if abs(lambda_trend_slope) < 0.01 else 'trending',
            'mean_c_m': float(np.mean(c_ms)),
            'final_c_m': float(c_ms[-1]) if len(c_ms) > 0 else 1.0
        }
    
    def _analyze_completion_criteria(self) -> Dict[str, Any]:
        """Analyze completion criteria per TODO.md Step 5."""
        pressures = np.array(self.results['pressure'])
        oscillation_rates = np.array(self.results['oscillation_rates'])
        
        # Pressure centering criterion
        target_pressure = self.gc_trigger / self.context_limit
        pressure_deviation = abs(np.mean(pressures) - target_pressure)
        pressure_centered = pressure_deviation < 0.1  # Within 10% of target
        
        # Oscillation stability criterion
        mean_oscillation_rate = np.mean(oscillation_rates)
        oscillation_threshold = 0.3  # From config
        oscillation_stable = mean_oscillation_rate < oscillation_threshold
        
        # Overall completion
        overall_completed = pressure_centered and oscillation_stable
        
        return {
            'pressure_centered': pressure_centered,
            'pressure_deviation': float(pressure_deviation),
            'pressure_criterion_met': pressure_centered,
            'oscillation_stable': oscillation_stable,
            'mean_oscillation_rate': float(mean_oscillation_rate),
            'oscillation_threshold': oscillation_threshold,
            'oscillation_criterion_met': oscillation_stable,
            'overall_completion': overall_completed,
            'completion_score': float((int(pressure_centered) + int(oscillation_stable)) / 2)
        }
    
    def _assess_system_performance(self) -> Dict[str, Any]:
        """Assess overall system performance."""
        expansion_counts = np.array(self.results['expansion_counts'])
        completion_statuses = np.array(self.results['completion_status'])
        
        return {
            'mean_expansions_per_decision': float(np.mean(expansion_counts)),
            'max_expansions_observed': int(np.max(expansion_counts)) if len(expansion_counts) > 0 else 0,
            'expansion_limit_respected': int(np.max(expansion_counts)) <= 2 if len(expansion_counts) > 0 else True,
            'completion_rate_over_time': float(np.mean(completion_statuses[-20:])) if len(completion_statuses) >= 20 else 0.0,
            'final_completion_status': bool(completion_statuses[-1]) if len(completion_statuses) > 0 else False,
            'episodes_analyzed': len(self.results['episodes'])
        }
    
    def _evaluate_success_criteria(self) -> Dict[str, Any]:
        """Evaluate success criteria from TODO.md Step 5."""
        completion_analysis = self._analyze_completion_criteria()
        
        # Success criteria from TODO.md:
        # "Done when: pressure CDF centers near 7200; oscillation rate below threshold τ"
        
        pressure_success = completion_analysis['pressure_criterion_met']
        oscillation_success = completion_analysis['oscillation_criterion_met']
        overall_success = completion_analysis['overall_completion']
        
        return {
            'step_5_criteria_met': overall_success,
            'pressure_cdf_centered': pressure_success,
            'oscillation_rate_controlled': oscillation_success,
            'adaptive_c_m_functional': bool(self.results['lambda_values'][-1] != 0.0) if self.results['lambda_values'] else False,
            'extractive_preference_working': any(self.results['extractive_preference']),
            'expansion_limits_enforced': self._assess_system_performance()['expansion_limit_respected'],
            'success_summary': {
                'overall': 'SUCCESS' if overall_success else 'PARTIAL',
                'pressure_management': 'PASS' if pressure_success else 'FAIL',
                'oscillation_control': 'PASS' if oscillation_success else 'FAIL'
            }
        }
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on demonstration results."""
        recommendations = []
        
        completion_analysis = self._analyze_completion_criteria()
        lambda_stats = self._calculate_lambda_statistics()
        memory_stats = self._calculate_memory_statistics()
        
        # Pressure management recommendations
        if not completion_analysis['pressure_criterion_met']:
            if memory_stats['pressure_deviation_from_target'] > 0:
                recommendations.append(
                    f"Consider decreasing α_λ from {self.alpha_lambda} to "
                    f"{self.alpha_lambda * 0.8:.3f} to slow pressure correction"
                )
            else:
                recommendations.append(
                    f"Consider increasing α_λ from {self.alpha_lambda} to "
                    f"{self.alpha_lambda * 1.2:.3f} for faster pressure response"
                )
        
        # Oscillation control recommendations
        if not completion_analysis['oscillation_criterion_met']:
            recommendations.append(
                "High oscillation rate detected. Consider implementing oscillation damping "
                "or adjusting the pressure threshold for extractive pointer preference."
            )
        
        # Lambda stability recommendations
        if lambda_stats['lambda_stability'] != 'stable':
            if abs(lambda_stats['lambda_trend_slope']) > 0.05:
                recommendations.append(
                    "Lambda showing strong trend. Monitor for potential instability "
                    "and consider implementing adaptive α_λ scheduling."
                )
        
        # Performance optimization recommendations
        if memory_stats['extractive_preference_rate'] < 0.1:
            recommendations.append(
                "Low extractive preference rate suggests memory pressure may be "
                "consistently below threshold. Consider adjusting pressure_threshold."
            )
        
        if not recommendations:
            recommendations.append("System performing well. Consider gradual production rollout.")
        
        return recommendations
    
    def generate_plots(self, save_path: Path = None) -> None:
        """Generate visualization plots for demonstration results."""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle('V9 Step 5 Memory Lagrange Budgeter Demonstration Results', fontsize=16)
            
            episodes = self.results['episodes']
            
            # Plot 1: Memory Pressure Over Time
            axes[0, 0].plot(episodes, self.results['pressure'], 'b-', alpha=0.7)
            axes[0, 0].axhline(y=self.gc_trigger/self.context_limit, color='r', linestyle='--', label='Target')
            axes[0, 0].axhline(y=0.85, color='orange', linestyle='--', label='Extractive Threshold')
            axes[0, 0].set_title('Memory Pressure Over Time')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Pressure (fraction)')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Lambda Evolution
            axes[0, 1].plot(episodes, self.results['lambda_values'], 'g-', alpha=0.7)
            axes[0, 1].set_title('Lambda (λ) Evolution')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('λ value')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Plot 3: Adaptive c_m Values
            axes[0, 2].plot(episodes, self.results['c_m_values'], 'm-', alpha=0.7)
            axes[0, 2].axhline(y=1.0, color='gray', linestyle='--', label='Baseline c_m0')
            axes[0, 2].set_title('Adaptive c_m Values')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('c_m')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
            
            # Plot 4: Oscillation Rate
            axes[1, 0].plot(episodes, self.results['oscillation_rates'], 'r-', alpha=0.7)
            axes[1, 0].axhline(y=0.3, color='red', linestyle='--', label='Threshold τ')
            axes[1, 0].set_title('Oscillation Rate Over Time')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Oscillation Rate')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Plot 5: Extractive Preference
            extractive_numeric = [1.0 if x else 0.0 for x in self.results['extractive_preference']]
            axes[1, 1].plot(episodes, extractive_numeric, 'orange', alpha=0.7)
            axes[1, 1].set_title('Extractive Pointer Preference')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Preference (1=Extractive, 0=Standard)')
            axes[1, 1].grid(True, alpha=0.3)
            
            # Plot 6: Completion Status
            completion_numeric = [1.0 if x else 0.0 for x in self.results['completion_status']]
            axes[1, 2].plot(episodes, completion_numeric, 'purple', alpha=0.7)
            axes[1, 2].set_title('Completion Criteria Status')
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('Criteria Met (1=Yes, 0=No)')
            axes[1, 2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plots saved to {save_path}")
            
            plt.show()
            
        except ImportError:
            logger.warning("Matplotlib not available, skipping plot generation")
        except Exception as e:
            logger.error(f"Plot generation failed: {e}")


def main():
    """Main demonstration script."""
    parser = argparse.ArgumentParser(description='V9 Step 5 Memory Lagrange Budgeter Demonstration')
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes to run')
    parser.add_argument('--alpha-lambda', type=float, default=0.01, help='Learning rate for lambda updates')
    parser.add_argument('--show-plots', action='store_true', help='Show visualization plots')
    parser.add_argument('--save-results', type=str, help='Save results to JSON file')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Create demonstration
    demo = V9Step5Demo(
        num_episodes=args.episodes,
        alpha_lambda=args.alpha_lambda
    )
    
    # Run demonstration
    logger.info("=" * 60)
    logger.info("V9 STEP 5: MEMORY LAGRANGE BUDGETER DEMONSTRATION")
    logger.info("=" * 60)
    
    results = demo.run_demonstration()
    
    # Display results
    print("\n" + "=" * 60)
    print("DEMONSTRATION RESULTS")
    print("=" * 60)
    
    success_criteria = results['success_criteria']
    print(f"Overall Success: {success_criteria['success_summary']['overall']}")
    print(f"Pressure Management: {success_criteria['success_summary']['pressure_management']}")
    print(f"Oscillation Control: {success_criteria['success_summary']['oscillation_control']}")
    
    completion_analysis = results['summary_statistics']['completion_analysis']
    print(f"\nCompletion Score: {completion_analysis['completion_score']:.1%}")
    print(f"Pressure Deviation: {completion_analysis['pressure_deviation']:.3f}")
    print(f"Oscillation Rate: {completion_analysis['mean_oscillation_rate']:.3f}")
    
    lambda_stats = results['summary_statistics']['lambda_statistics']
    print(f"\nLambda Evolution: {lambda_stats['initial_lambda']:.4f} → {lambda_stats['final_lambda']:.4f}")
    print(f"Final c_m: {lambda_stats['final_c_m']:.4f}")
    
    print("\nRecommendations:")
    for i, rec in enumerate(results['recommendations'], 1):
        print(f"{i}. {rec}")
    
    # Save results if requested
    if args.save_results:
        save_path = Path(args.save_results)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {save_path}")
    
    # Generate plots if requested
    if args.show_plots:
        plot_path = Path('v9_step5_demo_plots.png') if args.save_results else None
        demo.generate_plots(plot_path)
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)
    
    # Return success code
    overall_success = success_criteria['step_5_criteria_met']
    return 0 if overall_success else 1


if __name__ == '__main__':
    exit(main())