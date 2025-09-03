#!/usr/bin/env python3
"""
Scheduler Microbenchmark Evaluation Integration
Integrates comprehensive scheduler microbenchmarks with LRM V5 evaluation pipeline.
"""

import json
import yaml
import argparse
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import sys
import os

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.scheduler_microbenchmarks import (
    SchedulerMicrobenchmarkSuite, 
    create_scheduler_microbenchmark_suite,
    ReplayLogEntry
)
from simulator.floor_context import FloorContextManager
from simulator.action_selector import RiskBasedActionSelector
from simulator.risk import RiskConfig
from simulator.lrm_v4_backbone import LRMBackboneModel

logger = logging.getLogger(__name__)

@dataclass
class SchedulerEvaluationConfig:
    """Configuration for scheduler evaluation."""
    golden_dataset_path: str
    domains: List[str]
    templates: List[str]
    noise_regimes: List[str]
    min_samples_per_regime: int = 50
    output_dir: str = "artifacts/scheduler_benchmarks"
    enable_voi_calibration: bool = True
    enable_cross_validation: bool = True
    statistical_confidence: float = 0.95
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'SchedulerEvaluationConfig':
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict.get('scheduler_evaluation', {}))

class LRMSchedulerAdapter:
    """
    Adapter to wrap LRM V5 model as scheduler function for microbenchmarks.
    
    Provides consistent interface between LRM model and microbenchmark suite.
    """
    
    def __init__(self, 
                 model_path: str,
                 risk_config: Optional[RiskConfig] = None,
                 device: str = "cpu"):
        self.model_path = model_path
        self.risk_config = risk_config or RiskConfig()
        self.device = device
        self.model = None
        self.action_selector = None
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load LRM model and initialize components."""
        try:
            # Load LRM backbone model
            self.model = LRMBackboneModel.load_from_checkpoint(
                self.model_path,
                map_location=self.device,
                strict=False
            )
            self.model.eval()
            
            # Initialize action selector
            self.action_selector = RiskBasedActionSelector(
                domain="general", 
                risk_config=self.risk_config
            )
            
            logger.info(f"LRM scheduler adapter loaded from {self.model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load LRM model: {e}")
            raise
    
    def __call__(self, belief_state: Dict[str, Any], action_slate: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run scheduler on belief state with fixed action slate.
        
        Args:
            belief_state: Current belief state
            action_slate: Fixed list of available actions
            
        Returns:
            Dictionary with scheduler predictions and chosen action
        """
        if not self.model or not action_slate:
            return {
                'voi_prediction': 0.0,
                'delta_risk_prediction': 0.0,
                'cost_prediction': 1.0,
                'chosen_action': action_slate[0] if action_slate else {}
            }
        
        try:
            # Convert belief state to model input format
            model_input = self._prepare_model_input(belief_state, action_slate)
            
            # Get model predictions
            with torch.no_grad():
                model_output = self.model(model_input)
            
            # Extract predictions
            voi_prediction = self._extract_voi_prediction(model_output)
            delta_risk_predictions = self._extract_delta_risk_predictions(model_output, len(action_slate))
            cost_predictions = self._extract_cost_predictions(model_output, len(action_slate))
            
            # Select best action using predicted values
            best_action_idx = self._select_best_action(
                delta_risk_predictions, cost_predictions
            )
            
            chosen_action = action_slate[best_action_idx] if best_action_idx < len(action_slate) else action_slate[0]
            
            return {
                'voi_prediction': float(voi_prediction),
                'delta_risk_prediction': float(delta_risk_predictions[best_action_idx]),
                'cost_prediction': float(cost_predictions[best_action_idx]),
                'chosen_action': chosen_action,
                'all_delta_risk_predictions': delta_risk_predictions.tolist(),
                'all_cost_predictions': cost_predictions.tolist()
            }
            
        except Exception as e:
            logger.warning(f"Scheduler evaluation failed: {e}")
            return {
                'voi_prediction': 0.0,
                'delta_risk_prediction': 0.0,
                'cost_prediction': 1.0,
                'chosen_action': action_slate[0] if action_slate else {}
            }
    
    def _prepare_model_input(self, belief_state: Dict[str, Any], action_slate: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Prepare belief state and actions for model input."""
        # This is a simplified version - real implementation would depend on LRM input format
        return {
            'belief_state': belief_state,
            'actions': action_slate,
            'batch_size': 1
        }
    
    def _extract_voi_prediction(self, model_output: Dict[str, Any]) -> float:
        """Extract VOI prediction from model output."""
        # Extract VOI head output if available
        if 'voi_prediction' in model_output:
            return float(model_output['voi_prediction'].item())
        elif 'logits' in model_output:
            # Use final layer output as proxy
            logits = model_output['logits']
            return float(logits.mean().item())
        else:
            return 0.0
    
    def _extract_delta_risk_predictions(self, model_output: Dict[str, Any], n_actions: int) -> np.ndarray:
        """Extract ΔRisk predictions for each action."""
        if 'delta_risk_predictions' in model_output:
            predictions = model_output['delta_risk_predictions']
            return predictions.cpu().numpy()
        else:
            # Use uniform predictions as fallback
            return np.zeros(n_actions)
    
    def _extract_cost_predictions(self, model_output: Dict[str, Any], n_actions: int) -> np.ndarray:
        """Extract cost predictions for each action."""
        if 'cost_predictions' in model_output:
            predictions = model_output['cost_predictions']
            return predictions.cpu().numpy()
        else:
            # Use uniform costs as fallback
            return np.ones(n_actions)
    
    def _select_best_action(self, delta_risk_pred: np.ndarray, cost_pred: np.ndarray) -> int:
        """Select best action based on ΔRisk/cost ratio."""
        # Avoid division by zero
        cost_pred = np.maximum(cost_pred, 1e-6)
        ratios = delta_risk_pred / cost_pred
        
        # Select action with highest positive ratio, or least negative if all negative
        return int(np.argmax(ratios))

class GoldenDatasetGenerator:
    """
    Generator for golden test datasets with ground truth outcomes.
    
    Creates controlled test scenarios for scheduler microbenchmarks.
    """
    
    def __init__(self, floor_context_manager: FloorContextManager):
        self.floor_context = floor_context_manager
    
    def generate_golden_dataset(self, 
                               domain: str,
                               template: str,
                               noise_regime: str,
                               n_samples: int = 100) -> List[Dict[str, Any]]:
        """
        Generate golden dataset for specified domain/template/noise combination.
        
        Args:
            domain: Problem domain (hanoi, blocks, arithmetic)
            template: Template type (numeric, symbolic, blocks, combo)
            noise_regime: Noise regime (none, mild, heavy)
            n_samples: Number of samples to generate
            
        Returns:
            List of golden test cases with belief states and ground truth
        """
        logger.info(f"Generating golden dataset: {domain}/{template}/{noise_regime} ({n_samples} samples)")
        
        golden_dataset = []
        
        for i in range(n_samples):
            try:
                # Generate test scenario
                test_case = self._generate_test_case(domain, template, noise_regime, i)
                
                if test_case:
                    golden_dataset.append(test_case)
                    
            except Exception as e:
                logger.warning(f"Failed to generate test case {i}: {e}")
                continue
        
        logger.info(f"Generated {len(golden_dataset)} golden test cases")
        return golden_dataset
    
    def _generate_test_case(self, 
                           domain: str, 
                           template: str, 
                           noise_regime: str, 
                           case_id: int) -> Optional[Dict[str, Any]]:
        """Generate a single golden test case."""
        
        # Generate belief state based on domain
        belief_state = self._generate_belief_state(domain, template, case_id)
        
        # Generate action slate
        action_slate = self._generate_action_slate(domain, belief_state, case_id)
        
        # Simulate ground truth outcomes for each action
        ground_truth_outcomes = []
        for action in action_slate:
            outcome = self._simulate_ground_truth_outcome(
                belief_state, action, domain, noise_regime
            )
            ground_truth_outcomes.append(outcome)
        
        # Select ground truth based on optimal action
        optimal_action_idx = self._select_optimal_action(ground_truth_outcomes)
        ground_truth = ground_truth_outcomes[optimal_action_idx]
        
        return {
            'case_id': case_id,
            'domain': domain,
            'template': template,
            'noise_regime': noise_regime,
            'belief_state': belief_state,
            'action_slate': action_slate,
            'ground_truth': ground_truth,
            'all_outcomes': ground_truth_outcomes,
            'optimal_action_idx': optimal_action_idx
        }
    
    def _generate_belief_state(self, domain: str, template: str, case_id: int) -> Dict[str, Any]:
        """Generate belief state for domain/template."""
        np.random.seed(case_id + 1000)  # Deterministic but varied
        
        if domain == "hanoi":
            n_disks = np.random.choice([3, 4, 5])
            # Generate partial Tower of Hanoi state
            return {
                'towers': [[i for i in range(n_disks, 0, -1)], [], []],
                'num_disks': n_disks,
                'moves_made': np.random.randint(0, n_disks * 2),
                'template': template
            }
        
        elif domain == "blocks":
            n_blocks = np.random.choice([4, 5, 6])
            # Generate blocks world state
            return {
                'blocks': [f'block_{i}' for i in range(n_blocks)],
                'stacks': [['block_0', 'block_1'], ['block_2'], ['block_3']] if n_blocks >= 4 else [['block_0'], ['block_1']],
                'goal': ['block_0', 'block_1', 'block_2', 'block_3'] if n_blocks >= 4 else ['block_0', 'block_1'],
                'template': template
            }
        
        elif domain == "arithmetic":
            # Generate arithmetic puzzle state
            target = np.random.randint(50, 200)
            current = np.random.randint(1, 50)
            return {
                'target': target,
                'current': current,
                'operations_allowed': ['add', 'multiply', 'subtract'],
                'moves_made': np.random.randint(0, 5),
                'template': template
            }
        
        else:
            # Generic belief state
            return {
                'state_vector': np.random.random(10).tolist(),
                'goal_vector': np.random.random(10).tolist(),
                'template': template
            }
    
    def _generate_action_slate(self, 
                              domain: str, 
                              belief_state: Dict[str, Any], 
                              case_id: int) -> List[Dict[str, Any]]:
        """Generate action slate for belief state."""
        np.random.seed(case_id + 2000)
        
        if domain == "hanoi":
            # Generate valid Hanoi moves
            actions = []
            n_towers = 3
            for from_tower in range(n_towers):
                for to_tower in range(n_towers):
                    if from_tower != to_tower:
                        actions.append({
                            'type': 'move',
                            'from_tower': from_tower,
                            'to_tower': to_tower,
                            'domain': domain
                        })
            return actions[:6]  # Limit to 6 actions
        
        elif domain == "blocks":
            # Generate block moves
            actions = []
            blocks = belief_state.get('blocks', [])
            for block in blocks[:4]:  # Limit complexity
                actions.extend([
                    {'type': 'move', 'block': block, 'destination': 'table', 'domain': domain},
                    {'type': 'move', 'block': block, 'destination': 'stack', 'domain': domain}
                ])
            return actions[:6]
        
        elif domain == "arithmetic":
            # Generate arithmetic operations
            current = belief_state.get('current', 1)
            return [
                {'type': 'add', 'value': 5, 'domain': domain},
                {'type': 'add', 'value': 10, 'domain': domain},
                {'type': 'multiply', 'value': 2, 'domain': domain},
                {'type': 'multiply', 'value': 3, 'domain': domain},
                {'type': 'subtract', 'value': 3, 'domain': domain}
            ]
        
        else:
            # Generic actions
            return [
                {'type': 'generic', 'action_id': i, 'domain': domain}
                for i in range(5)
            ]
    
    def _simulate_ground_truth_outcome(self, 
                                     belief_state: Dict[str, Any],
                                     action: Dict[str, Any],
                                     domain: str,
                                     noise_regime: str) -> Dict[str, Any]:
        """Simulate ground truth outcome for action."""
        
        # Base outcomes without noise
        base_delta_risk = np.random.uniform(-0.1, 0.1)  # Some actions improve, some don't
        base_cost = np.random.uniform(0.5, 2.0)
        
        # Add noise based on regime
        noise_multipliers = {'none': 0.0, 'mild': 0.3, 'heavy': 0.7}
        noise_mult = noise_multipliers.get(noise_regime, 0.0)
        
        noise_delta_risk = np.random.normal(0, 0.05 * noise_mult)
        noise_cost = np.random.normal(0, 0.2 * noise_mult)
        
        final_delta_risk = base_delta_risk + noise_delta_risk
        final_cost = max(base_cost + noise_cost, 0.1)  # Ensure positive cost
        
        # Determine if this is a probe action
        is_probe = action.get('type', '').startswith('probe') or np.random.random() < 0.3
        probe_type = np.random.choice(['lookahead', 'sampling', 'constraint', 'heuristic']) if is_probe else None
        
        # VOI is positive for beneficial actions
        voi_true = max(final_delta_risk - final_cost * 0.1, -0.05)  # Small penalty for cost
        
        return {
            'delta_risk': final_delta_risk,
            'cost': final_cost,
            'voi_true': voi_true,
            'is_probe': is_probe,
            'probe_type': probe_type,
            'environment_context': {
                'noise_regime': noise_regime,
                'domain': domain,
                'base_delta_risk': base_delta_risk,
                'base_cost': base_cost,
                'noise_applied': noise_mult > 0
            }
        }
    
    def _select_optimal_action(self, outcomes: List[Dict[str, Any]]) -> int:
        """Select optimal action based on true VOI."""
        voi_values = [outcome['voi_true'] for outcome in outcomes]
        return int(np.argmax(voi_values))

class SchedulerMicrobenchmarkEvaluator:
    """
    Main evaluator that orchestrates scheduler microbenchmarks across domains.
    """
    
    def __init__(self, config: SchedulerEvaluationConfig):
        self.config = config
        self.benchmark_suite = create_scheduler_microbenchmark_suite()
        self.results: Dict[str, Any] = {}
        
        # Initialize components
        self.floor_context = FloorContextManager()
        self.golden_generator = GoldenDatasetGenerator(self.floor_context)
        
        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def run_comprehensive_evaluation(self, 
                                   model_path: str,
                                   device: str = "cpu") -> Dict[str, Any]:
        """
        Run comprehensive scheduler microbenchmark evaluation.
        
        Args:
            model_path: Path to LRM model checkpoint
            device: Device for model inference
            
        Returns:
            Dictionary with comprehensive evaluation results
        """
        logger.info("Starting comprehensive scheduler microbenchmark evaluation")
        
        # Initialize scheduler adapter
        scheduler = LRMSchedulerAdapter(model_path, device=device)
        
        # Run benchmarks across all combinations
        all_results = {}
        
        for domain in self.config.domains:
            for template in self.config.templates:
                for noise_regime in self.config.noise_regimes:
                    result_key = f"{domain}_{template}_{noise_regime}"
                    
                    logger.info(f"Evaluating: {result_key}")
                    
                    try:
                        # Generate or load golden dataset
                        golden_dataset = self._get_golden_dataset(domain, template, noise_regime)
                        
                        if len(golden_dataset) < self.config.min_samples_per_regime:
                            logger.warning(f"Insufficient samples for {result_key}: {len(golden_dataset)}")
                            continue
                        
                        # Run microbenchmark
                        benchmark_result = self.benchmark_suite.run_microbenchmark(
                            scheduler_fn=scheduler,
                            golden_dataset=golden_dataset,
                            domain=domain,
                            template=template,
                            noise_regime=noise_regime
                        )
                        
                        all_results[result_key] = benchmark_result
                        
                        # Save individual result
                        self._save_individual_result(result_key, benchmark_result)
                        
                    except Exception as e:
                        logger.error(f"Benchmark failed for {result_key}: {e}")
                        continue
        
        # Generate comprehensive report
        comprehensive_report = self.benchmark_suite.generate_benchmark_report(
            output_path=os.path.join(self.config.output_dir, "comprehensive_report.json")
        )
        
        # Add evaluation metadata
        comprehensive_report['evaluation_metadata'] = {
            'model_path': model_path,
            'config': self.config.__dict__,
            'timestamp': time.time(),
            'total_benchmarks_run': len(all_results),
            'device': device
        }
        
        # Save cross-validation results if enabled
        if self.config.enable_cross_validation:
            cv_results = self._run_cross_validation(scheduler, all_results)
            comprehensive_report['cross_validation'] = cv_results
        
        self.results = comprehensive_report
        return comprehensive_report
    
    def _get_golden_dataset(self, domain: str, template: str, noise_regime: str) -> List[Dict[str, Any]]:
        """Get or generate golden dataset for evaluation."""
        cache_path = os.path.join(
            self.config.output_dir, 
            f"golden_dataset_{domain}_{template}_{noise_regime}.json"
        )
        
        # Try to load cached dataset
        if Path(cache_path).exists():
            try:
                with open(cache_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cached dataset: {e}")
        
        # Generate new dataset
        golden_dataset = self.golden_generator.generate_golden_dataset(
            domain=domain,
            template=template,
            noise_regime=noise_regime,
            n_samples=self.config.min_samples_per_regime * 2  # Generate extra for robustness
        )
        
        # Cache dataset
        try:
            with open(cache_path, 'w') as f:
                json.dump(golden_dataset, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to cache dataset: {e}")
        
        return golden_dataset
    
    def _save_individual_result(self, result_key: str, result) -> None:
        """Save individual benchmark result."""
        output_path = os.path.join(self.config.output_dir, f"{result_key}_result.json")
        
        try:
            with open(output_path, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save individual result for {result_key}: {e}")
    
    def _run_cross_validation(self, scheduler, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Run cross-validation analysis across domains and templates."""
        logger.info("Running cross-validation analysis")
        
        # Group results by different dimensions
        by_domain = defaultdict(list)
        by_template = defaultdict(list)
        by_noise = defaultdict(list)
        
        for key, result in all_results.items():
            domain, template, noise = key.split('_')
            by_domain[domain].append(result)
            by_template[template].append(result)
            by_noise[noise].append(result)
        
        cv_results = {
            'domain_consistency': self._analyze_consistency(by_domain),
            'template_consistency': self._analyze_consistency(by_template),
            'noise_sensitivity': self._analyze_noise_sensitivity(by_noise)
        }
        
        return cv_results
    
    def _analyze_consistency(self, grouped_results: Dict[str, List[Any]]) -> Dict[str, Any]:
        """Analyze consistency across grouped results."""
        consistency = {}
        
        for group_name, results in grouped_results.items():
            if len(results) < 2:
                continue
            
            # Extract key metrics
            replay_acceptances = [r.off_policy_replay.acceptance_criteria_met for r in results]
            entropy_convergences = [r.entropy_analysis.converged for r in results]
            voi_accuracies = [r.voi_prediction_accuracy for r in results]
            
            consistency[group_name] = {
                'replay_acceptance_rate': np.mean(replay_acceptances),
                'replay_acceptance_std': np.std(replay_acceptances),
                'entropy_convergence_rate': np.mean(entropy_convergences),
                'voi_accuracy_mean': np.mean(voi_accuracies),
                'voi_accuracy_std': np.std(voi_accuracies),
                'n_results': len(results)
            }
        
        return consistency
    
    def _analyze_noise_sensitivity(self, by_noise: Dict[str, List[Any]]) -> Dict[str, Any]:
        """Analyze sensitivity to different noise regimes."""
        sensitivity = {}
        
        # Compare performance across noise levels
        noise_levels = ['none', 'mild', 'heavy']
        metrics = ['replay_acceptance_rate', 'entropy_convergence_rate', 'voi_accuracy']
        
        for metric in metrics:
            metric_values = {}
            for noise in noise_levels:
                if noise in by_noise:
                    if metric == 'replay_acceptance_rate':
                        values = [r.off_policy_replay.acceptance_criteria_met for r in by_noise[noise]]
                    elif metric == 'entropy_convergence_rate':
                        values = [r.entropy_analysis.converged for r in by_noise[noise]]
                    else:  # voi_accuracy
                        values = [r.voi_prediction_accuracy for r in by_noise[noise]]
                    
                    metric_values[noise] = np.mean(values) if values else 0.0
            
            # Compute sensitivity (drop from none to heavy)
            if 'none' in metric_values and 'heavy' in metric_values:
                sensitivity[f'{metric}_degradation'] = metric_values['none'] - metric_values['heavy']
            
            sensitivity[f'{metric}_by_noise'] = metric_values
        
        return sensitivity

def main():
    parser = argparse.ArgumentParser(description="Run comprehensive scheduler microbenchmarks")
    parser.add_argument('--config', required=True, help='Path to evaluation configuration YAML')
    parser.add_argument('--model-path', required=True, help='Path to LRM model checkpoint')
    parser.add_argument('--device', default='cpu', help='Device for model inference (cpu/cuda)')
    parser.add_argument('--output-dir', help='Override output directory from config')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    config = SchedulerEvaluationConfig.from_yaml(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    
    # Run evaluation
    evaluator = SchedulerMicrobenchmarkEvaluator(config)
    results = evaluator.run_comprehensive_evaluation(
        model_path=args.model_path,
        device=args.device
    )
    
    # Print summary
    print("\n" + "="*60)
    print("SCHEDULER MICROBENCHMARK EVALUATION COMPLETE")
    print("="*60)
    
    summary = results.get('summary', {})
    print(f"Total benchmarks: {summary.get('total_benchmarks', 0)}")
    print(f"Replay acceptance rate: {summary.get('replay_acceptance_rate', 0):.3f}")
    print(f"Entropy convergence rate: {summary.get('entropy_convergence_rate', 0):.3f}")
    print(f"Mean VOI accuracy: {summary.get('mean_voi_accuracy', 0):.3f}")
    print(f"Mean probe efficiency: {summary.get('mean_probe_efficiency', 0):.3f}")
    
    acceptance_summary = results.get('acceptance_criteria_summary', {})
    print(f"\nOverall pass rate: {acceptance_summary.get('overall_pass_rate', 0):.3f}")
    
    print(f"\nFull results saved to: {config.output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()