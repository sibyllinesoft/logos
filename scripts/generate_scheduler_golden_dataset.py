#!/usr/bin/env python3
"""
Generate Golden Datasets for Scheduler Microbenchmarks
Creates controlled test scenarios with ground truth outcomes for scheduler evaluation.
"""

import json
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.floor_context import FloorContextManager
from simulator.risk import calculate_risk, RiskConfig
from teachers.hanoi_opt import solve_hanoi_optimal
from teachers.blocks_astar import solve_blocks_astar
from teachers.arith_eval import solve_arithmetic

logger = logging.getLogger(__name__)

@dataclass
class GoldenDatasetConfig:
    """Configuration for golden dataset generation."""
    output_path: str
    domains: List[str]
    templates: List[str]
    noise_regimes: List[str]
    samples_per_combination: int = 200
    random_seed: int = 2025
    parallel_workers: int = 4
    
    # Domain-specific settings
    hanoi_config: Dict[str, Any] = None
    blocks_config: Dict[str, Any] = None
    arithmetic_config: Dict[str, Any] = None
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'GoldenDatasetConfig':
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        generation_config = config_dict.get('golden_dataset_generation', {})
        
        return cls(
            output_path=generation_config.get('output_path', 'artifacts/golden_datasets/scheduler_microbenchmarks.json'),
            domains=config_dict['scheduler_evaluation']['domains'],
            templates=config_dict['scheduler_evaluation']['templates'],
            noise_regimes=config_dict['scheduler_evaluation']['noise_regimes'],
            samples_per_combination=generation_config.get('samples_per_combination', 200),
            random_seed=generation_config.get('random_seed', 2025),
            parallel_workers=generation_config.get('parallel_workers', 4),
            hanoi_config=generation_config.get('hanoi', {}),
            blocks_config=generation_config.get('blocks', {}),
            arithmetic_config=generation_config.get('arithmetic', {})
        )

class EnhancedGoldenDatasetGenerator:
    """
    Enhanced golden dataset generator with domain-specific optimal solutions.
    
    Generates high-quality test cases with precise ground truth outcomes
    using domain-specific solvers and controlled noise injection.
    """
    
    def __init__(self, config: GoldenDatasetConfig):
        self.config = config
        self.risk_config = RiskConfig()
        self.floor_context = FloorContextManager()
        
        # Initialize domain-specific configurations
        self.hanoi_config = config.hanoi_config or {'disk_range': [3, 5], 'max_moves_ratio': 2.0}
        self.blocks_config = config.blocks_config or {'block_range': [4, 6], 'max_stack_height': 4}
        self.arithmetic_config = config.arithmetic_config or {'target_range': [50, 200], 'operation_depth': 5}
    
    def generate_comprehensive_dataset(self) -> Dict[str, Any]:
        """
        Generate comprehensive golden dataset across all domain/template/noise combinations.
        
        Returns:
            Dictionary containing the complete golden dataset
        """
        logger.info("Starting comprehensive golden dataset generation")
        
        all_combinations = [
            (domain, template, noise)
            for domain in self.config.domains
            for template in self.config.templates
            for noise in self.config.noise_regimes
        ]
        
        logger.info(f"Generating {len(all_combinations)} combinations with {self.config.samples_per_combination} samples each")
        
        comprehensive_dataset = {
            'metadata': {
                'generation_timestamp': time.time(),
                'config': self.config.__dict__,
                'total_combinations': len(all_combinations),
                'samples_per_combination': self.config.samples_per_combination,
                'random_seed': self.config.random_seed
            },
            'datasets': {}
        }
        
        # Use parallel processing for faster generation
        if self.config.parallel_workers > 1:
            logger.info(f"Using {self.config.parallel_workers} parallel workers")
            with ProcessPoolExecutor(max_workers=self.config.parallel_workers) as executor:
                future_to_combination = {
                    executor.submit(
                        self._generate_combination_dataset,
                        domain, template, noise, self.config.samples_per_combination
                    ): (domain, template, noise)
                    for domain, template, noise in all_combinations
                }
                
                for future in as_completed(future_to_combination):
                    domain, template, noise = future_to_combination[future]
                    combination_key = f"{domain}_{template}_{noise}"
                    
                    try:
                        dataset = future.result()
                        comprehensive_dataset['datasets'][combination_key] = dataset
                        logger.info(f"Generated {len(dataset)} samples for {combination_key}")
                    except Exception as e:
                        logger.error(f"Failed to generate dataset for {combination_key}: {e}")
        else:
            # Sequential generation
            for domain, template, noise in all_combinations:
                combination_key = f"{domain}_{template}_{noise}"
                logger.info(f"Generating dataset for {combination_key}")
                
                try:
                    dataset = self._generate_combination_dataset(domain, template, noise, self.config.samples_per_combination)
                    comprehensive_dataset['datasets'][combination_key] = dataset
                    logger.info(f"Generated {len(dataset)} samples for {combination_key}")
                except Exception as e:
                    logger.error(f"Failed to generate dataset for {combination_key}: {e}")
        
        # Compute summary statistics
        comprehensive_dataset['summary'] = self._compute_dataset_summary(comprehensive_dataset['datasets'])
        
        return comprehensive_dataset
    
    def _generate_combination_dataset(self, 
                                    domain: str, 
                                    template: str, 
                                    noise: str, 
                                    n_samples: int) -> List[Dict[str, Any]]:
        """Generate dataset for a specific domain/template/noise combination."""
        dataset = []
        
        # Set deterministic seed for this combination
        combination_seed = hash(f"{domain}_{template}_{noise}_{self.config.random_seed}") % (2**32)
        np.random.seed(combination_seed)
        
        for i in range(n_samples):
            try:
                case_seed = combination_seed + i
                test_case = self._generate_enhanced_test_case(domain, template, noise, case_seed)
                
                if test_case:
                    dataset.append(test_case)
                    
            except Exception as e:
                logger.warning(f"Failed to generate test case {i} for {domain}/{template}/{noise}: {e}")
                continue
        
        return dataset
    
    def _generate_enhanced_test_case(self, 
                                   domain: str, 
                                   template: str, 
                                   noise: str, 
                                   case_seed: int) -> Optional[Dict[str, Any]]:
        """Generate a single enhanced test case with optimal solution ground truth."""
        np.random.seed(case_seed)
        
        # Generate initial problem state
        problem_state = self._generate_problem_state(domain, template, case_seed)
        
        # Generate action slate with domain-specific actions
        action_slate = self._generate_domain_specific_actions(domain, problem_state, case_seed)
        
        # Compute optimal solution for ground truth
        optimal_solution = self._compute_optimal_solution(domain, problem_state)
        
        # Generate ground truth outcomes with noise
        ground_truth_outcomes = []
        for action_idx, action in enumerate(action_slate):
            outcome = self._compute_ground_truth_outcome(
                problem_state, action, optimal_solution, domain, noise, case_seed + action_idx
            )
            ground_truth_outcomes.append(outcome)
        
        # Select optimal action based on true VOI
        optimal_action_idx = self._select_optimal_action_voi(ground_truth_outcomes)
        ground_truth = ground_truth_outcomes[optimal_action_idx]
        
        # Generate belief state with epistemic uncertainty
        belief_state = self._generate_belief_state_with_uncertainty(
            problem_state, template, noise, case_seed
        )
        
        return {
            'case_id': f"{domain}_{template}_{noise}_{case_seed}",
            'domain': domain,
            'template': template,
            'noise_regime': noise,
            'problem_state': problem_state,
            'belief_state': belief_state,
            'action_slate': action_slate,
            'ground_truth': ground_truth,
            'all_outcomes': ground_truth_outcomes,
            'optimal_action_idx': optimal_action_idx,
            'optimal_solution': optimal_solution,
            'generation_metadata': {
                'case_seed': case_seed,
                'generation_time': time.time(),
                'generator_version': '1.0'
            }
        }
    
    def _generate_problem_state(self, domain: str, template: str, case_seed: int) -> Dict[str, Any]:
        """Generate domain-specific problem state."""
        np.random.seed(case_seed)
        
        if domain == "hanoi":
            disk_range = self.hanoi_config['disk_range']
            n_disks = np.random.choice(range(disk_range[0], disk_range[1] + 1))
            
            # Generate partially solved state
            max_moves = int(n_disks * self.hanoi_config['max_moves_ratio'])
            moves_made = np.random.randint(0, max_moves)
            
            # Start with standard initial state and apply random valid moves
            towers = [[i for i in range(n_disks, 0, -1)], [], []]
            
            # Apply random moves to create intermediate state
            for _ in range(moves_made):
                self._apply_random_hanoi_move(towers)
            
            return {
                'towers': towers,
                'num_disks': n_disks,
                'moves_made': moves_made,
                'target_towers': [[], [], [i for i in range(n_disks, 0, -1)]],  # Standard goal
                'template': template
            }
        
        elif domain == "blocks":
            block_range = self.blocks_config['block_range']
            n_blocks = np.random.choice(range(block_range[0], block_range[1] + 1))
            
            blocks = [f'block_{i}' for i in range(n_blocks)]
            
            # Generate random initial configuration
            max_stacks = min(n_blocks, 4)
            n_stacks = np.random.randint(2, max_stacks + 1)
            
            stacks = [[] for _ in range(n_stacks)]
            for block in blocks:
                stack_idx = np.random.randint(0, n_stacks)
                if len(stacks[stack_idx]) < self.blocks_config['max_stack_height']:
                    stacks[stack_idx].append(block)
                else:
                    # Find a stack with space
                    for i, stack in enumerate(stacks):
                        if len(stack) < self.blocks_config['max_stack_height']:
                            stacks[i].append(block)
                            break
            
            # Generate goal configuration
            goal_stacks = [blocks]  # Simple goal: all blocks in one stack
            
            return {
                'blocks': blocks,
                'stacks': stacks,
                'goal_stacks': goal_stacks,
                'n_blocks': n_blocks,
                'template': template
            }
        
        elif domain == "arithmetic":
            target_range = self.arithmetic_config['target_range']
            target = np.random.randint(target_range[0], target_range[1] + 1)
            current = np.random.randint(1, target // 4)  # Start far from target
            
            return {
                'target': target,
                'current': current,
                'operations_allowed': ['add', 'multiply', 'subtract', 'divide'],
                'max_operations': self.arithmetic_config['operation_depth'],
                'template': template
            }
        
        else:
            # Generic problem state
            return {
                'state_vector': np.random.random(10).tolist(),
                'goal_vector': np.random.random(10).tolist(),
                'template': template
            }
    
    def _generate_domain_specific_actions(self, 
                                        domain: str, 
                                        problem_state: Dict[str, Any], 
                                        case_seed: int) -> List[Dict[str, Any]]:
        """Generate domain-specific valid actions."""
        np.random.seed(case_seed + 1000)
        
        if domain == "hanoi":
            actions = []
            towers = problem_state['towers']
            n_towers = len(towers)
            
            # Generate all valid Hanoi moves
            for from_tower in range(n_towers):
                for to_tower in range(n_towers):
                    if from_tower != to_tower and len(towers[from_tower]) > 0:
                        # Check if move is valid (smaller disk on larger)
                        top_disk = towers[from_tower][-1]
                        if len(towers[to_tower]) == 0 or towers[to_tower][-1] > top_disk:
                            actions.append({
                                'type': 'move',
                                'from_tower': from_tower,
                                'to_tower': to_tower,
                                'disk': top_disk,
                                'domain': domain
                            })
            
            # Add probe actions
            actions.extend([
                {'type': 'probe_lookahead', 'depth': 2, 'domain': domain},
                {'type': 'probe_heuristic', 'method': 'distance', 'domain': domain}
            ])
            
            return actions
        
        elif domain == "blocks":
            actions = []
            blocks = problem_state['blocks']
            stacks = problem_state['stacks']
            
            # Generate block movement actions
            for block in blocks:
                # Find current position
                current_stack = None
                for i, stack in enumerate(stacks):
                    if block in stack:
                        current_stack = i
                        break
                
                if current_stack is not None:
                    # Can move to other stacks if it's on top
                    if stacks[current_stack][-1] == block:
                        for target_stack in range(len(stacks)):
                            if target_stack != current_stack:
                                actions.append({
                                    'type': 'move_block',
                                    'block': block,
                                    'from_stack': current_stack,
                                    'to_stack': target_stack,
                                    'domain': domain
                                })
                        
                        # Can move to table (new stack)
                        actions.append({
                            'type': 'move_to_table',
                            'block': block,
                            'from_stack': current_stack,
                            'domain': domain
                        })
            
            # Add probe actions
            actions.extend([
                {'type': 'probe_planning', 'algorithm': 'astar', 'domain': domain},
                {'type': 'probe_heuristic', 'method': 'blocks_distance', 'domain': domain}
            ])
            
            return actions[:12]  # Limit complexity
        
        elif domain == "arithmetic":
            current = problem_state['current']
            target = problem_state['target']
            
            actions = []
            
            # Basic arithmetic operations
            for op in ['add', 'subtract', 'multiply', 'divide']:
                if op == 'add':
                    values = [1, 2, 5, 10, (target - current) // 4]
                elif op == 'subtract':
                    values = [1, 2, 5, current // 4]
                elif op == 'multiply':
                    values = [2, 3, 5] if current * 5 < target * 2 else [2]
                elif op == 'divide':
                    values = [2, 3, 5] if current > 10 else []
                
                for value in values:
                    if value > 0:
                        actions.append({
                            'type': op,
                            'value': int(value),
                            'domain': domain
                        })
            
            # Add probe actions
            actions.extend([
                {'type': 'probe_optimal_path', 'method': 'dijkstra', 'domain': domain},
                {'type': 'probe_heuristic', 'method': 'arithmetic_distance', 'domain': domain}
            ])
            
            return actions[:10]  # Limit complexity
        
        else:
            # Generic actions
            return [
                {'type': 'generic_action', 'action_id': i, 'domain': domain}
                for i in range(8)
            ]
    
    def _compute_optimal_solution(self, domain: str, problem_state: Dict[str, Any]) -> Dict[str, Any]:
        """Compute optimal solution using domain-specific solvers."""
        try:
            if domain == "hanoi":
                towers = problem_state['towers']
                n_disks = problem_state['num_disks']
                target = problem_state['target_towers']
                
                # Use Hanoi optimal solver
                solution = solve_hanoi_optimal(towers, target, n_disks)
                return {
                    'optimal_moves': solution.get('moves', []),
                    'optimal_cost': solution.get('cost', float('inf')),
                    'is_solvable': solution.get('solvable', False)
                }
            
            elif domain == "blocks":
                initial_stacks = problem_state['stacks']
                goal_stacks = problem_state['goal_stacks']
                
                # Use A* blocks solver
                solution = solve_blocks_astar(initial_stacks, goal_stacks)
                return {
                    'optimal_moves': solution.get('moves', []),
                    'optimal_cost': solution.get('cost', float('inf')),
                    'is_solvable': solution.get('solvable', False)
                }
            
            elif domain == "arithmetic":
                current = problem_state['current']
                target = problem_state['target']
                max_ops = problem_state['max_operations']
                
                # Use arithmetic solver
                solution = solve_arithmetic(current, target, max_ops)
                return {
                    'optimal_sequence': solution.get('sequence', []),
                    'optimal_cost': solution.get('cost', float('inf')),
                    'is_solvable': solution.get('solvable', False)
                }
            
            else:
                return {
                    'optimal_cost': np.random.uniform(5, 15),
                    'is_solvable': True
                }
        
        except Exception as e:
            logger.warning(f"Optimal solution computation failed for {domain}: {e}")
            return {
                'optimal_cost': float('inf'),
                'is_solvable': False
            }
    
    def _compute_ground_truth_outcome(self, 
                                    problem_state: Dict[str, Any],
                                    action: Dict[str, Any],
                                    optimal_solution: Dict[str, Any],
                                    domain: str,
                                    noise: str,
                                    outcome_seed: int) -> Dict[str, Any]:
        """Compute ground truth outcome for action with controlled noise."""
        np.random.seed(outcome_seed)
        
        # Base outcome computation
        base_delta_risk = self._compute_base_delta_risk(problem_state, action, optimal_solution, domain)
        base_cost = self._compute_base_cost(action, domain)
        
        # Apply noise based on regime
        noise_params = {
            'none': {'risk_std': 0.0, 'cost_std': 0.0, 'bias': 0.0},
            'mild': {'risk_std': 0.02, 'cost_std': 0.1, 'bias': 0.01},
            'heavy': {'risk_std': 0.05, 'cost_std': 0.25, 'bias': 0.03}
        }
        
        params = noise_params.get(noise, noise_params['none'])
        
        # Add noise
        risk_noise = np.random.normal(0, params['risk_std'])
        cost_noise = np.random.normal(0, params['cost_std'])
        bias = params['bias'] * (1 if np.random.random() < 0.5 else -1)
        
        final_delta_risk = base_delta_risk + risk_noise + bias
        final_cost = max(base_cost + cost_noise, 0.1)  # Ensure positive cost
        
        # Determine probe characteristics
        is_probe = action.get('type', '').startswith('probe')
        probe_type = action.get('type', '').replace('probe_', '') if is_probe else None
        
        # Compute VOI (Value of Information)
        if is_probe:
            # Probes have information value but cost time
            voi_true = max(final_delta_risk * 0.8 - final_cost * 0.2, -0.1)
        else:
            # Regular actions: VOI is improvement minus cost penalty
            voi_true = final_delta_risk - final_cost * 0.1
        
        return {
            'delta_risk': float(final_delta_risk),
            'cost': float(final_cost),
            'voi_true': float(voi_true),
            'is_probe': is_probe,
            'probe_type': probe_type,
            'base_delta_risk': float(base_delta_risk),
            'base_cost': float(base_cost),
            'noise_applied': params['risk_std'] > 0,
            'environment_context': {
                'noise_regime': noise,
                'domain': domain,
                'optimal_cost': optimal_solution.get('optimal_cost', float('inf')),
                'is_optimal_action': self._is_near_optimal_action(action, optimal_solution),
                'outcome_seed': outcome_seed
            }
        }
    
    def _compute_base_delta_risk(self, 
                               problem_state: Dict[str, Any],
                               action: Dict[str, Any],
                               optimal_solution: Dict[str, Any],
                               domain: str) -> float:
        """Compute base risk reduction for action."""
        # Higher delta risk for actions that move toward optimal solution
        if self._is_near_optimal_action(action, optimal_solution):
            return np.random.uniform(0.05, 0.15)  # Good improvement
        elif action.get('type', '').startswith('probe'):
            return np.random.uniform(-0.02, 0.08)  # Probes may or may not help directly
        else:
            return np.random.uniform(-0.05, 0.05)  # Neutral or slightly negative
    
    def _compute_base_cost(self, action: Dict[str, Any], domain: str) -> float:
        """Compute base cost for action."""
        if action.get('type', '').startswith('probe'):
            # Probes are more expensive
            return np.random.uniform(1.0, 3.0)
        else:
            # Regular actions
            return np.random.uniform(0.5, 1.5)
    
    def _is_near_optimal_action(self, action: Dict[str, Any], optimal_solution: Dict[str, Any]) -> bool:
        """Check if action is near the optimal solution path."""
        # Simplified check - in practice this would compare action to optimal moves
        if not optimal_solution.get('is_solvable', False):
            return False
        
        # Random assignment for demonstration - real implementation would check against optimal path
        return np.random.random() < 0.3  # 30% chance of being near optimal
    
    def _select_optimal_action_voi(self, outcomes: List[Dict[str, Any]]) -> int:
        """Select action with highest true VOI."""
        voi_values = [outcome['voi_true'] for outcome in outcomes]
        return int(np.argmax(voi_values))
    
    def _generate_belief_state_with_uncertainty(self, 
                                              problem_state: Dict[str, Any],
                                              template: str,
                                              noise: str,
                                              case_seed: int) -> Dict[str, Any]:
        """Generate belief state with epistemic uncertainty."""
        np.random.seed(case_seed + 5000)
        
        belief_state = problem_state.copy()
        
        # Add uncertainty based on template and noise
        uncertainty_levels = {
            'none': 0.0,
            'mild': 0.1, 
            'heavy': 0.25
        }
        
        uncertainty = uncertainty_levels.get(noise, 0.0)
        
        # Add template-specific uncertainty
        if template == 'symbolic':
            uncertainty *= 1.2  # Symbolic representations have more uncertainty
        elif template == 'combo':
            uncertainty *= 0.8  # Combo might be clearer
        
        # Add epistemic uncertainty to belief state
        belief_state['epistemic_uncertainty'] = {
            'uncertainty_level': uncertainty,
            'confidence_intervals': {
                'state_confidence': max(0.1, 1.0 - uncertainty),
                'goal_confidence': max(0.1, 1.0 - uncertainty * 0.8)
            },
            'known_unknowns': np.random.choice([True, False], p=[uncertainty, 1-uncertainty]),
            'template': template
        }
        
        return belief_state
    
    def _apply_random_hanoi_move(self, towers: List[List[int]]) -> bool:
        """Apply a random valid Hanoi move to towers. Returns True if move was made."""
        valid_moves = []
        
        for from_idx in range(len(towers)):
            for to_idx in range(len(towers)):
                if (from_idx != to_idx and 
                    len(towers[from_idx]) > 0 and
                    (len(towers[to_idx]) == 0 or towers[from_idx][-1] < towers[to_idx][-1])):
                    valid_moves.append((from_idx, to_idx))
        
        if valid_moves:
            from_idx, to_idx = valid_moves[np.random.randint(len(valid_moves))]
            disk = towers[from_idx].pop()
            towers[to_idx].append(disk)
            return True
        
        return False
    
    def _compute_dataset_summary(self, datasets: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute summary statistics for the generated datasets."""
        total_samples = sum(len(dataset) for dataset in datasets.values())
        
        # Aggregate statistics
        all_voi_values = []
        all_delta_risks = []
        all_costs = []
        probe_counts = 0
        solvable_counts = 0
        
        for dataset in datasets.values():
            for case in dataset:
                ground_truth = case['ground_truth']
                all_voi_values.append(ground_truth['voi_true'])
                all_delta_risks.append(ground_truth['delta_risk'])
                all_costs.append(ground_truth['cost'])
                
                if ground_truth['is_probe']:
                    probe_counts += 1
                
                if case['optimal_solution']['is_solvable']:
                    solvable_counts += 1
        
        return {
            'total_samples': total_samples,
            'total_combinations': len(datasets),
            'probe_action_rate': probe_counts / total_samples if total_samples > 0 else 0,
            'solvable_case_rate': solvable_counts / total_samples if total_samples > 0 else 0,
            'voi_statistics': {
                'mean': float(np.mean(all_voi_values)) if all_voi_values else 0,
                'std': float(np.std(all_voi_values)) if all_voi_values else 0,
                'min': float(np.min(all_voi_values)) if all_voi_values else 0,
                'max': float(np.max(all_voi_values)) if all_voi_values else 0
            },
            'delta_risk_statistics': {
                'mean': float(np.mean(all_delta_risks)) if all_delta_risks else 0,
                'std': float(np.std(all_delta_risks)) if all_delta_risks else 0
            },
            'cost_statistics': {
                'mean': float(np.mean(all_costs)) if all_costs else 0,
                'std': float(np.std(all_costs)) if all_costs else 0
            }
        }

def main():
    parser = argparse.ArgumentParser(description="Generate golden datasets for scheduler microbenchmarks")
    parser.add_argument('--config', required=True, help='Path to configuration YAML file')
    parser.add_argument('--output-path', help='Override output path from config')
    parser.add_argument('--parallel-workers', type=int, help='Number of parallel workers')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    config = GoldenDatasetConfig.from_yaml(args.config)
    if args.output_path:
        config.output_path = args.output_path
    if args.parallel_workers:
        config.parallel_workers = args.parallel_workers
    
    # Generate datasets
    generator = EnhancedGoldenDatasetGenerator(config)
    comprehensive_dataset = generator.generate_comprehensive_dataset()
    
    # Save results
    output_file = Path(config.output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(comprehensive_dataset, f, indent=2)
    
    # Print summary
    summary = comprehensive_dataset['summary']
    print("\n" + "="*60)
    print("GOLDEN DATASET GENERATION COMPLETE")
    print("="*60)
    print(f"Total samples: {summary['total_samples']}")
    print(f"Total combinations: {summary['total_combinations']}")
    print(f"Probe action rate: {summary['probe_action_rate']:.3f}")
    print(f"Solvable case rate: {summary['solvable_case_rate']:.3f}")
    print(f"Mean VOI: {summary['voi_statistics']['mean']:.4f} ± {summary['voi_statistics']['std']:.4f}")
    print(f"Output saved to: {config.output_path}")
    print("="*60)

if __name__ == "__main__":
    main()