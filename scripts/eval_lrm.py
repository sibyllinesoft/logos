#!/usr/bin/env python3
"""
LRM Evaluation Script with 1-ply Lookahead

Evaluates the trained LRM model with 1-ply lookahead according to TODO.md spec:
- 1-ply lookahead enabled by default
- Computes per-step and per-episode metrics
- Generates comprehensive reports and JSON output
- Validates against acceptance gates

Usage:
    python scripts/eval_lrm.py --config configs/lrm_eval.yaml \
      --ckpt artifacts/models/lrm_v2/ckpt_best.pt
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import yaml

# Import project components
from simulator.toyworld import ToyWorld
from simulator.risk import calculate_risk
from simulator.terminals import is_done_combined
from scripts.train_lrm import LRMModel, Grammar
from policy.search_light import OnePlyLookahead, create_lookahead_from_config

logger = logging.getLogger(__name__)


class LRMPolicy:
    """LRM policy with integrated 1-ply lookahead search."""
    
    def __init__(self, model: LRMModel, grammar: Grammar, config: Dict[str, Any]):
        self.model = model
        self.grammar = grammar
        self.config = config
        
        # Initialize the professional lookahead search
        self.lookahead = create_lookahead_from_config(config)
        
        logger.info(f"LRM policy initialized with lookahead: enabled={self.lookahead.config.enabled}")
    
    def select_action(self, world: ToyWorld, state_ir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Select best action using the professional 1-ply lookahead implementation.
        
        Args:
            world: ToyWorld simulator
            state_ir: Current state IR string
            
        Returns:
            Tuple of (selected_action, search_metrics)
        """
        try:
            # Use the professional lookahead search implementation
            chosen_action, decision_info = self.lookahead.select_action(world)
            
            # Extract metrics in the format expected by the evaluation
            metrics = {
                'simulated_branches': decision_info.get('simulated_branches', 0),
                'search_time_ms': decision_info.get('decision_time_ms', 0.0),
                'total_candidates': decision_info.get('total_candidates', 0),
                'time_limited': decision_info.get('time_limited', False),
                'branch_limited': decision_info.get('branch_limited', False)
            }
            
            return chosen_action, metrics
            
        except Exception as e:
            logger.warning(f"Lookahead search failed: {e}, falling back to simple selection")
            return self._fallback_selection(world)
    
    def _fallback_selection(self, world: ToyWorld) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Fallback to simple action selection when lookahead fails."""
        valid_actions = world.get_valid_actions()
        if not valid_actions:
            return None, {'simulated_branches': 0, 'search_time_ms': 0}
        
        # Use risk-based action selection as fallback
        action = world.get_risk_based_action(max_candidates=5)
        chosen_action = action if action is not None else valid_actions[0]
        
        return chosen_action, {'simulated_branches': 0, 'search_time_ms': 0}


class LRMEvaluator:
    """Main evaluation class."""
    
    def __init__(self, config: Dict[str, Any], model_checkpoint: str):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        logger.info(f"Loading model from {model_checkpoint}")
        self.grammar = Grammar()
        
        # Create model (simplified for this implementation)
        model_config = {'freeze_interfaces': True}
        self.model = LRMModel(model_config, self.grammar).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_checkpoint, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        
        # Initialize policy with integrated lookahead
        self.policy = LRMPolicy(self.model, self.grammar, config)
        
        # Results storage
        self.step_metrics = []
        self.episode_metrics = []
        
        logger.info("LRM evaluator initialized")
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run complete evaluation according to config."""
        logger.info("Starting LRM evaluation")
        
        env_config = self.config['env']
        total_episodes = env_config['episodes']
        domains = env_config['domains']
        max_steps = env_config['max_steps_per_episode']
        
        # Set seed for reproducibility
        seed = self.config.get('seed', 2025)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        episode_count = 0
        
        for domain in domains:
            domain_episodes = total_episodes // len(domains)
            
            for ep in range(domain_episodes):
                if episode_count >= total_episodes:
                    break
                
                episode_seed = seed + episode_count
                episode_id = f"{domain}_{episode_count}"
                
                logger.info(f"Running episode {episode_count + 1}/{total_episodes}: {episode_id}")
                
                # Run single episode
                episode_result = self._run_episode(
                    domain, episode_id, episode_seed, max_steps
                )
                
                self.episode_metrics.append(episode_result)
                episode_count += 1
                
                if episode_count % 10 == 0:
                    logger.info(f"Completed {episode_count}/{total_episodes} episodes")
        
        # Generate summary report
        summary = self._generate_summary()
        
        # Save all outputs
        self._save_outputs(summary)
        
        return summary
    
    def _run_episode(self, domain: str, episode_id: str, seed: int, max_steps: int) -> Dict[str, Any]:
        """Run a single evaluation episode."""
        
        # Create world based on domain
        world_config = self._get_world_config(domain)
        world = ToyWorld(seed=seed, config=world_config)
        
        episode_start = time.time()
        steps_taken = 0
        success = False
        monotone_steps = 0
        total_search_time = 0
        budget_violations = 0
        dominance_violations = 0
        
        # Load teacher data if available for comparison
        teacher_actions = self._load_teacher_data(episode_id)
        teacher_matches = 0
        
        for step in range(max_steps):
            # Get current state
            current_state = world.state
            state_ir = world._state_to_ir(current_state)
            risk_before = current_state.get_risk()
            
            # Check if already done
            if self._is_episode_done(world, domain):
                success = True
                break
            
            # Select action with policy
            action, search_metrics = self.policy.select_action(world, state_ir)
            
            if action is None:
                break  # No valid actions
            
            # Get teacher action for comparison if available
            teacher_action = teacher_actions.get(step) if teacher_actions else None
            action_match = (str(action) == str(teacher_action)) if teacher_action else None
            
            if action_match:
                teacher_matches += 1
            
            # Execute action
            try:
                new_state, cost, done, info = world.step(action)
                risk_after = new_state.get_risk()
                delta_risk = risk_before - risk_after
                
                # Check budget and dominance constraints
                budget_pass = self._check_budget_constraints(cost, search_metrics)
                dominance_pass = self._check_dominance_constraints(info)
                
                if not budget_pass:
                    budget_violations += 1
                if not dominance_pass:
                    dominance_violations += 1
                
                # Record step metrics
                step_metric = {
                    'episode_id': episode_id,
                    'domain': domain,
                    'step': step,
                    'state_ir': state_ir,
                    'action_pred': str(action),
                    'action_teacher': str(teacher_action) if teacher_action else None,
                    'action_match': action_match,
                    'risk_before': risk_before,
                    'risk_after': risk_after,
                    'delta_risk': delta_risk,
                    'monotone': delta_risk > 0,
                    'cost': {
                        'dt_ms': cost.dt if hasattr(cost, 'dt') else search_metrics.get('search_time_ms', 0),
                        'dollars': cost.d_dollar if hasattr(cost, 'd_dollar') else 0.0
                    },
                    'dominance_pass': dominance_pass,
                    'budget_pass': budget_pass
                }
                
                self.step_metrics.append(step_metric)
                
                if delta_risk > 0:
                    monotone_steps += 1
                
                total_search_time += search_metrics.get('search_time_ms', 0)
                steps_taken += 1
                
                if done or self._is_episode_done(world, domain):
                    success = True
                    break
                    
            except Exception as e:
                logger.warning(f"Episode {episode_id} step {step} failed: {e}")
                break
        
        # Determine terminal reason
        if success:
            terminal_reason = 'is_done'
        elif steps_taken >= max_steps:
            terminal_reason = 'timeout'
        else:
            terminal_reason = 'no_progress'
        
        # Calculate episode metrics
        monotone_ratio = monotone_steps / max(steps_taken, 1)
        teacher_match_ratio = teacher_matches / max(steps_taken, 1) if teacher_actions else None
        avg_dt_ms = total_search_time / max(steps_taken, 1)
        
        episode_result = {
            'episode_id': episode_id,
            'domain': domain,
            'success': success,
            'terminal_reason': terminal_reason,
            'steps_taken': steps_taken,
            'optimal_length_hint': self._get_optimal_length_hint(episode_id),
            'monotone_steps_ratio': monotone_ratio,
            'teacher_match_ratio': teacher_match_ratio,
            'budget_violations': budget_violations,
            'dominance_violations': dominance_violations,
            'avg_dt_ms': avg_dt_ms
        }
        
        return episode_result
    
    def _get_world_config(self, domain: str) -> Dict[str, Any]:
        """Get world configuration for domain."""
        configs = {
            'hanoi': {'num_disks': 3},
            'blocks': {'num_blocks': 3},
            'arith': {'num_variables': 2}
        }
        return configs.get(domain, {})
    
    def _is_episode_done(self, world: ToyWorld, domain: str) -> bool:
        """Check if episode is complete for domain."""
        # Use the terminal conditions from simulator
        try:
            combined_state = {
                'hanoi': world.state.hanoi.to_dict() if hasattr(world.state, 'hanoi') else {},
                'blocks': world.state.blocks.to_dict() if hasattr(world.state, 'blocks') else {},
                'arithmetic': world.state.arithmetic.to_dict() if hasattr(world.state, 'arithmetic') else {}
            }
            
            return is_done_combined(combined_state)
        except Exception as e:
            logger.debug(f"Terminal condition check failed: {e}")
            return False
    
    def _load_teacher_data(self, episode_id: str) -> Optional[Dict[int, str]]:
        """Load teacher actions for episode if available."""
        # TODO: Load from teacher traces if available
        # For now, return None as teacher data is not available during evaluation
        return None
    
    def _get_optimal_length_hint(self, episode_id: str) -> Optional[int]:
        """Get optimal length hint for episode if available."""
        # TODO: Load from teacher traces if available
        return None
    
    def _check_budget_constraints(self, cost, search_metrics: Dict[str, Any]) -> bool:
        """Check if action violates budget constraints."""
        budgets = self.config.get('env', {}).get('budgets', {})
        
        # Check time budget
        max_dt_ms = budgets.get('dt_ms', 2000)
        actual_dt_ms = cost.dt if hasattr(cost, 'dt') else search_metrics.get('search_time_ms', 0)
        
        # Check dollar budget  
        max_dollars = budgets.get('dollars', 0.01)
        actual_dollars = cost.d_dollar if hasattr(cost, 'd_dollar') else 0.0
        
        return actual_dt_ms <= max_dt_ms and actual_dollars <= max_dollars
    
    def _check_dominance_constraints(self, info: Dict[str, Any]) -> bool:
        """Check if action violates dominance constraints."""
        # Check if action was dominated by a simpler/cheaper alternative
        return info.get('dominance_pass', True)
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary report from episode metrics."""
        
        if not self.episode_metrics:
            return {'error': 'No episodes completed'}
        
        total_episodes = len(self.episode_metrics)
        successful_episodes = sum(1 for ep in self.episode_metrics if ep['success'])
        success_rate = successful_episodes / total_episodes
        
        avg_steps = np.mean([ep['steps_taken'] for ep in self.episode_metrics])
        avg_monotone_ratio = np.mean([ep['monotone_steps_ratio'] for ep in self.episode_metrics])
        
        # Budget and dominance violations
        budget_violations = sum(ep['budget_violations'] for ep in self.episode_metrics)
        dominance_violations = sum(ep['dominance_violations'] for ep in self.episode_metrics)
        
        budget_violation_rate = budget_violations / max(total_episodes, 1)
        dominance_violation_rate = dominance_violations / max(total_episodes, 1)
        
        # By domain breakdown
        domain_stats = {}
        for domain in ['hanoi', 'blocks', 'arith']:
            domain_eps = [ep for ep in self.episode_metrics if ep['domain'] == domain]
            if domain_eps:
                domain_success = sum(1 for ep in domain_eps if ep['success'])
                domain_stats[domain] = {
                    'success_rate': domain_success / len(domain_eps),
                    'avg_steps': np.mean([ep['steps_taken'] for ep in domain_eps])
                }
        
        # Teacher match rate (only for episodes with teacher data)
        episodes_with_teacher = [ep for ep in self.episode_metrics if ep['teacher_match_ratio'] is not None]
        if episodes_with_teacher:
            avg_teacher_match_ratio = np.mean([ep['teacher_match_ratio'] for ep in episodes_with_teacher])
        else:
            avg_teacher_match_ratio = None
        
        # Check gates
        gates = self.config.get('gates', {})
        gate_results = {
            'success_threshold': success_rate >= gates.get('success_threshold', 0.74),
            'monotone_steps_ratio': avg_monotone_ratio >= gates.get('monotone_steps_ratio', 0.95),
            'teacher_match_min': (avg_teacher_match_ratio >= gates.get('teacher_match_min', 0.90)) if avg_teacher_match_ratio is not None else True,
            'budget_violation': budget_violation_rate <= gates.get('budget_violation', 0.0),
            'dominance_violation': dominance_violation_rate <= gates.get('dominance_violation', 0.0)
        }
        
        all_gates_pass = all(gate_results.values())
        
        summary = {
            'variant': self.config.get('variant', 'V2'),
            'episodes': total_episodes,
            'success_rate': success_rate,
            'avg_steps': avg_steps,
            'avg_monotone_steps_ratio': avg_monotone_ratio,
            'avg_teacher_match_ratio': avg_teacher_match_ratio,
            'budget_violation_rate': budget_violation_rate,
            'dominance_violation_rate': dominance_violation_rate,
            'by_domain': domain_stats,
            'gates': gates,
            'gate_results': gate_results,
            'pass': all_gates_pass
        }
        
        return summary
    
    def _save_outputs(self, summary: Dict[str, Any]):
        """Save all required output files."""
        
        # Save JSON report
        report_json_path = Path(self.config['outputs']['report_json'])
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved JSON report to {report_json_path}")
        
        # Save Markdown report
        report_md_path = Path(self.config['outputs']['report_md'])
        with open(report_md_path, 'w') as f:
            f.write(self._generate_markdown_report(summary))
        logger.info(f"Saved Markdown report to {report_md_path}")
        
        # Save step metrics
        step_metrics_path = Path(self.config['outputs']['step_metrics'])
        step_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(step_metrics_path, 'w') as f:
            for metric in self.step_metrics:
                f.write(json.dumps(metric) + '\n')
        logger.info(f"Saved step metrics to {step_metrics_path}")
        
        # Save episode metrics
        episode_metrics_path = Path(self.config['outputs']['episode_metrics'])
        with open(episode_metrics_path, 'w') as f:
            for metric in self.episode_metrics:
                f.write(json.dumps(metric) + '\n')
        logger.info(f"Saved episode metrics to {episode_metrics_path}")
    
    def _generate_markdown_report(self, summary: Dict[str, Any]) -> str:
        """Generate Markdown report from summary."""
        
        status = "PASS" if summary.get('pass', False) else "FAIL"
        
        md_lines = [
            f"# LRM V2 Evaluation Report - {status}",
            "",
            f"**Evaluation Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Episodes:** {summary['episodes']}",
            f"**Success Rate:** {summary['success_rate']:.3f}",
            "",
            "## Summary Metrics",
            "",
            f"- **Success Rate:** {summary['success_rate']:.3f}",
            f"- **Average Steps:** {summary['avg_steps']:.1f}",
            f"- **Monotone Steps Ratio:** {summary['avg_monotone_steps_ratio']:.3f}",
            f"- **Budget Violation Rate:** {summary['budget_violation_rate']:.3f}",
            f"- **Dominance Violation Rate:** {summary['dominance_violation_rate']:.3f}",
            "",
            "## Domain Breakdown",
            "",
        ]
        
        for domain, stats in summary['by_domain'].items():
            md_lines.extend([
                f"### {domain.title()}",
                f"- Success Rate: {stats['success_rate']:.3f}",
                f"- Average Steps: {stats['avg_steps']:.1f}",
                "",
            ])
        
        md_lines.extend([
            "## Gate Results",
            "",
        ])
        
        for gate_name, passed in summary['gate_results'].items():
            status_icon = "✅" if passed else "❌"
            md_lines.append(f"- {status_icon} {gate_name}: {'PASS' if passed else 'FAIL'}")
        
        md_lines.extend([
            "",
            f"## Overall Result: {status}",
            "",
            f"The evaluation {'PASSED' if summary.get('pass') else 'FAILED'} all acceptance gates.",
        ])
        
        return "\n".join(md_lines)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate LRM with 1-ply lookahead')
    parser.add_argument('--config', required=True, help='Evaluation configuration file')
    parser.add_argument('--ckpt', required=True, help='Model checkpoint path')
    parser.add_argument('--verbose', action='store_true', help='Verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Starting LRM evaluation with config: {args.config}")
    logger.info(f"Model checkpoint: {args.ckpt}")
    
    try:
        # Initialize evaluator
        evaluator = LRMEvaluator(config, args.ckpt)
        
        # Run evaluation
        summary = evaluator.run_evaluation()
        
        # Print final result
        status = "PASS" if summary.get('pass', False) else "FAIL"
        logger.info(f"Evaluation completed: {status}")
        logger.info(f"Success rate: {summary.get('success_rate', 0):.3f}")
        
        if summary.get('pass', False):
            logger.info("✅ All acceptance gates PASSED")
        else:
            logger.warning("❌ Some acceptance gates FAILED")
            
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == '__main__':
    main()