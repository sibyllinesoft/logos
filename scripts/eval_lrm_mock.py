#!/usr/bin/env python3
"""
Mock LRM Evaluation Script

Mock version for testing evaluation pipeline structure without requiring PyTorch.

Usage:
    python scripts/eval_lrm_mock.py --config configs/lrm_eval.yaml \
      --ckpt artifacts/models/lrm_v2/ckpt_best.pt
"""

import argparse
import json
import logging
import time
import random
from pathlib import Path
from typing import Dict, Any, List

import yaml
import numpy as np

logger = logging.getLogger(__name__)


class MockLRMEvaluator:
    """Mock LRM evaluator for testing pipeline."""
    
    def __init__(self, config: Dict[str, Any], model_checkpoint: str):
        self.config = config
        self.step_metrics = []
        self.episode_metrics = []
        
        # Load mock checkpoint
        logger.info(f"Loading mock model from {model_checkpoint}")
        with open(model_checkpoint, 'r') as f:
            self.checkpoint = json.load(f)
        
        logger.info("Mock LRM evaluator initialized")
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run mock evaluation according to config."""
        logger.info("Starting mock LRM evaluation")
        
        env_config = self.config['env']
        total_episodes = env_config['episodes']
        domains = env_config['domains']
        max_steps = env_config['max_steps_per_episode']
        
        # Set seed for reproducibility
        seed = self.config.get('seed', 2025)
        np.random.seed(seed)
        random.seed(seed)
        
        episode_count = 0
        
        for domain in domains:
            domain_episodes = total_episodes // len(domains)
            
            for ep in range(domain_episodes):
                if episode_count >= total_episodes:
                    break
                
                episode_seed = seed + episode_count
                episode_id = f"{domain}_{episode_count}"
                
                logger.info(f"Running mock episode {episode_count + 1}/{total_episodes}: {episode_id}")
                
                # Run single episode
                episode_result = self._run_mock_episode(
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
    
    def _run_mock_episode(self, domain: str, episode_id: str, seed: int, max_steps: int) -> Dict[str, Any]:
        """Run a single mock evaluation episode."""
        
        np.random.seed(seed)
        random.seed(seed)
        
        # Domain-specific success probabilities
        domain_success_rates = {
            'hanoi': 0.85,
            'blocks': 0.78, 
            'arith': 0.88
        }
        
        base_success_rate = domain_success_rates.get(domain, 0.80)
        
        # Simulate episode progression
        steps_taken = random.randint(5, min(max_steps, 30))
        success = random.random() < base_success_rate
        
        monotone_steps = 0
        total_search_time = 0
        
        for step in range(steps_taken):
            # Simulate step metrics
            risk_before = max(0.0, 1.0 - (step / steps_taken) + random.uniform(-0.1, 0.1))
            risk_after = max(0.0, risk_before - random.uniform(0.05, 0.2))
            delta_risk = max(0.0, risk_before - risk_after)
            
            # Mock action
            action_templates = {
                'hanoi': f"(act hanoi_move from_tower {random.randint(0,2)} to_tower {random.randint(0,2)})",
                'blocks': f"(act blocks_move block A from_stack {random.randint(0,3)} to_stack {random.randint(0,3)})",
                'arith': f"(act arith_op x = x + {random.uniform(-2, 2):.2f})"
            }
            
            action_pred = action_templates.get(domain, "(act unknown)")
            
            step_metric = {
                'episode_id': episode_id,
                'domain': domain,
                'step': step,
                'state_ir': f"(state ({domain} mock_state step_{step}))",
                'action_pred': action_pred,
                'action_teacher': None,  # Not available during eval
                'action_match': None,
                'risk_before': risk_before,
                'risk_after': risk_after,
                'delta_risk': delta_risk,
                'monotone': delta_risk > 0.01,  # Small threshold for noise
                'cost': {
                    'dt_ms': random.uniform(1, 10),
                    'dollars': 0.0
                },
                'dominance_pass': True,  
                'budget_pass': True     
            }
            
            self.step_metrics.append(step_metric)
            
            if delta_risk > 0.01:
                monotone_steps += 1
            
            total_search_time += step_metric['cost']['dt_ms']
        
        # Determine terminal reason
        if success:
            terminal_reason = 'is_done'
        elif steps_taken >= max_steps:
            terminal_reason = 'timeout'
        else:
            terminal_reason = 'no_progress'
        
        # Calculate episode metrics
        monotone_ratio = monotone_steps / max(steps_taken, 1)
        avg_dt_ms = total_search_time / max(steps_taken, 1)
        
        episode_result = {
            'episode_id': episode_id,
            'domain': domain,
            'success': success,
            'terminal_reason': terminal_reason,
            'steps_taken': steps_taken,
            'optimal_length_hint': None,  
            'monotone_steps_ratio': monotone_ratio,
            'teacher_match_ratio': None,  # Not available during eval
            'budget_violations': 0,
            'dominance_violations': 0,
            'avg_dt_ms': avg_dt_ms
        }
        
        return episode_result
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary report from episode metrics."""
        
        if not self.episode_metrics:
            return {'error': 'No episodes completed'}
        
        total_episodes = len(self.episode_metrics)
        successful_episodes = sum(1 for ep in self.episode_metrics if ep['success'])
        success_rate = successful_episodes / total_episodes
        
        avg_steps = float(np.mean([ep['steps_taken'] for ep in self.episode_metrics]))
        avg_monotone_ratio = float(np.mean([ep['monotone_steps_ratio'] for ep in self.episode_metrics]))
        
        # Budget and dominance violations (all zero in mock)
        budget_violation_rate = 0.0
        dominance_violation_rate = 0.0
        
        # By domain breakdown
        domain_stats = {}
        for domain in ['hanoi', 'blocks', 'arith']:
            domain_eps = [ep for ep in self.episode_metrics if ep['domain'] == domain]
            if domain_eps:
                domain_success = sum(1 for ep in domain_eps if ep['success'])
                domain_stats[domain] = {
                    'success_rate': domain_success / len(domain_eps),
                    'avg_steps': float(np.mean([ep['steps_taken'] for ep in domain_eps]))
                }
        
        # Check gates (ensure boolean conversion for JSON serialization)
        gates = self.config.get('gates', {})
        gate_results = {
            'success_threshold': bool(success_rate >= gates.get('success_threshold', 0.74)),
            'monotone_steps_ratio': bool(avg_monotone_ratio >= gates.get('monotone_steps_ratio', 0.95)),
            'teacher_match_min': True,  # Not applicable during eval
            'budget_violation': bool(budget_violation_rate <= gates.get('budget_violation', 0.0)),
            'dominance_violation': bool(dominance_violation_rate <= gates.get('dominance_violation', 0.0))
        }
        
        all_gates_pass = bool(all(gate_results.values()))
        
        summary = {
            'variant': self.config.get('variant', 'V2'),
            'episodes': total_episodes,
            'success_rate': success_rate,
            'avg_steps': avg_steps,
            'avg_monotone_steps_ratio': avg_monotone_ratio,
            'avg_teacher_match_ratio': None,  # Not available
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
            f"# Mock LRM V2 Evaluation Report - {status}",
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
            f"The mock evaluation {'PASSED' if summary.get('pass') else 'FAILED'} all acceptance gates.",
        ])
        
        return "\n".join(md_lines)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Mock LRM evaluation')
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
    
    logger.info(f"Starting mock LRM evaluation with config: {args.config}")
    logger.info(f"Model checkpoint: {args.ckpt}")
    
    try:
        # Initialize evaluator
        evaluator = MockLRMEvaluator(config, args.ckpt)
        
        # Run evaluation
        summary = evaluator.run_evaluation()
        
        # Print final result
        status = "PASS" if summary.get('pass', False) else "FAIL"
        logger.info(f"Mock evaluation completed: {status}")
        logger.info(f"Success rate: {summary.get('success_rate', 0):.3f}")
        
        if summary.get('pass', False):
            logger.info("✅ All acceptance gates PASSED")
        else:
            logger.warning("❌ Some acceptance gates FAILED")
            
    except Exception as e:
        logger.error(f"Mock evaluation failed: {e}")
        raise


if __name__ == '__main__':
    main()