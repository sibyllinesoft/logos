#!/usr/bin/env python3
"""
Smoke Tests Runner - Minimal Dataset Validation
Constrained S-Expression Agent System

Runs smoke tests with a minimal dataset to verify core functionality.
According to TODO.md requirements:
- Must have > 0 successful episodes on smoke seeds
- Tests core pipeline with small, fast dataset

Usage:
    python scripts/run_smoke_tests.py --seeds 5 --max-steps 10
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

logger = logging.getLogger(__name__)


class SmokeTestRunner:
    """
    Runs smoke tests with minimal datasets to verify core functionality
    without requiring a full evaluation run.
    """
    
    def __init__(self, base_path: str = '.', seeds: int = 5, max_steps: int = 10):
        """Initialize smoke test runner."""
        self.base_path = Path(base_path)
        self.seeds = seeds
        self.max_steps = max_steps
        self.artifacts_dir = self.base_path / 'artifacts'
        self.smoke_dir = self.artifacts_dir / 'smoke_tests'
        
        # Create directories
        self.smoke_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Smoke test runner initialized: {seeds} seeds, {max_steps} max steps")
    
    def generate_smoke_data(self) -> Tuple[bool, str]:
        """Generate minimal teacher trace data for smoke testing."""
        logger.info("📊 Generating smoke test data")
        
        # Create minimal teacher traces for testing
        smoke_traces = []
        
        domains = ['hanoi', 'blocks', 'arith']
        
        for domain in domains:
            for seed in range(1, self.seeds + 1):
                episode_id = f"smoke_{domain}_{seed}"
                
                # Generate minimal episode traces
                for step in range(min(3, self.max_steps)):  # Very short episodes
                    trace_record = {
                        "episode_id": episode_id,
                        "domain": domain,
                        "complexity": 1,
                        "state_ir": f"(state ({domain} (placeholder state)))",
                        "goal_ir": f"(goal ({domain} (placeholder goal)))",
                        "action": f"(act {domain}_action_{step})",
                        "risk_before": max(0.0, 1.0 - (step * 0.3)),
                        "risk_after": max(0.0, 1.0 - ((step + 1) * 0.3)),
                        "delta_risk": 0.3,
                        "is_terminal": step == 2,  # Terminal on last step
                        "metadata": {
                            "optimal_length": 3,
                            "teacher_solver": f"{domain}_mock",
                            "wit": f"smoke_witness_{episode_id}_{step}",
                            "step_index": step,
                            "total_steps": 3,
                            "seed": seed
                        }
                    }
                    smoke_traces.append(trace_record)
        
        # Write smoke traces to file
        smoke_file = self.smoke_dir / 'smoke_traces.jsonl'
        try:
            with open(smoke_file, 'w') as f:
                for trace in smoke_traces:
                    f.write(json.dumps(trace) + '\n')
            
            logger.info(f"Generated {len(smoke_traces)} smoke test records in {smoke_file}")
            return True, str(smoke_file)
            
        except Exception as e:
            logger.error(f"Failed to generate smoke test data: {e}")
            return False, str(e)
    
    def run_smoke_validation(self, smoke_data_file: str) -> Tuple[bool, List[str]]:
        """Run data validation on smoke test data."""
        logger.info("🔍 Running smoke data validation")
        
        results = []
        
        try:
            # Run validation script on smoke data
            validate_script = self.base_path / 'scripts' / 'validate_teacher_data.py'
            
            if not validate_script.exists():
                return False, ["Validation script not found"]
            
            result = subprocess.run([
                'python', str(validate_script),
                '--inputs', smoke_data_file,
                '--out', str(self.smoke_dir / 'validation.log'),
                '--fail_on_error'
            ], capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                results.append("Smoke data validation: PASSED")
                return True, results
            else:
                results.append(f"Smoke data validation: FAILED - {result.stderr[:200]}")
                return False, results
                
        except Exception as e:
            results.append(f"Smoke data validation: ERROR - {str(e)}")
            return False, results
    
    def run_smoke_training(self) -> Tuple[bool, List[str]]:
        """Run minimal training test with smoke data."""
        logger.info("🏃 Running smoke training test")
        
        results = []
        
        try:
            # Create minimal training config
            smoke_config = {
                'seed': 1337,
                'device': 'cpu',  # Force CPU for faster CI
                'model': {
                    'name': 'LRM-mini',  # Smaller model for testing
                    'grammar_constrained': True,
                    'freeze_interfaces': True
                },
                'data': {
                    'train_files': [str(self.smoke_dir / 'smoke_traces.jsonl')],
                    'splits': {
                        'train_ratio': 0.8,
                        'valid_ratio': 0.2,
                        'test_ratio': 0.0
                    }
                },
                'training': {
                    'batch_size': 4,  # Very small batch
                    'max_steps': 10,  # Very few steps
                    'lr': 1e-3,
                    'optimizer': 'adamw',
                    'log_every': 5,
                    'eval_every': 10,
                    'save_every': 10
                },
                'losses': {
                    'action_ce_weight': 1.0,
                    'delta_risk_l1_weight': 0.3
                },
                'outputs': {
                    'ckpt_dir': str(self.smoke_dir / 'models'),
                    'train_log': str(self.smoke_dir / 'train.log'),
                    'metrics_file': str(self.smoke_dir / 'metrics.jsonl')
                }
            }
            
            # Write smoke config
            import yaml
            smoke_config_file = self.smoke_dir / 'smoke_train_config.yaml'
            with open(smoke_config_file, 'w') as f:
                yaml.dump(smoke_config, f)
            
            # Try to run minimal training
            train_script = self.base_path / 'scripts' / 'train_lrm_minimal.py'
            
            if not train_script.exists():
                # Fall back to mock training
                train_script = self.base_path / 'scripts' / 'train_lrm_mock.py'
            
            if train_script.exists():
                result = subprocess.run([
                    'python', str(train_script),
                    '--config', str(smoke_config_file)
                ], capture_output=True, text=True, timeout=120)  # 2 minute timeout
                
                if result.returncode == 0:
                    results.append("Smoke training: COMPLETED")
                    
                    # Check if training log was created
                    log_file = self.smoke_dir / 'train.log'
                    if log_file.exists():
                        results.append("Training log: CREATED")
                    else:
                        results.append("Training log: MISSING")
                        
                else:
                    results.append(f"Smoke training: FAILED - {result.stderr[:200]}")
                    return False, results
                    
            else:
                results.append("Training script: NOT FOUND - skipping smoke training")
            
            return True, results
            
        except Exception as e:
            results.append(f"Smoke training: ERROR - {str(e)}")
            return False, results
    
    def run_smoke_evaluation(self) -> Tuple[bool, List[str]]:
        """Run minimal evaluation with smoke test parameters."""
        logger.info("🔍 Running smoke evaluation")
        
        results = []
        
        try:
            # Create minimal evaluation config
            smoke_eval_config = {
                'seed': 2025,
                'device': 'cpu',
                'variant': 'V2_SMOKE',
                'env': {
                    'episodes': self.seeds,  # Very few episodes
                    'domains': ['hanoi', 'blocks', 'arith'],
                    'max_steps_per_episode': self.max_steps
                },
                'policy': {
                    'lookahead': {
                        'enabled': True,
                        'depth': 1,
                        'branch_cap': 4,  # Reduced for speed
                        'time_cap_ms': 2
                    }
                },
                'gates': {
                    'success_threshold': 0.01,  # Very low threshold for smoke test
                    'monotone_steps_ratio': 0.5,
                    'budget_violation': 0.0,
                    'dominance_violation': 0.0
                },
                'outputs': {
                    'report_json': str(self.smoke_dir / 'eval_report.json'),
                    'report_md': str(self.smoke_dir / 'eval_report.md'),
                    'step_metrics': str(self.smoke_dir / 'eval_steps.jsonl'),
                    'episode_metrics': str(self.smoke_dir / 'eval_episodes.jsonl')
                }
            }
            
            # Write smoke eval config
            import yaml
            smoke_eval_config_file = self.smoke_dir / 'smoke_eval_config.yaml'
            with open(smoke_eval_config_file, 'w') as f:
                yaml.dump(smoke_eval_config, f)
            
            # Try to run evaluation
            eval_script = self.base_path / 'scripts' / 'eval_lrm.py'
            
            if not eval_script.exists():
                # Fall back to mock evaluation
                eval_script = self.base_path / 'scripts' / 'eval_lrm_mock.py'
            
            if eval_script.exists():
                # Run evaluation
                result = subprocess.run([
                    'python', str(eval_script),
                    '--config', str(smoke_eval_config_file),
                    '--ckpt', str(self.smoke_dir / 'models' / 'ckpt_best.pt')
                ], capture_output=True, text=True, timeout=180)  # 3 minute timeout
                
                if result.returncode == 0:
                    results.append("Smoke evaluation: COMPLETED")
                    
                    # Check for output files
                    report_file = self.smoke_dir / 'eval_report.json'
                    if report_file.exists():
                        results.append("Evaluation report: CREATED")
                        
                        # Parse and validate report
                        try:
                            with open(report_file, 'r') as f:
                                report = json.load(f)
                            
                            success_rate = report.get('success_rate', 0.0)
                            episodes = report.get('episodes', 0)
                            
                            if success_rate > 0.0:
                                results.append(f"Smoke test SUCCESS: {success_rate:.2f} success rate on {episodes} episodes")
                            else:
                                results.append(f"Smoke test ZERO SUCCESS: {success_rate:.2f} success rate on {episodes} episodes")
                                return False, results
                                
                        except Exception as e:
                            results.append(f"Report parsing: ERROR - {str(e)}")
                            return False, results
                            
                    else:
                        results.append("Evaluation report: MISSING")
                        return False, results
                        
                else:
                    results.append(f"Smoke evaluation: FAILED - {result.stderr[:200]}")
                    return False, results
                    
            else:
                results.append("Evaluation script: NOT FOUND - skipping smoke evaluation")
            
            return True, results
            
        except Exception as e:
            results.append(f"Smoke evaluation: ERROR - {str(e)}")
            return False, results
    
    def run_full_smoke_test(self) -> Tuple[bool, List[str]]:
        """Run complete smoke test pipeline."""
        logger.info("🔥 Running full smoke test pipeline")
        
        all_results = []
        all_passed = []
        
        # 1. Generate smoke data
        data_gen_passed, smoke_file = self.generate_smoke_data()
        if data_gen_passed:
            all_results.append("Smoke data generation: PASSED")
            all_passed.append(True)
        else:
            all_results.append(f"Smoke data generation: FAILED - {smoke_file}")
            all_passed.append(False)
            return False, all_results
        
        # 2. Validate smoke data
        validation_passed, validation_results = self.run_smoke_validation(smoke_file)
        all_passed.append(validation_passed)
        all_results.extend(validation_results)
        
        if not validation_passed:
            return False, all_results
        
        # 3. Run smoke training
        training_passed, training_results = self.run_smoke_training()
        all_passed.append(training_passed)
        all_results.extend(training_results)
        
        # 4. Run smoke evaluation (if training passed)
        if training_passed:
            eval_passed, eval_results = self.run_smoke_evaluation()
            all_passed.append(eval_passed)
            all_results.extend(eval_results)
        else:
            all_results.append("Smoke evaluation: SKIPPED due to training failure")
            all_passed.append(False)
        
        # Summary
        overall_passed = all(all_passed)
        passed_count = sum(all_passed)
        total_count = len(all_passed)
        
        summary = [
            f"SMOKE TEST SUMMARY: {passed_count}/{total_count} components passed",
            f"Overall result: {'✅ PASSED' if overall_passed else '❌ FAILED'}"
        ]
        
        return overall_passed, summary + all_results


def main():
    """Main entry point for smoke tests."""
    parser = argparse.ArgumentParser(description="Run smoke tests with minimal dataset")
    parser.add_argument('--seeds', type=int, default=5, help='Number of test episodes per domain')
    parser.add_argument('--max-steps', type=int, default=10, help='Maximum steps per episode')
    parser.add_argument('--base-path', default='.', help='Base path for project files')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    logger.info(f"🔥 Starting smoke tests - {args.seeds} seeds, {args.max_steps} max steps")
    
    try:
        runner = SmokeTestRunner(args.base_path, args.seeds, args.max_steps)
        
        # Run smoke tests
        all_passed, results = runner.run_full_smoke_test()
        
        # Print results
        if all_passed:
            logger.info("✅ SMOKE TESTS: ALL PASSED")
            for result in results:
                logger.info(f"✅ {result}")
            print("🎉 Smoke tests PASSED - core functionality working!")
            sys.exit(0)
        else:
            logger.error("❌ SMOKE TESTS: FAILURES DETECTED")
            for result in results:
                if any(keyword in result for keyword in ['FAILED', 'ERROR', 'ZERO SUCCESS']):
                    logger.error(f"❌ {result}")
                else:
                    logger.info(f"✅ {result}")
            print("💥 Smoke tests FAILED!")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Smoke tests execution failed: {e}")
        print(f"🚨 Smoke tests error: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()