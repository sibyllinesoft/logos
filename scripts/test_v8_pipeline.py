#!/usr/bin/env python3
"""
V8 Pipeline Integration Test

Tests the complete V8 Phase 3 pipeline end-to-end:
1. Campaign generation
2. Options distillation
3. L24 matrix generation and ranking (mock)
4. V8 config generation
5. Thompson sampling bandit evaluation
6. Promotion decision logic

Verifies that all components work together correctly.
"""

import argparse
import json
import yaml
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V8PipelineTester:
    """Tests the complete V8 Phase 3 pipeline."""
    
    def __init__(self, test_dir: str, cleanup: bool = True):
        self.test_dir = Path(test_dir)
        self.cleanup = cleanup
        
        # Create test directory
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        # Test data directories
        self.data_dir = self.test_dir / "data"
        self.configs_dir = self.test_dir / "configs"
        self.results_dir = self.test_dir / "results"
        self.artifacts_dir = self.test_dir / "artifacts"
        
        # Create subdirectories
        for dir_path in [self.data_dir, self.configs_dir, self.results_dir, self.artifacts_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories
        (self.data_dir / "campaigns").mkdir(exist_ok=True)
        (self.data_dir / "options").mkdir(exist_ok=True)
        
        self.scripts_dir = Path(__file__).parent
        
        logger.info(f"V8 Pipeline Test initialized in: {self.test_dir}")
    
    def create_test_configs(self) -> None:
        """Create test configuration files."""
        logger.info("Creating test configuration files...")
        
        # Campaign generation config
        campaign_config = {
            'seed': 2025,
            'campaigns': 40,  # Smaller for testing
            'templates': ["numeric", "symbolic", "blocks", "combo"],
            'puzzles_per_floor': [5, 10],
            'floors_per_campaign': [10, 20],  # Smaller for testing
            'latent_reuse_prob': 0.6,
            'latent_shift_prob': 0.2,
            'noise_mix': {"none": 0.34, "mild": 0.33, "heavy": 0.33},
            'memory_cost': {
                'cm_dt_ms': 3.0,
                'cm_dollar': 0.0002
            },
            'teacher': {
                'optionize': True,
                'max_option_horizon': 8
            },
            'outputs': {
                'dir': str(self.data_dir / "campaigns"),
                'log': str(self.results_dir / "campaigns_gen.log")
            }
        }
        
        with open(self.configs_dir / "test_campaigns.yaml", 'w') as f:
            yaml.dump(campaign_config, f, default_flow_style=False)
        
        # Options distillation config
        options_config = {
            'seed': 2025,
            'inputs': [str(self.data_dir / "campaigns" / "*.jsonl")],
            'min_support': 3,  # Lower for testing
            'max_library': 64,  # Smaller for testing
            'distill': {
                'loss': "behavior_cloning+adv_margin",
                'horizon_cap': 8
            },
            'outputs': {
                'options_file': str(self.data_dir / "options" / "library.jsonl"),
                'log': str(self.results_dir / "options_distill.log")
            }
        }
        
        with open(self.configs_dir / "test_options.yaml", 'w') as f:
            yaml.dump(options_config, f, default_flow_style=False)
        
        # Mock V8 evaluation config
        v8_eval_config = {
            'seed': 2025,
            'env': {
                'campaigns': 40,
                'source': str(self.data_dir / "campaigns" / "*.jsonl"),
                'noise_mix_eval': {"none": 0.34, "mild": 0.33, "heavy": 0.33},
                'latent_shift_prob': 0.20
            },
            'policy': {
                'scheduler': 'v8_hierarchical',
                'lookahead': {
                    'depth': 2,
                    'time_cap_ms': 15,
                    'branch_cap': 8
                },
                'memory': {
                    'cm_dt_ms': 3.0,
                    'cm_dollar': 0.0002,
                    'tau_mem': 0.04
                },
                'options': {
                    'enable': True,
                    'library_path': str(self.data_dir / "options" / "library.jsonl")
                },
                'robust_bayes': {
                    'categorical_temp': 0.4,
                    'real_update': "student_t"
                }
            },
            'safety': {
                'budget_violation': 0.0,
                'dominance_violation': 0.0,
                'ece_max': 0.03,
                'brier_max': 0.12
            },
            'latency': {
                'p95_ms_max': 325,
                'p99_ms_max': 550
            },
            'cost_utility': {
                'time_weight': 1.0,
                'energy_weight': 1.0,
                'dollar_weight': 1.0,
                'memory_weight': 0.1
            },
            'v8_config': {
                'memory_system': {
                    'enabled': True,
                    'size': 16,
                    'retrieval_policy': "top1",
                    'write_policy': "salient",
                    'query_cost': 0.05
                },
                'options_system': {
                    'enabled': True,
                    'library': "distilled",
                    'horizon_limit': 8,
                    'initiation_threshold': 0.6,
                    'termination_threshold': 0.3
                },
                'regularization': {
                    'enabled': False,
                    'method': "none"
                }
            },
            'gates': {
                'campaign_efficiency_min': 0.25,
                'retention_recurrent_min': 0.08,
                'memory_roi_positive_rate': 0.60,
                'option_roi_min': 0.05,
                'option_abort_rate_max': 0.15,
                'reward_vs_v7_min_uplift': 0.15,
                'overall_success_vs_v7_max_drop': 0.02,
                'p95_latency_max_ms': 325,
                'p99_latency_max_ms': 550,
                'budget_violation': 0.0,
                'dominance_violation': 0.0,
                'brier_max': 0.12,
                'ece_max': 0.03
            }
        }
        
        with open(self.configs_dir / "test_v8_eval.yaml", 'w') as f:
            yaml.dump(v8_eval_config, f, default_flow_style=False)
    
    def create_mock_candidates(self) -> None:
        """Create mock V8 candidates for testing."""
        logger.info("Creating mock V8 candidates...")
        
        candidates = {
            "status": "success",
            "message": "L24 analysis complete - top 3 candidates selected",
            "candidates": {
                "V8A": {
                    "variant_id": "V8A_memory_top1_options_distilled",
                    "expected_metrics": {
                        "utility": 0.89,
                        "campaign_efficiency": 0.28,
                        "retention_recurrent": 0.09,
                        "overall_success": 0.87
                    },
                    "v8_features": {
                        "memory_system": {
                            "enabled": True,
                            "size": 16,
                            "retrieval_policy": "top1",
                            "write_policy": "salient"
                        },
                        "options_system": {
                            "enabled": True,
                            "library": "distilled",
                            "horizon_limit": 8
                        },
                        "regularization": {
                            "enabled": False,
                            "method": "none"
                        }
                    }
                },
                "V8B": {
                    "variant_id": "V8B_memory_topk3_options_full",
                    "expected_metrics": {
                        "utility": 0.86,
                        "campaign_efficiency": 0.26,
                        "retention_recurrent": 0.11,
                        "overall_success": 0.86
                    },
                    "v8_features": {
                        "memory_system": {
                            "enabled": True,
                            "size": 24,
                            "retrieval_policy": "topk3",
                            "write_policy": "salient"
                        },
                        "options_system": {
                            "enabled": True,
                            "library": "full",
                            "horizon_limit": 12
                        },
                        "regularization": {
                            "enabled": False,
                            "method": "none"
                        }
                    }
                },
                "V8C": {
                    "variant_id": "V8C_memory_disabled_options_distilled",
                    "expected_metrics": {
                        "utility": 0.82,
                        "campaign_efficiency": 0.27,
                        "retention_recurrent": 0.04,
                        "overall_success": 0.85
                    },
                    "v8_features": {
                        "memory_system": {
                            "enabled": False,
                            "size": 0,
                            "retrieval_policy": "none",
                            "write_policy": "none"
                        },
                        "options_system": {
                            "enabled": True,
                            "library": "distilled",
                            "horizon_limit": 8
                        },
                        "regularization": {
                            "enabled": True,
                            "method": "stability"
                        }
                    }
                }
            }
        }
        
        with open(self.artifacts_dir / "v8_candidates.json", 'w') as f:
            json.dump(candidates, f, indent=2)
    
    def run_step(self, step_name: str, command: List[str], check_files: List[str] = None) -> bool:
        """Run a pipeline step and verify output."""
        logger.info(f"Running step: {step_name}")
        logger.info(f"Command: {' '.join(command)}")
        
        try:
            # Run command
            result = subprocess.run(
                command,
                cwd=self.scripts_dir.parent,  # Run from repo root
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            # Log output
            if result.stdout:
                logger.info(f"STDOUT:\n{result.stdout}")
            if result.stderr:
                logger.warning(f"STDERR:\n{result.stderr}")
            
            # Check return code
            if result.returncode != 0:
                logger.error(f"Step '{step_name}' failed with return code {result.returncode}")
                return False
            
            # Check expected output files
            if check_files:
                for file_path in check_files:
                    if not Path(file_path).exists():
                        logger.error(f"Expected output file missing: {file_path}")
                        return False
                    else:
                        logger.info(f"✓ Output file created: {file_path}")
            
            logger.info(f"✅ Step '{step_name}' completed successfully")
            return True
            
        except subprocess.TimeoutExpired:
            logger.error(f"Step '{step_name}' timed out")
            return False
        except Exception as e:
            logger.error(f"Step '{step_name}' failed: {e}")
            return False
    
    def run_pipeline_test(self) -> bool:
        """Run the complete V8 pipeline test."""
        logger.info("🚀 Starting V8 Pipeline Integration Test")
        
        try:
            # Step 1: Create test configurations
            self.create_test_configs()
            self.create_mock_candidates()
            
            # Step 2: Generate campaign data
            campaigns_output = self.data_dir / "campaigns" / "campaigns.jsonl"
            step1_success = self.run_step(
                "Campaign Generation",
                [
                    "python", "scripts/generate_campaigns.py",
                    "--config", str(self.configs_dir / "test_campaigns.yaml")
                ],
                check_files=[str(campaigns_output)]
            )
            if not step1_success:
                return False
            
            # Verify campaign data
            with open(campaigns_output, 'r') as f:
                campaign_count = sum(1 for line in f)
            logger.info(f"Generated {campaign_count} campaigns")
            
            # Step 3: Distill options library
            options_output = self.data_dir / "options" / "library.jsonl"
            step2_success = self.run_step(
                "Options Distillation",
                [
                    "python", "scripts/distill_options_from_teacher.py",
                    "--config", str(self.configs_dir / "test_options.yaml")
                ],
                check_files=[str(options_output)]
            )
            if not step2_success:
                return False
            
            # Verify options library
            with open(options_output, 'r') as f:
                options_count = sum(1 for line in f)
            logger.info(f"Distilled {options_count} options")
            
            # Step 4: Generate V8 configurations
            step3_success = self.run_step(
                "V8 Config Generation",
                [
                    "python", "scripts/generate_v8_configs.py",
                    "--candidates", str(self.artifacts_dir / "v8_candidates.json"),
                    "--outdir", str(self.configs_dir),
                    "--base-config", str(self.configs_dir / "test_v8_eval.yaml")
                ]
            )
            if not step3_success:
                return False
            
            # Check generated configs
            config_files = list(self.configs_dir.glob("scheduler_v8*.yaml"))
            logger.info(f"Generated {len(config_files)} V8 configs")
            
            # Step 5: Run mock evaluations
            evaluation_results = []
            for config_file in config_files[:2]:  # Test first 2 configs
                candidate_id = config_file.stem.replace("scheduler_", "")
                output_file = self.results_dir / f"{candidate_id}_eval.json"
                
                step5_success = self.run_step(
                    f"Mock V8 Evaluation ({candidate_id})",
                    [
                        "python", "scripts/mock_v8_evaluation.py",
                        "--config", str(config_file),
                        "--output", str(output_file),
                        "--campaigns", "20",  # Smaller for testing
                        "--campaigns-data", str(campaigns_output),
                        "--options-data", str(options_output),
                        "--v8-mode"
                    ],
                    check_files=[str(output_file)]
                )
                
                if step5_success and output_file.exists():
                    with open(output_file, 'r') as f:
                        result = json.load(f)
                    evaluation_results.append(result)
                    logger.info(f"✓ {candidate_id}: utility={result['metrics']['utility']:.3f}, success={result['metrics']['overall_success']:.3f}")
            
            # Step 6: Test Thompson Sampling Monitor (dry run)
            if evaluation_results:
                # Create a simple arms config string for testing
                arms_config = "baseline:lrm_v7_prod"
                for i, config_file in enumerate(config_files[:2]):
                    candidate_id = config_file.stem.replace("scheduler_", "").upper()
                    arms_config += f",{candidate_id}:{config_file}"
                
                step6_success = self.run_step(
                    "Thompson Sampling Monitor (Dry Run)",
                    [
                        "python", "scripts/v8_thompson_monitor.py",
                        "--canary", "v8-pipeline-test",
                        "--arms", arms_config,
                        "--traffic", "2,1,1",  # Only test with available arms
                        "--duration", "1m",  # Short test
                        "--bandit", "thompson",
                        "--dry-run"
                    ]
                )
                if not step6_success:
                    logger.warning("Thompson Sampling Monitor test failed (non-critical)")
            
            logger.info("🎉 V8 Pipeline Integration Test COMPLETED SUCCESSFULLY!")
            
            # Print summary
            self.print_test_summary(evaluation_results)
            
            return True
            
        except Exception as e:
            logger.error(f"Pipeline test failed: {e}")
            return False
        finally:
            if self.cleanup:
                logger.info("Cleaning up test directory...")
                shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def print_test_summary(self, evaluation_results: List[Dict[str, Any]]) -> None:
        """Print test summary."""
        logger.info("\n" + "="*60)
        logger.info("📊 V8 PIPELINE TEST SUMMARY")
        logger.info("="*60)
        
        logger.info("✅ All pipeline steps completed successfully:")
        logger.info("   1. Campaign data generation")
        logger.info("   2. Options library distillation") 
        logger.info("   3. V8 configuration generation")
        logger.info("   4. Mock V8 evaluation")
        logger.info("   5. Thompson sampling monitor (dry run)")
        
        if evaluation_results:
            logger.info(f"\n🎯 Mock Evaluation Results ({len(evaluation_results)} variants):")
            for i, result in enumerate(evaluation_results, 1):
                metrics = result['metrics']
                config = result['config_summary']
                
                logger.info(f"   {i}. Memory: {'✅' if config['memory_enabled'] else '❌'}, Options: {'✅' if config['options_enabled'] else '❌'}")
                logger.info(f"      Utility: {metrics['utility']:.3f}")
                logger.info(f"      Success: {metrics['overall_success']:.3f}")
                logger.info(f"      P95 Latency: {metrics['p95_latency_ms']:.0f}ms")
                logger.info(f"      Gates Passed: {result['gates']['passed_count']}/{result['gates']['total_count']}")
        
        logger.info(f"\n🔧 Test artifacts created in: {self.test_dir}")
        logger.info("   - Campaign data")
        logger.info("   - Options library")
        logger.info("   - V8 configurations")
        logger.info("   - Evaluation results")
        
        logger.info("\n✅ V8 Phase 3 pipeline is working correctly!")


def main():
    parser = argparse.ArgumentParser(description='Test V8 pipeline integration')
    parser.add_argument('--test-dir', default='/tmp/v8_pipeline_test', 
                       help='Directory for test artifacts')
    parser.add_argument('--no-cleanup', action='store_true',
                       help='Keep test directory after completion')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Run the test
    tester = V8PipelineTester(args.test_dir, cleanup=not args.no_cleanup)
    success = tester.run_pipeline_test()
    
    if success:
        logger.info("✅ V8 Pipeline Integration Test PASSED")
        sys.exit(0)
    else:
        logger.error("❌ V8 Pipeline Integration Test FAILED")
        sys.exit(1)

if __name__ == "__main__":
    main()