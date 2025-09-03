#!/usr/bin/env python3
"""
V8 Candidate Configuration Generator

Generates scheduler configuration files for top-3 V8 candidates selected from L24 results.
Creates production-ready YAML configs for online A/B/n testing with proper V8 features.

Usage:
    python scripts/generate_v8_configs.py --candidates artifacts/v8_candidates.json --outdir configs/
"""

import argparse
import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class V8Candidate:
    """V8 candidate configuration"""
    candidate_id: str
    variant_id: str
    factors: Dict[str, Any]
    expected_metrics: Dict[str, float]
    v8_features: Dict[str, Any]

class V8ConfigGenerator:
    """Generates scheduler configs for V8 candidates"""
    
    def __init__(self, base_config_path: str = "configs/v8_eval.yaml"):
        self.base_config_path = Path(base_config_path)
        
        # Load base V8 configuration
        if self.base_config_path.exists():
            with open(self.base_config_path) as f:
                self.base_config = yaml.safe_load(f)
        else:
            logger.warning(f"Base config {base_config_path} not found, using defaults")
            self.base_config = self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default V8 configuration template"""
        return {
            "seed": 2025,
            "env": {
                "campaigns": 400,
                "source": "data/campaigns/*.jsonl",
                "noise_mix_eval": {"none": 0.34, "mild": 0.33, "heavy": 0.33},
                "latent_shift_prob": 0.20
            },
            "policy": {
                "scheduler": "v8_hierarchical",
                "lookahead": {
                    "depth": 2,
                    "time_cap_ms": 15,
                    "branch_cap": 8
                },
                "memory": {
                    "cm_dt_ms": 3.0,
                    "cm_dollar": 0.0002,
                    "tau_mem": 0.04
                },
                "options": {
                    "enable": True,
                    "library_path": "data/options/library.jsonl"
                },
                "robust_bayes": {
                    "categorical_temp": 0.4,
                    "real_update": "student_t"
                }
            },
            "safety": {
                "budget_violation": 0.0,
                "dominance_violation": 0.0,
                "ece_max": 0.03,
                "brier_max": 0.12
            },
            "latency": {
                "p95_ms_max": 325,
                "p99_ms_max": 550
            },
            "cost_utility": {
                "time_weight": 1.0,
                "energy_weight": 1.0,
                "dollar_weight": 1.0,
                "memory_weight": 0.1
            }
        }
    
    def _apply_memory_system_config(self, config: Dict[str, Any], memory_config: Dict[str, Any]) -> None:
        """Apply memory system configuration"""
        
        # Memory system settings
        if memory_config.get("enabled", False):
            config["policy"]["memory"].update({
                "enabled": True,
                "size": memory_config.get("size", 16),
                "retrieval_policy": memory_config.get("retrieval_policy", "top1"),
                "write_policy": memory_config.get("write_policy", "salient"),
                "query_cost_ms": 3.0,
                "query_cost_dollar": 0.0002
            })
            
            # Adjust memory weight in utility function
            config["cost_utility"]["memory_weight"] = 0.1
            
            # Set retrieval threshold based on policy
            if memory_config["retrieval_policy"] == "top1":
                config["policy"]["memory"]["tau_mem"] = 0.04
            elif memory_config["retrieval_policy"] == "topk3":
                config["policy"]["memory"]["tau_mem"] = 0.03  # Lower threshold for more usage
            else:
                config["policy"]["memory"]["tau_mem"] = 0.04
        else:
            # Disable memory system
            config["policy"]["memory"]["enabled"] = False
            config["cost_utility"]["memory_weight"] = 0.0
    
    def _apply_options_system_config(self, config: Dict[str, Any], options_config: Dict[str, Any]) -> None:
        """Apply options system configuration"""
        
        if options_config.get("enabled", False):
            config["policy"]["options"].update({
                "enabled": True,
                "library": options_config.get("library", "distilled"),
                "horizon_limit": options_config.get("horizon_limit", 8),
                "initiation_threshold": 0.6,
                "termination_threshold": 0.3,
                "roi_threshold": 0.05
            })
            
            # Adjust time cap for option execution
            if options_config["horizon_limit"] > 8:
                config["policy"]["lookahead"]["time_cap_ms"] = 20  # More time for longer options
            
        else:
            # Disable options system
            config["policy"]["options"]["enabled"] = False
    
    def _apply_regularization_config(self, config: Dict[str, Any], reg_config: Dict[str, Any]) -> None:
        """Apply regularization configuration"""
        
        if reg_config.get("enabled", False):
            config["regularization"] = {
                "enabled": True,
                "method": reg_config.get("method", "stability"),
                "ewc_lambda": 0.4,
                "weight_decay": 0.01
            }
        else:
            config["regularization"] = {"enabled": False}
    
    def _adjust_latency_expectations(self, config: Dict[str, Any], v8_features: Dict[str, Any]) -> None:
        """Adjust latency expectations based on V8 features"""
        
        # Base latency adjustments for V8 features
        memory_enabled = v8_features.get("memory_system", {}).get("enabled", False)
        options_enabled = v8_features.get("options_system", {}).get("enabled", False)
        
        if memory_enabled and options_enabled:
            # Full V8 - most latency overhead
            config["latency"]["p95_ms_max"] = 325
            config["latency"]["p99_ms_max"] = 550
            config["policy"]["lookahead"]["time_cap_ms"] = 20
        elif memory_enabled or options_enabled:
            # Partial V8 - moderate overhead
            config["latency"]["p95_ms_max"] = 300
            config["latency"]["p99_ms_max"] = 500
            config["policy"]["lookahead"]["time_cap_ms"] = 18
        else:
            # V8 baseline - minimal overhead
            config["latency"]["p95_ms_max"] = 275
            config["latency"]["p99_ms_max"] = 450
            config["policy"]["lookahead"]["time_cap_ms"] = 15
    
    def generate_candidate_config(self, candidate: V8Candidate) -> Dict[str, Any]:
        """Generate scheduler configuration for a V8 candidate"""
        
        # Start with base config
        config = self.base_config.copy()
        
        # Add candidate metadata
        config["candidate_metadata"] = {
            "candidate_id": candidate.candidate_id,
            "variant_id": candidate.variant_id,
            "factors": candidate.factors,
            "expected_performance": candidate.expected_metrics
        }
        
        # Apply V8 feature configurations
        v8_features = candidate.v8_features
        
        # Memory system
        if "memory_system" in v8_features:
            self._apply_memory_system_config(config, v8_features["memory_system"])
        
        # Options system  
        if "options_system" in v8_features:
            self._apply_options_system_config(config, v8_features["options_system"])
        
        # Regularization
        if "regularization" in v8_features:
            self._apply_regularization_config(config, v8_features["regularization"])
        
        # Adjust latency expectations
        self._adjust_latency_expectations(config, v8_features)
        
        # Override scheduler to V8 hierarchical
        config["policy"]["scheduler"] = "v8_hierarchical"
        
        # Set production-ready parameters
        config["env"]["campaigns"] = 1000  # More campaigns for online evaluation
        config["monitoring"] = {
            "enabled": True,
            "metrics_interval_seconds": 30,
            "safety_check_interval_seconds": 60,
            "forgetting_check_campaigns": 50  # Check every 50 campaigns
        }
        
        # V8-specific monitoring
        config["v8_monitoring"] = {
            "memory_roi_tracking": v8_features.get("memory_system", {}).get("enabled", False),
            "option_abort_tracking": v8_features.get("options_system", {}).get("enabled", False),
            "campaign_retention_tracking": True,
            "forgetting_detection": {
                "enabled": True,
                "v5_baseline_file": "artifacts/v5_baseline_metrics.json",
                "v6_baseline_file": "artifacts/v6_baseline_metrics.json",
                "regression_threshold": 0.02
            }
        }
        
        return config
    
    def load_candidates(self, candidates_file: str) -> List[V8Candidate]:
        """Load V8 candidates from ranking results"""
        
        with open(candidates_file) as f:
            data = json.load(f)
        
        if data.get("status") != "success":
            raise ValueError(f"Candidates file indicates failure: {data.get('message', 'unknown')}")
        
        candidates = []
        for candidate_id, config_data in data.get("candidates", {}).items():
            
            candidate = V8Candidate(
                candidate_id=candidate_id,
                variant_id=config_data["variant_id"],
                factors={},  # Will be filled from variant_id lookup if needed
                expected_metrics=config_data["expected_metrics"],
                v8_features=config_data["v8_features"]
            )
            
            candidates.append(candidate)
        
        logger.info(f"Loaded {len(candidates)} V8 candidates")
        return candidates
    
    def generate_all_configs(self, candidates: List[V8Candidate], output_dir: Path) -> List[str]:
        """Generate configuration files for all candidates"""
        
        output_dir.mkdir(parents=True, exist_ok=True)
        generated_files = []
        
        for candidate in candidates:
            # Generate configuration
            config = self.generate_candidate_config(candidate)
            
            # Save to file
            config_filename = f"scheduler_{candidate.candidate_id.lower()}.yaml"
            config_path = output_dir / config_filename
            
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            generated_files.append(str(config_path))
            
            logger.info(f"Generated config for {candidate.candidate_id}: {config_path}")
            
            # Log key features
            v8_features = candidate.v8_features
            memory_enabled = v8_features.get("memory_system", {}).get("enabled", False)
            options_enabled = v8_features.get("options_system", {}).get("enabled", False)
            
            if memory_enabled:
                memory_sys = v8_features["memory_system"]
                logger.info(f"  Memory: {memory_sys['size']} slots, {memory_sys['retrieval_policy']} retrieval")
            
            if options_enabled:
                options_sys = v8_features["options_system"]
                logger.info(f"  Options: {options_sys['library']} library, ≤{options_sys['horizon_limit']} steps")
        
        return generated_files
    
    def generate_arms_config_string(self, generated_files: List[str], baseline_config: str = "lrm_v7_prod") -> str:
        """Generate arms configuration string for monitoring script"""
        
        arms = [f"baseline:{baseline_config}"]
        
        for config_file in generated_files:
            config_path = Path(config_file)
            # Extract candidate ID from filename
            candidate_id = config_path.stem.replace("scheduler_", "").upper()
            arms.append(f"{candidate_id}:{config_file}")
        
        return ",".join(arms)

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Generate V8 candidate scheduler configurations")
    
    parser.add_argument("--candidates", required=True, 
                       help="Path to V8 candidates JSON file from ranking")
    parser.add_argument("--outdir", default="configs/", 
                       help="Output directory for generated configs")
    parser.add_argument("--base-config", default="configs/v8_eval.yaml",
                       help="Base configuration template")
    parser.add_argument("--baseline", default="lrm_v7_prod",
                       help="Baseline model identifier")
    
    args = parser.parse_args()
    
    try:
        # Create generator
        generator = V8ConfigGenerator(args.base_config)
        
        # Load candidates
        candidates = generator.load_candidates(args.candidates)
        
        if not candidates:
            logger.error("No V8 candidates found - cannot generate configs")
            exit(1)
        
        # Generate configurations
        output_dir = Path(args.outdir)
        generated_files = generator.generate_all_configs(candidates, output_dir)
        
        # Generate arms configuration for monitoring
        arms_config = generator.generate_arms_config_string(generated_files, args.baseline)
        
        print(f"\n🎯 V8 CONFIGURATION GENERATION COMPLETE")
        print(f"{'='*60}")
        print(f"Candidates processed: {len(candidates)}")
        print(f"Configuration files generated: {len(generated_files)}")
        print(f"Output directory: {output_dir}")
        
        print(f"\n📋 Generated configs:")
        for i, config_file in enumerate(generated_files, 1):
            candidate = candidates[i-1]
            print(f"  {i}. {Path(config_file).name} ({candidate.candidate_id})")
            
            # Show key features
            v8_features = candidate.v8_features
            memory_enabled = v8_features.get("memory_system", {}).get("enabled", False) 
            options_enabled = v8_features.get("options_system", {}).get("enabled", False)
            
            features = []
            if memory_enabled:
                memory_sys = v8_features["memory_system"]
                features.append(f"Memory({memory_sys['size']} slots, {memory_sys['retrieval_policy']})")
            if options_enabled:
                options_sys = v8_features["options_system"]
                features.append(f"Options({options_sys['library']}, ≤{options_sys['horizon_limit']})")
            
            if features:
                print(f"     Features: {', '.join(features)}")
            else:
                print(f"     Features: Baseline V8 (no memory/options)")
        
        print(f"\n🚀 READY FOR ONLINE A/B/n TESTING")
        print(f"Arms configuration string:")
        print(f"  --arms \"{arms_config}\"")
        print(f"\nComplete monitoring command:")
        print(f"  python scripts/v8_thompson_monitor.py --canary v8-abn \\")
        print(f"    --arms \"{arms_config}\" \\")
        print(f"    --traffic \"2,1,1,1\" --duration 24h --bandit thompson \\")
        print(f"    --abort \"dominance>0 || budget>0 || ece>0.03 || brier>0.12 || p95>325 || p99>550 || forgetting>0.02\"")
        
        logger.info("✅ V8 configuration generation completed successfully")
        
    except Exception as e:
        logger.error(f"Configuration generation failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()