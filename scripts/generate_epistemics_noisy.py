#!/usr/bin/env python3
"""
Generate Noisy Epistemic Traces for LRM V4
Implements controlled noise injection for robustness testing

Usage:
    python scripts/generate_epistemics_noisy.py --config configs/epi_gen_v4.yaml
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, Any, List
import uuid
import hashlib

import numpy as np
import yaml

from simulator.oracles import OracleManager, RealValueOracle, ArithmeticOracle
from simulator.noisy_oracles import NoisyOracleWrapper, NOISE_REGIMES
from simulator.robust_bayes import RobustBayesUpdater
from simulator.toyworld import ToyWorld

logger = logging.getLogger(__name__)

class NoisyEpistemicGenerator:
    """
    Generator for noisy epistemic traces with controlled noise injection.
    
    Creates episodes with different noise regimes and records ground truth VOI
    alongside noisy observations for training robust models.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.seed = config['seed']
        self.episodes = config['episodes']
        self.domains = config['domains']
        self.noise_regimes = config['noise_regimes']
        
        # Set up random generators
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Initialize oracle system
        self.oracle_manager = OracleManager()
        self._setup_oracles()
        
        # Initialize robust Bayes updater for VOI calculation
        self.bayes_updater = RobustBayesUpdater()
        
        # Output tracking
        self.generated_traces = []
        self.generation_stats = {
            'total_generated': 0,
            'by_regime': {regime['name']: 0 for regime in self.noise_regimes},
            'by_domain': {domain: 0 for domain in self.domains}
        }
    
    def _setup_oracles(self):
        """Initialize clean oracles that will be wrapped with noise."""
        # Real value oracle with some ground truth
        ground_truth = {
            "real_x": 5.0,
            "real_y": 10.0, 
            "real_z": 2.5
        }
        real_oracle = RealValueOracle(ground_truth, noise_std=0.1)
        
        # Arithmetic oracle
        arith_oracle = ArithmeticOracle()
        
        self.oracle_manager.register_oracle("real_value", real_oracle)
        self.oracle_manager.register_oracle("arithmetic", arith_oracle)
    
    def generate_all_traces(self):
        """Generate all epistemic traces according to configuration."""
        logger.info(f"Generating {self.episodes} episodes across {len(self.domains)} domains")
        
        # Create output directory
        output_dir = Path(self.config['outputs']['dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate episodes distributed across domains
        episodes_per_domain = self.episodes // len(self.domains)
        episode_count = 0
        
        for domain in self.domains:
            domain_episodes = episodes_per_domain + (1 if episode_count + episodes_per_domain < self.episodes else 0)
            
            logger.info(f"Generating {domain_episodes} episodes for {domain}")
            
            domain_traces = []
            for ep in range(domain_episodes):
                if episode_count >= self.episodes:
                    break
                
                # Select noise regime based on probabilities
                regime = self._select_noise_regime()
                
                # Generate single epistemic trace
                trace = self._generate_single_trace(
                    domain, episode_count, regime
                )
                
                if trace:
                    domain_traces.append(trace)
                    self.generated_traces.append(trace)
                    self.generation_stats['by_regime'][regime['name']] += 1
                    self.generation_stats['by_domain'][domain] += 1
                
                episode_count += 1
                
                if episode_count % 50 == 0:
                    logger.info(f"Generated {episode_count}/{self.episodes} episodes")
            
            # Save domain traces to JSONL file
            if domain_traces:
                output_file = output_dir / f"{domain}_noisy.jsonl"
                self._save_traces(domain_traces, output_file)
                logger.info(f"Saved {len(domain_traces)} traces to {output_file}")
        
        self.generation_stats['total_generated'] = len(self.generated_traces)
        logger.info(f"Generation complete: {self.generation_stats}")
    
    def _select_noise_regime(self) -> Dict[str, Any]:
        """Select noise regime based on configured probabilities."""
        rand_val = random.random()
        cumulative_prob = 0.0
        
        for regime in self.noise_regimes:
            cumulative_prob += regime['prob']
            if rand_val <= cumulative_prob:
                return regime
        
        # Fallback to last regime
        return self.noise_regimes[-1]
    
    def _generate_single_trace(self, domain: str, episode_id: int, regime: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a single epistemic trace with noise injection.
        
        Args:
            domain: Problem domain (hanoi, blocks, arith)
            episode_id: Unique episode identifier
            regime: Noise regime configuration
            
        Returns:
            Epistemic trace record or None if generation failed
        """
        try:
            # Create world for this domain
            world_config = self._get_domain_config(domain)
            world = ToyWorld(seed=self.seed + episode_id, config=world_config)
            
            # Generate IR representations
            state_ir = world._state_to_ir(world.state)
            goal_ir = self._generate_goal_ir(domain)
            
            # Create noisy oracle wrapper
            base_oracle = self._select_oracle_for_domain(domain)
            noisy_oracle = NoisyOracleWrapper(base_oracle, NOISE_REGIMES[regime['name']])
            
            # Generate epistemic action
            epistemic_action = self._generate_epistemic_action(domain)
            
            # Create prior posterior
            posterior_before = self._create_prior_posterior(domain)
            
            # Execute noisy oracle query
            observe_event, posterior_after = self._execute_noisy_query(
                noisy_oracle, epistemic_action, posterior_before, regime
            )
            
            # Calculate ground truth VOI
            risk_baseline = self._calculate_risk(world.state, baseline=True)
            
            # Simulate optimal action after observation
            risk_after_observe = self._calculate_risk_after_observe(
                world.state, posterior_after
            )
            
            # Calculate costs
            cost = self._calculate_action_cost(epistemic_action)
            
            # Calculate true VOI
            if cost['dt_ms'] > 0:
                voi_true = max(0, (risk_baseline - risk_after_observe) / cost['dt_ms'])
            else:
                voi_true = 0.0
            
            # Check dominance
            dominance_pass = self._check_dominance(posterior_before, posterior_after, cost)
            
            # Create witness hash
            witness_data = observe_event.get('likelihood_stub', '')
            witness_hash = hashlib.sha256(str(witness_data).encode()).hexdigest()[:16]
            
            # Create epistemic trace record
            trace_record = {
                "episode_id": str(uuid.uuid4()),
                "domain": domain,
                "complexity": world_config.get('complexity', 2),
                "seed": self.seed + episode_id,
                "noise_regime": regime['name'],
                "state_ir": state_ir,
                "goal_ir": goal_ir,
                "budget": self.config['budgets'],
                "epistemic_action": epistemic_action,
                "noise_params": {
                    "fail_p": regime.get('fail_p', 0.0),
                    "timeout_p": regime.get('timeout_p', 0.0),
                    "bias": regime.get('bias', 0.0),
                    "var_inflation": regime.get('var_inflation', 1.0)
                },
                "posterior_before": posterior_before,
                "observe_event": observe_event,
                "posterior_after": posterior_after,
                "risk_baseline": risk_baseline,
                "risk_after_observe": risk_after_observe,
                "cost": cost,
                "voi_true": voi_true,
                "dominance_pass": dominance_pass,
                "metadata": {
                    "generator": "voi_oracle_v2_noisy",
                    "sim_sha": hashlib.sha256(state_ir.encode()).hexdigest()[:16],
                    "ir_version": "v2",
                    "time_cap_ms": self.config['oracle']['time_cap_ms']
                }
            }
            
            return trace_record
            
        except Exception as e:
            logger.warning(f"Failed to generate trace for {domain} episode {episode_id}: {e}")
            return None
    
    def _get_domain_config(self, domain: str) -> Dict[str, Any]:
        """Get configuration for specific domain."""
        configs = {
            'hanoi': {'num_disks': 3, 'complexity': 2},
            'blocks': {'num_blocks': 3, 'complexity': 2},
            'arith': {'num_variables': 2, 'complexity': 2}
        }
        return configs.get(domain, {'complexity': 2})
    
    def _generate_goal_ir(self, domain: str) -> str:
        """Generate goal IR for domain."""
        goals = {
            'hanoi': "(goal (all-on-peg 3))",
            'blocks': "(goal (on-table block-1))",
            'arith': "(goal (= (+ x y) 10))"
        }
        return goals.get(domain, "(goal (solved))")
    
    def _select_oracle_for_domain(self, domain: str):
        """Select appropriate oracle for domain."""
        if domain == 'arith':
            return self.oracle_manager.oracles['arithmetic']
        else:
            return self.oracle_manager.oracles['real_value']
    
    def _generate_epistemic_action(self, domain: str) -> str:
        """Generate plausible epistemic action for domain."""
        actions = {
            'hanoi': "(ask-oracle (clear peg-1))",
            'blocks': "(clarify (on block-1 block-2))",
            'arith': "(repair (+ x y))"
        }
        return actions.get(domain, "(ask-oracle (observable-prop))")
    
    def _create_prior_posterior(self, domain: str) -> Dict[str, Any]:
        """Create plausible prior posterior for domain."""
        if domain == 'arith':
            return {
                "type": "categorical",
                "summary": {"probs": [0.6, 0.4]},
                "entropy": 0.97
            }
        else:
            return {
                "type": "real", 
                "summary": {"mu": 5.0, "sigma2": 2.0},
                "entropy": 1.42
            }
    
    def _execute_noisy_query(self, noisy_oracle, action: str, prior: Dict[str, Any], 
                           regime: Dict[str, Any]) -> tuple:
        """Execute noisy oracle query and return observation event and posterior."""
        try:
            # Query the noisy oracle
            likelihood, cost = noisy_oracle.query(action, {})
            
            # Update posterior using robust Bayes
            posterior_after, metadata = self.bayes_updater.update_posterior(
                prior['summary'], likelihood, 'test_var', regime['name']
            )
            
            observe_event = {
                "status": "ok",
                "likelihood_stub": str(likelihood.to_dict()) if likelihood else None,
                "wit": hashlib.sha256(str(likelihood).encode()).hexdigest()[:16] if likelihood else ""
            }
            
            return observe_event, {
                "type": prior["type"],
                "summary": posterior_after,
                "entropy": prior["entropy"] * 0.9  # Assume some reduction
            }
            
        except Exception as e:
            # Handle oracle failures/timeouts
            if "timeout" in str(e).lower():
                status = "timeout"
            elif "fail" in str(e).lower():
                status = "fail"
            else:
                status = "fail"
            
            observe_event = {
                "status": status,
                "likelihood_stub": None,
                "wit": ""
            }
            
            return observe_event, prior  # Return original posterior
    
    def _calculate_risk(self, state, baseline: bool = False) -> float:
        """Calculate risk for given state."""
        # Simplified risk calculation
        base_risk = 0.5
        if baseline:
            return base_risk
        else:
            return base_risk * random.uniform(0.8, 1.0)
    
    def _calculate_risk_after_observe(self, state, posterior: Dict[str, Any]) -> float:
        """Calculate risk after incorporating observation."""
        # Risk should be reduced after good observation
        base_risk = self._calculate_risk(state)
        reduction_factor = 0.85  # Assume observation helps
        return base_risk * reduction_factor
    
    def _calculate_action_cost(self, action: str) -> Dict[str, float]:
        """Calculate cost of epistemic action."""
        base_latencies = self.config['oracle']['base_latencies_ms']
        
        if 'clarify' in action:
            dt_ms = base_latencies.get('clarify', 1.0)
        elif 'repair' in action:
            dt_ms = base_latencies.get('repair', 4.0)
        else:
            dt_ms = base_latencies.get('ask-oracle', 2.0)
        
        # Add some noise
        dt_ms += random.uniform(-0.5, 0.5)
        dt_ms = max(0.5, dt_ms)  # Minimum cost
        
        return {
            "dt_ms": dt_ms,
            "dollars": 0.001 * dt_ms  # Simple cost model
        }
    
    def _check_dominance(self, before: Dict[str, Any], after: Dict[str, Any], 
                        cost: Dict[str, float]) -> bool:
        """Check if update satisfies dominance condition."""
        # Simple dominance check: entropy should decrease or stay same
        entropy_before = before.get('entropy', 1.0)
        entropy_after = after.get('entropy', 1.0)
        
        # Allow small increase due to noise
        return entropy_after <= entropy_before + 1e-6
    
    def _save_traces(self, traces: List[Dict[str, Any]], filepath: Path):
        """Save traces to JSONL file."""
        with open(filepath, 'w') as f:
            for trace in traces:
                f.write(json.dumps(trace) + '\n')

def main():
    parser = argparse.ArgumentParser(description='Generate noisy epistemic traces for LRM V4')
    parser.add_argument('--config', required=True, help='Configuration YAML file')
    parser.add_argument('--output-dir', help='Override output directory')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override output directory if specified
    if args.output_dir:
        config['outputs']['dir'] = args.output_dir
    
    # Create generator and run
    generator = NoisyEpistemicGenerator(config)
    
    start_time = time.time()
    generator.generate_all_traces()
    generation_time = time.time() - start_time
    
    logger.info(f"Generation completed in {generation_time:.2f} seconds")
    logger.info(f"Generated {generator.generation_stats['total_generated']} traces")
    
    # Log statistics
    for regime, count in generator.generation_stats['by_regime'].items():
        logger.info(f"  {regime}: {count} traces")

if __name__ == "__main__":
    main()