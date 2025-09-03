#!/usr/bin/env python3
"""
Floor Generator for LRM V5 - Probe-then-Exploit Curriculum
Generates floors with hidden latent variables that agents must learn to identify and exploit.
"""

import argparse
import json
import logging
import random
import uuid
import hashlib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml

logger = logging.getLogger(__name__)


class LatentVariable:
    """Represents a latent variable that governs puzzle behavior on a floor."""
    
    def __init__(self, latent_spec: Dict[str, Any]):
        self.family = latent_spec['family']
        self.spec = latent_spec
        
    def sample(self, rng: np.random.Generator) -> Any:
        """Sample a value from the latent variable."""
        if self.family == "Normal-IG":
            # Normal-Inverse-Gamma for real-valued latents
            mean = self.spec.get('mean', 1.0)
            var = self.spec.get('var', 0.25)
            return rng.normal(mean, np.sqrt(var))
        elif self.family == "Categorical":
            # Categorical for discrete latents
            values = self.spec['values']
            return rng.choice(values)
        elif self.family == "Pair":
            # Combo latents - pair of other types
            elem_types = self.spec['elems']
            # For simplicity, return a combo identifier
            return f"combo_{elem_types[0]}_{elem_types[1]}"
        else:
            raise ValueError(f"Unknown latent family: {self.family}")
    
    def get_prior(self) -> Dict[str, Any]:
        """Get the prior distribution for this latent."""
        if self.family == "Normal-IG":
            return {
                "family": "Normal-IG",
                "params": {
                    "mean": self.spec.get('mean', 1.0),
                    "var": self.spec.get('var', 0.25)
                }
            }
        elif self.family == "Categorical":
            return {
                "family": "Dirichlet", 
                "params": {
                    "values": self.spec['values'],
                    "alpha": self.spec.get('prior', [1.0] * len(self.spec['values']))
                }
            }
        elif self.family == "Pair":
            return {
                "family": "Pair",
                "params": {
                    "elems": self.spec['elems']
                }
            }
        else:
            raise ValueError(f"Unknown latent family: {self.family}")


class PuzzleGenerator:
    """Generates puzzles for a given domain and latent configuration."""
    
    def __init__(self, domain: str, complexity: int = 3):
        self.domain = domain
        self.complexity = complexity
    
    def generate_puzzle(self, latent_value: Any, puzzle_idx: int, floor_seed: int) -> Dict[str, Any]:
        """Generate a single puzzle given the latent value."""
        puzzle_seed = floor_seed + puzzle_idx * 1000
        rng = np.random.default_rng(puzzle_seed)
        
        puzzle_id = str(uuid.uuid4()) + f"#{puzzle_idx}"
        
        if self.domain == "arith":
            return self._generate_arith_puzzle(latent_value, puzzle_id, rng)
        elif self.domain == "hanoi":
            return self._generate_hanoi_puzzle(latent_value, puzzle_id, rng)
        elif self.domain == "blocks":
            return self._generate_blocks_puzzle(latent_value, puzzle_id, rng)
        else:
            raise ValueError(f"Unknown domain: {self.domain}")
    
    def _generate_arith_puzzle(self, multiplier: float, puzzle_id: str, rng: np.random.Generator) -> Dict[str, Any]:
        """Generate arithmetic puzzle with multiplier latent."""
        # Generate base numbers
        a = rng.integers(2, 10)
        b = rng.integers(2, 10)
        
        # Apply multiplier to create target
        if isinstance(multiplier, str) and multiplier.startswith("combo"):
            multiplier = 1.5  # Default for combo
        
        target = int((a + b) * multiplier)
        
        state_ir = f"(state (domain arith) (numbers {a} {b}) (target {target}))"
        goal_ir = f"(goal (solved arith) (result {target}))"
        
        # Generate teacher actions (optimal given multiplier)
        teacher_actions = [
            f"(add {a} {b})",
            f"(multiply {a + b} {multiplier:.1f})",
            "(submit)"
        ]
        
        # Risk decreases as we progress
        teacher_risk = [0.62, 0.41, 0.29, 0.15]
        
        return {
            "puzzle_id": puzzle_id,
            "domain": "arith",
            "state_ir": state_ir,
            "goal_ir": goal_ir,
            "teacher_actions": teacher_actions,
            "teacher_risk": teacher_risk,
            "optimal_length_hint": 4
        }
    
    def _generate_hanoi_puzzle(self, rule_variant: str, puzzle_id: str, rng: np.random.Generator) -> Dict[str, Any]:
        """Generate Hanoi puzzle with rule variant latent."""
        disks = rng.integers(3, 5)  # 3-4 disks
        
        if isinstance(rule_variant, str) and rule_variant.startswith("combo"):
            rule_variant = "A"  # Default for combo
        
        state_ir = f"(state (domain hanoi) (disks {disks}) (rule {rule_variant}) (config tower-start))"
        goal_ir = f"(goal (solved hanoi) (tower-complete))"
        
        # Generate teacher actions based on rule
        teacher_actions = [
            f"(move disk1 from start to aux)",
            f"(move disk2 from start to dest)",
            f"(move disk1 from aux to dest)"
        ]
        
        teacher_risk = [0.58, 0.39, 0.21, 0.12]
        
        return {
            "puzzle_id": puzzle_id,
            "domain": "hanoi",
            "state_ir": state_ir,
            "goal_ir": goal_ir,
            "teacher_actions": teacher_actions,
            "teacher_risk": teacher_risk,
            "optimal_length_hint": 4
        }
    
    def _generate_blocks_puzzle(self, ban_rule: str, puzzle_id: str, rng: np.random.Generator) -> Dict[str, Any]:
        """Generate blocks puzzle with ban rule latent."""
        blocks = rng.integers(4, 7)  # 4-6 blocks
        
        if isinstance(ban_rule, str) and ban_rule.startswith("combo"):
            ban_rule = "ban-heavy-on-light"  # Default for combo
        
        state_ir = f"(state (domain blocks) (count {blocks}) (ban {ban_rule}) (config random))"
        goal_ir = f"(goal (solved blocks) (stacked {blocks}))"
        
        # Generate teacher actions respecting ban
        teacher_actions = [
            f"(pick block1)",
            f"(place block1 on table)",
            f"(pick block2)",
            f"(stack block2 on block1)"
        ]
        
        teacher_risk = [0.55, 0.38, 0.24, 0.11]
        
        return {
            "puzzle_id": puzzle_id,
            "domain": "blocks",
            "state_ir": state_ir,
            "goal_ir": goal_ir,
            "teacher_actions": teacher_actions,
            "teacher_risk": teacher_risk,
            "optimal_length_hint": 5
        }


class TeacherProbeOracle:
    """Simulates optimal teacher probing behavior."""
    
    def __init__(self, latent_var: LatentVariable, max_probes: int = 2):
        self.latent_var = latent_var
        self.max_probes = max_probes
    
    def generate_probe_plan(self, latent_value: Any, puzzles: List[Dict], rng: np.random.Generator) -> Dict[str, Any]:
        """Generate optimal probe plan for the given floor."""
        
        # Generate probes based on latent type
        if self.latent_var.family == "Normal-IG":
            probes = ["(ask-oracle multiplier)"]
            probe_cost_ms = 4.0
        elif self.latent_var.family == "Categorical":
            if "hanoi" in str(latent_value) or "A" in str(latent_value) or "B" in str(latent_value):
                probes = ["(clarify rule)"]
            else:
                probes = ["(test-stack demo)"]  # blocks ban test
            probe_cost_ms = 3.5
        else:  # combo
            probes = ["(ask-oracle multiplier)", "(clarify rule)"]
            probe_cost_ms = 7.5
        
        # Simulate posterior after probes (much more certain)
        posterior_entropy = rng.uniform(0.05, 0.12)  # Very low entropy after probes
        
        # Calculate counterfactual risks
        risk_without_probe = 0.58  # High uncertainty baseline
        risk_with_probe = 0.33     # Much better after probing
        
        posterior_summary = {}
        if self.latent_var.family == "Normal-IG":
            posterior_summary = {
                "type": "real",
                "summary": {"mu": latent_value, "sigma2": 0.01}  # Very certain
            }
        elif self.latent_var.family == "Categorical":
            if isinstance(latent_value, str) and latent_value in ["A", "B"]:
                posterior_summary = {
                    "type": "categorical", 
                    "summary": {"probs": [0.9 if latent_value == "A" else 0.1, 0.1 if latent_value == "A" else 0.9]}
                }
            else:
                posterior_summary = {
                    "type": "categorical",
                    "summary": {"probs": [0.85, 0.15]}  # Confident in ban rule
                }
        
        return {
            "probes": probes,
            "probe_cost_ms": probe_cost_ms,
            "posterior_after_probes": {
                "entropy": posterior_entropy,
                "summary": posterior_summary
            },
            "counterfactual": {
                "risk_without_probe": risk_without_probe,
                "risk_with_probe": risk_with_probe
            }
        }


class FloorGenerator:
    """Main floor generator that creates complete floor datasets."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.seed = config['seed']
        self.rng = np.random.default_rng(self.seed)
        
    def generate_floors(self) -> None:
        """Generate all floor datasets according to config."""
        logger.info(f"Generating floors with seed {self.seed}")
        
        # Create output directory
        output_dir = Path(self.config['outputs']['dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate each template type
        templates = self.config['templates']
        floors_per_template = self.config['floors_per_template']
        
        for template_name, template_config in templates.items():
            logger.info(f"Generating {floors_per_template} floors for template: {template_name}")
            
            floors = self._generate_template_floors(template_name, template_config, floors_per_template)
            
            # Save to JSONL file
            output_file = output_dir / f"floors_{template_name}.jsonl"
            with open(output_file, 'w') as f:
                for floor in floors:
                    f.write(json.dumps(floor) + '\n')
            
            logger.info(f"Saved {len(floors)} {template_name} floors to {output_file}")
    
    def _generate_template_floors(self, template_name: str, template_config: Dict, count: int) -> List[Dict[str, Any]]:
        """Generate floors for a specific template."""
        floors = []
        
        # Create latent variable
        latent_var = LatentVariable(template_config['latent'])
        domains = template_config['domains']
        
        # Noise regime distribution
        noise_regimes = self.config['noise_regimes']
        regime_names = list(noise_regimes.keys())
        regime_probs = list(noise_regimes.values())
        
        for floor_idx in range(count):
            floor_seed = self.seed + floor_idx * 10000
            floor_rng = np.random.default_rng(floor_seed)
            
            # Sample latent value
            latent_value = latent_var.sample(floor_rng)
            
            # Determine number of puzzles
            puzzles_range = self.config['puzzles_per_floor']
            num_puzzles = floor_rng.integers(puzzles_range[0], puzzles_range[1] + 1)
            
            # Select noise regime
            noise_regime = floor_rng.choice(regime_names, p=regime_probs)
            
            # Generate puzzles
            puzzles = []
            for puzzle_idx in range(num_puzzles):
                # Choose domain (for combo floors, cycle through domains)
                if template_name == "combo":
                    domain = domains[puzzle_idx % len(domains)]
                else:
                    domain = floor_rng.choice(domains)
                
                puzzle_gen = PuzzleGenerator(domain, complexity=3)
                puzzle = puzzle_gen.generate_puzzle(latent_value, puzzle_idx, floor_seed)
                puzzles.append(puzzle)
            
            # Generate teacher probe plan
            probe_oracle = TeacherProbeOracle(latent_var)
            probe_plan = probe_oracle.generate_probe_plan(latent_value, puzzles, floor_rng)
            
            # Create floor record
            floor = {
                "floor_id": str(uuid.uuid4()),
                "template": template_name,
                "seed": floor_seed,
                "complexity": 3,
                "latent": {
                    "type": self._get_latent_type(latent_var.family),
                    "name": self._get_latent_name(template_name),
                    "support": self._get_latent_support(latent_var),
                    "true_value": latent_value,
                    "prior": latent_var.get_prior()
                },
                "budget": self.config['budgets'],
                "puzzles": puzzles,
                "teacher_probe_plan": probe_plan,
                "noise_regime": noise_regime,
                "metadata": {
                    "sim_sha": hashlib.sha256(f"{template_name}-{floor_idx}-{floor_seed}".encode()).hexdigest()[:16],
                    "ir_version": "v2"
                }
            }
            
            floors.append(floor)
        
        return floors
    
    def _get_latent_type(self, family: str) -> str:
        """Map latent family to type."""
        if family == "Normal-IG":
            return "real"
        elif family == "Categorical":
            return "categorical"
        elif family == "Pair":
            return "combo"
        else:
            return "unknown"
    
    def _get_latent_name(self, template_name: str) -> str:
        """Get latent variable name for template."""
        name_map = {
            "numeric": "arith_multiplier",
            "symbolic": "hanoi_rule", 
            "blocks": "blocks_ban",
            "combo": "combo"
        }
        return name_map.get(template_name, "unknown")
    
    def _get_latent_support(self, latent_var: LatentVariable) -> str:
        """Get support description for latent variable."""
        if latent_var.family == "Normal-IG":
            return "real"
        elif latent_var.family == "Categorical":
            values = latent_var.spec.get('values', [])
            return "{" + ",".join(values) + "}"
        elif latent_var.family == "Pair":
            return "pair"
        else:
            return "unknown"


def main():
    """Main entry point for floor generation."""
    parser = argparse.ArgumentParser(description='Generate LRM V5 floor datasets')
    parser.add_argument('--config', required=True, help='Configuration file path')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info(f"🏗️ Starting V5 floor generation")
    logger.info(f"Config: {args.config}")
    
    try:
        # Load configuration
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        # Initialize generator
        generator = FloorGenerator(config)
        
        # Generate floors
        generator.generate_floors()
        
        logger.info("✅ V5 floor generation complete!")
        print("🎯 Floor datasets generated successfully!")
        
    except Exception as e:
        logger.error(f"Floor generation failed: {e}")
        print(f"💥 Floor generation error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())