#!/usr/bin/env python3
"""
V8 Campaign Data Generation - Hierarchical Memory & Options

Generates campaign data according to TODO.md specification with exact JSONL schema.
Creates training data for memory and options systems.
"""

import argparse
import json
import yaml
import os
import uuid
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V8CampaignGenerator:
    """Generates campaigns according to TODO.md specification."""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.seed = self.config.get('seed', 2025)
        np.random.seed(self.seed)
        
        # Core configuration from TODO.md spec
        self.campaigns = self.config.get('campaigns', 400)
        self.templates = self.config.get('templates', ["numeric","symbolic","blocks","combo"])
        self.puzzles_per_floor = self.config.get('puzzles_per_floor', [5,10])
        self.floors_per_campaign = self.config.get('floors_per_campaign', [10,30])
        self.latent_reuse_prob = self.config.get('latent_reuse_prob', 0.6)
        self.latent_shift_prob = self.config.get('latent_shift_prob', 0.2)
        self.noise_mix = self.config.get('noise_mix', {"none":0.34,"mild":0.33,"heavy":0.33})
        
        # Teacher configuration
        self.teacher = self.config.get('teacher', {})
        self.optionize = self.teacher.get('optionize', True)
        self.max_option_horizon = self.teacher.get('max_option_horizon', 8)
        
        # Memory cost configuration
        self.memory_cost = self.config.get('memory_cost', {})
        self.cm_dt_ms = self.memory_cost.get('cm_dt_ms', 3.0)
        self.cm_dollar = self.memory_cost.get('cm_dollar', 0.0002)
        
        # Output configuration
        self.outputs = self.config.get('outputs', {})
        self.output_dir = self.outputs.get('dir', 'data/campaigns')
        self.log_file = self.outputs.get('log', 'logs/v8/campaigns_gen.log')
        
    def generate_campaign_record(self, template: str) -> Dict[str, Any]:
        """Generate a single campaign record according to TODO.md JSONL schema."""
        campaign_id = str(uuid.uuid4())
        
        # Determine campaign structure
        floors_in_campaign = np.random.choice(
            range(self.floors_per_campaign[0], self.floors_per_campaign[1] + 1)
        )
        
        # Generate floors
        floors = []
        latent_events = []
        memory_targets = []
        teacher_options = []
        
        current_latent = None
        for floor_idx in range(floors_in_campaign):
            floor_id = f"{campaign_id}#{floor_idx}"
            
            # Determine latent reuse/shift
            if floor_idx == 0 or np.random.random() < self.latent_shift_prob:
                # New latent
                current_latent = self._generate_latent(template)
                latent_events.append({"floor_idx": floor_idx, "type": "switch"})
            else:
                # Check for reuse
                if np.random.random() < self.latent_reuse_prob:
                    latent_events.append({"floor_idx": floor_idx, "type": "reuse"})
            
            # Generate puzzles for this floor
            num_puzzles = np.random.choice(self.puzzles_per_floor)
            puzzles = []
            for puzzle_idx in range(num_puzzles):
                puzzle_id = f"{floor_id}_puzzle_{puzzle_idx}"
                state_ir, goal_ir = self._generate_puzzle(template, current_latent)
                puzzles.append({
                    "puzzle_id": puzzle_id,
                    "state_ir": state_ir,
                    "goal_ir": goal_ir
                })
            
            floor_data = {
                "floor_id": floor_id,
                "latent_true": current_latent,
                "puzzles": puzzles
            }
            floors.append(floor_data)
            
            # Generate memory targets
            if floor_idx > 0:  # Memory targets start from second floor
                memory_target = self._generate_memory_target(template, current_latent, floor_idx)
                memory_targets.append(memory_target)
        
        # Generate teacher options if optionize is enabled
        if self.optionize:
            teacher_options = self._generate_teacher_options(template, floors)
        
        # Select noise regime
        noise_regime = np.random.choice(
            list(self.noise_mix.keys()),
            p=list(self.noise_mix.values())
        )
        
        # Budget allocation
        budget = {
            "dt_ms": 4000,
            "dollars": 0.02
        }
        
        campaign_record = {
            "campaign_id": campaign_id,
            "template": template,
            "seed": self.seed,
            "floors": floors,
            "latent_events": latent_events,
            "memory_targets": memory_targets,
            "teacher": {
                "options": teacher_options
            },
            "noise_regime": noise_regime,
            "budget": budget
        }
        
        return campaign_record
    
    def _generate_latent(self, template: str) -> Dict[str, Any]:
        """Generate a latent structure based on template type."""
        latent_types = {
            "numeric": ["real", "categorical"],
            "symbolic": ["categorical", "pair"],
            "blocks": ["pair", "categorical"],
            "combo": ["real", "categorical", "pair"]
        }
        
        latent_type = np.random.choice(latent_types.get(template, ["categorical"]))
        
        if latent_type == "real":
            value = np.random.normal(0, 1)
        elif latent_type == "categorical":
            categories = ["A", "B", "C", "D", "E"]
            value = np.random.choice(categories)
        elif latent_type == "pair":
            value = [np.random.randint(1, 10), np.random.randint(1, 10)]
        else:
            value = "default"
        
        return {
            "type": latent_type,
            "value": value
        }
    
    def _generate_puzzle(self, template: str, latent: Dict[str, Any]) -> tuple:
        """Generate puzzle state and goal based on template and latent."""
        # Simplified puzzle generation for the schema
        if template == "numeric":
            state_ir = f"(state (number {np.random.randint(1, 100)}))"
            goal_ir = f"(goal (target {np.random.randint(1, 100)}))"
        elif template == "symbolic":
            symbols = ["alpha", "beta", "gamma", "delta"]
            state_ir = f"(state (symbol {np.random.choice(symbols)}))"
            goal_ir = f"(goal (match {np.random.choice(symbols)}))"
        elif template == "blocks":
            blocks = ["red", "blue", "green", "yellow"]
            state_ir = f"(state (blocks {np.random.choice(blocks)} {np.random.choice(blocks)}))"
            goal_ir = f"(goal (stack {np.random.choice(blocks)}))"
        else:  # combo
            state_ir = f"(state (mixed {np.random.randint(1, 10)} {np.random.choice(['x', 'y', 'z'])}))"
            goal_ir = f"(goal (solve {np.random.randint(1, 10)}))"
        
        return state_ir, goal_ir
    
    def _generate_memory_target(self, template: str, latent: Dict[str, Any], floor_idx: int) -> Dict[str, Any]:
        """Generate memory target for content-addressable retrieval."""
        import hashlib
        
        # Create hash key based on latent and template
        key_data = f"{template}_{latent['type']}_{str(latent['value'])}_{floor_idx}"
        key_hash = hashlib.md5(key_data.encode()).hexdigest()[:16]
        
        # Generate summary statistics
        entropy_val = np.random.exponential(0.1)  # Low entropy for good latents
        topgap_val = np.random.beta(2, 1)  # High topgap for confident latents
        
        return {
            "key": key_hash,
            "summary": {
                "z_stats": {
                    "entropy": entropy_val,
                    "topgap": topgap_val
                },
                "domain": template
            }
        }
    
    def _generate_teacher_options(self, template: str, floors: List[Dict]) -> List[Dict[str, Any]]:
        """Generate teacher options with ROI calculations."""
        options = []
        
        # Define option types based on template
        option_types = {
            "numeric": ["probe_numeric_then_act"],
            "symbolic": ["clarify_symbol_then_match"],
            "blocks": ["analyze_blocks_then_stack"],
            "combo": ["probe_mixed_then_solve"]
        }
        
        template_options = option_types.get(template, ["generic_probe_act"])
        
        for option_name in template_options[:2]:  # Limit to 2 options per campaign
            # Generate option trace
            trace = []
            option_len = min(np.random.randint(2, self.max_option_horizon + 1), 8)
            
            for step in range(option_len):
                if step < option_len - 1:
                    if template == "numeric":
                        action = f"(clarify (numeric-constraint {np.random.randint(1, 100)}))"
                    elif template == "symbolic":
                        action = f"(ask-oracle (symbol-meaning {np.random.choice(['alpha', 'beta'])}))"
                    else:
                        action = f"(probe (constraint-{step}))"
                else:
                    action = f"(act (execute-solution))"
                trace.append(action)
            
            # Calculate ROI (simplified)
            roi_drisk_ms = max(0.01, np.random.exponential(0.05))
            
            option = {
                "name": option_name,
                "len": option_len,
                "init": f"(and (template-is {template}) (uncertainty > 0.5))",
                "term": f"(or (solution-found) (timeout))",
                "trace": trace,
                "roi_drisk_ms": roi_drisk_ms
            }
            options.append(option)
        
        return options
    
    def generate_campaigns(self) -> None:
        """Generate all campaigns and save to JSONL format."""
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        
        # Set up logging
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        
        logger.info(f"Starting V8 campaign generation: {self.campaigns} campaigns")
        
        campaigns_per_template = self.campaigns // len(self.templates)
        
        output_file = os.path.join(self.output_dir, "campaigns.jsonl")
        
        with open(output_file, 'w') as f:
            total_campaigns = 0
            
            for template in self.templates:
                logger.info(f"Generating {campaigns_per_template} campaigns for template: {template}")
                
                for i in range(campaigns_per_template):
                    campaign_record = self.generate_campaign_record(template)
                    
                    # Write to JSONL
                    f.write(json.dumps(campaign_record) + '\n')
                    total_campaigns += 1
                    
                    if (i + 1) % 10 == 0:
                        logger.info(f"Generated {i + 1}/{campaigns_per_template} campaigns for {template}")
        
        logger.info(f"Campaign generation complete: {total_campaigns} campaigns saved to {output_file}")
        
        # Validate against data gates
        self._validate_data_gates(output_file)
    
    def _validate_data_gates(self, output_file: str) -> None:
        """Validate generated data against TODO.md data gates."""
        logger.info("Validating data gates...")
        
        campaigns_by_template = {template: 0 for template in self.templates}
        memory_targets = set()
        option_count = 0
        invalid_options = 0
        
        with open(output_file, 'r') as f:
            for line in f:
                campaign = json.loads(line)
                
                # Count campaigns per template
                campaigns_by_template[campaign['template']] += 1
                
                # Collect memory targets
                for target in campaign.get('memory_targets', []):
                    memory_targets.add(target['key'])
                
                # Validate options
                for option in campaign.get('teacher', {}).get('options', []):
                    option_count += 1
                    if option.get('roi_drisk_ms', 0) <= 0:
                        invalid_options += 1
        
        # Check gates
        total_campaigns = sum(campaigns_by_template.values())
        min_per_template = min(campaigns_by_template.values())
        
        gates_passed = True
        
        if total_campaigns < 400:
            logger.error(f"GATE FAIL: Total campaigns {total_campaigns} < 400")
            gates_passed = False
        
        if min_per_template < 80:
            logger.error(f"GATE FAIL: Minimum per template {min_per_template} < 80")
            gates_passed = False
        
        if len(memory_targets) < 120:
            logger.error(f"GATE FAIL: Unique memory targets {len(memory_targets)} < 120")
            gates_passed = False
        
        if invalid_options > 0:
            logger.error(f"GATE FAIL: {invalid_options} options with roi_drisk_ms <= 0")
            gates_passed = False
        
        if gates_passed:
            logger.info("All data gates PASSED")
        else:
            logger.error("Some data gates FAILED")
            raise ValueError("Data generation failed validation gates")


def main():
    parser = argparse.ArgumentParser(description='Generate V8 campaign data')
    parser.add_argument('--config', required=True, help='Configuration file path')
    args = parser.parse_args()
    
    generator = V8CampaignGenerator(args.config)
    generator.generate_campaigns()

if __name__ == "__main__":
    main()