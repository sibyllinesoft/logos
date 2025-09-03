#!/usr/bin/env python3
"""
Golden Floor Generator Script

Generates golden floors with high latent separability for VOI head sanity checking
as specified in TODO.md Step D.1.
"""

import argparse
import json
import logging
import numpy as np
import os
from pathlib import Path
import yaml
from typing import Dict, Any, List


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Ensure log directory exists
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # File handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def generate_numeric_floor(floor_id: str, puzzles: int, multipliers: List[float], logger: logging.Logger) -> Dict[str, Any]:
    """Generate a numeric template floor with high separability."""
    logger.debug(f"Generating numeric floor {floor_id} with {puzzles} puzzles")
    
    # Use far apart multipliers for separability
    low_mult, high_mult = multipliers
    
    floor_data = {
        "floor_id": floor_id,
        "template": "numeric",
        "puzzles": [],
        "latent_params": {
            "multipliers": [low_mult, high_mult],
            "separability": "high"
        },
        "teacher_solution": {
            "probe_sequence": [],
            "expected_voi": 0.0
        }
    }
    
    for puzzle_idx in range(puzzles):
        # Generate puzzle with clear numeric patterns
        base_value = np.random.uniform(10, 100)
        puzzle = {
            "puzzle_id": f"{floor_id}_p{puzzle_idx}",
            "type": "numeric_estimation",
            "target_value": base_value * (low_mult if puzzle_idx < puzzles//2 else high_mult),
            "constraints": {
                "min_value": base_value * 0.5,
                "max_value": base_value * 2.0
            },
            "optimal_probe": {
                "type": "range_query",
                "voi_true": np.random.uniform(0.1, 0.8)
            }
        }
        floor_data["puzzles"].append(puzzle)
        floor_data["teacher_solution"]["expected_voi"] += puzzle["optimal_probe"]["voi_true"]
    
    # Average VOI across puzzles
    floor_data["teacher_solution"]["expected_voi"] /= puzzles
    
    return floor_data


def generate_symbolic_floor(floor_id: str, puzzles: int, hanoi_rules: List[str], logger: logging.Logger) -> Dict[str, Any]:
    """Generate a symbolic template floor with discriminative rules."""
    logger.debug(f"Generating symbolic floor {floor_id} with {puzzles} puzzles")
    
    floor_data = {
        "floor_id": floor_id,
        "template": "symbolic",
        "puzzles": [],
        "latent_params": {
            "hanoi_rules": hanoi_rules,
            "separability": "high"
        },
        "teacher_solution": {
            "probe_sequence": [],
            "expected_voi": 0.0
        }
    }
    
    for puzzle_idx in range(puzzles):
        # Generate Hanoi-like puzzle with discriminative first moves
        rule = hanoi_rules[puzzle_idx % len(hanoi_rules)]
        puzzle = {
            "puzzle_id": f"{floor_id}_p{puzzle_idx}",
            "type": "hanoi_symbolic",
            "rule": rule,
            "initial_state": f"config_{rule}_{puzzle_idx}",
            "optimal_probe": {
                "type": "first_move_query",
                "discriminative_rule": rule,
                "voi_true": np.random.uniform(0.2, 0.9)
            }
        }
        floor_data["puzzles"].append(puzzle)
        floor_data["teacher_solution"]["expected_voi"] += puzzle["optimal_probe"]["voi_true"]
    
    floor_data["teacher_solution"]["expected_voi"] /= puzzles
    
    return floor_data


def generate_blocks_floor(floor_id: str, puzzles: int, blocks_rules: List[str], logger: logging.Logger) -> Dict[str, Any]:
    """Generate a blocks template floor with clear constraints."""
    logger.debug(f"Generating blocks floor {floor_id} with {puzzles} puzzles")
    
    floor_data = {
        "floor_id": floor_id,
        "template": "blocks",
        "puzzles": [],
        "latent_params": {
            "blocks_rules": blocks_rules,
            "separability": "high"
        },
        "teacher_solution": {
            "probe_sequence": [],
            "expected_voi": 0.0
        }
    }
    
    for puzzle_idx in range(puzzles):
        # Generate blocks puzzle with clear rule violations
        rule = blocks_rules[puzzle_idx % len(blocks_rules)]
        puzzle = {
            "puzzle_id": f"{floor_id}_p{puzzle_idx}",
            "type": "blocks_world",
            "rule": rule,
            "initial_configuration": f"blocks_{rule}_{puzzle_idx}",
            "optimal_probe": {
                "type": "constraint_query",
                "checks_rule": rule,
                "voi_true": np.random.uniform(0.15, 0.7)
            }
        }
        floor_data["puzzles"].append(puzzle)
        floor_data["teacher_solution"]["expected_voi"] += puzzle["optimal_probe"]["voi_true"]
    
    floor_data["teacher_solution"]["expected_voi"] /= puzzles
    
    return floor_data


def generate_floors(config: Dict[str, Any], logger: logging.Logger) -> List[Dict[str, Any]]:
    """Generate all golden floors according to config."""
    floors = []
    floor_counter = 0
    
    np.random.seed(config['seed'])
    
    for template in config['templates']:
        floors_per_template = config['floors_per_template']
        puzzles_range = config['puzzles_per_floor']
        
        logger.info(f"Generating {floors_per_template} floors for template: {template}")
        
        for floor_idx in range(floors_per_template):
            floor_id = f"golden_{template}_{floor_idx:03d}"
            puzzles = np.random.randint(puzzles_range[0], puzzles_range[1] + 1)
            
            if template == "numeric":
                multipliers = config['latent_separability']['numeric_multiplier']
                floor_data = generate_numeric_floor(floor_id, puzzles, multipliers, logger)
            elif template == "symbolic":
                hanoi_rules = config['latent_separability']['hanoi_rules']
                floor_data = generate_symbolic_floor(floor_id, puzzles, hanoi_rules, logger)
            elif template == "blocks":
                blocks_rules = config['latent_separability']['blocks_rules']
                floor_data = generate_blocks_floor(floor_id, puzzles, blocks_rules, logger)
            else:
                logger.warning(f"Unknown template: {template}, skipping")
                continue
            
            floors.append(floor_data)
            floor_counter += 1
    
    logger.info(f"Generated {floor_counter} total golden floors")
    return floors


def save_floors(floors: List[Dict[str, Any]], output_dir: str, logger: logging.Logger):
    """Save floors to JSONL files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Group floors by template for separate files
    by_template = {}
    for floor in floors:
        template = floor['template']
        if template not in by_template:
            by_template[template] = []
        by_template[template].append(floor)
    
    total_saved = 0
    for template, template_floors in by_template.items():
        file_path = output_path / f"golden_{template}.jsonl"
        
        with open(file_path, 'w') as f:
            for floor in template_floors:
                f.write(json.dumps(floor) + '\n')
        
        logger.info(f"Saved {len(template_floors)} {template} floors to {file_path}")
        total_saved += len(template_floors)
    
    logger.info(f"Total floors saved: {total_saved}")


def main():
    parser = argparse.ArgumentParser(description="Generate golden floors for VOI head evaluation")
    parser.add_argument("--config", required=True, help="Configuration YAML file")
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    logger = setup_logging(config['outputs']['log_file'])
    logger.info("Starting golden floor generation")
    logger.info(f"Configuration: {json.dumps(config, indent=2)}")
    
    try:
        # Generate floors
        floors = generate_floors(config, logger)
        
        if not floors:
            logger.error("No floors generated")
            return 1
        
        # Save floors
        save_floors(floors, config['outputs']['dir'], logger)
        
        # Summary statistics
        by_template = {}
        total_puzzles = 0
        total_voi = 0.0
        
        for floor in floors:
            template = floor['template']
            if template not in by_template:
                by_template[template] = 0
            by_template[template] += 1
            total_puzzles += len(floor['puzzles'])
            total_voi += floor['teacher_solution']['expected_voi']
        
        avg_voi = total_voi / len(floors) if floors else 0.0
        
        logger.info("=== GENERATION SUMMARY ===")
        logger.info(f"Total floors: {len(floors)}")
        logger.info(f"Total puzzles: {total_puzzles}")
        logger.info(f"Average VOI per floor: {avg_voi:.4f}")
        logger.info("Floors by template:")
        for template, count in by_template.items():
            logger.info(f"  {template}: {count}")
        
        logger.info("Golden floor generation COMPLETE!")
        return 0
        
    except Exception as e:
        logger.error(f"Golden floor generation failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())