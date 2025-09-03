#!/usr/bin/env python3
"""
V9 L32 Matrix Generator

Creates L32 orthogonal array experimental design for V9 CRM evaluation.
Generates individual config files for each experimental cell.

Usage:
    python scripts/v9_make_matrix.py --config configs/v9_L32.yaml
"""

import yaml
import json
import os
import argparse
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple


class L32MatrixGenerator:
    """Generate L32 orthogonal experimental matrix for V9 CRM."""
    
    def __init__(self, config_path: str):
        """
        Initialize matrix generator.
        
        Args:
            config_path: Path to L32 configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.factors = self.config['factors']
        self.factor_values = self.config['factor_values']
        self.l32_matrix = self.config['l32_matrix']
        self.base_config = self.config['base_config']
        
        # Set global seed
        global_seed = self.config['design']['seed']
        random.seed(global_seed)
        
        print(f"Loaded L32 configuration: {len(self.l32_matrix)} cells")
        print(f"Global seed: {global_seed}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load L32 configuration from YAML file."""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def generate_matrix(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Generate L32 experimental matrix.
        
        Returns:
            Tuple of (cell_configs, metadata)
        """
        cells = []
        seeds = {}
        
        for cell_id, factor_levels in enumerate(self.l32_matrix, 1):
            cell_config = self._create_cell_config(cell_id, factor_levels)
            cells.append(cell_config)
            
            # Generate unique seed for this cell
            cell_seed = random.randint(1000, 999999)
            seeds[f"cell_{cell_id:02d}"] = cell_seed
            cell_config['experiment']['seed'] = cell_seed
        
        metadata = {
            'design': self.config['design'],
            'generation_timestamp': self._get_timestamp(),
            'total_cells': len(cells),
            'factors': list(self.factors.keys()),
            'seeds': seeds
        }
        
        return cells, metadata
    
    def _create_cell_config(self, cell_id: int, factor_levels: List[int]) -> Dict[str, Any]:
        """Create configuration for a single experimental cell."""
        
        # Start with base config
        cell_config = self._deep_copy_dict(self.base_config)
        
        # Add experiment metadata
        cell_config['experiment'] = {
            'cell_id': cell_id,
            'design': 'L32_orthogonal',
            'factor_levels': factor_levels,
            'description': f"V9 CRM L32 Cell {cell_id:02d}"
        }
        
        # Apply factor settings
        factor_names = list(self.factors.keys())
        for i, (factor_name, level_index) in enumerate(zip(factor_names, factor_levels)):
            factor_info = self.factors[factor_name]
            factor_levels_list = factor_info['levels']
            
            if level_index >= len(factor_levels_list):
                raise ValueError(f"Level index {level_index} out of range for factor {factor_name}")
            
            # Get the actual value for this level
            level_key = factor_levels_list[level_index]
            actual_value = self.factor_values[factor_name][level_key]
            
            # Apply the factor setting to config
            self._apply_factor_setting(cell_config, factor_name, actual_value, level_key)
            
            # Store in experiment metadata
            cell_config['experiment'][factor_name] = {
                'level_index': level_index,
                'level_key': level_key,
                'value': actual_value
            }
        
        return cell_config
    
    def _apply_factor_setting(self, config: Dict[str, Any], factor_name: str, value: Any, level_key: str):
        """Apply a factor setting to the configuration."""
        
        if factor_name == 'collapse_threshold':
            config['collapse_threshold'] = value
            
        elif factor_name == 'granularity':
            config['collapse_granularity'] = value
            
        elif factor_name == 'summary_type':
            config['summary_policy'] = value
            
        elif factor_name == 'indexing':
            config['indexing_strategy'] = value
            if value == 'none':
                config['indexing_enabled'] = False
            else:
                config['indexing_enabled'] = True
                config['index_type'] = value
                
        elif factor_name == 'expand_trigger':
            config['expand_trigger'] = value
            if value == 'voi_threshold':
                config['expand_threshold'] = config.get('expand_threshold_base', 0.3)
            else:  # pressure_and_voi
                config['expand_threshold'] = config.get('expand_threshold_base', 0.3) / 2
                config['pressure_and_voi_enabled'] = True
                
        elif factor_name == 'gc_cadence':
            config['gc_policy'] = value
            
        elif factor_name == 'cred_model':
            config['credibility_model'] = value
            
        elif factor_name == 'c_m':
            config['c_m'] = value  # Memory cost weight
            
        else:
            # Generic factor application
            config[factor_name] = value
    
    def _deep_copy_dict(self, d: Dict[str, Any]) -> Dict[str, Any]:
        """Deep copy dictionary with proper handling of nested structures."""
        return json.loads(json.dumps(d))
    
    def _get_timestamp(self) -> str:
        """Get current timestamp string."""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def save_matrix(self, output_dir: str) -> Dict[str, str]:
        """
        Save generated matrix to files.
        
        Args:
            output_dir: Output directory for matrix files
            
        Returns:
            Dictionary of saved file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate matrix
        cells, metadata = self.generate_matrix()
        
        # Save paths
        cells_file = os.path.join(output_dir, "cells.json")
        seeds_file = os.path.join(output_dir, "seeds.json")
        metadata_file = os.path.join(output_dir, "metadata.json")
        
        # Create cell config directory
        config_dir = os.path.join(output_dir, "configs")
        os.makedirs(config_dir, exist_ok=True)
        
        # Save cells.json (summary)
        cells_summary = []
        for cell in cells:
            summary = {
                'cell_id': cell['experiment']['cell_id'],
                'seed': cell['experiment']['seed'],
                'config_file': f"cell_{cell['experiment']['cell_id']:02d}.yaml",
                'factors': {name: cell['experiment'][name] for name in self.factors.keys()}
            }
            cells_summary.append(summary)
        
        with open(cells_file, 'w') as f:
            json.dump(cells_summary, f, indent=2)
        
        # Save seeds.json
        with open(seeds_file, 'w') as f:
            json.dump(metadata['seeds'], f, indent=2)
        
        # Save metadata.json
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save individual cell configs
        saved_configs = []
        for cell in cells:
            cell_id = cell['experiment']['cell_id']
            config_file = os.path.join(config_dir, f"cell_{cell_id:02d}.yaml")
            
            with open(config_file, 'w') as f:
                yaml.dump(cell, f, default_flow_style=False, sort_keys=False)
            
            saved_configs.append(config_file)
        
        print(f"Generated {len(cells)} cell configurations")
        print(f"Saved to: {output_dir}")
        print(f"  - cells.json: {len(cells_summary)} cell summaries")
        print(f"  - seeds.json: {len(metadata['seeds'])} seeds")
        print(f"  - configs/: {len(saved_configs)} individual config files")
        
        return {
            'cells_file': cells_file,
            'seeds_file': seeds_file,
            'metadata_file': metadata_file,
            'config_dir': config_dir,
            'config_files': saved_configs
        }
    
    def validate_matrix(self) -> bool:
        """Validate the L32 matrix structure and constraints."""
        
        print("Validating L32 matrix...")
        
        # Check matrix dimensions
        if len(self.l32_matrix) != 32:
            print(f"ERROR: Expected 32 rows, got {len(self.l32_matrix)}")
            return False
        
        factor_count = len(self.factors)
        if any(len(row) != factor_count for row in self.l32_matrix):
            print(f"ERROR: All rows must have {factor_count} columns")
            return False
        
        # Check level indices are valid
        for i, row in enumerate(self.l32_matrix):
            for j, level_index in enumerate(row):
                factor_name = list(self.factors.keys())[j]
                max_levels = len(self.factors[factor_name]['levels'])
                
                if level_index >= max_levels:
                    print(f"ERROR: Row {i+1}, factor {factor_name}: level {level_index} >= {max_levels}")
                    return False
        
        # Check orthogonality (simplified check)
        # For L32, each factor level should appear roughly equally across cells
        for j, factor_name in enumerate(self.factors.keys()):
            level_counts = {}
            for row in self.l32_matrix:
                level = row[j]
                level_counts[level] = level_counts.get(level, 0) + 1
            
            expected_per_level = 32 // len(self.factors[factor_name]['levels'])
            for level, count in level_counts.items():
                if abs(count - expected_per_level) > 2:  # Allow small deviations
                    print(f"WARNING: Factor {factor_name} level {level} appears {count} times (expected ~{expected_per_level})")
        
        print("✅ Matrix validation passed")
        return True
    
    def print_matrix_summary(self):
        """Print summary of the experimental matrix."""
        print("\n" + "="*60)
        print("V9 CRM L32 EXPERIMENTAL MATRIX SUMMARY")
        print("="*60)
        
        print(f"Design: {self.config['design']['name']}")
        print(f"Total factor combinations: {self.config['design']['total_factors']}")
        print(f"L32 orthogonal subset: {self.config['design']['orthogonal_subset']} cells")
        print(f"Replications per cell: {self.config['design']['replications']}")
        
        print(f"\nFactors ({len(self.factors)}):")
        for name, info in self.factors.items():
            levels_str = ', '.join(map(str, info['levels']))
            print(f"  {name:18s}: {levels_str} ({info['description']})")
        
        print(f"\nSuccess Gates ({len(self.config['gates'])}):")
        for name, gate in self.config['gates'].items():
            print(f"  {name:20s}: {gate['metric']} {'≥' if 'threshold' in gate else ''}{gate.get('threshold', 'N/A')}")
        
        print(f"\nPrimary Metrics ({len(self.config['metrics']['primary'])}):")
        for metric in self.config['metrics']['primary']:
            print(f"  - {metric}")
        
        print("="*60)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Generate V9 L32 experimental matrix')
    parser.add_argument('--config', 
                       default='configs/v9_L32.yaml',
                       help='Path to L32 configuration file')
    parser.add_argument('--output-dir',
                       default='artifacts/v9_L32',
                       help='Output directory for matrix files')
    parser.add_argument('--validate-only',
                       action='store_true',
                       help='Only validate matrix, do not generate files')
    
    args = parser.parse_args()
    
    # Initialize generator
    try:
        generator = L32MatrixGenerator(args.config)
    except Exception as e:
        print(f"ERROR: Failed to load configuration: {e}")
        return 1
    
    # Print summary
    generator.print_matrix_summary()
    
    # Validate matrix
    if not generator.validate_matrix():
        print("ERROR: Matrix validation failed")
        return 1
    
    if args.validate_only:
        print("✅ Validation complete - matrix is valid")
        return 0
    
    # Generate and save matrix
    try:
        saved_files = generator.save_matrix(args.output_dir)
        print(f"\n✅ L32 matrix generated successfully")
        print(f"📁 Output directory: {args.output_dir}")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: Failed to generate matrix: {e}")
        return 1


if __name__ == '__main__':
    exit(main())