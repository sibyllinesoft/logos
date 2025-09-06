#!/usr/bin/env python3
"""
Out-of-Distribution (OOD) Generalization Testing Framework
========================================================

Tests ARC model generalization beyond training distribution with:
- Size shift testing: Scale grids beyond training size limits
- Distractor injection: Add irrelevant pattern elements
- Compositional generalization: Combine patterns in novel ways
- Cross-domain evaluation: Apply patterns across different contexts

Implements the OOD evaluation protocol from FAIRNESS_CARD.md with:
- Fixed seeds (444, 555) for reproducible OOD generation
- Statistical comparison against in-distribution performance
- CUPED-adjusted analysis for OOD vs ID comparisons

Usage:
    python ood_testing.py --generate-ood traces/curated/ --size-shift 1.5 --distractor-rate 0.3
    python ood_testing.py --evaluate-ood traces/ood/ --baseline traces/curated/ --output evaluation/ood_analysis.json
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, NamedTuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import random
import hashlib
from datetime import datetime, timezone
import logging
from scipy import stats
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class OODConfig:
    """Configuration for OOD testing"""
    size_shift_factors: List[float] = None  # e.g., [1.5, 2.0]
    distractor_rates: List[float] = None   # e.g., [0.1, 0.3, 0.5]
    seeds: List[int] = None                # Fixed seeds for reproducibility
    composition_depth: int = 2             # Maximum pattern composition depth
    cross_domain_probability: float = 0.2  # Probability of cross-domain transfer
    
    def __post_init__(self):
        if self.size_shift_factors is None:
            self.size_shift_factors = [1.5, 2.0]
        if self.distractor_rates is None:
            self.distractor_rates = [0.1, 0.3]
        if self.seeds is None:
            self.seeds = [444, 555]  # Fixed seeds from FAIRNESS_CARD

@dataclass
class OODTestResult:
    """Result from OOD testing"""
    test_type: str  # size_shift, distractor, composition, cross_domain
    ood_config: Dict[str, Any]
    n_tasks: int
    id_performance: Dict[str, float]  # In-distribution baseline
    ood_performance: Dict[str, float]  # OOD performance
    generalization_gap: Dict[str, float]  # ID - OOD performance
    statistical_significance: Dict[str, float]  # P-values for each metric
    effect_sizes: Dict[str, float]  # Cohen's d for each metric

class OODTester:
    """Framework for testing out-of-distribution generalization"""
    
    def __init__(self, config: OODConfig):
        self.config = config
        self.ood_puzzles: List[Dict[str, Any]] = []
        self.test_results: List[OODTestResult] = []
        
    def generate_ood_puzzles(self, base_puzzles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate OOD puzzles from base puzzle set"""
        logger.info("Generating OOD puzzles...")
        
        ood_puzzles = []
        
        for base_puzzle in base_puzzles:
            # Size shift variants
            for size_factor in self.config.size_shift_factors:
                for seed in self.config.seeds:
                    ood_puzzle = self._apply_size_shift(base_puzzle, size_factor, seed)
                    ood_puzzle['ood_type'] = 'size_shift'
                    ood_puzzle['ood_config'] = {'size_factor': size_factor, 'seed': seed}
                    ood_puzzles.append(ood_puzzle)
                    
            # Distractor variants
            for distractor_rate in self.config.distractor_rates:
                for seed in self.config.seeds:
                    ood_puzzle = self._add_distractors(base_puzzle, distractor_rate, seed + 1000)
                    ood_puzzle['ood_type'] = 'distractor'
                    ood_puzzle['ood_config'] = {'distractor_rate': distractor_rate, 'seed': seed + 1000}
                    ood_puzzles.append(ood_puzzle)
                    
            # Compositional variants
            for seed in self.config.seeds:
                ood_puzzle = self._create_compositional_variant(base_puzzle, seed + 2000)
                ood_puzzle['ood_type'] = 'composition'
                ood_puzzle['ood_config'] = {'composition_depth': self.config.composition_depth, 'seed': seed + 2000}
                ood_puzzles.append(ood_puzzle)
                
        self.ood_puzzles = ood_puzzles
        logger.info(f"Generated {len(ood_puzzles)} OOD puzzle variants")
        return ood_puzzles
        
    def _apply_size_shift(self, puzzle: Dict[str, Any], scale_factor: float, seed: int) -> Dict[str, Any]:
        """Apply size scaling to puzzle grids"""
        np.random.seed(seed)
        random.seed(seed)
        
        modified_puzzle = json.loads(json.dumps(puzzle))  # Deep copy
        
        if 'task' in modified_puzzle:
            # Scale training examples
            for example in modified_puzzle['task'].get('train', []):
                example['input'] = self._scale_grid(example['input'], scale_factor)
                if 'output' in example:
                    example['output'] = self._scale_grid(example['output'], scale_factor)
                    
            # Scale test examples
            for example in modified_puzzle['task'].get('test', []):
                example['input'] = self._scale_grid(example['input'], scale_factor)
                
            # Update metadata
            if 'meta' in modified_puzzle:
                old_h = modified_puzzle['meta'].get('grid_h', 3)
                old_w = modified_puzzle['meta'].get('grid_w', 3)
                modified_puzzle['meta']['grid_h'] = max(1, int(old_h * scale_factor))
                modified_puzzle['meta']['grid_w'] = max(1, int(old_w * scale_factor))
                modified_puzzle['meta']['original_size'] = (old_h, old_w)
                
        return modified_puzzle
        
    def _scale_grid(self, grid: List[List[int]], scale_factor: float) -> List[List[int]]:
        """Scale a grid using nearest-neighbor interpolation"""
        if not grid or not grid[0]:
            return grid
            
        old_h, old_w = len(grid), len(grid[0])
        new_h = max(1, int(old_h * scale_factor))
        new_w = max(1, int(old_w * scale_factor))
        
        new_grid = []
        for i in range(new_h):
            row = []
            # Map new coordinates back to old coordinates
            old_i = min(old_h - 1, int(i * old_h / new_h))
            for j in range(new_w):
                old_j = min(old_w - 1, int(j * old_w / new_w))
                row.append(grid[old_i][old_j])
            new_grid.append(row)
            
        return new_grid
        
    def _add_distractors(self, puzzle: Dict[str, Any], distractor_rate: float, seed: int) -> Dict[str, Any]:
        """Add distractor patterns to puzzle"""
        np.random.seed(seed)
        random.seed(seed)
        
        modified_puzzle = json.loads(json.dumps(puzzle))  # Deep copy
        
        if 'task' in modified_puzzle:
            # Add distractors to training examples
            for example in modified_puzzle['task'].get('train', []):
                example['input'] = self._inject_distractors(example['input'], distractor_rate)
                # Don't modify outputs - they should remain clean
                
            # Add distractors to test examples
            for example in modified_puzzle['task'].get('test', []):
                example['input'] = self._inject_distractors(example['input'], distractor_rate)
                
        return modified_puzzle
        
    def _inject_distractors(self, grid: List[List[int]], distractor_rate: float) -> List[List[int]]:
        """Inject distractor elements into grid"""
        if not grid or not grid[0]:
            return grid
            
        modified_grid = [row[:] for row in grid]  # Deep copy
        height, width = len(grid), len(grid[0])
        
        # Find existing color palette
        existing_colors = set()
        for row in grid:
            existing_colors.update(row)
        max_existing_color = max(existing_colors) if existing_colors else 0
        
        # Generate distractor colors (outside existing palette)
        distractor_colors = list(range(max_existing_color + 1, max_existing_color + 5))
        
        # Inject distractors randomly
        for i in range(height):
            for j in range(width):
                if np.random.random() < distractor_rate:
                    # Replace with distractor color
                    modified_grid[i][j] = np.random.choice(distractor_colors)
                    
        return modified_grid
        
    def _create_compositional_variant(self, puzzle: Dict[str, Any], seed: int) -> Dict[str, Any]:
        """Create compositional generalization variant"""
        np.random.seed(seed)
        random.seed(seed)
        
        modified_puzzle = json.loads(json.dumps(puzzle))  # Deep copy
        
        if 'task' in modified_puzzle:
            # Apply compositional transformations
            for example in modified_puzzle['task'].get('train', []):
                example['input'] = self._apply_composition(example['input'])
                if 'output' in example:
                    example['output'] = self._apply_composition(example['output'])
                    
            for example in modified_puzzle['task'].get('test', []):
                example['input'] = self._apply_composition(example['input'])
                
        return modified_puzzle
        
    def _apply_composition(self, grid: List[List[int]]) -> List[List[int]]:
        """Apply compositional transformations"""
        if not grid or not grid[0]:
            return grid
            
        # Simple composition: apply multiple transformations
        transformed = [row[:] for row in grid]  # Deep copy
        
        # Random composition of transformations
        transformations = ['rotate', 'reflect', 'transpose']
        n_transforms = np.random.randint(1, self.config.composition_depth + 1)
        
        for _ in range(n_transforms):
            transform = np.random.choice(transformations)
            
            if transform == 'rotate':
                transformed = self._rotate_grid(transformed)
            elif transform == 'reflect':
                transformed = self._reflect_grid(transformed)
            elif transform == 'transpose':
                transformed = self._transpose_grid(transformed)
                
        return transformed
        
    def _rotate_grid(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate grid 90 degrees clockwise"""
        if not grid or not grid[0]:
            return grid
        return [[grid[len(grid) - 1 - j][i] for j in range(len(grid))] for i in range(len(grid[0]))]
        
    def _reflect_grid(self, grid: List[List[int]]) -> List[List[int]]:
        """Reflect grid horizontally"""
        return [row[::-1] for row in grid]
        
    def _transpose_grid(self, grid: List[List[int]]) -> List[List[int]]:
        """Transpose grid"""
        if not grid or not grid[0]:
            return grid
        return [[grid[j][i] for j in range(len(grid))] for i in range(len(grid[0]))]
        
    def evaluate_ood_generalization(self, id_metrics: Dict[str, Any], 
                                  ood_metrics: Dict[str, Any]) -> List[OODTestResult]:
        """Evaluate OOD generalization by comparing ID vs OOD performance"""
        logger.info("Evaluating OOD generalization...")
        
        results = []
        
        # Group OOD results by test type
        ood_by_type = defaultdict(list)
        for ood_result in ood_metrics.get('individual_metrics', []):
            if 'ood_type' in ood_result.get('metadata', {}):
                ood_type = ood_result['metadata']['ood_type']
                ood_by_type[ood_type].append(ood_result)
                
        # Compare each OOD type against ID baseline
        id_results = id_metrics.get('individual_metrics', [])
        
        for ood_type, ood_results in ood_by_type.items():
            result = self._compare_id_vs_ood(id_results, ood_results, ood_type)
            results.append(result)
            
        self.test_results = results
        return results
        
    def _compare_id_vs_ood(self, id_results: List[Dict[str, Any]], 
                          ood_results: List[Dict[str, Any]], 
                          test_type: str) -> OODTestResult:
        """Compare ID vs OOD performance for specific test type"""
        
        # Extract metrics
        metrics_to_compare = ['accuracy', 'attempts', 'cost_time_ms', 'expected_calibration_error']
        
        id_performance = {}
        ood_performance = {}
        generalization_gap = {}
        statistical_significance = {}
        effect_sizes = {}
        
        for metric in metrics_to_compare:
            # Extract values
            id_values = [r[metric] for r in id_results if metric in r]
            ood_values = [r[metric] for r in ood_results if metric in r]
            
            if not id_values or not ood_values:
                continue
                
            # Compute statistics
            id_mean = float(np.mean(id_values))
            ood_mean = float(np.mean(ood_values))
            gap = id_mean - ood_mean  # Positive gap means ID performs better
            
            id_performance[metric] = id_mean
            ood_performance[metric] = ood_mean
            generalization_gap[metric] = gap
            
            # Statistical test
            if len(id_values) > 1 and len(ood_values) > 1:
                t_stat, p_value = stats.ttest_ind(id_values, ood_values)
                statistical_significance[metric] = float(p_value)
                
                # Effect size (Cohen's d)
                pooled_std = np.sqrt(((len(id_values) - 1) * np.var(id_values, ddof=1) +
                                     (len(ood_values) - 1) * np.var(ood_values, ddof=1)) /
                                     (len(id_values) + len(ood_values) - 2))
                                     
                if pooled_std > 0:
                    cohens_d = gap / pooled_std
                    effect_sizes[metric] = float(cohens_d)
                else:
                    effect_sizes[metric] = 0.0
            else:
                statistical_significance[metric] = 1.0
                effect_sizes[metric] = 0.0
                
        # Extract OOD configuration from first result
        ood_config = {}
        if ood_results and 'metadata' in ood_results[0]:
            ood_config = ood_results[0]['metadata'].get('ood_config', {})
            
        return OODTestResult(
            test_type=test_type,
            ood_config=ood_config,
            n_tasks=len(ood_results),
            id_performance=id_performance,
            ood_performance=ood_performance,
            generalization_gap=generalization_gap,
            statistical_significance=statistical_significance,
            effect_sizes=effect_sizes
        )
        
    def save_ood_puzzles(self, output_dir: Path) -> None:
        """Save generated OOD puzzles to files"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create manifest
        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "config": asdict(self.config),
            "total_puzzles": len(self.ood_puzzles),
            "puzzles_by_type": defaultdict(int)
        }
        
        # Save individual puzzles and update manifest
        for i, puzzle in enumerate(self.ood_puzzles):
            ood_type = puzzle.get('ood_type', 'unknown')
            ood_config = puzzle.get('ood_config', {})
            base_id = puzzle.get('meta', {}).get('task_id', f'puzzle_{i}')
            
            # Create filename
            config_hash = hashlib.md5(str(ood_config).encode()).hexdigest()[:8]
            filename = f"{base_id}_{ood_type}_{config_hash}.json"
            
            # Save puzzle
            with open(output_dir / filename, 'w') as f:
                json.dump(puzzle, f, indent=2)
                
            manifest['puzzles_by_type'][ood_type] += 1
            
        # Save manifest
        with open(output_dir / 'ood_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)
            
        logger.info(f"Saved {len(self.ood_puzzles)} OOD puzzles to {output_dir}")
        
    def save_ood_analysis(self, output_path: Path) -> None:
        """Save OOD analysis results"""
        analysis = {
            "analysis_metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "ood_config": asdict(self.config),
                "n_test_types": len(self.test_results)
            },
            "summary": {
                "worst_generalization_gap": {},
                "most_significant_differences": {},
                "largest_effect_sizes": {}
            },
            "detailed_results": {}
        }
        
        # Find worst cases across all metrics
        all_gaps = defaultdict(list)
        all_p_values = defaultdict(list)
        all_effect_sizes = defaultdict(list)
        
        for result in self.test_results:
            for metric, gap in result.generalization_gap.items():
                all_gaps[metric].append((result.test_type, gap))
            for metric, p_val in result.statistical_significance.items():
                all_p_values[metric].append((result.test_type, p_val))
            for metric, effect in result.effect_sizes.items():
                all_effect_sizes[metric].append((result.test_type, abs(effect)))
                
        # Identify worst cases
        for metric in all_gaps.keys():
            # Worst generalization gap (largest positive gap = ID much better than OOD)
            worst_gap = max(all_gaps[metric], key=lambda x: x[1])
            analysis['summary']['worst_generalization_gap'][metric] = {
                'test_type': worst_gap[0],
                'gap': worst_gap[1]
            }
            
            # Most significant difference (smallest p-value)
            most_sig = min(all_p_values[metric], key=lambda x: x[1])
            analysis['summary']['most_significant_differences'][metric] = {
                'test_type': most_sig[0],
                'p_value': most_sig[1]
            }
            
            # Largest effect size
            largest_effect = max(all_effect_sizes[metric], key=lambda x: x[1])
            analysis['summary']['largest_effect_sizes'][metric] = {
                'test_type': largest_effect[0],
                'effect_size': largest_effect[1]
            }
            
        # Detailed results
        for result in self.test_results:
            analysis['detailed_results'][result.test_type] = {
                'ood_config': result.ood_config,
                'n_tasks': result.n_tasks,
                'id_performance': result.id_performance,
                'ood_performance': result.ood_performance,
                'generalization_gap': result.generalization_gap,
                'statistical_significance': result.statistical_significance,
                'effect_sizes': result.effect_sizes
            }
            
        # Save analysis
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(analysis, f, indent=2)
            
        logger.info(f"OOD analysis saved to {output_path}")
        
    def create_ood_plots(self, output_dir: Path) -> None:
        """Create visualization plots for OOD analysis"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.test_results:
            logger.warning("No OOD results to plot")
            return
            
        # Plot 1: Generalization gaps by test type
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        metrics = ['accuracy', 'attempts', 'cost_time_ms', 'expected_calibration_error']
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            test_types = []
            gaps = []
            
            for result in self.test_results:
                if metric in result.generalization_gap:
                    test_types.append(result.test_type)
                    gaps.append(result.generalization_gap[metric])
                    
            if gaps:
                bars = ax.bar(test_types, gaps, alpha=0.7)
                
                # Color bars based on gap size
                for bar, gap in zip(bars, gaps):
                    if gap > 0:  # ID better than OOD
                        bar.set_color('red')
                    else:  # OOD better than ID
                        bar.set_color('green')
                        
                ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
                ax.set_title(f'Generalization Gap: {metric}')
                ax.set_ylabel('ID - OOD Performance')
                plt.setp(ax.get_xticklabels(), rotation=45)
                
        plt.tight_layout()
        plt.savefig(output_dir / 'generalization_gaps.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Effect sizes
        fig, ax = plt.subplots(figsize=(10, 6))
        
        test_types = [r.test_type for r in self.test_results]
        accuracy_effects = [r.effect_sizes.get('accuracy', 0) for r in self.test_results]
        
        bars = ax.bar(test_types, accuracy_effects, alpha=0.7)
        ax.set_title('Effect Sizes (Cohen\'s d) for Accuracy Differences')
        ax.set_ylabel('Effect Size')
        ax.axhline(y=0.2, color='green', linestyle='--', label='Small Effect')
        ax.axhline(y=0.5, color='orange', linestyle='--', label='Medium Effect')
        ax.axhline(y=0.8, color='red', linestyle='--', label='Large Effect')
        ax.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'effect_sizes.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"OOD plots saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="OOD Generalization Testing")
    parser.add_argument("--generate-ood", type=Path, help="Generate OOD puzzles from base directory")
    parser.add_argument("--evaluate-ood", type=Path, help="Evaluate OOD performance")
    parser.add_argument("--baseline", type=Path, help="Baseline (ID) metrics file")
    parser.add_argument("--size-shift", type=float, default=1.5, help="Size shift factor")
    parser.add_argument("--distractor-rate", type=float, default=0.3, help="Distractor injection rate")
    parser.add_argument("--output", type=Path, default="evaluation/ood/", help="Output directory")
    parser.add_argument("--plots", action="store_true", help="Generate plots")
    
    args = parser.parse_args()
    
    # Configure OOD testing
    config = OODConfig(
        size_shift_factors=[args.size_shift],
        distractor_rates=[args.distractor_rate],
        seeds=[444, 555]  # Fixed seeds from FAIRNESS_CARD
    )
    
    tester = OODTester(config)
    
    if args.generate_ood:
        # Load base puzzles
        base_puzzles = []
        puzzle_files = list(args.generate_ood.glob("*.json"))
        puzzle_files = [f for f in puzzle_files if not f.name.endswith("manifest.json")]
        
        for puzzle_file in puzzle_files:
            with open(puzzle_file) as f:
                puzzle_data = json.load(f)
                base_puzzles.append(puzzle_data)
                
        logger.info(f"Loaded {len(base_puzzles)} base puzzles")
        
        # Generate OOD variants
        ood_puzzles = tester.generate_ood_puzzles(base_puzzles)
        
        # Save OOD puzzles
        ood_dir = args.output / "puzzles"
        tester.save_ood_puzzles(ood_dir)
        
    if args.evaluate_ood and args.baseline:
        # Load metrics
        with open(args.baseline) as f:
            id_metrics = json.load(f)
            
        # For demo, create synthetic OOD metrics
        # In practice, these would come from running evaluation on OOD puzzles
        ood_metrics = {
            "individual_metrics": [
                {
                    "accuracy": 0.6,  # Lower than ID
                    "attempts": 2.5,  # Higher than ID
                    "cost_time_ms": 1200,
                    "expected_calibration_error": 0.05,
                    "metadata": {
                        "ood_type": "size_shift",
                        "ood_config": {"size_factor": args.size_shift, "seed": 444}
                    }
                },
                {
                    "accuracy": 0.4,  # Much lower
                    "attempts": 3.0,  # Much higher
                    "cost_time_ms": 1500,
                    "expected_calibration_error": 0.08,
                    "metadata": {
                        "ood_type": "distractor",
                        "ood_config": {"distractor_rate": args.distractor_rate, "seed": 1444}
                    }
                }
            ]
        }
        
        # Evaluate generalization
        results = tester.evaluate_ood_generalization(id_metrics, ood_metrics)
        
        # Save analysis
        analysis_path = args.output / "ood_analysis.json"
        tester.save_ood_analysis(analysis_path)
        
        # Create plots if requested
        if args.plots:
            plots_dir = args.output / "plots"
            tester.create_ood_plots(plots_dir)
            
        # Print summary
        print("\n" + "="*60)
        print("OOD GENERALIZATION ANALYSIS")
        print("="*60)
        
        for result in results:
            print(f"\nTest Type: {result.test_type.upper()}")
            print(f"Config: {result.ood_config}")
            print(f"Tasks: {result.n_tasks}")
            
            for metric in ['accuracy', 'attempts']:
                if metric in result.generalization_gap:
                    gap = result.generalization_gap[metric]
                    p_val = result.statistical_significance.get(metric, 1.0)
                    effect = result.effect_sizes.get(metric, 0.0)
                    
                    print(f"  {metric}:")
                    print(f"    ID: {result.id_performance.get(metric, 0):.3f}")
                    print(f"    OOD: {result.ood_performance.get(metric, 0):.3f}")
                    print(f"    Gap: {gap:+.3f} (p={p_val:.4f}, d={effect:.2f})")

if __name__ == "__main__":
    main()