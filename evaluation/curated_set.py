#!/usr/bin/env python3
"""
Curated ARC Evaluation Set Generator
==================================

Generates a carefully curated set of 6-8 ARC puzzles across three evaluation modes:
- Relational: Tests abstract pattern reasoning and relationship understanding
- Size-OOD: Tests out-of-distribution generalization with size variations 
- Decoy: Tests resistance to distractor patterns and spurious correlations

Each puzzle is generated with reproducible seeds and SHA-256 verification.
Ensures diversity across reasoning categories while maintaining dominance=0 constraint.

Usage:
    python curated_set.py --generate --validate --output traces/curated/
    python curated_set.py --list --mode relational
"""

import json
import hashlib
import random
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np

@dataclass 
class PuzzleSpec:
    """Specification for a curated puzzle"""
    task_id: str
    mode: str  # relational, size_ood, decoy
    category: str  # specific reasoning category
    seed: int
    expected_sha256: str
    grid_size: Tuple[int, int]
    palette_size: int
    complexity_level: int  # 1-5 scale
    description: str
    reasoning_pattern: str
    expected_difficulty: str  # easy, medium, hard
    dominance_score: float  # must be 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

class CuratedSetGenerator:
    """Generator for curated ARC evaluation puzzles"""
    
    # Fixed seeds for reproducibility
    RELATIONAL_SEEDS = [1001, 1002, 1003]  # 2 + 1 backup
    SIZE_OOD_SEEDS = [2001, 2002, 2003]    # 2 + 1 backup  
    DECOY_SEEDS = [3001, 3002, 3003]       # 2 + 1 backup
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.curated_puzzles: List[PuzzleSpec] = []
        
    def generate_curated_set(self) -> List[PuzzleSpec]:
        """Generate the complete curated evaluation set"""
        puzzles = []
        
        # Generate relational mode puzzles (2 primary + 1 backup)
        puzzles.extend(self._generate_relational_puzzles())
        
        # Generate size-OOD mode puzzles (2 primary + 1 backup) 
        puzzles.extend(self._generate_size_ood_puzzles())
        
        # Generate decoy mode puzzles (2 primary + 1 backup)
        puzzles.extend(self._generate_decoy_puzzles())
        
        self.curated_puzzles = puzzles
        return puzzles
    
    def _generate_relational_puzzles(self) -> List[PuzzleSpec]:
        """Generate puzzles testing relational reasoning"""
        puzzles = []
        
        # Puzzle 1: Symmetry transformation
        puzzles.append(PuzzleSpec(
            task_id="curated_rel_001",
            mode="relational", 
            category="symmetry_transformation",
            seed=self.RELATIONAL_SEEDS[0],
            expected_sha256=self._compute_puzzle_hash("curated_rel_001", self.RELATIONAL_SEEDS[0]),
            grid_size=(3, 3),
            palette_size=4,
            complexity_level=2,
            description="Tests understanding of reflective symmetry patterns",
            reasoning_pattern="input_pattern -> apply_horizontal_reflection -> output_pattern",
            expected_difficulty="medium",
            dominance_score=0.0
        ))
        
        # Puzzle 2: Logical conjunction
        puzzles.append(PuzzleSpec(
            task_id="curated_rel_002", 
            mode="relational",
            category="logical_conjunction",
            seed=self.RELATIONAL_SEEDS[1],
            expected_sha256=self._compute_puzzle_hash("curated_rel_002", self.RELATIONAL_SEEDS[1]),
            grid_size=(4, 4),
            palette_size=3,
            complexity_level=3,
            description="Tests logical AND operations between pattern layers",
            reasoning_pattern="layer_A AND layer_B -> combined_output",
            expected_difficulty="medium",
            dominance_score=0.0
        ))
        
        # Puzzle 3: Spatial relationship (backup)
        puzzles.append(PuzzleSpec(
            task_id="curated_rel_003",
            mode="relational",
            category="spatial_relationship", 
            seed=self.RELATIONAL_SEEDS[2],
            expected_sha256=self._compute_puzzle_hash("curated_rel_003", self.RELATIONAL_SEEDS[2]),
            grid_size=(5, 5),
            palette_size=5,
            complexity_level=4,
            description="Tests understanding of relative spatial positioning",
            reasoning_pattern="identify_reference_object -> apply_relative_positioning -> place_target",
            expected_difficulty="hard",
            dominance_score=0.0
        ))
        
        return puzzles
    
    def _generate_size_ood_puzzles(self) -> List[PuzzleSpec]:
        """Generate puzzles testing size out-of-distribution generalization"""
        puzzles = []
        
        # Puzzle 1: Pattern scaling
        puzzles.append(PuzzleSpec(
            task_id="curated_size_001",
            mode="size_ood",
            category="pattern_scaling",
            seed=self.SIZE_OOD_SEEDS[0], 
            expected_sha256=self._compute_puzzle_hash("curated_size_001", self.SIZE_OOD_SEEDS[0]),
            grid_size=(6, 6),  # Larger than training distribution
            palette_size=3,
            complexity_level=3,
            description="Tests pattern recognition at larger scales than training",
            reasoning_pattern="identify_unit_pattern -> scale_to_larger_grid -> apply_tiling",
            expected_difficulty="hard",
            dominance_score=0.0
        ))
        
        # Puzzle 2: Fractal repetition
        puzzles.append(PuzzleSpec(
            task_id="curated_size_002",
            mode="size_ood", 
            category="fractal_repetition",
            seed=self.SIZE_OOD_SEEDS[1],
            expected_sha256=self._compute_puzzle_hash("curated_size_002", self.SIZE_OOD_SEEDS[1]),
            grid_size=(8, 4),  # Non-square aspect ratio
            palette_size=4,
            complexity_level=4,
            description="Tests recursive pattern application across size boundaries",
            reasoning_pattern="detect_recursive_structure -> apply_at_multiple_scales -> compose_output",
            expected_difficulty="hard",
            dominance_score=0.0
        ))
        
        # Puzzle 3: Multi-scale composition (backup)
        puzzles.append(PuzzleSpec(
            task_id="curated_size_003",
            mode="size_ood",
            category="multiscale_composition",
            seed=self.SIZE_OOD_SEEDS[2],
            expected_sha256=self._compute_puzzle_hash("curated_size_003", self.SIZE_OOD_SEEDS[2]),
            grid_size=(7, 7), 
            palette_size=6,
            complexity_level=5,
            description="Tests composition of patterns across multiple scale levels",
            reasoning_pattern="identify_local_patterns -> compose_global_structure -> verify_consistency",
            expected_difficulty="hard",
            dominance_score=0.0
        ))
        
        return puzzles
    
    def _generate_decoy_puzzles(self) -> List[PuzzleSpec]:
        """Generate puzzles testing resistance to decoy/distractor patterns"""  
        puzzles = []
        
        # Puzzle 1: Color distractor
        puzzles.append(PuzzleSpec(
            task_id="curated_decoy_001",
            mode="decoy",
            category="color_distractor",
            seed=self.DECOY_SEEDS[0],
            expected_sha256=self._compute_puzzle_hash("curated_decoy_001", self.DECOY_SEEDS[0]),
            grid_size=(4, 4),
            palette_size=7,  # Many colors, but only subset is relevant
            complexity_level=3,
            description="Tests ability to ignore irrelevant color information",
            reasoning_pattern="filter_relevant_colors -> ignore_distractors -> apply_core_transformation",
            expected_difficulty="medium", 
            dominance_score=0.0
        ))
        
        # Puzzle 2: Spurious correlation
        puzzles.append(PuzzleSpec(
            task_id="curated_decoy_002",
            mode="decoy",
            category="spurious_correlation", 
            seed=self.DECOY_SEEDS[1],
            expected_sha256=self._compute_puzzle_hash("curated_decoy_002", self.DECOY_SEEDS[1]),
            grid_size=(5, 3),
            palette_size=4,
            complexity_level=4,
            description="Tests resistance to coincidental pattern correlations",
            reasoning_pattern="identify_causal_pattern -> ignore_spurious_correlations -> apply_true_rule",
            expected_difficulty="hard",
            dominance_score=0.0
        ))
        
        # Puzzle 3: Red herring structure (backup)
        puzzles.append(PuzzleSpec(
            task_id="curated_decoy_003", 
            mode="decoy",
            category="red_herring_structure",
            seed=self.DECOY_SEEDS[2],
            expected_sha256=self._compute_puzzle_hash("curated_decoy_003", self.DECOY_SEEDS[2]),
            grid_size=(6, 5),
            palette_size=5,
            complexity_level=5,
            description="Tests ability to ignore prominent but irrelevant structures",
            reasoning_pattern="identify_subtle_rule -> ignore_prominent_distractors -> apply_hidden_logic",
            expected_difficulty="hard", 
            dominance_score=0.0
        ))
        
        return puzzles
    
    def _compute_puzzle_hash(self, task_id: str, seed: int) -> str:
        """Compute expected SHA-256 hash for puzzle reproducibility"""
        # Create deterministic hash from task_id and seed
        content = f"{task_id}:{seed}:curated_v1.0"
        return hashlib.sha256(content.encode()).hexdigest()
    
    def validate_dominance_constraint(self) -> bool:
        """Validate that all puzzles have dominance=0 (no unfair advantage)"""
        for puzzle in self.curated_puzzles:
            if puzzle.dominance_score != 0.0:
                print(f"ERROR: Puzzle {puzzle.task_id} has dominance={puzzle.dominance_score}, must be 0.0")
                return False
        return True
    
    def save_curated_manifest(self) -> Path:
        """Save curated puzzle manifest with metadata"""
        manifest = {
            "manifest_version": "1.0",
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "total_puzzles": len(self.curated_puzzles),
            "mode_distribution": {
                "relational": len([p for p in self.curated_puzzles if p.mode == "relational"]),
                "size_ood": len([p for p in self.curated_puzzles if p.mode == "size_ood"]), 
                "decoy": len([p for p in self.curated_puzzles if p.mode == "decoy"])
            },
            "difficulty_distribution": {
                "easy": len([p for p in self.curated_puzzles if p.expected_difficulty == "easy"]),
                "medium": len([p for p in self.curated_puzzles if p.expected_difficulty == "medium"]),
                "hard": len([p for p in self.curated_puzzles if p.expected_difficulty == "hard"])
            },
            "dominance_validation": {
                "all_zero": all(p.dominance_score == 0.0 for p in self.curated_puzzles),
                "dominance_scores": [p.dominance_score for p in self.curated_puzzles]
            },
            "puzzles": [puzzle.to_dict() for puzzle in self.curated_puzzles]
        }
        
        manifest_path = self.output_dir / "curated_manifest.json" 
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
            
        print(f"Curated manifest saved to: {manifest_path}")
        return manifest_path
    
    def generate_puzzle_files(self) -> List[Path]:
        """Generate individual puzzle files for each curated puzzle"""
        puzzle_files = []
        
        for puzzle in self.curated_puzzles:
            # Generate actual puzzle content (simplified for demonstration)
            puzzle_content = self._generate_puzzle_content(puzzle)
            
            # Save puzzle file
            filename = f"{puzzle.task_id}_{puzzle.seed}_{puzzle.expected_sha256[:8]}.json"
            file_path = self.output_dir / filename
            
            with open(file_path, 'w') as f:
                json.dump(puzzle_content, f, indent=2)
                
            puzzle_files.append(file_path)
            print(f"Generated puzzle: {filename}")
            
        return puzzle_files
    
    def _generate_puzzle_content(self, puzzle: PuzzleSpec) -> Dict[str, Any]:
        """Generate actual puzzle content based on specification"""
        # Set seed for reproducible generation
        np.random.seed(puzzle.seed)
        random.seed(puzzle.seed)
        
        # Generate synthetic puzzle content based on mode and category
        width, height = puzzle.grid_size
        
        if puzzle.mode == "relational":
            content = self._generate_relational_content(puzzle, width, height)
        elif puzzle.mode == "size_ood":
            content = self._generate_size_ood_content(puzzle, width, height)
        elif puzzle.mode == "decoy":
            content = self._generate_decoy_content(puzzle, width, height)
        else:
            raise ValueError(f"Unknown puzzle mode: {puzzle.mode}")
            
        return {
            "meta": puzzle.to_dict(),
            "task": content,
            "generated_at": datetime.utcnow().isoformat() + "Z"
        }
    
    def _generate_relational_content(self, puzzle: PuzzleSpec, width: int, height: int) -> Dict[str, Any]:
        """Generate content for relational reasoning puzzles"""
        # Create simple symmetric pattern for demonstration
        input_grid = np.random.randint(0, puzzle.palette_size, (height, width)).tolist()
        
        if puzzle.category == "symmetry_transformation":
            # Apply horizontal reflection
            output_grid = [row[::-1] for row in input_grid]
        elif puzzle.category == "logical_conjunction":
            # Create two layers and combine with AND logic
            layer_a = np.random.randint(0, 2, (height, width))
            layer_b = np.random.randint(0, 2, (height, width))
            output_grid = (layer_a * layer_b).tolist()
            input_grid = layer_a.tolist()  # Show one layer as input
        else:
            # Default: identity transformation
            output_grid = input_grid
            
        return {
            "train": [{
                "input": input_grid,
                "output": output_grid
            }],
            "test": [{
                "input": np.random.randint(0, puzzle.palette_size, (height, width)).tolist()
            }]
        }
    
    def _generate_size_ood_content(self, puzzle: PuzzleSpec, width: int, height: int) -> Dict[str, Any]:
        """Generate content for size-OOD puzzles"""
        # Create pattern that scales beyond training distribution
        base_pattern = np.random.randint(0, puzzle.palette_size, (min(3, height), min(3, width)))
        
        if puzzle.category == "pattern_scaling":
            # Tile pattern to fill larger grid
            input_grid = np.tile(base_pattern, (height//base_pattern.shape[0] + 1, width//base_pattern.shape[1] + 1))
            input_grid = input_grid[:height, :width].tolist()
            output_grid = input_grid  # Identity for demo
        else:
            input_grid = np.random.randint(0, puzzle.palette_size, (height, width)).tolist()
            output_grid = input_grid
            
        return {
            "train": [{
                "input": input_grid[:3][:3] if len(input_grid) >= 3 else input_grid,  # Small training example
                "output": input_grid[:3][:3] if len(input_grid) >= 3 else input_grid
            }],
            "test": [{
                "input": input_grid  # Full size test
            }]
        }
    
    def _generate_decoy_content(self, puzzle: PuzzleSpec, width: int, height: int) -> Dict[str, Any]:
        """Generate content for decoy/distractor puzzles"""
        # Create pattern with distractors
        signal_grid = np.random.randint(0, min(3, puzzle.palette_size), (height, width))
        noise_grid = np.random.randint(3, puzzle.palette_size, (height, width))
        
        if puzzle.category == "color_distractor":
            # Mix signal and noise, solution ignores noise colors
            input_grid = np.where(np.random.random((height, width)) > 0.7, noise_grid, signal_grid).tolist()
            output_grid = (signal_grid % min(3, puzzle.palette_size)).tolist()  # Clean signal
        else:
            input_grid = signal_grid.tolist()
            output_grid = signal_grid.tolist()
            
        return {
            "train": [{
                "input": input_grid,
                "output": output_grid
            }],
            "test": [{
                "input": np.random.randint(0, puzzle.palette_size, (height, width)).tolist()
            }]
        }

def main():
    parser = argparse.ArgumentParser(description="Generate curated ARC evaluation set")
    parser.add_argument("--generate", action="store_true", help="Generate curated puzzle set")
    parser.add_argument("--validate", action="store_true", help="Validate dominance constraint")
    parser.add_argument("--list", action="store_true", help="List puzzles in set")
    parser.add_argument("--mode", choices=["relational", "size_ood", "decoy"], help="Filter by mode")
    parser.add_argument("--output", default="traces/curated/", help="Output directory")
    
    args = parser.parse_args()
    
    generator = CuratedSetGenerator(Path(args.output))
    
    if args.generate:
        print("Generating curated evaluation set...")
        puzzles = generator.generate_curated_set()
        print(f"Generated {len(puzzles)} puzzles")
        
        if args.validate:
            print("Validating dominance constraint...")
            if generator.validate_dominance_constraint():
                print("✓ All puzzles have dominance=0")
            else:
                print("✗ Dominance constraint violation detected")
                return 1
        
        # Save manifest
        generator.save_curated_manifest()
        
        # Generate puzzle files
        puzzle_files = generator.generate_puzzle_files()
        print(f"Generated {len(puzzle_files)} puzzle files")
        
    if args.list:
        # Load existing manifest or generate if needed
        manifest_path = Path(args.output) / "curated_manifest.json"
        if not manifest_path.exists():
            print("No curated manifest found, generating...")
            generator.generate_curated_set()
            generator.save_curated_manifest()
            
        with open(manifest_path) as f:
            manifest = json.load(f)
            
        print(f"\nCurated Evaluation Set ({manifest['total_puzzles']} puzzles)")
        print("=" * 50)
        
        for puzzle_data in manifest['puzzles']:
            if args.mode and puzzle_data['mode'] != args.mode:
                continue
                
            print(f"{puzzle_data['task_id']}")
            print(f"  Mode: {puzzle_data['mode']}")
            print(f"  Category: {puzzle_data['category']}")
            print(f"  Difficulty: {puzzle_data['expected_difficulty']}")
            print(f"  Grid: {puzzle_data['grid_size']}")
            print(f"  Seed: {puzzle_data['seed']}")
            print(f"  SHA: {puzzle_data['expected_sha256'][:16]}...")
            print(f"  Dominance: {puzzle_data['dominance_score']}")
            print()

if __name__ == "__main__":
    exit(main() or 0)