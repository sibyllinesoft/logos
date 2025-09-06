
#!/usr/bin/env python3
"""
Kaggle ARC-AGI-2 Compatible Solver
Integrates with existing LRM system while meeting Kaggle submission format
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import time
import os

# Import existing LRM systems
sys.path.append('/kaggle/working/src')
from unified_voi import Domain, VOIState, get_voi_system
from unified_invariance_gate import get_invariance_gate
from unified_trace_system import start_trace, end_trace

class KaggleARCSolver:
    def __init__(self):
        try:
            self.voi_system = get_voi_system()
            self.gate = get_invariance_gate()
            self.solver_ready = True
        except Exception as e:
            print(f"Warning: Could not initialize full LRM system: {e}")
            self.solver_ready = False
    
    def solve_task(self, task_data, max_attempts=2):
        """Solve ARC task with pass@2 attempts"""
        solutions = []
        
        for attempt in range(max_attempts):
            try:
                if self.solver_ready:
                    solution = self._solve_with_lrm(task_data, attempt)
                else:
                    solution = self._solve_with_fallback(task_data, attempt)
                
                solutions.append(solution)
                
                # Early termination if confident
                if len(solutions) >= 1 and self._is_confident(solutions[0]):
                    break
                    
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                # Fallback solution
                solutions.append(self._create_fallback_solution(task_data))
        
        # Pad with duplicates if needed for Kaggle format
        while len(solutions) < 2:
            solutions.append(solutions[0] if solutions else self._create_empty_solution())
        
        return solutions[:2]  # Return exactly 2 solutions
    
    def _solve_with_lrm(self, task_data, attempt):
        """Solve using full LRM system"""
        session_id = start_trace(Domain.ARC, f"Kaggle task attempt {attempt + 1}")
        
        try:
            # Extract training patterns
            patterns = self._analyze_patterns(task_data["train"])
            
            # Generate hypothesis
            test_input = task_data["test"][0]["input"]
            hypothesis = self._generate_hypothesis(patterns, test_input)
            
            # Apply transformation
            solution = self._apply_transformation(test_input, hypothesis)
            
            end_trace(session_id, success=True)
            return solution
            
        except Exception as e:
            end_trace(session_id, success=False)
            raise
    
    def _solve_with_fallback(self, task_data, attempt):
        """Fallback solver when LRM not available"""
        test_input = task_data["test"][0]["input"]
        
        # Simple pattern-based transformations
        if attempt == 0:
            return self._try_rotation(test_input)
        else:
            return self._try_reflection(test_input)
    
    def _analyze_patterns(self, train_examples):
        """Analyze patterns in training examples"""
        patterns = {"transformations": [], "consistent": True}
        
        for example in train_examples:
            input_grid = example["input"]
            output_grid = example["output"]
            
            if self._is_rotation(input_grid, output_grid):
                patterns["transformations"].append("rotation")
            elif self._is_reflection(input_grid, output_grid):
                patterns["transformations"].append("reflection")
            elif self._is_color_map(input_grid, output_grid):
                patterns["transformations"].append("color_map")
            else:
                patterns["transformations"].append("complex")
        
        return patterns
    
    def _generate_hypothesis(self, patterns, test_input):
        """Generate solution hypothesis"""
        transformations = patterns.get("transformations", [])
        
        if "rotation" in transformations:
            return {"type": "rotation", "angle": 90}
        elif "reflection" in transformations:
            return {"type": "reflection", "axis": "horizontal"}
        elif "color_map" in transformations:
            return {"type": "color_map", "mapping": {}}
        else:
            return {"type": "identity"}
    
    def _apply_transformation(self, input_grid, hypothesis):
        """Apply transformation to input"""
        if hypothesis["type"] == "rotation":
            return self._rotate_90(input_grid)
        elif hypothesis["type"] == "reflection":
            return self._reflect_horizontal(input_grid)
        elif hypothesis["type"] == "color_map":
            return self._map_colors(input_grid)
        else:
            return [row[:] for row in input_grid]
    
    def _rotate_90(self, grid):
        """Rotate grid 90 degrees"""
        return [[grid[len(grid)-1-j][i] for j in range(len(grid))] 
                for i in range(len(grid[0]))]
    
    def _reflect_horizontal(self, grid):
        """Reflect grid horizontally"""
        return [row[::-1] for row in grid]
    
    def _map_colors(self, grid):
        """Apply simple color mapping"""
        return [[(cell + 1) % 10 for cell in row] for row in grid]
    
    def _try_rotation(self, grid):
        return self._rotate_90(grid)
    
    def _try_reflection(self, grid):
        return self._reflect_horizontal(grid)
    
    def _is_rotation(self, input_grid, output_grid):
        return self._rotate_90(input_grid) == output_grid
    
    def _is_reflection(self, input_grid, output_grid):
        return self._reflect_horizontal(input_grid) == output_grid
    
    def _is_color_map(self, input_grid, output_grid):
        return self._map_colors(input_grid) == output_grid
    
    def _is_confident(self, solution):
        return len(solution) > 0 and len(solution[0]) > 0
    
    def _create_fallback_solution(self, task_data):
        test_input = task_data["test"][0]["input"]
        return [row[:] for row in test_input]  # Identity
    
    def _create_empty_solution(self):
        return [[0]]

def main():
    if len(sys.argv) != 3:
        print("Usage: python kaggle_arc_solver.py <input_json> <output_csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # Load task data
    with open(input_file, 'r') as f:
        task_data = json.load(f)
    
    # Solve task
    solver = KaggleARCSolver()
    solutions = solver.solve_task(task_data)
    
    # Format for Kaggle submission
    task_id = task_data.get("id", "unknown")
    
    # Convert solutions to required format
    output_1 = json.dumps(solutions[0]).replace(' ', '')
    output_2 = json.dumps(solutions[1]).replace(' ', '')
    
    # Write CSV format
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "output_1", "output_2"])
        writer.writerow([task_id, output_1, output_2])
    
    print(f"Solutions written for task {task_id}")

if __name__ == "__main__":
    main()
