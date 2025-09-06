"""
ARC-specific prompts with no fine-tuned priors.

Provides clean, minimal prompts for ARC tasks that avoid leaking 
fine-tuned knowledge or giving unfair advantages to specific models.
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..core.data_types import Grid


@dataclass
class ARCPrompt:
    """Represents an ARC task prompt."""
    task_id: str
    prompt_text: str
    training_pairs: List[Tuple[Grid, Grid]]
    test_input: Grid
    attempt_number: int
    metadata: Dict[str, Any]


class PromptTemplates:
    """Generate ARC-specific prompts with no fine-tuned priors."""
    
    def __init__(self, include_examples: bool = True, max_examples: int = 3):
        self.include_examples = include_examples
        self.max_examples = max_examples
        self._base_instructions = self._get_base_instructions()
    
    def create_arc_prompt(
        self,
        task_id: str,
        training_pairs: List[Tuple[Grid, Grid]],
        test_input: Grid,
        attempt_number: int = 1
    ) -> ARCPrompt:
        """Create an ARC task prompt with no fine-tuned priors."""
        
        # Limit training examples to ensure fairness
        limited_pairs = training_pairs[:self.max_examples]
        
        prompt_parts = [
            self._base_instructions,
            self._format_task_description(),
            self._format_training_pairs(limited_pairs),
            self._format_test_input(test_input),
            self._format_output_instructions(attempt_number)
        ]
        
        prompt_text = "\n\n".join(filter(None, prompt_parts))
        
        return ARCPrompt(
            task_id=task_id,
            prompt_text=prompt_text,
            training_pairs=limited_pairs,
            test_input=test_input,
            attempt_number=attempt_number,
            metadata={
                "num_training_pairs": len(limited_pairs),
                "test_input_shape": test_input.shape,
                "prompt_length": len(prompt_text)
            }
        )
    
    def _get_base_instructions(self) -> str:
        """Get basic ARC instructions without fine-tuned priors."""
        return """You are solving Abstract Reasoning Corpus (ARC) tasks. Each task shows input-output pairs that follow a consistent rule or pattern.

Your goal is to understand the transformation rule from the training examples and apply it to the test input.

Key constraints:
- Input and output are grids of colored cells (0-9, where 0 is black/empty)
- The transformation rule is consistent across all training pairs  
- Grids can be any size from 1x1 to 30x30
- Focus on spatial patterns, color changes, and geometric transformations
- The rule should work for ALL training examples

Think step by step:
1. Analyze each training pair to understand the pattern
2. Identify what changes between input and output
3. Formulate a rule that explains all examples
4. Apply this rule to the test input"""
    
    def _format_task_description(self) -> str:
        """Format general task description."""
        return """TASK: Find the pattern in the training examples and apply it to the test input."""
    
    def _format_training_pairs(self, training_pairs: List[Tuple[Grid, Grid]]) -> str:
        """Format training input-output pairs as text."""
        if not training_pairs:
            return ""
        
        sections = ["TRAINING EXAMPLES:"]
        
        for i, (input_grid, output_grid) in enumerate(training_pairs, 1):
            sections.extend([
                f"Example {i}:",
                f"Input:",
                self._grid_to_text(input_grid),
                f"Output:", 
                self._grid_to_text(output_grid),
                ""  # Empty line between examples
            ])
        
        return "\n".join(sections[:-1])  # Remove last empty line
    
    def _format_test_input(self, test_grid: Grid) -> str:
        """Format test input grid."""
        return f"""TEST INPUT:
{self._grid_to_text(test_grid)}"""
    
    def _format_output_instructions(self, attempt_number: int) -> str:
        """Format output format instructions."""
        attempt_text = f" (Attempt {attempt_number})" if attempt_number > 1 else ""
        
        return f"""INSTRUCTIONS{attempt_text}:
Analyze the pattern and provide your answer in this exact format:

REASONING:
[Explain the pattern you identified step by step]

PREDICTION:
[Output the predicted grid as rows of numbers, separated by spaces]

For example, a 3x2 grid would look like:
1 2 0
3 4 5

Ensure your prediction follows the same format and dimensions as needed."""
    
    def _grid_to_text(self, grid: Grid) -> str:
        """Convert a grid to text representation."""
        if isinstance(grid, np.ndarray):
            return "\n".join(" ".join(map(str, row)) for row in grid)
        else:
            # Handle list of lists
            return "\n".join(" ".join(map(str, row)) for row in grid)
    
    def create_few_shot_prompt(
        self,
        task_id: str,
        training_pairs: List[Tuple[Grid, Grid]], 
        test_input: Grid,
        example_tasks: List[Dict[str, Any]],
        attempt_number: int = 1
    ) -> ARCPrompt:
        """Create a few-shot prompt with additional examples."""
        
        # Base prompt
        base_prompt = self.create_arc_prompt(task_id, training_pairs, test_input, attempt_number)
        
        # Add few-shot examples at the beginning
        few_shot_section = self._format_few_shot_examples(example_tasks)
        
        enhanced_prompt = f"{few_shot_section}\n\n---\n\n{base_prompt.prompt_text}"
        
        return ARCPrompt(
            task_id=task_id,
            prompt_text=enhanced_prompt,
            training_pairs=training_pairs,
            test_input=test_input,
            attempt_number=attempt_number,
            metadata={
                **base_prompt.metadata,
                "few_shot_examples": len(example_tasks),
                "enhanced_prompt_length": len(enhanced_prompt)
            }
        )
    
    def _format_few_shot_examples(self, example_tasks: List[Dict[str, Any]]) -> str:
        """Format few-shot examples without revealing solutions."""
        if not example_tasks:
            return ""
        
        sections = ["Here are some examples of how to approach ARC tasks:\n"]
        
        for i, task in enumerate(example_tasks, 1):
            train_pairs = task.get("train", [])[:2]  # Limit examples
            test_pair = task.get("test", [{}])[0]
            
            sections.extend([
                f"Example Task {i}:",
                "Training pairs:",
            ])
            
            for j, pair in enumerate(train_pairs):
                input_grid = pair.get("input", [])
                output_grid = pair.get("output", [])
                sections.extend([
                    f"  Input {j+1}: {self._grid_to_compact_text(input_grid)}",
                    f"  Output {j+1}: {self._grid_to_compact_text(output_grid)}"
                ])
            
            # Show reasoning approach without giving away the answer
            sections.extend([
                f"Test input: {self._grid_to_compact_text(test_pair.get('input', []))}",
                "Approach: Look for patterns in color changes, shape transformations, or spatial relationships",
                ""
            ])
        
        return "\n".join(sections)
    
    def _grid_to_compact_text(self, grid: Grid) -> str:
        """Convert grid to compact text for few-shot examples."""
        if not grid:
            return "[]"
        
        if isinstance(grid, np.ndarray):
            rows = [" ".join(map(str, row)) for row in grid]
        else:
            rows = [" ".join(map(str, row)) for row in grid]
        
        if len(rows) <= 2:
            return "[" + "; ".join(rows) + "]"
        else:
            return f"[{rows[0]}; ...; {rows[-1]}] ({len(rows)}x{len(grid[0])})"
    
    def create_single_shot_prompt(
        self,
        task_id: str,
        training_pairs: List[Tuple[Grid, Grid]],
        test_input: Grid,
        attempt_number: int = 1
    ) -> ARCPrompt:
        """Create a single-shot prompt with minimal context."""
        
        # Use only one training example for single-shot
        limited_pairs = training_pairs[:1]
        
        prompt_parts = [
            "Find the pattern and apply it to the test input.",
            self._format_training_pairs(limited_pairs),
            self._format_test_input(test_input),
            "Provide your answer as a grid of numbers."
        ]
        
        prompt_text = "\n\n".join(prompt_parts)
        
        return ARCPrompt(
            task_id=task_id,
            prompt_text=prompt_text,
            training_pairs=limited_pairs,
            test_input=test_input,
            attempt_number=attempt_number,
            metadata={
                "prompt_type": "single_shot",
                "num_training_pairs": len(limited_pairs),
                "test_input_shape": test_input.shape,
                "prompt_length": len(prompt_text)
            }
        )
    
    def create_chain_of_thought_prompt(
        self,
        task_id: str,
        training_pairs: List[Tuple[Grid, Grid]],
        test_input: Grid,
        attempt_number: int = 1
    ) -> ARCPrompt:
        """Create a chain-of-thought prompt encouraging step-by-step reasoning."""
        
        limited_pairs = training_pairs[:self.max_examples]
        
        cot_instructions = """Think through this step by step:

1. OBSERVATION: What do you see in each input-output pair?
2. PATTERN: What consistent rule transforms input to output?  
3. VERIFICATION: Does this rule work for ALL training examples?
4. APPLICATION: Apply this rule to the test input
5. VALIDATION: Check that your answer makes sense

Be explicit about your reasoning process."""
        
        prompt_parts = [
            cot_instructions,
            self._format_training_pairs(limited_pairs),
            self._format_test_input(test_input),
            self._format_output_instructions(attempt_number)
        ]
        
        prompt_text = "\n\n".join(prompt_parts)
        
        return ARCPrompt(
            task_id=task_id,
            prompt_text=prompt_text,
            training_pairs=limited_pairs,
            test_input=test_input,
            attempt_number=attempt_number,
            metadata={
                "prompt_type": "chain_of_thought",
                "num_training_pairs": len(limited_pairs),
                "test_input_shape": test_input.shape,
                "prompt_length": len(prompt_text)
            }
        )
    
    def create_minimal_prompt(
        self,
        task_id: str,
        training_pairs: List[Tuple[Grid, Grid]],
        test_input: Grid,
        attempt_number: int = 1
    ) -> ARCPrompt:
        """Create an extremely minimal prompt."""
        
        limited_pairs = training_pairs[:2]
        
        sections = []
        for i, (inp, out) in enumerate(limited_pairs):
            sections.extend([
                f"Input {i+1}:\n{self._grid_to_text(inp)}",
                f"Output {i+1}:\n{self._grid_to_text(out)}"
            ])
        
        sections.extend([
            f"Test Input:\n{self._grid_to_text(test_input)}",
            "Test Output:"
        ])
        
        prompt_text = "\n\n".join(sections)
        
        return ARCPrompt(
            task_id=task_id,
            prompt_text=prompt_text,
            training_pairs=limited_pairs,
            test_input=test_input,
            attempt_number=attempt_number,
            metadata={
                "prompt_type": "minimal",
                "num_training_pairs": len(limited_pairs),
                "test_input_shape": test_input.shape,
                "prompt_length": len(prompt_text)
            }
        )