"""
Parse LLM outputs into grid predictions with robust error handling.

Handles various LLM output formats and converts them to standardized
grid predictions for fair comparison with LRM outputs.
"""

import re
import json
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

from ..core.data_types import Grid

logger = logging.getLogger(__name__)


class ParsingError(Exception):
    """Raised when LLM response cannot be parsed into a valid grid."""
    pass


@dataclass
class GridPrediction:
    """Represents a parsed grid prediction from an LLM."""
    grid: Grid
    confidence: Optional[float] = None
    reasoning: Optional[str] = None
    raw_response: Optional[str] = None
    parsing_method: Optional[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class ResponseParser:
    """Parse LLM outputs into grid predictions with error recovery."""
    
    def __init__(self, strict_validation: bool = True):
        self.strict_validation = strict_validation
        self.parsing_stats = {
            "total_attempts": 0,
            "successful_parses": 0,
            "failed_parses": 0,
            "parsing_methods": {}
        }
    
    def parse_grid_prediction(
        self,
        llm_response: str,
        expected_shape: Optional[Tuple[int, int]] = None,
        task_id: Optional[str] = None
    ) -> GridPrediction:
        """Parse LLM response into a grid prediction."""
        
        self.parsing_stats["total_attempts"] += 1
        
        try:
            # Clean the response
            cleaned_response = self._clean_response(llm_response)
            
            # Extract reasoning if present
            reasoning = self._extract_reasoning(cleaned_response)
            
            # Extract confidence if present
            confidence = self._extract_confidence(cleaned_response)
            
            # Try different parsing methods in order of reliability
            parsing_methods = [
                ("json_format", self._parse_json_format),
                ("prediction_block", self._parse_prediction_block),
                ("grid_pattern", self._parse_grid_pattern),
                ("number_lines", self._parse_number_lines),
                ("bracket_format", self._parse_bracket_format),
                ("code_block", self._parse_code_block),
                ("fallback_numbers", self._parse_fallback_numbers)
            ]
            
            grid = None
            parsing_method = None
            warnings = []
            
            for method_name, parse_func in parsing_methods:
                try:
                    grid = parse_func(cleaned_response)
                    if grid is not None:
                        parsing_method = method_name
                        self.parsing_stats["parsing_methods"][method_name] = (
                            self.parsing_stats["parsing_methods"].get(method_name, 0) + 1
                        )
                        break
                except Exception as e:
                    warnings.append(f"{method_name} failed: {str(e)}")
                    continue
            
            if grid is None:
                self.parsing_stats["failed_parses"] += 1
                raise ParsingError(f"Could not parse grid from response. Warnings: {warnings}")
            
            # Validate the parsed grid
            validated_grid, validation_warnings = self._validate_grid_format(
                grid, expected_shape, task_id
            )
            warnings.extend(validation_warnings)
            
            self.parsing_stats["successful_parses"] += 1
            
            return GridPrediction(
                grid=validated_grid,
                confidence=confidence,
                reasoning=reasoning,
                raw_response=llm_response,
                parsing_method=parsing_method,
                warnings=warnings
            )
            
        except Exception as e:
            self.parsing_stats["failed_parses"] += 1
            logger.error(f"Failed to parse LLM response for task {task_id}: {e}")
            raise ParsingError(f"Parsing failed: {str(e)}")
    
    def _clean_response(self, response: str) -> str:
        """Clean and normalize the response text."""
        # Remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', response.strip())
        
        # Remove common LLM artifacts
        artifacts = [
            "Here's my response:",
            "Here is my answer:",
            "Based on the pattern:",
            "Looking at the examples:",
        ]
        
        for artifact in artifacts:
            cleaned = cleaned.replace(artifact, "")
        
        return cleaned.strip()
    
    def _extract_reasoning(self, response: str) -> Optional[str]:
        """Extract reasoning section from response."""
        # Look for REASONING: section
        reasoning_match = re.search(
            r'REASONING:\s*(.*?)(?=PREDICTION:|$)',
            response,
            re.DOTALL | re.IGNORECASE
        )
        
        if reasoning_match:
            return reasoning_match.group(1).strip()
        
        # Look for other reasoning patterns
        patterns = [
            r'reasoning:\s*(.*?)(?=prediction:|answer:|$)',
            r'explanation:\s*(.*?)(?=prediction:|answer:|$)',
            r'analysis:\s*(.*?)(?=prediction:|answer:|$)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        return None
    
    def _extract_confidence(self, response: str) -> Optional[float]:
        """Extract confidence score from response."""
        # Look for confidence patterns
        patterns = [
            r'confidence:\s*(\d+(?:\.\d+)?)%?',
            r'certainty:\s*(\d+(?:\.\d+)?)%?',
            r'probability:\s*(\d+(?:\.\d+)?)%?'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                value = float(match.group(1))
                # Normalize to 0-1 range if it looks like percentage
                if value > 1:
                    value /= 100
                return min(1.0, max(0.0, value))
        
        return None
    
    def _parse_json_format(self, response: str) -> Optional[Grid]:
        """Parse JSON formatted grid."""
        # Look for JSON objects
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                if "grid" in data:
                    return np.array(data["grid"])
                elif "prediction" in data:
                    return np.array(data["prediction"])
                elif "output" in data:
                    return np.array(data["output"])
            except json.JSONDecodeError:
                pass
        
        # Look for JSON arrays
        array_match = re.search(r'\[\s*\[.*?\]\s*\]', response, re.DOTALL)
        if array_match:
            try:
                grid = json.loads(array_match.group())
                return np.array(grid)
            except json.JSONDecodeError:
                pass
        
        return None
    
    def _parse_prediction_block(self, response: str) -> Optional[Grid]:
        """Parse PREDICTION: block format."""
        prediction_match = re.search(
            r'PREDICTION:\s*(.*?)(?=\n\n|\n[A-Z]+:|$)',
            response,
            re.DOTALL | re.IGNORECASE
        )
        
        if prediction_match:
            prediction_text = prediction_match.group(1).strip()
            return self._parse_number_lines(prediction_text)
        
        return None
    
    def _parse_grid_pattern(self, response: str) -> Optional[Grid]:
        """Parse grid-like patterns in the response."""
        lines = response.split('\n')
        grid_lines = []
        
        for line in lines:
            # Look for lines that contain mostly numbers and spaces
            cleaned_line = re.sub(r'[^\d\s]', '', line.strip())
            if cleaned_line and re.match(r'^[\d\s]+$', cleaned_line):
                numbers = [int(x) for x in cleaned_line.split() if x.isdigit()]
                if numbers:
                    grid_lines.append(numbers)
        
        if grid_lines:
            # Check if all rows have the same length
            row_lengths = [len(row) for row in grid_lines]
            if len(set(row_lengths)) == 1:  # All rows same length
                return np.array(grid_lines)
        
        return None
    
    def _parse_number_lines(self, text: str) -> Optional[Grid]:
        """Parse lines of space-separated numbers."""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        grid_rows = []
        
        for line in lines:
            # Extract numbers from the line
            numbers = []
            for token in line.split():
                try:
                    num = int(token)
                    if 0 <= num <= 9:  # Valid ARC color
                        numbers.append(num)
                except ValueError:
                    continue
            
            if numbers:
                grid_rows.append(numbers)
        
        if grid_rows:
            # Ensure all rows have the same length
            row_lengths = [len(row) for row in grid_rows]
            if len(set(row_lengths)) == 1:
                return np.array(grid_rows)
        
        return None
    
    def _parse_bracket_format(self, response: str) -> Optional[Grid]:
        """Parse bracket formats like [[1,2,3],[4,5,6]]."""
        # Try Python-like list format
        bracket_pattern = r'\[\s*(?:\[.*?\](?:\s*,\s*)?)+\s*\]'
        match = re.search(bracket_pattern, response)
        
        if match:
            try:
                # Clean up the match for JSON parsing
                grid_str = match.group()
                grid_str = re.sub(r'(\d)\s+(\d)', r'\1,\2', grid_str)  # Add commas between numbers
                grid_data = json.loads(grid_str)
                return np.array(grid_data)
            except (json.JSONDecodeError, ValueError):
                pass
        
        return None
    
    def _parse_code_block(self, response: str) -> Optional[Grid]:
        """Parse grid from code blocks."""
        # Look for code blocks
        code_patterns = [
            r'```(?:python|json)?\s*(.*?)\s*```',
            r'`(.*?)`'
        ]
        
        for pattern in code_patterns:
            matches = re.finditer(pattern, response, re.DOTALL)
            for match in matches:
                code_content = match.group(1).strip()
                
                # Try to parse the code content as a grid
                for parse_func in [self._parse_json_format, self._parse_number_lines]:
                    try:
                        grid = parse_func(code_content)
                        if grid is not None:
                            return grid
                    except:
                        continue
        
        return None
    
    def _parse_fallback_numbers(self, response: str) -> Optional[Grid]:
        """Fallback: extract any sequence of valid numbers."""
        # Find all numbers in the response
        numbers = []
        for match in re.finditer(r'\b([0-9])\b', response):
            num = int(match.group(1))
            if 0 <= num <= 9:  # Valid ARC colors
                numbers.append(num)
        
        if not numbers:
            return None
        
        # Try to infer grid dimensions
        # Common ARC grid sizes to try
        common_sizes = [(3, 3), (4, 4), (5, 5), (2, 3), (3, 2), (6, 6)]
        
        for rows, cols in common_sizes:
            if len(numbers) == rows * cols:
                return np.array(numbers).reshape(rows, cols)
        
        # Try square roots for square grids
        import math
        sqrt_len = int(math.sqrt(len(numbers)))
        if sqrt_len * sqrt_len == len(numbers):
            return np.array(numbers).reshape(sqrt_len, sqrt_len)
        
        return None
    
    def _validate_grid_format(
        self,
        grid: Grid,
        expected_shape: Optional[Tuple[int, int]] = None,
        task_id: Optional[str] = None
    ) -> Tuple[Grid, List[str]]:
        """Validate parsed grid format and fix common issues."""
        warnings = []
        
        # Convert to numpy array if needed
        if not isinstance(grid, np.ndarray):
            grid = np.array(grid)
        
        # Check for valid ARC colors (0-9)
        if not np.all((grid >= 0) & (grid <= 9)):
            invalid_values = np.unique(grid[(grid < 0) | (grid > 9)])
            warnings.append(f"Invalid color values found: {invalid_values}")
            
            if self.strict_validation:
                raise ParsingError(f"Invalid color values: {invalid_values}")
            else:
                # Clamp values to valid range
                grid = np.clip(grid, 0, 9)
                warnings.append("Clamped invalid values to 0-9 range")
        
        # Check expected shape if provided
        if expected_shape and grid.shape != expected_shape:
            warnings.append(f"Shape mismatch: expected {expected_shape}, got {grid.shape}")
            
            if self.strict_validation:
                raise ParsingError(f"Shape mismatch: expected {expected_shape}, got {grid.shape}")
        
        # Check for reasonable grid size (ARC constraint: max 30x30)
        if grid.shape[0] > 30 or grid.shape[1] > 30:
            warnings.append(f"Grid too large: {grid.shape} (max 30x30)")
            
            if self.strict_validation:
                raise ParsingError(f"Grid too large: {grid.shape}")
        
        # Check for minimum size
        if grid.shape[0] < 1 or grid.shape[1] < 1:
            warnings.append(f"Grid too small: {grid.shape} (min 1x1)")
            
            if self.strict_validation:
                raise ParsingError(f"Grid too small: {grid.shape}")
        
        return grid, warnings
    
    def handle_parsing_errors(
        self,
        response: str,
        fallback_strategy: str = "empty_grid",
        fallback_shape: Tuple[int, int] = (3, 3)
    ) -> GridPrediction:
        """Handle parsing errors with fallback strategies."""
        
        if fallback_strategy == "empty_grid":
            # Return an empty (all zeros) grid
            grid = np.zeros(fallback_shape, dtype=int)
            return GridPrediction(
                grid=grid,
                raw_response=response,
                parsing_method="fallback_empty",
                warnings=["Used empty grid fallback due to parsing failure"]
            )
        
        elif fallback_strategy == "random_grid":
            # Return a random valid grid
            grid = np.random.randint(0, 10, fallback_shape)
            return GridPrediction(
                grid=grid,
                raw_response=response,
                parsing_method="fallback_random",
                warnings=["Used random grid fallback due to parsing failure"]
            )
        
        elif fallback_strategy == "single_color":
            # Return a grid filled with a single color
            grid = np.ones(fallback_shape, dtype=int)
            return GridPrediction(
                grid=grid,
                raw_response=response,
                parsing_method="fallback_single_color",
                warnings=["Used single-color grid fallback due to parsing failure"]
            )
        
        else:
            raise ParsingError(f"Unknown fallback strategy: {fallback_strategy}")
    
    def get_parsing_stats(self) -> Dict[str, Any]:
        """Get statistics about parsing performance."""
        success_rate = 0.0
        if self.parsing_stats["total_attempts"] > 0:
            success_rate = self.parsing_stats["successful_parses"] / self.parsing_stats["total_attempts"]
        
        return {
            "total_attempts": self.parsing_stats["total_attempts"],
            "successful_parses": self.parsing_stats["successful_parses"],
            "failed_parses": self.parsing_stats["failed_parses"],
            "success_rate": success_rate,
            "parsing_methods_used": self.parsing_stats["parsing_methods"]
        }
    
    def reset_stats(self):
        """Reset parsing statistics."""
        self.parsing_stats = {
            "total_attempts": 0,
            "successful_parses": 0,
            "failed_parses": 0,
            "parsing_methods": {}
        }