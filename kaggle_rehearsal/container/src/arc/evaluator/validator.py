"""
Output Validation and Correctness Checking for ARC Programs

This module provides validation utilities for checking program outputs
against expected results, measuring accuracy, and detecting common
error patterns in ARC solutions.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from ..dsl.grammar import Operation
from .runner import ProgramRunner, ExecutionError


class ValidationResult:
    """Results of program validation."""
    
    def __init__(self, program_id: Optional[str] = None):
        self.program_id = program_id
        self.total_examples = 0
        self.correct_examples = 0
        self.execution_errors = 0
        self.shape_mismatches = 0
        self.partial_matches = 0
        
        # Detailed results per example
        self.example_results = []
        
        # Error details
        self.errors = []
        
    @property
    def accuracy(self) -> float:
        """Overall accuracy (correct examples / total examples)."""
        if self.total_examples == 0:
            return 0.0
        return self.correct_examples / self.total_examples
    
    @property 
    def execution_success_rate(self) -> float:
        """Rate of successful execution (no errors)."""
        if self.total_examples == 0:
            return 0.0
        return (self.total_examples - self.execution_errors) / self.total_examples
    
    def add_example_result(self, example_id: int, predicted: Optional[np.ndarray],
                          expected: np.ndarray, error: Optional[str] = None):
        """Add result for a single example."""
        result = {
            'example_id': example_id,
            'predicted': predicted,
            'expected': expected, 
            'error': error
        }
        
        self.total_examples += 1
        
        if error is not None:
            self.execution_errors += 1
            result['status'] = 'error'
            self.errors.append(f"Example {example_id}: {error}")
            
        elif predicted is None:
            self.execution_errors += 1
            result['status'] = 'error'
            
        elif predicted.shape != expected.shape:
            self.shape_mismatches += 1
            result['status'] = 'shape_mismatch'
            
        elif np.array_equal(predicted, expected):
            self.correct_examples += 1
            result['status'] = 'correct'
            
        else:
            # Check for partial match
            match_ratio = np.mean(predicted == expected)
            result['match_ratio'] = match_ratio
            
            if match_ratio > 0.5:  # Arbitrary threshold for "partial"
                self.partial_matches += 1
                result['status'] = 'partial_match'
            else:
                result['status'] = 'incorrect'
        
        self.example_results.append(result)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            'program_id': self.program_id,
            'accuracy': self.accuracy,
            'execution_success_rate': self.execution_success_rate,
            'total_examples': self.total_examples,
            'correct_examples': self.correct_examples,
            'execution_errors': self.execution_errors,
            'shape_mismatches': self.shape_mismatches,
            'partial_matches': self.partial_matches,
            'error_count': len(self.errors)
        }


class ProgramValidator:
    """Validate program outputs against expected results."""
    
    def __init__(self, tolerance: float = 0.0):
        """
        Initialize validator.
        
        Args:
            tolerance: Tolerance for floating-point comparisons
        """
        self.tolerance = tolerance
        self.runner = ProgramRunner()
    
    def validate_program(self, operations: List[Operation],
                        test_cases: List[Tuple[np.ndarray, np.ndarray]],
                        program_id: Optional[str] = None) -> ValidationResult:
        """
        Validate program against test cases.
        
        Args:
            operations: Program operations
            test_cases: List of (input_grid, expected_output) pairs
            program_id: Optional identifier for the program
            
        Returns:
            ValidationResult with detailed results
        """
        result = ValidationResult(program_id)
        
        for example_id, (input_grid, expected_output) in enumerate(test_cases):
            try:
                predicted_output, _ = self.runner.execute_program(operations, input_grid)
                
                # Convert to numpy array if needed
                if not isinstance(predicted_output, np.ndarray):
                    if isinstance(predicted_output, list):
                        # Handle case where output is list of objects/components
                        # For now, just record as error
                        result.add_example_result(example_id, None, expected_output,
                                               "Output is not a grid")
                        continue
                    else:
                        result.add_example_result(example_id, None, expected_output,
                                               f"Invalid output type: {type(predicted_output)}")
                        continue
                
                result.add_example_result(example_id, predicted_output, expected_output)
                
            except ExecutionError as e:
                result.add_example_result(example_id, None, expected_output, str(e))
            except Exception as e:
                result.add_example_result(example_id, None, expected_output, 
                                       f"Unexpected error: {str(e)}")
        
        return result
    
    def validate_single_example(self, operations: List[Operation],
                               input_grid: np.ndarray, 
                               expected_output: np.ndarray) -> Dict[str, Any]:
        """
        Validate program on single example with detailed analysis.
        
        Args:
            operations: Program operations
            input_grid: Input grid
            expected_output: Expected output grid
            
        Returns:
            Detailed validation result dictionary
        """
        result = {
            'input_shape': input_grid.shape,
            'expected_shape': expected_output.shape,
            'success': False,
            'error': None,
            'predicted_output': None,
            'match_details': None
        }
        
        try:
            predicted_output, context = self.runner.execute_program(operations, input_grid)
            
            if not isinstance(predicted_output, np.ndarray):
                result['error'] = f"Invalid output type: {type(predicted_output)}"
                return result
            
            result['predicted_output'] = predicted_output
            result['predicted_shape'] = predicted_output.shape
            
            # Detailed comparison
            match_details = self.compare_grids(predicted_output, expected_output)
            result['match_details'] = match_details
            result['success'] = match_details['exact_match']
            
            # Add execution trace
            result['execution_trace'] = context.execution_trace
            
        except ExecutionError as e:
            result['error'] = str(e)
        except Exception as e:
            result['error'] = f"Unexpected error: {str(e)}"
        
        return result
    
    def compare_grids(self, predicted: np.ndarray, expected: np.ndarray) -> Dict[str, Any]:
        """
        Detailed comparison between predicted and expected grids.
        
        Args:
            predicted: Predicted output grid
            expected: Expected output grid
            
        Returns:
            Dictionary with comparison details
        """
        comparison = {
            'exact_match': False,
            'shape_match': predicted.shape == expected.shape,
            'predicted_shape': predicted.shape,
            'expected_shape': expected.shape,
        }
        
        if not comparison['shape_match']:
            return comparison
        
        # Pixel-level comparison
        matches = (predicted == expected)
        comparison['pixel_accuracy'] = np.mean(matches)
        comparison['total_pixels'] = predicted.size
        comparison['correct_pixels'] = np.sum(matches)
        comparison['incorrect_pixels'] = predicted.size - np.sum(matches)
        comparison['exact_match'] = np.all(matches)
        
        # Color distribution analysis
        comparison['predicted_colors'] = np.unique(predicted).tolist()
        comparison['expected_colors'] = np.unique(expected).tolist()
        comparison['color_set_match'] = (set(comparison['predicted_colors']) == 
                                       set(comparison['expected_colors']))
        
        # Error pattern analysis
        if not comparison['exact_match']:
            comparison['error_patterns'] = self.analyze_error_patterns(predicted, expected)
        
        return comparison
    
    def analyze_error_patterns(self, predicted: np.ndarray, 
                             expected: np.ndarray) -> Dict[str, Any]:
        """
        Analyze patterns in prediction errors.
        
        Args:
            predicted: Predicted grid
            expected: Expected grid
            
        Returns:
            Dictionary describing error patterns
        """
        if predicted.shape != expected.shape:
            return {'error': 'Shape mismatch'}
        
        error_mask = (predicted != expected)
        
        patterns = {
            'error_pixels': int(np.sum(error_mask)),
            'error_ratio': float(np.mean(error_mask)),
        }
        
        # Analyze error distribution
        if np.any(error_mask):
            error_rows, error_cols = np.where(error_mask)
            
            patterns.update({
                'error_bbox': (
                    int(np.min(error_rows)), int(np.min(error_cols)),
                    int(np.max(error_rows)), int(np.max(error_cols))
                ),
                'errors_clustered': self.are_errors_clustered(error_mask),
                'systematic_shift': self.detect_systematic_shift(predicted, expected),
            })
            
            # Color-specific errors
            patterns['color_confusions'] = self.analyze_color_confusions(predicted, expected)
        
        return patterns
    
    def are_errors_clustered(self, error_mask: np.ndarray, 
                           cluster_threshold: float = 0.7) -> bool:
        """Check if errors are spatially clustered."""
        from scipy import ndimage
        
        # Label connected components of errors
        labeled_errors, num_components = ndimage.label(error_mask)
        
        if num_components == 0:
            return False
        
        # If most errors are in a few large clusters, consider them clustered
        component_sizes = []
        for label in range(1, num_components + 1):
            size = np.sum(labeled_errors == label)
            component_sizes.append(size)
        
        # Sort by size and check if largest components contain most errors
        component_sizes.sort(reverse=True)
        total_errors = np.sum(error_mask)
        
        # Check if top 2-3 components contain majority of errors
        top_components_size = sum(component_sizes[:min(3, len(component_sizes))])
        
        return (top_components_size / total_errors) >= cluster_threshold
    
    def detect_systematic_shift(self, predicted: np.ndarray, 
                              expected: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect if prediction is a systematic shift of the expected output."""
        if predicted.shape != expected.shape:
            return None
        
        # Try different shift amounts
        max_shift = min(3, min(predicted.shape) // 2)  # Don't try huge shifts
        
        best_match = 0
        best_shift = None
        
        for dr in range(-max_shift, max_shift + 1):
            for dc in range(-max_shift, max_shift + 1):
                if dr == 0 and dc == 0:
                    continue
                    
                # Shift predicted grid
                shifted = np.roll(predicted, (dr, dc), axis=(0, 1))
                
                # Count matches
                matches = np.sum(shifted == expected)
                
                if matches > best_match:
                    best_match = matches
                    best_shift = (dr, dc)
        
        # Return shift if it significantly improves match
        total_pixels = predicted.size
        original_matches = np.sum(predicted == expected)
        
        if best_shift and (best_match - original_matches) > (0.1 * total_pixels):
            return best_shift
        
        return None
    
    def analyze_color_confusions(self, predicted: np.ndarray, 
                               expected: np.ndarray) -> Dict[str, int]:
        """Analyze which colors are confused with which."""
        if predicted.shape != expected.shape:
            return {}
        
        confusions = {}
        error_mask = (predicted != expected)
        
        error_predicted = predicted[error_mask]
        error_expected = expected[error_mask]
        
        for pred_color, exp_color in zip(error_predicted, error_expected):
            key = f"{exp_color}->{pred_color}"
            confusions[key] = confusions.get(key, 0) + 1
        
        return confusions


def validate_programs(programs_with_ops: List[Tuple[str, List[Operation]]],
                     test_cases: List[Tuple[np.ndarray, np.ndarray]]) -> List[ValidationResult]:
    """
    Validate multiple programs and return sorted results.
    
    Args:
        programs_with_ops: List of (program_id, operations) pairs
        test_cases: Test cases to validate against
        
    Returns:
        List of ValidationResult objects sorted by accuracy
    """
    validator = ProgramValidator()
    results = []
    
    for program_id, operations in programs_with_ops:
        result = validator.validate_program(operations, test_cases, program_id)
        results.append(result)
    
    # Sort by accuracy (descending)
    results.sort(key=lambda r: r.accuracy, reverse=True)
    
    return results


def quick_validate(operations: List[Operation], input_grid: np.ndarray,
                  expected_output: np.ndarray) -> bool:
    """
    Quick validation check - returns True if program produces correct output.
    
    Args:
        operations: Program operations
        input_grid: Input grid
        expected_output: Expected output
        
    Returns:
        True if output matches expected, False otherwise
    """
    validator = ProgramValidator()
    
    try:
        result = validator.validate_single_example(operations, input_grid, expected_output)
        return result.get('success', False)
    except:
        return False


__all__ = [
    'ValidationResult', 'ProgramValidator', 'validate_programs', 'quick_validate'
]