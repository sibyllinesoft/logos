"""
Program Execution Engine for ARC DSL

This module provides the core execution engine for running DSL programs
against ARC grids, with support for error handling, timeout management,
and execution tracing.
"""

from typing import List, Dict, Any, Optional, Callable, Tuple
import numpy as np
import time
import traceback
from ..dsl.grammar import Operation, DSLType
from ..dsl import primitives


class ExecutionError(Exception):
    """Exception raised during program execution."""
    
    def __init__(self, message: str, operation: Optional[str] = None, 
                 step: Optional[int] = None):
        self.message = message
        self.operation = operation  
        self.step = step
        super().__init__(f"Step {step}, Operation {operation}: {message}")


class ExecutionContext:
    """Context for program execution with variable bindings."""
    
    def __init__(self, input_grid: np.ndarray):
        self.variables = {'input': input_grid}
        self.intermediate_results = []
        self.execution_trace = []
        
    def set_variable(self, name: str, value: Any):
        """Set a variable in the execution context."""
        self.variables[name] = value
        
    def get_variable(self, name: str) -> Any:
        """Get a variable from the execution context."""
        return self.variables.get(name)
        
    def add_trace_entry(self, step: int, operation: str, 
                       inputs: List[Any], output: Any, 
                       execution_time: float):
        """Add entry to execution trace."""
        self.execution_trace.append({
            'step': step,
            'operation': operation,
            'inputs': inputs,
            'output': output,
            'execution_time': execution_time,
            'timestamp': time.time()
        })


class ProgramRunner:
    """Execute DSL programs against ARC grids."""
    
    def __init__(self, timeout: float = 10.0, max_steps: int = 100):
        """
        Initialize program runner.
        
        Args:
            timeout: Maximum execution time in seconds
            max_steps: Maximum number of execution steps
        """
        self.timeout = timeout
        self.max_steps = max_steps
        
        # Map operation names to functions
        self.operation_map = primitives.PRIMITIVES
    
    def execute_program(self, operations: List[Operation], 
                       input_grid: np.ndarray) -> Tuple[Any, ExecutionContext]:
        """
        Execute a complete program on input grid.
        
        Args:
            operations: List of operations to execute
            input_grid: Input grid for the program
            
        Returns:
            Tuple of (final_result, execution_context)
            
        Raises:
            ExecutionError: If execution fails
        """
        context = ExecutionContext(input_grid)
        start_time = time.time()
        
        current_value = input_grid
        
        try:
            for step, operation in enumerate(operations):
                # Check timeout
                if time.time() - start_time > self.timeout:
                    raise ExecutionError(f"Execution timeout after {self.timeout}s", 
                                       operation.name, step)
                
                # Check step limit
                if step >= self.max_steps:
                    raise ExecutionError(f"Maximum steps exceeded: {self.max_steps}",
                                       operation.name, step)
                
                # Execute single operation
                step_start = time.time()
                current_value = self.execute_operation(operation, current_value, context)
                step_time = time.time() - step_start
                
                # Add to trace
                context.add_trace_entry(step, operation.name, [current_value], 
                                      current_value, step_time)
                
                # Store intermediate result
                context.intermediate_results.append(current_value)
            
            return current_value, context
            
        except Exception as e:
            if isinstance(e, ExecutionError):
                raise
            else:
                raise ExecutionError(f"Unexpected error: {str(e)}", 
                                   operation.name if 'operation' in locals() else None,
                                   step if 'step' in locals() else None)
    
    def execute_operation(self, operation: Operation, input_value: Any, 
                         context: ExecutionContext) -> Any:
        """
        Execute a single operation.
        
        Args:
            operation: Operation to execute
            input_value: Input value for the operation
            context: Execution context
            
        Returns:
            Result of the operation
        """
        if operation.name not in self.operation_map:
            raise ExecutionError(f"Unknown operation: {operation.name}")
        
        func = self.operation_map[operation.name]
        
        try:
            # Handle operations with default arguments
            if operation.name == 'segment':
                result = func(input_value)  # Uses default method='color'
            elif operation.name == 'map_colors':
                # Simple color swap as default
                color_map = {1: 2, 2: 1, 3: 4, 4: 3}
                result = func(input_value, color_map)
            elif operation.name == 'mirror':
                # Default horizontal mirror
                result = func(input_value, 'horizontal')
            elif operation.name == 'rotate':
                # Default 90 degree rotation
                result = func(input_value, 90)
            else:
                # For single-argument operations
                result = func(input_value)
            
            return result
            
        except Exception as e:
            raise ExecutionError(f"Operation failed: {str(e)}", operation.name)
    
    def execute_with_arguments(self, operation_name: str, *args) -> Any:
        """
        Execute operation with explicit arguments.
        
        Args:
            operation_name: Name of operation to execute
            *args: Arguments to pass to operation
            
        Returns:
            Result of the operation
        """
        if operation_name not in self.operation_map:
            raise ExecutionError(f"Unknown operation: {operation_name}")
        
        func = self.operation_map[operation_name]
        
        try:
            return func(*args)
        except Exception as e:
            raise ExecutionError(f"Operation {operation_name} failed: {str(e)}")


def execute_program_simple(program_str: str, input_grid: np.ndarray) -> np.ndarray:
    """
    Simple program execution from string representation.
    
    Args:
        program_str: String representation of program
        input_grid: Input grid
        
    Returns:
        Output grid
        
    Raises:
        ExecutionError: If execution fails
    """
    # Parse program string into operations
    operations = parse_program_string(program_str)
    
    # Execute program
    runner = ProgramRunner()
    result, _ = runner.execute_program(operations, input_grid)
    
    return result


def parse_program_string(program_str: str) -> List[Operation]:
    """
    Parse program string into list of operations.
    
    This is a simplified parser - a full implementation would need
    proper parsing of arguments and complex expressions.
    
    Args:
        program_str: Program string to parse
        
    Returns:
        List of Operation objects
    """
    from ..dsl.grammar import PRIMITIVE_SIGNATURES, Operation
    
    operations = []
    lines = program_str.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        # Extract operation name (simplified)
        if '(' in line:
            op_name = line.split('(')[0].strip()
        else:
            op_name = line.strip()
            
        if op_name in PRIMITIVE_SIGNATURES:
            signature = PRIMITIVE_SIGNATURES[op_name]
            # Create placeholder operation (full parsing would extract args)
            operation = Operation(op_name, signature, lambda *x: None)
            operations.append(operation)
    
    return operations


def trace_execution(operations: List[Operation], input_grid: np.ndarray,
                   verbose: bool = True) -> ExecutionContext:
    """
    Execute program with detailed tracing.
    
    Args:
        operations: Program operations
        input_grid: Input grid
        verbose: Print trace information
        
    Returns:
        Execution context with full trace
    """
    runner = ProgramRunner()
    
    try:
        result, context = runner.execute_program(operations, input_grid)
        
        if verbose:
            print(f"Program executed successfully!")
            print(f"Final result type: {type(result)}")
            print(f"Execution steps: {len(context.execution_trace)}")
            
            for trace in context.execution_trace:
                print(f"Step {trace['step']}: {trace['operation']} "
                      f"({trace['execution_time']:.3f}s)")
        
        return context
        
    except ExecutionError as e:
        if verbose:
            print(f"Execution failed: {e}")
        raise


def benchmark_program(operations: List[Operation], input_grids: List[np.ndarray],
                     num_runs: int = 10) -> Dict[str, float]:
    """
    Benchmark program execution performance.
    
    Args:
        operations: Program operations
        input_grids: List of input grids to test
        num_runs: Number of benchmark runs per input
        
    Returns:
        Performance statistics
    """
    runner = ProgramRunner()
    
    execution_times = []
    
    for input_grid in input_grids:
        for _ in range(num_runs):
            start_time = time.time()
            try:
                result, context = runner.execute_program(operations, input_grid)
                end_time = time.time()
                execution_times.append(end_time - start_time)
            except ExecutionError:
                # Count failures as very slow
                execution_times.append(runner.timeout)
    
    if execution_times:
        return {
            'mean_time': np.mean(execution_times),
            'std_time': np.std(execution_times),
            'min_time': np.min(execution_times),
            'max_time': np.max(execution_times),
            'total_runs': len(execution_times)
        }
    else:
        return {
            'mean_time': 0.0,
            'std_time': 0.0, 
            'min_time': 0.0,
            'max_time': 0.0,
            'total_runs': 0
        }


def test_operation(operation_name: str, test_cases: List[Tuple[Any, Any]]) -> Dict[str, Any]:
    """
    Test individual operation with test cases.
    
    Args:
        operation_name: Name of operation to test
        test_cases: List of (input, expected_output) tuples
        
    Returns:
        Test results dictionary
    """
    runner = ProgramRunner()
    
    results = {
        'operation': operation_name,
        'total_tests': len(test_cases),
        'passed': 0,
        'failed': 0,
        'errors': []
    }
    
    for i, (test_input, expected_output) in enumerate(test_cases):
        try:
            actual_output = runner.execute_with_arguments(operation_name, test_input)
            
            # Simple equality check - could be more sophisticated
            if np.array_equal(actual_output, expected_output):
                results['passed'] += 1
            else:
                results['failed'] += 1
                results['errors'].append({
                    'test_case': i,
                    'expected': expected_output,
                    'actual': actual_output
                })
                
        except Exception as e:
            results['failed'] += 1
            results['errors'].append({
                'test_case': i,
                'error': str(e)
            })
    
    return results


__all__ = [
    'ExecutionError', 'ExecutionContext', 'ProgramRunner',
    'execute_program_simple', 'parse_program_string', 'trace_execution',
    'benchmark_program', 'test_operation'
]