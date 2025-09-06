"""
Incremental Program Builder for ARC DSL

Provides utilities for constructing programs step-by-step while maintaining
type safety and supporting program composition and extension.
"""

from typing import List, Dict, Any, Optional, Union, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import copy

from ..dsl.grammar import (
    Operation, DSLType, TypeSignature, PRIMITIVE_SIGNATURES,
    get_compatible_operations, validate_program
)
from ..dsl.primitives import PRIMITIVES


class BuilderState(Enum):
    """State of the program builder."""
    EMPTY = "empty"
    BUILDING = "building" 
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class BuildStep:
    """
    Represents a single step in program construction.
    
    Attributes:
        operation: The operation added at this step
        input_type: Expected input type at this step
        output_type: Output type after this step
        position: Position in the program sequence
        alternatives: Alternative operations that were possible
        metadata: Additional metadata about this step
    """
    operation: Operation
    input_type: DSLType
    output_type: DSLType
    position: int
    alternatives: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.alternatives is None:
            self.alternatives = []
        if self.metadata is None:
            self.metadata = {}


class IncrementalProgramBuilder:
    """
    Builder for constructing ARC DSL programs incrementally.
    
    Maintains type safety throughout construction and supports
    program composition, extension, and validation at each step.
    """
    
    def __init__(self, initial_type: DSLType = DSLType.GRID):
        """
        Initialize program builder.
        
        Args:
            initial_type: Initial input type for the program
        """
        self.initial_type = initial_type
        self.current_type = initial_type
        self.operations: List[Operation] = []
        self.build_steps: List[BuildStep] = []
        self.state = BuilderState.EMPTY
        self.error_message: Optional[str] = None
        
        # Type context stack for nested operations
        self.type_stack: List[DSLType] = [initial_type]
        
        # Validation settings
        self.validate_on_add = True
        self.allow_incomplete = True
        
    def set_input_type(self, input_type: DSLType) -> 'IncrementalProgramBuilder':
        """
        Set or change the input type for the program.
        
        Args:
            input_type: New input type
            
        Returns:
            Self for method chaining
        """
        if self.operations:
            raise ValueError("Cannot change input type after operations have been added")
        
        self.initial_type = input_type
        self.current_type = input_type
        self.type_stack = [input_type]
        
        return self
    
    def set_operations(self, operations: List[Operation]) -> 'IncrementalProgramBuilder':
        """
        Set the current operations list (for extending existing programs).
        
        Args:
            operations: List of operations to set
            
        Returns:
            Self for method chaining
        """
        self.operations = operations.copy()
        self.build_steps = []
        
        # Rebuild type context
        current_type = self.initial_type
        for i, op in enumerate(operations):
            step = BuildStep(
                operation=op,
                input_type=current_type,
                output_type=op.signature.output,
                position=i
            )
            self.build_steps.append(step)
            current_type = op.signature.output
        
        self.current_type = current_type
        self.state = BuilderState.BUILDING if operations else BuilderState.EMPTY
        
        return self
    
    def add_operation(self, 
                     operation: Union[str, Operation], 
                     *args,
                     check_compatibility: bool = True) -> 'IncrementalProgramBuilder':
        """
        Add an operation to the program.
        
        Args:
            operation: Operation name or Operation object
            args: Arguments for the operation (if any)
            check_compatibility: Whether to check type compatibility
            
        Returns:
            Self for method chaining
        """
        # Convert string to Operation if needed
        if isinstance(operation, str):
            op_name = operation
            if op_name not in PRIMITIVE_SIGNATURES:
                self._set_error(f"Unknown operation: {op_name}")
                return self
            
            signature = PRIMITIVE_SIGNATURES[op_name]
            func = PRIMITIVES.get(op_name)
            if func is None:
                self._set_error(f"No implementation found for operation: {op_name}")
                return self
            
            op = Operation(op_name, signature, func)
        else:
            op = operation
            op_name = op.name
        
        # Check type compatibility if enabled
        if check_compatibility and self.validate_on_add:
            if not self._is_compatible(op):
                compatible_ops = get_compatible_operations(self.current_type)
                self._set_error(
                    f"Operation '{op_name}' expects input type {op.signature.inputs[0]}, "
                    f"but current type is {self.current_type}. "
                    f"Compatible operations: {compatible_ops}"
                )
                return self
        
        # Record alternatives that were possible at this step
        alternatives = get_compatible_operations(self.current_type)
        
        # Create build step
        step = BuildStep(
            operation=op,
            input_type=self.current_type,
            output_type=op.signature.output,
            position=len(self.operations),
            alternatives=alternatives,
            metadata={'args': args}
        )
        
        # Add to program
        self.operations.append(op)
        self.build_steps.append(step)
        
        # Update type context
        self.current_type = op.signature.output
        self.type_stack.append(self.current_type)
        
        # Update state
        self.state = BuilderState.BUILDING
        
        return self
    
    def add_sequence(self, 
                    operations: List[Union[str, Operation]],
                    check_compatibility: bool = True) -> 'IncrementalProgramBuilder':
        """
        Add a sequence of operations.
        
        Args:
            operations: List of operations to add
            check_compatibility: Whether to check type compatibility
            
        Returns:
            Self for method chaining
        """
        for op in operations:
            if self.state == BuilderState.ERROR:
                break
            self.add_operation(op, check_compatibility=check_compatibility)
        
        return self
    
    def insert_operation(self, 
                        position: int,
                        operation: Union[str, Operation]) -> 'IncrementalProgramBuilder':
        """
        Insert operation at specific position.
        
        Args:
            position: Position to insert at
            operation: Operation to insert
            
        Returns:
            Self for method chaining
        """
        if position < 0 or position > len(self.operations):
            self._set_error(f"Invalid position: {position}")
            return self
        
        # Convert to Operation if needed
        if isinstance(operation, str):
            if operation not in PRIMITIVE_SIGNATURES:
                self._set_error(f"Unknown operation: {operation}")
                return self
            
            signature = PRIMITIVE_SIGNATURES[operation]
            func = PRIMITIVES.get(operation)
            op = Operation(operation, signature, func)
        else:
            op = operation
        
        # Insert operation
        self.operations.insert(position, op)
        
        # Rebuild build steps to maintain consistency
        self._rebuild_steps()
        
        return self
    
    def remove_operation(self, position: int) -> 'IncrementalProgramBuilder':
        """
        Remove operation at specific position.
        
        Args:
            position: Position to remove from
            
        Returns:
            Self for method chaining
        """
        if position < 0 or position >= len(self.operations):
            self._set_error(f"Invalid position: {position}")
            return self
        
        # Remove operation
        self.operations.pop(position)
        
        # Rebuild build steps
        self._rebuild_steps()
        
        return self
    
    def replace_operation(self, 
                         position: int,
                         operation: Union[str, Operation]) -> 'IncrementalProgramBuilder':
        """
        Replace operation at specific position.
        
        Args:
            position: Position to replace at
            operation: New operation
            
        Returns:
            Self for method chaining
        """
        if position < 0 or position >= len(self.operations):
            self._set_error(f"Invalid position: {position}")
            return self
        
        # Convert to Operation if needed
        if isinstance(operation, str):
            if operation not in PRIMITIVE_SIGNATURES:
                self._set_error(f"Unknown operation: {operation}")
                return self
            
            signature = PRIMITIVE_SIGNATURES[operation]
            func = PRIMITIVES.get(operation)
            op = Operation(operation, signature, func)
        else:
            op = operation
        
        # Replace operation
        self.operations[position] = op
        
        # Rebuild build steps
        self._rebuild_steps()
        
        return self
    
    def compose_with(self, other: 'IncrementalProgramBuilder') -> 'IncrementalProgramBuilder':
        """
        Compose this program with another program.
        
        Args:
            other: Other program builder to compose with
            
        Returns:
            New program builder with composed program
        """
        # Check type compatibility
        if self.current_type != other.initial_type:
            raise ValueError(
                f"Cannot compose programs: output type {self.current_type} "
                f"does not match input type {other.initial_type}"
            )
        
        # Create new builder with combined operations
        new_builder = IncrementalProgramBuilder(self.initial_type)
        new_builder.operations = self.operations + other.operations
        new_builder._rebuild_steps()
        
        return new_builder
    
    def fork(self) -> 'IncrementalProgramBuilder':
        """
        Create a copy of this builder for exploring alternatives.
        
        Returns:
            New builder with same state
        """
        new_builder = IncrementalProgramBuilder(self.initial_type)
        new_builder.operations = self.operations.copy()
        new_builder.current_type = self.current_type
        new_builder.type_stack = self.type_stack.copy()
        new_builder.state = self.state
        new_builder.validate_on_add = self.validate_on_add
        new_builder.allow_incomplete = self.allow_incomplete
        
        # Deep copy build steps
        new_builder.build_steps = []
        for step in self.build_steps:
            new_step = BuildStep(
                operation=step.operation,
                input_type=step.input_type,
                output_type=step.output_type,
                position=step.position,
                alternatives=step.alternatives.copy(),
                metadata=step.metadata.copy()
            )
            new_builder.build_steps.append(new_step)
        
        return new_builder
    
    def validate(self) -> bool:
        """
        Validate the current program.
        
        Returns:
            True if program is valid, False otherwise
        """
        if not self.operations:
            return True  # Empty program is valid
        
        try:
            # Check overall program validity
            if not validate_program(self.operations):
                self._set_error("Program failed validation")
                return False
            
            # Check type consistency
            current_type = self.initial_type
            for i, op in enumerate(self.operations):
                if op.signature.inputs and op.signature.inputs[0] != current_type:
                    self._set_error(
                        f"Type mismatch at position {i}: "
                        f"expected {op.signature.inputs[0]}, got {current_type}"
                    )
                    return False
                current_type = op.signature.output
            
            # Update current type and state
            self.current_type = current_type
            self.state = BuilderState.BUILDING
            return True
            
        except Exception as e:
            self._set_error(f"Validation error: {str(e)}")
            return False
    
    def is_complete(self, target_type: Optional[DSLType] = None) -> bool:
        """
        Check if program is complete.
        
        Args:
            target_type: Optional target output type
            
        Returns:
            True if program is complete
        """
        if not self.operations:
            return False
        
        if target_type:
            return self.current_type == target_type
        
        # Consider complete if it produces a valid output type
        return True
    
    def get_compatible_next_operations(self) -> List[str]:
        """
        Get list of operations compatible with current type.
        
        Returns:
            List of compatible operation names
        """
        return get_compatible_operations(self.current_type)
    
    def get_possible_completions(self, 
                                target_type: DSLType,
                                max_depth: int = 3) -> List[List[Operation]]:
        """
        Get possible ways to complete the program to reach target type.
        
        Args:
            target_type: Desired output type
            max_depth: Maximum additional operations to consider
            
        Returns:
            List of operation sequences that would complete the program
        """
        if self.current_type == target_type:
            return [[]]  # Already complete
        
        completions = []
        self._find_completions(
            self.current_type, target_type, [], max_depth, completions
        )
        
        return completions
    
    def build(self) -> List[Operation]:
        """
        Build and return the final program.
        
        Returns:
            List of operations in the program
        """
        if self.state == BuilderState.ERROR:
            raise ValueError(f"Cannot build program in error state: {self.error_message}")
        
        if not self.allow_incomplete and self.operations and self.state != BuilderState.COMPLETE:
            if not self.validate():
                raise ValueError("Program validation failed")
        
        self.state = BuilderState.COMPLETE
        return self.operations.copy()
    
    def get_build_trace(self) -> List[BuildStep]:
        """
        Get the trace of build steps.
        
        Returns:
            List of build steps showing program construction
        """
        return self.build_steps.copy()
    
    def get_program_signature(self) -> str:
        """
        Get a signature representing the program structure.
        
        Returns:
            String signature of the program
        """
        if not self.operations:
            return f"{self.initial_type.value} -> {self.current_type.value}"
        
        op_names = [op.name for op in self.operations]
        return f"{self.initial_type.value} -> {' -> '.join(op_names)} -> {self.current_type.value}"
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the program.
        
        Returns:
            Dictionary of program statistics
        """
        if not self.operations:
            return {
                'length': 0,
                'input_type': self.initial_type.value,
                'output_type': self.current_type.value,
                'is_valid': True,
                'is_complete': False
            }
        
        # Count operation types
        op_counts = {}
        for op in self.operations:
            op_counts[op.name] = op_counts.get(op.name, 0) + 1
        
        # Get type progression
        type_progression = [self.initial_type.value]
        for step in self.build_steps:
            type_progression.append(step.output_type.value)
        
        return {
            'length': len(self.operations),
            'input_type': self.initial_type.value,
            'output_type': self.current_type.value,
            'operation_counts': op_counts,
            'type_progression': type_progression,
            'is_valid': self.validate(),
            'is_complete': self.state == BuilderState.COMPLETE,
            'build_steps': len(self.build_steps)
        }
    
    def _is_compatible(self, operation: Operation) -> bool:
        """Check if operation is compatible with current type."""
        if not operation.signature.inputs:
            return True  # No input requirements
        
        return operation.signature.inputs[0] == self.current_type
    
    def _set_error(self, message: str):
        """Set error state with message."""
        self.state = BuilderState.ERROR
        self.error_message = message
    
    def _rebuild_steps(self):
        """Rebuild build steps after structural changes."""
        self.build_steps = []
        current_type = self.initial_type
        
        for i, op in enumerate(self.operations):
            alternatives = get_compatible_operations(current_type)
            
            step = BuildStep(
                operation=op,
                input_type=current_type,
                output_type=op.signature.output,
                position=i,
                alternatives=alternatives
            )
            
            self.build_steps.append(step)
            current_type = op.signature.output
        
        self.current_type = current_type
        
        # Update type stack
        self.type_stack = [self.initial_type]
        for step in self.build_steps:
            self.type_stack.append(step.output_type)
    
    def _find_completions(self, 
                         current_type: DSLType,
                         target_type: DSLType,
                         current_path: List[Operation],
                         max_depth: int,
                         results: List[List[Operation]]):
        """Recursively find completion paths."""
        if max_depth == 0 or current_type == target_type:
            if current_type == target_type:
                results.append(current_path.copy())
            return
        
        # Get compatible operations
        compatible_ops = get_compatible_operations(current_type)
        
        for op_name in compatible_ops:
            if op_name in PRIMITIVE_SIGNATURES:
                signature = PRIMITIVE_SIGNATURES[op_name]
                func = PRIMITIVES.get(op_name)
                if func:
                    op = Operation(op_name, signature, func)
                    new_path = current_path + [op]
                    self._find_completions(
                        signature.output, target_type, new_path, max_depth - 1, results
                    )
    
    def __repr__(self) -> str:
        """String representation of the builder."""
        op_names = [op.name for op in self.operations]
        return f"ProgramBuilder({self.get_program_signature()}, ops={op_names})"