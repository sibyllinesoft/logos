"""
Typed Grammar Definitions for ARC DSL

This module defines the formal grammar and type system for composing
ARC transformation programs. It provides type checking and program
validation to ensure operations are applied correctly.
"""

from typing import List, Dict, Any, Union, Callable, Optional, Type
from dataclasses import dataclass
from enum import Enum
import numpy as np


class DSLType(Enum):
    """Base types in the ARC DSL type system."""
    GRID = "Grid"
    OBJECT = "Object" 
    OBJECT_LIST = "ObjectList"
    COLOR = "Color"
    BOOLEAN = "Boolean"
    INTEGER = "Integer"
    COORDINATE = "Coordinate"
    DIRECTION = "Direction"
    PROGRAM = "Program"


@dataclass
class TypeSignature:
    """Type signature for DSL operations."""
    inputs: List[DSLType]
    output: DSLType
    name: str
    description: str = ""


class Operation:
    """Base class for DSL operations with type information."""
    
    def __init__(self, name: str, signature: TypeSignature, func: Callable):
        self.name = name
        self.signature = signature  
        self.func = func
    
    def __call__(self, *args):
        # Type checking could be added here
        return self.func(*args)
    
    def check_types(self, args: List[Any]) -> bool:
        """Check if arguments match expected types."""
        if len(args) != len(self.signature.inputs):
            return False
        
        for arg, expected_type in zip(args, self.signature.inputs):
            if not self._check_single_type(arg, expected_type):
                return False
        
        return True
    
    def _check_single_type(self, arg: Any, expected_type: DSLType) -> bool:
        """Check if single argument matches expected type."""
        if expected_type == DSLType.GRID:
            return isinstance(arg, np.ndarray) and arg.ndim == 2
        elif expected_type == DSLType.OBJECT:
            return isinstance(arg, dict) and ('mask' in arg or 'points' in arg)
        elif expected_type == DSLType.OBJECT_LIST:
            return (isinstance(arg, list) and 
                   all(isinstance(obj, dict) for obj in arg))
        elif expected_type == DSLType.COLOR:
            return isinstance(arg, int) and 0 <= arg <= 9
        elif expected_type == DSLType.BOOLEAN:
            return isinstance(arg, bool)
        elif expected_type == DSLType.INTEGER:
            return isinstance(arg, int)
        elif expected_type == DSLType.COORDINATE:
            return (isinstance(arg, tuple) and len(arg) == 2 and
                   all(isinstance(x, int) for x in arg))
        elif expected_type == DSLType.DIRECTION:
            return arg in ['up', 'down', 'left', 'right', 'horizontal', 'vertical']
        elif expected_type == DSLType.PROGRAM:
            return isinstance(arg, list)
        
        return False


# Define type signatures for all DSL primitives
PRIMITIVE_SIGNATURES = {
    'segment': TypeSignature(
        inputs=[DSLType.GRID],
        output=DSLType.OBJECT_LIST,
        name='segment',
        description='Segment grid into objects'
    ),
    
    'components': TypeSignature(
        inputs=[DSLType.GRID, DSLType.COLOR],
        output=DSLType.OBJECT_LIST,
        name='components',
        description='Find connected components of specified color'
    ),
    
    'bbox': TypeSignature(
        inputs=[DSLType.OBJECT],
        output=DSLType.COORDINATE,
        name='bbox',
        description='Get bounding box of object'
    ),
    
    'centroid': TypeSignature(
        inputs=[DSLType.OBJECT],
        output=DSLType.COORDINATE,
        name='centroid', 
        description='Get centroid of object'
    ),
    
    'size': TypeSignature(
        inputs=[DSLType.OBJECT],
        output=DSLType.INTEGER,
        name='size',
        description='Get size of object'
    ),
    
    'argmax': TypeSignature(
        inputs=[DSLType.OBJECT_LIST],
        output=DSLType.OBJECT,
        name='argmax',
        description='Find object with maximum property value'
    ),
    
    'map_colors': TypeSignature(
        inputs=[DSLType.GRID],
        output=DSLType.GRID,
        name='map_colors',
        description='Apply color mapping to grid'
    ),
    
    'mirror': TypeSignature(
        inputs=[DSLType.GRID, DSLType.DIRECTION],
        output=DSLType.GRID,
        name='mirror',
        description='Mirror grid along axis'
    ),
    
    'rotate': TypeSignature(
        inputs=[DSLType.GRID, DSLType.INTEGER],
        output=DSLType.GRID,
        name='rotate',
        description='Rotate grid by angle'
    ),
    
    'translate': TypeSignature(
        inputs=[DSLType.GRID, DSLType.COORDINATE],
        output=DSLType.GRID,
        name='translate',
        description='Translate grid by offset'
    ),
    
    'grow': TypeSignature(
        inputs=[DSLType.GRID, DSLType.OBJECT, DSLType.INTEGER],
        output=DSLType.GRID,
        name='grow',
        description='Grow object by specified steps'
    ),
    
    'fill': TypeSignature(
        inputs=[DSLType.GRID, DSLType.OBJECT, DSLType.COLOR],
        output=DSLType.GRID,
        name='fill',
        description='Fill object with color'
    ),
}


class ProgramBuilder:
    """Builder for constructing typed DSL programs."""
    
    def __init__(self):
        self.operations: List[Operation] = []
        self.current_type: Optional[DSLType] = None
    
    def add_operation(self, op_name: str, *args) -> 'ProgramBuilder':
        """Add operation to program with type checking."""
        if op_name not in PRIMITIVE_SIGNATURES:
            raise ValueError(f"Unknown operation: {op_name}")
        
        signature = PRIMITIVE_SIGNATURES[op_name]
        
        # Create operation (would need to import actual functions)
        operation = Operation(op_name, signature, lambda *x: None)  # Placeholder
        
        # Type check would go here
        self.operations.append(operation)
        self.current_type = signature.output
        
        return self
    
    def build(self) -> List[Operation]:
        """Build the final program."""
        return self.operations.copy()


def parse_program(program_str: str) -> List[Operation]:
    """
    Parse a program string into a list of typed operations.
    
    Args:
        program_str: String representation of program
        
    Returns:
        List of Operation objects
    """
    # This is a simplified parser - would need full implementation
    operations = []
    lines = program_str.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        # Parse operation name and arguments
        parts = line.split('(')
        if len(parts) < 2:
            continue
            
        op_name = parts[0].strip()
        args_str = parts[1].rstrip(')')
        
        if op_name in PRIMITIVE_SIGNATURES:
            signature = PRIMITIVE_SIGNATURES[op_name]
            operation = Operation(op_name, signature, lambda *x: None)
            operations.append(operation)
    
    return operations


def validate_program(operations: List[Operation]) -> bool:
    """
    Validate that a program is well-typed.
    
    Args:
        operations: List of operations to validate
        
    Returns:
        True if program is valid, False otherwise
    """
    if not operations:
        return True
    
    # Check that types compose correctly
    current_type = DSLType.GRID  # Assume programs start with grid input
    
    for op in operations:
        if not op.signature.inputs:
            continue
            
        expected_input = op.signature.inputs[0]  # First input type
        if current_type != expected_input:
            return False
        
        current_type = op.signature.output
    
    return True


def get_compatible_operations(input_type: DSLType) -> List[str]:
    """
    Get list of operations that can take the given type as input.
    
    Args:
        input_type: Type to find compatible operations for
        
    Returns:
        List of compatible operation names
    """
    compatible = []
    
    for op_name, signature in PRIMITIVE_SIGNATURES.items():
        if signature.inputs and signature.inputs[0] == input_type:
            compatible.append(op_name)
    
    return compatible


def program_to_string(operations: List[Operation]) -> str:
    """
    Convert program to readable string representation.
    
    Args:
        operations: List of operations
        
    Returns:
        String representation of program
    """
    lines = []
    for op in operations:
        lines.append(f"{op.name}(...)")  # Would need full argument serialization
    
    return '\n'.join(lines)


# Grammar production rules for program generation
GRAMMAR_RULES = {
    'Program': ['Operation', 'Operation Program'],
    'Operation': ['PrimitiveOp', 'CompositeOp'],
    'PrimitiveOp': list(PRIMITIVE_SIGNATURES.keys()),
    'CompositeOp': ['compose(Operation, Operation)'],
}


def generate_programs(max_depth: int = 3) -> List[List[Operation]]:
    """
    Generate valid programs up to specified depth using grammar rules.
    
    Args:
        max_depth: Maximum program depth/length
        
    Returns:
        List of valid programs
    """
    programs = []
    
    # This would implement grammar-based program generation
    # For now, return empty list as placeholder
    
    return programs


__all__ = [
    'DSLType', 'TypeSignature', 'Operation', 'ProgramBuilder',
    'PRIMITIVE_SIGNATURES', 'parse_program', 'validate_program',
    'get_compatible_operations', 'program_to_string', 'generate_programs'
]