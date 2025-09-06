"""
Mock LRM types for testing without torch dependencies
"""

from dataclasses import dataclass
from typing import Any, List, Union

@dataclass
class IRNode:
    """Mock IR Node"""
    value: Any = None

@dataclass  
class Atom:
    """Mock Atom type"""
    value: Any = None

@dataclass
class List_:
    """Mock List type"""
    items: List[Any] = None
    
@dataclass
class HumanPrior:
    """Mock Human Prior type"""
    value: Any = None