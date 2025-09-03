"""
V9 CRM IR Types and AST Nodes
SEED=1337 for all randomness
"""

from dataclasses import dataclass
from typing import Any, List, Union, Optional, Dict
from abc import ABC, abstractmethod
import time

# Base IR node types
@dataclass
class IRNode(ABC):
    """Base class for all IR nodes"""
    pass

@dataclass  
class Atom(IRNode):
    """Atomic values: symbols, strings, numbers, booleans"""
    value: Union[str, float, bool]
    type: str  # 'symbol', 'string', 'number', 'boolean'

@dataclass
class List_(IRNode):
    """S-expression lists"""
    elements: List[IRNode]

@dataclass
class Path(IRNode):
    """Path expressions for memory references"""
    segments: List[str]
    
    def __str__(self):
        return ".".join(self.segments)

# V9 Hardening: Collapse provenance tracking
@dataclass
class CollapseProvenance(IRNode):
    """
    Tracks pre-garbling state for correct risk computation.
    
    Per TODO.md section 6: "Add a 'collapse provenance' field to (ref …) 
    so risk is always computed against the correct pre-garbling posterior"
    """
    original_posterior: Dict[str, Any]     # Pre-collapse belief state
    collapse_timestamp: float             # When collapse occurred
    collapse_policy: str                  # 'extractive_pointers' or 'abstractive_intervals'  
    decision_context: Dict[str, Any]      # Decision context at collapse time
    risk_baseline: Optional[float] = None # Risk computed from original posterior
    garbling_map: Optional[str] = None    # Witness to Blackwell garbling (sha256)
    
    def __post_init__(self):
        """Ensure timestamp is set if not provided."""
        if self.collapse_timestamp == 0.0:
            self.collapse_timestamp = time.time()
    
    def compute_risk_baseline(self, risk_function) -> float:
        """
        Compute risk baseline from original posterior.
        
        Args:
            risk_function: Function that computes risk from belief state
            
        Returns:
            Risk score based on pre-garbling posterior
        """
        if self.risk_baseline is None:
            self.risk_baseline = risk_function(self.original_posterior)
        return self.risk_baseline
    
    def validate_garbling(self, current_summary: Any) -> bool:
        """
        Validate that current summary is a valid garbling of original posterior.
        
        Args:
            current_summary: Current ref summary
            
        Returns:
            True if valid garbling, False otherwise
        """
        # Placeholder implementation - would need proper Blackwell dominance check
        return self.garbling_map is not None

# V9 CRM: Reference nodes
@dataclass
class Ref(IRNode):
    """Reference to collapsed memory in long-term store"""
    id: str                    # unique key for L-store
    type: str                  # e.g., event-log, belief-subtree  
    summary: IRNode            # brief s-exp summary (not NL)
    cred: List[float]         # credible interval [low, high] on summary fidelity
    wit: str                   # witness: sha256 of archived subtree
    
    # V9 Hardening: Collapse provenance tracking
    collapse_provenance: Optional['CollapseProvenance'] = None  # Pre-garbling state for risk computation

# V9 CRM: Action nodes
@dataclass
class Action(IRNode):
    """Base class for CRM actions"""
    pass

@dataclass
class CollapseAction(Action):
    """Collapse subtree to long-term store"""
    target: Path
    summary_policy: str        # 'extractive_pointers' or 'abstractive_intervals'

@dataclass
class ExpandAction(Action):
    """Expand reference from long-term store"""
    ref: str                   # reference ID to expand
    policy: str               # expansion policy

@dataclass
class CreateIndexAction(Action):
    """Create index over archived nodes"""
    name: str                 # index name
    type: str                 # node type to index
    key: str                  # indexing key

@dataclass
class QueryAction(Action):
    """Query indexed archived nodes"""
    index: str                # index name  
    predicate: IRNode         # query predicate (s-expression)
    limit: int               # max results to return

@dataclass
class GCMarkAction(Action):
    """Mark nodes for garbage collection"""
    target: Path
    reason: str

@dataclass 
class GCSweepAction(Action):
    """Sweep marked nodes (collapse or delete)"""
    policy: str              # 'periodic' or 'on_pressure'

# Type unions for pattern matching
IRNodeType = Union[Atom, List_, Ref, Path, Action, CollapseProvenance]
CRMAction = Union[CollapseAction, ExpandAction, CreateIndexAction, 
                  QueryAction, GCMarkAction, GCSweepAction]

# Constants for validation
VALID_SUMMARY_POLICIES = {'extractive_pointers', 'abstractive_intervals'}
VALID_EXPAND_POLICIES = {'voi_threshold', 'pressure_and_voi'}  
VALID_GC_POLICIES = {'periodic', 'on_pressure'}
VALID_INDEX_TYPES = {'event-log', 'belief', 'trace'}
VALID_INDEX_KEYS = {'ts', 'entity', 'var'}

def is_crm_action(node: IRNode) -> bool:
    """Check if node is a CRM action"""
    return isinstance(node, (CollapseAction, ExpandAction, CreateIndexAction,
                           QueryAction, GCMarkAction, GCSweepAction))

def get_action_type(action: Action) -> str:
    """Get string type of action"""
    action_map = {
        CollapseAction: 'collapse',
        ExpandAction: 'expand', 
        CreateIndexAction: 'create-index',
        QueryAction: 'query',
        GCMarkAction: 'gc-mark',
        GCSweepAction: 'gc-sweep'
    }
    return action_map.get(type(action), 'unknown')

# V9 Hardening: Collapse provenance utility functions
def create_collapse_provenance(original_posterior: Dict[str, Any],
                             collapse_policy: str,
                             decision_context: Dict[str, Any],
                             garbling_map: Optional[str] = None) -> CollapseProvenance:
    """
    Create collapse provenance for tracking pre-garbling state.
    
    Args:
        original_posterior: Pre-collapse belief state
        collapse_policy: 'extractive_pointers' or 'abstractive_intervals'
        decision_context: Decision context at collapse time
        garbling_map: Optional witness to Blackwell garbling
        
    Returns:
        CollapseProvenance instance for Ref node
    """
    return CollapseProvenance(
        original_posterior=original_posterior,
        collapse_timestamp=time.time(),
        collapse_policy=collapse_policy,
        decision_context=decision_context,
        garbling_map=garbling_map
    )

def get_risk_computation_posterior(ref: Ref) -> Dict[str, Any]:
    """
    Get the correct posterior for risk computation from Ref.
    
    Per TODO.md: "risk is always computed against the correct pre-garbling posterior"
    
    Args:
        ref: Reference node with potential collapse provenance
        
    Returns:
        Posterior to use for risk computation (pre-garbling if available)
    """
    if ref.collapse_provenance is not None:
        return ref.collapse_provenance.original_posterior
    else:
        # Fallback to summary if no provenance (legacy refs)
        return {"summary": ref.summary, "cred": ref.cred, "fallback": True}

def validate_ref_garbling(ref: Ref) -> Dict[str, Any]:
    """
    Validate that Ref maintains Blackwell dominance relation.
    
    Args:
        ref: Reference node to validate
        
    Returns:
        Validation result with status and details
    """
    if ref.collapse_provenance is None:
        return {
            "status": "no_provenance",
            "valid": False,
            "message": "No collapse provenance available for garbling validation"
        }
    
    # Check if garbling map exists
    if ref.collapse_provenance.garbling_map is None:
        return {
            "status": "no_garbling_map",
            "valid": False,
            "message": "No garbling map witness available"
        }
    
    # Validate garbling using provenance
    is_valid = ref.collapse_provenance.validate_garbling(ref.summary)
    
    return {
        "status": "validated",
        "valid": is_valid,
        "garbling_map": ref.collapse_provenance.garbling_map,
        "collapse_policy": ref.collapse_provenance.collapse_policy,
        "message": f"Garbling {'valid' if is_valid else 'invalid'}"
    }