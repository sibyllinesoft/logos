"""
V11 CRM IR Types and AST Nodes with Human-Prior Integration
SEED=1337 for all randomness
"""

from dataclasses import dataclass
from typing import Any, List, Union, Optional, Dict, Tuple
from abc import ABC
import time
import hashlib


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


# V11 Human-Prior Integration: Human guidance as read-only evidence
@dataclass
class HumanPrior(IRNode):
    """
    Human guidance provided as read-only evidence for ARC reasoning.
    
    V11 Integration: Human priors are evidence only - they cannot directly
    modify world state but can influence action ranking through Q-value scoring.
    
    Safety Requirements:
    - Dominance=0: No action can dominate purely due to hint presence
    - Rank stability: Decision must be stable with/without hint consideration
    - Read-only: Human priors cannot trigger world actions directly
    """
    
    hint_id: str  # Unique identifier for this hint
    content: IRNode  # The actual hint content (s-expression)
    confidence: float  # Human confidence in the hint [0.0, 1.0]
    scope: List[str]  # Which aspects this hint applies to
    timestamp: float  # When this hint was provided
    source: str  # Source identifier (for audit trail)
    wit: str  # SHA256 witness hash for verification
    
    def __post_init__(self):
        """Generate witness hash if not provided."""
        if not self.wit:
            content_str = f"{self.hint_id}:{self.content}:{self.confidence}:{self.timestamp}"
            self.wit = hashlib.sha256(content_str.encode()).hexdigest()
    
    def is_applicable_to(self, context: Dict[str, Any]) -> bool:
        """
        Check if this human prior is applicable to the given context.
        
        Args:
            context: Current reasoning context
            
        Returns:
            True if hint should be considered in current context
        """
        if not self.scope:
            return True  # Global hint
        
        # Check if any scope element matches context keys
        context_keys = set(context.keys())
        scope_set = set(self.scope)
        return len(context_keys.intersection(scope_set)) > 0
    
    def get_evidence_strength(self) -> float:
        """
        Calculate evidence strength for Bayesian integration.
        
        Returns:
            Evidence strength based on confidence and recency
        """
        # Base strength from confidence
        base_strength = self.confidence
        
        # Decay based on age (optional time-based decay)
        current_time = time.time()
        age_hours = (current_time - self.timestamp) / 3600.0
        decay_factor = max(0.1, 1.0 - (age_hours * 0.01))  # 1% decay per hour
        
        return base_strength * decay_factor


# V9 Hardening: Collapse provenance tracking
@dataclass
class CollapseProvenance(IRNode):
    """
    Tracks pre-garbling state for correct risk computation.

    Per TODO.md section 6: "Add a 'collapse provenance' field to (ref …)
    so risk is always computed against the correct pre-garbling posterior"
    """

    original_posterior: Dict[str, Any]  # Pre-collapse belief state
    collapse_timestamp: float  # When collapse occurred
    collapse_policy: str  # 'extractive_pointers' or 'abstractive_intervals'
    decision_context: Dict[str, Any]  # Decision context at collapse time
    risk_baseline: Optional[float] = None  # Risk computed from original posterior
    garbling_map: Optional[str] = None  # Witness to Blackwell garbling (sha256)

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

    id: str  # unique key for L-store
    type: str  # e.g., event-log, belief-subtree
    summary: IRNode  # brief s-exp summary (not NL)
    cred: List[float]  # credible interval [low, high] on summary fidelity
    wit: str  # witness: sha256 of archived subtree

    # V9 Hardening: Collapse provenance tracking
    collapse_provenance: Optional["CollapseProvenance"] = (
        None  # Pre-garbling state for risk computation
    )


# V9 CRM: Action nodes
@dataclass
class Action(IRNode):
    """Base class for CRM actions"""

    pass


@dataclass
class CollapseAction(Action):
    """Collapse subtree to long-term store"""

    target: Path
    summary_policy: str  # 'extractive_pointers' or 'abstractive_intervals'


@dataclass
class ExpandAction(Action):
    """Expand reference from long-term store"""

    ref: str  # reference ID to expand
    policy: str  # expansion policy


@dataclass
class CreateIndexAction(Action):
    """Create index over archived nodes"""

    name: str  # index name
    type: str  # node type to index
    key: str  # indexing key


@dataclass
class QueryAction(Action):
    """Query indexed archived nodes"""

    index: str  # index name
    predicate: IRNode  # query predicate (s-expression)
    limit: int  # max results to return


@dataclass
class GCMarkAction(Action):
    """Mark nodes for garbage collection"""

    target: Path
    reason: str


@dataclass
class GCSweepAction(Action):
    """Sweep marked nodes (collapse or delete)"""

    policy: str  # 'periodic' or 'on_pressure'


# V11 Human-Prior Integration: Epistemic action for consulting human guidance
@dataclass
class ConsultPriorAction(Action):
    """
    Epistemic action to consult human prior guidance.
    
    V11 Integration: This is a pure epistemic action that requests the system
    to consider human priors in the current reasoning context. It does not
    directly modify world state but influences evidence integration.
    
    Safety Requirements:
    - Must be validated through Decision-Invariance Gate
    - Cannot cause dominance violations
    - Must maintain rank stability when applied
    """
    
    context: Dict[str, Any]  # Current reasoning context
    scope_filter: Optional[List[str]] = None  # Filter hints by scope
    confidence_threshold: float = 0.0  # Minimum confidence to consider
    max_hints: int = 5  # Maximum number of hints to consider
    
    def get_applicable_priors(self, available_priors: List[HumanPrior]) -> List[HumanPrior]:
        """
        Get human priors applicable to this consultation request.
        
        Args:
            available_priors: Available human priors in the system
            
        Returns:
            List of applicable priors sorted by relevance
        """
        applicable = []
        
        for prior in available_priors:
            # Check confidence threshold
            if prior.confidence < self.confidence_threshold:
                continue
            
            # Check scope filter
            if self.scope_filter and not any(scope in prior.scope for scope in self.scope_filter):
                continue
            
            # Check context applicability
            if prior.is_applicable_to(self.context):
                applicable.append(prior)
        
        # Sort by evidence strength (confidence * recency)
        applicable.sort(key=lambda p: p.get_evidence_strength(), reverse=True)
        
        # Limit to max_hints
        return applicable[:self.max_hints]


# Type unions for pattern matching
IRNodeType = Union[Atom, List_, Ref, Path, Action, CollapseProvenance, HumanPrior]
CRMAction = Union[
    CollapseAction,
    ExpandAction,
    CreateIndexAction,
    QueryAction,
    GCMarkAction,
    GCSweepAction,
    ConsultPriorAction,
]

# Constants for validation
VALID_SUMMARY_POLICIES = {"extractive_pointers", "abstractive_intervals"}
VALID_EXPAND_POLICIES = {"voi_threshold", "pressure_and_voi"}
VALID_GC_POLICIES = {"periodic", "on_pressure"}
VALID_INDEX_TYPES = {"event-log", "belief", "trace"}
VALID_INDEX_KEYS = {"ts", "entity", "var"}


def is_crm_action(node: IRNode) -> bool:
    """Check if node is a CRM action"""
    return isinstance(
        node,
        (
            CollapseAction,
            ExpandAction,
            CreateIndexAction,
            QueryAction,
            GCMarkAction,
            GCSweepAction,
            ConsultPriorAction,
        ),
    )


def get_action_type(action: Action) -> str:
    """Get string type of action"""
    action_map = {
        CollapseAction: "collapse",
        ExpandAction: "expand",
        CreateIndexAction: "create-index",
        QueryAction: "query",
        GCMarkAction: "gc-mark",
        GCSweepAction: "gc-sweep",
        ConsultPriorAction: "consult-prior",
    }
    return action_map.get(type(action), "unknown")


# V9 Hardening: Collapse provenance utility functions
def create_collapse_provenance(
    original_posterior: Dict[str, Any],
    collapse_policy: str,
    decision_context: Dict[str, Any],
    garbling_map: Optional[str] = None,
) -> CollapseProvenance:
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
        garbling_map=garbling_map,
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
            "message": "No collapse provenance available for garbling validation",
        }

    # Check if garbling map exists
    if ref.collapse_provenance.garbling_map is None:
        return {
            "status": "no_garbling_map",
            "valid": False,
            "message": "No garbling map witness available",
        }

    # Validate garbling using provenance
    is_valid = ref.collapse_provenance.validate_garbling(ref.summary)

    return {
        "status": "validated",
        "valid": is_valid,
        "garbling_map": ref.collapse_provenance.garbling_map,
        "collapse_policy": ref.collapse_provenance.collapse_policy,
        "message": f"Garbling {'valid' if is_valid else 'invalid'}",
    }


# V11 Human-Prior Integration Utility Functions

def create_human_prior(
    hint_id: str,
    content: IRNode,
    confidence: float,
    scope: List[str],
    source: str = "human"
) -> HumanPrior:
    """
    Create a human prior with automatic witness generation.
    
    Args:
        hint_id: Unique identifier for the hint
        content: The hint content as an s-expression
        confidence: Human confidence level [0.0, 1.0]
        scope: Scope of applicability
        source: Source identifier for audit
        
    Returns:
        HumanPrior instance with computed witness hash
    """
    return HumanPrior(
        hint_id=hint_id,
        content=content,
        confidence=confidence,
        scope=scope,
        timestamp=time.time(),
        source=source,
        wit=""  # Will be auto-generated in __post_init__
    )


def validate_human_prior(prior: HumanPrior) -> Dict[str, Any]:
    """
    Validate human prior for safety and integrity.
    
    Args:
        prior: HumanPrior to validate
        
    Returns:
        Validation result with status and details
    """
    issues = []
    
    # Check confidence bounds
    if not (0.0 <= prior.confidence <= 1.0):
        issues.append("Confidence must be in [0.0, 1.0]")
    
    # Check hint_id is non-empty
    if not prior.hint_id or not prior.hint_id.strip():
        issues.append("hint_id cannot be empty")
    
    # Check timestamp is reasonable (not too far in future)
    current_time = time.time()
    if prior.timestamp > current_time + 3600:  # 1 hour tolerance
        issues.append("Timestamp cannot be more than 1 hour in the future")
    
    # Verify witness hash
    content_str = f"{prior.hint_id}:{prior.content}:{prior.confidence}:{prior.timestamp}"
    expected_hash = hashlib.sha256(content_str.encode()).hexdigest()
    if prior.wit != expected_hash:
        issues.append(f"Invalid witness hash: expected {expected_hash}, got {prior.wit}")
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "hint_id": prior.hint_id,
        "confidence": prior.confidence,
        "evidence_strength": prior.get_evidence_strength()
    }


def create_consult_prior_action(
    context: Dict[str, Any],
    scope_filter: Optional[List[str]] = None,
    confidence_threshold: float = 0.0,
    max_hints: int = 5
) -> ConsultPriorAction:
    """
    Create a consult-prior epistemic action.
    
    Args:
        context: Current reasoning context
        scope_filter: Optional scope filter for hints
        confidence_threshold: Minimum confidence threshold
        max_hints: Maximum number of hints to consider
        
    Returns:
        ConsultPriorAction instance
    """
    return ConsultPriorAction(
        context=context,
        scope_filter=scope_filter,
        confidence_threshold=confidence_threshold,
        max_hints=max_hints
    )


def is_epistemic_action(action: Action) -> bool:
    """
    Check if action is purely epistemic (no world state changes).
    
    Args:
        action: Action to check
        
    Returns:
        True if action is epistemic-only
    """
    return isinstance(action, (QueryAction, ConsultPriorAction))


def extract_human_priors_from_context(context: Dict[str, Any]) -> List[HumanPrior]:
    """
    Extract HumanPrior instances from reasoning context.
    
    Args:
        context: Reasoning context that may contain human priors
        
    Returns:
        List of HumanPrior instances found in context
    """
    priors = []
    
    # Look for priors in various context keys
    for key, value in context.items():
        if isinstance(value, HumanPrior):
            priors.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, HumanPrior):
                    priors.append(item)
        elif isinstance(value, dict) and "human_priors" in value:
            human_prior_list = value["human_priors"]
            if isinstance(human_prior_list, list):
                for prior in human_prior_list:
                    if isinstance(prior, HumanPrior):
                        priors.append(prior)
    
    return priors
