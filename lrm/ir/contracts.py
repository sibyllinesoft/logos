"""
IR Contracts System for Cognitive Games Hardening
S-expression only grammar with cognitive ops as first-class operations
SEED=1337 for all randomness
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Any, Set, Tuple
from enum import Enum
import hashlib
import json
from abc import ABC, abstractmethod

from .types import IRNode, Atom, List_, Ref, Path, Action


class CognitiveOpType(Enum):
    """First-class cognitive operations"""
    COLLAPSE = "collapse"
    EXPAND = "expand" 
    CREATE_INDEX = "create-index"
    QUERY = "query"
    GC_MARK = "gc-mark"
    GC_SWEEP = "gc-sweep"
    ASK_ORACLE = "ask-oracle"


@dataclass
class TypeLattice:
    """Type lattice for monotonic refinement checking"""
    
    # Type hierarchy: bottom -> ... -> top
    type_order: Dict[str, int] = field(default_factory=lambda: {
        "⊥": 0,  # bottom type
        "unknown": 1,
        "number": 2,
        "real": 3,
        "interval": 4,
        "belief": 5,
        "event": 6,
        "trace": 7,
        "event-log": 8,
        "⊤": 9  # top type
    })
    
    def is_subtype(self, sub: str, super_: str) -> bool:
        """Check if sub is a subtype of super_ (sub ⊑ super_)"""
        return self.type_order.get(sub, 0) <= self.type_order.get(super_, 9)
    
    def meet(self, t1: str, t2: str) -> str:
        """Compute greatest lower bound (meet) of two types"""
        order1, order2 = self.type_order.get(t1, 0), self.type_order.get(t2, 0)
        min_order = min(order1, order2)
        for typ, order in self.type_order.items():
            if order == min_order:
                return typ
        return "⊥"
    
    def join(self, t1: str, t2: str) -> str:
        """Compute least upper bound (join) of two types"""
        order1, order2 = self.type_order.get(t1, 0), self.type_order.get(t2, 0)
        max_order = max(order1, order2)
        for typ, order in self.type_order.items():
            if order == max_order:
                return typ
        return "⊤"


@dataclass
class CostVector:
    """Cost vector (Δt, ΔE, Δ$, Δrisk) per action"""
    delta_t: float  # milliseconds
    delta_e: float  # energy (normalized)
    delta_cost: float  # USD
    delta_risk: float  # risk penalty
    
    def __add__(self, other: 'CostVector') -> 'CostVector':
        return CostVector(
            self.delta_t + other.delta_t,
            self.delta_e + other.delta_e,
            self.delta_cost + other.delta_cost,
            self.delta_risk + other.delta_risk
        )
    
    def __ge__(self, other: 'CostVector') -> bool:
        """Pointwise comparison for Blackwell dominance"""
        return (self.delta_t >= other.delta_t and
                self.delta_e >= other.delta_e and
                self.delta_cost >= other.delta_cost and
                self.delta_risk >= other.delta_risk)
    
    def dominates(self, other: 'CostVector') -> bool:
        """Strict dominance: self > other in all dimensions"""
        return (self.delta_t > other.delta_t and
                self.delta_e > other.delta_e and
                self.delta_cost > other.delta_cost and
                self.delta_risk > other.delta_risk)


@dataclass
class InformationValue:
    """Information content for Blackwell dominance checking"""
    entropy: float
    precision: float
    coverage: float
    
    def __le__(self, other: 'InformationValue') -> bool:
        """Blackwell ordering: info(a) ⪯ info(b)"""
        return (self.entropy <= other.entropy and
                self.precision <= other.precision and
                self.coverage <= other.coverage)
    
    def __eq__(self, other: 'InformationValue') -> bool:
        return (self.entropy == other.entropy and
                self.precision == other.precision and
                self.coverage == other.coverage)


@dataclass
class ProvenanceRecord:
    """Provenance tracking with hash verification"""
    ref_id: str
    parent_hashes: List[str]
    operation: str
    timestamp: str
    witness_hash: str
    
    def compute_hash(self) -> str:
        """Compute SHA256 hash of provenance record"""
        data = {
            'ref_id': self.ref_id,
            'parent_hashes': sorted(self.parent_hashes),  # canonical order
            'operation': self.operation,
            'timestamp': self.timestamp
        }
        content = json.dumps(data, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()
    
    def verify_hash(self) -> bool:
        """Verify witness hash matches computed hash"""
        return self.witness_hash == self.compute_hash()


@dataclass
class MonotonicityConstraint:
    """Constraint for monotonic refinement enforcement"""
    ref_id: str
    old_summary: IRNode
    new_summary: IRNode
    old_type: str
    new_type: str
    old_cred: Tuple[float, float]
    new_cred: Tuple[float, float]
    
    def is_valid_refinement(self, lattice: TypeLattice) -> bool:
        """Check if refinement preserves monotonicity"""
        # Type must be refined (subtype relation)
        if not lattice.is_subtype(self.new_type, self.old_type):
            return False
        
        # Credibility interval can only narrow
        old_width = self.old_cred[1] - self.old_cred[0] 
        new_width = self.new_cred[1] - self.new_cred[0]
        if new_width > old_width:
            return False
            
        # New interval must be contained in old interval
        if (self.new_cred[0] < self.old_cred[0] or 
            self.new_cred[1] > self.old_cred[1]):
            return False
            
        return True


class SGrammarContract:
    """S-expression grammar contract enforcer"""
    
    @staticmethod
    def validate_cognitive_op(op_type: CognitiveOpType, args: Dict[str, Any]) -> bool:
        """Validate cognitive operation grammar"""
        if op_type == CognitiveOpType.COLLAPSE:
            return SGrammarContract._validate_collapse_args(args)
        elif op_type == CognitiveOpType.EXPAND:
            return SGrammarContract._validate_expand_args(args)
        elif op_type == CognitiveOpType.CREATE_INDEX:
            return SGrammarContract._validate_create_index_args(args)
        elif op_type == CognitiveOpType.QUERY:
            return SGrammarContract._validate_query_args(args)
        elif op_type == CognitiveOpType.GC_MARK:
            return SGrammarContract._validate_gc_mark_args(args)
        elif op_type == CognitiveOpType.GC_SWEEP:
            return SGrammarContract._validate_gc_sweep_args(args)
        elif op_type == CognitiveOpType.ASK_ORACLE:
            return SGrammarContract._validate_ask_oracle_args(args)
        else:
            return False
    
    @staticmethod
    def _validate_collapse_args(args: Dict[str, Any]) -> bool:
        """Validate: (collapse target-path :policy policy-type)"""
        required = {'target', 'policy'}
        if not all(key in args for key in required):
            return False
        
        valid_policies = {'extractive_pointers', 'abstractive_intervals'}
        return args['policy'] in valid_policies
    
    @staticmethod
    def _validate_expand_args(args: Dict[str, Any]) -> bool:
        """Validate: (expand id :policy policy-type)"""
        required = {'id', 'policy'}
        if not all(key in args for key in required):
            return False
            
        valid_policies = {'voi_threshold', 'pressure_and_voi'}
        return args['policy'] in valid_policies
    
    @staticmethod
    def _validate_create_index_args(args: Dict[str, Any]) -> bool:
        """Validate: (create-index :target-type type :key key-type)"""
        required = {'target_type', 'key'}
        if not all(key in args for key in required):
            return False
            
        valid_types = {'event-log', 'belief', 'trace'}
        valid_keys = {'timestamp', 'content', 'entity', 'var'}
        return (args['target_type'] in valid_types and 
                args['key'] in valid_keys)
    
    @staticmethod
    def _validate_query_args(args: Dict[str, Any]) -> bool:
        """Validate: (query :index index-id :spec query-spec)"""
        required = {'index', 'spec'}
        return all(key in args for key in required)
    
    @staticmethod
    def _validate_gc_mark_args(args: Dict[str, Any]) -> bool:
        """Validate: (gc-mark target-path :reason reason)"""
        required = {'target', 'reason'}
        return all(key in args for key in required)
    
    @staticmethod 
    def _validate_gc_sweep_args(args: Dict[str, Any]) -> bool:
        """Validate: (gc-sweep :policy policy-type)"""
        if 'policy' not in args:
            return False
        valid_policies = {'periodic', 'on_pressure'}
        return args['policy'] in valid_policies
    
    @staticmethod
    def _validate_ask_oracle_args(args: Dict[str, Any]) -> bool:
        """Validate: (ask-oracle query :timeout timeout-ms)"""
        required = {'query', 'timeout'}
        return all(key in args for key in required)


@dataclass
class ReferenceSystem:
    """Reference system with monotonicity and provenance"""
    
    refs: Dict[str, Ref] = field(default_factory=dict)
    provenance: Dict[str, ProvenanceRecord] = field(default_factory=dict)
    type_lattice: TypeLattice = field(default_factory=TypeLattice)
    
    def create_ref(self, ref_id: str, ref_type: str, summary: IRNode,
                   cred: Tuple[float, float], parent_hashes: List[str],
                   operation: str) -> Ref:
        """Create new reference with provenance tracking"""
        # Compute witness hash
        timestamp = str(hash((ref_id, ref_type, str(summary))))  # deterministic
        prov = ProvenanceRecord(
            ref_id=ref_id,
            parent_hashes=parent_hashes,
            operation=operation,
            timestamp=timestamp,
            witness_hash=""
        )
        witness_hash = prov.compute_hash()
        prov.witness_hash = witness_hash
        
        # Create reference
        ref = Ref(
            id=ref_id,
            type=ref_type,
            summary=summary,
            cred=list(cred),
            wit=witness_hash
        )
        
        self.refs[ref_id] = ref
        self.provenance[ref_id] = prov
        return ref
    
    def refine_ref(self, ref_id: str, new_type: str, new_summary: IRNode,
                   new_cred: Tuple[float, float]) -> bool:
        """Refine existing reference with monotonicity checking"""
        if ref_id not in self.refs:
            return False
            
        old_ref = self.refs[ref_id]
        constraint = MonotonicityConstraint(
            ref_id=ref_id,
            old_summary=old_ref.summary,
            new_summary=new_summary,
            old_type=old_ref.type,
            new_type=new_type,
            old_cred=tuple(old_ref.cred),
            new_cred=new_cred
        )
        
        if not constraint.is_valid_refinement(self.type_lattice):
            return False
        
        # Update reference
        old_ref.type = new_type
        old_ref.summary = new_summary
        old_ref.cred = list(new_cred)
        
        # Update provenance
        old_prov = self.provenance[ref_id]
        new_prov = ProvenanceRecord(
            ref_id=ref_id,
            parent_hashes=old_prov.parent_hashes + [old_ref.wit],
            operation="refine",
            timestamp=str(hash((ref_id, new_type, str(new_summary)))),
            witness_hash=""
        )
        new_prov.witness_hash = new_prov.compute_hash()
        old_ref.wit = new_prov.witness_hash
        self.provenance[ref_id] = new_prov
        
        return True
    
    def verify_provenance(self, ref_id: str) -> bool:
        """Verify provenance chain for reference"""
        if ref_id not in self.provenance:
            return False
        return self.provenance[ref_id].verify_hash()


class IRContract:
    """Main IR contract system orchestrator"""
    
    def __init__(self):
        self.grammar = SGrammarContract()
        self.references = ReferenceSystem()
        self.invalid_ops_count = 0
        self.total_ops_count = 0
        self.monotonicity_violations = 0
        self.refinement_attempts = 0
    
    def validate_operation(self, op_type: CognitiveOpType, 
                          args: Dict[str, Any]) -> bool:
        """Validate cognitive operation against contract"""
        self.total_ops_count += 1
        
        is_valid = self.grammar.validate_cognitive_op(op_type, args)
        if not is_valid:
            self.invalid_ops_count += 1
            
        return is_valid
    
    def check_monotonicity(self, ref_id: str, new_type: str, 
                          new_summary: IRNode, 
                          new_cred: Tuple[float, float]) -> bool:
        """Check monotonicity constraint for reference refinement"""
        self.refinement_attempts += 1
        
        is_valid = self.references.refine_ref(ref_id, new_type, 
                                            new_summary, new_cred)
        if not is_valid:
            self.monotonicity_violations += 1
            
        return is_valid
    
    def get_error_rates(self) -> Dict[str, float]:
        """Get current error rates for quality gates"""
        invalid_rate = (self.invalid_ops_count / max(self.total_ops_count, 1)) * 100
        monotonic_rate = (self.monotonicity_violations / 
                         max(self.refinement_attempts, 1)) * 100
        
        return {
            'invalid_operations_percent': invalid_rate,
            'monotonicity_violations_percent': monotonic_rate,
            'operations_validated': self.total_ops_count,
            'refinements_attempted': self.refinement_attempts
        }
    
    def meets_quality_gates(self) -> bool:
        """Check if error rates meet <0.1% threshold"""
        rates = self.get_error_rates()
        return (rates['invalid_operations_percent'] < 0.1 and
                rates['monotonicity_violations_percent'] < 0.1)


# Factory functions for creating cognitive operations

def make_collapse_op(target_path: str, policy: str = 'extractive_pointers') -> Dict[str, Any]:
    """Create collapse operation"""
    return {
        'type': CognitiveOpType.COLLAPSE,
        'args': {'target': target_path, 'policy': policy}
    }

def make_expand_op(ref_id: str, policy: str = 'voi_threshold') -> Dict[str, Any]:
    """Create expand operation"""
    return {
        'type': CognitiveOpType.EXPAND,
        'args': {'id': ref_id, 'policy': policy}
    }

def make_create_index_op(target_type: str, key: str) -> Dict[str, Any]:
    """Create index creation operation"""
    return {
        'type': CognitiveOpType.CREATE_INDEX,
        'args': {'target_type': target_type, 'key': key}
    }

def make_query_op(index_id: str, query_spec: Any) -> Dict[str, Any]:
    """Create query operation"""
    return {
        'type': CognitiveOpType.QUERY,
        'args': {'index': index_id, 'spec': query_spec}
    }

def make_gc_mark_op(target_path: str, reason: str) -> Dict[str, Any]:
    """Create GC mark operation"""
    return {
        'type': CognitiveOpType.GC_MARK,
        'args': {'target': target_path, 'reason': reason}
    }

def make_gc_sweep_op(policy: str = 'periodic') -> Dict[str, Any]:
    """Create GC sweep operation"""
    return {
        'type': CognitiveOpType.GC_SWEEP,
        'args': {'policy': policy}
    }

def make_ask_oracle_op(query: str, timeout_ms: int = 200) -> Dict[str, Any]:
    """Create ask-oracle operation"""
    return {
        'type': CognitiveOpType.ASK_ORACLE,
        'args': {'query': query, 'timeout': timeout_ms}
    }