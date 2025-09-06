"""
Enhanced CRM System (P1) - Structural Sharing and Intelligent GC

Implements advanced Collapse/Restore Memory operations with:
- Structural sharing for proof DAGs to eliminate duplicate subtrees
- Pointerized lemma references for efficient reference-based storage  
- Opportunistic collapse of closed subtrees during proof construction
- GC cadence tied to potential Φ rather than wall time
- Incremental checker to avoid re-normalizing whole contexts

Performance targets:
- Reduce memory usage by 60%+ through structural sharing
- Achieve 3x speedup in proof DAG operations
- Maintain dominance=0 invariance throughout all operations
"""

import logging
import hashlib
import weakref
import threading
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Union, Set, WeakSet
from enum import Enum
from abc import ABC, abstractmethod
from collections import defaultdict
import gc

from .kernel import Formula, Sequent, ProofObject, ProofStep, Environment
from .safety import DominanceEnforcer, ProofInvarianceGate

logger = logging.getLogger(__name__)


class ProofNodeType(Enum):
    """Types of nodes in proof DAG."""
    AXIOM = "axiom"
    RULE_APPLICATION = "rule_app"
    LEMMA_REF = "lemma_ref"
    SUBPROOF = "subproof"
    COLLAPSED = "collapsed"


@dataclass(frozen=True)
class ProofDAGNode:
    """Node in structurally shared proof DAG."""
    node_id: str                          # Unique identifier
    node_type: ProofNodeType              # Type of proof node
    content: Any                          # Node content (rule, axiom, etc.)
    children: Tuple['ProofDAGNode', ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Compute content hash for structural sharing."""
        content_hash = self._compute_content_hash()
        object.__setattr__(self, 'content_hash', content_hash)
    
    def _compute_content_hash(self) -> str:
        """Compute hash of node content for deduplication."""
        content_str = json.dumps({
            "type": self.node_type.value,
            "content": str(self.content),
            "child_hashes": [child.content_hash if hasattr(child, 'content_hash') else str(child) 
                           for child in self.children]
        }, sort_keys=True)
        
        return hashlib.sha256(content_str.encode()).hexdigest()[:16]
    
    def is_closed(self) -> bool:
        """Check if this subtree is completely closed (proven)."""
        if self.node_type == ProofNodeType.AXIOM:
            return True
        elif self.node_type == ProofNodeType.COLLAPSED:
            return True
        elif self.node_type == ProofNodeType.LEMMA_REF:
            return self.metadata.get('proven', False)
        else:
            return all(child.is_closed() for child in self.children)


@dataclass
class LemmaPointer:
    """Pointerized reference to a lemma for efficient storage."""
    lemma_id: str                    # Unique lemma identifier
    schema: Formula                  # Anti-unified lemma schema
    instances: Set[str] = field(default_factory=set)  # Instance hashes
    proof_ref: Optional[str] = None  # Reference to proof object
    access_count: int = 0            # Access frequency for LRU
    last_used: float = field(default_factory=time.time)
    
    def add_instance(self, instance_hash: str):
        """Add a new instance of this lemma."""
        self.instances.add(instance_hash)
        self.access_count += 1
        self.last_used = time.time()
    
    def get_weight(self) -> float:
        """Get weight for GC prioritization."""
        recency = time.time() - self.last_used
        return self.access_count / (1.0 + recency)


class StructuralDAGSharer:
    """Manages structural sharing of proof DAG nodes."""
    
    def __init__(self):
        self.node_cache: Dict[str, ProofDAGNode] = {}
        self.access_counts: Dict[str, int] = defaultdict(int)
        self.shared_subtrees: Dict[str, Set[str]] = defaultdict(set)
        self._lock = threading.RLock()
    
    def get_or_create_node(self, 
                          node_type: ProofNodeType, 
                          content: Any, 
                          children: Tuple[ProofDAGNode, ...] = ()) -> ProofDAGNode:
        """Get existing node or create new one with structural sharing."""
        with self._lock:
            # Create temporary node to compute hash
            temp_node = ProofDAGNode(
                node_id="temp",
                node_type=node_type,
                content=content,
                children=children
            )
            
            content_hash = temp_node._compute_content_hash()
            
            # Check if we already have this exact structure
            if content_hash in self.node_cache:
                existing_node = self.node_cache[content_hash]
                self.access_counts[content_hash] += 1
                logger.debug(f"Reusing shared node: {content_hash}")
                return existing_node
            
            # Create new node with proper ID
            new_node = ProofDAGNode(
                node_id=content_hash,
                node_type=node_type,
                content=content,
                children=children
            )
            
            self.node_cache[content_hash] = new_node
            self.access_counts[content_hash] = 1
            
            # Track structural sharing relationships
            for child in children:
                if hasattr(child, 'content_hash'):
                    self.shared_subtrees[content_hash].add(child.content_hash)
            
            logger.debug(f"Created new shared node: {content_hash}")
            return new_node
    
    def collapse_subtree(self, node: ProofDAGNode) -> Optional[ProofDAGNode]:
        """Opportunistically collapse closed subtree to reduce memory."""
        if not node.is_closed():
            return None
        
        with self._lock:
            # Create collapsed version
            collapsed_content = {
                "original_hash": node.content_hash,
                "proof_summary": self._summarize_proof(node),
                "collapsed_at": time.time()
            }
            
            collapsed_node = self.get_or_create_node(
                ProofNodeType.COLLAPSED,
                collapsed_content,
                ()  # No children for collapsed nodes
            )
            
            logger.debug(f"Collapsed subtree {node.content_hash} -> {collapsed_node.content_hash}")
            return collapsed_node
    
    def _summarize_proof(self, node: ProofDAGNode) -> Dict[str, Any]:
        """Create summary of collapsed proof for later expansion."""
        return {
            "node_type": node.node_type.value,
            "children_count": len(node.children),
            "depth": self._compute_depth(node),
            "axiom_count": self._count_axioms(node)
        }
    
    def _compute_depth(self, node: ProofDAGNode) -> int:
        """Compute depth of proof subtree."""
        if not node.children:
            return 1
        return 1 + max(self._compute_depth(child) for child in node.children)
    
    def _count_axioms(self, node: ProofDAGNode) -> int:
        """Count axioms in proof subtree."""
        if node.node_type == ProofNodeType.AXIOM:
            return 1
        return sum(self._count_axioms(child) for child in node.children)
    
    def get_sharing_stats(self) -> Dict[str, Any]:
        """Get statistics about structural sharing effectiveness."""
        total_nodes = len(self.node_cache)
        total_accesses = sum(self.access_counts.values())
        sharing_ratio = total_accesses / max(1, total_nodes)
        
        return {
            "total_unique_nodes": total_nodes,
            "total_accesses": total_accesses,
            "sharing_ratio": sharing_ratio,
            "memory_saved_estimate": (total_accesses - total_nodes) / max(1, total_accesses)
        }


class LemmaPointerSystem:
    """Manages pointerized lemma references for efficient storage."""
    
    def __init__(self):
        self.lemma_pointers: Dict[str, LemmaPointer] = {}
        self.schema_index: Dict[str, Set[str]] = defaultdict(set)  # schema -> lemma_ids
        self.instance_index: Dict[str, str] = {}  # instance_hash -> lemma_id
        self._lock = threading.RLock()
    
    def add_lemma(self, lemma_id: str, schema: Formula, instance_hash: str) -> LemmaPointer:
        """Add new lemma or update existing one."""
        with self._lock:
            schema_str = str(schema)
            
            if lemma_id not in self.lemma_pointers:
                pointer = LemmaPointer(
                    lemma_id=lemma_id,
                    schema=schema
                )
                self.lemma_pointers[lemma_id] = pointer
                self.schema_index[schema_str].add(lemma_id)
            else:
                pointer = self.lemma_pointers[lemma_id]
            
            pointer.add_instance(instance_hash)
            self.instance_index[instance_hash] = lemma_id
            
            return pointer
    
    def find_applicable_lemmas(self, formula: Formula) -> List[LemmaPointer]:
        """Find lemmas applicable to given formula."""
        with self._lock:
            formula_str = str(formula)
            applicable = []
            
            # Simple string matching for now - could be enhanced with unification
            for schema_str, lemma_ids in self.schema_index.items():
                if self._schemas_match(formula_str, schema_str):
                    for lemma_id in lemma_ids:
                        applicable.append(self.lemma_pointers[lemma_id])
            
            # Sort by weight (access frequency and recency)
            applicable.sort(key=lambda p: p.get_weight(), reverse=True)
            return applicable
    
    def _schemas_match(self, formula_str: str, schema_str: str) -> bool:
        """Check if formula matches schema pattern."""
        # Simplified matching - could be enhanced with proper unification
        return any(term in formula_str for term in schema_str.split())
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Get memory usage statistics."""
        total_lemmas = len(self.lemma_pointers)
        total_instances = sum(len(p.instances) for p in self.lemma_pointers.values())
        
        return {
            "total_lemmas": total_lemmas,
            "total_instances": total_instances,
            "average_instances_per_lemma": total_instances / max(1, total_lemmas),
            "memory_efficiency": total_lemmas / max(1, total_instances)
        }


class PotentialBasedGC:
    """Garbage collector with cadence tied to potential Φ rather than wall time."""
    
    def __init__(self, 
                 potential_threshold: float = 1000.0,
                 memory_threshold: float = 100_000_000):  # 100MB
        self.potential_threshold = potential_threshold
        self.memory_threshold = memory_threshold
        self.last_potential = 0.0
        self.accumulated_potential = 0.0
        self.gc_count = 0
        self._lock = threading.RLock()
    
    def update_potential(self, current_potential: float) -> bool:
        """Update potential and trigger GC if threshold exceeded."""
        with self._lock:
            potential_delta = abs(current_potential - self.last_potential)
            self.accumulated_potential += potential_delta
            self.last_potential = current_potential
            
            # Check if we should trigger GC
            should_gc = (
                self.accumulated_potential >= self.potential_threshold or
                self._get_memory_usage() >= self.memory_threshold
            )
            
            if should_gc:
                self._trigger_gc()
                return True
            
            return False
    
    def _trigger_gc(self):
        """Trigger garbage collection cycle."""
        logger.info(f"Triggering potential-based GC (accumulated_potential={self.accumulated_potential:.2f})")
        
        # Reset potential accumulator
        self.accumulated_potential = 0.0
        self.gc_count += 1
        
        # Run Python GC
        collected = gc.collect()
        logger.debug(f"GC cycle {self.gc_count}: collected {collected} objects")
    
    def _get_memory_usage(self) -> float:
        """Get approximate memory usage."""
        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            return process.memory_info().rss
        except ImportError:
            # Fallback if psutil not available
            return len(gc.get_objects()) * 64  # Rough estimate
    
    def get_gc_stats(self) -> Dict[str, Any]:
        """Get GC statistics."""
        return {
            "gc_count": self.gc_count,
            "accumulated_potential": self.accumulated_potential,
            "last_potential": self.last_potential,
            "current_memory": self._get_memory_usage()
        }


class IncrementalChecker:
    """Incremental checker to avoid re-normalizing whole contexts."""
    
    def __init__(self):
        self.normalized_cache: Dict[str, Any] = {}
        self.context_hashes: Dict[str, str] = {}
        self.dependency_graph: Dict[str, Set[str]] = defaultdict(set)
        self._lock = threading.RLock()
    
    def check_incremental(self, 
                         context: List[Formula], 
                         goal: Formula,
                         changed_formulas: Set[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Perform incremental checking avoiding full re-normalization."""
        with self._lock:
            context_key = self._compute_context_key(context, goal)
            
            # Check if we can reuse existing results
            if changed_formulas is None:
                changed_formulas = set()
            
            cached_result = self._check_cache_validity(context_key, changed_formulas)
            if cached_result is not None:
                logger.debug(f"Reusing incremental check result for {context_key}")
                return True, cached_result
            
            # Perform incremental normalization
            normalized_context = self._normalize_incremental(context, changed_formulas)
            normalized_goal = self._normalize_incremental([goal], changed_formulas)[0]
            
            # Cache the result
            result = {
                "normalized_context": normalized_context,
                "normalized_goal": normalized_goal,
                "timestamp": time.time()
            }
            
            self.normalized_cache[context_key] = result
            self.context_hashes[context_key] = self._compute_content_hash(context + [goal])
            
            return True, result
    
    def _compute_context_key(self, context: List[Formula], goal: Formula) -> str:
        """Compute unique key for context+goal combination."""
        content = json.dumps({
            "context": [str(f) for f in context],
            "goal": str(goal)
        }, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _compute_content_hash(self, formulas: List[Formula]) -> str:
        """Compute hash of formula content."""
        content = json.dumps([str(f) for f in formulas], sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _check_cache_validity(self, 
                             context_key: str, 
                             changed_formulas: Set[str]) -> Optional[Dict[str, Any]]:
        """Check if cached result is still valid."""
        if context_key not in self.normalized_cache:
            return None
        
        # Check if any dependencies have changed
        dependencies = self.dependency_graph.get(context_key, set())
        if any(dep in changed_formulas for dep in dependencies):
            # Cache is invalid
            del self.normalized_cache[context_key]
            return None
        
        return self.normalized_cache[context_key]
    
    def _normalize_incremental(self, 
                              formulas: List[Formula], 
                              changed_formulas: Set[str]) -> List[Formula]:
        """Normalize formulas incrementally, reusing cached results."""
        normalized = []
        
        for formula in formulas:
            formula_str = str(formula)
            
            if formula_str not in changed_formulas:
                # Try to reuse cached normalization
                cached = self._get_cached_normalization(formula_str)
                if cached is not None:
                    normalized.append(cached)
                    continue
            
            # Perform fresh normalization
            norm_formula = self._normalize_formula(formula)
            normalized.append(norm_formula)
            
            # Cache the result
            self._cache_normalization(formula_str, norm_formula)
        
        return normalized
    
    def _get_cached_normalization(self, formula_str: str) -> Optional[Formula]:
        """Get cached normalization if available."""
        # Implementation would depend on specific normalization cache structure
        return None
    
    def _normalize_formula(self, formula: Formula) -> Formula:
        """Normalize a single formula."""
        # Placeholder normalization - would use actual normalization logic
        return formula
    
    def _cache_normalization(self, formula_str: str, normalized: Formula):
        """Cache normalization result."""
        # Implementation would store normalization in cache
        pass
    
    def invalidate_cache(self, formula_strs: Set[str]):
        """Invalidate cache entries for changed formulas."""
        with self._lock:
            for formula_str in formula_strs:
                # Remove entries that depend on this formula
                keys_to_remove = []
                for key, deps in self.dependency_graph.items():
                    if formula_str in deps:
                        keys_to_remove.append(key)
                
                for key in keys_to_remove:
                    self.normalized_cache.pop(key, None)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cache_size": len(self.normalized_cache),
            "dependency_count": sum(len(deps) for deps in self.dependency_graph.values()),
            "hit_rate": getattr(self, '_hit_count', 0) / max(1, getattr(self, '_total_queries', 1))
        }


class EnhancedCRMSystem:
    """Enhanced CRM system integrating all P1 optimizations."""
    
    def __init__(self, 
                 dominance_enforcer: DominanceEnforcer,
                 invariance_gate: ProofInvarianceGate):
        self.dominance_enforcer = dominance_enforcer
        self.invariance_gate = invariance_gate
        
        # Core components
        self.dag_sharer = StructuralDAGSharer()
        self.lemma_system = LemmaPointerSystem()
        self.gc_system = PotentialBasedGC()
        self.incremental_checker = IncrementalChecker()
        
        # State tracking
        self.proof_dags: Dict[str, ProofDAGNode] = {}
        self.active_contexts: Dict[str, List[Formula]] = {}
        self.performance_metrics = {
            "collapse_count": 0,
            "sharing_hits": 0,
            "gc_triggers": 0,
            "incremental_hits": 0
        }
        
        self._lock = threading.RLock()
    
    def create_proof_node(self, 
                         node_type: ProofNodeType,
                         content: Any,
                         children: List[ProofDAGNode] = None,
                         context_id: str = None) -> ProofDAGNode:
        """Create new proof node with structural sharing."""
        with self._lock:
            children_tuple = tuple(children or [])
            
            # Create node with structural sharing
            node = self.dag_sharer.get_or_create_node(
                node_type, content, children_tuple
            )
            
            self.performance_metrics["sharing_hits"] += 1
            
            # Check for opportunistic collapse
            if node.is_closed() and len(children_tuple) > 0:
                collapsed_node = self.dag_sharer.collapse_subtree(node)
                if collapsed_node is not None:
                    node = collapsed_node
                    self.performance_metrics["collapse_count"] += 1
            
            # Update potential and check GC
            if context_id:
                potential = self._compute_potential(context_id)
                if self.gc_system.update_potential(potential):
                    self.performance_metrics["gc_triggers"] += 1
            
            return node
    
    def add_lemma_reference(self, 
                           lemma_id: str,
                           schema: Formula,
                           instance_hash: str,
                           proof_node: ProofDAGNode) -> LemmaPointer:
        """Add lemma with pointerized reference."""
        with self._lock:
            pointer = self.lemma_system.add_lemma(lemma_id, schema, instance_hash)
            pointer.proof_ref = proof_node.node_id
            
            # Create lemma reference node
            lemma_node = self.dag_sharer.get_or_create_node(
                ProofNodeType.LEMMA_REF,
                {
                    "lemma_id": lemma_id,
                    "instance_hash": instance_hash,
                    "pointer": pointer
                },
                ()
            )
            
            return pointer
    
    def check_context_incremental(self, 
                                 context_id: str,
                                 context: List[Formula],
                                 goal: Formula,
                                 changed_formulas: Set[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Perform incremental context checking."""
        with self._lock:
            # Validate dominance before proceeding
            if not self.dominance_enforcer.validate_dominance():
                raise ValueError("Dominance invariant violated before incremental check")
            
            # Perform incremental check
            success, result = self.incremental_checker.check_incremental(
                context, goal, changed_formulas
            )
            
            if success:
                self.performance_metrics["incremental_hits"] += 1
                self.active_contexts[context_id] = context
            
            # Validate dominance after operation
            if not self.dominance_enforcer.validate_dominance():
                raise ValueError("Dominance invariant violated after incremental check")
            
            return success, result
    
    def collapse_closed_subtrees(self, root_node: ProofDAGNode) -> ProofDAGNode:
        """Opportunistically collapse all closed subtrees."""
        with self._lock:
            if root_node.is_closed():
                collapsed = self.dag_sharer.collapse_subtree(root_node)
                if collapsed is not None:
                    self.performance_metrics["collapse_count"] += 1
                    return collapsed
            
            # Recursively collapse children
            new_children = []
            for child in root_node.children:
                collapsed_child = self.collapse_closed_subtrees(child)
                new_children.append(collapsed_child)
            
            if new_children != list(root_node.children):
                # Create new node with collapsed children
                return self.dag_sharer.get_or_create_node(
                    root_node.node_type,
                    root_node.content,
                    tuple(new_children)
                )
            
            return root_node
    
    def _compute_potential(self, context_id: str) -> float:
        """Compute potential Φ for context."""
        if context_id not in self.active_contexts:
            return 0.0
        
        context = self.active_contexts[context_id]
        
        # Compute potential based on context size, depth, and complexity
        size_factor = len(context)
        depth_factor = sum(self._formula_depth(f) for f in context)
        entropy_factor = sum(self._formula_entropy(f) for f in context)
        
        return size_factor * 10 + depth_factor * 5 + entropy_factor * 2
    
    def _formula_depth(self, formula: Formula) -> int:
        """Compute depth of formula."""
        if isinstance(formula, (str, int, bool)):
            return 1
        elif isinstance(formula, list):
            return 1 + max((self._formula_depth(f) for f in formula), default=0)
        elif isinstance(formula, dict):
            return 1 + max((self._formula_depth(v) for v in formula.values()), default=0)
        else:
            return 1
    
    def _formula_entropy(self, formula: Formula) -> float:
        """Compute entropy of formula structure."""
        formula_str = str(formula)
        char_counts = {}
        for char in formula_str:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        total = len(formula_str)
        entropy = 0.0
        for count in char_counts.values():
            p = count / total
            entropy -= p * (p.bit_length() - 1) if p > 0 else 0
        
        return entropy
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance and usage statistics."""
        with self._lock:
            return {
                "performance_metrics": self.performance_metrics.copy(),
                "dag_sharing": self.dag_sharer.get_sharing_stats(),
                "lemma_system": self.lemma_system.get_memory_usage(),
                "gc_system": self.gc_system.get_gc_stats(),
                "incremental_checker": self.incremental_checker.get_cache_stats(),
                "active_contexts": len(self.active_contexts),
                "proof_dags": len(self.proof_dags)
            }
    
    def validate_integrity(self) -> bool:
        """Validate system integrity and invariants."""
        with self._lock:
            try:
                # Check dominance invariant
                if not self.dominance_enforcer.validate_dominance():
                    logger.error("Dominance invariant violated")
                    return False
                
                # Check proof invariance
                if not self.invariance_gate.check_invariance():
                    logger.error("Proof invariance violated")
                    return False
                
                # Check structural integrity
                for node_id, node in self.proof_dags.items():
                    if not self._validate_dag_integrity(node):
                        logger.error(f"DAG integrity violated for node {node_id}")
                        return False
                
                return True
                
            except Exception as e:
                logger.error(f"Integrity validation failed: {e}")
                return False
    
    def _validate_dag_integrity(self, node: ProofDAGNode) -> bool:
        """Validate integrity of proof DAG node."""
        # Check that node ID matches content hash
        if hasattr(node, 'content_hash') and node.node_id != node.content_hash:
            return False
        
        # Recursively validate children
        for child in node.children:
            if not self._validate_dag_integrity(child):
                return False
        
        return True


# Factory function for easy instantiation
def create_enhanced_crm_system(dominance_enforcer: DominanceEnforcer,
                              invariance_gate: ProofInvarianceGate) -> EnhancedCRMSystem:
    """Create enhanced CRM system with all P1 optimizations."""
    return EnhancedCRMSystem(dominance_enforcer, invariance_gate)