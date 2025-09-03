"""
Canonicalization system for IR nodes
Alpha-normalization and stable ID generation for transposition tables
SEED=1337 for all randomness
"""

from typing import Dict, List, Set, Any, Tuple, Optional, Union
from dataclasses import dataclass, replace
import hashlib
import json
from collections import OrderedDict

from .types import (
    IRNode, Atom, List_, Ref, Path, Action,
    CollapseAction, ExpandAction, CreateIndexAction, 
    QueryAction, GCMarkAction, GCSweepAction
)


@dataclass
class CanonicalForm:
    """Canonical representation of IR node for transposition tables"""
    form: IRNode
    canonical_id: str
    variable_map: Dict[str, str]
    sorted_clauses: List[str]
    
    def __hash__(self) -> int:
        return hash(self.canonical_id)
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, CanonicalForm):
            return False
        return self.canonical_id == other.canonical_id


class AlphaNormalizer:
    """Alpha-normalization for variable renaming and clause standardization"""
    
    def __init__(self, seed: int = 1337):
        self.seed = seed
        self.var_counter = 0
        self.var_map: Dict[str, str] = {}
        
    def reset(self):
        """Reset normalizer state"""
        self.var_counter = 0
        self.var_map.clear()
    
    def normalize(self, node: IRNode) -> IRNode:
        """Apply alpha-normalization to IR node"""
        self.reset()
        return self._normalize_node(node)
    
    def _normalize_node(self, node: IRNode) -> IRNode:
        """Recursively normalize IR node"""
        if isinstance(node, Atom):
            return self._normalize_atom(node)
        elif isinstance(node, List_):
            return self._normalize_list(node)
        elif isinstance(node, Ref):
            return self._normalize_ref(node)
        elif isinstance(node, Path):
            return self._normalize_path(node)
        elif isinstance(node, Action):
            return self._normalize_action(node)
        else:
            return node
    
    def _normalize_atom(self, atom: Atom) -> Atom:
        """Normalize atomic values"""
        if atom.type == 'symbol' and self._is_variable(atom.value):
            # Normalize variable names to α-equivalence
            normalized_name = self._get_normalized_var(atom.value)
            return Atom(value=normalized_name, type=atom.type)
        return atom
    
    def _normalize_list(self, lst: List_) -> List_:
        """Normalize list with sorted elements where appropriate"""
        normalized_elements = []
        
        # Check if this is a commutative operation that should be sorted
        if (len(lst.elements) > 0 and 
            isinstance(lst.elements[0], Atom) and
            lst.elements[0].type == 'symbol' and
            lst.elements[0].value in {'and', 'or', '+', '*'}):
            
            # Sort commutative operations for canonical form
            head = lst.elements[0]
            args = [self._normalize_node(elem) for elem in lst.elements[1:]]
            args.sort(key=lambda x: self._node_sort_key(x))
            normalized_elements = [head] + args
        else:
            # Preserve order for non-commutative operations
            normalized_elements = [self._normalize_node(elem) for elem in lst.elements]
        
        return List_(elements=normalized_elements)
    
    def _normalize_ref(self, ref: Ref) -> Ref:
        """Normalize reference with canonical summary"""
        normalized_summary = self._normalize_node(ref.summary)
        
        # Generate canonical ref ID
        canonical_id = self._get_normalized_var(ref.id)
        
        return Ref(
            id=canonical_id,
            type=ref.type,
            summary=normalized_summary,
            cred=ref.cred,
            wit=ref.wit
        )
    
    def _normalize_path(self, path: Path) -> Path:
        """Normalize path segments"""
        normalized_segments = []
        for segment in path.segments:
            if self._is_variable(segment):
                normalized_segments.append(self._get_normalized_var(segment))
            else:
                normalized_segments.append(segment)
        return Path(segments=normalized_segments)
    
    def _normalize_action(self, action: Action) -> Action:
        """Normalize action nodes"""
        if isinstance(action, CollapseAction):
            return CollapseAction(
                target=self._normalize_path(action.target),
                summary_policy=action.summary_policy
            )
        elif isinstance(action, ExpandAction):
            normalized_ref = (self._get_normalized_var(action.ref) 
                            if self._is_variable(action.ref) 
                            else action.ref)
            return ExpandAction(
                ref=normalized_ref,
                policy=action.policy
            )
        elif isinstance(action, CreateIndexAction):
            normalized_name = (self._get_normalized_var(action.name)
                             if self._is_variable(action.name)
                             else action.name)
            return CreateIndexAction(
                name=normalized_name,
                type=action.type,
                key=action.key
            )
        elif isinstance(action, QueryAction):
            normalized_index = (self._get_normalized_var(action.index)
                              if self._is_variable(action.index) 
                              else action.index)
            return QueryAction(
                index=normalized_index,
                predicate=self._normalize_node(action.predicate),
                limit=action.limit
            )
        elif isinstance(action, GCMarkAction):
            return GCMarkAction(
                target=self._normalize_path(action.target),
                reason=action.reason
            )
        elif isinstance(action, GCSweepAction):
            return GCSweepAction(policy=action.policy)
        else:
            return action
    
    def _is_variable(self, name: str) -> bool:
        """Check if name represents a variable (heuristic)"""
        # Variables typically start with lowercase or contain numbers
        return (name and 
                (name[0].islower() or 
                 any(c.isdigit() for c in name) or
                 name.startswith('_')))
    
    def _get_normalized_var(self, var_name: str) -> str:
        """Get normalized variable name"""
        if var_name not in self.var_map:
            self.var_map[var_name] = f"α{self.var_counter}"
            self.var_counter += 1
        return self.var_map[var_name]
    
    def _node_sort_key(self, node: IRNode) -> str:
        """Generate sort key for node ordering"""
        if isinstance(node, Atom):
            return f"atom_{node.type}_{node.value}"
        elif isinstance(node, List_):
            if node.elements:
                head_key = self._node_sort_key(node.elements[0])
                return f"list_{head_key}_{len(node.elements)}"
            return "list_empty"
        elif isinstance(node, Ref):
            return f"ref_{node.type}_{node.id}"
        elif isinstance(node, Path):
            return f"path_{'_'.join(node.segments)}"
        else:
            return f"{type(node).__name__}_{str(node)}"


class ClauseSorter:
    """Sort clauses within logical expressions for canonical form"""
    
    @staticmethod
    def sort_clauses(node: IRNode) -> List[str]:
        """Extract and sort clauses from logical expressions"""
        clauses = ClauseSorter._extract_clauses(node)
        return sorted(clauses)
    
    @staticmethod
    def _extract_clauses(node: IRNode, clauses: Optional[List[str]] = None) -> List[str]:
        """Recursively extract clauses from node"""
        if clauses is None:
            clauses = []
            
        if isinstance(node, List_) and node.elements:
            head = node.elements[0]
            if (isinstance(head, Atom) and head.type == 'symbol' and
                head.value in {'and', 'or'}):
                # Extract clauses from logical connectives
                for elem in node.elements[1:]:
                    ClauseSorter._extract_clauses(elem, clauses)
            else:
                # Treat entire list as single clause
                clauses.append(ClauseSorter._node_to_string(node))
        else:
            clauses.append(ClauseSorter._node_to_string(node))
        
        return clauses
    
    @staticmethod
    def _node_to_string(node: IRNode) -> str:
        """Convert node to canonical string representation"""
        if isinstance(node, Atom):
            return f"({node.type} {node.value})"
        elif isinstance(node, List_):
            elements_str = ' '.join(ClauseSorter._node_to_string(e) for e in node.elements)
            return f"({elements_str})"
        elif isinstance(node, Ref):
            return f"(ref {node.id} {node.type})"
        elif isinstance(node, Path):
            return f"(path {'.'.join(node.segments)})"
        else:
            return str(node)


class StableIDGenerator:
    """Generate stable, deterministic IDs for transposition tables"""
    
    @staticmethod
    def generate_id(canonical_form: IRNode, context: Optional[Dict[str, Any]] = None) -> str:
        """Generate stable ID from canonical form"""
        # Create deterministic hash from canonical representation
        content = {
            'form': StableIDGenerator._serialize_node(canonical_form),
            'context': context or {}
        }
        
        json_str = json.dumps(content, sort_keys=True, separators=(',', ':'))
        hash_obj = hashlib.sha256(json_str.encode('utf-8'))
        return hash_obj.hexdigest()
    
    @staticmethod
    def _serialize_node(node: IRNode) -> Dict[str, Any]:
        """Serialize node to JSON-compatible dictionary"""
        if isinstance(node, Atom):
            return {
                'type': 'atom',
                'value_type': node.type,
                'value': node.value
            }
        elif isinstance(node, List_):
            return {
                'type': 'list',
                'elements': [StableIDGenerator._serialize_node(e) for e in node.elements]
            }
        elif isinstance(node, Ref):
            return {
                'type': 'ref',
                'id': node.id,
                'ref_type': node.type,
                'summary': StableIDGenerator._serialize_node(node.summary),
                'cred': node.cred,
                'wit': node.wit
            }
        elif isinstance(node, Path):
            return {
                'type': 'path',
                'segments': node.segments
            }
        elif isinstance(node, Action):
            return {
                'type': 'action',
                'action_type': type(node).__name__,
                'data': node.__dict__
            }
        else:
            return {
                'type': 'unknown',
                'data': str(node)
            }


class HashBasedDeduplicator:
    """Hash-based deduplication for similar expressions"""
    
    def __init__(self):
        self.hash_cache: Dict[str, List[IRNode]] = {}
        self.equivalence_classes: Dict[str, Set[str]] = {}
    
    def add_node(self, node: IRNode, node_id: str) -> Optional[str]:
        """Add node to deduplication cache, return equivalent node ID if exists"""
        node_hash = self._compute_structure_hash(node)
        
        if node_hash in self.hash_cache:
            # Check for exact equivalence
            for cached_node in self.hash_cache[node_hash]:
                if self._nodes_equivalent(node, cached_node):
                    # Found equivalent node
                    if node_hash not in self.equivalence_classes:
                        self.equivalence_classes[node_hash] = set()
                    self.equivalence_classes[node_hash].add(node_id)
                    
                    # Return canonical representative
                    return min(self.equivalence_classes[node_hash])
        
        # Add new node
        if node_hash not in self.hash_cache:
            self.hash_cache[node_hash] = []
        self.hash_cache[node_hash].append(node)
        
        if node_hash not in self.equivalence_classes:
            self.equivalence_classes[node_hash] = set()
        self.equivalence_classes[node_hash].add(node_id)
        
        return node_id
    
    def _compute_structure_hash(self, node: IRNode) -> str:
        """Compute structural hash ignoring variable names"""
        normalizer = AlphaNormalizer()
        normalized = normalizer.normalize(node)
        return StableIDGenerator.generate_id(normalized)
    
    def _nodes_equivalent(self, node1: IRNode, node2: IRNode) -> bool:
        """Check if two nodes are structurally equivalent"""
        normalizer1 = AlphaNormalizer(seed=1)
        normalizer2 = AlphaNormalizer(seed=1)
        
        norm1 = normalizer1.normalize(node1)
        norm2 = normalizer2.normalize(node2)
        
        return self._deep_equals(norm1, norm2)
    
    def _deep_equals(self, node1: IRNode, node2: IRNode) -> bool:
        """Deep structural equality check"""
        if type(node1) != type(node2):
            return False
            
        if isinstance(node1, Atom):
            return node1.type == node2.type and node1.value == node2.value
        elif isinstance(node1, List_):
            return (len(node1.elements) == len(node2.elements) and
                   all(self._deep_equals(e1, e2) for e1, e2 in zip(node1.elements, node2.elements)))
        elif isinstance(node1, Ref):
            return (node1.id == node2.id and 
                   node1.type == node2.type and
                   self._deep_equals(node1.summary, node2.summary))
        elif isinstance(node1, Path):
            return node1.segments == node2.segments
        elif isinstance(node1, Action):
            return node1.__dict__ == node2.__dict__
        
        return False


class IRCanonicalizer:
    """Main canonicalization orchestrator"""
    
    def __init__(self, enable_deduplication: bool = True):
        self.normalizer = AlphaNormalizer()
        self.clause_sorter = ClauseSorter()
        self.id_generator = StableIDGenerator()
        self.deduplicator = HashBasedDeduplicator() if enable_deduplication else None
    
    def canonicalize(self, node: IRNode, context: Optional[Dict[str, Any]] = None) -> CanonicalForm:
        """Create canonical form of IR node"""
        # Step 1: Alpha-normalize
        normalized = self.normalizer.normalize(node)
        
        # Step 2: Sort clauses
        sorted_clauses = self.clause_sorter.sort_clauses(normalized)
        
        # Step 3: Generate stable ID
        canonical_id = self.id_generator.generate_id(normalized, context)
        
        # Step 4: Check for deduplication
        if self.deduplicator:
            canonical_id = self.deduplicator.add_node(normalized, canonical_id) or canonical_id
        
        return CanonicalForm(
            form=normalized,
            canonical_id=canonical_id,
            variable_map=self.normalizer.var_map.copy(),
            sorted_clauses=sorted_clauses
        )
    
    def batch_canonicalize(self, nodes: List[IRNode], 
                          context: Optional[Dict[str, Any]] = None) -> List[CanonicalForm]:
        """Canonicalize multiple nodes efficiently"""
        return [self.canonicalize(node, context) for node in nodes]
    
    def get_equivalence_classes(self) -> Dict[str, Set[str]]:
        """Get equivalence classes for deduplication analysis"""
        if self.deduplicator:
            return self.deduplicator.equivalence_classes.copy()
        return {}
    
    def reset(self):
        """Reset canonicalizer state"""
        self.normalizer.reset()
        if self.deduplicator:
            self.deduplicator.hash_cache.clear()
            self.deduplicator.equivalence_classes.clear()


# Convenience functions

def canonicalize_node(node: IRNode, context: Optional[Dict[str, Any]] = None) -> CanonicalForm:
    """Convenience function to canonicalize a single node"""
    canonicalizer = IRCanonicalizer()
    return canonicalizer.canonicalize(node, context)

def alpha_normalize(node: IRNode) -> IRNode:
    """Convenience function for alpha-normalization only"""
    normalizer = AlphaNormalizer()
    return normalizer.normalize(node)

def generate_stable_id(node: IRNode, context: Optional[Dict[str, Any]] = None) -> str:
    """Convenience function to generate stable ID"""
    canonical_form = canonicalize_node(node, context)
    return canonical_form.canonical_id

def deduplicate_nodes(nodes: List[Tuple[str, IRNode]]) -> Dict[str, str]:
    """Convenience function for deduplication, returns ID mappings"""
    deduplicator = HashBasedDeduplicator()
    mappings = {}
    
    for node_id, node in nodes:
        canonical_id = deduplicator.add_node(node, node_id)
        mappings[node_id] = canonical_id
    
    return mappings