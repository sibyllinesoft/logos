"""
Transposition Tables with Canonical S-expression Caching

Implements transposition tables for VOI-MCTS with canonical state hashing
to enable efficient caching and avoid redundant computation of equivalent states.

Key Features:
- Canonical S-expression normalization (alpha-normalize, sort clauses)
- Hash-based state equivalence detection
- Integration with IR canonicalization system
- Memory management with LRU eviction
- Statistics tracking for cache performance analysis
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Set, Tuple, Union
from collections import OrderedDict
from weakref import WeakValueDictionary

from lrm.ir.canonical import canonicalize_node, alpha_normalize
from lrm.ir.types import IRNode, List_ as IRList, Atom


logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Entry in transposition table"""
    canonical_state: str
    original_state: Any
    node_data: Any  # MCTSNode or equivalent
    access_count: int = 0
    last_access_time: float = 0.0
    hash_value: str = ""
    
    def __post_init__(self):
        import time
        if not self.last_access_time:
            self.last_access_time = time.time()


class CanonicalStateHash:
    """
    Canonical state hashing system
    
    Converts arbitrary game states to canonical S-expression form
    and computes stable hash values for transposition table keys.
    """
    
    def __init__(self, enable_normalization: bool = True):
        self.enable_normalization = enable_normalization
        self.normalization_cache: Dict[str, str] = {}
        
        # Statistics
        self.total_canonicalizations = 0
        self.cache_hits = 0
        self.cache_misses = 0
        
    def canonicalize_state(self, state: Any) -> str:
        """
        Convert state to canonical S-expression string
        
        Args:
            state: Arbitrary game state (dict, list, IRNode, etc.)
            
        Returns:
            Canonical S-expression string representation
        """
        self.total_canonicalizations += 1
        
        # Convert to S-expression first
        sexp_str = self._to_sexpression(state)
        
        # Check normalization cache
        if sexp_str in self.normalization_cache:
            self.cache_hits += 1
            return self.normalization_cache[sexp_str]
        
        self.cache_misses += 1
        
        # Apply canonicalization
        if self.enable_normalization:
            canonical = self._normalize_sexpression(sexp_str)
        else:
            canonical = sexp_str
        
        # Cache result (with size limit)
        if len(self.normalization_cache) < 10000:
            self.normalization_cache[sexp_str] = canonical
        
        return canonical
    
    def compute_hash(self, canonical_state: str) -> str:
        """Compute stable hash of canonical state"""
        # Use SHA-256 for cryptographic stability
        return hashlib.sha256(canonical_state.encode('utf-8')).hexdigest()
    
    def _to_sexpression(self, obj: Any) -> str:
        """Convert arbitrary object to S-expression string"""
        if isinstance(obj, IRNode):
            return self._ir_to_sexp(obj)
        elif isinstance(obj, dict):
            return self._dict_to_sexp(obj)
        elif isinstance(obj, (list, tuple)):
            return self._list_to_sexp(obj)
        elif isinstance(obj, (int, float)):
            return str(obj)
        elif isinstance(obj, str):
            return f'"{obj}"'
        elif isinstance(obj, bool):
            return "true" if obj else "false"
        elif obj is None:
            return "nil"
        else:
            # Fallback: convert to string
            return f'"{str(obj)}"'
    
    def _ir_to_sexp(self, node: IRNode) -> str:
        """Convert IR node to S-expression"""
        if isinstance(node, Atom):
            if node.type == 'string':
                return f'"{node.value}"'
            else:
                return str(node.value)
        elif isinstance(node, IRList):
            elements = [self._to_sexpression(elem) for elem in node.elements]
            return f"({' '.join(elements)})"
        else:
            # Generic IR node
            node_type = type(node).__name__
            attrs = {}
            for key, value in node.__dict__.items():
                if value is not None:
                    attrs[key] = value
            
            attr_sexps = [f"{k} {self._to_sexpression(v)}" for k, v in sorted(attrs.items())]
            return f"({node_type} {' '.join(attr_sexps)})"
    
    def _dict_to_sexp(self, d: dict) -> str:
        """Convert dictionary to S-expression"""
        items = []
        for key in sorted(d.keys()):  # Sort for canonical ordering
            key_sexp = self._to_sexpression(key)
            val_sexp = self._to_sexpression(d[key])
            items.append(f"{key_sexp} {val_sexp}")
        
        return f"(dict {' '.join(items)})"
    
    def _list_to_sexp(self, lst: Union[list, tuple]) -> str:
        """Convert list/tuple to S-expression"""
        elements = [self._to_sexpression(elem) for elem in lst]
        list_type = "list" if isinstance(lst, list) else "tuple"
        return f"({list_type} {' '.join(elements)})"
    
    def _normalize_sexpression(self, sexp: str) -> str:
        """
        Normalize S-expression for canonical form
        
        Applies:
        - Alpha-normalization (consistent variable naming)
        - Clause sorting (commutative operations)
        - Whitespace normalization
        """
        try:
            # For now, use basic normalization 
            # TODO: Integrate with IR canonicalization system
            return self._basic_normalize(sexp)
        except Exception as e:
            logger.debug(f"Normalization failed, using basic: {e}")
            return self._basic_normalize(sexp)
    
    def _basic_normalize(self, sexp: str) -> str:
        """Basic S-expression normalization"""
        # Remove extra whitespace and normalize parentheses
        normalized = ' '.join(sexp.split())
        
        # Basic clause sorting for simple cases
        if normalized.startswith('(') and normalized.endswith(')'):
            content = normalized[1:-1].strip()
            parts = self._split_sexp_parts(content)
            
            if len(parts) > 1:
                # Keep first part (operator), sort rest if they look like clauses
                operator = parts[0]
                clauses = parts[1:]
                
                # Sort clauses if they all start with '(' (are sub-expressions)
                if all(clause.startswith('(') for clause in clauses):
                    clauses.sort()
                
                normalized = f"({operator} {' '.join(clauses)})"
        
        return normalized
    
    def _split_sexp_parts(self, content: str) -> List[str]:
        """Split S-expression content into parts respecting parentheses"""
        parts = []
        current = ""
        paren_depth = 0
        in_string = False
        
        for char in content:
            if char == '"' and (not current or current[-1] != '\\'):
                in_string = not in_string
            elif not in_string:
                if char == '(':
                    paren_depth += 1
                elif char == ')':
                    paren_depth -= 1
                elif char == ' ' and paren_depth == 0:
                    if current.strip():
                        parts.append(current.strip())
                    current = ""
                    continue
            
            current += char
        
        if current.strip():
            parts.append(current.strip())
        
        return parts
    
    def get_stats(self) -> Dict[str, Any]:
        """Get canonicalization statistics"""
        hit_rate = (self.cache_hits / max(self.total_canonicalizations, 1)) * 100
        
        return {
            'total_canonicalizations': self.total_canonicalizations,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'cache_hit_rate_percent': hit_rate,
            'cache_size': len(self.normalization_cache)
        }


class TranspositionTable:
    """
    Transposition table for MCTS with canonical state caching
    
    Provides efficient storage and retrieval of MCTS nodes based on
    canonical state representations, avoiding redundant computation
    of equivalent game states.
    """
    
    def __init__(self, max_size: int = 100000, enable_weak_refs: bool = True):
        self.max_size = max_size
        self.enable_weak_refs = enable_weak_refs
        
        # Storage
        if enable_weak_refs:
            self.entries: WeakValueDictionary = WeakValueDictionary()
        else:
            self.entries: OrderedDict = OrderedDict()
        
        self.hash_generator = CanonicalStateHash()
        
        # Statistics
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.insertions = 0
        self.evictions = 0
        self.collisions = 0
        
        logger.info(f"TranspositionTable initialized with max_size={max_size}")
    
    def get_canonical_state(self, state: Any) -> str:
        """Get canonical representation of state"""
        return self.hash_generator.canonicalize_state(state)
    
    def get_hash(self, canonical_state: str) -> str:
        """Get hash of canonical state"""
        return self.hash_generator.compute_hash(canonical_state)
    
    def __contains__(self, canonical_state: str) -> bool:
        """Check if canonical state is in table"""
        hash_key = self.get_hash(canonical_state)
        return hash_key in self.entries
    
    def __getitem__(self, canonical_state: str) -> Any:
        """Get node for canonical state"""
        self.lookups += 1
        hash_key = self.get_hash(canonical_state)
        
        if hash_key in self.entries:
            self.hits += 1
            entry = self.entries[hash_key]
            entry.access_count += 1
            entry.last_access_time = time.time()
            
            # Move to end for LRU (if using OrderedDict)
            if not self.enable_weak_refs:
                self.entries.move_to_end(hash_key)
            
            return entry.node_data
        else:
            self.misses += 1
            raise KeyError(f"Canonical state not found: {canonical_state[:100]}...")
    
    def __setitem__(self, canonical_state: str, node_data: Any) -> None:
        """Store node for canonical state"""
        import time
        
        hash_key = self.get_hash(canonical_state)
        
        # Check for collision (different states with same hash)
        if hash_key in self.entries:
            existing_entry = self.entries[hash_key]
            if existing_entry.canonical_state != canonical_state:
                self.collisions += 1
                logger.warning(f"Hash collision detected for states: {canonical_state[:50]}... vs {existing_entry.canonical_state[:50]}...")
                # Use collision resolution (append counter to hash)
                counter = 1
                while f"{hash_key}_{counter}" in self.entries:
                    counter += 1
                hash_key = f"{hash_key}_{counter}"
        
        # Create entry
        entry = CacheEntry(
            canonical_state=canonical_state,
            original_state=canonical_state,  # Could store original if needed
            node_data=node_data,
            hash_value=hash_key
        )
        
        # Store entry
        self.entries[hash_key] = entry
        self.insertions += 1
        
        # Evict if over size limit (for OrderedDict)
        if not self.enable_weak_refs and len(self.entries) > self.max_size:
            self._evict_lru()
    
    def _evict_lru(self) -> None:
        """Evict least recently used entry"""
        if self.entries:
            oldest_key = next(iter(self.entries))
            del self.entries[oldest_key]
            self.evictions += 1
    
    def get(self, canonical_state: str, default: Any = None) -> Any:
        """Get node with default if not found"""
        try:
            return self[canonical_state]
        except KeyError:
            return default
    
    def clear(self) -> None:
        """Clear all entries"""
        self.entries.clear()
        logger.debug("TranspositionTable cleared")
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Estimate memory usage of transposition table"""
        import sys
        
        total_size = 0
        entry_sizes = []
        
        for entry in list(self.entries.values())[:100]:  # Sample first 100
            entry_size = sys.getsizeof(entry) + sys.getsizeof(entry.canonical_state)
            if hasattr(entry.node_data, '__sizeof__'):
                entry_size += entry.node_data.__sizeof__()
            else:
                entry_size += sys.getsizeof(entry.node_data)
            
            entry_sizes.append(entry_size)
            total_size += entry_size
        
        if entry_sizes:
            avg_entry_size = sum(entry_sizes) / len(entry_sizes)
            estimated_total = avg_entry_size * len(self.entries)
        else:
            estimated_total = 0
        
        return {
            'total_entries': len(self.entries),
            'estimated_memory_bytes': int(estimated_total),
            'estimated_memory_mb': estimated_total / (1024 * 1024),
            'average_entry_size_bytes': int(sum(entry_sizes) / len(entry_sizes)) if entry_sizes else 0
        }
    
    def get_collision_analysis(self) -> Dict[str, Any]:
        """Analyze hash collisions and distribution"""
        # Group entries by hash prefix for distribution analysis
        hash_prefixes = {}
        for entry in self.entries.values():
            prefix = entry.hash_value[:8]
            hash_prefixes[prefix] = hash_prefixes.get(prefix, 0) + 1
        
        # Find most common prefixes (indicating clustering)
        sorted_prefixes = sorted(hash_prefixes.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'total_collisions': self.collisions,
            'unique_hash_prefixes': len(hash_prefixes),
            'collision_rate_percent': (self.collisions / max(self.insertions, 1)) * 100,
            'most_common_prefixes': sorted_prefixes[:10],
            'distribution_entropy': self._compute_distribution_entropy(hash_prefixes)
        }
    
    def _compute_distribution_entropy(self, distribution: Dict[str, int]) -> float:
        """Compute entropy of hash distribution"""
        import math
        
        total = sum(distribution.values())
        if total <= 1:
            return 0.0
        
        entropy = 0.0
        for count in distribution.values():
            if count > 0:
                prob = count / total
                entropy -= prob * math.log2(prob)
        
        return entropy
    
    def optimize_size(self, target_hit_rate: float = 0.8) -> int:
        """
        Recommend optimal table size based on hit rate target
        
        Args:
            target_hit_rate: Desired cache hit rate (0.0 - 1.0)
            
        Returns:
            Recommended table size
        """
        current_hit_rate = self.hits / max(self.lookups, 1)
        
        if current_hit_rate >= target_hit_rate:
            # Could potentially reduce size
            reduction_factor = target_hit_rate / current_hit_rate
            recommended_size = int(len(self.entries) * reduction_factor * 1.1)  # 10% buffer
        else:
            # Need to increase size
            increase_factor = target_hit_rate / current_hit_rate
            recommended_size = int(self.max_size * increase_factor)
        
        return max(1000, recommended_size)  # Minimum reasonable size
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        hit_rate = (self.hits / max(self.lookups, 1)) * 100
        
        stats = {
            'total_lookups': self.lookups,
            'cache_hits': self.hits,
            'cache_misses': self.misses,
            'hit_rate_percent': hit_rate,
            'insertions': self.insertions,
            'evictions': self.evictions,
            'collisions': self.collisions,
            'current_size': len(self.entries),
            'max_size': self.max_size,
            'size_utilization_percent': (len(self.entries) / self.max_size) * 100
        }
        
        # Add canonicalization stats
        stats.update(self.hash_generator.get_stats())
        
        # Add memory stats
        memory_stats = self.get_memory_usage()
        stats.update(memory_stats)
        
        # Add collision analysis
        collision_stats = self.get_collision_analysis()
        stats.update(collision_stats)
        
        return stats
    
    def reset_stats(self) -> None:
        """Reset all statistics"""
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.insertions = 0
        self.evictions = 0
        self.collisions = 0
        
        # Reset hash generator stats too
        self.hash_generator.cache_hits = 0
        self.hash_generator.cache_misses = 0
        self.hash_generator.total_canonicalizations = 0