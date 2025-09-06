"""
Anti-Unification Cache for ARC Program Generation

Implements caching of common program patterns and sub-trees to reduce
search branching and improve efficiency by reusing shared structures
across training examples.
"""

import hashlib
import json
from typing import Dict, List, Any, Optional, Set, Tuple
from collections import defaultdict, Counter
from dataclasses import dataclass
import numpy as np

from ..dsl.grammar import Operation, DSLType


@dataclass
class PatternInfo:
    """
    Information about a cached program pattern.
    
    Attributes:
        operations: List of operations in the pattern
        frequency: How often this pattern appears
        success_rate: Success rate when using this pattern
        avg_cost: Average cost when using this pattern
        contexts: Contexts where this pattern was successful
        last_used: Timestamp of last usage
    """
    operations: List[Operation]
    frequency: int = 1
    success_rate: float = 0.0
    avg_cost: float = float('inf')
    contexts: Set[str] = None
    last_used: float = 0.0
    
    def __post_init__(self):
        if self.contexts is None:
            self.contexts = set()


class AntiUnificationCache:
    """
    Cache for storing and retrieving common program patterns.
    
    Uses anti-unification to identify shared sub-trees across training
    examples and caches successful patterns for reuse in program generation.
    """
    
    def __init__(self, 
                 max_cache_size: int = 1000,
                 min_frequency: int = 2,
                 max_pattern_length: int = 5,
                 decay_factor: float = 0.95):
        """
        Initialize anti-unification cache.
        
        Args:
            max_cache_size: Maximum number of patterns to cache
            min_frequency: Minimum frequency to keep pattern in cache
            max_pattern_length: Maximum length of cached patterns
            decay_factor: Factor for aging cached patterns
        """
        self.max_cache_size = max_cache_size
        self.min_frequency = min_frequency
        self.max_pattern_length = max_pattern_length
        self.decay_factor = decay_factor
        
        # Storage for patterns
        self.pattern_cache: Dict[str, PatternInfo] = {}
        self.expansion_cache: Dict[str, List[List[Operation]]] = {}
        self.type_patterns: Dict[DSLType, List[str]] = defaultdict(list)
        
        # Statistics
        self.stats = {
            'total_patterns': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'patterns_added': 0,
            'patterns_evicted': 0,
        }
    
    def store_pattern(self, 
                     operations: List[Operation],
                     context: str,
                     success: bool = True,
                     cost: float = 0.0):
        """
        Store a program pattern in the cache.
        
        Args:
            operations: List of operations forming the pattern
            context: Context string identifying where pattern was used
            success: Whether the pattern was successful
            cost: Cost associated with using this pattern
        """
        if len(operations) > self.max_pattern_length:
            return  # Pattern too long to cache
        
        pattern_key = self._pattern_key(operations)
        
        if pattern_key in self.pattern_cache:
            # Update existing pattern
            pattern_info = self.pattern_cache[pattern_key]
            pattern_info.frequency += 1
            pattern_info.contexts.add(context)
            
            # Update success rate
            old_rate = pattern_info.success_rate
            old_freq = pattern_info.frequency - 1
            new_success = 1.0 if success else 0.0
            pattern_info.success_rate = (old_rate * old_freq + new_success) / pattern_info.frequency
            
            # Update average cost
            if cost > 0:
                old_cost = pattern_info.avg_cost
                if old_cost == float('inf'):
                    pattern_info.avg_cost = cost
                else:
                    pattern_info.avg_cost = (old_cost * old_freq + cost) / pattern_info.frequency
        else:
            # Create new pattern
            pattern_info = PatternInfo(
                operations=operations.copy(),
                frequency=1,
                success_rate=1.0 if success else 0.0,
                avg_cost=cost if cost > 0 else float('inf'),
                contexts={context}
            )
            
            self.pattern_cache[pattern_key] = pattern_info
            self.stats['patterns_added'] += 1
            
            # Index by type
            if operations:
                output_type = operations[-1].signature.output
                self.type_patterns[output_type].append(pattern_key)
        
        self.stats['total_patterns'] = len(self.pattern_cache)
        
        # Evict if cache is too large
        if len(self.pattern_cache) > self.max_cache_size:
            self._evict_patterns()
    
    def get_patterns(self, 
                    input_type: Optional[DSLType] = None,
                    output_type: Optional[DSLType] = None,
                    context: Optional[str] = None,
                    min_success_rate: float = 0.5,
                    max_results: int = 10) -> List[List[Operation]]:
        """
        Retrieve patterns matching specified criteria.
        
        Args:
            input_type: Required input type for patterns
            output_type: Required output type for patterns  
            context: Context to match against
            min_success_rate: Minimum success rate required
            max_results: Maximum number of patterns to return
            
        Returns:
            List of operation sequences matching criteria
        """
        candidates = []
        
        # Get candidate patterns
        if output_type:
            pattern_keys = self.type_patterns.get(output_type, [])
        else:
            pattern_keys = list(self.pattern_cache.keys())
        
        for pattern_key in pattern_keys:
            if pattern_key not in self.pattern_cache:
                continue
                
            pattern_info = self.pattern_cache[pattern_key]
            
            # Filter by success rate
            if pattern_info.success_rate < min_success_rate:
                continue
            
            # Filter by input type
            if input_type and pattern_info.operations:
                required_input = pattern_info.operations[0].signature.inputs[0]
                if required_input != input_type:
                    continue
            
            # Filter by context
            if context and context not in pattern_info.contexts:
                continue
            
            # Score pattern for ranking
            score = self._score_pattern(pattern_info)
            candidates.append((score, pattern_info.operations))
        
        # Sort by score and return top results
        candidates.sort(reverse=True)  # Higher score is better
        return [ops for _, ops in candidates[:max_results]]
    
    def store_expansions(self, cache_key: str, expansions: List[List[Operation]]):
        """
        Store expansion options for a specific context.
        
        Args:
            cache_key: Key identifying the expansion context
            expansions: List of possible expansion operation sequences
        """
        # Limit number of expansions stored
        if len(expansions) > 5:
            # Keep the most diverse expansions
            expansions = self._select_diverse_expansions(expansions, 5)
        
        self.expansion_cache[cache_key] = expansions
        
        # Store individual patterns from expansions
        for i, expansion in enumerate(expansions):
            if expansion:  # Non-empty expansion
                context = f"{cache_key}_expansion_{i}"
                self.store_pattern(expansion, context, success=True)
    
    def get_expansions(self, cache_key: str) -> Optional[List[List[Operation]]]:
        """
        Get cached expansions for a context.
        
        Args:
            cache_key: Key identifying the expansion context
            
        Returns:
            List of expansion sequences, or None if not cached
        """
        if cache_key in self.expansion_cache:
            self.stats['cache_hits'] += 1
            return self.expansion_cache[cache_key]
        else:
            self.stats['cache_misses'] += 1
            return None
    
    def extract_common_patterns(self, 
                               programs: List[List[Operation]],
                               min_frequency: int = 2) -> List[List[Operation]]:
        """
        Extract common sub-patterns from a set of programs.
        
        Args:
            programs: List of programs to analyze
            min_frequency: Minimum frequency for a pattern to be considered
            
        Returns:
            List of common patterns found
        """
        # Extract all possible sub-patterns
        subpatterns = defaultdict(int)
        
        for program in programs:
            # Extract all contiguous subsequences
            for start in range(len(program)):
                for end in range(start + 1, min(start + self.max_pattern_length + 1, len(program) + 1)):
                    subpattern = program[start:end]
                    if len(subpattern) >= 1:  # At least one operation
                        pattern_key = self._pattern_key(subpattern)
                        subpatterns[pattern_key] += 1
        
        # Filter by frequency and convert back to operation lists
        common_patterns = []
        for pattern_key, frequency in subpatterns.items():
            if frequency >= min_frequency:
                # Reconstruct pattern from key (simplified approach)
                # In practice, you'd store the actual operations
                # For now, return patterns we've already cached
                if pattern_key in self.pattern_cache:
                    pattern_ops = self.pattern_cache[pattern_key].operations
                    common_patterns.append(pattern_ops)
        
        return common_patterns
    
    def unify_patterns(self, 
                      pattern1: List[Operation], 
                      pattern2: List[Operation]) -> Optional[List[Operation]]:
        """
        Attempt to unify two patterns into a more general pattern.
        
        Args:
            pattern1: First pattern
            pattern2: Second pattern
            
        Returns:
            Unified pattern, or None if unification fails
        """
        if len(pattern1) != len(pattern2):
            return None
        
        unified = []
        
        for op1, op2 in zip(pattern1, pattern2):
            if op1.name == op2.name and op1.signature == op2.signature:
                # Identical operations - keep as is
                unified.append(op1)
            else:
                # Different operations - could implement more sophisticated unification
                # For now, fail unification
                return None
        
        return unified if unified else None
    
    def age_patterns(self):
        """Age patterns by reducing their scores over time."""
        for pattern_info in self.pattern_cache.values():
            pattern_info.success_rate *= self.decay_factor
            # Reduce frequency to allow for eviction of old patterns
            if pattern_info.frequency > 1:
                pattern_info.frequency = max(1, int(pattern_info.frequency * self.decay_factor))
    
    def _pattern_key(self, operations: List[Operation]) -> str:
        """Generate unique key for a pattern."""
        # Create key based on operation names and signatures
        key_data = []
        for op in operations:
            op_data = {
                'name': op.name,
                'inputs': [t.value for t in op.signature.inputs],
                'output': op.signature.output.value
            }
            key_data.append(op_data)
        
        # Hash the key data for efficient storage
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()[:16]
    
    def _score_pattern(self, pattern_info: PatternInfo) -> float:
        """Score a pattern for ranking."""
        score = 0.0
        
        # Success rate contribution
        score += pattern_info.success_rate * 10.0
        
        # Frequency contribution (with diminishing returns)
        freq_score = min(5.0, np.log1p(pattern_info.frequency))
        score += freq_score
        
        # Cost contribution (lower cost is better)
        if pattern_info.avg_cost != float('inf'):
            cost_score = max(0.0, 10.0 - pattern_info.avg_cost)
            score += cost_score * 0.5
        
        # Context diversity contribution
        context_diversity = min(3.0, len(pattern_info.contexts))
        score += context_diversity
        
        return score
    
    def _select_diverse_expansions(self, 
                                  expansions: List[List[Operation]], 
                                  count: int) -> List[List[Operation]]:
        """Select diverse set of expansions to store."""
        if len(expansions) <= count:
            return expansions
        
        # Simple diversity selection based on operation differences
        selected = [expansions[0]]  # Always include first
        
        for expansion in expansions[1:]:
            if len(selected) >= count:
                break
                
            # Check if this expansion is sufficiently different
            is_diverse = True
            expansion_ops = set(op.name for op in expansion)
            
            for selected_expansion in selected:
                selected_ops = set(op.name for op in selected_expansion)
                overlap = len(expansion_ops.intersection(selected_ops))
                total_ops = len(expansion_ops.union(selected_ops))
                
                if total_ops > 0 and overlap / total_ops > 0.8:  # Too similar
                    is_diverse = False
                    break
            
            if is_diverse:
                selected.append(expansion)
        
        return selected
    
    def _evict_patterns(self):
        """Evict least useful patterns when cache is full."""
        # Sort patterns by usefulness (frequency * success_rate)
        patterns_by_score = []
        
        for pattern_key, pattern_info in self.pattern_cache.items():
            usefulness = pattern_info.frequency * pattern_info.success_rate
            patterns_by_score.append((usefulness, pattern_key))
        
        patterns_by_score.sort()  # Lowest score first
        
        # Remove least useful patterns
        num_to_remove = len(self.pattern_cache) - self.max_cache_size + 100  # Remove extra for buffer
        
        for _, pattern_key in patterns_by_score[:num_to_remove]:
            if pattern_key in self.pattern_cache:
                pattern_info = self.pattern_cache[pattern_key]
                
                # Only evict if frequency is low enough
                if pattern_info.frequency < self.min_frequency:
                    del self.pattern_cache[pattern_key]
                    self.stats['patterns_evicted'] += 1
                    
                    # Remove from type index
                    if pattern_info.operations:
                        output_type = pattern_info.operations[-1].signature.output
                        if pattern_key in self.type_patterns[output_type]:
                            self.type_patterns[output_type].remove(pattern_key)
    
    def clear_cache(self):
        """Clear all cached patterns."""
        self.pattern_cache.clear()
        self.expansion_cache.clear()
        self.type_patterns.clear()
        
        # Reset stats except for accumulated counters
        self.stats['total_patterns'] = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get cache statistics."""
        stats = self.stats.copy()
        
        # Add current state information
        stats.update({
            'current_patterns': len(self.pattern_cache),
            'expansion_cache_size': len(self.expansion_cache),
            'type_pattern_counts': {
                str(k): len(v) for k, v in self.type_patterns.items()
            }
        })
        
        return stats
    
    def get_pattern_info(self, pattern_key: str) -> Optional[PatternInfo]:
        """Get information about a specific pattern."""
        return self.pattern_cache.get(pattern_key)
    
    def list_patterns(self, 
                     sort_by: str = 'frequency',
                     limit: int = 20) -> List[Tuple[str, PatternInfo]]:
        """
        List patterns sorted by specified criteria.
        
        Args:
            sort_by: Sorting criteria ('frequency', 'success_rate', 'cost')
            limit: Maximum number of patterns to return
            
        Returns:
            List of (pattern_key, pattern_info) tuples
        """
        patterns = list(self.pattern_cache.items())
        
        if sort_by == 'frequency':
            patterns.sort(key=lambda x: x[1].frequency, reverse=True)
        elif sort_by == 'success_rate':
            patterns.sort(key=lambda x: x[1].success_rate, reverse=True)
        elif sort_by == 'cost':
            patterns.sort(key=lambda x: x[1].avg_cost)
        else:
            # Default to frequency
            patterns.sort(key=lambda x: x[1].frequency, reverse=True)
        
        return patterns[:limit]