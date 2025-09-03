"""
Property tests for IR canonicalization system  
Tests alpha-normalization, stable ID generation, and deduplication
SEED=1337 for reproducibility
"""

import pytest
import hypothesis
from hypothesis import given, strategies as st, settings, assume
from typing import Dict, List, Set, Any
import random

from lrm.ir.canonical import (
    IRCanonicalizer, AlphaNormalizer, ClauseSorter, StableIDGenerator,
    HashBasedDeduplicator, CanonicalForm,
    canonicalize_node, alpha_normalize, generate_stable_id, deduplicate_nodes
)
from lrm.ir.types import (
    IRNode, Atom, List_, Ref, Path,
    CollapseAction, ExpandAction, CreateIndexAction, QueryAction
)

# Set hypothesis seed for reproducibility
hypothesis.settings.register_profile("canonical_reproducible",
                                    random_state=1337,
                                    max_examples=100,
                                    deadline=None)
hypothesis.settings.load_profile("canonical_reproducible")


# Strategies for generating test data

@st.composite 
def atom_strategy(draw):
    """Generate atoms with various types"""
    atom_type = draw(st.sampled_from(['symbol', 'string', 'number', 'boolean']))
    
    if atom_type == 'symbol':
        value = draw(st.text(min_size=1, max_size=20, alphabet=st.characters(min_codepoint=65, max_codepoint=122)))
    elif atom_type == 'string':
        value = draw(st.text(min_size=0, max_size=50))
    elif atom_type == 'number':
        value = draw(st.floats(min_value=-1000, max_value=1000))
    else:  # boolean
        value = draw(st.booleans())
    
    return Atom(value=value, type=atom_type)

@st.composite
def list_strategy(draw, max_depth=3):
    """Generate nested list structures"""
    if max_depth <= 0:
        return draw(atom_strategy())
    
    size = draw(st.integers(min_value=0, max_value=5))
    elements = []
    
    for _ in range(size):
        element = draw(st.one_of(
            atom_strategy(),
            list_strategy(max_depth=max_depth-1) if max_depth > 1 else atom_strategy()
        ))
        elements.append(element)
    
    return List_(elements=elements)

@st.composite
def ref_strategy(draw):
    """Generate reference nodes"""
    ref_id = draw(st.text(min_size=1, max_size=20, alphabet=st.characters(min_codepoint=65, max_codepoint=122)))
    ref_type = draw(st.sampled_from(['event-log', 'belief', 'trace']))
    summary = draw(atom_strategy())
    
    low_cred = draw(st.floats(min_value=0, max_value=1))
    high_cred = draw(st.floats(min_value=low_cred, max_value=1))
    cred = [low_cred, high_cred]
    
    wit = draw(st.text(min_size=64, max_size=64, alphabet='0123456789abcdef'))
    
    return Ref(id=ref_id, type=ref_type, summary=summary, cred=cred, wit=wit)

@st.composite
def variable_atom_strategy(draw):
    """Generate atoms that look like variables"""
    # Variables start with lowercase or contain numbers
    prefix = draw(st.sampled_from(['var', 'x', 'temp', 'ref']))
    suffix = draw(st.integers(min_value=0, max_value=999))
    value = f"{prefix}{suffix}"
    return Atom(value=value, type='symbol')

@st.composite  
def commutative_list_strategy(draw):
    """Generate lists with commutative operators"""
    operator = draw(st.sampled_from(['and', 'or', '+', '*']))
    op_atom = Atom(value=operator, type='symbol')
    
    num_args = draw(st.integers(min_value=2, max_value=5))
    args = [draw(atom_strategy()) for _ in range(num_args)]
    
    return List_(elements=[op_atom] + args)


class TestAlphaNormalizationProperties:
    """Property tests for alpha-normalization"""
    
    @given(variable_atom_strategy())
    def test_variable_renaming_consistency(self, var_atom: Atom):
        """Property: Same variables get same normalized names"""
        normalizer = AlphaNormalizer()
        
        # Normalize same variable twice
        normalized1 = normalizer._normalize_atom(var_atom)
        normalized2 = normalizer._normalize_atom(var_atom)
        
        assert normalized1.value == normalized2.value
        assert normalized1.value.startswith('α')  # Should be alpha-normalized
    
    @given(st.lists(variable_atom_strategy(), min_size=2, max_size=10))
    def test_different_variables_get_different_names(self, var_atoms: List[Atom]):
        """Property: Different variables get different normalized names"""
        # Ensure variables have different original names
        unique_vars = []
        seen_values = set()
        for atom in var_atoms:
            if atom.value not in seen_values:
                unique_vars.append(atom)
                seen_values.add(atom.value)
        
        assume(len(unique_vars) >= 2)
        
        normalizer = AlphaNormalizer()
        normalized_values = set()
        
        for var in unique_vars:
            normalized = normalizer._normalize_atom(var)
            normalized_values.add(normalized.value)
        
        # Should have same number of unique normalized names
        assert len(normalized_values) == len(unique_vars)
    
    @given(atom_strategy())
    def test_constants_unchanged_by_normalization(self, atom: Atom):
        """Property: Non-variable atoms should remain unchanged"""
        assume(not atom.value or (isinstance(atom.value, str) and 
                                 atom.value[0].isupper() and 
                                 not any(c.isdigit() for c in str(atom.value))))
        
        normalizer = AlphaNormalizer()
        normalized = normalizer._normalize_atom(atom)
        
        assert normalized.value == atom.value
        assert normalized.type == atom.type
    
    @given(commutative_list_strategy())
    def test_commutative_operation_sorting(self, comm_list: List_):
        """Property: Commutative operations should be sorted consistently"""
        normalizer = AlphaNormalizer()
        
        # Normalize the list
        normalized = normalizer._normalize_list(comm_list)
        
        # Should have same operator at head
        assert normalized.elements[0].value == comm_list.elements[0].value
        
        # Arguments should be sorted
        args = normalized.elements[1:]
        if len(args) >= 2:
            # Check that arguments are in sorted order
            for i in range(len(args) - 1):
                key1 = normalizer._node_sort_key(args[i])
                key2 = normalizer._node_sort_key(args[i + 1])
                assert key1 <= key2
    
    @given(list_strategy(max_depth=2))
    def test_normalization_preserves_structure(self, lst: List_):
        """Property: Normalization preserves overall structure"""
        normalizer = AlphaNormalizer()
        normalized = normalizer._normalize_list(lst)
        
        assert len(normalized.elements) == len(lst.elements)
        assert isinstance(normalized, List_)
        
        for orig, norm in zip(lst.elements, normalized.elements):
            assert type(norm) == type(orig)
    
    @given(ref_strategy())
    def test_ref_normalization_preserves_metadata(self, ref: Ref):
        """Property: Reference normalization preserves non-variable metadata"""
        normalizer = AlphaNormalizer()
        normalized = normalizer._normalize_ref(ref)
        
        # Type, credibility, and witness should be unchanged
        assert normalized.type == ref.type
        assert normalized.cred == ref.cred
        assert normalized.wit == ref.wit
        
        # ID might be normalized if it looks like a variable
        if normalizer._is_variable(ref.id):
            assert normalized.id.startswith('α')
        else:
            assert normalized.id == ref.id


class TestStableIDProperties:
    """Property tests for stable ID generation"""
    
    @given(atom_strategy())
    def test_stable_id_deterministic(self, atom: Atom):
        """Property: Stable ID generation is deterministic"""
        id1 = StableIDGenerator.generate_id(atom)
        id2 = StableIDGenerator.generate_id(atom)
        
        assert id1 == id2
        assert len(id1) == 64  # SHA256 hex length
        assert all(c in '0123456789abcdef' for c in id1)
    
    @given(atom_strategy(), atom_strategy())
    def test_different_nodes_different_ids(self, atom1: Atom, atom2: Atom):
        """Property: Different nodes should generate different IDs"""
        assume(atom1.value != atom2.value or atom1.type != atom2.type)
        
        id1 = StableIDGenerator.generate_id(atom1)
        id2 = StableIDGenerator.generate_id(atom2)
        
        assert id1 != id2
    
    @given(atom_strategy(), st.dictionaries(st.text(min_size=1, max_size=10), 
                                          st.text(min_size=1, max_size=20),
                                          min_size=0, max_size=3))
    def test_context_affects_stable_id(self, atom: Atom, context: Dict[str, str]):
        """Property: Context should affect stable ID generation"""
        id_without_context = StableIDGenerator.generate_id(atom, None)
        id_with_context = StableIDGenerator.generate_id(atom, context)
        
        if context:  # If context is non-empty
            assert id_without_context != id_with_context
        else:  # Empty context should be same as None
            assert id_without_context == id_with_context
    
    @given(st.lists(atom_strategy(), min_size=2, max_size=10))
    def test_id_collision_resistance(self, atoms: List[Atom]):
        """Property: ID generation should resist collisions"""
        ids = [StableIDGenerator.generate_id(atom) for atom in atoms]
        
        # Should have no collisions (with high probability)
        assert len(set(ids)) == len([atom for atom in atoms])


class TestClauseSortingProperties:
    """Property tests for clause sorting"""
    
    @given(commutative_list_strategy())
    def test_clause_extraction_completeness(self, comm_list: List_):
        """Property: All clauses should be extracted"""
        clauses = ClauseSorter.sort_clauses(comm_list)
        
        # Should extract at least one clause per argument
        assert len(clauses) >= len(comm_list.elements) - 1  # Minus operator
        
        # All clauses should be non-empty strings
        for clause in clauses:
            assert isinstance(clause, str)
            assert len(clause) > 0
    
    @given(list_strategy(max_depth=2))
    def test_clause_sorting_stability(self, lst: List_):
        """Property: Clause sorting should be stable (same input -> same output)"""
        clauses1 = ClauseSorter.sort_clauses(lst)
        clauses2 = ClauseSorter.sort_clauses(lst)
        
        assert clauses1 == clauses2
    
    @given(commutative_list_strategy())
    def test_sorted_clauses_are_ordered(self, comm_list: List_):
        """Property: Sorted clauses should be in lexicographic order"""
        clauses = ClauseSorter.sort_clauses(comm_list)
        
        # Should be sorted
        assert clauses == sorted(clauses)


class TestDeduplicationProperties:
    """Property tests for hash-based deduplication"""
    
    def test_deduplicator_identifies_identical_nodes(self):
        """Property: Identical nodes should be deduplicated"""
        deduplicator = HashBasedDeduplicator()
        
        atom = Atom(value='test', type='symbol')
        
        id1 = deduplicator.add_node(atom, 'node1')
        id2 = deduplicator.add_node(atom, 'node2')  # Same node, different ID
        
        assert id1 == id2  # Should return same canonical ID
        assert id1 in ['node1', 'node2']  # Should be one of the original IDs
    
    @given(st.lists(atom_strategy(), min_size=2, max_size=10))
    def test_deduplicator_preserves_unique_nodes(self, atoms: List[Atom]):
        """Property: Truly different nodes should not be deduplicated"""
        # Ensure atoms are actually different
        unique_atoms = []
        seen = set()
        for atom in atoms:
            key = (atom.value, atom.type)
            if key not in seen:
                unique_atoms.append(atom)
                seen.add(key)
        
        assume(len(unique_atoms) >= 2)
        
        deduplicator = HashBasedDeduplicator()
        canonical_ids = set()
        
        for i, atom in enumerate(unique_atoms):
            canonical_id = deduplicator.add_node(atom, f'node_{i}')
            canonical_ids.add(canonical_id)
        
        # Should have same number of unique canonical IDs as unique atoms
        assert len(canonical_ids) == len(unique_atoms)
    
    def test_deduplicator_equivalence_classes(self):
        """Property: Deduplicator should maintain correct equivalence classes"""
        deduplicator = HashBasedDeduplicator()
        
        # Add some identical and different nodes
        atom1 = Atom(value='test', type='symbol')
        atom2 = Atom(value='test', type='symbol')  # Same as atom1
        atom3 = Atom(value='different', type='symbol')  # Different
        
        deduplicator.add_node(atom1, 'id1')
        deduplicator.add_node(atom2, 'id2')
        deduplicator.add_node(atom3, 'id3')
        
        # Should have 2 equivalence classes
        eq_classes = deduplicator.equivalence_classes
        assert len(eq_classes) == 2
        
        # One class should have 2 members, other should have 1
        class_sizes = [len(members) for members in eq_classes.values()]
        class_sizes.sort()
        assert class_sizes == [1, 2]


class TestCanonicalizationIntegration:
    """Integration tests for full canonicalization process"""
    
    @given(st.one_of(atom_strategy(), list_strategy(max_depth=2), ref_strategy()))
    def test_canonicalization_is_idempotent(self, node: IRNode):
        """Property: Canonicalizing twice should give same result"""
        canonicalizer = IRCanonicalizer()
        
        canonical1 = canonicalizer.canonicalize(node)
        canonical2 = canonicalizer.canonicalize(canonical1.form)
        
        assert canonical1.canonical_id == canonical2.canonical_id
    
    @given(st.lists(atom_strategy(), min_size=1, max_size=20))
    def test_batch_canonicalization_consistency(self, atoms: List[Atom]):
        """Property: Batch canonicalization should be consistent with individual"""
        canonicalizer = IRCanonicalizer(enable_deduplication=False)
        
        # Individual canonicalization
        individual_results = [canonicalizer.canonicalize(atom) for atom in atoms]
        canonicalizer.reset()
        
        # Batch canonicalization  
        batch_results = canonicalizer.batch_canonicalize(atoms)
        
        # Should have same number of results
        assert len(individual_results) == len(batch_results)
        
        # Each result should be equivalent (though not necessarily identical due to state)
        for ind, batch in zip(individual_results, batch_results):
            # At minimum, the normalized forms should have same structure
            assert type(ind.form) == type(batch.form)
    
    def test_canonicalization_with_deduplication(self):
        """Property: Canonicalization with deduplication should reduce equivalent nodes"""
        canonicalizer = IRCanonicalizer(enable_deduplication=True)
        
        # Create several equivalent atoms
        atoms = [Atom(value='test', type='symbol') for _ in range(5)]
        # Add one different atom
        atoms.append(Atom(value='different', type='symbol'))
        
        canonical_forms = canonicalizer.batch_canonicalize(atoms)
        unique_ids = set(cf.canonical_id for cf in canonical_forms)
        
        # Should have 2 unique IDs despite 6 input nodes
        assert len(unique_ids) == 2
        
        # Equivalence classes should show the deduplication
        eq_classes = canonicalizer.get_equivalence_classes()
        assert len(eq_classes) == 2
    
    @given(atom_strategy())
    def test_canonical_form_hash_equality(self, atom: Atom):
        """Property: Canonical forms with same ID should hash equally"""
        canonical1 = canonicalize_node(atom)
        canonical2 = canonicalize_node(atom)
        
        # Should be equal and hash equally
        assert canonical1 == canonical2
        assert hash(canonical1) == hash(canonical2)
    
    @given(st.one_of(atom_strategy(), list_strategy(max_depth=1)))
    def test_variable_mapping_preservation(self, node: IRNode):
        """Property: Variable mappings should be preserved in canonical form"""
        canonicalizer = IRCanonicalizer()
        canonical = canonicalizer.canonicalize(node)
        
        # Variable map should contain consistent mappings
        for original, normalized in canonical.variable_map.items():
            assert normalized.startswith('α')
            assert normalized != original  # Should actually normalize
    
    def test_canonicalization_memory_efficiency(self):
        """Property: Canonicalization should not leak memory over time"""
        canonicalizer = IRCanonicalizer()
        
        # Process many nodes
        for i in range(1000):
            atom = Atom(value=f'test_{i % 10}', type='symbol')  # Some repeats
            canonicalizer.canonicalize(atom)
            
            # Periodically reset to prevent unbounded growth
            if i % 100 == 99:
                initial_classes = len(canonicalizer.get_equivalence_classes())
                canonicalizer.reset()
                after_reset_classes = len(canonicalizer.get_equivalence_classes())
                
                assert after_reset_classes == 0, "Reset should clear equivalence classes"


class TestConvenienceFunctions:
    """Property tests for convenience functions"""
    
    @given(atom_strategy())
    def test_convenience_functions_consistency(self, atom: Atom):
        """Property: Convenience functions should be consistent with full API"""
        # Using convenience function
        canonical_conv = canonicalize_node(atom)
        alpha_conv = alpha_normalize(atom)
        stable_id_conv = generate_stable_id(atom)
        
        # Using full API
        canonicalizer = IRCanonicalizer()
        canonical_full = canonicalizer.canonicalize(atom)
        
        normalizer = AlphaNormalizer()
        alpha_full = normalizer.normalize(atom)
        
        stable_id_full = StableIDGenerator.generate_id(atom)
        
        # Results should be consistent
        assert canonical_conv.canonical_id == canonical_full.canonical_id
        assert stable_id_conv == stable_id_full
        # Alpha normalization might differ due to state, but structure should be same
        assert type(alpha_conv) == type(alpha_full)
    
    def test_deduplicate_nodes_function(self):
        """Property: deduplicate_nodes function should return correct mappings"""
        nodes = [
            ('id1', Atom(value='test', type='symbol')),
            ('id2', Atom(value='test', type='symbol')),  # Duplicate
            ('id3', Atom(value='different', type='symbol'))
        ]
        
        mappings = deduplicate_nodes(nodes)
        
        # Should have mapping for all input IDs
        assert set(mappings.keys()) == {'id1', 'id2', 'id3'}
        
        # id1 and id2 should map to same canonical ID
        assert mappings['id1'] == mappings['id2']
        
        # id3 should map to different canonical ID
        assert mappings['id3'] != mappings['id1']


# Performance and stress tests

class TestCanonicalizationPerformance:
    """Performance property tests for canonicalization"""
    
    @settings(max_examples=5)  # Reduced for performance
    @given(st.integers(min_value=100, max_value=2000))
    def test_canonicalization_performance_scales(self, num_nodes: int):
        """Property: Canonicalization should scale reasonably"""
        canonicalizer = IRCanonicalizer()
        atoms = [Atom(value=f'test_{i % 50}', type='symbol') for i in range(num_nodes)]
        
        import time
        start_time = time.time()
        canonical_forms = canonicalizer.batch_canonicalize(atoms)
        end_time = time.time()
        
        duration = end_time - start_time
        nodes_per_second = num_nodes / max(duration, 0.001)
        
        # Should canonicalize at least 100 nodes per second
        assert nodes_per_second >= 100, f"Only {nodes_per_second:.1f} nodes/sec"
        assert len(canonical_forms) == num_nodes


if __name__ == "__main__":
    # Run basic smoke test
    pytest.main([__file__, "-v", "--tb=short"])