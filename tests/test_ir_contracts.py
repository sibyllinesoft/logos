"""
Property tests for IR contracts system
Tests S-expression grammar, Blackwell dominance, and monotonicity
SEED=1337 for reproducibility
"""

import pytest
import hypothesis
from hypothesis import given, strategies as st, settings
from typing import List

from lrm.ir.contracts import (
    CognitiveOpType,
    SGrammarContract,
    IRContract,
    TypeLattice,
    CostVector,
    InformationValue,
    ProvenanceRecord,
    MonotonicityConstraint,
    make_collapse_op,
    make_expand_op,
    make_create_index_op,
    make_query_op,
    make_gc_mark_op,
    make_gc_sweep_op,
    make_ask_oracle_op,
)
from lrm.ir.types import Atom

# Set hypothesis seed for reproducibility
hypothesis.settings.register_profile(
    "reproducible", random_state=1337, max_examples=100, deadline=None
)
hypothesis.settings.load_profile("reproducible")


class TestTypeLatticeFunctions:
    """Property tests for type lattice operations"""

    @given(
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
                "⊤",
            ]
        )
    )
    def test_subtype_reflexivity(self, type_name: str):
        """Property: Every type is a subtype of itself"""
        lattice = TypeLattice()
        assert lattice.is_subtype(type_name, type_name)

    @given(
        st.sampled_from(
            [
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
            ]
        )
    )
    def test_bottom_subtype_property(self, type_name: str):
        """Property: Bottom type ⊥ is subtype of everything"""
        lattice = TypeLattice()
        assert lattice.is_subtype("⊥", type_name)

    @given(
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
            ]
        )
    )
    def test_top_supertype_property(self, type_name: str):
        """Property: Top type ⊤ is supertype of everything"""
        lattice = TypeLattice()
        assert lattice.is_subtype(type_name, "⊤")

    def test_subtype_transitivity(self):
        """Property: Subtype relation is transitive"""
        lattice = TypeLattice()
        # If A ⊑ B and B ⊑ C, then A ⊑ C
        assert lattice.is_subtype("number", "real")
        assert lattice.is_subtype("real", "⊤")
        assert lattice.is_subtype("number", "⊤")

    @given(
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
                "⊤",
            ]
        ),
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
                "⊤",
            ]
        ),
    )
    def test_meet_commutativity(self, t1: str, t2: str):
        """Property: Meet operation is commutative"""
        lattice = TypeLattice()
        assert lattice.meet(t1, t2) == lattice.meet(t2, t1)

    @given(
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
                "⊤",
            ]
        ),
        st.sampled_from(
            [
                "⊥",
                "unknown",
                "number",
                "real",
                "interval",
                "belief",
                "event",
                "trace",
                "event-log",
                "⊤",
            ]
        ),
    )
    def test_join_commutativity(self, t1: str, t2: str):
        """Property: Join operation is commutative"""
        lattice = TypeLattice()
        assert lattice.join(t1, t2) == lattice.join(t2, t1)


class TestCostVectorProperties:
    """Property tests for cost vector operations"""

    @given(
        st.floats(min_value=0, max_value=1000),
        st.floats(min_value=0, max_value=1000),
        st.floats(min_value=0, max_value=100),
        st.floats(min_value=0, max_value=10),
    )
    def test_cost_addition_commutative(
        self, t1: float, e1: float, c1: float, r1: float
    ):
        """Property: Cost vector addition is commutative"""
        cost1 = CostVector(t1, e1, c1, r1)
        cost2 = CostVector(t1 / 2, e1 / 2, c1 / 2, r1 / 2)

        assert cost1 + cost2 == cost2 + cost1

    @given(
        st.floats(min_value=0, max_value=1000),
        st.floats(min_value=0, max_value=1000),
        st.floats(min_value=0, max_value=100),
        st.floats(min_value=0, max_value=10),
    )
    def test_cost_dominance_reflexivity(self, t: float, e: float, c: float, r: float):
        """Property: Cost vector dominance is reflexive"""
        cost = CostVector(t, e, c, r)
        assert cost >= cost
        assert not cost.dominates(cost)  # Strict dominance is not reflexive

    def test_cost_dominance_transitivity(self):
        """Property: Cost dominance is transitive"""
        cost1 = CostVector(10, 5, 1, 0.5)
        cost2 = CostVector(20, 10, 2, 1.0)
        cost3 = CostVector(30, 15, 3, 1.5)

        assert cost2 >= cost1
        assert cost3 >= cost2
        assert cost3 >= cost1  # Transitivity


class TestInformationValueProperties:
    """Property tests for information value operations"""

    @given(
        st.floats(min_value=0, max_value=10),
        st.floats(min_value=0, max_value=1),
        st.floats(min_value=0, max_value=1),
    )
    def test_information_blackwell_reflexivity(
        self, entropy: float, precision: float, coverage: float
    ):
        """Property: Blackwell ordering is reflexive"""
        info = InformationValue(entropy, precision, coverage)
        assert info <= info
        assert info == info

    def test_information_blackwell_transitivity(self):
        """Property: Blackwell ordering is transitive"""
        info1 = InformationValue(1.0, 0.5, 0.5)
        info2 = InformationValue(1.5, 0.7, 0.6)
        info3 = InformationValue(2.0, 0.8, 0.7)

        assert info1 <= info2
        assert info2 <= info3
        assert info1 <= info3  # Transitivity


class TestProvenanceProperties:
    """Property tests for provenance tracking"""

    @given(
        st.text(min_size=1, max_size=20),
        st.lists(st.text(min_size=64, max_size=64), min_size=0, max_size=5),
        st.text(min_size=1, max_size=50),
        st.text(min_size=1, max_size=20),
    )
    def test_provenance_hash_deterministic(
        self, ref_id: str, parent_hashes: List[str], operation: str, timestamp: str
    ):
        """Property: Provenance hash is deterministic"""
        prov1 = ProvenanceRecord(ref_id, parent_hashes, operation, timestamp, "")
        prov2 = ProvenanceRecord(ref_id, parent_hashes, operation, timestamp, "")

        hash1 = prov1.compute_hash()
        hash2 = prov2.compute_hash()

        assert hash1 == hash2

    @given(
        st.text(min_size=1, max_size=20),
        st.lists(st.text(min_size=64, max_size=64), min_size=0, max_size=5),
        st.text(min_size=1, max_size=50),
        st.text(min_size=1, max_size=20),
    )
    def test_provenance_verification_consistency(
        self, ref_id: str, parent_hashes: List[str], operation: str, timestamp: str
    ):
        """Property: Provenance verification is consistent with hash computation"""
        prov = ProvenanceRecord(ref_id, parent_hashes, operation, timestamp, "")
        computed_hash = prov.compute_hash()
        prov.witness_hash = computed_hash

        assert prov.verify_hash()

    @given(
        st.text(min_size=1, max_size=20),
        st.lists(st.text(min_size=64, max_size=64), min_size=0, max_size=5),
        st.text(min_size=1, max_size=50),
        st.text(min_size=1, max_size=20),
    )
    def test_provenance_hash_collision_resistance(
        self, ref_id: str, parent_hashes: List[str], operation: str, timestamp: str
    ):
        """Property: Small changes should produce different hashes"""
        prov1 = ProvenanceRecord(ref_id, parent_hashes, operation, timestamp, "")
        prov2 = ProvenanceRecord(ref_id + "x", parent_hashes, operation, timestamp, "")

        hash1 = prov1.compute_hash()
        hash2 = prov2.compute_hash()

        assert hash1 != hash2


class TestSGrammarContractProperties:
    """Property tests for S-expression grammar validation"""

    def test_collapse_operation_validation(self):
        """Test collapse operation grammar validation"""
        # Valid collapse operations
        valid_args = [
            {"target": "memory.path", "policy": "extractive_pointers"},
            {"target": "another.path", "policy": "abstractive_intervals"},
        ]

        for args in valid_args:
            assert SGrammarContract.validate_cognitive_op(
                CognitiveOpType.COLLAPSE, args
            )

        # Invalid collapse operations
        invalid_args = [
            {"target": "path"},  # Missing policy
            {"policy": "extractive_pointers"},  # Missing target
            {"target": "path", "policy": "invalid_policy"},  # Invalid policy
            {},  # Empty args
        ]

        for args in invalid_args:
            assert not SGrammarContract.validate_cognitive_op(
                CognitiveOpType.COLLAPSE, args
            )

    def test_expand_operation_validation(self):
        """Test expand operation grammar validation"""
        # Valid expand operations
        valid_args = [
            {"id": "ref123", "policy": "voi_threshold"},
            {"id": "ref456", "policy": "pressure_and_voi"},
        ]

        for args in valid_args:
            assert SGrammarContract.validate_cognitive_op(CognitiveOpType.EXPAND, args)

        # Invalid expand operations
        invalid_args = [
            {"id": "ref123"},  # Missing policy
            {"policy": "voi_threshold"},  # Missing id
            {"id": "ref123", "policy": "invalid_policy"},  # Invalid policy
        ]

        for args in invalid_args:
            assert not SGrammarContract.validate_cognitive_op(
                CognitiveOpType.EXPAND, args
            )

    def test_create_index_operation_validation(self):
        """Test create-index operation grammar validation"""
        # Valid create-index operations
        valid_args = [
            {"target_type": "event-log", "key": "timestamp"},
            {"target_type": "belief", "key": "content"},
            {"target_type": "trace", "key": "entity"},
        ]

        for args in valid_args:
            assert SGrammarContract.validate_cognitive_op(
                CognitiveOpType.CREATE_INDEX, args
            )

        # Invalid create-index operations
        invalid_args = [
            {"target_type": "event-log"},  # Missing key
            {"key": "timestamp"},  # Missing target_type
            {"target_type": "invalid_type", "key": "timestamp"},  # Invalid type
            {"target_type": "event-log", "key": "invalid_key"},  # Invalid key
        ]

        for args in invalid_args:
            assert not SGrammarContract.validate_cognitive_op(
                CognitiveOpType.CREATE_INDEX, args
            )

    @given(st.text(min_size=1, max_size=20), st.integers(min_value=1, max_value=1000))
    def test_query_operation_validation(self, index_id: str, timeout: int):
        """Test query operation grammar validation"""
        # Valid query operations
        valid_args = {"index": index_id, "spec": {"filter": "test"}}
        assert SGrammarContract.validate_cognitive_op(CognitiveOpType.QUERY, valid_args)

        # Invalid query operations
        invalid_args = [
            {"index": index_id},  # Missing spec
            {"spec": {"filter": "test"}},  # Missing index
            {},  # Empty args
        ]

        for args in invalid_args:
            assert not SGrammarContract.validate_cognitive_op(
                CognitiveOpType.QUERY, args
            )


class TestMonotonicityConstraintProperties:
    """Property tests for monotonicity constraint validation"""

    def test_monotonicity_type_refinement(self):
        """Test monotonicity constraint for type refinement"""
        lattice = TypeLattice()

        # Valid refinements (subtype -> supertype is invalid)
        valid_constraints = [
            MonotonicityConstraint(
                "ref1",
                Atom("old", "symbol"),
                Atom("new", "symbol"),
                "unknown",
                "number",
                (0.0, 1.0),
                (0.2, 0.8),
            ),
            MonotonicityConstraint(
                "ref2",
                Atom("old", "symbol"),
                Atom("new", "symbol"),
                "number",
                "real",
                (0.1, 0.9),
                (0.3, 0.7),
            ),
        ]

        for constraint in valid_constraints:
            assert constraint.is_valid_refinement(lattice)

        # Invalid refinements (breaks type ordering)
        invalid_constraints = [
            MonotonicityConstraint(
                "ref1",
                Atom("old", "symbol"),
                Atom("new", "symbol"),
                "real",
                "number",
                (0.0, 1.0),
                (0.2, 0.8),
            ),  # Type goes backwards
            MonotonicityConstraint(
                "ref2",
                Atom("old", "symbol"),
                Atom("new", "symbol"),
                "number",
                "real",
                (0.3, 0.7),
                (0.1, 0.9),
            ),  # Credibility widens
        ]

        for constraint in invalid_constraints:
            assert not constraint.is_valid_refinement(lattice)

    @given(
        st.floats(min_value=0, max_value=1),
        st.floats(min_value=0, max_value=1),
        st.floats(min_value=0, max_value=1),
        st.floats(min_value=0, max_value=1),
    )
    def test_monotonicity_credibility_narrowing(
        self, old_low: float, old_high: float, new_low: float, new_high: float
    ):
        """Property: Credibility intervals can only narrow or stay same"""
        # Ensure proper intervals
        if old_low > old_high:
            old_low, old_high = old_high, old_low
        if new_low > new_high:
            new_low, new_high = new_high, new_low

        constraint = MonotonicityConstraint(
            "ref1",
            Atom("old", "symbol"),
            Atom("new", "symbol"),
            "number",
            "number",  # Same type
            (old_low, old_high),
            (new_low, new_high),
        )

        lattice = TypeLattice()
        is_valid = constraint.is_valid_refinement(lattice)

        # Should be valid iff new interval is contained in old interval
        expected_valid = (
            new_low >= old_low
            and new_high <= old_high
            and (new_high - new_low) <= (old_high - old_low)
        )

        assert is_valid == expected_valid


class TestIRContractIntegration:
    """Integration tests for IR contract system"""

    def test_ir_contract_error_rate_tracking(self):
        """Test error rate tracking in IR contract system"""
        contract = IRContract()

        # Validate some operations
        for _ in range(100):
            # Valid operations
            contract.validate_operation(
                CognitiveOpType.COLLAPSE,
                {"target": "path", "policy": "extractive_pointers"},
            )
            contract.validate_operation(
                CognitiveOpType.EXPAND, {"id": "ref123", "policy": "voi_threshold"}
            )

        # Invalid operations
        for _ in range(5):
            contract.validate_operation(
                CognitiveOpType.COLLAPSE, {"target": "path"}
            )  # Missing policy

        rates = contract.get_error_rates()

        # Should have 5 errors out of 105 operations = 4.76%
        assert abs(rates["invalid_operations_percent"] - 4.76) < 0.1
        assert rates["operations_validated"] == 105

    def test_quality_gates_threshold(self):
        """Test quality gates threshold checking"""
        contract = IRContract()

        # All valid operations - should meet quality gates
        for _ in range(1000):
            contract.validate_operation(
                CognitiveOpType.COLLAPSE,
                {"target": "path", "policy": "extractive_pointers"},
            )

        assert contract.meets_quality_gates()

        # Add too many errors - should fail quality gates
        for _ in range(10):  # More than 0.1% of 1000
            contract.validate_operation(CognitiveOpType.COLLAPSE, {"target": "path"})

        assert not contract.meets_quality_gates()


class TestFactoryFunctions:
    """Test factory functions for creating operations"""

    def test_factory_function_outputs(self):
        """Test that factory functions produce valid operations"""
        operations = [
            make_collapse_op("memory.path"),
            make_expand_op("ref123"),
            make_create_index_op("event-log", "timestamp"),
            make_query_op("index1", {"filter": "test"}),
            make_gc_mark_op("memory.path", "not used"),
            make_gc_sweep_op(),
            make_ask_oracle_op("What is the answer?"),
        ]

        contract = IRContract()

        for op in operations:
            op_type = op["type"]
            args = op["args"]
            assert contract.validate_operation(op_type, args)

    @given(
        st.text(min_size=1, max_size=50),
        st.sampled_from(["extractive_pointers", "abstractive_intervals"]),
    )
    def test_collapse_factory_properties(self, target_path: str, policy: str):
        """Property test for collapse operation factory"""
        op = make_collapse_op(target_path, policy)

        assert op["type"] == CognitiveOpType.COLLAPSE
        assert op["args"]["target"] == target_path
        assert op["args"]["policy"] == policy

        # Should be valid
        contract = IRContract()
        assert contract.validate_operation(op["type"], op["args"])


# Performance and stress tests


class TestPerformanceProperties:
    """Performance-related property tests"""

    @settings(max_examples=10)  # Reduced for performance tests
    @given(st.integers(min_value=100, max_value=10000))
    def test_contract_validation_scales_linearly(self, num_operations: int):
        """Property: Contract validation should scale approximately linearly"""
        contract = IRContract()

        import time

        start_time = time.time()

        for _ in range(num_operations):
            contract.validate_operation(
                CognitiveOpType.COLLAPSE,
                {"target": "path", "policy": "extractive_pointers"},
            )

        end_time = time.time()
        duration = end_time - start_time

        # Should be able to validate at least 1000 operations per second
        ops_per_second = num_operations / max(duration, 0.001)
        assert ops_per_second >= 1000, (
            f"Only {ops_per_second:.2f} ops/sec for {num_operations} operations"
        )

    def test_error_rate_precision_under_load(self):
        """Test that error rate calculation remains precise under high load"""
        contract = IRContract()

        # Large number of operations with known error rate
        num_valid = 9999
        num_invalid = 1  # Should be exactly 0.01%

        for _ in range(num_valid):
            contract.validate_operation(
                CognitiveOpType.COLLAPSE,
                {"target": "path", "policy": "extractive_pointers"},
            )

        for _ in range(num_invalid):
            contract.validate_operation(CognitiveOpType.COLLAPSE, {"target": "path"})

        rates = contract.get_error_rates()
        expected_rate = (num_invalid / (num_valid + num_invalid)) * 100

        assert abs(rates["invalid_operations_percent"] - expected_rate) < 0.001


if __name__ == "__main__":
    # Run basic smoke test
    pytest.main([__file__, "-v"])
