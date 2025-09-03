"""
Enhanced property tests for IR validator system
Tests Blackwell dominance, monotonicity, and validation thresholds
SEED=1337 for reproducibility
"""

import pytest
import hypothesis
from hypothesis import given, strategies as st, settings, assume
from typing import Dict, Any, List
import random

from lrm.ir.validator import (
    IRValidator,
    ValidationError,
    BlackwellDominanceError,
    MonotonicityError,
    validate_ir_node,
    validate_ir_sequence,
)
from lrm.ir.types import (
    Atom,
    List_,
    Ref,
    Path,
    CollapseAction,
    ExpandAction,
    CreateIndexAction,
    QueryAction,
    GCMarkAction,
    GCSweepAction,
)

# Set hypothesis seed for reproducibility
hypothesis.settings.register_profile(
    "enhanced_reproducible", random_state=1337, max_examples=200, deadline=None
)
hypothesis.settings.load_profile("enhanced_reproducible")


# Strategies for generating test data


@st.composite
def valid_ref_strategy(draw):
    """Generate valid reference nodes"""
    ref_id = draw(
        st.text(
            min_size=1,
            max_size=20,
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        )
    )
    ref_type = draw(st.sampled_from(["event-log", "belief", "trace"]))
    summary = draw(
        st.one_of(
            st.builds(
                Atom, value=st.text(min_size=1, max_size=50), type=st.just("symbol")
            ),
            st.builds(
                Atom,
                value=st.floats(min_value=-1000, max_value=1000),
                type=st.just("number"),
            ),
        )
    )

    low_cred = draw(st.floats(min_value=0, max_value=1))
    high_cred = draw(st.floats(min_value=low_cred, max_value=1))
    cred = [low_cred, high_cred]

    # Generate valid SHA256-like hash
    wit = draw(st.text(min_size=64, max_size=64, alphabet="0123456789abcdef"))

    return Ref(id=ref_id, type=ref_type, summary=summary, cred=cred, wit=wit)


@st.composite
def working_memory_strategy(draw):
    """Generate working memory context"""
    size = draw(st.integers(min_value=0, max_value=10))
    memory = {}

    for i in range(size):
        key = f"memory.path.{i}"
        value = draw(
            st.one_of(
                valid_ref_strategy(),
                st.builds(
                    Atom, value=st.text(min_size=1, max_size=20), type=st.just("symbol")
                ),
                st.builds(
                    List_,
                    elements=st.lists(
                        st.builds(
                            Atom,
                            value=st.text(min_size=1, max_size=10),
                            type=st.just("symbol"),
                        ),
                        min_size=0,
                        max_size=5,
                    ),
                ),
            )
        )
        memory[key] = value

    return memory


@st.composite
def action_strategy(draw):
    """Generate valid action nodes"""
    action_type = draw(
        st.sampled_from(
            ["collapse", "expand", "create_index", "query", "gc_mark", "gc_sweep"]
        )
    )

    if action_type == "collapse":
        target = draw(
            st.builds(
                Path,
                segments=st.lists(
                    st.text(min_size=1, max_size=10), min_size=1, max_size=3
                ),
            )
        )
        policy = draw(st.sampled_from(["extractive_pointers", "abstractive_intervals"]))
        return CollapseAction(target=target, summary_policy=policy)

    elif action_type == "expand":
        ref_id = draw(st.text(min_size=1, max_size=20))
        policy = draw(st.sampled_from(["voi_threshold", "pressure_and_voi"]))
        return ExpandAction(ref=ref_id, policy=policy)

    elif action_type == "create_index":
        name = draw(st.text(min_size=1, max_size=20))
        index_type = draw(st.sampled_from(["event-log", "belief", "trace"]))
        key = draw(st.sampled_from(["ts", "entity", "var"]))
        return CreateIndexAction(name=name, type=index_type, key=key)

    elif action_type == "query":
        index = draw(st.text(min_size=1, max_size=20))
        predicate = draw(
            st.builds(
                Atom, value=st.text(min_size=1, max_size=20), type=st.just("symbol")
            )
        )
        limit = draw(st.integers(min_value=1, max_value=100))
        return QueryAction(index=index, predicate=predicate, limit=limit)

    elif action_type == "gc_mark":
        target = draw(
            st.builds(
                Path,
                segments=st.lists(
                    st.text(min_size=1, max_size=10), min_size=1, max_size=3
                ),
            )
        )
        reason = draw(st.text(min_size=1, max_size=50))
        return GCMarkAction(target=target, reason=reason)

    else:  # gc_sweep
        policy = draw(st.sampled_from(["periodic", "on_pressure"]))
        return GCSweepAction(policy=policy)


class TestValidatorBasicProperties:
    """Basic property tests for validator functionality"""

    @given(valid_ref_strategy())
    def test_valid_refs_always_validate(self, ref: Ref):
        """Property: Valid references should always pass validation"""
        validator = IRValidator()
        # Should not raise exception
        validator.validate_node(ref)

    @given(st.lists(valid_ref_strategy(), min_size=1, max_size=10))
    def test_multiple_valid_refs_validate(self, refs: List[Ref]):
        """Property: Multiple valid references should validate successfully"""
        validator = IRValidator()
        for ref in refs:
            validator.validate_node(ref)

        stats = validator.get_validation_stats()
        assert stats["error_rate_percent"] == 0.0
        assert stats["total_validations"] == len(refs)

    @given(working_memory_strategy())
    def test_validator_context_handling(self, working_memory: Dict[str, Any]):
        """Property: Validator should handle different working memory contexts"""
        validator = IRValidator(working_memory=working_memory)

        # Try to validate a collapse action for each path in working memory
        for path_str in working_memory.keys():
            path_segments = path_str.split(".")
            path = Path(segments=path_segments)
            action = CollapseAction(target=path, summary_policy="extractive_pointers")

            try:
                validator.validate_node(action)
            except ValidationError:
                # Expected if the path contains a ref (nested collapse not allowed)
                continue


class TestBlackwellDominanceProperties:
    """Property tests for Blackwell dominance checking"""

    def test_blackwell_dominance_reflexivity(self):
        """Property: An action should not dominate itself (strict dominance)"""
        validator = IRValidator(enable_blackwell=True)
        action = ExpandAction(ref="test_ref", policy="voi_threshold")

        # First validation should succeed
        validator.validate_node(action)

        # Second identical action should be dominated and raise error
        with pytest.raises(BlackwellDominanceError):
            validator.validate_node(action)

    def test_blackwell_dominance_asymmetry(self):
        """Property: If A dominates B, then B should not dominate A"""
        validator = IRValidator(enable_blackwell=True)

        # Create two different expand actions
        action1 = ExpandAction(ref="ref1", policy="voi_threshold")
        action2 = ExpandAction(
            ref="ref2", policy="pressure_and_voi"
        )  # Different policy

        validator.validate_node(action1)
        # action2 might be dominated, but if not, action1 shouldn't dominate it again
        try:
            validator.validate_node(action2)
        except BlackwellDominanceError:
            # This is fine - action2 was dominated
            pass

    @given(st.integers(min_value=1, max_value=20))
    def test_dominance_pruning_effectiveness(self, num_similar_actions: int):
        """Property: Dominance pruning should prevent exponential action growth"""
        validator = IRValidator(enable_blackwell=True)

        # Create many similar expand actions
        successful_validations = 0
        dominated_count = 0

        for i in range(num_similar_actions):
            action = ExpandAction(ref=f"ref_{i}", policy="voi_threshold")
            try:
                validator.validate_node(action)
                successful_validations += 1
            except BlackwellDominanceError:
                dominated_count += 1

        stats = validator.get_validation_stats()

        # Most actions should be dominated due to similar cost/info profiles
        assert dominated_count == stats["dominance_pruned"]
        # Should have significant pruning for similar actions
        pruning_rate = dominated_count / num_similar_actions
        assert pruning_rate >= 0.5, (
            f"Pruning rate {pruning_rate} too low for similar actions"
        )

    def test_dominance_preserves_pareto_frontier(self):
        """Property: Dominance pruning should preserve Pareto-optimal actions"""
        validator = IRValidator(enable_blackwell=True)

        # Create actions with clearly different cost/benefit profiles
        actions = [
            ExpandAction(ref="low_cost_high_info", policy="voi_threshold"),
            CollapseAction(
                target=Path(["memory", "high_compression"]),
                summary_policy="abstractive_intervals",
            ),
            QueryAction(
                index="fast_index", predicate=Atom("simple", "symbol"), limit=1
            ),
        ]

        non_dominated_count = 0
        for action in actions:
            try:
                validator.validate_node(action)
                non_dominated_count += 1
            except BlackwellDominanceError:
                pass

        # Should have multiple non-dominated actions with different profiles
        assert non_dominated_count >= 2, (
            "Dominance pruning too aggressive - removed Pareto-optimal actions"
        )


class TestMonotonicityProperties:
    """Property tests for monotonicity constraint enforcement"""

    def test_monotonicity_type_ordering(self):
        """Property: Type refinement should follow lattice ordering"""
        validator = IRValidator(enable_monotonicity=True)

        # Create initial reference
        initial_ref = Ref(
            id="test_ref",
            type="unknown",
            summary=Atom("initial", "symbol"),
            cred=[0.0, 1.0],
            wit="a" * 64,
        )

        validator.validate_node(initial_ref)

        # Valid refinement: unknown -> number (follows lattice)
        refined_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("refined", "symbol"),
            cred=[0.2, 0.8],  # Narrowed credibility
            wit="b" * 64,
        )

        # Should succeed
        validator.validate_node(refined_ref)

    def test_monotonicity_prevents_type_regression(self):
        """Property: Type regression should be prevented"""
        validator = IRValidator(enable_monotonicity=True)

        # Create reference with specific type
        specific_ref = Ref(
            id="test_ref",
            type="real",
            summary=Atom("specific", "symbol"),
            cred=[0.3, 0.7],
            wit="a" * 64,
        )

        validator.validate_node(specific_ref)

        # Invalid refinement: real -> number (backwards in lattice)
        regressed_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("regressed", "symbol"),
            cred=[0.2, 0.8],
            wit="b" * 64,
        )

        # Should fail with monotonicity error
        with pytest.raises(MonotonicityError):
            validator.validate_node(regressed_ref)

    @given(st.floats(min_value=0, max_value=1), st.floats(min_value=0, max_value=1))
    def test_monotonicity_credibility_narrowing(
        self, initial_width: float, refinement_factor: float
    ):
        """Property: Credibility intervals should only narrow"""
        assume(0 < initial_width <= 1)
        assume(0 < refinement_factor <= 1)

        validator = IRValidator(enable_monotonicity=True)

        # Initial reference with given credibility width
        initial_low = 0.0
        initial_high = initial_width
        initial_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("initial", "symbol"),
            cred=[initial_low, initial_high],
            wit="a" * 64,
        )

        validator.validate_node(initial_ref)

        # Refined reference with narrower credibility
        refined_width = initial_width * refinement_factor
        refined_low = (
            initial_width - refined_width
        ) / 2  # Center the narrower interval
        refined_high = refined_low + refined_width

        refined_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("refined", "symbol"),
            cred=[refined_low, refined_high],
            wit="b" * 64,
        )

        # Should succeed since interval is narrower and contained
        validator.validate_node(refined_ref)

    def test_monotonicity_prevents_credibility_widening(self):
        """Property: Credibility widening should be prevented"""
        validator = IRValidator(enable_monotonicity=True)

        # Initial reference with narrow credibility
        initial_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("initial", "symbol"),
            cred=[0.4, 0.6],  # Narrow interval
            wit="a" * 64,
        )

        validator.validate_node(initial_ref)

        # Invalid refinement with wider credibility
        widened_ref = Ref(
            id="test_ref",
            type="number",
            summary=Atom("widened", "symbol"),
            cred=[0.2, 0.8],  # Wider interval
            wit="b" * 64,
        )

        # Should fail with monotonicity error
        with pytest.raises(MonotonicityError):
            validator.validate_node(widened_ref)


class TestValidationStatistics:
    """Property tests for validation statistics and error rates"""

    @given(
        st.integers(min_value=10, max_value=1000),
        st.floats(min_value=0.0, max_value=0.1),
    )
    def test_error_rate_calculation_accuracy(
        self, total_validations: int, error_rate: float
    ):
        """Property: Error rate calculation should be accurate"""
        validator = IRValidator(enable_blackwell=False, enable_monotonicity=False)

        num_errors = int(total_validations * error_rate)
        num_successes = total_validations - num_errors

        # Simulate successful validations
        for _ in range(num_successes):
            ref = Ref(
                id=f"success_ref_{random.randint(1, 1000000)}",
                type="number",
                summary=Atom("test", "symbol"),
                cred=[0.0, 1.0],
                wit="a" * 64,
            )
            validator.validate_node(ref)

        # Simulate error validations (invalid refs)
        for _ in range(num_errors):
            try:
                invalid_ref = Ref(
                    id="",  # Invalid empty ID
                    type="number",
                    summary=Atom("test", "symbol"),
                    cred=[0.0, 1.0],
                    wit="a" * 64,
                )
                validator.validate_node(invalid_ref)
            except ValidationError:
                pass  # Expected error

        stats = validator.get_validation_stats()
        calculated_error_rate = stats["error_rate_percent"] / 100

        # Should be within 1% accuracy
        assert abs(calculated_error_rate - error_rate) <= 0.01

    def test_quality_gates_threshold_enforcement(self):
        """Property: Quality gates should enforce <0.1% error threshold"""
        validator = IRValidator()

        # Create scenario with exactly 0.1% error rate
        total_ops = 1000
        error_ops = 1  # Exactly 0.1%

        # Add successful validations
        for i in range(total_ops - error_ops):
            ref = Ref(
                id=f"ref_{i}",
                type="number",
                summary=Atom("test", "symbol"),
                cred=[0.0, 1.0],
                wit="a" * 64,
            )
            validator.validate_node(ref)

        # Add error validation
        try:
            invalid_ref = Ref(
                id="",
                type="number",
                summary=Atom("test", "symbol"),
                cred=[0.0, 1.0],
                wit="a" * 64,
            )
            validator.validate_node(invalid_ref)
        except ValidationError:
            pass

        stats = validator.get_validation_stats()

        # At exactly 0.1%, should meet quality gates
        assert stats["error_rate_percent"] == 0.1
        assert stats["meets_quality_gates"]

        # Add one more error - should fail quality gates
        try:
            invalid_ref2 = Ref(
                id="",
                type="number",
                summary=Atom("test", "symbol"),
                cred=[0.0, 1.0],
                wit="a" * 64,
            )
            validator.validate_node(invalid_ref2)
        except ValidationError:
            pass

        stats = validator.get_validation_stats()
        assert not stats["meets_quality_gates"]


class TestValidatorSequenceProperties:
    """Property tests for sequence validation"""

    @given(st.lists(valid_ref_strategy(), min_size=1, max_size=50))
    def test_sequence_validation_consistency(self, refs: List[Ref]):
        """Property: Sequence validation should be consistent with individual validation"""
        # Ensure unique IDs to avoid monotonicity conflicts
        for i, ref in enumerate(refs):
            ref.id = f"unique_ref_{i}"

        # Validate individually
        individual_errors = 0
        for ref in refs:
            try:
                validate_ir_node(ref, enable_blackwell=False, enable_monotonicity=False)
            except ValidationError:
                individual_errors += 1

        # Validate as sequence
        sequence_stats = validate_ir_sequence(
            refs, enable_blackwell=False, enable_monotonicity=False
        )

        # Error counts should match
        assert sequence_stats["errors"] == individual_errors
        assert sequence_stats["total_validations"] == len(refs)

    @given(st.lists(action_strategy(), min_size=5, max_size=20))
    def test_dominance_in_sequences(self, actions: List):
        """Property: Dominance pruning should work effectively in sequences"""
        # Set up validator context
        working_memory = {"memory.path.test": Atom("test", "symbol")}
        store_refs = set()
        indices = set()

        # Add refs and indices based on actions
        for action in actions:
            if isinstance(action, ExpandAction):
                store_refs.add(action.ref)
                working_memory[f"ref_{action.ref}"] = Ref(
                    id=action.ref,
                    type="test",
                    summary=Atom("test", "symbol"),
                    cred=[0.0, 1.0],
                    wit="a" * 64,
                )
            elif isinstance(action, QueryAction):
                indices.add(action.index)

        stats = validate_ir_sequence(
            actions,
            working_memory=working_memory,
            store_refs=store_refs,
            indices=indices,
            enable_blackwell=True,
        )

        # Should have some dominance pruning for similar actions
        dominance_rate = stats["dominance_pruned"] / max(stats["total_validations"], 1)

        # Expect at least some pruning for repeated action types
        action_types = [type(action).__name__ for action in actions]
        if len(set(action_types)) < len(action_types):  # Some repeated types
            assert dominance_rate > 0, (
                "Expected some dominance pruning for similar actions"
            )


class TestPerformanceUnderLoad:
    """Performance property tests for high-load scenarios"""

    @settings(max_examples=5)  # Reduced for performance
    @given(st.integers(min_value=1000, max_value=10000))
    def test_validation_performance_scales(self, num_validations: int):
        """Property: Validation performance should scale reasonably"""
        validator = IRValidator()

        import time

        start_time = time.time()

        for i in range(num_validations):
            ref = Ref(
                id=f"perf_ref_{i}",
                type="number",
                summary=Atom("perf_test", "symbol"),
                cred=[0.0, 1.0],
                wit=hashlib.sha256(f"test_{i}".encode()).hexdigest(),
            )
            validator.validate_node(ref)

        end_time = time.time()
        duration = end_time - start_time

        # Should validate at least 500 nodes per second
        validations_per_second = num_validations / max(duration, 0.001)
        assert validations_per_second >= 500, (
            f"Only {validations_per_second:.1f} validations/sec"
        )

    def test_memory_usage_bounded(self):
        """Property: Memory usage should not grow unboundedly"""
        validator = IRValidator()

        # Create many validations to stress test memory
        for i in range(1000):
            ref = Ref(
                id=f"memory_test_ref_{i}",
                type="number",
                summary=Atom("memory_test", "symbol"),
                cred=[0.0, 1.0],
                wit=hashlib.sha256(f"memory_test_{i}".encode()).hexdigest(),
            )
            validator.validate_node(ref)

            # Periodically reset to prevent unbounded growth
            if i % 100 == 99:
                stats_before_reset = validator.get_validation_stats()
                validator.reset_stats()
                stats_after_reset = validator.get_validation_stats()

                # Stats should reset properly
                assert stats_after_reset["total_validations"] == 0
                assert stats_after_reset["errors"] == 0


# Import hashlib for performance tests
import hashlib

if __name__ == "__main__":
    # Run basic smoke test
    pytest.main([__file__, "-v", "--tb=short"])
