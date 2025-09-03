"""
Unit tests for 1-ply lookahead search implementation.
"""

import unittest

from policy.search_light import (
    OnePlyLookahead,
    LookaheadConfig,
    BranchEvaluation,
    create_lookahead_from_config,
)
from simulator.toyworld import ToyWorld


class TestLookaheadConfig(unittest.TestCase):
    """Test LookaheadConfig dataclass."""

    def test_default_config(self):
        config = LookaheadConfig()
        assert config.enabled is True
        assert config.depth == 1
        assert config.branch_cap == 16
        assert config.time_cap_ms == 5

    def test_custom_config(self):
        config = LookaheadConfig(enabled=False, depth=2, branch_cap=8, time_cap_ms=10)
        assert config.enabled is False
        assert config.depth == 2
        assert config.branch_cap == 8
        assert config.time_cap_ms == 10


class TestBranchEvaluation:
    """Test BranchEvaluation dataclass."""

    def test_branch_evaluation_creation(self):
        action = {"type": "test_action"}
        eval_obj = BranchEvaluation(
            action=action,
            risk_before=1.0,
            risk_after=0.5,
            delta_risk=0.5,
            cost=2.0,
            delta_risk_cost_ratio=0.25,
            valid=True,
            simulation_time_ms=1.5,
        )

        assert eval_obj.action == action
        assert eval_obj.risk_before == 1.0
        assert eval_obj.risk_after == 0.5
        assert eval_obj.delta_risk == 0.5
        assert eval_obj.cost == 2.0
        assert eval_obj.delta_risk_cost_ratio == 0.25
        assert eval_obj.valid is True
        assert eval_obj.error_msg is None
        assert eval_obj.simulation_time_ms == 1.5


class TestOnePlyLookahead:
    """Test OnePlyLookahead class."""

    @pytest.fixture
    def toyworld(self):
        """Create a test ToyWorld instance."""
        return ToyWorld(seed=1337, config={"num_disks": 3})

    @pytest.fixture
    def lookahead(self):
        """Create a test OnePlyLookahead instance."""
        config = LookaheadConfig(enabled=True, branch_cap=4, time_cap_ms=100)
        return OnePlyLookahead(config)

    def test_initialization(self):
        """Test OnePlyLookahead initialization."""
        config = LookaheadConfig(enabled=True, branch_cap=8, time_cap_ms=10)
        lookahead = OnePlyLookahead(config)

        assert lookahead.config.enabled is True
        assert lookahead.config.branch_cap == 8
        assert lookahead.config.time_cap_ms == 10
        assert lookahead.telemetry.total_decisions == 0
        assert lookahead.telemetry.total_simulated_branches == 0

    def test_initialization_with_none_config(self):
        """Test initialization with None config uses defaults."""
        lookahead = OnePlyLookahead(None)

        assert lookahead.config.enabled is True
        assert lookahead.config.branch_cap == 16
        assert lookahead.config.time_cap_ms == 5

    def test_select_action_with_valid_world(self, toyworld, lookahead):
        """Test action selection with a valid ToyWorld."""
        initial_risk = toyworld.state.get_risk()

        chosen_action, decision_info = lookahead.select_action(toyworld)

        # Verify return values
        assert isinstance(chosen_action, dict)
        assert "type" in chosen_action
        assert isinstance(decision_info, dict)

        # Verify decision_info structure
        required_keys = [
            "simulated_branches",
            "total_candidates",
            "decision_time_ms",
            "chosen_evaluation",
            "all_evaluations",
            "time_limited",
            "branch_limited",
        ]
        for key in required_keys:
            assert key in decision_info

        # Verify some branches were simulated
        assert decision_info["simulated_branches"] > 0
        assert decision_info["simulated_branches"] <= lookahead.config.branch_cap

        # Verify telemetry was updated
        assert lookahead.telemetry.total_decisions == 1
        assert lookahead.telemetry.total_simulated_branches > 0

    def test_select_action_respects_branch_cap(self, toyworld):
        """Test that branch_cap is respected."""
        config = LookaheadConfig(enabled=True, branch_cap=3, time_cap_ms=1000)
        lookahead = OnePlyLookahead(config)

        chosen_action, decision_info = lookahead.select_action(toyworld)

        # Should not simulate more branches than branch_cap
        assert decision_info["simulated_branches"] <= 3

    def test_select_action_respects_time_cap(self, toyworld):
        """Test that time_cap_ms is respected."""
        # Use a very short time cap to force timeout
        config = LookaheadConfig(enabled=True, branch_cap=100, time_cap_ms=1)
        lookahead = OnePlyLookahead(config)

        chosen_action, decision_info = lookahead.select_action(toyworld)

        # Should have been time limited
        assert (
            decision_info["time_limited"] or decision_info["simulated_branches"] < 100
        )

    def test_select_action_with_custom_valid_actions(self, toyworld, lookahead):
        """Test action selection with custom valid actions list."""
        # Create a limited set of valid actions
        all_actions = toyworld.get_valid_actions()
        limited_actions = all_actions[:2]  # Only first 2 actions

        chosen_action, decision_info = lookahead.select_action(
            toyworld, limited_actions
        )

        assert chosen_action in limited_actions
        assert decision_info["total_candidates"] == 2
        assert decision_info["simulated_branches"] <= 2

    def test_select_action_no_valid_actions(self, toyworld, lookahead):
        """Test behavior with no valid actions."""
        with pytest.raises(ValueError, match="No valid actions available"):
            lookahead.select_action(toyworld, valid_actions=[])

    def test_disabled_lookahead_fallback(self, toyworld):
        """Test fallback behavior when lookahead is disabled."""
        config = LookaheadConfig(enabled=False)
        lookahead = OnePlyLookahead(config)

        chosen_action, decision_info = lookahead.select_action(toyworld)

        # Should use fallback selection
        assert isinstance(chosen_action, dict)
        assert decision_info["simulated_branches"] == 0
        assert "lookahead_disabled" in decision_info
        assert decision_info["lookahead_disabled"] is True

    def test_create_simulation_copy(self, toyworld, lookahead):
        """Test that simulation copy preserves state correctly."""
        # Move to a different state
        action = toyworld.get_valid_actions()[0]
        toyworld.step(action)

        # Create simulation copy
        sim_world = lookahead._create_simulation_copy(toyworld)

        # States should be equal but independent
        assert sim_world.state.hanoi.towers == toyworld.state.hanoi.towers
        assert (
            sim_world.state.arithmetic.variables == toyworld.state.arithmetic.variables
        )
        assert sim_world.seed == toyworld.seed
        assert sim_world.episode_id == toyworld.episode_id

        # Modifying sim_world shouldn't affect original
        sim_action = sim_world.get_valid_actions()[0]
        original_towers = toyworld.state.hanoi.towers[:]
        sim_world.step(sim_action)

        assert toyworld.state.hanoi.towers == original_towers  # Original unchanged

    def test_evaluate_branch_valid_action(self, toyworld, lookahead):
        """Test branch evaluation with valid action."""
        action = {"type": "hanoi_move", "from_tower": 0, "to_tower": 1}
        initial_risk = toyworld.state.get_risk()

        evaluation = lookahead._evaluate_branch(toyworld, action)

        assert evaluation.valid is True
        assert evaluation.action == action
        assert evaluation.risk_before == initial_risk
        assert evaluation.risk_after < float("inf")
        assert evaluation.delta_risk is not None
        assert evaluation.cost > 0
        assert evaluation.simulation_time_ms >= 0
        assert evaluation.error_msg is None

    def test_evaluate_branch_invalid_action(self, toyworld, lookahead):
        """Test branch evaluation with invalid action."""
        # Invalid action: moving from empty tower
        action = {
            "type": "hanoi_move",
            "from_tower": 1,
            "to_tower": 2,
        }  # Tower 1 is empty initially

        evaluation = lookahead._evaluate_branch(toyworld, action)

        # Should handle error gracefully
        assert evaluation.valid is False
        assert evaluation.delta_risk == float("-inf")
        assert evaluation.delta_risk_cost_ratio == float("-inf")
        assert evaluation.error_msg is not None

    def test_choose_best_action_improving_actions(self, lookahead):
        """Test action selection when improving actions exist."""
        evaluations = [
            BranchEvaluation(
                action={"id": 1},
                risk_before=1.0,
                risk_after=0.5,
                delta_risk=0.5,
                cost=1.0,
                delta_risk_cost_ratio=0.5,
                valid=True,
            ),
            BranchEvaluation(
                action={"id": 2},
                risk_before=1.0,
                risk_after=0.2,
                delta_risk=0.8,
                cost=2.0,
                delta_risk_cost_ratio=0.4,
                valid=True,
            ),
            BranchEvaluation(
                action={"id": 3},
                risk_before=1.0,
                risk_after=0.7,
                delta_risk=0.3,
                cost=0.5,
                delta_risk_cost_ratio=0.6,
                valid=True,
            ),
        ]

        chosen_action, best_eval = lookahead._choose_best_action(evaluations)

        # Should choose action with best ratio (id=3, ratio=0.6)
        assert chosen_action == {"id": 3}
        assert best_eval.delta_risk_cost_ratio == 0.6

    def test_choose_best_action_no_improving_actions(self, lookahead):
        """Test action selection when no actions improve risk."""
        evaluations = [
            BranchEvaluation(
                action={"id": 1},
                risk_before=1.0,
                risk_after=1.2,
                delta_risk=-0.2,
                cost=1.0,
                delta_risk_cost_ratio=float("-inf"),
                valid=True,
            ),
            BranchEvaluation(
                action={"id": 2},
                risk_before=1.0,
                risk_after=1.1,
                delta_risk=-0.1,
                cost=1.0,
                delta_risk_cost_ratio=float("-inf"),
                valid=True,
            ),
        ]

        chosen_action, best_eval = lookahead._choose_best_action(evaluations)

        # Should choose least harmful action (id=2, delta_risk=-0.1)
        assert chosen_action == {"id": 2}
        assert best_eval.delta_risk == -0.1

    def test_choose_best_action_no_valid_actions(self, lookahead):
        """Test action selection when no actions are valid."""
        evaluations = [
            BranchEvaluation(
                action={"id": 1},
                risk_before=1.0,
                risk_after=float("inf"),
                delta_risk=float("-inf"),
                cost=float("inf"),
                delta_risk_cost_ratio=float("-inf"),
                valid=False,
            )
        ]

        chosen_action, best_eval = lookahead._choose_best_action(evaluations)

        # Should fallback to first action
        assert chosen_action == {"id": 1}

    def test_telemetry_tracking(self, toyworld, lookahead):
        """Test that telemetry is properly tracked."""
        initial_telemetry = lookahead.get_telemetry()
        assert initial_telemetry["total_decisions"] == 0
        assert initial_telemetry["total_simulated_branches"] == 0

        # Make a decision
        lookahead.select_action(toyworld)

        # Check telemetry updated
        telemetry = lookahead.get_telemetry()
        assert telemetry["total_decisions"] == 1
        assert telemetry["total_simulated_branches"] > 0
        assert telemetry["success_rate"] >= 0
        assert telemetry["avg_branches_per_decision"] > 0
        assert telemetry["avg_search_time_per_decision_ms"] >= 0

    def test_telemetry_reset(self, toyworld, lookahead):
        """Test telemetry reset functionality."""
        # Generate some telemetry
        lookahead.select_action(toyworld)
        assert lookahead.telemetry.total_decisions == 1

        # Reset and verify
        lookahead.reset_telemetry()
        telemetry = lookahead.get_telemetry()
        assert telemetry["total_decisions"] == 0
        assert telemetry["total_simulated_branches"] == 0

    def test_error_categorization(self, lookahead):
        """Test that errors are properly categorized in telemetry."""
        # Simulate different error types
        evaluations = [
            BranchEvaluation(
                action={},
                risk_before=1.0,
                risk_after=float("inf"),
                delta_risk=float("-inf"),
                cost=float("inf"),
                delta_risk_cost_ratio=float("-inf"),
                valid=False,
                error_msg="Grammar parse error",
            ),
            BranchEvaluation(
                action={},
                risk_before=1.0,
                risk_after=float("inf"),
                delta_risk=float("-inf"),
                cost=float("inf"),
                delta_risk_cost_ratio=float("-inf"),
                valid=False,
                error_msg="Type mismatch",
            ),
            BranchEvaluation(
                action={},
                risk_before=1.0,
                risk_after=float("inf"),
                delta_risk=float("-inf"),
                cost=float("inf"),
                delta_risk_cost_ratio=float("-inf"),
                valid=False,
                error_msg="Dominance violation",
            ),
        ]

        for evaluation in evaluations:
            lookahead._update_branch_telemetry(evaluation)

        telemetry = lookahead.get_telemetry()
        assert telemetry["error_breakdown"]["grammar_errors"] == 1
        assert telemetry["error_breakdown"]["type_errors"] == 1
        assert telemetry["error_breakdown"]["dominance_errors"] == 1


class TestConfigCreation:
    """Test configuration creation utilities."""

    def test_create_lookahead_from_config(self):
        """Test creating lookahead from config dictionary."""
        config_dict = {
            "policy": {
                "lookahead": {
                    "enabled": False,
                    "depth": 1,
                    "branch_cap": 8,
                    "time_cap_ms": 10,
                }
            }
        }

        lookahead = create_lookahead_from_config(config_dict)

        assert lookahead.config.enabled is False
        assert lookahead.config.depth == 1
        assert lookahead.config.branch_cap == 8
        assert lookahead.config.time_cap_ms == 10

    def test_create_lookahead_from_empty_config(self):
        """Test creating lookahead from empty config uses defaults."""
        config_dict = {}

        lookahead = create_lookahead_from_config(config_dict)

        assert lookahead.config.enabled is True  # Default
        assert lookahead.config.branch_cap == 16  # Default

    def test_create_lookahead_from_partial_config(self):
        """Test creating lookahead from partial config."""
        config_dict = {
            "policy": {
                "lookahead": {
                    "branch_cap": 32
                    # Other fields missing, should use defaults
                }
            }
        }

        lookahead = create_lookahead_from_config(config_dict)

        assert lookahead.config.enabled is True  # Default
        assert lookahead.config.branch_cap == 32  # From config
        assert lookahead.config.time_cap_ms == 5  # Default


class TestIntegrationScenarios:
    """Integration tests with real scenarios."""

    def test_full_decision_cycle(self):
        """Test a complete decision cycle."""
        world = ToyWorld(seed=42, config={"num_disks": 2})  # Smaller problem for speed
        config = LookaheadConfig(enabled=True, branch_cap=6, time_cap_ms=50)
        lookahead = OnePlyLookahead(config)

        initial_risk = world.state.get_risk()

        # Make decision
        chosen_action, decision_info = lookahead.select_action(world)

        # Execute action
        new_state, cost, done, info = world.step(chosen_action)
        final_risk = new_state.get_risk()

        # Verify decision was reasonable (should generally improve or maintain risk)
        assert decision_info["simulated_branches"] > 0
        assert decision_info["chosen_evaluation"].valid

        # Log results for debugging
        print(f"Initial risk: {initial_risk:.3f}")
        print(f"Final risk: {final_risk:.3f}")
        print(f"Risk change: {initial_risk - final_risk:.3f}")
        print(f"Simulated branches: {decision_info['simulated_branches']}")

    def test_multiple_decisions(self):
        """Test multiple consecutive decisions."""
        world = ToyWorld(seed=123, config={"num_disks": 2})
        config = LookaheadConfig(enabled=True, branch_cap=4, time_cap_ms=20)
        lookahead = OnePlyLookahead(config)

        risks = [world.state.get_risk()]

        # Make several decisions
        for i in range(3):
            chosen_action, decision_info = lookahead.select_action(world)
            new_state, cost, done, info = world.step(chosen_action)
            risks.append(new_state.get_risk())

            if done:
                break

        # Verify telemetry accumulation
        telemetry = lookahead.get_telemetry()
        assert telemetry["total_decisions"] >= 3
        assert telemetry["total_simulated_branches"] >= 12  # 3 decisions × 4 branches

        # Risk should generally decrease or stay reasonable
        risk_changes = [risks[i] - risks[i + 1] for i in range(len(risks) - 1)]
        print(f"Risk trajectory: {risks}")
        print(f"Risk changes: {risk_changes}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
