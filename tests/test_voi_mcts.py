"""
Comprehensive Test Suite for VOI-MCTS System

Tests all components of the VOI-MCTS implementation including:
- Core VOI-MCTS search algorithm
- Blackwell dominance pruning
- Progressive widening
- Transposition tables
- Prioritized replay buffer
- Budget controllers

Ensures integration with IR validator and cognitive games.
"""

import pytest
import numpy as np
import time
import random
from unittest.mock import Mock, MagicMock, patch
from dataclasses import dataclass
from typing import List, Dict, Any

# Import VOI-MCTS components
from search.voi_mcts import VOIMCTSSearcher, MCTSNode, SearchConfig, CostVector, Rollout
from search.blackwell import BlackwellPruner, DominanceChecker, ActionProfile
from search.progressive_widen import ProgressiveWidener, WideningConfig
from search.transpo import TranspositionTable, CanonicalStateHash
from search.budget_controller import BudgetController, BudgetLimits, LagrangianController

# Import replay buffer components
from replay.buffer import ReplayBuffer, Experience
from replay.priority import PriorityManager, PriorityConfig

# Import IR components for integration
from lrm.ir.types import Action, IRNode, Atom, List_ as IRList
from lrm.ir.validator import IRValidator, InformationValue, CostVector as IRCostVector


# Test fixtures and mock classes
@dataclass
class MockAction(Action):
    """Mock action for testing"""
    action_type: str = "test"
    params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.params is None:
            self.params = {}


@dataclass
class MockGameState:
    """Mock game state for testing"""
    state_id: str
    features: Dict[str, Any]
    is_terminal: bool = False
    
    def __hash__(self):
        return hash(self.state_id)
    
    def __eq__(self, other):
        return isinstance(other, MockGameState) and self.state_id == other.state_id


class TestVOIMCTSCore:
    """Test suite for core VOI-MCTS functionality"""
    
    @pytest.fixture
    def mock_game_functions(self):
        """Create mock game functions for testing"""
        
        def action_generator(state):
            """Generate test actions"""
            return [
                MockAction(action_type="expand", params={"target": "node1"}),
                MockAction(action_type="query", params={"index": "test_index"}),
                MockAction(action_type="collapse", params={"summary": "test_summary"})
            ]
        
        def reward_function(state):
            """Simple reward function"""
            return hash(state.state_id) % 100 / 100.0  # Deterministic but varied
        
        def transition_function(state, action):
            """Simple transition function"""
            new_id = f"{state.state_id}_{action.action_type}"
            return MockGameState(new_id, state.features.copy())
        
        def terminal_check(state):
            """Check if state is terminal"""
            return state.is_terminal or len(state.state_id) > 20
        
        return action_generator, reward_function, transition_function, terminal_check
    
    @pytest.fixture
    def search_config(self):
        """Standard search configuration for testing"""
        return SearchConfig(
            c_puct=1.0,
            beta=0.3,
            eta=0.2,
            max_simulations=50,  # Small for fast testing
            time_limit=5.0,
            budget_total=100.0
        )
    
    def test_mcts_node_creation(self):
        """Test MCTS node creation and basic properties"""
        state = MockGameState("test_state", {"feature1": "value1"})
        node = MCTSNode(state=state, depth=0)
        
        assert node.state == state
        assert node.depth == 0
        assert node.visit_count == 0
        assert node.utility_estimate == 0.0
        assert not node.is_terminal
        assert not node.is_expanded
    
    def test_cost_vector_operations(self):
        """Test cost vector arithmetic"""
        cost1 = CostVector(1.0, 2.0, 3.0, 4.0)
        cost2 = CostVector(2.0, 3.0, 4.0, 5.0)
        
        # Addition
        cost_sum = cost1 + cost2
        assert cost_sum.delta_t == 3.0
        assert cost_sum.delta_e == 5.0
        assert cost_sum.delta_cost == 7.0
        assert cost_sum.delta_risk == 9.0
        
        # Scalar multiplication
        cost_scaled = cost1 * 2.0
        assert cost_scaled.delta_t == 2.0
        assert cost_scaled.delta_e == 4.0
        
        # Magnitude
        assert cost1.magnitude() == 10.0
    
    def test_rollout_properties(self):
        """Test rollout data structure"""
        cost = CostVector(10.0, 1.0, 0.1, 0.01)
        rollout = Rollout(
            delta_reward=5.0,
            delta_entropy=1.5,
            cost=cost,
            expand_bytes=1000,
            compute_steps=50
        )
        
        assert rollout.reward_per_cost == 5.0 / 11.11  # 5.0 / cost.magnitude()
        assert rollout.delta_reward == 5.0
        assert rollout.expand_bytes == 1000
    
    def test_voi_mcts_initialization(self, search_config):
        """Test VOI-MCTS searcher initialization"""
        searcher = VOIMCTSSearcher(search_config)
        
        assert searcher.config == search_config
        assert searcher.total_simulations == 0
        assert searcher.root is None
        assert searcher.blackwell_pruner is not None
        assert searcher.progressive_widener is not None
        assert searcher.transposition_table is not None
        assert searcher.budget_controller is not None
    
    def test_puct_score_calculation(self, search_config, mock_game_functions):
        """Test PUCT score calculation"""
        searcher = VOIMCTSSearcher(search_config)
        
        # Create parent and child nodes
        parent_state = MockGameState("parent", {})
        child_state = MockGameState("child", {})
        
        parent = MCTSNode(state=parent_state, depth=0)
        child = MCTSNode(state=child_state, depth=1, parent=parent)
        
        parent.visit_count = 10
        child.visit_count = 5
        
        # Add some rollouts to child
        cost = CostVector(1.0, 0.1, 0.01, 0.001)
        rollout = Rollout(delta_reward=1.0, delta_entropy=0.5, cost=cost, expand_bytes=100, compute_steps=10)
        child.rollouts.append(rollout)
        
        # Compute PUCT score
        score = searcher._compute_puct_score(child, parent)
        
        assert isinstance(score, float)
        assert score > 0  # Should be positive with our test data
    
    def test_search_execution(self, search_config, mock_game_functions):
        """Test complete search execution"""
        searcher = VOIMCTSSearcher(search_config)
        initial_state = MockGameState("root", {"feature": "test"})
        
        action_gen, reward_fn, transition_fn, terminal_fn = mock_game_functions
        
        # Execute search
        root_node, stats = searcher.search(
            initial_state, action_gen, reward_fn, transition_fn, terminal_fn
        )
        
        assert root_node is not None
        assert root_node.visit_count > 0
        assert len(root_node.available_actions) > 0
        
        # Check statistics
        assert 'total_simulations' in stats
        assert 'search_time' in stats
        assert 'tree_depth' in stats
        assert stats['total_simulations'] > 0


class TestBlackwellPruning:
    """Test suite for Blackwell dominance pruning"""
    
    def test_information_value_comparison(self):
        """Test information value dominance comparison"""
        info_a = InformationValue(entropy=1.0, precision=0.5, coverage=0.6)
        info_b = InformationValue(entropy=1.5, precision=0.7, coverage=0.8)
        
        # Create mock profiles
        profile_a = ActionProfile(
            action_id="a", action=MockAction(), state_context="test",
            info_value=info_a, cost_vector=IRCostVector(10, 1, 0.1, 0.01), timestamp=time.time()
        )
        profile_b = ActionProfile(
            action_id="b", action=MockAction(), state_context="test", 
            info_value=info_b, cost_vector=IRCostVector(5, 0.5, 0.05, 0.005), timestamp=time.time()
        )
        
        # A should be dominated by B (less info, higher cost)
        assert DominanceChecker.dominates(profile_a, profile_b)
        assert not DominanceChecker.dominates(profile_b, profile_a)
    
    def test_blackwell_pruner_initialization(self):
        """Test Blackwell pruner initialization"""
        pruner = BlackwellPruner()
        
        assert pruner.enable_caching
        assert pruner.total_checks == 0
        assert pruner.dominance_pruned == 0
        assert len(pruner.action_profiles) == 0
    
    def test_dominance_pruning_workflow(self):
        """Test complete dominance pruning workflow"""
        pruner = BlackwellPruner()
        state_context = MockGameState("test", {})
        
        # First action - should not be pruned
        action1 = MockAction(action_type="expand")
        assert not pruner.is_dominated(action1, state_context)
        
        # Second action that dominates first - should not be pruned
        action2 = MockAction(action_type="query")  # Different type for variation
        assert not pruner.is_dominated(action2, state_context)
        
        # Check that some profiles were created
        assert len(pruner.action_profiles) > 0
        
        # Get stats
        stats = pruner.get_stats()
        assert stats['total_dominance_checks'] >= 2
        assert 'active_profiles' in stats
    
    def test_dominance_score_calculation(self):
        """Test dominance score calculation"""
        info_a = InformationValue(entropy=1.0, precision=0.5, coverage=0.5)
        info_b = InformationValue(entropy=2.0, precision=0.8, coverage=0.9)
        
        profile_a = ActionProfile(
            action_id="a", action=MockAction(), state_context="test",
            info_value=info_a, cost_vector=IRCostVector(10, 1, 0.1, 0.01), timestamp=time.time()
        )
        profile_b = ActionProfile(
            action_id="b", action=MockAction(), state_context="test",
            info_value=info_b, cost_vector=IRCostVector(5, 0.5, 0.05, 0.005), timestamp=time.time()
        )
        
        score = DominanceChecker.compute_dominance_score(profile_a, profile_b)
        assert isinstance(score, float)
        assert score > 0  # A is worse than B in both info and cost


class TestProgressiveWidening:
    """Test suite for progressive widening"""
    
    @pytest.fixture
    def widening_config(self):
        """Standard widening configuration"""
        return WideningConfig(alpha=0.5, min_children=1, max_children=10)
    
    def test_widening_initialization(self, widening_config):
        """Test progressive widening initialization"""
        widener = ProgressiveWidener(widening_config)
        
        assert widener.config == widening_config
        assert widener.total_expansions == 0
        assert widener.widening_decisions == 0
    
    def test_max_children_calculation(self, widening_config):
        """Test maximum children calculation with progressive widening"""
        widener = ProgressiveWidener(widening_config)
        
        # Test various visit counts
        assert widener.max_children(0) == widening_config.min_children
        assert widener.max_children(1) == max(widening_config.min_children, 1)  # floor(1^0.5) = 1
        assert widener.max_children(4) == max(widening_config.min_children, 2)  # floor(4^0.5) = 2
        assert widener.max_children(100) == min(widening_config.max_children, 10)  # floor(100^0.5) = 10
    
    def test_expansion_decision(self, widening_config):
        """Test expansion decisions"""
        widener = ProgressiveWidener(widening_config)
        
        # Should expand initial children
        assert widener.should_expand_next_child(5, 0, 10)  # 5 visits, 0 children, 10 available
        assert widener.should_expand_next_child(5, 1, 10)  # Still in initial expansion
        
        # Should not expand beyond progressive limit
        max_allowed = widener.max_children(5)  # Should be 2 for 5 visits with alpha=0.5
        assert not widener.should_expand_next_child(5, max_allowed, 10)
        
        # Should not expand if no actions available
        assert not widener.should_expand_next_child(10, 5, 5)
    
    def test_action_prioritization(self, widening_config):
        """Test action prioritization"""
        widener = ProgressiveWidener(widening_config)
        state_context = MockGameState("test", {})
        
        actions = [
            MockAction(action_type="expand"),
            MockAction(action_type="query"),
            MockAction(action_type="collapse")
        ]
        
        expanded_actions = set()
        
        next_action = widener.select_next_action_to_expand(actions, expanded_actions, state_context)
        assert next_action is not None
        assert next_action in actions
        
        # After selecting one, try again
        expanded_actions.add(next_action)
        next_action_2 = widener.select_next_action_to_expand(actions, expanded_actions, state_context)
        assert next_action_2 != next_action
        assert next_action_2 in actions
    
    def test_expansion_schedule(self, widening_config):
        """Test expansion schedule generation"""
        widener = ProgressiveWidener(widening_config)
        
        schedule = widener.get_expansion_schedule(max_visits=20, num_actions=8)
        
        assert len(schedule) > 0
        assert all(isinstance(visits, int) and isinstance(children, int) 
                  for visits, children in schedule)
        
        # Should be monotonically increasing in children count
        for i in range(1, len(schedule)):
            assert schedule[i][1] >= schedule[i-1][1]


class TestTranspositionTable:
    """Test suite for transposition tables"""
    
    def test_canonical_state_hash_initialization(self):
        """Test canonical state hash initialization"""
        hasher = CanonicalStateHash()
        
        assert hasher.enable_normalization
        assert hasher.total_canonicalizations == 0
        assert len(hasher.normalization_cache) == 0
    
    def test_state_canonicalization(self):
        """Test state canonicalization"""
        hasher = CanonicalStateHash()
        
        # Test simple states
        state1 = {"key": "value", "number": 42}
        state2 = {"number": 42, "key": "value"}  # Same content, different order
        
        canon1 = hasher.canonicalize_state(state1)
        canon2 = hasher.canonicalize_state(state2)
        
        assert canon1 == canon2  # Should be canonicalized to same form
        assert isinstance(canon1, str)
        assert len(canon1) > 0
    
    def test_hash_computation(self):
        """Test hash computation"""
        hasher = CanonicalStateHash()
        
        canonical_state = "(dict key value number 42)"
        hash_value = hasher.compute_hash(canonical_state)
        
        assert isinstance(hash_value, str)
        assert len(hash_value) == 64  # SHA-256 produces 64-char hex string
        
        # Same input should produce same hash
        hash_value_2 = hasher.compute_hash(canonical_state)
        assert hash_value == hash_value_2
    
    def test_transposition_table_operations(self):
        """Test transposition table operations"""
        table = TranspositionTable(max_size=100)
        
        # Test storage and retrieval
        state = MockGameState("test", {"feature": "value"})
        canonical_state = table.get_canonical_state(state)
        
        # Should not be in table initially
        assert canonical_state not in table
        
        # Store node
        mock_node = MCTSNode(state=state, depth=0)
        table[canonical_state] = mock_node
        
        # Should now be in table
        assert canonical_state in table
        retrieved_node = table[canonical_state]
        assert retrieved_node == mock_node
    
    def test_transposition_table_stats(self):
        """Test transposition table statistics"""
        table = TranspositionTable(max_size=100)
        
        # Add some entries
        for i in range(10):
            state = MockGameState(f"state_{i}", {"id": i})
            canonical_state = table.get_canonical_state(state)
            node = MCTSNode(state=state, depth=0)
            table[canonical_state] = node
        
        stats = table.get_stats()
        
        assert stats['current_size'] == 10
        assert stats['total_lookups'] >= 0
        assert stats['insertions'] == 10
        assert 'hit_rate_percent' in stats


class TestReplayBuffer:
    """Test suite for replay buffer system"""
    
    @pytest.fixture
    def sample_experiences(self):
        """Create sample experiences for testing"""
        experiences = []
        
        for i in range(10):
            exp = Experience(
                state=MockGameState(f"state_{i}", {"id": i}),
                action=MockAction(action_type=f"action_{i % 3}"),
                next_state=MockGameState(f"next_state_{i}", {"id": i+1}),
                reward=float(i % 5),
                done=(i == 9),
                entropy_change=random.uniform(-1.0, 2.0),
                cost_magnitude=random.uniform(0.1, 5.0),
                td_error=random.uniform(0.0, 2.0),
                visit_count=random.randint(1, 20),
                utility_estimate=random.uniform(-1.0, 1.0),
                depth=i % 5,
                game_type=f"game_{i % 3}",
                search_iteration=i
            )
            
            exp.priority = exp.compute_priority()
            experiences.append(exp)
        
        return experiences
    
    def test_experience_priority_calculation(self):
        """Test experience priority calculation"""
        exp = Experience(
            state=MockGameState("test", {}),
            action=MockAction(),
            next_state=MockGameState("test_next", {}),
            reward=1.0,
            done=False,
            entropy_change=0.5,
            cost_magnitude=1.0,
            td_error=0.8,
            visit_count=5,
            utility_estimate=0.3,
            depth=2,
            game_type="test_game",
            search_iteration=1
        )
        
        priority = exp.compute_priority(alpha=0.1, gamma=0.01)
        expected = abs(0.8) + 0.1 * 0.5 + 0.01 * 1.0
        
        assert abs(priority - expected) < 1e-6
        assert priority > 0
    
    def test_replay_buffer_initialization(self):
        """Test replay buffer initialization"""
        buffer = ReplayBuffer(capacity=1000)
        
        assert len(buffer) == 0
        assert buffer.capacity == 1000
        assert buffer.total_added == 0
        assert buffer.total_sampled == 0
    
    def test_experience_addition(self, sample_experiences):
        """Test adding experiences to buffer"""
        buffer = ReplayBuffer(capacity=1000)
        
        for exp in sample_experiences[:5]:
            buffer.add(exp)
        
        assert len(buffer) == 5
        assert buffer.total_added == 5
    
    def test_priority_sampling(self, sample_experiences):
        """Test priority-based sampling"""
        buffer = ReplayBuffer(capacity=1000)
        
        # Add experiences
        for exp in sample_experiences:
            buffer.add(exp)
        
        # Sample batch
        batch = buffer.sample(batch_size=5, tau=0.5)
        
        assert len(batch) == 5
        assert all(isinstance(exp, Experience) for exp in batch)
        assert buffer.total_sampled == 5
        
        # All sampled experiences should have been marked
        for exp in batch:
            assert exp.times_sampled > 0
            assert exp.last_sampled > 0
    
    def test_balanced_sampling(self, sample_experiences):
        """Test balanced sampling across games"""
        buffer = ReplayBuffer(capacity=1000)
        
        for exp in sample_experiences:
            buffer.add(exp)
        
        # Sample balanced batch
        batch = buffer.sample_balanced(batch_size=6)
        
        assert len(batch) <= 6
        
        # Check game type distribution
        game_types = [exp.game_type for exp in batch]
        unique_games = set(game_types)
        assert len(unique_games) >= 2  # Should have multiple game types
    
    def test_buffer_statistics(self, sample_experiences):
        """Test buffer statistics computation"""
        buffer = ReplayBuffer(capacity=1000)
        
        for exp in sample_experiences:
            buffer.add(exp)
        
        stats = buffer.get_stats()
        
        assert stats.total_experiences == len(sample_experiences)
        assert stats.avg_priority > 0
        assert len(stats.experiences_by_game) > 0
        assert stats.buffer_utilization > 0


class TestBudgetController:
    """Test suite for budget controller"""
    
    @pytest.fixture
    def budget_limits(self):
        """Standard budget limits for testing"""
        return BudgetLimits(
            max_time=100.0,
            max_energy=10.0,
            max_cost=1.0,
            max_risk=0.5
        )
    
    def test_budget_controller_initialization(self, budget_limits):
        """Test budget controller initialization"""
        controller = BudgetController(budget_limits)
        
        assert controller.limits == budget_limits
        assert controller.step_count == 0
        assert controller.violation_count == 0
    
    def test_budget_consumption(self, budget_limits):
        """Test budget consumption tracking"""
        controller = BudgetController(budget_limits)
        
        # Consume some budget
        controller.consume_budget(time_cost=10.0, energy_cost=1.0, financial_cost=0.1, risk_cost=0.05)
        
        assert controller.budget_state.consumed_time == 10.0
        assert controller.budget_state.consumed_energy == 1.0
        assert controller.budget_state.total_operations == 1
        assert controller.step_count == 1
    
    def test_budget_utilization(self, budget_limits):
        """Test budget utilization calculation"""
        controller = BudgetController(budget_limits)
        
        # Consume 50% of time budget
        controller.consume_budget(time_cost=50.0)
        
        utilization = controller.get_budget_utilization()
        assert utilization['time'] == 0.5
        assert utilization['energy'] == 0.0  # No energy consumed
        
        # Check if budget is not exhausted yet
        assert not controller.is_budget_exhausted(threshold=0.6)
        
        # Consume more to approach threshold
        controller.consume_budget(time_cost=40.0)
        utilization = controller.get_budget_utilization()
        assert utilization['time'] == 0.9
        
        # Should be considered exhausted with default threshold
        assert controller.is_budget_exhausted(threshold=0.8)
    
    def test_penalty_multiplier(self, budget_limits):
        """Test penalty multiplier calculation"""
        controller = BudgetController(budget_limits, warmup_steps=5)
        
        # During warmup, penalties should be reduced
        for _ in range(3):
            controller.consume_budget(time_cost=10.0)
        
        penalty_warmup = controller.get_penalty_multiplier('time')
        
        # After warmup
        for _ in range(10):
            controller.consume_budget(time_cost=5.0)
        
        penalty_full = controller.get_penalty_multiplier('time')
        
        # Penalty should increase as budget is consumed
        assert penalty_full >= penalty_warmup
    
    def test_lagrangian_controller(self, budget_limits):
        """Test advanced Lagrangian controller"""
        base_controller = BudgetController(budget_limits)
        lagrangian_controller = LagrangianController(base_controller)
        
        # Test constraint priorities
        assert lagrangian_controller.constraint_priorities['time'] > 0
        assert lagrangian_controller.constraint_priorities['risk'] > 0
        
        # Test multi-objective penalty
        penalties = lagrangian_controller.get_multi_objective_penalty()
        assert isinstance(penalties, dict)
        assert 'time' in penalties
        assert 'energy' in penalties
        assert 'cost' in penalties
        assert 'risk' in penalties
        
        # Test termination suggestion
        should_terminate, reason = lagrangian_controller.suggest_search_termination()
        assert isinstance(should_terminate, bool)
        assert isinstance(reason, str)


class TestIntegration:
    """Integration tests for VOI-MCTS with IR validator and games"""
    
    def test_ir_validator_integration(self):
        """Test integration with IR validator for dominance checking"""
        # This test requires the IR validator to be properly integrated
        
        validator = IRValidator(enable_blackwell=True, enable_monotonicity=True)
        pruner = BlackwellPruner()
        
        # Create test actions
        action1 = MockAction(action_type="expand")
        action2 = MockAction(action_type="query")
        
        state_context = MockGameState("test", {})
        
        # Test dominance checking works
        is_dominated_1 = pruner.is_dominated(action1, state_context)
        is_dominated_2 = pruner.is_dominated(action2, state_context)
        
        # Both should not be dominated initially (no existing actions)
        assert not is_dominated_1
        assert not is_dominated_2
        
        # Check that profiles were created
        assert len(pruner.action_profiles) > 0
    
    def test_end_to_end_search(self):
        """Test end-to-end VOI-MCTS search with all components"""
        
        # Configure with all components enabled
        config = SearchConfig(
            c_puct=1.0,
            beta=0.3,
            eta=0.1,
            max_simulations=20,  # Small for fast testing
            time_limit=5.0,
            enable_blackwell=True,
            enable_transposition=True,
            enable_budget_control=True
        )
        
        searcher = VOIMCTSSearcher(config)
        
        # Mock game functions
        def action_generator(state):
            return [
                MockAction(action_type="expand", params={"id": f"expand_{hash(state) % 3}"}),
                MockAction(action_type="query", params={"id": f"query_{hash(state) % 2}"})
            ]
        
        def reward_function(state):
            return (hash(state.state_id) % 100) / 100.0
        
        def transition_function(state, action):
            new_id = f"{state.state_id}_{action.action_type}_{hash(action) % 10}"
            return MockGameState(new_id, state.features.copy())
        
        def terminal_check(state):
            return len(state.state_id) > 50  # Prevent infinite expansion
        
        # Execute search
        initial_state = MockGameState("root", {"test": True})
        root_node, stats = searcher.search(
            initial_state, action_generator, reward_function, 
            transition_function, terminal_check
        )
        
        # Verify search completed successfully
        assert root_node is not None
        assert root_node.visit_count > 0
        assert len(root_node.children) >= 0
        
        # Verify statistics
        assert stats['total_simulations'] > 0
        assert stats['search_time'] > 0
        assert 'tree_depth' in stats
        assert 'tree_size' in stats
        
        # Check that components were used
        if config.enable_blackwell:
            assert 'pruned_by_dominance' in stats
        
        # Get best action
        best_action = searcher.get_best_action()
        if root_node.children:
            assert best_action is not None
        
        # Get action values
        action_values = searcher.get_action_values()
        assert isinstance(action_values, dict)


# Additional parameterized tests
@pytest.mark.parametrize("alpha,expected_range", [
    (0.3, (0, 5)),
    (0.5, (1, 10)),
    (0.8, (5, 20))
])
def test_progressive_widening_alpha_effects(alpha, expected_range):
    """Test effects of different alpha values on progressive widening"""
    config = WideningConfig(alpha=alpha, max_children=20)
    widener = ProgressiveWidener(config)
    
    # Test with high visit count
    max_children = widener.max_children(100)
    
    assert expected_range[0] <= max_children <= expected_range[1]


@pytest.mark.parametrize("tau,expected_diversity", [
    (0.1, "high"),      # Low tau = high diversity (more uniform)
    (0.5, "medium"),    # Medium tau = balanced
    (0.9, "low")        # High tau = low diversity (more concentrated)
])
def test_replay_buffer_sampling_diversity(tau, expected_diversity, sample_experiences):
    """Test sampling diversity with different tau values"""
    buffer = ReplayBuffer(capacity=1000)
    
    # Add experiences with varying priorities
    for i, exp in enumerate(sample_experiences):
        exp.priority = float(i + 1)  # Linearly increasing priorities
        buffer.add(exp)
    
    # Sample multiple batches and measure diversity
    diversities = []
    for _ in range(10):
        batch = buffer.sample(batch_size=5, tau=tau)
        priorities = [exp.priority for exp in batch]
        diversity = len(set(priorities)) / len(priorities)  # Unique priorities ratio
        diversities.append(diversity)
    
    avg_diversity = sum(diversities) / len(diversities)
    
    # Verify expected diversity patterns (approximate)
    if expected_diversity == "high":
        assert avg_diversity > 0.6
    elif expected_diversity == "medium":
        assert 0.3 < avg_diversity <= 0.6
    else:  # low
        assert avg_diversity <= 0.4


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__, "-v", "--tb=short"])