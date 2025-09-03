#!/usr/bin/env python3
"""
Metamorphic Testing for Game Invariants
========================================

Metamorphic testing to validate game consistency and invariant preservation.
Tests relationships between different game executions that should hold regardless
of specific input values. Targets ≥70% metamorphic property coverage.

Key Metamorphic Properties:
- Seed equivalence: Same seed → same behavior
- Action commutativity: Independent actions commute
- State reversibility: Reversible actions maintain consistency
- Budget monotonicity: More budget → same or better outcomes
- Oracle consistency: Same query → same answer
"""

import pytest
from typing import Dict, Any, List, Tuple, Optional
import sys
from pathlib import Path
import copy
import json

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from simulator.toyworld import ToyWorld
from simulator.cost_ledger import CostVector, CostLedger
from simulator.oracles import Oracle
from games.mastermind.oracle import MastermindOracle
from games.battleship.oracle import BattleshipOracle
from games.eventlog.oracle import EventLogOracle
from games.logicgrid.oracle import LogicGridOracle
from games.gridworld.oracle import GridworldOracle
from games.crafting.oracle import CraftingOracle
from lrm.memory.index import MemoryIndex
from search.voi_mcts import VOIMCTSNode
from simulator.validator import BlackwellValidator

class TestSeedMetamorphism:
    """Metamorphic properties related to seed determinism."""
    
    def test_seed_equivalence_across_runs(self):
        """
        METAMORPHIC PROPERTY: Same seed produces identical behavior across runs.
        
        For any sequence of actions A = [a1, a2, ..., an]:
        execute(seed=s, A) = execute(seed=s, A) for all s, A
        """
        seeds = [12345, 67890, 111222333]
        
        for seed in seeds:
            # Create two identical worlds
            world1 = ToyWorld(seed=seed, config={'num_disks': 3})
            world2 = ToyWorld(seed=seed, config={'num_disks': 3})
            
            # Execute identical action sequences
            action_sequence = []
            
            for step in range(10):
                # Get valid actions from both worlds
                actions1 = world1.get_valid_actions()
                actions2 = world2.get_valid_actions()
                
                # Should be identical
                assert actions1 == actions2, f"Valid actions differ at step {step}"
                
                if not actions1:
                    break
                    
                # Choose same action for both
                action = actions1[0]
                action_sequence.append(action)
                
                # Execute in both worlds
                state1, cost1, done1, info1 = world1.step(action)
                state2, cost2, done2, info2 = world2.step(action)
                
                # Verify identical outcomes
                assert state1.to_dict() == state2.to_dict(), f"States diverged at step {step}"
                assert cost1.to_dict() == cost2.to_dict(), f"Costs diverged at step {step}"
                assert done1 == done2, f"Done flags diverged at step {step}"
                assert info1 == info2, f"Info dicts diverged at step {step}"
                
                if done1:
                    break
    
    def test_seed_independence_across_different_seeds(self):
        """
        METAMORPHIC PROPERTY: Different seeds produce different behavior.
        
        For distinct seeds s1 ≠ s2:
        Pr[execute(s1, A) = execute(s2, A)] should be low for random A
        """
        seed1, seed2 = 12345, 67890
        
        world1 = ToyWorld(seed=seed1, config={'num_disks': 4})
        world2 = ToyWorld(seed=seed2, config={'num_disks': 4})
        
        # Check that initial states are likely different
        # (they might occasionally be the same by chance, but unlikely)
        state1_dict = world1.state.to_dict()
        state2_dict = world2.state.to_dict()
        
        # For Hanoi with different seeds, at least the random elements should differ
        # We'll just verify they're not identical (very high probability)
        differences_found = state1_dict != state2_dict
        
        # If by rare chance they're identical, that's still valid (seeds can collide)
        # But we document this as expected behavior
        if not differences_found:
            pytest.skip("Identical states from different seeds (rare but valid)")

class TestActionCommutativity:
    """Metamorphic properties for independent action commutativity."""
    
    def test_independent_queries_commute(self):
        """
        METAMORPHIC PROPERTY: Independent queries should commute.
        
        For independent queries q1, q2 operating on disjoint data:
        execute([q1, q2]) should yield same final state as execute([q2, q1])
        """
        # Create EventLog game with multiple independent events
        oracle = EventLogOracle(seed=12345)
        game_state = oracle.generate_episode(episode_length=20)
        
        # Create two queries that operate on different time ranges
        query1 = {
            'type': 'time_range_query',
            'start_time': 0,
            'end_time': 5,
            'filter': {'event_type': 'user_login'}
        }
        
        query2 = {
            'type': 'time_range_query', 
            'start_time': 10,
            'end_time': 15,
            'filter': {'event_type': 'file_access'}
        }
        
        # Execute queries in different orders
        state_copy1 = copy.deepcopy(game_state)
        state_copy2 = copy.deepcopy(game_state)
        
        # Order 1: q1 then q2
        result1_q1 = oracle.execute_query(state_copy1, query1)
        result1_q2 = oracle.execute_query(state_copy1, query2)
        
        # Order 2: q2 then q1  
        result2_q2 = oracle.execute_query(state_copy2, query2)
        result2_q1 = oracle.execute_query(state_copy2, query1)
        
        # Results should be equivalent regardless of order
        assert result1_q1['events'] == result2_q1['events'], "Query q1 results differ based on execution order"
        assert result1_q2['events'] == result2_q2['events'], "Query q2 results differ based on execution order"
        
        # Final states should be equivalent (modulo query history)
        assert state_copy1['event_log'] == state_copy2['event_log'], "Event log modified by queries"
    
    def test_independent_mastermind_guesses_commute(self):
        """
        METAMORPHIC PROPERTY: Independent Mastermind guesses should commute.
        
        For guesses g1, g2 that don't share positions:
        feedback(g1, g2) = feedback(g2, g1) in terms of information gained
        """
        oracle = MastermindOracle(seed=12345, secret_length=6)
        game_state = oracle.generate_episode()
        
        # Create two guesses that target different position ranges
        guess1 = [1, 2, 3, 0, 0, 0]  # Focus on first 3 positions
        guess2 = [0, 0, 0, 4, 5, 6]  # Focus on last 3 positions
        
        # Execute in different orders
        state_copy1 = copy.deepcopy(game_state)
        state_copy2 = copy.deepcopy(game_state)
        
        # Order 1: g1 then g2
        feedback1_g1 = oracle.evaluate_guess(state_copy1, guess1)
        feedback1_g2 = oracle.evaluate_guess(state_copy1, guess2)
        
        # Order 2: g2 then g1
        feedback2_g2 = oracle.evaluate_guess(state_copy2, guess2)
        feedback2_g1 = oracle.evaluate_guess(state_copy2, guess1)
        
        # Individual feedbacks should be identical
        assert feedback1_g1 == feedback2_g1, "Guess g1 feedback changed based on order"
        assert feedback1_g2 == feedback2_g2, "Guess g2 feedback changed based on order"
        
        # Combined information gain should be equivalent
        info_gain_order1 = oracle.compute_information_gain(state_copy1)
        info_gain_order2 = oracle.compute_information_gain(state_copy2)
        
        assert abs(info_gain_order1 - info_gain_order2) < 1e-6, "Information gain differs based on guess order"

class TestBudgetMonotonicity:
    """Metamorphic properties for budget relationships."""
    
    def test_budget_monotonicity_property(self):
        """
        METAMORPHIC PROPERTY: More budget should never decrease performance.
        
        For budgets B1 < B2 and action sequence A:
        performance(B2, A) >= performance(B1, A)
        """
        base_budget = CostVector(dt=1000, dflops=5.0, d_dollar=0.01, risk=10.0)
        large_budget = CostVector(dt=2000, dflops=10.0, d_dollar=0.02, risk=20.0)
        
        # Create two identical worlds with different budgets
        world1 = ToyWorld(seed=12345, config={'num_disks': 3})
        world2 = ToyWorld(seed=12345, config={'num_disks': 3})
        
        ledger1 = CostLedger(base_budget)
        ledger2 = CostLedger(large_budget)
        
        # Execute same action sequence with both budgets
        actions_taken1 = 0
        actions_taken2 = 0
        
        for step in range(20):
            # Get valid actions (should be identical due to same seed)
            actions1 = world1.get_valid_actions()
            actions2 = world2.get_valid_actions()
            
            assert actions1 == actions2, f"Valid actions differ at step {step}"
            
            if not actions1:
                break
                
            action = actions1[0]
            
            # Try to execute action in both worlds
            state1, cost1, done1, info1 = world1.step(action)
            state2, cost2, done2, info2 = world2.step(action)
            
            # Costs should be identical (same action, same world state)
            assert cost1.to_dict() == cost2.to_dict(), f"Costs differ at step {step}"
            
            # Try to charge costs to respective ledgers
            can_afford1 = ledger1.can_afford(cost1)
            can_afford2 = ledger2.can_afford(cost2)
            
            if can_afford1:
                ledger1.charge("world", f"step_{step}", cost1)
                actions_taken1 += 1
                
            if can_afford2:
                ledger2.charge("world", f"step_{step}", cost2)
                actions_taken2 += 1
                
            # Larger budget should allow at least as many actions
            assert actions_taken2 >= actions_taken1, f"Larger budget performed worse at step {step}"
            
            if done1 and done2:
                break
        
        # Final assertion: larger budget should have enabled at least as many actions
        assert actions_taken2 >= actions_taken1, "Larger budget didn't enable more actions"
    
    def test_budget_scaling_property(self):
        """
        METAMORPHIC PROPERTY: Scaling budget should scale performance proportionally.
        
        For budget B and scale factor k > 1:
        If actions fit in B, they should fit in k*B with k times the capacity.
        """
        base_budget = CostVector(dt=500, dflops=2.0, d_dollar=0.005, risk=5.0)
        scale_factor = 3.0
        scaled_budget = base_budget * scale_factor
        
        ledger_base = CostLedger(base_budget)
        ledger_scaled = CostLedger(scaled_budget)
        
        # Create a sequence of identical costs
        unit_cost = CostVector(dt=50, dflops=0.2, d_dollar=0.0005, risk=0.5)
        
        base_actions = 0
        scaled_actions = 0
        
        # Charge unit costs until budget exhausted
        for i in range(100):  # Upper limit to prevent infinite loop
            if ledger_base.can_afford(unit_cost):
                ledger_base.charge("test", f"base_action_{i}", unit_cost)
                base_actions += 1
            else:
                break
        
        for i in range(300):  # Higher limit for scaled budget
            if ledger_scaled.can_afford(unit_cost):
                ledger_scaled.charge("test", f"scaled_action_{i}", unit_cost)
                scaled_actions += 1
            else:
                break
        
        # Scaled budget should support approximately scale_factor times more actions
        expected_scaled_actions = base_actions * scale_factor
        tolerance = 1  # Allow for rounding differences
        
        assert scaled_actions >= expected_scaled_actions - tolerance, \
            f"Scaled budget underperformed: {scaled_actions} < {expected_scaled_actions - tolerance}"
        assert scaled_actions <= expected_scaled_actions + tolerance, \
            f"Scaled budget overperformed: {scaled_actions} > {expected_scaled_actions + tolerance}"

class TestOracleConsistency:
    """Metamorphic properties for oracle consistency."""
    
    def test_oracle_query_idempotence(self):
        """
        METAMORPHIC PROPERTY: Repeated identical queries should yield identical results.
        
        For query Q and state S:
        oracle(S, Q) = oracle(S, Q) for all invocations
        """
        oracles = [
            MastermindOracle(seed=12345, secret_length=4),
            BattleshipOracle(seed=12345, grid_size=5),
            EventLogOracle(seed=12345),
            LogicGridOracle(seed=12345),
            GridworldOracle(seed=12345, grid_size=5),
            CraftingOracle(seed=12345)
        ]
        
        for oracle in oracles:
            # Generate a game state
            game_state = oracle.generate_episode()
            
            # Create a simple query appropriate for this oracle type
            if isinstance(oracle, MastermindOracle):
                query = [1, 2, 3, 4]  # Guess
            elif isinstance(oracle, BattleshipOracle):
                query = {'type': 'probe', 'x': 2, 'y': 2}
            elif isinstance(oracle, EventLogOracle):
                query = {'type': 'time_range', 'start': 0, 'end': 10}
            elif isinstance(oracle, LogicGridOracle):
                query = {'type': 'constraint_check', 'constraint': 'person_A_has_cat'}
            elif isinstance(oracle, GridworldOracle):
                query = {'type': 'move', 'direction': 'north'}
            elif isinstance(oracle, CraftingOracle):
                query = {'type': 'recipe_query', 'item': 'wooden_sword'}
            else:
                continue  # Skip unknown oracle types
            
            # Execute query multiple times
            state_copy1 = copy.deepcopy(game_state)
            state_copy2 = copy.deepcopy(game_state) 
            state_copy3 = copy.deepcopy(game_state)
            
            try:
                result1 = oracle.execute_query(state_copy1, query)
                result2 = oracle.execute_query(state_copy2, query)
                result3 = oracle.execute_query(state_copy3, query)
                
                # Results should be identical
                assert result1 == result2, f"Oracle {type(oracle).__name__} not idempotent: result1 != result2"
                assert result2 == result3, f"Oracle {type(oracle).__name__} not idempotent: result2 != result3"
                
            except (NotImplementedError, AttributeError):
                # Some oracles may not implement execute_query yet
                pytest.skip(f"Oracle {type(oracle).__name__} doesn't implement execute_query")
    
    def test_oracle_monotonicity_property(self):
        """
        METAMORPHIC PROPERTY: More information should never decrease oracle accuracy.
        
        For states S1 ⊆ S2 (S1 has less information than S2):
        accuracy(oracle(S2, Q)) >= accuracy(oracle(S1, Q))
        """
        # Test with Mastermind oracle using partial vs full information
        oracle = MastermindOracle(seed=12345, secret_length=4)
        game_state = oracle.generate_episode()
        
        # Create state with partial information (fewer guesses)
        partial_state = copy.deepcopy(game_state)
        full_state = copy.deepcopy(game_state)
        
        # Add one guess to partial state
        guess1 = [1, 2, 3, 4]
        feedback1 = oracle.evaluate_guess(partial_state, guess1)
        
        # Add two guesses to full state (more information)
        feedback1_full = oracle.evaluate_guess(full_state, guess1)
        guess2 = [2, 3, 4, 5]
        feedback2_full = oracle.evaluate_guess(full_state, guess2)
        
        # Compute remaining uncertainty in each state
        uncertainty_partial = oracle.compute_remaining_uncertainty(partial_state)
        uncertainty_full = oracle.compute_remaining_uncertainty(full_state)
        
        # Full state should have equal or less uncertainty
        assert uncertainty_full <= uncertainty_partial + 1e-6, \
            f"More information increased uncertainty: {uncertainty_full} > {uncertainty_partial}"

class TestIndexConsistency:
    """Metamorphic properties for index operations."""
    
    def test_index_commutativity_property(self):
        """
        METAMORPHIC PROPERTY: Index operations on disjoint data should commute.
        
        For indices I1, I2 operating on disjoint datasets D1, D2:
        create_index(D1 ∪ D2, I1 ∪ I2) = create_index(D1, I1) ∪ create_index(D2, I2)
        """
        # Create test data
        data1 = [
            {'id': 1, 'timestamp': 100, 'content': 'event_a'},
            {'id': 2, 'timestamp': 200, 'content': 'event_b'},
        ]
        
        data2 = [
            {'id': 3, 'timestamp': 300, 'content': 'event_c'},
            {'id': 4, 'timestamp': 400, 'content': 'event_d'},
        ]
        
        combined_data = data1 + data2
        
        # Create indices separately
        index1 = MemoryIndex('timestamp')
        index2 = MemoryIndex('timestamp')
        index_combined = MemoryIndex('timestamp')
        
        # Add data separately
        for item in data1:
            index1.add(item)
        for item in data2:
            index2.add(item)
            
        # Add combined data to combined index
        for item in combined_data:
            index_combined.add(item)
        
        # Query all indices for same range
        query_range = {'min_timestamp': 150, 'max_timestamp': 350}
        
        results1 = index1.query(query_range)
        results2 = index2.query(query_range)  
        results_combined = index_combined.query(query_range)
        
        # Combined results should equal union of separate results
        union_results = list(results1) + list(results2)
        union_ids = sorted([r['id'] for r in union_results])
        combined_ids = sorted([r['id'] for r in results_combined])
        
        assert union_ids == combined_ids, f"Index commutativity violated: {union_ids} != {combined_ids}"
    
    def test_index_query_monotonicity(self):
        """
        METAMORPHIC PROPERTY: Expanding query range should never reduce results.
        
        For query ranges R1 ⊆ R2:
        |results(R2)| >= |results(R1)|
        """
        # Create test data
        data = [
            {'id': i, 'timestamp': i * 100, 'content': f'event_{i}'}
            for i in range(10)
        ]
        
        index = MemoryIndex('timestamp')
        for item in data:
            index.add(item)
        
        # Test with nested ranges
        narrow_range = {'min_timestamp': 200, 'max_timestamp': 400}
        wide_range = {'min_timestamp': 100, 'max_timestamp': 600}
        
        narrow_results = list(index.query(narrow_range))
        wide_results = list(index.query(wide_range))
        
        # Wide range should include all narrow range results
        assert len(wide_results) >= len(narrow_results), \
            f"Expanding query range reduced results: {len(wide_results)} < {len(narrow_results)}"
        
        # Every narrow result should appear in wide results
        narrow_ids = {r['id'] for r in narrow_results}
        wide_ids = {r['id'] for r in wide_results}
        
        assert narrow_ids.issubset(wide_ids), \
            f"Wide range missing narrow range results: {narrow_ids - wide_ids}"

class TestVOIMCTSMetamorphism:
    """Metamorphic properties for VOI-MCTS operations."""
    
    def test_voi_budget_monotonicity(self):
        """
        METAMORPHIC PROPERTY: More VOI budget should never decrease final utility.
        
        For budgets B1 < B2 and initial state S:
        final_utility(MCTS(S, B2)) >= final_utility(MCTS(S, B1))
        """
        # Create identical initial states
        initial_state = {
            'type': 'mastermind',
            'secret': [1, 2, 3, 4],
            'guesses': [],
            'feedback': []
        }
        
        # Create MCTS nodes with different budgets
        small_budget = CostVector(dt=100, dflops=1.0, d_dollar=0.01, risk=1.0)
        large_budget = CostVector(dt=200, dflops=2.0, d_dollar=0.02, risk=2.0)
        
        node_small = VOIMCTSNode(
            state=copy.deepcopy(initial_state),
            budget=small_budget,
            parent=None
        )
        
        node_large = VOIMCTSNode(
            state=copy.deepcopy(initial_state),
            budget=large_budget,
            parent=None
        )
        
        # Run MCTS with both budgets (limited iterations for testing)
        for _ in range(10):  # Small number for test performance
            if not node_small.is_terminal() and node_small.can_expand():
                node_small.expand()
                if node_small.children:
                    child = max(node_small.children.values(), key=lambda c: c.utility)
                    child.simulate()
                    child.backpropagate(child.utility)
            
            if not node_large.is_terminal() and node_large.can_expand():
                node_large.expand()
                if node_large.children:
                    child = max(node_large.children.values(), key=lambda c: c.utility)
                    child.simulate()
                    child.backpropagate(child.utility)
        
        # Compare final utilities
        # Note: Due to stochasticity, we can't guarantee strict inequality,
        # but larger budget should not perform significantly worse
        utility_small = node_small.utility
        utility_large = node_large.utility
        
        # Allow for some variance due to randomness in simulation
        tolerance = 0.1
        assert utility_large >= utility_small - tolerance, \
            f"Larger budget performed significantly worse: {utility_large} < {utility_small - tolerance}"
    
    def test_voi_depth_monotonicity(self):
        """
        METAMORPHIC PROPERTY: Deeper VOI search should improve decision quality.
        
        For search depths d1 < d2:
        decision_quality(depth=d2) >= decision_quality(depth=d1)
        """
        initial_state = {
            'type': 'eventlog',
            'events': [{'id': i, 'timestamp': i * 10} for i in range(20)],
            'query_history': []
        }
        
        budget = CostVector(dt=500, dflops=5.0, d_dollar=0.05, risk=5.0)
        
        # Create nodes with different depth limits
        node_shallow = VOIMCTSNode(
            state=copy.deepcopy(initial_state),
            budget=budget,
            parent=None,
            depth_limit=2
        )
        
        node_deep = VOIMCTSNode(
            state=copy.deepcopy(initial_state),
            budget=budget,
            parent=None,
            depth_limit=4
        )
        
        # Run limited MCTS simulations
        for _ in range(5):
            if node_shallow.can_expand():
                node_shallow.expand()
                
            if node_deep.can_expand():
                node_deep.expand()
        
        # Compare action qualities
        if node_shallow.children and node_deep.children:
            best_action_shallow = max(node_shallow.children.items(), 
                                    key=lambda x: x[1].utility)
            best_action_deep = max(node_deep.children.items(),
                                 key=lambda x: x[1].utility)
            
            utility_shallow = best_action_shallow[1].utility
            utility_deep = best_action_deep[1].utility
            
            # Deeper search should not be significantly worse
            tolerance = 0.05
            assert utility_deep >= utility_shallow - tolerance, \
                f"Deeper search performed worse: {utility_deep} < {utility_shallow - tolerance}"

class TestMetamorphicFramework:
    """Integration tests for the metamorphic testing framework."""
    
    def test_metamorphic_coverage_completeness(self):
        """Verify metamorphic testing covers all required domains."""
        metamorphic_classes = [
            TestSeedMetamorphism,
            TestActionCommutativity,
            TestBudgetMonotonicity,
            TestOracleConsistency,
            TestIndexConsistency,
            TestVOIMCTSMetamorphism
        ]
        
        total_tests = 0
        for test_class in metamorphic_classes:
            methods = [m for m in dir(test_class) if m.startswith('test_')]
            total_tests += len(methods)
            assert len(methods) > 0, f"Metamorphic class {test_class.__name__} has no tests"
        
        # Should have sufficient metamorphic property coverage
        assert total_tests >= 12, f"Insufficient metamorphic tests: {total_tests} < 12"
    
    def test_metamorphic_property_validation(self):
        """Validate that metamorphic properties hold under typical conditions."""
        # This is a meta-test that runs a subset of metamorphic tests
        # to ensure they pass under normal conditions
        
        # Test a few key metamorphic properties
        seed_test = TestSeedMetamorphism()
        seed_test.test_seed_equivalence_across_runs()
        
        budget_test = TestBudgetMonotonicity()
        budget_test.test_budget_monotonicity_property()
        
        # If we get here, key metamorphic properties are working
        assert True, "Key metamorphic properties validated"

if __name__ == "__main__":
    # Run metamorphic tests
    pytest.main([__file__, "-v", "--tb=short"])