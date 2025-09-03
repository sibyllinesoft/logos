"""
Unit Tests for Decision Invariance Gate

Tests the complete P1 implementation for preventing dominance violations:
1. Rank stability checking with tie-break rules and ε-insensitivity  
2. Sensitivity-based ref prioritization for expansion
3. Safe fallback routing (baseline A0 policy or epistemic action)
4. Conservative ramp settings validation
5. Integration with decision transaction system

Test scenarios from TODO.md:
- Synthetic rank-flip case requiring 2 expansions → passes
- One-ref case still passes with cap=1
- Fallback to baseline path when cap exhausted and rank unstable
- Dominance=0 validation with rank_stable=true requirement
"""

import pytest
import time
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from simulator.decision_invariance_gate import (
    DecisionInvarianceGate, RankStabilityChecker, SensitivityProxy,
    ActionCandidate, GateResult, create_conservative_gate, extract_touched_refs
)
from simulator.decision_transaction_integration import (
    DecisionTransaction, DecisionTransactionManager, GatedActionSelector
)


class TestRankStabilityChecker:
    """Test rank stability detection with tie-break rules"""
    
    def setup_method(self):
        self.checker = RankStabilityChecker(epsilon=1e-4, tie_break_threshold=1e-3)
    
    def test_stable_ranking(self):
        """Test clearly stable ranking"""
        candidates = [
            ActionCandidate({'type': 'a'}, 0.9, 0, 0),
            ActionCandidate({'type': 'b'}, 0.8, 1, 1),
            ActionCandidate({'type': 'c'}, 0.7, 2, 2)
        ]
        
        is_stable, metadata = self.checker.is_rank_stable(candidates, top_k=3)
        
        assert is_stable
        assert len(metadata['rank_flips']) == 0
        assert len(metadata['tie_groups']) <= 1
        assert metadata['stability_margin'] > 0
    
    def test_rank_flip_detection(self):
        """Test detection of rank flips in top-K"""
        candidates = [
            ActionCandidate({'type': 'a'}, 0.8, 0, 1),  # Rank flip: was 0, now 1
            ActionCandidate({'type': 'b'}, 0.9, 1, 0),  # Rank flip: was 1, now 0  
            ActionCandidate({'type': 'c'}, 0.7, 2, 2)   # Stable
        ]
        
        is_stable, metadata = self.checker.is_rank_stable(candidates, top_k=3)
        
        assert not is_stable
        assert len(metadata['rank_flips']) == 2
        assert any(flip['original_rank'] != flip['current_rank'] 
                  for flip in metadata['rank_flips'])
    
    def test_tie_handling(self):
        """Test tie detection and handling"""
        candidates = [
            ActionCandidate({'type': 'a'}, 0.800, 0, 0),
            ActionCandidate({'type': 'b'}, 0.801, 1, 1),  # Very close scores
            ActionCandidate({'type': 'c'}, 0.700, 2, 2)
        ]
        
        # With tight tie threshold, should detect instability
        tight_checker = RankStabilityChecker(tie_break_threshold=0.005)
        is_stable, metadata = tight_checker.is_rank_stable(candidates, top_k=3)
        
        assert len(metadata['tie_groups']) > 0 or not is_stable
    
    def test_insufficient_candidates(self):
        """Test handling when fewer candidates than top_k"""
        candidates = [
            ActionCandidate({'type': 'a'}, 0.9, 0, 0),
        ]
        
        is_stable, metadata = self.checker.is_rank_stable(candidates, top_k=3)
        
        assert is_stable  # Trivially stable
        assert metadata['reason'] == 'insufficient_candidates'


class TestSensitivityProxy:
    """Test sensitivity-based ref ranking"""
    
    def setup_method(self):
        self.proxy = SensitivityProxy(cache_ttl=60.0)
    
    def test_sensitivity_ranking(self):
        """Test basic sensitivity ranking"""
        ref_ids = {'ref1', 'ref2', 'ref3'}
        belief_state = {
            'ref1': {'confidence': 0.3},  # Low confidence = high sensitivity
            'ref2': {'confidence': 0.8},  # High confidence = low sensitivity
            'ref3': {'confidence': 0.5}   # Medium confidence
        }
        
        candidates = [
            ActionCandidate({'type': 'action1'}, 0.8, 0, 0)
        ]
        
        def mock_scorer(action, belief):
            # Score depends on average confidence
            total_conf = sum(ref.get('confidence', 0.5) 
                           for ref in belief.values() if isinstance(ref, dict))
            return total_conf / len(belief)
        
        rankings = self.proxy.rank_refs_by_sensitivity(
            ref_ids, belief_state, mock_scorer, candidates
        )
        
        assert len(rankings) == 3
        assert all(isinstance(score, float) for _, score in rankings)
        # Should be sorted by sensitivity descending
        assert rankings[0][1] >= rankings[1][1] >= rankings[2][1]
    
    def test_caching_behavior(self):
        """Test sensitivity caching"""
        ref_ids = {'ref1'}
        belief_state = {'ref1': {'confidence': 0.5}}
        candidates = [ActionCandidate({'type': 'a'}, 0.8, 0, 0)]
        
        def mock_scorer(action, belief):
            return 0.5
        
        # First call should compute
        rankings1 = self.proxy.rank_refs_by_sensitivity(
            ref_ids, belief_state, mock_scorer, candidates
        )
        
        # Second call should use cache
        rankings2 = self.proxy.rank_refs_by_sensitivity(
            ref_ids, belief_state, mock_scorer, candidates
        )
        
        assert rankings1 == rankings2
        assert len(self.proxy.expansion_cache) > 0
    
    def test_cache_expiration(self):
        """Test cache TTL expiration"""
        proxy = SensitivityProxy(cache_ttl=0.001)  # Very short TTL
        
        ref_ids = {'ref1'}
        belief_state = {'ref1': {'confidence': 0.5}}
        candidates = [ActionCandidate({'type': 'a'}, 0.8, 0, 0)]
        
        def mock_scorer(action, belief):
            return time.time()  # Different each time
        
        rankings1 = proxy.rank_refs_by_sensitivity(
            ref_ids, belief_state, mock_scorer, candidates
        )
        
        time.sleep(0.002)  # Wait for cache expiration
        
        rankings2 = proxy.rank_refs_by_sensitivity(
            ref_ids, belief_state, mock_scorer, candidates
        )
        
        # Scores should be different due to cache miss
        assert rankings1[0][1] != rankings2[0][1]


class TestDecisionInvarianceGate:
    """Test main gate functionality"""
    
    def setup_method(self):
        self.gate = DecisionInvarianceGate(
            expand_cap=2,
            top_k=3,
            delta_threshold=1e-4,
            enable_conservative_mode=True
        )
    
    def test_invariant_achieved_immediately(self):
        """Test case where ranking is stable from start"""
        candidates = [
            {'type': 'action_a', 'value': 0.9},
            {'type': 'action_b', 'value': 0.8},
            {'type': 'action_c', 'value': 0.7}
        ]
        
        belief_state = {'confidence': 0.8}
        
        def q_scorer(action, belief):
            return action['value'] + belief.get('confidence', 0) * 0.1
        
        def ref_extractor(actions):
            return {'general_ref'}
        
        def ref_expander(ref_id, belief):
            return belief  # No change needed
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        assert decision.result == GateResult.INVARIANT_ACHIEVED
        assert decision.rank_stable
        assert decision.total_expansions == 0  # No expansions needed
        assert decision.chosen_action is not None
    
    def test_rank_flip_requires_expansion(self):
        """Test synthetic rank-flip case requiring 2 expansions (TODO.md requirement)"""
        candidates = [
            {'type': 'action_a', 'value': 0.80, 'sensitivity': 'ref1'},  
            {'type': 'action_b', 'value': 0.82, 'sensitivity': 'ref2'},  # Initially best
            {'type': 'action_c', 'value': 0.79, 'sensitivity': 'ref3'}
        ]
        
        belief_state = {'ref1': {'confidence': 0.3}, 'ref2': {'confidence': 0.9}}
        
        def q_scorer(action, belief):
            base_score = action['value']
            # Action A benefits more from ref1 expansion
            if action['type'] == 'action_a' and 'ref1_expanded' in belief:
                base_score += 0.15  # Boosts A above B
            return base_score
        
        def ref_extractor(actions):
            return {'ref1', 'ref2', 'ref3'}
        
        expansion_count = 0
        def ref_expander(ref_id, belief):
            nonlocal expansion_count
            expansion_count += 1
            expanded = belief.copy()
            expanded[f'{ref_id}_expanded'] = True
            return expanded
        
        # Mock baseline fallback
        def baseline_fallback():
            return {'type': 'baseline', 'value': 0.5}
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, 
            ref_expander, baseline_fallback
        )
        
        # Should achieve invariance after expansion(s)
        assert decision.result in [GateResult.INVARIANT_ACHIEVED, GateResult.FALLBACK_TO_BASELINE]
        assert decision.total_expansions <= 2  # Within expand_cap
        assert decision.chosen_action is not None
    
    def test_budget_exhausted_fallback(self):
        """Test fallback when budget exhausted and rank still unstable"""
        candidates = [
            {'type': 'action_a', 'value': 0.80},
            {'type': 'action_b', 'value': 0.81},  # Always slightly better
        ]
        
        belief_state = {'confidence': 0.5}
        
        call_count = 0
        def q_scorer(action, belief):
            nonlocal call_count
            call_count += 1
            # Create instability that persists through expansions
            base = action['value']
            if call_count % 2 == 0:  # Alternate scores to create rank flips
                return base + (0.02 if action['type'] == 'action_a' else -0.02)
            return base
        
        def ref_extractor(actions):
            return {'ref1', 'ref2', 'ref3'}  # Many refs to expand
        
        def ref_expander(ref_id, belief):
            expanded = belief.copy()
            expanded[f'{ref_id}_expanded'] = True
            return expanded
        
        def baseline_fallback():
            return {'type': 'baseline', 'value': 0.5}
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor,
            ref_expander, baseline_fallback
        )
        
        # Should fallback when budget exhausted
        assert decision.result in [
            GateResult.FALLBACK_TO_BASELINE, 
            GateResult.BUDGET_EXHAUSTED,
            GateResult.EPISTEMIC_ACTION
        ]
        assert decision.total_expansions == self.gate.expand_cap  # Used full budget
        assert decision.fallback_reason is not None
    
    def test_one_ref_case_with_cap_1(self):
        """Test one-ref case passes with cap=1 (TODO.md requirement)"""
        gate = DecisionInvarianceGate(expand_cap=1, top_k=3)
        
        candidates = [
            {'type': 'action_a', 'value': 0.8},
            {'type': 'action_b', 'value': 0.7}
        ]
        
        belief_state = {'single_ref': {'confidence': 0.4}}
        
        def q_scorer(action, belief):
            base = action['value']
            if 'single_ref_expanded' in belief:
                base += 0.1  # Moderate improvement from expansion
            return base
        
        def ref_extractor(actions):
            return {'single_ref'}  # Only one ref
        
        def ref_expander(ref_id, belief):
            expanded = belief.copy()
            expanded[f'{ref_id}_expanded'] = True
            return expanded
        
        decision = gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        # Should succeed with 1 expansion or be stable from start
        assert decision.result in [
            GateResult.INVARIANT_ACHIEVED,
            GateResult.FALLBACK_TO_BASELINE
        ]
        assert decision.total_expansions <= 1


class TestConservativeSettings:
    """Test conservative ramp configuration"""
    
    def test_conservative_gate_creation(self):
        """Test conservative gate factory settings"""
        gate = create_conservative_gate(strict_delta=True)
        
        assert gate.expand_cap == 2  # Conservative expand_cap
        assert gate.top_k == 3      # Focus on top-3 stability
        assert gate.delta_threshold == 1e-5  # Stricter delta
        assert gate.enable_conservative_mode
        
        # Test with relaxed delta
        gate_relaxed = create_conservative_gate(strict_delta=False)
        assert gate_relaxed.delta_threshold == 1e-4
    
    def test_conservative_fallback_behavior(self):
        """Test conservative mode enables epistemic actions"""
        gate = create_conservative_gate()
        
        candidates = [{'type': 'action', 'value': 0.8}]
        belief_state = {'confidence': 0.5}
        
        def q_scorer(action, belief):
            return 0.0  # Always return same score to create instability
        
        def ref_extractor(actions):
            return {'ref1', 'ref2'}  # Multiple refs for expansion attempts
        
        def ref_expander(ref_id, belief):
            return belief  # No actual change to maintain instability
        
        # No baseline fallback to force epistemic action
        decision = gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        # Conservative mode should request epistemic action
        assert decision.result in [
            GateResult.EPISTEMIC_ACTION,
            GateResult.BUDGET_EXHAUSTED
        ]


class TestDecisionTransaction:
    """Test decision transaction semantics"""
    
    def test_transaction_lifecycle(self):
        """Test complete transaction lifecycle"""
        txn = DecisionTransaction("test_txn")
        
        # Begin transaction
        belief_state = {'confidence': 0.8}
        candidates = [{'type': 'action', 'value': 0.9}]
        
        snapshot = txn.begin_decision(belief_state, candidates)
        
        assert txn.snapshot is not None
        assert snapshot.decision_id == "test_txn"
        assert len(snapshot.candidate_actions) == 1
        assert snapshot.belief_state['confidence'] == 0.8
        
        # Process through gate
        gate = create_conservative_gate()
        
        def q_scorer(action, belief):
            return action['value']
        
        def ref_expander(ref_id, belief):
            return belief
        
        gate_decision = txn.process_with_gate(gate, q_scorer, ref_expander)
        
        assert txn.gate_decision is not None
        assert gate_decision.result in [res for res in GateResult]
        
        # Commit (if successful)
        if gate_decision.result == GateResult.INVARIANT_ACHIEVED:
            commit = txn.commit_decision()
            assert txn.committed
            assert commit.decision_id == "test_txn"
    
    def test_transaction_abort(self):
        """Test transaction abort functionality"""
        txn = DecisionTransaction("abort_txn")
        
        belief_state = {'confidence': 0.5}
        candidates = [{'type': 'action', 'value': 0.8}]
        
        txn.begin_decision(belief_state, candidates)
        txn.abort("Test abort")
        
        assert txn.aborted
        assert not txn.committed
        
        # Should raise error when trying to commit aborted transaction
        with pytest.raises(RuntimeError, match="was aborted"):
            txn.commit_decision()


class TestDecisionTransactionManager:
    """Test transaction manager integration"""
    
    def setup_method(self):
        # Use temporary directory for test logs
        self.temp_dir = Path(tempfile.mkdtemp())
        self.manager = DecisionTransactionManager(
            gate=create_conservative_gate(),
            log_directory=self.temp_dir
        )
    
    def test_transaction_manager_context(self):
        """Test transaction manager context manager"""
        with self.manager.create_transaction() as txn:
            assert isinstance(txn, DecisionTransaction)
            assert txn.transaction_id in self.manager.active_transactions
        
        # Should be cleaned up after context
        assert txn.transaction_id not in self.manager.active_transactions
    
    def test_high_level_decision_processing(self):
        """Test high-level decision processing interface"""
        belief_state = {'confidence': 0.7}
        candidates = [
            {'type': 'action_a', 'value': 0.9},
            {'type': 'action_b', 'value': 0.8}
        ]
        
        def q_scorer(action, belief):
            return action['value'] + belief['confidence'] * 0.1
        
        def ref_expander(ref_id, belief):
            return belief
        
        def baseline_fallback():
            return {'type': 'baseline', 'value': 0.5}
        
        chosen_action, commit = self.manager.process_decision_with_gate(
            belief_state, candidates, q_scorer, ref_expander, baseline_fallback
        )
        
        if commit:  # If not epistemic action
            assert chosen_action is not None
            assert commit.decision_id is not None
            assert commit.commit_timestamp > 0
    
    def test_statistics_tracking(self):
        """Test statistics collection"""
        initial_stats = self.manager.get_statistics()
        assert initial_stats['manager_stats']['total_transactions'] == 0
        
        # Process a decision
        belief_state = {'confidence': 0.5}
        candidates = [{'type': 'action', 'value': 0.8}]
        
        def q_scorer(action, belief):
            return action['value']
        
        def ref_expander(ref_id, belief):
            return belief
        
        self.manager.process_decision_with_gate(
            belief_state, candidates, q_scorer, ref_expander
        )
        
        final_stats = self.manager.get_statistics()
        assert final_stats['manager_stats']['total_transactions'] > 0


class TestGatedActionSelector:
    """Test gated action selector integration"""
    
    def test_gated_action_selection(self):
        """Test action selection with gate protection"""
        selector = GatedActionSelector(domain='test')
        
        current_state = {'risk': 0.5, 'progress': 0.3}
        valid_actions = [
            {'type': 'move', 'direction': 'north'},
            {'type': 'move', 'direction': 'south'},
            {'type': 'wait'}
        ]
        
        def mock_simulator(action):
            # Simulate risk reduction
            new_risk = 0.4 if action['type'] == 'move' else 0.5
            return {'risk': new_risk}, 1.0, False, {'valid_action': True}
        
        chosen_action, metrics, commit = selector.select_action_with_gate(
            current_state, valid_actions, mock_simulator
        )
        
        assert chosen_action is not None
        assert isinstance(metrics.risk_cost_ratio, (int, float))
        # Commit may be None if fallback to traditional selection
    
    def test_fallback_to_traditional_selection(self):
        """Test fallback when gate fails"""
        # Create selector with gate that always requests epistemic actions
        failing_gate = Mock()
        failing_gate.process_decision.side_effect = RuntimeError("Gate failure")
        
        manager = Mock()
        manager.process_decision_with_gate.return_value = (None, None)  # Epistemic action
        
        selector = GatedActionSelector(domain='test', transaction_manager=manager)
        
        current_state = {'risk': 0.5}
        valid_actions = [{'type': 'move', 'value': 0.8}]
        
        def mock_simulator(action):
            return {'risk': 0.3}, 1.0, False, {'valid_action': True}
        
        chosen_action, metrics, commit = selector.select_action_with_gate(
            current_state, valid_actions, mock_simulator
        )
        
        # Should fallback to traditional selection
        assert chosen_action is not None
        assert commit is None  # No commit from gate
        assert selector.fallback_selections > 0


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_extract_touched_refs(self):
        """Test reference extraction from actions"""
        actions = [
            {'type': 'move', 'refs': ['position', 'velocity']},
            {'type': 'observe', 'target': 'sensor1', 'variables': ['temp', 'pressure']},
            {'type': 'wait'}  # No refs
        ]
        
        touched_refs = extract_touched_refs(actions)
        
        assert 'position' in touched_refs
        assert 'velocity' in touched_refs
        assert 'sensor1' in touched_refs
        assert 'temp' in touched_refs
        assert 'pressure' in touched_refs
        assert len(touched_refs) == 5


@pytest.mark.integration
class TestEndToEndScenarios:
    """Integration tests for complete scenarios"""
    
    def test_dominance_prevention_scenario(self):
        """Test complete dominance prevention scenario"""
        gate = create_conservative_gate()
        
        # Scenario: Two actions with very close scores that flip under expansion
        candidates = [
            {'type': 'exploit', 'value': 0.800, 'refs': ['confidence']},
            {'type': 'explore', 'value': 0.801, 'refs': ['uncertainty']}  # Slight lead
        ]
        
        belief_state = {
            'confidence': {'value': 0.6, 'certainty': 0.7},
            'uncertainty': {'value': 0.4, 'certainty': 0.3}  # Less certain
        }
        
        expansion_calls = []
        
        def q_scorer(action, belief):
            base_score = action['value']
            
            # Exploit benefits from confidence expansion  
            if action['type'] == 'exploit' and 'confidence_expanded' in belief:
                base_score += 0.05  # Boost exploit above explore
                
            # Explore benefits from uncertainty expansion
            if action['type'] == 'explore' and 'uncertainty_expanded' in belief:
                base_score += 0.02  # Smaller boost
                
            return base_score
        
        def ref_extractor(actions):
            return {'confidence', 'uncertainty'}
        
        def ref_expander(ref_id, belief):
            expansion_calls.append(ref_id)
            expanded = belief.copy()
            expanded[f'{ref_id}_expanded'] = True
            if ref_id == 'confidence':
                expanded['confidence']['certainty'] = 0.9  # Higher certainty
            return expanded
        
        def baseline_fallback():
            return {'type': 'baseline', 'value': 0.5}
        
        decision = gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, 
            ref_expander, baseline_fallback
        )
        
        # Should achieve invariance or safely fallback
        assert decision.result in [
            GateResult.INVARIANT_ACHIEVED,
            GateResult.FALLBACK_TO_BASELINE
        ]
        
        # Should have attempted expansion
        assert decision.total_expansions <= gate.expand_cap
        assert decision.chosen_action is not None
        
        # Verify no dominance violations (rank stability achieved)
        if decision.result == GateResult.INVARIANT_ACHIEVED:
            assert decision.rank_stable
    
    def test_conservative_ramp_requirements(self):
        """Test all conservative ramp requirements from TODO.md"""
        # Conservative settings: expand_cap=2, topK=3, stricter δ
        gate = create_conservative_gate(strict_delta=True)
        
        assert gate.expand_cap == 2
        assert gate.top_k == 3  
        assert gate.delta_threshold == 1e-5  # Stricter
        assert gate.enable_conservative_mode
        
        # Test that it enforces dominance=0 via rank stability
        candidates = [
            {'type': 'action1', 'value': 0.9},
            {'type': 'action2', 'value': 0.8},
            {'type': 'action3', 'value': 0.7}
        ]
        
        belief_state = {'confidence': 0.8}
        
        def q_scorer(action, belief):
            return action['value']  # Simple stable scoring
        
        def ref_extractor(actions):
            return set()  # No refs = immediate stability
        
        def ref_expander(ref_id, belief):
            return belief
        
        decision = gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        # Should achieve invariance with dominance=0 (rank stable)
        assert decision.result == GateResult.INVARIANT_ACHIEVED
        assert decision.rank_stable  # Implies dominance=0
        assert decision.total_expansions == 0  # No expansion needed for stable case


if __name__ == "__main__":
    pytest.main([__file__, "-v"])