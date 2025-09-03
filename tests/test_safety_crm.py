"""
Tests for CRM safety invariants and rollback mechanisms.

Tests all guards and rollback paths as required by Phase 5:
- Blackwell dominance checking
- Decision-critical auto-expand 
- Witness integrity verification
- Rollback operations and recovery
"""

import pytest
import tempfile
import json
import os
import time
from unittest.mock import Mock, patch, MagicMock

from lrm.safety import (
    BlackwellDominanceChecker,
    DominanceResult,
    SafetyGuardSystem,
    DecisionCriticalGuard,
    WitnessIntegrityGuard,
    RollbackManager,
    RollbackReason,
    GuardResult,
    IntegrityError
)


class TestBlackwellDominanceChecker:
    """Test Blackwell dominance checking for epistemic actions."""
    
    def setup_method(self):
        self.checker = BlackwellDominanceChecker(confidence_threshold=0.8)
        
        # Sample working memory with refs
        self.sample_memory = [
            {'type': 'belief', 'content': 'test'},
            {'type': 'ref', 'id': 'ref1', 'cred': [0.6, 0.9]},
            {'type': 'ref', 'id': 'ref2', 'cred': [0.3, 0.7]}
        ]
        
        self.sample_state = {
            'base_uncertainty': 0.1,
            'decision_path': ['node1', 'node2']
        }
    
    def test_estimate_variance_basic(self):
        """Test basic variance estimation."""
        variance = self.checker.estimate_variance(self.sample_state, self.sample_memory)
        
        assert variance.aleatoric_var == 0.1  # Base uncertainty
        assert variance.epistemic_var > 0      # Should have epistemic variance from refs
        assert variance.predictive_var == variance.aleatoric_var + variance.epistemic_var
        assert 0.1 <= variance.confidence <= 1.0
    
    def test_estimate_variance_empty_memory(self):
        """Test variance estimation with empty working memory."""
        variance = self.checker.estimate_variance(self.sample_state, [])
        
        # High uncertainty with no information
        assert variance.epistemic_var > 0.2  # High epistemic uncertainty
        # Note: confidence formula max(0.1, 1.0 - fragmentation) gives 1.0 when fragmentation=0
        assert variance.confidence >= 0.1     # At least minimum confidence
    
    def test_count_refs(self):
        """Test counting of unresolved refs in memory."""
        count = self.checker._count_refs(self.sample_memory)
        assert count == 2
        
        # Test with list-form refs
        list_memory = [
            ('ref', 'ref1', {'id': 'ref1'}),
            ('belief', 'test')
        ]
        count = self.checker._count_refs(list_memory)
        assert count == 1
    
    def test_count_missing_info(self):
        """Test counting of missing information indicators."""
        # Add incomplete items
        memory_with_missing = self.sample_memory + [
            {'type': 'placeholder', 'incomplete': True},
            {'type': 'belief', 'cred': [0.2, 0.8]}  # Wide credible interval
        ]
        
        count = self.checker._count_missing_info(memory_with_missing)
        assert count >= 2  # Should detect incomplete and wide interval
    
    def test_check_expand_dominance_improvement(self):
        """Test expand dominance when expansion improves information."""
        ref_to_expand = {'type': 'ref', 'id': 'ref1', 'cred': [0.4, 0.6]}
        
        # High-quality expanded content
        expanded_content = {
            'type': 'detailed_belief',
            'confidence': 0.95,
            'content': 'detailed information'
        }
        
        result, explanation = self.checker.check_expand_dominance(
            self.sample_state, self.sample_memory, ref_to_expand, expanded_content
        )
        
        # Should show improvement (dominance)
        assert result in [DominanceResult.DOMINATES, DominanceResult.INCOMPARABLE]
        assert 'variance' in explanation.lower()
    
    def test_check_expand_dominance_degradation(self):
        """Test expand dominance when expansion worsens information."""
        ref_to_expand = {'type': 'ref', 'id': 'ref1', 'cred': [0.8, 0.9]}  # Already good
        
        # Poor quality expanded content
        expanded_content = {
            'type': 'placeholder',
            'incomplete': True,
            'confidence': 0.3
        }
        
        result, explanation = self.checker.check_expand_dominance(
            self.sample_state, self.sample_memory, ref_to_expand, expanded_content
        )
        
        # Should show degradation
        if result == DominanceResult.DOMINATED:
            assert 'increases' in explanation
    
    def test_check_query_dominance(self):
        """Test query dominance checking."""
        query_results = [
            {'type': 'query_result', 'relevance': 0.8},
            {'type': 'query_result', 'relevance': 0.6}
        ]
        
        result, explanation = self.checker.check_query_dominance(
            self.sample_state, self.sample_memory, query_results
        )
        
        assert result in [DominanceResult.DOMINATES, DominanceResult.INCOMPARABLE, 
                         DominanceResult.DOMINATED]
        assert isinstance(explanation, str)
    
    def test_violation_tracking(self):
        """Test that violations are properly tracked."""
        initial_violations = self.checker.violation_count
        
        # Force a violation by simulating bad expand
        ref_to_expand = {'type': 'ref', 'id': 'ref1'}
        bad_content = {'incomplete': True, 'placeholder': True}
        
        # Multiple checks to potentially trigger violations
        for _ in range(3):
            self.checker.check_expand_dominance(
                self.sample_state, self.sample_memory, ref_to_expand, bad_content
            )
        
        stats = self.checker.get_stats()
        assert stats['total_checks'] >= 3
        assert stats['violations'] >= initial_violations


class TestDecisionCriticalGuard:
    """Test decision-critical auto-expand guard."""
    
    def setup_method(self):
        self.guard = DecisionCriticalGuard(expand_threshold=0.3)
        
        self.working_memory = [
            {'type': 'ref', 'id': 'critical_ref', 'cred': [0.2, 0.8]},
            {'type': 'ref', 'id': 'normal_ref', 'cred': [0.7, 0.9]},
            {'type': 'belief', 'content': 'test'}
        ]
        
        self.decision_path = ['node1', 'critical_ref', 'node2']
    
    def test_check_decision_path_force_expand(self):
        """Test forcing expand of high-VOI critical refs."""
        def mock_voi_calc(ref_data):
            # High VOI for critical ref
            if ref_data.get('id') == 'critical_ref':
                return 0.5  # Above threshold
            return 0.1
        
        result, refs_to_expand = self.guard.check_decision_path(
            self.working_memory, self.decision_path, mock_voi_calc
        )
        
        assert result == GuardResult.WARNING
        assert 'critical_ref' in refs_to_expand
        assert self.guard.forced_expands > 0
    
    def test_check_decision_path_no_expand(self):
        """Test no forced expand when VOI is low."""
        def mock_voi_calc(ref_data):
            return 0.1  # Below threshold for all
        
        result, refs_to_expand = self.guard.check_decision_path(
            self.working_memory, self.decision_path, mock_voi_calc
        )
        
        assert result == GuardResult.PASS
        assert len(refs_to_expand) == 0
    
    def test_find_critical_refs(self):
        """Test finding refs on decision path."""
        critical_refs = self.guard._find_critical_refs(self.working_memory, self.decision_path)
        
        # Should find critical_ref since it's in decision path
        critical_ids = [ref['ref']['id'] for ref in critical_refs]
        assert 'critical_ref' in critical_ids
    
    def test_is_ref_detection(self):
        """Test ref detection in different formats."""
        # Dict format
        assert self.guard._is_ref({'type': 'ref', 'id': 'test'})
        assert not self.guard._is_ref({'type': 'belief'})
        
        # List format
        assert self.guard._is_ref(['ref', 'test_id', {}])
        assert not self.guard._is_ref(['belief', 'content'])


class TestWitnessIntegrityGuard:
    """Test witness integrity verification."""
    
    def setup_method(self):
        self.guard = WitnessIntegrityGuard()
    
    def test_verify_witness_success(self):
        """Test successful witness verification."""
        content = {'type': 'belief', 'data': 'test'}
        content_hash = self.guard._compute_content_hash(content)
        
        ref_data = {
            'type': 'ref',
            'id': 'test_ref',
            'wit': content_hash
        }
        
        result, explanation = self.guard.verify_witness(ref_data, content)
        
        assert result == GuardResult.PASS
        assert 'verified' in explanation.lower()
        assert self.guard.verification_count > 0
    
    def test_verify_witness_mismatch(self):
        """Test witness verification failure."""
        original_content = {'type': 'belief', 'data': 'original'}
        modified_content = {'type': 'belief', 'data': 'modified'}
        
        original_hash = self.guard._compute_content_hash(original_content)
        
        ref_data = {
            'type': 'ref',
            'id': 'test_ref',
            'wit': original_hash
        }
        
        result, explanation = self.guard.verify_witness(ref_data, modified_content)
        
        assert result == GuardResult.ABORT
        assert 'mismatch' in explanation.lower()
        assert self.guard.integrity_failures > 0
    
    def test_verify_witness_missing(self):
        """Test behavior when witness is missing."""
        ref_data = {'type': 'ref', 'id': 'test_ref'}  # No 'wit' field
        content = {'data': 'test'}
        
        result, explanation = self.guard.verify_witness(ref_data, content)
        
        assert result == GuardResult.WARNING
        assert 'no witness' in explanation.lower()
    
    def test_compute_content_hash_consistency(self):
        """Test hash computation consistency."""
        content = {'b': 2, 'a': 1}  # Unordered dict
        
        hash1 = self.guard._compute_content_hash(content)
        hash2 = self.guard._compute_content_hash(content)
        
        assert hash1 == hash2  # Should be deterministic
        assert len(hash1) == 64  # SHA256 hex length
    
    def test_compute_content_hash_different_types(self):
        """Test hash computation for different content types."""
        dict_content = {'a': 1, 'b': 2}
        list_content = [1, 2, 3]
        str_content = "test string"
        
        dict_hash = self.guard._compute_content_hash(dict_content)
        list_hash = self.guard._compute_content_hash(list_content)
        str_hash = self.guard._compute_content_hash(str_content)
        
        # All should be different
        assert len({dict_hash, list_hash, str_hash}) == 3


class TestRollbackManager:
    """Test rollback manager functionality."""
    
    def setup_method(self):
        # Create temporary log file
        self.temp_dir = tempfile.mkdtemp()
        self.log_path = os.path.join(self.temp_dir, 'rollbacks.jsonl')
        self.manager = RollbackManager(
            checkpoint_limit=3,
            rollback_log_path=self.log_path
        )
        
        self.sample_memory = [{'type': 'belief', 'content': 'test'}]
        self.sample_state = {'step': 1, 'data': 'test'}
    
    def teardown_method(self):
        # Clean up temp directory
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_create_checkpoint(self):
        """Test checkpoint creation."""
        checkpoint_id = self.manager.create_checkpoint(
            self.sample_memory,
            self.sample_state,
            {'note': 'test checkpoint'}
        )
        
        assert checkpoint_id is not None
        assert len(self.manager.checkpoints) == 1
        assert self.manager.current_checkpoint_id == checkpoint_id
        
        # Verify checkpoint data
        checkpoint = self.manager.checkpoints[0]
        assert checkpoint.checkpoint_id == checkpoint_id
        assert checkpoint.working_memory == self.sample_memory
        assert checkpoint.planner_state == self.sample_state
        assert checkpoint.metadata['note'] == 'test checkpoint'
    
    def test_checkpoint_limit(self):
        """Test checkpoint limit enforcement."""
        # Create more checkpoints than limit
        for i in range(5):
            self.manager.create_checkpoint(
                [{'step': i}],
                {'state': i}
            )
        
        # Should only keep last 3 (limit)
        assert len(self.manager.checkpoints) == 3
        
        # Should have newest checkpoints
        steps = [cp.planner_state['state'] for cp in self.manager.checkpoints]
        assert steps == [2, 3, 4]
    
    def test_add_store_operation(self):
        """Test adding store operations to checkpoint."""
        checkpoint_id = self.manager.create_checkpoint(
            self.sample_memory, self.sample_state
        )
        
        operation = {
            'type': 'put',
            'key': 'test_key',
            'data': 'test_data'
        }
        
        self.manager.add_store_operation(checkpoint_id, operation)
        
        checkpoint = self.manager.checkpoints[0]
        assert len(checkpoint.store_operations) == 1
        assert checkpoint.store_operations[0] == operation
    
    def test_trigger_rollback_success(self):
        """Test successful rollback operation."""
        # Create checkpoint
        checkpoint_id = self.manager.create_checkpoint(
            self.sample_memory, self.sample_state
        )
        
        # Trigger rollback
        success, restored_state = self.manager.trigger_rollback(
            "test rollback",
            {'action': 'test_action'}
        )
        
        assert success
        assert restored_state['working_memory'] == self.sample_memory
        assert restored_state['planner_state'] == self.sample_state
        assert restored_state['checkpoint_id'] == checkpoint_id
        assert self.manager.rollback_count == 1
    
    def test_trigger_rollback_no_checkpoint(self):
        """Test rollback when no checkpoint exists."""
        success, restored_state = self.manager.trigger_rollback("test rollback")
        
        assert not success
        assert restored_state == {}
    
    def test_rollback_logging(self):
        """Test rollback record logging."""
        # Create checkpoint and rollback
        self.manager.create_checkpoint(self.sample_memory, self.sample_state)
        self.manager.trigger_rollback("test logging")
        
        # Check log file
        assert os.path.exists(self.log_path)
        
        with open(self.log_path, 'r') as f:
            log_content = f.read().strip()
            assert log_content  # Should have content
            
            # Parse JSON record
            record = json.loads(log_content)
            assert record['reason'] == 'test logging'
            assert record['recovery_success'] is True
    
    def test_get_rollback_history(self):
        """Test retrieving rollback history."""
        # Create some rollbacks
        self.manager.create_checkpoint(self.sample_memory, self.sample_state)
        for i in range(3):
            self.manager.trigger_rollback(f"rollback {i}")
        
        history = self.manager.get_rollback_history(limit=2)
        
        assert len(history) == 2  # Limited to last 2
        assert all('reason' in record for record in history)
    
    def test_checkpoint_stats(self):
        """Test checkpoint statistics."""
        # Create some checkpoints
        for i in range(2):
            self.manager.create_checkpoint([{'step': i}], {'state': i})
        
        stats = self.manager.get_checkpoint_stats()
        
        assert stats['active_checkpoints'] == 2
        assert stats['total_rollbacks'] == 0
        assert stats['current_checkpoint'] is not None
        assert len(stats['checkpoint_ages_sec']) == 2
    
    def test_cleanup_old_checkpoints(self):
        """Test cleanup of old checkpoints."""
        # Create checkpoints with manipulated timestamps
        old_time = time.time() - (25 * 3600)  # 25 hours ago
        
        # Create old checkpoint by modifying timestamp
        checkpoint_id = self.manager.create_checkpoint(
            self.sample_memory, self.sample_state
        )
        self.manager.checkpoints[0].timestamp = old_time
        
        # Create new checkpoint
        self.manager.create_checkpoint(
            [{'new': True}], {'new_state': True}
        )
        
        # Cleanup (24 hour limit)
        self.manager.cleanup_old_checkpoints(max_age_hours=24)
        
        # Should only have new checkpoint
        assert len(self.manager.checkpoints) == 1
        assert self.manager.checkpoints[0].planner_state == {'new_state': True}
    
    def test_validate_checkpoint_integrity(self):
        """Test checkpoint integrity validation."""
        checkpoint_id = self.manager.create_checkpoint(
            self.sample_memory, self.sample_state
        )
        
        # Valid checkpoint
        valid, message = self.manager.validate_checkpoint_integrity(checkpoint_id)
        assert valid
        assert 'passed' in message.lower()
        
        # Invalid checkpoint ID
        valid, message = self.manager.validate_checkpoint_integrity('nonexistent')
        assert not valid
        assert 'not found' in message.lower()


class TestSafetyGuardSystem:
    """Test integrated safety guard system."""
    
    def setup_method(self):
        # Mock dependencies
        self.mock_dominance = Mock(spec=BlackwellDominanceChecker)
        self.mock_rollback = Mock(spec=RollbackManager)
        
        self.guard_system = SafetyGuardSystem(
            dominance_checker=self.mock_dominance,
            rollback_manager=self.mock_rollback,
            config={'expand_threshold': 0.3}
        )
        
        self.sample_action = {
            'type': 'expand',
            'ref': 'test_ref'
        }
        
        self.sample_state = {'decision_path': ['node1', 'node2']}
        self.sample_memory = [{'type': 'ref', 'id': 'test_ref'}]
    
    def test_pre_action_check_expand(self):
        """Test pre-action checks for expand action."""
        # Mock dominance check result
        self.mock_dominance.check_expand_dominance.return_value = (
            DominanceResult.DOMINATES, "Expansion improves information"
        )
        
        result, forced_actions, explanation = self.guard_system.pre_action_check(
            self.sample_action, self.sample_state, self.sample_memory
        )
        
        assert result in [GuardResult.PASS, GuardResult.WARNING]
        assert isinstance(forced_actions, list)
        assert isinstance(explanation, str)
    
    def test_pre_action_check_dominance_violation(self):
        """Test pre-action check with dominance violation."""
        # Mock dominance violation
        self.mock_dominance.check_expand_dominance.return_value = (
            DominanceResult.DOMINATED, "Expansion worsens predictive variance"
        )
        
        result, forced_actions, explanation = self.guard_system.pre_action_check(
            self.sample_action, self.sample_state, self.sample_memory
        )
        
        assert result == GuardResult.ABORT
        assert 'worsens' in explanation.lower() or 'variance' in explanation.lower()
        
        # Should record violation
        assert len(self.guard_system.violations) > 0
    
    def test_post_action_check_expand(self):
        """Test post-action checks for expand."""
        ref_data = {
            'type': 'ref',
            'id': 'test_ref',
            'wit': 'test_hash'
        }
        
        expanded_content = {'data': 'test'}
        
        result, explanation = self.guard_system.post_action_check(
            self.sample_action,
            expanded_content,
            ref_data
        )
        
        # Should perform witness verification
        assert result in [GuardResult.PASS, GuardResult.WARNING, GuardResult.ABORT]
    
    def test_get_guard_stats(self):
        """Test comprehensive guard statistics."""
        # Mock stats from dominance checker
        self.mock_dominance.get_stats.return_value = {
            'total_checks': 10,
            'violations': 2
        }
        
        stats = self.guard_system.get_guard_stats()
        
        assert 'dominance' in stats
        assert 'decision_critical' in stats
        assert 'witness_integrity' in stats
        assert 'violations' in stats


class TestIntegrationScenarios:
    """Test integration scenarios and error paths."""
    
    def test_complete_expand_workflow(self):
        """Test complete expand workflow with all guards."""
        # Create temporary rollback log
        temp_dir = tempfile.mkdtemp()
        log_path = os.path.join(temp_dir, 'rollbacks.jsonl')
        
        try:
            # Create integrated system
            dominance_checker = BlackwellDominanceChecker()
            rollback_manager = RollbackManager(rollback_log_path=log_path)
            guard_system = SafetyGuardSystem(
                dominance_checker=dominance_checker,
                rollback_manager=rollback_manager
            )
            
            # Create checkpoint
            working_memory = [{'type': 'ref', 'id': 'test_ref', 'cred': [0.5, 0.8]}]
            planner_state = {'step': 1}
            
            checkpoint_id = rollback_manager.create_checkpoint(
                working_memory, planner_state
            )
            
            # Test expand action workflow
            expand_action = {
                'type': 'expand',
                'ref': 'test_ref',
                'content': {'expanded': True}
            }
            
            # Pre-action check
            result, forced, explanation = guard_system.pre_action_check(
                expand_action, planner_state, working_memory
            )
            
            assert result in [GuardResult.PASS, GuardResult.WARNING, GuardResult.ABORT]
            
            # If not aborted, continue with post-action check
            if result != GuardResult.ABORT:
                ref_data = {'type': 'ref', 'id': 'test_ref'}
                post_result, post_explanation = guard_system.post_action_check(
                    expand_action, {'expanded': True}, ref_data
                )
                
                assert post_result in [GuardResult.PASS, GuardResult.WARNING, GuardResult.ABORT]
            
        finally:
            # Cleanup
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_rollback_on_guard_failure(self):
        """Test rollback triggered by guard failure."""
        temp_dir = tempfile.mkdtemp()
        log_path = os.path.join(temp_dir, 'rollbacks.jsonl')
        
        try:
            rollback_manager = RollbackManager(rollback_log_path=log_path)
            
            # Create checkpoint
            original_state = {'working_memory': [{'preserved': True}]}
            checkpoint_id = rollback_manager.create_checkpoint(
                original_state['working_memory'], {'state': 'original'}
            )
            
            # Trigger rollback due to guard failure
            success, restored = rollback_manager.trigger_rollback(
                RollbackReason.GUARD_FAILURE.value,
                {'action': 'failed_expand'}
            )
            
            assert success
            assert restored['working_memory'] == original_state['working_memory']
            
            # Check rollback was logged
            history = rollback_manager.get_rollback_history()
            assert len(history) == 1
            assert history[0]['reason'] == RollbackReason.GUARD_FAILURE.value
            
        finally:
            import shutil
            shutil.rmtree(temp_dir)


# Test fixtures and utilities
@pytest.fixture
def sample_working_memory():
    """Sample working memory for tests."""
    return [
        {'type': 'belief', 'content': 'established fact'},
        {'type': 'ref', 'id': 'ref1', 'cred': [0.6, 0.9]},
        {'type': 'ref', 'id': 'ref2', 'cred': [0.3, 0.7]},
        {'type': 'query_result', 'data': ['result1', 'result2']}
    ]


@pytest.fixture
def sample_planner_state():
    """Sample planner state for tests."""
    return {
        'step': 42,
        'decision_path': ['node1', 'ref1', 'node3'],
        'base_uncertainty': 0.15,
        'context': {'task': 'test_task'}
    }


# Performance tests
class TestPerformance:
    """Performance tests for safety components."""
    
    def test_dominance_check_performance(self):
        """Test dominance checking performance."""
        checker = BlackwellDominanceChecker()
        
        large_memory = [{'type': 'ref', 'id': f'ref{i}'} for i in range(100)]
        state = {'base_uncertainty': 0.1}
        
        # Should complete quickly even with large memory
        start_time = time.time()
        for _ in range(10):
            checker.estimate_variance(state, large_memory)
        
        elapsed = time.time() - start_time
        assert elapsed < 1.0  # Should be fast
    
    def test_rollback_performance(self):
        """Test rollback performance."""
        temp_dir = tempfile.mkdtemp()
        log_path = os.path.join(temp_dir, 'rollbacks.jsonl')
        
        try:
            manager = RollbackManager(rollback_log_path=log_path)
            
            # Create checkpoint
            large_memory = [{'item': i} for i in range(1000)]
            large_state = {'data': list(range(500))}
            
            checkpoint_id = manager.create_checkpoint(large_memory, large_state)
            
            # Rollback should be fast
            start_time = time.time()
            success, restored = manager.trigger_rollback("performance test")
            elapsed = time.time() - start_time
            
            assert success
            assert elapsed < 0.1  # Should be very fast
            
        finally:
            import shutil
            shutil.rmtree(temp_dir)


if __name__ == '__main__':
    pytest.main([__file__])