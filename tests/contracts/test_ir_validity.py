"""
Contract Tests for IR Validity
Constrained S-Expression Agent System

Tests the core invariant that all generated IR must be valid S-expressions
with correct typing and grammar compliance.
"""

import pytest
import json
import re
from typing import Dict, Any, List
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from simulator.validator import BlackwellValidator
from simulator.cost_ledger import CostVector, CostLedger, BudgetViolationError
from simulator.toyworld import ToyWorld

class IRValidator:
    """Validates S-expression IR according to grammar rules."""
    
    def __init__(self):
        # Basic S-expression patterns
        self.patterns = {
            'sexp': r'^\s*\([^)]+\)\s*$',
            'int': r'^\d+$',
            'real': r'^real\s+\w+\s+[\d.-]+\s+[\d.-]+\s+:cred\s+\[[^\]]+\]\s+:wit\s+\w+$',
            'cost_vector': r':cost\s+\[[^\]]+\]',
            'witness_hash': r'^[a-f0-9]{64}$'
        }
    
    def is_valid_sexp(self, expr: str) -> bool:
        """Check if expression is well-formed S-expression."""
        if not expr.strip():
            return False
        
        # Count parentheses
        open_count = expr.count('(')
        close_count = expr.count(')')
        
        if open_count != close_count:
            return False
        
        # Basic structure check
        return bool(re.match(self.patterns['sexp'], expr))
    
    def is_valid_type(self, type_expr: str) -> bool:
        """Check if type expression is valid."""
        type_expr = type_expr.strip()
        
        # Integer
        if re.match(r'^\(int\s+\d+\)$', type_expr):
            return True
        
        # Real with proper format
        if re.match(r'^\(real\s+\w+\s+[\d.-]+\s+[\d.-]+\s+:cred\s+\[[^\]]+\]\s+:wit\s+\w+\)$', type_expr):
            return True
        
        return False
    
    def has_valid_cost_vector(self, action_expr: str) -> bool:
        """Check if action has valid cost vector."""
        return bool(re.search(self.patterns['cost_vector'], action_expr))
    
    def is_valid_witness_hash(self, hash_str: str) -> bool:
        """Check if witness hash is valid SHA256."""
        return bool(re.match(self.patterns['witness_hash'], hash_str.strip()))

class TestIRValidityContracts:
    """Contract tests for IR validity requirements."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.ir_validator = IRValidator()
        self.blackwell_validator = BlackwellValidator()
    
    def test_all_generated_ir_is_valid_sexp(self):
        """
        CONTRACT: All generated IR must be valid S-expressions.
        
        This is a foundational invariant - any IR that fails basic
        S-expression parsing must be rejected.
        """
        # Valid S-expressions
        valid_exprs = [
            "(state (hanoi [[3, 2, 1], [], []]))",
            "(act (world move 0 1 :cost [10 0.001 0.0001]))",
            "(event (observe real_x :lik N(5.0, 1.0) :wit abc123))",
            "(real x 5.0 2.0 :cred [1.0 9.0] :wit def456)"
        ]
        
        for expr in valid_exprs:
            assert self.ir_validator.is_valid_sexp(expr), f"Valid expr rejected: {expr}"
    
    def test_invalid_sexp_rejected(self):
        """
        CONTRACT: Invalid S-expressions must be rejected.
        """
        invalid_exprs = [
            "(unclosed expression",
            "extra closing)",
            "",
            "not-an-sexp-at-all",
            "((nested but broken)",
            "))malformed(("
        ]
        
        for expr in invalid_exprs:
            assert not self.ir_validator.is_valid_sexp(expr), f"Invalid expr accepted: {expr}"
    
    def test_numeric_types_have_proper_format(self):
        """
        CONTRACT: Numeric types must follow exact format specifications.
        """
        # Valid real type
        valid_real = "(real x 5.0 2.0 :cred [1.0 9.0] :wit abc123)"
        assert self.ir_validator.is_valid_type(valid_real)
        
        # Valid int type
        valid_int = "(int 42)"
        assert self.ir_validator.is_valid_type(valid_int)
        
        # Invalid formats
        invalid_types = [
            "(real x)", # Missing parameters
            "(real x 5.0)", # Incomplete
            "(int not_a_number)", # Invalid int
            "(real x 5.0 2.0 :cred [malformed)", # Bad credible interval
        ]
        
        for invalid in invalid_types:
            assert not self.ir_validator.is_valid_type(invalid), f"Invalid type accepted: {invalid}"
    
    def test_all_actions_have_cost_vectors(self):
        """
        CONTRACT: All action expressions must include cost vectors.
        """
        # Valid actions with costs
        valid_actions = [
            "(act (world move 0 1 :cost [10 0.001 0.0001]))",
            "(act (ask-oracle phi :cap 200ms :cost [50 0.0005 0.00005]))"
        ]
        
        for action in valid_actions:
            assert self.ir_validator.has_valid_cost_vector(action), f"Cost vector not found: {action}"
        
        # Invalid actions without costs
        invalid_actions = [
            "(act (world move 0 1))", # Missing cost
            "(act (ask-oracle phi))"  # Missing cost
        ]
        
        for action in invalid_actions:
            assert not self.ir_validator.has_valid_cost_vector(action), f"Missing cost accepted: {action}"
    
    def test_witness_hashes_are_valid_sha256(self):
        """
        CONTRACT: All witness references must be valid SHA256 hashes.
        """
        valid_hash = "a" * 64  # 64 hex chars
        assert self.ir_validator.is_valid_witness_hash(valid_hash)
        
        invalid_hashes = [
            "too_short",
            "z" * 64,  # Invalid hex chars
            "a" * 63,  # Too short
            "a" * 65,  # Too long
        ]
        
        for invalid in invalid_hashes:
            assert not self.ir_validator.is_valid_witness_hash(invalid), f"Invalid hash accepted: {invalid}"

class TestBudgetEnforcementContracts:
    """Contract tests for budget enforcement."""
    
    def test_budget_violations_always_blocked(self):
        """
        CONTRACT: Budget violations must always be blocked before execution.
        """
        budget = CostVector(dt=100, dflops=1.0, d_dollar=0.001)
        ledger = CostLedger(budget)
        
        # Normal charge should work
        normal_cost = CostVector(dt=50, dflops=0.5, d_dollar=0.0005)
        ledger.charge("world", "valid_action", normal_cost)
        
        # Excessive charge should fail
        excessive_cost = CostVector(dt=200, dflops=2.0, d_dollar=0.002)
        
        with pytest.raises(BudgetViolationError):
            ledger.charge("world", "excessive_action", excessive_cost)
    
    def test_budget_conservation_always_holds(self):
        """
        CONTRACT: Budget conservation law must always hold.
        remaining + spent = initial
        """
        budget = CostVector(dt=1000, dflops=5.0, d_dollar=0.01)
        ledger = CostLedger(budget)
        
        # Make several charges
        charges = [
            CostVector(dt=100, dflops=0.5, d_dollar=0.001),
            CostVector(dt=200, dflops=1.0, d_dollar=0.002), 
            CostVector(dt=50, dflops=0.2, d_dollar=0.0005)
        ]
        
        for i, cost in enumerate(charges):
            ledger.charge("test", f"action_{i}", cost)
            assert ledger.validate_conservation(), f"Conservation violated after charge {i}"
    
    def test_infinite_risk_blocks_all_operations(self):
        """
        CONTRACT: Infinite risk penalty must block all operations.
        """
        budget = CostVector(dt=1000, dflops=5.0, d_dollar=0.01)
        ledger = CostLedger(budget)
        
        # Infinite risk should always cause budget violation
        infinite_risk_cost = CostVector(risk=float('inf'))
        
        with pytest.raises(BudgetViolationError):
            ledger.charge("world", "invalid_action", infinite_risk_cost)

class TestBlackwellDominanceContracts:
    """Contract tests for Blackwell dominance enforcement."""
    
    def test_dominance_violations_always_rejected(self):
        """
        CONTRACT: Epistemic actions that don't improve posteriors must be rejected.
        """
        validator = BlackwellValidator()
        
        # Create states where new is worse than old
        old_state = {
            'type': 'real',
            'mu': 5.0,
            'sigma2': 1.0,
            'cred': [3.0, 7.0]  # Width = 4.0
        }
        
        worse_state = {
            'type': 'real', 
            'mu': 5.1,
            'sigma2': 2.0,     # Increased variance
            'cred': [2.0, 8.5]  # Increased width = 6.5
        }
        
        valid, reason = validator.validate_real_update(old_state, worse_state)
        assert not valid, f"Dominance violation accepted: {reason}"
    
    def test_genuine_improvements_always_accepted(self):
        """
        CONTRACT: Genuine posterior improvements must always be accepted.
        """
        validator = BlackwellValidator()
        
        old_state = {
            'type': 'real',
            'mu': 5.0,
            'sigma2': 2.0,
            'cred': [1.0, 9.0]  # Width = 8.0
        }
        
        improved_state = {
            'type': 'real',
            'mu': 5.2, 
            'sigma2': 1.0,     # Reduced variance
            'cred': [3.0, 7.4]  # Reduced width = 4.4
        }
        
        valid, reason = validator.validate_real_update(old_state, improved_state)
        assert valid, f"Genuine improvement rejected: {reason}"

class TestToyWorldContracts:
    """Contract tests for ToyWorld determinism and consistency."""
    
    def test_same_seed_produces_identical_results(self):
        """
        CONTRACT: Same seed must produce identical episodic results.
        """
        seed = 12345
        
        # Run two identical episodes  
        world1 = ToyWorld(seed=seed, config={'num_disks': 3})
        world2 = ToyWorld(seed=seed, config={'num_disks': 3})
        
        # Both should have identical initial states
        assert world1.state.to_dict() == world2.state.to_dict()
        assert world1.hidden_latents == world2.hidden_latents
        
        # Same actions should produce same results
        action = {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 1}
        
        state1, cost1, done1, info1 = world1.step(action)
        state2, cost2, done2, info2 = world2.step(action)
        
        assert state1.to_dict() == state2.to_dict()
        assert cost1.to_dict() == cost2.to_dict()
        assert done1 == done2
    
    def test_invalid_actions_always_penalized(self):
        """
        CONTRACT: Invalid actions must always incur infinite risk penalty.
        """
        world = ToyWorld(seed=1337, config={'num_disks': 3})
        
        # Invalid Hanoi move (larger disk on smaller disk)
        invalid_action = {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 1}
        
        # First, make move to create invalid situation
        valid_action = {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 2}
        world.step(valid_action)
        
        # Now try invalid move (move large disk onto small disk)
        invalid_action = {'type': 'hanoi_move', 'from_tower': 0, 'to_tower': 2}
        
        state, cost, done, info = world.step(invalid_action)
        
        # Should get infinite risk penalty
        assert not info['valid_action'], "Invalid action marked as valid"
        assert cost.risk == float('inf'), "Invalid action didn't get infinite risk penalty"

# Integration test combining multiple contracts
class TestIntegratedContracts:
    """Integration tests combining multiple contract requirements."""
    
    def test_full_episode_maintains_all_invariants(self):
        """
        CONTRACT: Full episode execution must maintain all system invariants.
        """
        # Set up full system
        budget = CostVector(dt=5000, dflops=10.0, d_dollar=0.05)
        ledger = CostLedger(budget)
        validator = BlackwellValidator()
        world = ToyWorld(seed=1337, config={'num_disks': 3})
        ir_validator = IRValidator()
        
        episode_length = 10  # Short episode for testing
        
        for step in range(episode_length):
            # Get valid actions
            valid_actions = world.get_valid_actions()
            assert len(valid_actions) > 0, f"No valid actions at step {step}"
            
            # Choose first valid action
            action = valid_actions[0]
            
            # Execute action
            state, cost, done, info = world.step(action)
            
            # Check all invariants
            assert cost.is_finite() or cost.risk == float('inf'), f"Invalid cost at step {step}: {cost}"
            assert world.state.get_risk() >= 0, f"Negative risk at step {step}"
            assert step == world.state.step_count - 1, f"Step count inconsistent at step {step}"
            
            # Try to charge cost to ledger (if finite)
            if cost.is_finite() and ledger.can_afford(cost):
                ledger.charge("world", f"step_{step}", cost)
                assert ledger.validate_conservation(), f"Budget conservation violated at step {step}"
            
            if done:
                break
        
        # Final checks
        assert world.state.step_count <= episode_length, "Episode exceeded expected length"
        
        # Export data and validate IR format
        episode_data = world.export_episode_data()
        ir_expr = episode_data.get('initial_state_ir', '')
        if ir_expr:
            assert ir_validator.is_valid_sexp(ir_expr), f"Invalid IR generated: {ir_expr}"

if __name__ == "__main__":
    # Run contract tests
    pytest.main([__file__, "-v"])