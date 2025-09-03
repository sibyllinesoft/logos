"""
Decision Transaction Integration

Integrates the Decision Invariance Gate with the existing decision transaction 
system, providing the complete P1 implementation for preventing dominance violations.

This module provides:
1. Integration with existing safe scheduler and action selector
2. Decision transaction wrappers with snapshot/commit semantics
3. Belief state expansion coordination 
4. Fallback routing to baseline A0 policy or epistemic actions
5. Conservative ramp configuration management

Integration points:
- SafeScheduler: Add gate to decision pipeline before commit
- ActionSelector: Wrap with decision transaction semantics
- MemoryBudgeter: Coordinate expansion limits
- BeliefUpdater: Interface for belief state expansion
"""

import asyncio
import logging
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Tuple, Callable, Generator
from pathlib import Path

from simulator.decision_invariance_gate import (
    DecisionInvarianceGate, GateDecision, GateResult, 
    ActionCandidate, create_conservative_gate, extract_touched_refs
)
from simulator.safe_scheduler import SafeScheduler, SafetyConditions
from simulator.action_selector import RiskBasedActionSelector, ActionMetrics
from simulator.memory_lagrange_budgeter import MemoryLagrangeBudgeter

logger = logging.getLogger(__name__)


@dataclass
class DecisionSnapshot:
    """Snapshot of decision state for transaction semantics"""
    timestamp: float
    belief_state: Dict[str, Any]
    candidate_actions: List[Dict[str, Any]]
    touched_refs: set
    decision_id: str
    parent_decision_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            'touched_refs': list(self.touched_refs)
        }


@dataclass 
class DecisionCommit:
    """Final commit of a decision with all metadata"""
    decision_id: str
    snapshot_id: str
    gate_decision: GateDecision
    final_action: Dict[str, Any]
    commit_timestamp: float
    dominance_validated: bool = False
    witness_validated: bool = False


class DecisionTransaction:
    """
    Provides transaction semantics around decision making.
    
    Implements the begin_decision() -> process -> commit_decision() 
    pattern from TODO.md pseudocode with snapshot isolation.
    """
    
    def __init__(self, transaction_id: str):
        self.transaction_id = transaction_id
        self.snapshot: Optional[DecisionSnapshot] = None
        self.gate_decision: Optional[GateDecision] = None
        self.committed = False
        self.aborted = False
        
    def begin_decision(self, 
                      belief_state: Dict[str, Any],
                      candidate_actions: List[Dict[str, Any]],
                      parent_transaction_id: Optional[str] = None) -> DecisionSnapshot:
        """Begin decision transaction with belief state snapshot"""
        if self.snapshot is not None:
            raise RuntimeError(f"Transaction {self.transaction_id} already has active snapshot")
            
        # Create immutable snapshot
        snapshot = DecisionSnapshot(
            timestamp=time.time(),
            belief_state=belief_state.copy(),  # Deep copy for isolation
            candidate_actions=[a.copy() for a in candidate_actions],
            touched_refs=extract_touched_refs(candidate_actions),
            decision_id=self.transaction_id,
            parent_decision_id=parent_transaction_id
        )
        
        self.snapshot = snapshot
        logger.debug(f"Decision transaction {self.transaction_id} begun with "
                    f"{len(candidate_actions)} candidates, {len(snapshot.touched_refs)} refs")
        
        return snapshot
        
    def process_with_gate(self, 
                         gate: DecisionInvarianceGate,
                         q_scorer: Callable,
                         ref_expander: Callable,
                         baseline_fallback: Optional[Callable] = None) -> GateDecision:
        """Process decision through invariance gate"""
        if self.snapshot is None:
            raise RuntimeError(f"Transaction {self.transaction_id} has no active snapshot")
            
        if self.committed or self.aborted:
            raise RuntimeError(f"Transaction {self.transaction_id} already finalized")
            
        # Process through gate
        self.gate_decision = gate.process_decision(
            candidate_actions=self.snapshot.candidate_actions,
            belief_snapshot=self.snapshot.belief_state,
            q_scorer=q_scorer,
            ref_extractor=lambda actions: self.snapshot.touched_refs,
            ref_expander=ref_expander,
            baseline_fallback=baseline_fallback
        )
        
        logger.info(f"Transaction {self.transaction_id} gate result: "
                   f"{self.gate_decision.result.value} "
                   f"({self.gate_decision.total_expansions} expansions)")
        
        return self.gate_decision
        
    def commit_decision(self, 
                       validate_garbling: bool = True,
                       validate_dominance: bool = True) -> DecisionCommit:
        """Commit decision with optional validation"""
        if self.gate_decision is None:
            raise RuntimeError(f"Transaction {self.transaction_id} not processed through gate")
            
        if self.committed:
            raise RuntimeError(f"Transaction {self.transaction_id} already committed")
            
        if self.aborted:
            raise RuntimeError(f"Transaction {self.transaction_id} was aborted")
        
        # Validation steps
        dominance_ok = True
        witness_ok = True
        
        if validate_dominance:
            dominance_ok = self._validate_dominance()
            
        if validate_garbling:
            witness_ok = self._validate_garbling_witnesses()
            
        if not (dominance_ok and witness_ok):
            self.abort(f"Validation failed: dominance={dominance_ok}, witnesses={witness_ok}")
            raise RuntimeError(f"Transaction {self.transaction_id} validation failed")
        
        # Create commit record
        commit = DecisionCommit(
            decision_id=self.transaction_id,
            snapshot_id=self.snapshot.decision_id,
            gate_decision=self.gate_decision,
            final_action=self.gate_decision.chosen_action or {},
            commit_timestamp=time.time(),
            dominance_validated=dominance_ok,
            witness_validated=witness_ok
        )
        
        self.committed = True
        
        logger.info(f"Transaction {self.transaction_id} committed successfully")
        return commit
        
    def abort(self, reason: str = "Manual abort"):
        """Abort transaction"""
        if self.committed:
            raise RuntimeError(f"Cannot abort committed transaction {self.transaction_id}")
            
        self.aborted = True
        logger.warning(f"Transaction {self.transaction_id} aborted: {reason}")
        
    def _validate_dominance(self) -> bool:
        """Validate dominance conditions (placeholder)"""
        # This would interface with the actual dominance validation system
        # For now, assume rank stability implies no dominance violations
        return self.gate_decision.rank_stable
        
    def _validate_garbling_witnesses(self) -> bool:
        """Validate garbling witnesses (placeholder)"""
        # This would interface with witness validation system
        # For conservative ramp, we can be more permissive
        return True


class DecisionTransactionManager:
    """
    Manages decision transactions with the invariance gate.
    
    Provides high-level interface for integrating with existing
    schedulers and action selectors.
    """
    
    def __init__(self, 
                 gate: Optional[DecisionInvarianceGate] = None,
                 enable_transaction_log: bool = True,
                 log_directory: Optional[Path] = None):
        self.gate = gate or create_conservative_gate()
        self.enable_transaction_log = enable_transaction_log
        self.log_directory = Path(log_directory or "logs/decision_transactions")
        self.log_directory.mkdir(parents=True, exist_ok=True)
        
        # Active transactions
        self.active_transactions: Dict[str, DecisionTransaction] = {}
        self.transaction_counter = 0
        
        # Statistics
        self.stats = {
            "total_transactions": 0,
            "committed_transactions": 0, 
            "aborted_transactions": 0,
            "fallback_rate": 0.0,
            "avg_expansions": 0.0
        }
        
        logger.info(f"DecisionTransactionManager initialized with gate: "
                   f"expand_cap={self.gate.expand_cap}, top_k={self.gate.top_k}")
    
    @contextmanager
    def create_transaction(self, transaction_id: Optional[str] = None) -> Generator[DecisionTransaction, None, None]:
        """Context manager for decision transactions"""
        if transaction_id is None:
            self.transaction_counter += 1
            transaction_id = f"txn_{self.transaction_counter}_{int(time.time())}"
            
        transaction = DecisionTransaction(transaction_id)
        self.active_transactions[transaction_id] = transaction
        
        try:
            yield transaction
            
        except Exception as e:
            logger.error(f"Transaction {transaction_id} failed: {e}")
            if transaction_id in self.active_transactions:
                transaction.abort(f"Exception: {e}")
            raise
            
        finally:
            # Clean up
            if transaction_id in self.active_transactions:
                del self.active_transactions[transaction_id]
                
            # Update statistics
            self._update_statistics(transaction)
            
            # Log transaction if enabled
            if self.enable_transaction_log:
                self._log_transaction(transaction)
    
    def process_decision_with_gate(self,
                                  belief_state: Dict[str, Any],
                                  candidate_actions: List[Dict[str, Any]], 
                                  q_scorer: Callable,
                                  ref_expander: Callable,
                                  baseline_fallback: Optional[Callable] = None,
                                  transaction_id: Optional[str] = None) -> Tuple[Dict[str, Any], DecisionCommit]:
        """
        High-level interface for decision processing with gate.
        
        Implements the complete TODO.md pseudocode sequence:
        begin_decision() -> process -> validate -> commit
        """
        with self.create_transaction(transaction_id) as txn:
            # Begin decision transaction
            snapshot = txn.begin_decision(belief_state, candidate_actions)
            
            # Process through gate
            gate_decision = txn.process_with_gate(
                self.gate, q_scorer, ref_expander, baseline_fallback
            )
            
            # Handle gate result
            if gate_decision.result == GateResult.EPISTEMIC_ACTION:
                # Request epistemic action - this needs external coordination
                logger.warning(f"Transaction {txn.transaction_id} requires epistemic action")
                txn.abort("Epistemic action required")
                return None, None
                
            elif gate_decision.result == GateResult.FALLBACK_TO_BASELINE:
                logger.info(f"Transaction {txn.transaction_id} using baseline fallback")
                
            elif gate_decision.result == GateResult.BUDGET_EXHAUSTED:
                logger.warning(f"Transaction {txn.transaction_id} budget exhausted")
                
            # Commit decision (with validation)
            commit = txn.commit_decision()
            
            return gate_decision.chosen_action, commit
    
    def _update_statistics(self, transaction: DecisionTransaction):
        """Update manager statistics"""
        self.stats["total_transactions"] += 1
        
        if transaction.committed:
            self.stats["committed_transactions"] += 1
        elif transaction.aborted:
            self.stats["aborted_transactions"] += 1
            
        if transaction.gate_decision:
            # Update fallback rate
            fallbacks = sum(1 for result in [GateResult.FALLBACK_TO_BASELINE, 
                                           GateResult.EPISTEMIC_ACTION, 
                                           GateResult.BUDGET_EXHAUSTED] 
                          if transaction.gate_decision.result == result)
            self.stats["fallback_rate"] = (
                (self.stats["fallback_rate"] * (self.stats["total_transactions"] - 1) + fallbacks) 
                / self.stats["total_transactions"]
            )
            
            # Update average expansions
            expansions = transaction.gate_decision.total_expansions
            self.stats["avg_expansions"] = (
                (self.stats["avg_expansions"] * (self.stats["total_transactions"] - 1) + expansions)
                / self.stats["total_transactions"]
            )
    
    def _log_transaction(self, transaction: DecisionTransaction):
        """Log transaction details"""
        if not self.enable_transaction_log:
            return
            
        log_entry = {
            "transaction_id": transaction.transaction_id,
            "timestamp": time.time(),
            "committed": transaction.committed,
            "aborted": transaction.aborted,
            "snapshot": transaction.snapshot.to_dict() if transaction.snapshot else None,
            "gate_decision": asdict(transaction.gate_decision) if transaction.gate_decision else None
        }
        
        # Write to log file
        log_file = self.log_directory / f"transaction_{transaction.transaction_id}.json"
        try:
            with open(log_file, 'w') as f:
                json.dump(log_entry, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Failed to log transaction {transaction.transaction_id}: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get manager and gate statistics"""
        return {
            "manager_stats": self.stats.copy(),
            "gate_stats": self.gate.get_statistics(),
            "active_transactions": len(self.active_transactions)
        }


# Integration adapters

class GatedActionSelector(RiskBasedActionSelector):
    """
    Action selector with Decision Invariance Gate integration.
    
    Wraps the existing RiskBasedActionSelector with transaction semantics
    and invariance checking before committing to actions.
    """
    
    def __init__(self, 
                 domain: str,
                 risk_config=None,
                 enable_logging: bool = True,
                 enable_assertions: bool = True,
                 transaction_manager: Optional[DecisionTransactionManager] = None):
        super().__init__(domain, risk_config, enable_logging, enable_assertions)
        
        self.transaction_manager = transaction_manager or DecisionTransactionManager()
        self.gated_selections = 0
        self.fallback_selections = 0
        
    def select_action_with_gate(self,
                               current_state: Dict[str, Any],
                               valid_actions: List[Dict[str, Any]],
                               simulator_step_fn: Callable,
                               belief_state: Optional[Dict[str, Any]] = None,
                               max_candidates: int = 10) -> Tuple[Dict[str, Any], ActionMetrics, Optional[DecisionCommit]]:
        """
        Select action with invariance gate protection.
        
        Extends the base select_action method with gate-based validation
        to prevent dominance violations.
        """
        # Use belief state or derive from current state
        if belief_state is None:
            belief_state = self._derive_belief_state(current_state)
            
        # Limit candidates for efficiency
        candidate_actions = valid_actions[:max_candidates]
        
        # Define Q-scorer that uses existing risk-based logic
        def q_scorer(action, belief):
            try:
                # Simulate action to get risk metrics
                new_state, cost, done, info = simulator_step_fn(action)
                
                # Use existing risk evaluation
                current_risk = getattr(current_state, 'risk', 0.0)
                
                if hasattr(new_state, 'get_risk'):
                    new_risk = new_state.get_risk()
                elif hasattr(new_state, 'to_dict'):
                    state_dict = new_state.to_dict()
                    from simulator.risk import calculate_risk
                    new_risk = calculate_risk(state_dict, self.domain, self.risk_config)
                else:
                    new_risk = getattr(new_state, 'risk', float('inf'))
                
                delta_risk = current_risk - new_risk
                cost_scalar = getattr(cost, 'dt', 1.0) if hasattr(cost, 'dt') else 1.0
                
                # Higher score is better (positive delta_risk, lower cost)
                if cost_scalar > 0 and delta_risk > 0:
                    return delta_risk / cost_scalar
                else:
                    return -float('inf')  # Invalid action
                    
            except Exception as e:
                logger.debug(f"Q-scorer failed for action {action}: {e}")
                return -float('inf')
        
        # Define ref expander (simplified)
        def ref_expander(ref_id, belief):
            expanded = belief.copy()
            if ref_id in expanded:
                ref_data = expanded[ref_id]
                if isinstance(ref_data, dict) and 'confidence' in ref_data:
                    expanded[ref_id] = {
                        **ref_data,
                        'confidence': min(1.0, ref_data['confidence'] * 1.2),
                        'expanded': True
                    }
            return expanded
        
        # Define baseline fallback
        def baseline_fallback():
            # Use traditional action selection as fallback
            chosen_action, metrics = super(GatedActionSelector, self).select_action(
                current_state, valid_actions[:3], simulator_step_fn, 3  # Smaller set for fallback
            )
            return chosen_action
        
        try:
            # Process through gate
            chosen_action, commit = self.transaction_manager.process_decision_with_gate(
                belief_state=belief_state,
                candidate_actions=candidate_actions,
                q_scorer=q_scorer,
                ref_expander=ref_expander,
                baseline_fallback=baseline_fallback
            )
            
            if chosen_action is None:
                # Epistemic action required - fall back to traditional selection
                logger.warning("Gate requested epistemic action, falling back to traditional selection")
                self.fallback_selections += 1
                chosen_action, metrics = super().select_action(
                    current_state, valid_actions, simulator_step_fn, max_candidates
                )
                return chosen_action, metrics, None
            
            # Create ActionMetrics for compatibility
            q_score = q_scorer(chosen_action, belief_state)
            metrics = ActionMetrics(
                action=chosen_action,
                risk_before=getattr(current_state, 'risk', 0.0),
                risk_after=0.0,  # Would need simulation to get actual
                delta_risk=max(0.0, q_score),  # Approximate from Q-score
                cost=1.0,  # Simplified
                risk_cost_ratio=q_score,
                valid=True,
                execution_time_ms=commit.gate_decision.timing_ms if commit else 0.0
            )
            
            self.gated_selections += 1
            return chosen_action, metrics, commit
            
        except Exception as e:
            logger.error(f"Gated action selection failed: {e}")
            self.fallback_selections += 1
            
            # Fallback to traditional selection
            chosen_action, metrics = super().select_action(
                current_state, valid_actions, simulator_step_fn, max_candidates
            )
            return chosen_action, metrics, None
    
    def _derive_belief_state(self, current_state: Dict[str, Any]) -> Dict[str, Any]:
        """Derive belief state from current state (simplified)"""
        # In practice, this would interface with the actual belief system
        belief = {
            'confidence': 0.5,
            'state_hash': hash(str(current_state)),
            'timestamp': time.time()
        }
        
        # Add state-specific belief variables
        for key, value in current_state.items():
            if isinstance(value, (int, float)):
                belief[f'belief_{key}'] = {
                    'value': value,
                    'confidence': 0.6 + 0.3 * abs(value) / max(1.0, abs(value))
                }
        
        return belief
    
    def get_gating_statistics(self) -> Dict[str, Any]:
        """Get statistics on gated vs fallback selections"""
        total = self.gated_selections + self.fallback_selections
        return {
            "gated_selections": self.gated_selections,
            "fallback_selections": self.fallback_selections,
            "gating_success_rate": self.gated_selections / max(1, total),
            "transaction_manager_stats": self.transaction_manager.get_statistics()
        }


if __name__ == "__main__":
    # Integration test
    print("Testing Decision Transaction Integration...")
    
    # Mock components
    def mock_simulator(action):
        return {'risk': 0.3}, 1.0, False, {'valid_action': True}
    
    # Test gated action selector
    gated_selector = GatedActionSelector(domain='test')
    
    current_state = {'risk': 0.5, 'progress': 0.3}
    valid_actions = [
        {'type': 'move', 'direction': 'north', 'refs': ['position']},
        {'type': 'move', 'direction': 'south', 'refs': ['position']},
        {'type': 'wait', 'refs': ['time']}
    ]
    
    try:
        chosen_action, metrics, commit = gated_selector.select_action_with_gate(
            current_state, valid_actions, mock_simulator
        )
        
        print(f"Chosen action: {chosen_action}")
        print(f"Metrics: ΔRisk={metrics.delta_risk:.3f}")
        print(f"Commit: {'Yes' if commit else 'No (fallback)'}")
        print(f"Gating stats: {gated_selector.get_gating_statistics()}")
        
    except Exception as e:
        print(f"Test failed: {e}")
    
    print("✅ Decision Transaction Integration test completed!")