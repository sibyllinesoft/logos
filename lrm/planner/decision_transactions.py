"""
Decision Transaction System - P0 Patch for Dominance Violation Fix

Implements transactional decision processing to prevent race conditions between
belief scoring and action commit that cause dominance violations.

Per TODO.md: "Guard coverage gap / race: A collapse or calibrator update landed 
**after** Q-scores were computed but **before** the act commit; the Blackwell 
witness then evaluated on a **newly collapsed** belief, yielding a tiny negative 
margin."

Fix: Transactional decision snapshot: freeze `(belief, refs, calibrator_id, λ)` 
at `t_score`; forbid CRM writes until commit/abort.
"""

import hashlib
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, Set, Optional, List, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class TransactionState(Enum):
    """State of a decision transaction"""
    ACTIVE = "active"
    COMMITTED = "committed" 
    ABORTED = "aborted"

@dataclass
class DecisionSnapshot:
    """Immutable snapshot of decision state at t_score"""
    belief_sha: str
    lambda_value: float
    alpha_value: float
    ref_ids: Set[str]
    calibrator_map_ids: Dict[str, str]  # ref_id -> calibrator_map_id
    timestep: int
    creation_time: float
    working_memory_sha: str
    
    def verify_immutability(self, current_belief_sha: str, 
                           current_working_memory_sha: str) -> bool:
        """Verify that snapshot state hasn't changed"""
        return (self.belief_sha == current_belief_sha and 
                self.working_memory_sha == current_working_memory_sha)

@dataclass
class DecisionTransaction:
    """Active decision transaction with snapshot and state tracking"""
    transaction_id: str
    snapshot: DecisionSnapshot
    state: TransactionState = TransactionState.ACTIVE
    blocked_writes: Set[str] = field(default_factory=set)  # Blocked ref IDs
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    violation_reason: Optional[str] = None
    
    def is_active(self) -> bool:
        return self.state == TransactionState.ACTIVE
    
    def is_ref_blocked(self, ref_id: str) -> bool:
        """Check if ref is blocked from writes during transaction"""
        return ref_id in self.blocked_writes or ref_id in self.snapshot.ref_ids
    
    def add_blocked_ref(self, ref_id: str) -> None:
        """Block additional ref from writes"""
        if self.is_active():
            self.blocked_writes.add(ref_id)
    
    def commit(self) -> None:
        """Commit the transaction"""
        if self.is_active():
            self.state = TransactionState.COMMITTED
            self.end_time = time.time()
    
    def abort(self, reason: str) -> None:
        """Abort the transaction with reason"""
        if self.is_active():
            self.state = TransactionState.ABORTED
            self.end_time = time.time()
            self.violation_reason = reason

class DecisionTransactionManager:
    """
    Manages decision transactions to prevent race conditions.
    
    Key features:
    1. Snapshot belief state at decision start (t_score)
    2. Block CRM writes to involved refs during decision
    3. Verify state immutability before commit
    4. Provide rollback on violations
    """
    
    def __init__(self, enable_strict_mode: bool = True):
        """
        Initialize transaction manager.
        
        Args:
            enable_strict_mode: If True, enforce strict transaction rules
        """
        self._active_transactions: Dict[str, DecisionTransaction] = {}
        self._completed_transactions: Dict[str, DecisionTransaction] = {}
        self._blocked_refs: Dict[str, str] = {}  # ref_id -> transaction_id
        self._transaction_counter = 0
        self._lock = threading.RLock()
        self._enable_strict_mode = enable_strict_mode
        self._violation_count = 0
        self._race_detection_count = 0
        
    def begin_decision(self, planner_state: Any, voi_context: Dict[str, Any]) -> str:
        """
        Begin a new decision transaction.
        
        Creates immutable snapshot of current state and blocks writes to
        involved refs until commit or abort.
        
        Args:
            planner_state: Current planner state
            voi_context: VOI calculation context
            
        Returns:
            Transaction ID for tracking
        """
        with self._lock:
            transaction_id = self._generate_transaction_id()
            
            # Create snapshot of current state
            snapshot = self._create_snapshot(planner_state, voi_context)
            
            # Create transaction
            transaction = DecisionTransaction(
                transaction_id=transaction_id,
                snapshot=snapshot
            )
            
            # Block all refs involved in this decision
            for ref_id in snapshot.ref_ids:
                if ref_id in self._blocked_refs:
                    # Race condition detected - another transaction already has this ref
                    existing_tx_id = self._blocked_refs[ref_id]
                    self._race_detection_count += 1
                    logger.warning(f"Race detected: ref {ref_id} already blocked by transaction {existing_tx_id}")
                    
                    if self._enable_strict_mode:
                        raise DecisionTransactionRaceError(
                            f"Ref {ref_id} already locked by transaction {existing_tx_id}"
                        )
                else:
                    self._blocked_refs[ref_id] = transaction_id
                    transaction.add_blocked_ref(ref_id)
            
            self._active_transactions[transaction_id] = transaction
            
            logger.info(f"Started decision transaction {transaction_id} with {len(snapshot.ref_ids)} blocked refs")
            
            return transaction_id
    
    def verify_snapshot_integrity(self, transaction_id: str, 
                                 current_planner_state: Any) -> bool:
        """
        Verify that snapshot state hasn't changed since transaction start.
        
        This is the key check that prevents dominance violations by detecting
        when belief or working memory has been modified after Q-score calculation.
        
        Args:
            transaction_id: Transaction to verify
            current_planner_state: Current state to compare against snapshot
            
        Returns:
            True if snapshot is still valid, False if race condition detected
        """
        with self._lock:
            if transaction_id not in self._active_transactions:
                logger.error(f"Transaction {transaction_id} not found or not active")
                return False
            
            transaction = self._active_transactions[transaction_id]
            
            # Compute current state hashes
            current_belief_sha = self._compute_belief_sha(current_planner_state)
            current_memory_sha = self._compute_working_memory_sha(current_planner_state)
            
            # Verify immutability
            integrity_valid = transaction.snapshot.verify_immutability(
                current_belief_sha, current_memory_sha
            )
            
            if not integrity_valid:
                logger.warning(f"Snapshot integrity violation in transaction {transaction_id}")
                logger.warning(f"Expected belief: {transaction.snapshot.belief_sha}")
                logger.warning(f"Current belief: {current_belief_sha}")
                logger.warning(f"Expected memory: {transaction.snapshot.working_memory_sha}")
                logger.warning(f"Current memory: {current_memory_sha}")
            
            return integrity_valid
    
    def commit_decision(self, transaction_id: str, 
                       final_planner_state: Any) -> bool:
        """
        Commit decision transaction if integrity checks pass.
        
        Args:
            transaction_id: Transaction to commit
            final_planner_state: Final state after decision execution
            
        Returns:
            True if successfully committed, False if aborted due to violation
        """
        with self._lock:
            if transaction_id not in self._active_transactions:
                logger.error(f"Cannot commit: transaction {transaction_id} not found")
                return False
            
            transaction = self._active_transactions[transaction_id]
            
            # Final integrity check before commit
            if not self.verify_snapshot_integrity(transaction_id, final_planner_state):
                # Race condition detected - abort transaction
                transaction.abort("Snapshot integrity violation at commit")
                self._violation_count += 1
                logger.error(f"Aborting transaction {transaction_id} due to integrity violation")
                
                # Clean up blocked refs
                self._cleanup_transaction(transaction_id)
                return False
            
            # Commit successful
            transaction.commit()
            
            # Clean up blocked refs
            self._cleanup_transaction(transaction_id)
            
            # Move to completed transactions
            self._completed_transactions[transaction_id] = self._active_transactions.pop(transaction_id)
            
            logger.info(f"Committed decision transaction {transaction_id}")
            return True
    
    def abort_decision(self, transaction_id: str, reason: str) -> bool:
        """
        Abort decision transaction.
        
        Args:
            transaction_id: Transaction to abort
            reason: Reason for abort
            
        Returns:
            True if successfully aborted
        """
        with self._lock:
            if transaction_id not in self._active_transactions:
                logger.error(f"Cannot abort: transaction {transaction_id} not found")
                return False
            
            transaction = self._active_transactions[transaction_id]
            transaction.abort(reason)
            
            # Clean up blocked refs
            self._cleanup_transaction(transaction_id)
            
            # Move to completed transactions
            self._completed_transactions[transaction_id] = self._active_transactions.pop(transaction_id)
            
            logger.warning(f"Aborted decision transaction {transaction_id}: {reason}")
            return True
    
    def is_ref_blocked(self, ref_id: str) -> Tuple[bool, Optional[str]]:
        """
        Check if ref is blocked by an active transaction.
        
        Args:
            ref_id: Reference ID to check
            
        Returns:
            (is_blocked, transaction_id) tuple
        """
        with self._lock:
            if ref_id in self._blocked_refs:
                transaction_id = self._blocked_refs[ref_id]
                if transaction_id in self._active_transactions:
                    return True, transaction_id
                else:
                    # Cleanup stale entry
                    del self._blocked_refs[ref_id]
            
            return False, None
    
    def get_transaction_snapshot(self, transaction_id: str) -> Optional[DecisionSnapshot]:
        """Get snapshot for active transaction"""
        with self._lock:
            transaction = self._active_transactions.get(transaction_id)
            return transaction.snapshot if transaction else None
    
    def get_active_transaction_count(self) -> int:
        """Get count of active transactions"""
        with self._lock:
            return len(self._active_transactions)
    
    def get_violation_stats(self) -> Dict[str, int]:
        """Get violation and race detection statistics"""
        with self._lock:
            return {
                "total_violations": self._violation_count,
                "race_detections": self._race_detection_count,
                "active_transactions": len(self._active_transactions),
                "completed_transactions": len(self._completed_transactions)
            }
    
    def cleanup_expired_transactions(self, max_age_seconds: float = 300) -> int:
        """
        Clean up expired transactions older than max_age_seconds.
        
        Returns:
            Number of transactions cleaned up
        """
        current_time = time.time()
        cleaned_count = 0
        
        with self._lock:
            expired_tx_ids = []
            
            for tx_id, transaction in self._active_transactions.items():
                age = current_time - transaction.start_time
                if age > max_age_seconds:
                    expired_tx_ids.append(tx_id)
            
            for tx_id in expired_tx_ids:
                logger.warning(f"Cleaning up expired transaction {tx_id}")
                self.abort_decision(tx_id, f"Transaction expired after {max_age_seconds} seconds")
                cleaned_count += 1
        
        return cleaned_count
    
    def _generate_transaction_id(self) -> str:
        """Generate unique transaction ID"""
        self._transaction_counter += 1
        timestamp = int(time.time() * 1000000)  # microseconds
        return f"tx_{timestamp}_{self._transaction_counter}"
    
    def _create_snapshot(self, planner_state: Any, voi_context: Dict[str, Any]) -> DecisionSnapshot:
        """Create immutable snapshot of current decision state"""
        # Extract refs from working memory
        ref_ids = set()
        calibrator_map_ids = {}
        
        if hasattr(planner_state, 'working_memory'):
            for path, node in planner_state.working_memory.items():
                if hasattr(node, 'id'):  # It's a ref
                    ref_id = node.id
                    ref_ids.add(ref_id)
                    
                    # Capture calibrator mapping if available
                    if hasattr(node, 'calib_map_id'):
                        calibrator_map_ids[ref_id] = node.calib_map_id
                    else:
                        # Default calibrator mapping
                        calibrator_map_ids[ref_id] = "default"
        
        # Compute hashes for immutability verification
        belief_sha = self._compute_belief_sha(planner_state)
        working_memory_sha = self._compute_working_memory_sha(planner_state)
        
        # Extract lambda and alpha from context
        lambda_value = voi_context.get('lambda', 1.0)
        alpha_value = voi_context.get('alpha', 0.0)
        timestep = getattr(planner_state, 'timestep', 0)
        
        return DecisionSnapshot(
            belief_sha=belief_sha,
            lambda_value=lambda_value,
            alpha_value=alpha_value,
            ref_ids=ref_ids,
            calibrator_map_ids=calibrator_map_ids,
            timestep=timestep,
            creation_time=time.time(),
            working_memory_sha=working_memory_sha
        )
    
    def _compute_belief_sha(self, planner_state: Any) -> str:
        """Compute SHA hash of belief state for immutability check"""
        # Extract key belief state components
        state_data = {
            'timestep': getattr(planner_state, 'timestep', 0),
            'current_tokens': getattr(planner_state, 'current_tokens', 0),
            'decision_critical_paths': sorted(getattr(planner_state, 'decision_critical_paths', set()))
        }
        
        # Include working memory structure (but not full content to avoid size issues)
        if hasattr(planner_state, 'working_memory'):
            state_data['working_memory_keys'] = sorted(planner_state.working_memory.keys())
        
        state_str = str(sorted(state_data.items()))
        return hashlib.sha256(state_str.encode('utf-8')).hexdigest()[:16]
    
    def _compute_working_memory_sha(self, planner_state: Any) -> str:
        """Compute SHA hash of working memory for immutability check"""
        if not hasattr(planner_state, 'working_memory'):
            return "empty"
        
        # Create deterministic representation of working memory
        memory_items = []
        for path, node in sorted(planner_state.working_memory.items()):
            # Include node type and key attributes
            node_repr = {
                'path': path,
                'type': type(node).__name__,
                'id': getattr(node, 'id', None),
                'summary': str(getattr(node, 'summary', '')),
                'wit': getattr(node, 'wit', None)
            }
            memory_items.append(str(sorted(node_repr.items())))
        
        memory_str = str(sorted(memory_items))
        return hashlib.sha256(memory_str.encode('utf-8')).hexdigest()[:16]
    
    def _cleanup_transaction(self, transaction_id: str) -> None:
        """Clean up blocked refs for completed transaction"""
        if transaction_id in self._active_transactions:
            transaction = self._active_transactions[transaction_id]
            
            # Remove blocked refs
            refs_to_unblock = []
            for ref_id, tx_id in self._blocked_refs.items():
                if tx_id == transaction_id:
                    refs_to_unblock.append(ref_id)
            
            for ref_id in refs_to_unblock:
                del self._blocked_refs[ref_id]

class DecisionTransactionRaceError(Exception):
    """Raised when race condition is detected in decision transaction"""
    pass

# Global transaction manager instance
_global_transaction_manager: Optional[DecisionTransactionManager] = None

def get_transaction_manager(enable_strict_mode: bool = True) -> DecisionTransactionManager:
    """Get global decision transaction manager"""
    global _global_transaction_manager
    if _global_transaction_manager is None:
        _global_transaction_manager = DecisionTransactionManager(enable_strict_mode)
    return _global_transaction_manager

def reset_transaction_manager() -> None:
    """Reset global transaction manager (for testing)"""
    global _global_transaction_manager
    _global_transaction_manager = None

# Utility functions for integration with existing CRM code

def begin_decision_transaction(planner_state: Any, voi_context: Dict[str, Any]) -> str:
    """Begin decision transaction - use this before Q-score calculations"""
    return get_transaction_manager().begin_decision(planner_state, voi_context)

def verify_decision_integrity(transaction_id: str, planner_state: Any) -> bool:
    """Verify decision integrity - use this before action commit"""
    return get_transaction_manager().verify_snapshot_integrity(transaction_id, planner_state)

def commit_decision_transaction(transaction_id: str, final_state: Any) -> bool:
    """Commit decision transaction - use this after successful action"""
    return get_transaction_manager().commit_decision(transaction_id, final_state)

def abort_decision_transaction(transaction_id: str, reason: str) -> bool:
    """Abort decision transaction - use this on failure or violation"""
    return get_transaction_manager().abort_decision(transaction_id, reason)

def check_ref_write_allowed(ref_id: str) -> Tuple[bool, Optional[str]]:
    """Check if ref write is allowed (not blocked by active transaction)"""
    is_blocked, tx_id = get_transaction_manager().is_ref_blocked(ref_id)
    return not is_blocked, tx_id

def get_decision_transaction_stats() -> Dict[str, Any]:
    """Get transaction statistics for monitoring"""
    manager = get_transaction_manager()
    return {
        "violation_stats": manager.get_violation_stats(),
        "active_transactions": manager.get_active_transaction_count()
    }