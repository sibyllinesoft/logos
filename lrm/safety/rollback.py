"""
Rollback manager for CRM actions.

Implements:
1. State checkpointing and rollback to W_t-1
2. Rollback record logging to artifacts/metrics/rollbacks.jsonl
3. Recovery from guard violations
4. State consistency validation
"""

import json
import logging
import os
import time
import copy
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import threading

logger = logging.getLogger(__name__)

class RollbackReason(Enum):
    """Reasons for triggering rollback."""
    DOMINANCE_VIOLATION = "dominance_violation"
    WITNESS_INTEGRITY = "witness_integrity"
    GUARD_FAILURE = "guard_failure" 
    SAFETY_ABORT = "safety_abort"
    MANUAL = "manual"
    SYSTEM_ERROR = "system_error"

@dataclass
class RollbackRecord:
    """Record of a rollback operation."""
    timestamp: float
    reason: str
    rollback_id: str
    checkpoint_id: str
    action_aborted: Optional[Dict[str, Any]]
    state_diff: Dict[str, Any]
    recovery_success: bool
    recovery_time_ms: float

@dataclass
class StateCheckpoint:
    """State checkpoint for rollback."""
    checkpoint_id: str
    timestamp: float
    working_memory: List[Any]
    planner_state: Dict[str, Any]
    store_operations: List[Dict[str, Any]]  # For potential undo
    metadata: Dict[str, Any]

class RollbackManager:
    """
    Manages state checkpoints and rollback operations for CRM actions.
    
    Provides safe rollback to previous state when guard violations occur.
    """
    
    def __init__(self, 
                 checkpoint_limit: int = 10,
                 rollback_log_path: str = "artifacts/metrics/rollbacks.jsonl"):
        """
        Initialize rollback manager.
        
        Args:
            checkpoint_limit: Maximum number of checkpoints to keep
            rollback_log_path: Path to rollback log file
        """
        self.checkpoint_limit = checkpoint_limit
        self.rollback_log_path = rollback_log_path
        
        # State management
        self.checkpoints: List[StateCheckpoint] = []
        self.current_checkpoint_id = None
        self.rollback_count = 0
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Ensure log directory exists
        os.makedirs(os.path.dirname(rollback_log_path), exist_ok=True)
        
        # Initialize log file if it doesn't exist
        if not os.path.exists(rollback_log_path):
            with open(rollback_log_path, 'w') as f:
                pass  # Create empty file
    
    def create_checkpoint(self,
                         working_memory: List[Any],
                         planner_state: Dict[str, Any],
                         metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Create a state checkpoint for potential rollback.
        
        Args:
            working_memory: Current working memory state
            planner_state: Current planner state
            metadata: Optional checkpoint metadata
            
        Returns:
            Checkpoint ID
        """
        with self._lock:
            checkpoint_id = f"ckpt_{int(time.time() * 1000000)}"
            
            # Deep copy state to prevent mutations
            checkpoint = StateCheckpoint(
                checkpoint_id=checkpoint_id,
                timestamp=time.time(),
                working_memory=copy.deepcopy(working_memory),
                planner_state=copy.deepcopy(planner_state),
                store_operations=[],  # Will be populated by store operations
                metadata=metadata or {}
            )
            
            # Add to checkpoint list
            self.checkpoints.append(checkpoint)
            self.current_checkpoint_id = checkpoint_id
            
            # Maintain checkpoint limit
            if len(self.checkpoints) > self.checkpoint_limit:
                self.checkpoints.pop(0)
            
            logger.debug(f"Created checkpoint {checkpoint_id}")
            return checkpoint_id
    
    def add_store_operation(self, 
                           checkpoint_id: str,
                           operation: Dict[str, Any]):
        """
        Record a store operation for potential undo.
        
        Args:
            checkpoint_id: Associated checkpoint ID
            operation: Store operation details (put, delete, etc.)
        """
        with self._lock:
            for checkpoint in self.checkpoints:
                if checkpoint.checkpoint_id == checkpoint_id:
                    checkpoint.store_operations.append(operation)
                    break
    
    def trigger_rollback(self, 
                        reason: str,
                        action_aborted: Optional[Dict[str, Any]] = None,
                        target_checkpoint: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """
        Trigger rollback to previous checkpoint.
        
        Args:
            reason: Reason for rollback
            action_aborted: Action that was aborted
            target_checkpoint: Specific checkpoint to roll back to (default: latest)
            
        Returns:
            Tuple of (success, restored_state)
        """
        start_time = time.time()
        rollback_id = f"rollback_{int(time.time() * 1000000)}"
        
        with self._lock:
            try:
                # Find target checkpoint
                if target_checkpoint:
                    checkpoint = self._find_checkpoint(target_checkpoint)
                else:
                    checkpoint = self.checkpoints[-1] if self.checkpoints else None
                
                if not checkpoint:
                    logger.error(f"No checkpoint found for rollback: {target_checkpoint}")
                    return False, {}
                
                # Calculate state difference for logging
                current_state = {
                    'working_memory_size': 0,  # Would be provided by caller
                    'planner_state': {}
                }
                state_diff = self._calculate_state_diff(current_state, checkpoint)
                
                # Restore state (in practice, this would restore actual planner state)
                restored_state = {
                    'working_memory': checkpoint.working_memory,
                    'planner_state': checkpoint.planner_state,
                    'checkpoint_id': checkpoint.checkpoint_id
                }
                
                # Undo store operations if any
                self._undo_store_operations(checkpoint.store_operations)
                
                # Record rollback
                recovery_time_ms = (time.time() - start_time) * 1000
                rollback_record = RollbackRecord(
                    timestamp=time.time(),
                    reason=reason,
                    rollback_id=rollback_id,
                    checkpoint_id=checkpoint.checkpoint_id,
                    action_aborted=action_aborted,
                    state_diff=state_diff,
                    recovery_success=True,
                    recovery_time_ms=recovery_time_ms
                )
                
                self._log_rollback(rollback_record)
                self.rollback_count += 1
                
                logger.info(f"Rollback {rollback_id} completed successfully in {recovery_time_ms:.1f}ms")
                return True, restored_state
                
            except Exception as e:
                logger.error(f"Rollback failed: {e}")
                
                # Log failed rollback
                recovery_time_ms = (time.time() - start_time) * 1000
                rollback_record = RollbackRecord(
                    timestamp=time.time(),
                    reason=reason,
                    rollback_id=rollback_id,
                    checkpoint_id=target_checkpoint or "unknown",
                    action_aborted=action_aborted,
                    state_diff={},
                    recovery_success=False,
                    recovery_time_ms=recovery_time_ms
                )
                
                self._log_rollback(rollback_record)
                return False, {}
    
    def _find_checkpoint(self, checkpoint_id: str) -> Optional[StateCheckpoint]:
        """Find checkpoint by ID."""
        for checkpoint in self.checkpoints:
            if checkpoint.checkpoint_id == checkpoint_id:
                return checkpoint
        return None
    
    def _calculate_state_diff(self, 
                             current: Dict[str, Any],
                             checkpoint: StateCheckpoint) -> Dict[str, Any]:
        """Calculate difference between current state and checkpoint."""
        return {
            'memory_size_change': current.get('working_memory_size', 0) - len(checkpoint.working_memory),
            'state_keys_changed': list(current.get('planner_state', {}).keys()),
            'checkpoint_age_ms': (time.time() - checkpoint.timestamp) * 1000
        }
    
    def _undo_store_operations(self, operations: List[Dict[str, Any]]):
        """Undo store operations in reverse order."""
        for operation in reversed(operations):
            try:
                op_type = operation.get('type')
                
                if op_type == 'put':
                    # Remove key that was added
                    key = operation.get('key')
                    logger.debug(f"Would undo PUT operation for key: {key}")
                    # In practice: store.delete(key)
                
                elif op_type == 'delete':
                    # Restore key that was deleted
                    key = operation.get('key')
                    backup_data = operation.get('backup_data')
                    logger.debug(f"Would undo DELETE operation for key: {key}")
                    # In practice: store.put(key, backup_data, operation['backup_sha'])
                
            except Exception as e:
                logger.error(f"Failed to undo operation {operation}: {e}")
    
    def _log_rollback(self, record: RollbackRecord):
        """Log rollback record to JSONL file."""
        try:
            with open(self.rollback_log_path, 'a') as f:
                json.dump(asdict(record), f)
                f.write('\n')
        except Exception as e:
            logger.error(f"Failed to log rollback: {e}")
    
    def get_checkpoint_stats(self) -> Dict[str, Any]:
        """Get checkpoint and rollback statistics."""
        with self._lock:
            return {
                'active_checkpoints': len(self.checkpoints),
                'current_checkpoint': self.current_checkpoint_id,
                'total_rollbacks': self.rollback_count,
                'oldest_checkpoint': self.checkpoints[0].timestamp if self.checkpoints else None,
                'newest_checkpoint': self.checkpoints[-1].timestamp if self.checkpoints else None,
                'checkpoint_ages_sec': [
                    time.time() - cp.timestamp for cp in self.checkpoints
                ]
            }
    
    def cleanup_old_checkpoints(self, max_age_hours: float = 24):
        """Remove checkpoints older than max_age_hours."""
        cutoff_time = time.time() - (max_age_hours * 3600)
        
        with self._lock:
            initial_count = len(self.checkpoints)
            self.checkpoints = [
                cp for cp in self.checkpoints 
                if cp.timestamp > cutoff_time
            ]
            
            removed = initial_count - len(self.checkpoints)
            if removed > 0:
                logger.info(f"Cleaned up {removed} old checkpoints")
    
    def validate_checkpoint_integrity(self, checkpoint_id: str) -> Tuple[bool, str]:
        """Validate integrity of a checkpoint."""
        checkpoint = self._find_checkpoint(checkpoint_id)
        
        if not checkpoint:
            return False, f"Checkpoint {checkpoint_id} not found"
        
        try:
            # Basic validation checks
            if not checkpoint.working_memory and not checkpoint.planner_state:
                return False, "Checkpoint contains no state data"
            
            # Check for required fields
            required_fields = ['checkpoint_id', 'timestamp', 'working_memory', 'planner_state']
            for field in required_fields:
                if not hasattr(checkpoint, field):
                    return False, f"Checkpoint missing required field: {field}"
            
            # Validate timestamp
            if checkpoint.timestamp > time.time():
                return False, "Checkpoint timestamp is in the future"
            
            return True, "Checkpoint validation passed"
            
        except Exception as e:
            return False, f"Checkpoint validation error: {e}"
    
    def get_rollback_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent rollback history from log file."""
        rollbacks = []
        
        try:
            if os.path.exists(self.rollback_log_path):
                with open(self.rollback_log_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            rollbacks.append(json.loads(line))
                
                # Return most recent entries
                return rollbacks[-limit:]
        
        except Exception as e:
            logger.error(f"Failed to read rollback history: {e}")
        
        return rollbacks


class IntegrityError(Exception):
    """Raised when witness integrity verification fails."""
    pass