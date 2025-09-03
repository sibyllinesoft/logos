"""
Unified Telemetry System for CRM Actions
As specified in TODO.md A6: Telemetry merge into unified ledger

V9 Enhancement: Integrated with freeze & provenance system for build_id tracking

Captures all CRM operations in a single structured format:
{ts, game, action, ΔM, cost_ms, VOI, outcome, guard, rollback, build_id}

Integration Points:
- Games harness (6 games: Mastermind, Battleship, Logic-Grid, Event-Log, Gridworld, Crafting)
- CRM planner with VOI-MCTS
- Cost calculation system (ΔM calibration)
- Safety/guard system
- Freeze & provenance system (V9 build_id tracking)
- Existing telemetry infrastructure
"""

import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Union
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from enum import Enum

# CRM Action Types
class CRMActionType(Enum):
    COLLAPSE = "collapse"
    EXPAND = "expand"
    QUERY = "query"
    CREATE_INDEX = "create-index"
    GC_MARK = "gc-mark"
    GC_SWEEP = "gc-sweep"
    FORCED_EXPAND = "forced-expand"  # For rank-flip triggered expands

# Game Types
class GameType(Enum):
    MASTERMIND = "mastermind"
    BATTLESHIP = "battleship"
    LOGIC_GRID = "logic_grid"
    EVENT_LOG = "event_log"
    GRIDWORLD = "gridworld"
    CRAFTING = "crafting"

# Action Outcomes
class ActionOutcome(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    ROLLBACK = "rollback"
    GUARD_BLOCKED = "guard_blocked"

@dataclass
class CRMActionRecord:
    """
    Unified CRM action record with exact fields as specified in TODO.md A6:
    {ts, game, action, ΔM, cost_ms, VOI, outcome, guard, rollback}
    
    V9 Enhancement: Added build_id field for freeze & provenance tracking
    """
    ts: float                           # Timestamp (Unix epoch)
    game: str                          # Game type (mastermind, battleship, etc.)
    action: str                        # CRM action (collapse, expand, query, etc.)
    delta_m: float                     # ΔM values from calibrated cost system (8k context units)
    cost_ms: float                     # Operation cost in milliseconds
    voi: Optional[float]               # VOI calculation from planner integration
    outcome: str                       # Outcome (success, failure, rollback, guard_blocked)
    guard: Optional[str]               # Guard status from Blackwell dominance system
    rollback: Optional[str]            # Rollback information from safety system
    
    # V9 Freeze & Provenance: build_id as per TODO.md requirements
    build_id: Optional[str] = None     # Build ID from freeze provenance system
    
    # Additional context fields (not in core spec but useful for analysis)
    ref_id: Optional[str] = None       # Reference ID for expand/collapse operations
    token_pressure: Optional[float] = None  # Token pressure at time of action
    session_id: Optional[str] = None   # Session identifier for correlation
    trace_id: Optional[str] = None     # Trace ID for distributed tracing
    
    # V9 Hardening: Rank-flip sentry metrics
    rank_flip_detected: Optional[bool] = None  # Whether action rank changed between decision steps
    decision_instability_score: Optional[float] = None  # Measure of decision instability
    forced_by_rank_flip: Optional[bool] = None  # Whether this expand was forced by rank flip detection
    pre_action_rank: Optional[int] = None  # Action rank before potential rank flip
    post_action_rank: Optional[int] = None  # Action rank after potential rank flip
    
    # Allow arbitrary additional fields for context
    additional_context: Optional[Dict[str, Any]] = None

    def to_jsonl_record(self) -> Dict[str, Any]:
        """Convert to JSONL record format with exact field names from spec (V9: includes build_id)"""
        record = {
            "ts": self.ts,
            "game": self.game,
            "action": self.action,
            "ΔM": self.delta_m,
            "cost_ms": self.cost_ms,
            "VOI": self.voi,
            "outcome": self.outcome,
            "guard": self.guard,
            "rollback": self.rollback,
            "build_id": self.build_id  # V9 Enhancement: build_id for provenance tracking
        }
        
        # Add additional context fields if present
        if self.additional_context:
            record.update(self.additional_context)
        
        # Remove None values for cleaner logs
        return {k: v for k, v in record.items() if v is not None}

class UnifiedTelemetryLogger:
    """
    Unified telemetry logger that appends to one ledger: artifacts/metrics/crm_actions.jsonl
    
    As specified in TODO.md A6:
    - Append to ONE ledger: artifacts/metrics/crm_actions.jsonl
    - Do NOT create per-game ledgers
    - Capture all CRM operations: collapse, expand, query, create-index, gc-mark, gc-sweep
    
    V9 Enhancement: Integrated with freeze & provenance system for build_id tracking
    """
    
    def __init__(self, ledger_path: str = "artifacts/metrics/crm_actions.jsonl"):
        self.ledger_path = Path(ledger_path)
        self._lock = threading.Lock()
        self._session_id = self._generate_session_id()
        self._ensure_ledger_exists()
        
        # V9 Enhancement: Connect to freeze provenance tracker for build_id
        self._build_id_cache = None
        self._last_build_id_check = 0
        
        print(f"UnifiedTelemetryLogger initialized (V9 Enhanced)")
        print(f"  Ledger path: {self.ledger_path.absolute()}")
        print(f"  Session ID: {self._session_id}")
        print(f"  Build ID tracking: enabled")
    
    def _generate_session_id(self) -> str:
        """Generate unique session identifier"""
        import uuid
        return str(uuid.uuid4())[:8]
    
    def _ensure_ledger_exists(self) -> None:
        """Ensure ledger directory exists"""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create ledger file if it doesn't exist
        if not self.ledger_path.exists():
            with open(self.ledger_path, 'w') as f:
                pass  # Create empty file
    
    def _get_current_build_id(self) -> Optional[str]:
        """Get current build ID from freeze provenance tracker (cached for performance)"""
        current_time = time.time()
        
        # Cache build_id for 60 seconds to avoid repeated lookups
        if (self._build_id_cache is None or 
            current_time - self._last_build_id_check > 60):
            
            try:
                # Lazy import to avoid circular dependencies
                from .freeze_provenance import get_freeze_tracker
                tracker = get_freeze_tracker()
                self._build_id_cache = tracker.get_current_build_id()
                self._last_build_id_check = current_time
            except ImportError:
                # Fallback if freeze provenance not available
                self._build_id_cache = None
                
        return self._build_id_cache
    
    def log_crm_action(self, 
                      game: Union[GameType, str],
                      action: Union[CRMActionType, str], 
                      delta_m: float,
                      cost_ms: float,
                      outcome: Union[ActionOutcome, str],
                      voi: Optional[float] = None,
                      guard: Optional[str] = None,
                      rollback: Optional[str] = None,
                      **additional_context) -> None:
        """
        Log a CRM action to the unified ledger.
        
        Args:
            game: Game type (mastermind, battleship, etc.)
            action: CRM action type (collapse, expand, etc.)
            delta_m: ΔM value from calibrated cost system (8k context units)
            cost_ms: Operation cost in milliseconds
            outcome: Action outcome (success, failure, etc.)
            voi: VOI calculation from planner integration
            guard: Guard status from Blackwell dominance system
            rollback: Rollback information from safety system
            **additional_context: Additional context for correlation
        """
        # Normalize enum values to strings
        game_str = game.value if isinstance(game, GameType) else str(game)
        action_str = action.value if isinstance(action, CRMActionType) else str(action)
        outcome_str = outcome.value if isinstance(outcome, ActionOutcome) else str(outcome)
        
        # Separate known fields from additional context
        known_fields = {
            'ref_id', 'token_pressure', 'trace_id'
        }
        
        known_context = {}
        extra_context = {}
        
        for key, value in additional_context.items():
            if key in known_fields:
                known_context[key] = value
            else:
                extra_context[key] = value
        
        # Create record with build_id from freeze provenance system
        record = CRMActionRecord(
            ts=time.time(),
            game=game_str,
            action=action_str,
            delta_m=delta_m,
            cost_ms=cost_ms,
            voi=voi,
            outcome=outcome_str,
            guard=guard,
            rollback=rollback,
            build_id=self._get_current_build_id(),  # V9 Enhancement: automatic build_id
            session_id=self._session_id,
            additional_context=extra_context if extra_context else None,
            **known_context
        )
        
        # Write to ledger (thread-safe)
        self._append_to_ledger(record)
    
    def _append_to_ledger(self, record: CRMActionRecord) -> None:
        """Append record to unified ledger file"""
        with self._lock:
            try:
                jsonl_record = record.to_jsonl_record()
                json_line = json.dumps(jsonl_record, separators=(',', ':'))
                
                with open(self.ledger_path, 'a') as f:
                    f.write(json_line + '\n')
                    f.flush()  # Ensure immediate write for real-time analysis
                    
            except Exception as e:
                print(f"Failed to write to telemetry ledger: {e}")
                # Don't raise exception to avoid disrupting main execution
    
    @contextmanager 
    def timed_crm_operation(self,
                           game: Union[GameType, str],
                           action: Union[CRMActionType, str],
                           delta_m: float,
                           voi: Optional[float] = None,
                           **context):
        """
        Context manager for timing CRM operations and automatically logging results.
        
        Usage:
            with logger.timed_crm_operation(GameType.MASTERMIND, CRMActionType.COLLAPSE, -0.5):
                # perform collapse operation
                result = do_collapse()
        """
        start_time = time.time()
        guard_status = None
        rollback_info = None
        
        try:
            # Yield control to caller
            yield
            
            # Operation completed successfully
            end_time = time.time()
            cost_ms = (end_time - start_time) * 1000
            
            self.log_crm_action(
                game=game,
                action=action,
                delta_m=delta_m,
                cost_ms=cost_ms,
                voi=voi,
                outcome=ActionOutcome.SUCCESS,
                guard=guard_status,
                rollback=rollback_info,
                **context
            )
            
        except Exception as e:
            # Operation failed
            end_time = time.time()
            cost_ms = (end_time - start_time) * 1000
            
            # Determine failure type
            if "guard" in str(e).lower() or "dominance" in str(e).lower():
                outcome = ActionOutcome.GUARD_BLOCKED
                guard_status = str(e)
            elif "rollback" in str(e).lower():
                outcome = ActionOutcome.ROLLBACK
                rollback_info = str(e)
            else:
                outcome = ActionOutcome.FAILURE
            
            self.log_crm_action(
                game=game,
                action=action,
                delta_m=delta_m,
                cost_ms=cost_ms,
                voi=voi,
                outcome=outcome,
                guard=guard_status,
                rollback=rollback_info,
                error=str(e),
                **context
            )
            
            # Re-raise to preserve exception flow
            raise
    
    def get_ledger_stats(self) -> Dict[str, Any]:
        """Get statistics about the unified ledger"""
        if not self.ledger_path.exists():
            return {"total_records": 0, "file_exists": False}
        
        stats = {
            "file_exists": True,
            "file_size_bytes": self.ledger_path.stat().st_size,
            "total_records": 0,
            "actions_by_type": {},
            "games_by_type": {},
            "outcomes_by_type": {},
            "session_id": self._session_id
        }
        
        try:
            with open(self.ledger_path, 'r') as f:
                for line in f:
                    if line.strip():
                        stats["total_records"] += 1
                        try:
                            record = json.loads(line)
                            
                            # Count by action type
                            action = record.get("action", "unknown")
                            stats["actions_by_type"][action] = stats["actions_by_type"].get(action, 0) + 1
                            
                            # Count by game type
                            game = record.get("game", "unknown")
                            stats["games_by_type"][game] = stats["games_by_type"].get(game, 0) + 1
                            
                            # Count by outcome type
                            outcome = record.get("outcome", "unknown")
                            stats["outcomes_by_type"][outcome] = stats["outcomes_by_type"].get(outcome, 0) + 1
                            
                        except json.JSONDecodeError:
                            pass  # Skip malformed lines
                            
        except Exception as e:
            stats["read_error"] = str(e)
        
        return stats
    
    def flush(self) -> None:
        """Flush any pending writes to disk"""
        # For append mode with immediate flush, no additional action needed
        pass


# Global logger instance
_global_logger: Optional[UnifiedTelemetryLogger] = None

def get_unified_logger(ledger_path: str = "artifacts/metrics/crm_actions.jsonl") -> UnifiedTelemetryLogger:
    """Get or create the global unified telemetry logger"""
    global _global_logger
    
    if _global_logger is None:
        _global_logger = UnifiedTelemetryLogger(ledger_path)
    
    return _global_logger

def configure_unified_logger(ledger_path: str) -> UnifiedTelemetryLogger:
    """Configure the global unified telemetry logger with custom path"""
    global _global_logger
    
    _global_logger = UnifiedTelemetryLogger(ledger_path)
    return _global_logger

# Convenience functions for common CRM operations
def log_collapse_action(game: Union[GameType, str], 
                       delta_m: float, 
                       cost_ms: float, 
                       outcome: Union[ActionOutcome, str],
                       **kwargs) -> None:
    """Log a collapse action"""
    get_unified_logger().log_crm_action(
        game=game, 
        action=CRMActionType.COLLAPSE, 
        delta_m=delta_m, 
        cost_ms=cost_ms, 
        outcome=outcome,
        **kwargs
    )

def log_expand_action(game: Union[GameType, str], 
                     delta_m: float, 
                     cost_ms: float, 
                     outcome: Union[ActionOutcome, str],
                     **kwargs) -> None:
    """Log an expand action"""
    get_unified_logger().log_crm_action(
        game=game, 
        action=CRMActionType.EXPAND, 
        delta_m=delta_m, 
        cost_ms=cost_ms, 
        outcome=outcome,
        **kwargs
    )

def log_query_action(game: Union[GameType, str], 
                    delta_m: float, 
                    cost_ms: float, 
                    outcome: Union[ActionOutcome, str],
                    **kwargs) -> None:
    """Log a query action"""
    get_unified_logger().log_crm_action(
        game=game, 
        action=CRMActionType.QUERY, 
        delta_m=delta_m, 
        cost_ms=cost_ms, 
        outcome=outcome,
        **kwargs
    )

def log_gc_action(game: Union[GameType, str], 
                 action_type: Union[CRMActionType, str],
                 delta_m: float, 
                 cost_ms: float, 
                 outcome: Union[ActionOutcome, str],
                 **kwargs) -> None:
    """Log a garbage collection action (gc-mark or gc-sweep)"""
    get_unified_logger().log_crm_action(
        game=game, 
        action=action_type, 
        delta_m=delta_m, 
        cost_ms=cost_ms, 
        outcome=outcome,
        **kwargs
    )

def log_index_action(game: Union[GameType, str], 
                    delta_m: float, 
                    cost_ms: float, 
                    outcome: Union[ActionOutcome, str],
                    **kwargs) -> None:
    """Log an index creation action"""
    get_unified_logger().log_crm_action(
        game=game, 
        action=CRMActionType.CREATE_INDEX, 
        delta_m=delta_m, 
        cost_ms=cost_ms, 
        outcome=outcome,
        **kwargs
    )

# V9 Hardening: Rank-flip sentry logging functions
def log_rank_flip_detection(game: Union[GameType, str],
                           action: Union[CRMActionType, str],
                           pre_rank: int,
                           post_rank: int,
                           instability_score: float,
                           forced_expand: bool = False,
                           **kwargs) -> None:
    """
    Log rank-flip detection for V10 meta-policy learning.
    
    Args:
        game: Game type where rank flip was detected
        action: Action type being evaluated
        pre_rank: Action rank before rank flip
        post_rank: Action rank after rank flip  
        instability_score: Decision instability score (0-1)
        forced_expand: Whether this triggered a forced expand
        **kwargs: Additional context
    """
    get_unified_logger().log_crm_action(
        game=game,
        action=action,
        delta_m=kwargs.get('delta_m', 0.0),
        cost_ms=kwargs.get('cost_ms', 0.0),
        outcome=ActionOutcome.SUCCESS if not forced_expand else ActionOutcome.GUARD_BLOCKED,
        rank_flip_detected=True,
        pre_action_rank=pre_rank,
        post_action_rank=post_rank,
        decision_instability_score=instability_score,
        forced_by_rank_flip=forced_expand,
        **kwargs
    )

def log_forced_expand_action(game: Union[GameType, str],
                            delta_m: float,
                            cost_ms: float,
                            ref_id: str,
                            instability_score: float,
                            **kwargs) -> None:
    """
    Log forced expand action triggered by rank-flip detection.
    
    Args:
        game: Game type 
        delta_m: ΔM cost of forced expand
        cost_ms: Time cost in milliseconds
        ref_id: Reference ID that was force-expanded
        instability_score: Decision instability score that triggered expand
        **kwargs: Additional context
    """
    get_unified_logger().log_crm_action(
        game=game,
        action=CRMActionType.FORCED_EXPAND,
        delta_m=delta_m,
        cost_ms=cost_ms,
        outcome=ActionOutcome.SUCCESS,
        ref_id=ref_id,
        forced_by_rank_flip=True,
        decision_instability_score=instability_score,
        **kwargs
    )

def get_forced_expand_rate(ledger_path: str = "artifacts/metrics/crm_actions.jsonl", 
                          window_hours: int = 24) -> Dict[str, float]:
    """
    Calculate forced expand rate for V10 meta-policy signals.
    
    Args:
        ledger_path: Path to CRM actions ledger
        window_hours: Time window for rate calculation
        
    Returns:
        Dict with forced expand metrics: rate, count, total_actions
    """
    from pathlib import Path
    import json
    import time
    
    ledger = Path(ledger_path)
    if not ledger.exists():
        return {"rate": 0.0, "forced_expands": 0, "total_actions": 0}
    
    cutoff_time = time.time() - (window_hours * 3600)
    forced_expands = 0
    total_actions = 0
    
    try:
        with open(ledger, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        if record.get('ts', 0) >= cutoff_time:
                            total_actions += 1
                            if record.get('forced_by_rank_flip', False) or record.get('action') == 'forced-expand':
                                forced_expands += 1
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return {"rate": 0.0, "forced_expands": 0, "total_actions": 0, "error": "Failed to read ledger"}
    
    rate = forced_expands / max(total_actions, 1)
    
    return {
        "rate": rate,
        "forced_expands": forced_expands,
        "total_actions": total_actions,
        "window_hours": window_hours
    }

# Export main interfaces
__all__ = [
    'UnifiedTelemetryLogger',
    'CRMActionRecord', 
    'CRMActionType',
    'GameType',
    'ActionOutcome',
    'get_unified_logger',
    'configure_unified_logger',
    'log_collapse_action',
    'log_expand_action', 
    'log_query_action',
    'log_gc_action',
    'log_index_action',
    # V9 Hardening: Rank-flip sentry functions
    'log_rank_flip_detection',
    'log_forced_expand_action',
    'get_forced_expand_rate'
]