"""
V9 Enhancement Step 1: Audit Trail System
Implementation of comprehensive audit trail for all system changes with freeze & provenance integration.

This system tracks all changes to the A1 system state and ensures complete auditability
while maintaining zero impact on live operations per TODO.md requirements.
"""

import json
import time
import threading
import hashlib
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from enum import Enum

from .freeze_provenance import get_freeze_tracker


class AuditEventType(Enum):
    """Types of events tracked in audit trail"""
    SYSTEM_FREEZE = "system_freeze"
    PARAMETER_CHANGE = "parameter_change"
    CONFIG_UPDATE = "config_update"
    DEPLOYMENT = "deployment"
    ROLLBACK = "rollback"
    VALIDATION_FAILURE = "validation_failure"
    SLO_VIOLATION = "slo_violation"
    DOMINANCE_VIOLATION = "dominance_violation"
    EPISODE_START = "episode_start"
    EPISODE_END = "episode_end"
    EMERGENCY_STOP = "emergency_stop"
    INTEGRITY_CHECK = "integrity_check"


class AuditSeverity(Enum):
    """Severity levels for audit events"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditEvent:
    """Individual audit trail event"""
    event_id: str                      # Unique event identifier
    timestamp: float                   # Unix timestamp
    datetime_iso: str                  # ISO format datetime
    event_type: str                    # Event type from AuditEventType
    severity: str                      # Severity from AuditSeverity
    
    # Core event data
    title: str                         # Brief event title
    description: str                   # Detailed event description
    component: str                     # System component affected
    
    # Provenance and context
    build_id: Optional[str] = None     # Build ID from freeze provenance
    session_id: Optional[str] = None   # Session identifier
    user: Optional[str] = None         # User who triggered event
    hostname: Optional[str] = None     # System hostname
    
    # System state context
    before_state: Optional[Dict[str, Any]] = None    # State before change
    after_state: Optional[Dict[str, Any]] = None     # State after change
    validation_result: Optional[Dict[str, Any]] = None  # Validation results
    
    # Impact assessment
    a1_impact: bool = False            # Whether this affects live A1
    slo_impact: bool = False           # Whether this affects SLOs
    dominance_impact: bool = False     # Whether this affects dominance=0
    
    # Additional metadata
    tags: Optional[List[str]] = None   # Event tags for categorization
    correlation_id: Optional[str] = None  # For correlating related events
    additional_context: Optional[Dict[str, Any]] = None  # Extra context


class AuditTrailManager:
    """
    Comprehensive audit trail manager for V9 enhancement.
    
    Tracks all system changes with complete provenance and ensures
    full auditability while maintaining A1 live operation compatibility.
    """
    
    def __init__(self, 
                 audit_log_path: str = "artifacts/audit/audit_trail.jsonl",
                 critical_log_path: str = "artifacts/audit/critical_events.jsonl"):
        
        self.audit_log_path = Path(audit_log_path)
        self.critical_log_path = Path(critical_log_path)
        self._lock = threading.Lock()
        self._event_counter = 0
        
        self._ensure_logs_exist()
        
        # Track session info
        self._session_id = self._generate_session_id()
        self._hostname = os.uname().nodename if hasattr(os, 'uname') else 'unknown'
        self._user = os.getenv('USER', 'unknown')
        
        print(f"AuditTrailManager initialized")
        print(f"  Audit log: {self.audit_log_path.absolute()}")
        print(f"  Critical log: {self.critical_log_path.absolute()}")
        print(f"  Session: {self._session_id}")
        
        # Log initialization
        self.log_event(
            event_type=AuditEventType.SYSTEM_FREEZE,
            severity=AuditSeverity.INFO,
            title="Audit Trail System Initialized",
            description="V9 audit trail system started for freeze & provenance tracking",
            component="audit_trail"
        )
    
    def _generate_session_id(self) -> str:
        """Generate unique session identifier"""
        import uuid
        return f"audit-{int(time.time())}-{str(uuid.uuid4())[:8]}"
    
    def _ensure_logs_exist(self) -> None:
        """Ensure audit log directories and files exist."""
        for log_path in [self.audit_log_path, self.critical_log_path]:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if not log_path.exists():
                with open(log_path, 'w') as f:
                    pass  # Create empty file
    
    def _get_current_build_id(self) -> Optional[str]:
        """Get current build ID from freeze provenance tracker."""
        try:
            tracker = get_freeze_tracker()
            return tracker.get_current_build_id()
        except Exception:
            return None
    
    def log_event(self,
                  event_type: Union[AuditEventType, str],
                  severity: Union[AuditSeverity, str],
                  title: str,
                  description: str,
                  component: str,
                  before_state: Optional[Dict[str, Any]] = None,
                  after_state: Optional[Dict[str, Any]] = None,
                  validation_result: Optional[Dict[str, Any]] = None,
                  a1_impact: bool = False,
                  slo_impact: bool = False,
                  dominance_impact: bool = False,
                  tags: Optional[List[str]] = None,
                  correlation_id: Optional[str] = None,
                  **additional_context) -> str:
        """
        Log an audit trail event.
        
        Args:
            event_type: Type of event from AuditEventType
            severity: Severity level from AuditSeverity  
            title: Brief event title
            description: Detailed event description
            component: System component affected
            before_state: State before change
            after_state: State after change
            validation_result: Validation results
            a1_impact: Whether this affects live A1
            slo_impact: Whether this affects SLOs
            dominance_impact: Whether this affects dominance=0
            tags: Event tags for categorization
            correlation_id: For correlating related events
            **additional_context: Extra context
            
        Returns:
            Event ID of logged event
        """
        with self._lock:
            self._event_counter += 1
            
            # Generate unique event ID
            timestamp = time.time()
            event_id = f"evt-{int(timestamp)}-{self._event_counter:04d}"
            
            # Normalize enum values
            event_type_str = event_type.value if isinstance(event_type, AuditEventType) else str(event_type)
            severity_str = severity.value if isinstance(severity, AuditSeverity) else str(severity)
            
            # Create audit event
            event = AuditEvent(
                event_id=event_id,
                timestamp=timestamp,
                datetime_iso=datetime.fromtimestamp(timestamp).isoformat(),
                event_type=event_type_str,
                severity=severity_str,
                title=title,
                description=description,
                component=component,
                build_id=self._get_current_build_id(),
                session_id=self._session_id,
                user=self._user,
                hostname=self._hostname,
                before_state=before_state,
                after_state=after_state,
                validation_result=validation_result,
                a1_impact=a1_impact,
                slo_impact=slo_impact,
                dominance_impact=dominance_impact,
                tags=tags,
                correlation_id=correlation_id,
                additional_context=additional_context if additional_context else None
            )
            
            # Log to main audit trail
            self._write_event_to_log(event, self.audit_log_path)
            
            # Also log critical events separately
            if severity in [AuditSeverity.ERROR, AuditSeverity.CRITICAL] or any([a1_impact, slo_impact, dominance_impact]):
                self._write_event_to_log(event, self.critical_log_path)
            
            return event_id
    
    def _write_event_to_log(self, event: AuditEvent, log_path: Path) -> None:
        """Write audit event to specified log file."""
        try:
            event_dict = asdict(event)
            json_line = json.dumps(event_dict, separators=(',', ':'))
            
            with open(log_path, 'a') as f:
                f.write(json_line + '\n')
                f.flush()
                
        except Exception as e:
            print(f"Failed to write audit event to {log_path}: {e}")
    
    def log_system_freeze(self,
                          delta_threshold: float,
                          lambda_penalty: float,
                          snapshot_hash: str,
                          notes: Optional[str] = None) -> str:
        """Log system freeze event with parameter details."""
        return self.log_event(
            event_type=AuditEventType.SYSTEM_FREEZE,
            severity=AuditSeverity.INFO,
            title="System State Frozen for V9",
            description=f"System frozen with δ={delta_threshold}, λ={lambda_penalty}",
            component="freeze_provenance",
            after_state={
                "delta_instability_threshold": delta_threshold,
                "lambda_memory_penalty": lambda_penalty,
                "snapshot_hash": snapshot_hash,
                "notes": notes
            },
            tags=["v9_enhancement", "parameter_freeze", "a1_stability"]
        )
    
    def log_parameter_change(self,
                            parameter_name: str,
                            old_value: Any,
                            new_value: Any,
                            reason: str,
                            approval_required: bool = True) -> str:
        """Log parameter change with approval tracking."""
        return self.log_event(
            event_type=AuditEventType.PARAMETER_CHANGE,
            severity=AuditSeverity.WARNING if approval_required else AuditSeverity.INFO,
            title=f"Parameter Changed: {parameter_name}",
            description=f"Changed {parameter_name} from {old_value} to {new_value}. Reason: {reason}",
            component="configuration",
            before_state={parameter_name: old_value},
            after_state={parameter_name: new_value},
            a1_impact=True,  # Parameter changes potentially impact A1
            tags=["parameter_change", "configuration"],
            approval_required=approval_required,
            change_reason=reason
        )
    
    def log_dominance_violation(self,
                               current_dominance: int,
                               expected_dominance: int = 0,
                               context: Optional[Dict[str, Any]] = None) -> str:
        """Log dominance violation (critical for A1)."""
        return self.log_event(
            event_type=AuditEventType.DOMINANCE_VIOLATION,
            severity=AuditSeverity.CRITICAL,
            title="DOMINANCE VIOLATION DETECTED",
            description=f"Dominance is {current_dominance}, expected {expected_dominance}",
            component="dominance_checker",
            before_state={"dominance": expected_dominance},
            after_state={"dominance": current_dominance},
            a1_impact=True,
            slo_impact=True,
            dominance_impact=True,
            tags=["dominance_violation", "critical", "a1_violation"],
            **context or {}
        )
    
    def log_slo_violation(self,
                         slo_name: str,
                         measured_value: float,
                         threshold: float,
                         context: Optional[Dict[str, Any]] = None) -> str:
        """Log SLO violation."""
        return self.log_event(
            event_type=AuditEventType.SLO_VIOLATION,
            severity=AuditSeverity.ERROR,
            title=f"SLO Violation: {slo_name}",
            description=f"{slo_name} = {measured_value}, threshold = {threshold}",
            component="slo_monitor",
            after_state={
                "slo_name": slo_name,
                "measured_value": measured_value,
                "threshold": threshold
            },
            a1_impact=True,
            slo_impact=True,
            tags=["slo_violation", "performance"],
            **context or {}
        )
    
    def log_episode_lifecycle(self,
                             event_type: str,  # "start" or "end"
                             episode_id: str,
                             game: str,
                             context: Optional[Dict[str, Any]] = None) -> str:
        """Log episode start/end for tracking."""
        return self.log_event(
            event_type=AuditEventType.EPISODE_START if event_type == "start" else AuditEventType.EPISODE_END,
            severity=AuditSeverity.INFO,
            title=f"Episode {event_type.title()}: {episode_id}",
            description=f"Episode {episode_id} ({game}) {event_type}",
            component="episode_manager",
            tags=["episode_lifecycle", game],
            episode_id=episode_id,
            game=game,
            **context or {}
        )
    
    def validate_system_integrity(self) -> Dict[str, Any]:
        """
        Validate system integrity against frozen parameters and log results.
        
        Returns:
            Comprehensive validation results
        """
        try:
            # Get current system state
            tracker = get_freeze_tracker()
            validation = tracker.validate_integrity()
            
            # Determine severity based on validation
            if not validation.get("valid", False):
                severity = AuditSeverity.ERROR
                title = "System Integrity Validation FAILED"
            elif validation.get("changes_detected", []):
                severity = AuditSeverity.WARNING
                title = "System Integrity Validation: Changes Detected"
            else:
                severity = AuditSeverity.INFO
                title = "System Integrity Validation PASSED"
            
            # Log validation results
            event_id = self.log_event(
                event_type=AuditEventType.INTEGRITY_CHECK,
                severity=severity,
                title=title,
                description=f"Integrity check: {len(validation.get('changes_detected', []))} changes detected",
                component="integrity_validator",
                validation_result=validation,
                a1_impact=not validation.get("valid", False),
                tags=["integrity_check", "validation"]
            )
            
            return {
                **validation,
                "audit_event_id": event_id,
                "validation_timestamp": time.time()
            }
            
        except Exception as e:
            self.log_event(
                event_type=AuditEventType.INTEGRITY_CHECK,
                severity=AuditSeverity.ERROR,
                title="Integrity Validation Failed",
                description=f"Failed to validate system integrity: {e}",
                component="integrity_validator",
                tags=["integrity_check", "error"]
            )
            
            return {
                "valid": False,
                "error": str(e),
                "validation_timestamp": time.time()
            }
    
    def get_recent_events(self, 
                         limit: int = 50,
                         severity_filter: Optional[List[str]] = None,
                         component_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get recent audit events with optional filtering."""
        if not self.audit_log_path.exists():
            return []
        
        events = []
        try:
            with open(self.audit_log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            event = json.loads(line)
                            
                            # Apply filters
                            if severity_filter and event.get('severity') not in severity_filter:
                                continue
                            if component_filter and event.get('component') != component_filter:
                                continue
                            
                            events.append(event)
                        except json.JSONDecodeError:
                            continue
        except IOError:
            return []
        
        # Return most recent events first
        return sorted(events, key=lambda x: x.get('timestamp', 0), reverse=True)[:limit]
    
    def get_critical_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent critical events."""
        if not self.critical_log_path.exists():
            return []
        
        events = []
        try:
            with open(self.critical_log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            event = json.loads(line)
                            events.append(event)
                        except json.JSONDecodeError:
                            continue
        except IOError:
            return []
        
        return sorted(events, key=lambda x: x.get('timestamp', 0), reverse=True)[:limit]
    
    def get_audit_statistics(self) -> Dict[str, Any]:
        """Get statistics about audit trail."""
        stats = {
            "audit_log_exists": self.audit_log_path.exists(),
            "critical_log_exists": self.critical_log_path.exists(),
            "total_events": 0,
            "events_by_type": {},
            "events_by_severity": {},
            "events_by_component": {},
            "a1_impact_events": 0,
            "slo_impact_events": 0,
            "dominance_impact_events": 0,
            "session_id": self._session_id
        }
        
        if self.audit_log_path.exists():
            stats["audit_log_size_bytes"] = self.audit_log_path.stat().st_size
            
            try:
                with open(self.audit_log_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            try:
                                event = json.loads(line)
                                stats["total_events"] += 1
                                
                                # Count by type
                                event_type = event.get("event_type", "unknown")
                                stats["events_by_type"][event_type] = stats["events_by_type"].get(event_type, 0) + 1
                                
                                # Count by severity
                                severity = event.get("severity", "unknown")
                                stats["events_by_severity"][severity] = stats["events_by_severity"].get(severity, 0) + 1
                                
                                # Count by component
                                component = event.get("component", "unknown")
                                stats["events_by_component"][component] = stats["events_by_component"].get(component, 0) + 1
                                
                                # Count impact events
                                if event.get("a1_impact"):
                                    stats["a1_impact_events"] += 1
                                if event.get("slo_impact"):
                                    stats["slo_impact_events"] += 1
                                if event.get("dominance_impact"):
                                    stats["dominance_impact_events"] += 1
                                    
                            except json.JSONDecodeError:
                                pass
                                
            except IOError:
                stats["read_error"] = "Failed to read audit log"
        
        return stats


# Global audit trail manager instance  
_global_audit_manager: Optional[AuditTrailManager] = None

def get_audit_manager() -> AuditTrailManager:
    """Get or create global audit trail manager."""
    global _global_audit_manager
    
    if _global_audit_manager is None:
        _global_audit_manager = AuditTrailManager()
    
    return _global_audit_manager

def audit_event(event_type: Union[AuditEventType, str],
               severity: Union[AuditSeverity, str],
               title: str,
               description: str,
               component: str,
               **kwargs) -> str:
    """
    Convenience function to log audit event.
    
    Returns:
        Event ID of logged event
    """
    manager = get_audit_manager()
    return manager.log_event(
        event_type=event_type,
        severity=severity,
        title=title,
        description=description,
        component=component,
        **kwargs
    )

def audit_dominance_violation(current_dominance: int, **kwargs) -> str:
    """Convenience function for critical dominance violation logging."""
    manager = get_audit_manager()
    return manager.log_dominance_violation(current_dominance, **kwargs)

def audit_system_integrity() -> Dict[str, Any]:
    """Convenience function for system integrity validation."""
    manager = get_audit_manager()
    return manager.validate_system_integrity()

# Export main interfaces
__all__ = [
    'AuditTrailManager',
    'AuditEventType',
    'AuditSeverity',
    'AuditEvent',
    'get_audit_manager',
    'audit_event',
    'audit_dominance_violation',
    'audit_system_integrity'
]