"""
Unified Trace System - Extended Schema for ARC, Proofs, and Word-Problems
=======================================================================

This module implements a unified trace system that captures execution traces
across all reasoning domains (ARC, proofs, logic programs/word-problems) with
consistent schema, visualization, and replay capabilities.

Key Features:
- Unified trace schema supporting all domains
- Domain-specific trace elements (tactic, instantiation, oracle, disruption)
- Consistent replay interface with domain adaptation
- PNG diff generation for visual regression testing
- Real-time trace capture and monitoring
- Cross-domain trace analysis and comparison
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional, Union, Set, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import threading
import time
import json
import uuid
from pathlib import Path
import base64
import hashlib
from collections import deque, defaultdict

logger = logging.getLogger(__name__)

class Domain(Enum):
    """Supported reasoning domains"""
    ARC = "arc"
    PROOF = "proof"
    LOGIC = "logic"  # Logic programs / word problems

class TraceEventType(Enum):
    """Types of trace events"""
    DECISION = "decision"
    ACTION = "action"
    STATE_CHANGE = "state_change"
    TACTIC_APPLICATION = "tactic_application"
    INSTANTIATION = "instantiation"
    ORACLE_CALL = "oracle_call"
    DISRUPTION = "disruption"
    VOI_COMPUTATION = "voi_computation"
    CRM_OPERATION = "crm_operation"
    ERROR = "error"
    MILESTONE = "milestone"

class DisruptionType(Enum):
    """Types of disruptions that can occur"""
    # ARC disruptions
    OCCLUSION = "occlusion"
    PALETTE_SHIFT = "palette_shift"
    GRID_NOISE = "grid_noise"
    
    # Proof disruptions
    ORACLE_OUTAGE = "oracle_outage"
    LEMMA_OCCLUSION = "lemma_occlusion"
    AXIOM_CORRUPTION = "axiom_corruption"
    
    # Logic disruptions
    UNIT_FLIP = "unit_flip"
    DISTRACTOR_NUMBER = "distractor_number"
    CONSTRAINT_MASKING = "constraint_masking"

@dataclass
class TraceEvent:
    """Base class for all trace events"""
    event_id: str
    timestamp: float
    domain: Domain
    event_type: TraceEventType
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Performance tracking
    execution_time_ms: float = 0.0
    memory_usage_mb: float = 0.0
    
    # Links to related events
    parent_event_id: Optional[str] = None
    child_event_ids: List[str] = field(default_factory=list)

@dataclass
class TacticEvent(TraceEvent):
    """Trace event for proof tactic applications"""
    tactic_name: str = ""
    tactic_type: str = ""
    preconditions: List[str] = field(default_factory=list)
    postconditions: List[str] = field(default_factory=list)
    subgoals_created: int = 0
    subgoals_solved: int = 0
    proof_progress: float = 0.0
    
    def __post_init__(self):
        if not self.event_type:
            self.event_type = TraceEventType.TACTIC_APPLICATION

@dataclass
class InstantiationEvent(TraceEvent):
    """Trace event for variable instantiations"""
    variables: Dict[str, str] = field(default_factory=dict)
    unification_steps: int = 0
    instantiation_strategy: str = ""
    success: bool = True
    resulting_formula: str = ""
    
    def __post_init__(self):
        if not self.event_type:
            self.event_type = TraceEventType.INSTANTIATION

@dataclass
class OracleEvent(TraceEvent):
    """Trace event for oracle system calls"""
    oracle_type: str = ""  # SAT, SMT, ATP
    query: str = ""
    response: str = ""
    confidence: float = 0.0
    witness: Optional[Dict[str, Any]] = None
    timeout_ms: int = 0
    resource_usage: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.event_type:
            self.event_type = TraceEventType.ORACLE_CALL

@dataclass
class DisruptionEvent(TraceEvent):
    """Trace event for system disruptions"""
    disruption_type: DisruptionType = DisruptionType.OCCLUSION
    severity: float = 0.0  # 0.0 to 1.0
    recovery_steps: int = 0
    recovery_time_ms: float = 0.0
    impact_assessment: str = ""
    mitigation_applied: str = ""
    
    def __post_init__(self):
        if not self.event_type:
            self.event_type = TraceEventType.DISRUPTION

@dataclass
class ARCTraceEvent(TraceEvent):
    """ARC-specific trace event"""
    grid_state: Optional[List[List[int]]] = None
    transformation: str = ""
    pattern_detected: str = ""
    hypothesis_id: str = ""
    voi_score: float = 0.0
    confidence: float = 0.0

@dataclass
class LogicTraceEvent(TraceEvent):
    """Logic programming / word problem specific trace event"""
    program_state: Dict[str, Any] = field(default_factory=dict)
    query_type: str = ""
    unification_log: List[str] = field(default_factory=list)
    constraint_satisfaction: float = 0.0
    grounding_steps: int = 0

@dataclass
class TraceSession:
    """A complete trace session across one or more domains"""
    session_id: str
    start_time: float
    end_time: Optional[float] = None
    domain: Domain = Domain.ARC
    task_description: str = ""
    
    # Events in chronological order
    events: List[TraceEvent] = field(default_factory=list)
    
    # Session outcomes
    success: bool = False
    final_state: Dict[str, Any] = field(default_factory=dict)
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    
    # Cross-references
    related_sessions: List[str] = field(default_factory=list)
    tags: Set[str] = field(default_factory=set)

class TraceCapture:
    """Thread-safe trace capture system"""
    
    def __init__(self):
        self.active_sessions: Dict[str, TraceSession] = {}
        self.completed_sessions: Dict[str, TraceSession] = {}
        self.event_buffer: deque = deque(maxlen=100000)
        self._lock = threading.Lock()
        
        logger.info("TraceCapture initialized")
    
    def start_session(self, domain: Domain, task_description: str = "",
                     session_id: Optional[str] = None) -> str:
        """Start a new trace session"""
        if not session_id:
            session_id = str(uuid.uuid4())[:8]
        
        with self._lock:
            session = TraceSession(
                session_id=session_id,
                start_time=time.time(),
                domain=domain,
                task_description=task_description
            )
            self.active_sessions[session_id] = session
            
        logger.info(f"Started trace session {session_id} for domain {domain.value}")
        return session_id
    
    def end_session(self, session_id: str, success: bool = False,
                   final_state: Optional[Dict[str, Any]] = None) -> None:
        """End a trace session"""
        with self._lock:
            if session_id not in self.active_sessions:
                logger.warning(f"Session {session_id} not found")
                return
            
            session = self.active_sessions[session_id]
            session.end_time = time.time()
            session.success = success
            session.final_state = final_state or {}
            
            # Compute performance metrics
            session.performance_metrics = self._compute_session_metrics(session)
            
            # Move to completed sessions
            self.completed_sessions[session_id] = session
            del self.active_sessions[session_id]
            
        logger.info(f"Ended trace session {session_id} (success: {success})")
    
    def add_event(self, session_id: str, event: TraceEvent) -> None:
        """Add an event to a trace session"""
        with self._lock:
            # Add to event buffer for real-time monitoring
            self.event_buffer.append(event)
            
            # Add to session if active
            if session_id in self.active_sessions:
                self.active_sessions[session_id].events.append(event)
            elif session_id in self.completed_sessions:
                logger.warning(f"Adding event to completed session {session_id}")
                self.completed_sessions[session_id].events.append(event)
            else:
                logger.error(f"Session {session_id} not found for event {event.event_id}")
    
    def _compute_session_metrics(self, session: TraceSession) -> Dict[str, float]:
        """Compute performance metrics for a session"""
        if not session.events:
            return {}
        
        metrics = {
            "duration_seconds": (session.end_time or time.time()) - session.start_time,
            "num_events": len(session.events),
            "avg_event_time_ms": np.mean([e.execution_time_ms for e in session.events]),
            "total_execution_time_ms": sum(e.execution_time_ms for e in session.events),
            "max_memory_usage_mb": max(e.memory_usage_mb for e in session.events if e.memory_usage_mb > 0)
        }
        
        # Domain-specific metrics
        if session.domain == Domain.PROOF:
            tactic_events = [e for e in session.events if isinstance(e, TacticEvent)]
            if tactic_events:
                metrics["num_tactics"] = len(tactic_events)
                metrics["avg_subgoals_per_tactic"] = np.mean([t.subgoals_created for t in tactic_events])
                metrics["final_proof_progress"] = max(t.proof_progress for t in tactic_events)
        
        elif session.domain == Domain.ARC:
            arc_events = [e for e in session.events if isinstance(e, ARCTraceEvent)]
            if arc_events:
                metrics["num_transformations"] = len([e for e in arc_events if e.transformation])
                metrics["avg_confidence"] = np.mean([e.confidence for e in arc_events if e.confidence > 0])
                metrics["max_voi_score"] = max(e.voi_score for e in arc_events if e.voi_score > 0)
        
        return metrics

class UnifiedTraceUI:
    """Unified trace UI supporting all domains"""
    
    def __init__(self, trace_capture: TraceCapture):
        self.trace_capture = trace_capture
        self.visualization_cache: Dict[str, str] = {}
        
        logger.info("UnifiedTraceUI initialized")
    
    def generate_session_html(self, session_id: str, 
                            include_visualizations: bool = True) -> str:
        """Generate HTML visualization for a trace session"""
        session = self._get_session(session_id)
        if not session:
            return f"<html><body>Session {session_id} not found</body></html>"
        
        html_parts = [
            self._generate_html_header(session),
            self._generate_session_summary(session),
            self._generate_events_timeline(session),
            self._generate_domain_specific_content(session, include_visualizations),
            self._generate_performance_analysis(session),
            self._generate_html_footer()
        ]
        
        return "\n".join(html_parts)
    
    def _get_session(self, session_id: str) -> Optional[TraceSession]:
        """Get session from active or completed sessions"""
        if session_id in self.trace_capture.active_sessions:
            return self.trace_capture.active_sessions[session_id]
        elif session_id in self.trace_capture.completed_sessions:
            return self.trace_capture.completed_sessions[session_id]
        return None
    
    def _generate_html_header(self, session: TraceSession) -> str:
        """Generate HTML header with CSS styling"""
        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>Trace Session {session.session_id} - {session.domain.value.upper()}</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .header {{ border-bottom: 3px solid #007acc; padding-bottom: 15px; margin-bottom: 20px; }}
        .domain-arc {{ border-left: 5px solid #ff6b35; }}
        .domain-proof {{ border-left: 5px solid #4ecdc4; }}
        .domain-logic {{ border-left: 5px solid #95e1d3; }}
        .event {{ margin: 10px 0; padding: 10px; border-radius: 5px; border-left: 4px solid #ddd; }}
        .event-tactic {{ border-left-color: #4ecdc4; background: #f0fdfc; }}
        .event-instantiation {{ border-left-color: #45b7d1; background: #f0f9ff; }}
        .event-oracle {{ border-left-color: #96ceb4; background: #f0fff4; }}
        .event-disruption {{ border-left-color: #ff6b6b; background: #fff0f0; }}
        .event-arc {{ border-left-color: #ff6b35; background: #fff8f0; }}
        .timeline {{ position: relative; }}
        .timeline::before {{ content: ''; position: absolute; width: 2px; background: #ddd; top: 0; bottom: 0; left: 20px; }}
        .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .metric-card {{ background: #f8f9fa; padding: 15px; border-radius: 5px; text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #007acc; }}
        .visualization {{ margin: 20px 0; padding: 15px; background: #fafafa; border-radius: 5px; }}
        pre {{ background: #f4f4f4; padding: 10px; border-radius: 3px; overflow-x: auto; }}
    </style>
</head>
<body>
<div class="container domain-{session.domain.value}">"""
    
    def _generate_session_summary(self, session: TraceSession) -> str:
        """Generate session summary section"""
        duration = (session.end_time or time.time()) - session.start_time
        status = "✅ Completed" if session.success else ("❌ Failed" if session.end_time else "🔄 In Progress")
        
        return f"""
    <div class="header">
        <h1>Trace Session: {session.session_id}</h1>
        <div class="session-info">
            <p><strong>Domain:</strong> {session.domain.value.upper()}</p>
            <p><strong>Task:</strong> {session.task_description or 'No description'}</p>
            <p><strong>Status:</strong> {status}</p>
            <p><strong>Duration:</strong> {duration:.2f} seconds</p>
            <p><strong>Events:</strong> {len(session.events)}</p>
        </div>
    </div>"""
    
    def _generate_events_timeline(self, session: TraceSession) -> str:
        """Generate chronological timeline of events"""
        if not session.events:
            return "<div class='timeline'><p>No events recorded</p></div>"
        
        timeline_html = ["<div class='timeline'><h2>Events Timeline</h2>"]
        
        for i, event in enumerate(session.events):
            event_time = event.timestamp - session.start_time
            event_class = f"event event-{self._get_event_css_class(event)}"
            
            event_content = [
                f"<div class='{event_class}'>",
                f"<div class='event-header'><strong>#{i+1} - {event.event_type.value}</strong> "
                f"<span style='float: right; color: #666;'>+{event_time:.3f}s</span></div>",
                f"<div class='event-description'>{event.description}</div>"
            ]
            
            # Add domain-specific details
            if isinstance(event, TacticEvent):
                event_content.extend([
                    f"<div class='event-details'>",
                    f"<strong>Tactic:</strong> {event.tactic_name} ({event.tactic_type})<br>",
                    f"<strong>Subgoals:</strong> Created {event.subgoals_created}, Solved {event.subgoals_solved}<br>",
                    f"<strong>Progress:</strong> {event.proof_progress:.1%}",
                    "</div>"
                ])
            elif isinstance(event, InstantiationEvent):
                event_content.extend([
                    f"<div class='event-details'>",
                    f"<strong>Variables:</strong> {len(event.variables)} instantiated<br>",
                    f"<strong>Strategy:</strong> {event.instantiation_strategy}<br>",
                    f"<strong>Result:</strong> {'✅ Success' if event.success else '❌ Failed'}",
                    "</div>"
                ])
            elif isinstance(event, OracleEvent):
                event_content.extend([
                    f"<div class='event-details'>",
                    f"<strong>Oracle:</strong> {event.oracle_type}<br>",
                    f"<strong>Confidence:</strong> {event.confidence:.2f}<br>",
                    f"<strong>Timeout:</strong> {event.timeout_ms}ms",
                    "</div>"
                ])
            elif isinstance(event, DisruptionEvent):
                event_content.extend([
                    f"<div class='event-details'>",
                    f"<strong>Type:</strong> {event.disruption_type.value}<br>",
                    f"<strong>Severity:</strong> {event.severity:.2f}<br>",
                    f"<strong>Recovery:</strong> {event.recovery_steps} steps, {event.recovery_time_ms:.1f}ms",
                    "</div>"
                ])
            
            if event.execution_time_ms > 0:
                event_content.append(f"<div class='event-timing'>⏱️ {event.execution_time_ms:.2f}ms</div>")
            
            event_content.append("</div>")
            timeline_html.extend(event_content)
        
        timeline_html.append("</div>")
        return "\n".join(timeline_html)
    
    def _get_event_css_class(self, event: TraceEvent) -> str:
        """Get CSS class for event styling"""
        if isinstance(event, TacticEvent):
            return "tactic"
        elif isinstance(event, InstantiationEvent):
            return "instantiation"
        elif isinstance(event, OracleEvent):
            return "oracle"
        elif isinstance(event, DisruptionEvent):
            return "disruption"
        elif isinstance(event, ARCTraceEvent):
            return "arc"
        else:
            return "default"
    
    def _generate_domain_specific_content(self, session: TraceSession, 
                                        include_visualizations: bool) -> str:
        """Generate domain-specific content"""
        if session.domain == Domain.PROOF:
            return self._generate_proof_content(session, include_visualizations)
        elif session.domain == Domain.ARC:
            return self._generate_arc_content(session, include_visualizations)
        elif session.domain == Domain.LOGIC:
            return self._generate_logic_content(session, include_visualizations)
        else:
            return ""
    
    def _generate_proof_content(self, session: TraceSession, 
                              include_visualizations: bool) -> str:
        """Generate proof-specific content"""
        tactic_events = [e for e in session.events if isinstance(e, TacticEvent)]
        oracle_events = [e for e in session.events if isinstance(e, OracleEvent)]
        
        content = ["<div class='domain-content'><h2>Proof Analysis</h2>"]
        
        if tactic_events:
            content.append("<h3>Tactic Summary</h3>")
            content.append("<table border='1' style='width:100%; border-collapse:collapse;'>")
            content.append("<tr><th>Tactic</th><th>Type</th><th>Subgoals Created</th><th>Progress</th></tr>")
            
            for event in tactic_events:
                content.append(f"<tr>"
                             f"<td>{event.tactic_name}</td>"
                             f"<td>{event.tactic_type}</td>"
                             f"<td>{event.subgoals_created}</td>"
                             f"<td>{event.proof_progress:.1%}</td>"
                             f"</tr>")
            content.append("</table>")
        
        if oracle_events:
            content.append("<h3>Oracle Calls</h3>")
            content.append("<ul>")
            for event in oracle_events:
                confidence_color = "green" if event.confidence > 0.8 else "orange" if event.confidence > 0.5 else "red"
                content.append(f"<li>{event.oracle_type}: "
                             f"<span style='color:{confidence_color}'>confidence {event.confidence:.2f}</span> "
                             f"({event.timeout_ms}ms timeout)</li>")
            content.append("</ul>")
        
        content.append("</div>")
        return "\n".join(content)
    
    def _generate_arc_content(self, session: TraceSession, 
                            include_visualizations: bool) -> str:
        """Generate ARC-specific content"""
        arc_events = [e for e in session.events if isinstance(e, ARCTraceEvent)]
        
        content = ["<div class='domain-content'><h2>ARC Analysis</h2>"]
        
        if arc_events:
            transformations = [e.transformation for e in arc_events if e.transformation]
            patterns = [e.pattern_detected for e in arc_events if e.pattern_detected]
            
            content.append(f"<p><strong>Transformations attempted:</strong> {len(transformations)}</p>")
            content.append(f"<p><strong>Patterns detected:</strong> {len(set(patterns))}</p>")
            
            if include_visualizations:
                content.append("<h3>Grid States</h3>")
                content.append("<div class='visualization'>")
                content.append("[Grid visualization would be rendered here]")
                content.append("</div>")
        
        content.append("</div>")
        return "\n".join(content)
    
    def _generate_logic_content(self, session: TraceSession,
                              include_visualizations: bool) -> str:
        """Generate logic programming specific content"""
        logic_events = [e for e in session.events if isinstance(e, LogicTraceEvent)]
        
        content = ["<div class='domain-content'><h2>Logic Programming Analysis</h2>"]
        
        if logic_events:
            grounding_steps = sum(e.grounding_steps for e in logic_events)
            avg_constraint_satisfaction = np.mean([e.constraint_satisfaction for e in logic_events if e.constraint_satisfaction > 0])
            
            content.append(f"<p><strong>Total grounding steps:</strong> {grounding_steps}</p>")
            content.append(f"<p><strong>Average constraint satisfaction:</strong> {avg_constraint_satisfaction:.2f}</p>")
        
        content.append("</div>")
        return "\n".join(content)
    
    def _generate_performance_analysis(self, session: TraceSession) -> str:
        """Generate performance analysis section"""
        if not session.performance_metrics:
            return ""
        
        metrics = session.performance_metrics
        content = ["<div class='performance-analysis'><h2>Performance Analysis</h2>"]
        content.append("<div class='metrics'>")
        
        for metric_name, metric_value in metrics.items():
            display_name = metric_name.replace('_', ' ').title()
            if 'time' in metric_name.lower() or 'duration' in metric_name.lower():
                display_value = f"{metric_value:.2f} {'ms' if 'ms' in metric_name else 's'}"
            elif 'memory' in metric_name.lower():
                display_value = f"{metric_value:.1f} MB"
            elif 'percent' in metric_name.lower() or 'progress' in metric_name.lower():
                display_value = f"{metric_value:.1%}"
            else:
                display_value = f"{metric_value:.2f}"
            
            content.append(f"""
                <div class='metric-card'>
                    <div class='metric-name'>{display_name}</div>
                    <div class='metric-value'>{display_value}</div>
                </div>""")
        
        content.append("</div></div>")
        return "\n".join(content)
    
    def _generate_html_footer(self) -> str:
        """Generate HTML footer"""
        return """
</div>
<script>
// Add interactive features
document.addEventListener('DOMContentLoaded', function() {
    // Add click handlers for expandable sections
    const events = document.querySelectorAll('.event');
    events.forEach(event => {
        event.style.cursor = 'pointer';
        event.addEventListener('click', function() {
            this.style.opacity = this.style.opacity === '0.7' ? '1' : '0.7';
        });
    });
});
</script>
</body>
</html>"""
    
    def generate_png_diff(self, session_id_a: str, session_id_b: str) -> Optional[bytes]:
        """Generate PNG diff between two trace sessions"""
        # This would integrate with image comparison tools
        # For now, return placeholder
        logger.info(f"PNG diff requested between {session_id_a} and {session_id_b}")
        return None
    
    def export_session_data(self, session_id: str, format: str = "json") -> str:
        """Export session data in specified format"""
        session = self._get_session(session_id)
        if not session:
            return ""
        
        if format == "json":
            return json.dumps(asdict(session), indent=2, default=str)
        else:
            return str(session)

# Global trace system instances
_trace_capture: Optional[TraceCapture] = None
_trace_ui: Optional[UnifiedTraceUI] = None
_system_lock = threading.Lock()

def get_trace_capture() -> TraceCapture:
    """Get global trace capture instance"""
    global _trace_capture
    with _system_lock:
        if _trace_capture is None:
            _trace_capture = TraceCapture()
        return _trace_capture

def get_trace_ui() -> UnifiedTraceUI:
    """Get global trace UI instance"""
    global _trace_ui
    with _system_lock:
        if _trace_ui is None:
            capture = get_trace_capture()
            _trace_ui = UnifiedTraceUI(capture)
        return _trace_ui

# Convenience functions for trace recording
def start_trace(domain: Domain, description: str = "") -> str:
    """Start a new trace session"""
    capture = get_trace_capture()
    return capture.start_session(domain, description)

def end_trace(session_id: str, success: bool = False, final_state: Optional[Dict] = None):
    """End a trace session"""
    capture = get_trace_capture()
    capture.end_session(session_id, success, final_state)

def trace_tactic(session_id: str, tactic_name: str, tactic_type: str = "",
                preconditions: List[str] = None, **kwargs) -> str:
    """Record a tactic application event"""
    event_id = str(uuid.uuid4())[:8]
    event = TacticEvent(
        event_id=event_id,
        timestamp=time.time(),
        domain=Domain.PROOF,
        event_type=TraceEventType.TACTIC_APPLICATION,
        description=f"Applied tactic: {tactic_name}",
        tactic_name=tactic_name,
        tactic_type=tactic_type,
        preconditions=preconditions or [],
        **kwargs
    )
    
    capture = get_trace_capture()
    capture.add_event(session_id, event)
    return event_id

def trace_instantiation(session_id: str, variables: Dict[str, str], **kwargs) -> str:
    """Record a variable instantiation event"""
    event_id = str(uuid.uuid4())[:8]
    event = InstantiationEvent(
        event_id=event_id,
        timestamp=time.time(),
        domain=Domain.PROOF,
        event_type=TraceEventType.INSTANTIATION,
        description=f"Instantiated {len(variables)} variables",
        variables=variables,
        **kwargs
    )
    
    capture = get_trace_capture()
    capture.add_event(session_id, event)
    return event_id

def trace_oracle(session_id: str, oracle_type: str, query: str, response: str, **kwargs) -> str:
    """Record an oracle system call event"""
    event_id = str(uuid.uuid4())[:8]
    event = OracleEvent(
        event_id=event_id,
        timestamp=time.time(),
        domain=Domain.PROOF,
        event_type=TraceEventType.ORACLE_CALL,
        description=f"Oracle call: {oracle_type}",
        oracle_type=oracle_type,
        query=query,
        response=response,
        **kwargs
    )
    
    capture = get_trace_capture()
    capture.add_event(session_id, event)
    return event_id

def trace_disruption(session_id: str, disruption_type: DisruptionType, severity: float, **kwargs) -> str:
    """Record a disruption event"""
    event_id = str(uuid.uuid4())[:8]
    event = DisruptionEvent(
        event_id=event_id,
        timestamp=time.time(),
        domain=Domain.PROOF,  # Will be updated based on context
        event_type=TraceEventType.DISRUPTION,
        description=f"Disruption: {disruption_type.value}",
        disruption_type=disruption_type,
        severity=severity,
        **kwargs
    )
    
    capture = get_trace_capture()
    capture.add_event(session_id, event)
    return event_id

# Example usage and testing
if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Start trace session for proof domain
    session_id = start_trace(Domain.PROOF, "Test proof session")
    
    # Record some events
    trace_tactic(session_id, "intro", "introduction", 
                preconditions=["hypothesis"], subgoals_created=2, proof_progress=0.3)
    
    trace_instantiation(session_id, {"x": "a", "y": "b"}, 
                       unification_steps=3, success=True)
    
    trace_oracle(session_id, "SAT", "formula", "satisfiable", 
                confidence=0.95, timeout_ms=100)
    
    trace_disruption(session_id, DisruptionType.ORACLE_OUTAGE, 0.7,
                    recovery_steps=2, recovery_time_ms=500)
    
    # End session
    end_trace(session_id, success=True, final_state={"proof_complete": True})
    
    # Generate HTML visualization
    ui = get_trace_ui()
    html = ui.generate_session_html(session_id)
    
    # Save to file for viewing
    output_path = Path("test_trace_session.html")
    output_path.write_text(html)
    print(f"Trace visualization saved to {output_path}")
    
    # Export session data
    json_data = ui.export_session_data(session_id)
    print(f"Session data exported: {len(json_data)} characters")