"""
Disruption Trace & Replay System - Event Logging for Disruption Analysis

Implements TODO.md trace & replay updates:
- Add event: {"t":…,"op":"disruption","type":"palette|occl|outage|...","phase":"start|end","params":{…}}
- Overlay "shock" pills in UI showing G_t and diagnostic probes 
- Log onset_t, end_t, G_peak, recovery_t for analysis

Key Components:
1. DisruptionEventLogger: Structured logging of disruption events
2. DisruptionTraceFormatter: Format events for replay system integration  
3. DisruptionReplayAnalyzer: Analysis tools for disruption traces
4. DisruptionUIRenderer: UI overlays for disruption visualization

Integration:
- Compatible with existing trace/replay system
- Extends trace schema with disruption-specific events
- Provides analysis tools for resilience evaluation
- Supports real-time and post-hoc analysis
"""

import time
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Tuple, Set, Union
from enum import Enum
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DisruptionTraceEvent:
    """
    Disruption trace event per TODO.md specification.
    
    Follows format: {"t":…,"op":"disruption","type":"palette|occl|outage|...","phase":"start|end","params":{…}}
    """
    
    # Core trace event fields
    t: int                           # Step timestamp
    op: str = "disruption"           # Operation type (always "disruption")
    type: str = ""                   # Disruption type (palette, occl, outage, etc.)
    phase: str = ""                  # Event phase (start, end, param_change)
    params: Dict[str, Any] = field(default_factory=dict)  # Event parameters
    
    # Extended metadata for analysis
    psi_id: str = ""                 # Disruption ID for tracking
    onset_t: Optional[int] = None    # Disruption onset step
    end_t: Optional[int] = None      # Disruption end step  
    g_peak: Optional[float] = None   # Peak GLR score during disruption
    recovery_t: Optional[int] = None # Recovery completion step
    
    # Additional context
    timestamp_ms: float = field(default_factory=lambda: time.time() * 1000)
    session_id: str = ""
    episode_id: str = ""
    
    def to_trace_dict(self) -> Dict[str, Any]:
        """Convert to standard trace event dictionary format."""
        trace_event = {
            "t": self.t,
            "op": self.op,
            "type": self.type,
            "phase": self.phase,
            "params": self.params.copy()
        }
        
        # Add extended metadata to params
        extended_params = {
            "psi_id": self.psi_id,
            "timestamp_ms": self.timestamp_ms,
            "session_id": self.session_id,
            "episode_id": self.episode_id
        }
        
        # Add timing information when available
        if self.onset_t is not None:
            extended_params["onset_t"] = self.onset_t
        if self.end_t is not None:
            extended_params["end_t"] = self.end_t
        if self.g_peak is not None:
            extended_params["g_peak"] = self.g_peak
        if self.recovery_t is not None:
            extended_params["recovery_t"] = self.recovery_t
        
        trace_event["params"].update(extended_params)
        
        return trace_event
    
    def to_json_line(self) -> str:
        """Convert to JSON line format for trace logging."""
        return json.dumps(self.to_trace_dict())


class DisruptionEventLogger:
    """
    Logs disruption events in structured format for replay system integration.
    
    Handles event collection, formatting, and persistence with support for
    real-time streaming and batch export.
    """
    
    def __init__(
        self,
        trace_file_path: Optional[str] = None,
        session_id: str = "",
        enable_realtime_logging: bool = True,
        buffer_size: int = 1000
    ):
        self.trace_file_path = trace_file_path
        self.session_id = session_id or f"session_{int(time.time())}"
        self.enable_realtime_logging = enable_realtime_logging
        self.buffer_size = buffer_size
        
        # Event storage
        self.event_buffer: List[DisruptionTraceEvent] = []
        self.total_events_logged = 0
        
        # Current episode tracking
        self.current_episode_id = ""
        self.current_step = 0
        
        # File handle for streaming
        self._trace_file_handle: Optional[Any] = None
        
        logger.info(
            f"Disruption event logger initialized: session={self.session_id}, "
            f"realtime={enable_realtime_logging}, buffer_size={buffer_size}"
        )
    
    def start_episode(self, episode_id: str):
        """Start logging for a new episode."""
        self.current_episode_id = episode_id
        self.current_step = 0
        
        logger.debug(f"Started logging episode {episode_id}")
    
    def log_disruption_start(
        self,
        step: int,
        disruption_type: str,
        psi_id: str,
        parameters: Dict[str, Any] = None
    ) -> DisruptionTraceEvent:
        """Log disruption start event."""
        
        event = DisruptionTraceEvent(
            t=step,
            type=disruption_type,
            phase="start",
            params=parameters or {},
            psi_id=psi_id,
            onset_t=step,
            session_id=self.session_id,
            episode_id=self.current_episode_id
        )
        
        self._log_event(event)
        
        logger.debug(f"Logged disruption start: {psi_id} ({disruption_type}) at step {step}")
        return event
    
    def log_disruption_end(
        self,
        step: int,
        disruption_type: str,
        psi_id: str,
        g_peak: Optional[float] = None,
        recovery_step: Optional[int] = None,
        parameters: Dict[str, Any] = None
    ) -> DisruptionTraceEvent:
        """Log disruption end event."""
        
        event = DisruptionTraceEvent(
            t=step,
            type=disruption_type,
            phase="end",
            params=parameters or {},
            psi_id=psi_id,
            end_t=step,
            g_peak=g_peak,
            recovery_t=recovery_step,
            session_id=self.session_id,
            episode_id=self.current_episode_id
        )
        
        self._log_event(event)
        
        logger.debug(
            f"Logged disruption end: {psi_id} ({disruption_type}) at step {step}, "
            f"g_peak={g_peak:.3f if g_peak else 'N/A'}"
        )
        return event
    
    def log_disruption_parameter_change(
        self,
        step: int,
        disruption_type: str,
        psi_id: str,
        parameter_changes: Dict[str, Any]
    ) -> DisruptionTraceEvent:
        """Log disruption parameter change event."""
        
        event = DisruptionTraceEvent(
            t=step,
            type=disruption_type,
            phase="param_change",
            params=parameter_changes,
            psi_id=psi_id,
            session_id=self.session_id,
            episode_id=self.current_episode_id
        )
        
        self._log_event(event)
        
        logger.debug(f"Logged parameter change: {psi_id} at step {step}")
        return event
    
    def log_disruption_detection(
        self,
        step: int,
        glr_score: float,
        detection_confidence: float,
        disruption_types: List[str],
        parameters: Dict[str, Any] = None
    ) -> DisruptionTraceEvent:
        """Log disruption detection event."""
        
        detection_params = {
            "glr_score": glr_score,
            "detection_confidence": detection_confidence,
            "detected_types": disruption_types
        }
        if parameters:
            detection_params.update(parameters)
        
        event = DisruptionTraceEvent(
            t=step,
            type="detection",
            phase="detected",
            params=detection_params,
            psi_id=f"detection_{step}",
            session_id=self.session_id,
            episode_id=self.current_episode_id
        )
        
        self._log_event(event)
        
        logger.debug(f"Logged disruption detection at step {step}: GLR={glr_score:.3f}")
        return event
    
    def log_diagnostic_response(
        self,
        step: int,
        response_actions: Dict[str, Any],
        triggered_by_psi_id: str = ""
    ) -> DisruptionTraceEvent:
        """Log diagnostic response actions."""
        
        response_params = {
            "triggered_by": triggered_by_psi_id,
            **response_actions
        }
        
        event = DisruptionTraceEvent(
            t=step,
            type="diagnostic_response",
            phase="executed",
            params=response_params,
            psi_id=f"diag_{step}",
            session_id=self.session_id,
            episode_id=self.current_episode_id
        )
        
        self._log_event(event)
        
        logger.debug(f"Logged diagnostic response at step {step}")
        return event
    
    def _log_event(self, event: DisruptionTraceEvent):
        """Internal event logging with buffering and streaming."""
        
        self.current_step = max(self.current_step, event.t)
        self.event_buffer.append(event)
        self.total_events_logged += 1
        
        # Realtime logging to file
        if self.enable_realtime_logging and self.trace_file_path:
            self._write_event_to_file(event)
        
        # Flush buffer if full
        if len(self.event_buffer) >= self.buffer_size:
            self.flush_buffer()
    
    def _write_event_to_file(self, event: DisruptionTraceEvent):
        """Write single event to trace file."""
        try:
            if self._trace_file_handle is None and self.trace_file_path:
                self._trace_file_handle = open(self.trace_file_path, 'a', encoding='utf-8')
            
            if self._trace_file_handle:
                self._trace_file_handle.write(event.to_json_line() + '\n')
                self._trace_file_handle.flush()
                
        except Exception as e:
            logger.error(f"Failed to write trace event to file: {e}")
    
    def flush_buffer(self):
        """Flush event buffer to persistent storage."""
        if not self.trace_file_path or not self.event_buffer:
            return
        
        try:
            with open(self.trace_file_path, 'a', encoding='utf-8') as f:
                for event in self.event_buffer:
                    f.write(event.to_json_line() + '\n')
            
            logger.debug(f"Flushed {len(self.event_buffer)} events to {self.trace_file_path}")
            self.event_buffer.clear()
            
        except Exception as e:
            logger.error(f"Failed to flush event buffer: {e}")
    
    def export_events(self, format: str = "json") -> Union[List[Dict], str]:
        """Export all logged events in specified format."""
        
        all_events = self.event_buffer.copy()
        
        # Read from file if available
        if self.trace_file_path and Path(self.trace_file_path).exists():
            try:
                with open(self.trace_file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            event_dict = json.loads(line)
                            # Convert back to DisruptionTraceEvent for consistency
                            event = DisruptionTraceEvent(
                                t=event_dict["t"],
                                op=event_dict["op"],
                                type=event_dict["type"],
                                phase=event_dict["phase"],
                                params=event_dict.get("params", {}),
                                psi_id=event_dict.get("params", {}).get("psi_id", "")
                            )
                            all_events.append(event)
                            
            except Exception as e:
                logger.error(f"Failed to read events from file: {e}")
        
        if format == "json":
            return [event.to_trace_dict() for event in all_events]
        elif format == "jsonlines":
            return '\n'.join(event.to_json_line() for event in all_events)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            "session_id": self.session_id,
            "current_episode_id": self.current_episode_id,
            "total_events_logged": self.total_events_logged,
            "events_in_buffer": len(self.event_buffer),
            "current_step": self.current_step,
            "trace_file_path": self.trace_file_path,
            "enable_realtime_logging": self.enable_realtime_logging
        }
    
    def close(self):
        """Close logger and flush remaining events."""
        self.flush_buffer()
        
        if self._trace_file_handle:
            self._trace_file_handle.close()
            self._trace_file_handle = None
        
        logger.info(f"Closed disruption event logger: {self.total_events_logged} total events")


class DisruptionTraceAnalyzer:
    """
    Analyzes disruption trace events for resilience evaluation and reporting.
    
    Provides tools for computing resilience metrics, generating reports,
    and analyzing disruption patterns from trace logs.
    """
    
    def __init__(self):
        self.events: List[DisruptionTraceEvent] = []
        self.disruption_episodes: Dict[str, Dict[str, Any]] = {}
        
        logger.debug("Disruption trace analyzer initialized")
    
    def load_trace_events(self, events: List[Dict[str, Any]]):
        """Load trace events from exported event list."""
        
        self.events = []
        for event_dict in events:
            if event_dict.get("op") == "disruption":
                event = DisruptionTraceEvent(
                    t=event_dict["t"],
                    op=event_dict["op"],
                    type=event_dict["type"],
                    phase=event_dict["phase"],
                    params=event_dict.get("params", {}),
                    psi_id=event_dict.get("params", {}).get("psi_id", "")
                )
                
                # Extract timing information from params
                params = event_dict.get("params", {})
                event.onset_t = params.get("onset_t")
                event.end_t = params.get("end_t")
                event.g_peak = params.get("g_peak")
                event.recovery_t = params.get("recovery_t")
                
                self.events.append(event)
        
        # Build disruption episodes
        self._build_disruption_episodes()
        
        logger.info(f"Loaded {len(self.events)} disruption trace events")
    
    def load_from_file(self, trace_file_path: str):
        """Load trace events from JSONL file."""
        events = []
        
        try:
            with open(trace_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        event_dict = json.loads(line)
                        if event_dict.get("op") == "disruption":
                            events.append(event_dict)
            
            self.load_trace_events(events)
            
        except Exception as e:
            logger.error(f"Failed to load trace events from file: {e}")
            raise
    
    def _build_disruption_episodes(self):
        """Build disruption episodes from individual events."""
        
        self.disruption_episodes = {}
        
        # Group events by psi_id
        psi_events = {}
        for event in self.events:
            if event.psi_id:
                if event.psi_id not in psi_events:
                    psi_events[event.psi_id] = []
                psi_events[event.psi_id].append(event)
        
        # Build episodes from grouped events
        for psi_id, events in psi_events.items():
            if not events:
                continue
            
            # Sort events by timestamp
            events.sort(key=lambda e: e.t)
            
            start_event = next((e for e in events if e.phase == "start"), None)
            end_event = next((e for e in events if e.phase == "end"), None)
            
            if start_event:
                episode = {
                    "psi_id": psi_id,
                    "disruption_type": start_event.type,
                    "onset_t": start_event.onset_t or start_event.t,
                    "end_t": end_event.end_t if end_event else None,
                    "duration": None,
                    "g_peak": end_event.g_peak if end_event else None,
                    "recovery_t": end_event.recovery_t if end_event else None,
                    "events": events,
                    "parameters": start_event.params
                }
                
                # Compute duration if both start and end available
                if episode["end_t"] is not None:
                    episode["duration"] = episode["end_t"] - episode["onset_t"]
                
                self.disruption_episodes[psi_id] = episode
        
        logger.debug(f"Built {len(self.disruption_episodes)} disruption episodes")
    
    def compute_resilience_metrics(self) -> Dict[str, Any]:
        """Compute resilience metrics from disruption episodes."""
        
        if not self.disruption_episodes:
            return {"error": "No disruption episodes found"}
        
        episodes = list(self.disruption_episodes.values())
        
        # Recovery steps analysis
        recovery_steps = []
        for episode in episodes:
            if episode["recovery_t"] is not None and episode["onset_t"] is not None:
                recovery_time = episode["recovery_t"] - episode["onset_t"]
                recovery_steps.append(recovery_time)
        
        # Duration analysis
        durations = [e["duration"] for e in episodes if e["duration"] is not None]
        
        # GLR peak analysis
        g_peaks = [e["g_peak"] for e in episodes if e["g_peak"] is not None]
        
        # Disruption type analysis
        type_counts = {}
        for episode in episodes:
            dtype = episode["disruption_type"]
            type_counts[dtype] = type_counts.get(dtype, 0) + 1
        
        metrics = {
            "total_disruptions": len(episodes),
            "disruption_types": type_counts,
            "recovery_analysis": {
                "mean_recovery_steps": np.mean(recovery_steps) if recovery_steps else 0.0,
                "p90_recovery_steps": np.percentile(recovery_steps, 90) if recovery_steps else 0.0,
                "max_recovery_steps": max(recovery_steps) if recovery_steps else 0,
                "recovery_success_rate": len(recovery_steps) / len(episodes) * 100.0
            },
            "duration_analysis": {
                "mean_duration": np.mean(durations) if durations else 0.0,
                "p90_duration": np.percentile(durations, 90) if durations else 0.0,
                "max_duration": max(durations) if durations else 0
            },
            "detection_analysis": {
                "mean_g_peak": np.mean(g_peaks) if g_peaks else 0.0,
                "max_g_peak": max(g_peaks) if g_peaks else 0.0,
                "detection_events": len([e for e in self.events if e.type == "detection"])
            }
        }
        
        return metrics
    
    def generate_resilience_report(self) -> str:
        """Generate human-readable resilience report."""
        
        metrics = self.compute_resilience_metrics()
        
        if "error" in metrics:
            return f"Error generating report: {metrics['error']}"
        
        report = f"""
=== DISRUPTION RESILIENCE ANALYSIS REPORT ===

Total Disruptions: {metrics['total_disruptions']}

Disruption Types:
"""
        for dtype, count in metrics['disruption_types'].items():
            percentage = (count / metrics['total_disruptions']) * 100.0
            report += f"  • {dtype}: {count} ({percentage:.1f}%)\n"
        
        recovery = metrics['recovery_analysis']
        report += f"""
Recovery Performance:
  • Mean Recovery Time: {recovery['mean_recovery_steps']:.1f} steps
  • P90 Recovery Time: {recovery['p90_recovery_steps']:.1f} steps  
  • Maximum Recovery Time: {recovery['max_recovery_steps']} steps
  • Recovery Success Rate: {recovery['recovery_success_rate']:.1f}%
"""
        
        duration = metrics['duration_analysis']
        report += f"""
Disruption Duration:
  • Mean Duration: {duration['mean_duration']:.1f} steps
  • P90 Duration: {duration['p90_duration']:.1f} steps
  • Maximum Duration: {duration['max_duration']} steps
"""
        
        detection = metrics['detection_analysis']
        report += f"""
Detection Performance:
  • Mean GLR Peak: {detection['mean_g_peak']:.3f}
  • Maximum GLR Peak: {detection['max_g_peak']:.3f}
  • Detection Events: {detection['detection_events']}
"""
        
        return report
    
    def get_disruption_timeline(self) -> List[Dict[str, Any]]:
        """Get chronological timeline of all disruption events."""
        
        timeline = []
        for event in sorted(self.events, key=lambda e: e.t):
            timeline.append({
                "step": event.t,
                "psi_id": event.psi_id,
                "type": event.type,
                "phase": event.phase,
                "params": event.params
            })
        
        return timeline
    
    def export_analysis(self, output_path: str, format: str = "json"):
        """Export analysis results to file."""
        
        analysis_data = {
            "metrics": self.compute_resilience_metrics(),
            "episodes": self.disruption_episodes,
            "timeline": self.get_disruption_timeline(),
            "report": self.generate_resilience_report()
        }
        
        try:
            if format == "json":
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(analysis_data, f, indent=2, default=str)
            elif format == "report":
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(analysis_data["report"])
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            logger.info(f"Exported disruption analysis to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to export analysis: {e}")
            raise


class DisruptionUIRenderer:
    """
    Renders disruption information for UI visualization.
    
    Generates UI overlays showing:
    - "Shock" pills indicating active disruptions
    - GLR score (Gt) display 
    - Diagnostic probe indicators
    - Recovery progress
    """
    
    def __init__(self):
        self.current_disruptions: Dict[str, Dict[str, Any]] = {}
        self.glr_score = 0.0
        self.diagnostic_probes = []
        
    def update_state(
        self,
        active_disruptions: List[Any] = None,
        glr_score: float = 0.0,
        diagnostic_probes: List[Dict[str, Any]] = None
    ):
        """Update renderer state with current disruption information."""
        
        # Update disruption display info
        if active_disruptions:
            self.current_disruptions = {}
            for disruption in active_disruptions:
                if hasattr(disruption, 'psi_id') and hasattr(disruption, 'type'):
                    self.current_disruptions[disruption.psi_id] = {
                        "type": disruption.type.value if hasattr(disruption.type, 'value') else str(disruption.type),
                        "intensity": getattr(disruption, 'intensity', 'unknown'),
                        "duration": getattr(disruption, 'duration', 0),
                        "onset_step": getattr(disruption, 'onset_step', 0)
                    }
        else:
            self.current_disruptions = {}
        
        self.glr_score = glr_score
        self.diagnostic_probes = diagnostic_probes or []
    
    def render_disruption_pills(self) -> List[Dict[str, Any]]:
        """Render disruption "shock" pills for UI overlay."""
        
        pills = []
        
        for psi_id, disruption_info in self.current_disruptions.items():
            pill = {
                "id": psi_id,
                "type": "disruption_pill",
                "disruption_type": disruption_info["type"],
                "intensity": disruption_info["intensity"],
                "display_text": f"🔥 {disruption_info['type'].replace('_', ' ').title()}",
                "css_class": f"disruption-pill disruption-{disruption_info['type'].replace('_', '-')}",
                "tooltip": f"Disruption: {disruption_info['type']} (Intensity: {disruption_info['intensity']})",
                "style": self._get_pill_style(disruption_info["type"], disruption_info["intensity"])
            }
            pills.append(pill)
        
        return pills
    
    def render_glr_gauge(self, threshold: float = 3.0) -> Dict[str, Any]:
        """Render GLR score gauge for UI display."""
        
        # Determine gauge status based on threshold
        if self.glr_score > threshold:
            status = "alert"
            color = "#ff6b6b"  # Red
        elif self.glr_score > threshold * 0.7:
            status = "warning" 
            color = "#ffa726"  # Orange
        else:
            status = "normal"
            color = "#66bb6a"  # Green
        
        gauge = {
            "type": "glr_gauge",
            "value": round(self.glr_score, 3),
            "threshold": threshold,
            "status": status,
            "color": color,
            "display_text": f"GLR: {self.glr_score:.3f}",
            "percentage": min(100.0, (self.glr_score / (threshold * 1.5)) * 100.0),  # Scale to 150% of threshold
            "tooltip": f"Generalized Likelihood Ratio: {self.glr_score:.3f} (Threshold: {threshold})"
        }
        
        return gauge
    
    def render_diagnostic_indicators(self) -> List[Dict[str, Any]]:
        """Render diagnostic probe indicators for UI display."""
        
        indicators = []
        
        for i, probe in enumerate(self.diagnostic_probes):
            indicator = {
                "id": f"diag_{i}",
                "type": "diagnostic_indicator",
                "probe_type": probe.get("type", "unknown"),
                "status": probe.get("status", "active"),
                "display_text": "🔍 Diagnostic",
                "css_class": f"diagnostic-indicator diagnostic-{probe.get('status', 'active')}",
                "tooltip": f"Diagnostic probe: {probe.get('type', 'unknown')}",
                "animation": "pulse" if probe.get("status") == "active" else None
            }
            indicators.append(indicator)
        
        return indicators
    
    def _get_pill_style(self, disruption_type: str, intensity: str) -> Dict[str, str]:
        """Get CSS style properties for disruption pill."""
        
        # Base style
        style = {
            "border-radius": "12px",
            "padding": "4px 8px",
            "font-size": "12px",
            "font-weight": "bold",
            "text-shadow": "0 1px 1px rgba(0,0,0,0.3)"
        }
        
        # Type-specific colors
        type_colors = {
            "obs_occlusion": "#e53e3e",       # Red
            "palette_scramble": "#805ad5",    # Purple  
            "memory_burst": "#f56500",        # Orange
            "hint_injection": "#3182ce",      # Blue
            "oracle_outage": "#38a169",       # Green
            "cost_shock": "#d69e2e",          # Yellow
            "rule_perturb": "#ed64a6",        # Pink
            "actuator_noise": "#718096"       # Gray
        }
        
        base_color = type_colors.get(disruption_type, "#4a5568")  # Default gray
        
        # Intensity-based opacity
        intensity_opacity = {
            "low": 0.7,
            "medium": 0.85,
            "high": 1.0
        }
        
        opacity = intensity_opacity.get(str(intensity).lower(), 0.8)
        
        style.update({
            "background-color": base_color,
            "color": "white",
            "opacity": str(opacity)
        })
        
        return style
    
    def render_complete_overlay(self, threshold: float = 3.0) -> Dict[str, Any]:
        """Render complete disruption UI overlay."""
        
        overlay = {
            "disruption_pills": self.render_disruption_pills(),
            "glr_gauge": self.render_glr_gauge(threshold),
            "diagnostic_indicators": self.render_diagnostic_indicators(),
            "active_disruption_count": len(self.current_disruptions),
            "has_active_disruptions": len(self.current_disruptions) > 0,
            "is_disruption_detected": self.glr_score > threshold
        }
        
        return overlay