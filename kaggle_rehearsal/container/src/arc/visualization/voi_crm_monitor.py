"""Panel 3: VOI/CRM Monitor

Displays Value of Information bars, collapse/expand markers, and memory pressure monitoring.
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import time


class MemoryPressureLevel(Enum):
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"
    CRITICAL = "critical"


class CrmOperation(Enum):
    COLLAPSE = "collapse"
    EXPAND = "expand"
    MAINTAIN = "maintain"


@dataclass
class VoiBar:
    """VOI bar visualization data"""
    id: str
    label: str
    value: float
    max_value: float
    color: str
    active: bool = True


@dataclass  
class ExpandMarker:
    """Collapse/expand operation marker"""
    timestamp: float
    operation: CrmOperation
    target_id: str
    voi_impact: float
    cost: float


class VoiCrmMonitor:
    """Panel 3: VOI/CRM monitoring with memory pressure tracking"""
    
    def __init__(self):
        self.voi_bars: List[VoiBar] = []
        self.expand_markers: List[ExpandMarker] = []
        self.memory_pressure: float = 0.0
        self.gc_threshold: float = 7200.0  # As specified in TODO.md
        self.memory_history: List[Tuple[float, float]] = []  # (timestamp, pressure)
        self.max_history_length: int = 100
        self.active_expansions: Dict[str, float] = {}
    
    def render_voi_analysis(self, ax, voi_data):
        """Render VOI analysis directly to matplotlib axis"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        branches = voi_data.get('exploration_branches', [])
        voi_scores = voi_data.get('voi_scores', [])
        costs = voi_data.get('computational_costs', [])
        
        if not branches or not voi_scores:
            ax.text(0.5, 0.5, 'No VOI data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Value of Information Analysis')
            return
        
        # Create horizontal bar chart
        y_pos = np.arange(len(branches))
        bars = ax.barh(y_pos, voi_scores, alpha=0.7)
        
        # Color bars based on VOI score
        for i, (bar, score) in enumerate(zip(bars, voi_scores)):
            if score >= 0.8:
                color = '#2ECC40'  # Green - High VOI
            elif score >= 0.6:
                color = '#FFDC00'  # Yellow - Medium VOI
            elif score >= 0.4:
                color = '#FF851B'  # Orange - Low VOI
            else:
                color = '#FF4136'  # Red - Very Low VOI
            bar.set_color(color)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(branches)
        ax.set_xlabel('VOI Score')
        ax.set_title('Value of Information Analysis')
        ax.invert_yaxis()
        
        # Add cost annotations if available
        if costs and len(costs) == len(voi_scores):
            for i, (score, cost) in enumerate(zip(voi_scores, costs)):
                ax.text(score + 0.01, i, f'cost: {cost:.1f}', va='center', fontsize=8)
        
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1.0)
    
    def render_memory_pressure(self, ax, memory_pressure):
        """Render memory pressure monitoring to matplotlib axis"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        if not memory_pressure:
            ax.text(0.5, 0.5, 'No memory pressure data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Memory Pressure Monitoring')
            return
        
        # Create gauge-style visualization
        current = memory_pressure.current_usage
        peak = memory_pressure.peak_usage
        critical = memory_pressure.critical_threshold
        
        # Create bar chart showing different memory metrics
        labels = ['Current', 'Peak', 'Critical\nThreshold']
        values = [current, peak, critical]
        colors = ['#0074D9', '#FF851B', '#FF4136']
        
        bars = ax.bar(labels, values, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.2f}', ha='center', va='bottom')
        
        ax.set_ylabel('Memory Usage')
        ax.set_title(f'Memory Pressure (Trend: {memory_pressure.memory_trend})')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3)
        
        # Add sketch count info
        ax.text(0.02, 0.95, f'Sketches: {memory_pressure.sketch_count}', 
               transform=ax.transAxes, va='top', fontweight='bold')
    
    def update(self, voi_data: Dict[str, Any]):
        """Update VOI/CRM display with new data"""
        voi_bars_data = voi_data.get('voi_bars', {})
        expand_markers_data = voi_data.get('expand_markers', [])
        memory_pressure = voi_data.get('memory_pressure', 0.0)
        gc_threshold = voi_data.get('gc_threshold', 7200.0)
        
        self._update_voi_bars(voi_bars_data)
        self._update_expand_markers(expand_markers_data)
        self._update_memory_pressure(memory_pressure, gc_threshold)
    
    def _update_voi_bars(self, voi_data: Dict[str, float]):
        """Update VOI bars with new values"""
        self.voi_bars = []
        
        if not voi_data:
            return
        
        max_voi = max(voi_data.values()) if voi_data else 1.0
        
        for sub_hypothesis_id, voi_value in voi_data.items():
            color = self._get_voi_color(voi_value, max_voi)
            
            self.voi_bars.append(VoiBar(
                id=sub_hypothesis_id,
                label=self._format_hypothesis_label(sub_hypothesis_id),
                value=voi_value,
                max_value=max_voi,
                color=color,
                active=sub_hypothesis_id in self.active_expansions
            ))
        
        # Sort by VOI value (descending)
        self.voi_bars.sort(key=lambda bar: bar.value, reverse=True)
    
    def _update_expand_markers(self, markers_data: List[Dict[str, Any]]):
        """Update collapse/expand operation markers"""
        current_time = time.time()
        
        # Add new markers from incoming data
        for marker_data in markers_data:
            marker = ExpandMarker(
                timestamp=marker_data.get('timestamp', current_time),
                operation=CrmOperation(marker_data.get('operation', 'expand')),
                target_id=marker_data.get('target_id', ''),
                voi_impact=marker_data.get('voi_impact', 0.0),
                cost=marker_data.get('cost', 0.0)
            )
            self.expand_markers.append(marker)
        
        # Keep only recent markers (last 50)
        self.expand_markers = self.expand_markers[-50:]
    
    def _update_memory_pressure(self, pressure: float, gc_threshold: float):
        """Update memory pressure tracking"""
        current_time = time.time()
        self.memory_pressure = pressure
        self.gc_threshold = gc_threshold
        
        # Add to history
        self.memory_history.append((current_time, pressure))
        
        # Trim history to max length
        if len(self.memory_history) > self.max_history_length:
            self.memory_history = self.memory_history[-self.max_history_length:]
    
    def _format_hypothesis_label(self, hypothesis_id: str) -> str:
        """Format hypothesis ID for display"""
        if hypothesis_id.startswith('ref_'):
            return f"Ref {hypothesis_id[4:]}"
        elif len(hypothesis_id) > 12:
            return f"{hypothesis_id[:8]}..."
        return hypothesis_id
    
    def _get_voi_color(self, voi_value: float, max_voi: float) -> str:
        """Get color for VOI bar based on value"""
        if max_voi == 0:
            return '#AAAAAA'
        
        normalized = voi_value / max_voi
        
        if normalized >= 0.8:
            return '#2ECC40'  # Green (high VOI)
        elif normalized >= 0.6:
            return '#FFDC00'  # Yellow
        elif normalized >= 0.4:
            return '#FF851B'  # Orange
        elif normalized >= 0.2:
            return '#FF4136'  # Red
        else:
            return '#AAAAAA'  # Gray (low VOI)
    
    def _get_memory_pressure_level(self) -> MemoryPressureLevel:
        """Determine current memory pressure level"""
        pressure_ratio = self.memory_pressure / self.gc_threshold
        
        if pressure_ratio >= 0.9:
            return MemoryPressureLevel.CRITICAL
        elif pressure_ratio >= 0.7:
            return MemoryPressureLevel.HIGH
        elif pressure_ratio >= 0.5:
            return MemoryPressureLevel.MEDIUM
        else:
            return MemoryPressureLevel.LOW
    
    def _get_memory_pressure_color(self) -> str:
        """Get color for memory pressure strip"""
        level = self._get_memory_pressure_level()
        
        color_map = {
            MemoryPressureLevel.LOW: '#2ECC40',      # Green
            MemoryPressureLevel.MEDIUM: '#FFDC00',   # Yellow
            MemoryPressureLevel.HIGH: '#FF851B',     # Orange
            MemoryPressureLevel.CRITICAL: '#FF4136'  # Red
        }
        
        return color_map[level]
    
    def _render_voi_bars(self) -> List[Dict[str, Any]]:
        """Render VOI bars for display"""
        rendered_bars = []
        
        for bar in self.voi_bars:
            bar_width = (bar.value / bar.max_value * 100) if bar.max_value > 0 else 0
            
            rendered_bars.append({
                'id': bar.id,
                'label': bar.label,
                'value': round(bar.value, 4),
                'bar_width': bar_width,
                'color': bar.color,
                'active': bar.active,
                'is_top_voi': bar == self.voi_bars[0] if self.voi_bars else False
            })
        
        return rendered_bars
    
    def _render_expand_markers(self) -> List[Dict[str, Any]]:
        """Render expand/collapse markers for display"""
        rendered_markers = []
        current_time = time.time()
        
        for marker in self.expand_markers[-10:]:  # Show last 10 markers
            age_seconds = current_time - marker.timestamp
            
            rendered_markers.append({
                'timestamp': marker.timestamp,
                'operation': marker.operation.value,
                'target_id': marker.target_id,
                'voi_impact': round(marker.voi_impact, 4),
                'cost': round(marker.cost, 2),
                'age_seconds': round(age_seconds, 1),
                'marker_color': '#2ECC40' if marker.operation == CrmOperation.EXPAND else '#FF4136',
                'opacity': max(0.3, 1.0 - (age_seconds / 60.0))  # Fade over 1 minute
            })
        
        return rendered_markers
    
    def _render_memory_strip(self) -> Dict[str, Any]:
        """Render memory pressure strip"""
        pressure_level = self._get_memory_pressure_level()
        pressure_ratio = min(self.memory_pressure / self.gc_threshold, 1.0)
        
        return {
            'pressure_value': round(self.memory_pressure, 1),
            'gc_threshold': round(self.gc_threshold, 1),
            'pressure_ratio': round(pressure_ratio, 3),
            'pressure_percentage': round(pressure_ratio * 100, 1),
            'level': pressure_level.value,
            'color': self._get_memory_pressure_color(),
            'warning_active': pressure_level in [MemoryPressureLevel.HIGH, MemoryPressureLevel.CRITICAL],
            'gc_imminent': pressure_ratio >= 0.95,
            'history': [{'timestamp': ts, 'value': val} for ts, val in self.memory_history[-20:]]
        }
    
    def render(self) -> Dict[str, Any]:
        """Render complete VOI/CRM monitor panel"""
        return {
            'panel_type': 'voi_crm_monitor',
            'voi_bars': self._render_voi_bars(),
            'expand_markers': self._render_expand_markers(),
            'memory_strip': self._render_memory_strip(),
            'summary': {
                'total_hypotheses': len(self.voi_bars),
                'active_expansions': len(self.active_expansions),
                'max_voi': max((bar.value for bar in self.voi_bars), default=0.0),
                'recent_operations': len([m for m in self.expand_markers if time.time() - m.timestamp < 60])
            },
            'alerts': self._get_active_alerts()
        }
    
    def _get_active_alerts(self) -> List[Dict[str, str]]:
        """Get current system alerts"""
        alerts = []
        pressure_level = self._get_memory_pressure_level()
        
        if pressure_level == MemoryPressureLevel.CRITICAL:
            alerts.append({
                'type': 'critical',
                'message': 'Memory pressure critical - GC imminent',
                'color': '#FF4136'
            })
        elif pressure_level == MemoryPressureLevel.HIGH:
            alerts.append({
                'type': 'warning', 
                'message': 'High memory pressure detected',
                'color': '#FF851B'
            })
        
        # Check for high VOI opportunities
        if self.voi_bars and self.voi_bars[0].value > 0.5:
            alerts.append({
                'type': 'opportunity',
                'message': f'High VOI available: {self.voi_bars[0].label}',
                'color': '#2ECC40'
            })
        
        return alerts
    
    def add_expansion(self, hypothesis_id: str, voi_impact: float):
        """Record a new expansion operation"""
        self.active_expansions[hypothesis_id] = voi_impact
        
        marker = ExpandMarker(
            timestamp=time.time(),
            operation=CrmOperation.EXPAND,
            target_id=hypothesis_id,
            voi_impact=voi_impact,
            cost=1.0  # Default cost
        )
        self.expand_markers.append(marker)
    
    def add_collapse(self, hypothesis_id: str):
        """Record a collapse operation"""
        if hypothesis_id in self.active_expansions:
            del self.active_expansions[hypothesis_id]
        
        marker = ExpandMarker(
            timestamp=time.time(),
            operation=CrmOperation.COLLAPSE,
            target_id=hypothesis_id,
            voi_impact=0.0,
            cost=0.0
        )
        self.expand_markers.append(marker)