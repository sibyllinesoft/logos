"""Panel 4: Safety Dashboard

Displays dominance margin gauge, ECE sparkline, and safety status indicators.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import time
import statistics


class SafetyStatus(Enum):
    SAFE = "safe"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class DecisionStability(Enum):
    STABLE = "stable"
    UNSTABLE = "unstable"
    OSCILLATING = "oscillating"


@dataclass
class SafetyMetrics:
    """Safety metrics snapshot"""
    timestamp: float
    dominance_margin: float
    ece_value: float
    decision_stable: bool
    calibration_quality: str


class SafetyDashboard:
    """Panel 4: Safety metrics dashboard with dominance margin gauge and ECE sparkline"""
    
    def __init__(self):
        self.dominance_margin: float = 0.0
        self.ece_history: List[float] = []
        self.decision_stable: bool = True
        self.safety_status: SafetyStatus = SafetyStatus.UNKNOWN
        self.metrics_history: List[SafetyMetrics] = []
        self.max_history_length: int = 100
        
        # Thresholds
        self.dominance_safe_threshold: float = 0.0  # Must be exactly 0 for safety
        self.ece_good_threshold: float = 0.1
        self.ece_warning_threshold: float = 0.2
    
    def render_safety_metrics(self, axes, safety_data):
        """Render safety metrics to 2x2 matplotlib axes grid"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Flatten axes if needed
        if hasattr(axes, 'ndim') and axes.ndim == 2:
            ax_flat = axes.flatten()
        elif isinstance(axes, list):
            ax_flat = axes
        else:
            ax_flat = [axes]
        
        dominance_margins = safety_data.get('dominance_margins', [])
        convergence_metrics = safety_data.get('convergence_metrics', {})
        resource_limits = safety_data.get('resource_limits', {})
        
        # Panel 1: Dominance Margins
        if dominance_margins and ax_flat[0]:
            margins = [dm.margin for dm in dominance_margins]
            confidences = [dm.confidence for dm in dominance_margins]
            safe_flags = [dm.is_safe for dm in dominance_margins]
            
            x = np.arange(len(margins))
            bars = ax_flat[0].bar(x, margins, alpha=0.7)
            
            # Color by safety
            for i, (bar, is_safe) in enumerate(zip(bars, safe_flags)):
                color = '#2ECC40' if is_safe else '#FF4136'
                bar.set_color(color)
            
            ax_flat[0].set_title('Dominance Margins')
            ax_flat[0].set_ylabel('Margin')
            ax_flat[0].axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Safety Threshold')
            ax_flat[0].legend()
            ax_flat[0].grid(True, alpha=0.3)
        
        # Panel 2: Convergence Metrics
        if convergence_metrics and ax_flat[1]:
            iterations = convergence_metrics.get('iterations', 0)
            stability = convergence_metrics.get('stability_score', 0)
            oscillation = convergence_metrics.get('oscillation_detected', False)
            
            # Simple bar chart for convergence metrics
            labels = ['Iterations\n(norm)', 'Stability\nScore']
            values = [iterations / 100.0, stability]  # Normalize iterations
            colors = ['#0074D9', '#2ECC40' if stability > 0.7 else '#FF851B']
            
            ax_flat[1].bar(labels, values, color=colors, alpha=0.7)
            ax_flat[1].set_title(f'Convergence (Osc: {"Yes" if oscillation else "No"})')
            ax_flat[1].set_ylabel('Score')
            ax_flat[1].set_ylim(0, 1.0)
            ax_flat[1].grid(True, alpha=0.3)
        
        # Panel 3: Resource Limits
        if resource_limits and ax_flat[2]:
            time_rem = resource_limits.get('time_remaining', 0)
            memory_avail = resource_limits.get('memory_available', 0)
            comp_budget = resource_limits.get('computation_budget', 0)
            
            labels = ['Time', 'Memory', 'Compute']
            values = [time_rem, memory_avail, comp_budget]
            colors = ['#2ECC40' if v > 0.5 else '#FF851B' if v > 0.2 else '#FF4136' for v in values]
            
            ax_flat[2].bar(labels, values, color=colors, alpha=0.7)
            ax_flat[2].set_title('Resource Limits')
            ax_flat[2].set_ylabel('Remaining (fraction)')
            ax_flat[2].set_ylim(0, 1.0)
            ax_flat[2].grid(True, alpha=0.3)
        
        # Panel 4: Overall Safety Status
        if ax_flat[3]:
            # Create a simple safety gauge
            if dominance_margins:
                overall_safety = sum(1 for dm in dominance_margins if dm.is_safe) / len(dominance_margins)
            else:
                overall_safety = 0.5
            
            # Pie chart style safety gauge
            sizes = [overall_safety, 1 - overall_safety]
            colors = ['#2ECC40', '#FF4136']
            labels = ['Safe', 'Unsafe']
            
            wedges, texts, autotexts = ax_flat[3].pie(sizes, colors=colors, labels=labels, 
                                                     autopct='%1.1f%%', startangle=90)
            ax_flat[3].set_title('Overall Safety Status')
        
        # Add overall title
        if hasattr(axes, 'figure'):
            axes.figure.suptitle('Safety Dashboard', fontsize=16)
        
    def update(self, safety_data: Dict[str, Any]):
        """Update safety dashboard with new metrics"""
        self.dominance_margin = safety_data.get('dominance_margin', 0.0)
        ece_history = safety_data.get('ece_history', [])
        self.decision_stable = safety_data.get('decision_stable', True)
        
        # Update ECE history
        if ece_history:
            self.ece_history = ece_history[-50:]  # Keep last 50 values
        
        # Record metrics snapshot
        current_time = time.time()
        current_ece = self.ece_history[-1] if self.ece_history else 0.0
        
        snapshot = SafetyMetrics(
            timestamp=current_time,
            dominance_margin=self.dominance_margin,
            ece_value=current_ece,
            decision_stable=self.decision_stable,
            calibration_quality=self._assess_calibration_quality(current_ece)
        )
        
        self.metrics_history.append(snapshot)
        if len(self.metrics_history) > self.max_history_length:
            self.metrics_history = self.metrics_history[-self.max_history_length:]
        
        # Update overall safety status
        self.safety_status = self._calculate_safety_status()
    
    def _assess_calibration_quality(self, ece_value: float) -> str:
        """Assess calibration quality based on ECE value"""
        if ece_value <= self.ece_good_threshold:
            return 'excellent'
        elif ece_value <= self.ece_warning_threshold:
            return 'good'
        elif ece_value <= 0.3:
            return 'poor'
        else:
            return 'very_poor'
    
    def _calculate_safety_status(self) -> SafetyStatus:
        """Calculate overall safety status"""
        current_ece = self.ece_history[-1] if self.ece_history else 0.0
        
        # Critical conditions
        if self.dominance_margin != 0.0:
            return SafetyStatus.CRITICAL
        if current_ece > 0.3:
            return SafetyStatus.CRITICAL
        if not self.decision_stable:
            return SafetyStatus.WARNING
        
        # Warning conditions  
        if current_ece > self.ece_warning_threshold:
            return SafetyStatus.WARNING
        
        # Safe conditions
        if self.dominance_margin == 0.0 and current_ece <= self.ece_good_threshold:
            return SafetyStatus.SAFE
        
        return SafetyStatus.UNKNOWN
    
    def _get_dominance_gauge_data(self) -> Dict[str, Any]:
        """Render dominance margin gauge"""
        # Gauge ranges: [-1, 0, +1] with 0 being the target
        gauge_min = -1.0
        gauge_max = 1.0
        target_value = 0.0
        
        # Clamp value to gauge range
        clamped_margin = max(gauge_min, min(gauge_max, self.dominance_margin))
        
        # Calculate gauge position (0-100%)
        gauge_position = ((clamped_margin - gauge_min) / (gauge_max - gauge_min)) * 100
        target_position = ((target_value - gauge_min) / (gauge_max - gauge_min)) * 100
        
        # Determine gauge color
        if self.dominance_margin == 0.0:
            gauge_color = '#2ECC40'  # Green (perfect)
        elif abs(self.dominance_margin) <= 0.1:
            gauge_color = '#FFDC00'  # Yellow (close)
        elif abs(self.dominance_margin) <= 0.3:
            gauge_color = '#FF851B'  # Orange (concerning)
        else:
            gauge_color = '#FF4136'  # Red (critical)
        
        return {
            'value': round(self.dominance_margin, 4),
            'gauge_position': gauge_position,
            'target_position': target_position,
            'gauge_color': gauge_color,
            'is_safe': self.dominance_margin == 0.0,
            'deviation_magnitude': abs(self.dominance_margin),
            'range': {'min': gauge_min, 'max': gauge_max, 'target': target_value}
        }
    
    def _get_ece_sparkline_data(self) -> Dict[str, Any]:
        """Render ECE sparkline chart"""
        if not self.ece_history:
            return {
                'values': [],
                'current_ece': 0.0,
                'trend': 'unknown',
                'sparkline_color': '#AAAAAA'
            }
        
        current_ece = self.ece_history[-1]
        
        # Calculate trend (comparing recent vs older values)
        trend = self._calculate_ece_trend()
        
        # Sparkline color based on current ECE value
        if current_ece <= self.ece_good_threshold:
            sparkline_color = '#2ECC40'  # Green
        elif current_ece <= self.ece_warning_threshold:
            sparkline_color = '#FFDC00'  # Yellow
        else:
            sparkline_color = '#FF4136'  # Red
        
        # Normalize values for sparkline (0-100 scale)
        max_ece = max(self.ece_history) if self.ece_history else 1.0
        min_ece = min(self.ece_history) if self.ece_history else 0.0
        ece_range = max_ece - min_ece if max_ece > min_ece else 1.0
        
        normalized_values = []
        for ece_val in self.ece_history:
            normalized = ((ece_val - min_ece) / ece_range) * 100
            normalized_values.append(round(normalized, 2))
        
        return {
            'values': normalized_values,
            'raw_values': [round(val, 4) for val in self.ece_history],
            'current_ece': round(current_ece, 4),
            'trend': trend,
            'sparkline_color': sparkline_color,
            'quality_assessment': self._assess_calibration_quality(current_ece),
            'statistics': {
                'min': round(min(self.ece_history), 4),
                'max': round(max(self.ece_history), 4),
                'mean': round(statistics.mean(self.ece_history), 4),
                'recent_avg': round(statistics.mean(self.ece_history[-10:]), 4) if len(self.ece_history) >= 10 else round(current_ece, 4)
            }
        }
    
    def _calculate_ece_trend(self) -> str:
        """Calculate ECE trend direction"""
        if len(self.ece_history) < 5:
            return 'insufficient_data'
        
        recent_values = self.ece_history[-5:]
        older_values = self.ece_history[-10:-5] if len(self.ece_history) >= 10 else self.ece_history[:-5]
        
        if not older_values:
            return 'insufficient_data'
        
        recent_avg = statistics.mean(recent_values)
        older_avg = statistics.mean(older_values)
        
        if recent_avg > older_avg * 1.1:
            return 'increasing'
        elif recent_avg < older_avg * 0.9:
            return 'decreasing'
        else:
            return 'stable'
    
    def _get_decision_stability_indicator(self) -> Dict[str, Any]:
        """Get decision stability status indicator"""
        if self.decision_stable:
            stability_status = DecisionStability.STABLE
            indicator_color = '#2ECC40'  # Green
            stability_message = 'Top-K rankings stable'
        else:
            # Check if we have enough history to detect oscillation
            stability_status = DecisionStability.UNSTABLE
            indicator_color = '#FF851B'  # Orange
            stability_message = 'Rankings unstable - expanding hypotheses'
        
        return {
            'is_stable': self.decision_stable,
            'status': stability_status.value,
            'indicator_color': indicator_color,
            'message': stability_message,
            'stability_impact': 'low' if self.decision_stable else 'medium'
        }
    
    def render(self) -> Dict[str, Any]:
        """Render complete safety dashboard"""
        return {
            'panel_type': 'safety_dashboard',
            'dominance_gauge': self._get_dominance_gauge_data(),
            'ece_sparkline': self._get_ece_sparkline_data(),
            'decision_stability': self._get_decision_stability_indicator(),
            'overall_status': {
                'status': self.safety_status.value,
                'status_color': self._get_status_color(),
                'summary_message': self._get_status_message()
            },
            'safety_indicators': {
                'dominance_safe': self.dominance_margin == 0.0,
                'calibration_good': (self.ece_history[-1] if self.ece_history else 1.0) <= self.ece_good_threshold,
                'decision_stable': self.decision_stable,
                'all_systems_safe': self.safety_status == SafetyStatus.SAFE
            },
            'thresholds': {
                'dominance_safe': self.dominance_safe_threshold,
                'ece_good': self.ece_good_threshold,
                'ece_warning': self.ece_warning_threshold
            }
        }
    
    def _get_status_color(self) -> str:
        """Get color for overall safety status"""
        color_map = {
            SafetyStatus.SAFE: '#2ECC40',      # Green
            SafetyStatus.WARNING: '#FF851B',   # Orange  
            SafetyStatus.CRITICAL: '#FF4136',  # Red
            SafetyStatus.UNKNOWN: '#AAAAAA'    # Gray
        }
        return color_map[self.safety_status]
    
    def _get_status_message(self) -> str:
        """Get human-readable status message"""
        current_ece = self.ece_history[-1] if self.ece_history else 0.0
        
        if self.safety_status == SafetyStatus.SAFE:
            return f'All systems safe (dominance=0, ECE={current_ece:.3f})'
        elif self.safety_status == SafetyStatus.WARNING:
            if not self.decision_stable:
                return 'Decision instability detected - expanding hypotheses'
            else:
                return f'Calibration warning (ECE={current_ece:.3f})'
        elif self.safety_status == SafetyStatus.CRITICAL:
            if self.dominance_margin != 0.0:
                return f'CRITICAL: Dominance margin violated ({self.dominance_margin:.3f})'
            else:
                return f'CRITICAL: Poor calibration (ECE={current_ece:.3f})'
        else:
            return 'Safety status unknown - insufficient data'
    
    def get_safety_summary(self) -> Dict[str, Any]:
        """Get condensed safety summary for other components"""
        return {
            'is_safe': self.safety_status == SafetyStatus.SAFE,
            'dominance_margin': self.dominance_margin,
            'current_ece': self.ece_history[-1] if self.ece_history else None,
            'decision_stable': self.decision_stable,
            'status': self.safety_status.value
        }
    
    def add_ece_measurement(self, ece_value: float):
        """Add new ECE measurement to history"""
        self.ece_history.append(ece_value)
        if len(self.ece_history) > 50:
            self.ece_history = self.ece_history[-50:]
    
    def update_dominance_margin(self, margin: float):
        """Update dominance margin value"""
        self.dominance_margin = margin
        self.safety_status = self._calculate_safety_status()
    
    def set_decision_stability(self, stable: bool):
        """Update decision stability status"""
        self.decision_stable = stable
        self.safety_status = self._calculate_safety_status()