"""4-Panel Layout Management System

Manages the core visualization layout: grid display, hypothesis, VOI/CRM monitoring, and safety dashboard.
"""

from typing import Dict, Any, Optional, Tuple
import asyncio
from dataclasses import dataclass
from enum import Enum

from .grid_renderer import GridRenderer
from .hypothesis_display import HypothesisDisplay
from .voi_crm_monitor import VoiCrmMonitor
from .safety_dashboard import SafetyDashboard
from .replay_controller import ReplayController


class PanelLayout(Enum):
    QUAD = "2x2"
    HORIZONTAL = "1x4" 
    VERTICAL = "4x1"


@dataclass
class PanelState:
    """Current state of all panels"""
    grid_data: Optional[Dict[str, Any]] = None
    hypotheses: Optional[list] = None
    voi_crm_data: Optional[Dict[str, Any]] = None
    safety_metrics: Optional[Dict[str, Any]] = None
    timestamp: float = 0.0


class PanelSystem:
    """Core 4-panel visualization system orchestrator"""
    
    def __init__(self, layout: PanelLayout = PanelLayout.QUAD):
        self.layout = layout
        self.panels: Dict[str, Any] = {}
        self.current_state = PanelState()
        self.replay_controller = ReplayController()
        self._initialize_panels()
    
    def _initialize_panels(self):
        """Initialize all four visualization panels"""
        self.panels = {
            'grid': GridRenderer(),
            'hypothesis': HypothesisDisplay(),
            'voi_crm': VoiCrmMonitor(), 
            'safety': SafetyDashboard()
        }
    
    def update_grid_panel(self, train_pairs: list, test_grid: list, predicted_output: Optional[list] = None):
        """Update Panel 1: Grid display with train pairs, test grid, and animated prediction"""
        grid_data = {
            'train_pairs': train_pairs,
            'test_grid': test_grid,
            'predicted_output': predicted_output,
            'animation_active': predicted_output is not None
        }
        self.current_state.grid_data = grid_data
        self.panels['grid'].update(grid_data)
        self._record_state_change()
    
    def update_hypothesis_panel(self, hypotheses: list, mdl_scores: list, credences: list):
        """Update Panel 2: Top-K program sketches with MDL scores and credences"""
        hypothesis_data = {
            'programs': hypotheses,
            'mdl_scores': mdl_scores,
            'credences': credences,
            'top_k': min(len(hypotheses), 5)  # Show top 5
        }
        self.current_state.hypotheses = hypothesis_data
        self.panels['hypothesis'].update(hypothesis_data)
        self._record_state_change()
    
    def update_voi_crm_panel(self, voi_bars: Dict[str, float], expand_markers: list, 
                           memory_pressure: float, gc_threshold: float = 7200):
        """Update Panel 3: VOI bars, collapse/expand markers, memory pressure strip"""
        voi_data = {
            'voi_bars': voi_bars,
            'expand_markers': expand_markers,
            'memory_pressure': memory_pressure,
            'gc_threshold': gc_threshold,
            'memory_critical': memory_pressure > 0.8 * gc_threshold
        }
        self.current_state.voi_crm_data = voi_data
        self.panels['voi_crm'].update(voi_data)
        self._record_state_change()
    
    def update_safety_panel(self, dominance_margin: float, ece_history: list, 
                          decision_stable: bool = True):
        """Update Panel 4: Dominance margin gauge and ECE sparkline"""
        safety_data = {
            'dominance_margin': dominance_margin,
            'ece_history': ece_history,
            'decision_stable': decision_stable,
            'safety_status': 'SAFE' if dominance_margin == 0 else 'WARNING'
        }
        self.current_state.safety_metrics = safety_data
        self.panels['safety'].update(safety_data)
        self._record_state_change()
    
    def get_panel_dimensions(self) -> Dict[str, Tuple[int, int, int, int]]:
        """Get layout dimensions for each panel (x, y, width, height)"""
        if self.layout == PanelLayout.QUAD:
            return {
                'grid': (0, 0, 50, 50),       # Top-left
                'hypothesis': (50, 0, 50, 50), # Top-right  
                'voi_crm': (0, 50, 50, 50),   # Bottom-left
                'safety': (50, 50, 50, 50)    # Bottom-right
            }
        elif self.layout == PanelLayout.HORIZONTAL:
            return {
                'grid': (0, 0, 25, 100),
                'hypothesis': (25, 0, 25, 100),
                'voi_crm': (50, 0, 25, 100),
                'safety': (75, 0, 25, 100)
            }
        else:  # VERTICAL
            return {
                'grid': (0, 0, 100, 25),
                'hypothesis': (0, 25, 100, 25),
                'voi_crm': (0, 50, 100, 25),
                'safety': (0, 75, 100, 25)
            }
    
    def render_all_panels(self) -> Dict[str, Any]:
        """Render all panels and return combined display data"""
        dimensions = self.get_panel_dimensions()
        rendered_panels = {}
        
        for panel_name, panel in self.panels.items():
            x, y, w, h = dimensions[panel_name]
            rendered_panels[panel_name] = {
                'content': panel.render(),
                'bounds': {'x': x, 'y': y, 'width': w, 'height': h}
            }
        
        return {
            'panels': rendered_panels,
            'layout': self.layout.value,
            'timestamp': self.current_state.timestamp
        }
    
    def _record_state_change(self):
        """Record current state for replay functionality"""
        import time
        self.current_state.timestamp = time.time()
        self.replay_controller.record_state(self.current_state)
    
    def create_dashboard(self, task, predicted_output, program_sketches, voi_data, memory_pressure, safety_data):
        """Create unified 4-panel matplotlib dashboard"""
        import matplotlib.pyplot as plt
        
        # Create 2x2 subplot layout
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('ARC Synthesis System - Unified Dashboard', fontsize=16)
        
        # Panel 1: Grid display (top-left)
        ax1 = axes[0, 0]
        ax1.set_title('Grid Visualization')
        if task and task.train_pairs:
            # For simplicity, just show the first training pair and test
            if len(task.train_pairs) > 0:
                train_input = task.train_pairs[0][0].data
                self.panels['grid'].render_grid(ax1, train_input, 'Train Input → Test')
        
        # Panel 2: Program sketches (top-right)
        ax2 = axes[0, 1]
        if program_sketches:
            self.panels['hypothesis'].render_hypotheses(ax2, program_sketches)
        else:
            ax2.text(0.5, 0.5, 'No program sketches', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Program Sketches')
        
        # Panel 3: VOI and Memory (bottom-left)  
        ax3 = axes[1, 0]
        if voi_data:
            self.panels['voi_crm'].render_voi_analysis(ax3, voi_data)
        else:
            ax3.text(0.5, 0.5, 'No VOI data', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('VOI Analysis')
        
        # Panel 4: Safety dashboard (bottom-right)
        ax4 = axes[1, 1]
        if safety_data:
            # Create mini 2x2 for safety sub-panels
            from matplotlib.gridspec import GridSpec
            gs = GridSpec(2, 2, figure=fig, left=0.55, right=0.95, bottom=0.1, top=0.48)
            safety_axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
            self.panels['safety'].render_safety_metrics(safety_axes, safety_data)
            ax4.remove()  # Remove the original axis since we created sub-axes
        else:
            ax4.text(0.5, 0.5, 'No safety data', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Safety Dashboard')
        
        plt.tight_layout()
        return fig
    
    async def animate_prediction(self, prediction_steps: list, step_duration: float = 0.5):
        """Animate predicted output step by step in grid panel"""
        for i, step in enumerate(prediction_steps):
            self.panels['grid'].set_animation_step(step, i)
            await asyncio.sleep(step_duration)
        self.panels['grid'].complete_animation()
    
    def get_current_state(self) -> PanelState:
        """Get current state of all panels"""
        return self.current_state
    
    def set_layout(self, layout: PanelLayout):
        """Change panel layout arrangement"""
        self.layout = layout
        # Trigger re-render with new dimensions
        self.render_all_panels()