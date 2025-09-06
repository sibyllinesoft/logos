"""ARC Visualization System - 4-Panel Layout with Replay Controller

Core visualization components for ARC puzzle solving demos:
- Panel 1: Grid display with animation
- Panel 2: Hypothesis/program sketches 
- Panel 3: VOI/CRM monitoring
- Panel 4: Safety metrics dashboard
- Replay controller for session recording/playback
"""

from .panel_system import PanelSystem
from .grid_renderer import GridRenderer
from .hypothesis_display import HypothesisDisplay
from .voi_crm_monitor import VoiCrmMonitor
from .safety_dashboard import SafetyDashboard
from .replay_controller import ReplayController

__all__ = [
    'PanelSystem',
    'GridRenderer',
    'HypothesisDisplay', 
    'VoiCrmMonitor',
    'SafetyDashboard',
    'ReplayController'
]