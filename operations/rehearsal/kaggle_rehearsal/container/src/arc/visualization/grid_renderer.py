"""Panel 1: Grid Display with Animation

Renders ARC grid puzzles including train pairs, test grids, and animated predicted outputs.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from enum import Enum


class AnimationState(Enum):
    IDLE = "idle"
    PLAYING = "playing" 
    PAUSED = "paused"
    COMPLETE = "complete"


@dataclass 
class GridCell:
    """Individual grid cell with color and metadata"""
    color: int
    x: int
    y: int
    highlighted: bool = False
    opacity: float = 1.0


class GridRenderer:
    """Panel 1: ARC grid visualization with animation capabilities"""
    
    # ARC color palette (0-9)
    ARC_COLORS = {
        0: '#000000',  # Black
        1: '#0074D9',  # Blue  
        2: '#FF4136',  # Red
        3: '#2ECC40',  # Green
        4: '#FFDC00',  # Yellow
        5: '#AAAAAA',  # Gray
        6: '#F012BE',  # Magenta
        7: '#FF851B',  # Orange
        8: '#7FDBFF',  # Aqua
        9: '#870C25',  # Maroon
    }
    
    def __init__(self):
        self.train_pairs = []
        self.test_grid = None
        self.predicted_output = None
        self.animation_state = AnimationState.IDLE
        self.animation_step = 0
        self.animation_steps = []
        self.cell_size = 30  # pixels
        self.grid_padding = 10
    
    def update(self, grid_data: Dict[str, Any]):
        """Update grid display with new data"""
        self.train_pairs = grid_data.get('train_pairs', [])
        self.test_grid = grid_data.get('test_grid', None)
        self.predicted_output = grid_data.get('predicted_output', None)
        
        if grid_data.get('animation_active', False) and self.predicted_output:
            self._setup_animation()
    
    def _setup_animation(self):
        """Setup animation steps for predicted output"""
        if not self.predicted_output:
            return
            
        # Create animation frames showing output appearing cell by cell
        grid_array = np.array(self.predicted_output)
        self.animation_steps = []
        
        # Start with empty grid (all zeros)
        empty_grid = np.zeros_like(grid_array)
        self.animation_steps.append(empty_grid.tolist())
        
        # Add frames showing progressive fill
        for i in range(grid_array.shape[0]):
            for j in range(grid_array.shape[1]):
                if grid_array[i, j] != 0:  # Non-background cells
                    frame = self.animation_steps[-1].copy() if self.animation_steps else empty_grid.copy()
                    frame[i][j] = grid_array[i, j]
                    self.animation_steps.append(frame)
        
        # Final frame is complete prediction
        self.animation_steps.append(self.predicted_output)
        self.animation_state = AnimationState.PLAYING
        self.animation_step = 0
    
    def set_animation_step(self, step_data: Any, step_index: int):
        """Set specific animation step"""
        self.animation_step = step_index
        if step_index < len(self.animation_steps):
            # Update current animation frame
            pass
    
    def complete_animation(self):
        """Mark animation as complete"""
        self.animation_state = AnimationState.COMPLETE
        self.animation_step = len(self.animation_steps) - 1 if self.animation_steps else 0
    
    def _render_grid(self, grid: List[List[int]], title: str = "", highlight_cells: List[Tuple[int, int]] = None) -> Dict[str, Any]:
        """Render individual grid as display data"""
        if not grid:
            return {'cells': [], 'width': 0, 'height': 0, 'title': title}
        
        height = len(grid)
        width = len(grid[0]) if height > 0 else 0
        cells = []
        highlight_cells = highlight_cells or []
        
        for y in range(height):
            for x in range(width):
                color_value = grid[y][x] if x < len(grid[y]) else 0
                cells.append(GridCell(
                    color=color_value,
                    x=x,
                    y=y,
                    highlighted=(x, y) in highlight_cells,
                    opacity=1.0
                ))
        
        return {
            'cells': cells,
            'width': width,
            'height': height, 
            'title': title,
            'pixel_width': width * self.cell_size + 2 * self.grid_padding,
            'pixel_height': height * self.cell_size + 2 * self.grid_padding
        }
    
    def _render_train_pairs(self) -> List[Dict[str, Any]]:
        """Render all training pairs"""
        rendered_pairs = []
        
        for i, pair in enumerate(self.train_pairs):
            input_grid = pair.get('input', [])
            output_grid = pair.get('output', [])
            
            rendered_pairs.append({
                'pair_index': i,
                'input': self._render_grid(input_grid, f"Train {i+1} Input"),
                'output': self._render_grid(output_grid, f"Train {i+1} Output")
            })
        
        return rendered_pairs
    
    def _render_test_section(self) -> Dict[str, Any]:
        """Render test grid and predicted output"""
        test_data = {
            'test_input': self._render_grid(self.test_grid, "Test Input") if self.test_grid else None,
            'predicted_output': None,
            'animation_active': self.animation_state != AnimationState.IDLE
        }
        
        # Show current animation frame or final prediction
        if self.animation_state == AnimationState.PLAYING and self.animation_steps:
            current_frame = self.animation_steps[min(self.animation_step, len(self.animation_steps) - 1)]
            test_data['predicted_output'] = self._render_grid(current_frame, "Predicted Output (Animating)")
        elif self.predicted_output:
            test_data['predicted_output'] = self._render_grid(self.predicted_output, "Predicted Output")
        
        return test_data
    
    def render(self) -> Dict[str, Any]:
        """Render complete grid panel display"""
        return {
            'panel_type': 'grid_display',
            'train_pairs': self._render_train_pairs(),
            'test_section': self._render_test_section(),
            'animation_state': self.animation_state.value,
            'animation_progress': self.animation_step / max(len(self.animation_steps) - 1, 1) if self.animation_steps else 0,
            'color_palette': self.ARC_COLORS,
            'layout': {
                'cell_size': self.cell_size,
                'padding': self.grid_padding,
                'max_grid_width': 400,
                'max_grid_height': 400
            }
        }
    
    def get_grid_bounds(self, grid: List[List[int]]) -> Dict[str, int]:
        """Get pixel boundaries of a rendered grid"""
        if not grid:
            return {'width': 0, 'height': 0}
        
        height = len(grid)
        width = len(grid[0]) if height > 0 else 0
        
        return {
            'width': width * self.cell_size + 2 * self.grid_padding,
            'height': height * self.cell_size + 2 * self.grid_padding
        }
    
    def pause_animation(self):
        """Pause current animation"""
        if self.animation_state == AnimationState.PLAYING:
            self.animation_state = AnimationState.PAUSED
    
    def resume_animation(self):
        """Resume paused animation"""
        if self.animation_state == AnimationState.PAUSED:
            self.animation_state = AnimationState.PLAYING
    
    def reset_animation(self):
        """Reset animation to beginning"""
        self.animation_state = AnimationState.IDLE
        self.animation_step = 0
    
    def render_grid(self, ax, grid_data, title=""):
        """Render grid directly to matplotlib axis"""
        import matplotlib.pyplot as plt
        
        if isinstance(grid_data, np.ndarray):
            grid = grid_data
        else:
            grid = np.array(grid_data)
        
        # Create color map from ARC colors
        colors = [self.ARC_COLORS[i] for i in range(10)]
        
        # Display the grid
        ax.imshow(grid, cmap='tab10', vmin=0, vmax=9, aspect='equal')
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add grid lines
        for i in range(grid.shape[0] + 1):
            ax.axhline(i - 0.5, color='black', linewidth=1)
        for j in range(grid.shape[1] + 1):
            ax.axvline(j - 0.5, color='black', linewidth=1)