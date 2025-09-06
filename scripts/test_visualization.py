#!/usr/bin/env python3
"""Test visualization demonstration for the ARC synthesis system."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from arc.visualization import (
    PanelSystem, 
    GridRenderer, 
    HypothesisDisplay, 
    VoiCrmMonitor, 
    SafetyDashboard, 
    ReplayController
)

# Simple data structures for testing
@dataclass
class Grid:
    """Simple grid representation."""
    data: np.ndarray
    
@dataclass 
class Task:
    """Simple task representation."""
    train_pairs: List[Tuple[Grid, Grid]]
    test_input: Grid
    
@dataclass
class MDLScore:
    """MDL scoring data."""
    program_length: float
    data_compression: float
    total: float
    
@dataclass
class ProgramSketch:
    """Program sketch representation."""
    name: str
    code: str
    mdl_score: MDLScore
    confidence: float
    
@dataclass
class SynthesisResult:
    """Synthesis result container."""
    task: Task
    program_sketches: List[ProgramSketch]
    predicted_output: Grid
    confidence: float
    
@dataclass
class DominanceMargin:
    """Safety dominance margin."""
    margin: float
    confidence: float
    is_safe: bool
    
@dataclass
class MemoryPressure:
    """Memory pressure monitoring."""
    current_usage: float
    peak_usage: float
    critical_threshold: float
    gc_pressure: float
    sketch_count: int
    memory_trend: str


def create_sample_grid(pattern: str = "default") -> Grid:
    """Create sample grids with different patterns."""
    if pattern == "checker":
        data = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1]
        ])
    elif pattern == "cross":
        data = np.array([
            [0, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 1, 1, 0]
        ])
    elif pattern == "border":
        data = np.array([
            [2, 2, 2, 2],
            [2, 0, 0, 2],
            [2, 0, 0, 2],
            [2, 2, 2, 2]
        ])
    else:
        data = np.array([
            [1, 2, 1],
            [0, 1, 0],
            [2, 0, 2]
        ])
    
    return Grid(data)


def create_sample_task() -> Task:
    """Create a sample ARC task with train/test pairs."""
    # Create training pairs
    train_inputs = [
        create_sample_grid("checker"),
        create_sample_grid("cross")
    ]
    train_outputs = [
        create_sample_grid("border"),
        create_sample_grid("default")
    ]
    
    # Create test input
    test_input = create_sample_grid("checker")
    
    return Task(
        train_pairs=list(zip(train_inputs, train_outputs)),
        test_input=test_input
    )


def create_sample_program_sketches() -> list[ProgramSketch]:
    """Create sample program sketches with MDL scores."""
    sketches = []
    
    # Sketch 1: Simple transformation
    sketch1 = ProgramSketch(
        name="border_transform",
        code="def transform(grid): return add_border(grid, color=2)",
        mdl_score=MDLScore(
            program_length=15.2,
            data_compression=8.7,
            total=23.9
        ),
        confidence=0.85
    )
    sketches.append(sketch1)
    
    # Sketch 2: Pattern detection
    sketch2 = ProgramSketch(
        name="pattern_flip",
        code="def transform(grid): return flip_pattern(detect_pattern(grid))",
        mdl_score=MDLScore(
            program_length=22.1,
            data_compression=12.3,
            total=34.4
        ),
        confidence=0.72
    )
    sketches.append(sketch2)
    
    # Sketch 3: Color mapping
    sketch3 = ProgramSketch(
        name="color_map",
        code="def transform(grid): return map_colors(grid, {0:2, 1:0, 2:1})",
        mdl_score=MDLScore(
            program_length=18.6,
            data_compression=15.1,
            total=33.7
        ),
        confidence=0.68
    )
    sketches.append(sketch3)
    
    return sketches


def create_sample_voi_data() -> dict:
    """Create sample Value of Information data."""
    return {
        'exploration_branches': ['pattern_A', 'pattern_B', 'color_transform', 'spatial_ops'],
        'voi_scores': [0.85, 0.72, 0.45, 0.31],
        'computational_costs': [12.3, 8.7, 15.2, 22.1],
        'expected_utility': [0.78, 0.65, 0.38, 0.25]
    }


def create_sample_memory_pressure() -> MemoryPressure:
    """Create sample memory pressure data."""
    return MemoryPressure(
        current_usage=0.67,
        peak_usage=0.83,
        critical_threshold=0.90,
        gc_pressure=0.45,
        sketch_count=127,
        memory_trend="increasing"
    )


def create_sample_safety_data() -> dict:
    """Create sample safety monitoring data."""
    return {
        'dominance_margins': [
            DominanceMargin(margin=0.23, confidence=0.89, is_safe=True),
            DominanceMargin(margin=0.15, confidence=0.76, is_safe=True),
            DominanceMargin(margin=0.08, confidence=0.65, is_safe=False),
        ],
        'convergence_metrics': {
            'iterations': 45,
            'stability_score': 0.78,
            'oscillation_detected': False
        },
        'resource_limits': {
            'time_remaining': 0.62,
            'memory_available': 0.33,
            'computation_budget': 0.45
        }
    }


def test_panel_1():
    """Test Panel 1: Task visualization with predicted output."""
    print("=== Testing Panel 1: Task Visualization ===")
    
    task = create_sample_task()
    predicted_output = create_sample_grid("border")
    
    # Create grid renderer
    renderer = GridRenderer()
    
    # Create the dashboard
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Panel 1: Task Visualization with Prediction", fontsize=16)
    
    # Render training pairs
    for i, (input_grid, output_grid) in enumerate(task.train_pairs[:2]):
        if i < 2:  # Only show first 2 training pairs
            renderer.render_grid(axes[0, i*2], input_grid.data, title=f"Train Input {i+1}")
            renderer.render_grid(axes[0, i*2+1], output_grid.data, title=f"Train Output {i+1}")
    
    # Render test input and predicted output
    renderer.render_grid(axes[1, 0], task.test_input.data, title="Test Input")
    renderer.render_grid(axes[1, 1], predicted_output.data, title="Predicted Output")
    
    # Hide unused axes
    for i in range(2, 4):
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('test_panel_1.png', dpi=150, bbox_inches='tight')
    print("✓ Panel 1 visualization saved as test_panel_1.png")
    plt.close()


def test_panel_2():
    """Test Panel 2: Program sketches with MDL scores."""
    print("\n=== Testing Panel 2: Program Sketches ===")
    
    sketches = create_sample_program_sketches()
    
    # Create hypothesis display
    display = HypothesisDisplay()
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    fig.suptitle("Panel 2: Top-K Program Sketches with MDL Scores", fontsize=16)
    
    display.render_hypotheses(ax, sketches, top_k=3)
    
    plt.tight_layout()
    plt.savefig('test_panel_2.png', dpi=150, bbox_inches='tight')
    print("✓ Panel 2 visualization saved as test_panel_2.png")
    plt.close()


def test_panel_3():
    """Test Panel 3: VOI and memory monitoring."""
    print("\n=== Testing Panel 3: VOI and Memory Monitoring ===")
    
    voi_data = create_sample_voi_data()
    memory_pressure = create_sample_memory_pressure()
    
    # Create VOI/CRM monitor
    monitor = VoiCrmMonitor()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle("Panel 3: VOI Analysis and Memory Monitoring", fontsize=16)
    
    monitor.render_voi_analysis(ax1, voi_data)
    monitor.render_memory_pressure(ax2, memory_pressure)
    
    plt.tight_layout()
    plt.savefig('test_panel_3.png', dpi=150, bbox_inches='tight')
    print("✓ Panel 3 visualization saved as test_panel_3.png")
    plt.close()


def test_panel_4():
    """Test Panel 4: Safety dashboard."""
    print("\n=== Testing Panel 4: Safety Dashboard ===")
    
    safety_data = create_sample_safety_data()
    
    # Create safety dashboard
    dashboard = SafetyDashboard()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Panel 4: Safety Dashboard with Dominance Margins", fontsize=16)
    
    dashboard.render_safety_metrics(axes, safety_data)
    
    plt.tight_layout()
    plt.savefig('test_panel_4.png', dpi=150, bbox_inches='tight')
    print("✓ Panel 4 visualization saved as test_panel_4.png")
    plt.close()


def test_unified_dashboard():
    """Test the complete unified dashboard."""
    print("\n=== Testing Unified Dashboard ===")
    
    # Create all sample data
    task = create_sample_task()
    predicted_output = create_sample_grid("border")
    sketches = create_sample_program_sketches()
    voi_data = create_sample_voi_data()
    memory_pressure = create_sample_memory_pressure()
    safety_data = create_sample_safety_data()
    
    # Create synthesis result
    synthesis_result = SynthesisResult(
        task=task,
        program_sketches=sketches,
        predicted_output=predicted_output,
        confidence=0.85
    )
    
    # Create unified 4-panel dashboard using PanelSystem
    panel_system = PanelSystem()
    
    fig = panel_system.create_dashboard(
        task=task,
        predicted_output=predicted_output,
        program_sketches=sketches,
        voi_data=voi_data,
        memory_pressure=memory_pressure,
        safety_data=safety_data
    )
    
    plt.savefig('test_unified_dashboard.png', dpi=150, bbox_inches='tight')
    print("✓ Unified dashboard saved as test_unified_dashboard.png")
    plt.close()


def test_replay_controller():
    """Test the replay controller functionality."""
    print("\n=== Testing Replay Controller ===")
    
    # Create sample synthesis states
    states = []
    for i in range(5):
        task = create_sample_task()
        sketches = create_sample_program_sketches()
        predicted_output = create_sample_grid("border")
        
        # Modify sketches slightly for each state
        for sketch in sketches:
            sketch.confidence *= (0.9 + i * 0.02)
        
        states.append({
            'task': task,
            'predicted_output': predicted_output,
            'program_sketches': sketches,
            'voi_data': create_sample_voi_data(),
            'memory_pressure': create_sample_memory_pressure(),
            'safety_data': create_sample_safety_data(),
            'timestamp': f"Step {i+1}",
            'confidence': 0.7 + i * 0.05
        })
    
    # Test replay controller
    controller = ReplayController(states)
    
    print(f"✓ Replay controller initialized with {len(states)} states")
    print(f"✓ Current state: {controller.current_index + 1}/{len(states)}")
    
    # Test navigation methods
    if hasattr(controller, 'next'):
        controller.next()
        print(f"✓ After next(): {controller.current_index + 1}/{len(states)}")
    
    if hasattr(controller, 'previous'):
        controller.previous()
        print(f"✓ After previous(): {controller.current_index + 1}/{len(states)}")
    
    if hasattr(controller, 'jump_to'):
        controller.jump_to(3)
        print(f"✓ After jump_to(3): {controller.current_index + 1}/{len(states)}")
    
    # Create a snapshot of the current state using PanelSystem
    current_state = controller.current_state()
    panel_system = PanelSystem()
    
    fig = panel_system.create_dashboard(
        task=current_state['task'],
        predicted_output=current_state['predicted_output'],
        program_sketches=current_state['program_sketches'],
        voi_data=current_state['voi_data'],
        memory_pressure=current_state['memory_pressure'],
        safety_data=current_state['safety_data']
    )
    
    plt.savefig('test_replay_state.png', dpi=150, bbox_inches='tight')
    print("✓ Replay state visualization saved as test_replay_state.png")
    plt.close()


def run_all_tests():
    """Run all visualization tests."""
    print("🚀 Starting ARC Visualization System Tests\n")
    
    try:
        test_panel_1()
        test_panel_2()
        test_panel_3()
        test_panel_4()
        test_unified_dashboard()
        test_replay_controller()
        
        print("\n" + "="*50)
        print("🎉 ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\nGenerated files:")
        print("  • test_panel_1.png - Task visualization")
        print("  • test_panel_2.png - Program sketches")
        print("  • test_panel_3.png - VOI and memory monitoring")
        print("  • test_panel_4.png - Safety dashboard")
        print("  • test_unified_dashboard.png - Complete dashboard")
        print("  • test_replay_state.png - Replay controller demo")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)