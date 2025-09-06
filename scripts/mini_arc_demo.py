#!/usr/bin/env python3
"""
Mini-ARC demo with 4-panel visualization.

This script provides a focused demonstration of the ARC system with
visual output, showing the input, expected output, predicted output,
and program synthesis process in a 4-panel layout.
"""

import numpy as np
import time
import json
import logging
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.arc.primitives import DSLPrimitive, Grid, apply_primitive
from src.arc.beam_search import BeamSearch, ProgramNode
from src.arc.voi_chooser import VOIChooser
from src.arc.planner import ArcPlanner
from src.arc.harness import ArcHarness
from src.arc.llm_harness import LLMHarness, BudgetTracker
from src.arc.visualization import ArcVisualizer
from src.arc.dsl_language import create_dsl_language

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Color mapping for visualization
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
    9: '#870C25'   # Maroon
}


class MiniARCDemo:
    """Mini demonstration of ARC system with visualization."""
    
    def __init__(self):
        """Initialize the mini ARC demo."""
        logger.info("🎨 Initializing Mini-ARC Demo with 4-Panel Visualization...")
        
        # Initialize ARC components
        self.dsl_language = create_dsl_language()
        self.beam_search = BeamSearch(max_depth=3, beam_width=5)
        self.voi_chooser = VOIChooser(exploration_factor=1.0)
        self.planner = ArcPlanner(max_iterations=8, time_limit=30.0)
        self.harness = ArcHarness()
        self.llm_harness = LLMHarness(budget_per_task=800)
        self.visualizer = ArcVisualizer()
        
        # Demo configuration
        self.demo_config = {
            'figure_size': (16, 10),
            'cell_size': 0.8,
            'grid_linewidth': 2,
            'title_fontsize': 14,
            'subtitle_fontsize': 12,
            'save_visualizations': True,
            'show_program_steps': True
        }
        
        logger.info("✅ Mini-ARC Demo initialized successfully")

    def create_demo_task(self, task_type: str = "pattern_inversion") -> Dict[str, Any]:
        """Create a demonstration task for the mini demo."""
        
        if task_type == "pattern_inversion":
            return {
                'id': 'mini_demo_inversion',
                'name': 'Pattern Inversion Demo',
                'description': 'Simple pattern where 0s and 1s are swapped',
                'train': [
                    {
                        'input': [[0, 1, 0], [1, 2, 1], [0, 1, 0]],
                        'output': [[1, 0, 1], [0, 2, 0], [1, 0, 1]]
                    },
                    {
                        'input': [[1, 0, 1], [0, 2, 0], [1, 0, 1]], 
                        'output': [[0, 1, 0], [1, 2, 1], [0, 1, 0]]
                    }
                ],
                'test': [
                    {
                        'input': [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
                        'output': [[1, 0, 2], [0, 1, 0], [2, 0, 1]]  # Expected
                    }
                ]
            }
        elif task_type == "rotation":
            return {
                'id': 'mini_demo_rotation',
                'name': 'Rotation Demo',
                'description': '90-degree clockwise rotation',
                'train': [
                    {
                        'input': [[1, 0], [2, 3]],
                        'output': [[2, 1], [3, 0]]
                    },
                    {
                        'input': [[0, 1], [3, 2]],
                        'output': [[3, 0], [2, 1]]
                    }
                ],
                'test': [
                    {
                        'input': [[1, 2], [0, 3]],
                        'output': [[0, 1], [3, 2]]  # Expected
                    }
                ]
            }
        elif task_type == "color_replacement":
            return {
                'id': 'mini_demo_color_replace',
                'name': 'Color Replacement Demo', 
                'description': 'Replace all 1s with 3s',
                'train': [
                    {
                        'input': [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
                        'output': [[3, 0, 3], [0, 3, 0], [3, 0, 3]]
                    },
                    {
                        'input': [[0, 1, 2], [1, 2, 1], [2, 1, 0]],
                        'output': [[0, 3, 2], [3, 2, 3], [2, 3, 0]]
                    }
                ],
                'test': [
                    {
                        'input': [[1, 1, 0], [2, 1, 2], [0, 1, 1]],
                        'output': [[3, 3, 0], [2, 3, 2], [0, 3, 3]]  # Expected
                    }
                ]
            }
        else:
            # Default to pattern inversion
            return self.create_demo_task("pattern_inversion")

    def visualize_grid(self, grid: Grid, ax: plt.Axes, title: str, subtitle: str = ""):
        """Visualize a single grid in the given axes."""
        
        # Clear the axes
        ax.clear()
        
        # Get grid dimensions
        height, width = grid.data.shape
        
        # Create color map for the grid
        colors = np.zeros((height, width, 3))
        for i in range(height):
            for j in range(width):
                color_val = grid.data[i, j]
                color_hex = ARC_COLORS.get(color_val, '#FFFFFF')
                # Convert hex to RGB
                color_rgb = [int(color_hex[1:3], 16)/255, 
                           int(color_hex[3:5], 16)/255, 
                           int(color_hex[5:7], 16)/255]
                colors[i, j] = color_rgb
        
        # Display the grid
        ax.imshow(colors, aspect='equal')
        
        # Add grid lines
        for i in range(height + 1):
            ax.axhline(i - 0.5, color='black', linewidth=self.demo_config['grid_linewidth'])
        for j in range(width + 1):
            ax.axvline(j - 0.5, color='black', linewidth=self.demo_config['grid_linewidth'])
        
        # Set title
        ax.set_title(title, fontsize=self.demo_config['title_fontsize'], fontweight='bold', pad=20)
        if subtitle:
            ax.text(width/2 - 0.5, -0.8, subtitle, 
                   ha='center', va='top', fontsize=self.demo_config['subtitle_fontsize'],
                   style='italic', color='#666666')
        
        # Remove ticks and labels
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add value labels in each cell
        for i in range(height):
            for j in range(width):
                value = grid.data[i, j]
                text_color = 'white' if color_val in [0, 1, 2] else 'black'
                ax.text(j, i, str(value), ha='center', va='center', 
                       fontsize=10, fontweight='bold', color=text_color)

    def generate_predicted_output(self, task: Dict[str, Any]) -> Tuple[Grid, List[str]]:
        """Generate predicted output using the ARC system."""
        
        logger.info("🔄 Generating predicted output using ARC system...")
        
        try:
            # Convert training data
            train_pairs = []
            for example in task['train']:
                input_grid = Grid(np.array(example['input']))
                output_grid = Grid(np.array(example['output']))
                train_pairs.append((input_grid, output_grid))
            
            # Test input
            test_input = Grid(np.array(task['test'][0]['input']))
            
            # Run beam search to find programs
            programs = self.beam_search.search(
                train_pairs, 
                list(self.dsl_language.primitives.values())[:8]  # Limit for demo
            )
            
            program_descriptions = []
            predicted_grid = test_input  # Default to input if no programs found
            
            if programs:
                # Use the best program to generate prediction
                best_program = programs[0]
                
                if best_program.operations:
                    # Apply operations to test input
                    current_grid = test_input
                    
                    for operation in best_program.operations:
                        try:
                            current_grid = apply_primitive(operation, current_grid)
                            program_descriptions.append(f"{operation.name}(grid)")
                        except Exception as e:
                            logger.warning(f"Failed to apply operation {operation.name}: {e}")
                            break
                    
                    predicted_grid = current_grid
                
                # Add top programs to description
                for i, program in enumerate(programs[:3]):
                    if program.operations:
                        ops_str = " → ".join([op.name for op in program.operations])
                        program_descriptions.append(f"Program {i+1}: {ops_str}")
            
            if not program_descriptions:
                program_descriptions = ["No valid programs found", "Using identity transformation"]
            
            logger.info(f"✅ Generated prediction with {len(programs)} candidate programs")
            return predicted_grid, program_descriptions
            
        except Exception as e:
            logger.warning(f"⚠️ Prediction generation failed: {e}")
            # Return input as fallback prediction
            test_input = Grid(np.array(task['test'][0]['input']))
            return test_input, [f"Error: {str(e)}", "Fallback: identity transformation"]

    def create_four_panel_visualization(self, task: Dict[str, Any]) -> str:
        """Create the 4-panel visualization for a task."""
        
        logger.info(f"🎨 Creating 4-panel visualization for: {task['name']}")
        
        # Generate predicted output
        predicted_grid, program_descriptions = self.generate_predicted_output(task)
        
        # Prepare grids
        input_grid = Grid(np.array(task['test'][0]['input']))
        expected_grid = Grid(np.array(task['test'][0]['output']))
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
            2, 2, 
            figsize=self.demo_config['figure_size']
        )
        
        # Panel 1: Input
        self.visualize_grid(
            input_grid, ax1, 
            "1. INPUT", 
            f"Test input grid ({input_grid.data.shape[0]}×{input_grid.data.shape[1]})"
        )
        
        # Panel 2: Expected Output  
        self.visualize_grid(
            expected_grid, ax2,
            "2. EXPECTED OUTPUT",
            f"Ground truth solution ({expected_grid.data.shape[0]}×{expected_grid.data.shape[1]})"
        )
        
        # Panel 3: Predicted Output
        self.visualize_grid(
            predicted_grid, ax3,
            "3. PREDICTED OUTPUT", 
            f"ARC system prediction ({predicted_grid.data.shape[0]}×{predicted_grid.data.shape[1]})"
        )
        
        # Panel 4: Program Analysis
        ax4.clear()
        ax4.set_title("4. PROGRAM SYNTHESIS", fontsize=self.demo_config['title_fontsize'], 
                     fontweight='bold', pad=20)
        
        # Display program information
        y_position = 0.9
        line_height = 0.08
        
        ax4.text(0.05, y_position, "Generated Programs:", 
                fontsize=12, fontweight='bold', transform=ax4.transAxes)
        y_position -= line_height * 1.5
        
        for i, program_desc in enumerate(program_descriptions[:6]):  # Show top 6
            ax4.text(0.1, y_position, f"• {program_desc}", 
                    fontsize=10, transform=ax4.transAxes,
                    fontfamily='monospace')
            y_position -= line_height
        
        # Add accuracy check
        y_position -= line_height * 0.5
        
        # Check if prediction matches expected output
        prediction_correct = np.array_equal(predicted_grid.data, expected_grid.data)
        accuracy_color = 'green' if prediction_correct else 'red' 
        accuracy_symbol = '✅' if prediction_correct else '❌'
        accuracy_text = 'CORRECT' if prediction_correct else 'INCORRECT'
        
        ax4.text(0.05, y_position, f"Prediction Accuracy:", 
                fontsize=12, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.5, y_position, f"{accuracy_symbol} {accuracy_text}", 
                fontsize=12, fontweight='bold', color=accuracy_color, 
                transform=ax4.transAxes)
        
        # Add task information
        y_position -= line_height * 2
        ax4.text(0.05, y_position, f"Task: {task['name']}", 
                fontsize=10, style='italic', transform=ax4.transAxes)
        y_position -= line_height * 0.8
        ax4.text(0.05, y_position, f"Description: {task.get('description', 'N/A')}", 
                fontsize=10, style='italic', transform=ax4.transAxes)
        
        # Remove axes for the text panel
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.set_xticks([])
        ax4.set_yticks([])
        
        # Add border to text panel
        ax4.add_patch(patches.Rectangle((0, 0), 1, 1, linewidth=2, 
                                       edgecolor='gray', facecolor='none', 
                                       transform=ax4.transAxes))
        
        # Overall title
        fig.suptitle(f"ARC Mini-Demo: {task['name']}", 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # Adjust layout
        plt.tight_layout()
        plt.subplots_adjust(top=0.90, hspace=0.3, wspace=0.2)
        
        # Save visualization
        if self.demo_config['save_visualizations']:
            timestamp = int(time.time())
            output_dir = project_root / "outputs" / "visualizations"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            filename = f"mini_arc_demo_{task['id']}_{timestamp}.png"
            output_path = output_dir / filename
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            logger.info(f"💾 Visualization saved to: {output_path}")
            
            # Also save as SVG for scalability
            svg_path = output_path.with_suffix('.svg')
            plt.savefig(svg_path, format='svg', bbox_inches='tight',
                       facecolor='white', edgecolor='none')
        
        plt.show()
        
        return str(output_path) if self.demo_config['save_visualizations'] else None

    def run_mini_demo_suite(self) -> Dict[str, Any]:
        """Run the complete mini-demo suite with multiple task types."""
        
        logger.info("🚀 Starting Mini-ARC Demo Suite...")
        demo_start_time = time.time()
        
        demo_results = {
            'demo_start_time': demo_start_time,
            'task_results': [],
            'visualizations_created': []
        }
        
        # Demo task types
        task_types = ["pattern_inversion", "rotation", "color_replacement"]
        
        try:
            for task_type in task_types:
                logger.info(f"\n{'='*50}")
                logger.info(f"Running {task_type.replace('_', ' ').title()} Demo")
                logger.info(f"{'='*50}")
                
                # Create task
                task = self.create_demo_task(task_type)
                task_start_time = time.time()
                
                # Run complete pipeline demonstration
                task_result = {
                    'task_type': task_type,
                    'task_info': {
                        'id': task['id'],
                        'name': task['name'],
                        'description': task['description']
                    }
                }
                
                try:
                    # Step 1: Pattern analysis
                    logger.info("🔍 Analyzing patterns...")
                    time.sleep(0.1)  # Simulate processing
                    
                    # Step 2: Generate prediction
                    logger.info("🔄 Generating prediction...")
                    predicted_grid, programs = self.generate_predicted_output(task)
                    
                    # Step 3: Create visualization
                    logger.info("🎨 Creating visualization...")
                    visualization_path = self.create_four_panel_visualization(task)
                    
                    # Step 4: Evaluate accuracy
                    expected_grid = Grid(np.array(task['test'][0]['output']))
                    accuracy = np.array_equal(predicted_grid.data, expected_grid.data)
                    
                    task_execution_time = time.time() - task_start_time
                    
                    task_result.update({
                        'execution_time': task_execution_time,
                        'programs_generated': len(programs),
                        'prediction_accuracy': accuracy,
                        'visualization_path': visualization_path,
                        'success': True
                    })
                    
                    if visualization_path:
                        demo_results['visualizations_created'].append(visualization_path)
                    
                    logger.info(f"✅ {task_type} demo completed in {task_execution_time:.2f}s")
                    logger.info(f"   Accuracy: {'✅ Correct' if accuracy else '❌ Incorrect'}")
                    
                except Exception as e:
                    task_execution_time = time.time() - task_start_time
                    task_result.update({
                        'execution_time': task_execution_time,
                        'error': str(e),
                        'success': False
                    })
                    logger.error(f"❌ {task_type} demo failed: {e}")
                
                demo_results['task_results'].append(task_result)
            
            # Generate demo summary
            total_demo_time = time.time() - demo_start_time
            successful_demos = sum(1 for r in demo_results['task_results'] if r['success'])
            
            demo_results['demo_summary'] = {
                'total_execution_time': total_demo_time,
                'demos_completed': len(demo_results['task_results']),
                'successful_demos': successful_demos,
                'success_rate': successful_demos / len(demo_results['task_results']),
                'visualizations_created': len(demo_results['visualizations_created']),
                'demo_successful': successful_demos > 0
            }
            
            logger.info(f"\n{'='*60}")
            logger.info(f"🎉 MINI-ARC DEMO SUITE COMPLETE!")
            logger.info(f"Total time: {total_demo_time:.2f}s")
            logger.info(f"Demos completed: {successful_demos}/{len(demo_results['task_results'])}")
            logger.info(f"Visualizations created: {len(demo_results['visualizations_created'])}")
            logger.info(f"{'='*60}\n")
            
        except Exception as e:
            total_demo_time = time.time() - demo_start_time
            demo_results['demo_summary'] = {
                'total_execution_time': total_demo_time,
                'demo_successful': False,
                'error': str(e)
            }
            logger.error(f"❌ Mini-demo suite failed: {e}")
        
        return demo_results

    def save_demo_results(self, results: Dict[str, Any], output_file: str = None) -> str:
        """Save demo results to JSON file."""
        if output_file is None:
            timestamp = int(time.time())
            output_file = f"mini_arc_demo_results_{timestamp}.json"
        
        output_path = project_root / "outputs" / output_file
        output_path.parent.mkdir(exist_ok=True)
        
        try:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"📄 Demo results saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to save demo results: {e}")
            return None

    def interactive_demo(self):
        """Run an interactive version of the mini demo."""
        
        print("\n" + "="*60)
        print("🎨 INTERACTIVE MINI-ARC DEMO")
        print("="*60)
        
        task_types = {
            '1': 'pattern_inversion',
            '2': 'rotation', 
            '3': 'color_replacement'
        }
        
        print("\nAvailable demo tasks:")
        print("1. Pattern Inversion (swap 0s and 1s)")
        print("2. Rotation (90-degree clockwise)")
        print("3. Color Replacement (replace color values)")
        print("4. Run all demos")
        
        choice = input("\nSelect a demo (1-4): ").strip()
        
        if choice in ['1', '2', '3']:
            task_type = task_types[choice]
            print(f"\nRunning {task_type.replace('_', ' ').title()} demo...")
            
            task = self.create_demo_task(task_type)
            visualization_path = self.create_four_panel_visualization(task)
            
            if visualization_path:
                print(f"✅ Visualization saved to: {visualization_path}")
            
        elif choice == '4':
            print("\nRunning complete demo suite...")
            results = self.run_mini_demo_suite()
            results_file = self.save_demo_results(results)
            
            if results_file:
                print(f"📄 Results saved to: {results_file}")
                
        else:
            print("Invalid choice. Running complete demo suite...")
            self.run_mini_demo_suite()


def main():
    """Main entry point for the mini ARC demo."""
    
    print("\n" + "="*80)
    print("🎨 MINI-ARC DEMO - 4-Panel Visualization System")
    print("="*80)
    print("This demo showcases the ARC system with visual output showing:")
    print("• Input grid")
    print("• Expected output")  
    print("• ARC system prediction")
    print("• Program synthesis analysis")
    print("="*80)
    
    # Initialize demo
    demo = MiniARCDemo()
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--interactive':
            demo.interactive_demo()
        elif sys.argv[1] == '--single':
            task_type = sys.argv[2] if len(sys.argv) > 2 else 'pattern_inversion'
            task = demo.create_demo_task(task_type)
            demo.create_four_panel_visualization(task)
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print("Usage: python mini_arc_demo.py [--interactive|--single <task_type>]")
    else:
        # Run complete demo suite
        results = demo.run_mini_demo_suite()
        results_file = demo.save_demo_results(results)
        
        if results['demo_summary']['demo_successful']:
            print("\n✅ Mini-ARC demo completed successfully!")
            if results_file:
                print(f"📄 Results saved to: {results_file}")
            
            visualizations = results['visualizations_created']
            if visualizations:
                print(f"🎨 Created {len(visualizations)} visualizations:")
                for viz_path in visualizations:
                    print(f"   • {viz_path}")
        else:
            print("\n❌ Mini-ARC demo encountered errors.")
            error = results['demo_summary'].get('error')
            if error:
                print(f"Error: {error}")


if __name__ == "__main__":
    main()