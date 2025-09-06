"""Panel 2: Hypothesis Display

Shows top-K program sketches with MDL scores, credences, and program structure visualization.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum


class ProgramStatus(Enum):
    ACTIVE = "active"
    COLLAPSED = "collapsed"
    EXPANDED = "expanded"
    FAILED = "failed"


@dataclass
class ProgramSketch:
    """Individual program hypothesis with metadata"""
    id: str
    code: str
    mdl_score: float
    credence: float
    rank: int
    status: ProgramStatus
    execution_cost: float = 0.0
    success_probability: float = 0.0
    expanded_refs: List[str] = None
    
    def __post_init__(self):
        if self.expanded_refs is None:
            self.expanded_refs = []


class HypothesisDisplay:
    """Panel 2: Top-K program sketches with scores and credences"""
    
    def __init__(self, max_display: int = 5):
        self.max_display = max_display
        self.programs: List[ProgramSketch] = []
        self.selected_program_id: Optional[str] = None
        self.show_code_details: bool = True
        self.sort_by: str = 'rank'  # 'rank', 'mdl', 'credence'
    
    def update(self, hypothesis_data: Dict[str, Any]):
        """Update hypothesis display with new program data"""
        programs = hypothesis_data.get('programs', [])
        mdl_scores = hypothesis_data.get('mdl_scores', [])
        credences = hypothesis_data.get('credences', [])
        top_k = hypothesis_data.get('top_k', self.max_display)
        
        self.programs = []
        
        # Convert data to ProgramSketch objects
        for i, program in enumerate(programs[:top_k]):
            mdl_score = mdl_scores[i] if i < len(mdl_scores) else 0.0
            credence = credences[i] if i < len(credences) else 0.0
            
            sketch = ProgramSketch(
                id=f"prog_{i}",
                code=self._format_program_code(program),
                mdl_score=mdl_score,
                credence=credence,
                rank=i + 1,
                status=ProgramStatus.ACTIVE,
                success_probability=credence  # Use credence as success proxy
            )
            
            self.programs.append(sketch)
        
        self._update_rankings()
    
    def _format_program_code(self, program: Any) -> str:
        """Format program for display"""
        if isinstance(program, str):
            return program
        elif hasattr(program, '__str__'):
            return str(program)
        elif isinstance(program, dict):
            # Format DSL program structure
            return self._format_dsl_program(program)
        else:
            return repr(program)
    
    def _format_dsl_program(self, program_dict: Dict[str, Any]) -> str:
        """Format DSL program dictionary as readable code"""
        if 'type' in program_dict:
            prog_type = program_dict['type']
            
            if prog_type == 'compose':
                ops = program_dict.get('operations', [])
                formatted_ops = [self._format_operation(op) for op in ops]
                return f"compose({', '.join(formatted_ops)})"
            
            elif prog_type == 'map':
                func = program_dict.get('function', 'unknown')
                target = program_dict.get('target', 'input')
                return f"map({func}, {target})"
            
            elif prog_type == 'filter':
                condition = program_dict.get('condition', 'unknown')
                return f"filter({condition})"
            
        return str(program_dict)
    
    def _format_operation(self, operation: Dict[str, Any]) -> str:
        """Format individual operation for display"""
        op_type = operation.get('type', 'unknown')
        
        if op_type == 'segment':
            return 'segment()'
        elif op_type == 'transform':
            transform_type = operation.get('transform_type', 'unknown')
            return f'{transform_type}()'
        elif op_type == 'map_colors':
            color_map = operation.get('color_map', {})
            return f'map_colors({color_map})'
        else:
            return f'{op_type}()'
    
    def _update_rankings(self):
        """Update program rankings based on current sort criteria"""
        if self.sort_by == 'mdl':
            self.programs.sort(key=lambda p: p.mdl_score)
        elif self.sort_by == 'credence':
            self.programs.sort(key=lambda p: p.credence, reverse=True)
        else:  # rank
            self.programs.sort(key=lambda p: p.rank)
        
        # Update rank numbers after sorting
        for i, program in enumerate(self.programs):
            program.rank = i + 1
    
    def _render_program_card(self, program: ProgramSketch) -> Dict[str, Any]:
        """Render individual program card"""
        return {
            'id': program.id,
            'rank': program.rank,
            'code': program.code,
            'mdl_score': round(program.mdl_score, 3),
            'credence': round(program.credence, 3),
            'status': program.status.value,
            'success_probability': round(program.success_probability, 3),
            'execution_cost': round(program.execution_cost, 2),
            'is_selected': program.id == self.selected_program_id,
            'expanded_refs': program.expanded_refs,
            'confidence_bar': {
                'width': min(program.credence * 100, 100),
                'color': self._get_confidence_color(program.credence)
            },
            'mdl_indicator': {
                'value': program.mdl_score,
                'normalized': self._normalize_mdl_score(program.mdl_score),
                'color': self._get_mdl_color(program.mdl_score)
            }
        }
    
    def _get_confidence_color(self, credence: float) -> str:
        """Get color for confidence bar based on credence value"""
        if credence >= 0.8:
            return '#2ECC40'  # Green
        elif credence >= 0.6:
            return '#FFDC00'  # Yellow
        elif credence >= 0.4:
            return '#FF851B'  # Orange
        else:
            return '#FF4136'  # Red
    
    def _normalize_mdl_score(self, mdl_score: float) -> float:
        """Normalize MDL score for visualization (0-1 range)"""
        if not self.programs:
            return 0.0
        
        min_mdl = min(p.mdl_score for p in self.programs)
        max_mdl = max(p.mdl_score for p in self.programs)
        
        if max_mdl == min_mdl:
            return 0.5
        
        return (mdl_score - min_mdl) / (max_mdl - min_mdl)
    
    def _get_mdl_color(self, mdl_score: float) -> str:
        """Get color for MDL score indicator (lower is better)"""
        normalized = self._normalize_mdl_score(mdl_score)
        
        if normalized <= 0.3:
            return '#2ECC40'  # Green (low MDL = good)
        elif normalized <= 0.6:
            return '#FFDC00'  # Yellow
        else:
            return '#FF4136'  # Red (high MDL = bad)
    
    def render(self) -> Dict[str, Any]:
        """Render complete hypothesis panel display"""
        return {
            'panel_type': 'hypothesis_display',
            'programs': [self._render_program_card(p) for p in self.programs],
            'summary': {
                'total_programs': len(self.programs),
                'top_credence': max((p.credence for p in self.programs), default=0.0),
                'best_mdl': min((p.mdl_score for p in self.programs), default=0.0),
                'avg_credence': sum(p.credence for p in self.programs) / len(self.programs) if self.programs else 0.0
            },
            'display_settings': {
                'show_code_details': self.show_code_details,
                'sort_by': self.sort_by,
                'max_display': self.max_display
            },
            'ranking_legend': {
                'credence': 'Probability of success (0-1)',
                'mdl_score': 'Minimum Description Length (lower = simpler)',
                'status': 'Program execution status'
            }
        }
    
    def select_program(self, program_id: str):
        """Select a program for detailed view"""
        self.selected_program_id = program_id
    
    def set_program_status(self, program_id: str, status: ProgramStatus):
        """Update status of a specific program"""
        for program in self.programs:
            if program.id == program_id:
                program.status = status
                break
    
    def mark_program_expanded(self, program_id: str, ref_names: List[str]):
        """Mark program as having expanded references"""
        for program in self.programs:
            if program.id == program_id:
                program.status = ProgramStatus.EXPANDED
                program.expanded_refs = ref_names
                break
    
    def set_sort_criteria(self, sort_by: str):
        """Change sorting criteria"""
        if sort_by in ['rank', 'mdl', 'credence']:
            self.sort_by = sort_by
            self._update_rankings()
    
    def toggle_code_details(self):
        """Toggle display of detailed code"""
        self.show_code_details = not self.show_code_details
    
    def render_hypotheses(self, ax, program_sketches, top_k=5):
        """Render hypotheses directly to matplotlib axis"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Extract data from program sketches
        if not program_sketches:
            ax.text(0.5, 0.5, 'No program sketches available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Program Sketches')
            return
        
        # Prepare data for visualization
        names = [sketch.name for sketch in program_sketches[:top_k]]
        mdl_scores = [sketch.mdl_score.total for sketch in program_sketches[:top_k]]
        confidences = [sketch.confidence for sketch in program_sketches[:top_k]]
        
        y_pos = np.arange(len(names))
        
        # Create horizontal bar chart for MDL scores
        bars = ax.barh(y_pos, mdl_scores, alpha=0.7)
        
        # Color bars by confidence
        for i, (bar, confidence) in enumerate(zip(bars, confidences)):
            if confidence >= 0.8:
                color = '#2ECC40'  # Green
            elif confidence >= 0.6:
                color = '#FFDC00'  # Yellow
            elif confidence >= 0.4:
                color = '#FF851B'  # Orange
            else:
                color = '#FF4136'  # Red
            bar.set_color(color)
        
        # Customize the plot
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlabel('MDL Score (lower is better)')
        ax.set_title('Top Program Sketches')
        ax.invert_yaxis()  # Labels read top-to-bottom
        
        # Add confidence values as text
        for i, (mdl, conf) in enumerate(zip(mdl_scores, confidences)):
            ax.text(mdl + 0.01 * max(mdl_scores), i, 
                   f'conf: {conf:.2f}', va='center')
        
        ax.grid(True, alpha=0.3)