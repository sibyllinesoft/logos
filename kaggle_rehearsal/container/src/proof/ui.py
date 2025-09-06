"""
UI System - Proof Tree Visualization and VOI Indicators

Implements visualization and user interface components for proof system:
- Proof tree visualization with expandable/collapsible nodes
- VOI indicator bars showing tactic rankings and confidence
- Safety gauge displaying dominance and invariance status
- Comparison views showing proof system vs LLM outputs
- Replay system for proof trace visualization

Components:
- ProofTreeVisualizer: Interactive proof tree display
- VOIProofIndicators: VOI bars and tactic ranking displays  
- ProofDashboard: Combined dashboard with all indicators
- ProofReplaySystem: Replay proof construction step-by-step
- ComparisonView: Side-by-side proof vs LLM comparison

Integration with existing ARC visualization system for consistency.
"""

import logging
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Tuple, Optional, Set, Callable
from enum import Enum

from .kernel import ProofObject, ProofStep, Sequent, Formula
from .tactics import TacticDSL, TacticScore
from .search import ProofSearchState, ProofAction
from .safety import ProofSafetyStatus, DominanceMetrics
from .human_priors import HumanPrior

logger = logging.getLogger(__name__)


class ProofNodeType(Enum):
    """Types of nodes in proof tree."""
    GOAL = "goal"           # Open goal to prove
    PROVED = "proved"       # Successfully proved goal
    ASSUMPTION = "assumption"  # Assumption/context
    TACTIC = "tactic"       # Applied tactic
    SUBGOAL = "subgoal"     # Generated subgoal
    ORACLE = "oracle"       # Oracle result
    COLLAPSED = "collapsed"  # Collapsed subtree


class ProofNodeStatus(Enum):
    """Status of proof nodes."""
    OPEN = "open"           # Still needs proof
    PROVED = "proved"       # Successfully proved
    FAILED = "failed"       # Proof failed
    IN_PROGRESS = "in_progress"  # Currently being worked on
    COLLAPSED = "collapsed"  # Collapsed from view


@dataclass
class ProofNode:
    """A node in the proof tree visualization."""
    id: str
    node_type: ProofNodeType
    status: ProofNodeStatus
    content: Any  # Formula, tactic name, etc.
    
    # Tree structure
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    
    # Display properties
    x: float = 0.0
    y: float = 0.0
    width: float = 100.0
    height: float = 50.0
    collapsed: bool = False
    
    # Metadata
    timestamp: Optional[float] = None
    proof_step: Optional[ProofStep] = None
    voi_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "node_type": self.node_type.value,
            "status": self.status.value,
            "content": str(self.content),
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "collapsed": self.collapsed,
            "timestamp": self.timestamp,
            "voi_score": self.voi_score,
            "metadata": self.metadata
        }


@dataclass
class VOIIndicator:
    """VOI indicator for tactic visualization."""
    tactic_name: str
    voi_score: float
    confidence: float
    success_probability: float
    cost_estimate: float
    rank: int
    applicable: bool = True
    human_hint: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class SafetyIndicator:
    """Safety status indicator."""
    overall_status: ProofSafetyStatus
    dominance_score: float
    invariance_score: float
    resource_usage: Dict[str, float]
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "overall_status": self.overall_status.value,
            "dominance_score": self.dominance_score,
            "invariance_score": self.invariance_score,
            "resource_usage": self.resource_usage,
            "warnings": self.warnings
        }


class ProofTreeVisualizer:
    """
    Interactive proof tree visualization.
    
    Creates hierarchical tree display of proof construction with:
    - Expandable/collapsible nodes
    - Status indicators (open, proved, failed)
    - Tactic application visualization
    - Oracle call indicators
    """
    
    def __init__(self):
        self.nodes: Dict[str, ProofNode] = {}
        self.root_id: Optional[str] = None
        self.layout_algorithm = "hierarchical"
        
        # Layout parameters
        self.node_spacing_x = 150.0
        self.node_spacing_y = 80.0
        self.level_height = 100.0
        
        # Auto-layout state
        self.needs_layout = True
        
    def create_proof_tree(self, proof: ProofObject, initial_goal: Sequent) -> str:
        """
        Create proof tree visualization from proof object.
        
        Args:
            proof: Completed or partial proof object
            initial_goal: Initial goal sequent
            
        Returns:
            Root node ID
        """
        self.clear_tree()
        
        # Create root node for initial goal
        root_node = ProofNode(
            id="root",
            node_type=ProofNodeType.GOAL,
            status=ProofNodeStatus.PROVED if proof.conclusion else ProofNodeStatus.OPEN,
            content=initial_goal.goal,
            timestamp=time.time()
        )
        
        self.nodes["root"] = root_node
        self.root_id = "root"
        
        # Process proof steps
        for i, step in enumerate(proof.steps):
            self._add_proof_step(step, f"step_{i}")
        
        # Perform layout
        self.layout_tree()
        
        logger.info(f"Created proof tree with {len(self.nodes)} nodes")
        return "root"
    
    def _add_proof_step(self, step: ProofStep, step_id: str):
        """Add a proof step to the tree."""
        # Create tactic node
        tactic_node = ProofNode(
            id=step_id,
            node_type=ProofNodeType.TACTIC,
            status=ProofNodeStatus.PROVED,
            content=step.rule.name.value,
            timestamp=step.timestamp,
            proof_step=step
        )
        
        self.nodes[step_id] = tactic_node
        
        # Create nodes for premises (if any)
        for i, premise in enumerate(step.rule.premises):
            premise_id = f"{step_id}_premise_{i}"
            premise_node = ProofNode(
                id=premise_id,
                node_type=ProofNodeType.SUBGOAL,
                status=ProofNodeStatus.OPEN,  # Simplified - would track actual status
                content=premise.goal,
                parent_id=step_id
            )
            
            self.nodes[premise_id] = premise_node
            tactic_node.children_ids.append(premise_id)
        
        # Create node for conclusion
        conclusion_id = f"{step_id}_conclusion"
        conclusion_node = ProofNode(
            id=conclusion_id,
            node_type=ProofNodeType.PROVED,
            status=ProofNodeStatus.PROVED,
            content=step.rule.conclusion.goal,
            parent_id=step_id
        )
        
        self.nodes[conclusion_id] = conclusion_node
        tactic_node.children_ids.append(conclusion_id)
    
    def add_live_step(self, action: ProofAction, subgoals: List[Sequent]) -> str:
        """
        Add a live proof step during proof construction.
        
        Args:
            action: Applied tactic action
            subgoals: Generated subgoals
            
        Returns:
            Step node ID
        """
        step_id = f"live_{len(self.nodes)}"
        
        # Create tactic node
        tactic_node = ProofNode(
            id=step_id,
            node_type=ProofNodeType.TACTIC,
            status=ProofNodeStatus.IN_PROGRESS,
            content=action.name,
            timestamp=time.time(),
            voi_score=getattr(action, 'voi_score', None)
        )
        
        self.nodes[step_id] = tactic_node
        
        # Add subgoal nodes
        for i, subgoal in enumerate(subgoals):
            subgoal_id = f"{step_id}_subgoal_{i}"
            subgoal_node = ProofNode(
                id=subgoal_id,
                node_type=ProofNodeType.SUBGOAL,
                status=ProofNodeStatus.OPEN,
                content=subgoal.goal,
                parent_id=step_id
            )
            
            self.nodes[subgoal_id] = subgoal_node
            tactic_node.children_ids.append(subgoal_id)
        
        self.needs_layout = True
        return step_id
    
    def collapse_node(self, node_id: str) -> bool:
        """Collapse a node and its subtree."""
        if node_id not in self.nodes:
            return False
        
        node = self.nodes[node_id]
        node.collapsed = True
        node.status = ProofNodeStatus.COLLAPSED
        
        # Recursively collapse children
        for child_id in node.children_ids:
            self.collapse_node(child_id)
        
        self.needs_layout = True
        return True
    
    def expand_node(self, node_id: str) -> bool:
        """Expand a collapsed node."""
        if node_id not in self.nodes:
            return False
        
        node = self.nodes[node_id]
        if node.node_type == ProofNodeType.COLLAPSED:
            # Would restore from collapsed state
            node.collapsed = False
        
        self.needs_layout = True
        return True
    
    def layout_tree(self):
        """Perform automatic layout of the proof tree."""
        if not self.root_id or not self.needs_layout:
            return
        
        if self.layout_algorithm == "hierarchical":
            self._hierarchical_layout()
        elif self.layout_algorithm == "force_directed":
            self._force_directed_layout()
        
        self.needs_layout = False
    
    def _hierarchical_layout(self):
        """Hierarchical tree layout algorithm."""
        if not self.root_id:
            return
        
        # Assign levels (depth from root)
        levels = {}
        self._assign_levels(self.root_id, 0, levels)
        
        # Group nodes by level
        level_groups = {}
        for node_id, level in levels.items():
            if level not in level_groups:
                level_groups[level] = []
            level_groups[level].append(node_id)
        
        # Position nodes
        for level, node_ids in level_groups.items():
            y = level * self.level_height
            
            # Distribute nodes horizontally within level
            total_width = len(node_ids) * self.node_spacing_x
            start_x = -total_width / 2
            
            for i, node_id in enumerate(node_ids):
                node = self.nodes[node_id]
                node.x = start_x + i * self.node_spacing_x
                node.y = y
    
    def _assign_levels(self, node_id: str, level: int, levels: Dict[str, int]):
        """Recursively assign depth levels to nodes."""
        if node_id in levels:
            levels[node_id] = min(levels[node_id], level)
        else:
            levels[node_id] = level
        
        node = self.nodes[node_id]
        for child_id in node.children_ids:
            if child_id in self.nodes:
                self._assign_levels(child_id, level + 1, levels)
    
    def _force_directed_layout(self):
        """Force-directed layout algorithm (simplified)."""
        # Simplified force-directed layout
        iterations = 50
        
        for _ in range(iterations):
            forces = {}
            
            # Initialize forces
            for node_id in self.nodes:
                forces[node_id] = {'x': 0.0, 'y': 0.0}
            
            # Repulsion forces (all pairs)
            for node_id1 in self.nodes:
                for node_id2 in self.nodes:
                    if node_id1 != node_id2:
                        self._apply_repulsion(node_id1, node_id2, forces)
            
            # Attraction forces (connected pairs)
            for node_id, node in self.nodes.items():
                for child_id in node.children_ids:
                    if child_id in self.nodes:
                        self._apply_attraction(node_id, child_id, forces)
            
            # Apply forces
            for node_id, force in forces.items():
                node = self.nodes[node_id]
                node.x += force['x'] * 0.1  # Damping factor
                node.y += force['y'] * 0.1
    
    def _apply_repulsion(self, node_id1: str, node_id2: str, forces: Dict[str, Dict[str, float]]):
        """Apply repulsion force between two nodes."""
        node1 = self.nodes[node_id1]
        node2 = self.nodes[node_id2]
        
        dx = node2.x - node1.x
        dy = node2.y - node1.y
        distance = max(1.0, (dx*dx + dy*dy)**0.5)
        
        repulsion_strength = 1000.0
        force_magnitude = repulsion_strength / (distance * distance)
        
        forces[node_id1]['x'] -= force_magnitude * dx / distance
        forces[node_id1]['y'] -= force_magnitude * dy / distance
        forces[node_id2]['x'] += force_magnitude * dx / distance
        forces[node_id2]['y'] += force_magnitude * dy / distance
    
    def _apply_attraction(self, parent_id: str, child_id: str, forces: Dict[str, Dict[str, float]]):
        """Apply attraction force between connected nodes."""
        parent = self.nodes[parent_id]
        child = self.nodes[child_id]
        
        dx = child.x - parent.x
        dy = child.y - parent.y
        distance = max(1.0, (dx*dx + dy*dy)**0.5)
        
        attraction_strength = 0.1
        force_magnitude = attraction_strength * distance
        
        forces[parent_id]['x'] += force_magnitude * dx / distance
        forces[parent_id]['y'] += force_magnitude * dy / distance
        forces[child_id]['x'] -= force_magnitude * dx / distance
        forces[child_id]['y'] -= force_magnitude * dy / distance
    
    def clear_tree(self):
        """Clear the proof tree."""
        self.nodes.clear()
        self.root_id = None
        self.needs_layout = True
    
    def get_tree_json(self) -> str:
        """Get proof tree as JSON for web display."""
        tree_data = {
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "root_id": self.root_id,
            "metadata": {
                "total_nodes": len(self.nodes),
                "layout_algorithm": self.layout_algorithm,
                "timestamp": time.time()
            }
        }
        
        return json.dumps(tree_data, indent=2)


class VOIProofIndicators:
    """
    VOI indicator system for proof tactics.
    
    Displays:
    - Top-K tactic rankings with VOI bars
    - Confidence intervals and success probabilities
    - Human hint indicators
    - Tactic application history
    """
    
    def __init__(self):
        self.indicators: List[VOIIndicator] = []
        self.history: List[Dict[str, Any]] = []
        self.max_history = 50
    
    def update_indicators(self, tactic_scores: List[Tuple[str, TacticScore]], 
                         human_priors: List[HumanPrior] = None):
        """Update VOI indicators from tactic scores."""
        self.indicators.clear()
        
        # Create indicators from tactic scores
        for rank, (tactic_name, score) in enumerate(tactic_scores):
            # Check if this tactic has human hint support
            has_hint = False
            if human_priors:
                has_hint = any(self._hint_supports_tactic(hint, tactic_name) 
                             for hint in human_priors)
            
            indicator = VOIIndicator(
                tactic_name=tactic_name,
                voi_score=score.voi_estimate,
                confidence=score.success_probability,
                success_probability=score.success_probability,
                cost_estimate=score.cost_estimate,
                rank=rank + 1,
                human_hint=has_hint
            )
            
            self.indicators.append(indicator)
        
        # Record in history
        self._record_history()
        
        logger.debug(f"Updated VOI indicators: {len(self.indicators)} tactics")
    
    def _hint_supports_tactic(self, hint: HumanPrior, tactic_name: str) -> bool:
        """Check if human hint supports this tactic."""
        return (hasattr(hint, 'content') and 
                isinstance(hint.content, str) and 
                hint.content == tactic_name)
    
    def _record_history(self):
        """Record current indicators in history."""
        history_entry = {
            "timestamp": time.time(),
            "indicators": [indicator.to_dict() for indicator in self.indicators]
        }
        
        self.history.append(history_entry)
        
        # Limit history size
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_top_tactics(self, k: int = 5) -> List[VOIIndicator]:
        """Get top-K tactics by VOI score."""
        sorted_indicators = sorted(self.indicators, 
                                 key=lambda x: x.voi_score, 
                                 reverse=True)
        return sorted_indicators[:k]
    
    def get_indicators_json(self) -> str:
        """Get indicators as JSON for web display."""
        data = {
            "indicators": [indicator.to_dict() for indicator in self.indicators],
            "top_5": [indicator.to_dict() for indicator in self.get_top_tactics(5)],
            "history": self.history[-10:],  # Recent history
            "metadata": {
                "total_tactics": len(self.indicators),
                "has_human_hints": any(ind.human_hint for ind in self.indicators),
                "timestamp": time.time()
            }
        }
        
        return json.dumps(data, indent=2)


class ProofDashboard:
    """
    Combined proof dashboard with all visualization components.
    
    Integrates:
    - Proof tree visualization
    - VOI indicator bars  
    - Safety gauges
    - Resource usage monitoring
    - Comparison with LLM baselines
    """
    
    def __init__(self):
        self.tree_visualizer = ProofTreeVisualizer()
        self.voi_indicators = VOIProofIndicators()
        
        # Dashboard state
        self.current_state: Optional[ProofSearchState] = None
        self.safety_indicator: Optional[SafetyIndicator] = None
        self.comparison_data: Dict[str, Any] = {}
        
    def update_dashboard(self, state: ProofSearchState, 
                        tactic_scores: List[Tuple[str, TacticScore]],
                        safety_status: ProofSafetyStatus,
                        dominance_metrics: DominanceMetrics,
                        human_priors: List[HumanPrior] = None):
        """Update all dashboard components."""
        self.current_state = state
        
        # Update VOI indicators
        self.voi_indicators.update_indicators(tactic_scores, human_priors)
        
        # Update safety indicator
        self.safety_indicator = SafetyIndicator(
            overall_status=safety_status,
            dominance_score=dominance_metrics.overall_dominance,
            invariance_score=dominance_metrics.tactic_stability_score,
            resource_usage={
                "time": state.resources.time_used / state.resources.time_budget,
                "memory": state.resources.memory_used / state.resources.memory_budget,
                "steps": state.resources.steps_used / state.resources.step_budget
            }
        )
        
        logger.debug("Updated proof dashboard")
    
    def add_proof_step(self, action: ProofAction, subgoals: List[Sequent]) -> str:
        """Add a live proof step to visualization."""
        return self.tree_visualizer.add_live_step(action, subgoals)
    
    def set_llm_comparison(self, llm_name: str, llm_output: str, 
                          llm_success: bool, llm_time: float):
        """Set LLM comparison data."""
        self.comparison_data[llm_name] = {
            "output": llm_output,
            "success": llm_success,
            "time": llm_time,
            "timestamp": time.time()
        }
    
    def get_dashboard_json(self) -> str:
        """Get complete dashboard data as JSON.""" 
        data = {
            "proof_tree": json.loads(self.tree_visualizer.get_tree_json()),
            "voi_indicators": json.loads(self.voi_indicators.get_indicators_json()),
            "safety": self.safety_indicator.to_dict() if self.safety_indicator else None,
            "state": {
                "open_goals": len(self.current_state.open_goals) if self.current_state else 0,
                "closed_goals": len(self.current_state.closed_goals) if self.current_state else 0,
                "is_complete": self.current_state.is_complete if self.current_state else False,
                "complexity": self.current_state.proof_complexity if self.current_state else 0
            },
            "llm_comparison": self.comparison_data,
            "metadata": {
                "timestamp": time.time(),
                "version": "1.0"
            }
        }
        
        return json.dumps(data, indent=2)


class ProofReplaySystem:
    """
    Proof replay system for step-by-step visualization.
    
    Allows replay of proof construction with:
    - Step-by-step progression
    - Speed control and pause/resume
    - Jump to specific proof states
    - Comparison of different proof attempts
    """
    
    def __init__(self):
        self.proof_trace: List[Dict[str, Any]] = []
        self.current_step = 0
        self.playback_speed = 1.0
        self.is_playing = False
        
    def record_step(self, step_type: str, data: Dict[str, Any]):
        """Record a proof construction step."""
        step_record = {
            "step_number": len(self.proof_trace),
            "timestamp": time.time(),
            "step_type": step_type,
            "data": data
        }
        
        self.proof_trace.append(step_record)
        logger.debug(f"Recorded proof step: {step_type}")
    
    def record_tactic_application(self, action: ProofAction, 
                                 before_state: ProofSearchState,
                                 after_state: ProofSearchState,
                                 success: bool):
        """Record a tactic application step."""
        self.record_step("tactic_application", {
            "action": {
                "name": action.name,
                "type": action.tactic_type.value,
                "target_goal": str(action.target_goal) if action.target_goal else None,
                "parameters": action.parameters
            },
            "before_state": {
                "open_goals": [str(g) for g in before_state.open_goals],
                "complexity": before_state.proof_complexity
            },
            "after_state": {
                "open_goals": [str(g) for g in after_state.open_goals],
                "complexity": after_state.proof_complexity
            },
            "success": success
        })
    
    def record_voi_decision(self, candidate_actions: List[ProofAction],
                           selected_action: ProofAction,
                           voi_scores: List[float]):
        """Record VOI-based decision step."""
        self.record_step("voi_decision", {
            "candidates": [
                {"name": action.name, "type": action.tactic_type.value}
                for action in candidate_actions
            ],
            "selected": {
                "name": selected_action.name,
                "type": selected_action.tactic_type.value
            },
            "voi_scores": voi_scores
        })
    
    def record_oracle_call(self, oracle_type: str, query: str, 
                          response: Dict[str, Any]):
        """Record oracle system call."""
        self.record_step("oracle_call", {
            "oracle_type": oracle_type,
            "query": query,
            "response": response
        })
    
    def record_safety_event(self, event_type: str, details: Dict[str, Any]):
        """Record safety system event."""
        self.record_step("safety_event", {
            "event_type": event_type,
            "details": details
        })
    
    def play_replay(self, start_step: int = 0, end_step: Optional[int] = None):
        """Start replay playback."""
        self.current_step = start_step
        self.is_playing = True
        
        if end_step is None:
            end_step = len(self.proof_trace)
        
        logger.info(f"Starting proof replay: steps {start_step}-{end_step}")
    
    def pause_replay(self):
        """Pause replay playback."""
        self.is_playing = False
        logger.info("Paused proof replay")
    
    def step_forward(self) -> Optional[Dict[str, Any]]:
        """Step forward one step in replay."""
        if self.current_step < len(self.proof_trace):
            step = self.proof_trace[self.current_step]
            self.current_step += 1
            return step
        return None
    
    def step_backward(self) -> Optional[Dict[str, Any]]:
        """Step backward one step in replay."""
        if self.current_step > 0:
            self.current_step -= 1
            step = self.proof_trace[self.current_step]
            return step
        return None
    
    def jump_to_step(self, step_number: int) -> Optional[Dict[str, Any]]:
        """Jump to specific step."""
        if 0 <= step_number < len(self.proof_trace):
            self.current_step = step_number
            return self.proof_trace[step_number]
        return None
    
    def get_replay_json(self) -> str:
        """Get replay data as JSON."""
        data = {
            "proof_trace": self.proof_trace,
            "current_step": self.current_step,
            "total_steps": len(self.proof_trace),
            "playback_speed": self.playback_speed,
            "is_playing": self.is_playing,
            "metadata": {
                "trace_start_time": self.proof_trace[0]["timestamp"] if self.proof_trace else None,
                "trace_end_time": self.proof_trace[-1]["timestamp"] if self.proof_trace else None,
                "total_duration": (self.proof_trace[-1]["timestamp"] - self.proof_trace[0]["timestamp"] 
                                 if len(self.proof_trace) >= 2 else 0)
            }
        }
        
        return json.dumps(data, indent=2)
    
    def export_trace(self, filename: str):
        """Export proof trace to file."""
        with open(filename, 'w') as f:
            json.dump({
                "proof_trace": self.proof_trace,
                "metadata": {
                    "exported_at": time.time(),
                    "total_steps": len(self.proof_trace)
                }
            }, f, indent=2)
        
        logger.info(f"Exported proof trace to {filename}")
    
    def import_trace(self, filename: str):
        """Import proof trace from file."""
        with open(filename, 'r') as f:
            data = json.load(f)
        
        self.proof_trace = data["proof_trace"]
        self.current_step = 0
        
        logger.info(f"Imported proof trace from {filename}: {len(self.proof_trace)} steps")


def generate_html_dashboard(dashboard_json: str, output_path: str):
    """Generate HTML dashboard from JSON data.""" 
    html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Proof System Dashboard</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        
        .dashboard {
            display: grid;
            grid-template-columns: 2fr 1fr;
            grid-template-rows: auto 1fr;
            gap: 20px;
            height: 100vh;
        }
        
        .panel {
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .header {
            grid-column: 1 / -1;
            text-align: center;
        }
        
        .proof-tree {
            overflow: auto;
        }
        
        .indicators {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        
        .node {
            stroke: #333;
            stroke-width: 2px;
        }
        
        .node.goal { fill: #e3f2fd; }
        .node.proved { fill: #c8e6c9; }
        .node.tactic { fill: #fff3e0; }
        .node.failed { fill: #ffcdd2; }
        
        .voi-bar {
            height: 20px;
            margin: 5px 0;
            border-radius: 3px;
        }
        
        .voi-bar.high { background-color: #4caf50; }
        .voi-bar.medium { background-color: #ff9800; }
        .voi-bar.low { background-color: #f44336; }
        
        .safety-gauge {
            text-align: center;
        }
        
        .safety-green { color: #4caf50; }
        .safety-yellow { color: #ff9800; }
        .safety-red { color: #f44336; }
    </style>
</head>
<body>
    <div class="dashboard">
        <div class="panel header">
            <h1>Proof System Dashboard</h1>
            <div id="status"></div>
        </div>
        
        <div class="panel proof-tree">
            <h2>Proof Tree</h2>
            <div id="tree-container"></div>
        </div>
        
        <div class="panel indicators">
            <div>
                <h3>VOI Indicators</h3>
                <div id="voi-indicators"></div>
            </div>
            
            <div>
                <h3>Safety Status</h3>
                <div id="safety-gauge"></div>
            </div>
            
            <div>
                <h3>Resources</h3>
                <div id="resource-usage"></div>
            </div>
        </div>
    </div>

    <script>
        // Dashboard data
        const dashboardData = DASHBOARD_DATA_PLACEHOLDER;
        
        // Initialize dashboard
        function initDashboard() {
            updateStatus();
            drawProofTree();
            updateVOIIndicators();
            updateSafetyGauge();
            updateResourceUsage();
        }
        
        function updateStatus() {
            const status = dashboardData.state;
            document.getElementById('status').innerHTML = `
                <p>Goals: ${status.open_goals} open, ${status.closed_goals} closed</p>
                <p>Complete: ${status.is_complete ? 'Yes' : 'No'}</p>
                <p>Complexity: ${status.complexity.toFixed(2)}</p>
            `;
        }
        
        function drawProofTree() {
            const treeData = dashboardData.proof_tree;
            const container = d3.select('#tree-container');
            
            // Simple tree visualization
            const svg = container.append('svg')
                .attr('width', 600)
                .attr('height', 400);
            
            // Draw nodes
            const nodes = svg.selectAll('.node')
                .data(treeData.nodes)
                .enter().append('g')
                .attr('class', 'node')
                .attr('transform', d => `translate(${d.x + 300}, ${d.y + 50})`);
            
            nodes.append('rect')
                .attr('class', d => `node ${d.node_type}`)
                .attr('width', d => d.width)
                .attr('height', d => d.height)
                .attr('x', d => -d.width/2)
                .attr('y', d => -d.height/2);
            
            nodes.append('text')
                .attr('text-anchor', 'middle')
                .attr('dy', '0.35em')
                .text(d => d.content.length > 20 ? d.content.substring(0, 17) + '...' : d.content);
        }
        
        function updateVOIIndicators() {
            const voiData = dashboardData.voi_indicators;
            const container = d3.select('#voi-indicators');
            
            const indicators = container.selectAll('.indicator')
                .data(voiData.top_5)
                .enter().append('div')
                .attr('class', 'indicator');
            
            indicators.append('div')
                .text(d => `${d.rank}. ${d.tactic_name}`);
            
            indicators.append('div')
                .attr('class', d => `voi-bar ${d.voi_score > 0.7 ? 'high' : d.voi_score > 0.4 ? 'medium' : 'low'}`)
                .style('width', d => `${d.voi_score * 100}%`);
        }
        
        function updateSafetyGauge() {
            const safety = dashboardData.safety;
            if (!safety) return;
            
            const container = d3.select('#safety-gauge');
            container.html(`
                <div class="safety-gauge safety-${safety.overall_status}">
                    <h4>Status: ${safety.overall_status.toUpperCase()}</h4>
                    <p>Dominance: ${(safety.dominance_score * 100).toFixed(1)}%</p>
                    <p>Invariance: ${(safety.invariance_score * 100).toFixed(1)}%</p>
                </div>
            `);
        }
        
        function updateResourceUsage() {
            const safety = dashboardData.safety;
            if (!safety || !safety.resource_usage) return;
            
            const container = d3.select('#resource-usage');
            const resources = safety.resource_usage;
            
            container.html(`
                <div>Time: ${(resources.time * 100).toFixed(1)}%</div>
                <div>Memory: ${(resources.memory * 100).toFixed(1)}%</div>
                <div>Steps: ${(resources.steps * 100).toFixed(1)}%</div>
            `);
        }
        
        // Initialize dashboard
        initDashboard();
        
        // Auto-refresh (in real implementation)
        setInterval(() => {
            // Would fetch new data and update
        }, 1000);
    </script>
</body>
</html>
    """.replace("DASHBOARD_DATA_PLACEHOLDER", dashboard_json)
    
    with open(output_path, 'w') as f:
        f.write(html_template)
    
    logger.info(f"Generated HTML dashboard: {output_path}")


def generate_comparison_html(proof_output: str, llm_outputs: Dict[str, str], 
                           output_path: str):
    """Generate HTML comparison view between proof system and LLMs."""
    html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Proof System vs LLM Comparison</title>
    <style>
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        
        .comparison {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
        }
        
        .output-panel {
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .proof-system {
            border-left: 4px solid #4caf50;
        }
        
        .llm-output {
            border-left: 4px solid #2196f3;
        }
        
        .output-content {
            font-family: 'Courier New', monospace;
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 4px;
            white-space: pre-wrap;
            max-height: 500px;
            overflow-y: auto;
        }
        
        .valid-step { background-color: #e8f5e8; }
        .invalid-step { background-color: #ffeaea; }
        .hallucination { background-color: #fff3cd; }
    </style>
</head>
<body>
    <h1>Proof System vs LLM Comparison</h1>
    
    <div class="comparison">
        <div class="output-panel proof-system">
            <h2>🔒 Proof System (Kernel-Checked)</h2>
            <div class="output-content">PROOF_OUTPUT_PLACEHOLDER</div>
        </div>
        
        LLM_OUTPUTS_PLACEHOLDER
    </div>
    
    <div style="margin-top: 20px; padding: 20px; background: white; border-radius: 8px;">
        <h3>Key Differences:</h3>
        <ul>
            <li><strong>Proof System:</strong> Every step is kernel-checked and verifiable</li>
            <li><strong>LLMs:</strong> May contain hallucinations or invalid reasoning steps</li>
            <li><strong>Soundness:</strong> Proof system guarantees correctness, LLMs do not</li>
        </ul>
    </div>
</body>
</html>
    """
    
    # Generate LLM output panels
    llm_panels = []
    for llm_name, output in llm_outputs.items():
        panel = f"""
        <div class="output-panel llm-output">
            <h2>🤖 {llm_name}</h2>
            <div class="output-content">{output}</div>
        </div>
        """
        llm_panels.append(panel)
    
    html_content = html_template.replace(
        "PROOF_OUTPUT_PLACEHOLDER", proof_output
    ).replace(
        "LLM_OUTPUTS_PLACEHOLDER", "\n".join(llm_panels)
    )
    
    with open(output_path, 'w') as f:
        f.write(html_content)
    
    logger.info(f"Generated comparison HTML: {output_path}")