"""PUCT scoring algorithm for sub-goal selection.

Implements PUCT (Predictor + Upper Confidence Tree) scoring similar to
the existing VOI-MCTS system but adapted for hypothesis refinement.
"""

import numpy as np
import math
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PUCTNode:
    """Node in the PUCT scoring tree for sub-goals."""
    
    node_id: str
    visits: int = 0
    value_sum: float = 0.0
    prior_probability: float = 0.0
    children: Dict[str, 'PUCTNode'] = None
    parent: Optional['PUCTNode'] = None
    is_expanded: bool = False
    
    # Sub-goal specific attributes
    expected_information_gain: float = 0.0
    refinement_cost: float = 1.0
    success_probability: float = 0.5
    
    def __post_init__(self):
        if self.children is None:
            self.children = {}
    
    @property
    def average_value(self) -> float:
        """Average value from visits."""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits
    
    @property
    def ucb_value(self) -> float:
        """Upper confidence bound value."""
        if self.visits == 0:
            return float('inf')
        
        parent_visits = self.parent.visits if self.parent else 1
        exploration_term = math.sqrt(math.log(parent_visits) / self.visits)
        return self.average_value + exploration_term
    
    def add_visit(self, value: float) -> None:
        """Record a visit with associated value."""
        self.visits += 1
        self.value_sum += value
        
        logger.debug(f"Node {self.node_id}: visits={self.visits}, avg_value={self.average_value:.3f}")
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node."""
        return len(self.children) == 0


class PUCTScorer:
    """PUCT scoring for sub-goal selection in hypothesis refinement.
    
    Adapts the PUCT algorithm from game tree search to the problem of
    selecting which hypothesis refinements to attempt first.
    """
    
    def __init__(self, 
                 exploration_constant: float = 1.4,
                 value_weight: float = 0.6,
                 cost_weight: float = 0.4,
                 min_visits_for_expansion: int = 5):
        self.c_puct = exploration_constant
        self.value_weight = value_weight
        self.cost_weight = cost_weight
        self.min_visits = min_visits_for_expansion
        
        self.root_node: Optional[PUCTNode] = None
        self.node_cache: Dict[str, PUCTNode] = {}
        self.scoring_history: List[Dict[str, Any]] = []
        
        logger.info(f"Initialized PUCT scorer with c_puct={self.c_puct}, "
                   f"value_weight={self.value_weight}, cost_weight={self.cost_weight}")
    
    def compute_puct_score(self, node: PUCTNode, parent: Optional[PUCTNode] = None) -> float:
        """Compute PUCT score for a node.
        
        Combines exploitation (average value) and exploration (UCB term)
        with information gain and cost considerations.
        """
        try:
            if node.visits == 0:
                # Unvisited nodes get high priority
                return float('inf')
            
            # Exploitation term: average value weighted by success probability
            exploitation = node.average_value * node.success_probability
            
            # Exploration term: UCB with information gain prior
            if parent is None:
                parent_visits = 1
            else:
                parent_visits = max(parent.visits, 1)
            
            exploration_bonus = self.c_puct * node.prior_probability * math.sqrt(parent_visits) / (1 + node.visits)
            
            # Information value term: expected gain adjusted by cost
            info_value = node.expected_information_gain / max(node.refinement_cost, 1e-6)
            
            # Combine all terms
            puct_score = (
                self.value_weight * exploitation +
                self.cost_weight * info_value +
                exploration_bonus
            )
            
            logger.debug(f"PUCT score for {node.node_id}: exploitation={exploitation:.3f}, "
                        f"exploration={exploration_bonus:.3f}, info_value={info_value:.3f}, "
                        f"total={puct_score:.3f}")
            
            return puct_score
            
        except Exception as e:
            logger.error(f"Error computing PUCT score for {node.node_id}: {e}")
            return 0.0
    
    def select_best_child(self, parent: PUCTNode) -> Optional[PUCTNode]:
        """Select child with highest PUCT score."""
        if not parent.children:
            return None
        
        best_child = None
        best_score = float('-inf')
        
        for child in parent.children.values():
            score = self.compute_puct_score(child, parent)
            if score > best_score:
                best_score = score
                best_child = child
        
        if best_child:
            logger.debug(f"Selected child {best_child.node_id} with score {best_score:.3f}")
        
        return best_child
    
    def estimate_exploration_bonus(self, visits: int, parent_visits: int, 
                                 prior_prob: float = 0.5) -> float:
        """Compute UCB exploration bonus."""
        if visits == 0:
            return float('inf')
        
        return self.c_puct * prior_prob * math.sqrt(parent_visits) / (1 + visits)
    
    def update_node_value(self, node_id: str, outcome_value: float, 
                         information_gained: float) -> None:
        """Update node value based on refinement outcome."""
        if node_id not in self.node_cache:
            logger.warning(f"Node {node_id} not found in cache")
            return
        
        node = self.node_cache[node_id]
        
        # Combine outcome value with information gained
        combined_value = 0.7 * outcome_value + 0.3 * information_gained
        
        node.add_visit(combined_value)
        
        # Update expected information gain based on actual results
        if node.visits > 1:
            # Running average update
            alpha = 0.1  # Learning rate
            node.expected_information_gain = (
                (1 - alpha) * node.expected_information_gain + 
                alpha * information_gained
            )
        
        logger.info(f"Updated node {node_id}: value={combined_value:.3f}, "
                   f"visits={node.visits}, avg_value={node.average_value:.3f}")
    
    def create_node(self, node_id: str, sub_goal: Any = None, 
                   parent: Optional[PUCTNode] = None) -> PUCTNode:
        """Create a new PUCT node for a sub-goal."""
        if sub_goal is not None:
            node = PUCTNode(
                node_id=node_id,
                prior_probability=getattr(sub_goal, 'success_probability', 0.5),
                expected_information_gain=getattr(sub_goal, 'information_potential', 0.5),
                refinement_cost=getattr(sub_goal, 'expected_cost', 1.0),
                success_probability=getattr(sub_goal, 'success_probability', 0.5),
                parent=parent
            )
        else:
            node = PUCTNode(node_id=node_id, parent=parent)
        
        self.node_cache[node_id] = node
        
        if parent is not None:
            parent.children[node_id] = node
        
        logger.debug(f"Created node {node_id} with prior_prob={node.prior_probability:.3f}")
        return node
    
    def get_root_node(self, create_if_missing: bool = True) -> Optional[PUCTNode]:
        """Get or create root node."""
        if self.root_node is None and create_if_missing:
            self.root_node = self.create_node("root")
        return self.root_node
    
    def expand_node(self, node: PUCTNode, sub_goals: List[Any]) -> None:
        """Expand a node by adding children for available sub-goals."""
        if node.is_expanded:
            return
        
        for i, sub_goal in enumerate(sub_goals):
            child_id = f"{node.node_id}_child_{i}"
            self.create_node(child_id, sub_goal, parent=node)
        
        node.is_expanded = True
        logger.info(f"Expanded node {node.node_id} with {len(sub_goals)} children")
    
    def select_path(self, max_depth: int = 10) -> List[PUCTNode]:
        """Select a path from root to leaf using PUCT scores."""
        path = []
        current = self.get_root_node()
        
        if current is None:
            return path
        
        depth = 0
        while current is not None and not current.is_leaf() and depth < max_depth:
            path.append(current)
            current = self.select_best_child(current)
            depth += 1
        
        if current is not None:
            path.append(current)
        
        logger.debug(f"Selected path of length {len(path)}, ending at {path[-1].node_id if path else 'None'}")
        return path
    
    def backup_value(self, path: List[PUCTNode], value: float) -> None:
        """Backup value along the path."""
        for node in reversed(path):
            node.add_visit(value)
            # Slight decay for nodes further from leaf
            value *= 0.95
        
        logger.debug(f"Backed up value along path of {len(path)} nodes")
    
    def get_best_action(self, node: Optional[PUCTNode] = None) -> Optional[str]:
        """Get the best action based on visit counts and values."""
        if node is None:
            node = self.root_node
        
        if node is None or not node.children:
            return None
        
        # Select child with highest visit count (most promising)
        best_child = max(node.children.values(), key=lambda n: n.visits)
        return best_child.node_id
    
    def get_action_probabilities(self, node: Optional[PUCTNode] = None, 
                               temperature: float = 1.0) -> Dict[str, float]:
        """Get probability distribution over actions."""
        if node is None:
            node = self.root_node
        
        if node is None or not node.children:
            return {}
        
        # Compute probabilities based on visit counts with temperature
        visits = np.array([child.visits for child in node.children.values()])
        
        if temperature == 0:
            # Greedy selection
            probs = np.zeros_like(visits, dtype=float)
            probs[np.argmax(visits)] = 1.0
        else:
            # Softmax with temperature
            log_visits = np.log(visits + 1e-8) / temperature
            exp_visits = np.exp(log_visits - np.max(log_visits))
            probs = exp_visits / np.sum(exp_visits)
        
        return {child_id: prob for child_id, prob in 
                zip(node.children.keys(), probs)}
    
    def reset(self) -> None:
        """Reset the scorer state."""
        self.root_node = None
        self.node_cache.clear()
        self.scoring_history.clear()
        logger.info("Reset PUCT scorer state")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get scoring statistics."""
        total_nodes = len(self.node_cache)
        total_visits = sum(node.visits for node in self.node_cache.values())
        
        avg_value = 0.0
        if total_visits > 0:
            total_value = sum(node.value_sum for node in self.node_cache.values())
            avg_value = total_value / total_visits
        
        return {
            "total_nodes": total_nodes,
            "total_visits": total_visits,
            "average_value": avg_value,
            "exploration_constant": self.c_puct,
            "root_visits": self.root_node.visits if self.root_node else 0
        }