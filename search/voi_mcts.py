"""
VOI-MCTS Core Implementation

Implements the Value of Information Monte Carlo Tree Search algorithm with:
- Cost-aware PUCT scoring function
- Utility estimation with entropy bonuses and effort penalties
- Budgeted path search with progressive widening
- Option-aware rollouts for multi-step planning
- Integration with Blackwell dominance checking

PUCT Formula: Score(s,a) = Û(s,a) + c·ln N(s)/(1+n(s,a))
Utility: Û = E[ΔR/cost] + βE[ΔH] - ηVar(ΔR) - effort_penalties
"""

import math
import time
import random
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set, Callable
from collections import defaultdict
from statistics import mean, variance

from lrm.ir.types import IRNode, Action
from lrm.ir.validator import IRValidator
from .blackwell import BlackwellPruner
from .progressive_widen import ProgressiveWidener, WideningConfig
from .transpo import TranspositionTable
from .budget_controller import BudgetController, BudgetLimits


logger = logging.getLogger(__name__)


@dataclass
class CostVector:
    """4D cost vector per specification"""
    delta_t: float  # Time cost
    delta_e: float  # Energy cost  
    delta_cost: float  # Financial cost
    delta_risk: float  # Risk cost
    
    def __add__(self, other: 'CostVector') -> 'CostVector':
        return CostVector(
            delta_t=self.delta_t + other.delta_t,
            delta_e=self.delta_e + other.delta_e,
            delta_cost=self.delta_cost + other.delta_cost,
            delta_risk=self.delta_risk + other.delta_risk
        )
    
    def __mul__(self, scalar: float) -> 'CostVector':
        return CostVector(
            delta_t=self.delta_t * scalar,
            delta_e=self.delta_e * scalar,
            delta_cost=self.delta_cost * scalar,
            delta_risk=self.delta_risk * scalar
        )
    
    def magnitude(self) -> float:
        """Total cost magnitude for budgeting"""
        return self.delta_t + self.delta_e + self.delta_cost + self.delta_risk


@dataclass 
class Rollout:
    """Single rollout sample for utility estimation"""
    delta_reward: float
    delta_entropy: float
    cost: CostVector
    expand_bytes: int
    compute_steps: int
    
    @property
    def reward_per_cost(self) -> float:
        """Reward efficiency ratio"""
        total_cost = self.cost.magnitude()
        return self.delta_reward / max(total_cost, 1e-6)


@dataclass
class MCTSNode:
    """MCTS tree node with VOI-specific data"""
    state: Any  # Game state representation
    action: Optional[Action] = None  # Action that led to this state
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = field(default_factory=list)
    
    # MCTS statistics
    visit_count: int = 0
    rollouts: List[Rollout] = field(default_factory=list)
    
    # VOI-specific tracking
    total_cost: CostVector = field(default_factory=lambda: CostVector(0,0,0,0))
    depth: int = 0
    is_terminal: bool = False
    is_expanded: bool = False
    
    # Progressive widening
    available_actions: List[Action] = field(default_factory=list)
    expanded_actions: Set[Action] = field(default_factory=set)
    
    @property
    def utility_estimate(self) -> float:
        """Current utility estimate from rollouts"""
        if not self.rollouts:
            return 0.0
        return mean(r.reward_per_cost for r in self.rollouts)
    
    @property
    def entropy_estimate(self) -> float:
        """Current entropy estimate"""
        if not self.rollouts:
            return 0.0
        return mean(r.delta_entropy for r in self.rollouts)
    
    @property
    def reward_variance(self) -> float:
        """Reward variance for risk penalty"""
        if len(self.rollouts) < 2:
            return 0.0
        rewards = [r.delta_reward for r in self.rollouts]
        return variance(rewards)


@dataclass
class SearchConfig:
    """Configuration for VOI-MCTS search"""
    # PUCT parameters
    c_puct: float = 1.0  # Exploration constant
    beta: float = 0.3    # Entropy weight {0.1, 0.3, 0.6}
    eta: float = 0.2     # Variance penalty {0, 0.2}
    
    # Effort penalties
    lambda_step: float = 0.1     # Step cost penalty {0, 0.1, 0.3}
    lambda_bytes: float = 1e-5   # Expand-bytes penalty {0, 1e-5}
    lambda_comp: float = 1e-4    # Computation penalty
    
    # Budget control
    budget_total: float = 1000.0
    budget_per_rollout: float = 10.0
    max_depth: int = 20
    depth_penalty: float = 0.02  # d/step penalties {0, 0.02}
    
    # Search limits
    max_simulations: int = 1000
    time_limit: float = 30.0     # seconds
    min_visits_to_expand: int = 5
    
    # Progressive widening
    widening_alpha: float = 0.5  # k(n) = ⌊n^α⌋
    max_children_per_node: int = 10
    
    # Integration flags
    enable_blackwell: bool = True
    enable_transposition: bool = True
    enable_budget_control: bool = True


class VOIMCTSSearcher:
    """Value of Information Monte Carlo Tree Search implementation"""
    
    def __init__(self, config: SearchConfig):
        self.config = config
        
        # Core components
        self.blackwell_pruner = BlackwellPruner() if config.enable_blackwell else None
        
        # Create widening config from search config
        widening_config = WideningConfig(
            alpha=config.widening_alpha,
            max_children=config.max_children_per_node
        )
        self.progressive_widener = ProgressiveWidener(widening_config)
        
        self.transposition_table = TranspositionTable() if config.enable_transposition else None
        
        # Create budget limits from search config
        if config.enable_budget_control:
            budget_limits = BudgetLimits(
                max_time=config.time_limit,
                max_energy=config.budget_total,
                max_cost=config.budget_per_rollout * config.max_simulations,
                max_risk=1.0
            )
            self.budget_controller = BudgetController(budget_limits)
        else:
            self.budget_controller = None
        
        # Search state
        self.root: Optional[MCTSNode] = None
        self.ir_validator = IRValidator(enable_blackwell=config.enable_blackwell)
        
        # Statistics
        self.total_simulations = 0
        self.total_rollouts = 0
        self.pruned_by_dominance = 0
        self.cache_hits = 0
        
    def search(self, initial_state: Any, action_generator: Callable[[Any], List[Action]], 
               reward_function: Callable[[Any], float], 
               transition_function: Callable[[Any, Action], Any],
               terminal_check: Callable[[Any], bool]) -> Tuple[MCTSNode, Dict[str, Any]]:
        """
        Execute VOI-MCTS search from initial state
        
        Returns:
            - Root node with search tree
            - Search statistics dictionary
        """
        start_time = time.time()
        self.root = MCTSNode(state=initial_state, depth=0)
        
        # Initialize available actions
        self.root.available_actions = action_generator(initial_state)
        self.root.is_terminal = terminal_check(initial_state)
        
        logger.info(f"Starting VOI-MCTS search with {len(self.root.available_actions)} initial actions")
        
        simulation_count = 0
        while (simulation_count < self.config.max_simulations and 
               time.time() - start_time < self.config.time_limit):
            
            if self.budget_controller and self.budget_controller.is_budget_exhausted():
                logger.info("Budget exhausted, terminating search")
                break
                
            # Single MCTS simulation
            self._simulate(self.root, action_generator, reward_function, 
                          transition_function, terminal_check)
            simulation_count += 1
            self.total_simulations += 1
        
        search_time = time.time() - start_time
        stats = self._compute_search_stats(search_time)
        
        logger.info(f"VOI-MCTS search completed: {simulation_count} simulations in {search_time:.2f}s")
        
        return self.root, stats
    
    def _simulate(self, node: MCTSNode, action_generator: Callable, 
                 reward_function: Callable, transition_function: Callable,
                 terminal_check: Callable) -> float:
        """Single MCTS simulation with VOI-aware rollout"""
        
        if node.is_terminal:
            reward = reward_function(node.state)
            return reward
        
        # Selection: traverse down to leaf using PUCT
        selected_node = self._select_leaf(node)
        
        # Expansion: add new child if not fully expanded
        if not selected_node.is_terminal and self._should_expand(selected_node):
            child_node = self._expand_node(selected_node, action_generator, 
                                         transition_function, terminal_check)
            if child_node:
                selected_node = child_node
        
        # Rollout: estimate value with VOI-aware policy
        rollout_result = self._rollout(selected_node, action_generator, reward_function,
                                     transition_function, terminal_check)
        
        # Backpropagation: update all ancestors
        self._backpropagate(selected_node, rollout_result)
        
        return rollout_result.delta_reward
    
    def _select_leaf(self, node: MCTSNode) -> MCTSNode:
        """Select leaf node using PUCT formula"""
        current = node
        
        while current.children and current.is_expanded:
            best_child = None
            best_score = float('-inf')
            
            for child in current.children:
                score = self._compute_puct_score(child, current)
                if score > best_score:
                    best_score = score
                    best_child = child
            
            if best_child is None:
                break
            current = best_child
        
        return current
    
    def _compute_puct_score(self, child: MCTSNode, parent: MCTSNode) -> float:
        """
        Compute PUCT score: Û(s,a) + c·ln N(s)/(1+n(s,a))
        where Û = E[ΔR/cost] + βE[ΔH] - ηVar(ΔR) - effort_penalties
        """
        if child.visit_count == 0:
            return float('inf')  # Unvisited nodes get highest priority
        
        # Utility estimate with VOI components
        utility = child.utility_estimate
        entropy_bonus = self.config.beta * child.entropy_estimate
        variance_penalty = self.config.eta * child.reward_variance
        
        # Effort penalties
        effort_penalty = 0.0
        if child.rollouts:
            avg_rollout = child.rollouts[-1]  # Use most recent for penalties
            effort_penalty += self.config.lambda_step  # Step penalty
            effort_penalty += self.config.lambda_bytes * avg_rollout.expand_bytes  # Bytes penalty
            effort_penalty += self.config.lambda_comp * avg_rollout.compute_steps  # Compute penalty
        
        # Depth regularization
        depth_penalty = self.config.depth_penalty * child.depth
        
        # Combined utility
        u_hat = utility + entropy_bonus - variance_penalty - effort_penalty - depth_penalty
        
        # Exploration term
        exploration = self.config.c_puct * math.sqrt(math.log(parent.visit_count + 1) / (1 + child.visit_count))
        
        return u_hat + exploration
    
    def _should_expand(self, node: MCTSNode) -> bool:
        """Check if node should be expanded"""
        if node.is_terminal or node.is_expanded:
            return False
            
        # Progressive widening: expand only if visit threshold met
        if node.visit_count < self.config.min_visits_to_expand:
            return False
        
        # Check if we can add more children via progressive widening
        max_children = self.progressive_widener.max_children(node.visit_count)
        return len(node.children) < min(max_children, len(node.available_actions))
    
    def _expand_node(self, node: MCTSNode, action_generator: Callable,
                    transition_function: Callable, terminal_check: Callable) -> Optional[MCTSNode]:
        """Expand node by adding a new child"""
        
        # Find next action to expand via progressive widening
        unexpanded_actions = [a for a in node.available_actions if a not in node.expanded_actions]
        
        if not unexpanded_actions:
            node.is_expanded = True
            return None
        
        # Select action (could be random or guided by heuristics)
        action = random.choice(unexpanded_actions)
        node.expanded_actions.add(action)
        
        # Check Blackwell dominance if enabled
        if self.blackwell_pruner and self.blackwell_pruner.is_dominated(action, node.state):
            self.pruned_by_dominance += 1
            logger.debug(f"Action {action} pruned by Blackwell dominance")
            return None
        
        # Apply transition
        try:
            next_state = transition_function(node.state, action)
        except Exception as e:
            logger.warning(f"Transition failed for action {action}: {e}")
            return None
        
        # Check transposition table
        if self.transposition_table:
            canonical_state = self.transposition_table.get_canonical_state(next_state)
            if canonical_state in self.transposition_table:
                self.cache_hits += 1
                existing_node = self.transposition_table[canonical_state]
                existing_node.parent = node
                node.children.append(existing_node)
                return existing_node
        
        # Create new child node
        child = MCTSNode(
            state=next_state,
            action=action,
            parent=node,
            depth=node.depth + 1,
            is_terminal=terminal_check(next_state)
        )
        
        # Set available actions for child
        if not child.is_terminal:
            child.available_actions = action_generator(next_state)
        
        node.children.append(child)
        
        # Add to transposition table
        if self.transposition_table:
            canonical_state = self.transposition_table.get_canonical_state(next_state)
            self.transposition_table[canonical_state] = child
        
        return child
    
    def _rollout(self, node: MCTSNode, action_generator: Callable,
                reward_function: Callable, transition_function: Callable,
                terminal_check: Callable) -> Rollout:
        """
        Perform VOI-aware rollout from node
        
        Uses option-aware rollouts for multi-step planning with budget tracking
        """
        current_state = node.state
        current_depth = node.depth
        rollout_cost = CostVector(0, 0, 0, 0)
        expand_bytes = 0
        compute_steps = 0
        initial_reward = reward_function(current_state)
        
        # Rollout budget from configuration
        remaining_budget = self.config.budget_per_rollout
        max_rollout_depth = min(self.config.max_depth - current_depth, 10)
        
        for step in range(max_rollout_depth):
            if terminal_check(current_state) or remaining_budget <= 0:
                break
            
            # Generate available actions
            actions = action_generator(current_state)
            if not actions:
                break
            
            # Simple rollout policy (could be enhanced with learned policy)
            action = random.choice(actions)
            
            # Estimate action cost (simplified)
            action_cost = self._estimate_action_cost(action)
            if action_cost.magnitude() > remaining_budget:
                break
            
            # Apply action
            try:
                current_state = transition_function(current_state, action)
                rollout_cost = rollout_cost + action_cost
                remaining_budget -= action_cost.magnitude()
                compute_steps += 1
                
                # Track expand bytes for expand actions
                if hasattr(action, 'type') and 'expand' in str(action.type).lower():
                    expand_bytes += random.randint(100, 1000)  # Estimate
                
            except Exception as e:
                logger.debug(f"Rollout action failed: {e}")
                break
        
        # Compute final reward and entropy
        final_reward = reward_function(current_state)
        delta_reward = final_reward - initial_reward
        
        # Estimate entropy change (simplified)
        delta_entropy = self._estimate_entropy_change(node.state, current_state)
        
        rollout = Rollout(
            delta_reward=delta_reward,
            delta_entropy=delta_entropy,
            cost=rollout_cost,
            expand_bytes=expand_bytes,
            compute_steps=compute_steps
        )
        
        self.total_rollouts += 1
        
        # Update budget controller
        if self.budget_controller:
            self.budget_controller.consume_budget(rollout_cost.magnitude())
        
        return rollout
    
    def _estimate_action_cost(self, action: Action) -> CostVector:
        """Estimate cost of an action (simplified implementation)"""
        # This should integrate with actual cost estimation from games
        base_cost = CostVector(
            delta_t=random.uniform(1.0, 10.0),
            delta_e=random.uniform(0.01, 0.1), 
            delta_cost=random.uniform(0.001, 0.01),
            delta_risk=random.uniform(0.0, 0.05)
        )
        
        # Scale based on action type
        if hasattr(action, 'type'):
            action_type = str(action.type).lower()
            if 'expand' in action_type:
                return base_cost * 2.0
            elif 'query' in action_type:
                return base_cost * 1.5
            elif 'collapse' in action_type:
                return base_cost * 1.2
        
        return base_cost
    
    def _estimate_entropy_change(self, old_state: Any, new_state: Any) -> float:
        """Estimate entropy change between states (simplified)"""
        # This should integrate with actual entropy estimation
        # For now, use a simple heuristic
        return random.uniform(-0.5, 1.5)  # Entropy typically increases
    
    def _backpropagate(self, node: MCTSNode, rollout: Rollout) -> None:
        """Backpropagate rollout result up the tree"""
        current = node
        
        while current is not None:
            current.visit_count += 1
            current.rollouts.append(rollout)
            current.total_cost = current.total_cost + rollout.cost
            
            # Maintain rollout history (limit size for memory)
            if len(current.rollouts) > 100:
                current.rollouts = current.rollouts[-50:]  # Keep recent rollouts
            
            current = current.parent
    
    def get_best_action(self) -> Optional[Action]:
        """Get best action from root based on visit counts"""
        if not self.root or not self.root.children:
            return None
        
        best_child = max(self.root.children, key=lambda c: c.visit_count)
        return best_child.action
    
    def get_action_values(self) -> Dict[Action, float]:
        """Get value estimates for all root actions"""
        if not self.root or not self.root.children:
            return {}
        
        return {child.action: child.utility_estimate for child in self.root.children}
    
    def _compute_search_stats(self, search_time: float) -> Dict[str, Any]:
        """Compute comprehensive search statistics"""
        stats = {
            'total_simulations': self.total_simulations,
            'total_rollouts': self.total_rollouts,
            'search_time': search_time,
            'simulations_per_second': self.total_simulations / max(search_time, 1e-6),
            'pruned_by_dominance': self.pruned_by_dominance,
            'cache_hits': self.cache_hits,
            'tree_depth': self._compute_tree_depth(self.root) if self.root else 0,
            'tree_size': self._compute_tree_size(self.root) if self.root else 0,
            'average_branching_factor': self._compute_avg_branching_factor(self.root) if self.root else 0,
        }
        
        if self.budget_controller:
            stats.update(self.budget_controller.get_stats())
        
        if self.blackwell_pruner:
            stats.update(self.blackwell_pruner.get_stats())
        
        return stats
    
    def _compute_tree_depth(self, node: MCTSNode) -> int:
        """Compute maximum depth of search tree"""
        if not node.children:
            return node.depth
        return max(self._compute_tree_depth(child) for child in node.children)
    
    def _compute_tree_size(self, node: MCTSNode) -> int:
        """Compute total number of nodes in search tree"""
        size = 1
        for child in node.children:
            size += self._compute_tree_size(child)
        return size
    
    def _compute_avg_branching_factor(self, node: MCTSNode) -> float:
        """Compute average branching factor of search tree"""
        internal_nodes = []
        self._collect_internal_nodes(node, internal_nodes)
        
        if not internal_nodes:
            return 0.0
        
        total_children = sum(len(n.children) for n in internal_nodes)
        return total_children / len(internal_nodes)
    
    def _collect_internal_nodes(self, node: MCTSNode, internal_nodes: List[MCTSNode]) -> None:
        """Collect all internal nodes for branching factor calculation"""
        if node.children:
            internal_nodes.append(node)
            for child in node.children:
                self._collect_internal_nodes(child, internal_nodes)
    
    def reset(self) -> None:
        """Reset searcher state for new search"""
        self.root = None
        self.total_simulations = 0
        self.total_rollouts = 0
        self.pruned_by_dominance = 0
        self.cache_hits = 0
        
        if self.transposition_table:
            self.transposition_table.clear()
        
        if self.budget_controller:
            self.budget_controller.reset()
        
        if self.blackwell_pruner:
            self.blackwell_pruner.reset()