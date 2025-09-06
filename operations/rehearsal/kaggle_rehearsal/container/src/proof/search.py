"""
Proof Search Integration - VOI Planning for Proofs

Integrates proof search with Value of Information planning, building on the
existing ARC VOI system. Treats proof construction as state space search
where:
- States: (open_goals, context, lemmas, resources, priors)
- Actions: tactic applications and oracle calls
- Potential function: Φ(S) measuring proof complexity and progress
- VOI: Expected reduction in proof complexity minus cost

Components:
- ProofSearchState: State representation for proof search
- ProofVOIPlanner: VOI-based tactic selection and proof planning
- ProofSearchIntegration: Integration with existing ARC planner
- ProofCRMOperations: Collapse/expand proof subtrees with memory management
"""

import logging
import time
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set, Callable
from enum import Enum
import numpy as np

from .kernel import ProofKernel, Sequent, Formula, Environment, ProofObject
from .tactics import TacticDSL, Tactic, TacticScore, TacticType
from ..arc.voi import VOIChooser, SubGoal, SubGoalType, PUCTScorer
from ..arc.planner import HypothesisState, CRMOperations

logger = logging.getLogger(__name__)


class ProofSearchStatus(Enum):
    """Status of proof search."""
    SEARCHING = "searching"
    PROVED = "proved"
    FAILED = "failed"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"


@dataclass
class ProofResources:
    """Resource tracking for proof search."""
    time_budget: float = 60.0        # Total time budget (seconds)
    memory_budget: int = 1000        # Memory budget (MB)  
    step_budget: int = 1000          # Maximum proof steps
    oracle_budget: int = 10          # Oracle call budget
    
    time_used: float = 0.0
    memory_used: int = 0
    steps_used: int = 0
    oracle_calls_used: int = 0
    
    @property
    def time_remaining(self) -> float:
        return max(0.0, self.time_budget - self.time_used)
    
    @property
    def memory_remaining(self) -> int:
        return max(0, self.memory_budget - self.memory_used)
    
    @property
    def steps_remaining(self) -> int:
        return max(0, self.step_budget - self.steps_used)
    
    @property
    def oracle_calls_remaining(self) -> int:
        return max(0, self.oracle_budget - self.oracle_calls_used)
    
    @property
    def is_exhausted(self) -> bool:
        return (self.time_remaining <= 0 or 
                self.memory_remaining <= 0 or
                self.steps_remaining <= 0)


@dataclass
class ProofSearchState:
    """State representation for proof search."""
    open_goals: List[Sequent] = field(default_factory=list)
    closed_goals: List[Sequent] = field(default_factory=list)
    context: List[Formula] = field(default_factory=list)
    lemmas: Dict[str, Formula] = field(default_factory=dict)
    resources: ProofResources = field(default_factory=ProofResources)
    tactic_priors: Dict[str, float] = field(default_factory=dict)
    current_proof: Optional[ProofObject] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_complete(self) -> bool:
        """Check if proof is complete (no open goals)."""
        return len(self.open_goals) == 0
    
    @property 
    def proof_complexity(self) -> float:
        """Compute current proof complexity for potential function."""
        if self.is_complete:
            return 0.0
        
        # Φ(S) = α·size + β·depth + γ·entropy
        alpha, beta, gamma = 1.0, 0.5, 0.3
        
        total_size = sum(self._formula_size(g.goal) for g in self.open_goals)
        max_depth = max((self._formula_depth(g.goal) for g in self.open_goals), default=0)
        entropy = self._symbolic_entropy()
        
        return alpha * total_size + beta * max_depth + gamma * entropy
    
    def _formula_size(self, formula: Formula) -> int:
        """Compute syntactic size of formula."""
        if isinstance(formula, (str, int, bool)):
            return 1
        elif isinstance(formula, list):
            return 1 + sum(self._formula_size(f) for f in formula)
        else:
            return 1
    
    def _formula_depth(self, formula: Formula) -> int:
        """Compute syntactic depth of formula."""
        if isinstance(formula, (str, int, bool)):
            return 1
        elif isinstance(formula, list):
            return 1 + max((self._formula_depth(f) for f in formula), default=0)
        else:
            return 1
    
    def _symbolic_entropy(self) -> float:
        """Compute symbolic entropy of open goals."""
        if not self.open_goals:
            return 0.0
        
        # Count formula types in open goals
        type_counts = {}
        for goal in self.open_goals:
            formula_type = self._get_formula_type(goal.goal)
            type_counts[formula_type] = type_counts.get(formula_type, 0) + 1
        
        # Compute entropy
        total = sum(type_counts.values())
        entropy = 0.0
        for count in type_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        
        return entropy
    
    def _get_formula_type(self, formula: Formula) -> str:
        """Get the type of a formula for entropy calculation."""
        if isinstance(formula, str):
            return "atom"
        elif isinstance(formula, bool):
            return "bool"
        elif isinstance(formula, list) and formula:
            return formula[0]  # First element is the operator
        else:
            return "other"
    
    def clone(self) -> 'ProofSearchState':
        """Create a deep copy of this state."""
        return ProofSearchState(
            open_goals=self.open_goals.copy(),
            closed_goals=self.closed_goals.copy(), 
            context=self.context.copy(),
            lemmas=self.lemmas.copy(),
            resources=ProofResources(
                time_budget=self.resources.time_budget,
                memory_budget=self.resources.memory_budget,
                step_budget=self.resources.step_budget,
                oracle_budget=self.resources.oracle_budget,
                time_used=self.resources.time_used,
                memory_used=self.resources.memory_used,
                steps_used=self.resources.steps_used,
                oracle_calls_used=self.resources.oracle_calls_used
            ),
            tactic_priors=self.tactic_priors.copy(),
            current_proof=self.current_proof,
            metadata=self.metadata.copy()
        )


@dataclass
class ProofAction:
    """A proof search action (tactic application or oracle call)."""
    name: str
    tactic_type: TacticType
    target_goal: Optional[Sequent] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    estimated_cost: float = 1.0
    estimated_success_prob: float = 0.5


class ProofVOIPlanner:
    """
    Value of Information planner for proof search.
    
    Adapts the ARC VOI planning system for proof construction,
    treating tactic applications as epistemic actions with measurable
    information value.
    """
    
    def __init__(self, tactic_dsl: TacticDSL):
        self.tactic_dsl = tactic_dsl
        self.voi_chooser = VOIChooser()
        self.puct_scorer = PUCTScorer()
        
        # VOI parameters
        self.lambda_m = 0.1  # Memory cost weight
        self.lambda_t = 0.1  # Time cost weight
        self.exploration_constant = 1.4  # PUCT exploration
        
        # Tactic priors and statistics
        self.tactic_stats: Dict[str, Dict[str, float]] = {}
        self.success_history: List[Tuple[str, bool, float]] = []
    
    def plan_next_action(self, state: ProofSearchState, 
                        top_k: int = 5) -> List[Tuple[ProofAction, float]]:
        """
        Plan the next proof action using VOI optimization.
        
        Args:
            state: Current proof search state
            top_k: Number of top actions to return
            
        Returns:
            List of (action, voi_score) tuples sorted by VOI
        """
        if state.is_complete:
            return []
        
        # Generate candidate actions
        actions = self._generate_candidate_actions(state)
        
        # Score actions by VOI
        scored_actions = []
        for action in actions:
            voi_score = self._compute_voi(action, state)
            scored_actions.append((action, voi_score))
        
        # Sort by VOI score and return top-k
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        return scored_actions[:top_k]
    
    def _generate_candidate_actions(self, state: ProofSearchState) -> List[ProofAction]:
        """Generate candidate actions for current state."""
        actions = []
        
        # Generate tactic actions for each open goal
        for goal in state.open_goals:
            # Get applicable tactics
            applicable_tactics = self.tactic_dsl.get_applicable_tactics(goal)
            
            for tactic_name, tactic in applicable_tactics:
                action = ProofAction(
                    name=tactic_name,
                    tactic_type=tactic.tactic_type,
                    target_goal=goal,
                    estimated_cost=tactic.avg_cost,
                    estimated_success_prob=tactic.success_rate
                )
                actions.append(action)
        
        # Add oracle actions (if budget allows)
        if state.resources.oracle_calls_remaining > 0:
            actions.extend(self._generate_oracle_actions(state))
        
        # Add CRM actions (collapse/expand)
        actions.extend(self._generate_crm_actions(state))
        
        return actions
    
    def _generate_oracle_actions(self, state: ProofSearchState) -> List[ProofAction]:
        """Generate oracle call actions."""
        # TODO: Generate SAT/SMT/ATP oracle actions
        return []
    
    def _generate_crm_actions(self, state: ProofSearchState) -> List[ProofAction]:
        """Generate CRM (memory management) actions."""
        actions = []
        
        # Collapse action if memory pressure high
        if state.resources.memory_used > 0.8 * state.resources.memory_budget:
            actions.append(ProofAction(
                name="collapse_subtree",
                tactic_type=TacticType.STRUCTURAL,
                estimated_cost=0.1,
                estimated_success_prob=1.0
            ))
        
        # Expand action if we have collapsed subtrees
        if "collapsed_subtrees" in state.metadata:
            actions.append(ProofAction(
                name="expand_subtree", 
                tactic_type=TacticType.STRUCTURAL,
                estimated_cost=0.5,
                estimated_success_prob=1.0
            ))
        
        return actions
    
    def _compute_voi(self, action: ProofAction, state: ProofSearchState) -> float:
        """
        Compute Value of Information for an action.
        
        VOI(a) = E[ΔΦ | a] - c(a) - λ_m·ΔM - λ_t·Δt
        """
        # Expected change in potential function
        expected_phi_change = self._estimate_phi_change(action, state)
        
        # Action cost
        cost = action.estimated_cost
        
        # Memory cost (estimated)
        memory_cost = self.lambda_m * self._estimate_memory_change(action, state)
        
        # Time cost
        time_cost = self.lambda_t * cost  # Assume cost correlates with time
        
        # Compute VOI
        voi = expected_phi_change - cost - memory_cost - time_cost
        
        # Add exploration bonus (PUCT-style)
        visit_count = self._get_action_visit_count(action)
        exploration_bonus = (self.exploration_constant * 
                           math.sqrt(math.log(max(1, sum(self._get_total_visits()))) / 
                                   max(1, visit_count)))
        
        return voi + exploration_bonus
    
    def _estimate_phi_change(self, action: ProofAction, state: ProofSearchState) -> float:
        """Estimate expected change in potential function Φ(S)."""
        if action.target_goal is None:
            return 0.0
        
        current_phi = state.proof_complexity
        
        # Estimate complexity reduction based on tactic type and goal
        if action.tactic_type == TacticType.INTRO:
            # Introduction typically decomposes complex goals
            goal_complexity = state._formula_size(action.target_goal.goal)
            return action.estimated_success_prob * goal_complexity * 0.5
        
        elif action.tactic_type == TacticType.ELIM:
            # Elimination uses hypotheses to simplify goals
            return action.estimated_success_prob * 0.3 * current_phi
        
        elif action.tactic_type == TacticType.REWRITE:
            # Rewriting can significantly simplify expressions
            return action.estimated_success_prob * 0.4 * current_phi
        
        elif action.tactic_type == TacticType.SIMP:
            # Simplification removes complexity
            return action.estimated_success_prob * 0.6 * current_phi
        
        elif action.tactic_type == TacticType.ORACLE:
            # Oracles can potentially solve goals completely
            return action.estimated_success_prob * current_phi
        
        else:
            # Default estimate
            return action.estimated_success_prob * 0.2 * current_phi
    
    def _estimate_memory_change(self, action: ProofAction, state: ProofSearchState) -> float:
        """Estimate memory usage change from action."""
        if action.name == "collapse_subtree":
            return -10.0  # Frees memory
        elif action.name == "expand_subtree":
            return 5.0    # Uses memory
        else:
            return 1.0    # Default tactic memory usage
    
    def _get_action_visit_count(self, action: ProofAction) -> int:
        """Get visit count for action (for exploration bonus)."""
        if action.name not in self.tactic_stats:
            return 0
        return self.tactic_stats[action.name].get('visits', 0)
    
    def _get_total_visits(self) -> int:
        """Get total visit count across all actions."""
        total = 0
        for stats in self.tactic_stats.values():
            total += stats.get('visits', 0)
        return max(1, total)
    
    def update_action_statistics(self, action: ProofAction, success: bool, 
                               actual_cost: float, phi_change: float):
        """Update action statistics based on outcome."""
        name = action.name
        
        if name not in self.tactic_stats:
            self.tactic_stats[name] = {
                'visits': 0,
                'successes': 0,
                'total_cost': 0.0,
                'total_phi_change': 0.0
            }
        
        stats = self.tactic_stats[name]
        stats['visits'] += 1
        if success:
            stats['successes'] += 1
        stats['total_cost'] += actual_cost
        stats['total_phi_change'] += phi_change
        
        # Update success history
        self.success_history.append((name, success, actual_cost))
        
        # Keep only recent history
        if len(self.success_history) > 1000:
            self.success_history = self.success_history[-1000:]


class ProofSearchIntegration:
    """
    Integration between proof search and the existing ARC planner system.
    
    Adapts proof states to work with the ARC hypothesis-based planning
    and integrates with the invariance gate and CRM operations.
    """
    
    def __init__(self, tactic_dsl: TacticDSL):
        self.tactic_dsl = tactic_dsl
        self.voi_planner = ProofVOIPlanner(tactic_dsl)
        self.kernel = ProofKernel()
        
    def search_proof(self, goal: Formula, assumptions: List[Formula] = None,
                    resources: ProofResources = None) -> Tuple[ProofSearchStatus, Optional[ProofObject]]:
        """
        Main proof search entry point.
        
        Args:
            goal: Formula to prove
            assumptions: List of assumptions
            resources: Resource limits
            
        Returns:
            (status, proof_object) tuple
        """
        if assumptions is None:
            assumptions = []
        if resources is None:
            resources = ProofResources()
        
        # Initialize search state
        initial_sequent = Sequent(tuple(assumptions), goal)
        state = ProofSearchState(
            open_goals=[initial_sequent],
            context=assumptions,
            resources=resources
        )
        
        # Start proof in kernel
        proof = self.kernel.start_proof(goal, assumptions)
        state.current_proof = proof
        
        # Main search loop
        start_time = time.time()
        
        while not state.is_complete and not state.resources.is_exhausted:
            # Update time usage
            elapsed = time.time() - start_time
            state.resources.time_used = elapsed
            
            if state.resources.time_remaining <= 0:
                return ProofSearchStatus.TIMEOUT, None
            
            # Plan next action
            actions = self.voi_planner.plan_next_action(state, top_k=1)
            
            if not actions:
                # No applicable actions
                return ProofSearchStatus.FAILED, None
            
            best_action, voi_score = actions[0]
            
            # Apply action
            success, phi_change = self._apply_action(best_action, state)
            
            # Update statistics
            actual_cost = 1.0  # Could measure actual cost
            self.voi_planner.update_action_statistics(
                best_action, success, actual_cost, phi_change
            )
            
            if not success:
                logger.warning(f"Action {best_action.name} failed")
                # Could try backup actions or backtrack
                continue
        
        # Check final status
        if state.is_complete:
            # Finalize proof
            final_proof = self.kernel.finalize_proof()
            return ProofSearchStatus.PROVED, final_proof
        elif state.resources.is_exhausted:
            return ProofSearchStatus.RESOURCE_EXHAUSTED, None
        else:
            return ProofSearchStatus.FAILED, None
    
    def _apply_action(self, action: ProofAction, state: ProofSearchState) -> Tuple[bool, float]:
        """
        Apply a proof action to the current state.
        
        Returns:
            (success, phi_change) tuple
        """
        old_complexity = state.proof_complexity
        
        if action.tactic_type in [TacticType.INTRO, TacticType.ELIM, TacticType.REWRITE,
                                 TacticType.CASES, TacticType.SIMP]:
            # Apply tactic
            success, subgoals = self.tactic_dsl.apply_tactic(
                action.name, 
                action.target_goal,
                action.parameters
            )
            
            if success:
                # Update open goals
                if action.target_goal in state.open_goals:
                    state.open_goals.remove(action.target_goal)
                    state.closed_goals.append(action.target_goal)
                
                state.open_goals.extend(subgoals)
                state.resources.steps_used += 1
                
                new_complexity = state.proof_complexity
                phi_change = old_complexity - new_complexity
                
                return True, phi_change
        
        elif action.name == "collapse_subtree":
            # CRM collapse operation
            return self._collapse_subtree(state)
        
        elif action.name == "expand_subtree":
            # CRM expand operation  
            return self._expand_subtree(state)
        
        return False, 0.0
    
    def _collapse_subtree(self, state: ProofSearchState) -> Tuple[bool, float]:
        """Collapse a completed subtree to save memory."""
        # TODO: Implement subtree collapse
        old_complexity = state.proof_complexity
        state.resources.memory_used = max(0, state.resources.memory_used - 10)
        new_complexity = state.proof_complexity
        return True, old_complexity - new_complexity
    
    def _expand_subtree(self, state: ProofSearchState) -> Tuple[bool, float]:
        """Expand a collapsed subtree.""" 
        # TODO: Implement subtree expansion
        old_complexity = state.proof_complexity
        state.resources.memory_used += 5
        new_complexity = state.proof_complexity
        return True, old_complexity - new_complexity


class ProofCRMOperations:
    """
    Collapse/Expand operations for proof trees with memory management.
    
    Integrates with the existing ARC CRM system to manage proof tree
    memory usage through strategic collapse and expansion.
    """
    
    def __init__(self):
        self.collapsed_subtrees: Dict[str, Any] = {}
        self.memory_pressure_threshold = 0.8
        
    def should_collapse(self, state: ProofSearchState) -> bool:
        """Check if we should collapse subtrees due to memory pressure."""
        memory_usage = state.resources.memory_used / state.resources.memory_budget
        return memory_usage > self.memory_pressure_threshold
    
    def collapse_subtree(self, subtree_id: str, subtree_data: Any) -> Dict[str, Any]:
        """
        Collapse a proof subtree to a summary.
        
        Args:
            subtree_id: Unique identifier for the subtree
            subtree_data: Full subtree data
            
        Returns:
            Collapsed representation
        """
        # Create collapsed reference
        collapsed = {
            "type": "collapsed_proof_subtree",
            "id": subtree_id,
            "witness_hash": self._compute_witness_hash(subtree_data),
            "summary": self._create_summary(subtree_data),
            "memory_saved": self._estimate_memory_usage(subtree_data)
        }
        
        # Store full data for potential expansion
        self.collapsed_subtrees[subtree_id] = subtree_data
        
        logger.debug(f"Collapsed subtree {subtree_id}, saved {collapsed['memory_saved']} MB")
        return collapsed
    
    def expand_subtree(self, collapsed_ref: Dict[str, Any]) -> Optional[Any]:
        """
        Expand a collapsed subtree back to full representation.
        
        Args:
            collapsed_ref: Collapsed reference
            
        Returns:
            Full subtree data if available
        """
        subtree_id = collapsed_ref.get("id")
        if subtree_id not in self.collapsed_subtrees:
            logger.warning(f"Cannot expand subtree {subtree_id}: not found")
            return None
        
        # Verify integrity
        stored_data = self.collapsed_subtrees[subtree_id]
        expected_hash = collapsed_ref.get("witness_hash")
        actual_hash = self._compute_witness_hash(stored_data)
        
        if expected_hash != actual_hash:
            logger.error(f"Subtree {subtree_id} integrity check failed")
            return None
        
        logger.debug(f"Expanded subtree {subtree_id}")
        return stored_data
    
    def _compute_witness_hash(self, data: Any) -> str:
        """Compute witness hash for subtree integrity."""
        import hashlib
        import json
        
        try:
            content = json.dumps(data, sort_keys=True)
            return hashlib.sha256(content.encode()).hexdigest()[:16]
        except:
            return "hash_error"
    
    def _create_summary(self, subtree_data: Any) -> Dict[str, Any]:
        """Create a summary of the subtree."""
        return {
            "type": "proof_subtree",
            "goals_proved": 1,  # Simplified
            "steps_used": 1,
            "tactics_applied": ["summary"]
        }
    
    def _estimate_memory_usage(self, data: Any) -> int:
        """Estimate memory usage of subtree data."""
        import sys
        try:
            return sys.getsizeof(data) // (1024 * 1024)  # Convert to MB
        except:
            return 1  # Default estimate