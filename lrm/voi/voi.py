"""
V9 CRM VOI Scheduler - Extends depth-2 VOI for memory actions
SEED=1337 for all randomness
"""

import random
import math
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from lrm.ir.types import *
from lrm.planner.state import PlannerState
from lrm.planner.costs import CRMCostModel, CostParameters

# Set random seed for deterministic behavior
random.seed(1337)

@dataclass
class VOIResult:
    """Result of VOI computation for an action"""
    action: Any
    voi_score: float
    expected_return: float
    expected_cost: float
    information_gain: float
    risk_penalty: float

@dataclass  
class CRMHeuristics:
    """Heuristics for CRM action evaluation"""
    
    # Index creation heuristics
    expected_queries_per_horizon: float = 10.0  # Ĥq estimate
    query_speedup_factor: float = 5.0           # t_query_no_index / t_query_indexed
    
    # Expansion policy thresholds
    voi_threshold: float = 0.3                  # τ for VOI-based expansion
    pressure_threshold: float = 0.8             # Memory pressure threshold
    
    # Collapse policy thresholds
    task_relevance_threshold: float = 0.3       # θ_r for posterior task-relevance
    
    # Calibration bounds
    default_credible_interval: List[float] = None
    
    def __post_init__(self):
        if self.default_credible_interval is None:
            self.default_credible_interval = [0.75, 0.95]  # Conservative default

class CRMVOIScheduler:
    """VOI scheduler extended for CRM actions"""
    
    def __init__(self, cost_model: CRMCostModel, heuristics: Optional[CRMHeuristics] = None):
        """Initialize VOI scheduler with cost model and heuristics"""
        self.cost_model = cost_model
        self.heuristics = heuristics or CRMHeuristics()
        
        # Calibration map for credible intervals
        self.calibration_map = {
            "extractive_pointers": [0.8, 0.95],
            "abstractive_intervals": [0.75, 0.9],
            "default": self.heuristics.default_credible_interval
        }
    
    def enumerate_crm_candidates(self, state: PlannerState, 
                                base_actions: List[Any]) -> List[Any]:
        """Enumerate CRM actions as candidates based on state"""
        candidates = []
        
        # Add base actions (non-CRM)
        candidates.extend(base_actions)
        
        # Check if we should include CRM actions
        if self._should_consider_crm(state):
            candidates.extend(self._generate_crm_candidates(state))
        
        return candidates
    
    def compute_voi_scores(self, candidates: List[Any], 
                          state: PlannerState) -> List[VOIResult]:
        """Compute VOI scores for all candidate actions"""
        results = []
        
        for action in candidates:
            if is_crm_action(action):
                voi_result = self._compute_crm_voi(action, state)
            else:
                voi_result = self._compute_base_voi(action, state)
            
            results.append(voi_result)
        
        return sorted(results, key=lambda r: r.voi_score, reverse=True)
    
    def select_depth2_chain(self, state: PlannerState) -> List[Any]:
        """Select depth-2 action chain with CRM considerations"""
        # Get immediate candidates
        immediate_candidates = self.enumerate_crm_candidates(state, [])
        immediate_voi = self.compute_voi_scores(immediate_candidates, state)
        
        best_chains = []
        
        # Consider single actions
        for result in immediate_voi[:5]:  # Top 5 immediate actions
            chain = [result.action]
            chain_score = result.voi_score
            best_chains.append((chain, chain_score))
        
        # Consider depth-2 chains (especially CRM chains)
        for result in immediate_voi[:3]:  # Top 3 for depth-2 expansion
            first_action = result.action
            
            # Simulate state after first action
            projected_state = self._project_state(state, first_action)
            
            # Get follow-up candidates
            followup_candidates = self.enumerate_crm_candidates(projected_state, [])
            followup_voi = self.compute_voi_scores(followup_candidates, projected_state)
            
            # Consider collapse→ask-oracle→expand chains
            if isinstance(first_action, CollapseAction):
                for followup in followup_voi[:3]:
                    if self._is_compatible_followup(first_action, followup.action):
                        chain = [first_action, followup.action]
                        chain_score = result.voi_score + 0.8 * followup.voi_score  # Discount factor
                        best_chains.append((chain, chain_score))
        
        # Return best chain
        if best_chains:
            best_chain, _ = max(best_chains, key=lambda x: x[1])
            return best_chain
        else:
            return []
    
    def _should_consider_crm(self, state: PlannerState) -> bool:
        """Determine if CRM actions should be considered"""
        # Consider CRM if memory pressure or high VOI potential
        pressure = state.get_token_pressure()
        
        return (pressure > self.heuristics.pressure_threshold or 
                len(state.working_memory) > 5 or  # Many items in working memory
                state.timestep > 10)  # Later in planning process
    
    def _generate_crm_candidates(self, state: PlannerState) -> List[Any]:
        """Generate candidate CRM actions based on current state"""
        candidates = []
        
        # Collapse candidates - items in working memory
        for path_str, node in state.working_memory.items():
            if not isinstance(node, Ref) and state.can_gc(path_str):
                # Try different summary policies
                for policy in ["extractive_pointers", "abstractive_intervals"]:
                    path_obj = self._parse_path(path_str)
                    candidates.append(CollapseAction(
                        target=path_obj,
                        summary_policy=policy
                    ))
        
        # Expand candidates - existing refs in working memory
        for path_str, node in state.working_memory.items():
            if isinstance(node, Ref):
                for policy in ["voi_threshold", "pressure_and_voi"]:
                    candidates.append(ExpandAction(
                        ref=node.id,
                        policy=policy
                    ))
        
        # Index creation candidates
        if state.store and state.store.stats()["count"] > 10:  # Enough data to index
            for index_type in ["event-log", "belief", "trace"]:
                for key in ["ts", "entity", "var"]:
                    candidates.append(CreateIndexAction(
                        name=f"{index_type}-{key}-idx",
                        type=index_type,
                        key=key
                    ))
        
        # Query candidates - if indexes exist
        if state.index:
            # Simplified query generation
            candidates.append(QueryAction(
                index="event-log-ts-idx",
                predicate=List_([Atom("true", "symbol")]),
                limit=10
            ))
        
        # GC candidates if under pressure
        if state.get_token_pressure() > 0.7:
            for path_str in list(state.working_memory.keys())[:3]:
                if state.can_gc(path_str):
                    path_obj = self._parse_path(path_str)
                    candidates.append(GCMarkAction(
                        target=path_obj,
                        reason="memory_pressure"
                    ))
            
            candidates.append(GCSweepAction(policy="on_pressure"))
        
        return candidates
    
    def _compute_crm_voi(self, action: CRMAction, state: PlannerState) -> VOIResult:
        """Compute VOI for CRM actions"""
        # Estimate deltas for utility computation
        deltas = self._estimate_crm_deltas(action, state)
        
        # Compute utility using cost model
        utility = self.cost_model.compute_extended_utility(
            action, 
            deltas["delta_r"],
            deltas["delta_t"], 
            deltas["delta_e"],
            deltas["delta_dollar"],
            deltas["delta_m"],
            deltas["delta_h"],
            deltas["var_r"]
        )
        
        return VOIResult(
            action=action,
            voi_score=utility,
            expected_return=deltas["delta_r"],
            expected_cost=(deltas["delta_t"] + deltas["delta_e"] + 
                          deltas["delta_dollar"] + deltas["delta_m"]),
            information_gain=deltas["delta_h"],
            risk_penalty=deltas["var_r"]
        )
    
    def _compute_base_voi(self, action: Any, state: PlannerState) -> VOIResult:
        """Compute VOI for non-CRM actions (simplified)"""
        # Placeholder for base action VOI computation
        return VOIResult(
            action=action,
            voi_score=5.0,  # Default moderate score
            expected_return=10.0,
            expected_cost=2.0,
            information_gain=3.0,
            risk_penalty=1.0
        )
    
    def _estimate_crm_deltas(self, action: CRMAction, state: PlannerState) -> Dict[str, float]:
        """Estimate delta values for CRM action utility computation"""
        deltas = {
            "delta_r": 0.0,
            "delta_t": 1.0,
            "delta_e": 0.5,  
            "delta_dollar": 0.1,
            "delta_m": 0.0,
            "delta_h": 0.0,
            "var_r": 1.0
        }
        
        if isinstance(action, CollapseAction):
            deltas["delta_r"] = 2.0  # Memory savings benefit
            deltas["delta_m"] = -1.0  # Negative (saves memory)
            deltas["delta_h"] = -0.5  # Loses information
            
        elif isinstance(action, ExpandAction):
            deltas["delta_r"] = 5.0  # Access to detailed information
            deltas["delta_m"] = 2.0  # Positive (uses memory)
            deltas["delta_h"] = 3.0  # Gains information
            
        elif isinstance(action, CreateIndexAction):
            # Use two-term heuristic
            expected_queries = self.heuristics.expected_queries_per_horizon
            speedup = self.heuristics.query_speedup_factor
            amortized_benefit = (speedup - 1.0) * expected_queries
            
            deltas["delta_r"] = amortized_benefit
            deltas["delta_m"] = 3.0  # High upfront cost
            deltas["delta_e"] = 2.0  # Energy for indexing
            deltas["delta_h"] = 1.0  # Creates searchable structure
            
        elif isinstance(action, QueryAction):
            deltas["delta_r"] = 8.0  # High value from targeted retrieval
            deltas["delta_m"] = 0.5 * action.limit  # Proportional to results
            deltas["delta_h"] = 4.0  # Information gain from results
            
        elif isinstance(action, GCMarkAction):
            deltas["delta_r"] = 0.5  # Small cleanup benefit
            deltas["delta_m"] = -0.1  # Minimal memory impact
            
        elif isinstance(action, GCSweepAction):
            pressure = state.get_token_pressure()
            deltas["delta_r"] = 3.0 * pressure  # Benefit scales with pressure
            deltas["delta_m"] = -2.0 * pressure  # Memory savings
            deltas["delta_h"] = -1.0  # May lose some information
        
        return deltas
    
    def _project_state(self, state: PlannerState, action: Any) -> PlannerState:
        """Project state after applying action (simplified simulation)"""
        # Create copy of state
        projected = PlannerState(
            working_memory=state.working_memory.copy(),
            store=state.store,
            index=state.index,
            decision_critical_paths=state.decision_critical_paths.copy(),
            current_tokens=state.current_tokens,
            max_tokens=state.max_tokens,
            timestep=state.timestep + 1
        )
        
        # Apply simplified projections based on action type
        if isinstance(action, CollapseAction):
            # Would reduce working memory
            projected.current_tokens = max(0, projected.current_tokens - 500)
            
        elif isinstance(action, ExpandAction):
            # Would increase working memory
            projected.current_tokens = min(projected.max_tokens, 
                                         projected.current_tokens + 800)
        
        return projected
    
    def _is_compatible_followup(self, first_action: Any, second_action: Any) -> bool:
        """Check if second action is compatible followup to first"""
        # collapse→expand chains are interesting
        if isinstance(first_action, CollapseAction) and isinstance(second_action, ExpandAction):
            return True
            
        # index→query chains are valuable
        if isinstance(first_action, CreateIndexAction) and isinstance(second_action, QueryAction):
            return second_action.index.startswith(first_action.name.split('-')[0])
            
        return False
    
    def _parse_path(self, path_str: str) -> Path:
        """Parse path string to Path object"""
        if '/' in path_str:
            components = path_str.split('/')
        else:
            components = [path_str]
        
        return Path(components)
    
    def get_credible_interval(self, policy: str) -> List[float]:
        """Get credible interval for summary policy"""
        return self.calibration_map.get(policy, self.calibration_map["default"])

def create_crm_voi_scheduler(cost_params: Optional[CostParameters] = None,
                            heuristics: Optional[CRMHeuristics] = None) -> CRMVOIScheduler:
    """Factory function to create CRM VOI scheduler"""
    from lrm.planner.costs import CRMCostModel
    
    cost_model = CRMCostModel(cost_params)
    return CRMVOIScheduler(cost_model, heuristics)