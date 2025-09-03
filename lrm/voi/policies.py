"""
V9 CRM VOI Policies - Policy implementations for CRM actions
SEED=1337 for all randomness

Enhanced with P0 Blackwell guarded sufficiency for action scoring.
"""

import random
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from lrm.ir.types import *
from lrm.planner.state import PlannerState
from lrm.safety.blackwell_guard import BlackwellGuardedSufficiency, GuardDecision, create_blackwell_guard

# Set random seed for deterministic behavior
random.seed(1337)

@dataclass
class ExpandPolicy:
    """Policy configuration for expand actions"""
    trigger: str  # "voi_threshold" or "pressure_and_voi"  
    voi_threshold: float = 0.3  # τ ∈ [0.1, 0.5]
    pressure_threshold: float = 0.8
    
    def should_expand(self, ref: Ref, voi_score: float, 
                     memory_pressure: float) -> bool:
        """Determine if reference should be expanded"""
        if self.trigger == "voi_threshold":
            return voi_score > self.voi_threshold
        elif self.trigger == "pressure_and_voi":
            return (memory_pressure < self.pressure_threshold and 
                   voi_score > self.voi_threshold)
        else:
            return False

@dataclass  
class CollapsePolicy:
    """Policy configuration for collapse actions"""
    relevance_threshold: float = 0.3  # θ_r ∈ [0.2, 0.4]
    pressure_trigger: float = 0.85
    staleness_threshold: int = 50  # timesteps
    
    def should_collapse(self, path: str, task_relevance: float,
                       memory_pressure: float, last_access: int,
                       current_timestep: int) -> bool:
        """Determine if working memory item should be collapsed"""
        # High pressure forces collapse
        if memory_pressure > self.pressure_trigger:
            return True
            
        # Low relevance triggers collapse
        if task_relevance < self.relevance_threshold:
            return True
            
        # Staleness triggers collapse
        if (current_timestep - last_access) > self.staleness_threshold:
            return True
            
        return False

@dataclass
class IndexingPolicy:
    """Policy configuration for index creation"""
    min_entries_threshold: int = 20
    query_frequency_threshold: float = 2.0  # expected queries per horizon
    cost_benefit_threshold: float = 1.5  # minimum ROI
    
    def should_create_index(self, entry_count: int, 
                           expected_queries: float,
                           creation_cost: float,
                           query_speedup: float) -> bool:
        """Determine if index should be created"""
        if entry_count < self.min_entries_threshold:
            return False
            
        if expected_queries < self.query_frequency_threshold:
            return False
            
        # ROI calculation
        roi = (query_speedup * expected_queries) / creation_cost
        return roi > self.cost_benefit_threshold

@dataclass
class GCPolicy:
    """Policy configuration for garbage collection"""
    cadence: str  # "periodic" or "on_pressure"
    pressure_threshold: float = 0.9
    periodic_interval: int = 100  # timesteps
    max_gc_per_cycle: int = 5
    
    def should_trigger_gc(self, memory_pressure: float, 
                         timestep: int, last_gc: int) -> bool:
        """Determine if GC should be triggered"""
        if self.cadence == "on_pressure":
            return memory_pressure > self.pressure_threshold
        elif self.cadence == "periodic":
            return (timestep - last_gc) >= self.periodic_interval
        else:
            return False

class CRMPolicyManager:
    """
    Manages all CRM action policies
    
    Enhanced with CRM candidate enumeration (depth-2 kept as per TODO.md A3).
    Integrates CRM actions into VOI-MCTS search when conditions are met.
    
    P0 SAFETY ENHANCEMENT: Integrates Blackwell guarded sufficiency to eliminate
    dominance violations by ensuring action choice invariance to ref expansion.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize policy manager with configuration and Blackwell guard"""
        config = config or {}
        
        self.expand_policy = ExpandPolicy(
            trigger=config.get("expand_trigger", "voi_threshold"),
            voi_threshold=config.get("voi_threshold", 0.3),
            pressure_threshold=config.get("pressure_threshold", 0.8)
        )
        
        self.collapse_policy = CollapsePolicy(
            relevance_threshold=config.get("collapse_threshold", 0.3),
            pressure_trigger=config.get("collapse_pressure_trigger", 0.85),
            staleness_threshold=config.get("staleness_threshold", 50)
        )
        
        self.indexing_policy = IndexingPolicy(
            min_entries_threshold=config.get("min_entries_threshold", 20),
            query_frequency_threshold=config.get("query_frequency_threshold", 2.0),
            cost_benefit_threshold=config.get("cost_benefit_threshold", 1.5)
        )
        
        self.gc_policy = GCPolicy(
            cadence=config.get("gc_cadence", "on_pressure"),
            pressure_threshold=config.get("gc_pressure_threshold", 0.9),
            periodic_interval=config.get("gc_periodic_interval", 100),
            max_gc_per_cycle=config.get("max_gc_per_cycle", 5)
        )
        
        # Track state for policy decisions
        self.last_gc_timestep = 0
        self.access_history: Dict[str, int] = {}
        self.task_relevance_cache: Dict[str, float] = {}
        
        # P0 Safety: Initialize Blackwell guarded sufficiency checker
        blackwell_config = config.get('blackwell_guard', {})
        self.blackwell_guard = create_blackwell_guard(blackwell_config)
        
        # Track guard interventions for metrics
        self.guard_interventions = {
            'forced_expands': 0,
            'backoffs': 0,
            'violations_prevented': 0,
            'actions_guarded': 0
        }
    
    def update_access(self, path: str, timestep: int):
        """Update access history for working memory item"""
        self.access_history[path] = timestep
    
    def set_task_relevance(self, path: str, relevance: float):
        """Set task relevance score for working memory item"""
        self.task_relevance_cache[path] = relevance
    
    def evaluate_expand_action(self, action: ExpandAction, voi_score: float,
                              state: PlannerState) -> bool:
        """Evaluate whether expand action should be taken"""
        memory_pressure = state.get_token_pressure()
        return self.expand_policy.should_expand(
            None,  # ref object not needed for policy
            voi_score,
            memory_pressure
        )
    
    def evaluate_collapse_action(self, action: CollapseAction, 
                                state: PlannerState) -> bool:
        """Evaluate whether collapse action should be taken"""
        path_str = str(action.target)
        
        # Get or estimate task relevance
        task_relevance = self.task_relevance_cache.get(path_str, 0.5)  # Default moderate
        
        # Get last access time
        last_access = self.access_history.get(path_str, 0)
        
        memory_pressure = state.get_token_pressure()
        
        return self.collapse_policy.should_collapse(
            path_str,
            task_relevance,
            memory_pressure,
            last_access,
            state.timestep
        )
    
    def evaluate_index_action(self, action: CreateIndexAction,
                             state: PlannerState,
                             expected_queries: float = None,
                             query_speedup: float = 5.0) -> bool:
        """Evaluate whether index creation action should be taken"""
        if not state.store:
            return False
            
        entry_count = state.store.stats()["count"]
        
        # Use heuristic if expected_queries not provided
        if expected_queries is None:
            expected_queries = max(2.0, entry_count / 10.0)  # Heuristic
        
        # Estimate creation cost (simplified)
        creation_cost = 1.0 + 0.01 * entry_count
        
        return self.indexing_policy.should_create_index(
            entry_count,
            expected_queries,
            creation_cost,
            query_speedup
        )
    
    def evaluate_gc_action(self, action: GCMarkAction, 
                          state: PlannerState) -> bool:
        """Evaluate whether GC mark action should be taken"""
        memory_pressure = state.get_token_pressure()
        
        should_gc = self.gc_policy.should_trigger_gc(
            memory_pressure,
            state.timestep,
            self.last_gc_timestep
        )
        
        if should_gc:
            self.last_gc_timestep = state.timestep
            
        return should_gc
    
    def get_collapse_candidates(self, state: PlannerState) -> List[str]:
        """Get list of working memory paths that are candidates for collapse"""
        candidates = []
        memory_pressure = state.get_token_pressure()
        
        for path_str, node in state.working_memory.items():
            if isinstance(node, Ref) or not state.can_gc(path_str):
                continue
                
            # Evaluate collapse policy
            task_relevance = self.task_relevance_cache.get(path_str, 0.5)
            last_access = self.access_history.get(path_str, 0)
            
            if self.collapse_policy.should_collapse(
                path_str, task_relevance, memory_pressure, 
                last_access, state.timestep):
                candidates.append(path_str)
        
        return candidates
    
    def get_expand_candidates(self, state: PlannerState,
                            voi_scores: Dict[str, float]) -> List[str]:
        """Get list of references that are candidates for expansion"""
        candidates = []
        memory_pressure = state.get_token_pressure()
        
        for path_str, node in state.working_memory.items():
            if not isinstance(node, Ref):
                continue
                
            voi_score = voi_scores.get(node.id, 0.0)
            
            if self.expand_policy.should_expand(node, voi_score, memory_pressure):
                candidates.append(node.id)
        
        return candidates
    
    def estimate_task_relevance(self, path: str, state: PlannerState) -> float:
        """Estimate task relevance for working memory item (simplified heuristic)"""
        # Simple heuristic based on access recency and path depth
        last_access = self.access_history.get(path, 0)
        recency_score = 1.0 - min(1.0, (state.timestep - last_access) / 100.0)
        
        # Path depth heuristic (deeper paths often less relevant)
        depth_penalty = 0.1 * path.count('/')
        depth_score = max(0.1, 1.0 - depth_penalty)
        
        relevance = 0.7 * recency_score + 0.3 * depth_score
        
        # Cache the computed relevance
        self.task_relevance_cache[path] = relevance
        
        return relevance
    
    def enumerate_crm_candidates(self, state: PlannerState, 
                                voi_scores: Dict[str, float],
                                token_pressure_threshold: float = 0.9,
                                voi_threshold: float = 0.3,
                                max_depth: int = 2) -> List[Dict[str, Any]]:
        """
        Enumerate CRM candidate actions for VOI-MCTS integration.
        
        As per TODO.md A3: CRM actions appear in MCTS action generator when:
        - token pressure ≥ 0.9·8k, OR
        - predicted VOI for a (ref ...) ≥ τ (from config)
        
        Depth-2 kept as specified.
        
        Args:
            state: Current planner state
            voi_scores: VOI scores for references
            token_pressure_threshold: Pressure threshold (0.9 from spec)
            voi_threshold: VOI threshold (τ from config)
            max_depth: Maximum depth for candidate enumeration (2 from spec)
            
        Returns:
            List of CRM action candidates with metadata
        """
        candidates = []
        current_pressure = state.get_token_pressure()
        
        # Check enabling conditions
        pressure_condition = current_pressure >= token_pressure_threshold
        voi_condition = any(score >= voi_threshold for score in voi_scores.values())
        
        if not (pressure_condition or voi_condition):
            return candidates  # CRM not enabled
        
        # Generate collapse candidates (depth-2 enumeration)
        collapse_paths = self._enumerate_collapse_candidates_depth2(state, max_depth)
        for path, metadata in collapse_paths:
            candidates.append({
                'action_type': 'collapse',
                'action_class': 'CollapseAction',
                'target_path': path,
                'summary_policy': 'extractive_pointers',
                'depth': metadata.get('depth', 0),
                'estimated_delta_m': metadata.get('estimated_delta_m', -0.1),
                'trigger_condition': 'pressure' if pressure_condition else 'voi',
                'priority_score': metadata.get('priority_score', 0.5)
            })
        
        # Generate expand candidates (depth-2 enumeration) 
        expand_refs = self._enumerate_expand_candidates_depth2(state, voi_scores, max_depth)
        for ref_id, metadata in expand_refs:
            candidates.append({
                'action_type': 'expand',
                'action_class': 'ExpandAction',
                'ref_id': ref_id,
                'depth': metadata.get('depth', 0),
                'estimated_delta_m': metadata.get('estimated_delta_m', 0.2),
                'voi_score': metadata.get('voi_score', 0.0),
                'trigger_condition': 'voi' if metadata.get('voi_score', 0) >= voi_threshold else 'pressure',
                'priority_score': metadata.get('priority_score', 0.5)
            })
        
        # Generate query candidates
        if state.index:
            query_candidates = self._enumerate_query_candidates(state, max_depth)
            candidates.extend(query_candidates)
        
        # Generate index creation candidates
        if state.store and self._should_create_index(state):
            index_candidates = self._enumerate_index_candidates(state)
            candidates.extend(index_candidates)
        
        # Generate GC candidates when pressure is high
        if pressure_condition:
            gc_candidates = self._enumerate_gc_candidates(state)
            candidates.extend(gc_candidates)
        
        # Sort by priority score (descending)
        candidates.sort(key=lambda x: x.get('priority_score', 0.0), reverse=True)
        
        return candidates
    
    def _enumerate_collapse_candidates_depth2(self, state: PlannerState, 
                                            max_depth: int) -> List[Tuple[str, Dict[str, Any]]]:
        """Enumerate collapse candidates with depth-2 analysis"""
        candidates = []
        memory_pressure = state.get_token_pressure()
        
        for path_str, node in state.working_memory.items():
            if isinstance(node, Ref) or not state.can_gc(path_str):
                continue
                
            # Analyze path at depth-2
            path_depth = path_str.count('/')
            if path_depth > max_depth:
                continue
            
            # Evaluate collapse policy
            task_relevance = self.task_relevance_cache.get(path_str, 0.5)
            last_access = self.access_history.get(path_str, 0)
            
            if self.collapse_policy.should_collapse(
                path_str, task_relevance, memory_pressure, 
                last_access, state.timestep):
                
                # Estimate ΔM (negative because collapse reduces memory)
                node_size = len(str(node))  # Simplified size estimation
                estimated_delta_m = -min(0.1, node_size / 1000.0)
                
                # Priority based on relevance and pressure
                priority_score = (1.0 - task_relevance) * memory_pressure
                
                metadata = {
                    'depth': path_depth,
                    'estimated_delta_m': estimated_delta_m,
                    'priority_score': priority_score,
                    'task_relevance': task_relevance,
                    'memory_pressure': memory_pressure
                }
                
                candidates.append((path_str, metadata))
        
        return candidates
    
    def _enumerate_expand_candidates_depth2(self, state: PlannerState,
                                           voi_scores: Dict[str, float],
                                           max_depth: int) -> List[Tuple[str, Dict[str, Any]]]:
        """Enumerate expand candidates with depth-2 VOI analysis"""
        candidates = []
        memory_pressure = state.get_token_pressure()
        
        for path_str, node in state.working_memory.items():
            if not isinstance(node, Ref):
                continue
                
            path_depth = path_str.count('/')
            if path_depth > max_depth:
                continue
                
            voi_score = voi_scores.get(node.id, 0.0)
            
            if self.expand_policy.should_expand(node, voi_score, memory_pressure):
                # Estimate ΔM (positive because expand increases memory)
                estimated_size = getattr(node, 'estimated_size', 100)  # Default size
                estimated_delta_m = min(0.3, estimated_size / 1000.0)
                
                # Priority based on VOI and credibility
                base_priority = voi_score
                if hasattr(node, 'cred') and node.cred:
                    avg_cred = sum(node.cred) / len(node.cred)
                    base_priority *= avg_cred
                
                metadata = {
                    'depth': path_depth,
                    'estimated_delta_m': estimated_delta_m,
                    'voi_score': voi_score,
                    'priority_score': base_priority,
                    'memory_pressure': memory_pressure
                }
                
                candidates.append((node.id, metadata))
        
        return candidates
    
    def _enumerate_query_candidates(self, state: PlannerState, max_depth: int) -> List[Dict[str, Any]]:
        """Enumerate query candidates for available indices"""
        candidates = []
        
        # Simplified query enumeration
        if state.store and state.store.stats()["count"] > 10:  # Worth querying
            candidates.append({
                'action_type': 'query',
                'action_class': 'QueryAction',
                'index_name': 'default',
                'predicate_type': 'time_range',
                'depth': 1,
                'estimated_delta_m': 0.05,
                'priority_score': 0.6,
                'trigger_condition': 'utility'
            })
        
        return candidates
    
    def _enumerate_index_candidates(self, state: PlannerState) -> List[Dict[str, Any]]:
        """Enumerate index creation candidates"""
        candidates = []
        
        entry_count = state.store.stats()["count"] if state.store else 0
        if entry_count >= self.indexing_policy.min_entries_threshold:
            candidates.append({
                'action_type': 'create_index',
                'action_class': 'CreateIndexAction',
                'index_name': 'time_key_index',
                'index_type': 'time_key',
                'key': 'timestamp',
                'depth': 0,
                'estimated_delta_m': 0.02,
                'priority_score': 0.4,
                'trigger_condition': 'efficiency'
            })
        
        return candidates
    
    def _enumerate_gc_candidates(self, state: PlannerState) -> List[Dict[str, Any]]:
        """Enumerate garbage collection candidates"""
        candidates = []
        
        if self.gc_policy.should_trigger_gc(
            state.get_token_pressure(), 
            state.timestep, 
            self.last_gc_timestep
        ):
            candidates.extend([
                {
                    'action_type': 'gc_mark',
                    'action_class': 'GCMarkAction',
                    'target_path': 'root',
                    'depth': 0,
                    'estimated_delta_m': 0.0,
                    'priority_score': 0.3,
                    'trigger_condition': 'pressure'
                },
                {
                    'action_type': 'gc_sweep',
                    'action_class': 'GCSweepAction', 
                    'policy': self.gc_policy.cadence,
                    'depth': 0,
                    'estimated_delta_m': -0.2,
                    'priority_score': 0.8,
                    'trigger_condition': 'pressure'
                }
            ])
        
        return candidates
    
    def _should_create_index(self, state: PlannerState) -> bool:
        """Check if index creation is beneficial"""
        if not state.store:
            return False
            
        entry_count = state.store.stats()["count"]
        expected_queries = 2.0  # Heuristic
        creation_cost = 1.0 + 0.01 * entry_count
        query_speedup = 5.0  # Assumed speedup
        
        return self.indexing_policy.should_create_index(
            entry_count, expected_queries, creation_cost, query_speedup
        )
    
    def score_crm_action_with_blackwell_guard(self,
                                            action_type: str,
                                            action_context: Dict[str, Any],
                                            base_score: float,
                                            state: PlannerState,
                                            voi_scores: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        Score CRM action with Blackwell guarded sufficiency rule applied.
        
        Implements the pseudocode from TODO.md:
        ```
        for each candidate action a:
          Bc = current (maybe-collapsed) belief
          if a depends on ref r in Bc:
            if decision_instability(r, a) > δ or voi_expand(r) > ε:
               Bx = expand(r)         # pay c_m
            else:
               Bx = Bc
          assert blackwell(Bx → Bc)   # verify garbling map exists
          score[a] = ΔRisk(Bx, a) / cost(a)
        ```
        
        Args:
            action_type: Type of CRM action
            action_context: Action-specific context  
            base_score: Initial action score before guard application
            state: Current planner state
            voi_scores: VOI scores for all refs
            
        Returns:
            Tuple of (adjusted_score, guard_metadata)
        """
        self.guard_interventions['actions_guarded'] += 1
        
        try:
            # Extract current belief and working memory
            current_belief = self._extract_state_for_guard(state)
            working_memory = self._extract_working_memory_for_guard(state)
            
            # Create VOI calculator
            def voi_calculator(ref_id: str) -> float:
                return voi_scores.get(ref_id, 0.0)
            
            # Apply Blackwell guarded sufficiency rule
            guard_decision, guard_metadata = self.blackwell_guard.guard_crm_action(
                action_type=action_type,
                action_context=action_context,
                current_belief=current_belief,
                working_memory=working_memory,
                voi_calculator=voi_calculator
            )
            
            # Adjust score based on guard decision
            if guard_decision == GuardDecision.ABORT_VIOLATION:
                # Blackwell violation - zero score to prevent action
                self.guard_interventions['violations_prevented'] += 1
                return 0.0, {
                    'guard_decision': guard_decision.value,
                    'guard_metadata': guard_metadata,
                    'reason': 'blackwell_violation_prevented'
                }
            
            elif guard_decision == GuardDecision.FORCE_EXPAND:
                # Must expand first - increase cost but maintain benefit
                self.guard_interventions['forced_expands'] += 1
                expand_cost_penalty = 0.1 * len(guard_metadata.get('forced_expansions', []))
                adjusted_score = max(0.0, base_score - expand_cost_penalty)
                
                return adjusted_score, {
                    'guard_decision': guard_decision.value,
                    'guard_metadata': guard_metadata,
                    'expand_cost_penalty': expand_cost_penalty,
                    'reason': 'forced_expand_required'
                }
            
            elif guard_decision == GuardDecision.BACKOFF_TO_PRIOR:
                # Use pre-collapse belief - slight penalty for suboptimality
                self.guard_interventions['backoffs'] += 1
                backoff_penalty = 0.05
                adjusted_score = max(0.0, base_score - backoff_penalty)
                
                return adjusted_score, {
                    'guard_decision': guard_decision.value,
                    'guard_metadata': guard_metadata,
                    'backoff_penalty': backoff_penalty,
                    'reason': 'backoff_to_prior_belief'
                }
            
            else:  # GuardDecision.ALLOW_AS_IS
                # No guard intervention needed
                return base_score, {
                    'guard_decision': guard_decision.value,
                    'guard_metadata': guard_metadata,
                    'reason': 'no_intervention_needed'
                }
                
        except Exception as e:
            logger.error(f"Error in Blackwell guard scoring: {e}")
            # On error, apply conservative penalty to discourage risky actions
            return base_score * 0.5, {
                'guard_decision': 'error',
                'error': str(e),
                'reason': 'guard_error_conservative_penalty'
            }
    
    def _extract_state_for_guard(self, state: PlannerState) -> Dict[str, Any]:
        """Extract belief state for Blackwell guard."""
        return {
            'timestep': state.timestep,
            'token_pressure': state.get_token_pressure() if hasattr(state, 'get_token_pressure') else 0.0,
            'working_memory_size': len(state.working_memory),
            'decision_critical_paths': list(getattr(state, 'decision_critical_paths', [])),
            'memory_items': dict(state.working_memory) if hasattr(state.working_memory, 'items') else {}
        }
    
    def _extract_working_memory_for_guard(self, state: PlannerState) -> List[Any]:
        """Extract working memory for Blackwell guard."""
        if hasattr(state.working_memory, 'values'):
            return list(state.working_memory.values())
        elif hasattr(state.working_memory, '__iter__'):
            return list(state.working_memory)
        else:
            return []
    
    def get_guard_statistics(self) -> Dict[str, Any]:
        """Get Blackwell guard intervention statistics."""
        return {
            'guard_interventions': self.guard_interventions,
            'blackwell_guard_stats': self.blackwell_guard.get_guard_statistics(),
            'intervention_rates': {
                'forced_expand_rate': self.guard_interventions['forced_expands'] / max(self.guard_interventions['actions_guarded'], 1),
                'backoff_rate': self.guard_interventions['backoffs'] / max(self.guard_interventions['actions_guarded'], 1),
                'violation_prevention_rate': self.guard_interventions['violations_prevented'] / max(self.guard_interventions['actions_guarded'], 1)
            }
        }

def create_policy_manager(config: Optional[Dict[str, Any]] = None) -> CRMPolicyManager:
    """Factory function to create policy manager"""
    return CRMPolicyManager(config)

# Default policy configurations
DEFAULT_VOI_POLICIES = {
    "expand_trigger": "voi_threshold",
    "voi_threshold": 0.3,
    "pressure_threshold": 0.8,
    "collapse_threshold": 0.3,
    "collapse_pressure_trigger": 0.85,
    "staleness_threshold": 50,
    "gc_cadence": "on_pressure",
    "gc_pressure_threshold": 0.9,
    "gc_periodic_interval": 100,
    "max_gc_per_cycle": 5,
    "min_entries_threshold": 20,
    "query_frequency_threshold": 2.0,
    "cost_benefit_threshold": 1.5
}

CONSERVATIVE_VOI_POLICIES = {
    "expand_trigger": "pressure_and_voi",
    "voi_threshold": 0.4,
    "pressure_threshold": 0.6,
    "collapse_threshold": 0.2,
    "collapse_pressure_trigger": 0.8,
    "staleness_threshold": 30,
    "gc_cadence": "periodic",
    "gc_pressure_threshold": 0.85,
    "gc_periodic_interval": 50,
    "max_gc_per_cycle": 3,
    "min_entries_threshold": 30,
    "query_frequency_threshold": 3.0,
    "cost_benefit_threshold": 2.0
}