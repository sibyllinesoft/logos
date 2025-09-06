"""
ARC Planner - A* Search over Hypothesis States with CRM Operations

This module implements the planner glue component that connects the ARC
hypothesis generation and VOI systems with an A* search algorithm over
hypothesis states, incorporating CRM (Compress, Revert, Memory) operations
and the Decision-Invariance Gate.

Key Components:
- AStarPlanner: Main A* search implementation over hypothesis states
- HypothesisState: Search state representation for the A* algorithm  
- CRMOperations: Memory management with collapse/expand operations
- InvariantGate: Decision-Invariance Gate for stability checking
- SearchIntegration: Bridge to existing VOI-MCTS system

The planner follows the skeleton loop from TODO.md:
1. Initialize hypotheses from priors (typed programs)
2. Score by MDL + likelihood on training pairs
3. Check decision instability and expand highest VOI refs
4. Apply Decision-Invariance Gate before committing to actions
5. Integrate with existing search.voi_mcts.VOIMCTSSearcher system
"""

from .astar_planner import AStarPlanner, SearchResult, SearchConfig
from .hypothesis_states import (
    HypothesisState,
    StateTransition,
    SearchMetadata,
    create_initial_state,
)
from .crm_operations import (
    CRMOperations,
    CRMConfig,
    MemoryPressure,
    CollapseStrategy,
    ExpandStrategy,
)
from .invariance_gate import (
    InvariantGate,
    GateConfig,
    GateDecision,
    StabilityMetrics,
)
from .search_integration import (
    SearchIntegration,
    IntegrationConfig,
    ActionTranslator,
)

__all__ = [
    # Main planner interface
    "AStarPlanner",
    "SearchResult",
    "SearchConfig",
    
    # State representation
    "HypothesisState", 
    "StateTransition",
    "SearchMetadata",
    "create_initial_state",
    
    # CRM operations
    "CRMOperations",
    "CRMConfig", 
    "MemoryPressure",
    "CollapseStrategy",
    "ExpandStrategy",
    
    # Decision invariance
    "InvariantGate",
    "GateConfig",
    "GateDecision", 
    "StabilityMetrics",
    
    # Integration layer
    "SearchIntegration",
    "IntegrationConfig",
    "ActionTranslator",
]