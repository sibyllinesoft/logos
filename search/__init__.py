"""
VOI-MCTS Search System for Cognitive Operations (Workstream C)

This package implements the Value of Information Monte Carlo Tree Search system
for searching over cognitive operations with cost-aware PUCT scoring, Blackwell
dominance pruning, and policy distillation.

Core Components:
- VOI-MCTS with PUCT scoring and utility estimation
- Blackwell dominance pruning for information-theoretic optimization
- Progressive widening to prevent search space explosion
- Transposition tables with canonical S-expression caching
- Prioritized replay buffer with cross-game reservoir sampling

Technical Specifications:
- PUCT Formula: Score(s,a) = Û(s,a) + c·ln N(s)/(1+n(s,a))
- Utility: Û = E[ΔR/cost] + βE[ΔH] - ηVar(ΔR) - effort_penalties
- Dominance: info(a) ⪯ info(b) ∧ cost(a) ≥ cost(b) ⇒ prune a
- Budget Control: Lagrangian controllers with progressive penalties

Integration:
- Compatible with all six cognitive games from Phase 2
- Integrates with IR validator for dominance checking  
- Supports 4D cost vectors (Δt, ΔE, Δ$, Δrisk)
- Policy/value distillation for LRM training
"""

from .voi_mcts import VOIMCTSSearcher, MCTSNode, SearchConfig
from .blackwell import BlackwellPruner, DominanceChecker
from .progressive_widen import ProgressiveWidener, WideningConfig  
from .transpo import TranspositionTable, CanonicalStateHash
from .budget_controller import BudgetController, LagrangianController
from .ir_integration import VOIMCTSGameIntegrator, create_game_integrator

__all__ = [
    'VOIMCTSSearcher',
    'MCTSNode', 
    'SearchConfig',
    'BlackwellPruner',
    'DominanceChecker',
    'ProgressiveWidener',
    'WideningConfig',
    'TranspositionTable',
    'CanonicalStateHash',
    'BudgetController',
    'LagrangianController',
    'VOIMCTSGameIntegrator',
    'create_game_integrator'
]

__version__ = "1.0.0"