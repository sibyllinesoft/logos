"""
Prioritized Replay System for VOI-MCTS

Implements prioritized experience replay with cross-game reservoir sampling
and decay mechanisms for policy distillation training.

Priority Calculation: p = |δ| + αΔH + γ|Δcost|
where:
- |δ| = temporal difference error magnitude
- ΔH = entropy change
- |Δcost| = cost magnitude
- α, γ = weighting parameters

Features:
- Cross-game reservoir sampling for diversity
- Priority-based sampling with temperature parameter τ
- Decay mechanism for old edges
- Memory-efficient circular buffer
- Statistics tracking for analysis
"""

from .buffer import ReplayBuffer, Experience
from .priority import PriorityManager, PriorityConfig

__all__ = [
    'ReplayBuffer',
    'Experience', 
    'PriorityManager',
    'PriorityConfig'
]