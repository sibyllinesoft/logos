"""
CRM Safety Module

Implements safety invariants and rollback mechanisms for Cognitive Resource Management:

1. Blackwell dominance checking for epistemic actions
2. Decision-critical auto-expand guards  
3. Witness integrity verification
4. State checkpointing and rollback
5. Comprehensive guard violation tracking
6. V9 Hardening: Rank-flip detection and sentry metrics
"""

from .dominance import (
    BlackwellDominanceChecker,
    DominanceResult,
    VarianceEstimate,
    create_dominance_checker
)

from .guards import (
    SafetyGuardSystem,
    DecisionCriticalGuard,
    WitnessIntegrityGuard,
    GuardResult,
    GuardViolation
)

from .rollback import (
    RollbackManager,
    RollbackReason,
    RollbackRecord,
    StateCheckpoint,
    IntegrityError
)

# V9 Hardening: Rank-flip detection
from .rank_flip_detector import (
    RankFlipDetector,
    RankFlipEvent, 
    RankFlipSeverity,
    ActionRanking,
    create_rank_flip_detector,
    decision_instability_check
)

# V9 Hardening: Integrated hardening system
from .hardening_integration import (
    HardeningIntegrator,
    HardeningContext,
    HardeningDecision,
    create_hardening_integrator,
    simple_risk_function
)

__all__ = [
    # Dominance checking
    'BlackwellDominanceChecker',
    'DominanceResult', 
    'VarianceEstimate',
    'create_dominance_checker',
    
    # Guard system
    'SafetyGuardSystem',
    'DecisionCriticalGuard',
    'WitnessIntegrityGuard', 
    'GuardResult',
    'GuardViolation',
    
    # Rollback management
    'RollbackManager',
    'RollbackReason',
    'RollbackRecord',
    'StateCheckpoint',
    'IntegrityError',
    
    # V9 Hardening: Rank-flip detection
    'RankFlipDetector',
    'RankFlipEvent',
    'RankFlipSeverity', 
    'ActionRanking',
    'create_rank_flip_detector',
    'decision_instability_check',
    
    # V9 Hardening: Integrated hardening system
    'HardeningIntegrator',
    'HardeningContext',
    'HardeningDecision', 
    'create_hardening_integrator',
    'simple_risk_function'
]

# Version info
__version__ = '1.0.0'