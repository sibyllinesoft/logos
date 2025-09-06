"""
Proof-First System - Machine-Checkable Proofs and Logic Programs

This module implements a minimal, sound proof kernel based on sequent calculus
with typed tactic DSL, VOI-guided proof search, and integration with the existing
ARC system's VOI planning and CRM operations.

Architecture:
1. Proof Kernel - Sequent calculus (LK/NJ) with deterministic checker
2. Tactic DSL - Typed tactics with preconditions and VOI scoring  
3. Search Integration - VOI planning over proof states with CRM
4. Oracle System - Budgeted SAT/SMT/ATP with verifiable witnesses
5. Safety Mechanisms - Proof-invariance gates and dominance=0 enforcement

The system maintains the existing S-expression foundation while adding
a proof-theoretic layer that ensures all results are machine-checkable.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum

# Type aliases for proof system
Formula = Any  # S-expression representation of logical formulas
Sequent = Tuple[List[Formula], Formula]  # (context, goal)
ProofTree = Dict[str, Any]  # Proof object as S-expression
TacticState = Dict[str, Any]  # State for tactic application

# Core proof system components
from .kernel import (
    ProofKernel,
    SequentRule,
    ProofObject,
    ProofStep,
    ProofChecker
)

from .tactics import (
    TacticDSL,
    Tactic,
    TacticType,
    TacticPrecondition,
    IntroTactic,
    ElimTactic,
    RewriteTactic,
    CasesTactic,
    SimpTactic,
    CongruenceTactic,
    InductTactic,
    InstantiateTactic
)

from .search import (
    ProofSearchState,
    ProofVOIPlanner,
    ProofSearchIntegration,
    ProofCRMOperations
)

from .oracles import (
    OracleSystem,
    SATOracle,
    SMTOracle,
    ATPOracle,
    OracleWitness
)

from .safety import (
    ProofInvarianceGate,
    ProofSafetyMechanisms,
    DominanceEnforcer
)

from .logic_programs import (
    DatalogEngine,
    ASPEngine,
    LogicProgramTrack,
    WellFoundedSemantics
)

from .benchmarks import (
    ProofBenchmarkSuite,
    PropositionalSuite,
    FirstOrderSuite,
    ArithmeticSuite,
    LogicProgramSuite,
    VerificationSuite
)

from .ui import (
    ProofTreeVisualizer,
    ProofReplaySystem,
    ProofDashboard,
    VOIProofIndicators
)

from .evaluation import (
    ProofSystemEvaluator,
    EvaluationResult,
    BenchmarkResult,
    EvaluationMode,
    LLMBaseline,
    GPT4Baseline,
    ClaudeBaseline,
    create_evaluator,
    run_comprehensive_evaluation
)

__version__ = "0.1.0"
__all__ = [
    # Core types
    "Formula",
    "Sequent", 
    "ProofTree",
    "TacticState",
    
    # Proof kernel
    "ProofKernel",
    "SequentRule",
    "ProofObject", 
    "ProofStep",
    "ProofChecker",
    
    # Tactic system
    "TacticDSL",
    "Tactic",
    "TacticType",
    "TacticPrecondition",
    "IntroTactic",
    "ElimTactic", 
    "RewriteTactic",
    "CasesTactic",
    "SimpTactic",
    "CongruenceTactic",
    "InductTactic",
    "InstantiateTactic",
    
    # Search and planning
    "ProofSearchState",
    "ProofVOIPlanner",
    "ProofSearchIntegration",
    "ProofCRMOperations",
    
    # Oracle system
    "OracleSystem",
    "SATOracle",
    "SMTOracle", 
    "ATPOracle",
    "OracleWitness",
    
    # Safety mechanisms
    "ProofInvarianceGate",
    "ProofSafetyMechanisms",
    "DominanceEnforcer",
    
    # Logic programs
    "DatalogEngine",
    "ASPEngine",
    "LogicProgramTrack",
    "WellFoundedSemantics",
    
    # Benchmarks
    "ProofBenchmarkSuite",
    "PropositionalSuite",
    "FirstOrderSuite",
    "ArithmeticSuite", 
    "LogicProgramSuite",
    "VerificationSuite",
    
    # Visualization
    "ProofTreeVisualizer",
    "ProofReplaySystem",
    "ProofDashboard",
    "VOIProofIndicators",
    
    # Evaluation harness
    "ProofSystemEvaluator",
    "EvaluationResult",
    "BenchmarkResult",
    "EvaluationMode",
    "LLMBaseline",
    "GPT4Baseline",
    "ClaudeBaseline",
    "create_evaluator",
    "run_comprehensive_evaluation"
]