"""
Tactic DSL - Typed Tactics with Preconditions and Scoring

Implements a Domain-Specific Language for proof tactics with:
- Typed tactic interface with precondition checking
- VOI scoring for tactic selection
- Integration with proof kernel and sequent calculus
- Support for common proof patterns and strategies

Tactics available:
- intro: Introduction rules (→-R, ∀-R, ∧-R, etc.)
- elim: Elimination rules (→-L, ∀-L, ∨-L, etc.)  
- rewrite: Equality rewriting and substitution
- cases: Case analysis and disjunction elimination
- simp: Simplification using known equivalences
- congruence: Congruence closure and equality reasoning
- induct: Mathematical induction
- instantiate: Quantifier instantiation
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Union, Callable, Set
from enum import Enum
from abc import ABC, abstractmethod
import re

from .kernel import (
    ProofKernel, 
    Sequent, 
    SequentRule, 
    SequentRuleType, 
    Formula, 
    Environment,
    create_axiom_rule,
    create_and_right_rule,
    create_implies_right_rule
)

logger = logging.getLogger(__name__)


class TacticType(Enum):
    """Types of proof tactics."""
    INTRO = "introduction"        # Introduction rules
    ELIM = "elimination"         # Elimination rules  
    REWRITE = "rewrite"          # Equality rewriting
    CASES = "cases"              # Case analysis
    SIMP = "simplification"      # Simplification
    CONGRUENCE = "congruence"    # Congruence reasoning
    INDUCT = "induction"         # Mathematical induction
    INSTANTIATE = "instantiate"  # Quantifier instantiation
    ORACLE = "oracle"            # External oracle call
    STRUCTURAL = "structural"    # Structural rules


@dataclass
class TacticPrecondition:
    """Precondition for tactic application."""
    name: str
    checker: Callable[[Sequent, Environment], bool]
    description: str
    
    def check(self, sequent: Sequent, env: Environment = None) -> bool:
        """Check if precondition is satisfied."""
        if env is None:
            env = {}
        try:
            return self.checker(sequent, env)
        except Exception as e:
            logger.warning(f"Precondition check failed: {e}")
            return False


@dataclass  
class TacticScore:
    """Scoring information for tactic selection."""
    base_score: float              # Base tactic score
    voi_estimate: float           # Estimated value of information
    cost_estimate: float          # Estimated computational cost
    success_probability: float    # Estimated success probability
    
    @property
    def total_score(self) -> float:
        """Compute total VOI-adjusted score."""
        return self.voi_estimate * self.success_probability - self.cost_estimate


class Tactic(ABC):
    """Abstract base class for proof tactics."""
    
    def __init__(self, name: str, tactic_type: TacticType):
        self.name = name
        self.tactic_type = tactic_type
        self.preconditions: List[TacticPrecondition] = []
        self.success_rate: float = 0.5  # Historical success rate
        self.avg_cost: float = 1.0      # Average computational cost
    
    def add_precondition(self, precondition: TacticPrecondition):
        """Add a precondition to this tactic."""
        self.preconditions.append(precondition)
    
    def can_apply(self, sequent: Sequent, env: Environment = None) -> bool:
        """Check if tactic can be applied to the given sequent."""
        if env is None:
            env = {}
        
        # Check all preconditions
        for precond in self.preconditions:
            if not precond.check(sequent, env):
                logger.debug(f"Tactic {self.name} precondition failed: {precond.name}")
                return False
        
        return True
    
    @abstractmethod
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """
        Apply tactic to the given sequent using the proof kernel.
        
        Args:
            kernel: Proof kernel for rule application
            sequent: Target sequent to apply tactic to
            env: Variable bindings and environment
            
        Returns:
            (success, new_subgoals) tuple
        """
        pass
    
    def score(self, sequent: Sequent, env: Environment = None) -> TacticScore:
        """
        Score this tactic for the given sequent.
        
        Args:
            sequent: Target sequent
            env: Variable bindings
            
        Returns:
            Tactic score with VOI estimates
        """
        if not self.can_apply(sequent, env):
            return TacticScore(0.0, 0.0, float('inf'), 0.0)
        
        # Base implementation - subclasses can override
        base_score = self._compute_base_score(sequent, env)
        voi_estimate = self._estimate_voi(sequent, env)
        cost_estimate = self.avg_cost
        success_prob = self.success_rate
        
        return TacticScore(base_score, voi_estimate, cost_estimate, success_prob)
    
    def _compute_base_score(self, sequent: Sequent, env: Environment = None) -> float:
        """Compute base score for this tactic on the sequent."""
        # Default scoring based on goal complexity
        goal_complexity = self._formula_complexity(sequent.goal)
        context_size = len(sequent.context)
        
        # Simple heuristic: prefer tactics on simpler goals
        return 1.0 / (1.0 + 0.1 * goal_complexity + 0.05 * context_size)
    
    def _estimate_voi(self, sequent: Sequent, env: Environment = None) -> float:
        """Estimate value of information for applying this tactic."""
        # Default VOI estimation - can be overridden
        goal_complexity = self._formula_complexity(sequent.goal)
        return goal_complexity / 10.0  # Simple heuristic
    
    def _formula_complexity(self, formula: Formula) -> int:
        """Compute syntactic complexity of a formula."""
        if isinstance(formula, (str, int, bool)):
            return 1
        elif isinstance(formula, list):
            return 1 + sum(self._formula_complexity(f) for f in formula)
        else:
            return 1
    
    def update_statistics(self, success: bool, actual_cost: float):
        """Update tactic statistics based on usage."""
        # Simple exponential moving average
        alpha = 0.1
        self.success_rate = (1 - alpha) * self.success_rate + alpha * (1.0 if success else 0.0)
        self.avg_cost = (1 - alpha) * self.avg_cost + alpha * actual_cost


class IntroTactic(Tactic):
    """Introduction tactic for logical connectives."""
    
    def __init__(self):
        super().__init__("intro", TacticType.INTRO)
        
        # Add preconditions for different intro rules
        self.add_precondition(TacticPrecondition(
            "goal_decomposable",
            lambda s, e: self._is_decomposable_goal(s.goal),
            "Goal must be decomposable by introduction rule"
        ))
    
    def _is_decomposable_goal(self, goal: Formula) -> bool:
        """Check if goal can be decomposed by introduction."""
        if not isinstance(goal, list):
            return False
        
        return goal[0] in ['and', 'or', 'implies', 'forall', 'exists']
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply introduction rule based on goal structure."""
        if env is None:
            env = {}
        
        goal = sequent.goal
        context = list(sequent.context)
        
        if isinstance(goal, list) and len(goal) >= 2:
            if goal[0] == 'and':
                # ∧-Right: Γ ⊢ φ ∧ ψ → Γ ⊢ φ; Γ ⊢ ψ
                phi, psi = goal[1], goal[2]
                rule = create_and_right_rule(context, phi, psi)
                
                if kernel.apply_rule(rule, env):
                    return True, [
                        Sequent(tuple(context), phi),
                        Sequent(tuple(context), psi)
                    ]
            
            elif goal[0] == 'implies':
                # →-Right: Γ ⊢ φ → ψ → Γ, φ ⊢ ψ
                phi, psi = goal[1], goal[2]
                rule = create_implies_right_rule(context, phi, psi)
                
                if kernel.apply_rule(rule, env):
                    return True, [
                        Sequent(tuple(context + [phi]), psi)
                    ]
            
            elif goal[0] == 'or':
                # ∨-Right: Try to prove one disjunct
                phi, psi = goal[1], goal[2]
                # For now, try the first disjunct (could be improved with heuristics)
                return True, [Sequent(tuple(context), phi)]
        
        return False, []
    
    def _compute_base_score(self, sequent: Sequent, env: Environment = None) -> float:
        """Compute base score favoring introduction on complex goals."""
        goal = sequent.goal
        
        if isinstance(goal, list) and goal[0] in ['and', 'implies']:
            return 0.8  # High score for conjunction and implication
        elif isinstance(goal, list) and goal[0] == 'or':
            return 0.6  # Medium score for disjunction
        else:
            return 0.3  # Low score for atomic goals


class ElimTactic(Tactic):
    """Elimination tactic for logical connectives."""
    
    def __init__(self):
        super().__init__("elim", TacticType.ELIM)
        
        self.add_precondition(TacticPrecondition(
            "hypothesis_available",
            lambda s, e: self._has_eliminable_hypothesis(s.context),
            "Context must contain eliminable hypothesis"
        ))
    
    def _has_eliminable_hypothesis(self, context: Tuple[Formula, ...]) -> bool:
        """Check if context contains eliminable hypotheses."""
        for formula in context:
            if isinstance(formula, list) and formula[0] in ['and', 'or', 'implies', 'not']:
                return True
        return False
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply elimination rule to context hypothesis."""
        if env is None:
            env = {}
        
        context = list(sequent.context)
        goal = sequent.goal
        
        # Find eliminable hypothesis
        for i, hyp in enumerate(context):
            if isinstance(hyp, list) and len(hyp) >= 2:
                if hyp[0] == 'and':
                    # ∧-Left: Γ, φ ∧ ψ ⊢ χ → Γ, φ, ψ ⊢ χ
                    phi, psi = hyp[1], hyp[2]
                    new_context = context[:i] + context[i+1:] + [phi, psi]
                    return True, [Sequent(tuple(new_context), goal)]
                
                elif hyp[0] == 'or':
                    # ∨-Left: Γ, φ ∨ ψ ⊢ χ → Γ, φ ⊢ χ; Γ, ψ ⊢ χ  
                    phi, psi = hyp[1], hyp[2]
                    ctx_base = context[:i] + context[i+1:]
                    return True, [
                        Sequent(tuple(ctx_base + [phi]), goal),
                        Sequent(tuple(ctx_base + [psi]), goal)
                    ]
                
                elif hyp[0] == 'implies':
                    # →-Left: Γ, φ → ψ ⊢ χ → Γ, φ → ψ ⊢ φ; Γ, ψ ⊢ χ
                    phi, psi = hyp[1], hyp[2]
                    ctx_base = context[:i] + context[i+1:]
                    return True, [
                        Sequent(tuple(ctx_base + [hyp]), phi),  # Still need the implication
                        Sequent(tuple(ctx_base + [psi]), goal)
                    ]
        
        return False, []


class RewriteTactic(Tactic):
    """Rewriting tactic using equality hypotheses."""
    
    def __init__(self):
        super().__init__("rewrite", TacticType.REWRITE)
        
        self.add_precondition(TacticPrecondition(
            "equality_available", 
            lambda s, e: self._has_equality(s.context, e),
            "Context must contain usable equality"
        ))
    
    def _has_equality(self, context: Tuple[Formula, ...], env: Environment) -> bool:
        """Check if context contains usable equalities."""
        for formula in context:
            if isinstance(formula, list) and formula[0] == 'equals':
                return True
        return False
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply rewriting using available equalities."""
        if env is None:
            env = {}
        
        # Find equality in context
        for eq_formula in sequent.context:
            if isinstance(eq_formula, list) and eq_formula[0] == 'equals':
                lhs, rhs = eq_formula[1], eq_formula[2]
                
                # Try to rewrite goal
                new_goal = self._substitute_in_formula(sequent.goal, lhs, rhs)
                if new_goal != sequent.goal:
                    return True, [Sequent(sequent.context, new_goal)]
        
        return False, []
    
    def _substitute_in_formula(self, formula: Formula, old: Formula, new: Formula) -> Formula:
        """Substitute old with new in formula."""
        if formula == old:
            return new
        elif isinstance(formula, list):
            return [self._substitute_in_formula(f, old, new) for f in formula]
        else:
            return formula


class CasesTactic(Tactic):
    """Case analysis tactic."""
    
    def __init__(self):
        super().__init__("cases", TacticType.CASES)
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply case analysis on a formula."""
        if env is None:
            env = {}
        
        # Get case formula from environment
        case_formula = env.get('case_on')
        if case_formula is None:
            return False, []
        
        # Generate cases: φ ∨ ¬φ (law of excluded middle)
        neg_case = ['not', case_formula]
        
        context = list(sequent.context)
        goal = sequent.goal
        
        # Create two subgoals
        return True, [
            Sequent(tuple(context + [case_formula]), goal),
            Sequent(tuple(context + [neg_case]), goal)
        ]


class SimpTactic(Tactic):
    """Simplification tactic using known equivalences."""
    
    def __init__(self):
        super().__init__("simp", TacticType.SIMP)
        self.equivalences = self._load_simplification_rules()
    
    def _load_simplification_rules(self) -> List[Tuple[Formula, Formula]]:
        """Load basic simplification equivalences."""
        return [
            # Double negation
            (['not', ['not', 'φ']], 'φ'),
            
            # Conjunction with true/false  
            (['and', 'φ', True], 'φ'),
            (['and', 'φ', False], False),
            (['and', True, 'φ'], 'φ'),
            (['and', False, 'φ'], False),
            
            # Disjunction with true/false
            (['or', 'φ', True], True),
            (['or', 'φ', False], 'φ'),
            (['or', True, 'φ'], True),
            (['or', False, 'φ'], 'φ'),
            
            # Implication simplifications
            (['implies', True, 'φ'], 'φ'),
            (['implies', False, 'φ'], True),
            (['implies', 'φ', True], True),
            (['implies', 'φ', False], ['not', 'φ']),
        ]
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply simplification to goal or hypotheses."""
        if env is None:
            env = {}
        
        # Try to simplify goal
        simplified_goal = self._simplify_formula(sequent.goal)
        if simplified_goal != sequent.goal:
            return True, [Sequent(sequent.context, simplified_goal)]
        
        # Try to simplify hypotheses
        context = list(sequent.context)
        for i, hyp in enumerate(context):
            simplified_hyp = self._simplify_formula(hyp)
            if simplified_hyp != hyp:
                new_context = context[:i] + [simplified_hyp] + context[i+1:]
                return True, [Sequent(tuple(new_context), sequent.goal)]
        
        return False, []
    
    def _simplify_formula(self, formula: Formula) -> Formula:
        """Apply simplification rules to formula."""
        # Try each equivalence
        for pattern, replacement in self.equivalences:
            substituted = self._try_match_and_substitute(formula, pattern, replacement)
            if substituted != formula:
                return substituted
        
        # Recursively simplify subformulas
        if isinstance(formula, list):
            simplified_parts = [self._simplify_formula(part) for part in formula]
            return simplified_parts
        
        return formula
    
    def _try_match_and_substitute(self, formula: Formula, pattern: Formula, 
                                 replacement: Formula) -> Formula:
        """Try to match pattern and substitute with replacement."""
        # Simple pattern matching - could be much more sophisticated
        if self._matches_pattern(formula, pattern):
            return replacement
        return formula
    
    def _matches_pattern(self, formula: Formula, pattern: Formula) -> bool:
        """Check if formula matches pattern (with variables like 'φ')."""
        # Simplified pattern matching
        if pattern == 'φ':  # Variable matches anything
            return True
        elif isinstance(pattern, list) and isinstance(formula, list):
            if len(pattern) != len(formula):
                return False
            return all(self._matches_pattern(f, p) for f, p in zip(formula, pattern))
        else:
            return formula == pattern


class CongruenceTactic(Tactic):
    """Congruence closure and equality reasoning."""
    
    def __init__(self):
        super().__init__("congruence", TacticType.CONGRUENCE)
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply congruence closure reasoning."""
        # TODO: Implement congruence closure algorithm
        return False, []


class InductTactic(Tactic):
    """Mathematical induction tactic."""
    
    def __init__(self):
        super().__init__("induct", TacticType.INDUCT)
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply mathematical induction."""
        # TODO: Implement induction scheme generation
        return False, []


class InstantiateTactic(Tactic):
    """Quantifier instantiation tactic."""
    
    def __init__(self):
        super().__init__("instantiate", TacticType.INSTANTIATE)
        
        self.add_precondition(TacticPrecondition(
            "quantified_formula_available",
            lambda s, e: self._has_quantified_formulas(s.context, s.goal),
            "Context or goal must contain quantified formulas"
        ))
    
    def _has_quantified_formulas(self, context: Tuple[Formula, ...], goal: Formula) -> bool:
        """Check if context or goal contains quantified formulas."""
        # Check goal
        if self._is_quantified(goal):
            return True
        
        # Check context
        for formula in context:
            if self._is_quantified(formula):
                return True
        
        return False
    
    def _is_quantified(self, formula: Formula) -> bool:
        """Check if formula is quantified."""
        if isinstance(formula, list) and len(formula) >= 3:
            return formula[0] in ['forall', 'exists']
        return False
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply quantifier instantiation."""
        if env is None:
            env = {}
        
        context = list(sequent.context)
        goal = sequent.goal
        
        # Try to instantiate universal quantifiers in context
        for i, formula in enumerate(context):
            if self._is_quantified(formula) and formula[0] == 'forall':
                # Universal quantifier in context
                quantified_var = formula[1]
                quantified_body = formula[2]
                
                # Get instantiation term from environment
                inst_term = env.get('instantiation_term', 'c')  # Default constant
                
                # Create instantiated formula
                instantiated = self._substitute_formula(quantified_body, quantified_var, inst_term)
                
                # Create new context with instantiation
                new_context = context[:i] + context[i+1:] + [formula, instantiated]
                
                # Create forall-left rule
                from .kernel import SequentRule, SequentRuleType, Sequent
                
                premise = Sequent(tuple(new_context), goal)
                conclusion = sequent
                rule = SequentRule(SequentRuleType.FORALL_L, (premise,), conclusion)
                
                if kernel.apply_rule(rule, {'instantiation_term': inst_term}):
                    return True, [premise]
        
        # Try to instantiate existential quantifiers in goal
        if self._is_quantified(goal) and goal[0] == 'exists':
            quantified_var = goal[1]
            quantified_body = goal[2]
            
            # Get witness term from environment
            witness_term = env.get('witness_term', 'w')  # Default witness
            
            # Create instantiated goal
            instantiated_goal = self._substitute_formula(quantified_body, quantified_var, witness_term)
            
            # Create exists-right rule
            from .kernel import SequentRule, SequentRuleType, Sequent
            
            premise = Sequent(tuple(context), instantiated_goal)
            conclusion = sequent
            rule = SequentRule(SequentRuleType.EXISTS_R, (premise,), conclusion)
            
            if kernel.apply_rule(rule, {'witness_term': witness_term}):
                return True, [premise]
        
        return False, []
    
    def _substitute_formula(self, formula: Formula, old_var: str, new_term: str) -> Formula:
        """Substitute old_var with new_term in formula."""
        if formula == old_var:
            return new_term
        elif isinstance(formula, list):
            return [self._substitute_formula(f, old_var, new_term) for f in formula]
        else:
            return formula


class QuantifierIntroTactic(Tactic):
    """Introduction tactic for quantified formulas."""
    
    def __init__(self):
        super().__init__("quantifier_intro", TacticType.INTRO)
        
        self.add_precondition(TacticPrecondition(
            "quantified_goal",
            lambda s, e: self._is_quantified_goal(s.goal),
            "Goal must be a quantified formula"
        ))
    
    def _is_quantified_goal(self, goal: Formula) -> bool:
        """Check if goal is quantified."""
        if isinstance(goal, list) and len(goal) >= 3:
            return goal[0] in ['forall', 'exists']
        return False
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply quantifier introduction."""
        if env is None:
            env = {}
        
        goal = sequent.goal
        context = list(sequent.context)
        
        if isinstance(goal, list) and len(goal) >= 3:
            quantifier = goal[0]
            quantified_var = goal[1]
            quantified_body = goal[2]
            
            if quantifier == 'forall':
                # ∀-Right: Γ ⊢ ∀x.φ → Γ ⊢ φ[y/x] (y fresh)
                fresh_var = env.get('fresh_var', f'fresh_{quantified_var}')
                
                # Create instantiated body with fresh variable
                instantiated_body = self._substitute_formula(quantified_body, quantified_var, fresh_var)
                
                # Create forall-right rule
                from .kernel import SequentRule, SequentRuleType, Sequent
                
                premise = Sequent(tuple(context), instantiated_body)
                conclusion = sequent
                rule = SequentRule(SequentRuleType.FORALL_R, (premise,), conclusion)
                
                if kernel.apply_rule(rule, {'fresh_var': fresh_var}):
                    return True, [premise]
            
            elif quantifier == 'exists':
                # ∃-Left: Γ, ∃x.φ ⊢ ψ → Γ, φ[y/x] ⊢ ψ (y fresh)
                # This applies when existential is in context, not goal
                pass
        
        return False, []
    
    def _substitute_formula(self, formula: Formula, old_var: str, new_term: str) -> Formula:
        """Substitute old_var with new_term in formula."""
        if formula == old_var:
            return new_term
        elif isinstance(formula, list):
            return [self._substitute_formula(f, old_var, new_term) for f in formula]
        else:
            return formula


class QuantifierElimTactic(Tactic):
    """Elimination tactic for quantified formulas."""
    
    def __init__(self):
        super().__init__("quantifier_elim", TacticType.ELIM)
        
        self.add_precondition(TacticPrecondition(
            "quantified_context",
            lambda s, e: self._has_quantified_context(s.context),
            "Context must contain quantified formulas"
        ))
    
    def _has_quantified_context(self, context: Tuple[Formula, ...]) -> bool:
        """Check if context contains quantified formulas."""
        for formula in context:
            if isinstance(formula, list) and len(formula) >= 3:
                if formula[0] in ['forall', 'exists']:
                    return True
        return False
    
    def apply(self, kernel: ProofKernel, sequent: Sequent, 
             env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply quantifier elimination."""
        if env is None:
            env = {}
        
        context = list(sequent.context)
        goal = sequent.goal
        
        # Look for quantified formulas in context
        for i, formula in enumerate(context):
            if isinstance(formula, list) and len(formula) >= 3:
                quantifier = formula[0]
                
                if quantifier == 'exists':
                    # ∃-Left: Γ, ∃x.φ ⊢ ψ → Γ, φ[y/x] ⊢ ψ (y fresh)
                    quantified_var = formula[1]
                    quantified_body = formula[2]
                    
                    fresh_var = env.get('fresh_var', f'fresh_{quantified_var}')
                    
                    # Create instantiated body with fresh variable
                    instantiated_body = self._substitute_formula(quantified_body, quantified_var, fresh_var)
                    
                    # Create new context
                    new_context = context[:i] + context[i+1:] + [instantiated_body]
                    
                    # Create exists-left rule
                    from .kernel import SequentRule, SequentRuleType, Sequent
                    
                    premise = Sequent(tuple(new_context), goal)
                    conclusion = sequent
                    rule = SequentRule(SequentRuleType.EXISTS_L, (premise,), conclusion)
                    
                    if kernel.apply_rule(rule, {'fresh_var': fresh_var}):
                        return True, [premise]
        
        return False, []
    
    def _substitute_formula(self, formula: Formula, old_var: str, new_term: str) -> Formula:
        """Substitute old_var with new_term in formula."""
        if formula == old_var:
            return new_term
        elif isinstance(formula, list):
            return [self._substitute_formula(f, old_var, new_term) for f in formula]
        else:
            return formula


class TacticDSL:
    """
    Domain-Specific Language for proof tactics.
    
    Provides a high-level interface for tactic composition and application
    with VOI-based scoring and precondition checking.
    """
    
    def __init__(self):
        self.tactics: Dict[str, Tactic] = {}
        self.kernel = ProofKernel()
        
        # Register standard tactics
        self._register_standard_tactics()
    
    def _register_standard_tactics(self):
        """Register the standard set of proof tactics."""
        tactics = [
            IntroTactic(),
            ElimTactic(),
            RewriteTactic(),
            CasesTactic(), 
            SimpTactic(),
            CongruenceTactic(),
            InductTactic(),
            InstantiateTactic(),
            QuantifierIntroTactic(),
            QuantifierElimTactic()
        ]
        
        for tactic in tactics:
            self.register_tactic(tactic)
    
    def register_tactic(self, tactic: Tactic):
        """Register a new tactic."""
        self.tactics[tactic.name] = tactic
        logger.debug(f"Registered tactic: {tactic.name}")
    
    def get_applicable_tactics(self, sequent: Sequent, 
                              env: Environment = None) -> List[Tuple[str, Tactic]]:
        """Get all tactics applicable to the given sequent."""
        if env is None:
            env = {}
        
        applicable = []
        for name, tactic in self.tactics.items():
            if tactic.can_apply(sequent, env):
                applicable.append((name, tactic))
        
        return applicable
    
    def score_tactics(self, sequent: Sequent, env: Environment = None) -> List[Tuple[str, TacticScore]]:
        """Score all applicable tactics for VOI-based selection."""
        if env is None:
            env = {}
        
        scores = []
        for name, tactic in self.get_applicable_tactics(sequent, env):
            score = tactic.score(sequent, env)
            scores.append((name, score))
        
        # Sort by total score (descending)
        scores.sort(key=lambda x: x[1].total_score, reverse=True)
        return scores
    
    def apply_tactic(self, tactic_name: str, sequent: Sequent, 
                    env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply a named tactic to the given sequent."""
        if env is None:
            env = {}
        
        if tactic_name not in self.tactics:
            logger.error(f"Unknown tactic: {tactic_name}")
            return False, []
        
        tactic = self.tactics[tactic_name]
        
        if not tactic.can_apply(sequent, env):
            logger.warning(f"Tactic {tactic_name} not applicable to {sequent}")
            return False, []
        
        # Apply the tactic
        success, subgoals = tactic.apply(self.kernel, sequent, env)
        
        # Update tactic statistics
        # For now, we estimate cost as 1.0 - could be measured
        tactic.update_statistics(success, 1.0)
        
        return success, subgoals
    
    def compose_tactics(self, tactic_sequence: List[str], sequent: Sequent,
                       env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """Apply a sequence of tactics."""
        if env is None:
            env = {}
        
        current_goals = [sequent]
        
        for tactic_name in tactic_sequence:
            new_goals = []
            
            for goal in current_goals:
                success, subgoals = self.apply_tactic(tactic_name, goal, env)
                if success:
                    new_goals.extend(subgoals)
                else:
                    # If any tactic fails, return current state
                    return False, current_goals
            
            current_goals = new_goals
        
        return True, current_goals
    
    def auto_tactic(self, sequent: Sequent, max_depth: int = 5, 
                   env: Environment = None) -> Tuple[bool, List[Sequent]]:
        """
        Automatically apply best tactics up to max_depth.
        
        Uses VOI scoring to select the best tactic at each step.
        """
        if env is None:
            env = {}
        
        if max_depth <= 0:
            return True, [sequent]
        
        # Get scored tactics
        scored_tactics = self.score_tactics(sequent, env)
        
        if not scored_tactics:
            return True, [sequent]  # No applicable tactics
        
        # Try best tactic
        best_name, best_score = scored_tactics[0]
        success, subgoals = self.apply_tactic(best_name, sequent, env)
        
        if not success:
            return False, [sequent]
        
        # Recursively apply to subgoals
        final_goals = []
        for subgoal in subgoals:
            sub_success, sub_goals = self.auto_tactic(subgoal, max_depth - 1, env)
            if sub_success:
                final_goals.extend(sub_goals)
            else:
                final_goals.append(subgoal)
        
        return True, final_goals