"""
Proof Kernel - Sequent Calculus with Deterministic Checker

Implements a minimal, total proof core based on sequent calculus (LK/NJ) with types.
The kernel provides:
- Sequent representation: Γ ⊢ φ (context entails goal)
- Proof objects as typed S-expressions
- Deterministic, small-step proof checker
- Rule-based inference with witness generation

Safety invariants:
- All commits require kernel-checked proof steps
- No reflection or meta-programming
- Total functions with termination guarantees
- SHA-based proof step witnessing
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Union, Set
from enum import Enum
import copy

logger = logging.getLogger(__name__)

# S-expression representation for formulas
# Using Python lists/dicts to represent S-exprs for now
Formula = Union[str, int, bool, List[Any], Dict[str, Any]]
Environment = Dict[str, Formula]


class FormulaType(Enum):
    """Types of logical formulas."""
    PROP = "proposition"      # Propositional variable
    NOT = "negation"         # ¬φ
    AND = "conjunction"      # φ ∧ ψ  
    OR = "disjunction"       # φ ∨ ψ
    IMPLIES = "implication"  # φ → ψ
    IFF = "biconditional"    # φ ↔ ψ
    FORALL = "universal"     # ∀x.φ
    EXISTS = "existential"   # ∃x.φ
    EQUALS = "equality"      # t = s
    PREDICATE = "predicate"  # P(t₁, ..., tₙ)


class SequentRuleType(Enum):
    """Sequent calculus inference rules."""
    # Structural rules
    AXIOM = "axiom"          # Γ, φ ⊢ φ
    WEAKENING_L = "weak_l"   # Γ ⊢ φ → Γ, ψ ⊢ φ
    WEAKENING_R = "weak_r"   # Γ ⊢ φ → Γ ⊢ φ, ψ
    CONTRACTION_L = "contr_l" # Γ, φ, φ ⊢ ψ → Γ, φ ⊢ ψ
    CONTRACTION_R = "contr_r" # Γ ⊢ φ, φ, ψ → Γ ⊢ φ, ψ
    
    # Logical rules - Left
    NOT_L = "not_l"         # Γ ⊢ φ, Δ → Γ, ¬φ ⊢ Δ
    AND_L = "and_l"         # Γ, φ, ψ ⊢ χ → Γ, φ ∧ ψ ⊢ χ
    OR_L = "or_l"           # Γ, φ ⊢ χ; Γ, ψ ⊢ χ → Γ, φ ∨ ψ ⊢ χ
    IMPLIES_L = "implies_l" # Γ ⊢ φ, Δ; Γ, ψ ⊢ Δ → Γ, φ → ψ ⊢ Δ
    FORALL_L = "forall_l"   # Γ, φ[t/x] ⊢ Δ → Γ, ∀x.φ ⊢ Δ
    EXISTS_L = "exists_l"   # Γ, φ[y/x] ⊢ Δ → Γ, ∃x.φ ⊢ Δ (y fresh)
    
    # Logical rules - Right  
    NOT_R = "not_r"         # Γ, φ ⊢ Δ → Γ ⊢ ¬φ, Δ
    AND_R = "and_r"         # Γ ⊢ φ, Δ; Γ ⊢ ψ, Δ → Γ ⊢ φ ∧ ψ, Δ
    OR_R = "or_r"           # Γ ⊢ φ, ψ, Δ → Γ ⊢ φ ∨ ψ, Δ
    IMPLIES_R = "implies_r" # Γ, φ ⊢ ψ, Δ → Γ ⊢ φ → ψ, Δ
    FORALL_R = "forall_r"   # Γ ⊢ φ[y/x], Δ → Γ ⊢ ∀x.φ, Δ (y fresh)
    EXISTS_R = "exists_r"   # Γ ⊢ φ[t/x], Δ → Γ ⊢ ∃x.φ, Δ
    
    # Equality rules
    REFL = "refl"           # ⊢ t = t
    SYMM = "symm"           # Γ ⊢ t = s, Δ → Γ ⊢ s = t, Δ
    TRANS = "trans"         # Γ ⊢ t = s, Δ; Γ ⊢ s = r, Δ → Γ ⊢ t = r, Δ
    SUBST = "subst"         # Γ ⊢ t = s, Δ; Γ ⊢ φ[t/x], Δ → Γ ⊢ φ[s/x], Δ


@dataclass(frozen=True)
class Sequent:
    """A sequent Γ ⊢ φ representing 'context entails goal'."""
    context: Tuple[Formula, ...]  # Left side (assumptions)
    goal: Formula                 # Right side (conclusion)
    
    def __str__(self) -> str:
        ctx_str = ", ".join(str(f) for f in self.context)
        return f"{ctx_str} ⊢ {self.goal}"
    
    def to_sexp(self) -> List[Any]:
        """Convert to S-expression representation."""
        return ["sequent", list(self.context), self.goal]


@dataclass(frozen=True) 
class SequentRule:
    """A sequent calculus inference rule."""
    name: SequentRuleType
    premises: Tuple[Sequent, ...]  # Input sequents
    conclusion: Sequent            # Output sequent
    conditions: Dict[str, Any] = field(default_factory=dict)  # Side conditions
    
    def __str__(self) -> str:
        if not self.premises:
            return f"────── ({self.name.value})\n{self.conclusion}"
        
        premise_str = "  ".join(str(p) for p in self.premises)
        return f"{premise_str}\n────── ({self.name.value})\n{self.conclusion}"
    
    def to_sexp(self) -> List[Any]:
        """Convert to S-expression representation."""
        return [
            "rule",
            self.name.value,
            [p.to_sexp() for p in self.premises],
            self.conclusion.to_sexp(),
            self.conditions
        ]


@dataclass
class ProofStep:
    """A single proof step with rule application."""
    rule: SequentRule
    bindings: Environment = field(default_factory=dict)
    witness_hash: Optional[str] = None
    timestamp: Optional[float] = None
    
    def __post_init__(self):
        """Generate witness hash for this step."""
        if self.witness_hash is None:
            content = json.dumps({
                "rule": self.rule.to_sexp(),
                "bindings": self.bindings
            }, sort_keys=True)
            self.witness_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def to_sexp(self) -> List[Any]:
        """Convert to S-expression representation."""
        return [
            "proof-step",
            self.rule.to_sexp(),
            self.bindings,
            self.witness_hash
        ]


@dataclass
class ProofObject:
    """A complete proof object as a tree of proof steps."""
    steps: List[ProofStep] = field(default_factory=list)
    conclusion: Optional[Sequent] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_step(self, step: ProofStep) -> None:
        """Add a proof step to this proof object."""
        self.steps.append(step)
    
    def to_sexp(self) -> List[Any]:
        """Convert to S-expression representation."""
        return [
            "proof",
            [step.to_sexp() for step in self.steps],
            self.conclusion.to_sexp() if self.conclusion else None,
            self.metadata
        ]
    
    def get_witness_chain(self) -> List[str]:
        """Get the chain of witness hashes for this proof."""
        return [step.witness_hash for step in self.steps if step.witness_hash]


class ProofChecker:
    """Deterministic proof checker with small-step verification."""
    
    def __init__(self):
        self.checked_steps: Set[str] = set()
        self.axioms: Set[Formula] = set()
    
    def add_axiom(self, formula: Formula) -> None:
        """Add a logical axiom to the system."""
        self.axioms.add(formula)
        logger.debug(f"Added axiom: {formula}")
    
    def check_step(self, step: ProofStep) -> bool:
        """
        Check if a proof step is valid according to the sequent calculus rules.
        
        Args:
            step: The proof step to check
            
        Returns:
            True if the step is valid, False otherwise
        """
        try:
            rule = step.rule
            
            # Check if this step was already verified
            if step.witness_hash in self.checked_steps:
                return True
            
            # Verify the rule application
            is_valid = self._check_rule_application(rule, step.bindings)
            
            if is_valid:
                self.checked_steps.add(step.witness_hash)
                logger.debug(f"Verified proof step: {step.witness_hash}")
            else:
                logger.warning(f"Invalid proof step: {step.witness_hash}")
            
            return is_valid
            
        except Exception as e:
            logger.error(f"Error checking proof step: {e}")
            return False
    
    def check_proof(self, proof: ProofObject) -> bool:
        """
        Check if a complete proof object is valid.
        
        Args:
            proof: The proof object to check
            
        Returns:
            True if the proof is valid, False otherwise
        """
        try:
            # Check each step in sequence
            for step in proof.steps:
                if not self.check_step(step):
                    return False
            
            # Verify the conclusion follows from the steps
            if proof.conclusion and not self._verify_conclusion(proof):
                return False
            
            logger.info(f"Proof verified successfully: {len(proof.steps)} steps")
            return True
            
        except Exception as e:
            logger.error(f"Error checking proof: {e}")
            return False
    
    def _check_rule_application(self, rule: SequentRule, bindings: Environment) -> bool:
        """Check if a sequent rule is correctly applied."""
        rule_type = rule.name
        
        # Dispatch to specific rule checkers
        if rule_type == SequentRuleType.AXIOM:
            return self._check_axiom(rule)
        elif rule_type == SequentRuleType.AND_R:
            return self._check_and_right(rule)
        elif rule_type == SequentRuleType.AND_L:
            return self._check_and_left(rule)
        elif rule_type == SequentRuleType.OR_R:
            return self._check_or_right(rule)
        elif rule_type == SequentRuleType.OR_L:
            return self._check_or_left(rule)
        elif rule_type == SequentRuleType.IMPLIES_R:
            return self._check_implies_right(rule)
        elif rule_type == SequentRuleType.IMPLIES_L:
            return self._check_implies_left(rule)
        elif rule_type == SequentRuleType.NOT_R:
            return self._check_not_right(rule)
        elif rule_type == SequentRuleType.NOT_L:
            return self._check_not_left(rule)
        elif rule_type == SequentRuleType.FORALL_R:
            return self._check_forall_right(rule, bindings)
        elif rule_type == SequentRuleType.FORALL_L:
            return self._check_forall_left(rule, bindings)
        elif rule_type == SequentRuleType.EXISTS_R:
            return self._check_exists_right(rule, bindings)
        elif rule_type == SequentRuleType.EXISTS_L:
            return self._check_exists_left(rule, bindings)
        else:
            logger.warning(f"Unknown rule type: {rule_type}")
            return False
    
    def _check_axiom(self, rule: SequentRule) -> bool:
        """Check axiom rule: Γ, φ ⊢ φ."""
        if len(rule.premises) != 0:
            return False
        
        sequent = rule.conclusion
        return sequent.goal in sequent.context
    
    def _check_and_right(self, rule: SequentRule) -> bool:
        """Check ∧-Right: Γ ⊢ φ; Γ ⊢ ψ → Γ ⊢ φ ∧ ψ."""
        if len(rule.premises) != 2:
            return False
        
        # Extract premises and conclusion
        left_premise, right_premise = rule.premises
        conclusion = rule.conclusion
        
        # Check that conclusion goal is a conjunction
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'and':
            return False
        
        phi, psi = conclusion.goal[1], conclusion.goal[2]
        
        # Check premises match expected form
        return (left_premise.context == conclusion.context and 
                left_premise.goal == phi and
                right_premise.context == conclusion.context and
                right_premise.goal == psi)
    
    def _check_and_left(self, rule: SequentRule) -> bool:
        """Check ∧-Left: Γ, φ, ψ ⊢ χ → Γ, φ ∧ ψ ⊢ χ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Find the conjunction in conclusion context
        conj_found = False
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) == 3 and 
                ctx_formula[0] == 'and'):
                
                phi, psi = ctx_formula[1], ctx_formula[2]
                
                # Check that premise has φ, ψ instead of φ ∧ ψ
                expected_ctx = list(conclusion.context)
                expected_ctx.remove(ctx_formula)
                expected_ctx.extend([phi, psi])
                
                if (set(premise.context) == set(expected_ctx) and
                    premise.goal == conclusion.goal):
                    conj_found = True
                    break
        
        return conj_found
    
    def _check_or_right(self, rule: SequentRule) -> bool:
        """Check ∨-Right: Γ ⊢ φ, ψ → Γ ⊢ φ ∨ ψ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Check that conclusion goal is a disjunction
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'or':
            return False
        
        phi, psi = conclusion.goal[1], conclusion.goal[2]
        
        # In classical sequent calculus, right side can have multiple formulas
        # Here we simplify: premise should prove one of the disjuncts
        return (premise.context == conclusion.context and 
                (premise.goal == phi or premise.goal == psi))
    
    def _check_or_left(self, rule: SequentRule) -> bool:
        """Check ∨-Left: Γ, φ ⊢ χ; Γ, ψ ⊢ χ → Γ, φ ∨ ψ ⊢ χ."""
        if len(rule.premises) != 2:
            return False
        
        left_premise, right_premise = rule.premises
        conclusion = rule.conclusion
        
        # Find disjunction in conclusion context
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) == 3 and 
                ctx_formula[0] == 'or'):
                
                phi, psi = ctx_formula[1], ctx_formula[2]
                
                # Check premises
                expected_ctx = list(conclusion.context)
                expected_ctx.remove(ctx_formula)
                
                left_ctx = expected_ctx + [phi]
                right_ctx = expected_ctx + [psi]
                
                return (set(left_premise.context) == set(left_ctx) and
                        set(right_premise.context) == set(right_ctx) and
                        left_premise.goal == conclusion.goal and
                        right_premise.goal == conclusion.goal)
        
        return False
    
    def _check_implies_right(self, rule: SequentRule) -> bool:
        """Check →-Right: Γ, φ ⊢ ψ → Γ ⊢ φ → ψ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Check that conclusion goal is an implication
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'implies':
            return False
        
        phi, psi = conclusion.goal[1], conclusion.goal[2]
        
        # Check premise has φ in context and ψ as goal
        expected_ctx = list(conclusion.context) + [phi]
        
        return (set(premise.context) == set(expected_ctx) and
                premise.goal == psi)
    
    def _check_implies_left(self, rule: SequentRule) -> bool:
        """Check →-Left: Γ ⊢ φ; Γ, ψ ⊢ χ → Γ, φ → ψ ⊢ χ."""
        if len(rule.premises) != 2:
            return False
        
        left_premise, right_premise = rule.premises
        conclusion = rule.conclusion
        
        # Find implication in conclusion context
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) == 3 and 
                ctx_formula[0] == 'implies'):
                
                phi, psi = ctx_formula[1], ctx_formula[2]
                
                # Check premises
                base_ctx = list(conclusion.context)
                base_ctx.remove(ctx_formula)
                
                return (set(left_premise.context) == set(base_ctx) and
                        left_premise.goal == phi and
                        set(right_premise.context) == set(base_ctx + [psi]) and
                        right_premise.goal == conclusion.goal)
        
        return False
    
    def _check_not_right(self, rule: SequentRule) -> bool:
        """Check ¬-Right: Γ, φ ⊢ → Γ ⊢ ¬φ (assuming ⊥ as falsity)."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Check conclusion goal is negation
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'not':
            return False
        
        phi = conclusion.goal[1]
        
        # Premise should have φ in context and derive contradiction
        expected_ctx = list(conclusion.context) + [phi]
        
        return (set(premise.context) == set(expected_ctx) and
                premise.goal == False)  # Using False as ⊥
    
    def _check_not_left(self, rule: SequentRule) -> bool:
        """Check ¬-Left: Γ ⊢ φ → Γ, ¬φ ⊢ χ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Find negation in conclusion context
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) == 2 and 
                ctx_formula[0] == 'not'):
                
                phi = ctx_formula[1]
                
                # Check premise
                base_ctx = list(conclusion.context)
                base_ctx.remove(ctx_formula)
                
                return (set(premise.context) == set(base_ctx) and
                        premise.goal == phi)
        
        return False
    
    def _check_forall_right(self, rule: SequentRule, bindings: Environment) -> bool:
        """Check ∀-Right: Γ ⊢ φ[y/x] → Γ ⊢ ∀x.φ (y fresh)."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Check conclusion goal is universal quantification
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'forall':
            return False
        
        if len(conclusion.goal) < 3:
            return False
        
        quantified_var = conclusion.goal[1]
        quantified_body = conclusion.goal[2]
        
        # Get the fresh variable from bindings
        fresh_var = bindings.get('fresh_var')
        if fresh_var is None:
            return False
        
        # Check that premise has φ[y/x] as goal
        expected_goal = self._substitute_formula(quantified_body, quantified_var, fresh_var)
        
        return (premise.context == conclusion.context and
                premise.goal == expected_goal and
                self._is_fresh_variable(fresh_var, conclusion.context))
    
    def _check_forall_left(self, rule: SequentRule, bindings: Environment) -> bool:
        """Check ∀-Left: Γ, φ[t/x] ⊢ ψ → Γ, ∀x.φ ⊢ ψ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Find universal quantification in conclusion context
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) >= 3 and 
                ctx_formula[0] == 'forall'):
                
                quantified_var = ctx_formula[1]
                quantified_body = ctx_formula[2]
                
                # Get instantiation term from bindings
                inst_term = bindings.get('instantiation_term')
                if inst_term is None:
                    continue
                
                # Check that premise has φ[t/x] in context
                instantiated_formula = self._substitute_formula(quantified_body, quantified_var, inst_term)
                expected_ctx = list(conclusion.context)
                expected_ctx.remove(ctx_formula)
                expected_ctx.append(instantiated_formula)
                
                if (set(premise.context) == set(expected_ctx) and
                    premise.goal == conclusion.goal):
                    return True
        
        return False
    
    def _check_exists_right(self, rule: SequentRule, bindings: Environment) -> bool:
        """Check ∃-Right: Γ ⊢ φ[t/x] → Γ ⊢ ∃x.φ."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Check conclusion goal is existential quantification
        if not isinstance(conclusion.goal, list) or conclusion.goal[0] != 'exists':
            return False
        
        if len(conclusion.goal) < 3:
            return False
        
        quantified_var = conclusion.goal[1]
        quantified_body = conclusion.goal[2]
        
        # Get instantiation term from bindings
        witness_term = bindings.get('witness_term')
        if witness_term is None:
            return False
        
        # Check that premise has φ[t/x] as goal
        expected_goal = self._substitute_formula(quantified_body, quantified_var, witness_term)
        
        return (premise.context == conclusion.context and
                premise.goal == expected_goal)
    
    def _check_exists_left(self, rule: SequentRule, bindings: Environment) -> bool:
        """Check ∃-Left: Γ, φ[y/x] ⊢ ψ → Γ, ∃x.φ ⊢ ψ (y fresh)."""
        if len(rule.premises) != 1:
            return False
        
        premise = rule.premises[0]
        conclusion = rule.conclusion
        
        # Find existential quantification in conclusion context
        for ctx_formula in conclusion.context:
            if (isinstance(ctx_formula, list) and 
                len(ctx_formula) >= 3 and 
                ctx_formula[0] == 'exists'):
                
                quantified_var = ctx_formula[1]
                quantified_body = ctx_formula[2]
                
                # Get fresh variable from bindings
                fresh_var = bindings.get('fresh_var')
                if fresh_var is None:
                    continue
                
                # Check that premise has φ[y/x] in context with fresh variable
                instantiated_formula = self._substitute_formula(quantified_body, quantified_var, fresh_var)
                expected_ctx = list(conclusion.context)
                expected_ctx.remove(ctx_formula)
                expected_ctx.append(instantiated_formula)
                
                if (set(premise.context) == set(expected_ctx) and
                    premise.goal == conclusion.goal and
                    self._is_fresh_variable(fresh_var, conclusion.context)):
                    return True
        
        return False
    
    def _substitute_formula(self, formula: Formula, old_var: str, new_term: str) -> Formula:
        """Substitute old_var with new_term in formula."""
        if formula == old_var:
            return new_term
        elif isinstance(formula, list):
            return [self._substitute_formula(f, old_var, new_term) for f in formula]
        else:
            return formula
    
    def _is_fresh_variable(self, var: str, context: Tuple[Formula, ...]) -> bool:
        """Check if variable is fresh (doesn't occur in context)."""
        for formula in context:
            if self._occurs_in_formula(var, formula):
                return False
        return True
    
    def _occurs_in_formula(self, var: str, formula: Formula) -> bool:
        """Check if variable occurs in formula."""
        if formula == var:
            return True
        elif isinstance(formula, list):
            return any(self._occurs_in_formula(var, f) for f in formula)
        else:
            return False
    
    def _verify_conclusion(self, proof: ProofObject) -> bool:
        """Verify that the proof conclusion follows from the steps."""
        if not proof.steps:
            return False
        
        # The conclusion should match the final step's conclusion
        final_step = proof.steps[-1]
        return proof.conclusion == final_step.rule.conclusion


class ProofKernel:
    """
    Main proof kernel orchestrating proof construction and verification.
    
    The kernel maintains the invariant that all committed proof steps
    are deterministically checkable and witnessed with SHA hashes.
    """
    
    def __init__(self):
        self.checker = ProofChecker()
        self.current_proof: Optional[ProofObject] = None
        self.open_goals: List[Sequent] = []
        
        # Initialize with basic logical axioms
        self._initialize_axioms()
    
    def _initialize_axioms(self):
        """Initialize the kernel with basic logical axioms."""
        # Law of identity: φ → φ
        self.checker.add_axiom(['implies', 'φ', 'φ'])
        
        # Law of non-contradiction: ¬(φ ∧ ¬φ)  
        self.checker.add_axiom(['not', ['and', 'φ', ['not', 'φ']]])
        
        # Law of excluded middle: φ ∨ ¬φ
        self.checker.add_axiom(['or', 'φ', ['not', 'φ']])
    
    def start_proof(self, goal: Formula, assumptions: List[Formula] = None) -> ProofObject:
        """
        Start a new proof for the given goal.
        
        Args:
            goal: The formula to prove
            assumptions: Optional list of assumptions
            
        Returns:
            New proof object
        """
        if assumptions is None:
            assumptions = []
        
        self.current_proof = ProofObject()
        initial_sequent = Sequent(tuple(assumptions), goal)
        self.open_goals = [initial_sequent]
        
        logger.info(f"Started proof for: {initial_sequent}")
        return self.current_proof
    
    def apply_rule(self, rule: SequentRule, bindings: Environment = None) -> bool:
        """
        Apply a sequent rule to the current proof state.
        
        Args:
            rule: The sequent rule to apply
            bindings: Variable bindings for the rule
            
        Returns:
            True if rule application succeeded
        """
        if self.current_proof is None:
            logger.error("No active proof to apply rule to")
            return False
        
        if bindings is None:
            bindings = {}
        
        # Create proof step
        step = ProofStep(rule, bindings)
        
        # Check if step is valid
        if not self.checker.check_step(step):
            logger.error(f"Invalid rule application: {rule.name}")
            return False
        
        # Add step to current proof
        self.current_proof.add_step(step)
        
        # Update open goals
        self._update_open_goals(rule)
        
        logger.debug(f"Applied rule: {rule.name}, witness: {step.witness_hash}")
        return True
    
    def is_proof_complete(self) -> bool:
        """Check if the current proof is complete (no open goals)."""
        return len(self.open_goals) == 0
    
    def finalize_proof(self) -> Optional[ProofObject]:
        """
        Finalize the current proof and return the proof object.
        
        Returns:
            Complete proof object if valid, None otherwise
        """
        if self.current_proof is None:
            return None
        
        if not self.is_proof_complete():
            logger.warning("Cannot finalize incomplete proof")
            return None
        
        # Set conclusion from initial goal
        if self.current_proof.steps:
            initial_step = self.current_proof.steps[0]
            self.current_proof.conclusion = initial_step.rule.conclusion
        
        # Final verification
        if self.checker.check_proof(self.current_proof):
            logger.info("Proof finalized successfully")
            return self.current_proof
        else:
            logger.error("Proof verification failed")
            return None
    
    def _update_open_goals(self, rule: SequentRule):
        """Update open goals based on rule application."""
        # This is a simplified implementation
        # In a full implementation, this would track which goals were closed
        # and which new subgoals were opened
        
        if rule.name == SequentRuleType.AXIOM:
            # Axiom closes a goal if it matches
            if self.open_goals:
                self.open_goals.pop(0)
        elif len(rule.premises) > 0:
            # Rule with premises opens new subgoals
            if self.open_goals:
                self.open_goals.pop(0)
            self.open_goals.extend(rule.premises)


def create_axiom_rule(formula: Formula) -> SequentRule:
    """Create an axiom rule for the given formula."""
    sequent = Sequent((formula,), formula)
    return SequentRule(SequentRuleType.AXIOM, (), sequent)


def create_and_right_rule(context: List[Formula], phi: Formula, psi: Formula) -> SequentRule:
    """Create an ∧-Right rule."""
    ctx = tuple(context)
    left_premise = Sequent(ctx, phi)
    right_premise = Sequent(ctx, psi)
    conclusion = Sequent(ctx, ['and', phi, psi])
    
    return SequentRule(SequentRuleType.AND_R, (left_premise, right_premise), conclusion)


def create_implies_right_rule(context: List[Formula], phi: Formula, psi: Formula) -> SequentRule:
    """Create a →-Right rule."""
    ctx = tuple(context)
    premise = Sequent(ctx + (phi,), psi)
    conclusion = Sequent(ctx, ['implies', phi, psi])
    
    return SequentRule(SequentRuleType.IMPLIES_R, (premise,), conclusion)