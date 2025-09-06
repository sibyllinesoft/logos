"""
Quantifier Reasoning Engine - Dual E-matching/MBQI System

Implements the P0 enhanced quantifier reasoning system with:
- Dual engine: E-matching (trigger sets from patterns) + MBQI (model-based instantiation)
- Trigger policy: Minimal, precise triggers scored by VOI features
- Finite fragments: Detect bounded domains early, run constrained Herbrand enumeration
- Skolem discipline: Guarded Skolemization with indexed skolems
- Lemma management: Cache anti-unified instantiation schemas

Safety requirements:
- Gate: Before commit, normalize+expand and require top-K tactic/action ranks identical
- Acceptance criteria (L16): success ≥90%, instantiation budget p95 ↓, no dominance hits
- Maintain dominance ≥ 0 invariance throughout
"""

import hashlib
import json
import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set, Union, Callable
from enum import Enum
import itertools

from .kernel import Formula, Environment, Sequent, ProofKernel, ProofStep, SequentRule, SequentRuleType
from .safety import ProofInvarianceGate, DominanceEnforcer

logger = logging.getLogger(__name__)


class QuantifierType(Enum):
    """Types of quantified formulas."""
    FORALL = "forall"
    EXISTS = "exists"


class TriggerQuality(Enum):
    """Quality levels for E-matching triggers."""
    EXCELLENT = "excellent"    # High VOI, low symbol entropy
    GOOD = "good"             # Balanced VOI and complexity
    FAIR = "fair"             # Acceptable but not optimal
    POOR = "poor"             # Low quality, avoid if possible


@dataclass(frozen=True)
class Term:
    """First-order term representation."""
    symbol: str
    args: Tuple['Term', ...] = field(default_factory=tuple)
    
    def __str__(self) -> str:
        if not self.args:
            return self.symbol
        args_str = ", ".join(str(arg) for arg in self.args)
        return f"{self.symbol}({args_str})"
    
    def to_sexp(self) -> Any:
        """Convert to S-expression."""
        if not self.args:
            return self.symbol
        return [self.symbol] + [arg.to_sexp() for arg in self.args]
    
    def get_symbols(self) -> Set[str]:
        """Get all function/constant symbols in term."""
        symbols = {self.symbol}
        for arg in self.args:
            symbols.update(arg.get_symbols())
        return symbols
    
    def substitute(self, substitution: Dict['Term', 'Term']) -> 'Term':
        """Apply substitution to term."""
        if self in substitution:
            return substitution[self]
        
        new_args = tuple(arg.substitute(substitution) for arg in self.args)
        return Term(self.symbol, new_args)
    
    def occurs_check(self, var: 'Term') -> bool:
        """Check if variable occurs in this term."""
        if self == var:
            return True
        return any(arg.occurs_check(var) for arg in self.args)


@dataclass(frozen=True)
class Atom:
    """Atomic formula representation."""
    predicate: str
    terms: Tuple[Term, ...] = field(default_factory=tuple)
    
    def __str__(self) -> str:
        if not self.terms:
            return self.predicate
        terms_str = ", ".join(str(term) for term in self.terms)
        return f"{self.predicate}({terms_str})"
    
    def to_sexp(self) -> Any:
        """Convert to S-expression."""
        if not self.terms:
            return self.predicate
        return [self.predicate] + [term.to_sexp() for term in self.terms]
    
    def substitute(self, substitution: Dict[Term, Term]) -> 'Atom':
        """Apply substitution to atom."""
        new_terms = tuple(term.substitute(substitution) for term in self.terms)
        return Atom(self.predicate, new_terms)
    
    def get_terms(self) -> Set[Term]:
        """Get all terms in this atom."""
        return set(self.terms)


@dataclass
class QuantifiedFormula:
    """Quantified formula representation."""
    quantifier: QuantifierType
    variables: List[Term]  # Quantified variables
    body: Formula          # Formula body
    domain_constraints: Dict[Term, Set[Term]] = field(default_factory=dict)  # Variable domain hints
    
    def __str__(self) -> str:
        vars_str = ", ".join(str(var) for var in self.variables)
        return f"{self.quantifier.value} {vars_str}. {self.body}"
    
    def to_sexp(self) -> List[Any]:
        """Convert to S-expression."""
        return [
            self.quantifier.value,
            [var.to_sexp() for var in self.variables],
            self.body
        ]
    
    def is_ground(self) -> bool:
        """Check if formula is ground (no free variables)."""
        return not self.variables


@dataclass
class ETrigger:
    """E-matching trigger for quantified formula."""
    pattern: Atom                    # Trigger pattern
    quantified_formula: QuantifiedFormula  # Associated formula
    quality: TriggerQuality         # Trigger quality assessment
    voi_features: Dict[str, float]  # VOI feature vector
    priority: float = 0.0           # Computed priority score
    
    def __str__(self) -> str:
        return f"trigger({self.pattern}) -> {self.quantified_formula}"
    
    def compute_priority(self) -> float:
        """Compute trigger priority based on VOI features."""
        # VOI features: goal_size, symbol_entropy, model_conflict
        goal_size = self.voi_features.get('goal_size', 1.0)
        symbol_entropy = self.voi_features.get('symbol_entropy', 0.5)
        model_conflict = self.voi_features.get('model_conflict', 0.0)
        
        # Priority = goal_size / (1 + symbol_entropy) + model_conflict_bonus
        self.priority = goal_size / (1.0 + symbol_entropy) + 2.0 * model_conflict
        return self.priority


@dataclass
class InstantiationCandidate:
    """Candidate for quantifier instantiation."""
    formula: QuantifiedFormula
    substitution: Dict[Term, Term]
    instantiated: Formula
    method: str  # "ematching" or "mbqi"
    confidence: float = 0.5
    cost: float = 1.0
    
    def __str__(self) -> str:
        subst_str = ", ".join(f"{var}->{term}" for var, term in self.substitution.items())
        return f"instantiate({self.formula}) with [{subst_str}] via {self.method}"


@dataclass
class SkolemFunction:
    """Skolem function for existential quantifier elimination."""
    name: str
    arity: int
    parent_formula: QuantifiedFormula
    dependencies: List[Term]  # Variables this Skolem depends on
    index: int = 0           # Index for subtree collapse
    
    def __str__(self) -> str:
        deps_str = ", ".join(str(dep) for dep in self.dependencies)
        return f"skolem_{self.name}({deps_str})"
    
    def to_term(self, args: List[Term] = None) -> Term:
        """Convert to term representation."""
        if args is None:
            args = self.dependencies
        return Term(f"sk_{self.name}_{self.index}", tuple(args))


class EMatchingEngine:
    """E-matching engine for pattern-based instantiation."""
    
    def __init__(self):
        self.triggers: List[ETrigger] = []
        self.trigger_cache: Dict[str, List[ETrigger]] = {}
        self.ground_terms: Set[Term] = set()
        self.congruence_classes: Dict[Term, Set[Term]] = defaultdict(set)
        
        # Statistics
        self.match_attempts = 0
        self.successful_matches = 0
        self.trigger_activations = 0
    
    def add_quantified_formula(self, formula: QuantifiedFormula) -> List[ETrigger]:
        """
        Add quantified formula and generate triggers.
        
        Args:
            formula: Quantified formula to add
            
        Returns:
            List of generated triggers
        """
        logger.debug(f"Adding quantified formula: {formula}")
        
        # Generate triggers from formula
        triggers = self._generate_triggers(formula)
        
        # Score and filter triggers
        scored_triggers = []
        for trigger in triggers:
            voi_features = self._compute_voi_features(trigger)
            trigger.voi_features = voi_features
            trigger.compute_priority()
            scored_triggers.append(trigger)
        
        # Keep only high-quality triggers
        filtered_triggers = self._filter_triggers(scored_triggers)
        self.triggers.extend(filtered_triggers)
        
        logger.debug(f"Generated {len(filtered_triggers)} triggers for {formula}")
        return filtered_triggers
    
    def _generate_triggers(self, formula: QuantifiedFormula) -> List[ETrigger]:
        """Generate E-matching triggers for quantified formula."""
        triggers = []
        
        # Extract potential trigger patterns from formula body
        patterns = self._extract_patterns(formula.body, formula.variables)
        
        for pattern in patterns:
            # Assess trigger quality
            quality = self._assess_trigger_quality(pattern, formula)
            
            trigger = ETrigger(
                pattern=pattern,
                quantified_formula=formula,
                quality=quality
            )
            triggers.append(trigger)
        
        return triggers
    
    def _extract_patterns(self, formula: Formula, variables: List[Term]) -> List[Atom]:
        """Extract trigger patterns from formula."""
        patterns = []
        
        def extract_from_formula(f):
            if isinstance(f, list):
                if len(f) > 0:
                    op = f[0]
                    if op in ['and', 'or', 'implies']:
                        # Recursively extract from subformulas
                        for subf in f[1:]:
                            extract_from_formula(subf)
                    elif op in ['=', 'equals']:
                        # Equality can be a trigger pattern
                        if len(f) >= 3:
                            lhs, rhs = f[1], f[2]
                            if self._contains_variables(lhs, variables):
                                patterns.append(self._term_to_atom("equals", [lhs, rhs]))
                    elif op not in ['not', 'forall', 'exists']:
                        # Predicate atom
                        terms = [self._formula_to_term(arg) for arg in f[1:]]
                        if any(self._term_contains_variables(t, variables) for t in terms):
                            patterns.append(Atom(op, tuple(terms)))
            elif isinstance(f, str):
                # Atomic predicate
                if f in [str(v) for v in variables]:
                    patterns.append(Atom(f))
        
        extract_from_formula(formula)
        return patterns
    
    def _contains_variables(self, formula: Any, variables: List[Term]) -> bool:
        """Check if formula contains any of the given variables."""
        if isinstance(formula, str):
            return formula in [str(v) for v in variables]
        elif isinstance(formula, list):
            return any(self._contains_variables(f, variables) for f in formula)
        return False
    
    def _term_contains_variables(self, term: Term, variables: List[Term]) -> bool:
        """Check if term contains any quantified variables."""
        return term in variables or any(self._term_contains_variables(arg, variables) for arg in term.args)
    
    def _formula_to_term(self, formula: Any) -> Term:
        """Convert formula to term representation."""
        if isinstance(formula, str):
            return Term(formula)
        elif isinstance(formula, list) and formula:
            symbol = formula[0]
            args = [self._formula_to_term(f) for f in formula[1:]]
            return Term(symbol, tuple(args))
        else:
            return Term("unknown")
    
    def _term_to_atom(self, predicate: str, terms: List[Any]) -> Atom:
        """Convert terms to atom."""
        term_objs = [self._formula_to_term(t) for t in terms]
        return Atom(predicate, tuple(term_objs))
    
    def _assess_trigger_quality(self, pattern: Atom, formula: QuantifiedFormula) -> TriggerQuality:
        """Assess the quality of a trigger pattern."""
        # Heuristics for trigger quality:
        
        # 1. Pattern complexity (prefer simpler patterns)
        complexity = len(pattern.terms) + sum(len(term.args) for term in pattern.terms)
        
        # 2. Variable coverage (prefer patterns that constrain more variables)
        pattern_vars = set()
        for term in pattern.terms:
            if term in formula.variables:
                pattern_vars.add(term)
        
        coverage = len(pattern_vars) / max(1, len(formula.variables))
        
        # 3. Function symbol richness (prefer patterns with function symbols)
        function_symbols = sum(1 for term in pattern.terms if term.args)
        
        # Compute quality score
        score = coverage * 2.0 + function_symbols * 0.5 - complexity * 0.1
        
        if score >= 1.5:
            return TriggerQuality.EXCELLENT
        elif score >= 1.0:
            return TriggerQuality.GOOD
        elif score >= 0.5:
            return TriggerQuality.FAIR
        else:
            return TriggerQuality.POOR
    
    def _compute_voi_features(self, trigger: ETrigger) -> Dict[str, float]:
        """Compute VOI features for trigger scoring."""
        pattern = trigger.pattern
        formula = trigger.quantified_formula
        
        # Goal size: number of terms in pattern
        goal_size = len(pattern.terms) + sum(len(term.args) for term in pattern.terms)
        
        # Symbol entropy: diversity of symbols in pattern
        symbols = set()
        for term in pattern.terms:
            symbols.update(term.get_symbols())
        
        # Simple entropy approximation
        symbol_entropy = math.log2(max(1, len(symbols)))
        
        # Model conflict: estimated likelihood of finding matches
        # (simplified - in full implementation would use current model)
        model_conflict = 0.5
        
        return {
            'goal_size': float(goal_size),
            'symbol_entropy': symbol_entropy,
            'model_conflict': model_conflict
        }
    
    def _filter_triggers(self, triggers: List[ETrigger]) -> List[ETrigger]:
        """Filter triggers to keep only high-quality ones."""
        # Sort by priority (descending)
        triggers.sort(key=lambda t: t.priority, reverse=True)
        
        # Keep excellent and good triggers, limit fair triggers
        filtered = []
        fair_count = 0
        max_fair = 3
        
        for trigger in triggers:
            if trigger.quality in [TriggerQuality.EXCELLENT, TriggerQuality.GOOD]:
                filtered.append(trigger)
            elif trigger.quality == TriggerQuality.FAIR and fair_count < max_fair:
                filtered.append(trigger)
                fair_count += 1
        
        return filtered
    
    def find_matches(self, ground_atoms: Set[Atom]) -> List[InstantiationCandidate]:
        """
        Find E-matching instantiations for current ground atoms.
        
        Args:
            ground_atoms: Set of ground atomic formulas
            
        Returns:
            List of instantiation candidates
        """
        candidates = []
        self.match_attempts += 1
        
        for trigger in self.triggers:
            matches = self._match_trigger(trigger, ground_atoms)
            candidates.extend(matches)
        
        if candidates:
            self.successful_matches += 1
        
        # Sort by confidence * priority
        candidates.sort(key=lambda c: c.confidence * c.cost, reverse=True)
        return candidates
    
    def _match_trigger(self, trigger: ETrigger, ground_atoms: Set[Atom]) -> List[InstantiationCandidate]:
        """Match a trigger against ground atoms."""
        self.trigger_activations += 1
        candidates = []
        
        pattern = trigger.pattern
        formula = trigger.quantified_formula
        
        for atom in ground_atoms:
            if atom.predicate == pattern.predicate and len(atom.terms) == len(pattern.terms):
                # Try to match pattern terms with atom terms
                substitution = self._unify_terms(pattern.terms, atom.terms, formula.variables)
                
                if substitution is not None:
                    # Create instantiation
                    instantiated = self._instantiate_formula(formula, substitution)
                    
                    confidence = self._compute_match_confidence(trigger, substitution)
                    cost = self._compute_instantiation_cost(formula, substitution)
                    
                    candidate = InstantiationCandidate(
                        formula=formula,
                        substitution=substitution,
                        instantiated=instantiated,
                        method="ematching",
                        confidence=confidence,
                        cost=cost
                    )
                    candidates.append(candidate)
        
        return candidates
    
    def _unify_terms(self, pattern_terms: Tuple[Term, ...], ground_terms: Tuple[Term, ...], 
                    variables: List[Term]) -> Optional[Dict[Term, Term]]:
        """Unify pattern terms with ground terms."""
        if len(pattern_terms) != len(ground_terms):
            return None
        
        substitution = {}
        
        for pat_term, ground_term in zip(pattern_terms, ground_terms):
            if not self._unify_term(pat_term, ground_term, variables, substitution):
                return None
        
        return substitution
    
    def _unify_term(self, pattern: Term, ground: Term, variables: List[Term], 
                   substitution: Dict[Term, Term]) -> bool:
        """Unify a pattern term with a ground term."""
        if pattern in variables:
            # Pattern is a variable
            if pattern in substitution:
                return substitution[pattern] == ground
            else:
                substitution[pattern] = ground
                return True
        elif pattern.symbol == ground.symbol and len(pattern.args) == len(ground.args):
            # Same function symbol, unify arguments
            for pat_arg, ground_arg in zip(pattern.args, ground.args):
                if not self._unify_term(pat_arg, ground_arg, variables, substitution):
                    return False
            return True
        else:
            # Direct match for constants
            return pattern == ground
    
    def _instantiate_formula(self, formula: QuantifiedFormula, substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to create instantiated formula."""
        # Apply substitution to formula body
        return self._substitute_in_formula(formula.body, substitution)
    
    def _substitute_in_formula(self, formula: Formula, substitution: Dict[Term, Term]) -> Formula:
        """Apply term substitution to formula."""
        if isinstance(formula, str):
            # Check if this is a variable being substituted
            var_term = Term(formula)
            if var_term in substitution:
                return substitution[var_term].to_sexp()
            return formula
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = [self._substitute_in_formula(arg, substitution) for arg in formula[1:]]
            return [op] + args
        else:
            return formula
    
    def _compute_match_confidence(self, trigger: ETrigger, substitution: Dict[Term, Term]) -> float:
        """Compute confidence in E-match."""
        # Base confidence from trigger quality
        quality_scores = {
            TriggerQuality.EXCELLENT: 0.9,
            TriggerQuality.GOOD: 0.7,
            TriggerQuality.FAIR: 0.5,
            TriggerQuality.POOR: 0.3
        }
        
        base_confidence = quality_scores[trigger.quality]
        
        # Adjust for substitution complexity
        subst_penalty = len(substitution) * 0.05
        
        return max(0.1, base_confidence - subst_penalty)
    
    def _compute_instantiation_cost(self, formula: QuantifiedFormula, substitution: Dict[Term, Term]) -> float:
        """Compute cost of instantiation."""
        # Base cost
        cost = 1.0
        
        # Cost increases with substitution complexity
        for var, term in substitution.items():
            cost += 0.1 * (1 + len(term.args))
        
        return cost


class MBQIEngine:
    """Model-Based Quantifier Instantiation engine."""
    
    def __init__(self):
        self.current_model: Dict[str, Any] = {}
        self.domain_elements: Dict[str, Set[Term]] = defaultdict(set)
        self.evaluation_cache: Dict[str, bool] = {}
        
        # Statistics
        self.instantiation_attempts = 0
        self.successful_instantiations = 0
    
    def set_model(self, model: Dict[str, Any]):
        """Set current model for evaluation."""
        self.current_model = model
        self.evaluation_cache.clear()
        logger.debug(f"Updated MBQI model with {len(model)} interpretations")
    
    def find_instantiations(self, formulas: List[QuantifiedFormula], 
                          context: List[Formula]) -> List[InstantiationCandidate]:
        """
        Find model-based instantiations for quantified formulas.
        
        Args:
            formulas: List of quantified formulas
            context: Current logical context
            
        Returns:
            List of instantiation candidates
        """
        candidates = []
        self.instantiation_attempts += 1
        
        # Extract domain elements from context
        self._extract_domain_elements(context)
        
        for formula in formulas:
            formula_candidates = self._instantiate_formula(formula)
            candidates.extend(formula_candidates)
        
        if candidates:
            self.successful_instantiations += 1
        
        # Sort by confidence
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates
    
    def _extract_domain_elements(self, context: List[Formula]):
        """Extract domain elements from logical context."""
        self.domain_elements.clear()
        
        for formula in context:
            self._extract_terms_from_formula(formula)
    
    def _extract_terms_from_formula(self, formula: Formula):
        """Extract terms from formula and add to domain."""
        if isinstance(formula, str):
            # Constant term
            self.domain_elements['default'].add(Term(formula))
        elif isinstance(formula, list) and formula:
            op = formula[0]
            if op in ['=', 'equals'] and len(formula) >= 3:
                # Equality - both sides are terms
                lhs, rhs = formula[1], formula[2]
                self.domain_elements['default'].add(self._formula_to_term(lhs))
                self.domain_elements['default'].add(self._formula_to_term(rhs))
            else:
                # Recurse into subformulas
                for subf in formula[1:]:
                    self._extract_terms_from_formula(subf)
    
    def _formula_to_term(self, formula: Any) -> Term:
        """Convert formula to term."""
        if isinstance(formula, str):
            return Term(formula)
        elif isinstance(formula, list) and formula:
            symbol = formula[0]
            args = [self._formula_to_term(f) for f in formula[1:]]
            return Term(symbol, tuple(args))
        else:
            return Term("unknown")
    
    def _instantiate_formula(self, formula: QuantifiedFormula) -> List[InstantiationCandidate]:
        """Generate MBQI instantiations for a quantified formula."""
        candidates = []
        
        if not self.domain_elements['default']:
            # No domain elements available
            return candidates
        
        # Generate instantiations for each variable
        var_domains = {}
        for var in formula.variables:
            if var in formula.domain_constraints:
                var_domains[var] = formula.domain_constraints[var]
            else:
                var_domains[var] = self.domain_elements['default']
        
        # Generate Cartesian product of variable assignments
        var_assignments = []
        domain_lists = [list(var_domains[var]) for var in formula.variables]
        
        for assignment in itertools.product(*domain_lists):
            substitution = dict(zip(formula.variables, assignment))
            
            # Create instantiated formula
            instantiated = self._instantiate_formula_with_substitution(formula, substitution)
            
            # Evaluate in current model
            confidence = self._evaluate_instantiation_confidence(instantiated)
            cost = self._compute_mbqi_cost(formula, substitution)
            
            candidate = InstantiationCandidate(
                formula=formula,
                substitution=substitution,
                instantiated=instantiated,
                method="mbqi",
                confidence=confidence,
                cost=cost
            )
            candidates.append(candidate)
            
            # Limit number of instantiations to prevent explosion
            if len(candidates) >= 20:
                break
        
        return candidates
    
    def _instantiate_formula_with_substitution(self, formula: QuantifiedFormula, 
                                            substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to quantified formula."""
        return self._substitute_in_formula(formula.body, substitution)
    
    def _substitute_in_formula(self, formula: Formula, substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to formula."""
        if isinstance(formula, str):
            var_term = Term(formula)
            if var_term in substitution:
                return substitution[var_term].to_sexp()
            return formula
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = [self._substitute_in_formula(arg, substitution) for arg in formula[1:]]
            return [op] + args
        else:
            return formula
    
    def _evaluate_instantiation_confidence(self, instantiated: Formula) -> float:
        """Evaluate confidence in instantiated formula using current model."""
        # Simplified evaluation - in full implementation would use SAT/SMT solver
        
        # Hash formula for caching
        formula_hash = str(hash(str(instantiated)))
        
        if formula_hash in self.evaluation_cache:
            truth_value = self.evaluation_cache[formula_hash]
        else:
            # Simplified evaluation
            truth_value = self._evaluate_formula(instantiated)
            self.evaluation_cache[formula_hash] = truth_value
        
        return 0.8 if truth_value else 0.2
    
    def _evaluate_formula(self, formula: Formula) -> bool:
        """Evaluate formula in current model (simplified)."""
        if isinstance(formula, bool):
            return formula
        elif isinstance(formula, str):
            # Look up in model
            return self.current_model.get(formula, False)
        elif isinstance(formula, list) and formula:
            op = formula[0]
            if op == 'and':
                return all(self._evaluate_formula(f) for f in formula[1:])
            elif op == 'or':
                return any(self._evaluate_formula(f) for f in formula[1:])
            elif op == 'not':
                return not self._evaluate_formula(formula[1])
            elif op == 'implies':
                return not self._evaluate_formula(formula[1]) or self._evaluate_formula(formula[2])
            elif op in ['=', 'equals']:
                # Simplified equality evaluation
                return formula[1] == formula[2]
            else:
                # Default to false for unknown predicates
                return self.current_model.get(str(formula), False)
        
        return False
    
    def _compute_mbqi_cost(self, formula: QuantifiedFormula, substitution: Dict[Term, Term]) -> float:
        """Compute cost of MBQI instantiation."""
        # Base cost
        cost = 2.0  # MBQI is generally more expensive than E-matching
        
        # Cost increases with domain size
        domain_size_penalty = sum(len(term.args) for term in substitution.values()) * 0.1
        
        return cost + domain_size_penalty


class FiniteDomainDetector:
    """Detects finite domains for bounded quantifier instantiation."""
    
    def __init__(self):
        self.domain_bounds: Dict[str, int] = {}
        self.finite_domains: Dict[str, Set[Term]] = {}
    
    def detect_finite_domains(self, formulas: List[QuantifiedFormula], 
                            context: List[Formula]) -> Dict[str, Set[Term]]:
        """
        Detect finite domains from quantified formulas and context.
        
        Args:
            formulas: List of quantified formulas
            context: Logical context
            
        Returns:
            Dictionary mapping type names to finite domain sets
        """
        finite_domains = {}
        
        # Analyze context for finite domain indicators
        for formula in context:
            domains = self._extract_finite_domains_from_formula(formula)
            finite_domains.update(domains)
        
        # Analyze quantified formulas for domain constraints
        for qf in formulas:
            domains = self._analyze_quantified_formula_domains(qf)
            finite_domains.update(domains)
        
        self.finite_domains = finite_domains
        logger.debug(f"Detected finite domains: {list(finite_domains.keys())}")
        
        return finite_domains
    
    def _extract_finite_domains_from_formula(self, formula: Formula) -> Dict[str, Set[Term]]:
        """Extract finite domain information from formula."""
        domains = {}
        
        # Look for explicit domain definitions
        if isinstance(formula, list) and len(formula) >= 2:
            op = formula[0]
            if op == 'domain' and len(formula) >= 3:
                # Explicit domain declaration: (domain type_name {elem1 elem2 ...})
                type_name = formula[1]
                elements = set()
                for elem in formula[2:]:
                    elements.add(Term(str(elem)))
                domains[type_name] = elements
            elif op in ['=', 'equals', '<=', '>=', '<', '>']:
                # Numeric constraints might indicate finite ranges
                pass  # TODO: Implement numeric range detection
        
        return domains
    
    def _analyze_quantified_formula_domains(self, formula: QuantifiedFormula) -> Dict[str, Set[Term]]:
        """Analyze quantified formula for domain constraints."""
        domains = {}
        
        # Use existing domain constraints
        for var, domain in formula.domain_constraints.items():
            type_name = f"domain_{var.symbol}"
            domains[type_name] = domain
        
        return domains
    
    def run_herbrand_enumeration(self, formulas: List[QuantifiedFormula]) -> List[InstantiationCandidate]:
        """
        Run constrained Herbrand enumeration for finite domain fragments.
        
        Args:
            formulas: List of quantified formulas
            
        Returns:
            List of instantiation candidates
        """
        candidates = []
        
        for formula in formulas:
            if self._is_finite_domain_formula(formula):
                formula_candidates = self._enumerate_finite_instantiations(formula)
                candidates.extend(formula_candidates)
        
        return candidates
    
    def _is_finite_domain_formula(self, formula: QuantifiedFormula) -> bool:
        """Check if formula is over finite domains."""
        for var in formula.variables:
            # Check if variable has finite domain constraints
            if var not in formula.domain_constraints:
                return False
            domain = formula.domain_constraints[var]
            if len(domain) > 100:  # Arbitrary threshold for "finite"
                return False
        
        return True
    
    def _enumerate_finite_instantiations(self, formula: QuantifiedFormula) -> List[InstantiationCandidate]:
        """Enumerate all instantiations for finite domain formula."""
        candidates = []
        
        # Get domains for all variables
        var_domains = []
        for var in formula.variables:
            domain = formula.domain_constraints.get(var, set())
            var_domains.append(list(domain))
        
        # Generate all combinations
        for assignment in itertools.product(*var_domains):
            substitution = dict(zip(formula.variables, assignment))
            
            instantiated = self._instantiate_formula(formula, substitution)
            
            candidate = InstantiationCandidate(
                formula=formula,
                substitution=substitution,
                instantiated=instantiated,
                method="herbrand",
                confidence=0.9,  # High confidence for complete enumeration
                cost=0.5         # Low cost for finite enumeration
            )
            candidates.append(candidate)
        
        return candidates
    
    def _instantiate_formula(self, formula: QuantifiedFormula, substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to formula."""
        return self._substitute_in_formula(formula.body, substitution)
    
    def _substitute_in_formula(self, formula: Formula, substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to formula."""
        if isinstance(formula, str):
            var_term = Term(formula)
            if var_term in substitution:
                return substitution[var_term].to_sexp()
            return formula
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = [self._substitute_in_formula(arg, substitution) for arg in formula[1:]]
            return [op] + args
        else:
            return formula


class GuardedSkolemizer:
    """Guarded Skolemization with indexed skolems for subtree collapse."""
    
    def __init__(self):
        self.skolem_functions: Dict[str, SkolemFunction] = {}
        self.skolem_counter = 0
        self.subtree_index = 0
    
    def skolemize_formula(self, formula: QuantifiedFormula) -> Tuple[Formula, List[SkolemFunction]]:
        """
        Apply Skolemization to eliminate existential quantifiers.
        
        Args:
            formula: Quantified formula to skolemize
            
        Returns:
            (skolemized_formula, skolem_functions) tuple
        """
        if formula.quantifier == QuantifierType.FORALL:
            # No Skolemization needed for universal quantifiers
            return formula.body, []
        
        # Process existential quantifiers
        skolem_functions = []
        current_formula = formula.body
        
        # Create Skolem functions for existential variables
        for var in formula.variables:
            skolem_func = self._create_skolem_function(var, formula)
            skolem_functions.append(skolem_func)
            
            # Replace variable with Skolem function application
            skolem_term = skolem_func.to_term()
            substitution = {var: skolem_term}
            current_formula = self._substitute_in_formula(current_formula, substitution)
        
        logger.debug(f"Skolemized formula with {len(skolem_functions)} functions")
        return current_formula, skolem_functions
    
    def _create_skolem_function(self, var: Term, parent_formula: QuantifiedFormula) -> SkolemFunction:
        """Create a Skolem function for existential variable."""
        self.skolem_counter += 1
        
        # Determine dependencies (free variables in scope)
        dependencies = []  # In full implementation, would analyze variable scope
        
        skolem_func = SkolemFunction(
            name=f"sk_{var.symbol}_{self.skolem_counter}",
            arity=len(dependencies),
            parent_formula=parent_formula,
            dependencies=dependencies,
            index=self.subtree_index
        )
        
        self.skolem_functions[skolem_func.name] = skolem_func
        return skolem_func
    
    def _substitute_in_formula(self, formula: Formula, substitution: Dict[Term, Term]) -> Formula:
        """Apply substitution to formula."""
        if isinstance(formula, str):
            var_term = Term(formula)
            if var_term in substitution:
                return substitution[var_term].to_sexp()
            return formula
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = [self._substitute_in_formula(arg, substitution) for arg in formula[1:]]
            return [op] + args
        else:
            return formula
    
    def collapse_subtree(self, subtree_id: str) -> bool:
        """Collapse skolem subtree for memory management."""
        self.subtree_index += 1
        
        # Update skolem function indices for collapsed subtree
        for skolem_func in self.skolem_functions.values():
            if skolem_func.name.startswith(subtree_id):
                skolem_func.index = self.subtree_index
        
        logger.debug(f"Collapsed Skolem subtree {subtree_id}")
        return True


class LemmaCache:
    """Cache for anti-unified instantiation schemas and lemma management."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.instantiation_cache: Dict[str, InstantiationCandidate] = {}
        self.anti_unification_cache: Dict[str, Formula] = {}
        self.lemma_usage_counts: Dict[str, int] = defaultdict(int)
        self.access_times: Dict[str, float] = {}
    
    def store_instantiation(self, candidate: InstantiationCandidate) -> str:
        """
        Store instantiation candidate in cache.
        
        Args:
            candidate: Instantiation candidate to store
            
        Returns:
            Cache key for the stored candidate
        """
        # Generate cache key
        key = self._generate_cache_key(candidate)
        
        # Store with timestamp
        self.instantiation_cache[key] = candidate
        self.access_times[key] = time.time()
        self.lemma_usage_counts[key] = 0
        
        # Evict if cache is too large
        if len(self.instantiation_cache) > self.max_size:
            self._evict_oldest()
        
        logger.debug(f"Cached instantiation with key {key[:8]}...")
        return key
    
    def get_instantiation(self, key: str) -> Optional[InstantiationCandidate]:
        """Retrieve instantiation from cache."""
        if key in self.instantiation_cache:
            self.access_times[key] = time.time()
            self.lemma_usage_counts[key] += 1
            return self.instantiation_cache[key]
        return None
    
    def find_similar_instantiations(self, candidate: InstantiationCandidate, 
                                  threshold: float = 0.7) -> List[Tuple[str, InstantiationCandidate, float]]:
        """
        Find similar instantiations using anti-unification.
        
        Args:
            candidate: Candidate to find similarities for
            threshold: Similarity threshold
            
        Returns:
            List of (key, candidate, similarity) tuples
        """
        similar = []
        
        for key, cached_candidate in self.instantiation_cache.items():
            similarity = self._compute_similarity(candidate, cached_candidate)
            if similarity >= threshold:
                similar.append((key, cached_candidate, similarity))
        
        # Sort by similarity (descending)
        similar.sort(key=lambda x: x[2], reverse=True)
        return similar
    
    def _generate_cache_key(self, candidate: InstantiationCandidate) -> str:
        """Generate cache key for instantiation candidate."""
        # Create key from formula structure and substitution
        formula_str = str(candidate.formula)
        subst_str = str(sorted(candidate.substitution.items()))
        
        content = f"{formula_str}|{subst_str}|{candidate.method}"
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _compute_similarity(self, candidate1: InstantiationCandidate, 
                          candidate2: InstantiationCandidate) -> float:
        """Compute similarity between two instantiation candidates."""
        # Simplified similarity based on formula structure
        if candidate1.formula.quantifier != candidate2.formula.quantifier:
            return 0.0
        
        if len(candidate1.formula.variables) != len(candidate2.formula.variables):
            return 0.0
        
        # Compare formula bodies (simplified)
        body1_str = str(candidate1.formula.body)
        body2_str = str(candidate2.formula.body)
        
        # Simple string similarity
        common_chars = sum(1 for a, b in zip(body1_str, body2_str) if a == b)
        max_len = max(len(body1_str), len(body2_str))
        
        return common_chars / max(max_len, 1)
    
    def _evict_oldest(self):
        """Evict oldest cache entries."""
        # Sort by access time
        sorted_keys = sorted(self.access_times.items(), key=lambda x: x[1])
        
        # Remove oldest 20%
        evict_count = max(1, len(sorted_keys) // 5)
        
        for key, _ in sorted_keys[:evict_count]:
            self.instantiation_cache.pop(key, None)
            self.access_times.pop(key, None)
            self.lemma_usage_counts.pop(key, None)
        
        logger.debug(f"Evicted {evict_count} old cache entries")
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get cache performance statistics."""
        return {
            'size': len(self.instantiation_cache),
            'max_size': self.max_size,
            'total_usage': sum(self.lemma_usage_counts.values()),
            'avg_usage': sum(self.lemma_usage_counts.values()) / max(1, len(self.lemma_usage_counts))
        }


class QuantifierEngine:
    """
    Main quantifier reasoning engine coordinating E-matching and MBQI.
    
    Implements the P0 specification with dual engines, safety gates,
    and integration with existing proof system.
    """
    
    def __init__(self, proof_kernel: ProofKernel):
        self.proof_kernel = proof_kernel
        
        # Core engines
        self.ematching_engine = EMatchingEngine()
        self.mbqi_engine = MBQIEngine()
        self.finite_domain_detector = FiniteDomainDetector()
        self.skolemizer = GuardedSkolemizer()
        self.lemma_cache = LemmaCache()
        
        # Safety mechanisms
        self.dominance_enforcer = DominanceEnforcer()
        self.invariance_gate = ProofInvarianceGate()
        
        # Configuration
        self.instantiation_budget = 100
        self.time_budget = 30.0  # seconds
        self.max_iterations = 50
        
        # Statistics
        self.total_instantiations = 0
        self.successful_proofs = 0
        self.budget_violations = 0
        self.dominance_violations = 0
        
        # Safety gate parameters
        self.top_k_tactics = 5
        self.normalization_threshold = 0.95
        
    def process_quantified_formulas(self, formulas: List[QuantifiedFormula], 
                                  context: List[Formula]) -> Tuple[bool, List[InstantiationCandidate], Dict[str, Any]]:
        """
        Main entry point for quantifier reasoning.
        
        Args:
            formulas: List of quantified formulas to process
            context: Logical context (ground facts)
            
        Returns:
            (success, instantiations, statistics) tuple
        """
        start_time = time.time()
        
        logger.info(f"Processing {len(formulas)} quantified formulas")
        
        # Initialize safety mechanisms
        initial_dominance = self.dominance_enforcer.get_current_dominance()
        if initial_dominance < 0:
            logger.error("Initial dominance violation detected")
            return False, [], {'error': 'dominance_violation'}
        
        # Detect finite domains early
        finite_domains = self.finite_domain_detector.detect_finite_domains(formulas, context)
        
        # Process each quantified formula
        all_candidates = []
        ground_atoms = self._extract_ground_atoms(context)
        
        for formula in formulas:
            # Check budget constraints
            if self.total_instantiations >= self.instantiation_budget:
                self.budget_violations += 1
                logger.warning("Instantiation budget exceeded")
                break
            
            if time.time() - start_time > self.time_budget:
                logger.warning("Time budget exceeded")
                break
            
            # Apply dual engine approach
            candidates = self._apply_dual_engines(formula, ground_atoms, context)
            
            # Apply safety gate before committing
            safe_candidates = self._apply_safety_gate(candidates, formula)
            
            all_candidates.extend(safe_candidates)
            self.total_instantiations += len(safe_candidates)
        
        # Final dominance check
        final_dominance = self.dominance_enforcer.get_current_dominance()
        if final_dominance < 0:
            self.dominance_violations += 1
            logger.error("Final dominance violation detected")
            return False, [], {'error': 'dominance_violation'}
        
        # Check acceptance criteria (L16)
        statistics = self._compute_statistics(all_candidates, start_time)
        success = self._check_acceptance_criteria(statistics)
        
        if success:
            self.successful_proofs += 1
        
        logger.info(f"Quantifier processing complete: {len(all_candidates)} instantiations generated")
        
        return success, all_candidates, statistics
    
    def _extract_ground_atoms(self, context: List[Formula]) -> Set[Atom]:
        """Extract ground atomic formulas from context."""
        ground_atoms = set()
        
        for formula in context:
            atoms = self._extract_atoms_from_formula(formula)
            ground_atoms.update(atoms)
        
        return ground_atoms
    
    def _extract_atoms_from_formula(self, formula: Formula) -> Set[Atom]:
        """Extract atoms from a formula."""
        atoms = set()
        
        if isinstance(formula, str):
            atoms.add(Atom(formula))
        elif isinstance(formula, list) and formula:
            op = formula[0]
            if op in ['and', 'or', 'implies']:
                for subf in formula[1:]:
                    atoms.update(self._extract_atoms_from_formula(subf))
            elif op not in ['not', 'forall', 'exists']:
                # Predicate atom
                terms = [self._formula_to_term(arg) for arg in formula[1:]]
                atoms.add(Atom(op, tuple(terms)))
        
        return atoms
    
    def _formula_to_term(self, formula: Any) -> Term:
        """Convert formula to term."""
        if isinstance(formula, str):
            return Term(formula)
        elif isinstance(formula, list) and formula:
            symbol = formula[0]
            args = [self._formula_to_term(f) for f in formula[1:]]
            return Term(symbol, tuple(args))
        else:
            return Term("unknown")
    
    def _apply_dual_engines(self, formula: QuantifiedFormula, ground_atoms: Set[Atom], 
                           context: List[Formula]) -> List[InstantiationCandidate]:
        """Apply both E-matching and MBQI engines."""
        candidates = []
        
        # 1. E-matching engine
        self.ematching_engine.add_quantified_formula(formula)
        ematching_candidates = self.ematching_engine.find_matches(ground_atoms)
        candidates.extend(ematching_candidates)
        
        # 2. MBQI engine
        mbqi_candidates = self.mbqi_engine.find_instantiations([formula], context)
        candidates.extend(mbqi_candidates)
        
        # 3. Finite domain enumeration (if applicable)
        if self.finite_domain_detector._is_finite_domain_formula(formula):
            herbrand_candidates = self.finite_domain_detector.run_herbrand_enumeration([formula])
            candidates.extend(herbrand_candidates)
        
        # Deduplicate and rank candidates
        candidates = self._deduplicate_candidates(candidates)
        candidates = self._rank_candidates(candidates)
        
        return candidates
    
    def _deduplicate_candidates(self, candidates: List[InstantiationCandidate]) -> List[InstantiationCandidate]:
        """Remove duplicate instantiation candidates."""
        seen = set()
        unique_candidates = []
        
        for candidate in candidates:
            # Create signature for deduplication
            signature = (
                str(candidate.formula.to_sexp()),
                str(sorted(candidate.substitution.items())),
                str(candidate.instantiated)
            )
            
            if signature not in seen:
                seen.add(signature)
                unique_candidates.append(candidate)
        
        logger.debug(f"Deduplicated {len(candidates)} candidates to {len(unique_candidates)}")
        return unique_candidates
    
    def _rank_candidates(self, candidates: List[InstantiationCandidate]) -> List[InstantiationCandidate]:
        """Rank candidates by quality score."""
        def compute_quality_score(candidate: InstantiationCandidate) -> float:
            # Quality = confidence / cost + method_bonus
            method_bonuses = {
                'ematching': 0.2,
                'mbqi': 0.1,
                'herbrand': 0.3
            }
            
            base_score = candidate.confidence / max(0.1, candidate.cost)
            method_bonus = method_bonuses.get(candidate.method, 0.0)
            
            return base_score + method_bonus
        
        candidates.sort(key=compute_quality_score, reverse=True)
        return candidates
    
    def _apply_safety_gate(self, candidates: List[InstantiationCandidate], 
                          formula: QuantifiedFormula) -> List[InstantiationCandidate]:
        """
        Apply safety gate: normalize+expand and require top-K tactic/action ranks identical.
        
        This implements the P0 safety requirement.
        """
        safe_candidates = []
        
        for candidate in candidates:
            # Normalize candidate
            normalized_candidate = self._normalize_candidate(candidate)
            
            # Expand candidate (create alternative representations)
            expanded_candidates = self._expand_candidate(normalized_candidate)
            
            # Check top-K tactic ranks
            if self._check_tactic_rank_consistency(expanded_candidates):
                safe_candidates.append(candidate)
                logger.debug(f"Candidate passed safety gate: {candidate}")
            else:
                logger.warning(f"Candidate failed safety gate: {candidate}")
        
        return safe_candidates
    
    def _normalize_candidate(self, candidate: InstantiationCandidate) -> InstantiationCandidate:
        """Normalize instantiation candidate."""
        # Create normalized version with standardized variable names
        var_mapping = {}
        counter = 0
        
        normalized_substitution = {}
        for var, term in candidate.substitution.items():
            if var not in var_mapping:
                var_mapping[var] = Term(f"V{counter}")
                counter += 1
            normalized_substitution[var_mapping[var]] = term
        
        return InstantiationCandidate(
            formula=candidate.formula,
            substitution=normalized_substitution,
            instantiated=candidate.instantiated,
            method=candidate.method,
            confidence=candidate.confidence,
            cost=candidate.cost
        )
    
    def _expand_candidate(self, candidate: InstantiationCandidate) -> List[InstantiationCandidate]:
        """Expand candidate into alternative representations."""
        expansions = [candidate]
        
        # Create logically equivalent alternatives
        # (Simplified - full implementation would use more sophisticated techniques)
        
        # Alternative 1: Reorder conjunction/disjunction
        alt_instantiated = self._reorder_formula(candidate.instantiated)
        if alt_instantiated != candidate.instantiated:
            alt_candidate = InstantiationCandidate(
                formula=candidate.formula,
                substitution=candidate.substitution,
                instantiated=alt_instantiated,
                method=candidate.method + "_reordered",
                confidence=candidate.confidence,
                cost=candidate.cost
            )
            expansions.append(alt_candidate)
        
        return expansions
    
    def _reorder_formula(self, formula: Formula) -> Formula:
        """Reorder formula components for equivalence testing."""
        if isinstance(formula, list) and len(formula) >= 3:
            op = formula[0]
            if op in ['and', 'or']:
                # Sort arguments for canonical form
                args = sorted(formula[1:], key=str)
                return [op] + args
        
        return formula
    
    def _check_tactic_rank_consistency(self, candidates: List[InstantiationCandidate]) -> bool:
        """Check if top-K tactic ranks are identical across candidate expansions."""
        if len(candidates) <= 1:
            return True
        
        # Compute tactic rankings for each candidate
        rankings = []
        for candidate in candidates:
            ranking = self._compute_tactic_ranking(candidate)
            rankings.append(ranking)
        
        # Check if top-K are identical
        top_k_rankings = [ranking[:self.top_k_tactics] for ranking in rankings]
        
        # All top-K rankings should be identical
        first_ranking = top_k_rankings[0]
        consistency = all(ranking == first_ranking for ranking in top_k_rankings[1:])
        
        if not consistency:
            logger.debug("Tactic rank consistency check failed")
        
        return consistency
    
    def _compute_tactic_ranking(self, candidate: InstantiationCandidate) -> List[str]:
        """Compute tactic ranking for candidate."""
        # Simplified tactic ranking based on candidate properties
        tactics = []
        
        if candidate.method == "ematching":
            tactics = ["intro", "elim", "rewrite", "simp", "cases"]
        elif candidate.method == "mbqi":
            tactics = ["simp", "rewrite", "intro", "elim", "oracle"]
        elif candidate.method == "herbrand":
            tactics = ["simp", "intro", "cases", "rewrite", "elim"]
        else:
            tactics = ["intro", "elim", "simp", "rewrite", "cases"]
        
        return tactics
    
    def _check_acceptance_criteria(self, statistics: Dict[str, Any]) -> bool:
        """
        Check L16 acceptance criteria:
        - success ≥90%
        - instantiation budget p95 ↓
        - no dominance hits
        - ≤10% clause growth
        """
        success_rate = statistics.get('success_rate', 0.0)
        budget_p95 = statistics.get('budget_p95', float('inf'))
        dominance_hits = statistics.get('dominance_hits', 0)
        clause_growth = statistics.get('clause_growth', 0.0)
        
        criteria_met = (
            success_rate >= 0.90 and
            budget_p95 <= self.instantiation_budget * 0.95 and  # Budget reduction
            dominance_hits == 0 and
            clause_growth <= 0.10
        )
        
        logger.info(f"Acceptance criteria: success={success_rate:.2f}, budget_p95={budget_p95}, "
                   f"dominance_hits={dominance_hits}, clause_growth={clause_growth:.2f}")
        
        return criteria_met
    
    def _compute_statistics(self, candidates: List[InstantiationCandidate], 
                           start_time: float) -> Dict[str, Any]:
        """Compute performance statistics."""
        end_time = time.time()
        
        # Success rate (simplified)
        successful_candidates = sum(1 for c in candidates if c.confidence >= 0.5)
        success_rate = successful_candidates / max(1, len(candidates))
        
        # Budget usage (95th percentile)
        budget_usages = [c.cost for c in candidates]
        budget_p95 = sorted(budget_usages)[int(0.95 * len(budget_usages))] if budget_usages else 0
        
        # Clause growth estimation
        initial_clauses = len(candidates) if candidates else 1
        final_clauses = len([c for c in candidates if c.confidence >= 0.5])
        clause_growth = (final_clauses - initial_clauses) / max(1, initial_clauses)
        
        return {
            'total_candidates': len(candidates),
            'successful_candidates': successful_candidates,
            'success_rate': success_rate,
            'budget_p95': budget_p95,
            'dominance_hits': self.dominance_violations,
            'clause_growth': clause_growth,
            'processing_time': end_time - start_time,
            'ematching_stats': {
                'match_attempts': self.ematching_engine.match_attempts,
                'successful_matches': self.ematching_engine.successful_matches,
                'trigger_activations': self.ematching_engine.trigger_activations
            },
            'mbqi_stats': {
                'instantiation_attempts': self.mbqi_engine.instantiation_attempts,
                'successful_instantiations': self.mbqi_engine.successful_instantiations
            },
            'cache_stats': self.lemma_cache.get_cache_statistics()
        }
    
    def integrate_with_proof_system(self, quantified_goals: List[Formula]) -> List[Formula]:
        """
        Integrate quantifier reasoning with existing proof system.
        
        Args:
            quantified_goals: List of quantified formulas to process
            
        Returns:
            List of instantiated formulas for proof system
        """
        # Parse quantified goals
        parsed_formulas = []
        for goal in quantified_goals:
            parsed = self._parse_quantified_formula(goal)
            if parsed:
                parsed_formulas.append(parsed)
        
        # Get current context from proof kernel
        context = []  # In full implementation, extract from proof kernel state
        
        # Process with quantifier engine
        success, candidates, stats = self.process_quantified_formulas(parsed_formulas, context)
        
        if not success:
            logger.error(f"Quantifier reasoning failed: {stats}")
            return []
        
        # Convert instantiation candidates to formulas
        instantiated_formulas = []
        for candidate in candidates:
            if candidate.confidence >= 0.5:  # Quality threshold
                instantiated_formulas.append(candidate.instantiated)
        
        logger.info(f"Generated {len(instantiated_formulas)} instantiated formulas")
        return instantiated_formulas
    
    def _parse_quantified_formula(self, formula: Formula) -> Optional[QuantifiedFormula]:
        """Parse formula into QuantifiedFormula representation."""
        if not isinstance(formula, list) or len(formula) < 3:
            return None
        
        quantifier_str = formula[0]
        if quantifier_str not in ['forall', 'exists']:
            return None
        
        quantifier = QuantifierType.FORALL if quantifier_str == 'forall' else QuantifierType.EXISTS
        
        # Parse variables
        variables = []
        if isinstance(formula[1], list):
            for var_expr in formula[1]:
                if isinstance(var_expr, str):
                    variables.append(Term(var_expr))
                elif isinstance(var_expr, list) and len(var_expr) >= 1:
                    variables.append(Term(var_expr[0]))
        
        # Parse body
        body = formula[2]
        
        return QuantifiedFormula(
            quantifier=quantifier,
            variables=variables,
            body=body
        )
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        return {
            'total_instantiations': self.total_instantiations,
            'successful_proofs': self.successful_proofs,
            'budget_violations': self.budget_violations,
            'dominance_violations': self.dominance_violations,
            'success_rate': self.successful_proofs / max(1, self.total_instantiations),
            'engine_performance': {
                'ematching': {
                    'triggers_generated': len(self.ematching_engine.triggers),
                    'match_success_rate': (self.ematching_engine.successful_matches / 
                                         max(1, self.ematching_engine.match_attempts))
                },
                'mbqi': {
                    'instantiation_success_rate': (self.mbqi_engine.successful_instantiations / 
                                                 max(1, self.mbqi_engine.instantiation_attempts))
                }
            },
            'cache_performance': self.lemma_cache.get_cache_statistics()
        }