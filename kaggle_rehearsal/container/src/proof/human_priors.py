"""
V11 Human Priors System - Dual-View Invariance and Beta Updates

Implements the V11 human prior integration system with:
- Human lemma hints and proof sketches
- Dual-view invariance checking (with/without hint)
- Beta distribution updates based on success/failure
- Confidence-weighted tactic bonuses
- Integration with proof search VOI

Human Prior Format:
(human-prior
  :lemma-sketch (exists y. P x y)
  :confidence (Beta 2.0 1.0)
  :domain "arithmetic"
  :context ["x is positive", "P is transitive"])

The system applies dual-view invariance:
1. Compute top-K tactics without human hint
2. Compute top-K tactics with hint bonus
3. Check ranking stability (invariance)
4. If stable, commit with hint; otherwise expand
5. Update Beta parameters on entailment success/failure
"""

import logging
import time
import math
import random
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set, Callable
from enum import Enum
import numpy as np
from scipy import stats

from .kernel import Formula, Sequent, Environment
from .tactics import TacticDSL, Tactic, TacticScore
from .search import ProofSearchState, ProofAction, ProofVOIPlanner
from .safety import ProofInvarianceGate, StabilityMetrics

logger = logging.getLogger(__name__)


class HintType(Enum):
    """Types of human hints."""
    LEMMA_SKETCH = "lemma_sketch"       # Suggested lemma to use/prove
    TACTIC_HINT = "tactic_hint"         # Suggested tactic to apply
    INSTANTIATION = "instantiation"     # Suggested term instantiation
    CASE_SPLIT = "case_split"          # Suggested case analysis
    REWRITE_HINT = "rewrite_hint"      # Suggested rewrite direction
    PROOF_STRUCTURE = "proof_structure" # High-level proof outline


@dataclass
class BetaDistribution:
    """Beta distribution for confidence modeling."""
    alpha: float = 1.0  # Success count + 1
    beta: float = 1.0   # Failure count + 1
    
    @property
    def mean(self) -> float:
        """Expected value of Beta distribution."""
        return self.alpha / (self.alpha + self.beta)
    
    @property
    def variance(self) -> float:
        """Variance of Beta distribution."""
        ab = self.alpha + self.beta
        return (self.alpha * self.beta) / (ab * ab * (ab + 1))
    
    @property
    def confidence_interval(self, level: float = 0.95) -> Tuple[float, float]:
        """Confidence interval using Beta distribution."""
        alpha_ci = (1 - level) / 2
        lower = stats.beta.ppf(alpha_ci, self.alpha, self.beta)
        upper = stats.beta.ppf(1 - alpha_ci, self.alpha, self.beta)
        return (lower, upper)
    
    def update_success(self):
        """Update distribution after successful hint application."""
        self.alpha += 1.0
    
    def update_failure(self):
        """Update distribution after failed hint application."""
        self.beta += 1.0
    
    def sample(self) -> float:
        """Sample from Beta distribution."""
        return np.random.beta(self.alpha, self.beta)


@dataclass
class HumanPrior:
    """A human-provided prior/hint for proof search."""
    id: str                                    # Unique identifier
    hint_type: HintType                        # Type of hint
    content: Any                               # Hint content (formula, tactic name, etc.)
    confidence: BetaDistribution               # Confidence distribution
    domain: str = "general"                    # Problem domain
    context: List[str] = field(default_factory=list)  # Context conditions
    metadata: Dict[str, Any] = field(default_factory=dict)  # Additional metadata
    
    # Usage statistics
    applications: int = 0                      # Times applied
    successes: int = 0                        # Successful applications
    failures: int = 0                         # Failed applications
    last_used: Optional[float] = None         # Last usage timestamp
    
    @property
    def success_rate(self) -> float:
        """Empirical success rate."""
        if self.applications == 0:
            return 0.5  # Default prior
        return self.successes / self.applications
    
    @property
    def expected_confidence(self) -> float:
        """Expected confidence from Beta distribution."""
        return self.confidence.mean
    
    def apply_hint(self, success: bool):
        """Update statistics after applying hint."""
        self.applications += 1
        self.last_used = time.time()
        
        if success:
            self.successes += 1
            self.confidence.update_success()
        else:
            self.failures += 1
            self.confidence.update_failure()
        
        logger.debug(f"Updated hint {self.id}: success_rate={self.success_rate:.3f}, "
                    f"confidence={self.expected_confidence:.3f}")
    
    def is_applicable(self, state: ProofSearchState, goal: Sequent) -> bool:
        """Check if this hint is applicable to the current state/goal."""
        # Basic applicability checks
        if not self._check_domain_match(state):
            return False
        
        if not self._check_context_conditions(state, goal):
            return False
        
        # Type-specific applicability
        if self.hint_type == HintType.LEMMA_SKETCH:
            return self._check_lemma_applicability(state, goal)
        elif self.hint_type == HintType.TACTIC_HINT:
            return self._check_tactic_applicability(state, goal)
        elif self.hint_type == HintType.INSTANTIATION:
            return self._check_instantiation_applicability(state, goal)
        else:
            return True  # Default: assume applicable
    
    def _check_domain_match(self, state: ProofSearchState) -> bool:
        """Check if hint domain matches current problem."""
        if self.domain == "general":
            return True
        
        # Extract domain from state metadata or goal structure
        problem_domain = state.metadata.get("domain", "general")
        return problem_domain == self.domain
    
    def _check_context_conditions(self, state: ProofSearchState, goal: Sequent) -> bool:
        """Check if context conditions are satisfied."""
        # Simplified context checking
        for condition in self.context:
            if not self._evaluate_condition(condition, state, goal):
                return False
        return True
    
    def _evaluate_condition(self, condition: str, state: ProofSearchState, goal: Sequent) -> bool:
        """Evaluate a context condition."""
        # Very simplified condition evaluation
        # Real implementation would parse and evaluate logical conditions
        
        if "positive" in condition.lower():
            # Check for positive terms in goal
            return True  # Placeholder
        elif "transitive" in condition.lower():
            # Check for transitivity properties
            return True  # Placeholder
        else:
            return True  # Default: assume satisfied
    
    def _check_lemma_applicability(self, state: ProofSearchState, goal: Sequent) -> bool:
        """Check if lemma sketch is applicable to current goal."""
        if not isinstance(self.content, Formula):
            return False
        
        # Check if lemma is relevant to goal structure
        return self._formulas_structurally_similar(self.content, goal.goal)
    
    def _check_tactic_applicability(self, state: ProofSearchState, goal: Sequent) -> bool:
        """Check if tactic hint is applicable."""
        if not isinstance(self.content, str):
            return False
        
        # Check if suggested tactic can be applied
        # This would integrate with TacticDSL applicability checking
        return True  # Placeholder
    
    def _check_instantiation_applicability(self, state: ProofSearchState, goal: Sequent) -> bool:
        """Check if instantiation hint is applicable."""
        # Check if goal contains quantifiers that could be instantiated
        return self._contains_quantifiers(goal.goal)
    
    def _formulas_structurally_similar(self, f1: Formula, f2: Formula) -> bool:
        """Check if two formulas are structurally similar."""
        # Simplified structural similarity
        if isinstance(f1, str) and isinstance(f2, str):
            return f1 == f2
        elif isinstance(f1, list) and isinstance(f2, list):
            if len(f1) != len(f2):
                return False
            if f1[0] != f2[0]:  # Same operator
                return False
            return all(self._formulas_structurally_similar(x, y) 
                      for x, y in zip(f1[1:], f2[1:]))
        else:
            return False
    
    def _contains_quantifiers(self, formula: Formula) -> bool:
        """Check if formula contains quantifiers."""
        if isinstance(formula, list) and formula:
            if formula[0] in ['forall', 'exists']:
                return True
            return any(self._contains_quantifiers(f) for f in formula[1:])
        return False


class HumanPriorDatabase:
    """Database of human priors with indexing and retrieval."""
    
    def __init__(self):
        self.priors: Dict[str, HumanPrior] = {}
        self.domain_index: Dict[str, Set[str]] = {}  # domain -> hint IDs
        self.type_index: Dict[HintType, Set[str]] = {}  # type -> hint IDs
        
        # Global statistics
        self.total_applications = 0
        self.total_successes = 0
        
    def add_prior(self, prior: HumanPrior):
        """Add a human prior to the database."""
        self.priors[prior.id] = prior
        
        # Update indices
        if prior.domain not in self.domain_index:
            self.domain_index[prior.domain] = set()
        self.domain_index[prior.domain].add(prior.id)
        
        if prior.hint_type not in self.type_index:
            self.type_index[prior.hint_type] = set()
        self.type_index[prior.hint_type].add(prior.id)
        
        logger.debug(f"Added human prior: {prior.id} ({prior.hint_type.value})")
    
    def find_applicable_priors(self, state: ProofSearchState, goal: Sequent,
                              hint_type: Optional[HintType] = None,
                              domain: Optional[str] = None) -> List[HumanPrior]:
        """Find applicable human priors for current state."""
        candidates = set(self.priors.keys())
        
        # Filter by type if specified
        if hint_type and hint_type in self.type_index:
            candidates &= self.type_index[hint_type]
        
        # Filter by domain if specified
        if domain and domain in self.domain_index:
            candidates &= self.domain_index[domain]
        
        # Check applicability
        applicable = []
        for prior_id in candidates:
            prior = self.priors[prior_id]
            if prior.is_applicable(state, goal):
                applicable.append(prior)
        
        # Sort by expected confidence (descending)
        applicable.sort(key=lambda p: p.expected_confidence, reverse=True)
        
        return applicable
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        total_priors = len(self.priors)
        
        # Compute statistics by type and domain
        type_stats = {}
        for hint_type in HintType:
            hints = [p for p in self.priors.values() if p.hint_type == hint_type]
            type_stats[hint_type.value] = {
                "count": len(hints),
                "avg_confidence": np.mean([h.expected_confidence for h in hints]) if hints else 0.0,
                "avg_success_rate": np.mean([h.success_rate for h in hints]) if hints else 0.0
            }
        
        domain_stats = {}
        for domain in self.domain_index:
            hints = [self.priors[pid] for pid in self.domain_index[domain]]
            domain_stats[domain] = {
                "count": len(hints),
                "avg_confidence": np.mean([h.expected_confidence for h in hints]) if hints else 0.0,
                "avg_success_rate": np.mean([h.success_rate for h in hints]) if hints else 0.0
            }
        
        return {
            "total_priors": total_priors,
            "total_applications": sum(p.applications for p in self.priors.values()),
            "total_successes": sum(p.successes for p in self.priors.values()),
            "by_type": type_stats,
            "by_domain": domain_stats
        }


class DualViewInvariance:
    """
    Dual-view invariance checking for human priors.
    
    Ensures that tactic rankings remain stable when human hints
    are included vs excluded. This prevents over-reliance on
    potentially incorrect human guidance.
    """
    
    def __init__(self, stability_threshold: float = 0.7):
        self.stability_threshold = stability_threshold
        self.invariance_gate = ProofInvarianceGate(stability_threshold)
    
    def check_dual_view_invariance(self, state: ProofSearchState, 
                                  voi_planner: ProofVOIPlanner,
                                  human_priors: List[HumanPrior],
                                  top_k: int = 5) -> Tuple[bool, StabilityMetrics, Dict[str, Any]]:
        """
        Check dual-view invariance with/without human priors.
        
        Args:
            state: Current proof search state
            voi_planner: VOI planner for scoring
            human_priors: Applicable human priors
            top_k: Number of top tactics to check
            
        Returns:
            (invariance_satisfied, stability_metrics, analysis) tuple
        """
        analysis = {
            "baseline_rankings": [],
            "hint_rankings": [],
            "stability_metrics": None,
            "hint_effects": []
        }
        
        # Get baseline rankings (no human hints)
        baseline_rankings = self._get_tactic_rankings_without_hints(
            state, voi_planner, top_k
        )
        analysis["baseline_rankings"] = baseline_rankings
        
        # Get rankings with human hint bonuses
        hint_rankings = self._get_tactic_rankings_with_hints(
            state, voi_planner, human_priors, top_k
        )
        analysis["hint_rankings"] = hint_rankings
        
        # Compute stability metrics
        stability_metrics = self._compute_ranking_stability(baseline_rankings, hint_rankings)
        analysis["stability_metrics"] = stability_metrics.__dict__
        
        # Analyze hint effects
        hint_effects = self._analyze_hint_effects(baseline_rankings, hint_rankings, human_priors)
        analysis["hint_effects"] = hint_effects
        
        # Check invariance
        invariance_satisfied = stability_metrics.rank_stability_score >= self.stability_threshold
        
        logger.debug(f"Dual-view invariance: stability={stability_metrics.rank_stability_score:.3f}, "
                    f"threshold={self.stability_threshold}, satisfied={invariance_satisfied}")
        
        return invariance_satisfied, stability_metrics, analysis
    
    def _get_tactic_rankings_without_hints(self, state: ProofSearchState, 
                                         voi_planner: ProofVOIPlanner, 
                                         top_k: int) -> List[Tuple[str, float]]:
        """Get tactic rankings without human hint influence."""
        if not state.open_goals:
            return []
        
        # Use standard VOI planning
        actions = voi_planner._generate_candidate_actions(state)
        scored_actions = []
        
        for action in actions:
            voi_score = voi_planner._compute_voi(action, state)
            scored_actions.append((action.name, voi_score))
        
        # Sort and return top-K
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        return scored_actions[:top_k]
    
    def _get_tactic_rankings_with_hints(self, state: ProofSearchState,
                                      voi_planner: ProofVOIPlanner,
                                      human_priors: List[HumanPrior],
                                      top_k: int) -> List[Tuple[str, float]]:
        """Get tactic rankings with human hint bonuses."""
        if not state.open_goals:
            return []
        
        # Generate actions and compute base VOI scores
        actions = voi_planner._generate_candidate_actions(state)
        scored_actions = []
        
        for action in actions:
            base_voi = voi_planner._compute_voi(action, state)
            
            # Apply human hint bonuses
            hint_bonus = self._compute_hint_bonus(action, human_priors, state)
            
            final_score = base_voi + hint_bonus
            scored_actions.append((action.name, final_score))
        
        # Sort and return top-K
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        return scored_actions[:top_k]
    
    def _compute_hint_bonus(self, action: ProofAction, human_priors: List[HumanPrior],
                          state: ProofSearchState) -> float:
        """Compute bonus score from applicable human hints."""
        total_bonus = 0.0
        
        for hint in human_priors:
            if self._hint_supports_action(hint, action, state):
                # Bonus = confidence * relevance * gamma
                gamma = 0.5  # Hint weight parameter
                confidence = hint.expected_confidence
                relevance = self._compute_hint_relevance(hint, action, state)
                
                bonus = gamma * confidence * relevance
                total_bonus += bonus
                
                logger.debug(f"Hint bonus: action={action.name}, hint={hint.id}, "
                           f"bonus={bonus:.3f} (conf={confidence:.3f}, rel={relevance:.3f})")
        
        return total_bonus
    
    def _hint_supports_action(self, hint: HumanPrior, action: ProofAction,
                            state: ProofSearchState) -> bool:
        """Check if hint supports/recommends the action."""
        if hint.hint_type == HintType.TACTIC_HINT:
            return isinstance(hint.content, str) and hint.content == action.name
        
        elif hint.hint_type == HintType.LEMMA_SKETCH:
            # Lemma hints might support introduction or elimination tactics
            return action.name in ['intro', 'elim', 'rewrite']
        
        elif hint.hint_type == HintType.INSTANTIATION:
            return action.name == 'instantiate'
        
        elif hint.hint_type == HintType.CASE_SPLIT:
            return action.name == 'cases'
        
        elif hint.hint_type == HintType.REWRITE_HINT:
            return action.name == 'rewrite'
        
        else:
            return False  # Unknown hint type
    
    def _compute_hint_relevance(self, hint: HumanPrior, action: ProofAction,
                              state: ProofSearchState) -> float:
        """Compute relevance of hint to current action/state."""
        # Base relevance
        relevance = 0.5
        
        # Boost relevance based on hint success rate
        relevance *= (0.5 + hint.success_rate)
        
        # Reduce relevance if hint was used recently (avoid over-use)
        if hint.last_used and (time.time() - hint.last_used) < 300:  # 5 minutes
            relevance *= 0.8
        
        # Boost relevance for domain match
        problem_domain = state.metadata.get("domain", "general")
        if hint.domain == problem_domain:
            relevance *= 1.3
        
        return min(1.0, relevance)
    
    def _compute_ranking_stability(self, baseline: List[Tuple[str, float]], 
                                 hint_rankings: List[Tuple[str, float]]) -> StabilityMetrics:
        """Compute stability metrics between two rankings."""
        return self.invariance_gate._compute_stability_metrics(baseline, hint_rankings)
    
    def _analyze_hint_effects(self, baseline: List[Tuple[str, float]],
                            hint_rankings: List[Tuple[str, float]],
                            human_priors: List[HumanPrior]) -> List[Dict[str, Any]]:
        """Analyze the effects of human hints on rankings."""
        effects = []
        
        # Convert to dictionaries for easier analysis
        baseline_dict = dict(baseline)
        hint_dict = dict(hint_rankings)
        
        for hint in human_priors:
            effect = {
                "hint_id": hint.id,
                "hint_type": hint.hint_type.value,
                "confidence": hint.expected_confidence,
                "affected_tactics": [],
                "ranking_changes": []
            }
            
            # Find tactics affected by this hint
            for tactic, score in hint_dict.items():
                baseline_score = baseline_dict.get(tactic, 0.0)
                score_change = score - baseline_score
                
                if abs(score_change) > 0.1:  # Significant change
                    effect["affected_tactics"].append({
                        "tactic": tactic,
                        "baseline_score": baseline_score,
                        "hint_score": score,
                        "change": score_change
                    })
            
            # Compute ranking position changes
            baseline_positions = {tactic: i for i, (tactic, _) in enumerate(baseline)}
            hint_positions = {tactic: i for i, (tactic, _) in enumerate(hint_rankings)}
            
            for tactic in baseline_positions:
                if tactic in hint_positions:
                    pos_change = baseline_positions[tactic] - hint_positions[tactic]
                    if pos_change != 0:
                        effect["ranking_changes"].append({
                            "tactic": tactic,
                            "baseline_position": baseline_positions[tactic],
                            "hint_position": hint_positions[tactic],
                            "position_change": pos_change
                        })
            
            effects.append(effect)
        
        return effects


class V11HumanPriorSystem:
    """
    Main V11 human prior system integrating all components.
    
    Provides unified interface for:
    - Managing human prior database
    - Applying dual-view invariance
    - Integrating with proof search VOI
    - Updating Beta parameters based on outcomes
    """
    
    def __init__(self):
        self.database = HumanPriorDatabase()
        self.dual_view = DualViewInvariance()
        
        # System parameters
        self.max_hints_per_goal = 3
        self.hint_confidence_threshold = 0.3
        self.beta_update_delay = 10  # Steps before updating Beta
        
        # Tracking
        self.pending_updates: List[Tuple[str, bool, float]] = []  # (hint_id, success, timestamp)
    
    def add_human_prior(self, hint_content: Any, hint_type: HintType, 
                       confidence: Tuple[float, float] = (1.0, 1.0),
                       domain: str = "general",
                       context: List[str] = None) -> str:
        """
        Add a new human prior to the system.
        
        Args:
            hint_content: The hint content (formula, tactic name, etc.)
            hint_type: Type of hint
            confidence: Beta parameters (alpha, beta)
            domain: Problem domain
            context: Context conditions
            
        Returns:
            Unique hint ID
        """
        hint_id = f"hint_{len(self.database.priors)}_{int(time.time())}"
        
        prior = HumanPrior(
            id=hint_id,
            hint_type=hint_type,
            content=hint_content,
            confidence=BetaDistribution(confidence[0], confidence[1]),
            domain=domain,
            context=context or []
        )
        
        self.database.add_prior(prior)
        logger.info(f"Added human prior {hint_id}: {hint_type.value} in {domain}")
        
        return hint_id
    
    def get_applicable_hints(self, state: ProofSearchState, 
                           goal: Sequent) -> List[HumanPrior]:
        """Get applicable human hints for current goal."""
        # Find applicable hints
        applicable = self.database.find_applicable_priors(state, goal)
        
        # Filter by confidence threshold
        high_confidence = [h for h in applicable 
                          if h.expected_confidence >= self.hint_confidence_threshold]
        
        # Limit number of hints
        return high_confidence[:self.max_hints_per_goal]
    
    def integrate_with_voi_planning(self, state: ProofSearchState, 
                                  voi_planner: ProofVOIPlanner,
                                  top_k: int = 5) -> Tuple[List[Tuple[str, float]], bool, Dict[str, Any]]:
        """
        Integrate human priors with VOI planning using dual-view invariance.
        
        Args:
            state: Current proof search state
            voi_planner: VOI planner instance
            top_k: Number of top tactics to return
            
        Returns:
            (final_rankings, invariance_satisfied, analysis) tuple
        """
        if not state.open_goals:
            return [], True, {}
        
        # Get applicable hints for primary goal
        primary_goal = state.open_goals[0]
        applicable_hints = self.get_applicable_hints(state, primary_goal)
        
        if not applicable_hints:
            # No applicable hints - use baseline planning
            baseline_rankings = self.dual_view._get_tactic_rankings_without_hints(
                state, voi_planner, top_k
            )
            return baseline_rankings, True, {"no_hints_applied": True}
        
        # Apply dual-view invariance check
        invariance_satisfied, stability_metrics, analysis = self.dual_view.check_dual_view_invariance(
            state, voi_planner, applicable_hints, top_k
        )
        
        if invariance_satisfied:
            # Use hint-augmented rankings
            final_rankings = analysis["hint_rankings"]
            
            # Schedule Beta updates for applied hints
            for hint in applicable_hints:
                self.pending_updates.append((hint.id, True, time.time()))
            
            logger.info(f"Using hint-augmented rankings: {len(applicable_hints)} hints applied")
        else:
            # Fallback to baseline rankings
            final_rankings = analysis["baseline_rankings"]
            
            # Schedule Beta updates (failure) for rejected hints
            for hint in applicable_hints:
                self.pending_updates.append((hint.id, False, time.time()))
            
            logger.warning("Dual-view invariance failed - using baseline rankings")
        
        return final_rankings, invariance_satisfied, analysis
    
    def process_proof_outcome(self, success: bool, applied_hints: List[str]):
        """
        Process proof outcome and update Beta parameters.
        
        Args:
            success: Whether proof was successful
            applied_hints: List of hint IDs that were applied
        """
        for hint_id in applied_hints:
            if hint_id in self.database.priors:
                hint = self.database.priors[hint_id]
                hint.apply_hint(success)
                
                logger.info(f"Updated hint {hint_id} with outcome {success}: "
                           f"confidence={hint.expected_confidence:.3f}")
    
    def update_pending_betas(self):
        """Update Beta parameters for pending updates."""
        current_time = time.time()
        
        # Process updates that are old enough
        to_process = []
        remaining = []
        
        for hint_id, success, timestamp in self.pending_updates:
            if current_time - timestamp >= self.beta_update_delay:
                to_process.append((hint_id, success))
            else:
                remaining.append((hint_id, success, timestamp))
        
        # Update pending list
        self.pending_updates = remaining
        
        # Apply updates
        for hint_id, success in to_process:
            if hint_id in self.database.priors:
                hint = self.database.priors[hint_id]
                hint.apply_hint(success)
    
    def create_lemma_hint(self, lemma_formula: Formula, confidence: float = 0.8,
                         domain: str = "general") -> str:
        """Create a lemma sketch hint."""
        beta_params = (confidence * 10, (1 - confidence) * 10)  # Convert to Beta
        return self.add_human_prior(
            lemma_formula, 
            HintType.LEMMA_SKETCH, 
            beta_params, 
            domain
        )
    
    def create_tactic_hint(self, tactic_name: str, confidence: float = 0.7,
                          domain: str = "general") -> str:
        """Create a tactic application hint."""
        beta_params = (confidence * 10, (1 - confidence) * 10)
        return self.add_human_prior(
            tactic_name,
            HintType.TACTIC_HINT,
            beta_params,
            domain
        )
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """Get comprehensive system statistics."""
        db_stats = self.database.get_statistics()
        
        # Add system-level statistics
        system_stats = {
            "database": db_stats,
            "dual_view": {
                "stability_threshold": self.dual_view.stability_threshold,
                "recent_checks": len(self.dual_view.invariance_gate.ranking_history)
            },
            "pending_updates": len(self.pending_updates),
            "system_parameters": {
                "max_hints_per_goal": self.max_hints_per_goal,
                "confidence_threshold": self.hint_confidence_threshold,
                "beta_update_delay": self.beta_update_delay
            }
        }
        
        return system_stats
    
    def export_hints(self) -> List[Dict[str, Any]]:
        """Export all hints for persistence."""
        exported = []
        for hint in self.database.priors.values():
            exported.append({
                "id": hint.id,
                "type": hint.hint_type.value,
                "content": hint.content,
                "confidence": {
                    "alpha": hint.confidence.alpha,
                    "beta": hint.confidence.beta
                },
                "domain": hint.domain,
                "context": hint.context,
                "statistics": {
                    "applications": hint.applications,
                    "successes": hint.successes,
                    "success_rate": hint.success_rate
                },
                "metadata": hint.metadata
            })
        return exported
    
    def import_hints(self, hint_data: List[Dict[str, Any]]):
        """Import hints from exported data."""
        for data in hint_data:
            hint_type = HintType(data["type"])
            confidence = BetaDistribution(
                data["confidence"]["alpha"],
                data["confidence"]["beta"]
            )
            
            hint = HumanPrior(
                id=data["id"],
                hint_type=hint_type,
                content=data["content"],
                confidence=confidence,
                domain=data["domain"],
                context=data["context"],
                metadata=data.get("metadata", {})
            )
            
            # Restore statistics
            stats = data.get("statistics", {})
            hint.applications = stats.get("applications", 0)
            hint.successes = stats.get("successes", 0)
            hint.failures = hint.applications - hint.successes
            
            self.database.add_prior(hint)
        
        logger.info(f"Imported {len(hint_data)} human hints")