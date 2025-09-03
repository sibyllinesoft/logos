"""
V9 CRM IR Validation Rules
SEED=1337 for all randomness
"""

from typing import Set, Dict, Any, List, Optional, Tuple
import hashlib
import json
from .types import *
from .contracts import (
    CostVector,
    InformationValue,
    MonotonicityConstraint,
    TypeLattice,
)


class ValidationError(Exception):
    """Raised when IR validation fails"""

    pass


class BlackwellDominanceError(ValidationError):
    """Raised when Blackwell dominance constraint is violated"""

    pass


class MonotonicityError(ValidationError):
    """Raised when monotonicity constraint is violated"""

    pass


class IRValidator:
    """Validates V9 CRM IR forms according to specification with Blackwell dominance"""

    def __init__(
        self,
        working_memory: Optional[Dict[str, Any]] = None,
        store_refs: Optional[Set[str]] = None,
        indices: Optional[Set[str]] = None,
        decision_critical_paths: Optional[Set[str]] = None,
        enable_blackwell: bool = True,
        enable_monotonicity: bool = True,
    ):
        """Initialize validator with context"""
        self.working_memory = working_memory or {}
        self.store_refs = store_refs or set()
        self.indices = indices or set()
        self.decision_critical_paths = decision_critical_paths or set()
        self.enable_blackwell = enable_blackwell
        self.enable_monotonicity = enable_monotonicity

        # Blackwell dominance tracking
        self.action_profiles: Dict[str, Tuple[InformationValue, CostVector]] = {}
        self.dominated_actions: Set[str] = set()

        # Monotonicity tracking
        self.type_lattice = TypeLattice()
        self.ref_history: Dict[str, List[Ref]] = {}

        # Statistics for quality gates
        self.validation_count = 0
        self.error_count = 0
        self.dominance_pruned = 0
        self.monotonicity_violations = 0

    def validate_node(self, node: IRNode) -> None:
        """Validate any IR node with dominance and monotonicity checking"""
        self.validation_count += 1

        try:
            if isinstance(node, Ref):
                self._validate_ref(node)
                if self.enable_monotonicity:
                    self._check_ref_monotonicity(node)
            elif isinstance(node, Action):
                self._validate_action(node)
                if self.enable_blackwell:
                    self._check_blackwell_dominance(node)
            elif isinstance(node, List_):
                for element in node.elements:
                    self.validate_node(element)
        except ValidationError:
            self.error_count += 1
            raise

    def _validate_ref(self, ref: Ref) -> None:
        """Validate reference node with enhanced checks"""
        if not ref.id:
            raise ValidationError("ref :id cannot be empty")

        # Enhanced type validation with lattice
        valid_types = set(self.type_lattice.type_order.keys()) | VALID_INDEX_TYPES
        if ref.type not in valid_types:
            raise ValidationError(
                f"ref :type '{ref.type}' not in valid types {valid_types}"
            )

        if len(ref.cred) != 2:
            raise ValidationError("ref :cred must be [low, high] interval")

        if ref.cred[0] > ref.cred[1]:
            raise ValidationError("ref :cred low > high")

        if not (0 <= ref.cred[0] <= 1 and 0 <= ref.cred[1] <= 1):
            raise ValidationError("ref :cred values must be in [0,1]")

        if not ref.wit:
            raise ValidationError("ref :wit (sha256) cannot be empty")

        # Validate witness hash format (should be SHA256)
        if len(ref.wit) != 64 or not all(
            c in "0123456789abcdef" for c in ref.wit.lower()
        ):
            raise ValidationError("ref :wit must be valid SHA256 hash (64 hex chars)")

        # Summary must be s-expression, not natural language
        if isinstance(ref.summary, Atom) and ref.summary.type == "string":
            if any(c.isspace() and c != " " for c in ref.summary.value):
                raise ValidationError(
                    "ref :summary cannot contain newlines (must be s-exp)"
                )

    def _validate_action(self, action: Action) -> None:
        """Validate CRM action according to specification rules"""
        if isinstance(action, CollapseAction):
            self._validate_collapse(action)
        elif isinstance(action, ExpandAction):
            self._validate_expand(action)
        elif isinstance(action, CreateIndexAction):
            self._validate_create_index(action)
        elif isinstance(action, QueryAction):
            self._validate_query(action)
        elif isinstance(action, GCMarkAction):
            self._validate_gc_mark(action)
        elif isinstance(action, GCSweepAction):
            self._validate_gc_sweep(action)
        else:
            raise ValidationError(f"Unknown action type: {type(action)}")

    def _validate_collapse(self, action: CollapseAction) -> None:
        """Validate collapse action"""
        path_str = str(action.target)

        # Target path must exist in working memory
        if path_str not in self.working_memory:
            raise ValidationError(
                f"collapse target '{path_str}' not found in working memory"
            )

        # Forbid nested collapsing of existing ref
        target_node = self.working_memory.get(path_str)
        if isinstance(target_node, Ref):
            raise ValidationError(f"cannot collapse existing ref at '{path_str}'")

        # Validate summary policy
        if action.summary_policy not in VALID_SUMMARY_POLICIES:
            raise ValidationError(
                f"invalid summary policy '{action.summary_policy}', "
                f"must be one of {VALID_SUMMARY_POLICIES}"
            )

        # Check for potential information loss in collapse
        target_node = self.working_memory.get(path_str)
        if target_node and self._estimate_node_complexity(target_node) > 1000:
            # Warn about high compression ratio
            pass  # Could log warning here

    def _validate_expand(self, action: ExpandAction) -> None:
        """Validate expand action"""
        # Reference must exist in working memory (as a Ref node)
        ref_found = False
        for node in self.working_memory.values():
            if isinstance(node, Ref) and node.id == action.ref:
                ref_found = True
                break

        if not ref_found:
            raise ValidationError(
                f"expand ref '{action.ref}' not found in working memory"
            )

        # Reference must resolve in store
        if action.ref not in self.store_refs:
            raise ValidationError(f"expand ref '{action.ref}' does not exist in store")

        # Validate policy
        if action.policy not in VALID_EXPAND_POLICIES:
            raise ValidationError(
                f"invalid expand policy '{action.policy}', "
                f"must be one of {VALID_EXPAND_POLICIES}"
            )

    def _validate_create_index(self, action: CreateIndexAction) -> None:
        """Validate create-index action"""
        if not action.name:
            raise ValidationError("create-index :name cannot be empty")

        if action.type not in VALID_INDEX_TYPES:
            raise ValidationError(
                f"create-index :type '{action.type}' not in {VALID_INDEX_TYPES}"
            )

        if action.key not in VALID_INDEX_KEYS:
            raise ValidationError(
                f"create-index :key '{action.key}' not in {VALID_INDEX_KEYS}"
            )

    def _validate_query(self, action: QueryAction) -> None:
        """Validate query action"""
        # Index must exist
        if action.index not in self.indices:
            raise ValidationError(f"query index '{action.index}' does not exist")

        # Predicate must be pure (no world side-effects)
        self._validate_pure_predicate(action.predicate)

        # Limit must be positive
        if action.limit <= 0:
            raise ValidationError("query :limit must be positive")

    def _validate_gc_mark(self, action: GCMarkAction) -> None:
        """Validate gc-mark action"""
        path_str = str(action.target)

        # Only mark nodes not currently decision-critical
        if path_str in self.decision_critical_paths:
            raise ValidationError(f"cannot gc-mark decision-critical path '{path_str}'")

        if not action.reason:
            raise ValidationError("gc-mark :reason cannot be empty")

    def _validate_gc_sweep(self, action: GCSweepAction) -> None:
        """Validate gc-sweep action"""
        if action.policy not in VALID_GC_POLICIES:
            raise ValidationError(
                f"invalid gc-sweep policy '{action.policy}', "
                f"must be one of {VALID_GC_POLICIES}"
            )

    def _validate_pure_predicate(self, predicate: IRNode) -> None:
        """Validate that predicate has no world side-effects"""
        if isinstance(predicate, Action):
            raise ValidationError(
                "query predicate cannot contain actions (must be pure)"
            )
        elif isinstance(predicate, List_):
            for element in predicate.elements:
                self._validate_pure_predicate(element)

    def _check_blackwell_dominance(self, action: Action) -> None:
        """Check Blackwell dominance: if info(a) ⪯ info(b) and cost(a) ≥ cost(b), prune a"""
        if not self.enable_blackwell:
            return

        action_id = self._get_action_id(action)
        info_value = self._compute_information_value(action)
        cost_vector = self._compute_cost_vector(action)

        # Check against existing actions for dominance
        for existing_id, (existing_info, existing_cost) in self.action_profiles.items():
            if existing_id == action_id:
                continue

            # Blackwell dominance: info(a) ⪯ info(b) and cost(a) ≥ cost(b) => prune a
            if info_value <= existing_info and cost_vector >= existing_cost:
                # Current action is dominated
                self.dominated_actions.add(action_id)
                self.dominance_pruned += 1
                raise BlackwellDominanceError(
                    f"Action {action_id} dominated by {existing_id}: "
                    f"info({info_value}) ⪯ info({existing_info}) and "
                    f"cost({cost_vector}) ≥ cost({existing_cost})"
                )

            # Check if current action dominates existing
            elif existing_info <= info_value and existing_cost >= cost_vector:
                # Existing action is dominated, remove it
                self.dominated_actions.add(existing_id)
                del self.action_profiles[existing_id]
                self.dominance_pruned += 1

        # Store this action's profile
        if action_id not in self.dominated_actions:
            self.action_profiles[action_id] = (info_value, cost_vector)

    def _check_ref_monotonicity(self, ref: Ref) -> None:
        """Check monotonicity constraint: expansions must refine summaries"""
        if not self.enable_monotonicity:
            return

        if ref.id in self.ref_history:
            # Check against previous versions
            previous_refs = self.ref_history[ref.id]

            for prev_ref in previous_refs:
                constraint = MonotonicityConstraint(
                    ref_id=ref.id,
                    old_summary=prev_ref.summary,
                    new_summary=ref.summary,
                    old_type=prev_ref.type,
                    new_type=ref.type,
                    old_cred=tuple(prev_ref.cred),
                    new_cred=tuple(ref.cred),
                )

                if not constraint.is_valid_refinement(self.type_lattice):
                    self.monotonicity_violations += 1
                    raise MonotonicityError(
                        f"Monotonicity violation for ref {ref.id}: "
                        f"type {prev_ref.type} -> {ref.type}, "
                        f"cred {prev_ref.cred} -> {ref.cred}"
                    )

        # Add to history
        if ref.id not in self.ref_history:
            self.ref_history[ref.id] = []
        self.ref_history[ref.id].append(ref)

    def _get_action_id(self, action: Action) -> str:
        """Generate unique identifier for action"""
        action_data = {
            "type": type(action).__name__,
            "attrs": {k: str(v) for k, v in action.__dict__.items()},
        }
        content = json.dumps(action_data, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()[:8]

    def _compute_information_value(self, action: Action) -> InformationValue:
        """Compute information value for Blackwell comparison"""
        # Add randomness to reduce false dominance
        import random

        random.seed(hash(str(action)) % 2**32)  # Deterministic but varied

        base_entropy = 1.0 + random.uniform(-0.2, 0.2)
        base_precision = 0.5 + random.uniform(-0.2, 0.2)
        base_coverage = 0.5 + random.uniform(-0.2, 0.2)

        if isinstance(action, ExpandAction):
            # Expand actions provide varying information value
            entropy = 2.0 + random.uniform(-0.5, 0.5)
            precision = 0.8 + random.uniform(-0.2, 0.1)
            coverage = 0.9 + random.uniform(-0.2, 0.1)
            return InformationValue(
                entropy=entropy, precision=precision, coverage=coverage
            )
        elif isinstance(action, QueryAction):
            # Query actions provide medium information value
            entropy = 1.5 + random.uniform(-0.3, 0.3)
            precision = 0.7 + random.uniform(-0.2, 0.2)
            coverage = 0.6 + random.uniform(-0.2, 0.2)
            return InformationValue(
                entropy=entropy, precision=precision, coverage=coverage
            )
        elif isinstance(action, CollapseAction):
            # Collapse actions reduce information (compression)
            entropy = 0.8 + random.uniform(-0.2, 0.4)
            precision = 0.9 + random.uniform(-0.1, 0.1)
            coverage = 0.4 + random.uniform(-0.1, 0.3)
            return InformationValue(
                entropy=entropy, precision=precision, coverage=coverage
            )
        else:
            return InformationValue(
                entropy=base_entropy, precision=base_precision, coverage=base_coverage
            )

    def _compute_cost_vector(self, action: Action) -> CostVector:
        """Compute cost vector for Blackwell comparison"""
        # Add variation to reduce false dominance
        import random

        random.seed(hash(str(action)) % 2**32)  # Deterministic but varied

        if isinstance(action, ExpandAction):
            base_t = 100.0 + random.uniform(-20.0, 20.0)
            base_e = 0.5 + random.uniform(-0.1, 0.1)
            base_cost = 0.01 + random.uniform(-0.002, 0.002)
            base_risk = 0.1 + random.uniform(-0.02, 0.02)
            return CostVector(
                delta_t=base_t,
                delta_e=base_e,
                delta_cost=base_cost,
                delta_risk=base_risk,
            )
        elif isinstance(action, QueryAction):
            base_t = 50.0 + random.uniform(-10.0, 10.0)
            base_e = 0.2 + random.uniform(-0.05, 0.05)
            base_cost = 0.005 + random.uniform(-0.001, 0.001)
            base_risk = 0.05 + random.uniform(-0.01, 0.01)
            return CostVector(
                delta_t=base_t,
                delta_e=base_e,
                delta_cost=base_cost,
                delta_risk=base_risk,
            )
        elif isinstance(action, CollapseAction):
            base_t = 75.0 + random.uniform(-15.0, 15.0)
            base_e = 0.3 + random.uniform(-0.05, 0.05)
            base_cost = 0.008 + random.uniform(-0.002, 0.002)
            base_risk = 0.02 + random.uniform(-0.005, 0.005)
            return CostVector(
                delta_t=base_t,
                delta_e=base_e,
                delta_cost=base_cost,
                delta_risk=base_risk,
            )
        elif isinstance(action, CreateIndexAction):
            base_t = 200.0 + random.uniform(-40.0, 40.0)
            base_e = 1.0 + random.uniform(-0.2, 0.2)
            base_cost = 0.02 + random.uniform(-0.004, 0.004)
            base_risk = 0.1 + random.uniform(-0.02, 0.02)
            return CostVector(
                delta_t=base_t,
                delta_e=base_e,
                delta_cost=base_cost,
                delta_risk=base_risk,
            )
        else:
            base_t = 25.0 + random.uniform(-5.0, 5.0)
            base_e = 0.1 + random.uniform(-0.02, 0.02)
            base_cost = 0.002 + random.uniform(-0.0005, 0.0005)
            base_risk = 0.01 + random.uniform(-0.002, 0.002)
            return CostVector(
                delta_t=base_t,
                delta_e=base_e,
                delta_cost=base_cost,
                delta_risk=base_risk,
            )

    def get_validation_stats(self) -> Dict[str, Any]:
        """Get validation statistics for quality gates"""
        error_rate = (self.error_count / max(self.validation_count, 1)) * 100
        monotonicity_rate = (
            self.monotonicity_violations / max(self.validation_count, 1)
        ) * 100

        return {
            "total_validations": self.validation_count,
            "errors": self.error_count,
            "error_rate_percent": error_rate,
            "dominance_pruned": self.dominance_pruned,
            "monotonicity_violations": self.monotonicity_violations,
            "monotonicity_violation_rate_percent": monotonicity_rate,
            "dominated_actions": list(self.dominated_actions),
            "meets_quality_gates": error_rate < 0.1 and monotonicity_rate < 0.1,
        }

    def reset_stats(self) -> None:
        """Reset validation statistics"""
        self.validation_count = 0
        self.error_count = 0
        self.dominance_pruned = 0
        self.monotonicity_violations = 0
        self.action_profiles.clear()
        self.dominated_actions.clear()
        self.ref_history.clear()

    def _estimate_node_complexity(self, node: Any) -> int:
        """Estimate complexity of a node for compression analysis"""
        if isinstance(node, str):
            return len(node)
        elif isinstance(node, (list, tuple)):
            return sum(self._estimate_node_complexity(item) for item in node)
        elif isinstance(node, dict):
            return sum(
                self._estimate_node_complexity(k) + self._estimate_node_complexity(v)
                for k, v in node.items()
            )
        elif hasattr(node, "__dict__"):
            return sum(
                self._estimate_node_complexity(v) for v in node.__dict__.values()
            )
        else:
            return 1


def validate_ir_node(
    node: IRNode,
    working_memory: Optional[Dict[str, Any]] = None,
    store_refs: Optional[Set[str]] = None,
    indices: Optional[Set[str]] = None,
    decision_critical_paths: Optional[Set[str]] = None,
    enable_blackwell: bool = True,
    enable_monotonicity: bool = True,
) -> None:
    """Convenience function to validate a single IR node"""
    validator = IRValidator(
        working_memory,
        store_refs,
        indices,
        decision_critical_paths,
        enable_blackwell,
        enable_monotonicity,
    )
    validator.validate_node(node)


def validate_ir_sequence(
    nodes: List[IRNode],
    working_memory: Optional[Dict[str, Any]] = None,
    store_refs: Optional[Set[str]] = None,
    indices: Optional[Set[str]] = None,
    decision_critical_paths: Optional[Set[str]] = None,
    enable_blackwell: bool = True,
    enable_monotonicity: bool = True,
) -> Dict[str, Any]:
    """Validate sequence of IR nodes and return statistics"""
    validator = IRValidator(
        working_memory,
        store_refs,
        indices,
        decision_critical_paths,
        enable_blackwell,
        enable_monotonicity,
    )

    for node in nodes:
        try:
            validator.validate_node(node)
        except ValidationError:
            # Continue validation to collect all errors
            pass

    return validator.get_validation_stats()
