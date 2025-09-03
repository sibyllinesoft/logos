"""
Safety guards for CRM actions.

Implements:
1. Decision-critical auto-expand guard
2. Witness integrity verification  
3. Safety gate coordination
4. Guard violation logging
"""

import hashlib
import logging
from typing import Dict, Any, List, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum
import json

from .dominance import BlackwellDominanceChecker, DominanceResult
from .rollback import RollbackManager

logger = logging.getLogger(__name__)

class GuardResult(Enum):
    """Result of guard evaluation."""
    PASS = "pass"
    FAIL = "fail" 
    WARNING = "warning"
    ABORT = "abort"

@dataclass
class GuardViolation:
    """Record of a guard violation."""
    guard_type: str
    action: str
    reason: str
    severity: str
    timestamp: float
    context: Dict[str, Any]

class DecisionCriticalGuard:
    """
    Guard for decision-critical paths.
    
    Before any external world action, checks if a (ref ...) is on the 
    decision path and VOI(ref) > τ_expand; if yes, forces expand.
    """
    
    def __init__(self, expand_threshold: float = 0.3):
        self.expand_threshold = expand_threshold
        self.forced_expands = 0
        
    def check_decision_path(self, 
                           working_memory: List[Any],
                           decision_path: List[str],
                           voi_calculator) -> Tuple[GuardResult, List[str]]:
        """
        Check if any refs on decision path need forced expansion.
        
        Args:
            working_memory: Current working memory
            decision_path: Path to decision node IDs
            voi_calculator: VOI calculation function
            
        Returns:
            Tuple of (result, list of ref IDs to force expand)
        """
        refs_to_expand = []
        
        try:
            # Find refs that are on decision path
            critical_refs = self._find_critical_refs(working_memory, decision_path)
            
            for ref_info in critical_refs:
                ref_data = ref_info['ref']
                voi = voi_calculator(ref_data)
                
                if voi > self.expand_threshold:
                    refs_to_expand.append(ref_data['id'])
                    logger.info(f"Forcing expand of critical ref {ref_data['id']}: VOI={voi:.3f}")
                    
            if refs_to_expand:
                self.forced_expands += len(refs_to_expand)
                return GuardResult.WARNING, refs_to_expand
            else:
                return GuardResult.PASS, []
                
        except Exception as e:
            logger.error(f"Error in decision critical guard: {e}")
            return GuardResult.FAIL, []
    
    def _find_critical_refs(self, working_memory: List[Any], 
                           decision_path: List[str]) -> List[Dict[str, Any]]:
        """Find refs that are on the decision path."""
        critical_refs = []
        
        for item in working_memory:
            if self._is_ref(item):
                # Check if this ref influences decision path
                ref_id = item.get('id') if isinstance(item, dict) else item[1] if len(item) > 1 else None
                if ref_id and self._influences_decision(ref_id, decision_path, working_memory):
                    critical_refs.append({'ref': item, 'path_position': len(critical_refs)})
                    
        return critical_refs
    
    def _is_ref(self, item: Any) -> bool:
        """Check if item is a ref node."""
        if isinstance(item, dict):
            return item.get('type') == 'ref'
        elif isinstance(item, (list, tuple)) and len(item) > 0:
            return item[0] == 'ref'
        return False
    
    def _influences_decision(self, ref_id: str, decision_path: List[str], 
                           working_memory: List[Any]) -> bool:
        """Check if ref influences any node on decision path."""
        # Simple heuristic: check if ref_id appears in decision path dependencies
        return any(ref_id in str(path_node) for path_node in decision_path)

class WitnessIntegrityGuard:
    """
    Guard for witness integrity verification.
    
    On expand, recomputes SHA256 over loaded s-exp and matches :wit field.
    On mismatch, raises IntegrityError and triggers rollback.
    """
    
    def __init__(self):
        self.verification_count = 0
        self.integrity_failures = 0
        
    def verify_witness(self, ref_data: Dict[str, Any], 
                      loaded_content: Any) -> Tuple[GuardResult, str]:
        """
        Verify witness integrity for expanded content.
        
        Args:
            ref_data: The ref being expanded (with :wit field)
            loaded_content: Content loaded from store
            
        Returns:
            Tuple of (result, explanation)
        """
        self.verification_count += 1
        
        try:
            expected_witness = ref_data.get('wit')
            if not expected_witness:
                return GuardResult.WARNING, "No witness hash found in ref"
            
            # Recompute hash of loaded content
            actual_witness = self._compute_content_hash(loaded_content)
            
            if actual_witness == expected_witness:
                return GuardResult.PASS, f"Witness verified: {actual_witness[:8]}..."
            else:
                self.integrity_failures += 1
                error_msg = f"Witness mismatch: expected {expected_witness[:8]}..., got {actual_witness[:8]}..."
                logger.error(error_msg)
                return GuardResult.ABORT, error_msg
                
        except Exception as e:
            self.integrity_failures += 1
            error_msg = f"Witness verification failed: {e}"
            logger.error(error_msg)
            return GuardResult.ABORT, error_msg
    
    def _compute_content_hash(self, content: Any) -> str:
        """Compute SHA256 hash of content using consistent serialization."""
        # Serialize content to deterministic string representation
        if isinstance(content, dict):
            # Sort keys for deterministic serialization
            serialized = json.dumps(content, sort_keys=True, separators=(',', ':'))
        elif isinstance(content, (list, tuple)):
            serialized = json.dumps(list(content), separators=(',', ':'))
        else:
            serialized = str(content)
            
        return hashlib.sha256(serialized.encode('utf-8')).hexdigest()

class SafetyGuardSystem:
    """
    Coordination system for all CRM safety guards.
    
    Integrates dominance checking, decision-critical guards, witness integrity,
    and rollback coordination.
    """
    
    def __init__(self, 
                 dominance_checker: Optional[BlackwellDominanceChecker] = None,
                 rollback_manager: Optional[RollbackManager] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize safety guard system.
        
        Args:
            dominance_checker: Blackwell dominance checker
            rollback_manager: Rollback manager
            config: Guard configuration
        """
        self.dominance_checker = dominance_checker or BlackwellDominanceChecker()
        self.rollback_manager = rollback_manager
        
        # Initialize individual guards
        expand_threshold = config.get('expand_threshold', 0.3) if config else 0.3
        self.decision_guard = DecisionCriticalGuard(expand_threshold)
        self.witness_guard = WitnessIntegrityGuard()
        
        # Violation tracking
        self.violations = []
        self.guard_stats = {}
        
    def pre_action_check(self,
                        action: Dict[str, Any],
                        current_state: Dict[str, Any],
                        working_memory: List[Any]) -> Tuple[GuardResult, List[str], str]:
        """
        Run all applicable guards before executing CRM action.
        
        Args:
            action: CRM action to be executed
            current_state: Current planner state
            working_memory: Current working memory
            
        Returns:
            Tuple of (overall_result, forced_actions, explanation)
        """
        action_type = action.get('type', 'unknown')
        overall_result = GuardResult.PASS
        forced_actions = []
        explanations = []
        
        try:
            # 1. Check for decision-critical auto-expand before world actions
            if self._is_world_action(action):
                decision_result, expand_refs = self.decision_guard.check_decision_path(
                    working_memory, 
                    self._extract_decision_path(action, current_state),
                    lambda ref: self._calculate_voi(ref, current_state)
                )
                
                if decision_result in [GuardResult.WARNING, GuardResult.FAIL]:
                    forced_actions.extend([f'expand:{ref_id}' for ref_id in expand_refs])
                    explanations.append(f"Forced expand of {len(expand_refs)} critical refs")
                    if decision_result == GuardResult.FAIL:
                        overall_result = GuardResult.FAIL
            
            # 2. Dominance check for epistemic actions
            if action_type in ['expand', 'query']:
                dom_result, dom_explanation = self._check_action_dominance(
                    action, current_state, working_memory
                )
                
                explanations.append(dom_explanation)
                if dom_result == DominanceResult.DOMINATED:
                    overall_result = GuardResult.ABORT
                    self._record_violation('dominance', action_type, dom_explanation, 'critical')
            
            return overall_result, forced_actions, '; '.join(explanations)
            
        except Exception as e:
            error_msg = f"Pre-action check failed: {e}"
            logger.error(error_msg)
            return GuardResult.FAIL, [], error_msg
    
    def post_action_check(self,
                         action: Dict[str, Any],
                         result: Any,
                         ref_data: Optional[Dict[str, Any]] = None) -> Tuple[GuardResult, str]:
        """
        Run post-action verification guards.
        
        Args:
            action: CRM action that was executed
            result: Result of the action
            ref_data: Ref data for expand actions
            
        Returns:
            Tuple of (result, explanation)
        """
        action_type = action.get('type', 'unknown')
        
        try:
            # Witness integrity check for expand actions
            if action_type == 'expand' and ref_data:
                witness_result, witness_explanation = self.witness_guard.verify_witness(
                    ref_data, result
                )
                
                if witness_result == GuardResult.ABORT:
                    self._record_violation('witness_integrity', action_type, 
                                         witness_explanation, 'critical')
                    return GuardResult.ABORT, witness_explanation
                
                return witness_result, witness_explanation
            
            return GuardResult.PASS, "No post-action checks required"
            
        except Exception as e:
            error_msg = f"Post-action check failed: {e}"
            logger.error(error_msg)
            return GuardResult.FAIL, error_msg
    
    def _is_world_action(self, action: Dict[str, Any]) -> bool:
        """Check if action affects external world state."""
        # Simplified heuristic - expand this based on actual world action types
        world_action_types = {'external_call', 'world_update', 'decision_commit'}
        return action.get('type') in world_action_types
    
    def _extract_decision_path(self, action: Dict[str, Any], 
                              state: Dict[str, Any]) -> List[str]:
        """Extract decision path for given action and state."""
        # Simplified - extract from planner state or action context
        return state.get('decision_path', [])
    
    def _calculate_voi(self, ref: Dict[str, Any], state: Dict[str, Any]) -> float:
        """Calculate VOI for a ref - simplified implementation."""
        # Use credible interval width as rough VOI proxy
        cred = ref.get('cred', [0.5, 0.5])
        uncertainty = cred[1] - cred[0]
        return min(uncertainty * 2, 1.0)  # Cap at 1.0
    
    def _check_action_dominance(self,
                               action: Dict[str, Any],
                               state: Dict[str, Any], 
                               memory: List[Any]) -> Tuple[DominanceResult, str]:
        """Check dominance for epistemic actions."""
        action_type = action.get('type')
        
        if action_type == 'expand':
            ref_to_expand = action.get('ref_data', {})
            expanded_content = action.get('content', {})
            return self.dominance_checker.check_expand_dominance(
                state, memory, ref_to_expand, expanded_content
            )
        
        elif action_type == 'query':
            query_results = action.get('results', [])
            return self.dominance_checker.check_query_dominance(
                state, memory, query_results
            )
        
        return DominanceResult.INCOMPARABLE, f"No dominance check for {action_type}"
    
    def _record_violation(self, guard_type: str, action: str, 
                         reason: str, severity: str):
        """Record a guard violation."""
        import time
        violation = GuardViolation(
            guard_type=guard_type,
            action=action,
            reason=reason,
            severity=severity,
            timestamp=time.time(),
            context={}
        )
        self.violations.append(violation)
        
        # Trigger rollback for critical violations
        if severity == 'critical' and self.rollback_manager:
            self.rollback_manager.trigger_rollback(f"{guard_type} violation: {reason}")
    
    def get_guard_stats(self) -> Dict[str, Any]:
        """Get comprehensive guard statistics."""
        return {
            'dominance': self.dominance_checker.get_stats(),
            'decision_critical': {
                'forced_expands': self.decision_guard.forced_expands
            },
            'witness_integrity': {
                'verifications': self.witness_guard.verification_count,
                'failures': self.witness_guard.integrity_failures
            },
            'violations': {
                'total': len(self.violations),
                'by_type': self._count_violations_by_type(),
                'by_severity': self._count_violations_by_severity()
            }
        }
    
    def _count_violations_by_type(self) -> Dict[str, int]:
        """Count violations by guard type."""
        counts = {}
        for v in self.violations:
            counts[v.guard_type] = counts.get(v.guard_type, 0) + 1
        return counts
    
    def _count_violations_by_severity(self) -> Dict[str, int]:
        """Count violations by severity."""
        counts = {}
        for v in self.violations:
            counts[v.severity] = counts.get(v.severity, 0) + 1
        return counts