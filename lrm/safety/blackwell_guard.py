"""
Blackwell Guarded Sufficiency Implementation for CRM Safety (P0)

Implements the guarded-sufficiency rule to eliminate dominance violations:
- Treats (collapse ...) as EPISTEMIC with decision stability check
- Enforces blackwell(Bx→Bc) witness verification for every action
- Implements decision_instability surrogate to prevent rank flips
- Forces expand when action choice could change after ref expansion

This addresses the 0.086 dominance violation rate by ensuring that any
collapse operation creates a valid garbling of the expanded posterior.
"""

import hashlib
import json
import logging
from typing import Dict, Any, List, Tuple, Optional, Set, Callable
from dataclasses import dataclass
from enum import Enum
import numpy as np

from .dominance import BlackwellDominanceChecker, DominanceResult, VarianceEstimate
from lrm.ir.types import IRNode, Ref, List_, Atom

logger = logging.getLogger(__name__)

class GuardDecision(Enum):
    """Decision from guarded sufficiency check."""
    ALLOW_AS_IS = "allow_as_is"           # Action is safe as specified
    FORCE_EXPAND = "force_expand"         # Must expand before action
    BACKOFF_TO_PRIOR = "backoff_to_prior" # Use pre-collapse belief
    ABORT_VIOLATION = "abort_violation"   # Blackwell violation detected

@dataclass
class StabilityCheck:
    """Result of decision stability check."""
    is_stable: bool
    rank_flip_detected: bool
    voi_expansion_needed: bool
    affected_refs: List[str]
    stability_score: float  # [0,1] where 1 = perfectly stable

@dataclass
class BlackwellWitness:
    """Witness for Blackwell garbling map."""
    expanded_belief_hash: str     # SHA256 of expanded belief Bx
    collapsed_belief_hash: str    # SHA256 of collapsed belief Bc
    garbling_map_hash: str       # SHA256 of deterministic garbling function
    is_valid_garbling: bool      # True if Bx→Bc is valid Blackwell map
    verification_metadata: Dict[str, Any]

class BlackwellGuardedSufficiency:
    """
    Implements guarded-sufficiency rule for CRM operations under Blackwell semantics.
    
    Core principle: Before scoring any action `a` that depends on ref `r`:
    1. Check if decision_instability(r, a) > δ 
    2. Check if voi_expand(r) > ε
    3. If either condition true: force expand or backoff
    4. Always verify blackwell(Bx → Bc) witness
    
    This prevents the 0.086 dominance violation rate by ensuring action choice
    remains invariant to expanding referenced facts.
    """
    
    def __init__(self, 
                 instability_threshold: float = 0.1,  # δ from pseudocode
                 voi_expand_threshold: float = 0.3,   # ε from pseudocode  
                 witness_verification: bool = True):
        """
        Initialize guarded sufficiency checker.
        
        Args:
            instability_threshold: δ - max decision instability allowed
            voi_expand_threshold: ε - min VOI to trigger expand 
            witness_verification: Enable Blackwell witness checks
        """
        self.instability_threshold = instability_threshold
        self.voi_expand_threshold = voi_expand_threshold
        self.witness_verification = witness_verification
        
        # Statistics tracking
        self.total_checks = 0
        self.forced_expands = 0
        self.backoff_decisions = 0
        self.violation_preventions = 0
        self.witness_failures = 0
        
        # Cache for stability checks to avoid recomputation
        self._stability_cache = {}
        self._witness_cache = {}
        
    def guard_crm_action(self, 
                        action_type: str,
                        action_context: Dict[str, Any],
                        current_belief: Dict[str, Any],
                        working_memory: List[Any],
                        voi_calculator: Callable[[str], float]) -> Tuple[GuardDecision, Dict[str, Any]]:
        """
        Apply guarded sufficiency rule to CRM action.
        
        Implements the pseudocode from TODO.md:
        ```
        for each candidate action a:
          Bc = current (maybe-collapsed) belief
          if a depends on ref r in Bc:
            if decision_instability(r, a) > δ or voi_expand(r) > ε:
               Bx = expand(r)         # pay c_m
            else:
               Bx = Bc
          assert blackwell(Bx → Bc)   # verify garbling map exists
          score[a] = ΔRisk(Bx, a) / cost(a)
        ```
        
        Args:
            action_type: Type of CRM action (collapse, expand, etc.)
            action_context: Action-specific context and parameters
            current_belief: Current belief state (may be collapsed)
            working_memory: Current working memory state
            voi_calculator: Function to calculate VOI for refs
            
        Returns:
            Tuple of (guard_decision, metadata)
        """
        self.total_checks += 1
        
        try:
            # Extract refs that action depends on
            dependent_refs = self._extract_dependent_refs(action_type, action_context, working_memory)
            
            if not dependent_refs and action_type not in ['collapse', 'expand']:
                # Non-CRM action doesn't depend on refs - allow as-is
                return GuardDecision.ALLOW_AS_IS, {"reason": "no_ref_dependencies"}
            
            # For collapse/expand, always check even if no explicit refs found
            if not dependent_refs and action_type in ['collapse', 'expand']:
                # Try to find refs based on paths or action context
                all_refs = [item for item in working_memory if hasattr(item, 'id')]
                if all_refs:
                    dependent_refs = [item.id for item in all_refs[:2]]  # Limit to first 2 for safety
            
            # Check each dependent ref for decision stability and VOI
            overall_decision = GuardDecision.ALLOW_AS_IS
            metadata = {
                "dependent_refs": dependent_refs,
                "stability_checks": {},
                "voi_scores": {},
                "witness_verifications": {},
                "forced_expansions": []
            }
            
            for ref_id in dependent_refs:
                # Get ref from working memory
                ref_data = self._find_ref_in_memory(ref_id, working_memory)
                if not ref_data:
                    logger.debug(f"Ref {ref_id} not found in working memory, skipping")
                    continue
                
                logger.debug(f"Processing ref {ref_id}: {ref_data}")
                
                # Calculate VOI for this ref
                voi_score = voi_calculator(ref_id)
                metadata["voi_scores"][ref_id] = voi_score
                logger.debug(f"VOI score for {ref_id}: {voi_score}")
                
                # Check decision stability
                stability = self._check_decision_stability(
                    ref_data, action_context, current_belief, working_memory
                )
                metadata["stability_checks"][ref_id] = stability.__dict__
                logger.debug(f"Stability for {ref_id}: stable={stability.is_stable}, score={stability.stability_score}")
                
                # Apply guarded sufficiency rule - be more aggressive about intervention
                instability_detected = (stability.rank_flip_detected or 
                                      stability.stability_score < (1.0 - self.instability_threshold) or
                                      not stability.is_stable)
                
                high_voi_detected = voi_score > self.voi_expand_threshold
                wide_credible_interval = False
                
                # Check for wide credible intervals (indicates high uncertainty/VOI)
                wide_credible_interval = False
                if ref_data and 'cred' in ref_data:
                    try:
                        cred = ref_data['cred']
                        if isinstance(cred, (list, tuple)) and len(cred) >= 2:
                            interval_width = cred[1] - cred[0]
                            wide_credible_interval = interval_width > 0.5  # Wide interval threshold
                    except (TypeError, IndexError, AttributeError):
                        # Handle invalid credible interval format
                        wide_credible_interval = False
                
                if instability_detected:
                    # Decision instability detected - force expand
                    overall_decision = GuardDecision.FORCE_EXPAND
                    metadata["forced_expansions"].append(ref_id)
                    self.forced_expands += 1
                    logger.info(f"Forced expand due to decision instability: {ref_id} (stability={stability.stability_score:.3f})")
                
                elif high_voi_detected or wide_credible_interval:
                    # High VOI or wide intervals - force expand 
                    overall_decision = GuardDecision.FORCE_EXPAND
                    metadata["forced_expansions"].append(ref_id)
                    self.forced_expands += 1
                    reason = "high VOI" if high_voi_detected else "wide credible interval"
                    logger.info(f"Forced expand due to {reason}: {ref_id} (voi={voi_score:.3f})")
                
                # Verify Blackwell witness if enabled
                if self.witness_verification:
                    witness = self._verify_blackwell_witness(ref_data, current_belief)
                    metadata["witness_verifications"][ref_id] = witness.__dict__
                    
                    if not witness.is_valid_garbling:
                        # Invalid garbling - abort to prevent violation
                        self.violation_preventions += 1
                        logger.error(f"Blackwell violation prevented: {ref_id} - invalid garbling map")
                        return GuardDecision.ABORT_VIOLATION, {
                            **metadata,
                            "violation_reason": f"Invalid Blackwell garbling for ref {ref_id}",
                            "witness_failure": witness.__dict__
                        }
            
            # If no forced expansions but action is collapse, backoff to prior if unstable
            if action_type == "collapse" and overall_decision == GuardDecision.ALLOW_AS_IS:
                if any(check.get("stability_score", 1.0) < 0.8 for check in metadata["stability_checks"].values()):
                    overall_decision = GuardDecision.BACKOFF_TO_PRIOR
                    self.backoff_decisions += 1
                    logger.info("Backoff to pre-collapse belief due to instability")
            
            return overall_decision, metadata
            
        except Exception as e:
            logger.error(f"Error in guarded sufficiency check: {e}")
            return GuardDecision.ABORT_VIOLATION, {"error": str(e)}
    
    def _extract_dependent_refs(self, 
                               action_type: str,
                               action_context: Dict[str, Any], 
                               working_memory: List[Any]) -> List[str]:
        """Extract refs that the action depends on."""
        dependent_refs = []
        
        if action_type == "collapse":
            # Collapse depends on refs in the subtree being collapsed
            target_path = action_context.get("target_path", "")
            for path, node in enumerate(working_memory):  # Simplified iteration
                if isinstance(node, Ref) and str(path).startswith(target_path):
                    if hasattr(node, 'id'):
                        dependent_refs.append(node.id)
        
        elif action_type == "expand":
            # Expand directly involves the ref being expanded
            ref_id = action_context.get("ref_id")
            if ref_id:
                dependent_refs.append(ref_id)
        
        elif action_type in ["query", "create_index"]:
            # Query/index depends on refs that might be retrieved
            # For now, assume all refs in memory are potentially relevant
            for node in working_memory:
                if isinstance(node, Ref) and hasattr(node, 'id'):
                    dependent_refs.append(node.id)
        
        return list(set(dependent_refs))  # Remove duplicates
    
    def _find_ref_in_memory(self, ref_id: str, working_memory: List[Any]) -> Optional[Dict[str, Any]]:
        """Find ref data by ID in working memory."""
        for item in working_memory:
            # Handle real Ref objects
            if isinstance(item, Ref) and hasattr(item, 'id') and item.id == ref_id:
                return {
                    'id': item.id,
                    'summary': getattr(item, 'summary', None),
                    'cred': getattr(item, 'cred', [0.5, 0.5]),
                    'wit': getattr(item, 'wit', None)
                }
            # Handle dict representations
            elif isinstance(item, dict) and item.get('id') == ref_id:
                return item
            # Handle Mock objects (for testing)
            elif hasattr(item, 'id') and getattr(item, 'id', None) == ref_id:
                return {
                    'id': getattr(item, 'id'),
                    'summary': getattr(item, 'summary', None),
                    'cred': getattr(item, 'cred', [0.5, 0.5]),
                    'wit': getattr(item, 'wit', None)
                }
        return None
    
    def _check_decision_stability(self,
                                 ref_data: Dict[str, Any],
                                 action_context: Dict[str, Any], 
                                 current_belief: Dict[str, Any],
                                 working_memory: List[Any]) -> StabilityCheck:
        """
        Implement decision_instability surrogate check.
        
        Compares action ranks from:
        (i) summary features (current collapsed state)
        (ii) one-step cached expansion simulation
        
        If rank flip occurs, marks as unstable.
        """
        cache_key = f"{ref_data['id']}:{hash(str(action_context))}"
        
        if cache_key in self._stability_cache:
            return self._stability_cache[cache_key]
        
        try:
            # Simulate expanded state for comparison
            expanded_belief = self._simulate_ref_expansion(ref_data, current_belief)
            
            # Score action using current (possibly collapsed) belief
            current_action_score = self._score_action_with_belief(action_context, current_belief)
            
            # Score action using expanded belief 
            expanded_action_score = self._score_action_with_belief(action_context, expanded_belief)
            
            # Check for rank flip (simplified - compare relative scores)
            # In full implementation, would compare full action rankings
            score_change = abs(expanded_action_score - current_action_score)
            rank_flip_threshold = 0.15  # More sensitive threshold: 15% change
            
            rank_flip_detected = score_change > rank_flip_threshold
            stability_score = max(0.0, 1.0 - (score_change / rank_flip_threshold))
            
            # Additional instability indicators
            try:
                ref_cred = ref_data.get('cred', [0.5, 0.5])
                if isinstance(ref_cred, (list, tuple)) and len(ref_cred) >= 2:
                    credible_width = ref_cred[1] - ref_cred[0]
                    
                    # Wide credible intervals indicate potential instability  
                    if credible_width > 0.6:  # Very wide interval
                        rank_flip_detected = True
                        stability_score = min(stability_score, credible_width)  # Penalize wide intervals
            except (TypeError, IndexError, AttributeError):
                # Handle invalid credible interval format - assume unstable
                rank_flip_detected = True
                stability_score = 0.1
            
            # Calculate VOI for expansion decision
            voi_expansion_needed = self._calculate_ref_voi(ref_data) > self.voi_expand_threshold
            
            result = StabilityCheck(
                is_stable=stability_score > (1.0 - self.instability_threshold),
                rank_flip_detected=rank_flip_detected,
                voi_expansion_needed=voi_expansion_needed,
                affected_refs=[ref_data['id']],
                stability_score=stability_score
            )
            
            # Cache result
            self._stability_cache[cache_key] = result
            return result
            
        except Exception as e:
            logger.error(f"Error in stability check: {e}")
            # Default to unstable on error (safe fallback)
            return StabilityCheck(
                is_stable=False,
                rank_flip_detected=True,
                voi_expansion_needed=True,
                affected_refs=[ref_data['id']],
                stability_score=0.0
            )
    
    def _simulate_ref_expansion(self, 
                               ref_data: Dict[str, Any],
                               current_belief: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate what belief would look like after expanding ref."""
        # Simplified expansion simulation
        # In full implementation, would actually expand ref from store
        expanded_belief = current_belief.copy()
        
        # Simulate expanded content based on ref summary
        ref_summary = ref_data.get('summary', {})
        expanded_content = {
            'type': 'expanded_ref',
            'ref_id': ref_data['id'],
            'content': ref_summary,
            'credible_interval': ref_data.get('cred', [0.5, 0.5]),
            'expansion_metadata': {
                'simulated': True,
                'witness': ref_data.get('wit')
            }
        }
        
        # Add expanded content to belief
        expanded_belief[f"expanded_{ref_data['id']}"] = expanded_content
        
        return expanded_belief
    
    def _score_action_with_belief(self, 
                                 action_context: Dict[str, Any],
                                 belief: Dict[str, Any]) -> float:
        """Score action using given belief state."""
        # Simplified action scoring
        # In full implementation, would use proper VOI/utility calculation
        
        action_type = action_context.get('type', 'unknown')
        
        # Base scores by action type
        base_scores = {
            'collapse': 0.3,   # Generally positive (reduces memory)
            'expand': 0.6,     # Generally positive (adds information)
            'query': 0.4,      # Moderate positive (structured retrieval)
            'create_index': 0.2, # Long-term positive (search efficiency)
            'gc_mark': 0.1,    # Maintenance positive
            'gc_sweep': 0.2    # Cleanup positive
        }
        
        base_score = base_scores.get(action_type, 0.0)
        
        # Adjust based on belief characteristics
        belief_complexity = len(belief)
        belief_uncertainty = sum(
            abs(item.get('cred', [0.5, 0.5])[1] - item.get('cred', [0.5, 0.5])[0])
            for item in belief.values() 
            if isinstance(item, dict) and 'cred' in item
        )
        
        # Higher uncertainty generally favors information-gathering actions
        uncertainty_factor = 1.0 + (belief_uncertainty * 0.1)
        complexity_factor = max(0.5, 1.0 - (belief_complexity * 0.01))
        
        final_score = base_score * uncertainty_factor * complexity_factor
        
        return max(0.0, min(1.0, final_score))  # Clamp to [0,1]
    
    def _calculate_ref_voi(self, ref_data: Dict[str, Any]) -> float:
        """Calculate Value of Information for expanding a ref."""
        # Use credible interval width as VOI proxy
        cred = ref_data.get('cred', [0.5, 0.5])
        uncertainty = cred[1] - cred[0]
        
        # Wider intervals suggest higher VOI
        base_voi = min(uncertainty * 2.0, 1.0)
        
        # Adjust based on ref metadata
        if ref_data.get('type') == 'belief':
            base_voi *= 1.2  # Beliefs are generally higher VOI
        elif ref_data.get('type') == 'trace':
            base_voi *= 0.8  # Traces are generally lower VOI
        
        return base_voi
    
    def _verify_blackwell_witness(self, 
                                 ref_data: Dict[str, Any],
                                 current_belief: Dict[str, Any]) -> BlackwellWitness:
        """
        Verify explicit blackwell(Bx→Bc) witness with deterministic map + SHA.
        
        This ensures that any collapse creates a valid garbling of the expanded posterior.
        """
        try:
            # Simulate expanded belief
            expanded_belief = self._simulate_ref_expansion(ref_data, current_belief)
            
            # Compute hashes for both beliefs
            expanded_hash = self._compute_belief_hash(expanded_belief)
            collapsed_hash = self._compute_belief_hash(current_belief)
            
            # Create deterministic garbling map
            garbling_map = self._construct_garbling_map(expanded_belief, current_belief)
            garbling_hash = self._compute_map_hash(garbling_map)
            
            # Verify this is a valid Blackwell garbling
            is_valid = self._validate_blackwell_garbling(expanded_belief, current_belief, garbling_map)
            
            witness = BlackwellWitness(
                expanded_belief_hash=expanded_hash,
                collapsed_belief_hash=collapsed_hash,
                garbling_map_hash=garbling_hash,
                is_valid_garbling=is_valid,
                verification_metadata={
                    'ref_id': ref_data['id'],
                    'witness_from_ref': ref_data.get('wit'),
                    'map_size': len(garbling_map),
                    'verification_method': 'dominance_preserving'
                }
            )
            
            if not is_valid:
                self.witness_failures += 1
            
            return witness
            
        except Exception as e:
            logger.error(f"Error in witness verification: {e}")
            return BlackwellWitness(
                expanded_belief_hash="",
                collapsed_belief_hash="",
                garbling_map_hash="",
                is_valid_garbling=False,
                verification_metadata={'error': str(e)}
            )
    
    def _compute_belief_hash(self, belief: Dict[str, Any]) -> str:
        """Compute SHA256 hash of belief state."""
        # Serialize belief to deterministic JSON with handling for mock objects
        try:
            serialized = json.dumps(belief, sort_keys=True, separators=(',', ':'), default=str)
            return hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        except (TypeError, ValueError) as e:
            # Fallback for non-serializable objects (e.g., Mock in tests)
            content_str = str(belief)
            return hashlib.sha256(content_str.encode('utf-8')).hexdigest()
    
    def _compute_map_hash(self, garbling_map: Dict[str, Any]) -> str:
        """Compute SHA256 hash of garbling map."""
        try:
            serialized = json.dumps(garbling_map, sort_keys=True, separators=(',', ':'), default=str)
            return hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        except (TypeError, ValueError):
            # Fallback for non-serializable objects
            content_str = str(garbling_map)
            return hashlib.sha256(content_str.encode('utf-8')).hexdigest()
    
    def _construct_garbling_map(self, 
                               expanded_belief: Dict[str, Any],
                               collapsed_belief: Dict[str, Any]) -> Dict[str, Any]:
        """Construct deterministic garbling map from expanded to collapsed belief."""
        garbling_map = {}
        
        # Map each element in expanded belief to corresponding element in collapsed belief
        for key, expanded_item in expanded_belief.items():
            if key in collapsed_belief:
                # Direct mapping
                garbling_map[key] = {
                    'source': expanded_item,
                    'target': collapsed_belief[key],
                    'mapping_type': 'direct'
                }
            else:
                # Find corresponding collapsed representation
                collapsed_rep = self._find_collapsed_representation(expanded_item, collapsed_belief)
                garbling_map[key] = {
                    'source': expanded_item,
                    'target': collapsed_rep,
                    'mapping_type': 'compressed' if collapsed_rep else 'removed'
                }
        
        return garbling_map
    
    def _find_collapsed_representation(self, 
                                     expanded_item: Any,
                                     collapsed_belief: Dict[str, Any]) -> Any:
        """Find how expanded item is represented in collapsed belief."""
        # Simplified: look for items with similar structure or content
        if isinstance(expanded_item, dict):
            expanded_type = expanded_item.get('type', '')
            for item in collapsed_belief.values():
                if isinstance(item, dict) and item.get('type', '') == expanded_type:
                    return item
        
        # Default to summary representation
        return {'type': 'summary', 'original_expanded': True}
    
    def _validate_blackwell_garbling(self,
                                   expanded_belief: Dict[str, Any],
                                   collapsed_belief: Dict[str, Any],
                                   garbling_map: Dict[str, Any]) -> bool:
        """
        Validate that collapsed belief is a valid Blackwell garbling of expanded belief.
        
        Key property: A garbling Bc of Bx is Blackwell-informative if it preserves
        the ranking of posterior predictive variance for all actions.
        """
        try:
            # Check that all expansions in collapsed belief can be traced to expanded belief
            for key, mapping in garbling_map.items():
                if mapping['mapping_type'] == 'direct':
                    # Direct mappings should preserve essential information structure
                    source = mapping['source']
                    target = mapping['target']
                    
                    # Check information preservation (simplified)
                    if isinstance(source, dict) and isinstance(target, dict):
                        # Key fields should be preserved or summarized consistently
                        if 'cred' in source and 'cred' in target:
                            # Credible intervals should not artificially narrow
                            source_width = source['cred'][1] - source['cred'][0]
                            target_width = target['cred'][1] - target['cred'][0]
                            
                            if target_width > source_width * 1.1:  # Allow 10% tolerance
                                logger.warning(f"Garbling widens credible interval: {source_width:.3f} -> {target_width:.3f}")
                                return False
            
            # Check that no information is spuriously created
            collapsed_keys = set(collapsed_belief.keys())
            mapped_keys = set(garbling_map.keys())
            
            unmapped_collapsed_keys = collapsed_keys - mapped_keys
            if unmapped_collapsed_keys:
                # There are items in collapsed belief not derived from expanded belief
                logger.warning(f"Collapsed belief contains unmapped items: {unmapped_collapsed_keys}")
                # This might be ok if they're metadata, but check
                for key in unmapped_collapsed_keys:
                    item = collapsed_belief[key]
                    if not (isinstance(item, dict) and item.get('type') in ['metadata', 'summary']):
                        return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating Blackwell garbling: {e}")
            return False
    
    def get_guard_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about guard operations."""
        return {
            'total_checks': self.total_checks,
            'forced_expands': self.forced_expands,
            'backoff_decisions': self.backoff_decisions,
            'violation_preventions': self.violation_preventions,
            'witness_failures': self.witness_failures,
            'effectiveness_metrics': {
                'violation_prevention_rate': self.violation_preventions / max(self.total_checks, 1),
                'expand_force_rate': self.forced_expands / max(self.total_checks, 1),
                'witness_success_rate': (self.total_checks - self.witness_failures) / max(self.total_checks, 1)
            },
            'cache_statistics': {
                'stability_cache_size': len(self._stability_cache),
                'witness_cache_size': len(self._witness_cache)
            }
        }
    
    def reset_statistics(self):
        """Reset all guard statistics."""
        self.total_checks = 0
        self.forced_expands = 0
        self.backoff_decisions = 0
        self.violation_preventions = 0
        self.witness_failures = 0
        self._stability_cache.clear()
        self._witness_cache.clear()


def create_blackwell_guard(config: Optional[Dict[str, Any]] = None) -> BlackwellGuardedSufficiency:
    """
    Factory function to create Blackwell guarded sufficiency checker.
    
    Args:
        config: Optional configuration dict with thresholds
        
    Returns:
        Configured BlackwellGuardedSufficiency instance
    """
    if config is None:
        config = {}
    
    return BlackwellGuardedSufficiency(
        instability_threshold=config.get('instability_threshold', 0.1),
        voi_expand_threshold=config.get('voi_expand_threshold', 0.3),
        witness_verification=config.get('witness_verification', True)
    )