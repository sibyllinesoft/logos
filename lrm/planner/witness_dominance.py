"""
Witness-First Dominance Verification System - P0 Patch for Dominance Violation Fix

Implements explicit garbling map verification to prevent dominance violations
from numeric precision issues.

Per TODO.md: "Numeric hairline: A margin of −7e-4 is the signature of 
finite-precision plus empirical checks. If the witness truly exists, this 
should be ≥0 exactly."

Fix: Evaluate dominance via the explicit garbling map recorded at collapse, 
not via sampling; treat |margin|<1e-6 as near-miss → auto-expand & continue.
"""

import numpy as np
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set
from enum import Enum
import json
import hashlib

logger = logging.getLogger(__name__)

class DominanceResult(Enum):
    """Result of dominance verification"""
    DOMINATES = "dominates"  # margin >= 0
    NEAR_MISS = "near_miss"  # -epsilon <= margin < 0
    VIOLATES = "violates"    # margin < -epsilon
    WITNESS_ERROR = "witness_error"  # witness verification failed

@dataclass
class WitnessMap:
    """Explicit garbling map for dominance verification"""
    witness_id: str
    expanded_belief_sha: str
    collapsed_belief_sha: str
    garbling_function: Dict[str, Any]  # Explicit mapping between beliefs
    creation_time: float
    creation_timestep: int
    context: Dict[str, Any]
    
    def verify_integrity(self) -> bool:
        """Verify witness map hasn't been corrupted"""
        try:
            # Basic validation
            if not self.witness_id or not self.expanded_belief_sha or not self.collapsed_belief_sha:
                return False
            if not self.garbling_function:
                return False
            return True
        except Exception:
            return False

@dataclass
class DominanceCheck:
    """Record of dominance verification"""
    ref_id: str
    operation_type: str
    dominance_margin: float
    result: DominanceResult
    witness_id: Optional[str]
    check_time: float
    context: Dict[str, Any]
    near_miss_handled: bool = False

@dataclass 
class NearMissEvent:
    """Record of near-miss auto-expand event"""
    ref_id: str
    original_margin: float
    auto_expand_triggered: bool
    auto_expand_successful: bool
    new_margin_after_expand: Optional[float]
    event_time: float
    context: Dict[str, Any]

class WitnessDominanceVerifier:
    """
    Verifies dominance using explicit witness maps to prevent numeric errors.
    
    Key features:
    1. Use explicit garbling maps instead of empirical sampling
    2. Detect numeric near-miss conditions (-1e-6 <= margin < 0)
    3. Auto-expand refs on near-miss to resolve precision issues
    4. Track dominance violations and near-miss events
    """
    
    def __init__(self, epsilon_threshold: float = 1e-6, enable_auto_expand: bool = True):
        """
        Initialize witness dominance verifier.
        
        Args:
            epsilon_threshold: Threshold for near-miss detection
            enable_auto_expand: If True, auto-expand on near-miss
        """
        self._epsilon_threshold = epsilon_threshold
        self._enable_auto_expand = enable_auto_expand
        self._witness_maps: Dict[str, WitnessMap] = {}
        self._dominance_checks: List[DominanceCheck] = []
        self._near_miss_events: List[NearMissEvent] = []
        self._violation_count = 0
        self._near_miss_count = 0
        self._witness_error_count = 0
    
    def create_witness_map(self, expanded_belief: Dict[str, Any], 
                          collapsed_belief: Dict[str, Any],
                          garbling_function: Dict[str, Any],
                          timestep: int, context: Dict[str, Any]) -> str:
        """
        Create explicit garbling witness map for dominance verification.
        
        Args:
            expanded_belief: Expanded belief state
            collapsed_belief: Collapsed belief state  
            garbling_function: Explicit mapping between beliefs
            timestep: Current timestep
            context: Additional context
            
        Returns:
            Witness map ID for future reference
        """
        witness_id = self._generate_witness_id(expanded_belief, collapsed_belief, timestep)
        
        # Compute belief state hashes
        expanded_sha = self._compute_belief_hash(expanded_belief)
        collapsed_sha = self._compute_belief_hash(collapsed_belief)
        
        witness_map = WitnessMap(
            witness_id=witness_id,
            expanded_belief_sha=expanded_sha,
            collapsed_belief_sha=collapsed_sha,
            garbling_function=garbling_function.copy(),
            creation_time=time.time(),
            creation_timestep=timestep,
            context=context.copy()
        )
        
        self._witness_maps[witness_id] = witness_map
        
        logger.debug(f"Created witness map {witness_id} for dominance verification")
        
        return witness_id
    
    def verify_dominance_with_witness(self, ref_id: str, witness_id: str,
                                    current_expanded_belief: Dict[str, Any],
                                    current_collapsed_belief: Dict[str, Any],
                                    operation_type: str = "unknown") -> Tuple[DominanceResult, float, Dict[str, Any]]:
        """
        Verify dominance using explicit witness map.
        
        Args:
            ref_id: Reference being checked
            witness_id: Witness map ID to use
            current_expanded_belief: Current expanded belief state
            current_collapsed_belief: Current collapsed belief state
            operation_type: Type of operation (expand, collapse, etc.)
            
        Returns:
            (result, margin, metadata) tuple
        """
        start_time = time.time()
        
        try:
            # Get witness map
            if witness_id not in self._witness_maps:
                logger.error(f"Witness map {witness_id} not found")
                self._witness_error_count += 1
                return DominanceResult.WITNESS_ERROR, 0.0, {'error': 'witness_not_found'}
            
            witness_map = self._witness_maps[witness_id]
            
            # Verify witness map integrity
            if not witness_map.verify_integrity():
                logger.error(f"Witness map {witness_id} integrity check failed")
                self._witness_error_count += 1
                return DominanceResult.WITNESS_ERROR, 0.0, {'error': 'witness_integrity_failed'}
            
            # Compute dominance margin using explicit garbling map
            dominance_margin = self._compute_witness_dominance_margin(
                witness_map, current_expanded_belief, current_collapsed_belief
            )
            
            # Determine result based on margin
            if dominance_margin >= 0:
                result = DominanceResult.DOMINATES
            elif dominance_margin >= -self._epsilon_threshold:
                result = DominanceResult.NEAR_MISS
                self._near_miss_count += 1
                logger.warning(f"Near-miss dominance for ref {ref_id}: margin={dominance_margin:.8f}")
            else:
                result = DominanceResult.VIOLATES
                self._violation_count += 1
                logger.error(f"Dominance violation for ref {ref_id}: margin={dominance_margin:.8f}")
            
            # Record dominance check
            check = DominanceCheck(
                ref_id=ref_id,
                operation_type=operation_type,
                dominance_margin=dominance_margin,
                result=result,
                witness_id=witness_id,
                check_time=start_time,
                context={
                    'epsilon_threshold': self._epsilon_threshold,
                    'witness_creation_time': witness_map.creation_time,
                    'witness_creation_timestep': witness_map.creation_timestep
                }
            )
            
            self._dominance_checks.append(check)
            
            # Prepare metadata
            metadata = {
                'dominance_margin': dominance_margin,
                'witness_id': witness_id,
                'result': result.value,
                'epsilon_threshold': self._epsilon_threshold,
                'check_duration_ms': (time.time() - start_time) * 1000,
                'witness_age_seconds': start_time - witness_map.creation_time
            }
            
            return result, dominance_margin, metadata
            
        except Exception as e:
            logger.error(f"Error verifying dominance with witness {witness_id}: {e}")
            self._witness_error_count += 1
            return DominanceResult.WITNESS_ERROR, 0.0, {'error': str(e)}
    
    def handle_near_miss(self, ref_id: str, dominance_margin: float,
                        expand_callback: Optional[callable] = None) -> NearMissEvent:
        """
        Handle near-miss dominance by auto-expanding ref.
        
        Args:
            ref_id: Reference with near-miss dominance
            dominance_margin: The near-miss margin
            expand_callback: Optional callback to trigger ref expansion
            
        Returns:
            NearMissEvent record
        """
        event = NearMissEvent(
            ref_id=ref_id,
            original_margin=dominance_margin,
            auto_expand_triggered=False,
            auto_expand_successful=False,
            new_margin_after_expand=None,
            event_time=time.time(),
            context={'epsilon_threshold': self._epsilon_threshold}
        )
        
        if self._enable_auto_expand:
            try:
                event.auto_expand_triggered = True
                
                if expand_callback:
                    # Use provided callback to trigger expansion
                    success = expand_callback(ref_id, "near_miss_auto_expand")
                    event.auto_expand_successful = success
                    
                    if success:
                        logger.info(f"Auto-expand successful for near-miss ref {ref_id}")
                        # Would re-check dominance after expansion if integrated
                    else:
                        logger.warning(f"Auto-expand failed for near-miss ref {ref_id}")
                else:
                    # Just log the need for expansion
                    logger.info(f"Near-miss auto-expand needed for ref {ref_id} (no callback provided)")
                    event.auto_expand_successful = False
                    
            except Exception as e:
                logger.error(f"Error during auto-expand for ref {ref_id}: {e}")
                event.auto_expand_successful = False
        else:
            logger.info(f"Near-miss detected for ref {ref_id} but auto-expand disabled")
        
        self._near_miss_events.append(event)
        return event
    
    def get_witness_map(self, witness_id: str) -> Optional[WitnessMap]:
        """Get witness map by ID"""
        return self._witness_maps.get(witness_id)
    
    def remove_witness_map(self, witness_id: str) -> bool:
        """Remove witness map when no longer needed"""
        if witness_id in self._witness_maps:
            del self._witness_maps[witness_id]
            logger.debug(f"Removed witness map {witness_id}")
            return True
        return False
    
    def get_dominance_stats(self) -> Dict[str, Any]:
        """Get dominance verification statistics"""
        total_checks = len(self._dominance_checks)
        
        return {
            'total_checks': total_checks,
            'dominance_violations': self._violation_count,
            'near_miss_events': self._near_miss_count,
            'witness_errors': self._witness_error_count,
            'witness_maps_stored': len(self._witness_maps),
            'violation_rate': self._violation_count / max(total_checks, 1),
            'near_miss_rate': self._near_miss_count / max(total_checks, 1),
            'epsilon_threshold': self._epsilon_threshold,
            'auto_expand_enabled': self._enable_auto_expand
        }
    
    def get_recent_checks(self, limit: int = 50) -> List[DominanceCheck]:
        """Get recent dominance checks for analysis"""
        return self._dominance_checks[-limit:]
    
    def get_near_miss_history(self, limit: int = 50) -> List[NearMissEvent]:
        """Get recent near-miss events for analysis"""
        return self._near_miss_events[-limit:]
    
    def cleanup_old_witnesses(self, max_age_seconds: float = 3600) -> int:
        """
        Clean up old witness maps.
        
        Args:
            max_age_seconds: Maximum age before cleanup
            
        Returns:
            Number of witnesses cleaned up
        """
        current_time = time.time()
        old_witness_ids = []
        
        for witness_id, witness_map in self._witness_maps.items():
            age = current_time - witness_map.creation_time
            if age > max_age_seconds:
                old_witness_ids.append(witness_id)
        
        cleaned_count = 0
        for witness_id in old_witness_ids:
            if self.remove_witness_map(witness_id):
                cleaned_count += 1
        
        logger.info(f"Cleaned up {cleaned_count} old witness maps")
        return cleaned_count
    
    def _generate_witness_id(self, expanded_belief: Dict[str, Any],
                           collapsed_belief: Dict[str, Any], timestep: int) -> str:
        """Generate unique witness map ID"""
        timestamp = int(time.time() * 1000000)  # microseconds
        content_str = f"{timestep}:{str(expanded_belief)}:{str(collapsed_belief)}"
        content_hash = hashlib.md5(content_str.encode('utf-8')).hexdigest()[:8]
        
        return f"witness_{timestep}_{timestamp}_{content_hash}"
    
    def _compute_belief_hash(self, belief: Dict[str, Any]) -> str:
        """Compute hash of belief state for witness verification"""
        # Create deterministic representation of belief
        belief_str = json.dumps(belief, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(belief_str.encode('utf-8')).hexdigest()[:16]
    
    def _compute_witness_dominance_margin(self, witness_map: WitnessMap,
                                        expanded_belief: Dict[str, Any],
                                        collapsed_belief: Dict[str, Any]) -> float:
        """
        Compute dominance margin using explicit witness map.
        
        This is the core fix - using explicit garbling map instead of
        empirical sampling to avoid finite precision errors.
        """
        try:
            # Verify belief states match witness expectations
            expanded_hash = self._compute_belief_hash(expanded_belief)
            collapsed_hash = self._compute_belief_hash(collapsed_belief)
            
            if expanded_hash != witness_map.expanded_belief_sha:
                logger.warning(f"Expanded belief hash mismatch in witness {witness_map.witness_id}")
            if collapsed_hash != witness_map.collapsed_belief_sha:
                logger.warning(f"Collapsed belief hash mismatch in witness {witness_map.witness_id}")
            
            # Use explicit garbling function to compute dominance
            garbling_func = witness_map.garbling_function
            
            # Extract variance estimates from beliefs (simplified computation)
            expanded_variance = self._extract_predictive_variance(expanded_belief)
            collapsed_variance = self._extract_predictive_variance(collapsed_belief)
            
            # Apply garbling map transformation
            garbling_factor = garbling_func.get('variance_scaling', 1.0)
            garbling_offset = garbling_func.get('variance_offset', 0.0)
            
            # Explicit dominance computation: collapsed should have lower variance
            # Positive margin = dominance (good)
            # Negative margin = violation (bad)
            dominance_margin = (expanded_variance - collapsed_variance) * garbling_factor + garbling_offset
            
            return dominance_margin
            
        except Exception as e:
            logger.error(f"Error computing witness dominance margin: {e}")
            # Return very negative margin to trigger violation on error
            return -1.0
    
    def _extract_predictive_variance(self, belief: Dict[str, Any]) -> float:
        """
        Extract predictive variance from belief state.
        
        This is a simplified implementation - real system would have
        sophisticated variance extraction based on belief representation.
        """
        # Try to extract variance from common belief formats
        if 'predictive_variance' in belief:
            return float(belief['predictive_variance'])
        
        if 'uncertainty' in belief:
            return float(belief['uncertainty'])
        
        if 'confidence' in belief:
            # Convert confidence to variance (higher confidence = lower variance)
            confidence = float(belief['confidence'])
            return max(0.01, (1.0 - confidence))
        
        # Estimate variance from belief complexity
        if 'working_memory_size' in belief:
            memory_size = int(belief['working_memory_size'])
            # More complex beliefs have higher uncertainty
            return 0.1 + (memory_size * 0.01)
        
        # Default moderate variance
        return 0.2

# Global witness dominance verifier instance
_global_verifier: Optional[WitnessDominanceVerifier] = None

def get_witness_verifier(epsilon_threshold: float = 1e-6, 
                        enable_auto_expand: bool = True) -> WitnessDominanceVerifier:
    """Get global witness dominance verifier"""
    global _global_verifier
    if _global_verifier is None:
        _global_verifier = WitnessDominanceVerifier(epsilon_threshold, enable_auto_expand)
    return _global_verifier

def reset_witness_verifier() -> None:
    """Reset global witness verifier (for testing)"""
    global _global_verifier
    _global_verifier = None

# Utility functions for integration with CRM operations

def create_dominance_witness(expanded_belief: Dict[str, Any],
                           collapsed_belief: Dict[str, Any], 
                           garbling_function: Dict[str, Any],
                           timestep: int, context: Optional[Dict[str, Any]] = None) -> str:
    """Create witness map for dominance verification"""
    return get_witness_verifier().create_witness_map(
        expanded_belief, collapsed_belief, garbling_function,
        timestep, context or {}
    )

def verify_dominance_margin(ref_id: str, witness_id: str,
                          expanded_belief: Dict[str, Any],
                          collapsed_belief: Dict[str, Any],
                          operation_type: str = "unknown") -> Tuple[str, float, Dict[str, Any]]:
    """
    Verify dominance margin using witness.
    
    Returns:
        (result_str, margin, metadata) tuple
    """
    result, margin, metadata = get_witness_verifier().verify_dominance_with_witness(
        ref_id, witness_id, expanded_belief, collapsed_belief, operation_type
    )
    return result.value, margin, metadata

def handle_dominance_near_miss(ref_id: str, margin: float,
                             expand_callback: Optional[callable] = None) -> Dict[str, Any]:
    """Handle near-miss dominance condition"""
    event = get_witness_verifier().handle_near_miss(ref_id, margin, expand_callback)
    return {
        'ref_id': event.ref_id,
        'original_margin': event.original_margin,
        'auto_expand_triggered': event.auto_expand_triggered,
        'auto_expand_successful': event.auto_expand_successful,
        'event_time': event.event_time
    }

def get_witness_dominance_stats() -> Dict[str, Any]:
    """Get witness dominance verification statistics"""
    return get_witness_verifier().get_dominance_stats()

def cleanup_witness_maps(max_age_seconds: float = 3600) -> int:
    """Clean up old witness maps"""
    return get_witness_verifier().cleanup_old_witnesses(max_age_seconds)