"""
Calibrator Binding Safety System - P0 Patch for Dominance Violation Fix

Implements per-ref calibrator binding to prevent calibrator/index mismatches
that cause dominance violations.

Per TODO.md: "Calibrator/index mismatch: Per-bucket isotonic maps are keyed by 
{index_type, bucket}, but a ref expanded under bucket B was later scored using 
bucket A's map. That shrinks uncertainty and suppresses the forced-expand check."

Fix: Carry `calib_map_id` inside each `(ref ...)` and assert match on use.
"""

import time
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Set, Tuple
from enum import Enum

logger = logging.getLogger(__name__)

class CalibrationBindingError(Exception):
    """Raised when calibrator binding validation fails"""
    pass

class BindingAction(Enum):
    """Action to take when binding mismatch detected"""
    FORCE_EXPAND = "force_expand"
    REBIND_CALIBRATOR = "rebind_calibrator"
    ABORT_OPERATION = "abort_operation"

@dataclass
class CalibratorBinding:
    """Represents binding between ref and specific calibrator"""
    ref_id: str
    calib_map_id: str
    index_type: str
    bucket_id: str
    bound_at_timestep: int
    bound_at_time: float
    expansion_context: Dict[str, Any]
    
    def __post_init__(self):
        """Validate binding data"""
        if not self.ref_id or not self.calib_map_id:
            raise ValueError("ref_id and calib_map_id are required")
        if not self.index_type or not self.bucket_id:
            raise ValueError("index_type and bucket_id are required")

@dataclass
class BindingViolation:
    """Record of calibrator binding violation"""
    ref_id: str
    expected_calib_map_id: str
    actual_calib_map_id: str
    violation_time: float
    context: Dict[str, Any]
    action_taken: BindingAction
    
class CalibratorBindingManager:
    """
    Manages calibrator bindings to prevent index/calibrator mismatches.
    
    Key features:
    1. Bind exact calibrator map ID to each ref at expansion time
    2. Verify calibrator hasn't changed when ref is used
    3. Force re-expansion if calibrator mismatch detected
    4. Track violations and binding statistics
    """
    
    def __init__(self, enable_strict_validation: bool = True):
        """
        Initialize calibrator binding manager.
        
        Args:
            enable_strict_validation: If True, enforce strict binding validation
        """
        self._ref_bindings: Dict[str, CalibratorBinding] = {}
        self._binding_violations: List[BindingViolation] = []
        self._calibrator_maps: Dict[str, Dict[str, Any]] = {}
        self._enable_strict_validation = enable_strict_validation
        self._forced_expands: Set[str] = set()
        self._violation_count = 0
        self._binding_count = 0
    
    def bind_ref_to_calibrator(self, ref_id: str, index_type: str, 
                              bucket_id: str, calibrator_map: Dict[str, Any],
                              timestep: int, context: Dict[str, Any]) -> str:
        """
        Bind ref to specific calibrator map at expansion time.
        
        Args:
            ref_id: Reference ID being expanded
            index_type: Type of index (time_key, entity_key, etc.)
            bucket_id: Bucket identifier within index type
            calibrator_map: Current calibrator map data
            timestep: Current timestep
            context: Additional context for binding
            
        Returns:
            Calibrator map ID for storage in ref
        """
        # Generate unique calibrator map ID
        calib_map_id = self._generate_calibrator_map_id(index_type, bucket_id, calibrator_map)
        
        # Store calibrator map data
        self._calibrator_maps[calib_map_id] = {
            'index_type': index_type,
            'bucket_id': bucket_id,
            'calibrator_data': calibrator_map.copy(),
            'created_at': time.time(),
            'timestep': timestep
        }
        
        # Create binding
        binding = CalibratorBinding(
            ref_id=ref_id,
            calib_map_id=calib_map_id,
            index_type=index_type,
            bucket_id=bucket_id,
            bound_at_timestep=timestep,
            bound_at_time=time.time(),
            expansion_context=context.copy()
        )
        
        self._ref_bindings[ref_id] = binding
        self._binding_count += 1
        
        logger.info(f"Bound ref {ref_id} to calibrator {calib_map_id} (type:{index_type}, bucket:{bucket_id})")
        
        return calib_map_id
    
    def validate_ref_binding(self, ref_id: str, current_calib_map_id: str,
                           current_calibrator_map: Dict[str, Any]) -> Tuple[bool, Optional[BindingAction]]:
        """
        Validate that ref's calibrator binding is still valid.
        
        Args:
            ref_id: Reference ID to validate
            current_calib_map_id: Current calibrator map ID from lookup
            current_calibrator_map: Current calibrator map data
            
        Returns:
            (is_valid, recommended_action) tuple
        """
        if ref_id not in self._ref_bindings:
            if self._enable_strict_validation:
                logger.warning(f"No binding found for ref {ref_id} - ref was not properly bound")
                return False, BindingAction.FORCE_EXPAND
            else:
                # Allow unbound refs in non-strict mode
                return True, None
        
        binding = self._ref_bindings[ref_id]
        
        # Check if calibrator map ID matches
        if binding.calib_map_id != current_calib_map_id:
            # Mismatch detected - calibrator changed since binding
            violation = BindingViolation(
                ref_id=ref_id,
                expected_calib_map_id=binding.calib_map_id,
                actual_calib_map_id=current_calib_map_id,
                violation_time=time.time(),
                context={
                    'binding_timestep': binding.bound_at_timestep,
                    'binding_time': binding.bound_at_time,
                    'index_type': binding.index_type,
                    'bucket_id': binding.bucket_id
                },
                action_taken=BindingAction.FORCE_EXPAND
            )
            
            self._binding_violations.append(violation)
            self._violation_count += 1
            
            logger.warning(f"Calibrator binding violation for ref {ref_id}")
            logger.warning(f"Expected calibrator: {binding.calib_map_id}")
            logger.warning(f"Current calibrator: {current_calib_map_id}")
            
            return False, BindingAction.FORCE_EXPAND
        
        # Validate calibrator map content hasn't materially changed
        stored_map = self._calibrator_maps.get(binding.calib_map_id)
        if stored_map and current_calibrator_map:
            if not self._calibrator_maps_equivalent(
                stored_map['calibrator_data'], 
                current_calibrator_map
            ):
                logger.warning(f"Calibrator map content changed for {binding.calib_map_id}")
                return False, BindingAction.REBIND_CALIBRATOR
        
        return True, None
    
    def force_expand_ref(self, ref_id: str, reason: str) -> bool:
        """
        Mark ref for forced expansion due to binding violation.
        
        Args:
            ref_id: Reference to force expand
            reason: Reason for forced expansion
            
        Returns:
            True if successfully marked for expansion
        """
        if ref_id not in self._forced_expands:
            self._forced_expands.add(ref_id)
            logger.info(f"Marked ref {ref_id} for forced expansion: {reason}")
            return True
        return False
    
    def is_ref_forced_expand(self, ref_id: str) -> bool:
        """Check if ref is marked for forced expansion"""
        return ref_id in self._forced_expands
    
    def clear_forced_expand(self, ref_id: str) -> None:
        """Clear forced expansion flag after expansion completed"""
        self._forced_expands.discard(ref_id)
    
    def rebind_ref_calibrator(self, ref_id: str, new_calib_map_id: str,
                             new_calibrator_map: Dict[str, Any],
                             timestep: int) -> bool:
        """
        Rebind ref to new calibrator after validation failure.
        
        Args:
            ref_id: Reference to rebind
            new_calib_map_id: New calibrator map ID
            new_calibrator_map: New calibrator map data
            timestep: Current timestep
            
        Returns:
            True if successfully rebound
        """
        if ref_id not in self._ref_bindings:
            logger.error(f"Cannot rebind ref {ref_id} - no existing binding found")
            return False
        
        old_binding = self._ref_bindings[ref_id]
        
        # Store new calibrator map
        self._calibrator_maps[new_calib_map_id] = {
            'index_type': old_binding.index_type,
            'bucket_id': old_binding.bucket_id,
            'calibrator_data': new_calibrator_map.copy(),
            'created_at': time.time(),
            'timestep': timestep,
            'rebound_from': old_binding.calib_map_id
        }
        
        # Update binding
        new_binding = CalibratorBinding(
            ref_id=ref_id,
            calib_map_id=new_calib_map_id,
            index_type=old_binding.index_type,
            bucket_id=old_binding.bucket_id,
            bound_at_timestep=timestep,
            bound_at_time=time.time(),
            expansion_context=old_binding.expansion_context.copy()
        )
        
        self._ref_bindings[ref_id] = new_binding
        
        logger.info(f"Rebound ref {ref_id} from {old_binding.calib_map_id} to {new_calib_map_id}")
        
        return True
    
    def get_ref_binding(self, ref_id: str) -> Optional[CalibratorBinding]:
        """Get current binding for ref"""
        return self._ref_bindings.get(ref_id)
    
    def remove_ref_binding(self, ref_id: str) -> bool:
        """Remove binding when ref is collapsed or removed"""
        if ref_id in self._ref_bindings:
            del self._ref_bindings[ref_id]
            self._forced_expands.discard(ref_id)
            logger.debug(f"Removed binding for ref {ref_id}")
            return True
        return False
    
    def get_binding_stats(self) -> Dict[str, Any]:
        """Get calibrator binding statistics"""
        return {
            'total_bindings': self._binding_count,
            'active_bindings': len(self._ref_bindings),
            'binding_violations': self._violation_count,
            'forced_expands_pending': len(self._forced_expands),
            'calibrator_maps_stored': len(self._calibrator_maps)
        }
    
    def get_violation_history(self, limit: int = 50) -> List[BindingViolation]:
        """Get recent binding violations for analysis"""
        return self._binding_violations[-limit:]
    
    def cleanup_old_bindings(self, max_age_seconds: float = 3600) -> int:
        """
        Clean up old bindings and calibrator maps.
        
        Args:
            max_age_seconds: Maximum age before cleanup
            
        Returns:
            Number of items cleaned up
        """
        current_time = time.time()
        cleaned_count = 0
        
        # Clean up old calibrator maps
        old_map_ids = []
        for map_id, map_data in self._calibrator_maps.items():
            age = current_time - map_data['created_at']
            if age > max_age_seconds:
                # Check if any active binding references this map
                map_in_use = any(
                    binding.calib_map_id == map_id 
                    for binding in self._ref_bindings.values()
                )
                if not map_in_use:
                    old_map_ids.append(map_id)
        
        for map_id in old_map_ids:
            del self._calibrator_maps[map_id]
            cleaned_count += 1
        
        # Clean up old bindings for refs that no longer exist
        # (This would require integration with actual ref tracking)
        
        logger.info(f"Cleaned up {cleaned_count} old calibrator maps")
        return cleaned_count
    
    def _generate_calibrator_map_id(self, index_type: str, bucket_id: str,
                                   calibrator_map: Dict[str, Any]) -> str:
        """Generate unique ID for calibrator map"""
        # Include timestamp and content hash for uniqueness
        timestamp = int(time.time() * 1000000)  # microseconds
        content_str = f"{index_type}:{bucket_id}:{str(sorted(calibrator_map.items()))}"
        content_hash = hashlib.md5(content_str.encode('utf-8')).hexdigest()[:8]
        
        return f"calib_{index_type}_{bucket_id}_{timestamp}_{content_hash}"
    
    def _calibrator_maps_equivalent(self, map1: Dict[str, Any], 
                                   map2: Dict[str, Any]) -> bool:
        """
        Check if two calibrator maps are functionally equivalent.
        
        Allows for small numerical differences due to updates but detects
        material changes that would affect calibration.
        """
        # Check if keys match
        if set(map1.keys()) != set(map2.keys()):
            return False
        
        # Check for material differences in calibration parameters
        tolerance = 0.001  # 0.1% tolerance for numerical differences
        
        for key in map1.keys():
            val1, val2 = map1[key], map2[key]
            
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                if abs(val1 - val2) > tolerance:
                    return False
            elif val1 != val2:
                return False
        
        return True

# Global calibrator binding manager instance
_global_binding_manager: Optional[CalibratorBindingManager] = None

def get_binding_manager(enable_strict_validation: bool = True) -> CalibratorBindingManager:
    """Get global calibrator binding manager"""
    global _global_binding_manager
    if _global_binding_manager is None:
        _global_binding_manager = CalibratorBindingManager(enable_strict_validation)
    return _global_binding_manager

def reset_binding_manager() -> None:
    """Reset global binding manager (for testing)"""
    global _global_binding_manager
    _global_binding_manager = None

# Utility functions for integration with CRM operations

def bind_ref_calibrator(ref_id: str, index_type: str, bucket_id: str,
                       calibrator_map: Dict[str, Any], timestep: int,
                       context: Optional[Dict[str, Any]] = None) -> str:
    """Bind ref to calibrator at expansion time"""
    return get_binding_manager().bind_ref_to_calibrator(
        ref_id, index_type, bucket_id, calibrator_map, 
        timestep, context or {}
    )

def validate_ref_calibrator(ref_id: str, current_calib_map_id: str,
                           current_calibrator_map: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Validate ref calibrator binding.
    
    Returns:
        (is_valid, recommended_action) tuple
    """
    is_valid, action = get_binding_manager().validate_ref_binding(
        ref_id, current_calib_map_id, current_calibrator_map
    )
    action_str = action.value if action else None
    return is_valid, action_str

def handle_calibrator_mismatch(ref_id: str, action: str) -> bool:
    """Handle calibrator binding mismatch"""
    if action == "force_expand":
        return get_binding_manager().force_expand_ref(
            ref_id, "Calibrator binding mismatch"
        )
    elif action == "rebind_calibrator":
        # Would need additional parameters for rebinding
        logger.warning(f"Rebind calibrator requested for {ref_id} but not implemented")
        return False
    else:
        logger.error(f"Unknown calibrator mismatch action: {action}")
        return False

def is_ref_pending_forced_expand(ref_id: str) -> bool:
    """Check if ref is pending forced expansion due to binding violation"""
    return get_binding_manager().is_ref_forced_expand(ref_id)

def clear_ref_forced_expand(ref_id: str) -> None:
    """Clear forced expansion flag after ref has been expanded"""
    get_binding_manager().clear_forced_expand(ref_id)

def get_calibrator_binding_stats() -> Dict[str, Any]:
    """Get calibrator binding statistics for monitoring"""
    return get_binding_manager().get_binding_stats()

def cleanup_calibrator_bindings(max_age_seconds: float = 3600) -> int:
    """Clean up old calibrator bindings and maps"""
    return get_binding_manager().cleanup_old_bindings(max_age_seconds)