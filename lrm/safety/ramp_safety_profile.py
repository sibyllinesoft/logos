"""
Ramp Safety Profile Feature Flag System - P1 Implementation

Implements feature flags for ramp safety controls as specified in the
conservative_ramp_mode.yaml configuration.

Provides runtime control over conservative mode settings, P0 patches,
and emergency safety measures during traffic ramps.
"""

import time
import threading
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Callable
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SafetyProfileStatus(Enum):
    """Status of safety profile"""

    INACTIVE = "inactive"
    ACTIVE = "active"
    EMERGENCY = "emergency"
    DISABLED = "disabled"


class RampPhase(Enum):
    """Phase of traffic ramp"""

    PRE_RAMP = "pre_ramp"
    RAMP_ACTIVE = "ramp_active"
    POST_RAMP = "post_ramp"
    EMERGENCY_ABORT = "emergency_abort"


@dataclass
class SafetyFlags:
    """Feature flags for safety controls"""

    # Conservative mode flags
    conservative_mode_enabled: bool = True
    variety_alpha_zero: bool = True
    lambda_updates_frozen: bool = True
    extractive_only_summaries: bool = True
    per_decision_expand_cap: int = 1
    forced_expand_on_instability: bool = True

    # Block-aligned routing flags
    block_aligned_routing_only: bool = True
    no_mid_block_ramps: bool = True
    continue_abba_episode_level: bool = True

    # Adaptive controls flags
    disable_delta_updates: bool = True
    disable_lambda_updates: bool = True
    disable_calibrator_updates: bool = True
    re_enable_after_stability: bool = True

    # P0 patches flags
    decision_transactions_enabled: bool = True
    calibrator_binding_enabled: bool = True
    witness_dominance_enabled: bool = True

    # Emergency safety flags
    emergency_abort_enabled: bool = True
    instant_kill_on_violation: bool = True
    forensics_auto_capture: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SafetyFlags":
        """Create from dictionary"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class RampTiming:
    """Timing configuration for ramp phases"""

    ramp_duration_minutes: float = 10.0
    stability_check_duration_minutes: float = 5.0
    pre_ramp_buffer_minutes: float = 1.0
    post_ramp_monitoring_minutes: float = 15.0
    emergency_abort_timeout_seconds: float = 30.0


@dataclass
class SafetyThresholds:
    """Safety thresholds for violation detection"""

    dominance_tolerance: float = 0.0
    epsilon_threshold: float = 1e-6
    emergency_abort_latency_ms: float = 250.0
    decision_check_interval_seconds: float = 1.0

    # Resource limits
    max_memory_overhead_mb: int = 10
    max_cpu_overhead_percent: float = 2.0
    max_forensics_storage_mb: int = 100


class RampSafetyProfile:
    """
    Manages ramp safety profile with feature flags and timing controls.

    Provides centralized control over all safety measures during traffic ramps,
    integrating conservative mode, P0 patches, and emergency controls.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize ramp safety profile.

        Args:
            config: Optional configuration dict (from YAML)
        """
        self._config = config or {}
        self._lock = threading.RLock()

        # Load configuration
        self._load_configuration()

        # State tracking
        self._status = SafetyProfileStatus.INACTIVE
        self._current_phase = RampPhase.PRE_RAMP
        self._ramp_start_time: Optional[float] = None
        self._phase_change_callbacks: List[Callable] = []
        self._violation_callbacks: List[Callable] = []

        # Statistics
        self._activation_count = 0
        self._violation_count = 0
        self._emergency_abort_count = 0
        self._phase_transitions: List[Dict[str, Any]] = []

        logger.info("Ramp safety profile initialized")

    def activate_ramp_safety(self, ramp_context: Dict[str, Any]) -> bool:
        """
        Activate ramp safety profile.

        Args:
            ramp_context: Context about the current ramp

        Returns:
            True if successfully activated
        """
        with self._lock:
            if self._status == SafetyProfileStatus.ACTIVE:
                logger.warning("Ramp safety profile already active")
                return False

            self._status = SafetyProfileStatus.ACTIVE
            self._current_phase = RampPhase.RAMP_ACTIVE
            self._ramp_start_time = time.time()
            self._activation_count += 1

            # Record phase transition
            self._record_phase_transition(
                RampPhase.PRE_RAMP, RampPhase.RAMP_ACTIVE, ramp_context
            )

            # Notify callbacks
            self._notify_phase_callbacks(RampPhase.RAMP_ACTIVE, ramp_context)

            logger.info(
                f"Ramp safety profile activated (activation #{self._activation_count})"
            )
            logger.info(f"Safety flags: {self.safety_flags.to_dict()}")

            return True

    def deactivate_ramp_safety(self, completion_context: Dict[str, Any]) -> bool:
        """
        Deactivate ramp safety profile after successful completion.

        Args:
            completion_context: Context about ramp completion

        Returns:
            True if successfully deactivated
        """
        with self._lock:
            if self._status != SafetyProfileStatus.ACTIVE:
                logger.warning(f"Cannot deactivate - status is {self._status.value}")
                return False

            previous_phase = self._current_phase
            self._status = SafetyProfileStatus.INACTIVE
            self._current_phase = RampPhase.POST_RAMP

            # Record phase transition
            self._record_phase_transition(
                previous_phase, RampPhase.POST_RAMP, completion_context
            )

            # Notify callbacks
            self._notify_phase_callbacks(RampPhase.POST_RAMP, completion_context)

            ramp_duration = time.time() - (self._ramp_start_time or 0)
            logger.info(
                f"Ramp safety profile deactivated after {ramp_duration:.1f} seconds"
            )

            return True

    def trigger_emergency_abort(self, violation_context: Dict[str, Any]) -> bool:
        """
        Trigger emergency abort due to safety violation.

        Args:
            violation_context: Context about the violation

        Returns:
            True if emergency abort triggered
        """
        with self._lock:
            if not self.safety_flags.emergency_abort_enabled:
                logger.warning("Emergency abort disabled - cannot trigger")
                return False

            previous_status = self._status
            previous_phase = self._current_phase

            self._status = SafetyProfileStatus.EMERGENCY
            self._current_phase = RampPhase.EMERGENCY_ABORT
            self._violation_count += 1
            self._emergency_abort_count += 1

            # Record phase transition
            self._record_phase_transition(
                previous_phase, RampPhase.EMERGENCY_ABORT, violation_context
            )

            # Notify callbacks
            self._notify_violation_callbacks(violation_context)
            self._notify_phase_callbacks(RampPhase.EMERGENCY_ABORT, violation_context)

            logger.error(
                f"Emergency abort triggered: {violation_context.get('reason', 'unknown')}"
            )
            logger.error(
                f"Previous status: {previous_status.value}, phase: {previous_phase.value}"
            )

            return True

    def is_ramp_active(self) -> bool:
        """Check if ramp safety is currently active"""
        with self._lock:
            return self._status == SafetyProfileStatus.ACTIVE

    def is_emergency_abort(self) -> bool:
        """Check if emergency abort is active"""
        with self._lock:
            return self._status == SafetyProfileStatus.EMERGENCY

    def get_current_phase(self) -> RampPhase:
        """Get current ramp phase"""
        with self._lock:
            return self._current_phase

    def get_ramp_duration(self) -> Optional[float]:
        """Get current ramp duration in seconds"""
        with self._lock:
            if self._ramp_start_time:
                return time.time() - self._ramp_start_time
            return None

    def is_in_conservative_window(self) -> bool:
        """Check if currently in conservative mode time window"""
        if not self.is_ramp_active():
            return False

        duration = self.get_ramp_duration()
        if duration is None:
            return False

        # Conservative mode for first N minutes of ramp
        conservative_window = self.timing.ramp_duration_minutes * 60
        return duration <= conservative_window

    def should_freeze_lambda(self) -> bool:
        """Check if lambda updates should be frozen"""
        return (
            self.safety_flags.lambda_updates_frozen
            and self.is_ramp_active()
            and self.is_in_conservative_window()
        )

    def should_disable_variety(self) -> bool:
        """Check if variety should be disabled (alpha=0)"""
        return (
            self.safety_flags.variety_alpha_zero
            and self.is_ramp_active()
            and self.is_in_conservative_window()
        )

    def should_use_extractive_only(self) -> bool:
        """Check if only extractive summaries should be used"""
        return self.safety_flags.extractive_only_summaries and self.is_ramp_active()

    def get_expand_cap(self) -> int:
        """Get current per-decision expand cap"""
        if self.is_ramp_active():
            return self.safety_flags.per_decision_expand_cap
        return 999  # No limit when not ramping

    def should_force_expand_on_instability(self) -> bool:
        """Check if forced expand on instability is enabled"""
        return self.safety_flags.forced_expand_on_instability and self.is_ramp_active()

    def add_phase_callback(
        self, callback: Callable[[RampPhase, Dict[str, Any]], None]
    ) -> None:
        """Add callback for phase transitions"""
        with self._lock:
            self._phase_change_callbacks.append(callback)

    def add_violation_callback(
        self, callback: Callable[[Dict[str, Any]], None]
    ) -> None:
        """Add callback for safety violations"""
        with self._lock:
            self._violation_callbacks.append(callback)

    def get_safety_stats(self) -> Dict[str, Any]:
        """Get safety profile statistics"""
        with self._lock:
            ramp_duration = self.get_ramp_duration()

            return {
                "status": self._status.value,
                "current_phase": self._current_phase.value,
                "activation_count": self._activation_count,
                "violation_count": self._violation_count,
                "emergency_abort_count": self._emergency_abort_count,
                "current_ramp_duration_seconds": ramp_duration,
                "is_ramp_active": self.is_ramp_active(),
                "is_emergency_abort": self.is_emergency_abort(),
                "is_in_conservative_window": self.is_in_conservative_window(),
                "phase_transitions": len(self._phase_transitions),
                "safety_flags": self.safety_flags.to_dict(),
            }

    def get_phase_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent phase transitions"""
        with self._lock:
            return self._phase_transitions[-limit:]

    def override_safety_flag(self, flag_name: str, value: Any) -> bool:
        """
        Override specific safety flag (for emergency control).

        Args:
            flag_name: Name of flag to override
            value: New value for flag

        Returns:
            True if successfully overridden
        """
        with self._lock:
            if hasattr(self.safety_flags, flag_name):
                setattr(self.safety_flags, flag_name, value)
                logger.warning(f"Safety flag overridden: {flag_name} = {value}")
                return True
            else:
                logger.error(f"Unknown safety flag: {flag_name}")
                return False

    def reload_configuration(self, new_config: Dict[str, Any]) -> bool:
        """
        Reload configuration (for runtime updates).

        Args:
            new_config: New configuration dict

        Returns:
            True if successfully reloaded
        """
        with self._lock:
            try:
                old_config = self._config.copy()
                self._config = new_config
                self._load_configuration()

                logger.info("Safety profile configuration reloaded")
                logger.debug(f"Old config: {old_config}")
                logger.debug(f"New config: {new_config}")

                return True
            except Exception as e:
                logger.error(f"Failed to reload configuration: {e}")
                return False

    def _load_configuration(self) -> None:
        """Load configuration from config dict"""
        # Load safety flags
        flags_config = self._config.get("conservative_mode", {})
        ramp_constraints = flags_config.get("ramp_constraints", {})
        decision_transactions = flags_config.get("decision_transactions", {})
        calibrator_binding = flags_config.get("calibrator_binding", {})
        witness_dominance = flags_config.get("witness_dominance", {})
        emergency_fallback = flags_config.get("emergency_fallback", {})

        self.safety_flags = SafetyFlags(
            conservative_mode_enabled=flags_config.get("enabled", True),
            variety_alpha_zero=(ramp_constraints.get("variety_alpha", 1.0) == 0.0),
            lambda_updates_frozen=ramp_constraints.get("lambda_updates_frozen", True),
            extractive_only_summaries=(
                ramp_constraints.get("summary_mode", "") == "extractive_only"
            ),
            per_decision_expand_cap=ramp_constraints.get("per_decision_expand_cap", 1),
            forced_expand_on_instability=ramp_constraints.get(
                "forced_expand_on_instability", True
            ),
            block_aligned_routing_only=flags_config.get("routing", {}).get(
                "block_aligned_only", True
            ),
            no_mid_block_ramps=flags_config.get("routing", {}).get(
                "no_mid_block_ramps", True
            ),
            continue_abba_episode_level=flags_config.get("routing", {}).get(
                "continue_abba_at_episode_level", True
            ),
            disable_delta_updates=flags_config.get("adaptive_controls", {}).get(
                "delta_updates_disabled", True
            ),
            disable_lambda_updates=flags_config.get("adaptive_controls", {}).get(
                "lambda_updates_disabled", True
            ),
            disable_calibrator_updates=flags_config.get("adaptive_controls", {}).get(
                "calibrator_updates_disabled", True
            ),
            re_enable_after_stability=flags_config.get("adaptive_controls", {}).get(
                "re_enable_after_stability_check", True
            ),
            decision_transactions_enabled=decision_transactions.get("enabled", True),
            calibrator_binding_enabled=calibrator_binding.get("enabled", True),
            witness_dominance_enabled=witness_dominance.get("enabled", True),
            emergency_abort_enabled=emergency_fallback.get("enabled", True),
            instant_kill_on_violation=any(
                "instant_traffic_cut_to_zero" in str(action)
                for action in emergency_fallback.get("fallback_actions", [])
            ),
            forensics_auto_capture=flags_config.get("forensics", {}).get(
                "auto_capture_failing_episodes", True
            ),
        )

        # Load timing configuration
        self.timing = RampTiming(
            ramp_duration_minutes=flags_config.get("ramp_duration_minutes", 10.0),
            stability_check_duration_minutes=flags_config.get(
                "adaptive_controls", {}
            ).get("stability_check_duration_minutes", 5.0),
            pre_ramp_buffer_minutes=1.0,
            post_ramp_monitoring_minutes=15.0,
            emergency_abort_timeout_seconds=emergency_fallback.get(
                "action_latency_ms", 500
            )
            / 1000.0,
        )

        # Load safety thresholds
        safety_monitoring = flags_config.get("safety_monitoring", {})
        self.thresholds = SafetyThresholds(
            dominance_tolerance=safety_monitoring.get("dominance_tolerance", 0.0),
            epsilon_threshold=witness_dominance.get("epsilon_threshold", 1e-6),
            emergency_abort_latency_ms=safety_monitoring.get(
                "emergency_abort_latency_ms", 250.0
            ),
            decision_check_interval_seconds=safety_monitoring.get(
                "dominance_check_interval_seconds", 1.0
            ),
        )

    def _record_phase_transition(
        self, from_phase: RampPhase, to_phase: RampPhase, context: Dict[str, Any]
    ) -> None:
        """Record phase transition for analysis"""
        transition = {
            "timestamp": time.time(),
            "from_phase": from_phase.value,
            "to_phase": to_phase.value,
            "ramp_duration_seconds": self.get_ramp_duration(),
            "context": context.copy(),
        }
        self._phase_transitions.append(transition)

    def _notify_phase_callbacks(
        self, phase: RampPhase, context: Dict[str, Any]
    ) -> None:
        """Notify phase change callbacks"""
        for callback in self._phase_change_callbacks:
            try:
                callback(phase, context)
            except Exception as e:
                logger.error(f"Error in phase callback: {e}")

    def _notify_violation_callbacks(self, context: Dict[str, Any]) -> None:
        """Notify violation callbacks"""
        for callback in self._violation_callbacks:
            try:
                callback(context)
            except Exception as e:
                logger.error(f"Error in violation callback: {e}")


# Global ramp safety profile instance
_global_safety_profile: Optional[RampSafetyProfile] = None


def get_ramp_safety_profile(
    config: Optional[Dict[str, Any]] = None,
) -> RampSafetyProfile:
    """Get global ramp safety profile"""
    global _global_safety_profile
    if _global_safety_profile is None:
        _global_safety_profile = RampSafetyProfile(config)
    return _global_safety_profile


def reset_ramp_safety_profile() -> None:
    """Reset global safety profile (for testing)"""
    global _global_safety_profile
    _global_safety_profile = None


# Utility functions for integration


def activate_ramp_safety(ramp_context: Dict[str, Any]) -> bool:
    """Activate ramp safety profile"""
    return get_ramp_safety_profile().activate_ramp_safety(ramp_context)


def deactivate_ramp_safety(completion_context: Dict[str, Any]) -> bool:
    """Deactivate ramp safety profile"""
    return get_ramp_safety_profile().deactivate_ramp_safety(completion_context)


def trigger_safety_abort(violation_context: Dict[str, Any]) -> bool:
    """Trigger emergency safety abort"""
    return get_ramp_safety_profile().trigger_emergency_abort(violation_context)


def is_ramp_safety_active() -> bool:
    """Check if ramp safety is currently active"""
    return get_ramp_safety_profile().is_ramp_active()


def should_apply_conservative_mode() -> Dict[str, Any]:
    """Get current conservative mode settings"""
    profile = get_ramp_safety_profile()
    return {
        "freeze_lambda": profile.should_freeze_lambda(),
        "disable_variety": profile.should_disable_variety(),
        "extractive_only": profile.should_use_extractive_only(),
        "expand_cap": profile.get_expand_cap(),
        "force_expand_on_instability": profile.should_force_expand_on_instability(),
        "in_conservative_window": profile.is_in_conservative_window(),
    }


def get_ramp_safety_stats() -> Dict[str, Any]:
    """Get ramp safety statistics"""
    return get_ramp_safety_profile().get_safety_stats()
