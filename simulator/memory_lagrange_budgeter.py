"""
Memory Lagrange Budgeter for Adaptive c_m Management (V9 Step 5)

Implements adaptive memory cost management using Lagrange multiplier updates:
- λ ← λ + α_λ·(M̄-7200): Lagrange multiplier update based on mean memory usage
- c_m := c_m0 + λ: Adaptive cost parameter computation  
- Pressure management with extractive_pointers preference
- Oscillation detection and prevention
- Real-time telemetry integration

This system replaces fixed c_m with adaptive memory pressure management
to maintain the context limit at 7200 tokens while preventing thrashing.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from enum import Enum

logger = logging.getLogger(__name__)


class PointerStrategy(Enum):
    """Strategy for context pointer management under memory pressure."""
    EXTRACTIVE = "extractive"
    ABSTRACTIVE = "abstractive"
    MIXED = "mixed"


@dataclass
class MemoryState:
    """Current memory state and pressure metrics."""
    current_usage: int  # Current token count
    mean_usage: float   # Moving average of usage
    pressure: float     # Usage fraction (current / limit)
    oscillation_count: int  # Recent oscillation events
    last_update_time: float
    expansion_count: int = 0  # Per-decision expansion count
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for telemetry."""
        return {
            'current_usage': self.current_usage,
            'mean_usage': self.mean_usage,
            'pressure': self.pressure,
            'oscillation_count': self.oscillation_count,
            'expansion_count': self.expansion_count,
            'last_update_time': self.last_update_time
        }


@dataclass
class LagrangeUpdate:
    """Result of Lagrange multiplier update."""
    old_lambda: float
    new_lambda: float
    old_c_m: float
    new_c_m: float
    pressure_delta: float
    update_trigger: str  # Reason for update
    timestamp: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for telemetry."""
        return {
            'old_lambda': self.old_lambda,
            'new_lambda': self.new_lambda, 
            'old_c_m': self.old_c_m,
            'new_c_m': self.new_c_m,
            'pressure_delta': self.pressure_delta,
            'update_trigger': self.update_trigger,
            'timestamp': self.timestamp
        }


@dataclass
class BudgeterConfig:
    """Configuration for memory Lagrange budgeter."""
    # Memory management
    context_limit: int = 8192  # Maximum context size
    gc_trigger: int = 7200     # Garbage collection trigger point
    pressure_threshold: float = 0.85  # Prefer extractive when pressure > this
    
    # Lagrange parameters
    c_m0: float = 1.0          # Baseline memory cost parameter
    alpha_lambda: float = 0.01 # Learning rate for λ updates (conservative)
    lambda_init: float = 0.0   # Initial λ value
    lambda_min: float = -2.0   # Minimum λ (allows cost reduction)
    lambda_max: float = 5.0    # Maximum λ (prevents runaway growth)
    
    # Update scheduling
    update_interval_minutes: int = 5  # Update every N minutes
    update_interval_episodes: int = 50  # Or every N episodes
    
    # Expansion control
    max_expansions_per_decision: int = 2  # Cap expansions per decision
    
    # Oscillation detection
    oscillation_window: int = 10  # Track oscillations over N updates
    oscillation_threshold: float = 0.3  # Max oscillation rate (30%)
    
    # Moving average parameters
    memory_window_size: int = 20  # Window for M̄ calculation
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'context_limit': self.context_limit,
            'gc_trigger': self.gc_trigger,
            'pressure_threshold': self.pressure_threshold,
            'c_m0': self.c_m0,
            'alpha_lambda': self.alpha_lambda,
            'lambda_init': self.lambda_init,
            'lambda_min': self.lambda_min,
            'lambda_max': self.lambda_max,
            'update_interval_minutes': self.update_interval_minutes,
            'update_interval_episodes': self.update_interval_episodes,
            'max_expansions_per_decision': self.max_expansions_per_decision,
            'oscillation_window': self.oscillation_window,
            'oscillation_threshold': self.oscillation_threshold,
            'memory_window_size': self.memory_window_size
        }


class MemoryLagrangeBudgeter:
    """
    Adaptive memory cost budgeter using Lagrange multiplier optimization.
    
    Implements the update rule from TODO.md Step 5:
    λ ← λ + α_λ·(M̄-7200), c_m := c_m0 + λ
    
    Key features:
    - Adaptive c_m based on actual memory usage patterns
    - Pressure-aware pointer strategy selection  
    - Oscillation detection and prevention
    - Integration with existing telemetry systems
    """
    
    def __init__(self, config: Optional[BudgeterConfig] = None):
        """Initialize the memory Lagrange budgeter."""
        self.config = config or BudgeterConfig()
        
        # Lagrange state
        self.lambda_current = self.config.lambda_init
        self.c_m_current = self.config.c_m0 + self.lambda_current
        
        # Memory tracking
        self.memory_history = deque(maxlen=self.config.memory_window_size)
        self.current_memory_usage = 0
        self.mean_memory_usage = float(self.config.gc_trigger)
        
        # Update scheduling
        self.last_update_time = time.time()
        self.episode_count = 0
        self.updates_since_start = 0
        
        # Oscillation detection
        self.recent_actions = deque(maxlen=self.config.oscillation_window)
        self.expansion_counts = deque(maxlen=self.config.oscillation_window)
        
        # Per-decision expansion tracking
        self.current_decision_expansions = 0
        
        # Telemetry integration
        self.update_history: List[LagrangeUpdate] = []
        self.performance_stats = {
            'pressure_samples': [],
            'oscillation_events': 0,
            'forced_extractive_count': 0,
            'expansion_capped_count': 0
        }
        
        logger.info(f"MemoryLagrangeBudgeter initialized: c_m0={self.config.c_m0}, "
                   f"α_λ={self.config.alpha_lambda}, GC trigger={self.config.gc_trigger}")
    
    def update_memory_usage(self, current_usage: int) -> MemoryState:
        """
        Update current memory usage and compute pressure metrics.
        
        Args:
            current_usage: Current context token count
            
        Returns:
            MemoryState with updated pressure metrics
        """
        self.current_memory_usage = current_usage
        self.memory_history.append(current_usage)
        
        # Update moving average M̄
        if len(self.memory_history) > 0:
            self.mean_memory_usage = float(np.mean(self.memory_history))
        
        # Compute pressure metrics
        pressure = current_usage / self.config.context_limit
        self.performance_stats['pressure_samples'].append(pressure)
        
        # Detect oscillations in recent actions
        oscillation_count = self._detect_oscillations()
        
        # Create current state
        state = MemoryState(
            current_usage=current_usage,
            mean_usage=self.mean_memory_usage,
            pressure=pressure,
            oscillation_count=oscillation_count,
            expansion_count=self.current_decision_expansions,
            last_update_time=time.time()
        )
        
        return state
    
    def should_update_lagrange(self) -> Tuple[bool, str]:
        """
        Determine if Lagrange multiplier should be updated.
        
        Returns:
            (should_update, reason) tuple
        """
        current_time = time.time()
        time_since_update = (current_time - self.last_update_time) / 60.0  # minutes
        
        # Time-based update
        if time_since_update >= self.config.update_interval_minutes:
            return True, f"time_interval_{self.config.update_interval_minutes}m"
        
        # Episode-based update  
        if self.episode_count >= self.config.update_interval_episodes:
            return True, f"episode_interval_{self.config.update_interval_episodes}"
        
        # Emergency update for extreme pressure
        current_pressure = self.current_memory_usage / self.config.context_limit
        if current_pressure > 0.95:
            return True, "emergency_pressure"
        
        # Oscillation-triggered update
        oscillation_rate = self._get_oscillation_rate()
        if oscillation_rate > self.config.oscillation_threshold:
            return True, f"oscillation_rate_{oscillation_rate:.2f}"
        
        return False, "no_trigger"
    
    def update_lagrange_multiplier(self, trigger: str) -> LagrangeUpdate:
        """
        Update Lagrange multiplier using the rule: λ ← λ + α_λ·(M̄-7200)
        
        Args:
            trigger: Reason for the update
            
        Returns:
            LagrangeUpdate with before/after values
        """
        old_lambda = self.lambda_current
        old_c_m = self.c_m_current
        
        # Lagrange update rule: λ ← λ + α_λ·(M̄-7200)
        pressure_delta = self.mean_memory_usage - self.config.gc_trigger
        lambda_delta = self.config.alpha_lambda * pressure_delta
        new_lambda = old_lambda + lambda_delta
        
        # Apply safety bounds
        new_lambda = np.clip(new_lambda, self.config.lambda_min, self.config.lambda_max)
        
        # Update c_m: c_m := c_m0 + λ
        new_c_m = self.config.c_m0 + new_lambda
        
        # Apply updates
        self.lambda_current = new_lambda
        self.c_m_current = new_c_m
        
        # Reset counters
        self.last_update_time = time.time()
        self.episode_count = 0
        self.updates_since_start += 1
        
        # Create update record
        update = LagrangeUpdate(
            old_lambda=old_lambda,
            new_lambda=new_lambda,
            old_c_m=old_c_m,
            new_c_m=new_c_m,
            pressure_delta=pressure_delta,
            update_trigger=trigger,
            timestamp=time.time()
        )
        
        self.update_history.append(update)
        
        logger.info(f"Lagrange update: λ {old_lambda:.4f}→{new_lambda:.4f}, "
                   f"c_m {old_c_m:.4f}→{new_c_m:.4f}, M̄={self.mean_memory_usage:.0f}, "
                   f"trigger={trigger}")
        
        return update
    
    def get_memory_cost_multiplier(self, base_cost: float = 1.0) -> float:
        """
        Get current memory cost multiplier c_m.
        
        Args:
            base_cost: Base cost to multiply
            
        Returns:
            Adjusted cost with current c_m
        """
        return base_cost * self.c_m_current
    
    def should_prefer_extractive_pointers(self, current_pressure: Optional[float] = None) -> bool:
        """
        Determine if extractive pointers should be preferred over abstractive.
        
        Args:
            current_pressure: Override current pressure calculation
            
        Returns:
            True if extractive pointers should be preferred
        """
        if current_pressure is None:
            current_pressure = self.current_memory_usage / self.config.context_limit
        
        prefer_extractive = current_pressure > self.config.pressure_threshold
        
        if prefer_extractive:
            self.performance_stats['forced_extractive_count'] += 1
        
        return prefer_extractive
    
    def can_allow_expansion(self) -> bool:
        """
        Check if per-decision expansion limit allows further expansion.
        
        Returns:
            True if expansion is allowed within limits
        """
        can_expand = self.current_decision_expansions < self.config.max_expansions_per_decision
        
        if not can_expand:
            self.performance_stats['expansion_capped_count'] += 1
            
        return can_expand
    
    def record_expansion(self) -> None:
        """Record that an expansion occurred in the current decision."""
        self.current_decision_expansions += 1
    
    def reset_decision_context(self) -> None:
        """Reset per-decision counters at the start of a new decision."""
        self.current_decision_expansions = 0
    
    def record_episode(self) -> None:
        """Record completion of an episode."""
        self.episode_count += 1
    
    def record_action(self, action_type: str) -> None:
        """
        Record an action for oscillation detection.
        
        Args:
            action_type: Type of action ('expand', 'collapse', 'maintain')
        """
        self.recent_actions.append(action_type)
        self.expansion_counts.append(self.current_decision_expansions)
    
    def _detect_oscillations(self) -> int:
        """
        Detect expand→collapse→expand oscillation patterns.
        
        Returns:
            Number of oscillation events in recent window
        """
        if len(self.recent_actions) < 3:
            return 0
        
        oscillations = 0
        actions = list(self.recent_actions)
        
        # Look for expand→collapse→expand patterns
        for i in range(len(actions) - 2):
            if (actions[i] == 'expand' and 
                actions[i+1] == 'collapse' and 
                actions[i+2] == 'expand'):
                oscillations += 1
        
        return oscillations
    
    def _get_oscillation_rate(self) -> float:
        """
        Get current oscillation rate over the tracking window.
        
        Returns:
            Oscillation rate as fraction of window
        """
        if len(self.recent_actions) == 0:
            return 0.0
            
        oscillation_count = self._detect_oscillations()
        return oscillation_count / len(self.recent_actions)
    
    def get_pressure_statistics(self) -> Dict[str, Any]:
        """
        Get pressure distribution statistics for telemetry.
        
        Returns:
            Dictionary with pressure CDF and statistics
        """
        if not self.performance_stats['pressure_samples']:
            return {'error': 'no_pressure_samples'}
        
        pressures = np.array(self.performance_stats['pressure_samples'])
        
        # Calculate percentiles for CDF analysis
        percentiles = [10, 25, 50, 75, 85, 90, 95, 99]
        pressure_cdf = {f'p{p}': float(np.percentile(pressures, p)) 
                       for p in percentiles}
        
        # Check if CDF centers near 7200 (target pressure ~0.878)
        target_pressure = self.config.gc_trigger / self.config.context_limit
        median_pressure = pressure_cdf['p50']
        pressure_centered = abs(median_pressure - target_pressure) < 0.1
        
        return {
            'pressure_cdf': pressure_cdf,
            'mean_pressure': float(np.mean(pressures)),
            'std_pressure': float(np.std(pressures)),
            'target_pressure': target_pressure,
            'pressure_centered': pressure_centered,
            'sample_count': len(pressures)
        }
    
    def get_oscillation_statistics(self) -> Dict[str, Any]:
        """
        Get oscillation statistics for stability assessment.
        
        Returns:
            Dictionary with oscillation metrics
        """
        oscillation_rate = self._get_oscillation_rate()
        oscillation_stable = oscillation_rate < self.config.oscillation_threshold
        
        return {
            'oscillation_rate': oscillation_rate,
            'oscillation_threshold': self.config.oscillation_threshold,
            'oscillation_stable': oscillation_stable,
            'recent_oscillations': self._detect_oscillations(),
            'window_size': len(self.recent_actions)
        }
    
    def get_performance_report(self) -> Dict[str, Any]:
        """
        Get comprehensive performance report for telemetry.
        
        Returns:
            Dictionary with all performance metrics
        """
        # Current state
        current_state = MemoryState(
            current_usage=self.current_memory_usage,
            mean_usage=self.mean_memory_usage,
            pressure=self.current_memory_usage / self.config.context_limit,
            oscillation_count=self._detect_oscillations(),
            expansion_count=self.current_decision_expansions,
            last_update_time=time.time()
        )
        
        return {
            'config': self.config.to_dict(),
            'current_state': current_state.to_dict(),
            'lagrange_state': {
                'lambda_current': self.lambda_current,
                'c_m_current': self.c_m_current,
                'updates_count': self.updates_since_start
            },
            'pressure_stats': self.get_pressure_statistics(),
            'oscillation_stats': self.get_oscillation_statistics(),
            'performance_counters': {
                'forced_extractive_count': self.performance_stats['forced_extractive_count'],
                'expansion_capped_count': self.performance_stats['expansion_capped_count'],
                'total_episodes': self.episode_count + sum(u.timestamp for u in self.update_history if u.update_trigger.startswith('episode'))
            },
            'update_history': [u.to_dict() for u in self.update_history[-10:]]  # Last 10 updates
        }
    
    def check_completion_criteria(self) -> Dict[str, Any]:
        """
        Check completion criteria from TODO.md Step 5.
        
        Criteria: "pressure CDF centers near 7200; oscillation rate below threshold τ"
        
        Returns:
            Dictionary with completion status
        """
        pressure_stats = self.get_pressure_statistics()
        oscillation_stats = self.get_oscillation_statistics()
        
        # Check if pressure CDF centers near 7200 (target)
        pressure_centered = pressure_stats.get('pressure_centered', False)
        
        # Check if oscillation rate is below threshold
        oscillation_stable = oscillation_stats.get('oscillation_stable', False)
        
        # Overall completion status
        completed = pressure_centered and oscillation_stable
        
        return {
            'completed': completed,
            'criteria': {
                'pressure_centered': pressure_centered,
                'oscillation_stable': oscillation_stable
            },
            'details': {
                'pressure_stats': pressure_stats,
                'oscillation_stats': oscillation_stats
            }
        }


def create_memory_budgeter(
    context_limit: int = 8192,
    gc_trigger: int = 7200,
    alpha_lambda: float = 0.01,
    **kwargs
) -> MemoryLagrangeBudgeter:
    """
    Factory function to create a memory Lagrange budgeter with common configurations.
    
    Args:
        context_limit: Maximum context size (default: 8192)
        gc_trigger: Garbage collection trigger point (default: 7200)
        alpha_lambda: Learning rate for λ updates (default: 0.01, conservative)
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured MemoryLagrangeBudgeter instance
    """
    config = BudgeterConfig(
        context_limit=context_limit,
        gc_trigger=gc_trigger,
        alpha_lambda=alpha_lambda,
        **kwargs
    )
    
    return MemoryLagrangeBudgeter(config)