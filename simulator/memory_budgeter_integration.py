"""
Memory Lagrange Budgeter Integration Layer

Provides integration between the new MemoryLagrangeBudgeter and existing
scheduler systems, maintaining backward compatibility while adding adaptive
memory cost management functionality.

Key integration points:
- LookaheadScheduler cost multiplier integration
- Safe scheduler memory pressure awareness
- Telemetry system integration for real-time monitoring
- Graceful fallback to fixed c_m on initialization failures
"""

import logging
from typing import Dict, Any, Optional, Callable
import time
from functools import wraps

from simulator.memory_lagrange_budgeter import (
    MemoryLagrangeBudgeter, 
    BudgeterConfig, 
    MemoryState,
    create_memory_budgeter
)

logger = logging.getLogger(__name__)


class MemoryBudgeterIntegrationError(Exception):
    """Raised when memory budgeter integration encounters critical errors."""
    pass


class MemoryAwareSchedulerMixin:
    """
    Mixin class for schedulers to add memory Lagrange budgeter integration.
    
    Provides methods for schedulers to interact with the memory budgeter
    while maintaining their existing interfaces.
    """
    
    def __init_memory_budgeter__(
        self,
        enable_memory_budgeting: bool = True,
        budgeter_config: Optional[Dict[str, Any]] = None,
        fallback_c_m: float = 1.0
    ) -> None:
        """
        Initialize memory budgeter integration.
        
        Args:
            enable_memory_budgeting: Enable adaptive memory budgeting
            budgeter_config: Configuration parameters for budgeter  
            fallback_c_m: Fixed c_m to use if budgeter fails
        """
        self.memory_budgeting_enabled = enable_memory_budgeting
        self.fallback_c_m = fallback_c_m
        
        if enable_memory_budgeting:
            try:
                # Create budgeter with provided config
                config_params = budgeter_config or {}
                self.memory_budgeter = create_memory_budgeter(**config_params)
                
                logger.info("Memory Lagrange budgeter integration enabled")
                
            except Exception as e:
                logger.error(f"Failed to initialize memory budgeter: {e}")
                logger.warning(f"Falling back to fixed c_m = {fallback_c_m}")
                
                self.memory_budgeting_enabled = False
                self.memory_budgeter = None
        else:
            self.memory_budgeter = None
            logger.info("Memory budgeting disabled, using fixed c_m")
    
    def get_adaptive_cost_multiplier(self, base_cost: float = 1.0) -> float:
        """
        Get current adaptive memory cost multiplier.
        
        Args:
            base_cost: Base cost to multiply
            
        Returns:
            Adaptive cost multiplier or fallback value
        """
        if not self.memory_budgeting_enabled or self.memory_budgeter is None:
            return base_cost * self.fallback_c_m
        
        try:
            return self.memory_budgeter.get_memory_cost_multiplier(base_cost)
        except Exception as e:
            logger.warning(f"Memory budgeter error, using fallback: {e}")
            return base_cost * self.fallback_c_m
    
    def update_memory_context(self, current_tokens: int) -> Optional[MemoryState]:
        """
        Update memory budgeter with current context size.
        
        Args:
            current_tokens: Current context token count
            
        Returns:
            MemoryState if budgeting enabled, None otherwise
        """
        if not self.memory_budgeting_enabled or self.memory_budgeter is None:
            return None
        
        try:
            return self.memory_budgeter.update_memory_usage(current_tokens)
        except Exception as e:
            logger.warning(f"Memory state update failed: {e}")
            return None
    
    def should_prefer_extractive_strategy(self) -> bool:
        """
        Check if extractive pointer strategy should be preferred.
        
        Returns:
            True if extractive strategy preferred due to memory pressure
        """
        if not self.memory_budgeting_enabled or self.memory_budgeter is None:
            return False
        
        try:
            return self.memory_budgeter.should_prefer_extractive_pointers()
        except Exception as e:
            logger.warning(f"Extractive preference check failed: {e}")
            return False
    
    def can_expand_context(self) -> bool:
        """
        Check if context expansion is allowed within per-decision limits.
        
        Returns:
            True if expansion is allowed
        """
        if not self.memory_budgeting_enabled or self.memory_budgeter is None:
            return True  # No limits when budgeting disabled
        
        try:
            return self.memory_budgeter.can_allow_expansion()
        except Exception as e:
            logger.warning(f"Expansion check failed: {e}")
            return True
    
    def record_context_expansion(self) -> None:
        """Record that a context expansion occurred."""
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            try:
                self.memory_budgeter.record_expansion()
            except Exception as e:
                logger.warning(f"Failed to record expansion: {e}")
    
    def start_new_decision(self) -> None:
        """Signal start of new decision context."""
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            try:
                self.memory_budgeter.reset_decision_context()
            except Exception as e:
                logger.warning(f"Failed to reset decision context: {e}")
    
    def complete_episode(self) -> None:
        """Signal completion of an episode."""
        if self.memory_budgeting_enabled and self.memory_budgeter is not None:
            try:
                self.memory_budgeter.record_episode()
            except Exception as e:
                logger.warning(f"Failed to record episode: {e}")
    
    def get_memory_performance_report(self) -> Dict[str, Any]:
        """
        Get memory budgeter performance report for telemetry.
        
        Returns:
            Performance report dictionary or empty dict if disabled
        """
        if not self.memory_budgeting_enabled or self.memory_budgeter is None:
            return {
                'memory_budgeting_enabled': False,
                'fallback_c_m': self.fallback_c_m
            }
        
        try:
            report = self.memory_budgeter.get_performance_report()
            report['memory_budgeting_enabled'] = True
            return report
        except Exception as e:
            logger.error(f"Failed to generate memory performance report: {e}")
            return {'error': str(e)}


def memory_aware_cost_decorator(get_memory_tokens_func: Callable[[], int]):
    """
    Decorator to make cost calculations memory-aware.
    
    Args:
        get_memory_tokens_func: Function that returns current memory token count
        
    Returns:
        Decorator function
    """
    def decorator(cost_func):
        @wraps(cost_func)
        def wrapper(self, *args, **kwargs):
            # Get base cost from original function
            base_cost = cost_func(self, *args, **kwargs)
            
            # Apply memory-aware cost adjustment if available
            if hasattr(self, 'get_adaptive_cost_multiplier'):
                try:
                    # Update memory context
                    current_tokens = get_memory_tokens_func()
                    if hasattr(self, 'update_memory_context'):
                        self.update_memory_context(current_tokens)
                    
                    # Apply adaptive cost multiplier
                    return self.get_adaptive_cost_multiplier(base_cost)
                except Exception as e:
                    logger.warning(f"Memory-aware cost calculation failed: {e}")
            
            return base_cost
        return wrapper
    return decorator


def memory_aware_action_decorator(action_type: str):
    """
    Decorator to make actions memory-aware and record them for oscillation detection.
    
    Args:
        action_type: Type of action ('expand', 'collapse', 'maintain')
        
    Returns:
        Decorator function
    """
    def decorator(action_func):
        @wraps(action_func)
        def wrapper(self, *args, **kwargs):
            # Record action start
            if hasattr(self, 'memory_budgeter') and self.memory_budgeter is not None:
                try:
                    self.memory_budgeter.record_action(action_type)
                except Exception as e:
                    logger.warning(f"Failed to record action {action_type}: {e}")
            
            # Execute original action
            result = action_func(self, *args, **kwargs)
            
            # Record expansion if this was an expand action
            if action_type == 'expand' and hasattr(self, 'record_context_expansion'):
                self.record_context_expansion()
            
            return result
        return wrapper
    return decorator


class MemoryBudgeterTelemetryCollector:
    """
    Collects telemetry data from memory budgeters across multiple schedulers.
    
    Aggregates performance data for centralized monitoring and alerting.
    """
    
    def __init__(self):
        self.registered_budgeters: Dict[str, MemoryLagrangeBudgeter] = {}
        self.collection_history: List[Dict[str, Any]] = []
    
    def register_budgeter(self, name: str, budgeter: MemoryLagrangeBudgeter) -> None:
        """Register a memory budgeter for telemetry collection."""
        self.registered_budgeters[name] = budgeter
        logger.info(f"Registered memory budgeter '{name}' for telemetry")
    
    def collect_all_telemetry(self) -> Dict[str, Any]:
        """
        Collect telemetry from all registered budgeters.
        
        Returns:
            Aggregated telemetry data
        """
        timestamp = time.time()
        collection = {
            'timestamp': timestamp,
            'budgeters': {}
        }
        
        # Collect from each registered budgeter
        for name, budgeter in self.registered_budgeters.items():
            try:
                report = budgeter.get_performance_report()
                collection['budgeters'][name] = report
            except Exception as e:
                logger.error(f"Failed to collect telemetry from '{name}': {e}")
                collection['budgeters'][name] = {'error': str(e)}
        
        # Compute aggregate statistics
        collection['aggregate'] = self._compute_aggregate_stats(collection['budgeters'])
        
        # Store in history
        self.collection_history.append(collection)
        
        # Limit history size
        if len(self.collection_history) > 1000:
            self.collection_history = self.collection_history[-500:]
        
        return collection
    
    def _compute_aggregate_stats(self, budgeter_reports: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compute aggregate statistics across all budgeters."""
        active_budgeters = [
            report for report in budgeter_reports.values()
            if 'error' not in report and report.get('current_state', {})
        ]
        
        if not active_budgeters:
            return {'active_budgeters': 0}
        
        # Aggregate pressure statistics
        pressures = []
        lambda_values = []
        c_m_values = []
        oscillation_rates = []
        
        for report in active_budgeters:
            try:
                current_state = report['current_state']
                pressures.append(current_state.get('pressure', 0))
                
                lagrange_state = report.get('lagrange_state', {})
                lambda_values.append(lagrange_state.get('lambda_current', 0))
                c_m_values.append(lagrange_state.get('c_m_current', 1))
                
                oscillation_stats = report.get('oscillation_stats', {})
                oscillation_rates.append(oscillation_stats.get('oscillation_rate', 0))
            except Exception as e:
                logger.warning(f"Failed to aggregate stats from report: {e}")
                continue
        
        return {
            'active_budgeters': len(active_budgeters),
            'pressure_stats': {
                'mean': float(sum(pressures) / len(pressures)) if pressures else 0,
                'max': max(pressures) if pressures else 0,
                'min': min(pressures) if pressures else 0
            },
            'lambda_stats': {
                'mean': float(sum(lambda_values) / len(lambda_values)) if lambda_values else 0,
                'max': max(lambda_values) if lambda_values else 0,
                'min': min(lambda_values) if lambda_values else 0
            },
            'c_m_stats': {
                'mean': float(sum(c_m_values) / len(c_m_values)) if c_m_values else 1,
                'max': max(c_m_values) if c_m_values else 1,
                'min': min(c_m_values) if c_m_values else 1
            },
            'oscillation_stats': {
                'mean_rate': float(sum(oscillation_rates) / len(oscillation_rates)) if oscillation_rates else 0,
                'max_rate': max(oscillation_rates) if oscillation_rates else 0
            }
        }
    
    def check_alert_conditions(self) -> List[Dict[str, Any]]:
        """
        Check for alert conditions across all budgeters.
        
        Returns:
            List of alert dictionaries
        """
        alerts = []
        
        try:
            latest_collection = self.collection_history[-1] if self.collection_history else None
            if not latest_collection:
                return alerts
            
            aggregate = latest_collection.get('aggregate', {})
            
            # High pressure alert
            pressure_stats = aggregate.get('pressure_stats', {})
            if pressure_stats.get('max', 0) > 0.95:
                alerts.append({
                    'type': 'high_memory_pressure',
                    'severity': 'critical',
                    'message': f"Memory pressure exceeded 95%: {pressure_stats['max']:.3f}",
                    'timestamp': latest_collection['timestamp']
                })
            
            # High oscillation rate alert
            oscillation_stats = aggregate.get('oscillation_stats', {})
            if oscillation_stats.get('max_rate', 0) > 0.5:
                alerts.append({
                    'type': 'high_oscillation_rate',
                    'severity': 'warning',
                    'message': f"Oscillation rate exceeded 50%: {oscillation_stats['max_rate']:.3f}",
                    'timestamp': latest_collection['timestamp']
                })
            
            # Check individual budgeters for completion criteria
            for name, report in latest_collection.get('budgeters', {}).items():
                if 'error' not in report:
                    try:
                        # Simulate completion check (would normally call budgeter method)
                        pressure_stats_individual = report.get('pressure_stats', {})
                        if not pressure_stats_individual.get('pressure_centered', False):
                            alerts.append({
                                'type': 'pressure_not_centered',
                                'severity': 'info',
                                'message': f"Budgeter '{name}' pressure not centered on target",
                                'timestamp': latest_collection['timestamp']
                            })
                    except Exception as e:
                        logger.warning(f"Failed to check completion criteria for '{name}': {e}")
        
        except Exception as e:
            logger.error(f"Failed to check alert conditions: {e}")
        
        return alerts


# Global telemetry collector instance
_global_telemetry_collector = MemoryBudgeterTelemetryCollector()


def get_memory_telemetry_collector() -> MemoryBudgeterTelemetryCollector:
    """Get the global memory budgeter telemetry collector."""
    return _global_telemetry_collector


def register_memory_budgeter_for_telemetry(name: str, budgeter: MemoryLagrangeBudgeter) -> None:
    """Register a memory budgeter with the global telemetry collector."""
    _global_telemetry_collector.register_budgeter(name, budgeter)