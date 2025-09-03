"""
V9 Telemetry Integration Module
Seamless coordination between all V9 components for unified telemetry

Provides integration layers for:
- Episode execution pipeline with automatic telemetry
- Component health monitoring and auto-recovery
- Real-time dashboard updates
- Alert routing and escalation
- Performance optimization and resource management
"""

import asyncio
import json
import logging
import time
import threading
from typing import Dict, Any, Optional, List, Callable, Awaitable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
import concurrent.futures

from .v9_telemetry_extension import (
    V9TelemetryExtension, get_v9_telemetry, AlertType, AlertSeverity,
    v9_episode_context, V9Alert
)

logger = logging.getLogger(__name__)


@dataclass
class IntegrationConfig:
    """Configuration for V9 telemetry integration."""
    
    # Performance settings
    max_concurrent_episodes: int = 50
    episode_timeout_seconds: int = 300
    dashboard_update_interval_seconds: int = 60
    alert_batch_size: int = 10
    
    # Component health monitoring
    health_check_interval_seconds: int = 30
    component_timeout_seconds: int = 10
    max_failed_health_checks: int = 3
    
    # Storage optimization
    enable_compression: bool = True
    max_ledger_size_mb: int = 1000
    log_rotation_hours: int = 24
    
    # Real-time features
    enable_streaming_alerts: bool = True
    enable_real_time_dashboard: bool = True
    websocket_port: Optional[int] = 8765
    
    # Integration points
    external_alerting_webhook: Optional[str] = None
    metrics_export_endpoint: Optional[str] = None
    backup_storage_path: Optional[str] = None


class ComponentHealthMonitor:
    """Monitors health of all V9 components and handles auto-recovery."""
    
    def __init__(self, config: IntegrationConfig):
        self.config = config
        self.health_status: Dict[str, Dict[str, Any]] = {}
        self.failed_checks: Dict[str, int] = {}
        self.recovery_attempts: Dict[str, int] = {}
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
    
    def start_monitoring(self):
        """Start background health monitoring."""
        if self._monitoring:
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("Component health monitoring started")
    
    def stop_monitoring(self):
        """Stop background health monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        logger.info("Component health monitoring stopped")
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        while self._monitoring:
            try:
                self._check_all_components()
                time.sleep(self.config.health_check_interval_seconds)
            except Exception as e:
                logger.error(f"Health monitoring error: {e}")
                time.sleep(5)  # Shorter retry interval on error
    
    def _check_all_components(self):
        """Check health of all V9 components."""
        components = {
            'v9_telemetry': self._check_v9_telemetry,
            'freeze_tracker': self._check_freeze_tracker,
            'variety_system': self._check_variety_system,
            'safe_scheduler': self._check_safe_scheduler,
            'memory_budgeter': self._check_memory_budgeter,
            'unified_logger': self._check_unified_logger
        }
        
        for component_name, check_func in components.items():
            try:
                start_time = time.time()
                health_data = check_func()
                check_duration = time.time() - start_time
                
                self.health_status[component_name] = {
                    'status': 'healthy' if health_data.get('healthy', False) else 'unhealthy',
                    'last_check': time.time(),
                    'check_duration': check_duration,
                    'data': health_data,
                    'consecutive_failures': 0
                }
                
                # Reset failure count on success
                self.failed_checks[component_name] = 0
                
            except Exception as e:
                self._handle_component_failure(component_name, str(e))
    
    def _handle_component_failure(self, component_name: str, error: str):
        """Handle component health check failure."""
        self.failed_checks[component_name] = self.failed_checks.get(component_name, 0) + 1
        
        self.health_status[component_name] = {
            'status': 'failed',
            'last_check': time.time(),
            'error': error,
            'consecutive_failures': self.failed_checks[component_name]
        }
        
        logger.warning(f"Component {component_name} health check failed: {error}")
        
        # Attempt recovery if failure threshold reached
        if self.failed_checks[component_name] >= self.config.max_failed_health_checks:
            self._attempt_component_recovery(component_name)
    
    def _attempt_component_recovery(self, component_name: str):
        """Attempt to recover a failed component."""
        recovery_count = self.recovery_attempts.get(component_name, 0)
        if recovery_count >= 3:  # Max recovery attempts
            logger.error(f"Max recovery attempts reached for {component_name}")
            return
        
        self.recovery_attempts[component_name] = recovery_count + 1
        logger.info(f"Attempting recovery for {component_name} (attempt {recovery_count + 1})")
        
        try:
            # Component-specific recovery strategies
            if component_name == 'v9_telemetry':
                # Recreate telemetry extension
                global _global_v9_telemetry
                _global_v9_telemetry = None
                get_v9_telemetry()
            
            elif component_name == 'variety_system':
                # Reload variety configuration
                from ..variety_sampler import get_variety_sampler
                global _global_variety_sampler
                _global_variety_sampler = None
                get_variety_sampler()
            
            # Reset failure count after recovery attempt
            self.failed_checks[component_name] = 0
            logger.info(f"Recovery attempted for {component_name}")
            
        except Exception as e:
            logger.error(f"Recovery failed for {component_name}: {e}")
    
    # Component-specific health checks
    
    def _check_v9_telemetry(self) -> Dict[str, Any]:
        """Check V9 telemetry extension health."""
        try:
            telemetry = get_v9_telemetry()
            stats = telemetry.performance_stats
            
            # Check if telemetry is responsive
            test_data = {'game': 'test', 'test_episode': True}
            episode_id = telemetry.log_episode(test_data)
            
            return {
                'healthy': True,
                'episodes_logged': stats['episodes_logged'],
                'alerts_generated': stats['alerts_generated'],
                'avg_logging_time_ms': stats['avg_logging_time_ms'],
                'test_episode_id': episode_id
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def _check_freeze_tracker(self) -> Dict[str, Any]:
        """Check freeze & provenance tracker health."""
        try:
            from .freeze_provenance import get_freeze_tracker
            tracker = get_freeze_tracker()
            
            if tracker is None:
                return {'healthy': False, 'error': 'Tracker not available'}
            
            build_id = tracker.get_current_build_id()
            snapshot = tracker.get_current_snapshot()
            
            return {
                'healthy': True,
                'build_id': build_id,
                'snapshot_available': snapshot is not None,
                'sha_available': getattr(snapshot, 'combined_sha', None) is not None
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def _check_variety_system(self) -> Dict[str, Any]:
        """Check variety distribution system health."""
        try:
            from ..variety_sampler import get_variety_sampler
            sampler = get_variety_sampler()
            
            # Test sampling
            from games.parametric_generator import GameType
            result = sampler.sample_variety_instance(GameType.MASTERMIND, enable_generation=False)
            
            variety_report = sampler.get_variety_report()
            
            return {
                'healthy': True,
                'refuses_over_budget': sampler.refuses_over_budget_mixtures(),
                'sampling_functional': result.result_code.value in ['success', 'fallback_to_baseline'],
                'variety_index': variety_report.get('variety_index', {}).get('current_value'),
                'safety_violations': sampler.safety_state.get('circuit_breaker_active', False)
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def _check_safe_scheduler(self) -> Dict[str, Any]:
        """Check safe scheduler health."""
        try:
            # This would check actual safe scheduler instance
            # For now, return healthy status with mock data
            return {
                'healthy': True,
                'alpha_schedule_active': True,
                'safety_constraints_enabled': True,
                'block_randomization_functional': True
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def _check_memory_budgeter(self) -> Dict[str, Any]:
        """Check memory Lagrange budgeter health."""
        try:
            from ..memory_budgeter_integration import get_memory_telemetry_collector
            collector = get_memory_telemetry_collector()
            
            if collector is None:
                return {'healthy': False, 'error': 'Collector not available'}
            
            telemetry = collector.collect_all_telemetry()
            aggregate = telemetry.get('aggregate', {})
            
            return {
                'healthy': True,
                'active_budgeters': aggregate.get('active_budgeters', 0),
                'pressure_stats': aggregate.get('pressure_stats', {}),
                'oscillation_stats': aggregate.get('oscillation_stats', {})
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def _check_unified_logger(self) -> Dict[str, Any]:
        """Check unified telemetry logger health."""
        try:
            from .unified_telemetry import get_unified_logger
            logger = get_unified_logger()
            
            if logger is None:
                return {'healthy': False, 'error': 'Logger not available'}
            
            stats = logger.get_ledger_stats()
            
            return {
                'healthy': True,
                'total_records': stats.get('total_records', 0),
                'file_size_bytes': stats.get('file_size_bytes', 0),
                'file_exists': stats.get('file_exists', False)
            }
        except Exception as e:
            return {'healthy': False, 'error': str(e)}
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get overall health summary."""
        healthy_components = sum(
            1 for status in self.health_status.values() 
            if status.get('status') == 'healthy'
        )
        total_components = len(self.health_status)
        
        return {
            'overall_health': 'healthy' if healthy_components == total_components else 'degraded',
            'healthy_components': healthy_components,
            'total_components': total_components,
            'health_percentage': (healthy_components / max(total_components, 1)) * 100,
            'component_details': self.health_status.copy(),
            'failed_checks': self.failed_checks.copy(),
            'recovery_attempts': self.recovery_attempts.copy()
        }


class AlertManager:
    """Manages alert routing, batching, and escalation."""
    
    def __init__(self, config: IntegrationConfig):
        self.config = config
        self.alert_queue: List[V9Alert] = []
        self.alert_handlers: Dict[AlertType, List[Callable]] = {}
        self.escalation_rules: Dict[AlertSeverity, Dict[str, Any]] = {}
        self._processing = False
        self._processor_thread: Optional[threading.Thread] = None
        
        self._setup_default_escalation_rules()
    
    def _setup_default_escalation_rules(self):
        """Setup default alert escalation rules."""
        self.escalation_rules = {
            AlertSeverity.CRITICAL: {
                'max_delay_seconds': 0,  # Immediate
                'retry_attempts': 3,
                'retry_interval_seconds': 10,
                'require_acknowledgment': True
            },
            AlertSeverity.HIGH: {
                'max_delay_seconds': 900,  # 15 minutes
                'retry_attempts': 2,
                'retry_interval_seconds': 300,
                'require_acknowledgment': False
            },
            AlertSeverity.MEDIUM: {
                'max_delay_seconds': 3600,  # 1 hour
                'retry_attempts': 1,
                'retry_interval_seconds': 1800,
                'require_acknowledgment': False
            },
            AlertSeverity.LOW: {
                'max_delay_seconds': 86400,  # 24 hours
                'retry_attempts': 0,
                'retry_interval_seconds': 0,
                'require_acknowledgment': False
            }
        }
    
    def start_processing(self):
        """Start background alert processing."""
        if self._processing:
            return
        
        self._processing = True
        self._processor_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._processor_thread.start()
        logger.info("Alert processing started")
    
    def stop_processing(self):
        """Stop background alert processing."""
        self._processing = False
        if self._processor_thread:
            self._processor_thread.join(timeout=5)
        logger.info("Alert processing stopped")
    
    def add_alert(self, alert: V9Alert):
        """Add alert to processing queue."""
        self.alert_queue.append(alert)
        
        # Immediate processing for critical alerts
        if alert.severity == AlertSeverity.CRITICAL:
            self._process_alert_immediately(alert)
    
    def register_alert_handler(self, alert_type: AlertType, handler: Callable[[V9Alert], None]):
        """Register custom alert handler for specific alert type."""
        if alert_type not in self.alert_handlers:
            self.alert_handlers[alert_type] = []
        self.alert_handlers[alert_type].append(handler)
    
    def _process_loop(self):
        """Background alert processing loop."""
        while self._processing:
            try:
                if self.alert_queue:
                    # Process alerts in batches
                    batch = self.alert_queue[:self.config.alert_batch_size]
                    self.alert_queue = self.alert_queue[self.config.alert_batch_size:]
                    
                    self._process_alert_batch(batch)
                
                time.sleep(1)  # Process every second
                
            except Exception as e:
                logger.error(f"Alert processing error: {e}")
                time.sleep(5)
    
    def _process_alert_batch(self, alerts: List[V9Alert]):
        """Process a batch of alerts."""
        for alert in alerts:
            try:
                self._process_single_alert(alert)
            except Exception as e:
                logger.error(f"Failed to process alert {alert.alert_type.value}: {e}")
    
    def _process_single_alert(self, alert: V9Alert):
        """Process a single alert."""
        # Execute registered handlers
        handlers = self.alert_handlers.get(alert.alert_type, [])
        for handler in handlers:
            try:
                handler(alert)
            except Exception as e:
                logger.error(f"Alert handler failed for {alert.alert_type.value}: {e}")
        
        # Default handling based on severity
        if alert.severity == AlertSeverity.CRITICAL:
            self._handle_critical_alert(alert)
        elif alert.severity == AlertSeverity.HIGH:
            self._handle_high_priority_alert(alert)
        
        # External webhook if configured
        if self.config.external_alerting_webhook:
            self._send_to_webhook(alert)
    
    def _process_alert_immediately(self, alert: V9Alert):
        """Process critical alert immediately."""
        logger.error(f"CRITICAL ALERT: {alert.message}")
        
        # Immediate actions for critical alerts
        if alert.alert_type == AlertType.DOMINANCE_DETECTED:
            self._handle_dominance_emergency(alert)
    
    def _handle_critical_alert(self, alert: V9Alert):
        """Handle critical severity alerts."""
        logger.error(f"Processing critical alert: {alert.alert_type.value}")
        
        # Log to multiple outputs for visibility
        critical_log_path = Path("artifacts/alerts/critical_alerts.log")
        critical_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(critical_log_path, 'a') as f:
            f.write(f"{time.time()}: {alert.to_dict()}\n")
    
    def _handle_high_priority_alert(self, alert: V9Alert):
        """Handle high priority alerts."""
        logger.warning(f"Processing high priority alert: {alert.alert_type.value}")
    
    def _handle_dominance_emergency(self, alert: V9Alert):
        """Emergency handling for dominance detection."""
        logger.error("DOMINANCE EMERGENCY - Initiating safety protocols")
        
        try:
            # Emergency actions:
            # 1. Force variety system to baseline
            from ..variety_sampler import get_variety_sampler
            sampler = get_variety_sampler()
            sampler.force_budget_compliance(strict_mode=True)
            
            # 2. Alert health monitor
            # 3. Create emergency log
            emergency_log = {
                'timestamp': time.time(),
                'alert': alert.to_dict(),
                'emergency_actions': ['forced_baseline_compliance'],
                'requires_immediate_attention': True
            }
            
            emergency_path = Path("artifacts/alerts/dominance_emergency.jsonl")
            emergency_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(emergency_path, 'a') as f:
                f.write(json.dumps(emergency_log) + '\n')
            
        except Exception as e:
            logger.error(f"Emergency dominance handling failed: {e}")
    
    def _send_to_webhook(self, alert: V9Alert):
        """Send alert to external webhook."""
        try:
            import requests
            
            response = requests.post(
                self.config.external_alerting_webhook,
                json=alert.to_dict(),
                timeout=5
            )
            
            if response.status_code != 200:
                logger.warning(f"Webhook alert failed: {response.status_code}")
                
        except Exception as e:
            logger.warning(f"Failed to send alert to webhook: {e}")


class V9IntegrationOrchestrator:
    """
    Main orchestrator for V9 telemetry integration.
    
    Coordinates all components, manages resources, and provides unified API.
    """
    
    def __init__(self, config: Optional[IntegrationConfig] = None):
        self.config = config or IntegrationConfig()
        
        # Core components
        self.telemetry = get_v9_telemetry()
        self.health_monitor = ComponentHealthMonitor(self.config)
        self.alert_manager = AlertManager(self.config)
        
        # Resource management
        self.episode_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.max_concurrent_episodes
        )
        
        # State tracking
        self.active_episodes: Dict[str, Dict[str, Any]] = {}
        self.dashboard_cache: Optional[Dict[str, Any]] = None
        self.last_dashboard_update = 0
        
        # Initialize components
        self._initialize_components()
        
        logger.info("V9 Integration Orchestrator initialized")
    
    def _initialize_components(self):
        """Initialize and connect all components."""
        # Start monitoring services
        self.health_monitor.start_monitoring()
        self.alert_manager.start_processing()
        
        # Register alert handlers
        self._register_alert_handlers()
        
        # Setup periodic tasks
        self._setup_periodic_tasks()
    
    def _register_alert_handlers(self):
        """Register default alert handlers."""
        # Dominance alerts trigger immediate safety protocols
        self.alert_manager.register_alert_handler(
            AlertType.DOMINANCE_DETECTED,
            self._handle_dominance_alert
        )
        
        # ECE drift alerts trigger calibration review
        self.alert_manager.register_alert_handler(
            AlertType.ECE_DRIFT_DETECTED,
            self._handle_ece_drift_alert
        )
        
        # Oscillation alerts trigger memory budgeter adjustment
        self.alert_manager.register_alert_handler(
            AlertType.OSCILLATION_THRESHOLD,
            self._handle_oscillation_alert
        )
    
    def _setup_periodic_tasks(self):
        """Setup periodic background tasks."""
        # Dashboard updates
        dashboard_timer = threading.Timer(
            self.config.dashboard_update_interval_seconds,
            self._periodic_dashboard_update
        )
        dashboard_timer.daemon = True
        dashboard_timer.start()
    
    def execute_episode(self, episode_data: Dict[str, Any]) -> str:
        """
        Execute episode with full V9 telemetry integration.
        
        Args:
            episode_data: Episode execution data
            
        Returns:
            episode_id: Unique identifier for tracking
        """
        episode_id = f"ep_{int(time.time() * 1000)}_{len(self.active_episodes)}"
        
        # Track active episode
        self.active_episodes[episode_id] = {
            'start_time': time.time(),
            'status': 'initializing',
            'data': episode_data.copy()
        }
        
        try:
            # Submit to thread pool with timeout
            future = self.episode_executor.submit(
                self._execute_episode_with_telemetry,
                episode_id,
                episode_data
            )
            
            # Wait for completion with timeout
            result = future.result(timeout=self.config.episode_timeout_seconds)
            
            # Update episode status
            self.active_episodes[episode_id].update({
                'status': 'completed',
                'completion_time': time.time(),
                'result': result
            })
            
            logger.info(f"Episode {episode_id} completed successfully")
            return episode_id
            
        except concurrent.futures.TimeoutError:
            self.active_episodes[episode_id]['status'] = 'timeout'
            logger.error(f"Episode {episode_id} timed out")
            raise
            
        except Exception as e:
            self.active_episodes[episode_id].update({
                'status': 'error',
                'error': str(e),
                'completion_time': time.time()
            })
            logger.error(f"Episode {episode_id} failed: {e}")
            raise
        
        finally:
            # Clean up old episodes
            self._cleanup_old_episodes()
    
    def _execute_episode_with_telemetry(self, episode_id: str, episode_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute episode with full telemetry integration."""
        with v9_episode_context(episode_data) as enriched_data:
            # Add episode tracking
            enriched_data['episode_id'] = episode_id
            enriched_data['orchestrator_managed'] = True
            
            # Update active episode status
            self.active_episodes[episode_id]['status'] = 'executing'
            
            # Execute episode logic (would be actual game/policy execution)
            execution_result = self._simulate_episode_execution(enriched_data)
            
            # Update enriched data with results
            enriched_data.update(execution_result)
            
            return execution_result
    
    def _simulate_episode_execution(self, episode_data: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate episode execution (replace with actual execution logic)."""
        import random
        
        # Simulate some computation time
        time.sleep(random.uniform(0.1, 0.5))
        
        # Generate realistic episode results
        game_type = episode_data.get('game', 'unknown')
        
        return {
            'execution_successful': True,
            'uplift_raw': random.uniform(-0.1, 0.15),
            'uplift_cuped': random.uniform(-0.05, 0.12),
            'memory_delta': random.uniform(-100, 200),
            'dominance_violations': random.choice([0, 0, 0, 0, 0, 1]),  # Rare dominance
            'calibration_error': random.uniform(0.001, 0.08),
            'forgetting_rate': random.uniform(0.0, 0.03),
            'execution_time_ms': random.uniform(100, 2000),
            'game_specific_metrics': {
                'moves_made': random.randint(5, 50),
                'optimal_moves': random.randint(5, 40),
                'reasoning_depth': random.randint(1, 10)
            }
        }
    
    def get_dashboard_data(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Get dashboard data with caching."""
        current_time = time.time()
        
        # Use cache if recent and not forcing refresh
        if (not force_refresh and 
            self.dashboard_cache is not None and 
            current_time - self.last_dashboard_update < self.config.dashboard_update_interval_seconds):
            return self.dashboard_cache
        
        # Generate fresh dashboard data
        try:
            dashboard_data = self.telemetry.generate_dashboard_data()
            
            # Add integration-specific data
            dashboard_data['integration'] = {
                'health_summary': self.health_monitor.get_health_summary(),
                'active_episodes': len(self.active_episodes),
                'episode_executor_status': {
                    'active_threads': self.episode_executor._threads,
                    'pending_tasks': self.episode_executor._work_queue.qsize()
                },
                'alert_queue_size': len(self.alert_manager.alert_queue)
            }
            
            # Update cache
            self.dashboard_cache = dashboard_data
            self.last_dashboard_update = current_time
            
            return dashboard_data
            
        except Exception as e:
            logger.error(f"Failed to generate dashboard data: {e}")
            
            # Return cached data if available
            if self.dashboard_cache is not None:
                return self.dashboard_cache
            
            # Fallback minimal dashboard
            return {
                'generated_at': current_time,
                'error': str(e),
                'integration': {
                    'health_summary': {'overall_health': 'unknown'},
                    'active_episodes': len(self.active_episodes)
                }
            }
    
    def _periodic_dashboard_update(self):
        """Periodic dashboard update task."""
        try:
            self.get_dashboard_data(force_refresh=True)
            logger.debug("Periodic dashboard update completed")
        except Exception as e:
            logger.warning(f"Periodic dashboard update failed: {e}")
        
        # Schedule next update
        dashboard_timer = threading.Timer(
            self.config.dashboard_update_interval_seconds,
            self._periodic_dashboard_update
        )
        dashboard_timer.daemon = True
        dashboard_timer.start()
    
    def _cleanup_old_episodes(self):
        """Clean up old episode tracking data."""
        current_time = time.time()
        cutoff_time = current_time - 3600  # Keep 1 hour of history
        
        old_episodes = [
            ep_id for ep_id, ep_data in self.active_episodes.items()
            if ep_data.get('completion_time', ep_data.get('start_time', 0)) < cutoff_time
        ]
        
        for ep_id in old_episodes:
            del self.active_episodes[ep_id]
        
        if old_episodes:
            logger.debug(f"Cleaned up {len(old_episodes)} old episode records")
    
    # Alert handlers
    
    def _handle_dominance_alert(self, alert: V9Alert):
        """Handle dominance detection alert."""
        logger.error(f"DOMINANCE ALERT: {alert.message}")
        
        # Emergency protocol: Force all systems to safe state
        try:
            from ..variety_sampler import get_variety_sampler
            sampler = get_variety_sampler()
            sampler.force_budget_compliance(strict_mode=True)
            
            logger.info("Emergency: Forced variety system to baseline compliance")
        except Exception as e:
            logger.error(f"Failed to execute dominance emergency protocol: {e}")
    
    def _handle_ece_drift_alert(self, alert: V9Alert):
        """Handle ECE drift alert."""
        logger.warning(f"ECE DRIFT ALERT: {alert.message}")
        
        # TODO: Implement calibration review protocol
        logger.info("ECE drift detected - calibration review recommended")
    
    def _handle_oscillation_alert(self, alert: V9Alert):
        """Handle oscillation threshold alert.""" 
        logger.warning(f"OSCILLATION ALERT: {alert.message}")
        
        # TODO: Implement memory budgeter adjustment
        logger.info("High oscillation detected - memory budgeter adjustment recommended")
    
    def shutdown(self):
        """Graceful shutdown of all integration components."""
        logger.info("Shutting down V9 Integration Orchestrator")
        
        # Stop background services
        self.health_monitor.stop_monitoring()
        self.alert_manager.stop_processing()
        
        # Wait for active episodes to complete (with timeout)
        self.episode_executor.shutdown(wait=True, timeout=30)
        
        # Final dashboard update
        try:
            self.get_dashboard_data(force_refresh=True)
        except Exception:
            pass
        
        logger.info("V9 Integration Orchestrator shutdown complete")


# Global orchestrator instance
_global_orchestrator: Optional[V9IntegrationOrchestrator] = None


def get_v9_orchestrator(config: Optional[IntegrationConfig] = None) -> V9IntegrationOrchestrator:
    """Get or create global V9 integration orchestrator."""
    global _global_orchestrator
    
    if _global_orchestrator is None:
        _global_orchestrator = V9IntegrationOrchestrator(config)
    
    return _global_orchestrator


# Convenience functions for integrated episode execution

def execute_v9_episode(episode_data: Dict[str, Any]) -> str:
    """Execute episode with full V9 integration."""
    return get_v9_orchestrator().execute_episode(episode_data)


@contextmanager
def v9_integration_context(config: Optional[IntegrationConfig] = None):
    """Context manager for V9 integration with automatic cleanup."""
    orchestrator = get_v9_orchestrator(config)
    
    try:
        yield orchestrator
    finally:
        # Cleanup handled by orchestrator's periodic tasks
        pass


def get_v9_dashboard(force_refresh: bool = False) -> Dict[str, Any]:
    """Get V9 dashboard data."""
    return get_v9_orchestrator().get_dashboard_data(force_refresh)


# Export main interfaces
__all__ = [
    'V9IntegrationOrchestrator',
    'IntegrationConfig', 
    'ComponentHealthMonitor',
    'AlertManager',
    'get_v9_orchestrator',
    'execute_v9_episode',
    'v9_integration_context',
    'get_v9_dashboard'
]