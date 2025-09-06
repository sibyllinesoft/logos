"""
Comprehensive demo orchestrator that integrates all SLO components.

This module provides a unified interface for managing Mini-ARC demonstrations
with comprehensive SLO monitoring, auto-degradation, failover capabilities,
and intelligent configuration management.
"""

import asyncio
import time
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from pathlib import Path
import json

from .latency_tracker import LatencyTracker, MetricType, LatencyMeasurer, AsyncLatencyMeasurer
from .slo_monitor import SLOMonitor, SLOViolation, PerformanceTier, SLOStatus
from .auto_degradation import AutoDegradationSystem, DegradationStep, SystemConfiguration
from .failover_controller import FailoverController, TraceRepository, FailoverReason
from .demo_integration import DemoSLOIntegration, BackstagePanelEnhancer
from .demo_config import (
    DemoConfigurationManager, 
    DemoContext, 
    PerformanceProfile,
    DemoScenario,
    AudienceProfile
)

logger = logging.getLogger(__name__)


@dataclass
class DemoSession:
    """Information about a demo session"""
    session_id: str
    name: str
    context: DemoContext
    profile: PerformanceProfile
    start_time: float
    end_time: Optional[float] = None
    total_attempts: int = 0
    successful_attempts: int = 0
    total_degradations: int = 0
    total_failovers: int = 0
    session_summary: Optional[Dict[str, Any]] = None


class DemoOrchestrator:
    """
    Comprehensive orchestrator for Mini-ARC demonstrations with full SLO integration.
    
    This class serves as the main entry point for demonstration management,
    coordinating all performance monitoring, auto-degradation, failover,
    and configuration systems to ensure professional demo experiences.
    
    Features:
    - Complete SLO system integration
    - Intelligent configuration management
    - Real-time performance monitoring  
    - Automatic degradation and recovery
    - Seamless failover to recorded traces
    - Comprehensive session management
    - Integration with existing monitoring infrastructure
    """
    
    def __init__(
        self,
        traces_directory: str = "traces",
        config_directory: str = "demo_configs",
        monitoring_port: int = 8080
    ):
        """Initialize the demo orchestrator with all SLO components"""
        
        # Initialize configuration management
        self.config_manager = DemoConfigurationManager(config_directory)
        
        # Initialize trace repository
        self.trace_repository = TraceRepository(traces_directory)
        
        # Initialize core SLO components
        self.latency_tracker = LatencyTracker(
            window_sizes=[60, 300, 900],  # 1m, 5m, 15m windows
            max_measurements=10000,
            cleanup_interval=30.0
        )
        
        # SLO monitor will be initialized with profile-specific thresholds
        self.slo_monitor: Optional[SLOMonitor] = None
        
        # Auto-degradation system will be initialized with profile config
        self.degradation_system: Optional[AutoDegradationSystem] = None
        
        # Failover controller
        self.failover_controller = FailoverController(
            trace_repository=self.trace_repository
        )
        
        # Integration layer for existing monitoring
        self.slo_integration: Optional[DemoSLOIntegration] = None
        self.backstage_enhancer: Optional[BackstagePanelEnhancer] = None
        
        # Session management
        self.current_session: Optional[DemoSession] = None
        self.session_history: List[DemoSession] = []
        
        # Configuration state
        self.current_config: Optional[Dict[str, Any]] = None
        self.applied_profile: Optional[PerformanceProfile] = None
        
        # Callbacks for external integration
        self.session_callbacks: List[Callable[[str, DemoSession], None]] = []
        self.alert_callbacks: List[Callable[[str, Dict[str, Any]], None]] = []
        
        # Monitoring state
        self.monitoring_port = monitoring_port
        self.is_active = False
        
        logger.info("Demo orchestrator initialized - ready for configuration")
    
    async def configure_for_demo(
        self,
        scenario: str,
        audience_profile: str,
        duration_minutes: int,
        audience_size: int,
        criticality: str = 'medium',
        **context_kwargs
    ) -> Dict[str, Any]:
        """
        Configure the orchestrator for a specific demo scenario.
        
        Args:
            scenario: Demo scenario type
            audience_profile: Target audience profile
            duration_minutes: Expected demo duration
            audience_size: Number of audience members
            criticality: Criticality level ('low', 'medium', 'high', 'critical')
            **context_kwargs: Additional context parameters
            
        Returns:
            Applied configuration summary
        """
        logger.info(f"Configuring for demo: {scenario} with {audience_size} {audience_profile}")
        
        # Create demo context
        context = self.config_manager.create_context_from_params(
            scenario=scenario,
            audience_profile=audience_profile,
            duration_minutes=duration_minutes,
            audience_size=audience_size,
            criticality=criticality,
            **context_kwargs
        )
        
        # Select optimal profile
        profile = self.config_manager.select_profile_for_context(context)
        
        # Apply configuration
        config = self.config_manager.apply_configuration(profile, context)
        
        # Initialize SLO components with profile configuration
        await self._initialize_slo_components(config)
        
        # Store configuration
        self.current_config = config
        self.applied_profile = profile
        
        logger.info(f"Demo configured with profile: {profile.name}")
        
        return {
            'profile': {
                'name': profile.name,
                'description': profile.description
            },
            'context': asdict(context),
            'configuration_applied': True,
            'slo_components_ready': True,
            'ready_for_session': True
        }
    
    async def _initialize_slo_components(self, config: Dict[str, Any]) -> None:
        """Initialize SLO components with profile configuration"""
        
        # Initialize SLO monitor with profile thresholds
        slo_config = config['slo_monitor']
        
        # Convert threshold data back to SLOThreshold objects
        from .slo_monitor import SLOThreshold
        thresholds = {}
        for tier_name, threshold_data in slo_config['thresholds'].items():
            tier = PerformanceTier(tier_name)
            thresholds[tier] = SLOThreshold(
                name=threshold_data['name'],
                median_ms=threshold_data['median_ms'],
                p95_ms=threshold_data['p95_ms'],
                window_size=threshold_data['window_size'],
                violation_threshold=threshold_data['violation_threshold'],
                recovery_threshold=threshold_data['recovery_threshold']
            )
        
        self.slo_monitor = SLOMonitor(
            latency_tracker=self.latency_tracker,
            thresholds=thresholds,
            error_budget_percent=slo_config['error_budget_percent'],
            monitoring_interval=slo_config['monitoring_interval']
        )
        
        # Initialize auto-degradation system
        degradation_config = config['auto_degradation']
        
        # Convert degradation configurations
        from .auto_degradation import DegradationConfig
        degradation_configs = {}
        for step_name, config_data in degradation_config['configurations'].items():
            step = DegradationStep(step_name)
            degradation_configs[step] = DegradationConfig(
                step=step,
                trigger_tier=PerformanceTier(config_data['trigger_tier']),
                beam_width=config_data.get('beam_width'),
                max_iterations=config_data.get('max_iterations'),
                timeout_ms=config_data.get('timeout_ms'),
                extractive_only=config_data.get('extractive_only'),
                disable_features=config_data.get('disable_features'),
                description=config_data.get('description', ''),
                recovery_delay=config_data.get('recovery_delay', 60.0)
            )
        
        self.degradation_system = AutoDegradationSystem(
            slo_monitor=self.slo_monitor,
            latency_tracker=self.latency_tracker,
            configurations=degradation_configs,
            recovery_buffer=degradation_config.get('recovery_buffer', 1.2)
        )
        
        # Update failover controller configuration
        failover_config = config['failover']
        from .failover_controller import FailoverStrategy, FailoverMode
        
        failover_strategy = FailoverStrategy(
            enabled=failover_config.get('enabled', True),
            mode=FailoverMode(failover_config.get('mode', 'gradual')),
            quality_threshold=failover_config.get('quality_threshold', 0.8),
            max_failover_duration=failover_config.get('max_failover_duration', 30.0),
            prefer_recent_traces=failover_config.get('prefer_recent_traces', True),
            maintain_timing_realism=failover_config.get('maintain_timing_realism', True),
            seamless_transition=failover_config.get('seamless_transition', True)
        )
        
        self.failover_controller.strategy = failover_strategy
        
        # Initialize integration layer
        self.slo_integration = DemoSLOIntegration(
            latency_tracker=self.latency_tracker,
            slo_monitor=self.slo_monitor,
            degradation_system=self.degradation_system,
            failover_controller=self.failover_controller,
            demo_config=config
        )
        
        self.backstage_enhancer = BackstagePanelEnhancer(self.slo_integration)
        
        # Register cross-component callbacks
        self._setup_component_callbacks()
        
        self.is_active = True
        logger.info("SLO components initialized and ready")
    
    def _setup_component_callbacks(self) -> None:
        """Setup callbacks between components and external systems"""
        if not self.slo_integration:
            return
        
        # Register callback for external API integration
        self.slo_integration.register_api_callback(self._handle_api_event)
        
        # Setup session event callbacks
        self.slo_monitor.register_tier_change_callback(self._on_tier_change)
        self.degradation_system.register_degradation_callback(self._on_degradation)
        self.failover_controller.register_failover_callback(self._on_failover)
    
    def _handle_api_event(self, event_data: Dict[str, Any]) -> None:
        """Handle events from SLO integration for external APIs"""
        event_type = event_data.get('type')
        data = event_data.get('data', {})
        
        # Notify external alert callbacks
        for callback in self.alert_callbacks:
            try:
                callback(event_type, data)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
    
    def _on_tier_change(self, old_tier: PerformanceTier, new_tier: PerformanceTier) -> None:
        """Handle performance tier changes"""
        if self.current_session:
            # Update session statistics based on tier changes
            if new_tier.value in ['acceptable', 'critical', 'failed']:
                self.current_session.total_degradations += 1
    
    def _on_degradation(self, degradation_event) -> None:
        """Handle degradation events"""
        if self.current_session:
            self.current_session.total_degradations += 1
    
    def _on_failover(self, failover_event) -> None:
        """Handle failover events"""
        if self.current_session:
            self.current_session.total_failovers += 1
    
    async def start_demo_session(
        self,
        session_name: str,
        session_id: Optional[str] = None
    ) -> DemoSession:
        """
        Start a new demo session with comprehensive monitoring.
        
        Args:
            session_name: Human-readable session name
            session_id: Optional session ID (generated if not provided)
            
        Returns:
            DemoSession object for the started session
        """
        if not self.is_active or not self.applied_profile:
            raise RuntimeError("Orchestrator not configured - call configure_for_demo() first")
        
        if self.current_session:
            logger.warning("Ending previous session before starting new one")
            await self.end_demo_session()
        
        # Generate session ID if not provided
        if not session_id:
            session_id = f"demo_{int(time.time())}"
        
        # Create session object
        session = DemoSession(
            session_id=session_id,
            name=session_name,
            context=self.config_manager.current_context,
            profile=self.applied_profile,
            start_time=time.time()
        )
        
        self.current_session = session
        
        # Start session in SLO integration
        if self.slo_integration:
            session_info = {
                'session_id': session_id,
                'name': session_name,
                'profile': self.applied_profile.name,
                'scenario': session.context.scenario.value,
                'audience_size': session.context.audience_size
            }
            self.slo_integration.start_demo_session(session_info)
        
        # Notify callbacks
        for callback in self.session_callbacks:
            try:
                callback('session_started', session)
            except Exception as e:
                logger.error(f"Session callback error: {e}")
        
        logger.info(f"Demo session started: {session_name} ({session_id})")
        return session
    
    async def end_demo_session(self) -> Optional[Dict[str, Any]]:
        """
        End the current demo session and generate summary.
        
        Returns:
            Session summary with performance analytics
        """
        if not self.current_session:
            logger.warning("No active session to end")
            return None
        
        session = self.current_session
        session.end_time = time.time()
        
        # Generate session summary from SLO integration
        if self.slo_integration:
            session_summary = self.slo_integration.end_demo_session()
            session.session_summary = session_summary
        
        # Add session to history
        self.session_history.append(session)
        
        # Clear current session
        self.current_session = None
        
        # Notify callbacks
        for callback in self.session_callbacks:
            try:
                callback('session_ended', session)
            except Exception as e:
                logger.error(f"Session callback error: {e}")
        
        logger.info(
            f"Demo session ended: {session.name} "
            f"(duration: {session.end_time - session.start_time:.1f}s, "
            f"attempts: {session.total_attempts}, "
            f"degradations: {session.total_degradations}, "
            f"failovers: {session.total_failovers})"
        )
        
        return session.session_summary
    
    async def solve_puzzle_with_monitoring(
        self,
        category: str,
        puzzle_id: str,
        attempt_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Solve a puzzle with full SLO monitoring and auto-degradation support.
        
        Args:
            category: Puzzle category (relational, size-ood, decoy)
            puzzle_id: Specific puzzle identifier
            attempt_id: Optional attempt identifier for tracking
            
        Returns:
            Solution result with performance metrics
        """
        if not self.current_session:
            raise RuntimeError("No active demo session - call start_demo_session() first")
        
        if not attempt_id:
            attempt_id = f"{category}_{puzzle_id}_{int(time.time())}"
        
        self.current_session.total_attempts += 1
        
        # Use latency measurement context manager
        async with AsyncLatencyMeasurer(
            tracker=self.latency_tracker,
            metric_type=MetricType.SOLVER_TOTAL,
            attempt_id=attempt_id,
            context={
                'category': category,
                'puzzle_id': puzzle_id,
                'session_id': self.current_session.session_id,
                'degradation_step': self.degradation_system.current_config.degradation_step.value
            }
        ):
            try:
                # Check if we should use failover
                if self.failover_controller.is_failed_over:
                    logger.info(f"Using failover trace for {category}:{puzzle_id}")
                    result = await self.failover_controller.execute_trace_playback(
                        trace=self.failover_controller.current_trace,
                        step_callback=lambda step, elapsed: logger.debug(f"Trace step: {step}"),
                        maintain_timing=True
                    )
                else:
                    # Use live solving with current degradation configuration
                    result = await self._solve_puzzle_live(category, puzzle_id, attempt_id)
                
                if result.get('success', False):
                    self.current_session.successful_attempts += 1
                
                return result
                
            except Exception as e:
                logger.error(f"Puzzle solving error for {category}:{puzzle_id}: {e}")
                
                # Trigger emergency failover on critical errors
                if not self.failover_controller.is_failed_over:
                    logger.warning("Triggering emergency failover due to solve error")
                    self.failover_controller.trigger_failover(
                        reason=FailoverReason.SYSTEM_ERROR,
                        context={
                            'error': str(e),
                            'category': category,
                            'puzzle_id': puzzle_id,
                            'attempt_id': attempt_id
                        },
                        category=category,
                        puzzle_id=puzzle_id
                    )
                    
                    # Retry with failover
                    if self.failover_controller.current_trace:
                        result = await self.failover_controller.execute_trace_playback(
                            trace=self.failover_controller.current_trace,
                            maintain_timing=True
                        )
                        return result
                
                return {
                    'success': False,
                    'error': str(e),
                    'attempt_id': attempt_id,
                    'failover_attempted': True
                }
    
    async def _solve_puzzle_live(
        self,
        category: str,
        puzzle_id: str,
        attempt_id: str
    ) -> Dict[str, Any]:
        """
        Solve puzzle using live system with current degradation settings.
        
        This is a placeholder for integration with the actual Mini-ARC solver.
        """
        # Get current system configuration
        config = self.degradation_system.current_config
        
        # Simulate solving with current configuration
        steps = [
            "Initializing solver with current configuration...",
            f"Beam width: {config.beam_width}, max iterations: {config.max_iterations}",
            f"Timeout: {config.timeout_ms}ms, extractive only: {config.extractive_only}",
            "Analyzing input pattern structure...",
            "Generating hypotheses with current beam width...",
            "Validating candidate solutions...",
        ]
        
        if config.extractive_only:
            steps.append("Using extractive-only mode for faster processing...")
        else:
            steps.extend([
                "Generating explanations...",
                "Computing confidence scores..."
            ])
        
        steps.append("Solution completed!")
        
        # Simulate realistic timing based on configuration
        base_time = 2000  # 2 seconds base
        time_factor = config.beam_width * config.max_iterations / 50  # Scale with complexity
        if config.extractive_only:
            time_factor *= 0.6  # Faster in extractive mode
        
        total_duration = base_time * time_factor
        
        # Simulate processing delay
        await asyncio.sleep(total_duration / 1000.0)
        
        return {
            'success': True,
            'solution': [[1, 2, 3], [4, 5, 6], [7, 8, 9]],  # Mock solution
            'steps': steps,
            'processing_time': total_duration / 1000.0,
            'confidence': 0.9 if not config.extractive_only else 0.8,
            'explanation': f"Live solving with {config.degradation_step.value} degradation",
            'attempt_id': attempt_id,
            'configuration': {
                'beam_width': config.beam_width,
                'max_iterations': config.max_iterations,
                'timeout_ms': config.timeout_ms,
                'extractive_only': config.extractive_only,
                'degradation_step': config.degradation_step.value
            }
        }
    
    def get_real_time_status(self) -> Dict[str, Any]:
        """Get comprehensive real-time status for monitoring systems"""
        if not self.is_active or not self.slo_integration:
            return {
                'active': False,
                'error': 'Orchestrator not configured'
            }
        
        status = self.slo_integration.get_comprehensive_status()
        
        # Add orchestrator-specific information
        status['orchestrator'] = {
            'is_active': self.is_active,
            'current_profile': self.applied_profile.name if self.applied_profile else None,
            'session_active': self.current_session is not None,
            'session_info': {
                'name': self.current_session.name if self.current_session else None,
                'duration': (
                    time.time() - self.current_session.start_time 
                    if self.current_session else 0
                ),
                'attempts': self.current_session.total_attempts if self.current_session else 0,
                'success_rate': (
                    self.current_session.successful_attempts / max(1, self.current_session.total_attempts) * 100
                    if self.current_session else 0
                )
            } if self.current_session else None
        }
        
        return status
    
    def get_backstage_metrics(self) -> Dict[str, Any]:
        """Get enhanced metrics for backstage panel"""
        if not self.backstage_enhancer:
            return {'error': 'Backstage enhancer not initialized'}
        
        return {
            'dominance': self.backstage_enhancer.get_enhanced_dominance_metrics(),
            'performance': self.backstage_enhancer.get_enhanced_performance_metrics(),
            'alerts': self.backstage_enhancer.get_enhanced_alerts(),
            'failover': self.backstage_enhancer.get_failover_status(),
            'health': self.backstage_enhancer.get_system_health_summary()
        }
    
    def emergency_failover(self) -> bool:
        """Trigger emergency failover"""
        if self.slo_integration:
            return self.slo_integration.emergency_failover()
        return False
    
    def force_recovery(self) -> bool:
        """Force recovery from degraded state"""
        if self.slo_integration:
            return self.slo_integration.force_recovery()
        return False
    
    def get_profile_recommendations(self) -> List[Dict[str, Any]]:
        """Get profile recommendations for current or default context"""
        context = (self.config_manager.current_context or 
                  self.config_manager.create_context_from_params(
                      scenario='customer_demo',
                      audience_profile='technical_managers',
                      duration_minutes=30,
                      audience_size=50
                  ))
        
        recommendations = self.config_manager.get_profile_recommendations(context)
        
        return [
            {
                'profile_key': profile_key,
                'name': profile.name,
                'description': profile.description,
                'reason': reason
            }
            for profile_key, profile, reason in recommendations
        ]
    
    def register_session_callback(self, callback: Callable[[str, DemoSession], None]) -> None:
        """Register callback for session events"""
        self.session_callbacks.append(callback)
    
    def register_alert_callback(self, callback: Callable[[str, Dict[str, Any]], None]) -> None:
        """Register callback for alert events"""
        self.alert_callbacks.append(callback)
    
    async def shutdown(self) -> None:
        """Shutdown the orchestrator and all components"""
        logger.info("Shutting down demo orchestrator...")
        
        # End current session if active
        if self.current_session:
            await self.end_demo_session()
        
        # Shutdown SLO components
        if self.latency_tracker:
            self.latency_tracker.shutdown()
        
        if self.slo_monitor:
            self.slo_monitor.shutdown()
        
        if self.degradation_system:
            self.degradation_system.shutdown()
        
        if self.failover_controller:
            self.failover_controller.shutdown()
        
        self.is_active = False
        logger.info("Demo orchestrator shutdown complete")


# Convenience function for quick setup
async def create_demo_orchestrator(
    scenario: str = 'customer_demo',
    audience_profile: str = 'technical_managers',
    duration_minutes: int = 30,
    audience_size: int = 50,
    criticality: str = 'medium',
    traces_directory: str = 'traces',
    config_directory: str = 'demo_configs'
) -> DemoOrchestrator:
    """
    Create and configure a demo orchestrator with sensible defaults.
    
    Returns:
        Configured DemoOrchestrator ready for session management
    """
    orchestrator = DemoOrchestrator(
        traces_directory=traces_directory,
        config_directory=config_directory
    )
    
    await orchestrator.configure_for_demo(
        scenario=scenario,
        audience_profile=audience_profile,
        duration_minutes=duration_minutes,
        audience_size=audience_size,
        criticality=criticality
    )
    
    return orchestrator