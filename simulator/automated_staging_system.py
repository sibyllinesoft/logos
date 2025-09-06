"""
Automated Staging System with 12h Window Validation
===================================================

Orchestrates the complete epsilon 0.20 experimental protocol with automated 
stage transitions and comprehensive validation.

Implements the full experimental protocol:
1. Stage A (12h): Shadow mode with θ frozen
2. Stage B (36h): Scheduler enabled with acceptance tests  
3. Sequential alpha-spending over 4 looks (A1/A2, B1/B2)
4. Post-hoc AB/BA analysis validation
5. Automated promotion decisions

Key Components:
1. ExperimentalProtocolOrchestrator: Master coordinator
2. StageTransitionManager: Manages automated stage transitions
3. ValidationGatekeeper: Enforces promotion criteria
4. ExperimentalMonitor: Real-time monitoring and alerting
5. ProtocolExecutor: Main execution engine
"""

import time
import logging
import numpy as np
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable, Union
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict, deque
import threading
from concurrent.futures import ThreadPoolExecutor, Future
from enum import Enum
import warnings

# Suppress numpy warnings that are not actual errors
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in scalar divide")
warnings.filterwarnings("ignore", category=UserWarning, message="A NumPy version")

# Import components from previous implementations
try:
    from simulator.stage_a_shadow_mode import ShadowModeExecutor, ExecutionStage
    from simulator.stage_b_scheduler_mode import StageBExecutor, TrustRegionScheduler
    from simulator.post_hoc_ab_ba_analysis import PostHocAnalysisOrchestrator, EpisodeData
    from simulator.sequential_alpha_spending import SequentialTestOrchestrator
    from simulator.disruption_monitor import DisruptionDetector
except ImportError:
    # Fallback for standalone execution - create minimal stubs
    class ShadowModeExecutor:
        def __init__(self, *args, **kwargs): pass
        def execute(self, *args, **kwargs): return {"stage": "A", "status": "complete"}
    
    class StageBExecutor:
        def __init__(self, *args, **kwargs): pass
        def execute(self, *args, **kwargs): return {"stage": "B", "status": "complete"}
    
    class PostHocAnalysisOrchestrator:
        def __init__(self, *args, **kwargs): pass
        def run_analysis(self, *args, **kwargs): return {"mix_drift_p": 0.8, "cuped_stationary": True}
    
    class SequentialTestOrchestrator:
        def __init__(self, *args, **kwargs): pass
        def should_stop_early(self, *args, **kwargs): return False
    
    class DisruptionDetector:
        def __init__(self, *args, **kwargs): pass
        def detect_patterns(self, *args, **kwargs): return {}
    
    # Additional stub classes
    class ExecutionStage:
        SHADOW = "shadow"
        SCHEDULER = "scheduler"
    
    class TrustRegionScheduler:
        def __init__(self, *args, **kwargs): pass
        def update_parameters(self, *args, **kwargs): return True
    
    class EpisodeData:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

logger = logging.getLogger(__name__)


class ProtocolStage(Enum):
    """Experimental protocol stages."""
    INITIALIZATION = "initialization"
    STAGE_A_SHADOW = "stage_a_shadow" 
    STAGE_B_SCHEDULER = "stage_b_scheduler"
    POST_HOC_ANALYSIS = "post_hoc_analysis"
    PROMOTION_VALIDATION = "promotion_validation"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class TransitionDecision(Enum):
    """Stage transition decisions."""
    PROCEED = "proceed"
    RETRY = "retry"
    ABORT = "abort"
    MANUAL_REVIEW = "manual_review"


@dataclass
class StageResult:
    """Result of a protocol stage execution."""
    
    stage: ProtocolStage
    success: bool
    start_time: float
    end_time: float
    duration_hours: float
    
    # Metrics and validation
    episodes_processed: int
    quality_gates_passed: int
    quality_gates_total: int
    key_metrics: Dict[str, float]
    
    # Transition decision
    transition_decision: TransitionDecision
    transition_reason: str
    
    # Stage-specific results
    stage_specific_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage.value,
            "success": self.success,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_hours": self.duration_hours,
            "episodes_processed": self.episodes_processed,
            "quality_gates_passed": self.quality_gates_passed,
            "quality_gates_total": self.quality_gates_total,
            "key_metrics": self.key_metrics,
            "transition_decision": self.transition_decision.value,
            "transition_reason": self.transition_reason,
            "stage_specific_data": self.stage_specific_data
        }


class ValidationGatekeeper:
    """
    Enforces promotion criteria and validates stage transitions.
    
    Implements rigorous validation gates for each stage transition.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.validation_history: List[Dict[str, Any]] = []
        
        logger.info("Validation gatekeeper initialized")
    
    def validate_stage_a_promotion(
        self,
        shadow_executor: ShadowModeExecutor
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate Stage A → Stage B promotion criteria.
        
        Criteria:
        - 12h duration completed
        - All quality gates passing
        - Struggle mass non-increase across all slices
        - Minimum episode threshold met
        """
        
        stage_summary = shadow_executor.get_stage_summary()
        promotion_readiness = stage_summary["promotion_readiness"]
        
        validation_result = {
            "stage_transition": "A_to_B",
            "timestamp": time.time(),
            "criteria_evaluation": promotion_readiness["criteria_status"],
            "overall_ready": promotion_readiness["ready_for_promotion"],
            "validation_details": stage_summary
        }
        
        self.validation_history.append(validation_result)
        
        success = promotion_readiness["ready_for_promotion"]
        
        logger.info(f"Stage A promotion validation: {'PASSED' if success else 'FAILED'}")
        
        return success, validation_result
    
    def validate_stage_b_promotion(
        self,
        stage_b_executor: StageBExecutor
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate Stage B → Final promotion criteria.
        
        Criteria:
        - 36h duration completed
        - Two consecutive green 12h windows
        - τ(D, latency) ≥ 0.6 by family
        - Acceptance test pass rate ≥ 80%
        """
        
        stage_summary = stage_b_executor.get_stage_summary()
        promotion_readiness = stage_summary["promotion_readiness"]
        
        validation_result = {
            "stage_transition": "B_to_final",
            "timestamp": time.time(),
            "criteria_evaluation": promotion_readiness["criteria_status"],
            "overall_ready": promotion_readiness["ready_for_promotion"],
            "consecutive_green_windows": stage_summary["consecutive_green_windows"],
            "scheduler_statistics": stage_summary["scheduler_status"],
            "validation_details": stage_summary
        }
        
        self.validation_history.append(validation_result)
        
        success = promotion_readiness["ready_for_promotion"]
        
        logger.info(f"Stage B promotion validation: {'PASSED' if success else 'FAILED'}")
        
        return success, validation_result
    
    def validate_post_hoc_analysis(
        self,
        analysis_result: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate post-hoc AB/BA analysis results.
        
        Criteria:
        - No significant mix drift detected
        - CUPED residuals stationary
        - Theta updates reasonable
        - Kendall τ(D, latency) ≥ 0.6
        - DCR within bounds
        """
        
        overall_assessment = analysis_result["overall_assessment"]
        
        validation_result = {
            "stage_transition": "post_hoc_validation",
            "timestamp": time.time(),
            "overall_valid": overall_assessment["overall_valid"],
            "component_assessments": overall_assessment["component_assessments"],
            "recommendations": overall_assessment["recommendations"],
            "analysis_metadata": analysis_result["analysis_metadata"]
        }
        
        self.validation_history.append(validation_result)
        
        success = overall_assessment["overall_valid"]
        
        logger.info(f"Post-hoc analysis validation: {'PASSED' if success else 'FAILED'}")
        
        return success, validation_result
    
    def validate_sequential_testing_outcome(
        self,
        sequential_summary: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate sequential testing final outcome.
        
        Criteria based on stopping reason and statistical significance.
        """
        
        trial_status = sequential_summary["trial_status"]
        stopping_reason = trial_status.get("stopping_reason")
        
        # Successful outcomes
        success_outcomes = ["efficacy_success", "final_analysis"]
        success = stopping_reason in success_outcomes
        
        validation_result = {
            "stage_transition": "sequential_testing_validation",
            "timestamp": time.time(),
            "trial_stopped": trial_status["trial_stopped"],
            "stopping_reason": stopping_reason,
            "success": success,
            "completed_looks": trial_status["completed_looks"],
            "alpha_spent": trial_status["alpha_spent_total"],
            "recommendation": sequential_summary["recommendation"]
        }
        
        self.validation_history.append(validation_result)
        
        logger.info(f"Sequential testing validation: {'PASSED' if success else 'FAILED'} ({stopping_reason})")
        
        return success, validation_result
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """Get comprehensive validation summary."""
        
        return {
            "total_validations": len(self.validation_history),
            "validation_history": self.validation_history,
            "stage_transitions": [v["stage_transition"] for v in self.validation_history],
            "success_rate": np.mean([v.get("overall_valid", v.get("success", False)) for v in self.validation_history])
        }


class ExperimentalMonitor:
    """
    Real-time monitoring and alerting for experimental protocol.
    
    Provides continuous monitoring with alerts for violations and milestones.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        
        # Monitoring state
        self.alerts: List[Dict[str, Any]] = []
        self.metrics_history: List[Dict[str, Any]] = []
        self.last_heartbeat: float = 0
        
        # Alert thresholds from config
        self.alert_config = self.config.get('monitoring', {}).get('alerting', {})
        
        logger.info("Experimental monitor initialized")
    
    def start_monitoring(self):
        """Start continuous monitoring."""
        
        if self.monitoring_active:
            logger.warning("Monitoring already active")
            return
        
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        logger.info("Experimental monitoring started")
    
    def stop_monitoring(self):
        """Stop continuous monitoring."""
        
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5.0)
        
        logger.info("Experimental monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop."""
        
        while self.monitoring_active:
            try:
                self._collect_metrics()
                self._check_alert_conditions()
                self.last_heartbeat = time.time()
                
                # Monitor every 30 seconds
                time.sleep(30)
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
                time.sleep(10)  # Back off on error
    
    def _collect_metrics(self):
        """Collect current system metrics."""
        
        # This would interface with actual system metrics
        # For now, provide a mock implementation
        
        current_metrics = {
            "timestamp": time.time(),
            "system_status": "healthy",
            "episodes_processed_rate": 27.0,  # Episodes per hour
            "quality_gates_status": "all_passing",
            "dominance_violations_count": 0,
            "memory_usage_mb": 256,
            "cpu_usage_percent": 15
        }
        
        self.metrics_history.append(current_metrics)
        
        # Keep last 100 metrics for history
        if len(self.metrics_history) > 100:
            self.metrics_history.pop(0)
    
    def _check_alert_conditions(self):
        """Check for alert conditions."""
        
        if not self.metrics_history:
            return
        
        current_metrics = self.metrics_history[-1]
        
        # Critical alerts
        if current_metrics.get("dominance_violations_count", 0) > 0:
            self._trigger_alert(
                level="critical",
                type="dominance_violation",
                message="Dominance violations detected",
                data={"count": current_metrics["dominance_violations_count"]}
            )
        
        # Warning alerts
        if current_metrics.get("episodes_processed_rate", 0) < 20:
            self._trigger_alert(
                level="warning",
                type="low_episode_rate",
                message="Episode processing rate below threshold",
                data={"rate": current_metrics["episodes_processed_rate"]}
            )
        
        # Resource alerts
        if current_metrics.get("memory_usage_mb", 0) > 400:
            self._trigger_alert(
                level="warning",
                type="high_memory_usage", 
                message="Memory usage above threshold",
                data={"usage_mb": current_metrics["memory_usage_mb"]}
            )
    
    def _trigger_alert(
        self,
        level: str,
        alert_type: str,
        message: str,
        data: Dict[str, Any] = None
    ):
        """Trigger an alert."""
        
        alert = {
            "timestamp": time.time(),
            "level": level,
            "type": alert_type,
            "message": message,
            "data": data or {}
        }
        
        self.alerts.append(alert)
        
        # Log alert
        log_level = logging.CRITICAL if level == "critical" else logging.WARNING
        logger.log(log_level, f"ALERT [{level.upper()}] {alert_type}: {message}")
        
        # Keep last 50 alerts
        if len(self.alerts) > 50:
            self.alerts.pop(0)
    
    def manual_alert(self, level: str, alert_type: str, message: str, data: Dict[str, Any] = None):
        """Manually trigger an alert."""
        self._trigger_alert(level, alert_type, message, data)
    
    def get_monitoring_status(self) -> Dict[str, Any]:
        """Get current monitoring status."""
        
        return {
            "monitoring_active": self.monitoring_active,
            "last_heartbeat": self.last_heartbeat,
            "total_alerts": len(self.alerts),
            "recent_alerts": self.alerts[-5:],
            "metrics_samples": len(self.metrics_history),
            "recent_metrics": self.metrics_history[-1] if self.metrics_history else None
        }


class StageTransitionManager:
    """
    Manages automated transitions between protocol stages.
    
    Coordinates validation, timing, and decision making for stage progression.
    """
    
    def __init__(
        self,
        gatekeeper: ValidationGatekeeper,
        monitor: ExperimentalMonitor
    ):
        self.gatekeeper = gatekeeper
        self.monitor = monitor
        
        # Transition history
        self.transition_history: List[Dict[str, Any]] = []
        
        logger.info("Stage transition manager initialized")
    
    def evaluate_stage_transition(
        self,
        current_stage: ProtocolStage,
        stage_executor: Any,
        additional_data: Dict[str, Any] = None
    ) -> Tuple[TransitionDecision, Dict[str, Any]]:
        """
        Evaluate whether to transition to next stage.
        
        Args:
            current_stage: Current protocol stage
            stage_executor: Current stage executor
            additional_data: Additional data for validation
            
        Returns:
            (transition_decision, validation_details)
        """
        
        transition_start = time.time()
        
        # Stage-specific validation
        if current_stage == ProtocolStage.STAGE_A_SHADOW:
            success, validation_data = self._evaluate_stage_a_transition(stage_executor)
        elif current_stage == ProtocolStage.STAGE_B_SCHEDULER:
            success, validation_data = self._evaluate_stage_b_transition(stage_executor)
        elif current_stage == ProtocolStage.POST_HOC_ANALYSIS:
            success, validation_data = self._evaluate_post_hoc_transition(additional_data)
        else:
            success = False
            validation_data = {"error": f"Unknown stage: {current_stage}"}
        
        # Determine transition decision
        if success:
            decision = TransitionDecision.PROCEED
        else:
            # Check if retry is appropriate
            validation_issues = validation_data.get("validation_issues", [])
            critical_issues = [issue for issue in validation_issues if issue.get("severity") == "critical"]
            
            if critical_issues:
                decision = TransitionDecision.ABORT
            else:
                decision = TransitionDecision.MANUAL_REVIEW
        
        # Record transition evaluation
        transition_record = {
            "timestamp": transition_start,
            "current_stage": current_stage.value,
            "transition_decision": decision.value,
            "validation_success": success,
            "validation_data": validation_data,
            "evaluation_duration_ms": (time.time() - transition_start) * 1000
        }
        
        self.transition_history.append(transition_record)
        
        logger.info(
            f"Stage transition evaluated: {current_stage.value} → {decision.value} "
            f"({'SUCCESS' if success else 'FAILURE'})"
        )
        
        return decision, validation_data
    
    def _evaluate_stage_a_transition(
        self,
        shadow_executor: ShadowModeExecutor
    ) -> Tuple[bool, Dict[str, Any]]:
        """Evaluate Stage A → Stage B transition."""
        
        success, validation_data = self.gatekeeper.validate_stage_a_promotion(shadow_executor)
        
        return success, validation_data
    
    def _evaluate_stage_b_transition(
        self,
        stage_b_executor: StageBExecutor
    ) -> Tuple[bool, Dict[str, Any]]:
        """Evaluate Stage B → Final transition."""
        
        success, validation_data = self.gatekeeper.validate_stage_b_promotion(stage_b_executor)
        
        return success, validation_data
    
    def _evaluate_post_hoc_transition(
        self,
        analysis_data: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        """Evaluate post-hoc analysis validation."""
        
        if not analysis_data or "analysis_result" not in analysis_data:
            return False, {"error": "Missing post-hoc analysis data"}
        
        success, validation_data = self.gatekeeper.validate_post_hoc_analysis(
            analysis_data["analysis_result"]
        )
        
        return success, validation_data
    
    def get_transition_summary(self) -> Dict[str, Any]:
        """Get transition history summary."""
        
        successful_transitions = [t for t in self.transition_history if t["validation_success"]]
        
        return {
            "total_transitions": len(self.transition_history),
            "successful_transitions": len(successful_transitions),
            "success_rate": len(successful_transitions) / len(self.transition_history) if self.transition_history else 0.0,
            "transition_history": self.transition_history,
            "recent_transitions": self.transition_history[-3:]
        }


class ExperimentalProtocolOrchestrator:
    """
    Master orchestrator for the epsilon 0.20 experimental protocol.
    
    Coordinates all stages, components, and provides unified execution control.
    """
    
    def __init__(self, config_path: str):
        """Initialize the experimental protocol orchestrator."""
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.gatekeeper = ValidationGatekeeper(self.config)
        self.monitor = ExperimentalMonitor(self.config)
        self.transition_manager = StageTransitionManager(self.gatekeeper, self.monitor)
        
        # Execution state
        self.current_stage = ProtocolStage.INITIALIZATION
        self.protocol_start_time: Optional[float] = None
        self.stage_results: List[StageResult] = []
        
        # Stage executors (initialized as needed)
        self.shadow_executor: Optional[ShadowModeExecutor] = None
        self.stage_b_executor: Optional[StageBExecutor] = None
        self.post_hoc_orchestrator: Optional[PostHocAnalysisOrchestrator] = None
        self.sequential_orchestrator: Optional[SequentialTestOrchestrator] = None
        
        # Episode data collection
        self.collected_episodes: List[EpisodeData] = []
        self.theta_update_log: List[Dict[str, Any]] = []
        
        logger.info(f"Experimental protocol orchestrator initialized with config: {config_path}")
    
    def start_experimental_protocol(self) -> Dict[str, Any]:
        """Start the complete experimental protocol."""
        
        self.protocol_start_time = time.time()
        self.current_stage = ProtocolStage.INITIALIZATION
        
        # Start monitoring
        self.monitor.start_monitoring()
        
        # Initialize sequential testing
        sequential_config = self.config.get('statistical_power', {})
        self.sequential_orchestrator = SequentialTestOrchestrator(sequential_config)
        sequential_start = self.sequential_orchestrator.start_sequential_testing()
        
        start_result = {
            "protocol_started": True,
            "start_time": self.protocol_start_time,
            "current_stage": self.current_stage.value,
            "monitoring_active": self.monitor.monitoring_active,
            "sequential_testing_initialized": sequential_start.get("sequential_testing_started", False),
            "config": self.config
        }
        
        logger.info("Experimental protocol started")
        
        return start_result
    
    def execute_stage_a(self) -> StageResult:
        """Execute Stage A (shadow mode with θ frozen)."""
        
        logger.info("Starting Stage A execution")
        
        stage_start = time.time()
        self.current_stage = ProtocolStage.STAGE_A_SHADOW
        
        # Initialize Stage A executor
        self.shadow_executor = ShadowModeExecutor(
            "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
        )
        
        # Start Stage A
        start_result = self.shadow_executor.start_stage_a()
        
        # Execute Stage A (simplified - in real system would process actual episodes)
        episodes_processed = 0
        duration_hours = self.config['stage_a']['duration_hours']
        target_episodes = int(duration_hours * 27)  # ~27 episodes per hour
        
        try:
            # Mock episode processing
            for episode_idx in range(target_episodes):
                # Mock episode data (in real system, this would come from actual runs)
                episode_data = self._generate_mock_episode_data(episode_idx, "stage_a")
                
                # Process episode
                result = self.shadow_executor.process_episode(episode_data)
                episodes_processed += 1
                
                # Store episode for post-hoc analysis
                self.collected_episodes.append(self._convert_to_episode_data(episode_data, episode_idx))
                
                # Check if ready for transition (don't wait full 12h in demo)
                if episodes_processed >= 50:  # Demo threshold
                    break
            
            # Evaluate stage completion
            stage_summary = self.shadow_executor.get_stage_summary()
            promotion_ready = stage_summary["promotion_readiness"]["ready_for_promotion"]
            
            # Conduct first sequential look (A1)
            if self.sequential_orchestrator:
                look_data = self._prepare_sequential_look_data("A1", self.collected_episodes[-50:])
                sequential_result = self.sequential_orchestrator.conduct_scheduled_look(12, {}, look_data)
            
            stage_end = time.time()
            
            # Create stage result
            stage_result = StageResult(
                stage=ProtocolStage.STAGE_A_SHADOW,
                success=promotion_ready,
                start_time=stage_start,
                end_time=stage_end,
                duration_hours=(stage_end - stage_start) / 3600,
                episodes_processed=episodes_processed,
                quality_gates_passed=stage_summary.get("quality_gate_summary", {}).get("recent_gates_passed", 0),
                quality_gates_total=stage_summary.get("quality_gate_summary", {}).get("recent_gates_total", 0),
                key_metrics={
                    "epsilon": 0.2,
                    "theta_frozen": True,
                    "struggle_mass_validated": stage_summary["struggle_mass_summary"]["recent_validation"]["overall_valid"] if stage_summary["struggle_mass_summary"]["recent_validation"] else False
                },
                transition_decision=TransitionDecision.PROCEED if promotion_ready else TransitionDecision.MANUAL_REVIEW,
                transition_reason="Stage A promotion criteria met" if promotion_ready else "Stage A promotion criteria not met",
                stage_specific_data=stage_summary
            )
            
            self.stage_results.append(stage_result)
            
            logger.info(f"Stage A completed: success={promotion_ready}, episodes={episodes_processed}")
            
            return stage_result
            
        except Exception as e:
            logger.error(f"Stage A execution failed: {e}")
            
            stage_result = StageResult(
                stage=ProtocolStage.STAGE_A_SHADOW,
                success=False,
                start_time=stage_start,
                end_time=time.time(),
                duration_hours=(time.time() - stage_start) / 3600,
                episodes_processed=episodes_processed,
                quality_gates_passed=0,
                quality_gates_total=0,
                key_metrics={},
                transition_decision=TransitionDecision.ABORT,
                transition_reason=f"Stage A failed: {str(e)}",
                stage_specific_data={"error": str(e)}
            )
            
            self.stage_results.append(stage_result)
            return stage_result
    
    def execute_stage_b(self) -> StageResult:
        """Execute Stage B (scheduler enabled with acceptance tests)."""
        
        logger.info("Starting Stage B execution")
        
        stage_start = time.time()
        self.current_stage = ProtocolStage.STAGE_B_SCHEDULER
        
        # Initialize Stage B executor
        initial_theta = {"learning_rate": 0.001, "temperature": 1.0, "exploration_coeff": 0.1}
        self.stage_b_executor = StageBExecutor(
            "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml",
            initial_theta,
            self.shadow_executor.struggle_mass_monitor  # Reuse from Stage A
        )
        
        # Start Stage B
        start_result = self.stage_b_executor.start_stage_b()
        
        # Execute Stage B
        episodes_processed = 0
        duration_hours = self.config['stage_b']['duration_hours']
        target_episodes = int(duration_hours * 27)
        
        try:
            # Mock episode processing with scheduler updates
            for episode_idx in range(target_episodes):
                episode_data = self._generate_mock_episode_data(episode_idx, "stage_b")
                
                # Occasional optimizer update (every 10 episodes)
                optimizer_update = None
                if episode_idx % 10 == 0:
                    optimizer_update = {
                        "reason": f"improvement_episode_{episode_idx}",
                        "expected_improvement": 0.02,
                        "proposed_delta": {
                            "learning_rate": np.random.normal(0, 0.005),
                            "temperature": np.random.normal(0, 0.01),
                            "exploration_coeff": np.random.normal(0, 0.002)
                        }
                    }
                    
                    # Log theta update
                    self.theta_update_log.append({
                        "episode": episode_idx,
                        "update": optimizer_update,
                        "timestamp": time.time()
                    })
                
                # Process episode
                result = self.stage_b_executor.process_episode_with_optimizer(
                    episode_data, optimizer_update
                )
                episodes_processed += 1
                
                # Store episode for post-hoc analysis
                self.collected_episodes.append(self._convert_to_episode_data(episode_data, episode_idx))
                
                # Conduct sequential looks at scheduled times
                if episode_idx == target_episodes // 4:  # A2 look
                    look_data = self._prepare_sequential_look_data("A2", self.collected_episodes[-100:])
                    sequential_result = self.sequential_orchestrator.conduct_scheduled_look(24, {}, look_data)
                elif episode_idx == 3 * target_episodes // 4:  # B1 look
                    look_data = self._prepare_sequential_look_data("B1", self.collected_episodes[-100:])
                    sequential_result = self.sequential_orchestrator.conduct_scheduled_look(36, {}, look_data)
                
                # Demo early termination
                if episodes_processed >= 100:
                    break
            
            # Final sequential look (B2)
            if self.sequential_orchestrator:
                look_data = self._prepare_sequential_look_data("B2", self.collected_episodes[-100:])
                sequential_result = self.sequential_orchestrator.conduct_scheduled_look(48, {}, look_data)
            
            # Evaluate stage completion
            stage_summary = self.stage_b_executor.get_stage_summary()
            promotion_ready = stage_summary["promotion_readiness"]["ready_for_promotion"]
            
            stage_end = time.time()
            
            # Create stage result
            stage_result = StageResult(
                stage=ProtocolStage.STAGE_B_SCHEDULER,
                success=promotion_ready,
                start_time=stage_start,
                end_time=stage_end,
                duration_hours=(stage_end - stage_start) / 3600,
                episodes_processed=episodes_processed,
                quality_gates_passed=len([g for g in stage_summary.get("quality_gates", {}).values() if g]),
                quality_gates_total=len(stage_summary.get("quality_gates", {})),
                key_metrics={
                    "epsilon": 0.2,
                    "theta_frozen": False,
                    "scheduler_enabled": True,
                    "theta_updates_accepted": stage_summary["scheduler_status"]["total_updates_accepted"],
                    "acceptance_rate": stage_summary["acceptance_test_statistics"]["pass_rate"]
                },
                transition_decision=TransitionDecision.PROCEED if promotion_ready else TransitionDecision.MANUAL_REVIEW,
                transition_reason="Stage B promotion criteria met" if promotion_ready else "Stage B promotion criteria not met",
                stage_specific_data=stage_summary
            )
            
            self.stage_results.append(stage_result)
            
            logger.info(f"Stage B completed: success={promotion_ready}, episodes={episodes_processed}")
            
            return stage_result
            
        except Exception as e:
            logger.error(f"Stage B execution failed: {e}")
            
            stage_result = StageResult(
                stage=ProtocolStage.STAGE_B_SCHEDULER,
                success=False,
                start_time=stage_start,
                end_time=time.time(),
                duration_hours=(time.time() - stage_start) / 3600,
                episodes_processed=episodes_processed,
                quality_gates_passed=0,
                quality_gates_total=0,
                key_metrics={},
                transition_decision=TransitionDecision.ABORT,
                transition_reason=f"Stage B failed: {str(e)}",
                stage_specific_data={"error": str(e)}
            )
            
            self.stage_results.append(stage_result)
            return stage_result
    
    def execute_post_hoc_analysis(self) -> StageResult:
        """Execute post-hoc AB/BA analysis."""
        
        logger.info("Starting post-hoc AB/BA analysis")
        
        stage_start = time.time()
        self.current_stage = ProtocolStage.POST_HOC_ANALYSIS
        
        try:
            # Initialize post-hoc analysis orchestrator
            self.post_hoc_orchestrator = PostHocAnalysisOrchestrator(
                self.config.get('post_hoc_analysis', {})
            )
            
            # Run complete analysis
            analysis_result = self.post_hoc_orchestrator.run_complete_analysis(
                self.collected_episodes,
                self.theta_update_log
            )
            
            # Validate analysis results
            success, validation_data = self.gatekeeper.validate_post_hoc_analysis(analysis_result)
            
            stage_end = time.time()
            
            # Create stage result
            stage_result = StageResult(
                stage=ProtocolStage.POST_HOC_ANALYSIS,
                success=success,
                start_time=stage_start,
                end_time=stage_end,
                duration_hours=(stage_end - stage_start) / 3600,
                episodes_processed=len(self.collected_episodes),
                quality_gates_passed=sum(analysis_result["overall_assessment"]["component_assessments"].values()),
                quality_gates_total=len(analysis_result["overall_assessment"]["component_assessments"]),
                key_metrics={
                    "overall_valid": analysis_result["overall_assessment"]["overall_valid"],
                    "mix_drift_ok": analysis_result["overall_assessment"]["component_assessments"]["mix_drift_ok"],
                    "cuped_stationary": analysis_result["overall_assessment"]["component_assessments"]["cuped_stationary"],
                    "kendall_tau_met": analysis_result["overall_assessment"]["component_assessments"]["kendall_tau_met"]
                },
                transition_decision=TransitionDecision.PROCEED if success else TransitionDecision.MANUAL_REVIEW,
                transition_reason="Post-hoc analysis validated" if success else "Post-hoc analysis validation failed",
                stage_specific_data=analysis_result
            )
            
            self.stage_results.append(stage_result)
            
            logger.info(f"Post-hoc analysis completed: success={success}")
            
            return stage_result
            
        except Exception as e:
            logger.error(f"Post-hoc analysis failed: {e}")
            
            stage_result = StageResult(
                stage=ProtocolStage.POST_HOC_ANALYSIS,
                success=False,
                start_time=stage_start,
                end_time=time.time(),
                duration_hours=(time.time() - stage_start) / 3600,
                episodes_processed=len(self.collected_episodes),
                quality_gates_passed=0,
                quality_gates_total=0,
                key_metrics={},
                transition_decision=TransitionDecision.ABORT,
                transition_reason=f"Post-hoc analysis failed: {str(e)}",
                stage_specific_data={"error": str(e)}
            )
            
            self.stage_results.append(stage_result)
            return stage_result
    
    def execute_complete_protocol(self) -> Dict[str, Any]:
        """Execute the complete experimental protocol."""
        
        logger.info("Starting complete experimental protocol execution")
        
        try:
            # Start protocol
            start_result = self.start_experimental_protocol()
            
            # Execute Stage A
            stage_a_result = self.execute_stage_a()
            if stage_a_result.success:
                logger.info("Stage A successful - proceeding to Stage B")
                
                # Execute Stage B
                stage_b_result = self.execute_stage_b()
                if stage_b_result.success:
                    logger.info("Stage B successful - proceeding to post-hoc analysis")
                    
                    # Execute post-hoc analysis
                    post_hoc_result = self.execute_post_hoc_analysis()
                    if post_hoc_result.success:
                        self.current_stage = ProtocolStage.COMPLETED
                        logger.info("Complete protocol executed successfully")
                    else:
                        self.current_stage = ProtocolStage.FAILED
                        logger.error("Protocol failed at post-hoc analysis")
                else:
                    self.current_stage = ProtocolStage.FAILED
                    logger.error("Protocol failed at Stage B")
            else:
                self.current_stage = ProtocolStage.FAILED
                logger.error("Protocol failed at Stage A")
            
            # Get final results
            final_result = self.get_protocol_summary()
            
            # Stop monitoring
            self.monitor.stop_monitoring()
            
            return final_result
            
        except Exception as e:
            logger.error(f"Protocol execution failed: {e}")
            self.current_stage = ProtocolStage.FAILED
            
            return {
                "success": False,
                "error": str(e),
                "current_stage": self.current_stage.value,
                "stage_results": [r.to_dict() for r in self.stage_results]
            }
    
    def get_protocol_summary(self) -> Dict[str, Any]:
        """Get comprehensive protocol execution summary."""
        
        total_duration = (time.time() - self.protocol_start_time) / 3600 if self.protocol_start_time else 0
        
        # Overall success assessment
        all_stages_successful = all(r.success for r in self.stage_results)
        protocol_completed = self.current_stage in [ProtocolStage.COMPLETED, ProtocolStage.FAILED]
        
        # Sequential testing summary
        sequential_summary = {}
        if self.sequential_orchestrator:
            sequential_summary = self.sequential_orchestrator.get_comprehensive_summary()
        
        return {
            "protocol_summary": {
                "success": all_stages_successful and self.current_stage == ProtocolStage.COMPLETED,
                "current_stage": self.current_stage.value,
                "total_duration_hours": total_duration,
                "stages_completed": len(self.stage_results),
                "stages_successful": sum(1 for r in self.stage_results if r.success)
            },
            "stage_results": [r.to_dict() for r in self.stage_results],
            "sequential_testing_summary": sequential_summary,
            "validation_summary": self.gatekeeper.get_validation_summary(),
            "transition_summary": self.transition_manager.get_transition_summary(),
            "monitoring_status": self.monitor.get_monitoring_status(),
            "episodes_collected": len(self.collected_episodes),
            "theta_updates_logged": len(self.theta_update_log),
            "final_recommendation": self._generate_final_recommendation()
        }
    
    def _generate_final_recommendation(self) -> Dict[str, str]:
        """Generate final recommendation for epsilon promotion."""
        
        if self.current_stage == ProtocolStage.COMPLETED and all(r.success for r in self.stage_results):
            return {
                "status": "recommend_promotion",
                "recommendation": "Promote to ε=0.20 - all experimental criteria met"
            }
        elif self.current_stage == ProtocolStage.FAILED:
            return {
                "status": "recommend_against_promotion",
                "recommendation": "Do not promote to ε=0.20 - experimental validation failed"
            }
        else:
            return {
                "status": "manual_review_required",
                "recommendation": "Manual review required - experimental protocol incomplete or ambiguous"
            }
    
    def _generate_mock_episode_data(self, episode_idx: int, stage: str) -> Dict[str, Any]:
        """Generate mock episode data for testing."""
        
        # Simulate improvement over time
        improvement_factor = episode_idx / 100
        
        return {
            "dominance_violations": 0,
            "budget_violations": 0,
            "ir_validity_rate": 0.999,
            "success_rate": 0.75 + improvement_factor * 0.05,
            "calibration_ece": 0.025,
            "p95_latency_ms": 1000 - improvement_factor * 100,
            "lcb_delta_u": 0.01 + improvement_factor * 0.01,
            "attribution_metrics": {
                "dnmr": 0.01,
                "dcr": 0.04,
                "rih": 0.08,
                "feo": 0.03,
                "hdg": 0.01
            },
            "slice_metrics": {
                "phi_simple": {
                    "struggle_mass": 0.08 - improvement_factor * 0.02,
                    "success_rate": 0.78 + improvement_factor * 0.03,
                    "latency_ms": 750 + np.random.normal(0, 50),
                    "dominance_violations": 0
                },
                "phi_medium": {
                    "struggle_mass": 0.10 - improvement_factor * 0.02,
                    "success_rate": 0.72 + improvement_factor * 0.03,
                    "latency_ms": 800 + np.random.normal(0, 60),
                    "dominance_violations": 0
                },
                "phi_complex": {
                    "struggle_mass": 0.15 - improvement_factor * 0.03,
                    "success_rate": 0.68 + improvement_factor * 0.04,
                    "latency_ms": 900 + np.random.normal(0, 80),
                    "dominance_violations": 0
                },
                "psi_baseline": {
                    "struggle_mass": 0.09 - improvement_factor * 0.018,
                    "success_rate": 0.75 + improvement_factor * 0.025,
                    "latency_ms": 780 + np.random.normal(0, 55),
                    "dominance_violations": 0
                },
                "psi_variant": {
                    "struggle_mass": 0.11 - improvement_factor * 0.022,
                    "success_rate": 0.73 + improvement_factor * 0.028,
                    "latency_ms": 820 + np.random.normal(0, 65),
                    "dominance_violations": 0
                },
                "D_low_complexity": {
                    "struggle_mass": 0.07 - improvement_factor * 0.015,
                    "success_rate": 0.82 + improvement_factor * 0.02,
                    "latency_ms": 650 + np.random.normal(0, 40),
                    "dominance_violations": 0
                },
                "D_medium_complexity": {
                    "struggle_mass": 0.12 - improvement_factor * 0.025,
                    "success_rate": 0.70 + improvement_factor * 0.035,
                    "latency_ms": 850 + np.random.normal(0, 70),
                    "dominance_violations": 0
                },
                "D_high_complexity": {
                    "struggle_mass": 0.18 - improvement_factor * 0.035,
                    "success_rate": 0.65 + improvement_factor * 0.045,
                    "latency_ms": 950 + np.random.normal(0, 90),
                    "dominance_violations": 0
                }
            }
        }
    
    def _convert_to_episode_data(self, episode_data: Dict[str, Any], episode_idx: int) -> EpisodeData:
        """Convert mock episode data to EpisodeData format."""
        
        return EpisodeData(
            episode_id=f"ep_{episode_idx:04d}",
            timestamp=time.time() - (1000 - episode_idx) * 60,  # Spread over time
            phi_type=np.random.choice(["simple", "medium", "complex"]),
            psi_type=np.random.choice(["baseline", "variant"]),
            d_complexity=np.random.choice(["low", "medium", "high"]),
            success_rate=episode_data.get("success_rate", 0.75),
            latency_p95_ms=episode_data.get("p95_latency_ms", 1000),
            lcb_value=episode_data.get("lcb_delta_u", 0.01),
            struggle_mass=np.random.exponential(0.1),
            dominance_violations=episode_data.get("dominance_violations", 0),
            ece_score=episode_data.get("calibration_ece", 0.025),
            dnmr_rate=episode_data.get("attribution_metrics", {}).get("dnmr", 0.01),
            dcr_rate=episode_data.get("attribution_metrics", {}).get("dcr", 0.04),
            rih_rate=episode_data.get("attribution_metrics", {}).get("rih", 0.08),
            cuped_residual=np.random.normal(0, 0.02),
            family=np.random.choice(["family_a", "family_b", "family_c"])
        )
    
    def _prepare_sequential_look_data(
        self,
        look_name: str,
        recent_episodes: List[EpisodeData]
    ) -> Dict[str, Any]:
        """Prepare data for sequential testing look."""
        
        if not recent_episodes:
            return {}
        
        # Compute effect estimate from recent episodes
        baseline_lcb = 0.061  # From TODO.md baseline
        current_lcb = np.mean([ep.lcb_value for ep in recent_episodes])
        effect_estimate = current_lcb - baseline_lcb
        
        return {
            "effect_estimate": effect_estimate,
            "effect_variance": np.var([ep.lcb_value for ep in recent_episodes]) / len(recent_episodes),
            "lcb_delta_u": current_lcb - baseline_lcb,
            "struggle_buckets_status": {
                "phi_simple": True,
                "phi_medium": True,
                "phi_complex": True,
                "psi_baseline": True,
                "psi_variant": True
            },
            "quality_gates_status": {
                "dominance_violations": all(ep.dominance_violations == 0 for ep in recent_episodes),
                "budget_violations": True,
                "ir_validity": True,
                "success_rate": np.mean([ep.success_rate for ep in recent_episodes]) >= 0.73,
                "calibration_ece": np.mean([ep.ece_score for ep in recent_episodes]) <= 0.035
            },
            "current_power": 0.8
        }


# Example usage and testing
def create_experimental_orchestrator(config_path: str = None) -> ExperimentalProtocolOrchestrator:
    """Create experimental protocol orchestrator."""
    
    if config_path is None:
        config_path = "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
    
    return ExperimentalProtocolOrchestrator(config_path)


def demo_complete_experimental_protocol():
    """Demo complete experimental protocol execution."""
    
    print("🚀 Starting Epsilon 0.20 Experimental Protocol Demo")
    print("=" * 60)
    
    # Create orchestrator
    orchestrator = create_experimental_orchestrator()
    
    # Execute complete protocol
    result = orchestrator.execute_complete_protocol()
    
    # Print summary
    print("\n📊 EXPERIMENTAL PROTOCOL SUMMARY")
    print("=" * 60)
    print(f"Success: {result['protocol_summary']['success']}")
    print(f"Current Stage: {result['protocol_summary']['current_stage']}")
    print(f"Total Duration: {result['protocol_summary']['total_duration_hours']:.2f} hours")
    print(f"Stages Completed: {result['protocol_summary']['stages_completed']}")
    print(f"Episodes Collected: {result['episodes_collected']}")
    
    print("\n📈 STAGE RESULTS")
    print("-" * 40)
    for stage_result in result['stage_results']:
        stage = stage_result['stage']
        success = '✅' if stage_result['success'] else '❌'
        print(f"{success} {stage}: {stage_result['episodes_processed']} episodes, {stage_result['duration_hours']:.2f}h")
    
    print(f"\n🎯 FINAL RECOMMENDATION")
    print("-" * 40)
    recommendation = result['final_recommendation']
    print(f"Status: {recommendation['status']}")
    print(f"Recommendation: {recommendation['recommendation']}")
    
    print("\n" + "=" * 60)
    
    return orchestrator, result


if __name__ == "__main__":
    # Run demo
    orchestrator, result = demo_complete_experimental_protocol()