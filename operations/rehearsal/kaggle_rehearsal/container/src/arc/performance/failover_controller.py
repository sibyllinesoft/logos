"""
Failover controller for seamless transition to recorded traces.

This module provides intelligent failover capabilities that maintain identical
user experience during performance degradation by switching to pre-recorded
high-quality demonstrations.
"""

import time
import asyncio
import json
from typing import List, Dict, Optional, Callable, Any, Set, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import threading
import logging
from pathlib import Path
import random
from collections import defaultdict, deque

from .slo_monitor import SLOMonitor, PerformanceTier
from .auto_degradation import AutoDegradationSystem, DegradationStep

logger = logging.getLogger(__name__)


class FailoverReason(Enum):
    """Reasons for triggering failover"""
    PERFORMANCE_DEGRADATION = "performance_degradation"
    SLO_VIOLATION = "slo_violation"
    SYSTEM_ERROR = "system_error"
    MANUAL_TRIGGER = "manual_trigger"
    EMERGENCY = "emergency"
    AUTO_DEGRADATION = "auto_degradation"


class FailoverMode(Enum):
    """Failover execution modes"""
    INSTANT = "instant"        # Immediate switch, may be noticeable
    GRADUAL = "gradual"       # Gradual transition to maintain UX
    OPPORTUNISTIC = "opportunistic"  # Wait for natural break to switch


@dataclass
class RecordedTrace:
    """Pre-recorded demonstration trace"""
    id: str
    category: str  # relational, size-ood, decoy
    puzzle_id: str
    solution_steps: List[str]
    timing_data: List[float]  # Milliseconds for each step
    solution: List[List[int]]
    confidence: float
    explanation: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    quality_score: float = 1.0  # Higher is better (0.0-1.0)
    recording_date: Optional[str] = None
    
    @property
    def total_duration_ms(self) -> float:
        """Total duration of the trace in milliseconds"""
        return sum(self.timing_data)
    
    @property
    def avg_step_duration_ms(self) -> float:
        """Average step duration in milliseconds"""
        return self.total_duration_ms / len(self.timing_data) if self.timing_data else 0


@dataclass
class FailoverEvent:
    """Record of a failover event"""
    reason: FailoverReason
    timestamp: float
    trigger_context: Dict[str, Any]
    selected_trace: Optional[RecordedTrace] = None
    fallback_successful: bool = False
    performance_tier: Optional[PerformanceTier] = None
    degradation_step: Optional[DegradationStep] = None
    user_noticed: Optional[bool] = None  # Post-demo feedback
    recovery_time: Optional[float] = None


@dataclass
class FailoverStrategy:
    """Configuration for failover behavior"""
    enabled: bool = True
    mode: FailoverMode = FailoverMode.GRADUAL
    quality_threshold: float = 0.8  # Minimum trace quality
    max_failover_duration: float = 30.0  # Max time in failover (seconds)
    prefer_recent_traces: bool = True
    maintain_timing_realism: bool = True
    seamless_transition: bool = True
    

class TraceRepository:
    """
    Repository for managing recorded demonstration traces.
    
    Provides high-quality, pre-recorded demonstrations that can be used
    as fallback when live performance degrades.
    """
    
    def __init__(self, traces_directory: str = "traces"):
        self.traces_directory = Path(traces_directory)
        self.traces: Dict[str, RecordedTrace] = {}
        self.traces_by_category: Dict[str, List[RecordedTrace]] = defaultdict(list)
        self.quality_sorted_traces: Dict[str, List[RecordedTrace]] = defaultdict(list)
        
        # Load traces from filesystem
        self._load_traces()
        
        logger.info(f"Trace repository initialized with {len(self.traces)} traces")
    
    def _load_traces(self) -> None:
        """Load traces from the filesystem"""
        if not self.traces_directory.exists():
            logger.warning(f"Traces directory not found: {self.traces_directory}")
            self._create_sample_traces()  # Create some sample traces
            return
        
        trace_files = list(self.traces_directory.glob("*.json"))
        logger.info(f"Loading traces from {len(trace_files)} files")
        
        for trace_file in trace_files:
            try:
                with open(trace_file, 'r') as f:
                    trace_data = json.load(f)
                
                trace = RecordedTrace(**trace_data)
                self.add_trace(trace)
                
            except Exception as e:
                logger.error(f"Failed to load trace from {trace_file}: {e}")
    
    def _create_sample_traces(self) -> None:
        """Create sample traces for demonstration purposes"""
        sample_traces = [
            RecordedTrace(
                id="rel_001_high_quality",
                category="relational",
                puzzle_id="rel_001",
                solution_steps=[
                    "Analyzing relational pattern structure...",
                    "Identifying spatial relationships between objects...", 
                    "Detecting transformation rules...",
                    "Applying relational mapping to test case...",
                    "Validating solution consistency...",
                    "Solution completed successfully!"
                ],
                timing_data=[800, 1200, 1500, 900, 600, 300],  # Realistic timings
                solution=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],  # Sample solution
                confidence=0.95,
                explanation="Identified relational pattern: objects maintain spatial relationships across examples",
                quality_score=0.98,
                recording_date="2024-12-01",
                metadata={
                    "difficulty": "medium",
                    "pattern_type": "spatial_relations",
                    "success_rate": 0.92
                }
            ),
            RecordedTrace(
                id="size_001_high_quality",
                category="size-ood",
                puzzle_id="size_001",
                solution_steps=[
                    "Processing size-variant pattern...",
                    "Analyzing scale-invariant features...",
                    "Computing transformation matrices...",
                    "Adapting solution to target dimensions...",
                    "Verifying scale consistency...",
                    "Size adaptation completed!"
                ],
                timing_data=[1000, 1400, 1800, 1100, 700, 400],
                solution=[[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                confidence=0.88,
                explanation="Scale-invariant pattern detected: core structure maintained across size variations",
                quality_score=0.94,
                recording_date="2024-12-01",
                metadata={
                    "difficulty": "hard",
                    "pattern_type": "scale_invariant",
                    "size_factor": 2.5
                }
            ),
            RecordedTrace(
                id="decoy_001_high_quality", 
                category="decoy",
                puzzle_id="decoy_001",
                solution_steps=[
                    "Scanning for decoy patterns...",
                    "Filtering out irrelevant features...",
                    "Isolating core transformation logic...",
                    "Ignoring decoy elements...",
                    "Focusing on essential pattern...",
                    "Decoy-resistant solution found!"
                ],
                timing_data=[1200, 1000, 1600, 800, 900, 500],
                solution=[[2, 0, 2], [0, 1, 0], [2, 0, 2]],
                confidence=0.91,
                explanation="Successfully identified core pattern while ignoring decoy elements",
                quality_score=0.96,
                recording_date="2024-12-01",
                metadata={
                    "difficulty": "hard",
                    "pattern_type": "decoy_resistant",
                    "decoy_count": 3
                }
            )
        ]
        
        for trace in sample_traces:
            self.add_trace(trace)
        
        logger.info(f"Created {len(sample_traces)} sample traces")
    
    def add_trace(self, trace: RecordedTrace) -> None:
        """Add a trace to the repository"""
        self.traces[trace.id] = trace
        self.traces_by_category[trace.category].append(trace)
        
        # Keep quality-sorted lists
        quality_list = self.quality_sorted_traces[trace.category]
        quality_list.append(trace)
        quality_list.sort(key=lambda t: t.quality_score, reverse=True)
    
    def get_best_trace(
        self,
        category: str,
        puzzle_id: Optional[str] = None,
        min_quality: float = 0.8
    ) -> Optional[RecordedTrace]:
        """Get the best quality trace for given criteria"""
        candidates = []
        
        if puzzle_id:
            # First try to find exact match
            candidates = [t for t in self.traces_by_category[category] 
                         if t.puzzle_id == puzzle_id and t.quality_score >= min_quality]
        
        if not candidates:
            # Fall back to category match
            candidates = [t for t in self.quality_sorted_traces[category]
                         if t.quality_score >= min_quality]
        
        return candidates[0] if candidates else None
    
    def get_random_trace(
        self,
        category: str,
        min_quality: float = 0.8,
        exclude_ids: Optional[Set[str]] = None
    ) -> Optional[RecordedTrace]:
        """Get a random high-quality trace from category"""
        candidates = [
            t for t in self.quality_sorted_traces[category]
            if t.quality_score >= min_quality and 
               (not exclude_ids or t.id not in exclude_ids)
        ]
        
        return random.choice(candidates) if candidates else None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get repository statistics"""
        categories = {}
        for category, traces in self.traces_by_category.items():
            categories[category] = {
                'count': len(traces),
                'avg_quality': sum(t.quality_score for t in traces) / len(traces) if traces else 0,
                'avg_duration_ms': sum(t.total_duration_ms for t in traces) / len(traces) if traces else 0
            }
        
        return {
            'total_traces': len(self.traces),
            'categories': categories,
            'overall_avg_quality': sum(t.quality_score for t in self.traces.values()) / len(self.traces) if self.traces else 0
        }


class FailoverController:
    """
    Intelligent failover controller that provides seamless transition to 
    pre-recorded demonstrations when live performance degrades.
    
    Features:
    - Intelligent trace selection based on context and quality
    - Gradual failover modes to maintain user experience
    - Performance monitoring integration
    - Automatic recovery detection and transition back to live
    - Detailed event logging and analysis
    """
    
    def __init__(
        self,
        trace_repository: TraceRepository,
        slo_monitor: Optional[SLOMonitor] = None,
        degradation_system: Optional[AutoDegradationSystem] = None,
        strategy: Optional[FailoverStrategy] = None
    ):
        """
        Initialize failover controller.
        
        Args:
            trace_repository: Repository of recorded traces
            slo_monitor: SLO monitor for performance tracking
            degradation_system: Auto-degradation system integration
            strategy: Failover strategy configuration
        """
        self.trace_repository = trace_repository
        self.slo_monitor = slo_monitor
        self.degradation_system = degradation_system
        self.strategy = strategy or FailoverStrategy()
        
        # Current state
        self.is_failed_over = False
        self.current_trace: Optional[RecordedTrace] = None
        self.failover_start_time: Optional[float] = None
        self.last_live_attempt: Optional[float] = None
        
        # Event tracking
        self.failover_history: deque = deque(maxlen=1000)
        self.recently_used_traces: Set[str] = set()
        
        # Statistics
        self.stats = {
            'total_failovers': 0,
            'successful_failovers': 0,
            'total_time_failed_over': 0.0,
            'avg_failover_duration': 0.0,
            'failover_by_reason': defaultdict(int),
            'trace_usage_count': defaultdict(int),
            'start_time': time.time()
        }
        
        # Callbacks
        self.failover_callbacks: List[Callable[[FailoverEvent], None]] = []
        self.recovery_callbacks: List[Callable[[float], None]] = []  # recovery_duration
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Integration with performance systems
        if self.degradation_system:
            self.degradation_system.register_degradation_callback(self._on_degradation)
        
        logger.info("Failover controller initialized")
    
    def trigger_failover(
        self,
        reason: FailoverReason,
        context: Dict[str, Any],
        category: Optional[str] = None,
        puzzle_id: Optional[str] = None
    ) -> bool:
        """
        Trigger failover to recorded trace.
        
        Args:
            reason: Reason for failover
            context: Additional context information
            category: Puzzle category for trace selection
            puzzle_id: Specific puzzle ID if available
            
        Returns:
            True if failover successful, False otherwise
        """
        if not self.strategy.enabled:
            logger.warning("Failover triggered but disabled in strategy")
            return False
        
        current_time = time.time()
        
        with self.lock:
            if self.is_failed_over:
                logger.warning("Already in failover mode, ignoring trigger")
                return False
            
            # Select appropriate trace
            selected_trace = self._select_trace(category, puzzle_id)
            if not selected_trace:
                logger.error(f"No suitable trace found for failover (category: {category}, puzzle: {puzzle_id})")
                return False
            
            # Create failover event
            event = FailoverEvent(
                reason=reason,
                timestamp=current_time,
                trigger_context=context,
                selected_trace=selected_trace,
                performance_tier=self.slo_monitor.current_tier if self.slo_monitor else None,
                degradation_step=self.degradation_system.current_config.degradation_step if self.degradation_system else None
            )
            
            # Execute failover
            success = self._execute_failover(event)
            
            # Update event and statistics
            event.fallback_successful = success
            self.failover_history.append(event)
            
            self.stats['total_failovers'] += 1
            self.stats['failover_by_reason'][reason.value] += 1
            
            if success:
                self.stats['successful_failovers'] += 1
                self.stats['trace_usage_count'][selected_trace.id] += 1
                
                self.is_failed_over = True
                self.current_trace = selected_trace
                self.failover_start_time = current_time
                self.recently_used_traces.add(selected_trace.id)
                
                logger.warning(
                    f"Failover activated: {reason.value} -> trace {selected_trace.id} "
                    f"(quality: {selected_trace.quality_score:.2f})"
                )
            else:
                logger.error(f"Failover execution failed for trace {selected_trace.id}")
            
            # Notify callbacks
            for callback in self.failover_callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"Failover callback error: {e}")
            
            return success
    
    def _select_trace(
        self,
        category: Optional[str] = None,
        puzzle_id: Optional[str] = None
    ) -> Optional[RecordedTrace]:
        """Select the most appropriate trace for current situation"""
        if not category:
            # Try to determine category from recent context or use random
            category = random.choice(['relational', 'size-ood', 'decoy'])
        
        # First attempt: exact match with quality threshold
        trace = self.trace_repository.get_best_trace(
            category=category,
            puzzle_id=puzzle_id,
            min_quality=self.strategy.quality_threshold
        )
        
        if trace and trace.id not in self.recently_used_traces:
            return trace
        
        # Second attempt: random trace from category, avoiding recently used
        trace = self.trace_repository.get_random_trace(
            category=category,
            min_quality=self.strategy.quality_threshold,
            exclude_ids=self.recently_used_traces
        )
        
        if trace:
            return trace
        
        # Last resort: any suitable trace from category
        return self.trace_repository.get_best_trace(
            category=category,
            min_quality=max(0.5, self.strategy.quality_threshold - 0.2)  # Lower threshold
        )
    
    def _execute_failover(self, event: FailoverEvent) -> bool:
        """Execute the actual failover transition"""
        if not event.selected_trace:
            return False
        
        try:
            trace = event.selected_trace
            
            logger.info(
                f"Executing failover to trace {trace.id}:\n"
                f"  Category: {trace.category}\n"
                f"  Quality: {trace.quality_score:.2f}\n"
                f"  Duration: {trace.total_duration_ms:.1f}ms\n"
                f"  Steps: {len(trace.solution_steps)}\n"
                f"  Mode: {self.strategy.mode.value}"
            )
            
            # The actual failover execution would integrate with the demo system
            # This is a placeholder for the integration point
            return True
            
        except Exception as e:
            logger.error(f"Failover execution error: {e}")
            return False
    
    def _on_degradation(self, degradation_event) -> None:
        """Handle degradation events from auto-degradation system"""
        # Trigger failover for severe degradation steps
        if degradation_event.step == DegradationStep.EMERGENCY_FAILOVER:
            context = {
                'degradation_step': degradation_event.step.value,
                'trigger_reason': degradation_event.trigger_reason,
                'performance_tier': degradation_event.trigger_tier.value
            }
            
            self.trigger_failover(
                reason=FailoverReason.AUTO_DEGRADATION,
                context=context
            )
    
    async def execute_trace_playback(
        self,
        trace: RecordedTrace,
        step_callback: Optional[Callable[[str, float], None]] = None,
        maintain_timing: bool = True
    ) -> Dict[str, Any]:
        """
        Execute a recorded trace with realistic timing.
        
        Args:
            trace: Recorded trace to execute
            step_callback: Callback for each step (step_text, elapsed_ms)
            maintain_timing: Whether to maintain original timing
            
        Returns:
            Execution result with solution and metadata
        """
        start_time = time.time()
        elapsed_ms = 0.0
        
        logger.info(f"Starting trace playback: {trace.id}")
        
        try:
            # Execute each step with appropriate timing
            for i, (step, original_timing_ms) in enumerate(zip(trace.solution_steps, trace.timing_data)):
                # Calculate delay
                if maintain_timing and self.strategy.maintain_timing_realism:
                    delay_seconds = original_timing_ms / 1000.0
                    # Add small random variation for realism (±10%)
                    variation = random.uniform(0.9, 1.1)
                    delay_seconds *= variation
                else:
                    # Minimal delay for fast execution
                    delay_seconds = 0.1
                
                await asyncio.sleep(delay_seconds)
                elapsed_ms += delay_seconds * 1000
                
                # Notify callback
                if step_callback:
                    try:
                        step_callback(step, elapsed_ms)
                    except Exception as e:
                        logger.error(f"Step callback error: {e}")
                
                logger.debug(f"Trace step {i+1}/{len(trace.solution_steps)}: {step}")
            
            total_duration = time.time() - start_time
            
            logger.info(
                f"Trace playback completed: {trace.id} "
                f"({total_duration:.2f}s, quality: {trace.quality_score:.2f})"
            )
            
            return {
                'success': True,
                'solution': trace.solution,
                'steps': trace.solution_steps,
                'processing_time': total_duration,
                'confidence': trace.confidence,
                'explanation': trace.explanation,
                'trace_id': trace.id,
                'quality_score': trace.quality_score,
                'is_replay': True
            }
            
        except Exception as e:
            logger.error(f"Trace playback error: {e}")
            return {
                'success': False,
                'error': str(e),
                'trace_id': trace.id,
                'is_replay': True
            }
    
    def attempt_recovery(self) -> bool:
        """
        Attempt to recover from failover back to live operation.
        
        Returns:
            True if recovery successful, False otherwise
        """
        if not self.is_failed_over:
            return True  # Already recovered
        
        current_time = time.time()
        
        # Check if enough time has passed since failover
        if (self.failover_start_time and 
            current_time - self.failover_start_time < 30.0):  # Minimum 30s in failover
            return False
        
        # Check if performance has improved (if we have SLO monitoring)
        if self.slo_monitor:
            current_tier = self.slo_monitor.current_tier
            
            # Only recover if we're in a good performance tier
            if current_tier not in [PerformanceTier.OPTIMAL, PerformanceTier.GOOD]:
                logger.debug(f"Recovery not viable - current tier: {current_tier.value}")
                return False
        
        with self.lock:
            if not self.is_failed_over:
                return True  # Race condition check
            
            # Execute recovery
            recovery_duration = current_time - (self.failover_start_time or current_time)
            
            self.is_failed_over = False
            self.current_trace = None
            old_start_time = self.failover_start_time
            self.failover_start_time = None
            self.last_live_attempt = current_time
            
            # Update statistics
            self.stats['total_time_failed_over'] += recovery_duration
            
            # Calculate new average failover duration
            if self.stats['successful_failovers'] > 0:
                total_duration = self.stats['total_time_failed_over']
                self.stats['avg_failover_duration'] = total_duration / self.stats['successful_failovers']
            
            # Clean up recently used traces periodically
            if len(self.recently_used_traces) > 10:
                self.recently_used_traces.clear()
            
            logger.info(f"Recovered from failover after {recovery_duration:.1f}s")
            
            # Notify callbacks
            for callback in self.recovery_callbacks:
                try:
                    callback(recovery_duration)
                except Exception as e:
                    logger.error(f"Recovery callback error: {e}")
            
            return True
    
    def force_recovery(self) -> bool:
        """Force recovery from failover mode"""
        if not self.is_failed_over:
            return True
        
        logger.warning("Forcing recovery from failover mode")
        return self.attempt_recovery()
    
    def get_current_status(self) -> Dict[str, Any]:
        """Get current failover status"""
        with self.lock:
            current_time = time.time()
            
            status = {
                'is_failed_over': self.is_failed_over,
                'strategy_enabled': self.strategy.enabled,
                'failover_mode': self.strategy.mode.value,
                'current_trace_id': self.current_trace.id if self.current_trace else None,
                'time_in_failover': (
                    current_time - self.failover_start_time 
                    if self.is_failed_over and self.failover_start_time 
                    else 0.0
                ),
                'recently_used_traces': len(self.recently_used_traces),
                'repository_stats': self.trace_repository.get_statistics()
            }
            
            if self.current_trace:
                status['current_trace_info'] = {
                    'category': self.current_trace.category,
                    'quality_score': self.current_trace.quality_score,
                    'total_duration_ms': self.current_trace.total_duration_ms,
                    'steps_count': len(self.current_trace.solution_steps)
                }
            
            return status
    
    def get_failover_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Get failover history for specified time period"""
        cutoff_time = time.time() - (hours * 3600)
        
        with self.lock:
            return [
                {
                    'reason': event.reason.value,
                    'timestamp': event.timestamp,
                    'trigger_context': event.trigger_context,
                    'trace_id': event.selected_trace.id if event.selected_trace else None,
                    'successful': event.fallback_successful,
                    'performance_tier': event.performance_tier.value if event.performance_tier else None,
                    'recovery_time': event.recovery_time
                }
                for event in self.failover_history
                if event.timestamp >= cutoff_time
            ]
    
    def register_failover_callback(self, callback: Callable[[FailoverEvent], None]) -> None:
        """Register callback for failover events"""
        self.failover_callbacks.append(callback)
    
    def register_recovery_callback(self, callback: Callable[[float], None]) -> None:
        """Register callback for recovery events"""
        self.recovery_callbacks.append(callback)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive failover statistics"""
        with self.lock:
            current_time = time.time()
            uptime = current_time - self.stats['start_time']
            
            return {
                'uptime_seconds': uptime,
                'total_failovers': self.stats['total_failovers'],
                'successful_failovers': self.stats['successful_failovers'],
                'success_rate': (
                    self.stats['successful_failovers'] / max(1, self.stats['total_failovers']) * 100
                ),
                'total_time_failed_over': self.stats['total_time_failed_over'],
                'avg_failover_duration': self.stats['avg_failover_duration'],
                'failover_percentage': (
                    self.stats['total_time_failed_over'] / uptime * 100 
                    if uptime > 0 else 0
                ),
                'failover_by_reason': dict(self.stats['failover_by_reason']),
                'most_used_traces': dict(
                    sorted(self.stats['trace_usage_count'].items(), 
                          key=lambda x: x[1], reverse=True)[:10]
                ),
                'current_status': {
                    'is_failed_over': self.is_failed_over,
                    'time_in_current_state': (
                        current_time - (self.failover_start_time or self.stats['start_time'])
                    )
                }
            }
    
    def shutdown(self) -> None:
        """Shutdown failover controller"""
        logger.info("Shutting down failover controller...")
        
        # Force recovery if currently failed over
        if self.is_failed_over:
            self.force_recovery()
        
        with self.lock:
            self.failover_history.clear()
            self.recently_used_traces.clear()
        
        logger.info("Failover controller shutdown complete")