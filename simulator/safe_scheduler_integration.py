"""
Safe Scheduler Integration Module for V9 Step 4

Provides high-level integration between the safe scheduler and existing systems:
- Episode generation pipeline integration
- A1 compatibility layer (zero disruption)
- Telemetry system integration
- Safety monitoring and alerting
- Gradual rollout controls

This module serves as the main entry point for integrating safe scheduling
into the existing LRM pipeline while maintaining A1 live operations.
"""

import asyncio
import logging
import time
import json
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Callable, Tuple
from pathlib import Path
from enum import Enum

from simulator.safe_scheduler import SafeScheduler, get_safe_scheduler, SafeSchedulerMetrics
from simulator.variety_sampler import VarietySampler, get_variety_sampler
from lrm.instrumentation.freeze_provenance import get_freeze_tracker
from lrm.instrumentation.unified_telemetry import get_unified_logger
from games.parametric_generator import GameType

logger = logging.getLogger(__name__)


class IntegrationMode(Enum):
    """Integration modes for safe scheduler deployment"""
    SHADOW_ONLY = "shadow_only"        # Shadow A1, no changes to live episodes
    GRADUAL_ROLLOUT = "gradual_rollout" # Gradual increase of safe scheduling
    FULL_ACTIVE = "full_active"        # Complete safe scheduling deployment


@dataclass
class IntegrationConfig:
    """Configuration for safe scheduler integration"""
    mode: IntegrationMode = IntegrationMode.SHADOW_ONLY
    rollout_percentage: float = 0.0       # Percentage of traffic using safe scheduling
    rollout_increment: float = 0.05       # Increment per successful validation
    max_rollout: float = 1.0             # Maximum rollout percentage
    
    # Safety controls
    enable_circuit_breaker: bool = True   # Enable circuit breaker protections
    enable_fallback: bool = True          # Enable automatic fallback to A1
    fallback_threshold: int = 3           # Safety violations before fallback
    
    # Telemetry
    enable_telemetry: bool = True         # Enable telemetry logging
    telemetry_frequency: int = 60         # Telemetry update frequency (seconds)
    enable_dashboards: bool = True        # Enable dashboard metrics
    
    # A1 compatibility
    preserve_a1_behavior: bool = True     # Maintain A1 behavior for baseline
    shadow_log_only: bool = False         # Only log, don't affect episodes


class SafeSchedulerIntegrator:
    """
    Main integration layer for safe scheduler deployment.
    
    Handles:
    - A1 compatibility and zero-disruption deployment
    - Gradual rollout with safety monitoring
    - Telemetry integration and alerting
    - Emergency fallback to A1
    """
    
    def __init__(self, config: IntegrationConfig):
        self.config = config
        self.safe_scheduler = get_safe_scheduler()
        self.variety_sampler = get_variety_sampler()
        self.freeze_tracker = get_freeze_tracker()
        
        # Integration state
        self.integration_active = False
        self.rollout_percentage = config.rollout_percentage
        self.total_episodes = 0
        self.safe_episodes = 0
        self.fallback_episodes = 0
        
        # Safety monitoring
        self.consecutive_violations = 0
        self.fallback_active = False
        self.last_telemetry_update = 0.0
        
        # Telemetry integration
        self.telemetry_logger = get_unified_logger() if config.enable_telemetry else None
        
        # Artifacts
        self.artifacts_dir = Path("artifacts/safe_scheduler_integration")
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Safe scheduler integrator initialized: mode={config.mode.value}, rollout={self.rollout_percentage:.1%}")
    
    def start_integration(self):
        """Start safe scheduler integration"""
        if self.integration_active:
            logger.warning("Integration already active")
            return
        
        self.integration_active = True
        
        # Create A1 freeze snapshot if not exists
        if self.freeze_tracker._current_snapshot is None:
            from lrm.instrumentation.freeze_provenance import create_a1_freeze
            snapshot = create_a1_freeze(
                delta=0.05,
                lambda_penalty=10.0,
                notes="A1 freeze for V9 safe scheduler integration"
            )
            logger.info(f"Created A1 freeze snapshot: {snapshot.build_id}")
        
        logger.info("🚀 Safe scheduler integration started")
        
        if self.config.enable_telemetry:
            self._start_telemetry_monitoring()
    
    def stop_integration(self):
        """Stop safe scheduler integration and fallback to A1"""
        if not self.integration_active:
            return
        
        self.integration_active = False
        self.fallback_active = True
        
        logger.info("Safe scheduler integration stopped - falling back to A1")
        
        # Log integration summary
        self._log_integration_summary()
    
    def should_use_safe_scheduling(self) -> bool:
        """Determine if this episode should use safe scheduling"""
        if not self.integration_active or self.fallback_active:
            return False
        
        if self.config.mode == IntegrationMode.SHADOW_ONLY:
            return False  # Shadow mode - don't affect actual episodes
        
        # Gradual rollout logic
        import random
        return random.random() < self.rollout_percentage
    
    def schedule_episode_with_integration(self, game: str, seed: Optional[int] = None, 
                                        session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Main episode scheduling with safe scheduler integration.
        
        This is the primary interface that existing systems should call.
        Provides A1 compatibility while enabling safe scheduling.
        """
        start_time = time.time()
        self.total_episodes += 1
        
        # Determine scheduling mode
        use_safe_scheduling = self.should_use_safe_scheduling()
        
        if use_safe_scheduling and not self.fallback_active:
            # Use safe scheduler
            result = self._schedule_with_safe_scheduler(game, seed, session_context)
            self.safe_episodes += 1
        else:
            # Use A1 baseline behavior
            result = self._schedule_with_a1_baseline(game, seed, session_context)
            
            if self.fallback_active:
                self.fallback_episodes += 1
        
        # Add integration metadata
        result['integration'] = {
            'mode': self.config.mode.value,
            'used_safe_scheduling': use_safe_scheduling,
            'rollout_percentage': self.rollout_percentage,
            'fallback_active': self.fallback_active,
            'total_episodes': self.total_episodes,
            'safe_episodes': self.safe_episodes,
            'fallback_episodes': self.fallback_episodes
        }
        
        # Shadow logging if configured
        if self.config.mode == IntegrationMode.SHADOW_ONLY or self.config.shadow_log_only:
            self._shadow_log_episode(result)
        
        # Update telemetry
        if self.config.enable_telemetry:
            self._update_integration_telemetry(result)
        
        return result
    
    def _schedule_with_safe_scheduler(self, game: str, seed: Optional[int], 
                                    session_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Schedule episode using safe scheduler"""
        try:
            # Get safe scheduling result
            safe_result = self.safe_scheduler.schedule_episode(game, seed)
            
            # Check for safety violations
            if not safe_result['safety_ok']:
                self.consecutive_violations += 1
                logger.warning(f"Safety violations detected: {safe_result['safety_violations']} (consecutive: {self.consecutive_violations})")
                
                # Check fallback threshold
                if self.consecutive_violations >= self.config.fallback_threshold:
                    self._trigger_fallback("Consecutive safety violations exceeded threshold")
            else:
                self.consecutive_violations = 0
            
            # Enhance result with integration context
            safe_result['scheduling_method'] = 'safe_scheduler'
            safe_result['session_context'] = session_context or {}
            
            return safe_result
            
        except Exception as e:
            logger.error(f"Safe scheduler error: {e}")
            # Fallback to A1 on errors
            return self._schedule_with_a1_baseline(game, seed, session_context, error=str(e))
    
    def _schedule_with_a1_baseline(self, game: str, seed: Optional[int], 
                                 session_context: Optional[Dict[str, Any]], 
                                 error: Optional[str] = None) -> Dict[str, Any]:
        """Schedule episode using A1 baseline behavior"""
        # Use variety sampler in baseline mode
        baseline_result = self.variety_sampler.sample_baseline_instance(GameType(game), seed, enable_generation=True)
        
        # Create episode header for consistency
        episode_header = self.freeze_tracker.create_episode_header(
            game=game,
            session_id=f"a1-baseline-{int(time.time())}"
        )
        
        return {
            'episode_header': episode_header.__dict__,
            'game': game,
            'seed': seed or 0,
            'scheduling_method': 'a1_baseline',
            'sampling_result': baseline_result.to_dict(),
            'alpha_t': 0.0,  # A1 has no variety exposure
            'weights_t': [1.0],  # Single baseline bucket
            'VI_t': 0.0,  # No variety in baseline
            'safety_ok': True,  # A1 is always "safe"
            'safety_violations': [],
            'fallback_reason': error,
            'session_context': session_context or {},
            'timestamp': time.time()
        }
    
    def _trigger_fallback(self, reason: str):
        """Trigger emergency fallback to A1"""
        if self.fallback_active:
            return
        
        self.fallback_active = True
        logger.error(f"🚨 EMERGENCY FALLBACK TRIGGERED: {reason}")
        
        # Force safe scheduler to circuit breaker mode
        self.safe_scheduler._trigger_circuit_breaker(reason)
        
        # Log fallback event
        fallback_event = {
            'timestamp': time.time(),
            'reason': reason,
            'consecutive_violations': self.consecutive_violations,
            'total_episodes': self.total_episodes,
            'safe_episodes': self.safe_episodes,
            'rollout_percentage': self.rollout_percentage
        }
        
        fallback_file = self.artifacts_dir / f"fallback_event_{int(time.time())}.json"
        with open(fallback_file, 'w') as f:
            json.dump(fallback_event, f, indent=2)
        
        # Alert telemetry system
        if self.telemetry_logger:
            self.telemetry_logger.log_crm_action(
                action_type='safe_scheduler_fallback',
                reason=reason,
                metadata={'severity': 'critical'}
            )
    
    def _shadow_log_episode(self, episode_result: Dict[str, Any]):
        """Log episode in shadow mode for comparison"""
        # Generate what safe scheduler would have done
        if not episode_result['integration']['used_safe_scheduling']:
            try:
                shadow_result = self.safe_scheduler.schedule_episode(
                    episode_result['game'], 
                    episode_result['seed']
                )
                
                # Compare results
                comparison = {
                    'timestamp': time.time(),
                    'episode_id': episode_result['episode_header']['episode_id'],
                    'a1_result': {
                        'alpha_t': episode_result['alpha_t'],
                        'bucket': 'baseline',
                        'jsd_value': 0.0
                    },
                    'safe_scheduler_result': {
                        'alpha_t': shadow_result['alpha_t'],
                        'bucket': shadow_result['actual_bucket'],
                        'jsd_value': shadow_result['jsd_value'],
                        'safety_ok': shadow_result['safety_ok']
                    },
                    'divergence': {
                        'alpha_diff': shadow_result['alpha_t'] - episode_result['alpha_t'],
                        'bucket_diff': shadow_result['actual_bucket'] != 'baseline',
                        'would_explore': shadow_result['alpha_t'] > 0.0
                    }
                }
                
                # Log shadow comparison
                shadow_file = self.artifacts_dir / f"shadow_comparison_{int(time.time())}.json"
                with open(shadow_file, 'w') as f:
                    json.dump(comparison, f, indent=2)
                    
            except Exception as e:
                logger.error(f"Shadow logging failed: {e}")
    
    def _update_integration_telemetry(self, episode_result: Dict[str, Any]):
        """Update integration telemetry"""
        current_time = time.time()
        
        if current_time - self.last_telemetry_update < self.config.telemetry_frequency:
            return
        
        # Collect integration metrics
        integration_metrics = {
            'timestamp': current_time,
            'integration_mode': self.config.mode.value,
            'rollout_percentage': self.rollout_percentage,
            'episode_counts': {
                'total': self.total_episodes,
                'safe_scheduled': self.safe_episodes,
                'fallback': self.fallback_episodes,
                'success_rate': self.safe_episodes / max(1, self.total_episodes)
            },
            'safety_status': {
                'fallback_active': self.fallback_active,
                'consecutive_violations': self.consecutive_violations,
                'circuit_breaker_active': self.safe_scheduler.circuit_breaker_active
            }
        }
        
        # Add safe scheduler status
        if self.integration_active:
            scheduler_status = self.safe_scheduler.get_scheduler_status()
            integration_metrics['scheduler_status'] = {
                'alpha_t': scheduler_status['alpha_schedule']['alpha_t'],
                'safety_ok': scheduler_status['safety_ok'],
                'variety_index': scheduler_status['variety_metrics']['current_vi'],
                'thompson_stats': scheduler_status['thompson_statistics']
            }
        
        # Log to telemetry system
        if self.telemetry_logger:
            self.telemetry_logger.log_crm_action(
                action_type='safe_scheduler_integration_metrics',
                metadata=integration_metrics
            )
        
        # Export to file
        telemetry_file = self.artifacts_dir / f"integration_telemetry_{int(current_time)}.json"
        with open(telemetry_file, 'w') as f:
            json.dump(integration_metrics, f, indent=2)
        
        self.last_telemetry_update = current_time
    
    def _start_telemetry_monitoring(self):
        """Start background telemetry monitoring"""
        async def telemetry_loop():
            while self.integration_active:
                try:
                    # Force telemetry update
                    dummy_episode = {'integration': {'used_safe_scheduling': False}}
                    self._update_integration_telemetry(dummy_episode)
                    
                    # Check for rollout progression
                    if self.config.mode == IntegrationMode.GRADUAL_ROLLOUT:
                        self._check_rollout_progression()
                    
                except Exception as e:
                    logger.error(f"Telemetry monitoring error: {e}")
                
                await asyncio.sleep(self.config.telemetry_frequency)
        
        # Start background task
        asyncio.create_task(telemetry_loop())
        logger.info("Background telemetry monitoring started")
    
    def _check_rollout_progression(self):
        """Check if rollout can be increased"""
        if self.rollout_percentage >= self.config.max_rollout:
            return
        
        # Check safety conditions
        if (self.consecutive_violations == 0 and 
            not self.fallback_active and
            self.safe_episodes > 10):  # Minimum episode threshold
            
            # Increase rollout
            old_percentage = self.rollout_percentage
            self.rollout_percentage = min(
                self.rollout_percentage + self.config.rollout_increment,
                self.config.max_rollout
            )
            
            if self.rollout_percentage != old_percentage:
                logger.info(f"Rollout increased: {old_percentage:.1%} → {self.rollout_percentage:.1%}")
    
    def _log_integration_summary(self):
        """Log integration summary on shutdown"""
        summary = {
            'timestamp': time.time(),
            'integration_duration': time.time() - (self.last_telemetry_update or time.time()),
            'final_state': {
                'mode': self.config.mode.value,
                'rollout_percentage': self.rollout_percentage,
                'fallback_active': self.fallback_active
            },
            'episode_statistics': {
                'total_episodes': self.total_episodes,
                'safe_episodes': self.safe_episodes,
                'fallback_episodes': self.fallback_episodes,
                'success_rate': self.safe_episodes / max(1, self.total_episodes)
            },
            'safety_summary': {
                'consecutive_violations': self.consecutive_violations,
                'circuit_breaker_triggered': self.safe_scheduler.circuit_breaker_active,
                'fallback_triggered': self.fallback_active
            }
        }
        
        summary_file = self.artifacts_dir / f"integration_summary_{int(time.time())}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Integration summary logged: {summary_file}")


# Global integration instance
_global_integrator: Optional[SafeSchedulerIntegrator] = None

def get_safe_scheduler_integrator(config: Optional[IntegrationConfig] = None) -> SafeSchedulerIntegrator:
    """Get or create global safe scheduler integrator"""
    global _global_integrator
    
    if _global_integrator is None:
        config = config or IntegrationConfig()
        _global_integrator = SafeSchedulerIntegrator(config)
    
    return _global_integrator

def schedule_episode_integrated(game: str, seed: Optional[int] = None, 
                               session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Main episode scheduling entry point with safe scheduler integration.
    
    This should be used by existing episode generation systems to get
    safe scheduling with A1 compatibility and gradual rollout controls.
    """
    integrator = get_safe_scheduler_integrator()
    return integrator.schedule_episode_with_integration(game, seed, session_context)

def start_safe_scheduler_integration(mode: IntegrationMode = IntegrationMode.SHADOW_ONLY,
                                   rollout_percentage: float = 0.0):
    """Start safe scheduler integration with specified mode"""
    config = IntegrationConfig(
        mode=mode,
        rollout_percentage=rollout_percentage
    )
    
    integrator = get_safe_scheduler_integrator(config)
    integrator.start_integration()
    
    return integrator

def stop_safe_scheduler_integration():
    """Stop safe scheduler integration"""
    if _global_integrator:
        _global_integrator.stop_integration()


# Compatibility layer for existing systems
def generate_episode_with_safe_scheduling(game: str, seed: Optional[int] = None, **kwargs) -> Dict[str, Any]:
    """
    Drop-in replacement for existing episode generation.
    
    Maintains complete API compatibility while adding safe scheduling capabilities.
    """
    # Extract session context from kwargs
    session_context = kwargs.get('session_context', {})
    
    # Use integrated scheduling
    result = schedule_episode_integrated(game, seed, session_context)
    
    # Return in expected format (maintain compatibility)
    return {
        'episode_id': result['episode_header']['episode_id'],
        'game': result['game'],
        'seed': result['seed'],
        'parameters': result['sampling_result']['parameter_vector'],
        'instance': result['sampling_result']['instance'],
        'variety_metrics': {
            'alpha_t': result['alpha_t'],
            'jsd_value': result.get('jsd_value', 0.0),
            'budget_satisfied': result['sampling_result']['budget_satisfied']
        },
        'safety_metrics': {
            'safety_ok': result['safety_ok'],
            'violations': result['safety_violations'],
            'circuit_breaker': result.get('circuit_breaker_active', False)
        },
        'provenance': result['episode_header'],
        'integration_info': result['integration']
    }


if __name__ == "__main__":
    # Test safe scheduler integration
    print("Safe Scheduler Integration Test")
    
    try:
        # Test shadow mode
        print("\n1. Testing shadow mode integration:")
        integrator = start_safe_scheduler_integration(IntegrationMode.SHADOW_ONLY)
        
        for i in range(3):
            result = schedule_episode_integrated("mastermind")
            print(f"  Episode {i+1}: method={result['scheduling_method']}, α={result['alpha_t']:.3f}")
        
        # Test gradual rollout mode
        print("\n2. Testing gradual rollout mode:")
        config = IntegrationConfig(
            mode=IntegrationMode.GRADUAL_ROLLOUT,
            rollout_percentage=0.5
        )
        integrator = SafeSchedulerIntegrator(config)
        integrator.start_integration()
        
        safe_count = 0
        for i in range(10):
            result = integrator.schedule_episode_with_integration("mastermind")
            if result['integration']['used_safe_scheduling']:
                safe_count += 1
            print(f"  Episode {i+1}: safe={result['integration']['used_safe_scheduling']}")
        
        print(f"  Safe scheduling used: {safe_count}/10 episodes ({safe_count*10}%)")
        
        # Test compatibility layer
        print("\n3. Testing compatibility layer:")
        compat_result = generate_episode_with_safe_scheduling("battleship")
        print(f"  Compatible result keys: {list(compat_result.keys())}")
        print(f"  Episode ID: {compat_result['episode_id']}")
        print(f"  Safety OK: {compat_result['safety_metrics']['safety_ok']}")
        
        print("\n✓ Safe scheduler integration tests completed")
        
        # Cleanup
        stop_safe_scheduler_integration()
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()