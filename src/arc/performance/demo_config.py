"""
Configuration system for different demo scenarios with SLO optimization.

This module provides comprehensive configuration management for Mini-ARC demos,
allowing for easy switching between different performance profiles, audience
types, and demonstration contexts.
"""

import json
import time
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path
import logging

from .slo_monitor import PerformanceTier, SLOThreshold
from .auto_degradation import DegradationStep, DegradationConfig
from .failover_controller import FailoverStrategy, FailoverMode

logger = logging.getLogger(__name__)


class DemoScenario(Enum):
    """Different types of demo scenarios with different requirements"""
    EXECUTIVE_BRIEFING = "executive_briefing"     # High-level, reliability focused
    TECHNICAL_DEEP_DIVE = "technical_deep_dive"  # Detailed, performance tolerant
    LIVE_CONFERENCE = "live_conference"          # Large audience, zero-failure
    CUSTOMER_DEMO = "customer_demo"              # Balanced, professional
    INTERNAL_TESTING = "internal_testing"        # Development, aggressive settings
    INVESTOR_PRESENTATION = "investor_presentation"  # Critical, conservative
    RESEARCH_SHOWCASE = "research_showcase"      # Innovation focused, some risk ok


class AudienceProfile(Enum):
    """Different audience profiles affecting demo configuration"""
    NON_TECHNICAL = "non_technical"       # Focus on results, hide complexity
    TECHNICAL_MANAGERS = "technical_managers"  # Balance of detail and results  
    ENGINEERS = "engineers"               # Full technical detail
    RESEARCHERS = "researchers"           # Innovation and methodology focus
    INVESTORS = "investors"               # Business value and reliability
    CUSTOMERS = "customers"               # Use case and benefit focused


@dataclass
class DemoContext:
    """Context information about the demo environment"""
    scenario: DemoScenario
    audience_profile: AudienceProfile
    duration_minutes: int
    audience_size: int
    criticality: str  # 'low', 'medium', 'high', 'critical'
    live_broadcast: bool = False
    recording: bool = False
    interactive: bool = True
    backup_presenter: bool = False
    technical_support: bool = True
    

@dataclass
class PerformanceProfile:
    """Performance configuration profile for different scenarios"""
    name: str
    description: str
    
    # SLO thresholds per tier
    slo_thresholds: Dict[PerformanceTier, SLOThreshold] = field(default_factory=dict)
    
    # Auto-degradation configuration
    degradation_configs: Dict[DegradationStep, DegradationConfig] = field(default_factory=dict)
    
    # Failover strategy
    failover_strategy: FailoverStrategy = field(default_factory=FailoverStrategy)
    
    # System baseline configuration
    baseline_config: Dict[str, Any] = field(default_factory=lambda: {
        'beam_width': 5,
        'max_iterations': 10,
        'timeout_ms': 30000,
        'extractive_only': False,
        'enabled_features': ['search', 'beam_search', 'hypothesis_generation', 'validation']
    })
    
    # Monitoring and alerting preferences
    monitoring_config: Dict[str, Any] = field(default_factory=lambda: {
        'violation_sensitivity': 'medium',  # low, medium, high
        'recovery_aggressiveness': 'medium',
        'alert_frequency': 'normal',
        'backstage_verbosity': 'standard'
    })
    

class DemoConfigurationManager:
    """
    Comprehensive configuration manager for Mini-ARC demos.
    
    Provides intelligent configuration selection based on demo context,
    pre-built profiles for common scenarios, and dynamic adjustment
    capabilities during live demonstrations.
    """
    
    def __init__(self, config_directory: str = "demo_configs"):
        self.config_directory = Path(config_directory)
        self.config_directory.mkdir(exist_ok=True)
        
        # Built-in performance profiles
        self.performance_profiles = self._create_builtin_profiles()
        
        # Load custom profiles
        self._load_custom_profiles()
        
        # Current configuration state
        self.current_profile: Optional[PerformanceProfile] = None
        self.current_context: Optional[DemoContext] = None
        
        logger.info(f"Demo configuration manager initialized with {len(self.performance_profiles)} profiles")
    
    def _create_builtin_profiles(self) -> Dict[str, PerformanceProfile]:
        """Create built-in performance profiles for common scenarios"""
        profiles = {}
        
        # Executive Briefing - Ultra Conservative
        profiles['executive_conservative'] = PerformanceProfile(
            name="Executive Conservative",
            description="Ultra-reliable configuration for C-level presentations",
            slo_thresholds={
                PerformanceTier.OPTIMAL: SLOThreshold(
                    name="executive_optimal",
                    median_ms=800,     # Very tight - ≤0.8s median
                    p95_ms=1500,       # Very tight - ≤1.5s p95
                    window_size=30,    # Short window for quick response
                    violation_threshold=1,  # Immediate degradation
                    recovery_threshold=5    # Conservative recovery
                ),
                PerformanceTier.GOOD: SLOThreshold(
                    name="executive_good",
                    median_ms=1200,
                    p95_ms=2000,
                    window_size=45,
                    violation_threshold=1,
                    recovery_threshold=4
                ),
                PerformanceTier.ACCEPTABLE: SLOThreshold(
                    name="executive_acceptable",
                    median_ms=1800,
                    p95_ms=2500,
                    window_size=60,
                    violation_threshold=1,
                    recovery_threshold=3
                ),
                PerformanceTier.CRITICAL: SLOThreshold(
                    name="executive_critical",
                    median_ms=2500,
                    p95_ms=3000,
                    window_size=90,
                    violation_threshold=1,
                    recovery_threshold=5
                )
            },
            degradation_configs={
                DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
                    step=DegradationStep.REDUCE_BEAM_WIDTH,
                    trigger_tier=PerformanceTier.GOOD,
                    beam_width=2,      # Aggressive reduction
                    max_iterations=5,  # Very limited
                    timeout_ms=15000,  # Short timeout
                    description="Immediate performance optimization for executives",
                    recovery_delay=30.0
                ),
                DegradationStep.EXTRACTIVE_ONLY: DegradationConfig(
                    step=DegradationStep.EXTRACTIVE_ONLY,
                    trigger_tier=PerformanceTier.ACCEPTABLE,
                    beam_width=1,
                    max_iterations=3,
                    timeout_ms=10000,
                    extractive_only=True,
                    disable_features=['explanation_generation', 'confidence_scoring'],
                    description="Minimal processing for reliable results",
                    recovery_delay=60.0
                ),
                DegradationStep.EMERGENCY_FAILOVER: DegradationConfig(
                    step=DegradationStep.EMERGENCY_FAILOVER,
                    trigger_tier=PerformanceTier.CRITICAL,
                    beam_width=1,
                    max_iterations=1,
                    timeout_ms=5000,
                    extractive_only=True,
                    disable_features=['beam_search', 'hypothesis_generation'],
                    description="Immediate failover to ensure reliability",
                    recovery_delay=120.0
                )
            },
            failover_strategy=FailoverStrategy(
                enabled=True,
                mode=FailoverMode.INSTANT,      # No delay for executives
                quality_threshold=0.95,        # Only highest quality traces
                max_failover_duration=30.0,
                prefer_recent_traces=True,
                seamless_transition=True
            ),
            baseline_config={
                'beam_width': 3,               # Conservative baseline
                'max_iterations': 7,
                'timeout_ms': 20000,
                'extractive_only': False,
                'enabled_features': ['search', 'beam_search', 'hypothesis_generation']
            },
            monitoring_config={
                'violation_sensitivity': 'high',
                'recovery_aggressiveness': 'low',
                'alert_frequency': 'minimal',
                'backstage_verbosity': 'quiet'
            }
        )
        
        # Technical Deep Dive - Performance Tolerant
        profiles['technical_detailed'] = PerformanceProfile(
            name="Technical Detailed",
            description="Detailed configuration for technical audiences with performance tolerance",
            slo_thresholds={
                PerformanceTier.OPTIMAL: SLOThreshold(
                    name="technical_optimal",
                    median_ms=2000,    # More relaxed
                    p95_ms=4000,
                    window_size=60,
                    violation_threshold=3,
                    recovery_threshold=2
                ),
                PerformanceTier.GOOD: SLOThreshold(
                    name="technical_good",
                    median_ms=3500,
                    p95_ms=6000,
                    window_size=90,
                    violation_threshold=4,
                    recovery_threshold=2
                ),
                PerformanceTier.ACCEPTABLE: SLOThreshold(
                    name="technical_acceptable",
                    median_ms=5000,
                    p95_ms=8000,
                    window_size=120,
                    violation_threshold=3,
                    recovery_threshold=2
                ),
                PerformanceTier.CRITICAL: SLOThreshold(
                    name="technical_critical",
                    median_ms=8000,
                    p95_ms=12000,
                    window_size=180,
                    violation_threshold=2,
                    recovery_threshold=3
                )
            },
            degradation_configs={
                DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
                    step=DegradationStep.REDUCE_BEAM_WIDTH,
                    trigger_tier=PerformanceTier.ACCEPTABLE,  # Later trigger
                    beam_width=4,      # Less aggressive
                    max_iterations=8,
                    timeout_ms=25000,
                    description="Moderate optimization for technical demo",
                    recovery_delay=45.0
                ),
                DegradationStep.EXTRACTIVE_ONLY: DegradationConfig(
                    step=DegradationStep.EXTRACTIVE_ONLY,
                    trigger_tier=PerformanceTier.CRITICAL,
                    beam_width=3,
                    max_iterations=6,
                    timeout_ms=20000,
                    extractive_only=True,
                    disable_features=['explanation_generation'],  # Keep more features
                    description="Focused processing for technical audience",
                    recovery_delay=90.0
                ),
                DegradationStep.EMERGENCY_FAILOVER: DegradationConfig(
                    step=DegradationStep.EMERGENCY_FAILOVER,
                    trigger_tier=PerformanceTier.FAILED,  # Only on complete failure
                    beam_width=2,
                    max_iterations=3,
                    timeout_ms=15000,
                    extractive_only=True,
                    description="Last resort failover for technical demo",
                    recovery_delay=180.0
                )
            },
            failover_strategy=FailoverStrategy(
                enabled=True,
                mode=FailoverMode.GRADUAL,     # Allow gradual transition
                quality_threshold=0.8,        # Accept lower quality
                max_failover_duration=60.0,   # Longer failover acceptable
                maintain_timing_realism=True,
                seamless_transition=False     # Technical audience can handle transitions
            ),
            baseline_config={
                'beam_width': 5,               # Full baseline capability
                'max_iterations': 10,
                'timeout_ms': 30000,
                'extractive_only': False,
                'enabled_features': [
                    'search', 'beam_search', 'hypothesis_generation', 
                    'validation', 'explanation_generation', 'confidence_scoring'
                ]
            },
            monitoring_config={
                'violation_sensitivity': 'low',
                'recovery_aggressiveness': 'high',
                'alert_frequency': 'detailed',
                'backstage_verbosity': 'verbose'
            }
        )
        
        # Live Conference - Zero Failure
        profiles['conference_bulletproof'] = PerformanceProfile(
            name="Conference Bulletproof",
            description="Zero-failure configuration for large live audiences",
            slo_thresholds={
                PerformanceTier.OPTIMAL: SLOThreshold(
                    name="conference_optimal",
                    median_ms=1000,
                    p95_ms=2000,
                    window_size=45,
                    violation_threshold=1,
                    recovery_threshold=6
                ),
                PerformanceTier.GOOD: SLOThreshold(
                    name="conference_good",
                    median_ms=1500,
                    p95_ms=2500,
                    window_size=60,
                    violation_threshold=1,
                    recovery_threshold=5
                ),
                PerformanceTier.ACCEPTABLE: SLOThreshold(
                    name="conference_acceptable",
                    median_ms=2000,
                    p95_ms=3000,
                    window_size=75,
                    violation_threshold=1,
                    recovery_threshold=4
                ),
                PerformanceTier.CRITICAL: SLOThreshold(
                    name="conference_critical",
                    median_ms=2500,
                    p95_ms=3500,
                    window_size=90,
                    violation_threshold=1,
                    recovery_threshold=6
                )
            },
            degradation_configs={
                DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
                    step=DegradationStep.REDUCE_BEAM_WIDTH,
                    trigger_tier=PerformanceTier.GOOD,
                    beam_width=2,
                    max_iterations=5,
                    timeout_ms=12000,
                    description="Immediate optimization for live conference",
                    recovery_delay=90.0
                ),
                DegradationStep.EXTRACTIVE_ONLY: DegradationConfig(
                    step=DegradationStep.EXTRACTIVE_ONLY,
                    trigger_tier=PerformanceTier.ACCEPTABLE,
                    beam_width=1,
                    max_iterations=3,
                    timeout_ms=8000,
                    extractive_only=True,
                    disable_features=['explanation_generation', 'confidence_scoring'],
                    description="Streamlined processing for conference reliability",
                    recovery_delay=120.0
                ),
                DegradationStep.EMERGENCY_FAILOVER: DegradationConfig(
                    step=DegradationStep.EMERGENCY_FAILOVER,
                    trigger_tier=PerformanceTier.CRITICAL,
                    beam_width=1,
                    max_iterations=1,
                    timeout_ms=5000,
                    extractive_only=True,
                    disable_features=['beam_search', 'hypothesis_generation'],
                    description="Instant failover for conference continuity",
                    recovery_delay=300.0
                )
            },
            failover_strategy=FailoverStrategy(
                enabled=True,
                mode=FailoverMode.INSTANT,
                quality_threshold=0.9,
                max_failover_duration=20.0,
                prefer_recent_traces=True,
                seamless_transition=True
            ),
            baseline_config={
                'beam_width': 3,
                'max_iterations': 6,
                'timeout_ms': 18000,
                'extractive_only': False,
                'enabled_features': ['search', 'beam_search', 'hypothesis_generation']
            },
            monitoring_config={
                'violation_sensitivity': 'maximum',
                'recovery_aggressiveness': 'minimum',
                'alert_frequency': 'critical_only',
                'backstage_verbosity': 'minimal'
            }
        )
        
        # Customer Demo - Balanced Professional
        profiles['customer_balanced'] = PerformanceProfile(
            name="Customer Balanced",
            description="Professional balance of performance and capability for customers",
            slo_thresholds={
                PerformanceTier.OPTIMAL: SLOThreshold(
                    name="customer_optimal",
                    median_ms=1500,
                    p95_ms=3000,
                    window_size=60,
                    violation_threshold=2,
                    recovery_threshold=3
                ),
                PerformanceTier.GOOD: SLOThreshold(
                    name="customer_good",
                    median_ms=2500,
                    p95_ms=4500,
                    window_size=90,
                    violation_threshold=3,
                    recovery_threshold=2
                ),
                PerformanceTier.ACCEPTABLE: SLOThreshold(
                    name="customer_acceptable",
                    median_ms=4000,
                    p95_ms=6000,
                    window_size=120,
                    violation_threshold=2,
                    recovery_threshold=2
                ),
                PerformanceTier.CRITICAL: SLOThreshold(
                    name="customer_critical",
                    median_ms=6000,
                    p95_ms=8000,
                    window_size=150,
                    violation_threshold=1,
                    recovery_threshold=3
                )
            },
            degradation_configs={
                DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
                    step=DegradationStep.REDUCE_BEAM_WIDTH,
                    trigger_tier=PerformanceTier.GOOD,
                    beam_width=3,
                    max_iterations=7,
                    timeout_ms=20000,
                    description="Balanced optimization for customer demo",
                    recovery_delay=60.0
                ),
                DegradationStep.EXTRACTIVE_ONLY: DegradationConfig(
                    step=DegradationStep.EXTRACTIVE_ONLY,
                    trigger_tier=PerformanceTier.ACCEPTABLE,
                    beam_width=2,
                    max_iterations=5,
                    timeout_ms=15000,
                    extractive_only=True,
                    disable_features=['confidence_scoring'],
                    description="Focused results for customer presentation",
                    recovery_delay=90.0
                ),
                DegradationStep.EMERGENCY_FAILOVER: DegradationConfig(
                    step=DegradationStep.EMERGENCY_FAILOVER,
                    trigger_tier=PerformanceTier.CRITICAL,
                    beam_width=1,
                    max_iterations=2,
                    timeout_ms=10000,
                    extractive_only=True,
                    description="Professional failover for customer demo",
                    recovery_delay=120.0
                )
            },
            failover_strategy=FailoverStrategy(
                enabled=True,
                mode=FailoverMode.GRADUAL,
                quality_threshold=0.85,
                max_failover_duration=45.0,
                seamless_transition=True
            ),
            baseline_config={
                'beam_width': 5,
                'max_iterations': 10,
                'timeout_ms': 30000,
                'extractive_only': False,
                'enabled_features': [
                    'search', 'beam_search', 'hypothesis_generation', 
                    'validation', 'explanation_generation'
                ]
            },
            monitoring_config={
                'violation_sensitivity': 'medium',
                'recovery_aggressiveness': 'medium',
                'alert_frequency': 'standard',
                'backstage_verbosity': 'standard'
            }
        )
        
        # Internal Testing - Aggressive Development
        profiles['testing_aggressive'] = PerformanceProfile(
            name="Testing Aggressive",
            description="Development-focused configuration with aggressive settings",
            slo_thresholds={
                PerformanceTier.OPTIMAL: SLOThreshold(
                    name="testing_optimal",
                    median_ms=5000,    # Very relaxed
                    p95_ms=10000,
                    window_size=120,
                    violation_threshold=5,
                    recovery_threshold=1
                ),
                PerformanceTier.GOOD: SLOThreshold(
                    name="testing_good",
                    median_ms=8000,
                    p95_ms=15000,
                    window_size=180,
                    violation_threshold=6,
                    recovery_threshold=1
                ),
                PerformanceTier.ACCEPTABLE: SLOThreshold(
                    name="testing_acceptable",
                    median_ms=12000,
                    p95_ms=20000,
                    window_size=240,
                    violation_threshold=5,
                    recovery_threshold=1
                ),
                PerformanceTier.CRITICAL: SLOThreshold(
                    name="testing_critical",
                    median_ms=20000,
                    p95_ms=30000,
                    window_size=300,
                    violation_threshold=3,
                    recovery_threshold=2
                )
            },
            degradation_configs={
                DegradationStep.REDUCE_BEAM_WIDTH: DegradationConfig(
                    step=DegradationStep.REDUCE_BEAM_WIDTH,
                    trigger_tier=PerformanceTier.CRITICAL,  # Very late trigger
                    beam_width=7,      # Minimal reduction
                    max_iterations=12,
                    timeout_ms=45000,
                    description="Minimal optimization for testing",
                    recovery_delay=30.0
                )
                # Fewer degradation steps - prioritize testing capability
            },
            failover_strategy=FailoverStrategy(
                enabled=False,     # Disable failover for testing
                mode=FailoverMode.OPPORTUNISTIC,
                quality_threshold=0.5,
                max_failover_duration=300.0
            ),
            baseline_config={
                'beam_width': 8,               # Maximum capability
                'max_iterations': 15,
                'timeout_ms': 60000,
                'extractive_only': False,
                'enabled_features': [
                    'search', 'beam_search', 'hypothesis_generation', 
                    'validation', 'explanation_generation', 'confidence_scoring'
                ]
            },
            monitoring_config={
                'violation_sensitivity': 'minimum',
                'recovery_aggressiveness': 'maximum',
                'alert_frequency': 'verbose',
                'backstage_verbosity': 'debug'
            }
        )
        
        return profiles
    
    def _load_custom_profiles(self) -> None:
        """Load custom performance profiles from configuration directory"""
        config_files = list(self.config_directory.glob("*.json"))
        
        for config_file in config_files:
            try:
                with open(config_file, 'r') as f:
                    profile_data = json.load(f)
                
                # Convert to PerformanceProfile object
                profile = self._deserialize_profile(profile_data)
                self.performance_profiles[profile.name.lower().replace(' ', '_')] = profile
                
                logger.info(f"Loaded custom profile: {profile.name}")
                
            except Exception as e:
                logger.error(f"Failed to load custom profile from {config_file}: {e}")
    
    def _deserialize_profile(self, data: Dict[str, Any]) -> PerformanceProfile:
        """Convert dictionary data to PerformanceProfile object"""
        # This would need full deserialization logic
        # Placeholder implementation
        return PerformanceProfile(
            name=data.get('name', 'Custom Profile'),
            description=data.get('description', 'Custom configuration'),
            baseline_config=data.get('baseline_config', {})
        )
    
    def select_profile_for_context(self, context: DemoContext) -> PerformanceProfile:
        """Intelligently select the best profile for given demo context"""
        
        # Profile selection logic based on scenario and context
        if context.scenario == DemoScenario.EXECUTIVE_BRIEFING:
            profile_key = 'executive_conservative'
        elif context.scenario == DemoScenario.TECHNICAL_DEEP_DIVE:
            profile_key = 'technical_detailed'
        elif context.scenario == DemoScenario.LIVE_CONFERENCE:
            profile_key = 'conference_bulletproof'
        elif context.scenario == DemoScenario.CUSTOMER_DEMO:
            profile_key = 'customer_balanced'
        elif context.scenario == DemoScenario.INTERNAL_TESTING:
            profile_key = 'testing_aggressive'
        elif context.scenario == DemoScenario.INVESTOR_PRESENTATION:
            profile_key = 'executive_conservative'  # Same as executive
        else:
            profile_key = 'customer_balanced'  # Default
        
        # Adjust based on criticality
        if context.criticality == 'critical' and profile_key not in ['executive_conservative', 'conference_bulletproof']:
            profile_key = 'conference_bulletproof'
        elif context.criticality == 'low' and profile_key == 'executive_conservative':
            profile_key = 'customer_balanced'
        
        # Adjust based on audience size
        if context.audience_size > 100 and profile_key not in ['conference_bulletproof']:
            profile_key = 'conference_bulletproof'
        
        # Adjust for live broadcast
        if context.live_broadcast:
            profile_key = 'conference_bulletproof'
        
        selected_profile = self.performance_profiles.get(profile_key)
        if not selected_profile:
            logger.warning(f"Profile {profile_key} not found, using customer_balanced")
            selected_profile = self.performance_profiles['customer_balanced']
        
        logger.info(f"Selected profile '{selected_profile.name}' for {context.scenario.value} scenario")
        return selected_profile
    
    def apply_configuration(
        self,
        profile: PerformanceProfile,
        context: DemoContext
    ) -> Dict[str, Any]:
        """
        Apply configuration profile and return configuration data for systems.
        
        Returns:
            Dictionary with configuration for all SLO system components
        """
        self.current_profile = profile
        self.current_context = context
        
        # Build comprehensive configuration
        config = {
            'profile_name': profile.name,
            'profile_description': profile.description,
            'demo_context': asdict(context),
            'timestamp': time.time(),
            
            # SLO Monitor configuration
            'slo_monitor': {
                'thresholds': {
                    tier.value: asdict(threshold)
                    for tier, threshold in profile.slo_thresholds.items()
                },
                'error_budget_percent': 1.0,  # Can be adjusted per context
                'monitoring_interval': 5.0 if context.criticality == 'critical' else 10.0
            },
            
            # Auto-degradation configuration  
            'auto_degradation': {
                'configurations': {
                    step.value: asdict(config)
                    for step, config in profile.degradation_configs.items()
                },
                'recovery_buffer': 1.1 if context.criticality == 'critical' else 1.2
            },
            
            # Failover configuration
            'failover': asdict(profile.failover_strategy),
            
            # System baseline
            'baseline': profile.baseline_config.copy(),
            
            # Monitoring preferences
            'monitoring': profile.monitoring_config.copy()
        }
        
        # Context-specific adjustments
        if context.live_broadcast:
            config['slo_monitor']['monitoring_interval'] = 5.0
            config['auto_degradation']['recovery_buffer'] = 1.3  # More conservative
            
        if context.audience_size > 500:
            # Very large audience - extra conservative
            for threshold in config['slo_monitor']['thresholds'].values():
                threshold['violation_threshold'] = max(1, threshold['violation_threshold'] - 1)
        
        if context.interactive:
            # Interactive demo - slightly more relaxed for user interaction
            config['baseline']['timeout_ms'] = min(
                config['baseline']['timeout_ms'] * 1.2,
                45000
            )
        
        logger.info(
            f"Applied configuration '{profile.name}' for "
            f"{context.scenario.value} with {context.audience_size} {context.audience_profile.value}"
        )
        
        return config
    
    def get_profile_recommendations(
        self, 
        context: DemoContext
    ) -> List[Tuple[str, PerformanceProfile, str]]:
        """
        Get ranked profile recommendations for given context.
        
        Returns:
            List of (profile_name, profile, reason) tuples
        """
        recommendations = []
        
        for name, profile in self.performance_profiles.items():
            score, reason = self._score_profile_for_context(profile, context)
            recommendations.append((name, profile, reason, score))
        
        # Sort by score (descending)
        recommendations.sort(key=lambda x: x[3], reverse=True)
        
        # Return top 3 with reasons
        return [(name, profile, reason) for name, profile, reason, score in recommendations[:3]]
    
    def _score_profile_for_context(
        self, 
        profile: PerformanceProfile, 
        context: DemoContext
    ) -> Tuple[float, str]:
        """Score how well a profile matches the context"""
        score = 0.0
        reasons = []
        
        # Scenario matching
        if context.scenario == DemoScenario.EXECUTIVE_BRIEFING:
            if 'executive' in profile.name.lower() or 'conservative' in profile.name.lower():
                score += 40
                reasons.append("optimized for executive presentations")
        elif context.scenario == DemoScenario.TECHNICAL_DEEP_DIVE:
            if 'technical' in profile.name.lower() or 'detailed' in profile.name.lower():
                score += 40
                reasons.append("designed for technical audiences")
        elif context.scenario == DemoScenario.LIVE_CONFERENCE:
            if 'conference' in profile.name.lower() or 'bulletproof' in profile.name.lower():
                score += 40
                reasons.append("built for live conference reliability")
        
        # Criticality matching
        if context.criticality == 'critical':
            if profile.failover_strategy.mode == FailoverMode.INSTANT:
                score += 20
                reasons.append("instant failover for critical scenarios")
            if any(threshold.violation_threshold == 1 
                   for threshold in profile.slo_thresholds.values()):
                score += 15
                reasons.append("immediate response to performance issues")
        
        # Audience size considerations
        if context.audience_size > 100:
            conservative_score = sum(
                1 for threshold in profile.slo_thresholds.values()
                if threshold.median_ms < 2000
            )
            score += conservative_score * 5
            if conservative_score > 2:
                reasons.append("conservative thresholds for large audiences")
        
        # Live broadcast considerations
        if context.live_broadcast:
            if profile.failover_strategy.seamless_transition:
                score += 15
                reasons.append("seamless transitions for broadcast")
        
        # Technical support availability
        if not context.technical_support:
            if profile.monitoring_config.get('backstage_verbosity') == 'minimal':
                score += 10
                reasons.append("simplified monitoring for minimal support")
        
        reason_text = ", ".join(reasons) if reasons else "general compatibility"
        return score, reason_text
    
    def save_custom_profile(self, profile: PerformanceProfile) -> None:
        """Save a custom performance profile"""
        profile_file = self.config_directory / f"{profile.name.lower().replace(' ', '_')}.json"
        
        try:
            with open(profile_file, 'w') as f:
                json.dump(asdict(profile), f, indent=2, default=str)
            
            self.performance_profiles[profile.name.lower().replace(' ', '_')] = profile
            logger.info(f"Saved custom profile: {profile.name}")
            
        except Exception as e:
            logger.error(f"Failed to save custom profile {profile.name}: {e}")
    
    def get_profile_by_name(self, name: str) -> Optional[PerformanceProfile]:
        """Get profile by name"""
        return self.performance_profiles.get(name.lower().replace(' ', '_'))
    
    def list_available_profiles(self) -> List[Tuple[str, str, str]]:
        """List all available profiles with descriptions"""
        return [
            (name, profile.name, profile.description)
            for name, profile in self.performance_profiles.items()
        ]
    
    def create_context_from_params(
        self,
        scenario: str,
        audience_profile: str,
        duration_minutes: int,
        audience_size: int,
        criticality: str = 'medium',
        **kwargs
    ) -> DemoContext:
        """Create DemoContext from parameters"""
        try:
            scenario_enum = DemoScenario(scenario.lower())
        except ValueError:
            logger.warning(f"Unknown scenario '{scenario}', using customer_demo")
            scenario_enum = DemoScenario.CUSTOMER_DEMO
        
        try:
            audience_enum = AudienceProfile(audience_profile.lower())
        except ValueError:
            logger.warning(f"Unknown audience profile '{audience_profile}', using technical_managers")
            audience_enum = AudienceProfile.TECHNICAL_MANAGERS
        
        return DemoContext(
            scenario=scenario_enum,
            audience_profile=audience_enum,
            duration_minutes=duration_minutes,
            audience_size=audience_size,
            criticality=criticality.lower(),
            live_broadcast=kwargs.get('live_broadcast', False),
            recording=kwargs.get('recording', False),
            interactive=kwargs.get('interactive', True),
            backup_presenter=kwargs.get('backup_presenter', False),
            technical_support=kwargs.get('technical_support', True)
        )
    
    def get_current_configuration_summary(self) -> Optional[Dict[str, Any]]:
        """Get summary of current configuration"""
        if not self.current_profile or not self.current_context:
            return None
        
        return {
            'profile': {
                'name': self.current_profile.name,
                'description': self.current_profile.description
            },
            'context': asdict(self.current_context),
            'key_settings': {
                'baseline_beam_width': self.current_profile.baseline_config.get('beam_width'),
                'timeout_ms': self.current_profile.baseline_config.get('timeout_ms'),
                'failover_enabled': self.current_profile.failover_strategy.enabled,
                'degradation_steps': len(self.current_profile.degradation_configs)
            },
            'slo_tiers': len(self.current_profile.slo_thresholds)
        }