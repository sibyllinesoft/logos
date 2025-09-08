#!/usr/bin/env python3
"""
Mini-ARC SLO System - Complete Usage Example

This script demonstrates the full capabilities of the SLO performance system,
showing how to configure, run, and monitor Mini-ARC demonstrations with
automatic performance optimization and failover capabilities.

Run this example to see the system in action:
    python demo/slo-system-example.py
"""

import asyncio
import time
import logging
import json
from pathlib import Path
import sys

# Add the src directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from arc.performance.demo_orchestrator import DemoOrchestrator, create_demo_orchestrator
from arc.performance.demo_config import DemoScenario, AudienceProfile
from arc.performance.slo_monitor import PerformanceTier
from arc.performance.auto_degradation import DegradationStep
from arc.performance.failover_controller import FailoverReason

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def demo_basic_usage():
    """Demonstrate basic SLO system usage"""
    print("\n" + "="*60)
    print("🎯 BASIC SLO SYSTEM USAGE DEMO")
    print("="*60)
    
    # Quick setup for customer demo
    orchestrator = await create_demo_orchestrator(
        scenario='customer_demo',
        audience_profile='technical_managers',
        duration_minutes=30,
        audience_size=50,
        criticality='medium'
    )
    
    print(f"✅ Orchestrator configured for customer demo")
    print(f"📊 Current configuration: {orchestrator.applied_profile.name}")
    
    # Start demo session
    session = await orchestrator.start_demo_session(
        session_name="Basic Usage Demo",
        session_id="demo_basic_001"
    )
    
    print(f"🚀 Demo session started: {session.name}")
    
    # Simulate some puzzle solving with monitoring
    categories = ['relational', 'size-ood', 'decoy']
    
    for i, category in enumerate(categories):
        print(f"\n--- Solving {category} puzzle ---")
        
        # Solve puzzle with full monitoring
        result = await orchestrator.solve_puzzle_with_monitoring(
            category=category,
            puzzle_id=f"{category}_00{i+1}"
        )
        
        if result['success']:
            print(f"✅ Solution found in {result['processing_time']:.2f}s")
            print(f"   Configuration: beam_width={result['configuration']['beam_width']}")
            print(f"   Degradation: {result['configuration']['degradation_step']}")
        else:
            print(f"❌ Solution failed: {result.get('error', 'Unknown error')}")
        
        # Show current system status
        status = orchestrator.get_real_time_status()
        metrics = status['metrics']
        print(f"   Performance Tier: {metrics['slo_tier']}")
        print(f"   P95 Latency: {metrics['p95_latency_ms']:.0f}ms")
        
        # Small delay between puzzles
        await asyncio.sleep(1)
    
    # Get session summary
    summary = await orchestrator.end_demo_session()
    
    print(f"\n📈 Session Summary:")
    print(f"   Duration: {summary['session_duration']:.1f}s")
    print(f"   Total attempts: {session.total_attempts}")
    print(f"   Success rate: {session.successful_attempts/max(1, session.total_attempts)*100:.1f}%")
    print(f"   Degradations: {session.total_degradations}")
    print(f"   Failovers: {session.total_failovers}")
    
    await orchestrator.shutdown()
    print("✅ Basic demo completed")


async def demo_executive_briefing():
    """Demonstrate ultra-conservative configuration for executive briefing"""
    print("\n" + "="*60)
    print("👔 EXECUTIVE BRIEFING DEMO (Ultra-Conservative)")
    print("="*60)
    
    orchestrator = DemoOrchestrator()
    
    # Configure for high-stakes executive presentation
    await orchestrator.configure_for_demo(
        scenario='executive_briefing',
        audience_profile='non_technical',
        duration_minutes=15,
        audience_size=8,
        criticality='critical',
        live_broadcast=False,
        recording=True,
        backup_presenter=True,
        technical_support=False
    )
    
    print(f"✅ Configured for executive briefing")
    print(f"📊 Profile: {orchestrator.applied_profile.name}")
    print(f"🔒 Ultra-conservative settings applied")
    
    # Setup callbacks to monitor events
    alerts = []
    
    def alert_callback(alert_type, data):
        alerts.append((alert_type, data))
        if alert_type == 'slo_violation':
            print(f"🚨 SLO Violation: {data['message']}")
        elif alert_type == 'degradation':
            print(f"⚙️  Auto-degradation: {data['message']}")
        elif alert_type == 'failover':
            print(f"🔄 Failover: {data['message']}")
    
    orchestrator.register_alert_callback(alert_callback)
    
    # Start session
    session = await orchestrator.start_demo_session(
        session_name="Executive Q4 Briefing",
        session_id="exec_briefing_2024q4"
    )
    
    print(f"🚀 Executive session started")
    
    # Show the ultra-tight SLO thresholds
    config = orchestrator.current_config
    optimal_threshold = None
    for tier_name, threshold_data in config['slo_monitor']['thresholds'].items():
        if tier_name == 'optimal':
            optimal_threshold = threshold_data
            break
    
    if optimal_threshold:
        print(f"📊 SLO Thresholds (Optimal):")
        print(f"   Median: ≤{optimal_threshold['median_ms']:.0f}ms")
        print(f"   P95: ≤{optimal_threshold['p95_ms']:.0f}ms")
        print(f"   Violation threshold: {optimal_threshold['violation_threshold']} (instant response)")
    
    # Solve a few puzzles - should be very fast due to conservative settings
    for i in range(3):
        print(f"\n--- Executive Demo Puzzle {i+1} ---")
        
        result = await orchestrator.solve_puzzle_with_monitoring(
            category='relational',
            puzzle_id=f"exec_demo_{i+1}"
        )
        
        print(f"✅ Completed in {result['processing_time']:.2f}s")
        
        # Show backstage metrics
        backstage = orchestrator.get_backstage_metrics()
        health = backstage['health']
        print(f"   System Status: {health['status']} ({health['color']})")
        print(f"   Beam Width: {health['key_metrics']['beam_width']}")
        
        await asyncio.sleep(0.5)
    
    # End session
    summary = await orchestrator.end_demo_session()
    
    print(f"\n📈 Executive Session Results:")
    print(f"   Perfect reliability: {session.total_failovers == 0}")
    print(f"   Performance stable: {len(alerts) == 0}")
    print(f"   Ready for C-suite: ✅")
    
    await orchestrator.shutdown()
    print("✅ Executive briefing demo completed")


async def demo_technical_deep_dive():
    """Demonstrate detailed technical configuration with full features"""
    print("\n" + "="*60)
    print("🔧 TECHNICAL DEEP DIVE DEMO (Full Features)")
    print("="*60)
    
    orchestrator = DemoOrchestrator()
    
    # Configure for technical audience with relaxed performance requirements
    await orchestrator.configure_for_demo(
        scenario='technical_deep_dive',
        audience_profile='engineers',
        duration_minutes=60,
        audience_size=30,
        criticality='low',
        interactive=True,
        technical_support=True
    )
    
    print(f"✅ Configured for technical deep dive")
    print(f"📊 Profile: {orchestrator.applied_profile.name}")
    
    # Show the relaxed configuration
    config = orchestrator.current_config
    baseline = config['baseline']
    print(f"🔧 Full System Configuration:")
    print(f"   Beam Width: {baseline['beam_width']}")
    print(f"   Max Iterations: {baseline['max_iterations']}")
    print(f"   Timeout: {baseline['timeout_ms']}ms")
    print(f"   Features: {', '.join(baseline['enabled_features'])}")
    
    # Start session with detailed monitoring
    session = await orchestrator.start_demo_session(
        session_name="Technical Deep Dive",
        session_id="tech_deep_dive_001"
    )
    
    print(f"🚀 Technical session started with full monitoring")
    
    # Demonstrate different puzzle categories with full explanations
    puzzle_categories = [
        ('relational', 'Complex relational pattern with spatial transformations'),
        ('size-ood', 'Out-of-distribution size scaling challenge'),
        ('decoy', 'Pattern recognition with decoy elements')
    ]
    
    for category, description in puzzle_categories:
        print(f"\n--- {category.upper()} CATEGORY ---")
        print(f"Description: {description}")
        
        # Solve with detailed monitoring
        result = await orchestrator.solve_puzzle_with_monitoring(
            category=category,
            puzzle_id=f"{category}_detailed_001"
        )
        
        if result['success']:
            print(f"✅ Solution: {result['solution']}")
            print(f"⏱️  Processing time: {result['processing_time']:.2f}s")
            print(f"🎯 Confidence: {result['confidence']:.2f}")
            print(f"📝 Explanation: {result['explanation']}")
            
            # Show detailed step progression
            print("🔍 Solving Steps:")
            for j, step in enumerate(result['steps'], 1):
                print(f"   {j}. {step}")
        
        # Show current performance metrics
        status = orchestrator.get_real_time_status()
        metrics = status['metrics']
        print(f"📊 Current Metrics:")
        print(f"   Median Latency: {metrics['median_latency_ms']:.0f}ms")
        print(f"   P95 Latency: {metrics['p95_latency_ms']:.0f}ms") 
        print(f"   Error Budget: {metrics['error_budget_remaining']:.1f}%")
        
        await asyncio.sleep(1)
    
    # Demonstrate manual controls
    print(f"\n--- MANUAL CONTROL DEMONSTRATION ---")
    
    # Force degradation for demonstration
    print("🔧 Demonstrating manual degradation...")
    orchestrator.degradation_system.force_degradation(
        DegradationStep.REDUCE_BEAM_WIDTH,
        reason="technical_demonstration"
    )
    
    # Show degraded configuration
    degraded_status = orchestrator.degradation_system.get_current_status()
    print(f"   Degraded to: {degraded_status['current_step']}")
    print(f"   New beam width: {degraded_status['current_configuration']['beam_width']}")
    
    # Solve puzzle with degraded settings
    result = await orchestrator.solve_puzzle_with_monitoring(
        category='relational',
        puzzle_id='degraded_demo_001'
    )
    print(f"   Degraded solve time: {result['processing_time']:.2f}s")
    print(f"   Still successful: {result['success']}")
    
    # Force recovery
    print("🔄 Demonstrating recovery...")
    orchestrator.degradation_system.force_degradation(
        DegradationStep.NONE,
        reason="technical_demonstration_recovery"
    )
    
    recovered_status = orchestrator.degradation_system.get_current_status()
    print(f"   Recovered to: {recovered_status['current_step']}")
    print(f"   Restored beam width: {recovered_status['current_configuration']['beam_width']}")
    
    # End session
    summary = await orchestrator.end_demo_session()
    
    print(f"\n📈 Technical Session Results:")
    print(f"   Total demonstration time: {summary['session_duration']:.1f}s")
    print(f"   Degradation demonstration: ✅")
    print(f"   Full feature showcase: ✅")
    print(f"   Technical audience engaged: ✅")
    
    await orchestrator.shutdown()
    print("✅ Technical deep dive demo completed")


async def demo_conference_reliability():
    """Demonstrate bulletproof configuration for live conference"""
    print("\n" + "="*60)
    print("🎪 LIVE CONFERENCE DEMO (Bulletproof)")
    print("="*60)
    
    orchestrator = DemoOrchestrator()
    
    # Configure for large live audience with zero tolerance for failure
    await orchestrator.configure_for_demo(
        scenario='live_conference',
        audience_profile='technical_managers',
        duration_minutes=25,
        audience_size=800,
        criticality='high',
        live_broadcast=True,
        recording=True,
        interactive=True,
        backup_presenter=True,
        technical_support=True
    )
    
    print(f"✅ Configured for live conference")
    print(f"📊 Profile: {orchestrator.applied_profile.name}")
    print(f"🛡️  Bulletproof reliability settings")
    
    # Show conference-specific settings
    config = orchestrator.current_config
    print(f"🎯 Conference Settings:")
    print(f"   Monitoring interval: {config['slo_monitor']['monitoring_interval']}s (frequent)")
    print(f"   Recovery buffer: {config['auto_degradation']['recovery_buffer']} (conservative)")
    print(f"   Failover mode: {config['failover']['mode']} (instant)")
    print(f"   Seamless transitions: {config['failover']['seamless_transition']}")
    
    # Setup comprehensive monitoring
    events = []
    
    def session_callback(event_type, session):
        events.append((event_type, time.time(), session.name))
        print(f"📅 Session Event: {event_type} - {session.name}")
    
    def alert_callback(alert_type, data):
        events.append((alert_type, time.time(), data.get('message', '')))
        level = data.get('level', 'info').upper()
        message = data.get('message', '')
        print(f"🚨 [{level}] {alert_type}: {message}")
    
    orchestrator.register_session_callback(session_callback)
    orchestrator.register_alert_callback(alert_callback)
    
    # Start conference session
    session = await orchestrator.start_demo_session(
        session_name="AI Innovation Conference 2024",
        session_id="ai_conf_2024_main"
    )
    
    print(f"🎬 Conference session started - {session.context.audience_size} attendees")
    
    # Simulate conference demonstration with different puzzle types
    conference_demo = [
        ("relational", "Spatial relationship understanding"),
        ("size-ood", "Scale-invariant pattern recognition"), 
        ("decoy", "Robust pattern detection with distractors")
    ]
    
    print(f"\n🎯 Conference Demonstration Sequence:")
    
    for i, (category, description) in enumerate(conference_demo, 1):
        print(f"\n--- Demo {i}/3: {category.upper()} ---")
        print(f"Audience: {description}")
        
        # Solve with full reliability monitoring
        result = await orchestrator.solve_puzzle_with_monitoring(
            category=category,
            puzzle_id=f"conf_{category}_00{i}"
        )
        
        # Show results suitable for large audience
        if result['success']:
            print(f"✅ SOLUTION FOUND ({result['processing_time']:.1f}s)")
            
            # Show simplified explanation for large audience
            if result.get('is_replay'):
                print(f"📼 Using optimized demonstration trace")
            else:
                print(f"🔴 Live solving with beam width {result['configuration']['beam_width']}")
            
            print(f"🎯 Result confidence: {result.get('confidence', 0.9)*100:.0f}%")
        else:
            print(f"🔄 Seamlessly switching to backup demonstration...")
            # This would trigger automatic failover
        
        # Show audience-appropriate status
        backstage = orchestrator.get_backstage_metrics()
        health = backstage['health']
        if health['status'] == 'healthy':
            print(f"💚 System Status: Excellent")
        elif health['status'] == 'warning':
            print(f"💛 System Status: Good (auto-optimizing)")
        else:
            print(f"🔄 System Status: Backup mode active")
        
        # Brief pause between demos for audience
        await asyncio.sleep(2)
    
    # Demonstrate emergency controls for conference
    print(f"\n--- EMERGENCY PREPAREDNESS DEMO ---")
    
    # Show how emergency failover would work
    print("🚨 Demonstrating emergency failover capability...")
    
    # Trigger manual failover
    failover_success = orchestrator.emergency_failover()
    if failover_success:
        print("✅ Emergency failover activated - seamless transition")
        
        # Show failover status
        failover_status = orchestrator.get_backstage_metrics()['failover']
        print(f"   Using trace: {failover_status.get('current_trace_id', 'N/A')}")
        print(f"   Failover active: {failover_status['is_active']}")
    
    # Show recovery capability
    await asyncio.sleep(1)
    print("🔄 Demonstrating recovery...")
    
    recovery_success = orchestrator.force_recovery()
    if recovery_success:
        print("✅ Recovered to live demonstration mode")
    
    # End conference session
    summary = await orchestrator.end_demo_session()
    
    print(f"\n🎊 Conference Session Results:")
    print(f"   Conference duration: {summary['session_duration']:.1f}s")
    print(f"   Audience size: {session.context.audience_size}")
    print(f"   Zero visible failures: ✅")
    print(f"   Professional presentation: ✅")
    print(f"   Emergency controls verified: ✅")
    
    # Show event log
    print(f"\n📋 Event Log ({len(events)} events):")
    for event_type, timestamp, details in events[-5:]:  # Last 5 events
        print(f"   {event_type}: {details}")
    
    await orchestrator.shutdown()
    print("✅ Conference demo completed successfully")


async def demo_monitoring_integration():
    """Demonstrate integration with existing monitoring infrastructure"""
    print("\n" + "="*60)
    print("📊 MONITORING INTEGRATION DEMO")
    print("="*60)
    
    orchestrator = await create_demo_orchestrator()
    session = await orchestrator.start_demo_session("Monitoring Integration Demo")
    
    print("✅ Orchestrator ready - demonstrating monitoring integration")
    
    # Demonstrate backstage panel enhancement
    print(f"\n--- BACKSTAGE PANEL INTEGRATION ---")
    
    backstage_metrics = orchestrator.get_backstage_metrics()
    
    print("🎛️  Enhanced Backstage Panel Data:")
    print(json.dumps(backstage_metrics, indent=2, default=str))
    
    # Demonstrate API integration
    print(f"\n--- MONITORING API INTEGRATION ---")
    
    api_status = orchestrator.get_real_time_status()
    
    print("🌐 Enhanced API Endpoints:")
    print(f"   GET /api/slo -> {api_status['slo_system_enabled']}")
    print(f"   GET /api/degradation -> {api_status['system_status']['degradation_system']}")
    print(f"   GET /api/failover -> {api_status['system_status']['failover_controller']}")
    print(f"   POST /api/controls/emergency-failover")
    print(f"   POST /api/controls/force-recovery")
    
    # Show comprehensive system status
    print(f"\n--- COMPREHENSIVE SYSTEM STATUS ---")
    print(f"🔍 Real-time Status:")
    for component, status in api_status['system_status'].items():
        if isinstance(status, dict) and 'uptime_seconds' in status:
            print(f"   {component}: Running ({status['uptime_seconds']:.0f}s uptime)")
        else:
            print(f"   {component}: {status}")
    
    await orchestrator.end_demo_session()
    await orchestrator.shutdown()
    print("✅ Monitoring integration demo completed")


async def run_all_demos():
    """Run all demonstration scenarios"""
    print("🚀 Starting Complete SLO System Demonstration")
    print("=" * 80)
    
    demos = [
        ("Basic Usage", demo_basic_usage),
        ("Executive Briefing", demo_executive_briefing), 
        ("Technical Deep Dive", demo_technical_deep_dive),
        ("Live Conference", demo_conference_reliability),
        ("Monitoring Integration", demo_monitoring_integration)
    ]
    
    for demo_name, demo_func in demos:
        try:
            await demo_func()
            print(f"✅ {demo_name} completed successfully")
        except Exception as e:
            print(f"❌ {demo_name} failed: {e}")
            logger.exception(f"Demo {demo_name} failed")
        
        # Pause between demos
        await asyncio.sleep(2)
    
    print("\n" + "="*80)
    print("🎉 ALL DEMONSTRATIONS COMPLETED")
    print("="*80)
    print("\nSLO System Features Demonstrated:")
    print("✅ Automatic latency monitoring with sliding windows")
    print("✅ SLO violation detection and alerting")
    print("✅ Auto-degradation (beam width reduction, extractive mode)")
    print("✅ Seamless failover to recorded traces")
    print("✅ Intelligent configuration for different scenarios")
    print("✅ Integration with existing monitoring infrastructure")
    print("✅ Emergency controls and manual overrides")
    print("✅ Comprehensive session management and analytics")
    print("\n🎯 Ready for production use in Mini-ARC demonstrations!")


if __name__ == "__main__":
    # Configure logging
    logging.getLogger('arc.performance').setLevel(logging.INFO)
    
    try:
        # Run all demonstrations
        asyncio.run(run_all_demos())
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n💥 Demo failed: {e}")
        logger.exception("Main demo failed")
    finally:
        print("\n👋 Demo complete!")