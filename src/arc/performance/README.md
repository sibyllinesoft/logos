# Mini-ARC SLO Performance System

A comprehensive latency SLO system with auto-degradation and failover capabilities designed to ensure professional demonstration performance for Mini-ARC.

## 🎯 Overview

This system implements a complete Service Level Objective (SLO) monitoring solution that:

- **Monitors latency in real-time** with sliding window calculations
- **Automatically degrades performance** when SLOs are violated (reduces beam width, enables extractive-only mode)
- **Seamlessly fails over** to pre-recorded high-quality traces when live performance fails
- **Integrates with existing monitoring** infrastructure (backstage panel, monitoring API)
- **Provides intelligent configuration** for different demo scenarios (executive briefings, technical deep dives, live conferences)

## 🏗️ Architecture

```
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Demo Orchestrator  │    │  SLO Monitor     │    │ Latency Tracker │
│  (Main Interface)   │◄──►│  (Violations)    │◄──►│ (Measurements)  │
└─────────────────────┘    └──────────────────┘    └─────────────────┘
           │                           │                        │
           ▼                           ▼                        ▼
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Auto-Degradation    │    │ Failover         │    │ Configuration   │
│ (Beam Width etc)    │    │ (Recorded Traces)│    │ (Demo Profiles) │
└─────────────────────┘    └──────────────────┘    └─────────────────┘
           │                           │                        │
           └───────────────────────────┼────────────────────────┘
                                      ▼
                          ┌─────────────────────┐
                          │ Existing Monitoring │
                          │ (API & Backstage)   │
                          └─────────────────────┘
```

## ⚡ Quick Start

### Basic Usage

```python
from src.arc.performance import create_demo_orchestrator

# Create and configure orchestrator for a customer demo
orchestrator = await create_demo_orchestrator(
    scenario='customer_demo',
    audience_profile='technical_managers', 
    duration_minutes=45,
    audience_size=50,
    criticality='medium'
)

# Start demo session
session = await orchestrator.start_demo_session(
    session_name="Q4 Customer Demo",
    session_id="demo_2024_q4_001"
)

# Solve puzzles with automatic monitoring and degradation
result = await orchestrator.solve_puzzle_with_monitoring(
    category="relational",
    puzzle_id="rel_001"
)

print(f"Solution: {result['success']}")
print(f"Performance tier: {orchestrator.get_real_time_status()['metrics']['slo_tier']}")

# End session and get summary
summary = await orchestrator.end_demo_session()
print(f"Session completed - {summary['performance_summary']}")
```

### Advanced Configuration

```python
from src.arc.performance.demo_orchestrator import DemoOrchestrator
from src.arc.performance.demo_config import DemoContext, DemoScenario, AudienceProfile

# Manual orchestrator setup
orchestrator = DemoOrchestrator(
    traces_directory="./demo_traces",
    config_directory="./demo_configs"
)

# Configure for high-stakes executive briefing
await orchestrator.configure_for_demo(
    scenario='executive_briefing',
    audience_profile='non_technical',
    duration_minutes=20,
    audience_size=15,
    criticality='critical',
    live_broadcast=True,
    recording=True,
    technical_support=False
)

# Start session with monitoring callbacks
def on_alert(alert_type, data):
    if alert_type == 'slo_violation':
        print(f"⚠️  SLO violation: {data['message']}")

orchestrator.register_alert_callback(on_alert)
```

## 🔧 Core Components

### 1. Latency Tracker (`latency_tracker.py`)

Real-time latency measurement with sliding window calculations:

```python
from src.arc.performance.latency_tracker import LatencyTracker, MetricType, LatencyMeasurer

tracker = LatencyTracker(window_sizes=[60, 300, 900])  # 1m, 5m, 15m windows

# Manual latency recording
tracker.record_latency(
    duration_ms=1500,
    metric_type=MetricType.SOLVER_TOTAL,
    attempt_id="attempt_001",
    context={'category': 'relational', 'puzzle_id': 'rel_001'}
)

# Context manager for automatic measurement
with LatencyMeasurer(tracker, MetricType.SOLVER_TOTAL, "attempt_002"):
    # Your code here
    time.sleep(1.2)  # Will record 1200ms

# Get current metrics
metrics = tracker.get_current_metrics(window_size=60)
print(f"P95 latency: {metrics.p95_ms}ms")
```

### 2. SLO Monitor (`slo_monitor.py`)

Comprehensive SLO violation detection and management:

```python
from src.arc.performance.slo_monitor import SLOMonitor, SLOThreshold, PerformanceTier

# Define custom SLO thresholds
thresholds = {
    PerformanceTier.OPTIMAL: SLOThreshold(
        name="optimal",
        median_ms=1500,  # ≤1.5s median
        p95_ms=3000,     # ≤3s p95
        window_size=60,
        violation_threshold=2,
        recovery_threshold=3
    ),
    # ... more tiers
}

monitor = SLOMonitor(latency_tracker, thresholds)

# Register callbacks
def on_violation(violation):
    print(f"SLO violation: {violation.violation_type} {violation.measured_value}ms")

def on_tier_change(old_tier, new_tier):
    print(f"Performance tier: {old_tier.value} → {new_tier.value}")

monitor.register_violation_callback(on_violation)
monitor.register_tier_change_callback(on_tier_change)
```

### 3. Auto-Degradation System (`auto_degradation.py`)

Intelligent performance degradation with automatic recovery:

```python
from src.arc.performance.auto_degradation import AutoDegradationSystem, DegradationStep

degradation = AutoDegradationSystem(slo_monitor, latency_tracker)

# Check current status
status = degradation.get_current_status()
print(f"Current step: {status['current_step']}")
print(f"Beam width: {status['current_configuration']['beam_width']}")

# Manual degradation control
success = degradation.force_degradation(
    DegradationStep.REDUCE_BEAM_WIDTH, 
    reason="manual_intervention"
)

# Recovery
success = degradation.force_degradation(
    DegradationStep.NONE,  # Return to baseline
    reason="performance_improved"
)
```

### 4. Failover Controller (`failover_controller.py`)

Seamless transition to pre-recorded demonstrations:

```python
from src.arc.performance.failover_controller import FailoverController, TraceRepository

# Setup trace repository
repo = TraceRepository("./traces")
controller = FailoverController(repo, slo_monitor, degradation_system)

# Manual failover
success = controller.trigger_failover(
    reason=FailoverReason.PERFORMANCE_DEGRADATION,
    context={'trigger': 'manual'},
    category='relational',
    puzzle_id='rel_001'
)

# Execute recorded trace
if controller.current_trace:
    result = await controller.execute_trace_playback(
        trace=controller.current_trace,
        step_callback=lambda step, elapsed: print(f"Step: {step}"),
        maintain_timing=True
    )
```

## 🎭 Demo Configuration Profiles

The system includes pre-built configuration profiles for different scenarios:

### Executive Conservative
- **Ultra-tight SLOs** (≤0.8s median, ≤1.5s p95)
- **Immediate degradation** on any violation
- **Instant failover** with highest quality traces
- **Minimal beam width** (2-3) for reliability

```python
# Automatically selected for:
scenario='executive_briefing'
criticality='critical'
live_broadcast=True
```

### Technical Detailed  
- **Relaxed SLOs** (≤2s median, ≤4s p95) 
- **Later degradation triggers** for full capability demonstration
- **Gradual failover** acceptable for technical audience
- **Full baseline features** enabled

```python
# Automatically selected for:
scenario='technical_deep_dive'
audience_profile='engineers'
```

### Conference Bulletproof
- **Zero-failure configuration** for large live audiences
- **Conservative SLOs** with instant degradation
- **Seamless transitions** to maintain professional appearance
- **High-quality traces** with realistic timing

```python
# Automatically selected for:
scenario='live_conference'
audience_size=500
live_broadcast=True
```

### Customer Balanced
- **Professional balance** of performance and capability
- **Standard SLOs** (≤1.5s median, ≤3s p95)
- **Gradual degradation** to show full system first
- **Quality explanations** maintained when possible

```python
# Default for:
scenario='customer_demo'
audience_profile='technical_managers'
```

## 📊 Integration with Existing Monitoring

### Enhanced Monitoring API

The system extends the existing monitoring API with SLO-aware endpoints:

```javascript
// New SLO-enhanced endpoints
GET /api/slo              // SLO monitoring status
GET /api/degradation      // Auto-degradation status  
GET /api/failover         // Failover status
GET /api/emergency        // Emergency status
GET /api/enhanced-status  // Comprehensive status

// Control endpoints
POST /api/controls/emergency-failover  // Trigger emergency failover
POST /api/controls/force-recovery      // Force system recovery

// Enhanced legacy endpoints (backward compatible)
GET /api/dominance        // Now includes SLO context
GET /api/performance      // Now includes degradation info
GET /api/alerts           // Now includes SLO violations
```

### Backstage Panel Enhancements

The backstage panel now shows:

- **Performance tier status** (optimal/good/acceptable/critical)
- **SLO violation alerts** with severity and context
- **Auto-degradation status** (beam width, extractive mode, etc.)
- **Failover status** (active trace, time in failover)
- **Error budget remaining** and historical violations
- **Emergency controls** (F1 for emergency failover)

```javascript
// Enhanced backstage panel data structure
{
  "dominance": {
    "value": 0,  // 0 = no violations, 1 = SLO violations detected
    "slo_context": {
      "tier": "optimal",
      "error_budget": 95.2,
      "performance_stable": true
    }
  },
  "performance": {
    "p95Latency": 1850,
    "slo_tier": "good", 
    "degradation_step": "reduce_beam_width",
    "beam_width": 3,
    "auto_degradation_active": true
  },
  "health": {
    "status": "warning",
    "color": "#ffaa00",
    "recommended_action": "System degraded (reduce_beam_width) - monitoring performance"
  }
}
```

## 🚨 Emergency Procedures

### Emergency Failover (F1 Key)
- **Instantly switches** to pre-recorded high-quality traces
- **Maintains identical user experience** 
- **Logs failover event** for post-demo analysis
- **Continues monitoring** for recovery opportunities

### Force Recovery 
- **Immediately restores** baseline configuration
- **Clears all degradation** settings
- **Exits failover mode** back to live solving
- **Resets SLO monitoring** state

### Alert Escalation
1. **SLO Violation** → Auto-degradation triggered
2. **Continued Violations** → Further degradation steps
3. **Critical Performance** → Emergency failover activated
4. **System Errors** → Immediate failover with logging

## 🧪 Testing and Development

### Creating Test Traces

```python
from src.arc.performance.failover_controller import RecordedTrace

# Create high-quality demonstration trace
trace = RecordedTrace(
    id="test_trace_001",
    category="relational",
    puzzle_id="rel_001", 
    solution_steps=[
        "Analyzing relational pattern...",
        "Identifying spatial relationships...",
        "Applying transformation rules...",
        "Solution validated!"
    ],
    timing_data=[800, 1200, 900, 400],  # Milliseconds per step
    solution=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    confidence=0.95,
    explanation="High-quality recorded demonstration",
    quality_score=0.98
)

# Add to repository
repository = TraceRepository("./traces") 
repository.add_trace(trace)
```

### Development Mode Configuration

```python
# Use aggressive settings for development/testing
await orchestrator.configure_for_demo(
    scenario='internal_testing',
    audience_profile='engineers',
    duration_minutes=60,
    audience_size=5,
    criticality='low'
)

# This enables:
# - Very relaxed SLOs (≤5s median, ≤10s p95)
# - Late degradation triggers
# - Failover disabled
# - Maximum beam width and features
# - Verbose debugging
```

## 📈 Monitoring and Analytics

### Real-Time Metrics

```python
# Get comprehensive status
status = orchestrator.get_real_time_status()

print("System Status:")
print(f"  Performance Tier: {status['metrics']['slo_tier']}")
print(f"  SLO Violations: {status['metrics']['slo_violations_count']}")
print(f"  Error Budget: {status['metrics']['error_budget_remaining']:.1f}%")
print(f"  Degradation: {status['metrics']['degradation_step']}")
print(f"  Failover Active: {status['metrics']['is_failed_over']}")

# Session metrics
session_info = status['orchestrator']['session_info']
if session_info:
    print(f"  Session: {session_info['name']}")
    print(f"  Duration: {session_info['duration']:.1f}s")
    print(f"  Success Rate: {session_info['success_rate']:.1f}%")
```

### Historical Analysis

```python
# Get session summary after completion
summary = await orchestrator.end_demo_session()

print("Demo Session Summary:")
print(f"  Total Duration: {summary['session_duration']:.1f}s")
print(f"  SLO Violations: {summary['performance_summary']['total_slo_violations']}")
print(f"  Degradations: {summary['performance_summary']['total_degradations']}")
print(f"  Failovers: {summary['performance_summary']['total_failovers']}")
print(f"  Time Degraded: {summary['performance_summary']['time_degraded_percent']:.1f}%")

# Recommendations for improvement
for rec in summary['recommendations']:
    print(f"  💡 {rec}")
```

### Export and Reporting

```python
# Export comprehensive metrics
# Via API: GET /api/export
# Includes:
# - All latency measurements
# - SLO violation history  
# - Degradation events
# - Failover events
# - Session performance data
# - System configuration snapshots
```

## 🔧 Configuration Examples

### High-Stakes Investor Presentation

```python
await orchestrator.configure_for_demo(
    scenario='investor_presentation',
    audience_profile='investors', 
    duration_minutes=15,
    audience_size=8,
    criticality='critical',
    live_broadcast=False,
    recording=True,
    backup_presenter=True,
    technical_support=False
)
```

**Result**: Ultra-conservative configuration with instant failover, minimal beam width, highest quality traces, silent monitoring.

### Large Technical Conference

```python
await orchestrator.configure_for_demo(
    scenario='live_conference',
    audience_profile='engineers',
    duration_minutes=30, 
    audience_size=1200,
    criticality='high',
    live_broadcast=True,
    recording=True,
    interactive=True,
    backup_presenter=True,
    technical_support=True
)
```

**Result**: Bulletproof configuration with seamless transitions, professional reliability, detailed backstage monitoring.

### Internal R&D Showcase

```python
await orchestrator.configure_for_demo(
    scenario='research_showcase',
    audience_profile='researchers',
    duration_minutes=45,
    audience_size=25,
    criticality='medium',
    interactive=True,
    technical_support=True
)
```

**Result**: Balanced configuration showing full capability with graceful degradation, detailed explanations maintained.

## 🛠️ Customization

### Custom SLO Thresholds

```python
from src.arc.performance.slo_monitor import SLOThreshold

custom_threshold = SLOThreshold(
    name="custom_strict",
    median_ms=500,   # Very strict 500ms median
    p95_ms=1000,     # 1s p95 max
    window_size=30,  # Short 30s window
    violation_threshold=1,  # Immediate response
    recovery_threshold=5    # Conservative recovery
)

# Apply to profile
custom_profile = PerformanceProfile(
    name="Custom Strict",
    description="Custom ultra-strict configuration",
    slo_thresholds={PerformanceTier.OPTIMAL: custom_threshold}
)

config_manager.save_custom_profile(custom_profile)
```

### Custom Degradation Steps

```python
from src.arc.performance.auto_degradation import DegradationConfig

custom_degradation = DegradationConfig(
    step=DegradationStep.REDUCE_BEAM_WIDTH,
    trigger_tier=PerformanceTier.GOOD,
    beam_width=1,      # Very aggressive
    max_iterations=3,  # Minimal iterations
    timeout_ms=5000,   # Short timeout
    description="Ultra-aggressive optimization",
    recovery_delay=30.0
)
```

### Custom Trace Creation

```python
# Record your own demonstration traces
trace = RecordedTrace(
    id="custom_demo_trace",
    category="custom",
    puzzle_id="custom_001",
    solution_steps=[
        "Custom step 1...",
        "Custom step 2...", 
        "Custom solution found!"
    ],
    timing_data=[1000, 1500, 800],
    solution=[[0, 1], [1, 0]],  # Your solution
    confidence=0.95,
    explanation="Custom demonstration trace",
    quality_score=0.97,
    metadata={
        "created_by": "your_name",
        "demo_context": "custom_scenario",
        "validation_notes": "tested_in_production"
    }
)
```

## 🎯 Best Practices

### Pre-Demo Preparation

1. **Configure 10 minutes early** to allow system warm-up
2. **Test failover traces** for your specific puzzle categories  
3. **Set appropriate criticality** based on audience and stakes
4. **Verify backstage panel** connectivity and alerts
5. **Have emergency procedures** clearly documented

### During Demo

1. **Monitor dominance counter** (should stay 0)
2. **Watch performance tier** in real-time
3. **Be ready for F1 emergency failover** if needed
4. **Trust auto-degradation** - it's designed to be invisible
5. **Note any alerts** for post-demo analysis

### Post-Demo Analysis

1. **Export session data** for analysis
2. **Review degradation events** and their triggers
3. **Analyze SLO violation patterns**
4. **Update traces** based on observed performance
5. **Adjust configuration** for similar future demos

---

## 🤝 Contributing

To extend the SLO system:

1. **Add new metrics**: Extend `MetricType` enum and measurement points
2. **Create degradation steps**: Define new `DegradationStep` configurations  
3. **Build custom profiles**: Create scenario-specific `PerformanceProfile`s
4. **Enhance monitoring**: Add new backstage panel visualizations
5. **Improve traces**: Record high-quality demonstration sequences

## 📚 API Reference

See individual module documentation:

- [`latency_tracker.py`](./latency_tracker.py) - Real-time latency measurement
- [`slo_monitor.py`](./slo_monitor.py) - SLO violation detection  
- [`auto_degradation.py`](./auto_degradation.py) - Performance degradation system
- [`failover_controller.py`](./failover_controller.py) - Recorded trace playback
- [`demo_config.py`](./demo_config.py) - Configuration management
- [`demo_orchestrator.py`](./demo_orchestrator.py) - Main orchestration interface

---

**Ready for flawless demonstrations!** 🎪

This SLO system ensures your Mini-ARC demos maintain professional quality regardless of performance conditions, with automatic degradation and seamless failover that keeps your audience engaged and confident in the technology.