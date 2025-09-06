#!/usr/bin/env python3
"""
PS-Hard Real-Time Status Dashboard
Shows live statistics from the running PS-Hard daemon
"""

import json
import time
import os
from datetime import datetime, timedelta
from pathlib import Path
import sys

def clear_screen():
    """Clear the terminal screen"""
    os.system('clear' if os.name == 'posix' else 'cls')

def format_duration(seconds):
    """Format seconds into readable duration"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes}m"

def get_latest_metrics():
    """Get the latest monitoring data"""
    latest_file = Path("artifacts/production/monitoring/monitoring_latest.json")
    
    if not latest_file.exists():
        return None
    
    try:
        with open(latest_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        return {"error": str(e)}

def check_daemon_status():
    """Check if the PS-Hard daemon is running"""
    import subprocess
    try:
        result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
        return 'run_ps_hard_daemon.py' in result.stdout
    except:
        return False

def display_dashboard():
    """Display the live dashboard"""
    daemon_running = check_daemon_status()
    data = get_latest_metrics()
    
    clear_screen()
    
    print("=" * 80)
    print("🚀 PS-HARD v1 LIVE PRODUCTION DASHBOARD")
    print("=" * 80)
    
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"📅 Current Time: {now}")
    
    # Daemon status
    if daemon_running:
        print("🟢 Daemon Status: RUNNING")
    else:
        print("🔴 Daemon Status: NOT RUNNING")
        print("   Use: python3 operations/production/run_ps_hard_daemon.py --duration 24 --interval 5 --daemon")
        return
    
    if not data or "error" in data:
        print("⚠️  No monitoring data available yet")
        if data and "error" in data:
            print(f"   Error: {data['error']}")
        return
    
    # Runtime information
    print(f"\n⏰ RUNTIME STATUS:")
    elapsed_hours = data.get("monitoring_duration_hours", 0)
    remaining_hours = data.get("remaining_hours", 0)
    total_hours = elapsed_hours + remaining_hours
    progress_pct = (elapsed_hours / total_hours) * 100 if total_hours > 0 else 0
    
    print(f"   Elapsed: {format_duration(elapsed_hours * 3600)} ({progress_pct:.1f}%)")
    print(f"   Remaining: {format_duration(remaining_hours * 3600)}")
    print(f"   Cycle: {data.get('cycle_number', 0)}")
    
    # Progress bar
    bar_length = 50
    filled_length = int(bar_length * progress_pct / 100)
    bar = '█' * filled_length + '░' * (bar_length - filled_length)
    print(f"   Progress: [{bar}] {progress_pct:.1f}%")
    
    # Performance metrics
    metrics = data.get("system_metrics", {}).get("performance_metrics", {})
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"   LCB Improvement: {metrics.get('lcb_improvement', 0):.3f} (Target: ≥0.050)")
    print(f"   P95 Latency: {metrics.get('p95_latency_ms', 0):.0f}ms (Target: ≤1000ms)")
    print(f"   Success Rate: {metrics.get('success_rate', 0):.3f} ({metrics.get('success_rate', 0)*100:.1f}%)")
    print(f"   ECE: {metrics.get('ece', 0):.4f} (Target: ≤0.030)")
    
    # Struggle metrics
    struggle = data.get("system_metrics", {}).get("struggle_metrics", {})
    print(f"\n⚡ STRUGGLE METRICS:")
    print(f"   DNMR Rate: {struggle.get('dnmr_rate', 0):.4f} (Target: ≤0.010)")
    print(f"   RIH Rate: {struggle.get('rih_rate', 0):.3f} (Target: ≤0.100)")
    print(f"   DCR Rate: {struggle.get('dcr_rate', 0):.3f} (Target: ≤0.050)")
    print(f"   Episodes: {struggle.get('episode_count', 0)}")
    
    # System metrics
    epsilon = data.get("system_metrics", {}).get("epsilon_metrics", {})
    print(f"\n🎯 SYSTEM METRICS:")
    print(f"   Current ε: {epsilon.get('current_epsilon', 0)}")
    print(f"   Mixing Effectiveness: {epsilon.get('mixing_effectiveness', 0):.3f}")
    print(f"   Stability Score: {epsilon.get('stability_score', 0):.3f}")
    
    # Quality gates status
    quality = data.get("quality_status", {})
    gates_passed = len(quality.get("gates_passed", []))
    gates_total = len(quality.get("gates_evaluated", []))
    overall_status = quality.get("overall_status", "UNKNOWN")
    
    print(f"\n🛡️  QUALITY GATES:")
    if overall_status == "PASSED":
        print(f"   Status: ✅ ALL PASSED ({gates_passed}/{gates_total})")
    else:
        print(f"   Status: ❌ FAILED ({gates_passed}/{gates_total})")
        failed_gates = quality.get("gates_failed", [])
        print(f"   Failed: {', '.join(failed_gates)}")
    
    # Health status
    overall_health = data.get("overall_health", "UNKNOWN")
    violations = data.get("violations_count", 0)
    alerts = data.get("alerts_count", 0)
    
    print(f"\n🏥 SYSTEM HEALTH:")
    if overall_health == "HEALTHY":
        print(f"   Status: 🟢 HEALTHY")
    else:
        print(f"   Status: 🟡 {overall_health}")
    print(f"   Violations: {violations}")
    print(f"   Alerts: {alerts}")
    
    # Data timestamp
    data_time = datetime.fromtimestamp(data.get("timestamp", time.time()))
    data_age = time.time() - data.get("timestamp", time.time())
    print(f"\n📡 DATA STATUS:")
    print(f"   Last Update: {data_time.strftime('%H:%M:%S')}")
    print(f"   Data Age: {data_age:.0f}s")
    
    # Next update info
    print(f"\n🔄 MONITORING:")
    print(f"   Interval: 5 minutes")
    print(f"   Next Cycle: ~{5 - (data_age / 60):.0f} minutes")
    
    print("=" * 80)
    print("Press Ctrl+C to exit dashboard")

def run_dashboard():
    """Run the live dashboard with auto-refresh"""
    try:
        while True:
            display_dashboard()
            time.sleep(30)  # Refresh every 30 seconds
    except KeyboardInterrupt:
        print("\n\nDashboard stopped by user")
        sys.exit(0)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PS-Hard Live Status Dashboard")
    parser.add_argument("--once", action="store_true", help="Show status once and exit")
    parser.add_argument("--refresh", type=int, default=30, help="Refresh interval in seconds")
    
    args = parser.parse_args()
    
    if args.once:
        display_dashboard()
    else:
        try:
            while True:
                display_dashboard()
                time.sleep(args.refresh)
        except KeyboardInterrupt:
            print("\n\nDashboard stopped by user")
            sys.exit(0)