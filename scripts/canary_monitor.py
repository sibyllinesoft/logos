#!/usr/bin/env python3
"""
Real-time P4 Canary Monitor - Live tracking of canary test progress
"""

import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any
import os

def monitor_canary_progress(output_dir: str, interval: int = 30):
    """Monitor canary progress in real-time."""
    output_path = Path(output_dir)
    
    print("🔍 P4 Canary Real-Time Monitor")
    print("=" * 50)
    print(f"Monitoring: {output_path}")
    print(f"Update interval: {interval}s")
    print("=" * 50)
    
    last_request_count = 0
    start_time = time.time()
    
    while True:
        try:
            # Look for the latest metrics file
            metrics_files = list(output_path.glob("P4_canary_metrics_*.json"))
            
            if not metrics_files:
                print(f"⏳ Waiting for canary test to start...")
                time.sleep(interval)
                continue
            
            # Get the most recent metrics file
            latest_metrics = max(metrics_files, key=lambda f: f.stat().st_mtime)
            
            try:
                with open(latest_metrics, 'r') as f:
                    data = json.load(f)
                
                current_time = time.time()
                elapsed_hours = data.get('duration_hours', 0)
                total_requests = data.get('total_requests', 0)
                arm_stats = data.get('arm_statistics', {})
                
                print(f"\n📊 CANARY STATUS - {elapsed_hours:.2f}h elapsed")
                print("-" * 40)
                
                # Show arm performance
                for arm_name in ['A0', 'A1', 'A2']:
                    if arm_name in arm_stats:
                        stats = arm_stats[arm_name]
                        requests = stats.get('requests', 0)
                        utility = stats.get('avg_utility', 0)
                        success_rate = stats.get('success_rate', 0)
                        rollback_rate = stats.get('rollback_rate', 0)
                        traffic_share = stats.get('traffic_share', 0)
                        
                        utility_change = (utility - 1.0) * 100
                        
                        print(f"  {arm_name}: {requests:4d} reqs ({traffic_share:.1%}), "
                              f"utility={utility:.4f} ({utility_change:+.1f}%), "
                              f"success={success_rate:.1%}, rollbacks={rollback_rate:.2%}")
                
                # Safety status
                violations = data.get('safety_violations', 0)
                if violations > 0:
                    print(f"⚠️  Safety violations: {violations}")
                else:
                    print("✅ No safety violations")
                
                # Performance metrics
                rate = (total_requests - last_request_count) / interval if total_requests > last_request_count else 0
                print(f"📈 Current rate: {rate:.1f} req/s, Total: {total_requests}")
                
                last_request_count = total_requests
                
            except (json.JSONDecodeError, FileNotFoundError):
                # File might be being written, continue monitoring
                pass
                
        except KeyboardInterrupt:
            print("\n🛑 Monitoring stopped by user")
            break
        except Exception as e:
            print(f"❌ Monitor error: {e}")
        
        time.sleep(interval)

def main():
    parser = argparse.ArgumentParser(description='Real-time P4 Canary Monitor')
    parser.add_argument('--output', 
                       default='artifacts/canary/P4',
                       help='Canary output directory to monitor')
    parser.add_argument('--interval',
                       type=int,
                       default=30,
                       help='Update interval in seconds (default: 30)')
    
    args = parser.parse_args()
    monitor_canary_progress(args.output, args.interval)

if __name__ == '__main__':
    main()