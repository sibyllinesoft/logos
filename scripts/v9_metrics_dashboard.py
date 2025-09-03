#!/usr/bin/env python3
"""
V9 CRM Metrics Dashboard

Provides real-time and historical analysis of CRM instrumentation data.
Processes structured logs to generate performance, safety, and operational metrics.

Usage:
    python scripts/v9_metrics_dashboard.py --input artifacts/logs/crm_instrumentation.jsonl
    python scripts/v9_metrics_dashboard.py --live --watch artifacts/logs/
"""

import json
import os
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict, deque
import statistics


class DashboardLogEntry:
    """Parsed log entry from instrumentation for dashboard analysis."""
    
    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.timestamp = data.get('timestamp', 0)
        self.level = data.get('level', 'INFO')
        self.event_type = data.get('event_type', 'unknown')
        self.message = data.get('message', '')
        self.session_id = data.get('session_id')
        
        # Performance attributes
        self.duration_ms = data.get('duration_ms')
        self.cpu_time_ms = data.get('cpu_time_ms')
        
        # Memory attributes
        self.memory_before = data.get('memory_usage_before')
        self.memory_after = data.get('memory_usage_after')
        
        # Safety attributes
        self.dominance_score = data.get('dominance_score')
        self.rollback_reason = data.get('rollback_reason')
        
        # CRM attributes
        self.crm_action = data.get('crm_action')
        self.crm_ref_id = data.get('crm_ref_id')
        self.tokens_processed = data.get('tokens_processed')
        
        # Error attributes
        self.error_type = data.get('error_type')
        self.error_message = data.get('error_message')
    
    @property
    def is_error(self) -> bool:
        return self.level in ['ERROR', 'FATAL']
    
    @property
    def is_safety_event(self) -> bool:
        return self.event_type.startswith('safety.')
    
    @property
    def is_crm_operation(self) -> bool:
        return self.event_type.startswith('crm.')
    
    @property
    def is_performance_event(self) -> bool:
        return self.event_type.startswith('performance.')


# For backward compatibility
LogEntry = DashboardLogEntry


class MetricsDashboard:
    """Real-time dashboard for CRM metrics analysis."""
    
    def __init__(self, window_minutes: int = 60):
        """
        Initialize metrics dashboard.
        
        Args:
            window_minutes: Size of rolling time window for metrics
        """
        self.window_seconds = window_minutes * 60
        self.entries = deque()
        self.last_update = 0
        
        # Metrics accumulators
        self.metrics = {
            'events_by_type': defaultdict(int),
            'events_by_level': defaultdict(int),
            'errors_by_type': defaultdict(int),
            'crm_operations': defaultdict(int),
            'safety_violations': [],
            'performance_samples': defaultdict(list),
            'memory_usage': [],
            'token_usage': [],
            'session_ids': set()
        }
    
    def add_entry(self, entry: LogEntry):
        """Add log entry to dashboard."""
        self.entries.append(entry)
        self._update_metrics(entry)
        self._trim_old_entries()
        self.last_update = time.time()
    
    def _update_metrics(self, entry: LogEntry):
        """Update metrics with new entry."""
        # Basic event counting
        self.metrics['events_by_type'][entry.event_type] += 1
        self.metrics['events_by_level'][entry.level] += 1
        self.metrics['session_ids'].add(entry.session_id)
        
        # Error tracking
        if entry.is_error and entry.error_type:
            self.metrics['errors_by_type'][entry.error_type] += 1
        
        # CRM operations
        if entry.is_crm_operation and entry.crm_action:
            self.metrics['crm_operations'][entry.crm_action] += 1
        
        # Safety violations
        if entry.is_safety_event and 'violation' in entry.event_type:
            self.metrics['safety_violations'].append({
                'timestamp': entry.timestamp,
                'event_type': entry.event_type,
                'reason': entry.rollback_reason or entry.error_message,
                'dominance_score': entry.dominance_score
            })
        
        # Performance samples
        if entry.duration_ms is not None:
            operation = entry.crm_action or entry.event_type.split('.')[-1]
            self.metrics['performance_samples'][operation].append(entry.duration_ms)
        
        # Memory usage
        if entry.memory_after is not None:
            self.metrics['memory_usage'].append({
                'timestamp': entry.timestamp,
                'usage_bytes': entry.memory_after,
                'delta_bytes': (entry.memory_after - entry.memory_before) 
                              if entry.memory_before else None
            })
        
        # Token usage
        if entry.tokens_processed is not None:
            self.metrics['token_usage'].append({
                'timestamp': entry.timestamp,
                'tokens': entry.tokens_processed,
                'operation': entry.crm_action
            })
    
    def _trim_old_entries(self):
        """Remove entries outside time window."""
        cutoff_time = time.time() - self.window_seconds
        
        # Remove old entries
        entries_removed = 0
        while self.entries and self.entries[0].timestamp < cutoff_time:
            self.entries.popleft()
            entries_removed += 1
        
        # If entries were removed, rebuild metrics from remaining entries
        if entries_removed > 0:
            self._rebuild_metrics()
        
        # Also trim metrics arrays
        cutoff_timestamp = time.time() - self.window_seconds
        
        self.metrics['safety_violations'] = [
            v for v in self.metrics['safety_violations'] 
            if v['timestamp'] >= cutoff_timestamp
        ]
        
        self.metrics['memory_usage'] = [
            m for m in self.metrics['memory_usage'] 
            if m['timestamp'] >= cutoff_timestamp
        ]
        
        self.metrics['token_usage'] = [
            t for t in self.metrics['token_usage'] 
            if t['timestamp'] >= cutoff_timestamp
        ]
    
    def _rebuild_metrics(self):
        """Rebuild metrics from current entries after trimming."""
        # Reset counters
        self.metrics = {
            'events_by_type': defaultdict(int),
            'events_by_level': defaultdict(int),
            'errors_by_type': defaultdict(int),
            'crm_operations': defaultdict(int),
            'safety_violations': [],
            'performance_samples': defaultdict(list),
            'memory_usage': [],
            'token_usage': [],
            'session_ids': set()
        }
        
        # Rebuild from remaining entries
        for entry in self.entries:
            self._update_metrics(entry)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get current metrics summary."""
        now = time.time()
        window_start = now - self.window_seconds
        
        # Calculate rates (events per minute)
        total_events = len(self.entries)
        event_rate = (total_events / self.window_seconds) * 60 if total_events > 0 else 0
        
        # Error rate
        error_count = sum(1 for e in self.entries if e.is_error)
        error_rate = (error_count / total_events) if total_events > 0 else 0
        
        # Performance statistics
        perf_stats = {}
        for operation, durations in self.metrics['performance_samples'].items():
            if durations:
                # Keep only recent samples
                recent_durations = durations[-100:]  # Last 100 samples
                perf_stats[operation] = {
                    'count': len(recent_durations),
                    'mean_ms': statistics.mean(recent_durations),
                    'median_ms': statistics.median(recent_durations),
                    'p95_ms': sorted(recent_durations)[int(len(recent_durations) * 0.95)] 
                             if len(recent_durations) > 1 else recent_durations[0],
                    'min_ms': min(recent_durations),
                    'max_ms': max(recent_durations)
                }
        
        # Memory statistics
        if self.metrics['memory_usage']:
            recent_memory = self.metrics['memory_usage'][-50:]  # Last 50 samples
            current_memory = recent_memory[-1]['usage_bytes'] if recent_memory else 0
            peak_memory = max(m['usage_bytes'] for m in recent_memory)
            
            memory_stats = {
                'current_mb': current_memory / 1024 / 1024,
                'peak_mb': peak_memory / 1024 / 1024,
                'samples': len(recent_memory)
            }
        else:
            memory_stats = {'current_mb': 0, 'peak_mb': 0, 'samples': 0}
        
        # Token statistics
        if self.metrics['token_usage']:
            recent_tokens = self.metrics['token_usage'][-100:]  # Last 100 operations
            total_tokens = sum(t['tokens'] for t in recent_tokens)
            avg_tokens = total_tokens / len(recent_tokens)
            
            token_stats = {
                'total': total_tokens,
                'avg_per_operation': avg_tokens,
                'operations': len(recent_tokens)
            }
        else:
            token_stats = {'total': 0, 'avg_per_operation': 0, 'operations': 0}
        
        # Safety statistics
        safety_stats = {
            'violations_count': len(self.metrics['safety_violations']),
            'violations_rate': len(self.metrics['safety_violations']) / (self.window_seconds / 3600),  # per hour
            'recent_violations': self.metrics['safety_violations'][-5:]  # Last 5 violations
        }
        
        return {
            'timestamp': now,
            'window_minutes': self.window_seconds / 60,
            'sessions': len(self.metrics['session_ids']),
            
            'events': {
                'total': total_events,
                'rate_per_minute': event_rate,
                'by_type': dict(self.metrics['events_by_type']),
                'by_level': dict(self.metrics['events_by_level'])
            },
            
            'errors': {
                'count': error_count,
                'rate': error_rate,
                'by_type': dict(self.metrics['errors_by_type'])
            },
            
            'crm_operations': dict(self.metrics['crm_operations']),
            'performance': perf_stats,
            'memory': memory_stats,
            'tokens': token_stats,
            'safety': safety_stats
        }
    
    def print_dashboard(self, clear_screen: bool = True):
        """Print formatted dashboard to console."""
        summary = self.get_summary()
        
        if clear_screen:
            os.system('clear' if os.name == 'posix' else 'cls')
        
        print("=" * 80)
        print("🔍 V9 CRM METRICS DASHBOARD")
        print("=" * 80)
        
        # Header info
        timestamp_str = datetime.fromtimestamp(summary['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
        print(f"📊 Time: {timestamp_str}")
        print(f"⏱️  Window: {summary['window_minutes']:.0f} minutes")
        print(f"🔧 Sessions: {summary['sessions']}")
        
        # Events summary
        events = summary['events']
        print(f"\n📈 EVENTS")
        print(f"  Total: {events['total']} ({events['rate_per_minute']:.1f}/min)")
        
        if events['by_level']:
            level_summary = []
            for level, count in events['by_level'].items():
                pct = (count / events['total']) * 100 if events['total'] > 0 else 0
                level_summary.append(f"{level}: {count} ({pct:.1f}%)")
            print(f"  By Level: {', '.join(level_summary)}")
        
        # Top event types
        if events['by_type']:
            top_events = sorted(events['by_type'].items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"  Top Types: {', '.join(f'{event}: {count}' for event, count in top_events)}")
        
        # Errors
        errors = summary['errors']
        if errors['count'] > 0:
            print(f"\n❌ ERRORS")
            print(f"  Count: {errors['count']} ({errors['rate']:.1%} of events)")
            if errors['by_type']:
                error_types = ', '.join(f"{t}: {c}" for t, c in errors['by_type'].items())
                print(f"  Types: {error_types}")
        
        # CRM Operations
        crm_ops = summary['crm_operations']
        if crm_ops:
            print(f"\n🧠 CRM OPERATIONS")
            for op, count in crm_ops.items():
                print(f"  {op}: {count}")
        
        # Performance
        perf = summary['performance']
        if perf:
            print(f"\n⚡ PERFORMANCE")
            for operation, stats in perf.items():
                print(f"  {operation:15s}: {stats['count']:3d} ops, "
                      f"{stats['mean_ms']:6.1f}ms avg, "
                      f"{stats['p95_ms']:6.1f}ms p95")
        
        # Memory
        memory = summary['memory']
        if memory['samples'] > 0:
            print(f"\n💾 MEMORY")
            print(f"  Current: {memory['current_mb']:.1f} MB")
            print(f"  Peak: {memory['peak_mb']:.1f} MB")
            print(f"  Samples: {memory['samples']}")
        
        # Tokens
        tokens = summary['tokens']
        if tokens['operations'] > 0:
            print(f"\n🪙 TOKENS")
            print(f"  Total: {tokens['total']:,}")
            print(f"  Avg/Op: {tokens['avg_per_operation']:.1f}")
            print(f"  Operations: {tokens['operations']}")
        
        # Safety
        safety = summary['safety']
        if safety['violations_count'] > 0:
            print(f"\n🛡️  SAFETY VIOLATIONS")
            print(f"  Count: {safety['violations_count']}")
            print(f"  Rate: {safety['violations_rate']:.2f}/hour")
            
            for violation in safety['recent_violations']:
                ts = datetime.fromtimestamp(violation['timestamp']).strftime('%H:%M:%S')
                reason = violation.get('reason') or 'Unknown'
                if isinstance(reason, str):
                    reason = reason[:40]
                else:
                    reason = 'Unknown'
                print(f"    {ts}: {reason}")
        
        print("\n" + "=" * 80)
    
    def export_metrics(self, output_file: str):
        """Export current metrics to JSON file."""
        summary = self.get_summary()
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📁 Metrics exported to: {output_path}")


class LogFileWatcher:
    """Watch log files for new entries."""
    
    def __init__(self, dashboard: MetricsDashboard):
        self.dashboard = dashboard
        self.file_positions = {}
    
    def watch_file(self, file_path: Path):
        """Watch a single log file for new entries."""
        if not file_path.exists():
            return
        
        # Track file position
        if str(file_path) not in self.file_positions:
            # Start from end of file for new files
            with open(file_path, 'r') as f:
                f.seek(0, 2)  # Seek to end
                self.file_positions[str(file_path)] = f.tell()
        
        # Read new entries
        with open(file_path, 'r') as f:
            f.seek(self.file_positions[str(file_path)])
            
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data = json.loads(line)
                        entry = LogEntry(data)
                        self.dashboard.add_entry(entry)
                    except (json.JSONDecodeError, ValueError) as e:
                        print(f"Failed to parse log line: {e}")
            
            self.file_positions[str(file_path)] = f.tell()
    
    def watch_directory(self, directory: Path, pattern: str = "*.jsonl"):
        """Watch all matching files in a directory."""
        for file_path in directory.glob(pattern):
            if file_path.is_file():
                self.watch_file(file_path)


def load_historical_data(dashboard: MetricsDashboard, file_paths: List[str]):
    """Load historical data from log files."""
    print(f"Loading historical data from {len(file_paths)} file(s)...")
    
    total_entries = 0
    for file_path in file_paths:
        path = Path(file_path)
        if not path.exists():
            print(f"File not found: {file_path}")
            continue
        
        with open(path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        data = json.loads(line)
                        entry = LogEntry(data)
                        dashboard.add_entry(entry)
                        total_entries += 1
                    except (json.JSONDecodeError, ValueError) as e:
                        print(f"Failed to parse line {line_num} in {file_path}: {e}")
    
    print(f"Loaded {total_entries} entries")
    return total_entries


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='V9 CRM Metrics Dashboard')
    parser.add_argument('--input', '-i',
                       nargs='+',
                       default=['artifacts/logs/crm_instrumentation.jsonl'],
                       help='Input log files to analyze')
    parser.add_argument('--live', '-l',
                       action='store_true',
                       help='Live monitoring mode')
    parser.add_argument('--watch',
                       help='Directory to watch for new log files')
    parser.add_argument('--window',
                       type=int,
                       default=60,
                       help='Time window in minutes (default: 60)')
    parser.add_argument('--export',
                       help='Export metrics to JSON file')
    parser.add_argument('--refresh',
                       type=int,
                       default=5,
                       help='Refresh interval in seconds for live mode (default: 5)')
    
    args = parser.parse_args()
    
    # Initialize dashboard
    dashboard = MetricsDashboard(window_minutes=args.window)
    
    # Load historical data
    if args.input:
        load_historical_data(dashboard, args.input)
    
    # Live monitoring mode
    if args.live:
        print(f"Starting live monitoring (refresh every {args.refresh}s)...")
        print("Press Ctrl+C to exit")
        
        watcher = LogFileWatcher(dashboard)
        
        try:
            while True:
                # Watch files
                if args.watch:
                    watch_dir = Path(args.watch)
                    if watch_dir.exists():
                        watcher.watch_directory(watch_dir)
                else:
                    # Watch input files
                    for file_path in args.input:
                        watcher.watch_file(Path(file_path))
                
                # Update display
                dashboard.print_dashboard()
                
                time.sleep(args.refresh)
        
        except KeyboardInterrupt:
            print("\nExiting live monitoring...")
    
    else:
        # Static analysis
        dashboard.print_dashboard(clear_screen=False)
    
    # Export metrics if requested
    if args.export:
        dashboard.export_metrics(args.export)


if __name__ == '__main__':
    main()