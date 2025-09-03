#!/usr/bin/env python3
"""
Real-time Canary Dashboard for V7/V8 Research Programs

Provides a live terminal-based dashboard for monitoring canary deployments
with V7/V8-specific metrics visualization and guard status.

Usage:
    python scripts/canary_dashboard.py --log-dir artifacts/canary_logs
"""

import asyncio
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
import argparse
from dataclasses import asdict

# Terminal UI libraries
try:
    import blessed
    import asyncio
    HAS_BLESSED = True
except ImportError:
    HAS_BLESSED = False
    print("Warning: blessed not available. Install with: pip install blessed")

class CanaryDashboard:
    """Real-time terminal dashboard for canary monitoring"""
    
    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.term = blessed.Terminal() if HAS_BLESSED else None
        self.running = True
        self.current_data: Optional[Dict] = None
        
    def _load_latest_metrics(self) -> Optional[Dict]:
        """Load the most recent metrics file"""
        try:
            # Find the most recent metrics file
            metrics_files = list(self.log_dir.glob("metrics_*.json"))
            if not metrics_files:
                return None
            
            latest_file = max(metrics_files, key=lambda f: f.stat().st_mtime)
            
            with open(latest_file) as f:
                return json.load(f)
                
        except Exception as e:
            return {"error": str(e)}
    
    def _format_duration(self, minutes: float) -> str:
        """Format duration in human-readable format"""
        if minutes < 60:
            return f"{minutes:.1f}m"
        else:
            hours = minutes / 60
            return f"{hours:.1f}h"
    
    def _format_percentage(self, value: float) -> str:
        """Format percentage with color coding"""
        if not self.term:
            return f"{value:.1%}"
            
        if value >= 0.95:
            return self.term.green(f"{value:.1%}")
        elif value >= 0.80:
            return self.term.yellow(f"{value:.1%}")
        else:
            return self.term.red(f"{value:.1%}")
    
    def _format_latency(self, ms: float) -> str:
        """Format latency with color coding"""
        if not self.term:
            return f"{ms:.0f}ms"
            
        if ms <= 200:
            return self.term.green(f"{ms:.0f}ms")
        elif ms <= 350:
            return self.term.yellow(f"{ms:.0f}ms")
        else:
            return self.term.red(f"{ms:.0f}ms")
    
    def _format_metric(self, value: Optional[float], format_type: str = "float") -> str:
        """Format a metric value with appropriate formatting"""
        if value is None:
            return "N/A"
        
        if format_type == "percentage":
            return self._format_percentage(value)
        elif format_type == "latency":
            return self._format_latency(value)
        elif format_type == "float":
            return f"{value:.3f}"
        elif format_type == "int":
            return f"{value:.0f}"
        else:
            return str(value)
    
    def _render_header(self, data: Dict) -> List[str]:
        """Render the dashboard header"""
        lines = []
        
        if self.term:
            lines.append(self.term.bold(self.term.center("🚀 V7/V8 Canary Deployment Dashboard")))
            lines.append(self.term.center("=" * 80))
        else:
            lines.append("🚀 V7/V8 Canary Deployment Dashboard")
            lines.append("=" * 80)
        
        # Status and runtime
        status = data.get("status", "unknown")
        runtime = data.get("runtime_minutes", 0)
        timestamp = data.get("timestamp", "unknown")
        
        if self.term:
            status_color = (
                self.term.green if status == "monitoring" else
                self.term.yellow if status in ["ramping_up", "promoting"] else
                self.term.red if status in ["reverting", "failed"] else
                self.term.normal
            )
            
            lines.append(f"Status: {status_color(status.upper())} | "
                        f"Runtime: {self._format_duration(runtime)} | "
                        f"Updated: {timestamp}")
        else:
            lines.append(f"Status: {status.upper()} | "
                        f"Runtime: {self._format_duration(runtime)} | "
                        f"Updated: {timestamp}")
        
        lines.append("")
        return lines
    
    def _render_traffic_split(self, data: Dict) -> List[str]:
        """Render current traffic split"""
        lines = []
        traffic_split = data.get("traffic_split", {})
        
        if self.term:
            lines.append(self.term.bold("📊 Traffic Distribution"))
        else:
            lines.append("📊 Traffic Distribution")
        
        lines.append("─" * 50)
        
        for variant, percentage in traffic_split.items():
            if self.term:
                bar_length = int(percentage * 40 / 100)  # Scale to 40 chars
                bar = "█" * bar_length + "░" * (40 - bar_length)
                
                variant_color = (
                    self.term.blue if "v6" in variant else
                    self.term.green if "v7" in variant else
                    self.term.magenta if "v8" in variant else
                    self.term.normal
                )
                
                lines.append(f"{variant_color(variant):12} {percentage:5.1f}% │{bar}│")
            else:
                lines.append(f"{variant:12} {percentage:5.1f}%")
        
        lines.append("")
        return lines
    
    def _render_variant_metrics(self, data: Dict) -> List[str]:
        """Render metrics for all variants"""
        lines = []
        metrics = data.get("metrics", {})
        
        if not metrics:
            lines.append("No metrics data available")
            return lines
        
        if self.term:
            lines.append(self.term.bold("📈 Variant Performance"))
        else:
            lines.append("📈 Variant Performance")
        
        lines.append("─" * 120)
        
        # Header
        header = (f"{'Variant':12} │ {'Utility':>8} │ {'Success':>8} │ {'P95 Lat':>8} │ "
                 f"{'Error':>6} │ {'Chain Eff':>9} │ {'Mem Q/P':>8} │ {'Opt Succ':>9}")
        
        if self.term:
            lines.append(self.term.underline(header))
        else:
            lines.append(header)
        
        # Metrics for each variant
        for variant_name, variant_metrics in metrics.items():
            utility = variant_metrics.get("utility_mean", 0)
            success_rate = variant_metrics.get("success_rate", 0)
            latency_p95 = variant_metrics.get("latency_p95_ms", 0)
            error_rate = variant_metrics.get("error_rate", 0)
            chain_efficiency = variant_metrics.get("chain_efficiency")
            memory_queries = variant_metrics.get("memory_queries_per_puzzle")
            option_success = variant_metrics.get("option_success_rate")
            
            if self.term:
                variant_color = (
                    self.term.blue if "v6" in variant_name else
                    self.term.green if "v7" in variant_name else
                    self.term.magenta if "v8" in variant_name else
                    self.term.normal
                )
                
                line = (f"{variant_color(variant_name):12} │ "
                       f"{self._format_metric(utility, 'float'):>8} │ "
                       f"{self._format_metric(success_rate, 'percentage'):>8} │ "
                       f"{self._format_metric(latency_p95, 'latency'):>8} │ "
                       f"{self._format_metric(error_rate, 'percentage'):>6} │ "
                       f"{self._format_metric(chain_efficiency, 'float'):>9} │ "
                       f"{self._format_metric(memory_queries, 'float'):>8} │ "
                       f"{self._format_metric(option_success, 'percentage'):>9}")
            else:
                line = (f"{variant_name:12} │ "
                       f"{self._format_metric(utility, 'float'):>8} │ "
                       f"{self._format_metric(success_rate, 'percentage'):>8} │ "
                       f"{self._format_metric(latency_p95, 'latency'):>8} │ "
                       f"{self._format_metric(error_rate, 'percentage'):>6} │ "
                       f"{self._format_metric(chain_efficiency, 'float'):>9} │ "
                       f"{self._format_metric(memory_queries, 'float'):>8} │ "
                       f"{self._format_metric(option_success, 'percentage'):>9}")
            
            lines.append(line)
        
        lines.append("")
        return lines
    
    def _render_v8_specific_metrics(self, data: Dict) -> List[str]:
        """Render V8-specific metrics (memory, options, campaigns)"""
        lines = []
        metrics = data.get("metrics", {})
        
        # Find V8 variant metrics
        v8_metrics = None
        for variant_name, variant_metrics in metrics.items():
            if "v8" in variant_name.lower():
                v8_metrics = variant_metrics
                break
        
        if not v8_metrics:
            return []
        
        if self.term:
            lines.append(self.term.bold("🧠 V8 Memory & Options System"))
        else:
            lines.append("🧠 V8 Memory & Options System")
        
        lines.append("─" * 80)
        
        # Memory system metrics
        memory_queries = v8_metrics.get("memory_queries_per_puzzle", 0)
        memory_hit_rate = v8_metrics.get("memory_hit_rate", 0)
        
        lines.append(f"Memory Queries/Puzzle: {self._format_metric(memory_queries, 'float')}")
        lines.append(f"Memory Hit Rate:       {self._format_metric(memory_hit_rate, 'percentage')}")
        
        # Options system metrics
        option_success = v8_metrics.get("option_success_rate", 0)
        option_abort = v8_metrics.get("option_abort_rate", 0)
        
        lines.append(f"Option Success Rate:   {self._format_metric(option_success, 'percentage')}")
        lines.append(f"Option Abort Rate:     {self._format_metric(option_abort, 'percentage')}")
        
        # Campaign metrics
        campaign_retention = v8_metrics.get("campaign_retention_score", 0)
        
        lines.append(f"Campaign Retention:    {self._format_metric(campaign_retention, 'float')}")
        
        lines.append("")
        return lines
    
    def _render_violations(self, data: Dict) -> List[str]:
        """Render recent guard violations"""
        lines = []
        violations = data.get("violations", [])
        
        if not violations:
            if self.term:
                lines.append(self.term.green("✅ No Guard Violations"))
            else:
                lines.append("✅ No Guard Violations")
            lines.append("")
            return lines
        
        if self.term:
            lines.append(self.term.bold("⚠️  Guard Violations"))
        else:
            lines.append("⚠️  Guard Violations")
        
        lines.append("─" * 80)
        
        # Show last 5 violations
        recent_violations = violations[-5:]
        
        for violation in recent_violations:
            timestamp = violation.get("timestamp", "")
            if isinstance(timestamp, str) and "T" in timestamp:
                # Parse ISO timestamp and show time only
                dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                time_str = dt.strftime("%H:%M:%S")
            else:
                time_str = str(timestamp)
            
            variant = violation.get("variant", "unknown")
            details = violation.get("details", "")
            severity = violation.get("severity", "unknown")
            
            if self.term:
                severity_color = (
                    self.term.red if severity == "critical" else
                    self.term.yellow if severity == "warning" else
                    self.term.normal
                )
                
                lines.append(f"{time_str} │ {severity_color(severity):8} │ {variant:12} │ {details}")
            else:
                lines.append(f"{time_str} │ {severity:8} │ {variant:12} │ {details}")
        
        lines.append("")
        return lines
    
    def _render_help(self) -> List[str]:
        """Render help information"""
        lines = []
        
        if self.term:
            lines.append(self.term.dim("Press 'q' to quit, 'r' to refresh, 'h' to toggle help"))
        else:
            lines.append("Press 'q' to quit, 'r' to refresh")
        
        return lines
    
    def render(self) -> str:
        """Render the complete dashboard"""
        if not self.current_data:
            return "Loading canary data..."
        
        if "error" in self.current_data:
            return f"Error loading data: {self.current_data['error']}"
        
        lines = []
        
        # Clear screen if using blessed
        if self.term:
            lines.append(self.term.clear())
        
        # Render all sections
        lines.extend(self._render_header(self.current_data))
        lines.extend(self._render_traffic_split(self.current_data))
        lines.extend(self._render_variant_metrics(self.current_data))
        lines.extend(self._render_v8_specific_metrics(self.current_data))
        lines.extend(self._render_violations(self.current_data))
        lines.extend(self._render_help())
        
        return "\n".join(lines)
    
    async def update_data(self):
        """Continuously update dashboard data"""
        while self.running:
            self.current_data = self._load_latest_metrics()
            await asyncio.sleep(5)  # Update every 5 seconds
    
    async def handle_input(self):
        """Handle keyboard input"""
        if not self.term:
            # Simple mode - just wait for Ctrl+C
            try:
                while self.running:
                    await asyncio.sleep(1)
            except KeyboardInterrupt:
                self.running = False
            return
        
        with self.term.cbreak():
            while self.running:
                key = self.term.inkey(timeout=0.1)
                
                if key:
                    if key.lower() == 'q':
                        self.running = False
                    elif key.lower() == 'r':
                        self.current_data = self._load_latest_metrics()
                    elif key.lower() == 'h':
                        # Toggle help (could expand this)
                        pass
                
                await asyncio.sleep(0.1)
    
    async def display_loop(self):
        """Main display loop"""
        while self.running:
            if self.term:
                print(self.term.move(0, 0) + self.render())
            else:
                print(self.render())
                print("\n" + "=" * 80)
            
            await asyncio.sleep(2)  # Refresh display every 2 seconds
    
    async def run(self):
        """Run the dashboard"""
        print("Starting Canary Dashboard...")
        
        if not HAS_BLESSED:
            print("Running in simple mode (install 'blessed' for enhanced experience)")
        
        # Start all async tasks
        tasks = [
            asyncio.create_task(self.update_data()),
            asyncio.create_task(self.handle_input()),
            asyncio.create_task(self.display_loop())
        ]
        
        try:
            await asyncio.gather(*tasks)
        except KeyboardInterrupt:
            print("\nShutting down dashboard...")
        finally:
            # Cancel all tasks
            for task in tasks:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

async def main():
    parser = argparse.ArgumentParser(description="Real-time Canary Dashboard")
    parser.add_argument("--log-dir", default="artifacts/canary_logs", 
                       help="Directory containing canary log files")
    parser.add_argument("--refresh-rate", type=int, default=5,
                       help="Data refresh rate in seconds")
    
    args = parser.parse_args()
    
    dashboard = CanaryDashboard(args.log_dir)
    await dashboard.run()

if __name__ == "__main__":
    asyncio.run(main())