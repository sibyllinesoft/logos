#!/usr/bin/env python3
"""
Production Monitoring Dashboard for Logos V5/V6 Deployment

Real-time monitoring dashboard with comprehensive metrics visualization,
alert management, and deployment health tracking for both V5 production
and V6 experimental deployments.

Features:
- Real-time metrics collection and visualization
- Quality gate monitoring with automated alerts
- Cost efficiency tracking (V6)
- Performance trend analysis
- Rollback status and history
- Interactive web interface
- Export capabilities for reports
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings

import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, jsonify, send_file
import plotly.graph_objs as go
import plotly.utils
import requests
import structlog

# Add project root to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from scripts.model_registry import ModelRegistry
from scripts.monitor import WilsonScoreInterval

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class MetricSnapshot:
    """Single point-in-time metric snapshot."""
    timestamp: float
    canary_id: str
    success_rate: float
    wilson_lb: float
    avg_latency_ms: float
    p95_latency_ms: float
    request_count: int
    error_count: int
    ece: float = 0.0
    brier: float = 0.0
    cost_efficiency: float = 0.0
    dominance_violations: int = 0
    budget_violations: int = 0


class MetricsCollector:
    """Collects metrics from running deployments."""
    
    def __init__(self, server_urls: Dict[str, str]):
        """
        Initialize metrics collector.
        
        Args:
            server_urls: Dictionary mapping canary_id to server URL
        """
        self.server_urls = server_urls
        self.model_registry = ModelRegistry()
        self.metrics_history: List[MetricSnapshot] = []
        self.max_history = 10000  # Keep last 10k snapshots
        
        logger.info("Metrics collector initialized", 
                   servers=list(server_urls.keys()))
    
    def collect_metrics(self) -> List[MetricSnapshot]:
        """Collect current metrics from all servers."""
        snapshots = []
        current_time = time.time()
        
        for canary_id, server_url in self.server_urls.items():
            try:
                # Get server statistics
                stats_response = requests.get(f"{server_url}/stats", timeout=5)
                if stats_response.status_code != 200:
                    logger.warning("Failed to get stats", 
                                 canary_id=canary_id, 
                                 status_code=stats_response.status_code)
                    continue
                
                stats = stats_response.json()
                
                # Get health information
                health_response = requests.get(f"{server_url}/health", timeout=5)
                health_info = health_response.json() if health_response.status_code == 200 else {}
                
                # Extract metrics
                success_rate = stats.get('success_rate', 0.0)
                total_requests = stats.get('requests_total', 0)
                
                # Calculate Wilson lower bound
                success_count = int(total_requests * success_rate) if total_requests > 0 else 0
                wilson_lb = WilsonScoreInterval.wilson_lower_bound(
                    success_count, total_requests, 0.95
                ) if total_requests >= 10 else 0.0
                
                # Create snapshot
                snapshot = MetricSnapshot(
                    timestamp=current_time,
                    canary_id=canary_id,
                    success_rate=success_rate,
                    wilson_lb=wilson_lb,
                    avg_latency_ms=stats.get('avg_latency_ms', 0.0),
                    p95_latency_ms=stats.get('p95_latency_ms', 0.0),
                    request_count=total_requests,
                    error_count=stats.get('requests_error', 0),
                    ece=health_info.get('ece', 0.0),
                    brier=health_info.get('brier', 0.0),
                    cost_efficiency=stats.get('cost_efficiency', 0.0),
                    dominance_violations=stats.get('dominance_violations', 0),
                    budget_violations=stats.get('budget_violations', 0)
                )
                
                snapshots.append(snapshot)
                
            except Exception as e:
                logger.error("Failed to collect metrics", 
                           canary_id=canary_id, error=str(e))
        
        # Add to history
        self.metrics_history.extend(snapshots)
        
        # Trim history if needed
        if len(self.metrics_history) > self.max_history:
            self.metrics_history = self.metrics_history[-self.max_history:]
        
        return snapshots
    
    def get_recent_metrics(self, canary_id: str, hours: float = 24.0) -> List[MetricSnapshot]:
        """Get recent metrics for a specific canary."""
        cutoff_time = time.time() - (hours * 3600)
        
        return [
            snapshot for snapshot in self.metrics_history
            if snapshot.canary_id == canary_id and snapshot.timestamp > cutoff_time
        ]
    
    def get_quality_gate_status(self, canary_id: str) -> Dict[str, Any]:
        """Get current quality gate status for a canary."""
        recent_snapshots = self.get_recent_metrics(canary_id, hours=1.0)
        if not recent_snapshots:
            return {'status': 'no_data', 'gates': {}}
        
        latest = recent_snapshots[-1]
        
        gates = {
            'wilson_lb': {
                'value': latest.wilson_lb,
                'threshold': 0.90,
                'status': 'pass' if latest.wilson_lb >= 0.90 else 'fail'
            },
            'dominance_violations': {
                'value': latest.dominance_violations,
                'threshold': 0,
                'status': 'pass' if latest.dominance_violations == 0 else 'fail'
            },
            'budget_violations': {
                'value': latest.budget_violations,
                'threshold': 0,
                'status': 'pass' if latest.budget_violations == 0 else 'fail'
            },
            'ece': {
                'value': latest.ece,
                'threshold': 0.03,
                'status': 'pass' if latest.ece <= 0.03 else 'fail'
            },
            'brier': {
                'value': latest.brier,
                'threshold': 0.12,
                'status': 'pass' if latest.brier <= 0.12 else 'fail'
            },
            'p95_latency': {
                'value': latest.p95_latency_ms,
                'threshold': 250.0,
                'status': 'pass' if latest.p95_latency_ms <= 250.0 else 'fail'
            }
        }
        
        overall_status = 'pass' if all(gate['status'] == 'pass' for gate in gates.values()) else 'fail'
        
        return {
            'status': overall_status,
            'gates': gates,
            'timestamp': latest.timestamp
        }


class DashboardServer:
    """Web dashboard server for monitoring."""
    
    def __init__(self, metrics_collector: MetricsCollector, port: int = 5000):
        self.metrics_collector = metrics_collector
        self.port = port
        self.app = Flask(__name__)
        self.setup_routes()
        
        logger.info("Dashboard server initialized", port=port)
    
    def setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/')
        def dashboard():
            """Main dashboard page."""
            return render_template_string(DASHBOARD_HTML_TEMPLATE)
        
        @self.app.route('/api/metrics/<canary_id>')
        def get_metrics(canary_id):
            """Get metrics for a specific canary."""
            hours = request.args.get('hours', 24, type=float)
            metrics = self.metrics_collector.get_recent_metrics(canary_id, hours)
            
            return jsonify([asdict(m) for m in metrics])
        
        @self.app.route('/api/quality_gates/<canary_id>')
        def get_quality_gates(canary_id):
            """Get quality gate status for a canary."""
            status = self.metrics_collector.get_quality_gate_status(canary_id)
            return jsonify(status)
        
        @self.app.route('/api/canaries')
        def get_canaries():
            """Get list of active canaries."""
            canaries = []
            for canary_id in self.metrics_collector.server_urls.keys():
                recent_metrics = self.metrics_collector.get_recent_metrics(canary_id, 0.25)  # 15 minutes
                status = 'active' if recent_metrics else 'inactive'
                
                canaries.append({
                    'canary_id': canary_id,
                    'status': status,
                    'last_seen': recent_metrics[-1].timestamp if recent_metrics else 0
                })
            
            return jsonify(canaries)
        
        @self.app.route('/api/charts/<canary_id>/<metric>')
        def get_chart_data(canary_id, metric):
            """Get chart data for a specific metric."""
            hours = request.args.get('hours', 24, type=float)
            metrics = self.metrics_collector.get_recent_metrics(canary_id, hours)
            
            if not metrics:
                return jsonify({'error': 'No data available'})
            
            timestamps = [m.timestamp for m in metrics]
            values = [getattr(m, metric, 0) for m in metrics]
            
            # Create Plotly figure
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[time.strftime('%H:%M:%S', time.localtime(ts)) for ts in timestamps],
                y=values,
                mode='lines+markers',
                name=metric.replace('_', ' ').title(),
                line=dict(color='#2E86AB'),
                marker=dict(size=4)
            ))
            
            # Add threshold line if applicable
            thresholds = {
                'wilson_lb': 0.90,
                'ece': 0.03,
                'brier': 0.12,
                'p95_latency_ms': 250.0
            }
            
            if metric in thresholds:
                fig.add_hline(
                    y=thresholds[metric],
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Threshold: {thresholds[metric]}"
                )
            
            fig.update_layout(
                title=f"{metric.replace('_', ' ').title()} - {canary_id}",
                xaxis_title="Time",
                yaxis_title=metric.replace('_', ' ').title(),
                height=400,
                margin=dict(l=50, r=50, t=50, b=50),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
            )
            
            return jsonify(json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig)))
        
        @self.app.route('/api/export/<canary_id>')
        def export_metrics(canary_id):
            """Export metrics as CSV."""
            hours = request.args.get('hours', 24, type=float)
            metrics = self.metrics_collector.get_recent_metrics(canary_id, hours)
            
            if not metrics:
                return jsonify({'error': 'No data available'})
            
            # Convert to DataFrame
            df = pd.DataFrame([asdict(m) for m in metrics])
            
            # Convert timestamp to readable format
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
            
            # Save to temporary file
            output_path = f"/tmp/metrics_{canary_id}_{int(time.time())}.csv"
            df.to_csv(output_path, index=False)
            
            return send_file(output_path, as_attachment=True, 
                           download_name=f"metrics_{canary_id}.csv")
    
    def run(self):
        """Run the dashboard server."""
        logger.info("Starting dashboard server", port=self.port)
        self.app.run(host='0.0.0.0', port=self.port, debug=False)


# HTML template for the dashboard
DASHBOARD_HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Logos Production Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
        }
        
        .dashboard-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .card {
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        .card h3 {
            margin-top: 0;
            color: #333;
            border-bottom: 2px solid #eee;
            padding-bottom: 10px;
        }
        
        .quality-gates {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }
        
        .gate {
            padding: 10px;
            border-radius: 5px;
            text-align: center;
        }
        
        .gate.pass {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            color: #155724;
        }
        
        .gate.fail {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
            color: #721c24;
        }
        
        .gate.no-data {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
            color: #856404;
        }
        
        .metric-value {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 5px;
        }
        
        .metric-label {
            font-size: 0.9em;
            color: #666;
        }
        
        .controls {
            margin-bottom: 15px;
        }
        
        select, button {
            padding: 8px 12px;
            margin: 0 5px;
            border: 1px solid #ddd;
            border-radius: 4px;
            background: white;
        }
        
        button {
            background: #667eea;
            color: white;
            cursor: pointer;
        }
        
        button:hover {
            background: #5a67d8;
        }
        
        .chart-container {
            height: 400px;
            margin-top: 15px;
        }
        
        .status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }
        
        .status-active { background-color: #28a745; }
        .status-inactive { background-color: #dc3545; }
        .status-warning { background-color: #ffc107; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 Logos Production Dashboard</h1>
        <p>Real-time monitoring for V5 Production & V6 Experimental deployments</p>
    </div>
    
    <div class="dashboard-grid">
        <div class="card">
            <h3>🎯 Active Canaries</h3>
            <div id="canary-list">Loading...</div>
        </div>
        
        <div class="card">
            <h3>📊 System Overview</h3>
            <div id="system-overview">Loading...</div>
        </div>
    </div>
    
    <div class="card">
        <h3>🛡️ Quality Gates</h3>
        <div class="controls">
            <select id="canary-select">
                <option>Loading canaries...</option>
            </select>
            <button onclick="refreshQualityGates()">Refresh</button>
        </div>
        <div id="quality-gates" class="quality-gates">Loading...</div>
    </div>
    
    <div class="card">
        <h3>📈 Performance Metrics</h3>
        <div class="controls">
            <select id="metric-select">
                <option value="success_rate">Success Rate</option>
                <option value="wilson_lb">Wilson Lower Bound</option>
                <option value="avg_latency_ms">Average Latency</option>
                <option value="p95_latency_ms">P95 Latency</option>
                <option value="ece">Expected Calibration Error</option>
                <option value="brier">Brier Score</option>
                <option value="cost_efficiency">Cost Efficiency (V6)</option>
            </select>
            <select id="timerange-select">
                <option value="1">Last 1 Hour</option>
                <option value="6">Last 6 Hours</option>
                <option value="24" selected>Last 24 Hours</option>
                <option value="168">Last 7 Days</option>
            </select>
            <button onclick="updateChart()">Update Chart</button>
            <button onclick="exportData()">Export CSV</button>
        </div>
        <div id="chart" class="chart-container"></div>
    </div>

    <script>
        let currentCanaries = [];
        
        async function loadCanaries() {
            try {
                const response = await fetch('/api/canaries');
                const canaries = await response.json();
                currentCanaries = canaries;
                
                // Update canary list
                const canaryList = document.getElementById('canary-list');
                canaryList.innerHTML = canaries.map(c => 
                    `<div>
                        <span class="status-indicator status-${c.status}"></span>
                        ${c.canary_id} 
                        <small>(${c.status})</small>
                    </div>`
                ).join('');
                
                // Update select dropdown
                const canarySelect = document.getElementById('canary-select');
                canarySelect.innerHTML = canaries.map(c => 
                    `<option value="${c.canary_id}">${c.canary_id}</option>`
                ).join('');
                
                // Load quality gates for first canary
                if (canaries.length > 0) {
                    refreshQualityGates();
                }
                
            } catch (error) {
                console.error('Error loading canaries:', error);
                document.getElementById('canary-list').innerHTML = 'Error loading canaries';
            }
        }
        
        async function refreshQualityGates() {
            const canaryId = document.getElementById('canary-select').value;
            if (!canaryId) return;
            
            try {
                const response = await fetch(`/api/quality_gates/${canaryId}`);
                const data = await response.json();
                
                const qualityGatesDiv = document.getElementById('quality-gates');
                
                if (data.status === 'no_data') {
                    qualityGatesDiv.innerHTML = '<div class="gate no-data">No data available</div>';
                    return;
                }
                
                const gates = data.gates;
                qualityGatesDiv.innerHTML = Object.entries(gates).map(([name, gate]) => 
                    `<div class="gate ${gate.status}">
                        <div class="metric-value">${gate.value.toFixed(3)}</div>
                        <div class="metric-label">${name.replace('_', ' ').toUpperCase()}</div>
                        <div class="metric-label">Threshold: ${gate.threshold}</div>
                    </div>`
                ).join('');
                
            } catch (error) {
                console.error('Error loading quality gates:', error);
                document.getElementById('quality-gates').innerHTML = 'Error loading quality gates';
            }
        }
        
        async function updateChart() {
            const canaryId = document.getElementById('canary-select').value;
            const metric = document.getElementById('metric-select').value;
            const hours = document.getElementById('timerange-select').value;
            
            if (!canaryId) return;
            
            try {
                const response = await fetch(`/api/charts/${canaryId}/${metric}?hours=${hours}`);
                const chartData = await response.json();
                
                if (chartData.error) {
                    document.getElementById('chart').innerHTML = `<p>Error: ${chartData.error}</p>`;
                    return;
                }
                
                Plotly.newPlot('chart', chartData.data, chartData.layout);
                
            } catch (error) {
                console.error('Error updating chart:', error);
                document.getElementById('chart').innerHTML = '<p>Error loading chart</p>';
            }
        }
        
        async function exportData() {
            const canaryId = document.getElementById('canary-select').value;
            const hours = document.getElementById('timerange-select').value;
            
            if (!canaryId) return;
            
            const url = `/api/export/${canaryId}?hours=${hours}`;
            window.open(url, '_blank');
        }
        
        // Initialize dashboard
        loadCanaries();
        
        // Auto-refresh every 30 seconds
        setInterval(() => {
            loadCanaries();
            refreshQualityGates();
        }, 30000);
        
        // Update chart when selections change
        document.getElementById('canary-select').addEventListener('change', updateChart);
        document.getElementById('metric-select').addEventListener('change', updateChart);
        document.getElementById('timerange-select').addEventListener('change', updateChart);
    </script>
</body>
</html>
"""


def main():
    """Main entry point for the dashboard."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Production monitoring dashboard for Logos deployments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start dashboard with default settings
  python scripts/dashboard.py
  
  # Custom server configurations
  python scripts/dashboard.py \\
    --servers v5-canary=http://localhost:8080 v6-experimental=http://localhost:8081 \\
    --port 5000
  
  # Monitor specific canary only
  python scripts/dashboard.py --servers main-canary=http://localhost:8080
        """
    )
    
    parser.add_argument(
        '--servers',
        nargs='*',
        default=['v5-canary=http://localhost:8080'],
        help='Server configurations in format canary_id=url (default: v5-canary=http://localhost:8080)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='Dashboard port (default: 5000)'
    )
    
    parser.add_argument(
        '--collection-interval',
        type=int,
        default=30,
        help='Metrics collection interval in seconds (default: 30)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Configure logging level
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Parse server configurations
    server_urls = {}
    for server_config in args.servers:
        if '=' not in server_config:
            logger.error(f"Invalid server config format: {server_config}")
            continue
        
        canary_id, url = server_config.split('=', 1)
        server_urls[canary_id] = url
    
    if not server_urls:
        logger.error("No valid server configurations provided")
        return
    
    try:
        # Create metrics collector
        metrics_collector = MetricsCollector(server_urls)
        
        # Start background metrics collection
        async def collect_metrics_loop():
            while True:
                try:
                    snapshots = metrics_collector.collect_metrics()
                    logger.debug(f"Collected {len(snapshots)} metric snapshots")
                    await asyncio.sleep(args.collection_interval)
                except Exception as e:
                    logger.error("Error in metrics collection loop", error=str(e))
                    await asyncio.sleep(args.collection_interval)
        
        # Start metrics collection in background
        import threading
        def run_collection():
            asyncio.run(collect_metrics_loop())
        
        collection_thread = threading.Thread(target=run_collection, daemon=True)
        collection_thread.start()
        
        # Create and run dashboard server
        dashboard = DashboardServer(metrics_collector, args.port)
        
        logger.info("Dashboard starting", 
                   port=args.port, 
                   servers=server_urls,
                   collection_interval=args.collection_interval)
        
        dashboard.run()
        
    except KeyboardInterrupt:
        logger.info("Dashboard interrupted by user")
    except Exception as e:
        logger.error("Dashboard startup failed", error=str(e))


if __name__ == '__main__':
    main()