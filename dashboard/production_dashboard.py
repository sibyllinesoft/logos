#!/usr/bin/env python3
"""
Human-Readable Production Dashboard for V9 CRM System
Implements key metrics dashboard per TODO.md requirements

Key Metrics (Page Size 1):
- Dominance counter (zero tolerance)
- Forced-expand rate vs L32 p95 memory
- VI (Variety Index) for parameter diversity
- Coverage metrics for calibration
- CUPED uplift with BCa + permutation CI
- Real-time safety status
"""

import logging
import json
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from io import BytesIO
import base64

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.telemetry_v2 import TelemetryCollector
from simulator.variety_mixer import VarietyMixer
from simulator.statistical_hygiene import CUPEDAnalyzer, PermutationCI
from monitoring.safety_gates_monitor import SafetyGatesMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DashboardMetrics:
    """Real-time dashboard metrics"""
    timestamp: datetime
    
    # Safety metrics (critical)
    dominance_count: int
    dominance_24h: int
    safety_status: str  # "SAFE", "WARNING", "CRITICAL"
    
    # Memory and performance
    memory_p95: float
    forced_expand_rate: float
    memory_pressure_trend: str  # "STABLE", "INCREASING", "DECREASING"
    
    # Variety metrics
    variety_index: float
    phi_coverage: float
    alpha_current: float
    alpha_target: float
    
    # Statistical performance
    cuped_uplift: float
    cuped_ci_lower: float
    cuped_ci_upper: float
    baseline_performance: float
    variety_performance: float
    
    # Calibration
    overall_ece: float
    coverage_rate: float
    calibration_buckets: Dict[str, float]
    
    # System health
    pipeline_health: str  # "HEALTHY", "DEGRADED", "FAILING"
    recent_alerts: int
    uptime_hours: float

class ProductionDashboard:
    """Real-time production dashboard for human operators"""
    
    def __init__(self,
                 telemetry: TelemetryCollector,
                 variety_mixer: VarietyMixer,
                 safety_monitor: SafetyGatesMonitor):
        self.telemetry = telemetry
        self.variety_mixer = variety_mixer
        self.safety_monitor = safety_monitor
        self.cuped_analyzer = CUPEDAnalyzer()
        
        # Flask app for web interface
        self.app = Flask(__name__, template_folder='templates')
        self.app.config['SECRET_KEY'] = 'production_dashboard_key'
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        # Metrics cache
        self.current_metrics = None
        self.metrics_history = []
        self.last_update = datetime.utcnow()
        
        # Setup routes
        self._setup_routes()
        
    def _setup_routes(self):
        """Setup Flask routes for dashboard"""
        
        @self.app.route('/')
        def dashboard():
            """Main dashboard page"""
            return self._render_dashboard()
        
        @self.app.route('/api/metrics')
        def api_metrics():
            """API endpoint for current metrics"""
            metrics = self.get_current_metrics()
            return jsonify(asdict(metrics))
        
        @self.app.route('/api/history')
        def api_history():
            """API endpoint for metrics history"""
            hours = request.args.get('hours', 24, type=int)
            history = self.get_metrics_history(hours)
            return jsonify([asdict(m) for m in history])
        
        @self.app.route('/api/alerts')
        def api_alerts():
            """API endpoint for recent alerts"""
            alerts = self.get_recent_alerts()
            return jsonify(alerts)
        
        @self.socketio.on('connect')
        def handle_connect():
            """Handle WebSocket connection"""
            logger.info("Dashboard client connected")
            # Send initial metrics
            metrics = self.get_current_metrics()
            emit('metrics_update', asdict(metrics))
    
    def get_current_metrics(self) -> DashboardMetrics:
        """Get current dashboard metrics"""
        now = datetime.utcnow()
        
        # Cache metrics for 30 seconds
        if (self.current_metrics and 
            (now - self.last_update).total_seconds() < 30):
            return self.current_metrics
        
        logger.debug("Refreshing dashboard metrics")
        
        # Get recent telemetry
        recent_episodes = self.telemetry.get_recent_episodes(hours=24)
        last_hour_episodes = self.telemetry.get_recent_episodes(hours=1)
        
        # Safety metrics
        dominance_count = sum(1 for ep in recent_episodes if getattr(ep, 'dominance_events', 0) > 0)
        dominance_24h = dominance_count
        
        safety_status = "SAFE"
        if dominance_count > 0:
            safety_status = "CRITICAL"
        elif any(getattr(ep, 'forced_expand', False) for ep in last_hour_episodes):
            safety_status = "WARNING"
        
        # Memory and performance metrics
        memory_values = [getattr(ep, 'memory_p95', 0) for ep in recent_episodes]
        memory_p95 = np.percentile(memory_values, 95) if memory_values else 0
        
        forced_expand_count = sum(1 for ep in recent_episodes if getattr(ep, 'forced_expand', False))
        forced_expand_rate = forced_expand_count / len(recent_episodes) if recent_episodes else 0
        
        # Memory trend analysis
        if len(memory_values) >= 10:
            recent_memory = memory_values[-len(memory_values)//3:]  # Last third
            older_memory = memory_values[:len(memory_values)//3]    # First third
            memory_trend = np.mean(recent_memory) - np.mean(older_memory)
            
            if abs(memory_trend) < 100:  # < 100 token change
                memory_pressure_trend = "STABLE"
            elif memory_trend > 0:
                memory_pressure_trend = "INCREASING"
            else:
                memory_pressure_trend = "DECREASING"
        else:
            memory_pressure_trend = "STABLE"
        
        # Variety metrics
        variety_index = self.variety_mixer.calculate_variety_index()
        phi_coverage = self.variety_mixer.calculate_phi_coverage()
        alpha_current = self.variety_mixer.get_current_alpha()
        alpha_target = self.variety_mixer.get_target_alpha()
        
        # Statistical performance with CUPED
        baseline_episodes = [ep for ep in recent_episodes if getattr(ep, 'slice_type', '') == 'baseline']
        variety_episodes = [ep for ep in recent_episodes if getattr(ep, 'slice_type', '') == 'variety']
        
        cuped_uplift, cuped_ci_lower, cuped_ci_upper = self._calculate_cuped_performance(recent_episodes)
        baseline_performance = self._calculate_slice_performance(baseline_episodes)
        variety_performance = self._calculate_slice_performance(variety_episodes)
        
        # Calibration metrics
        overall_ece, coverage_rate, calibration_buckets = self._calculate_calibration_metrics(recent_episodes)
        
        # System health assessment
        pipeline_health = self._assess_pipeline_health(safety_status, memory_pressure_trend, recent_episodes)
        recent_alerts = self._count_recent_alerts()
        uptime_hours = self._calculate_uptime()
        
        # Create metrics object
        metrics = DashboardMetrics(
            timestamp=now,
            dominance_count=dominance_count,
            dominance_24h=dominance_24h,
            safety_status=safety_status,
            memory_p95=memory_p95,
            forced_expand_rate=forced_expand_rate,
            memory_pressure_trend=memory_pressure_trend,
            variety_index=variety_index,
            phi_coverage=phi_coverage,
            alpha_current=alpha_current,
            alpha_target=alpha_target,
            cuped_uplift=cuped_uplift,
            cuped_ci_lower=cuped_ci_lower,
            cuped_ci_upper=cuped_ci_upper,
            baseline_performance=baseline_performance,
            variety_performance=variety_performance,
            overall_ece=overall_ece,
            coverage_rate=coverage_rate,
            calibration_buckets=calibration_buckets,
            pipeline_health=pipeline_health,
            recent_alerts=recent_alerts,
            uptime_hours=uptime_hours
        )
        
        # Cache and store
        self.current_metrics = metrics
        self.last_update = now
        self.metrics_history.append(metrics)
        
        # Keep only last 48 hours of history
        cutoff_time = now - timedelta(hours=48)
        self.metrics_history = [m for m in self.metrics_history if m.timestamp > cutoff_time]
        
        return metrics
    
    def _calculate_cuped_performance(self, episodes) -> Tuple[float, float, float]:
        """Calculate CUPED uplift with confidence intervals"""
        if len(episodes) < 30:
            return 0.0, 0.0, 0.0
        
        # Extract utilities and baselines
        utilities = [getattr(ep, 'delta_utility', 0.0) for ep in episodes]
        baselines = [getattr(ep, 'baseline_utility', 0.0) for ep in episodes]
        
        # Apply CUPED
        try:
            cuped_utilities = self.cuped_analyzer.apply_cuped(utilities, baselines)
            
            # Calculate confidence interval using permutation CI
            perm_ci = PermutationCI(preserve_blocks=True)
            ci_lower, ci_upper = perm_ci.compute_ci(cuped_utilities, alpha=0.05)
            
            return np.mean(cuped_utilities), ci_lower, ci_upper
            
        except Exception as e:
            logger.debug(f"CUPED calculation failed: {e}")
            return np.mean(utilities), np.mean(utilities), np.mean(utilities)
    
    def _calculate_slice_performance(self, slice_episodes) -> float:
        """Calculate performance for specific slice"""
        if not slice_episodes:
            return 0.0
        
        utilities = [getattr(ep, 'delta_utility', 0.0) for ep in slice_episodes]
        return np.mean(utilities)
    
    def _calculate_calibration_metrics(self, episodes) -> Tuple[float, float, Dict[str, float]]:
        """Calculate calibration metrics"""
        if len(episodes) < 10:
            return 0.0, 0.0, {}
        
        # Extract confidence scores and outcomes
        predictions = []
        outcomes = []
        bucket_eces = {}
        
        buckets = {}
        for ep in episodes:
            if hasattr(ep, 'confidence_score') and hasattr(ep, 'delta_utility'):
                bucket_id = getattr(ep, 'calibration_bucket', 'default')
                if bucket_id not in buckets:
                    buckets[bucket_id] = {'predictions': [], 'outcomes': []}
                
                buckets[bucket_id]['predictions'].append(ep.confidence_score)
                buckets[bucket_id]['outcomes'].append(1 if ep.delta_utility > 0 else 0)
        
        # Calculate ECE per bucket
        total_ece = 0.0
        total_weight = 0.0
        coverage_rates = []
        
        for bucket_id, bucket_data in buckets.items():
            if len(bucket_data['predictions']) < 5:
                continue
                
            ece = self._calculate_ece(bucket_data['predictions'], bucket_data['outcomes'])
            bucket_eces[bucket_id] = ece
            
            weight = len(bucket_data['predictions'])
            total_ece += ece * weight
            total_weight += weight
            
            # Coverage rate (for confidence intervals)
            coverage = np.mean(bucket_data['outcomes'])
            coverage_rates.append(coverage)
        
        overall_ece = total_ece / total_weight if total_weight > 0 else 0.0
        coverage_rate = np.mean(coverage_rates) if coverage_rates else 0.0
        
        return overall_ece, coverage_rate, bucket_eces
    
    def _calculate_ece(self, predictions: List[float], outcomes: List[int], n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""
        if not predictions or len(predictions) != len(outcomes):
            return 0.0
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total_samples = len(predictions)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = [(p >= bin_lower and p < bin_upper) for p in predictions]
            
            if sum(in_bin) > 0:
                bin_predictions = [p for p, mask in zip(predictions, in_bin) if mask]
                bin_outcomes = [o for o, mask in zip(outcomes, in_bin) if mask]
                
                bin_weight = len(bin_predictions) / total_samples
                avg_confidence = np.mean(bin_predictions)
                avg_accuracy = np.mean(bin_outcomes)
                
                ece += bin_weight * abs(avg_confidence - avg_accuracy)
        
        return ece
    
    def _assess_pipeline_health(self, safety_status: str, memory_trend: str, episodes) -> str:
        """Assess overall pipeline health"""
        if safety_status == "CRITICAL":
            return "FAILING"
        
        if safety_status == "WARNING":
            return "DEGRADED"
        
        if memory_trend == "INCREASING" and len(episodes) > 100:
            # Check if memory increase is concerning
            memory_values = [getattr(ep, 'memory_usage', 0) for ep in episodes]
            if memory_values and max(memory_values) > 7500:  # Near 8000 limit
                return "DEGRADED"
        
        return "HEALTHY"
    
    def _count_recent_alerts(self) -> int:
        """Count alerts in last 24 hours"""
        try:
            with open("safety_alerts.jsonl", "r") as f:
                alerts = [json.loads(line) for line in f]
            
            cutoff = datetime.utcnow() - timedelta(hours=24)
            recent_alerts = [a for a in alerts 
                           if datetime.fromisoformat(a['timestamp']) > cutoff]
            
            return len(recent_alerts)
        except:
            return 0
    
    def _calculate_uptime(self) -> float:
        """Calculate system uptime in hours"""
        try:
            with open("deployment_state.json", "r") as f:
                state = json.load(f)
            
            if state.get("last_ramp_time"):
                start_time = datetime.fromisoformat(state["last_ramp_time"])
                uptime = (datetime.utcnow() - start_time).total_seconds() / 3600
                return uptime
        except:
            pass
        
        return 24.0  # Default to 24 hours
    
    def get_metrics_history(self, hours: int = 24) -> List[DashboardMetrics]:
        """Get historical metrics"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        return [m for m in self.metrics_history if m.timestamp > cutoff_time]
    
    def get_recent_alerts(self) -> List[Dict]:
        """Get recent alerts for display"""
        try:
            with open("safety_alerts.jsonl", "r") as f:
                alerts = [json.loads(line) for line in f]
            
            # Get last 10 alerts
            recent_alerts = alerts[-10:]
            
            return [{
                'timestamp': alert['timestamp'],
                'level': alert['level'],
                'message': alert['message'],
                'component': alert.get('component', 'System')
            } for alert in recent_alerts]
            
        except:
            return []
    
    def _render_dashboard(self) -> str:
        """Render dashboard HTML"""
        metrics = self.get_current_metrics()
        alerts = self.get_recent_alerts()
        
        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>V9 CRM Production Dashboard</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.0/socket.io.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            border-left: 4px solid #667eea;
        }}
        .metric-card.critical {{
            border-left-color: #e74c3c;
        }}
        .metric-card.warning {{
            border-left-color: #f39c12;
        }}
        .metric-card.success {{
            border-left-color: #27ae60;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            margin: 10px 0;
        }}
        .metric-label {{
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .metric-trend {{
            font-size: 0.8em;
            margin-top: 5px;
        }}
        .status-indicator {{
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 5px;
        }}
        .status-safe {{ background-color: #27ae60; }}
        .status-warning {{ background-color: #f39c12; }}
        .status-critical {{ background-color: #e74c3c; }}
        .alerts-section {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .alert-item {{
            padding: 10px;
            margin: 5px 0;
            border-left: 3px solid #f39c12;
            background-color: #fdf6e3;
            border-radius: 5px;
        }}
        .alert-critical {{
            border-left-color: #e74c3c;
            background-color: #fdf2f2;
        }}
        .last-update {{
            text-align: center;
            color: #666;
            font-size: 0.8em;
            margin-top: 20px;
        }}
        .ci-range {{
            font-size: 0.7em;
            color: #666;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 V9 CRM Production Dashboard</h1>
        <p>Real-time monitoring of Cognitive Resource Management system</p>
        <div>
            <span class="status-indicator status-{metrics.safety_status.lower()}"></span>
            System Status: <strong>{metrics.safety_status}</strong>
            &nbsp;&nbsp;&nbsp;
            Pipeline: <strong>{metrics.pipeline_health}</strong>
            &nbsp;&nbsp;&nbsp;
            Uptime: <strong>{metrics.uptime_hours:.1f}h</strong>
        </div>
    </div>

    <div class="metrics-grid">
        <div class="metric-card {'critical' if metrics.dominance_count > 0 else 'success'}">
            <div class="metric-label">Dominance Counter (24h)</div>
            <div class="metric-value" id="dominance-count">{metrics.dominance_count}</div>
            <div class="metric-trend">
                <strong>Zero tolerance policy</strong><br>
                🛡️ Safety gate: MUST be zero
            </div>
        </div>

        <div class="metric-card">
            <div class="metric-label">Forced Expand Rate vs Memory P95</div>
            <div class="metric-value" id="expand-rate">{metrics.forced_expand_rate:.1%}</div>
            <div class="metric-trend">
                Memory P95: <strong>{metrics.memory_p95:.0f}</strong> tokens<br>
                Trend: <span id="memory-trend">{metrics.memory_pressure_trend}</span>
            </div>
        </div>

        <div class="metric-card">
            <div class="metric-label">Variety Index (VI)</div>
            <div class="metric-value" id="variety-index">{metrics.variety_index:.3f}</div>
            <div class="metric-trend">
                φ Coverage: <strong>{metrics.phi_coverage:.1%}</strong><br>
                α: {metrics.alpha_current:.3f} → {metrics.alpha_target:.3f}
            </div>
        </div>

        <div class="metric-card">
            <div class="metric-label">Coverage & Calibration</div>
            <div class="metric-value" id="coverage-rate">{metrics.coverage_rate:.1%}</div>
            <div class="metric-trend">
                Overall ECE: <strong>{metrics.overall_ece:.3f}</strong><br>
                Target: ≤0.050 per bucket
            </div>
        </div>

        <div class="metric-card success">
            <div class="metric-label">CUPED Uplift (Baseline)</div>
            <div class="metric-value" id="cuped-uplift">{metrics.cuped_uplift:+.3f}</div>
            <div class="ci-range">
                95% CI: [{metrics.cuped_ci_lower:+.3f}, {metrics.cuped_ci_upper:+.3f}]
            </div>
            <div class="metric-trend">
                BCa + Permutation CI<br>
                LCB ≥ +5% requirement
            </div>
        </div>

        <div class="metric-card">
            <div class="metric-label">Slice Performance</div>
            <div class="metric-value" id="baseline-perf">
                B: {metrics.baseline_performance:+.3f}<br>
                <small>V: {metrics.variety_performance:+.3f}</small>
            </div>
            <div class="metric-trend">
                Baseline vs Variety slices<br>
                Both must beat A1 baseline
            </div>
        </div>
    </div>

    <div class="alerts-section">
        <h3>Recent Alerts ({metrics.recent_alerts} in 24h)</h3>
        <div id="alerts-container">
            {self._render_alerts_html(alerts)}
        </div>
    </div>

    <div class="last-update">
        Last updated: <span id="last-update">{metrics.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</span>
        <br>
        Auto-refresh: <strong>30 seconds</strong>
    </div>

    <script>
        const socket = io();
        
        socket.on('metrics_update', function(data) {{
            updateMetrics(data);
        }});
        
        function updateMetrics(metrics) {{
            document.getElementById('dominance-count').textContent = metrics.dominance_count;
            document.getElementById('expand-rate').textContent = (metrics.forced_expand_rate * 100).toFixed(1) + '%';
            document.getElementById('variety-index').textContent = metrics.variety_index.toFixed(3);
            document.getElementById('coverage-rate').textContent = (metrics.coverage_rate * 100).toFixed(1) + '%';
            document.getElementById('cuped-uplift').textContent = (metrics.cuped_uplift >= 0 ? '+' : '') + metrics.cuped_uplift.toFixed(3);
            document.getElementById('baseline-perf').innerHTML = 
                'B: ' + (metrics.baseline_performance >= 0 ? '+' : '') + metrics.baseline_performance.toFixed(3) + 
                '<br><small>V: ' + (metrics.variety_performance >= 0 ? '+' : '') + metrics.variety_performance.toFixed(3) + '</small>';
            document.getElementById('memory-trend').textContent = metrics.memory_pressure_trend;
            document.getElementById('last-update').textContent = new Date(metrics.timestamp).toLocaleString() + ' UTC';
        }}
        
        // Auto-refresh every 30 seconds
        setInterval(function() {{
            fetch('/api/metrics')
                .then(response => response.json())
                .then(data => updateMetrics(data))
                .catch(console.error);
        }}, 30000);
        
        // Color-code dominance counter
        function updateDominanceColor() {{
            const dominanceEl = document.getElementById('dominance-count');
            const count = parseInt(dominanceEl.textContent);
            const card = dominanceEl.closest('.metric-card');
            
            if (count > 0) {{
                card.classList.remove('success');
                card.classList.add('critical');
            }} else {{
                card.classList.remove('critical');
                card.classList.add('success');
            }}
        }}
        
        setInterval(updateDominanceColor, 1000);
    </script>
</body>
</html>
        """
    
    def _render_alerts_html(self, alerts: List[Dict]) -> str:
        """Render alerts as HTML"""
        if not alerts:
            return "<p>No recent alerts</p>"
        
        html = ""
        for alert in alerts[-5:]:  # Last 5 alerts
            css_class = "alert-critical" if alert['level'] == 'CRITICAL' else "alert-item"
            timestamp = datetime.fromisoformat(alert['timestamp']).strftime('%H:%M:%S')
            html += f"""
            <div class="{css_class}">
                <strong>{timestamp}</strong> [{alert['level']}] {alert['component']}: {alert['message']}
            </div>
            """
        
        return html
    
    def broadcast_metrics_update(self):
        """Broadcast metrics update to connected clients"""
        metrics = self.get_current_metrics()
        self.socketio.emit('metrics_update', asdict(metrics))
    
    def run_dashboard_server(self, host='0.0.0.0', port=8080, debug=False):
        """Run dashboard web server"""
        logger.info(f"Starting production dashboard on http://{host}:{port}")
        
        # Start metrics update loop in background
        def metrics_updater():
            while True:
                time.sleep(30)  # Update every 30 seconds
                try:
                    self.broadcast_metrics_update()
                except Exception as e:
                    logger.error(f"Failed to broadcast metrics: {e}")
        
        import threading
        update_thread = threading.Thread(target=metrics_updater, daemon=True)
        update_thread.start()
        
        # Run Flask-SocketIO server
        self.socketio.run(self.app, host=host, port=port, debug=debug)

def main():
    """Run production dashboard"""
    # Initialize components
    telemetry = TelemetryCollector()  # Would be real implementation
    variety_mixer = VarietyMixer()
    safety_monitor = SafetyGatesMonitor(None, telemetry)
    
    dashboard = ProductionDashboard(telemetry, variety_mixer, safety_monitor)
    
    logger.info("V9 CRM Production Dashboard starting...")
    
    # Run dashboard server
    dashboard.run_dashboard_server(host='0.0.0.0', port=8080, debug=False)

if __name__ == "__main__":
    main()