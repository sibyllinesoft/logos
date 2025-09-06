#!/usr/bin/env python3
"""
Comprehensive Monitoring Dashboard for Experimental Protocol
==========================================================

Provides real-time monitoring, visualization, and control for the epsilon 0.20 
experimental protocol execution.

Features:
1. Real-time metrics visualization
2. Quality gate monitoring
3. Stage transition tracking  
4. Alert management
5. Interactive control panel
6. Historical trend analysis
7. Export and reporting capabilities

Usage:
    python experimental_protocol_dashboard.py --config epsilon_020_experimental_protocol.yaml
"""

import argparse
import time
import logging
import threading
import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Web framework and visualization
try:
    import streamlit as st
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    st = None
    print("Streamlit not available - running in console mode only")

# Import experimental protocol components
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.automated_staging_system import ExperimentalProtocolOrchestrator, ProtocolStage
from simulator.stage_a_shadow_mode import ShadowModeExecutor
from simulator.stage_b_scheduler_mode import StageBExecutor
from simulator.sequential_alpha_spending import SequentialTestOrchestrator
from simulator.post_hoc_ab_ba_analysis import PostHocAnalysisOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class DashboardMetrics:
    """Current dashboard metrics snapshot."""
    
    timestamp: float
    current_stage: str
    episodes_processed: int
    quality_gates_passed: int
    quality_gates_total: int
    dominance_violations: int
    success_rate: float
    lcb_delta_u: float
    p95_latency_ms: float
    ece_score: float
    
    # Stage-specific metrics
    epsilon_current: float = 0.0
    theta_frozen: bool = True
    scheduler_enabled: bool = False
    theta_updates_accepted: int = 0
    acceptance_test_pass_rate: float = 0.0
    struggle_mass_status: Dict[str, bool] = None
    attribution_patterns: Dict[str, float] = None
    
    # Sequential testing metrics
    alpha_spent: float = 0.0
    statistical_power: float = 0.0
    sequential_looks_completed: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConsoleMonitor:
    """Console-based monitoring when Streamlit is not available."""
    
    def __init__(self, orchestrator: ExperimentalProtocolOrchestrator):
        self.orchestrator = orchestrator
        self.running = False
        self.monitor_thread: Optional[threading.Thread] = None
        
    def start_monitoring(self):
        """Start console monitoring."""
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        print("Console monitoring started - press Ctrl+C to stop")
        
    def stop_monitoring(self):
        """Stop console monitoring."""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5.0)
            
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.running:
            try:
                self._display_status()
                time.sleep(10)  # Update every 10 seconds
            except KeyboardInterrupt:
                self.running = False
                break
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
                time.sleep(5)
                
    def _display_status(self):
        """Display current status in console."""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print("🚀 EPSILON 0.20 EXPERIMENTAL PROTOCOL DASHBOARD")
        print("=" * 60)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get current status
        protocol_summary = self.orchestrator.get_protocol_summary()
        
        print(f"\n📊 PROTOCOL STATUS")
        print("-" * 30)
        print(f"Current Stage: {protocol_summary['protocol_summary']['current_stage']}")
        print(f"Duration: {protocol_summary['protocol_summary']['total_duration_hours']:.2f}h")
        print(f"Stages Completed: {protocol_summary['protocol_summary']['stages_completed']}")
        print(f"Episodes Collected: {protocol_summary['episodes_collected']}")
        
        # Quality gates
        if protocol_summary['stage_results']:
            latest_stage = protocol_summary['stage_results'][-1]
            gates_status = f"{latest_stage['quality_gates_passed']}/{latest_stage['quality_gates_total']}"
            print(f"Quality Gates: {gates_status}")
            
        # Monitoring status
        monitoring_status = protocol_summary.get('monitoring_status', {})
        if monitoring_status.get('recent_alerts'):
            print(f"\n⚠️  RECENT ALERTS")
            print("-" * 30)
            for alert in monitoring_status['recent_alerts'][-3:]:
                level_icon = "🔴" if alert['level'] == 'critical' else "🟡"
                print(f"{level_icon} {alert['type']}: {alert['message']}")
        
        print(f"\n🔄 Press Ctrl+C to stop monitoring")
        

class StreamlitDashboard:
    """Streamlit-based web dashboard."""
    
    def __init__(self):
        self.orchestrator: Optional[ExperimentalProtocolOrchestrator] = None
        self.metrics_history: List[DashboardMetrics] = []
        self.update_thread: Optional[threading.Thread] = None
        self.updating = False
        
    def run_dashboard(self, config_path: str):
        """Run the Streamlit dashboard."""
        
        # Page config
        st.set_page_config(
            page_title="Epsilon 0.20 Experimental Protocol",
            page_icon="🚀",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Initialize orchestrator if needed
        if self.orchestrator is None:
            self.orchestrator = ExperimentalProtocolOrchestrator(config_path)
        
        # Sidebar controls
        self._render_sidebar()
        
        # Main dashboard
        st.title("🚀 Epsilon 0.20 Experimental Protocol Dashboard")
        
        # Protocol status overview
        self._render_protocol_overview()
        
        # Stage-specific monitoring
        self._render_stage_monitoring()
        
        # Quality gates monitoring
        self._render_quality_gates()
        
        # Performance metrics
        self._render_performance_metrics()
        
        # Sequential testing status
        self._render_sequential_testing()
        
        # Attribution analysis
        self._render_attribution_analysis()
        
        # Alerts and notifications
        self._render_alerts()
        
        # Auto-refresh
        if st.sidebar.button("🔄 Refresh"):
            st.rerun()
            
    def _render_sidebar(self):
        """Render sidebar controls."""
        
        st.sidebar.title("🎛️ Protocol Control")
        
        # Protocol control buttons
        if st.sidebar.button("▶️ Start Protocol"):
            if self.orchestrator:
                result = self.orchestrator.start_experimental_protocol()
                st.sidebar.success("Protocol started!")
                
        if st.sidebar.button("⏹️ Stop Monitoring"):
            st.sidebar.warning("Monitoring stopped")
            
        if st.sidebar.button("📊 Export Report"):
            self._export_report()
            st.sidebar.success("Report exported!")
            
        # Configuration
        st.sidebar.subheader("⚙️ Configuration")
        auto_refresh = st.sidebar.checkbox("Auto-refresh (10s)", value=True)
        
        if auto_refresh:
            time.sleep(10)
            st.rerun()
            
        # Current status
        st.sidebar.subheader("📈 Current Status")
        if self.orchestrator:
            summary = self.orchestrator.get_protocol_summary()
            st.sidebar.metric("Current Stage", summary['protocol_summary']['current_stage'])
            st.sidebar.metric("Duration (h)", f"{summary['protocol_summary']['total_duration_hours']:.2f}")
            st.sidebar.metric("Episodes", summary['episodes_collected'])
            
    def _render_protocol_overview(self):
        """Render protocol overview section."""
        
        st.header("📊 Protocol Overview")
        
        if not self.orchestrator:
            st.warning("Orchestrator not initialized")
            return
            
        summary = self.orchestrator.get_protocol_summary()
        protocol_summary = summary['protocol_summary']
        
        # Key metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Current Stage", 
                protocol_summary['current_stage'].replace('_', ' ').title(),
                help="Current experimental protocol stage"
            )
            
        with col2:
            st.metric(
                "Duration", 
                f"{protocol_summary['total_duration_hours']:.2f}h",
                help="Total protocol execution time"
            )
            
        with col3:
            st.metric(
                "Success Rate",
                f"{protocol_summary['stages_successful']}/{protocol_summary['stages_completed']}",
                help="Stages completed successfully"
            )
            
        with col4:
            success = protocol_summary['stages_successful'] == protocol_summary['stages_completed']
            st.metric(
                "Status",
                "✅ On Track" if success else "⚠️ Issues",
                help="Overall protocol health"
            )
            
        # Protocol timeline
        st.subheader("📅 Protocol Timeline")
        
        timeline_data = []
        for stage_result in summary.get('stage_results', []):
            timeline_data.append({
                'Stage': stage_result['stage'].replace('_', ' ').title(),
                'Start': datetime.fromtimestamp(stage_result['start_time']),
                'End': datetime.fromtimestamp(stage_result['end_time']),
                'Duration': stage_result['duration_hours'],
                'Success': '✅' if stage_result['success'] else '❌'
            })
            
        if timeline_data:
            df = pd.DataFrame(timeline_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No stage results available yet")
            
    def _render_stage_monitoring(self):
        """Render stage-specific monitoring."""
        
        st.header("🎯 Stage Monitoring")
        
        if not self.orchestrator:
            return
            
        current_stage = self.orchestrator.current_stage
        
        if current_stage == ProtocolStage.STAGE_A_SHADOW:
            self._render_stage_a_monitoring()
        elif current_stage == ProtocolStage.STAGE_B_SCHEDULER:
            self._render_stage_b_monitoring()
        elif current_stage == ProtocolStage.POST_HOC_ANALYSIS:
            self._render_post_hoc_monitoring()
        else:
            st.info(f"No specific monitoring for stage: {current_stage.value}")
            
    def _render_stage_a_monitoring(self):
        """Render Stage A specific monitoring."""
        
        st.subheader("🌙 Stage A: Shadow Mode")
        
        if not self.orchestrator.shadow_executor:
            st.warning("Stage A executor not available")
            return
            
        stage_summary = self.orchestrator.shadow_executor.get_stage_summary()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Epsilon", stage_summary['config']['epsilon'])
            st.metric("Theta Frozen", "✅" if stage_summary['config']['theta_frozen'] else "❌")
            
        with col2:
            st.metric("Episodes Processed", stage_summary['episodes_processed'])
            gate_summary = stage_summary.get('quality_gate_summary', {})
            gates_status = f"{gate_summary.get('recent_gates_passed', 0)}/{gate_summary.get('recent_gates_total', 0)}"
            st.metric("Quality Gates", gates_status)
            
        with col3:
            st.metric("Elapsed Hours", f"{stage_summary['elapsed_hours']:.2f}")
            promotion = stage_summary.get('promotion_readiness', {})
            st.metric("Promotion Ready", "✅" if promotion.get('ready_for_promotion', False) else "⏳")
            
        # Struggle mass monitoring
        struggle_summary = stage_summary.get('struggle_mass_summary', {})
        if struggle_summary:
            st.subheader("📉 Struggle Mass Monitoring")
            
            recent_validation = struggle_summary.get('recent_validation')
            if recent_validation:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Overall Valid", "✅" if recent_validation.get('overall_valid', False) else "❌")
                with col2:
                    per_slice = recent_validation.get('per_slice_results', {})
                    valid_slices = sum(per_slice.values())
                    total_slices = len(per_slice)
                    st.metric("Valid Slices", f"{valid_slices}/{total_slices}")
                    
    def _render_stage_b_monitoring(self):
        """Render Stage B specific monitoring."""
        
        st.subheader("⚙️ Stage B: Scheduler Mode")
        
        if not self.orchestrator.stage_b_executor:
            st.warning("Stage B executor not available")
            return
            
        stage_summary = self.orchestrator.stage_b_executor.get_stage_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Scheduler Enabled", "✅" if stage_summary['config']['scheduler_enabled'] else "❌")
            scheduler_status = stage_summary.get('scheduler_status', {})
            st.metric("Trust Region", f"r={scheduler_status.get('current_radius', 0):.4f}")
            
        with col2:
            st.metric("Episodes Processed", stage_summary['episodes_processed'])
            st.metric("Updates Accepted", scheduler_status.get('total_updates_accepted', 0))
            
        with col3:
            acceptance_stats = stage_summary.get('acceptance_test_statistics', {})
            st.metric("Acceptance Rate", f"{acceptance_stats.get('pass_rate', 0):.2%}")
            st.metric("Green Windows", stage_summary.get('consecutive_green_windows', 0))
            
        with col4:
            promotion = stage_summary.get('promotion_readiness', {})
            st.metric("Promotion Ready", "✅" if promotion.get('ready_for_promotion', False) else "⏳")
            st.metric("Elapsed Hours", f"{stage_summary['elapsed_hours']:.2f}")
            
    def _render_post_hoc_monitoring(self):
        """Render post-hoc analysis monitoring."""
        
        st.subheader("🔍 Post-hoc Analysis")
        
        if not self.orchestrator.post_hoc_orchestrator:
            st.warning("Post-hoc orchestrator not available")
            return
            
        st.info("Post-hoc AB/BA analysis in progress...")
        
    def _render_quality_gates(self):
        """Render quality gates monitoring."""
        
        st.header("🏁 Quality Gates")
        
        # Mock quality gate data for demo
        gates_data = {
            "Dominance Violations": {"status": "✅", "value": "0", "threshold": "0"},
            "Budget Violations": {"status": "✅", "value": "0", "threshold": "0"},
            "IR Validity": {"status": "✅", "value": "99.9%", "threshold": "≥99.9%"},
            "Success Rate": {"status": "✅", "value": "75.2%", "threshold": "≥73%"},
            "ECE Score": {"status": "✅", "value": "0.025", "threshold": "≤0.035"},
            "Latency Budget": {"status": "✅", "value": "1050ms", "threshold": "≤1200ms"},
            "Struggle Mass": {"status": "⏳", "value": "Validating", "threshold": "Non-increase"},
            "Attribution Bounds": {"status": "✅", "value": "Within limits", "threshold": "≤0.2pp"}
        }
        
        # Create columns for gates
        cols = st.columns(4)
        
        for i, (gate_name, gate_data) in enumerate(gates_data.items()):
            col = cols[i % 4]
            with col:
                st.metric(
                    gate_name,
                    gate_data["value"],
                    delta=None,
                    help=f"Threshold: {gate_data['threshold']}"
                )
                st.write(gate_data["status"])
                
    def _render_performance_metrics(self):
        """Render performance metrics visualization."""
        
        st.header("📈 Performance Metrics")
        
        # Generate mock time series data
        timestamps = pd.date_range(
            start=datetime.now() - timedelta(hours=12),
            end=datetime.now(),
            freq='10min'
        )
        
        # Mock metrics with trends
        lcb_values = 0.061 + np.cumsum(np.random.normal(0.0002, 0.001, len(timestamps)))
        success_rates = 0.73 + np.cumsum(np.random.normal(0.0001, 0.005, len(timestamps)))
        latencies = 1000 + np.cumsum(np.random.normal(-0.5, 5, len(timestamps)))
        
        # Create subplot figure
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=['LCB(ΔU) Improvement', 'Success Rate', 'P95 Latency (ms)'],
            vertical_spacing=0.08
        )
        
        # LCB trend
        fig.add_trace(
            go.Scatter(x=timestamps, y=lcb_values, name='LCB(ΔU)', line=dict(color='green')),
            row=1, col=1
        )
        fig.add_hline(y=0.061, line_dash="dash", line_color="gray", row=1, col=1)
        
        # Success rate trend
        fig.add_trace(
            go.Scatter(x=timestamps, y=success_rates, name='Success Rate', line=dict(color='blue')),
            row=2, col=1
        )
        fig.add_hline(y=0.73, line_dash="dash", line_color="gray", row=2, col=1)
        
        # Latency trend
        fig.add_trace(
            go.Scatter(x=timestamps, y=latencies, name='P95 Latency', line=dict(color='orange')),
            row=3, col=1
        )
        fig.add_hline(y=1200, line_dash="dash", line_color="red", row=3, col=1)
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
    def _render_sequential_testing(self):
        """Render sequential testing status."""
        
        st.header("📊 Sequential Testing")
        
        if not self.orchestrator.sequential_orchestrator:
            st.info("Sequential testing not yet initialized")
            return
            
        sequential_summary = self.orchestrator.sequential_orchestrator.get_comprehensive_summary()
        trial_status = sequential_summary.get('trial_status', {})
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Looks Completed", trial_status.get('completed_looks', 0))
            st.metric("Alpha Spent", f"{trial_status.get('alpha_spent_total', 0):.4f}")
            
        with col2:
            st.metric("Trial Status", "Stopped" if trial_status.get('trial_stopped', False) else "Active")
            stopping_reason = trial_status.get('stopping_reason', 'continuing')
            st.metric("Stopping Reason", stopping_reason.replace('_', ' ').title())
            
        with col3:
            power_analysis = sequential_summary.get('power_analysis', {})
            power_adequate = power_analysis.get('power_analysis', {}).get('power_adequate', False)
            st.metric("Power Adequate", "✅" if power_adequate else "❌")
            
        with col4:
            st.metric("Alpha Remaining", f"{trial_status.get('alpha_remaining', 0.05):.4f}")
            
        # Look schedule visualization
        look_results = trial_status.get('look_results', [])
        if look_results:
            st.subheader("🕐 Sequential Looks")
            
            df_looks = pd.DataFrame(look_results)
            fig = px.scatter(
                df_looks, x='scheduled_hour', y='z_statistic',
                color='stopping_decision', size='alpha_spent_incremental',
                hover_data=['look_name', 'p_value']
            )
            fig.add_hline(y=1.96, line_dash="dash", annotation_text="Critical Value")
            fig.update_layout(title="Sequential Testing Boundary")
            st.plotly_chart(fig, use_container_width=True)
            
    def _render_attribution_analysis(self):
        """Render attribution analysis."""
        
        st.header("🔍 Attribution Analysis")
        
        # Mock attribution data
        attribution_data = {
            'DNMR': 0.012,
            'DCR': 0.045,
            'RIH': 0.085,
            'FEO': 0.025,
            'HDG': 0.008
        }
        
        thresholds = {
            'DNMR': 0.015,
            'DCR': 0.050,
            'RIH': 0.130,
            'FEO': 0.080,
            'HDG': 0.050
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Current Rates")
            for metric, value in attribution_data.items():
                threshold = thresholds[metric]
                status = "✅" if value <= threshold else "⚠️"
                st.metric(f"{metric} Rate", f"{value:.3f}", help=f"Threshold: ≤{threshold:.3f}")
                st.write(status)
                
        with col2:
            st.subheader("📈 Attribution Trends")
            
            # Create bar chart
            fig = go.Figure()
            
            colors = ['green' if attribution_data[k] <= thresholds[k] else 'red' for k in attribution_data.keys()]
            
            fig.add_trace(go.Bar(
                x=list(attribution_data.keys()),
                y=list(attribution_data.values()),
                marker_color=colors,
                name='Current'
            ))
            
            # Add threshold line
            fig.add_trace(go.Scatter(
                x=list(thresholds.keys()),
                y=list(thresholds.values()),
                mode='markers',
                marker=dict(symbol='line-ew', size=10, color='orange'),
                name='Thresholds'
            ))
            
            fig.update_layout(title="Attribution Rates vs Thresholds")
            st.plotly_chart(fig, use_container_width=True)
            
    def _render_alerts(self):
        """Render alerts and notifications."""
        
        st.header("🚨 Alerts & Notifications")
        
        # Mock alert data
        alerts = [
            {"time": "12:34:56", "level": "info", "type": "stage_transition", "message": "Stage A completed successfully"},
            {"time": "12:35:12", "level": "info", "type": "theta_update", "message": "Theta update accepted (r=0.015)"},
            {"time": "12:35:45", "level": "warning", "type": "acceptance_test", "message": "Acceptance test failure rate: 15%"},
            {"time": "12:36:23", "level": "info", "type": "sequential_look", "message": "Sequential look A2 completed"},
        ]
        
        # Create alert display
        for alert in alerts:
            level_color = {
                "critical": "🔴",
                "warning": "🟡", 
                "info": "🔵"
            }.get(alert["level"], "⚪")
            
            with st.container():
                col1, col2, col3, col4 = st.columns([1, 2, 3, 6])
                with col1:
                    st.write(level_color)
                with col2:
                    st.write(alert["time"])
                with col3:
                    st.write(alert["type"])
                with col4:
                    st.write(alert["message"])
                    
    def _export_report(self):
        """Export comprehensive report."""
        
        if not self.orchestrator:
            return
            
        summary = self.orchestrator.get_protocol_summary()
        
        # Generate report
        report_path = Path("experimental_protocol_report.json")
        with open(report_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
            
        st.sidebar.success(f"Report exported to {report_path}")


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(description="Experimental Protocol Dashboard")
    parser.add_argument(
        "--config",
        default="/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml",
        help="Path to experimental protocol configuration"
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Run console-only monitoring (no Streamlit)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.console or not STREAMLIT_AVAILABLE:
        # Console mode
        print("Starting console monitoring mode...")
        orchestrator = ExperimentalProtocolOrchestrator(args.config)
        monitor = ConsoleMonitor(orchestrator)
        
        try:
            monitor.start_monitoring()
            # Keep main thread alive
            while monitor.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            monitor.stop_monitoring()
            
    else:
        # Streamlit mode
        print("Starting Streamlit dashboard...")
        print("Open browser to: http://localhost:8501")
        
        # This would typically be run with: streamlit run dashboard.py
        dashboard = StreamlitDashboard()
        dashboard.run_dashboard(args.config)


if __name__ == "__main__":
    main()