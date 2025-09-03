#!/usr/bin/env python3
"""
Real-time 2-Arm Canary Monitor

Implements 15-minute update cycles with:
- BCa bootstrap confidence intervals on CUPED uplift
- Safety dashboard with dominance counter
- Forced-expand rate and pressure CDF monitoring  
- Real-time decisioning for promotion/abort
"""

import os
import sys
import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from collections import deque, defaultdict
import queue
import signal

# Import our custom modules
sys.path.append(str(Path(__file__).parent))
from cuped_analyzer import CUPEDAnalyzer, BootstrapResult
from safety_monitor import SafetyMonitor, SafetyStatus
from canary_router_2arm import CanaryRouter

@dataclass
class MonitoringMetrics:
    """Real-time monitoring metrics for a time window."""
    timestamp: datetime
    window_minutes: int
    arm_A0_episodes: int
    arm_A1_episodes: int
    raw_uplift: float
    cuped_uplift: float
    bootstrap_ci: BootstrapResult
    dominance_violations: int
    forced_expand_rate: float
    memory_pressure_p95: float
    safety_status: SafetyStatus
    
@dataclass  
class PromotionDecision:
    """Final promotion decision with criteria evaluation."""
    timestamp: datetime
    decision: str  # "PROMOTE", "CONTINUE", "ABORT"
    dominance_violations: int
    slos_clean: bool
    lcb_cuped_uplift: float
    meets_threshold: bool
    confidence_level: float
    reasoning: List[str]

class RealtimeMonitor:
    """Real-time 2-arm canary monitoring system."""
    
    def __init__(self, config_file: str, output_dir: str = "artifacts/canary/realtime"):
        """Initialize real-time monitor."""
        self.config_file = Path(config_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load configuration
        with open(self.config_file, 'r') as f:
            import yaml
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.cuped_analyzer = CUPEDAnalyzer(baseline_duration_minutes=30)
        self.safety_monitor = SafetyMonitor(str(config_file))
        
        # Monitoring state
        self.monitoring_active = False
        self.start_time: Optional[datetime] = None
        self.baseline_collected = False
        
        # Data collection
        self.episode_data: Dict[str, deque] = {
            'A0': deque(maxlen=10000),  # Last 10k episodes per arm
            'A1': deque(maxlen=10000)
        }
        self.baseline_data: List[Dict[str, Any]] = []
        
        # Monitoring windows (15-minute intervals)
        self.update_interval_minutes = self.config['canary_config']['monitoring']['update_interval_minutes']
        self.monitoring_windows: List[MonitoringMetrics] = []
        
        # Safety callbacks
        self.safety_monitor.set_kill_switch_callback(self._handle_kill_switch)
        self.safety_monitor.set_alert_callback(self._handle_safety_alert)
        
        # Control threads
        self.monitoring_thread: Optional[threading.Thread] = None
        self.data_collection_thread: Optional[threading.Thread] = None
        self.episode_queue = queue.Queue()
        
        # Shutdown handling
        self.shutdown_requested = False
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print(f"📊 Real-time Monitor initialized")
        print(f"Update interval: {self.update_interval_minutes} minutes")
        print(f"Output directory: {self.output_dir}")
    
    def start_monitoring(self, duration_hours: float = 3.0):
        """Start the complete 3-hour canary monitoring process."""
        print(f"🚀 Starting 2-arm canary monitoring ({duration_hours}h)")
        
        self.start_time = datetime.now()
        self.monitoring_active = True
        
        # Phase 1: Baseline collection (30 minutes)
        print("\n📋 Phase 1: Baseline Collection (30 minutes A0-only)")
        self._collect_baseline_phase()
        
        # Phase 2: Canary monitoring (3 hours)
        print(f"\n🎯 Phase 2: 2-Arm Canary Monitoring ({duration_hours}h)")
        self._start_canary_phase(duration_hours)
        
        # Phase 3: Final decision
        print("\n🏁 Phase 3: Final Promotion Decision")
        final_decision = self._make_final_decision()
        
        return final_decision
    
    def _collect_baseline_phase(self):
        """Collect 30-minute baseline for CUPED model fitting."""
        baseline_duration = timedelta(minutes=30)
        baseline_start = datetime.now()
        
        print(f"🔍 Collecting baseline data from {baseline_start.strftime('%H:%M:%S')}")
        
        # Simulate baseline data collection
        while datetime.now() - baseline_start < baseline_duration:
            if self.shutdown_requested:
                break
                
            # Simulate A0-only episodes (5 per minute average)
            episode_data = self._simulate_baseline_episode()
            self.baseline_data.append(episode_data)
            
            time.sleep(12)  # 5 episodes per minute = 12s per episode
            
            if len(self.baseline_data) % 25 == 0:  # Every 5 minutes
                elapsed = datetime.now() - baseline_start
                print(f"  Baseline progress: {len(self.baseline_data)} episodes ({elapsed.seconds//60}m)")
        
        # Fit CUPED model
        print(f"✅ Baseline collection complete: {len(self.baseline_data)} episodes")
        self.cuped_analyzer.collect_baseline_covariates(self.baseline_data)
        self.cuped_analyzer.fit_cuped_model()
        self.baseline_collected = True
        
        # Save baseline model
        baseline_file = self.output_dir / f"cuped_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.cuped_analyzer.save_cuped_model(str(baseline_file))
    
    def _start_canary_phase(self, duration_hours: float):
        """Start the main canary monitoring phase."""
        if not self.baseline_collected:
            raise ValueError("Baseline must be collected before starting canary phase")
        
        # Start data collection thread
        self.data_collection_thread = threading.Thread(
            target=self._data_collection_loop, 
            daemon=True
        )
        self.data_collection_thread.start()
        
        # Start safety monitoring
        self.safety_monitor.start_monitoring(check_interval=30.0)
        
        # Start monitoring windows
        self.monitoring_thread = threading.Thread(
            target=self._monitoring_loop,
            args=(duration_hours,),
            daemon=True
        )
        self.monitoring_thread.start()
        
        # Wait for completion
        if self.monitoring_thread:
            self.monitoring_thread.join()
    
    def _data_collection_loop(self):
        """Background thread for collecting episode data."""
        print("🔄 Data collection thread started")
        
        while self.monitoring_active and not self.shutdown_requested:
            try:
                # Simulate episodes from both arms (50/50 split)
                for arm in ['A0', 'A1']:
                    episode_data = self._simulate_canary_episode(arm)
                    self.episode_data[arm].append(episode_data)
                    
                    # Submit to safety monitor
                    self.safety_monitor.submit_metrics({
                        'arm': arm,
                        **episode_data
                    })
                
                time.sleep(6)  # ~10 episodes per minute total (5 per arm)
                
            except Exception as e:
                print(f"❌ Data collection error: {e}")
                time.sleep(1)
        
        print("🛑 Data collection thread stopped")
    
    def _monitoring_loop(self, duration_hours: float):
        """Main monitoring loop with 15-minute intervals."""
        canary_start = datetime.now()
        canary_duration = timedelta(hours=duration_hours)
        
        print(f"🔍 Monitoring loop started - {self.update_interval_minutes}min intervals")
        
        window_count = 0
        
        while datetime.now() - canary_start < canary_duration:
            if self.shutdown_requested:
                break
            
            window_count += 1
            window_start = datetime.now()
            
            print(f"\n{'='*60}")
            print(f"📊 MONITORING WINDOW {window_count} - {window_start.strftime('%H:%M:%S')}")
            print('='*60)
            
            # Analyze current window
            try:
                metrics = self._analyze_current_window(window_start, window_count)
                self.monitoring_windows.append(metrics)
                
                # Check for early termination conditions
                if self.safety_monitor.kill_switch_active:
                    print("🛑 EARLY TERMINATION: Kill switch activated")
                    break
                
                # Save window results
                self._save_window_results(metrics, window_count)
                
                # Print summary
                self._print_window_summary(metrics, window_count)
                
            except Exception as e:
                print(f"❌ Window analysis error: {e}")
            
            # Sleep until next window
            window_duration = datetime.now() - window_start
            sleep_time = max(0, (timedelta(minutes=self.update_interval_minutes) - window_duration).total_seconds())
            
            if sleep_time > 0:
                print(f"⏳ Sleeping {sleep_time:.0f}s until next window...")
                time.sleep(sleep_time)
        
        print(f"\n🏁 Monitoring loop complete: {len(self.monitoring_windows)} windows analyzed")
    
    def _analyze_current_window(self, window_start: datetime, window_num: int) -> MonitoringMetrics:
        """Analyze metrics for the current monitoring window."""
        
        # Get recent episode data (last 15 minutes worth)
        cutoff_time = window_start - timedelta(minutes=self.update_interval_minutes)
        
        A0_recent = [ep for ep in self.episode_data['A0'] 
                     if datetime.fromisoformat(ep['timestamp']) > cutoff_time]
        A1_recent = [ep for ep in self.episode_data['A1'] 
                     if datetime.fromisoformat(ep['timestamp']) > cutoff_time]
        
        if not A0_recent or not A1_recent:
            # Not enough data yet
            return MonitoringMetrics(
                timestamp=window_start,
                window_minutes=self.update_interval_minutes,
                arm_A0_episodes=len(A0_recent),
                arm_A1_episodes=len(A1_recent),
                raw_uplift=0.0,
                cuped_uplift=0.0,
                bootstrap_ci=BootstrapResult(0.0, 0.95, 0.0, 0.0, "insufficient_data", 0),
                dominance_violations=0,
                forced_expand_rate=0.0,
                memory_pressure_p95=0.0,
                safety_status=self.safety_monitor.evaluate_safety({}, 'A1')
            )
        
        # Compute raw uplift
        A0_utilities = [ep['utility'] for ep in A0_recent]
        A1_utilities = [ep['utility'] for ep in A1_recent]
        raw_uplift = np.mean(A1_utilities) - np.mean(A0_utilities)
        
        # Compute CUPED uplift with bootstrap CI
        cuped_uplift, bootstrap_ci = self.cuped_analyzer.compute_cuped_uplift(A0_recent, A1_recent)
        
        # Safety metrics
        dominance_violations = sum(ep.get('dominance_violation', 0) for ep in A1_recent)
        forced_expand_rate = np.mean([ep.get('forced_expand', False) for ep in A1_recent])
        pressure_values = [ep.get('memory_pressure', 0) for ep in A0_recent + A1_recent]
        memory_pressure_p95 = np.percentile(pressure_values, 95) if pressure_values else 0
        
        # Safety evaluation
        safety_metrics = {
            'dominance_violations': dominance_violations,
            'ece': np.mean([ep.get('ece', 0.025) for ep in A1_recent]),
            'forgetting_rate': np.mean([ep.get('forgetting_rate', 0.0) for ep in A1_recent]),
            'memory_pressure_p95': memory_pressure_p95,
            'query_reduction': np.mean([ep.get('query_reduction', 0.0) for ep in A1_recent])
        }
        
        safety_status = self.safety_monitor.evaluate_safety(safety_metrics, 'A1')
        
        return MonitoringMetrics(
            timestamp=window_start,
            window_minutes=self.update_interval_minutes,
            arm_A0_episodes=len(A0_recent),
            arm_A1_episodes=len(A1_recent),
            raw_uplift=raw_uplift,
            cuped_uplift=cuped_uplift,
            bootstrap_ci=bootstrap_ci,
            dominance_violations=dominance_violations,
            forced_expand_rate=forced_expand_rate,
            memory_pressure_p95=memory_pressure_p95,
            safety_status=safety_status
        )
    
    def _make_final_decision(self) -> PromotionDecision:
        """Make final promotion decision based on all monitoring windows."""
        final_timestamp = datetime.now()
        
        if not self.monitoring_windows:
            return PromotionDecision(
                timestamp=final_timestamp,
                decision="ABORT",
                dominance_violations=0,
                slos_clean=False,
                lcb_cuped_uplift=0.0,
                meets_threshold=False,
                confidence_level=0.95,
                reasoning=["No monitoring data available"]
            )
        
        # Aggregate final metrics from all windows
        latest_window = self.monitoring_windows[-1]
        total_dominance_violations = sum(w.dominance_violations for w in self.monitoring_windows)
        
        # Final CUPED analysis on all data
        all_A0_data = list(self.episode_data['A0'])
        all_A1_data = list(self.episode_data['A1'])
        
        final_cuped_uplift, final_bootstrap_ci = self.cuped_analyzer.compute_cuped_uplift(
            all_A0_data, all_A1_data
        )
        
        # Promotion criteria evaluation
        dominance_ok = total_dominance_violations == 0
        slos_clean = not self.safety_monitor.kill_switch_active and latest_window.safety_status.overall_safe
        meets_threshold = final_bootstrap_ci.meets_promotion_threshold(0.05)  # LCB ≥ +5%
        
        # Decision logic
        if dominance_ok and slos_clean and meets_threshold:
            decision = "PROMOTE"
        elif self.safety_monitor.kill_switch_active or total_dominance_violations > 0:
            decision = "ABORT"
        else:
            decision = "CONTINUE"
        
        # Reasoning
        reasoning = []
        reasoning.append(f"Dominance violations: {total_dominance_violations} ({'✅ PASS' if dominance_ok else '❌ FAIL'})")
        reasoning.append(f"SLOs clean: {'✅ PASS' if slos_clean else '❌ FAIL'}")
        reasoning.append(f"LCB(ΔÛ) ≥ +5%: {'✅ PASS' if meets_threshold else '❌ FAIL'} (LCB: {final_bootstrap_ci.lower_bound:.4f})")
        reasoning.append(f"Total monitoring windows: {len(self.monitoring_windows)}")
        reasoning.append(f"Final CUPED uplift: {final_cuped_uplift:.4f}")
        reasoning.append(f"95% CI: [{final_bootstrap_ci.lower_bound:.4f}, {final_bootstrap_ci.upper_bound:.4f}]")
        
        final_decision = PromotionDecision(
            timestamp=final_timestamp,
            decision=decision,
            dominance_violations=total_dominance_violations,
            slos_clean=slos_clean,
            lcb_cuped_uplift=final_bootstrap_ci.lower_bound,
            meets_threshold=meets_threshold,
            confidence_level=final_bootstrap_ci.confidence_level,
            reasoning=reasoning
        )
        
        # Save final decision
        decision_file = self.output_dir / f"final_decision_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(decision_file, 'w') as f:
            json.dump(asdict(final_decision), f, indent=2, default=str)
        
        # Print final decision
        self._print_final_decision(final_decision)
        
        return final_decision
    
    def _print_final_decision(self, decision: PromotionDecision):
        """Print formatted final promotion decision."""
        print(f"\n{'='*70}")
        print("🏁 FINAL PROMOTION DECISION")  
        print('='*70)
        
        # Decision header
        if decision.decision == "PROMOTE":
            print("✅ DECISION: PROMOTE A1 TO PRODUCTION")
        elif decision.decision == "ABORT":
            print("❌ DECISION: ABORT - DO NOT PROMOTE")
        else:
            print("⏸️  DECISION: CONTINUE MONITORING")
        
        print(f"\nTimestamp: {decision.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Confidence Level: {decision.confidence_level:.0%}")
        
        print(f"\nPromotion Criteria:")
        print(f"  Dominance violations = 0: {'✅' if decision.dominance_violations == 0 else '❌'} ({decision.dominance_violations})")
        print(f"  SLOs clean: {'✅' if decision.slos_clean else '❌'}")
        print(f"  LCB(ΔÛ) ≥ +5%: {'✅' if decision.meets_threshold else '❌'} ({decision.lcb_cuped_uplift:.4f})")
        
        print(f"\nReasoning:")
        for i, reason in enumerate(decision.reasoning, 1):
            print(f"  {i}. {reason}")
        
        print('='*70)
    
    def _simulate_baseline_episode(self) -> Dict[str, Any]:
        """Simulate a baseline episode for CUPED model fitting."""
        games = ['blackwell', 'event_log', 'mastermind', 'logic_grid']
        game = np.random.choice(games)
        
        return {
            'episode_id': f"baseline_{len(self.baseline_data):04d}",
            'timestamp': datetime.now().isoformat(),
            'game_type': game,
            'memory_pressure': np.random.gamma(2, 500),
            'step_count': np.random.randint(10, 200),
            'initial_state_hash': f"hash_{len(self.baseline_data)}",
            'utility': 1.0 + np.random.normal(0, 0.02)
        }
    
    def _simulate_canary_episode(self, arm: str) -> Dict[str, Any]:
        """Simulate a canary episode for the specified arm."""
        games = ['blackwell', 'event_log', 'mastermind', 'logic_grid']
        game = np.random.choice(games)
        
        # A1 has improvement but occasional issues
        crm_boost = 0.06 if arm == 'A1' else 0.0
        dominance_issue = (arm == 'A1' and np.random.random() < 0.001)  # Very rare dominance violation
        
        base_utility = 1.0 + crm_boost + np.random.normal(0, 0.02)
        if dominance_issue:
            base_utility = 0.5  # Catastrophic utility loss
        
        return {
            'episode_id': f"{arm.lower()}_{len(self.episode_data[arm]):04d}",
            'timestamp': datetime.now().isoformat(),
            'game_type': game,
            'arm': arm,
            'memory_pressure': np.random.gamma(2, 500),
            'step_count': np.random.randint(10, 200),
            'initial_state_hash': f"hash_{arm}_{len(self.episode_data[arm])}",
            'utility': base_utility,
            'dominance_violation': 1 if dominance_issue else 0,
            'forced_expand': np.random.random() < 0.1,  # 10% forced expand rate
            'ece': 0.025 + np.random.normal(0, 0.005),  # Around baseline
            'forgetting_rate': np.random.gamma(1, 0.01),  # Low forgetting
            'query_reduction': 0.25 + np.random.normal(0, 0.05)  # 25% average reduction
        }
    
    def _save_window_results(self, metrics: MonitoringMetrics, window_num: int):
        """Save monitoring window results to file."""
        window_file = self.output_dir / f"window_{window_num:02d}_{datetime.now().strftime('%H%M%S')}.json"
        
        # Convert to serializable format
        window_data = {
            'window_number': window_num,
            'timestamp': metrics.timestamp.isoformat(),
            'window_minutes': metrics.window_minutes,
            'episode_counts': {
                'A0': metrics.arm_A0_episodes,
                'A1': metrics.arm_A1_episodes
            },
            'uplift_analysis': {
                'raw_uplift': metrics.raw_uplift,
                'cuped_uplift': metrics.cuped_uplift,
                'bootstrap_ci': asdict(metrics.bootstrap_ci)
            },
            'safety_metrics': {
                'dominance_violations': metrics.dominance_violations,
                'forced_expand_rate': metrics.forced_expand_rate,
                'memory_pressure_p95': metrics.memory_pressure_p95,
                'overall_safe': metrics.safety_status.overall_safe,
                'active_violations': len(metrics.safety_status.active_violations)
            }
        }
        
        with open(window_file, 'w') as f:
            json.dump(window_data, f, indent=2, default=str)
    
    def _print_window_summary(self, metrics: MonitoringMetrics, window_num: int):
        """Print monitoring window summary."""
        print(f"\n📈 Window {window_num} Summary:")
        print(f"  Episodes: A0={metrics.arm_A0_episodes}, A1={metrics.arm_A1_episodes}")
        print(f"  Raw uplift: {metrics.raw_uplift:.4f}")
        print(f"  CUPED uplift: {metrics.cuped_uplift:.4f}")
        print(f"  95% CI: [{metrics.bootstrap_ci.lower_bound:.4f}, {metrics.bootstrap_ci.upper_bound:.4f}]")
        print(f"  LCB ≥ +5%: {'✅ YES' if metrics.bootstrap_ci.meets_promotion_threshold() else '❌ NO'}")
        
        print(f"\n🛡️  Safety Status:")
        print(f"  Dominance violations: {metrics.dominance_violations}")
        print(f"  Forced expand rate: {metrics.forced_expand_rate:.1%}")
        print(f"  Memory pressure P95: {metrics.memory_pressure_p95:.0f}")
        print(f"  Overall safe: {'✅ YES' if metrics.safety_status.overall_safe else '❌ NO'}")
        
        if metrics.safety_status.active_violations:
            print(f"  Active violations:")
            for violation in metrics.safety_status.active_violations:
                print(f"    • {violation.slo_name}: {violation.severity.value}")
    
    def _handle_kill_switch(self, arm: str, reason: str):
        """Handle kill switch activation."""
        print(f"\n🚨 KILL SWITCH ACTIVATED")
        print(f"Arm: {arm}")
        print(f"Reason: {reason}")
        print(f"Action: Emergency shutdown initiated")
        
        # Log kill switch event
        kill_event = {
            'event': 'kill_switch_activated',
            'timestamp': datetime.now().isoformat(),
            'arm': arm,
            'reason': reason,
            'canary_elapsed_minutes': (datetime.now() - self.start_time).total_seconds() / 60 if self.start_time else 0
        }
        
        kill_file = self.output_dir / f"kill_switch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(kill_file, 'w') as f:
            json.dump(kill_event, f, indent=2, default=str)
    
    def _handle_safety_alert(self, violation):
        """Handle safety alert."""
        print(f"⚠️  SAFETY ALERT: {violation.slo_name} ({violation.severity.value})")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        print(f"\n🛑 Received signal {signum}, shutting down gracefully...")
        self.shutdown_requested = True
        self.stop_monitoring()
    
    def stop_monitoring(self):
        """Stop all monitoring threads gracefully."""
        print("🔄 Stopping monitoring...")
        
        self.monitoring_active = False
        
        if self.safety_monitor:
            self.safety_monitor.stop_monitoring()
        
        # Wait for threads to finish
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=5)
        
        if self.data_collection_thread and self.data_collection_thread.is_alive():
            self.data_collection_thread.join(timeout=2)
        
        print("✅ Monitoring stopped")


def main():
    """Main function for real-time monitoring."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time 2-Arm Canary Monitor')
    parser.add_argument('--config',
                       default='configs/v9_canary_2arm.yaml',
                       help='Canary configuration file')
    parser.add_argument('--duration',
                       type=float,
                       default=3.0,
                       help='Canary duration in hours (default: 3.0)')
    parser.add_argument('--output-dir',
                       default='artifacts/canary/realtime',
                       help='Output directory for monitoring results')
    parser.add_argument('--simulate',
                       action='store_true',
                       help='Run in simulation mode')
    
    args = parser.parse_args()
    
    try:
        # Initialize monitor
        monitor = RealtimeMonitor(
            config_file=args.config,
            output_dir=args.output_dir
        )
        
        if args.simulate:
            print("🧪 Running real-time monitoring simulation...")
        
        # Start monitoring
        final_decision = monitor.start_monitoring(args.duration)
        
        print(f"\n🎯 FINAL RESULT: {final_decision.decision}")
        
        # Return appropriate exit code
        if final_decision.decision == "PROMOTE":
            return 0
        elif final_decision.decision == "ABORT":
            return 2
        else:  # CONTINUE
            return 1
        
    except KeyboardInterrupt:
        print("\n🛑 Monitoring interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Real-time monitoring failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())