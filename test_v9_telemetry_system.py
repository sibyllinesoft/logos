#!/usr/bin/env python3
"""
V9 Telemetry System Test Suite
Comprehensive validation of Step 6 telemetry requirements

Tests:
1. All 16 required fields in episode logging
2. Alert system functionality for all 3 critical alert types  
3. Dashboard generation with specified components
4. Integration with all V9 components
5. Performance requirements and resource usage
6. Error handling and recovery scenarios
7. Success criteria validation from TODO.md Step 6

Success Criteria Validation:
- "Done when: alerts fire on (a) any dominance>0 (instant), 
   (b) ECE drift > δ_ece for K windows, (c) oscillations > τ"
"""

import unittest
import json
import time
import tempfile
import threading
from pathlib import Path
from typing import Dict, Any, List
import logging
from unittest.mock import Mock, patch, MagicMock

# Setup test logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import V9 telemetry components
try:
    from lrm.instrumentation.v9_telemetry_extension import (
        V9TelemetryExtension, V9EpisodeRecord, V9Alert, 
        AlertType, AlertSeverity, configure_v9_telemetry,
        log_v9_episode, v9_episode_context
    )
    from lrm.instrumentation.v9_telemetry_integration import (
        V9IntegrationOrchestrator, IntegrationConfig,
        ComponentHealthMonitor, AlertManager,
        get_v9_orchestrator, execute_v9_episode
    )
except ImportError as e:
    logger.error(f"Failed to import V9 telemetry system: {e}")
    raise


class TestV9TelemetryExtension(unittest.TestCase):
    """Test core V9 telemetry extension functionality."""
    
    def setUp(self):
        """Setup test environment."""
        self.test_dir = Path(tempfile.mkdtemp())
        self.episode_ledger = self.test_dir / "episodes.jsonl"
        self.alert_ledger = self.test_dir / "alerts.jsonl"
        self.dashboard_export = self.test_dir / "dashboard.json"
        
        self.telemetry = V9TelemetryExtension(
            episode_ledger_path=str(self.episode_ledger),
            alert_ledger_path=str(self.alert_ledger),
            dashboard_export_path=str(self.dashboard_export),
            enable_real_time_alerts=True
        )
    
    def tearDown(self):
        """Cleanup test environment."""
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_16_field_episode_logging(self):
        """Test that all 16 required fields are logged per TODO.md Step 6."""
        # Required fields from TODO.md
        required_fields = [
            'build_id', 'game', 'φ', 'd(φ)', 'm(φ)', 'α_t', 'bucket',
            'ΔU', 'ΔÛ_CUPED', 'ΔM', 'dominance_count', 'forced_expand_rate',
            'ECE_bin', 'forgetting', 'pressure_p95', 'expand_collapse_oscillations',
            'provenance_sha'
        ]
        
        # Test episode data
        episode_data = {
            'game': 'mastermind',
            'parameter_vector': {'L': 4, 'sigma_size': 6},
            'difficulty': 3.5,
            'memory_load': 500,
            'uplift_raw': 0.05,
            'uplift_cuped': 0.04,
            'memory_delta': 150,
            'dominance_violations': 0,
            'calibration_error': 0.02,
            'forgetting_rate': 0.01
        }
        
        # Log episode
        episode_id = self.telemetry.log_episode(episode_data)
        self.assertIsInstance(episode_id, str)
        
        # Verify episode was logged
        self.assertTrue(self.episode_ledger.exists())
        
        # Read and validate logged episode
        with open(self.episode_ledger, 'r') as f:
            logged_episode = json.loads(f.readline())
        
        # Check all required fields are present
        for field in required_fields:
            self.assertIn(field, logged_episode, f"Required field '{field}' missing from episode log")
        
        # Validate field types and constraints
        self.assertIsInstance(logged_episode['build_id'], str)
        self.assertIsInstance(logged_episode['game'], str)
        self.assertIsInstance(logged_episode['φ'], dict)
        self.assertIsInstance(logged_episode['d(φ)'], (int, float))
        self.assertIsInstance(logged_episode['m(φ)'], (int, float))
        self.assertIsInstance(logged_episode['α_t'], (int, float))
        self.assertIsInstance(logged_episode['bucket'], str)
        self.assertIsInstance(logged_episode['dominance_count'], int)
        self.assertGreaterEqual(logged_episode['dominance_count'], 0)
    
    def test_dominance_alert_instant_trigger(self):
        """Test criterion (a): any dominance>0 triggers instant alert."""
        # Episode with dominance violation
        episode_data = {
            'game': 'test_game',
            'dominance_violations': 2,  # > 0 should trigger alert
            'parameter_vector': {},
        }
        
        # Log episode
        episode_id = self.telemetry.log_episode(episode_data)
        
        # Verify alert was generated
        self.assertTrue(self.alert_ledger.exists())
        
        # Read alert
        with open(self.alert_ledger, 'r') as f:
            alert = json.loads(f.readline())
        
        # Validate dominance alert
        self.assertEqual(alert['alert_type'], AlertType.DOMINANCE_DETECTED.value)
        self.assertEqual(alert['severity'], AlertSeverity.CRITICAL.value)
        self.assertEqual(alert['metric_value'], 2.0)
        self.assertEqual(alert['threshold'], 0.0)
        self.assertEqual(alert['episode_id'], episode_id)
        
        # Verify instant trigger (timestamp should be very recent)
        alert_time = alert['timestamp']
        current_time = time.time()
        self.assertLess(current_time - alert_time, 2.0, "Dominance alert not triggered instantly")
    
    def test_ece_drift_detection_k_windows(self):
        """Test criterion (b): ECE drift > δ_ece for K windows."""
        # Configure thresholds for testing
        self.telemetry.alert_thresholds['ece_drift_threshold'] = 0.05
        self.telemetry.alert_thresholds['ece_drift_windows'] = 3
        
        # Generate episodes with high ECE to trigger drift
        for i in range(5):
            episode_data = {
                'game': 'test_ece',
                'calibration_error': 0.08,  # > threshold
                'parameter_vector': {},
            }
            self.telemetry.log_episode(episode_data)
        
        # Verify ECE drift alert was generated
        self.assertTrue(self.alert_ledger.exists())
        
        # Find ECE drift alert
        ece_drift_alert = None
        with open(self.alert_ledger, 'r') as f:
            for line in f:
                alert = json.loads(line)
                if alert['alert_type'] == AlertType.ECE_DRIFT_DETECTED.value:
                    ece_drift_alert = alert
                    break
        
        self.assertIsNotNone(ece_drift_alert, "ECE drift alert not generated")
        self.assertEqual(ece_drift_alert['severity'], AlertSeverity.HIGH.value)
        self.assertGreater(ece_drift_alert['metric_value'], self.telemetry.alert_thresholds['ece_drift_threshold'])
    
    def test_oscillation_threshold_alert(self):
        """Test criterion (c): oscillations > τ trigger alert."""
        # Episode with high oscillation rate
        episode_data = {
            'game': 'test_oscillation',
            'parameter_vector': {},
            # Mock high oscillation through memory telemetry
        }
        
        # Mock memory telemetry to return high oscillation
        with patch.object(self.telemetry, '_compute_p95_pressure', return_value=0.7), \
             patch.object(self.telemetry, 'memory_collector') as mock_collector:
            
            mock_telemetry = {
                'aggregate': {
                    'oscillation_stats': {'max_rate': 0.35}  # > threshold (0.3)
                }
            }
            mock_collector.collect_all_telemetry.return_value = mock_telemetry
            
            # Re-enrich episode data to pick up mocked values
            enriched = self.telemetry._enrich_episode_data(episode_data, 'test_episode')
            enriched['expand_collapse_oscillations'] = 0.35
            
            # Create episode record directly
            episode_record = V9EpisodeRecord(**enriched)
            
            # Check alert generation
            self.telemetry._check_episode_alerts(episode_record)
        
        # Verify oscillation alert
        self.assertTrue(self.alert_ledger.exists())
        
        oscillation_alert = None
        with open(self.alert_ledger, 'r') as f:
            for line in f:
                alert = json.loads(line)
                if alert['alert_type'] == AlertType.OSCILLATION_THRESHOLD.value:
                    oscillation_alert = alert
                    break
        
        self.assertIsNotNone(oscillation_alert, "Oscillation alert not generated")
        self.assertEqual(oscillation_alert['severity'], AlertSeverity.MEDIUM.value)
        self.assertEqual(oscillation_alert['metric_value'], 0.35)
        self.assertEqual(oscillation_alert['threshold'], 0.3)
    
    def test_dashboard_generation_components(self):
        """Test dashboard generation with all required components."""
        # Generate some test episodes
        for i in range(10):
            episode_data = {
                'game': f'game_{i % 3}',
                'parameter_vector': {'param': i},
                'dominance_violations': 1 if i == 5 else 0,  # One dominance event
                'calibration_error': 0.02 + (i * 0.01),
                'alpha_t': i * 0.1,
                'uplift_raw': 0.05 + (i * 0.01),
                'uplift_cuped': 0.04 + (i * 0.01)
            }
            self.telemetry.log_episode(episode_data)
        
        # Generate dashboard
        dashboard_data = self.telemetry.generate_dashboard_data()
        
        # Verify required dashboard components from TODO.md Step 6
        required_components = [
            'dominance_counter',     # dominance (counter, page size=1)
            'ece_by_bucket',        # ECE by bucket/index
            'variety_index_trends', # VI_t & coverage  
            'memory_pressure_cdf',  # memory pressure CDF
            'forced_expand_correlation', # forced-expand rate vs L32 p95
            'uplift_with_confidence'     # uplift with BCa CI
        ]
        
        for component in required_components:
            self.assertIn(component, dashboard_data, f"Dashboard missing required component: {component}")
        
        # Validate dominance counter structure
        dominance = dashboard_data['dominance_counter']
        self.assertIn('total_events_24h', dominance)
        self.assertIn('page_size', dominance)
        self.assertEqual(dominance['page_size'], 1)  # As specified in TODO.md
        self.assertGreater(dominance['total_events_24h'], 0)  # Should have the dominance event
        
        # Validate ECE by bucket
        ece_data = dashboard_data['ece_by_bucket']
        self.assertIn('bucket_statistics', ece_data)
        self.assertIn('drift_threshold', ece_data)
        
        # Validate variety index trends
        vi_trends = dashboard_data['variety_index_trends']
        self.assertIn('coverage_by_game', vi_trends)
        
        # Validate memory pressure CDF
        memory_cdf = dashboard_data['memory_pressure_cdf']
        self.assertIn('percentiles', memory_cdf)
        
        # Dashboard should be exported to file
        self.assertTrue(self.dashboard_export.exists())
        
        # Verify file contents match returned data
        with open(self.dashboard_export, 'r') as f:
            exported_data = json.load(f)
        self.assertEqual(set(exported_data.keys()), set(dashboard_data.keys()))
    
    def test_v9_component_integration(self):
        """Test integration with all V9 components."""
        # Mock V9 components
        with patch('lrm.instrumentation.v9_telemetry_extension.get_freeze_tracker') as mock_freeze, \
             patch('lrm.instrumentation.v9_telemetry_extension.get_unified_logger') as mock_unified, \
             patch.object(self.telemetry, 'variety_sampler') as mock_variety, \
             patch.object(self.telemetry, 'memory_collector') as mock_memory:
            
            # Setup mock returns
            mock_freeze_tracker = Mock()
            mock_freeze_tracker.get_current_build_id.return_value = "test_build_123"
            mock_freeze_tracker.get_current_snapshot.return_value = Mock(combined_sha="abcd1234" * 8)
            mock_freeze.return_value = mock_freeze_tracker
            
            mock_variety_report = {
                'mixture_parameters': {
                    'mastermind': {'alpha_t': 0.25, 'weights': [0.3, 0.7]}
                },
                'variety_index': {'current_value': 1.5}
            }
            mock_variety.get_variety_report.return_value = mock_variety_report
            
            mock_memory_telemetry = {
                'aggregate': {
                    'pressure_stats': {'max': 0.85},
                    'oscillation_stats': {'max_rate': 0.15}
                }
            }
            mock_memory.collect_all_telemetry.return_value = mock_memory_telemetry
            
            # Test episode with component integration
            episode_data = {
                'game': 'mastermind',
                'parameter_vector': {'L': 4, 'sigma_size': 6},
                'bucket': 'exploration_1'
            }
            
            episode_id = self.telemetry.log_episode(episode_data)
            
            # Verify component data was integrated
            with open(self.episode_ledger, 'r') as f:
                logged_episode = json.loads(f.readline())
            
            # Check freeze & provenance integration
            self.assertEqual(logged_episode['build_id'], "test_build_123")
            self.assertTrue(logged_episode['provenance_sha'].startswith("abcd1234"))
            
            # Check variety system integration
            self.assertEqual(logged_episode['α_t'], 0.25)
            self.assertEqual(logged_episode['VI_t'], 1.5)
            
            # Check memory system integration
            self.assertGreater(logged_episode['pressure_p95'], 0)
            self.assertGreaterEqual(logged_episode['expand_collapse_oscillations'], 0)
    
    def test_performance_requirements(self):
        """Test performance requirements for high-volume logging."""
        # Test rapid episode logging
        start_time = time.time()
        episodes_to_log = 100
        
        for i in range(episodes_to_log):
            episode_data = {
                'game': f'perf_test_{i % 5}',
                'parameter_vector': {'test_param': i},
                'performance_test': True
            }
            self.telemetry.log_episode(episode_data)
        
        total_time = time.time() - start_time
        avg_time_per_episode = (total_time / episodes_to_log) * 1000  # ms
        
        # Performance requirement: < 10ms per episode on average
        self.assertLess(avg_time_per_episode, 10.0, 
                       f"Episode logging too slow: {avg_time_per_episode:.2f}ms per episode")
        
        # Verify all episodes were logged
        episode_count = 0
        with open(self.episode_ledger, 'r') as f:
            for line in f:
                if line.strip():
                    episode_count += 1
        
        self.assertEqual(episode_count, episodes_to_log)
        
        logger.info(f"Performance test: {episodes_to_log} episodes logged in {total_time:.2f}s "
                   f"({avg_time_per_episode:.2f}ms avg per episode)")
    
    def test_error_handling_resilience(self):
        """Test error handling and recovery scenarios."""
        # Test with invalid episode data
        invalid_episode_data = {
            'game': None,  # Invalid
            'invalid_field': 'should_be_handled',
        }
        
        # Should not raise exception
        try:
            episode_id = self.telemetry.log_episode(invalid_episode_data)
            self.assertIsInstance(episode_id, str)
        except Exception as e:
            self.fail(f"Telemetry should handle invalid data gracefully: {e}")
        
        # Verify fallback episode was logged
        self.assertTrue(self.episode_ledger.exists())
        
        with open(self.episode_ledger, 'r') as f:
            logged_episode = json.loads(f.readline())
        
        self.assertIn('build_id', logged_episode)
        self.assertEqual(logged_episode['build_id'], 'error')  # Fallback value
    
    def test_episode_context_manager(self):
        """Test v9_episode_context context manager."""
        base_episode_data = {
            'game': 'context_test',
            'test_context_manager': True
        }
        
        # Test successful execution
        with v9_episode_context(base_episode_data) as episode_data:
            episode_data['execution_result'] = 'success'
            time.sleep(0.1)  # Simulate some work
        
        # Verify episode was logged
        self.assertTrue(self.episode_ledger.exists())
        
        with open(self.episode_ledger, 'r') as f:
            logged_episode = json.loads(f.readline())
        
        self.assertEqual(logged_episode['game'], 'context_test')
        self.assertIn('execution_time_ms', logged_episode)
        self.assertGreater(logged_episode['execution_time_ms'], 100)  # Should be > 100ms
        
        # Test error handling
        try:
            with v9_episode_context({'game': 'error_test'}) as episode_data:
                raise ValueError("Test error")
        except ValueError:
            pass  # Expected
        
        # Verify error episode was still logged
        episode_count = 0
        with open(self.episode_ledger, 'r') as f:
            for line in f:
                if line.strip():
                    episode_count += 1
        
        self.assertEqual(episode_count, 2)  # Success + error episodes


class TestV9IntegrationOrchestrator(unittest.TestCase):
    """Test V9 integration orchestrator functionality."""
    
    def setUp(self):
        """Setup test environment."""
        self.test_dir = Path(tempfile.mkdtemp())
        
        self.config = IntegrationConfig(
            max_concurrent_episodes=5,
            dashboard_update_interval_seconds=1,
            health_check_interval_seconds=1,
            enable_real_time_alerts=True
        )
        
        # Configure telemetry with test paths
        configure_v9_telemetry(
            episode_ledger_path=str(self.test_dir / "episodes.jsonl"),
            alert_ledger_path=str(self.test_dir / "alerts.jsonl"),
            dashboard_export_path=str(self.test_dir / "dashboard.json")
        )
        
        self.orchestrator = V9IntegrationOrchestrator(self.config)
    
    def tearDown(self):
        """Cleanup test environment."""
        try:
            self.orchestrator.shutdown()
        except:
            pass
        
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_episode_execution_orchestration(self):
        """Test orchestrated episode execution."""
        episode_data = {
            'game': 'orchestration_test',
            'test_orchestrated': True
        }
        
        episode_id = self.orchestrator.execute_episode(episode_data)
        self.assertIsInstance(episode_id, str)
        
        # Verify episode tracking
        self.assertIn(episode_id, self.orchestrator.active_episodes)
        
        episode_record = self.orchestrator.active_episodes[episode_id]
        self.assertEqual(episode_record['status'], 'completed')
        self.assertIn('result', episode_record)
    
    def test_component_health_monitoring(self):
        """Test component health monitoring system."""
        health_monitor = self.orchestrator.health_monitor
        
        # Wait for initial health check
        time.sleep(2)
        
        health_summary = health_monitor.get_health_summary()
        
        # Verify health monitoring structure
        self.assertIn('overall_health', health_summary)
        self.assertIn('healthy_components', health_summary)
        self.assertIn('total_components', health_summary)
        self.assertIn('component_details', health_summary)
        
        # Should have some components monitored
        self.assertGreater(health_summary['total_components'], 0)
        
        logger.info(f"Health monitoring: {health_summary['overall_health']} "
                   f"({health_summary['healthy_components']}/{health_summary['total_components']})")
    
    def test_alert_management_system(self):
        """Test alert management and routing."""
        alert_manager = self.orchestrator.alert_manager
        
        # Create test alert
        test_alert = V9Alert(
            alert_type=AlertType.DOMINANCE_DETECTED,
            severity=AlertSeverity.CRITICAL,
            message="Test alert for validation",
            timestamp=time.time(),
            episode_id="test_episode",
            metric_value=1.0,
            threshold=0.0
        )
        
        # Add alert
        alert_manager.add_alert(test_alert)
        
        # Wait for processing
        time.sleep(1)
        
        # Verify alert was processed
        self.assertEqual(alert_manager.alert_queue, [])  # Should be processed
    
    def test_dashboard_generation_integration(self):
        """Test integrated dashboard generation."""
        # Generate some test episodes through orchestrator
        for i in range(5):
            episode_data = {
                'game': f'dashboard_test_{i}',
                'dashboard_integration_test': True
            }
            self.orchestrator.execute_episode(episode_data)
        
        # Get dashboard data
        dashboard_data = self.orchestrator.get_dashboard_data(force_refresh=True)
        
        # Verify integration-specific data
        self.assertIn('integration', dashboard_data)
        
        integration_data = dashboard_data['integration']
        self.assertIn('health_summary', integration_data)
        self.assertIn('active_episodes', integration_data)
        
        # Verify dashboard caching
        cached_dashboard = self.orchestrator.get_dashboard_data(force_refresh=False)
        self.assertEqual(dashboard_data['generated_at'], cached_dashboard['generated_at'])
    
    def test_concurrent_episode_execution(self):
        """Test concurrent episode execution capabilities."""
        import concurrent.futures
        
        episode_count = 20
        episode_futures = []
        
        # Submit concurrent episodes
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            for i in range(episode_count):
                episode_data = {
                    'game': f'concurrent_test_{i}',
                    'concurrency_test': True,
                    'thread_id': i
                }
                
                future = executor.submit(self.orchestrator.execute_episode, episode_data)
                episode_futures.append(future)
        
        # Wait for all episodes to complete
        completed_episodes = []
        for future in concurrent.futures.as_completed(episode_futures, timeout=30):
            try:
                episode_id = future.result()
                completed_episodes.append(episode_id)
            except Exception as e:
                self.fail(f"Concurrent episode execution failed: {e}")
        
        # Verify all episodes completed
        self.assertEqual(len(completed_episodes), episode_count)
        
        # Verify episode tracking
        completed_count = sum(
            1 for episode in self.orchestrator.active_episodes.values()
            if episode['status'] == 'completed'
        )
        self.assertGreaterEqual(completed_count, episode_count)
        
        logger.info(f"Concurrent execution test: {episode_count} episodes completed successfully")


class TestV9SuccessCriteriaValidation(unittest.TestCase):
    """Test validation of TODO.md Step 6 success criteria."""
    
    def setUp(self):
        """Setup test environment for success criteria validation."""
        self.test_dir = Path(tempfile.mkdtemp())
        
        self.telemetry = configure_v9_telemetry(
            episode_ledger_path=str(self.test_dir / "episodes.jsonl"),
            alert_ledger_path=str(self.test_dir / "alerts.jsonl"),
            dashboard_export_path=str(self.test_dir / "dashboard.json"),
            enable_real_time_alerts=True
        )
    
    def tearDown(self):
        """Cleanup test environment."""
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_success_criterion_a_dominance_instant_alert(self):
        """Test: alerts fire on (a) any dominance>0 (instant)."""
        logger.info("Testing success criterion (a): any dominance>0 instant alert")
        
        # Record time before dominance episode
        before_time = time.time()
        
        # Generate episode with dominance violation
        episode_data = {
            'game': 'dominance_test',
            'dominance_violations': 1,  # > 0
            'parameter_vector': {}
        }
        
        episode_id = self.telemetry.log_episode(episode_data)
        
        # Record time after logging
        after_time = time.time()
        
        # Verify alert was generated
        alert_ledger_path = self.test_dir / "alerts.jsonl"
        self.assertTrue(alert_ledger_path.exists(), "Alert ledger should exist after dominance violation")
        
        # Find dominance alert
        dominance_alert = None
        with open(alert_ledger_path, 'r') as f:
            for line in f:
                alert = json.loads(line)
                if alert['alert_type'] == AlertType.DOMINANCE_DETECTED.value:
                    dominance_alert = alert
                    break
        
        # Validate alert
        self.assertIsNotNone(dominance_alert, "Dominance alert should be generated")
        self.assertEqual(dominance_alert['severity'], AlertSeverity.CRITICAL.value)
        self.assertEqual(dominance_alert['metric_value'], 1.0)
        self.assertEqual(dominance_alert['threshold'], 0.0)
        
        # Verify instant triggering (within reasonable bounds)
        alert_timestamp = dominance_alert['timestamp']
        self.assertGreaterEqual(alert_timestamp, before_time)
        self.assertLessEqual(alert_timestamp, after_time)
        
        # Alert should be virtually instant (< 1 second)
        alert_delay = alert_timestamp - before_time
        self.assertLess(alert_delay, 1.0, f"Alert delay too high: {alert_delay:.3f}s")
        
        logger.info(f"✅ Criterion (a) PASSED: Dominance alert fired in {alert_delay:.3f}s")
    
    def test_success_criterion_b_ece_drift_k_windows(self):
        """Test: alerts fire on (b) ECE drift > δ_ece for K windows."""
        logger.info("Testing success criterion (b): ECE drift > δ_ece for K windows")
        
        # Configure for testing
        self.telemetry.alert_thresholds['ece_drift_threshold'] = 0.05  # δ_ece
        self.telemetry.alert_thresholds['ece_drift_windows'] = 3       # K
        
        # Generate K episodes with ECE > δ_ece
        high_ece_value = 0.08  # > δ_ece
        
        for i in range(3):
            episode_data = {
                'game': f'ece_drift_test_{i}',
                'calibration_error': high_ece_value,
                'parameter_vector': {}
            }
            self.telemetry.log_episode(episode_data)
        
        # Verify ECE drift alert was generated
        alert_ledger_path = self.test_dir / "alerts.jsonl"
        self.assertTrue(alert_ledger_path.exists())
        
        ece_drift_alert = None
        with open(alert_ledger_path, 'r') as f:
            for line in f:
                alert = json.loads(line)
                if alert['alert_type'] == AlertType.ECE_DRIFT_DETECTED.value:
                    ece_drift_alert = alert
                    break
        
        # Validate alert
        self.assertIsNotNone(ece_drift_alert, "ECE drift alert should be generated after K windows")
        self.assertEqual(ece_drift_alert['severity'], AlertSeverity.HIGH.value)
        self.assertGreater(ece_drift_alert['metric_value'], self.telemetry.alert_thresholds['ece_drift_threshold'])
        
        logger.info(f"✅ Criterion (b) PASSED: ECE drift alert fired after {self.telemetry.alert_thresholds['ece_drift_windows']} windows")
    
    def test_success_criterion_c_oscillations_threshold(self):
        """Test: alerts fire on (c) oscillations > τ."""
        logger.info("Testing success criterion (c): oscillations > τ")
        
        # Configure oscillation threshold
        oscillation_threshold = 0.3  # τ
        self.telemetry.alert_thresholds['oscillation_threshold'] = oscillation_threshold
        
        # Mock high oscillation episode
        episode_data = {
            'game': 'oscillation_test',
            'parameter_vector': {}
        }
        
        # Mock the enrichment to return high oscillation
        with patch.object(self.telemetry, '_enrich_episode_data') as mock_enrich:
            enriched_data = {
                'episode_id': 'test_oscillation',
                'timestamp': time.time(),
                'game': 'oscillation_test',
                'phi': {},
                'd_phi': 1.0,
                'm_phi': 100.0,
                'alpha_t': 0.0,
                'bucket': 'baseline',
                'VI_t': None,
                'delta_u': 0.0,
                'delta_u_cuped': 0.0,
                'delta_m': 0.0,
                'dominance_count': 0,
                'forced_expand_rate': 0.0,
                'ECE_bin': 0.02,
                'forgetting': 0.01,
                'pressure_p95': 0.7,
                'expand_collapse_oscillations': 0.35,  # > τ (0.3)
                'build_id': 'test',
                'provenance_sha': 'test'
            }
            mock_enrich.return_value = enriched_data
            
            episode_id = self.telemetry.log_episode(episode_data)
        
        # Verify oscillation alert was generated
        alert_ledger_path = self.test_dir / "alerts.jsonl"
        self.assertTrue(alert_ledger_path.exists())
        
        oscillation_alert = None
        with open(alert_ledger_path, 'r') as f:
            for line in f:
                alert = json.loads(line)
                if alert['alert_type'] == AlertType.OSCILLATION_THRESHOLD.value:
                    oscillation_alert = alert
                    break
        
        # Validate alert
        self.assertIsNotNone(oscillation_alert, "Oscillation alert should be generated when oscillations > τ")
        self.assertEqual(oscillation_alert['severity'], AlertSeverity.MEDIUM.value)
        self.assertEqual(oscillation_alert['metric_value'], 0.35)
        self.assertEqual(oscillation_alert['threshold'], oscillation_threshold)
        
        logger.info(f"✅ Criterion (c) PASSED: Oscillation alert fired when rate {oscillation_alert['metric_value']} > τ {oscillation_threshold}")
    
    def test_comprehensive_success_validation(self):
        """Test comprehensive validation of all success criteria together."""
        logger.info("Testing comprehensive success criteria validation")
        
        # Test all three criteria in sequence
        
        # 1. Dominance criterion
        dominance_episode = {
            'game': 'comprehensive_test_dominance',
            'dominance_violations': 2,
            'parameter_vector': {}
        }
        dominance_episode_id = self.telemetry.log_episode(dominance_episode)
        
        # 2. ECE drift criterion - generate 3 episodes with high ECE
        for i in range(3):
            ece_episode = {
                'game': f'comprehensive_test_ece_{i}',
                'calibration_error': 0.07,  # > 0.05
                'parameter_vector': {}
            }
            self.telemetry.log_episode(ece_episode)
        
        # 3. Oscillation criterion - mock high oscillation
        with patch.object(self.telemetry, '_enrich_episode_data') as mock_enrich:
            enriched_data = {
                'episode_id': 'comprehensive_oscillation',
                'timestamp': time.time(),
                'game': 'comprehensive_test_oscillation',
                'phi': {},
                'd_phi': 1.0,
                'm_phi': 100.0,
                'alpha_t': 0.0,
                'bucket': 'baseline',
                'VI_t': None,
                'delta_u': 0.0,
                'delta_u_cuped': 0.0,
                'delta_m': 0.0,
                'dominance_count': 0,
                'forced_expand_rate': 0.0,
                'ECE_bin': 0.02,
                'forgetting': 0.01,
                'pressure_p95': 0.7,
                'expand_collapse_oscillations': 0.4,  # > 0.3
                'build_id': 'test',
                'provenance_sha': 'test'
            }
            mock_enrich.return_value = enriched_data
            
            oscillation_episode = {
                'game': 'comprehensive_test_oscillation',
                'parameter_vector': {}
            }
            oscillation_episode_id = self.telemetry.log_episode(oscillation_episode)
        
        # Verify all alerts were generated
        alert_ledger_path = self.test_dir / "alerts.jsonl"
        self.assertTrue(alert_ledger_path.exists())
        
        alert_types_found = set()
        with open(alert_ledger_path, 'r') as f:
            for line in f:
                alert = json.loads(line)
                alert_types_found.add(alert['alert_type'])
        
        # Verify all three alert types are present
        expected_alert_types = {
            AlertType.DOMINANCE_DETECTED.value,
            AlertType.ECE_DRIFT_DETECTED.value,
            AlertType.OSCILLATION_THRESHOLD.value
        }
        
        self.assertEqual(alert_types_found, expected_alert_types,
                        f"Not all alert types found. Expected: {expected_alert_types}, Found: {alert_types_found}")
        
        # Generate dashboard to verify complete system functionality
        dashboard_data = self.telemetry.generate_dashboard_data()
        
        # Verify dashboard components
        required_components = [
            'dominance_counter', 'ece_by_bucket', 'variety_index_trends',
            'memory_pressure_cdf', 'forced_expand_correlation', 'uplift_with_confidence'
        ]
        
        for component in required_components:
            self.assertIn(component, dashboard_data, f"Dashboard missing component: {component}")
        
        logger.info("✅ COMPREHENSIVE SUCCESS: All criteria (a), (b), (c) validated + dashboard functional")


class TestV9TelemetryPerformance(unittest.TestCase):
    """Test V9 telemetry performance and resource usage."""
    
    def test_high_volume_logging_performance(self):
        """Test performance under high volume logging."""
        test_dir = Path(tempfile.mkdtemp())
        
        try:
            telemetry = V9TelemetryExtension(
                episode_ledger_path=str(test_dir / "perf_episodes.jsonl"),
                alert_ledger_path=str(test_dir / "perf_alerts.jsonl"),
                dashboard_export_path=str(test_dir / "perf_dashboard.json")
            )
            
            # Test parameters
            episodes_count = 1000
            batch_size = 100
            
            logger.info(f"Starting high-volume performance test: {episodes_count} episodes")
            
            start_time = time.time()
            
            # Log episodes in batches
            for batch in range(0, episodes_count, batch_size):
                batch_start = time.time()
                
                for i in range(batch, min(batch + batch_size, episodes_count)):
                    episode_data = {
                        'game': f'perf_game_{i % 5}',
                        'parameter_vector': {'param': i, 'value': i * 1.1},
                        'performance_test': True,
                        'batch': batch // batch_size
                    }
                    telemetry.log_episode(episode_data)
                
                batch_time = time.time() - batch_start
                batch_rate = batch_size / batch_time
                
                if batch % (batch_size * 5) == 0:  # Log every 5 batches
                    logger.info(f"Batch {batch // batch_size + 1}: {batch_rate:.1f} episodes/sec")
            
            total_time = time.time() - start_time
            overall_rate = episodes_count / total_time
            
            # Performance assertions
            self.assertGreater(overall_rate, 100, f"Performance too low: {overall_rate:.1f} episodes/sec")
            
            # Memory usage should be reasonable
            avg_logging_time = telemetry.performance_stats['avg_logging_time_ms']
            self.assertLess(avg_logging_time, 10, f"Average logging time too high: {avg_logging_time:.2f}ms")
            
            logger.info(f"Performance test completed: {overall_rate:.1f} episodes/sec, "
                       f"avg {avg_logging_time:.2f}ms per episode")
            
        finally:
            import shutil
            shutil.rmtree(test_dir, ignore_errors=True)


def run_test_suite():
    """Run complete V9 telemetry test suite."""
    logger.info("=" * 80)
    logger.info("STARTING V9 TELEMETRY SYSTEM TEST SUITE")
    logger.info("=" * 80)
    
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestV9TelemetryExtension,
        TestV9IntegrationOrchestrator,
        TestV9SuccessCriteriaValidation,
        TestV9TelemetryPerformance
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    logger.info("=" * 80)
    logger.info("TEST SUITE RESULTS")
    logger.info("=" * 80)
    logger.info(f"Tests run: {result.testsRun}")
    logger.info(f"Failures: {len(result.failures)}")
    logger.info(f"Errors: {len(result.errors)}")
    
    if result.failures:
        logger.error("FAILURES:")
        for test, failure in result.failures:
            logger.error(f"  {test}: {failure}")
    
    if result.errors:
        logger.error("ERRORS:")
        for test, error in result.errors:
            logger.error(f"  {test}: {error}")
    
    success = len(result.failures) == 0 and len(result.errors) == 0
    status = "✅ ALL TESTS PASSED" if success else "❌ TESTS FAILED"
    logger.info(f"OVERALL STATUS: {status}")
    logger.info("=" * 80)
    
    return success


if __name__ == '__main__':
    success = run_test_suite()
    exit(0 if success else 1)