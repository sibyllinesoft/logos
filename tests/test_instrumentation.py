"""
Test suite for V9 CRM Instrumentation System

Tests structured logging, metrics collection, and dashboard functionality.
"""

import pytest
import json
import time
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch, MagicMock

from lrm.instrumentation.logger import CRMLogger, LogLevel, EventType, get_logger
from scripts.v9_metrics_dashboard import MetricsDashboard, LogEntry


class TestCRMLogger:
    """Test CRM structured logging functionality."""
    
    def test_logger_initialization(self):
        """Test logger creates with correct configuration."""
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            logger = CRMLogger(
                name="test_logger",
                output_file=temp_file.name,
                console_output=False,
                min_level=LogLevel.DEBUG
            )
            
            assert logger.name == "test_logger"
            assert logger.min_level == LogLevel.DEBUG
            assert logger.session_id is not None
            assert len(logger.session_id) == 8
    
    def test_basic_logging(self):
        """Test basic structured logging functionality."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False
            )
            
            logger.info(EventType.SYSTEM_STARTUP, "Test system starting up",
                       version="1.0.0", pid=12345)
            
            # Read the log entry
            temp_file.seek(0)
            log_line = temp_file.read().strip()
            
            assert log_line, "No log output written"
            
            log_data = json.loads(log_line)
            assert log_data['level'] == 'INFO'
            assert log_data['event_type'] == 'system.startup'
            assert log_data['message'] == 'Test system starting up'
            assert log_data['session_id'] == logger.session_id
            assert 'timestamp' in log_data
    
    def test_timed_operation(self):
        """Test timed operation context manager."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False
            )
            
            with logger.timed_operation(EventType.COLLAPSE, "test collapse operation"):
                time.sleep(0.01)  # Simulate work
            
            # Read log entries
            temp_file.seek(0)
            lines = temp_file.read().strip().split('\n')
            
            assert len(lines) == 2, f"Expected 2 log entries, got {len(lines)}"
            
            start_entry = json.loads(lines[0])
            end_entry = json.loads(lines[1])
            
            assert start_entry['message'] == "Starting test collapse operation"
            assert end_entry['message'] == "Completed test collapse operation"
            assert 'duration_ms' in end_entry
            assert end_entry['duration_ms'] >= 10  # At least 10ms
            assert 'cpu_time_ms' in end_entry
    
    def test_crm_operation_logging(self):
        """Test CRM-specific operation logging."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False
            )
            
            logger.log_crm_operation(
                operation="collapse",
                ref_id="ref_123",
                success=True,
                duration_ms=25.5,
                memory_before=8000,
                memory_after=6000,
                tokens=150,
                dominance_score=0.85
            )
            
            temp_file.seek(0)
            log_data = json.loads(temp_file.read().strip())
            
            assert log_data['event_type'] == 'crm.collapse'
            assert log_data['crm_action'] == 'collapse'
            assert log_data['crm_ref_id'] == 'ref_123'
            assert log_data['memory_usage_before'] == 8000
            assert log_data['memory_usage_after'] == 6000
            assert log_data['tokens_processed'] == 150
            assert log_data['duration_ms'] == 25.5
            assert log_data['dominance_score'] == 0.85
    
    def test_safety_event_logging(self):
        """Test safety-related event logging."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False
            )
            
            logger.log_safety_event(
                EventType.DOMINANCE_VIOLATION,
                "Blackwell dominance violation detected",
                dominance_score=0.15,
                witness_hash="abc123def"
            )
            
            temp_file.seek(0)
            log_data = json.loads(temp_file.read().strip())
            
            assert log_data['event_type'] == 'safety.dominance.violation'
            assert log_data['level'] == 'WARN'
            assert log_data['dominance_score'] == 0.15
            assert log_data['witness_hash'] == "abc123def"
    
    def test_trace_context(self):
        """Test trace context management."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False
            )
            
            trace_id = "trace_12345"
            span_id = "span_67890"
            
            with logger.trace_context(trace_id, span_id):
                logger.info(EventType.QUERY, "Processing query within trace")
            
            temp_file.seek(0)
            log_data = json.loads(temp_file.read().strip())
            
            assert log_data['trace_id'] == trace_id
            assert log_data['span_id'] == span_id
    
    def test_metrics_collection(self):
        """Test internal metrics collection."""
        logger = CRMLogger(name="test", console_output=False)
        
        # Generate some events
        logger.info(EventType.COLLAPSE, "Collapse operation 1",
                   duration_ms=10.5, memory_usage_after=5000)
        logger.info(EventType.EXPAND, "Expand operation 1",
                   duration_ms=15.2, memory_usage_after=7000)
        logger.error(EventType.ERROR_OCCURRED, "Test error",
                    error_type="TestError", error_message="Test failure")
        
        metrics = logger.get_metrics_summary()
        
        assert metrics['total_events'] == 3
        assert 'crm.collapse' in metrics['events_by_type']
        assert 'crm.expand' in metrics['events_by_type']
        assert 'TestError' in metrics['errors_by_type']
        assert metrics['performance']['count'] == 2  # 2 operations with duration
        assert metrics['memory']['count'] == 2  # 2 operations with memory data
    
    def test_log_level_filtering(self):
        """Test log level filtering."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="test",
                output_file=temp_file.name,
                console_output=False,
                min_level=LogLevel.WARN  # Only WARN and above
            )
            
            logger.debug(EventType.SYSTEM_STARTUP, "Debug message")
            logger.info(EventType.SYSTEM_STARTUP, "Info message")  
            logger.warn(EventType.SYSTEM_STARTUP, "Warning message")
            logger.error(EventType.ERROR_OCCURRED, "Error message")
            
            temp_file.seek(0)
            lines = temp_file.read().strip().split('\n')
            
            # Should only have WARN and ERROR
            assert len(lines) == 2
            
            warn_entry = json.loads(lines[0])
            error_entry = json.loads(lines[1])
            
            assert warn_entry['level'] == 'WARN'
            assert error_entry['level'] == 'ERROR'


class TestMetricsDashboard:
    """Test metrics dashboard functionality."""
    
    def test_dashboard_initialization(self):
        """Test dashboard creates with correct configuration."""
        dashboard = MetricsDashboard(window_minutes=30)
        
        assert dashboard.window_seconds == 30 * 60
        assert len(dashboard.entries) == 0
        assert len(dashboard.metrics['events_by_type']) == 0
    
    def test_log_entry_parsing(self):
        """Test log entry parsing from JSON data."""
        log_data = {
            'timestamp': time.time(),
            'level': 'INFO',
            'event_type': 'crm.collapse',
            'message': 'Test collapse',
            'duration_ms': 25.5,
            'crm_action': 'collapse',
            'memory_usage_after': 6000,
            'tokens_processed': 100
        }
        
        entry = LogEntry(log_data)
        
        assert entry.level == 'INFO'
        assert entry.event_type == 'crm.collapse'
        assert entry.duration_ms == 25.5
        assert entry.crm_action == 'collapse'
        assert entry.memory_after == 6000
        assert entry.tokens_processed == 100
        assert entry.is_crm_operation is True
        assert entry.is_error is False
    
    def test_metrics_accumulation(self):
        """Test metrics accumulation from log entries."""
        dashboard = MetricsDashboard(window_minutes=60)
        
        # Add some test entries
        entries_data = [
            {
                'timestamp': time.time(),
                'level': 'INFO',
                'event_type': 'crm.collapse',
                'message': 'Collapse 1',
                'duration_ms': 10.0,
                'crm_action': 'collapse',
                'memory_usage_after': 5000,
                'tokens_processed': 50
            },
            {
                'timestamp': time.time(),
                'level': 'INFO', 
                'event_type': 'crm.expand',
                'message': 'Expand 1',
                'duration_ms': 15.0,
                'crm_action': 'expand',
                'memory_usage_after': 7000,
                'tokens_processed': 75
            },
            {
                'timestamp': time.time(),
                'level': 'ERROR',
                'event_type': 'system.error',
                'message': 'Test error',
                'error_type': 'TestError'
            }
        ]
        
        for data in entries_data:
            entry = LogEntry(data)
            dashboard.add_entry(entry)
        
        summary = dashboard.get_summary()
        
        assert summary['events']['total'] == 3
        assert summary['events']['by_type']['crm.collapse'] == 1
        assert summary['events']['by_type']['crm.expand'] == 1
        assert summary['errors']['count'] == 1
        assert summary['crm_operations']['collapse'] == 1
        assert summary['crm_operations']['expand'] == 1
        assert 'collapse' in summary['performance']
        assert 'expand' in summary['performance']
    
    def test_time_window_trimming(self):
        """Test that old entries are removed from time window."""
        dashboard = MetricsDashboard(window_minutes=1)  # 1 minute window
        
        # Add old entry
        old_time = time.time() - 120  # 2 minutes ago
        old_entry_data = {
            'timestamp': old_time,
            'level': 'INFO',
            'event_type': 'crm.collapse',
            'message': 'Old collapse'
        }
        old_entry = LogEntry(old_entry_data)
        dashboard.add_entry(old_entry)
        
        # Add recent entry  
        recent_entry_data = {
            'timestamp': time.time(),
            'level': 'INFO',
            'event_type': 'crm.expand', 
            'message': 'Recent expand'
        }
        recent_entry = LogEntry(recent_entry_data)
        dashboard.add_entry(recent_entry)
        
        # Trigger trimming
        dashboard._trim_old_entries()
        
        summary = dashboard.get_summary()
        
        # Should only have recent entry
        assert summary['events']['total'] == 1
        assert 'crm.expand' in summary['events']['by_type']
        assert 'crm.collapse' not in summary['events']['by_type']
    
    def test_performance_statistics(self):
        """Test performance statistics calculation."""
        dashboard = MetricsDashboard(window_minutes=60)
        
        # Add performance data for same operation
        durations = [10.0, 15.0, 20.0, 25.0, 30.0]  # ms
        
        for duration in durations:
            entry_data = {
                'timestamp': time.time(),
                'level': 'INFO',
                'event_type': 'crm.collapse',
                'message': 'Test collapse',
                'duration_ms': duration,
                'crm_action': 'collapse'
            }
            entry = LogEntry(entry_data)
            dashboard.add_entry(entry)
        
        summary = dashboard.get_summary()
        collapse_stats = summary['performance']['collapse']
        
        assert collapse_stats['count'] == 5
        assert collapse_stats['mean_ms'] == 20.0  # Average of [10,15,20,25,30]
        assert collapse_stats['median_ms'] == 20.0  # Median of [10,15,20,25,30]
        assert collapse_stats['min_ms'] == 10.0
        assert collapse_stats['max_ms'] == 30.0
        assert collapse_stats['p95_ms'] == 30.0  # 95th percentile


class TestIntegration:
    """Integration tests for complete instrumentation system."""
    
    def test_end_to_end_logging_and_analysis(self):
        """Test complete flow from logging to dashboard analysis."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            # Setup logger
            logger = CRMLogger(
                name="integration_test",
                output_file=temp_file.name,
                console_output=False
            )
            
            # Generate realistic CRM operations
            operations = [
                ("collapse", "ref_001", True, 12.5, 8000, 6000, 120),
                ("expand", "ref_001", True, 18.2, 6000, 8500, 200),
                ("query", "ref_002", True, 5.1, 8500, 8500, 0),
                ("gc_sweep", None, True, 45.8, 8500, 7200, None),
                ("collapse", "ref_003", False, 8.9, 7200, 7200, None)  # Failed operation
            ]
            
            for op, ref_id, success, duration, mem_before, mem_after, tokens in operations:
                logger.log_crm_operation(
                    operation=op,
                    ref_id=ref_id,
                    success=success,
                    duration_ms=duration,
                    memory_before=mem_before,
                    memory_after=mem_after,
                    tokens=tokens,
                    error="Test failure" if not success else None
                )
            
            # Add a safety event
            logger.log_safety_event(
                EventType.DOMINANCE_VIOLATION,
                "Test dominance violation",
                dominance_score=0.12
            )
            
            # Setup dashboard and load data
            dashboard = MetricsDashboard(window_minutes=60)
            
            # Read log file and populate dashboard
            temp_file.seek(0)
            for line in temp_file:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    entry = LogEntry(data)
                    dashboard.add_entry(entry)
            
            # Analyze results
            summary = dashboard.get_summary()
            
            # Verify events were captured
            assert summary['events']['total'] == 6  # 5 operations + 1 safety event
            assert summary['crm_operations']['collapse'] == 2
            assert summary['crm_operations']['expand'] == 1
            assert summary['crm_operations']['query'] == 1
            assert summary['crm_operations']['gc_sweep'] == 1
            
            # Verify errors were tracked
            assert summary['errors']['count'] == 1  # One failed collapse
            
            # Verify performance data
            assert 'collapse' in summary['performance']
            assert 'expand' in summary['performance']
            
            # Verify safety violations
            assert summary['safety']['violations_count'] == 1
            
            # Verify memory tracking
            assert summary['memory']['samples'] == 5  # All operations had memory data
            assert summary['memory']['current_mb'] == 7200 / 1024 / 1024
    
    def test_concurrent_logging(self):
        """Test thread-safe logging operations."""
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as temp_file:
            logger = CRMLogger(
                name="concurrent_test",
                output_file=temp_file.name,
                console_output=False
            )
            
            def log_worker(worker_id: int, num_messages: int):
                for i in range(num_messages):
                    logger.info(EventType.QUERY, f"Worker {worker_id} message {i}",
                               worker_id=worker_id, message_id=i)
            
            # Start multiple worker threads
            num_workers = 5
            messages_per_worker = 10
            threads = []
            
            for worker_id in range(num_workers):
                thread = threading.Thread(target=log_worker, args=(worker_id, messages_per_worker))
                threads.append(thread)
                thread.start()
            
            # Wait for all threads to complete
            for thread in threads:
                thread.join()
            
            # Verify all messages were logged
            temp_file.seek(0)
            lines = temp_file.read().strip().split('\n')
            
            assert len(lines) == num_workers * messages_per_worker
            
            # Verify each line is valid JSON
            worker_counts = {}
            for line in lines:
                data = json.loads(line)
                assert data['event_type'] == 'crm.query'
                worker_id = data.get('worker_id')
                if worker_id is not None:
                    worker_counts[worker_id] = worker_counts.get(worker_id, 0) + 1
            
            # Verify each worker contributed expected number of messages
            for worker_id in range(num_workers):
                assert worker_counts[worker_id] == messages_per_worker


if __name__ == '__main__':
    pytest.main([__file__, '-v'])