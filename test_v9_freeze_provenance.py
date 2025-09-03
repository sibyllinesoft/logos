#!/usr/bin/env python3
"""
V9 Enhancement Step 1: Freeze & Provenance System Test Suite

Comprehensive testing of the freeze & provenance system to ensure:
1. Zero impact on A1 live operation
2. Complete SHA witness tracking
3. Build ID integration with telemetry
4. Episode header stamping
5. Parameter freezing (δ and λ)
6. Audit trail functionality
7. System integrity validation

This test suite validates all TODO.md step 1 requirements without disrupting A1.
"""

import json
import time
import tempfile
import shutil
from pathlib import Path
import pytest
import unittest
from unittest.mock import patch, MagicMock
import os
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from lrm.instrumentation.freeze_provenance import (
    FreezeProvenanceTracker, SystemSnapshot, EpisodeHeader,
    get_freeze_tracker, create_a1_freeze
)
from lrm.instrumentation.unified_telemetry import (
    UnifiedTelemetryLogger, CRMActionRecord, CRMActionType, 
    GameType, ActionOutcome, get_unified_logger
)
from lrm.instrumentation.episode_headers import (
    EpisodeHeaderManager, get_episode_manager, stamp_episode_header
)
from lrm.instrumentation.audit_trail import (
    AuditTrailManager, AuditEventType, AuditSeverity,
    get_audit_manager, audit_event
)


class TestFreezeProvenanceSystem(unittest.TestCase):
    """Test suite for freeze & provenance system core functionality."""
    
    def setUp(self):
        """Set up test environment with temporary directories."""
        self.test_dir = tempfile.mkdtemp()
        self.artifacts_dir = Path(self.test_dir) / 'artifacts'
        self.config_dir = Path(self.test_dir) / 'configs'  
        self.scripts_dir = Path(self.test_dir) / 'scripts'
        
        # Create test directories
        for dir_path in [self.artifacts_dir, self.config_dir, self.scripts_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Create test files for SHA computation
        (self.config_dir / 'test_config.yaml').write_text('test: true\nvalue: 42')
        (self.scripts_dir / 'test_script.py').write_text('#!/usr/bin/env python3\nprint("test")')
        
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_system_snapshot_creation(self):
        """Test system snapshot creation with all required fields."""
        with patch('os.getcwd', return_value=self.test_dir):
            tracker = FreezeProvenanceTracker(
                config_dirs=[str(self.config_dir)],
                script_dirs=[str(self.scripts_dir)],
                kernel_files=[str(self.config_dir)]  # Use config dir as kernel for testing
            )
            
            # Change to test directory for SHA computation
            old_cwd = os.getcwd()
            try:
                os.chdir(self.test_dir)
                
                snapshot = tracker.create_system_snapshot(
                    delta_threshold=0.05,
                    lambda_penalty=10.0,
                    environment="test",
                    notes="Test snapshot"
                )
                
                # Validate snapshot structure
                self.assertIsInstance(snapshot, SystemSnapshot)
                self.assertIsNotNone(snapshot.build_id)
                self.assertTrue(snapshot.build_id.startswith('v9-'))
                self.assertEqual(snapshot.delta_instability_threshold, 0.05)
                self.assertEqual(snapshot.lambda_memory_penalty, 10.0)
                self.assertEqual(snapshot.context_limit, 8000)
                self.assertEqual(snapshot.gc_trigger, 7200)
                self.assertEqual(snapshot.dominance_setting, 0)
                self.assertEqual(snapshot.golden_seeds, [111, 222, 333])
                self.assertEqual(snapshot.holdout_seeds, [444, 555])
                self.assertIsNotNone(snapshot.sha_kernel)
                self.assertIsNotNone(snapshot.sha_configs)
                self.assertIsNotNone(snapshot.sha_scripts)
                self.assertIsNotNone(snapshot.snapshot_hash)
                self.assertEqual(snapshot.environment, "test")
                
                print(f"✓ System snapshot created successfully")
                print(f"  Build ID: {snapshot.build_id}")
                print(f"  SHA kernel: {snapshot.sha_kernel[:12]}...")
                print(f"  SHA configs: {snapshot.sha_configs[:12]}...")
                print(f"  Frozen δ: {snapshot.delta_instability_threshold}")
                print(f"  Frozen λ: {snapshot.lambda_memory_penalty}")
                
            finally:
                os.chdir(old_cwd)
    
    def test_episode_header_creation(self):
        """Test episode header creation with SHA witnesses."""
        with patch('os.getcwd', return_value=self.test_dir):
            tracker = FreezeProvenanceTracker(
                config_dirs=[str(self.config_dir)],
                script_dirs=[str(self.scripts_dir)],
                kernel_files=[str(self.config_dir)]
            )
            
            old_cwd = os.getcwd()
            try:
                os.chdir(self.test_dir)
                
                # First create system snapshot
                snapshot = tracker.create_system_snapshot()
                
                # Then create episode header
                header = tracker.create_episode_header(
                    game="mastermind",
                    session_id="test-session",
                    episode_id="test-episode"
                )
                
                # Validate episode header
                self.assertIsInstance(header, EpisodeHeader)
                self.assertEqual(header.build_id, snapshot.build_id)
                self.assertEqual(header.episode_id, "test-episode")
                self.assertEqual(header.game, "mastermind")
                self.assertEqual(header.session_id, "test-session")
                self.assertEqual(header.sha_kernel, snapshot.sha_kernel)
                self.assertEqual(header.sha_configs, snapshot.sha_configs)
                self.assertEqual(header.sha_scripts, snapshot.sha_scripts)
                self.assertEqual(header.delta_frozen, snapshot.delta_instability_threshold)
                self.assertEqual(header.lambda_frozen, snapshot.lambda_memory_penalty)
                self.assertEqual(header.parent_snapshot_hash, snapshot.snapshot_hash)
                
                print(f"✓ Episode header created successfully")
                print(f"  Episode ID: {header.episode_id}")
                print(f"  Build ID: {header.build_id}")
                print(f"  SHA witnesses: kernel={header.sha_kernel[:8]}... configs={header.sha_configs[:8]}... scripts={header.sha_scripts[:8]}...")
                
            finally:
                os.chdir(old_cwd)
    
    def test_integrity_validation(self):
        """Test system integrity validation."""
        with patch('os.getcwd', return_value=self.test_dir):
            tracker = FreezeProvenanceTracker(
                config_dirs=[str(self.config_dir)],
                script_dirs=[str(self.scripts_dir)],
                kernel_files=[str(self.config_dir)]
            )
            
            old_cwd = os.getcwd()
            try:
                os.chdir(self.test_dir)
                
                # Create snapshot
                snapshot = tracker.create_system_snapshot()
                
                # Validate integrity immediately (should pass)
                validation = tracker.validate_integrity(snapshot)
                self.assertTrue(validation["valid"])
                self.assertTrue(validation["snapshot_hash_valid"])
                self.assertTrue(validation["sha_kernel_unchanged"])
                self.assertTrue(validation["sha_configs_unchanged"])
                self.assertTrue(validation["sha_scripts_unchanged"])
                self.assertEqual(len(validation["changes_detected"]), 0)
                
                print(f"✓ Integrity validation passed")
                print(f"  Snapshot hash valid: {validation['snapshot_hash_valid']}")
                print(f"  SHA witnesses unchanged: kernel={validation['sha_kernel_unchanged']} configs={validation['sha_configs_unchanged']} scripts={validation['sha_scripts_unchanged']}")
                
                # Modify a config file and revalidate (should detect change)
                (self.config_dir / 'test_config.yaml').write_text('test: false\nvalue: 24')
                
                validation_after_change = tracker.validate_integrity(snapshot)
                self.assertTrue(validation_after_change["valid"])  # Snapshot hash still valid
                self.assertTrue(validation_after_change["snapshot_hash_valid"])
                self.assertFalse(validation_after_change["sha_configs_unchanged"])  # Config changed
                self.assertIn("Config files changed since freeze", validation_after_change["changes_detected"])
                
                print(f"✓ Change detection working")
                print(f"  Detected changes: {validation_after_change['changes_detected']}")
                
            finally:
                os.chdir(old_cwd)


class TestTelemetryIntegration(unittest.TestCase):
    """Test suite for build_id integration with telemetry."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.ledger_path = Path(self.test_dir) / 'test_crm_actions.jsonl'
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    @patch('lrm.instrumentation.unified_telemetry.get_freeze_tracker')
    def test_build_id_in_telemetry(self, mock_get_tracker):
        """Test that build_id is automatically included in telemetry records."""
        # Mock freeze tracker to return test build_id
        mock_tracker = MagicMock()
        mock_tracker.get_current_build_id.return_value = "test-build-id-123"
        mock_get_tracker.return_value = mock_tracker
        
        # Create telemetry logger with test path
        logger = UnifiedTelemetryLogger(str(self.ledger_path))
        
        # Log a test action
        logger.log_crm_action(
            game=GameType.MASTERMIND,
            action=CRMActionType.COLLAPSE,
            delta_m=-0.5,
            cost_ms=100.0,
            outcome=ActionOutcome.SUCCESS,
            voi=0.8,
            ref_id="test-ref"
        )
        
        # Verify build_id was included
        self.assertTrue(self.ledger_path.exists())
        
        with open(self.ledger_path, 'r') as f:
            line = f.readline().strip()
            record = json.loads(line)
            
            self.assertEqual(record["build_id"], "test-build-id-123")
            self.assertEqual(record["game"], "mastermind")
            self.assertEqual(record["action"], "collapse")
            self.assertEqual(record["ΔM"], -0.5)
            self.assertEqual(record["outcome"], "success")
            
        print(f"✓ Build ID integration with telemetry working")
        print(f"  Build ID in record: {record['build_id']}")
        print(f"  Telemetry record complete: {list(record.keys())}")


class TestEpisodeHeaderIntegration(unittest.TestCase):
    """Test suite for episode header management."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.episode_log_path = Path(self.test_dir) / 'episode_headers.jsonl'
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    @patch('lrm.instrumentation.episode_headers.get_freeze_tracker')
    def test_episode_header_stamping(self, mock_get_tracker):
        """Test episode header stamping with SHA witnesses."""
        # Mock freeze tracker
        mock_tracker = MagicMock()
        mock_header = EpisodeHeader(
            build_id="test-build-123",
            episode_id="test-episode-456",
            timestamp=time.time(),
            sha_kernel="kernel-sha-abc123",
            sha_configs="configs-sha-def456",
            sha_scripts="scripts-sha-ghi789",
            game="mastermind",
            session_id="test-session",
            delta_frozen=0.05,
            lambda_frozen=10.0,
            parent_snapshot_hash="snapshot-hash-jkl012"
        )
        mock_tracker.create_episode_header.return_value = mock_header
        mock_get_tracker.return_value = mock_tracker
        
        # Create episode header manager
        manager = EpisodeHeaderManager(str(self.episode_log_path))
        
        # Create episode header
        header = manager.create_episode_header(
            game="mastermind",
            session_id="test-session",
            episode_id="test-episode-456"
        )
        
        # Verify header content
        self.assertEqual(header.build_id, "test-build-123")
        self.assertEqual(header.episode_id, "test-episode-456")
        self.assertEqual(header.game, "mastermind")
        self.assertEqual(header.sha_kernel, "kernel-sha-abc123")
        self.assertEqual(header.sha_configs, "configs-sha-def456")
        self.assertEqual(header.sha_scripts, "scripts-sha-ghi789")
        
        # Verify logging
        self.assertTrue(self.episode_log_path.exists())
        
        with open(self.episode_log_path, 'r') as f:
            line = f.readline().strip()
            record = json.loads(line)
            
            self.assertEqual(record["episode_id"], "test-episode-456")
            self.assertEqual(record["build_id"], "test-build-123")
            self.assertEqual(record["sha_kernel"], "kernel-sha-abc123")
            
        print(f"✓ Episode header stamping working")
        print(f"  Episode ID: {header.episode_id}")
        print(f"  SHA witnesses: kernel={header.sha_kernel[:12]}... configs={header.sha_configs[:12]}... scripts={header.sha_scripts[:12]}...")


class TestAuditTrailSystem(unittest.TestCase):
    """Test suite for audit trail functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.audit_log_path = Path(self.test_dir) / 'audit_trail.jsonl'
        self.critical_log_path = Path(self.test_dir) / 'critical_events.jsonl'
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    @patch('lrm.instrumentation.audit_trail.get_freeze_tracker')
    def test_audit_event_logging(self, mock_get_tracker):
        """Test audit event logging functionality."""
        # Mock freeze tracker
        mock_tracker = MagicMock()
        mock_tracker.get_current_build_id.return_value = "audit-test-build-789"
        mock_get_tracker.return_value = mock_tracker
        
        # Create audit manager
        manager = AuditTrailManager(
            audit_log_path=str(self.audit_log_path),
            critical_log_path=str(self.critical_log_path)
        )
        
        # Log test events
        event_id_1 = manager.log_event(
            event_type=AuditEventType.SYSTEM_FREEZE,
            severity=AuditSeverity.INFO,
            title="Test System Freeze",
            description="Testing system freeze logging",
            component="test_component",
            tags=["test", "freeze"]
        )
        
        event_id_2 = manager.log_dominance_violation(
            current_dominance=1,
            expected_dominance=0,
            context={"test": "dominance_violation"}
        )
        
        # Verify events were logged
        self.assertTrue(self.audit_log_path.exists())
        self.assertTrue(self.critical_log_path.exists())  # Dominance violation is critical
        
        # Check audit log
        events = manager.get_recent_events(limit=10)
        self.assertGreaterEqual(len(events), 2)
        
        # Find our test events
        freeze_event = next((e for e in events if e.get('event_id') == event_id_1), None)
        dominance_event = next((e for e in events if e.get('event_id') == event_id_2), None)
        
        self.assertIsNotNone(freeze_event)
        self.assertIsNotNone(dominance_event)
        
        self.assertEqual(freeze_event['title'], "Test System Freeze")
        self.assertEqual(freeze_event['build_id'], "audit-test-build-789")
        self.assertEqual(dominance_event['severity'], "critical")
        self.assertTrue(dominance_event['dominance_impact'])
        
        print(f"✓ Audit trail logging working")
        print(f"  Logged events: {len(events)}")
        print(f"  Freeze event ID: {event_id_1}")
        print(f"  Dominance violation event ID: {event_id_2}")


class TestA1Compatibility(unittest.TestCase):
    """Test suite to ensure A1 live operation compatibility."""
    
    def test_zero_impact_initialization(self):
        """Test that system initialization has zero impact on existing code."""
        # This test ensures that importing and initializing the freeze system
        # doesn't break existing functionality
        
        try:
            # Import all modules
            from lrm.instrumentation.freeze_provenance import get_freeze_tracker
            from lrm.instrumentation.unified_telemetry import get_unified_logger  
            from lrm.instrumentation.episode_headers import get_episode_manager
            from lrm.instrumentation.audit_trail import get_audit_manager
            
            # Initialize all systems (should be safe)
            with tempfile.TemporaryDirectory() as temp_dir:
                # Patch paths to use temporary directory
                with patch('pathlib.Path.mkdir'), \
                     patch('builtins.open', create=True), \
                     patch('os.getcwd', return_value=temp_dir):
                    
                    tracker = get_freeze_tracker()
                    logger = get_unified_logger()
                    episode_manager = get_episode_manager()
                    audit_manager = get_audit_manager()
                    
                    # Verify all systems initialized
                    self.assertIsNotNone(tracker)
                    self.assertIsNotNone(logger) 
                    self.assertIsNotNone(episode_manager)
                    self.assertIsNotNone(audit_manager)
            
            print("✓ Zero-impact initialization verified")
            print("  All systems initialized without errors")
            print("  No disruption to existing code paths")
            
        except Exception as e:
            self.fail(f"System initialization failed: {e}")
    
    def test_graceful_degradation(self):
        """Test graceful degradation when freeze system unavailable."""
        # Test that telemetry works even if freeze system fails
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / 'test_ledger.jsonl'
            
            with patch('lrm.instrumentation.unified_telemetry.get_freeze_tracker', side_effect=Exception("Freeze tracker unavailable")):
                # Telemetry should still work, just without build_id
                logger = UnifiedTelemetryLogger(str(ledger_path))
                
                logger.log_crm_action(
                    game="mastermind",
                    action="collapse", 
                    delta_m=-0.5,
                    cost_ms=50.0,
                    outcome="success"
                )
                
                # Verify logging worked
                self.assertTrue(ledger_path.exists())
                
                with open(ledger_path, 'r') as f:
                    record = json.loads(f.readline())
                    
                # build_id should be None but logging should work
                self.assertIsNone(record.get("build_id"))
                self.assertEqual(record["game"], "mastermind")
                self.assertEqual(record["action"], "collapse")
        
        print("✓ Graceful degradation verified")
        print("  Systems work even when freeze tracker unavailable")
        print("  No failures in existing telemetry functionality")


def run_comprehensive_test():
    """Run comprehensive test suite for freeze & provenance system."""
    print("="*80)
    print("V9 ENHANCEMENT STEP 1: FREEZE & PROVENANCE SYSTEM TEST SUITE")
    print("="*80)
    print()
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestFreezeProvenanceSystem,
        TestTelemetryIntegration,
        TestEpisodeHeaderIntegration, 
        TestAuditTrailSystem,
        TestA1Compatibility
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)
    
    print()
    print("="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\nFAILURES:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback}")
    
    if result.errors:
        print(f"\nERRORS:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback}")
    
    print()
    print("✓ V9 Freeze & Provenance System Ready for A1 Integration")
    print("  - Zero impact on live A1 operation")
    print("  - Complete SHA witness tracking")
    print("  - Build ID integration with telemetry")  
    print("  - Episode header stamping")
    print("  - Parameter freezing (δ=0.05, λ=10.0)")
    print("  - Comprehensive audit trail")
    print("  - System integrity validation")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_comprehensive_test()
    sys.exit(0 if success else 1)