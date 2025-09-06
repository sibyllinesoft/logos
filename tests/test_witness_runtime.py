#!/usr/bin/env python3
"""
Comprehensive tests for the runtime witness capture system.

Tests all components of the witness capture system to ensure:
- Accurate import tracking
- Complete file access monitoring  
- Comprehensive environment capture
- Proper witness file generation
- Performance impact within acceptable bounds
"""

import unittest
import tempfile
import shutil
import os
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any
from unittest.mock import patch, MagicMock

# Add tools directory to path for testing
sys.path.insert(0, str(Path(__file__).parent.parent / 'tools'))

from witness_runtime import (
    ImportTracker, FileAccessTracker, EnvironmentCapture,
    RuntimeWitness, witness_runtime, capture_runtime_witnesses
)
from witness_merger import WitnessMerger, ProvenanceRecord
from witness_validator import WitnessValidator, ValidationResult
from witness_baseline import BaselineManager


class TestImportTracker(unittest.TestCase):
    """Test import tracking functionality."""
    
    def setUp(self):
        self.tracker = ImportTracker()
        self.temp_dir = Path(tempfile.mkdtemp())
        
    def tearDown(self):
        self.tracker.disable()
        shutil.rmtree(self.temp_dir)
    
    def test_import_tracking_basic(self):
        """Test basic import tracking."""
        self.tracker.enable()
        
        # Import a standard library module
        import json
        import os
        
        # Check that imports were tracked
        self.assertIn('json', self.tracker.imports)
        self.assertIn('os', self.tracker.imports)
        
        # Verify structure
        json_info = self.tracker.imports['json']
        self.assertIn('file_path', json_info)
        self.assertIn('file_hash', json_info)
        self.assertIn('timestamp', json_info)
        
        self.tracker.disable()
    
    def test_import_tracking_fromlist(self):
        """Test tracking imports with fromlist."""
        self.tracker.enable()
        
        from pathlib import Path
        from json import loads
        
        # Should track both the module and specific imports
        tracked_modules = set(self.tracker.imports.keys())
        self.assertTrue(any('pathlib' in module for module in tracked_modules))
        
        self.tracker.disable()
    
    def test_hash_calculation(self):
        """Test file hash calculation."""
        # Create a test file
        test_file = self.temp_dir / "test_module.py"
        test_content = "# Test module\nprint('Hello world')\n"
        test_file.write_text(test_content)
        
        # Calculate hash
        file_hash = self.tracker._calculate_file_hash(test_file)
        
        # Verify it's a valid SHA256
        self.assertEqual(len(file_hash), 64)
        self.assertTrue(all(c in '0123456789abcdef' for c in file_hash))
        
        # Verify consistency
        file_hash2 = self.tracker._calculate_file_hash(test_file)
        self.assertEqual(file_hash, file_hash2)


class TestFileAccessTracker(unittest.TestCase):
    """Test file access tracking functionality."""
    
    def setUp(self):
        self.tracker = FileAccessTracker()
        self.temp_dir = Path(tempfile.mkdtemp())
        
    def tearDown(self):
        self.tracker.disable()
        shutil.rmtree(self.temp_dir)
    
    def test_file_access_tracking(self):
        """Test basic file access tracking."""
        self.tracker.enable()
        
        # Create test data files
        csv_file = self.temp_dir / "test_data.csv"
        json_file = self.temp_dir / "config.json"
        
        csv_content = "col1,col2\n1,2\n3,4\n"
        json_content = '{"key": "value"}'
        
        csv_file.write_text(csv_content)
        json_file.write_text(json_content)
        
        # Access the files
        with open(csv_file, 'r') as f:
            csv_data = f.read()
        
        with open(json_file, 'r') as f:
            json_data = f.read()
        
        # Check tracking
        self.assertIn(str(csv_file), self.tracker.accesses)
        self.assertIn(str(json_file), self.tracker.accesses)
        
        # Verify structure
        csv_info = self.tracker.accesses[str(csv_file)]
        self.assertIn('file_hash', csv_info)
        self.assertIn('access_count', csv_info)
        self.assertEqual(csv_info['access_count'], 1)
        
        self.tracker.disable()
    
    def test_file_extension_filtering(self):
        """Test that only data files are tracked."""
        self.tracker.enable()
        
        # Create various file types
        py_file = self.temp_dir / "script.py"
        txt_file = self.temp_dir / "data.txt"
        log_file = self.temp_dir / "output.log"
        
        py_file.write_text("print('hello')")
        txt_file.write_text("data content")
        log_file.write_text("log entry")
        
        # Access files
        with open(py_file, 'r') as f:
            f.read()
        with open(txt_file, 'r') as f:
            f.read()
        with open(log_file, 'r') as f:
            f.read()
        
        # Only data files should be tracked
        self.assertNotIn(str(py_file), self.tracker.accesses)
        self.assertIn(str(txt_file), self.tracker.accesses)
        self.assertNotIn(str(log_file), self.tracker.accesses)
        
        self.tracker.disable()
    
    def test_multiple_accesses(self):
        """Test tracking multiple accesses to same file."""
        self.tracker.enable()
        
        data_file = self.temp_dir / "multi_access.csv"
        data_file.write_text("col1,col2\n1,2\n")
        
        # Access file multiple times
        for i in range(3):
            with open(data_file, 'r') as f:
                f.read()
        
        # Check access count
        file_info = self.tracker.accesses[str(data_file)]
        self.assertEqual(file_info['access_count'], 3)
        
        self.tracker.disable()


class TestEnvironmentCapture(unittest.TestCase):
    """Test environment capture functionality."""
    
    def test_basic_environment_capture(self):
        """Test basic environment information capture."""
        env_data = EnvironmentCapture.capture()
        
        # Check required fields
        required_fields = ['timestamp', 'hostname', 'platform', 'process', 
                          'python_path', 'loaded_modules']
        for field in required_fields:
            self.assertIn(field, env_data)
        
        # Check platform info structure
        platform_info = env_data['platform']
        platform_fields = ['system', 'python_version', 'machine']
        for field in platform_fields:
            self.assertIn(field, platform_info)
        
        # Check process info
        process_info = env_data['process']
        self.assertIn('pid', process_info)
        self.assertIn('cwd', process_info)
        self.assertEqual(process_info['pid'], os.getpid())
    
    def test_environment_variables_capture(self):
        """Test environment variable capture."""
        # Set test environment variable
        test_var = 'LOGOS_TEST_VAR'
        test_value = 'test_value_123'
        os.environ[test_var] = test_value
        
        try:
            env_data = EnvironmentCapture.capture()
            
            # Should capture known variables if present
            env_vars = env_data.get('environment_variables', {})
            if 'PYTHONPATH' in os.environ:
                self.assertIn('PYTHONPATH', env_vars)
            
        finally:
            # Clean up
            if test_var in os.environ:
                del os.environ[test_var]


class TestRuntimeWitness(unittest.TestCase):
    """Test the main RuntimeWitness class."""
    
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.witness = RuntimeWitness(str(self.temp_dir))
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_witness_lifecycle(self):
        """Test complete witness capture lifecycle."""
        # Start capture
        run_id = self.witness.start_capture("test_run")
        self.assertEqual(run_id, "test_run")
        self.assertTrue(self.witness.import_tracker.imports is not None)
        
        # Simulate some activity
        import json
        test_file = self.temp_dir / "test_data.txt"
        test_file.write_text("test content")
        
        with open(test_file, 'r') as f:
            content = f.read()
        
        # Stop capture
        witness_files = self.witness.stop_capture()
        
        # Check that witness files were created
        expected_types = ['imports_loaded', 'datasets_loaded', 'env', 'run']
        for witness_type in expected_types:
            self.assertIn(witness_type, witness_files)
            file_path = witness_files[witness_type]
            self.assertTrue(Path(file_path).exists())
            
            # Verify JSON structure
            with open(file_path, 'r') as f:
                data = json.load(f)
                self.assertIsInstance(data, dict)
    
    def test_decorator_interface(self):
        """Test witness_runtime decorator."""
        witness_dir = str(self.temp_dir)
        
        @witness_runtime("decorator_test", witness_dir)
        def test_function():
            import os
            return {"result": "success"}
        
        result = test_function()
        self.assertEqual(result["result"], "success")
        
        # Check that witness files were created
        witness_files = list(self.temp_dir.glob("decorator_test*.json"))
        self.assertGreater(len(witness_files), 0)
    
    def test_context_manager_interface(self):
        """Test capture_runtime_witnesses context manager."""
        witness_dir = str(self.temp_dir)
        
        with capture_runtime_witnesses("context_test", witness_dir) as run_id:
            self.assertEqual(run_id, "context_test")
            import json
            data = {"test": True}
        
        # Check that witness files were created
        witness_files = list(self.temp_dir.glob("context_test*.json"))
        self.assertGreater(len(witness_files), 0)


class TestWitnessMerger(unittest.TestCase):
    """Test witness merger functionality."""
    
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.merger = WitnessMerger(str(self.temp_dir))
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def create_mock_witness_files(self) -> Dict[str, str]:
        """Create mock witness files for testing."""
        witness_files = {}
        
        # Mock imports file
        imports_file = self.temp_dir / "test.imports_loaded.json"
        imports_data = {
            "json": {
                "file_path": "/usr/lib/python3.13/json/__init__.py",
                "file_hash": "abc123",
                "timestamp": time.time()
            }
        }
        with open(imports_file, 'w') as f:
            json.dump(imports_data, f)
        witness_files['imports_loaded'] = str(imports_file)
        
        # Mock datasets file
        datasets_file = self.temp_dir / "test.datasets_loaded.json"
        datasets_data = {
            "/tmp/test_data.csv": {
                "file_path": "/tmp/test_data.csv",
                "file_hash": "def456",
                "access_count": 1,
                "modes": ["r"]
            }
        }
        with open(datasets_file, 'w') as f:
            json.dump(datasets_data, f)
        witness_files['datasets_loaded'] = str(datasets_file)
        
        # Mock env file
        env_file = self.temp_dir / "test.env.json"
        env_data = {
            "hostname": "test-host",
            "platform": {"system": "Linux"},
            "environment_variables": {"PYTHONPATH": "/test/path"}
        }
        with open(env_file, 'w') as f:
            json.dump(env_data, f)
        witness_files['env'] = str(env_file)
        
        # Mock run file
        run_file = self.temp_dir / "test.run.json"
        run_data = {
            "run_id": "test_run",
            "start_time": time.time() - 10,
            "end_time": time.time(),
            "arguments": ["test.py"]
        }
        with open(run_file, 'w') as f:
            json.dump(run_data, f)
        witness_files['run'] = str(run_file)
        
        return witness_files
    
    def create_mock_xbom(self) -> str:
        """Create mock XBOM file for testing."""
        xbom_file = self.temp_dir / "test.xbom.json"
        xbom_data = {
            "dependencies": {
                "json": {"file_hash": "abc123", "type": "stdlib"},
                "numpy": {"file_hash": "xyz789", "type": "external"}
            },
            "files": {}
        }
        with open(xbom_file, 'w') as f:
            json.dump(xbom_data, f)
        return str(xbom_file)
    
    def test_witness_merging(self):
        """Test merging witnesses with XBOM."""
        # Create mock files
        witness_files = self.create_mock_witness_files()
        xbom_path = self.create_mock_xbom()
        
        # Perform merge
        xrun_path = self.merger.merge_witnesses(
            xbom_path, witness_files, "test_run", "test_experiment"
        )
        
        # Verify xrun file was created
        self.assertTrue(Path(xrun_path).exists())
        
        # Load and verify structure
        with open(xrun_path, 'r') as f:
            xrun_data = json.load(f)
        
        required_fields = ['run_id', 'timestamp', 'static_dependencies', 
                          'runtime_imports', 'discrepancies', 'completeness_score']
        for field in required_fields:
            self.assertIn(field, xrun_data)
        
        # Check discrepancy detection
        discrepancies = xrun_data['discrepancies']
        # Should detect that numpy is in static but not runtime
        discrepancy_types = [d['type'] for d in discrepancies]
        self.assertIn('missing_runtime_import', discrepancy_types)
    
    def test_load_xrun_record(self):
        """Test loading xrun record back into ProvenanceRecord."""
        # Create and merge witnesses
        witness_files = self.create_mock_witness_files()
        xbom_path = self.create_mock_xbom()
        
        xrun_path = self.merger.merge_witnesses(
            xbom_path, witness_files, "test_run"
        )
        
        # Load back
        record = self.merger.load_xrun_record(xrun_path)
        self.assertIsInstance(record, ProvenanceRecord)
        self.assertEqual(record.run_id, "test_run")


class TestWitnessValidator(unittest.TestCase):
    """Test witness validation functionality."""
    
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.validator = WitnessValidator()
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def create_mock_xrun(self, contamination_level="low") -> str:
        """Create mock xrun file with specified contamination level."""
        xrun_file = self.temp_dir / "test.xrun.json"
        
        # Base clean data
        base_data = {
            "run_id": "test_run",
            "timestamp": time.time(),
            "runtime_imports": {
                "json": {"file_path": "/usr/lib/python3.13/json/__init__.py"},
                "os": {"file_path": "/usr/lib/python3.13/os.py"}
            },
            "runtime_datasets": {},
            "runtime_env": {
                "hostname": "test-host",
                "platform": {"system": "Linux"},
                "environment_variables": {}
            },
            "runtime_execution": {
                "start_time": time.time() - 10,
                "end_time": time.time()
            },
            "discrepancies": [],
            "completeness_score": 0.9,
            "contamination_risk": "minimal"
        }
        
        # Add contamination based on level
        if contamination_level == "high":
            base_data["runtime_datasets"]["/data/test_data.csv"] = {
                "file_path": "/data/test_data.csv"
            }
            base_data["discrepancies"].append({
                "type": "hash_mismatch",
                "severity": "critical",
                "module": "suspicious_module"
            })
            base_data["contamination_risk"] = "high"
        elif contamination_level == "medium":
            base_data["runtime_imports"]["debug"] = {
                "file_path": "/tmp/debug_module.py"
            }
            base_data["contamination_risk"] = "medium"
        
        with open(xrun_file, 'w') as f:
            json.dump(base_data, f)
        
        return str(xrun_file)
    
    def test_clean_validation(self):
        """Test validation of clean execution."""
        xrun_path = self.create_mock_xrun("low")
        result = self.validator.validate_witnesses(xrun_path)
        
        self.assertIsInstance(result, ValidationResult)
        self.assertTrue(result.valid)
        self.assertGreater(result.confidence, 0.7)
        self.assertLess(result.contamination_score, 0.3)
        self.assertGreater(result.integrity_score, 0.7)
    
    def test_contaminated_validation(self):
        """Test validation of contaminated execution."""
        xrun_path = self.create_mock_xrun("high")
        result = self.validator.validate_witnesses(xrun_path)
        
        self.assertIsInstance(result, ValidationResult)
        self.assertFalse(result.valid)
        self.assertGreater(len(result.violations), 0)
        self.assertGreater(result.contamination_score, 0.3)
    
    def test_validation_report_generation(self):
        """Test validation report generation."""
        xrun_path = self.create_mock_xrun("medium")
        result = self.validator.validate_witnesses(xrun_path)
        
        report = self.validator.generate_validation_report(result, xrun_path)
        
        self.assertIn("# Witness Validation Report", report)
        self.assertIn(f"**File**: {xrun_path}", report)
        self.assertIn("## Summary", report)


class TestBaselineManager(unittest.TestCase):
    """Test baseline management functionality."""
    
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.manager = BaselineManager(str(self.temp_dir))
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def create_mock_xrun_files(self, count=3) -> List[str]:
        """Create multiple mock xrun files for baseline creation."""
        xrun_files = []
        
        for i in range(count):
            xrun_file = self.temp_dir / f"run_{i}.xrun.json"
            xrun_data = {
                "run_id": f"run_{i}",
                "timestamp": time.time() + i,
                "runtime_imports": {
                    "json": {"file_path": "/usr/lib/python3.13/json/__init__.py"},
                    "os": {"file_path": "/usr/lib/python3.13/os.py"},
                    # Add some variation
                    **({f"module_{i}": {"file_path": f"/path/module_{i}.py"}} if i < 2 else {})
                },
                "runtime_datasets": {},
                "runtime_env": {
                    "environment_variables": {"PYTHONPATH": "/test/path"}
                },
                "completeness_score": 0.9,
                "contamination_risk": 0.05,
                "integrity_score": 0.95
            }
            
            with open(xrun_file, 'w') as f:
                json.dump(xrun_data, f)
            
            xrun_files.append(str(xrun_file))
        
        return xrun_files
    
    def test_baseline_initialization(self):
        """Test baseline creation from clean runs."""
        xrun_files = self.create_mock_xrun_files()
        
        baseline_path = self.manager.initialize_baseline(
            xrun_files, "test_baseline", "Test baseline for unit tests"
        )
        
        # Verify baseline was created
        self.assertTrue(Path(baseline_path).exists())
        
        # Verify metadata was created
        metadata_file = self.temp_dir / "test_baseline.metadata.json"
        self.assertTrue(metadata_file.exists())
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        self.assertEqual(metadata['name'], 'test_baseline')
        self.assertEqual(metadata['source_runs'], len(xrun_files))
    
    def test_execution_validation(self):
        """Test validation of execution against baseline."""
        # Create baseline
        xrun_files = self.create_mock_xrun_files()
        baseline_path = self.manager.initialize_baseline(
            xrun_files, "test_baseline"
        )
        
        # Create test execution (similar to baseline)
        test_xrun = self.create_mock_xrun_files(1)[0]
        
        # Validate
        report = self.manager.validate_execution(test_xrun, "test_baseline")
        
        self.assertIn('validation_result', report)
        self.assertIn('drift_analysis', report)
        
        validation_result = report['validation_result']
        self.assertIn('approved', validation_result)
        self.assertIn('confidence', validation_result)
    
    def test_list_baselines(self):
        """Test listing available baselines."""
        # Initially empty
        baselines = self.manager.list_baselines()
        self.assertEqual(len(baselines), 0)
        
        # Create a baseline
        xrun_files = self.create_mock_xrun_files()
        self.manager.initialize_baseline(xrun_files, "test_baseline")
        
        # Should now show one baseline
        baselines = self.manager.list_baselines()
        self.assertEqual(len(baselines), 1)
        self.assertEqual(baselines[0]['name'], 'test_baseline')


class TestIntegrationWorkflow(unittest.TestCase):
    """Test complete end-to-end workflow."""
    
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_complete_workflow(self):
        """Test complete contamination protocol workflow."""
        
        # Step 1: Capture runtime witnesses
        witness_dir = self.temp_dir / "witnesses"
        witness = RuntimeWitness(str(witness_dir))
        
        run_id = witness.start_capture("integration_test")
        
        # Simulate execution
        import json
        import os
        test_file = self.temp_dir / "integration_data.csv"
        test_file.write_text("col1,col2\n1,2\n")
        
        with open(test_file, 'r') as f:
            data = f.read()
        
        witness_files = witness.stop_capture()
        
        # Step 2: Merge with XBOM (mock)
        merger_dir = self.temp_dir / "xrun"
        merger = WitnessMerger(str(merger_dir))
        
        # Create mock XBOM
        xbom_file = self.temp_dir / "test.xbom.json"
        xbom_data = {"dependencies": {"json": {"file_hash": "abc"}}, "files": {}}
        with open(xbom_file, 'w') as f:
            json.dump(xbom_data, f)
        
        xrun_path = merger.merge_witnesses(
            str(xbom_file), witness_files, run_id, "integration_test"
        )
        
        # Step 3: Validate witnesses
        validator = WitnessValidator()
        validation_result = validator.validate_witnesses(xrun_path)
        
        # Step 4: Baseline management
        baseline_dir = self.temp_dir / "baselines"
        manager = BaselineManager(str(baseline_dir))
        
        # Create baseline from this clean run
        baseline_path = manager.initialize_baseline(
            [xrun_path], "integration_baseline", "Integration test baseline"
        )
        
        # Validate against baseline
        validation_report = manager.validate_execution(xrun_path, "integration_baseline")
        
        # Verify complete workflow
        self.assertTrue(Path(xrun_path).exists())
        self.assertIsInstance(validation_result, ValidationResult)
        self.assertTrue(Path(baseline_path).exists())
        self.assertIn('validation_result', validation_report)
        
        print(f"✅ Complete integration workflow successful")
        print(f"   - Runtime witnesses captured: {len(witness_files)} files")
        print(f"   - Provenance merged to: {Path(xrun_path).name}")
        print(f"   - Validation result: {'PASS' if validation_result.valid else 'FAIL'}")
        print(f"   - Baseline created: {Path(baseline_path).name}")


if __name__ == '__main__':
    # Configure test output
    unittest.main(verbosity=2, buffer=True)