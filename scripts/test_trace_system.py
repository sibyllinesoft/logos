#!/usr/bin/env python3
"""
ARC Trace System Integration Test

Comprehensive end-to-end test of the complete trace replay system:
1. Generates sample episode JSONL data with all event types
2. Tests arc_trace_export.py to generate traces  
3. Tests validate_trace.py to validate generated traces
4. Verifies HTML player compatibility and file constraints
5. Demonstrates complete pipeline with multiple sample traces

Usage:
    python scripts/test_trace_system.py
    python scripts/test_trace_system.py --verbose
    python scripts/test_trace_system.py --keep-temp
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)


class TraceSystemTester:
    """Integration tester for the complete ARC trace replay system."""
    
    def __init__(self, keep_temp: bool = False):
        self.keep_temp = keep_temp
        self.temp_dir = None
        self.results = {
            'episodes_generated': 0,
            'traces_exported': 0,
            'traces_validated': 0,
            'validation_errors': [],
            'file_sizes': [],
            'max_file_size': 0,
            'total_events': 0,
            'pipeline_success': False
        }
        
    def run_complete_test(self) -> bool:
        """Run the complete integration test suite."""
        logger.info("🚀 Starting ARC Trace System Integration Test")
        
        try:
            # Setup test environment
            self._setup_test_environment()
            
            # Step 1: Generate sample JSONL episodes
            logger.info("📝 Step 1: Generating sample episode data...")
            episodes_file = self._generate_sample_episodes()
            self.results['episodes_generated'] = self._count_jsonl_lines(episodes_file)
            logger.info(f"✅ Generated {self.results['episodes_generated']} episodes")
            
            # Step 2: Export traces using arc_trace_export.py
            logger.info("🔄 Step 2: Exporting traces...")
            traces_dir = self.temp_dir / "traces"
            export_success = self._run_trace_export(episodes_file, traces_dir)
            if not export_success:
                logger.error("❌ Trace export failed")
                return False
                
            # Count exported traces and collect stats
            trace_files = list(traces_dir.glob("*.json"))
            self.results['traces_exported'] = len(trace_files)
            logger.info(f"✅ Exported {self.results['traces_exported']} traces")
            
            # Step 3: Validate traces using validate_trace.py
            logger.info("🔍 Step 3: Validating traces...")
            validation_success = self._run_trace_validation(trace_files)
            if not validation_success:
                logger.error("❌ Trace validation failed")
                return False
                
            # Step 4: Integration validation
            logger.info("🔧 Step 4: Running integration validation...")
            integration_success = self._run_integration_validation(trace_files)
            if not integration_success:
                logger.error("❌ Integration validation failed")
                return False
                
            # Step 5: Demo showcase
            logger.info("🎨 Step 5: Creating demonstration showcase...")
            self._create_demo_showcase(trace_files)
            
            self.results['pipeline_success'] = True
            logger.info("🎉 Complete pipeline test successful!")
            return True
            
        except Exception as e:
            logger.error(f"💥 Integration test failed with error: {e}")
            return False
            
        finally:
            self._cleanup_test_environment()
    
    def _setup_test_environment(self):
        """Setup temporary test environment."""
        self.temp_dir = Path(tempfile.mkdtemp(prefix="arc_trace_test_"))
        logger.info(f"🏗️  Test environment: {self.temp_dir}")
        
    def _cleanup_test_environment(self):
        """Cleanup test environment unless keep_temp is True."""
        if self.temp_dir and not self.keep_temp:
            shutil.rmtree(self.temp_dir)
            logger.info("🧹 Cleaned up test environment")
        elif self.temp_dir and self.keep_temp:
            logger.info(f"🗂️  Test files kept at: {self.temp_dir}")
    
    def _generate_sample_episodes(self) -> Path:
        """Generate sample episode JSONL data with all event types."""
        episodes_file = self.temp_dir / "sample_episodes.jsonl"
        
        # Generate 3 different types of episodes
        episodes = [
            self._create_hypothesis_episode(),
            self._create_voi_episode(), 
            self._create_full_pipeline_episode()
        ]
        
        with open(episodes_file, 'w') as f:
            for episode in episodes:
                f.write(json.dumps(episode) + '\n')
                
        return episodes_file
    
    def _create_hypothesis_episode(self) -> Dict[str, Any]:
        """Create episode focused on hypothesis scoring."""
        return {
            "task_id": "test_hyp_001",
            "seed": 42,
            "initial_grid": [[0, 1, 0], [1, 2, 1], [0, 1, 0]],
            "build": {
                "kernel": "arc-test-v1.0",
                "configs": "test-config", 
                "scripts": "test-scripts"
            },
            "train_pairs": [
                {
                    "input": [[0, 1], [1, 0]],
                    "output": [[1, 0], [0, 1]]
                }
            ],
            "events": [
                {
                    "type": "hypothesis_scoring",
                    "timestamp": 10,
                    "hypotheses": [
                        {
                            "program": "transpose",
                            "mdl": 2.5,
                            "credibility": 0.8
                        },
                        {
                            "program": "flip_diagonal",
                            "mdl": 3.1,
                            "credibility": 0.6
                        }
                    ]
                },
                {
                    "type": "grid_edit",
                    "timestamp": 20,
                    "grid_patch": [[0, 0, 2], [1, 1, 0]]
                },
                {
                    "type": "finalize",
                    "timestamp": 30,
                    "final_grid": [[2, 1, 0], [1, 0, 1], [0, 1, 0]],
                    "result": "correct"
                }
            ],
            "gc_threshold": 500
        }
    
    def _create_voi_episode(self) -> Dict[str, Any]:
        """Create episode focused on VOI scoring."""
        return {
            "task_id": "test_voi_002", 
            "seed": 123,
            "initial_grid": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "build": {
                "kernel": "arc-test-v1.0",
                "configs": "test-config",
                "scripts": "test-scripts"
            },
            "events": [
                {
                    "type": "voi_scoring",
                    "timestamp": 15,
                    "voi_bars": [
                        ["pattern_detection", 0.7],
                        ["color_analysis", 0.5],
                        ["spatial_relations", 0.3]
                    ]
                },
                {
                    "type": "memory_operation",
                    "timestamp": 25,
                    "memory_pressure": 0.4,
                    "forced_expand_rate": 0.1
                },
                {
                    "type": "decision",
                    "timestamp": 35,
                    "dominance_margin": 0.15,
                    "ece_bin": [0.02, 50]
                },
                {
                    "type": "finalize",
                    "timestamp": 45,
                    "final_grid": [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
                    "result": "wrong"
                }
            ]
        }
    
    def _create_full_pipeline_episode(self) -> Dict[str, Any]:
        """Create episode with all event types for comprehensive testing."""
        return {
            "task_id": "test_full_003",
            "seed": 456,
            "initial_grid": [
                [0, 0, 1, 1, 0, 0],
                [0, 1, 2, 2, 1, 0], 
                [1, 2, 3, 3, 2, 1],
                [1, 2, 3, 3, 2, 1],
                [0, 1, 2, 2, 1, 0],
                [0, 0, 1, 1, 0, 0]
            ],
            "build": {
                "kernel": "arc-test-v2.1",
                "configs": "full-test-config",
                "scripts": "comprehensive-scripts"
            },
            "train_pairs": [
                {
                    "input": [[1, 2], [3, 4]],
                    "output": [[4, 3], [2, 1]]
                },
                {
                    "input": [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                    "output": [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
                }
            ],
            "events": [
                {
                    "type": "hypothesis_scoring",
                    "timestamp": 5,
                    "hypotheses": [
                        {"program": "rotate_180", "mdl": 1.8, "credibility": 0.9},
                        {"program": "flip_vertical", "mdl": 2.2, "credibility": 0.7},
                        {"program": "mirror_diagonal", "mdl": 2.8, "credibility": 0.4}
                    ]
                },
                {
                    "type": "voi_scoring", 
                    "timestamp": 15,
                    "voi": {
                        "symmetry_analysis": 0.8,
                        "rotation_detection": 0.6,
                        "edge_patterns": 0.4,
                        "color_distribution": 0.2
                    }
                },
                {
                    "type": "crm_operation",
                    "timestamp": 25,
                    "crm_event": "expand",
                    "reference": "hypothesis_set_1",
                    "reason": "low_confidence_threshold"
                },
                {
                    "type": "memory_operation",
                    "timestamp": 30,
                    "memory_pressure": 0.65,
                    "forced_expand_rate": 0.25
                },
                {
                    "type": "grid_edit",
                    "timestamp": 40,
                    "grid_patch": [
                        [0, 0, 3], [5, 5, 3], [2, 3, 0], [3, 2, 0]
                    ]
                },
                {
                    "type": "decision",
                    "timestamp": 50,
                    "dominance_margin": 0.22,
                    "ece_bin": [0.08, 25]
                },
                {
                    "type": "crm_operation",
                    "timestamp": 55,
                    "operation": "collapse", 
                    "ref": "memory_context_2",
                    "reason": "resource_optimization"
                },
                {
                    "type": "finalize",
                    "timestamp": 60,
                    "final_grid": [
                        [3, 3, 1, 1, 3, 3],
                        [3, 1, 2, 2, 1, 3],
                        [1, 2, 0, 0, 2, 1], 
                        [1, 2, 0, 0, 2, 1],
                        [3, 1, 2, 2, 1, 3],
                        [3, 3, 1, 1, 3, 3]
                    ],
                    "result": "correct"
                }
            ],
            "gc_threshold": 1000
        }
    
    def _count_jsonl_lines(self, jsonl_file: Path) -> int:
        """Count lines in JSONL file."""
        with open(jsonl_file, 'r') as f:
            return sum(1 for _ in f)
    
    def _run_trace_export(self, episodes_file: Path, traces_dir: Path) -> bool:
        """Run arc_trace_export.py on the sample episodes."""
        export_script = project_root / "scripts" / "arc_trace_export.py"
        
        cmd = [
            sys.executable, str(export_script),
            "--episodes", str(episodes_file),
            "--out", str(traces_dir),
            "--verbose"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                logger.info("✅ Trace export completed successfully")
                if result.stdout:
                    logger.debug(f"Export output:\n{result.stdout}")
                return True
            else:
                logger.error(f"❌ Trace export failed with return code {result.returncode}")
                if result.stderr:
                    logger.error(f"Export stderr:\n{result.stderr}")
                if result.stdout:
                    logger.error(f"Export stdout:\n{result.stdout}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("❌ Trace export timed out after 60 seconds")
            return False
        except Exception as e:
            logger.error(f"❌ Error running trace export: {e}")
            return False
    
    def _run_trace_validation(self, trace_files: List[Path]) -> bool:
        """Run validate_trace.py on the generated traces."""
        if not trace_files:
            logger.error("❌ No trace files to validate")
            return False
            
        validation_script = project_root / "scripts" / "validate_trace.py"
        
        cmd = [
            sys.executable, str(validation_script),
            "--verbose"
        ] + [str(f) for f in trace_files]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            
            self.results['traces_validated'] = len(trace_files)
            
            if result.returncode == 0:
                logger.info(f"✅ All {len(trace_files)} traces validated successfully")
                if result.stdout:
                    logger.debug(f"Validation output:\n{result.stdout}")
                return True
            else:
                logger.error(f"❌ Trace validation failed with return code {result.returncode}")
                if result.stderr:
                    logger.error(f"Validation stderr:\n{result.stderr}")
                if result.stdout:
                    self.results['validation_errors'].append(result.stdout)
                    logger.error(f"Validation stdout:\n{result.stdout}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("❌ Trace validation timed out after 120 seconds")
            return False
        except Exception as e:
            logger.error(f"❌ Error running trace validation: {e}")
            return False
    
    def _run_integration_validation(self, trace_files: List[Path]) -> bool:
        """Run additional integration validation checks."""
        success = True
        
        # Collect file size statistics
        for trace_file in trace_files:
            file_size = trace_file.stat().st_size
            self.results['file_sizes'].append(file_size)
            
            # Check 500KB constraint
            if file_size > 500_000:  # 500KB
                logger.warning(f"⚠️  {trace_file.name} ({file_size} bytes) exceeds 500KB limit")
                
        if self.results['file_sizes']:
            self.results['max_file_size'] = max(self.results['file_sizes'])
            avg_size = sum(self.results['file_sizes']) / len(self.results['file_sizes'])
            logger.info(f"📊 File sizes: avg {avg_size:.0f}B, max {self.results['max_file_size']}B")
        
        # Validate trace structure for HTML player compatibility
        for trace_file in trace_files:
            if not self._validate_html_player_compatibility(trace_file):
                logger.error(f"❌ {trace_file.name} not compatible with HTML player")
                success = False
                
        # Count total events across all traces
        total_events = 0
        for trace_file in trace_files:
            try:
                with open(trace_file, 'r') as f:
                    trace_data = json.load(f)
                    timeline = trace_data.get('timeline', [])
                    total_events += len(timeline)
            except Exception as e:
                logger.error(f"❌ Error reading {trace_file.name}: {e}")
                success = False
                
        self.results['total_events'] = total_events
        logger.info(f"📈 Total events across all traces: {total_events}")
        
        return success
    
    def _validate_html_player_compatibility(self, trace_file: Path) -> bool:
        """Validate that trace is compatible with web/arc_replay.html player."""
        try:
            with open(trace_file, 'r') as f:
                trace_data = json.load(f)
            
            # Check required top-level fields
            required_fields = ['version', 'meta', 'timeline']
            for field in required_fields:
                if field not in trace_data:
                    logger.error(f"❌ {trace_file.name} missing required field: {field}")
                    return False
            
            # Check version compatibility
            if trace_data.get('version') != 'arc-replay/1.0':
                logger.error(f"❌ {trace_file.name} has incompatible version: {trace_data.get('version')}")
                return False
            
            # Check meta fields needed by player
            meta = trace_data.get('meta', {})
            required_meta = ['grid_w', 'grid_h', 'palette', 'duration_ticks']
            for field in required_meta:
                if field not in meta:
                    logger.error(f"❌ {trace_file.name} missing required meta field: {field}")
                    return False
            
            # Check timeline has events
            timeline = trace_data.get('timeline', [])
            if not timeline:
                logger.error(f"❌ {trace_file.name} has empty timeline")
                return False
            
            # Check first event is initGrid
            if timeline[0].get('op') != 'initGrid':
                logger.error(f"❌ {trace_file.name} first event is not initGrid")
                return False
                
            # Verify JSON serialization is valid
            json.dumps(trace_data)  # Will raise exception if not serializable
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error validating HTML player compatibility for {trace_file.name}: {e}")
            return False
    
    def _create_demo_showcase(self, trace_files: List[Path]):
        """Create demonstration showcase of generated traces."""
        if not trace_files:
            logger.warning("⚠️  No traces available for demo showcase")
            return
            
        logger.info("🎨 Creating demo showcase...")
        
        # Create showcase directory
        showcase_dir = self.temp_dir / "showcase"
        showcase_dir.mkdir(exist_ok=True)
        
        # Copy traces to showcase directory
        for trace_file in trace_files:
            showcase_path = showcase_dir / trace_file.name
            shutil.copy2(trace_file, showcase_path)
            
            # Load and analyze trace
            with open(trace_file, 'r') as f:
                trace_data = json.load(f)
                
            meta = trace_data.get('meta', {})
            timeline = trace_data.get('timeline', [])
            
            logger.info(f"📱 {trace_file.name}:")
            logger.info(f"   Task: {meta.get('task_id', 'unknown')}")
            logger.info(f"   Grid: {meta.get('grid_w', 0)}x{meta.get('grid_h', 0)}")
            logger.info(f"   Events: {len(timeline)}")
            logger.info(f"   Duration: {meta.get('duration_ticks', 0)} ticks")
            logger.info(f"   Size: {trace_file.stat().st_size} bytes")
        
        # Create simple HTML index
        self._create_showcase_index(showcase_dir, trace_files)
        
        logger.info(f"✨ Demo showcase created at: {showcase_dir}")
        logger.info(f"   HTML player ready traces: {len(trace_files)}")
    
    def _create_showcase_index(self, showcase_dir: Path, trace_files: List[Path]):
        """Create simple HTML index for the showcase."""
        html_content = """<!DOCTYPE html>
<html>
<head>
    <title>ARC Trace System Demo</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .trace { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
        .stats { color: #666; font-size: 0.9em; }
    </style>
</head>
<body>
    <h1>🎯 ARC Trace System Integration Test - Demo Showcase</h1>
    <p>Generated traces compatible with <code>web/arc_replay.html</code> player.</p>
    
"""
        
        for trace_file in trace_files:
            try:
                with open(trace_file, 'r') as f:
                    trace_data = json.load(f)
                    
                meta = trace_data.get('meta', {})
                timeline = trace_data.get('timeline', [])
                file_size = trace_file.stat().st_size
                
                html_content += f"""
    <div class="trace">
        <h3>📄 {trace_file.name}</h3>
        <div class="stats">
            <strong>Task:</strong> {meta.get('task_id', 'unknown')}<br>
            <strong>Grid:</strong> {meta.get('grid_w', 0)}×{meta.get('grid_h', 0)}<br>
            <strong>Events:</strong> {len(timeline)}<br>
            <strong>Duration:</strong> {meta.get('duration_ticks', 0)} ticks<br>
            <strong>Size:</strong> {file_size:,} bytes<br>
            <strong>Hash:</strong> <code>{meta.get('sha256', 'unknown')[:16]}...</code>
        </div>
    </div>
"""
            except Exception as e:
                html_content += f"""
    <div class="trace">
        <h3>❌ {trace_file.name}</h3>
        <div class="stats">Error loading trace: {e}</div>
    </div>
"""
        
        html_content += """
    <hr>
    <p><em>To view these traces, copy them to your web server and load with <code>web/arc_replay.html</code></em></p>
</body>
</html>
"""
        
        index_path = showcase_dir / "index.html"
        with open(index_path, 'w') as f:
            f.write(html_content)
    
    def print_final_report(self):
        """Print comprehensive test results report."""
        print("\n" + "="*60)
        print("🎯 ARC TRACE SYSTEM INTEGRATION TEST REPORT")
        print("="*60)
        
        print(f"📊 PIPELINE RESULTS:")
        print(f"   Episodes generated: {self.results['episodes_generated']}")
        print(f"   Traces exported: {self.results['traces_exported']}")
        print(f"   Traces validated: {self.results['traces_validated']}")
        print(f"   Total events: {self.results['total_events']}")
        
        if self.results['file_sizes']:
            avg_size = sum(self.results['file_sizes']) / len(self.results['file_sizes'])
            print(f"   Average file size: {avg_size:.0f} bytes")
            print(f"   Max file size: {self.results['max_file_size']} bytes")
            
            # Check 500KB constraint
            oversized = [s for s in self.results['file_sizes'] if s > 500_000]
            if oversized:
                print(f"   ⚠️  Files over 500KB limit: {len(oversized)}")
            else:
                print(f"   ✅ All files under 500KB limit")
        
        print(f"\n🔧 VALIDATION RESULTS:")
        if self.results['validation_errors']:
            print(f"   ❌ Validation errors found: {len(self.results['validation_errors'])}")
            for error in self.results['validation_errors'][:3]:  # Show first 3
                print(f"      {error}")
        else:
            print(f"   ✅ No validation errors")
        
        print(f"\n🎯 OVERALL RESULT:")
        if self.results['pipeline_success']:
            print("   🎉 INTEGRATION TEST PASSED")
            print("   📱 Traces ready for web/arc_replay.html")
            print("   ✅ Complete pipeline validated")
        else:
            print("   ❌ INTEGRATION TEST FAILED")
            print("   🔧 Check logs above for specific issues")
        
        if self.keep_temp and self.temp_dir:
            print(f"\n📁 TEST FILES PRESERVED AT:")
            print(f"   {self.temp_dir}")
            print(f"   - sample_episodes.jsonl (input data)")
            print(f"   - traces/ (exported traces)")
            print(f"   - showcase/ (demo with HTML index)")


def main():
    """Main entry point for trace system integration test."""
    parser = argparse.ArgumentParser(
        description="Integration test for complete ARC trace replay system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This test validates the complete pipeline:
  1. Generate sample JSONL episodes with all event types
  2. Export traces using arc_trace_export.py  
  3. Validate traces using validate_trace.py
  4. Verify HTML player compatibility and constraints
  5. Create demonstration showcase

Exit codes:
  0: All tests passed
  1: Integration test failed
  2: System error
        """
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging output"
    )
    
    parser.add_argument(
        "--keep-temp", "-k",
        action="store_true",
        help="Keep temporary test files for inspection"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run integration test
    tester = TraceSystemTester(keep_temp=args.keep_temp)
    success = tester.run_complete_test()
    
    # Print final report
    tester.print_final_report()
    
    # Exit with appropriate code
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())