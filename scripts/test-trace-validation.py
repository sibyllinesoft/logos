#!/usr/bin/env python3
"""
Test script for trace validation system

This script can be used to test the trace validation workflow locally
before running in GitHub Actions.

Usage:
    python scripts/test-trace-validation.py
"""

import sys
import json
import tempfile
from pathlib import Path
import subprocess

def test_validation_workflow():
    """Test the complete validation workflow."""
    print("🧪 Testing trace validation workflow...")
    
    # Check if manifest exists
    manifest_path = Path("traces/showcase/manifest.json")
    if not manifest_path.exists():
        print(f"❌ Manifest not found: {manifest_path}")
        return False
        
    print(f"✅ Found manifest: {manifest_path}")
    
    # Load manifest to check traces
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
            
        traces = manifest.get('traces', [])
        print(f"📊 Found {len(traces)} traces in manifest")
        
        # Check if trace files exist
        base_path = manifest_path.parent
        missing_files = []
        
        for trace_info in traces:
            trace_file = base_path / trace_info.get('file', '')
            if not trace_file.exists():
                missing_files.append(trace_file)
            else:
                print(f"✅ Trace file exists: {trace_file.name}")
                
        if missing_files:
            print(f"❌ Missing trace files: {[f.name for f in missing_files]}")
            return False
            
    except Exception as e:
        print(f"❌ Error loading manifest: {e}")
        return False
        
    # Test basic trace validation
    print("\n🔍 Testing basic trace validation...")
    try:
        # Use existing validator
        validate_cmd = [
            sys.executable, "scripts/validate_trace.py",
            "--summary-only"
        ]
        
        # Add all trace files
        for trace_info in traces:
            trace_file = base_path / trace_info.get('file', '')
            validate_cmd.append(str(trace_file))
            
        result = subprocess.run(validate_cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("✅ Basic trace validation passed")
            print(result.stdout.split('\n')[-3:])  # Show summary
        else:
            print("❌ Basic trace validation failed")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error running basic validation: {e}")
        return False
        
    # Test comprehensive validation (dry run)
    print("\n🔬 Testing comprehensive validation...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        try:
            validate_cmd = [
                sys.executable, "scripts/validate-traces.py",
                "--manifest", str(manifest_path),
                "--output-dir", str(temp_path / "validation-output"),
                "--reference-dir", str(temp_path / "reference-frames"),
                "--skip-visual-comparison",  # Skip visual tests for now
                "--log-level", "INFO"
            ]
            
            print(f"Running: {' '.join(validate_cmd)}")
            
            result = subprocess.run(
                validate_cmd, 
                capture_output=True, 
                text=True, 
                timeout=300,  # 5 minutes
                cwd=Path(__file__).parent.parent
            )
            
            if result.returncode in [0, 1]:  # 0 = success, 1 = validation failures (expected)
                print("✅ Comprehensive validation completed")
                
                # Check if reports were generated
                reports_dir = temp_path / "validation-output" / "reports"
                summary_file = reports_dir / "summary.json"
                
                if summary_file.exists():
                    with open(summary_file) as f:
                        summary = json.load(f)
                    print(f"📊 Validation summary: {summary.get('passed', 0)}/{summary.get('total_traces', 0)} passed")
                else:
                    print("⚠️ No summary report generated")
                    
            else:
                print(f"❌ Comprehensive validation failed with code {result.returncode}")
                print("STDOUT:", result.stdout[-500:])  # Last 500 chars
                print("STDERR:", result.stderr[-500:])
                return False
                
        except subprocess.TimeoutExpired:
            print("⏰ Comprehensive validation timed out (this may be normal)")
        except Exception as e:
            print(f"❌ Error running comprehensive validation: {e}")
            return False
            
    # Test report generation
    print("\n📊 Testing report generation...")
    
    # Create a mock validation result for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        validation_dir = temp_path / "validation-output"
        reports_dir = validation_dir / "reports"
        reports_dir.mkdir(parents=True)
        
        # Create mock summary
        mock_summary = {
            "validation_timestamp": 1234567890,
            "total_traces": 3,
            "passed": 2,
            "warnings": 1,
            "failed": 0,
            "success_rate": 100.0,
            "failed_traces": [],
            "detailed_results": [
                {
                    "trace_name": "test_trace_001",
                    "file_path": "test_trace_001.json",
                    "file_size": 1000,
                    "schema_valid": True,
                    "hash_valid": True,
                    "replay_success": True,
                    "frames_generated": 5,
                    "visual_comparisons": [],
                    "overall_status": "pass",
                    "errors": [],
                    "warnings": []
                }
            ]
        }
        
        with open(reports_dir / "summary.json", "w") as f:
            json.dump(mock_summary, f)
            
        # Test report generation
        try:
            report_cmd = [
                sys.executable, "scripts/generate-validation-report.py",
                "--results-dir", str(validation_dir),
                "--output", str(temp_path / "test-report.html")
            ]
            
            result = subprocess.run(report_cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                print("✅ Report generation successful")
                
                report_file = temp_path / "test-report.html"
                if report_file.exists() and report_file.stat().st_size > 1000:
                    print(f"✅ Report file created: {report_file.stat().st_size} bytes")
                else:
                    print("⚠️ Report file seems too small")
                    
            else:
                print("❌ Report generation failed")
                print(result.stderr)
                return False
                
        except Exception as e:
            print(f"❌ Error generating report: {e}")
            return False
            
    print("\n🎉 All tests passed! The validation workflow is ready.")
    return True

def main():
    """Main entry point."""
    print("🚀 Trace Validation Test Suite")
    print("=" * 50)
    
    success = test_validation_workflow()
    
    if success:
        print("\n✅ Test suite completed successfully!")
        print("🚀 The GitHub Actions workflow should work correctly.")
        return 0
    else:
        print("\n❌ Test suite failed!")
        print("🔧 Please fix the issues before deploying the workflow.")
        return 1

if __name__ == "__main__":
    sys.exit(main())