#!/usr/bin/env python3
"""
Production Runtime Witness Integration

Production-ready integration of runtime witness capture with existing experiment systems.
Designed to integrate seamlessly with the existing Logos experiment infrastructure.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
from contextlib import contextmanager

# Import witness components
try:
    # Try relative imports first (when used as module)
    from .witness_runtime import RuntimeWitness
    from .witness_merger import WitnessMerger
    from .witness_validator import WitnessValidator
    from .witness_baseline import BaselineManager
except ImportError:
    # Fall back to direct imports (when used as script)
    from witness_runtime import RuntimeWitness
    from witness_merger import WitnessMerger
    from witness_validator import WitnessValidator
    from witness_baseline import BaselineManager


class LogosWitnessCapture:
    """
    Production witness capture for Logos experiments.
    
    Integrates with existing experiment infrastructure to provide:
    - Automatic runtime witness capture
    - XBOM integration with static analysis
    - Contamination detection and validation
    - Baseline drift detection
    """
    
    def __init__(self, 
                 experiment_name: str,
                 artifact_dir: str = "artifacts",
                 provenance_dir: str = "provenance"):
        
        self.experiment_name = experiment_name
        self.artifact_dir = Path(artifact_dir)
        self.provenance_dir = Path(provenance_dir)
        
        # Ensure directories exist
        self.witness_dir = self.artifact_dir / "witnesses"
        self.witness_dir.mkdir(parents=True, exist_ok=True)
        
        self.xrun_dir = self.provenance_dir / "xrun"
        self.xrun_dir.mkdir(parents=True, exist_ok=True)
        
        self.baseline_dir = self.provenance_dir / "baselines"
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.witness_capture = RuntimeWitness(str(self.witness_dir))
        self.merger = WitnessMerger(str(self.xrun_dir))
        self.validator = WitnessValidator()
        self.baseline_manager = BaselineManager(str(self.baseline_dir))
        
        # State
        self.current_run_id = None
        self.validation_results = {}
        
    @contextmanager
    def capture_execution(self, 
                         run_id: Optional[str] = None,
                         validate_against_baseline: Optional[str] = None,
                         create_xbom: bool = True):
        """
        Context manager for capturing runtime witnesses during execution.
        
        Args:
            run_id: Unique identifier for this run
            validate_against_baseline: Name of baseline to validate against
            create_xbom: Whether to create/merge with XBOM data
        """
        
        if run_id is None:
            run_id = f"{self.experiment_name}_{int(time.time())}"
        
        self.current_run_id = run_id
        
        print(f"🔍 Starting witness capture for: {run_id}")
        
        # Start witness capture
        self.witness_capture.start_capture(run_id)
        
        try:
            # Provide run context to the experiment
            yield {
                'run_id': run_id,
                'witness_dir': str(self.witness_dir),
                'experiment_name': self.experiment_name
            }
            
        except Exception as e:
            print(f"❌ Experiment failed: {e}")
            # Stop capture even on failure
            try:
                self.witness_capture.stop_capture()
            except:
                pass
            raise
            
        finally:
            # Always complete witness processing
            try:
                self._complete_witness_processing(
                    run_id, validate_against_baseline, create_xbom
                )
            except Exception as e:
                print(f"⚠️  Witness processing error: {e}")
    
    def _complete_witness_processing(self,
                                   run_id: str,
                                   validate_against_baseline: Optional[str],
                                   create_xbom: bool):
        """Complete witness processing pipeline."""
        
        # Stop witness capture
        witness_files = self.witness_capture.stop_capture()
        print(f"📊 Captured {len(witness_files)} witness files")
        
        if not create_xbom:
            # Just store raw witnesses
            self.validation_results[run_id] = {
                'witness_files': witness_files,
                'status': 'witnesses_only'
            }
            return
        
        # Create or find XBOM file
        xbom_path = self._get_or_create_xbom()
        
        # Merge witnesses with XBOM
        xrun_path = self.merger.merge_witnesses(
            xbom_path, witness_files, run_id, self.experiment_name
        )
        print(f"🔗 Merged provenance: {Path(xrun_path).name}")
        
        # Validate witnesses
        validation_result = self.validator.validate_witnesses(xrun_path)
        print(f"✅ Validation: {'PASS' if validation_result.valid else 'FAIL'}")
        print(f"   - Confidence: {validation_result.confidence:.2%}")
        print(f"   - Contamination: {validation_result.contamination_score:.3f}")
        print(f"   - Integrity: {validation_result.integrity_score:.3f}")
        
        # Baseline validation if requested
        baseline_report = None
        if validate_against_baseline:
            try:
                baseline_report = self.baseline_manager.validate_execution(
                    xrun_path, validate_against_baseline
                )
                drift_analysis = baseline_report['drift_analysis']
                print(f"📏 Baseline drift: {drift_analysis['drift_severity']} "
                      f"(score: {drift_analysis['drift_score']:.3f})")
                
                if drift_analysis['action_required'] != 'none':
                    print(f"⚠️  Action required: {drift_analysis['action_required']}")
                    
            except Exception as e:
                print(f"⚠️  Baseline validation failed: {e}")
        
        # Store results
        self.validation_results[run_id] = {
            'witness_files': witness_files,
            'xrun_path': xrun_path,
            'validation_result': validation_result,
            'baseline_report': baseline_report,
            'status': 'complete'
        }
        
        # Handle critical issues
        if not validation_result.valid:
            print(f"❌ CRITICAL: Validation failed for {run_id}")
            print("   Violations:")
            for violation in validation_result.violations[:3]:  # Show top 3
                print(f"   - {violation['type']}: {violation.get('severity', 'unknown')}")
        
        if (baseline_report and 
            baseline_report['drift_analysis']['action_required'] == 'block_execution'):
            print(f"🚫 CRITICAL: Baseline drift requires blocking execution")
    
    def _get_or_create_xbom(self) -> str:
        """Get existing XBOM or create a minimal one for integration."""
        
        # Look for existing XBOM files
        possible_xbom_paths = [
            self.artifact_dir / "static_analysis" / "dependencies.xbom.json",
            self.artifact_dir / "xbom" / f"{self.experiment_name}.xbom.json",
            self.provenance_dir / "xbom" / "static.xbom.json"
        ]
        
        for xbom_path in possible_xbom_paths:
            if xbom_path.exists():
                print(f"📋 Using existing XBOM: {xbom_path}")
                return str(xbom_path)
        
        # Create minimal XBOM for integration
        xbom_path = self.witness_dir / f"{self.current_run_id}.minimal.xbom.json"
        
        minimal_xbom = {
            "schema_version": "1.0",
            "generated_by": "logos_witness_capture",
            "timestamp": time.time(),
            "experiment": self.experiment_name,
            "dependencies": self._detect_runtime_dependencies(),
            "files": {},
            "note": "Minimal XBOM generated for witness integration"
        }
        
        with open(xbom_path, 'w') as f:
            json.dump(minimal_xbom, f, indent=2, default=str)
        
        print(f"📋 Created minimal XBOM: {xbom_path.name}")
        return str(xbom_path)
    
    def _detect_runtime_dependencies(self) -> Dict[str, Any]:
        """Detect basic runtime dependencies for minimal XBOM."""
        
        dependencies = {}
        
        # Check for common ML libraries
        ml_libraries = ['numpy', 'pandas', 'sklearn', 'torch', 'tensorflow']
        
        for lib in ml_libraries:
            try:
                __import__(lib)
                module = __import__(lib)
                version = getattr(module, '__version__', 'unknown')
                dependencies[lib] = {
                    'version': version,
                    'source': 'runtime_detection',
                    'required': True
                }
            except ImportError:
                pass
        
        return dependencies
    
    def create_baseline_from_runs(self, 
                                run_ids: list, 
                                baseline_name: str,
                                description: str = "") -> str:
        """Create baseline from completed runs."""
        
        xrun_paths = []
        for run_id in run_ids:
            if run_id in self.validation_results:
                result = self.validation_results[run_id]
                if 'xrun_path' in result:
                    xrun_paths.append(result['xrun_path'])
        
        if not xrun_paths:
            raise ValueError(f"No valid xrun files found for runs: {run_ids}")
        
        baseline_path = self.baseline_manager.initialize_baseline(
            xrun_paths, baseline_name, description
        )
        
        print(f"📊 Created baseline '{baseline_name}' from {len(xrun_paths)} runs")
        return baseline_path
    
    def get_run_summary(self, run_id: str) -> Dict[str, Any]:
        """Get summary of run validation results."""
        
        if run_id not in self.validation_results:
            return {'error': 'Run not found'}
        
        result = self.validation_results[run_id]
        
        summary = {
            'run_id': run_id,
            'status': result['status'],
            'timestamp': time.time()
        }
        
        if 'validation_result' in result:
            validation = result['validation_result']
            summary['validation'] = {
                'valid': validation.valid,
                'confidence': validation.confidence,
                'contamination_score': validation.contamination_score,
                'integrity_score': validation.integrity_score,
                'violations_count': len(validation.violations),
                'warnings_count': len(validation.warnings)
            }
        
        if result.get('baseline_report'):
            drift_analysis = result['baseline_report']['drift_analysis']
            summary['baseline_drift'] = {
                'drift_detected': drift_analysis['drift_detected'],
                'drift_severity': drift_analysis['drift_severity'],
                'drift_score': drift_analysis['drift_score'],
                'action_required': drift_analysis['action_required']
            }
        
        return summary
    
    def list_available_baselines(self) -> list:
        """List available baselines for validation."""
        return self.baseline_manager.list_baselines()


# Convenience function for simple integration
@contextmanager
def logos_witness_capture(experiment_name: str, 
                         run_id: Optional[str] = None,
                         baseline: Optional[str] = None):
    """
    Simple context manager for Logos experiment witness capture.
    
    Usage:
        with logos_witness_capture("my_experiment") as ctx:
            # Your experiment code here
            run_experiment()
    """
    
    witness_system = LogosWitnessCapture(experiment_name)
    
    with witness_system.capture_execution(run_id, baseline) as ctx:
        yield ctx


# Integration with existing experiment runners
def integrate_with_variant_runner(variant_name: str, 
                                episode_count: int,
                                baseline_name: Optional[str] = None):
    """
    Example integration with existing variant runner.
    Shows how to add witness capture to existing experiment infrastructure.
    """
    
    witness_system = LogosWitnessCapture(f"variant_{variant_name}")
    
    run_id = f"{variant_name}_e{episode_count}_{int(time.time())}"
    
    with witness_system.capture_execution(run_id, baseline_name) as ctx:
        print(f"🎯 Running {variant_name} with {episode_count} episodes")
        print(f"   Run ID: {ctx['run_id']}")
        
        # This is where the actual variant runner would be called
        # For demonstration, we'll simulate it
        
        # Simulate loading configuration
        config_path = Path("configs") / f"{variant_name}_config.yaml"
        if config_path.exists():
            print(f"📋 Loaded config: {config_path}")
        
        # Simulate some data processing (would be tracked)
        import json
        import tempfile
        
        # Create temporary data file (will be tracked)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_data = {"episodes": episode_count, "variant": variant_name}
            json.dump(temp_data, f)
            temp_path = f.name
        
        # Load the data (access will be tracked)
        with open(temp_path, 'r') as f:
            loaded_data = json.load(f)
        
        # Clean up
        os.unlink(temp_path)
        
        # Return results
        return {
            'variant': variant_name,
            'episodes': episode_count,
            'run_id': ctx['run_id'],
            'success': True
        }


if __name__ == "__main__":
    # Demonstration of production integration
    print("🚀 Logos Production Witness Capture Demo")
    print("=" * 50)
    
    # Test basic integration
    result = integrate_with_variant_runner("V1", 100, None)
    print(f"✅ Integration test result: {result}")
    
    print("\n🎉 Production integration ready!")
    print("Integration patterns available:")
    print("  - logos_witness_capture() context manager")  
    print("  - LogosWitnessCapture class for advanced usage")
    print("  - integrate_with_variant_runner() for existing systems")