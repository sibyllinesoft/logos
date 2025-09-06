#!/usr/bin/env python3
"""
Witness Merger System

Combines static XBOM data with runtime witnesses to create canonical provenance records.
Produces unified xrun files that capture complete execution context.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set
import hashlib
import difflib
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class ProvenanceRecord:
    """Complete provenance record combining static and dynamic data."""
    
    # Metadata
    run_id: str
    timestamp: float
    experiment_name: Optional[str] = None
    
    # Static analysis (XBOM)
    static_dependencies: Dict[str, Any] = None
    static_files: Dict[str, Any] = None
    
    # Runtime witnesses
    runtime_imports: Dict[str, Any] = None
    runtime_datasets: Dict[str, Any] = None
    runtime_env: Dict[str, Any] = None
    runtime_execution: Dict[str, Any] = None
    
    # Merged analysis
    discrepancies: List[Dict[str, Any]] = None
    completeness_score: float = 0.0
    contamination_risk: str = "unknown"
    
    def __post_init__(self):
        if self.static_dependencies is None:
            self.static_dependencies = {}
        if self.static_files is None:
            self.static_files = {}
        if self.runtime_imports is None:
            self.runtime_imports = {}
        if self.runtime_datasets is None:
            self.runtime_datasets = {}
        if self.runtime_env is None:
            self.runtime_env = {}
        if self.runtime_execution is None:
            self.runtime_execution = {}
        if self.discrepancies is None:
            self.discrepancies = []


class WitnessMerger:
    """Merges static XBOM with runtime witnesses."""
    
    def __init__(self, output_dir: str = "provenance/xrun"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def merge_witnesses(self, 
                       static_xbom_path: str,
                       witness_files: Dict[str, str],
                       run_id: str,
                       experiment_name: Optional[str] = None) -> str:
        """
        Merge static XBOM with runtime witnesses into canonical xrun file.
        
        Args:
            static_xbom_path: Path to static XBOM file
            witness_files: Dict mapping witness types to file paths
            run_id: Unique run identifier
            experiment_name: Optional experiment name
            
        Returns:
            Path to generated xrun file
        """
        
        # Load static XBOM
        static_data = self._load_static_xbom(static_xbom_path)
        
        # Load runtime witnesses  
        witnesses = self._load_runtime_witnesses(witness_files)
        
        # Create provenance record
        record = ProvenanceRecord(
            run_id=run_id,
            timestamp=time.time(),
            experiment_name=experiment_name,
            static_dependencies=static_data.get('dependencies', {}),
            static_files=static_data.get('files', {}),
            runtime_imports=witnesses.get('imports', {}),
            runtime_datasets=witnesses.get('datasets', {}),
            runtime_env=witnesses.get('env', {}),
            runtime_execution=witnesses.get('run', {})
        )
        
        # Perform analysis
        record.discrepancies = self._analyze_discrepancies(record)
        record.completeness_score = self._calculate_completeness(record)
        record.contamination_risk = self._assess_contamination_risk(record)
        
        # Write canonical xrun file
        xrun_path = self._write_xrun_file(record)
        
        return str(xrun_path)
    
    def _load_static_xbom(self, xbom_path: str) -> Dict[str, Any]:
        """Load static XBOM data."""
        try:
            with open(xbom_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {"dependencies": {}, "files": {}, "error": "xbom_not_found"}
        except json.JSONDecodeError as e:
            return {"dependencies": {}, "files": {}, "error": f"xbom_parse_error: {e}"}
    
    def _load_runtime_witnesses(self, witness_files: Dict[str, str]) -> Dict[str, Any]:
        """Load all runtime witness files."""
        witnesses = {}
        
        file_mapping = {
            'imports': 'imports_loaded',
            'datasets': 'datasets_loaded',
            'env': 'env',
            'run': 'run'
        }
        
        for witness_type, file_key in file_mapping.items():
            if file_key in witness_files:
                try:
                    with open(witness_files[file_key], 'r') as f:
                        witnesses[witness_type] = json.load(f)
                except Exception as e:
                    witnesses[witness_type] = {"error": f"load_error: {e}"}
            else:
                witnesses[witness_type] = {"error": "file_not_found"}
        
        return witnesses
    
    def _analyze_discrepancies(self, record: ProvenanceRecord) -> List[Dict[str, Any]]:
        """Analyze discrepancies between static and runtime data."""
        discrepancies = []
        
        # Compare dependencies/imports
        static_deps = set(record.static_dependencies.keys())
        runtime_imports = set(record.runtime_imports.keys())
        
        # Missing imports (in static but not runtime)
        missing_imports = static_deps - runtime_imports
        for missing in missing_imports:
            discrepancies.append({
                'type': 'missing_runtime_import',
                'module': missing,
                'severity': 'medium',
                'description': f'Module {missing} found in static analysis but not loaded at runtime'
            })
        
        # Extra imports (in runtime but not static)
        extra_imports = runtime_imports - static_deps
        for extra in extra_imports:
            # Skip common dynamic imports
            if not self._is_dynamic_import(extra):
                discrepancies.append({
                    'type': 'unexpected_runtime_import',
                    'module': extra,
                    'severity': 'high',
                    'description': f'Module {extra} loaded at runtime but not found in static analysis'
                })
        
        # Hash mismatches for common files
        for module in static_deps & runtime_imports:
            static_info = record.static_dependencies.get(module, {})
            runtime_info = record.runtime_imports.get(module, {})
            
            if ('file_hash' in static_info and 'file_hash' in runtime_info and 
                static_info['file_hash'] != runtime_info['file_hash']):
                discrepancies.append({
                    'type': 'hash_mismatch',
                    'module': module,
                    'severity': 'critical',
                    'description': f'File hash mismatch for {module}',
                    'static_hash': static_info['file_hash'],
                    'runtime_hash': runtime_info['file_hash']
                })
        
        # Check for unexpected dataset access
        runtime_datasets = record.runtime_datasets
        if runtime_datasets and 'error' not in runtime_datasets:
            for dataset_path in runtime_datasets:
                if not self._is_expected_dataset(dataset_path, record):
                    discrepancies.append({
                        'type': 'unexpected_dataset_access',
                        'path': dataset_path,
                        'severity': 'high', 
                        'description': f'Unexpected dataset access: {dataset_path}'
                    })
        
        return discrepancies
    
    def _is_dynamic_import(self, module_name: str) -> bool:
        """Check if module is commonly dynamically imported."""
        dynamic_patterns = [
            '_frozen_importlib', 'importlib', 'pkgutil', 'inspect',
            'typing_extensions', 'six', 'pkg_resources',
            '__main__', '_thread', '_weakref'
        ]
        
        return any(pattern in module_name for pattern in dynamic_patterns)
    
    def _is_expected_dataset(self, dataset_path: str, record: ProvenanceRecord) -> bool:
        """Check if dataset access is expected based on static analysis."""
        # For now, assume any dataset access in specific directories is expected
        expected_dirs = [
            'data/', 'datasets/', 'artifacts/', '/tmp/',
            'test_data/', 'examples/', 'cache/'
        ]
        
        return any(expected_dir in dataset_path for expected_dir in expected_dirs)
    
    def _calculate_completeness(self, record: ProvenanceRecord) -> float:
        """Calculate completeness score of the provenance record."""
        score = 0.0
        max_score = 5.0
        
        # Static XBOM present
        if record.static_dependencies:
            score += 1.0
        
        # Runtime imports captured
        if record.runtime_imports and 'error' not in record.runtime_imports:
            score += 1.0
        
        # Runtime datasets captured
        if record.runtime_datasets and 'error' not in record.runtime_datasets:
            score += 1.0
        
        # Environment captured
        if record.runtime_env and 'error' not in record.runtime_env:
            score += 1.0
        
        # Execution metadata captured
        if record.runtime_execution and 'error' not in record.runtime_execution:
            score += 1.0
        
        return score / max_score
    
    def _assess_contamination_risk(self, record: ProvenanceRecord) -> str:
        """Assess contamination risk based on discrepancies."""
        high_severity_count = sum(1 for d in record.discrepancies if d.get('severity') == 'critical')
        medium_severity_count = sum(1 for d in record.discrepancies if d.get('severity') == 'high')
        
        if high_severity_count > 0:
            return "high"
        elif medium_severity_count > 2:
            return "medium"
        elif len(record.discrepancies) > 5:
            return "low"
        else:
            return "minimal"
    
    def _write_xrun_file(self, record: ProvenanceRecord) -> Path:
        """Write canonical xrun file."""
        timestamp = int(record.timestamp)
        filename = f"{record.run_id}.{timestamp}.xrun.json"
        xrun_path = self.output_dir / filename
        
        # Convert to dict and add metadata
        xrun_data = asdict(record)
        xrun_data['schema_version'] = "1.0"
        xrun_data['generated_by'] = "witness_merger"
        xrun_data['file_format'] = "xrun"
        
        # Add summary statistics
        xrun_data['summary'] = {
            'total_discrepancies': len(record.discrepancies),
            'discrepancy_breakdown': self._summarize_discrepancies(record.discrepancies),
            'completeness_score': record.completeness_score,
            'contamination_risk': record.contamination_risk,
            'static_modules_count': len(record.static_dependencies),
            'runtime_modules_count': len(record.runtime_imports) if 'error' not in record.runtime_imports else 0,
            'dataset_files_accessed': len(record.runtime_datasets) if 'error' not in record.runtime_datasets else 0
        }
        
        with open(xrun_path, 'w') as f:
            json.dump(xrun_data, f, indent=2, default=str)
        
        return xrun_path
    
    def _summarize_discrepancies(self, discrepancies: List[Dict[str, Any]]) -> Dict[str, int]:
        """Summarize discrepancies by type and severity."""
        summary = defaultdict(int)
        
        for disc in discrepancies:
            disc_type = disc.get('type', 'unknown')
            severity = disc.get('severity', 'unknown')
            summary[f"{disc_type}"] += 1
            summary[f"severity_{severity}"] += 1
        
        return dict(summary)
    
    def load_xrun_record(self, xrun_path: str) -> ProvenanceRecord:
        """Load a provenance record from xrun file."""
        with open(xrun_path, 'r') as f:
            data = json.load(f)
        
        # Remove metadata fields that aren't part of ProvenanceRecord
        record_data = {k: v for k, v in data.items() 
                      if k not in ['schema_version', 'generated_by', 'file_format', 'summary']}
        
        return ProvenanceRecord(**record_data)


class BaselineManager:
    """Manages baseline xrun files for contamination detection."""
    
    def __init__(self, baseline_dir: str = "provenance/baselines"):
        self.baseline_dir = Path(baseline_dir)
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
    
    def create_baseline(self, xrun_path: str, baseline_name: str) -> str:
        """Create a baseline from an xrun file."""
        merger = WitnessMerger()
        record = merger.load_xrun_record(xrun_path)
        
        # Create baseline record (sanitized)
        baseline_record = self._sanitize_for_baseline(record)
        
        baseline_path = self.baseline_dir / f"{baseline_name}.baseline.json"
        with open(baseline_path, 'w') as f:
            json.dump(asdict(baseline_record), f, indent=2, default=str)
        
        return str(baseline_path)
    
    def compare_to_baseline(self, xrun_path: str, baseline_name: str) -> Dict[str, Any]:
        """Compare xrun to baseline and detect drift."""
        baseline_path = self.baseline_dir / f"{baseline_name}.baseline.json"
        
        if not baseline_path.exists():
            return {"error": f"Baseline {baseline_name} not found"}
        
        # Load both records
        merger = WitnessMerger()
        current_record = merger.load_xrun_record(xrun_path)
        
        with open(baseline_path, 'r') as f:
            baseline_data = json.load(f)
        baseline_record = ProvenanceRecord(**baseline_data)
        
        # Perform comparison
        drift_analysis = self._analyze_drift(current_record, baseline_record)
        
        return drift_analysis
    
    def _sanitize_for_baseline(self, record: ProvenanceRecord) -> ProvenanceRecord:
        """Remove time-sensitive data for baseline creation."""
        sanitized = ProvenanceRecord(
            run_id="baseline",
            timestamp=0.0,
            experiment_name=record.experiment_name,
            static_dependencies=record.static_dependencies,
            static_files=record.static_files,
            # Only keep structure of runtime data, not specific values
            runtime_imports={k: {"structure": "present"} for k in record.runtime_imports.keys()},
            runtime_datasets={k: {"structure": "present"} for k in record.runtime_datasets.keys()},
            runtime_env=self._sanitize_env(record.runtime_env),
            runtime_execution={"structure": "present"}
        )
        
        return sanitized
    
    def _sanitize_env(self, env_data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize environment data for baseline."""
        if 'error' in env_data:
            return env_data
            
        sanitized = {
            'platform': env_data.get('platform', {}),
            'environment_variables': {
                k: "baseline_value" for k in env_data.get('environment_variables', {}).keys()
            },
            'structure': "present"
        }
        
        return sanitized
    
    def _analyze_drift(self, current: ProvenanceRecord, baseline: ProvenanceRecord) -> Dict[str, Any]:
        """Analyze drift between current and baseline records."""
        drift = {
            'timestamp': time.time(),
            'drift_detected': False,
            'drift_summary': {},
            'differences': []
        }
        
        # Check module differences
        current_modules = set(current.runtime_imports.keys())
        baseline_modules = set(baseline.runtime_imports.keys())
        
        added_modules = current_modules - baseline_modules
        removed_modules = baseline_modules - current_modules
        
        if added_modules or removed_modules:
            drift['drift_detected'] = True
            drift['differences'].append({
                'type': 'module_changes',
                'added_modules': list(added_modules),
                'removed_modules': list(removed_modules)
            })
        
        # Check dataset access differences
        current_datasets = set(current.runtime_datasets.keys())
        baseline_datasets = set(baseline.runtime_datasets.keys())
        
        added_datasets = current_datasets - baseline_datasets
        removed_datasets = baseline_datasets - current_datasets
        
        if added_datasets or removed_datasets:
            drift['drift_detected'] = True
            drift['differences'].append({
                'type': 'dataset_changes',
                'added_datasets': list(added_datasets),
                'removed_datasets': list(removed_datasets)
            })
        
        # Summarize drift
        drift['drift_summary'] = {
            'module_drift': len(added_modules) + len(removed_modules),
            'dataset_drift': len(added_datasets) + len(removed_datasets),
            'total_differences': len(drift['differences'])
        }
        
        return drift


if __name__ == "__main__":
    # Demo usage
    print("Witness Merger Demo")
    
    merger = WitnessMerger()
    
    # Mock witness files for demo
    witness_files = {
        'imports_loaded': 'artifacts/witnesses/demo.imports_loaded.json',
        'datasets_loaded': 'artifacts/witnesses/demo.datasets_loaded.json',
        'env': 'artifacts/witnesses/demo.env.json',
        'run': 'artifacts/witnesses/demo.run.json'
    }
    
    print("Witness merger ready for integration.")
    print(f"Output directory: {merger.output_dir}")