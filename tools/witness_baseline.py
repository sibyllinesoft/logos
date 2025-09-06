#!/usr/bin/env python3
"""
Witness Baseline System

Manages baseline provenance patterns for contamination detection:
- Creates and maintains golden baseline xrun files
- Detects drift from established execution patterns
- Provides contamination risk assessment based on deviation
- Manages baseline versioning and evolution tracking
"""

import json
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import statistics
import shutil


@dataclass
class BaselinePattern:
    """Represents a baseline execution pattern."""
    
    name: str
    version: str
    created_timestamp: float
    
    # Core patterns
    expected_modules: Set[str]
    expected_datasets: Set[str]
    expected_env_vars: Set[str]
    
    # Variability tolerances
    module_tolerance: float = 0.05  # 5% module variation allowed
    dataset_tolerance: float = 0.10  # 10% dataset variation allowed
    
    # Quality thresholds
    min_completeness_score: float = 0.8
    max_contamination_score: float = 0.1
    min_integrity_score: float = 0.9
    
    # Historical data
    creation_runs: List[str] = None
    validation_count: int = 0
    drift_detected_count: int = 0
    
    def __post_init__(self):
        if self.creation_runs is None:
            self.creation_runs = []


@dataclass
class DriftAnalysis:
    """Results of drift analysis against baseline."""
    
    timestamp: float
    run_id: str
    baseline_name: str
    
    # Drift metrics
    drift_detected: bool
    drift_severity: str  # 'low', 'medium', 'high', 'critical'
    drift_score: float  # 0.0-1.0, higher = more drift
    
    # Specific changes
    added_modules: List[str]
    removed_modules: List[str]
    added_datasets: List[str]
    removed_datasets: List[str]
    env_changes: Dict[str, Any]
    
    # Quality comparison
    completeness_delta: float
    contamination_delta: float
    integrity_delta: float
    
    # Recommendations
    action_required: str  # 'none', 'investigate', 'update_baseline', 'block_execution'
    recommendations: List[str]


class BaselineCreator:
    """Creates baseline patterns from clean execution runs."""
    
    def __init__(self, baseline_dir: str = "provenance/baselines"):
        self.baseline_dir = Path(baseline_dir)
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        
    def create_baseline_from_runs(self, 
                                 xrun_paths: List[str],
                                 baseline_name: str,
                                 version: str = "1.0") -> str:
        """
        Create a baseline pattern from multiple clean runs.
        
        Args:
            xrun_paths: List of paths to clean xrun files
            baseline_name: Name for the baseline
            version: Version identifier
            
        Returns:
            Path to created baseline file
        """
        
        if not xrun_paths:
            raise ValueError("Must provide at least one xrun file")
        
        # Load all xrun data
        all_runs = []
        for xrun_path in xrun_paths:
            try:
                with open(xrun_path, 'r') as f:
                    run_data = json.load(f)
                all_runs.append(run_data)
            except Exception as e:
                print(f"Warning: Could not load {xrun_path}: {e}")
                continue
        
        if not all_runs:
            raise ValueError("Could not load any valid xrun files")
        
        # Extract common patterns
        baseline_pattern = self._extract_common_patterns(all_runs, baseline_name, version)
        
        # Calculate run IDs for reference
        baseline_pattern.creation_runs = [run.get('run_id', 'unknown') for run in all_runs]
        
        # Save baseline
        baseline_path = self._save_baseline(baseline_pattern)
        
        return str(baseline_path)
    
    def _extract_common_patterns(self, 
                                runs: List[Dict[str, Any]], 
                                name: str, 
                                version: str) -> BaselinePattern:
        """Extract common execution patterns from runs."""
        
        # Collect modules from all runs
        all_modules = []
        all_datasets = []
        all_env_vars = []
        
        completeness_scores = []
        contamination_scores = []
        integrity_scores = []
        
        for run in runs:
            # Extract modules
            runtime_imports = run.get('runtime_imports', {})
            if 'error' not in runtime_imports:
                all_modules.append(set(runtime_imports.keys()))
            
            # Extract datasets
            runtime_datasets = run.get('runtime_datasets', {})
            if 'error' not in runtime_datasets:
                all_datasets.append(set(runtime_datasets.keys()))
            
            # Extract environment variables
            runtime_env = run.get('runtime_env', {})
            if 'error' not in runtime_env:
                env_vars = runtime_env.get('environment_variables', {})
                all_env_vars.append(set(env_vars.keys()))
            
            # Extract quality scores
            completeness_scores.append(run.get('completeness_score', 0.0))
            contamination_scores.append(run.get('contamination_risk', 1.0))
            integrity_scores.append(run.get('integrity_score', 0.0))
        
        # Find common modules (present in at least 80% of runs)
        common_modules = self._find_common_elements(all_modules, threshold=0.8)
        common_datasets = self._find_common_elements(all_datasets, threshold=0.6)
        common_env_vars = self._find_common_elements(all_env_vars, threshold=0.9)
        
        # Calculate quality thresholds based on observed data
        min_completeness = min(completeness_scores) if completeness_scores else 0.8
        max_contamination = max([score if isinstance(score, (int, float)) else 0.1 
                               for score in contamination_scores]) if contamination_scores else 0.1
        min_integrity = min(integrity_scores) if integrity_scores else 0.9
        
        return BaselinePattern(
            name=name,
            version=version,
            created_timestamp=time.time(),
            expected_modules=common_modules,
            expected_datasets=common_datasets,
            expected_env_vars=common_env_vars,
            min_completeness_score=max(0.8, min_completeness * 0.9),  # 10% buffer
            max_contamination_score=min(0.3, max_contamination * 1.2),  # 20% buffer
            min_integrity_score=max(0.8, min_integrity * 0.9)  # 10% buffer
        )
    
    def _find_common_elements(self, element_lists: List[Set[str]], threshold: float = 0.8) -> Set[str]:
        """Find elements common to at least threshold fraction of lists."""
        if not element_lists:
            return set()
        
        # Count occurrences
        element_counts = defaultdict(int)
        total_lists = len(element_lists)
        
        for element_set in element_lists:
            for element in element_set:
                element_counts[element] += 1
        
        # Filter by threshold
        min_occurrences = int(total_lists * threshold)
        common_elements = {element for element, count in element_counts.items() 
                          if count >= min_occurrences}
        
        return common_elements
    
    def _save_baseline(self, baseline_pattern: BaselinePattern) -> Path:
        """Save baseline pattern to file."""
        filename = f"{baseline_pattern.name}_v{baseline_pattern.version}.baseline.json"
        baseline_path = self.baseline_dir / filename
        
        # Convert sets to lists for JSON serialization
        baseline_data = asdict(baseline_pattern)
        baseline_data['expected_modules'] = sorted(list(baseline_pattern.expected_modules))
        baseline_data['expected_datasets'] = sorted(list(baseline_pattern.expected_datasets))
        baseline_data['expected_env_vars'] = sorted(list(baseline_pattern.expected_env_vars))
        
        with open(baseline_path, 'w') as f:
            json.dump(baseline_data, f, indent=2, default=str)
        
        return baseline_path


class DriftDetector:
    """Detects drift from baseline execution patterns."""
    
    def __init__(self, baseline_dir: str = "provenance/baselines"):
        self.baseline_dir = Path(baseline_dir)
        
    def detect_drift(self, xrun_path: str, baseline_name: str) -> DriftAnalysis:
        """
        Detect drift from baseline pattern.
        
        Args:
            xrun_path: Path to xrun file to analyze
            baseline_name: Name of baseline to compare against
            
        Returns:
            DriftAnalysis with detailed drift information
        """
        
        # Load baseline
        baseline = self._load_baseline(baseline_name)
        if not baseline:
            return DriftAnalysis(
                timestamp=time.time(),
                run_id="unknown",
                baseline_name=baseline_name,
                drift_detected=True,
                drift_severity="critical",
                drift_score=1.0,
                added_modules=[], removed_modules=[], 
                added_datasets=[], removed_datasets=[],
                env_changes={},
                completeness_delta=0.0, contamination_delta=0.0, integrity_delta=0.0,
                action_required="block_execution",
                recommendations=["Baseline not found - cannot validate execution"]
            )
        
        # Load current run
        try:
            with open(xrun_path, 'r') as f:
                current_run = json.load(f)
        except Exception as e:
            return self._create_error_analysis(baseline_name, f"Cannot load xrun file: {e}")
        
        # Perform drift analysis
        return self._analyze_drift(current_run, baseline)
    
    def _load_baseline(self, baseline_name: str) -> Optional[BaselinePattern]:
        """Load baseline pattern by name (finds latest version)."""
        baseline_files = list(self.baseline_dir.glob(f"{baseline_name}_v*.baseline.json"))
        
        if not baseline_files:
            return None
        
        # Find latest version
        latest_file = max(baseline_files, key=lambda p: p.stat().st_mtime)
        
        try:
            with open(latest_file, 'r') as f:
                baseline_data = json.load(f)
            
            # Convert lists back to sets
            baseline_data['expected_modules'] = set(baseline_data['expected_modules'])
            baseline_data['expected_datasets'] = set(baseline_data['expected_datasets'])
            baseline_data['expected_env_vars'] = set(baseline_data['expected_env_vars'])
            
            return BaselinePattern(**baseline_data)
            
        except Exception as e:
            print(f"Error loading baseline {latest_file}: {e}")
            return None
    
    def _analyze_drift(self, current_run: Dict[str, Any], baseline: BaselinePattern) -> DriftAnalysis:
        """Perform detailed drift analysis."""
        
        # Extract current run data
        current_modules = set()
        current_datasets = set()
        current_env_vars = set()
        
        runtime_imports = current_run.get('runtime_imports', {})
        if 'error' not in runtime_imports:
            current_modules = set(runtime_imports.keys())
        
        runtime_datasets = current_run.get('runtime_datasets', {})
        if 'error' not in runtime_datasets:
            current_datasets = set(runtime_datasets.keys())
        
        runtime_env = current_run.get('runtime_env', {})
        if 'error' not in runtime_env:
            env_vars = runtime_env.get('environment_variables', {})
            current_env_vars = set(env_vars.keys())
        
        # Calculate differences
        added_modules = list(current_modules - baseline.expected_modules)
        removed_modules = list(baseline.expected_modules - current_modules)
        added_datasets = list(current_datasets - baseline.expected_datasets)
        removed_datasets = list(baseline.expected_datasets - current_datasets)
        
        # Calculate drift scores
        module_drift = len(added_modules) + len(removed_modules)
        module_drift_ratio = module_drift / max(1, len(baseline.expected_modules))
        
        dataset_drift = len(added_datasets) + len(removed_datasets)
        dataset_drift_ratio = dataset_drift / max(1, len(baseline.expected_datasets))
        
        # Overall drift score
        drift_score = min(1.0, (module_drift_ratio + dataset_drift_ratio) / 2.0)
        
        # Quality deltas
        current_completeness = current_run.get('completeness_score', 0.0)
        current_contamination = current_run.get('contamination_score', 1.0)
        current_integrity = current_run.get('integrity_score', 0.0)
        
        # Use baseline averages as reference (simplified)
        completeness_delta = current_completeness - baseline.min_completeness_score
        contamination_delta = current_contamination - baseline.max_contamination_score
        integrity_delta = current_integrity - baseline.min_integrity_score
        
        # Determine drift severity
        drift_severity = self._classify_drift_severity(
            module_drift_ratio, dataset_drift_ratio,
            baseline.module_tolerance, baseline.dataset_tolerance
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            drift_severity, added_modules, removed_modules,
            added_datasets, removed_datasets,
            completeness_delta, contamination_delta, integrity_delta
        )
        
        # Determine action required
        action_required = self._determine_action(drift_severity, contamination_delta, integrity_delta)
        
        return DriftAnalysis(
            timestamp=time.time(),
            run_id=current_run.get('run_id', 'unknown'),
            baseline_name=baseline.name,
            drift_detected=drift_score > 0.05,  # 5% threshold
            drift_severity=drift_severity,
            drift_score=drift_score,
            added_modules=added_modules,
            removed_modules=removed_modules,
            added_datasets=added_datasets,
            removed_datasets=removed_datasets,
            env_changes={},  # TODO: Implement env var change detection
            completeness_delta=completeness_delta,
            contamination_delta=contamination_delta,
            integrity_delta=integrity_delta,
            action_required=action_required,
            recommendations=recommendations
        )
    
    def _classify_drift_severity(self, 
                               module_drift_ratio: float,
                               dataset_drift_ratio: float,
                               module_tolerance: float,
                               dataset_tolerance: float) -> str:
        """Classify drift severity based on ratios and tolerances."""
        
        if (module_drift_ratio > module_tolerance * 3 or 
            dataset_drift_ratio > dataset_tolerance * 3):
            return "critical"
        elif (module_drift_ratio > module_tolerance * 2 or 
              dataset_drift_ratio > dataset_tolerance * 2):
            return "high"
        elif (module_drift_ratio > module_tolerance or 
              dataset_drift_ratio > dataset_tolerance):
            return "medium"
        else:
            return "low"
    
    def _generate_recommendations(self,
                                drift_severity: str,
                                added_modules: List[str],
                                removed_modules: List[str],
                                added_datasets: List[str],
                                removed_datasets: List[str],
                                completeness_delta: float,
                                contamination_delta: float,
                                integrity_delta: float) -> List[str]:
        """Generate actionable recommendations based on drift analysis."""
        
        recommendations = []
        
        if drift_severity in ["critical", "high"]:
            recommendations.append("Review execution environment for unexpected changes")
            
        if added_modules:
            recommendations.append(f"Investigate {len(added_modules)} new module imports: {added_modules[:3]}...")
            
        if removed_modules:
            recommendations.append(f"Verify {len(removed_modules)} missing expected modules: {removed_modules[:3]}...")
            
        if added_datasets:
            recommendations.append(f"Check {len(added_datasets)} unexpected dataset accesses")
            
        if contamination_delta > 0.1:
            recommendations.append("High contamination risk - review data access patterns")
            
        if integrity_delta < -0.1:
            recommendations.append("Integrity degradation detected - verify execution environment")
            
        if completeness_delta < -0.2:
            recommendations.append("Significant completeness drop - check witness capture")
            
        if not recommendations:
            recommendations.append("Execution within expected parameters")
            
        return recommendations
    
    def _determine_action(self, 
                        drift_severity: str,
                        contamination_delta: float,
                        integrity_delta: float) -> str:
        """Determine required action based on analysis."""
        
        if drift_severity == "critical" or contamination_delta > 0.3 or integrity_delta < -0.3:
            return "block_execution"
        elif drift_severity == "high" or contamination_delta > 0.1 or integrity_delta < -0.1:
            return "investigate"
        elif drift_severity == "medium":
            return "update_baseline"
        else:
            return "none"
    
    def _create_error_analysis(self, baseline_name: str, error_msg: str) -> DriftAnalysis:
        """Create drift analysis for error cases."""
        return DriftAnalysis(
            timestamp=time.time(),
            run_id="error",
            baseline_name=baseline_name,
            drift_detected=True,
            drift_severity="critical",
            drift_score=1.0,
            added_modules=[], removed_modules=[],
            added_datasets=[], removed_datasets=[],
            env_changes={},
            completeness_delta=-1.0,
            contamination_delta=1.0,
            integrity_delta=-1.0,
            action_required="block_execution",
            recommendations=[error_msg]
        )


class BaselineManager:
    """High-level baseline management interface."""
    
    def __init__(self, baseline_dir: str = "provenance/baselines"):
        self.baseline_dir = Path(baseline_dir)
        self.baseline_creator = BaselineCreator(baseline_dir)
        self.drift_detector = DriftDetector(baseline_dir)
        
    def initialize_baseline(self, 
                          clean_xrun_paths: List[str],
                          baseline_name: str,
                          description: str = "") -> str:
        """Initialize a new baseline from clean execution runs."""
        
        baseline_path = self.baseline_creator.create_baseline_from_runs(
            clean_xrun_paths, baseline_name, "1.0"
        )
        
        # Create metadata file
        metadata = {
            'name': baseline_name,
            'description': description,
            'created_timestamp': time.time(),
            'baseline_file': str(Path(baseline_path).name),
            'source_runs': len(clean_xrun_paths),
            'status': 'active'
        }
        
        metadata_path = self.baseline_dir / f"{baseline_name}.metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        return baseline_path
    
    def validate_execution(self, xrun_path: str, baseline_name: str) -> Dict[str, Any]:
        """Validate execution against baseline and provide comprehensive report."""
        
        drift_analysis = self.drift_detector.detect_drift(xrun_path, baseline_name)
        
        # Create comprehensive validation report
        report = {
            'validation_timestamp': time.time(),
            'xrun_file': xrun_path,
            'baseline_name': baseline_name,
            'drift_analysis': asdict(drift_analysis),
            'validation_result': {
                'approved': drift_analysis.action_required in ['none', 'update_baseline'],
                'action_required': drift_analysis.action_required,
                'confidence': 1.0 - drift_analysis.drift_score,
                'risk_level': drift_analysis.drift_severity
            }
        }
        
        return report
    
    def list_baselines(self) -> List[Dict[str, Any]]:
        """List all available baselines."""
        baselines = []
        
        for metadata_file in self.baseline_dir.glob("*.metadata.json"):
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                baselines.append(metadata)
            except Exception as e:
                print(f"Error reading metadata {metadata_file}: {e}")
        
        return sorted(baselines, key=lambda x: x.get('created_timestamp', 0), reverse=True)


if __name__ == "__main__":
    # Demo usage
    manager = BaselineManager()
    
    print("Witness Baseline System Demo")
    print(f"Baseline directory: {manager.baseline_dir}")
    
    # List existing baselines
    baselines = manager.list_baselines()
    print(f"\nFound {len(baselines)} existing baselines:")
    for baseline in baselines:
        print(f"  - {baseline['name']}: {baseline.get('description', 'No description')}")
    
    print("\nBaseline system ready for:")
    print("  - Creating baselines from clean runs")
    print("  - Detecting drift in new executions")
    print("  - Providing contamination risk assessment")