#!/usr/bin/env python3
"""
Comprehensive Policy Enforcement System for Research Integrity.
Implements bulletproof "policy-as-code" to block CI when research integrity violations are detected.

This system implements all 9 required tripwires from the contamination protocol:
1. Forbidden paths/imports enforcement  
2. Seed requirement validation
3. Determinism checking via experiment reruns
4. Dataset attestation verification
5. Metric plausibility bounds checking
6. Distribution shift detection
7. Configuration hygiene validation
8. Provenance completeness verification  
9. Taint propagation blocking

Exit codes:
- 0: All policies pass
- 1: Policy violations detected (blocks CI)
- 2: Internal policy runner error
"""

import sys
import os
import json
import yaml
import hashlib
import subprocess
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from scipy import stats
import importlib.util
import ast
import re
import tempfile
import shutil
from dataclasses import dataclass
from datetime import datetime

@dataclass
class PolicyViolation:
    """Represents a policy violation with remediation instructions."""
    tripwire: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM"
    message: str
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    remediation: Optional[str] = None

@dataclass 
class PolicyResult:
    """Result of policy enforcement run."""
    passed: bool
    violations: List[PolicyViolation]
    tripwires_checked: List[str]
    execution_time: float

class PolicyEnforcer:
    """Core policy enforcement engine that validates all research integrity tripwires."""
    
    def __init__(self, policy_file: Path, baseline_dir: Path, verbose: bool = False):
        self.policy_file = policy_file
        self.baseline_dir = baseline_dir
        self.verbose = verbose
        self.violations: List[PolicyViolation] = []
        
        # Set up logging
        logging.basicConfig(
            level=logging.DEBUG if verbose else logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Load policy configuration
        self.policy = self._load_policy()
        
        # Initialize baseline data
        self.baselines = self._load_baselines()
        
    def _load_policy(self) -> Dict[str, Any]:
        """Load policy configuration from YAML file."""
        try:
            with open(self.policy_file, 'r') as f:
                policy = yaml.safe_load(f)
            self.logger.info(f"Loaded policy configuration from {self.policy_file}")
            return policy
        except Exception as e:
            self.logger.error(f"Failed to load policy file {self.policy_file}: {e}")
            raise
            
    def _load_baselines(self) -> Dict[str, Any]:
        """Load baseline data for metric plausibility and distribution shift checks."""
        baselines = {}
        if self.baseline_dir.exists():
            for baseline_file in self.baseline_dir.glob("*.json"):
                try:
                    with open(baseline_file, 'r') as f:
                        baselines[baseline_file.stem] = json.load(f)
                    self.logger.debug(f"Loaded baseline: {baseline_file.stem}")
                except Exception as e:
                    self.logger.warning(f"Failed to load baseline {baseline_file}: {e}")
        return baselines
        
    def enforce_all_policies(self, repo_root: Path) -> PolicyResult:
        """Run all policy enforcement tripwires."""
        start_time = datetime.now()
        self.violations = []
        
        tripwires = [
            "forbidden_paths_imports",
            "seed_requirement", 
            "determinism_check",
            "dataset_attestation",
            "metric_plausibility",
            "distribution_shift",
            "config_hygiene",
            "provenance_completeness",
            "taint_propagation"
        ]
        
        self.logger.info("Starting comprehensive policy enforcement...")
        
        try:
            # Tripwire 1: Forbidden paths/imports
            self._check_forbidden_paths_imports(repo_root)
            
            # Tripwire 2: Seed requirement
            self._check_seed_requirement(repo_root)
            
            # Tripwire 3: Determinism check
            self._check_determinism(repo_root)
            
            # Tripwire 4: Dataset attestation
            self._check_dataset_attestation(repo_root)
            
            # Tripwire 5: Metric plausibility
            self._check_metric_plausibility(repo_root)
            
            # Tripwire 6: Distribution shift
            self._check_distribution_shift(repo_root)
            
            # Tripwire 7: Config hygiene  
            self._check_config_hygiene(repo_root)
            
            # Tripwire 8: Provenance completeness
            self._check_provenance_completeness(repo_root)
            
            # Tripwire 9: Taint propagation
            self._check_taint_propagation(repo_root)
            
        except Exception as e:
            self.logger.error(f"Policy enforcement failed with error: {e}")
            return PolicyResult(
                passed=False,
                violations=[PolicyViolation(
                    tripwire="system_error",
                    severity="CRITICAL", 
                    message=f"Policy enforcement system failure: {e}",
                    remediation="Contact system administrator"
                )],
                tripwires_checked=[],
                execution_time=(datetime.now() - start_time).total_seconds()
            )
        
        execution_time = (datetime.now() - start_time).total_seconds()
        passed = len(self.violations) == 0
        
        self.logger.info(f"Policy enforcement completed in {execution_time:.2f}s")
        self.logger.info(f"Result: {'PASS' if passed else 'FAIL'} ({len(self.violations)} violations)")
        
        return PolicyResult(
            passed=passed,
            violations=self.violations,
            tripwires_checked=tripwires,
            execution_time=execution_time
        )
    
    def _check_forbidden_paths_imports(self, repo_root: Path) -> None:
        """Tripwire 1: Block denylisted files outside tests/attic and imports in runtime."""
        self.logger.info("Checking forbidden paths/imports...")
        
        forbidden_config = self.policy.get('forbidden_paths_imports', {})
        forbidden_paths = forbidden_config.get('paths', [])
        forbidden_imports = forbidden_config.get('imports', [])
        allowed_locations = forbidden_config.get('allowed_locations', ['tests/', 'attic/'])
        
        # Check forbidden files outside allowed locations
        for pattern in forbidden_paths:
            matches = list(repo_root.glob(pattern))
            for match in matches:
                rel_path = match.relative_to(repo_root)
                if not any(str(rel_path).startswith(loc) for loc in allowed_locations):
                    self.violations.append(PolicyViolation(
                        tripwire="forbidden_paths_imports",
                        severity="CRITICAL",
                        message=f"Forbidden file {rel_path} found outside allowed locations {allowed_locations}",
                        file_path=str(rel_path),
                        remediation=f"Move {rel_path} to one of: {', '.join(allowed_locations)} or remove it"
                    ))
        
        # Check forbidden imports in runtime entrypoints
        runtime_patterns = forbidden_config.get('runtime_entrypoints', ['scripts/*.py', 'src/**/*.py', '*.py'])
        for pattern in runtime_patterns:
            for py_file in repo_root.glob(pattern):
                if any(str(py_file.relative_to(repo_root)).startswith(loc) for loc in allowed_locations):
                    continue
                    
                try:
                    with open(py_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    tree = ast.parse(content)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                if any(alias.name.startswith(forbidden) for forbidden in forbidden_imports):
                                    self.violations.append(PolicyViolation(
                                        tripwire="forbidden_paths_imports",
                                        severity="CRITICAL",
                                        message=f"Forbidden import '{alias.name}' in runtime entrypoint",
                                        file_path=str(py_file.relative_to(repo_root)),
                                        line_number=node.lineno,
                                        remediation=f"Remove forbidden import or move file to allowed location"
                                    ))
                        elif isinstance(node, ast.ImportFrom):
                            if node.module and any(node.module.startswith(forbidden) for forbidden in forbidden_imports):
                                self.violations.append(PolicyViolation(
                                    tripwire="forbidden_paths_imports", 
                                    severity="CRITICAL",
                                    message=f"Forbidden import 'from {node.module}' in runtime entrypoint",
                                    file_path=str(py_file.relative_to(repo_root)),
                                    line_number=node.lineno,
                                    remediation=f"Remove forbidden import or move file to allowed location"
                                ))
                except Exception as e:
                    self.logger.warning(f"Failed to parse {py_file}: {e}")
    
    def _check_seed_requirement(self, repo_root: Path) -> None:
        """Tripwire 2: Ensure all experiment scripts have explicit SEED."""
        self.logger.info("Checking seed requirements...")
        
        seed_config = self.policy.get('seed_requirement', {})
        experiment_patterns = seed_config.get('experiment_patterns', ['scripts/run_*.py', 'experiments/*.py'])
        required_patterns = seed_config.get('required_patterns', [r'SEED\s*=\s*\d+', r'seed\s*=\s*\d+'])
        
        for pattern in experiment_patterns:
            for exp_file in repo_root.glob(pattern):
                try:
                    with open(exp_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    has_seed = any(re.search(pat, content, re.IGNORECASE) for pat in required_patterns)
                    
                    if not has_seed:
                        self.violations.append(PolicyViolation(
                            tripwire="seed_requirement",
                            severity="HIGH",
                            message=f"Experiment script missing explicit SEED declaration",
                            file_path=str(exp_file.relative_to(repo_root)),
                            remediation="Add explicit 'SEED = <number>' declaration at top of script"
                        ))
                except Exception as e:
                    self.logger.warning(f"Failed to check seed in {exp_file}: {e}")
    
    def _check_determinism(self, repo_root: Path) -> None:
        """Tripwire 3: Run experiments twice and verify metric deltas ≤ ε."""
        self.logger.info("Checking determinism via experiment reruns...")
        
        determinism_config = self.policy.get('determinism_check', {})
        if not determinism_config.get('enabled', True):
            self.logger.info("Determinism checking disabled in policy")
            return
            
        test_scripts = determinism_config.get('test_scripts', [])
        tolerance_abs = determinism_config.get('tolerance_abs', 1e-6)
        tolerance_rel = determinism_config.get('tolerance_rel', 0.001)  # 0.1%
        
        for script_config in test_scripts:
            script_path = repo_root / script_config['path'] 
            if not script_path.exists():
                continue
                
            self.logger.info(f"Running determinism check for {script_path}")
            
            try:
                # Run script twice with identical conditions
                results = []
                for run_num in range(2):
                    env = os.environ.copy()
                    env.update(script_config.get('env', {}))
                    
                    result = subprocess.run(
                        [sys.executable, str(script_path)] + script_config.get('args', []),
                        cwd=repo_root,
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=script_config.get('timeout', 300)
                    )
                    
                    if result.returncode != 0:
                        self.violations.append(PolicyViolation(
                            tripwire="determinism_check",
                            severity="HIGH",
                            message=f"Determinism test script failed (run {run_num + 1}): {result.stderr}",
                            file_path=str(script_path.relative_to(repo_root)),
                            remediation="Fix script errors before determinism validation"
                        ))
                        break
                        
                    # Extract metrics from output
                    metrics = self._extract_metrics_from_output(result.stdout, script_config.get('metric_patterns', {}))
                    results.append(metrics)
                
                if len(results) == 2:
                    # Compare metrics between runs
                    for metric_name, values in results[0].items():
                        if metric_name not in results[1]:
                            continue
                            
                        val1, val2 = float(values), float(results[1][metric_name])
                        abs_diff = abs(val1 - val2)
                        rel_diff = abs_diff / max(abs(val1), abs(val2), 1e-10)
                        
                        if abs_diff > tolerance_abs and rel_diff > tolerance_rel:
                            self.violations.append(PolicyViolation(
                                tripwire="determinism_check",
                                severity="CRITICAL",
                                message=f"Non-deterministic metric '{metric_name}': {val1} vs {val2} (abs_diff={abs_diff:.2e}, rel_diff={rel_diff:.2%})",
                                file_path=str(script_path.relative_to(repo_root)),
                                remediation="Ensure script uses fixed seed and deterministic algorithms"
                            ))
                            
            except Exception as e:
                self.violations.append(PolicyViolation(
                    tripwire="determinism_check",
                    severity="HIGH", 
                    message=f"Failed to run determinism check for {script_path}: {e}",
                    file_path=str(script_path.relative_to(repo_root)),
                    remediation="Fix script execution issues"
                ))
    
    def _extract_metrics_from_output(self, output: str, patterns: Dict[str, str]) -> Dict[str, str]:
        """Extract metrics from script output using regex patterns."""
        metrics = {}
        for metric_name, pattern in patterns.items():
            match = re.search(pattern, output)
            if match:
                metrics[metric_name] = match.group(1)
        return metrics
    
    def _check_dataset_attestation(self, repo_root: Path) -> None:
        """Tripwire 4: Verify all datasets have attestation with matching SHA256."""
        self.logger.info("Checking dataset attestation...")
        
        attestation_config = self.policy.get('dataset_attestation', {})
        index_file = repo_root / attestation_config.get('index_file', 'data/_index.json')
        data_dir = repo_root / attestation_config.get('data_dir', 'data/')
        
        if not index_file.exists():
            self.violations.append(PolicyViolation(
                tripwire="dataset_attestation",
                severity="CRITICAL",
                message=f"Dataset index file missing: {index_file}",
                remediation=f"Create {index_file} with dataset attestations"
            ))
            return
        
        try:
            with open(index_file, 'r') as f:
                index_data = json.load(f)
                
            # Find all datasets referenced in experiments
            referenced_datasets = self._find_referenced_datasets(repo_root, attestation_config)
            
            # Verify each referenced dataset has attestation
            for dataset_name in referenced_datasets:
                if dataset_name not in index_data.get('datasets', {}):
                    self.violations.append(PolicyViolation(
                        tripwire="dataset_attestation",
                        severity="HIGH",
                        message=f"Dataset '{dataset_name}' referenced but not attested in {index_file}",
                        remediation=f"Add attestation for '{dataset_name}' to {index_file}"
                    ))
                    continue
                
                # Verify SHA256 hash matches
                dataset_path = data_dir / dataset_name
                if dataset_path.exists():
                    actual_hash = self._compute_dataset_hash(dataset_path)
                    expected_hash = index_data['datasets'][dataset_name].get('sha256')
                    
                    if actual_hash != expected_hash:
                        self.violations.append(PolicyViolation(
                            tripwire="dataset_attestation", 
                            severity="CRITICAL",
                            message=f"Dataset '{dataset_name}' SHA256 mismatch: expected {expected_hash}, got {actual_hash}",
                            file_path=str(dataset_path.relative_to(repo_root)),
                            remediation=f"Update attestation hash in {index_file} or restore original dataset"
                        ))
                        
        except Exception as e:
            self.violations.append(PolicyViolation(
                tripwire="dataset_attestation",
                severity="HIGH",
                message=f"Failed to validate dataset attestation: {e}",
                remediation="Fix dataset index format or file access issues"
            ))
    
    def _find_referenced_datasets(self, repo_root: Path, config: Dict[str, Any]) -> List[str]:
        """Find all datasets referenced in experiment scripts."""
        referenced = set()
        patterns = config.get('reference_patterns', [r'data/([^/\s"\']+)'])
        search_paths = config.get('search_paths', ['scripts/', 'src/', 'experiments/'])
        
        for search_path in search_paths:
            search_dir = repo_root / search_path
            if search_dir.exists():
                for py_file in search_dir.rglob('*.py'):
                    try:
                        with open(py_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                        
                        for pattern in patterns:
                            matches = re.findall(pattern, content)
                            referenced.update(matches)
                    except Exception as e:
                        self.logger.warning(f"Failed to scan {py_file} for dataset references: {e}")
        
        return list(referenced)
    
    def _compute_dataset_hash(self, dataset_path: Path) -> str:
        """Compute SHA256 hash of dataset file or directory."""
        hasher = hashlib.sha256()
        
        if dataset_path.is_file():
            with open(dataset_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)
        elif dataset_path.is_dir():
            # For directories, hash all files in sorted order
            for file_path in sorted(dataset_path.rglob('*')):
                if file_path.is_file():
                    hasher.update(str(file_path.relative_to(dataset_path)).encode())
                    with open(file_path, 'rb') as f:
                        for chunk in iter(lambda: f.read(4096), b""):
                            hasher.update(chunk)
        
        return hasher.hexdigest()
    
    def _check_metric_plausibility(self, repo_root: Path) -> None:
        """Tripwire 5: Check metrics against baseline bounds (z-score > 6 or uplift > 10σ)."""
        self.logger.info("Checking metric plausibility...")
        
        plausibility_config = self.policy.get('metric_plausibility', {})
        if not plausibility_config.get('enabled', True):
            return
            
        z_score_threshold = plausibility_config.get('z_score_threshold', 6.0)
        uplift_sigma_threshold = plausibility_config.get('uplift_sigma_threshold', 10.0)
        
        # Find recent experiment results
        results_patterns = plausibility_config.get('results_patterns', ['artifacts/*/results.json'])
        
        for pattern in results_patterns:
            for result_file in repo_root.glob(pattern):
                try:
                    with open(result_file, 'r') as f:
                        results = json.load(f)
                    
                    for metric_name, metric_value in results.get('metrics', {}).items():
                        if metric_name not in self.baselines:
                            continue
                            
                        baseline = self.baselines[metric_name]
                        baseline_mean = baseline.get('mean', 0)
                        baseline_std = baseline.get('std', 1)
                        
                        # Calculate z-score
                        z_score = abs((metric_value - baseline_mean) / baseline_std) if baseline_std > 0 else 0
                        
                        # Calculate uplift in standard deviations  
                        uplift_sigma = abs(metric_value - baseline_mean) / baseline_std if baseline_std > 0 else 0
                        
                        if z_score > z_score_threshold:
                            self.violations.append(PolicyViolation(
                                tripwire="metric_plausibility",
                                severity="CRITICAL",
                                message=f"Metric '{metric_name}' z-score {z_score:.2f} exceeds threshold {z_score_threshold}",
                                file_path=str(result_file.relative_to(repo_root)),
                                remediation="Verify experiment correctness or update baselines with human oversight"
                            ))
                            
                        if uplift_sigma > uplift_sigma_threshold:
                            self.violations.append(PolicyViolation(
                                tripwire="metric_plausibility", 
                                severity="CRITICAL",
                                message=f"Metric '{metric_name}' uplift {uplift_sigma:.2f}σ exceeds threshold {uplift_sigma_threshold}σ",
                                file_path=str(result_file.relative_to(repo_root)),
                                remediation="Requires human override - exceptional improvement detected"
                            ))
                            
                except Exception as e:
                    self.logger.warning(f"Failed to check plausibility for {result_file}: {e}")
    
    def _check_distribution_shift(self, repo_root: Path) -> None:
        """Tripwire 6: Detect distribution shift using KS or Cramér-von Mises test."""
        self.logger.info("Checking distribution shift...")
        
        shift_config = self.policy.get('distribution_shift', {})
        if not shift_config.get('enabled', True):
            return
            
        p_value_threshold = shift_config.get('p_value_threshold', 1e-6)
        test_method = shift_config.get('test_method', 'ks')  # 'ks' or 'cramervonmises'
        
        # Find datasets with feature distributions
        feature_patterns = shift_config.get('feature_patterns', ['data/*/features.json'])
        
        for pattern in feature_patterns:
            for feature_file in repo_root.glob(pattern):
                dataset_name = feature_file.parent.name
                
                if dataset_name not in self.baselines:
                    continue
                    
                try:
                    with open(feature_file, 'r') as f:
                        features = json.load(f)
                    
                    baseline_features = self.baselines[dataset_name].get('features', {})
                    
                    for feature_name, current_dist in features.items():
                        if feature_name not in baseline_features:
                            continue
                            
                        baseline_dist = baseline_features[feature_name]
                        
                        # Perform statistical test
                        if test_method == 'ks':
                            statistic, p_value = stats.ks_2samp(baseline_dist, current_dist)
                            test_name = "Kolmogorov-Smirnov"
                        else:
                            # Cramér-von Mises test (using Anderson-Darling as approximation)
                            statistic, p_value = stats.anderson_ksamp([baseline_dist, current_dist])
                            test_name = "Anderson-Darling"
                        
                        if p_value < p_value_threshold:
                            self.violations.append(PolicyViolation(
                                tripwire="distribution_shift",
                                severity="CRITICAL", 
                                message=f"Distribution shift detected for '{feature_name}' in {dataset_name}: {test_name} p={p_value:.2e}",
                                file_path=str(feature_file.relative_to(repo_root)),
                                remediation="Investigate data source changes or update baseline distributions"
                            ))
                            
                except Exception as e:
                    self.logger.warning(f"Failed to check distribution shift for {feature_file}: {e}")
    
    def _check_config_hygiene(self, repo_root: Path) -> None:
        """Tripwire 7: Validate configuration hygiene rules."""
        self.logger.info("Checking configuration hygiene...")
        
        hygiene_config = self.policy.get('config_hygiene', {})
        
        # Check for forbidden configurations
        forbidden_configs = hygiene_config.get('forbidden_configs', {})
        config_patterns = hygiene_config.get('config_patterns', ['configs/*.yaml', 'configs/*.yml', 'configs/*.json'])
        
        for pattern in config_patterns:
            for config_file in repo_root.glob(pattern):
                try:
                    if config_file.suffix.lower() in ['.yaml', '.yml']:
                        with open(config_file, 'r') as f:
                            config_data = yaml.safe_load(f)
                    else:
                        with open(config_file, 'r') as f:
                            config_data = json.load(f)
                    
                    # Check forbidden settings
                    for forbidden_key, forbidden_val in forbidden_configs.items():
                        if self._check_nested_config(config_data, forbidden_key, forbidden_val):
                            # Special handling for ALLOW_SIMULATORS in non-test jobs
                            if forbidden_key == 'ALLOW_SIMULATORS' and forbidden_val is True:
                                if 'test' not in str(config_file).lower():
                                    self.violations.append(PolicyViolation(
                                        tripwire="config_hygiene",
                                        severity="HIGH",
                                        message=f"Forbidden config ALLOW_SIMULATORS=true in non-test job",
                                        file_path=str(config_file.relative_to(repo_root)),
                                        remediation="Remove ALLOW_SIMULATORS=true from non-test configurations"
                                    ))
                            else:
                                self.violations.append(PolicyViolation(
                                    tripwire="config_hygiene", 
                                    severity="HIGH",
                                    message=f"Forbidden configuration {forbidden_key}={forbidden_val}",
                                    file_path=str(config_file.relative_to(repo_root)),
                                    remediation=f"Remove or change {forbidden_key} setting"
                                ))
                                
                except Exception as e:
                    self.logger.warning(f"Failed to check config hygiene for {config_file}: {e}")
    
    def _check_nested_config(self, config_data: Any, key: str, target_value: Any) -> bool:
        """Check if nested configuration contains target key-value pair."""
        if isinstance(config_data, dict):
            if key in config_data and config_data[key] == target_value:
                return True
            for value in config_data.values():
                if self._check_nested_config(value, key, target_value):
                    return True
        elif isinstance(config_data, list):
            for item in config_data:
                if self._check_nested_config(item, key, target_value):
                    return True
        return False
    
    def _check_provenance_completeness(self, repo_root: Path) -> None:
        """Tripwire 8: Verify XBOM + witnesses exist for each run."""
        self.logger.info("Checking provenance completeness...")
        
        provenance_config = self.policy.get('provenance_completeness', {})
        artifacts_patterns = provenance_config.get('artifacts_patterns', ['artifacts/*/'])
        
        for pattern in artifacts_patterns:
            for artifacts_dir in repo_root.glob(pattern):
                if not artifacts_dir.is_dir():
                    continue
                    
                # Check for required provenance files
                xbom_file = artifacts_dir / 'xbom.json'
                witnesses_file = artifacts_dir / 'witnesses.json' 
                
                if not xbom_file.exists():
                    self.violations.append(PolicyViolation(
                        tripwire="provenance_completeness",
                        severity="HIGH",
                        message=f"Missing XBOM file for run: {xbom_file}",
                        file_path=str(artifacts_dir.relative_to(repo_root)),
                        remediation="Generate XBOM file with complete dependency and execution provenance"
                    ))
                
                if not witnesses_file.exists():
                    self.violations.append(PolicyViolation(
                        tripwire="provenance_completeness",
                        severity="HIGH", 
                        message=f"Missing witnesses file for run: {witnesses_file}",
                        file_path=str(artifacts_dir.relative_to(repo_root)),
                        remediation="Generate witnesses file with cryptographic evidence chain"
                    ))
                
                # Validate XBOM completeness
                if xbom_file.exists():
                    try:
                        with open(xbom_file, 'r') as f:
                            xbom_data = json.load(f)
                        
                        required_fields = ['timestamp', 'dependencies', 'inputs', 'outputs', 'environment']
                        for field in required_fields:
                            if field not in xbom_data:
                                self.violations.append(PolicyViolation(
                                    tripwire="provenance_completeness",
                                    severity="MEDIUM",
                                    message=f"XBOM missing required field: {field}",
                                    file_path=str(xbom_file.relative_to(repo_root)),
                                    remediation=f"Add {field} to XBOM provenance record"
                                ))
                                
                    except Exception as e:
                        self.violations.append(PolicyViolation(
                            tripwire="provenance_completeness",
                            severity="MEDIUM",
                            message=f"Invalid XBOM format: {e}",
                            file_path=str(xbom_file.relative_to(repo_root)),
                            remediation="Fix XBOM JSON format"
                        ))
    
    def _check_taint_propagation(self, repo_root: Path) -> None:
        """Tripwire 9: Block runs with tainted ancestor artifacts."""
        self.logger.info("Checking taint propagation...")
        
        taint_config = self.policy.get('taint_propagation', {})
        taint_file = repo_root / taint_config.get('taint_registry', 'artifacts/taint_registry.json')
        
        if not taint_file.exists():
            self.logger.debug("No taint registry found - skipping taint propagation check")
            return
        
        try:
            with open(taint_file, 'r') as f:
                taint_registry = json.load(f)
            
            tainted_artifacts = set(taint_registry.get('tainted', []))
            
            # Check all artifacts for taint propagation
            artifacts_patterns = taint_config.get('artifacts_patterns', ['artifacts/*/'])
            
            for pattern in artifacts_patterns:
                for artifacts_dir in repo_root.glob(pattern):
                    if not artifacts_dir.is_dir():
                        continue
                    
                    # Check dependency chain for taint
                    xbom_file = artifacts_dir / 'xbom.json'
                    if xbom_file.exists():
                        try:
                            with open(xbom_file, 'r') as f:
                                xbom_data = json.load(f)
                            
                            # Check all dependencies for taint
                            dependencies = xbom_data.get('dependencies', [])
                            inputs = xbom_data.get('inputs', [])
                            
                            for dep in dependencies + inputs:
                                if dep in tainted_artifacts:
                                    self.violations.append(PolicyViolation(
                                        tripwire="taint_propagation", 
                                        severity="CRITICAL",
                                        message=f"Tainted dependency detected: {dep}",
                                        file_path=str(artifacts_dir.relative_to(repo_root)),
                                        remediation=f"Rebuild on clean inputs - remove tainted dependency {dep}"
                                    ))
                                    
                        except Exception as e:
                            self.logger.warning(f"Failed to check taint for {artifacts_dir}: {e}")
                            
        except Exception as e:
            self.violations.append(PolicyViolation(
                tripwire="taint_propagation",
                severity="MEDIUM",
                message=f"Failed to load taint registry: {e}",
                file_path=str(taint_file.relative_to(repo_root)),
                remediation="Fix taint registry format or create if missing"
            ))

def main():
    """Main entry point for policy enforcement."""
    parser = argparse.ArgumentParser(description="Comprehensive Policy Enforcement for Research Integrity")
    parser.add_argument('--policy', type=Path, default='policies/policy.yml', help='Policy configuration file')
    parser.add_argument('--baseline-dir', type=Path, default='policies/baselines/', help='Baseline data directory')
    parser.add_argument('--repo-root', type=Path, default='.', help='Repository root directory')
    parser.add_argument('--report', type=Path, help='Output detailed report to file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Create policy enforcer
    try:
        enforcer = PolicyEnforcer(args.policy, args.baseline_dir, args.verbose)
        result = enforcer.enforce_all_policies(args.repo_root)
    except Exception as e:
        print(f"ERROR: Policy enforcement failed: {e}", file=sys.stderr)
        return 2
    
    # Print summary
    if result.passed:
        print(f"✅ ALL POLICIES PASSED ({len(result.tripwires_checked)} tripwires checked in {result.execution_time:.2f}s)")
    else:
        print(f"❌ POLICY VIOLATIONS DETECTED ({len(result.violations)} violations)", file=sys.stderr)
        
        # Group violations by severity
        critical = [v for v in result.violations if v.severity == "CRITICAL"]
        high = [v for v in result.violations if v.severity == "HIGH"]
        medium = [v for v in result.violations if v.severity == "MEDIUM"]
        
        if critical:
            print(f"\n🚨 CRITICAL VIOLATIONS ({len(critical)}):", file=sys.stderr)
            for v in critical:
                location = f" at {v.file_path}" + (f":{v.line_number}" if v.line_number else "") if v.file_path else ""
                print(f"  [{v.tripwire}] {v.message}{location}", file=sys.stderr)
                if v.remediation:
                    print(f"    💡 Remediation: {v.remediation}", file=sys.stderr)
        
        if high:
            print(f"\n⚠️  HIGH SEVERITY ({len(high)}):", file=sys.stderr)
            for v in high:
                location = f" at {v.file_path}" + (f":{v.line_number}" if v.line_number else "") if v.file_path else ""
                print(f"  [{v.tripwire}] {v.message}{location}", file=sys.stderr)
                if v.remediation:
                    print(f"    💡 Remediation: {v.remediation}", file=sys.stderr)
        
        if medium:
            print(f"\n📋 MEDIUM SEVERITY ({len(medium)}):", file=sys.stderr)
            for v in medium:
                location = f" at {v.file_path}" + (f":{v.line_number}" if v.line_number else "") if v.file_path else ""
                print(f"  [{v.tripwire}] {v.message}{location}", file=sys.stderr)
    
    # Generate detailed report if requested
    if args.report:
        try:
            report_data = {
                'timestamp': datetime.now().isoformat(),
                'result': {
                    'passed': result.passed,
                    'execution_time': result.execution_time,
                    'tripwires_checked': result.tripwires_checked,
                    'violation_count': len(result.violations)
                },
                'violations': [
                    {
                        'tripwire': v.tripwire,
                        'severity': v.severity,
                        'message': v.message,
                        'file_path': v.file_path,
                        'line_number': v.line_number,
                        'remediation': v.remediation
                    }
                    for v in result.violations
                ]
            }
            
            with open(args.report, 'w') as f:
                json.dump(report_data, f, indent=2)
            print(f"📊 Detailed report written to {args.report}")
            
        except Exception as e:
            print(f"Warning: Failed to write report: {e}", file=sys.stderr)
    
    return 0 if result.passed else 1

if __name__ == '__main__':
    sys.exit(main())