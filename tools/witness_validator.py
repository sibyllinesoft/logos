#!/usr/bin/env python3
"""
Witness Validator System

Validates runtime witnesses against static analysis and detects:
- Discrepancies between expected and actual execution
- Contamination risks and data leakage
- Execution integrity violations
- Provenance chain completeness
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import re
import time


@dataclass 
class ValidationResult:
    """Result of witness validation."""
    
    valid: bool
    confidence: float
    violations: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]
    contamination_score: float
    integrity_score: float
    completeness_score: float
    
    def __post_init__(self):
        if self.violations is None:
            self.violations = []
        if self.warnings is None:
            self.warnings = []


class ContaminationDetector:
    """Detects potential data contamination in execution traces."""
    
    def __init__(self):
        # Patterns that indicate potential test data leakage
        self.test_patterns = [
            r'test_data', r'test\.csv', r'validation\.json',
            r'eval_data', r'holdout', r'ground_truth',
            r'answer_key', r'gold_standard', r'reference_data'
        ]
        
        # Patterns for development/debug artifacts
        self.dev_patterns = [
            r'debug', r'tmp', r'cache', r'__pycache__',
            r'\.git', r'\.vscode', r'\.idea'
        ]
        
        # Suspicious execution patterns
        self.suspicious_patterns = [
            r'pickle\.loads', r'eval\(', r'exec\(',
            r'subprocess\.', r'os\.system', r'shell=True'
        ]
    
    def detect_contamination(self, provenance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Detect potential contamination in provenance data."""
        contamination = {
            'test_data_leakage': [],
            'dev_artifact_access': [],
            'suspicious_execution': [],
            'unexpected_imports': [],
            'file_integrity_issues': []
        }
        
        # Check dataset access for test data leakage
        runtime_datasets = provenance_data.get('runtime_datasets', {})
        if 'error' not in runtime_datasets:
            for dataset_path in runtime_datasets:
                if self._matches_patterns(dataset_path, self.test_patterns):
                    contamination['test_data_leakage'].append({
                        'path': dataset_path,
                        'risk': 'high',
                        'reason': 'Potential test data access'
                    })
                
                if self._matches_patterns(dataset_path, self.dev_patterns):
                    contamination['dev_artifact_access'].append({
                        'path': dataset_path,
                        'risk': 'medium',
                        'reason': 'Development artifact access'
                    })
        
        # Check imports for suspicious modules
        runtime_imports = provenance_data.get('runtime_imports', {})
        if 'error' not in runtime_imports:
            for module_name, module_info in runtime_imports.items():
                if self._is_suspicious_module(module_name):
                    contamination['unexpected_imports'].append({
                        'module': module_name,
                        'risk': 'high',
                        'reason': 'Potentially dangerous module import'
                    })
                
                # Check for file integrity issues
                if 'error' in module_info:
                    contamination['file_integrity_issues'].append({
                        'module': module_name,
                        'error': module_info['error'],
                        'risk': 'medium'
                    })
        
        # Calculate overall contamination score
        contamination_score = self._calculate_contamination_score(contamination)
        contamination['overall_score'] = contamination_score
        
        return contamination
    
    def _matches_patterns(self, text: str, patterns: List[str]) -> bool:
        """Check if text matches any of the given patterns."""
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)
    
    def _is_suspicious_module(self, module_name: str) -> bool:
        """Check if module is potentially suspicious."""
        suspicious_modules = {
            'pickle', 'subprocess', 'os', 'sys', 'eval',
            'exec', 'compile', '__builtins__'
        }
        
        return (module_name in suspicious_modules or 
                any(sus in module_name.lower() for sus in ['debug', 'test', 'hack']))
    
    def _calculate_contamination_score(self, contamination: Dict[str, List]) -> float:
        """Calculate overall contamination risk score (0.0-1.0)."""
        weights = {
            'test_data_leakage': 0.4,
            'dev_artifact_access': 0.2,
            'suspicious_execution': 0.3,
            'unexpected_imports': 0.1
        }
        
        score = 0.0
        for category, weight in weights.items():
            if category in contamination and contamination[category]:
                # Count high-risk items more heavily
                high_risk_count = sum(1 for item in contamination[category] 
                                    if item.get('risk') == 'high')
                medium_risk_count = sum(1 for item in contamination[category] 
                                      if item.get('risk') == 'medium')
                
                category_score = min(1.0, (high_risk_count * 0.8 + medium_risk_count * 0.4) / 5)
                score += weight * category_score
        
        return min(1.0, score)


class IntegrityValidator:
    """Validates execution integrity and provenance chain."""
    
    def validate_integrity(self, provenance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate execution integrity."""
        integrity = {
            'hash_mismatches': [],
            'missing_witnesses': [],
            'temporal_inconsistencies': [],
            'execution_anomalies': []
        }
        
        # Check for hash mismatches between static and runtime
        discrepancies = provenance_data.get('discrepancies', [])
        for disc in discrepancies:
            if disc.get('type') == 'hash_mismatch':
                integrity['hash_mismatches'].append(disc)
        
        # Check for missing witness components
        required_witnesses = ['runtime_imports', 'runtime_execution', 'runtime_env']
        for witness_type in required_witnesses:
            witness_data = provenance_data.get(witness_type, {})
            if not witness_data or 'error' in witness_data:
                integrity['missing_witnesses'].append({
                    'witness_type': witness_type,
                    'error': witness_data.get('error', 'missing'),
                    'severity': 'high'
                })
        
        # Check temporal consistency
        runtime_execution = provenance_data.get('runtime_execution', {})
        if 'error' not in runtime_execution:
            start_time = runtime_execution.get('start_time')
            end_time = runtime_execution.get('end_time')
            if start_time and end_time and end_time < start_time:
                integrity['temporal_inconsistencies'].append({
                    'issue': 'negative_duration',
                    'start_time': start_time,
                    'end_time': end_time,
                    'severity': 'high'
                })
        
        # Check execution anomalies
        runtime_env = provenance_data.get('runtime_env', {})
        if 'error' not in runtime_env:
            # Check for suspicious environment
            env_vars = runtime_env.get('environment_variables', {})
            if 'PYTHONPATH' in env_vars and '/tmp' in env_vars['PYTHONPATH']:
                integrity['execution_anomalies'].append({
                    'issue': 'suspicious_pythonpath',
                    'value': env_vars['PYTHONPATH'],
                    'severity': 'medium'
                })
        
        # Calculate integrity score
        integrity_score = self._calculate_integrity_score(integrity)
        integrity['overall_score'] = integrity_score
        
        return integrity
    
    def _calculate_integrity_score(self, integrity: Dict[str, List]) -> float:
        """Calculate integrity score (0.0-1.0, higher is better)."""
        penalties = {
            'hash_mismatches': 0.3,
            'missing_witnesses': 0.2,
            'temporal_inconsistencies': 0.3,
            'execution_anomalies': 0.2
        }
        
        penalty_score = 0.0
        for category, penalty_weight in penalties.items():
            if category in integrity and integrity[category]:
                high_severity = sum(1 for item in integrity[category] 
                                  if item.get('severity') == 'high')
                medium_severity = sum(1 for item in integrity[category] 
                                    if item.get('severity') == 'medium')
                
                category_penalty = min(1.0, (high_severity * 0.8 + medium_severity * 0.4) / 3)
                penalty_score += penalty_weight * category_penalty
        
        return max(0.0, 1.0 - penalty_score)


class CompletenessChecker:
    """Checks completeness of provenance data."""
    
    def check_completeness(self, provenance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check provenance data completeness."""
        completeness = {
            'static_coverage': 0.0,
            'runtime_coverage': 0.0,
            'overall_coverage': 0.0,
            'missing_components': [],
            'quality_metrics': {}
        }
        
        # Check static data completeness
        static_score = 0.0
        static_components = ['static_dependencies', 'static_files']
        for component in static_components:
            if component in provenance_data and provenance_data[component]:
                static_score += 0.5
        completeness['static_coverage'] = static_score
        
        # Check runtime data completeness
        runtime_score = 0.0
        runtime_components = ['runtime_imports', 'runtime_datasets', 
                            'runtime_env', 'runtime_execution']
        for component in runtime_components:
            if (component in provenance_data and 
                provenance_data[component] and 
                'error' not in provenance_data[component]):
                runtime_score += 0.25
            else:
                completeness['missing_components'].append(component)
        
        completeness['runtime_coverage'] = runtime_score
        
        # Overall completeness
        completeness['overall_coverage'] = (static_score + runtime_score) / 2.0
        
        # Quality metrics
        completeness['quality_metrics'] = {
            'has_discrepancy_analysis': 'discrepancies' in provenance_data,
            'has_contamination_assessment': 'contamination_risk' in provenance_data,
            'timestamp_present': 'timestamp' in provenance_data,
            'run_id_present': 'run_id' in provenance_data
        }
        
        return completeness


class WitnessValidator:
    """Main witness validation system."""
    
    def __init__(self):
        self.contamination_detector = ContaminationDetector()
        self.integrity_validator = IntegrityValidator()
        self.completeness_checker = CompletenessChecker()
    
    def validate_witnesses(self, xrun_path: str) -> ValidationResult:
        """
        Comprehensive witness validation.
        
        Args:
            xrun_path: Path to xrun file containing merged provenance data
            
        Returns:
            ValidationResult with comprehensive analysis
        """
        
        # Load provenance data
        try:
            with open(xrun_path, 'r') as f:
                provenance_data = json.load(f)
        except Exception as e:
            return ValidationResult(
                valid=False,
                confidence=0.0,
                violations=[{
                    'type': 'file_load_error',
                    'severity': 'critical',
                    'message': f'Could not load xrun file: {e}'
                }],
                warnings=[],
                contamination_score=1.0,
                integrity_score=0.0,
                completeness_score=0.0
            )
        
        violations = []
        warnings = []
        
        # Contamination analysis
        contamination_analysis = self.contamination_detector.detect_contamination(provenance_data)
        contamination_score = contamination_analysis.get('overall_score', 0.0)
        
        # Add contamination violations
        for category, items in contamination_analysis.items():
            if category != 'overall_score' and items:
                for item in items:
                    if item.get('risk') == 'high':
                        violations.append({
                            'type': f'contamination_{category}',
                            'severity': 'high',
                            'details': item
                        })
                    else:
                        warnings.append({
                            'type': f'contamination_{category}',
                            'severity': 'medium',
                            'details': item
                        })
        
        # Integrity analysis
        integrity_analysis = self.integrity_validator.validate_integrity(provenance_data)
        integrity_score = integrity_analysis.get('overall_score', 0.0)
        
        # Add integrity violations
        for category, items in integrity_analysis.items():
            if category != 'overall_score' and items:
                for item in items:
                    if item.get('severity') == 'high':
                        violations.append({
                            'type': f'integrity_{category}',
                            'severity': 'high',
                            'details': item
                        })
                    else:
                        warnings.append({
                            'type': f'integrity_{category}',
                            'severity': 'medium',
                            'details': item
                        })
        
        # Completeness analysis
        completeness_analysis = self.completeness_checker.check_completeness(provenance_data)
        completeness_score = completeness_analysis.get('overall_coverage', 0.0)
        
        # Add completeness warnings
        missing_components = completeness_analysis.get('missing_components', [])
        for component in missing_components:
            warnings.append({
                'type': 'missing_component',
                'severity': 'medium',
                'component': component
            })
        
        # Overall validation
        overall_valid = (len(violations) == 0 and 
                        contamination_score < 0.3 and 
                        integrity_score > 0.7 and 
                        completeness_score > 0.6)
        
        # Calculate confidence based on completeness and integrity
        confidence = (integrity_score * 0.6 + completeness_score * 0.4)
        
        return ValidationResult(
            valid=overall_valid,
            confidence=confidence,
            violations=violations,
            warnings=warnings,
            contamination_score=contamination_score,
            integrity_score=integrity_score,
            completeness_score=completeness_score
        )
    
    def validate_against_baseline(self, 
                                xrun_path: str, 
                                baseline_path: str) -> Dict[str, Any]:
        """Validate witnesses against a baseline."""
        try:
            # Load current and baseline data
            with open(xrun_path, 'r') as f:
                current_data = json.load(f)
            
            with open(baseline_path, 'r') as f:
                baseline_data = json.load(f)
            
            # Compare key aspects
            comparison = {
                'timestamp': time.time(),
                'baseline_drift': False,
                'significant_changes': [],
                'minor_changes': [],
                'stability_score': 0.0
            }
            
            # Compare module sets
            current_modules = set(current_data.get('runtime_imports', {}).keys())
            baseline_modules = set(baseline_data.get('runtime_imports', {}).keys())
            
            added_modules = current_modules - baseline_modules
            removed_modules = baseline_modules - current_modules
            
            if added_modules:
                comparison['significant_changes'].append({
                    'type': 'modules_added',
                    'count': len(added_modules),
                    'modules': list(added_modules)[:10]  # Limit for readability
                })
                
            if removed_modules:
                comparison['significant_changes'].append({
                    'type': 'modules_removed', 
                    'count': len(removed_modules),
                    'modules': list(removed_modules)[:10]
                })
            
            # Check for baseline drift
            total_changes = len(added_modules) + len(removed_modules)
            baseline_size = len(baseline_modules)
            change_ratio = total_changes / max(1, baseline_size)
            
            if change_ratio > 0.2:  # >20% change
                comparison['baseline_drift'] = True
                comparison['drift_severity'] = 'high' if change_ratio > 0.5 else 'medium'
            
            # Calculate stability score
            stability_score = max(0.0, 1.0 - change_ratio)
            comparison['stability_score'] = stability_score
            
            return comparison
            
        except Exception as e:
            return {
                'error': f'Baseline comparison failed: {e}',
                'timestamp': time.time()
            }
    
    def generate_validation_report(self, result: ValidationResult, xrun_path: str) -> str:
        """Generate human-readable validation report."""
        report_lines = [
            "# Witness Validation Report",
            f"**File**: {xrun_path}",
            f"**Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Summary",
            f"- **Valid**: {'✅ Yes' if result.valid else '❌ No'}",
            f"- **Confidence**: {result.confidence:.2%}",
            f"- **Contamination Score**: {result.contamination_score:.2f} (lower is better)",
            f"- **Integrity Score**: {result.integrity_score:.2f} (higher is better)",
            f"- **Completeness Score**: {result.completeness_score:.2f} (higher is better)",
            ""
        ]
        
        # Violations section
        if result.violations:
            report_lines.extend([
                "## ❌ Violations",
                ""
            ])
            for violation in result.violations:
                report_lines.append(f"- **{violation['type']}** ({violation['severity']})")
                if 'details' in violation:
                    details = violation['details']
                    if isinstance(details, dict):
                        for key, value in details.items():
                            report_lines.append(f"  - {key}: {value}")
                    else:
                        report_lines.append(f"  - {details}")
                report_lines.append("")
        
        # Warnings section
        if result.warnings:
            report_lines.extend([
                "## ⚠️ Warnings",
                ""
            ])
            for warning in result.warnings:
                report_lines.append(f"- **{warning['type']}** ({warning.get('severity', 'unknown')})")
                if 'details' in warning:
                    details = warning['details']
                    if isinstance(details, dict):
                        for key, value in details.items():
                            report_lines.append(f"  - {key}: {value}")
                    else:
                        report_lines.append(f"  - {details}")
                report_lines.append("")
        
        return "\n".join(report_lines)


if __name__ == "__main__":
    # Demo usage
    validator = WitnessValidator()
    
    print("Witness Validator Demo")
    print("Ready to validate xrun files for contamination, integrity, and completeness.")
    
    # Example validation (would need actual xrun file)
    print("\nValidator components initialized:")
    print("- ContaminationDetector: Ready")
    print("- IntegrityValidator: Ready") 
    print("- CompletenessChecker: Ready")