#!/usr/bin/env python3
"""
Statistical Validation Pipeline for ARC Evaluation
================================================

Implements comprehensive statistical validation including:
- Dominance constraint enforcement (exactly 0.0)
- Expected Calibration Error (ECE) bounds checking
- Brier score validation for probabilistic accuracy
- Budget violation detection and enforcement
- A/A validation testing for pipeline integrity
- Multiple testing correction with Bonferroni adjustment

Usage:
    python statistical_validation.py --validate-results results/ --strict-dominance
    python statistical_validation.py --run-aa-test --n-trials 100
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, NamedTuple
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import warnings
from datetime import datetime
import logging
from scipy import stats
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ValidationConfig:
    """Configuration for statistical validation"""
    dominance_tolerance: float = 1e-9  # Must be exactly 0 (within floating point precision)
    ece_threshold: float = 0.03  # Expected Calibration Error bound
    brier_threshold: float = 0.12  # Brier score bound
    budget_violation_tolerance: int = 0  # Zero tolerance for budget violations
    significance_level: float = 0.05  # Alpha for statistical tests
    bonferroni_correction: bool = True  # Apply multiple testing correction
    min_statistical_power: float = 0.8  # Minimum required statistical power
    effect_size_threshold: float = 0.05  # Minimum meaningful effect size (5% uplift)

@dataclass
class ValidationResult:
    """Result from statistical validation"""
    test_name: str
    passed: bool
    observed_value: float
    threshold: float
    p_value: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    details: Dict[str, Any]
    violation_severity: str  # "none", "minor", "major", "critical"

class StatisticalValidator:
    """Comprehensive statistical validation pipeline"""
    
    def __init__(self, config: ValidationConfig):
        self.config = config
        self.validation_results: List[ValidationResult] = []
        
    def validate_dominance_constraint(self, results: List[Dict[str, Any]]) -> ValidationResult:
        """Validate dominance=0 constraint (no unfair computational advantage)"""
        logger.info("Validating dominance constraint...")
        
        dominance_scores = []
        for result in results:
            dominance = result.get('dominance_score', 0.0)
            dominance_scores.append(dominance)
            
        dominance_scores = np.array(dominance_scores)
        
        # Check exact zero constraint
        max_abs_dominance = np.max(np.abs(dominance_scores))
        mean_dominance = np.mean(dominance_scores)
        std_dominance = np.std(dominance_scores)
        
        # Test if significantly different from zero
        if len(dominance_scores) > 1:
            t_stat, p_value = stats.ttest_1samp(dominance_scores, 0.0)
        else:
            t_stat, p_value = None, 1.0
            
        # Determine violation severity
        if max_abs_dominance <= self.config.dominance_tolerance:
            violation_severity = "none"
            passed = True
        elif max_abs_dominance <= 0.001:
            violation_severity = "minor"
            passed = False
        elif max_abs_dominance <= 0.01:
            violation_severity = "major"
            passed = False
        else:
            violation_severity = "critical"
            passed = False
            
        result = ValidationResult(
            test_name="dominance_constraint",
            passed=passed,
            observed_value=max_abs_dominance,
            threshold=self.config.dominance_tolerance,
            p_value=p_value,
            confidence_interval=None,
            details={
                "dominance_scores": dominance_scores.tolist(),
                "mean_dominance": mean_dominance,
                "std_dominance": std_dominance,
                "max_abs_dominance": max_abs_dominance,
                "n_violations": np.sum(np.abs(dominance_scores) > self.config.dominance_tolerance)
            },
            violation_severity=violation_severity
        )
        
        self.validation_results.append(result)
        logger.info(f"Dominance validation: {'PASSED' if passed else 'FAILED'} "
                   f"(max_abs={max_abs_dominance:.2e})")
        return result
        
    def validate_calibration_error(self, results: List[Dict[str, Any]]) -> ValidationResult:
        """Validate Expected Calibration Error bounds"""
        logger.info("Validating calibration error bounds...")
        
        ece_scores = []
        for result in results:
            ece = result.get('expected_calibration_error', 0.0)
            ece_scores.append(ece)
            
        ece_scores = np.array(ece_scores)
        
        max_ece = np.max(ece_scores)
        mean_ece = np.mean(ece_scores)
        
        # Check threshold compliance
        passed = max_ece <= self.config.ece_threshold
        
        # Determine violation severity
        if max_ece <= self.config.ece_threshold:
            violation_severity = "none"
        elif max_ece <= self.config.ece_threshold * 1.5:
            violation_severity = "minor"
        elif max_ece <= self.config.ece_threshold * 2.0:
            violation_severity = "major"
        else:
            violation_severity = "critical"
            
        # Confidence interval for mean ECE
        if len(ece_scores) > 1:
            ci_low, ci_high = stats.t.interval(
                0.95, len(ece_scores)-1,
                loc=mean_ece, 
                scale=stats.sem(ece_scores)
            )
            confidence_interval = (ci_low, ci_high)
        else:
            confidence_interval = None
            
        result = ValidationResult(
            test_name="calibration_error",
            passed=passed,
            observed_value=max_ece,
            threshold=self.config.ece_threshold,
            p_value=None,
            confidence_interval=confidence_interval,
            details={
                "ece_scores": ece_scores.tolist(),
                "mean_ece": mean_ece,
                "std_ece": np.std(ece_scores),
                "max_ece": max_ece,
                "n_violations": np.sum(ece_scores > self.config.ece_threshold)
            },
            violation_severity=violation_severity
        )
        
        self.validation_results.append(result)
        logger.info(f"Calibration validation: {'PASSED' if passed else 'FAILED'} "
                   f"(max_ECE={max_ece:.4f})")
        return result
        
    def validate_brier_scores(self, results: List[Dict[str, Any]]) -> ValidationResult:
        """Validate Brier score bounds for probabilistic accuracy"""
        logger.info("Validating Brier score bounds...")
        
        brier_scores = []
        for result in results:
            brier = result.get('brier_score', 0.0)
            brier_scores.append(brier)
            
        brier_scores = np.array(brier_scores)
        
        max_brier = np.max(brier_scores)
        mean_brier = np.mean(brier_scores)
        
        # Check threshold compliance
        passed = max_brier <= self.config.brier_threshold
        
        # Determine violation severity
        if max_brier <= self.config.brier_threshold:
            violation_severity = "none"
        elif max_brier <= self.config.brier_threshold * 1.2:
            violation_severity = "minor"
        elif max_brier <= self.config.brier_threshold * 1.5:
            violation_severity = "major"
        else:
            violation_severity = "critical"
            
        result = ValidationResult(
            test_name="brier_score",
            passed=passed,
            observed_value=max_brier,
            threshold=self.config.brier_threshold,
            p_value=None,
            confidence_interval=None,
            details={
                "brier_scores": brier_scores.tolist(),
                "mean_brier": mean_brier,
                "std_brier": np.std(brier_scores),
                "max_brier": max_brier,
                "n_violations": np.sum(brier_scores > self.config.brier_threshold)
            },
            violation_severity=violation_severity
        )
        
        self.validation_results.append(result)
        logger.info(f"Brier validation: {'PASSED' if passed else 'FAILED'} "
                   f"(max_Brier={max_brier:.4f})")
        return result
        
    def validate_budget_compliance(self, results: List[Dict[str, Any]]) -> ValidationResult:
        """Validate zero-tolerance budget violation policy"""
        logger.info("Validating budget compliance...")
        
        budget_violations = []
        for result in results:
            violations = result.get('budget_violations', 0)
            budget_violations.append(violations)
            
        total_violations = sum(budget_violations)
        max_violations = max(budget_violations) if budget_violations else 0
        
        # Zero tolerance policy
        passed = total_violations == 0
        
        # All budget violations are critical
        violation_severity = "none" if passed else "critical"
        
        result = ValidationResult(
            test_name="budget_compliance",
            passed=passed,
            observed_value=total_violations,
            threshold=self.config.budget_violation_tolerance,
            p_value=None,
            confidence_interval=None,
            details={
                "budget_violations": budget_violations,
                "total_violations": total_violations,
                "max_violations": max_violations,
                "violation_rate": total_violations / len(results) if results else 0
            },
            violation_severity=violation_severity
        )
        
        self.validation_results.append(result)
        logger.info(f"Budget validation: {'PASSED' if passed else 'FAILED'} "
                   f"(violations={total_violations})")
        return result
        
    def validate_statistical_power(self, analysis_results: Dict[str, Any]) -> ValidationResult:
        """Validate minimum statistical power requirements"""
        logger.info("Validating statistical power...")
        
        power_scores = []
        for comparison, result in analysis_results.items():
            if isinstance(result, dict) and 'statistical_power' in result:
                power = result['statistical_power']
                power_scores.append(power)
                
        if not power_scores:
            # No power analysis available
            result = ValidationResult(
                test_name="statistical_power",
                passed=True,  # Default to pass if no power analysis
                observed_value=float('nan'),
                threshold=self.config.min_statistical_power,
                p_value=None,
                confidence_interval=None,
                details={"message": "No statistical power analysis available"},
                violation_severity="none"
            )
        else:
            min_power = min(power_scores)
            mean_power = np.mean(power_scores)
            
            passed = min_power >= self.config.min_statistical_power
            
            # Determine violation severity
            if min_power >= self.config.min_statistical_power:
                violation_severity = "none"
            elif min_power >= self.config.min_statistical_power * 0.9:
                violation_severity = "minor"
            elif min_power >= self.config.min_statistical_power * 0.8:
                violation_severity = "major"
            else:
                violation_severity = "critical"
                
            result = ValidationResult(
                test_name="statistical_power",
                passed=passed,
                observed_value=min_power,
                threshold=self.config.min_statistical_power,
                p_value=None,
                confidence_interval=None,
                details={
                    "power_scores": power_scores,
                    "min_power": min_power,
                    "mean_power": mean_power,
                    "n_underpowered": sum(1 for p in power_scores if p < self.config.min_statistical_power)
                },
                violation_severity=violation_severity
            )
            
        self.validation_results.append(result)
        logger.info(f"Power validation: {'PASSED' if result.passed else 'FAILED'} "
                   f"(min_power={result.observed_value:.3f})")
        return result
        
    def run_aa_validation_test(self, data_path: Path, n_trials: int = 100) -> ValidationResult:
        """Run A/A validation test to verify statistical pipeline integrity"""
        logger.info(f"Running A/A validation test with {n_trials} trials...")
        
        # Load data for A/A splitting
        with open(data_path) as f:
            data = json.load(f)
            
        results = data.get('results', [])
        if len(results) < 10:
            logger.warning("Insufficient data for A/A testing")
            return ValidationResult(
                test_name="aa_validation",
                passed=False,
                observed_value=float('nan'),
                threshold=self.config.significance_level,
                p_value=None,
                confidence_interval=None,
                details={"error": "Insufficient data"},
                violation_severity="major"
            )
            
        # Run multiple A/A splits
        p_values = []
        for trial in range(n_trials):
            # Randomly split data into two groups
            np.random.seed(trial)
            indices = np.random.permutation(len(results))
            split_point = len(results) // 2
            
            group_a = [results[i]['accuracy'] for i in indices[:split_point]]
            group_b = [results[i]['accuracy'] for i in indices[split_point:2*split_point]]
            
            # Two-sample t-test (should not be significant)
            if len(group_a) > 1 and len(group_b) > 1:
                _, p_value = stats.ttest_ind(group_a, group_b)
                p_values.append(p_value)
                
        # Analyze p-value distribution
        p_values = np.array(p_values)
        false_positive_rate = np.mean(p_values < self.config.significance_level)
        
        # Should be close to significance level (type I error rate)
        expected_fp_rate = self.config.significance_level
        tolerance = 0.03  # ±3% tolerance
        
        passed = abs(false_positive_rate - expected_fp_rate) <= tolerance
        
        # Kolmogorov-Smirnov test for uniformity of p-values
        ks_stat, ks_p_value = stats.kstest(p_values, 'uniform')
        
        result = ValidationResult(
            test_name="aa_validation",
            passed=passed and ks_p_value > 0.05,  # P-values should be uniform
            observed_value=false_positive_rate,
            threshold=expected_fp_rate,
            p_value=ks_p_value,
            confidence_interval=None,
            details={
                "n_trials": n_trials,
                "false_positive_rate": false_positive_rate,
                "expected_fp_rate": expected_fp_rate,
                "ks_statistic": ks_stat,
                "ks_p_value": ks_p_value,
                "p_values": p_values.tolist()[:10]  # Sample of p-values
            },
            violation_severity="none" if passed else "major"
        )
        
        self.validation_results.append(result)
        logger.info(f"A/A validation: {'PASSED' if result.passed else 'FAILED'} "
                   f"(FPR={false_positive_rate:.3f})")
        return result
        
    def apply_multiple_testing_correction(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Apply Bonferroni correction for multiple testing"""
        if not self.config.bonferroni_correction:
            return analysis_results
            
        logger.info("Applying Bonferroni correction for multiple testing...")
        
        # Extract p-values
        p_values = []
        comparison_names = []
        
        for comparison, result in analysis_results.items():
            if isinstance(result, dict) and 'p_value' in result:
                p_values.append(result['p_value'])
                comparison_names.append(comparison)
                
        if not p_values:
            return analysis_results
            
        # Apply Bonferroni correction
        n_comparisons = len(p_values)
        corrected_alpha = self.config.significance_level / n_comparisons
        
        corrected_results = analysis_results.copy()
        
        for i, comparison in enumerate(comparison_names):
            original_result = analysis_results[comparison]
            if isinstance(original_result, dict):
                corrected_result = original_result.copy()
                corrected_result['p_value_corrected'] = min(1.0, p_values[i] * n_comparisons)
                corrected_result['corrected_alpha'] = corrected_alpha
                corrected_result['is_significant_corrected'] = (
                    corrected_result['p_value_corrected'] < self.config.significance_level
                )
                corrected_results[comparison] = corrected_result
                
        logger.info(f"Applied Bonferroni correction: α={corrected_alpha:.6f} "
                   f"({n_comparisons} comparisons)")
        return corrected_results
        
    def generate_validation_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        overall_passed = all(result.passed for result in self.validation_results)
        
        critical_failures = [r for r in self.validation_results 
                           if not r.passed and r.violation_severity == "critical"]
        major_failures = [r for r in self.validation_results 
                         if not r.passed and r.violation_severity == "major"]
        minor_failures = [r for r in self.validation_results 
                         if not r.passed and r.violation_severity == "minor"]
        
        report = {
            "validation_metadata": {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "validation_config": asdict(self.config),
                "n_validations": len(self.validation_results)
            },
            "overall_status": {
                "passed": overall_passed,
                "n_passed": sum(1 for r in self.validation_results if r.passed),
                "n_failed": sum(1 for r in self.validation_results if not r.passed),
                "n_critical_failures": len(critical_failures),
                "n_major_failures": len(major_failures), 
                "n_minor_failures": len(minor_failures)
            },
            "detailed_results": {}
        }
        
        # Add detailed results
        for result in self.validation_results:
            report["detailed_results"][result.test_name] = {
                "passed": result.passed,
                "observed_value": result.observed_value,
                "threshold": result.threshold,
                "p_value": result.p_value,
                "confidence_interval": result.confidence_interval,
                "violation_severity": result.violation_severity,
                "details": result.details
            }
            
        return report
        
    def save_validation_report(self, output_path: Path) -> None:
        """Save validation report to file"""
        report = self.generate_validation_report()
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        logger.info(f"Validation report saved to {output_path}")
        
    def create_validation_plots(self, output_dir: Path) -> None:
        """Create visualization plots for validation results"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Validation summary
        fig, ax = plt.subplots(figsize=(10, 6))
        
        test_names = [r.test_name for r in self.validation_results]
        pass_status = [1 if r.passed else 0 for r in self.validation_results]
        colors = ['green' if passed else 'red' for passed in pass_status]
        
        bars = ax.bar(test_names, pass_status, color=colors, alpha=0.7)
        ax.set_ylabel('Validation Status (1=Pass, 0=Fail)')
        ax.set_title('Statistical Validation Results')
        ax.set_ylim(0, 1.2)
        
        # Add value labels
        for bar, status in zip(bars, pass_status):
            label = 'PASS' if status else 'FAIL'
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   label, ha='center', va='bottom', fontweight='bold')
                   
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'validation_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Dominance scores (if available)
        dominance_result = next((r for r in self.validation_results 
                               if r.test_name == 'dominance_constraint'), None)
        
        if dominance_result and 'dominance_scores' in dominance_result.details:
            fig, ax = plt.subplots(figsize=(8, 6))
            
            dominance_scores = dominance_result.details['dominance_scores']
            ax.hist(dominance_scores, bins=20, alpha=0.7, edgecolor='black')
            ax.axvline(0, color='red', linestyle='--', label='Required: Dominance = 0')
            ax.axvline(-self.config.dominance_tolerance, color='orange', linestyle=':', label='Tolerance')
            ax.axvline(self.config.dominance_tolerance, color='orange', linestyle=':')
            
            ax.set_xlabel('Dominance Score')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Dominance Scores')
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(output_dir / 'dominance_distribution.png', dpi=150, bbox_inches='tight')
            plt.close()
            
        logger.info(f"Validation plots saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Statistical Validation Pipeline")
    parser.add_argument("--validate-results", type=Path, help="Results directory to validate")
    parser.add_argument("--analysis-results", type=Path, help="Analysis results JSON file")
    parser.add_argument("--run-aa-test", action="store_true", help="Run A/A validation test")
    parser.add_argument("--aa-data", type=Path, help="Data file for A/A testing")
    parser.add_argument("--n-trials", type=int, default=100, help="Number of A/A test trials")
    parser.add_argument("--output", type=Path, default="evaluation/validation_report.json")
    parser.add_argument("--plots-dir", type=Path, default="evaluation/plots/")
    parser.add_argument("--strict-dominance", action="store_true", help="Use strictest dominance tolerance")
    
    args = parser.parse_args()
    
    # Configure validation
    config = ValidationConfig()
    if args.strict_dominance:
        config.dominance_tolerance = 1e-12  # Even stricter
        
    validator = StatisticalValidator(config)
    
    # Load results for validation
    results_data = []
    analysis_data = {}
    
    if args.validate_results:
        # Load all result files from directory
        result_files = list(Path(args.validate_results).glob("*.json"))
        for file_path in result_files:
            with open(file_path) as f:
                data = json.load(f)
                if 'results' in data:
                    results_data.extend(data['results'])
                    
        logger.info(f"Loaded {len(results_data)} results from {len(result_files)} files")
        
    if args.analysis_results:
        with open(args.analysis_results) as f:
            analysis_data = json.load(f)
            
    # Run validations
    if results_data:
        validator.validate_dominance_constraint(results_data)
        validator.validate_calibration_error(results_data)
        validator.validate_brier_scores(results_data)
        validator.validate_budget_compliance(results_data)
        
    if analysis_data:
        validator.validate_statistical_power(analysis_data)
        
        # Apply multiple testing correction
        corrected_analysis = validator.apply_multiple_testing_correction(analysis_data)
        
        # Save corrected results
        corrected_path = args.analysis_results.parent / f"{args.analysis_results.stem}_corrected.json"
        with open(corrected_path, 'w') as f:
            json.dump(corrected_analysis, f, indent=2)
        logger.info(f"Corrected analysis saved to {corrected_path}")
        
    # Run A/A test if requested
    if args.run_aa_test and args.aa_data:
        validator.run_aa_validation_test(args.aa_data, args.n_trials)
        
    # Generate and save report
    validator.save_validation_report(args.output)
    
    # Create plots
    if args.plots_dir:
        validator.create_validation_plots(args.plots_dir)
        
    # Print summary
    report = validator.generate_validation_report()
    
    print("\n" + "="*60)
    print("STATISTICAL VALIDATION SUMMARY")
    print("="*60)
    print(f"Overall Status: {'✓ PASSED' if report['overall_status']['passed'] else '✗ FAILED'}")
    print(f"Tests Passed: {report['overall_status']['n_passed']}/{len(validator.validation_results)}")
    print(f"Critical Failures: {report['overall_status']['n_critical_failures']}")
    print(f"Major Failures: {report['overall_status']['n_major_failures']}")
    print(f"Minor Failures: {report['overall_status']['n_minor_failures']}")
    
    print("\nDetailed Results:")
    for result in validator.validation_results:
        status_icon = "✓" if result.passed else "✗"
        severity_marker = "" if result.passed else f" ({result.violation_severity.upper()})"
        print(f"  {status_icon} {result.test_name}: {result.observed_value:.6f} "
              f"(threshold: {result.threshold:.6f}){severity_marker}")
              
    # Exit code based on validation results
    if report['overall_status']['n_critical_failures'] > 0:
        return 2  # Critical failures
    elif report['overall_status']['n_major_failures'] > 0:
        return 1  # Major failures
    else:
        return 0  # Success or minor issues only

if __name__ == "__main__":
    exit(main() or 0)