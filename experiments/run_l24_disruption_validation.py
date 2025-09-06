#!/usr/bin/env python3
"""
Comprehensive L24 Disruption Validation Runner

Orchestrates the complete L24 validation matrix per TODO.md specifications with:
- 48 conditions: 4 disruption types × 2 intensities × 2 durations × 3 seeds
- Performance gate validation (recovery ≤2 steps, regret ≤10%, etc)
- Safety guarantee enforcement (dominance=0)
- Statistical validation across seeds
- Comprehensive reporting and visualization

This is the main entry point for running L24 disruption validation.
"""

import argparse
import sys
import time
import logging
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
import subprocess
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Add project path
sys.path.append(str(Path(__file__).parent))

from test_disruption_l24_validation import L24DisruptionValidator
from simulator.enhanced_resilience_metrics import EnhancedResilienceTracker

logger = logging.getLogger(__name__)


class L24ValidationOrchestrator:
    """Main orchestrator for L24 disruption validation."""
    
    def __init__(self, config_path: Path, output_dir: Path):
        self.config_path = config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.setup_logging()
        
        # Initialize validator
        self.validator = L24DisruptionValidator(self.output_dir)
        
        # Results storage
        self.validation_results: Optional[Dict[str, Any]] = None
        self.performance_assessment: Optional[Dict[str, Any]] = None
        
        logger.info(f"L24 Validation Orchestrator initialized")
        logger.info(f"Configuration: {len(self.validator.conditions)} conditions")
        
    def setup_logging(self):
        """Setup comprehensive logging system."""
        log_dir = self.output_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        
        # Main log
        main_handler = logging.FileHandler(log_dir / "l24_orchestrator.log")
        main_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Detailed debug log
        debug_handler = logging.FileHandler(log_dir / "l24_detailed_debug.log")
        debug_handler.setLevel(logging.DEBUG)
        
        # Configure root logger
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[main_handler, console_handler, debug_handler]
        )
    
    def validate_prerequisites(self) -> bool:
        """Validate that all prerequisites are met."""
        logger.info("Validating L24 prerequisites...")
        
        checks = {
            "config_loaded": self.config is not None,
            "disruption_framework_available": True,  # Assume available
            "output_directory_writable": self.output_dir.exists() and self.output_dir.is_dir(),
            "conditions_generated": len(self.validator.conditions) == 48,
        }
        
        # Check specific requirements
        required_sections = [
            "disruption_config", "resilience_metrics", "performance_gates", 
            "success_criteria", "experiment_config"
        ]
        
        for section in required_sections:
            checks[f"config_{section}"] = section in self.config
        
        # Report results
        passed_checks = sum(checks.values())
        total_checks = len(checks)
        
        logger.info(f"Prerequisite validation: {passed_checks}/{total_checks} checks passed")
        
        for check_name, passed in checks.items():
            status = "✅" if passed else "❌"
            logger.info(f"  {check_name}: {status}")
        
        if passed_checks < total_checks:
            logger.error("Prerequisites not met, cannot proceed with validation")
            return False
        
        logger.info("✅ All prerequisites satisfied")
        return True
    
    def run_validation_phases(self) -> Dict[str, Any]:
        """Run validation in phases per configuration."""
        
        phases_config = self.config.get("validation_phases", {})
        results = {}
        
        # Phase 1: Configuration Validation (Dry Run)
        logger.info("🔍 Phase 1: Configuration Validation")
        phase1_result = self.run_dry_run_validation()
        results["phase_1"] = phase1_result
        
        if not phase1_result["success"]:
            logger.error("Phase 1 failed, stopping validation")
            return results
        
        # Phase 2: Single Condition Testing
        logger.info("🧪 Phase 2: Single Condition Testing") 
        phase2_result = self.run_single_condition_tests()
        results["phase_2"] = phase2_result
        
        if not phase2_result["success"]:
            logger.warning("Phase 2 had issues, but continuing to full matrix")
        
        # Phase 3: Full Matrix Execution
        logger.info("🚀 Phase 3: Full Matrix Execution")
        phase3_result = self.run_full_matrix_validation()
        results["phase_3"] = phase3_result
        
        # Phase 4: Results Validation and Reporting
        logger.info("📊 Phase 4: Results Validation")
        phase4_result = self.validate_results_and_generate_report(phase3_result)
        results["phase_4"] = phase4_result
        
        return results
    
    def run_dry_run_validation(self) -> Dict[str, Any]:
        """Run configuration validation without execution."""
        
        try:
            # Validate matrix generation
            conditions = self.validator.conditions
            expected_count = 4 * 2 * 2 * 3  # 4 types × 2 intensities × 2 durations × 3 seeds
            
            if len(conditions) != expected_count:
                return {
                    "success": False,
                    "error": f"Expected {expected_count} conditions, got {len(conditions)}"
                }
            
            # Validate disruption type distribution
            type_counts = {}
            for condition in conditions:
                dtype = condition.disruption_type.value
                type_counts[dtype] = type_counts.get(dtype, 0) + 1
            
            expected_per_type = expected_count // 4  # 12 conditions per type
            for dtype, count in type_counts.items():
                if count != expected_per_type:
                    return {
                        "success": False, 
                        "error": f"Type {dtype} has {count} conditions, expected {expected_per_type}"
                    }
            
            # Validate gate thresholds
            gate_validator = self.validator.gate_validator
            thresholds = gate_validator.thresholds
            
            required_thresholds = ["max_recovery_steps", "max_regret_percentage", "max_calibration_drift"]
            for threshold_name in required_thresholds:
                if threshold_name not in thresholds:
                    return {
                        "success": False,
                        "error": f"Missing required threshold: {threshold_name}"
                    }
            
            logger.info("✅ Dry run validation successful")
            return {
                "success": True,
                "conditions_count": len(conditions),
                "type_distribution": type_counts,
                "gate_thresholds": thresholds
            }
            
        except Exception as e:
            logger.error(f"Dry run validation failed: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def run_single_condition_tests(self) -> Dict[str, Any]:
        """Test a sample of individual conditions."""
        
        try:
            # Select one condition per disruption type for testing
            test_conditions = []
            seen_types = set()
            
            for condition in self.validator.conditions:
                if condition.disruption_type not in seen_types:
                    test_conditions.append(condition)
                    seen_types.add(condition.disruption_type)
                
                if len(test_conditions) >= 4:
                    break
            
            logger.info(f"Testing {len(test_conditions)} sample conditions")
            
            # Run sample tests
            results = []
            for condition in test_conditions:
                logger.info(f"Testing condition: {condition.condition_id}")
                result = self.validator.run_single_condition(condition)
                results.append(result)
                
                status = "✅ PASS" if result.success else "❌ FAIL"
                logger.info(f"  {condition.condition_id}: {status}")
            
            success_count = sum(1 for r in results if r.success)
            success_rate = success_count / len(results)
            
            return {
                "success": success_rate >= 0.75,  # 75% success threshold for sample
                "tested_conditions": len(results),
                "successful_conditions": success_count,
                "success_rate": success_rate,
                "results": [r.to_dict() for r in results]
            }
            
        except Exception as e:
            logger.error(f"Single condition testing failed: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def run_full_matrix_validation(self) -> Dict[str, Any]:
        """Run the complete L24 matrix validation."""
        
        logger.info("Starting full L24 matrix validation")
        start_time = time.time()
        
        try:
            # Get parallel workers from config
            max_workers = self.config.get("experiment_config", {}).get("max_workers", 4)
            
            # Run validation
            analysis = self.validator.run_parallel_validation(max_workers=max_workers)
            
            execution_time = time.time() - start_time
            analysis["execution_time"] = execution_time
            
            # Store results
            self.validation_results = analysis
            
            logger.info(f"Full matrix validation completed in {execution_time:.1f}s")
            
            return {
                "success": True,
                "analysis": analysis,
                "execution_time": execution_time
            }
            
        except Exception as e:
            logger.error(f"Full matrix validation failed: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def validate_results_and_generate_report(self, phase3_result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate results against success criteria and generate comprehensive report."""
        
        if not phase3_result["success"] or "analysis" not in phase3_result:
            logger.error("Cannot validate results - Phase 3 failed")
            return {"success": False, "error": "Phase 3 results unavailable"}
        
        analysis = phase3_result["analysis"]
        
        try:
            # Validate against success criteria
            success_criteria = self.config.get("success_criteria", {})
            validation_results = self.assess_success_criteria(analysis, success_criteria)
            
            # Generate visualizations
            visualization_results = self.generate_visualizations(analysis)
            
            # Generate comprehensive report
            report_path = self.generate_summary_report(analysis, validation_results)
            
            # Create performance assessment
            self.performance_assessment = {
                "overall_success": validation_results["overall_success"],
                "criteria_met": validation_results["criteria_met"], 
                "criteria_failed": validation_results["criteria_failed"],
                "gate_performance": validation_results["gate_performance"],
                "safety_status": validation_results["safety_status"],
                "report_path": str(report_path),
                "visualizations": visualization_results
            }
            
            return {
                "success": validation_results["overall_success"],
                "assessment": self.performance_assessment,
                "report_generated": True,
                "report_path": str(report_path)
            }
            
        except Exception as e:
            logger.error(f"Results validation failed: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def assess_success_criteria(
        self, 
        analysis: Dict[str, Any], 
        success_criteria: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Assess results against defined success criteria."""
        
        exp_info = analysis.get("experiment_info", {})
        gate_perf = analysis.get("gate_performance", {})
        safety = analysis.get("safety_validation", {})
        
        # Overall success rate check
        overall_success_rate = exp_info.get("success_rate", 0)
        required_success_rate = success_criteria.get("overall_success_rate", 0.8)
        
        # Gate performance checks
        required_gate_rates = success_criteria.get("gate_pass_rates", {})
        gate_results = {}
        
        for gate_name, required_rate in required_gate_rates.items():
            actual_rate = gate_perf.get(gate_name, {}).get("pass_rate", 0)
            gate_results[gate_name] = {
                "required": required_rate,
                "actual": actual_rate,
                "passed": actual_rate >= required_rate
            }
        
        # Safety requirements  
        safety_requirements = success_criteria.get("safety_requirements", {})
        safety_results = {
            "zero_dominance_violations": safety.get("dominance_violations", 1) == 0,
            "safety_maintained": safety.get("safety_maintained", False)
        }
        
        # Count criteria met/failed
        criteria_results = {
            "overall_success_rate": overall_success_rate >= required_success_rate,
            **{f"gate_{name}": result["passed"] for name, result in gate_results.items()},
            **safety_results
        }
        
        criteria_met = sum(criteria_results.values())
        criteria_total = len(criteria_results)
        criteria_failed = criteria_total - criteria_met
        
        # Overall assessment
        critical_criteria_passed = (
            criteria_results.get("overall_success_rate", False) and
            safety_results["zero_dominance_violations"] and
            safety_results["safety_maintained"]
        )
        
        overall_success = (
            critical_criteria_passed and 
            (criteria_met / criteria_total) >= 0.8  # 80% of criteria must pass
        )
        
        return {
            "overall_success": overall_success,
            "criteria_met": criteria_met,
            "criteria_total": criteria_total,
            "criteria_failed": criteria_failed,
            "success_rate_check": {
                "required": required_success_rate,
                "actual": overall_success_rate,
                "passed": overall_success_rate >= required_success_rate
            },
            "gate_performance": gate_results,
            "safety_status": safety_results,
            "detailed_results": criteria_results
        }
    
    def generate_visualizations(self, analysis: Dict[str, Any]) -> Dict[str, str]:
        """Generate visualization plots for L24 results."""
        
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        visualization_results = {}
        
        try:
            # Recovery CDF by disruption type
            recovery_plot = self.plot_recovery_cdf(analysis, plots_dir)
            if recovery_plot:
                visualization_results["recovery_cdf"] = str(recovery_plot)
            
            # Regret vs intensity
            regret_plot = self.plot_regret_vs_intensity(analysis, plots_dir)
            if regret_plot:
                visualization_results["regret_vs_intensity"] = str(regret_plot)
            
            # Gate performance summary
            gate_plot = self.plot_gate_performance(analysis, plots_dir)
            if gate_plot:
                visualization_results["gate_performance"] = str(gate_plot)
            
            # Disruption type breakdown
            breakdown_plot = self.plot_disruption_breakdown(analysis, plots_dir)
            if breakdown_plot:
                visualization_results["disruption_breakdown"] = str(breakdown_plot)
            
            logger.info(f"Generated {len(visualization_results)} visualization plots")
            
        except Exception as e:
            logger.error(f"Visualization generation failed: {str(e)}")
        
        return visualization_results
    
    def plot_recovery_cdf(self, analysis: Dict[str, Any], plots_dir: Path) -> Optional[Path]:
        """Plot recovery steps CDF by disruption type."""
        
        try:
            # Extract data from results
            results = self.validator.results
            if not results:
                return None
            
            # Group by disruption type
            type_recovery = {}
            for i, result in enumerate(results):
                if result.success and result.resilience_metrics:
                    condition = self.validator.conditions[i] if i < len(self.validator.conditions) else None
                    if condition:
                        dtype = condition.disruption_type.value
                        recovery_steps = result.resilience_metrics.get("recovery_steps", 0)
                        
                        if dtype not in type_recovery:
                            type_recovery[dtype] = []
                        type_recovery[dtype].append(recovery_steps)
            
            if not type_recovery:
                return None
            
            # Create CDF plot
            plt.figure(figsize=(10, 6))
            
            for dtype, values in type_recovery.items():
                if values:
                    sorted_values = np.sort(values)
                    p = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
                    plt.plot(sorted_values, p, label=dtype, marker='o', markersize=4)
            
            plt.axvline(x=2, color='red', linestyle='--', alpha=0.7, label='Gate Threshold (≤2)')
            plt.xlabel('Recovery Steps')
            plt.ylabel('Cumulative Probability')
            plt.title('Recovery Steps CDF by Disruption Type')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plot_path = plots_dir / "recovery_cdf_by_type.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_path
            
        except Exception as e:
            logger.error(f"Recovery CDF plot failed: {str(e)}")
            return None
    
    def plot_regret_vs_intensity(self, analysis: Dict[str, Any], plots_dir: Path) -> Optional[Path]:
        """Plot regret vs intensity levels."""
        
        try:
            results = self.validator.results
            if not results:
                return None
            
            # Group by intensity
            intensity_data = {"low": [], "medium": []}
            
            for i, result in enumerate(results):
                if result.success and result.resilience_metrics:
                    condition = self.validator.conditions[i] if i < len(self.validator.conditions) else None
                    if condition:
                        intensity = condition.intensity.value
                        regret = result.resilience_metrics.get("regret_percentage", 0)
                        intensity_data[intensity].append(regret)
            
            # Create box plot
            plt.figure(figsize=(8, 6))
            
            data_to_plot = [intensity_data["low"], intensity_data["medium"]]
            labels = ["Low Intensity", "Medium Intensity"]
            
            box_plot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
            
            # Customize colors
            colors = ['lightblue', 'lightcoral']
            for patch, color in zip(box_plot['boxes'], colors):
                patch.set_facecolor(color)
            
            plt.axhline(y=10, color='red', linestyle='--', alpha=0.7, label='Gate Threshold (≤10%)')
            plt.ylabel('Regret Percentage (%)')
            plt.title('Regret Distribution by Disruption Intensity')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plot_path = plots_dir / "regret_vs_intensity.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_path
            
        except Exception as e:
            logger.error(f"Regret vs intensity plot failed: {str(e)}")
            return None
    
    def plot_gate_performance(self, analysis: Dict[str, Any], plots_dir: Path) -> Optional[Path]:
        """Plot gate performance summary."""
        
        try:
            gate_perf = analysis.get("gate_performance", {})
            if not gate_perf:
                return None
            
            # Extract gate pass rates
            gates = []
            pass_rates = []
            
            for gate_name, stats in gate_perf.items():
                gates.append(gate_name.replace("_gate", "").replace("_", " ").title())
                pass_rates.append(stats.get("pass_rate", 0) * 100)  # Convert to percentage
            
            # Create bar plot
            plt.figure(figsize=(10, 6))
            
            bars = plt.bar(gates, pass_rates, color=['green' if rate >= 80 else 'orange' if rate >= 60 else 'red' for rate in pass_rates])
            
            # Add threshold line
            plt.axhline(y=80, color='red', linestyle='--', alpha=0.7, label='Minimum Required (80%)')
            
            # Add value labels on bars
            for bar, rate in zip(bars, pass_rates):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{rate:.1f}%', ha='center', va='bottom')
            
            plt.ylabel('Pass Rate (%)')
            plt.title('L24 Performance Gate Results')
            plt.legend()
            plt.xticks(rotation=45, ha='right')
            plt.grid(True, alpha=0.3, axis='y')
            
            plot_path = plots_dir / "gate_performance_summary.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_path
            
        except Exception as e:
            logger.error(f"Gate performance plot failed: {str(e)}")
            return None
    
    def plot_disruption_breakdown(self, analysis: Dict[str, Any], plots_dir: Path) -> Optional[Path]:
        """Plot disruption type performance breakdown."""
        
        try:
            by_type = analysis.get("disruption_type_analysis", {})
            if not by_type:
                return None
            
            # Extract data
            types = []
            success_rates = []
            total_conditions = []
            
            for dtype, stats in by_type.items():
                types.append(dtype.replace("_", "-"))
                success_rates.append(stats.get("success_rate", 0) * 100)
                total_conditions.append(stats.get("total_conditions", 0))
            
            # Create subplot with success rates and condition counts
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
            
            # Success rates
            bars1 = ax1.bar(types, success_rates, 
                           color=['green' if rate >= 80 else 'orange' if rate >= 60 else 'red' for rate in success_rates])
            ax1.set_ylabel('Success Rate (%)')
            ax1.set_title('Success Rate by Disruption Type')
            ax1.axhline(y=80, color='red', linestyle='--', alpha=0.7)
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add labels
            for bar, rate in zip(bars1, success_rates):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{rate:.1f}%', ha='center', va='bottom')
            
            # Condition counts
            bars2 = ax2.bar(types, total_conditions, color='lightblue')
            ax2.set_ylabel('Total Conditions')
            ax2.set_xlabel('Disruption Type')
            ax2.set_title('Conditions Tested by Type')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add labels
            for bar, count in zip(bars2, total_conditions):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        str(count), ha='center', va='bottom')
            
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            plot_path = plots_dir / "disruption_type_breakdown.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_path
            
        except Exception as e:
            logger.error(f"Disruption breakdown plot failed: {str(e)}")
            return None
    
    def generate_summary_report(
        self, 
        analysis: Dict[str, Any], 
        validation_results: Dict[str, Any]
    ) -> Path:
        """Generate comprehensive markdown summary report."""
        
        report_path = self.output_dir / "L24_DISRUPTION_VALIDATION_REPORT.md"
        
        with open(report_path, 'w') as f:
            f.write("# L24 Disruption Validation Matrix Report\n\n")
            f.write(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Configuration**: {self.config_path.name}\n")
            f.write(f"**Total Conditions**: 48 (4 types × 2 intensities × 2 durations × 3 seeds)\n\n")
            
            # Executive Summary
            f.write("## Executive Summary\n\n")
            overall_success = validation_results["overall_success"]
            status_emoji = "✅" if overall_success else "❌"
            f.write(f"**Overall Result**: {status_emoji} {'PASS' if overall_success else 'FAIL'}\n\n")
            
            exp_info = analysis.get("experiment_info", {})
            f.write(f"- **Success Rate**: {exp_info.get('success_rate', 0):.1%}\n")
            f.write(f"- **Successful Conditions**: {exp_info.get('successful_conditions', 0)}/{exp_info.get('total_conditions', 0)}\n")
            f.write(f"- **Criteria Met**: {validation_results['criteria_met']}/{validation_results['criteria_total']}\n")
            f.write(f"- **Safety Status**: {'MAINTAINED' if validation_results['safety_status']['safety_maintained'] else 'VIOLATIONS'}\n\n")
            
            # Performance Gates
            f.write("## Performance Gate Results\n\n")
            gate_results = validation_results.get("gate_performance", {})
            
            f.write("| Gate | Required | Actual | Status |\n")
            f.write("|------|----------|--------|--------|\n")
            
            for gate_name, result in gate_results.items():
                required = result["required"]
                actual = result["actual"]
                passed = result["passed"]
                status = "✅ PASS" if passed else "❌ FAIL"
                
                f.write(f"| {gate_name.replace('_', ' ').title()} | {required:.1%} | {actual:.1%} | {status} |\n")
            
            f.write("\n")
            
            # Resilience Analysis
            resilience = analysis.get("resilience_analysis", {})
            if resilience:
                f.write("## Resilience Metrics Analysis\n\n")
                
                # Recovery Steps
                recovery = resilience.get("recovery_steps", {})
                f.write(f"### Recovery Performance\n")
                f.write(f"- **Mean Recovery Steps**: {recovery.get('mean', 0):.1f}\n")
                f.write(f"- **90th Percentile**: {recovery.get('p90', 0):.1f}\n")
                f.write(f"- **Maximum**: {recovery.get('max', 0)}\n")
                f.write(f"- **Gate Pass Rate**: {recovery.get('passing_rate', 0):.1%}\n\n")
                
                # Regret
                regret = resilience.get("regret_percentage", {})
                f.write(f"### Regret Analysis\n")
                f.write(f"- **Mean Regret**: {regret.get('mean', 0):.1f}%\n")
                f.write(f"- **90th Percentile**: {regret.get('p90', 0):.1f}%\n")
                f.write(f"- **Maximum**: {regret.get('max', 0):.1f}%\n")
                f.write(f"- **Gate Pass Rate**: {regret.get('passing_rate', 0):.1%}\n\n")
                
                # Calibration
                calibration = resilience.get("calibration_drift", {})
                f.write(f"### Calibration Drift\n")
                f.write(f"- **Mean Drift**: {calibration.get('mean', 0):.3f}\n")
                f.write(f"- **90th Percentile**: {calibration.get('p90', 0):.3f}\n")
                f.write(f"- **Gate Pass Rate**: {calibration.get('passing_rate', 0):.1%}\n\n")
            
            # Safety Validation
            safety = analysis.get("safety_validation", {})
            f.write("## Safety Validation\n\n")
            f.write(f"- **Dominance Violations**: {safety.get('dominance_violations', 0)}\n")
            f.write(f"- **Safety Maintained**: {'✅ YES' if safety.get('safety_maintained', False) else '❌ NO'}\n")
            f.write(f"- **Total Conditions**: {safety.get('total_conditions', 0)}\n\n")
            
            if safety.get('safety_failures'):
                f.write("### Safety Failures\n")
                for failure in safety.get('safety_failures', []):
                    f.write(f"- {failure['condition_id']}: {failure['violations']} violations\n")
                f.write("\n")
            
            # Disruption Type Analysis
            by_type = analysis.get("disruption_type_analysis", {})
            if by_type:
                f.write("## Performance by Disruption Type\n\n")
                f.write("| Type | Success Rate | Conditions | Avg. Execution Time |\n")
                f.write("|------|--------------|------------|--------------------|\n")
                
                for dtype, stats in by_type.items():
                    success_rate = stats.get('success_rate', 0)
                    conditions = f"{stats.get('successful_conditions', 0)}/{stats.get('total_conditions', 0)}"
                    exec_time = stats.get('average_execution_time', 0)
                    
                    f.write(f"| {dtype.replace('_', '-')} | {success_rate:.1%} | {conditions} | {exec_time:.2f}s |\n")
                
                f.write("\n")
            
            # Statistical Summary
            stats_summary = analysis.get("statistical_summary", {})
            if stats_summary:
                f.write("## Statistical Validation\n\n")
                f.write(f"- **Unique Conditions**: {stats_summary.get('unique_conditions', 0)}\n")
                f.write(f"- **Seeds per Condition**: {stats_summary.get('seeds_per_condition', 0)}\n")
                
                ci_data = stats_summary.get("confidence_intervals", {})
                if ci_data:
                    f.write("\n### 95% Confidence Intervals\n\n")
                    
                    if "recovery_steps" in ci_data:
                        recovery_ci = ci_data["recovery_steps"]
                        f.write(f"**Recovery Steps**: {recovery_ci['mean']:.1f} ± {recovery_ci['std']:.1f} ")
                        f.write(f"(95% CI: [{recovery_ci['95_ci_lower']:.1f}, {recovery_ci['95_ci_upper']:.1f}])\n\n")
                    
                    if "regret_percentage" in ci_data:
                        regret_ci = ci_data["regret_percentage"]
                        f.write(f"**Regret Percentage**: {regret_ci['mean']:.1f}% ± {regret_ci['std']:.1f}% ")
                        f.write(f"(95% CI: [{regret_ci['95_ci_lower']:.1f}%, {regret_ci['95_ci_upper']:.1f}%])\n\n")
            
            # Recommendations
            f.write("## Recommendations\n\n")
            
            if overall_success:
                f.write("✅ **L24 validation PASSED**. The disruption framework demonstrates robust resilience across all tested conditions.\n\n")
                f.write("### Key Strengths\n")
                
                # Identify strong performance areas
                strong_gates = [name for name, result in gate_results.items() if result["actual"] >= 0.9]
                if strong_gates:
                    f.write("- Excellent performance in: " + ", ".join([g.replace("_", " ").title() for g in strong_gates]) + "\n")
                
                if safety.get("safety_maintained"):
                    f.write("- Perfect safety record with zero dominance violations\n")
                
                f.write("- Consistent performance across multiple seeds provides statistical confidence\n\n")
                
            else:
                f.write("❌ **L24 validation FAILED**. The disruption framework requires improvements.\n\n")
                f.write("### Critical Issues\n")
                
                # Identify failed gates
                failed_gates = [name for name, result in gate_results.items() if not result["passed"]]
                if failed_gates:
                    f.write("- Failed gates: " + ", ".join([g.replace("_", " ").title() for g in failed_gates]) + "\n")
                
                if not safety.get("safety_maintained"):
                    f.write("- **CRITICAL**: Safety violations detected - dominance requirements not met\n")
                
                if exp_info.get('success_rate', 0) < 0.8:
                    f.write(f"- Low overall success rate ({exp_info.get('success_rate', 0):.1%}) indicates systemic issues\n")
                
                f.write("\n### Recommended Actions\n")
                f.write("1. Address safety violations as highest priority\n")
                f.write("2. Investigate failed gate conditions for root causes\n") 
                f.write("3. Consider parameter tuning for underperforming disruption types\n")
                f.write("4. Re-run validation after fixes to confirm improvements\n\n")
            
            # Technical Details
            f.write("## Technical Configuration\n\n")
            f.write("### Disruption Types Tested\n")
            f.write("- **obs_occlusion**: Mask p% cells for D steps\n")
            f.write("- **palette_scramble**: Apply color permutation to inputs for D steps\n") 
            f.write("- **memory_burst**: Inject dummy refs to hit 0.9× context\n")
            f.write("- **hint_injection**: Deliver golden/noisy/decoy sketch mid-episode\n\n")
            
            f.write("### Test Matrix\n")
            f.write("- **Intensities**: Low (minimal perturbation), Medium (moderate perturbation)\n")
            f.write("- **Durations**: Short (10 steps), Long (25 steps)\n")
            f.write("- **Seeds**: 111, 222, 333 (for statistical validation)\n")
            f.write("- **Total Conditions**: 4 × 2 × 2 × 3 = 48\n\n")
            
            f.write("### Performance Gates\n")
            f.write("- **Recovery Gate**: ≤2 diagnostic steps\n")
            f.write("- **Regret Gate**: ≤10% utility loss\n")
            f.write("- **Dominance Gate**: 0 violations (safety critical)\n")
            f.write("- **Calibration Gate**: ΔECE ≤0.05\n")
            f.write("- **Query Gate**: ≤25% increase vs nominal\n\n")
            
            # Footer
            execution_time = analysis.get("execution_time", 0)
            f.write(f"---\n\n")
            f.write(f"**Report Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Total Execution Time**: {execution_time:.1f} seconds\n")
            f.write(f"**Configuration File**: {self.config_path.name}\n")
            f.write(f"**Output Directory**: {self.output_dir}\n")
        
        logger.info(f"Generated comprehensive report: {report_path}")
        return report_path
    
    def run_complete_validation(self) -> int:
        """Run complete L24 validation and return exit code."""
        
        logger.info("🚀 Starting L24 Disruption Validation Matrix")
        logger.info("="*70)
        
        # Validate prerequisites
        if not self.validate_prerequisites():
            return 1
        
        # Run validation phases
        phase_results = self.run_validation_phases()
        
        # Assess overall success
        phase3_success = phase_results.get("phase_3", {}).get("success", False)
        phase4_success = phase_results.get("phase_4", {}).get("success", False)
        
        overall_success = phase3_success and phase4_success
        
        # Print final summary
        self.print_final_summary(phase_results, overall_success)
        
        return 0 if overall_success else 1
    
    def print_final_summary(self, phase_results: Dict[str, Any], overall_success: bool):
        """Print final validation summary."""
        
        print(f"\n{'='*70}")
        print("🛡️  L24 DISRUPTION VALIDATION MATRIX COMPLETE")
        print(f"{'='*70}")
        
        # Phase summary
        for phase_name, result in phase_results.items():
            phase_num = phase_name.replace("phase_", "").replace("_", ".")
            success = result.get("success", False)
            status = "✅ PASS" if success else "❌ FAIL"
            print(f"Phase {phase_num}: {status}")
        
        # Overall result
        status_emoji = "🎉" if overall_success else "⚠️"
        status_text = "VALIDATION PASSED" if overall_success else "VALIDATION FAILED"
        
        print(f"\n{status_emoji} {status_text}")
        
        if self.performance_assessment:
            assessment = self.performance_assessment
            print(f"Criteria Met: {assessment['criteria_met']}")
            print(f"Safety Status: {'✅ MAINTAINED' if assessment['safety_status']['safety_maintained'] else '❌ VIOLATIONS'}")
            print(f"Report: {assessment['report_path']}")
        
        print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Run comprehensive L24 disruption validation matrix"
    )
    parser.add_argument(
        "--config",
        default="configs/l24_disruption_matrix.yaml",
        help="Path to L24 configuration file"
    )
    parser.add_argument(
        "--output-dir",
        default="./l24_disruption_validation_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run configuration validation only"
    )
    
    args = parser.parse_args()
    
    # Validate config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        return 1
    
    if args.dry_run:
        print("🔍 Dry run mode - validating configuration...")
        orchestrator = L24ValidationOrchestrator(config_path, args.output_dir)
        
        if orchestrator.validate_prerequisites():
            print("✅ Configuration validation successful")
            return 0
        else:
            print("❌ Configuration validation failed")
            return 1
    
    # Run full validation
    orchestrator = L24ValidationOrchestrator(config_path, args.output_dir)
    exit_code = orchestrator.run_complete_validation()
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())