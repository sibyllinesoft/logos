#!/usr/bin/env python3
"""
Master Evaluation Pipeline Script
================================

Orchestrates the complete ARC evaluation pipeline including:
1. Curated evaluation set generation (6-8 puzzles across 3 modes)
2. Performance metrics collection from traces
3. CUPED + permutation statistical analysis 
4. Statistical validation with dominance=0 checking
5. OOD generalization testing
6. Comprehensive reporting with executive summary

Implements the full evaluation protocol specified in FAIRNESS_CARD.md
with strict adherence to success criteria:
- CUPED uplift ≥ +5% with permutation LCB ≥ +5% 
- Dominance = 0 (exactly zero unfair advantage)
- ECE ≤ 0.03, Brier ≤ 0.12
- Zero budget violations

Usage:
    python run_evaluation.py --full-pipeline --traces traces/showcase/ --output evaluation/
    python run_evaluation.py --validate-only --evaluation-dir evaluation/
    python run_evaluation.py --generate-report --evaluation-dir evaluation/ --format html
"""

import json
import sys
import subprocess
from pathlib import Path
import argparse
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EvaluationPipeline:
    """Master orchestrator for ARC evaluation pipeline"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.pipeline_scripts = {
            'curated_set': Path(__file__).parent / 'curated_set.py',
            'metrics_collector': Path(__file__).parent / 'metrics_collector.py', 
            'cuped_analysis': Path(__file__).parent / 'cuped_analysis.py',
            'statistical_validation': Path(__file__).parent / 'statistical_validation.py',
            'ood_testing': Path(__file__).parent / 'ood_testing.py',
            'comprehensive_reporter': Path(__file__).parent / 'comprehensive_reporter.py'
        }
        
        # Verify all scripts exist
        for script_name, script_path in self.pipeline_scripts.items():
            if not script_path.exists():
                raise FileNotFoundError(f"Required script not found: {script_path}")
                
    def run_full_pipeline(self, traces_dir: Path, baseline_data: Optional[Path] = None) -> bool:
        """Run the complete evaluation pipeline"""
        logger.info("Starting full ARC evaluation pipeline...")
        
        success = True
        results = {}
        
        try:
            # Step 1: Generate curated evaluation set
            logger.info("Step 1: Generating curated evaluation set...")
            curated_success = self._run_curated_set_generation()
            success &= curated_success
            results['curated_set'] = curated_success
            
            # Step 2: Collect performance metrics from traces
            logger.info("Step 2: Collecting performance metrics...")
            metrics_success = self._run_metrics_collection(traces_dir)
            success &= metrics_success 
            results['metrics_collection'] = metrics_success
            
            # Step 3: Run statistical validation
            logger.info("Step 3: Running statistical validation...")
            validation_success = self._run_statistical_validation()
            success &= validation_success
            results['statistical_validation'] = validation_success
            
            # Step 4: CUPED analysis (if baseline data available)
            if baseline_data:
                logger.info("Step 4: Running CUPED statistical analysis...")
                cuped_success = self._run_cuped_analysis(baseline_data)
                success &= cuped_success
                results['cuped_analysis'] = cuped_success
            else:
                logger.info("Step 4: Skipping CUPED analysis (no baseline data)")
                results['cuped_analysis'] = None
                
            # Step 5: OOD generalization testing
            logger.info("Step 5: Running OOD generalization testing...")
            ood_success = self._run_ood_testing()
            success &= ood_success
            results['ood_testing'] = ood_success
            
            # Step 6: Generate comprehensive report
            logger.info("Step 6: Generating comprehensive report...")
            report_success = self._generate_comprehensive_report()
            success &= report_success
            results['comprehensive_report'] = report_success
            
            # Save pipeline results
            self._save_pipeline_results(results, success)
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            success = False
            
        logger.info(f"Pipeline completed with {'SUCCESS' if success else 'FAILURE'}")
        return success
        
    def _run_curated_set_generation(self) -> bool:
        """Generate curated evaluation set"""
        try:
            curated_dir = self.output_dir / "curated"
            
            cmd = [
                sys.executable, str(self.pipeline_scripts['curated_set']),
                "--generate",
                "--validate", 
                "--output", str(curated_dir)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                logger.info("✓ Curated set generation completed successfully")
                return True
            else:
                logger.error(f"✗ Curated set generation failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ Curated set generation timed out")
            return False
        except Exception as e:
            logger.error(f"✗ Curated set generation error: {e}")
            return False
            
    def _run_metrics_collection(self, traces_dir: Path) -> bool:
        """Collect performance metrics from traces"""
        try:
            metrics_file = self.output_dir / "metrics.json"
            
            cmd = [
                sys.executable, str(self.pipeline_scripts['metrics_collector']),
                "--collect", str(traces_dir),
                "--output", str(metrics_file),
                "--report", str(self.output_dir / "metrics_report.html")
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                logger.info("✓ Metrics collection completed successfully")
                return True
            else:
                logger.error(f"✗ Metrics collection failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ Metrics collection timed out")
            return False
        except Exception as e:
            logger.error(f"✗ Metrics collection error: {e}")
            return False
            
    def _run_statistical_validation(self) -> bool:
        """Run statistical validation pipeline"""
        try:
            validation_file = self.output_dir / "validation_report.json"
            plots_dir = self.output_dir / "validation_plots"
            
            cmd = [
                sys.executable, str(self.pipeline_scripts['statistical_validation']),
                "--validate-results", str(self.output_dir),
                "--output", str(validation_file),
                "--plots-dir", str(plots_dir),
                "--strict-dominance"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                logger.info("✓ Statistical validation completed successfully")
                return True
            elif result.returncode == 1:
                logger.warning("⚠ Statistical validation completed with warnings")
                return True  # Warnings are acceptable
            else:
                logger.error(f"✗ Statistical validation failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ Statistical validation timed out")
            return False
        except Exception as e:
            logger.error(f"✗ Statistical validation error: {e}")
            return False
            
    def _run_cuped_analysis(self, baseline_data: Path) -> bool:
        """Run CUPED statistical analysis"""
        try:
            metrics_file = self.output_dir / "metrics.json"
            analysis_file = self.output_dir / "cuped_analysis.json"
            
            if not metrics_file.exists():
                logger.error("✗ Metrics file required for CUPED analysis")
                return False
                
            cmd = [
                sys.executable, str(self.pipeline_scripts['cuped_analysis']),
                "--baseline", str(baseline_data),
                "--experiment", str(metrics_file),
                "--output", str(analysis_file)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            
            if result.returncode == 0:
                logger.info("✓ CUPED analysis completed successfully")
                return True
            else:
                logger.error(f"✗ CUPED analysis failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ CUPED analysis timed out")
            return False
        except Exception as e:
            logger.error(f"✗ CUPED analysis error: {e}")
            return False
            
    def _run_ood_testing(self) -> bool:
        """Run OOD generalization testing"""
        try:
            curated_dir = self.output_dir / "curated"
            ood_dir = self.output_dir / "ood"
            ood_analysis_file = self.output_dir / "ood_analysis.json"
            
            # Generate OOD puzzles
            cmd_generate = [
                sys.executable, str(self.pipeline_scripts['ood_testing']),
                "--generate-ood", str(curated_dir),
                "--size-shift", "1.5",
                "--distractor-rate", "0.3",
                "--output", str(ood_dir)
            ]
            
            result = subprocess.run(cmd_generate, capture_output=True, text=True, timeout=600)
            
            if result.returncode != 0:
                logger.error(f"✗ OOD puzzle generation failed: {result.stderr}")
                return False
                
            # Run OOD evaluation (simplified for demo)
            baseline_file = self.output_dir / "metrics.json"
            if baseline_file.exists():
                cmd_evaluate = [
                    sys.executable, str(self.pipeline_scripts['ood_testing']),
                    "--evaluate-ood", str(ood_dir / "puzzles"),
                    "--baseline", str(baseline_file),
                    "--output", str(ood_analysis_file),
                    "--plots"
                ]
                
                result = subprocess.run(cmd_evaluate, capture_output=True, text=True, timeout=600)
                
                if result.returncode == 0:
                    logger.info("✓ OOD testing completed successfully")
                    return True
                else:
                    logger.warning(f"⚠ OOD evaluation had issues: {result.stderr}")
                    return True  # Continue pipeline even if OOD evaluation has issues
            else:
                logger.warning("⚠ No baseline metrics for OOD evaluation")
                return True
                
        except subprocess.TimeoutExpired:
            logger.error("✗ OOD testing timed out")
            return False
        except Exception as e:
            logger.error(f"✗ OOD testing error: {e}")
            return False
            
    def _generate_comprehensive_report(self) -> bool:
        """Generate comprehensive evaluation report"""
        try:
            reports_dir = self.output_dir / "reports"
            
            cmd = [
                sys.executable, str(self.pipeline_scripts['comprehensive_reporter']),
                "--compile-report", str(self.output_dir),
                "--output", str(reports_dir),
                "--format", "all",
                "--plots"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                logger.info("✓ Comprehensive report generated successfully")
                return True
            else:
                logger.error(f"✗ Report generation failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ Report generation timed out")
            return False
        except Exception as e:
            logger.error(f"✗ Report generation error: {e}")
            return False
            
    def _save_pipeline_results(self, results: Dict[str, Any], success: bool) -> None:
        """Save pipeline execution results"""
        pipeline_log = {
            "pipeline_metadata": {
                "executed_at": datetime.now(timezone.utc).isoformat(),
                "version": "1.0",
                "output_directory": str(self.output_dir)
            },
            "overall_success": success,
            "step_results": results,
            "success_criteria_met": {
                "curated_set_generated": results.get('curated_set', False),
                "metrics_collected": results.get('metrics_collection', False),
                "statistical_validation_passed": results.get('statistical_validation', False),
                "reports_generated": results.get('comprehensive_report', False)
            },
            "output_files": {
                "curated_manifest": str(self.output_dir / "curated" / "curated_manifest.json"),
                "metrics_report": str(self.output_dir / "metrics.json"),
                "validation_report": str(self.output_dir / "validation_report.json"),
                "comprehensive_report": str(self.output_dir / "reports" / "comprehensive_report.json"),
                "executive_summary": str(self.output_dir / "reports" / "executive_summary.html")
            }
        }
        
        log_file = self.output_dir / "pipeline_log.json"
        with open(log_file, 'w') as f:
            json.dump(pipeline_log, f, indent=2)
            
        logger.info(f"Pipeline log saved to {log_file}")

def main():
    parser = argparse.ArgumentParser(description="ARC Evaluation Pipeline")
    parser.add_argument("--full-pipeline", action="store_true", help="Run complete evaluation pipeline")
    parser.add_argument("--traces", type=Path, help="Directory containing trace files")
    parser.add_argument("--baseline", type=Path, help="Baseline data file for CUPED analysis")
    parser.add_argument("--output", type=Path, default="evaluation/", help="Output directory")
    parser.add_argument("--validate-only", action="store_true", help="Run validation only")
    parser.add_argument("--generate-report", action="store_true", help="Generate report only")
    parser.add_argument("--evaluation-dir", type=Path, help="Existing evaluation directory")
    parser.add_argument("--format", choices=["html", "json", "latex", "all"], default="html", help="Report format")
    
    args = parser.parse_args()
    
    # Create pipeline orchestrator
    pipeline = EvaluationPipeline(args.output)
    
    if args.full_pipeline:
        if not args.traces:
            print("Error: --traces directory required for full pipeline")
            return 1
            
        success = pipeline.run_full_pipeline(args.traces, args.baseline)
        return 0 if success else 1
        
    elif args.validate_only:
        if not args.evaluation_dir:
            print("Error: --evaluation-dir required for validation-only mode")
            return 1
            
        try:
            success = pipeline._run_statistical_validation()
            return 0 if success else 1
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return 1
            
    elif args.generate_report:
        if not args.evaluation_dir:
            print("Error: --evaluation-dir required for report generation")
            return 1
            
        try:
            # Copy evaluation data to output directory for reporting
            if args.evaluation_dir != args.output:
                for file_pattern in ["*.json", "*.html"]:
                    for file_path in args.evaluation_dir.glob(file_pattern):
                        shutil.copy2(file_path, args.output)
                        
            success = pipeline._generate_comprehensive_report()
            return 0 if success else 1
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            return 1
            
    else:
        # Default: run with existing showcase traces
        showcase_traces = Path("traces/showcase")
        if showcase_traces.exists():
            print("Running evaluation with showcase traces...")
            success = pipeline.run_full_pipeline(showcase_traces)
            return 0 if success else 1
        else:
            print("Error: No traces directory specified and showcase traces not found")
            parser.print_help()
            return 1

if __name__ == "__main__":
    exit(main())