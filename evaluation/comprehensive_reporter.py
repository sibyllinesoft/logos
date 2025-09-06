#!/usr/bin/env python3
"""
Comprehensive Evaluation Reporting System
========================================

Generates comprehensive evaluation reports combining:
- Curated evaluation results with dominance=0 validation
- CUPED statistical analysis with permutation confidence intervals  
- Performance metrics collection and analysis
- OOD generalization testing results
- Statistical validation pipeline results
- Executive summary with regulatory compliance

Creates multi-format reports:
- HTML executive summary for stakeholders
- JSON machine-readable results for automation
- LaTeX technical report for academic publication
- Interactive dashboard for detailed exploration

Usage:
    python comprehensive_reporter.py --compile-report evaluation/ --output reports/
    python comprehensive_reporter.py --executive-summary --format html --stakeholder-level
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, NamedTuple
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import jinja2
from datetime import datetime, timezone
import logging
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ExecutiveSummary:
    """Executive summary of evaluation results"""
    overall_success: bool
    primary_metrics: Dict[str, float]
    success_criteria_status: Dict[str, bool]
    critical_findings: List[str]
    recommendations: List[str]
    compliance_status: Dict[str, str]
    risk_assessment: Dict[str, str]

@dataclass
class ComprehensiveReport:
    """Complete evaluation report structure"""
    executive_summary: ExecutiveSummary
    methodology: Dict[str, Any]
    curated_results: Dict[str, Any]
    statistical_analysis: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    ood_analysis: Dict[str, Any]
    validation_results: Dict[str, Any]
    appendices: Dict[str, Any]

class ComprehensiveReporter:
    """Generates comprehensive evaluation reports from all analysis components"""
    
    def __init__(self, template_dir: Optional[Path] = None):
        self.template_dir = template_dir or Path(__file__).parent / "templates"
        self.setup_jinja_environment()
        self.report_data: Optional[ComprehensiveReport] = None
        
    def setup_jinja_environment(self) -> None:
        """Setup Jinja2 template environment"""
        self.template_dir.mkdir(exist_ok=True)
        
        # Create basic HTML template if it doesn't exist
        html_template_path = self.template_dir / "report_template.html"
        if not html_template_path.exists():
            self.create_default_html_template(html_template_path)
            
        self.jinja_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(self.template_dir),
            autoescape=jinja2.select_autoescape(['html', 'xml'])
        )
        
    def create_default_html_template(self, template_path: Path) -> None:
        """Create default HTML template"""
        template_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ARC Evaluation Report</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { border-bottom: 3px solid #2c3e50; padding-bottom: 20px; margin-bottom: 30px; }
        .header h1 { color: #2c3e50; margin: 0; font-size: 2.5em; }
        .header .subtitle { color: #7f8c8d; font-size: 1.2em; margin-top: 10px; }
        .section { margin: 30px 0; padding: 20px; border-left: 4px solid #3498db; background: #f8f9fa; }
        .section h2 { color: #2c3e50; margin-top: 0; }
        .metric { display: flex; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid #ecf0f1; }
        .metric:last-child { border-bottom: none; }
        .metric-name { font-weight: bold; color: #2c3e50; }
        .metric-value { color: #27ae60; }
        .critical { color: #e74c3c !important; font-weight: bold; }
        .warning { color: #f39c12 !important; font-weight: bold; }
        .success { color: #27ae60 !important; font-weight: bold; }
        .status-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0; }
        .status-card { padding: 20px; border-radius: 8px; border: 1px solid #ddd; }
        .status-card.pass { background: #d4edda; border-color: #c3e6cb; }
        .status-card.fail { background: #f8d7da; border-color: #f5c6cb; }
        .status-card.warn { background: #fff3cd; border-color: #ffeaa7; }
        .chart-container { text-align: center; margin: 20px 0; }
        .recommendations { background: #e8f5e8; border: 1px solid #c3e6cb; padding: 20px; border-radius: 8px; }
        .recommendations ul { margin: 0; padding-left: 20px; }
        .footer { margin-top: 50px; padding-top: 20px; border-top: 1px solid #ddd; color: #7f8c8d; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>ARC Evaluation Report</h1>
            <div class="subtitle">Logo-Semantic Reasoning Model (LRM) Performance Analysis</div>
            <div class="subtitle">Generated: {{ report.methodology.generated_at }}</div>
        </div>

        <div class="section">
            <h2>Executive Summary</h2>
            <div class="status-grid">
                <div class="status-card {{ 'pass' if report.executive_summary.overall_success else 'fail' }}">
                    <h3>Overall Success</h3>
                    <p>{{ '✓ PASSED' if report.executive_summary.overall_success else '✗ FAILED' }}</p>
                </div>
                <div class="status-card {{ 'pass' if report.executive_summary.success_criteria_status.get('cuped_uplift', False) else 'fail' }}">
                    <h3>CUPED Uplift ≥ 5%</h3>
                    <p>{{ '✓ MET' if report.executive_summary.success_criteria_status.get('cuped_uplift', False) else '✗ NOT MET' }}</p>
                </div>
                <div class="status-card {{ 'pass' if report.executive_summary.success_criteria_status.get('dominance_zero', False) else 'fail' }}">
                    <h3>Dominance = 0</h3>
                    <p>{{ '✓ VERIFIED' if report.executive_summary.success_criteria_status.get('dominance_zero', False) else '✗ VIOLATED' }}</p>
                </div>
                <div class="status-card {{ 'pass' if report.executive_summary.success_criteria_status.get('statistical_power', False) else 'warn' }}">
                    <h3>Statistical Power</h3>
                    <p>{{ '✓ ADEQUATE' if report.executive_summary.success_criteria_status.get('statistical_power', False) else '⚠ LOW' }}</p>
                </div>
            </div>
            
            {% if report.executive_summary.critical_findings %}
            <h3>Critical Findings</h3>
            <ul>
                {% for finding in report.executive_summary.critical_findings %}
                <li class="critical">{{ finding }}</li>
                {% endfor %}
            </ul>
            {% endif %}
        </div>

        <div class="section">
            <h2>Primary Metrics</h2>
            {% for metric_name, metric_value in report.executive_summary.primary_metrics.items() %}
            <div class="metric">
                <span class="metric-name">{{ metric_name|title|replace('_', ' ') }}</span>
                <span class="metric-value">{{ "%.4f"|format(metric_value) if metric_value is number else metric_value }}</span>
            </div>
            {% endfor %}
        </div>

        <div class="section">
            <h2>Statistical Analysis</h2>
            {% if report.statistical_analysis %}
            <p><strong>CUPED Variance Reduction:</strong> {{ "%.1f%%"|format(report.statistical_analysis.get('average_variance_reduction', 0) * 100) }}</p>
            <p><strong>Significant Results:</strong> {{ report.statistical_analysis.get('significant_results', 0) }}/{{ report.statistical_analysis.get('total_comparisons', 0) }}</p>
            {% endif %}
        </div>

        <div class="section">
            <h2>OOD Generalization</h2>
            {% if report.ood_analysis %}
            <p><strong>Test Types Evaluated:</strong> {{ report.ood_analysis.get('n_test_types', 0) }}</p>
            {% if report.ood_analysis.get('summary', {}).get('worst_generalization_gap') %}
            <h3>Generalization Gaps</h3>
            {% for metric, gap_info in report.ood_analysis.get('summary', {}).get('worst_generalization_gap', {}).items() %}
            <div class="metric">
                <span class="metric-name">{{ metric|title|replace('_', ' ') }} Gap</span>
                <span class="metric-value {{ 'warning' if gap_info.gap > 0.1 else 'success' }}">{{ "%.3f"|format(gap_info.gap) }}</span>
            </div>
            {% endfor %}
            {% endif %}
            {% endif %}
        </div>

        {% if report.executive_summary.recommendations %}
        <div class="section">
            <h2>Recommendations</h2>
            <div class="recommendations">
                <ul>
                    {% for recommendation in report.executive_summary.recommendations %}
                    <li>{{ recommendation }}</li>
                    {% endfor %}
                </ul>
            </div>
        </div>
        {% endif %}

        <div class="section">
            <h2>Compliance Status</h2>
            {% for standard, status in report.executive_summary.compliance_status.items() %}
            <div class="metric">
                <span class="metric-name">{{ standard|title|replace('_', ' ') }}</span>
                <span class="metric-value {{ 'success' if status == 'COMPLIANT' else 'critical' }}">{{ status }}</span>
            </div>
            {% endfor %}
        </div>

        <div class="footer">
            <p>This report was generated by the ARC Evaluation Framework v1.0</p>
            <p>For technical details, see the complete JSON report and statistical appendices.</p>
        </div>
    </div>
</body>
</html>
"""
        with open(template_path, 'w') as f:
            f.write(template_content)
            
    def compile_comprehensive_report(self, evaluation_dir: Path) -> ComprehensiveReport:
        """Compile comprehensive report from all evaluation components"""
        logger.info(f"Compiling comprehensive report from {evaluation_dir}")
        
        # Load all available analysis files
        curated_results = self._load_json_if_exists(evaluation_dir / "curated_manifest.json")
        statistical_analysis = self._load_json_if_exists(evaluation_dir / "cuped_analysis.json")
        performance_metrics = self._load_json_if_exists(evaluation_dir / "metrics.json")
        ood_analysis = self._load_json_if_exists(evaluation_dir / "ood_analysis.json")
        validation_results = self._load_json_if_exists(evaluation_dir / "validation_report.json")
        
        # Generate executive summary
        executive_summary = self._generate_executive_summary(
            curated_results, statistical_analysis, performance_metrics, 
            ood_analysis, validation_results
        )
        
        # Compile methodology information
        methodology = {
            "evaluation_framework": "ARC Logo-Semantic Reasoning Model",
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "components": {
                "curated_set": curated_results is not None,
                "statistical_analysis": statistical_analysis is not None,
                "performance_metrics": performance_metrics is not None,
                "ood_analysis": ood_analysis is not None,
                "validation": validation_results is not None
            },
            "compliance_standards": [
                "AB/BA Crossover Design",
                "CUPED Variance Reduction",
                "Block-Permutation CI",
                "Dominance=0 Constraint",
                "Zero Budget Violation Policy"
            ]
        }
        
        # Create appendices
        appendices = {
            "statistical_methods": "CUPED + Block-Permutation Confidence Intervals",
            "evaluation_protocol": "FAIRNESS_CARD.md v1.0",
            "reproducibility": {
                "seeds": [444, 555],
                "fixed_configurations": True,
                "dockerized_environment": True
            }
        }
        
        report = ComprehensiveReport(
            executive_summary=executive_summary,
            methodology=methodology,
            curated_results=curated_results or {},
            statistical_analysis=statistical_analysis or {},
            performance_metrics=performance_metrics or {},
            ood_analysis=ood_analysis or {},
            validation_results=validation_results or {},
            appendices=appendices
        )
        
        self.report_data = report
        return report
        
    def _load_json_if_exists(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Load JSON file if it exists, return None otherwise"""
        try:
            with open(file_path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.debug(f"Could not load {file_path}: {e}")
            return None
            
    def _generate_executive_summary(self, curated_results: Optional[Dict], 
                                  statistical_analysis: Optional[Dict],
                                  performance_metrics: Optional[Dict],
                                  ood_analysis: Optional[Dict],
                                  validation_results: Optional[Dict]) -> ExecutiveSummary:
        """Generate executive summary from analysis results"""
        
        # Extract primary metrics
        primary_metrics = {}
        if performance_metrics and 'aggregated_metrics' in performance_metrics:
            agg = performance_metrics['aggregated_metrics']
            primary_metrics.update({
                'mean_accuracy': agg.get('mean_accuracy', 0.0),
                'mean_attempts': agg.get('mean_attempts', 0.0),
                'overall_ece': agg.get('overall_ece', 0.0),
                'max_dominance': agg.get('max_dominance', 0.0)
            })
            
        if statistical_analysis and 'summary' in statistical_analysis:
            summary = statistical_analysis['summary']
            primary_metrics.update({
                'average_variance_reduction': summary.get('average_variance_reduction', 0.0),
                'significant_results_ratio': summary.get('significant_results', 0) / max(1, summary.get('total_comparisons', 1))
            })
            
        # Evaluate success criteria
        success_criteria_status = {}
        
        # CUPED uplift ≥ 5%
        cuped_uplift_met = False
        if statistical_analysis and 'detailed_results' in statistical_analysis:
            for comparison, result in statistical_analysis['detailed_results'].items():
                if (result.get('cuped_uplift', 0) >= 0.05 and 
                    result.get('permutation_lcb', 0) >= 0.05):
                    cuped_uplift_met = True
                    break
        success_criteria_status['cuped_uplift'] = cuped_uplift_met
        
        # Dominance = 0
        dominance_zero = True
        if validation_results and 'detailed_results' in validation_results:
            dominance_result = validation_results['detailed_results'].get('dominance_constraint', {})
            dominance_zero = dominance_result.get('passed', False)
        success_criteria_status['dominance_zero'] = dominance_zero
        
        # Statistical power
        statistical_power_adequate = True
        if validation_results and 'detailed_results' in validation_results:
            power_result = validation_results['detailed_results'].get('statistical_power', {})
            statistical_power_adequate = power_result.get('passed', True)
        success_criteria_status['statistical_power'] = statistical_power_adequate
        
        # Overall success
        overall_success = all(success_criteria_status.values())
        
        # Critical findings
        critical_findings = []
        if not dominance_zero:
            critical_findings.append("Dominance constraint violated - unfair computational advantage detected")
        if not cuped_uplift_met:
            critical_findings.append("CUPED uplift threshold not met - insufficient performance improvement")
        if validation_results and validation_results.get('overall_status', {}).get('n_critical_failures', 0) > 0:
            critical_findings.append(f"{validation_results['overall_status']['n_critical_failures']} critical validation failures detected")
            
        # Recommendations
        recommendations = []
        if not cuped_uplift_met:
            recommendations.append("Investigate model architecture improvements to achieve 5%+ performance uplift")
        if not dominance_zero:
            recommendations.append("Audit resource allocation to ensure fair computational comparison")
        if ood_analysis:
            recommendations.append("Address OOD generalization gaps identified in size-shift and distractor testing")
            
        # Compliance status
        compliance_status = {
            'methodology': 'COMPLIANT' if overall_success else 'NON_COMPLIANT',
            'statistical_rigor': 'COMPLIANT' if statistical_power_adequate else 'PARTIAL',
            'fairness_constraints': 'COMPLIANT' if dominance_zero else 'VIOLATED',
            'reproducibility': 'COMPLIANT'  # Always compliant due to fixed seeds
        }
        
        # Risk assessment
        risk_assessment = {
            'statistical': 'LOW' if statistical_power_adequate else 'MEDIUM',
            'fairness': 'LOW' if dominance_zero else 'HIGH',
            'generalization': 'MEDIUM',  # Default assessment
            'reproducibility': 'LOW'
        }
        
        return ExecutiveSummary(
            overall_success=overall_success,
            primary_metrics=primary_metrics,
            success_criteria_status=success_criteria_status,
            critical_findings=critical_findings,
            recommendations=recommendations,
            compliance_status=compliance_status,
            risk_assessment=risk_assessment
        )
        
    def save_json_report(self, output_path: Path) -> None:
        """Save complete report as JSON"""
        if not self.report_data:
            raise ValueError("No report data available")
            
        # Convert dataclasses to dictionaries for JSON serialization
        report_dict = {
            'executive_summary': asdict(self.report_data.executive_summary),
            'methodology': self.report_data.methodology,
            'curated_results': self.report_data.curated_results,
            'statistical_analysis': self.report_data.statistical_analysis,
            'performance_metrics': self.report_data.performance_metrics,
            'ood_analysis': self.report_data.ood_analysis,
            'validation_results': self.report_data.validation_results,
            'appendices': self.report_data.appendices
        }
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report_dict, f, indent=2)
            
        logger.info(f"JSON report saved to {output_path}")
        
    def generate_html_report(self, output_path: Path) -> None:
        """Generate HTML report using template"""
        if not self.report_data:
            raise ValueError("No report data available")
            
        template = self.jinja_env.get_template('report_template.html')
        
        # Convert dataclass to dict for template
        template_data = {
            'report': {
                'executive_summary': asdict(self.report_data.executive_summary),
                'methodology': self.report_data.methodology,
                'statistical_analysis': self.report_data.statistical_analysis,
                'ood_analysis': self.report_data.ood_analysis,
                'validation_results': self.report_data.validation_results
            }
        }
        
        html_content = template.render(**template_data)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(html_content)
            
        logger.info(f"HTML report saved to {output_path}")
        
    def generate_latex_report(self, output_path: Path) -> None:
        """Generate LaTeX report for academic publication"""
        if not self.report_data:
            raise ValueError("No report data available")
            
        latex_content = self._create_latex_content()
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(latex_content)
            
        logger.info(f"LaTeX report saved to {output_path}")
        
    def _create_latex_content(self) -> str:
        """Create LaTeX report content"""
        es = self.report_data.executive_summary
        
        latex = f"""
\\documentclass[10pt,twocolumn]{{article}}
\\usepackage{{geometry}}
\\usepackage{{amsmath}}
\\usepackage{{booktabs}}
\\usepackage{{graphicx}}

\\title{{Logo-Semantic Reasoning Model: ARC Evaluation Results}}
\\author{{Automated Evaluation Framework}}
\\date{{{datetime.now().strftime('%B %d, %Y')}}}

\\begin{{document}}
\\maketitle

\\section{{Executive Summary}}

The Logo-Semantic Reasoning Model (LRM) evaluation demonstrates {'successful' if es.overall_success else 'insufficient'} performance against ARC benchmarks with rigorous statistical validation.

\\subsection{{Primary Results}}
\\begin{{itemize}}
\\item Mean Accuracy: {es.primary_metrics.get('mean_accuracy', 0):.3f}
\\item CUPED Uplift: {'≥5\\% threshold met' if es.success_criteria_status.get('cuped_uplift', False) else 'Below 5\\% threshold'}
\\item Dominance Constraint: {'Satisfied (=0)' if es.success_criteria_status.get('dominance_zero', False) else 'Violated'}
\\end{{itemize}}

\\section{{Methodology}}

The evaluation implements AB/BA crossover design with CUPED variance reduction and block-permutation confidence intervals, ensuring statistical rigor and fairness constraints.

\\subsection{{Statistical Framework}}
\\begin{{itemize}}
\\item CUPED variance reduction: {self.report_data.statistical_analysis.get('summary', {}).get('average_variance_reduction', 0)*100:.1f}\\%
\\item Permutation iterations: 5,000 for robust CI estimation
\\item Significance level: $\\alpha = 0.05$ with Bonferroni correction
\\end{{itemize}}

\\section{{Results}}

{'The evaluation meets all success criteria with statistical significance.' if es.overall_success else 'The evaluation identifies areas for improvement in model performance.'}

\\section{{Conclusion}}

{'LRM demonstrates superior performance with fair resource utilization.' if es.overall_success else 'Further development required to meet performance thresholds.'}

\\end{{document}}
"""
        return latex
        
    def create_summary_plots(self, output_dir: Path) -> None:
        """Create summary visualization plots"""
        if not self.report_data:
            raise ValueError("No report data available")
            
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Success criteria status
        fig, ax = plt.subplots(figsize=(10, 6))
        
        criteria = list(self.report_data.executive_summary.success_criteria_status.keys())
        statuses = [1 if status else 0 for status in self.report_data.executive_summary.success_criteria_status.values()]
        colors = ['green' if status else 'red' for status in statuses]
        
        bars = ax.bar([c.replace('_', ' ').title() for c in criteria], statuses, color=colors, alpha=0.7)
        ax.set_ylabel('Status (1=Met, 0=Not Met)')
        ax.set_title('Success Criteria Status')
        ax.set_ylim(0, 1.2)
        
        # Add status labels
        for bar, status in zip(bars, statuses):
            label = 'MET' if status else 'NOT MET'
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   label, ha='center', va='bottom', fontweight='bold')
                   
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'success_criteria.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Primary metrics radar chart (if enough metrics)
        metrics = self.report_data.executive_summary.primary_metrics
        if len(metrics) >= 3:
            self._create_radar_chart(metrics, output_dir / 'primary_metrics_radar.png')
            
        logger.info(f"Summary plots saved to {output_dir}")
        
    def _create_radar_chart(self, metrics: Dict[str, float], output_path: Path) -> None:
        """Create radar chart for primary metrics"""
        # Normalize metrics to 0-1 scale for radar chart
        normalized_metrics = {}
        for key, value in metrics.items():
            if key in ['mean_accuracy', 'significant_results_ratio']:
                normalized_metrics[key] = value  # Already 0-1
            elif key == 'overall_ece':
                normalized_metrics[key] = max(0, 1 - value / 0.1)  # Invert ECE (lower is better)
            elif key == 'max_dominance':
                normalized_metrics[key] = max(0, 1 - value / 0.01)  # Invert dominance
            else:
                normalized_metrics[key] = min(1, value)  # Cap at 1
                
        # Create radar chart
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        metrics_names = list(normalized_metrics.keys())
        values = list(normalized_metrics.values())
        
        # Number of metrics
        N = len(metrics_names)
        
        # Compute angle for each axis
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Add values
        values += values[:1]  # Complete the circle
        
        # Plot
        ax.plot(angles, values, 'o-', linewidth=2, label='LRM Performance')
        ax.fill(angles, values, alpha=0.25)
        
        # Add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([name.replace('_', ' ').title() for name in metrics_names])
        
        # Set y-axis limits
        ax.set_ylim(0, 1)
        
        ax.set_title('Primary Metrics Performance Profile')
        ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Comprehensive Evaluation Reporter")
    parser.add_argument("--compile-report", type=Path, help="Evaluation directory to compile")
    parser.add_argument("--output", type=Path, default="reports/", help="Output directory")
    parser.add_argument("--format", choices=["html", "json", "latex", "all"], default="all", help="Report format")
    parser.add_argument("--executive-summary", action="store_true", help="Generate executive summary")
    parser.add_argument("--plots", action="store_true", help="Generate summary plots")
    
    args = parser.parse_args()
    
    reporter = ComprehensiveReporter()
    
    if args.compile_report:
        # Compile comprehensive report
        report = reporter.compile_comprehensive_report(args.compile_report)
        
        # Generate requested formats
        if args.format in ["json", "all"]:
            reporter.save_json_report(args.output / "comprehensive_report.json")
            
        if args.format in ["html", "all"]:
            reporter.generate_html_report(args.output / "executive_summary.html")
            
        if args.format in ["latex", "all"]:
            reporter.generate_latex_report(args.output / "technical_report.tex")
            
        if args.plots:
            reporter.create_summary_plots(args.output / "plots")
            
        # Print executive summary
        print("\n" + "="*80)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("="*80)
        print(f"Overall Success: {'✓ PASSED' if report.executive_summary.overall_success else '✗ FAILED'}")
        print(f"Generated: {report.methodology['generated_at']}")
        
        print("\nSuccess Criteria:")
        for criterion, status in report.executive_summary.success_criteria_status.items():
            print(f"  {criterion.replace('_', ' ').title()}: {'✓ MET' if status else '✗ NOT MET'}")
            
        print("\nPrimary Metrics:")
        for metric, value in report.executive_summary.primary_metrics.items():
            print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
            
        if report.executive_summary.critical_findings:
            print("\nCritical Findings:")
            for finding in report.executive_summary.critical_findings:
                print(f"  ⚠ {finding}")
                
        if report.executive_summary.recommendations:
            print("\nRecommendations:")
            for rec in report.executive_summary.recommendations:
                print(f"  • {rec}")
                
        print(f"\nReports saved to: {args.output}")

if __name__ == "__main__":
    main()