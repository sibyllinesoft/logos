#!/usr/bin/env python3
"""
Simplified Template-Specific Diagnosis

Based on available data from the LRM pipeline results and diagnostic files.
Follows TODO.md contingency logic for template-specific failure analysis.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SimpleTemplateDiagnosis:
    """Simplified template-specific diagnosis using available data"""

    def __init__(self):
        self.templates = {
            "numeric": {"domains": ["arith"], "latent_family": "Normal-IG"},
            "symbolic": {"domains": ["hanoi"], "latent_family": "Categorical"},
            "blocks": {"domains": ["blocks"], "latent_family": "Categorical"},
            "combo": {"domains": ["arith", "hanoi", "blocks"], "latent_family": "Pair"},
        }

    def load_safe_json(self, file_path: str) -> Dict[str, Any]:
        """Safely load JSON file with error handling"""
        try:
            with open(file_path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}")
            return {}

    def analyze_pipeline_performance(self) -> Dict[str, Any]:
        """Analyze performance from pipeline demo results"""
        logger.info("Analyzing pipeline performance data...")

        # Load pipeline demo results
        pipeline_data = self.load_safe_json("lrm_pipeline_demo_results.json")
        if not pipeline_data:
            logger.error("No pipeline data available")
            return {}

        # Extract domain breakdown
        evaluation = pipeline_data.get("detailed_results", {}).get("evaluation", {})
        domain_breakdown = evaluation.get("domain_breakdown", {})

        template_performance = {}

        for template_name, template_info in self.templates.items():
            template_domains = template_info["domains"]

            # Aggregate performance across template domains
            performance_data = []
            for domain in template_domains:
                if domain in domain_breakdown:
                    domain_data = domain_breakdown[domain]
                    performance_data.append(
                        {
                            "domain": domain,
                            "success_rate": domain_data.get("success_rate", 0.0),
                            "monotone_ratio": domain_data.get(
                                "monotone_steps_ratio", 0.0
                            ),
                            "teacher_match": domain_data.get(
                                "teacher_match_ratio", 0.0
                            ),
                            "risk_reduction": domain_data.get(
                                "avg_risk_reduction", 0.0
                            ),
                            "episodes": domain_data.get("episodes", 0),
                            "avg_steps": domain_data.get("avg_steps_per_episode", 0.0),
                        }
                    )

            if performance_data:
                # Calculate template-level metrics
                template_performance[template_name] = {
                    "domains": template_domains,
                    "domain_data": performance_data,
                    "aggregate_success_rate": np.mean(
                        [d["success_rate"] for d in performance_data]
                    ),
                    "aggregate_monotone_ratio": np.mean(
                        [d["monotone_ratio"] for d in performance_data]
                    ),
                    "aggregate_teacher_match": np.mean(
                        [d["teacher_match"] for d in performance_data]
                    ),
                    "aggregate_risk_reduction": np.mean(
                        [d["risk_reduction"] for d in performance_data]
                    ),
                    "total_episodes": sum([d["episodes"] for d in performance_data]),
                    "avg_episode_length": np.mean(
                        [d["avg_steps"] for d in performance_data]
                    ),
                }

        return template_performance

    def analyze_voi_consistency(self) -> Dict[str, Any]:
        """Analyze VOI label consistency data"""
        logger.info("Analyzing VOI consistency data...")

        voi_data = self.load_safe_json("artifacts/diag/voi_consistency.json")
        if not voi_data:
            return {}

        analysis = {
            "ranking_consistency": voi_data.get("ranking_consistency", {}),
            "label_quality": voi_data.get("label_quality", {}),
            "overall_assessment": voi_data.get("overall_assessment", {}),
        }

        return analysis

    def analyze_voi_audit(self) -> Dict[str, Any]:
        """Analyze VOI label audit data"""
        logger.info("Analyzing VOI audit data...")

        audit_data = self.load_safe_json("artifacts/audits/voi_label_audit.json")
        if not audit_data:
            return {}

        return {
            "template_distribution": audit_data.get("template_distribution", {}),
            "quality_metrics": audit_data.get("quality_metrics", {}),
            "conversion_summary": audit_data.get("conversion_summary", {}),
        }

    def analyze_golden_performance(self) -> Dict[str, Any]:
        """Analyze VOI head golden dataset performance"""
        logger.info("Analyzing golden dataset performance...")

        golden_data = self.load_safe_json("artifacts/reports/voi_head_golden.json")
        if not golden_data:
            return {}

        eval_summary = golden_data.get("evaluation_summary", {})
        return {
            "floors_by_template": eval_summary.get("floors_by_template", {}),
            "ranking_metrics": eval_summary.get("ranking_metrics", {}),
            "golden_gates": eval_summary.get("golden_gates", {}),
        }

    def classify_template_failures(
        self,
        template_performance: Dict[str, Any],
        voi_consistency: Dict[str, Any],
        voi_audit: Dict[str, Any],
        golden_performance: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Classify failure modes per template"""
        logger.info("Classifying template failure modes...")

        template_analysis = {}

        for template_name, perf_data in template_performance.items():
            failure_indicators = []
            severity_score = 0

            # Performance-based failure indicators
            success_rate = perf_data.get("aggregate_success_rate", 0.0)
            monotone_ratio = perf_data.get("aggregate_monotone_ratio", 0.0)
            teacher_match = perf_data.get("aggregate_teacher_match", 0.0)
            risk_reduction = perf_data.get("aggregate_risk_reduction", 0.0)

            # Critical performance failures
            if success_rate < 0.2:
                failure_indicators.append("CRITICAL_SUCCESS_RATE_COLLAPSE")
                severity_score += 4
            elif success_rate < 0.4:
                failure_indicators.append("MAJOR_SUCCESS_RATE_DEGRADATION")
                severity_score += 3
            elif success_rate < 0.6:
                failure_indicators.append("MODERATE_SUCCESS_RATE_ISSUE")
                severity_score += 1

            # Monotonicity failures
            if monotone_ratio < 0.2:
                failure_indicators.append("CRITICAL_MONOTONICITY_VIOLATION")
                severity_score += 4
            elif monotone_ratio < 0.5:
                failure_indicators.append("MAJOR_MONOTONICITY_ISSUE")
                severity_score += 2
            elif monotone_ratio < 0.8:
                failure_indicators.append("MODERATE_MONOTONICITY_ISSUE")
                severity_score += 1

            # Teacher matching issues
            if teacher_match < 0.7:
                failure_indicators.append("POOR_TEACHER_ALIGNMENT")
                severity_score += 1

            # Risk reduction effectiveness
            if risk_reduction <= 0:
                failure_indicators.append("NO_RISK_REDUCTION")
                severity_score += 2
            elif risk_reduction < 0.02:
                failure_indicators.append("MINIMAL_RISK_REDUCTION")
                severity_score += 1

            # VOI consistency issues
            voi_quality = voi_consistency.get("label_quality", {})
            correlation_with_values = voi_quality.get(
                "mean_correlation_with_values", 0.0
            )

            if correlation_with_values < -0.5:
                failure_indicators.append("VOI_LABEL_CORRUPTION")
                severity_score += 4
            elif correlation_with_values < -0.2:
                failure_indicators.append("VOI_LABEL_DEGRADATION")
                severity_score += 2

            # Golden dataset performance
            golden_metrics = golden_performance.get("ranking_metrics", {})
            kendall_tau = golden_metrics.get("kendall_tau", 0.0)
            top1_accuracy = golden_metrics.get("top1_accuracy", 0.0)

            if kendall_tau < 0.1 and top1_accuracy == 0.0:
                failure_indicators.append("VOI_HEAD_TOTAL_FAILURE")
                severity_score += 3
            elif kendall_tau < 0.3:
                failure_indicators.append("VOI_HEAD_POOR_RANKING")
                severity_score += 2

            # Classify overall failure mode
            if severity_score >= 10:
                failure_mode = "CRITICAL_ARCHITECTURAL_FAILURE"
                recoverable = False
            elif severity_score >= 7:
                failure_mode = "MAJOR_SYSTEMATIC_FAILURE"
                recoverable = False
            elif severity_score >= 4:
                failure_mode = "SIGNIFICANT_PERFORMANCE_DEGRADATION"
                recoverable = True
            elif severity_score >= 2:
                failure_mode = "MODERATE_PERFORMANCE_ISSUES"
                recoverable = True
            elif severity_score >= 1:
                failure_mode = "MINOR_OPTIMIZATION_NEEDED"
                recoverable = True
            else:
                failure_mode = "ACCEPTABLE_PERFORMANCE"
                recoverable = True

            # Generate recommendations
            recommendations = self.generate_recommendations(
                template_name, failure_indicators
            )

            template_analysis[template_name] = {
                "template_info": {
                    "name": template_name,
                    "domains": self.templates[template_name]["domains"],
                    "latent_family": self.templates[template_name]["latent_family"],
                },
                "performance_metrics": perf_data,
                "failure_indicators": failure_indicators,
                "severity_score": severity_score,
                "failure_mode": failure_mode,
                "recoverable": recoverable,
                "recommendations": recommendations,
                "detailed_analysis": {
                    "success_rate_assessment": self.assess_success_rate(success_rate),
                    "monotonicity_assessment": self.assess_monotonicity(monotone_ratio),
                    "voi_quality_assessment": self.assess_voi_quality(
                        correlation_with_values
                    ),
                    "teacher_alignment_assessment": self.assess_teacher_alignment(
                        teacher_match
                    ),
                },
            }

        return template_analysis

    def generate_recommendations(
        self, template_name: str, failure_indicators: List[str]
    ) -> List[str]:
        """Generate specific recommendations for template failures"""
        recommendations = []

        # Universal recommendations based on indicators
        if any("CRITICAL" in indicator for indicator in failure_indicators):
            recommendations.append(
                "IMMEDIATE: Halt production deployment for this template"
            )
            recommendations.append(
                "URGENT: Conduct root cause analysis of architectural components"
            )

        if "CRITICAL_SUCCESS_RATE_COLLAPSE" in failure_indicators:
            recommendations.append(
                "Complete model retraining required for this template"
            )
            recommendations.append("Investigate domain-specific learning challenges")

        if "CRITICAL_MONOTONICITY_VIOLATION" in failure_indicators:
            recommendations.append(
                "Fix risk evaluation logic - basic monotonicity constraint violated"
            )
            recommendations.append("Audit reward function and loss computation")

        if "VOI_LABEL_CORRUPTION" in failure_indicators:
            recommendations.append(
                "URGENT: Recompute all VOI labels with validated ground truth"
            )
            recommendations.append("Implement automated label quality monitoring")

        if "VOI_HEAD_TOTAL_FAILURE" in failure_indicators:
            recommendations.append("Completely redesign VOI prediction architecture")
            recommendations.append("Consider alternative ranking/prediction methods")

        # Template-specific recommendations
        if template_name == "numeric":
            recommendations.append(
                "Focus on arithmetic reasoning and continuous optimization"
            )
            recommendations.append("Implement numerical stability improvements")
            recommendations.append("Add parameter sensitivity analysis")

        elif template_name == "symbolic":
            recommendations.append("Enhance rule-based reasoning capabilities")
            recommendations.append("Improve hierarchical planning mechanisms")
            recommendations.append("Add symbolic state representation validation")

        elif template_name == "blocks":
            recommendations.append("Improve spatial reasoning and constraint handling")
            recommendations.append("Add geometric consistency validation")
            recommendations.append("Implement better constraint satisfaction methods")

        elif template_name == "combo":
            recommendations.append("Fix cross-domain transfer learning mechanisms")
            recommendations.append("Implement better multi-modal fusion")
            recommendations.append("Add domain-specific adaptation layers")

        return recommendations

    def assess_success_rate(self, rate: float) -> str:
        """Assess success rate performance"""
        if rate >= 0.8:
            return "EXCELLENT"
        elif rate >= 0.6:
            return "GOOD"
        elif rate >= 0.4:
            return "FAIR"
        elif rate >= 0.2:
            return "POOR"
        else:
            return "CRITICAL"

    def assess_monotonicity(self, ratio: float) -> str:
        """Assess monotonicity performance"""
        if ratio >= 0.9:
            return "EXCELLENT"
        elif ratio >= 0.7:
            return "GOOD"
        elif ratio >= 0.5:
            return "FAIR"
        elif ratio >= 0.3:
            return "POOR"
        else:
            return "CRITICAL"

    def assess_voi_quality(self, correlation: float) -> str:
        """Assess VOI label quality"""
        if correlation > 0.5:
            return "EXCELLENT"
        elif correlation > 0.2:
            return "GOOD"
        elif correlation > -0.1:
            return "FAIR"
        elif correlation > -0.3:
            return "POOR"
        else:
            return "CRITICAL"

    def assess_teacher_alignment(self, match_ratio: float) -> str:
        """Assess teacher alignment"""
        if match_ratio >= 0.95:
            return "EXCELLENT"
        elif match_ratio >= 0.9:
            return "GOOD"
        elif match_ratio >= 0.8:
            return "FAIR"
        elif match_ratio >= 0.7:
            return "POOR"
        else:
            return "CRITICAL"

    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate comprehensive diagnosis report"""
        logger.info("Generating comprehensive diagnosis report...")

        # Collect all analysis data
        pipeline_performance = self.analyze_pipeline_performance()
        voi_consistency = self.analyze_voi_consistency()
        voi_audit = self.analyze_voi_audit()
        golden_performance = self.analyze_golden_performance()

        # Perform template classification
        template_analysis = self.classify_template_failures(
            pipeline_performance, voi_consistency, voi_audit, golden_performance
        )

        # Generate summary statistics
        total_templates = len(template_analysis)
        recoverable_templates = sum(
            1 for t in template_analysis.values() if t["recoverable"]
        )
        critical_templates = sum(
            1 for t in template_analysis.values() if "CRITICAL" in t["failure_mode"]
        )
        major_templates = sum(
            1 for t in template_analysis.values() if "MAJOR" in t["failure_mode"]
        )

        # Cross-template analysis
        universal_issues = self.identify_universal_issues(template_analysis)
        architectural_recommendations = self.generate_architectural_recommendations(
            template_analysis
        )

        report = {
            "diagnosis_timestamp": datetime.now().isoformat(),
            "analysis_type": "simplified_template_diagnosis",
            "contingency_trigger": "Both gatekeeper and pipeline failures detected",
            "summary": {
                "total_templates_analyzed": total_templates,
                "recoverable_templates": recoverable_templates,
                "critical_failures": critical_templates,
                "major_failures": major_templates,
                "system_wide_failure": critical_templates >= 2,
            },
            "template_analysis": template_analysis,
            "cross_template_patterns": {
                "universal_issues": universal_issues,
                "performance_correlation": self.analyze_cross_template_correlation(
                    template_analysis
                ),
                "failure_mode_distribution": self.get_failure_mode_distribution(
                    template_analysis
                ),
            },
            "architectural_assessment": {
                "voi_system_health": self.assess_voi_system_health(
                    voi_consistency, voi_audit
                ),
                "scheduler_system_health": self.assess_scheduler_system_health(
                    pipeline_performance
                ),
                "learning_system_health": self.assess_learning_system_health(
                    template_analysis
                ),
            },
            "architectural_recommendations": architectural_recommendations,
            "source_data_summary": {
                "pipeline_data_available": bool(pipeline_performance),
                "voi_consistency_data_available": bool(voi_consistency),
                "voi_audit_data_available": bool(voi_audit),
                "golden_performance_data_available": bool(golden_performance),
            },
        }

        return report

    def identify_universal_issues(self, template_analysis: Dict[str, Any]) -> List[str]:
        """Identify issues that affect all or most templates"""
        universal_issues = []

        # Check if most templates have similar failure patterns
        failure_counts = defaultdict(int)
        for analysis in template_analysis.values():
            for indicator in analysis["failure_indicators"]:
                failure_counts[indicator] += 1

        template_count = len(template_analysis)
        for issue, count in failure_counts.items():
            if count >= template_count * 0.6:  # 60% or more templates affected
                universal_issues.append(f"UNIVERSAL_{issue}")

        return universal_issues

    def analyze_cross_template_correlation(
        self, template_analysis: Dict[str, Any]
    ) -> Dict[str, float]:
        """Analyze correlations between template performance"""
        success_rates = []
        monotone_ratios = []
        teacher_matches = []

        for analysis in template_analysis.values():
            perf = analysis["performance_metrics"]
            success_rates.append(perf.get("aggregate_success_rate", 0.0))
            monotone_ratios.append(perf.get("aggregate_monotone_ratio", 0.0))
            teacher_matches.append(perf.get("aggregate_teacher_match", 0.0))

        if len(success_rates) > 1:
            # Simple correlation analysis
            return {
                "success_rate_variance": np.var(success_rates),
                "monotone_ratio_variance": np.var(monotone_ratios),
                "teacher_match_variance": np.var(teacher_matches),
                "mean_success_rate": np.mean(success_rates),
                "mean_monotone_ratio": np.mean(monotone_ratios),
                "mean_teacher_match": np.mean(teacher_matches),
            }

        return {}

    def get_failure_mode_distribution(
        self, template_analysis: Dict[str, Any]
    ) -> Dict[str, int]:
        """Get distribution of failure modes across templates"""
        distribution = defaultdict(int)

        for analysis in template_analysis.values():
            failure_mode = analysis["failure_mode"]
            distribution[failure_mode] += 1

        return dict(distribution)

    def assess_voi_system_health(
        self, voi_consistency: Dict[str, Any], voi_audit: Dict[str, Any]
    ) -> str:
        """Assess overall VOI system health"""
        if not voi_consistency and not voi_audit:
            return "UNKNOWN"

        # Check consistency metrics
        if voi_consistency:
            assessment = voi_consistency.get("overall_assessment", {})
            if not assessment.get("voi_labels_consistent", True):
                return "CRITICAL"
            if not assessment.get("voi_labels_meaningful", True):
                return "POOR"

        # Check audit metrics
        if voi_audit:
            quality = voi_audit.get("quality_metrics", {})
            kendall_tau = quality.get("kendall_tau_vs_voi_true", 0.0)
            if kendall_tau < 0.3:
                return "POOR"
            elif kendall_tau < 0.6:
                return "FAIR"
            else:
                return "GOOD"

        return "UNKNOWN"

    def assess_scheduler_system_health(
        self, pipeline_performance: Dict[str, Any]
    ) -> str:
        """Assess overall scheduler system health"""
        if not pipeline_performance:
            return "UNKNOWN"

        # Aggregate performance across all templates
        success_rates = [
            p["aggregate_success_rate"] for p in pipeline_performance.values()
        ]
        monotone_ratios = [
            p["aggregate_monotone_ratio"] for p in pipeline_performance.values()
        ]

        avg_success = np.mean(success_rates) if success_rates else 0.0
        avg_monotone = np.mean(monotone_ratios) if monotone_ratios else 0.0

        if avg_success < 0.3 or avg_monotone < 0.3:
            return "CRITICAL"
        elif avg_success < 0.5 or avg_monotone < 0.5:
            return "POOR"
        elif avg_success < 0.7 or avg_monotone < 0.7:
            return "FAIR"
        else:
            return "GOOD"

    def assess_learning_system_health(self, template_analysis: Dict[str, Any]) -> str:
        """Assess overall learning system health"""
        critical_count = sum(
            1 for t in template_analysis.values() if not t["recoverable"]
        )
        total_count = len(template_analysis)

        if critical_count >= total_count * 0.5:
            return "CRITICAL"
        elif critical_count >= total_count * 0.3:
            return "POOR"
        elif critical_count > 0:
            return "FAIR"
        else:
            return "GOOD"

    def generate_architectural_recommendations(
        self, template_analysis: Dict[str, Any]
    ) -> List[str]:
        """Generate high-level architectural recommendations"""
        recommendations = []

        # Count severity levels
        critical_count = sum(
            1 for t in template_analysis.values() if "CRITICAL" in t["failure_mode"]
        )
        major_count = sum(
            1 for t in template_analysis.values() if "MAJOR" in t["failure_mode"]
        )
        total_count = len(template_analysis)

        # System-level recommendations
        if critical_count >= 3:
            recommendations.append(
                "EMERGENCY: Complete system redesign required - multiple critical architectural failures"
            )
            recommendations.append(
                "Halt all development and conduct comprehensive system audit"
            )
            recommendations.append("Consider alternative architectural approaches")

        elif critical_count >= 2:
            recommendations.append("URGENT: Major architectural intervention required")
            recommendations.append(
                "Focus on fixing critical template failures before proceeding"
            )

        elif major_count >= 2:
            recommendations.append(
                "SIGNIFICANT: Systematic improvements needed across multiple templates"
            )
            recommendations.append(
                "Implement comprehensive validation and monitoring systems"
            )

        # Component-specific recommendations
        voi_issues = sum(
            1
            for t in template_analysis.values()
            if any("VOI" in indicator for indicator in t["failure_indicators"])
        )

        if voi_issues >= total_count * 0.6:
            recommendations.append(
                "VOI System Overhaul: Label generation and validation system needs complete redesign"
            )

        monotone_issues = sum(
            1
            for t in template_analysis.values()
            if any("MONOTONICITY" in indicator for indicator in t["failure_indicators"])
        )

        if monotone_issues >= total_count * 0.6:
            recommendations.append(
                "Risk Evaluation Fix: Basic monotonicity constraints are systematically violated"
            )

        # Template-specific architectural guidance
        failing_templates = [
            name
            for name, analysis in template_analysis.items()
            if not analysis["recoverable"]
        ]

        if failing_templates:
            recommendations.append(
                f"Template Architecture Review: Focus on {', '.join(failing_templates)}"
            )
            recommendations.append(
                "Consider template-specific architectural adaptations"
            )

        return recommendations

    def save_report(self, report: Dict[str, Any], output_path: str) -> None:
        """Save the diagnosis report"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Diagnosis report saved to: {output_file}")

        # Print summary
        self.print_summary(report)

    def print_summary(self, report: Dict[str, Any]) -> None:
        """Print diagnosis summary"""
        print("\n" + "=" * 80)
        print("TEMPLATE-SPECIFIC DIAGNOSIS SUMMARY")
        print("=" * 80)

        summary = report["summary"]
        print(f"📊 Templates Analyzed: {summary['total_templates_analyzed']}")
        print(f"✅ Recoverable Templates: {summary['recoverable_templates']}")
        print(f"🔴 Critical Failures: {summary['critical_failures']}")
        print(f"🟡 Major Failures: {summary['major_failures']}")
        print(
            f"🚨 System-Wide Failure: {'YES' if summary['system_wide_failure'] else 'NO'}"
        )

        print("\n📋 TEMPLATE BREAKDOWN:")
        for template_name, analysis in report["template_analysis"].items():
            failure_mode = analysis["failure_mode"]
            recoverable = "✅" if analysis["recoverable"] else "❌"
            domains = ", ".join(analysis["template_info"]["domains"])

            print(
                f"  {recoverable} {template_name.upper()} ({domains}): {failure_mode}"
            )

            # Show key metrics
            perf = analysis["performance_metrics"]
            success = perf.get("aggregate_success_rate", 0.0)
            monotone = perf.get("aggregate_monotone_ratio", 0.0)
            print(f"      Success: {success:.3f}, Monotone: {monotone:.3f}")

        print("\n🔍 ARCHITECTURAL ASSESSMENT:")
        arch_assess = report["architectural_assessment"]
        print(f"  VOI System Health: {arch_assess['voi_system_health']}")
        print(f"  Scheduler System Health: {arch_assess['scheduler_system_health']}")
        print(f"  Learning System Health: {arch_assess['learning_system_health']}")

        print("\n💡 TOP RECOMMENDATIONS:")
        for i, rec in enumerate(report["architectural_recommendations"][:3], 1):
            print(f"  {i}. {rec}")

        print("\n" + "=" * 80)


def main():
    """Run simplified template diagnosis"""
    diagnosis = SimpleTemplateDiagnosis()
    report = diagnosis.generate_comprehensive_report()
    diagnosis.save_report(report, "artifacts/diag/simple_template_diagnosis.json")


if __name__ == "__main__":
    main()
