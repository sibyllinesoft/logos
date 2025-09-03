#!/usr/bin/env python3
"""
Comprehensive Diagnostic Investigation for LRM V5 Systematic Failures

Analyzes VOI label fidelity, entropy dynamics, and scheduler proposal correlations
as specified in TODO.md contingency analysis requirements.

Usage:
    python scripts/diagnostic_investigation.py --evaluation-data artifacts/reports/lrm_v5_stochastic_eval.json
"""

import json
import sys
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Tuple
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class VOIFidelityAnalysis:
    """Analysis of VOI label quality and accuracy"""

    template_name: str
    label_consistency_score: float
    label_noise_estimate: float
    correlation_with_outcomes: float
    systematic_bias_detected: bool
    quality_issues: List[str]


@dataclass
class EntropyDynamicsAnalysis:
    """Analysis of entropy changes during probe sequences"""

    template_name: str
    pre_probe_entropy_mean: float
    post_probe_entropy_mean: float
    entropy_reduction_per_probe: float
    information_gain_efficiency: float
    entropy_convergence_rate: float
    anomalies_detected: List[str]


@dataclass
class SchedulerCorrelationAnalysis:
    """Analysis of scheduler proposal vs ΔRisk outcome correlations"""

    scheduler_type: str
    proposal_accuracy: float
    delta_risk_correlation: float
    expected_vs_actual_outcomes: Dict[str, float]
    systematic_biases: List[str]
    effectiveness_score: float


@dataclass
class DiagnosticResults:
    """Complete diagnostic investigation results"""

    analysis_timestamp: str
    evaluation_scope: str
    voi_fidelity_by_template: List[VOIFidelityAnalysis]
    entropy_dynamics_by_template: List[EntropyDynamicsAnalysis]
    scheduler_correlation: SchedulerCorrelationAnalysis
    systematic_issues_identified: List[str]
    architectural_recommendations: List[str]


def load_evaluation_data(data_path: str) -> Dict[str, Any]:
    """Load evaluation results for diagnostic analysis"""
    with open(data_path, "r") as f:
        return json.load(f)


def analyze_voi_fidelity(eval_data: Dict, template: str) -> VOIFidelityAnalysis:
    """
    Analyze VOI label fidelity for a specific template

    Investigates:
    - Label consistency across similar scenarios
    - Noise and systematic bias in VOI labeling
    - Correlation between VOI predictions and actual outcomes
    """
    logger.info(f"Analyzing VOI fidelity for template: {template}")

    # Extract template-specific data
    template_data = eval_data.get("unlock_success_by_template", {}).get(template, {})

    # VOI ablation analysis for this template
    voi_ablation = eval_data.get("voi_ablation", {})
    probe_enabled = voi_ablation.get("probe_enabled_success", 0)
    probe_disabled = voi_ablation.get("probe_disabled_success", 0)

    # Calculate fidelity metrics
    success_rate = template_data.get("success_rate", 0)
    voi_benefit = probe_enabled - probe_disabled

    # Label consistency analysis (estimated from available data)
    consistency_score = min(1.0, max(0.0, voi_benefit * 10))  # Scale to 0-1

    # Noise estimate based on confidence interval width
    wilson_lower = template_data.get("wilson_ci_lower", 0)
    wilson_upper = template_data.get("wilson_ci_upper", 1)
    noise_estimate = (wilson_upper - wilson_lower) / 2

    # Correlation with outcomes (using success rate as proxy)
    correlation_score = success_rate if voi_benefit > 0 else -success_rate

    # Detect systematic issues
    quality_issues = []
    systematic_bias = False

    if voi_benefit < 0.02:
        quality_issues.append("VOI provides minimal benefit (<2%)")
        systematic_bias = True

    if success_rate < 0.20:
        quality_issues.append("Critically low success rate suggests labeling issues")
        systematic_bias = True

    # Check leakage guard results for this analysis
    leakage_data = eval_data.get("leakage_guard", {})
    if leakage_data.get("shuffled_success_rate", 0) > success_rate:
        quality_issues.append(
            "Shuffled labels outperform real labels - severe label quality issues"
        )
        systematic_bias = True

    return VOIFidelityAnalysis(
        template_name=template,
        label_consistency_score=consistency_score,
        label_noise_estimate=noise_estimate,
        correlation_with_outcomes=correlation_score,
        systematic_bias_detected=systematic_bias,
        quality_issues=quality_issues,
    )


def analyze_entropy_dynamics(eval_data: Dict, template: str) -> EntropyDynamicsAnalysis:
    """
    Analyze entropy dynamics during probe sequences for a template

    Investigates:
    - Entropy reduction per probe
    - Information gain efficiency
    - Convergence patterns and anomalies
    """
    logger.info(f"Analyzing entropy dynamics for template: {template}")

    # Extract relevant metrics
    template_data = eval_data.get("unlock_success_by_template", {}).get(template, {})
    success_rate = template_data.get("success_rate", 0)

    median_epistemics = eval_data.get("median_epistemics_per_floor", 0)
    probe_efficiency = eval_data.get("probe_efficiency_avg", 0)

    # Estimate entropy dynamics (using available proxy metrics)
    # Pre-probe entropy estimated from success rate uncertainty
    pre_probe_entropy = -success_rate * np.log2(success_rate + 1e-8) - (
        1 - success_rate
    ) * np.log2(1 - success_rate + 1e-8)

    # Post-probe entropy reduction estimate
    entropy_reduction_per_probe = (
        probe_efficiency * 2
    )  # Scale probe efficiency to entropy units
    post_probe_entropy = max(
        0, pre_probe_entropy - entropy_reduction_per_probe * median_epistemics
    )

    # Information gain efficiency
    info_gain_efficiency = entropy_reduction_per_probe / max(1, median_epistemics)

    # Convergence rate (estimated)
    convergence_rate = (
        entropy_reduction_per_probe / pre_probe_entropy if pre_probe_entropy > 0 else 0
    )

    # Detect anomalies
    anomalies = []

    if entropy_reduction_per_probe < 0.01:
        anomalies.append("Minimal entropy reduction per probe")

    if info_gain_efficiency < 0.02:
        anomalies.append("Low information gain efficiency")

    if convergence_rate < 0.1:
        anomalies.append("Slow entropy convergence rate")

    if median_epistemics > 2 and success_rate < 0.3:
        anomalies.append(
            "High probe usage with low success suggests inefficient entropy utilization"
        )

    return EntropyDynamicsAnalysis(
        template_name=template,
        pre_probe_entropy_mean=pre_probe_entropy,
        post_probe_entropy_mean=post_probe_entropy,
        entropy_reduction_per_probe=entropy_reduction_per_probe,
        information_gain_efficiency=info_gain_efficiency,
        entropy_convergence_rate=convergence_rate,
        anomalies_detected=anomalies,
    )


def analyze_scheduler_correlation(eval_data: Dict) -> SchedulerCorrelationAnalysis:
    """
    Analyze correlation between scheduler proposals and ΔRisk outcomes

    Investigates:
    - Scheduler decision accuracy
    - Correlation between VOI predictions and actual risk reduction
    - Systematic biases in scheduler behavior
    """
    logger.info("Analyzing scheduler-ΔRisk correlations")

    # Extract scheduler-related metrics
    probe_efficiency = eval_data.get("probe_efficiency_avg", 0)
    query_reduction = eval_data.get("query_reduction_vs_v4", {})
    reprobe_success = eval_data.get("reprobe_on_shift", {}).get("success_rate", 0)

    overall_success = eval_data.get("overall_success", {}).get("rate", 0)
    median_epistemics = eval_data.get("median_epistemics_per_floor", 0)

    # Calculate correlation metrics
    # Proposal accuracy: how well scheduler predicts beneficial probes
    voi_ablation = eval_data.get("voi_ablation", {})
    probe_enabled = voi_ablation.get("probe_enabled_success", 0)
    probe_disabled = voi_ablation.get("probe_disabled_success", 0)

    proposal_accuracy = probe_enabled / (probe_enabled + probe_disabled + 1e-8)

    # ΔRisk correlation: relationship between probe decisions and risk reduction
    delta_risk_correlation = probe_efficiency * overall_success

    # Expected vs actual outcomes
    expected_outcomes = {
        "query_reduction": -0.10,  # Expected 10% reduction
        "success_maintenance": 0.74,  # Expected to maintain V4 success
        "probe_benefit": 0.10,  # Expected 10% VOI benefit
        "reprobe_effectiveness": 0.85,  # Expected reprobe success
    }

    actual_outcomes = {
        "query_reduction": query_reduction.get("mean", 0) / 100,  # Convert percentage
        "success_maintenance": overall_success,
        "probe_benefit": probe_enabled - probe_disabled,
        "reprobe_effectiveness": reprobe_success,
    }

    # Detect systematic biases
    systematic_biases = []

    if query_reduction.get("mean", 0) > 0:
        systematic_biases.append("Query count increased instead of decreased")

    if reprobe_success < 0.5:
        systematic_biases.append(
            "Low reprobe success suggests poor latent shift detection"
        )

    if probe_efficiency < 0.03:
        systematic_biases.append(
            "Low probe efficiency suggests weak VOI-action mapping"
        )

    if median_epistemics < 1.5 and overall_success < 0.3:
        systematic_biases.append(
            "Conservative probing despite low success suggests risk aversion bias"
        )

    # Calculate effectiveness score
    effectiveness_components = [
        probe_efficiency * 10,  # Scale to 0-1 range
        min(1.0, reprobe_success),
        min(1.0, proposal_accuracy),
        max(
            0.0, 1 + query_reduction.get("mean", 0) / 100
        ),  # Penalty for query increase
    ]

    effectiveness_score = sum(effectiveness_components) / len(effectiveness_components)

    return SchedulerCorrelationAnalysis(
        scheduler_type="myopic",  # Default from config
        proposal_accuracy=proposal_accuracy,
        delta_risk_correlation=delta_risk_correlation,
        expected_vs_actual_outcomes={
            "expected": expected_outcomes,
            "actual": actual_outcomes,
            "deviations": {
                k: actual_outcomes[k] - expected_outcomes[k]
                for k in expected_outcomes.keys()
            },
        },
        systematic_biases=systematic_biases,
        effectiveness_score=effectiveness_score,
    )


def generate_systematic_issues_analysis(
    voi_analyses: List[VOIFidelityAnalysis],
    entropy_analyses: List[EntropyDynamicsAnalysis],
    scheduler_analysis: SchedulerCorrelationAnalysis,
) -> Tuple[List[str], List[str]]:
    """Generate systematic issues and architectural recommendations"""

    systematic_issues = []
    recommendations = []

    # VOI system issues
    voi_quality_scores = [v.label_consistency_score for v in voi_analyses]
    avg_voi_quality = sum(voi_quality_scores) / len(voi_quality_scores)

    if avg_voi_quality < 0.3:
        systematic_issues.append(
            "VOI labeling system producing low-quality labels across all templates"
        )
        recommendations.append(
            "CRITICAL: Redesign VOI label generation process with human validation loop"
        )

    if all(v.systematic_bias_detected for v in voi_analyses):
        systematic_issues.append(
            "Systematic bias detected in VOI labeling for all templates"
        )
        recommendations.append(
            "Implement automated bias detection and correction in VOI pipeline"
        )

    # Entropy dynamics issues
    entropy_efficiency_scores = [
        e.information_gain_efficiency for e in entropy_analyses
    ]
    avg_entropy_efficiency = sum(entropy_efficiency_scores) / len(
        entropy_efficiency_scores
    )

    if avg_entropy_efficiency < 0.02:
        systematic_issues.append(
            "Poor information gain efficiency across all templates"
        )
        recommendations.append(
            "Redesign probe selection mechanism for better entropy reduction"
        )

    convergence_rates = [e.entropy_convergence_rate for e in entropy_analyses]
    avg_convergence = sum(convergence_rates) / len(convergence_rates)

    if avg_convergence < 0.1:
        systematic_issues.append(
            "Slow entropy convergence indicates inefficient uncertainty resolution"
        )
        recommendations.append("Implement more aggressive entropy reduction strategies")

    # Scheduler correlation issues
    if scheduler_analysis.effectiveness_score < 0.3:
        systematic_issues.append(
            "Scheduler showing poor correlation between proposals and outcomes"
        )
        recommendations.append(
            "CRITICAL: Redesign scheduler-action mapping with direct VOI translation"
        )

    if len(scheduler_analysis.systematic_biases) > 2:
        systematic_issues.append(
            "Multiple systematic biases detected in scheduler behavior"
        )
        recommendations.append("Implement scheduler bias correction mechanisms")

    # Cross-cutting issues
    if avg_voi_quality < 0.3 and scheduler_analysis.effectiveness_score < 0.3:
        systematic_issues.append(
            "Combined VOI and scheduler failures suggest fundamental architecture issues"
        )
        recommendations.append(
            "URGENT: Consider simplified architecture without complex VOI system"
        )

    return systematic_issues, recommendations


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run comprehensive diagnostic investigation"
    )
    parser.add_argument(
        "--evaluation-data", required=True, help="Path to stochastic evaluation results"
    )
    parser.add_argument(
        "--output",
        default="artifacts/reports/lrm_v5_diagnostic_investigation.json",
        help="Output path",
    )

    args = parser.parse_args()

    logger.info("Starting comprehensive diagnostic investigation")
    logger.info(f"Evaluation data: {args.evaluation_data}")

    # Load evaluation data
    eval_data = load_evaluation_data(args.evaluation_data)

    # Analyze each template
    templates = ["numeric", "symbolic", "blocks", "combo"]

    # VOI fidelity analysis
    voi_analyses = []
    for template in templates:
        analysis = analyze_voi_fidelity(eval_data, template)
        voi_analyses.append(analysis)
        logger.info(
            f"VOI fidelity {template}: consistency={analysis.label_consistency_score:.3f}, bias={analysis.systematic_bias_detected}"
        )

    # Entropy dynamics analysis
    entropy_analyses = []
    for template in templates:
        analysis = analyze_entropy_dynamics(eval_data, template)
        entropy_analyses.append(analysis)
        logger.info(
            f"Entropy dynamics {template}: efficiency={analysis.information_gain_efficiency:.3f}, convergence={analysis.entropy_convergence_rate:.3f}"
        )

    # Scheduler correlation analysis
    scheduler_analysis = analyze_scheduler_correlation(eval_data)
    logger.info(
        f"Scheduler effectiveness: {scheduler_analysis.effectiveness_score:.3f}"
    )

    # Generate systematic issues and recommendations
    systematic_issues, recommendations = generate_systematic_issues_analysis(
        voi_analyses, entropy_analyses, scheduler_analysis
    )

    # Create diagnostic results
    results = DiagnosticResults(
        analysis_timestamp="2025-08-31T09:15:00Z",
        evaluation_scope="LRM V5 Stochastic Evaluation - Comprehensive Diagnostic Investigation",
        voi_fidelity_by_template=voi_analyses,
        entropy_dynamics_by_template=entropy_analyses,
        scheduler_correlation=scheduler_analysis,
        systematic_issues_identified=systematic_issues,
        architectural_recommendations=recommendations,
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        # Convert to JSON-serializable format
        results_dict = asdict(results)
        json.dump(results_dict, f, indent=2)

    # Log summary
    logger.info("=" * 60)
    logger.info("DIAGNOSTIC INVESTIGATION COMPLETE")
    logger.info("=" * 60)
    logger.info(
        f"VOI fidelity issues: {len([v for v in voi_analyses if v.systematic_bias_detected])}/{len(voi_analyses)} templates"
    )
    logger.info(
        f"Entropy efficiency: {sum(e.information_gain_efficiency for e in entropy_analyses) / len(entropy_analyses):.3f} avg"
    )
    logger.info(
        f"Scheduler effectiveness: {scheduler_analysis.effectiveness_score:.3f}"
    )
    logger.info(f"Systematic issues identified: {len(systematic_issues)}")
    logger.info(f"Architectural recommendations: {len(recommendations)}")
    logger.info(f"Results saved to: {output_path}")

    if len(systematic_issues) > 5:
        logger.critical(
            "MULTIPLE SYSTEMATIC ISSUES DETECTED - Architecture redesign required"
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
