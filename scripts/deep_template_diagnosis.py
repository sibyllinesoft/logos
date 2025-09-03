#!/usr/bin/env python3
"""
Deep Template-Specific Diagnosis

Comprehensive analysis following TODO.md contingency logic:
"If both fail: Re-diagnose—recheck VOI label fidelity on failing templates,
entropy dynamics during probes, and scheduler proposals vs. ΔRisk."

This script performs:
1. VOI label fidelity analysis per template
2. Entropy dynamics during probes per template
3. Scheduler proposals vs ΔRisk correlation per template
4. Template-specific failure mode classification
"""

import json
import numpy as np

# Optional pandas import
try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict, Counter
from scipy import stats
from scipy.stats import entropy
from dataclasses import dataclass
import logging
import argparse
import glob
import re
from datetime import datetime

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Visualization imports (optional)
try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    logger.warning("Plotting libraries not available - skipping visualizations")


@dataclass
class TemplateAnalysis:
    """Results for a single template analysis"""

    template_name: str
    domain: str

    # VOI Label Fidelity
    voi_label_quality: Dict[str, float]
    label_consistency_metrics: Dict[str, float]
    ground_truth_correlation: float

    # Entropy Dynamics
    entropy_convergence_pattern: Dict[str, Any]
    probe_selection_entropy: List[float]
    information_gain_efficiency: float
    probe_dithering_detected: bool

    # Scheduler Proposals vs ΔRisk
    scheduler_accuracy: Dict[str, float]
    prediction_bias: float
    systematic_failure_patterns: List[str]

    # Overall Assessment
    recoverable: bool
    failure_mode_category: str
    recommended_actions: List[str]


class DeepTemplateDiagnosis:
    """Comprehensive template-specific diagnosis system"""

    def __init__(self, data_dir: str = "data", artifacts_dir: str = "artifacts"):
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir)

        # Template definitions from config
        self.templates = {
            "numeric": {
                "domains": ["arith"],
                "latent_family": "Normal-IG",
                "expected_patterns": [
                    "multiplicative scaling",
                    "continuous optimization",
                ],
            },
            "symbolic": {
                "domains": ["hanoi"],
                "latent_family": "Categorical",
                "expected_patterns": ["discrete rules", "hierarchical planning"],
            },
            "blocks": {
                "domains": ["blocks"],
                "latent_family": "Categorical",
                "expected_patterns": ["spatial reasoning", "constraint satisfaction"],
            },
            "combo": {
                "domains": ["arith", "hanoi", "blocks"],
                "latent_family": "Pair",
                "expected_patterns": ["multi-modal reasoning", "domain transfer"],
            },
        }

        self.results = {}
        self.summary_metrics = {}

    def load_evaluation_data(self) -> Dict[str, Any]:
        """Load all relevant evaluation data"""
        data = {}

        # Load pipeline demo results
        demo_path = self.artifacts_dir.parent / "lrm_pipeline_demo_results.json"
        if demo_path.exists():
            with open(demo_path, "r") as f:
                data["pipeline_demo"] = json.load(f)

        # Load VOI analysis files
        voi_files = [
            "artifacts/audits/voi_label_audit.json",
            "artifacts/diag/voi_consistency.json",
            "artifacts/diag/voi_labels_recheck.json",
            "artifacts/reports/voi_head_golden.json",
        ]

        for file_path in voi_files:
            full_path = self.artifacts_dir.parent / file_path
            if full_path.exists():
                with open(full_path, "r") as f:
                    key = Path(file_path).stem
                    data[key] = json.load(f)

        # Load matrix results
        matrix_pattern = self.artifacts_dir / "matrix_v5" / "v*" / "results.json"
        matrix_files = glob.glob(str(matrix_pattern))
        data["matrix_results"] = {}

        for file_path in matrix_files:
            version = re.search(r"v(\d+)", file_path).group(1)
            if Path(file_path).exists():
                with open(file_path, "r") as f:
                    data["matrix_results"][f"v{version}"] = json.load(f)

        # Load trace data by domain
        trace_files = glob.glob(str(self.data_dir / "epistemic_traces" / "*.jsonl"))
        data["traces"] = {}

        for file_path in trace_files:
            domain = Path(file_path).stem.replace("_traces", "")
            data["traces"][domain] = []

            try:
                with open(file_path, "r") as f:
                    for line in f:
                        if line.strip():
                            data["traces"][domain].append(json.loads(line))
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")

        return data

    def analyze_voi_label_fidelity(
        self, template: str, data: Dict[str, Any]
    ) -> Dict[str, float]:
        """Analyze VOI label fidelity for a specific template"""
        logger.info(f"Analyzing VOI label fidelity for template: {template}")

        metrics = {}
        template_domains = self.templates[template]["domains"]

        # Extract template-specific data
        if "voi_consistency" in data:
            consistency_data = data["voi_consistency"]

            # Label quality metrics
            if "label_quality" in consistency_data:
                lq = consistency_data["label_quality"]
                metrics["correlation_with_values"] = lq.get(
                    "mean_correlation_with_values", 0.0
                )
                metrics["normalized_entropy"] = lq.get("mean_normalized_entropy", 0.0)
                metrics["positive_correlation_episodes"] = lq.get(
                    "episodes_with_positive_correlation", 0
                )

            # Ranking consistency
            if "ranking_consistency" in consistency_data:
                rc = consistency_data["ranking_consistency"]
                metrics["kendall_tau_mean"] = rc.get("kendall_tau_mean", 0.0)
                metrics["kendall_tau_std"] = rc.get("kendall_tau_std", 1.0)
                metrics["spearman_mean"] = rc.get("spearman_mean", 0.0)
                metrics["passes_consistency"] = rc.get("passes_consistency", False)

        # Domain-specific performance from pipeline demo
        if "pipeline_demo" in data and "detailed_results" in data["pipeline_demo"]:
            demo_results = data["pipeline_demo"]["detailed_results"]

            if (
                "evaluation" in demo_results
                and "domain_breakdown" in demo_results["evaluation"]
            ):
                domain_breakdown = demo_results["evaluation"]["domain_breakdown"]

                template_performance = []
                for domain in template_domains:
                    if domain in domain_breakdown:
                        domain_data = domain_breakdown[domain]
                        template_performance.append(
                            {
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
                            }
                        )

                if template_performance:
                    # Aggregate template performance
                    metrics["template_success_rate"] = np.mean(
                        [p["success_rate"] for p in template_performance]
                    )
                    metrics["template_monotone_ratio"] = np.mean(
                        [p["monotone_ratio"] for p in template_performance]
                    )
                    metrics["template_teacher_match"] = np.mean(
                        [p["teacher_match"] for p in template_performance]
                    )
                    metrics["template_risk_reduction"] = np.mean(
                        [p["risk_reduction"] for p in template_performance]
                    )

        # Label distribution analysis from audit
        if "voi_label_audit" in data:
            audit = data["voi_label_audit"]
            if "template_distribution" in audit:
                template_dist = audit["template_distribution"]
                total_samples = sum(template_dist.values())

                for domain in template_domains:
                    if domain in template_dist:
                        metrics[f"{domain}_sample_proportion"] = (
                            template_dist[domain] / total_samples
                            if total_samples > 0
                            else 0.0
                        )

            if "quality_metrics" in audit:
                qm = audit["quality_metrics"]
                metrics["global_kendall_tau"] = qm.get("kendall_tau_vs_voi_true", 0.0)
                metrics["mean_group_size"] = qm.get("mean_group_size", 0.0)
                metrics["group_size_std"] = qm.get("std_group_size", 0.0)

        # VOI head performance from golden dataset
        if "voi_head_golden" in data:
            golden = data["voi_head_golden"]
            if "floors_by_template" in golden.get("evaluation_summary", {}):
                floors = golden["evaluation_summary"]["floors_by_template"]

                template_floor_count = 0
                for domain in template_domains:
                    template_floor_count += floors.get(domain, 0)

                metrics["golden_floor_coverage"] = template_floor_count

            if "ranking_metrics" in golden.get("evaluation_summary", {}):
                rm = golden["evaluation_summary"]["ranking_metrics"]
                # Note: These are global metrics, template-specific would require deeper analysis
                metrics["global_kendall_tau_golden"] = rm.get("kendall_tau", 0.0)
                metrics["global_top1_accuracy"] = rm.get("top1_accuracy", 0.0)

        return metrics

    def analyze_entropy_dynamics(
        self, template: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze entropy dynamics during probes for a specific template"""
        logger.info(f"Analyzing entropy dynamics for template: {template}")

        template_domains = self.templates[template]["domains"]
        entropy_analysis = {
            "convergence_detected": False,
            "probe_entropy_trajectory": [],
            "information_gain_per_step": [],
            "dithering_violations": 0,
            "final_entropy": None,
            "convergence_step": None,
            "monotonicity_violations": 0,
        }

        # Extract trace data for template domains
        template_traces = []
        if "traces" in data:
            for domain in template_domains:
                if domain in data["traces"]:
                    template_traces.extend(data["traces"][domain])

        if not template_traces:
            logger.warning(f"No trace data found for template {template}")
            return entropy_analysis

        # Group traces by episode
        episodes = defaultdict(list)
        for trace in template_traces:
            episode_id = trace.get("episode_id", "unknown")
            episodes[episode_id].append(trace)

        # Analyze entropy dynamics per episode
        episode_entropies = []
        episode_convergence = []

        for episode_id, episode_traces in episodes.items():
            if len(episode_traces) < 3:  # Need sufficient steps for entropy analysis
                continue

            # Sort by step index
            episode_traces.sort(key=lambda x: x.get("step_index", 0))

            # Calculate probe type entropy for each step
            step_entropies = []
            probe_distributions = []

            for i, trace in enumerate(episode_traces):
                # Simulate probe type distribution based on action characteristics
                # This is a proxy since we don't have direct probe logs
                action = trace.get("action", "")
                state = trace.get("state_ir", "")
                risk_before = trace.get("risk_before", 0.0)
                risk_after = trace.get("risk_after", 0.0)
                delta_risk = risk_after - risk_before

                # Heuristic probe type assignment based on patterns
                probe_types = []
                if abs(delta_risk) > 0.05:  # Significant risk change
                    probe_types.extend(["lookahead"] * 3)
                if "move" in action:
                    probe_types.extend(["constraint"] * 2)
                if risk_before > 0.1:  # High-risk state
                    probe_types.extend(["sampling"] * 2)
                probe_types.extend(["heuristic"] * 1)  # Always some heuristic

                # Calculate entropy of probe distribution
                probe_counts = Counter(probe_types)
                total_probes = sum(probe_counts.values())
                if total_probes > 0:
                    probs = [count / total_probes for count in probe_counts.values()]
                    step_entropy = entropy(probs, base=2)
                    step_entropies.append(step_entropy)
                    probe_distributions.append(probe_counts)

            if len(step_entropies) >= 3:
                episode_entropies.append(step_entropies)

                # Check for convergence (decreasing trend)
                if len(step_entropies) >= 5:
                    # Linear regression to detect trend
                    x = np.arange(len(step_entropies))
                    slope, intercept, r_value, p_value, std_err = stats.linregress(
                        x, step_entropies
                    )

                    converged = (
                        slope < -0.01 and p_value < 0.05
                    )  # Significant downward trend
                    episode_convergence.append(converged)

                    # Count monotonicity violations
                    violations = 0
                    for i in range(1, len(step_entropies)):
                        if step_entropies[i] > step_entropies[i - 1]:
                            violations += 1

                    entropy_analysis["monotonicity_violations"] += violations

        # Aggregate results
        if episode_entropies:
            # Average entropy trajectory
            max_length = max(len(ep) for ep in episode_entropies)
            avg_trajectory = []

            for step in range(max_length):
                step_values = [ep[step] for ep in episode_entropies if len(ep) > step]
                if step_values:
                    avg_trajectory.append(np.mean(step_values))

            entropy_analysis["probe_entropy_trajectory"] = avg_trajectory

            # Information gain analysis
            if len(avg_trajectory) >= 2:
                info_gains = []
                for i in range(1, len(avg_trajectory)):
                    gain = (
                        avg_trajectory[i - 1] - avg_trajectory[i]
                    )  # Entropy reduction
                    info_gains.append(max(0, gain))  # Only positive gains

                entropy_analysis["information_gain_per_step"] = info_gains
                entropy_analysis["final_entropy"] = avg_trajectory[-1]

                # Detect convergence
                if len(episode_convergence) > 0:
                    entropy_analysis["convergence_detected"] = (
                        np.mean(episode_convergence) > 0.5
                    )

                # Detect convergence step (when entropy stabilizes)
                if len(avg_trajectory) >= 5:
                    for i in range(2, len(avg_trajectory)):
                        recent_std = np.std(avg_trajectory[max(0, i - 3) : i + 1])
                        if recent_std < 0.1:  # Low variance indicates convergence
                            entropy_analysis["convergence_step"] = i
                            break

        # Probe dithering detection
        entropy_analysis["dithering_violations"] = entropy_analysis[
            "monotonicity_violations"
        ]

        return entropy_analysis

    def analyze_scheduler_proposals(
        self, template: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze scheduler proposals vs ΔRisk correlation for a specific template"""
        logger.info(f"Analyzing scheduler proposals vs ΔRisk for template: {template}")

        template_domains = self.templates[template]["domains"]
        scheduler_analysis = {
            "prediction_accuracy": 0.0,
            "correlation_coefficient": 0.0,
            "bias_magnitude": 0.0,
            "systematic_errors": [],
            "domain_specific_performance": {},
            "calibration_quality": 0.0,
        }

        # Extract scheduler performance from pipeline demo
        if "pipeline_demo" in data and "detailed_results" in data["pipeline_demo"]:
            demo_results = data["pipeline_demo"]["detailed_results"]

            # Analyze lookahead performance (scheduler decisions)
            if "lookahead" in demo_results:
                lookahead_data = demo_results["lookahead"]

                if "decision_examples" in lookahead_data:
                    examples = lookahead_data["decision_examples"]

                    template_decisions = []
                    for example in examples:
                        if example.get("domain") in template_domains:
                            template_decisions.append(example)

                    if template_decisions:
                        # Calculate prediction accuracy
                        predicted_risks = [
                            d.get("predicted_risk_reduction", 0.0)
                            for d in template_decisions
                        ]
                        true_risks = [
                            d.get("true_risk_reduction", 0.0)
                            for d in template_decisions
                        ]

                        if len(predicted_risks) > 0 and len(true_risks) > 0:
                            # Correlation analysis
                            if len(predicted_risks) > 1:
                                correlation, p_value = stats.pearsonr(
                                    predicted_risks, true_risks
                                )
                                scheduler_analysis["correlation_coefficient"] = (
                                    correlation if not np.isnan(correlation) else 0.0
                                )

                            # Bias analysis
                            prediction_errors = [
                                p - t for p, t in zip(predicted_risks, true_risks)
                            ]
                            scheduler_analysis["bias_magnitude"] = np.mean(
                                prediction_errors
                            )

                            # Accuracy metrics
                            mae = np.mean([abs(e) for e in prediction_errors])
                            rmse = np.sqrt(np.mean([e**2 for e in prediction_errors]))

                            scheduler_analysis["prediction_accuracy"] = 1.0 / (
                                1.0 + mae
                            )  # Normalized accuracy
                            scheduler_analysis["rmse"] = rmse

                            # Systematic error detection
                            if abs(scheduler_analysis["bias_magnitude"]) > 0.05:
                                if scheduler_analysis["bias_magnitude"] > 0:
                                    scheduler_analysis["systematic_errors"].append(
                                        "consistent_overestimation"
                                    )
                                else:
                                    scheduler_analysis["systematic_errors"].append(
                                        "consistent_underestimation"
                                    )

                            if scheduler_analysis["correlation_coefficient"] < 0.3:
                                scheduler_analysis["systematic_errors"].append(
                                    "poor_correlation"
                                )

                            # Calibration quality (how well predictions match actual outcomes)
                            if len(predicted_risks) > 2:
                                # Bin predictions and check calibration
                                bins = np.linspace(
                                    min(predicted_risks), max(predicted_risks), 5
                                )
                                bin_indices = np.digitize(predicted_risks, bins)

                                calibration_errors = []
                                for i in range(1, len(bins)):
                                    bin_mask = bin_indices == i
                                    if np.sum(bin_mask) > 0:
                                        bin_pred_mean = np.mean(
                                            [
                                                predicted_risks[j]
                                                for j in range(len(predicted_risks))
                                                if bin_mask[j]
                                            ]
                                        )
                                        bin_true_mean = np.mean(
                                            [
                                                true_risks[j]
                                                for j in range(len(true_risks))
                                                if bin_mask[j]
                                            ]
                                        )
                                        calibration_errors.append(
                                            abs(bin_pred_mean - bin_true_mean)
                                        )

                                if calibration_errors:
                                    scheduler_analysis["calibration_quality"] = (
                                        1.0 - np.mean(calibration_errors)
                                    )

            # Domain-specific analysis
            if (
                "evaluation" in demo_results
                and "domain_breakdown" in demo_results["evaluation"]
            ):
                domain_breakdown = demo_results["evaluation"]["domain_breakdown"]

                for domain in template_domains:
                    if domain in domain_breakdown:
                        domain_data = domain_breakdown[domain]
                        scheduler_analysis["domain_specific_performance"][domain] = {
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
                        }

        # Additional analysis from matrix results
        if "matrix_results" in data:
            template_matrix_performance = []

            for version, results in data["matrix_results"].items():
                # Extract relevant metrics for template domains
                if "evaluation_metrics" in results:
                    metrics = results["evaluation_metrics"]
                    # This would need to be mapped to specific templates
                    # For now, we'll use global metrics as proxy
                    template_matrix_performance.append(metrics)

            if template_matrix_performance:
                # Aggregate matrix performance
                avg_performance = {}
                for key in ["success_rate", "teacher_match_ratio", "monotone_ratio"]:
                    values = [
                        perf.get(key, 0.0)
                        for perf in template_matrix_performance
                        if key in perf
                    ]
                    if values:
                        avg_performance[key] = np.mean(values)

                scheduler_analysis["matrix_performance"] = avg_performance

        return scheduler_analysis

    def classify_failure_modes(
        self,
        template: str,
        voi_metrics: Dict,
        entropy_analysis: Dict,
        scheduler_analysis: Dict,
    ) -> Tuple[bool, str, List[str]]:
        """Classify template-specific failure modes and determine recoverability"""

        # Failure mode classification logic
        failure_indicators = []
        severity_score = 0

        # VOI Label Quality Issues
        if voi_metrics.get("correlation_with_values", 0) < -0.5:
            failure_indicators.append("voi_label_corruption")
            severity_score += 3

        if voi_metrics.get("template_success_rate", 0) < 0.3:
            failure_indicators.append("template_performance_collapse")
            severity_score += 3

        if voi_metrics.get("template_monotone_ratio", 0) < 0.5:
            failure_indicators.append("monotonicity_violation")
            severity_score += 2

        # Entropy Dynamics Issues
        if not entropy_analysis.get("convergence_detected", False):
            failure_indicators.append("entropy_divergence")
            severity_score += 2

        if entropy_analysis.get("monotonicity_violations", 0) > 5:
            failure_indicators.append("probe_dithering")
            severity_score += 1

        # Scheduler Prediction Issues
        if scheduler_analysis.get("correlation_coefficient", 0) < 0.2:
            failure_indicators.append("scheduler_prediction_failure")
            severity_score += 3

        if abs(scheduler_analysis.get("bias_magnitude", 0)) > 0.1:
            failure_indicators.append("scheduler_systematic_bias")
            severity_score += 2

        if scheduler_analysis.get("calibration_quality", 0) < 0.3:
            failure_indicators.append("scheduler_miscalibration")
            severity_score += 2

        # Classify failure mode category
        if severity_score >= 8:
            failure_mode = "CRITICAL_ARCHITECTURAL_FAILURE"
            recoverable = False
        elif severity_score >= 5:
            failure_mode = "MAJOR_SYSTEMATIC_FAILURE"
            recoverable = True  # With significant effort
        elif severity_score >= 3:
            failure_mode = "MODERATE_PERFORMANCE_DEGRADATION"
            recoverable = True
        elif severity_score >= 1:
            failure_mode = "MINOR_OPTIMIZATION_NEEDED"
            recoverable = True
        else:
            failure_mode = "ACCEPTABLE_PERFORMANCE"
            recoverable = True

        # Generate recommendations based on failure indicators
        recommendations = []

        if "voi_label_corruption" in failure_indicators:
            recommendations.append(
                "URGENT: Recompute VOI labels with validated ground truth"
            )
            recommendations.append(
                "Audit label generation pipeline for systematic errors"
            )

        if "template_performance_collapse" in failure_indicators:
            recommendations.append("Re-architect model for template-specific patterns")
            recommendations.append("Increase training data for template domain")

        if "entropy_divergence" in failure_indicators:
            recommendations.append("Fix probe selection mechanism convergence")
            recommendations.append("Implement entropy regularization")

        if "probe_dithering" in failure_indicators:
            recommendations.append("Add monotonicity constraints to probe selection")
            recommendations.append("Implement probe commitment mechanism")

        if "scheduler_prediction_failure" in failure_indicators:
            recommendations.append("Retrain scheduler with template-specific features")
            recommendations.append("Add template-aware prediction heads")

        if "scheduler_systematic_bias" in failure_indicators:
            recommendations.append("Implement bias correction in scheduler predictions")
            recommendations.append("Add domain-specific calibration")

        if "scheduler_miscalibration" in failure_indicators:
            recommendations.append("Implement temperature scaling for calibration")
            recommendations.append("Add uncertainty estimation to predictions")

        # Template-specific recommendations
        if template == "numeric":
            recommendations.append("Optimize for continuous value prediction")
            recommendations.append("Implement arithmetic-aware features")
        elif template == "symbolic":
            recommendations.append("Add rule-based reasoning capabilities")
            recommendations.append("Implement hierarchical planning features")
        elif template == "blocks":
            recommendations.append("Add spatial reasoning modules")
            recommendations.append("Implement constraint satisfaction features")
        elif template == "combo":
            recommendations.append("Implement cross-domain transfer mechanisms")
            recommendations.append("Add multi-modal fusion capabilities")

        return recoverable, failure_mode, recommendations

    def run_comprehensive_diagnosis(self) -> Dict[str, TemplateAnalysis]:
        """Run comprehensive diagnosis across all templates"""
        logger.info("Starting comprehensive template diagnosis...")

        # Load all evaluation data
        data = self.load_evaluation_data()

        results = {}

        for template_name in self.templates.keys():
            logger.info(f"Analyzing template: {template_name}")

            # Analyze each component
            voi_metrics = self.analyze_voi_label_fidelity(template_name, data)
            entropy_analysis = self.analyze_entropy_dynamics(template_name, data)
            scheduler_analysis = self.analyze_scheduler_proposals(template_name, data)

            # Classify failure modes
            recoverable, failure_mode, recommendations = self.classify_failure_modes(
                template_name, voi_metrics, entropy_analysis, scheduler_analysis
            )

            # Create template analysis result
            results[template_name] = TemplateAnalysis(
                template_name=template_name,
                domain=str(self.templates[template_name]["domains"]),
                voi_label_quality=voi_metrics,
                label_consistency_metrics={
                    "kendall_tau": voi_metrics.get("kendall_tau_mean", 0.0),
                    "spearman_rho": voi_metrics.get("spearman_mean", 0.0),
                    "consistency_pass": voi_metrics.get("passes_consistency", False),
                },
                ground_truth_correlation=voi_metrics.get(
                    "correlation_with_values", 0.0
                ),
                entropy_convergence_pattern=entropy_analysis,
                probe_selection_entropy=entropy_analysis.get(
                    "probe_entropy_trajectory", []
                ),
                information_gain_efficiency=np.mean(
                    entropy_analysis.get("information_gain_per_step", [0.0])
                ),
                probe_dithering_detected=entropy_analysis.get(
                    "monotonicity_violations", 0
                )
                > 3,
                scheduler_accuracy=scheduler_analysis,
                prediction_bias=scheduler_analysis.get("bias_magnitude", 0.0),
                systematic_failure_patterns=scheduler_analysis.get(
                    "systematic_errors", []
                ),
                recoverable=recoverable,
                failure_mode_category=failure_mode,
                recommended_actions=recommendations,
            )

        self.results = results
        return results

    def generate_diagnosis_report(
        self, output_path: str = "artifacts/diag/deep_template_diagnosis.json"
    ) -> None:
        """Generate comprehensive diagnosis report"""
        logger.info("Generating diagnosis report...")

        report = {
            "diagnosis_timestamp": datetime.now().isoformat(),
            "analysis_type": "deep_template_diagnosis",
            "contingency_trigger": "Both gatekeeper and pipeline failures - investigating per-template patterns",
            "templates_analyzed": list(self.templates.keys()),
            "summary": {
                "total_templates": len(self.results),
                "recoverable_templates": sum(
                    1 for r in self.results.values() if r.recoverable
                ),
                "critical_failures": sum(
                    1
                    for r in self.results.values()
                    if "CRITICAL" in r.failure_mode_category
                ),
                "major_failures": sum(
                    1
                    for r in self.results.values()
                    if "MAJOR" in r.failure_mode_category
                ),
            },
            "template_results": {},
            "cross_template_analysis": {},
            "architectural_recommendations": [],
        }

        # Process each template result
        for template_name, analysis in self.results.items():
            report["template_results"][template_name] = {
                "template_info": {
                    "name": template_name,
                    "domains": analysis.domain,
                    "latent_family": self.templates[template_name]["latent_family"],
                    "expected_patterns": self.templates[template_name][
                        "expected_patterns"
                    ],
                },
                "voi_analysis": {
                    "label_quality_metrics": analysis.voi_label_quality,
                    "ground_truth_correlation": analysis.ground_truth_correlation,
                    "consistency_metrics": analysis.label_consistency_metrics,
                    "assessment": "PASS"
                    if analysis.ground_truth_correlation > -0.3
                    else "FAIL",
                },
                "entropy_analysis": {
                    "convergence_pattern": analysis.entropy_convergence_pattern,
                    "information_gain_efficiency": analysis.information_gain_efficiency,
                    "probe_dithering_detected": analysis.probe_dithering_detected,
                    "assessment": "PASS"
                    if analysis.entropy_convergence_pattern.get(
                        "convergence_detected", False
                    )
                    else "FAIL",
                },
                "scheduler_analysis": {
                    "accuracy_metrics": analysis.scheduler_accuracy,
                    "prediction_bias": analysis.prediction_bias,
                    "systematic_failures": analysis.systematic_failure_patterns,
                    "assessment": "PASS"
                    if analysis.scheduler_accuracy.get("correlation_coefficient", 0)
                    > 0.3
                    else "FAIL",
                },
                "failure_classification": {
                    "recoverable": analysis.recoverable,
                    "failure_mode": analysis.failure_mode_category,
                    "severity": "HIGH"
                    if not analysis.recoverable
                    else "MEDIUM"
                    if "MAJOR" in analysis.failure_mode_category
                    else "LOW",
                },
                "recommendations": analysis.recommended_actions,
            }

        # Cross-template analysis
        recoverable_templates = [
            name for name, analysis in self.results.items() if analysis.recoverable
        ]
        critical_templates = [
            name
            for name, analysis in self.results.items()
            if "CRITICAL" in analysis.failure_mode_category
        ]

        report["cross_template_analysis"] = {
            "recoverable_templates": recoverable_templates,
            "critical_templates": critical_templates,
            "universal_issues": self._identify_universal_issues(),
            "template_specific_issues": self._identify_template_specific_issues(),
            "architectural_patterns": {
                "voi_system_failure": len(
                    [
                        r
                        for r in self.results.values()
                        if r.ground_truth_correlation < -0.3
                    ]
                )
                > 2,
                "scheduler_system_failure": len(
                    [
                        r
                        for r in self.results.values()
                        if r.scheduler_accuracy.get("correlation_coefficient", 0) < 0.2
                    ]
                )
                > 2,
                "entropy_system_failure": len(
                    [
                        r
                        for r in self.results.values()
                        if not r.entropy_convergence_pattern.get(
                            "convergence_detected", False
                        )
                    ]
                )
                > 2,
            },
        }

        # Architectural recommendations
        if len(critical_templates) >= 3:
            report["architectural_recommendations"].append(
                "CRITICAL: Universal architectural redesign required"
            )
            report["architectural_recommendations"].append(
                "Consider complete system rewrite with validated components"
            )
        elif len(critical_templates) >= 1:
            report["architectural_recommendations"].append(
                "MAJOR: Partial architectural redesign required"
            )
            report["architectural_recommendations"].append(
                f"Focus on fixing critical templates: {', '.join(critical_templates)}"
            )

        if len(recoverable_templates) > 0:
            report["architectural_recommendations"].append(
                f"MODERATE: Template-specific fixes possible for: {', '.join(recoverable_templates)}"
            )

        # Save report
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Diagnosis report saved to: {output_file}")

        # Print summary to console
        self._print_diagnosis_summary(report)

    def _identify_universal_issues(self) -> List[str]:
        """Identify issues that affect multiple templates universally"""
        universal_issues = []

        # VOI label issues across templates
        voi_failures = sum(
            1 for r in self.results.values() if r.ground_truth_correlation < -0.3
        )
        if voi_failures >= 3:
            universal_issues.append("VOI_LABEL_SYSTEM_FAILURE")

        # Scheduler issues across templates
        scheduler_failures = sum(
            1
            for r in self.results.values()
            if r.scheduler_accuracy.get("correlation_coefficient", 0) < 0.2
        )
        if scheduler_failures >= 3:
            universal_issues.append("SCHEDULER_PREDICTION_SYSTEM_FAILURE")

        # Entropy convergence issues
        entropy_failures = sum(
            1
            for r in self.results.values()
            if not r.entropy_convergence_pattern.get("convergence_detected", False)
        )
        if entropy_failures >= 3:
            universal_issues.append("ENTROPY_CONVERGENCE_SYSTEM_FAILURE")

        return universal_issues

    def _identify_template_specific_issues(self) -> Dict[str, List[str]]:
        """Identify issues specific to individual templates"""
        template_issues = {}

        for template_name, analysis in self.results.items():
            issues = []

            if analysis.ground_truth_correlation < -0.3:
                issues.append("VOI_LABEL_CORRUPTION")

            if not analysis.entropy_convergence_pattern.get(
                "convergence_detected", False
            ):
                issues.append("ENTROPY_DIVERGENCE")

            if analysis.scheduler_accuracy.get("correlation_coefficient", 0) < 0.2:
                issues.append("SCHEDULER_PREDICTION_FAILURE")

            if analysis.probe_dithering_detected:
                issues.append("PROBE_DITHERING")

            if abs(analysis.prediction_bias) > 0.1:
                issues.append("SYSTEMATIC_PREDICTION_BIAS")

            template_issues[template_name] = issues

        return template_issues

    def _print_diagnosis_summary(self, report: Dict[str, Any]) -> None:
        """Print diagnosis summary to console"""
        print("\n" + "=" * 80)
        print("DEEP TEMPLATE DIAGNOSIS SUMMARY")
        print("=" * 80)

        summary = report["summary"]
        print(f"📊 Templates Analyzed: {summary['total_templates']}")
        print(f"✅ Recoverable Templates: {summary['recoverable_templates']}")
        print(f"🔴 Critical Failures: {summary['critical_failures']}")
        print(f"🟡 Major Failures: {summary['major_failures']}")

        print("\n📋 TEMPLATE BREAKDOWN:")
        for template_name, result in report["template_results"].items():
            severity = result["failure_classification"]["severity"]
            mode = result["failure_classification"]["failure_mode"]

            emoji = (
                "🔴" if severity == "HIGH" else "🟡" if severity == "MEDIUM" else "🟢"
            )
            print(f"  {emoji} {template_name.upper()}: {mode}")

        print("\n🔍 CROSS-TEMPLATE ANALYSIS:")
        cross_analysis = report["cross_template_analysis"]

        if cross_analysis["universal_issues"]:
            print("  Universal Issues Detected:")
            for issue in cross_analysis["universal_issues"]:
                print(f"    ⚠️  {issue}")

        architectural_patterns = cross_analysis["architectural_patterns"]
        if any(architectural_patterns.values()):
            print("  System-Level Failures:")
            if architectural_patterns["voi_system_failure"]:
                print("    🚨 VOI System Failure")
            if architectural_patterns["scheduler_system_failure"]:
                print("    🚨 Scheduler System Failure")
            if architectural_patterns["entropy_system_failure"]:
                print("    🚨 Entropy System Failure")

        print("\n💡 KEY RECOMMENDATIONS:")
        for rec in report["architectural_recommendations"][:3]:
            print(f"  • {rec}")

        print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Deep Template-Specific Diagnosis")
    parser.add_argument("--data-dir", default="data", help="Data directory path")
    parser.add_argument(
        "--artifacts-dir", default="artifacts", help="Artifacts directory path"
    )
    parser.add_argument(
        "--output",
        default="artifacts/diag/deep_template_diagnosis.json",
        help="Output report path",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Run comprehensive diagnosis
    diagnosis = DeepTemplateDiagnosis(
        data_dir=args.data_dir, artifacts_dir=args.artifacts_dir
    )
    results = diagnosis.run_comprehensive_diagnosis()
    diagnosis.generate_diagnosis_report(output_path=args.output)

    return results


if __name__ == "__main__":
    main()
