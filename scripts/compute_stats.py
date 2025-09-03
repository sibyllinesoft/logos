#!/usr/bin/env python3
"""
Statistical Analysis for L24/L12 Experimental Results
Implements comprehensive statistical validation with BCa confidence intervals.

Based on TODO.md requirements:
- Bootstrap sampling with 10,000 iterations
- BCa (bias-corrected and accelerated) confidence intervals
- FDR (False Discovery Rate) control within metric families
- Effect size calculations
- Statistical validation for success criteria
"""

import argparse
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import logging
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class StatisticalTest:
    """Results of a statistical test."""

    metric_name: str
    test_type: str
    statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: Optional[float]
    interpretation: str
    significant: bool


@dataclass
class BCaResult:
    """BCa confidence interval result."""

    metric_name: str
    mean: float
    lower_bound: float
    upper_bound: float
    confidence_level: float
    bias_correction: float
    acceleration: float
    bootstrap_samples: int


class StatisticalAnalyzer:
    """Comprehensive statistical analysis for experimental results."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.bootstrap_samples = config.get("bootstrap_iterations", 10000)
        self.confidence_level = config.get("confidence_level", 0.95)
        self.fdr_alpha = config.get("fdr_alpha", 0.05)
        self.random_seed = config.get("random_seed", 42)

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Set random seed for reproducibility
        np.random.seed(self.random_seed)

    def compute_bca_confidence_interval(
        self,
        data: np.ndarray,
        statistic_func: callable = np.mean,
        confidence_level: Optional[float] = None,
    ) -> BCaResult:
        """
        Compute bias-corrected and accelerated (BCa) confidence interval.

        Args:
            data: Sample data
            statistic_func: Function to compute statistic (default: mean)
            confidence_level: Confidence level (default: self.confidence_level)

        Returns:
            BCaResult with confidence interval and diagnostic information
        """
        if confidence_level is None:
            confidence_level = self.confidence_level

        n = len(data)
        if n < 2:
            return BCaResult(
                metric_name="insufficient_data",
                mean=float(data[0]) if len(data) > 0 else 0.0,
                lower_bound=float(data[0]) if len(data) > 0 else 0.0,
                upper_bound=float(data[0]) if len(data) > 0 else 0.0,
                confidence_level=confidence_level,
                bias_correction=0.0,
                acceleration=0.0,
                bootstrap_samples=0,
            )

        # Original statistic
        original_stat = statistic_func(data)

        # Bootstrap resampling
        bootstrap_stats = []
        for _ in range(self.bootstrap_samples):
            bootstrap_sample = np.random.choice(data, size=n, replace=True)
            bootstrap_stats.append(statistic_func(bootstrap_sample))

        bootstrap_stats = np.array(bootstrap_stats)

        # Bias correction (z0)
        proportion_less = (bootstrap_stats < original_stat).mean()
        # Handle edge cases
        if proportion_less == 0:
            proportion_less = 0.5 / len(bootstrap_stats)
        elif proportion_less == 1:
            proportion_less = 1 - 0.5 / len(bootstrap_stats)

        z0 = stats.norm.ppf(proportion_less)

        # Acceleration parameter (a) using jackknife
        jackknife_stats = []
        for i in range(n):
            jackknife_sample = np.delete(data, i)
            if len(jackknife_sample) > 0:
                jackknife_stats.append(statistic_func(jackknife_sample))

        if len(jackknife_stats) > 1:
            jackknife_mean = np.mean(jackknife_stats)
            numerator = np.sum((jackknife_mean - jackknife_stats) ** 3)
            denominator = 6 * (np.sum((jackknife_mean - jackknife_stats) ** 2)) ** (
                3 / 2
            )

            if denominator != 0:
                a = numerator / denominator
            else:
                a = 0.0
        else:
            a = 0.0

        # BCa confidence interval
        alpha = 1 - confidence_level
        z_alpha_2 = stats.norm.ppf(alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)

        # Calculate alpha levels for BCa
        try:
            alpha1_denom = 1 - a * (z0 + z_alpha_2)
            alpha2_denom = 1 - a * (z0 + z_1_alpha_2)

            if alpha1_denom != 0 and alpha2_denom != 0:
                alpha1 = stats.norm.cdf(z0 + (z0 + z_alpha_2) / alpha1_denom)
                alpha2 = stats.norm.cdf(z0 + (z0 + z_1_alpha_2) / alpha2_denom)
            else:
                # Fallback to percentile method
                alpha1 = alpha / 2
                alpha2 = 1 - alpha / 2
        except:
            # Fallback to percentile method
            alpha1 = alpha / 2
            alpha2 = 1 - alpha / 2

        # Ensure alpha values are valid
        alpha1 = max(0, min(1, alpha1))
        alpha2 = max(0, min(1, alpha2))

        lower = np.percentile(bootstrap_stats, 100 * alpha1)
        upper = np.percentile(bootstrap_stats, 100 * alpha2)

        return BCaResult(
            metric_name="computed",
            mean=float(original_stat),
            lower_bound=float(lower),
            upper_bound=float(upper),
            confidence_level=confidence_level,
            bias_correction=float(z0),
            acceleration=float(a),
            bootstrap_samples=self.bootstrap_samples,
        )

    def compute_effect_size(
        self,
        group1: np.ndarray,
        group2: Optional[np.ndarray] = None,
        effect_type: str = "cohens_d",
    ) -> Dict[str, float]:
        """
        Compute effect sizes.

        Args:
            group1: First group (or single group for one-sample tests)
            group2: Second group (optional, for two-sample tests)
            effect_type: Type of effect size to compute

        Returns:
            Dictionary with effect size metrics
        """
        result = {}

        if effect_type == "cohens_d":
            if group2 is not None:
                # Two-sample Cohen's d
                n1, n2 = len(group1), len(group2)
                pooled_std = np.sqrt(
                    (
                        (n1 - 1) * np.var(group1, ddof=1)
                        + (n2 - 1) * np.var(group2, ddof=1)
                    )
                    / (n1 + n2 - 2)
                )
                cohens_d = (
                    (np.mean(group1) - np.mean(group2)) / pooled_std
                    if pooled_std != 0
                    else 0
                )
                result["cohens_d"] = float(cohens_d)
            else:
                # One-sample Cohen's d (comparing to zero)
                cohens_d = (
                    np.mean(group1) / np.std(group1, ddof=1)
                    if np.std(group1, ddof=1) != 0
                    else 0
                )
                result["cohens_d"] = float(cohens_d)

            # Interpretation
            abs_d = abs(result["cohens_d"])
            if abs_d < 0.2:
                result["interpretation"] = "negligible"
            elif abs_d < 0.5:
                result["interpretation"] = "small"
            elif abs_d < 0.8:
                result["interpretation"] = "medium"
            else:
                result["interpretation"] = "large"

        elif effect_type == "glass_delta":
            if group2 is not None:
                # Glass's delta (using control group std)
                glass_delta = (
                    (np.mean(group1) - np.mean(group2)) / np.std(group2, ddof=1)
                    if np.std(group2, ddof=1) != 0
                    else 0
                )
                result["glass_delta"] = float(glass_delta)

        elif effect_type == "hedges_g":
            if group2 is not None:
                # Hedges' g (bias-corrected Cohen's d)
                n1, n2 = len(group1), len(group2)
                cohens_d = result.get("cohens_d", 0)
                correction_factor = 1 - (3 / (4 * (n1 + n2) - 9))
                hedges_g = cohens_d * correction_factor
                result["hedges_g"] = float(hedges_g)

        return result

    def control_false_discovery_rate(
        self,
        p_values: List[float],
        metric_names: List[str],
        method: str = "benjamini_hochberg",
    ) -> Dict[str, Dict[str, Any]]:
        """
        Control False Discovery Rate (FDR) using Benjamini-Hochberg procedure.

        Args:
            p_values: List of p-values
            metric_names: Names of metrics corresponding to p-values
            method: FDR control method

        Returns:
            Dictionary with FDR-adjusted results
        """
        if not p_values:
            return {}

        n = len(p_values)

        if method == "benjamini_hochberg":
            # Sort p-values with original indices
            sorted_indices = np.argsort(p_values)
            sorted_p_values = np.array(p_values)[sorted_indices]

            # Compute adjusted p-values
            adjusted_p_values = np.full(n, 1.0)
            for i in range(n - 1, -1, -1):
                if i == n - 1:
                    adjusted_p_values[sorted_indices[i]] = sorted_p_values[i]
                else:
                    adjusted_p_values[sorted_indices[i]] = min(
                        adjusted_p_values[sorted_indices[i + 1]],
                        sorted_p_values[i] * n / (i + 1),
                    )

            # Determine significance with FDR control
            results = {}
            for i, (p_val, adj_p_val, name) in enumerate(
                zip(p_values, adjusted_p_values, metric_names)
            ):
                results[name] = {
                    "original_p_value": float(p_val),
                    "adjusted_p_value": float(adj_p_val),
                    "significant": adj_p_val < self.fdr_alpha,
                    "rank": int(np.where(sorted_indices == i)[0][0] + 1),
                    "critical_value": self.fdr_alpha
                    * (np.where(sorted_indices == i)[0][0] + 1)
                    / n,
                }

        return results

    def analyze_experimental_results(
        self, l24_results: List[Dict[str, Any]], l12_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Comprehensive statistical analysis of L24 and L12 experimental results.

        Args:
            l24_results: Results from L24 matrix
            l12_results: Results from L12 effort sweep

        Returns:
            Complete statistical analysis
        """
        self.logger.info("Starting comprehensive statistical analysis")

        analysis = {
            "l24_analysis": self.analyze_l24_results(l24_results),
            "l12_analysis": self.analyze_l12_results(l12_results),
            "comparative_analysis": self.compare_l24_l12_results(
                l24_results, l12_results
            ),
            "meta_analysis": self.perform_meta_analysis(l24_results, l12_results),
        }

        return analysis

    def analyze_l24_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze L24 matrix results with BCa confidence intervals."""
        if not results:
            return {}

        self.logger.info("Analyzing L24 matrix results")

        # Extract successful results
        successful_results = [r for r in results if r.get("success", False)]

        if not successful_results:
            return {"error": "No successful L24 results"}

        # Define metric families for FDR control
        metric_families = {
            "utility": ["utility_mean", "eventlog_utility", "battleship_utility"],
            "efficiency": ["expand_bytes_mean", "query_count_mean", "probe_count_mean"],
            "success_rates": [
                "success_rate",
                "eventlog_success_rate",
                "battleship_success_rate",
            ],
        }

        analysis = {
            "sample_size": len(successful_results),
            "bca_confidence_intervals": {},
            "effect_sizes": {},
            "factor_effects": {},
            "fdr_controlled_results": {},
        }

        # Extract metrics by family
        for family_name, metric_names in metric_families.items():
            family_results = {}
            p_values = []
            metric_names_with_data = []

            for metric_name in metric_names:
                # Extract metric values
                values = self.extract_metric_values(successful_results, metric_name)

                if len(values) > 1:
                    # Compute BCa confidence interval
                    bca_result = self.compute_bca_confidence_interval(values)
                    family_results[metric_name] = {
                        "mean": bca_result.mean,
                        "confidence_interval": {
                            "lower": bca_result.lower_bound,
                            "upper": bca_result.upper_bound,
                            "level": bca_result.confidence_level,
                        },
                        "bias_correction": bca_result.bias_correction,
                        "acceleration": bca_result.acceleration,
                    }

                    # One-sample t-test against baseline (assuming baseline=0)
                    t_stat, p_value = stats.ttest_1samp(values, 0)
                    family_results[metric_name]["t_test"] = {
                        "statistic": float(t_stat),
                        "p_value": float(p_value),
                    }

                    p_values.append(p_value)
                    metric_names_with_data.append(metric_name)

                    # Effect size
                    effect_size = self.compute_effect_size(values)
                    family_results[metric_name]["effect_size"] = effect_size

            # FDR control within family
            if p_values:
                fdr_results = self.control_false_discovery_rate(
                    p_values, metric_names_with_data
                )
                for metric_name in metric_names_with_data:
                    if metric_name in fdr_results:
                        family_results[metric_name]["fdr_controlled"] = fdr_results[
                            metric_name
                        ]

            analysis["bca_confidence_intervals"][family_name] = family_results

        # Factor effect analysis
        analysis["factor_effects"] = self.analyze_factor_effects_l24(successful_results)

        # Success criteria evaluation with statistical tests
        analysis["success_criteria"] = self.evaluate_l24_success_criteria(
            successful_results
        )

        return analysis

    def analyze_l12_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze L12 effort sweep results with statistical validation."""
        if not results:
            return {}

        self.logger.info("Analyzing L12 effort sweep results")

        # Filter for successful results and those with effort data
        effort_results = [
            r
            for r in results
            if r.get("success", False) and "delta_effort_percent" in r
        ]

        if not effort_results:
            return {"error": "No successful L12 results with effort data"}

        analysis = {
            "sample_size": len(effort_results),
            "effort_reduction_analysis": {},
            "success_parity_analysis": {},
            "efficiency_analysis": {},
        }

        # Effort reduction analysis
        delta_efforts = np.array([r["delta_effort_percent"] for r in effort_results])

        effort_bca = self.compute_bca_confidence_interval(delta_efforts)
        analysis["effort_reduction_analysis"] = {
            "mean_delta_effort": effort_bca.mean,
            "confidence_interval": {
                "lower": effort_bca.lower_bound,
                "upper": effort_bca.upper_bound,
                "level": effort_bca.confidence_level,
            },
            "bias_correction": effort_bca.bias_correction,
            "acceleration": effort_bca.acceleration,
            "meets_15_percent_criterion": effort_bca.lower_bound
            <= -15.0,  # Lower bound must be ≤-15%
            "probability_of_improvement": float((delta_efforts < 0).mean()),
            "effect_size": self.compute_effect_size(delta_efforts),
        }

        # Test against -15% threshold
        t_stat, p_value = stats.ttest_1samp(delta_efforts, -15.0)
        analysis["effort_reduction_analysis"]["statistical_test"] = {
            "test_type": "one_sample_t_test",
            "null_hypothesis": "mean_delta_effort >= -15%",
            "statistic": float(t_stat),
            "p_value": float(p_value),
            "significant": p_value < 0.05 and t_stat < 0,  # Significant improvement
        }

        # Success parity analysis
        if all("success_delta" in r for r in effort_results):
            success_deltas = np.array([r["success_delta"] for r in effort_results])

            success_bca = self.compute_bca_confidence_interval(success_deltas)
            analysis["success_parity_analysis"] = {
                "mean_success_delta": success_bca.mean,
                "confidence_interval": {
                    "lower": success_bca.lower_bound,
                    "upper": success_bca.upper_bound,
                    "level": success_bca.confidence_level,
                },
                "maintains_parity": success_bca.lower_bound
                >= -0.01,  # ≤1% drop acceptable
                "configurations_maintaining_parity": int(
                    (success_deltas >= -0.01).sum()
                ),
                "parity_rate": float((success_deltas >= -0.01).mean()),
            }

        # Efficiency metrics analysis
        efficiency_metrics = [
            "expand_bytes_reduction",
            "queries_reduction",
            "probes_reduction",
        ]
        for metric in efficiency_metrics:
            if any(metric in r.get("efficiency_metrics", {}) for r in effort_results):
                values = np.array(
                    [
                        r.get("efficiency_metrics", {}).get(metric, 0)
                        for r in effort_results
                        if metric in r.get("efficiency_metrics", {})
                    ]
                )

                if len(values) > 0:
                    metric_bca = self.compute_bca_confidence_interval(values)
                    analysis["efficiency_analysis"][metric] = {
                        "mean": metric_bca.mean,
                        "confidence_interval": {
                            "lower": metric_bca.lower_bound,
                            "upper": metric_bca.upper_bound,
                            "level": metric_bca.confidence_level,
                        },
                        "effect_size": self.compute_effect_size(values),
                    }

        return analysis

    def compare_l24_l12_results(
        self, l24_results: List[Dict[str, Any]], l12_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare results between L24 and L12 experiments."""
        if not l24_results or not l12_results:
            return {}

        self.logger.info("Performing comparative analysis between L24 and L12")

        # Extract common metrics
        l24_utilities = self.extract_metric_values(l24_results, "utility_mean")
        l12_utilities = self.extract_metric_values(l12_results, "utility_mean")

        if len(l24_utilities) > 1 and len(l12_utilities) > 1:
            # Two-sample comparison
            t_stat, p_value = stats.ttest_ind(l24_utilities, l12_utilities)
            effect_size = self.compute_effect_size(l24_utilities, l12_utilities)

            comparison = {
                "utility_comparison": {
                    "l24_mean": float(np.mean(l24_utilities)),
                    "l12_mean": float(np.mean(l12_utilities)),
                    "difference": float(
                        np.mean(l24_utilities) - np.mean(l12_utilities)
                    ),
                    "statistical_test": {
                        "test_type": "independent_t_test",
                        "statistic": float(t_stat),
                        "p_value": float(p_value),
                        "significant": p_value < 0.05,
                    },
                    "effect_size": effect_size,
                }
            }

            return comparison

        return {}

    def perform_meta_analysis(
        self, l24_results: List[Dict[str, Any]], l12_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Perform meta-analysis combining L24 and L12 results."""
        if not l24_results and not l12_results:
            return {}

        self.logger.info("Performing meta-analysis")

        # Combine effect sizes from both experiments
        all_effect_sizes = []
        all_sample_sizes = []

        # Extract effect sizes from L24
        for result in l24_results:
            if "effect_size" in result and "cohens_d" in result["effect_size"]:
                all_effect_sizes.append(result["effect_size"]["cohens_d"])
                all_sample_sizes.append(result.get("sample_size", 1))

        # Extract effect sizes from L12
        for result in l12_results:
            if "effect_size" in result and "cohens_d" in result["effect_size"]:
                all_effect_sizes.append(result["effect_size"]["cohens_d"])
                all_sample_sizes.append(result.get("sample_size", 1))

        if all_effect_sizes:
            # Simple meta-analysis (fixed effects model)
            weights = np.array(all_sample_sizes)
            weighted_mean = np.average(all_effect_sizes, weights=weights)

            meta_analysis = {
                "combined_effect_size": float(weighted_mean),
                "number_of_studies": len(all_effect_sizes),
                "total_sample_size": int(np.sum(all_sample_sizes)),
                "heterogeneity": {
                    "q_statistic": float(
                        np.sum(
                            weights * (np.array(all_effect_sizes) - weighted_mean) ** 2
                        )
                    ),
                    "degrees_of_freedom": len(all_effect_sizes) - 1
                    if len(all_effect_sizes) > 1
                    else 0,
                },
            }

            return meta_analysis

        return {}

    def extract_metric_values(
        self, results: List[Dict[str, Any]], metric_path: str
    ) -> np.ndarray:
        """Extract metric values from nested result dictionaries."""
        values = []

        for result in results:
            # Handle nested paths like 'overall.utility_mean'
            if "." in metric_path:
                parts = metric_path.split(".")
                value = result
                try:
                    for part in parts:
                        value = value[part]
                    if value is not None and not np.isnan(float(value)):
                        values.append(float(value))
                except (KeyError, TypeError, ValueError):
                    continue
            else:
                # Direct access
                if metric_path in result and result[metric_path] is not None:
                    try:
                        val = float(result[metric_path])
                        if not np.isnan(val):
                            values.append(val)
                    except (ValueError, TypeError):
                        continue

        return np.array(values)

    def analyze_factor_effects_l24(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze main effects and interactions for L24 factors."""
        if len(results) < 4:  # Need minimum data for factor analysis
            return {}

        # Create factor matrix
        factors_data = []
        responses = []

        for result in results:
            if "factors" in result and "utility_mean" in result:
                factors = result["factors"]
                factors_data.append(
                    {
                        "index_timestamp": 1
                        if factors.get("index") == "timestamp"
                        else 0,
                        "index_trigram": 1
                        if factors.get("index") == "content-trigram"
                        else 0,
                        "working_memory": factors.get("working_memory", 2048),
                        "voi_depth": factors.get("voi_depth", 1),
                        "options": 1 if factors.get("options") == "on" else 0,
                        "entropy_weight": factors.get("entropy_weight", 0.1),
                        "variance_penalty": factors.get("variance_penalty", 0.0),
                        "oracle_noise": 1
                        if factors.get("oracle_noise") == "light"
                        else 0,
                        "expand_cost_multiplier": factors.get(
                            "expand_cost_multiplier", 1.0
                        ),
                    }
                )
                responses.append(result["utility_mean"])

        if len(factors_data) < 4:
            return {}

        # Convert to DataFrame for analysis
        df = pd.DataFrame(factors_data)
        df["response"] = responses

        # Compute correlations (main effects)
        main_effects = {}
        for factor in df.columns:
            if factor != "response":
                corr = df[factor].corr(df["response"])
                if not pd.isna(corr):
                    main_effects[factor] = {
                        "correlation": float(corr),
                        "p_value": float(stats.pearsonr(df[factor], df["response"])[1]),
                    }

        return {"main_effects": main_effects}

    def evaluate_l24_success_criteria(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate L24 results against TODO.md success criteria with statistical tests."""
        evaluation = {}

        # Utility targets: ΔUtility ≥ +5%
        utility_metrics = ["eventlog_utility", "battleship_utility"]
        for metric in utility_metrics:
            values = self.extract_metric_values(results, metric)
            if len(values) > 0:
                # Test against 5% threshold
                t_stat, p_value = stats.ttest_1samp(values, 0.05)
                bca_result = self.compute_bca_confidence_interval(values)

                evaluation[metric] = {
                    "mean": bca_result.mean,
                    "meets_criterion": bca_result.lower_bound
                    > 0.05,  # Lower bound must be > 5%
                    "confidence_interval": {
                        "lower": bca_result.lower_bound,
                        "upper": bca_result.upper_bound,
                    },
                    "statistical_test": {
                        "against_threshold": 0.05,
                        "p_value": float(p_value),
                        "significant": p_value < 0.05 and t_stat > 0,
                    },
                }

        # Efficiency targets
        efficiency_targets = {
            "eventlog_expand_bytes_reduction": -0.25,  # ≥25% reduction
            "eventlog_queries_reduction": -0.20,  # ≥20% reduction
            "battleship_probes_reduction": -0.15,  # ≥15% reduction
        }

        for metric, threshold in efficiency_targets.items():
            values = self.extract_metric_values(results, metric)
            if len(values) > 0:
                t_stat, p_value = stats.ttest_1samp(values, threshold)
                bca_result = self.compute_bca_confidence_interval(values)

                evaluation[metric] = {
                    "mean": bca_result.mean,
                    "meets_criterion": bca_result.lower_bound
                    <= threshold,  # More negative = better
                    "confidence_interval": {
                        "lower": bca_result.lower_bound,
                        "upper": bca_result.upper_bound,
                    },
                    "statistical_test": {
                        "against_threshold": threshold,
                        "p_value": float(p_value),
                        "significant": p_value < 0.05
                        and t_stat < 0,  # Significant reduction
                    },
                }

        return evaluation


def load_experimental_results(
    l24_path: str, l12_path: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load experimental results from JSON files."""
    l24_results = []
    l12_results = []

    # Load L24 results
    if Path(l24_path).exists():
        with open(l24_path, "r") as f:
            l24_data = json.load(f)
            if isinstance(l24_data, list):
                l24_results = l24_data
            elif isinstance(l24_data, dict) and "results" in l24_data:
                l24_results = l24_data["results"]

    # Load L12 results
    if Path(l12_path).exists():
        with open(l12_path, "r") as f:
            l12_data = json.load(f)
            if isinstance(l12_data, list):
                l12_results = l12_data
            elif isinstance(l12_data, dict) and "results" in l12_data:
                l12_results = l12_data["results"]

    return l24_results, l12_results


def main():
    parser = argparse.ArgumentParser(
        description="Compute comprehensive statistics for L24/L12 experimental results"
    )
    parser.add_argument(
        "--l24-results", required=True, help="Path to L24 results JSON file"
    )
    parser.add_argument(
        "--l12-results", required=True, help="Path to L12 results JSON file"
    )
    parser.add_argument(
        "--output", required=True, help="Output path for statistical analysis"
    )
    parser.add_argument(
        "--bootstrap", type=int, default=10000, help="Number of bootstrap iterations"
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for intervals",
    )
    parser.add_argument(
        "--fdr-alpha", type=float, default=0.05, help="FDR control alpha level"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Configuration
    config = {
        "bootstrap_iterations": args.bootstrap,
        "confidence_level": args.confidence_level,
        "fdr_alpha": args.fdr_alpha,
        "random_seed": args.seed,
    }

    print("🔢 Loading experimental results...")
    l24_results, l12_results = load_experimental_results(
        args.l24_results, args.l12_results
    )

    print(
        f"📊 Loaded {len(l24_results)} L24 results and {len(l12_results)} L12 results"
    )

    if not l24_results and not l12_results:
        print("❌ No experimental results found")
        return

    print("🔬 Computing comprehensive statistical analysis...")
    print(f"   Bootstrap iterations: {args.bootstrap:,}")
    print(f"   Confidence level: {args.confidence_level:.1%}")
    print(f"   FDR alpha: {args.fdr_alpha}")

    # Initialize analyzer
    analyzer = StatisticalAnalyzer(config)

    # Perform analysis
    analysis_results = analyzer.analyze_experimental_results(l24_results, l12_results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(analysis_results, f, indent=2, default=str)

    print(f"✅ Statistical analysis complete! Results saved to {output_path}")

    # Print summary
    if "l24_analysis" in analysis_results and analysis_results["l24_analysis"]:
        l24_analysis = analysis_results["l24_analysis"]
        print("\n📈 L24 ANALYSIS SUMMARY:")
        print(f"   Sample size: {l24_analysis.get('sample_size', 0)}")

        if "success_criteria" in l24_analysis:
            criteria = l24_analysis["success_criteria"]
            met_criteria = sum(
                1 for c in criteria.values() if c.get("meets_criterion", False)
            )
            print(f"   Success criteria met: {met_criteria}/{len(criteria)}")

    if "l12_analysis" in analysis_results and analysis_results["l12_analysis"]:
        l12_analysis = analysis_results["l12_analysis"]
        print("\n📉 L12 ANALYSIS SUMMARY:")
        print(f"   Sample size: {l12_analysis.get('sample_size', 0)}")

        if "effort_reduction_analysis" in l12_analysis:
            effort = l12_analysis["effort_reduction_analysis"]
            mean_reduction = effort.get("mean_delta_effort", 0)
            meets_criterion = effort.get("meets_15_percent_criterion", False)
            print(f"   Mean effort reduction: {mean_reduction:+.1f}%")
            print(f"   Meets 15% criterion: {'✅' if meets_criterion else '❌'}")

    print(
        "\n🎯 Statistical validation complete with BCa confidence intervals and FDR control"
    )


if __name__ == "__main__":
    main()
