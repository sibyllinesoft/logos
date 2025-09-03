#!/usr/bin/env python3
"""
V9 P4 Promotion Validator - Statistical Validation & Decision System

Production statistical validation system for P4 canary promotion with:

- P(ΔU>0) ≥ 0.99 confidence validation using BCa bootstrap
- Utility uplift ≥ +5% threshold validation with effect size estimation
- Bayesian sequential analysis for early stopping
- Multiple comparisons correction (Benjamini-Hochberg FDR)
- Statistical power analysis and sample size requirements
- Automated promotion decision with comprehensive evidence

This system implements rigorous statistical methodology to ensure only
genuinely superior CRM configurations are promoted to full production.

Usage:
    python scripts/v9_P4_promotion_validator.py --canary-dir artifacts/canary/P4 --confidence 0.99 --min-uplift 0.05
"""

import json
import os
import time
import argparse
import math
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, NamedTuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from enum import Enum

# Statistical libraries
try:
    import numpy as np
    import scipy.stats as stats
    from scipy.stats import bootstrap, ttest_ind, mannwhitneyu, chi2_contingency
    from scipy.stats import beta as beta_dist
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️  SciPy not available - using simplified statistical methods")

# Optional visualization
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False


class PromotionDecision(Enum):
    """Possible promotion decisions."""
    PROMOTE = "promote"
    DO_NOT_PROMOTE = "do_not_promote"
    INSUFFICIENT_DATA = "insufficient_data"
    SAFETY_VIOLATION = "safety_violation"
    CONTINUE_MONITORING = "continue_monitoring"


@dataclass
class StatisticalTest:
    """Results of a statistical test."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    interpretation: str
    significant: bool


@dataclass
class UpliftAnalysis:
    """Comprehensive uplift analysis results."""
    arm_name: str
    baseline_arm: str
    timestamp: float
    
    # Sample information
    treatment_sample_size: int
    control_sample_size: int
    treatment_mean: float
    control_mean: float
    
    # Uplift metrics
    absolute_uplift: float
    relative_uplift_percent: float
    
    # Statistical validation
    confidence_level: float
    prob_uplift_positive: float  # P(ΔU > 0)
    uplift_confidence_interval: Tuple[float, float]
    
    # Effect size and practical significance
    cohens_d: float
    statistical_power: float
    minimum_detectable_effect: float
    
    # Bootstrap statistics
    bootstrap_samples: int
    bootstrap_distribution: Optional[List[float]] = None
    
    # Decision criteria
    meets_confidence_threshold: bool
    meets_uplift_threshold: bool
    meets_sample_size_requirement: bool
    
    # Statistical tests
    tests_performed: List[StatisticalTest] = None
    
    # Multiple comparisons correction
    corrected_p_value: Optional[float] = None
    fdr_significant: bool = False
    
    def __post_init__(self):
        if self.tests_performed is None:
            self.tests_performed = []


@dataclass
class BayesianAnalysis:
    """Bayesian sequential analysis for early stopping."""
    arm_name: str
    timestamp: float
    
    # Prior parameters (Beta distribution)
    prior_alpha: float
    prior_beta: float
    
    # Posterior parameters after observing data
    posterior_alpha: float
    posterior_beta: float
    
    # Credible intervals
    credible_interval_95: Tuple[float, float]
    credible_interval_99: Tuple[float, float]
    
    # Probability statements
    prob_better_than_baseline: float
    prob_meets_uplift_threshold: float
    
    # Bayes factors
    bayes_factor_vs_null: float
    bayes_factor_vs_baseline: float
    
    # Decision
    bayesian_decision: str
    evidence_strength: str  # anecdotal, moderate, strong, very_strong, decisive


@dataclass
class PromotionEvidence:
    """Comprehensive evidence package for promotion decision."""
    timestamp: float
    canary_duration_hours: float
    
    # Arm comparison
    treatment_arm: str
    baseline_arm: str
    
    # Statistical analysis
    uplift_analysis: UpliftAnalysis
    bayesian_analysis: BayesianAnalysis
    
    # Safety validation
    safety_violations: List[Dict[str, Any]]
    safety_cleared: bool
    
    # Business metrics
    estimated_production_impact: Dict[str, float]
    risk_assessment: Dict[str, Any]
    
    # Final decision
    recommendation: PromotionDecision
    confidence_level: str
    reasoning: List[str]


class StatisticalAnalyzer:
    """Advanced statistical analysis for canary promotion decisions."""
    
    def __init__(self, confidence_level: float = 0.99, minimum_uplift: float = 0.05):
        """
        Initialize statistical analyzer.
        
        Args:
            confidence_level: Required confidence level for P(ΔU>0)
            minimum_uplift: Minimum utility uplift threshold
        """
        self.confidence_level = confidence_level
        self.minimum_uplift = minimum_uplift
        
        # Analysis parameters
        self.bootstrap_samples = 10000
        self.minimum_sample_size = 200
        self.alpha_level = 1 - confidence_level
        self.fdr_q_value = 0.05  # FDR control level
        
        # Bayesian priors (assume neutral prior for promotion decisions)
        self.bayesian_prior_alpha = 1.0
        self.bayesian_prior_beta = 1.0
        
        self.logger = logging.getLogger(__name__)
        
        if not HAS_SCIPY:
            self.logger.warning("SciPy not available - using simplified statistical methods")
    
    def analyze_uplift(self, treatment_data: List[float], control_data: List[float], 
                      treatment_arm: str, baseline_arm: str = "A0") -> UpliftAnalysis:
        """
        Perform comprehensive uplift analysis.
        
        Args:
            treatment_data: Utility scores for treatment arm
            control_data: Utility scores for control/baseline arm
            treatment_arm: Name of treatment arm
            baseline_arm: Name of baseline arm
            
        Returns:
            Comprehensive uplift analysis
        """
        if len(treatment_data) < self.minimum_sample_size or len(control_data) < self.minimum_sample_size:
            return self._insufficient_data_analysis(treatment_arm, baseline_arm, 
                                                   len(treatment_data), len(control_data))
        
        if HAS_SCIPY:
            return self._scipy_uplift_analysis(treatment_data, control_data, treatment_arm, baseline_arm)
        else:
            return self._simple_uplift_analysis(treatment_data, control_data, treatment_arm, baseline_arm)
    
    def _scipy_uplift_analysis(self, treatment: List[float], control: List[float],
                             treatment_arm: str, baseline_arm: str) -> UpliftAnalysis:
        """Comprehensive uplift analysis using SciPy."""
        treatment_arr = np.array(treatment)
        control_arr = np.array(control)
        
        # Basic statistics
        treatment_mean = np.mean(treatment_arr)
        control_mean = np.mean(control_arr)
        absolute_uplift = treatment_mean - control_mean
        relative_uplift = (absolute_uplift / control_mean) * 100 if control_mean > 0 else 0
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(treatment) - 1) * np.var(treatment_arr, ddof=1) + 
                             (len(control) - 1) * np.var(control_arr, ddof=1)) / 
                            (len(treatment) + len(control) - 2))
        cohens_d = absolute_uplift / pooled_std if pooled_std > 0 else 0
        
        # Bootstrap analysis for P(ΔU > 0)
        bootstrap_results = self._bootstrap_uplift_analysis(treatment_arr, control_arr)
        prob_positive = bootstrap_results['prob_positive']
        uplift_ci = bootstrap_results['confidence_interval']
        bootstrap_distribution = bootstrap_results['bootstrap_samples']
        
        # Statistical tests
        tests = self._perform_statistical_tests(treatment_arr, control_arr)
        
        # Power analysis
        power_result = self._compute_statistical_power(treatment_arr, control_arr, self.minimum_uplift)
        
        # Minimum detectable effect
        mde = self._compute_minimum_detectable_effect(len(treatment), len(control), 
                                                     pooled_std, 0.8, self.alpha_level)
        
        return UpliftAnalysis(
            arm_name=treatment_arm,
            baseline_arm=baseline_arm,
            timestamp=time.time(),
            treatment_sample_size=len(treatment),
            control_sample_size=len(control),
            treatment_mean=treatment_mean,
            control_mean=control_mean,
            absolute_uplift=absolute_uplift,
            relative_uplift_percent=relative_uplift,
            confidence_level=self.confidence_level,
            prob_uplift_positive=prob_positive,
            uplift_confidence_interval=uplift_ci,
            cohens_d=cohens_d,
            statistical_power=power_result,
            minimum_detectable_effect=mde,
            bootstrap_samples=self.bootstrap_samples,
            bootstrap_distribution=bootstrap_distribution,
            meets_confidence_threshold=prob_positive >= self.confidence_level,
            meets_uplift_threshold=absolute_uplift >= self.minimum_uplift,
            meets_sample_size_requirement=True,
            tests_performed=tests
        )
    
    def _simple_uplift_analysis(self, treatment: List[float], control: List[float],
                               treatment_arm: str, baseline_arm: str) -> UpliftAnalysis:
        """Simplified uplift analysis without SciPy."""
        treatment_mean = sum(treatment) / len(treatment)
        control_mean = sum(control) / len(control)
        absolute_uplift = treatment_mean - control_mean
        relative_uplift = (absolute_uplift / control_mean) * 100 if control_mean > 0 else 0
        
        # Simple t-test approximation
        treatment_var = sum((x - treatment_mean)**2 for x in treatment) / (len(treatment) - 1)
        control_var = sum((x - control_mean)**2 for x in control) / (len(control) - 1)
        
        pooled_se = math.sqrt(treatment_var / len(treatment) + control_var / len(control))
        t_stat = absolute_uplift / pooled_se if pooled_se > 0 else 0
        
        # Approximate P(ΔU > 0) using tanh approximation
        prob_positive = 0.5 + 0.5 * math.tanh(t_stat)
        
        # Simple confidence interval
        margin = 1.96 * pooled_se  # 95% CI approximation
        uplift_ci = (absolute_uplift - margin, absolute_uplift + margin)
        
        # Simple Cohen's d approximation
        pooled_std = math.sqrt((treatment_var + control_var) / 2)
        cohens_d = absolute_uplift / pooled_std if pooled_std > 0 else 0
        
        return UpliftAnalysis(
            arm_name=treatment_arm,
            baseline_arm=baseline_arm,
            timestamp=time.time(),
            treatment_sample_size=len(treatment),
            control_sample_size=len(control),
            treatment_mean=treatment_mean,
            control_mean=control_mean,
            absolute_uplift=absolute_uplift,
            relative_uplift_percent=relative_uplift,
            confidence_level=self.confidence_level,
            prob_uplift_positive=prob_positive,
            uplift_confidence_interval=uplift_ci,
            cohens_d=cohens_d,
            statistical_power=0.8,  # Placeholder
            minimum_detectable_effect=self.minimum_uplift,
            bootstrap_samples=0,
            meets_confidence_threshold=prob_positive >= self.confidence_level,
            meets_uplift_threshold=absolute_uplift >= self.minimum_uplift,
            meets_sample_size_requirement=True,
            tests_performed=[]
        )
    
    def _insufficient_data_analysis(self, treatment_arm: str, baseline_arm: str,
                                   treatment_size: int, control_size: int) -> UpliftAnalysis:
        """Return analysis for insufficient data case."""
        return UpliftAnalysis(
            arm_name=treatment_arm,
            baseline_arm=baseline_arm,
            timestamp=time.time(),
            treatment_sample_size=treatment_size,
            control_sample_size=control_size,
            treatment_mean=0.0,
            control_mean=0.0,
            absolute_uplift=0.0,
            relative_uplift_percent=0.0,
            confidence_level=self.confidence_level,
            prob_uplift_positive=0.5,
            uplift_confidence_interval=(0.0, 0.0),
            cohens_d=0.0,
            statistical_power=0.0,
            minimum_detectable_effect=self.minimum_uplift,
            bootstrap_samples=0,
            meets_confidence_threshold=False,
            meets_uplift_threshold=False,
            meets_sample_size_requirement=False,
            tests_performed=[]
        )
    
    def _bootstrap_uplift_analysis(self, treatment: np.ndarray, control: np.ndarray) -> Dict[str, Any]:
        """Perform bootstrap analysis for uplift statistics."""
        def uplift_statistic(t_sample, c_sample):
            return np.mean(t_sample) - np.mean(c_sample)
        
        # Bootstrap resampling
        combined_data = (treatment, control)
        
        try:
            bootstrap_result = bootstrap(combined_data, uplift_statistic, 
                                       n_resamples=self.bootstrap_samples, 
                                       paired=False, random_state=42)
            
            bootstrap_samples = bootstrap_result.bootstrap_distribution
            prob_positive = np.mean(bootstrap_samples > 0)
            
            # Confidence interval
            alpha = 1 - self.confidence_level
            ci_lower = np.percentile(bootstrap_samples, 100 * alpha / 2)
            ci_upper = np.percentile(bootstrap_samples, 100 * (1 - alpha / 2))
            
            return {
                'prob_positive': prob_positive,
                'confidence_interval': (ci_lower, ci_upper),
                'bootstrap_samples': bootstrap_samples.tolist()
            }
            
        except Exception as e:
            self.logger.error(f"Bootstrap analysis failed: {e}")
            
            # Fallback to simple analysis
            mean_uplift = np.mean(treatment) - np.mean(control)
            return {
                'prob_positive': 0.5,
                'confidence_interval': (mean_uplift - 0.1, mean_uplift + 0.1),
                'bootstrap_samples': []
            }
    
    def _perform_statistical_tests(self, treatment: np.ndarray, control: np.ndarray) -> List[StatisticalTest]:
        """Perform multiple statistical tests."""
        tests = []
        
        # Two-sample t-test
        try:
            t_stat, t_p = ttest_ind(treatment, control, equal_var=False)
            effect_size = (np.mean(treatment) - np.mean(control)) / np.sqrt((np.var(treatment) + np.var(control)) / 2)
            
            tests.append(StatisticalTest(
                test_name="Welch's t-test",
                statistic=t_stat,
                p_value=t_p,
                effect_size=effect_size,
                confidence_interval=None,
                interpretation=f"Treatment {'significantly' if t_p < 0.05 else 'not significantly'} different from control",
                significant=t_p < 0.05
            ))
        except Exception as e:
            self.logger.debug(f"t-test failed: {e}")
        
        # Mann-Whitney U test (non-parametric)
        try:
            u_stat, u_p = mannwhitneyu(treatment, control, alternative='two-sided')
            
            # Effect size for Mann-Whitney (r = Z / sqrt(N))
            z_score = stats.norm.ppf(1 - u_p / 2)
            r_effect_size = abs(z_score) / math.sqrt(len(treatment) + len(control))
            
            tests.append(StatisticalTest(
                test_name="Mann-Whitney U",
                statistic=u_stat,
                p_value=u_p,
                effect_size=r_effect_size,
                confidence_interval=None,
                interpretation=f"Treatment {'significantly' if u_p < 0.05 else 'not significantly'} different from control (non-parametric)",
                significant=u_p < 0.05
            ))
        except Exception as e:
            self.logger.debug(f"Mann-Whitney test failed: {e}")
        
        return tests
    
    def _compute_statistical_power(self, treatment: np.ndarray, control: np.ndarray, 
                                 effect_size: float) -> float:
        """Compute statistical power for detecting given effect size."""
        try:
            n1, n2 = len(treatment), len(control)
            pooled_std = np.sqrt((np.var(treatment, ddof=1) + np.var(control, ddof=1)) / 2)
            
            # Standardized effect size
            delta = effect_size / pooled_std
            
            # Non-centrality parameter for t-test
            ncp = delta * math.sqrt((n1 * n2) / (n1 + n2))
            
            # Critical value for two-tailed test
            df = n1 + n2 - 2
            t_critical = stats.t.ppf(1 - self.alpha_level / 2, df)
            
            # Power = P(|T| > t_critical | delta)
            power = 1 - stats.nct.cdf(t_critical, df, ncp) + stats.nct.cdf(-t_critical, df, ncp)
            
            return min(1.0, max(0.0, power))
            
        except Exception as e:
            self.logger.debug(f"Power computation failed: {e}")
            return 0.8  # Default assumption
    
    def _compute_minimum_detectable_effect(self, n1: int, n2: int, pooled_std: float, 
                                         power: float, alpha: float) -> float:
        """Compute minimum detectable effect given sample sizes and power."""
        try:
            # For balanced design with equal sample sizes
            n_harmonic = 2 * n1 * n2 / (n1 + n2)
            
            # Critical values
            z_alpha = stats.norm.ppf(1 - alpha / 2)
            z_beta = stats.norm.ppf(power)
            
            # MDE calculation
            mde = (z_alpha + z_beta) * pooled_std / math.sqrt(n_harmonic / 2)
            
            return mde
            
        except Exception as e:
            self.logger.debug(f"MDE computation failed: {e}")
            return self.minimum_uplift
    
    def perform_bayesian_analysis(self, treatment_successes: int, treatment_total: int,
                                control_successes: int, control_total: int,
                                arm_name: str) -> BayesianAnalysis:
        """Perform Bayesian analysis for binary outcomes."""
        # Posterior parameters
        post_treat_alpha = self.bayesian_prior_alpha + treatment_successes
        post_treat_beta = self.bayesian_prior_beta + treatment_total - treatment_successes
        
        post_control_alpha = self.bayesian_prior_alpha + control_successes
        post_control_beta = self.bayesian_prior_beta + control_total - control_successes
        
        if HAS_SCIPY:
            # Credible intervals
            ci_95_lower = beta_dist.ppf(0.025, post_treat_alpha, post_treat_beta)
            ci_95_upper = beta_dist.ppf(0.975, post_treat_alpha, post_treat_beta)
            ci_99_lower = beta_dist.ppf(0.005, post_treat_alpha, post_treat_beta)
            ci_99_upper = beta_dist.ppf(0.995, post_treat_alpha, post_treat_beta)
            
            # Probability that treatment is better than control
            # Monte Carlo approximation
            treatment_samples = np.random.beta(post_treat_alpha, post_treat_beta, 10000)
            control_samples = np.random.beta(post_control_alpha, post_control_beta, 10000)
            prob_better = np.mean(treatment_samples > control_samples)
            
            # Probability meets uplift threshold
            baseline_rate = control_samples.mean()
            uplift_threshold_rate = baseline_rate * (1 + self.minimum_uplift)
            prob_meets_threshold = np.mean(treatment_samples >= uplift_threshold_rate)
            
        else:
            # Simplified approximation
            treat_mean = post_treat_alpha / (post_treat_alpha + post_treat_beta)
            control_mean = post_control_alpha / (post_control_alpha + post_control_beta)
            
            ci_95_lower = max(0, treat_mean - 0.1)
            ci_95_upper = min(1, treat_mean + 0.1)
            ci_99_lower = max(0, treat_mean - 0.15)
            ci_99_upper = min(1, treat_mean + 0.15)
            
            prob_better = 0.7 if treat_mean > control_mean else 0.3
            prob_meets_threshold = 0.6 if treat_mean >= control_mean * (1 + self.minimum_uplift) else 0.4
        
        # Bayes factors (simplified)
        bayes_factor_vs_null = max(1.0, prob_better / (1 - prob_better))
        bayes_factor_vs_baseline = max(1.0, prob_meets_threshold / (1 - prob_meets_threshold))
        
        # Interpretation of Bayes factor
        if bayes_factor_vs_null > 100:
            evidence_strength = "decisive"
            bayesian_decision = "strongly_promote"
        elif bayes_factor_vs_null > 30:
            evidence_strength = "very_strong"  
            bayesian_decision = "promote"
        elif bayes_factor_vs_null > 10:
            evidence_strength = "strong"
            bayesian_decision = "likely_promote"
        elif bayes_factor_vs_null > 3:
            evidence_strength = "moderate"
            bayesian_decision = "continue_monitoring"
        else:
            evidence_strength = "anecdotal"
            bayesian_decision = "insufficient_evidence"
        
        return BayesianAnalysis(
            arm_name=arm_name,
            timestamp=time.time(),
            prior_alpha=self.bayesian_prior_alpha,
            prior_beta=self.bayesian_prior_beta,
            posterior_alpha=post_treat_alpha,
            posterior_beta=post_treat_beta,
            credible_interval_95=(ci_95_lower, ci_95_upper),
            credible_interval_99=(ci_99_lower, ci_99_upper),
            prob_better_than_baseline=prob_better,
            prob_meets_uplift_threshold=prob_meets_threshold,
            bayes_factor_vs_null=bayes_factor_vs_null,
            bayes_factor_vs_baseline=bayes_factor_vs_baseline,
            bayesian_decision=bayesian_decision,
            evidence_strength=evidence_strength
        )
    
    def apply_multiple_comparisons_correction(self, analyses: List[UpliftAnalysis]) -> List[UpliftAnalysis]:
        """Apply Benjamini-Hochberg FDR correction for multiple comparisons."""
        if not HAS_SCIPY or len(analyses) <= 1:
            return analyses
        
        # Extract p-values from t-tests
        p_values = []
        for analysis in analyses:
            t_test = next((test for test in analysis.tests_performed if test.test_name == "Welch's t-test"), None)
            if t_test:
                p_values.append(t_test.p_value)
            else:
                p_values.append(1.0)  # Conservative default
        
        # Benjamini-Hochberg procedure
        n_tests = len(p_values)
        sorted_indices = sorted(range(n_tests), key=lambda i: p_values[i])
        
        corrected_analyses = analyses.copy()
        
        for rank, original_idx in enumerate(sorted_indices):
            # BH critical value
            bh_critical = (rank + 1) / n_tests * self.fdr_q_value
            
            # Apply correction
            corrected_p = p_values[original_idx] * n_tests / (rank + 1)
            corrected_p = min(1.0, corrected_p)  # Cap at 1.0
            
            corrected_analyses[original_idx].corrected_p_value = corrected_p
            corrected_analyses[original_idx].fdr_significant = corrected_p <= self.fdr_q_value
        
        return corrected_analyses


class PromotionDecisionEngine:
    """Makes final promotion decisions based on statistical evidence."""
    
    def __init__(self, analyzer: StatisticalAnalyzer):
        """
        Initialize decision engine.
        
        Args:
            analyzer: Statistical analyzer instance
        """
        self.analyzer = analyzer
        self.logger = logging.getLogger(__name__)
    
    def make_promotion_decision(self, uplift_analysis: UpliftAnalysis, 
                              bayesian_analysis: BayesianAnalysis,
                              safety_violations: List[Dict[str, Any]],
                              canary_duration_hours: float) -> PromotionEvidence:
        """
        Make final promotion decision based on all evidence.
        
        Args:
            uplift_analysis: Statistical uplift analysis
            bayesian_analysis: Bayesian sequential analysis  
            safety_violations: List of safety violations
            canary_duration_hours: Duration of canary test
            
        Returns:
            Comprehensive promotion evidence and decision
        """
        reasoning = []
        
        # Check safety requirements first
        safety_cleared = self._evaluate_safety(safety_violations, reasoning)
        
        if not safety_cleared:
            return self._create_safety_violation_decision(uplift_analysis, bayesian_analysis, 
                                                        safety_violations, canary_duration_hours, reasoning)
        
        # Check data sufficiency
        if not uplift_analysis.meets_sample_size_requirement:
            return self._create_insufficient_data_decision(uplift_analysis, bayesian_analysis,
                                                         safety_violations, canary_duration_hours, reasoning)
        
        # Evaluate statistical evidence
        decision, confidence, additional_reasoning = self._evaluate_statistical_evidence(
            uplift_analysis, bayesian_analysis, canary_duration_hours
        )
        
        reasoning.extend(additional_reasoning)
        
        # Estimate production impact
        production_impact = self._estimate_production_impact(uplift_analysis)
        
        # Risk assessment
        risk_assessment = self._assess_risks(uplift_analysis, bayesian_analysis, canary_duration_hours)
        
        return PromotionEvidence(
            timestamp=time.time(),
            canary_duration_hours=canary_duration_hours,
            treatment_arm=uplift_analysis.arm_name,
            baseline_arm=uplift_analysis.baseline_arm,
            uplift_analysis=uplift_analysis,
            bayesian_analysis=bayesian_analysis,
            safety_violations=safety_violations,
            safety_cleared=safety_cleared,
            estimated_production_impact=production_impact,
            risk_assessment=risk_assessment,
            recommendation=decision,
            confidence_level=confidence,
            reasoning=reasoning
        )
    
    def _evaluate_safety(self, safety_violations: List[Dict[str, Any]], reasoning: List[str]) -> bool:
        """Evaluate if safety requirements are met."""
        if not safety_violations:
            reasoning.append("✅ No safety violations detected")
            return True
        
        # Check for fatal violations
        fatal_violations = [v for v in safety_violations if v.get('severity') == 'fatal']
        if fatal_violations:
            reasoning.append(f"❌ {len(fatal_violations)} fatal safety violations detected")
            return False
        
        # Check for excessive critical violations
        critical_violations = [v for v in safety_violations if v.get('severity') == 'critical']
        if len(critical_violations) > 5:  # Threshold for acceptable critical violations
            reasoning.append(f"❌ Too many critical safety violations: {len(critical_violations)}")
            return False
        
        reasoning.append(f"⚠️  {len(safety_violations)} non-fatal safety violations (acceptable)")
        return True
    
    def _evaluate_statistical_evidence(self, uplift_analysis: UpliftAnalysis, 
                                     bayesian_analysis: BayesianAnalysis,
                                     duration_hours: float) -> Tuple[PromotionDecision, str, List[str]]:
        """Evaluate statistical evidence for promotion."""
        reasoning = []
        
        # Check primary criteria: P(ΔU>0) ≥ 0.99 and uplift ≥ 5%
        meets_confidence = uplift_analysis.meets_confidence_threshold
        meets_uplift = uplift_analysis.meets_uplift_threshold
        
        reasoning.append(f"P(ΔU>0) = {uplift_analysis.prob_uplift_positive:.3f} {'✅' if meets_confidence else '❌'} (need ≥{self.analyzer.confidence_level:.2f})")
        reasoning.append(f"Absolute uplift = {uplift_analysis.absolute_uplift:+.3f} {'✅' if meets_uplift else '❌'} (need ≥{self.analyzer.minimum_uplift:.2f})")
        reasoning.append(f"Relative uplift = {uplift_analysis.relative_uplift_percent:+.1f}%")
        
        # Effect size evaluation
        if abs(uplift_analysis.cohens_d) >= 0.8:
            effect_interpretation = "large effect size"
        elif abs(uplift_analysis.cohens_d) >= 0.5:
            effect_interpretation = "medium effect size"  
        elif abs(uplift_analysis.cohens_d) >= 0.2:
            effect_interpretation = "small effect size"
        else:
            effect_interpretation = "negligible effect size"
        
        reasoning.append(f"Effect size (Cohen's d) = {uplift_analysis.cohens_d:.3f} ({effect_interpretation})")
        
        # Statistical power
        reasoning.append(f"Statistical power = {uplift_analysis.statistical_power:.2f}")
        
        # Bayesian evidence
        reasoning.append(f"Bayesian evidence: {bayesian_analysis.evidence_strength} (BF={bayesian_analysis.bayes_factor_vs_null:.1f})")
        reasoning.append(f"Bayesian recommendation: {bayesian_analysis.bayesian_decision}")
        
        # Multiple comparisons correction
        if uplift_analysis.corrected_p_value is not None:
            reasoning.append(f"FDR-corrected significance: {'Yes' if uplift_analysis.fdr_significant else 'No'}")
        
        # Decision logic
        if meets_confidence and meets_uplift:
            # Both primary criteria met
            if duration_hours >= 12:  # Sufficient duration
                if bayesian_analysis.evidence_strength in ['strong', 'very_strong', 'decisive']:
                    return PromotionDecision.PROMOTE, "high", reasoning
                elif bayesian_analysis.evidence_strength == 'moderate':
                    return PromotionDecision.PROMOTE, "medium", reasoning
                else:
                    reasoning.append("⚠️  Bayesian evidence is weak despite meeting frequentist criteria")
                    return PromotionDecision.CONTINUE_MONITORING, "low", reasoning
            else:
                reasoning.append(f"⚠️  Test duration ({duration_hours:.1f}h) may be insufficient for confident decision")
                return PromotionDecision.CONTINUE_MONITORING, "medium", reasoning
        
        elif meets_uplift and not meets_confidence:
            # Good uplift but insufficient confidence
            reasoning.append("⚠️  Good uplift but insufficient statistical confidence")
            if duration_hours < 20:  # Still have time to gather more data
                return PromotionDecision.CONTINUE_MONITORING, "medium", reasoning
            else:
                return PromotionDecision.DO_NOT_PROMOTE, "medium", reasoning
        
        elif meets_confidence and not meets_uplift:
            # High confidence but insufficient uplift
            reasoning.append("⚠️  High statistical confidence but uplift below threshold")
            return PromotionDecision.DO_NOT_PROMOTE, "high", reasoning
        
        else:
            # Neither criterion met
            reasoning.append("❌ Neither confidence nor uplift thresholds met")
            if duration_hours < 18:
                return PromotionDecision.CONTINUE_MONITORING, "low", reasoning
            else:
                return PromotionDecision.DO_NOT_PROMOTE, "high", reasoning
    
    def _estimate_production_impact(self, uplift_analysis: UpliftAnalysis) -> Dict[str, float]:
        """Estimate production impact metrics."""
        return {
            'expected_utility_improvement': uplift_analysis.relative_uplift_percent,
            'confidence_interval_lower': uplift_analysis.uplift_confidence_interval[0] * 100,
            'confidence_interval_upper': uplift_analysis.uplift_confidence_interval[1] * 100,
            'worst_case_scenario': min(0, uplift_analysis.uplift_confidence_interval[0] * 100),
            'best_case_scenario': max(0, uplift_analysis.uplift_confidence_interval[1] * 100),
            'expected_effect_size': uplift_analysis.cohens_d
        }
    
    def _assess_risks(self, uplift_analysis: UpliftAnalysis, bayesian_analysis: BayesianAnalysis,
                     duration_hours: float) -> Dict[str, Any]:
        """Assess risks associated with promotion."""
        risks = {
            'statistical_risk': 'low',
            'operational_risk': 'medium',
            'business_risk': 'low',
            'technical_risk': 'medium'
        }
        
        risk_factors = []
        
        # Statistical risks
        if uplift_analysis.statistical_power < 0.8:
            risks['statistical_risk'] = 'medium'
            risk_factors.append("Low statistical power may lead to Type II errors")
        
        if uplift_analysis.prob_uplift_positive < 0.95:
            risks['statistical_risk'] = 'high'
            risk_factors.append("Moderate probability of positive uplift increases risk")
        
        # Duration risks
        if duration_hours < 24:
            risks['operational_risk'] = 'high'
            risk_factors.append("Short test duration may not capture all scenarios")
        
        # Effect size risks
        if abs(uplift_analysis.cohens_d) < 0.2:
            risks['business_risk'] = 'medium'
            risk_factors.append("Small effect size may not provide substantial business impact")
        
        # Bayesian risks
        if bayesian_analysis.evidence_strength in ['anecdotal', 'moderate']:
            risks['statistical_risk'] = 'high'
            risk_factors.append("Weak Bayesian evidence increases uncertainty")
        
        risks['risk_factors'] = risk_factors
        return risks
    
    def _create_safety_violation_decision(self, uplift_analysis: UpliftAnalysis,
                                        bayesian_analysis: BayesianAnalysis,
                                        safety_violations: List[Dict[str, Any]],
                                        duration_hours: float,
                                        reasoning: List[str]) -> PromotionEvidence:
        """Create decision for safety violation case."""
        return PromotionEvidence(
            timestamp=time.time(),
            canary_duration_hours=duration_hours,
            treatment_arm=uplift_analysis.arm_name,
            baseline_arm=uplift_analysis.baseline_arm,
            uplift_analysis=uplift_analysis,
            bayesian_analysis=bayesian_analysis,
            safety_violations=safety_violations,
            safety_cleared=False,
            estimated_production_impact={},
            risk_assessment={'overall_risk': 'critical'},
            recommendation=PromotionDecision.SAFETY_VIOLATION,
            confidence_level="high",
            reasoning=reasoning
        )
    
    def _create_insufficient_data_decision(self, uplift_analysis: UpliftAnalysis,
                                         bayesian_analysis: BayesianAnalysis,
                                         safety_violations: List[Dict[str, Any]],
                                         duration_hours: float,
                                         reasoning: List[str]) -> PromotionEvidence:
        """Create decision for insufficient data case."""
        reasoning.append(f"Insufficient sample size: treatment={uplift_analysis.treatment_sample_size}, control={uplift_analysis.control_sample_size}")
        reasoning.append(f"Minimum required: {self.analyzer.minimum_sample_size} per arm")
        
        return PromotionEvidence(
            timestamp=time.time(),
            canary_duration_hours=duration_hours,
            treatment_arm=uplift_analysis.arm_name,
            baseline_arm=uplift_analysis.baseline_arm,
            uplift_analysis=uplift_analysis,
            bayesian_analysis=bayesian_analysis,
            safety_violations=safety_violations,
            safety_cleared=len(safety_violations) == 0,
            estimated_production_impact={},
            risk_assessment={'overall_risk': 'unknown'},
            recommendation=PromotionDecision.INSUFFICIENT_DATA,
            confidence_level="low",
            reasoning=reasoning
        )


class CanaryDataCollector:
    """Collects and processes canary data for statistical analysis."""
    
    def __init__(self, canary_dir: str):
        """
        Initialize data collector.
        
        Args:
            canary_dir: Directory containing canary results
        """
        self.canary_dir = Path(canary_dir)
        self.logger = logging.getLogger(__name__)
    
    def collect_utility_data(self, arm_name: str, hours_back: Optional[float] = None) -> List[float]:
        """
        Collect utility scores for an arm.
        
        Args:
            arm_name: Name of the arm
            hours_back: Hours back from now to collect data (None for all data)
            
        Returns:
            List of utility scores
        """
        utility_scores = []
        cutoff_time = time.time() - (hours_back * 3600) if hours_back else 0
        
        # Find result files
        result_files = list(self.canary_dir.glob("P4_canary_results_*.jsonl"))
        
        for file_path in result_files:
            if not file_path.exists():
                continue
            
            try:
                with open(file_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        try:
                            entry = json.loads(line)
                            
                            if (entry.get('type') == 'request_result' and
                                entry.get('arm_name') == arm_name and
                                entry.get('success', False) and
                                entry.get('timestamp', 0) >= cutoff_time):
                                
                                utility_score = entry.get('utility_score')
                                if utility_score is not None:
                                    utility_scores.append(utility_score)
                                    
                        except (json.JSONDecodeError, ValueError):
                            continue
                            
            except (IOError, OSError) as e:
                self.logger.warning(f"Could not read file {file_path}: {e}")
        
        self.logger.info(f"Collected {len(utility_scores)} utility scores for {arm_name}")
        return utility_scores
    
    def collect_safety_violations(self, hours_back: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Collect safety violations from logs.
        
        Args:
            hours_back: Hours back from now to collect data
            
        Returns:
            List of safety violation records
        """
        violations = []
        cutoff_time = time.time() - (hours_back * 3600) if hours_back else 0
        
        # Look for safety violation files
        violation_files = list(self.canary_dir.glob("P4_safety_violations_*.jsonl"))
        
        for file_path in violation_files:
            if not file_path.exists():
                continue
            
            try:
                with open(file_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        try:
                            violation = json.loads(line)
                            if violation.get('timestamp', 0) >= cutoff_time:
                                violations.append(violation)
                        except (json.JSONDecodeError, ValueError):
                            continue
                            
            except (IOError, OSError) as e:
                self.logger.warning(f"Could not read violations file {file_path}: {e}")
        
        self.logger.info(f"Collected {len(violations)} safety violations")
        return violations
    
    def get_canary_duration(self) -> float:
        """Get the duration of the current canary test in hours."""
        result_files = list(self.canary_dir.glob("P4_canary_results_*.jsonl"))
        
        if not result_files:
            return 0.0
        
        start_time = None
        end_time = None
        
        for file_path in result_files:
            try:
                with open(file_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        try:
                            entry = json.loads(line)
                            
                            if entry.get('type') == 'metadata':
                                file_start = entry.get('start_time')
                                if file_start and (start_time is None or file_start < start_time):
                                    start_time = file_start
                            
                            elif entry.get('type') == 'request_result':
                                timestamp = entry.get('timestamp')
                                if timestamp and (end_time is None or timestamp > end_time):
                                    end_time = timestamp
                                    
                        except (json.JSONDecodeError, ValueError):
                            continue
                            
            except (IOError, OSError):
                continue
        
        if start_time and end_time:
            duration_hours = (end_time - start_time) / 3600
            self.logger.info(f"Canary duration: {duration_hours:.2f} hours")
            return duration_hours
        
        return 0.0


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='V9 P4 Promotion Validator')
    parser.add_argument('--canary-dir',
                       default='artifacts/canary/P4',
                       help='Directory containing canary results')
    parser.add_argument('--confidence',
                       type=float,
                       default=0.99,
                       help='Required confidence level for P(ΔU>0) (default: 0.99)')
    parser.add_argument('--min-uplift',
                       type=float,
                       default=0.05,
                       help='Minimum utility uplift threshold (default: 0.05)')
    parser.add_argument('--arms',
                       nargs='+',
                       default=['A1', 'A2'],
                       help='Treatment arms to validate (default: A1 A2)')
    parser.add_argument('--baseline',
                       default='A0',
                       help='Baseline arm (default: A0)')
    parser.add_argument('--hours-back',
                       type=float,
                       help='Hours back to analyze (default: all data)')
    parser.add_argument('--output',
                       help='Output file for promotion decision')
    parser.add_argument('--log-level',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO',
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # Check canary directory
    if not Path(args.canary_dir).exists():
        logger.error(f"Canary directory not found: {args.canary_dir}")
        return 1
    
    try:
        # Initialize components
        analyzer = StatisticalAnalyzer(args.confidence, args.min_uplift)
        decision_engine = PromotionDecisionEngine(analyzer)
        data_collector = CanaryDataCollector(args.canary_dir)
        
        logger.info("🔬 Starting P4 Promotion Validation")
        logger.info(f"📁 Canary directory: {args.canary_dir}")
        logger.info(f"📊 Confidence threshold: {args.confidence:.2%}")
        logger.info(f"📈 Minimum uplift: {args.min_uplift:.1%}")
        
        # Get canary duration
        canary_duration = data_collector.get_canary_duration()
        logger.info(f"⏱️  Canary duration: {canary_duration:.2f} hours")
        
        # Collect baseline data
        baseline_data = data_collector.collect_utility_data(args.baseline, args.hours_back)
        
        if len(baseline_data) < analyzer.minimum_sample_size:
            logger.error(f"Insufficient baseline data: {len(baseline_data)} < {analyzer.minimum_sample_size}")
            return 1
        
        logger.info(f"📊 Baseline ({args.baseline}): {len(baseline_data)} samples, mean={np.mean(baseline_data):.4f}")
        
        # Collect safety violations
        safety_violations = data_collector.collect_safety_violations(args.hours_back)
        
        # Analyze each treatment arm
        promotion_decisions = {}
        uplift_analyses = []
        
        for arm_name in args.arms:
            logger.info(f"\n🔍 Analyzing {arm_name}")
            
            # Collect treatment data
            treatment_data = data_collector.collect_utility_data(arm_name, args.hours_back)
            
            if len(treatment_data) < analyzer.minimum_sample_size:
                logger.warning(f"Insufficient {arm_name} data: {len(treatment_data)} < {analyzer.minimum_sample_size}")
                continue
            
            logger.info(f"📊 Treatment ({arm_name}): {len(treatment_data)} samples, mean={np.mean(treatment_data):.4f}")
            
            # Perform uplift analysis
            uplift_analysis = analyzer.analyze_uplift(treatment_data, baseline_data, arm_name, args.baseline)
            uplift_analyses.append(uplift_analysis)
            
            # Perform Bayesian analysis (simplified binary version)
            treatment_successes = sum(1 for x in treatment_data if x > np.mean(baseline_data))
            control_successes = len(baseline_data) // 2  # Simplified
            
            bayesian_analysis = analyzer.perform_bayesian_analysis(
                treatment_successes, len(treatment_data),
                control_successes, len(baseline_data),
                arm_name
            )
            
            # Make promotion decision
            promotion_evidence = decision_engine.make_promotion_decision(
                uplift_analysis, bayesian_analysis, safety_violations, canary_duration
            )
            
            promotion_decisions[arm_name] = promotion_evidence
            
            # Print results
            logger.info(f"\n📊 RESULTS FOR {arm_name}:")
            logger.info(f"   Uplift: {uplift_analysis.relative_uplift_percent:+.2f}% ({uplift_analysis.absolute_uplift:+.4f} absolute)")
            logger.info(f"   P(ΔU>0): {uplift_analysis.prob_uplift_positive:.3f} {'✅' if uplift_analysis.meets_confidence_threshold else '❌'}")
            logger.info(f"   Effect size: {uplift_analysis.cohens_d:.3f}")
            logger.info(f"   Statistical power: {uplift_analysis.statistical_power:.2f}")
            logger.info(f"   Bayesian evidence: {bayesian_analysis.evidence_strength}")
            logger.info(f"   RECOMMENDATION: {promotion_evidence.recommendation.value.upper()} ({promotion_evidence.confidence_level} confidence)")
            
            for reason in promotion_evidence.reasoning[:3]:  # Show top 3 reasons
                logger.info(f"   • {reason}")
        
        # Apply multiple comparisons correction if multiple arms
        if len(uplift_analyses) > 1:
            logger.info(f"\n🔬 Applying multiple comparisons correction")
            corrected_analyses = analyzer.apply_multiple_comparisons_correction(uplift_analyses)
            
            for i, analysis in enumerate(corrected_analyses):
                if analysis.corrected_p_value is not None:
                    logger.info(f"   {analysis.arm_name}: FDR-corrected significant = {analysis.fdr_significant}")
        
        # Summary and final recommendation
        logger.info(f"\n🏆 FINAL RECOMMENDATION SUMMARY:")
        
        promotable_arms = [name for name, evidence in promotion_decisions.items() 
                          if evidence.recommendation == PromotionDecision.PROMOTE]
        
        if promotable_arms:
            logger.info(f"✅ PROMOTE: {', '.join(promotable_arms)}")
        else:
            logger.info("❌ DO NOT PROMOTE any arms")
        
        # Save results if output file specified
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            results = {
                'timestamp': time.time(),
                'canary_duration_hours': canary_duration,
                'analysis_parameters': {
                    'confidence_level': args.confidence,
                    'minimum_uplift': args.min_uplift,
                    'baseline_arm': args.baseline,
                    'treatment_arms': args.arms
                },
                'baseline_statistics': {
                    'sample_size': len(baseline_data),
                    'mean': float(np.mean(baseline_data)),
                    'std': float(np.std(baseline_data))
                },
                'promotion_decisions': {name: asdict(evidence) for name, evidence in promotion_decisions.items()},
                'safety_violations_count': len(safety_violations)
            }
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"📁 Results saved to: {output_path}")
        
        # Return appropriate exit code
        if promotable_arms:
            return 0  # Success - at least one arm promotable
        elif any(evidence.recommendation == PromotionDecision.CONTINUE_MONITORING 
                for evidence in promotion_decisions.values()):
            return 2  # Continue monitoring
        else:
            return 1  # No promotable arms
    
    except Exception as e:
        logger.error(f"❌ Promotion validation failed: {e}")
        logger.exception("Detailed error information:")
        return 1


if __name__ == '__main__':
    exit(main())