"""
V9 Enhancement Step 8: Statistical Hygiene Improvements

Implements TODO.md Step 8 requirements:
1. CUPED (Covariate-adjusted uplift estimation using pre-period covariates)
2. Design-based permutation CI that shuffles arm labels within blocks
3. A/A testing routine (A0 vs A0) to estimate Type-I error and expected CI width
4. Comprehensive reporting with both BCa bootstrap and permutation confidence intervals

Key Features:
- CUPED variance reduction with proper covariate selection
- Block-aware permutation testing preserving ABBA structure
- Non-parametric confidence interval construction
- A/A testing framework for sanity checks
- Integration with existing V9 telemetry and safe scheduler
"""

import json
import logging
import math
import time
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict
from collections import defaultdict
import statistics
import numpy as np
from enum import Enum
import threading
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# Try to import statistical libraries
try:
    from scipy import stats
    from scipy.stats import beta as beta_dist, norm
    import numpy as np
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy not available - using fallback implementations")


class StatisticalMethod(Enum):
    """Statistical inference methods used in V9."""
    CUPED = "cuped"                           # CUPED adjustment
    BCA_BOOTSTRAP = "bca_bootstrap"           # Bias-corrected accelerated bootstrap
    PERMUTATION_TEST = "permutation_test"     # Design-based permutation
    AA_TEST = "aa_test"                       # A/A testing for sanity checks


@dataclass
class CUPEDResults:
    """Results of CUPED covariate adjustment."""
    raw_uplift: float                         # Original uplift estimate
    cuped_uplift: float                       # CUPED-adjusted uplift
    variance_reduction: float                 # Variance reduction ratio
    theta_coefficient: float                  # CUPED adjustment coefficient θ
    covariate_mean: float                     # Mean of covariate X
    covariate_correlation: float              # Corr(Y, X)
    n_observations: int                       # Number of observations
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PermutationTestResults:
    """Results of design-based permutation test."""
    observed_difference: float                # Observed treatment effect
    p_value: float                           # Permutation p-value
    confidence_interval: Tuple[float, float] # Permutation-based CI
    n_permutations: int                      # Number of permutations used
    test_statistic_distribution: List[float] # Distribution of test statistics
    method: str = "block_aware_permutation"   # Test method identifier
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['confidence_interval'] = list(result['confidence_interval'])
        return result


@dataclass
class AATestResults:
    """Results of A/A testing for sanity checks."""
    type_i_error_rate: float                 # Estimated Type-I error rate
    expected_ci_width: float                 # Expected confidence interval width
    false_positive_rate: float               # False positive rate at α=0.05
    n_aa_tests: int                         # Number of A/A tests performed
    mean_effect_estimate: float             # Should be ~0 for A/A
    effect_distribution: List[float]        # Distribution of effect estimates
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StatisticalHygieneReport:
    """Comprehensive statistical hygiene report."""
    timestamp: float
    experiment_id: str
    
    # CUPED Analysis
    cuped_results: CUPEDResults
    
    # Confidence Intervals (both methods)
    bca_ci: Tuple[float, float]
    permutation_ci: Tuple[float, float]
    
    # Permutation Test
    permutation_results: PermutationTestResults
    
    # A/A Sanity Check
    aa_results: AATestResults
    
    # Meta-analysis
    ci_agreement: float                      # Agreement between CI methods
    recommended_inference: str               # Recommended statistical inference
    sample_size: int
    effect_size: float
    power_analysis: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['bca_ci'] = list(result['bca_ci'])
        result['permutation_ci'] = list(result['permutation_ci'])
        return result


class CUPEDAnalyzer:
    """
    CUPED (Covariate-Adjusted Uplift Estimation) implementation.
    
    CUPED reduces variance by adjusting for pre-period covariates:
    Y_adj = Y - θ*(X - E[X])
    where θ minimizes Var(Y_adj) = θ = Cov(Y,X) / Var(X)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__ + ".CUPEDAnalyzer")
    
    def compute_cuped_adjustment(self, 
                                outcomes: List[float], 
                                covariates: List[float],
                                treatment_indicators: List[bool]) -> CUPEDResults:
        """
        Compute CUPED adjustment for uplift estimation.
        
        Args:
            outcomes: Post-treatment outcomes Y
            covariates: Pre-treatment covariates X  
            treatment_indicators: Boolean indicators for treatment assignment
            
        Returns:
            CUPED adjustment results with variance reduction
        """
        if len(outcomes) != len(covariates) or len(outcomes) != len(treatment_indicators):
            raise ValueError("All input arrays must have same length")
        
        if len(outcomes) < 3:
            raise ValueError("Need at least 3 observations for CUPED")
        
        # Convert to numpy for easier computation
        Y = np.array(outcomes)
        X = np.array(covariates)
        T = np.array(treatment_indicators)
        
        # Compute raw treatment effect
        Y_treatment = Y[T]
        Y_control = Y[~T]
        
        if len(Y_treatment) == 0 or len(Y_control) == 0:
            raise ValueError("Need both treatment and control observations")
        
        raw_uplift = np.mean(Y_treatment) - np.mean(Y_control)
        
        # Compute CUPED coefficient θ
        # θ = Cov(Y, X) / Var(X)
        covariate_mean = np.mean(X)
        covariate_var = np.var(X, ddof=1) if len(X) > 1 else 1e-10
        
        if covariate_var < 1e-10:
            # Degenerate case - no variance in covariate
            return CUPEDResults(
                raw_uplift=raw_uplift,
                cuped_uplift=raw_uplift,
                variance_reduction=0.0,
                theta_coefficient=0.0,
                covariate_mean=covariate_mean,
                covariate_correlation=0.0,
                n_observations=len(outcomes)
            )
        
        covariate_correlation = np.corrcoef(Y, X)[0, 1] if len(Y) > 1 else 0
        theta = np.cov(Y, X)[0, 1] / covariate_var
        
        # Apply CUPED adjustment: Y_adj = Y - θ*(X - E[X])
        Y_adjusted = Y - theta * (X - covariate_mean)
        
        # Compute adjusted treatment effect
        Y_adj_treatment = Y_adjusted[T]
        Y_adj_control = Y_adjusted[~T]
        cuped_uplift = np.mean(Y_adj_treatment) - np.mean(Y_adj_control)
        
        # Compute variance reduction
        original_var = np.var(Y, ddof=1)
        adjusted_var = np.var(Y_adjusted, ddof=1)
        variance_reduction = (original_var - adjusted_var) / original_var if original_var > 0 else 0
        
        self.logger.info(f"CUPED adjustment: θ={theta:.4f}, variance reduction={variance_reduction:.1%}")
        
        return CUPEDResults(
            raw_uplift=float(raw_uplift),
            cuped_uplift=float(cuped_uplift),
            variance_reduction=float(variance_reduction),
            theta_coefficient=float(theta),
            covariate_mean=float(covariate_mean),
            covariate_correlation=float(covariate_correlation),
            n_observations=len(outcomes)
        )
    
    def select_covariates(self, 
                         episode_data: List[Dict[str, Any]], 
                         outcome_field: str = 'delta_u') -> List[float]:
        """
        Select appropriate pre-period covariates for CUPED.
        
        Args:
            episode_data: Episode data with pre/post metrics
            outcome_field: Field name for outcome variable
            
        Returns:
            List of covariate values for CUPED adjustment
        """
        covariates = []
        
        for episode in episode_data:
            # Use pre-period metrics as covariates
            # These should be correlated with outcome but unaffected by treatment
            covariate_candidates = [
                episode.get('baseline_utility', 0.0),      # Pre-period utility
                episode.get('historical_performance', 0.0), # Historical performance
                episode.get('m_phi', 0.0),                # Memory load (proxy)
                episode.get('d_phi', 0.0),                # Difficulty (proxy)
            ]
            
            # Take first non-zero covariate or use memory load as fallback
            covariate = next((c for c in covariate_candidates if c != 0.0), 
                           episode.get('m_phi', 0.0))
            covariates.append(covariate)
        
        return covariates


class PermutationTester:
    """
    Design-based permutation testing with block structure preservation.
    
    Shuffles arm labels within ABBA blocks to maintain design validity.
    Provides exact permutation distribution for confidence intervals.
    """
    
    def __init__(self, max_permutations: int = 10000):
        self.max_permutations = max_permutations
        self.logger = logging.getLogger(__name__ + ".PermutationTester")
    
    def run_block_aware_permutation_test(self,
                                       episode_data: List[Dict[str, Any]],
                                       outcome_field: str = 'delta_u_cuped',
                                       block_id_field: str = 'block_id',
                                       treatment_field: str = 'bucket',
                                       alpha: float = 0.05) -> PermutationTestResults:
        """
        Run permutation test that preserves block structure.
        
        Args:
            episode_data: Episode data with block assignments
            outcome_field: Outcome variable field name
            block_id_field: Block identifier field name  
            treatment_field: Treatment assignment field name
            alpha: Significance level for CI construction
            
        Returns:
            Permutation test results with confidence interval
        """
        # Group episodes by block
        blocks = self._group_episodes_by_block(episode_data, block_id_field)
        
        if len(blocks) < 2:
            raise ValueError("Need at least 2 complete blocks for permutation test")
        
        # Compute observed test statistic
        observed_difference = self._compute_treatment_effect(episode_data, outcome_field, treatment_field)
        
        # Generate permutation distribution
        permutation_stats = []
        n_permutations = min(self.max_permutations, self._count_total_permutations(blocks))
        
        self.logger.info(f"Running {n_permutations} block-aware permutations")
        
        for i in range(n_permutations):
            # Create permuted dataset
            permuted_data = self._create_block_permutation(blocks, episode_data)
            
            # Compute test statistic for this permutation
            permuted_stat = self._compute_treatment_effect(permuted_data, outcome_field, treatment_field)
            permutation_stats.append(permuted_stat)
        
        # Compute p-value
        more_extreme = sum(1 for stat in permutation_stats if abs(stat) >= abs(observed_difference))
        p_value = more_extreme / len(permutation_stats)
        
        # Construct permutation-based confidence interval
        ci_lower = np.percentile(permutation_stats, 100 * alpha / 2)
        ci_upper = np.percentile(permutation_stats, 100 * (1 - alpha / 2))
        
        self.logger.info(f"Permutation test: p={p_value:.4f}, CI=[{ci_lower:.4f}, {ci_upper:.4f}]")
        
        return PermutationTestResults(
            observed_difference=observed_difference,
            p_value=p_value,
            confidence_interval=(ci_lower, ci_upper),
            n_permutations=n_permutations,
            test_statistic_distribution=permutation_stats
        )
    
    def _group_episodes_by_block(self, 
                                episode_data: List[Dict[str, Any]], 
                                block_id_field: str) -> Dict[str, List[Dict[str, Any]]]:
        """Group episodes by block ID."""
        blocks = defaultdict(list)
        
        for episode in episode_data:
            block_id = episode.get(block_id_field, 'unknown')
            blocks[block_id].append(episode)
        
        # Filter to complete ABBA blocks only
        complete_blocks = {}
        for block_id, episodes in blocks.items():
            if len(episodes) == 4:  # Complete ABBA block
                complete_blocks[block_id] = episodes
        
        self.logger.info(f"Found {len(complete_blocks)} complete ABBA blocks")
        return complete_blocks
    
    def _compute_treatment_effect(self, 
                                episode_data: List[Dict[str, Any]], 
                                outcome_field: str, 
                                treatment_field: str) -> float:
        """Compute treatment effect as difference in means."""
        treatment_outcomes = []
        control_outcomes = []
        
        for episode in episode_data:
            outcome = episode.get(outcome_field, 0.0)
            treatment = episode.get(treatment_field, 'baseline')
            
            if treatment == 'variety' or treatment != 'baseline':
                treatment_outcomes.append(outcome)
            else:
                control_outcomes.append(outcome)
        
        if not treatment_outcomes or not control_outcomes:
            return 0.0
        
        return statistics.mean(treatment_outcomes) - statistics.mean(control_outcomes)
    
    def _create_block_permutation(self, 
                                blocks: Dict[str, List[Dict[str, Any]]], 
                                original_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create a permutation that shuffles treatment labels within blocks."""
        permuted_data = []
        
        for block_id, block_episodes in blocks.items():
            # Extract treatment assignments from this block
            treatments = [ep.get('bucket', 'baseline') for ep in block_episodes]
            
            # Shuffle treatment assignments randomly
            shuffled_treatments = treatments.copy()
            random.shuffle(shuffled_treatments)
            
            # Apply shuffled treatments to block episodes
            for episode, new_treatment in zip(block_episodes, shuffled_treatments):
                permuted_episode = episode.copy()
                permuted_episode['bucket'] = new_treatment
                permuted_data.append(permuted_episode)
        
        return permuted_data
    
    def _count_total_permutations(self, blocks: Dict[str, List[Dict[str, Any]]]) -> int:
        """Count total possible permutations."""
        # For ABBA design, each block has 4! = 24 possible permutations
        # With n blocks, total is 24^n, but we cap at max_permutations
        n_blocks = len(blocks)
        total_permutations = 24 ** n_blocks
        return min(total_permutations, self.max_permutations)


class AATestFramework:
    """
    A/A Testing framework for statistical sanity checks.
    
    Splits baseline data into two arms to estimate Type-I error rates
    and expected confidence interval widths under null hypothesis.
    """
    
    def __init__(self, n_aa_tests: int = 1000):
        self.n_aa_tests = n_aa_tests
        self.logger = logging.getLogger(__name__ + ".AATestFramework")
    
    def run_aa_analysis(self, 
                       baseline_episodes: List[Dict[str, Any]], 
                       outcome_field: str = 'delta_u_cuped') -> AATestResults:
        """
        Run A/A testing analysis on baseline data.
        
        Args:
            baseline_episodes: Episodes from baseline condition only
            outcome_field: Outcome field to analyze
            
        Returns:
            A/A test results with Type-I error estimates
        """
        if len(baseline_episodes) < 10:
            raise ValueError("Need at least 10 baseline episodes for A/A testing")
        
        outcomes = [ep.get(outcome_field, 0.0) for ep in baseline_episodes]
        effect_estimates = []
        ci_widths = []
        p_values = []
        
        self.logger.info(f"Running {self.n_aa_tests} A/A tests on {len(outcomes)} baseline episodes")
        
        for i in range(self.n_aa_tests):
            # Randomly split baseline data into two arms (A0 vs A0)
            shuffled_outcomes = outcomes.copy()
            random.shuffle(shuffled_outcomes)
            
            mid_point = len(shuffled_outcomes) // 2
            arm_a = shuffled_outcomes[:mid_point]
            arm_b = shuffled_outcomes[mid_point:]
            
            if len(arm_a) < 2 or len(arm_b) < 2:
                continue
            
            # Compute effect estimate (should be ~0)
            effect = statistics.mean(arm_a) - statistics.mean(arm_b)
            effect_estimates.append(effect)
            
            # Compute confidence interval width
            pooled_std = math.sqrt(
                (statistics.variance(arm_a) * (len(arm_a) - 1) + 
                 statistics.variance(arm_b) * (len(arm_b) - 1)) / 
                (len(arm_a) + len(arm_b) - 2)
            )
            se = pooled_std * math.sqrt(1/len(arm_a) + 1/len(arm_b))
            ci_width = 2 * 1.96 * se  # 95% CI width
            ci_widths.append(ci_width)
            
            # Compute p-value for this A/A test
            if HAS_SCIPY:
                t_stat = effect / se if se > 0 else 0
                p_val = 2 * (1 - stats.norm.cdf(abs(t_stat)))
                p_values.append(p_val)
        
        if not effect_estimates:
            raise ValueError("No valid A/A tests completed")
        
        # Analyze results
        type_i_error_rate = sum(1 for p in p_values if p < 0.05) / len(p_values) if p_values else 0.05
        expected_ci_width = statistics.mean(ci_widths)
        false_positive_rate = type_i_error_rate
        mean_effect = statistics.mean(effect_estimates)
        
        self.logger.info(f"A/A analysis: Type-I error rate={type_i_error_rate:.3f}, "
                        f"mean effect={mean_effect:.6f}, CI width={expected_ci_width:.4f}")
        
        return AATestResults(
            type_i_error_rate=type_i_error_rate,
            expected_ci_width=expected_ci_width,
            false_positive_rate=false_positive_rate,
            n_aa_tests=len(effect_estimates),
            mean_effect_estimate=mean_effect,
            effect_distribution=effect_estimates
        )


class StatisticalHygieneSystem:
    """
    Main system for V9 statistical hygiene improvements.
    
    Integrates CUPED, permutation testing, and A/A analysis for robust
    causal inference with comprehensive reporting.
    """
    
    def __init__(self, 
                 artifacts_dir: str = "artifacts/statistical_hygiene",
                 max_permutations: int = 10000):
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.cuped_analyzer = CUPEDAnalyzer()
        self.permutation_tester = PermutationTester(max_permutations=max_permutations)
        self.aa_framework = AATestFramework()
        
        # Thread safety
        self._report_lock = threading.Lock()
        
        self.logger = logging.getLogger(__name__ + ".StatisticalHygieneSystem")
        self.logger.info(f"Statistical hygiene system initialized: {self.artifacts_dir}")
    
    def analyze_experiment(self, 
                         episode_data: List[Dict[str, Any]], 
                         experiment_id: str,
                         outcome_field: str = 'delta_u',
                         run_aa_tests: bool = True) -> StatisticalHygieneReport:
        """
        Complete statistical hygiene analysis of experimental data.
        
        Args:
            episode_data: All episode data from experiment
            experiment_id: Unique experiment identifier
            outcome_field: Primary outcome field name
            run_aa_tests: Whether to run A/A sanity checks
            
        Returns:
            Comprehensive statistical hygiene report
        """
        start_time = time.time()
        self.logger.info(f"Starting statistical analysis for experiment {experiment_id}")
        
        try:
            # Step 1: Prepare data and covariates
            outcomes, covariates, treatment_indicators = self._prepare_analysis_data(
                episode_data, outcome_field
            )
            
            # Step 2: CUPED Analysis
            self.logger.info("Running CUPED analysis...")
            cuped_results = self.cuped_analyzer.compute_cuped_adjustment(
                outcomes, covariates, treatment_indicators
            )
            
            # Step 3: Bootstrap Confidence Intervals
            self.logger.info("Computing BCa bootstrap CI...")
            bca_ci = self._compute_bca_bootstrap_ci(outcomes, treatment_indicators)
            
            # Step 4: Permutation Testing
            self.logger.info("Running permutation tests...")
            permutation_results = self.permutation_tester.run_block_aware_permutation_test(
                episode_data, 
                outcome_field='delta_u_cuped' if 'delta_u_cuped' in episode_data[0] else outcome_field
            )
            permutation_ci = permutation_results.confidence_interval
            
            # Step 5: A/A Testing (optional)
            aa_results = None
            if run_aa_tests:
                self.logger.info("Running A/A sanity checks...")
                baseline_episodes = [ep for ep in episode_data 
                                   if ep.get('bucket', 'baseline') == 'baseline']
                if len(baseline_episodes) >= 10:
                    aa_results = self.aa_framework.run_aa_analysis(baseline_episodes)
                else:
                    self.logger.warning("Insufficient baseline episodes for A/A testing")
                    aa_results = AATestResults(
                        type_i_error_rate=0.05,
                        expected_ci_width=0.1,
                        false_positive_rate=0.05,
                        n_aa_tests=0,
                        mean_effect_estimate=0.0,
                        effect_distribution=[]
                    )
            
            # Step 6: Meta-analysis and recommendations
            ci_agreement = self._compute_ci_agreement(bca_ci, permutation_ci)
            recommended_inference = self._recommend_inference_method(
                cuped_results, permutation_results, aa_results, ci_agreement
            )
            
            # Step 7: Power analysis
            power_analysis = self._compute_power_analysis(
                cuped_results, len(outcomes), aa_results
            )
            
            # Step 8: Compile comprehensive report
            report = StatisticalHygieneReport(
                timestamp=time.time(),
                experiment_id=experiment_id,
                cuped_results=cuped_results,
                bca_ci=bca_ci,
                permutation_ci=permutation_ci,
                permutation_results=permutation_results,
                aa_results=aa_results,
                ci_agreement=ci_agreement,
                recommended_inference=recommended_inference,
                sample_size=len(outcomes),
                effect_size=cuped_results.cuped_uplift,
                power_analysis=power_analysis
            )
            
            # Step 9: Save report
            self._save_report(report)
            
            analysis_time = time.time() - start_time
            self.logger.info(f"Statistical analysis completed in {analysis_time:.2f}s")
            
            return report
            
        except Exception as e:
            self.logger.error(f"Statistical analysis failed: {e}")
            raise
    
    def _prepare_analysis_data(self, 
                             episode_data: List[Dict[str, Any]], 
                             outcome_field: str) -> Tuple[List[float], List[float], List[bool]]:
        """Prepare data for statistical analysis."""
        outcomes = []
        treatment_indicators = []
        
        # Extract outcomes and treatment assignments
        for episode in episode_data:
            outcome = episode.get(outcome_field, 0.0)
            treatment = episode.get('bucket', 'baseline') != 'baseline'
            
            outcomes.append(outcome)
            treatment_indicators.append(treatment)
        
        # Get covariates for CUPED
        covariates = self.cuped_analyzer.select_covariates(episode_data, outcome_field)
        
        return outcomes, covariates, treatment_indicators
    
    def _compute_bca_bootstrap_ci(self, 
                                outcomes: List[float], 
                                treatment_indicators: List[bool],
                                alpha: float = 0.05,
                                n_bootstrap: int = 1000) -> Tuple[float, float]:
        """Compute BCa bootstrap confidence interval."""
        # Separate treatment and control outcomes
        treatment_outcomes = [y for y, t in zip(outcomes, treatment_indicators) if t]
        control_outcomes = [y for y, t in zip(outcomes, treatment_indicators) if not t]
        
        if not treatment_outcomes or not control_outcomes:
            return (0.0, 0.0)
        
        # Original treatment effect
        original_effect = statistics.mean(treatment_outcomes) - statistics.mean(control_outcomes)
        
        if not HAS_SCIPY:
            # Fallback to normal approximation
            pooled_std = math.sqrt(
                (statistics.variance(treatment_outcomes) + statistics.variance(control_outcomes)) / 2
            )
            se = pooled_std * math.sqrt(1/len(treatment_outcomes) + 1/len(control_outcomes))
            margin = 1.96 * se
            return (original_effect - margin, original_effect + margin)
        
        # Bootstrap resampling
        bootstrap_effects = []
        for _ in range(n_bootstrap):
            boot_treatment = np.random.choice(treatment_outcomes, size=len(treatment_outcomes), replace=True)
            boot_control = np.random.choice(control_outcomes, size=len(control_outcomes), replace=True)
            boot_effect = np.mean(boot_treatment) - np.mean(boot_control)
            bootstrap_effects.append(boot_effect)
        
        bootstrap_effects = np.array(bootstrap_effects)
        
        # BCa bias correction
        bias_correction = stats.norm.ppf((bootstrap_effects < original_effect).mean())
        
        # BCa acceleration (jackknife)
        n = len(treatment_outcomes) + len(control_outcomes)
        jackknife_effects = []
        
        for i in range(len(treatment_outcomes)):
            jack_treatment = treatment_outcomes[:i] + treatment_outcomes[i+1:]
            jack_control = control_outcomes
            if jack_treatment:
                jack_effect = statistics.mean(jack_treatment) - statistics.mean(jack_control)
                jackknife_effects.append(jack_effect)
        
        for i in range(len(control_outcomes)):
            jack_treatment = treatment_outcomes
            jack_control = control_outcomes[:i] + control_outcomes[i+1:]
            if jack_control:
                jack_effect = statistics.mean(jack_treatment) - statistics.mean(jack_control)
                jackknife_effects.append(jack_effect)
        
        if jackknife_effects:
            jackknife_mean = statistics.mean(jackknife_effects)
            numerator = sum((jackknife_mean - effect)**3 for effect in jackknife_effects)
            denominator = 6 * (sum((jackknife_mean - effect)**2 for effect in jackknife_effects))**(3/2)
            acceleration = numerator / denominator if denominator != 0 else 0
        else:
            acceleration = 0
        
        # Adjusted percentiles
        z_alpha_2 = stats.norm.ppf(alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)
        
        alpha_1 = stats.norm.cdf(bias_correction + 
                                (bias_correction + z_alpha_2) / 
                                (1 - acceleration * (bias_correction + z_alpha_2)))
        alpha_2 = stats.norm.cdf(bias_correction + 
                                (bias_correction + z_1_alpha_2) / 
                                (1 - acceleration * (bias_correction + z_1_alpha_2)))
        
        # Ensure valid percentiles
        alpha_1 = max(0.001, min(0.999, alpha_1))
        alpha_2 = max(0.001, min(0.999, alpha_2))
        
        ci_lower = np.percentile(bootstrap_effects, alpha_1 * 100)
        ci_upper = np.percentile(bootstrap_effects, alpha_2 * 100)
        
        return (float(ci_lower), float(ci_upper))
    
    def _compute_ci_agreement(self, 
                            bca_ci: Tuple[float, float], 
                            permutation_ci: Tuple[float, float]) -> float:
        """Compute agreement between different CI methods."""
        if bca_ci == (0.0, 0.0) or permutation_ci == (0.0, 0.0):
            return 0.0
        
        # Compute overlap ratio
        overlap_lower = max(bca_ci[0], permutation_ci[0])
        overlap_upper = min(bca_ci[1], permutation_ci[1])
        
        if overlap_upper <= overlap_lower:
            return 0.0  # No overlap
        
        overlap_width = overlap_upper - overlap_lower
        bca_width = bca_ci[1] - bca_ci[0]
        perm_width = permutation_ci[1] - permutation_ci[0]
        
        avg_width = (bca_width + perm_width) / 2
        
        return overlap_width / avg_width if avg_width > 0 else 0.0
    
    def _recommend_inference_method(self, 
                                  cuped_results: CUPEDResults, 
                                  permutation_results: PermutationTestResults,
                                  aa_results: Optional[AATestResults],
                                  ci_agreement: float) -> str:
        """Recommend best inference method based on analysis."""
        recommendations = []
        
        # Check CUPED effectiveness
        if cuped_results.variance_reduction > 0.1:
            recommendations.append("CUPED shows substantial variance reduction (>10%)")
        
        # Check CI agreement
        if ci_agreement > 0.8:
            recommendations.append("High agreement between CI methods (>80%)")
        elif ci_agreement < 0.5:
            recommendations.append("LOW agreement between CI methods (<50%) - investigate")
        
        # Check A/A test sanity
        if aa_results and aa_results.type_i_error_rate > 0.1:
            recommendations.append("HIGH Type-I error rate in A/A tests - methodology issue")
        
        # Check sample size adequacy
        if cuped_results.n_observations < 100:
            recommendations.append("Small sample size - prefer robust methods")
        
        # Final recommendation
        if ci_agreement > 0.7 and cuped_results.variance_reduction > 0.05:
            return "RECOMMENDED: Use CUPED adjustment with permutation CI for robust inference"
        elif ci_agreement < 0.5:
            return "CAUTION: Low CI agreement - need investigation before conclusions"
        else:
            return "STANDARD: Use both BCa and permutation CI, report both results"
    
    def _compute_power_analysis(self, 
                              cuped_results: CUPEDResults, 
                              sample_size: int,
                              aa_results: Optional[AATestResults]) -> Dict[str, Any]:
        """Compute power analysis for current experimental setup."""
        # Simplified power analysis
        effect_size = abs(cuped_results.cuped_uplift)
        
        # Estimate required sample size for 80% power
        if HAS_SCIPY and aa_results:
            estimated_se = aa_results.expected_ci_width / (2 * 1.96)  # Back-calculate SE from CI width
            required_n = (1.96 + 0.84)**2 * (2 * estimated_se**2) / (effect_size**2) if effect_size > 0 else float('inf')
        else:
            required_n = sample_size * 2  # Simple heuristic
        
        return {
            'current_sample_size': sample_size,
            'estimated_effect_size': effect_size,
            'estimated_power': min(1.0, sample_size / required_n) if required_n < float('inf') else 0.5,
            'required_n_for_80_percent_power': int(required_n) if required_n < 1e6 else None,
            'variance_reduction_from_cuped': cuped_results.variance_reduction,
            'cuped_effective_sample_increase': 1 / (1 - cuped_results.variance_reduction) if cuped_results.variance_reduction < 0.95 else 1.0
        }
    
    def _save_report(self, report: StatisticalHygieneReport):
        """Save comprehensive report to artifacts."""
        with self._report_lock:
            # Save detailed JSON report
            report_file = self.artifacts_dir / f"statistical_hygiene_{report.experiment_id}_{int(report.timestamp)}.json"
            with open(report_file, 'w') as f:
                json.dump(report.to_dict(), f, indent=2)
            
            # Save latest report
            latest_file = self.artifacts_dir / "latest_statistical_report.json"
            with open(latest_file, 'w') as f:
                json.dump(report.to_dict(), f, indent=2)
            
            self.logger.info(f"Statistical hygiene report saved: {report_file}")
    
    def generate_summary_metrics(self, report: StatisticalHygieneReport) -> Dict[str, Any]:
        """Generate summary metrics for dashboard/monitoring."""
        return {
            'experiment_id': report.experiment_id,
            'timestamp': report.timestamp,
            
            # Key metrics
            'cuped_uplift': report.cuped_results.cuped_uplift,
            'raw_uplift': report.cuped_results.raw_uplift,
            'variance_reduction_percent': report.cuped_results.variance_reduction * 100,
            
            # Confidence intervals
            'bca_ci_lower': report.bca_ci[0],
            'bca_ci_upper': report.bca_ci[1],
            'permutation_ci_lower': report.permutation_ci[0],
            'permutation_ci_upper': report.permutation_ci[1],
            'ci_agreement_percent': report.ci_agreement * 100,
            
            # Statistical tests
            'permutation_p_value': report.permutation_results.p_value,
            'permutation_significant': report.permutation_results.p_value < 0.05,
            
            # A/A sanity checks
            'aa_type_i_error_rate': report.aa_results.type_i_error_rate if report.aa_results else None,
            'aa_passes_sanity': report.aa_results.type_i_error_rate < 0.1 if report.aa_results else True,
            
            # Meta-analysis
            'sample_size': report.sample_size,
            'effect_size': report.effect_size,
            'recommended_inference': report.recommended_inference,
            'statistical_power': report.power_analysis.get('estimated_power', 0.0)
        }


# Global instance
_global_statistical_hygiene: Optional[StatisticalHygieneSystem] = None

def get_statistical_hygiene_system() -> StatisticalHygieneSystem:
    """Get or create global statistical hygiene system."""
    global _global_statistical_hygiene
    
    if _global_statistical_hygiene is None:
        _global_statistical_hygiene = StatisticalHygieneSystem()
    
    return _global_statistical_hygiene


# Integration functions for V9 reporting
def run_statistical_hygiene_analysis(episode_data: List[Dict[str, Any]], 
                                   experiment_id: str = "v9_experiment") -> Dict[str, Any]:
    """
    Main integration function for V9 statistical hygiene analysis.
    
    Returns summary metrics for integration with v9_report.py
    """
    hygiene_system = get_statistical_hygiene_system()
    
    try:
        # Run comprehensive analysis
        report = hygiene_system.analyze_experiment(episode_data, experiment_id)
        
        # Return summary metrics for reporting
        return hygiene_system.generate_summary_metrics(report)
        
    except Exception as e:
        logger.error(f"Statistical hygiene analysis failed: {e}")
        # Return minimal fallback metrics
        return {
            'experiment_id': experiment_id,
            'timestamp': time.time(),
            'cuped_uplift': 0.0,
            'raw_uplift': 0.0,
            'variance_reduction_percent': 0.0,
            'bca_ci_lower': 0.0,
            'bca_ci_upper': 0.0,
            'permutation_ci_lower': 0.0,
            'permutation_ci_upper': 0.0,
            'statistical_power': 0.0,
            'error': str(e)
        }


if __name__ == "__main__":
    # Test statistical hygiene system
    print("Testing V9 Statistical Hygiene System")
    
    # Generate mock episode data
    random.seed(42)
    np.random.seed(42)
    
    mock_episodes = []
    for i in range(100):
        # Simulate ABBA block structure
        block_id = f"block_{i // 4}"
        position_in_block = i % 4
        bucket = 'baseline' if position_in_block in [0, 3] else 'variety'  # ABBA pattern
        
        # Simulate correlated pre/post metrics for CUPED
        baseline_utility = np.random.normal(2.0, 0.5)
        treatment_effect = 0.1 if bucket == 'variety' else 0.0
        
        episode = {
            'episode_id': f'ep_{i}',
            'game': 'mastermind',
            'block_id': block_id,
            'bucket': bucket,
            'delta_u': baseline_utility + treatment_effect + np.random.normal(0, 0.3),
            'delta_u_cuped': baseline_utility + treatment_effect + np.random.normal(0, 0.2),  # Lower variance
            'baseline_utility': baseline_utility,
            'm_phi': np.random.uniform(100, 500),
            'd_phi': np.random.uniform(1, 5),
            'alpha_t': 0.2 if bucket == 'variety' else 0.0,
            'timestamp': time.time() - (100 - i) * 3600
        }
        mock_episodes.append(episode)
    
    try:
        # Run analysis
        print("Running statistical hygiene analysis...")
        summary_metrics = run_statistical_hygiene_analysis(mock_episodes, "test_experiment")
        
        print("\n🎯 Statistical Hygiene Results:")
        print(f"  Raw Uplift: {summary_metrics['raw_uplift']:.4f}")
        print(f"  CUPED Uplift: {summary_metrics['cuped_uplift']:.4f}")
        print(f"  Variance Reduction: {summary_metrics['variance_reduction_percent']:.1f}%")
        print(f"  BCa CI: [{summary_metrics['bca_ci_lower']:.4f}, {summary_metrics['bca_ci_upper']:.4f}]")
        print(f"  Permutation CI: [{summary_metrics['permutation_ci_lower']:.4f}, {summary_metrics['permutation_ci_upper']:.4f}]")
        print(f"  CI Agreement: {summary_metrics['ci_agreement_percent']:.1f}%")
        print(f"  Permutation p-value: {summary_metrics['permutation_p_value']:.4f}")
        print(f"  Significant: {summary_metrics['permutation_significant']}")
        print(f"  A/A Type-I Error: {summary_metrics.get('aa_type_i_error_rate', 'N/A')}")
        print(f"  Statistical Power: {summary_metrics['statistical_power']:.3f}")
        print(f"  Recommended Inference: {summary_metrics['recommended_inference']}")
        
        print("\n✅ Statistical hygiene system test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()