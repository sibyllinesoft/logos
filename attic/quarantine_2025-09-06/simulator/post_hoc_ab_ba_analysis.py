"""
Post-hoc AB/BA Analysis System
===============================

Implements post-hoc analysis of 1,345 episodes partitioned by time to rule out mix drift.
From TODO.md: "run a post-hoc AB/BA on the same 1,345 episodes partitioned by time to rule out 
mix drift (φ/ψ/D composition) and confirm CUPED residuals stayed stationary"

Key Components:
1. EpisodePartitioner: Temporal AB/BA partitioning of episodes
2. MixDriftDetector: Detection of φ/ψ/D composition changes over time
3. CUPEDAnalyzer: CUPED residuals stationarity analysis
4. ThetaUpdateAnalyzer: Analysis of accepted θ-updates and magnitudes
5. KendallTauAnalyzer: τ(D, latency) correlation analysis by family
6. DCRUnsatAnalyzer: DCR and UNSAT core redundancy analysis
7. PostHocAnalysisOrchestrator: Orchestrates complete analysis pipeline
"""

import time
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict, Counter
import scipy.stats
import warnings

# Suppress numpy warnings that are not actual errors
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in scalar divide")
from scipy.stats import chi2_contingency, kstest
from statsmodels.tsa.stattools import adfuller
from enum import Enum
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

logger = logging.getLogger(__name__)


@dataclass
class EpisodeData:
    """Represents a single episode's data for analysis."""
    
    episode_id: str
    timestamp: float
    
    # Mix composition 
    phi_type: str      # e.g., "simple", "medium", "complex"
    psi_type: str      # e.g., "baseline", "variant"
    d_complexity: str  # e.g., "low", "medium", "high"
    
    # Performance metrics
    success_rate: float
    latency_p95_ms: float
    lcb_value: float
    struggle_mass: float
    
    # Technical metrics
    dominance_violations: int
    ece_score: float
    dnmr_rate: float
    dcr_rate: float
    rih_rate: float
    
    # CUPED residuals
    cuped_residual: float
    
    # Family classification
    family: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
            "phi_type": self.phi_type,
            "psi_type": self.psi_type, 
            "d_complexity": self.d_complexity,
            "success_rate": self.success_rate,
            "latency_p95_ms": self.latency_p95_ms,
            "lcb_value": self.lcb_value,
            "struggle_mass": self.struggle_mass,
            "dominance_violations": self.dominance_violations,
            "ece_score": self.ece_score,
            "dnmr_rate": self.dnmr_rate,
            "dcr_rate": self.dcr_rate,
            "rih_rate": self.rih_rate,
            "cuped_residual": self.cuped_residual,
            "family": self.family
        }


class EpisodePartitioner:
    """
    Partitions episodes temporally for AB/BA analysis.
    
    Implements the partitioning strategy from TODO.md:
    A=early, B=late, then reverse for statistical validation.
    """
    
    def __init__(self, episodes: List[EpisodeData]):
        self.episodes = sorted(episodes, key=lambda x: x.timestamp)
        self.total_episodes = len(episodes)
        
        logger.info(f"Episode partitioner initialized with {self.total_episodes} episodes")
    
    def partition_ab_ba(self) -> Dict[str, List[EpisodeData]]:
        """
        Partition episodes into AB and BA groups for comparison.
        
        Returns:
            Dictionary with partitioned episode groups
        """
        
        # Split episodes temporally
        midpoint = self.total_episodes // 2
        
        early_episodes = self.episodes[:midpoint]
        late_episodes = self.episodes[midpoint:]
        
        # Create AB and BA partitions
        partitions = {
            "A_early": early_episodes[:len(early_episodes)//2],
            "B_late": late_episodes[:len(late_episodes)//2], 
            "B_early": early_episodes[len(early_episodes)//2:],
            "A_late": late_episodes[len(late_episodes)//2:]
        }
        
        # Summary statistics
        partition_summary = {
            "total_episodes": self.total_episodes,
            "partition_sizes": {name: len(group) for name, group in partitions.items()},
            "temporal_ranges": {
                name: (min(ep.timestamp for ep in group), max(ep.timestamp for ep in group))
                for name, group in partitions.items()
            }
        }
        
        logger.info(f"AB/BA partitioning complete: {partition_summary['partition_sizes']}")
        
        return {
            "partitions": partitions,
            "summary": partition_summary
        }


class MixDriftDetector:
    """
    Detects φ/ψ/D composition changes over time using chi-square goodness of fit.
    
    Tests the null hypothesis that mix composition remained constant throughout
    the experimental period.
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        
        logger.info(f"Mix drift detector initialized with α={significance_level}")
    
    def analyze_mix_drift(self, partitions: Dict[str, List[EpisodeData]]) -> Dict[str, Any]:
        """
        Analyze mix drift across temporal partitions.
        
        Args:
            partitions: Partitioned episode data
            
        Returns:
            Analysis results with drift detection
        """
        
        # Combine early vs late episodes for temporal comparison
        early_episodes = partitions["A_early"] + partitions["B_early"]
        late_episodes = partitions["A_late"] + partitions["B_late"]
        
        # Analyze each mix dimension
        drift_results = {}
        
        # Phi type drift
        phi_drift = self._test_categorical_drift(
            early_episodes, late_episodes, 
            lambda ep: ep.phi_type, 
            "phi_type"
        )
        drift_results["phi_type"] = phi_drift
        
        # Psi type drift  
        psi_drift = self._test_categorical_drift(
            early_episodes, late_episodes,
            lambda ep: ep.psi_type,
            "psi_type" 
        )
        drift_results["psi_type"] = psi_drift
        
        # D complexity drift
        d_drift = self._test_categorical_drift(
            early_episodes, late_episodes,
            lambda ep: ep.d_complexity,
            "d_complexity"
        )
        drift_results["d_complexity"] = d_drift
        
        # Overall drift assessment
        any_significant_drift = any(
            result["significant_drift"] for result in drift_results.values()
        )
        
        return {
            "any_significant_drift": any_significant_drift,
            "drift_by_dimension": drift_results,
            "significance_level": self.significance_level,
            "early_episodes": len(early_episodes),
            "late_episodes": len(late_episodes)
        }
    
    def _test_categorical_drift(
        self,
        early_episodes: List[EpisodeData],
        late_episodes: List[EpisodeData],
        category_extractor: callable,
        category_name: str
    ) -> Dict[str, Any]:
        """Test for drift in a categorical variable."""
        
        # Count categories in each period
        early_counts = Counter(category_extractor(ep) for ep in early_episodes)
        late_counts = Counter(category_extractor(ep) for ep in late_episodes)
        
        # Get all categories
        all_categories = set(early_counts.keys()) | set(late_counts.keys())
        
        # Create contingency table
        contingency_table = []
        for category in sorted(all_categories):
            row = [
                early_counts.get(category, 0),
                late_counts.get(category, 0)
            ]
            contingency_table.append(row)
        
        contingency_table = np.array(contingency_table)
        
        # Chi-square test
        chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
        significant_drift = p_value < self.significance_level
        
        # Effect size (Cramér's V)
        n = np.sum(contingency_table)
        cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
        
        return {
            "category_name": category_name,
            "chi2_statistic": chi2_stat,
            "p_value": p_value,
            "degrees_of_freedom": dof,
            "significant_drift": significant_drift,
            "cramers_v": cramers_v,
            "early_distribution": dict(early_counts),
            "late_distribution": dict(late_counts),
            "contingency_table": contingency_table.tolist()
        }


class CUPEDAnalyzer:
    """
    Analyzes CUPED residuals for stationarity using Augmented Dickey-Fuller test.
    
    CUPED (Controlled-experiment Using Pre-Experiment Data) residuals should remain
    stationary if there's no systematic drift in the underlying process.
    """
    
    def __init__(self, stationarity_threshold: float = 0.05):
        self.stationarity_threshold = stationarity_threshold
        
        logger.info(f"CUPED analyzer initialized with stationarity threshold={stationarity_threshold}")
    
    def analyze_cuped_stationarity(
        self, 
        episodes: List[EpisodeData]
    ) -> Dict[str, Any]:
        """
        Analyze CUPED residuals for stationarity.
        
        Args:
            episodes: Episode data with CUPED residuals
            
        Returns:
            Stationarity analysis results
        """
        
        # Extract CUPED residuals in temporal order
        episodes_sorted = sorted(episodes, key=lambda x: x.timestamp)
        cuped_residuals = [ep.cuped_residual for ep in episodes_sorted]
        
        if len(cuped_residuals) < 10:
            return {
                "error": "insufficient_data",
                "message": "Need at least 10 episodes for stationarity analysis"
            }
        
        # Augmented Dickey-Fuller test
        adf_result = adfuller(cuped_residuals, autolag='AIC')
        adf_statistic, adf_p_value = adf_result[0], adf_result[1]
        adf_critical_values = adf_result[4]
        
        # Stationarity assessment (null hypothesis: non-stationary)
        is_stationary = adf_p_value < self.stationarity_threshold
        
        # Additional diagnostic statistics with safety checks
        residuals_array = np.array(cuped_residuals)
        mean_residual = float(np.mean(residuals_array)) if len(residuals_array) > 0 else 0.0
        std_residual = float(np.std(residuals_array)) if len(residuals_array) > 0 else 0.0
        
        # Rolling statistics for visual inspection
        window_size = min(50, len(cuped_residuals) // 4)
        rolling_means = []
        rolling_stds = []
        
        for i in range(window_size, len(cuped_residuals)):
            window = residuals_array[i-window_size:i]
            if len(window) > 0:
                rolling_means.append(float(np.mean(window)))
                rolling_stds.append(float(np.std(window)))
            else:
                rolling_means.append(0.0)
                rolling_stds.append(0.0)
        
        # Trend analysis
        timestamps = [ep.timestamp for ep in episodes_sorted]
        trend_slope, trend_intercept, trend_r, trend_p, trend_stderr = scipy.stats.linregress(
            timestamps, cuped_residuals
        )
        significant_trend = trend_p < self.stationarity_threshold
        
        return {
            "is_stationary": is_stationary,
            "adf_statistic": adf_statistic,
            "adf_p_value": adf_p_value,
            "adf_critical_values": adf_critical_values,
            "mean_residual": mean_residual,
            "std_residual": std_residual,
            "trend_analysis": {
                "slope": trend_slope,
                "intercept": trend_intercept,
                "r_squared": trend_r**2,
                "p_value": trend_p,
                "significant_trend": significant_trend
            },
            "rolling_statistics": {
                "window_size": window_size,
                "rolling_means": rolling_means,
                "rolling_stds": rolling_stds
            },
            "n_episodes": len(cuped_residuals),
            "stationarity_threshold": self.stationarity_threshold
        }


class ThetaUpdateAnalyzer:
    """
    Analyzes accepted θ-updates count and magnitudes.
    
    Examines trust region utilization and parameter update patterns.
    """
    
    def __init__(self):
        logger.info("Theta update analyzer initialized")
    
    def analyze_theta_updates(
        self, 
        theta_update_log: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyze theta update patterns and trust region utilization.
        
        Args:
            theta_update_log: Log of theta updates from scheduler
            
        Returns:
            Analysis of update patterns
        """
        
        if not theta_update_log:
            return {
                "total_updates_proposed": 0,
                "total_updates_accepted": 0,
                "acceptance_rate": 0.0,
                "analysis": "no_updates_found"
            }
        
        # Extract update statistics
        total_proposed = len(theta_update_log)
        accepted_updates = [update for update in theta_update_log if update.get('accepted', False)]
        total_accepted = len(accepted_updates)
        acceptance_rate = total_accepted / total_proposed if total_proposed > 0 else 0.0
        
        # Analyze update magnitudes
        update_magnitudes = []
        trust_region_utilizations = []
        parameter_changes = defaultdict(list)
        
        for update in accepted_updates:
            # L2 norm of update
            if 'l2_norm_delta' in update:
                update_magnitudes.append(update['l2_norm_delta'])
                
            # Trust region utilization
            if 'l2_norm_delta' in update and 'trust_region_radius' in update:
                utilization = update['l2_norm_delta'] / update['trust_region_radius']
                trust_region_utilizations.append(utilization)
                
            # Per-parameter changes
            if 'update_delta' in update:
                for param_name, delta in update['update_delta'].items():
                    parameter_changes[param_name].append(abs(delta))
        
        # Summary statistics
        magnitude_stats = {}
        if update_magnitudes:
            magnitude_stats = {
                "mean": np.mean(update_magnitudes),
                "std": np.std(update_magnitudes),
                "median": np.median(update_magnitudes),
                "min": np.min(update_magnitudes),
                "max": np.max(update_magnitudes)
            }
        
        utilization_stats = {}
        if trust_region_utilizations:
            utilization_stats = {
                "mean": np.mean(trust_region_utilizations),
                "std": np.std(trust_region_utilizations),
                "median": np.median(trust_region_utilizations),
                "fraction_above_50pct": np.mean([u > 0.5 for u in trust_region_utilizations]),
                "fraction_above_80pct": np.mean([u > 0.8 for u in trust_region_utilizations])
            }
        
        # Per-parameter analysis
        parameter_analysis = {}
        for param_name, deltas in parameter_changes.items():
            if deltas:
                parameter_analysis[param_name] = {
                    "mean_abs_change": np.mean(deltas),
                    "std_abs_change": np.std(deltas),
                    "max_abs_change": np.max(deltas),
                    "n_updates": len(deltas)
                }
        
        return {
            "total_updates_proposed": total_proposed,
            "total_updates_accepted": total_accepted,
            "acceptance_rate": acceptance_rate,
            "update_magnitude_statistics": magnitude_stats,
            "trust_region_utilization": utilization_stats,
            "parameter_analysis": parameter_analysis,
            "temporal_pattern": self._analyze_temporal_pattern(accepted_updates)
        }
    
    def _analyze_temporal_pattern(self, accepted_updates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze temporal pattern of accepted updates."""
        
        if len(accepted_updates) < 2:
            return {"pattern": "insufficient_data"}
        
        # Extract timestamps
        timestamps = [update.get('timestamp', 0) for update in accepted_updates]
        timestamps = sorted([t for t in timestamps if t > 0])
        
        if len(timestamps) < 2:
            return {"pattern": "no_timestamps"}
        
        # Inter-update intervals
        intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        
        return {
            "pattern": "temporal_analysis",
            "n_accepted": len(accepted_updates),
            "time_span_hours": (max(timestamps) - min(timestamps)) / 3600,
            "mean_interval_hours": np.mean(intervals) / 3600,
            "std_interval_hours": np.std(intervals) / 3600,
            "min_interval_hours": np.min(intervals) / 3600,
            "max_interval_hours": np.max(intervals) / 3600
        }


class KendallTauAnalyzer:
    """
    Analyzes Kendall's τ correlation between D complexity and p95 latency by family.
    
    From TODO.md: "Kendall's τ between D and p95 latency by family—expect ≥0.6"
    """
    
    def __init__(self, min_correlation: float = 0.6):
        self.min_correlation = min_correlation
        
        logger.info(f"Kendall τ analyzer initialized with min_correlation={min_correlation}")
    
    def analyze_kendall_tau(
        self, 
        episodes: List[EpisodeData]
    ) -> Dict[str, Any]:
        """
        Analyze Kendall's τ correlation between D complexity and latency by family.
        
        Args:
            episodes: Episode data
            
        Returns:
            Correlation analysis results
        """
        
        # Group episodes by family
        episodes_by_family = defaultdict(list)
        for ep in episodes:
            episodes_by_family[ep.family].append(ep)
        
        family_correlations = {}
        all_correlations = []
        families_meeting_threshold = 0
        
        for family, family_episodes in episodes_by_family.items():
            if len(family_episodes) < 5:  # Need minimum sample size
                family_correlations[family] = {
                    "error": "insufficient_data",
                    "n_episodes": len(family_episodes)
                }
                continue
            
            # Map D complexity to ordinal values
            complexity_mapping = {"low": 1, "medium": 2, "high": 3}
            
            d_values = []
            latency_values = []
            
            for ep in family_episodes:
                d_ordinal = complexity_mapping.get(ep.d_complexity, 2)  # Default to medium
                d_values.append(d_ordinal)
                latency_values.append(ep.latency_p95_ms)
            
            if len(set(d_values)) < 2:  # Need variation in D complexity
                family_correlations[family] = {
                    "error": "no_variation_in_d_complexity",
                    "n_episodes": len(family_episodes)
                }
                continue
            
            # Kendall's τ correlation
            tau, p_value = scipy.stats.kendalltau(d_values, latency_values)
            
            meets_threshold = tau >= self.min_correlation
            if meets_threshold:
                families_meeting_threshold += 1
            
            all_correlations.append(tau)
            
            family_correlations[family] = {
                "kendall_tau": tau,
                "p_value": p_value,
                "meets_threshold": meets_threshold,
                "n_episodes": len(family_episodes),
                "d_complexity_distribution": Counter(ep.d_complexity for ep in family_episodes),
                "latency_range": (min(latency_values), max(latency_values))
            }
        
        # Overall assessment
        total_families = len([f for f in family_correlations.values() if "kendall_tau" in f])
        fraction_meeting_threshold = families_meeting_threshold / total_families if total_families > 0 else 0.0
        
        overall_stats = {}
        if all_correlations:
            overall_stats = {
                "mean_tau": np.mean(all_correlations),
                "median_tau": np.median(all_correlations),
                "std_tau": np.std(all_correlations),
                "min_tau": np.min(all_correlations),
                "max_tau": np.max(all_correlations)
            }
        
        return {
            "overall_assessment": {
                "fraction_families_meeting_threshold": fraction_meeting_threshold,
                "families_meeting_threshold": families_meeting_threshold,
                "total_families_analyzed": total_families,
                "min_correlation_threshold": self.min_correlation
            },
            "per_family_results": family_correlations,
            "overall_statistics": overall_stats,
            "recommendation": (
                "correlation_requirement_met" if fraction_meeting_threshold >= 0.8
                else "correlation_requirement_not_met"
            )
        }


class DCRUnsatAnalyzer:
    """
    Analyzes DCR (Domain Constraint Rejection) and UNSAT core redundancy.
    
    From TODO.md: "DCR stayed ≤5% while decoy UNSAT cores remained non-redundant"
    """
    
    def __init__(self, dcr_threshold: float = 0.05):
        self.dcr_threshold = dcr_threshold
        
        logger.info(f"DCR UNSAT analyzer initialized with DCR threshold={dcr_threshold}")
    
    def analyze_dcr_unsat(
        self, 
        episodes: List[EpisodeData]
    ) -> Dict[str, Any]:
        """
        Analyze DCR rates and UNSAT core redundancy patterns.
        
        Args:
            episodes: Episode data
            
        Returns:
            DCR and UNSAT analysis results
        """
        
        # Extract DCR rates
        dcr_rates = [ep.dcr_rate for ep in episodes]
        
        # DCR statistics
        dcr_stats = {
            "mean": np.mean(dcr_rates),
            "std": np.std(dcr_rates),
            "median": np.median(dcr_rates),
            "p95": np.percentile(dcr_rates, 95),
            "max": np.max(dcr_rates),
            "fraction_above_threshold": np.mean([dcr > self.dcr_threshold for dcr in dcr_rates])
        }
        
        # Check DCR requirement
        dcr_requirement_met = dcr_stats["p95"] <= self.dcr_threshold
        
        # Time series analysis of DCR
        episodes_sorted = sorted(episodes, key=lambda x: x.timestamp)
        dcr_timeseries = [ep.dcr_rate for ep in episodes_sorted]
        
        # Trend analysis
        timestamps = [ep.timestamp for ep in episodes_sorted]
        dcr_trend_slope, _, dcr_trend_r, dcr_trend_p, _ = scipy.stats.linregress(
            timestamps, dcr_timeseries
        )
        dcr_trend_significant = dcr_trend_p < 0.05
        
        # UNSAT core redundancy analysis (mock implementation)
        # In a real system, this would analyze actual UNSAT cores
        unsat_redundancy_analysis = self._analyze_unsat_redundancy(episodes)
        
        return {
            "dcr_analysis": {
                "statistics": dcr_stats,
                "requirement_met": dcr_requirement_met,
                "threshold": self.dcr_threshold,
                "trend_analysis": {
                    "slope": dcr_trend_slope,
                    "r_squared": dcr_trend_r**2,
                    "p_value": dcr_trend_p,
                    "significant_trend": dcr_trend_significant,
                    "trend_direction": "increasing" if dcr_trend_slope > 0 else "decreasing"
                }
            },
            "unsat_core_analysis": unsat_redundancy_analysis,
            "overall_assessment": {
                "dcr_within_bounds": dcr_requirement_met,
                "unsat_cores_non_redundant": unsat_redundancy_analysis.get("non_redundant", True),
                "recommendation": (
                    "dcr_unsat_requirements_met" if dcr_requirement_met and unsat_redundancy_analysis.get("non_redundant", True)
                    else "dcr_unsat_requirements_not_met"
                )
            }
        }
    
    def _analyze_unsat_redundancy(self, episodes: List[EpisodeData]) -> Dict[str, Any]:
        """Analyze UNSAT core redundancy patterns (mock implementation)."""
        
        # In a real system, this would analyze actual UNSAT cores
        # For now, provide a mock analysis based on DCR patterns
        
        dcr_rates = [ep.dcr_rate for ep in episodes]
        dcr_variation = np.std(dcr_rates)
        
        # High DCR variation might indicate diverse UNSAT cores (non-redundant)
        estimated_non_redundant = dcr_variation > 0.01  # Mock threshold
        
        return {
            "analysis_type": "mock_implementation",
            "dcr_variation": dcr_variation,
            "estimated_non_redundant": estimated_non_redundant,
            "non_redundant": estimated_non_redundant,
            "note": "Real implementation would analyze actual UNSAT core structures"
        }


class PostHocAnalysisOrchestrator:
    """
    Orchestrates complete post-hoc AB/BA analysis pipeline.
    
    Coordinates all analysis components and generates comprehensive report.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Initialize analyzers
        self.mix_drift_detector = MixDriftDetector(
            significance_level=self.config.get('significance_level', 0.05)
        )
        self.cuped_analyzer = CUPEDAnalyzer(
            stationarity_threshold=self.config.get('stationarity_threshold', 0.05)
        )
        self.theta_analyzer = ThetaUpdateAnalyzer()
        self.kendall_analyzer = KendallTauAnalyzer(
            min_correlation=self.config.get('min_correlation', 0.6)
        )
        self.dcr_analyzer = DCRUnsatAnalyzer(
            dcr_threshold=self.config.get('dcr_threshold', 0.05)
        )
        
        logger.info("Post-hoc analysis orchestrator initialized")
    
    def run_complete_analysis(
        self,
        episodes: List[EpisodeData],
        theta_update_log: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Run complete post-hoc AB/BA analysis.
        
        Args:
            episodes: Episode data for analysis
            theta_update_log: Theta update log from scheduler
            
        Returns:
            Comprehensive analysis report
        """
        
        logger.info(f"Starting complete post-hoc analysis with {len(episodes)} episodes")
        
        analysis_start_time = time.time()
        
        # 1. Episode partitioning
        partitioner = EpisodePartitioner(episodes)
        partition_result = partitioner.partition_ab_ba()
        
        # 2. Mix drift detection
        mix_drift_result = self.mix_drift_detector.analyze_mix_drift(
            partition_result["partitions"]
        )
        
        # 3. CUPED stationarity analysis
        cuped_result = self.cuped_analyzer.analyze_cuped_stationarity(episodes)
        
        # 4. Theta update analysis
        theta_result = self.theta_analyzer.analyze_theta_updates(theta_update_log)
        
        # 5. Kendall tau correlation analysis
        kendall_result = self.kendall_analyzer.analyze_kendall_tau(episodes)
        
        # 6. DCR and UNSAT analysis
        dcr_result = self.dcr_analyzer.analyze_dcr_unsat(episodes)
        
        # Generate overall assessment
        overall_assessment = self._generate_overall_assessment(
            mix_drift_result, cuped_result, theta_result, kendall_result, dcr_result
        )
        
        analysis_duration = time.time() - analysis_start_time
        
        comprehensive_report = {
            "analysis_metadata": {
                "total_episodes": len(episodes),
                "analysis_duration_seconds": analysis_duration,
                "timestamp": time.time(),
                "config": self.config
            },
            "partitioning_result": partition_result,
            "mix_drift_analysis": mix_drift_result,
            "cuped_stationarity_analysis": cuped_result,
            "theta_update_analysis": theta_result,
            "kendall_tau_analysis": kendall_result,
            "dcr_unsat_analysis": dcr_result,
            "overall_assessment": overall_assessment
        }
        
        logger.info(
            f"Post-hoc analysis complete: overall_valid={overall_assessment['overall_valid']}, "
            f"duration={analysis_duration:.1f}s"
        )
        
        return comprehensive_report
    
    def _generate_overall_assessment(
        self,
        mix_drift_result: Dict[str, Any],
        cuped_result: Dict[str, Any],
        theta_result: Dict[str, Any],
        kendall_result: Dict[str, Any],
        dcr_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate overall assessment from all analysis components."""
        
        # Individual component assessments
        assessments = {
            "mix_drift_ok": not mix_drift_result.get("any_significant_drift", True),
            "cuped_stationary": cuped_result.get("is_stationary", False),
            "theta_updates_reasonable": theta_result.get("acceptance_rate", 0) > 0.1,  # At least 10% acceptance
            "kendall_tau_met": kendall_result["overall_assessment"]["fraction_families_meeting_threshold"] >= 0.8,
            "dcr_within_bounds": dcr_result["overall_assessment"]["dcr_within_bounds"]
        }
        
        # Overall validity
        overall_valid = all(assessments.values())
        
        # Generate recommendations
        recommendations = []
        
        if not assessments["mix_drift_ok"]:
            recommendations.append("Significant mix drift detected - investigate composition changes")
            
        if not assessments["cuped_stationary"]:
            recommendations.append("CUPED residuals non-stationary - systematic drift may be present")
            
        if not assessments["theta_updates_reasonable"]:
            recommendations.append("Very low theta update acceptance rate - review trust region sizing")
            
        if not assessments["kendall_tau_met"]:
            recommendations.append("Kendall τ(D,latency) below threshold - investigate latency-complexity relationship")
            
        if not assessments["dcr_within_bounds"]:
            recommendations.append("DCR above 5% threshold - investigate domain constraint rejections")
        
        if overall_valid:
            recommendations.append("All post-hoc analysis criteria met - proceed with confidence")
        
        return {
            "overall_valid": overall_valid,
            "component_assessments": assessments,
            "recommendations": recommendations,
            "summary": (
                "Post-hoc AB/BA analysis validates experimental results" if overall_valid
                else "Post-hoc AB/BA analysis reveals potential confounding factors"
            )
        }
    
    def export_analysis_report(
        self, 
        analysis_result: Dict[str, Any], 
        output_dir: str
    ) -> Dict[str, str]:
        """Export comprehensive analysis report."""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export main analysis report
        report_path = output_path / "post_hoc_ab_ba_analysis_report.json"
        with open(report_path, 'w') as f:
            json.dump(analysis_result, f, indent=2)
        
        # Export summary for quick review
        summary_path = output_path / "post_hoc_analysis_summary.json"
        summary = {
            "overall_valid": analysis_result["overall_assessment"]["overall_valid"],
            "component_assessments": analysis_result["overall_assessment"]["component_assessments"],
            "recommendations": analysis_result["overall_assessment"]["recommendations"],
            "analysis_metadata": analysis_result["analysis_metadata"]
        }
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return {
            "full_report": str(report_path),
            "summary": str(summary_path)
        }


# Example usage and testing functions
def create_mock_episodes(n_episodes: int = 1345) -> List[EpisodeData]:
    """Create mock episode data for testing."""
    
    episodes = []
    start_time = time.time() - (24 * 3600)  # 24 hours ago
    
    phi_types = ["simple", "medium", "complex"]
    psi_types = ["baseline", "variant"] 
    d_complexities = ["low", "medium", "high"]
    families = ["family_a", "family_b", "family_c", "family_d"]
    
    for i in range(n_episodes):
        # Introduce slight mix drift over time
        drift_factor = i / n_episodes * 0.1  # 10% drift over time
        
        episode = EpisodeData(
            episode_id=f"ep_{i:04d}",
            timestamp=start_time + (i * 64),  # ~1.3k episodes over 24h
            phi_type=np.random.choice(phi_types, p=[0.4-drift_factor/2, 0.3, 0.3+drift_factor/2]),
            psi_type=np.random.choice(psi_types, p=[0.6+drift_factor/3, 0.4-drift_factor/3]),
            d_complexity=np.random.choice(d_complexities, p=[0.3, 0.4, 0.3]),
            success_rate=np.random.beta(8, 2),  # Success rate around 0.8
            latency_p95_ms=np.random.lognormal(6.8, 0.3),  # ~900ms with variation
            lcb_value=0.061 + (i / n_episodes) * 0.018 + np.random.normal(0, 0.005),  # LCB improvement
            struggle_mass=np.random.exponential(0.1),
            dominance_violations=np.random.poisson(0.001),  # Very rare
            ece_score=np.random.beta(2, 8) * 0.1,  # ECE around 0.025
            dnmr_rate=np.random.beta(1.5, 50),  # Low DNMR rate
            dcr_rate=np.random.beta(2, 40),  # DCR around 0.04-0.05
            rih_rate=np.random.beta(3, 25),  # RIH around 0.1
            cuped_residual=np.random.normal(0, 0.02),  # Stationary residuals
            family=np.random.choice(families)
        )
        
        episodes.append(episode)
    
    return episodes


def create_mock_theta_log(n_updates: int = 20) -> List[Dict[str, Any]]:
    """Create mock theta update log."""
    
    theta_log = []
    current_time = time.time() - (24 * 3600)
    
    for i in range(n_updates):
        # Simulate occasional acceptance
        accepted = np.random.random() < 0.3  # 30% acceptance rate
        
        update = {
            "update_id": f"update_{i:03d}",
            "timestamp": current_time + (i * 3600),  # Updates every hour
            "accepted": accepted,
            "l2_norm_delta": np.random.exponential(0.01),
            "trust_region_radius": 0.015,
            "update_delta": {
                "learning_rate": np.random.normal(0, 0.003),
                "temperature": np.random.normal(0, 0.01),
                "exploration_coeff": np.random.normal(0, 0.005)
            }
        }
        
        theta_log.append(update)
    
    return theta_log


def demo_post_hoc_analysis():
    """Demo complete post-hoc analysis pipeline."""
    
    # Create mock data
    episodes = create_mock_episodes(1345)
    theta_log = create_mock_theta_log(20)
    
    # Create orchestrator
    orchestrator = PostHocAnalysisOrchestrator({
        "significance_level": 0.05,
        "stationarity_threshold": 0.05,
        "min_correlation": 0.6,
        "dcr_threshold": 0.05
    })
    
    # Run analysis
    analysis_result = orchestrator.run_complete_analysis(episodes, theta_log)
    
    # Print summary
    overall_assessment = analysis_result["overall_assessment"]
    print(f"Overall valid: {overall_assessment['overall_valid']}")
    print(f"Component assessments: {overall_assessment['component_assessments']}")
    print(f"Recommendations: {overall_assessment['recommendations']}")
    
    return analysis_result, orchestrator


if __name__ == "__main__":
    # Run demo
    result, orchestrator = demo_post_hoc_analysis()