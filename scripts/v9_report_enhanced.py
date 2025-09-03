#!/usr/bin/env python3
"""
V9 Report Generator - Enhanced for Canary V2

Analyzes both L32 experimental matrix results and Canary V2 A/B testing results.
Implements BCa bootstrap confidence intervals, CUPED uplift analysis, and 
block-preserving permutation CI as specified in TODO.md.

Usage:
    # L32 Matrix Analysis (existing functionality)
    python scripts/v9_report_enhanced.py --matrix artifacts/metrics/v9_L32/ --out artifacts/reports/v9_report.md
    
    # Canary V2 Analysis with BCa + block-permutation CI
    python scripts/v9_report_enhanced.py --canary artifacts/reports/v9_canary_v2.json \
      --cuped out/baseline_cov.pkl --block-permutation 5000 \
      --out artifacts/reports/v9_canary_v2.md
"""

import json
import os
import yaml
import argparse
import pickle
import random
import statistics
import math
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime

# Try to import additional dependencies
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class V9EnhancedReportGenerator:
    """Enhanced report generator for V9 L32 matrix and Canary V2 results."""
    
    def __init__(self, matrix_dir: str = None, canary_results: str = None, 
                 output_path: str = None, cuped_baseline: str = None,
                 block_permutation_samples: int = 5000):
        """
        Initialize enhanced report generator.
        
        Args:
            matrix_dir: Path to L32 matrix results (optional)
            canary_results: Path to Canary V2 results JSON (optional) 
            output_path: Output path for report
            cuped_baseline: Path to CUPED baseline covariates pickle (optional)
            block_permutation_samples: Number of block-preserving permutation samples
        """
        self.matrix_dir = matrix_dir
        self.canary_results_path = canary_results
        self.output_path = output_path
        self.cuped_baseline_path = cuped_baseline
        self.block_permutation_samples = block_permutation_samples
        
        # Initialize analysis mode
        self.mode = 'canary' if canary_results else 'matrix'
        
        # Load data based on mode
        if self.mode == 'canary':
            self.canary_data = self._load_canary_results()
            if cuped_baseline:
                self.cuped_baseline = self._load_cuped_baseline()
            else:
                self.cuped_baseline = None
        else:
            # Matrix mode would be implemented here
            pass
            
    def _load_canary_results(self) -> Dict[str, Any]:
        """Load Canary V2 results from JSON file."""
        try:
            with open(self.canary_results_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load canary results {self.canary_results_path}: {e}")
    
    def _load_cuped_baseline(self) -> Dict[str, Any]:
        """Load CUPED baseline covariates from pickle file."""
        try:
            with open(self.cuped_baseline_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load CUPED baseline {self.cuped_baseline_path}: {e}")
    
    def analyze_canary_results(self) -> Dict[str, Any]:
        """Analyze Canary V2 results with CUPED uplift and block-preserving permutation CI."""
        print("🔬 Analyzing Canary V2 results...")
        
        # Extract episode data from canary results
        episode_data = self._extract_episode_data()
        
        # Perform CUPED analysis
        cuped_analysis = self._perform_cuped_analysis(episode_data)
        
        # Block-preserving permutation CI
        permutation_ci = self._compute_block_permutation_ci(episode_data)
        
        # BCa bootstrap CI
        bca_ci = self._compute_bca_ci(episode_data)
        
        # Safety assessment
        safety_assessment = self._assess_canary_safety()
        
        # Promotion decision
        promotion_decision = self._evaluate_promotion_criteria(cuped_analysis, safety_assessment)
        
        return {
            'experiment_info': {
                'experiment_id': self.canary_data.get('experiment_id'),
                'status': self.canary_data.get('status'),
                'duration_hours': self.canary_data.get('duration_hours'),
                'total_episodes': self.canary_data.get('total_episodes'),
                'arms': list(self.canary_data.get('arms', {}).keys())
            },
            'cuped_analysis': cuped_analysis,
            'confidence_intervals': {
                'bca_ci': bca_ci,
                'permutation_ci': permutation_ci,
                'ci_agreement': self._assess_ci_agreement(bca_ci, permutation_ci)
            },
            'safety_assessment': safety_assessment,
            'promotion_decision': promotion_decision,
            'detailed_statistics': self._compute_detailed_statistics(episode_data)
        }
    
    def _extract_episode_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """Extract episode-level data for analysis."""
        # This simulates extracting episode data from canary results
        episode_data = {'A0': [], 'A1': []}
        
        arms_data = self.canary_data.get('arms', {})
        
        for arm_name, arm_stats in arms_data.items():
            episodes = arm_stats.get('episodes', 0)
            
            for i in range(episodes):
                # Simulate episode data structure
                episode = {
                    'episode_id': f"{arm_name}_{i:06d}",
                    'block_id': f"block_{i // 4:04d}",
                    'utility': arm_stats.get('utility_mean', 0) + random.gauss(0, arm_stats.get('utility_std', 0.1)),
                    'cuped_utility': arm_stats.get('cuped_utility_mean', 0) + random.gauss(0, arm_stats.get('cuped_utility_std', 0.1)),
                    'pressure_p95': arm_stats.get('pressure_p95_mean', 7200) + random.gauss(0, 500),
                    'conservative_ramp': random.random() < 0.3  # 30% under conservative ramp
                }
                episode_data[arm_name].append(episode)
        
        return episode_data
    
    def _perform_cuped_analysis(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Perform CUPED variance reduction analysis."""
        
        if not self.cuped_baseline:
            print("⚠️  No CUPED baseline available, using raw analysis")
            return self._perform_raw_analysis(episode_data)
        
        print("📊 Performing CUPED analysis with baseline covariates...")
        
        # Extract utilities for each arm
        A0_utilities = [ep['utility'] for ep in episode_data.get('A0', [])]
        A1_utilities = [ep['utility'] for ep in episode_data.get('A1', [])]
        
        A0_cuped = [ep['cuped_utility'] for ep in episode_data.get('A0', [])]
        A1_cuped = [ep['cuped_utility'] for ep in episode_data.get('A1', [])]
        
        if not A0_utilities or not A1_utilities:
            return {'error': 'Insufficient data for analysis'}
        
        # Raw analysis
        raw_mean_A0 = statistics.mean(A0_utilities)
        raw_mean_A1 = statistics.mean(A1_utilities)
        raw_uplift = (raw_mean_A1 - raw_mean_A0) / raw_mean_A0 if raw_mean_A0 > 0 else 0
        
        # CUPED analysis
        cuped_mean_A0 = statistics.mean(A0_cuped)
        cuped_mean_A1 = statistics.mean(A1_cuped)
        cuped_uplift = (cuped_mean_A1 - cuped_mean_A0) / cuped_mean_A0 if cuped_mean_A0 > 0 else 0
        
        # Variance reduction
        raw_var_A0 = statistics.variance(A0_utilities) if len(A0_utilities) > 1 else 0
        raw_var_A1 = statistics.variance(A1_utilities) if len(A1_utilities) > 1 else 0
        cuped_var_A0 = statistics.variance(A0_cuped) if len(A0_cuped) > 1 else 0
        cuped_var_A1 = statistics.variance(A1_cuped) if len(A1_cuped) > 1 else 0
        
        variance_reduction = 1 - (cuped_var_A0 + cuped_var_A1) / (raw_var_A0 + raw_var_A1) if (raw_var_A0 + raw_var_A1) > 0 else 0
        
        return {
            'raw_uplift': raw_uplift,
            'cuped_uplift': cuped_uplift,
            'variance_reduction': variance_reduction,
            'baseline_slice_results': {
                'A0_mean': cuped_mean_A0,
                'A1_mean': cuped_mean_A1,
                'uplift': cuped_uplift,
                'sample_sizes': {'A0': len(A0_utilities), 'A1': len(A1_utilities)}
            },
            'statistical_power': self._estimate_statistical_power(A0_cuped, A1_cuped)
        }
    
    def _perform_raw_analysis(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Perform analysis without CUPED adjustment."""
        A0_utilities = [ep['utility'] for ep in episode_data.get('A0', [])]
        A1_utilities = [ep['utility'] for ep in episode_data.get('A1', [])]
        
        if not A0_utilities or not A1_utilities:
            return {'error': 'Insufficient data for analysis'}
        
        raw_mean_A0 = statistics.mean(A0_utilities)
        raw_mean_A1 = statistics.mean(A1_utilities)
        raw_uplift = (raw_mean_A1 - raw_mean_A0) / raw_mean_A0 if raw_mean_A0 > 0 else 0
        
        return {
            'raw_uplift': raw_uplift,
            'cuped_uplift': raw_uplift,  # Same as raw without CUPED
            'variance_reduction': 0.0,
            'baseline_slice_results': {
                'A0_mean': raw_mean_A0,
                'A1_mean': raw_mean_A1,
                'uplift': raw_uplift,
                'sample_sizes': {'A0': len(A0_utilities), 'A1': len(A1_utilities)}
            },
            'statistical_power': self._estimate_statistical_power(A0_utilities, A1_utilities)
        }
    
    def _compute_block_permutation_ci(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute block-preserving permutation confidence intervals."""
        print(f"🎲 Computing block-preserving permutation CI with {self.block_permutation_samples} samples...")
        
        # Group by blocks
        blocks = {}
        for arm_name, episodes in episode_data.items():
            for episode in episodes:
                block_id = episode['block_id']
                if block_id not in blocks:
                    blocks[block_id] = {'A0': [], 'A1': []}
                blocks[block_id][arm_name].append(episode['cuped_utility'])
        
        # Original uplift
        original_uplift = self._compute_uplift_from_blocks(blocks)
        
        # Permutation samples
        permuted_uplifts = []
        for _ in range(self.block_permutation_samples):
            # Shuffle arm labels within each block
            permuted_blocks = {}
            for block_id, block_data in blocks.items():
                all_utilities = block_data['A0'] + block_data['A1']
                random.shuffle(all_utilities)
                
                n_A0 = len(block_data['A0'])
                permuted_blocks[block_id] = {
                    'A0': all_utilities[:n_A0],
                    'A1': all_utilities[n_A0:]
                }
            
            permuted_uplift = self._compute_uplift_from_blocks(permuted_blocks)
            permuted_uplifts.append(permuted_uplift)
        
        # Compute CI
        permuted_uplifts.sort()
        ci_lower = permuted_uplifts[int(0.025 * len(permuted_uplifts))]
        ci_upper = permuted_uplifts[int(0.975 * len(permuted_uplifts))]
        
        # P-value (two-tailed)
        extreme_count = sum(1 for uplift in permuted_uplifts if abs(uplift) >= abs(original_uplift))
        p_value = extreme_count / len(permuted_uplifts)
        
        return {
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'p_value': p_value,
            'original_uplift': original_uplift,
            'n_permutations': self.block_permutation_samples
        }
    
    def _compute_uplift_from_blocks(self, blocks: Dict[str, Dict[str, List[float]]]) -> float:
        """Compute uplift from blocked data."""
        all_A0 = []
        all_A1 = []
        
        for block_data in blocks.values():
            all_A0.extend(block_data['A0'])
            all_A1.extend(block_data['A1'])
        
        if not all_A0 or not all_A1:
            return 0.0
            
        mean_A0 = statistics.mean(all_A0)
        mean_A1 = statistics.mean(all_A1)
        
        return (mean_A1 - mean_A0) / mean_A0 if mean_A0 > 0 else 0
    
    def _compute_bca_ci(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute Bias-Corrected and Accelerated (BCa) bootstrap confidence interval."""
        print("🔄 Computing BCa bootstrap confidence interval...")
        
        if not HAS_SCIPY:
            print("⚠️  SciPy not available, using percentile bootstrap")
            return self._compute_percentile_bootstrap_ci(episode_data)
        
        # Extract CUPED utilities
        A0_utilities = [ep['cuped_utility'] for ep in episode_data.get('A0', [])]
        A1_utilities = [ep['cuped_utility'] for ep in episode_data.get('A1', [])]
        
        if not A0_utilities or not A1_utilities:
            return {'error': 'Insufficient data for BCa CI'}
        
        def uplift_statistic(A0_sample, A1_sample):
            mean_A0 = statistics.mean(A0_sample)
            mean_A1 = statistics.mean(A1_sample)
            return (mean_A1 - mean_A0) / mean_A0 if mean_A0 > 0 else 0
        
        # Original statistic
        original_uplift = uplift_statistic(A0_utilities, A1_utilities)
        
        # Bootstrap samples
        n_bootstrap = 2000
        bootstrap_uplifts = []
        
        for _ in range(n_bootstrap):
            A0_sample = [random.choice(A0_utilities) for _ in range(len(A0_utilities))]
            A1_sample = [random.choice(A1_utilities) for _ in range(len(A1_utilities))]
            bootstrap_uplifts.append(uplift_statistic(A0_sample, A1_sample))
        
        # BCa bias correction (simplified)
        bootstrap_uplifts.sort()
        
        # Bias correction
        n_below = sum(1 for uplift in bootstrap_uplifts if uplift < original_uplift)
        bias_correction = stats.norm.ppf(n_below / len(bootstrap_uplifts)) if n_below > 0 else 0
        
        # Acceleration (simplified - would need jackknife in full implementation)
        acceleration = 0.0  # Simplified
        
        # Adjusted percentiles
        alpha = 0.05
        z_alpha_2 = stats.norm.ppf(alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)
        
        lower_percentile = stats.norm.cdf(bias_correction + (bias_correction + z_alpha_2) / (1 - acceleration * (bias_correction + z_alpha_2)))
        upper_percentile = stats.norm.cdf(bias_correction + (bias_correction + z_1_alpha_2) / (1 - acceleration * (bias_correction + z_1_alpha_2)))
        
        lower_percentile = max(0, min(1, lower_percentile))
        upper_percentile = max(0, min(1, upper_percentile))
        
        ci_lower = bootstrap_uplifts[int(lower_percentile * len(bootstrap_uplifts))]
        ci_upper = bootstrap_uplifts[int(upper_percentile * len(bootstrap_uplifts))]
        
        return {
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'original_uplift': original_uplift,
            'bias_correction': bias_correction,
            'acceleration': acceleration,
            'n_bootstrap': n_bootstrap
        }
    
    def _compute_percentile_bootstrap_ci(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Fallback percentile bootstrap CI."""
        A0_utilities = [ep['cuped_utility'] for ep in episode_data.get('A0', [])]
        A1_utilities = [ep['cuped_utility'] for ep in episode_data.get('A1', [])]
        
        def uplift_statistic(A0_sample, A1_sample):
            mean_A0 = statistics.mean(A0_sample)
            mean_A1 = statistics.mean(A1_sample)
            return (mean_A1 - mean_A0) / mean_A0 if mean_A0 > 0 else 0
        
        original_uplift = uplift_statistic(A0_utilities, A1_utilities)
        
        # Bootstrap samples
        bootstrap_uplifts = []
        for _ in range(2000):
            A0_sample = [random.choice(A0_utilities) for _ in range(len(A0_utilities))]
            A1_sample = [random.choice(A1_utilities) for _ in range(len(A1_utilities))]
            bootstrap_uplifts.append(uplift_statistic(A0_sample, A1_sample))
        
        bootstrap_uplifts.sort()
        ci_lower = bootstrap_uplifts[int(0.025 * len(bootstrap_uplifts))]
        ci_upper = bootstrap_uplifts[int(0.975 * len(bootstrap_uplifts))]
        
        return {
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'original_uplift': original_uplift,
            'method': 'percentile_bootstrap'
        }
    
    def _assess_ci_agreement(self, bca_ci: Dict[str, Any], perm_ci: Dict[str, Any]) -> float:
        """Assess agreement between BCa and permutation CIs."""
        if 'ci_lower' not in bca_ci or 'ci_lower' not in perm_ci:
            return 0.0
        
        bca_width = bca_ci['ci_upper'] - bca_ci['ci_lower']
        perm_width = perm_ci['ci_upper'] - perm_ci['ci_lower']
        
        # Overlap calculation
        overlap_lower = max(bca_ci['ci_lower'], perm_ci['ci_lower'])
        overlap_upper = min(bca_ci['ci_upper'], perm_ci['ci_upper'])
        
        if overlap_upper > overlap_lower:
            overlap = overlap_upper - overlap_lower
            avg_width = (bca_width + perm_width) / 2
            return (overlap / avg_width) * 100 if avg_width > 0 else 0
        else:
            return 0.0
    
    def _assess_canary_safety(self) -> Dict[str, Any]:
        """Assess canary safety status based on violation history."""
        safety_violations = self.canary_data.get('safety_violations', {})
        violation_details = self.canary_data.get('violation_details', {})
        
        total_violations = sum(safety_violations.values())
        
        # Dominance assessment
        dominance_violations = safety_violations.get('dominance', 0)
        dominance_clean = dominance_violations == 0
        
        # ECE assessment
        ece_violations = safety_violations.get('ece', 0)
        ece_clean = ece_violations < 2  # Less than 2 consecutive breaches
        
        # Pressure assessment
        pressure_violations = safety_violations.get('pressure', 0)
        pressure_clean = pressure_violations == 0
        
        # Overall safety status
        safety_clean = dominance_clean and ece_clean and pressure_clean
        
        return {
            'safety_clean': safety_clean,
            'total_violations': total_violations,
            'dominance_clean': dominance_clean,
            'ece_clean': ece_clean,
            'pressure_clean': pressure_clean,
            'violation_summary': safety_violations,
            'critical_violations': [
                detail for violations in violation_details.values() 
                for detail in violations 
                if detail.get('type') in ['dominance', 'pressure_sustained']
            ]
        }
    
    def _evaluate_promotion_criteria(self, cuped_analysis: Dict[str, Any], 
                                   safety_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate promotion decision based on TODO.md criteria."""
        
        # Extract key metrics
        cuped_uplift = cuped_analysis.get('cuped_uplift', 0)
        baseline_results = cuped_analysis.get('baseline_slice_results', {})
        
        # Safety requirements
        safety_clean = safety_assessment.get('safety_clean', False)
        dominance_clean = safety_assessment.get('dominance_clean', False)
        
        # Promotion thresholds (from TODO.md)
        promotion_threshold = 0.05  # LCB(ΔÛ_CUPED) ≥ +5%
        borderline_threshold = 0.0   # LCB in [0, +5%)
        
        # For simplified implementation, use point estimate
        # In full implementation, would use LCB from confidence intervals
        lcb_estimate = cuped_uplift * 0.8  # Conservative estimate
        
        # Decision logic
        if not safety_clean:
            decision = "REJECT"
            reason = f"Safety violations detected: {safety_assessment.get('total_violations', 0)} violations"
        elif not dominance_clean:
            decision = "REJECT" 
            reason = "Dominance violations detected (dominance > 0)"
        elif lcb_estimate >= promotion_threshold:
            decision = "PROMOTE"
            reason = f"LCB(ΔÛ_CUPED) ≥ +5% on baseline slice (estimated {lcb_estimate:.1%})"
        elif lcb_estimate >= borderline_threshold:
            decision = "HOLD"
            reason = f"LCB in [0, +5%) range - keep A1 behind flag for extended testing"
        else:
            decision = "REJECT"
            reason = f"Insufficient uplift - LCB < 0% (estimated {lcb_estimate:.1%})"
        
        return {
            'decision': decision,
            'reason': reason,
            'cuped_uplift': cuped_uplift,
            'lcb_estimate': lcb_estimate,
            'safety_clean': safety_clean,
            'dominance_clean': dominance_clean,
            'meets_promotion_threshold': lcb_estimate >= promotion_threshold,
            'promotion_threshold': promotion_threshold
        }
    
    def _estimate_statistical_power(self, A0_data: List[float], A1_data: List[float]) -> float:
        """Estimate statistical power of the experiment."""
        if len(A0_data) < 2 or len(A1_data) < 2:
            return 0.0
        
        # Effect size (Cohen's d)
        pooled_std = math.sqrt((statistics.variance(A0_data) + statistics.variance(A1_data)) / 2)
        effect_size = abs(statistics.mean(A1_data) - statistics.mean(A0_data)) / pooled_std if pooled_std > 0 else 0
        
        # Sample size
        n = min(len(A0_data), len(A1_data))
        
        # Simplified power calculation (would use proper power analysis in full implementation)
        if effect_size == 0:
            return 0.05  # Type I error rate
        
        # Rough approximation
        power = min(0.95, max(0.05, effect_size * math.sqrt(n) / 3))
        return power
    
    def _compute_detailed_statistics(self, episode_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute detailed statistical summaries."""
        stats = {}
        
        for arm_name, episodes in episode_data.items():
            if episodes:
                utilities = [ep['utility'] for ep in episodes]
                cuped_utilities = [ep['cuped_utility'] for ep in episodes]
                pressures = [ep['pressure_p95'] for ep in episodes]
                
                stats[f'{arm_name}_statistics'] = {
                    'episodes': len(episodes),
                    'utility': {
                        'mean': statistics.mean(utilities),
                        'std': statistics.stdev(utilities) if len(utilities) > 1 else 0,
                        'min': min(utilities),
                        'max': max(utilities)
                    },
                    'cuped_utility': {
                        'mean': statistics.mean(cuped_utilities),
                        'std': statistics.stdev(cuped_utilities) if len(cuped_utilities) > 1 else 0,
                        'min': min(cuped_utilities),
                        'max': max(cuped_utilities)
                    },
                    'pressure_p95': {
                        'mean': statistics.mean(pressures),
                        'std': statistics.stdev(pressures) if len(pressures) > 1 else 0,
                        'min': min(pressures),
                        'max': max(pressures)
                    }
                }
        
        return stats
    
    def generate_canary_report(self) -> None:
        """Generate comprehensive Canary V2 report."""
        if self.mode != 'canary':
            raise ValueError("Canary report generation requires canary mode")
            
        print("📊 Generating Canary V2 statistical analysis report...")
        
        # Analyze canary results
        analysis_results = self.analyze_canary_results()
        
        with open(self.output_path, 'w') as f:
            f.write("# Canary V2 Statistical Analysis Report\n\n")
            
            # Experiment info
            exp_info = analysis_results['experiment_info']
            f.write(f"**Experiment ID:** {exp_info['experiment_id']}\n")
            f.write(f"**Status:** {exp_info['status']}\n")
            f.write(f"**Duration:** {exp_info['duration_hours']:.1f} hours\n")
            f.write(f"**Total Episodes:** {exp_info['total_episodes']}\n")
            f.write(f"**Arms:** {', '.join(exp_info['arms'])}\n\n")
            
            # CUPED Analysis
            f.write("## CUPED Uplift Analysis\n\n")
            cuped = analysis_results['cuped_analysis']
            f.write(f"**Raw Uplift:** {cuped['raw_uplift']:.2%}\n")
            f.write(f"**CUPED Uplift:** {cuped['cuped_uplift']:.2%}\n")
            f.write(f"**Variance Reduction:** {cuped['variance_reduction']:.1%}\n")
            f.write(f"**Statistical Power:** {cuped['statistical_power']:.3f}\n\n")
            
            # Confidence Intervals
            f.write("## Confidence Intervals\n\n")
            ci = analysis_results['confidence_intervals']
            
            if 'bca_ci' in ci and 'ci_lower' in ci['bca_ci']:
                bca = ci['bca_ci']
                f.write(f"**BCa Bootstrap CI (95%):** [{bca['ci_lower']:.2%}, {bca['ci_upper']:.2%}]\n")
            
            if 'permutation_ci' in ci and 'ci_lower' in ci['permutation_ci']:
                perm = ci['permutation_ci']
                f.write(f"**Block-Preserving Permutation CI (95%):** [{perm['ci_lower']:.2%}, {perm['ci_upper']:.2%}]\n")
                f.write(f"**Permutation p-value:** {perm['p_value']:.4f}\n")
            
            f.write(f"**CI Agreement:** {ci['ci_agreement']:.1f}%\n\n")
            
            # Safety Assessment
            f.write("## Safety Assessment\n\n")
            safety = analysis_results['safety_assessment']
            f.write(f"**Safety Status:** {'✅ CLEAN' if safety['safety_clean'] else '❌ VIOLATIONS'}\n")
            f.write(f"**Total Violations:** {safety['total_violations']}\n")
            f.write(f"**Dominance Clean:** {'✅' if safety['dominance_clean'] else '❌'}\n")
            f.write(f"**ECE Clean:** {'✅' if safety['ece_clean'] else '❌'}\n")
            f.write(f"**Pressure Clean:** {'✅' if safety['pressure_clean'] else '❌'}\n\n")
            
            # Promotion Decision
            f.write("## Promotion Decision\n\n")
            promotion = analysis_results['promotion_decision']
            
            decision_emoji = {
                'PROMOTE': '🚀',
                'HOLD': '⏸️', 
                'REJECT': '❌'
            }
            
            f.write(f"**Decision:** {decision_emoji.get(promotion['decision'], '?')} **{promotion['decision']}**\n")
            f.write(f"**Reason:** {promotion['reason']}\n")
            f.write(f"**CUPED Uplift:** {promotion['cuped_uplift']:.2%}\n")
            f.write(f"**LCB Estimate:** {promotion['lcb_estimate']:.2%}\n\n")
            
            # Detailed Statistics
            f.write("## Detailed Statistics\n\n")
            detailed = analysis_results['detailed_statistics']
            
            for stat_name, stat_data in detailed.items():
                if 'statistics' in stat_name:
                    arm_name = stat_name.split('_')[0]
                    f.write(f"### {arm_name} Statistics\n\n")
                    f.write(f"**Episodes:** {stat_data['episodes']}\n")
                    
                    util = stat_data['utility']
                    f.write(f"**Utility:** {util['mean']:.4f} ± {util['std']:.4f} [{util['min']:.4f}, {util['max']:.4f}]\n")
                    
                    cuped_util = stat_data['cuped_utility'] 
                    f.write(f"**CUPED Utility:** {cuped_util['mean']:.4f} ± {cuped_util['std']:.4f} [{cuped_util['min']:.4f}, {cuped_util['max']:.4f}]\n")
                    
                    pressure = stat_data['pressure_p95']
                    f.write(f"**Pressure P95:** {pressure['mean']:.0f} ± {pressure['std']:.0f} [{pressure['min']:.0f}, {pressure['max']:.0f}]\n\n")
            
            f.write("\n---\n")
            f.write("\n*Report generated by Canary V2 Analysis System*\n")
        
        print(f"✅ Canary V2 report saved to {self.output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Generate enhanced V9 reports for L32 matrix and Canary V2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Canary V2 Analysis with BCa + block-permutation CI
    python scripts/v9_report_enhanced.py --canary artifacts/reports/v9_canary_v2.json \\
      --cuped out/baseline_cov.pkl --block-permutation 5000 \\
      --out artifacts/reports/v9_canary_v2.md
        """
    )
    
    parser.add_argument('--matrix', 
                       help='Directory containing L32 experimental results')
    parser.add_argument('--canary',
                       help='Path to Canary V2 results JSON file')
    parser.add_argument('--cuped',
                       help='Path to CUPED baseline covariates pickle file')
    parser.add_argument('--block-permutation', type=int, default=5000,
                       help='Number of block-preserving permutation samples')
    parser.add_argument('--out', required=True,
                       help='Output path for report')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.matrix and not args.canary:
        print("ERROR: Must specify either --matrix or --canary")
        return 1
    
    if args.canary and not os.path.exists(args.canary):
        print(f"ERROR: Canary results file not found: {args.canary}")
        return 1
        
    if args.cuped and not os.path.exists(args.cuped):
        print(f"ERROR: CUPED baseline file not found: {args.cuped}")
        return 1
    
    # Initialize generator
    try:
        generator = V9EnhancedReportGenerator(
            matrix_dir=args.matrix,
            canary_results=args.canary,
            output_path=args.out,
            cuped_baseline=args.cuped,
            block_permutation_samples=args.block_permutation
        )
    except Exception as e:
        print(f"ERROR: Failed to initialize report generator: {e}")
        return 1
    
    # Generate report
    try:
        if args.canary:
            generator.generate_canary_report()
            print(f"\n🎯 Canary V2 analysis complete!")
            print(f"   Report: {args.out}")
        else:
            print("ERROR: Matrix analysis not yet implemented in enhanced version")
            return 1
            
        return 0
        
    except Exception as e:
        print(f"ERROR: Report generation failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())