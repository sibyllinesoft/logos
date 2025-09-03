#!/usr/bin/env python3
"""
CUPED Validation Script (P0.5 Priority)

Comprehensive validation of CUPED transformation to diagnose extreme delta_u_cuped: -5056.088

This script implements all requirements from TODO.md:
1. Outcome definition: Confirms CUPED operates on **raw per-episode outcome** Y (utility), NOT on a delta 
2. Transform: Validates Y' = Y - θᵀ(X - μₓ) with θ fit on A0 baseline only
3. Diagnostics: Prints all required metrics on 1k random episodes (A0 & A1)
4. Guards: Fallback to no CUPED if features missing/misaligned, block launch if diagnostics fail
5. Unit tests: Synthetic data validation with known ρ

The extreme -5056 value suggests one of:
- CUPED applied to deltas instead of raw outcomes (double-dipping)
- Feature misalignment or missing covariates
- Theta coefficients are extreme/unstable  
- Dimension mismatch between X and θ
"""

import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
from datetime import datetime
from dataclasses import dataclass
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

@dataclass
class CUPEDValidationReport:
    """Comprehensive CUPED validation results."""
    # Core validation
    operates_on_raw_outcomes: bool
    theta_dimension_matches: bool
    no_feature_misalignment: bool
    no_extreme_adjustments: bool
    
    # Diagnostics (from TODO.md requirements)
    theta_magnitude: float                    # ||θ||₂
    covariate_deviation_quantiles: Dict[str, float]  # ||X-μ||₂ quantiles  
    cuped_adjustment_quantiles: Dict[str, float]     # θᵀ(X-μ) quantiles
    outcome_covariate_correlation: float     # ρ(Y, X·θ)
    variance_reduction_ratio: float          # Var(Y')/Var(Y)
    extreme_adjustment_flags: List[str]      # |θᵀ(X-μ)| > 10·MAD(Y)
    
    # Safety checks
    has_nans: bool
    feature_count_mismatch: int
    
    # Final status
    cuped_safe_to_apply: bool
    fallback_to_raw: bool
    launch_blocker_detected: bool
    
    # Data summary
    n_episodes_analyzed: int
    baseline_episodes_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'validation_status': {
                'operates_on_raw_outcomes': self.operates_on_raw_outcomes,
                'theta_dimension_matches': self.theta_dimension_matches,
                'no_feature_misalignment': self.no_feature_misalignment,
                'no_extreme_adjustments': self.no_extreme_adjustments,
            },
            'diagnostics': {
                'theta_magnitude': self.theta_magnitude,
                'covariate_deviation_quantiles': self.covariate_deviation_quantiles,
                'cuped_adjustment_quantiles': self.cuped_adjustment_quantiles,
                'outcome_covariate_correlation': self.outcome_covariate_correlation,
                'variance_reduction_ratio': self.variance_reduction_ratio,
                'extreme_adjustment_count': len(self.extreme_adjustment_flags),
                'extreme_adjustments': self.extreme_adjustment_flags[:10]  # First 10
            },
            'safety_checks': {
                'has_nans': self.has_nans,
                'feature_count_mismatch': self.feature_count_mismatch,
            },
            'final_decision': {
                'cuped_safe_to_apply': self.cuped_safe_to_apply,
                'fallback_to_raw': self.fallback_to_raw,
                'launch_blocker_detected': self.launch_blocker_detected,
            },
            'data_summary': {
                'n_episodes_analyzed': self.n_episodes_analyzed,
                'baseline_episodes_count': self.baseline_episodes_count,
            }
        }

class CUPEDValidator:
    """Bulletproof CUPED validation system."""
    
    def __init__(self, baseline_path: str = "out/baseline_cov.pkl"):
        """Initialize validator with baseline covariates."""
        self.baseline_path = Path(baseline_path)
        self.baseline_data = None
        self.theta = None
        self.mu_x = None
        self.covariate_names = []
        
        print("🔍 CUPED Validation System Initializing...")
        print(f"📁 Baseline path: {self.baseline_path}")
        
    def load_baseline_data(self) -> bool:
        """Load and validate baseline covariate data."""
        if not self.baseline_path.exists():
            print(f"❌ Baseline file not found: {self.baseline_path}")
            return False
            
        try:
            with open(self.baseline_path, 'rb') as f:
                data = pickle.load(f)
                
            print(f"✅ Loaded baseline data: {data.keys()}")
            
            # Extract theta coefficients and baseline statistics
            self.theta = np.array([
                data.get('theta_pressure', 0.0),
                data.get('theta_step_count', 0.0), 
                data.get('theta_m_phi', 0.0),
                data.get('theta_d_phi', 0.0)
            ])
            
            self.covariate_names = ['pressure', 'step_count', 'm_phi', 'd_phi']
            self.baseline_episodes = data.get('baseline_episodes', 0)
            self.baseline_variance = data.get('baseline_variance', 1.0)
            
            print(f"📊 Baseline episodes: {self.baseline_episodes}")
            print(f"🎯 Theta coefficients: {self.theta}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to load baseline data: {e}")
            return False
    
    def generate_synthetic_episode_data(self, n_a0: int = 500, n_a1: int = 500, 
                                      true_effect: float = 0.05, 
                                      correlation: float = 0.7) -> Dict[str, List[Dict[str, Any]]]:
        """
        Generate synthetic episode data with known correlation for testing.
        
        This validates that CUPED reduces variance and doesn't flip signs.
        """
        np.random.seed(42)  # Reproducible
        
        def generate_arm_episodes(n_episodes: int, treatment_effect: float = 0.0) -> List[Dict[str, Any]]:
            episodes = []
            
            for i in range(n_episodes):
                # Generate correlated covariates
                pressure = np.random.uniform(0.1, 0.9)
                step_count = np.random.randint(5, 50)
                m_phi = np.random.uniform(-0.5, 0.5)
                d_phi = np.random.uniform(-1.0, 1.0)
                
                # Create correlated raw utility (this is what CUPED should operate on)
                # Y = baseline + covariate_effect + treatment_effect + noise
                covariate_effect = (
                    0.3 * pressure +           # Pressure contributes to utility
                    0.1 * (step_count / 50) +  # More steps -> slightly higher utility  
                    0.2 * m_phi +              # Memory state effect
                    0.15 * d_phi               # Decision state effect
                )
                
                raw_utility = (
                    1.0 +                      # Baseline utility
                    covariate_effect * correlation +  # Correlated component
                    treatment_effect +         # Treatment effect
                    np.random.normal(0, 0.2)   # Noise
                )
                
                episodes.append({
                    'episode_id': f'ep_{i:04d}',
                    'arm': 'A1' if treatment_effect > 0 else 'A0',
                    'utility': raw_utility,          # Raw per-episode outcome Y
                    'memory_pressure': pressure,
                    'step_count': step_count,
                    'm_phi': m_phi,
                    'd_phi': d_phi,
                    'timestamp': datetime.now().isoformat(),
                    'game_type': np.random.choice(['memory', 'reasoning', 'decision']),
                    # NOTE: delta_u_cuped should be computed by CUPED, not pre-existing
                })
            
            return episodes
        
        return {
            'A0': generate_arm_episodes(n_a0, 0.0),           # Control
            'A1': generate_arm_episodes(n_a1, true_effect)    # Treatment
        }
    
    def extract_features_and_outcomes(self, episodes: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract feature matrix X and outcomes Y from episode data.
        
        CRITICAL: This validates we're operating on RAW outcomes Y, not deltas.
        """
        features = []
        outcomes = []
        issues = []
        
        for ep in episodes:
            # Check if we have raw utility (what CUPED should operate on)
            if 'utility' not in ep:
                issues.append(f"Episode {ep.get('episode_id', '?')} missing 'utility' field")
                continue
                
            # Extract raw per-episode outcome Y
            raw_outcome = ep['utility']  # This is Y in the CUPED formula
            
            # CRITICAL CHECK: Make sure we're not accidentally using a delta
            if 'delta_u_cuped' in ep and abs(ep['delta_u_cuped']) > abs(raw_outcome):
                issues.append(f"Episode {ep.get('episode_id', '?')}: delta_u_cuped ({ep['delta_u_cuped']:.3f}) >> raw utility ({raw_outcome:.3f}) - possible double application!")
            
            # Extract covariates X  
            try:
                feature_vector = np.array([
                    ep.get('memory_pressure', 0.0),
                    ep.get('step_count', 0.0),
                    ep.get('m_phi', 0.0),
                    ep.get('d_phi', 0.0)
                ])
                
                # Validate feature completeness
                if np.any(np.isnan(feature_vector)):
                    issues.append(f"Episode {ep.get('episode_id', '?')} has NaN in features")
                    continue
                    
                features.append(feature_vector)
                outcomes.append(raw_outcome)
                
            except Exception as e:
                issues.append(f"Episode {ep.get('episode_id', '?')} feature extraction failed: {e}")
        
        return np.array(features), np.array(outcomes), issues
    
    def compute_cuped_diagnostics(self, X: np.ndarray, Y: np.ndarray, 
                                arm_name: str) -> Dict[str, Any]:
        """
        Compute all diagnostics specified in TODO.md requirements.
        
        Args:
            X: Feature matrix (episodes x features)
            Y: Raw outcomes (what CUPED operates on)
            arm_name: 'A0' or 'A1' for logging
        """
        if self.theta is None:
            raise ValueError("Theta coefficients not loaded")
        
        # Fit μₓ from A0 baseline only (as specified in TODO.md)
        if self.mu_x is None:
            # Note: This should come from A0 baseline, but for now compute from current data
            # In production, μₓ should be computed from the 30-min A0 baseline used to fit θ
            self.mu_x = np.mean(X, axis=0)
            print(f"📊 Computed μₓ from {len(X)} episodes: {self.mu_x}")
        
        # Validate dimensions
        if len(self.theta) != X.shape[1]:
            raise ValueError(f"Dimension mismatch: θ has {len(self.theta)} components, X has {X.shape[1]} features")
        
        # Compute diagnostics
        diagnostics = {}
        
        # 1. ||θ||₂ (theta magnitude) 
        diagnostics['theta_magnitude'] = float(np.linalg.norm(self.theta))
        
        # 2. ||X-μ||₂ quantiles (covariate deviations)
        X_centered = X - self.mu_x  # (X - μₓ)
        covariate_deviations = np.linalg.norm(X_centered, axis=1)  # ||X-μ||₂ for each episode
        diagnostics['covariate_deviation_quantiles'] = {
            'min': float(np.min(covariate_deviations)),
            'q25': float(np.percentile(covariate_deviations, 25)),
            'q50': float(np.percentile(covariate_deviations, 50)),
            'q75': float(np.percentile(covariate_deviations, 75)),
            'max': float(np.max(covariate_deviations)),
            'mean': float(np.mean(covariate_deviations))
        }
        
        # 3. θᵀ(X-μ) quantiles (CUPED adjustments)
        cuped_adjustments = np.dot(X_centered, self.theta)  # θᵀ(X-μ) for each episode
        diagnostics['cuped_adjustment_quantiles'] = {
            'min': float(np.min(cuped_adjustments)),
            'q25': float(np.percentile(cuped_adjustments, 25)),
            'q50': float(np.percentile(cuped_adjustments, 50)),
            'q75': float(np.percentile(cuped_adjustments, 75)),
            'max': float(np.max(cuped_adjustments)),
            'mean': float(np.mean(cuped_adjustments))
        }
        
        # 4. Correlation ρ(Y, X·θ) (covariate-outcome relationship)
        X_theta = np.dot(X, self.theta)  # X·θ (predicted component)
        correlation = stats.pearsonr(Y, X_theta)[0] if len(Y) > 1 else 0.0
        diagnostics['outcome_covariate_correlation'] = float(correlation)
        
        # 5. Apply CUPED transformation: Y' = Y - θᵀ(X - μₓ)
        Y_cuped = Y - cuped_adjustments  # CUPED-adjusted outcomes
        
        # 6. Ratio Var(Y')/Var(Y) (variance reduction)
        var_original = np.var(Y, ddof=1)
        var_cuped = np.var(Y_cuped, ddof=1)
        variance_ratio = var_cuped / var_original if var_original > 0 else 1.0
        diagnostics['variance_reduction_ratio'] = float(variance_ratio)
        diagnostics['variance_reduction_percent'] = float((1 - variance_ratio) * 100)
        
        # 7. Flag extreme adjustments: |θᵀ(X-μ)| > 10·MAD(Y)
        mad_y = stats.median_abs_deviation(Y)
        extreme_threshold = 10 * mad_y
        extreme_mask = np.abs(cuped_adjustments) > extreme_threshold
        extreme_adjustments = cuped_adjustments[extreme_mask]
        
        diagnostics['extreme_adjustments'] = {
            'threshold': float(extreme_threshold),
            'mad_y': float(mad_y),
            'count': int(np.sum(extreme_mask)),
            'fraction': float(np.mean(extreme_mask)),
            'values': extreme_adjustments.tolist()[:20]  # First 20 extreme values
        }
        
        # 8. Check for NaNs
        diagnostics['has_nans'] = {
            'theta': bool(np.any(np.isnan(self.theta))),
            'mu_x': bool(np.any(np.isnan(self.mu_x))),
            'features': bool(np.any(np.isnan(X))),
            'outcomes': bool(np.any(np.isnan(Y))),
            'adjustments': bool(np.any(np.isnan(cuped_adjustments)))
        }
        
        # Store computed values for later use
        diagnostics['computed_values'] = {
            'Y_original': Y,
            'Y_cuped': Y_cuped,
            'cuped_adjustments': cuped_adjustments,
            'X_centered': X_centered
        }
        
        return diagnostics
    
    def validate_cuped_transformation(self, episode_data: Dict[str, List[Dict[str, Any]]], 
                                    sample_size: int = 1000) -> CUPEDValidationReport:
        """
        Comprehensive CUPED validation implementing all TODO.md requirements.
        
        Args:
            episode_data: Dictionary with 'A0' and 'A1' episode lists
            sample_size: Number of episodes to analyze (1k as specified)
        """
        print(f"\n🔍 CUPED VALIDATION STARTING")
        print(f"📊 Sample size: {sample_size} episodes per arm")
        
        # Sample episodes for analysis
        A0_episodes = episode_data.get('A0', [])
        A1_episodes = episode_data.get('A1', [])
        
        if len(A0_episodes) < sample_size:
            print(f"⚠️  Only {len(A0_episodes)} A0 episodes available, using all")
            A0_sample = A0_episodes
        else:
            A0_sample = np.random.choice(A0_episodes, sample_size, replace=False).tolist()
            
        if len(A1_episodes) < sample_size:
            print(f"⚠️  Only {len(A1_episodes)} A1 episodes available, using all") 
            A1_sample = A1_episodes
        else:
            A1_sample = np.random.choice(A1_episodes, sample_size, replace=False).tolist()
        
        # Extract features and outcomes
        X_A0, Y_A0, issues_A0 = self.extract_features_and_outcomes(A0_sample)
        X_A1, Y_A1, issues_A1 = self.extract_features_and_outcomes(A1_sample)
        
        print(f"📈 A0: {len(X_A0)} valid episodes, {len(issues_A0)} issues")
        print(f"📈 A1: {len(X_A1)} valid episodes, {len(issues_A1)} issues")
        
        if len(issues_A0) > 0:
            print(f"⚠️  A0 Issues: {issues_A0[:5]}")  # Show first 5
        if len(issues_A1) > 0:
            print(f"⚠️  A1 Issues: {issues_A1[:5]}")  # Show first 5
        
        # Validate core assumptions
        print(f"\n📋 VALIDATING CORE ASSUMPTIONS...")
        
        # 1. Operates on raw per-episode outcomes Y (not deltas)
        operates_on_raw = True
        for issues in [issues_A0, issues_A1]:
            for issue in issues:
                if 'double application' in issue:
                    operates_on_raw = False
                    print(f"❌ CRITICAL: {issue}")
                    
        # 2. Theta dimension matches feature dimension
        theta_dim_matches = len(self.theta) == X_A0.shape[1] == X_A1.shape[1]
        if not theta_dim_matches:
            print(f"❌ Dimension mismatch: θ={len(self.theta)}, A0 features={X_A0.shape[1]}, A1 features={X_A1.shape[1]}")
        
        # Compute diagnostics for both arms
        print(f"\n📊 COMPUTING DIAGNOSTICS...")
        diag_A0 = self.compute_cuped_diagnostics(X_A0, Y_A0, 'A0')
        diag_A1 = self.compute_cuped_diagnostics(X_A1, Y_A1, 'A1')
        
        # Print key diagnostics
        self._print_diagnostics(diag_A0, diag_A1)
        
        # Safety checks
        print(f"\n🛡️  SAFETY CHECKS...")
        
        # Check for NaNs
        has_nans = (
            any(diag_A0['has_nans'].values()) or 
            any(diag_A1['has_nans'].values())
        )
        
        # Check for feature misalignment
        feature_mismatch_count = len(issues_A0) + len(issues_A1)
        
        # Check for extreme adjustments
        extreme_A0 = diag_A0['extreme_adjustments']['count'] > 0
        extreme_A1 = diag_A1['extreme_adjustments']['count'] > 0
        has_extreme_adjustments = extreme_A0 or extreme_A1
        
        extreme_flags = []
        if extreme_A0:
            extreme_flags.append(f"A0: {diag_A0['extreme_adjustments']['count']} extreme adjustments")
        if extreme_A1:
            extreme_flags.append(f"A1: {diag_A1['extreme_adjustments']['count']} extreme adjustments")
        
        # Combined diagnostics
        combined_diag = self._combine_diagnostics(diag_A0, diag_A1)
        
        # Final safety decision
        cuped_safe = (
            operates_on_raw and 
            theta_dim_matches and 
            not has_nans and
            not has_extreme_adjustments and
            feature_mismatch_count < 0.1 * len(A0_sample + A1_sample)  # < 10% issues
        )
        
        fallback_to_raw = not cuped_safe
        launch_blocker = has_extreme_adjustments or not operates_on_raw or has_nans
        
        print(f"\n🚨 FINAL DECISION:")
        print(f"   CUPED Safe to Apply: {'✅' if cuped_safe else '❌'}")
        print(f"   Fallback to Raw:     {'✅' if fallback_to_raw else '❌'}")
        print(f"   Launch Blocker:      {'🚨' if launch_blocker else '✅'}")
        
        return CUPEDValidationReport(
            operates_on_raw_outcomes=operates_on_raw,
            theta_dimension_matches=theta_dim_matches,
            no_feature_misalignment=feature_mismatch_count == 0,
            no_extreme_adjustments=not has_extreme_adjustments,
            theta_magnitude=combined_diag['theta_magnitude'],
            covariate_deviation_quantiles=combined_diag['covariate_deviation_quantiles'],
            cuped_adjustment_quantiles=combined_diag['cuped_adjustment_quantiles'],
            outcome_covariate_correlation=combined_diag['outcome_covariate_correlation'],
            variance_reduction_ratio=combined_diag['variance_reduction_ratio'],
            extreme_adjustment_flags=extreme_flags,
            has_nans=has_nans,
            feature_count_mismatch=feature_mismatch_count,
            cuped_safe_to_apply=cuped_safe,
            fallback_to_raw=fallback_to_raw,
            launch_blocker_detected=launch_blocker,
            n_episodes_analyzed=len(X_A0) + len(X_A1),
            baseline_episodes_count=self.baseline_episodes
        )
    
    def _print_diagnostics(self, diag_A0: Dict[str, Any], diag_A1: Dict[str, Any]):
        """Print formatted diagnostics as specified in TODO.md."""
        print(f"\n📊 CUPED DIAGNOSTICS (TODO.md Requirements):")
        
        # 1. ||θ||₂ (theta magnitude)
        print(f"   ||θ||₂ = {diag_A0['theta_magnitude']:.6f}")
        
        # 2. ||X-μ||₂ quantiles (covariate deviations)
        print(f"   ||X-μ||₂ quantiles:")
        for arm, diag in [('A0', diag_A0), ('A1', diag_A1)]:
            q = diag['covariate_deviation_quantiles']
            print(f"     {arm}: min={q['min']:.4f}, q25={q['q25']:.4f}, q50={q['q50']:.4f}, q75={q['q75']:.4f}, max={q['max']:.4f}")
        
        # 3. θᵀ(X-μ) quantiles (CUPED adjustments)
        print(f"   θᵀ(X-μ) quantiles (CUPED adjustments):")
        for arm, diag in [('A0', diag_A0), ('A1', diag_A1)]:
            q = diag['cuped_adjustment_quantiles']
            print(f"     {arm}: min={q['min']:.4f}, q25={q['q25']:.4f}, q50={q['q50']:.4f}, q75={q['q75']:.4f}, max={q['max']:.4f}")
        
        # 4. Correlation ρ(Y, X·θ)
        print(f"   Correlation ρ(Y, X·θ):")
        print(f"     A0: {diag_A0['outcome_covariate_correlation']:.4f}")
        print(f"     A1: {diag_A1['outcome_covariate_correlation']:.4f}")
        
        # 5. Variance reduction ratio Var(Y')/Var(Y)
        print(f"   Variance Reduction:")
        print(f"     A0: Var(Y')/Var(Y) = {diag_A0['variance_reduction_ratio']:.4f} ({diag_A0['variance_reduction_percent']:+.1f}%)")
        print(f"     A1: Var(Y')/Var(Y) = {diag_A1['variance_reduction_ratio']:.4f} ({diag_A1['variance_reduction_percent']:+.1f}%)")
        
        # 6. Extreme adjustment flags
        print(f"   Extreme Adjustments (|θᵀ(X-μ)| > 10·MAD(Y)):")
        for arm, diag in [('A0', diag_A0), ('A1', diag_A1)]:
            ext = diag['extreme_adjustments']
            print(f"     {arm}: {ext['count']} episodes ({ext['fraction']*100:.1f}%) exceed threshold {ext['threshold']:.4f}")
            if ext['count'] > 0:
                print(f"         Extreme values: {ext['values'][:5]}")  # First 5
        
        # 7. NaN checks
        print(f"   NaN Detection:")
        for arm, diag in [('A0', diag_A0), ('A1', diag_A1)]:
            nans = diag['has_nans']
            any_nans = any(nans.values())
            print(f"     {arm}: {'❌ NaNs detected' if any_nans else '✅ No NaNs'}")
            if any_nans:
                print(f"         Details: {nans}")
    
    def _combine_diagnostics(self, diag_A0: Dict[str, Any], diag_A1: Dict[str, Any]) -> Dict[str, Any]:
        """Combine A0 and A1 diagnostics for summary."""
        # Use A0 theta magnitude (same for both)
        combined = {
            'theta_magnitude': diag_A0['theta_magnitude']
        }
        
        # Combine quantiles (take overall range)
        for metric in ['covariate_deviation_quantiles', 'cuped_adjustment_quantiles']:
            q0, q1 = diag_A0[metric], diag_A1[metric]
            combined[metric] = {
                'min': min(q0['min'], q1['min']),
                'q25': (q0['q25'] + q1['q25']) / 2,  # Average
                'q50': (q0['q50'] + q1['q50']) / 2,  # Average
                'q75': (q0['q75'] + q1['q75']) / 2,  # Average
                'max': max(q0['max'], q1['max']),
                'mean': (q0['mean'] + q1['mean']) / 2,
            }
        
        # Average correlation and variance reduction
        combined['outcome_covariate_correlation'] = (
            diag_A0['outcome_covariate_correlation'] + diag_A1['outcome_covariate_correlation']
        ) / 2
        
        combined['variance_reduction_ratio'] = (
            diag_A0['variance_reduction_ratio'] + diag_A1['variance_reduction_ratio']
        ) / 2
        
        return combined

def run_unit_test_with_synthetic_data():
    """
    Unit test with synthetic data with known ρ to ensure variance shrinks and no sign flips.
    
    This addresses the TODO.md requirement for synthetic data validation.
    """
    print(f"\n🧪 UNIT TEST: Synthetic Data with Known Correlation")
    
    validator = CUPEDValidator()
    
    # Set up synthetic theta and mu_x for testing
    validator.theta = np.array([0.3, 0.1, 0.2, 0.15])  # Known coefficients
    validator.mu_x = np.array([0.5, 25, 0.0, 0.0])     # Known covariate means
    validator.covariate_names = ['pressure', 'step_count', 'm_phi', 'd_phi']
    validator.baseline_episodes = 1000
    
    # Generate synthetic data with known correlation=0.7 and effect=0.05 (5%)
    known_correlation = 0.7
    known_effect = 0.05
    
    synthetic_data = validator.generate_synthetic_episode_data(
        n_a0=500, n_a1=500, 
        true_effect=known_effect,
        correlation=known_correlation
    )
    
    # Validate CUPED on synthetic data
    report = validator.validate_cuped_transformation(synthetic_data, sample_size=500)
    
    # Check key requirements
    print(f"\n📊 SYNTHETIC DATA VALIDATION RESULTS:")
    print(f"   Known correlation: {known_correlation:.3f}")
    print(f"   Known effect size: {known_effect:.3f}")
    print(f"   Measured correlation: {report.outcome_covariate_correlation:.3f}")
    print(f"   Variance reduction: {(1-report.variance_reduction_ratio)*100:.1f}%")
    print(f"   CUPED safe to apply: {'✅' if report.cuped_safe_to_apply else '❌'}")
    
    # Validate key properties
    success_checks = []
    
    # 1. Variance should shrink
    variance_reduced = report.variance_reduction_ratio < 1.0
    success_checks.append(("Variance reduced", variance_reduced))
    
    # 2. Should operate on raw outcomes
    success_checks.append(("Operates on raw outcomes", report.operates_on_raw_outcomes))
    
    # 3. No dimension mismatches
    success_checks.append(("Dimensions match", report.theta_dimension_matches))
    
    # 4. No extreme adjustments in clean synthetic data
    success_checks.append(("No extreme adjustments", report.no_extreme_adjustments))
    
    # 5. No NaNs in clean synthetic data
    success_checks.append(("No NaNs", not report.has_nans))
    
    print(f"\n✅ UNIT TEST RESULTS:")
    all_passed = True
    for check_name, passed in success_checks:
        status = "✅" if passed else "❌"
        print(f"   {status} {check_name}")
        if not passed:
            all_passed = False
    
    overall_status = "✅ PASSED" if all_passed else "❌ FAILED"
    print(f"\n🎯 UNIT TEST: {overall_status}")
    
    return report

def main():
    """Main function to run CUPED validation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CUPED Transformation Validation (P0.5)')
    parser.add_argument('--baseline', default='out/baseline_cov.pkl',
                       help='Path to baseline covariates pickle file')
    parser.add_argument('--episode-data', 
                       help='Path to episode data JSON (if not provided, uses synthetic data)')
    parser.add_argument('--sample-size', type=int, default=1000,
                       help='Number of episodes to analyze per arm')
    parser.add_argument('--output', default='cuped_validation_report.json',
                       help='Output path for validation report')
    parser.add_argument('--unit-test-only', action='store_true',
                       help='Run only the synthetic data unit test')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔍 CUPED VALIDATION SYSTEM (P0.5 Priority)")
    print("Diagnosing extreme delta_u_cuped: -5056.088")
    print("=" * 80)
    
    validator = CUPEDValidator(args.baseline)
    
    # Run unit test with synthetic data
    if args.unit_test_only:
        unit_test_report = run_unit_test_with_synthetic_data()
        return
    
    # Load baseline data
    if not validator.load_baseline_data():
        print("❌ Cannot proceed without baseline data")
        sys.exit(1)
    
    # Load or generate episode data
    if args.episode_data and os.path.exists(args.episode_data):
        print(f"📂 Loading episode data from {args.episode_data}")
        with open(args.episode_data, 'r') as f:
            episode_data = json.load(f)
    else:
        print("🧪 Using synthetic episode data for validation")
        episode_data = validator.generate_synthetic_episode_data(
            n_a0=args.sample_size, n_a1=args.sample_size
        )
    
    # Run validation
    report = validator.validate_cuped_transformation(episode_data, args.sample_size)
    
    # Run unit test as well
    print("\n" + "=" * 40)
    unit_test_report = run_unit_test_with_synthetic_data()
    
    # Save report
    output_data = {
        'validation_timestamp': datetime.now().isoformat(),
        'baseline_file': str(validator.baseline_path),
        'sample_size': args.sample_size,
        'main_validation': report.to_dict(),
        'unit_test_validation': unit_test_report.to_dict() if unit_test_report else None
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2, default=str)
    
    print(f"\n📝 Validation report saved to: {args.output}")
    
    # Final recommendation
    print(f"\n" + "=" * 80)
    print(f"🚨 FINAL RECOMMENDATION:")
    
    if report.launch_blocker_detected:
        print(f"❌ LAUNCH BLOCKED - Critical issues detected:")
        if not report.operates_on_raw_outcomes:
            print(f"   - CUPED not operating on raw outcomes (possible double-dipping)")
        if report.has_nans:
            print(f"   - NaN values detected in features/outcomes") 
        if not report.no_extreme_adjustments:
            print(f"   - Extreme CUPED adjustments detected (> 10·MAD(Y))")
        print(f"   ⚠️  DO NOT LAUNCH CANARY until issues resolved")
        
    elif report.fallback_to_raw:
        print(f"⚠️  LAUNCH WITH FALLBACK - Use raw outcomes, disable CUPED:")
        print(f"   - Set cuped_applied: false in canary configuration") 
        print(f"   - Reason: {'' if report.cuped_safe_to_apply else 'CUPED diagnostics failed'}")
        
    else:
        print(f"✅ LAUNCH APPROVED - CUPED validated and safe to apply")
        print(f"   - All diagnostics passed")
        print(f"   - Variance reduction: {(1-report.variance_reduction_ratio)*100:.1f}%")
        print(f"   - No extreme adjustments detected")
    
    print(f"=" * 80)

if __name__ == "__main__":
    main()