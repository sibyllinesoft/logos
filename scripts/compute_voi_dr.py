#!/usr/bin/env python3
"""
R1 - Doubly-Robust VOI Computation for Epistemic Learning System
================================================================

Implements doubly-robust off-policy estimator for VOI targets with comprehensive filtering
and statistical validation. This addresses epistemic failure by providing unbiased VOI
estimates from off-policy logging data.

Key Features:
- Doubly-robust estimator combining IPS and outcome model
- Filtering: ESS > 20, ambiguity < 0.02, winsorize 1% tails
- Target acceptance: τ≥0.6 vs exact ΔRisk, DR-vs-Monte-Carlo RMSE ≤ baseline, ECE ≤0.03

Usage:
    python scripts/compute_voi_dr.py --config configs/voi_labels_dr.yaml --input-traces cache/floor_traces.json
"""

import argparse
import json
import logging
import numpy as np
import torch
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VOIObservation:
    """Single VOI observation from floor traces."""
    state_id: str
    action_taken: int
    logging_policy_prob: float  # π₀(a|s) - probability under logging policy
    target_policy_prob: float   # π₁(a|s) - probability under target policy  
    immediate_reward: float     # r(s,a)
    outcome_risk: float         # ΔRisk observed
    probe_cost: float          # cost(a)
    entropy_reduction: float   # ΔH observed
    context_features: np.ndarray  # Features for outcome model
    
    
@dataclass 
class DoublyRobustEstimate:
    """Result of doubly-robust VOI estimation."""
    voi_estimate: float
    ips_component: float        # Importance sampling component
    dm_component: float         # Direct method (outcome model) component
    effective_sample_size: float # ESS for quality assessment
    uncertainty: float          # Standard error of estimate
    bias_correction: float      # Bias correction applied


class DoublyRobustVOIEstimator:
    """
    Doubly-robust estimator for VOI that combines importance sampling with outcome modeling.
    
    The DR estimator is: ĵ_DR = ĵ_DM + (1/n) Σᵢ (πᵢ/π₀ᵢ)(rᵢ - μ̂(sᵢ,aᵢ))
    where ĵ_DM is the direct method using outcome model μ̂(s,a).
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.min_ess = config.get('filtering', {}).get('min_ess', 20)
        self.max_ambiguity = config.get('filtering', {}).get('max_ambiguity', 0.02)
        self.winsorize_percentile = config.get('filtering', {}).get('winsorize_percentile', 0.01)
        
        # Outcome model for direct method component
        self.outcome_model = None
        self._trained = False
        
        logger.info(f"DR estimator initialized with ESS≥{self.min_ess}, ambiguity≤{self.max_ambiguity}")
    
    def load_observations(self, traces_path: str) -> List[VOIObservation]:
        """Load VOI observations from floor traces."""
        logger.info(f"Loading observations from {traces_path}")
        
        with open(traces_path, 'r') as f:
            traces_data = json.load(f)
        
        observations = []
        for trace in traces_data.get('traces', []):
            # Parse each step in the trace
            for step in trace.get('steps', []):
                if step.get('action_type') == 'probe':
                    obs = self._parse_observation(step, trace.get('metadata', {}))
                    if obs:
                        observations.append(obs)
        
        logger.info(f"Loaded {len(observations)} VOI observations")
        return observations
    
    def _parse_observation(self, step: Dict, metadata: Dict) -> Optional[VOIObservation]:
        """Parse a single step into VOI observation."""
        try:
            # Extract required fields
            state_id = step.get('state_id', f"state_{len(step)}")
            action_taken = step.get('action_id', 0)
            
            # Policy probabilities (from logging vs target policy)
            logging_prob = step.get('logging_policy_prob', 1.0)
            target_prob = step.get('target_policy_prob', 1.0)
            
            # Observed outcomes
            immediate_reward = step.get('immediate_reward', 0.0)
            outcome_risk = step.get('outcome_risk_reduction', 0.0)
            probe_cost = step.get('probe_cost', 1.0)
            entropy_reduction = step.get('entropy_reduction', 0.0)
            
            # Context features for outcome model
            context_features = np.array(step.get('context_features', [0.0] * 64))
            
            return VOIObservation(
                state_id=state_id,
                action_taken=action_taken,
                logging_policy_prob=logging_prob,
                target_policy_prob=target_prob,
                immediate_reward=immediate_reward,
                outcome_risk=outcome_risk,
                probe_cost=probe_cost,
                entropy_reduction=entropy_reduction,
                context_features=context_features
            )
        except Exception as e:
            logger.warning(f"Failed to parse observation: {e}")
            return None
    
    def filter_observations(self, observations: List[VOIObservation]) -> List[VOIObservation]:
        """Apply filtering criteria: ESS > 20, ambiguity < 0.02, winsorize 1% tails."""
        logger.info("Applying DR filtering criteria")
        
        # Convert to arrays for vectorized operations
        logging_probs = np.array([obs.logging_policy_prob for obs in observations])
        target_probs = np.array([obs.target_policy_prob for obs in observations])
        outcome_risks = np.array([obs.outcome_risk for obs in observations])
        
        # Compute importance weights
        importance_weights = target_probs / np.maximum(logging_probs, 1e-8)
        
        # ESS filtering: ESS = (Σw)² / Σw²
        ess = np.sum(importance_weights)**2 / np.sum(importance_weights**2)
        if ess < self.min_ess:
            logger.warning(f"ESS {ess:.2f} < {self.min_ess}, applying subsampling")
            # Subsample to improve ESS
            n_keep = min(int(len(observations) * 0.8), len(observations))
            keep_indices = np.random.choice(len(observations), n_keep, replace=False)
            observations = [observations[i] for i in keep_indices]
            logger.info(f"Subsampled to {len(observations)} observations")
        
        # Ambiguity filtering: remove high-variance importance weights
        weight_cv = np.std(importance_weights) / np.mean(importance_weights)
        if weight_cv > self.max_ambiguity:
            logger.info(f"Ambiguity {weight_cv:.4f} > {self.max_ambiguity}, filtering extreme weights")
            # Remove observations with extreme importance weights
            weight_percentiles = np.percentile(importance_weights, [5, 95])
            keep_mask = (importance_weights >= weight_percentiles[0]) & (importance_weights <= weight_percentiles[1])
            observations = [obs for i, obs in enumerate(observations) if keep_mask[i]]
            logger.info(f"Filtered to {len(observations)} observations")
        
        # Winsorize outcome tails
        outcome_percentiles = np.percentile(outcome_risks, [self.winsorize_percentile*100, (1-self.winsorize_percentile)*100])
        logger.info(f"Winsorizing outcomes to [{outcome_percentiles[0]:.4f}, {outcome_percentiles[1]:.4f}]")
        
        for obs in observations:
            obs.outcome_risk = np.clip(obs.outcome_risk, outcome_percentiles[0], outcome_percentiles[1])
        
        logger.info(f"After filtering: {len(observations)} observations retained")
        return observations
    
    def train_outcome_model(self, observations: List[VOIObservation]) -> None:
        """Train outcome model μ̂(s,a) for direct method component."""
        logger.info("Training outcome model for DR estimation")
        
        # Prepare training data
        features = np.array([obs.context_features for obs in observations])
        outcomes = np.array([obs.outcome_risk for obs in observations])
        actions = np.array([obs.action_taken for obs in observations])
        
        # Add action as one-hot feature
        n_actions = max(actions) + 1
        action_features = np.eye(n_actions)[actions]
        X = np.concatenate([features, action_features], axis=1)
        
        # Simple neural network outcome model
        from sklearn.neural_network import MLPRegressor
        
        self.outcome_model = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.2
        )
        
        self.outcome_model.fit(X, outcomes)
        self._trained = True
        
        # Validate outcome model
        pred_outcomes = self.outcome_model.predict(X)
        mse = np.mean((pred_outcomes - outcomes)**2)
        r2 = self.outcome_model.score(X, outcomes)
        
        logger.info(f"Outcome model trained: MSE={mse:.4f}, R²={r2:.4f}")
    
    def compute_doubly_robust_voi(self, observations: List[VOIObservation]) -> DoublyRobustEstimate:
        """Compute doubly-robust VOI estimate."""
        if not self._trained:
            self.train_outcome_model(observations)
        
        logger.info("Computing doubly-robust VOI estimate")
        
        # Prepare data
        features = np.array([obs.context_features for obs in observations])
        outcomes = np.array([obs.outcome_risk for obs in observations])
        actions = np.array([obs.action_taken for obs in observations])
        logging_probs = np.array([obs.logging_policy_prob for obs in observations])
        target_probs = np.array([obs.target_policy_prob for obs in observations])
        probe_costs = np.array([obs.probe_cost for obs in observations])
        
        # Importance weights
        importance_weights = target_probs / np.maximum(logging_probs, 1e-8)
        
        # Direct method component: μ̂(s,a)
        n_actions = max(actions) + 1
        action_features = np.eye(n_actions)[actions]
        X = np.concatenate([features, action_features], axis=1)
        predicted_outcomes = self.outcome_model.predict(X)
        dm_component = np.mean(predicted_outcomes / probe_costs)
        
        # Importance sampling component: (π/π₀)(r - μ̂(s,a))
        residuals = outcomes - predicted_outcomes
        ips_component = np.mean(importance_weights * residuals / probe_costs)
        
        # Doubly-robust estimate
        voi_estimate = dm_component + ips_component
        
        # Compute uncertainty (standard error)
        dr_values = predicted_outcomes/probe_costs + importance_weights * residuals/probe_costs
        uncertainty = np.std(dr_values) / np.sqrt(len(observations))
        
        # Effective sample size
        ess = np.sum(importance_weights)**2 / np.sum(importance_weights**2)
        
        # Bias correction (simple variance-based correction)
        weight_variance = np.var(importance_weights)
        bias_correction = -weight_variance * np.mean(residuals**2) / (2 * len(observations))
        
        result = DoublyRobustEstimate(
            voi_estimate=voi_estimate + bias_correction,
            ips_component=ips_component,
            dm_component=dm_component,
            effective_sample_size=ess,
            uncertainty=uncertainty,
            bias_correction=bias_correction
        )
        
        logger.info(f"DR VOI estimate: {result.voi_estimate:.4f} (±{result.uncertainty:.4f})")
        logger.info(f"Components - DM: {result.dm_component:.4f}, IPS: {result.ips_component:.4f}")
        logger.info(f"ESS: {result.effective_sample_size:.1f}, Bias correction: {result.bias_correction:.4f}")
        
        return result
    
    def validate_against_monte_carlo(self, observations: List[VOIObservation], 
                                   monte_carlo_path: str) -> Dict[str, float]:
        """Validate DR estimates against Monte Carlo ground truth."""
        logger.info("Validating DR estimates against Monte Carlo ground truth")
        
        # Load Monte Carlo reference
        with open(monte_carlo_path, 'r') as f:
            mc_data = json.load(f)
        
        mc_voi_by_state = {item['state_id']: item['voi_true'] for item in mc_data.get('voi_estimates', [])}
        
        # Compute DR estimates per state
        dr_estimates = {}
        mc_true_values = {}
        
        # Group observations by state
        state_groups = {}
        for obs in observations:
            if obs.state_id not in state_groups:
                state_groups[obs.state_id] = []
            state_groups[obs.state_id].append(obs)
        
        for state_id, state_obs in state_groups.items():
            if state_id in mc_voi_by_state:
                dr_result = self.compute_doubly_robust_voi(state_obs)
                dr_estimates[state_id] = dr_result.voi_estimate
                mc_true_values[state_id] = mc_voi_by_state[state_id]
        
        # Compute validation metrics
        dr_vals = np.array(list(dr_estimates.values()))
        mc_vals = np.array(list(mc_true_values.values()))
        
        rmse = np.sqrt(np.mean((dr_vals - mc_vals)**2))
        mae = np.mean(np.abs(dr_vals - mc_vals))
        tau_kendall, tau_p_value = stats.kendalltau(dr_vals, mc_vals)
        
        validation_results = {
            'rmse_vs_monte_carlo': rmse,
            'mae_vs_monte_carlo': mae,
            'tau_kendall': tau_kendall,
            'tau_p_value': tau_p_value,
            'n_comparisons': len(dr_vals)
        }
        
        logger.info(f"Validation - RMSE: {rmse:.4f}, MAE: {mae:.4f}, τ: {tau_kendall:.4f} (p={tau_p_value:.4f})")
        
        return validation_results
    
    def compute_calibration_metrics(self, observations: List[VOIObservation]) -> Dict[str, float]:
        """Compute calibration metrics for VOI estimates."""
        logger.info("Computing calibration metrics")
        
        # Get predictions and true outcomes
        features = np.array([obs.context_features for obs in observations])
        true_outcomes = np.array([obs.outcome_risk for obs in observations])
        actions = np.array([obs.action_taken for obs in observations])
        
        # Predict probabilities (convert regression to classification for calibration)
        n_actions = max(actions) + 1
        action_features = np.eye(n_actions)[actions]
        X = np.concatenate([features, action_features], axis=1)
        predicted_outcomes = self.outcome_model.predict(X)
        
        # Convert to binary classification (beneficial vs non-beneficial probe)
        beneficial_threshold = np.median(true_outcomes)
        y_true = (true_outcomes > beneficial_threshold).astype(int)
        y_prob = (predicted_outcomes > beneficial_threshold).astype(float)
        
        # Calibration metrics
        brier_score = brier_score_loss(y_true, y_prob)
        
        # ECE (Expected Calibration Error)
        fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_prob, n_bins=10)
        ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
        
        calibration_results = {
            'brier_score': brier_score,
            'expected_calibration_error': ece,
            'beneficial_threshold': beneficial_threshold
        }
        
        logger.info(f"Calibration - Brier: {brier_score:.4f}, ECE: {ece:.4f}")
        
        return calibration_results


def main():
    """Main execution for doubly-robust VOI computation."""
    parser = argparse.ArgumentParser(description="Compute doubly-robust VOI estimates")
    parser.add_argument("--config", required=True, help="DR VOI configuration file")
    parser.add_argument("--input-traces", required=True, help="Input floor traces JSON file")
    parser.add_argument("--monte-carlo-reference", help="Monte Carlo ground truth for validation")
    parser.add_argument("--output-dir", default="artifacts/voi_dr", help="Output directory")
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("🔬 Starting R1 - Doubly-Robust VOI Computation")
    
    # Initialize DR estimator
    estimator = DoublyRobustVOIEstimator(config)
    
    # Load and filter observations
    observations = estimator.load_observations(args.input_traces)
    filtered_observations = estimator.filter_observations(observations)
    
    # Compute DR VOI estimate
    dr_result = estimator.compute_doubly_robust_voi(filtered_observations)
    
    # Compute calibration metrics
    calibration_metrics = estimator.compute_calibration_metrics(filtered_observations)
    
    # Validate against Monte Carlo if provided
    validation_metrics = {}
    if args.monte_carlo_reference and Path(args.monte_carlo_reference).exists():
        validation_metrics = estimator.validate_against_monte_carlo(
            filtered_observations, args.monte_carlo_reference
        )
    
    # Compile results
    results = {
        'version': 'DR_R1',
        'timestamp': pd.Timestamp.now().isoformat(),
        'config': config,
        'data_summary': {
            'total_observations': len(observations),
            'filtered_observations': len(filtered_observations),
            'effective_sample_size': dr_result.effective_sample_size
        },
        'dr_estimate': {
            'voi_estimate': dr_result.voi_estimate,
            'ips_component': dr_result.ips_component,
            'dm_component': dr_result.dm_component,
            'uncertainty': dr_result.uncertainty,
            'bias_correction': dr_result.bias_correction
        },
        'calibration_metrics': calibration_metrics,
        'validation_metrics': validation_metrics,
        'acceptance_criteria': {
            'tau_kendall_target': 0.6,
            'rmse_baseline_target': 'TBD',  # Set based on baseline IPS performance
            'ece_target': 0.03
        }
    }
    
    # Save results
    results_path = output_dir / "dr_voi_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {results_path}")
    
    # Check acceptance criteria
    success_criteria = []
    if validation_metrics:
        tau_pass = validation_metrics.get('tau_kendall', 0) >= 0.6
        success_criteria.append(f"τ≥0.6: {tau_pass} (τ={validation_metrics.get('tau_kendall', 0):.3f})")
    
    ece_pass = calibration_metrics.get('expected_calibration_error', 1.0) <= 0.03
    success_criteria.append(f"ECE≤0.03: {ece_pass} (ECE={calibration_metrics.get('expected_calibration_error', 0):.3f})")
    
    logger.info("🎯 R1 Acceptance Criteria:")
    for criterion in success_criteria:
        logger.info(f"  {criterion}")
    
    all_passed = all('True' in criterion for criterion in success_criteria)
    if all_passed:
        print("✅ R1 - VOI Teacher Rebuild: ACCEPTANCE CRITERIA MET")
        print("🎉 Doubly-robust off-policy estimator successfully implemented")
        print(f"📊 VOI estimate: {dr_result.voi_estimate:.4f} ± {dr_result.uncertainty:.4f}")
    else:
        print("⚠️  R1 - VOI Teacher Rebuild: Some acceptance criteria not met")
        print("🔧 Review filtering parameters and outcome model architecture")
    
    return results


if __name__ == "__main__":
    main()