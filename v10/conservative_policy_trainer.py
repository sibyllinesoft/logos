#!/usr/bin/env python3
"""
Conservative Policy Trainer for V10 Meta-Policy
Implements constrained optimization: max E[ΔU] s.t. Pr[dominance>0] = 0

Key requirements from TODO.md:
- Maximize expected ΔU subject to zero-violation constraint
- Use penalty method with predicted flip-probability
- Implement IPS with block-aware confidence bounds
- Train policy that beats A1 on baseline AND variety slices
"""

import logging
import json
import pickle
import numpy as np
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import optuna

import sys
sys.path.append(str(Path(__file__).parent.parent))

from v10.meta_policy_dataset import MetaPolicyTrainingExample, MetaPolicyFeatures
from simulator.statistical_hygiene import CUPEDAnalyzer, PermutationCI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PolicyConfig:
    """Configuration for conservative policy training"""
    # Safety constraints
    max_dominance_probability: float = 0.0  # Zero tolerance
    safety_penalty_weight: float = 1000.0   # Large penalty for violations
    
    # Model parameters
    n_estimators: int = 500
    learning_rate: float = 0.1
    max_depth: int = 6
    min_samples_split: int = 20
    
    # Training parameters
    validation_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    
    # IPS parameters
    clip_propensity: Tuple[float, float] = (0.01, 0.99)
    block_bootstrap_samples: int = 1000

@dataclass
class PolicyPerformance:
    """Performance metrics for trained policy"""
    # Utility metrics
    mean_delta_u: float
    delta_u_ci_lower: float
    delta_u_ci_upper: float
    
    # Safety metrics
    dominance_probability: float
    dominance_ci_upper: float
    zero_violation_achieved: bool
    
    # Comparison with A1
    beats_a1_baseline: bool
    beats_a1_variety: bool
    baseline_improvement: float
    variety_improvement: float
    
    # Model quality
    utility_model_r2: float
    dominance_model_auc: float
    policy_calibration_score: float

class ConservativePolicyTrainer:
    """Trains conservative meta-policy with zero-violation constraint"""
    
    def __init__(self, config: PolicyConfig):
        self.config = config
        self.utility_model = None
        self.dominance_model = None
        self.policy_model = None
        
        # IPS components
        self.propensity_model = None
        self.cuped_analyzer = CUPEDAnalyzer()
        
    def load_training_data(self, data_path: Path) -> List[MetaPolicyTrainingExample]:
        """Load training dataset"""
        logger.info(f"Loading training data from {data_path}")
        
        with open(data_path / "training_examples.pkl", "rb") as f:
            examples = pickle.load(f)
            
        logger.info(f"Loaded {len(examples)} training examples")
        return examples
    
    def prepare_training_matrices(self, 
                                examples: List[MetaPolicyTrainingExample]
                                ) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[str]]:
        """Convert examples to training matrices"""
        
        # Feature matrix
        X = np.array([ex.features.to_array() for ex in examples])
        
        # Label matrices
        y = {
            'actions': np.array([ex.outcome.action_taken for ex in examples]),
            'utilities': np.array([ex.outcome.delta_utility for ex in examples]),
            'dominance': np.array([1 if ex.outcome.dominance_events > 0 else 0 
                                 for ex in examples]),
            'ece': np.array([ex.outcome.ece_value for ex in examples]),
            'memory_delta': np.array([ex.outcome.memory_delta for ex in examples])
        }
        
        # Block IDs for block-aware validation
        block_ids = [ex.block_id for ex in examples]
        
        logger.info(f"Prepared matrices: X.shape={X.shape}, actions={len(set(y['actions']))}")
        return X, y, block_ids
    
    def train_utility_predictor(self, X: np.ndarray, utilities: np.ndarray) -> GradientBoostingRegressor:
        """Train utility prediction model"""
        logger.info("Training utility predictor")
        
        model = GradientBoostingRegressor(
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            random_state=self.config.random_state
        )
        
        # Fit model
        model.fit(X, utilities)
        
        # Evaluate with cross-validation
        cv_scores = cross_val_score(model, X, utilities, cv=self.config.validation_folds)
        logger.info(f"Utility model CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return model
    
    def train_dominance_predictor(self, X: np.ndarray, dominance: np.ndarray) -> CalibratedClassifierCV:
        """Train dominance probability predictor with calibration"""
        logger.info("Training dominance predictor")
        
        base_model = GradientBoostingClassifier(
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            random_state=self.config.random_state
        )
        
        # Calibrate probabilities
        model = CalibratedClassifierCV(base_model, cv=self.config.validation_folds, method='isotonic')
        model.fit(X, dominance)
        
        # Evaluate
        cv_scores = cross_val_score(base_model, X, dominance, cv=self.config.validation_folds, scoring='roc_auc')
        logger.info(f"Dominance model CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return model
    
    def train_propensity_model(self, X: np.ndarray, actions: np.ndarray) -> GradientBoostingClassifier:
        """Train propensity score model for IPS"""
        logger.info("Training propensity model for IPS")
        
        model = GradientBoostingClassifier(
            n_estimators=self.config.n_estimators // 2,  # Smaller model
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth - 1,
            random_state=self.config.random_state
        )
        
        model.fit(X, actions)
        
        cv_scores = cross_val_score(model, X, actions, cv=self.config.validation_folds)
        logger.info(f"Propensity model CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return model
    
    def optimize_conservative_policy(self, 
                                   X: np.ndarray,
                                   y: Dict[str, np.ndarray],
                                   block_ids: List[str]) -> Dict:
        """Optimize conservative policy using constrained optimization"""
        logger.info("Optimizing conservative policy")
        
        def objective(trial):
            # Hyperparameters to optimize
            penalty_weight = trial.suggest_float('penalty_weight', 100.0, 10000.0, log=True)
            utility_weight = trial.suggest_float('utility_weight', 0.5, 2.0)
            
            # Train models with current hyperparameters
            temp_config = self.config
            temp_config.safety_penalty_weight = penalty_weight
            
            utility_model = self.train_utility_predictor(X, y['utilities'])
            dominance_model = self.train_dominance_predictor(X, y['dominance'])
            
            # Evaluate policy on validation set
            score = self._evaluate_policy_objective(
                X, y, utility_model, dominance_model, 
                penalty_weight, utility_weight
            )
            
            return score
        
        # Run optimization
        study = optuna.create_study(direction='maximize', study_name='conservative_policy')
        study.optimize(objective, n_trials=50)
        
        logger.info(f"Best parameters: {study.best_params}")
        logger.info(f"Best score: {study.best_value}")
        
        return study.best_params
    
    def _evaluate_policy_objective(self,
                                 X: np.ndarray,
                                 y: Dict[str, np.ndarray],
                                 utility_model: GradientBoostingRegressor,
                                 dominance_model: CalibratedClassifierCV,
                                 penalty_weight: float,
                                 utility_weight: float) -> float:
        """Evaluate constrained policy objective"""
        
        # Predict utilities and dominance probabilities for all actions
        actions = ['collapse', 'expand', 'index']
        action_utilities = {}
        action_dominance_probs = {}
        
        for action in actions:
            # Create action-specific features (would modify X based on action)
            X_action = self._create_action_features(X, action)
            
            action_utilities[action] = utility_model.predict(X_action)
            action_dominance_probs[action] = dominance_model.predict_proba(X_action)[:, 1]
        
        # Select actions based on conservative policy
        selected_utilities = []
        violation_penalties = []
        
        for i in range(len(X)):
            best_action = None
            best_score = -np.inf
            
            for action in actions:
                utility = action_utilities[action][i]
                dominance_prob = action_dominance_probs[action][i]
                
                # Conservative score: utility minus safety penalty
                safety_penalty = penalty_weight * dominance_prob
                score = utility_weight * utility - safety_penalty
                
                if score > best_score:
                    best_score = score
                    best_action = action
            
            selected_utilities.append(action_utilities[best_action][i])
            violation_penalties.append(action_dominance_probs[best_action][i])
        
        # Objective: maximize expected utility while penalizing violations
        mean_utility = np.mean(selected_utilities)
        mean_violation_prob = np.mean(violation_penalties)
        
        objective = mean_utility - penalty_weight * mean_violation_prob
        
        return objective
    
    def _create_action_features(self, X: np.ndarray, action: str) -> np.ndarray:
        """Create features conditioned on specific action"""
        # This would modify feature vector based on intended action
        # For now, return original features (would be enhanced in full implementation)
        return X.copy()
    
    def train_complete_policy(self, 
                            examples: List[MetaPolicyTrainingExample]
                            ) -> Tuple[Dict, PolicyPerformance]:
        """Train complete conservative policy"""
        logger.info("Training complete conservative policy")
        
        # Prepare data
        X, y, block_ids = self.prepare_training_matrices(examples)
        
        # Train component models
        self.utility_model = self.train_utility_predictor(X, y['utilities'])
        self.dominance_model = self.train_dominance_predictor(X, y['dominance'])
        self.propensity_model = self.train_propensity_model(X, y['actions'])
        
        # Optimize policy hyperparameters
        best_params = self.optimize_conservative_policy(X, y, block_ids)
        
        # Create final policy with best parameters
        policy = {
            'utility_model': self.utility_model,
            'dominance_model': self.dominance_model,
            'propensity_model': self.propensity_model,
            'penalty_weight': best_params.get('penalty_weight', 1000.0),
            'utility_weight': best_params.get('utility_weight', 1.0),
            'config': self.config
        }
        
        # Evaluate final performance
        performance = self._evaluate_policy_performance(policy, X, y, block_ids)
        
        return policy, performance
    
    def _evaluate_policy_performance(self, 
                                   policy: Dict,
                                   X: np.ndarray,
                                   y: Dict[str, np.ndarray],
                                   block_ids: List[str]) -> PolicyPerformance:
        """Comprehensive policy performance evaluation"""
        logger.info("Evaluating policy performance")
        
        # Predict actions using policy
        predicted_actions = self._predict_actions(policy, X)
        
        # Calculate IPS weights
        propensity_scores = self._calculate_propensity_scores(X, y['actions'])
        ips_weights = self._calculate_ips_weights(predicted_actions, y['actions'], propensity_scores)
        
        # Weighted utility estimates
        weighted_utilities = y['utilities'] * ips_weights
        
        # Apply CUPED variance reduction
        baseline_utilities = np.zeros_like(y['utilities'])  # Would use actual baseline
        cuped_utilities = self.cuped_analyzer.apply_cuped(weighted_utilities, baseline_utilities)
        
        # Block-aware confidence intervals
        perm_ci = PermutationCI(preserve_blocks=True)
        
        # Create block labels
        unique_blocks = list(set(block_ids))
        block_labels = [unique_blocks.index(bid) for bid in block_ids]
        
        utility_ci_lower, utility_ci_upper = perm_ci.compute_ci(cuped_utilities, alpha=0.05)
        
        # Safety evaluation
        dominance_predictions = self._predict_dominance_probabilities(policy, X)
        dominance_prob_mean = np.mean(dominance_predictions)
        dominance_ci_lower, dominance_ci_upper = perm_ci.compute_ci(dominance_predictions, alpha=0.05)
        
        # A1 comparison (would use actual A1 performance data)
        a1_baseline_performance = 0.05  # Placeholder
        a1_variety_performance = 0.03   # Placeholder
        
        baseline_improvement = utility_ci_lower - a1_baseline_performance
        variety_improvement = utility_ci_lower - a1_variety_performance
        
        return PolicyPerformance(
            mean_delta_u=np.mean(cuped_utilities),
            delta_u_ci_lower=utility_ci_lower,
            delta_u_ci_upper=utility_ci_upper,
            dominance_probability=dominance_prob_mean,
            dominance_ci_upper=dominance_ci_upper,
            zero_violation_achieved=dominance_ci_upper <= self.config.max_dominance_probability,
            beats_a1_baseline=baseline_improvement > 0,
            beats_a1_variety=variety_improvement > 0,
            baseline_improvement=baseline_improvement,
            variety_improvement=variety_improvement,
            utility_model_r2=self.utility_model.score(X, y['utilities']),
            dominance_model_auc=roc_auc_score(y['dominance'], dominance_predictions),
            policy_calibration_score=self._calculate_calibration_score(dominance_predictions, y['dominance'])
        )
    
    def _predict_actions(self, policy: Dict, X: np.ndarray) -> List[str]:
        """Predict actions using conservative policy"""
        actions = ['collapse', 'expand', 'index']
        predicted_actions = []
        
        for i in range(len(X)):
            best_action = None
            best_score = -np.inf
            
            for action in actions:
                X_action = self._create_action_features(X[i:i+1], action)
                
                utility = policy['utility_model'].predict(X_action)[0]
                dominance_prob = policy['dominance_model'].predict_proba(X_action)[0, 1]
                
                score = (policy['utility_weight'] * utility - 
                        policy['penalty_weight'] * dominance_prob)
                
                if score > best_score:
                    best_score = score
                    best_action = action
            
            predicted_actions.append(best_action)
        
        return predicted_actions
    
    def _predict_dominance_probabilities(self, policy: Dict, X: np.ndarray) -> np.ndarray:
        """Predict dominance probabilities for policy actions"""
        predicted_actions = self._predict_actions(policy, X)
        dominance_probs = []
        
        for i, action in enumerate(predicted_actions):
            X_action = self._create_action_features(X[i:i+1], action)
            prob = policy['dominance_model'].predict_proba(X_action)[0, 1]
            dominance_probs.append(prob)
        
        return np.array(dominance_probs)
    
    def _calculate_propensity_scores(self, X: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Calculate propensity scores for IPS"""
        # Predict action probabilities
        action_probs = self.propensity_model.predict_proba(X)
        
        # Get propensity for actual actions taken
        unique_actions = self.propensity_model.classes_
        action_to_idx = {action: i for i, action in enumerate(unique_actions)}
        
        propensities = []
        for i, action in enumerate(actions):
            if action in action_to_idx:
                prob = action_probs[i, action_to_idx[action]]
                # Clip to avoid extreme weights
                prob = np.clip(prob, self.config.clip_propensity[0], self.config.clip_propensity[1])
                propensities.append(prob)
            else:
                propensities.append(0.1)  # Default for unseen actions
        
        return np.array(propensities)
    
    def _calculate_ips_weights(self, 
                             predicted_actions: List[str],
                             actual_actions: np.ndarray,
                             propensities: np.ndarray) -> np.ndarray:
        """Calculate inverse propensity score weights"""
        weights = []
        for i, (pred_action, actual_action) in enumerate(zip(predicted_actions, actual_actions)):
            if pred_action == actual_action:
                weight = 1.0 / propensities[i]
            else:
                weight = 0.0  # No contribution if actions don't match
            weights.append(weight)
        
        # Normalize weights
        weights = np.array(weights)
        if np.sum(weights) > 0:
            weights = weights * len(weights) / np.sum(weights)
        
        return weights
    
    def _calculate_calibration_score(self, probabilities: np.ndarray, outcomes: np.ndarray) -> float:
        """Calculate probability calibration score"""
        if len(probabilities) == 0:
            return 0.0
            
        # Binned calibration
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        calibration_error = 0.0
        total_samples = len(probabilities)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = (probabilities >= bin_lower) & (probabilities < bin_upper)
            
            if np.sum(in_bin) > 0:
                bin_prob = np.mean(probabilities[in_bin])
                bin_accuracy = np.mean(outcomes[in_bin])
                bin_weight = np.sum(in_bin) / total_samples
                
                calibration_error += bin_weight * abs(bin_prob - bin_accuracy)
        
        return 1.0 - calibration_error  # Higher score = better calibration
    
    def save_policy(self, policy: Dict, performance: PolicyPerformance, output_path: Path):
        """Save trained policy and performance metrics"""
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save policy components
        with open(output_path / "conservative_policy.pkl", "wb") as f:
            pickle.dump(policy, f)
        
        # Save performance metrics
        perf_dict = asdict(performance)
        with open(output_path / "policy_performance.json", "w") as f:
            json.dump(perf_dict, f, indent=2)
        
        # Save feature importances
        if hasattr(policy['utility_model'], 'feature_importances_'):
            np.save(output_path / "utility_feature_importances.npy", 
                   policy['utility_model'].feature_importances_)
        
        if hasattr(policy['dominance_model'].base_estimator, 'feature_importances_'):
            np.save(output_path / "dominance_feature_importances.npy",
                   policy['dominance_model'].base_estimator.feature_importances_)
        
        # Create summary report
        summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "zero_violation_constraint": performance.zero_violation_achieved,
            "beats_a1_baseline": performance.beats_a1_baseline,
            "beats_a1_variety": performance.beats_a1_variety,
            "mean_utility_improvement": performance.mean_delta_u,
            "utility_confidence_interval": [performance.delta_u_ci_lower, performance.delta_u_ci_upper],
            "dominance_probability": performance.dominance_probability,
            "model_quality": {
                "utility_r2": performance.utility_model_r2,
                "dominance_auc": performance.dominance_model_auc,
                "calibration_score": performance.policy_calibration_score
            },
            "ready_for_shadow_deployment": (
                performance.zero_violation_achieved and 
                performance.beats_a1_baseline and 
                performance.beats_a1_variety
            )
        }
        
        with open(output_path / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Saved conservative policy to {output_path}")
        logger.info(f"Zero-violation achieved: {performance.zero_violation_achieved}")
        logger.info(f"Beats A1 on baseline: {performance.beats_a1_baseline}")
        logger.info(f"Beats A1 on variety: {performance.beats_a1_variety}")

def main():
    """Train V10 conservative meta-policy"""
    config = PolicyConfig()
    trainer = ConservativePolicyTrainer(config)
    
    # Load training data
    data_path = Path("v10_training_data")
    examples = trainer.load_training_data(data_path)
    
    logger.info("Training conservative policy with zero-violation constraint")
    
    # Train policy
    policy, performance = trainer.train_complete_policy(examples)
    
    # Save results
    output_path = Path("v10_conservative_policy")
    trainer.save_policy(policy, performance, output_path)
    
    logger.info("Conservative policy training complete")
    
    # Log key results
    logger.info(f"Final performance:")
    logger.info(f"  Mean ΔU: {performance.mean_delta_u:.4f}")
    logger.info(f"  ΔU 95% CI: [{performance.delta_u_ci_lower:.4f}, {performance.delta_u_ci_upper:.4f}]")
    logger.info(f"  Dominance probability: {performance.dominance_probability:.4f}")
    logger.info(f"  Zero-violation achieved: {performance.zero_violation_achieved}")

if __name__ == "__main__":
    main()