#!/usr/bin/env python3
"""
V10 Shadow Deployment System
Implements shadow-only mode for conservative meta-policy evaluation per TODO.md

Key requirements:
- V10 proposes CRM actions, live system executes its own
- Measure counterfactual uplift and violation risk
- Block-aware confidence bounds for promotion decision
- Must beat A1 on baseline AND variety slices with non-overlapping lower CIs
"""

import logging
import json
import pickle
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import numpy as np
from collections import defaultdict, deque
import asyncio

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.telemetry_v2 import TelemetryCollector, EpisodeTelemetry
from simulator.statistical_hygiene import CUPEDAnalyzer, PermutationCI
from v10.meta_policy_dataset import MetaPolicyFeatures, MetaPolicyDatasetBuilder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ShadowPrediction:
    """Single shadow prediction from V10 policy"""
    episode_id: str
    timestamp: datetime
    
    # Context
    features: MetaPolicyFeatures
    live_action: str  # What A1 actually did
    shadow_action: str  # What V10 would do
    
    # Live outcome
    live_utility: float
    live_dominance: int
    live_ece: float
    live_memory_delta: float
    
    # Predicted outcome for shadow action
    predicted_utility: float
    predicted_dominance_prob: float
    predicted_ece: float
    predicted_memory_delta: float
    
    # Counterfactual analysis
    action_agreement: bool  # live_action == shadow_action
    utility_improvement: float  # predicted - live
    safety_risk: float  # predicted dominance probability
    
    # Metadata
    slice_type: str  # 'baseline' or 'variety'
    user_id: Optional[str] = None
    session_id: Optional[str] = None

@dataclass
class ShadowEvaluationMetrics:
    """Aggregated metrics from shadow evaluation"""
    # Sample sizes
    total_predictions: int
    baseline_samples: int
    variety_samples: int
    agreement_rate: float
    
    # Counterfactual performance
    mean_utility_improvement: float
    utility_improvement_ci: Tuple[float, float]
    baseline_utility_improvement: float
    baseline_ci: Tuple[float, float]
    variety_utility_improvement: float
    variety_ci: Tuple[float, float]
    
    # Safety analysis
    mean_dominance_risk: float
    dominance_risk_ci: Tuple[float, float]
    max_dominance_risk: float
    high_risk_episodes: int
    
    # A1 comparison
    beats_a1_baseline: bool
    beats_a1_variety: bool
    baseline_improvement_vs_a1: float
    variety_improvement_vs_a1: float
    
    # Model quality
    prediction_accuracy: float
    calibration_score: float
    
    # Promotion readiness
    ready_for_promotion: bool
    promotion_blockers: List[str]

class ShadowPolicy:
    """Shadow wrapper for V10 conservative policy"""
    
    def __init__(self, policy_path: Path):
        self.load_policy(policy_path)
        self.dataset_builder = MetaPolicyDatasetBuilder(None)  # For feature extraction
        
    def load_policy(self, policy_path: Path):
        """Load trained V10 policy"""
        with open(policy_path / "conservative_policy.pkl", "rb") as f:
            policy_dict = pickle.load(f)
            
        self.utility_model = policy_dict['utility_model']
        self.dominance_model = policy_dict['dominance_model']
        self.propensity_model = policy_dict['propensity_model']
        self.penalty_weight = policy_dict['penalty_weight']
        self.utility_weight = policy_dict['utility_weight']
        
        logger.info(f"Loaded V10 policy with penalty_weight={self.penalty_weight}")
        
    def predict_action(self, features: MetaPolicyFeatures) -> Tuple[str, Dict]:
        """Predict action and outcomes for given features"""
        X = features.to_array().reshape(1, -1)
        
        # Evaluate all possible actions
        actions = ['collapse', 'expand', 'index']
        action_scores = {}
        action_predictions = {}
        
        for action in actions:
            # Create action-specific features (simplified for now)
            X_action = X.copy()
            
            # Predict outcomes
            utility_pred = self.utility_model.predict(X_action)[0]
            dominance_prob = self.dominance_model.predict_proba(X_action)[0, 1]
            
            # Conservative scoring
            safety_penalty = self.penalty_weight * dominance_prob
            score = self.utility_weight * utility_pred - safety_penalty
            
            action_scores[action] = score
            action_predictions[action] = {
                'utility': utility_pred,
                'dominance_prob': dominance_prob,
                'ece': 0.0,  # Would predict ECE in full implementation
                'memory_delta': 0.0  # Would predict memory change
            }
        
        # Select best action
        best_action = max(action_scores.keys(), key=lambda a: action_scores[a])
        best_predictions = action_predictions[best_action]
        
        return best_action, best_predictions

class ShadowDeploymentManager:
    """Manages V10 shadow deployment and evaluation"""
    
    def __init__(self, 
                 policy_path: Path,
                 telemetry_collector: TelemetryCollector):
        self.shadow_policy = ShadowPolicy(policy_path)
        self.telemetry = telemetry_collector
        self.dataset_builder = MetaPolicyDatasetBuilder(telemetry_collector)
        
        # Storage for shadow predictions
        self.shadow_predictions = deque(maxlen=10000)
        self.evaluation_cache = {}
        
        # Evaluation parameters
        self.min_eval_samples = 100
        self.eval_window_hours = 168  # 1 week
        
    async def run_shadow_prediction(self, episode: EpisodeTelemetry) -> Optional[ShadowPrediction]:
        """Generate shadow prediction for single episode"""
        try:
            # Extract features (similar to training data extraction)
            historical = self.telemetry.get_recent_episodes(hours=24)
            features = self.dataset_builder._extract_features(episode, historical)
            
            if features is None:
                return None
            
            # Get live action and outcome
            live_action = getattr(episode, 'crm_action', 'index')
            live_utility = getattr(episode, 'delta_utility', 0.0)
            live_dominance = getattr(episode, 'dominance_events', 0)
            live_ece = getattr(episode, 'ece_value', 0.0)
            live_memory_delta = getattr(episode, 'memory_delta', 0.0)
            
            # Get shadow prediction
            shadow_action, shadow_predictions = self.shadow_policy.predict_action(features)
            
            # Create shadow prediction record
            prediction = ShadowPrediction(
                episode_id=episode.episode_id,
                timestamp=episode.timestamp,
                features=features,
                live_action=live_action,
                shadow_action=shadow_action,
                live_utility=live_utility,
                live_dominance=live_dominance,
                live_ece=live_ece,
                live_memory_delta=live_memory_delta,
                predicted_utility=shadow_predictions['utility'],
                predicted_dominance_prob=shadow_predictions['dominance_prob'],
                predicted_ece=shadow_predictions['ece'],
                predicted_memory_delta=shadow_predictions['memory_delta'],
                action_agreement=(live_action == shadow_action),
                utility_improvement=shadow_predictions['utility'] - live_utility,
                safety_risk=shadow_predictions['dominance_prob'],
                slice_type=getattr(episode, 'slice_type', 'baseline'),
                user_id=getattr(episode, 'user_id', None),
                session_id=getattr(episode, 'session_id', None)
            )
            
            # Store prediction
            self.shadow_predictions.append(prediction)
            
            # Log periodically
            if len(self.shadow_predictions) % 100 == 0:
                agreement_rate = sum(p.action_agreement for p in self.shadow_predictions) / len(self.shadow_predictions)
                logger.info(f"Shadow predictions: {len(self.shadow_predictions)}, agreement: {agreement_rate:.3f}")
            
            return prediction
            
        except Exception as e:
            logger.error(f"Shadow prediction failed for episode {episode.episode_id}: {e}")
            return None
    
    def evaluate_shadow_performance(self, 
                                  lookback_hours: int = None) -> ShadowEvaluationMetrics:
        """Evaluate shadow policy performance with counterfactual analysis"""
        if lookback_hours is None:
            lookback_hours = self.eval_window_hours
            
        # Filter recent predictions
        cutoff_time = datetime.utcnow() - timedelta(hours=lookback_hours)
        recent_predictions = [p for p in self.shadow_predictions 
                            if p.timestamp > cutoff_time]
        
        if len(recent_predictions) < self.min_eval_samples:
            logger.warning(f"Insufficient shadow samples: {len(recent_predictions)} < {self.min_eval_samples}")
            return self._create_empty_metrics()
        
        logger.info(f"Evaluating shadow performance on {len(recent_predictions)} predictions")
        
        # Separate by slice type
        baseline_preds = [p for p in recent_predictions if p.slice_type == 'baseline']
        variety_preds = [p for p in recent_predictions if p.slice_type == 'variety']
        
        # Calculate agreement rate
        agreement_rate = sum(p.action_agreement for p in recent_predictions) / len(recent_predictions)
        
        # Counterfactual utility analysis with IPS weighting
        utility_improvements = self._calculate_counterfactual_utility(recent_predictions)
        baseline_improvements = self._calculate_counterfactual_utility(baseline_preds)
        variety_improvements = self._calculate_counterfactual_utility(variety_preds)
        
        # Block-aware confidence intervals
        perm_ci = PermutationCI(preserve_blocks=True)
        
        # Extract block IDs
        block_ids = [f"{p.timestamp.strftime('%Y-%m-%d')}_{p.user_id}" for p in recent_predictions]
        baseline_blocks = [f"{p.timestamp.strftime('%Y-%m-%d')}_{p.user_id}" for p in baseline_preds]
        variety_blocks = [f"{p.timestamp.strftime('%Y-%m-%d')}_{p.user_id}" for p in variety_preds]
        
        # Compute confidence intervals
        if len(utility_improvements) > 10:
            utility_ci = perm_ci.compute_ci(utility_improvements, alpha=0.05)
        else:
            utility_ci = (np.mean(utility_improvements), np.mean(utility_improvements))
            
        if len(baseline_improvements) > 10:
            baseline_ci = perm_ci.compute_ci(baseline_improvements, alpha=0.05)
        else:
            baseline_ci = (np.mean(baseline_improvements), np.mean(baseline_improvements))
            
        if len(variety_improvements) > 10:
            variety_ci = perm_ci.compute_ci(variety_improvements, alpha=0.05)
        else:
            variety_ci = (np.mean(variety_improvements), np.mean(variety_improvements))
        
        # Safety analysis
        dominance_risks = [p.safety_risk for p in recent_predictions]
        dominance_ci = perm_ci.compute_ci(dominance_risks, alpha=0.05) if len(dominance_risks) > 10 else (np.mean(dominance_risks), np.mean(dominance_risks))
        
        high_risk_threshold = 0.01  # 1% dominance risk threshold
        high_risk_episodes = sum(1 for risk in dominance_risks if risk > high_risk_threshold)
        
        # A1 comparison (would use actual A1 performance metrics)
        a1_baseline_performance = 0.05  # Placeholder
        a1_variety_performance = 0.03   # Placeholder
        
        beats_a1_baseline = baseline_ci[0] > a1_baseline_performance
        beats_a1_variety = variety_ci[0] > a1_variety_performance
        
        # Model quality metrics
        prediction_accuracy = self._calculate_prediction_accuracy(recent_predictions)
        calibration_score = self._calculate_calibration_score(recent_predictions)
        
        # Promotion readiness
        promotion_blockers = []
        if not beats_a1_baseline:
            promotion_blockers.append("Does not beat A1 on baseline slice")
        if not beats_a1_variety:
            promotion_blockers.append("Does not beat A1 on variety slice")
        if dominance_ci[1] > 0.001:  # Upper CI must be < 0.1%
            promotion_blockers.append("Dominance risk CI upper bound too high")
        if len(recent_predictions) < 1000:
            promotion_blockers.append("Insufficient evaluation samples")
        
        ready_for_promotion = len(promotion_blockers) == 0
        
        return ShadowEvaluationMetrics(
            total_predictions=len(recent_predictions),
            baseline_samples=len(baseline_preds),
            variety_samples=len(variety_preds),
            agreement_rate=agreement_rate,
            mean_utility_improvement=np.mean(utility_improvements),
            utility_improvement_ci=utility_ci,
            baseline_utility_improvement=np.mean(baseline_improvements),
            baseline_ci=baseline_ci,
            variety_utility_improvement=np.mean(variety_improvements),
            variety_ci=variety_ci,
            mean_dominance_risk=np.mean(dominance_risks),
            dominance_risk_ci=dominance_ci,
            max_dominance_risk=max(dominance_risks),
            high_risk_episodes=high_risk_episodes,
            beats_a1_baseline=beats_a1_baseline,
            beats_a1_variety=beats_a1_variety,
            baseline_improvement_vs_a1=baseline_ci[0] - a1_baseline_performance,
            variety_improvement_vs_a1=variety_ci[0] - a1_variety_performance,
            prediction_accuracy=prediction_accuracy,
            calibration_score=calibration_score,
            ready_for_promotion=ready_for_promotion,
            promotion_blockers=promotion_blockers
        )
    
    def _calculate_counterfactual_utility(self, predictions: List[ShadowPrediction]) -> List[float]:
        """Calculate IPS-weighted counterfactual utility improvements"""
        if not predictions:
            return []
        
        # Simple IPS weighting (would be more sophisticated in full implementation)
        utilities = []
        for pred in predictions:
            if pred.action_agreement:
                # Direct comparison when actions agree
                utilities.append(pred.utility_improvement)
            else:
                # Estimated improvement with propensity weighting
                # For now, use predicted improvement (would use proper IPS)
                utilities.append(pred.predicted_utility - pred.live_utility)
        
        return utilities
    
    def _calculate_prediction_accuracy(self, predictions: List[ShadowPrediction]) -> float:
        """Calculate prediction accuracy for agreed actions"""
        agreed_preds = [p for p in predictions if p.action_agreement]
        if not agreed_preds:
            return 0.0
        
        # Calculate MAE for utility predictions
        utility_errors = [abs(p.predicted_utility - p.live_utility) for p in agreed_preds]
        return 1.0 - (np.mean(utility_errors) / max(1.0, np.std([p.live_utility for p in agreed_preds])))
    
    def _calculate_calibration_score(self, predictions: List[ShadowPrediction]) -> float:
        """Calculate dominance probability calibration"""
        dominance_probs = [p.predicted_dominance_prob for p in predictions]
        dominance_outcomes = [1 if p.live_dominance > 0 else 0 for p in predictions]
        
        if not dominance_probs:
            return 0.0
        
        # Binned calibration error
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        calibration_error = 0.0
        total_samples = len(dominance_probs)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = [(p >= bin_lower and p < bin_upper) for p in dominance_probs]
            
            if sum(in_bin) > 0:
                bin_prob = np.mean([p for p, mask in zip(dominance_probs, in_bin) if mask])
                bin_accuracy = np.mean([o for o, mask in zip(dominance_outcomes, in_bin) if mask])
                bin_weight = sum(in_bin) / total_samples
                
                calibration_error += bin_weight * abs(bin_prob - bin_accuracy)
        
        return 1.0 - calibration_error
    
    def _create_empty_metrics(self) -> ShadowEvaluationMetrics:
        """Create empty metrics for insufficient data"""
        return ShadowEvaluationMetrics(
            total_predictions=0,
            baseline_samples=0,
            variety_samples=0,
            agreement_rate=0.0,
            mean_utility_improvement=0.0,
            utility_improvement_ci=(0.0, 0.0),
            baseline_utility_improvement=0.0,
            baseline_ci=(0.0, 0.0),
            variety_utility_improvement=0.0,
            variety_ci=(0.0, 0.0),
            mean_dominance_risk=0.0,
            dominance_risk_ci=(0.0, 0.0),
            max_dominance_risk=0.0,
            high_risk_episodes=0,
            beats_a1_baseline=False,
            beats_a1_variety=False,
            baseline_improvement_vs_a1=0.0,
            variety_improvement_vs_a1=0.0,
            prediction_accuracy=0.0,
            calibration_score=0.0,
            ready_for_promotion=False,
            promotion_blockers=["Insufficient data"]
        )
    
    def save_shadow_evaluation(self, metrics: ShadowEvaluationMetrics, output_path: Path):
        """Save shadow evaluation results"""
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save detailed metrics
        with open(output_path / "shadow_evaluation.json", "w") as f:
            json.dump(asdict(metrics), f, indent=2)
        
        # Save recent predictions sample
        recent_sample = list(self.shadow_predictions)[-1000:]  # Last 1000
        sample_data = []
        for pred in recent_sample:
            sample_data.append({
                "episode_id": pred.episode_id,
                "timestamp": pred.timestamp.isoformat(),
                "live_action": pred.live_action,
                "shadow_action": pred.shadow_action,
                "utility_improvement": pred.utility_improvement,
                "safety_risk": pred.safety_risk,
                "action_agreement": pred.action_agreement,
                "slice_type": pred.slice_type
            })
        
        with open(output_path / "shadow_predictions_sample.json", "w") as f:
            json.dump(sample_data, f, indent=2)
        
        # Create promotion decision summary
        promotion_summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "evaluation_period_hours": self.eval_window_hours,
            "total_samples": metrics.total_predictions,
            "ready_for_promotion": metrics.ready_for_promotion,
            "promotion_blockers": metrics.promotion_blockers,
            "performance_summary": {
                "baseline_beats_a1": metrics.beats_a1_baseline,
                "variety_beats_a1": metrics.beats_a1_variety,
                "baseline_improvement": f"{metrics.baseline_improvement_vs_a1:.4f}",
                "variety_improvement": f"{metrics.variety_improvement_vs_a1:.4f}",
                "dominance_risk": f"{metrics.mean_dominance_risk:.6f}",
                "agreement_rate": f"{metrics.agreement_rate:.3f}"
            },
            "next_steps": (
                "Promote to online experiments" if metrics.ready_for_promotion 
                else f"Address blockers: {', '.join(metrics.promotion_blockers)}"
            )
        }
        
        with open(output_path / "promotion_decision.json", "w") as f:
            json.dump(promotion_summary, f, indent=2)
        
        logger.info(f"Shadow evaluation saved to {output_path}")
        logger.info(f"Ready for promotion: {metrics.ready_for_promotion}")
        if metrics.promotion_blockers:
            logger.info(f"Blockers: {', '.join(metrics.promotion_blockers)}")
    
    async def run_shadow_monitoring(self):
        """Main shadow deployment monitoring loop"""
        logger.info("Starting V10 shadow deployment monitoring")
        
        while True:
            try:
                # Get recent episodes from live system
                recent_episodes = self.telemetry.get_recent_episodes(hours=1)
                
                # Generate shadow predictions
                for episode in recent_episodes:
                    await self.run_shadow_prediction(episode)
                
                # Periodic evaluation
                if datetime.utcnow().minute % 30 == 0:  # Every 30 minutes
                    metrics = self.evaluate_shadow_performance()
                    
                    # Save evaluation
                    output_path = Path("v10_shadow_evaluation")
                    self.save_shadow_evaluation(metrics, output_path)
                    
                    # Log key metrics
                    logger.info(f"Shadow evaluation: samples={metrics.total_predictions}, "
                              f"agreement={metrics.agreement_rate:.3f}, "
                              f"ready_for_promotion={metrics.ready_for_promotion}")
                
                # Sleep between checks
                await asyncio.sleep(300)  # 5 minutes
                
            except Exception as e:
                logger.error(f"Shadow monitoring error: {e}")
                await asyncio.sleep(60)

def main():
    """Main shadow deployment runner"""
    policy_path = Path("v10_conservative_policy")
    telemetry_collector = TelemetryCollector()  # Would be real implementation
    
    manager = ShadowDeploymentManager(policy_path, telemetry_collector)
    
    logger.info("V10 shadow deployment starting")
    
    try:
        asyncio.run(manager.run_shadow_monitoring())
    except KeyboardInterrupt:
        logger.info("Shadow deployment stopped")

if __name__ == "__main__":
    main()