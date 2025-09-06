"""Information gain estimation for hypothesis refinement.

Estimates expected error reduction and entropy changes from refinement operations.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from scipy.stats import entropy

logger = logging.getLogger(__name__)


@dataclass
class InformationMetrics:
    """Container for information-theoretic measurements."""
    
    entropy_reduction: float
    expected_error_reduction: float
    prediction_variance_change: float
    confidence_improvement: float
    
    @property
    def total_information_gain(self) -> float:
        """Composite information gain metric."""
        # Weight different components based on their importance
        return (
            0.4 * self.expected_error_reduction +
            0.3 * self.entropy_reduction +
            0.2 * (-self.prediction_variance_change) +  # Negative because we want variance reduction
            0.1 * self.confidence_improvement
        )


class InformationGainEstimator:
    """Estimates information gain from hypothesis refinement operations.
    
    Uses information theory and prediction analysis to estimate how much
    a refinement operation will improve hypothesis quality.
    """
    
    def __init__(self, entropy_weight: float = 0.5, error_weight: float = 0.5):
        self.entropy_weight = entropy_weight
        self.error_weight = error_weight
        self.historical_gains: List[InformationMetrics] = []
        
    def estimate_error_reduction(self, current_predictions: Dict[str, Any], 
                               refined_predictions: Dict[str, Any],
                               ground_truth: Optional[Dict[str, Any]] = None) -> float:
        """Estimate expected error reduction from refinement.
        
        Args:
            current_predictions: Predictions from current hypothesis
            refined_predictions: Expected predictions after refinement
            ground_truth: Known correct answers (if available)
            
        Returns:
            Expected error reduction (0-1 scale)
        """
        try:
            if ground_truth is None:
                # Estimate based on prediction consistency and confidence
                return self._estimate_error_reduction_without_truth(
                    current_predictions, refined_predictions
                )
            
            # Calculate actual error reduction when ground truth is available
            current_error = self._calculate_prediction_error(current_predictions, ground_truth)
            refined_error = self._calculate_prediction_error(refined_predictions, ground_truth)
            
            error_reduction = max(0.0, current_error - refined_error)
            normalized_reduction = error_reduction / max(current_error, 1e-8)
            
            logger.debug(f"Error reduction: {current_error:.3f} -> {refined_error:.3f} "
                        f"(reduction: {error_reduction:.3f})")
            
            return min(1.0, normalized_reduction)
            
        except Exception as e:
            logger.warning(f"Error in error reduction estimation: {e}")
            return 0.0
    
    def compute_entropy_reduction(self, current_predictions: Dict[str, Any],
                                refined_predictions: Dict[str, Any]) -> float:
        """Compute entropy reduction from refinement.
        
        Measures how much the prediction distribution becomes more concentrated.
        """
        try:
            current_entropy = self._compute_prediction_entropy(current_predictions)
            refined_entropy = self._compute_prediction_entropy(refined_predictions)
            
            entropy_reduction = max(0.0, current_entropy - refined_entropy)
            normalized_reduction = entropy_reduction / max(current_entropy, 1e-8)
            
            logger.debug(f"Entropy reduction: {current_entropy:.3f} -> {refined_entropy:.3f} "
                        f"(reduction: {entropy_reduction:.3f})")
            
            return min(1.0, normalized_reduction)
            
        except Exception as e:
            logger.warning(f"Error in entropy calculation: {e}")
            return 0.0
    
    def estimate_refinement_success_probability(self, hypothesis: Any, 
                                              sub_goal: Any) -> float:
        """Estimate probability that refinement will succeed.
        
        Based on hypothesis complexity, sub-goal difficulty, and historical data.
        """
        try:
            # Base success probability
            base_prob = 0.7
            
            # Adjust based on hypothesis complexity
            complexity_penalty = self._estimate_complexity_penalty(hypothesis)
            
            # Adjust based on sub-goal difficulty  
            difficulty_penalty = self._estimate_subgoal_difficulty(sub_goal)
            
            # Historical adjustment
            historical_bonus = self._get_historical_success_bonus(sub_goal.goal_type)
            
            success_prob = base_prob - complexity_penalty - difficulty_penalty + historical_bonus
            return np.clip(success_prob, 0.1, 0.95)  # Keep in reasonable bounds
            
        except Exception as e:
            logger.warning(f"Error estimating success probability: {e}")
            return 0.5  # Default moderate probability
    
    def estimate_comprehensive_gain(self, current_predictions: Dict[str, Any],
                                  refined_predictions: Dict[str, Any],
                                  ground_truth: Optional[Dict[str, Any]] = None) -> InformationMetrics:
        """Comprehensive information gain estimation."""
        try:
            error_reduction = self.estimate_error_reduction(
                current_predictions, refined_predictions, ground_truth
            )
            
            entropy_reduction = self.compute_entropy_reduction(
                current_predictions, refined_predictions
            )
            
            variance_change = self._compute_prediction_variance_change(
                current_predictions, refined_predictions
            )
            
            confidence_improvement = self._estimate_confidence_improvement(
                current_predictions, refined_predictions
            )
            
            metrics = InformationMetrics(
                entropy_reduction=entropy_reduction,
                expected_error_reduction=error_reduction,
                prediction_variance_change=variance_change,
                confidence_improvement=confidence_improvement
            )
            
            self.historical_gains.append(metrics)
            return metrics
            
        except Exception as e:
            logger.error(f"Error in comprehensive gain estimation: {e}")
            return InformationMetrics(0.0, 0.0, 0.0, 0.0)
    
    def _estimate_error_reduction_without_truth(self, current_preds: Dict[str, Any],
                                              refined_preds: Dict[str, Any]) -> float:
        """Estimate error reduction when ground truth is not available."""
        # Use prediction consistency, confidence, and structural improvements
        consistency_improvement = self._measure_consistency_improvement(current_preds, refined_preds)
        confidence_improvement = self._estimate_confidence_improvement(current_preds, refined_preds)
        
        return 0.6 * consistency_improvement + 0.4 * confidence_improvement
    
    def _calculate_prediction_error(self, predictions: Dict[str, Any], 
                                  ground_truth: Dict[str, Any]) -> float:
        """Calculate prediction error against ground truth."""
        if not predictions or not ground_truth:
            return 1.0
        
        errors = []
        for key in ground_truth.keys():
            if key in predictions:
                pred_val = predictions[key]
                true_val = ground_truth[key]
                
                if isinstance(pred_val, (int, float)) and isinstance(true_val, (int, float)):
                    # Numerical error
                    error = abs(pred_val - true_val) / max(abs(true_val), 1e-8)
                    errors.append(min(error, 1.0))
                else:
                    # Categorical error
                    errors.append(0.0 if pred_val == true_val else 1.0)
            else:
                errors.append(1.0)  # Missing prediction
        
        return np.mean(errors) if errors else 1.0
    
    def _compute_prediction_entropy(self, predictions: Dict[str, Any]) -> float:
        """Compute entropy of prediction distribution."""
        if not predictions:
            return 0.0
        
        # Extract probability distributions or confidence scores
        probs = []
        for value in predictions.values():
            if isinstance(value, dict) and 'confidence' in value:
                probs.append(value['confidence'])
            elif isinstance(value, (list, np.ndarray)):
                # Probability distribution
                probs.extend(value)
            elif isinstance(value, (int, float)):
                probs.append(abs(value))
        
        if not probs:
            return 0.0
        
        # Normalize to probability distribution
        probs = np.array(probs)
        probs = np.abs(probs)
        if np.sum(probs) > 0:
            probs = probs / np.sum(probs)
            # Add small epsilon to avoid log(0)
            probs = probs + 1e-10
            return entropy(probs)
        
        return 0.0
    
    def _compute_prediction_variance_change(self, current_preds: Dict[str, Any],
                                          refined_preds: Dict[str, Any]) -> float:
        """Compute change in prediction variance."""
        try:
            current_var = self._compute_prediction_variance(current_preds)
            refined_var = self._compute_prediction_variance(refined_preds)
            return refined_var - current_var
        except Exception:
            return 0.0
    
    def _compute_prediction_variance(self, predictions: Dict[str, Any]) -> float:
        """Compute variance in predictions."""
        values = []
        for value in predictions.values():
            if isinstance(value, (int, float)):
                values.append(value)
            elif isinstance(value, dict) and 'confidence' in value:
                values.append(value['confidence'])
        
        if len(values) > 1:
            return np.var(values)
        return 0.0
    
    def _estimate_confidence_improvement(self, current_preds: Dict[str, Any],
                                       refined_preds: Dict[str, Any]) -> float:
        """Estimate improvement in prediction confidence."""
        try:
            current_conf = self._extract_average_confidence(current_preds)
            refined_conf = self._extract_average_confidence(refined_preds)
            return max(0.0, refined_conf - current_conf)
        except Exception:
            return 0.0
    
    def _extract_average_confidence(self, predictions: Dict[str, Any]) -> float:
        """Extract average confidence from predictions."""
        confidences = []
        for value in predictions.values():
            if isinstance(value, dict) and 'confidence' in value:
                confidences.append(value['confidence'])
            elif isinstance(value, (int, float)):
                # Treat magnitude as confidence proxy
                confidences.append(min(abs(value), 1.0))
        
        return np.mean(confidences) if confidences else 0.5
    
    def _measure_consistency_improvement(self, current_preds: Dict[str, Any],
                                       refined_preds: Dict[str, Any]) -> float:
        """Measure improvement in prediction consistency."""
        # Placeholder - measure internal consistency of predictions
        return 0.1  # Small positive improvement assumed
    
    def _estimate_complexity_penalty(self, hypothesis: Any) -> float:
        """Estimate complexity penalty for hypothesis refinement."""
        # Placeholder - analyze hypothesis structure complexity
        return 0.1
    
    def _estimate_subgoal_difficulty(self, sub_goal: Any) -> float:
        """Estimate difficulty penalty for sub-goal type."""
        difficulty_map = {
            'EXPAND_OPERATION': 0.1,
            'TEST_SPECIFIC_CASE': 0.05,
            'EXPLORE_PARAMETER': 0.15,
            'REFINE_LOGIC': 0.2,
            'VALIDATE_ASSUMPTION': 0.25
        }
        
        goal_type = getattr(sub_goal, 'goal_type', None)
        if goal_type and hasattr(goal_type, 'value'):
            return difficulty_map.get(goal_type.value, 0.15)
        return 0.15
    
    def _get_historical_success_bonus(self, goal_type: Any) -> float:
        """Get historical success bonus based on past performance."""
        # Analyze historical gains for this goal type
        if not self.historical_gains:
            return 0.0
        
        # Simple bonus based on average historical performance
        avg_gain = np.mean([g.total_information_gain for g in self.historical_gains[-10:]])
        return min(0.1, avg_gain * 0.5)  # Cap bonus at 0.1