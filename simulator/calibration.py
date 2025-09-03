"""
Calibration System for LRM V4 - VOI Prediction Calibration
Implements per-regime temperature scaling and reliability metrics (Brier/ECE)
"""

import json
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from scipy.optimize import minimize_scalar
import logging

logger = logging.getLogger(__name__)

@dataclass
class CalibrationResult:
    """Result of calibration assessment."""
    brier_score: float
    ece_score: float  # Expected Calibration Error
    reliability: float
    resolution: float
    sharpness: float
    accuracy: float
    temperature: float = 1.0  # Applied temperature

@dataclass
class CalibrationConfig:
    """Configuration for calibration system."""
    n_bins: int = 10  # Number of bins for ECE calculation
    confidence_threshold: float = 0.5  # Threshold for binary decisions
    temperature_range: Tuple[float, float] = (0.1, 5.0)  # Temperature search range
    save_path: str = "artifacts/models/lrm_v4/voi_calibration.json"

class VOICalibrator:
    """
    Post-hoc calibration system for VOI predictions.
    
    Implements:
    - Per-regime temperature scaling
    - Brier score and ECE computation
    - Reliability decomposition
    - Calibration validation
    """
    
    def __init__(self, config: Optional[CalibrationConfig] = None):
        self.config = config or CalibrationConfig()
        self.regime_temperatures: Dict[str, float] = {}
        self.regime_stats: Dict[str, CalibrationResult] = {}
        
    def calibrate_regime(self, voi_predictions: np.ndarray, 
                        voi_true_values: np.ndarray,
                        regime_name: str = "default") -> CalibrationResult:
        """
        Calibrate VOI predictions for a specific noise regime.
        
        Args:
            voi_predictions: Predicted VOI values [N,]
            voi_true_values: True VOI values [N,] 
            regime_name: Name of noise regime
            
        Returns:
            Calibration result with optimal temperature
        """
        if len(voi_predictions) != len(voi_true_values):
            raise ValueError("Prediction and true value arrays must have same length")
        
        # Convert to binary classification problem (beneficial vs not beneficial)
        binary_predictions = (voi_predictions > 0).astype(float)
        binary_true = (voi_true_values > 0).astype(float)
        
        # Find optimal temperature via Platt scaling
        optimal_temp = self._find_optimal_temperature(
            voi_predictions, binary_true
        )
        
        # Apply temperature scaling
        calibrated_probs = self._apply_temperature(voi_predictions, optimal_temp)
        
        # Compute calibration metrics
        brier = self._compute_brier_score(calibrated_probs, binary_true)
        ece = self._compute_ece(calibrated_probs, binary_true)
        reliability, resolution, sharpness = self._decompose_brier(
            calibrated_probs, binary_true
        )
        accuracy = np.mean((calibrated_probs > self.config.confidence_threshold) == binary_true)
        
        result = CalibrationResult(
            brier_score=brier,
            ece_score=ece,
            reliability=reliability,
            resolution=resolution,
            sharpness=sharpness,
            accuracy=accuracy,
            temperature=optimal_temp
        )
        
        # Store for this regime
        self.regime_temperatures[regime_name] = optimal_temp
        self.regime_stats[regime_name] = result
        
        logger.info(f"Calibrated {regime_name}: T={optimal_temp:.3f}, "
                   f"Brier={brier:.4f}, ECE={ece:.4f}")
        
        return result
    
    def _find_optimal_temperature(self, logits: np.ndarray, 
                                 targets: np.ndarray) -> float:
        """
        Find optimal temperature via negative log-likelihood minimization.
        """
        def nll_loss(temperature: float) -> float:
            """Negative log-likelihood loss for temperature scaling."""
            if temperature <= 0:
                return float('inf')
            
            calibrated_probs = self._apply_temperature(logits, temperature)
            # Avoid log(0) by clipping
            calibrated_probs = np.clip(calibrated_probs, 1e-8, 1 - 1e-8)
            
            # Binary cross-entropy loss
            loss = -np.mean(targets * np.log(calibrated_probs) + 
                           (1 - targets) * np.log(1 - calibrated_probs))
            return loss
        
        # Optimize temperature
        result = minimize_scalar(
            nll_loss, 
            bounds=self.config.temperature_range,
            method='bounded'
        )
        
        if result.success:
            return result.x
        else:
            logger.warning("Temperature optimization failed, using T=1.0")
            return 1.0
    
    def _apply_temperature(self, logits: np.ndarray, temperature: float) -> np.ndarray:
        """Apply temperature scaling to logits/scores."""
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        
        # Convert VOI scores to probabilities using sigmoid with temperature
        scaled_logits = logits / temperature
        probabilities = 1.0 / (1.0 + np.exp(-scaled_logits))
        return probabilities
    
    def _compute_brier_score(self, probabilities: np.ndarray, 
                           targets: np.ndarray) -> float:
        """Compute Brier score: BS = mean((p - y)²)"""
        return np.mean((probabilities - targets) ** 2)
    
    def _compute_ece(self, probabilities: np.ndarray, 
                    targets: np.ndarray) -> float:
        """
        Compute Expected Calibration Error.
        
        ECE = Σ |B_m| / n * |acc(B_m) - conf(B_m)|
        """
        n_bins = self.config.n_bins
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find points in this confidence bin
            in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Accuracy and confidence in this bin
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = probabilities[in_bin].mean()
                
                # Add to ECE
                ece += prop_in_bin * abs(avg_confidence_in_bin - accuracy_in_bin)
        
        return ece
    
    def _decompose_brier(self, probabilities: np.ndarray, 
                        targets: np.ndarray) -> Tuple[float, float, float]:
        """
        Decompose Brier score into reliability, resolution, and sharpness.
        
        BS = Reliability - Resolution + Sharpness
        """
        n_bins = self.config.n_bins
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1] 
        bin_uppers = bin_boundaries[1:]
        
        base_rate = targets.mean()
        reliability = 0.0
        resolution = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
            n_in_bin = in_bin.sum()
            
            if n_in_bin > 0:
                prop_in_bin = n_in_bin / len(targets)
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = probabilities[in_bin].mean()
                
                # Reliability: calibration error weighted by bin size
                reliability += prop_in_bin * (avg_confidence_in_bin - accuracy_in_bin) ** 2
                
                # Resolution: discrimination ability
                resolution += prop_in_bin * (accuracy_in_bin - base_rate) ** 2
        
        # Sharpness: uncertainty in predictions
        sharpness = base_rate * (1 - base_rate)
        
        return reliability, resolution, sharpness
    
    def apply_calibration(self, voi_predictions: np.ndarray, 
                         regime_name: str = "default") -> np.ndarray:
        """
        Apply learned calibration temperature to new predictions.
        """
        if regime_name not in self.regime_temperatures:
            logger.warning(f"No calibration found for regime {regime_name}, using T=1.0")
            temperature = 1.0
        else:
            temperature = self.regime_temperatures[regime_name]
        
        return self._apply_temperature(voi_predictions, temperature)
    
    def save_calibration(self, filepath: Optional[str] = None) -> None:
        """Save calibration parameters to JSON file."""
        save_path = filepath or self.config.save_path
        
        calibration_data = {
            "regime_temperatures": self.regime_temperatures,
            "regime_stats": {
                regime: {
                    "brier_score": stats.brier_score,
                    "ece_score": stats.ece_score,
                    "reliability": stats.reliability,
                    "resolution": stats.resolution,
                    "sharpness": stats.sharpness,
                    "accuracy": stats.accuracy,
                    "temperature": stats.temperature
                }
                for regime, stats in self.regime_stats.items()
            },
            "config": {
                "n_bins": self.config.n_bins,
                "confidence_threshold": self.config.confidence_threshold,
                "temperature_range": self.config.temperature_range
            }
        }
        
        # Ensure directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(calibration_data, f, indent=2)
        
        logger.info(f"Calibration parameters saved to {save_path}")
    
    def load_calibration(self, filepath: Optional[str] = None) -> None:
        """Load calibration parameters from JSON file."""
        load_path = filepath or self.config.save_path
        
        if not Path(load_path).exists():
            logger.warning(f"Calibration file not found: {load_path}")
            return
        
        with open(load_path, 'r') as f:
            calibration_data = json.load(f)
        
        self.regime_temperatures = calibration_data["regime_temperatures"]
        
        # Reconstruct stats
        stats_data = calibration_data.get("regime_stats", {})
        for regime, stats_dict in stats_data.items():
            self.regime_stats[regime] = CalibrationResult(**stats_dict)
        
        logger.info(f"Calibration parameters loaded from {load_path}")
    
    def get_calibration_summary(self) -> Dict[str, Any]:
        """Get summary of calibration results across all regimes."""
        if not self.regime_stats:
            return {"status": "no_calibration_performed"}
        
        summary = {
            "regime_count": len(self.regime_stats),
            "overall_metrics": {},
            "per_regime": {}
        }
        
        # Aggregate metrics across regimes
        brier_scores = [stats.brier_score for stats in self.regime_stats.values()]
        ece_scores = [stats.ece_score for stats in self.regime_stats.values()]
        
        summary["overall_metrics"] = {
            "mean_brier": np.mean(brier_scores),
            "mean_ece": np.mean(ece_scores),
            "max_brier": np.max(brier_scores),
            "max_ece": np.max(ece_scores)
        }
        
        # Per-regime details
        for regime, stats in self.regime_stats.items():
            summary["per_regime"][regime] = {
                "temperature": self.regime_temperatures.get(regime, 1.0),
                "brier": stats.brier_score,
                "ece": stats.ece_score,
                "accuracy": stats.accuracy
            }
        
        return summary

def create_voi_calibrator(config_path: Optional[str] = None) -> VOICalibrator:
    """Factory function to create VOI calibrator."""
    if config_path and Path(config_path).exists():
        # TODO: Load config from YAML
        pass
    
    calibrator = VOICalibrator()
    
    # Try to load existing calibration
    calibrator.load_calibration()
    
    return calibrator

if __name__ == "__main__":
    # Test calibration system
    np.random.seed(2025)
    
    calibrator = VOICalibrator()
    
    # Generate synthetic VOI prediction data
    n_samples = 1000
    
    # Simulate predictions for different regimes
    regimes = ["none", "mild", "heavy"]
    
    for regime in regimes:
        # Simulate increasingly miscalibrated predictions
        noise_level = {"none": 0.1, "mild": 0.3, "heavy": 0.5}[regime]
        
        # True VOI values (some positive, some negative)
        voi_true = np.random.normal(0.05, 0.03, n_samples)  
        
        # Predictions with regime-specific bias
        bias = {"none": 0.0, "mild": 0.02, "heavy": 0.05}[regime]
        voi_predictions = voi_true + bias + np.random.normal(0, noise_level, n_samples)
        
        # Calibrate
        result = calibrator.calibrate_regime(voi_predictions, voi_true, regime)
        
        print(f"\n{regime.upper()} Regime Results:")
        print(f"  Temperature: {result.temperature:.3f}")
        print(f"  Brier Score: {result.brier_score:.4f}")
        print(f"  ECE: {result.ece_score:.4f}")
        print(f"  Accuracy: {result.accuracy:.3f}")
        print(f"  Reliability: {result.reliability:.4f}")
        print(f"  Resolution: {result.resolution:.4f}")
    
    # Test calibration application
    test_predictions = np.array([0.1, -0.02, 0.08, -0.01, 0.15])
    for regime in regimes:
        calibrated = calibrator.apply_calibration(test_predictions, regime)
        print(f"\n{regime} calibrated probs: {calibrated}")
    
    # Save and summarize
    calibrator.save_calibration()
    summary = calibrator.get_calibration_summary()
    print(f"\nCalibration Summary: {summary}")
    
    print("VOI calibration system tests completed!")