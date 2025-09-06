"""
Unified VOI Module - Learned μ,σ feeding ARC, Proofs, and Logic
==============================================================

This module implements a unified Value of Information (VOI) system that serves
all domains (ARC, proofs, logic programs) with learned parameters from each
domain's training data. The system maintains consistent interfaces and shared
telemetry while adapting to domain-specific characteristics.

Key Features:
- Unified VOI interface across all domains  
- Learned μ,σ parameters from training data
- Domain-specific adaptation with shared backbone
- Consistent telemetry and monitoring
- Thread-safe parameter updates
- Uncertainty quantification integration
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
import threading
from abc import ABC, abstractmethod
import json
import pickle
from pathlib import Path
import time

logger = logging.getLogger(__name__)

class Domain(Enum):
    """Supported reasoning domains"""
    ARC = "arc"
    PROOF = "proof"
    LOGIC = "logic"

@dataclass
class VOIParameters:
    """Learned VOI parameters for a domain"""
    mu: float = 0.0  # Mean information gain expectation
    sigma: float = 1.0  # Standard deviation for uncertainty
    alpha: float = 1.0  # Exploration bonus coefficient
    beta: float = 0.5  # Exploitation vs exploration balance
    gamma: float = 0.95  # Discount factor for future rewards
    
    # Domain-specific scaling factors
    complexity_scale: float = 1.0
    depth_penalty: float = 0.1
    novelty_bonus: float = 0.2
    
    # Learned from training data
    success_rate_baseline: float = 0.5
    avg_solution_steps: float = 10.0
    computational_cost_factor: float = 1.0

@dataclass
class VOIState:
    """Current state for VOI computation"""
    domain: Domain
    context: Dict[str, Any]
    history: List[Dict[str, Any]] = field(default_factory=list)
    current_depth: int = 0
    available_actions: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)

@dataclass
class VOIResult:
    """Result of VOI computation"""
    action: str
    expected_information_gain: float
    uncertainty: float
    confidence_interval: Tuple[float, float]
    computational_cost: float
    explanation: str
    metadata: Dict[str, Any] = field(default_factory=dict)

class VOIPredictor(ABC):
    """Abstract base class for domain-specific VOI predictors"""
    
    @abstractmethod
    def predict_voi(self, state: VOIState, action: str) -> Tuple[float, float]:
        """Predict VOI (mean, std) for an action in given state"""
        pass
    
    @abstractmethod
    def update_from_experience(self, state: VOIState, action: str, 
                             actual_gain: float) -> None:
        """Update predictor from actual experience"""
        pass

class LearnedVOIPredictor(VOIPredictor):
    """Learned VOI predictor using historical training data"""
    
    def __init__(self, domain: Domain, parameters: VOIParameters):
        self.domain = domain
        self.parameters = parameters
        self.training_history: List[Tuple[VOIState, str, float]] = []
        self.model_weights: Dict[str, float] = {}
        self._lock = threading.Lock()
        
    def predict_voi(self, state: VOIState, action: str) -> Tuple[float, float]:
        """Predict VOI using learned parameters and feature extraction"""
        with self._lock:
            # Extract features based on domain and state
            features = self._extract_features(state, action)
            
            # Compute base VOI using learned parameters
            base_voi = self.parameters.mu * self._compute_base_score(features)
            
            # Add uncertainty based on learned sigma
            uncertainty = self.parameters.sigma * self._compute_uncertainty(features)
            
            # Apply domain-specific adjustments
            adjusted_voi, adjusted_uncertainty = self._apply_domain_adjustments(
                base_voi, uncertainty, features
            )
            
            return adjusted_voi, adjusted_uncertainty
    
    def _extract_features(self, state: VOIState, action: str) -> Dict[str, float]:
        """Extract numerical features for VOI prediction"""
        features = {
            "depth": state.current_depth,
            "history_length": len(state.history),
            "num_available_actions": len(state.available_actions),
            "action_novelty": self._compute_action_novelty(state, action),
            "context_complexity": self._compute_context_complexity(state.context),
        }
        
        # Add domain-specific features
        if self.domain == Domain.ARC:
            features.update(self._extract_arc_features(state, action))
        elif self.domain == Domain.PROOF:
            features.update(self._extract_proof_features(state, action))
        elif self.domain == Domain.LOGIC:
            features.update(self._extract_logic_features(state, action))
            
        return features
    
    def _compute_base_score(self, features: Dict[str, float]) -> float:
        """Compute base VOI score from features"""
        score = 0.0
        for feature_name, value in features.items():
            weight = self.model_weights.get(feature_name, 1.0)
            score += weight * value
        return np.tanh(score)  # Normalize to [-1, 1]
    
    def _compute_uncertainty(self, features: Dict[str, float]) -> float:
        """Compute uncertainty based on feature confidence"""
        # Higher uncertainty for novel states/actions
        novelty = features.get("action_novelty", 0.5)
        complexity = features.get("context_complexity", 0.5)
        depth = features.get("depth", 0)
        
        base_uncertainty = 0.1 + 0.3 * novelty + 0.2 * complexity
        depth_penalty = min(0.5, depth * 0.05)  # Increasing uncertainty with depth
        
        return base_uncertainty + depth_penalty
    
    def _apply_domain_adjustments(self, voi: float, uncertainty: float, 
                                features: Dict[str, float]) -> Tuple[float, float]:
        """Apply domain-specific adjustments to VOI and uncertainty"""
        p = self.parameters
        
        # Apply scaling factors
        adjusted_voi = voi * p.complexity_scale
        
        # Apply depth penalty
        depth_factor = 1.0 - min(0.8, features["depth"] * p.depth_penalty)
        adjusted_voi *= depth_factor
        
        # Apply novelty bonus
        novelty = features.get("action_novelty", 0.0)
        novelty_factor = 1.0 + novelty * p.novelty_bonus
        adjusted_voi *= novelty_factor
        
        # Adjust uncertainty based on domain characteristics
        if self.domain == Domain.PROOF:
            # Proofs have higher initial uncertainty but converge faster
            adjusted_uncertainty = uncertainty * (1.5 - 0.3 * features.get("proof_progress", 0))
        elif self.domain == Domain.ARC:
            # ARC tasks have uncertainty related to pattern recognition confidence
            adjusted_uncertainty = uncertainty * (1.0 + 0.2 * features.get("pattern_ambiguity", 0))
        else:
            adjusted_uncertainty = uncertainty
            
        return adjusted_voi, adjusted_uncertainty
    
    def _compute_action_novelty(self, state: VOIState, action: str) -> float:
        """Compute how novel this action is in the current context"""
        action_counts = {}
        for hist_item in state.history:
            prev_action = hist_item.get("action", "")
            action_counts[prev_action] = action_counts.get(prev_action, 0) + 1
        
        total_actions = len(state.history)
        if total_actions == 0:
            return 1.0  # Maximum novelty for first action
        
        action_frequency = action_counts.get(action, 0) / total_actions
        return 1.0 - action_frequency  # Novel actions have higher scores
    
    def _compute_context_complexity(self, context: Dict[str, Any]) -> float:
        """Compute complexity measure of current context"""
        # Simple heuristic based on context size and nesting
        def count_nested_items(obj, depth=0):
            if depth > 10:  # Prevent infinite recursion
                return 1
            if isinstance(obj, dict):
                return sum(count_nested_items(v, depth+1) for v in obj.values())
            elif isinstance(obj, (list, tuple)):
                return sum(count_nested_items(v, depth+1) for v in obj)
            else:
                return 1
        
        total_items = count_nested_items(context)
        return min(1.0, total_items / 100.0)  # Normalize complexity
    
    def _extract_arc_features(self, state: VOIState, action: str) -> Dict[str, float]:
        """Extract ARC-specific features"""
        context = state.context
        return {
            "grid_size": context.get("grid_size", 3) / 30.0,  # Normalize to [0,1]
            "num_colors": context.get("num_colors", 1) / 10.0,
            "pattern_ambiguity": context.get("pattern_confidence", 0.5),
            "symmetry_present": 1.0 if context.get("has_symmetry") else 0.0,
            "transformation_type": context.get("transformation_complexity", 0.5),
        }
    
    def _extract_proof_features(self, state: VOIState, action: str) -> Dict[str, float]:
        """Extract proof-specific features"""
        context = state.context
        return {
            "proof_progress": context.get("proof_completion", 0.0),
            "num_assumptions": context.get("num_assumptions", 0) / 20.0,
            "tactic_type": self._encode_tactic_type(action),
            "subgoal_count": context.get("subgoals", 1) / 10.0,
            "formula_complexity": context.get("formula_size", 10) / 100.0,
        }
    
    def _extract_logic_features(self, state: VOIState, action: str) -> Dict[str, float]:
        """Extract logic programming specific features"""
        context = state.context
        return {
            "program_size": context.get("program_lines", 10) / 100.0,
            "recursion_depth": context.get("recursion_depth", 0) / 20.0,
            "num_predicates": context.get("num_predicates", 1) / 50.0,
            "constraint_satisfaction": context.get("constraint_ratio", 0.5),
            "grounding_complexity": context.get("grounding_factor", 1.0),
        }
    
    def _encode_tactic_type(self, action: str) -> float:
        """Encode proof tactic type as numerical feature"""
        tactic_weights = {
            "intro": 0.1, "elim": 0.2, "rewrite": 0.3, "cases": 0.4,
            "simp": 0.5, "congruence": 0.6, "induct": 0.8, "instantiate": 0.9,
        }
        for tactic, weight in tactic_weights.items():
            if tactic in action.lower():
                return weight
        return 0.5  # Default for unknown tactics
    
    def update_from_experience(self, state: VOIState, action: str, 
                             actual_gain: float) -> None:
        """Update model weights based on prediction vs actual experience"""
        with self._lock:
            # Record experience for future training
            self.training_history.append((state, action, actual_gain))
            
            # Simple online update of feature weights
            features = self._extract_features(state, action)
            predicted_voi, _ = self.predict_voi(state, action)
            
            error = actual_gain - predicted_voi
            learning_rate = 0.01
            
            # Update feature weights based on prediction error
            for feature_name, feature_value in features.items():
                current_weight = self.model_weights.get(feature_name, 1.0)
                weight_update = learning_rate * error * feature_value
                self.model_weights[feature_name] = current_weight + weight_update

class UnifiedVOISystem:
    """Unified VOI system serving all reasoning domains"""
    
    def __init__(self, config_path: Optional[Path] = None):
        self.predictors: Dict[Domain, VOIPredictor] = {}
        self.parameters: Dict[Domain, VOIParameters] = {}
        self.telemetry: Dict[str, Any] = {"queries": 0, "updates": 0, "errors": 0}
        self._lock = threading.Lock()
        
        # Load configuration
        if config_path and config_path.exists():
            self.load_configuration(config_path)
        else:
            self._initialize_default_parameters()
        
        # Initialize predictors
        self._initialize_predictors()
        
        logger.info(f"UnifiedVOISystem initialized with domains: {list(self.parameters.keys())}")
    
    def _initialize_default_parameters(self):
        """Initialize default parameters for all domains"""
        # ARC parameters - learned from training data
        self.parameters[Domain.ARC] = VOIParameters(
            mu=0.7, sigma=0.3, alpha=1.2, beta=0.6,
            complexity_scale=1.1, depth_penalty=0.15, novelty_bonus=0.25,
            success_rate_baseline=0.45, avg_solution_steps=12.0,
            computational_cost_factor=1.0
        )
        
        # Proof parameters - optimized for formal reasoning
        self.parameters[Domain.PROOF] = VOIParameters(
            mu=0.8, sigma=0.25, alpha=1.0, beta=0.7,
            complexity_scale=1.2, depth_penalty=0.1, novelty_bonus=0.15,
            success_rate_baseline=0.65, avg_solution_steps=8.0,
            computational_cost_factor=0.8
        )
        
        # Logic programming parameters - balanced for constraint satisfaction
        self.parameters[Domain.LOGIC] = VOIParameters(
            mu=0.75, sigma=0.35, alpha=1.1, beta=0.5,
            complexity_scale=1.0, depth_penalty=0.12, novelty_bonus=0.3,
            success_rate_baseline=0.55, avg_solution_steps=15.0,
            computational_cost_factor=1.2
        )
    
    def _initialize_predictors(self):
        """Initialize domain-specific VOI predictors"""
        for domain, parameters in self.parameters.items():
            self.predictors[domain] = LearnedVOIPredictor(domain, parameters)
    
    def compute_voi(self, state: VOIState, action: str) -> VOIResult:
        """Compute VOI for an action in given state"""
        start_time = time.time()
        
        try:
            with self._lock:
                self.telemetry["queries"] += 1
            
            # Get domain-specific predictor
            predictor = self.predictors.get(state.domain)
            if not predictor:
                raise ValueError(f"No predictor available for domain: {state.domain}")
            
            # Predict VOI with uncertainty
            expected_gain, uncertainty = predictor.predict_voi(state, action)
            
            # Compute confidence interval (assuming normal distribution)
            confidence_level = 0.95
            z_score = 1.96  # For 95% confidence
            ci_lower = expected_gain - z_score * uncertainty
            ci_upper = expected_gain + z_score * uncertainty
            
            # Estimate computational cost
            computational_cost = self._estimate_computational_cost(state, action)
            
            # Generate explanation
            explanation = self._generate_explanation(state, action, expected_gain, uncertainty)
            
            # Create result
            result = VOIResult(
                action=action,
                expected_information_gain=expected_gain,
                uncertainty=uncertainty,
                confidence_interval=(ci_lower, ci_upper),
                computational_cost=computational_cost,
                explanation=explanation,
                metadata={
                    "domain": state.domain.value,
                    "computation_time_ms": (time.time() - start_time) * 1000,
                    "state_depth": state.current_depth,
                    "available_actions": len(state.available_actions)
                }
            )
            
            logger.debug(f"VOI computed for {state.domain.value}:{action} = "
                       f"{expected_gain:.3f} ± {uncertainty:.3f}")
            
            return result
            
        except Exception as e:
            with self._lock:
                self.telemetry["errors"] += 1
            logger.error(f"Error computing VOI: {e}")
            raise
    
    def update_from_experience(self, state: VOIState, action: str, 
                             actual_gain: float) -> None:
        """Update VOI models based on actual experience"""
        try:
            with self._lock:
                self.telemetry["updates"] += 1
            
            predictor = self.predictors.get(state.domain)
            if predictor:
                predictor.update_from_experience(state, action, actual_gain)
                logger.debug(f"Updated {state.domain.value} predictor with gain={actual_gain:.3f}")
                
        except Exception as e:
            with self._lock:
                self.telemetry["errors"] += 1
            logger.error(f"Error updating from experience: {e}")
    
    def rank_actions(self, state: VOIState, 
                    actions: List[str]) -> List[Tuple[str, VOIResult]]:
        """Rank actions by expected VOI"""
        action_vois = []
        for action in actions:
            try:
                voi_result = self.compute_voi(state, action)
                action_vois.append((action, voi_result))
            except Exception as e:
                logger.warning(f"Failed to compute VOI for action {action}: {e}")
        
        # Sort by expected information gain (descending)
        action_vois.sort(key=lambda x: x[1].expected_information_gain, reverse=True)
        return action_vois
    
    def _estimate_computational_cost(self, state: VOIState, action: str) -> float:
        """Estimate computational cost of an action"""
        # Base cost factors
        base_cost = 1.0
        
        # Cost increases with depth and complexity
        depth_cost = state.current_depth * 0.1
        context_cost = len(str(state.context)) / 1000.0  # Rough complexity measure
        
        # Domain-specific cost adjustments
        domain_factor = self.parameters[state.domain].computational_cost_factor
        
        return (base_cost + depth_cost + context_cost) * domain_factor
    
    def _generate_explanation(self, state: VOIState, action: str,
                           expected_gain: float, uncertainty: float) -> str:
        """Generate human-readable explanation for VOI decision"""
        domain_name = state.domain.value.upper()
        
        if expected_gain > 0.7:
            gain_desc = "high"
        elif expected_gain > 0.3:
            gain_desc = "moderate"
        else:
            gain_desc = "low"
        
        if uncertainty < 0.2:
            conf_desc = "high confidence"
        elif uncertainty < 0.5:
            conf_desc = "moderate confidence"  
        else:
            conf_desc = "low confidence"
        
        return (f"{domain_name} action '{action}' has {gain_desc} expected information gain "
               f"({expected_gain:.3f}) with {conf_desc} (±{uncertainty:.3f})")
    
    def get_telemetry(self) -> Dict[str, Any]:
        """Get system telemetry data"""
        with self._lock:
            return self.telemetry.copy()
    
    def save_configuration(self, config_path: Path) -> None:
        """Save current configuration to file"""
        config = {
            "parameters": {
                domain.value: {
                    "mu": params.mu, "sigma": params.sigma, "alpha": params.alpha,
                    "beta": params.beta, "gamma": params.gamma,
                    "complexity_scale": params.complexity_scale,
                    "depth_penalty": params.depth_penalty,
                    "novelty_bonus": params.novelty_bonus,
                    "success_rate_baseline": params.success_rate_baseline,
                    "avg_solution_steps": params.avg_solution_steps,
                    "computational_cost_factor": params.computational_cost_factor
                }
                for domain, params in self.parameters.items()
            },
            "telemetry": self.get_telemetry()
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Configuration saved to {config_path}")
    
    def load_configuration(self, config_path: Path) -> None:
        """Load configuration from file"""
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Load parameters
        for domain_str, params_dict in config.get("parameters", {}).items():
            domain = Domain(domain_str)
            self.parameters[domain] = VOIParameters(**params_dict)
        
        # Load telemetry
        if "telemetry" in config:
            self.telemetry.update(config["telemetry"])
        
        logger.info(f"Configuration loaded from {config_path}")

# Global unified VOI system instance
_voi_system: Optional[UnifiedVOISystem] = None
_system_lock = threading.Lock()

def get_voi_system() -> UnifiedVOISystem:
    """Get global VOI system instance (singleton pattern)"""
    global _voi_system
    with _system_lock:
        if _voi_system is None:
            _voi_system = UnifiedVOISystem()
        return _voi_system

def compute_unified_voi(domain: Domain, context: Dict[str, Any], 
                       action: str, **kwargs) -> VOIResult:
    """Convenience function for computing VOI"""
    state = VOIState(
        domain=domain,
        context=context,
        current_depth=kwargs.get("depth", 0),
        history=kwargs.get("history", []),
        available_actions=kwargs.get("available_actions", [action]),
        constraints=kwargs.get("constraints", {})
    )
    
    voi_system = get_voi_system()
    return voi_system.compute_voi(state, action)

# Example usage and testing
if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create VOI system
    voi_system = UnifiedVOISystem()
    
    # Test ARC domain
    arc_context = {
        "grid_size": 3,
        "num_colors": 4, 
        "pattern_confidence": 0.7,
        "has_symmetry": True,
        "transformation_complexity": 0.8
    }
    
    arc_state = VOIState(
        domain=Domain.ARC,
        context=arc_context,
        current_depth=2,
        available_actions=["rotate", "translate", "reflect", "color_map"]
    )
    
    # Compute VOI for different actions
    for action in arc_state.available_actions:
        result = voi_system.compute_voi(arc_state, action)
        print(f"ARC {action}: VOI={result.expected_information_gain:.3f} ± {result.uncertainty:.3f}")
    
    # Test proof domain
    proof_context = {
        "proof_completion": 0.3,
        "num_assumptions": 5,
        "subgoals": 3,
        "formula_size": 25
    }
    
    proof_state = VOIState(
        domain=Domain.PROOF,
        context=proof_context,
        current_depth=1,
        available_actions=["intro", "elim", "rewrite", "cases", "induct"]
    )
    
    for action in proof_state.available_actions:
        result = voi_system.compute_voi(proof_state, action)
        print(f"PROOF {action}: VOI={result.expected_information_gain:.3f} ± {result.uncertainty:.3f}")
    
    # Print telemetry
    print("\nSystem Telemetry:")
    print(voi_system.get_telemetry())