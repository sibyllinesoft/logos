#!/usr/bin/env python3
"""
Floor Context Manager for LRM V5 - Persisted Belief System
Manages belief persistence across puzzles within floors while resetting between floors.
"""

import json
import logging
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class LatentType(Enum):
    """Types of latent variables supported."""
    REAL = "real"
    CATEGORICAL = "categorical"
    COMBO = "combo"


@dataclass
class FloorState:
    """Represents the current state of a floor including latent belief."""
    floor_id: str
    template: str
    latent_type: LatentType
    latent_name: str
    z_posterior: Dict[str, Any]
    current_puzzle_idx: int
    total_puzzles: int
    floor_budget: Dict[str, float]
    budget_used: Dict[str, float]
    locked_epistemics: bool = False  # True when entropy(z) < threshold


class BeliefUpdater:
    """Handles Bayesian updates for latent variable beliefs."""
    
    def __init__(self, entropy_threshold: float = 0.1):
        """Initialize with entropy threshold for locking epistemics."""
        self.entropy_threshold = entropy_threshold
    
    def update_real_belief(self, prior_belief: Dict[str, Any], observation: Any) -> Dict[str, Any]:
        """Update belief for real-valued latent using Normal-Inverse-Gamma."""
        # Simulate Student-t update (conservative)
        current_mu = prior_belief.get('mu', 1.0)
        current_sigma2 = prior_belief.get('sigma2', 0.25)
        
        # Simple update rule (in practice would use full conjugate update)
        if isinstance(observation, (int, float)):
            # Evidence pointing toward observed value
            new_mu = 0.7 * current_mu + 0.3 * observation
            new_sigma2 = current_sigma2 * 0.5  # Reduce uncertainty
        else:
            # No direct observation, slight confidence reduction
            new_mu = current_mu
            new_sigma2 = current_sigma2 * 1.05
        
        new_entropy = 0.5 * np.log(2 * np.pi * np.e * new_sigma2)
        
        return {
            "type": "real",
            "summary": {"mu": new_mu, "sigma2": new_sigma2},
            "entropy": new_entropy
        }
    
    def update_categorical_belief(self, prior_belief: Dict[str, Any], observation: Any) -> Dict[str, Any]:
        """Update belief for categorical latent using Dirichlet."""
        current_probs = prior_belief.get('probs', [0.5, 0.5])
        
        # Simple Dirichlet-like update
        if observation in ["A", "B"]:
            # Strong evidence for specific category
            if observation == "A":
                new_probs = [0.85, 0.15]
            else:
                new_probs = [0.15, 0.85]
        elif isinstance(observation, str) and "ban-" in observation:
            # Evidence about blocks ban rule
            if "heavy" in observation:
                new_probs = [0.80, 0.20]
            else:
                new_probs = [0.20, 0.80]
        else:
            # Ambiguous evidence, slight flattening
            new_probs = [p * 0.95 + 0.025 for p in current_probs]
            # Normalize
            total = sum(new_probs)
            new_probs = [p / total for p in new_probs]
        
        # Calculate entropy: -sum(p * log(p))
        entropy = -sum(p * np.log(p + 1e-10) for p in new_probs if p > 0)
        
        return {
            "type": "categorical",
            "summary": {"probs": new_probs},
            "entropy": entropy
        }
    
    def update_combo_belief(self, prior_belief: Dict[str, Any], observation: Any, target_latent: str) -> Dict[str, Any]:
        """Update belief for combo latent (pair of real + categorical)."""
        # For combo, we maintain separate beliefs and update the relevant one
        real_belief = prior_belief.get('real', {"mu": 1.0, "sigma2": 0.25})
        categorical_belief = prior_belief.get('categorical', {"probs": [0.5, 0.5]})
        
        if target_latent == "numeric":
            real_belief = self.update_real_belief(
                {"mu": real_belief["mu"], "sigma2": real_belief["sigma2"]}, 
                observation
            )["summary"]
        elif target_latent == "symbolic":
            categorical_belief = self.update_categorical_belief(
                {"probs": categorical_belief["probs"]}, 
                observation
            )["summary"]
        
        # Combined entropy (approximate)
        real_entropy = 0.5 * np.log(2 * np.pi * np.e * real_belief["sigma2"])
        cat_entropy = -sum(p * np.log(p + 1e-10) for p in categorical_belief["probs"] if p > 0)
        combined_entropy = real_entropy + cat_entropy
        
        return {
            "type": "combo",
            "summary": {"real": real_belief, "categorical": categorical_belief},
            "entropy": combined_entropy
        }
    
    def should_lock_epistemics(self, z_posterior: Dict[str, Any]) -> bool:
        """Determine if epistemics should be locked based on entropy threshold."""
        entropy = z_posterior.get('entropy', 1.0)
        return entropy < self.entropy_threshold


class FloorContextManager:
    """Manages floor context and belief persistence for V5 evaluation."""
    
    def __init__(self, entropy_threshold: float = 0.1):
        """Initialize floor context manager."""
        self.current_floor: Optional[FloorState] = None
        self.belief_updater = BeliefUpdater(entropy_threshold)
        self.floor_history: Dict[str, Dict[str, Any]] = {}  # For debugging/analysis
        
        logger.info(f"Initialized FloorContextManager with entropy_threshold={entropy_threshold}")
    
    def start_new_floor(self, floor_data: Dict[str, Any]) -> FloorState:
        """Initialize a new floor with fresh latent belief."""
        floor_id = floor_data['floor_id']
        template = floor_data['template']
        latent_info = floor_data['latent']
        budget = floor_data['budget']
        puzzles_count = len(floor_data['puzzles'])
        
        # Determine latent type
        latent_type_str = latent_info['type']
        if latent_type_str == "real":
            latent_type = LatentType.REAL
        elif latent_type_str == "categorical":
            latent_type = LatentType.CATEGORICAL
        elif latent_type_str == "combo":
            latent_type = LatentType.COMBO
        else:
            raise ValueError(f"Unknown latent type: {latent_type_str}")
        
        # Initialize prior belief
        z_posterior = self._initialize_prior_belief(latent_info)
        
        # Create floor state
        self.current_floor = FloorState(
            floor_id=floor_id,
            template=template,
            latent_type=latent_type,
            latent_name=latent_info['name'],
            z_posterior=z_posterior,
            current_puzzle_idx=0,
            total_puzzles=puzzles_count,
            floor_budget=budget.copy(),
            budget_used={"dt_ms": 0.0, "dollars": 0.0}
        )
        
        logger.info(f"Started new floor {floor_id} ({template}) with {puzzles_count} puzzles")
        logger.debug(f"Initial z_posterior entropy: {z_posterior.get('entropy', 'unknown')}")
        
        return self.current_floor
    
    def update_latent_belief(self, observation: Any, target_latent: Optional[str] = None) -> Dict[str, Any]:
        """Update belief about the latent variable z based on epistemic observation."""
        if not self.current_floor:
            raise RuntimeError("No active floor - call start_new_floor() first")
        
        if self.current_floor.locked_epistemics:
            logger.warning(f"Epistemics locked for floor {self.current_floor.floor_id}, ignoring update")
            return self.current_floor.z_posterior
        
        # Perform belief update based on latent type
        if self.current_floor.latent_type == LatentType.REAL:
            new_posterior = self.belief_updater.update_real_belief(
                self.current_floor.z_posterior, observation
            )
        elif self.current_floor.latent_type == LatentType.CATEGORICAL:
            new_posterior = self.belief_updater.update_categorical_belief(
                self.current_floor.z_posterior, observation
            )
        elif self.current_floor.latent_type == LatentType.COMBO:
            new_posterior = self.belief_updater.update_combo_belief(
                self.current_floor.z_posterior, observation, target_latent or "numeric"
            )
        else:
            raise ValueError(f"Unsupported latent type: {self.current_floor.latent_type}")
        
        # Update floor state
        old_entropy = self.current_floor.z_posterior.get('entropy', 1.0)
        self.current_floor.z_posterior = new_posterior
        new_entropy = new_posterior.get('entropy', 1.0)
        
        # Check if we should lock epistemics
        if self.belief_updater.should_lock_epistemics(new_posterior):
            self.current_floor.locked_epistemics = True
            logger.info(f"Locked epistemics for floor {self.current_floor.floor_id} (entropy: {new_entropy:.3f})")
        
        logger.debug(f"Updated z_posterior entropy: {old_entropy:.3f} → {new_entropy:.3f}")
        
        return new_posterior
    
    def advance_to_next_puzzle(self) -> bool:
        """Advance to next puzzle on current floor. Returns True if more puzzles remain."""
        if not self.current_floor:
            raise RuntimeError("No active floor")
        
        self.current_floor.current_puzzle_idx += 1
        
        has_more = self.current_floor.current_puzzle_idx < self.current_floor.total_puzzles
        if not has_more:
            logger.info(f"Completed all puzzles on floor {self.current_floor.floor_id}")
        
        return has_more
    
    def update_budget_usage(self, dt_ms: float, dollars: float) -> bool:
        """Update budget usage and return True if budget allows the action."""
        if not self.current_floor:
            raise RuntimeError("No active floor")
        
        new_dt_used = self.current_floor.budget_used["dt_ms"] + dt_ms
        new_dollar_used = self.current_floor.budget_used["dollars"] + dollars
        
        # Check budget constraints
        if new_dt_used > self.current_floor.floor_budget["dt_ms"]:
            logger.warning(f"Time budget exceeded: {new_dt_used} > {self.current_floor.floor_budget['dt_ms']}")
            return False
        
        if new_dollar_used > self.current_floor.floor_budget["dollars"]:
            logger.warning(f"Dollar budget exceeded: {new_dollar_used} > {self.current_floor.floor_budget['dollars']}")
            return False
        
        # Update usage
        self.current_floor.budget_used["dt_ms"] = new_dt_used
        self.current_floor.budget_used["dollars"] = new_dollar_used
        
        return True
    
    def should_lock_epistemics(self) -> bool:
        """Check if epistemics should be locked based on current posterior."""
        if not self.current_floor:
            return False
        return self.belief_updater.should_lock_epistemics(self.current_floor.z_posterior)
    
    def get_current_state_ir(self) -> str:
        """Generate state IR representation including floor context."""
        if not self.current_floor:
            return "(state (no-floor))"
        
        # Format z_posterior for IR
        z_summary = self.current_floor.z_posterior.get('summary', {})
        if self.current_floor.latent_type == LatentType.REAL:
            z_repr = f"(real mu={z_summary.get('mu', 1.0):.3f} sigma2={z_summary.get('sigma2', 0.25):.3f})"
        elif self.current_floor.latent_type == LatentType.CATEGORICAL:
            probs = z_summary.get('probs', [0.5, 0.5])
            z_repr = f"(categorical probs=[{','.join(f'{p:.3f}' for p in probs)}])"
        else:  # COMBO
            real_part = z_summary.get('real', {})
            cat_part = z_summary.get('categorical', {})
            z_repr = f"(combo real={real_part.get('mu', 1.0):.3f} cat=[{','.join(f'{p:.3f}' for p in cat_part.get('probs', [0.5, 0.5]))}])"
        
        entropy = self.current_floor.z_posterior.get('entropy', 1.0)
        locked = "locked" if self.current_floor.locked_epistemics else "active"
        
        state_ir = (f"(state (floor {self.current_floor.floor_id}) "
                   f"(template {self.current_floor.template}) "
                   f"(puzzle {self.current_floor.current_puzzle_idx}/{self.current_floor.total_puzzles}) "
                   f"(z_posterior {z_repr} entropy={entropy:.3f} {locked}) "
                   f"(budget_used dt_ms={self.current_floor.budget_used['dt_ms']:.1f} dollars={self.current_floor.budget_used['dollars']:.4f}))")
        
        return state_ir
    
    def should_allow_epistemic_action(self) -> bool:
        """Determine if epistemic actions targeting z should be allowed."""
        if not self.current_floor:
            return True  # No floor context, allow normally
        
        return not self.current_floor.locked_epistemics
    
    def get_floor_metrics(self) -> Dict[str, Any]:
        """Get metrics for the current floor."""
        if not self.current_floor:
            return {}
        
        return {
            "floor_id": self.current_floor.floor_id,
            "template": self.current_floor.template,
            "current_puzzle": self.current_floor.current_puzzle_idx,
            "total_puzzles": self.current_floor.total_puzzles,
            "z_entropy": self.current_floor.z_posterior.get('entropy', 1.0),
            "epistemics_locked": self.current_floor.locked_epistemics,
            "budget_used_ms": self.current_floor.budget_used["dt_ms"],
            "budget_used_dollars": self.current_floor.budget_used["dollars"],
            "budget_remaining_ms": self.current_floor.floor_budget["dt_ms"] - self.current_floor.budget_used["dt_ms"],
            "budget_remaining_dollars": self.current_floor.floor_budget["dollars"] - self.current_floor.budget_used["dollars"]
        }
    
    def finalize_floor(self) -> Dict[str, Any]:
        """Finalize current floor and return summary metrics."""
        if not self.current_floor:
            return {}
        
        floor_summary = {
            "floor_id": self.current_floor.floor_id,
            "template": self.current_floor.template,
            "puzzles_completed": self.current_floor.current_puzzle_idx,
            "total_puzzles": self.current_floor.total_puzzles,
            "final_z_entropy": self.current_floor.z_posterior.get('entropy', 1.0),
            "epistemics_locked": self.current_floor.locked_epistemics,
            "total_budget_used": self.current_floor.budget_used.copy(),
            "budget_efficiency": {
                "dt_ms_per_puzzle": self.current_floor.budget_used["dt_ms"] / max(self.current_floor.current_puzzle_idx, 1),
                "dollars_per_puzzle": self.current_floor.budget_used["dollars"] / max(self.current_floor.current_puzzle_idx, 1)
            }
        }
        
        # Store in history
        self.floor_history[self.current_floor.floor_id] = floor_summary
        
        logger.info(f"Finalized floor {self.current_floor.floor_id}: "
                   f"{floor_summary['puzzles_completed']}/{floor_summary['total_puzzles']} puzzles, "
                   f"final entropy {floor_summary['final_z_entropy']:.3f}")
        
        # Reset current floor
        self.current_floor = None
        
        return floor_summary
    
    def _initialize_prior_belief(self, latent_info: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize prior belief for latent variable."""
        prior_spec = latent_info['prior']
        
        if latent_info['type'] == "real":
            # Normal-Inverse-Gamma prior
            params = prior_spec.get('params', {})
            mean = params.get('mean', 1.0)
            var = params.get('var', 0.25)
            entropy = 0.5 * np.log(2 * np.pi * np.e * var)
            
            return {
                "type": "real",
                "summary": {"mu": mean, "sigma2": var},
                "entropy": entropy
            }
            
        elif latent_info['type'] == "categorical":
            # Dirichlet prior
            params = prior_spec.get('params', {})
            alpha = params.get('alpha', [1.0, 1.0])
            # Uniform prior
            probs = [a / sum(alpha) for a in alpha]
            entropy = -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
            
            return {
                "type": "categorical", 
                "summary": {"probs": probs},
                "entropy": entropy
            }
            
        elif latent_info['type'] == "combo":
            # Combo of real + categorical
            real_entropy = 0.5 * np.log(2 * np.pi * np.e * 0.25)  # Default variance
            cat_entropy = np.log(2)  # Uniform over 2 categories
            
            return {
                "type": "combo",
                "summary": {
                    "real": {"mu": 1.0, "sigma2": 0.25},
                    "categorical": {"probs": [0.5, 0.5]}
                },
                "entropy": real_entropy + cat_entropy
            }
            
        else:
            raise ValueError(f"Unknown latent type: {latent_info['type']}")