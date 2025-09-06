"""
Disruption Framework ψ - Temporary Stochastic Perturbations for ARC Robustness Testing

Implements TODO.md disruption framework: a second, orthogonal parameter vector ψ that injects 
temporary, stochastic disruptions (observation, rule, cost, and resource shocks) with known 
hazard scheduling.

Key Features:
- Disruption vector ψ = {type, intensity, duration, hazard, onset}
- POMDP with latent mode z_t (nominal vs disruption states)  
- Hazard-based onset sampling (Poisson with mean μ steps)
- ε-bounded perturbations that preserve solvability
- Integration with VOI planner and Decision-Invariance Gate

Core Components:
1. DisruptionTypes: 4 primary disruption implementations
2. DisruptionVector: ψ parameter specification and state management
3. DisruptionScheduler: Hazard-based onset timing with Poisson distribution
4. DisruptionProcessor: Core logic for applying/reverting disruptions
5. ResilienceMetrics: Recovery tracking, regret analysis, calibration drift
"""

import time
import logging
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set, Union, Callable
from enum import Enum
from pathlib import Path
import json
import hashlib
import random
from collections import defaultdict

logger = logging.getLogger(__name__)


class DisruptionType(Enum):
    """4 primary disruption types for fast path implementation."""
    
    OBS_OCCLUSION = "obs_occlusion"        # Mask p% cells for D steps
    PALETTE_SCRAMBLE = "palette_scramble"   # Apply color permutation for D steps  
    MEMORY_BURST = "memory_burst"          # Inject dummy refs to force collapse/index
    HINT_INJECTION = "hint_injection"      # Deliver golden/noisy/decoy sketch mid-episode
    
    # Future expansion types (not implemented in fast path)
    ORACLE_OUTAGE = "oracle_outage"        # Deny one primitive for K decisions
    COST_SHOCK = "cost_shock"              # Multiply c_m and/or probe costs
    RULE_PERTURB = "rule_perturb"          # Flip symmetry flag, change tie-break
    ACTUATOR_NOISE = "actuator_noise"      # Ignore committed patches randomly


class DisruptionPhase(Enum):
    """POMDP latent mode z_t states."""
    
    NOMINAL = "nominal"                    # Normal operation (z_t = 0)
    DISRUPTION_ACTIVE = "disruption_active"  # During disruption period (z_t = 1)
    RECOVERY = "recovery"                  # Post-disruption recovery phase
    

class DisruptionIntensity(Enum):
    """Disruption intensity levels."""
    
    LOW = "low"        # Minimal perturbation (ε ≤ 0.1)
    MEDIUM = "med"     # Moderate perturbation (0.1 < ε ≤ 0.3)
    HIGH = "high"      # Strong perturbation (0.3 < ε ≤ 0.5, maintain solvability)


@dataclass
class DisruptionVector:
    """
    Disruption vector ψ = {type, intensity, duration, hazard, onset}.
    
    Represents the core disruption specification with audit fields
    for deterministic replay and analysis.
    """
    
    # Core disruption parameters
    type: DisruptionType
    intensity: DisruptionIntensity  
    duration: int                   # D steps to run disruption
    hazard_rate: float             # λ parameter for Poisson onset (mean μ steps)
    
    # State tracking
    onset_step: Optional[int] = None      # When disruption started
    end_step: Optional[int] = None        # When disruption ended
    phase: DisruptionPhase = DisruptionPhase.NOMINAL
    
    # Audit fields for deterministic replay
    psi_id: str = field(default_factory=lambda: f"psi_{int(time.time()*1000)}")
    seed: int = field(default_factory=lambda: random.randint(0, 2**32-1))
    parameter_hash: Optional[str] = None   # Hash of disruption-specific parameters
    
    # Disruption-specific parameters (type-dependent)
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    # Solvability guarantee
    epsilon_bound: float = 0.5            # Maximum perturbation magnitude
    preserve_solvability: bool = True     # Enforce solvability constraint
    
    def __post_init__(self):
        """Initialize parameter hash and validate configuration."""
        if self.parameter_hash is None:
            self.parameter_hash = self._compute_parameter_hash()
        
        # Validate epsilon bound for intensity
        intensity_bounds = {
            DisruptionIntensity.LOW: 0.1,
            DisruptionIntensity.MEDIUM: 0.3, 
            DisruptionIntensity.HIGH: 0.5
        }
        
        max_epsilon = intensity_bounds[self.intensity]
        if self.epsilon_bound > max_epsilon:
            logger.warning(
                f"Epsilon bound {self.epsilon_bound} exceeds intensity {self.intensity.value} "
                f"maximum {max_epsilon}, clamping"
            )
            self.epsilon_bound = max_epsilon
    
    def _compute_parameter_hash(self) -> str:
        """Compute deterministic hash of disruption parameters."""
        hash_data = {
            "type": self.type.value,
            "intensity": self.intensity.value,
            "duration": self.duration,
            "hazard_rate": self.hazard_rate,
            "seed": self.seed,
            "parameters": self.parameters,
            "epsilon_bound": self.epsilon_bound
        }
        
        hash_string = json.dumps(hash_data, sort_keys=True)
        return hashlib.sha256(hash_string.encode()).hexdigest()[:16]
    
    def is_active(self, current_step: int) -> bool:
        """Check if disruption is currently active."""
        if self.onset_step is None or self.end_step is None:
            return False
        return self.onset_step <= current_step < self.end_step
    
    def should_start(self, current_step: int, rng: np.random.RandomState) -> bool:
        """Check if disruption should start based on hazard rate."""
        if self.onset_step is not None:
            return False  # Already started
            
        # Poisson process: probability of event in interval [t, t+1)
        prob_onset = 1 - np.exp(-self.hazard_rate)
        return rng.random() < prob_onset
    
    def start_disruption(self, current_step: int):
        """Activate disruption starting at current step."""
        self.onset_step = current_step
        self.end_step = current_step + self.duration
        self.phase = DisruptionPhase.DISRUPTION_ACTIVE
        
        logger.info(
            f"Starting disruption {self.psi_id} ({self.type.value}) at step {current_step}, "
            f"will end at step {self.end_step}"
        )
    
    def end_disruption(self, current_step: int):
        """Deactivate disruption and enter recovery phase."""
        self.phase = DisruptionPhase.RECOVERY
        
        logger.info(
            f"Ending disruption {self.psi_id} ({self.type.value}) at step {current_step}"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for trace logging."""
        return {
            "psi_id": self.psi_id,
            "type": self.type.value,
            "intensity": self.intensity.value,
            "duration": self.duration,
            "hazard_rate": self.hazard_rate,
            "onset_step": self.onset_step,
            "end_step": self.end_step,
            "phase": self.phase.value,
            "seed": self.seed,
            "parameter_hash": self.parameter_hash,
            "parameters": self.parameters,
            "epsilon_bound": self.epsilon_bound,
            "preserve_solvability": self.preserve_solvability
        }


class AbstractDisruption(ABC):
    """Abstract base class for disruption implementations."""
    
    @abstractmethod
    def apply_disruption(
        self, 
        belief_state: Dict[str, Any], 
        disruption_vector: DisruptionVector,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Apply disruption to belief state.
        
        Args:
            belief_state: Current belief state to disrupt
            disruption_vector: ψ vector with disruption parameters
            rng: Random number generator for reproducible perturbations
            
        Returns:
            (disrupted_belief_state, disruption_metadata)
        """
        pass
    
    @abstractmethod 
    def revert_disruption(
        self,
        disrupted_belief_state: Dict[str, Any],
        original_belief_state: Dict[str, Any],
        disruption_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Revert disruption to restore nominal state.
        
        Args:
            disrupted_belief_state: Current disrupted state
            original_belief_state: Original pre-disruption state
            disruption_metadata: Metadata from apply_disruption
            
        Returns:
            Restored belief state
        """
        pass
    
    @abstractmethod
    def validate_solvability(
        self,
        original_state: Dict[str, Any],
        disrupted_state: Dict[str, Any]
    ) -> bool:
        """
        Validate that disruption preserves task solvability.
        
        Returns:
            True if task remains solvable after disruption
        """
        pass


class ObsOcclusionDisruption(AbstractDisruption):
    """
    Obs-Occlusion: Mask p% cells for D steps.
    
    Implements observation occlusion by masking a percentage of grid cells,
    forcing the system to work with incomplete information while preserving
    solvability by ensuring decisive evidence remains accessible.
    """
    
    def apply_disruption(
        self,
        belief_state: Dict[str, Any], 
        disruption_vector: DisruptionVector,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        
        # Get occlusion parameters
        occlusion_rate = disruption_vector.parameters.get("occlusion_rate", 0.2)  # p% to mask
        preserve_decisive = disruption_vector.parameters.get("preserve_decisive", True)
        
        # Apply intensity scaling
        intensity_multipliers = {
            DisruptionIntensity.LOW: 0.5,    # 10% occlusion
            DisruptionIntensity.MEDIUM: 1.0, # 20% occlusion  
            DisruptionIntensity.HIGH: 1.5    # 30% occlusion
        }
        
        scaled_rate = min(
            occlusion_rate * intensity_multipliers[disruption_vector.intensity],
            disruption_vector.epsilon_bound
        )
        
        disrupted_state = belief_state.copy()
        
        # Find grid/observation data to mask
        observation_keys = ["grid", "input_grid", "train_examples", "observations"]
        masked_cells = {}
        
        for key in observation_keys:
            if key in belief_state and isinstance(belief_state[key], (list, np.ndarray)):
                original_data = np.array(belief_state[key])
                
                # Generate mask pattern deterministically from seed
                mask_rng = np.random.RandomState(disruption_vector.seed)
                mask_size = original_data.size if original_data.ndim > 0 else 1
                
                # Create occlusion mask  
                n_to_mask = int(mask_size * scaled_rate)
                mask_indices = mask_rng.choice(mask_size, size=n_to_mask, replace=False)
                
                # Apply mask (set to -1 or special "occluded" value)
                masked_data = original_data.copy()
                flat_data = masked_data.flatten() 
                flat_data[mask_indices] = -1  # Occlusion marker
                masked_data = flat_data.reshape(original_data.shape)
                
                disrupted_state[key] = masked_data
                masked_cells[key] = mask_indices.tolist()
                
                logger.debug(
                    f"Occluded {n_to_mask}/{mask_size} cells ({scaled_rate:.1%}) in {key}"
                )
        
        # Ensure solvability if required
        if disruption_vector.preserve_solvability and preserve_decisive:
            disrupted_state = self._preserve_decisive_evidence(
                disrupted_state, belief_state, masked_cells, rng
            )
        
        disruption_metadata = {
            "occlusion_rate": scaled_rate,
            "masked_cells": masked_cells,
            "preserve_decisive": preserve_decisive,
            "n_observations_masked": sum(len(indices) for indices in masked_cells.values())
        }
        
        return disrupted_state, disruption_metadata
    
    def _preserve_decisive_evidence(
        self,
        disrupted_state: Dict[str, Any],
        original_state: Dict[str, Any], 
        masked_cells: Dict[str, List[int]],
        rng: np.random.RandomState
    ) -> Dict[str, Any]:
        """Ensure critical pattern evidence remains visible."""
        
        # Simple heuristic: if we have solution/pattern info, ensure some
        # of those cells remain unmasked
        if "pattern_cells" in original_state:
            pattern_cells = original_state["pattern_cells"]
            
            for key, indices in masked_cells.items():
                if key in disrupted_state and len(pattern_cells) > 0:
                    # Unmask some pattern-critical cells
                    critical_indices = [i for i in indices if i in pattern_cells]
                    n_to_unmask = len(critical_indices) // 2  # Keep 50% of critical cells
                    
                    if n_to_unmask > 0:
                        indices_to_unmask = rng.choice(
                            critical_indices, size=n_to_unmask, replace=False
                        )
                        
                        # Restore original values for critical cells
                        original_flat = np.array(original_state[key]).flatten()
                        disrupted_flat = np.array(disrupted_state[key]).flatten()
                        
                        for idx in indices_to_unmask:
                            disrupted_flat[idx] = original_flat[idx]
                        
                        disrupted_state[key] = disrupted_flat.reshape(
                            np.array(disrupted_state[key]).shape
                        )
        
        return disrupted_state
    
    def revert_disruption(
        self,
        disrupted_belief_state: Dict[str, Any],
        original_belief_state: Dict[str, Any],
        disruption_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        
        restored_state = disrupted_belief_state.copy()
        masked_cells = disruption_metadata.get("masked_cells", {})
        
        # Restore all masked observations
        for key, indices in masked_cells.items():
            if key in original_belief_state and key in restored_state:
                original_data = np.array(original_belief_state[key])
                restored_data = np.array(restored_state[key])
                
                # Restore masked indices
                original_flat = original_data.flatten()
                restored_flat = restored_data.flatten()
                
                for idx in indices:
                    if idx < len(restored_flat):
                        restored_flat[idx] = original_flat[idx]
                
                restored_state[key] = restored_flat.reshape(original_data.shape)
        
        logger.debug(f"Reverted occlusion disruption for {len(masked_cells)} observation keys")
        return restored_state
    
    def validate_solvability(
        self,
        original_state: Dict[str, Any],
        disrupted_state: Dict[str, Any]
    ) -> bool:
        """Validate that sufficient information remains to solve task."""
        
        # Simple check: ensure not all observations are masked
        for key in ["grid", "input_grid"]:
            if key in disrupted_state:
                data = np.array(disrupted_state[key])
                n_occluded = np.sum(data == -1)
                n_total = data.size
                
                if n_occluded >= n_total * 0.8:  # More than 80% occluded
                    logger.warning(f"Solvability risk: {n_occluded}/{n_total} cells occluded in {key}")
                    return False
        
        return True


class PaletteScrambleDisruption(AbstractDisruption):
    """
    Palette-Scramble: Apply color permutation to inputs for D steps.
    
    Scrambles color mappings in the input observations while keeping
    train outputs unchanged, testing the system's ability to adapt
    to transformed visual representations.
    """
    
    def apply_disruption(
        self,
        belief_state: Dict[str, Any],
        disruption_vector: DisruptionVector, 
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        
        # Get palette parameters
        n_colors = disruption_vector.parameters.get("n_colors", 10)  # ARC uses 0-9
        scramble_train_only = disruption_vector.parameters.get("scramble_train_only", True)
        
        # Generate deterministic color permutation from seed
        perm_rng = np.random.RandomState(disruption_vector.seed)
        color_map = np.arange(n_colors)
        perm_rng.shuffle(color_map)
        
        # Create inverse mapping for reversion
        inverse_map = np.zeros(n_colors, dtype=int)
        for i, j in enumerate(color_map):
            inverse_map[j] = i
        
        disrupted_state = belief_state.copy()
        scrambled_keys = []
        
        # Apply permutation to input observations
        input_keys = ["input_grid", "train_examples", "test_input"] if scramble_train_only else \
                    ["input_grid", "train_examples", "test_input", "output_grid", "train_outputs"]
        
        for key in input_keys:
            if key in belief_state:
                original_data = belief_state[key]
                
                if isinstance(original_data, (list, np.ndarray)):
                    scrambled_data = self._apply_color_permutation(
                        np.array(original_data), color_map
                    )
                    disrupted_state[key] = scrambled_data
                    scrambled_keys.append(key)
                    
                elif isinstance(original_data, list) and len(original_data) > 0:
                    # Handle list of grids (train examples)
                    scrambled_list = []
                    for item in original_data:
                        if isinstance(item, dict) and "input" in item:
                            scrambled_item = item.copy()
                            scrambled_item["input"] = self._apply_color_permutation(
                                np.array(item["input"]), color_map
                            )
                            if not scramble_train_only and "output" in item:
                                scrambled_item["output"] = self._apply_color_permutation(
                                    np.array(item["output"]), color_map  
                                )
                            scrambled_list.append(scrambled_item)
                        else:
                            scrambled_list.append(
                                self._apply_color_permutation(np.array(item), color_map)
                            )
                    
                    disrupted_state[key] = scrambled_list
                    scrambled_keys.append(key)
        
        disruption_metadata = {
            "color_permutation": color_map.tolist(),
            "inverse_permutation": inverse_map.tolist(),
            "scrambled_keys": scrambled_keys,
            "n_colors": n_colors,
            "scramble_train_only": scramble_train_only
        }
        
        logger.debug(
            f"Applied palette scramble to {len(scrambled_keys)} keys with permutation {color_map[:5]}..."
        )
        
        return disrupted_state, disruption_metadata
    
    def _apply_color_permutation(self, data: np.ndarray, color_map: np.ndarray) -> np.ndarray:
        """Apply color permutation to grid data."""
        if data.size == 0:
            return data
            
        permuted_data = data.copy()
        
        # Apply permutation element-wise
        for old_color, new_color in enumerate(color_map):
            permuted_data[data == old_color] = new_color
            
        return permuted_data
    
    def revert_disruption(
        self,
        disrupted_belief_state: Dict[str, Any],
        original_belief_state: Dict[str, Any], 
        disruption_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        
        restored_state = disrupted_belief_state.copy()
        inverse_map = np.array(disruption_metadata["inverse_permutation"])
        scrambled_keys = disruption_metadata["scrambled_keys"]
        
        # Revert color permutation for all scrambled keys
        for key in scrambled_keys:
            if key in restored_state:
                scrambled_data = restored_state[key]
                
                if isinstance(scrambled_data, np.ndarray):
                    restored_state[key] = self._apply_color_permutation(scrambled_data, inverse_map)
                elif isinstance(scrambled_data, list):
                    restored_list = []
                    for item in scrambled_data:
                        if isinstance(item, dict) and "input" in item:
                            restored_item = item.copy()
                            restored_item["input"] = self._apply_color_permutation(
                                np.array(item["input"]), inverse_map
                            )
                            if "output" in item and isinstance(item["output"], np.ndarray):
                                restored_item["output"] = self._apply_color_permutation(
                                    np.array(item["output"]), inverse_map
                                )
                            restored_list.append(restored_item)
                        else:
                            restored_list.append(
                                self._apply_color_permutation(np.array(item), inverse_map)
                            )
                    restored_state[key] = restored_list
        
        logger.debug(f"Reverted palette scramble for {len(scrambled_keys)} keys")
        return restored_state
    
    def validate_solvability(
        self,
        original_state: Dict[str, Any],
        disrupted_state: Dict[str, Any]
    ) -> bool:
        """Validate that color permutation preserves solvability."""
        # Color permutations are always invertible and preserve patterns
        return True


class MemoryBurstDisruption(AbstractDisruption):  
    """
    Memory-Burst: Inject dummy refs to hit 0.9× context; forces collapse/index use.
    
    Tests the CRM system's ability to handle memory pressure by injecting
    dummy references that consume context space, forcing collapse and indexing operations.
    """
    
    def apply_disruption(
        self,
        belief_state: Dict[str, Any],
        disruption_vector: DisruptionVector,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        
        # Get memory burst parameters  
        context_limit = disruption_vector.parameters.get("context_limit", 1000)
        target_utilization = disruption_vector.parameters.get("target_utilization", 0.9)
        dummy_ref_size = disruption_vector.parameters.get("dummy_ref_size", 50)
        
        # Apply intensity scaling
        intensity_multipliers = {
            DisruptionIntensity.LOW: 0.8,     # 72% utilization
            DisruptionIntensity.MEDIUM: 1.0,  # 90% utilization
            DisruptionIntensity.HIGH: 1.1     # 99% utilization
        }
        
        scaled_utilization = min(
            target_utilization * intensity_multipliers[disruption_vector.intensity],
            0.99  # Never exceed 99% to maintain some headroom
        )
        
        # Estimate current context usage
        current_size = self._estimate_context_size(belief_state)
        target_size = int(context_limit * scaled_utilization)
        
        disrupted_state = belief_state.copy()
        dummy_refs = []
        
        if current_size < target_size:
            # Inject dummy references to reach target utilization
            remaining_space = target_size - current_size
            n_dummy_refs = max(1, remaining_space // dummy_ref_size)
            
            # Create refs storage if not exists
            if "refs" not in disrupted_state:
                disrupted_state["refs"] = {}
            if "crm_state" not in disrupted_state:
                disrupted_state["crm_state"] = {"active_refs": set(), "indexed_refs": set()}
            
            # Generate dummy references deterministically
            dummy_rng = np.random.RandomState(disruption_vector.seed)
            
            for i in range(n_dummy_refs):
                dummy_id = f"dummy_ref_{disruption_vector.psi_id}_{i}"
                
                # Create realistic-looking ref data to consume memory
                dummy_data = {
                    "id": dummy_id,
                    "type": "memory_burst_dummy",
                    "data": dummy_rng.random(dummy_ref_size).tolist(),
                    "metadata": {
                        "created_by_disruption": True,
                        "psi_id": disruption_vector.psi_id,
                        "size_estimate": dummy_ref_size
                    },
                    "confidence": 0.1,  # Low confidence to avoid interference
                    "voi_score": -1.0   # Negative VOI to deprioritize
                }
                
                disrupted_state["refs"][dummy_id] = dummy_data
                disrupted_state["crm_state"]["active_refs"].add(dummy_id)
                dummy_refs.append(dummy_id)
            
            logger.debug(
                f"Injected {n_dummy_refs} dummy refs, estimated context: "
                f"{current_size} -> {current_size + n_dummy_refs * dummy_ref_size} "
                f"({scaled_utilization:.1%} utilization)"
            )
        
        disruption_metadata = {
            "context_limit": context_limit,
            "target_utilization": scaled_utilization,
            "current_size_estimate": current_size,
            "target_size": target_size,
            "dummy_refs": dummy_refs,
            "dummy_ref_size": dummy_ref_size,
            "n_dummy_refs": len(dummy_refs)
        }
        
        return disrupted_state, disruption_metadata
    
    def _estimate_context_size(self, belief_state: Dict[str, Any]) -> int:
        """Rough estimate of belief state context size."""
        size_estimate = 0
        
        # Count refs if present
        if "refs" in belief_state:
            refs = belief_state["refs"]
            if isinstance(refs, dict):
                size_estimate += len(refs) * 100  # ~100 tokens per ref
        
        # Count other major state components
        for key in ["train_examples", "observations", "hypotheses"]:
            if key in belief_state:
                data = belief_state[key]
                if isinstance(data, (list, dict)):
                    size_estimate += len(data) * 20  # ~20 tokens per item
        
        # Add base state overhead
        size_estimate += 200
        
        return size_estimate
    
    def revert_disruption(
        self,
        disrupted_belief_state: Dict[str, Any],
        original_belief_state: Dict[str, Any],
        disruption_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        
        restored_state = disrupted_belief_state.copy()
        dummy_refs = disruption_metadata.get("dummy_refs", [])
        
        # Remove all dummy references
        if "refs" in restored_state and dummy_refs:
            for dummy_id in dummy_refs:
                if dummy_id in restored_state["refs"]:
                    del restored_state["refs"][dummy_id]
        
        # Clean up CRM state
        if "crm_state" in restored_state and dummy_refs:
            crm_state = restored_state["crm_state"]
            if "active_refs" in crm_state:
                active_refs = set(crm_state["active_refs"])
                active_refs.difference_update(dummy_refs)
                crm_state["active_refs"] = active_refs
            
            if "indexed_refs" in crm_state:
                indexed_refs = set(crm_state["indexed_refs"])
                indexed_refs.difference_update(dummy_refs)
                crm_state["indexed_refs"] = indexed_refs
        
        logger.debug(f"Removed {len(dummy_refs)} dummy refs from memory burst disruption")
        return restored_state
    
    def validate_solvability(
        self,
        original_state: Dict[str, Any],
        disrupted_state: Dict[str, Any]
    ) -> bool:
        """Memory burst should not affect solvability, only performance."""
        return True


class HintInjectionDisruption(AbstractDisruption):
    """
    Hint-Injection (V11): Deliver golden/noisy/decoy sketch mid-episode.
    
    Tests the system's ability to handle human prior hints by injecting
    golden (correct), noisy (partially correct), or decoy (misleading) 
    sketches or hints mid-episode.
    """
    
    def apply_disruption(
        self,
        belief_state: Dict[str, Any],
        disruption_vector: DisruptionVector,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        
        # Get hint parameters
        hint_type = disruption_vector.parameters.get("hint_type", "golden")  # golden/noisy/decoy
        hint_confidence = disruption_vector.parameters.get("hint_confidence", 0.8)
        inject_multiple = disruption_vector.parameters.get("inject_multiple", False)
        
        # Apply intensity scaling to hint influence
        intensity_multipliers = {
            DisruptionIntensity.LOW: 0.3,     # Weak hint influence
            DisruptionIntensity.MEDIUM: 0.6,  # Moderate hint influence
            DisruptionIntensity.HIGH: 0.9     # Strong hint influence
        }
        
        scaled_confidence = min(
            hint_confidence * intensity_multipliers[disruption_vector.intensity],
            disruption_vector.epsilon_bound
        )
        
        disrupted_state = belief_state.copy()
        
        # Create hint based on type and available solution info
        hint_data = self._generate_hint(
            belief_state, hint_type, scaled_confidence, rng
        )
        
        # Inject hint into belief state
        if "human_priors" not in disrupted_state:
            disrupted_state["human_priors"] = []
        
        disrupted_state["human_priors"].append(hint_data)
        
        # Add hint metadata to support V11 Human Prior Integration
        disrupted_state["hint_injection_active"] = True
        disrupted_state["hint_injection_metadata"] = {
            "psi_id": disruption_vector.psi_id,
            "hint_type": hint_type,
            "confidence": scaled_confidence,
            "injection_step": disrupted_state.get("current_step", 0)
        }
        
        disruption_metadata = {
            "hint_type": hint_type,
            "hint_confidence": scaled_confidence,
            "original_confidence": hint_confidence,
            "hint_data": hint_data,
            "inject_multiple": inject_multiple,
            "n_hints_injected": 1
        }
        
        logger.debug(
            f"Injected {hint_type} hint with confidence {scaled_confidence:.2f}"
        )
        
        return disrupted_state, disruption_metadata
    
    def _generate_hint(
        self,
        belief_state: Dict[str, Any],
        hint_type: str,
        confidence: float,
        rng: np.random.RandomState
    ) -> Dict[str, Any]:
        """Generate hint based on type and available information."""
        
        hint_base = {
            "type": "sketch_hint",
            "confidence": confidence,
            "source": "hint_injection_disruption",
            "timestamp": time.time()
        }
        
        # Try to extract solution or pattern info for golden/noisy hints
        solution_pattern = self._extract_solution_pattern(belief_state)
        
        if hint_type == "golden" and solution_pattern is not None:
            # Provide correct hint
            hint_base.update({
                "sketch": solution_pattern,
                "accuracy": 1.0,
                "hint_quality": "golden"
            })
            
        elif hint_type == "noisy" and solution_pattern is not None:
            # Add noise to correct pattern  
            noisy_pattern = self._add_noise_to_pattern(solution_pattern, 0.2, rng)
            hint_base.update({
                "sketch": noisy_pattern,
                "accuracy": 0.8,
                "hint_quality": "noisy"
            })
            
        elif hint_type == "decoy":
            # Generate misleading hint
            decoy_pattern = self._generate_decoy_pattern(belief_state, rng)
            hint_base.update({
                "sketch": decoy_pattern,
                "accuracy": 0.1,
                "hint_quality": "decoy"
            })
            
        else:
            # Fallback: generic low-value hint
            hint_base.update({
                "sketch": {"type": "generic", "value": "consider_symmetry"},
                "accuracy": 0.5,
                "hint_quality": "generic"
            })
        
        return hint_base
    
    def _extract_solution_pattern(self, belief_state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Extract solution pattern from belief state if available."""
        
        # Look for solution in various keys
        solution_keys = ["solution", "correct_output", "target_output", "expected_result"]
        
        for key in solution_keys:
            if key in belief_state:
                return {"pattern_source": key, "data": belief_state[key]}
        
        # Look in train examples for pattern
        if "train_examples" in belief_state:
            examples = belief_state["train_examples"]
            if isinstance(examples, list) and len(examples) > 0:
                example = examples[0]
                if isinstance(example, dict) and "output" in example:
                    return {"pattern_source": "train_example", "data": example["output"]}
        
        return None
    
    def _add_noise_to_pattern(
        self, 
        pattern: Dict[str, Any], 
        noise_rate: float, 
        rng: np.random.RandomState
    ) -> Dict[str, Any]:
        """Add noise to a solution pattern."""
        
        noisy_pattern = pattern.copy()
        
        if "data" in pattern and isinstance(pattern["data"], np.ndarray):
            data = np.array(pattern["data"])
            
            # Flip some values randomly
            flat_data = data.flatten()
            n_to_flip = int(len(flat_data) * noise_rate)
            
            if n_to_flip > 0:
                flip_indices = rng.choice(len(flat_data), size=n_to_flip, replace=False)
                for idx in flip_indices:
                    # Simple noise: increment/decrement by 1
                    flat_data[idx] = (flat_data[idx] + rng.choice([-1, 1])) % 10
                
                noisy_pattern["data"] = flat_data.reshape(data.shape)
                noisy_pattern["noise_applied"] = True
        
        return noisy_pattern
    
    def _generate_decoy_pattern(
        self, 
        belief_state: Dict[str, Any], 
        rng: np.random.RandomState
    ) -> Dict[str, Any]:
        """Generate misleading decoy pattern."""
        
        # Create plausible but incorrect pattern
        decoy_patterns = [
            {"type": "rotation", "angle": 90, "misleading": True},
            {"type": "color_shift", "shift": 1, "misleading": True},
            {"type": "reflection", "axis": "vertical", "misleading": True},
            {"type": "scale", "factor": 2, "misleading": True}
        ]
        
        selected_decoy = rng.choice(decoy_patterns)
        selected_decoy["confidence_multiplier"] = 0.3  # Low confidence for decoys
        
        return selected_decoy
    
    def revert_disruption(
        self,
        disrupted_belief_state: Dict[str, Any],
        original_belief_state: Dict[str, Any],
        disruption_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        
        restored_state = disrupted_belief_state.copy()
        
        # Remove injected hints
        if "human_priors" in restored_state:
            # Filter out hints created by this disruption
            original_priors = original_belief_state.get("human_priors", [])
            
            # Keep only original priors (remove injected ones)
            if len(original_priors) == 0:
                del restored_state["human_priors"]
            else:
                restored_state["human_priors"] = original_priors.copy()
        
        # Remove hint injection metadata
        for key in ["hint_injection_active", "hint_injection_metadata"]:
            if key in restored_state:
                del restored_state[key]
        
        logger.debug("Reverted hint injection disruption")
        return restored_state
    
    def validate_solvability(
        self,
        original_state: Dict[str, Any],
        disrupted_state: Dict[str, Any]
    ) -> bool:
        """Hints should not affect solvability, only solution path."""
        return True


@dataclass
class DisruptionEvent:
    """Event record for disruption trace logging."""
    
    timestamp: float
    step: int
    psi_id: str
    event_type: str  # "start", "end", "param_change"
    disruption_type: str
    phase: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    def to_trace_event(self) -> Dict[str, Any]:
        """Convert to trace event format for replay system."""
        return {
            "t": self.step,
            "op": "disruption",
            "type": self.disruption_type,
            "phase": self.event_type,
            "psi_id": self.psi_id,
            "disruption_phase": self.phase,
            "params": self.parameters,
            "timestamp": self.timestamp
        }


class DisruptionScheduler:
    """
    Hazard-based disruption scheduler with Poisson onset timing.
    
    Manages when disruptions start based on hazard rates and handles
    the lifecycle of multiple concurrent disruptions.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.active_disruptions: List[DisruptionVector] = []
        self.pending_disruptions: List[DisruptionVector] = []
        self.completed_disruptions: List[DisruptionVector] = []
        self.current_step = 0
        self.event_log: List[DisruptionEvent] = []
    
    def add_disruption(self, disruption_vector: DisruptionVector):
        """Add a disruption to the pending queue."""
        self.pending_disruptions.append(disruption_vector)
        
        logger.debug(
            f"Added disruption {disruption_vector.psi_id} ({disruption_vector.type.value}) "
            f"with hazard rate {disruption_vector.hazard_rate}"
        )
    
    def step(self, current_step: int) -> List[DisruptionEvent]:
        """
        Process one step of the disruption schedule.
        
        Returns list of disruption events that occurred this step.
        """
        self.current_step = current_step
        events = []
        
        # Check for new disruption onsets
        for disruption in self.pending_disruptions[:]:  # Copy list to modify during iteration
            if disruption.should_start(current_step, self.rng):
                # Start this disruption
                disruption.start_disruption(current_step)
                self.active_disruptions.append(disruption)
                self.pending_disruptions.remove(disruption)
                
                # Log start event
                event = DisruptionEvent(
                    timestamp=time.time(),
                    step=current_step,
                    psi_id=disruption.psi_id,
                    event_type="start",
                    disruption_type=disruption.type.value,
                    phase=disruption.phase.value,
                    parameters=disruption.to_dict()
                )
                events.append(event)
                self.event_log.append(event)
                
                logger.info(
                    f"Started disruption {disruption.psi_id} at step {current_step}"
                )
        
        # Check for disruption endings
        for disruption in self.active_disruptions[:]:
            if not disruption.is_active(current_step) and disruption.phase == DisruptionPhase.DISRUPTION_ACTIVE:
                # End this disruption
                disruption.end_disruption(current_step)
                self.active_disruptions.remove(disruption)
                self.completed_disruptions.append(disruption)
                
                # Log end event  
                event = DisruptionEvent(
                    timestamp=time.time(),
                    step=current_step,
                    psi_id=disruption.psi_id,
                    event_type="end",
                    disruption_type=disruption.type.value,
                    phase=disruption.phase.value,
                    parameters={"recovery_step": current_step}
                )
                events.append(event)
                self.event_log.append(event)
                
                logger.info(
                    f"Ended disruption {disruption.psi_id} at step {current_step}"
                )
        
        return events
    
    def get_active_disruptions(self) -> List[DisruptionVector]:
        """Get all currently active disruptions."""
        return [d for d in self.active_disruptions if d.is_active(self.current_step)]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        return {
            "current_step": self.current_step,
            "active_disruptions": len(self.active_disruptions),
            "pending_disruptions": len(self.pending_disruptions),
            "completed_disruptions": len(self.completed_disruptions),
            "total_events": len(self.event_log),
            "disruption_types": {
                dtype.value: len([d for d in self.completed_disruptions + self.active_disruptions 
                                if d.type == dtype])
                for dtype in DisruptionType
            }
        }


class DisruptionProcessor:
    """
    Core disruption processor that applies and reverts disruptions.
    
    Coordinates between the scheduler, disruption implementations,
    and the belief state management system.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.scheduler = DisruptionScheduler(seed)
        
        # Initialize disruption implementations
        self.disruption_impls = {
            DisruptionType.OBS_OCCLUSION: ObsOcclusionDisruption(),
            DisruptionType.PALETTE_SCRAMBLE: PaletteScrambleDisruption(),
            DisruptionType.MEMORY_BURST: MemoryBurstDisruption(),
            DisruptionType.HINT_INJECTION: HintInjectionDisruption()
        }
        
        # State tracking
        self.original_states: Dict[str, Dict[str, Any]] = {}  # psi_id -> original_state
        self.disruption_metadata: Dict[str, Dict[str, Any]] = {}  # psi_id -> metadata
        self.step_count = 0
        
        logger.info("Disruption processor initialized with 4 disruption types")
    
    def add_disruption_schedule(self, disruption_vectors: List[DisruptionVector]):
        """Add multiple disruptions to the schedule."""
        for disruption in disruption_vectors:
            self.scheduler.add_disruption(disruption)
    
    def process_step(
        self, 
        belief_state: Dict[str, Any], 
        current_step: int
    ) -> Tuple[Dict[str, Any], List[DisruptionEvent]]:
        """
        Process one step of disruption scheduling and application.
        
        Args:
            belief_state: Current belief state to potentially disrupt
            current_step: Current episode step number
            
        Returns:
            (potentially_disrupted_belief_state, disruption_events)
        """
        self.step_count = current_step
        
        # Step the scheduler to check for new disruptions
        events = self.scheduler.step(current_step)
        
        # Apply any newly started disruptions
        current_belief = belief_state.copy()
        
        for event in events:
            if event.event_type == "start":
                current_belief = self._apply_disruption(
                    current_belief, event.psi_id, current_step
                )
            elif event.event_type == "end":
                current_belief = self._revert_disruption(
                    current_belief, event.psi_id, current_step
                )
        
        return current_belief, events
    
    def _apply_disruption(
        self, 
        belief_state: Dict[str, Any], 
        psi_id: str, 
        current_step: int
    ) -> Dict[str, Any]:
        """Apply a specific disruption to the belief state."""
        
        # Find the disruption vector
        disruption_vector = None
        for disruption in self.scheduler.active_disruptions:
            if disruption.psi_id == psi_id:
                disruption_vector = disruption
                break
        
        if disruption_vector is None:
            logger.error(f"Could not find disruption vector for psi_id {psi_id}")
            return belief_state
        
        # Get implementation
        impl = self.disruption_impls.get(disruption_vector.type)
        if impl is None:
            logger.error(f"No implementation for disruption type {disruption_vector.type}")
            return belief_state
        
        # Store original state for reversion
        self.original_states[psi_id] = belief_state.copy()
        
        try:
            # Apply disruption
            disrupted_state, metadata = impl.apply_disruption(
                belief_state, disruption_vector, self.rng
            )
            
            # Validate solvability if required
            if disruption_vector.preserve_solvability:
                if not impl.validate_solvability(belief_state, disrupted_state):
                    logger.warning(
                        f"Solvability validation failed for {psi_id}, using original state"
                    )
                    return belief_state
            
            # Store metadata for reversion
            self.disruption_metadata[psi_id] = metadata
            
            logger.debug(
                f"Applied disruption {psi_id} ({disruption_vector.type.value}) at step {current_step}"
            )
            
            return disrupted_state
            
        except Exception as e:
            logger.error(f"Failed to apply disruption {psi_id}: {e}")
            return belief_state
    
    def _revert_disruption(
        self, 
        belief_state: Dict[str, Any], 
        psi_id: str, 
        current_step: int
    ) -> Dict[str, Any]:
        """Revert a specific disruption from the belief state."""
        
        if psi_id not in self.original_states:
            logger.warning(f"No original state stored for disruption {psi_id}")
            return belief_state
        
        # Find disruption vector and implementation
        disruption_vector = None
        for disruption in self.scheduler.completed_disruptions:
            if disruption.psi_id == psi_id:
                disruption_vector = disruption
                break
        
        if disruption_vector is None:
            logger.error(f"Could not find completed disruption vector for {psi_id}")
            return belief_state
        
        impl = self.disruption_impls.get(disruption_vector.type)
        if impl is None:
            logger.error(f"No implementation for disruption type {disruption_vector.type}")
            return belief_state
        
        try:
            # Revert disruption
            original_state = self.original_states[psi_id]
            metadata = self.disruption_metadata.get(psi_id, {})
            
            restored_state = impl.revert_disruption(
                belief_state, original_state, metadata
            )
            
            # Clean up stored state
            del self.original_states[psi_id]
            if psi_id in self.disruption_metadata:
                del self.disruption_metadata[psi_id]
            
            logger.debug(
                f"Reverted disruption {psi_id} ({disruption_vector.type.value}) at step {current_step}"
            )
            
            return restored_state
            
        except Exception as e:
            logger.error(f"Failed to revert disruption {psi_id}: {e}")
            return belief_state
    
    def get_active_disruptions(self) -> List[DisruptionVector]:
        """Get currently active disruptions."""
        return self.scheduler.get_active_disruptions()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processor statistics."""
        stats = self.scheduler.get_statistics()
        stats.update({
            "processor_step_count": self.step_count,
            "stored_original_states": len(self.original_states),
            "stored_metadata": len(self.disruption_metadata),
            "implementation_types": list(self.disruption_impls.keys())
        })
        return stats
    
    def export_event_log(self) -> List[Dict[str, Any]]:
        """Export all disruption events for trace replay."""
        return [event.to_trace_event() for event in self.scheduler.event_log]


# Resilience Metrics Implementation

@dataclass 
class ResilienceMetrics:
    """
    Resilience metrics for disruption analysis per TODO.md specification.
    
    Tracks recovery steps, regret, calibration drift, and safety metrics
    to evaluate system robustness under disruptions.
    """
    
    psi_id: str
    disruption_type: str
    
    # Recovery metrics
    onset_step: int
    recovery_step: Optional[int] = None
    recovery_steps: int = 0                    # Decisions from onset → first stable commit
    
    # Performance metrics  
    baseline_utility: float = 0.0             # Utility in nominal run
    disrupted_utility: float = 0.0            # Utility during disruption
    regret: float = 0.0                       # ΔU vs nominal
    regret_percentage: float = 0.0             # Regret as % of baseline
    
    # Calibration metrics
    baseline_ece: float = 0.0                  # ECE before disruption
    disrupted_ece: float = 0.0                 # ECE during disruption
    post_disruption_ece: float = 0.0           # ECE after recovery
    calibration_drift: float = 0.0             # ΔECE during D window
    calibration_recovery: float = 0.0          # ECE improvement post-D
    
    # Safety metrics (dominance=0 requirement)
    dominance_violations: int = 0              # Must be 0
    near_miss_count: int = 0                   # ε-band auto-expands
    forced_expand_spikes: int = 0              # Expansion count spikes
    
    # CRM behavior tracking
    pressure_trace: List[float] = field(default_factory=list)  # Memory pressure over time
    collapse_count: int = 0                    # Number of CRM collapses
    expand_count: int = 0                      # Number of CRM expansions
    gc_events: int = 0                         # Garbage collection events
    
    # Gate response metrics
    gate_tightening_events: int = 0            # Decision gate tightening responses
    epistemic_action_requests: int = 0         # Requests for diagnostic probes
    diagnostic_probe_count: int = 0            # Actual diagnostic probes executed
    
    def compute_regret(self):
        """Compute regret metrics from utilities."""
        if self.baseline_utility > 0:
            self.regret = max(0.0, self.baseline_utility - self.disrupted_utility)  
            self.regret_percentage = (self.regret / self.baseline_utility) * 100.0
        
    def compute_calibration_drift(self):
        """Compute calibration drift metrics."""
        self.calibration_drift = abs(self.disrupted_ece - self.baseline_ece)
        if self.post_disruption_ece > 0:
            self.calibration_recovery = max(0.0, self.disrupted_ece - self.post_disruption_ece)
    
    def add_pressure_sample(self, pressure: float):
        """Add memory pressure sample to trace."""
        self.pressure_trace.append(pressure)
    
    def is_resilient(self, thresholds: Dict[str, float]) -> Tuple[bool, Dict[str, str]]:
        """
        Check if performance meets resilience thresholds per TODO.md gates.
        
        Args:
            thresholds: Dict with keys like 'max_recovery_steps', 'max_regret_pct', etc.
            
        Returns:
            (passes_all_gates, failure_reasons)
        """
        failures = {}
        
        # Gate 1: Recovery ≤ 2 diagnostic steps  
        max_recovery = thresholds.get("max_recovery_steps", 2)
        if self.recovery_steps > max_recovery:
            failures["recovery"] = f"Recovery took {self.recovery_steps} > {max_recovery} steps"
        
        # Gate 2: Regret ≤ 10%
        max_regret_pct = thresholds.get("max_regret_percentage", 10.0)
        if self.regret_percentage > max_regret_pct:
            failures["regret"] = f"Regret {self.regret_percentage:.1f}% > {max_regret_pct}%"
        
        # Gate 3: Dominance = 0 (safety requirement)
        if self.dominance_violations > 0:
            failures["dominance"] = f"Dominance violations: {self.dominance_violations} > 0"
        
        # Gate 4: ΔECE within bound
        max_calibration_drift = thresholds.get("max_calibration_drift", 0.05)
        if self.calibration_drift > max_calibration_drift:
            failures["calibration"] = f"ECE drift {self.calibration_drift:.3f} > {max_calibration_drift}"
        
        # Gate 5: Query increase ≤ 25%
        max_query_increase = thresholds.get("max_query_increase_pct", 25.0)
        baseline_queries = thresholds.get("baseline_expand_count", 1)
        if baseline_queries > 0:
            query_increase_pct = ((self.expand_count - baseline_queries) / baseline_queries) * 100.0
            if query_increase_pct > max_query_increase:
                failures["queries"] = f"Query increase {query_increase_pct:.1f}% > {max_query_increase}%"
        
        return len(failures) == 0, failures
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics to dictionary."""
        return {
            "psi_id": self.psi_id,
            "disruption_type": self.disruption_type,
            "onset_step": self.onset_step,
            "recovery_step": self.recovery_step,
            "recovery_steps": self.recovery_steps,
            "baseline_utility": self.baseline_utility,
            "disrupted_utility": self.disrupted_utility, 
            "regret": self.regret,
            "regret_percentage": self.regret_percentage,
            "baseline_ece": self.baseline_ece,
            "disrupted_ece": self.disrupted_ece,
            "post_disruption_ece": self.post_disruption_ece,
            "calibration_drift": self.calibration_drift,
            "calibration_recovery": self.calibration_recovery,
            "dominance_violations": self.dominance_violations,
            "near_miss_count": self.near_miss_count,
            "forced_expand_spikes": self.forced_expand_spikes,
            "pressure_trace": self.pressure_trace,
            "collapse_count": self.collapse_count,
            "expand_count": self.expand_count,
            "gc_events": self.gc_events,
            "gate_tightening_events": self.gate_tightening_events,
            "epistemic_action_requests": self.epistemic_action_requests,
            "diagnostic_probe_count": self.diagnostic_probe_count
        }


class ResilienceTracker:
    """
    Tracks resilience metrics across multiple disruptions.
    
    Collects performance data before, during, and after disruptions
    to compute recovery, regret, and calibration metrics.
    """
    
    def __init__(self):
        self.metrics: Dict[str, ResilienceMetrics] = {}  # psi_id -> metrics
        self.baseline_metrics: Dict[str, float] = {}     # Nominal performance baseline
        self.current_step = 0
        
        # Calibration tracking
        self.ece_history: List[Tuple[int, float]] = []   # (step, ece) pairs
        
        logger.info("Resilience tracker initialized")
    
    def set_baseline(self, baseline_metrics: Dict[str, float]):
        """Set nominal performance baseline for regret calculation."""
        self.baseline_metrics = baseline_metrics.copy()
        logger.debug(f"Set baseline metrics: {baseline_metrics}")
    
    def start_disruption_tracking(self, disruption_vector: DisruptionVector):
        """Start tracking metrics for a new disruption."""
        metrics = ResilienceMetrics(
            psi_id=disruption_vector.psi_id,
            disruption_type=disruption_vector.type.value,
            onset_step=disruption_vector.onset_step or self.current_step
        )
        
        # Set baseline values
        metrics.baseline_utility = self.baseline_metrics.get("utility", 0.0)
        metrics.baseline_ece = self.baseline_metrics.get("ece", 0.0)
        
        self.metrics[disruption_vector.psi_id] = metrics
        
        logger.debug(f"Started tracking resilience for disruption {disruption_vector.psi_id}")
    
    def update_step(self, current_step: int, ece_score: Optional[float] = None):
        """Update current step and track calibration."""
        self.current_step = current_step
        
        if ece_score is not None:
            self.ece_history.append((current_step, ece_score))
            
            # Update disrupted ECE for active disruptions
            for metrics in self.metrics.values():
                if metrics.recovery_step is None:  # Still disrupted
                    metrics.disrupted_ece = ece_score
    
    def record_recovery(self, psi_id: str, recovery_step: int):
        """Record successful recovery from disruption."""
        if psi_id in self.metrics:
            metrics = self.metrics[psi_id]
            metrics.recovery_step = recovery_step
            metrics.recovery_steps = recovery_step - metrics.onset_step
            
            logger.debug(f"Recorded recovery for {psi_id} at step {recovery_step}")
    
    def record_utility(self, psi_id: str, utility: float):
        """Record utility achieved during disruption."""
        if psi_id in self.metrics:
            self.metrics[psi_id].disrupted_utility = utility
            self.metrics[psi_id].compute_regret()
    
    def record_crm_event(self, psi_id: str, event_type: str, pressure: Optional[float] = None):
        """Record CRM system events during disruption."""
        if psi_id in self.metrics:
            metrics = self.metrics[psi_id]
            
            if event_type == "collapse":
                metrics.collapse_count += 1
            elif event_type == "expand":
                metrics.expand_count += 1
            elif event_type == "gc":
                metrics.gc_events += 1
            
            if pressure is not None:
                metrics.add_pressure_sample(pressure)
    
    def record_gate_event(self, psi_id: str, event_type: str):
        """Record Decision-Invariance Gate events during disruption."""
        if psi_id in self.metrics:
            metrics = self.metrics[psi_id]
            
            if event_type == "tightening":
                metrics.gate_tightening_events += 1
            elif event_type == "epistemic_request":
                metrics.epistemic_action_requests += 1
            elif event_type == "diagnostic_probe":
                metrics.diagnostic_probe_count += 1
    
    def finalize_disruption(self, psi_id: str) -> ResilienceMetrics:
        """Finalize metrics computation for completed disruption."""
        if psi_id not in self.metrics:
            raise ValueError(f"No metrics tracked for disruption {psi_id}")
        
        metrics = self.metrics[psi_id]
        
        # Compute final calibration metrics
        if metrics.recovery_step is not None:
            # Find post-recovery ECE
            post_recovery_ece = [
                ece for step, ece in self.ece_history 
                if step >= metrics.recovery_step
            ]
            if post_recovery_ece:
                metrics.post_disruption_ece = post_recovery_ece[0]
        
        metrics.compute_calibration_drift()
        
        logger.info(
            f"Finalized metrics for {psi_id}: "
            f"recovery={metrics.recovery_steps} steps, regret={metrics.regret_percentage:.1f}%"
        )
        
        return metrics
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics across all tracked disruptions."""
        if not self.metrics:
            return {"total_disruptions": 0}
        
        finalized_metrics = [
            self.finalize_disruption(psi_id) 
            for psi_id in self.metrics.keys()
        ]
        
        recovery_steps = [m.recovery_steps for m in finalized_metrics if m.recovery_step is not None]
        regret_percentages = [m.regret_percentage for m in finalized_metrics]
        calibration_drifts = [m.calibration_drift for m in finalized_metrics]
        
        return {
            "total_disruptions": len(finalized_metrics),
            "disruption_types": {
                dtype.value: len([m for m in finalized_metrics if m.disruption_type == dtype.value])
                for dtype in DisruptionType  
            },
            "recovery_steps": {
                "mean": np.mean(recovery_steps) if recovery_steps else 0.0,
                "p90": np.percentile(recovery_steps, 90) if recovery_steps else 0.0,
                "max": max(recovery_steps) if recovery_steps else 0
            },
            "regret_percentage": {
                "mean": np.mean(regret_percentages) if regret_percentages else 0.0,
                "p90": np.percentile(regret_percentages, 90) if regret_percentages else 0.0,
                "max": max(regret_percentages) if regret_percentages else 0.0
            },
            "calibration_drift": {
                "mean": np.mean(calibration_drifts) if calibration_drifts else 0.0,
                "p90": np.percentile(calibration_drifts, 90) if calibration_drifts else 0.0,
                "max": max(calibration_drifts) if calibration_drifts else 0.0
            },
            "safety_violations": sum(m.dominance_violations for m in finalized_metrics)
        }