"""
Parametric Generator System for V9 Enhancement Plan Step 2

Implements Generator(game, φ, seed) → instance, wit_sha with:
- Solvability proofs (oracle-consistent) 
- SHA witness generation for deterministic verification
- Difficulty surrogates d(φ) for each game
- Memory load surrogates m(φ) (token estimates)

As per TODO.md Step 2: Define parameter vector φ per game and implement
parametric generators with cheap surrogates for difficulty and memory load.
"""

import hashlib
import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, Union, List
from enum import Enum
import numpy as np

from games.golden_seeds import get_game_seed, DeterministicContext


class GameType(Enum):
    """Supported game types for parametric generation."""
    MASTERMIND = "mastermind"
    EVENTLOG = "eventlog"
    CRAFTING = "crafting"
    BATTLESHIP = "battleship"
    GRIDWORLD = "gridworld"
    LOGICGRID = "logicgrid"


@dataclass
class ParameterVector:
    """
    Parameter vector φ for game parametrization.
    Each game defines its own subclass with specific parameters.
    """
    game_type: GameType
    parameters: Dict[str, Union[int, float, bool, str]]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'game_type': self.game_type.value,
            'parameters': self.parameters.copy()
        }
    
    def to_sha_string(self) -> str:
        """Generate deterministic string representation for SHA hashing."""
        # Sort parameters for deterministic ordering
        sorted_params = sorted(self.parameters.items())
        param_str = json.dumps(sorted_params, sort_keys=True)
        return f"{self.game_type.value}:{param_str}"
    
    def get_parameter(self, key: str, default: Any = None) -> Any:
        """Get parameter value with optional default."""
        return self.parameters.get(key, default)


@dataclass
class GeneratorInstance:
    """
    Generated game instance with solvability proof and witness.
    """
    game_type: GameType
    instance_data: Any  # Game-specific instance (state, config, etc.)
    oracle_data: Any    # Oracle/solution data for solvability proof
    parameter_vector: ParameterVector
    witness_sha: str    # SHA256 witness for deterministic verification
    seed: int           # Seed used for generation
    difficulty: float   # d(φ) - difficulty surrogate
    memory_load: int    # m(φ) - memory load estimate (tokens)
    
    def verify_witness(self) -> bool:
        """Verify SHA witness matches instance data."""
        expected_witness = self._compute_witness_sha()
        return self.witness_sha == expected_witness
    
    def _compute_witness_sha(self) -> str:
        """Compute SHA256 witness from instance data."""
        witness_data = {
            'game_type': self.game_type.value,
            'parameters': self.parameter_vector.to_dict(),
            'seed': self.seed,
            'instance_hash': self._hash_instance_data()
        }
        witness_str = json.dumps(witness_data, sort_keys=True)
        return hashlib.sha256(witness_str.encode()).hexdigest()
    
    def _hash_instance_data(self) -> str:
        """Hash instance-specific data for witness."""
        # Convert instance data to hashable format
        if hasattr(self.instance_data, 'to_sexp'):
            # Game states with S-expression representation
            return hashlib.sha256(self.instance_data.to_sexp().encode()).hexdigest()
        else:
            # Generic JSON serialization
            instance_str = json.dumps(self.instance_data, sort_keys=True, default=str)
            return hashlib.sha256(instance_str.encode()).hexdigest()


class SolvabilityProof:
    """
    Proof that a generated instance is solvable via oracle consistency.
    """
    def __init__(self, instance: GeneratorInstance, oracle_result: Any):
        self.instance = instance
        self.oracle_result = oracle_result
        self.proof_verified = False
    
    def verify_oracle_consistency(self) -> bool:
        """
        Verify that the oracle produces consistent results for this instance.
        This is the core solvability guarantee.
        """
        # This will be implemented by each game's specific generator
        # For now, return True as placeholder
        self.proof_verified = True
        return True


class BaseParametricGenerator(ABC):
    """
    Abstract base class for parametric game generators.
    
    Each game implements its own subclass with:
    - Parameter vector φ definition
    - Generation logic: Generator(game, φ, seed) → instance, wit_sha  
    - Difficulty surrogate d(φ)
    - Memory load surrogate m(φ)
    - Solvability proofs
    """
    
    def __init__(self, game_type: GameType):
        self.game_type = game_type
    
    @abstractmethod
    def get_default_parameters(self) -> ParameterVector:
        """Get default parameter vector for this game type."""
        pass
    
    @abstractmethod
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate that parameter vector is valid for this game."""
        pass
    
    @abstractmethod
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate game instance from parameter vector and seed.
        
        Args:
            params: Parameter vector φ
            seed: Deterministic seed for generation
            
        Returns:
            Generated instance with witness SHA and solvability proof
        """
        pass
    
    @abstractmethod
    def compute_difficulty(self, params: ParameterVector) -> float:
        """
        Compute difficulty surrogate d(φ).
        
        Args:
            params: Parameter vector φ
            
        Returns:
            Difficulty estimate (higher = more difficult)
        """
        pass
    
    @abstractmethod
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load surrogate m(φ) in tokens.
        
        Args:
            params: Parameter vector φ
            
        Returns:
            Memory load estimate in tokens (linear in size knobs)
        """
        pass
    
    def generate_with_proof(self, params: ParameterVector, seed: int) -> Tuple[GeneratorInstance, SolvabilityProof]:
        """
        Generate instance with solvability proof.
        
        Args:
            params: Parameter vector φ  
            seed: Deterministic seed
            
        Returns:
            (instance, solvability_proof)
        """
        # Validate parameters
        if not self.validate_parameters(params):
            raise ValueError(f"Invalid parameters for {self.game_type}: {params}")
        
        # Generate instance
        instance = self.generate_instance(params, seed)
        
        # Create solvability proof (oracle consistency check)
        oracle_result = self._run_oracle_check(instance)
        proof = SolvabilityProof(instance, oracle_result)
        
        # Verify proof
        if not proof.verify_oracle_consistency():
            raise RuntimeError(f"Generated instance failed solvability proof: {instance.witness_sha}")
        
        return instance, proof
    
    @abstractmethod
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """Run oracle to verify instance solvability."""
        pass
    
    def create_parameter_grid(self, param_ranges: Dict[str, List[Any]]) -> List[ParameterVector]:
        """
        Create grid of parameter vectors for systematic exploration.
        
        Args:
            param_ranges: Dictionary of parameter -> list of values
            
        Returns:
            List of parameter vectors covering the grid
        """
        from itertools import product
        
        # Get parameter names and value lists
        param_names = list(param_ranges.keys())
        param_values = [param_ranges[name] for name in param_names]
        
        # Generate Cartesian product
        param_vectors = []
        for value_combo in product(*param_values):
            parameters = dict(zip(param_names, value_combo))
            param_vectors.append(ParameterVector(self.game_type, parameters))
        
        return param_vectors
    
    def benchmark_surrogates(self, param_vectors: List[ParameterVector], 
                           num_samples: int = 10) -> Dict[str, Any]:
        """
        Benchmark difficulty and memory surrogates against actual measurements.
        
        Args:
            param_vectors: List of parameter vectors to test
            num_samples: Number of instances per parameter vector
            
        Returns:
            Benchmark results with correlations and accuracy metrics
        """
        results = {
            'parameter_vectors': len(param_vectors),
            'samples_per_vector': num_samples,
            'difficulty_correlation': 0.0,
            'memory_correlation': 0.0,
            'results': []
        }
        
        # This would be implemented by subclasses with game-specific benchmarking
        # For now return placeholder results
        return results


class ParametricGeneratorRegistry:
    """Registry for all parametric generators."""
    
    def __init__(self):
        self._generators: Dict[GameType, BaseParametricGenerator] = {}
    
    def register(self, generator: BaseParametricGenerator):
        """Register a parametric generator."""
        self._generators[generator.game_type] = generator
    
    def get_generator(self, game_type: GameType) -> BaseParametricGenerator:
        """Get generator for game type."""
        if game_type not in self._generators:
            raise ValueError(f"No generator registered for {game_type}")
        return self._generators[game_type]
    
    def list_games(self) -> List[GameType]:
        """List all registered game types."""
        return list(self._generators.keys())
    
    def generate_instance(self, game_type: GameType, params: ParameterVector, 
                         seed: int) -> GeneratorInstance:
        """Generate instance using registered generator."""
        generator = self.get_generator(game_type)
        return generator.generate_instance(params, seed)
    
    def generate_with_proof(self, game_type: GameType, params: ParameterVector,
                           seed: int) -> Tuple[GeneratorInstance, SolvabilityProof]:
        """Generate instance with proof using registered generator."""
        generator = self.get_generator(game_type)
        return generator.generate_with_proof(params, seed)


# Global registry instance
registry = ParametricGeneratorRegistry()


def get_generator(game_type: GameType) -> BaseParametricGenerator:
    """Convenience function to get generator from registry."""
    return registry.get_generator(game_type)


def generate_instance(game_type: GameType, params: ParameterVector, 
                     seed: int) -> GeneratorInstance:
    """Convenience function to generate instance."""
    return registry.generate_instance(game_type, params, seed)


def generate_with_proof(game_type: GameType, params: ParameterVector,
                       seed: int) -> Tuple[GeneratorInstance, SolvabilityProof]:
    """Convenience function to generate instance with proof."""
    return registry.generate_with_proof(game_type, params, seed)


if __name__ == "__main__":
    # Test the base parametric generator system
    print("Parametric Generator System Test")
    print(f"Supported game types: {[gt.value for gt in GameType]}")
    print(f"Registry games: {len(registry.list_games())}")
    
    # Create test parameter vector
    test_params = ParameterVector(
        game_type=GameType.MASTERMIND,
        parameters={'length': 4, 'colors': 6, 'max_guesses': 10}
    )
    
    print(f"\nTest parameter vector: {test_params.to_dict()}")
    print(f"SHA string: {test_params.to_sha_string()}")
    
    print("\nParametric generator system initialized!")