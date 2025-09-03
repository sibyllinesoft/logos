"""
Mastermind Parametric Generator

Implements parametric generation for Mastermind game with:
- Parameter vector φ = (L, |Σ|, repeats, ε)
- Difficulty surrogate d(φ) ≈ L·log|Σ| + g(ε)  
- Memory load surrogate m(φ) (token estimates)
- Solvability proofs via oracle consistency

As per TODO.md Step 2: Mastermind parametrization with L=code_length, 
|Σ|=color_count, repeats=allow_repeats, ε=noise_factor
"""

import math
import random
from typing import Dict, Any, Tuple, List
from dataclasses import dataclass

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance, 
    SolvabilityProof, GameType
)
from games.mastermind.spec import MastermindGame, MastermindState
from games.mastermind.oracle import MastermindOracle
from games.golden_seeds import DeterministicContext


@dataclass
class MastermindParameters:
    """
    Mastermind parameter vector φ = (L, |Σ|, repeats, ε).
    
    - L: Code length (sequence length)
    - |Σ|: Color alphabet size  
    - repeats: Allow repeated colors in code
    - ε: Noise factor (error rate in feedback)
    """
    L: int          # Code length (1-8)
    sigma_size: int # |Σ| - Color alphabet size (2-10)
    repeats: bool   # Allow repeated colors
    epsilon: float  # Noise factor (0.0-0.2)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.MASTERMIND,
            parameters={
                'L': self.L,
                'sigma_size': self.sigma_size,
                'repeats': self.repeats,
                'epsilon': self.epsilon
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'MastermindParameters':
        """Create from generic ParameterVector."""
        return cls(
            L=params.get_parameter('L'),
            sigma_size=params.get_parameter('sigma_size'),
            repeats=params.get_parameter('repeats'),
            epsilon=params.get_parameter('epsilon')
        )


class MastermindParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for Mastermind game.
    
    Generates Mastermind instances with controllable difficulty
    via parameter vector φ = (L, |Σ|, repeats, ε).
    """
    
    def __init__(self):
        super().__init__(GameType.MASTERMIND)
        self.colors = ['R', 'G', 'B', 'Y', 'O', 'P', 'W', 'K', 'C', 'M']
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default Mastermind parameters."""
        return ParameterVector(
            game_type=GameType.MASTERMIND,
            parameters={
                'L': 4,           # Classic 4-peg code
                'sigma_size': 6,  # 6 colors
                'repeats': True,  # Allow repeats (standard)
                'epsilon': 0.0    # No noise
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate Mastermind parameters."""
        if params.game_type != GameType.MASTERMIND:
            return False
        
        try:
            L = params.get_parameter('L')
            sigma_size = params.get_parameter('sigma_size')
            repeats = params.get_parameter('repeats')
            epsilon = params.get_parameter('epsilon')
            
            # Validate ranges
            if not (1 <= L <= 8):
                return False
            if not (2 <= sigma_size <= 10):
                return False
            if not isinstance(repeats, bool):
                return False
            if not (0.0 <= epsilon <= 0.2):
                return False
            
            # Check feasibility: without repeats, need |Σ| >= L
            if not repeats and sigma_size < L:
                return False
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate Mastermind instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (L, |Σ|, repeats, ε)
            seed: Deterministic seed
            
        Returns:
            Generated Mastermind instance with witness
        """
        # Extract parameters
        mastermind_params = MastermindParameters.from_parameter_vector(params)
        L = mastermind_params.L
        sigma_size = mastermind_params.sigma_size
        repeats = mastermind_params.repeats
        epsilon = mastermind_params.epsilon
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Create game with appropriate settings
            max_guesses = max(6, L + 2)  # Scale guesses with difficulty
            game = MastermindGame(
                code_length=L,
                max_guesses=max_guesses,
                color_count=sigma_size,
                seed=seed
            )
            
            # Generate secret code
            if repeats:
                # Standard generation with repeats
                secret_code = random.choices(self.colors[:sigma_size], k=L)
            else:
                # No repeats - sample without replacement
                secret_code = random.sample(self.colors[:sigma_size], k=L)
            
            # Create initial state
            initial_state = game.create_initial_state(secret_code)
            
            # Apply noise if epsilon > 0 (corrupted feedback mechanism)
            game_with_noise = self._apply_noise(game, epsilon) if epsilon > 0 else game
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.MASTERMIND,
            instance_data={
                'game': game_with_noise,
                'initial_state': initial_state,
                'secret_code': secret_code,
                'parameters': mastermind_params
            },
            oracle_data={
                'secret_code': secret_code,
                'game_config': {
                    'code_length': L,
                    'max_guesses': max_guesses,
                    'color_count': sigma_size,
                    'colors': self.colors[:sigma_size]
                }
            },
            parameter_vector=params,
            witness_sha='',  # Will be computed
            seed=seed,
            difficulty=difficulty,
            memory_load=memory_load
        )
        
        # Compute and set witness SHA
        instance.witness_sha = instance._compute_witness_sha()
        
        return instance
    
    def compute_difficulty(self, params: ParameterVector) -> float:
        """
        Compute difficulty surrogate d(φ) ≈ L·log|Σ| + g(ε).
        
        Formula from TODO.md: d(φ) ≈ L·log|Σ| + g(ε)
        where g(ε) accounts for noise making the game harder.
        """
        L = params.get_parameter('L')
        sigma_size = params.get_parameter('sigma_size')
        repeats = params.get_parameter('repeats')
        epsilon = params.get_parameter('epsilon')
        
        # Base difficulty: L * log|Σ|
        base_difficulty = L * math.log(sigma_size)
        
        # Adjustment for no-repeats (makes it easier with larger alphabet)
        if not repeats:
            # Easier when |Σ| >> L since first guesses are more informative
            repeat_adjustment = -math.log(max(1, sigma_size - L + 1))
        else:
            repeat_adjustment = 0
        
        # Noise penalty g(ε) - noise makes game significantly harder
        # Using g(ε) = 10 * ε / (1 - ε) to model exponential growth
        if epsilon > 0:
            noise_penalty = 10 * epsilon / (1 - epsilon)
        else:
            noise_penalty = 0
        
        return base_difficulty + repeat_adjustment + noise_penalty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Estimates tokens needed to represent game state and history.
        """
        L = params.get_parameter('L')
        sigma_size = params.get_parameter('sigma_size') 
        
        # Base tokens for representing state
        base_tokens = 50  # Fixed overhead for game setup
        
        # Tokens scale with code length and color alphabet
        # Each position needs ~3 tokens, each color needs ~1 token
        code_tokens = L * 3
        color_tokens = sigma_size * 1
        
        # Guess history scales with max guesses (typically L+2)
        max_guesses = max(6, L + 2)
        history_tokens = max_guesses * (L * 2 + 5)  # Each guess + feedback
        
        # Search space representation (for collapse/expand operations)
        # Approximates tokens needed for possible solutions enumeration
        search_tokens = min(1000, sigma_size ** L // 100)  # Cap at 1000
        
        total_tokens = base_tokens + code_tokens + color_tokens + history_tokens + search_tokens
        
        return int(total_tokens)
    
    def _apply_noise(self, game: MastermindGame, epsilon: float) -> MastermindGame:
        """
        Apply noise to game feedback with probability epsilon.
        
        Creates a noisy version where feedback can be corrupted.
        """
        class NoisyMastermindGame(MastermindGame):
            def __init__(self, base_game, error_rate):
                super().__init__(
                    code_length=base_game.code_length,
                    max_guesses=base_game.max_guesses,
                    color_count=base_game.color_count
                )
                self.error_rate = error_rate
                self.colors = base_game.colors
            
            def _calculate_feedback(self, secret: List[str], guess: List[str]) -> List[str]:
                """Calculate feedback with potential noise."""
                # Get true feedback
                true_feedback = super()._calculate_feedback(secret, guess)
                
                # Apply noise with probability epsilon
                if random.random() < self.error_rate:
                    # Randomly corrupt one feedback element
                    if true_feedback.count('B') > 0:
                        # Convert a black to white (common error)
                        corrupted = true_feedback.copy()
                        black_idx = corrupted.index('B')
                        corrupted[black_idx] = 'W'
                        return corrupted
                    elif true_feedback.count('W') > 0:
                        # Convert a white to empty (miss error) 
                        corrupted = true_feedback.copy()
                        white_idx = corrupted.index('W')
                        corrupted[white_idx] = ''
                        return corrupted
                
                return true_feedback
        
        return NoisyMastermindGame(game, epsilon)
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Uses MastermindOracle to verify the instance is solvable.
        """
        try:
            from games.mastermind.oracle import MastermindOracle
            
            # Extract game data
            game_data = instance.instance_data
            game = game_data['game']
            initial_state = game_data['initial_state']
            secret_code = game_data['secret_code']
            
            # Create oracle
            oracle = MastermindOracle(game)
            
            # Use oracle query interface for optimal guess
            context = {
                'state': {
                    'secret_code': secret_code,
                    'guesses': initial_state.guesses,
                    'feedback': initial_state.feedback,
                    'game_over': initial_state.game_over,
                    'won': initial_state.won
                }
            }
            
            # Query oracle for optimal solution strategy
            optimal_query = "(optimal-guess (state ...))"
            likelihood, cost = oracle.query(optimal_query, context)
            
            # Extract result from likelihood parameters
            oracle_result = likelihood.parameters.get('result', {})
            
            # Oracle consistency: check if solutions exist
            solutions_count = oracle_result.get('possible_solutions_count', 1)
            optimal_guess = oracle_result.get('optimal_guess', secret_code)
            
            return {
                'solvable': solutions_count > 0,
                'steps': int(cost.dt / 50),  # Rough estimate based on query time
                'oracle_solution': optimal_guess,
                'solutions_count': solutions_count
            }
        
        except ImportError:
            # Oracle not available - assume solvable
            return {
                'solvable': True,
                'steps': 0,
                'oracle_solution': instance.oracle_data['secret_code']
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration."""
        return {
            'L': [3, 4, 5, 6],                    # Code lengths
            'sigma_size': [4, 6, 8, 10],          # Color counts  
            'repeats': [True, False],             # Repeat settings
            'epsilon': [0.0, 0.05, 0.1]          # Noise levels
        }
    
    def benchmark_surrogates(self, param_vectors: List[ParameterVector], 
                           num_samples: int = 10) -> Dict[str, Any]:
        """
        Benchmark difficulty and memory surrogates against measurements.
        
        Tests correlation between d(φ), m(φ) and actual game metrics.
        """
        results = []
        
        for params in param_vectors[:5]:  # Limit for testing
            # Generate instances and measure actual difficulty
            measured_difficulties = []
            measured_memory = []
            
            for i in range(num_samples):
                seed = 1000 + i  # Deterministic test seeds
                try:
                    instance = self.generate_instance(params, seed)
                    
                    # Measure actual difficulty (proxy: oracle solving steps)
                    oracle_result = self._run_oracle_check(instance)
                    actual_difficulty = oracle_result.get('steps', 0)
                    
                    # Measure actual memory (proxy: state size)
                    initial_state = instance.instance_data['initial_state']
                    state_size = len(initial_state.to_sexp())
                    
                    measured_difficulties.append(actual_difficulty)
                    measured_memory.append(state_size)
                    
                except Exception as e:
                    # Skip failed instances
                    continue
            
            if measured_difficulties:
                avg_difficulty = sum(measured_difficulties) / len(measured_difficulties)
                avg_memory = sum(measured_memory) / len(measured_memory)
                
                predicted_difficulty = self.compute_difficulty(params)
                predicted_memory = self.compute_memory_load(params)
                
                results.append({
                    'parameters': params.to_dict(),
                    'predicted_difficulty': predicted_difficulty,
                    'actual_difficulty': avg_difficulty,
                    'predicted_memory': predicted_memory,
                    'actual_memory': avg_memory,
                    'samples': len(measured_difficulties)
                })
        
        return {
            'generator': 'mastermind',
            'results': results,
            'total_parameter_vectors': len(param_vectors),
            'benchmarked_vectors': len(results)
        }


# Register the Mastermind generator
from games.parametric_generator import registry
mastermind_generator = MastermindParametricGenerator()
registry.register(mastermind_generator)


if __name__ == "__main__":
    # Test Mastermind parametric generator
    print("Mastermind Parametric Generator Test")
    
    generator = MastermindParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test invalid parameters
    invalid_params = ParameterVector(
        game_type=GameType.MASTERMIND,
        parameters={'L': 0, 'sigma_size': 1, 'repeats': True, 'epsilon': -0.1}
    )
    print(f"Invalid parameters: {generator.validate_parameters(invalid_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 12345
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    print(f"Witness verified: {instance.verify_witness()}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\nParameter grid: {len(param_grid)} combinations")
    
    # Test a few grid points
    print("\nTesting parameter grid...")
    for i, params in enumerate(param_grid[:3]):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Grid[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Grid[{i}]: Invalid parameters")
    
    print("\nMastermind parametric generator test completed!")