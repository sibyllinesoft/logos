"""
Golden Seeds Configuration
Provides deterministic seeds for all game oracles and templates.

As specified in TODO.md A5: Use golden seeds = [111, 222, 333] for each game template.
This ensures reproducible behavior across all experimental runs.
"""

from typing import List, Optional
import random
import numpy as np

# Golden seeds as specified in TODO.md A5 + V9 Step 2 hold-out seeds
# Original: [111, 222, 333] for existing validation
# Hold-out: [444, 555] for V9 parametric generator testing
GOLDEN_SEEDS: List[int] = [111, 222, 333]
HOLDOUT_SEEDS: List[int] = [444, 555]
ALL_SEEDS: List[int] = GOLDEN_SEEDS + HOLDOUT_SEEDS

class GoldenSeedManager:
    """
    Manager for deterministic seeding across all games.
    Ensures reproducible behavior for experimental validation.
    """
    
    def __init__(self, seed_set: Optional[List[int]] = None, include_holdout: bool = False):
        """
        Initialize with golden seeds.
        
        Args:
            seed_set: Custom seed set (if None, uses defaults)
            include_holdout: Include hold-out seeds [444, 555] for V9 testing
        """
        if seed_set is not None:
            self.seeds = seed_set.copy()
        elif include_holdout:
            self.seeds = ALL_SEEDS.copy()
        else:
            self.seeds = GOLDEN_SEEDS.copy()
        
        self.current_index = 0
        self.original_seeds = self.seeds.copy()
        self.include_holdout = include_holdout
    
    def get_seed(self, game_name: str = None) -> int:
        """
        Get the next golden seed in rotation.
        
        Args:
            game_name: Optional game name for logging/debugging
            
        Returns:
            Next golden seed from the rotation
        """
        seed = self.seeds[self.current_index % len(self.seeds)]
        self.current_index += 1
        return seed
    
    def get_specific_seed(self, index: int) -> int:
        """
        Get a specific seed by index.
        
        Args:
            index: Index into the golden seeds array
            
        Returns:
            Golden seed at the specified index
        """
        return self.seeds[index % len(self.seeds)]
    
    def reset(self):
        """Reset seed rotation to beginning."""
        self.current_index = 0
    
    def seed_all_generators(self, base_seed: Optional[int] = None):
        """
        Seed all random number generators with deterministic values.
        
        Args:
            base_seed: Optional base seed (defaults to first golden seed)
        """
        seed = base_seed if base_seed is not None else self.seeds[0]
        
        # Seed Python's random module
        random.seed(seed)
        
        # Seed NumPy
        np.random.seed(seed)
        
        # Seed other potential RNGs if available
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
    
    def create_deterministic_context(self, seed: Optional[int] = None):
        """
        Create a context manager for deterministic execution.
        
        Args:
            seed: Optional specific seed (defaults to next golden seed)
            
        Returns:
            Context manager that ensures deterministic behavior
        """
        return DeterministicContext(seed if seed is not None else self.get_seed())
    
    def get_game_seed(self, game_type: str) -> int:
        """
        Get deterministic seed for a specific game type.
        
        Args:
            game_type: Type of game (mastermind, battleship, etc.)
            
        Returns:
            Deterministic seed for this game type
        """
        # Create completely deterministic mapping from game type to seed
        # Using explicit mapping to ensure cross-session reproducibility
        game_seed_mapping = {
            'mastermind': 0,   # -> seeds[0] = 111
            'battleship': 2,   # -> seeds[2] = 333 
            'logicgrid': 0,    # -> seeds[0] = 111
            'eventlog': 1,     # -> seeds[1] = 222
            'gridworld': 1,    # -> seeds[1] = 222
            'crafting': 2      # -> seeds[2] = 333
        }
        
        seed_index = game_seed_mapping.get(game_type.lower(), 0)
        return self.seeds[seed_index % len(self.seeds)]

class DeterministicContext:
    """Context manager for deterministic execution with golden seeds."""
    
    def __init__(self, seed: int):
        self.seed = seed
        self.original_random_state = None
        self.original_numpy_state = None
    
    def __enter__(self):
        """Enter deterministic context - save current state and set seed."""
        # Save current random states
        self.original_random_state = random.getstate()
        self.original_numpy_state = np.random.get_state()
        
        # Set deterministic seeds
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit deterministic context - restore original states."""
        # Restore original random states
        if self.original_random_state:
            random.setstate(self.original_random_state)
        if self.original_numpy_state:
            np.random.set_state(self.original_numpy_state)

# Global instance for use across all games
golden_seed_manager = GoldenSeedManager()

def get_golden_seed(game_name: str = None) -> int:
    """Convenience function to get a golden seed."""
    return golden_seed_manager.get_seed(game_name)

def get_game_seed(game_type: str) -> int:
    """Convenience function to get deterministic seed for a game type."""
    return golden_seed_manager.get_game_seed(game_type)

def seed_for_determinism(game_type: str = "default"):
    """Seed all RNGs for deterministic behavior."""
    seed = get_game_seed(game_type)
    golden_seed_manager.seed_all_generators(seed)
    return seed

def get_holdout_seeds() -> List[int]:
    """Get hold-out seeds [444, 555] for V9 parametric generator testing."""
    return HOLDOUT_SEEDS.copy()

def get_all_seeds() -> List[int]:
    """Get all seeds including hold-out seeds."""
    return ALL_SEEDS.copy()

def create_holdout_manager() -> GoldenSeedManager:
    """Create seed manager with hold-out seeds included."""
    return GoldenSeedManager(include_holdout=True)

# Validation function to ensure determinism
def validate_determinism(game_type: str, num_trials: int = 3) -> bool:
    """
    Validate that the same seed produces identical results.
    
    Args:
        game_type: Type of game to validate
        num_trials: Number of trials to run for validation
        
    Returns:
        True if all trials produce identical results
    """
    seed = get_game_seed(game_type)
    results = []
    
    for _ in range(num_trials):
        with golden_seed_manager.create_deterministic_context(seed):
            # Generate some random values to test determinism
            result = {
                'random_int': random.randint(1, 1000),
                'random_float': random.random(),
                'numpy_int': int(np.random.randint(1, 1000)),
                'numpy_float': float(np.random.random())
            }
            results.append(result)
    
    # Check all results are identical
    first_result = results[0]
    return all(result == first_result for result in results[1:])

if __name__ == "__main__":
    # Test golden seeds functionality
    print("Golden Seeds Configuration Test")
    print(f"Golden seeds: {GOLDEN_SEEDS}")
    print(f"Hold-out seeds: {HOLDOUT_SEEDS}")
    print(f"All seeds: {ALL_SEEDS}")
    print()
    
    # Test seed rotation
    manager = GoldenSeedManager()
    print("Seed rotation test:")
    for i in range(6):  # More than the number of golden seeds
        seed = manager.get_seed(f"game_{i}")
        print(f"  Game {i}: seed = {seed}")
    print()
    
    # Test game-specific seeds (should be consistent)
    print("Game-specific seed test:")
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    for game in games:
        seed = get_game_seed(game)
        print(f"  {game}: seed = {seed}")
    print()
    
    # Test determinism validation
    print("Determinism validation test:")
    for game in games[:3]:  # Test a few games
        is_deterministic = validate_determinism(game)
        status = "✓" if is_deterministic else "✗"
        print(f"  {game}: {status} {'deterministic' if is_deterministic else 'non-deterministic'}")
    print()
    
    # Test hold-out seed manager
    print("Hold-out seed manager test:")
    holdout_manager = create_holdout_manager()
    for i in range(7):  # Test more than available seeds
        seed = holdout_manager.get_seed(f"test_{i}")
        print(f"  Test {i}: seed = {seed}")
    print()
    
    print("V9 parametric generator hold-out seeds ready!")
    print("Golden seeds configuration validated!")