"""
Battleship Parametric Generator

Implements parametric generation for Battleship-POMDP game with:
- Parameter vector φ = (grid_size, ship_count, hit_noise, fog_density)
- Difficulty surrogate d(φ) based on search space and uncertainty
- Memory load surrogate m(φ) (token estimates)
- Solvability proofs via oracle consistency

As per TODO.md Step 2: Battleship parametrization with grid_size=board_dimensions,
ship_count=fleet_size, hit_noise=stochastic_hit_rate, fog_density=visibility_reduction
"""

import math
import random
from typing import Dict, Any, Tuple, List, Set
from dataclasses import dataclass

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance,
    SolvabilityProof, GameType
)
from games.battleship.spec import BattleshipGame, BattleshipState, Ship
from games.golden_seeds import DeterministicContext


@dataclass
class BattleshipParameters:
    """
    Battleship parameter vector φ = (grid_size, ship_count, hit_noise, fog_density).
    
    - grid_size: Board dimensions N×N (6-12)
    - ship_count: Number of ships in fleet (3-8)
    - hit_noise: Stochastic hit probability (0.7-1.0)
    - fog_density: Visibility reduction factor (0.0-0.4)
    """
    grid_size: int      # Board dimensions N×N (6-12)  
    ship_count: int     # Fleet size (3-8)
    hit_noise: float    # Hit probability (0.7-1.0)
    fog_density: float  # Visibility reduction (0.0-0.4)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.BATTLESHIP,
            parameters={
                'grid_size': self.grid_size,
                'ship_count': self.ship_count,
                'hit_noise': self.hit_noise,
                'fog_density': self.fog_density
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'BattleshipParameters':
        """Create from generic ParameterVector."""
        return cls(
            grid_size=params.get_parameter('grid_size'),
            ship_count=params.get_parameter('ship_count'),
            hit_noise=params.get_parameter('hit_noise'),
            fog_density=params.get_parameter('fog_density')
        )


class BattleshipParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for Battleship-POMDP game.
    
    Generates Battleship instances with controllable difficulty
    via parameter vector φ = (grid_size, ship_count, hit_noise, fog_density).
    """
    
    def __init__(self):
        super().__init__(GameType.BATTLESHIP)
        
        # Standard ship types with sizes
        self.ship_types = [
            ("carrier", 5),
            ("battleship", 4), 
            ("cruiser", 3),
            ("submarine", 3),
            ("destroyer", 2),
            ("patrol", 2),
            ("corvette", 1),
            ("frigate", 3)
        ]
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default Battleship parameters."""
        return ParameterVector(
            game_type=GameType.BATTLESHIP,
            parameters={
                'grid_size': 8,      # Standard 8×8 grid
                'ship_count': 5,     # Classic fleet size
                'hit_noise': 0.95,   # 95% hit accuracy
                'fog_density': 0.1   # 10% visibility reduction
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate Battleship parameters."""
        if params.game_type != GameType.BATTLESHIP:
            return False
        
        try:
            grid_size = params.get_parameter('grid_size')
            ship_count = params.get_parameter('ship_count')
            hit_noise = params.get_parameter('hit_noise')
            fog_density = params.get_parameter('fog_density')
            
            # Validate ranges
            if not (6 <= grid_size <= 12):
                return False
            if not (3 <= ship_count <= 8):
                return False
            if not (0.7 <= hit_noise <= 1.0):
                return False
            if not (0.0 <= fog_density <= 0.4):
                return False
            
            # Check feasibility: ships must fit on grid
            min_ship_cells = ship_count * 2  # Minimum if all size-2 ships
            available_cells = grid_size * grid_size
            if min_ship_cells > available_cells * 0.5:  # Max 50% coverage
                return False
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate Battleship instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (grid_size, ship_count, hit_noise, fog_density)
            seed: Deterministic seed
            
        Returns:
            Generated Battleship instance with witness
        """
        # Extract parameters
        battleship_params = BattleshipParameters.from_parameter_vector(params)
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Create parametric game
            game = ParametricBattleshipGame(
                grid_size=battleship_params.grid_size,
                ship_count=battleship_params.ship_count,
                hit_probability=battleship_params.hit_noise,
                fog_density=battleship_params.fog_density,
                seed=seed
            )
            
            # Generate ship fleet
            fleet = self._generate_fleet(battleship_params)
            
            # Create initial state
            initial_state = game.create_initial_state(fleet)
            
            # Compute optimal solution for oracle
            optimal_solution = self._compute_optimal_solution(
                battleship_params.grid_size, fleet
            )
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.BATTLESHIP,
            instance_data={
                'game': game,
                'initial_state': initial_state,
                'fleet': fleet,
                'parameters': battleship_params
            },
            oracle_data={
                'fleet': fleet,
                'grid_size': battleship_params.grid_size,
                'optimal_solution': optimal_solution,
                'ship_positions': {ship.name: ship.positions for ship in fleet}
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
        Compute difficulty surrogate d(φ) for Battleship search complexity.
        
        Difficulty increases with:
        - Grid size (exponential search space)
        - Ship count (more targets to find)
        - Lower hit noise (harder to confirm hits)
        - Higher fog density (reduced visibility)
        """
        grid_size = params.get_parameter('grid_size')
        ship_count = params.get_parameter('ship_count')
        hit_noise = params.get_parameter('hit_noise')
        fog_density = params.get_parameter('fog_density')
        
        # Base difficulty: search space complexity
        search_space = grid_size * grid_size
        base_difficulty = math.log(search_space) * ship_count
        
        # Grid size effect: quadratic growth in search space
        grid_penalty = (grid_size - 6) ** 1.5
        
        # Ship count effect: more ships = more search required
        ship_penalty = (ship_count - 3) * 2
        
        # Hit noise penalty: lower accuracy makes confirmation harder
        hit_accuracy = hit_noise
        noise_penalty = 5.0 * (1.0 - hit_accuracy)
        
        # Fog penalty: reduced visibility increases uncertainty
        fog_penalty = 8.0 * fog_density
        
        total_difficulty = (
            base_difficulty + grid_penalty + ship_penalty + 
            noise_penalty + fog_penalty
        )
        
        return total_difficulty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Memory scales with grid size and tracking requirements.
        """
        grid_size = params.get_parameter('grid_size')
        ship_count = params.get_parameter('ship_count')
        
        # Base tokens for game state
        base_tokens = 200
        
        # Grid representation: each cell ~5 tokens (position + state)
        grid_tokens = (grid_size * grid_size) * 5
        
        # Ship tracking: each ship ~30 tokens
        ship_tokens = ship_count * 30
        
        # Probe history: up to grid_size^2 probes possible
        max_probes = grid_size * grid_size
        probe_history_tokens = max_probes * 8  # Each probe record
        
        # Belief state tracking (POMDP uncertainty)
        # Tracks probability distributions over ship positions
        belief_tokens = (grid_size * grid_size * ship_count) // 4  # Compressed
        
        # Search state (for AI planning)
        search_tokens = ship_count * 50
        
        total_tokens = (
            base_tokens + grid_tokens + ship_tokens + 
            probe_history_tokens + belief_tokens + search_tokens
        )
        
        return int(total_tokens)
    
    def _generate_fleet(self, params: BattleshipParameters) -> List[Ship]:
        """Generate ship fleet with specified count and grid constraints."""
        grid_size = params.grid_size
        ship_count = params.ship_count
        
        # Select ship types
        available_ships = self.ship_types.copy()
        random.shuffle(available_ships)
        
        fleet = []
        placed_positions = set()
        
        for i in range(ship_count):
            # Select ship type
            if i < len(available_ships):
                ship_name, ship_size = available_ships[i]
            else:
                # Fallback to smaller ships
                ship_name, ship_size = f"ship_{i}", random.randint(1, 3)
            
            # Try to place ship
            max_attempts = 100
            placed = False
            
            for attempt in range(max_attempts):
                # Random position and orientation
                if random.random() < 0.5:  # Horizontal
                    x = random.randint(0, grid_size - ship_size)
                    y = random.randint(0, grid_size - 1)
                    positions = [(x + j, y) for j in range(ship_size)]
                else:  # Vertical
                    x = random.randint(0, grid_size - 1)
                    y = random.randint(0, grid_size - ship_size)
                    positions = [(x, y + j) for j in range(ship_size)]
                
                # Check for overlaps
                if not any(pos in placed_positions for pos in positions):
                    # Place ship
                    ship = Ship(
                        name=ship_name,
                        size=ship_size,
                        positions=positions,
                        hits=set()
                    )
                    fleet.append(ship)
                    placed_positions.update(positions)
                    placed = True
                    break
            
            if not placed:
                # Fallback: place smaller ship
                ship = Ship(
                    name=f"fallback_{i}",
                    size=1,
                    positions=[(random.randint(0, grid_size-1), random.randint(0, grid_size-1))],
                    hits=set()
                )
                if ship.positions[0] not in placed_positions:
                    fleet.append(ship)
                    placed_positions.update(ship.positions)
        
        return fleet
    
    def _compute_optimal_solution(self, grid_size: int, fleet: List[Ship]) -> Dict[str, Any]:
        """
        Compute optimal solution strategy for oracle verification.
        
        Returns theoretical minimum probes needed to find all ships.
        """
        total_ship_cells = sum(ship.size for ship in fleet)
        total_cells = grid_size * grid_size
        
        # Theoretical minimum probes (perfect efficiency)
        min_probes_theory = total_ship_cells
        
        # Practical minimum (accounting for search strategy)
        # Need to probe until all ships found, plus some exploration
        min_probes_practical = total_ship_cells + (len(fleet) * 2)
        
        # Maximum probes (worst case search)
        max_probes = total_cells - total_ship_cells + 1
        
        return {
            'total_ship_cells': total_ship_cells,
            'min_probes_theory': min_probes_theory,
            'min_probes_practical': min_probes_practical,
            'max_probes': max_probes,
            'fleet_size': len(fleet),
            'search_efficiency': total_ship_cells / total_cells
        }
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Verifies that all ships can be found within reasonable probe count.
        """
        try:
            fleet = instance.oracle_data['fleet']
            grid_size = instance.oracle_data['grid_size']
            optimal_solution = instance.oracle_data['optimal_solution']
            
            # Basic solvability checks
            total_ship_cells = sum(ship.size for ship in fleet)
            total_cells = grid_size * grid_size
            
            # Check fleet fits on grid
            if total_ship_cells > total_cells * 0.6:  # Max 60% coverage
                return {
                    'solvable': False,
                    'reason': 'Fleet too large for grid',
                    'coverage': total_ship_cells / total_cells
                }
            
            # Check ship positions are valid
            all_positions = set()
            for ship in fleet:
                for pos in ship.positions:
                    x, y = pos
                    if not (0 <= x < grid_size and 0 <= y < grid_size):
                        return {
                            'solvable': False,
                            'reason': 'Ship position out of bounds',
                            'invalid_position': pos
                        }
                    if pos in all_positions:
                        return {
                            'solvable': False,
                            'reason': 'Overlapping ships',
                            'overlap_position': pos
                        }
                    all_positions.add(pos)
            
            # Verify optimal solution is reasonable
            min_probes = optimal_solution['min_probes_practical']
            max_probes = optimal_solution['max_probes']
            
            solvable = min_probes <= max_probes and min_probes > 0
            
            return {
                'solvable': solvable,
                'fleet_size': len(fleet),
                'total_ship_cells': total_ship_cells,
                'grid_coverage': total_ship_cells / total_cells,
                'min_probes': min_probes,
                'max_probes': max_probes,
                'search_efficiency': optimal_solution['search_efficiency']
            }
            
        except Exception as e:
            return {
                'solvable': False,
                'error': str(e),
                'fleet_size': 0
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration.""" 
        return {
            'grid_size': [6, 8, 10],                    # Board sizes
            'ship_count': [3, 5, 7],                    # Fleet sizes
            'hit_noise': [0.8, 0.9, 1.0],              # Hit accuracy
            'fog_density': [0.0, 0.1, 0.2, 0.3]        # Visibility
        }


class ParametricBattleshipGame(BattleshipGame):
    """
    Extended Battleship game with parametric generation capabilities.
    
    Adds control over hit probability and fog density.
    """
    
    def __init__(self, grid_size: int = 8, ship_count: int = 5,
                 hit_probability: float = 1.0, fog_density: float = 0.0,
                 seed: int = None):
        # Initialize with custom grid size
        self.grid_size = grid_size
        self.max_probes = grid_size * grid_size // 2  # Reasonable probe limit
        self.hit_probability = hit_probability
        self.fog_density = fog_density
        
        if seed is not None:
            random.seed(seed)
    
    def create_initial_state(self, fleet: List[Ship]) -> BattleshipState:
        """Create initial state with parametric fleet."""
        return BattleshipState(
            grid_size=self.grid_size,
            ships=fleet,
            probes=[],
            hits=[],
            misses=[],
            game_over=False,
            won=False,
            max_probes=self.max_probes
        )
    
    def make_probe(self, state: BattleshipState, x: int, y: int) -> Tuple[BattleshipState, str]:
        """
        Make a probe with stochastic hits and fog effects.
        
        Returns:
            (new_state, probe_result)
        """
        if state.game_over:
            raise ValueError("Game is already over")
        
        if (x, y) in state.probes:
            raise ValueError(f"Position ({x}, y) already probed")
        
        # Apply fog density - some probes may be obscured
        if random.random() < self.fog_density:
            # Fog obscures result - return uncertain
            new_state = BattleshipState(
                grid_size=state.grid_size,
                ships=state.ships,
                probes=state.probes + [(x, y)],
                hits=state.hits,
                misses=state.misses,
                game_over=state.game_over,
                won=state.won,
                max_probes=state.max_probes
            )
            return new_state, "obscured"
        
        # Check for ship hit
        hit_ship = None
        for ship in state.ships:
            if (x, y) in ship.positions:
                hit_ship = ship
                break
        
        if hit_ship:
            # Apply hit noise - hits may miss due to stochastic mechanics
            if random.random() <= self.hit_probability:
                # Successful hit
                hit_ship.hits.add((x, y))
                new_hits = state.hits + [(x, y)]
                new_misses = state.misses
                result = "hit"
            else:
                # Hit missed due to noise
                new_hits = state.hits
                new_misses = state.misses + [(x, y)]
                result = "miss"
        else:
            # Miss
            new_hits = state.hits
            new_misses = state.misses + [(x, y)]
            result = "miss"
        
        # Check win condition
        all_ships_sunk = all(ship.is_sunk for ship in state.ships)
        game_over = all_ships_sunk or len(state.probes) + 1 >= state.max_probes
        
        new_state = BattleshipState(
            grid_size=state.grid_size,
            ships=state.ships,
            probes=state.probes + [(x, y)],
            hits=new_hits,
            misses=new_misses,
            game_over=game_over,
            won=all_ships_sunk,
            max_probes=state.max_probes
        )
        
        return new_state, result


# Register the Battleship generator
from games.parametric_generator import registry
battleship_generator = BattleshipParametricGenerator()
registry.register(battleship_generator)


if __name__ == "__main__":
    # Test Battleship parametric generator
    print("Battleship Parametric Generator Test")
    
    generator = BattleshipParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 13579
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    
    fleet = instance.instance_data['fleet']
    print(f"Fleet size: {len(fleet)} ships")
    total_cells = sum(ship.size for ship in fleet)
    print(f"Total ship cells: {total_cells}")
    
    # Test oracle
    oracle_result = generator._run_oracle_check(instance)
    print(f"Oracle solvable: {oracle_result['solvable']}")
    print(f"Grid coverage: {oracle_result.get('grid_coverage', 0):.2%}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\nParameter grid: {len(param_grid)} combinations")
    
    # Test varying difficulty
    print("\nTesting parameter variations...")
    test_params = [
        ParameterVector(GameType.BATTLESHIP, {
            'grid_size': 6, 'ship_count': 3, 'hit_noise': 1.0, 'fog_density': 0.0
        }),  # Easy
        ParameterVector(GameType.BATTLESHIP, {
            'grid_size': 10, 'ship_count': 7, 'hit_noise': 0.8, 'fog_density': 0.3
        })   # Hard
    ]
    
    for i, params in enumerate(test_params):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Config[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Config[{i}]: Invalid parameters")
    
    print("\nBattleship parametric generator test completed!")