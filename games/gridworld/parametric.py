"""
Gridworld Parametric Generator

Implements parametric generation for Key-Door Gridworld game with:
- Parameter vector φ = (grid_size, door_density, key_distance, maze_complexity)
- Difficulty surrogate d(φ) based on path planning and spatial reasoning
- Memory load surrogate m(φ) (token estimates)
- Solvability proofs via oracle consistency

As per TODO.md Step 2: Gridworld parametrization with grid_size=world_dimensions,
door_density=locked_door_frequency, key_distance=key_accessibility_factor
"""

import math
import random
from typing import Dict, Any, Tuple, List, Set
from dataclasses import dataclass

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance,
    SolvabilityProof, GameType
)
from games.gridworld.spec import GridworldGame, GridworldState
from games.golden_seeds import DeterministicContext


@dataclass
class GridworldParameters:
    """
    Gridworld parameter vector φ = (grid_size, door_density, key_distance, maze_complexity).
    
    - grid_size: World dimensions N×N (5-15)
    - door_density: Locked doors per 100 cells (0.05-0.25) 
    - key_distance: Average distance from key to door (0.3-0.8)
    - maze_complexity: Wall/obstacle density (0.0-0.3)
    """
    grid_size: int          # World dimensions N×N (5-15)
    door_density: float     # Doors per cell (0.05-0.25) 
    key_distance: float     # Key placement distance factor (0.3-0.8)
    maze_complexity: float  # Wall density (0.0-0.3)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.GRIDWORLD,
            parameters={
                'grid_size': self.grid_size,
                'door_density': self.door_density,
                'key_distance': self.key_distance,
                'maze_complexity': self.maze_complexity
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'GridworldParameters':
        """Create from generic ParameterVector."""
        return cls(
            grid_size=params.get_parameter('grid_size'),
            door_density=params.get_parameter('door_density'),
            key_distance=params.get_parameter('key_distance'),
            maze_complexity=params.get_parameter('maze_complexity')
        )


class GridworldParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for Key-Door Gridworld game.
    
    Generates gridworld instances with controllable spatial complexity
    via parameter vector φ = (grid_size, door_density, key_distance, maze_complexity).
    """
    
    def __init__(self):
        super().__init__(GameType.GRIDWORLD)
        
        # Key and door types
        self.key_types = [
            "red_key", "blue_key", "green_key", "yellow_key",
            "silver_key", "gold_key", "crystal_key", "magic_key"
        ]
        
        # Clue templates for hint generation
        self.clue_templates = [
            "{color} gleams in the {direction} {landmark}",
            "{color} sparkles near the {landmark}",
            "The {color} treasure lies {direction} of here",
            "Seek {color} where {landmark} meets {direction}",
            "{color} shines in the distant {direction}"
        ]
        
        self.directions = ["north", "south", "east", "west", "northern", "southern", "eastern", "western"]
        self.landmarks = ["shadows", "heights", "corner", "wall", "chamber", "passage"]
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default Gridworld parameters."""
        return ParameterVector(
            game_type=GameType.GRIDWORLD,
            parameters={
                'grid_size': 8,          # 8×8 grid
                'door_density': 0.1,     # 10% door coverage
                'key_distance': 0.5,     # Medium key distance
                'maze_complexity': 0.1   # Light maze structure
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate Gridworld parameters."""
        if params.game_type != GameType.GRIDWORLD:
            return False
        
        try:
            grid_size = params.get_parameter('grid_size')
            door_density = params.get_parameter('door_density')
            key_distance = params.get_parameter('key_distance')
            maze_complexity = params.get_parameter('maze_complexity')
            
            # Validate ranges
            if not (5 <= grid_size <= 15):
                return False
            if not (0.05 <= door_density <= 0.25):
                return False
            if not (0.3 <= key_distance <= 0.8):
                return False
            if not (0.0 <= maze_complexity <= 0.3):
                return False
            
            # Check feasibility: total obstacles shouldn't exceed 50%
            total_obstacle_density = door_density + maze_complexity
            if total_obstacle_density > 0.5:
                return False
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate Gridworld instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (grid_size, door_density, key_distance, maze_complexity)
            seed: Deterministic seed
            
        Returns:
            Generated Gridworld instance with witness
        """
        # Extract parameters
        gridworld_params = GridworldParameters.from_parameter_vector(params)
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Create parametric game
            game = ParametricGridworldGame(
                grid_size=(gridworld_params.grid_size, gridworld_params.grid_size),
                seed=seed
            )
            
            # Generate world layout
            world_layout = self._generate_world_layout(gridworld_params)
            
            # Create initial state with layout
            initial_state = game.create_parametric_state(world_layout)
            
            # Compute solution path for oracle
            solution_path = self._compute_solution_path(world_layout, gridworld_params)
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.GRIDWORLD,
            instance_data={
                'game': game,
                'initial_state': initial_state,
                'world_layout': world_layout,
                'parameters': gridworld_params
            },
            oracle_data={
                'world_layout': world_layout,
                'solution_path': solution_path,
                'grid_size': gridworld_params.grid_size,
                'solvable': solution_path is not None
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
        Compute difficulty surrogate d(φ) for Gridworld spatial complexity.
        
        Difficulty increases with:
        - Grid size (larger search space)
        - Door density (more locked passages)
        - Key distance (longer detours required)
        - Maze complexity (more obstacles and paths)
        """
        grid_size = params.get_parameter('grid_size')
        door_density = params.get_parameter('door_density')
        key_distance = params.get_parameter('key_distance')
        maze_complexity = params.get_parameter('maze_complexity')
        
        # Base difficulty: spatial search complexity
        search_space = grid_size * grid_size
        base_difficulty = math.log(search_space)
        
        # Grid size effect: quadratic growth in navigation complexity
        grid_penalty = (grid_size - 5) ** 1.2
        
        # Door density: more doors = more key-finding required
        door_penalty = 20 * door_density * grid_size
        
        # Key distance: farther keys require longer detours
        distance_penalty = 15 * key_distance * grid_size
        
        # Maze complexity: walls create navigation challenges
        maze_penalty = 25 * maze_complexity * search_space / 100
        
        # Interaction effects: doors + maze + distance compound difficulty
        interaction_penalty = 5 * door_density * key_distance * maze_complexity * grid_size
        
        total_difficulty = (
            base_difficulty + grid_penalty + door_penalty + 
            distance_penalty + maze_penalty + interaction_penalty
        )
        
        return total_difficulty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Memory scales with grid size and spatial tracking requirements.
        """
        grid_size = params.get_parameter('grid_size')
        door_density = params.get_parameter('door_density')
        maze_complexity = params.get_parameter('maze_complexity')
        
        # Base tokens for game state
        base_tokens = 150
        
        # Grid representation: each cell ~8 tokens (position + contents + visibility)
        grid_tokens = (grid_size * grid_size) * 8
        
        # Door and key tracking
        num_doors = max(1, int(door_density * grid_size * grid_size))
        door_tokens = num_doors * 25  # Door state and key requirements
        key_tokens = num_doors * 20   # Key locations and inventory
        
        # Wall/obstacle tracking
        num_walls = int(maze_complexity * grid_size * grid_size)
        wall_tokens = num_walls * 5
        
        # Navigation state (position, path history, goals)
        navigation_tokens = 200
        
        # Clue and hint system
        clue_tokens = num_doors * 15  # Clues for key locations
        
        # Spatial reasoning (path planning, distance calculations)
        planning_tokens = grid_size * 30
        
        total_tokens = (
            base_tokens + grid_tokens + door_tokens + key_tokens + 
            wall_tokens + navigation_tokens + clue_tokens + planning_tokens
        )
        
        return int(total_tokens)
    
    def _generate_world_layout(self, params: GridworldParameters) -> Dict[str, Any]:
        """
        Generate world layout with doors, keys, walls, and clues.
        
        Returns dictionary containing all world elements and their positions.
        """
        grid_size = params.grid_size
        door_density = params.door_density
        key_distance = params.key_distance
        maze_complexity = params.maze_complexity
        
        # Calculate quantities
        total_cells = grid_size * grid_size
        num_doors = max(1, int(door_density * total_cells))
        num_walls = int(maze_complexity * total_cells)
        
        # Initialize layout (JSON-serializable)
        layout = {
            'grid_size': [grid_size, grid_size],
            'doors': {},      # pos -> key_type
            'keys': {},       # pos -> key_type
            'walls': [],      # list of wall positions
            'clues': {},      # pos -> clue_text
            'start_pos': [0, 0],
            'goal_pos': [grid_size - 1, grid_size - 1]
        }
        
        # Place walls first (maze structure)
        available_positions = [(x, y) for x in range(grid_size) for y in range(grid_size)]
        available_positions.remove(tuple(layout['start_pos']))
        available_positions.remove(tuple(layout['goal_pos']))
        
        if num_walls > 0:
            wall_positions = random.sample(available_positions, min(num_walls, len(available_positions)))
            layout['walls'] = [list(pos) for pos in wall_positions]
            
            # Remove wall positions from available
            for pos in wall_positions:
                if pos in available_positions:
                    available_positions.remove(pos)
        
        # Place doors
        door_positions = random.sample(available_positions, min(num_doors, len(available_positions)))
        door_key_pairs = []
        
        for i, door_pos in enumerate(door_positions):
            key_type = self.key_types[i % len(self.key_types)]
            layout['doors'][f"{door_pos[0]},{door_pos[1]}"] = key_type
            door_key_pairs.append((door_pos, key_type))
            
            # Remove door position from available
            available_positions.remove(door_pos)
        
        # Place keys with distance constraint
        for door_pos, key_type in door_key_pairs:
            # Calculate target distance for key placement
            max_distance = grid_size * 1.4  # Diagonal distance
            target_distance = key_distance * max_distance
            
            # Find positions within distance range
            valid_key_positions = []
            for pos in available_positions:
                distance = self._manhattan_distance(door_pos, pos)
                if target_distance * 0.7 <= distance <= target_distance * 1.3:
                    valid_key_positions.append(pos)
            
            # If no valid positions, use any available
            if not valid_key_positions:
                valid_key_positions = available_positions[:10]  # Limit search
            
            if valid_key_positions:
                key_pos = random.choice(valid_key_positions)
                layout['keys'][f"{key_pos[0]},{key_pos[1]}"] = key_type
                available_positions.remove(key_pos)
                
                # Generate clue for key location
                clue_pos = self._find_clue_position(door_pos, key_pos, available_positions)
                if clue_pos:
                    clue_text = self._generate_clue(key_type, key_pos, clue_pos, grid_size)
                    layout['clues'][f"{clue_pos[0]},{clue_pos[1]}"] = clue_text
                    if clue_pos in available_positions:
                        available_positions.remove(clue_pos)
        
        return layout
    
    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """Calculate Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _find_clue_position(self, door_pos: Tuple[int, int], key_pos: Tuple[int, int], 
                          available_positions: List[Tuple[int, int]]) -> Tuple[int, int]:
        """Find good position for clue about key location."""
        if not available_positions:
            return None
        
        # Prefer positions roughly between door and key
        mid_x = (door_pos[0] + key_pos[0]) // 2
        mid_y = (door_pos[1] + key_pos[1]) // 2
        
        best_pos = None
        best_distance = float('inf')
        
        for pos in available_positions[:20]:  # Limit search
            distance = abs(pos[0] - mid_x) + abs(pos[1] - mid_y)
            if distance < best_distance:
                best_distance = distance
                best_pos = pos
        
        return best_pos or random.choice(available_positions[:5])
    
    def _generate_clue(self, key_type: str, key_pos: Tuple[int, int], 
                      clue_pos: Tuple[int, int], grid_size: int) -> str:
        """Generate contextual clue about key location."""
        key_color = key_type.split('_')[0]  # Extract color from "red_key"
        
        # Determine relative direction from clue to key
        dx = key_pos[0] - clue_pos[0]
        dy = key_pos[1] - clue_pos[1]
        
        if abs(dx) > abs(dy):
            direction = "eastern" if dx > 0 else "western"
        else:
            direction = "southern" if dy > 0 else "northern"
        
        # Choose random elements
        template = random.choice(self.clue_templates)
        landmark = random.choice(self.landmarks)
        
        return template.format(color=key_color, direction=direction, landmark=landmark)
    
    def _compute_solution_path(self, layout: Dict[str, Any], 
                             params: GridworldParameters) -> List[Tuple[int, int]]:
        """
        Compute solution path using BFS to verify solvability.
        
        Returns shortest path to goal considering key collection.
        """
        from collections import deque
        
        grid_size = params.grid_size
        start_pos = tuple(layout['start_pos'])
        goal_pos = tuple(layout['goal_pos'])
        doors = layout['doors']
        keys = layout['keys']
        walls = set([tuple(wall) for wall in layout['walls']])  # Convert back to set of tuples for efficiency
        
        # State: (position, collected_keys_frozenset)
        start_state = (start_pos, frozenset())
        goal_reached = False
        
        queue = deque([(start_state, [])])  # (state, path)
        visited = {start_state}
        
        while queue:
            (current_pos, collected_keys), path = queue.popleft()
            
            # Check if reached goal
            if current_pos == goal_pos:
                goal_reached = True
                return path + [list(current_pos)]
            
            # Explore neighbors
            x, y = current_pos
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                new_x, new_y = x + dx, y + dy
                new_pos = (new_x, new_y)
                
                # Check bounds
                if not (0 <= new_x < grid_size and 0 <= new_y < grid_size):
                    continue
                
                # Check walls
                if new_pos in walls:
                    continue
                
                # Check doors
                door_key = f"{new_pos[0]},{new_pos[1]}"
                if door_key in doors:
                    required_key = doors[door_key]
                    if required_key not in collected_keys:
                        continue  # Can't pass through door
                
                # Collect key if present
                new_collected_keys = collected_keys
                key_key = f"{new_pos[0]},{new_pos[1]}"
                if key_key in keys:
                    key_type = keys[key_key]
                    new_collected_keys = collected_keys | {key_type}
                
                new_state = (new_pos, new_collected_keys)
                
                if new_state not in visited:
                    visited.add(new_state)
                    queue.append((new_state, path + [list(current_pos)]))
        
        return None  # No solution found
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Verifies that goal is reachable with key collection.
        """
        try:
            layout = instance.oracle_data['world_layout']
            solution_path = instance.oracle_data['solution_path']
            grid_size = instance.oracle_data['grid_size']
            
            # Basic checks
            if solution_path is None:
                return {
                    'solvable': False,
                    'reason': 'No path found to goal',
                    'path_length': 0
                }
            
            # Verify path is valid
            start_pos = layout['start_pos']
            goal_pos = layout['goal_pos']
            
            if not solution_path:
                return {
                    'solvable': False,
                    'reason': 'Empty solution path',
                    'path_length': 0
                }
            
            # Check path starts and ends correctly
            if solution_path[0] != start_pos:
                return {
                    'solvable': False,
                    'reason': 'Path does not start at start position',
                    'expected_start': start_pos,
                    'actual_start': solution_path[0]
                }
            
            if solution_path[-1] != goal_pos:
                return {
                    'solvable': False,
                    'reason': 'Path does not reach goal',
                    'expected_goal': goal_pos,
                    'actual_end': solution_path[-1]
                }
            
            # Count required resources
            doors_count = len(layout['doors'])
            keys_count = len(layout['keys'])
            walls_count = len(layout['walls'])
            clues_count = len(layout['clues'])
            
            return {
                'solvable': True,
                'path_length': len(solution_path),
                'doors_count': doors_count,
                'keys_count': keys_count,
                'walls_count': walls_count,
                'clues_count': clues_count,
                'grid_coverage': (doors_count + keys_count + walls_count) / (grid_size * grid_size)
            }
            
        except Exception as e:
            return {
                'solvable': False,
                'error': str(e),
                'path_length': 0
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration."""
        return {
            'grid_size': [5, 8, 10, 12],                      # World sizes
            'door_density': [0.05, 0.1, 0.15, 0.2],          # Door frequency  
            'key_distance': [0.3, 0.5, 0.7],                 # Key placement
            'maze_complexity': [0.0, 0.1, 0.2]               # Wall density
        }


class ParametricGridworldGame(GridworldGame):
    """
    Extended Gridworld game with parametric world generation.
    """
    
    def __init__(self, grid_size: Tuple[int, int] = (8, 8), seed: int = None):
        super().__init__(grid_size=grid_size, seed=seed)
    
    def create_parametric_state(self, layout: Dict[str, Any]) -> GridworldState:
        """Create initial state from parametric layout."""
        return GridworldState(
            grid_size=layout['grid_size'],
            player_pos=layout['start_pos'],
            inventory={},
            notes=[],
            doors=layout['doors'],
            keys=layout['keys'],
            clues=layout['clues'],
            goal_pos=layout['goal_pos'],
            goal_reached=False
        )


# Register the Gridworld generator
from games.parametric_generator import registry
gridworld_generator = GridworldParametricGenerator()
registry.register(gridworld_generator)


if __name__ == "__main__":
    # Test Gridworld parametric generator
    print("Gridworld Parametric Generator Test")
    
    generator = GridworldParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 24680
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    
    layout = instance.instance_data['world_layout']
    print(f"Grid size: {layout['grid_size']}")
    print(f"Doors: {len(layout['doors'])}")
    print(f"Keys: {len(layout['keys'])}")
    print(f"Walls: {len(layout['walls'])}")
    print(f"Clues: {len(layout['clues'])}")
    
    # Test oracle
    oracle_result = generator._run_oracle_check(instance)
    print(f"Oracle solvable: {oracle_result['solvable']}")
    if oracle_result['solvable']:
        print(f"Solution path length: {oracle_result['path_length']}")
        print(f"Grid coverage: {oracle_result.get('grid_coverage', 0):.2%}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\nParameter grid: {len(param_grid)} combinations")
    
    # Test varying complexity
    print("\nTesting parameter variations...")
    test_params = [
        ParameterVector(GameType.GRIDWORLD, {
            'grid_size': 5, 'door_density': 0.05, 'key_distance': 0.3, 'maze_complexity': 0.0
        }),  # Simple
        ParameterVector(GameType.GRIDWORLD, {
            'grid_size': 12, 'door_density': 0.2, 'key_distance': 0.7, 'maze_complexity': 0.2
        })   # Complex
    ]
    
    for i, params in enumerate(test_params):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Config[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Config[{i}]: Invalid parameters")
    
    print("\nGridworld parametric generator test completed!")