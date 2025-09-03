"""
Battleship-POMDP Game Specification
Constrained S-Expression Agent System

This game implements a Battleship variant with partial observability.
Players must find hidden ships through probing with stochastic hit mechanics.
State representation uses S-expressions only.
Supports collapse/expand/query operations for cognitive gameplay.
"""

import random
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass, field
from simulator.cost_ledger import CostVector
import hashlib
import json

@dataclass
class Ship:
    """Represents a ship with position and orientation."""
    name: str
    size: int
    positions: List[Tuple[int, int]]
    hits: Set[Tuple[int, int]] = field(default_factory=set)
    
    @property
    def is_sunk(self) -> bool:
        """Check if ship is completely destroyed."""
        return len(self.hits) >= self.size
    
    def to_sexp(self) -> str:
        """Convert ship to S-expression format."""
        pos_list = ' '.join(f"({x} {y})" for x, y in self.positions)
        hits_list = ' '.join(f"({x} {y})" for x, y in self.hits)
        return f"""(ship
  (name {self.name})
  (size {self.size})
  (positions ({pos_list}))
  (hits ({hits_list}))
  (sunk {str(self.is_sunk).lower()}))"""

@dataclass
class BattleshipState:
    """State representation for Battleship game in S-expression format."""
    grid_size: int = 8
    ships: List[Ship] = field(default_factory=list)
    probes: List[Tuple[int, int]] = field(default_factory=list)
    hits: List[Tuple[int, int]] = field(default_factory=list)
    misses: List[Tuple[int, int]] = field(default_factory=list)
    game_over: bool = False
    won: bool = False
    max_probes: int = 30
    
    def to_sexp(self) -> str:
        """Convert state to S-expression format."""
        # Ships are hidden in POMDP version - only show if sunk
        ships_sexp = []
        for ship in self.ships:
            if ship.is_sunk:  # Only reveal sunk ships
                ships_sexp.append(ship.to_sexp())
        
        probes_list = ' '.join(f"({x} {y})" for x, y in self.probes)
        hits_list = ' '.join(f"({x} {y})" for x, y in self.hits)
        misses_list = ' '.join(f"({x} {y})" for x, y in self.misses)
        
        return f"""(state
  (game battleship-pomdp)
  (grid-size {self.grid_size})
  (ships-sunk ({' '.join(ships_sexp)}))
  (probes ({probes_list}))
  (hits ({hits_list}))
  (misses ({misses_list}))
  (game-over {str(self.game_over).lower()})
  (won {str(self.won).lower()})
  (remaining-probes {self.max_probes - len(self.probes)})
  (ships-remaining {sum(1 for ship in self.ships if not ship.is_sunk)}))"""
    
    def get_state_hash(self) -> str:
        """Generate hash of current observable state for caching/indexing."""
        # Only hash observable information (probes, hits, misses)
        state_data = {
            'probes': sorted(self.probes),
            'hits': sorted(self.hits),
            'misses': sorted(self.misses),
            'game_over': self.game_over,
            'won': self.won
        }
        state_str = json.dumps(state_data, sort_keys=True)
        return hashlib.sha256(state_str.encode()).hexdigest()
    
    def get_cell_state(self, x: int, y: int) -> str:
        """Get the observable state of a cell."""
        if (x, y) in self.hits:
            return "hit"
        elif (x, y) in self.misses:
            return "miss"
        elif (x, y) in self.probes:
            return "probed"
        else:
            return "unknown"

class BattleshipGame:
    """
    Battleship-POMDP game implementation with S-expression state.
    
    Features stochastic hit mechanics and partial observability.
    Ships are hidden until completely sunk.
    
    Cognitive operations:
    - collapse: Summarize possible ship configurations
    - expand: Generate specific probe candidates
    - create-index: Index probes by hit/miss patterns  
    - query: Find optimal probe locations
    """
    
    def __init__(self, grid_size: int = 8, max_probes: int = 30, 
                 hit_probability: float = 0.95, seed: Optional[int] = None):
        self.grid_size = grid_size
        self.max_probes = max_probes
        self.hit_probability = hit_probability  # Stochastic hits
        
        # Standard fleet
        self.ship_types = [
            ("Destroyer", 2),
            ("Submarine", 3), 
            ("Cruiser", 3),
            ("Battleship", 4),
            ("Carrier", 5)
        ]
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def generate_fleet(self) -> List[Ship]:
        """Generate random fleet placement."""
        ships = []
        occupied_positions = set()
        
        for name, size in self.ship_types:
            ship = self._place_ship(name, size, occupied_positions)
            if ship:
                ships.append(ship)
                occupied_positions.update(ship.positions)
        
        return ships
    
    def _place_ship(self, name: str, size: int, occupied: Set[Tuple[int, int]]) -> Optional[Ship]:
        """Attempt to place a ship randomly on the grid."""
        max_attempts = 100
        
        for _ in range(max_attempts):
            # Random position and orientation
            horizontal = random.choice([True, False])
            
            if horizontal:
                x = random.randint(0, self.grid_size - size)
                y = random.randint(0, self.grid_size - 1)
                positions = [(x + i, y) for i in range(size)]
            else:
                x = random.randint(0, self.grid_size - 1)
                y = random.randint(0, self.grid_size - size)
                positions = [(x, y + i) for i in range(size)]
            
            # Check if positions are free
            if not any(pos in occupied for pos in positions):
                return Ship(name=name, size=size, positions=positions)
        
        return None  # Failed to place ship
    
    def create_initial_state(self, fleet: Optional[List[Ship]] = None) -> BattleshipState:
        """Create initial game state."""
        if fleet is None:
            fleet = self.generate_fleet()
        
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
    
    def make_probe(self, state: BattleshipState, x: int, y: int) -> Tuple[BattleshipState, CostVector]:
        """
        Make a probe at specified coordinates with stochastic outcome.
        
        Args:
            state: Current game state
            x, y: Probe coordinates
            
        Returns:
            (new_state, cost_of_probe)
        """
        if state.game_over:
            raise ValueError("Game is already over")
        
        if not (0 <= x < state.grid_size and 0 <= y < state.grid_size):
            raise ValueError(f"Probe coordinates ({x}, {y}) out of bounds")
        
        if (x, y) in state.probes:
            raise ValueError(f"Cell ({x}, {y}) already probed")
        
        # Find if probe hits any ship
        hit_ship = None
        for ship in state.ships:
            if (x, y) in ship.positions:
                hit_ship = ship
                break
        
        # Stochastic hit mechanics - even hits can miss with small probability
        if hit_ship and random.random() < self.hit_probability:
            # Hit!
            new_hits = state.hits + [(x, y)]
            new_misses = state.misses.copy()
            
            # Update ship hits
            new_ships = []
            for ship in state.ships:
                if ship == hit_ship:
                    new_ship = Ship(
                        name=ship.name,
                        size=ship.size,
                        positions=ship.positions,
                        hits=ship.hits | {(x, y)}
                    )
                    new_ships.append(new_ship)
                else:
                    new_ships.append(ship)
            
        else:
            # Miss (either no ship or stochastic miss)
            new_hits = state.hits.copy()
            new_misses = state.misses + [(x, y)]
            new_ships = state.ships.copy()
        
        # Update probes
        new_probes = state.probes + [(x, y)]
        
        # Check win condition - all ships sunk
        all_sunk = all(ship.is_sunk for ship in new_ships)
        game_over = all_sunk or len(new_probes) >= state.max_probes
        
        new_state = BattleshipState(
            grid_size=state.grid_size,
            ships=new_ships,
            probes=new_probes,
            hits=new_hits,
            misses=new_misses,
            game_over=game_over,
            won=all_sunk,
            max_probes=state.max_probes
        )
        
        # Cost calculation: higher cost for repeated probes in same area
        base_cost = 50.0  # 50ms per probe
        
        # Penalty for probing near recent probes (lack of exploration)
        nearby_probes = sum(1 for px, py in state.probes[-5:] 
                           if abs(px - x) <= 1 and abs(py - y) <= 1)
        exploration_penalty = nearby_probes * 10.0
        
        cost = CostVector(
            dt=base_cost + exploration_penalty,
            dflops=0.001,  # Minimal computation
            d_dollar=0.01,  # Probe cost
            risk=0.0
        )
        
        return new_state, cost
    
    def get_possible_ship_configurations(self, state: BattleshipState) -> List[Dict[str, Any]]:
        """
        Generate possible ship configurations consistent with observations.
        Used for collapse operations.
        """
        # This is computationally intensive for full implementation
        # For now, return a simplified analysis
        
        unsunk_ships = [ship for ship in state.ships if not ship.is_sunk]
        
        # Analyze hit clusters to infer ship orientations
        hit_clusters = self._analyze_hit_clusters(state.hits)
        
        configurations = []
        for i, cluster in enumerate(hit_clusters):
            config = {
                "cluster_id": i,
                "hits": cluster,
                "possible_orientations": self._infer_orientations(cluster),
                "minimum_ship_size": len(cluster),
                "completion_candidates": self._get_completion_candidates(cluster, state)
            }
            configurations.append(config)
        
        return configurations
    
    def _analyze_hit_clusters(self, hits: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Group hits into connected clusters (likely same ship)."""
        if not hits:
            return []
        
        clusters = []
        remaining_hits = set(hits)
        
        while remaining_hits:
            # Start new cluster with arbitrary hit
            start_hit = next(iter(remaining_hits))
            cluster = [start_hit]
            remaining_hits.remove(start_hit)
            
            # Expand cluster with adjacent hits
            changed = True
            while changed:
                changed = False
                for hit in list(remaining_hits):
                    if any(self._are_adjacent(hit, cluster_hit) for cluster_hit in cluster):
                        cluster.append(hit)
                        remaining_hits.remove(hit)
                        changed = True
            
            clusters.append(cluster)
        
        return clusters
    
    def _are_adjacent(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> bool:
        """Check if two positions are adjacent (orthogonally)."""
        x1, y1 = pos1
        x2, y2 = pos2
        return (abs(x1 - x2) == 1 and y1 == y2) or (x1 == x2 and abs(y1 - y2) == 1)
    
    def _infer_orientations(self, cluster: List[Tuple[int, int]]) -> List[str]:
        """Infer possible ship orientations from hit cluster."""
        if len(cluster) <= 1:
            return ["horizontal", "vertical"]
        
        # Check if all hits are in same row or column
        x_coords = [pos[0] for pos in cluster]
        y_coords = [pos[1] for pos in cluster]
        
        orientations = []
        if len(set(y_coords)) == 1:  # Same row
            orientations.append("horizontal")
        if len(set(x_coords)) == 1:  # Same column
            orientations.append("vertical")
        
        return orientations or ["diagonal"]  # Fallback for irregular clusters
    
    def _get_completion_candidates(self, cluster: List[Tuple[int, int]], 
                                 state: BattleshipState) -> List[Tuple[int, int]]:
        """Get candidate positions to complete a partially hit ship."""
        candidates = []
        
        for x, y in cluster:
            # Check adjacent positions
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                
                # Valid position, not yet probed, within grid
                if (0 <= nx < state.grid_size and 
                    0 <= ny < state.grid_size and
                    (nx, ny) not in state.probes):
                    candidates.append((nx, ny))
        
        return list(set(candidates))  # Remove duplicates
    
    def suggest_next_probe(self, state: BattleshipState, strategy: str = "hunt_target") -> Tuple[int, int]:
        """
        Suggest optimal next probe using specified strategy.
        Used for baseline comparison.
        """
        if strategy == "random":
            return self._random_probe(state)
        elif strategy == "hunt_target":
            return self._hunt_target_probe(state)
        elif strategy == "parity":
            return self._parity_probe(state)
        elif strategy == "probability":
            return self._probability_probe(state)
        else:
            return self._random_probe(state)
    
    def _random_probe(self, state: BattleshipState) -> Tuple[int, int]:
        """Random probe strategy."""
        unprobed = [(x, y) for x in range(state.grid_size) 
                           for y in range(state.grid_size)
                           if (x, y) not in state.probes]
        return random.choice(unprobed) if unprobed else (0, 0)
    
    def _hunt_target_probe(self, state: BattleshipState) -> Tuple[int, int]:
        """Hunt and target strategy - target around hits."""
        # If we have isolated hits, target around them
        hit_clusters = self._analyze_hit_clusters(state.hits)
        
        for cluster in hit_clusters:
            candidates = self._get_completion_candidates(cluster, state)
            if candidates:
                # Priority to candidates that extend existing patterns
                orientations = self._infer_orientations(cluster)
                if "horizontal" in orientations:
                    # Prefer horizontal extensions
                    horizontal_candidates = [
                        (x, y) for x, y in candidates
                        if any(abs(x - hx) == 1 and y == hy for hx, hy in cluster)
                    ]
                    if horizontal_candidates:
                        return random.choice(horizontal_candidates)
                
                return random.choice(candidates)
        
        # No hits to target - hunt mode (parity search)
        return self._parity_probe(state)
    
    def _parity_probe(self, state: BattleshipState) -> Tuple[int, int]:
        """Parity search - checkerboard pattern for efficient hunting."""
        unprobed = [(x, y) for x in range(state.grid_size)
                           for y in range(state.grid_size)
                           if (x, y) not in state.probes]
        
        # Prefer checkerboard positions (even sum of coordinates)
        parity_positions = [(x, y) for x, y in unprobed if (x + y) % 2 == 0]
        
        if parity_positions:
            return random.choice(parity_positions)
        else:
            return random.choice(unprobed) if unprobed else (0, 0)
    
    def _probability_probe(self, state: BattleshipState) -> Tuple[int, int]:
        """Probability-based probe using ship placement likelihood."""
        # Simplified probability calculation
        # In full implementation, this would consider all possible ship placements
        
        unprobed = [(x, y) for x in range(state.grid_size)
                           for y in range(state.grid_size)
                           if (x, y) not in state.probes]
        
        if not unprobed:
            return (0, 0)
        
        # Calculate simple probability based on distance from hits and edges
        best_pos = None
        best_score = -1
        
        for x, y in unprobed:
            score = 0
            
            # Higher probability near existing hits
            for hx, hy in state.hits:
                distance = abs(x - hx) + abs(y - hy)
                if distance == 1:  # Adjacent to hit
                    score += 10
                elif distance == 2:  # One step from hit
                    score += 5
            
            # Prefer central positions (ships more likely in center)
            center_x, center_y = state.grid_size // 2, state.grid_size // 2
            center_distance = abs(x - center_x) + abs(y - center_y)
            score += max(0, 5 - center_distance)
            
            if score > best_score:
                best_score = score
                best_pos = (x, y)
        
        return best_pos or random.choice(unprobed)

def parse_probe_from_sexp(sexp_str: str) -> Tuple[int, int]:
    """Parse a probe from S-expression format."""
    # Simple parser for "(probe x y)" format
    sexp_str = sexp_str.strip()
    if sexp_str.startswith('(probe ') and sexp_str.endswith(')'):
        content = sexp_str[7:-1]  # Remove "(probe " and ")"
        coords = content.split()
        if len(coords) == 2:
            return (int(coords[0]), int(coords[1]))
    
    raise ValueError(f"Invalid probe S-expression: {sexp_str}")

if __name__ == "__main__":
    # Test the Battleship game
    game = BattleshipGame(grid_size=6, seed=42)
    initial_state = game.create_initial_state()
    
    print("Initial state S-expression:")
    print(initial_state.to_sexp())
    print()
    
    # Show actual ship positions for testing (normally hidden)
    print("Actual ship positions (hidden in real game):")
    for ship in initial_state.ships:
        print(f"  {ship.name} ({ship.size}): {ship.positions}")
    print()
    
    # Make some test probes
    current_state = initial_state
    for i in range(8):
        # Use hunt-target strategy
        probe_x, probe_y = game.suggest_next_probe(current_state, "hunt_target")
        print(f"Making probe {i+1}: ({probe_x}, {probe_y})")
        
        new_state, cost = game.make_probe(current_state, probe_x, probe_y)
        
        if (probe_x, probe_y) in new_state.hits:
            print(f"  HIT! Cost: {cost}")
        else:
            print(f"  Miss. Cost: {cost}")
        
        print(f"  Ships remaining: {sum(1 for ship in new_state.ships if not ship.is_sunk)}")
        print(f"  Game over: {new_state.game_over}, Won: {new_state.won}")
        print()
        
        current_state = new_state
        if new_state.game_over:
            break
    
    print("Final state S-expression:")
    print(current_state.to_sexp())