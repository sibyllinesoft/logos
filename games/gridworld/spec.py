"""
Key-Door Gridworld Game Specification
Constrained S-Expression Agent System
"""

import random
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass, field
from simulator.cost_ledger import CostVector
import json

@dataclass
class GridworldState:
    """State for Key-Door gridworld game."""
    grid_size: Tuple[int, int] = (8, 8)
    player_pos: Tuple[int, int] = (0, 0)
    inventory: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    doors: Dict[Tuple[int, int], str] = field(default_factory=dict)  # pos -> key_type
    keys: Dict[Tuple[int, int], str] = field(default_factory=dict)   # pos -> key_type
    clues: Dict[Tuple[int, int], str] = field(default_factory=dict)  # pos -> clue_text
    goal_pos: Tuple[int, int] = (7, 7)
    goal_reached: bool = False
    
    def to_sexp(self) -> str:
        """Convert state to S-expression."""
        inv_sexp = ' '.join(f"({k} {v})" for k, v in self.inventory.items())
        notes_sexp = ' '.join(f'"{note}"' for note in self.notes[-5:])
        
        return f"""(state
  (game key-door-gridworld)
  (grid-size {self.grid_size[0]} {self.grid_size[1]})
  (player-pos {self.player_pos[0]} {self.player_pos[1]})
  (inventory ({inv_sexp}))
  (recent-notes ({notes_sexp}))
  (goal-reached {str(self.goal_reached).lower()}))"""

class GridworldGame:
    """Key-Door gridworld with spatial reasoning and inventory management."""
    
    def __init__(self, grid_size=(8, 8), seed=None):
        self.grid_size = grid_size
        if seed:
            random.seed(seed)
    
    def create_initial_state(self) -> GridworldState:
        """Create initial game state with keys, doors, and clues."""
        state = GridworldState(grid_size=self.grid_size)
        
        # Place doors requiring keys
        state.doors[(3, 3)] = "red_key"
        state.doors[(5, 6)] = "blue_key"
        
        # Place keys in distant locations
        state.keys[(1, 7)] = "red_key"
        state.keys[(7, 1)] = "blue_key"
        
        # Place clues that hint at key locations
        state.clues[(2, 2)] = "Red gleams in the southern shadows"
        state.clues[(6, 5)] = "Blue sparkles in the eastern heights"
        
        return state
    
    def move_player(self, state: GridworldState, direction: str) -> Tuple[GridworldState, CostVector]:
        """Move player in cardinal direction."""
        dx, dy = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[direction]
        new_x = max(0, min(self.grid_size[0] - 1, state.player_pos[0] + dx))
        new_y = max(0, min(self.grid_size[1] - 1, state.player_pos[1] + dy))
        
        new_pos = (new_x, new_y)
        
        # Check for door blocking
        if new_pos in state.doors:
            required_key = state.doors[new_pos]
            if state.inventory.get(required_key, 0) == 0:
                # Can't pass through door
                new_pos = state.player_pos
        
        # Create new state
        new_state = GridworldState(
            grid_size=state.grid_size,
            player_pos=new_pos,
            inventory=state.inventory.copy(),
            notes=state.notes.copy(),
            doors=state.doors,
            keys=state.keys,
            clues=state.clues,
            goal_pos=state.goal_pos,
            goal_reached=(new_pos == state.goal_pos)
        )
        
        # Check for items/clues at new position
        if new_pos in state.keys:
            key_type = state.keys[new_pos]
            new_state.inventory[key_type] = new_state.inventory.get(key_type, 0) + 1
            new_state.notes.append(f"Found {key_type} at {new_pos}")
        
        if new_pos in state.clues:
            clue_text = state.clues[new_pos]
            new_state.notes.append(f"Clue: {clue_text}")
        
        cost = CostVector(dt=100.0, dflops=0.001, d_dollar=0.001, risk=0.0)
        return new_state, cost

if __name__ == "__main__":
    game = GridworldGame(seed=42)
    state = game.create_initial_state()
    print("Gridworld test:")
    print(state.to_sexp())