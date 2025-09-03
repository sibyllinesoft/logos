"""
Crafting-DAG Game Specification
Constrained S-Expression Agent System
"""

import random
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass, field
from simulator.cost_ledger import CostVector
import json

@dataclass
class CraftingState:
    """State for crafting game with recipe dependencies."""
    inventory: Dict[str, int] = field(default_factory=dict)
    recipes: Dict[str, Dict[str, int]] = field(default_factory=dict)  # item -> requirements
    goals: Dict[str, int] = field(default_factory=dict)  # target items and quantities
    completed_goals: Set[str] = field(default_factory=set)
    crafting_queue: List[str] = field(default_factory=list)
    
    def to_sexp(self) -> str:
        """Convert state to S-expression."""
        inv_sexp = ' '.join(f"({item} {qty})" for item, qty in self.inventory.items())
        goals_sexp = ' '.join(f"(need ({item} {qty}))" for item, qty in self.goals.items())
        
        return f"""(state
  (game crafting-dag)
  (inventory ({inv_sexp}))
  (goals ({goals_sexp}))
  (completed {len(self.completed_goals)})
  (queue-length {len(self.crafting_queue)}))"""

class CraftingGame:
    """Crafting game with recipe dependency DAG."""
    
    def __init__(self, seed=None):
        if seed:
            random.seed(seed)
        
        # Define recipe DAG
        self.recipes = {
            "iron_sword": {"iron_ingot": 2, "wood_handle": 1},
            "iron_ingot": {"iron_ore": 1, "coal": 1},
            "wood_handle": {"wood": 1},
            "advanced_tool": {"iron_sword": 1, "gem": 1},
            "gem": {"raw_gem": 1, "polish": 1}
        }
        
        self.base_materials = ["iron_ore", "coal", "wood", "raw_gem", "polish"]
    
    def create_initial_state(self, goals: Dict[str, int]) -> CraftingState:
        """Create initial state with goals and basic materials."""
        initial_inventory = {material: random.randint(1, 3) for material in self.base_materials}
        
        return CraftingState(
            inventory=initial_inventory,
            recipes=self.recipes,
            goals=goals,
            completed_goals=set(),
            crafting_queue=[]
        )
    
    def craft_item(self, state: CraftingState, item: str) -> Tuple[CraftingState, CostVector]:
        """Craft an item if materials are available."""
        if item not in self.recipes:
            raise ValueError(f"No recipe for {item}")
        
        requirements = self.recipes[item]
        
        # Check if we have all required materials
        for required_item, required_qty in requirements.items():
            if state.inventory.get(required_item, 0) < required_qty:
                raise ValueError(f"Insufficient {required_item}: need {required_qty}, have {state.inventory.get(required_item, 0)}")
        
        # Craft the item
        new_inventory = state.inventory.copy()
        
        # Remove materials
        for required_item, required_qty in requirements.items():
            new_inventory[required_item] -= required_qty
        
        # Add crafted item
        new_inventory[item] = new_inventory.get(item, 0) + 1
        
        new_state = CraftingState(
            inventory=new_inventory,
            recipes=state.recipes,
            goals=state.goals,
            completed_goals=state.completed_goals.copy(),
            crafting_queue=state.crafting_queue.copy()
        )
        
        # Check if this completes any goals
        for goal_item, goal_qty in state.goals.items():
            if new_inventory.get(goal_item, 0) >= goal_qty:
                new_state.completed_goals.add(goal_item)
        
        cost = CostVector(dt=200.0, dflops=0.01, d_dollar=0.005, risk=0.0)
        return new_state, cost

if __name__ == "__main__":
    game = CraftingGame(seed=42)
    goals = {"iron_sword": 1}
    state = game.create_initial_state(goals)
    print("Crafting test:")
    print(state.to_sexp())