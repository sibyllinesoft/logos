"""
Crafting Parametric Generator

Implements parametric generation for Crafting-DAG game with:
- Parameter vector φ = (width, depth, aliasing)
- Difficulty surrogate d(φ) based on DAG complexity
- Memory load surrogate m(φ) (token estimates)
- Solvability proofs via oracle consistency

As per TODO.md Step 2: Crafting parametrization with width=recipe_tree_width,
depth=dependency_depth, aliasing=shared_intermediate_materials
"""

import math
import random
from typing import Dict, Any, Tuple, List, Set
from dataclasses import dataclass
from collections import defaultdict, deque

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance,
    SolvabilityProof, GameType
)
from games.crafting.spec import CraftingGame, CraftingState
from games.golden_seeds import DeterministicContext


@dataclass
class CraftingParameters:
    """
    Crafting parameter vector φ = (width, depth, aliasing).
    
    - width: Recipe tree width (branching factor, 2-8)
    - depth: Maximum dependency depth (2-6)
    - aliasing: Shared intermediate materials rate (0.0-0.6)
    """
    width: int          # Recipe tree width/branching (2-8)
    depth: int          # Dependency chain depth (2-6)
    aliasing: float     # Shared intermediates rate (0.0-0.6)
    goal_complexity: int  # Number of goal items (1-5)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.CRAFTING,
            parameters={
                'width': self.width,
                'depth': self.depth,
                'aliasing': self.aliasing,
                'goal_complexity': self.goal_complexity
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'CraftingParameters':
        """Create from generic ParameterVector."""
        return cls(
            width=params.get_parameter('width'),
            depth=params.get_parameter('depth'),
            aliasing=params.get_parameter('aliasing'),
            goal_complexity=params.get_parameter('goal_complexity', 1)
        )


class CraftingParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for Crafting-DAG game.
    
    Generates crafting recipes with controllable complexity
    via parameter vector φ = (width, depth, aliasing).
    """
    
    def __init__(self):
        super().__init__(GameType.CRAFTING)
        
        # Base materials (leaves of the DAG)
        self.base_materials = [
            "iron_ore", "copper_ore", "tin_ore", "silver_ore", "gold_ore",
            "wood", "stone", "coal", "oil", "water",
            "fiber", "leather", "bone", "crystal", "gem"
        ]
        
        # Material categories for systematic generation
        self.material_categories = {
            "metals": ["iron", "copper", "tin", "silver", "gold", "steel", "bronze"],
            "tools": ["hammer", "pickaxe", "sword", "axe", "bow", "shield"],
            "components": ["gear", "spring", "wire", "plate", "rod", "tube"],
            "advanced": ["engine", "computer", "reactor", "transmitter", "scanner"]
        }
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default Crafting parameters."""
        return ParameterVector(
            game_type=GameType.CRAFTING,
            parameters={
                'width': 3,             # Moderate branching
                'depth': 3,             # 3-level dependency chains
                'aliasing': 0.2,        # 20% shared intermediates
                'goal_complexity': 1    # Single goal item
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate Crafting parameters."""
        if params.game_type != GameType.CRAFTING:
            return False
        
        try:
            width = params.get_parameter('width')
            depth = params.get_parameter('depth')
            aliasing = params.get_parameter('aliasing')
            goal_complexity = params.get_parameter('goal_complexity', 1)
            
            # Validate ranges
            if not (2 <= width <= 8):
                return False
            if not (2 <= depth <= 6):
                return False
            if not (0.0 <= aliasing <= 0.6):
                return False
            if not (1 <= goal_complexity <= 5):
                return False
            
            # Check feasibility: need enough base materials
            min_materials = width * depth // 2
            if min_materials > len(self.base_materials):
                return False
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate Crafting instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (width, depth, aliasing)
            seed: Deterministic seed
            
        Returns:
            Generated Crafting instance with witness
        """
        # Extract parameters
        crafting_params = CraftingParameters.from_parameter_vector(params)
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Generate parametric recipe DAG
            recipe_dag = self._generate_recipe_dag(crafting_params)
            
            # Create parametric game
            game = ParametricCraftingGame(recipe_dag, seed=seed)
            
            # Generate goals based on complexity
            goals = self._generate_goals(recipe_dag, crafting_params.goal_complexity)
            
            # Create initial state
            initial_state = game.create_initial_state(goals)
            
            # Compute solvability path
            solvability_path = self._compute_solvability_path(recipe_dag, goals)
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.CRAFTING,
            instance_data={
                'game': game,
                'initial_state': initial_state,
                'recipe_dag': recipe_dag,
                'goals': goals,
                'parameters': crafting_params
            },
            oracle_data={
                'recipe_dag': recipe_dag,
                'goals': goals,
                'solvability_path': solvability_path,
                'base_materials': list(recipe_dag['base_materials'])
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
        Compute difficulty surrogate d(φ) for Crafting DAG complexity.
        
        Difficulty increases with:
        - Width (more recipe branches to consider)
        - Depth (longer dependency chains)
        - Aliasing (shared intermediates create cross-dependencies)
        - Goal complexity (multiple targets)
        """
        width = params.get_parameter('width')
        depth = params.get_parameter('depth')
        aliasing = params.get_parameter('aliasing')
        goal_complexity = params.get_parameter('goal_complexity', 1)
        
        # Base difficulty: combinatorial complexity
        base_difficulty = width * depth
        
        # Depth penalty: exponential growth in planning complexity
        depth_penalty = (depth - 1) ** 1.5
        
        # Width penalty: more options to evaluate
        width_penalty = math.log(width)
        
        # Aliasing penalty: shared dependencies create optimization problems
        aliasing_penalty = 10 * aliasing * (width + depth)
        
        # Goal complexity: multiple targets require coordination
        goal_penalty = (goal_complexity - 1) * 2
        
        total_difficulty = (
            base_difficulty + depth_penalty + width_penalty + 
            aliasing_penalty + goal_penalty
        )
        
        return total_difficulty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Memory scales with DAG size and intermediate state tracking.
        """
        width = params.get_parameter('width')
        depth = params.get_parameter('depth')
        goal_complexity = params.get_parameter('goal_complexity', 1)
        
        # Base tokens for game state
        base_tokens = 150
        
        # Recipe representation: each recipe ~50 tokens
        total_recipes = width * depth
        recipe_tokens = total_recipes * 50
        
        # Inventory tracking: scales with intermediate items
        intermediate_items = width * (depth - 1)
        inventory_tokens = intermediate_items * 10
        
        # Goal tracking
        goal_tokens = goal_complexity * 20
        
        # Dependency graph representation
        # Worst case: O(width^depth) nodes
        graph_nodes = min(1000, width ** min(depth, 4))  # Cap exponential growth
        graph_tokens = graph_nodes * 15
        
        # Planning state (queue, visited nodes)
        planning_tokens = total_recipes * 25
        
        total_tokens = (
            base_tokens + recipe_tokens + inventory_tokens + 
            goal_tokens + graph_tokens + planning_tokens
        )
        
        return int(total_tokens)
    
    def _generate_recipe_dag(self, params: CraftingParameters) -> Dict[str, Any]:
        """
        Generate recipe DAG with specified width, depth, and aliasing.
        
        Returns:
            Dictionary containing recipes, base materials, and DAG structure
        """
        width = params.width
        depth = params.depth
        aliasing = params.aliasing
        
        recipes = {}
        base_materials = set(random.sample(self.base_materials, min(10, len(self.base_materials))))
        intermediate_materials = []
        
        # Generate levels from bottom up
        current_level = list(base_materials)
        
        for level in range(1, depth + 1):
            next_level = []
            
            # Generate items for this level
            items_this_level = min(width, max(2, width - level + 1))  # Taper towards top
            
            for item_idx in range(items_this_level):
                # Create item name
                if level == depth:  # Top level - use advanced names
                    category = random.choice(list(self.material_categories.keys()))
                    if category == "advanced":
                        item_name = random.choice(self.material_categories[category])
                    else:
                        item_name = f"{random.choice(self.material_categories[category])}_mk{level}"
                else:  # Intermediate levels
                    category = random.choice(["metals", "tools", "components"])
                    item_name = f"{random.choice(self.material_categories[category])}_lv{level}"
                
                # Avoid name collisions
                counter = 0
                original_name = item_name
                while item_name in recipes or item_name in base_materials:
                    counter += 1
                    item_name = f"{original_name}_{counter}"
                
                # Generate recipe requirements
                num_requirements = random.randint(2, min(4, len(current_level)))
                
                # Apply aliasing: sometimes reuse ingredients from previous recipes
                if aliasing > 0 and intermediate_materials and random.random() < aliasing:
                    # Mix current level and previous intermediates
                    candidates = current_level + intermediate_materials[-min(5, len(intermediate_materials)):]
                else:
                    candidates = current_level
                
                requirements = {}
                for ingredient in random.sample(candidates, num_requirements):
                    requirements[ingredient] = random.randint(1, 3)
                
                recipes[item_name] = requirements
                next_level.append(item_name)
                
                if level < depth:  # Don't track top level as intermediates
                    intermediate_materials.append(item_name)
            
            current_level = next_level
        
        return {
            'recipes': recipes,
            'base_materials': base_materials,
            'intermediate_materials': intermediate_materials,
            'final_items': current_level,
            'depth': depth,
            'width': width
        }
    
    def _generate_goals(self, recipe_dag: Dict[str, Any], goal_complexity: int) -> Dict[str, int]:
        """Generate crafting goals based on complexity parameter."""
        final_items = recipe_dag['final_items']
        
        # Select goal items
        num_goals = min(goal_complexity, len(final_items))
        goal_items = random.sample(final_items, num_goals)
        
        # Assign quantities
        goals = {}
        for item in goal_items:
            goals[item] = random.randint(1, 2)  # Keep quantities manageable
        
        return goals
    
    def _compute_solvability_path(self, recipe_dag: Dict[str, Any], 
                                goals: Dict[str, int]) -> List[str]:
        """
        Compute a valid crafting sequence to achieve goals.
        
        This provides the oracle solution for solvability verification.
        """
        recipes = recipe_dag['recipes']
        base_materials = recipe_dag['base_materials']
        
        # Topological sort to find valid crafting order
        in_degree = defaultdict(int)
        graph = defaultdict(list)
        
        # Build dependency graph
        for item, requirements in recipes.items():
            for ingredient in requirements:
                if ingredient in recipes:  # Not a base material
                    graph[ingredient].append(item)
                    in_degree[item] += 1
        
        # Find crafting order using topological sort
        queue = deque([item for item in recipes if in_degree[item] == 0])
        crafting_order = []
        
        while queue:
            current = queue.popleft()
            crafting_order.append(current)
            
            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # Filter to only items needed for goals (reverse dependency analysis)
        needed_items = set(goals.keys())
        needed_intermediates = set()
        
        # Find all intermediates needed
        to_process = list(needed_items)
        while to_process:
            item = to_process.pop()
            if item in recipes:
                for ingredient in recipes[item]:
                    if ingredient not in base_materials and ingredient not in needed_items:
                        needed_intermediates.add(ingredient)
                        to_process.append(ingredient)
        
        # Create minimal crafting sequence
        minimal_order = [item for item in crafting_order 
                        if item in needed_items or item in needed_intermediates]
        
        return minimal_order
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Verifies that all goals can be achieved via the recipe DAG.
        """
        try:
            recipe_dag = instance.oracle_data['recipe_dag']
            goals = instance.oracle_data['goals']
            solvability_path = instance.oracle_data['solvability_path']
            
            # Verify each goal is achievable
            recipes = recipe_dag['recipes']
            base_materials = recipe_dag['base_materials']
            
            achievable_goals = []
            for goal_item in goals:
                # Check if goal item exists in recipes or is base material
                if goal_item in recipes or goal_item in base_materials:
                    achievable_goals.append(goal_item)
            
            # Verify solvability path is valid
            valid_path = True
            for item in solvability_path:
                if item not in recipes:
                    valid_path = False
                    break
            
            solvable = (len(achievable_goals) == len(goals)) and valid_path
            
            return {
                'solvable': solvable,
                'achievable_goals': len(achievable_goals),
                'total_goals': len(goals),
                'path_length': len(solvability_path),
                'valid_path': valid_path,
                'recipe_count': len(recipes),
                'base_material_count': len(base_materials)
            }
            
        except Exception as e:
            return {
                'solvable': False,
                'error': str(e),
                'achievable_goals': 0,
                'total_goals': 0
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration."""
        return {
            'width': [2, 3, 4, 5],                    # Recipe tree width
            'depth': [2, 3, 4],                       # Dependency depth
            'aliasing': [0.0, 0.2, 0.4],             # Shared intermediates
            'goal_complexity': [1, 2, 3]             # Number of goals
        }


class ParametricCraftingGame(CraftingGame):
    """
    Extended Crafting game with parametric recipe DAG.
    """
    
    def __init__(self, recipe_dag: Dict[str, Any], seed: int = None):
        super().__init__(seed=seed)
        
        # Override recipes with parametric DAG
        self.recipes = recipe_dag['recipes']
        self.base_materials = list(recipe_dag['base_materials'])
        self.recipe_dag = recipe_dag
    
    def create_initial_state(self, goals: Dict[str, int]) -> CraftingState:
        """Create initial state with parametric goals and inventory."""
        # Start with random amounts of base materials
        initial_inventory = {}
        for material in self.base_materials:
            initial_inventory[material] = random.randint(2, 5)
        
        return CraftingState(
            inventory=initial_inventory,
            recipes=self.recipes,
            goals=goals,
            completed_goals=set(),
            crafting_queue=[]
        )


# Register the Crafting generator
from games.parametric_generator import registry
crafting_generator = CraftingParametricGenerator()
registry.register(crafting_generator)


if __name__ == "__main__":
    # Test Crafting parametric generator
    print("Crafting Parametric Generator Test")
    
    generator = CraftingParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 98765
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    
    recipe_dag = instance.instance_data['recipe_dag']
    goals = instance.instance_data['goals']
    print(f"Recipes: {len(recipe_dag['recipes'])}")
    print(f"Base materials: {len(recipe_dag['base_materials'])}")
    print(f"Goals: {goals}")
    
    # Test oracle
    oracle_result = generator._run_oracle_check(instance)
    print(f"Oracle solvable: {oracle_result['solvable']}")
    print(f"Path length: {oracle_result['path_length']}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\nParameter grid: {len(param_grid)} combinations")
    
    # Test varying complexity
    print("\nTesting parameter variations...")
    test_params = [
        ParameterVector(GameType.CRAFTING, {
            'width': 2, 'depth': 2, 'aliasing': 0.0, 'goal_complexity': 1
        }),  # Simple
        ParameterVector(GameType.CRAFTING, {
            'width': 5, 'depth': 4, 'aliasing': 0.4, 'goal_complexity': 3  
        })   # Complex
    ]
    
    for i, params in enumerate(test_params):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Config[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Config[{i}]: Invalid parameters")
    
    print("\nCrafting parametric generator test completed!")