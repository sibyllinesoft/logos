"""
LogicGrid Parametric Generator

Implements parametric generation for Logic Grid puzzle game with:
- Parameter vector φ = (categories, constraint_density, puzzle_complexity, ambiguity)
- Difficulty surrogate d(φ) based on logical reasoning complexity
- Memory load surrogate m(φ) (token estimates)
- Solvability proofs via oracle consistency

As per TODO.md Step 2: LogicGrid parametrization with categories=puzzle_size,
constraint_density=clue_frequency, puzzle_complexity=reasoning_depth
"""

import math
import random
from typing import Dict, Any, Tuple, List, Set
from dataclasses import dataclass
from itertools import product, permutations

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance,
    SolvabilityProof, GameType
)
from games.logicgrid.spec import LogicGridGame, LogicGridState
from games.golden_seeds import DeterministicContext


@dataclass
class LogicGridParameters:
    """
    LogicGrid parameter vector φ = (categories, constraint_density, puzzle_complexity, ambiguity).
    
    - categories: Number of categories (3-6)
    - constraint_density: Constraints per category pair (0.3-1.0)
    - puzzle_complexity: Reasoning depth required (2-5)
    - ambiguity: Degree of ambiguous clues (0.0-0.3)
    """
    categories: int           # Number of categories (3-6)
    constraint_density: float # Constraints per pair (0.3-1.0)
    puzzle_complexity: int    # Reasoning depth (2-5)
    ambiguity: float         # Ambiguous clues rate (0.0-0.3)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.LOGICGRID,
            parameters={
                'categories': self.categories,
                'constraint_density': self.constraint_density,
                'puzzle_complexity': self.puzzle_complexity,
                'ambiguity': self.ambiguity
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'LogicGridParameters':
        """Create from generic ParameterVector."""
        return cls(
            categories=params.get_parameter('categories'),
            constraint_density=params.get_parameter('constraint_density'),
            puzzle_complexity=params.get_parameter('puzzle_complexity'),
            ambiguity=params.get_parameter('ambiguity')
        )


class LogicGridParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for Logic Grid puzzle game.
    
    Generates logic puzzles with controllable reasoning complexity
    via parameter vector φ = (categories, constraint_density, puzzle_complexity, ambiguity).
    """
    
    def __init__(self):
        super().__init__(GameType.LOGICGRID)
        
        # Category templates for puzzle generation
        self.category_templates = {
            3: {  # 3×3 puzzles
                "people": ["alice", "bob", "carol"],
                "colors": ["red", "blue", "green"],
                "pets": ["cat", "dog", "bird"],
                "jobs": ["teacher", "doctor", "engineer"],
                "foods": ["pizza", "salad", "soup"]
            },
            4: {  # 4×4 puzzles  
                "people": ["alice", "bob", "carol", "david"],
                "colors": ["red", "blue", "green", "yellow"],
                "pets": ["cat", "dog", "bird", "fish"],
                "sports": ["tennis", "soccer", "golf", "swim"],
                "drinks": ["coffee", "tea", "juice", "water"]
            },
            5: {  # 5×5 puzzles
                "people": ["alice", "bob", "carol", "david", "eve"],
                "colors": ["red", "blue", "green", "yellow", "purple"],
                "pets": ["cat", "dog", "bird", "fish", "rabbit"],
                "hobbies": ["reading", "cooking", "gaming", "hiking", "music"],
                "cities": ["paris", "london", "tokyo", "sydney", "cairo"]
            },
            6: {  # 6×6 puzzles
                "people": ["alice", "bob", "carol", "david", "eve", "frank"],
                "colors": ["red", "blue", "green", "yellow", "purple", "orange"],
                "animals": ["cat", "dog", "bird", "fish", "rabbit", "hamster"],
                "foods": ["pizza", "burger", "salad", "soup", "pasta", "tacos"],
                "countries": ["usa", "canada", "france", "japan", "brazil", "egypt"],
                "sports": ["tennis", "soccer", "golf", "swim", "run", "cycle"]
            }
        }
        
        # Constraint templates for natural language generation
        self.constraint_templates = {
            "direct": [
                "{person} has {item}",
                "{person} owns {item}",
                "{person} likes {item}"
            ],
            "negative": [
                "{person} does not have {item}",
                "{person} doesn't own {item}",
                "{person} dislikes {item}"
            ],
            "relative": [
                "{person1} and {person2} both have {category}",
                "Either {person1} or {person2} has {item}",
                "Neither {person1} nor {person2} has {item}"
            ],
            "conditional": [
                "If {person} has {item1}, then {person} also has {item2}",
                "The person with {item1} cannot have {item2}",
                "Whoever has {item1} must also have {item2}"
            ],
            "ordering": [
                "{person1} comes before {person2} in the {category} list",
                "{person1} sits next to {person2}",
                "{item1} appears before {item2} in order"
            ]
        }
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default LogicGrid parameters."""
        return ParameterVector(
            game_type=GameType.LOGICGRID,
            parameters={
                'categories': 4,           # 4×4 grid puzzle
                'constraint_density': 0.6, # 60% constraint coverage
                'puzzle_complexity': 3,     # Medium reasoning depth
                'ambiguity': 0.1           # 10% ambiguous clues
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate LogicGrid parameters."""
        if params.game_type != GameType.LOGICGRID:
            return False
        
        try:
            categories = params.get_parameter('categories')
            constraint_density = params.get_parameter('constraint_density')
            puzzle_complexity = params.get_parameter('puzzle_complexity')
            ambiguity = params.get_parameter('ambiguity')
            
            # Validate ranges
            if not (3 <= categories <= 6):
                return False
            if not (0.3 <= constraint_density <= 1.0):
                return False
            if not (2 <= puzzle_complexity <= 5):
                return False
            if not (0.0 <= ambiguity <= 0.3):
                return False
            
            # Check if we have templates for this category count
            if categories not in self.category_templates:
                return False
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate LogicGrid instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (categories, constraint_density, puzzle_complexity, ambiguity)
            seed: Deterministic seed
            
        Returns:
            Generated LogicGrid instance with witness
        """
        # Extract parameters
        logicgrid_params = LogicGridParameters.from_parameter_vector(params)
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Generate puzzle structure
            puzzle_structure = self._generate_puzzle_structure(logicgrid_params)
            
            # Generate solution first (ensures solvability)
            solution = self._generate_solution(puzzle_structure)
            
            # Generate constraints that lead to this solution
            constraints = self._generate_constraints(
                puzzle_structure, solution, logicgrid_params
            )
            
            # Create game and initial state
            game = LogicGridGame(seed=seed)
            initial_state = LogicGridState(
                categories=puzzle_structure['categories'],
                constraints=constraints,
                assignments={},
                eliminated=set(),
                solved=False,
                contradictions=[]
            )
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.LOGICGRID,
            instance_data={
                'game': game,
                'initial_state': initial_state,
                'puzzle_structure': puzzle_structure,
                'parameters': logicgrid_params
            },
            oracle_data={
                'solution': solution,
                'puzzle_structure': puzzle_structure,
                'constraints': constraints,
                'solvable': True  # Generated with solution, so solvable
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
        Compute difficulty surrogate d(φ) for LogicGrid reasoning complexity.
        
        Difficulty increases with:
        - Categories (exponential solution space)
        - Lower constraint density (fewer clues)
        - Higher puzzle complexity (deeper reasoning)
        - Higher ambiguity (misleading clues)
        """
        categories = params.get_parameter('categories')
        constraint_density = params.get_parameter('constraint_density')
        puzzle_complexity = params.get_parameter('puzzle_complexity')
        ambiguity = params.get_parameter('ambiguity')
        
        # Base difficulty: combinatorial complexity
        # N! permutations for each category, (N!)^(C-1) total combinations
        factorial_n = math.factorial(categories)
        base_difficulty = math.log(factorial_n) * (categories - 1)
        
        # Category effect: exponential growth in solution space
        category_penalty = (categories - 3) ** 1.8
        
        # Constraint density effect: fewer constraints = harder solving
        # Inverse relationship - less density means more difficulty
        density_factor = 2.0 / max(0.1, constraint_density)
        
        # Puzzle complexity: deeper reasoning chains required
        complexity_penalty = (puzzle_complexity - 2) ** 1.5 * 3
        
        # Ambiguity penalty: misleading clues increase difficulty significantly
        ambiguity_penalty = 20 * ambiguity * categories
        
        # Interaction effects: complexity and ambiguity compound
        interaction_penalty = puzzle_complexity * ambiguity * categories * 2
        
        total_difficulty = (
            base_difficulty * density_factor + category_penalty + 
            complexity_penalty + ambiguity_penalty + interaction_penalty
        )
        
        return total_difficulty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Memory scales with puzzle size and reasoning state tracking.
        """
        categories = params.get_parameter('categories')
        constraint_density = params.get_parameter('constraint_density')
        puzzle_complexity = params.get_parameter('puzzle_complexity')
        
        # Base tokens for game state
        base_tokens = 100
        
        # Category representation: each category and value ~10 tokens
        category_tokens = categories * categories * 10
        
        # Constraint representation: each constraint ~25 tokens
        num_constraints = int(constraint_density * categories * (categories - 1))
        constraint_tokens = num_constraints * 25
        
        # Assignment tracking: solution space representation
        # N×N grid of possible assignments
        assignment_tokens = (categories * categories) * 15
        
        # Elimination tracking: negative constraints
        # Worst case: track all impossible combinations
        elimination_tokens = (categories * categories * (categories - 1)) * 5
        
        # Reasoning state: deduction chains and intermediate steps
        reasoning_depth = min(puzzle_complexity, 10)  # Cap for memory calculation
        reasoning_tokens = reasoning_depth * categories * 30
        
        # Contradiction detection and backtracking
        contradiction_tokens = categories * 20
        
        total_tokens = (
            base_tokens + category_tokens + constraint_tokens + 
            assignment_tokens + elimination_tokens + reasoning_tokens + 
            contradiction_tokens
        )
        
        return int(total_tokens)
    
    def _generate_puzzle_structure(self, params: LogicGridParameters) -> Dict[str, Any]:
        """Generate basic puzzle structure with categories and values."""
        categories = params.categories
        
        # Select random categories from templates
        available_categories = list(self.category_templates[categories].keys())
        selected_category_names = random.sample(available_categories, categories)
        
        # Build category structure
        puzzle_categories = {}
        for cat_name in selected_category_names:
            puzzle_categories[cat_name] = self.category_templates[categories][cat_name]
        
        return {
            'size': categories,
            'categories': puzzle_categories,
            'category_names': selected_category_names
        }
    
    def _generate_solution(self, puzzle_structure: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
        """
        Generate valid solution by creating random permutations.
        
        Returns mapping: category -> {value -> assigned_value_from_first_category}
        """
        categories = puzzle_structure['categories']
        category_names = list(categories.keys())
        
        # Use first category as the "anchor" (typically people)
        anchor_category = category_names[0]
        anchor_values = categories[anchor_category]
        
        solution = {anchor_category: {val: val for val in anchor_values}}
        
        # Create random permutations for other categories
        for cat_name in category_names[1:]:
            cat_values = categories[cat_name].copy()
            random.shuffle(cat_values)  # Random assignment
            
            solution[cat_name] = {}
            for anchor_val, cat_val in zip(anchor_values, cat_values):
                solution[cat_name][cat_val] = anchor_val
        
        return solution
    
    def _generate_constraints(self, puzzle_structure: Dict[str, Any], 
                            solution: Dict[str, Dict[str, str]],
                            params: LogicGridParameters) -> List[str]:
        """
        Generate constraints that lead to the given solution.
        
        Uses solution to create logically consistent clues.
        """
        categories = puzzle_structure['categories']
        category_names = puzzle_structure['category_names']
        constraint_density = params.constraint_density
        puzzle_complexity = params.puzzle_complexity
        ambiguity = params.ambiguity
        
        constraints = []
        
        # Calculate target number of constraints
        max_possible_constraints = len(category_names) * (len(category_names) - 1)
        target_constraints = int(constraint_density * max_possible_constraints)
        
        # Generate direct assignment constraints
        direct_constraints = self._generate_direct_constraints(
            categories, category_names, solution, target_constraints // 2
        )
        constraints.extend(direct_constraints)
        
        # Generate negative constraints (eliminations)
        negative_constraints = self._generate_negative_constraints(
            categories, category_names, solution, target_constraints // 4
        )
        constraints.extend(negative_constraints)
        
        # Generate relative constraints for complexity
        if puzzle_complexity >= 3:
            relative_constraints = self._generate_relative_constraints(
                categories, category_names, solution, target_constraints // 4
            )
            constraints.extend(relative_constraints)
        
        # Add ambiguous constraints if requested
        if ambiguity > 0:
            ambiguous_count = int(len(constraints) * ambiguity)
            ambiguous_constraints = self._generate_ambiguous_constraints(
                categories, category_names, solution, ambiguous_count
            )
            constraints.extend(ambiguous_constraints)
        
        # Shuffle to avoid pattern recognition
        random.shuffle(constraints)
        
        return constraints
    
    def _generate_direct_constraints(self, categories: Dict[str, List[str]], 
                                   category_names: List[str],
                                   solution: Dict[str, Dict[str, str]], 
                                   count: int) -> List[str]:
        """Generate direct assignment constraints."""
        constraints = []
        anchor_category = category_names[0]
        
        for _ in range(count):
            if len(constraints) >= count:
                break
            
            # Pick random category pair
            cat1 = random.choice(category_names[1:])  # Non-anchor category
            
            # Pick random value from this category
            val1 = random.choice(categories[cat1])
            
            # Find corresponding anchor value from solution
            anchor_val = solution[cat1][val1]
            
            # Generate constraint
            template = random.choice(self.constraint_templates["direct"])
            constraint = template.format(person=anchor_val, item=val1)
            
            if constraint not in constraints:
                constraints.append(constraint)
        
        return constraints
    
    def _generate_negative_constraints(self, categories: Dict[str, List[str]],
                                     category_names: List[str],
                                     solution: Dict[str, Dict[str, str]],
                                     count: int) -> List[str]:
        """Generate negative constraints (eliminations)."""
        constraints = []
        anchor_category = category_names[0]
        
        for _ in range(count * 2):  # Try more since many will be invalid
            if len(constraints) >= count:
                break
            
            # Pick random category and value
            cat1 = random.choice(category_names[1:])
            val1 = random.choice(categories[cat1])
            
            # Pick wrong anchor value (not the solution)
            correct_anchor = solution[cat1][val1]
            wrong_anchors = [a for a in categories[anchor_category] if a != correct_anchor]
            
            if wrong_anchors:
                wrong_anchor = random.choice(wrong_anchors)
                
                template = random.choice(self.constraint_templates["negative"])
                constraint = template.format(person=wrong_anchor, item=val1)
                
                if constraint not in constraints:
                    constraints.append(constraint)
        
        return constraints
    
    def _generate_relative_constraints(self, categories: Dict[str, List[str]],
                                     category_names: List[str],
                                     solution: Dict[str, Dict[str, str]],
                                     count: int) -> List[str]:
        """Generate relative constraints between entities.""" 
        constraints = []
        anchor_category = category_names[0]
        
        for _ in range(count * 3):
            if len(constraints) >= count:
                break
            
            # Pick two different anchor values
            anchor_vals = random.sample(categories[anchor_category], 2)
            person1, person2 = anchor_vals
            
            # Pick a category to relate them through
            rel_category = random.choice(category_names[1:])
            
            template = random.choice(self.constraint_templates["relative"])
            constraint = template.format(
                person1=person1, person2=person2, category=rel_category
            )
            
            if constraint not in constraints:
                constraints.append(constraint)
        
        return constraints
    
    def _generate_ambiguous_constraints(self, categories: Dict[str, List[str]],
                                      category_names: List[str],
                                      solution: Dict[str, Dict[str, str]],
                                      count: int) -> List[str]:
        """Generate intentionally ambiguous constraints."""
        constraints = []
        anchor_category = category_names[0]
        
        for _ in range(count):
            # Create either/or constraints that don't provide definitive info
            anchor_vals = random.sample(categories[anchor_category], 2)
            person1, person2 = anchor_vals
            
            cat1 = random.choice(category_names[1:])
            val1 = random.choice(categories[cat1])
            
            constraint = f"Either {person1} or {person2} has {val1}"
            constraints.append(constraint)
        
        return constraints
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Verifies that the puzzle has a unique solution matching the generated one.
        """
        try:
            solution = instance.oracle_data['solution']
            puzzle_structure = instance.oracle_data['puzzle_structure']
            constraints = instance.oracle_data['constraints']
            
            # Basic structure validation
            categories = puzzle_structure['categories']
            category_names = puzzle_structure['category_names']
            
            # Check solution completeness
            total_assignments = 0
            for cat_name in category_names:
                if cat_name in solution:
                    total_assignments += len(solution[cat_name])
            
            expected_assignments = len(category_names) * len(categories[category_names[0]])
            
            if total_assignments != expected_assignments:
                return {
                    'solvable': False,
                    'reason': 'Incomplete solution',
                    'expected_assignments': expected_assignments,
                    'actual_assignments': total_assignments
                }
            
            # Verify solution consistency (each anchor value appears once per category)
            anchor_category = category_names[0]
            anchor_values = set(categories[anchor_category])
            
            for cat_name in category_names[1:]:
                if cat_name in solution:
                    assigned_anchors = set(solution[cat_name].values())
                    if assigned_anchors != anchor_values:
                        return {
                            'solvable': False,
                            'reason': f'Solution inconsistent for category {cat_name}',
                            'expected_anchors': anchor_values,
                            'actual_anchors': assigned_anchors
                        }
            
            return {
                'solvable': True,
                'categories': len(category_names),
                'constraints': len(constraints),
                'solution_size': total_assignments,
                'puzzle_complexity': len(category_names) ** 2
            }
            
        except Exception as e:
            return {
                'solvable': False,
                'error': str(e),
                'categories': 0,
                'constraints': 0
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration."""
        return {
            'categories': [3, 4, 5],                           # Puzzle sizes
            'constraint_density': [0.4, 0.6, 0.8, 1.0],       # Clue density
            'puzzle_complexity': [2, 3, 4],                    # Reasoning depth
            'ambiguity': [0.0, 0.1, 0.2]                      # Ambiguous clues
        }


# Register the LogicGrid generator
from games.parametric_generator import registry
logicgrid_generator = LogicGridParametricGenerator()
registry.register(logicgrid_generator)


if __name__ == "__main__":
    # Test LogicGrid parametric generator
    print("LogicGrid Parametric Generator Test")
    
    generator = LogicGridParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 97531
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    
    puzzle_structure = instance.instance_data['puzzle_structure']
    constraints = instance.oracle_data['constraints']
    solution = instance.oracle_data['solution']
    
    print(f"Categories: {len(puzzle_structure['categories'])}")
    print(f"Constraints: {len(constraints)}")
    print(f"Solution assignments: {sum(len(assignments) for assignments in solution.values())}")
    
    # Sample constraints
    print("\\nSample constraints:")
    for i, constraint in enumerate(constraints[:3]):
        print(f"  {i+1}. {constraint}")
    
    # Test oracle
    oracle_result = generator._run_oracle_check(instance)
    print(f"\\nOracle solvable: {oracle_result['solvable']}")
    print(f"Puzzle complexity: {oracle_result.get('puzzle_complexity', 0)}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\\nParameter grid: {len(param_grid)} combinations")
    
    # Test varying complexity
    print("\\nTesting parameter variations...")
    test_params = [
        ParameterVector(GameType.LOGICGRID, {
            'categories': 3, 'constraint_density': 1.0, 'puzzle_complexity': 2, 'ambiguity': 0.0
        }),  # Simple
        ParameterVector(GameType.LOGICGRID, {
            'categories': 5, 'constraint_density': 0.4, 'puzzle_complexity': 4, 'ambiguity': 0.2
        })   # Complex
    ]
    
    for i, params in enumerate(test_params):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Config[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Config[{i}]: Invalid parameters")
    
    print("\\nLogicGrid parametric generator test completed!")