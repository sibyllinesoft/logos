"""
PS-Hard v1 Generator System

Implements "solver-grounded hard synthesis tasks" per TODO.md:
- Compositional tasks (deep composition, pipeline length 4-8)  
- Aliasing/latent bindings (same symbol ↔ different roles)
- Recurrence (bounded recursion or loop unrolling)
- Decoy-rich synthesis (cheaper lookalikes that fail hidden tests)

Four families: String-Grid transducers, Counter/Loop minis, Symmetry-Breakers, and Aliasing/Shadow-State

Difficulty index: D = α·MDL(program) + β·B(avg branching) + γ·ρ_decoy(decoy pass rate on visible tests)
Default coefficients: α=1, β=0.5, γ=2 (per TODO.md)

Integration with φ/ψ family pipeline for ARC enhancement without DSL widening.
"""

import hashlib
import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List, Tuple, Optional, Union
import time
import numpy as np

from games.parametric_generator import (
    BaseParametricGenerator, 
    ParameterVector, 
    GeneratorInstance, 
    SolvabilityProof,
    GameType
)
try:
    from lrm.ir.types import IRNode, Atom, List_, HumanPrior
except ImportError:
    # Use mock types for testing without torch dependencies
    from games.mock_lrm_types import IRNode, Atom, List_, HumanPrior


class PSHardFamily(Enum):
    """PS-Hard task families for synthesis tasks."""
    STRING_GRID = "string_grid"  # String-Grid transducers
    COUNTER_LOOP = "counter_loop"  # Counter/Loop minis  
    SYMMETRY_BREAKER = "symmetry_breaker"  # Symmetry-Breakers
    ALIASING_SHADOW = "aliasing_shadow"  # Aliasing/Shadow-State


@dataclass
class PSHardTask:
    """A PS-Hard synthesis task with spec, program, tests, and decoys."""
    
    task_id: str
    family: PSHardFamily
    spec: IRNode  # Typed I/O relations or partial traces
    ground_truth_program: IRNode  # Minimal program (solver-generated)
    visible_tests: List[Tuple[IRNode, IRNode]]  # (input, expected_output) pairs
    hidden_tests: List[Tuple[IRNode, IRNode]]  # Hidden test cases for validation
    decoy_programs: List[IRNode]  # Cheaper lookalikes that fail hidden tests
    witness_tests: List[str]  # SHA256 witnesses for test verification
    difficulty_params: Dict[str, float]  # MDL, branching, decoy_pass_rate components
    solver_certificate: str  # CEGIS-style solver certificate
    timestamp: float = field(default_factory=time.time)
    
    def compute_difficulty_index(
        self, 
        alpha: float = 1.0, 
        beta: float = 0.5, 
        gamma: float = 2.0
    ) -> float:
        """
        Compute difficulty index D = α·MDL(program) + β·B(avg branching) + γ·ρ_decoy
        
        Args:
            alpha: Weight for MDL component (default 1.0)
            beta: Weight for branching component (default 0.5) 
            gamma: Weight for decoy pass rate component (default 2.0)
            
        Returns:
            Difficulty index D
        """
        mdl = self.difficulty_params.get('mdl', 0.0)
        branching = self.difficulty_params.get('avg_branching', 0.0)
        decoy_pass_rate = self.difficulty_params.get('decoy_pass_rate', 0.0)
        
        return alpha * mdl + beta * branching + gamma * decoy_pass_rate
    
    def validate_decoys_against_hidden_tests(self) -> Dict[str, Any]:
        """Validate that decoys fail at least one hidden test."""
        results = {
            'valid_decoys': 0,
            'invalid_decoys': 0,
            'decoy_failures': []
        }
        
        for i, decoy in enumerate(self.decoy_programs):
            # Simulate running decoy against hidden tests
            # In practice this would use actual solver/interpreter
            decoy_passes_all_hidden = len(self.hidden_tests) == 0  # Placeholder logic
            
            if decoy_passes_all_hidden:
                results['invalid_decoys'] += 1
                results['decoy_failures'].append({
                    'decoy_index': i,
                    'issue': 'passes_all_hidden_tests'
                })
            else:
                results['valid_decoys'] += 1
        
        return results


@dataclass  
class PSHardParameters:
    """Parameters for PS-Hard task generation."""
    
    family: PSHardFamily
    composition_depth: int  # Pipeline length (4-8 for deep composition)
    branching_factor: int  # Average branching in program structure
    recursion_bound: int  # Bounded recursion limit
    num_visible_tests: int  # Number of visible test cases
    num_hidden_tests: int  # Number of hidden test cases  
    num_decoys: int  # Number of decoy programs to generate
    aliasing_complexity: int  # For aliasing families: number of overlapping symbols
    symmetry_order: int  # For symmetry families: order of symmetry group
    solver_timeout_ms: int = 5000  # CEGIS solver timeout


class PSHardSolver(ABC):
    """Abstract base for PS-Hard task solvers implementing CEGIS."""
    
    @abstractmethod
    def synthesize_program(
        self, 
        spec: IRNode, 
        visible_tests: List[Tuple[IRNode, IRNode]],
        timeout_ms: int = 5000
    ) -> Tuple[Optional[IRNode], str]:
        """
        Synthesize program from spec and visible tests using CEGIS.
        
        Args:
            spec: Task specification as s-expression
            visible_tests: Visible input/output examples
            timeout_ms: Solver timeout in milliseconds
            
        Returns:
            (synthesized_program, certificate) or (None, error_message)
        """
        pass
    
    @abstractmethod
    def generate_counterexamples(
        self,
        candidate_program: IRNode,
        spec: IRNode,
        existing_tests: List[Tuple[IRNode, IRNode]]
    ) -> List[Tuple[IRNode, IRNode]]:
        """Generate counterexample tests for candidate program."""
        pass
    
    @abstractmethod  
    def verify_program_correctness(
        self,
        program: IRNode,
        tests: List[Tuple[IRNode, IRNode]]
    ) -> Tuple[bool, List[str]]:
        """Verify program passes all tests."""
        pass


class MockPSHardSolver(PSHardSolver):
    """Mock solver for development and testing."""
    
    def __init__(self, seed: int = 1337):
        self.rng = random.Random(seed)
    
    def synthesize_program(
        self, 
        spec: IRNode, 
        visible_tests: List[Tuple[IRNode, IRNode]],
        timeout_ms: int = 5000
    ) -> Tuple[Optional[IRNode], str]:
        """Mock program synthesis."""
        # Generate mock program based on spec
        program = List_([
            Atom("define", "symbol"),
            Atom("mock-program", "symbol"),
            List_([Atom("lambda", "symbol"), List_([Atom("x", "symbol")]), spec])
        ])
        
        certificate = f"mock-synthesis-{hashlib.sha256(str(spec).encode()).hexdigest()[:8]}"
        return program, certificate
    
    def generate_counterexamples(
        self,
        candidate_program: IRNode,
        spec: IRNode,
        existing_tests: List[Tuple[IRNode, IRNode]]
    ) -> List[Tuple[IRNode, IRNode]]:
        """Generate mock counterexamples."""
        # Generate some mock counterexample tests
        num_counterexamples = self.rng.randint(1, 3)
        counterexamples = []
        
        for i in range(num_counterexamples):
            input_val = Atom(f"counter-input-{i}", "symbol")
            output_val = Atom(f"counter-output-{i}", "symbol")
            counterexamples.append((input_val, output_val))
        
        return counterexamples
    
    def verify_program_correctness(
        self,
        program: IRNode,
        tests: List[Tuple[IRNode, IRNode]]
    ) -> Tuple[bool, List[str]]:
        """Mock verification - always passes for simplicity."""
        return True, []


class PSHardFamilyGenerator(ABC):
    """Abstract base for family-specific PS-Hard generators."""
    
    def __init__(self, solver: PSHardSolver, seed: int = 1337):
        self.solver = solver
        self.rng = random.Random(seed)
    
    @abstractmethod
    def get_family_type(self) -> PSHardFamily:
        """Get the family type this generator handles."""
        pass
    
    @abstractmethod  
    def generate_spec(self, params: PSHardParameters) -> IRNode:
        """Generate task specification for this family."""
        pass
    
    @abstractmethod
    def compute_mdl_complexity(self, program: IRNode) -> float:
        """Compute MDL (Minimum Description Length) for program."""
        pass
    
    @abstractmethod
    def compute_branching_factor(self, program: IRNode) -> float:
        """Compute average branching factor in program structure."""
        pass
    
    def generate_task(self, params: PSHardParameters) -> PSHardTask:
        """Generate a PS-Hard task for this family."""
        assert params.family == self.get_family_type()
        
        # Step 1: Generate specification
        spec = self.generate_spec(params)
        
        # Step 2: Generate visible tests
        visible_tests = self._generate_visible_tests(spec, params.num_visible_tests)
        
        # Step 3: Synthesize ground truth program using CEGIS
        ground_truth, certificate = self._synthesize_with_cegis(spec, visible_tests, params)
        if ground_truth is None:
            raise RuntimeError(f"Failed to synthesize program for spec: {spec}")
        
        # Step 4: Generate hidden tests 
        hidden_tests = self._generate_hidden_tests(ground_truth, spec, params.num_hidden_tests)
        
        # Step 5: Generate decoy programs
        decoy_programs = self._generate_decoy_programs(
            spec, visible_tests, hidden_tests, params.num_decoys
        )
        
        # Step 6: Compute difficulty parameters
        difficulty_params = {
            'mdl': self.compute_mdl_complexity(ground_truth),
            'avg_branching': self.compute_branching_factor(ground_truth), 
            'decoy_pass_rate': self._compute_decoy_pass_rate(decoy_programs, visible_tests)
        }
        
        # Step 7: Generate witness hashes for tests
        witness_tests = [
            hashlib.sha256(f"{inp}:{out}".encode()).hexdigest()
            for inp, out in visible_tests + hidden_tests
        ]
        
        task_id = f"{params.family.value}-{int(time.time())}-{self.rng.randint(1000, 9999)}"
        
        return PSHardTask(
            task_id=task_id,
            family=params.family,
            spec=spec,
            ground_truth_program=ground_truth,
            visible_tests=visible_tests,
            hidden_tests=hidden_tests,
            decoy_programs=decoy_programs,
            witness_tests=witness_tests,
            difficulty_params=difficulty_params,
            solver_certificate=certificate
        )
    
    def _generate_visible_tests(self, spec: IRNode, num_tests: int) -> List[Tuple[IRNode, IRNode]]:
        """Generate visible test cases from specification."""
        tests = []
        for i in range(num_tests):
            # Generate mock test case - in practice would use spec interpretation
            input_val = Atom(f"test-input-{i}", "symbol")
            output_val = Atom(f"test-output-{i}", "symbol")  
            tests.append((input_val, output_val))
        return tests
    
    def _synthesize_with_cegis(
        self, 
        spec: IRNode, 
        visible_tests: List[Tuple[IRNode, IRNode]], 
        params: PSHardParameters
    ) -> Tuple[Optional[IRNode], str]:
        """Synthesize program using Counter-Example Guided Inductive Synthesis."""
        return self.solver.synthesize_program(spec, visible_tests, params.solver_timeout_ms)
    
    def _generate_hidden_tests(
        self, 
        program: IRNode, 
        spec: IRNode, 
        num_tests: int
    ) -> List[Tuple[IRNode, IRNode]]:
        """Generate hidden test cases using counterexample generation."""
        # Start with visible tests and generate counterexamples
        visible_tests = []  # Would pass actual visible tests here
        return self.solver.generate_counterexamples(program, spec, visible_tests)[:num_tests]
    
    def _generate_decoy_programs(
        self,
        spec: IRNode,
        visible_tests: List[Tuple[IRNode, IRNode]],
        hidden_tests: List[Tuple[IRNode, IRNode]],
        num_decoys: int
    ) -> List[IRNode]:
        """Generate decoy programs that pass visible tests but fail hidden tests."""
        decoys = []
        
        for i in range(num_decoys):
            # Generate mock decoy program
            # In practice this would use program mutation or alternative synthesis paths
            decoy = List_([
                Atom("define", "symbol"),
                Atom(f"decoy-program-{i}", "symbol"),
                List_([Atom("lambda", "symbol"), List_([Atom("x", "symbol")]), 
                       Atom(f"decoy-body-{i}", "symbol")])
            ])
            decoys.append(decoy)
            
        return decoys
    
    def _compute_decoy_pass_rate(
        self,
        decoy_programs: List[IRNode],
        visible_tests: List[Tuple[IRNode, IRNode]]
    ) -> float:
        """Compute rate at which decoys pass visible tests."""
        if not decoy_programs or not visible_tests:
            return 0.0
        
        # Mock implementation - in practice would test each decoy
        # against visible tests and compute pass rate
        return self.rng.uniform(0.6, 0.9)  # Decoys should mostly pass visible tests


class StringGridGenerator(PSHardFamilyGenerator):
    """String-Grid transducer synthesis tasks."""
    
    def get_family_type(self) -> PSHardFamily:
        return PSHardFamily.STRING_GRID
    
    def generate_spec(self, params: PSHardParameters) -> IRNode:
        """Generate string-to-grid transduction specification."""
        return List_([
            Atom("transduction", "symbol"),
            List_([Atom("input", "symbol"), Atom("string", "symbol")]),
            List_([Atom("output", "symbol"), Atom("grid", "symbol")]),
            List_([
                Atom("depth", "symbol"), 
                Atom(str(params.composition_depth), "number")
            ])
        ])
    
    def compute_mdl_complexity(self, program: IRNode) -> float:
        """Compute MDL for string-grid transduction program."""
        # Mock MDL computation based on program structure depth
        if isinstance(program, List_):
            return float(len(program.elements) + sum(
                self.compute_mdl_complexity(elem) if isinstance(elem, (List_, IRNode)) else 1
                for elem in program.elements
            ))
        return 1.0
    
    def compute_branching_factor(self, program: IRNode) -> float:
        """Compute branching factor for transduction program."""
        if isinstance(program, List_) and len(program.elements) > 0:
            return float(len(program.elements))
        return 1.0


class CounterLoopGenerator(PSHardFamilyGenerator):
    """Counter/Loop synthesis tasks with bounded recursion."""
    
    def get_family_type(self) -> PSHardFamily:
        return PSHardFamily.COUNTER_LOOP
    
    def generate_spec(self, params: PSHardParameters) -> IRNode:
        """Generate counter/loop specification with recursion bound."""
        return List_([
            Atom("counter-loop", "symbol"),
            List_([Atom("recursion-bound", "symbol"), 
                   Atom(str(params.recursion_bound), "number")]),
            List_([Atom("counter-ops", "symbol"),
                   List_([Atom("inc", "symbol"), Atom("dec", "symbol"), Atom("reset", "symbol")])])
        ])
    
    def compute_mdl_complexity(self, program: IRNode) -> float:
        """Compute MDL for counter/loop program - higher for recursion."""
        base_complexity = 2.0  # Base counter operations
        if isinstance(program, List_):
            # Add complexity for recursive structures
            recursive_depth = self._count_recursive_depth(program)
            return base_complexity + (recursive_depth * 1.5)
        return base_complexity
    
    def _count_recursive_depth(self, node: IRNode, depth: int = 0) -> int:
        """Count maximum recursive depth in program."""
        if isinstance(node, List_):
            max_depth = depth
            for elem in node.elements:
                elem_depth = self._count_recursive_depth(elem, depth + 1)
                max_depth = max(max_depth, elem_depth)
            return max_depth
        return depth
    
    def compute_branching_factor(self, program: IRNode) -> float:
        """Branching factor for counter/loop programs."""
        return 2.0  # Typical for conditional branches in loops


class SymmetryBreakerGenerator(PSHardFamilyGenerator):
    """Symmetry-breaking synthesis tasks."""
    
    def get_family_type(self) -> PSHardFamily:
        return PSHardFamily.SYMMETRY_BREAKER
    
    def generate_spec(self, params: PSHardParameters) -> IRNode:
        """Generate symmetry-breaking specification."""
        return List_([
            Atom("symmetry-breaker", "symbol"),
            List_([Atom("symmetry-order", "symbol"), 
                   Atom(str(params.symmetry_order), "number")]),
            List_([Atom("break-symmetry", "symbol"), Atom("true", "boolean")])
        ])
    
    def compute_mdl_complexity(self, program: IRNode) -> float:
        """MDL for symmetry-breaking programs - high due to complexity."""
        return 4.0  # Symmetry-breaking typically requires complex programs
    
    def compute_branching_factor(self, program: IRNode) -> float:
        """High branching factor due to symmetry considerations."""
        return 3.5


class AliasingGenerator(PSHardFamilyGenerator):
    """Aliasing/Shadow-State synthesis tasks."""
    
    def get_family_type(self) -> PSHardFamily:
        return PSHardFamily.ALIASING_SHADOW
    
    def generate_spec(self, params: PSHardParameters) -> IRNode:
        """Generate aliasing/shadow-state specification."""
        return List_([
            Atom("aliasing-shadow", "symbol"),
            List_([Atom("aliasing-complexity", "symbol"), 
                   Atom(str(params.aliasing_complexity), "number")]),
            List_([Atom("shadow-bindings", "symbol"), Atom("enabled", "boolean")])
        ])
    
    def compute_mdl_complexity(self, program: IRNode) -> float:
        """MDL for aliasing programs - complexity from symbol disambiguation."""
        return 3.5  # High complexity due to aliasing resolution
    
    def compute_branching_factor(self, program: IRNode) -> float:
        """Branching factor with aliasing considerations."""
        return 2.8


class PSHardGeneratorV1(BaseParametricGenerator):
    """
    PS-Hard v1 Generator implementing all four families with solver-based synthesis.
    
    Integrates with existing φ/ψ pipeline for curriculum ramping and ARC enhancement.
    """
    
    def __init__(self, seed: int = 1337):
        super().__init__(GameType.MASTERMIND)  # Placeholder - PS-Hard is its own type
        self.seed = seed
        self.rng = random.Random(seed)
        
        # Initialize solver and family generators
        self.solver = MockPSHardSolver(seed)
        self.family_generators = {
            PSHardFamily.STRING_GRID: StringGridGenerator(self.solver, seed),
            PSHardFamily.COUNTER_LOOP: CounterLoopGenerator(self.solver, seed),
            PSHardFamily.SYMMETRY_BREAKER: SymmetryBreakerGenerator(self.solver, seed), 
            PSHardFamily.ALIASING_SHADOW: AliasingGenerator(self.solver, seed)
        }
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default parameters for PS-Hard generation."""
        return ParameterVector(
            game_type=GameType.MASTERMIND,  # Placeholder
            parameters={
                "family": PSHardFamily.STRING_GRID.value,
                "composition_depth": 4,  # Pipeline length 4-8
                "branching_factor": 2,
                "recursion_bound": 3,
                "num_visible_tests": 5,
                "num_hidden_tests": 3,
                "num_decoys": 4,
                "aliasing_complexity": 2,
                "symmetry_order": 4,
                "solver_timeout_ms": 5000
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate PS-Hard parameters."""
        required_params = {
            "family", "composition_depth", "num_visible_tests", 
            "num_hidden_tests", "num_decoys"
        }
        
        if not all(param in params.parameters for param in required_params):
            return False
        
        # Validate family type
        family_str = params.parameters.get("family", "")
        if family_str not in [f.value for f in PSHardFamily]:
            return False
        
        # Validate numeric constraints
        composition_depth = params.parameters.get("composition_depth", 0)
        if not (4 <= composition_depth <= 8):  # Deep composition requirement
            return False
        
        return True
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """Generate PS-Hard instance from parameters."""
        # Convert parameters to PS-Hard specific format
        family_str = params.parameters["family"]
        family = PSHardFamily(family_str)
        
        ps_params = PSHardParameters(
            family=family,
            composition_depth=params.parameters["composition_depth"],
            branching_factor=params.parameters.get("branching_factor", 2),
            recursion_bound=params.parameters.get("recursion_bound", 3),
            num_visible_tests=params.parameters["num_visible_tests"],
            num_hidden_tests=params.parameters["num_hidden_tests"],
            num_decoys=params.parameters["num_decoys"],
            aliasing_complexity=params.parameters.get("aliasing_complexity", 2),
            symmetry_order=params.parameters.get("symmetry_order", 4),
            solver_timeout_ms=params.parameters.get("solver_timeout_ms", 5000)
        )
        
        # Generate task using appropriate family generator
        generator = self.family_generators[family]
        task = generator.generate_task(ps_params)
        
        # Compute difficulty and memory estimates
        difficulty = task.compute_difficulty_index()
        memory_load = self._estimate_memory_load(task)
        
        return GeneratorInstance(
            game_type=self.game_type,
            instance_data=task,
            oracle_data={
                "ground_truth": task.ground_truth_program,
                "certificate": task.solver_certificate,
                "hidden_tests": task.hidden_tests
            },
            parameter_vector=params,
            witness_sha=self._compute_task_witness(task),
            seed=seed,
            difficulty=difficulty,
            memory_load=memory_load
        )
    
    def compute_difficulty(self, params: ParameterVector) -> float:
        """Compute difficulty surrogate without full generation."""
        # Quick difficulty estimate based on parameters
        depth = params.parameters.get("composition_depth", 4)
        branching = params.parameters.get("branching_factor", 2) 
        decoys = params.parameters.get("num_decoys", 4)
        
        # Use default difficulty coefficients
        alpha, beta, gamma = 1.0, 0.5, 2.0
        
        # Estimate components
        mdl_est = depth * 1.5  # Rough MDL estimate
        branch_est = float(branching)
        decoy_rate_est = min(0.8, decoys / 10.0)  # Higher decoys = higher pass rate
        
        return alpha * mdl_est + beta * branch_est + gamma * decoy_rate_est
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """Compute memory load estimate in tokens."""
        # Estimate tokens based on task complexity
        base_tokens = 100
        depth_tokens = params.parameters.get("composition_depth", 4) * 25
        test_tokens = (
            params.parameters.get("num_visible_tests", 5) + 
            params.parameters.get("num_hidden_tests", 3)
        ) * 15
        decoy_tokens = params.parameters.get("num_decoys", 4) * 30
        
        return base_tokens + depth_tokens + test_tokens + decoy_tokens
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """Run oracle check on PS-Hard task."""
        task: PSHardTask = instance.instance_data
        
        # Verify ground truth program against all tests
        all_tests = task.visible_tests + task.hidden_tests
        is_correct, errors = self.solver.verify_program_correctness(
            task.ground_truth_program, all_tests
        )
        
        return {
            "correct": is_correct,
            "errors": errors,
            "certificate": task.solver_certificate,
            "decoy_validation": task.validate_decoys_against_hidden_tests()
        }
    
    def _estimate_memory_load(self, task: PSHardTask) -> int:
        """Estimate memory load for PS-Hard task."""
        base_load = 150  # Base tokens for task structure
        program_load = len(str(task.ground_truth_program)) // 4  # Rough token estimate
        test_load = (len(task.visible_tests) + len(task.hidden_tests)) * 20
        decoy_load = len(task.decoy_programs) * 35
        
        return base_load + program_load + test_load + decoy_load
    
    def _compute_task_witness(self, task: PSHardTask) -> str:
        """Compute SHA256 witness for PS-Hard task."""
        witness_data = {
            "task_id": task.task_id,
            "family": task.family.value,
            "spec": str(task.spec),
            "ground_truth": str(task.ground_truth_program),
            "visible_tests": [f"{inp}:{out}" for inp, out in task.visible_tests],
            "hidden_tests": [f"{inp}:{out}" for inp, out in task.hidden_tests],
            "decoys": [str(decoy) for decoy in task.decoy_programs],
            "certificate": task.solver_certificate
        }
        
        witness_str = json.dumps(witness_data, sort_keys=True)
        return hashlib.sha256(witness_str.encode()).hexdigest()


def create_ps_hard_curriculum(
    difficulty_rungs: List[Tuple[float, float, float]] = None,
    families: List[PSHardFamily] = None
) -> List[ParameterVector]:
    """
    Create PS-Hard curriculum with laddered difficulty (D0..D3).
    
    Args:
        difficulty_rungs: List of (α, β, γ) coefficients for difficulty rungs
        families: Families to include in curriculum
        
    Returns:
        List of parameter vectors for curriculum
    """
    if difficulty_rungs is None:
        difficulty_rungs = [
            (0.5, 0.3, 1.0),  # D0: Easy
            (0.8, 0.4, 1.5),  # D1: Medium
            (1.0, 0.5, 2.0),  # D2: Hard  
            (1.2, 0.6, 2.5)   # D3: Very Hard
        ]
    
    if families is None:
        families = list(PSHardFamily)
    
    curriculum = []
    
    for rung_idx, (alpha, beta, gamma) in enumerate(difficulty_rungs):
        for family in families:
            # Scale composition depth with difficulty
            min_depth = 4 + rung_idx  
            max_depth = min(8, 4 + rung_idx * 2)
            
            for depth in range(min_depth, max_depth + 1):
                param_vec = ParameterVector(
                    game_type=GameType.MASTERMIND,  # Placeholder
                    parameters={
                        "family": family.value,
                        "composition_depth": depth,
                        "branching_factor": 2 + (rung_idx * 0.5),
                        "recursion_bound": 2 + rung_idx,
                        "num_visible_tests": 5 + rung_idx,
                        "num_hidden_tests": 3 + rung_idx,
                        "num_decoys": 3 + (rung_idx * 2),
                        "aliasing_complexity": 2 + rung_idx,
                        "symmetry_order": 4 + rung_idx,
                        "difficulty_rung": rung_idx,
                        "alpha": alpha,
                        "beta": beta, 
                        "gamma": gamma
                    }
                )
                curriculum.append(param_vec)
    
    return curriculum


# Integration with existing parametric generator registry
if __name__ == "__main__":
    # Test PS-Hard generator
    print("PS-Hard v1 Generator Test")
    
    generator = PSHardGeneratorV1(seed=1337)
    
    # Test with default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Generate a test instance
    try:
        instance = generator.generate_instance(default_params, seed=42)
        print(f"Generated instance with difficulty: {instance.difficulty}")
        print(f"Memory load: {instance.memory_load} tokens")
        print(f"Witness: {instance.witness_sha[:16]}...")
        
        # Verify oracle check
        oracle_result = generator._run_oracle_check(instance)
        print(f"Oracle check: {oracle_result['correct']}")
        
    except Exception as e:
        print(f"Generation failed: {e}")
    
    # Test curriculum generation
    curriculum = create_ps_hard_curriculum()
    print(f"Generated curriculum with {len(curriculum)} parameter vectors")
    print(f"Difficulty rungs: 0-{max(p.parameters.get('difficulty_rung', 0) for p in curriculum)}")
    
    print("PS-Hard v1 system initialized successfully!")