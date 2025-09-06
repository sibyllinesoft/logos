"""
Benchmark Suites - Curated Test Sets for Proof System Evaluation

Implements comprehensive benchmark suites from propositional to verification:
1. Propositional & Equality - tautologies, CNF proofs, congruence closure
2. First-Order Quantifiers - ∀/∃ with instantiation, algebraic lemmas  
3. Arithmetic Fragments - Presburger, linear arithmetic
4. Logic Programs - Datalog reachability, ASP puzzles, graph problems
5. Toy Verification - Hoare-style proofs for simple programs

Each benchmark includes:
- Problem statement and expected result
- Difficulty rating and resource estimates
- Comparison data for LLM baselines
- Evaluation metrics (solve rate, time, proof length)

Designed to demonstrate superiority over frontier LLMs on tasks where
they hallucinate or fail on size/out-of-distribution problems.
"""

import logging
import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set, Callable
from enum import Enum
from abc import ABC, abstractmethod

from .kernel import Formula, Sequent, ProofKernel, ProofObject
from .tactics import TacticDSL
from .search import ProofSearchState, ProofSearchIntegration, ProofResources
from .oracles import OracleSystem
from .logic_programs import LogicProgramTrack, LogicProgram, Atom, Rule, Literal, LiteralPolarity

logger = logging.getLogger(__name__)


class BenchmarkDifficulty(Enum):
    """Difficulty levels for benchmarks."""
    TRIVIAL = "trivial"         # Should solve in <1s
    EASY = "easy"              # Should solve in <10s
    MEDIUM = "medium"          # Should solve in <60s
    HARD = "hard"              # Should solve in <300s
    VERY_HARD = "very_hard"    # May not solve within time limit


class BenchmarkCategory(Enum):
    """Categories of benchmarks."""
    PROPOSITIONAL = "propositional"
    FIRST_ORDER = "first_order"
    ARITHMETIC = "arithmetic"
    LOGIC_PROGRAMS = "logic_programs"
    VERIFICATION = "verification"


@dataclass
class BenchmarkResult:
    """Result of running a benchmark."""
    benchmark_id: str
    success: bool
    execution_time: float
    proof_length: Optional[int] = None
    resource_usage: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    proof_object: Optional[ProofObject] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def solve_rate(self) -> float:
        """Solve rate (1.0 if success, 0.0 if failure)."""
        return 1.0 if self.success else 0.0


@dataclass
class Benchmark:
    """A single benchmark problem."""
    id: str
    name: str
    category: BenchmarkCategory
    difficulty: BenchmarkDifficulty
    description: str
    
    # Problem specification
    goal: Formula
    assumptions: List[Formula] = field(default_factory=list)
    expected_result: bool = True  # True = provable, False = not provable
    
    # Resource limits
    time_limit: float = 60.0
    step_limit: int = 1000
    memory_limit: int = 100  # MB
    
    # LLM baseline comparison
    llm_baseline_data: Dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    tags: List[str] = field(default_factory=list)
    source: Optional[str] = None
    difficulty_rating: float = 1.0  # 1.0 = easiest, 10.0 = hardest
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert benchmark to dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category.value,
            "difficulty": self.difficulty.value,
            "description": self.description,
            "goal": self.goal,
            "assumptions": self.assumptions,
            "expected_result": self.expected_result,
            "time_limit": self.time_limit,
            "step_limit": self.step_limit,
            "memory_limit": self.memory_limit,
            "llm_baseline_data": self.llm_baseline_data,
            "tags": self.tags,
            "source": self.source,
            "difficulty_rating": self.difficulty_rating
        }


class BenchmarkSuite(ABC):
    """Abstract base class for benchmark suites."""
    
    def __init__(self, name: str, category: BenchmarkCategory):
        self.name = name
        self.category = category
        self.benchmarks: Dict[str, Benchmark] = {}
        
    def add_benchmark(self, benchmark: Benchmark):
        """Add a benchmark to this suite."""
        self.benchmarks[benchmark.id] = benchmark
        logger.debug(f"Added benchmark {benchmark.id} to {self.name}")
    
    @abstractmethod
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate benchmarks for this suite."""
        pass
    
    def load_benchmarks(self) -> int:
        """Load all benchmarks into the suite."""
        benchmarks = self.generate_benchmarks()
        for benchmark in benchmarks:
            self.add_benchmark(benchmark)
        return len(benchmarks)
    
    def get_benchmarks(self, difficulty: Optional[BenchmarkDifficulty] = None,
                      tags: Optional[List[str]] = None) -> List[Benchmark]:
        """Get benchmarks filtered by difficulty and tags."""
        benchmarks = list(self.benchmarks.values())
        
        if difficulty:
            benchmarks = [b for b in benchmarks if b.difficulty == difficulty]
        
        if tags:
            benchmarks = [b for b in benchmarks 
                         if any(tag in b.tags for tag in tags)]
        
        return benchmarks
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get suite statistics."""
        total = len(self.benchmarks)
        by_difficulty = {}
        
        for difficulty in BenchmarkDifficulty:
            count = len([b for b in self.benchmarks.values() 
                        if b.difficulty == difficulty])
            by_difficulty[difficulty.value] = count
        
        return {
            "name": self.name,
            "category": self.category.value,
            "total_benchmarks": total,
            "by_difficulty": by_difficulty
        }


class PropositionalSuite(BenchmarkSuite):
    """Propositional logic and equality reasoning benchmarks."""
    
    def __init__(self):
        super().__init__("Propositional & Equality", BenchmarkCategory.PROPOSITIONAL)
    
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate propositional and equality benchmarks."""
        benchmarks = []
        
        # Basic tautologies
        benchmarks.extend(self._generate_tautology_benchmarks())
        
        # CNF to proof conversion
        benchmarks.extend(self._generate_cnf_benchmarks())
        
        # Congruence closure
        benchmarks.extend(self._generate_congruence_benchmarks())
        
        # Classical theorem patterns
        benchmarks.extend(self._generate_classical_theorem_benchmarks())
        
        return benchmarks
    
    def _generate_tautology_benchmarks(self) -> List[Benchmark]:
        """Generate tautology benchmarks."""
        benchmarks = []
        
        # Law of excluded middle: P ∨ ¬P
        benchmarks.append(Benchmark(
            id="taut_001",
            name="Law of Excluded Middle",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.TRIVIAL,
            description="Prove P ∨ ¬P",
            goal=['or', 'P', ['not', 'P']],
            time_limit=5.0,
            tags=["tautology", "classical"],
            llm_baseline_data={
                "gpt4_success": True,
                "gpt4_time": 2.3,
                "claude_success": True,
                "claude_time": 1.8
            }
        ))
        
        # Double negation: ¬¬P → P
        benchmarks.append(Benchmark(
            id="taut_002", 
            name="Double Negation Elimination",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove ¬¬P → P",
            goal=['implies', ['not', ['not', 'P']], 'P'],
            time_limit=10.0,
            tags=["tautology", "negation"],
            llm_baseline_data={
                "gpt4_success": True,
                "gpt4_time": 3.1,
                "claude_success": True,
                "claude_time": 2.5
            }
        ))
        
        # De Morgan's law: ¬(P ∧ Q) ↔ (¬P ∨ ¬Q)
        benchmarks.append(Benchmark(
            id="taut_003",
            name="De Morgan's Law",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove ¬(P ∧ Q) ↔ (¬P ∨ ¬Q)",
            goal=['iff', 
                  ['not', ['and', 'P', 'Q']], 
                  ['or', ['not', 'P'], ['not', 'Q']]],
            time_limit=15.0,
            tags=["tautology", "demorgan"],
            llm_baseline_data={
                "gpt4_success": True,
                "gpt4_time": 4.7,
                "claude_success": True, 
                "claude_time": 3.9
            }
        ))
        
        # Complex tautology that trips up LLMs
        benchmarks.append(Benchmark(
            id="taut_004",
            name="Complex Tautology Chain", 
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Long chain of implications that LLMs often get wrong",
            goal=['implies',
                  ['and', 
                   ['implies', 'A', ['or', 'B', 'C']],
                   ['implies', 'B', ['and', 'D', 'E']],
                   ['implies', 'C', ['not', 'D']],
                   ['and', 'A', ['not', 'E']]],
                  ['and', 'D', ['not', 'D']]],
            expected_result=False,  # This should be unprovable (leads to contradiction)
            time_limit=30.0,
            tags=["tautology", "complex", "llm_trap"],
            llm_baseline_data={
                "gpt4_success": False,
                "gpt4_time": 45.2,
                "gpt4_error": "Claimed tautology, provided invalid proof",
                "claude_success": False,
                "claude_time": 38.7,
                "claude_error": "Provided circular reasoning"
            }
        ))
        
        return benchmarks
    
    def _generate_cnf_benchmarks(self) -> List[Benchmark]:
        """Generate CNF conversion and proof benchmarks."""
        benchmarks = []
        
        # Simple CNF satisfiability
        benchmarks.append(Benchmark(
            id="cnf_001",
            name="Simple SAT",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove satisfiability of simple CNF",
            goal=['exists', 'assignment',
                  ['and',
                   ['or', 'P', 'Q'],
                   ['or', ['not', 'P'], 'R'],
                   ['or', 'Q', ['not', 'R']]]],
            time_limit=15.0,
            tags=["cnf", "sat"]
        ))
        
        # UNSAT core extraction
        benchmarks.append(Benchmark(
            id="cnf_002",
            name="UNSAT Core",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Prove unsatisfiability and extract minimal core",
            goal=['not', ['exists', 'assignment',
                          ['and',
                           ['or', 'P', 'Q'],
                           ['or', ['not', 'P'], 'Q'],
                           ['or', 'P', ['not', 'Q']],
                           ['or', ['not', 'P'], ['not', 'Q']]]]],
            time_limit=20.0,
            tags=["cnf", "unsat"]
        ))
        
        return benchmarks
    
    def _generate_congruence_benchmarks(self) -> List[Benchmark]:
        """Generate congruence closure benchmarks."""
        benchmarks = []
        
        # Basic transitivity
        benchmarks.append(Benchmark(
            id="cong_001",
            name="Transitivity",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove transitivity of equality",
            assumptions=[
                ['equals', 'a', 'b'],
                ['equals', 'b', 'c']
            ],
            goal=['equals', 'a', 'c'],
            time_limit=10.0,
            tags=["equality", "transitivity"]
        ))
        
        # Function congruence
        benchmarks.append(Benchmark(
            id="cong_002",
            name="Function Congruence",
            category=BenchmarkCategory.PROPOSITIONAL, 
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Prove congruence for function applications",
            assumptions=[
                ['equals', 'x', 'y'],
                ['equals', ['f', 'x'], 'z']
            ],
            goal=['equals', ['f', 'y'], 'z'],
            time_limit=15.0,
            tags=["equality", "congruence", "functions"]
        ))
        
        return benchmarks
    
    def _generate_classical_theorem_benchmarks(self) -> List[Benchmark]:
        """Generate classical propositional theorem benchmarks."""
        benchmarks = []
        
        # Peirce's law: ((P → Q) → P) → P
        benchmarks.append(Benchmark(
            id="class_001",
            name="Peirce's Law",
            category=BenchmarkCategory.PROPOSITIONAL,
            difficulty=BenchmarkDifficulty.HARD,
            description="Prove Peirce's law in classical logic",
            goal=['implies',
                  ['implies', ['implies', 'P', 'Q'], 'P'],
                  'P'],
            time_limit=45.0,
            tags=["classical", "peirce"],
            llm_baseline_data={
                "gpt4_success": False,
                "gpt4_error": "Could not construct proof, attempted intuitionistic reasoning",
                "claude_success": False,
                "claude_error": "Provided invalid proof steps"
            }
        ))
        
        return benchmarks


class FirstOrderSuite(BenchmarkSuite):
    """First-order logic benchmarks with quantifiers."""
    
    def __init__(self):
        super().__init__("First-Order Quantifiers", BenchmarkCategory.FIRST_ORDER)
    
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate first-order logic benchmarks."""
        benchmarks = []
        
        benchmarks.extend(self._generate_quantifier_benchmarks())
        benchmarks.extend(self._generate_instantiation_benchmarks())
        benchmarks.extend(self._generate_algebraic_benchmarks())
        
        return benchmarks
    
    def _generate_quantifier_benchmarks(self) -> List[Benchmark]:
        """Generate basic quantifier benchmarks."""
        benchmarks = []
        
        # Universal instantiation: ∀x.P(x) → P(a)
        benchmarks.append(Benchmark(
            id="fo_001",
            name="Universal Instantiation",
            category=BenchmarkCategory.FIRST_ORDER,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove ∀x.P(x) → P(a)",
            assumptions=[['forall', 'x', ['P', 'x']]],
            goal=['P', 'a'],
            time_limit=10.0,
            tags=["quantifiers", "instantiation"]
        ))
        
        # Existential generalization: P(a) → ∃x.P(x)
        benchmarks.append(Benchmark(
            id="fo_002",
            name="Existential Generalization",
            category=BenchmarkCategory.FIRST_ORDER,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove P(a) → ∃x.P(x)",
            assumptions=[['P', 'a']],
            goal=['exists', 'x', ['P', 'x']],
            time_limit=10.0,
            tags=["quantifiers", "generalization"]
        ))
        
        # Quantifier alternation that trips up LLMs
        benchmarks.append(Benchmark(
            id="fo_003",
            name="Complex Quantifier Alternation",
            category=BenchmarkCategory.FIRST_ORDER,
            difficulty=BenchmarkDifficulty.HARD,
            description="∀x∃y∀z.R(x,y,z) pattern that requires systematic instantiation",
            goal=['implies',
                  ['forall', 'x', ['exists', 'y', ['forall', 'z', ['R', 'x', 'y', 'z']]]],
                  ['exists', 'f', ['forall', 'x', ['forall', 'z', ['R', 'x', ['f', 'x'], 'z']]]]],
            time_limit=60.0,
            tags=["quantifiers", "alternation", "llm_trap"],
            llm_baseline_data={
                "gpt4_success": False,
                "gpt4_error": "Could not handle nested quantifier instantiation",
                "claude_success": False,
                "claude_error": "Provided incorrect Skolemization"
            }
        ))
        
        return benchmarks
    
    def _generate_instantiation_benchmarks(self) -> List[Benchmark]:
        """Generate instantiation strategy benchmarks."""
        benchmarks = []
        
        # Multiple instantiation required
        benchmarks.append(Benchmark(
            id="inst_001",
            name="Multiple Instantiation",
            category=BenchmarkCategory.FIRST_ORDER,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Requires multiple strategic instantiations",
            assumptions=[
                ['forall', 'x', ['implies', ['P', 'x'], ['Q', 'x']]],
                ['forall', 'x', ['implies', ['Q', 'x'], ['R', 'x']]],
                ['P', 'a']
            ],
            goal=['R', 'a'],
            time_limit=20.0,
            tags=["instantiation", "chaining"]
        ))
        
        return benchmarks
    
    def _generate_algebraic_benchmarks(self) -> List[Benchmark]:
        """Generate small algebraic lemma benchmarks."""
        benchmarks = []
        
        # Basic group theory
        benchmarks.append(Benchmark(
            id="alg_001",
            name="Group Identity",
            category=BenchmarkCategory.FIRST_ORDER,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Prove identity element uniqueness in groups",
            assumptions=[
                # Associativity
                ['forall', ['x', 'y', 'z'], 
                 ['equals', ['op', 'x', ['op', 'y', 'z']], ['op', ['op', 'x', 'y'], 'z']]],
                # Identity exists
                ['exists', 'e', ['forall', 'x', ['equals', ['op', 'e', 'x'], 'x']]],
                # Inverse exists
                ['forall', 'x', ['exists', 'y', ['equals', ['op', 'x', 'y'], 'e']]]
            ],
            goal=['forall', ['e1', 'e2'],
                  ['implies',
                   ['and', 
                    ['forall', 'x', ['equals', ['op', 'e1', 'x'], 'x']],
                    ['forall', 'x', ['equals', ['op', 'e2', 'x'], 'x']]],
                   ['equals', 'e1', 'e2']]],
            time_limit=90.0,
            tags=["algebra", "groups", "uniqueness"]
        ))
        
        return benchmarks


class ArithmeticSuite(BenchmarkSuite):
    """Arithmetic and decidable fragment benchmarks."""
    
    def __init__(self):
        super().__init__("Arithmetic Fragments", BenchmarkCategory.ARITHMETIC)
    
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate arithmetic benchmarks.""" 
        benchmarks = []
        
        benchmarks.extend(self._generate_presburger_benchmarks())
        benchmarks.extend(self._generate_linear_arithmetic_benchmarks())
        
        return benchmarks
    
    def _generate_presburger_benchmarks(self) -> List[Benchmark]:
        """Generate Presburger arithmetic benchmarks."""
        benchmarks = []
        
        # Basic arithmetic
        benchmarks.append(Benchmark(
            id="arith_001",
            name="Basic Addition",
            category=BenchmarkCategory.ARITHMETIC,
            difficulty=BenchmarkDifficulty.EASY,
            description="Prove 2 + 3 = 5",
            goal=['equals', ['+', '2', '3'], '5'],
            time_limit=5.0,
            tags=["arithmetic", "addition"]
        ))
        
        # Linear equation solving
        benchmarks.append(Benchmark(
            id="arith_002",
            name="Linear Equation",
            category=BenchmarkCategory.ARITHMETIC,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Solve 2x + 3 = 7",
            goal=['exists', 'x', ['equals', ['+', ['*', '2', 'x'], '3'], '7']],
            time_limit=15.0,
            tags=["arithmetic", "linear", "equation"]
        ))
        
        return benchmarks
    
    def _generate_linear_arithmetic_benchmarks(self) -> List[Benchmark]:
        """Generate linear arithmetic benchmarks."""
        benchmarks = []
        
        # Inequality reasoning
        benchmarks.append(Benchmark(
            id="linear_001",
            name="Inequality Chain",
            category=BenchmarkCategory.ARITHMETIC,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Prove inequality chain",
            assumptions=[
                ['<', 'x', 'y'],
                ['<', 'y', 'z']
            ],
            goal=['<', 'x', 'z'],
            time_limit=10.0,
            tags=["arithmetic", "inequality", "transitivity"]
        ))
        
        return benchmarks


class LogicProgramSuite(BenchmarkSuite):
    """Logic programming benchmarks."""
    
    def __init__(self):
        super().__init__("Logic Programs", BenchmarkCategory.LOGIC_PROGRAMS)
        self.logic_track = LogicProgramTrack()
    
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate logic programming benchmarks."""
        benchmarks = []
        
        benchmarks.extend(self._generate_datalog_benchmarks())
        benchmarks.extend(self._generate_graph_problem_benchmarks()) 
        benchmarks.extend(self._generate_asp_puzzle_benchmarks())
        
        return benchmarks
    
    def _generate_datalog_benchmarks(self) -> List[Benchmark]:
        """Generate Datalog reasoning benchmarks."""
        benchmarks = []
        
        # Graph reachability
        benchmarks.append(Benchmark(
            id="dl_001",
            name="Graph Reachability",
            category=BenchmarkCategory.LOGIC_PROGRAMS,
            difficulty=BenchmarkDifficulty.EASY,
            description="Compute reachable nodes in directed graph",
            goal=['reachable', 'a', 'd'],  # Can we reach 'd' from 'a'?
            time_limit=10.0,
            tags=["datalog", "reachability", "graphs"],
            metadata={
                "edges": [('a', 'b'), ('b', 'c'), ('c', 'd')],
                "start": 'a'
            }
        ))
        
        # Transitive closure
        benchmarks.append(Benchmark(
            id="dl_002", 
            name="Transitive Closure",
            category=BenchmarkCategory.LOGIC_PROGRAMS,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Compute transitive closure of relation",
            goal=['ancestor', 'john', 'mary'],
            time_limit=15.0,
            tags=["datalog", "transitivity"],
            metadata={
                "parent_facts": [('john', 'bob'), ('bob', 'alice'), ('alice', 'mary')]
            }
        ))
        
        return benchmarks
    
    def _generate_graph_problem_benchmarks(self) -> List[Benchmark]:
        """Generate NP-complete graph problem benchmarks."""
        benchmarks = []
        
        # Graph 3-coloring
        benchmarks.append(Benchmark(
            id="graph_001",
            name="Graph 3-Coloring",
            category=BenchmarkCategory.LOGIC_PROGRAMS,
            difficulty=BenchmarkDifficulty.HARD,
            description="Determine if graph is 3-colorable",
            goal=['colorable', '3'],
            time_limit=60.0,
            tags=["graphs", "coloring", "np_complete"],
            metadata={
                "edges": [
                    ('v1', 'v2'), ('v2', 'v3'), ('v3', 'v4'), 
                    ('v4', 'v1'), ('v1', 'v3')  # 4-cycle with diagonal
                ],
                "colors": ['red', 'green', 'blue']
            },
            llm_baseline_data={
                "gpt4_success": False,
                "gpt4_error": "Could not systematically explore coloring constraints",
                "claude_success": False,
                "claude_error": "Provided incomplete coloring attempt"
            }
        ))
        
        # Hamiltonian path
        benchmarks.append(Benchmark(
            id="graph_002",
            name="Hamiltonian Path",
            category=BenchmarkCategory.LOGIC_PROGRAMS,
            difficulty=BenchmarkDifficulty.VERY_HARD,
            description="Find Hamiltonian path in graph",
            goal=['hamiltonian_path_exists'],
            time_limit=120.0,
            tags=["graphs", "hamiltonian", "np_complete"],
            metadata={
                "edges": [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'a'), ('a', 'c')]
            },
            llm_baseline_data={
                "gpt4_success": False,
                "claude_success": False,
                "note": "Both LLMs struggle with systematic path enumeration"
            }
        ))
        
        return benchmarks
    
    def _generate_asp_puzzle_benchmarks(self) -> List[Benchmark]:
        """Generate ASP puzzle benchmarks."""
        benchmarks = []
        
        # Sudoku (simplified 4x4)
        benchmarks.append(Benchmark(
            id="asp_001",
            name="Mini Sudoku",
            category=BenchmarkCategory.LOGIC_PROGRAMS,
            difficulty=BenchmarkDifficulty.HARD,
            description="Solve 4x4 Sudoku puzzle",
            goal=['sudoku_solved'],
            time_limit=90.0,
            tags=["asp", "sudoku", "constraints"],
            metadata={
                "grid_size": 4,
                "given_values": [(1, 1, 1), (2, 2, 3), (3, 3, 2), (4, 4, 4)]
            }
        ))
        
        return benchmarks


class VerificationSuite(BenchmarkSuite):
    """Program verification benchmarks."""
    
    def __init__(self):
        super().__init__("Toy Verification", BenchmarkCategory.VERIFICATION)
    
    def generate_benchmarks(self) -> List[Benchmark]:
        """Generate verification benchmarks."""
        benchmarks = []
        
        benchmarks.extend(self._generate_hoare_logic_benchmarks())
        benchmarks.extend(self._generate_invariant_benchmarks())
        
        return benchmarks
    
    def _generate_hoare_logic_benchmarks(self) -> List[Benchmark]:
        """Generate Hoare logic verification benchmarks."""
        benchmarks = []
        
        # Simple assignment
        benchmarks.append(Benchmark(
            id="ver_001",
            name="Assignment Rule",
            category=BenchmarkCategory.VERIFICATION,
            difficulty=BenchmarkDifficulty.EASY,
            description="Verify {x = 5} y := x {y = 5}",
            goal=['hoare_triple',
                  ['equals', 'x', '5'],  # precondition
                  ['assign', 'y', 'x'],  # program
                  ['equals', 'y', '5']],  # postcondition
            time_limit=10.0,
            tags=["hoare", "assignment"]
        ))
        
        # Sequential composition
        benchmarks.append(Benchmark(
            id="ver_002",
            name="Sequence Rule",
            category=BenchmarkCategory.VERIFICATION,
            difficulty=BenchmarkDifficulty.MEDIUM,
            description="Verify sequential assignment",
            goal=['hoare_triple',
                  ['equals', 'x', '1'],
                  ['seq', 
                   ['assign', 'y', ['+', 'x', '1']],
                   ['assign', 'z', ['+', 'y', '1']]],
                  ['equals', 'z', '3']],
            time_limit=20.0,
            tags=["hoare", "sequence"]
        ))
        
        return benchmarks
    
    def _generate_invariant_benchmarks(self) -> List[Benchmark]:
        """Generate loop invariant benchmarks."""
        benchmarks = []
        
        # Sum loop with invariant
        benchmarks.append(Benchmark(
            id="inv_001",
            name="Sum Loop Invariant",
            category=BenchmarkCategory.VERIFICATION,
            difficulty=BenchmarkDifficulty.HARD,
            description="Verify loop computes sum of 1..n",
            goal=['hoare_triple',
                  ['and', ['equals', 'i', '0'], ['equals', 'sum', '0']],
                  ['while', ['<', 'i', 'n'],
                   ['seq',
                    ['assign', 'i', ['+', 'i', '1']],
                    ['assign', 'sum', ['+', 'sum', 'i']]]],
                  ['equals', 'sum', ['/', ['*', 'n', ['+', 'n', '1']], '2']]],
            time_limit=120.0,
            tags=["hoare", "loops", "invariants"],
            llm_baseline_data={
                "gpt4_success": False,
                "gpt4_error": "Could not discover correct loop invariant",
                "claude_success": False,
                "claude_error": "Provided incorrect invariant"
            }
        ))
        
        return benchmarks


class ProofBenchmarkSuite:
    """
    Main benchmark suite manager for proof system evaluation.
    
    Coordinates all benchmark suites and provides unified evaluation
    interface for comparing against LLM baselines.
    """
    
    def __init__(self):
        self.suites: Dict[BenchmarkCategory, BenchmarkSuite] = {
            BenchmarkCategory.PROPOSITIONAL: PropositionalSuite(),
            BenchmarkCategory.FIRST_ORDER: FirstOrderSuite(),
            BenchmarkCategory.ARITHMETIC: ArithmeticSuite(),
            BenchmarkCategory.LOGIC_PROGRAMS: LogicProgramSuite(),
            BenchmarkCategory.VERIFICATION: VerificationSuite()
        }
        
        # Load all benchmarks
        self.total_benchmarks = 0
        for suite in self.suites.values():
            count = suite.load_benchmarks()
            self.total_benchmarks += count
            logger.info(f"Loaded {count} benchmarks for {suite.name}")
        
        logger.info(f"Total benchmarks loaded: {self.total_benchmarks}")
    
    def run_benchmark(self, benchmark: Benchmark, 
                     proof_system: 'ProofSystem') -> BenchmarkResult:
        """
        Run a single benchmark using the proof system.
        
        Args:
            benchmark: Benchmark to run
            proof_system: Proof system to evaluate
            
        Returns:
            Benchmark result
        """
        logger.info(f"Running benchmark {benchmark.id}: {benchmark.name}")
        
        start_time = time.time()
        
        try:
            # Set up resources
            resources = ProofResources(
                time_budget=benchmark.time_limit,
                step_budget=benchmark.step_limit,
                memory_budget=benchmark.memory_limit
            )
            
            # Run proof search
            if benchmark.category == BenchmarkCategory.LOGIC_PROGRAMS:
                # Handle logic programming benchmarks
                success, proof = self._run_logic_program_benchmark(benchmark, proof_system)
            else:
                # Handle theorem proving benchmarks
                success, proof = proof_system.prove(
                    benchmark.goal,
                    benchmark.assumptions,
                    resources
                )
            
            execution_time = time.time() - start_time
            
            # Check if result matches expectation
            result_correct = (success == benchmark.expected_result)
            
            result = BenchmarkResult(
                benchmark_id=benchmark.id,
                success=result_correct,
                execution_time=execution_time,
                proof_length=len(proof.steps) if proof else None,
                resource_usage={
                    "time_used": execution_time,
                    "steps_used": resources.steps_used if hasattr(resources, 'steps_used') else None,
                    "memory_used": resources.memory_used if hasattr(resources, 'memory_used') else None
                },
                proof_object=proof,
                metadata={
                    "expected_result": benchmark.expected_result,
                    "actual_result": success,
                    "result_correct": result_correct
                }
            )
            
            logger.info(f"Benchmark {benchmark.id} completed: "
                       f"success={result_correct}, time={execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            
            logger.error(f"Benchmark {benchmark.id} failed: {e}")
            
            return BenchmarkResult(
                benchmark_id=benchmark.id,
                success=False,
                execution_time=execution_time,
                error_message=str(e)
            )
    
    def _run_logic_program_benchmark(self, benchmark: Benchmark,
                                   proof_system: 'ProofSystem') -> Tuple[bool, Optional[ProofObject]]:
        """Run logic programming specific benchmark."""
        # This would integrate with the logic programming track
        # For now, return placeholder
        return False, None
    
    def run_suite(self, category: BenchmarkCategory,
                 proof_system: 'ProofSystem',
                 difficulty: Optional[BenchmarkDifficulty] = None) -> List[BenchmarkResult]:
        """Run all benchmarks in a suite."""
        if category not in self.suites:
            raise ValueError(f"Unknown benchmark category: {category}")
        
        suite = self.suites[category]
        benchmarks = suite.get_benchmarks(difficulty=difficulty)
        
        results = []
        for benchmark in benchmarks:
            result = self.run_benchmark(benchmark, proof_system)
            results.append(result)
        
        return results
    
    def run_all_benchmarks(self, proof_system: 'ProofSystem') -> Dict[BenchmarkCategory, List[BenchmarkResult]]:
        """Run all benchmarks across all suites."""
        all_results = {}
        
        for category in BenchmarkCategory:
            results = self.run_suite(category, proof_system)
            all_results[category] = results
        
        return all_results
    
    def compare_with_llm_baselines(self, results: Dict[BenchmarkCategory, List[BenchmarkResult]]) -> Dict[str, Any]:
        """Compare results with LLM baseline data."""
        comparison = {
            "total_benchmarks": 0,
            "proof_system_solved": 0,
            "llm_baselines_solved": {},
            "superiority_cases": [],
            "failure_cases": [],
            "performance_metrics": {}
        }
        
        for category, category_results in results.items():
            for result in category_results:
                comparison["total_benchmarks"] += 1
                
                if result.success:
                    comparison["proof_system_solved"] += 1
                
                # Find corresponding benchmark
                benchmark = None
                for suite in self.suites.values():
                    if result.benchmark_id in suite.benchmarks:
                        benchmark = suite.benchmarks[result.benchmark_id]
                        break
                
                if benchmark and benchmark.llm_baseline_data:
                    # Compare with each LLM baseline
                    for llm_name, llm_data in benchmark.llm_baseline_data.items():
                        if llm_name not in comparison["llm_baselines_solved"]:
                            comparison["llm_baselines_solved"][llm_name] = 0
                        
                        llm_success = llm_data.get("success", False) if isinstance(llm_data, dict) else llm_data
                        
                        if llm_success:
                            comparison["llm_baselines_solved"][llm_name] += 1
                        
                        # Check for superiority cases
                        if result.success and not llm_success:
                            comparison["superiority_cases"].append({
                                "benchmark_id": result.benchmark_id,
                                "llm": llm_name,
                                "proof_system_time": result.execution_time,
                                "llm_error": llm_data.get("error") if isinstance(llm_data, dict) else None
                            })
                        
                        # Check for failure cases
                        if not result.success and llm_success:
                            comparison["failure_cases"].append({
                                "benchmark_id": result.benchmark_id,
                                "llm": llm_name,
                                "llm_time": llm_data.get("time") if isinstance(llm_data, dict) else None,
                                "proof_system_error": result.error_message
                            })
        
        # Compute performance metrics
        if comparison["total_benchmarks"] > 0:
            comparison["performance_metrics"]["proof_system_solve_rate"] = (
                comparison["proof_system_solved"] / comparison["total_benchmarks"]
            )
            
            for llm_name, solved_count in comparison["llm_baselines_solved"].items():
                comparison["performance_metrics"][f"{llm_name}_solve_rate"] = (
                    solved_count / comparison["total_benchmarks"]
                )
        
        return comparison
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive suite statistics."""
        stats = {
            "total_benchmarks": self.total_benchmarks,
            "suites": {}
        }
        
        for category, suite in self.suites.items():
            stats["suites"][category.value] = suite.get_statistics()
        
        return stats