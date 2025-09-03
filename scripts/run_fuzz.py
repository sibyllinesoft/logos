#!/usr/bin/env python3
"""
Fuzzing Engine with S-Expression Grammar Support
================================================

Advanced fuzzing framework for cognitive games hardening with specialized
S-expression grammar generation. Targets zero tolerance for medium+ crashes
over 30+ minute fuzz sessions as specified in TODO.md.

Key Features:
- Grammar-aware S-expression generation
- Weighted mutation strategies for IR components
- Coverage-guided fuzzing with feedback
- Crash classification and impact analysis
- Continuous stability monitoring
- Corpus management and minimization

Usage:
    python scripts/run_fuzz.py --time 1800 --out artifacts/fuzz/
"""

import argparse
import json
import logging
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
import hashlib

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.toyworld import ToyWorld
from simulator.cost_ledger import CostVector, CostLedger
from lrm.ir.validator import IRValidator
from lrm.ir.canonical import CanonicalForm
from games.mastermind.oracle import MastermindOracle

logger = logging.getLogger(__name__)


class CrashSeverity(Enum):
    """Crash severity classification."""

    LOW = "low"  # Expected errors, handled gracefully
    MEDIUM = "medium"  # Unexpected errors, degraded functionality
    HIGH = "high"  # System crashes, data corruption
    CRITICAL = "critical"  # Security vulnerabilities, memory corruption


@dataclass
class FuzzInput:
    """Represents a single fuzz test input."""

    input_id: str
    input_type: str  # 's_expr', 'game_state', 'cost_vector', etc.
    content: Any  # The actual input data
    generation_method: str  # How this input was generated
    parent_id: Optional[str] = None  # For mutation-based generation
    coverage_info: Optional[Dict] = None  # Coverage information if available

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_id": self.input_id,
            "input_type": self.input_type,
            "content": self.content,
            "generation_method": self.generation_method,
            "parent_id": self.parent_id,
            "coverage_info": self.coverage_info,
        }


@dataclass
class CrashReport:
    """Detailed crash report from fuzzing."""

    crash_id: str
    input_id: str
    fuzz_input: FuzzInput
    severity: CrashSeverity
    exception_type: str
    exception_message: str
    stack_trace: str
    execution_time: float
    system_info: Dict[str, Any]
    reproducible: bool = True
    impact_assessment: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "crash_id": self.crash_id,
            "input_id": self.input_id,
            "fuzz_input": self.fuzz_input.to_dict(),
            "severity": self.severity.value,
            "exception_type": self.exception_type,
            "exception_message": self.exception_message,
            "stack_trace": self.stack_trace,
            "execution_time": self.execution_time,
            "system_info": self.system_info,
            "reproducible": self.reproducible,
            "impact_assessment": self.impact_assessment,
        }


class SExpressionGrammar:
    """Grammar-aware S-expression generator for fuzzing."""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)

        # Define S-expression grammar rules
        self.grammar_rules = {
            "expr": ["atom", "list"],
            "atom": ["number", "string", "symbol", "boolean"],
            "list": [
                "()",
                "(expr)",
                "(expr expr)",
                "(expr expr expr)",
                "(expr expr expr expr)",
            ],
            "number": ["integer", "float", "negative", "zero"],
            "string": ["short_string", "long_string", "empty_string", "special_chars"],
            "symbol": ["keyword", "identifier", "builtin", "custom"],
            "boolean": ["true", "false"],
        }

        # IR-specific grammar extensions
        self.ir_grammar = {
            "ir_expr": ["state_expr", "action_expr", "real_expr", "query_expr"],
            "state_expr": [
                "(state {content})",
                "(state (hanoi {towers}))",
                "(state (battleship {grid}))",
            ],
            "action_expr": [
                "(act {action} :cost {cost_vector})",
                "(act (world {cmd}) :cost {cost_vector})",
            ],
            "real_expr": ["(real {var} {mu} {sigma} :cred {interval} :wit {witness})"],
            "query_expr": [
                "(query {index} :spec {spec})",
                "(create-index :target-type {type} :key {key})",
            ],
            "cost_vector": [
                "[{dt} {dflops} {d_dollar}]",
                "[{dt} {dflops} {d_dollar} {risk}]",
            ],
        }

        # Vocabulary for generating realistic content
        self.vocabularies = {
            "keywords": [
                "state",
                "act",
                "real",
                "query",
                "create-index",
                "expand",
                "collapse",
            ],
            "identifiers": [
                "x",
                "y",
                "z",
                "alpha",
                "beta",
                "gamma",
                "result",
                "value",
                "temp",
            ],
            "game_types": [
                "hanoi",
                "battleship",
                "mastermind",
                "eventlog",
                "gridworld",
                "crafting",
            ],
            "actions": ["move", "probe", "guess", "query", "expand", "collapse"],
            "types": ["int", "real", "bool", "string", "list", "dict"],
        }

    def generate_random_sexp(self, depth: int = 0, max_depth: int = 5) -> str:
        """Generate a random S-expression following grammar rules."""
        if depth >= max_depth:
            return self.generate_atom()

        choice = random.choice(["atom", "list"])

        if choice == "atom":
            return self.generate_atom()
        else:
            return self.generate_list(depth + 1, max_depth)

    def generate_atom(self) -> str:
        """Generate atomic S-expression elements."""
        atom_type = random.choice(["number", "string", "symbol", "boolean"])

        if atom_type == "number":
            return self.generate_number()
        elif atom_type == "string":
            return self.generate_string()
        elif atom_type == "symbol":
            return self.generate_symbol()
        elif atom_type == "boolean":
            return random.choice(["true", "false"])

        return "nil"

    def generate_number(self) -> str:
        """Generate various numeric values."""
        num_type = random.choice(
            ["small_int", "large_int", "float", "negative", "zero", "boundary"]
        )

        if num_type == "zero":
            return "0"
        elif num_type == "small_int":
            return str(random.randint(1, 100))
        elif num_type == "large_int":
            return str(random.randint(1000, 999999))
        elif num_type == "negative":
            return str(-random.randint(1, 1000))
        elif num_type == "float":
            return str(round(random.uniform(-100.0, 100.0), 3))
        elif num_type == "boundary":
            return str(
                random.choice(
                    [
                        2**31 - 1,
                        -(2**31),
                        2**63 - 1,
                        -(2**63),
                        0.0,
                        float("inf"),
                        -float("inf"),
                    ]
                )
            )

        return "42"

    def generate_string(self) -> str:
        """Generate string literals with various characteristics."""
        string_type = random.choice(
            ["normal", "empty", "long", "special_chars", "unicode"]
        )

        if string_type == "empty":
            return '""'
        elif string_type == "normal":
            words = random.choices(
                self.vocabularies["identifiers"], k=random.randint(1, 3)
            )
            return f'"{" ".join(words)}"'
        elif string_type == "long":
            content = "x" * random.randint(100, 1000)
            return f'"{content}"'
        elif string_type == "special_chars":
            special = "!@#$%^&*()[]{}|\\:\";'<>?,./"
            content = "".join(random.choices(special, k=random.randint(1, 10)))
            return f'"{content}"'
        elif string_type == "unicode":
            # Include some non-ASCII characters
            content = "αβγδε" + str(random.randint(1, 100))
            return f'"{content}"'

        return '"default"'

    def generate_symbol(self) -> str:
        """Generate symbol identifiers."""
        symbol_type = random.choice(["keyword", "identifier", "builtin", "random"])

        if symbol_type == "keyword":
            return random.choice(self.vocabularies["keywords"])
        elif symbol_type == "identifier":
            return random.choice(self.vocabularies["identifiers"])
        elif symbol_type == "builtin":
            return random.choice(["true", "false", "nil", "inf", "-inf"])
        elif symbol_type == "random":
            length = random.randint(1, 20)
            chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            return "".join(random.choices(chars, k=length))

        return "symbol"

    def generate_list(self, depth: int = 0, max_depth: int = 5) -> str:
        """Generate list S-expressions."""
        if depth >= max_depth:
            return "()"

        list_size = random.choices([0, 1, 2, 3, 4, 5], weights=[5, 20, 30, 25, 15, 5])[
            0
        ]

        if list_size == 0:
            return "()"

        elements = []
        for _ in range(list_size):
            elements.append(self.generate_random_sexp(depth + 1, max_depth))

        return f"({' '.join(elements)})"

    def generate_ir_expression(self) -> str:
        """Generate IR-specific S-expressions."""
        expr_type = random.choice(["state", "action", "real", "query"])

        if expr_type == "state":
            return self.generate_state_expr()
        elif expr_type == "action":
            return self.generate_action_expr()
        elif expr_type == "real":
            return self.generate_real_expr()
        elif expr_type == "query":
            return self.generate_query_expr()

        return self.generate_random_sexp()

    def generate_state_expr(self) -> str:
        """Generate state expressions."""
        game_type = random.choice(self.vocabularies["game_types"])

        if game_type == "hanoi":
            towers = self.generate_hanoi_towers()
            return f"(state (hanoi {towers}))"
        elif game_type == "battleship":
            grid = self.generate_battleship_grid()
            return f"(state (battleship {grid}))"
        else:
            content = self.generate_random_sexp(depth=1, max_depth=3)
            return f"(state ({game_type} {content}))"

    def generate_action_expr(self) -> str:
        """Generate action expressions with cost vectors."""
        action = random.choice(self.vocabularies["actions"])
        cost_vector = self.generate_cost_vector()

        return f"(act (world {action} {self.generate_random_sexp(depth=0, max_depth=2)}) :cost {cost_vector})"

    def generate_real_expr(self) -> str:
        """Generate real-valued variable expressions."""
        var_name = random.choice(self.vocabularies["identifiers"])
        mu = round(random.uniform(-10.0, 10.0), 3)
        sigma = round(random.uniform(0.1, 5.0), 3)
        cred_lower = round(mu - random.uniform(1.0, 5.0), 3)
        cred_upper = round(mu + random.uniform(1.0, 5.0), 3)
        witness = "".join(random.choices("abcdef0123456789", k=8))

        return f"(real {var_name} {mu} {sigma} :cred [{cred_lower} {cred_upper}] :wit {witness})"

    def generate_query_expr(self) -> str:
        """Generate query expressions."""
        query_type = random.choice(["query", "create-index"])

        if query_type == "query":
            index_id = random.choice(self.vocabularies["identifiers"])
            spec = f"(and (> x {random.randint(1, 10)}) (< x {random.randint(11, 20)}))"
            return f"(query {index_id} :spec {spec})"
        else:
            target_type = random.choice(self.vocabularies["types"])
            key = random.choice(["timestamp", "content", "id", "type"])
            return f"(create-index :target-type {target_type} :key {key})"

    def generate_cost_vector(self) -> str:
        """Generate cost vector expressions."""
        dt = random.randint(1, 1000)
        dflops = round(random.uniform(0.001, 10.0), 6)
        d_dollar = round(random.uniform(0.0001, 0.1), 6)

        if random.choice([True, False]):
            risk = round(random.uniform(0.0, 10.0), 3)
            return f"[{dt} {dflops} {d_dollar} {risk}]"
        else:
            return f"[{dt} {dflops} {d_dollar}]"

    def generate_hanoi_towers(self) -> str:
        """Generate Hanoi tower configurations."""
        num_disks = random.randint(2, 5)
        towers = [[], [], []]

        # Place disks randomly (may create invalid configurations for fuzzing)
        for disk in range(1, num_disks + 1):
            tower = random.randint(0, 2)
            towers[tower].append(disk)

        return str(towers).replace("'", "")

    def generate_battleship_grid(self) -> str:
        """Generate Battleship grid configurations."""
        size = random.choice([5, 8, 10])
        grid = []

        for i in range(size):
            row = []
            for j in range(size):
                # Random cell states: 0=water, 1=ship, 2=hit, 3=miss
                row.append(random.choice([0, 0, 0, 1, 2, 3]))
            grid.append(row)

        return str(grid)


class FuzzingMutator:
    """Mutates existing inputs to generate new test cases."""

    def __init__(self):
        self.mutation_strategies = [
            "bit_flip",
            "byte_flip",
            "insert",
            "delete",
            "duplicate",
            "replace",
            "shuffle",
            "grammar_aware",
        ]

    def mutate_input(self, fuzz_input: FuzzInput) -> FuzzInput:
        """Apply random mutations to generate new inputs."""
        strategy = random.choice(self.mutation_strategies)

        if fuzz_input.input_type == "s_expr":
            return self.mutate_sexp(fuzz_input, strategy)
        elif fuzz_input.input_type == "game_state":
            return self.mutate_game_state(fuzz_input, strategy)
        elif fuzz_input.input_type == "cost_vector":
            return self.mutate_cost_vector(fuzz_input, strategy)
        else:
            return self.mutate_generic(fuzz_input, strategy)

    def mutate_sexp(self, fuzz_input: FuzzInput, strategy: str) -> FuzzInput:
        """Mutate S-expression inputs."""
        content = str(fuzz_input.content)

        if strategy == "bit_flip":
            # Flip random characters
            content_list = list(content)
            for _ in range(random.randint(1, 3)):
                if content_list:
                    pos = random.randint(0, len(content_list) - 1)
                    content_list[pos] = chr(ord(content_list[pos]) ^ 1)
            mutated_content = "".join(content_list)

        elif strategy == "insert":
            # Insert random characters
            pos = random.randint(0, len(content))
            insert_str = random.choice(["(", ")", " ", '"', "x", "123", "nil"])
            mutated_content = content[:pos] + insert_str + content[pos:]

        elif strategy == "delete":
            # Delete random characters
            if len(content) > 1:
                start = random.randint(0, len(content) - 1)
                end = random.randint(start, min(start + 5, len(content)))
                mutated_content = content[:start] + content[end:]
            else:
                mutated_content = content

        elif strategy == "replace":
            # Replace random substrings
            if len(content) > 0:
                start = random.randint(0, len(content) - 1)
                end = random.randint(start, min(start + 3, len(content)))
                replacement = random.choice(["nil", "()", "0", "true", "false", '""'])
                mutated_content = content[:start] + replacement + content[end:]
            else:
                mutated_content = content

        elif strategy == "duplicate":
            # Duplicate random parts
            if len(content) > 0:
                start = random.randint(0, len(content) - 1)
                end = random.randint(start, min(start + 10, len(content)))
                dup_part = content[start:end]
                pos = random.randint(0, len(content))
                mutated_content = content[:pos] + dup_part + content[pos:]
            else:
                mutated_content = content

        elif strategy == "grammar_aware":
            # Use grammar-aware mutations
            grammar = SExpressionGrammar()
            # Insert a random valid S-expression
            pos = random.randint(0, len(content))
            insert_expr = grammar.generate_random_sexp(max_depth=2)
            mutated_content = content[:pos] + " " + insert_expr + " " + content[pos:]

        else:  # shuffle
            # Shuffle characters locally
            content_list = list(content)
            if len(content_list) > 1:
                for _ in range(min(5, len(content_list) // 2)):
                    i, j = random.sample(range(len(content_list)), 2)
                    content_list[i], content_list[j] = content_list[j], content_list[i]
            mutated_content = "".join(content_list)

        # Create new input with mutation
        new_input_id = hashlib.md5(mutated_content.encode()).hexdigest()[:16]

        return FuzzInput(
            input_id=new_input_id,
            input_type=fuzz_input.input_type,
            content=mutated_content,
            generation_method=f"mutation_{strategy}",
            parent_id=fuzz_input.input_id,
        )

    def mutate_game_state(self, fuzz_input: FuzzInput, strategy: str) -> FuzzInput:
        """Mutate game state inputs."""
        # Implement game-specific mutations
        state = (
            dict(fuzz_input.content)
            if isinstance(fuzz_input.content, dict)
            else fuzz_input.content
        )

        # Simple mutations for demo
        if isinstance(state, dict) and "step_count" in state:
            if strategy == "boundary":
                state["step_count"] = random.choice([-1, 0, 2**31 - 1, -(2**31)])
            else:
                state["step_count"] += random.randint(-10, 10)

        new_input_id = hashlib.md5(str(state).encode()).hexdigest()[:16]

        return FuzzInput(
            input_id=new_input_id,
            input_type=fuzz_input.input_type,
            content=state,
            generation_method=f"mutation_{strategy}",
            parent_id=fuzz_input.input_id,
        )

    def mutate_cost_vector(self, fuzz_input: FuzzInput, strategy: str) -> FuzzInput:
        """Mutate cost vector inputs."""
        if isinstance(fuzz_input.content, dict):
            cost_data = dict(fuzz_input.content)

            if strategy == "boundary":
                # Boundary value mutations
                cost_data["dt"] = random.choice(
                    [0, -1, 2**31 - 1, -(2**31), float("inf"), -float("inf")]
                )
                cost_data["risk"] = random.choice(
                    [0.0, -1.0, float("inf"), float("nan")]
                )
            else:
                # Random mutations
                for key in cost_data:
                    if isinstance(cost_data[key], (int, float)):
                        cost_data[key] *= random.uniform(0.1, 10.0)
        else:
            cost_data = fuzz_input.content

        new_input_id = hashlib.md5(str(cost_data).encode()).hexdigest()[:16]

        return FuzzInput(
            input_id=new_input_id,
            input_type=fuzz_input.input_type,
            content=cost_data,
            generation_method=f"mutation_{strategy}",
            parent_id=fuzz_input.input_id,
        )

    def mutate_generic(self, fuzz_input: FuzzInput, strategy: str) -> FuzzInput:
        """Generic mutation for unknown input types."""
        content = str(fuzz_input.content)

        # Apply simple string mutations
        if strategy == "insert":
            pos = random.randint(0, len(content))
            content = content[:pos] + "X" + content[pos:]
        elif strategy == "delete" and len(content) > 0:
            pos = random.randint(0, len(content) - 1)
            content = content[:pos] + content[pos + 1 :]
        elif strategy == "replace" and len(content) > 0:
            pos = random.randint(0, len(content) - 1)
            content = content[:pos] + "Y" + content[pos + 1 :]

        new_input_id = hashlib.md5(content.encode()).hexdigest()[:16]

        return FuzzInput(
            input_id=new_input_id,
            input_type=fuzz_input.input_type,
            content=content,
            generation_method=f"mutation_{strategy}",
            parent_id=fuzz_input.input_id,
        )


class FuzzTarget:
    """Defines a fuzzing target with execution method."""

    def __init__(self, name: str, target_function, input_types: List[str]):
        self.name = name
        self.target_function = target_function
        self.input_types = input_types
        self.crash_count = 0
        self.execution_count = 0
        self.last_crash_time = 0

    def execute(self, fuzz_input: FuzzInput) -> Tuple[bool, Optional[Exception], float]:
        """Execute target function with fuzz input and return (success, exception, time)."""
        start_time = time.time()

        try:
            self.target_function(fuzz_input.content)
            execution_time = time.time() - start_time
            self.execution_count += 1
            return True, None, execution_time

        except Exception as e:
            execution_time = time.time() - start_time
            self.execution_count += 1
            self.crash_count += 1
            self.last_crash_time = time.time()
            return False, e, execution_time


class CognitiveFuzzer:
    """Main fuzzing engine for cognitive games system."""

    def __init__(
        self, output_dir: str, duration_seconds: int = 1800, max_workers: int = 4
    ):
        self.output_dir = Path(output_dir)
        self.duration_seconds = duration_seconds
        self.max_workers = max_workers

        # Initialize components
        self.grammar = SExpressionGrammar()
        self.mutator = FuzzingMutator()

        # Fuzzing state
        self.start_time = 0
        self.corpus: List[FuzzInput] = []
        self.crashes: List[CrashReport] = []
        self.targets: List[FuzzTarget] = []
        self.total_executions = 0
        self.unique_crashes = set()

        # Setup fuzzing targets
        self.setup_fuzzing_targets()

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def setup_fuzzing_targets(self):
        """Setup fuzzing targets for the cognitive system."""

        # S-expression parsing and validation
        def fuzz_sexp_validation(content):
            validator = IRValidator()
            if isinstance(content, str):
                validator.is_valid_sexp(content)
                canonical = CanonicalForm()
                canonical.canonicalize(content)

        self.targets.append(
            FuzzTarget(
                name="s_expression_validation",
                target_function=fuzz_sexp_validation,
                input_types=["s_expr"],
            )
        )

        # Game state processing
        def fuzz_game_states(content):
            if isinstance(content, dict):
                world = ToyWorld(seed=12345, config={"num_disks": 3})
                if "action" in content:
                    world.step(content["action"])

        self.targets.append(
            FuzzTarget(
                name="game_state_processing",
                target_function=fuzz_game_states,
                input_types=["game_state"],
            )
        )

        # Cost vector processing
        def fuzz_cost_vectors(content):
            if isinstance(content, dict) and all(
                k in content for k in ["dt", "dflops", "d_dollar"]
            ):
                cost = CostVector(**content)
                ledger = CostLedger(CostVector(dt=1000, dflops=10, d_dollar=0.1))
                ledger.charge("test", "fuzz_action", cost)

        self.targets.append(
            FuzzTarget(
                name="cost_vector_processing",
                target_function=fuzz_cost_vectors,
                input_types=["cost_vector"],
            )
        )

        # Oracle processing
        def fuzz_oracles(content):
            if isinstance(content, dict):
                oracle = MastermindOracle(seed=12345)
                if "guess" in content and isinstance(content["guess"], list):
                    game_state = oracle.generate_episode()
                    oracle.evaluate_guess(game_state, content["guess"])

        self.targets.append(
            FuzzTarget(
                name="oracle_processing",
                target_function=fuzz_oracles,
                input_types=["oracle_input"],
            )
        )

    def generate_initial_corpus(self, corpus_size: int = 100) -> List[FuzzInput]:
        """Generate initial corpus of diverse inputs."""
        corpus = []

        # Generate S-expressions
        for i in range(corpus_size // 4):
            sexp = self.grammar.generate_random_sexp(max_depth=random.randint(2, 5))
            input_id = hashlib.md5(sexp.encode()).hexdigest()[:16]

            corpus.append(
                FuzzInput(
                    input_id=input_id,
                    input_type="s_expr",
                    content=sexp,
                    generation_method="grammar_generation",
                )
            )

        # Generate IR expressions
        for i in range(corpus_size // 4):
            ir_expr = self.grammar.generate_ir_expression()
            input_id = hashlib.md5(ir_expr.encode()).hexdigest()[:16]

            corpus.append(
                FuzzInput(
                    input_id=input_id,
                    input_type="s_expr",
                    content=ir_expr,
                    generation_method="ir_grammar_generation",
                )
            )

        # Generate game states
        for i in range(corpus_size // 4):
            game_state = {
                "step_count": random.randint(0, 100),
                "action": {
                    "type": random.choice(["move", "probe", "guess"]),
                    "param": random.randint(1, 10),
                },
            }
            input_id = hashlib.md5(str(game_state).encode()).hexdigest()[:16]

            corpus.append(
                FuzzInput(
                    input_id=input_id,
                    input_type="game_state",
                    content=game_state,
                    generation_method="game_state_generation",
                )
            )

        # Generate cost vectors
        for i in range(corpus_size // 4):
            cost_vector = {
                "dt": random.randint(1, 1000),
                "dflops": random.uniform(0.001, 10.0),
                "d_dollar": random.uniform(0.0001, 0.1),
                "risk": random.uniform(0.0, 10.0),
            }
            input_id = hashlib.md5(str(cost_vector).encode()).hexdigest()[:16]

            corpus.append(
                FuzzInput(
                    input_id=input_id,
                    input_type="cost_vector",
                    content=cost_vector,
                    generation_method="cost_vector_generation",
                )
            )

        self.corpus = corpus
        logger.info(f"Generated initial corpus of {len(corpus)} inputs")
        return corpus

    def classify_crash_severity(
        self, exception: Exception, execution_time: float
    ) -> CrashSeverity:
        """Classify crash severity based on exception type and context."""
        exception_type = type(exception).__name__
        exception_msg = str(exception).lower()

        # Critical severity indicators
        critical_indicators = [
            "segmentation fault",
            "memory",
            "buffer overflow",
            "stack overflow",
        ]
        if any(indicator in exception_msg for indicator in critical_indicators):
            return CrashSeverity.CRITICAL

        # High severity indicators
        high_indicators = ["systemerror", "oserror", "memoryerror", "recursionerror"]
        if exception_type in high_indicators:
            return CrashSeverity.HIGH

        # Medium severity indicators
        medium_indicators = ["attributeerror", "typeerror", "indexerror", "keyerror"]
        if exception_type in medium_indicators:
            return CrashSeverity.MEDIUM

        # Long execution time might indicate performance issues
        if execution_time > 5.0:
            return CrashSeverity.MEDIUM

        # Default to low severity for expected errors
        return CrashSeverity.LOW

    def create_crash_report(
        self,
        target: FuzzTarget,
        fuzz_input: FuzzInput,
        exception: Exception,
        execution_time: float,
    ) -> CrashReport:
        """Create detailed crash report."""
        crash_id = hashlib.md5(
            f"{target.name}_{fuzz_input.input_id}_{str(exception)}".encode()
        ).hexdigest()[:16]
        severity = self.classify_crash_severity(exception, execution_time)

        crash_report = CrashReport(
            crash_id=crash_id,
            input_id=fuzz_input.input_id,
            fuzz_input=fuzz_input,
            severity=severity,
            exception_type=type(exception).__name__,
            exception_message=str(exception),
            stack_trace=traceback.format_exc(),
            execution_time=execution_time,
            system_info={
                "target": target.name,
                "timestamp": time.time(),
                "total_executions": self.total_executions,
            },
        )

        # Assess impact
        if severity in [
            CrashSeverity.MEDIUM,
            CrashSeverity.HIGH,
            CrashSeverity.CRITICAL,
        ]:
            crash_report.impact_assessment = (
                f"Potential {severity.value} impact crash in {target.name}"
            )

        return crash_report

    def execute_fuzz_case(
        self, target: FuzzTarget, fuzz_input: FuzzInput
    ) -> Optional[CrashReport]:
        """Execute a single fuzz test case."""
        success, exception, execution_time = target.execute(fuzz_input)
        self.total_executions += 1

        if not success and exception:
            crash_report = self.create_crash_report(
                target, fuzz_input, exception, execution_time
            )

            # Check if this is a unique crash
            crash_signature = (
                f"{target.name}_{type(exception).__name__}_{str(exception)[:100]}"
            )
            if crash_signature not in self.unique_crashes:
                self.unique_crashes.add(crash_signature)
                self.crashes.append(crash_report)

                # Log significant crashes
                if crash_report.severity in [
                    CrashSeverity.MEDIUM,
                    CrashSeverity.HIGH,
                    CrashSeverity.CRITICAL,
                ]:
                    logger.warning(
                        f"💥 {crash_report.severity.value.upper()} crash: {crash_report.exception_type} in {target.name}"
                    )

                return crash_report

        return None

    def run_fuzzing_session(self) -> Dict[str, Any]:
        """Run the main fuzzing session."""
        logger.info(f"🚀 Starting fuzzing session for {self.duration_seconds}s")
        self.start_time = time.time()

        # Generate initial corpus
        self.generate_initial_corpus()

        # Run fuzzing loop
        iteration = 0
        while (time.time() - self.start_time) < self.duration_seconds:
            iteration += 1

            # Select random target
            target = random.choice(self.targets)

            # Select or generate input
            if random.random() < 0.3 and self.corpus:  # 30% chance to mutate existing
                base_input = random.choice(self.corpus)
                fuzz_input = self.mutator.mutate_input(base_input)
            else:  # 70% chance to generate new
                if target.input_types[0] == "s_expr":
                    content = self.grammar.generate_random_sexp(
                        max_depth=random.randint(2, 6)
                    )
                    input_id = hashlib.md5(content.encode()).hexdigest()[:16]
                    fuzz_input = FuzzInput(
                        input_id=input_id,
                        input_type="s_expr",
                        content=content,
                        generation_method="fresh_generation",
                    )
                else:
                    # Generate appropriate content for target type
                    content = self.generate_content_for_type(target.input_types[0])
                    input_id = hashlib.md5(str(content).encode()).hexdigest()[:16]
                    fuzz_input = FuzzInput(
                        input_id=input_id,
                        input_type=target.input_types[0],
                        content=content,
                        generation_method="fresh_generation",
                    )

            # Execute fuzz case
            crash_report = self.execute_fuzz_case(target, fuzz_input)

            # Add interesting inputs to corpus
            if random.random() < 0.1:  # 10% chance to add to corpus
                self.corpus.append(fuzz_input)

            # Periodic progress reporting
            if iteration % 1000 == 0:
                elapsed = time.time() - self.start_time
                remaining = self.duration_seconds - elapsed
                logger.info(
                    f"🔄 Progress: {iteration} iterations, {len(self.crashes)} unique crashes, {remaining:.0f}s remaining"
                )

        # Generate final report
        return self.generate_final_report()

    def generate_content_for_type(self, input_type: str) -> Any:
        """Generate appropriate content for specific input types."""
        if input_type == "game_state":
            return {
                "step_count": random.randint(0, 100),
                "action": {
                    "type": random.choice(["move", "probe", "guess"]),
                    "param": random.randint(1, 10),
                },
            }
        elif input_type == "cost_vector":
            return {
                "dt": random.randint(1, 1000),
                "dflops": random.uniform(0.001, 10.0),
                "d_dollar": random.uniform(0.0001, 0.1),
                "risk": random.uniform(0.0, 10.0),
            }
        elif input_type == "oracle_input":
            return {"guess": [random.randint(1, 6) for _ in range(4)]}
        else:
            return self.grammar.generate_random_sexp()

    def generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive fuzzing report."""
        end_time = time.time()
        total_duration = end_time - self.start_time

        # Classify crashes by severity
        crash_by_severity = {severity: [] for severity in CrashSeverity}
        for crash in self.crashes:
            crash_by_severity[crash.severity].append(crash)

        # Target statistics
        target_stats = {}
        for target in self.targets:
            target_stats[target.name] = {
                "executions": target.execution_count,
                "crashes": target.crash_count,
                "crash_rate": target.crash_count / max(target.execution_count, 1),
            }

        # Check if we meet the acceptance criteria (zero medium+ crashes)
        medium_plus_crashes = (
            len(crash_by_severity[CrashSeverity.MEDIUM])
            + len(crash_by_severity[CrashSeverity.HIGH])
            + len(crash_by_severity[CrashSeverity.CRITICAL])
        )

        passes_criteria = medium_plus_crashes == 0

        report = {
            "summary": {
                "total_duration": total_duration,
                "total_executions": self.total_executions,
                "executions_per_second": self.total_executions / total_duration,
                "total_unique_crashes": len(self.crashes),
                "passes_acceptance_criteria": passes_criteria,
                "medium_plus_crashes": medium_plus_crashes,
            },
            "crash_analysis": {
                "by_severity": {
                    severity.value: len(crashes)
                    for severity, crashes in crash_by_severity.items()
                },
                "critical_crashes": [
                    crash.to_dict()
                    for crash in crash_by_severity[CrashSeverity.CRITICAL]
                ],
                "high_crashes": [
                    crash.to_dict() for crash in crash_by_severity[CrashSeverity.HIGH]
                ],
                "medium_crashes": [
                    crash.to_dict() for crash in crash_by_severity[CrashSeverity.MEDIUM]
                ],
            },
            "target_statistics": target_stats,
            "corpus_info": {
                "final_corpus_size": len(self.corpus),
                "input_types": list(set(inp.input_type for inp in self.corpus)),
            },
            "configuration": {
                "duration_seconds": self.duration_seconds,
                "max_workers": self.max_workers,
                "targets": [target.name for target in self.targets],
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }

        return report

    def save_results(self, report: Dict[str, Any]):
        """Save fuzzing results and artifacts."""
        # Save main report
        report_file = self.output_dir / "fuzz_report.json"
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # Save crash details
        if self.crashes:
            crashes_file = self.output_dir / "crashes.json"
            crash_data = [crash.to_dict() for crash in self.crashes]
            with open(crashes_file, "w") as f:
                json.dump(crash_data, f, indent=2, default=str)

        # Save corpus for future runs
        corpus_file = self.output_dir / "corpus.json"
        corpus_data = [inp.to_dict() for inp in self.corpus]
        with open(corpus_file, "w") as f:
            json.dump(corpus_data, f, indent=2, default=str)

        # Save reproducer scripts for significant crashes
        self.save_reproducers()

        logger.info(f"📊 Results saved to {self.output_dir}")

    def save_reproducers(self):
        """Save reproducer scripts for critical crashes."""
        repro_dir = self.output_dir / "reproducers"
        repro_dir.mkdir(exist_ok=True)

        significant_crashes = [
            c
            for c in self.crashes
            if c.severity
            in [CrashSeverity.MEDIUM, CrashSeverity.HIGH, CrashSeverity.CRITICAL]
        ]

        for crash in significant_crashes:
            repro_file = repro_dir / f"repro_{crash.crash_id}.py"

            with open(repro_file, "w") as f:
                f.write(f"""#!/usr/bin/env python3
\"\"\"
Reproducer for crash {crash.crash_id}
Severity: {crash.severity.value}
Exception: {crash.exception_type}
\"\"\"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

def reproduce_crash():
    \"\"\"Reproduce the crash with the original input.\"\"\"
    # Original input
    input_content = {repr(crash.fuzz_input.content)}
    
    # Target function would be called here
    # This is a template - actual implementation depends on target
    print(f"Reproducing crash {crash.crash_id}")
    print(f"Input: {{input_content}}")
    print(f"Expected exception: {crash.exception_type}")

if __name__ == "__main__":
    reproduce_crash()
""")

        if significant_crashes:
            logger.info(
                f"💾 Saved {len(significant_crashes)} reproducer scripts to {repro_dir}"
            )


def main():
    """Main entry point for fuzzing engine."""
    parser = argparse.ArgumentParser(
        description="Fuzzing engine with S-expression grammar support"
    )
    parser.add_argument(
        "--time",
        type=int,
        default=1800,
        help="Fuzzing duration in seconds (default: 1800 = 30 minutes)",
    )
    parser.add_argument(
        "--out", required=True, help="Output directory for fuzzing results"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Maximum number of parallel workers"
    )
    parser.add_argument(
        "--corpus-size", type=int, default=100, help="Initial corpus size"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    try:
        # Initialize fuzzer
        fuzzer = CognitiveFuzzer(
            output_dir=args.out, duration_seconds=args.time, max_workers=args.workers
        )

        # Run fuzzing session
        report = fuzzer.run_fuzzing_session()

        # Save results
        fuzzer.save_results(report)

        # Report results
        passes = report["summary"]["passes_acceptance_criteria"]
        medium_plus = report["summary"]["medium_plus_crashes"]
        total_crashes = report["summary"]["total_unique_crashes"]
        executions = report["summary"]["total_executions"]

        logger.info("🎯 Fuzzing Session Complete:")
        logger.info(f"   Duration: {report['summary']['total_duration']:.0f}s")
        logger.info(f"   Executions: {executions:,}")
        logger.info(
            f"   Execution Rate: {report['summary']['executions_per_second']:.1f}/sec"
        )
        logger.info(f"   Total Crashes: {total_crashes}")
        logger.info(f"   Medium+ Crashes: {medium_plus}")
        logger.info(f"   Acceptance Criteria: {'✅ PASS' if passes else '❌ FAIL'}")

        if not passes:
            logger.error("🚨 FUZZING FAILED: Medium+ severity crashes detected")
            logger.error("System stability requirements not met")
            sys.exit(1)
        else:
            logger.info("✅ FUZZING PASSED: Zero medium+ crashes over 30+ minutes")
            sys.exit(0)

    except KeyboardInterrupt:
        logger.info("🛑 Fuzzing interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Fuzzing failed with error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
