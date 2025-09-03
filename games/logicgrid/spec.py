"""
Logic Grid/Zebra Puzzle Game Specification
Constrained S-Expression Agent System

This game implements logic grid puzzles (like the famous Zebra puzzle).
Players must deduce assignments through logical constraints.
State representation uses S-expressions only.
Supports collapse/expand/query operations for cognitive gameplay.
"""

import random
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from simulator.cost_ledger import CostVector
import hashlib
import json


@dataclass
class LogicGridState:
    """State representation for Logic Grid puzzle in S-expression format."""

    categories: Dict[str, List[str]]  # Category -> values
    constraints: List[str]  # List of constraint clauses
    assignments: Dict[str, Dict[str, str]] = field(
        default_factory=dict
    )  # Category -> value -> assignment
    eliminated: Set[Tuple[str, str, str, str]] = field(
        default_factory=set
    )  # (cat1, val1, cat2, val2) eliminations
    solved: bool = False
    contradictions: List[str] = field(default_factory=list)

    def to_sexp(self) -> str:
        """Convert state to S-expression format."""
        # Categories
        cats_sexp = []
        for cat, values in self.categories.items():
            vals_str = " ".join(values)
            cats_sexp.append(f"({cat} ({vals_str}))")

        # Constraints
        constraints_sexp = " ".join(
            f"(clause {constraint})" for constraint in self.constraints
        )

        # Assignments
        assigns_sexp = []
        for cat, assignments in self.assignments.items():
            for val, assignment in assignments.items():
                assigns_sexp.append(f"(assign {cat} {val} {assignment})")

        # Eliminations
        elims_sexp = []
        for cat1, val1, cat2, val2 in self.eliminated:
            elims_sexp.append(f"(eliminate {cat1} {val1} {cat2} {val2})")

        return f"""(state
  (game logic-grid)
  (categories ({" ".join(cats_sexp)}))
  (constraints ({constraints_sexp}))
  (assignments ({" ".join(assigns_sexp)}))
  (eliminations ({" ".join(elims_sexp)}))
  (solved {str(self.solved).lower()})
  (contradictions ({" ".join(self.contradictions)})))"""

    def get_state_hash(self) -> str:
        """Generate hash of current state for caching."""
        state_data = {
            "assignments": self.assignments,
            "eliminated": sorted(list(self.eliminated)),
            "solved": self.solved,
        }
        state_str = json.dumps(state_data, sort_keys=True)
        return hashlib.sha256(state_str.encode()).hexdigest()


class LogicGridGame:
    """
    Logic Grid puzzle game implementation.

    Classic constraint satisfaction problem where players deduce
    assignments between categories through logical reasoning.

    Cognitive operations:
    - collapse: Summarize possible assignments
    - expand: Generate specific deduction steps
    - create-index: Index constraints by type
    - query: Find assignments matching criteria
    """

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)

    def create_zebra_puzzle(self) -> LogicGridState:
        """Create the classic Zebra puzzle."""
        categories = {
            "house": ["1", "2", "3", "4", "5"],
            "color": ["red", "green", "ivory", "yellow", "blue"],
            "nationality": ["english", "spanish", "ukrainian", "norwegian", "japanese"],
            "drink": ["coffee", "tea", "milk", "orange", "water"],
            "smoke": [
                "oldgold",
                "kools",
                "chesterfields",
                "luckystrike",
                "parliaments",
            ],
            "pet": ["dog", "snails", "fox", "horse", "zebra"],
        }

        constraints = [
            "english lives red",
            "spanish owns dog",
            "coffee drunk green",
            "ukrainian drinks tea",
            "green right ivory",
            "oldgold owns snails",
            "kools smoked yellow",
            "milk drunk house3",
            "norwegian lives house1",
            "chesterfields next fox",
            "kools next horse",
            "luckystrike drinks orange",
            "japanese smokes parliaments",
            "norwegian next blue",
        ]

        return LogicGridState(
            categories=categories,
            constraints=constraints,
            assignments={},
            eliminated=set(),
            solved=False,
            contradictions=[],
        )

    def create_simple_puzzle(self) -> LogicGridState:
        """Create a simpler 3x3 logic puzzle."""
        categories = {
            "person": ["alice", "bob", "carol"],
            "color": ["red", "blue", "green"],
            "pet": ["cat", "dog", "bird"],
        }

        constraints = [
            "alice not red",
            "bob owns dog",
            "carol not bird",
            "red person owns cat",
            "blue person not dog",
        ]

        return LogicGridState(
            categories=categories,
            constraints=constraints,
            assignments={},
            eliminated=set(),
            solved=False,
            contradictions=[],
        )

    def make_deduction(
        self,
        state: LogicGridState,
        deduction_type: str,
        cat1: str,
        val1: str,
        cat2: str,
        val2: str,
    ) -> Tuple[LogicGridState, CostVector]:
        """
        Make a logical deduction step.

        Args:
            state: Current puzzle state
            deduction_type: "assign" or "eliminate"
            cat1, val1: First category and value
            cat2, val2: Second category and value

        Returns:
            (new_state, cost_of_deduction)
        """
        new_assignments = state.assignments.copy()
        new_eliminated = state.eliminated.copy()
        new_contradictions = state.contradictions.copy()

        if deduction_type == "assign":
            # Make positive assignment
            if cat1 not in new_assignments:
                new_assignments[cat1] = {}
            new_assignments[cat1][val1] = f"{cat2}:{val2}"

            # Also assign reverse
            if cat2 not in new_assignments:
                new_assignments[cat2] = {}
            new_assignments[cat2][val2] = f"{cat1}:{val1}"

            # Check for contradictions
            if self._creates_contradiction(new_assignments, state.constraints):
                new_contradictions.append(f"assign {cat1} {val1} {cat2} {val2}")

        elif deduction_type == "eliminate":
            # Add elimination
            new_eliminated.add((cat1, val1, cat2, val2))
            new_eliminated.add((cat2, val2, cat1, val1))  # Symmetric

        # Check if puzzle is solved
        solved = self._is_solved(new_assignments, state.categories)

        new_state = LogicGridState(
            categories=state.categories,
            constraints=state.constraints,
            assignments=new_assignments,
            eliminated=new_eliminated,
            solved=solved,
            contradictions=new_contradictions,
        )

        # Cost based on complexity of deduction
        base_cost = 200.0  # 200ms for logical reasoning
        complexity_multiplier = (
            len(state.constraints) / 10.0
        )  # More constraints = harder

        cost = CostVector(
            dt=base_cost * complexity_multiplier,
            dflops=0.01,  # Light computation
            d_dollar=0.002,  # Reasoning cost
            risk=0.1 if new_contradictions else 0.0,  # Risk for contradictions
        )

        return new_state, cost

    def _creates_contradiction(
        self, assignments: Dict[str, Dict[str, str]], constraints: List[str]
    ) -> bool:
        """Check if assignments violate any constraints."""
        # Simplified contradiction checking
        # In full implementation, would parse and evaluate all constraint types

        # Check for multiple assignments to same value
        for cat, assigns in assignments.items():
            values = list(assigns.values())
            if len(values) != len(set(values)):  # Duplicate values
                return True

        return False

    def _is_solved(
        self, assignments: Dict[str, Dict[str, str]], categories: Dict[str, List[str]]
    ) -> bool:
        """Check if puzzle is completely solved."""
        # All values in all categories must be assigned
        for cat, values in categories.items():
            if cat not in assignments:
                return False
            if len(assignments[cat]) != len(values):
                return False

        return True

    def get_possible_assignments(
        self, state: LogicGridState
    ) -> Dict[str, List[Tuple[str, str]]]:
        """Get all possible assignments consistent with current state."""
        possible = {}

        for cat1, values1 in state.categories.items():
            possible[cat1] = []

            for val1 in values1:
                # Skip if already assigned
                if cat1 in state.assignments and val1 in state.assignments[cat1]:
                    continue

                # Find possible assignments to other categories
                for cat2, values2 in state.categories.items():
                    if cat2 == cat1:
                        continue

                    for val2 in values2:
                        # Skip if eliminated
                        if (cat1, val1, cat2, val2) in state.eliminated:
                            continue

                        # Skip if already assigned
                        if (
                            cat2 in state.assignments
                            and val2 in state.assignments[cat2]
                        ):
                            continue

                        # Check if assignment is consistent with constraints
                        if self._is_consistent_assignment(
                            cat1, val1, cat2, val2, state
                        ):
                            possible[cat1].append((val2, cat2))

        return possible

    def _is_consistent_assignment(
        self, cat1: str, val1: str, cat2: str, val2: str, state: LogicGridState
    ) -> bool:
        """Check if an assignment is consistent with constraints."""
        # Simplified consistency checking
        # Real implementation would parse constraint language

        assignment_str = (
            f"{val1} {cat2.replace('nationality', '').replace('person', '')} {val2}"
        )

        for constraint in state.constraints:
            # Very basic constraint matching - would need proper parser
            if "not" in constraint and assignment_str in constraint:
                return False

        return True

    def suggest_next_deduction(
        self, state: LogicGridState, strategy: str = "constraint_propagation"
    ) -> Optional[Tuple[str, str, str, str, str]]:
        """Suggest next logical deduction step."""
        if strategy == "constraint_propagation":
            return self._constraint_propagation_step(state)
        elif strategy == "elimination":
            return self._elimination_step(state)
        elif strategy == "forced_assignment":
            return self._forced_assignment_step(state)
        else:
            return None

    def _constraint_propagation_step(
        self, state: LogicGridState
    ) -> Optional[Tuple[str, str, str, str, str]]:
        """Find deduction using constraint propagation."""
        # Look for direct constraint matches
        for constraint in state.constraints:
            if (
                "lives" in constraint
                or "owns" in constraint
                or "drinks" in constraint
                or "smokes" in constraint
            ):
                parts = constraint.split()
                if len(parts) >= 3:
                    val1, relation, val2 = parts[0], parts[1], parts[2]

                    # Find categories for these values
                    cat1 = self._find_category(val1, state.categories)
                    cat2 = self._find_category(val2, state.categories)

                    if cat1 and cat2:
                        # Check if this assignment is already made or eliminated
                        if not self._is_already_processed(
                            cat1, val1, cat2, val2, state
                        ):
                            return ("assign", cat1, val1, cat2, val2)

        return None

    def _elimination_step(
        self, state: LogicGridState
    ) -> Optional[Tuple[str, str, str, str, str]]:
        """Find elimination step."""
        # Look for negative constraints
        for constraint in state.constraints:
            if "not" in constraint:
                parts = constraint.replace("not", "").split()
                if len(parts) >= 2:
                    val1, val2 = parts[0].strip(), parts[1].strip()

                    cat1 = self._find_category(val1, state.categories)
                    cat2 = self._find_category(val2, state.categories)

                    if cat1 and cat2:
                        if (cat1, val1, cat2, val2) not in state.eliminated:
                            return ("eliminate", cat1, val1, cat2, val2)

        return None

    def _forced_assignment_step(
        self, state: LogicGridState
    ) -> Optional[Tuple[str, str, str, str, str]]:
        """Find forced assignment (only one possibility left)."""
        possible = self.get_possible_assignments(state)

        for cat, assignments in possible.items():
            for val in state.categories[cat]:
                if cat in state.assignments and val in state.assignments[cat]:
                    continue

                # Count possibilities for this value
                possible_assignments = [(v, c) for v, c in assignments if c != cat]
                if len(possible_assignments) == 1:
                    val2, cat2 = possible_assignments[0]
                    return ("assign", cat, val, cat2, val2)

        return None

    def _find_category(
        self, value: str, categories: Dict[str, List[str]]
    ) -> Optional[str]:
        """Find which category a value belongs to."""
        for cat, values in categories.items():
            if value in values:
                return cat
        return None

    def _is_already_processed(
        self, cat1: str, val1: str, cat2: str, val2: str, state: LogicGridState
    ) -> bool:
        """Check if assignment/elimination already processed."""
        # Check assignments
        if (
            cat1 in state.assignments
            and val1 in state.assignments[cat1]
            and state.assignments[cat1][val1] == f"{cat2}:{val2}"
        ):
            return True

        # Check eliminations
        if (cat1, val1, cat2, val2) in state.eliminated:
            return True

        return False


def parse_deduction_from_sexp(sexp_str: str) -> Tuple[str, str, str, str, str]:
    """Parse a deduction from S-expression format."""
    # "(deduction assign person alice color blue)" -> ("assign", "person", "alice", "color", "blue")
    sexp_str = sexp_str.strip()
    if sexp_str.startswith("(deduction ") and sexp_str.endswith(")"):
        content = sexp_str[12:-1]  # Remove "(deduction " and ")"
        parts = content.split()
        if len(parts) == 5:
            return tuple(parts)

    raise ValueError(f"Invalid deduction S-expression: {sexp_str}")


if __name__ == "__main__":
    # Test the Logic Grid game
    game = LogicGridGame(seed=42)

    # Create simple puzzle
    initial_state = game.create_simple_puzzle()

    print("Initial state S-expression:")
    print(initial_state.to_sexp())
    print()

    print("Categories and constraints:")
    for cat, values in initial_state.categories.items():
        print(f"  {cat}: {values}")
    print("Constraints:")
    for constraint in initial_state.constraints:
        print(f"  {constraint}")
    print()

    # Make some test deductions
    current_state = initial_state

    # Test constraint propagation
    for i in range(3):
        suggestion = game.suggest_next_deduction(
            current_state, "constraint_propagation"
        )
        if suggestion:
            deduction_type, cat1, val1, cat2, val2 = suggestion
            print(
                f"Making deduction {i + 1}: {deduction_type} {cat1}:{val1} with {cat2}:{val2}"
            )

            new_state, cost = game.make_deduction(
                current_state, deduction_type, cat1, val1, cat2, val2
            )
            print(f"Cost: {cost}")
            print(f"Solved: {new_state.solved}")

            if new_state.contradictions:
                print(f"Contradictions: {new_state.contradictions}")

            print()
            current_state = new_state
        else:
            print(f"No more deductions found at step {i + 1}")
            break

    print("Final state S-expression:")
    print(current_state.to_sexp())
