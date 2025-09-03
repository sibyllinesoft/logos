"""
Mastermind Game Golden Snapshot Generator
Constrained S-Expression Agent System

Generates deterministic test cases and golden snapshots with fixed seeds.
Used for regression testing and validation.
"""

import os
import json
import random
import hashlib
from typing import Dict, List, Any
from games.mastermind.spec import MastermindGame
from games.mastermind.oracle import MastermindOracle, MastermindBaseline


def generate_golden_snapshots(seeds: List[int], output_dir: str) -> Dict[str, Any]:
    """
    Generate golden snapshots for specified seeds.

    Args:
        seeds: List of random seeds for deterministic generation
        output_dir: Directory to save golden snapshots

    Returns:
        Dictionary containing all generated data and metadata
    """
    os.makedirs(output_dir, exist_ok=True)

    golden_data = {
        "metadata": {
            "generation_timestamp": None,
            "seeds": seeds,
            "game": "mastermind",
            "version": "1.0",
        },
        "snapshots": {},
    }

    game = MastermindGame(code_length=4, max_guesses=6, color_count=6)
    oracle = MastermindOracle(game)
    baseline = MastermindBaseline(game)

    for seed in seeds:
        print(f"Generating golden snapshot for seed {seed}...")
        snapshot = generate_single_snapshot(seed, game, oracle, baseline)
        golden_data["snapshots"][str(seed)] = snapshot

        # Save individual snapshot file
        snapshot_file = os.path.join(output_dir, f"mastermind_seed_{seed}.json")
        with open(snapshot_file, "w") as f:
            json.dump(snapshot, f, indent=2)

    # Save combined golden file
    golden_file = os.path.join(output_dir, "mastermind_golden.json")
    with open(golden_file, "w") as f:
        json.dump(golden_data, f, indent=2)

    # Generate hash for content verification
    content_hash = hashlib.sha256(
        json.dumps(golden_data, sort_keys=True).encode()
    ).hexdigest()
    golden_data["metadata"]["content_hash"] = content_hash

    # Save final version with hash
    with open(golden_file, "w") as f:
        json.dump(golden_data, f, indent=2)

    return golden_data


def generate_single_snapshot(
    seed: int,
    game: MastermindGame,
    oracle: MastermindOracle,
    baseline: MastermindBaseline,
) -> Dict[str, Any]:
    """Generate a single golden snapshot for a given seed."""
    random.seed(seed)

    # Generate test cases
    secret_codes = []
    for _ in range(5):  # Generate 5 different secret codes
        secret_codes.append(game.generate_secret())

    snapshot = {
        "seed": seed,
        "secret_codes": secret_codes,
        "test_cases": [],
        "oracle_tests": [],
        "baseline_performance": {},
        "properties": {},
    }

    # Generate test cases for each secret
    for i, secret in enumerate(secret_codes):
        test_case = generate_test_case(secret, game, oracle)
        test_case["case_id"] = f"seed_{seed}_case_{i}"
        snapshot["test_cases"].append(test_case)

    # Generate oracle test cases
    snapshot["oracle_tests"] = generate_oracle_tests(game, oracle, secret_codes[0])

    # Evaluate baseline strategies
    random.seed(seed)  # Reset seed for consistent baseline evaluation
    for strategy in ["random", "minimax", "entropy"]:
        performance = baseline.evaluate_strategy(strategy, num_games=20)
        snapshot["baseline_performance"][strategy] = performance

    # Generate property tests
    snapshot["properties"] = generate_property_tests(game, secret_codes[0])

    return snapshot


def generate_test_case(
    secret: List[str], game: MastermindGame, oracle: MastermindOracle
) -> Dict[str, Any]:
    """Generate a single test case with complete game playthrough."""
    initial_state = game.create_initial_state(secret)

    test_case = {
        "secret_code": secret,
        "initial_state_sexp": initial_state.to_sexp(),
        "game_trace": [],
        "final_state": {},
        "metrics": {},
    }

    current_state = initial_state
    guess_number = 0

    # Play game using minimax strategy until completion
    while not current_state.game_over and guess_number < 10:  # Safety limit
        # Get optimal guess from oracle
        context = {
            "state": {
                "secret_code": current_state.secret_code,
                "guesses": current_state.guesses,
                "feedback": current_state.feedback,
                "game_over": current_state.game_over,
                "won": current_state.won,
            }
        }

        optimal_query = "(optimal-guess (state ...))"
        likelihood, cost = oracle.query(optimal_query, context)
        optimal_guess = likelihood.parameters["result"]["optimal_guess"]

        # Make the guess
        new_state, guess_cost = game.make_guess(current_state, optimal_guess)

        # Record trace
        trace_entry = {
            "guess_number": guess_number + 1,
            "guess": optimal_guess,
            "feedback": new_state.feedback[-1],
            "state_before": current_state.to_sexp(),
            "state_after": new_state.to_sexp(),
            "oracle_cost": cost.to_dict(),
            "guess_cost": guess_cost.to_dict(),
            "remaining_solutions": len(game.get_possible_solutions(current_state)),
        }

        test_case["game_trace"].append(trace_entry)
        current_state = new_state
        guess_number += 1

    # Final metrics
    test_case["final_state"] = {
        "game_over": current_state.game_over,
        "won": current_state.won,
        "total_guesses": len(current_state.guesses),
        "final_state_sexp": current_state.to_sexp(),
    }

    test_case["metrics"] = {
        "guesses_to_solve": len(current_state.guesses),
        "success": current_state.won,
        "efficiency": len(current_state.guesses) / current_state.max_guesses,
        "total_oracle_cost": sum(
            entry["oracle_cost"]["dt"] for entry in test_case["game_trace"]
        ),
        "total_guess_cost": sum(
            entry["guess_cost"]["dt"] for entry in test_case["game_trace"]
        ),
    }

    return test_case


def generate_oracle_tests(
    game: MastermindGame, oracle: MastermindOracle, secret: List[str]
) -> List[Dict[str, Any]]:
    """Generate test cases for oracle functionality."""
    oracle_tests = []

    # Test feedback calculation
    test_guesses = [
        ["R", "R", "R", "R"],  # All same color
        ["R", "G", "B", "Y"],  # All different colors (might be secret)
        ["Y", "B", "G", "R"],  # Reverse of potential secret
        ["O", "P", "R", "G"],  # Mix of valid colors
    ]

    for i, guess in enumerate(test_guesses):
        context = {"state": {"secret_code": secret, "guesses": [], "feedback": []}}

        feedback_query = f"(feedback-for (guess {' '.join(guess)}) (state ...))"
        likelihood, cost = oracle.query(feedback_query, context)

        oracle_tests.append(
            {
                "test_id": f"feedback_test_{i}",
                "query": feedback_query,
                "guess": guess,
                "secret": secret,
                "expected_feedback": likelihood.parameters["result"]["feedback"],
                "black_pegs": likelihood.parameters["result"]["black_pegs"],
                "white_pegs": likelihood.parameters["result"]["white_pegs"],
                "is_exact_match": likelihood.parameters["result"]["exact_match"],
                "oracle_cost": cost.to_dict(),
                "confidence": likelihood.confidence,
            }
        )

    # Test solution counting
    for num_guesses in [0, 1, 2]:
        test_state = game.create_initial_state(secret)

        # Make some guesses to reduce solution space
        for j in range(num_guesses):
            if j < len(test_guesses):
                test_state, _ = game.make_guess(test_state, test_guesses[j])

        context = {
            "state": {
                "secret_code": test_state.secret_code,
                "guesses": test_state.guesses,
                "feedback": test_state.feedback,
            }
        }

        count_query = "(solution-count (state ...))"
        likelihood, cost = oracle.query(count_query, context)

        oracle_tests.append(
            {
                "test_id": f"solution_count_{num_guesses}_guesses",
                "query": count_query,
                "state": {
                    "guesses": test_state.guesses,
                    "feedback": test_state.feedback,
                },
                "solution_count": likelihood.parameters["result"]["solution_count"],
                "solutions_sample": likelihood.parameters["result"]["solutions_sample"],
                "oracle_cost": cost.to_dict(),
                "confidence": likelihood.confidence,
            }
        )

    return oracle_tests


def generate_property_tests(game: MastermindGame, secret: List[str]) -> Dict[str, Any]:
    """Generate metamorphic property tests."""
    properties = {}

    # Property 1: Feedback symmetry
    # feedback(A, B) should relate to feedback(B, A) in a specific way
    test_pairs = [
        (["R", "G", "B", "Y"], ["R", "G", "B", "Y"]),  # Identical
        (["R", "G", "B", "Y"], ["Y", "B", "G", "R"]),  # Reversed
        (["R", "R", "R", "R"], ["G", "G", "G", "G"]),  # Different uniform
    ]

    symmetry_tests = []
    for guess1, guess2 in test_pairs:
        feedback1 = game._calculate_feedback(guess1, guess2)
        feedback2 = game._calculate_feedback(guess2, guess1)

        symmetry_tests.append(
            {
                "guess1": guess1,
                "guess2": guess2,
                "feedback1": feedback1,
                "feedback2": feedback2,
                "symmetric": feedback1 == feedback2,
            }
        )

    properties["feedback_symmetry"] = symmetry_tests

    # Property 2: Monotonic solution space reduction
    # Each guess should reduce or maintain the solution space size
    state = game.create_initial_state(secret)
    initial_solutions = len(game.get_possible_solutions(state))

    reduction_trace = [
        {
            "step": 0,
            "solutions_count": initial_solutions,
            "guess": None,
            "feedback": None,
        }
    ]

    for i, guess in enumerate([["R", "R", "R", "R"], ["R", "G", "B", "Y"]]):
        state, _ = game.make_guess(state, guess)
        new_count = len(game.get_possible_solutions(state))

        reduction_trace.append(
            {
                "step": i + 1,
                "solutions_count": new_count,
                "guess": guess,
                "feedback": state.feedback[-1],
                "reduction": initial_solutions - new_count >= 0,
            }
        )

        initial_solutions = new_count

    properties["solution_space_monotonic"] = reduction_trace

    # Property 3: Feedback consistency
    # Same guess against same secret should always give same feedback
    consistency_tests = []
    test_guess = ["R", "G", "B", "Y"]

    for _ in range(5):  # Test multiple times
        feedback = game._calculate_feedback(secret, test_guess)
        consistency_tests.append(
            {"guess": test_guess, "secret": secret, "feedback": feedback}
        )

    # All should be identical
    all_feedbacks = [test["feedback"] for test in consistency_tests]
    properties["feedback_consistency"] = {
        "tests": consistency_tests,
        "all_identical": all(fb == all_feedbacks[0] for fb in all_feedbacks),
    }

    return properties


def verify_golden_snapshots(golden_file: str) -> bool:
    """Verify integrity of golden snapshots."""
    with open(golden_file, "r") as f:
        data = json.load(f)

    # Verify hash
    stored_hash = data["metadata"]["content_hash"]
    data_copy = data.copy()
    del data_copy["metadata"]["content_hash"]

    computed_hash = hashlib.sha256(
        json.dumps(data_copy, sort_keys=True).encode()
    ).hexdigest()

    if stored_hash != computed_hash:
        print(f"Hash mismatch! Stored: {stored_hash}, Computed: {computed_hash}")
        return False

    # Verify structure
    required_keys = ["metadata", "snapshots"]
    if not all(key in data for key in required_keys):
        print("Missing required keys in golden data")
        return False

    # Verify each snapshot
    for seed, snapshot in data["snapshots"].items():
        if not verify_single_snapshot(snapshot):
            print(f"Snapshot verification failed for seed {seed}")
            return False

    print("Golden snapshot verification passed!")
    return True


def verify_single_snapshot(snapshot: Dict[str, Any]) -> bool:
    """Verify a single snapshot for consistency."""
    required_keys = [
        "seed",
        "secret_codes",
        "test_cases",
        "oracle_tests",
        "baseline_performance",
        "properties",
    ]

    if not all(key in snapshot for key in required_keys):
        return False

    # Verify test cases have required structure
    for test_case in snapshot["test_cases"]:
        if not all(
            key in test_case
            for key in ["secret_code", "game_trace", "final_state", "metrics"]
        ):
            return False

    # Verify properties
    properties = snapshot["properties"]
    if "feedback_consistency" in properties:
        if not properties["feedback_consistency"]["all_identical"]:
            return False

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Mastermind golden snapshots")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[111, 222, 333],
        help="Random seeds for generation",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/golden/mastermind/",
        help="Output directory for golden snapshots",
    )
    parser.add_argument("--verify", type=str, help="Verify existing golden file")

    args = parser.parse_args()

    if args.verify:
        success = verify_golden_snapshots(args.verify)
        exit(0 if success else 1)
    else:
        print(f"Generating golden snapshots with seeds: {args.seeds}")
        golden_data = generate_golden_snapshots(args.seeds, args.out)
        print(f"Generated {len(golden_data['snapshots'])} snapshots in {args.out}")

        # Verify what we just generated
        golden_file = os.path.join(args.out, "mastermind_golden.json")
        if verify_golden_snapshots(golden_file):
            print("Generation and verification successful!")
        else:
            print("Generation completed but verification failed!")
            exit(1)
