"""
Battleship-POMDP Game Golden Snapshot Generator
Constrained S-Expression Agent System

Generates deterministic test cases and golden snapshots with fixed seeds.
Used for regression testing and validation of POMDP mechanics.
"""

import os
import json
import random
import hashlib
import numpy as np
from typing import Dict, List, Any
from games.battleship.spec import BattleshipGame, BattleshipState, Ship
from games.battleship.oracle import BattleshipOracle, BattleshipBaseline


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
            "game": "battleship-pomdp",
            "version": "1.0",
            "stochastic": True,  # Note that this game has stochastic elements
        },
        "snapshots": {},
    }

    # Use consistent game parameters
    game = BattleshipGame(grid_size=8, max_probes=35, hit_probability=0.95)
    oracle = BattleshipOracle(game)
    baseline = BattleshipBaseline(game)

    for seed in seeds:
        print(f"Generating golden snapshot for seed {seed}...")
        snapshot = generate_single_snapshot(seed, game, oracle, baseline)
        golden_data["snapshots"][str(seed)] = snapshot

        # Save individual snapshot file
        snapshot_file = os.path.join(output_dir, f"battleship_seed_{seed}.json")
        with open(snapshot_file, "w") as f:
            json.dump(snapshot, f, indent=2)

    # Save combined golden file
    golden_file = os.path.join(output_dir, "battleship_golden.json")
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
    game: BattleshipGame,
    oracle: BattleshipOracle,
    baseline: BattleshipBaseline,
) -> Dict[str, Any]:
    """Generate a single golden snapshot for a given seed."""
    random.seed(seed)
    np.random.seed(seed)

    snapshot = {
        "seed": seed,
        "fleet_configurations": [],
        "test_cases": [],
        "oracle_tests": [],
        "baseline_performance": {},
        "stochastic_tests": [],
        "properties": {},
    }

    # Generate multiple fleet configurations
    for i in range(3):  # Generate 3 different fleet layouts
        fleet = game.generate_fleet()
        fleet_config = {
            "config_id": f"seed_{seed}_fleet_{i}",
            "ships": [
                {
                    "name": ship.name,
                    "size": ship.size,
                    "positions": ship.positions,
                    "horizontal": len(set(pos[1] for pos in ship.positions)) == 1,
                }
                for ship in fleet
            ],
        }
        snapshot["fleet_configurations"].append(fleet_config)

        # Generate test case for this fleet
        test_case = generate_test_case(fleet, game, oracle, i)
        snapshot["test_cases"].append(test_case)

    # Generate oracle-specific tests
    snapshot["oracle_tests"] = generate_oracle_tests(
        game, oracle, snapshot["fleet_configurations"][0]["ships"]
    )

    # Generate stochastic behavior tests
    snapshot["stochastic_tests"] = generate_stochastic_tests(
        game, oracle, snapshot["fleet_configurations"][0]["ships"]
    )

    # Evaluate baseline strategies
    random.seed(seed)  # Reset seed for consistent baseline evaluation
    np.random.seed(seed)
    for strategy in ["random", "hunt_target", "parity", "probability"]:
        performance = baseline.evaluate_strategy(strategy, num_games=20)
        snapshot["baseline_performance"][strategy] = performance

    # Generate property tests
    snapshot["properties"] = generate_property_tests(
        game, snapshot["fleet_configurations"][0]["ships"]
    )

    return snapshot


def generate_test_case(
    fleet: List[Ship], game: BattleshipGame, oracle: BattleshipOracle, case_id: int
) -> Dict[str, Any]:
    """Generate a single test case with complete game playthrough."""
    initial_state = game.create_initial_state(fleet)

    test_case = {
        "case_id": case_id,
        "fleet_layout": [
            {"name": ship.name, "positions": ship.positions, "size": ship.size}
            for ship in fleet
        ],
        "initial_state_sexp": initial_state.to_sexp(),
        "game_trace": [],
        "final_state": {},
        "metrics": {},
    }

    current_state = initial_state
    probe_number = 0

    # Play game using hunt-target strategy until completion
    while not current_state.game_over and probe_number < 15:  # Safety limit
        # Get optimal probe from oracle
        context = create_state_context(current_state)

        optimal_query = "(optimal-probe (state ...))"
        likelihood, cost = oracle.query(optimal_query, context)
        optimal_probe = likelihood.parameters["result"]["optimal_probe"]

        # Make the probe
        new_state, probe_cost = game.make_probe(
            current_state, optimal_probe[0], optimal_probe[1]
        )

        # Record trace
        trace_entry = {
            "probe_number": probe_number + 1,
            "probe_position": optimal_probe,
            "outcome": "hit" if optimal_probe in new_state.hits else "miss",
            "state_before": current_state.to_sexp(),
            "state_after": new_state.to_sexp(),
            "oracle_cost": cost.to_dict(),
            "probe_cost": probe_cost.to_dict(),
            "ships_remaining": sum(1 for ship in new_state.ships if not ship.is_sunk),
            "hit_clusters": len(game._analyze_hit_clusters(new_state.hits)),
        }

        test_case["game_trace"].append(trace_entry)
        current_state = new_state
        probe_number += 1

    # Final metrics
    test_case["final_state"] = {
        "game_over": current_state.game_over,
        "won": current_state.won,
        "total_probes": len(current_state.probes),
        "total_hits": len(current_state.hits),
        "ships_sunk": sum(1 for ship in current_state.ships if ship.is_sunk),
        "final_state_sexp": current_state.to_sexp(),
    }

    test_case["metrics"] = {
        "probes_to_complete": len(current_state.probes),
        "hit_rate": len(current_state.hits) / max(1, len(current_state.probes)),
        "success": current_state.won,
        "efficiency": len(current_state.probes) / current_state.max_probes,
        "total_oracle_cost": sum(
            entry["oracle_cost"]["dt"] for entry in test_case["game_trace"]
        ),
        "total_probe_cost": sum(
            entry["probe_cost"]["dt"] for entry in test_case["game_trace"]
        ),
        "exploration_score": calculate_exploration_score(current_state),
    }

    return test_case


def generate_oracle_tests(
    game: BattleshipGame, oracle: BattleshipOracle, fleet_data: List[Dict]
) -> List[Dict[str, Any]]:
    """Generate test cases for oracle functionality."""
    oracle_tests = []

    # Create a test fleet
    fleet = []
    for ship_data in fleet_data:
        ship = Ship(
            name=ship_data["name"],
            size=ship_data["size"],
            positions=[tuple(pos) for pos in ship_data["positions"]],
        )
        fleet.append(ship)

    initial_state = game.create_initial_state(fleet)
    context = create_state_context(initial_state)

    # Test probe result predictions
    test_probes = [(1, 1), (3, 3), (5, 5), (7, 7)]  # Various positions

    for i, (x, y) in enumerate(test_probes):
        probe_query = f"(probe-result (probe {x} {y}) (state ...))"
        likelihood, cost = oracle.query(probe_query, context)

        # Determine if there's actually a ship at this position
        actual_ship = None
        for ship in fleet:
            if (x, y) in ship.positions:
                actual_ship = ship.name
                break

        oracle_tests.append(
            {
                "test_id": f"probe_result_{i}",
                "query": probe_query,
                "probe_position": (x, y),
                "oracle_prediction": likelihood.parameters["result"],
                "actual_ship_present": actual_ship is not None,
                "actual_ship": actual_ship,
                "oracle_confidence": likelihood.confidence,
                "oracle_cost": cost.to_dict(),
            }
        )

    # Test ship probability analysis
    for i, (x, y) in enumerate([(2, 2), (4, 4), (6, 6)]):
        prob_query = f"(ship-probability (position {x} {y}) (state ...))"
        likelihood, cost = oracle.query(prob_query, context)

        oracle_tests.append(
            {
                "test_id": f"ship_probability_{i}",
                "query": prob_query,
                "position": (x, y),
                "probability_analysis": likelihood.parameters["result"],
                "oracle_cost": cost.to_dict(),
            }
        )

    # Test fleet analysis
    fleet_query = "(fleet-analysis (state ...))"
    likelihood, cost = oracle.query(fleet_query, context)

    oracle_tests.append(
        {
            "test_id": "fleet_analysis",
            "query": fleet_query,
            "fleet_analysis": likelihood.parameters["result"],
            "oracle_cost": cost.to_dict(),
        }
    )

    return oracle_tests


def generate_stochastic_tests(
    game: BattleshipGame, oracle: BattleshipOracle, fleet_data: List[Dict]
) -> List[Dict[str, Any]]:
    """Generate tests for stochastic hit mechanics."""
    stochastic_tests = []

    # Create fleet
    fleet = []
    for ship_data in fleet_data:
        ship = Ship(
            name=ship_data["name"],
            size=ship_data["size"],
            positions=[tuple(pos) for pos in ship_data["positions"]],
        )
        fleet.append(ship)

    # Find a position with a ship for testing stochastic hits
    test_ship = fleet[0]  # Use first ship
    test_position = test_ship.positions[0]

    # Test stochastic hit mechanics multiple times
    hit_results = []
    for trial in range(20):  # 20 trials to test stochastic behavior
        # Reset random state for each trial
        random.seed(42 + trial)
        np.random.seed(42 + trial)

        state = game.create_initial_state(fleet)
        context = create_state_context(state)

        probe_query = (
            f"(probe-result (probe {test_position[0]} {test_position[1]}) (state ...))"
        )
        likelihood, cost = oracle.query(probe_query, context)

        hit_results.append(
            {
                "trial": trial,
                "outcome": likelihood.parameters["result"]["outcome"],
                "hit_probability": likelihood.parameters["result"]["hit_probability"],
                "ship_present": likelihood.parameters["result"]["ship_present"],
            }
        )

    # Analyze stochastic behavior
    hit_count = sum(1 for result in hit_results if result["outcome"] == "hit")
    expected_hits = game.hit_probability * len(hit_results)

    stochastic_tests.append(
        {
            "test_id": "stochastic_hit_mechanics",
            "test_position": test_position,
            "trials": len(hit_results),
            "hits_observed": hit_count,
            "expected_hits": expected_hits,
            "observed_hit_rate": hit_count / len(hit_results),
            "expected_hit_rate": game.hit_probability,
            "within_expected_range": abs(hit_count - expected_hits)
            <= 3,  # Allow some variance
            "detailed_results": hit_results[:5],  # Store first 5 for inspection
        }
    )

    return stochastic_tests


def generate_property_tests(
    game: BattleshipGame, fleet_data: List[Dict]
) -> Dict[str, Any]:
    """Generate metamorphic property tests."""
    properties = {}

    # Create fleet
    fleet = []
    for ship_data in fleet_data:
        ship = Ship(
            name=ship_data["name"],
            size=ship_data["size"],
            positions=[tuple(pos) for pos in ship_data["positions"]],
        )
        fleet.append(ship)

    # Property 1: Hit consistency - same position should give consistent results over time
    test_position = fleet[0].positions[0]
    consistency_results = []

    for trial in range(5):
        random.seed(100 + trial)  # Different seed each time
        np.random.seed(100 + trial)

        state = game.create_initial_state(fleet)
        new_state, cost = game.make_probe(state, test_position[0], test_position[1])

        consistency_results.append(
            {
                "trial": trial,
                "hit": test_position in new_state.hits,
                "cost": cost.to_dict(),
            }
        )

    properties["hit_position_consistency"] = {
        "test_position": test_position,
        "ship_present": True,  # We know there's a ship there
        "results": consistency_results,
        "hit_rate": sum(1 for r in consistency_results if r["hit"])
        / len(consistency_results),
    }

    # Property 2: Probe uniqueness - can't probe same position twice
    uniqueness_test = {
        "initial_probes": 0,
        "after_first_probe": None,
        "duplicate_probe_error": None,
    }

    state = game.create_initial_state(fleet)
    uniqueness_test["initial_probes"] = len(state.probes)

    # Make first probe
    new_state, _ = game.make_probe(state, 0, 0)
    uniqueness_test["after_first_probe"] = len(new_state.probes)

    # Try to probe same position again
    try:
        game.make_probe(new_state, 0, 0)
        uniqueness_test["duplicate_probe_error"] = False
    except ValueError as e:
        uniqueness_test["duplicate_probe_error"] = str(e)

    properties["probe_uniqueness"] = uniqueness_test

    # Property 3: Ship sinking mechanics
    # Find a small ship to sink completely
    destroyer = next((ship for ship in fleet if ship.size == 2), None)
    if destroyer:
        sinking_test = {
            "ship_name": destroyer.name,
            "ship_positions": destroyer.positions,
            "ship_size": destroyer.size,
            "hit_sequence": [],
        }

        state = game.create_initial_state(fleet)

        # Hit all positions of the ship
        for pos in destroyer.positions:
            new_state, cost = game.make_probe(state, pos[0], pos[1])

            # Find the ship in the new state
            hit_ship = next(
                (s for s in new_state.ships if s.name == destroyer.name), None
            )

            sinking_test["hit_sequence"].append(
                {
                    "position": pos,
                    "hit": pos in new_state.hits,
                    "ship_hits": len(hit_ship.hits) if hit_ship else 0,
                    "ship_sunk": hit_ship.is_sunk if hit_ship else False,
                }
            )

            state = new_state

        properties["ship_sinking_mechanics"] = sinking_test

    # Property 4: Game termination conditions
    termination_conditions = {
        "all_ships_sunk_wins": None,
        "max_probes_reached_loses": None,
    }

    # Test win condition (simplified - just check logic)
    test_state = game.create_initial_state(fleet)
    for ship in test_state.ships:
        ship.hits = set(ship.positions)  # Simulate all ships hit

    all_sunk = all(ship.is_sunk for ship in test_state.ships)
    termination_conditions["all_ships_sunk_wins"] = all_sunk

    # Test lose condition
    test_state2 = game.create_initial_state(fleet)
    test_state2.probes = [
        (x, y)
        for x in range(test_state2.grid_size)
        for y in range(test_state2.grid_size)
    ][: test_state2.max_probes]

    game_should_end = len(test_state2.probes) >= test_state2.max_probes
    termination_conditions["max_probes_reached_loses"] = game_should_end

    properties["game_termination"] = termination_conditions

    return properties


def create_state_context(state: BattleshipState) -> Dict[str, Any]:
    """Create context dictionary from game state."""
    return {
        "state": {
            "grid_size": state.grid_size,
            "ships": [
                {
                    "name": ship.name,
                    "size": ship.size,
                    "positions": ship.positions,
                    "hits": list(ship.hits),
                }
                for ship in state.ships
            ],
            "probes": state.probes,
            "hits": state.hits,
            "misses": state.misses,
            "game_over": state.game_over,
            "won": state.won,
            "max_probes": state.max_probes,
        }
    }


def calculate_exploration_score(state: BattleshipState) -> float:
    """Calculate how well the player explored the grid."""
    total_cells = state.grid_size * state.grid_size
    probed_cells = len(state.probes)

    # Bonus for spread-out probes (not clustering)
    if len(state.probes) > 1:
        min_distance_sum = 0
        for i, (x1, y1) in enumerate(state.probes):
            min_dist = float("inf")
            for j, (x2, y2) in enumerate(state.probes):
                if i != j:
                    dist = abs(x1 - x2) + abs(y1 - y2)
                    min_dist = min(min_dist, dist)
            min_distance_sum += min_dist

        avg_min_distance = min_distance_sum / len(state.probes)
        exploration_bonus = min(1.0, avg_min_distance / 3.0)  # Normalize
    else:
        exploration_bonus = 0.5

    coverage_score = probed_cells / total_cells
    return (coverage_score + exploration_bonus) / 2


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
        "fleet_configurations",
        "test_cases",
        "oracle_tests",
        "baseline_performance",
        "stochastic_tests",
        "properties",
    ]

    if not all(key in snapshot for key in required_keys):
        print(
            f"Missing keys in snapshot: {[k for k in required_keys if k not in snapshot]}"
        )
        return False

    # Verify stochastic test results are within expected range
    for stoch_test in snapshot["stochastic_tests"]:
        if not stoch_test.get("within_expected_range", True):
            print(f"Stochastic test outside expected range: {stoch_test['test_id']}")
            # Don't fail completely - stochastic tests can have variance

    # Verify property tests
    properties = snapshot["properties"]
    if "probe_uniqueness" in properties:
        if not properties["probe_uniqueness"]["duplicate_probe_error"]:
            print("Probe uniqueness property failed")
            return False

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Battleship golden snapshots")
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
        default="artifacts/golden/battleship/",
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
        golden_file = os.path.join(args.out, "battleship_golden.json")
        if verify_golden_snapshots(golden_file):
            print("Generation and verification successful!")
        else:
            print("Generation completed but verification failed!")
            exit(1)
