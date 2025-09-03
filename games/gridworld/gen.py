"""Gridworld Golden Snapshot Generator"""

import os
import json
from games.gridworld.spec import GridworldGame


def generate_golden_snapshots(seeds, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    golden_data = {"metadata": {"game": "gridworld", "seeds": seeds}, "snapshots": {}}

    for seed in seeds:
        game = GridworldGame(seed=seed)
        state = game.create_initial_state()
        golden_data["snapshots"][str(seed)] = {
            "seed": seed,
            "initial_state": state.to_sexp(),
        }

    with open(os.path.join(output_dir, "gridworld_golden.json"), "w") as f:
        json.dump(golden_data, f, indent=2)
    return golden_data


if __name__ == "__main__":
    generate_golden_snapshots([111, 222, 333], "artifacts/golden/gridworld/")
