"""Crafting Golden Snapshot Generator"""

import os
import json
from games.crafting.spec import CraftingGame


def generate_golden_snapshots(seeds, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    golden_data = {"metadata": {"game": "crafting", "seeds": seeds}, "snapshots": {}}

    for seed in seeds:
        game = CraftingGame(seed=seed)
        state = game.create_initial_state({"iron_sword": 1, "advanced_tool": 1})
        golden_data["snapshots"][str(seed)] = {
            "seed": seed,
            "initial_state": state.to_sexp(),
        }

    with open(os.path.join(output_dir, "crafting_golden.json"), "w") as f:
        json.dump(golden_data, f, indent=2)
    return golden_data


if __name__ == "__main__":
    generate_golden_snapshots([111, 222, 333], "artifacts/golden/crafting/")
