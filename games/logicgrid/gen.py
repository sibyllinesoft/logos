"""
Logic Grid/Zebra Puzzle Game Golden Snapshot Generator
"""

import os
import json
import hashlib
from typing import Dict, List, Any
from games.logicgrid.spec import LogicGridGame
from games.logicgrid.oracle import LogicGridOracle

def generate_golden_snapshots(seeds: List[int], output_dir: str) -> Dict[str, Any]:
    """Generate golden snapshots for Logic Grid puzzles."""
    os.makedirs(output_dir, exist_ok=True)
    
    golden_data = {
        "metadata": {"game": "logicgrid", "seeds": seeds, "version": "1.0"},
        "snapshots": {}
    }
    
    game = LogicGridGame()
    oracle = LogicGridOracle(game)
    
    for seed in seeds:
        game = LogicGridGame(seed=seed)
        snapshot = {
            "seed": seed,
            "simple_puzzle": game.create_simple_puzzle().to_sexp(),
            "zebra_puzzle": game.create_zebra_puzzle().to_sexp()
        }
        golden_data["snapshots"][str(seed)] = snapshot
    
    # Save golden file
    golden_file = os.path.join(output_dir, "logicgrid_golden.json")
    with open(golden_file, 'w') as f:
        json.dump(golden_data, f, indent=2)
    
    return golden_data

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs='+', default=[111, 222, 333])
    parser.add_argument("--out", type=str, default="artifacts/golden/logicgrid/")
    
    args = parser.parse_args()
    
    print(f"Generating Logic Grid golden snapshots...")
    golden_data = generate_golden_snapshots(args.seeds, args.out)
    print("Done!")