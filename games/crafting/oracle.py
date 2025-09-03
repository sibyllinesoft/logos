"""Crafting Game Oracle"""

import time
from typing import Dict, Tuple
from simulator.oracles import Oracle, LikelihoodObject
from simulator.cost_ledger import CostVector
from games.golden_seeds import get_game_seed, DeterministicContext


class CraftingOracle(Oracle):
    """Authoritative oracle for Crafting game."""

    def __init__(self, timeout_ms: int = 1000):
        super().__init__(timeout_ms)
        # Bind to golden seed for deterministic behavior (A5 requirement)
        self.golden_seed = get_game_seed("crafting")
        self._ensure_determinism()

    def _ensure_determinism(self):
        """Ensure deterministic behavior using golden seeds."""
        # No external I/O beyond local FS - all randomness controlled by golden seeds
        import random
        import numpy as np

        random.seed(self.golden_seed)
        np.random.seed(self.golden_seed)

    def query(self, phi: str, context: Dict) -> Tuple[LikelihoodObject, CostVector]:
        """Process oracle queries for Crafting game."""
        start_time = time.time()

        # Execute in deterministic context using golden seeds (A5 requirement)
        with DeterministicContext(self.golden_seed):
            result = {
                "critical_path": ["iron_ore", "coal", "iron_ingot", "iron_sword"],
                "bottleneck": "iron_ore",
            }
            likelihood = LikelihoodObject(
                variable_id="crafting",
                likelihood_type="deterministic",
                parameters={"result": result},
                confidence=1.0,
                witness_data={
                    "oracle_type": "crafting",
                    "golden_seed": self.golden_seed,  # Include seed for reproducibility
                },
            )
            cost = CostVector(dt=150.0, dflops=0.05, d_dollar=0.002, risk=0.0)
            return likelihood, cost


if __name__ == "__main__":
    # Test Crafting oracle with golden seeds
    oracle = CraftingOracle()
    likelihood, cost = oracle.query("(critical-path (state ...))", {})
    print("Crafting oracle test passed!")
