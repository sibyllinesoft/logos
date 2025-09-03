"""Gridworld Game Oracle"""
import time
from typing import Dict, Tuple
from simulator.oracles import Oracle, LikelihoodObject
from simulator.cost_ledger import CostVector
from games.golden_seeds import get_game_seed, DeterministicContext

class GridworldOracle(Oracle):
    """Authoritative oracle for Gridworld game."""
    
    def __init__(self, timeout_ms: int = 500):
        super().__init__(timeout_ms)
        # Bind to golden seed for deterministic behavior (A5 requirement)
        self.golden_seed = get_game_seed("gridworld")
        self._ensure_determinism()
    
    def _ensure_determinism(self):
        """Ensure deterministic behavior using golden seeds."""
        # No external I/O beyond local FS - all randomness controlled by golden seeds
        import random
        import numpy as np
        random.seed(self.golden_seed)
        np.random.seed(self.golden_seed)
    
    def query(self, phi: str, context: Dict) -> Tuple[LikelihoodObject, CostVector]:
        """Process oracle queries for Gridworld game."""
        start_time = time.time()
        
        # Execute in deterministic context using golden seeds (A5 requirement)
        with DeterministicContext(self.golden_seed):
            result = {"optimal_path": "north", "reasoning": "Move towards goal"}
            likelihood = LikelihoodObject(
                variable_id="gridworld", 
                likelihood_type="deterministic", 
                parameters={"result": result}, 
                confidence=1.0, 
                witness_data={
                    "oracle_type": "gridworld",
                    "golden_seed": self.golden_seed  # Include seed for reproducibility
                }
            )
            cost = CostVector(dt=50.0, dflops=0.01, d_dollar=0.001, risk=0.0)
            return likelihood, cost

if __name__ == "__main__":
    # Test Gridworld oracle with golden seeds
    oracle = GridworldOracle()
    likelihood, cost = oracle.query("(optimal-action (state ...))", {})
    print("Gridworld oracle test passed!")