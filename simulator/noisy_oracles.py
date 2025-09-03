"""
Noisy Oracle Wrapper for LRM V4 Robustness Testing
Implements controlled noise injection with fail/timeout/bias mechanisms
"""

import time
import random
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from simulator.oracles import Oracle, LikelihoodObject, OracleTimeoutError, OracleError
from simulator.cost_ledger import CostVector
import logging

logger = logging.getLogger(__name__)

@dataclass
class NoiseRegime:
    """Configuration for noise injection parameters."""
    name: str
    fail_p: float = 0.0           # Probability of outright failure
    timeout_p: float = 0.0        # Probability of timeout
    bias: float = 0.0             # Mean shift (reals) or logit bias (categoricals)
    var_inflation: float = 1.0    # σ² multiplier or Dirichlet temperature

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NoiseRegime':
        return cls(
            name=data['name'],
            fail_p=data.get('fail_p', 0.0),
            timeout_p=data.get('timeout_p', 0.0), 
            bias=data.get('bias', 0.0),
            var_inflation=data.get('var_inflation', 1.0)
        )

@dataclass
class NoisyObservation:
    """Result from a noisy oracle query."""
    status: str  # "ok" | "fail" | "timeout"
    likelihood: Optional[LikelihoodObject]
    cost: CostVector
    witness_hash: str
    noise_applied: Dict[str, Any]

class NoisyOracleWrapper(Oracle):
    """
    Wrapper that adds controlled noise to any underlying oracle.
    
    Implements the noise injection logic specified in TODO.md section 12:
    - fail_p: return status="fail", no likelihood 
    - timeout_p: return status="timeout", add time cost
    - Otherwise: apply bias and variance inflation per regime
    """
    
    def __init__(self, base_oracle: Oracle, noise_regime: NoiseRegime, 
                 time_cap_ms: int = 10, base_latencies_ms: Dict[str, float] = None):
        super().__init__(timeout_ms=base_oracle.timeout_ms)
        self.base_oracle = base_oracle
        self.noise_regime = noise_regime
        self.time_cap_ms = time_cap_ms
        self.base_latencies_ms = base_latencies_ms or {
            "ask-oracle": 2.0,
            "clarify": 1.0, 
            "repair": 4.0
        }
        self.rng = random.Random()
    
    def query(self, phi: str, context: Dict[str, Any]) -> Tuple[LikelihoodObject, CostVector]:
        """
        Execute noisy oracle query following the pseudocode in TODO.md.
        """
        start_time = time.time()
        
        # Determine base cost from action type
        action_type = self._infer_action_type(phi)
        base_cost_ms = self.base_latencies_ms.get(action_type, 2.0)
        
        # Apply noise regime logic
        u = self.rng.uniform(0, 1)
        
        if u < self.noise_regime.fail_p:
            # Outright failure case
            elapsed_ms = base_cost_ms + 0.5  # Small overhead for failure detection
            cost = CostVector(
                dt=elapsed_ms,
                dflops=0.0001,
                d_dollar=0.00001, 
                risk=0.0
            )
            raise OracleError(f"Oracle failed (noise regime: {self.noise_regime.name})")
        
        elif u < (self.noise_regime.fail_p + self.noise_regime.timeout_p):
            # Timeout case  
            time.sleep(self.time_cap_ms / 1000.0)  # Actually wait
            cost = CostVector(
                dt=base_cost_ms + self.time_cap_ms,
                dflops=0.0001,
                d_dollar=0.00001,
                risk=0.0
            )
            raise OracleTimeoutError(f"Oracle timeout (noise regime: {self.noise_regime.name})")
        
        else:
            # Normal case with bias and variance inflation
            try:
                # Get clean likelihood from base oracle
                likelihood, base_cost = self.base_oracle.query(phi, context)
                
                # Apply bias and variance inflation
                biased_likelihood = self._apply_noise_to_likelihood(likelihood)
                
                # Add noise overhead to cost
                noise_overhead_ms = max(0, np.random.normal(0, 0.5))  # Small random overhead
                total_cost = CostVector(
                    dt=base_cost.dt + noise_overhead_ms,
                    dflops=base_cost.dflops,
                    d_dollar=base_cost.d_dollar,
                    risk=base_cost.risk
                )
                
                return biased_likelihood, total_cost
                
            except Exception as e:
                if isinstance(e, (OracleTimeoutError, OracleError)):
                    raise
                raise OracleError(f"Noisy oracle wrapper failed: {e}")
    
    def _infer_action_type(self, phi: str) -> str:
        """Infer epistemic action type from query."""
        if "clarify" in phi.lower():
            return "clarify"
        elif "repair" in phi.lower():
            return "repair"
        else:
            return "ask-oracle"
    
    def _apply_noise_to_likelihood(self, likelihood: LikelihoodObject) -> LikelihoodObject:
        """
        Apply bias and variance inflation to likelihood parameters.
        
        For real values: apply bias to mean, inflate variance
        For categorical: apply logit bias, adjust Dirichlet temperature
        """
        noisy_params = likelihood.parameters.copy()
        noise_applied = {
            "original_type": likelihood.likelihood_type,
            "bias": self.noise_regime.bias,
            "var_inflation": self.noise_regime.var_inflation
        }
        
        if likelihood.likelihood_type == "normal":
            # Real-valued case: bias mean, inflate variance
            mu = noisy_params.get("mu", 0.0)
            sigma2 = noisy_params.get("sigma2", 1.0)
            
            # Apply bias to mean
            noisy_params["mu"] = mu + self.noise_regime.bias
            
            # Inflate variance 
            noisy_params["sigma2"] = sigma2 * self.noise_regime.var_inflation
            
            noise_applied.update({
                "original_mu": mu,
                "original_sigma2": sigma2,
                "biased_mu": noisy_params["mu"],
                "inflated_sigma2": noisy_params["sigma2"]
            })
        
        elif likelihood.likelihood_type == "categorical":
            # Categorical case: apply logit bias, temperature scaling
            probs = np.array(noisy_params.get("probs", [0.5, 0.5]))
            
            # Convert to logits
            epsilon = 1e-8
            probs_clipped = np.clip(probs, epsilon, 1 - epsilon)
            logits = np.log(probs_clipped)
            
            # Apply bias (shift toward/away from uniform)
            if self.noise_regime.bias > 0:
                # Bias toward first class
                logits[0] += self.noise_regime.bias
            else:
                # Bias toward uniform
                logits += self.noise_regime.bias
            
            # Apply temperature scaling (Dirichlet temperature effect)
            logits = logits / self.noise_regime.var_inflation
            
            # Convert back to probabilities
            exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
            noisy_probs = exp_logits / np.sum(exp_logits)
            
            noisy_params["probs"] = noisy_probs.tolist()
            
            noise_applied.update({
                "original_probs": probs.tolist(),
                "biased_probs": noisy_probs.tolist(),
                "temperature_applied": self.noise_regime.var_inflation
            })
        
        # Create new likelihood object with noisy parameters
        return LikelihoodObject(
            variable_id=likelihood.variable_id,
            likelihood_type=likelihood.likelihood_type,
            parameters=noisy_params,
            confidence=likelihood.confidence * (1 - abs(self.noise_regime.bias) * 0.1),  # Slight confidence reduction
            witness_data={
                **likelihood.witness_data,
                "noise_regime": self.noise_regime.name,
                "noise_applied": noise_applied
            }
        )

def create_noisy_oracle_from_config(base_oracle: Oracle, 
                                  regime_config: Dict[str, Any]) -> NoisyOracleWrapper:
    """
    Factory function to create noisy oracle from configuration.
    
    Args:
        base_oracle: Clean oracle to wrap
        regime_config: Noise regime configuration dict
        
    Returns:
        Configured noisy oracle wrapper
    """
    regime = NoiseRegime.from_dict(regime_config)
    return NoisyOracleWrapper(base_oracle, regime)

# Noise regime presets matching TODO.md configuration
NOISE_REGIMES = {
    "none": NoiseRegime(
        name="none",
        fail_p=0.0,
        timeout_p=0.0, 
        bias=0.0,
        var_inflation=1.0
    ),
    "mild": NoiseRegime(
        name="mild",
        fail_p=0.05,
        timeout_p=0.03,
        bias=0.1,
        var_inflation=2.0
    ),
    "heavy": NoiseRegime(
        name="heavy",
        fail_p=0.15,
        timeout_p=0.10,
        bias=0.25,
        var_inflation=4.0
    )
}

if __name__ == "__main__":
    # Test noisy oracle wrapper
    from simulator.oracles import RealValueOracle, OracleManager
    
    # Create base oracle
    ground_truth = {"real_x": 5.0, "real_y": 10.0}
    base_oracle = RealValueOracle(ground_truth, noise_std=0.1)
    
    # Test each noise regime
    for regime_name, regime in NOISE_REGIMES.items():
        print(f"\n--- Testing {regime_name} regime ---")
        noisy_oracle = NoisyOracleWrapper(base_oracle, regime)
        
        # Run multiple queries to see noise effects
        for i in range(5):
            try:
                likelihood, cost = noisy_oracle.query("observe(real_x)", {})
                print(f"Query {i+1}: mu={likelihood.parameters.get('mu', 'N/A'):.3f}, "
                      f"sigma2={likelihood.parameters.get('sigma2', 'N/A'):.3f}, "
                      f"cost={cost.dt:.2f}ms")
            except (OracleError, OracleTimeoutError) as e:
                print(f"Query {i+1}: {type(e).__name__}: {e}")
    
    print("\nNoisy oracle wrapper tests completed!")