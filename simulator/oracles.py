"""
Oracle System for Epistemic Actions
Constrained S-Expression Agent System
"""

import time
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, Callable
import numpy as np
from simulator.cost_ledger import CostVector
import logging

logger = logging.getLogger(__name__)

@dataclass
class LikelihoodObject:
    """
    Likelihood returned by oracles. Never returns hard booleans.
    """
    variable_id: str                    # ID of variable being observed
    likelihood_type: str                # "normal", "categorical", etc.
    parameters: Dict[str, Any]          # Likelihood parameters
    confidence: float                   # Oracle's confidence [0, 1]
    witness_data: Dict[str, Any]        # Evidence for witness creation
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'variable_id': self.variable_id,
            'likelihood_type': self.likelihood_type,
            'parameters': self.parameters,
            'confidence': self.confidence,
            'witness_data': self.witness_data
        }

@dataclass  
class WitnessRecord:
    """
    External witness record stored in artifacts/witnesses/
    """
    id: str                            # SHA256 hash
    src: str                          # "oracle" | "sim" | "ed" 
    parents: list                     # Parent witness hashes
    data: Dict[str, Any]              # Actual evidence data
    timestamp: float                  # Creation time
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'src': self.src,
            'parents': self.parents,
            'data': self.data,
            'timestamp': self.timestamp
        }
    
    @classmethod
    def create(cls, src: str, data: Dict[str, Any], 
               parents: Optional[list] = None) -> 'WitnessRecord':
        """Create witness with auto-generated hash ID."""
        timestamp = time.time()
        content = {
            'src': src,
            'data': data,
            'parents': parents or [],
            'timestamp': timestamp
        }
        
        # Generate deterministic hash
        content_str = json.dumps(content, sort_keys=True)
        witness_id = hashlib.sha256(content_str.encode()).hexdigest()
        
        return cls(
            id=witness_id,
            src=src,
            parents=parents or [],
            data=data,
            timestamp=timestamp
        )

class Oracle(ABC):
    """
    Abstract base class for all oracles.
    
    Oracles are stateless functions that return likelihood objects,
    never hard boolean answers.
    """
    
    def __init__(self, timeout_ms: int = 200):
        self.timeout_ms = timeout_ms
    
    @abstractmethod
    def query(self, phi: str, context: Dict[str, Any]) -> Tuple[LikelihoodObject, CostVector]:
        """
        Query the oracle with a logical formula.
        
        Args:
            phi: Logical formula to evaluate
            context: Additional context from belief state
            
        Returns:
            (likelihood_object, actual_cost)
            
        Raises:
            OracleTimeoutError: If query exceeds timeout
            OracleError: If query fails
        """
        pass
    
    def _enforce_timeout(self, start_time: float) -> None:
        """Check if operation has exceeded timeout."""
        elapsed_ms = (time.time() - start_time) * 1000
        if elapsed_ms > self.timeout_ms:
            raise OracleTimeoutError(f"Oracle timeout after {elapsed_ms:.1f}ms")

class RealValueOracle(Oracle):
    """
    Oracle for querying real-valued variables.
    
    Simulates noisy observations of ground truth values.
    """
    
    def __init__(self, ground_truth: Dict[str, float], 
                 noise_std: float = 0.1, timeout_ms: int = 200):
        super().__init__(timeout_ms)
        self.ground_truth = ground_truth
        self.noise_std = noise_std
    
    def query(self, phi: str, context: Dict[str, Any]) -> Tuple[LikelihoodObject, CostVector]:
        """
        Query for real value with Gaussian noise.
        
        Args:
            phi: Query like "real_x > 5.0" or "observe(real_y)"
            context: Current belief state
            
        Returns:
            (likelihood_object, cost)
        """
        start_time = time.time()
        
        try:
            # Parse query to extract variable
            variable_id = self._parse_real_query(phi)
            
            # Simulate computation delay
            time.sleep(0.05)  # 50ms base latency
            self._enforce_timeout(start_time)
            
            if variable_id not in self.ground_truth:
                raise OracleError(f"Unknown variable: {variable_id}")
            
            # Add noise to ground truth
            true_value = self.ground_truth[variable_id]
            observed_value = true_value + np.random.normal(0, self.noise_std)
            
            # Create likelihood (Normal distribution)
            likelihood = LikelihoodObject(
                variable_id=variable_id,
                likelihood_type="normal",
                parameters={
                    "mu": observed_value,
                    "sigma2": self.noise_std ** 2
                },
                confidence=0.8,  # Oracle confidence
                witness_data={
                    "oracle_type": "real_value",
                    "query": phi,
                    "observed_value": observed_value,
                    "noise_std": self.noise_std
                }
            )
            
            # Calculate actual cost
            elapsed_ms = (time.time() - start_time) * 1000
            cost = CostVector(
                dt=elapsed_ms,
                dflops=0.001,  # Minimal computation
                d_dollar=0.0001,  # Small oracle cost
                risk=0.0
            )
            
            return likelihood, cost
            
        except Exception as e:
            if isinstance(e, (OracleTimeoutError, OracleError)):
                raise
            raise OracleError(f"Oracle query failed: {e}")
    
    def _parse_real_query(self, phi: str) -> str:
        """Extract variable ID from query string."""
        # Simple parsing for queries like "observe(real_x)" or "real_y"
        if "observe(" in phi:
            start = phi.find("observe(") + 8
            end = phi.find(")", start)
            return phi[start:end]
        elif phi.startswith("real_"):
            # Extract variable name before any operators
            for op in [" > ", " < ", " == ", " != "]:
                if op in phi:
                    return phi[:phi.find(op)]
            return phi
        else:
            raise OracleError(f"Cannot parse real query: {phi}")

class ArithmeticOracle(Oracle):
    """
    Oracle for arithmetic verification.
    
    Can check arithmetic relations and provide noisy answers.
    """
    
    def __init__(self, timeout_ms: int = 200):
        super().__init__(timeout_ms)
    
    def query(self, phi: str, context: Dict[str, Any]) -> Tuple[LikelihoodObject, CostVector]:
        """
        Query arithmetic relations.
        
        Args:
            phi: Arithmetic query like "(+ x y) == 10"
            context: Variable assignments
            
        Returns:
            (likelihood_object, cost)
        """
        start_time = time.time()
        
        try:
            # Simulate arithmetic evaluation delay
            time.sleep(0.03)  # 30ms base latency
            self._enforce_timeout(start_time)
            
            # Simple arithmetic evaluation (placeholder)
            # In a real implementation, this would parse and evaluate S-expressions
            result_prob = self._evaluate_arithmetic(phi, context)
            
            likelihood = LikelihoodObject(
                variable_id="arithmetic_result",
                likelihood_type="categorical", 
                parameters={
                    "probs": [1 - result_prob, result_prob]  # [False, True]
                },
                confidence=0.9,
                witness_data={
                    "oracle_type": "arithmetic",
                    "query": phi,
                    "context": context
                }
            )
            
            elapsed_ms = (time.time() - start_time) * 1000
            cost = CostVector(
                dt=elapsed_ms,
                dflops=0.0005,  # Light computation
                d_dollar=0.00005,
                risk=0.0
            )
            
            return likelihood, cost
            
        except Exception as e:
            if isinstance(e, (OracleTimeoutError, OracleError)):
                raise
            raise OracleError(f"Arithmetic oracle failed: {e}")
    
    def _evaluate_arithmetic(self, phi: str, context: Dict[str, Any]) -> float:
        """Placeholder arithmetic evaluator. Returns probability of truth."""
        # This is a stub - real implementation would parse S-expressions
        return 0.8  # Default high confidence

class OracleTimeoutError(Exception):
    """Raised when oracle query exceeds timeout."""
    pass

class OracleError(Exception):
    """General oracle error."""
    pass

class OracleManager:
    """
    Manages multiple oracles and routes queries appropriately.
    """
    
    def __init__(self):
        self.oracles: Dict[str, Oracle] = {}
        self.witness_store: Dict[str, WitnessRecord] = {}
    
    def register_oracle(self, name: str, oracle: Oracle) -> None:
        """Register an oracle with a given name."""
        self.oracles[name] = oracle
    
    def ask_oracle(self, phi: str, context: Dict[str, Any], 
                   oracle_name: Optional[str] = None) -> Tuple[LikelihoodObject, CostVector, str]:
        """
        Route oracle query to appropriate oracle.
        
        Args:
            phi: Query formula
            context: Belief state context
            oracle_name: Specific oracle to use (auto-detect if None)
            
        Returns:
            (likelihood_object, cost, witness_hash)
        """
        if oracle_name:
            if oracle_name not in self.oracles:
                raise OracleError(f"Unknown oracle: {oracle_name}")
            oracle = self.oracles[oracle_name]
        else:
            # Auto-detect oracle type from query
            oracle = self._route_query(phi)
        
        # Execute query
        likelihood, cost = oracle.query(phi, context)
        
        # Create witness record
        witness = WitnessRecord.create(
            src="oracle",
            data=likelihood.witness_data,
            parents=[]  # TODO: Extract from context if needed
        )
        
        # Store witness
        self.witness_store[witness.id] = witness
        
        return likelihood, cost, witness.id
    
    def _route_query(self, phi: str) -> Oracle:
        """Automatically route query to appropriate oracle."""
        if "real_" in phi or "observe(" in phi:
            if "real_value" in self.oracles:
                return self.oracles["real_value"]
        elif any(op in phi for op in ["(+", "(-", "(*", "(/"]):
            if "arithmetic" in self.oracles:
                return self.oracles["arithmetic"]
        
        raise OracleError(f"No suitable oracle found for query: {phi}")
    
    def get_witness(self, witness_hash: str) -> Optional[WitnessRecord]:
        """Retrieve witness record by hash."""
        return self.witness_store.get(witness_hash)
    
    def export_witnesses(self, filepath: str) -> None:
        """Export all witnesses to JSON file."""
        witnesses = [w.to_dict() for w in self.witness_store.values()]
        with open(filepath, 'w') as f:
            json.dump(witnesses, f, indent=2)

if __name__ == "__main__":
    # Test oracle system
    ground_truth = {"real_x": 5.0, "real_y": 10.0}
    real_oracle = RealValueOracle(ground_truth, noise_std=0.2)
    arith_oracle = ArithmeticOracle()
    
    manager = OracleManager()
    manager.register_oracle("real_value", real_oracle)
    manager.register_oracle("arithmetic", arith_oracle)
    
    # Test real value query
    likelihood, cost, witness = manager.ask_oracle("observe(real_x)", {})
    print(f"Real query result: {likelihood.to_dict()}")
    print(f"Cost: {cost}")
    print(f"Witness: {witness}")
    
    print("Oracle system tests passed!")