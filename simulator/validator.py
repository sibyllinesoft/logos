"""
Fast Blackwell Validator for Bayesian Dominance Checking
Constrained S-Expression Agent System
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class ValidationConfig:
    """Configuration for Blackwell validation thresholds."""
    eps_sigma: float = 1e-6    # Minimum variance reduction
    eps_cred: float = 1e-6     # Minimum credible interval reduction
    eps_entropy: float = 1e-4   # Minimum entropy reduction
    eps_prob: float = 1e-6     # Minimum probability increase

class BlackwellValidator:
    """
    Fast O(1) validator for Bayesian dominance conditions.
    
    Rule: An epistemic action is valid if and only if it strictly
    improves the posterior in the Blackwell order (information-theoretic
    dominance). We use fast approximations for real-time validation.
    """
    
    def __init__(self, config: Optional[ValidationConfig] = None):
        self.config = config or ValidationConfig()
    
    def validate_real_update(self, old_state: Dict[str, Any], 
                           new_state: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate Normal-Inverse-Gamma posterior update.
        
        Args:
            old_state: Previous posterior {mu, sigma2, cred: [l, u]}
            new_state: Updated posterior {mu, sigma2, cred: [l, u]}
            
        Returns:
            (is_valid, reason)
        """
        try:
            old_sigma2 = old_state['sigma2']
            new_sigma2 = new_state['sigma2']
            
            # Primary check: variance reduction
            variance_improved = new_sigma2 <= old_sigma2 - self.config.eps_sigma
            
            # Secondary check: credible interval width reduction
            old_cred = old_state['cred']
            new_cred = new_state['cred']
            old_width = old_cred[1] - old_cred[0]
            new_width = new_cred[1] - new_cred[0]
            
            cred_improved = new_width <= old_width - self.config.eps_cred
            
            # Pass if either check succeeds
            if variance_improved or cred_improved:
                reason = f"Variance: {old_sigma2:.6f} → {new_sigma2:.6f}, " \
                        f"Cred width: {old_width:.6f} → {new_width:.6f}"
                return True, reason
            else:
                reason = f"Insufficient improvement. Variance: {old_sigma2:.6f} → {new_sigma2:.6f}, " \
                        f"Cred width: {old_width:.6f} → {new_width:.6f}"
                return False, reason
                
        except KeyError as e:
            return False, f"Missing required field: {e}"
        except Exception as e:
            return False, f"Validation error: {e}"
    
    def validate_categorical_update(self, old_state: Dict[str, Any], 
                                  new_state: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate categorical distribution update.
        
        Args:
            old_state: Previous distribution {probs: [...]}
            new_state: Updated distribution {probs: [...]}
            
        Returns:
            (is_valid, reason)
        """
        try:
            old_probs = np.array(old_state['probs'])
            new_probs = np.array(new_state['probs'])
            
            # Entropy reduction check
            old_entropy = -np.sum(old_probs * np.log(old_probs + 1e-12))
            new_entropy = -np.sum(new_probs * np.log(new_probs + 1e-12))
            entropy_improved = new_entropy <= old_entropy - self.config.eps_entropy
            
            # Maximum probability increase check
            old_max_prob = np.max(old_probs)
            new_max_prob = np.max(new_probs)
            prob_improved = new_max_prob >= old_max_prob + self.config.eps_prob
            
            # Pass if either check succeeds
            if entropy_improved or prob_improved:
                reason = f"Entropy: {old_entropy:.6f} → {new_entropy:.6f}, " \
                        f"Max prob: {old_max_prob:.6f} → {new_max_prob:.6f}"
                return True, reason
            else:
                reason = f"Insufficient improvement. Entropy: {old_entropy:.6f} → {new_entropy:.6f}, " \
                        f"Max prob: {old_max_prob:.6f} → {new_max_prob:.6f}"
                return False, reason
                
        except Exception as e:
            return False, f"Validation error: {e}"
    
    def validate_iso_update(self, old_state: Dict[str, Any], 
                          new_state: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate isomorphism (Dirichlet) update.
        
        Args:
            old_state: Previous Dirichlet {alpha: [...]}
            new_state: Updated Dirichlet {alpha: [...]}
            
        Returns:
            (is_valid, reason)
        """
        try:
            old_alpha = np.array(old_state['alpha'])
            new_alpha = np.array(new_state['alpha'])
            
            # Dirichlet entropy formula: 
            # H = log(B(α)) + (α₀ - k)ψ(α₀) - Σ(αᵢ - 1)ψ(αᵢ)
            # Approximation: entropy decreases as concentration increases
            old_concentration = np.sum(old_alpha)
            new_concentration = np.sum(new_alpha)
            
            # Simple check: total concentration should increase
            concentration_improved = new_concentration >= old_concentration + self.config.eps_entropy
            
            if concentration_improved:
                reason = f"Concentration: {old_concentration:.6f} → {new_concentration:.6f}"
                return True, reason
            else:
                reason = f"Insufficient concentration increase: {old_concentration:.6f} → {new_concentration:.6f}"
                return False, reason
                
        except Exception as e:
            return False, f"Validation error: {e}"
    
    def validate_epistemic_action(self, old_belief: Dict[str, Any], 
                                new_belief: Dict[str, Any],
                                variable_id: str) -> Tuple[bool, str]:
        """
        Validate that an epistemic action improves the posterior.
        
        Args:
            old_belief: Previous belief state
            new_belief: Updated belief state  
            variable_id: ID of the variable being updated
            
        Returns:
            (is_valid, reason)
        """
        if variable_id not in old_belief or variable_id not in new_belief:
            return False, f"Variable {variable_id} not found in belief state"
        
        old_var = old_belief[variable_id]
        new_var = new_belief[variable_id]
        
        var_type = old_var.get('type')
        
        if var_type == 'real':
            return self.validate_real_update(old_var, new_var)
        elif var_type == 'categorical':
            return self.validate_categorical_update(old_var, new_var)
        elif var_type == 'iso':
            return self.validate_iso_update(old_var, new_var)
        else:
            return False, f"Unknown variable type: {var_type}"
    
    def batch_validate(self, old_belief: Dict[str, Any], 
                      new_belief: Dict[str, Any],
                      updated_variables: list) -> Dict[str, Tuple[bool, str]]:
        """
        Validate multiple variable updates in batch.
        
        Returns:
            Dictionary mapping variable_id to (is_valid, reason)
        """
        results = {}
        for var_id in updated_variables:
            results[var_id] = self.validate_epistemic_action(
                old_belief, new_belief, var_id
            )
        return results

class DominanceViolationError(Exception):
    """Raised when an epistemic action violates Blackwell dominance."""
    def __init__(self, variable_id: str, reason: str):
        self.variable_id = variable_id
        self.reason = reason
        super().__init__(f"Dominance violation for {variable_id}: {reason}")

def create_validator(config_path: Optional[str] = None) -> BlackwellValidator:
    """Factory function to create validator with optional config."""
    if config_path:
        # TODO: Load config from YAML file
        pass
    return BlackwellValidator()

if __name__ == "__main__":
    # Basic test
    validator = BlackwellValidator()
    
    # Test real variable update
    old_real = {
        'type': 'real',
        'mu': 5.0,
        'sigma2': 2.0,
        'cred': [1.0, 9.0]
    }
    
    new_real = {
        'type': 'real', 
        'mu': 5.2,
        'sigma2': 1.5,  # Reduced variance
        'cred': [2.0, 8.4]  # Reduced width
    }
    
    valid, reason = validator.validate_real_update(old_real, new_real)
    print(f"Real update valid: {valid}, reason: {reason}")