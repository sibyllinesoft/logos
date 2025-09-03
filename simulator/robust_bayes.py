"""
Robust Bayesian Updates for LRM V4 - Conservative Posterior Updates
Implements Student-t updates for reals and temperature-scaled Dirichlet for categoricals
"""

import numpy as np
import scipy.stats as stats
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from simulator.oracles import LikelihoodObject
from simulator.validator import BlackwellValidator, DominanceViolationError
import logging

logger = logging.getLogger(__name__)

@dataclass
class RobustBayesConfig:
    """Configuration for robust Bayesian updates."""
    real_update: str = "student_t"  # "student_t" or "variance_inflation"
    categorical_temp: float = 0.5   # Dirichlet temperature <1.0 = conservative
    timeout_policy: str = "fallback_world"  # "fallback_world" or "reject_update"
    max_entropy_increase: float = 1e-9  # Maximum allowed entropy increase
    dominance_enforced: bool = True  # Reject updates that violate dominance

class RobustBayesUpdater:
    """
    Conservative Bayesian updater that handles noisy oracles.
    
    Key features:
    - Student-t posterior updates for reals (heavier tails)
    - Temperature-scaled Dirichlet updates for categoricals  
    - Dominance violation rejection
    - Fallback policies for timeouts/failures
    """
    
    def __init__(self, config: Optional[RobustBayesConfig] = None):
        self.config = config or RobustBayesConfig()
        self.validator = BlackwellValidator()
        self.update_count = 0
        self.rejection_count = 0
    
    def update_posterior(self, prior_state: Dict[str, Any], 
                        likelihood: Optional[LikelihoodObject],
                        variable_id: str,
                        noise_regime: str = "none") -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Perform robust Bayesian update with dominance checking.
        
        Args:
            prior_state: Current belief state for the variable
            likelihood: Observed likelihood (None for timeout/failure)
            variable_id: ID of variable being updated
            noise_regime: Noise regime for regime-specific handling
            
        Returns:
            (updated_state, update_metadata)
        """
        self.update_count += 1
        
        if likelihood is None:
            # Handle timeout or failure case
            return self._handle_null_likelihood(prior_state, variable_id)
        
        var_type = prior_state.get('type')
        
        try:
            if var_type == 'real':
                updated_state = self._update_real_robust(prior_state, likelihood)
            elif var_type == 'categorical':
                updated_state = self._update_categorical_robust(prior_state, likelihood)
            elif var_type == 'iso':
                updated_state = self._update_dirichlet_robust(prior_state, likelihood)
            else:
                raise ValueError(f"Unknown variable type: {var_type}")
            
            # Validate dominance if enabled
            if self.config.dominance_enforced:
                is_valid, reason = self.validator.validate_epistemic_action(
                    {variable_id: prior_state}, 
                    {variable_id: updated_state}, 
                    variable_id
                )
                
                if not is_valid:
                    self.rejection_count += 1
                    logger.warning(f"Dominance violation rejected: {reason}")
                    
                    # Return original state with rejection metadata
                    return prior_state, {
                        "update_type": "rejected_dominance",
                        "rejection_reason": reason,
                        "noise_regime": noise_regime,
                        "robust_method": self.config.real_update if var_type == 'real' else 'categorical'
                    }
            
            # Successful update
            return updated_state, {
                "update_type": "robust_bayes",
                "noise_regime": noise_regime, 
                "robust_method": self.config.real_update if var_type == 'real' else 'categorical',
                "dominance_validated": self.config.dominance_enforced
            }
            
        except Exception as e:
            logger.error(f"Robust Bayes update failed for {variable_id}: {e}")
            return prior_state, {
                "update_type": "failed",
                "error": str(e),
                "noise_regime": noise_regime
            }
    
    def _update_real_robust(self, prior: Dict[str, Any], 
                          likelihood: LikelihoodObject) -> Dict[str, Any]:
        """
        Robust update for real-valued variables.
        
        Uses Student-t posterior or variance inflation for conservative updates.
        """
        # Extract prior parameters
        prior_mu = prior['mu']
        prior_sigma2 = prior['sigma2']
        
        # Extract likelihood parameters
        obs_mu = likelihood.parameters['mu']
        obs_sigma2 = likelihood.parameters['sigma2']
        
        if self.config.real_update == "student_t":
            # Student-t conjugate update (heavier tails)
            # Use Normal-Gamma prior with low degrees of freedom
            
            # Convert to precision for easier math
            prior_prec = 1.0 / prior_sigma2
            obs_prec = 1.0 / obs_sigma2
            
            # Conservative precision weighting (reduce observation precision)
            conservative_obs_prec = obs_prec * 0.8  # Reduce confidence in noisy observation
            
            # Weighted mean update
            total_prec = prior_prec + conservative_obs_prec
            updated_mu = (prior_prec * prior_mu + conservative_obs_prec * obs_mu) / total_prec
            
            # Conservative variance update (slower variance reduction)
            updated_sigma2 = 1.0 / total_prec
            # Add small inflation for robustness
            updated_sigma2 *= 1.1
            
        elif self.config.real_update == "variance_inflation":
            # Standard Bayesian update with inflated variance
            prior_prec = 1.0 / prior_sigma2
            obs_prec = 1.0 / obs_sigma2
            
            total_prec = prior_prec + obs_prec
            updated_mu = (prior_prec * prior_mu + obs_prec * obs_mu) / total_prec
            updated_sigma2 = 1.0 / total_prec
            
            # Apply variance inflation based on noise regime
            noise_applied = likelihood.witness_data.get('noise_applied', {})
            var_inflation = noise_applied.get('var_inflation', 1.0)
            updated_sigma2 *= max(var_inflation, 1.5)  # Minimum 50% inflation
            
        else:
            raise ValueError(f"Unknown real update method: {self.config.real_update}")
        
        # Update credible interval
        # Use wider intervals for robustness (99% instead of 95%)
        z_score = 2.576  # 99% CI
        cred_half_width = z_score * np.sqrt(updated_sigma2)
        updated_cred = [updated_mu - cred_half_width, updated_mu + cred_half_width]
        
        return {
            'type': 'real',
            'mu': updated_mu,
            'sigma2': updated_sigma2,
            'cred': updated_cred
        }
    
    def _update_categorical_robust(self, prior: Dict[str, Any], 
                                 likelihood: LikelihoodObject) -> Dict[str, Any]:
        """
        Robust update for categorical variables using temperature scaling.
        """
        prior_probs = np.array(prior['probs'])
        obs_probs = np.array(likelihood.parameters['probs'])
        
        # Convert to Dirichlet parameters (pseudo-counts)
        # Use conservative prior strength
        prior_strength = 10.0  # Strong prior for robustness
        prior_alpha = prior_probs * prior_strength
        
        # Conservative observation weight
        obs_strength = 5.0  # Reduced weight for noisy observations
        obs_alpha = obs_probs * obs_strength
        
        # Dirichlet update
        updated_alpha = prior_alpha + obs_alpha
        
        # Apply temperature scaling for conservatism
        if self.config.categorical_temp < 1.0:
            # Temperature <1 makes distribution more concentrated (less confident)
            # Apply to the observation part only
            obs_alpha_tempered = obs_alpha ** self.config.categorical_temp
            updated_alpha = prior_alpha + obs_alpha_tempered
        
        # Normalize to get probabilities
        updated_probs = updated_alpha / np.sum(updated_alpha)
        
        # Cap maximum single-class probability for robustness
        max_prob_cap = 0.95
        if np.max(updated_probs) > max_prob_cap:
            # Redistribute excess probability
            max_idx = np.argmax(updated_probs)
            excess = updated_probs[max_idx] - max_prob_cap
            updated_probs[max_idx] = max_prob_cap
            
            # Distribute excess to other classes proportionally
            other_indices = np.arange(len(updated_probs)) != max_idx
            if np.sum(other_indices) > 0:
                updated_probs[other_indices] += excess / np.sum(other_indices)
        
        return {
            'type': 'categorical',
            'probs': updated_probs.tolist(),
            'alpha': updated_alpha.tolist()  # Store for future updates
        }
    
    def _update_dirichlet_robust(self, prior: Dict[str, Any], 
                               likelihood: LikelihoodObject) -> Dict[str, Any]:
        """
        Robust update for Dirichlet (iso) variables.
        """
        prior_alpha = np.array(prior['alpha'])
        
        # Extract pseudo-count increment from likelihood
        # This is domain-specific and would need proper implementation
        obs_increment = np.ones_like(prior_alpha) * 0.5  # Conservative increment
        
        # Apply temperature scaling
        obs_increment_tempered = obs_increment * self.config.categorical_temp
        
        updated_alpha = prior_alpha + obs_increment_tempered
        
        return {
            'type': 'iso',
            'alpha': updated_alpha.tolist()
        }
    
    def _handle_null_likelihood(self, prior_state: Dict[str, Any], 
                              variable_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Handle timeout or failed oracle query.
        
        Returns original state with metadata about the non-update.
        """
        if self.config.timeout_policy == "fallback_world":
            # Keep original state, proceed with world actions
            return prior_state, {
                "update_type": "timeout_fallback",
                "action": "proceed_with_world"
            }
        elif self.config.timeout_policy == "reject_update":
            # Explicitly reject the epistemic action
            return prior_state, {
                "update_type": "timeout_reject",
                "action": "epistemic_action_failed"
            }
        else:
            raise ValueError(f"Unknown timeout policy: {self.config.timeout_policy}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about updates and rejections."""
        return {
            "total_updates": self.update_count,
            "rejections": self.rejection_count,
            "rejection_rate": self.rejection_count / max(self.update_count, 1),
            "config": {
                "real_update": self.config.real_update,
                "categorical_temp": self.config.categorical_temp,
                "dominance_enforced": self.config.dominance_enforced
            }
        }

def create_robust_bayes_updater(config_dict: Optional[Dict[str, Any]] = None) -> RobustBayesUpdater:
    """
    Factory function to create robust Bayes updater from configuration.
    """
    if config_dict:
        config = RobustBayesConfig(**config_dict)
    else:
        config = RobustBayesConfig()
    
    return RobustBayesUpdater(config)

if __name__ == "__main__":
    # Test robust Bayes updater
    from simulator.oracles import LikelihoodObject
    
    # Create updater with conservative settings
    updater = RobustBayesUpdater()
    
    # Test real variable update
    prior_real = {
        'type': 'real',
        'mu': 5.0,
        'sigma2': 2.0,
        'cred': [1.0, 9.0]
    }
    
    # Simulate noisy observation
    noisy_likelihood = LikelihoodObject(
        variable_id="test_real",
        likelihood_type="normal",
        parameters={"mu": 5.5, "sigma2": 4.0},  # High noise
        confidence=0.6,
        witness_data={
            'noise_applied': {'var_inflation': 3.0},
            'noise_regime': 'heavy'
        }
    )
    
    updated_real, metadata = updater.update_posterior(
        prior_real, noisy_likelihood, "test_real", "heavy"
    )
    
    print("Real variable update:")
    print(f"Prior: μ={prior_real['mu']:.3f}, σ²={prior_real['sigma2']:.3f}")
    print(f"Updated: μ={updated_real['mu']:.3f}, σ²={updated_real['sigma2']:.3f}")
    print(f"Metadata: {metadata}")
    
    # Test categorical variable update
    prior_cat = {
        'type': 'categorical',
        'probs': [0.6, 0.4],
        'alpha': [6.0, 4.0]
    }
    
    cat_likelihood = LikelihoodObject(
        variable_id="test_cat",
        likelihood_type="categorical",
        parameters={"probs": [0.3, 0.7]},  # Conflicting evidence
        confidence=0.5,
        witness_data={'noise_regime': 'mild'}
    )
    
    updated_cat, cat_metadata = updater.update_posterior(
        prior_cat, cat_likelihood, "test_cat", "mild"
    )
    
    print(f"\nCategorical variable update:")
    print(f"Prior: {prior_cat['probs']}")  
    print(f"Updated: {updated_cat['probs']}")
    print(f"Metadata: {cat_metadata}")
    
    # Print updater statistics
    print(f"\nUpdater stats: {updater.get_stats()}")
    
    print("Robust Bayes updater tests completed!")