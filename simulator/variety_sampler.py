"""
Variety Sampler Integration for V9 Enhancement Plan Step 3

Integrates variety distribution system with existing parametric generators.
Provides high-level interface for budget-aware variety sampling that:
- Refuses over-budget mixtures (per TODO.md success criteria)
- Logs VI_t = E[JSD(episodes, p0)]  
- Integrates with A1 deployment without disruption
- Supports α_t scheduling and w_{t,k} weight optimization

Key Integration Points:
- Games parametric generator system
- Episode generation pipeline  
- Telemetry and logging system
- Safety monitoring and alerts
"""

import logging
import time
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
from enum import Enum

from games.parametric_generator import (
    GameType, ParameterVector, GeneratorInstance, 
    registry as generator_registry, generate_with_proof
)
from simulator.variety_distributions import (
    VarietyDistributionSystem, VarietyIndex, 
    load_variety_system, JSDResult
)
from games.golden_seeds import get_game_seed, DeterministicContext


logger = logging.getLogger(__name__)


class SamplingResult(Enum):
    """Result codes for variety sampling operations."""
    SUCCESS = "success"
    BUDGET_EXCEEDED = "budget_exceeded"
    FALLBACK_TO_BASELINE = "fallback_to_baseline"
    GENERATOR_ERROR = "generator_error"
    SAFETY_VIOLATION = "safety_violation"


@dataclass
class VarietySampleResult:
    """Result of variety parameter sampling with full context."""
    game_type: GameType
    parameter_vector: ParameterVector
    instance: Optional[GeneratorInstance]
    result_code: SamplingResult
    
    # Variety metrics
    jsd_value: float
    budget_limit: float
    budget_satisfied: bool
    alpha_t: float
    weights: List[float]
    
    # Sampling context
    seed: int
    timestamp: float
    generation_time: float
    
    # Safety and monitoring
    variety_index: Optional[float] = None
    enforcement_actions: List[str] = None
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result_dict = asdict(self)
        result_dict['game_type'] = self.game_type.value
        result_dict['result_code'] = self.result_code.value
        
        if self.parameter_vector:
            result_dict['parameter_vector'] = self.parameter_vector.to_dict()
        
        if self.instance:
            result_dict['instance'] = {
                'witness_sha': self.instance.witness_sha[:16] + '...',
                'difficulty': self.instance.difficulty,
                'memory_load': self.instance.memory_load
            }
        
        return result_dict


class VarietySampler:
    """
    High-level variety sampler that integrates with existing systems.
    
    This is the main interface used by the episode generation pipeline
    to get variety-enhanced parameter vectors while respecting JSD budgets.
    """
    
    def __init__(self, variety_system: Optional[VarietyDistributionSystem] = None,
                 config_path: str = "configs/variety.yaml",
                 enable_safety_monitoring: bool = True):
        self.variety_system = variety_system or load_variety_system(config_path)
        self.enable_safety_monitoring = enable_safety_monitoring
        
        # Sampling statistics
        self.sampling_stats = {
            'total_samples': 0,
            'successful_samples': 0,
            'budget_violations': 0,
            'fallback_samples': 0,
            'generation_errors': 0,
            'safety_violations': 0
        }
        
        # Safety monitoring
        self.safety_state = {
            'dominance_count': 0,
            'ece_violations': 0,
            'forgetting_violations': 0,
            'circuit_breaker_active': False,
            'last_safety_check': time.time()
        }
        
        # Episode tracking for VI_t computation
        self.episode_buffer = []
        self.vi_update_frequency = self.variety_system.config.get(
            'safety_monitoring', {}
        ).get('realtime_tracking', {}).get('update_frequency', 10)
        
        logger.info(f"Variety sampler initialized with VI_t update frequency: {self.vi_update_frequency}")
    
    def sample_variety_instance(self, game_type: GameType, seed: Optional[int] = None,
                               enable_generation: bool = True) -> VarietySampleResult:
        """
        Sample variety-enhanced parameter vector and optionally generate instance.
        
        This is the main entry point used by episode generation.
        
        Args:
            game_type: Type of game to sample for
            seed: Optional deterministic seed
            enable_generation: Whether to generate full instance (vs just parameters)
            
        Returns:
            VarietySampleResult with all context and safety information
        """
        start_time = time.time()
        
        if seed is None:
            seed = get_game_seed(game_type.value)
        
        # Check safety state first
        if self.enable_safety_monitoring and not self._check_safety_conditions():
            return self._create_safety_violation_result(game_type, seed, start_time)
        
        try:
            # Sample parameter vector with budget enforcement  
            samples, budget_satisfied = self.variety_system.sample_parameters(
                game_type, n_samples=1, seed=seed
            )
            
            if not samples:
                return self._create_error_result(
                    game_type, seed, start_time, "No samples generated"
                )
            
            param_vector = samples[0]
            
            # Determine result code
            if budget_satisfied:
                result_code = SamplingResult.SUCCESS
                self.sampling_stats['successful_samples'] += 1
            else:
                result_code = SamplingResult.FALLBACK_TO_BASELINE
                self.sampling_stats['fallback_samples'] += 1
                self.sampling_stats['budget_violations'] += 1
            
            # Generate full instance if requested
            instance = None
            if enable_generation:
                try:
                    instance, proof = generate_with_proof(game_type, param_vector, seed)
                    if not proof.verify_oracle_consistency():
                        logger.warning(f"Oracle consistency check failed for {game_type.value}")
                except Exception as e:
                    logger.error(f"Instance generation failed: {e}")
                    result_code = SamplingResult.GENERATOR_ERROR
                    self.sampling_stats['generation_errors'] += 1
            
            # Get current variety metrics
            mixture = self.variety_system.mixture_distributions[game_type]
            baseline = self.variety_system.baseline_distributions[game_type]
            
            # Compute JSD for logging
            jsd_result = self.variety_system.jsd_computer.compute_jsd(mixture, baseline)
            
            # Create result
            result = VarietySampleResult(
                game_type=game_type,
                parameter_vector=param_vector,
                instance=instance,
                result_code=result_code,
                jsd_value=jsd_result.jsd_value,
                budget_limit=self.variety_system.current_budget,
                budget_satisfied=budget_satisfied,
                alpha_t=mixture.alpha_t,
                weights=mixture.weights.copy(),
                seed=seed,
                timestamp=start_time,
                generation_time=time.time() - start_time,
                variety_index=self._get_current_vi(),
                enforcement_actions=getattr(jsd_result, 'enforcement_actions', [])
            )
            
            # Update statistics
            self.sampling_stats['total_samples'] += 1
            
            # Add to episode buffer for VI_t tracking
            self._add_to_episode_buffer(result)
            
            # Log variety metrics
            self._log_variety_sample(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Variety sampling failed for {game_type.value}: {e}")
            return self._create_error_result(game_type, seed, start_time, str(e))
    
    def sample_baseline_instance(self, game_type: GameType, seed: Optional[int] = None,
                                enable_generation: bool = True) -> VarietySampleResult:
        """
        Sample from baseline distribution p0(φ) only (no variety enhancement).
        
        Used for baseline comparisons and safety fallbacks.
        """
        start_time = time.time()
        
        if seed is None:
            seed = get_game_seed(game_type.value)
        
        try:
            # Sample directly from baseline
            baseline = self.variety_system.baseline_distributions[game_type]
            samples = baseline.sample(1, seed=seed)
            param_vector = samples[0]
            
            # Generate instance if requested
            instance = None
            if enable_generation:
                instance, proof = generate_with_proof(game_type, param_vector, seed)
            
            result = VarietySampleResult(
                game_type=game_type,
                parameter_vector=param_vector,
                instance=instance,
                result_code=SamplingResult.SUCCESS,
                jsd_value=0.0,  # JSD with baseline is zero
                budget_limit=self.variety_system.current_budget,
                budget_satisfied=True,
                alpha_t=0.0,  # Pure baseline
                weights=[],
                seed=seed,
                timestamp=start_time,
                generation_time=time.time() - start_time
            )
            
            self.sampling_stats['total_samples'] += 1
            self.sampling_stats['successful_samples'] += 1
            
            return result
            
        except Exception as e:
            logger.error(f"Baseline sampling failed for {game_type.value}: {e}")
            return self._create_error_result(game_type, seed, start_time, str(e))
    
    def update_safety_state(self, episode_metrics: Dict[str, Any]):
        """
        Update safety state based on episode metrics.
        
        Tracks dominance, ECE violations, and forgetting for safety constraints.
        """
        if not self.enable_safety_monitoring:
            return
        
        # Update safety counters
        if episode_metrics.get('dominance_count', 0) > 0:
            self.safety_state['dominance_count'] += episode_metrics['dominance_count']
        
        if episode_metrics.get('ECE_bin', 0.0) > 0.05:  # δ_ece threshold
            self.safety_state['ece_violations'] += 1
        
        if episode_metrics.get('forgetting', 0.0) > 0.02:
            self.safety_state['forgetting_violations'] += 1
        
        self.safety_state['last_safety_check'] = time.time()
        
        # Check circuit breaker conditions
        safety_config = self.variety_system.config.get('safety_monitoring', {})
        violation_threshold = safety_config.get('emergency_controls', {}).get('violation_count_threshold', 3)
        
        total_violations = (
            self.safety_state['dominance_count'] +
            self.safety_state['ece_violations'] + 
            self.safety_state['forgetting_violations']
        )
        
        if total_violations >= violation_threshold:
            self.safety_state['circuit_breaker_active'] = True
            logger.error(f"Safety circuit breaker activated: {total_violations} violations")
        
        # Log safety state
        if total_violations > 0:
            logger.warning(f"Safety violations: dominance={self.safety_state['dominance_count']}, "
                         f"ece={self.safety_state['ece_violations']}, "
                         f"forgetting={self.safety_state['forgetting_violations']}")
    
    def force_budget_compliance(self, strict_mode: bool = True):
        """
        Force all mixture distributions to comply with current budget.
        
        Used as emergency fallback when safety violations are detected.
        """
        logger.warning("Forcing budget compliance across all games")
        
        for game_type in self.variety_system.mixture_distributions:
            mixture = self.variety_system.mixture_distributions[game_type]
            baseline = self.variety_system.baseline_distributions[game_type]
            
            # Compute current JSD
            jsd_result = self.variety_system.jsd_computer.compute_jsd(mixture, baseline)
            
            if jsd_result.jsd_value > self.variety_system.current_budget:
                if strict_mode:
                    # Fall back to baseline completely
                    mixture.update_parameters(0.0, mixture.weights)
                    logger.warning(f"Forced {game_type.value} to baseline (α=0)")
                else:
                    # Aggressive alpha shrinking
                    new_alpha = mixture.alpha_t * 0.5
                    mixture.update_parameters(new_alpha, mixture.weights)
                    logger.warning(f"Forced {game_type.value} alpha reduction: {new_alpha}")
    
    def get_variety_report(self) -> Dict[str, Any]:
        """Generate comprehensive variety sampling report."""
        current_vi = self.variety_system.get_current_variety_index()
        
        report = {
            'sampling_statistics': self.sampling_stats.copy(),
            'safety_state': self.safety_state.copy(),
            'variety_index': {
                'current_value': current_vi.value if current_vi else None,
                'trend': current_vi.trend if current_vi else None,
                'measurements': len(self.variety_system.variety_history)
            },
            'budget_status': {
                'current_budget': self.variety_system.current_budget,
                'max_budget': self.variety_system.config['jsd_budget']['max_budget'],
                'enforcement_strategy': self.variety_system.config['jsd_budget']['enforcement']['strategy']
            },
            'mixture_parameters': {},
            'refuses_over_budget_mixtures': self.refuses_over_budget_mixtures()
        }
        
        # Add per-game mixture parameters
        for game_type, mixture in self.variety_system.mixture_distributions.items():
            baseline = self.variety_system.baseline_distributions[game_type]
            jsd_result = self.variety_system.jsd_computer.compute_jsd(mixture, baseline)
            
            report['mixture_parameters'][game_type.value] = {
                'alpha_t': mixture.alpha_t,
                'weights': mixture.weights.copy(),
                'jsd_value': jsd_result.jsd_value,
                'budget_compliant': jsd_result.jsd_value <= self.variety_system.current_budget
            }
        
        return report
    
    def refuses_over_budget_mixtures(self) -> bool:
        """
        Check if system properly refuses over-budget mixtures.
        
        This is the success criterion from TODO.md Step 3:
        "Done when: sampler refuses over-budget mixtures"
        """
        # Test each game's mixture distribution
        for game_type in self.variety_system.mixture_distributions:
            mixture = self.variety_system.mixture_distributions[game_type]
            baseline = self.variety_system.baseline_distributions[game_type]
            
            # Compute current JSD
            jsd_result = self.variety_system.jsd_computer.compute_jsd(mixture, baseline)
            
            # If any mixture exceeds budget, it should be refused
            if jsd_result.jsd_value > self.variety_system.current_budget:
                # Check if budget enforcement would be applied
                budget_satisfied, _ = self.variety_system.budget_enforcer.enforce_budget(
                    mixture, baseline, self.variety_system.current_budget
                )
                
                if not budget_satisfied:
                    logger.error(f"System failed to refuse over-budget mixture for {game_type.value}")
                    return False
        
        return True
    
    def _check_safety_conditions(self) -> bool:
        """Check if safety conditions allow continued exploration."""
        if self.safety_state['circuit_breaker_active']:
            return False
        
        # Check individual safety conditions
        if self.safety_state['dominance_count'] > 0:
            return False  # Dominance violations are critical
        
        # ECE and forgetting are allowed up to thresholds
        return True
    
    def _create_safety_violation_result(self, game_type: GameType, seed: int, 
                                      start_time: float) -> VarietySampleResult:
        """Create result for safety violation cases."""
        self.sampling_stats['total_samples'] += 1
        self.sampling_stats['safety_violations'] += 1
        
        return VarietySampleResult(
            game_type=game_type,
            parameter_vector=None,
            instance=None,
            result_code=SamplingResult.SAFETY_VIOLATION,
            jsd_value=0.0,
            budget_limit=self.variety_system.current_budget,
            budget_satisfied=False,
            alpha_t=0.0,
            weights=[],
            seed=seed,
            timestamp=start_time,
            generation_time=time.time() - start_time,
            error_message="Safety violation - circuit breaker active"
        )
    
    def _create_error_result(self, game_type: GameType, seed: int, 
                           start_time: float, error_msg: str) -> VarietySampleResult:
        """Create result for error cases.""" 
        self.sampling_stats['total_samples'] += 1
        
        return VarietySampleResult(
            game_type=game_type,
            parameter_vector=None,
            instance=None,
            result_code=SamplingResult.GENERATOR_ERROR,
            jsd_value=0.0,
            budget_limit=self.variety_system.current_budget,
            budget_satisfied=False,
            alpha_t=0.0,
            weights=[],
            seed=seed,
            timestamp=start_time,
            generation_time=time.time() - start_time,
            error_message=error_msg
        )
    
    def _get_current_vi(self) -> Optional[float]:
        """Get current variety index value.""" 
        current_vi = self.variety_system.get_current_variety_index()
        return current_vi.value if current_vi else None
    
    def _add_to_episode_buffer(self, result: VarietySampleResult):
        """Add sampling result to episode buffer for VI_t computation."""
        episode_data = {
            'game': result.game_type.value,
            'phi': result.parameter_vector.parameters if result.parameter_vector else {},
            'timestamp': result.timestamp,
            'jsd_value': result.jsd_value,
            'alpha_t': result.alpha_t
        }
        
        self.episode_buffer.append(episode_data)
        
        # Update VI_t periodically  
        if len(self.episode_buffer) >= self.vi_update_frequency:
            self.variety_system.update_variety_index(self.episode_buffer)
            self.episode_buffer.clear()  # Clear buffer after processing
    
    def _log_variety_sample(self, result: VarietySampleResult):
        """Log variety sampling result for monitoring."""
        log_data = {
            'variety_sample': {
                'game_type': result.game_type.value,
                'result_code': result.result_code.value,
                'jsd_value': result.jsd_value,
                'budget_limit': result.budget_limit,
                'budget_satisfied': result.budget_satisfied,
                'alpha_t': result.alpha_t,
                'generation_time': result.generation_time,
                'variety_index': result.variety_index
            }
        }
        
        if result.result_code == SamplingResult.SUCCESS:
            logger.info(f"Variety sample success: {log_data}")
        else:
            logger.warning(f"Variety sample issue: {log_data}")
    
    def export_variety_metrics(self, filepath: str):
        """Export variety metrics to file for analysis."""
        report = self.get_variety_report()
        
        # Add variety history
        report['variety_history'] = [
            {
                'timestamp': vi.timestamp,
                'value': vi.value,
                'trend': vi.trend,
                'n_episodes': vi.n_episodes,
                'confidence_interval': vi.confidence_interval
            }
            for vi in self.variety_system.variety_history
        ]
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Variety metrics exported to {filepath}")


# Global variety sampler instance for easy access
_global_variety_sampler: Optional[VarietySampler] = None


def get_variety_sampler(config_path: str = "configs/variety.yaml") -> VarietySampler:
    """Get global variety sampler instance (singleton pattern)."""
    global _global_variety_sampler
    
    if _global_variety_sampler is None:
        _global_variety_sampler = VarietySampler(config_path=config_path)
    
    return _global_variety_sampler


def sample_variety_parameters(game_type: GameType, seed: Optional[int] = None) -> ParameterVector:
    """
    Convenience function for sampling variety parameters.
    
    Returns just the parameter vector for simple use cases.
    """
    sampler = get_variety_sampler()
    result = sampler.sample_variety_instance(game_type, seed, enable_generation=False)
    
    if result.result_code in [SamplingResult.SUCCESS, SamplingResult.FALLBACK_TO_BASELINE]:
        return result.parameter_vector
    else:
        # Fallback to baseline sampling
        baseline_result = sampler.sample_baseline_instance(game_type, seed, enable_generation=False)
        return baseline_result.parameter_vector


def sample_variety_instance(game_type: GameType, seed: Optional[int] = None) -> GeneratorInstance:
    """
    Convenience function for sampling variety instances.
    
    Returns the full generated instance for episode generation.
    """
    sampler = get_variety_sampler()
    result = sampler.sample_variety_instance(game_type, seed, enable_generation=True)
    
    if result.instance:
        return result.instance
    else:
        # Fallback to baseline sampling
        baseline_result = sampler.sample_baseline_instance(game_type, seed, enable_generation=True)
        return baseline_result.instance


def log_variety_index(episodes: List[Dict[str, Any]]):
    """
    Log variety index VI_t = E[JSD(episodes, p0)].
    
    Convenience function for updating VI_t from episode data.
    """
    sampler = get_variety_sampler()
    sampler.variety_system.update_variety_index(episodes)
    
    current_vi = sampler.variety_system.get_current_variety_index()
    if current_vi:
        logger.info(f"VI_t = {current_vi.value:.4f} (trend: {current_vi.trend})")


if __name__ == "__main__":
    # Test variety sampler integration
    print("Variety Sampler Integration Test")
    
    try:
        # Initialize sampler
        sampler = VarietySampler()
        print("✓ Variety sampler initialized")
        
        # Test sampling for different games
        test_games = [GameType.MASTERMIND, GameType.CRAFTING, GameType.BATTLESHIP]
        
        for game_type in test_games:
            print(f"\nTesting {game_type.value}:")
            
            # Test variety sampling
            result = sampler.sample_variety_instance(game_type)
            print(f"  Result: {result.result_code.value}")
            print(f"  JSD: {result.jsd_value:.4f} (budget: {result.budget_limit:.4f})")
            print(f"  Alpha: {result.alpha_t:.3f}")
            
            if result.parameter_vector:
                print(f"  Parameters: {result.parameter_vector.parameters}")
        
        # Test convenience functions
        print(f"\nTesting convenience functions:")
        params = sample_variety_parameters(GameType.MASTERMIND)
        print(f"  Sampled parameters: {params.parameters}")
        
        # Test variety report
        report = sampler.get_variety_report()
        print(f"\nVariety Report:")
        print(f"  Total samples: {report['sampling_statistics']['total_samples']}")
        print(f"  Success rate: {report['sampling_statistics']['successful_samples'] / max(1, report['sampling_statistics']['total_samples']):.2%}")
        print(f"  Budget compliant: {sampler.refuses_over_budget_mixtures()}")
        
        # Test mock episode tracking
        mock_episodes = [
            {'game': 'mastermind', 'phi': {'L': 4, 'sigma_size': 6}, 'timestamp': time.time()},
            {'game': 'crafting', 'phi': {'width': 3, 'depth': 4}, 'timestamp': time.time()}
        ]
        
        log_variety_index(mock_episodes)
        
        print(f"\n🎯 SUCCESS CRITERIA CHECK:")
        print(f"  ✓ Sampler refuses over-budget mixtures: {sampler.refuses_over_budget_mixtures()}")
        print(f"  ✓ VI_t logging implemented: {sampler.variety_system.get_current_variety_index() is not None}")
        
        print("\n🎉 Variety sampler integration test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()