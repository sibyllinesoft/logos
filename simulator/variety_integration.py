"""
Variety System Integration Module for V9 Enhancement Plan Step 3

Ensures all parametric generators are registered and available for variety sampling.
Integrates variety distribution system with the complete game ecosystem.

Validates that all 6 games have:
- Parametric generators registered
- Compatible with variety distribution system  
- Proper φ parameter vector definitions
- Working d(φ) and m(φ) surrogates

Integration Points:
- games.parametric_generator registry
- simulator.variety_distributions system
- Episode generation pipeline compatibility
"""

import logging
from typing import Dict, List, Any, Optional, Set
from pathlib import Path

# Import all game parametric generators to ensure registration
from games.mastermind.parametric import MastermindParametricGenerator
from games.eventlog.parametric import EventLogParametricGenerator  
from games.crafting.parametric import CraftingParametricGenerator
from games.battleship.parametric import BattleshipParametricGenerator
from games.gridworld.parametric import GridworldParametricGenerator
from games.logicgrid.parametric import LogicGridParametricGenerator

from games.parametric_generator import GameType, ParameterVector, registry
from simulator.variety_distributions import VarietyDistributionSystem
from simulator.variety_sampler import VarietySampler


logger = logging.getLogger(__name__)


class VarietyIntegrationValidator:
    """
    Validates variety system integration with parametric generators.
    
    Ensures all components are properly connected and functional.
    """
    
    def __init__(self):
        self.required_games = {
            GameType.MASTERMIND,
            GameType.EVENTLOG, 
            GameType.CRAFTING,
            GameType.BATTLESHIP,
            GameType.GRIDWORLD,
            GameType.LOGICGRID
        }
        
        self.validation_results = {}
    
    def validate_complete_integration(self) -> Dict[str, Any]:
        """
        Run complete integration validation.
        
        Returns comprehensive validation report.
        """
        logger.info("Starting variety system integration validation")
        
        results = {
            'parametric_generators': self._validate_parametric_generators(),
            'variety_distributions': self._validate_variety_distributions(),
            'variety_sampler': self._validate_variety_sampler(),
            'cross_system_compatibility': self._validate_cross_system(),
            'success_criteria': self._validate_success_criteria(),
            'overall_status': 'unknown'
        }
        
        # Determine overall status
        all_passed = all(
            result.get('status') == 'pass' 
            for result in results.values() 
            if isinstance(result, dict) and 'status' in result
        )
        
        results['overall_status'] = 'pass' if all_passed else 'fail'
        
        logger.info(f"Integration validation completed: {results['overall_status']}")
        return results
    
    def _validate_parametric_generators(self) -> Dict[str, Any]:
        """Validate all parametric generators are registered and functional."""
        logger.info("Validating parametric generators")
        
        result = {
            'status': 'pass',
            'registered_games': [],
            'missing_games': [],
            'validation_errors': [],
            'parameter_validation': {}
        }
        
        try:
            # Check registry has all required games
            registered_games = set(registry.list_games())
            result['registered_games'] = [gt.value for gt in registered_games]
            
            missing_games = self.required_games - registered_games
            result['missing_games'] = [gt.value for gt in missing_games]
            
            if missing_games:
                result['status'] = 'fail'
                result['validation_errors'].append(f"Missing generators: {missing_games}")
            
            # Validate each generator
            for game_type in registered_games:
                if game_type in self.required_games:
                    param_result = self._validate_game_parameters(game_type)
                    result['parameter_validation'][game_type.value] = param_result
                    
                    if not param_result['valid']:
                        result['status'] = 'fail'
            
        except Exception as e:
            result['status'] = 'fail'
            result['validation_errors'].append(f"Generator validation error: {e}")
            logger.error(f"Parametric generator validation failed: {e}")
        
        return result
    
    def _validate_game_parameters(self, game_type: GameType) -> Dict[str, Any]:
        """Validate parameter vector structure for a specific game."""
        try:
            generator = registry.get_generator(game_type)
            
            # Get default parameters
            default_params = generator.get_default_parameters()
            
            # Validate parameter vector structure
            validation_result = {
                'valid': True,
                'game_type': game_type.value,
                'parameters': list(default_params.parameters.keys()),
                'validation_passed': generator.validate_parameters(default_params),
                'surrogate_d_phi': None,
                'surrogate_m_phi': None,
                'errors': []
            }
            
            # Test surrogates
            try:
                d_phi = generator.compute_difficulty(default_params)
                m_phi = generator.compute_memory_load(default_params)
                
                validation_result['surrogate_d_phi'] = d_phi
                validation_result['surrogate_m_phi'] = m_phi
                
                if d_phi <= 0 or m_phi <= 0:
                    validation_result['valid'] = False
                    validation_result['errors'].append("Invalid surrogate values")
                    
            except Exception as e:
                validation_result['valid'] = False
                validation_result['errors'].append(f"Surrogate computation failed: {e}")
            
            # Test parameter generation
            try:
                test_seed = 12345
                instance = generator.generate_instance(default_params, test_seed)
                
                if not instance.verify_witness():
                    validation_result['valid'] = False
                    validation_result['errors'].append("Witness verification failed")
                    
            except Exception as e:
                validation_result['valid'] = False
                validation_result['errors'].append(f"Instance generation failed: {e}")
            
            return validation_result
            
        except Exception as e:
            return {
                'valid': False,
                'game_type': game_type.value,
                'parameters': [],
                'errors': [f"Parameter validation failed: {e}"]
            }
    
    def _validate_variety_distributions(self) -> Dict[str, Any]:
        """Validate variety distribution system functionality."""
        logger.info("Validating variety distribution system")
        
        result = {
            'status': 'pass',
            'config_loaded': False,
            'baseline_distributions': {},
            'expansion_families': {},
            'jsd_computation': {},
            'errors': []
        }
        
        try:
            # Load variety system
            variety_system = VarietyDistributionSystem()
            result['config_loaded'] = True
            
            # Check baseline distributions
            for game_type in self.required_games:
                if game_type in variety_system.baseline_distributions:
                    baseline = variety_system.baseline_distributions[game_type]
                    
                    # Test sampling
                    samples = baseline.sample(3, seed=12345)
                    result['baseline_distributions'][game_type.value] = {
                        'available': True,
                        'sample_count': len(samples),
                        'sample_valid': all(baseline.validate_parameter_vector(s) for s in samples)
                    }
                else:
                    result['baseline_distributions'][game_type.value] = {
                        'available': False,
                        'error': 'Baseline distribution not found'
                    }
                    result['status'] = 'fail'
            
            # Check expansion families
            expansion_count = len(variety_system.expansion_families)
            result['expansion_families'] = {
                'count': expansion_count,
                'families': list(variety_system.expansion_families.keys())
            }
            
            if expansion_count == 0:
                result['status'] = 'fail'
                result['errors'].append("No expansion families configured")
            
            # Test JSD computation
            if len(variety_system.baseline_distributions) >= 2:
                game_types = list(variety_system.baseline_distributions.keys())[:2]
                baseline1 = variety_system.baseline_distributions[game_types[0]]
                baseline2 = variety_system.baseline_distributions[game_types[1]]
                
                try:
                    jsd_result = variety_system.jsd_computer.compute_jsd(baseline1, baseline2)
                    result['jsd_computation'] = {
                        'functional': True,
                        'test_jsd_value': jsd_result.jsd_value,
                        'convergence': jsd_result.convergence_achieved,
                        'n_samples': jsd_result.n_samples
                    }
                except Exception as e:
                    result['jsd_computation'] = {
                        'functional': False,
                        'error': str(e)
                    }
                    result['status'] = 'fail'
                    
        except Exception as e:
            result['status'] = 'fail'
            result['errors'].append(f"Variety distribution validation failed: {e}")
            logger.error(f"Variety distribution validation failed: {e}")
        
        return result
    
    def _validate_variety_sampler(self) -> Dict[str, Any]:
        """Validate variety sampler integration."""
        logger.info("Validating variety sampler")
        
        result = {
            'status': 'pass',
            'sampler_initialized': False,
            'sampling_tests': {},
            'safety_features': {},
            'errors': []
        }
        
        try:
            # Initialize sampler
            sampler = VarietySampler()
            result['sampler_initialized'] = True
            
            # Test sampling for each game
            for game_type in self.required_games:
                try:
                    sample_result = sampler.sample_variety_instance(
                        game_type, seed=12345, enable_generation=False
                    )
                    
                    result['sampling_tests'][game_type.value] = {
                        'successful': sample_result.result_code.value in ['success', 'fallback_to_baseline'],
                        'result_code': sample_result.result_code.value,
                        'jsd_value': sample_result.jsd_value,
                        'budget_satisfied': sample_result.budget_satisfied
                    }
                    
                except Exception as e:
                    result['sampling_tests'][game_type.value] = {
                        'successful': False,
                        'error': str(e)
                    }
                    result['status'] = 'fail'
            
            # Test safety features
            refuses_over_budget = sampler.refuses_over_budget_mixtures()
            result['safety_features'] = {
                'refuses_over_budget_mixtures': refuses_over_budget,
                'safety_monitoring_enabled': sampler.enable_safety_monitoring,
                'circuit_breaker_available': 'circuit_breaker_active' in sampler.safety_state
            }
            
            if not refuses_over_budget:
                result['status'] = 'fail'
                result['errors'].append("Sampler does not refuse over-budget mixtures")
                
        except Exception as e:
            result['status'] = 'fail'
            result['errors'].append(f"Variety sampler validation failed: {e}")
            logger.error(f"Variety sampler validation failed: {e}")
        
        return result
    
    def _validate_cross_system(self) -> Dict[str, Any]:
        """Validate cross-system compatibility and integration."""
        logger.info("Validating cross-system compatibility")
        
        result = {
            'status': 'pass',
            'parameter_compatibility': {},
            'generator_variety_compatibility': {},
            'end_to_end_test': {},
            'errors': []
        }
        
        try:
            # Test parameter vector compatibility across systems
            for game_type in self.required_games:
                if game_type not in registry._generators:
                    continue
                    
                generator = registry.get_generator(game_type)
                default_params = generator.get_default_parameters()
                
                # Test if variety system can handle these parameters
                try:
                    variety_system = VarietyDistributionSystem()
                    if game_type in variety_system.baseline_distributions:
                        baseline = variety_system.baseline_distributions[game_type]
                        
                        # Test parameter compatibility
                        compatible = baseline.validate_parameter_vector(default_params)
                        log_prob = baseline.log_prob(default_params)
                        
                        result['parameter_compatibility'][game_type.value] = {
                            'compatible': compatible,
                            'log_prob_finite': log_prob != float('-inf'),
                            'log_prob_value': log_prob if log_prob != float('-inf') else None
                        }
                        
                        if not compatible:
                            result['status'] = 'fail'
                            result['errors'].append(f"{game_type.value} parameter incompatibility")
                    else:
                        result['parameter_compatibility'][game_type.value] = {
                            'compatible': False,
                            'error': 'No baseline distribution for game type'
                        }
                        result['status'] = 'fail'
                        
                except Exception as e:
                    result['parameter_compatibility'][game_type.value] = {
                        'compatible': False,
                        'error': str(e)
                    }
                    result['status'] = 'fail'
            
            # End-to-end integration test
            try:
                from simulator.variety_sampler import sample_variety_parameters, sample_variety_instance
                
                # Test convenience functions
                test_game = GameType.MASTERMIND
                params = sample_variety_parameters(test_game, seed=12345)
                instance = sample_variety_instance(test_game, seed=12345)
                
                result['end_to_end_test'] = {
                    'parameters_sampled': params is not None,
                    'instance_generated': instance is not None,
                    'parameter_type_correct': isinstance(params, ParameterVector) if params else False,
                    'instance_witness_valid': instance.verify_witness() if instance else False
                }
                
                if not all(result['end_to_end_test'].values()):
                    result['status'] = 'fail'
                    result['errors'].append("End-to-end test failures")
                    
            except Exception as e:
                result['end_to_end_test'] = {'error': str(e)}
                result['status'] = 'fail'
                result['errors'].append(f"End-to-end test failed: {e}")
                
        except Exception as e:
            result['status'] = 'fail'
            result['errors'].append(f"Cross-system validation failed: {e}")
            logger.error(f"Cross-system validation failed: {e}")
        
        return result
    
    def _validate_success_criteria(self) -> Dict[str, Any]:
        """Validate TODO.md Step 3 success criteria."""
        logger.info("Validating TODO.md Step 3 success criteria")
        
        result = {
            'status': 'pass',
            'refuses_over_budget_mixtures': False,
            'logs_variety_index': False,
            'criteria_details': {},
            'errors': []
        }
        
        try:
            sampler = VarietySampler()
            
            # Success criterion 1: "sampler refuses over-budget mixtures"
            refuses_over_budget = sampler.refuses_over_budget_mixtures()
            result['refuses_over_budget_mixtures'] = refuses_over_budget
            result['criteria_details']['refuses_over_budget'] = {
                'implemented': True,
                'functional': refuses_over_budget,
                'validation_method': 'budget_enforcer.enforce_budget'
            }
            
            if not refuses_over_budget:
                result['status'] = 'fail'
                result['errors'].append("Does not refuse over-budget mixtures")
            
            # Success criterion 2: "logs VI_t = E[JSD(episodes, p0)]"
            variety_system = sampler.variety_system
            has_vi_logging = hasattr(variety_system, 'update_variety_index')
            can_get_vi = variety_system.get_current_variety_index() is not None
            
            # Test VI_t logging with mock episodes
            mock_episodes = [
                {'game': 'mastermind', 'phi': {'L': 4, 'sigma_size': 6}, 'timestamp': 12345}
            ]
            
            try:
                variety_system.update_variety_index(mock_episodes)
                vi_after_update = variety_system.get_current_variety_index()
                logs_vi = vi_after_update is not None
            except Exception as e:
                logs_vi = False
                result['errors'].append(f"VI_t logging failed: {e}")
            
            result['logs_variety_index'] = logs_vi
            result['criteria_details']['logs_variety_index'] = {
                'update_method_exists': has_vi_logging,
                'can_retrieve_vi': can_get_vi,
                'functional_logging': logs_vi,
                'vi_history_length': len(variety_system.variety_history)
            }
            
            if not logs_vi:
                result['status'] = 'fail'
                result['errors'].append("VI_t logging not functional")
            
            # Additional implementation checks
            result['criteria_details']['additional_checks'] = {
                'jsd_approximation_mc': hasattr(variety_system, 'jsd_computer'),
                'budget_enforcement': hasattr(variety_system, 'budget_enforcer'),
                'mixture_distributions': len(variety_system.mixture_distributions) == len(self.required_games),
                'baseline_distributions': len(variety_system.baseline_distributions) == len(self.required_games),
                'expansion_families': len(variety_system.expansion_families) > 0
            }
            
        except Exception as e:
            result['status'] = 'fail'
            result['errors'].append(f"Success criteria validation failed: {e}")
            logger.error(f"Success criteria validation failed: {e}")
        
        return result


def validate_variety_integration() -> bool:
    """
    Run complete variety integration validation.
    
    Returns True if all validation passes, False otherwise.
    """
    validator = VarietyIntegrationValidator()
    results = validator.validate_complete_integration()
    
    # Print results
    print("\n" + "="*60)
    print("VARIETY SYSTEM INTEGRATION VALIDATION REPORT")
    print("="*60)
    
    for section, section_result in results.items():
        if section == 'overall_status':
            continue
            
        if isinstance(section_result, dict) and 'status' in section_result:
            status_icon = "✓" if section_result['status'] == 'pass' else "❌"
            print(f"\n{status_icon} {section.upper().replace('_', ' ')}: {section_result['status'].upper()}")
            
            if section_result.get('errors'):
                for error in section_result['errors']:
                    print(f"   Error: {error}")
    
    # Overall status
    overall_status = results['overall_status']
    status_icon = "🎉" if overall_status == 'pass' else "💥"
    print(f"\n{status_icon} OVERALL STATUS: {overall_status.upper()}")
    
    # Success criteria summary
    success_criteria = results.get('success_criteria', {})
    if success_criteria:
        print(f"\n📋 TODO.md STEP 3 SUCCESS CRITERIA:")
        print(f"   • Refuses over-budget mixtures: {'✓' if success_criteria.get('refuses_over_budget_mixtures') else '❌'}")
        print(f"   • Logs VI_t = E[JSD(episodes, p0)]: {'✓' if success_criteria.get('logs_variety_index') else '❌'}")
    
    print("="*60)
    
    return overall_status == 'pass'


def register_all_parametric_generators():
    """
    Ensure all parametric generators are registered.
    
    This is called during module import to guarantee registration.
    """
    expected_generators = {
        GameType.MASTERMIND: MastermindParametricGenerator,
        GameType.EVENTLOG: EventLogParametricGenerator,
        GameType.CRAFTING: CraftingParametricGenerator,
        GameType.BATTLESHIP: BattleshipParametricGenerator,
        GameType.GRIDWORLD: GridworldParametricGenerator,
        GameType.LOGICGRID: LogicGridParametricGenerator
    }
    
    registered_count = 0
    
    for game_type, generator_class in expected_generators.items():
        if game_type not in registry._generators:
            try:
                generator_instance = generator_class()
                registry.register(generator_instance)
                registered_count += 1
                logger.info(f"Registered {game_type.value} parametric generator")
            except Exception as e:
                logger.error(f"Failed to register {game_type.value} generator: {e}")
        else:
            logger.debug(f"{game_type.value} generator already registered")
    
    if registered_count > 0:
        logger.info(f"Registered {registered_count} additional parametric generators")
    
    # Verify all required games are now registered
    registered_games = set(registry.list_games())
    required_games = set(expected_generators.keys())
    missing_games = required_games - registered_games
    
    if missing_games:
        logger.error(f"Missing parametric generators: {[gt.value for gt in missing_games]}")
        raise RuntimeError(f"Required generators not registered: {missing_games}")
    
    logger.info(f"All {len(required_games)} parametric generators confirmed registered")


# Auto-register all generators on module import
register_all_parametric_generators()


if __name__ == "__main__":
    # Run complete integration validation
    print("Variety System Integration Validation")
    success = validate_variety_integration()
    
    if success:
        print("\n🎯 All integration validation passed!")
        print("✓ Variety distribution system is ready for deployment")
    else:
        print("\n💥 Integration validation failed!")
        print("❌ Fix errors before proceeding with variety system deployment")
    
    exit(0 if success else 1)