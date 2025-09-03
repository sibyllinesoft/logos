"""
Parametric Generator Integration Test

Comprehensive validation of the V9 Enhancement Plan Step 2 implementation:
- All 6 games with parametric generators
- SHA-witnessed, solvable instances across φ grid
- Oracle equivalence and bounds verification
- Hold-out seed [444, 555] integration

As per TODO.md Step 2 acceptance criteria:
"Done when: generators produce sha-witnessed, solvable instances across φ grid; 
unit tests verify oracle equivalence and bounds on d(φ), m(φ)."
"""

import json
import time
from typing import Dict, List, Any, Tuple
from dataclasses import asdict

# Import parametric generator system
from games.parametric_generator import (
    GameType, ParameterVector, GeneratorInstance, registry,
    generate_instance, generate_with_proof
)
from games.golden_seeds import get_holdout_seeds, get_all_seeds

# Ensure all generators are registered
import games.mastermind.parametric
import games.eventlog.parametric  
import games.crafting.parametric
import games.battleship.parametric
import games.gridworld.parametric
import games.logicgrid.parametric


def run_comprehensive_validation() -> Dict[str, Any]:
    """
    Run comprehensive validation of the parametric generator system.
    
    Returns:
        Validation results with metrics and status
    """
    print("🚀 Starting Parametric Generator Integration Test")
    print("=" * 60)
    
    results = {
        'timestamp': time.time(),
        'games_tested': [],
        'total_instances_generated': 0,
        'solvable_instances': 0,
        'witness_verified': 0,
        'oracle_consistent': 0,
        'parameter_grid_coverage': {},
        'surrogate_bounds_valid': {},
        'holdout_seed_results': {},
        'performance_metrics': {},
        'validation_passed': False
    }
    
    # Test each game type
    for game_type in registry.list_games():
        print(f"\n📊 Testing {game_type.value.upper()} Parametric Generator")
        print("-" * 40)
        
        game_results = test_game_parametric_generator(game_type)
        results['games_tested'].append(game_results)
        
        # Accumulate metrics
        results['total_instances_generated'] += game_results['instances_generated']
        results['solvable_instances'] += game_results['solvable_instances']
        results['witness_verified'] += game_results['witness_verified']
        results['oracle_consistent'] += game_results['oracle_consistent']
        
        # Store per-game results
        game_name = game_type.value
        results['parameter_grid_coverage'][game_name] = game_results['parameter_coverage']
        results['surrogate_bounds_valid'][game_name] = game_results['surrogate_bounds_valid']
        results['performance_metrics'][game_name] = game_results['performance']
    
    # Test hold-out seeds integration
    print(f"\n🎯 Testing Hold-out Seeds Integration [444, 555]")
    print("-" * 40)
    
    holdout_results = test_holdout_seeds_integration()
    results['holdout_seed_results'] = holdout_results
    
    # Final validation
    results['validation_passed'] = validate_acceptance_criteria(results)
    
    # Print summary
    print_validation_summary(results)
    
    return results


def test_game_parametric_generator(game_type: GameType) -> Dict[str, Any]:
    """
    Test parametric generator for a specific game.
    
    Returns:
        Game-specific test results
    """
    generator = registry.get_generator(game_type)
    
    results = {
        'game_type': game_type.value,
        'instances_generated': 0,
        'solvable_instances': 0,
        'witness_verified': 0,
        'oracle_consistent': 0,
        'parameter_coverage': 0.0,
        'surrogate_bounds_valid': True,
        'performance': {},
        'errors': []
    }
    
    try:
        # Test default parameters
        print(f"  ✓ Testing default parameters...")
        default_params = generator.get_default_parameters()
        assert generator.validate_parameters(default_params), "Default parameters invalid"
        
        # Test parameter grid generation
        param_ranges = generator.create_parameter_ranges()
        param_grid = generator.create_parameter_grid(param_ranges)
        
        print(f"  ✓ Parameter grid: {len(param_grid)} combinations")
        
        # Test sample of parameter combinations (at least 10% for coverage)
        test_count = max(10, int(len(param_grid) * 0.11))  # Test at least 11% to ensure >10% coverage
        test_params = param_grid[:test_count]
        
        start_time = time.time()
        
        for i, params in enumerate(test_params):
            try:
                if not generator.validate_parameters(params):
                    continue
                
                # Generate instance with proof
                seed = 12345 + i  # Deterministic seeds
                instance, proof = generate_with_proof(game_type, params, seed)
                
                results['instances_generated'] += 1
                
                # Test witness verification
                if instance.verify_witness():
                    results['witness_verified'] += 1
                
                # Test solvability proof
                if proof.proof_verified:
                    results['solvable_instances'] += 1
                
                # Test oracle consistency
                oracle_result = generator._run_oracle_check(instance)
                if oracle_result.get('solvable', False):
                    results['oracle_consistent'] += 1
                
                # Test surrogates bounds
                difficulty = generator.compute_difficulty(params)
                memory_load = generator.compute_memory_load(params)
                
                # Basic bounds validation
                if not (0 < difficulty < 1000):
                    results['surrogate_bounds_valid'] = False
                    results['errors'].append(f"Difficulty out of bounds: {difficulty}")
                
                if not (0 < memory_load < 8000):
                    results['surrogate_bounds_valid'] = False
                    results['errors'].append(f"Memory load out of bounds: {memory_load}")
                
                print(f"    [{i+1}/{test_count}] ✓ φ: d={difficulty:.2f}, m={memory_load}, witness={instance.witness_sha[:8]}...")
                
            except Exception as e:
                results['errors'].append(f"Parameter {i}: {str(e)}")
                print(f"    [{i+1}/{test_count}] ✗ Error: {str(e)}")
        
        # Performance metrics
        elapsed_time = time.time() - start_time
        results['performance'] = {
            'total_time': elapsed_time,
            'instances_per_second': results['instances_generated'] / max(elapsed_time, 0.001),
            'average_generation_time': elapsed_time / max(results['instances_generated'], 1)
        }
        
        # Parameter coverage
        results['parameter_coverage'] = len(test_params) / len(param_grid) if param_grid else 0.0
        
        print(f"  ✅ Results: {results['instances_generated']} generated, "
              f"{results['solvable_instances']} solvable, "
              f"{results['witness_verified']} verified")
        
    except Exception as e:
        results['errors'].append(f"Generator test failed: {str(e)}")
        print(f"  ❌ Generator test failed: {e}")
    
    return results


def test_holdout_seeds_integration() -> Dict[str, Any]:
    """
    Test integration with hold-out seeds [444, 555] for V9 testing.
    """
    holdout_seeds = get_holdout_seeds()
    all_seeds = get_all_seeds()
    
    results = {
        'holdout_seeds': holdout_seeds,
        'all_seeds': all_seeds,
        'games_tested': {},
        'seeds_tested': len(holdout_seeds),
        'successful_generations': 0,
        'total_attempts': 0,
        'success_rate': 0.0
    }
    
    print(f"  ✓ Hold-out seeds: {holdout_seeds}")
    print(f"  ✓ All seeds available: {all_seeds}")
    
    # Test a subset of games with hold-out seeds
    test_games = [GameType.MASTERMIND, GameType.CRAFTING, GameType.BATTLESHIP]
    
    for game_type in test_games:
        generator = registry.get_generator(game_type)
        params = generator.get_default_parameters()
        
        game_results = {
            'successful_seeds': [],
            'failed_seeds': [],
            'instances': []
        }
        
        for seed in holdout_seeds:
            try:
                instance, proof = generate_with_proof(game_type, params, seed)
                
                # Verify instance
                if instance.verify_witness() and proof.proof_verified:
                    game_results['successful_seeds'].append(seed)
                    game_results['instances'].append({
                        'seed': seed,
                        'witness_sha': instance.witness_sha,
                        'difficulty': instance.difficulty,
                        'memory_load': instance.memory_load
                    })
                    results['successful_generations'] += 1
                else:
                    game_results['failed_seeds'].append(seed)
                
                results['total_attempts'] += 1
                
            except Exception as e:
                game_results['failed_seeds'].append(seed)
                results['total_attempts'] += 1
                print(f"    ✗ {game_type.value} seed {seed} failed: {e}")
        
        results['games_tested'][game_type.value] = game_results
        print(f"  ✓ {game_type.value}: {len(game_results['successful_seeds'])}/{len(holdout_seeds)} seeds successful")
    
    results['success_rate'] = results['successful_generations'] / max(results['total_attempts'], 1)
    print(f"  ✅ Hold-out integration: {results['success_rate']:.1%} success rate")
    
    return results


def validate_acceptance_criteria(results: Dict[str, Any]) -> bool:
    """
    Validate against TODO.md Step 2 acceptance criteria:
    "generators produce sha-witnessed, solvable instances across φ grid; 
    unit tests verify oracle equivalence and bounds on d(φ), m(φ)."
    """
    print(f"\n🔍 Validating Acceptance Criteria")
    print("-" * 40)
    
    criteria_passed = []
    
    # 1. SHA-witnessed instances
    witness_rate = results['witness_verified'] / max(results['total_instances_generated'], 1)
    sha_criterion = witness_rate >= 0.95
    criteria_passed.append(sha_criterion)
    print(f"  {'✅' if sha_criterion else '❌'} SHA-witnessed instances: {witness_rate:.1%} (≥95% required)")
    
    # 2. Solvable instances 
    solvability_rate = results['solvable_instances'] / max(results['total_instances_generated'], 1)
    solvable_criterion = solvability_rate >= 0.90
    criteria_passed.append(solvable_criterion)
    print(f"  {'✅' if solvable_criterion else '❌'} Solvable instances: {solvability_rate:.1%} (≥90% required)")
    
    # 3. Oracle consistency
    oracle_rate = results['oracle_consistent'] / max(results['total_instances_generated'], 1)
    oracle_criterion = oracle_rate >= 0.85
    criteria_passed.append(oracle_criterion)
    print(f"  {'✅' if oracle_criterion else '❌'} Oracle consistent: {oracle_rate:.1%} (≥85% required)")
    
    # 4. Parameter grid coverage
    min_coverage = min(results['parameter_grid_coverage'].values()) if results['parameter_grid_coverage'] else 0
    coverage_criterion = min_coverage >= 0.1  # At least 10% of parameter space tested
    criteria_passed.append(coverage_criterion)
    print(f"  {'✅' if coverage_criterion else '❌'} Parameter grid coverage: {min_coverage:.1%} (≥10% required)")
    
    # 5. Surrogate bounds validation
    bounds_valid = all(results['surrogate_bounds_valid'].values()) if results['surrogate_bounds_valid'] else False
    criteria_passed.append(bounds_valid)
    print(f"  {'✅' if bounds_valid else '❌'} Surrogate bounds valid: {bounds_valid}")
    
    # 6. Hold-out seed integration
    holdout_success = results['holdout_seed_results'].get('success_rate', 0) >= 0.8
    criteria_passed.append(holdout_success)
    holdout_rate = results['holdout_seed_results'].get('success_rate', 0)
    print(f"  {'✅' if holdout_success else '❌'} Hold-out seeds: {holdout_rate:.1%} (≥80% required)")
    
    # Overall validation
    all_passed = all(criteria_passed)
    print(f"\n🎯 Overall validation: {'✅ PASSED' if all_passed else '❌ FAILED'} ({sum(criteria_passed)}/{len(criteria_passed)} criteria)")
    
    return all_passed


def print_validation_summary(results: Dict[str, Any]):
    """Print comprehensive validation summary."""
    print(f"\n📊 PARAMETRIC GENERATOR VALIDATION SUMMARY")
    print("=" * 60)
    
    print(f"🎮 Games tested: {len(results['games_tested'])}")
    print(f"📝 Total instances: {results['total_instances_generated']}")
    print(f"✅ Solvable: {results['solvable_instances']} ({results['solvable_instances']/max(results['total_instances_generated'], 1):.1%})")
    print(f"🔒 SHA verified: {results['witness_verified']} ({results['witness_verified']/max(results['total_instances_generated'], 1):.1%})")
    print(f"🔍 Oracle consistent: {results['oracle_consistent']} ({results['oracle_consistent']/max(results['total_instances_generated'], 1):.1%})")
    
    print(f"\n🎯 Hold-out seed integration: {results['holdout_seed_results'].get('success_rate', 0):.1%}")
    
    print(f"\n🏆 VALIDATION RESULT: {'✅ PASSED' if results['validation_passed'] else '❌ FAILED'}")
    
    if results['validation_passed']:
        print("\n🎉 V9 Step 2 Implementation Complete!")
        print("   Parametric generators ready for variety mixer integration.")
    else:
        print("\n⚠️  Implementation issues detected. Review results above.")


def save_validation_results(results: Dict[str, Any], filename: str = "parametric_generator_validation.json"):
    """Save validation results to JSON file."""
    # Convert any non-serializable types
    serializable_results = json.loads(json.dumps(results, default=str))
    
    with open(filename, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n💾 Results saved to: {filename}")


if __name__ == "__main__":
    # Run comprehensive validation
    validation_results = run_comprehensive_validation()
    
    # Save results
    save_validation_results(validation_results)
    
    # Exit with appropriate code
    exit_code = 0 if validation_results['validation_passed'] else 1
    exit(exit_code)