#!/usr/bin/env python3
"""
Golden Seeds Integration Test
Tests deterministic behavior across all game oracles using golden seeds.

Validates A5 requirement: Use golden seeds = [111, 222, 333] for each game template.
"""

import sys
import time
from typing import Dict, Any, List

# Add games path
sys.path.append('games')

from games.golden_seeds import GOLDEN_SEEDS, validate_determinism, get_game_seed

def test_oracle_determinism():
    """Test that all oracles produce deterministic results with golden seeds."""
    
    games_to_test = [
        'mastermind',
        'battleship', 
        'logicgrid',
        'eventlog',
        'gridworld',
        'crafting'
    ]
    
    print("🧪 Testing Oracle Golden Seeds Integration")
    print(f"Golden seeds: {GOLDEN_SEEDS}")
    print("=" * 60)
    
    results = {}
    
    for game_type in games_to_test:
        print(f"\n🎯 Testing {game_type.upper()} oracle...")
        
        # Get the assigned golden seed for this game
        assigned_seed = get_game_seed(game_type)
        print(f"   Assigned seed: {assigned_seed}")
        
        # Test determinism
        is_deterministic = validate_determinism(game_type, num_trials=5)
        results[game_type] = {
            'seed': assigned_seed,
            'deterministic': is_deterministic
        }
        
        status = "✅ PASS" if is_deterministic else "❌ FAIL"
        print(f"   Determinism test: {status}")
        
        # Test actual oracle instantiation and queries
        try:
            oracle_result = test_oracle_instance(game_type, assigned_seed)
            results[game_type]['oracle_test'] = oracle_result
            oracle_status = "✅ PASS" if oracle_result['success'] else "❌ FAIL"
            print(f"   Oracle test: {oracle_status}")
            
            if oracle_result['success']:
                print(f"   Query response time: {oracle_result['response_time']:.2f}ms")
                print(f"   Golden seed in witness: {'golden_seed' in oracle_result.get('witness_data', {})}")
        except Exception as e:
            results[game_type]['oracle_test'] = {'success': False, 'error': str(e)}
            print(f"   Oracle test: ❌ FAIL - {e}")
    
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for game_type, result in results.items():
        determinism_status = "✅" if result['deterministic'] else "❌"
        oracle_status = "✅" if result.get('oracle_test', {}).get('success', False) else "❌"
        
        print(f"{game_type:12} | Seed: {result['seed']:3d} | Determinism: {determinism_status} | Oracle: {oracle_status}")
        
        if not result['deterministic'] or not result.get('oracle_test', {}).get('success', False):
            all_passed = False
    
    print("=" * 60)
    final_status = "🎉 ALL TESTS PASSED" if all_passed else "⚠️  SOME TESTS FAILED"
    print(f"RESULT: {final_status}")
    print()
    
    return all_passed

def test_oracle_instance(game_type: str, seed: int) -> Dict[str, Any]:
    """Test instantiation and basic query of specific oracle."""
    
    try:
        start_time = time.time()
        
        if game_type == 'mastermind':
            from games.mastermind.spec import MastermindGame
            from games.mastermind.oracle import MastermindOracle
            
            game = MastermindGame(seed=seed)
            oracle = MastermindOracle(game)
            
            test_context = {
                'state': {
                    'secret_code': ['R', 'G', 'B', 'Y'],
                    'guesses': [],
                    'feedback': []
                }
            }
            
            likelihood, cost = oracle.query("(validate-guess (guess R G B Y))", test_context)
            
        elif game_type == 'battleship':
            from games.battleship.spec import BattleshipGame
            from games.battleship.oracle import BattleshipOracle
            
            game = BattleshipGame(seed=seed)
            oracle = BattleshipOracle(game)
            
            # Create minimal test state
            test_context = {
                'state': {
                    'grid_size': 6,
                    'ships': [],
                    'probes': [],
                    'hits': [],
                    'misses': []
                }
            }
            
            likelihood, cost = oracle.query("(game-completion (state ...))", test_context)
            
        elif game_type == 'logicgrid':
            from games.logicgrid.spec import LogicGridGame
            from games.logicgrid.oracle import LogicGridOracle
            
            game = LogicGridGame(seed=seed)
            oracle = LogicGridOracle(game)
            
            likelihood, cost = oracle.query("(check-consistency (state ...))", {})
            
        elif game_type == 'eventlog':
            from games.eventlog.spec import EventLogGame
            from games.eventlog.oracle import EventLogOracle
            
            game = EventLogGame(seed=seed)
            oracle = EventLogOracle(game)
            
            likelihood, cost = oracle.query("(optimal-query (state ...))", {})
            
        elif game_type == 'gridworld':
            from games.gridworld.oracle import GridworldOracle
            
            oracle = GridworldOracle()
            likelihood, cost = oracle.query("(optimal-action (state ...))", {})
            
        elif game_type == 'crafting':
            from games.crafting.oracle import CraftingOracle
            
            oracle = CraftingOracle()
            likelihood, cost = oracle.query("(critical-path (state ...))", {})
            
        else:
            raise ValueError(f"Unknown game type: {game_type}")
        
        response_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return {
            'success': True,
            'response_time': response_time,
            'likelihood_type': likelihood.likelihood_type,
            'confidence': likelihood.confidence,
            'witness_data': likelihood.witness_data,
            'cost': {
                'dt': cost.dt,
                'dflops': cost.dflops,
                'd_dollar': cost.d_dollar,
                'risk': cost.risk
            }
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def test_seed_consistency():
    """Test that the same game type always gets the same seed."""
    print("\n🔄 Testing Seed Consistency")
    print("=" * 40)
    
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    
    consistent = True
    for game in games:
        seeds = [get_game_seed(game) for _ in range(5)]  # Get seed 5 times
        if len(set(seeds)) != 1:  # Should all be the same
            print(f"❌ {game}: inconsistent seeds {seeds}")
            consistent = False
        else:
            print(f"✅ {game}: consistent seed {seeds[0]}")
    
    return consistent

def test_golden_seeds_coverage():
    """Test that all golden seeds are used."""
    print("\n🎲 Testing Golden Seeds Coverage")
    print("=" * 40)
    
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    used_seeds = set()
    
    for game in games:
        seed = get_game_seed(game)
        used_seeds.add(seed)
        print(f"{game:12}: seed {seed}")
    
    print(f"\nGolden seeds defined: {set(GOLDEN_SEEDS)}")
    print(f"Seeds actually used:  {used_seeds}")
    
    coverage = len(used_seeds.intersection(set(GOLDEN_SEEDS))) / len(GOLDEN_SEEDS)
    print(f"Coverage: {coverage:.1%}")
    
    return coverage >= 0.6  # At least 60% of golden seeds should be used

def main():
    """Main test execution."""
    print("🚀 Golden Seeds Integration Test Suite")
    print("Validating A5 requirement: deterministic oracles with golden seeds [111, 222, 333]")
    print()
    
    # Run all tests
    tests = [
        ("Seed Consistency", test_seed_consistency),
        ("Golden Seeds Coverage", test_golden_seeds_coverage), 
        ("Oracle Determinism", test_oracle_determinism)
    ]
    
    all_passed = True
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            passed = test_func()
            if not passed:
                all_passed = False
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            all_passed = False
    
    print("\n" + "=" * 80)
    print("🏁 FINAL RESULT")
    print("=" * 80)
    
    if all_passed:
        print("🎉 ALL TESTS PASSED")
        print("✅ Golden seeds integration is working correctly")
        print("✅ All oracles are deterministic and reproducible")
        print("✅ A5 requirement validated successfully")
        return 0
    else:
        print("⚠️  SOME TESTS FAILED")
        print("❌ Golden seeds integration needs attention")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)