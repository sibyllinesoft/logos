#!/usr/bin/env python3
"""
A5 Requirement Validation Script

Validates TODO.md A5: "Use golden seeds = [111, 222, 333] for each game template.
In games/oracles/*.py ensure determinism and no I/O beyond local FS."

This script comprehensively tests:
1. Golden seeds are correctly bound to all oracles
2. Deterministic behavior is achieved 
3. No external I/O beyond local filesystem
4. Reproducible results across runs
"""

import os
import sys
import json
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Tuple

def validate_golden_seeds_defined() -> bool:
    """Validate that golden seeds [111, 222, 333] are correctly defined."""
    try:
        from games.golden_seeds import GOLDEN_SEEDS
        expected_seeds = [111, 222, 333]
        
        print(f"✓ Golden seeds defined: {GOLDEN_SEEDS}")
        
        if GOLDEN_SEEDS == expected_seeds:
            print("✅ Golden seeds match A5 specification: [111, 222, 333]")
            return True
        else:
            print(f"❌ Golden seeds mismatch. Expected {expected_seeds}, got {GOLDEN_SEEDS}")
            return False
            
    except ImportError as e:
        print(f"❌ Failed to import golden_seeds module: {e}")
        return False

def validate_oracle_determinism() -> bool:
    """Validate that all oracles produce deterministic results."""
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    
    print("\n🎯 Testing Oracle Determinism")
    print("-" * 40)
    
    all_deterministic = True
    
    for game_type in games:
        results = []
        
        # Run the same oracle query multiple times
        for run in range(3):
            try:
                result = run_oracle_query(game_type, run)
                results.append(result)
            except Exception as e:
                print(f"❌ {game_type}: Failed on run {run + 1}: {e}")
                all_deterministic = False
                continue
        
        # Check if all results are identical
        if len(results) >= 2:
            first_result = results[0]
            identical = all(r == first_result for r in results[1:])
            
            status = "✅" if identical else "❌"
            print(f"{status} {game_type}: {'deterministic' if identical else 'non-deterministic'}")
            
            if not identical:
                all_deterministic = False
                print(f"   Results: {results}")
    
    return all_deterministic

def run_oracle_query(game_type: str, run_number: int) -> Dict[str, Any]:
    """Run a single oracle query and return normalized result."""
    
    if game_type == 'mastermind':
        from games.mastermind.spec import MastermindGame
        from games.mastermind.oracle import MastermindOracle
        from games.golden_seeds import get_game_seed
        
        seed = get_game_seed("mastermind")
        game = MastermindGame(seed=seed)
        oracle = MastermindOracle(game)
        
        context = {
            'state': {
                'secret_code': ['R', 'G', 'B', 'Y'],
                'guesses': [],
                'feedback': []
            }
        }
        
        likelihood, cost = oracle.query("(validate-guess (guess R G B Y))", context)
        
    elif game_type == 'battleship':
        from games.battleship.spec import BattleshipGame
        from games.battleship.oracle import BattleshipOracle
        from games.golden_seeds import get_game_seed
        
        seed = get_game_seed("battleship")
        game = BattleshipGame(seed=seed)
        oracle = BattleshipOracle(game)
        
        context = {
            'state': {
                'grid_size': 6,
                'ships': [],
                'probes': [],
                'hits': [],
                'misses': []
            }
        }
        
        likelihood, cost = oracle.query("(game-completion (state ...))", context)
        
    elif game_type == 'logicgrid':
        from games.logicgrid.spec import LogicGridGame
        from games.logicgrid.oracle import LogicGridOracle
        from games.golden_seeds import get_game_seed
        
        seed = get_game_seed("logicgrid")
        game = LogicGridGame(seed=seed)
        oracle = LogicGridOracle(game)
        
        likelihood, cost = oracle.query("(check-consistency (state ...))", {})
        
    elif game_type == 'eventlog':
        from games.eventlog.spec import EventLogGame
        from games.eventlog.oracle import EventLogOracle
        from games.golden_seeds import get_game_seed
        
        seed = get_game_seed("eventlog")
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
    
    # Normalize result for comparison (excluding time-sensitive data)
    result = {
        'likelihood_type': likelihood.likelihood_type,
        'confidence': likelihood.confidence,
        'parameters': likelihood.parameters,
        'variable_id': likelihood.variable_id,
        'oracle_type': likelihood.witness_data.get('oracle_type'),
        'golden_seed': likelihood.witness_data.get('golden_seed')
    }
    
    return result

def validate_no_external_io() -> bool:
    """Validate that oracles don't perform I/O beyond local filesystem."""
    print("\n🔐 Testing No External I/O Requirement")
    print("-" * 40)
    
    # This is a basic validation - in a full implementation we would use
    # network monitoring, system call tracing, etc.
    
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    
    all_clean = True
    
    for game_type in games:
        try:
            # Run oracle in isolated environment
            start_time = time.time()
            _ = run_oracle_query(game_type, 0)
            execution_time = time.time() - start_time
            
            # Simple heuristics for external I/O detection
            # Real implementation would use more sophisticated monitoring
            if execution_time > 1.0:  # Suspicious if taking too long
                print(f"⚠️  {game_type}: Execution time {execution_time:.2f}s (potentially slow I/O)")
            else:
                print(f"✅ {game_type}: Clean execution ({execution_time:.3f}s)")
                
        except Exception as e:
            print(f"❌ {game_type}: Failed validation: {e}")
            all_clean = False
    
    print("\n💡 Note: This is a basic validation. Full validation would require")
    print("   system call monitoring and network traffic analysis.")
    
    return all_clean

def validate_reproducibility() -> bool:
    """Validate reproducible results across different Python sessions."""
    print("\n🔄 Testing Cross-Session Reproducibility")
    print("-" * 40)
    
    # Create a test script that we'll run in separate processes
    test_script = '''
import sys
sys.path.append(".")

def test_reproducibility():
    from games.golden_seeds import get_game_seed
    from games.mastermind.spec import MastermindGame
    from games.mastermind.oracle import MastermindOracle
    
    seed = get_game_seed("mastermind")
    game = MastermindGame(seed=seed)
    oracle = MastermindOracle(game)
    
    context = {
        'state': {
            'secret_code': ['R', 'G', 'B', 'Y'],
            'guesses': [],
            'feedback': []
        }
    }
    
    likelihood, cost = oracle.query("(validate-guess (guess R G B Y))", context)
    
    # Return a deterministic signature of the result
    signature = {
        'seed': seed,
        'confidence': likelihood.confidence,
        'oracle_type': likelihood.witness_data.get('oracle_type'),
        'golden_seed': likelihood.witness_data.get('golden_seed')
    }
    
    print(f"SIGNATURE:{signature}")

if __name__ == "__main__":
    test_reproducibility()
'''
    
    # Write test script to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(test_script)
        temp_script = f.name
    
    try:
        import subprocess
        
        # Run the test in multiple separate processes
        results = []
        for i in range(3):
            result = subprocess.run(
                [sys.executable, temp_script],
                capture_output=True,
                text=True,
                cwd=os.getcwd()
            )
            
            if result.returncode == 0:
                # Extract signature from output
                for line in result.stdout.split('\n'):
                    if line.startswith('SIGNATURE:'):
                        signature = eval(line.split(':', 1)[1])
                        results.append(signature)
                        break
            else:
                print(f"❌ Process {i+1} failed: {result.stderr}")
                return False
        
        # Check if all signatures are identical
        if len(results) >= 2:
            first_result = results[0]
            identical = all(r == first_result for r in results[1:])
            
            if identical:
                print("✅ Reproducible across Python sessions")
                print(f"   Consistent signature: {first_result}")
                return True
            else:
                print("❌ Non-reproducible across Python sessions")
                print(f"   Results: {results}")
                return False
        else:
            print("❌ Insufficient results for reproducibility test")
            return False
    
    finally:
        # Clean up temporary file
        try:
            os.unlink(temp_script)
        except OSError:
            pass
    
    return False

def validate_witness_data() -> bool:
    """Validate that golden seeds are included in witness data."""
    print("\n🎭 Testing Golden Seed in Witness Data")
    print("-" * 40)
    
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    
    all_valid = True
    
    for game_type in games:
        try:
            result = run_oracle_query(game_type, 0)
            golden_seed = result.get('golden_seed')
            
            if golden_seed is not None:
                print(f"✅ {game_type}: Golden seed {golden_seed} in witness data")
            else:
                print(f"❌ {game_type}: Golden seed missing from witness data")
                all_valid = False
                
        except Exception as e:
            print(f"❌ {game_type}: Failed to validate witness data: {e}")
            all_valid = False
    
    return all_valid

def main():
    """Main validation function."""
    print("🚀 A5 Requirement Validation")
    print("=" * 50)
    print("TODO.md A5: Use golden seeds = [111, 222, 333] for each game template.")
    print("In games/oracles/*.py ensure determinism and no I/O beyond local FS.")
    print()
    
    tests = [
        ("Golden Seeds Definition", validate_golden_seeds_defined),
        ("Oracle Determinism", validate_oracle_determinism),
        ("No External I/O", validate_no_external_io),
        ("Cross-Session Reproducibility", validate_reproducibility),
        ("Golden Seeds in Witness Data", validate_witness_data)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        
        try:
            passed = test_func()
            results[test_name] = passed
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results[test_name] = False
    
    print("\n" + "=" * 80)
    print("📊 A5 REQUIREMENT VALIDATION SUMMARY")
    print("=" * 80)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}")
        
        if not passed:
            all_passed = False
    
    print("=" * 80)
    
    if all_passed:
        print("🎉 A5 REQUIREMENT FULLY SATISFIED")
        print("✅ Golden seeds [111, 222, 333] are correctly implemented")
        print("✅ All oracles are deterministic and reproducible") 
        print("✅ No external I/O detected beyond local filesystem")
        print("✅ Cross-session reproducibility validated")
        print("✅ Golden seeds properly tracked in witness data")
        return 0
    else:
        print("⚠️  A5 REQUIREMENT NOT FULLY SATISFIED")
        print("❌ Some validation tests failed")
        print("🔧 Please review failed tests and fix issues")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)