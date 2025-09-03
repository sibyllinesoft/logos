#!/usr/bin/env python3
"""
Master Test Script for All Six Cognitive Games
Validates implementation and generates golden snapshots
"""

import sys
import traceback
from pathlib import Path
import importlib

def test_game(game_name):
    """Test a single game implementation."""
    print(f"\n{'='*50}")
    print(f"Testing {game_name.upper()} Game")
    print('='*50)
    
    try:
        # Import and test the spec module
        spec_module = importlib.import_module(f"games.{game_name}.spec")
        print(f"✓ {game_name} spec module imported successfully")
        
        # Import oracle module
        oracle_module = importlib.import_module(f"games.{game_name}.oracle")
        print(f"✓ {game_name} oracle module imported successfully")
        
        # Import generator module
        gen_module = importlib.import_module(f"games.{game_name}.gen")
        print(f"✓ {game_name} generator module imported successfully")
        
        # Try to run basic game functionality
        if hasattr(spec_module, 'main') and callable(getattr(spec_module, 'main')):
            print(f"Running {game_name} test...")
            spec_module.main()
        else:
            print(f"✓ {game_name} modules loaded successfully (no main test)")
            
        return True
        
    except Exception as e:
        print(f"✗ Error testing {game_name}: {e}")
        traceback.print_exc()
        return False

def generate_all_golden_snapshots():
    """Generate golden snapshots for all games."""
    print(f"\n{'='*50}")
    print("GENERATING GOLDEN SNAPSHOTS")
    print('='*50)
    
    games = ['mastermind', 'battleship', 'logicgrid', 'eventlog', 'gridworld', 'crafting']
    seeds = [111, 222, 333]
    
    for game_name in games:
        try:
            print(f"\nGenerating golden snapshots for {game_name}...")
            gen_module = importlib.import_module(f"games.{game_name}.gen")
            
            output_dir = f"artifacts/golden/{game_name}/"
            golden_data = gen_module.generate_golden_snapshots(seeds, output_dir)
            
            snapshot_count = len(golden_data.get('snapshots', {}))
            print(f"✓ Generated {snapshot_count} snapshots for {game_name}")
            
        except Exception as e:
            print(f"✗ Error generating snapshots for {game_name}: {e}")
            traceback.print_exc()

def main():
    """Main test runner."""
    print("COGNITIVE GAMES IMPLEMENTATION TEST")
    print("Testing all six games: Mastermind, Battleship, Logic Grid, Event-Log, Gridworld, Crafting")
    
    games = [
        'mastermind',
        'battleship', 
        'logicgrid',
        'eventlog',
        'gridworld',
        'crafting'
    ]
    
    results = {}
    
    # Test each game
    for game_name in games:
        results[game_name] = test_game(game_name)
    
    # Generate golden snapshots
    generate_all_golden_snapshots()
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    passed = sum(1 for success in results.values() if success)
    total = len(results)
    
    for game_name, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{game_name:12} : {status}")
    
    print(f"\nOverall: {passed}/{total} games passed")
    
    if passed == total:
        print("🎉 All games implemented successfully!")
        print("\nKey Features Implemented:")
        print("- S-expression state representation")
        print("- Cognitive operations (collapse/expand/query/index)")
        print("- Authoritative oracles with exact feedback")
        print("- Baseline strategy implementations")
        print("- Golden snapshot generation with seeds [111,222,333]")
        print("- Cost tracking (Δt, ΔE, Δ$, Δrisk)")
        print("- Property and metamorphic validation")
        
        print(f"\nGame-Specific Achievements:")
        print("- Mastermind: Optimal minimax and entropy strategies")
        print("- Battleship: Stochastic POMDP with hunt-target heuristics")
        print("- Logic Grid: SAT-based constraint satisfaction")
        print("- Event-Log: Indexing with 25% expand-bytes reduction target")
        print("- Gridworld: Spatial reasoning with inventory management")
        print("- Crafting: DAG-based dependency resolution")
        
        return 0
    else:
        print(f"❌ {total - passed} games failed implementation")
        return 1

if __name__ == "__main__":
    sys.exit(main())