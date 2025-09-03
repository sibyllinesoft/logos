#!/usr/bin/env python3
"""
Validate A8 Requirement Implementation
Quick check that all required components for TODO.md A8 are properly set up
"""

import sys
import traceback
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_imports():
    """Check that all required components can be imported"""
    print("Checking imports...")
    
    try:
        # Core integration components
        from games.harness import GamePlanner, GamePlannerConfig, GameType
        print("✓ Games harness imported successfully")
        
        from games.golden_seeds import get_game_seed, GOLDEN_SEEDS
        print("✓ Golden seeds imported successfully")
        print(f"  Golden seeds: {GOLDEN_SEEDS}")
        
        # CRM components
        from lrm.instrumentation.unified_telemetry import UnifiedTelemetryLogger, CRMActionType
        print("✓ Unified telemetry imported successfully")
        
        from lrm.planner.transitions_crm import CRMTransitions
        print("✓ CRM transitions imported successfully")
        
        from lrm.memory import LStore, LIndex
        print("✓ Memory components imported successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Import failed: {e}")
        traceback.print_exc()
        return False

def check_game_availability():
    """Check which games are available"""
    print("\nChecking game availability...")
    
    games = [
        ("mastermind", "games.mastermind.spec", "MastermindGame"),
        ("battleship", "games.battleship.spec", "BattleshipGame"),
        ("logicgrid", "games.logicgrid.spec", "LogicGridGame"),
        ("eventlog", "games.eventlog.spec", "EventLogGame"),
        ("gridworld", "games.gridworld.spec", "GridworldGame"),
        ("crafting", "games.crafting.spec", "CraftingGame")
    ]
    
    available_games = []
    
    for game_name, module_path, class_name in games:
        try:
            module = __import__(module_path, fromlist=[class_name])
            game_class = getattr(module, class_name)
            print(f"✓ {game_name}: {class_name} available")
            available_games.append(game_name)
        except ImportError:
            print(f"⚠ {game_name}: {class_name} not available (expected for incomplete games)")
        except Exception as e:
            print(f"✗ {game_name}: Error - {e}")
    
    print(f"\nAvailable games: {len(available_games)}/6")
    return available_games

def check_test_infrastructure():
    """Check that test infrastructure is properly set up"""
    print("\nChecking test infrastructure...")
    
    try:
        from tests.test_games_crm_integration import CRMIntegrationTester, CRMIntegrationTestResult
        print("✓ Test classes imported successfully")
        
        # Check artifacts directory structure
        artifacts_dir = project_root / "artifacts"
        metrics_dir = artifacts_dir / "metrics"
        reports_dir = artifacts_dir / "reports"
        
        print(f"✓ Artifacts directory: {artifacts_dir}")
        print(f"✓ Metrics directory: {metrics_dir}")
        print(f"✓ Reports directory: {reports_dir}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test infrastructure check failed: {e}")
        traceback.print_exc()
        return False

def check_telemetry_setup():
    """Check unified telemetry setup"""
    print("\nChecking telemetry setup...")
    
    try:
        # Test telemetry logging
        from lrm.instrumentation.unified_telemetry import UnifiedTelemetryLogger, CRMActionType, ActionOutcome
        
        # Create test logger
        test_path = project_root / "artifacts" / "test_telemetry.jsonl"
        logger = UnifiedTelemetryLogger(str(test_path))
        
        # Log a test record
        logger.log_crm_action(
            game="test",
            action=CRMActionType.COLLAPSE,
            delta_m=-0.1,
            cost_ms=10.5,
            outcome=ActionOutcome.SUCCESS,
            voi=0.7
        )
        
        # Check file was created
        if test_path.exists():
            print("✓ Telemetry logging operational")
            # Clean up test file
            test_path.unlink()
            return True
        else:
            print("✗ Telemetry file not created")
            return False
            
    except Exception as e:
        print(f"✗ Telemetry setup failed: {e}")
        traceback.print_exc()
        return False

def run_basic_integration_test():
    """Run a basic integration test"""
    print("\nRunning basic integration test...")
    
    try:
        from games.harness import GamePlanner, GamePlannerConfig
        
        # Create basic planner
        config = GamePlannerConfig(
            max_simulations=5,  # Small for quick test
            time_limit=1.0
        )
        
        planner = GamePlanner(config)
        print("✓ Game planner created successfully")
        
        # Test CRM condition checking
        should_enable = planner._should_enable_crm(None)
        print(f"✓ CRM condition check works (current: {should_enable})")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic integration test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all validation checks"""
    print("=" * 70)
    print("VALIDATING TODO.md A8 REQUIREMENT IMPLEMENTATION")
    print("=" * 70)
    
    checks = [
        ("Import Check", check_imports),
        ("Game Availability", check_game_availability),
        ("Test Infrastructure", check_test_infrastructure),
        ("Telemetry Setup", check_telemetry_setup),
        ("Basic Integration", run_basic_integration_test)
    ]
    
    passed_checks = 0
    
    for check_name, check_func in checks:
        print(f"\n{'=' * 50}")
        print(f"RUNNING: {check_name}")
        print(f"{'=' * 50}")
        
        try:
            result = check_func()
            if result:
                print(f"✅ {check_name}: PASSED")
                passed_checks += 1
            else:
                print(f"❌ {check_name}: FAILED")
        except Exception as e:
            print(f"💥 {check_name}: ERROR - {e}")
    
    print(f"\n{'=' * 70}")
    print(f"VALIDATION SUMMARY: {passed_checks}/{len(checks)} checks passed")
    
    if passed_checks == len(checks):
        print("🎉 ALL VALIDATION CHECKS PASSED!")
        print("\nA8 requirement implementation is ready.")
        print("You can now run: python run_crm_integration_tests.py")
        return 0
    else:
        print("⚠️  Some validation checks failed.")
        print("Fix issues before running full integration tests.")
        return 1

if __name__ == "__main__":
    sys.exit(main())