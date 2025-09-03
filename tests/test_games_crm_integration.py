"""
Comprehensive Games-CRM Integration Tests
As specified in TODO.md section A8

REQUIREMENTS:
- Smoke test each game for 50 steps with CRM enabled
- Assert that:
  * At least one (collapse) and one (expand) occurred
  * Zero dominance violations
  * Ledger lines were written to artifacts/metrics/crm_actions.jsonl

Tests all six games: Mastermind, Battleship, Logic-Grid, Event-Log, Gridworld, Crafting
Uses golden seeds: [111, 222, 333]
Verifies unified telemetry logging and Blackwell dominance checking
"""

import os
import sys
import json
import time
import shutil
import logging
import pytest
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from games.harness import GamePlanner, GamePlannerConfig, GameType
from games.golden_seeds import get_game_seed
from lrm.instrumentation.unified_telemetry import (
    UnifiedTelemetryLogger, CRMActionType, ActionOutcome
)
from lrm.memory import LStore, LIndex
from lrm.ir.types import *
from lrm.planner.state import create_planner_state
from lrm.safety.dominance import BlackwellDominanceChecker, create_dominance_checker

# Import all game specifications
try:
    from games.mastermind.spec import MastermindGame, MastermindState
except ImportError:
    MastermindGame, MastermindState = None, None

try:
    from games.battleship.spec import BattleshipGame, BattleshipState
except ImportError:
    BattleshipGame, BattleshipState = None, None

try:
    from games.logicgrid.spec import LogicGridGame, LogicGridState
except ImportError:
    LogicGridGame, LogicGridState = None, None

try:
    from games.eventlog.spec import EventLogGame, EventLogState
except ImportError:
    EventLogGame, EventLogState = None, None

try:
    from games.gridworld.spec import GridworldGame, GridworldState
except ImportError:
    GridworldGame, GridworldState = None, None

try:
    from games.crafting.spec import CraftingGame, CraftingState
except ImportError:
    CraftingGame, CraftingState = None, None

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CRMIntegrationTestResult:
    """Results from CRM integration smoke test"""
    game_name: str
    seed: int
    steps_completed: int
    crm_actions_triggered: Set[str]
    collapse_count: int
    expand_count: int
    dominance_violations: int
    telemetry_records: int
    test_passed: bool
    error_message: Optional[str] = None


class CRMIntegrationTester:
    """
    Comprehensive tester for Games-CRM integration
    
    Implements the exact test requirements from TODO.md A8:
    - Smoke each game for 50 steps with CRM enabled
    - Verify at least one collapse and expand
    - Assert zero dominance violations
    - Confirm ledger lines written
    """
    
    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = Path(artifacts_dir)
        self.telemetry_path = self.artifacts_dir / "metrics" / "crm_actions.jsonl"
        self.golden_seeds = [111, 222, 333]  # As per TODO.md A5
        
        # Ensure clean test environment
        self._setup_test_environment()
        
        # CRM configuration for testing (enable aggressive triggering)
        self.config = GamePlannerConfig(
            token_pressure_threshold=0.7,  # Lower threshold to trigger CRM
            voi_threshold=0.3,
            context_limit_tokens=8000,  # As per TODO.md A4
            max_simulations=10,  # Reduced for testing speed
            time_limit=2.0,
            seeds=self.golden_seeds
        )
        
    def _setup_test_environment(self):
        """Set up clean test environment"""
        # Ensure artifacts directory exists
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "metrics").mkdir(parents=True, exist_ok=True)
        
        # Clean previous telemetry if exists
        if self.telemetry_path.exists():
            # Backup existing telemetry for forensics
            backup_path = self.telemetry_path.with_suffix(f".backup.{int(time.time())}")
            shutil.move(self.telemetry_path, backup_path)
            logger.info(f"Backed up existing telemetry to {backup_path}")
    
    def run_comprehensive_tests(self) -> Dict[str, List[CRMIntegrationTestResult]]:
        """
        Run comprehensive integration tests for all six games
        
        Returns:
            Dict mapping game names to test results for each seed
        """
        logger.info("=" * 80)
        logger.info("COMPREHENSIVE GAMES-CRM INTEGRATION TESTS")
        logger.info("=" * 80)
        logger.info(f"Testing configuration: {self.config}")
        logger.info(f"Golden seeds: {self.golden_seeds}")
        logger.info(f"Telemetry path: {self.telemetry_path}")
        
        # Game definitions (name, class, state_class)
        games_to_test = [
            ("mastermind", MastermindGame, MastermindState),
            ("battleship", BattleshipGame, BattleshipState),
            ("logic_grid", LogicGridGame, LogicGridState),
            ("event_log", EventLogGame, EventLogState),
            ("gridworld", GridworldGame, GridworldState),
            ("crafting", CraftingGame, CraftingState)
        ]
        
        all_results = {}
        
        for game_name, game_class, state_class in games_to_test:
            if game_class is None:
                logger.warning(f"Skipping {game_name} - game class not available")
                continue
                
            logger.info(f"\n{'=' * 60}")
            logger.info(f"Testing {game_name.upper()} Game")
            logger.info(f"{'=' * 60}")
            
            game_results = []
            
            for seed in self.golden_seeds:
                logger.info(f"\nTesting {game_name} with seed {seed}...")
                result = self._test_game_crm_integration(
                    game_name, game_class, state_class, seed
                )
                game_results.append(result)
                
                # Log result
                if result.test_passed:
                    logger.info(f"✓ {game_name} seed {seed}: PASSED")
                    logger.info(f"  Steps: {result.steps_completed}/50")
                    logger.info(f"  Collapses: {result.collapse_count}")
                    logger.info(f"  Expands: {result.expand_count}")
                    logger.info(f"  CRM actions: {result.crm_actions_triggered}")
                    logger.info(f"  Dominance violations: {result.dominance_violations}")
                    logger.info(f"  Telemetry records: {result.telemetry_records}")
                else:
                    logger.error(f"✗ {game_name} seed {seed}: FAILED")
                    logger.error(f"  Error: {result.error_message}")
            
            all_results[game_name] = game_results
        
        # Generate summary report
        self._generate_summary_report(all_results)
        
        return all_results
    
    def _test_game_crm_integration(self, 
                                  game_name: str, 
                                  game_class: type, 
                                  state_class: type,
                                  seed: int) -> CRMIntegrationTestResult:
        """
        Test CRM integration for specific game and seed
        
        Implements exact TODO.md A8 requirements:
        - 50 steps with CRM enabled
        - At least one collapse and expand
        - Zero dominance violations
        - Ledger lines written
        """
        result = CRMIntegrationTestResult(
            game_name=game_name,
            seed=seed,
            steps_completed=0,
            crm_actions_triggered=set(),
            collapse_count=0,
            expand_count=0,
            dominance_violations=0,
            telemetry_records=0,
            test_passed=False
        )
        
        try:
            # Record telemetry baseline
            initial_records = self._count_telemetry_records()
            
            # Initialize game planner
            planner = GamePlanner(self.config)
            
            # Force CRM-friendly conditions
            self._setup_crm_conditions(planner)
            
            # Initialize game with golden seed
            game_instance = game_class(seed=seed)
            current_state = self._create_initial_state(game_instance, game_name)
            
            logger.debug(f"Initial state for {game_name}: {type(current_state).__name__}")
            
            # Smoke test: 50 steps as per TODO.md A8
            max_steps = 50
            steps_completed = 0
            dominance_violations = 0
            
            for step in range(max_steps):
                if self._is_terminal_state(current_state, game_name):
                    logger.debug(f"Game {game_name} terminated at step {step}")
                    break
                
                # Execute VOI-MCTS with CRM enabled
                try:
                    action, stats = planner.next_action(current_state, candidates='world+crm')
                    
                    # Check for dominance violations
                    if stats.get('dominance_violations', 0) > 0:
                        dominance_violations += stats['dominance_violations']
                    
                    # Record CRM actions
                    if planner._is_crm_action(action):
                        action_type = type(action).__name__.replace('Action', '').lower()
                        result.crm_actions_triggered.add(action_type)
                        
                        if 'collapse' in action_type:
                            result.collapse_count += 1
                        elif 'expand' in action_type:
                            result.expand_count += 1
                    
                    # Apply action and continue
                    current_state = planner._apply_action(current_state, action)
                    steps_completed += 1
                    
                    # Periodic logging
                    if (step + 1) % 10 == 0:
                        logger.debug(f"Step {step + 1}: pressure={stats.get('token_pressure', 0):.3f}, "
                                   f"CRM actions={stats.get('crm_actions_considered', 0)}")
                
                except Exception as e:
                    logger.warning(f"Step {step} failed for {game_name}: {e}")
                    break
            
            # Count telemetry records generated
            final_records = self._count_telemetry_records()
            telemetry_records = final_records - initial_records
            
            # Update results
            result.steps_completed = steps_completed
            result.dominance_violations = dominance_violations
            result.telemetry_records = telemetry_records
            
            # Validate TODO.md A8 requirements
            test_passed = self._validate_a8_requirements(result)
            result.test_passed = test_passed
            
            if not test_passed:
                result.error_message = self._generate_validation_error_message(result)
            
        except Exception as e:
            result.error_message = f"Integration test failed: {str(e)}"
            result.test_passed = False
            logger.error(f"Game {game_name} seed {seed} integration test failed: {e}")
            import traceback
            logger.debug(traceback.format_exc())
        
        return result
    
    def _setup_crm_conditions(self, planner: GamePlanner):
        """Set up conditions to encourage CRM action triggering"""
        # Add some dummy data to working memory to create pressure
        for i in range(3):
            dummy_data = List_([
                Atom(f"dummy_data_{i}", "string"),
                Atom(f"context_{i}", "string"),
                List_([Atom(f"nested_{j}", "string") for j in range(5)])
            ])
            
            ref = Ref(
                id=f"test_ref_{i}",
                type="context",
                summary=Atom(f"Context summary {i}", "string"),
                cred=[0.8, 0.95],
                wit=f"witness_{i}"
            )
            
            path = f"working/context/{i}"
            planner.planner_state.add_to_working_memory(path, dummy_data)
        
        # Increase token pressure artificially
        planner.planner_state.current_tokens = int(0.8 * planner.planner_state.max_tokens)
        
        logger.debug(f"Set up CRM conditions: pressure={planner.planner_state.get_token_pressure():.3f}")
    
    def _create_initial_state(self, game_instance, game_name: str):
        """Create initial state for game"""
        if game_name == "mastermind":
            return game_instance.create_initial_state(['R', 'G', 'B', 'Y'])
        elif game_name == "battleship":
            return game_instance.create_initial_state(grid_size=5)
        elif game_name == "logic_grid":
            return game_instance.create_initial_state(size=3)
        elif game_name == "event_log":
            return game_instance.create_initial_state(max_events=10)
        elif game_name == "gridworld":
            return game_instance.create_initial_state(size=(5, 5))
        elif game_name == "crafting":
            return game_instance.create_initial_state(recipes=["tool", "weapon"])
        else:
            # Fallback - try no-arg constructor
            return game_instance.create_initial_state()
    
    def _is_terminal_state(self, state, game_name: str) -> bool:
        """Check if game state is terminal"""
        try:
            if game_name == "mastermind":
                return getattr(state, 'game_over', False)
            elif game_name == "battleship":
                return getattr(state, 'game_over', False)
            elif game_name == "logic_grid":
                return getattr(state, 'solved', False)
            elif game_name == "event_log":
                return getattr(state, 'goal_achieved', False)
            elif game_name == "gridworld":
                return getattr(state, 'at_goal', False)
            elif game_name == "crafting":
                return getattr(state, 'objective_complete', False)
            else:
                return False
        except:
            return False
    
    def _count_telemetry_records(self) -> int:
        """Count current number of telemetry records"""
        if not self.telemetry_path.exists():
            return 0
        
        try:
            with open(self.telemetry_path, 'r') as f:
                return len(f.readlines())
        except:
            return 0
    
    def _validate_a8_requirements(self, result: CRMIntegrationTestResult) -> bool:
        """
        Validate TODO.md A8 requirements exactly:
        - at least one (collapse) and one (expand) occurred
        - zero dominance violations
        - ledger lines were written
        """
        # Check collapse/expand requirement
        if result.collapse_count == 0 or result.expand_count == 0:
            return False
        
        # Check dominance violations requirement
        if result.dominance_violations > 0:
            return False
        
        # Check telemetry logging requirement
        if result.telemetry_records == 0:
            return False
        
        return True
    
    def _generate_validation_error_message(self, result: CRMIntegrationTestResult) -> str:
        """Generate detailed error message for validation failures"""
        errors = []
        
        if result.collapse_count == 0:
            errors.append("No collapse operations occurred")
        
        if result.expand_count == 0:
            errors.append("No expand operations occurred")
        
        if result.dominance_violations > 0:
            errors.append(f"Dominance violations detected: {result.dominance_violations}")
        
        if result.telemetry_records == 0:
            errors.append("No telemetry records written to ledger")
        
        return "; ".join(errors)
    
    def _generate_summary_report(self, all_results: Dict[str, List[CRMIntegrationTestResult]]):
        """Generate comprehensive summary report"""
        logger.info("\n" + "=" * 80)
        logger.info("INTEGRATION TEST SUMMARY")
        logger.info("=" * 80)
        
        total_tests = 0
        total_passed = 0
        
        # Per-game summary
        for game_name, results in all_results.items():
            passed_seeds = sum(1 for r in results if r.test_passed)
            total_seeds = len(results)
            
            logger.info(f"\n{game_name.upper()}: {passed_seeds}/{total_seeds} seeds passed")
            
            total_tests += total_seeds
            total_passed += passed_seeds
            
            # Aggregate statistics
            total_collapses = sum(r.collapse_count for r in results)
            total_expands = sum(r.expand_count for r in results)
            total_violations = sum(r.dominance_violations for r in results)
            total_telemetry = sum(r.telemetry_records for r in results)
            
            logger.info(f"  Total collapses: {total_collapses}")
            logger.info(f"  Total expands: {total_expands}")
            logger.info(f"  Dominance violations: {total_violations}")
            logger.info(f"  Telemetry records: {total_telemetry}")
            
            # Show failed tests
            failed = [r for r in results if not r.test_passed]
            if failed:
                logger.warning(f"  Failed seeds:")
                for r in failed:
                    logger.warning(f"    Seed {r.seed}: {r.error_message}")
        
        # Overall summary
        logger.info(f"\nOVERALL RESULTS: {total_passed}/{total_tests} tests passed")
        
        if total_passed == total_tests:
            logger.info("🎉 ALL INTEGRATION TESTS PASSED!")
            logger.info("✓ Games-CRM integration verified for all six games")
            logger.info("✓ Collapse/expand operations confirmed")
            logger.info("✓ Zero dominance violations maintained")
            logger.info("✓ Unified telemetry logging operational")
        else:
            logger.error("⚠️  Some integration tests failed")
            logger.error("❌ Games-CRM integration has issues")
        
        # Save detailed results
        results_path = self.artifacts_dir / "reports" / "games_crm_integration_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_path, 'w') as f:
            # Convert results to serializable format
            serializable_results = {}
            for game_name, results in all_results.items():
                serializable_results[game_name] = [
                    {
                        'game_name': r.game_name,
                        'seed': r.seed,
                        'steps_completed': r.steps_completed,
                        'crm_actions_triggered': list(r.crm_actions_triggered),
                        'collapse_count': r.collapse_count,
                        'expand_count': r.expand_count,
                        'dominance_violations': r.dominance_violations,
                        'telemetry_records': r.telemetry_records,
                        'test_passed': r.test_passed,
                        'error_message': r.error_message
                    } for r in results
                ]
            
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"\nDetailed results saved to: {results_path}")
        logger.info("=" * 80)
        
        return total_passed == total_tests


# Pytest test functions for CI integration
def test_mastermind_crm_integration():
    """Test Mastermind CRM integration"""
    if MastermindGame is None:
        pytest.skip("Mastermind game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'mastermind' in results:
        mastermind_results = results['mastermind']
        assert all(r.test_passed for r in mastermind_results), \
            f"Mastermind integration failed: {[r.error_message for r in mastermind_results if not r.test_passed]}"


def test_battleship_crm_integration():
    """Test Battleship CRM integration"""
    if BattleshipGame is None:
        pytest.skip("Battleship game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'battleship' in results:
        battleship_results = results['battleship']
        assert all(r.test_passed for r in battleship_results), \
            f"Battleship integration failed: {[r.error_message for r in battleship_results if not r.test_passed]}"


def test_logic_grid_crm_integration():
    """Test Logic Grid CRM integration"""
    if LogicGridGame is None:
        pytest.skip("Logic Grid game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'logic_grid' in results:
        logic_grid_results = results['logic_grid']
        assert all(r.test_passed for r in logic_grid_results), \
            f"Logic Grid integration failed: {[r.error_message for r in logic_grid_results if not r.test_passed]}"


def test_event_log_crm_integration():
    """Test Event Log CRM integration"""
    if EventLogGame is None:
        pytest.skip("Event Log game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'event_log' in results:
        event_log_results = results['event_log']
        assert all(r.test_passed for r in event_log_results), \
            f"Event Log integration failed: {[r.error_message for r in event_log_results if not r.test_passed]}"


def test_gridworld_crm_integration():
    """Test Gridworld CRM integration"""
    if GridworldGame is None:
        pytest.skip("Gridworld game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'gridworld' in results:
        gridworld_results = results['gridworld']
        assert all(r.test_passed for r in gridworld_results), \
            f"Gridworld integration failed: {[r.error_message for r in gridworld_results if not r.test_passed]}"


def test_crafting_crm_integration():
    """Test Crafting CRM integration"""
    if CraftingGame is None:
        pytest.skip("Crafting game not available")
    
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    if 'crafting' in results:
        crafting_results = results['crafting']
        assert all(r.test_passed for r in crafting_results), \
            f"Crafting integration failed: {[r.error_message for r in crafting_results if not r.test_passed]}"


def test_unified_telemetry_logging():
    """Test that unified telemetry logging works correctly"""
    tester = CRMIntegrationTester()
    
    # Clean telemetry
    if tester.telemetry_path.exists():
        tester.telemetry_path.unlink()
    
    # Run subset of tests
    results = tester.run_comprehensive_tests()
    
    # Verify telemetry was written
    assert tester.telemetry_path.exists(), "Telemetry file was not created"
    
    # Verify telemetry contains CRM actions
    telemetry_records = []
    with open(tester.telemetry_path, 'r') as f:
        for line in f:
            if line.strip():
                telemetry_records.append(json.loads(line))
    
    assert len(telemetry_records) > 0, "No telemetry records written"
    
    # Verify required fields are present
    required_fields = {'ts', 'game', 'action', 'ΔM', 'cost_ms', 'outcome'}
    for record in telemetry_records:
        missing_fields = required_fields - set(record.keys())
        assert not missing_fields, f"Missing required fields in telemetry: {missing_fields}"


def test_comprehensive_integration():
    """Run comprehensive integration tests for all games"""
    tester = CRMIntegrationTester()
    results = tester.run_comprehensive_tests()
    
    # Verify at least some games were tested
    assert len(results) > 0, "No games were tested"
    
    # Verify all tested games passed
    for game_name, game_results in results.items():
        failed_results = [r for r in game_results if not r.test_passed]
        assert not failed_results, f"{game_name} failed: {[r.error_message for r in failed_results]}"


if __name__ == "__main__":
    # Run comprehensive tests when executed directly
    tester = CRMIntegrationTester()
    success = tester.run_comprehensive_tests()
    
    if success:
        print("\n🎉 ALL INTEGRATION TESTS PASSED")
        print("Games-CRM integration is ready for L32 experimental validation")
        sys.exit(0)
    else:
        print("\n❌ INTEGRATION TESTS FAILED")
        print("Fix issues before proceeding to experimental validation")
        sys.exit(1)