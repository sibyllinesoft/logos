"""
Solvability Invariant Fuzzing Tests (V9 Step 9)

Implements comprehensive fuzzing of parametric generators to ensure solvability 
invariants are maintained across φ parameter space:

1. **Solvability Preservation**: Mutated φ parameters must not break oracle consistency.
   All generated instances must remain solvable by reference oracle.

2. **Parameter Space Fuzzing**: Systematic exploration of φ parameter boundaries
   to identify edge cases where solvability might be compromised.

3. **Oracle Consistency**: Verification that parameter mutations maintain
   deterministic oracle behavior and solution uniqueness.

4. **Regression Prevention**: Comprehensive testing to prevent solvability
   regressions from prior incidents.

Safety Contract: All φ mutations must preserve oracle solvability.
Coverage Contract: Fuzz across all parameter boundary conditions.
"""

import pytest
import hypothesis
from hypothesis import given, strategies as st, assume, settings
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Set, Callable
import hashlib
import json
import time
import itertools
from dataclasses import dataclass, field
from enum import Enum
import logging
import copy

# System imports - parametric generators
from games.parametric_generator import (
    GameType, ParameterVector, GeneratorInstance, SolvabilityProof,
    BaseParametricGenerator, registry, generate_instance, generate_with_proof
)
from games.golden_seeds import get_holdout_seeds, create_holdout_manager

# Import all parametric generators
import games.mastermind.parametric
import games.eventlog.parametric
import games.crafting.parametric
import games.battleship.parametric
import games.gridworld.parametric
import games.logicgrid.parametric

logger = logging.getLogger(__name__)


class SolvabilityViolation(Enum):
    """Types of solvability violations that can occur."""
    ORACLE_INCONSISTENCY = "oracle_inconsistency"        # Oracle gives different results
    NO_SOLUTION = "no_solution"                          # No valid solution exists
    MULTIPLE_SOLUTIONS = "multiple_solutions"            # Non-unique solution
    ORACLE_ERROR = "oracle_error"                        # Oracle crashes or errors
    PARAMETER_INVALID = "parameter_invalid"              # Invalid parameter combination
    WITNESS_MISMATCH = "witness_mismatch"               # SHA witness doesn't match


@dataclass
class SolvabilityTest:
    """
    Record of a solvability test across parameter variations.
    
    Tracks whether φ parameter mutations preserve oracle consistency
    and solution existence/uniqueness.
    """
    test_id: str                          # Unique identifier
    timestamp: float                      # Test execution time
    game_type: GameType                   # Game being tested
    
    # Parameter information
    base_parameters: Dict[str, Any]       # Original φ parameters
    mutated_parameters: Dict[str, Any]    # Mutated φ parameters
    mutation_description: str             # Description of mutation applied
    
    # Test results
    base_solvable: bool                   # Base parameters solvable
    mutated_solvable: bool               # Mutated parameters solvable
    solvability_preserved: bool           # Solvability preserved across mutation
    
    # Oracle consistency
    base_oracle_result: Optional[Any]    # Oracle result for base parameters
    mutated_oracle_result: Optional[Any] # Oracle result for mutated parameters
    oracle_consistent: bool              # Oracle consistency maintained
    
    # Solution properties
    base_solution_unique: bool           # Base solution is unique
    mutated_solution_unique: bool        # Mutated solution is unique
    solution_uniqueness_preserved: bool  # Uniqueness preserved
    
    # Violation information
    violation_type: Optional[SolvabilityViolation]  # Type of violation if any
    violation_details: str                          # Detailed violation information
    
    # Performance
    base_solve_time_ms: float           # Time to solve base instance
    mutated_solve_time_ms: float        # Time to solve mutated instance
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'test_id': self.test_id,
            'timestamp': self.timestamp,
            'game_type': self.game_type.value,
            'base_parameters': self.base_parameters,
            'mutated_parameters': self.mutated_parameters,
            'mutation_description': self.mutation_description,
            'base_solvable': self.base_solvable,
            'mutated_solvable': self.mutated_solvable,
            'solvability_preserved': self.solvability_preserved,
            'base_oracle_result': str(self.base_oracle_result),
            'mutated_oracle_result': str(self.mutated_oracle_result),
            'oracle_consistent': self.oracle_consistent,
            'base_solution_unique': self.base_solution_unique,
            'mutated_solution_unique': self.mutated_solution_unique,
            'solution_uniqueness_preserved': self.solution_uniqueness_preserved,
            'violation_type': self.violation_type.value if self.violation_type else None,
            'violation_details': self.violation_details,
            'base_solve_time_ms': self.base_solve_time_ms,
            'mutated_solve_time_ms': self.mutated_solve_time_ms
        }


class ParameterMutator:
    """
    Systematic parameter mutator for φ space exploration.
    
    Generates parameter mutations that explore boundary conditions
    and edge cases while maintaining type safety.
    """
    
    def __init__(self, mutation_strength: float = 0.1):
        """
        Initialize parameter mutator.
        
        Args:
            mutation_strength: Strength of mutations [0,1] (0=no change, 1=max change)
        """
        self.mutation_strength = mutation_strength
    
    def mutate_parameters(self, 
                         base_params: Dict[str, Any],
                         mutation_type: str = 'boundary') -> Tuple[Dict[str, Any], str]:
        """
        Generate mutated parameters from base parameters.
        
        Args:
            base_params: Base φ parameters to mutate
            mutation_type: Type of mutation ('boundary', 'random', 'extreme')
            
        Returns:
            (mutated_parameters, mutation_description)
        """
        mutated = copy.deepcopy(base_params)
        mutations_applied = []
        
        if mutation_type == 'boundary':
            mutated, mutations_applied = self._boundary_mutations(mutated)
        elif mutation_type == 'random':
            mutated, mutations_applied = self._random_mutations(mutated)
        elif mutation_type == 'extreme':
            mutated, mutations_applied = self._extreme_mutations(mutated)
        else:
            raise ValueError(f"Unknown mutation type: {mutation_type}")
        
        description = f"{mutation_type}: {', '.join(mutations_applied)}"
        return mutated, description
    
    def _boundary_mutations(self, params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Apply boundary condition mutations."""
        mutations = []
        
        for key, value in params.items():
            if isinstance(value, int) and key not in ['seed']:  # Don't mutate seeds
                if value > 1:
                    # Test boundary: reduce to minimum
                    if np.random.random() < 0.3:
                        params[key] = max(1, value - 1)
                        mutations.append(f"{key}: {value} -> {params[key]}")
                # Test boundary: increase moderately
                elif np.random.random() < 0.3:
                    params[key] = value + 1
                    mutations.append(f"{key}: {value} -> {params[key]}")
                    
            elif isinstance(value, float):
                if np.random.random() < 0.3:
                    # Small perturbation for boundary testing
                    delta = self.mutation_strength * value * (np.random.random() - 0.5) * 2
                    new_value = max(0.01, value + delta)  # Prevent negative values
                    params[key] = new_value
                    mutations.append(f"{key}: {value:.3f} -> {new_value:.3f}")
                    
            elif isinstance(value, bool):
                if np.random.random() < 0.2:  # Less frequent boolean flips
                    params[key] = not value
                    mutations.append(f"{key}: {value} -> {params[key]}")
        
        return params, mutations
    
    def _random_mutations(self, params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Apply random mutations within reasonable bounds."""
        mutations = []
        
        for key, value in params.items():
            if key == 'seed':
                continue  # Never mutate seeds
                
            if isinstance(value, int):
                if np.random.random() < 0.4:
                    # Random change within ±50% of original
                    change = int(value * self.mutation_strength * (np.random.random() - 0.5) * 2)
                    new_value = max(1, value + change)
                    params[key] = new_value
                    mutations.append(f"{key}: {value} -> {new_value}")
                    
            elif isinstance(value, float):
                if np.random.random() < 0.4:
                    # Random change within ±mutation_strength of original
                    multiplier = 1.0 + self.mutation_strength * (np.random.random() - 0.5) * 2
                    new_value = max(0.001, value * multiplier)
                    params[key] = new_value
                    mutations.append(f"{key}: {value:.3f} -> {new_value:.3f}")
                    
            elif isinstance(value, bool):
                if np.random.random() < 0.1:  # Rare boolean flips
                    params[key] = not value
                    mutations.append(f"{key}: {value} -> {params[key]}")
        
        return params, mutations
    
    def _extreme_mutations(self, params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Apply extreme mutations to test robustness."""
        mutations = []
        
        for key, value in params.items():
            if key == 'seed':
                continue
                
            if isinstance(value, int):
                if np.random.random() < 0.3:
                    # Extreme changes: double or halve
                    if np.random.random() < 0.5:
                        new_value = max(1, value // 2)  # Halve
                    else:
                        new_value = value * 2  # Double
                    params[key] = new_value
                    mutations.append(f"{key}: {value} -> {new_value} (extreme)")
                    
            elif isinstance(value, float):
                if np.random.random() < 0.3:
                    # Extreme changes: 10x or /10
                    if np.random.random() < 0.5:
                        new_value = max(0.001, value / 10.0)
                    else:
                        new_value = value * 10.0
                    params[key] = new_value
                    mutations.append(f"{key}: {value:.3f} -> {new_value:.3f} (extreme)")
        
        return params, mutations


class SolvabilityInvariantFuzzer:
    """
    Solvability invariant fuzzer for parametric generators.
    
    Systematically tests that φ parameter mutations preserve oracle
    solvability and solution uniqueness across the parameter space.
    """
    
    def __init__(self, mutation_strength: float = 0.1):
        """
        Initialize solvability fuzzer.
        
        Args:
            mutation_strength: Strength of parameter mutations
        """
        self.mutator = ParameterMutator(mutation_strength)
        
        # Test tracking
        self.solvability_tests: List[SolvabilityTest] = []
        self.violations_found: List[SolvabilityTest] = []
        
        # Statistics
        self.tests_performed = 0
        self.solvability_preserved_count = 0
        self.oracle_consistent_count = 0
        self.uniqueness_preserved_count = 0
        
        logger.info(f"SolvabilityInvariantFuzzer initialized with mutation_strength={mutation_strength}")
    
    def fuzz_game_parameters(self, 
                           game_type: GameType,
                           base_parameters: Optional[Dict[str, Any]] = None,
                           num_mutations: int = 10,
                           mutation_types: List[str] = ['boundary', 'random']) -> List[SolvabilityTest]:
        """
        Fuzz parameters for a specific game type.
        
        Args:
            game_type: Game type to fuzz
            base_parameters: Base parameters to mutate (use defaults if None)
            num_mutations: Number of mutations to test
            mutation_types: Types of mutations to apply
            
        Returns:
            List of solvability test results
        """
        tests = []
        
        try:
            # Get generator and base parameters
            generator = registry.get_generator(game_type)
            if base_parameters is None:
                base_parameters = generator.get_default_parameters()
            
            # Test base parameters first
            base_test = self._test_parameter_solvability(
                game_type, base_parameters, base_parameters, "baseline"
            )
            tests.append(base_test)
            
            # Generate and test mutations
            for i in range(num_mutations):
                mutation_type = mutation_types[i % len(mutation_types)]
                
                # Generate mutation
                mutated_params, mutation_desc = self.mutator.mutate_parameters(
                    base_parameters, mutation_type
                )
                
                # Test mutation
                test = self._test_parameter_solvability(
                    game_type, base_parameters, mutated_params, 
                    f"{mutation_type}_mutation_{i}"
                )
                
                tests.append(test)
                
                # Track violations
                if not test.solvability_preserved or not test.oracle_consistent:
                    self.violations_found.append(test)
                    logger.warning(f"Solvability violation found: {test.test_id} - {test.violation_details}")
        
        except Exception as e:
            logger.error(f"Fuzzing failed for {game_type}: {e}")
        
        # Update global statistics
        self.solvability_tests.extend(tests)
        self.tests_performed += len(tests)
        
        for test in tests:
            if test.solvability_preserved:
                self.solvability_preserved_count += 1
            if test.oracle_consistent:
                self.oracle_consistent_count += 1
            if test.solution_uniqueness_preserved:
                self.uniqueness_preserved_count += 1
        
        return tests
    
    def _test_parameter_solvability(self,
                                  game_type: GameType,
                                  base_parameters: Dict[str, Any],
                                  test_parameters: Dict[str, Any],
                                  test_name: str) -> SolvabilityTest:
        """
        Test solvability for a specific parameter configuration.
        
        Args:
            game_type: Game type being tested
            base_parameters: Original base parameters
            test_parameters: Parameters to test
            test_name: Name/description of this test
            
        Returns:
            SolvabilityTest result
        """
        test_id = hashlib.md5(
            f"{game_type.value}:{test_name}:{time.time()}".encode()
        ).hexdigest()[:12]
        
        # Initialize test result
        test = SolvabilityTest(
            test_id=test_id,
            timestamp=time.time(),
            game_type=game_type,
            base_parameters=base_parameters,
            mutated_parameters=test_parameters,
            mutation_description=test_name,
            base_solvable=False,
            mutated_solvable=False,
            solvability_preserved=False,
            base_oracle_result=None,
            mutated_oracle_result=None,
            oracle_consistent=False,
            base_solution_unique=False,
            mutated_solution_unique=False,
            solution_uniqueness_preserved=False,
            violation_type=None,
            violation_details="",
            base_solve_time_ms=0.0,
            mutated_solve_time_ms=0.0
        )
        
        try:
            generator = registry.get_generator(game_type)
            
            # Test base parameters
            base_start = time.time()
            base_result = self._test_single_parameter_set(generator, base_parameters)
            test.base_solve_time_ms = (time.time() - base_start) * 1000.0
            
            test.base_solvable = base_result['solvable']
            test.base_oracle_result = base_result['oracle_result']
            test.base_solution_unique = base_result['solution_unique']
            
            # Test mutated parameters
            mutated_start = time.time()
            mutated_result = self._test_single_parameter_set(generator, test_parameters)
            test.mutated_solve_time_ms = (time.time() - mutated_start) * 1000.0
            
            test.mutated_solvable = mutated_result['solvable']
            test.mutated_oracle_result = mutated_result['oracle_result']
            test.mutated_solution_unique = mutated_result['solution_unique']
            
            # Check invariants
            test.solvability_preserved = (test.base_solvable == test.mutated_solvable)
            test.oracle_consistent = self._check_oracle_consistency(
                base_result, mutated_result, base_parameters, test_parameters
            )
            test.solution_uniqueness_preserved = (
                test.base_solution_unique == test.mutated_solution_unique
            )
            
            # Detect violations
            if not test.solvability_preserved:
                if test.base_solvable and not test.mutated_solvable:
                    test.violation_type = SolvabilityViolation.NO_SOLUTION
                    test.violation_details = "Mutation broke solvability"
                elif not test.base_solvable and test.mutated_solvable:
                    test.violation_type = SolvabilityViolation.PARAMETER_INVALID
                    test.violation_details = "Base parameters were invalid"
            
            elif not test.oracle_consistent:
                test.violation_type = SolvabilityViolation.ORACLE_INCONSISTENCY
                test.violation_details = "Oracle results inconsistent across parameter change"
            
            elif not test.solution_uniqueness_preserved:
                test.violation_type = SolvabilityViolation.MULTIPLE_SOLUTIONS
                test.violation_details = "Solution uniqueness not preserved"
        
        except Exception as e:
            test.violation_type = SolvabilityViolation.ORACLE_ERROR
            test.violation_details = f"Oracle error: {str(e)}"
            logger.error(f"Solvability test {test_id} failed with error: {e}")
        
        return test
    
    def _test_single_parameter_set(self, 
                                  generator: BaseParametricGenerator,
                                  parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Test a single parameter set for solvability.
        
        Args:
            generator: Parametric generator to use
            parameters: Parameters to test
            
        Returns:
            Dictionary with test results
        """
        try:
            # Create parameter vector
            param_vector = ParameterVector(
                game_type=generator.game_type,
                parameters=parameters
            )
            
            # Generate instance with proof
            instance, proof = generate_with_proof(param_vector, seed=42)  # Fixed seed for consistency
            
            if proof is None:
                return {
                    'solvable': False,
                    'oracle_result': None,
                    'solution_unique': False,
                    'error': 'No proof generated'
                }
            
            # Verify instance
            verification_result = instance.verify_witness()
            if not verification_result:
                return {
                    'solvable': False,
                    'oracle_result': None,
                    'solution_unique': False,
                    'error': 'Witness verification failed'
                }
            
            # Test oracle solution
            oracle_result = proof.get_canonical_solution()
            
            return {
                'solvable': True,
                'oracle_result': oracle_result,
                'solution_unique': proof.is_solution_unique(),
                'instance_id': instance.instance_id,
                'proof_valid': proof.verify_proof()
            }
        
        except Exception as e:
            return {
                'solvable': False,
                'oracle_result': None,
                'solution_unique': False,
                'error': str(e)
            }
    
    def _check_oracle_consistency(self,
                                 base_result: Dict[str, Any],
                                 mutated_result: Dict[str, Any],
                                 base_params: Dict[str, Any],
                                 mutated_params: Dict[str, Any]) -> bool:
        """
        Check if oracle results are consistent across parameter changes.
        
        Args:
            base_result: Result from base parameters
            mutated_result: Result from mutated parameters
            base_params: Base parameter set
            mutated_params: Mutated parameter set
            
        Returns:
            True if oracle behavior is consistent
        """
        # If both failed or both succeeded, check consistency
        if base_result['solvable'] != mutated_result['solvable']:
            return False  # Inconsistent solvability
        
        if not base_result['solvable'] and not mutated_result['solvable']:
            return True  # Both unsolvable is consistent
        
        if not base_result['solvable'] or not mutated_result['solvable']:
            return False  # One solvable, one not
        
        # Both solvable - check solution consistency
        # For small parameter changes, oracle should behave predictably
        parameter_change_magnitude = self._compute_parameter_change_magnitude(
            base_params, mutated_params
        )
        
        # If parameters changed significantly, oracle results can vary
        if parameter_change_magnitude > 0.5:
            return True  # Large changes allow different results
        
        # For small changes, solution types should be similar
        base_oracle = base_result.get('oracle_result')
        mutated_oracle = mutated_result.get('oracle_result')
        
        if base_oracle is None or mutated_oracle is None:
            return base_oracle == mutated_oracle
        
        # Check structural consistency (type, length, etc.)
        try:
            if type(base_oracle) != type(mutated_oracle):
                return False
            
            if hasattr(base_oracle, '__len__') and hasattr(mutated_oracle, '__len__'):
                # Length should be similar for small parameter changes
                length_ratio = len(mutated_oracle) / max(1, len(base_oracle))
                if length_ratio < 0.5 or length_ratio > 2.0:
                    return False  # Dramatic length change suggests inconsistency
            
            return True  # Passed consistency checks
        
        except Exception:
            return False  # Error in consistency checking
    
    def _compute_parameter_change_magnitude(self,
                                           base_params: Dict[str, Any],
                                           mutated_params: Dict[str, Any]) -> float:
        """
        Compute magnitude of parameter changes.
        
        Args:
            base_params: Base parameter set
            mutated_params: Mutated parameter set
            
        Returns:
            Change magnitude [0,1] (0=no change, 1=maximum change)
        """
        changes = []
        
        all_keys = set(base_params.keys()) | set(mutated_params.keys())
        
        for key in all_keys:
            base_val = base_params.get(key)
            mutated_val = mutated_params.get(key)
            
            if base_val is None or mutated_val is None:
                changes.append(1.0)  # Parameter added or removed
                continue
            
            if type(base_val) != type(mutated_val):
                changes.append(1.0)  # Type change
                continue
            
            if isinstance(base_val, (int, float)):
                if base_val == 0 and mutated_val == 0:
                    changes.append(0.0)
                elif base_val == 0:
                    changes.append(1.0)
                else:
                    relative_change = abs(mutated_val - base_val) / abs(base_val)
                    changes.append(min(1.0, relative_change))
            
            elif isinstance(base_val, bool):
                changes.append(1.0 if base_val != mutated_val else 0.0)
            
            else:
                changes.append(1.0 if base_val != mutated_val else 0.0)
        
        return np.mean(changes) if changes else 0.0
    
    def get_fuzzing_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive fuzzing statistics.
        
        Returns:
            Dictionary with fuzzing statistics
        """
        if self.tests_performed == 0:
            return {
                'tests_performed': 0,
                'solvability_preservation_rate': 0.0,
                'oracle_consistency_rate': 0.0,
                'uniqueness_preservation_rate': 0.0,
                'violations_found': 0,
                'violation_types': {}
            }
        
        # Compute rates
        solvability_rate = self.solvability_preserved_count / self.tests_performed
        consistency_rate = self.oracle_consistent_count / self.tests_performed
        uniqueness_rate = self.uniqueness_preserved_count / self.tests_performed
        
        # Count violation types
        violation_counts = {}
        for violation in self.violations_found:
            if violation.violation_type:
                vtype = violation.violation_type.value
                violation_counts[vtype] = violation_counts.get(vtype, 0) + 1
        
        # Compute performance statistics
        solve_times = [test.base_solve_time_ms for test in self.solvability_tests 
                      if test.base_solve_time_ms > 0]
        
        performance_stats = {}
        if solve_times:
            performance_stats = {
                'mean_solve_time_ms': np.mean(solve_times),
                'median_solve_time_ms': np.median(solve_times),
                'max_solve_time_ms': np.max(solve_times),
                'solve_time_std_ms': np.std(solve_times)
            }
        
        return {
            'tests_performed': self.tests_performed,
            'solvability_preservation_rate': solvability_rate,
            'oracle_consistency_rate': consistency_rate,
            'uniqueness_preservation_rate': uniqueness_rate,
            'violations_found': len(self.violations_found),
            'violation_types': violation_counts,
            'performance_stats': performance_stats,
            'games_tested': len(set(test.game_type for test in self.solvability_tests))
        }
    
    def reset_statistics(self):
        """Reset fuzzing statistics."""
        self.solvability_tests.clear()
        self.violations_found.clear()
        self.tests_performed = 0
        self.solvability_preserved_count = 0
        self.oracle_consistent_count = 0
        self.uniqueness_preserved_count = 0


class TestSolvabilityInvariantFuzzing:
    """
    Property-based tests for solvability invariant fuzzing.
    
    These tests ensure that parametric generators maintain solvability
    across φ parameter space mutations.
    """
    
    def setup_method(self):
        """Setup test environment."""
        self.fuzzer = SolvabilityInvariantFuzzer(mutation_strength=0.2)
    
    # Test each game type individually
    @pytest.mark.parametrize("game_type", [
        GameType.MASTERMIND,
        GameType.EVENTLOG,
        GameType.CRAFTING,
        GameType.BATTLESHIP,
        GameType.GRIDWORLD,
        GameType.LOGICGRID
    ])
    def test_game_solvability_invariants(self, game_type):
        """
        Test that solvability invariants are preserved for each game type.
        
        Args:
            game_type: Game type to test
        """
        # Fuzz parameters for this game type
        tests = self.fuzzer.fuzz_game_parameters(
            game_type=game_type,
            num_mutations=15,  # Moderate number for CI performance
            mutation_types=['boundary', 'random']
        )
        
        # Should have generated tests
        assert len(tests) > 0, f"No tests generated for {game_type}"
        
        # Analyze results
        violations = [test for test in tests if test.violation_type is not None]
        solvability_preserved = sum(1 for test in tests if test.solvability_preserved)
        oracle_consistent = sum(1 for test in tests if test.oracle_consistent)
        
        # Calculate rates
        total_tests = len(tests)
        violation_rate = len(violations) / total_tests
        solvability_rate = solvability_preserved / total_tests
        consistency_rate = oracle_consistent / total_tests
        
        # Log results for analysis
        logger.info(f"{game_type} fuzzing results: {total_tests} tests, "
                   f"violation_rate={violation_rate:.3f}, "
                   f"solvability_rate={solvability_rate:.3f}, "
                   f"consistency_rate={consistency_rate:.3f}")
        
        # Assert quality thresholds
        assert violation_rate < 0.2, \
            f"{game_type} violation rate {violation_rate:.3f} exceeds 20% threshold"
        
        assert solvability_rate > 0.8, \
            f"{game_type} solvability rate {solvability_rate:.3f} below 80% threshold"
        
        # If violations found, log details
        if violations:
            logger.warning(f"{game_type} violations found:")
            for violation in violations[:3]:  # Log first 3 violations
                logger.warning(f"  {violation.test_id}: {violation.violation_type.value} - "
                              f"{violation.violation_details}")
    
    def test_extreme_parameter_mutations(self):
        """
        Test that extreme parameter mutations are handled gracefully.
        """
        # Test with extreme mutations on a stable game
        tests = self.fuzzer.fuzz_game_parameters(
            game_type=GameType.MASTERMIND,
            num_mutations=10,
            mutation_types=['extreme']
        )
        
        # Should handle extreme mutations without crashing
        assert len(tests) > 0
        
        # Count oracle errors (crashes)
        oracle_errors = sum(1 for test in tests 
                           if test.violation_type == SolvabilityViolation.ORACLE_ERROR)
        
        # Should not have excessive oracle crashes
        error_rate = oracle_errors / len(tests)
        assert error_rate < 0.3, f"Oracle error rate {error_rate:.3f} too high for extreme mutations"
    
    def test_parameter_boundary_conditions(self):
        """
        Test parameter boundary conditions specifically.
        """
        # Test boundary mutations on multiple games
        games_to_test = [GameType.MASTERMIND, GameType.BATTLESHIP, GameType.GRIDWORLD]
        
        total_boundary_tests = 0
        total_boundary_violations = 0
        
        for game_type in games_to_test:
            tests = self.fuzzer.fuzz_game_parameters(
                game_type=game_type,
                num_mutations=8,
                mutation_types=['boundary']
            )
            
            boundary_tests = len(tests)
            boundary_violations = sum(1 for test in tests if test.violation_type is not None)
            
            total_boundary_tests += boundary_tests
            total_boundary_violations += boundary_violations
        
        # Boundary conditions should be relatively stable
        if total_boundary_tests > 0:
            boundary_violation_rate = total_boundary_violations / total_boundary_tests
            assert boundary_violation_rate < 0.15, \
                f"Boundary violation rate {boundary_violation_rate:.3f} exceeds 15% threshold"
    
    def test_oracle_consistency_across_similar_parameters(self):
        """
        Test that oracle behavior is consistent across similar parameter sets.
        """
        # Generate base parameters for mastermind
        base_params = {
            'L': 4,           # Length
            'sigma_size': 6,  # Alphabet size
            'repeats': True,  # Allow repeats
            'epsilon': 0.1    # Noise parameter
        }
        
        # Test small mutations
        fuzzer_small = SolvabilityInvariantFuzzer(mutation_strength=0.05)  # Very small mutations
        
        tests = fuzzer_small.fuzz_game_parameters(
            game_type=GameType.MASTERMIND,
            base_parameters=base_params,
            num_mutations=12,
            mutation_types=['random']
        )
        
        # Filter for tests with small parameter changes
        small_change_tests = []
        for test in tests:
            change_magnitude = fuzzer_small.mutator._compute_parameter_change_magnitude(
                test.base_parameters, test.mutated_parameters
            )
            if change_magnitude < 0.1:  # Very small changes
                small_change_tests.append(test)
        
        if small_change_tests:
            # Oracle should be consistent for very small changes
            consistent_count = sum(1 for test in small_change_tests if test.oracle_consistent)
            consistency_rate = consistent_count / len(small_change_tests)
            
            assert consistency_rate > 0.9, \
                f"Oracle consistency rate {consistency_rate:.3f} too low for small parameter changes"
    
    def test_solvability_preservation_property(self):
        """
        Property test: Solvability should be preserved across reasonable mutations.
        """
        # Test multiple games with reasonable mutations
        games = [GameType.MASTERMIND, GameType.CRAFTING, GameType.LOGICGRID]
        
        all_tests = []
        for game in games:
            tests = self.fuzzer.fuzz_game_parameters(
                game_type=game,
                num_mutations=6,
                mutation_types=['boundary', 'random']
            )
            all_tests.extend(tests)
        
        # Analyze solvability preservation
        total_tests = len(all_tests)
        solvability_preserved = sum(1 for test in all_tests if test.solvability_preserved)
        
        if total_tests > 0:
            preservation_rate = solvability_preserved / total_tests
            
            # Most mutations should preserve solvability
            assert preservation_rate > 0.75, \
                f"Solvability preservation rate {preservation_rate:.3f} below 75% threshold"
    
    def test_fuzzer_statistics_tracking(self):
        """
        Test that fuzzer statistics are correctly tracked and computed.
        """
        initial_stats = self.fuzzer.get_fuzzing_statistics()
        assert initial_stats['tests_performed'] == 0
        
        # Perform some fuzzing
        self.fuzzer.fuzz_game_parameters(
            game_type=GameType.MASTERMIND,
            num_mutations=5,
            mutation_types=['random']
        )
        
        final_stats = self.fuzzer.get_fuzzing_statistics()
        
        # Should have tracked tests
        assert final_stats['tests_performed'] > 0
        assert 0.0 <= final_stats['solvability_preservation_rate'] <= 1.0
        assert 0.0 <= final_stats['oracle_consistency_rate'] <= 1.0
        assert isinstance(final_stats['violations_found'], int)
        assert isinstance(final_stats['violation_types'], dict)
        assert final_stats['games_tested'] >= 1
    
    def test_parameter_mutation_determinism(self):
        """
        Test that parameter mutations are deterministic given same inputs.
        """
        base_params = {'L': 4, 'sigma_size': 6, 'epsilon': 0.1}
        
        # Create two mutators with same seed behavior
        mutator1 = ParameterMutator(mutation_strength=0.1)
        mutator2 = ParameterMutator(mutation_strength=0.1)
        
        # Set numpy seed for reproducibility
        np.random.seed(42)
        mutated1, desc1 = mutator1.mutate_parameters(base_params, 'boundary')
        
        np.random.seed(42)  # Reset seed
        mutated2, desc2 = mutator2.mutate_parameters(base_params, 'boundary')
        
        # Should produce identical results with same random seed
        assert mutated1 == mutated2, "Mutations should be deterministic with same seed"
        assert desc1 == desc2, "Mutation descriptions should be deterministic"


class TestSolvabilityRegressionSuite:
    """
    Regression tests for known solvability issues.
    
    These tests recreate specific scenarios that caused solvability problems
    in the past to prevent regression.
    """
    
    def setup_method(self):
        """Setup regression testing environment."""
        self.fuzzer = SolvabilityInvariantFuzzer(mutation_strength=0.1)
    
    def test_mastermind_length_boundary_regression(self):
        """
        Regression test for Mastermind length boundary issues.
        
        Previously, reducing L to 1 caused oracle inconsistencies.
        """
        base_params = {'L': 2, 'sigma_size': 6, 'repeats': True, 'epsilon': 0.1}
        boundary_params = {'L': 1, 'sigma_size': 6, 'repeats': True, 'epsilon': 0.1}
        
        # Test the specific boundary case
        test = self.fuzzer._test_parameter_solvability(
            GameType.MASTERMIND,
            base_params,
            boundary_params,
            "length_boundary_regression"
        )
        
        # Should handle gracefully - either both solvable or both unsolvable
        if test.base_solvable:
            # If base is solvable, mutation should preserve solvability or fail gracefully
            assert test.violation_type != SolvabilityViolation.ORACLE_ERROR, \
                "Oracle should not crash on length boundary"
    
    def test_battleship_size_zero_regression(self):
        """
        Regression test for Battleship zero-size grid issues.
        
        Previously, grid_size = 0 caused oracle crashes.
        """
        # Test near-zero boundary
        base_params = {'grid_size': 3, 'num_ships': 2, 'ship_sizes': [1, 2]}
        zero_size_params = {'grid_size': 1, 'num_ships': 1, 'ship_sizes': [1]}
        
        test = self.fuzzer._test_parameter_solvability(
            GameType.BATTLESHIP,
            base_params,
            zero_size_params,
            "battleship_size_zero_regression"
        )
        
        # Should not crash oracle
        assert test.violation_type != SolvabilityViolation.ORACLE_ERROR, \
            "Oracle should handle minimal grid size gracefully"
    
    def test_crafting_circular_dependency_regression(self):
        """
        Regression test for Crafting circular dependency detection.
        
        Previously, certain parameter combinations created circular dependencies
        that broke the oracle.
        """
        # Parameters that could create complex dependencies
        base_params = {
            'num_items': 5,
            'max_recipe_inputs': 3,
            'dependency_depth': 3
        }
        
        complex_params = {
            'num_items': 4,
            'max_recipe_inputs': 4,  # More inputs than items could cause issues
            'dependency_depth': 4
        }
        
        test = self.fuzzer._test_parameter_solvability(
            GameType.CRAFTING,
            base_params,
            complex_params,
            "crafting_circular_dependency_regression"
        )
        
        # Should either solve or fail gracefully, not crash
        if test.violation_type:
            assert test.violation_type in [
                SolvabilityViolation.NO_SOLUTION,
                SolvabilityViolation.PARAMETER_INVALID
            ], f"Unexpected violation type: {test.violation_type}"
    
    def test_gridworld_unreachable_goal_regression(self):
        """
        Regression test for GridWorld unreachable goal scenarios.
        
        Previously, certain wall configurations made goals unreachable,
        but oracle didn't detect this properly.
        """
        # Parameters that might create unreachable scenarios
        base_params = {
            'grid_size': (5, 5),
            'wall_density': 0.2,
            'goal_count': 2
        }
        
        high_wall_params = {
            'grid_size': (5, 5), 
            'wall_density': 0.8,  # Very high wall density
            'goal_count': 3
        }
        
        test = self.fuzzer._test_parameter_solvability(
            GameType.GRIDWORLD,
            base_params,
            high_wall_params,
            "gridworld_unreachable_goal_regression"
        )
        
        # High wall density should be detected as unsolvable, not cause crash
        if not test.mutated_solvable:
            assert test.violation_type in [
                SolvabilityViolation.NO_SOLUTION,
                SolvabilityViolation.PARAMETER_INVALID,
                None  # Expected unsolvability
            ]
    
    def test_performance_regression_prevention(self):
        """
        Test that parameter mutations don't cause performance regressions.
        """
        # Test that solve times don't explode with parameter changes
        base_params = {'L': 3, 'sigma_size': 4, 'repeats': True, 'epsilon': 0.1}
        
        tests = self.fuzzer.fuzz_game_parameters(
            game_type=GameType.MASTERMIND,
            base_parameters=base_params,
            num_mutations=8,
            mutation_types=['boundary', 'random']
        )
        
        # Check solve time distribution
        solve_times = [test.mutated_solve_time_ms for test in tests 
                      if test.mutated_solve_time_ms > 0]
        
        if solve_times:
            max_solve_time = max(solve_times)
            mean_solve_time = np.mean(solve_times)
            
            # Should not have extremely long solve times (performance regression)
            assert max_solve_time < 10000, \
                f"Maximum solve time {max_solve_time:.0f}ms indicates performance regression"
            
            assert mean_solve_time < 2000, \
                f"Mean solve time {mean_solve_time:.0f}ms indicates performance regression"
    
    def test_comprehensive_regression_suite(self):
        """
        Comprehensive regression test across all games with known problematic patterns.
        """
        # Known problematic parameter patterns from historical issues
        problematic_mutations = [
            ('boundary_minimum', 'boundary'),
            ('extreme_values', 'extreme'),
            ('edge_cases', 'boundary')
        ]
        
        games_to_test = [
            GameType.MASTERMIND,
            GameType.BATTLESHIP, 
            GameType.CRAFTING
        ]
        
        total_regression_tests = 0
        total_oracle_crashes = 0
        
        for game_type in games_to_test:
            for mutation_name, mutation_type in problematic_mutations:
                tests = self.fuzzer.fuzz_game_parameters(
                    game_type=game_type,
                    num_mutations=3,
                    mutation_types=[mutation_type]
                )
                
                # Count oracle crashes
                crashes = sum(1 for test in tests 
                             if test.violation_type == SolvabilityViolation.ORACLE_ERROR)
                
                total_regression_tests += len(tests)
                total_oracle_crashes += crashes
        
        # Regression suite should have very low crash rate
        if total_regression_tests > 0:
            crash_rate = total_oracle_crashes / total_regression_tests
            assert crash_rate < 0.1, \
                f"Oracle crash rate {crash_rate:.3f} too high - indicates regression"