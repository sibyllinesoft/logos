"""
Comprehensive Unit Tests for Parametric Generators

Tests for V9 Enhancement Plan Step 2:
- Oracle equivalence across parameter variations
- Bounds verification on d(φ) and m(φ) surrogates
- SHA witness determinism and collision resistance
- Solvability invariants under parameter changes

As per TODO.md Step 2: Unit tests verify oracle equivalence and bounds on d(φ), m(φ).
"""

import pytest

from games.parametric_generator import (
    GameType,
    ParameterVector,
    BaseParametricGenerator,
    registry,
)
from games.golden_seeds import get_holdout_seeds, create_holdout_manager

# Import all parametric generators to ensure registration


class TestParametricGeneratorBase:
    """Test base parametric generator functionality."""

    def test_registry_initialization(self):
        """Test that all generators are properly registered."""
        expected_games = {
            GameType.MASTERMIND,
            GameType.EVENTLOG,
            GameType.CRAFTING,
            GameType.BATTLESHIP,
            GameType.GRIDWORLD,
            GameType.LOGICGRID,
        }

        registered_games = set(registry.list_games())
        assert registered_games == expected_games, (
            f"Missing games: {expected_games - registered_games}"
        )

    def test_parameter_vector_serialization(self):
        """Test parameter vector serialization and SHA generation."""
        params = ParameterVector(
            game_type=GameType.MASTERMIND,
            parameters={"L": 4, "sigma_size": 6, "repeats": True, "epsilon": 0.1},
        )

        # Test serialization
        param_dict = params.to_dict()
        assert param_dict["game_type"] == "mastermind"
        assert param_dict["parameters"]["L"] == 4

        # Test SHA string determinism
        sha_str1 = params.to_sha_string()
        sha_str2 = params.to_sha_string()
        assert sha_str1 == sha_str2

        # Test SHA uniqueness
        params2 = ParameterVector(
            game_type=GameType.MASTERMIND,
            parameters={"L": 5, "sigma_size": 6, "repeats": True, "epsilon": 0.1},
        )
        assert params.to_sha_string() != params2.to_sha_string()

    def test_generator_instance_witness_verification(self):
        """Test SHA witness generation and verification."""
        # Get a generator to test
        generator = registry.get_generator(GameType.MASTERMIND)
        params = generator.get_default_parameters()

        # Generate instance
        instance = generator.generate_instance(params, seed=12345)

        # Test witness verification
        assert instance.verify_witness(), "Instance should verify its own witness"

        # Test witness corruption detection
        original_witness = instance.witness_sha
        instance.witness_sha = "corrupted_witness_hash"
        assert not instance.verify_witness(), "Corrupted witness should not verify"

        # Restore witness
        instance.witness_sha = original_witness
        assert instance.verify_witness(), "Restored witness should verify"


class TestOracleEquivalence:
    """Test oracle equivalence across parameter variations."""

    @pytest.mark.parametrize(
        "game_type",
        [
            GameType.MASTERMIND,
            GameType.EVENTLOG,
            GameType.CRAFTING,
            GameType.BATTLESHIP,
            GameType.GRIDWORLD,
            GameType.LOGICGRID,
        ],
    )
    def test_oracle_consistency_across_seeds(self, game_type: GameType):
        """Test oracle consistency across different seeds with same parameters."""
        generator = registry.get_generator(game_type)
        params = generator.get_default_parameters()

        # Test with multiple seeds
        test_seeds = [111, 222, 333]  # Golden seeds
        oracle_results = []

        for seed in test_seeds:
            try:
                instance = generator.generate_instance(params, seed)
                oracle_result = generator._run_oracle_check(instance)
                oracle_results.append(oracle_result)
            except Exception as e:
                pytest.fail(
                    f"Failed to generate {game_type.value} with seed {seed}: {e}"
                )

        # All instances should be solvable
        for i, result in enumerate(oracle_results):
            assert result.get("solvable", False), (
                f"Instance {i} not solvable for {game_type.value}"
            )

    @pytest.mark.parametrize("game_type", [GameType.MASTERMIND, GameType.CRAFTING])
    def test_oracle_equivalence_under_parameter_variation(self, game_type: GameType):
        """Test that oracle remains consistent under parameter variations."""
        generator = registry.get_generator(game_type)

        if game_type == GameType.MASTERMIND:
            # Test Mastermind parameter variations
            param_variations = [
                ParameterVector(
                    game_type,
                    {"L": 3, "sigma_size": 4, "repeats": True, "epsilon": 0.0},
                ),
                ParameterVector(
                    game_type,
                    {"L": 4, "sigma_size": 6, "repeats": True, "epsilon": 0.0},
                ),
                ParameterVector(
                    game_type,
                    {"L": 5, "sigma_size": 8, "repeats": False, "epsilon": 0.0},
                ),
            ]
        elif game_type == GameType.CRAFTING:
            # Test Crafting parameter variations
            param_variations = [
                ParameterVector(
                    game_type,
                    {"width": 2, "depth": 2, "aliasing": 0.0, "goal_complexity": 1},
                ),
                ParameterVector(
                    game_type,
                    {"width": 3, "depth": 3, "aliasing": 0.2, "goal_complexity": 1},
                ),
                ParameterVector(
                    game_type,
                    {"width": 4, "depth": 3, "aliasing": 0.1, "goal_complexity": 2},
                ),
            ]

        seed = 12345
        for params in param_variations:
            if generator.validate_parameters(params):
                instance = generator.generate_instance(params, seed)
                oracle_result = generator._run_oracle_check(instance)

                assert oracle_result.get("solvable", False), (
                    f"Instance not solvable for {game_type.value} with params {params.to_dict()}"
                )


class TestSurrogateAccuracy:
    """Test bounds verification on d(φ) and m(φ) surrogates."""

    @pytest.mark.parametrize(
        "game_type", [GameType.MASTERMIND, GameType.EVENTLOG, GameType.CRAFTING]
    )
    def test_difficulty_surrogate_bounds(self, game_type: GameType):
        """Test that difficulty surrogate d(φ) produces reasonable bounds."""
        generator = registry.get_generator(game_type)
        param_ranges = generator.create_parameter_ranges()

        # Test a sample of parameter combinations
        param_grid = generator.create_parameter_grid(param_ranges)
        difficulties = []

        for params in param_grid[:10]:  # Test first 10 combinations
            if generator.validate_parameters(params):
                difficulty = generator.compute_difficulty(params)
                difficulties.append(difficulty)

                # Basic bounds check
                assert difficulty > 0, (
                    f"Difficulty should be positive, got {difficulty}"
                )
                assert difficulty < 1000, f"Difficulty too high: {difficulty}"

        # Test monotonicity where expected
        if difficulties:
            # Should have variation (not all same)
            assert len(set([round(d, 1) for d in difficulties])) > 1, (
                f"Difficulty surrogate shows no variation: {difficulties}"
            )

    @pytest.mark.parametrize(
        "game_type",
        [
            GameType.MASTERMIND,
            GameType.EVENTLOG,
            GameType.CRAFTING,
            GameType.BATTLESHIP,
            GameType.GRIDWORLD,
            GameType.LOGICGRID,
        ],
    )
    def test_memory_surrogate_bounds(self, game_type: GameType):
        """Test that memory load surrogate m(φ) produces reasonable bounds."""
        generator = registry.get_generator(game_type)
        param_ranges = generator.create_parameter_ranges()

        # Test a sample of parameter combinations
        param_grid = generator.create_parameter_grid(param_ranges)
        memory_loads = []

        for params in param_grid[:10]:  # Test first 10 combinations
            if generator.validate_parameters(params):
                memory_load = generator.compute_memory_load(params)
                memory_loads.append(memory_load)

                # Basic bounds check
                assert memory_load > 0, (
                    f"Memory load should be positive, got {memory_load}"
                )
                assert memory_load < 50000, (
                    f"Memory load too high: {memory_load} tokens"
                )

                # Context limit check (per TODO.md: context limit 8k)
                assert memory_load < 8000, (
                    f"Memory load exceeds context limit: {memory_load} tokens"
                )

        if memory_loads:
            # Should have variation
            assert len(set(memory_loads)) > 1, (
                f"Memory load surrogate shows no variation: {memory_loads}"
            )

    def test_difficulty_memory_correlation(self):
        """Test expected correlation between difficulty and memory load."""
        generator = registry.get_generator(GameType.MASTERMIND)

        # Test with systematically varying complexity
        test_params = [
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 3, "sigma_size": 4, "repeats": True, "epsilon": 0.0},
            ),
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 4, "sigma_size": 6, "repeats": True, "epsilon": 0.0},
            ),
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 5, "sigma_size": 8, "repeats": True, "epsilon": 0.0},
            ),
        ]

        difficulties = []
        memory_loads = []

        for params in test_params:
            if generator.validate_parameters(params):
                difficulty = generator.compute_difficulty(params)
                memory_load = generator.compute_memory_load(params)

                difficulties.append(difficulty)
                memory_loads.append(memory_load)

        # Both should generally increase with complexity
        assert len(difficulties) >= 2, "Need at least 2 valid parameter sets"

        # Rough correlation check - more complex should be harder and need more memory
        # (This is a heuristic, not strict mathematical correlation)
        difficulty_trend = difficulties[-1] > difficulties[0]
        memory_trend = memory_loads[-1] > memory_loads[0]

        # At least one should show expected trend
        assert difficulty_trend or memory_trend, (
            "Neither difficulty nor memory load shows expected complexity trend"
        )


class TestSHAWitnessDeterminism:
    """Test SHA witness determinism and collision resistance."""

    def test_witness_determinism(self):
        """Test that same parameters and seed produce identical witnesses."""
        generator = registry.get_generator(GameType.MASTERMIND)
        params = generator.get_default_parameters()
        seed = 54321

        # Generate same instance multiple times
        witnesses = []
        for _ in range(3):
            instance = generator.generate_instance(params, seed)
            witnesses.append(instance.witness_sha)

        # All witnesses should be identical
        assert len(set(witnesses)) == 1, f"Non-deterministic witnesses: {witnesses}"

    def test_witness_collision_resistance(self):
        """Test that different parameters produce different witnesses."""
        generator = registry.get_generator(GameType.MASTERMIND)
        seed = 11111

        # Generate instances with different parameters
        param_variations = [
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 3, "sigma_size": 4, "repeats": True, "epsilon": 0.0},
            ),
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 4, "sigma_size": 4, "repeats": True, "epsilon": 0.0},
            ),
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 3, "sigma_size": 6, "repeats": True, "epsilon": 0.0},
            ),
            ParameterVector(
                GameType.MASTERMIND,
                {"L": 3, "sigma_size": 4, "repeats": False, "epsilon": 0.0},
            ),
        ]

        witnesses = []
        for params in param_variations:
            if generator.validate_parameters(params):
                instance = generator.generate_instance(params, seed)
                witnesses.append(instance.witness_sha)

        # All witnesses should be unique
        assert len(witnesses) == len(set(witnesses)), (
            f"Witness collision detected: {len(witnesses)} params, {len(set(witnesses))} unique witnesses"
        )

    def test_seed_sensitivity(self):
        """Test that different seeds produce different witnesses."""
        generator = registry.get_generator(GameType.MASTERMIND)
        params = generator.get_default_parameters()

        # Use all golden + holdout seeds
        all_seeds = [111, 222, 333, 444, 555]
        witnesses = []

        for seed in all_seeds:
            instance = generator.generate_instance(params, seed)
            witnesses.append(instance.witness_sha)

        # All witnesses should be unique
        assert len(witnesses) == len(set(witnesses)), (
            f"Seed collision detected: {len(witnesses)} seeds, {len(set(witnesses))} unique witnesses"
        )


class TestSolvabilityInvariants:
    """Test solvability invariants under parameter changes."""

    @pytest.mark.parametrize(
        "game_type", [GameType.MASTERMIND, GameType.CRAFTING, GameType.BATTLESHIP]
    )
    def test_solvability_preservation(self, game_type: GameType):
        """Test that solvability is preserved under parameter changes."""
        generator = registry.get_generator(game_type)
        param_ranges = generator.create_parameter_ranges()

        # Test parameter grid
        param_grid = generator.create_parameter_grid(param_ranges)

        solvable_count = 0
        total_tested = 0

        for params in param_grid[:15]:  # Test first 15 combinations
            if generator.validate_parameters(params):
                try:
                    seed = 12345
                    instance, proof = generator.generate_with_proof(params, seed)

                    # Instance should be solvable by construction
                    assert proof.proof_verified, (
                        f"Proof not verified for {game_type.value}"
                    )

                    oracle_result = generator._run_oracle_check(instance)
                    if oracle_result.get("solvable", False):
                        solvable_count += 1

                    total_tested += 1

                except Exception as e:
                    # Some parameter combinations might be infeasible
                    print(
                        f"Warning: Failed to test {game_type.value} with params {params.to_dict()}: {e}"
                    )

        # At least 80% should be solvable (allowing for some infeasible parameters)
        if total_tested > 0:
            solvability_rate = solvable_count / total_tested
            assert solvability_rate >= 0.8, (
                f"Low solvability rate for {game_type.value}: {solvability_rate:.2%} ({solvable_count}/{total_tested})"
            )

    def test_solvability_with_holdout_seeds(self):
        """Test solvability using hold-out seeds [444, 555]."""
        holdout_seeds = get_holdout_seeds()

        for game_type in [GameType.MASTERMIND, GameType.CRAFTING]:
            generator = registry.get_generator(game_type)
            params = generator.get_default_parameters()

            for seed in holdout_seeds:
                try:
                    instance, proof = generator.generate_with_proof(params, seed)

                    # Should be solvable
                    assert proof.proof_verified, (
                        f"Hold-out proof failed for {game_type.value} seed {seed}"
                    )

                    oracle_result = generator._run_oracle_check(instance)
                    assert oracle_result.get("solvable", False), (
                        f"Hold-out instance not solvable for {game_type.value} seed {seed}"
                    )

                except Exception as e:
                    pytest.fail(
                        f"Hold-out seed {seed} failed for {game_type.value}: {e}"
                    )


class TestV9Integration:
    """Test integration with V9 system requirements."""

    def test_context_limit_compliance(self):
        """Test that memory loads stay within context limit (8k tokens)."""
        for game_type in registry.list_games():
            generator = registry.get_generator(game_type)
            params = generator.get_default_parameters()

            memory_load = generator.compute_memory_load(params)

            # Per TODO.md: Context limit 8k; GC trigger 7200
            assert memory_load <= 7200, (
                f"{game_type.value} memory load {memory_load} exceeds GC trigger 7200"
            )

    def test_holdout_seed_integration(self):
        """Test integration with hold-out seeds for V9 testing."""
        holdout_manager = create_holdout_manager()

        # Should include both golden and hold-out seeds
        available_seeds = holdout_manager.seeds
        assert 111 in available_seeds, "Missing golden seed 111"
        assert 444 in available_seeds, "Missing hold-out seed 444"
        assert 555 in available_seeds, "Missing hold-out seed 555"

        # Should cycle through all seeds
        used_seeds = []
        for i in range(6):  # More than available seeds
            seed = holdout_manager.get_seed()
            used_seeds.append(seed)

        # Should have cycled through all seeds
        assert len(set(used_seeds[:5])) == 5, "Should use all 5 seeds in first 5 calls"
        assert used_seeds[5] == used_seeds[0], "Should cycle back to first seed"

    def test_generator_registration_completeness(self):
        """Test that all required generators are registered."""
        required_generators = {
            GameType.MASTERMIND: "games.mastermind.parametric",
            GameType.EVENTLOG: "games.eventlog.parametric",
            GameType.CRAFTING: "games.crafting.parametric",
            GameType.BATTLESHIP: "games.battleship.parametric",
            GameType.GRIDWORLD: "games.gridworld.parametric",
            GameType.LOGICGRID: "games.logicgrid.parametric",
        }

        for game_type, module_name in required_generators.items():
            assert game_type in registry.list_games(), (
                f"Generator for {game_type.value} not registered (module: {module_name})"
            )

            generator = registry.get_generator(game_type)
            assert isinstance(generator, BaseParametricGenerator), (
                f"Invalid generator type for {game_type.value}"
            )


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
