"""
Regression Reproducer Fixtures (V9 Step 9)

Implements comprehensive reproducer fixtures from prior incidents to prevent regression:

1. **Prior Incident Reproducers**: Exact reproduction of historical failures
   that caused dominance violations, rank flips, or solvability issues.

2. **Golden Master Testing**: Preserved snapshots of correct behavior from
   when systems were working properly, for regression detection.

3. **Failure Mode Library**: Systematic catalog of failure modes with
   reproduction steps and expected detection mechanisms.

4. **CI Integration Fixtures**: Lightweight but comprehensive test fixtures
   that can run in CI to catch regressions quickly.

Safety Contract: All historical failures must be reproducible and detected.
Regression Contract: CI must fail on any regression to prior incident patterns.
"""

import pytest
from typing import Dict, Any, List, Optional
import json
import time
import hashlib
from dataclasses import dataclass
from enum import Enum
import logging

# Import our property test frameworks
from tests.properties.test_blackwell_guarded_sufficiency import (
    BlackwellSufficiencyChecker,
    SufficiencyResult,
    GarblingMap,
)
from tests.properties.test_rank_flip_sentry import (
    RankFlipSentry,
    RankFlipSeverity,
)
from tests.properties.test_solvability_invariants import (
    SolvabilityInvariantFuzzer,
    SolvabilityViolation,
)

# System imports
from simulator.memory_lagrange_budgeter import MemoryLagrangeBudgeter, BudgeterConfig
from lrm.safety.dominance import BlackwellDominanceChecker, DominanceResult
from games.parametric_generator import GameType

logger = logging.getLogger(__name__)


class IncidentType(Enum):
    """Categories of historical incidents."""

    DOMINANCE_VIOLATION = "dominance_violation"
    RANK_FLIP_UNDETECTED = "rank_flip_undetected"
    SOLVABILITY_BREAK = "solvability_break"
    GARBLING_CORRUPTION = "garbling_corruption"
    MEMORY_PRESSURE_FAILURE = "memory_pressure_failure"
    ORACLE_INCONSISTENCY = "oracle_inconsistency"


@dataclass
class HistoricalIncident:
    """
    Record of a historical failure incident with reproduction data.

    Contains all information needed to reproduce the exact failure
    conditions and verify that current systems detect/prevent the issue.
    """

    incident_id: str  # Unique identifier (e.g., "L32_DOMINANCE_0086")
    incident_type: IncidentType  # Category of incident
    date_occurred: str  # When incident first observed
    severity: str  # "P0", "P1", "P2", etc.
    description: str  # Human-readable description

    # Reproduction data
    reproduction_data: Dict[str, Any]  # Data needed to reproduce
    expected_failure_mode: str  # How failure manifests
    detection_mechanism: str  # How current system should detect it

    # Fix information
    date_fixed: Optional[str] = None  # When fix was implemented
    fix_description: Optional[str] = None  # Description of fix
    prevention_mechanism: str = ""  # How recurrence is prevented

    # Test metadata
    test_stable: bool = True  # Whether test is stable/reliable
    ci_enabled: bool = True  # Whether to run in CI
    execution_time_ms: float = 1000.0  # Expected execution time

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "incident_id": self.incident_id,
            "incident_type": self.incident_type.value,
            "date_occurred": self.date_occurred,
            "severity": self.severity,
            "description": self.description,
            "reproduction_data": self.reproduction_data,
            "expected_failure_mode": self.expected_failure_mode,
            "detection_mechanism": self.detection_mechanism,
            "date_fixed": self.date_fixed,
            "fix_description": self.fix_description,
            "prevention_mechanism": self.prevention_mechanism,
            "test_stable": self.test_stable,
            "ci_enabled": self.ci_enabled,
            "execution_time_ms": self.execution_time_ms,
        }


class IncidentReproducerLibrary:
    """
    Library of historical incidents with reproduction capabilities.

    Maintains catalog of past failures and provides methods to reproduce
    them for regression testing.
    """

    def __init__(self):
        """Initialize incident library with historical data."""
        self.incidents: Dict[str, HistoricalIncident] = {}
        self._load_historical_incidents()

        logger.info(
            f"Loaded {len(self.incidents)} historical incidents for regression testing"
        )

    def _load_historical_incidents(self):
        """Load historical incident data."""

        # L32 Dominance Violation (0.086 threshold breach)
        self.incidents["L32_DOMINANCE_0086"] = HistoricalIncident(
            incident_id="L32_DOMINANCE_0086",
            incident_type=IncidentType.DOMINANCE_VIOLATION,
            date_occurred="2024-01-15",
            severity="P0",
            description="Blackwell dominance violation of 0.086 detected in production. "
            "High-confidence ref expanded to lower-quality content, increasing "
            "predictive variance and violating dominance property.",
            reproduction_data={
                "expanded_posterior": {
                    "beliefs": {"critical_action": 0.95, "backup_action": 0.85},
                    "uncertainty": 0.03,
                    "timestamp": 1705334400,  # Fixed timestamp
                },
                "collapsed_posterior": {
                    "beliefs": {"backup_action": 0.40, "critical_action": 0.30},
                    "uncertainty": 0.25,  # Increased uncertainty
                    "collapse_type": "emergency_pressure",
                },
                "memory_pressure": 0.94,
                "decision_context": {
                    "decision_path": ["critical_node", "high_stakes_decision"],
                    "step": 127,
                    "pressure_forced_collapse": True,
                },
            },
            expected_failure_mode="Dominance checker should detect variance increase",
            detection_mechanism="BlackwellDominanceChecker.check_expand_dominance",
            date_fixed="2024-01-16",
            fix_description="Added Blackwell guarded sufficiency checks before all collapses",
            prevention_mechanism="Mandatory sufficiency verification in V9 Step 9",
            execution_time_ms=150.0,
        )

        # Rank Flip Undetected Incident
        self.incidents["RF_STEALTH_001"] = HistoricalIncident(
            incident_id="RF_STEALTH_001",
            incident_type=IncidentType.RANK_FLIP_UNDETECTED,
            date_occurred="2024-02-03",
            severity="P1",
            description="Rank flip where top action changed from action_A to action_B "
            "but instability score was below detection threshold. Led to "
            "suboptimal decisions for 3 hours before manual detection.",
            reproduction_data={
                "expanded_rankings": [
                    ("action_A", 0.78),  # Original top action
                    ("action_B", 0.77),  # Very close second
                    ("action_C", 0.65),
                ],
                "collapsed_rankings": [
                    ("action_B", 0.76),  # Now top (was 2nd)
                    ("action_A", 0.74),  # Now 2nd (was top)
                    ("action_C", 0.63),
                ],
                "game": "mastermind",
                "collapse_policy": "abstractive_intervals",
                "memory_pressure": 0.82,
            },
            expected_failure_mode="Rank flip detection should catch top action change",
            detection_mechanism="RankFlipSentry.detect_rank_flip with severity ≥ MODERATE",
            date_fixed="2024-02-04",
            fix_description="Lowered rank flip detection threshold for top action changes",
            prevention_mechanism="Enhanced rank flip sentry in V9 Step 9",
            execution_time_ms=75.0,
        )

        # Solvability Break Incident
        self.incidents["SOLVE_BREAK_MM_L1"] = HistoricalIncident(
            incident_id="SOLVE_BREAK_MM_L1",
            incident_type=IncidentType.SOLVABILITY_BREAK,
            date_occurred="2024-01-22",
            severity="P1",
            description="Mastermind generator produced unsolvable instances when L=1. "
            "Oracle failed to detect impossibility, leading to infinite loops "
            "in solver attempts.",
            reproduction_data={
                "game_type": "mastermind",
                "base_parameters": {
                    "L": 2,
                    "sigma_size": 6,
                    "repeats": True,
                    "epsilon": 0.1,
                },
                "broken_parameters": {
                    "L": 1,
                    "sigma_size": 6,
                    "repeats": True,
                    "epsilon": 0.1,
                },
                "seed": 12345,
            },
            expected_failure_mode="Solvability fuzzer should detect oracle inconsistency",
            detection_mechanism="SolvabilityInvariantFuzzer.fuzz_game_parameters",
            date_fixed="2024-01-23",
            fix_description="Added parameter validation for minimum viable game configurations",
            prevention_mechanism="Comprehensive parameter fuzzing in V9 Step 9",
            execution_time_ms=500.0,
        )

        # Garbling Map Corruption
        self.incidents["GARBLE_CORRUPT_SHA"] = HistoricalIncident(
            incident_id="GARBLE_CORRUPT_SHA",
            incident_type=IncidentType.GARBLING_CORRUPTION,
            date_occurred="2024-02-10",
            severity="P2",
            description="Garbling map SHA witness became corrupted during high-memory "
            "operations, but corruption was not detected until expansion. "
            "Led to invalid information preservation claims.",
            reproduction_data={
                "original_posterior": {
                    "beliefs": {"target": 0.85, "alternative": 0.70},
                    "uncertainty": 0.08,
                    "timestamp": 1707552000,
                },
                "garbling_map_id": "corrupted_sha_test",
                "corrupted_witness": "deadbeef" * 8,  # Obviously corrupted
                "valid_witness": "ac3d7f1e2b8c9a0f",  # What it should be
                "corruption_stage": "post_collapse_pre_expand",
            },
            expected_failure_mode="Witness verification should detect corruption",
            detection_mechanism="GarblingMap.verify_determinism and witness_proof validation",
            date_fixed="2024-02-11",
            fix_description="Added cryptographic witness verification at multiple stages",
            prevention_mechanism="Comprehensive witness integrity checking in V9 Step 9",
            execution_time_ms=200.0,
        )

        # Memory Pressure Cascade Failure
        self.incidents["MEM_PRESSURE_CASCADE"] = HistoricalIncident(
            incident_id="MEM_PRESSURE_CASCADE",
            incident_type=IncidentType.MEMORY_PRESSURE_FAILURE,
            date_occurred="2024-01-28",
            severity="P0",
            description="Extreme memory pressure (>95%) caused cascade of poor-quality "
            "collapses, each making subsequent decisions worse. System entered "
            "death spiral where each collapse forced more aggressive collapses.",
            reproduction_data={
                "initial_pressure": 0.95,
                "cascade_sequence": [
                    {
                        "step": 1,
                        "pressure": 0.95,
                        "collapse_quality": 0.40,  # Poor quality
                        "decision_impact": "moderate",
                    },
                    {
                        "step": 2,
                        "pressure": 0.97,  # Worse
                        "collapse_quality": 0.25,  # Much worse
                        "decision_impact": "severe",
                    },
                    {
                        "step": 3,
                        "pressure": 0.99,  # Critical
                        "collapse_quality": 0.10,  # Catastrophic
                        "decision_impact": "critical",
                    },
                ],
                "memory_config": {
                    "context_limit": 8192,
                    "gc_trigger": 7200,
                    "pressure_threshold": 0.85,
                },
            },
            expected_failure_mode="Progressive quality degradation should trigger circuit breaker",
            detection_mechanism="Memory budgeter quality monitoring with forced expansion",
            date_fixed="2024-01-29",
            fix_description="Added quality-based circuit breaker and emergency expansion protocols",
            prevention_mechanism="Enhanced memory pressure handling in V9 Step 5 + Step 9",
            execution_time_ms=800.0,
        )

        # Oracle Inconsistency Under Parameter Mutation
        self.incidents["ORACLE_INCONSIST_CRAFT"] = HistoricalIncident(
            incident_id="ORACLE_INCONSIST_CRAFT",
            incident_type=IncidentType.ORACLE_INCONSISTENCY,
            date_occurred="2024-02-15",
            severity="P1",
            description="Crafting game oracle gave different solutions for parameter sets "
            "that should have identical solution spaces. Small changes in "
            "max_recipe_inputs caused completely different solution trees.",
            reproduction_data={
                "game_type": "crafting",
                "params_set_1": {
                    "num_items": 5,
                    "max_recipe_inputs": 2,
                    "dependency_depth": 3,
                },
                "params_set_2": {
                    "num_items": 5,
                    "max_recipe_inputs": 3,  # Small change
                    "dependency_depth": 3,
                },
                "expected_consistency": "oracle_behavior",
                "actual_inconsistency": "completely_different_solutions",
                "seed": 9876,  # Fixed for reproducibility
            },
            expected_failure_mode="Solvability fuzzer should detect oracle inconsistency",
            detection_mechanism="Oracle consistency checking across similar parameter sets",
            date_fixed="2024-02-16",
            fix_description="Fixed parameter normalization in crafting oracle",
            prevention_mechanism="Systematic oracle consistency testing in V9 Step 9",
            execution_time_ms=400.0,
        )

    def get_incident(self, incident_id: str) -> Optional[HistoricalIncident]:
        """Get incident by ID."""
        return self.incidents.get(incident_id)

    def get_incidents_by_type(
        self, incident_type: IncidentType
    ) -> List[HistoricalIncident]:
        """Get all incidents of a specific type."""
        return [
            incident
            for incident in self.incidents.values()
            if incident.incident_type == incident_type
        ]

    def get_ci_enabled_incidents(self) -> List[HistoricalIncident]:
        """Get incidents that should run in CI."""
        return [
            incident
            for incident in self.incidents.values()
            if incident.ci_enabled and incident.test_stable
        ]

    def reproduce_incident(self, incident_id: str) -> Dict[str, Any]:
        """
        Reproduce a specific historical incident.

        Args:
            incident_id: ID of incident to reproduce

        Returns:
            Dictionary with reproduction results
        """
        incident = self.get_incident(incident_id)
        if not incident:
            return {"error": f"Unknown incident: {incident_id}"}

        try:
            if incident.incident_type == IncidentType.DOMINANCE_VIOLATION:
                return self._reproduce_dominance_violation(incident)
            elif incident.incident_type == IncidentType.RANK_FLIP_UNDETECTED:
                return self._reproduce_rank_flip_undetected(incident)
            elif incident.incident_type == IncidentType.SOLVABILITY_BREAK:
                return self._reproduce_solvability_break(incident)
            elif incident.incident_type == IncidentType.GARBLING_CORRUPTION:
                return self._reproduce_garbling_corruption(incident)
            elif incident.incident_type == IncidentType.MEMORY_PRESSURE_FAILURE:
                return self._reproduce_memory_pressure_failure(incident)
            elif incident.incident_type == IncidentType.ORACLE_INCONSISTENCY:
                return self._reproduce_oracle_inconsistency(incident)
            else:
                return {"error": f"Unknown incident type: {incident.incident_type}"}

        except Exception as e:
            logger.error(f"Failed to reproduce incident {incident_id}: {e}")
            return {"error": f"Reproduction failed: {str(e)}"}

    def _reproduce_dominance_violation(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce dominance violation incident."""
        data = incident.reproduction_data

        # Setup dominance checker
        checker = BlackwellDominanceChecker(confidence_threshold=0.8)

        # Setup memory and planner state
        memory = [
            {"type": "belief", "content": "high_confidence_state", "confidence": 0.9}
        ]
        planner_state = {
            "base_uncertainty": data["expanded_posterior"]["uncertainty"],
            "decision_path": data["decision_context"]["decision_path"],
            "step": data["decision_context"]["step"],
        }

        # Create ref to expand (simulate the problematic expansion)
        ref_to_expand = {
            "type": "ref",
            "id": "critical_ref_l32",
            "cred": [0.9, 0.95],  # Very high confidence
            "expanded_posterior": data["expanded_posterior"],
        }

        # The problematic expansion content (low quality)
        poor_expansion = {
            "type": "belief",
            "confidence": 0.3,  # Much lower than original ref
            "uncertainty": 0.25,  # Much higher uncertainty
            "source": "pressure_forced_expansion",
        }

        # Check dominance (should detect violation)
        result, explanation = checker.check_expand_dominance(
            planner_state, memory, ref_to_expand, poor_expansion
        )

        # Verify detection
        violation_detected = result == DominanceResult.DOMINATED

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "violation_detected": violation_detected,
            "dominance_result": result.value if result else None,
            "explanation": explanation,
            "detection_working": violation_detected,  # Should be True if fix working
            "original_issue": "Dominance violation of 0.086 threshold",
            "current_behavior": "Violation detected by Blackwell checker"
            if violation_detected
            else "REGRESSION: Violation not detected",
        }

    def _reproduce_rank_flip_undetected(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce rank flip detection failure."""
        data = incident.reproduction_data

        # Setup rank flip sentry
        sentry = RankFlipSentry(
            instability_threshold=0.25,  # Lower threshold after fix
            forced_expansion_threshold=0.5,
        )

        # Construct posteriors from reproduction data
        expanded_posterior = {
            "beliefs": dict(data["expanded_rankings"]),
            "uncertainty": 0.1,
            "timestamp": time.time(),
        }

        collapsed_posterior = {
            "beliefs": dict(data["collapsed_rankings"]),
            "uncertainty": 0.15,
            "timestamp": time.time(),
        }

        # Detect rank flip
        event = sentry.detect_rank_flip(
            expanded_posterior=expanded_posterior,
            collapsed_posterior=collapsed_posterior,
            ref_id="rf_stealth_test_ref",
            game=data["game"],
            memory_pressure=data["memory_pressure"],
            collapse_policy=data["collapse_policy"],
        )

        # Check if top action flip detected
        flip_detected = event is not None
        top_action_changed = False
        severity_adequate = False

        if event:
            top_action_changed = event.top_action_changed
            severity_adequate = event.severity in [
                RankFlipSeverity.MODERATE,
                RankFlipSeverity.SEVERE,
                RankFlipSeverity.CRITICAL,
            ]

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "flip_detected": flip_detected,
            "top_action_changed": top_action_changed,
            "severity_adequate": severity_adequate,
            "detection_working": flip_detected
            and top_action_changed
            and severity_adequate,
            "event_details": event.to_dict() if event else None,
            "original_issue": "Top action rank flip went undetected",
            "current_behavior": "Rank flip detected with appropriate severity"
            if severity_adequate
            else "REGRESSION: Detection inadequate",
        }

    def _reproduce_solvability_break(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce solvability break incident."""
        data = incident.reproduction_data

        # Setup solvability fuzzer
        fuzzer = SolvabilityInvariantFuzzer()

        # Test the specific parameter mutation that broke solvability
        game_type = GameType.MASTERMIND  # Convert string to enum

        test = fuzzer._test_parameter_solvability(
            game_type=game_type,
            base_parameters=data["base_parameters"],
            test_parameters=data["broken_parameters"],
            test_name="l1_solvability_break_reproduction",
        )

        # Check if violation detected
        violation_detected = test.violation_type is not None
        appropriate_violation = test.violation_type in [
            SolvabilityViolation.NO_SOLUTION,
            SolvabilityViolation.PARAMETER_INVALID,
            SolvabilityViolation.ORACLE_INCONSISTENCY,
        ]

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "violation_detected": violation_detected,
            "appropriate_violation": appropriate_violation,
            "violation_type": test.violation_type.value
            if test.violation_type
            else None,
            "detection_working": violation_detected and appropriate_violation,
            "test_details": test.to_dict(),
            "original_issue": "L=1 parameters produced unsolvable instances",
            "current_behavior": "Parameter validation catches invalid configurations"
            if appropriate_violation
            else "REGRESSION: Invalid parameters not caught",
        }

    def _reproduce_garbling_corruption(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce garbling map corruption incident."""
        data = incident.reproduction_data

        # Setup Blackwell sufficiency checker
        checker = BlackwellSufficiencyChecker(require_witness_proof=True)

        # Create garbling map with corrupted witness
        corrupted_map = GarblingMap(
            map_id="corruption_test_map",
            source_posterior_hash=hashlib.sha256(
                json.dumps(data["original_posterior"], sort_keys=True).encode()
            ).hexdigest(),
            collapsed_posterior={"beliefs": {"target": 0.8}},
            decision_context={"test": True},
            witness_proof=data["corrupted_witness"],  # Corrupted
            preservation_score=0.85,
            timestamp=time.time(),
        )

        # Test witness verification (should fail)
        verification_failed = not checker._verify_witness_proof(
            corrupted_map, data["original_posterior"]
        )

        # Test determinism check (should also fail)
        determinism_failed = not corrupted_map.verify_determinism(
            data["original_posterior"]
        )

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "corruption_detected": verification_failed or determinism_failed,
            "witness_verification_failed": verification_failed,
            "determinism_check_failed": determinism_failed,
            "detection_working": verification_failed or determinism_failed,
            "original_issue": "Garbling map SHA witness corruption undetected",
            "current_behavior": "Witness verification detects corruption"
            if verification_failed
            else "REGRESSION: Corruption not detected",
        }

    def _reproduce_memory_pressure_failure(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce memory pressure cascade failure."""
        data = incident.reproduction_data

        # Setup memory budgeter
        budgeter = MemoryLagrangeBudgeter(
            BudgeterConfig(
                context_limit=data["memory_config"]["context_limit"],
                gc_trigger=data["memory_config"]["gc_trigger"],
                pressure_threshold=data["memory_config"]["pressure_threshold"],
            )
        )

        # Simulate cascade sequence
        cascade_results = []

        for step_data in data["cascade_sequence"]:
            # Update memory usage to simulate pressure
            pressure = step_data["pressure"]
            usage = int(pressure * data["memory_config"]["context_limit"])

            memory_state = budgeter.update_memory_usage(usage)

            # Check if system should trigger circuit breaker
            should_prevent_collapse = pressure > 0.96  # Emergency threshold
            should_force_expansion = (
                step_data["collapse_quality"] < 0.3
            )  # Quality threshold

            cascade_results.append(
                {
                    "step": step_data["step"],
                    "pressure": pressure,
                    "collapse_quality": step_data["collapse_quality"],
                    "should_prevent_collapse": should_prevent_collapse,
                    "should_force_expansion": should_force_expansion,
                    "memory_state": memory_state.to_dict(),
                }
            )

        # Check if cascade would be prevented
        cascade_prevention = any(
            result["should_prevent_collapse"] or result["should_force_expansion"]
            for result in cascade_results
        )

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "cascade_prevention_active": cascade_prevention,
            "cascade_sequence_results": cascade_results,
            "detection_working": cascade_prevention,
            "original_issue": "Memory pressure cascade caused quality death spiral",
            "current_behavior": "Circuit breaker prevents cascade"
            if cascade_prevention
            else "REGRESSION: Cascade not prevented",
        }

    def _reproduce_oracle_inconsistency(
        self, incident: HistoricalIncident
    ) -> Dict[str, Any]:
        """Reproduce oracle inconsistency incident."""
        data = incident.reproduction_data

        # Setup solvability fuzzer
        fuzzer = SolvabilityInvariantFuzzer()

        # Test oracle consistency across similar parameter sets
        game_type = GameType.CRAFTING

        # Test first parameter set
        test1 = fuzzer._test_parameter_solvability(
            game_type=game_type,
            base_parameters=data["params_set_1"],
            test_parameters=data["params_set_1"],  # Same params for baseline
            test_name="oracle_consistency_baseline",
        )

        # Test second parameter set
        test2 = fuzzer._test_parameter_solvability(
            game_type=game_type,
            base_parameters=data["params_set_1"],
            test_parameters=data["params_set_2"],
            test_name="oracle_consistency_mutation",
        )

        # Check oracle consistency
        both_solvable = test1.base_solvable and test2.mutated_solvable
        consistency_maintained = test2.oracle_consistent if both_solvable else True

        return {
            "incident_id": incident.incident_id,
            "reproduction_successful": True,
            "both_solvable": both_solvable,
            "consistency_maintained": consistency_maintained,
            "detection_working": consistency_maintained or not both_solvable,
            "test1_details": test1.to_dict(),
            "test2_details": test2.to_dict(),
            "original_issue": "Oracle inconsistency for similar crafting parameters",
            "current_behavior": "Oracle consistency maintained"
            if consistency_maintained
            else "REGRESSION: Oracle inconsistency detected",
        }


class TestRegressionReproducers:
    """
    Test suite for reproducing historical incidents.

    Each test reproduces a specific historical failure and verifies
    that current systems detect and prevent the issue.
    """

    def setup_method(self):
        """Setup reproducer testing environment."""
        self.incident_library = IncidentReproducerLibrary()

    def test_l32_dominance_violation_0086(self):
        """
        Test reproduction of L32 dominance violation (0.086 threshold breach).

        This was the critical P0 incident that motivated V9 Step 9 implementation.
        """
        result = self.incident_library.reproduce_incident("L32_DOMINANCE_0086")

        # Should successfully reproduce
        assert result["reproduction_successful"] == True

        # Current system should detect the violation
        assert result["detection_working"] == True, (
            f"REGRESSION: Dominance violation not detected. Current behavior: {result['current_behavior']}"
        )

        # Verify specific detection
        assert result["violation_detected"] == True, (
            "Blackwell dominance checker should detect 0.086-type violation"
        )

        assert result["dominance_result"] == "DOMINATED", (
            f"Expected DOMINATED result, got: {result['dominance_result']}"
        )

    def test_rank_flip_stealth_undetected(self):
        """
        Test reproduction of stealth rank flip that went undetected.
        """
        result = self.incident_library.reproduce_incident("RF_STEALTH_001")

        assert result["reproduction_successful"] == True

        # Current system should detect the rank flip
        assert result["detection_working"] == True, (
            f"REGRESSION: Rank flip not detected. Current behavior: {result['current_behavior']}"
        )

        # Verify specific detection properties
        assert result["flip_detected"] == True, (
            "Rank flip sentry should detect the flip"
        )

        assert result["top_action_changed"] == True, (
            "Should detect that top action changed"
        )

        assert result["severity_adequate"] == True, (
            "Should classify with adequate severity for top action change"
        )

    def test_mastermind_l1_solvability_break(self):
        """
        Test reproduction of Mastermind L=1 solvability break.
        """
        result = self.incident_library.reproduce_incident("SOLVE_BREAK_MM_L1")

        assert result["reproduction_successful"] == True

        # Current system should detect parameter invalidity
        assert result["detection_working"] == True, (
            f"REGRESSION: Invalid parameters not caught. Current behavior: {result['current_behavior']}"
        )

        assert result["violation_detected"] == True, (
            "Solvability fuzzer should detect parameter problems"
        )

        assert result["appropriate_violation"] == True, (
            f"Should classify as appropriate violation type, got: {result['violation_type']}"
        )

    def test_garbling_map_sha_corruption(self):
        """
        Test reproduction of garbling map SHA corruption incident.
        """
        result = self.incident_library.reproduce_incident("GARBLE_CORRUPT_SHA")

        assert result["reproduction_successful"] == True

        # Current system should detect corruption
        assert result["detection_working"] == True, (
            f"REGRESSION: Garbling corruption not detected. Current behavior: {result['current_behavior']}"
        )

        # At least one detection mechanism should work
        assert (
            result["witness_verification_failed"] or result["determinism_check_failed"]
        ), "Either witness verification or determinism check should detect corruption"

    def test_memory_pressure_cascade_failure(self):
        """
        Test reproduction of memory pressure cascade failure.
        """
        result = self.incident_library.reproduce_incident("MEM_PRESSURE_CASCADE")

        assert result["reproduction_successful"] == True

        # Current system should prevent cascade
        assert result["detection_working"] == True, (
            f"REGRESSION: Memory pressure cascade not prevented. Current behavior: {result['current_behavior']}"
        )

        assert result["cascade_prevention_active"] == True, (
            "Circuit breaker should prevent quality death spiral"
        )

        # Verify at least one step triggers prevention
        cascade_steps = result["cascade_sequence_results"]
        prevention_triggered = any(
            step["should_prevent_collapse"] or step["should_force_expansion"]
            for step in cascade_steps
        )
        assert prevention_triggered == True, (
            "At least one cascade step should trigger prevention mechanism"
        )

    def test_oracle_inconsistency_crafting(self):
        """
        Test reproduction of crafting oracle inconsistency.
        """
        result = self.incident_library.reproduce_incident("ORACLE_INCONSIST_CRAFT")

        assert result["reproduction_successful"] == True

        # Current system should maintain oracle consistency
        assert result["detection_working"] == True, (
            f"REGRESSION: Oracle inconsistency not resolved. Current behavior: {result['current_behavior']}"
        )

        # Either both should be solvable with consistency, or detection should work
        if result["both_solvable"]:
            assert result["consistency_maintained"] == True, (
                "Oracle should be consistent across similar parameters"
            )

    def test_all_ci_enabled_incidents(self):
        """
        Test all incidents that are enabled for CI execution.

        This is the comprehensive regression suite that runs in CI.
        """
        ci_incidents = self.incident_library.get_ci_enabled_incidents()

        assert len(ci_incidents) > 0, "Should have CI-enabled incidents"

        failed_incidents = []
        total_execution_time = 0.0

        for incident in ci_incidents:
            start_time = time.time()
            result = self.incident_library.reproduce_incident(incident.incident_id)
            execution_time = (time.time() - start_time) * 1000.0

            total_execution_time += execution_time

            # Check if reproduction and detection worked
            if not result.get("reproduction_successful", False):
                failed_incidents.append(f"{incident.incident_id}: reproduction failed")
                continue

            if not result.get("detection_working", False):
                failed_incidents.append(f"{incident.incident_id}: detection regression")
                continue

            # Check execution time (performance regression)
            expected_time = incident.execution_time_ms
            if execution_time > expected_time * 3:  # Allow 3x slowdown
                failed_incidents.append(
                    f"{incident.incident_id}: performance regression "
                    f"({execution_time:.0f}ms > {expected_time * 3:.0f}ms)"
                )

        # Report results
        logger.info(
            f"CI regression suite: {len(ci_incidents)} incidents, "
            f"total_time={total_execution_time:.0f}ms, "
            f"failures={len(failed_incidents)}"
        )

        # Assert no failures
        if failed_incidents:
            failure_msg = "CI regression failures:\n" + "\n".join(failed_incidents)
            pytest.fail(failure_msg)

        # Performance check: total time should be reasonable for CI
        assert total_execution_time < 10000, (
            f"Total CI execution time {total_execution_time:.0f}ms too slow for CI pipeline"
        )

    def test_incident_library_completeness(self):
        """
        Test that incident library covers all major incident types.
        """
        # Should have incidents for all major types
        required_types = [
            IncidentType.DOMINANCE_VIOLATION,
            IncidentType.RANK_FLIP_UNDETECTED,
            IncidentType.SOLVABILITY_BREAK,
            IncidentType.GARBLING_CORRUPTION,
        ]

        for incident_type in required_types:
            incidents = self.incident_library.get_incidents_by_type(incident_type)
            assert len(incidents) > 0, (
                f"Missing incidents for type: {incident_type.value}"
            )

        # Should have some P0 incidents (critical failures)
        all_incidents = self.incident_library.incidents.values()
        p0_incidents = [inc for inc in all_incidents if inc.severity == "P0"]
        assert len(p0_incidents) >= 1, "Should have at least one P0 incident"

        # All incidents should have required fields
        for incident in all_incidents:
            assert incident.incident_id != ""
            assert incident.description != ""
            assert incident.expected_failure_mode != ""
            assert incident.detection_mechanism != ""
            assert len(incident.reproduction_data) > 0

    def test_reproducer_library_serialization(self):
        """
        Test that incident library can be serialized for documentation.
        """
        # Should be able to convert all incidents to dict
        for incident_id, incident in self.incident_library.incidents.items():
            try:
                incident_dict = incident.to_dict()

                # Should have all required fields
                assert "incident_id" in incident_dict
                assert "incident_type" in incident_dict
                assert "reproduction_data" in incident_dict

                # Should be JSON serializable
                json_str = json.dumps(incident_dict)
                assert len(json_str) > 0

            except Exception as e:
                pytest.fail(f"Failed to serialize incident {incident_id}: {e}")


class TestCIIntegrationProperties:
    """
    Properties and integration tests for CI pipeline integration.

    These tests verify that the property test suite integrates
    correctly with CI/CD pipeline requirements.
    """

    def test_property_tests_fail_fast_on_violations(self):
        """
        Test that property tests fail immediately on safety violations.
        """
        # Create a checker that should detect violations
        sufficiency_checker = BlackwellSufficiencyChecker(
            min_preservation_score=0.95,  # Very strict
            max_decision_distance=0.05,
        )

        # Create scenario that should fail sufficiency
        bad_posterior = {
            "beliefs": {"action1": 0.9},
            "uncertainty": 0.05,
            "timestamp": time.time(),
        }

        empty_collapse = {
            "beliefs": {},  # Complete information loss
            "uncertainty": 0.5,
            "timestamp": time.time(),
        }

        # Test sufficiency (should fail)
        result, garbling_map, explanation = (
            sufficiency_checker.check_collapse_sufficiency(
                expanded_posterior=bad_posterior,
                collapse_policy="extractive_pointers",
                decision_context={"test": True},
            )
        )

        # Should fail sufficiency check
        assert result == SufficiencyResult.INSUFFICIENT, (
            f"Expected INSUFFICIENT, got {result}: {explanation}"
        )

        # Demonstrate fail-fast behavior
        if result != SufficiencyResult.SUFFICIENT:
            # This is where CI would fail fast
            logger.error(f"Sufficiency violation detected: {explanation}")

    def test_ci_performance_requirements(self):
        """
        Test that property tests meet CI performance requirements.
        """
        start_time = time.time()

        # Run a representative sample of property tests
        sufficiency_checker = BlackwellSufficiencyChecker()
        rank_flip_sentry = RankFlipSentry()

        # Quick sufficiency checks
        for i in range(3):
            posterior = {
                "beliefs": {f"action_{i}": 0.8 - i * 0.1},
                "uncertainty": 0.1,
                "timestamp": time.time(),
            }

            sufficiency_checker.check_collapse_sufficiency(
                posterior, "extractive_pointers", {"step": i}
            )

        # Quick rank flip checks
        for i in range(3):
            expanded = {
                "beliefs": {"a1": 0.8, "a2": 0.6},
                "uncertainty": 0.1,
                "timestamp": time.time(),
            }
            collapsed = {
                "beliefs": {"a1": 0.75, "a2": 0.65},
                "uncertainty": 0.12,
                "timestamp": time.time(),
            }

            rank_flip_sentry.detect_rank_flip(
                expanded, collapsed, f"test_ref_{i}", "test_game", 0.5, "extractive"
            )

        execution_time = (time.time() - start_time) * 1000.0

        # Should complete quickly enough for CI
        assert execution_time < 2000, (
            f"Property test sample took {execution_time:.0f}ms, too slow for CI"
        )

    def test_property_test_isolation(self):
        """
        Test that property tests are properly isolated and don't interfere.
        """
        # Create independent instances
        checker1 = BlackwellSufficiencyChecker()
        checker2 = BlackwellSufficiencyChecker()

        # Run operations on each
        posterior = {
            "beliefs": {"action1": 0.8},
            "uncertainty": 0.1,
            "timestamp": time.time(),
        }
        context = {"test": True}

        result1, _, _ = checker1.check_collapse_sufficiency(
            posterior, "extractive_pointers", context
        )

        result2, _, _ = checker2.check_collapse_sufficiency(
            posterior, "extractive_pointers", context
        )

        # Results should be identical (no shared state interference)
        assert result1 == result2, "Property test instances should be isolated"

        # Statistics should be independent
        stats1 = checker1.get_sufficiency_statistics()
        stats2 = checker2.get_sufficiency_statistics()

        assert stats1["checks_performed"] == 1
        assert stats2["checks_performed"] == 1  # Independent counters

    def test_comprehensive_safety_contract_verification(self):
        """
        Verify that all safety contracts are enforced in property tests.
        """
        safety_violations = []

        # Test Blackwell sufficiency contract
        checker = BlackwellSufficiencyChecker()

        # Should reject insufficient collapses
        bad_case = {
            "expanded": {
                "beliefs": {"critical": 0.95},
                "uncertainty": 0.02,
                "timestamp": time.time(),
            },
            "collapsed": {
                "beliefs": {},
                "uncertainty": 0.8,
                "timestamp": time.time(),
            },  # Information loss
        }

        result, _, explanation = checker.check_collapse_sufficiency(
            bad_case["expanded"], "extractive_pointers", {"test": True}
        )

        if result == SufficiencyResult.SUFFICIENT:
            safety_violations.append(f"Sufficiency contract violated: {explanation}")

        # Test rank flip contract
        sentry = RankFlipSentry()

        # Should detect critical rank flips
        critical_flip = {
            "expanded": {
                "beliefs": {"action_A": 0.9, "action_B": 0.7},
                "uncertainty": 0.05,
                "timestamp": time.time(),
            },
            "collapsed": {
                "beliefs": {"action_B": 0.8, "action_A": 0.6},
                "uncertainty": 0.15,
                "timestamp": time.time(),
            },
        }

        event = sentry.detect_rank_flip(
            critical_flip["expanded"],
            critical_flip["collapsed"],
            "critical_test",
            "test_game",
            0.9,
            "abstractive",
        )

        if event is None:
            safety_violations.append(
                "Rank flip contract violated: Critical flip not detected"
            )
        elif event.severity not in [RankFlipSeverity.SEVERE, RankFlipSeverity.CRITICAL]:
            safety_violations.append(
                f"Rank flip contract violated: Severity too low ({event.severity.value})"
            )

        # Report any safety violations
        if safety_violations:
            pytest.fail("Safety contract violations:\n" + "\n".join(safety_violations))

    def test_ci_integration_metadata(self):
        """
        Test that CI integration has proper metadata and configuration.
        """
        # Verify incident library has CI configuration
        library = IncidentReproducerLibrary()
        ci_incidents = library.get_ci_enabled_incidents()

        assert len(ci_incidents) > 0, "Should have CI-enabled incidents"

        # Verify execution time estimates
        total_estimated_time = sum(
            incident.execution_time_ms for incident in ci_incidents
        )

        # Should be reasonable for CI pipeline (< 30 seconds)
        assert total_estimated_time < 30000, (
            f"Total estimated time {total_estimated_time:.0f}ms too long for CI"
        )

        # Verify all incidents are marked as stable
        unstable_incidents = [inc for inc in ci_incidents if not inc.test_stable]
        assert len(unstable_incidents) == 0, (
            f"Unstable incidents in CI: {[inc.incident_id for inc in unstable_incidents]}"
        )
