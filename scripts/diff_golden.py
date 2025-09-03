#!/usr/bin/env python3
"""
Differential Testing with Golden Snapshot Validation
=====================================================

Comprehensive differential testing framework that validates system behavior
against golden snapshots and detects regressions. Ensures oracle consistency,
index/query contract verification, and golden snapshot regression detection
as specified in TODO.md.

Key Features:
- Golden snapshot generation and comparison
- Oracle consistency validation across versions
- Index/query contract verification
- Regression detection with detailed diff analysis
- Behavioral drift measurement
- Automatic snapshot update recommendations

Usage:
    python scripts/diff_golden.py --in artifacts/golden/ --out artifacts/differential.json
"""

import argparse
import json
import logging
import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import difflib

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.oracles import Oracle
from games.mastermind.oracle import MastermindOracle
from games.battleship.oracle import BattleshipOracle
from games.eventlog.oracle import EventLogOracle
from games.logicgrid.oracle import LogicGridOracle
from games.gridworld.oracle import GridworldOracle
from games.crafting.oracle import CraftingOracle
from lrm.memory.index import MemoryIndex

logger = logging.getLogger(__name__)


@dataclass
class GoldenSnapshot:
    """Represents a golden snapshot of system behavior."""

    snapshot_id: str
    test_name: str
    input_data: Any
    expected_output: Any
    metadata: Dict[str, Any]
    timestamp: float
    version: str
    checksum: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "test_name": self.test_name,
            "input_data": self.input_data,
            "expected_output": self.expected_output,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
            "version": self.version,
            "checksum": self.checksum,
        }


@dataclass
class DifferentialResult:
    """Result of differential testing comparison."""

    test_name: str
    snapshot_id: str
    matches_golden: bool
    actual_output: Any
    expected_output: Any
    diff_summary: Optional[str]
    diff_details: Optional[List[str]]
    similarity_score: float
    regression_severity: str  # 'none', 'minor', 'major', 'critical'
    execution_time: float
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_name": self.test_name,
            "snapshot_id": self.snapshot_id,
            "matches_golden": self.matches_golden,
            "actual_output": self.actual_output,
            "expected_output": self.expected_output,
            "diff_summary": self.diff_summary,
            "diff_details": self.diff_details,
            "similarity_score": self.similarity_score,
            "regression_severity": self.regression_severity,
            "execution_time": self.execution_time,
            "error_message": self.error_message,
        }


class GoldenSnapshotManager:
    """Manages golden snapshots for differential testing."""

    def __init__(self, golden_dir: Path):
        self.golden_dir = golden_dir
        self.golden_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots: Dict[str, GoldenSnapshot] = {}

    def create_snapshot(
        self,
        test_name: str,
        input_data: Any,
        expected_output: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GoldenSnapshot:
        """Create a new golden snapshot."""
        snapshot_id = hashlib.md5(
            f"{test_name}_{str(input_data)}".encode()
        ).hexdigest()[:12]

        # Calculate checksum
        content_str = json.dumps(
            {"input": input_data, "output": expected_output},
            sort_keys=True,
            default=str,
        )
        checksum = hashlib.sha256(content_str.encode()).hexdigest()

        snapshot = GoldenSnapshot(
            snapshot_id=snapshot_id,
            test_name=test_name,
            input_data=input_data,
            expected_output=expected_output,
            metadata=metadata or {},
            timestamp=time.time(),
            version="1.0",  # Would track actual version
            checksum=checksum,
        )

        self.snapshots[snapshot_id] = snapshot
        return snapshot

    def save_snapshots(self):
        """Save all snapshots to disk."""
        snapshots_file = self.golden_dir / "golden_snapshots.json"
        snapshot_data = {
            "snapshots": {
                sid: snapshot.to_dict() for sid, snapshot in self.snapshots.items()
            },
            "metadata": {
                "created": time.time(),
                "total_snapshots": len(self.snapshots),
                "version": "1.0",
            },
        }

        with open(snapshots_file, "w") as f:
            json.dump(snapshot_data, f, indent=2, default=str)

        logger.info(
            f"💾 Saved {len(self.snapshots)} golden snapshots to {snapshots_file}"
        )

    def load_snapshots(self) -> bool:
        """Load snapshots from disk."""
        snapshots_file = self.golden_dir / "golden_snapshots.json"

        if not snapshots_file.exists():
            logger.warning(f"Golden snapshots file not found: {snapshots_file}")
            return False

        try:
            with open(snapshots_file, "r") as f:
                data = json.load(f)

            snapshot_dicts = data.get("snapshots", {})

            for sid, snapshot_dict in snapshot_dicts.items():
                snapshot = GoldenSnapshot(
                    snapshot_id=snapshot_dict["snapshot_id"],
                    test_name=snapshot_dict["test_name"],
                    input_data=snapshot_dict["input_data"],
                    expected_output=snapshot_dict["expected_output"],
                    metadata=snapshot_dict.get("metadata", {}),
                    timestamp=snapshot_dict["timestamp"],
                    version=snapshot_dict.get("version", "1.0"),
                    checksum=snapshot_dict["checksum"],
                )
                self.snapshots[sid] = snapshot

            logger.info(
                f"📂 Loaded {len(self.snapshots)} golden snapshots from {snapshots_file}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to load golden snapshots: {e}")
            return False

    def get_snapshot(self, snapshot_id: str) -> Optional[GoldenSnapshot]:
        """Get a specific snapshot by ID."""
        return self.snapshots.get(snapshot_id)

    def list_snapshots(self) -> List[GoldenSnapshot]:
        """Get all snapshots."""
        return list(self.snapshots.values())


class OracleConsistencyTester:
    """Tests oracle consistency across different implementations."""

    def __init__(self, snapshot_manager: GoldenSnapshotManager):
        self.snapshot_manager = snapshot_manager
        self.oracles = {
            "mastermind": MastermindOracle,
            "battleship": BattleshipOracle,
            "eventlog": EventLogOracle,
            "logicgrid": LogicGridOracle,
            "gridworld": GridworldOracle,
            "crafting": CraftingOracle,
        }

    def generate_oracle_snapshots(
        self, seeds: List[int] = [111, 222, 333]
    ) -> List[GoldenSnapshot]:
        """Generate golden snapshots for oracle consistency testing."""
        snapshots = []

        for oracle_name, oracle_class in self.oracles.items():
            for seed in seeds:
                try:
                    # Create oracle instance
                    oracle = oracle_class(seed=seed)

                    # Generate test episode
                    episode = oracle.generate_episode()

                    # Test various oracle operations
                    test_cases = self._generate_oracle_test_cases(oracle, episode)

                    for test_case in test_cases:
                        snapshot = self.snapshot_manager.create_snapshot(
                            test_name=f"oracle_{oracle_name}_{test_case['operation']}",
                            input_data={
                                "oracle_type": oracle_name,
                                "seed": seed,
                                "episode_state": episode,
                                "operation": test_case["operation"],
                                "parameters": test_case["parameters"],
                            },
                            expected_output=test_case["expected_output"],
                            metadata={
                                "oracle_type": oracle_name,
                                "test_type": "oracle_consistency",
                                "seed": seed,
                                "operation": test_case["operation"],
                            },
                        )
                        snapshots.append(snapshot)

                except Exception as e:
                    logger.warning(
                        f"Failed to generate snapshots for {oracle_name}: {e}"
                    )
                    continue

        logger.info(f"📸 Generated {len(snapshots)} oracle consistency snapshots")
        return snapshots

    def _generate_oracle_test_cases(
        self, oracle: Oracle, episode: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Generate test cases for a specific oracle."""
        test_cases = []

        try:
            # Test basic oracle operations
            if hasattr(oracle, "evaluate_guess") and "secret" in episode:
                # Generate a few test guesses
                if isinstance(episode.get("secret"), list):
                    test_guesses = [
                        [1, 2, 3, 4][: len(episode["secret"])],
                        [0] * len(episode["secret"]),
                        episode["secret"][:],  # Correct guess
                    ]

                    for guess in test_guesses:
                        try:
                            result = oracle.evaluate_guess(episode, guess)
                            test_cases.append(
                                {
                                    "operation": "evaluate_guess",
                                    "parameters": {"guess": guess},
                                    "expected_output": result,
                                }
                            )
                        except Exception:
                            pass

            if hasattr(oracle, "execute_query"):
                # Test query operations
                test_queries = [
                    {"type": "status_query"},
                    {"type": "history_query"},
                    {"type": "hint_query"},
                ]

                for query in test_queries:
                    try:
                        result = oracle.execute_query(episode, query)
                        test_cases.append(
                            {
                                "operation": "execute_query",
                                "parameters": {"query": query},
                                "expected_output": result,
                            }
                        )
                    except Exception:
                        pass

            if hasattr(oracle, "compute_information_gain"):
                # Test information computation
                try:
                    info_gain = oracle.compute_information_gain(episode)
                    test_cases.append(
                        {
                            "operation": "compute_information_gain",
                            "parameters": {},
                            "expected_output": info_gain,
                        }
                    )
                except Exception:
                    pass

        except Exception as e:
            logger.debug(f"Error generating test cases for oracle: {e}")

        return test_cases

    def test_oracle_consistency(
        self, snapshots: List[GoldenSnapshot]
    ) -> List[DifferentialResult]:
        """Test current oracle behavior against golden snapshots."""
        results = []

        for snapshot in snapshots:
            if snapshot.metadata.get("test_type") != "oracle_consistency":
                continue

            try:
                result = self._test_single_oracle_snapshot(snapshot)
                results.append(result)
            except Exception as e:
                error_result = DifferentialResult(
                    test_name=snapshot.test_name,
                    snapshot_id=snapshot.snapshot_id,
                    matches_golden=False,
                    actual_output=None,
                    expected_output=snapshot.expected_output,
                    diff_summary=None,
                    diff_details=None,
                    similarity_score=0.0,
                    regression_severity="critical",
                    execution_time=0.0,
                    error_message=str(e),
                )
                results.append(error_result)

        logger.info(f"🔍 Tested {len(results)} oracle consistency snapshots")
        return results

    def _test_single_oracle_snapshot(
        self, snapshot: GoldenSnapshot
    ) -> DifferentialResult:
        """Test a single oracle snapshot."""
        start_time = time.time()

        # Extract test parameters
        input_data = snapshot.input_data
        oracle_type = input_data["oracle_type"]
        seed = input_data["seed"]
        episode_state = input_data["episode_state"]
        operation = input_data["operation"]
        parameters = input_data["parameters"]

        # Create oracle instance
        oracle_class = self.oracles.get(oracle_type)
        if not oracle_class:
            raise ValueError(f"Unknown oracle type: {oracle_type}")

        oracle = oracle_class(seed=seed)

        # Execute operation
        if operation == "evaluate_guess":
            actual_output = oracle.evaluate_guess(episode_state, parameters["guess"])
        elif operation == "execute_query":
            actual_output = oracle.execute_query(episode_state, parameters["query"])
        elif operation == "compute_information_gain":
            actual_output = oracle.compute_information_gain(episode_state)
        else:
            raise ValueError(f"Unknown operation: {operation}")

        execution_time = time.time() - start_time

        # Compare with expected output
        expected_output = snapshot.expected_output
        matches = self._deep_compare(actual_output, expected_output)

        if not matches:
            diff_summary, diff_details = self._generate_diff(
                actual_output, expected_output
            )
            similarity_score = self._calculate_similarity(
                actual_output, expected_output
            )
            regression_severity = self._assess_regression_severity(
                actual_output, expected_output, similarity_score
            )
        else:
            diff_summary = None
            diff_details = None
            similarity_score = 1.0
            regression_severity = "none"

        return DifferentialResult(
            test_name=snapshot.test_name,
            snapshot_id=snapshot.snapshot_id,
            matches_golden=matches,
            actual_output=actual_output,
            expected_output=expected_output,
            diff_summary=diff_summary,
            diff_details=diff_details,
            similarity_score=similarity_score,
            regression_severity=regression_severity,
            execution_time=execution_time,
        )

    def _deep_compare(self, actual: Any, expected: Any) -> bool:
        """Perform deep comparison of two objects."""
        try:
            # Handle floating point comparisons with tolerance
            if isinstance(actual, float) and isinstance(expected, float):
                return abs(actual - expected) < 1e-6

            # Handle lists
            if isinstance(actual, list) and isinstance(expected, list):
                if len(actual) != len(expected):
                    return False
                return all(self._deep_compare(a, e) for a, e in zip(actual, expected))

            # Handle dictionaries
            if isinstance(actual, dict) and isinstance(expected, dict):
                if set(actual.keys()) != set(expected.keys()):
                    return False
                return all(
                    self._deep_compare(actual[k], expected[k]) for k in actual.keys()
                )

            # Default comparison
            return actual == expected

        except Exception:
            return False

    def _generate_diff(self, actual: Any, expected: Any) -> Tuple[str, List[str]]:
        """Generate human-readable diff between actual and expected."""
        actual_str = json.dumps(actual, indent=2, sort_keys=True, default=str)
        expected_str = json.dumps(expected, indent=2, sort_keys=True, default=str)

        actual_lines = actual_str.splitlines(keepends=True)
        expected_lines = expected_str.splitlines(keepends=True)

        diff_lines = list(
            difflib.unified_diff(
                expected_lines,
                actual_lines,
                fromfile="expected",
                tofile="actual",
                lineterm="",
            )
        )

        if diff_lines:
            summary = f"Found {len([l for l in diff_lines if l.startswith(('+', '-'))])} differences"
            return summary, diff_lines
        else:
            return "No differences found", []

    def _calculate_similarity(self, actual: Any, expected: Any) -> float:
        """Calculate similarity score between actual and expected."""
        try:
            actual_str = str(actual)
            expected_str = str(expected)

            # Use sequence matcher for similarity
            matcher = difflib.SequenceMatcher(None, expected_str, actual_str)
            return matcher.ratio()

        except Exception:
            return 0.0

    def _assess_regression_severity(
        self, actual: Any, expected: Any, similarity: float
    ) -> str:
        """Assess regression severity based on differences."""
        if similarity >= 0.95:
            return "minor"
        elif similarity >= 0.8:
            return "major"
        else:
            return "critical"


class IndexQueryContractTester:
    """Tests index and query operation contracts."""

    def __init__(self, snapshot_manager: GoldenSnapshotManager):
        self.snapshot_manager = snapshot_manager

    def generate_index_query_snapshots(self) -> List[GoldenSnapshot]:
        """Generate golden snapshots for index/query contract testing."""
        snapshots = []

        # Test data for index operations
        test_datasets = [
            # EventLog-style data
            [
                {
                    "id": 1,
                    "timestamp": 100,
                    "event_type": "login",
                    "content": "user1 login",
                },
                {
                    "id": 2,
                    "timestamp": 200,
                    "event_type": "action",
                    "content": "file access",
                },
                {
                    "id": 3,
                    "timestamp": 300,
                    "event_type": "logout",
                    "content": "user1 logout",
                },
                {
                    "id": 4,
                    "timestamp": 400,
                    "event_type": "login",
                    "content": "user2 login",
                },
            ],
            # Battleship-style grid data
            [
                {"id": 1, "x": 0, "y": 0, "cell_type": "water", "probed": False},
                {"id": 2, "x": 0, "y": 1, "cell_type": "ship", "probed": False},
                {"id": 3, "x": 1, "y": 0, "cell_type": "water", "probed": True},
                {"id": 4, "x": 1, "y": 1, "cell_type": "ship", "probed": True},
            ],
        ]

        index_types = ["timestamp", "content", "composite"]

        for i, dataset in enumerate(test_datasets):
            for index_type in index_types:
                try:
                    # Create index
                    if index_type == "timestamp" and "timestamp" in dataset[0]:
                        index = MemoryIndex("timestamp")
                        key_field = "timestamp"
                    elif index_type == "content" and "content" in dataset[0]:
                        index = MemoryIndex("content")
                        key_field = "content"
                    elif index_type == "composite":
                        # Create composite index (simplified)
                        index = MemoryIndex("id")  # Fallback to ID index
                        key_field = "id"
                    else:
                        continue

                    # Add data to index
                    for item in dataset:
                        index.add(item)

                    # Generate test queries
                    test_queries = self._generate_index_queries(dataset, key_field)

                    for query in test_queries:
                        try:
                            query_result = list(index.query(query["parameters"]))

                            snapshot = self.snapshot_manager.create_snapshot(
                                test_name=f"index_query_{index_type}_{i}_{query['name']}",
                                input_data={
                                    "dataset": dataset,
                                    "index_type": index_type,
                                    "key_field": key_field,
                                    "query": query["parameters"],
                                },
                                expected_output=query_result,
                                metadata={
                                    "test_type": "index_query_contract",
                                    "index_type": index_type,
                                    "query_type": query["name"],
                                    "dataset_size": len(dataset),
                                },
                            )
                            snapshots.append(snapshot)

                        except Exception as e:
                            logger.debug(
                                f"Failed to execute query {query['name']}: {e}"
                            )

                except Exception as e:
                    logger.debug(f"Failed to create index {index_type}: {e}")

        logger.info(f"📸 Generated {len(snapshots)} index/query contract snapshots")
        return snapshots

    def _generate_index_queries(
        self, dataset: List[Dict[str, Any]], key_field: str
    ) -> List[Dict[str, Any]]:
        """Generate test queries for an index."""
        queries = []

        if key_field == "timestamp":
            # Time-range queries
            queries.extend(
                [
                    {
                        "name": "time_range_full",
                        "parameters": {"min_timestamp": 0, "max_timestamp": 1000},
                    },
                    {
                        "name": "time_range_partial",
                        "parameters": {"min_timestamp": 150, "max_timestamp": 350},
                    },
                    {
                        "name": "time_range_empty",
                        "parameters": {"min_timestamp": 500, "max_timestamp": 600},
                    },
                ]
            )
        elif key_field == "content":
            # Content-based queries
            queries.extend(
                [
                    {
                        "name": "content_match",
                        "parameters": {"content_pattern": "login"},
                    },
                    {
                        "name": "content_exact",
                        "parameters": {"content_exact": "user1 login"},
                    },
                ]
            )
        elif key_field == "id":
            # ID-based queries
            queries.extend(
                [
                    {"name": "id_single", "parameters": {"id": 2}},
                    {"name": "id_range", "parameters": {"min_id": 1, "max_id": 3}},
                ]
            )

        return queries

    def test_index_query_contracts(
        self, snapshots: List[GoldenSnapshot]
    ) -> List[DifferentialResult]:
        """Test current index/query behavior against golden snapshots."""
        results = []

        for snapshot in snapshots:
            if snapshot.metadata.get("test_type") != "index_query_contract":
                continue

            try:
                result = self._test_single_index_query_snapshot(snapshot)
                results.append(result)
            except Exception as e:
                error_result = DifferentialResult(
                    test_name=snapshot.test_name,
                    snapshot_id=snapshot.snapshot_id,
                    matches_golden=False,
                    actual_output=None,
                    expected_output=snapshot.expected_output,
                    diff_summary=None,
                    diff_details=None,
                    similarity_score=0.0,
                    regression_severity="critical",
                    execution_time=0.0,
                    error_message=str(e),
                )
                results.append(error_result)

        logger.info(f"🔍 Tested {len(results)} index/query contract snapshots")
        return results

    def _test_single_index_query_snapshot(
        self, snapshot: GoldenSnapshot
    ) -> DifferentialResult:
        """Test a single index/query snapshot."""
        start_time = time.time()

        # Extract test parameters
        input_data = snapshot.input_data
        dataset = input_data["dataset"]
        index_type = input_data["index_type"]
        key_field = input_data["key_field"]
        query = input_data["query"]

        # Recreate index
        index = MemoryIndex(key_field)
        for item in dataset:
            index.add(item)

        # Execute query
        actual_output = list(index.query(query))
        execution_time = time.time() - start_time

        # Compare with expected output
        expected_output = snapshot.expected_output

        # Sort both for comparison (order might vary)
        if (
            actual_output
            and isinstance(actual_output[0], dict)
            and "id" in actual_output[0]
        ):
            actual_output.sort(key=lambda x: x.get("id", 0))
            expected_output.sort(key=lambda x: x.get("id", 0))

        matches = actual_output == expected_output

        if not matches:
            diff_summary, diff_details = self._generate_diff(
                actual_output, expected_output
            )
            similarity_score = self._calculate_similarity(
                actual_output, expected_output
            )
            regression_severity = self._assess_regression_severity(
                actual_output, expected_output, similarity_score
            )
        else:
            diff_summary = None
            diff_details = None
            similarity_score = 1.0
            regression_severity = "none"

        return DifferentialResult(
            test_name=snapshot.test_name,
            snapshot_id=snapshot.snapshot_id,
            matches_golden=matches,
            actual_output=actual_output,
            expected_output=expected_output,
            diff_summary=diff_summary,
            diff_details=diff_details,
            similarity_score=similarity_score,
            regression_severity=regression_severity,
            execution_time=execution_time,
        )

    def _generate_diff(self, actual: Any, expected: Any) -> Tuple[str, List[str]]:
        """Generate diff for index query results."""
        actual_str = json.dumps(actual, indent=2, sort_keys=True, default=str)
        expected_str = json.dumps(expected, indent=2, sort_keys=True, default=str)

        actual_lines = actual_str.splitlines(keepends=True)
        expected_lines = expected_str.splitlines(keepends=True)

        diff_lines = list(
            difflib.unified_diff(
                expected_lines,
                actual_lines,
                fromfile="expected",
                tofile="actual",
                lineterm="",
            )
        )

        if diff_lines:
            summary = f"Query results differ: {len([l for l in diff_lines if l.startswith(('+', '-'))])} lines changed"
            return summary, diff_lines
        else:
            return "Query results match", []

    def _calculate_similarity(self, actual: Any, expected: Any) -> float:
        """Calculate similarity between query results."""
        try:
            # For lists of results, calculate overlap
            if isinstance(actual, list) and isinstance(expected, list):
                if not expected:
                    return 1.0 if not actual else 0.0

                # Convert to comparable format
                actual_set = set(
                    json.dumps(item, sort_keys=True, default=str) for item in actual
                )
                expected_set = set(
                    json.dumps(item, sort_keys=True, default=str) for item in expected
                )

                if not expected_set:
                    return 1.0 if not actual_set else 0.0

                intersection = len(actual_set & expected_set)
                union = len(actual_set | expected_set)

                return intersection / union if union > 0 else 0.0

            # Fallback to string similarity
            actual_str = str(actual)
            expected_str = str(expected)
            matcher = difflib.SequenceMatcher(None, expected_str, actual_str)
            return matcher.ratio()

        except Exception:
            return 0.0

    def _assess_regression_severity(
        self, actual: Any, expected: Any, similarity: float
    ) -> str:
        """Assess regression severity for index/query operations."""
        if similarity >= 0.9:
            return "minor"
        elif similarity >= 0.7:
            return "major"
        else:
            return "critical"


class DifferentialTestingFramework:
    """Main framework for differential testing."""

    def __init__(self, golden_dir: Path, output_file: Path):
        self.golden_dir = golden_dir
        self.output_file = output_file

        # Initialize components
        self.snapshot_manager = GoldenSnapshotManager(golden_dir)
        self.oracle_tester = OracleConsistencyTester(self.snapshot_manager)
        self.index_tester = IndexQueryContractTester(self.snapshot_manager)

        # Results storage
        self.all_results: List[DifferentialResult] = []

    def generate_golden_snapshots(self, regenerate: bool = False) -> int:
        """Generate or load golden snapshots."""
        if regenerate or not self.snapshot_manager.load_snapshots():
            logger.info("🏗️  Generating new golden snapshots...")

            # Generate oracle snapshots
            oracle_snapshots = self.oracle_tester.generate_oracle_snapshots()

            # Generate index/query snapshots
            index_snapshots = self.index_tester.generate_index_query_snapshots()

            # Save all snapshots
            self.snapshot_manager.save_snapshots()

            total_snapshots = len(oracle_snapshots) + len(index_snapshots)
            logger.info(f"✅ Generated {total_snapshots} golden snapshots")
            return total_snapshots
        else:
            total_snapshots = len(self.snapshot_manager.snapshots)
            logger.info(f"📂 Loaded {total_snapshots} existing golden snapshots")
            return total_snapshots

    def run_differential_tests(self) -> Dict[str, Any]:
        """Run all differential tests against golden snapshots."""
        logger.info("🔬 Running differential tests...")

        snapshots = self.snapshot_manager.list_snapshots()

        if not snapshots:
            logger.error("No golden snapshots available for testing")
            return self._generate_empty_report()

        # Test oracle consistency
        oracle_results = self.oracle_tester.test_oracle_consistency(snapshots)
        self.all_results.extend(oracle_results)

        # Test index/query contracts
        index_results = self.index_tester.test_index_query_contracts(snapshots)
        self.all_results.extend(index_results)

        # Generate comprehensive report
        return self._generate_report()

    def _generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive differential testing report."""
        total_tests = len(self.all_results)
        passing_tests = len([r for r in self.all_results if r.matches_golden])
        failing_tests = total_tests - passing_tests

        # Analyze by severity
        severity_counts = {"none": 0, "minor": 0, "major": 0, "critical": 0}

        for result in self.all_results:
            severity_counts[result.regression_severity] += 1

        # Check acceptance criteria
        critical_regressions = severity_counts["critical"]
        major_regressions = severity_counts["major"]
        passes_criteria = critical_regressions == 0 and major_regressions == 0

        # Analyze by test type
        oracle_results = [r for r in self.all_results if "oracle" in r.test_name]
        index_results = [r for r in self.all_results if "index" in r.test_name]

        oracle_passing = len([r for r in oracle_results if r.matches_golden])
        index_passing = len([r for r in index_results if r.matches_golden])

        # Performance statistics
        avg_execution_time = sum(r.execution_time for r in self.all_results) / max(
            total_tests, 1
        )
        total_execution_time = sum(r.execution_time for r in self.all_results)

        # Failed tests details
        failed_tests = [r for r in self.all_results if not r.matches_golden]
        critical_failures = [
            r for r in failed_tests if r.regression_severity == "critical"
        ]
        major_failures = [r for r in failed_tests if r.regression_severity == "major"]

        report = {
            "summary": {
                "total_tests": total_tests,
                "passing_tests": passing_tests,
                "failing_tests": failing_tests,
                "pass_rate": passing_tests / max(total_tests, 1),
                "passes_acceptance_criteria": passes_criteria,
            },
            "regression_analysis": {
                "by_severity": severity_counts,
                "critical_regressions": critical_regressions,
                "major_regressions": major_regressions,
                "minor_regressions": severity_counts["minor"],
            },
            "test_type_breakdown": {
                "oracle_consistency": {
                    "total": len(oracle_results),
                    "passing": oracle_passing,
                    "pass_rate": oracle_passing / max(len(oracle_results), 1),
                },
                "index_query_contracts": {
                    "total": len(index_results),
                    "passing": index_passing,
                    "pass_rate": index_passing / max(len(index_results), 1),
                },
            },
            "performance_metrics": {
                "total_execution_time": total_execution_time,
                "average_execution_time": avg_execution_time,
                "fastest_test": min(
                    (r.execution_time for r in self.all_results), default=0.0
                ),
                "slowest_test": max(
                    (r.execution_time for r in self.all_results), default=0.0
                ),
            },
            "failure_analysis": {
                "critical_failures": [
                    {
                        "test_name": r.test_name,
                        "regression_severity": r.regression_severity,
                        "similarity_score": r.similarity_score,
                        "diff_summary": r.diff_summary,
                        "error_message": r.error_message,
                    }
                    for r in critical_failures[:10]  # Limit to first 10
                ],
                "major_failures": [
                    {
                        "test_name": r.test_name,
                        "regression_severity": r.regression_severity,
                        "similarity_score": r.similarity_score,
                        "diff_summary": r.diff_summary,
                    }
                    for r in major_failures[:10]  # Limit to first 10
                ],
            },
            "recommendations": self._generate_recommendations(
                severity_counts, failed_tests
            ),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }

        return report

    def _generate_empty_report(self) -> Dict[str, Any]:
        """Generate empty report when no snapshots available."""
        return {
            "summary": {
                "total_tests": 0,
                "passing_tests": 0,
                "failing_tests": 0,
                "pass_rate": 0.0,
                "passes_acceptance_criteria": False,
            },
            "error": "No golden snapshots available for differential testing",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }

    def _generate_recommendations(
        self, severity_counts: Dict[str, int], failed_tests: List[DifferentialResult]
    ) -> List[str]:
        """Generate recommendations based on test results."""
        recommendations = []

        if severity_counts["critical"] > 0:
            recommendations.append(
                f"🚨 CRITICAL: {severity_counts['critical']} critical regressions detected. "
                "Immediate attention required before deployment."
            )

        if severity_counts["major"] > 0:
            recommendations.append(
                f"⚠️  MAJOR: {severity_counts['major']} major regressions detected. "
                "Review and address before next release."
            )

        if severity_counts["minor"] > 0:
            recommendations.append(
                f"ℹ️ MINOR: {severity_counts['minor']} minor differences detected. "
                "Consider if these are expected changes."
            )

        # Analyze common failure patterns
        oracle_failures = len([t for t in failed_tests if "oracle" in t.test_name])
        index_failures = len([t for t in failed_tests if "index" in t.test_name])

        if oracle_failures > index_failures * 2:
            recommendations.append(
                "🔍 Oracle consistency issues detected. Check oracle implementations for changes."
            )
        elif index_failures > oracle_failures * 2:
            recommendations.append(
                "📊 Index/query contract issues detected. Verify index implementations."
            )

        if not recommendations:
            recommendations.append(
                "✅ All differential tests passing. System behavior stable."
            )

        return recommendations

    def save_results(self, report: Dict[str, Any]):
        """Save differential testing results."""
        # Ensure output directory exists
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

        # Prepare detailed results
        detailed_report = {
            "report": report,
            "detailed_results": [result.to_dict() for result in self.all_results],
            "snapshot_info": {
                "total_snapshots": len(self.snapshot_manager.snapshots),
                "golden_directory": str(self.golden_dir),
                "snapshots_by_type": self._analyze_snapshots_by_type(),
            },
            "configuration": {
                "golden_directory": str(self.golden_dir),
                "output_file": str(self.output_file),
            },
        }

        # Save main report
        with open(self.output_file, "w") as f:
            json.dump(detailed_report, f, indent=2, default=str)

        logger.info(f"📊 Differential testing results saved to {self.output_file}")

    def _analyze_snapshots_by_type(self) -> Dict[str, int]:
        """Analyze snapshots by test type."""
        type_counts = {}

        for snapshot in self.snapshot_manager.snapshots.values():
            test_type = snapshot.metadata.get("test_type", "unknown")
            type_counts[test_type] = type_counts.get(test_type, 0) + 1

        return type_counts


def main():
    """Main entry point for differential testing."""
    parser = argparse.ArgumentParser(
        description="Differential testing with golden snapshot validation"
    )
    parser.add_argument(
        "--in",
        dest="golden_dir",
        required=True,
        help="Input directory containing golden snapshots",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output file for differential testing results (JSON)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate golden snapshots instead of using existing ones",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    try:
        # Initialize framework
        framework = DifferentialTestingFramework(
            golden_dir=Path(args.golden_dir), output_file=Path(args.out)
        )

        # Generate or load golden snapshots
        snapshot_count = framework.generate_golden_snapshots(regenerate=args.regenerate)

        if snapshot_count == 0:
            logger.error(
                "No golden snapshots available - cannot run differential tests"
            )
            sys.exit(1)

        # Run differential tests
        report = framework.run_differential_tests()

        # Save results
        framework.save_results(report)

        # Report summary
        total_tests = report["summary"]["total_tests"]
        pass_rate = report["summary"]["pass_rate"]
        passes_criteria = report["summary"]["passes_acceptance_criteria"]
        critical_regressions = report["regression_analysis"]["critical_regressions"]
        major_regressions = report["regression_analysis"]["major_regressions"]

        logger.info("🎯 Differential Testing Complete:")
        logger.info(f"   Total Tests: {total_tests}")
        logger.info(f"   Pass Rate: {pass_rate:.1%}")
        logger.info(f"   Critical Regressions: {critical_regressions}")
        logger.info(f"   Major Regressions: {major_regressions}")
        logger.info(
            f"   Acceptance Criteria: {'✅ PASS' if passes_criteria else '❌ FAIL'}"
        )

        if not passes_criteria:
            logger.error(
                "🚨 DIFFERENTIAL TESTING FAILED: Significant regressions detected"
            )
            logger.error("System behavior has changed from golden baseline")
            sys.exit(1)
        else:
            logger.info("✅ DIFFERENTIAL TESTING PASSED: No significant regressions")
            sys.exit(0)

    except Exception as e:
        logger.error(f"Differential testing failed with error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
