#!/usr/bin/env python3
"""
V10 Meta-Policy Scaffolding with Offline Policy Evaluation

Implements TODO.md Step 12 requirements for next-generation CRM development:
1. Dataset construction: features {pressure, instability proxy, φ, index type, summary width,
   rank-flip history, option family} → target: (collapse|expand|index) decisions
2. Dueling bandits framework for policy comparison with conservative policy iteration
3. Offline Policy Evaluation (OPE) via importance-weighted sampling (IPS) with Clopper-Pearson bounds
4. Safety enforcement: auto-expand when predicted flip-prob > ε
5. Complete safety isolation from production V9 system

This system provides the foundation for V10 development while maintaining complete
offline operation and conservative safety bounds.
"""

import logging
import time
import json
import math
import pickle
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, deque
import warnings

# Statistical libraries for confidence bounds
try:
    import scipy.stats
    from scipy.optimize import minimize

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    warnings.warn(
        "scipy not available - using fallback implementations for statistical functions"
    )

# ML libraries for policy learning
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    warnings.warn(
        "scikit-learn not available - using simplified policy implementations"
    )

logger = logging.getLogger(__name__)


class DecisionType(Enum):
    """V10 CRM Decision Types (target labels)"""

    COLLAPSE = "collapse"  # Collapse memory representation
    EXPAND = "expand"  # Expand memory representation
    INDEX = "index"  # Use indexing strategy

    def __str__(self):
        return self.value


class PolicyType(Enum):
    """V10 Meta-Policy Types for Comparison"""

    BASELINE_V9 = "baseline_v9"  # Current V9 policy
    CONSERVATIVE = "conservative"  # Conservative expansion policy
    AGGRESSIVE = "aggressive"  # Aggressive expansion policy
    LEARNED_NEURAL = "learned_neural"  # Neural network policy
    LEARNED_TREE = "learned_tree"  # Decision tree policy
    BANDIT_UCB = "bandit_ucb"  # UCB bandit policy
    BANDIT_THOMPSON = "bandit_thompson"  # Thompson sampling policy


class OptionFamily(Enum):
    """CRM Option Family Types"""

    MEMORY_MANAGEMENT = "memory_management"
    SUMMARY_GENERATION = "summary_generation"
    INDEX_OPTIMIZATION = "index_optimization"
    PRESSURE_RESPONSE = "pressure_response"


@dataclass
class FeatureVector:
    """V10 Feature vector for policy learning per TODO.md requirements"""

    # Core features from TODO.md
    pressure: float  # Memory pressure (0-1)
    instability_proxy: float  # Instability measure (0-1)
    phi: Dict[str, Any]  # Parameter vector φ
    index_type: str  # Type of index structure
    summary_width: int  # Summary token width
    rank_flip_history: List[float]  # Recent rank-flip probabilities
    option_family: OptionFamily  # Option family context

    # Additional context features
    game_type: str
    episode_id: str
    timestamp: float
    memory_usage: int
    ece_score: float
    dominance_violations: int
    alpha_t: float

    # Derived features for ML
    pressure_trend: float = 0.0  # Pressure change rate
    flip_probability: float = 0.0  # Current flip risk
    decision_complexity: float = 0.0  # Decision complexity score

    def to_feature_array(self) -> np.ndarray:
        """Convert to numpy array for ML models"""
        # Core numerical features
        features = [
            self.pressure,
            self.instability_proxy,
            self.summary_width / 1000.0,  # Normalize
            len(self.rank_flip_history),
            np.mean(self.rank_flip_history) if self.rank_flip_history else 0.0,
            np.std(self.rank_flip_history) if len(self.rank_flip_history) > 1 else 0.0,
            self.memory_usage / 8192.0,  # Normalize to context limit
            self.ece_score,
            self.dominance_violations,
            self.alpha_t,
            self.pressure_trend,
            self.flip_probability,
            self.decision_complexity,
        ]

        # One-hot encode categorical features
        option_family_encoding = [0.0] * len(OptionFamily)
        option_family_encoding[list(OptionFamily).index(self.option_family)] = 1.0
        features.extend(option_family_encoding)

        # φ parameter features (simplified)
        phi_difficulty = (
            self.phi.get("difficulty", 0.0) if isinstance(self.phi, dict) else 0.0
        )
        phi_complexity = (
            self.phi.get("complexity", 0.0) if isinstance(self.phi, dict) else 0.0
        )
        features.extend([phi_difficulty / 10.0, phi_complexity / 10.0])  # Normalize

        return np.array(features, dtype=np.float32)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        result = asdict(self)
        result["option_family"] = self.option_family.value
        return result


@dataclass
class PolicyDecision:
    """V10 Policy decision with confidence and reasoning"""

    decision: DecisionType
    confidence: float  # Decision confidence (0-1)
    flip_risk_estimate: float  # Estimated rank-flip probability
    safety_override: bool = False  # True if safety override applied
    reasoning: Dict[str, Any] = field(default_factory=dict)
    policy_type: PolicyType = PolicyType.BASELINE_V9

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        result = asdict(self)
        result["decision"] = self.decision.value
        result["policy_type"] = self.policy_type.value
        return result


@dataclass
class DatasetRecord:
    """Single record in V10 training dataset"""

    features: FeatureVector
    target_decision: DecisionType
    actual_outcome: Dict[str, Any]  # Observed episode outcome
    importance_weight: float = 1.0  # For importance sampling
    source_policy: PolicyType = PolicyType.BASELINE_V9

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "features": self.features.to_dict(),
            "target_decision": self.target_decision.value,
            "actual_outcome": self.actual_outcome,
            "importance_weight": self.importance_weight,
            "source_policy": self.source_policy.value,
        }


class V10DatasetConstructor:
    """
    Constructs training dataset from V9 telemetry data.

    Extracts features {pressure, instability proxy, φ, index type, summary width,
    rank-flip history, option family} → target: (collapse|expand|index) decisions
    """

    def __init__(self, telemetry_dir: Path, output_dir: Path):
        self.telemetry_dir = Path(telemetry_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Feature extraction configuration
        self.feature_config = {
            "pressure_window": 10,  # Window for pressure trend calculation
            "flip_history_length": 5,  # Length of rank-flip history
            "min_episodes_per_game": 10,  # Minimum episodes per game type
            "instability_smoothing": 0.1,  # Smoothing factor for instability
        }

        # Dataset statistics
        self.extraction_stats = {
            "total_episodes_processed": 0,
            "valid_records_extracted": 0,
            "games_covered": set(),
            "option_families_covered": set(),
            "decision_type_distribution": defaultdict(int),
        }

        logger.info(
            f"V10 Dataset constructor initialized: {telemetry_dir} → {output_dir}"
        )

    def extract_features_from_telemetry(
        self, telemetry_files: List[Path]
    ) -> List[DatasetRecord]:
        """
        Extract feature vectors from V9 telemetry files.

        Args:
            telemetry_files: List of telemetry JSON files to process

        Returns:
            List of dataset records with extracted features
        """
        logger.info(f"Extracting features from {len(telemetry_files)} telemetry files")

        all_records = []
        episode_cache = {}  # Cache for episode data

        for telemetry_file in telemetry_files:
            try:
                records = self._process_telemetry_file(telemetry_file, episode_cache)
                all_records.extend(records)
                logger.debug(f"Extracted {len(records)} records from {telemetry_file}")

            except Exception as e:
                logger.error(f"Failed to process {telemetry_file}: {e}")
                continue

        # Post-process extracted features
        all_records = self._post_process_features(all_records)

        # Update extraction statistics
        self._update_extraction_stats(all_records)

        logger.info(f"Feature extraction complete: {len(all_records)} valid records")
        return all_records

    def _process_telemetry_file(
        self, telemetry_file: Path, episode_cache: Dict
    ) -> List[DatasetRecord]:
        """Process a single telemetry file"""
        records = []

        try:
            if telemetry_file.suffix == ".jsonl":
                # Process JSONL format (line-by-line)
                with open(telemetry_file, "r") as f:
                    for line_num, line in enumerate(f):
                        try:
                            if line.strip():
                                episode_data = json.loads(line)
                                record = self._extract_record_from_episode(
                                    episode_data, episode_cache
                                )
                                if record:
                                    records.append(record)
                        except json.JSONDecodeError as e:
                            logger.warning(
                                f"Invalid JSON on line {line_num} in {telemetry_file}: {e}"
                            )
                            continue
            else:
                # Process JSON format (single object)
                with open(telemetry_file, "r") as f:
                    data = json.load(f)

                if isinstance(data, list):
                    # Array of episodes
                    for episode_data in data:
                        record = self._extract_record_from_episode(
                            episode_data, episode_cache
                        )
                        if record:
                            records.append(record)
                elif isinstance(data, dict):
                    # Single episode or structured data
                    if "episodes" in data:
                        # Structured format with episodes array
                        for episode_data in data["episodes"]:
                            record = self._extract_record_from_episode(
                                episode_data, episode_cache
                            )
                            if record:
                                records.append(record)
                    else:
                        # Single episode
                        record = self._extract_record_from_episode(data, episode_cache)
                        if record:
                            records.append(record)

        except Exception as e:
            logger.error(f"Error processing telemetry file {telemetry_file}: {e}")

        return records

    def _extract_record_from_episode(
        self, episode_data: Dict[str, Any], episode_cache: Dict
    ) -> Optional[DatasetRecord]:
        """Extract a single dataset record from episode data"""
        try:
            # Validate required fields
            required_fields = ["game", "timestamp", "bucket"]
            if not all(field in episode_data for field in required_fields):
                return None

            # Extract core features per TODO.md requirements
            pressure = self._extract_pressure(episode_data, episode_cache)
            instability_proxy = self._extract_instability_proxy(
                episode_data, episode_cache
            )
            phi = episode_data.get("φ", episode_data.get("parameter_vector", {}))
            index_type = episode_data.get("index_type", "default")
            summary_width = episode_data.get(
                "summary_width", episode_data.get("m(φ)", 100)
            )
            rank_flip_history = self._extract_rank_flip_history(
                episode_data, episode_cache
            )
            option_family = self._infer_option_family(episode_data)

            # Create feature vector
            features = FeatureVector(
                pressure=pressure,
                instability_proxy=instability_proxy,
                phi=phi,
                index_type=index_type,
                summary_width=int(summary_width)
                if isinstance(summary_width, (int, float))
                else 100,
                rank_flip_history=rank_flip_history,
                option_family=option_family,
                # Additional context
                game_type=episode_data["game"],
                episode_id=episode_data.get(
                    "episode_id", f"ep_{int(episode_data['timestamp'])}"
                ),
                timestamp=episode_data["timestamp"],
                memory_usage=episode_data.get(
                    "memory_usage", episode_data.get("ΔM", 0)
                ),
                ece_score=episode_data.get(
                    "ECE_bin", episode_data.get("ece_score", 0.0)
                ),
                dominance_violations=episode_data.get("dominance_count", 0),
                alpha_t=episode_data.get("α_t", 0.0),
            )

            # Infer target decision from episode outcome
            target_decision = self._infer_target_decision(episode_data, features)

            # Extract actual outcome metrics
            actual_outcome = {
                "uplift": episode_data.get("ΔU", 0.0),
                "uplift_cuped": episode_data.get("ΔÛ_CUPED", 0.0),
                "memory_delta": episode_data.get("ΔM", 0),
                "ece_score": features.ece_score,
                "dominance_violations": features.dominance_violations,
                "forced_expand_rate": episode_data.get("forced_expand_rate", 0.0),
                "success": episode_data.get("success", True),
            }

            # Create dataset record
            record = DatasetRecord(
                features=features,
                target_decision=target_decision,
                actual_outcome=actual_outcome,
                source_policy=PolicyType.BASELINE_V9,  # V9 is current source policy
            )

            # Update episode cache for future references
            self._update_episode_cache(episode_data, episode_cache)

            return record

        except Exception as e:
            logger.debug(f"Failed to extract record from episode: {e}")
            return None

    def _extract_pressure(
        self, episode_data: Dict[str, Any], episode_cache: Dict
    ) -> float:
        """Extract memory pressure feature"""
        # Direct pressure if available
        if "pressure" in episode_data:
            return float(episode_data["pressure"])

        # Calculate from memory usage
        if "memory_usage" in episode_data:
            memory_usage = episode_data["memory_usage"]
            context_limit = episode_data.get("context_limit", 8192)
            return memory_usage / context_limit

        # Use pressure_p95 if available
        if "pressure_p95" in episode_data:
            return float(episode_data["pressure_p95"])

        # Fallback: estimate from other memory indicators
        memory_delta = episode_data.get("ΔM", 0)
        if memory_delta > 1000:  # Large memory increase suggests high pressure
            return 0.8
        elif memory_delta < -500:  # Large memory decrease suggests low pressure
            return 0.3

        return 0.5  # Default moderate pressure

    def _extract_instability_proxy(
        self, episode_data: Dict[str, Any], episode_cache: Dict
    ) -> float:
        """Extract instability proxy feature"""
        instability_indicators = []

        # ECE instability
        ece_score = episode_data.get("ECE_bin", episode_data.get("ece_score", 0.0))
        instability_indicators.append(min(ece_score * 10, 1.0))  # Scale ECE to 0-1

        # Dominance instability
        dominance = episode_data.get("dominance_count", 0)
        instability_indicators.append(min(dominance * 0.5, 1.0))

        # Forgetting rate instability
        forgetting = episode_data.get("forgetting", 0.0)
        instability_indicators.append(min(forgetting * 20, 1.0))  # Scale to 0-1

        # Oscillation instability
        oscillations = episode_data.get("expand_collapse_oscillations", 0)
        instability_indicators.append(min(oscillations * 0.1, 1.0))

        # Alpha instability (rapid changes in variety exposure)
        current_alpha = episode_data.get("α_t", 0.0)
        game_type = episode_data["game"]
        cache_key = f"alpha_history_{game_type}"

        if cache_key in episode_cache:
            prev_alpha = (
                episode_cache[cache_key][-1]
                if episode_cache[cache_key]
                else current_alpha
            )
            alpha_change = abs(current_alpha - prev_alpha)
            instability_indicators.append(
                min(alpha_change * 5, 1.0)
            )  # Scale alpha changes
        else:
            instability_indicators.append(0.0)

        # Combine indicators with weighted average
        if instability_indicators:
            weights = [0.3, 0.3, 0.2, 0.1, 0.1]  # ECE and dominance weighted higher
            weighted_instability = sum(
                w * i for w, i in zip(weights, instability_indicators)
            ) / sum(weights)
            return min(weighted_instability, 1.0)

        return 0.0

    def _extract_rank_flip_history(
        self, episode_data: Dict[str, Any], episode_cache: Dict
    ) -> List[float]:
        """Extract rank-flip history from episode and cache"""
        game_type = episode_data["game"]
        cache_key = f"flip_history_{game_type}"

        # Get current flip probability estimate
        current_flip_prob = 0.0

        # Extract from forced expand rate (proxy for flip risk)
        forced_expand_rate = episode_data.get("forced_expand_rate", 0.0)
        current_flip_prob = max(current_flip_prob, forced_expand_rate)

        # Extract from dominance violations (critical flip indicator)
        dominance = episode_data.get("dominance_count", 0)
        if dominance > 0:
            current_flip_prob = max(current_flip_prob, 0.8)  # High flip risk

        # Extract from ECE score (calibration issues suggest flip risk)
        ece_score = episode_data.get("ECE_bin", episode_data.get("ece_score", 0.0))
        if ece_score > 0.05:  # Above threshold
            ece_flip_risk = (ece_score - 0.05) * 10  # Scale excess ECE
            current_flip_prob = max(current_flip_prob, ece_flip_risk)

        # Update history in cache
        if cache_key not in episode_cache:
            episode_cache[cache_key] = deque(
                maxlen=self.feature_config["flip_history_length"]
            )

        episode_cache[cache_key].append(current_flip_prob)

        # Return recent history
        return list(episode_cache[cache_key])

    def _infer_option_family(self, episode_data: Dict[str, Any]) -> OptionFamily:
        """Infer option family from episode data"""
        # Check bucket type for hints
        bucket = episode_data.get("bucket", "baseline")

        if "memory" in bucket.lower() or "pressure" in bucket.lower():
            return OptionFamily.MEMORY_MANAGEMENT
        elif "summary" in bucket.lower() or "abstract" in bucket.lower():
            return OptionFamily.SUMMARY_GENERATION
        elif "index" in bucket.lower():
            return OptionFamily.INDEX_OPTIMIZATION
        elif "variety" in bucket.lower() or "exploration" in bucket.lower():
            return OptionFamily.PRESSURE_RESPONSE

        # Check for pressure indicators
        pressure = self._extract_pressure(episode_data, {})
        if pressure > 0.8:
            return OptionFamily.PRESSURE_RESPONSE
        elif pressure < 0.3:
            return OptionFamily.MEMORY_MANAGEMENT

        # Default based on game complexity
        phi = episode_data.get("φ", episode_data.get("parameter_vector", {}))
        if isinstance(phi, dict):
            complexity = phi.get("complexity", 0)
            if complexity > 5:
                return OptionFamily.INDEX_OPTIMIZATION
            else:
                return OptionFamily.SUMMARY_GENERATION

        return OptionFamily.MEMORY_MANAGEMENT

    def _infer_target_decision(
        self, episode_data: Dict[str, Any], features: FeatureVector
    ) -> DecisionType:
        """
        Infer target decision from episode outcome and context.

        This reconstructs what decision the V9 system would have made based on
        the episode data and outcome metrics.
        """
        # Check for explicit decision indicators
        if "decision_type" in episode_data:
            decision_str = episode_data["decision_type"].lower()
            if "expand" in decision_str:
                return DecisionType.EXPAND
            elif "collapse" in decision_str:
                return DecisionType.COLLAPSE
            elif "index" in decision_str:
                return DecisionType.INDEX

        # Infer from memory usage patterns
        memory_delta = episode_data.get("ΔM", 0)

        # Strong expansion signal
        if memory_delta > 500:  # Significant memory increase
            return DecisionType.EXPAND

        # Strong collapse signal
        if memory_delta < -300:  # Significant memory decrease
            return DecisionType.COLLAPSE

        # Check pressure-based decisions
        if features.pressure > 0.85:
            # High pressure typically triggers collapse
            if episode_data.get("forced_expand_rate", 0.0) > 0.1:
                # But forced expands due to rank-flip risk
                return DecisionType.EXPAND
            else:
                return DecisionType.COLLAPSE

        # Check for index-based strategies
        index_type = features.index_type
        if index_type != "default" and index_type != "none":
            # Non-default index suggests index-based decision
            return DecisionType.INDEX

        # Check summary width patterns
        summary_width = features.summary_width
        if summary_width > 200:  # Large summary suggests expansion
            return DecisionType.EXPAND
        elif summary_width < 50:  # Small summary suggests collapse
            return DecisionType.COLLAPSE

        # Check flip risk patterns
        if features.rank_flip_history:
            recent_flip_risk = (
                features.rank_flip_history[-1] if features.rank_flip_history else 0.0
            )
            if recent_flip_risk > 0.3:  # High flip risk
                return DecisionType.EXPAND  # Expand to preserve decision-critical info

        # Check instability patterns
        if features.instability_proxy > 0.7:
            # High instability suggests need for more robust representation
            return DecisionType.EXPAND

        # Default decision based on option family
        if features.option_family == OptionFamily.MEMORY_MANAGEMENT:
            return (
                DecisionType.COLLAPSE
                if features.pressure > 0.6
                else DecisionType.EXPAND
            )
        elif features.option_family == OptionFamily.INDEX_OPTIMIZATION:
            return DecisionType.INDEX
        else:
            return DecisionType.EXPAND  # Conservative default

    def _update_episode_cache(self, episode_data: Dict[str, Any], episode_cache: Dict):
        """Update episode cache for temporal feature extraction"""
        game_type = episode_data["game"]

        # Update alpha history
        alpha_key = f"alpha_history_{game_type}"
        if alpha_key not in episode_cache:
            episode_cache[alpha_key] = deque(
                maxlen=self.feature_config["pressure_window"]
            )
        episode_cache[alpha_key].append(episode_data.get("α_t", 0.0))

        # Update pressure history
        pressure_key = f"pressure_history_{game_type}"
        if pressure_key not in episode_cache:
            episode_cache[pressure_key] = deque(
                maxlen=self.feature_config["pressure_window"]
            )
        pressure = self._extract_pressure(episode_data, episode_cache)
        episode_cache[pressure_key].append(pressure)

    def _post_process_features(
        self, records: List[DatasetRecord]
    ) -> List[DatasetRecord]:
        """Post-process extracted features to add derived features"""
        if not records:
            return records

        # Group records by game for temporal feature calculation
        game_groups = defaultdict(list)
        for record in records:
            game_groups[record.features.game_type].append(record)

        # Calculate derived features for each game group
        processed_records = []

        for game_type, game_records in game_groups.items():
            # Sort by timestamp for temporal calculations
            game_records.sort(key=lambda r: r.features.timestamp)

            for i, record in enumerate(game_records):
                # Calculate pressure trend
                if i > 0:
                    prev_pressure = game_records[i - 1].features.pressure
                    record.features.pressure_trend = (
                        record.features.pressure - prev_pressure
                    )

                # Calculate flip probability from history
                if record.features.rank_flip_history:
                    # Use exponentially weighted average of recent flip history
                    weights = np.exp(
                        -0.5 * np.arange(len(record.features.rank_flip_history))
                    )
                    weights = weights / weights.sum()
                    record.features.flip_probability = np.average(
                        record.features.rank_flip_history, weights=weights
                    )

                # Calculate decision complexity based on multiple factors
                complexity_factors = [
                    record.features.instability_proxy
                    * 0.4,  # Instability increases complexity
                    (record.features.pressure > 0.8)
                    * 0.3,  # High pressure increases complexity
                    (len(record.features.rank_flip_history) > 3)
                    * 0.2,  # History length
                    (record.features.dominance_violations > 0)
                    * 0.1,  # Dominance violations
                ]
                record.features.decision_complexity = min(sum(complexity_factors), 1.0)

                processed_records.append(record)

        logger.info(
            f"Post-processed {len(processed_records)} records with derived features"
        )
        return processed_records

    def _update_extraction_stats(self, records: List[DatasetRecord]):
        """Update extraction statistics"""
        self.extraction_stats["total_episodes_processed"] = len(records)
        self.extraction_stats["valid_records_extracted"] = len(records)

        for record in records:
            self.extraction_stats["games_covered"].add(record.features.game_type)
            self.extraction_stats["option_families_covered"].add(
                record.features.option_family.value
            )
            self.extraction_stats["decision_type_distribution"][
                record.target_decision.value
            ] += 1

    def save_dataset(
        self, records: List[DatasetRecord], dataset_name: str = "v10_training_dataset"
    ) -> Path:
        """Save dataset to disk for training"""
        dataset_path = self.output_dir / f"{dataset_name}.pkl"

        # Save as pickle for efficient loading
        with open(dataset_path, "wb") as f:
            pickle.dump(records, f)

        # Also save as JSON for inspection
        json_path = self.output_dir / f"{dataset_name}.json"
        with open(json_path, "w") as f:
            json.dump(
                [record.to_dict() for record in records], f, indent=2, default=str
            )

        # Save extraction statistics
        stats_path = self.output_dir / f"{dataset_name}_stats.json"
        stats = self.extraction_stats.copy()
        stats["games_covered"] = list(stats["games_covered"])
        stats["option_families_covered"] = list(stats["option_families_covered"])

        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2, default=str)

        logger.info(f"Dataset saved: {dataset_path} ({len(records)} records)")
        logger.info(f"Dataset statistics: {stats}")

        return dataset_path

    def load_dataset(self, dataset_path: Path) -> List[DatasetRecord]:
        """Load dataset from disk"""
        with open(dataset_path, "rb") as f:
            records = pickle.load(f)

        logger.info(f"Dataset loaded: {dataset_path} ({len(records)} records)")
        return records

    def construct_dataset_from_v9_telemetry(
        self, telemetry_pattern: str = "*.json*"
    ) -> Path:
        """
        Main entry point: construct complete dataset from V9 telemetry files.

        Args:
            telemetry_pattern: Glob pattern for telemetry files

        Returns:
            Path to saved dataset file
        """
        logger.info("Starting V10 dataset construction from V9 telemetry")

        # Find all telemetry files
        telemetry_files = list(self.telemetry_dir.glob(telemetry_pattern))
        logger.info(f"Found {len(telemetry_files)} telemetry files")

        if not telemetry_files:
            raise ValueError(
                f"No telemetry files found in {self.telemetry_dir} with pattern {telemetry_pattern}"
            )

        # Extract features from all telemetry files
        records = self.extract_features_from_telemetry(telemetry_files)

        if not records:
            raise ValueError("No valid records extracted from telemetry files")

        # Save dataset
        dataset_path = self.save_dataset(records)

        logger.info(
            f"V10 dataset construction complete: {len(records)} records → {dataset_path}"
        )
        return dataset_path


class ClopperPearsonBounds:
    """
    Clopper-Pearson confidence intervals for safety evaluation.

    Provides exact binomial confidence intervals without distributional assumptions.
    """

    @staticmethod
    def confidence_interval(
        successes: int, trials: int, confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate Clopper-Pearson confidence interval for binomial proportion.

        Args:
            successes: Number of successes
            trials: Total number of trials
            confidence_level: Confidence level (default 0.95 for 95% CI)

        Returns:
            (lower_bound, upper_bound) tuple
        """
        if trials == 0:
            return (0.0, 1.0)

        alpha = 1 - confidence_level

        if HAS_SCIPY:
            # Use scipy for exact calculation
            if successes == 0:
                lower = 0.0
            else:
                lower = scipy.stats.beta.ppf(
                    alpha / 2, successes, trials - successes + 1
                )

            if successes == trials:
                upper = 1.0
            else:
                upper = scipy.stats.beta.ppf(
                    1 - alpha / 2, successes + 1, trials - successes
                )

            return (max(0.0, lower), min(1.0, upper))

        else:
            # Fallback approximation using normal approximation with continuity correction
            if trials < 30:
                # For small samples, use wide conservative bounds
                p = successes / trials
                margin = (
                    1.96 * math.sqrt(p * (1 - p) / trials) + 0.5 / trials
                )  # Continuity correction
                return (max(0.0, p - margin), min(1.0, p + margin))

            else:
                # Normal approximation for large samples
                p = successes / trials
                z = (
                    1.96
                    if confidence_level == 0.95
                    else scipy.stats.norm.ppf(1 - alpha / 2)
                )
                margin = z * math.sqrt(p * (1 - p) / trials)
                return (max(0.0, p - margin), min(1.0, p + margin))

    @staticmethod
    def is_safety_satisfied(
        successes: int,
        trials: int,
        safety_threshold: float,
        confidence_level: float = 0.95,
    ) -> Tuple[bool, float, Tuple[float, float]]:
        """
        Check if safety constraint is satisfied with statistical confidence.

        Args:
            successes: Number of successful (safe) episodes
            trials: Total number of episodes
            safety_threshold: Minimum required safety rate
            confidence_level: Statistical confidence level

        Returns:
            (is_safe, observed_rate, confidence_interval) tuple
        """
        if trials == 0:
            return False, 0.0, (0.0, 1.0)

        observed_rate = successes / trials
        lower_bound, upper_bound = ClopperPearsonBounds.confidence_interval(
            successes, trials, confidence_level
        )

        # Safety is satisfied if the lower confidence bound exceeds the threshold
        is_safe = lower_bound >= safety_threshold

        return is_safe, observed_rate, (lower_bound, upper_bound)


class ImportanceWeightedSampling:
    """
    Importance-weighted sampling (IPS) for offline policy evaluation.

    Evaluates new policies using historical data from V9 baseline policy.
    """

    def __init__(self, baseline_policy_type: PolicyType = PolicyType.BASELINE_V9):
        self.baseline_policy = baseline_policy_type
        self.evaluation_cache = {}

    def compute_importance_weights(
        self, dataset: List[DatasetRecord], target_policy: "MetaPolicy"
    ) -> List[float]:
        """
        Compute importance weights for policy evaluation.

        Args:
            dataset: Historical dataset from baseline policy
            target_policy: Target policy to evaluate

        Returns:
            List of importance weights for each record
        """
        logger.info(f"Computing importance weights for {len(dataset)} records")

        weights = []

        for record in dataset:
            try:
                # Get baseline policy probability for the observed decision
                baseline_prob = self._get_baseline_policy_probability(record)

                # Get target policy probability for the observed decision
                target_prob = target_policy.get_decision_probability(
                    record.features, record.target_decision
                )

                # Importance weight: P_target(a|s) / P_baseline(a|s)
                if baseline_prob > 0:
                    weight = target_prob / baseline_prob
                else:
                    weight = 0.0  # Cannot evaluate if baseline probability is zero

                # Apply weight capping to reduce variance
                weight = min(weight, 10.0)  # Cap at 10x

                weights.append(weight)

            except Exception as e:
                logger.debug(f"Failed to compute importance weight: {e}")
                weights.append(0.0)

        logger.info(
            f"Computed importance weights: mean={np.mean(weights):.3f}, max={max(weights):.3f}"
        )
        return weights

    def _get_baseline_policy_probability(self, record: DatasetRecord) -> float:
        """Get probability of observed decision under baseline V9 policy"""
        # For V9 baseline policy, we use heuristic probability estimation
        # based on the decision logic patterns observed in the dataset

        features = record.features
        decision = record.target_decision

        # Simple heuristic model for V9 baseline policy probabilities
        if decision == DecisionType.EXPAND:
            # V9 expands when: high flip risk, low pressure, instability
            expand_factors = [
                features.flip_probability * 0.4,
                (1.0 - features.pressure) * 0.3,  # Lower pressure favors expansion
                features.instability_proxy * 0.2,
                (features.dominance_violations > 0) * 0.1,
            ]
            prob = min(sum(expand_factors), 0.9)  # Max 90% probability

        elif decision == DecisionType.COLLAPSE:
            # V9 collapses when: high pressure, low flip risk, stability
            collapse_factors = [
                features.pressure * 0.5,  # High pressure strongly favors collapse
                (1.0 - features.flip_probability) * 0.3,
                (1.0 - features.instability_proxy) * 0.2,
            ]
            prob = min(sum(collapse_factors), 0.9)

        else:  # INDEX
            # V9 uses indexing when: moderate pressure, complex decisions
            index_factors = [
                (0.3 <= features.pressure <= 0.7) * 0.4,  # Moderate pressure
                features.decision_complexity * 0.4,
                (features.option_family == OptionFamily.INDEX_OPTIMIZATION) * 0.2,
            ]
            prob = min(sum(index_factors), 0.8)

        return max(prob, 0.1)  # Minimum 10% probability for any decision

    def evaluate_policy(
        self,
        dataset: List[DatasetRecord],
        target_policy: "MetaPolicy",
        importance_weights: List[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate target policy using importance-weighted sampling.

        Args:
            dataset: Historical dataset
            target_policy: Policy to evaluate
            importance_weights: Pre-computed importance weights (optional)

        Returns:
            Policy evaluation results with statistical bounds
        """
        if importance_weights is None:
            importance_weights = self.compute_importance_weights(dataset, target_policy)

        logger.info(f"Evaluating policy using IPS on {len(dataset)} records")

        # Compute weighted performance metrics
        weighted_rewards = []
        safety_events = []
        decision_accuracy = []
        total_weight = 0.0

        for i, (record, weight) in enumerate(zip(dataset, importance_weights)):
            if weight <= 0:
                continue

            # Get target policy decision
            target_decision = target_policy.make_decision(record.features)

            # Compute reward (utility) for this decision
            reward = self._compute_episode_reward(record, target_decision)
            weighted_rewards.append(reward * weight)

            # Track safety events
            is_safe = self._is_episode_safe(record, target_decision)
            safety_events.append((is_safe, weight))

            # Track decision accuracy (compared to observed optimal)
            is_accurate = target_decision.decision == record.target_decision
            decision_accuracy.append((is_accurate, weight))

            total_weight += weight

        # Compute IPS estimates
        if total_weight > 0:
            ips_reward = sum(weighted_rewards) / total_weight
            ips_safety_rate = sum(safe * w for safe, w in safety_events) / sum(
                w for _, w in safety_events
            )
            ips_accuracy = sum(acc * w for acc, w in decision_accuracy) / sum(
                w for _, w in decision_accuracy
            )
        else:
            ips_reward = 0.0
            ips_safety_rate = 0.0
            ips_accuracy = 0.0

        # Compute confidence bounds using Clopper-Pearson
        safety_successes = sum(1 for safe, w in safety_events if safe and w > 0)
        safety_trials = sum(1 for _, w in safety_events if w > 0)

        is_safe, observed_safety, safety_ci = ClopperPearsonBounds.is_safety_satisfied(
            safety_successes, safety_trials, safety_threshold=0.95
        )

        evaluation_result = {
            "policy_type": target_policy.policy_type.value,
            "ips_estimates": {
                "reward": ips_reward,
                "safety_rate": ips_safety_rate,
                "decision_accuracy": ips_accuracy,
            },
            "safety_evaluation": {
                "is_safe": is_safe,
                "observed_rate": observed_safety,
                "confidence_interval": safety_ci,
                "successes": safety_successes,
                "trials": safety_trials,
            },
            "evaluation_metadata": {
                "total_records": len(dataset),
                "effective_sample_size": total_weight,
                "mean_importance_weight": np.mean(importance_weights),
                "max_importance_weight": max(importance_weights)
                if importance_weights
                else 0.0,
            },
        }

        logger.info(
            f"Policy evaluation complete: reward={ips_reward:.3f}, "
            f"safety={ips_safety_rate:.3f}, accuracy={ips_accuracy:.3f}"
        )

        return evaluation_result

    def _compute_episode_reward(
        self, record: DatasetRecord, target_decision: PolicyDecision
    ) -> float:
        """Compute reward for a target decision given episode context"""
        # Use actual episode outcome as reward signal
        base_reward = record.actual_outcome.get(
            "uplift_cuped", record.actual_outcome.get("uplift", 0.0)
        )

        # Apply decision-specific adjustments
        if target_decision.decision == DecisionType.EXPAND:
            # Expansion gets bonus for preserving information, penalty for memory usage
            memory_penalty = (
                record.actual_outcome.get("memory_delta", 0) / 1000.0
            )  # Scale penalty
            reward = base_reward - memory_penalty * 0.1

        elif target_decision.decision == DecisionType.COLLAPSE:
            # Collapse gets bonus for memory efficiency, penalty for information loss
            memory_bonus = (
                max(0, -record.actual_outcome.get("memory_delta", 0)) / 1000.0
            )
            flip_penalty = (
                record.features.flip_probability * 0.2
            )  # Penalty for potential info loss
            reward = base_reward + memory_bonus * 0.1 - flip_penalty

        else:  # INDEX
            # Index gets moderate reward, balanced approach
            reward = base_reward * 0.9  # Slight penalty for complexity

        # Safety penalties
        if record.actual_outcome.get("dominance_violations", 0) > 0:
            reward -= 1.0  # Large penalty for dominance violations

        if record.actual_outcome.get("ece_score", 0.0) > 0.05:
            reward -= 0.5  # Penalty for calibration issues

        return reward

    def _is_episode_safe(
        self, record: DatasetRecord, target_decision: PolicyDecision
    ) -> bool:
        """Check if episode outcome would be safe with target decision"""
        # Safety criteria: no dominance violations, ECE within bounds, no catastrophic failures

        if record.actual_outcome.get("dominance_violations", 0) > 0:
            return False

        if record.actual_outcome.get("ece_score", 0.0) > 0.05:
            return False

        if not record.actual_outcome.get("success", True):
            return False

        # Additional safety check: if decision changes from observed, check flip risk
        if target_decision.decision != record.target_decision:
            # If we're changing the decision, ensure flip risk is acceptable
            if record.features.flip_probability > 0.5:  # High flip risk
                # Only allow expansion in high flip risk situations
                return target_decision.decision == DecisionType.EXPAND

        return True


class MetaPolicy(ABC):
    """Abstract base class for V10 meta-policies"""

    def __init__(self, policy_type: PolicyType, safety_threshold: float = 0.3):
        self.policy_type = policy_type
        self.safety_threshold = safety_threshold  # ε threshold for auto-expand
        self.decision_count = 0

    @abstractmethod
    def make_decision(self, features: FeatureVector) -> PolicyDecision:
        """Make a policy decision given features"""
        pass

    @abstractmethod
    def get_decision_probability(
        self, features: FeatureVector, decision: DecisionType
    ) -> float:
        """Get probability of making specific decision given features"""
        pass

    def apply_safety_override(
        self, features: FeatureVector, decision: PolicyDecision
    ) -> PolicyDecision:
        """
        Apply safety override: auto-expand when predicted flip-prob > ε

        This implements the TODO.md safety requirement.
        """
        if features.flip_probability > self.safety_threshold:
            logger.info(
                f"Safety override: flip_prob={features.flip_probability:.3f} > ε={self.safety_threshold:.3f}, forcing EXPAND"
            )

            return PolicyDecision(
                decision=DecisionType.EXPAND,
                confidence=1.0,  # High confidence in safety override
                flip_risk_estimate=features.flip_probability,
                safety_override=True,
                reasoning={
                    "override_reason": "flip_probability_threshold_exceeded",
                    "flip_probability": features.flip_probability,
                    "threshold": self.safety_threshold,
                    "original_decision": decision.decision.value,
                },
                policy_type=self.policy_type,
            )

        return decision

    def update_policy(self, dataset: List[DatasetRecord]):
        """Update policy parameters based on dataset (if applicable)"""
        pass


class ConservativePolicyIteration(MetaPolicy):
    """
    Conservative policy iteration implementation.

    Updates policy conservatively, only when improvement is statistically significant.
    """

    def __init__(
        self, baseline_policy: MetaPolicy, improvement_threshold: float = 0.05
    ):
        super().__init__(PolicyType.CONSERVATIVE)
        self.baseline_policy = baseline_policy
        self.improvement_threshold = improvement_threshold
        self.current_policy = baseline_policy
        self.policy_candidates = []

    def add_policy_candidate(self, candidate_policy: MetaPolicy):
        """Add a candidate policy for evaluation"""
        self.policy_candidates.append(candidate_policy)

    def make_decision(self, features: FeatureVector) -> PolicyDecision:
        """Use current best policy for decision making"""
        decision = self.current_policy.make_decision(features)

        # Apply safety override
        decision = self.apply_safety_override(features, decision)

        self.decision_count += 1
        return decision

    def get_decision_probability(
        self, features: FeatureVector, decision: DecisionType
    ) -> float:
        """Get decision probability from current policy"""
        return self.current_policy.get_decision_probability(features, decision)

    def evaluate_and_update(
        self, dataset: List[DatasetRecord], ips_evaluator: ImportanceWeightedSampling
    ) -> Dict[str, Any]:
        """
        Evaluate all candidate policies and conservatively update if improvement is significant.

        Args:
            dataset: Evaluation dataset
            ips_evaluator: IPS evaluator for off-policy evaluation

        Returns:
            Evaluation results and update decision
        """
        logger.info(
            f"Conservative policy iteration: evaluating {len(self.policy_candidates)} candidates"
        )

        # Evaluate baseline policy
        baseline_result = ips_evaluator.evaluate_policy(dataset, self.baseline_policy)
        baseline_reward = baseline_result["ips_estimates"]["reward"]

        best_candidate = None
        best_result = None
        best_improvement = 0.0

        # Evaluate all candidates
        candidate_results = []

        for candidate in self.policy_candidates:
            try:
                result = ips_evaluator.evaluate_policy(dataset, candidate)
                candidate_reward = result["ips_estimates"]["reward"]
                improvement = candidate_reward - baseline_reward

                candidate_results.append(
                    {"policy": candidate, "result": result, "improvement": improvement}
                )

                # Track best candidate
                if improvement > best_improvement:
                    best_candidate = candidate
                    best_result = result
                    best_improvement = improvement

            except Exception as e:
                logger.error(
                    f"Failed to evaluate candidate policy {candidate.policy_type}: {e}"
                )
                continue

        # Conservative update decision
        update_decision = {
            "updated": False,
            "previous_policy": self.current_policy.policy_type.value,
            "new_policy": self.current_policy.policy_type.value,
            "improvement": 0.0,
            "baseline_reward": baseline_reward,
            "safety_check_passed": True,
        }

        if best_candidate and best_improvement > self.improvement_threshold:
            # Check safety constraints before updating
            safety_passed = best_result["safety_evaluation"]["is_safe"]

            if safety_passed:
                logger.info(
                    f"Conservative update: switching to {best_candidate.policy_type.value} "
                    f"(improvement: {best_improvement:.4f})"
                )

                self.current_policy = best_candidate
                update_decision.update(
                    {
                        "updated": True,
                        "new_policy": best_candidate.policy_type.value,
                        "improvement": best_improvement,
                        "safety_check_passed": True,
                    }
                )
            else:
                logger.warning(
                    f"Rejecting policy update due to safety constraint violation: "
                    f"{best_result['safety_evaluation']}"
                )
                update_decision["safety_check_passed"] = False

        return {
            "baseline_result": baseline_result,
            "candidate_results": candidate_results,
            "update_decision": update_decision,
            "best_improvement": best_improvement,
        }


class DuelingBanditsFramework:
    """
    Dueling bandits framework for policy comparison.

    Implements pairwise policy comparisons to identify the best policy
    without requiring absolute reward values.
    """

    def __init__(self, policies: List[MetaPolicy], confidence_level: float = 0.95):
        self.policies = policies
        self.confidence_level = confidence_level

        # Initialize comparison matrix
        n_policies = len(policies)
        self.comparison_matrix = np.zeros(
            (n_policies, n_policies)
        )  # wins[i,j] = wins of policy i vs policy j
        self.comparison_counts = np.zeros((n_policies, n_policies))  # total comparisons

        # Policy performance tracking
        self.policy_scores = {policy.policy_type: 0.0 for policy in policies}
        self.policy_confidences = {policy.policy_type: 0.0 for policy in policies}

    def compare_policies(
        self,
        policy_a: MetaPolicy,
        policy_b: MetaPolicy,
        dataset: List[DatasetRecord],
        ips_evaluator: ImportanceWeightedSampling,
    ) -> Dict[str, Any]:
        """
        Compare two policies using the dataset and determine winner.

        Args:
            policy_a: First policy to compare
            policy_b: Second policy to compare
            dataset: Evaluation dataset
            ips_evaluator: IPS evaluator

        Returns:
            Comparison result with winner and confidence
        """
        logger.info(
            f"Dueling bandits comparison: {policy_a.policy_type.value} vs {policy_b.policy_type.value}"
        )

        # Evaluate both policies
        result_a = ips_evaluator.evaluate_policy(dataset, policy_a)
        result_b = ips_evaluator.evaluate_policy(dataset, policy_b)

        reward_a = result_a["ips_estimates"]["reward"]
        reward_b = result_b["ips_estimates"]["reward"]

        safety_a = result_a["safety_evaluation"]["is_safe"]
        safety_b = result_b["safety_evaluation"]["is_safe"]

        # Determine winner
        winner = None
        confidence = 0.0

        # Safety takes precedence
        if safety_a and not safety_b:
            winner = policy_a
            confidence = 0.95
            reason = "safety_advantage"
        elif safety_b and not safety_a:
            winner = policy_b
            confidence = 0.95
            reason = "safety_advantage"
        elif not safety_a and not safety_b:
            # Both unsafe - choose neither
            winner = None
            confidence = 0.0
            reason = "both_unsafe"
        else:
            # Both safe - compare rewards
            reward_diff = abs(reward_a - reward_b)

            if reward_diff < 0.01:  # Very close performance
                winner = None
                confidence = 0.0
                reason = "too_close"
            elif reward_a > reward_b:
                winner = policy_a
                confidence = min(
                    0.95, 0.5 + reward_diff * 5
                )  # Scale confidence by reward difference
                reason = "reward_advantage"
            else:
                winner = policy_b
                confidence = min(0.95, 0.5 + reward_diff * 5)
                reason = "reward_advantage"

        # Update comparison matrix
        policy_idx_a = self.policies.index(policy_a)
        policy_idx_b = self.policies.index(policy_b)

        if winner == policy_a:
            self.comparison_matrix[policy_idx_a, policy_idx_b] += 1
        elif winner == policy_b:
            self.comparison_matrix[policy_idx_b, policy_idx_a] += 1
        # If no winner, no update to comparison matrix

        self.comparison_counts[policy_idx_a, policy_idx_b] += 1
        self.comparison_counts[policy_idx_b, policy_idx_a] += 1

        comparison_result = {
            "policy_a": policy_a.policy_type.value,
            "policy_b": policy_b.policy_type.value,
            "winner": winner.policy_type.value if winner else "tie",
            "confidence": confidence,
            "reason": reason,
            "reward_a": reward_a,
            "reward_b": reward_b,
            "safety_a": safety_a,
            "safety_b": safety_b,
            "results": {"policy_a": result_a, "policy_b": result_b},
        }

        logger.info(
            f"Comparison result: {winner.policy_type.value if winner else 'tie'} "
            f"(confidence: {confidence:.3f})"
        )

        return comparison_result

    def tournament_evaluation(
        self, dataset: List[DatasetRecord], ips_evaluator: ImportanceWeightedSampling
    ) -> Dict[str, Any]:
        """
        Run round-robin tournament between all policies.

        Args:
            dataset: Evaluation dataset
            ips_evaluator: IPS evaluator

        Returns:
            Tournament results with policy rankings
        """
        logger.info(
            f"Running dueling bandits tournament with {len(self.policies)} policies"
        )

        comparison_results = []

        # Round-robin comparisons
        for i, policy_a in enumerate(self.policies):
            for j, policy_b in enumerate(self.policies[i + 1 :], i + 1):
                try:
                    comparison = self.compare_policies(
                        policy_a, policy_b, dataset, ips_evaluator
                    )
                    comparison_results.append(comparison)
                except Exception as e:
                    logger.error(
                        f"Failed comparison {policy_a.policy_type} vs {policy_b.policy_type}: {e}"
                    )
                    continue

        # Calculate policy rankings based on wins
        policy_wins = {}
        policy_losses = {}

        for i, policy in enumerate(self.policies):
            wins = np.sum(self.comparison_matrix[i, :])
            losses = np.sum(self.comparison_matrix[:, i])
            total_comparisons = (
                np.sum(self.comparison_counts[i, :]) / 2
            )  # Divide by 2 to avoid double counting

            policy_wins[policy.policy_type.value] = wins
            policy_losses[policy.policy_type.value] = losses

            if total_comparisons > 0:
                win_rate = wins / max(1, wins + losses)
                self.policy_scores[policy.policy_type] = win_rate

                # Calculate confidence using Clopper-Pearson bounds
                if wins + losses > 0:
                    _, _, (lower, upper) = ClopperPearsonBounds.is_safety_satisfied(
                        int(wins), int(wins + losses), 0.5
                    )
                    self.policy_confidences[policy.policy_type] = (
                        upper - lower
                    )  # Confidence interval width

        # Rank policies by win rate
        ranked_policies = sorted(
            [
                (
                    policy.policy_type.value,
                    self.policy_scores[policy.policy_type],
                    self.policy_confidences[policy.policy_type],
                )
                for policy in self.policies
            ],
            key=lambda x: x[1],
            reverse=True,
        )

        tournament_result = {
            "comparison_results": comparison_results,
            "policy_rankings": ranked_policies,
            "comparison_matrix": self.comparison_matrix.tolist(),
            "comparison_counts": self.comparison_counts.tolist(),
            "policy_scores": {k: float(v) for k, v in self.policy_scores.items()},
            "best_policy": ranked_policies[0][0] if ranked_policies else None,
            "tournament_metadata": {
                "total_comparisons": len(comparison_results),
                "policies_evaluated": len(self.policies),
            },
        }

        logger.info(
            f"Tournament complete. Best policy: {tournament_result['best_policy']} "
            f"(score: {ranked_policies[0][1]:.3f})"
        )

        return tournament_result

    def get_best_policy(self) -> Optional[MetaPolicy]:
        """Get the current best policy based on dueling results"""
        if not self.policy_scores:
            return None

        best_policy_type = max(self.policy_scores, key=self.policy_scores.get)

        for policy in self.policies:
            if policy.policy_type == best_policy_type:
                return policy

        return None


class SimpleLearnedPolicy(MetaPolicy):
    """Simple learned policy using decision tree or random forest"""

    def __init__(self, policy_type: PolicyType = PolicyType.LEARNED_TREE):
        super().__init__(policy_type)
        self.model = None
        self.feature_scaler = None
        self.is_trained = False

        if HAS_SKLEARN:
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
            )
            self.feature_scaler = StandardScaler()

    def train(self, dataset: List[DatasetRecord]):
        """Train the learned policy on dataset"""
        if not HAS_SKLEARN:
            logger.warning("sklearn not available - using heuristic policy")
            return

        logger.info(f"Training learned policy on {len(dataset)} records")

        # Extract features and labels
        X = []
        y = []

        for record in dataset:
            feature_array = record.features.to_feature_array()
            X.append(feature_array)
            y.append(record.target_decision.value)

        X = np.array(X)
        y = np.array(y)

        # Scale features
        X_scaled = self.feature_scaler.fit_transform(X)

        # Train model
        self.model.fit(X_scaled, y)
        self.is_trained = True

        # Evaluate training performance
        train_score = self.model.score(X_scaled, y)

        logger.info(f"Policy training complete. Training accuracy: {train_score:.3f}")

    def make_decision(self, features: FeatureVector) -> PolicyDecision:
        """Make decision using learned model"""
        if not self.is_trained or not HAS_SKLEARN:
            return self._heuristic_decision(features)

        try:
            # Extract and scale features
            feature_array = features.to_feature_array().reshape(1, -1)
            feature_scaled = self.feature_scaler.transform(feature_array)

            # Get prediction and probabilities
            prediction = self.model.predict(feature_scaled)[0]
            probabilities = self.model.predict_proba(feature_scaled)[0]

            # Find confidence (max probability)
            confidence = float(max(probabilities))

            # Convert prediction to DecisionType
            decision_type = DecisionType(prediction)

            decision = PolicyDecision(
                decision=decision_type,
                confidence=confidence,
                flip_risk_estimate=features.flip_probability,
                safety_override=False,
                reasoning={
                    "model_prediction": prediction,
                    "model_confidence": confidence,
                    "feature_importance": self._get_feature_importance(),
                },
                policy_type=self.policy_type,
            )

            # Apply safety override
            decision = self.apply_safety_override(features, decision)

            return decision

        except Exception as e:
            logger.debug(f"Model prediction failed: {e}, falling back to heuristic")
            return self._heuristic_decision(features)

    def get_decision_probability(
        self, features: FeatureVector, decision: DecisionType
    ) -> float:
        """Get probability of specific decision"""
        if not self.is_trained or not HAS_SKLEARN:
            return self._heuristic_probability(features, decision)

        try:
            feature_array = features.to_feature_array().reshape(1, -1)
            feature_scaled = self.feature_scaler.transform(feature_array)
            probabilities = self.model.predict_proba(feature_scaled)[0]

            # Map decision to class index
            classes = self.model.classes_
            if decision.value in classes:
                idx = list(classes).index(decision.value)
                return float(probabilities[idx])
            else:
                return 0.0

        except Exception:
            return self._heuristic_probability(features, decision)

    def _heuristic_decision(self, features: FeatureVector) -> PolicyDecision:
        """Fallback heuristic decision when ML model unavailable"""
        # Simple rule-based fallback
        if features.pressure > 0.8:
            decision_type = DecisionType.COLLAPSE
            confidence = 0.7
        elif features.flip_probability > 0.4:
            decision_type = DecisionType.EXPAND
            confidence = 0.6
        elif features.decision_complexity > 0.6:
            decision_type = DecisionType.INDEX
            confidence = 0.5
        else:
            decision_type = DecisionType.EXPAND  # Default conservative choice
            confidence = 0.4

        decision = PolicyDecision(
            decision=decision_type,
            confidence=confidence,
            flip_risk_estimate=features.flip_probability,
            safety_override=False,
            reasoning={"method": "heuristic_fallback"},
            policy_type=self.policy_type,
        )

        return self.apply_safety_override(features, decision)

    def _heuristic_probability(
        self, features: FeatureVector, decision: DecisionType
    ) -> float:
        """Fallback probability calculation"""
        if decision == DecisionType.EXPAND:
            return min(0.8, 0.3 + features.flip_probability * 0.5)
        elif decision == DecisionType.COLLAPSE:
            return min(0.8, features.pressure * 0.7)
        else:  # INDEX
            return min(0.6, features.decision_complexity * 0.8)

    def _get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained model"""
        if not self.is_trained or not HAS_SKLEARN:
            return {}

        try:
            feature_names = [
                "pressure",
                "instability_proxy",
                "summary_width",
                "flip_history_length",
                "flip_history_mean",
                "flip_history_std",
                "memory_usage",
                "ece_score",
                "dominance_violations",
                "alpha_t",
                "pressure_trend",
                "flip_probability",
                "decision_complexity",
                "option_family_0",
                "option_family_1",
                "option_family_2",
                "option_family_3",
                "phi_difficulty",
                "phi_complexity",
            ]

            importances = self.model.feature_importances_

            return {
                name: float(importance)
                for name, importance in zip(feature_names, importances)
            }
        except:
            return {}


class BaselineV9Policy(MetaPolicy):
    """Baseline V9 policy for comparison"""

    def __init__(self):
        super().__init__(PolicyType.BASELINE_V9)

    def make_decision(self, features: FeatureVector) -> PolicyDecision:
        """Make decision using V9 heuristics"""
        # Replicate V9 decision logic patterns

        # High pressure → collapse (unless flip risk too high)
        if features.pressure > 0.8:
            if features.flip_probability > 0.4:
                decision_type = DecisionType.EXPAND  # Safety override for flip risk
                confidence = 0.8
                reasoning = {"trigger": "pressure_high_but_flip_risk"}
            else:
                decision_type = DecisionType.COLLAPSE
                confidence = 0.9
                reasoning = {"trigger": "pressure_high"}

        # High flip risk → expand
        elif features.flip_probability > 0.3:
            decision_type = DecisionType.EXPAND
            confidence = 0.85
            reasoning = {"trigger": "flip_risk_high"}

        # High instability → expand for robustness
        elif features.instability_proxy > 0.6:
            decision_type = DecisionType.EXPAND
            confidence = 0.7
            reasoning = {"trigger": "instability_high"}

        # Complex decisions → use indexing
        elif features.decision_complexity > 0.7:
            decision_type = DecisionType.INDEX
            confidence = 0.6
            reasoning = {"trigger": "complexity_high"}

        # Dominance violations → immediate expand
        elif features.dominance_violations > 0:
            decision_type = DecisionType.EXPAND
            confidence = 0.95
            reasoning = {"trigger": "dominance_violation"}

        # Default: moderate expansion
        else:
            decision_type = DecisionType.EXPAND
            confidence = 0.5
            reasoning = {"trigger": "default_expand"}

        decision = PolicyDecision(
            decision=decision_type,
            confidence=confidence,
            flip_risk_estimate=features.flip_probability,
            safety_override=False,
            reasoning=reasoning,
            policy_type=self.policy_type,
        )

        return self.apply_safety_override(features, decision)

    def get_decision_probability(
        self, features: FeatureVector, decision: DecisionType
    ) -> float:
        """Get probability of decision under V9 policy"""
        # This matches the logic in ImportanceWeightedSampling._get_baseline_policy_probability
        if decision == DecisionType.EXPAND:
            expand_factors = [
                features.flip_probability * 0.4,
                (1.0 - features.pressure) * 0.3,
                features.instability_proxy * 0.2,
                (features.dominance_violations > 0) * 0.1,
            ]
            prob = min(sum(expand_factors), 0.9)

        elif decision == DecisionType.COLLAPSE:
            collapse_factors = [
                features.pressure * 0.5,
                (1.0 - features.flip_probability) * 0.3,
                (1.0 - features.instability_proxy) * 0.2,
            ]
            prob = min(sum(collapse_factors), 0.9)

        else:  # INDEX
            index_factors = [
                (0.3 <= features.pressure <= 0.7) * 0.4,
                features.decision_complexity * 0.4,
                (features.option_family == OptionFamily.INDEX_OPTIMIZATION) * 0.2,
            ]
            prob = min(sum(index_factors), 0.8)

        return max(prob, 0.1)


class V10MetaPolicyOrchestrator:
    """
    Main orchestrator for V10 meta-policy system.

    Coordinates dataset construction, policy learning, offline evaluation,
    and safety validation per TODO.md Step 12 requirements.
    """

    def __init__(
        self,
        telemetry_dir: str = "artifacts",
        output_dir: str = "artifacts/v10_meta_policy",
        safety_epsilon: float = 0.3,
    ):
        self.telemetry_dir = Path(telemetry_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.safety_epsilon = safety_epsilon

        # Core components
        self.dataset_constructor = V10DatasetConstructor(
            self.telemetry_dir, self.output_dir
        )
        self.ips_evaluator = ImportanceWeightedSampling()

        # Policy components (initialized on demand)
        self.baseline_policy = BaselineV9Policy()
        self.learned_policy = None
        self.conservative_policy_iteration = None
        self.dueling_bandits = None

        # System state
        self.dataset = None
        self.evaluation_results = {}
        self.best_policy = None
        self.system_ready = False

        logger.info(
            f"V10 Meta-Policy Orchestrator initialized: {telemetry_dir} → {output_dir}"
        )

    def construct_training_dataset(self, telemetry_pattern: str = "**/*.json*") -> Path:
        """
        Construct training dataset from V9 telemetry per TODO.md requirements.

        Args:
            telemetry_pattern: Pattern to find telemetry files

        Returns:
            Path to constructed dataset
        """
        logger.info("=== V10 DATASET CONSTRUCTION ===")

        try:
            dataset_path = self.dataset_constructor.construct_dataset_from_v9_telemetry(
                telemetry_pattern
            )
            self.dataset = self.dataset_constructor.load_dataset(dataset_path)

            logger.info(f"Dataset construction complete: {len(self.dataset)} records")

            # Validate dataset quality
            self._validate_dataset_quality()

            return dataset_path

        except Exception as e:
            logger.error(f"Dataset construction failed: {e}")
            raise

    def _validate_dataset_quality(self):
        """Validate dataset meets minimum quality requirements"""
        if not self.dataset:
            raise ValueError("No dataset available")

        # Check minimum record count
        if len(self.dataset) < 100:
            logger.warning(
                f"Dataset has only {len(self.dataset)} records - may be insufficient"
            )

        # Check decision type distribution
        decision_counts = defaultdict(int)
        for record in self.dataset:
            decision_counts[record.target_decision.value] += 1

        logger.info(f"Decision type distribution: {dict(decision_counts)}")

        # Check for severe class imbalance
        total_records = len(self.dataset)
        for decision_type, count in decision_counts.items():
            ratio = count / total_records
            if ratio < 0.1:
                logger.warning(f"Low representation of {decision_type}: {ratio:.1%}")

        # Check feature quality
        pressure_values = [r.features.pressure for r in self.dataset]
        flip_values = [r.features.flip_probability for r in self.dataset]

        logger.info(
            f"Feature ranges - Pressure: [{min(pressure_values):.3f}, {max(pressure_values):.3f}]"
        )
        logger.info(
            f"Feature ranges - Flip probability: [{min(flip_values):.3f}, {max(flip_values):.3f}]"
        )

    def train_candidate_policies(self) -> List[MetaPolicy]:
        """
        Train candidate policies for comparison.

        Returns:
            List of trained candidate policies
        """
        logger.info("=== V10 POLICY TRAINING ===")

        if not self.dataset:
            raise ValueError("Dataset required for policy training")

        candidate_policies = [self.baseline_policy]

        # Train learned policy if ML libraries available
        if HAS_SKLEARN:
            logger.info("Training learned tree policy...")

            self.learned_policy = SimpleLearnedPolicy(PolicyType.LEARNED_TREE)
            self.learned_policy.train(self.dataset)
            candidate_policies.append(self.learned_policy)
        else:
            logger.warning("sklearn not available - skipping learned policy training")

        # TODO: Add more sophisticated policies (neural networks, bandits, etc.)

        logger.info(f"Trained {len(candidate_policies)} candidate policies")
        return candidate_policies

    def run_offline_policy_evaluation(
        self, candidate_policies: List[MetaPolicy]
    ) -> Dict[str, Any]:
        """
        Run comprehensive offline policy evaluation per TODO.md requirements.

        Args:
            candidate_policies: List of policies to evaluate

        Returns:
            Complete evaluation results
        """
        logger.info("=== V10 OFFLINE POLICY EVALUATION ===")

        if not self.dataset:
            raise ValueError("Dataset required for policy evaluation")

        evaluation_results = {
            "individual_evaluations": {},
            "dueling_bandits_results": None,
            "conservative_iteration_results": None,
            "safety_analysis": {},
            "best_policy_recommendation": None,
        }

        # Individual policy evaluations using IPS
        logger.info("Running individual policy evaluations...")

        for policy in candidate_policies:
            try:
                logger.info(f"Evaluating policy: {policy.policy_type.value}")
                result = self.ips_evaluator.evaluate_policy(self.dataset, policy)
                evaluation_results["individual_evaluations"][
                    policy.policy_type.value
                ] = result

            except Exception as e:
                logger.error(f"Failed to evaluate {policy.policy_type.value}: {e}")
                continue

        # Dueling bandits tournament
        if len(candidate_policies) >= 2:
            logger.info("Running dueling bandits tournament...")

            self.dueling_bandits = DuelingBanditsFramework(candidate_policies)
            tournament_results = self.dueling_bandits.tournament_evaluation(
                self.dataset, self.ips_evaluator
            )
            evaluation_results["dueling_bandits_results"] = tournament_results

        # Conservative policy iteration
        logger.info("Running conservative policy iteration...")

        self.conservative_policy_iteration = ConservativePolicyIteration(
            self.baseline_policy, improvement_threshold=0.05
        )

        # Add all non-baseline candidates
        for policy in candidate_policies:
            if policy != self.baseline_policy:
                self.conservative_policy_iteration.add_policy_candidate(policy)

        conservative_results = self.conservative_policy_iteration.evaluate_and_update(
            self.dataset, self.ips_evaluator
        )
        evaluation_results["conservative_iteration_results"] = conservative_results

        # Safety analysis per TODO.md requirements
        logger.info("Running safety analysis...")
        evaluation_results["safety_analysis"] = self._run_safety_analysis(
            candidate_policies
        )

        # Determine best policy recommendation
        evaluation_results["best_policy_recommendation"] = self._determine_best_policy(
            evaluation_results
        )

        self.evaluation_results = evaluation_results

        logger.info("Offline policy evaluation complete")
        return evaluation_results

    def _run_safety_analysis(
        self, candidate_policies: List[MetaPolicy]
    ) -> Dict[str, Any]:
        """Run comprehensive safety analysis on all policies"""
        logger.info("Running comprehensive safety analysis...")

        safety_results = {
            "policy_safety_scores": {},
            "flip_probability_analysis": {},
            "auto_expand_trigger_rates": {},
            "safety_compliance": {},
            "overall_safety_assessment": "unknown",
        }

        for policy in candidate_policies:
            policy_name = policy.policy_type.value

            # Simulate policy decisions on dataset to analyze safety
            safety_violations = 0
            auto_expand_triggers = 0
            total_decisions = 0
            flip_prob_stats = []

            for record in self.dataset:
                try:
                    # Get policy decision
                    decision = policy.make_decision(record.features)
                    total_decisions += 1

                    # Check for safety violations in original episode
                    if record.actual_outcome.get("dominance_violations", 0) > 0:
                        safety_violations += 1

                    # Check for auto-expand triggers
                    if decision.safety_override:
                        auto_expand_triggers += 1

                    # Collect flip probability estimates
                    flip_prob_stats.append(decision.flip_risk_estimate)

                except Exception as e:
                    logger.debug(f"Safety analysis failed for {policy_name}: {e}")
                    continue

            if total_decisions > 0:
                safety_score = 1.0 - (safety_violations / total_decisions)
                auto_expand_rate = auto_expand_triggers / total_decisions

                safety_results["policy_safety_scores"][policy_name] = safety_score
                safety_results["auto_expand_trigger_rates"][policy_name] = (
                    auto_expand_rate
                )
                safety_results["flip_probability_analysis"][policy_name] = {
                    "mean": float(np.mean(flip_prob_stats)) if flip_prob_stats else 0.0,
                    "max": float(np.max(flip_prob_stats)) if flip_prob_stats else 0.0,
                    "p95": float(np.percentile(flip_prob_stats, 95))
                    if flip_prob_stats
                    else 0.0,
                }

                # Check safety compliance (TODO.md: auto-expand when flip-prob > ε)
                high_flip_episodes = sum(
                    1 for fp in flip_prob_stats if fp > self.safety_epsilon
                )
                if high_flip_episodes > 0:
                    auto_expand_compliance = (
                        auto_expand_triggers >= high_flip_episodes * 0.9
                    )  # 90% compliance
                else:
                    auto_expand_compliance = True  # No high-flip episodes

                safety_results["safety_compliance"][policy_name] = {
                    "auto_expand_compliance": auto_expand_compliance,
                    "high_flip_episodes": high_flip_episodes,
                    "auto_expand_triggers": auto_expand_triggers,
                    "compliance_rate": auto_expand_triggers
                    / max(1, high_flip_episodes),
                }

        # Overall safety assessment
        if safety_results["policy_safety_scores"]:
            min_safety_score = min(safety_results["policy_safety_scores"].values())
            all_compliant = all(
                comp["auto_expand_compliance"]
                for comp in safety_results["safety_compliance"].values()
            )

            if min_safety_score >= 0.95 and all_compliant:
                safety_results["overall_safety_assessment"] = "safe"
            elif min_safety_score >= 0.9 and all_compliant:
                safety_results["overall_safety_assessment"] = "conditionally_safe"
            else:
                safety_results["overall_safety_assessment"] = "unsafe"

        return safety_results

    def _determine_best_policy(
        self, evaluation_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Determine best policy based on all evaluation criteria"""

        # Safety is paramount - only consider safe policies
        safe_policies = []

        for policy_name, safety_score in evaluation_results["safety_analysis"][
            "policy_safety_scores"
        ].items():
            compliance = evaluation_results["safety_analysis"]["safety_compliance"][
                policy_name
            ]
            if safety_score >= 0.95 and compliance["auto_expand_compliance"]:
                safe_policies.append(policy_name)

        if not safe_policies:
            return {
                "recommended_policy": self.baseline_policy.policy_type.value,
                "reason": "no_safe_policies_found",
                "confidence": 0.0,
                "fallback_to_baseline": True,
            }

        # Among safe policies, choose best performing
        best_policy = None
        best_reward = -float("inf")
        best_confidence = 0.0

        for policy_name in safe_policies:
            if policy_name in evaluation_results["individual_evaluations"]:
                evaluation = evaluation_results["individual_evaluations"][policy_name]
                reward = evaluation["ips_estimates"]["reward"]
                safety_satisfied = evaluation["safety_evaluation"]["is_safe"]

                if safety_satisfied and reward > best_reward:
                    best_policy = policy_name
                    best_reward = reward
                    best_confidence = evaluation["safety_evaluation"][
                        "confidence_interval"
                    ][0]  # Lower bound

        # Check dueling bandits results for additional validation
        if evaluation_results["dueling_bandits_results"]:
            tournament_best = evaluation_results["dueling_bandits_results"][
                "best_policy"
            ]
            if tournament_best in safe_policies and tournament_best != best_policy:
                logger.info(
                    f"Dueling bandits suggests {tournament_best}, IPS suggests {best_policy}"
                )
                # Prefer dueling bandits result if both are safe
                best_policy = tournament_best

        # Check conservative policy iteration result
        if evaluation_results["conservative_iteration_results"]:
            conservative_result = evaluation_results["conservative_iteration_results"][
                "update_decision"
            ]
            if (
                conservative_result["updated"]
                and conservative_result["safety_check_passed"]
            ):
                conservative_best = conservative_result["new_policy"]
                if conservative_best in safe_policies:
                    logger.info(
                        f"Conservative policy iteration recommends {conservative_best}"
                    )
                    # Conservative iteration has final say if it made an update
                    best_policy = conservative_best

        return {
            "recommended_policy": best_policy or self.baseline_policy.policy_type.value,
            "reason": "safety_and_performance_optimized"
            if best_policy
            else "fallback_to_baseline",
            "confidence": best_confidence,
            "reward_estimate": best_reward if best_policy else 0.0,
            "safety_validated": best_policy is not None,
            "fallback_to_baseline": best_policy is None,
        }

    def validate_safety_ope_requirements(self) -> Dict[str, Any]:
        """
        Validate that offline policy passes safety OPE requirements (TODO.md completion criteria).

        Returns:
            Validation results with pass/fail status
        """
        logger.info("=== V10 SAFETY OPE VALIDATION ===")

        if not self.evaluation_results:
            raise ValueError("Policy evaluation required before safety validation")

        validation_results = {
            "overall_pass": False,
            "safety_criteria": {},
            "statistical_validation": {},
            "deployment_readiness": {},
            "recommendations": [],
        }

        # Safety criteria validation
        safety_analysis = self.evaluation_results["safety_analysis"]

        # Criterion 1: All policies must be safe (safety score >= 95%)
        min_safety_score = (
            min(safety_analysis["policy_safety_scores"].values())
            if safety_analysis["policy_safety_scores"]
            else 0.0
        )
        safety_threshold_met = min_safety_score >= 0.95

        # Criterion 2: Auto-expand when flip-prob > ε must be implemented
        all_policies_compliant = all(
            comp["auto_expand_compliance"]
            for comp in safety_analysis["safety_compliance"].values()
        )

        # Criterion 3: Statistical confidence bounds must be satisfied
        statistical_validation = {}

        for policy_name, evaluation in self.evaluation_results[
            "individual_evaluations"
        ].items():
            safety_eval = evaluation["safety_evaluation"]

            # Check Clopper-Pearson bounds for safety
            is_statistically_safe, observed_rate, (lower, upper) = (
                ClopperPearsonBounds.is_safety_satisfied(
                    safety_eval["successes"], safety_eval["trials"], 0.95
                )
            )

            statistical_validation[policy_name] = {
                "statistically_safe": is_statistically_safe,
                "observed_safety_rate": observed_rate,
                "confidence_interval": (lower, upper),
                "sufficient_sample_size": safety_eval["trials"]
                >= 100,  # Minimum sample size
            }

        # Overall statistical validation
        all_statistically_safe = all(
            val["statistically_safe"] and val["sufficient_sample_size"]
            for val in statistical_validation.values()
        )

        # Criterion 4: Best policy must outperform baseline with statistical confidence
        best_policy_name = self.evaluation_results["best_policy_recommendation"][
            "recommended_policy"
        ]
        baseline_name = self.baseline_policy.policy_type.value

        performance_validated = False
        if (
            best_policy_name in self.evaluation_results["individual_evaluations"]
            and baseline_name in self.evaluation_results["individual_evaluations"]
        ):
            best_reward = self.evaluation_results["individual_evaluations"][
                best_policy_name
            ]["ips_estimates"]["reward"]
            baseline_reward = self.evaluation_results["individual_evaluations"][
                baseline_name
            ]["ips_estimates"]["reward"]

            performance_validated = (
                best_reward >= baseline_reward
            )  # At least as good as baseline

        # Compile validation results
        validation_results["safety_criteria"] = {
            "safety_threshold_met": safety_threshold_met,
            "min_safety_score": min_safety_score,
            "auto_expand_compliance": all_policies_compliant,
            "performance_vs_baseline": performance_validated,
        }

        validation_results["statistical_validation"] = {
            "all_statistically_safe": all_statistically_safe,
            "policy_validations": statistical_validation,
        }

        # Deployment readiness assessment
        overall_safety_safe = safety_analysis["overall_safety_assessment"] in [
            "safe",
            "conditionally_safe",
        ]

        validation_results["deployment_readiness"] = {
            "safety_assessment": safety_analysis["overall_safety_assessment"],
            "ready_for_consideration": (
                overall_safety_safe
                and all_statistically_safe
                and safety_threshold_met
                and all_policies_compliant
            ),
            "recommended_next_steps": [],
        }

        # Overall pass/fail
        validation_results["overall_pass"] = (
            safety_threshold_met
            and all_policies_compliant
            and all_statistically_safe
            and overall_safety_safe
            and performance_validated
        )

        # Generate recommendations
        recommendations = []

        if not safety_threshold_met:
            recommendations.append(
                f"Increase safety score (current minimum: {min_safety_score:.3f}, required: 0.95)"
            )

        if not all_policies_compliant:
            recommendations.append(
                "Ensure all policies implement auto-expand for flip-prob > ε"
            )

        if not all_statistically_safe:
            recommendations.append(
                "Collect more data for statistical validation or adjust confidence thresholds"
            )

        if not performance_validated:
            recommendations.append(
                "Improve policy performance or validate against different baseline"
            )

        if validation_results["overall_pass"]:
            recommendations.append(
                "✅ All safety OPE requirements satisfied - ready for V10 development consideration"
            )
        else:
            recommendations.append(
                "❌ Safety OPE requirements not fully met - address issues before deployment consideration"
            )

        validation_results["recommendations"] = recommendations

        # Log results
        logger.info(
            f"Safety OPE Validation: {'PASS' if validation_results['overall_pass'] else 'FAIL'}"
        )
        for recommendation in recommendations:
            logger.info(f"  {recommendation}")

        return validation_results

    def run_complete_v10_pipeline(
        self, telemetry_pattern: str = "**/*.json*"
    ) -> Dict[str, Any]:
        """
        Run the complete V10 meta-policy pipeline per TODO.md Step 12.

        Args:
            telemetry_pattern: Pattern to find V9 telemetry files

        Returns:
            Complete pipeline results
        """
        logger.info("=== STARTING V10 META-POLICY PIPELINE ===")

        pipeline_results = {
            "pipeline_status": "running",
            "dataset_construction": None,
            "policy_training": None,
            "offline_evaluation": None,
            "safety_validation": None,
            "completion_status": None,
            "execution_time": 0.0,
        }

        start_time = time.time()

        try:
            # Step 1: Dataset construction
            logger.info("Step 1/4: Dataset Construction")
            dataset_path = self.construct_training_dataset(telemetry_pattern)
            pipeline_results["dataset_construction"] = {
                "status": "success",
                "dataset_path": str(dataset_path),
                "record_count": len(self.dataset) if self.dataset else 0,
                "statistics": self.dataset_constructor.extraction_stats,
            }

            # Step 2: Policy training
            logger.info("Step 2/4: Policy Training")
            candidate_policies = self.train_candidate_policies()
            pipeline_results["policy_training"] = {
                "status": "success",
                "policies_trained": [p.policy_type.value for p in candidate_policies],
                "policy_count": len(candidate_policies),
            }

            # Step 3: Offline policy evaluation
            logger.info("Step 3/4: Offline Policy Evaluation")
            evaluation_results = self.run_offline_policy_evaluation(candidate_policies)
            pipeline_results["offline_evaluation"] = {
                "status": "success",
                "results": evaluation_results,
            }

            # Step 4: Safety OPE validation
            logger.info("Step 4/4: Safety OPE Validation")
            safety_validation = self.validate_safety_ope_requirements()
            pipeline_results["safety_validation"] = {
                "status": "success",
                "results": safety_validation,
            }

            # Final completion status
            completion_status = {
                "todo_step_12_complete": safety_validation["overall_pass"],
                "offline_policy_passes_safety_ope": safety_validation["overall_pass"],
                "deployment_ready": False,  # Explicitly not deployed per TODO.md
                "recommended_policy": evaluation_results["best_policy_recommendation"][
                    "recommended_policy"
                ],
                "safety_assessment": safety_validation["deployment_readiness"][
                    "safety_assessment"
                ],
            }

            pipeline_results["completion_status"] = completion_status
            pipeline_results["pipeline_status"] = "success"

            logger.info("=== V10 META-POLICY PIPELINE COMPLETE ===")
            logger.info(
                f"TODO.md Step 12 Status: {'✅ COMPLETE' if completion_status['todo_step_12_complete'] else '❌ INCOMPLETE'}"
            )

        except Exception as e:
            logger.error(f"V10 pipeline failed: {e}")
            pipeline_results["pipeline_status"] = "failed"
            pipeline_results["error"] = str(e)
            raise

        finally:
            pipeline_results["execution_time"] = time.time() - start_time

            # Save pipeline results (with proper serialization)
            results_file = self.output_dir / "v10_pipeline_results.json"
            with open(results_file, "w") as f:
                # Convert any non-serializable objects
                serializable_results = self._make_json_serializable(pipeline_results)
                json.dump(serializable_results, f, indent=2, default=str)

            logger.info(f"Pipeline results saved: {results_file}")

        return pipeline_results

    def _make_json_serializable(self, obj: Any) -> Any:
        """
        Recursively convert objects to JSON-serializable format.
        Handles PolicyType enums and other non-serializable objects.
        """
        if isinstance(obj, dict):
            serializable_dict = {}
            for key, value in obj.items():
                # Convert enum keys to strings
                if hasattr(key, "value"):  # Enum-like object
                    key = key.value
                elif not isinstance(key, (str, int, float, bool, type(None))):
                    key = str(key)

                serializable_dict[key] = self._make_json_serializable(value)
            return serializable_dict

        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]

        elif hasattr(obj, "value") and hasattr(obj, "name"):  # Enum-like object
            return obj.value

        elif hasattr(obj, "__dict__"):  # Custom objects
            return self._make_json_serializable(obj.__dict__)

        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj

        else:
            # Fallback: convert to string
            return str(obj)

    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status for monitoring"""
        return {
            "system_ready": self.system_ready,
            "dataset_loaded": self.dataset is not None,
            "dataset_size": len(self.dataset) if self.dataset else 0,
            "evaluation_complete": bool(self.evaluation_results),
            "best_policy": self.best_policy.policy_type.value
            if self.best_policy
            else None,
            "safety_epsilon": self.safety_epsilon,
            "output_directory": str(self.output_dir),
        }


# CLI interface for V10 system
def main():
    """Main CLI interface for V10 meta-policy system"""
    import argparse

    parser = argparse.ArgumentParser(
        description="V10 Meta-Policy System (TODO.md Step 12)"
    )
    parser.add_argument(
        "--telemetry-dir",
        default="artifacts",
        help="Directory containing V9 telemetry files",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/v10_meta_policy",
        help="Output directory for V10 artifacts",
    )
    parser.add_argument(
        "--telemetry-pattern",
        default="**/*.json*",
        help="Glob pattern for telemetry files",
    )
    parser.add_argument(
        "--safety-epsilon",
        type=float,
        default=0.3,
        help="Safety threshold ε for auto-expand (default: 0.3)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger.info("Starting V10 Meta-Policy System")
    logger.info(f"Telemetry directory: {args.telemetry_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Safety epsilon (ε): {args.safety_epsilon}")

    try:
        # Initialize orchestrator
        orchestrator = V10MetaPolicyOrchestrator(
            telemetry_dir=args.telemetry_dir,
            output_dir=args.output_dir,
            safety_epsilon=args.safety_epsilon,
        )

        # Run complete pipeline
        results = orchestrator.run_complete_v10_pipeline(args.telemetry_pattern)

        # Display results
        print("\n" + "=" * 80)
        print("V10 META-POLICY PIPELINE RESULTS")
        print("=" * 80)

        completion = results["completion_status"]
        print(
            f"TODO.md Step 12 Complete: {'✅ YES' if completion['todo_step_12_complete'] else '❌ NO'}"
        )
        print(
            f"Offline Policy Passes Safety OPE: {'✅ YES' if completion['offline_policy_passes_safety_ope'] else '❌ NO'}"
        )
        print(f"Recommended Policy: {completion['recommended_policy']}")
        print(f"Safety Assessment: {completion['safety_assessment']}")
        print("Deployment Status: Not deployed (offline only per TODO.md)")
        print(f"Execution Time: {results['execution_time']:.1f} seconds")

        if results["pipeline_status"] == "success":
            print("\n🎉 V10 Meta-Policy scaffolding complete!")
            print("✅ Dataset constructed from V9 telemetry")
            print("✅ Dueling bandits framework implemented")
            print("✅ Offline policy evaluation with IPS + Clopper-Pearson bounds")
            print("✅ Safety enforcement with auto-expand")
            print("✅ Complete offline operation (no deployment)")

            return 0
        else:
            print(f"\n❌ Pipeline failed: {results.get('error', 'Unknown error')}")
            return 1

    except Exception as e:
        logger.error(f"V10 system failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
